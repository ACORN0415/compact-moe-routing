"""Weight-only symmetric INT8 packing for the MoE direct scheduler."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _quantize_rows(a, output, scales, width, stride_row, stride_col, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    x = tl.load(a + row * stride_row + col * stride_col, col < width, 0).to(tl.float32)
    maximum = tl.max(tl.abs(x), 0)
    scale = tl.where(maximum > 0, tl.maximum(maximum / 127.0, 1.17549435e-38), 1.0)
    # Round ties away from zero. The reference uses the same rounding rule.
    quantized = tl.floor(tl.abs(x / scale) + 0.5)
    quantized = tl.minimum(quantized, 127.0) * tl.where(x < 0, -1.0, 1.0)
    tl.store(output + row * width + col, quantized.to(tl.int8), col < width)
    tl.store(scales + row, scale)


def quantize_activation_rows(a):
    """Dynamic INT8 quantization with one FP32 scale per finite activation row."""
    if (a.ndim != 2 or not a.is_cuda or a.dtype not in (torch.float16, torch.bfloat16)
            or not 1 <= a.shape[1] <= 16384):
        raise ValueError("Expected FP16/BF16 CUDA activations with 1–16384 columns")
    tokens, width = a.shape
    output = torch.empty((tokens, width), device=a.device, dtype=torch.int8)
    scales = torch.empty(tokens, device=a.device, dtype=torch.float32)
    if tokens:
        with torch.cuda.device(a.device):
            _quantize_rows[(tokens,)](a, output, scales, width, *a.stride(),
                                      triton.next_power_of_2(width), num_warps=4)
    return output, scales


@torch.no_grad()
def quantize_expert_weights(weights):
    """Pack floating [experts, input, output] weights with FP32 output scales.

    Weights must be finite. Packing is performed once, outside inference timing.
    """
    if (weights.ndim != 3 or not weights.is_cuda or not weights.numel()
            or weights.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
        raise ValueError("Expected nonempty floating CUDA expert weights")
    by_output = weights.transpose(-1, -2).float().contiguous()
    maximum = by_output.abs().amax(dim=-1)
    scales = torch.where(maximum > 0, (maximum / 127).clamp_min(torch.finfo(torch.float32).tiny), 1.0)
    codes = (by_output / scales[..., None]).round().clamp(-127, 127).to(torch.int8)
    return codes.transpose(-1, -2), scales


def _select_int4_mse_scales(grouped, scales, importance=None):
    """Search normalized reconstruction error in small batches of experts."""
    selected = torch.empty_like(scales)
    min_scale = torch.finfo(torch.float32).tiny
    for start in range(0, grouped.shape[0], 4):
        base = scales[start:start + 4]
        normalized = grouped[start:start + 4] / base[..., None]
        codes = normalized.round().clamp(-7, 7)
        weights = 1 if importance is None else importance[start:start + 4]
        best_error = ((normalized - codes).square() * weights).sum(dim=-1)
        best_scale = base
        for factor in (0.75, 0.80, 0.85, 0.90, 0.94, 0.97, 1.03, 1.06, 1.10):
            candidate = (base * factor).clamp_min(min_scale)
            ratio = (candidate / base)[..., None]
            codes = (normalized / ratio).round().clamp(-7, 7)
            error = ((normalized - codes * ratio).square() * weights).sum(dim=-1)
            improved = error < best_error
            best_error = torch.where(improved, error, best_error)
            best_scale = torch.where(improved, candidate, best_scale)
        selected[start:start + 4] = best_scale
    return selected


@torch.no_grad()
def pack_int4_expert_weights(weights, group_size=64, *, scale_method="absmax", importance=None):
    """Pack signed symmetric INT4 codes along K, low nibble first, with bias 8.

    Set scale_method="mse" to minimize weight reconstruction error over a
    small scale search. Optional [experts, K] weights specify the importance
    of each input channel. The packing layout and scale shape stay the same.
    """
    if (weights.ndim != 3 or not weights.is_cuda or not weights.numel()
            or weights.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or group_size not in (32, 64, 128)):
        raise ValueError("Expected nonempty floating CUDA weights and group size 32, 64 or 128")
    if scale_method not in ("absmax", "mse"):
        raise ValueError("INT4 scale method must be absmax or mse")
    experts, k, n = weights.shape
    groups = (k + group_size - 1) // group_size
    if importance is not None:
        if (scale_method != "mse" or importance.shape != (experts, k)
                or importance.device != weights.device or importance.dtype != torch.float32
                or not torch.isfinite(importance).all() or (importance < 0).any()):
            raise ValueError("INT4 importance requires finite nonnegative FP32 CUDA [experts, K] scores and MSE scaling")
        maximum = importance.amax(dim=1, keepdim=True)
        importance = torch.where(maximum > 0, importance / maximum, 1.0)
        importance = F.pad(importance, (0, groups * group_size - k)).reshape(experts, 1, groups, group_size)
    by_output = weights.transpose(-1, -2).float()
    grouped = F.pad(by_output, (0, groups * group_size - k)).reshape(experts, n, groups, group_size)
    maximum = grouped.abs().amax(dim=-1)
    scales = torch.where(maximum > 0, (maximum / 7).clamp_min(torch.finfo(torch.float32).tiny), 1.0)
    if scale_method == "mse":
        scales = _select_int4_mse_scales(grouped, scales, importance)
    codes = (grouped / scales[..., None]).round().clamp(-7, 7).add_(8).to(torch.uint8)
    codes = codes.flatten(2)
    packed = codes[..., ::2] | (codes[..., 1::2] << 4)
    return packed[..., :(k + 1) // 2].contiguous().transpose(-1, -2), scales.transpose(-1, -2).contiguous()
