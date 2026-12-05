"""Direct predecessor lookup in prebuilt affine frames of rounded cutoffs."""

import triton
import triton.language as tl


@triton.jit
def frame_predecessor(payload, headers, spans, ends, expert, query, valid,
                      rank_bits: tl.constexpr, bins: tl.constexpr,
                      raw_width: tl.constexpr, total: tl.constexpr):
    first = tl.load(ends + expert - 1, valid & (expert > 0), 0)
    last = tl.load(ends + expert, valid, 1) - 1
    lo = first >> rank_bits
    hi = last >> rank_bits
    if spans is None:
        count = hi - (tl.maximum(first - 1, 0) >> rank_bits)
        denominator = tl.maximum(count, 1)

    active = lo < hi
    while tl.max(active.to(tl.int32), 0) > 0:
        mid = (lo + hi) // 2
        block = mid // 32
        local = mid % 32
        entry = tl.load(headers + block, active, 0)
        mode = ((entry >> 14) & 15).to(tl.int32)
        width = tl.where(mode == 15, raw_width, mode)
        base = (entry & 16383).to(tl.int32)
        base = tl.where(base >= 8192, base - 16384, base)
        position = local * width
        word = (entry >> 18).to(tl.int32) + position // 32
        shift = position % 32
        low = tl.load(payload + word, active & (width > 0), 0)
        high = tl.load(payload + word + 1, active & (shift + width > 32), 0)
        packed = tl.inline_asm_elementwise(
            "shf.r.wrap.b32 $0, $1, $2, $3;", "=r,r,r,r", (low, high, shift),
            dtype=tl.uint32, is_pure=True, pack=1,
        )
        residual = (packed & ((1 << width) - 1)).to(tl.int32)
        if spans is None:
            step = local * bins // denominator
        else:
            span = tl.load(spans + block, active & (mode != 15), 0).to(tl.int32)
            length = tl.minimum(total - 32 * block, 32)
            step = local * span // tl.maximum(length - 1, 1)
        value = residual + tl.where(mode == 15, 0, base + step)
        right = active & (query >= value)
        hi = tl.where(active & ~right, mid, hi)
        lo = tl.where(right, mid + 1, lo)
        active = lo < hi
    return lo
