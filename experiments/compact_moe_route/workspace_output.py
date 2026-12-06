"""Reuse unwritten output storage for ordered FP16 expert temporaries."""

from dataclasses import dataclass, replace

import torch
import triton

from experiments.claude_grouped_gemm.grouped_gemm import (
    DEFAULT_CONFIG, grouped_gemm_direct, grouped_gemm_direct_kernel, num_row_slots,
)
from experiments.compact_moe_route.joint_route import _prepare_workspace_route
from src.moe_forward import _combine_kernel, _route_small, combine, Route


@dataclass(frozen=True)
class Chunk:
    start: int
    stop: int
    activation_in_output: bool
    panel_in_output: bool
    panel_cols: int


@dataclass(frozen=True)
class Schedule:
    shape: tuple[int, int, int, int, int]
    chunks: tuple[Chunk, ...]
    panel_cols: int
    external_elements: int
    allocated_bytes: int
    donate_input: bool = False


def round_allocation(size):
    # Measured native allocator accounting, in bytes, for these CUDA tensors.
    return (size + 511) // 512 * 512


def align(elements):
    # Keep every FP16 view 16-byte aligned for GEMM loads and stores.
    return (elements + 7) // 8 * 8


def workspace_sizes(count, top_k, intermediate, panel_cols):
    assignments = count * top_k
    return align(assignments * intermediate), assignments * panel_cols


def panel_layout(chunk, schedule, block_n, mode):
    """Keep FC1 fixed and choose column ranges from the two remaining arenas."""
    tokens, hidden, intermediate, _, fanout = schedule.shape
    rows = (chunk.stop - chunk.start) * fanout
    activation = align(rows * intermediate)
    capacities = (schedule.external_elements, 0 if schedule.donate_input else (tokens - chunk.stop) * hidden)
    offsets = tuple(activation if chunk.activation_in_output == bool(i) else 0 for i in range(2))
    original = int(chunk.panel_in_output)
    baseline = ((original, offsets[original], chunk.panel_cols),)
    if mode == "planned":
        return baseline
    possible = tuple(min(hidden, (capacity - offset) // (rows * block_n) * block_n)
                     for capacity, offset in zip(capacities, offsets, strict=True))
    selected = max((original, 1 - original), key=possible.__getitem__)
    width = possible[selected]
    if width >= chunk.panel_cols:
        baseline = ((selected, offsets[selected], width),)
    if mode == "continuous" or min(possible) <= 0:
        return baseline
    first = possible[1]
    last = min(possible[0], hidden - first)
    if last <= 0 or triton.cdiv(hidden, first + last) >= triton.cdiv(hidden, baseline[0][2]):
        return baseline
    if mode == "matched_external":
        return ((0, offsets[0], first + last),)
    return ((1, offsets[1], first), (0, offsets[0], last))


def panel_external_elements(schedule, layouts):
    top_k = schedule.shape[-1]
    widths = (offset + width * (chunk.stop - chunk.start) * top_k
              for chunk, layout in zip(schedule.chunks, layouts, strict=True)
              for arena, offset, width in layout if arena == 0)
    return max(schedule.external_elements, max(widths, default=0))


def _project_split(activation, weights, offsets, prefix, suffix, block_m, block_n):
    cfg = DEFAULT_CONFIG
    rows, intermediate = activation.shape
    experts, _, cols = weights.shape
    slots = num_row_slots(rows, experts, block_m)
    grouped_gemm_direct_kernel[(slots * triton.cdiv(cols, block_n),)](
        activation, weights, suffix, offsets, rows, cols, intermediate, experts, slots,
        *activation.stride(), *weights.stride(), *suffix.stride(),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=cfg["BLOCK_K"],
        BLOCK_E=max(16, triton.next_power_of_2(experts)), GROUP_M=cfg["GROUP_M"], prefix_c=prefix,
        PREFIX_ASSIGNMENTS=rows, PREFIX_COLUMNS=prefix.shape[1],
        num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
    )


def placements(start, count, tokens, hidden, intermediate, top_k, panel_cols, reuse):
    activation, panel = workspace_sizes(count, top_k, intermediate, panel_cols)
    tail = (tokens - start - count) * hidden
    choices = [(activation + panel, False, False)]
    if reuse:
        if activation <= tail:
            choices.append((panel, True, False))
        if panel <= tail:
            choices.append((activation, False, True))
        if activation + panel <= tail:
            choices.append((0, True, True))
    return min(choices)


def plan_workspace(tokens, hidden, intermediate, experts, top_k, panel_cols, budget, *, reuse,
                   fixed_schedule=None, widen=False, chunk_penalty=None, donate_input=False):
    """Select the largest feasible next chunk and its two placements.

    The budget counts the returned output, the dedicated reusable routing
    buffers and the external arena. The planner estimates native CUDA tensor
    allocation sizes; the benchmark independently measures actual allocator peaks.
    A fixed_schedule replay disables aliasing while preserving every boundary.
    With widening, keep the narrow-panel boundaries and enlarge each panel
    when it fits. A chunk_penalty selects boundaries and widths jointly.
    A donated input owns the final output storage. Its unread rows are live
    input, so both temporary buffers use the external arena.
    """
    if not (tokens > 0 and hidden > 0 and hidden % 8 == 0 and intermediate > 0
            and 1 <= experts <= 1024 and 1 <= top_k <= 16 and panel_cols > 0):
        raise ValueError("Expected supported nonempty FP16 shapes and an aligned hidden size")
    max_chunk = min(tokens, 4096 // top_k)
    if reuse and donate_input:
        raise ValueError("The donated input has no available tail for scratch")
    panel_cols = min(panel_cols, hidden)
    shape = (tokens, hidden, intermediate, experts, top_k)
    route_bytes = 2 * round_allocation(max_chunk * top_k * 2) + round_allocation(experts * 4)
    output_bytes = 0 if donate_input else round_allocation(tokens * hidden * 2)
    fixed_bytes = output_bytes + route_bytes

    if fixed_schedule is not None:
        if fixed_schedule.shape != shape or fixed_schedule.panel_cols != panel_cols:
            raise ValueError("The placement ablation preserves the original shape and panel width")
        chunks = tuple(replace(c, activation_in_output=False, panel_in_output=False)
                       for c in fixed_schedule.chunks)
        external = max(sum(workspace_sizes(c.stop - c.start, top_k, intermediate, c.panel_cols))
                       for c in chunks)
        return Schedule(shape, chunks, panel_cols, external, fixed_bytes + round_allocation(2 * external),
                        donate_input)

    external_limit = (budget - fixed_bytes) // 512 * 256
    if external_limit < sum(workspace_sizes(1, top_k, intermediate, panel_cols)):
        raise ValueError("Budget cannot hold the output, routing buffers and the final one-token chunk")

    def placement(start, count, width):
        return placements(start, count, tokens, hidden, intermediate, top_k, width, reuse)

    def max_chunk_at(start, width):
        if placement(start, 1, width)[0] > external_limit:
            return 0
        lo, hi = 1, min(max_chunk, tokens - start)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if placement(start, mid, width)[0] <= external_limit:
                lo = mid
            else:
                hi = mid - 1
        return lo

    widths = [panel_cols]
    while widths[-1] < hidden and (widen or chunk_penalty is not None):
        widths.append(min(2 * widths[-1], hidden))

    if chunk_penalty is not None:
        if chunk_penalty < 0 or widen:
            raise ValueError("Choose either widening or a nonnegative chunk penalty")
        costs = [(0, 0)] * (tokens + 1)
        steps = [(0, 0)] * tokens
        for start in range(tokens - 1, -1, -1):
            options = []
            for width in widths:
                count = max_chunk_at(start, width)
                if count:
                    after, remaining_chunks = costs[start + count]
                    options.append((after + chunk_penalty + triton.cdiv(hidden, width),
                                    remaining_chunks + 1, -count, width))
            cost, count_chunks, negative_count, width = min(options)
            costs[start] = cost, count_chunks
            steps[start] = -negative_count, width

    chunks = []
    start = 0
    external = 0
    while start < tokens:
        if chunk_penalty is not None:
            count, width = steps[start]
        else:
            count = max_chunk_at(start, panel_cols)
            width = next(w for w in reversed(widths) if placement(start, count, w)[0] <= external_limit)
        need, activation_in_output, panel_in_output = placement(start, count, width)
        external = max(external, need)
        chunks.append(Chunk(start, start + count, activation_in_output, panel_in_output, width))
        start += count
    allocated = fixed_bytes + round_allocation(2 * external)
    assert allocated <= budget
    return Schedule(shape, tuple(chunks), panel_cols, external, allocated, donate_input)


@torch.no_grad()
def run_output_workspace(a, ids, probs, weights, schedule, block_m, *, donate_input=False,
                         external_scratch=None, fc1_block_n=None, route_store="sorted", route_prepare="existing",
                         panel_mode="planned", fc2_block_n=128):
    """Run on one CUDA stream with fixed-order combine and valid in-range IDs.

    A donated input must be dead at the call boundary, with no live observers
    or aliases to weights, probabilities or IDs. Return the input storage
    after writing the result. Capture the input producer in a replayable graph.
    External scratch is caller-owned, writable on the same stream, and
    cannot overlap live inputs, weights, route tensors, or the returned output.
    """
    up, down = weights
    tokens, hidden = a.shape
    experts, intermediate, _ = down.shape
    top_k = ids.shape[1]
    if schedule.donate_input != donate_input:
        raise ValueError("Pass donate_input explicitly for a donated schedule")
    if donate_input and (a.requires_grad or not torch.is_inference_mode_enabled()):
        raise ValueError("Input donation requires inference mode and an input without gradients")
    if (a.dtype != torch.float16 or not a.is_cuda or not a.is_contiguous()
            or not ids.is_contiguous() or not probs.is_contiguous()
            or ids.dtype not in (torch.int32, torch.int64)
            or probs.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or ids.shape != probs.shape or ids.shape[0] != tokens
            or any(t.device != a.device for t in (ids, probs, up, down))
            or schedule.shape != (tokens, hidden, intermediate, experts, top_k)):
        raise ValueError("Expected contiguous CUDA FP16 activations and top-k inputs")
    if panel_mode not in ("planned", "continuous", "split_width", "matched_external") or fc2_block_n not in (64, 128):
        raise ValueError("Expected a supported panel layout and FC2 column tile")
    layouts = [panel_layout(chunk, schedule, fc2_block_n, panel_mode) for chunk in schedule.chunks]
    external_elements = panel_external_elements(schedule, layouts) if panel_mode == "matched_external" else schedule.external_elements
    out = a if donate_input else a.new_empty((tokens, hidden))
    if external_scratch is None:
        external = a.new_empty(external_elements)
    else:
        if not (external_scratch.ndim == 1 and external_scratch.is_contiguous()
                and external_scratch.device == a.device and external_scratch.dtype == a.dtype
                and external_scratch.numel() >= external_elements):
            raise ValueError("External scratch must be a large enough contiguous FP16 vector")
        external = external_scratch
    route_capacity = min(tokens, 4096 // top_k) * top_k
    scatter = route_store != "sorted"
    single_map = route_store == "single_map"
    if route_prepare not in ("existing", "tiled_private", "tiled_lent") or (scatter and route_prepare != "existing"):
        raise ValueError("Tiled preparation requires sorted routing maps")
    if scatter and panel_mode != "planned":
        raise ValueError("Split-width panels require sorted routes")
    token_ids = None if single_map else torch.empty(route_capacity, device=a.device, dtype=torch.uint16)
    positions = torch.empty(route_capacity, device=a.device, dtype=torch.uint16)
    offsets = torch.empty(experts, device=a.device, dtype=torch.int32)
    route = Route(tokens=token_ids, offsets=offsets, inverse=positions)
    config = {"BLOCK_M": block_m, "BLOCK_N": fc2_block_n}
    up_config = {"BLOCK_M": block_m, "BLOCK_N": DEFAULT_CONFIG["BLOCK_N"] if fc1_block_n is None else fc1_block_n}

    with torch.cuda.device(a.device):
        for chunk, layout in zip(schedule.chunks, layouts, strict=True):
            start, stop = chunk.start, chunk.stop
            count = (stop - start) * top_k
            # The current combine destination and every completed row are outside the scratch views.
            tail = out.view(-1)[stop * hidden:]
            act_storage = tail if chunk.activation_in_output else external
            activation = act_storage[:count * intermediate].view(count, intermediate)
            storages = external, tail
            panels = [storages[arena][offset:offset + count * width].view(count, width)
                      for arena, offset, width in layout]
            panel_cols = sum(panel.shape[1] for panel in panels)
            chunk_ids = ids[start:stop]
            histogram_scratch = activation if route_prepare == "tiled_lent" else None
            if route_prepare == "existing" or not _prepare_workspace_route(chunk_ids, route, histogram_scratch):
                _route_small[(1,)](
                    chunk_ids, token_ids, offsets, None if scatter else positions,
                    positions if scatter else None, count,
                    experts, top_k, max(16, triton.next_power_of_2(count)),
                    max(2, triton.next_power_of_2(experts)),
                )
            gather = positions if single_map else token_ids
            grouped_gemm_direct(a[start:stop], up, offsets, out=activation, token_ids=gather[:count], swiglu=True,
                                token_assignment_top_k=top_k if single_map else 1, config=up_config)
            forward = positions[:count] if scatter else None
            inverse = None if scatter else positions[:count]
            for col in range(0, hidden, panel_cols):
                end = min(col + panel_cols, hidden)
                width = end - col
                destination = out[start:stop, col:end]
                projection_weights = down[..., col:end]
                prefix = panels[0]
                if len(panels) == 2 and width > prefix.shape[1]:
                    suffix = panels[1]
                    _project_split(activation, projection_weights, offsets, prefix, suffix, block_m, fc2_block_n)
                    _combine_kernel[(triton.cdiv(destination.numel(), 256),)](
                        suffix, inverse, probs[start:stop], destination, destination.numel(),
                        suffix.stride(0), destination.stride(0), width, top_k, 256, PRIMARY_ROWS=stop - start,
                        prefix_source=prefix, decode_source=prefix, PREFIX_COLUMNS=prefix.shape[1],
                    )
                else:
                    source = prefix[:, :width]
                    grouped_gemm_direct(activation, projection_weights, offsets, out=source, config=config,
                                        output_assignment_rows=forward)
                    combine(source, inverse, probs[start:stop], out=destination)
    return out
