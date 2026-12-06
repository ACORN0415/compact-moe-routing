"""Reuse unwritten output storage for ordered FP16 expert temporaries."""

from dataclasses import dataclass, replace

import torch
import triton

from experiments.claude_grouped_gemm.grouped_gemm import grouped_gemm_direct
from experiments.compact_moe_route.joint_route import _prepare_workspace_route
from moe_forward import _route_small, combine, Route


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
                         external_scratch=None, fc1_block_n=None, route_store="sorted", route_prepare="existing"):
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
    out = a if donate_input else a.new_empty((tokens, hidden))
    if external_scratch is None:
        external = a.new_empty(schedule.external_elements)
    else:
        if not (external_scratch.ndim == 1 and external_scratch.is_contiguous()
                and external_scratch.device == a.device and external_scratch.dtype == a.dtype
                and external_scratch.numel() >= schedule.external_elements):
            raise ValueError("External scratch must be a large enough contiguous FP16 vector")
        external = external_scratch
    route_capacity = min(tokens, 4096 // top_k) * top_k
    scatter = route_store != "sorted"
    single_map = route_store == "single_map"
    if route_prepare not in ("existing", "tiled_private", "tiled_lent") or (scatter and route_prepare != "existing"):
        raise ValueError("Tiled preparation requires sorted routing maps")
    token_ids = None if single_map else torch.empty(route_capacity, device=a.device, dtype=torch.uint16)
    positions = torch.empty(route_capacity, device=a.device, dtype=torch.uint16)
    offsets = torch.empty(experts, device=a.device, dtype=torch.int32)
    route = Route(tokens=token_ids, offsets=offsets, inverse=positions)
    config = {"BLOCK_M": block_m}
    up_config = config if fc1_block_n is None else {**config, "BLOCK_N": fc1_block_n}

    with torch.cuda.device(a.device):
        for chunk in schedule.chunks:
            start, stop = chunk.start, chunk.stop
            count = (stop - start) * top_k
            panel_cols = chunk.panel_cols
            # The current combine destination and every completed row are outside the scratch views.
            tail = out.view(-1)[stop * hidden:]
            act_storage = tail if chunk.activation_in_output else external
            panel_storage = tail if chunk.panel_in_output else external
            activation = act_storage[:count * intermediate].view(count, intermediate)
            panel_offset = align(count * intermediate) if act_storage is panel_storage else 0
            panel = panel_storage[panel_offset:panel_offset + count * panel_cols].view(count, panel_cols)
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
                source = panel[:, :end - col]
                grouped_gemm_direct(activation, down[..., col:end], offsets, out=source, config=config,
                                    output_assignment_rows=forward)
                combine(source, inverse, probs[start:stop], out=out[start:stop, col:end])
    return out
