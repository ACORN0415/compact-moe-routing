"""Assignment-order MoE projections and small-batch schedules without a route buffer."""

import torch
import triton
import triton.language as tl

from experiments.claude_grouped_gemm.grouped_gemm import (
    DEFAULT_CONFIG, _gemm_tile, _strides, grouped_gemm_direct,
)
from moe_forward import Route, combine, prepare_route


@triton.jit
def _combine_tiled(source, probabilities, out, tokens, WIDTH: tl.constexpr,
                   OUT_STRIDE: tl.constexpr, TOP_K: tl.constexpr, TILE: tl.constexpr,
                   BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    token, column = index // WIDTH, index % WIDTH
    live = token < tokens
    base = ((token.to(tl.int64) * (WIDTH // TILE) + column // TILE) * TOP_K) * TILE + column % TILE
    acc = tl.zeros((BLOCK,), tl.float32)
    for slot in tl.static_range(TOP_K):
        value = tl.load(source + base + slot * TILE, live, 0).to(tl.float32)
        probability = tl.load(probabilities + token.to(tl.int64) * TOP_K + slot, live, 0).to(tl.float32)
        acc += value * probability
    tl.store(out + token.to(tl.int64) * OUT_STRIDE + column, acc, live)


@triton.jit
def _prepare_bitmap(ids, offsets, assignments, COUNT: tl.constexpr,
                    EXPERTS: tl.constexpr, BLOCK_E: tl.constexpr, BLOCK_A: tl.constexpr):
    # Each bit represents an assignment, so repeated expert IDs in one token stay distinct.
    e = tl.arange(0, BLOCK_E)
    lane = tl.arange(0, BLOCK_A)
    ids_in = tl.load(ids + lane, lane < COUNT, other=EXPERTS).to(tl.int32)
    live = (lane < COUNT) & (ids_in >= 0) & (ids_in < EXPERTS)
    bits = tl.full((BLOCK_A,), 1, tl.uint32) << lane
    membership = tl.where((e[:, None] == ids_in[None, :]) & live[None, :], bits[None, :], 0)
    bitmap = tl.sum(membership, 1).to(tl.uint32)
    count = tl.extra.cuda.libdevice.popc(bitmap.to(tl.int32, bitcast=True)).to(tl.int32)
    ends = tl.cumsum(count)
    expert = tl.where(live, ids_in, 0)
    start = tl.gather(ends - count, expert, 0)
    lower = tl.gather(bitmap, expert, 0) & (bits - 1)
    rank = tl.extra.cuda.libdevice.popc(lower.to(tl.int32, bitcast=True)).to(tl.int32)
    tl.store(assignments + start + rank, lane, live)
    tl.store(offsets + e, ends, e < EXPERTS)


def prepare_assignments(ids, experts, *, bitmap=False):
    count = ids.numel()
    if not bitmap or not 1 <= count <= 32 or experts > 128:
        return prepare_route(ids, experts, kernel_sort=True, index_layout="mixed", assignment_only=True)
    if (ids.ndim != 2 or not ids.is_cuda or ids.dtype not in (torch.int32, torch.int64)
            or not 1 <= experts):
        raise ValueError("Expected CUDA expert IDs and a positive expert count")
    offsets = torch.empty(experts, dtype=torch.int32, device=ids.device)
    assignments = torch.empty(count, dtype=torch.uint16, device=ids.device)
    with torch.cuda.device(ids.device):
        _prepare_bitmap[(1,)](ids.flatten(), offsets, assignments, count, experts,
                              max(2, triton.next_power_of_2(experts)), max(2, triton.next_power_of_2(count)))
    return Route(None, offsets, None, assignments)


def _combine_output(pending, probabilities, feature_tile):
    if not feature_tile:
        return combine(pending, None, probabilities)
    tokens, top_k = probabilities.shape
    hidden = pending.shape[1]
    out = pending.new_empty((tokens, hidden))
    if out.numel():
        _combine_tiled[(triton.cdiv(out.numel(), 256),)](
            pending, probabilities, out, tokens, hidden, hidden, top_k, feature_tile, 256)
    return out


def _panelled_down(activated, down, route, probabilities, width, feature_tile, config):
    tokens, top_k = probabilities.shape
    hidden = down.shape[2]
    out = activated.new_empty((tokens, hidden))
    scratch = activated.new_empty((tokens * top_k, width))
    for start in range(0, hidden, width):
        stop = min(start + width, hidden)
        cols = stop - start
        # A feature-tiled tail uses compact physical rows. A plain tail can keep the scratch pitch.
        pending = (scratch.flatten()[:tokens * top_k * cols].view(tokens * top_k, cols)
                   if feature_tile else scratch[:, :cols])
        grouped_gemm_direct(activated, down[..., start:stop], route.offsets, out=pending,
                            config=config, output_assignments=route.assignments,
                            output_tile=feature_tile, output_top_k=top_k)
        if feature_tile and tokens:
            _combine_tiled[(triton.cdiv(tokens * cols, 256),)](
                pending, probabilities, out[:, start:stop], tokens, cols, hidden, top_k, feature_tile, 256)
        else:
            combine(pending, None, probabilities, out=out[:, start:stop])
    return out


@torch.no_grad()
def assignment_forward(a, gate_up, down, ids, probabilities, *, route=None,
                       config=None, panel_width=None, feature_tile=0, bitmap=False):
    """Use one expert-major permutation for both input gather and output scatter."""
    if (ids.ndim != 2 or ids.shape != probabilities.shape or a.shape[0] != ids.shape[0]
            or not 1 <= ids.shape[1] <= 16 or ids.device != a.device or probabilities.device != a.device):
        raise ValueError("Expected matching CUDA token rows and top-k weights")
    if ids.shape[0] == 0:
        return a.new_empty((0, down.shape[2]))
    if route is None:
        route = prepare_assignments(ids, gate_up.shape[0], bitmap=bitmap)
    if route.assignments is None:
        raise ValueError("Expected a prepared assignment permutation")
    activated = grouped_gemm_direct(a, gate_up, route.offsets, config=config,
                                   token_ids=route.assignments, token_top_k=ids.shape[1], swiglu=True)
    tokens, top_k = probabilities.shape
    hidden = down.shape[2]
    if panel_width is not None and panel_width < 1:
        raise ValueError("Panel width must be positive")
    if feature_tile < 0:
        raise ValueError("Feature tile must be nonnegative")
    width = hidden if panel_width is None else min(panel_width, hidden)
    if feature_tile and (width % feature_tile or hidden % feature_tile):
        raise ValueError("Feature tile must divide the output and panel widths")
    probabilities = probabilities.contiguous()
    if width < hidden:
        return _panelled_down(activated, down, route, probabilities, width, feature_tile, config)
    scratch = activated.new_empty((tokens * top_k, hidden)) if feature_tile else None
    pending = grouped_gemm_direct(activated, down, route.offsets, out=scratch, config=config,
                                  output_assignments=route.assignments, output_tile=feature_tile,
                                  output_top_k=top_k)
    del activated
    return _combine_output(pending, probabilities, feature_tile)


@triton.jit
def _project_members(a, w, out, expert, rank, member, positions, prefix, count, N, K,
                     sa_m, sa_k, sw_e, sw_k, sw_n, so_m, so_n, TOP_K: tl.constexpr,
                     SWIGLU: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                     BITMAP: tl.constexpr = False, SLOTS: tl.constexpr = 0):
    wanted = rank + tl.arange(0, BM)
    if BITMAP:
        WORDS: tl.constexpr = SLOTS // 32
        bit = tl.full((SLOTS,), 1, tl.uint32) << (positions % 32)
        words = tl.sum(tl.reshape(tl.where(member, bit, 0), (WORDS, 32)), 1).to(tl.uint32)
        counts = tl.extra.cuda.libdevice.popc(words.to(tl.int32, bitcast=True)).to(tl.int32)
        ends = tl.cumsum(counts)
        word = tl.minimum(tl.sum((ends[:, None] <= wanted[None, :]).to(tl.int32), 0), WORDS - 1)
        mask = tl.gather(words, word, 0)
        local_rank = wanted - tl.gather(ends - counts, word, 0) + 1
        bit_index = tl.inline_asm_elementwise("fns.b32 $0, $1, 0, $2;", "=r,r,r",
                                             (mask, local_rank), tl.int32, is_pure=True, pack=1)
        routed = tl.where(wanted < count, word * 32 + bit_index, 0)
    else:
        belongs = member[:, None] & (prefix[:, None] == wanted[None, :])
        routed = tl.sum(tl.where(belongs, positions[:, None], 0), 0)
    valid_rows = tl.minimum(count - rank, BM)
    _gemm_tile(a, w, out, expert, 0, valid_rows, tl.program_id(1), N, K,
               sa_m, sa_k, sw_e, sw_k, sw_n, so_m, so_n, BM, BN, BK,
               SWIGLU=SWIGLU, DIRECT_TOP_K=TOP_K if SWIGLU else 0, routed_rows=routed)


@triton.jit
def _slot_projection(a, w, out, ids, N, K, sa_m, sa_k, sw_e, sw_k, sw_n, so_m, so_n,
                     TOP_K: tl.constexpr, EXPERTS: tl.constexpr, SWIGLU: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                     COUNT: tl.constexpr, SLOTS: tl.constexpr, SCHEDULE: tl.constexpr):
    pid = tl.program_id(0)
    if SCHEDULE == "experts":
        expert = pid
    else:
        expert = tl.load(ids + pid).to(tl.int32)
    if (expert >= 0) & (expert < EXPERTS):
        if SCHEDULE == "direct":
            _gemm_tile(a, w, out, expert, pid, pid + 1, tl.program_id(1), N, K,
                       sa_m, sa_k, sw_e, sw_k, sw_n, so_m, so_n, BM, BN, BK,
                       SWIGLU=SWIGLU, DIRECT_TOP_K=TOP_K if SWIGLU else 0)
        else:
            positions = tl.arange(0, SLOTS)
            other = tl.load(ids + positions, positions < COUNT, other=EXPERTS).to(tl.int32)
            member = (positions < COUNT) & (other == expert)
            count = tl.sum(member.to(tl.int32), 0)
            prefix = tl.cumsum(member.to(tl.int32)) - 1
            if SCHEDULE == "experts":
                for rank in range(0, count, BM):
                    _project_members(a, w, out, expert, rank, member, positions, prefix, count, N, K,
                                     sa_m, sa_k, sw_e, sw_k, sw_n, so_m, so_n, TOP_K, SWIGLU, BM, BN, BK)
            else:
                rank = tl.sum((member & (positions < pid)).to(tl.int32), 0)
                if rank % BM == 0:
                    _project_members(a, w, out, expert, rank, member, positions, prefix, count, N, K,
                                     sa_m, sa_k, sw_e, sw_k, sw_n, so_m, so_n, TOP_K, SWIGLU, BM, BN, BK,
                                     SCHEDULE == "bitmap", SLOTS)


@triton.jit
def _fused_slot_down(a, w, ids, probabilities, out, H, F, sa_m, sa_k, sw_e, sw_k, sw_n,
                     TOP_K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    token = tl.program_id(0)
    columns = tl.program_id(1) * BN + tl.arange(0, BN)
    rows = tl.arange(0, BM)
    depth = tl.arange(0, BK)
    combined = tl.zeros((BM, BN), tl.float32)
    for slot in tl.static_range(TOP_K):
        assignment = token * TOP_K + slot
        expert = tl.load(ids + assignment).to(tl.int64)
        dot = tl.zeros((BM, BN), tl.float32)
        for start in range(0, F, BK):
            k = start + depth
            lhs = tl.load(a + assignment.to(tl.int64) * sa_m + k[None, :] * sa_k
                          + tl.zeros((BM, 1), tl.int32),
                          (rows[:, None] == 0) & (k[None, :] < F), other=0)
            rhs = tl.load(w + expert * sw_e + k[:, None] * sw_k + columns[None, :].to(tl.int64) * sw_n,
                          (k[:, None] < F) & (columns[None, :] < H), other=0)
            dot = tl.dot(lhs, rhs, dot)
        rounded = dot.to(out.dtype.element_ty).to(tl.float32)
        probability = tl.load(probabilities + assignment).to(tl.float32)
        combined += rounded * probability
    tl.store(out + token.to(tl.int64) * H + columns[None, :] + tl.zeros((BM, 1), tl.int32),
             combined, (rows[:, None] == 0) & (columns[None, :] < H))


@triton.jit
def _parallel_slot_down(a, w, ids, probabilities, out, H, F, sa_m, sa_k, sw_e, sw_k, sw_n,
                        TOP_K: tl.constexpr, PARALLEL: tl.constexpr, BM: tl.constexpr,
                        BN: tl.constexpr, BK: tl.constexpr):
    token = tl.program_id(0)
    columns = tl.program_id(1) * BN + tl.arange(0, BN)
    rows = tl.arange(0, BM)
    depth = tl.arange(0, BK)
    lane = tl.arange(0, PARALLEL)
    combined = tl.zeros((BN,), tl.float32)
    for first in range(0, TOP_K, PARALLEL):
        slots = first + lane
        assignment = token * TOP_K + slots
        expert = tl.load(ids + assignment, slots < TOP_K, 0).to(tl.int64)
        active = (slots < TOP_K) & (expert >= 0)
        dot = tl.zeros((PARALLEL, BM, BN), tl.float32)
        for start in range(0, F, BK):
            k = start + depth
            lhs = tl.load(a + assignment[:, None, None].to(tl.int64) * sa_m
                          + k[None, None, :] * sa_k + tl.zeros((1, BM, 1), tl.int32),
                          active[:, None, None] & (rows[None, :, None] == 0)
                          & (k[None, None, :] < F), other=0)
            rhs = tl.load(w + expert[:, None, None] * sw_e + k[None, :, None] * sw_k
                          + columns[None, None, :].to(tl.int64) * sw_n,
                          active[:, None, None] & (k[None, :, None] < F)
                          & (columns[None, None, :] < H), other=0)
            dot = tl.dot(lhs, rhs, dot)
        zero_rows = tl.zeros((PARALLEL, 1, BN), tl.int32)
        rounded = tl.reshape(tl.gather(dot, zero_rows, 1), (PARALLEL, BN)).to(out.dtype.element_ty)
        for index in tl.static_range(PARALLEL):
            slot = first + index
            row_index = tl.full((1, BN), index, tl.int32)
            value = tl.reshape(tl.gather(rounded, row_index, 0), (BN,)).to(tl.float32)
            probability = tl.load(probabilities + token * TOP_K + slot, slot < TOP_K, 0).to(tl.float32)
            combined = tl.where(slot < TOP_K, combined + value * probability, combined)
    tl.store(out + token.to(tl.int64) * H + columns, combined, columns < H)


@triton.jit
def _next_cursor_expert(ids, assignment, active, EXPERTS: tl.constexpr):
    head = tl.load(ids + assignment, active, EXPERTS).to(tl.int32)
    frequency = tl.sum(((head[:, None] == head[None, :]) & active[None, :]).to(tl.int32), 1)
    most = tl.max(tl.where(active, frequency, 0), 0)
    expert = tl.min(tl.where(active & (frequency == most), head, EXPERTS), 0)
    return expert, active & (head == expert)


@triton.jit
def _build_cursor_plan(ids, plan, lengths, T, TOP_K: tl.constexpr,
                       EXPERTS: tl.constexpr, TOKENS_PER_TILE: tl.constexpr, SAME_RANK: tl.constexpr):
    group = tl.program_id(0)
    row = tl.arange(0, TOKENS_PER_TILE)
    token = group * TOKENS_PER_TILE + row
    cursor = tl.zeros((TOKENS_PER_TILE,), tl.int32)
    step = 0
    while (step < TOKENS_PER_TILE * TOP_K) & (tl.min(tl.where(token < T, cursor, TOP_K), 0) < TOP_K):
        active = (token < T) & (cursor < TOP_K)
        if SAME_RANK:
            earliest = tl.min(tl.where(active, cursor, TOP_K), 0)
            active = active & (cursor == earliest)
        expert, consume = _next_cursor_expert(ids, token * TOP_K + cursor, active, EXPERTS)
        flags = tl.sum(tl.where(consume, 1 << row, 0), 0)
        tl.store(plan + group * (TOKENS_PER_TILE * TOP_K) + step, (expert << 8) | flags)
        cursor += consume.to(tl.int32)
        step += 1
    tl.store(lengths + group, step)


@triton.jit
def _cursor_down(a, w, ids, probabilities, out, plan, lengths, T, H, F, sa_m, sa_k, sw_e, sw_k, sw_n,
                 TOP_K: tl.constexpr, EXPERTS: tl.constexpr, TOKENS_PER_TILE: tl.constexpr,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    row = tl.arange(0, BM)
    token = tl.program_id(0) * TOKENS_PER_TILE + row
    columns = tl.program_id(1) * BN + tl.arange(0, BN)
    depth = tl.arange(0, BK)
    valid = (row < TOKENS_PER_TILE) & (token < T)
    cursor = tl.zeros((BM,), tl.int32)
    combined = tl.zeros((BM, BN), tl.float32)
    step = 0
    limit = TOKENS_PER_TILE * TOP_K
    if plan is not None:
        limit = tl.load(lengths + tl.program_id(0))
    while step < limit:
        active = valid & (cursor < TOP_K)
        assignment = token * TOP_K + cursor
        if plan is not None:
            packed = tl.load(plan + tl.program_id(0) * (TOKENS_PER_TILE * TOP_K) + step).to(tl.int32)
            expert = packed >> 8
            consume = active & (((packed >> row) & 1) != 0)
        else:
            expert, consume = _next_cursor_expert(ids, assignment, active, EXPERTS)
        expert_valid = (expert >= 0) & (expert < EXPERTS)
        dot = tl.zeros((BM, BN), tl.float32)
        for start in range(0, F, BK):
            k = start + depth
            lhs = tl.load(a + assignment[:, None].to(tl.int64) * sa_m + k[None, :] * sa_k,
                          consume[:, None] & (k[None, :] < F), other=0)
            rhs = tl.load(w + expert.to(tl.int64) * sw_e + k[:, None] * sw_k
                          + columns[None, :].to(tl.int64) * sw_n,
                          expert_valid & (k[:, None] < F) & (columns[None, :] < H), other=0)
            dot = tl.dot(lhs, rhs, dot)
        rounded = dot.to(out.dtype.element_ty).to(tl.float32)
        p = tl.load(probabilities + assignment, consume, 0).to(tl.float32)
        combined = tl.where(consume[:, None], combined + rounded * p[:, None], combined)
        cursor += consume.to(tl.int32)
        step += 1
        if plan is None:
            if tl.min(tl.where(valid, cursor, TOP_K), 0) == TOP_K:
                limit = step
    tl.store(out + token[:, None].to(tl.int64) * H + columns[None, :], combined,
             valid[:, None] & (columns[None, :] < H))


def _launch_slot_projection(source, weights, target, ids, swiglu, schedule, cfg):
    grid_rows = weights.shape[0] if schedule == "experts" else ids.numel()
    slots = triton.next_power_of_2(ids.numel())
    if schedule == "bitmap":
        slots = max(32, slots)
    width = target.shape[1]
    _slot_projection[(grid_rows, triton.cdiv(width, cfg["BLOCK_N"]))](
        source, weights, target, ids, width, source.shape[1], *_strides(source, weights, target),
        ids.shape[1], weights.shape[0], swiglu, cfg["BLOCK_M"], cfg["BLOCK_N"], cfg["BLOCK_K"],
        ids.numel(), slots, schedule, num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])


@torch.no_grad()
def direct_slot_forward(a, up, down, ids, probabilities, *, config=None, schedule="direct",
                        fused_down_tile=0, cursor_tokens=1, cursor_plan=False, same_rank_plan=False, parallel_slots=1):
    """Schedule small-batch top-k slots, optionally grouping them inside each projection.

    All expert IDs must be in range. Duplicate selections occupy distinct output slots.
    """
    if (ids.ndim != 2 or ids.shape != probabilities.shape or
            a.ndim != 2 or ids.shape[0] != a.shape[0] or
            not 1 <= ids.shape[1] <= 16 or ids.dtype not in (torch.int32, torch.int64) or
            up.ndim != 3 or down.ndim != 3 or up.shape[0] != down.shape[0] or
            up.shape[2] != 2 * down.shape[1] or down.shape[2] != a.shape[1] or
            not a.is_cuda or probabilities.dtype not in (torch.float16, torch.bfloat16, torch.float32) or
            any(t.device != a.device for t in (up, down, ids, probabilities))):
        raise ValueError("Incompatible CUDA MoE inputs")
    if ids.numel() > 512:
        raise ValueError("Direct slot scheduling is experimental for at most 512 assignments")
    if schedule not in ("direct", "leaders", "experts", "bitmap"):
        raise ValueError("Expected direct, leaders, experts or bitmap scheduling")
    if schedule != "direct" and ids.numel() > 256:
        raise ValueError("In-kernel grouping is experimental for at most 256 assignments")
    if not ids.numel():
        return a.new_empty(a.shape)
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    if (up.shape[1] != a.shape[1] or up.dtype != a.dtype or down.dtype != a.dtype
            or a.dtype not in (torch.float16, torch.bfloat16) or up.shape[0] == 0
            or min(a.shape[1], down.shape[1]) == 0):
        raise ValueError("Expected matching FP16 or BF16 expert projections")
    ids = ids.contiguous()
    probabilities = probabilities.contiguous()
    tokens, top_k = ids.shape
    if fused_down_tile not in (0, 16, 32, 64):
        raise ValueError("Expected fused down tile 0, 16, 32 or 64")
    if cursor_tokens not in (1, 2, 4, 8) or cursor_tokens > cfg["BLOCK_M"]:
        raise ValueError("Invalid token count for ordered cursor reduction")
    if parallel_slots not in (1, 2, 4, 8) or (parallel_slots > 1 and (not fused_down_tile or cursor_tokens > 1)):
        raise ValueError("Parallel slots require token-local fused down projection")
    if same_rank_plan and not cursor_plan:
        raise ValueError("Rank-ordered comparison requires a cursor plan")
    if cursor_plan and (cursor_tokens == 1 or up.shape[0] > 256):
        raise ValueError("Packed cursor plans require multiple tokens per tile and at most 256 experts")
    if cursor_tokens > 1 and not fused_down_tile:
        raise ValueError("Cursor reduction requires a fused down tile")
    with torch.cuda.device(a.device):
        activated = a.new_empty((ids.numel(), down.shape[1]))
        _launch_slot_projection(a, up, activated, ids, True, schedule, cfg)
        if fused_down_tile:
            out = a.new_empty(a.shape)
            grid_cols = triton.cdiv(a.shape[1], fused_down_tile)
            if cursor_tokens > 1:
                groups = triton.cdiv(tokens, cursor_tokens)
                if cursor_plan:
                    plan = torch.empty((groups, cursor_tokens * top_k), dtype=torch.uint16, device=a.device)
                    lengths = torch.empty((groups,), dtype=torch.uint8, device=a.device)
                    _build_cursor_plan[(groups,)](ids, plan, lengths, tokens, top_k,
                                                down.shape[0], cursor_tokens, same_rank_plan, num_warps=1)
                else:
                    plan, lengths = None, None
                _cursor_down[(groups, grid_cols)](
                    activated, down, ids, probabilities, out, plan, lengths, tokens, a.shape[1], activated.shape[1],
                    *activated.stride(), *down.stride(), top_k, down.shape[0], cursor_tokens,
                    cfg["BLOCK_M"], fused_down_tile, cfg["BLOCK_K"],
                    num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
                return out
            if parallel_slots > 1:
                _parallel_slot_down[(tokens, grid_cols)](
                    activated, down, ids, probabilities, out, a.shape[1], activated.shape[1],
                    *activated.stride(), *down.stride(), top_k, parallel_slots,
                    cfg["BLOCK_M"], fused_down_tile, cfg["BLOCK_K"],
                    num_warps=max(cfg["num_warps"], parallel_slots), num_stages=cfg["num_stages"])
                return out
            _fused_slot_down[(tokens, grid_cols)](
                activated, down, ids, probabilities, out, a.shape[1], activated.shape[1],
                *activated.stride(), *down.stride(), top_k, cfg["BLOCK_M"], fused_down_tile, cfg["BLOCK_K"],
                num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
            return out
        pending = a.new_empty((ids.numel(), a.shape[1]))
        _launch_slot_projection(activated, down, pending, ids, False, schedule, cfg)
        del activated
        return combine(pending, None, probabilities)
