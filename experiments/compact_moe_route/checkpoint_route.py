"""Index router IDs with token-window counts and no per-slot payload."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from experiments.compact_moe_route.windowed_inverse import _stable_tile_order


class CheckpointRoute(NamedTuple):
    offsets: torch.Tensor
    checkpoints: torch.Tensor
    window_tokens: int
    packed: bool = False
    anchors: torch.Tensor | None = None
    patches: torch.Tensor | None = None
    patch_offsets: torch.Tensor | None = None
    anchor_directory: torch.Tensor | None = None
    anchor_sample_groups: int = 0
    shifted_anchors: bool = False
    anchor_unit_bytes: int = 4
    grouped_anchors: bool = False
    inline_anchor_groups: bool = False


def anchor_address_unit(capacity_words):
    """Pick the smallest address unit that spans the arena in 13 bits."""
    return 1 if capacity_words <= 2048 else 2 if capacity_words <= 4096 else 4


@triton.jit
def _window_counts(ids, checkpoints, ends, clear, size: tl.constexpr, experts: tl.constexpr,
                   window_routes: tl.constexpr, windows: tl.constexpr,
                   expert_block: tl.constexpr, window_block: tl.constexpr, has_clear: tl.constexpr):
    window = tl.program_id(0)
    if has_clear:  # zero a caller's counter in this launch, in place of a separate fill
        if window == 0:
            tl.store(clear, 0)
    local = tl.arange(0, window_block)
    index = window * window_routes + local
    valid = (local < window_routes) & (index < size)
    selected = tl.load(ids + index, valid, 0).to(tl.int32)
    count = tl.histogram(selected, expert_block, mask=valid)
    expert = tl.arange(0, expert_block)
    if window == windows - 1:
        tl.store(ends + expert, count, expert < experts)
    else:
        tl.store(checkpoints + window * experts + expert, count, expert < experts)


@triton.jit
def _scan_checkpoints(checkpoints, ends, experts: tl.constexpr, windows: tl.constexpr, block: tl.constexpr):
    expert = tl.program_id(0)
    window = tl.arange(0, block)
    address = checkpoints + window * experts + expert
    count = tl.load(address, window < windows - 1, 0).to(tl.int32)
    tl.store(address, tl.cumsum(count), window < windows - 1)
    tl.store(ends + expert, tl.load(ends + expert) + tl.sum(count))


@triton.jit
def _scan_counts(checkpoints, ends, experts: tl.constexpr, windows: tl.constexpr, window_block: tl.constexpr,
                 expert_block: tl.constexpr):
    """Both scans in one program: running window counts per expert, then the inclusive expert ends."""
    window = tl.arange(0, window_block)
    expert = tl.arange(0, expert_block)
    valid = (window[:, None] < windows - 1) & (expert[None, :] < experts)
    address = checkpoints + window[:, None] * experts + expert[None, :]
    count = tl.load(address, valid, 0).to(tl.int32)
    tl.store(address, tl.cumsum(count, axis=0), valid)
    total = tl.load(ends + expert, expert < experts, 0) + tl.sum(count, axis=0)
    tl.store(ends + expert, tl.cumsum(total), expert < experts)


@triton.jit
def _segment_counts(ids, window, size: tl.constexpr, top_k: tl.constexpr,
                    expert_block: tl.constexpr, window_block: tl.constexpr):
    local = tl.arange(0, window_block)
    index = window * 512 * top_k + local
    valid = (local < 512 * top_k) & (index < size)
    expert = tl.load(ids + index, valid, 0).to(tl.int32)
    sub = local // (64 * top_k)
    return tl.histogram(expert + sub * expert_block, 8 * expert_block, mask=valid).reshape((8, expert_block))


@triton.jit
def _packed_window_counts(ids, checkpoints, size: tl.constexpr, experts: tl.constexpr, top_k: tl.constexpr,
                          expert_block: tl.constexpr, window_block: tl.constexpr):
    window = tl.program_id(0)
    counts = _segment_counts(ids, window, size, top_k, expert_block, window_block)
    segment = tl.arange(0, 8)[:, None]
    packed = tl.where(segment < 5, counts.to(tl.uint64) << (16 + 7 * tl.minimum(segment, 4)), 0)
    # Two base-65 digits fit in 13 bits. The eighth section only contributes to the total.
    pair = tl.sum(tl.where(segment == 5, counts, tl.where(segment == 6, 65 * counts, 0)), 0)
    word = tl.reduce_or(packed, 0) | (pair.to(tl.uint64) << 51) | tl.sum(counts, 0).to(tl.uint64)
    e = tl.arange(0, expert_block)
    tl.store(checkpoints + window * experts + e, word, e < experts)


@triton.jit
def _adaptive_window_counts(ids, checkpoints, anchors, patches, patch_offsets, size: tl.constexpr,
                            experts: tl.constexpr, top_k: tl.constexpr, expert_block: tl.constexpr,
                            window_block: tl.constexpr, promotion_limit: tl.constexpr, tail_scratch: tl.constexpr):
    window = tl.program_id(0)
    counts = _segment_counts(ids, window, size, top_k, expert_block, window_block)
    segment = tl.arange(0, 8)[:, None]
    frame = tl.minimum(tl.min(tl.where(segment < 7, counts, 64), 0) // 8, 7)
    wide = tl.max(tl.where(segment < 7, counts, 0), 0) - 8 * frame > 15
    deltas = (counts - 8 * frame[None, :]).to(tl.uint32) & 15
    fine = tl.reduce_or(tl.where(segment < 7, deltas << (4 * segment), 0), 0)
    fine |= frame.to(tl.uint32) << 28
    prefix = tl.cumsum(counts, 0).to(tl.uint32)
    odd = (segment & 1) != 0
    shift = 9 * (segment // 2)
    if promotion_limit:
        # The first coarse prefix needs eight bits. The saved bit makes a five-bit patch index.
        shift = tl.maximum(shift - 1, 0)
    coarse = tl.reduce_or(tl.where((segment < 7) & odd, prefix << shift, 0), 0)
    e = tl.arange(0, expert_block)
    word = tl.where(wide, coarse | 0x80000000, fine)
    if tail_scratch:
        count = tl.sum(tl.where(segment >= 6, counts, 0), 0)
    else:
        count = tl.sum(counts, 0)
    if promotion_limit:
        queries = tl.sum(tl.where(odd, counts, 0), 0)
        eligible = wide & (queries > 0) & (e < experts)
        key = tl.where(eligible, 512 - queries, 513) * expert_block + e
        order = tl.sort(key, descending=False) % expert_block
        promoted = (e < promotion_limit) & (tl.gather(eligible.to(tl.int32), order, 0) != 0)

        if patch_offsets is None:
            # A patch only needs the four counts which recover the odd checkpoints.
            even_word = tl.reduce_or(tl.where(odd, 0, counts.to(tl.uint32) << (7 * (segment // 2))), 0)
            patch = tl.where(promoted, tl.gather(even_word, order, 0), 0)
            tl.store(patches + window * promotion_limit + e, patch, e < promotion_limit)
        else:
            tl.store(patch_offsets + window + 1, tl.sum(promoted.to(tl.int32), 0))
        word = tl.gather(word, order, 0) | tl.where(promoted, (e + 1).to(tl.uint32) << 26, 0)
        count = tl.gather(count, order, 0)
        e = order
    address = window * experts + e
    tl.store(checkpoints + address, word, e < experts)
    tl.store(anchors + address, count, e < experts)


@triton.jit
def _tile_patch_presence(ids, window, coarse, size: tl.constexpr, top_k: tl.constexpr,
                         expert_block: tl.constexpr, even_block: tl.constexpr):
    local = tl.arange(0, even_block)
    segment = local // (64 * top_k)
    position = window * 512 * top_k + local + (segment + 1) * (64 * top_k)
    valid = (local < 256 * top_k) & (position < size)
    routed = tl.load(ids + position, valid, 0).to(tl.int32)
    tile = local // (8 * top_k)
    counts = tl.histogram(tile * expert_block + routed, 32 * expert_block, mask=valid).reshape((32, expert_block))
    return (counts > 0) & coarse[None, :], tl.sum(counts, 0)


@triton.jit
def _take_tile_expert(present, queries, available, remaining):
    missing = tl.maximum(remaining, 1)
    weight = 65536 // (missing * missing)
    score = tl.sum(tl.where(present, weight[:, None], 0), 0)
    return tl.argmax(tl.where(available, score * 512 + queries, -1), 0)


@triton.jit
def _patch_coverage(ids, checkpoints, curves, size: tl.constexpr, experts: tl.constexpr,
                    top_k: tl.constexpr, tile_block: tl.constexpr, expert_block: tl.constexpr,
                    even_block: tl.constexpr, exchange: tl.constexpr):
    window = tl.program_id(0)
    tile = tl.arange(0, 32)
    start = window * 512 + (tile // 8) * 128 + 64 + (tile % 8) * 8
    slot = tl.arange(0, tile_block)
    position = start[:, None] * top_k + slot[None, :]
    valid = (slot[None, :] < 8 * top_k) & (position < size)
    expert = tl.load(ids + position, valid, 0).to(tl.int32)
    word = tl.load(checkpoints + window * experts + expert, valid, 0)
    rank = ((word >> 26) & 31).to(tl.int32)
    requirement = tl.where((word >> 31) != 0, tl.where(rank > 0, rank, 32), 0)
    threshold = tl.max(requirement, 1)
    has_tile = start * top_k < size
    complete = tl.cumsum(tl.histogram(threshold, 32, mask=has_tile & (threshold < 32)), 0)
    if exchange:
        expert_lane = tl.arange(0, expert_block)
        descriptor = tl.load(checkpoints + window * experts + expert_lane, expert_lane < experts, 0)
        coarse = (descriptor >> 31) != 0
        present, queries = _tile_patch_presence(ids, window, coarse, size, top_k, expert_block, even_block)
        available = coarse & (queries > 0)
        remaining = tl.sum(present.to(tl.int32), 1)
        limit = tl.minimum(31, tl.sum(available.to(tl.int32), 0))
        best = complete
        for index in range(1, limit + 1):
            winner = _take_tile_expert(present, queries, available, remaining)
            selected = expert_lane == winner
            available &= ~selected
            remaining -= tl.sum((present & selected[None, :]).to(tl.int32), 1)
            saved = tl.sum((has_tile & (remaining == 0)).to(tl.int32), 0)
            best = tl.where(tile == index, tl.maximum(best, saved), best)
        complete = complete | (best << 8)
    tl.store(curves + window * 32 + tile, complete)


@triton.jit
def _quota_grants(candidates, capacity):
    assigned = candidates
    if tl.sum(candidates, 0) > capacity:
        # Find the highest common quota that fits the route-wide budget.
        quota = tl.full((), 0, tl.int32)
        for bit in tl.static_range(5):
            trial = quota + (16 >> bit)
            quota = tl.where(tl.sum(tl.minimum(candidates, trial), 0) <= capacity, trial, quota)
        assigned = tl.minimum(candidates, quota)
        remaining = capacity - tl.sum(assigned, 0)
        pending = candidates > quota
        position = tl.cumsum(pending.to(tl.int32))
        assigned += (pending & (position <= remaining)).to(tl.int32)
    return assigned


@triton.jit
def _priced_grants(curve, candidates, capacity, block: tl.constexpr):
    slots = tl.arange(0, 32)[None, :]
    valid = slots <= candidates[:, None]
    # Search for the lowest integer slot price with feasible aggregate demand.
    low = tl.full((), 0, tl.int32)
    high = tl.full((), 8193, tl.int32)
    while low < high:
        price = (low + high) // 2
        grant = tl.argmax(tl.where(valid, 256 * curve - price * slots, -65536), 1)
        fits = tl.sum(grant, 0) <= capacity
        low = tl.where(fits, low, price + 1)
        high = tl.where(fits, price, high)
    grant = tl.argmax(tl.where(valid, 256 * curve - low * slots, -65536), 1)

    # Spend residual slots on up to eight profitable upgrades, then fill fairly.
    remaining = capacity - tl.sum(grant, 0)
    step = tl.full((), 0, tl.int32)
    improve = tl.full((), True, tl.int1)
    while (remaining > 0) & (step < 8) & improve:
        current = tl.gather(curve, grant[:, None], 1)
        cost = slots - grant[:, None]
        gain = curve - current
        score = tl.where(valid & (cost > 0) & (cost <= remaining), 1024 * gain // tl.maximum(cost, 1), -1)
        advantage, best = tl.max(score.reshape((block * 32,)), 0, return_indices=True)
        improve = advantage > 0
        if improve:
            grant = tl.where(tl.arange(0, block) == best // 32, best % 32, grant)
            remaining = capacity - tl.sum(grant, 0)
        step += 1
    return grant + _quota_grants(candidates - grant, remaining)


@triton.jit
def _grant_score(utility, grants, block: tl.constexpr):
    return tl.sum(tl.gather(utility, grants[:, None], 1).reshape((block,)), 0)


@triton.jit
def _exchange_grants(utility, candidates, grants, block: tl.constexpr):
    window = tl.arange(0, block)
    transfer = tl.arange(0, 32)
    step = tl.full((), 0, tl.int32)
    gain = tl.full((), 1, tl.int32)
    while (step < 4) & (gain > 0):
        current = tl.gather(utility, grants[:, None], 1)
        more = grants[:, None] + transfer[None, :]
        less = grants[:, None] - transfer[None, :]
        increase = tl.gather(utility, tl.minimum(more, 31), 1) - current
        decrease = tl.gather(utility, tl.maximum(less, 0), 1) - current
        increase = tl.where((more <= candidates[:, None]) & (transfer[None, :] > 0), increase, -128)
        decrease = tl.where((less >= 0) & (transfer[None, :] > 0), decrease, -128)

        # For each transfer size consider the best receiver and its best distinct
        # donor, then the second receiver with the unrestricted best donor.
        received, receiver = tl.max(increase, 0, return_indices=True)
        distinct = window[:, None] != receiver[None, :]
        donated, donor = tl.max(tl.where(distinct, decrease, -128), 0, return_indices=True)
        alternate, second_receiver = tl.max(tl.where(distinct, increase, -128), 0, return_indices=True)
        any_donation, any_donor = tl.max(decrease, 0, return_indices=True)
        use_second = alternate + any_donation > received + donated
        receiver = tl.where(use_second, second_receiver, receiver)
        donor = tl.where(use_second, any_donor, donor)
        gain, slots = tl.max(tl.maximum(received + donated, alternate + any_donation), 0, return_indices=True)
        if gain > 0:
            give = tl.sum(tl.where(transfer == slots, donor, 0), 0)
            take = tl.sum(tl.where(transfer == slots, receiver, 0), 0)
            grants += tl.where(window == take, slots, tl.where(window == give, -slots, 0))
        step += 1
    return grants


@triton.jit
def _allocate_patch_ranges(offsets, curves, windows: tl.constexpr, capacity: tl.constexpr, block: tl.constexpr,
                           exchange: tl.constexpr):
    window = tl.arange(0, block)
    candidates = tl.load(offsets + window + 1, window < windows, 0).to(tl.int32)
    assigned = _quota_grants(candidates, capacity)
    if curves is not None:
        if tl.sum(candidates, 0) > capacity:
            slots = tl.arange(0, 32)
            packed = tl.load(curves + window[:, None] * 32 + slots[None, :],
                             window[:, None] < windows, 0).to(tl.int32)
            utility = packed & 255
            priced = _priced_grants(utility, candidates, capacity, block)
            baseline_saved = _grant_score(utility, assigned, block)
            priced_saved = _grant_score(utility, priced, block)
            assigned = tl.where(priced_saved > baseline_saved, priced, assigned)
            if exchange and windows > 1:
                utility = packed >> 8
                priced = _priced_grants(utility, candidates, capacity, block)
                baseline_saved = _grant_score(utility, assigned, block)
                priced_saved = _grant_score(utility, priced, block)
                assigned = tl.where(priced_saved > baseline_saved, priced, assigned)
                assigned = _exchange_grants(utility, candidates, assigned, block)
    end = tl.cumsum(assigned)
    tl.store(offsets, 0)
    tl.store(offsets + window + 1, end, window < windows)


@triton.jit
def _tile_patch_indices(ids, window, coarse, baseline, assigned, size: tl.constexpr,
                        top_k: tl.constexpr, expert_block: tl.constexpr, even_block: tl.constexpr):
    present, queries = _tile_patch_presence(ids, window, coarse, size, top_k, expert_block, even_block)
    remaining = tl.sum(present.to(tl.int32), 1)
    baseline_recounts = tl.sum((tl.sum((present & (baseline[None, :] == 0)).to(tl.int32), 1) != 0).to(tl.int32))

    expert = tl.arange(0, expert_block)
    best = baseline
    if (baseline_recounts > 0) & (tl.min(tl.where(remaining > 0, remaining, 257), 0) <= assigned):
        indices = tl.full((expert_block,), 0, tl.int32)
        for slot in range(assigned):
            available = coarse & (queries > 0) & (indices == 0)
            winner = _take_tile_expert(present, queries, available, remaining)
            chosen = expert == winner
            indices = tl.where(chosen, slot + 1, indices)
            remaining -= tl.sum((present & chosen[None, :]).to(tl.int32), 1)
        greedy_recounts = tl.sum((remaining != 0).to(tl.int32))
        best = tl.where(greedy_recounts < baseline_recounts, indices, baseline)
    return best


@triton.jit
def _write_shared_patches(ids, checkpoints, patches, offsets, size: tl.constexpr, experts: tl.constexpr,
                          top_k: tl.constexpr, expert_block: tl.constexpr, even_block: tl.constexpr,
                          tile_aware: tl.constexpr):
    window = tl.program_id(0)
    begin = tl.load(offsets + window).to(tl.int32)
    assigned = tl.load(offsets + window + 1).to(tl.int32) - begin
    expert = tl.arange(0, expert_block)
    address = checkpoints + window * experts + expert
    word = tl.load(address, expert < experts, 0)
    coarse = (expert < experts) & ((word >> 31) != 0)
    original = ((word >> 26) & 31).to(tl.int32)
    index = tl.where(coarse & (original <= assigned), original, 0)
    if tile_aware:
        if (assigned > 0) & (tl.sum(coarse.to(tl.int32), 0) > assigned):
            index = _tile_patch_indices(ids, window, coarse, index, assigned, size, top_k, expert_block, even_block)
    word = (word & 0x83ffffff) | (index.to(tl.uint32) << 26)
    tl.store(address, word, coarse & (index != original))
    if assigned > 0:
        # Recover only the four even segments needed by the admitted patches.
        local = tl.arange(0, even_block)
        pair = local // (64 * top_k)
        position = window * 512 * top_k + local + pair * (64 * top_k)
        valid = (local < 256 * top_k) & (position < size)
        routed = tl.load(ids + position, valid, 0).to(tl.int32)
        counts = tl.histogram(pair * expert_block + routed, 4 * expert_block, mask=valid)
        shifts = 7 * tl.arange(0, 4)[:, None]
        patch = tl.reduce_or(counts.reshape((4, expert_block)).to(tl.uint32) << shifts, 0)
        active = coarse & (index > 0)
        tl.store(patches + begin + index - 1, patch, active)


@triton.jit
def _scan_block_counts(checkpoints, ends, experts: tl.constexpr, windows: tl.constexpr,
                       block: tl.constexpr, packed: tl.constexpr):
    expert = tl.program_id(0)
    window = tl.arange(0, block)
    address = checkpoints + window * experts + expert
    word = tl.load(address, window < windows, 0)
    count = (word & 65535).to(tl.int32)
    before = tl.cumsum(count) - count
    if packed:
        tl.store(address, ((word >> 16) << 16) | before.to(tl.uint64), window < windows)
    else:
        tl.store(address, before, window < windows)
    tl.store(ends + expert, tl.sum(count))


@triton.jit
def _packed_checkpoint_count(word, sections):
    pair = (word >> 51).to(tl.uint32)
    deltas = ((word >> 16) & ((1 << 35) - 1)) | ((pair % 65).to(tl.uint64) << 35)
    deltas |= (pair // 65).to(tl.uint64) << 42
    deltas &= (tl.full((), 1, tl.uint64) << (7 * sections)) - 1
    # Sum adjacent 7-bit fields into 14-bit lanes before horizontally summing.
    pair_sums = (deltas & 0x1fc07f01fc07f) + ((deltas >> 7) & 0x1fc07f01fc07f)
    prefix = ((pair_sums * 0x40010004001) >> 42) & 16383
    return ((word & 65535) + prefix).to(tl.int32)


@triton.jit
def _adaptive_checkpoint_prefix(word, sections, patch_layout: tl.constexpr):
    wide = (word >> 31) != 0
    digits = word & ((tl.full((), 1, tl.uint32) << (4 * sections)) - 1)
    pairs = (digits & 0x0f0f0f0f) + ((digits >> 4) & 0x0f0f0f0f)
    fine = ((pairs * 0x01010101) >> 24).to(tl.int32) + 8 * ((word >> 28) & 7).to(tl.int32) * sections
    index = sections // 2
    if patch_layout:
        coarse = ((word >> tl.maximum(9 * index - 10, 0)) & tl.where(index == 1, 255, 511)).to(tl.int32)
    else:
        coarse = ((word >> (9 * tl.maximum(index - 1, 0))) & 511).to(tl.int32)
    return tl.where(wide, tl.where(index > 0, coarse, 0), fine), wide


@triton.jit
def _scan_ends(ends, experts: tl.constexpr, block: tl.constexpr):
    expert = tl.arange(0, block)
    counts = tl.load(ends + expert, expert < experts, 0)
    tl.store(ends + expert, tl.cumsum(counts), expert < experts)


@triton.jit
def _anchor_width(code):
    return tl.where(code == 0, 0, 2 << code)


@triton.jit
def _anchor_code(maximum):
    return tl.where(maximum < 16, (maximum > 0).to(tl.int32), tl.where(maximum < 256, 2, 3))


@triton.jit
def _anchor_predict(window, total, tokens: tl.constexpr):
    return ((window.to(tl.uint32) * 512 * total.to(tl.uint32)) // tokens).to(tl.int32)


@triton.jit
def _anchor_zigzag(value):
    return tl.where(value < 0, -2 * value - 1, 2 * value)


@triton.jit
def _anchor_unzigzag(value):
    return (value >> 1) ^ -(value & 1)


@triton.jit
def _anchors_from_tails(checkpoints, tails, expert, experts: tl.constexpr, windows: tl.constexpr,
                        block: tl.constexpr, patch_layout: tl.constexpr):
    window = tl.arange(0, block)
    address = window * experts + expert
    word = tl.load(checkpoints + address, window < windows, 0)
    tail = tl.load(tails + address, window < windows, 0).to(tl.int32)
    prefix, _ = _adaptive_checkpoint_prefix(word, tl.full((), 6, tl.int32), patch_layout)
    count = prefix + tail
    return tl.cumsum(count, 0) - count, tl.sum(count, 0)


@triton.jit
def _plan_anchors(checkpoints, scratch, totals, directory, tokens: tl.constexpr, experts: tl.constexpr,
                  windows: tl.constexpr, block: tl.constexpr, shifted: tl.constexpr, unit_bytes: tl.constexpr,
                  tail_scratch: tl.constexpr, patch_layout: tl.constexpr, grouped: tl.constexpr = False):
    expert = tl.program_id(0)
    window = tl.arange(0, block)
    if tail_scratch:
        absolute, total = _anchors_from_tails(checkpoints, scratch, expert, experts, windows, block, patch_layout)
        tl.store(totals + expert, total)
        absolute = tl.where(window < windows, absolute, 0)
    else:
        absolute = tl.load(scratch + window * experts + expert, window < windows, 0).to(tl.int32)
        total = tl.load(totals + expert)
    error = absolute - _anchor_predict(window, total, tokens)
    residual = _anchor_zigzag(error)
    absolute_code = _anchor_code(tl.max(absolute, 0))
    residual_code = _anchor_code(tl.max(tl.where(window < windows, residual, 0), 0))
    predicted = residual_code < absolute_code
    code = tl.minimum(absolute_code, residual_code)
    unit_bits: tl.constexpr = 8 * unit_bytes
    length = ((windows - 1) * _anchor_width(code) + unit_bits - 1) // unit_bits
    tag = (code << 1) | predicted.to(tl.int32)
    if shifted and windows > 1:
        stored = (window > 0) & (window < windows)
        minimum = tl.min(tl.where(stored, error, 65536), 0)
        maximum = tl.max(tl.where(stored, error, -65536), 0)
        shifted_code = _anchor_code(maximum - minimum)
        shifted_width = _anchor_width(shifted_code)
        header_bytes: tl.constexpr = 3 if unit_bytes == 1 else 4
        shifted_length = ((windows - 1) * shifted_width + 8 * header_bytes + unit_bits - 1) // unit_bits
        # The old planner never chose a 16-bit residual over an equally wide absolute anchor.
        tag = tl.where(shifted_length < length, 7 + shifted_code if grouped else 7, tag)
        length = tl.minimum(length, shifted_length)
    tl.store(directory + expert, tag if grouped else (length << 3) | tag)


@triton.jit
def _index_anchors(directory, experts: tl.constexpr, capacity: tl.constexpr, block: tl.constexpr):
    expert = tl.arange(0, block)
    plan = tl.load(directory + expert, expert < experts, 0).to(tl.int32)
    lengths = plan >> 3
    required = tl.sum(lengths, 0)
    start = tl.cumsum(lengths, 0) - lengths
    # An empty stream may start exactly at capacity. Its pointer is never read.
    entry = ((start & 8191) << 3) | (plan & 7)
    tl.store(directory + expert, tl.where(required <= capacity, entry, 0), expert < experts)
    tl.store(directory + experts, required)


@triton.jit
def _anchor_at(scratch, absolute, expert, window, valid, experts: tl.constexpr,
               anchor_block: tl.constexpr, tail_scratch: tl.constexpr):
    if tail_scratch:
        index = tl.minimum(window, anchor_block - 1).reshape((window.numel,))
        return tl.where(valid, tl.gather(absolute, index, 0).reshape(window.shape), 0)
    return tl.load(scratch + window * experts + expert, valid, 0).to(tl.int32)


@triton.jit
def _write_balanced_tail_samples(arena, absolute, expert, experts: tl.constexpr, windows: tl.constexpr,
                                 anchor_block: tl.constexpr, sample_groups: tl.constexpr):
    group = 1 + tl.arange(0, anchor_block)
    window = group * windows // sample_groups
    value = tl.gather(absolute, tl.minimum(window, anchor_block - 1), 0)
    dest = arena.to(tl.pointer_type(tl.uint16))
    tl.store(dest + (group - 1) * experts + expert, value, group < sample_groups)
    samples: tl.constexpr = (sample_groups - 1) * experts
    if samples % 2:
        tl.store(dest + samples, 0, expert == 0)


@triton.jit
def _write_anchors(checkpoints, scratch, totals, directory, arena, tokens: tl.constexpr, experts: tl.constexpr,
                   windows: tl.constexpr, block: tl.constexpr, capacity: tl.constexpr, sample_groups: tl.constexpr,
                   shifted: tl.constexpr, unit_bytes: tl.constexpr, anchor_block: tl.constexpr,
                   tail_scratch: tl.constexpr, patch_layout: tl.constexpr):
    expert = tl.program_id(0)
    if tail_scratch:
        absolute, total = _anchors_from_tails(checkpoints, scratch, expert, experts, windows, anchor_block, patch_layout)
    else:
        absolute = None
    required = tl.load(directory + experts).to(tl.int32)
    if required <= capacity:
        entry = tl.load(directory + expert).to(tl.int32)
        offset = entry >> 3
        width = _anchor_width((entry >> 1) & 3)
        minimum = tl.full((), 0, tl.int32)
        use_shift = tl.full((), False, tl.int1)
        if shifted and windows > 1:
            use_shift = (entry & 7) == 7
            if use_shift:
                window = 1 + tl.arange(0, 2 * block)
                value = _anchor_at(scratch, absolute, expert, window, window < windows, experts, anchor_block, tail_scratch)
                expert_total = total if tail_scratch else tl.load(totals + expert)
                error = value - _anchor_predict(window, expert_total, tokens)
                minimum = tl.min(tl.where(window < windows, error, 65536), 0)
                maximum = tl.max(tl.where(window < windows, error, -65536), 0)
                code = _anchor_code(maximum - minimum)
                width = _anchor_width(code)
                header = (code << 17) | _anchor_zigzag(minimum)
                if unit_bytes < 4:
                    header_bytes: tl.constexpr = 3 if unit_bytes == 1 else 4
                    byte = tl.arange(0, 4)
                    dst = arena.to(tl.pointer_type(tl.uint8)) + offset * unit_bytes
                    tl.store(dst + byte, (header >> (8 * byte)).to(tl.uint8), byte < header_bytes)
                    offset += header_bytes // unit_bytes
                else:
                    tl.store(arena + offset, header)
                    offset += 1
        if width > 0:
            word = tl.arange(0, block)
            lane = tl.arange(0, 8)
            bit = width * lane[None, :]
            window = 1 + word[:, None] * (32 // width) + lane[None, :]
            valid = (bit < 32) & (window < windows)
            value = _anchor_at(scratch, absolute, expert, window, valid, experts, anchor_block, tail_scratch)
            expert_total = total if tail_scratch else tl.load(totals + expert)
            error = value - _anchor_predict(window, expert_total, tokens)
            residual = tl.where(use_shift, error - minimum, _anchor_zigzag(error))
            value = tl.where((entry & 1) != 0, residual, value)
            packed = tl.reduce_or(tl.where(valid, value.to(tl.uint32) << (bit & 31), 0), 1)
            if unit_bytes < 4:
                lane_byte = tl.arange(0, 4)
                byte = word[:, None] * 4 + lane_byte[None, :]
                payload_bytes = (((windows - 1) * width + 8 * unit_bytes - 1) // (8 * unit_bytes)) * unit_bytes
                dst = arena.to(tl.pointer_type(tl.uint8)) + offset * unit_bytes
                tl.store(dst + byte, (packed[:, None] >> (lane_byte[None, :] * 8)).to(tl.uint8), byte < payload_bytes)
            else:
                tl.store(arena + offset + word, packed, word * (32 // width) + 1 < windows)
    else:
        word = tl.arange(0, block)
        if sample_groups:
            if tail_scratch:
                _write_balanced_tail_samples(arena, absolute, expert, experts, windows, anchor_block, sample_groups)
            else:
                # Pack adjacent samples from the flattened table, including odd expert counts.
                address = word * experts + expert
                slot = address[:, None] * 2 + tl.arange(0, 2)[None, :]
                group = slot // experts + 1
                window = group * windows // sample_groups
                values = tl.load(scratch + window * experts + slot % experts, group < sample_groups, 0).to(tl.uint32)
                packed = tl.reduce_or(values << (16 * tl.arange(0, 2)[None, :]), 1)
                tl.store(arena + address, packed, address * 2 < (sample_groups - 1) * experts)
        else:
            first = word * 8 + 4
            low = _anchor_at(scratch, absolute, expert, first, first < windows, experts, anchor_block, tail_scratch).to(tl.uint32)
            high = _anchor_at(scratch, absolute, expert, first + 4, first + 4 < windows,
                              experts, anchor_block, tail_scratch).to(tl.uint32)
            tl.store(arena + word * experts + expert, low | (high << 16), first < windows)


@triton.jit
def _grouped_anchor_width(group):
    return _anchor_width(tl.where(group < 7, group >> 1, group - 7))


@triton.jit
def _group_anchor_lengths(counts, groups, windows):
    width = _grouped_anchor_width(tl.minimum(groups, 9))
    row_bytes = (width * counts + 7) // 8
    return (windows - 1) * row_bytes + tl.where(groups >= 7, 3 * counts, 0)


@triton.jit
def _index_grouped_anchors(directory, arena, partners, experts: tl.constexpr, windows: tl.constexpr,
                           capacity: tl.constexpr, block: tl.constexpr, inline: tl.constexpr):
    position = tl.arange(0, block)
    tags = tl.load(directory + position, position < experts, 15).to(tl.int32)
    ordered = tl.sort(tags * 256 + position, descending=False)
    groups = ordered >> 8
    expert = ordered & 255
    counts = tl.histogram(groups, 16, mask=position < experts)
    tag = tl.arange(0, 16)
    lengths = _group_anchor_lengths(counts, tag, windows)
    table_bytes: tl.constexpr = 0 if inline else 40
    starts = table_bytes + tl.cumsum(lengths, 0) - lengths
    required = table_bytes + tl.sum(lengths, 0) if windows > 1 else 0
    ranks = position - tl.gather(tl.cumsum(counts, 0) - counts, groups, 0)
    entry = (ranks << 4) | groups
    if inline and windows > 1:
        # With at most 63 experts the rank needs six bits, leaving six bits
        # in each directory word for a group count at a fixed expert index.
        entry |= tl.gather(counts, tl.minimum(expert, 15), 0) << 10
    tl.store(directory + expert, tl.where(required <= capacity, entry, 0), position < experts)
    tl.store(directory + experts, required)
    if windows > 1:
        if not inline:
            tl.store(arena + tag, starts | (counts << 16), (tag < 10) & (required <= capacity))
        partner = tl.gather(expert, tl.minimum(position + 1, block - 1), 0)
        has_partner = (ranks & 1 == 0) & (ranks + 1 < tl.gather(counts, groups, 0))
        tl.store(partners + expert, partner, (position < experts) & has_partner)


@triton.jit
def _grouped_anchor_codes(checkpoints, tails, expert, window, group, tokens: tl.constexpr,
                          experts: tl.constexpr, windows: tl.constexpr, block: tl.constexpr,
                          patch_layout: tl.constexpr):
    absolute, total = _anchors_from_tails(checkpoints, tails, expert, experts, windows, block, patch_layout)
    estimate = _anchor_predict(window, total, tokens)
    error = absolute - estimate
    minimum = tl.min(tl.where((window > 0) & (window < windows), error, 65536), 0)
    codes = tl.where(group >= 7, error - minimum, tl.where((group & 1) != 0, _anchor_zigzag(error), absolute))
    return codes, _anchor_zigzag(minimum), absolute


@triton.jit
def _write_grouped_anchors(checkpoints, tails, directory, arena, partners, tokens: tl.constexpr,
                           experts: tl.constexpr, windows: tl.constexpr, block: tl.constexpr,
                           capacity: tl.constexpr, sample_groups: tl.constexpr, patch_layout: tl.constexpr,
                           inline: tl.constexpr):
    expert = tl.program_id(0)
    required = tl.load(directory + experts).to(tl.int32)
    if required > capacity:
        absolute, _ = _anchors_from_tails(checkpoints, tails, expert, experts, windows, block, patch_layout)
        _write_balanced_tail_samples(arena, absolute, expert, experts, windows, block, sample_groups)
    else:
        entry = tl.load(directory + expert).to(tl.int32)
        group, rank = entry & 15, entry >> 4
        if inline:
            rank &= 63
        width = _grouped_anchor_width(group)
        shifted = group >= 7
        if shifted | (width != 0):
            if inline:
                tags = tl.arange(0, 16)
                counts = (tl.load(directory + tags, tags < 10, 0).to(tl.int32) >> 10)
                lengths = _group_anchor_lengths(counts, tags, windows)
                start = tl.sum(tl.where(tags < group, lengths, 0), 0)
                count = tl.load(directory + group).to(tl.int32) >> 10
            else:
                descriptor = tl.load(arena + group).to(tl.int32)
                start, count = descriptor & 65535, descriptor >> 16
            window = tl.arange(0, block)
            valid = (window > 0) & (window < windows)
            codes, header, _ = _grouped_anchor_codes(checkpoints, tails, expert, window, group,
                                                     tokens, experts, windows, block, patch_layout)
            dst = arena.to(tl.pointer_type(tl.uint8)) + start
            if shifted:
                tl.store(dst + 3 * rank, header)
                tl.store(dst + 3 * rank + 1, header >> 8)
                tl.store(dst + 3 * rank + 2, header >> 16)
                dst += 3 * count
            row = dst + (window - 1) * ((count * width + 7) // 8)
            if width == 4:
                if (rank & 1) == 0:
                    high = tl.full((block,), 0, tl.int32)
                    if rank + 1 < count:
                        partner = tl.load(partners + expert).to(tl.int32)
                        high, _, _ = _grouped_anchor_codes(checkpoints, tails, partner, window, group,
                                                           tokens, experts, windows, block, patch_layout)
                    tl.store(row + rank // 2, codes | (high << 4), valid)
            elif width != 0:
                element = row + rank * (width // 8)
                tl.store(element, codes, valid)
                if width == 16:
                    tl.store(element + 1, codes >> 8, valid)


@triton.jit
def _read_grouped_anchors(arena, directory, ends, prior_end, window, tokens: tl.constexpr, experts: tl.constexpr,
                          block: tl.constexpr, inline: tl.constexpr):
    expert = tl.arange(0, block)
    valid = expert < experts
    entry = tl.load(directory + expert, valid, 0).to(tl.int32)
    group, rank = entry & 15, entry >> 4
    width = _grouped_anchor_width(group)
    shifted = group >= 7
    if inline:
        tags = tl.arange(0, 16)
        counts = (tl.load(directory + tags, tags < 10, 0).to(tl.int32) >> 10)
        lengths = _group_anchor_lengths(counts, tags, (tokens + 511) // 512)
        start = tl.gather(tl.cumsum(lengths, 0) - lengths, group, 0)
        count = tl.gather(counts, group, 0)
        rank &= 63
    else:
        descriptor = tl.load(arena + group, valid & (shifted | (width > 0)), 0).to(tl.int32)
        start, count = descriptor & 65535, descriptor >> 16
    src = arena.to(tl.pointer_type(tl.uint8)) + start
    header_ptr = src + 3 * rank
    header = tl.load(header_ptr, valid & shifted, 0).to(tl.int32)
    header |= tl.load(header_ptr + 1, valid & shifted, 0).to(tl.int32) << 8
    header |= tl.load(header_ptr + 2, valid & shifted, 0).to(tl.int32) << 16
    bit = rank * width
    src += tl.where(shifted, 3 * count, 0) + (window - 1) * ((count * width + 7) // 8) + bit // 8
    low = tl.load(src, valid & (width > 0), 0).to(tl.int32)
    high = tl.load(src + 1, valid & (width == 16), 0).to(tl.int32)
    value = ((low | (high << 8)) >> (bit % 8)) & ((1 << width) - 1)
    predicted = shifted | ((group & 1) != 0)
    total = tl.load(ends + expert, valid & predicted, 0) - prior_end
    estimate = _anchor_predict(window, total, tokens)
    error = tl.where(shifted, value + _anchor_unzigzag(header), _anchor_unzigzag(value))
    return tl.where(predicted, estimate + error, value)


@triton.jit
def _read_anchors(ids, checkpoints, arena, directory, ends, prior_end, window,
                  size: tl.constexpr, experts: tl.constexpr, window_routes: tl.constexpr,
                  window_block: tl.constexpr, expert_block: tl.constexpr, capacity: tl.constexpr,
                  patch_layout: tl.constexpr, sample_groups: tl.constexpr, shifted: tl.constexpr,
                  unit_bytes: tl.constexpr, grouped: tl.constexpr, inline_groups: tl.constexpr):
    expert = tl.arange(0, expert_block)
    anchor = tl.full((expert_block,), 0, tl.int32)
    if window != 0:
        required = tl.load(directory + experts).to(tl.int32)
        if required <= capacity and grouped:
            anchor = _read_grouped_anchors(arena, directory, ends, prior_end, window, size // (window_routes // 512),
                                           experts, expert_block, inline_groups)
        elif required <= capacity:
            entry = tl.load(directory + expert, expert < experts, 0).to(tl.int32)
            offset = entry >> 3
            width = _anchor_width((entry >> 1) & 3)
            if shifted:
                use_shift = (entry & 7) == 7
                valid = use_shift & (expert < experts)
                if unit_bytes < 4:
                    header_bytes: tl.constexpr = 3 if unit_bytes == 1 else 4
                    src = arena.to(tl.pointer_type(tl.uint8)) + offset * unit_bytes
                    lo = tl.load(src, valid, 0).to(tl.int32)
                    mid = tl.load(src + 1, valid, 0).to(tl.int32)
                    hi = tl.load(src + 2, valid, 0).to(tl.int32)
                    header = lo | (mid << 8) | (hi << 16)
                    offset += use_shift.to(tl.int32) * (header_bytes // unit_bytes)
                else:
                    header = tl.load(arena + offset, valid, 0).to(tl.int32)
                    offset += use_shift.to(tl.int32)
                width = tl.where(use_shift, _anchor_width((header >> 17) & 3), width)
            bit = (window - 1) * width
            if unit_bytes < 4:
                src = arena.to(tl.pointer_type(tl.uint8)) + offset * unit_bytes + bit // 8
                low = tl.load(src, (expert < experts) & (width > 0), 0).to(tl.int32)
                high = tl.load(src + 1, (expert < experts) & (width == 16), 0).to(tl.int32)
                value = ((low | (high << 8)) >> (bit % 8)) & ((1 << width) - 1)
            else:
                word = tl.load(arena + offset + bit // 32, (expert < experts) & (width > 0), 0)
                value = ((word >> (bit % 32)) & ((1 << width) - 1)).to(tl.int32)
            predicted = (entry & 1) != 0
            if tl.sum(predicted.to(tl.int32), 0) > 0:
                total = tl.load(ends + expert, predicted & (expert < experts), 0) - prior_end
                top_k: tl.constexpr = window_routes // 512
                tokens: tl.constexpr = size // top_k
                estimate = _anchor_predict(window, total, tokens)
                error = _anchor_unzigzag(value)
                if shifted:
                    error = tl.where(use_shift, value + _anchor_unzigzag(header & 131071), error)
                value = tl.where(predicted, estimate + error, value)
            anchor = value
        else:
            if sample_groups:
                windows: tl.constexpr = (size + window_routes - 1) // window_routes
                # Invert floor(group * windows / sample_groups) to find the last sample.
                group = ((window + 1) * sample_groups - 1) // windows
                sample_window = group * windows // sample_groups
                slot = (group - 1) * experts + expert
                word = tl.load(arena + slot // 2, (group > 0) & (expert < experts), 0)
                anchor = ((word >> (16 * (slot & 1))) & 65535).to(tl.int32)
            else:
                sample = window // 4 - 1
                sample_window = (sample + 1) * 4
                word = tl.load(arena + (sample // 2) * experts + expert, (sample >= 0) & (expert < experts), 0)
                anchor = ((word >> (16 * (sample & 1))) & 65535).to(tl.int32)
            # Every preceding window is complete. Its checkpoints count the first
            # 384 tokens, leaving only the final 128 to count from borrowed IDs.
            local = tl.arange(0, 2 * window_block)
            for prior in range(sample_window, window):
                descriptor = tl.load(checkpoints + prior * experts + expert, expert < experts, 0)
                prefix, _ = _adaptive_checkpoint_prefix(descriptor, tl.full((), 6, tl.int32), patch_layout)
                valid = local < window_routes // 4
                selected = tl.load(ids + prior * window_routes + 3 * (window_routes // 4) + local, valid, 0)
                anchor += prefix + tl.histogram(selected.to(tl.int32), expert_block, mask=valid)
    return anchor


@triton.jit
def _checkpoint_rows(ids, checkpoints, anchors, anchor_directory, patches, patch_offsets, ends, start,
                     size: tl.constexpr, experts: tl.constexpr,
                     window_routes: tl.constexpr, window_block: tl.constexpr,
                     tile_routes: tl.constexpr, tile_block: tl.constexpr, expert_block: tl.constexpr,
                     packed: tl.constexpr, promotion_limit: tl.constexpr, anchor_capacity: tl.constexpr,
                     anchor_sample_groups: tl.constexpr, shifted_anchors: tl.constexpr, anchor_unit_bytes: tl.constexpr,
                     grouped_anchors: tl.constexpr, inline_anchor_groups: tl.constexpr):
    window = start // window_routes
    expert = tl.arange(0, expert_block)
    base = tl.load(ends + expert - 1, (0 < expert) & (expert < experts), 0)
    if anchors is not None:
        scan_routes: tl.constexpr = window_routes // 8
        section = (start % window_routes) // scan_routes
        address = window * experts + expert
        word = tl.load(checkpoints + address, expert < experts, 0)
        prefix, wide = _adaptive_checkpoint_prefix(word, section, promotion_limit != 0)
        if promotion_limit:
            if (section & 1) != 0:
                index = (word >> 26) & 31
                promoted = wide & (index != 0) & (expert < experts)
                if patch_offsets is None:
                    patch_base = window * promotion_limit
                else:
                    patch_base = tl.load(patch_offsets + window).to(tl.int32)
                patch = tl.load(patches + patch_base + index.to(tl.int32) - 1, promoted, 0)
                prefix += ((patch >> (7 * (section // 2))) & 127).to(tl.int32)
                wide &= ~promoted
        if anchor_directory is None:
            anchor = tl.load(anchors + address, expert < experts, 0).to(tl.int32)
        else:
            anchor = _read_anchors(ids, checkpoints, anchors, anchor_directory, ends, base, window,
                                   size, experts, window_routes, window_block, expert_block, anchor_capacity,
                                   promotion_limit != 0, anchor_sample_groups, shifted_anchors, anchor_unit_bytes,
                                   grouped_anchors, inline_anchor_groups)
        base += anchor + prefix
    elif packed:
        scan_routes: tl.constexpr = window_routes // 8
        word = tl.load(checkpoints + window * experts + expert, expert < experts, 0)
        base += _packed_checkpoint_count(word, (start % window_routes) // scan_routes)
    else:
        scan_routes: tl.constexpr = window_routes
        base += tl.load(checkpoints + (window - 1) * experts + expert,
                        (window > 0) & (expert < experts), 0).to(tl.int32)
    if tile_routes < scan_routes:
        prior_routes = start % scan_routes
        if prior_routes != 0:
            local = tl.arange(0, window_block)
            earlier = local < prior_routes
            prior = tl.load(ids + start - prior_routes + local, earlier, 0).to(tl.int32)
            base += tl.histogram(prior, expert_block, mask=earlier)
    selected, slot, occurrence = _stable_tile_order(ids, start, size, experts, tile_routes, tile_block)
    lookup = tl.minimum(selected, experts - 1)
    row = tl.gather(base, lookup, 0) + occurrence
    if anchors is not None:
        if (section & 1) != 0:
            needs_recount = (selected < experts) & tl.gather(wide.to(tl.int32), lookup, 0).to(tl.int1)
            if tl.sum(needs_recount.to(tl.int32)) != 0:
                local = tl.arange(0, window_block)
                previous = tl.load(ids + start - (start % scan_routes) - scan_routes + local, local < scan_routes, 0)
                extra = tl.histogram(previous.to(tl.int32), expert_block, mask=local < scan_routes)
                row += tl.where(needs_recount, tl.gather(extra, lookup, 0), 0)
    return slot, row, selected < experts


@triton.jit
def _expand_checkpoints(ids, checkpoints, anchors, anchor_directory, patches, patch_offsets, ends, destination,
                        size: tl.constexpr, top_k: tl.constexpr,
                        experts: tl.constexpr, window_routes: tl.constexpr, window_block: tl.constexpr,
                        tile_routes: tl.constexpr, tile_block: tl.constexpr, expert_block: tl.constexpr,
                        expert_order: tl.constexpr, packed: tl.constexpr, promotion_limit: tl.constexpr,
                        anchor_capacity: tl.constexpr, anchor_sample_groups: tl.constexpr, shifted_anchors: tl.constexpr,
                        anchor_unit_bytes: tl.constexpr, grouped_anchors: tl.constexpr, inline_anchor_groups: tl.constexpr):
    start = tl.program_id(0) * tile_routes
    slot, row, valid = _checkpoint_rows(ids, checkpoints, anchors, anchor_directory, patches, patch_offsets,
                                        ends, start, size, experts,
                                        window_routes, window_block, tile_routes, tile_block, expert_block,
                                        packed, promotion_limit, anchor_capacity, anchor_sample_groups, shifted_anchors,
                                        anchor_unit_bytes, grouped_anchors, inline_anchor_groups)
    if expert_order:
        tl.store(destination + row, (start + slot) // top_k, valid)
    else:
        tl.store(destination + start + slot, row, valid)


@triton.jit
def _combine_checkpoints(source, ids, checkpoints, anchors, anchor_directory, patches, patch_offsets, ends,
                         probs, output, source_stride,
                         tokens: tl.constexpr, top_k: tl.constexpr, experts: tl.constexpr,
                         expert_block: tl.constexpr, window_routes: tl.constexpr, window_block: tl.constexpr,
                         tile_tokens: tl.constexpr, tile_block: tl.constexpr, row_bits: tl.constexpr,
                         hidden: tl.constexpr, block: tl.constexpr, column_tiles: tl.constexpr,
                         packed: tl.constexpr, promotion_limit: tl.constexpr, anchor_capacity: tl.constexpr,
                         anchor_sample_groups: tl.constexpr, shifted_anchors: tl.constexpr, anchor_unit_bytes: tl.constexpr,
                         grouped_anchors: tl.constexpr, inline_anchor_groups: tl.constexpr):
    tile_routes: tl.constexpr = tile_tokens * top_k
    start = tl.program_id(0) * tile_routes
    slot, row, valid = _checkpoint_rows(ids, checkpoints, anchors, anchor_directory, patches, patch_offsets, ends, start,
                                        tokens * top_k, experts, window_routes, window_block,
                                        tile_routes, tile_block, expert_block,
                                        packed, promotion_limit, anchor_capacity, anchor_sample_groups, shifted_anchors,
                                        anchor_unit_bytes, grouped_anchors, inline_anchor_groups)
    # Reorder the local ranks into router slot order without writing an inverse map.
    ordered = tl.sort(tl.where(valid, (slot << row_bits) | row, 0x7fffffff), descending=False)
    token_in_tile = tl.arange(0, tile_tokens)
    token = tl.program_id(0) * tile_tokens + token_in_tile
    active = token < tokens
    for tile_offset in range(column_tiles):
        col = (tl.program_id(1) * column_tiles + tile_offset) * block + tl.arange(0, block)
        valid_out = active[:, None] & (col[None, :] < hidden)
        accum = tl.full((tile_tokens, block), 0, tl.float32)
        for i in tl.static_range(top_k):
            expert_row = tl.gather(ordered, token_in_tile * top_k + i, 0) & ((1 << row_bits) - 1)
            address = source + expert_row[:, None].to(tl.int64) * source_stride + col[None, :]
            value = tl.load(address, valid_out, 0)
            weight = tl.load(probs + token * top_k + i, active, 0)
            accum = tl.fma(value.to(tl.float32), weight[:, None].to(tl.float32), accum)
        tl.store(output + token[:, None].to(tl.int64) * hidden + col[None, :], accum, valid_out)


def prepare_checkpoints(ids, experts, *, window_tokens, packed=False, adaptive=False, promotion_limit=0,
                        shared_patch_capacity=0, tile_aware=False, coverage_aware=False, exchange_aware=False,
                        anchor_budget_words=None, balanced_anchors=False, shifted_anchors=False, byte_anchors=False,
                        tail_scratch=False, grouped_anchors=False, inline_anchor_groups=False, fused_scan=True,
                        clear=None):
    """Store local ranks at internal token boundaries and the global expert ends.

    clear (plain layout only) is a one-element counter that the counting launch sets to zero.

    fused_scan runs the window scan and the expert-end scan of the plain layout in one single-program launch
    when the count matrix has at most 4,096 entries.
    """
    if (ids.ndim != 2 or not ids.is_cuda or not ids.is_contiguous() or ids.dtype not in (torch.uint8, torch.int32, torch.int64)
            or not 1 <= ids.shape[0] <= 65536 or not 1 <= ids.shape[1] <= min(32, experts)
            or not 1 <= experts <= 256 or window_tokens not in (32, 64, 128, 256, 512)
            or (packed or adaptive) and window_tokens != 512 or packed and adaptive):
        raise ValueError("unsupported token-window checkpoint shape")
    if not 0 <= promotion_limit <= min(31, experts) or (promotion_limit and not adaptive):
        raise ValueError("patch slots require adaptive checkpoints and a limit of at most 31 experts")
    tokens, top_k = ids.shape
    windows = triton.cdiv(tokens, window_tokens)
    if (not 0 <= shared_patch_capacity <= windows * min(31, experts)
            or (shared_patch_capacity and (not adaptive or promotion_limit))):
        raise ValueError("a shared patch table requires adaptive checkpoints and an exclusive, valid capacity")
    if (tile_aware or coverage_aware) and not shared_patch_capacity:
        raise ValueError("tile-aware selection and coverage allocation require a shared patch table")
    if exchange_aware and not (tile_aware and coverage_aware):
        raise ValueError("patch exchange requires tile-aware selection and coverage allocation")
    if (balanced_anchors or shifted_anchors or byte_anchors or tail_scratch) and anchor_budget_words is None:
        raise ValueError("anchor layout options require a predictive anchor budget")
    if grouped_anchors and not (balanced_anchors and shifted_anchors and byte_anchors and tail_scratch):
        raise ValueError("grouped anchors require balanced fallback, byte encoding and tail counts")
    if inline_anchor_groups and not (grouped_anchors and 10 <= experts <= 63):
        raise ValueError("inline anchor counts require grouped anchors and 10 to 63 experts")
    anchor_sample_groups = 0
    anchor_unit_bytes = 4
    if anchor_budget_words is not None:
        samples = (windows - 1) // 4
        sampled_words = triton.cdiv(samples * experts, 2) if balanced_anchors else experts * triton.cdiv(samples, 2)
        if not adaptive or type(anchor_budget_words) is not int or not sampled_words <= anchor_budget_words <= 8192:
            raise ValueError("a predictive anchor budget must hold the sampled fallback and fit the directory")
        if balanced_anchors:
            anchor_sample_groups = min(windows, 1 + 2 * anchor_budget_words // experts)
        if grouped_anchors:
            anchor_unit_bytes = 1
        elif byte_anchors:
            anchor_unit_bytes = anchor_address_unit(anchor_budget_words)
    shape = (windows if packed or adaptive else windows - 1, experts)
    dtype = torch.uint32 if adaptive else torch.uint64 if packed else torch.uint16
    checkpoints = torch.empty(shape, dtype=dtype, device=ids.device)
    scratch_dtype = torch.uint8 if tail_scratch else torch.uint16
    anchors = torch.empty(shape, dtype=scratch_dtype, device=ids.device) if adaptive else None
    anchor_directory = None
    patch_offsets = None
    if shared_patch_capacity:
        patches = torch.empty(shared_patch_capacity, dtype=torch.uint32, device=ids.device)
        patch_offsets = torch.empty(windows + 1, dtype=torch.uint16, device=ids.device)
        promotion_limit = min(31, experts)
    else:
        patches = torch.empty((windows, promotion_limit), dtype=torch.uint32, device=ids.device) if promotion_limit else None
    ends = torch.empty(experts, dtype=torch.int32, device=ids.device)
    expert_block = triton.next_power_of_2(experts)
    window_routes = window_tokens * top_k
    anchor_block = triton.next_power_of_2(windows)
    with torch.cuda.device(ids.device):
        if adaptive:
            _adaptive_window_counts[(windows,)](ids, checkpoints, anchors, patches, patch_offsets,
                                                ids.numel(), experts, top_k, expert_block,
                                                triton.next_power_of_2(window_routes), promotion_limit, tail_scratch,
                                                num_warps=8)
            if shared_patch_capacity:
                coverage = None
                even_block = triton.next_power_of_2(256 * top_k)
                if coverage_aware:
                    coverage = torch.empty((windows, 32), dtype=torch.uint16 if exchange_aware else torch.uint8,
                                           device=ids.device)
                    _patch_coverage[(windows,)](ids, checkpoints, coverage, ids.numel(), experts, top_k,
                                                triton.next_power_of_2(8 * top_k), expert_block, even_block,
                                                exchange_aware and windows > 1)
                _allocate_patch_ranges[(1,)](patch_offsets, coverage, windows, shared_patch_capacity,
                                              triton.next_power_of_2(windows), exchange_aware)
                del coverage
                _write_shared_patches[(windows,)](ids, checkpoints, patches, patch_offsets, ids.numel(),
                                                  experts, top_k, expert_block, even_block,
                                                  tile_aware, num_warps=8 if tile_aware else 4)
            if not tail_scratch:
                _scan_block_counts[(experts,)](anchors, ends, experts, windows, anchor_block, False)
            if anchor_budget_words is not None:
                anchor_directory = torch.empty(experts + 1, dtype=torch.uint16, device=ids.device)
                arena = torch.empty(anchor_budget_words, dtype=torch.uint32, device=ids.device)
                capacity = arena.nbytes // anchor_unit_bytes
                _plan_anchors[(experts,)](checkpoints, anchors, ends, anchor_directory, tokens, experts, windows,
                                          anchor_block, shifted_anchors, anchor_unit_bytes, tail_scratch,
                                          promotion_limit != 0, grouped_anchors)
                if grouped_anchors:
                    partners = torch.empty(experts, dtype=torch.uint8, device=ids.device)
                    _index_grouped_anchors[(1,)](anchor_directory, arena, partners, experts, windows, capacity,
                                                 expert_block, inline_anchor_groups)
                    if windows > 1:
                        _write_grouped_anchors[(experts,)](checkpoints, anchors, anchor_directory, arena, partners,
                                                           tokens, experts, windows, anchor_block, capacity,
                                                           anchor_sample_groups, promotion_limit != 0, inline_anchor_groups)
                else:
                    _index_anchors[(1,)](anchor_directory, experts, capacity, expert_block)
                    _write_anchors[(experts,)](checkpoints, anchors, ends, anchor_directory, arena, tokens, experts, windows,
                                               triton.next_power_of_2(max(1, windows // 2)), capacity,
                                               anchor_sample_groups, shifted_anchors, anchor_unit_bytes, anchor_block,
                                               tail_scratch, promotion_limit != 0)
                anchors = arena
        elif packed:
            _packed_window_counts[(windows,)](ids, checkpoints, ids.numel(), experts, top_k,
                                              expert_block, triton.next_power_of_2(window_routes), num_warps=8)
            _scan_block_counts[(experts,)](checkpoints, ends, experts, windows, triton.next_power_of_2(windows), True)
        else:
            _window_counts[(windows,)](ids, checkpoints, ends, ends if clear is None else clear, ids.numel(),
                                       experts, window_routes, windows, expert_block,
                                       triton.next_power_of_2(window_routes), clear is not None)
            window_block = triton.next_power_of_2(max(1, windows - 1))
            if fused_scan and window_block * expert_block <= 4096:  # one program holds the whole count matrix; larger ones are slower
                _scan_counts[(1,)](checkpoints, ends, experts, windows, window_block, expert_block)
                return CheckpointRoute(ends, checkpoints, window_tokens)
            if windows > 1:
                _scan_checkpoints[(experts,)](checkpoints, ends, experts, windows, triton.next_power_of_2(windows - 1))
        _scan_ends[(1,)](ends, experts, expert_block)
    return CheckpointRoute(ends, checkpoints, window_tokens, packed, anchors, patches, patch_offsets, anchor_directory,
                           anchor_sample_groups, shifted_anchors, anchor_unit_bytes, grouped_anchors, inline_anchor_groups)


@triton.jit
def _expand_pairwise(ids, checkpoints, ends, destination, size: tl.constexpr, top_k: tl.constexpr,
                     experts: tl.constexpr, window_routes: tl.constexpr, window_block: tl.constexpr,
                     tile_routes: tl.constexpr, tile_block: tl.constexpr, expert_block: tl.constexpr,
                     expert_order: tl.constexpr):
    """Plain checkpoints only: rank a tile by counting equal earlier IDs instead of sorting it."""
    start = tl.program_id(0) * tile_routes
    local = tl.arange(0, tile_block)
    index = start + local
    valid = (local < tile_routes) & (index < size)
    selected = tl.load(ids + index, valid, 0).to(tl.int32)
    selected = tl.where(valid, selected, experts + local)  # padding never matches an expert or other padding
    window = start // window_routes
    expert = tl.arange(0, expert_block)
    base = tl.load(ends + expert - 1, (0 < expert) & (expert < experts), 0)
    base += tl.load(checkpoints + (window - 1) * experts + expert, (window > 0) & (expert < experts), 0).to(tl.int32)
    if tile_routes < window_routes:
        prior_routes = start % window_routes
        if prior_routes != 0:
            earlier_local = tl.arange(0, window_block)
            earlier = earlier_local < prior_routes
            prior = tl.load(ids + start - prior_routes + earlier_local, earlier, 0).to(tl.int32)
            base += tl.histogram(prior, expert_block, mask=earlier)
    same = (selected[None, :] == selected[:, None]) & (local[None, :] < local[:, None])
    occurrence = tl.sum(same.to(tl.int32), axis=1)
    row = tl.gather(base, tl.minimum(selected, experts - 1), 0) + occurrence
    if expert_order:
        tl.store(destination + row, index // top_k, valid)
    else:
        tl.store(destination + index, row, valid)


def expand_checkpoints(ids, route, destination, *, expert_order, tile_tokens=None, pairwise=False):
    """Recount the original token-by-slot IDs to materialize either stable map.

    tile_tokens defaults to min(window, 1024 // top_k rounded down to a power of two).
    "auto" targets about four programs per SM: the largest power of two not above
    tokens / (4 * SMs), clamped to [window / 16, min(window, 128)] and at least 1.
    """
    _, top_k = ids.shape
    experts = route.offsets.numel()
    window_routes = route.window_tokens * top_k
    scan_routes = window_routes // 8 if route.packed or route.anchors is not None else window_routes
    promotion_limit = 31 if route.patch_offsets is not None else (0 if route.patches is None else route.patches.shape[1])
    if tile_tokens == "auto":
        tokens = ids.shape[0]
        sms = torch.cuda.get_device_properties(ids.device).multi_processor_count
        target = max(1, tokens // (4 * sms))
        tile_tokens = 1 << (target.bit_length() - 1)
        tile_tokens = max(1, min(max(tile_tokens, route.window_tokens // 16), route.window_tokens, 128))
    elif tile_tokens is None:
        tile_tokens = min(route.window_tokens, 1 << ((1024 // top_k).bit_length() - 1))
    tile_routes = tile_tokens * top_k
    capacity = 0 if route.anchor_directory is None else route.anchors.nbytes // route.anchor_unit_bytes
    if pairwise:
        if route.packed or route.anchors is not None or tile_routes > 256:
            raise ValueError("pairwise ranking needs plain checkpoints and at most 256 routes per tile")
        with torch.cuda.device(ids.device):
            _expand_pairwise[(triton.cdiv(ids.numel(), tile_routes),)](
                ids, route.checkpoints, route.offsets, destination, ids.numel(), top_k, experts, window_routes,
                triton.next_power_of_2(window_routes), tile_routes, triton.next_power_of_2(tile_routes),
                triton.next_power_of_2(experts), expert_order)
        return destination
    with torch.cuda.device(ids.device):
        _expand_checkpoints[(triton.cdiv(ids.numel(), tile_routes),)](
            ids, route.checkpoints, route.anchors, route.anchor_directory, route.patches, route.patch_offsets, route.offsets,
            destination, ids.numel(), top_k, experts,
            window_routes, triton.next_power_of_2(scan_routes), tile_routes, triton.next_power_of_2(tile_routes),
            triton.next_power_of_2(experts), expert_order, route.packed, promotion_limit, capacity,
            route.anchor_sample_groups, route.shifted_anchors, route.anchor_unit_bytes, route.grouped_anchors,
            route.inline_anchor_groups,
        )
    return destination


def combine_checkpoints(source, ids, probabilities, route, *, tile_tokens=8, block=128, column_tiles=4):
    """Reconstruct each tile's ranks and reduce its expert rows in one launch."""
    if tile_tokens not in (1, 2, 4, 8, 16) or block not in (64, 128, 256) or column_tiles < 1:
        raise ValueError("unsupported checkpoint combine tile")
    tokens, top_k = ids.shape
    experts = route.offsets.numel()
    hidden = source.shape[1]
    output = source.new_empty((tokens, hidden))
    if not hidden:
        return output
    window_routes = route.window_tokens * top_k
    scan_routes = window_routes // 8 if route.packed or route.anchors is not None else window_routes
    promotion_limit = 31 if route.patch_offsets is not None else (0 if route.patches is None else route.patches.shape[1])
    capacity = 0 if route.anchor_directory is None else route.anchors.nbytes // route.anchor_unit_bytes
    with torch.cuda.device(ids.device):
        _combine_checkpoints[(triton.cdiv(tokens, tile_tokens), triton.cdiv(hidden, block * column_tiles))](
            source, ids, route.checkpoints, route.anchors, route.anchor_directory, route.patches, route.patch_offsets,
            route.offsets,
            probabilities, output, source.stride(0),
            tokens, top_k, experts, triton.next_power_of_2(experts), window_routes,
            triton.next_power_of_2(scan_routes), tile_tokens, triton.next_power_of_2(tile_tokens * top_k),
            (ids.numel() - 1).bit_length(), hidden, block, min(column_tiles, triton.cdiv(hidden, block)), route.packed,
            promotion_limit, capacity, route.anchor_sample_groups, route.shifted_anchors, route.anchor_unit_bytes,
            route.grouped_anchors, route.inline_anchor_groups,
        )
    return output
