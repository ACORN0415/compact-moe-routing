"""Plan compact 256-sample assignment trees on CUDA."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from experiments.compact_moe_route.alphabet_builder import _width
from experiments.compact_moe_route.packed_inverse import _unpack_row
from experiments.compact_moe_route.windowed_inverse import _ef_cutoff_layout, prepare_windowed_inverse


class AlphabetTreePlan(NamedTuple):
    inverse: torch.Tensor
    windows: torch.Tensor
    offsets: torch.Tensor
    totals: torch.Tensor


@triton.jit
def _histograms(ids, prefix, inverse, size: tl.constexpr, window: tl.constexpr,
                alphabet: tl.constexpr):
    group = tl.program_id(0)
    slot = group * window + tl.arange(0, window)
    valid = slot < size
    expert = tl.load(ids + slot, valid, 0).to(tl.int32)
    histogram = tl.histogram(expert, alphabet, mask=valid)
    symbol = tl.arange(0, alphabet)
    # Prefer lower expert IDs on equal frequencies.
    records = tl.sort((window - histogram) * alphabet + symbol, descending=False)
    sorted_expert = records % alphabet
    count = window - records // alphabet
    active = tl.sum(count != 0, 0)
    tl.store(prefix + group * alphabet + symbol, tl.cumsum(count))
    tl.store(prefix + tl.num_programs(0) * alphabet + group, active)
    tl.store(inverse + group * alphabet + sorted_expert, symbol)


@triton.jit
def _leaf_words(count, symbols, rank_bits: tl.constexpr):
    return 1 + tl.cdiv(count * (_width(tl.maximum(symbols - 1, 0)) + rank_bits), 32)


@triton.jit
def _branch_words(count, implicit_offsets: tl.constexpr):
    return (1 if implicit_offsets else 3) + 2 * tl.cdiv(count, 64) + tl.cdiv(count, 512)


@triton.jit
def _before(prefix, label):
    return tl.load(prefix + label - 1, label > 0, 0).to(tl.int32)


@triton.jit
def _shallow_plan(prefix, first, last, before, after, valid, rank_bits: tl.constexpr, implicit_offsets: tl.constexpr):
    option = tl.arange(0, 16)
    power = 1 << (option % 8)
    cut = tl.where(option[None, :] < 8, first[:, None] + power[None, :], last[:, None] - power[None, :])
    usable = valid[:, None] & (cut > first[:, None]) & (cut < last[:, None])
    center = tl.load(prefix + cut - 1, usable, 0).to(tl.int32)
    branch = (_branch_words(after - before, implicit_offsets)[:, None]
              + _leaf_words(center - before[:, None], cut - first[:, None], rank_bits)
              + _leaf_words(after[:, None] - center, last[:, None] - cut, rank_bits))
    options = tl.where(usable, branch, 0x7fffffff)
    cheapest = tl.min(options, 1)
    # An equal-cost leaf wins. Equal-cost splits use the first label.
    leaf = _leaf_words(after - before, last - first, rank_bits)
    chosen = tl.min(tl.where(options == cheapest[:, None], cut, 0x7fffffff), 1)
    return tl.minimum(leaf, cheapest), tl.where(cheapest < leaf, chosen, 0)


@triton.jit
def _plan(prefix, windows, size: tl.constexpr, window: tl.constexpr, alphabet: tl.constexpr,
          expert_bits: tl.constexpr, rank_bits: tl.constexpr, implicit_offsets: tl.constexpr):
    group = tl.program_id(0)
    active = tl.load(prefix + tl.num_programs(0) * alphabet + group).to(tl.int32)
    prefix += group * alphabet
    count = tl.minimum(size - group * window, window)
    option = tl.arange(0, 16)
    power = 1 << (option % 8)
    cut = tl.where(option < 8, power, active - power)
    valid = (cut > 0) & (cut < active)
    center = tl.load(prefix + cut - 1, valid, 0).to(tl.int32)
    zero = tl.full((16,), 0, tl.int32)
    left_words, left_cut = _shallow_plan(prefix, zero, cut, zero, center, valid, rank_bits, implicit_offsets)
    right_words, right_cut = _shallow_plan(prefix, cut, zero + active, center, zero + count, valid, rank_bits,
                                           implicit_offsets)
    branch = tl.where(valid, _branch_words(count, implicit_offsets) + left_words + right_words, 0x7fffffff)
    cheapest = tl.min(branch, 0)
    leaf = _leaf_words(count, active, rank_bits)
    root = tl.min(tl.where(branch == cheapest, cut, 0x7fffffff), 0)
    # Mirrored splits can produce duplicate cuts. Their child plans agree.
    left = tl.max(tl.where(cut == root, left_cut, 0), 0)
    right = tl.max(tl.where(cut == root, right_cut, 0), 0)
    tree = tl.cdiv(active, 4) + tl.minimum(leaf, cheapest)
    raw = tl.cdiv(count * (expert_bits + rank_bits), 32)
    encoded = tree < raw
    split = encoded & (cheapest < leaf)
    root = tl.where(split, root, 0)
    left = tl.where(split, left, 0)
    right = tl.where(split, right, 0)
    left_count = _before(prefix, root)
    left_low = _before(prefix, left)
    right_low = tl.where(right > 0, _before(prefix, right) - left_count, 0)
    out = windows + 5 * group
    tl.store(out, tl.where(encoded, tree, raw))
    tl.store(out + 1, tl.where(encoded, active, 0))
    # A split label and the population below it both fit in 16 bits.
    tl.store(out + 2, root | (left_count << 16))
    tl.store(out + 3, left | (left_low << 16))
    tl.store(out + 4, right | (right_low << 16))


@triton.jit
def _offsets(windows, offsets, totals, groups: tl.constexpr, raw: tl.constexpr, block: tl.constexpr,
             implicit_offsets: tl.constexpr):
    group = tl.arange(0, block)
    length = tl.load(windows + 5 * group, group < groups, 0)
    headers: tl.constexpr = (1 if implicit_offsets else 2) * groups
    tl.store(offsets + group, headers + tl.cumsum(length) - length, group < groups)
    total = headers + tl.sum(length, 0)
    tl.store(totals, tl.minimum(total, raw))
    tl.store(totals + 1, total < raw)


def plan_alphabet_tree(ids, experts, rank_bits, window, *, implicit_offsets=False):
    """Return per-window plans and exact packed offsets without a host size read."""
    if (not ids.is_cuda or not ids.is_contiguous() or not ids.numel()
            or ids.dtype not in (torch.int32, torch.int64)):
        raise ValueError("planning requires nonempty contiguous CUDA IDs")
    if not 1 <= experts <= 256 or window not in (2048, 16384) or rank_bits not in (2, 3):
        raise ValueError("unsupported expert count, window size or residue width")
    size = ids.numel()
    groups = triton.cdiv(size, window)
    bits = (experts - 1).bit_length()
    plain_words = triton.cdiv(size * (bits + rank_bits), 32)
    if implicit_offsets and plain_words >= 1 << 23:
        raise ValueError("plain assignments exceed the packed offset range")
    alphabet = 1 << bits
    prefix = torch.empty(groups * (alphabet + 1), device=ids.device, dtype=torch.uint16)
    inverse = torch.empty((groups, alphabet), device=ids.device, dtype=torch.uint8)
    windows = torch.empty((groups, 5), device=ids.device, dtype=torch.int32)
    offsets = torch.empty(groups, device=ids.device, dtype=torch.int32)
    totals = torch.empty(2, device=ids.device, dtype=torch.int32)
    _histograms[(groups,)](ids, prefix, inverse, size, window, alphabet, num_warps=8)
    _plan[(groups,)](prefix, windows, size, window, alphabet, bits, rank_bits, implicit_offsets, num_warps=4)
    del prefix
    _offsets[(1,)](windows, offsets, totals, groups, plain_words, triton.next_power_of_2(groups), implicit_offsets)
    return AlphabetTreePlan(inverse, windows, offsets, totals)


@triton.jit
def _child_words(first, last, cut, count, low_count, rank_bits: tl.constexpr, implicit_offsets: tl.constexpr):
    return tl.where(cut > 0, _branch_words(count, implicit_offsets) + _leaf_words(low_count, cut - first, rank_bits)
                    + _leaf_words(count - low_count, last - cut, rank_bits),
                    _leaf_words(count, last - first, rank_bits))


@triton.jit
def _pack(words, start, ordinal, width, value, valid):
    bit = ordinal * width
    shift = bit % 32
    address = words + start + bit // 32
    tl.atomic_or(address, value << shift, valid, sem="relaxed")
    tl.atomic_or(address + 1, value >> ((32 - shift) & 31), valid & (shift + width > 32), sem="relaxed")


@triton.jit
def _code(source, ids, index, valid, expert_bits: tl.constexpr, rank_bits: tl.constexpr,
          separate: tl.constexpr):
    if separate:
        expert = tl.load(ids + index, valid, 0).to(tl.uint32)
        return (expert << rank_bits) | _unpack_row(source, index, valid, rank_bits)
    else:
        return _unpack_row(source, index, valid, expert_bits + rank_bits)


@triton.jit
def _emit_branch(words, start, count, low, high, ordinal, population, inside, take_high, implicit_offsets: tl.constexpr):
    descriptor = count.to(tl.uint32) | 0x80000000
    if implicit_offsets:
        descriptor |= (high - start).to(tl.uint32) << 15
    else:
        tl.store(words + start + 1, low)
        tl.store(words + start + 2, high)
    tl.store(words + start, descriptor)
    bitmap = words + start + (1 if implicit_offsets else 3)
    tl.atomic_or(bitmap + ordinal // 32, tl.full(ordinal.shape, 1, tl.uint32) << (ordinal % 32),
                 take_high, sem="relaxed")
    middle = (ordinal % 256) == 128
    tail = (ordinal == count - 1) & ((ordinal % 256) < 128)
    sample = ordinal // 256
    prefix_value = population - tl.where(middle, take_high.to(tl.int32), 0)
    tl.atomic_or(bitmap + 2 * tl.cdiv(count, 64) + sample // 2,
                 prefix_value.to(tl.uint32) << (16 * (sample % 2)),
                 inside & (middle | tail), sem="relaxed")


@triton.jit
def _emit_window(words, start, root, left, right, active, count, left_count, left_low, right_low,
                 label, residue, valid, local, window: tl.constexpr, rank_bits: tl.constexpr,
                 implicit_offsets: tl.constexpr):
    if root == 0:
        leaf_width = _width(active - 1)
        tl.store(words + start, leaf_width)
        _pack(words, start + 1, local, leaf_width + rank_bits, ((label << rank_bits) | residue).to(tl.uint32), valid)
    else:
        on_left = label < root
        leaf = tl.where(on_left, ((left > 0) & (label >= left)).to(tl.int32),
                        2 + ((right > 0) & (label >= right)).to(tl.int32))
        # Four independent counters fit in a word without carrying into a neighboring field.
        counter_bits: tl.constexpr = 15 if window == 16384 else 12
        counter_mask: tl.constexpr = (1 << counter_bits) - 1
        unit = tl.full(local.shape, 1, tl.uint64) << (leaf * counter_bits)
        counts = tl.cumsum(tl.where(valid, unit, 0))
        pop0 = (counts & counter_mask).to(tl.int32)
        pop1 = ((counts >> counter_bits) & counter_mask).to(tl.int32)
        pop2 = ((counts >> (2 * counter_bits)) & counter_mask).to(tl.int32)
        pop3 = ((counts >> (3 * counter_bits)) & counter_mask).to(tl.int32)
        low = start + _branch_words(count, implicit_offsets)
        high = low + _child_words(0, root, left, left_count, left_low, rank_bits, implicit_offsets)
        _emit_branch(words, start, count, low, high, local, pop2 + pop3, valid, valid & ~on_left, implicit_offsets)

        first1 = tl.where(left > 0, left, root)
        first3 = tl.where(right > 0, right, active)
        leaf0 = low + tl.where(left > 0, _branch_words(left_count, implicit_offsets), 0)
        leaf1 = leaf0 + _leaf_words(left_low, first1, rank_bits)
        leaf2 = high + tl.where(right > 0, _branch_words(count - left_count, implicit_offsets), 0)
        leaf3 = leaf2 + _leaf_words(right_low, first3 - root, rank_bits)
        if left > 0:
            _emit_branch(words, low, left_count, leaf0, leaf1, pop0 + pop1 - 1, pop1,
                         valid & on_left, valid & (leaf == 1), implicit_offsets)
        if right > 0:
            _emit_branch(words, high, count - left_count, leaf2, leaf3, pop2 + pop3 - 1, pop3,
                         valid & ~on_left, valid & (leaf == 3), implicit_offsets)

        width0 = _width(first1 - 1)
        width1 = _width(tl.maximum(root - first1 - 1, 0))
        width2 = _width(first3 - root - 1)
        width3 = _width(tl.maximum(active - first3 - 1, 0))
        tl.store(words + leaf0, width0)
        tl.store(words + leaf1, width1 | (first1 << 8), left > 0)
        tl.store(words + leaf2, width2 | (root << 8))
        tl.store(words + leaf3, width3 | (first3 << 8), right > 0)
        low_half = leaf < 2
        first = tl.where(low_half, tl.where(leaf == 0, 0, first1), tl.where(leaf == 2, root, first3))
        offset = tl.where(low_half, tl.where(leaf == 0, leaf0, leaf1), tl.where(leaf == 2, leaf2, leaf3))
        width = tl.where(low_half, tl.where(leaf == 0, width0, width1), tl.where(leaf == 2, width2, width3))
        ordinal = ((counts >> (leaf * counter_bits)) & counter_mask).to(tl.int32) - 1
        value = (((label - first) << rank_bits) | residue).to(tl.uint32)
        _pack(words, offset + 1, ordinal, width + rank_bits, value, valid)


@triton.jit
def _emit_node(source, ids, words, inverse, group, node, start, active, root, left, right, count,
               left_count, left_low, right_low, index, valid,
               alphabet: tl.constexpr, expert_bits: tl.constexpr, rank_bits: tl.constexpr, separate: tl.constexpr,
               implicit_offsets: tl.constexpr):
    # Resolve the at-most-two edges from the root in heap order.
    first, last, cut = tl.full((), 0, tl.int32), active, root
    present = (node == 0) | (root > 0)
    low_count = left_count
    if node > 0:
        root_left = (node == 1) | (node == 3) | (node == 4)
        start += _branch_words(count, implicit_offsets)
        start += tl.where(root_left, 0, _child_words(0, root, left, left_count, left_low, rank_bits, implicit_offsets))
        first = tl.where(root_left, 0, root)
        last = tl.where(root_left, root, active)
        cut = tl.where(root_left, left, right)
        count = tl.where(root_left, left_count, count - left_count)
        low_count = tl.where(root_left, left_low, right_low)
        if node >= 3:
            present &= cut > 0
            start += _branch_words(count, implicit_offsets)
            child_left = (node == 3) | (node == 5)
            start += tl.where(child_left, 0, _leaf_words(low_count, cut - first, rank_bits))
            first = tl.where(child_left, first, cut)
            last = tl.where(child_left, cut, last)
            cut = tl.full((), 0, tl.int32)
    if present:
        code = _code(source, ids, index, valid, expert_bits, rank_bits, separate)
        expert = code >> rank_bits
        label = tl.load(inverse + alphabet * group + expert, valid, 0).to(tl.int32)
        inside = valid & (label >= first) & (label < last)
        ordinal = tl.cumsum(inside.to(tl.int32)) - 1
        if cut == 0:
            width = _width(last - first - 1)
            tl.store(words + start, width | (first << 8))
            value = (((label - first) << rank_bits) | (code & ((1 << rank_bits) - 1))).to(tl.uint32)
            _pack(words, start + 1, ordinal, width + rank_bits, value, inside)
        else:
            low = start + _branch_words(count, implicit_offsets)
            high = low + _child_words(first, cut, tl.where(node == 0, left, 0), low_count,
                                      tl.where(node == 0, left_low, 0), rank_bits, implicit_offsets)
            take_high = inside & (label >= cut)
            population = tl.cumsum(take_high.to(tl.int32))
            _emit_branch(words, start, count, low, high, ordinal, population, inside, take_high, implicit_offsets)


@triton.jit
def _emit(source, ids, words, inverse, windows, offsets, totals, size: tl.constexpr,
          window: tl.constexpr, alphabet: tl.constexpr, expert_bits: tl.constexpr, rank_bits: tl.constexpr,
          separate: tl.constexpr, bounded: tl.constexpr, fused: tl.constexpr, implicit_offsets: tl.constexpr,
          budget_words: tl.constexpr):
    group, node = tl.program_id(0), tl.program_id(1)
    plan = windows + 5 * group
    active = tl.load(plan + 1)
    start = tl.load(offsets + group)
    if bounded:
        compressed = tl.load(totals + 1) != 0
        used = tl.load(totals)
        if budget_words:
            compressed &= used <= budget_words
        # The first word selects the format and records the tree body length when recoded.
        tl.store(words, tl.where(compressed, used, 0), (group == 0) & (node == 0))
        words += 1
        active = tl.where(compressed, active, 0)
        fallback_bits: tl.constexpr = rank_bits if budget_words else expert_bits + rank_bits
        start = tl.where(compressed, start, group * (window * fallback_bits // 32))
    else:
        compressed = True
    local = tl.arange(0, window)
    index = group * window + local
    valid = index < size
    if active == 0:
        if node == 0:
            if implicit_offsets:
                tl.store(words + group, start, compressed)
            else:
                tl.store(words + 2 * group, start, compressed)
                tl.store(words + 2 * group + 1, 0, compressed)
            if budget_words and not compressed:
                if separate:
                    # Residues already have the fallback layout.
                    tile_words: tl.constexpr = window * rank_bits // 32
                    addresses = start + tl.arange(0, triton.next_power_of_2(tile_words))
                    mask = ((addresses < tl.cdiv(size * rank_bits, 32))
                            & (addresses < start + tile_words))
                    tl.store(words + addresses, tl.load(source + addresses, mask, 0), mask)
                else:
                    code = _unpack_row(source, index, valid, expert_bits + rank_bits)
                    _pack(words, start, local, rank_bits, (code & ((1 << rank_bits) - 1)), valid)
            else:
                code = _code(source, ids, index, valid, expert_bits, rank_bits, separate)
                _pack(words, start, local, expert_bits + rank_bits, code, valid)
    else:
        root_entry, left_entry, right_entry = tl.load(plan + 2), tl.load(plan + 3), tl.load(plan + 4)
        root, left, right = root_entry & 65535, left_entry & 65535, right_entry & 65535
        left_count, left_low, right_low = root_entry >> 16, left_entry >> 16, right_entry >> 16
        count = tl.minimum(size - group * window, window)
        dictionary = start * 4
        root_start = start + tl.cdiv(active, 4)
        if node == 0:
            if implicit_offsets:
                tl.store(words + group, (active.to(tl.uint32) << 23) | start.to(tl.uint32))
            else:
                tl.store(words + 2 * group, root_start)
                tl.store(words + 2 * group + 1, dictionary)
            expert_id = tl.arange(0, alphabet)
            mapped = tl.load(inverse + group * alphabet + expert_id).to(tl.int32)
            tl.store(words.to(tl.pointer_type(tl.uint8)) + dictionary + mapped, expert_id, mapped < active)
        if fused:
            code = _code(source, ids, index, valid, expert_bits, rank_bits, separate)
            expert = code >> rank_bits
            label = tl.load(inverse + alphabet * group + expert, valid, 0).to(tl.int32)
            _emit_window(words, root_start, root, left, right, active, count, left_count, left_low, right_low, label,
                         code & ((1 << rank_bits) - 1), valid, local, window, rank_bits, implicit_offsets)
        else:
            _emit_node(source, ids, words, inverse, group, node, root_start, active, root, left, right, count,
                       left_count, left_low, right_low, index, valid, alphabet, expert_bits, rank_bits, separate,
                       implicit_offsets)


def centered_cutoff_bytes(tokens, top_k, experts, rank_bits):
    """Space costs excluding the shared assignment data and expert ends."""
    count = (tokens * top_k - 1) >> rank_bits
    if count < 1:
        raise ValueError("cutoff byte comparison requires at least one cutoff")
    universe = experts * triton.cdiv(tokens, 1 << rank_bits)
    low, high, samples, dtype, _ = _ef_cutoff_layout(universe, count, 16, 0, True)
    ef16 = 4 * (triton.cdiv(count * low, 32) + triton.cdiv(high, 32)) + dtype.itemsize * samples
    words = triton.cdiv(universe, 32)
    bitmap4 = 4 * words + (2 if count <= 65535 else 4) * triton.cdiv(words, 4)
    return ef16, bitmap4


def prepare_alphabet_tree(ids, experts, *, rank_bits, window, separate_residues=True, bounded=False, fused=False,
                          cutoff="ef16", implicit_offsets=False, assignment_budget_words=None):
    """Build a centered CUDA tree with exact eager allocation or a graph-safe arena.

    The optional assignment budget counts 32-bit words before the header and
    cutoff index. Budgeted routes require the original, unchanged IDs at lookup.
    """
    if ids.ndim != 2 or experts < 2 or not ids.numel() or not 1 <= ids.shape[1] <= min(experts, 32):
        raise ValueError("the shared cutoff route requires token-by-top-k IDs and at least two experts")
    if rank_bits not in (2, 3) or ids.numel() <= (1 << rank_bits):
        raise ValueError("centered trees require residue width 2 or 3 and at least one cutoff")
    bits = (experts - 1).bit_length()
    plain_words = triton.cdiv(ids.numel() * (bits + rank_bits), 32)
    budget_words = 0
    if assignment_budget_words is not None:
        residue_words = triton.cdiv(ids.numel() * rank_bits, 32)
        if (not bounded or type(assignment_budget_words) is not int
                or not residue_words <= assignment_budget_words <= plain_words):
            raise ValueError("a bounded assignment budget must fit at least the residues and at most the plain route")
        budget_words = assignment_budget_words
    if cutoff == "smallest":
        ef16, bitmap4 = centered_cutoff_bytes(*ids.shape, experts, rank_bits)
        cutoff = "bitmap4" if bitmap4 < ef16 else "ef16"
    tile_routes = ids.shape[1] << ((256 // ids.shape[1]).bit_length() - 1)
    separate_residues = separate_residues and tile_routes * rank_bits % 32 == 0
    options = dict(rank_bits=rank_bits, tiles_per_window=8)
    if cutoff == "ef16":
        options.update(ef_cutoffs=16, ef_bidirectional=True, ef_count_samples=True, ef_low_probes=8)
    elif cutoff == "bitmap4":
        options["bitmap_cutoffs"] = 4
    else:
        raise ValueError("cutoff must be ef16, bitmap4 or smallest")
    with torch.cuda.device(ids.device):
        plan = plan_alphabet_tree(ids, experts, rank_bits, window, implicit_offsets=implicit_offsets)
        if bounded:
            words = 1 + (budget_words or plain_words)
        else:
            words, compressed = plan.totals.tolist()
            if not compressed:
                del plan
                return prepare_windowed_inverse(ids, experts, **options)
        if separate_residues:
            base, source = prepare_windowed_inverse(ids, experts, **options, _residue_only=True)
        else:
            base = prepare_windowed_inverse(ids, experts, **options)
            source = base.words
        arena = torch.zeros(words, device=ids.device, dtype=torch.uint32)
        _emit[(plan.offsets.numel(), 1 if fused else 7)](source, ids, arena,
                                        plan.inverse, plan.windows, plan.offsets, plan.totals,
                                        ids.numel(), window, 1 << bits, bits, rank_bits, separate_residues,
                                        bounded, fused, implicit_offsets, budget_words, num_warps=8)
    flags = abs(base.cutoff_interval) | ((window.bit_length() - 1) << 11)
    flags |= (1 << 17) | (1 << 18) | (1 << 19) | (1 << 20)
    if bounded:
        flags |= 1 << 21
    if implicit_offsets:
        flags |= 1 << 22
    if budget_words:
        flags |= 1 << 23
    return base._replace(words=arena, cutoff_interval=-flags)
