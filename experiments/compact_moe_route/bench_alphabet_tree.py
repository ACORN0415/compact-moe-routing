"""Compare two-level frequency partitions for slot-ordered routing codes."""

import argparse
import csv
import struct
import sys
from functools import lru_cache, partial
from pathlib import Path

import numpy as np

from experiments.compact_moe_route.bench_cutoff_alphabet import check as check_flat
from experiments.compact_moe_route.bench_cutoff_alphabet import unpack, words_for
from experiments.compact_moe_route.bench_key_partition_cutoffs import pack_values
from experiments.compact_moe_route.bench_sparse_cutoffs import count_sample_density_cases
from experiments.compact_moe_route.check_cutoffs import cutoff_inputs, granite_cases, qwen_cases


ENTRY = struct.Struct("<4I")
SHORT_WINDOW = struct.Struct("<2I")
SHORT_BRANCH = struct.Struct("<3I")
SHORT_LEAF = struct.Struct("<I")
PACKED_DESCRIPTOR = struct.Struct("<I")
BRANCH_BIT = 1 << 31


def tree_plan(frequencies, bits, depth, rank_spacing=64, compact=False, implicit_offsets=False):
    prefix = [0, *map(int, frequencies.cumsum())]
    leaf_size = SHORT_LEAF.size if compact else ENTRY.size
    branch_size = PACKED_DESCRIPTOR.size if implicit_offsets else (SHORT_BRANCH.size if compact else ENTRY.size)

    @lru_cache(None)
    def best(first, last, remaining):
        count, symbols = prefix[last] - prefix[first], last - first
        result = (leaf_size + 4 * words_for(count, (symbols - 1).bit_length() + bits), 0, None, None)
        if not remaining or symbols == 1:
            return result
        blocks = (count + 63) // 64
        samples = (count + rank_spacing - 1) // rank_spacing
        overhead = branch_size + 8 * blocks + 4 * words_for(samples, 16)
        splits = {1 << bit for bit in range((symbols - 1).bit_length())}
        for split in sorted(splits | {symbols - cut for cut in splits}):
            middle = first + split
            left = best(first, middle, remaining - 1)
            right = best(middle, last, remaining - 1)
            cost = overhead + left[0] + right[0]
            if cost < result[0]:
                result = (cost, middle, left, right)
        return result

    return best(0, len(frequencies), depth)


def estimate_rank_spacing(ids, experts, bits, window, spacings):
    width = (experts - 1).bit_length() + bits
    original = ids.ravel()
    totals = [0] * len(spacings)
    for start in range(0, original.size, window):
        local = original[start:start + window]
        frequencies = np.bincount(local, minlength=experts)
        active = np.sort(frequencies[frequencies != 0])[::-1]
        raw = 4 * words_for(local.size, width)
        dictionary = 4 * words_for(len(active), 8)
        for i, spacing in enumerate(spacings):
            node_bytes, *_ = tree_plan(active, bits, 2, spacing)
            totals[i] += ENTRY.size + min(raw, dictionary + node_bytes)
    raw = 4 * words_for(original.size, width)
    return [min(raw, total) for total in totals]


def pack_codes(code, remainder, bits, width):
    return pack_values((code.astype(np.int64) << bits) | remainder, width, words_for(len(code), width))


def write_node(output, labels, remainder, bits, first, last, plan, words_per_sample, compact, centered,
               implicit_offsets=False):
    size, middle, left, right = plan
    start = len(output)
    if not middle:
        width = (last - first - 1).bit_length()
        descriptor = SHORT_LEAF.pack(width | (first << 8)) if compact else ENTRY.pack(0, width, first, len(labels))
        output.extend(descriptor)
        output.extend(pack_codes(labels - first, remainder, bits, width + bits).tobytes())
        depth = 0
    else:
        descriptor = PACKED_DESCRIPTOR if implicit_offsets else (SHORT_BRANCH if compact else ENTRY)
        output.extend(bytes(descriptor.size))
        high = labels >= middle
        blocks = (len(high) + 63) // 64
        flags = np.zeros(64 * blocks, dtype=np.uint8)
        flags[:len(high)] = high
        output.extend(np.packbits(flags, bitorder="little").tobytes())
        populations = flags.reshape(-1, 64).sum(1)
        cumulative = populations.cumsum()
        if centered:
            sample_words = np.minimum(np.arange(0, blocks, words_per_sample) + 2, blocks)
            prefixes = cumulative[sample_words - 1]
        else:
            prefixes = (cumulative - populations)[::words_per_sample]
        output.extend(prefixes.astype("<u2").tobytes())
        output.extend(bytes((-len(output)) % 4))
        low_offset, low_depth = write_node(output, labels[~high], remainder[~high], bits, first, middle,
                                           left, words_per_sample, compact, centered, implicit_offsets)
        high_offset, high_depth = write_node(output, labels[high], remainder[high], bits, middle, last,
                                             right, words_per_sample, compact, centered, implicit_offsets)
        if implicit_offsets:
            delta = (high_offset - start) // 4
            assert len(labels) < 1 << 15 and delta < 1 << 16
            PACKED_DESCRIPTOR.pack_into(output, start, BRANCH_BIT | (delta << 15) | len(labels))
        elif compact:
            SHORT_BRANCH.pack_into(output, start, BRANCH_BIT | len(labels), low_offset // 4, high_offset // 4)
        else:
            ENTRY.pack_into(output, start, 1, low_offset // 4, high_offset // 4, len(labels))
        depth = 1 + max(low_depth, high_depth)
    assert len(output) - start == size
    return start, depth


def encode_tree(ids, experts, remainder, bits, window, depth, rank_spacing=64, compact=False, centered=False,
                implicit_offsets=False):
    if not 1 <= experts <= 256 or not 0 <= depth <= 2 or not 1 <= window <= 65536:
        raise ValueError("tree format supports at most 256 experts, two branch levels and 65536 slots per window")
    if rank_spacing not in (64, 256):
        raise ValueError("serialized tree rank spacing must be 64 or 256")
    if centered and (rank_spacing != 256 or not compact):
        raise ValueError("centered samples require compact descriptors and spacing 256")
    if implicit_offsets and (not centered or window > 16384):
        raise ValueError("implicit offsets require centered samples and at most 16384 slots per window")
    original = ids.ravel()
    width = (experts - 1).bit_length()
    groups = (len(original) + window - 1) // window
    header = PACKED_DESCRIPTOR if implicit_offsets else (SHORT_WINDOW if compact else ENTRY)
    output = bytearray(header.size * groups)
    modes = [0, 0, 0, 0]
    for group in range(groups):
        begin = group * window
        local = original[begin:begin + window]
        local_remainder = remainder[begin:begin + window]
        payload = len(output)
        frequencies = np.bincount(local, minlength=experts)
        labels = np.flatnonzero(frequencies)
        labels = labels[np.argsort(-frequencies[labels], kind="stable")]
        dictionary_size = 4 * words_for(len(labels), 8)
        plan = tree_plan(frequencies[labels], bits, depth, rank_spacing, compact, implicit_offsets)
        if dictionary_size + plan[0] < 4 * words_for(len(local), width + bits):
            dictionary = len(output)
            output.extend(labels.astype(np.uint8).tobytes())
            output.extend(bytes((-len(output)) % 4))
            inverse = np.empty(experts, dtype=np.int32)
            inverse[labels] = np.arange(len(labels))
            start, used_depth = write_node(output, inverse[local], local_remainder, bits, 0, len(labels), plan,
                                           rank_spacing // 64, compact, centered, implicit_offsets)
            modes[1 + used_depth] += 1
        else:
            start, dictionary = len(output), 0
            output.extend(pack_codes(local, local_remainder, bits, width + bits).tobytes())
            modes[0] += 1
        if implicit_offsets:
            if payload // 4 >= 1 << 23:
                raise ValueError("tree payload exceeds the packed offset range")
            active = len(labels) if dictionary else 0
            header.pack_into(output, header.size * group, (active << 23) | (payload // 4))
        else:
            fields = (start // 4, dictionary)
            header.pack_into(output, header.size * group, *(fields if compact else (*fields, width, 0)))
    raw_size = 4 * words_for(len(original), width + bits)
    if len(output) >= raw_size:
        return pack_codes(original, remainder, bits, width + bits), (groups, 0, 0, 0)
    return np.frombuffer(output, dtype="<u4"), tuple(modes)


def decode_node(data, padded, offset, slots, bits, words_per_sample, compact, centered, implicit_offsets=False):
    tag = int(data[offset])
    branch = tag & BRANCH_BIT if compact else tag
    if not branch:
        leaf_size = SHORT_LEAF.size // 4 if compact else ENTRY.size // 4
        width, first = (tag & 255, tag >> 8) if compact else map(int, data[offset + 1:offset + 3])
        width += bits
        codes = unpack(padded, offset + leaf_size, slots * width, width)
        return codes + (first << bits)
    if implicit_offsets:
        count = tag & 0x7fff
        start = offset + 1
        left = start + 2 * ((count + 63) // 64) + (count + 511) // 512
        right = offset + ((tag >> 15) & 0xffff)
    else:
        left, right = map(int, data[offset + 1:offset + 3])
        count = tag & ~BRANCH_BIT if compact else int(data[offset + 3])
        start = offset + (SHORT_BRANCH.size if compact else ENTRY.size) // 4
    assert np.all(slots < count)
    blocks = (count + 63) // 64
    bitmap = data[start:start + 2 * blocks].view("<u8")
    samples = (blocks + words_per_sample - 1) // words_per_sample
    start += 2 * blocks
    prefixes = data[start:start + (samples + 1) // 2].view("<u2")
    word, lane = np.divmod(slots, 64)
    sample, preceding_words = np.divmod(word, words_per_sample)
    lane = lane.astype(np.uint64)
    flags = bitmap[word]
    high = ((flags >> lane) & 1).astype(bool)
    lane_mask = (np.uint64(1) << lane) - 1
    if centered:
        backwards = preceding_words < 2
        partial = np.where(backwards, ~lane_mask, lane_mask)
        distance = np.bitwise_count(flags & partial).astype(np.int64)
        adjacent = word ^ 1
        active = ((preceding_words == 0) | (preceding_words == 3)) & (adjacent < blocks)
        distance[active] += np.bitwise_count(bitmap[adjacent[active]])
        before = prefixes[sample] + np.where(backwards, -distance, distance)
    else:
        before = prefixes[sample] + np.bitwise_count(flags & lane_mask).astype(np.int64)
        for i in range(words_per_sample - 1):
            active = preceding_words > i
            before[active] += np.bitwise_count(bitmap[sample[active] * words_per_sample + i])
    codes = np.empty(len(slots), dtype=np.int64)
    for take_high, child in ((False, left), (True, right)):
        take = high == take_high
        indices = before[take] if take_high else slots[take] - before[take]
        if len(indices):
            codes[take] = decode_node(data, padded, child, indices, bits, words_per_sample, compact, centered,
                                      implicit_offsets)
    return codes


def decode_tree(data, count, experts, bits, window, recoded, rank_spacing, compact, centered, implicit_offsets):
    padded = np.r_[data, np.uint32(0)].astype(np.uint64)
    if not recoded:
        width = (experts - 1).bit_length() + bits
        codes = unpack(padded, 0, np.arange(count) * width, width)
        return codes >> bits, codes & ((1 << bits) - 1)
    experts_out = np.empty(count, dtype=np.int64)
    residues = np.empty_like(experts_out)
    for group, begin in enumerate(range(0, count, window)):
        end = min(begin + window, count)
        if implicit_offsets:
            descriptor = int(data[group])
            active, start = descriptor >> 23, descriptor & 0x7fffff
            dictionary = 4 * start if active else 0
            start += (active + 3) // 4
        else:
            stride = SHORT_WINDOW.size // 4 if compact else ENTRY.size // 4
            start, dictionary = map(int, data[stride * group:stride * group + 2])
        slots = np.arange(end - begin)
        if dictionary:
            codes = decode_node(data, padded, start, slots, bits, rank_spacing // 64, compact, centered,
                                implicit_offsets)
            experts_out[begin:end] = data.view(np.uint8)[dictionary + (codes >> bits)]
        else:
            width = (experts - 1).bit_length() + bits if compact else int(data[stride * group + 2]) + bits
            codes = unpack(padded, start, slots * width, width)
            experts_out[begin:end] = codes >> bits
        residues[begin:end] = codes & ((1 << bits) - 1)
    return experts_out, residues


def check_tree(ids, experts, bits, window, depth, rank_spacing=64, compact=False, centered=False,
               implicit_offsets=False):
    keys, _, universe, remainder, rows, order = cutoff_inputs(ids, experts, bits)
    data, modes = encode_tree(ids, experts, remainder, bits, window, depth, rank_spacing, compact, centered,
                              implicit_offsets)
    expert, residue = decode_tree(data, ids.size, experts, bits, window, any(modes[1:]), rank_spacing, compact, centered,
                                  implicit_offsets)
    np.testing.assert_array_equal(expert, ids.ravel())
    np.testing.assert_array_equal(residue, remainder)
    token = np.arange(ids.size) // ids.shape[1]
    query = expert * (universe // experts) + ((token - residue) >> bits)
    decoded = (np.searchsorted(keys, query, side="right") << bits) | residue
    np.testing.assert_array_equal(decoded, rows)
    np.testing.assert_array_equal(np.argsort(decoded), order)
    return data, modes


def tree_route(base, tree, modes, device, window, rank_spacing, compact=False, centered=False, implicit_offsets=False):
    import torch

    if not any(modes[1:]):
        torch.testing.assert_close(base.words.cpu(), torch.from_numpy(tree), rtol=0, atol=0)
        return base
    flags = abs(base.cutoff_interval) | (1 << 17) | ((window.bit_length() - 1) << 11)
    if rank_spacing == 256:
        flags |= 1 << 18
    if compact:
        flags |= 1 << 19
    if centered:
        flags |= 1 << 20
    if implicit_offsets:
        flags |= 1 << 22
    return base._replace(words=torch.as_tensor(tree, device=device), cutoff_interval=-flags)


def time_routes(ids, routes, merge, tokens, ranks, expected):
    import torch

    from experiments.compact_moe_route.bench_routing_storage import maps, time_batched

    select, lookup, combine_calls = {}, {}, {}
    for name, route in routes.items():
        select[name], lookup[name] = maps(ids, route)
        combine_calls[name] = partial(merge, route=route)
        torch.testing.assert_close(select[name](), tokens, rtol=0, atol=0)
        torch.testing.assert_close(lookup[name](), ranks, rtol=0, atol=0)
        torch.testing.assert_close(combine_calls[name](), expected, rtol=0, atol=0)
    timings = [time_batched(group, 47) for group in (select, lookup, combine_calls)]
    return [kind[name] for name in routes for kind in timings]


def check_cuda(ids, experts, bits, windows, rank_spacing=64, timing=False, compact=False, centered=False,
               implicit_offsets=False):
    import torch

    from experiments.compact_moe_route.bench import bytes_used
    from experiments.compact_moe_route.bench_routing_storage import maps
    from experiments.compact_moe_route.bitmap_route import combine_bitmap
    from experiments.compact_moe_route.windowed_inverse import prepare_windowed_inverse
    from moe_forward import combine

    x = torch.as_tensor(ids.copy(), device="cuda", dtype=torch.int32)
    base = prepare_windowed_inverse(x, experts, rank_bits=bits, tiles_per_window=8, ef_cutoffs=16,
                                    ef_bidirectional=True, ef_count_samples=True, ef_low_probes=8)
    order = torch.argsort(x.flatten(), stable=True)
    rank = torch.argsort(order).int()
    tokens = (order // x.shape[1]).int()
    source = torch.empty((x.numel(), 128), device=x.device, dtype=torch.float16)
    source.normal_(generator=torch.Generator(device=x.device).manual_seed(47))
    probs = torch.full_like(x, 1 / x.shape[1], dtype=torch.float16)
    expected = combine(source, rank, probs, token_tiles=True)
    merge = partial(combine_bitmap, source, None, probs, block=128, schedule="parallel_ranks")
    shared = bytes_used(base) - base.words.nbytes
    for window in windows:
        flat, directory, _ = check_flat(ids, experts, bits, window)
        for depth in ((2,) if timing else (1, 2)):
            tree, modes = check_tree(ids, experts, bits, window, depth, rank_spacing, compact, centered,
                                     implicit_offsets)
            route = tree_route(base, tree, modes, x.device, window, rank_spacing, compact, centered, implicit_offsets)
            assert bytes_used(route) == shared + tree.nbytes
            if timing:
                flat_route = base
                if len(directory):
                    flags = abs(base.cutoff_interval) | (1 << 10) | ((window.bit_length() - 1) << 11)
                    flat_route = base._replace(words=torch.as_tensor(flat, device=x.device),
                                               directory=torch.as_tensor(directory, device=x.device),
                                               cutoff_interval=-flags)
                reference, reference_modes = check_tree(ids, experts, bits, window, depth, 64)
                reference_route = tree_route(base, reference, reference_modes, x.device, window, 64)
                routes = {"ef16": base, "flat": flat_route, "tree64": reference_route, "tree256": route}
                if compact:
                    wide, wide_modes = check_tree(ids, experts, bits, window, depth, rank_spacing)
                    routes["tree256"] = tree_route(base, wide, wide_modes, x.device, window, rank_spacing)
                    routes["compact256"] = route
                if centered:
                    forward, forward_modes = check_tree(ids, experts, bits, window, depth, rank_spacing, compact)
                    routes["compact256"] = tree_route(base, forward, forward_modes, x.device, window,
                                                      rank_spacing, compact)
                    routes["centered256"] = route
                    if not implicit_offsets:
                        assert forward.nbytes == tree.nbytes and forward_modes == modes
                if implicit_offsets:
                    prior, prior_modes = check_tree(ids, experts, bits, window, depth, rank_spacing, True, True)
                    routes["centered256"] = tree_route(base, prior, prior_modes, x.device, window, rank_spacing,
                                                       True, True)
                    routes["implicit256"] = route
                times = time_routes(x, routes, merge, tokens, rank, expected)
                comparison_bytes = (bytes_used(base), bytes_used(reference_route))
                if compact:
                    comparison_bytes += (bytes_used(routes["tree256"]),)
                if implicit_offsets:
                    comparison_bytes += (bytes_used(routes["centered256"]),)
                yield (window, depth, shared + flat.nbytes + directory.nbytes, bytes_used(route), *modes,
                       True, True, *comparison_bytes, *times)
                continue
            select, lookup = maps(x, route)
            torch.testing.assert_close(select(), tokens, rtol=0, atol=0)
            torch.testing.assert_close(lookup(), rank, rtol=0, atol=0)
            torch.testing.assert_close(merge(route=route), expected, rtol=0, atol=0)
            yield window, depth, shared + flat.nbytes + directory.nbytes, bytes_used(route), *modes, True, True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qwen_trace", type=Path)
    parser.add_argument("--granite", nargs=2, metavar=("MODEL", "CORPUS"))
    parser.add_argument("--density-sweep", action="store_true")
    parser.add_argument("--rank-spacing", type=int, choices=(64, 256), default=64)
    parser.add_argument("--compact", action="store_true", help="Use shorter tree descriptors")
    parser.add_argument("--centered", action="store_true", help="Store rank samples at the center of each 256-bit group")
    parser.add_argument("--implicit-offsets", action="store_true", help="Pack window offsets and inline branch deltas")
    parser.add_argument("--mixed-tail", action="store_true", help="Include a partial raw window in a mixed Qwen route")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cuda", action="store_true", help="Check CUDA decoding and fused combine without timing")
    mode.add_argument("--estimate-rank-spacing", action="store_true", help="Compare modeled bitmap rank-sample storage")
    parser.add_argument("--timing", action="store_true", help="Time CUDA lookups for EF16, flat and both rank spacings")
    args = parser.parse_args()
    if args.timing and not (args.cuda and args.rank_spacing == 256):
        parser.error("--timing requires --cuda --rank-spacing 256")
    if args.compact and args.estimate_rank_spacing:
        parser.error("--estimate-rank-spacing uses the original descriptors")
    if args.centered and not (args.compact and args.rank_spacing == 256):
        parser.error("--centered requires --compact --rank-spacing 256")
    if args.implicit_offsets and not args.centered:
        parser.error("--implicit-offsets requires --centered")
    cases = [row for row in qwen_cases(args.qwen_trace) if len(row[-2]) == 12288]
    if args.mixed_tail:
        layers = {layer: ids for _, _, offset, layer, ids, _ in cases if offset == 64}
        uniform, skewed = layers[0], layers[19]
        mixed = np.concatenate((uniform[:2048], skewed[:4096], uniform[2048:2061]))
        cases.append(("qwen", "mixed_tail", 64, -1, mixed, 256))
    if args.granite:
        cases.extend(granite_cases(*args.granite, device="cuda" if args.cuda else "cpu"))
    if args.density_sweep:
        cases.extend(count_sample_density_cases())
    writer = csv.writer(sys.stdout, lineterminator="\n")
    common = ("model", "sample", "offset", "layer", "tokens", "top_k", "experts", "rank_bits", "window")
    spacings = (64, 128, 256, 512, 1024)
    if args.estimate_rank_spacing:
        writer.writerow((*common, "flat_bytes", *(f"spacing_{n}_bytes" for n in spacings)))
    else:
        fields = (*common, "max_depth", "flat_bytes", "tree_bytes", "raw_windows", "leaf_windows",
                  "one_split_windows", "two_split_windows", "maps_equal")
        if args.cuda:
            fields = (*fields, "fused_equal")
        if args.timing:
            variants = ("ef16", "flat", "tree64", "tree256")
            comparison_bytes = ("ef16_bytes", "tree64_bytes")
            if args.compact:
                variants += ("compact256",)
                comparison_bytes += ("tree256_bytes",)
            if args.centered:
                variants += ("centered256",)
            if args.implicit_offsets:
                variants += ("implicit256",)
                comparison_bytes += ("centered256_bytes",)
            fields = (*fields, *comparison_bytes, *(f"{name}_{operation}_us"
                       for name in variants for operation in ("select", "rank", "combine")))
        writer.writerow(fields)
    for model, sample, offset, layer, ids, experts in cases:
        for bits in (2, 3) if model == "qwen" else (2,):
            if args.cuda:
                for result in check_cuda(ids, experts, bits, (2048, 16384), args.rank_spacing, args.timing,
                                         args.compact, args.centered, args.implicit_offsets):
                    writer.writerow((model, sample, offset, layer, *ids.shape, experts, bits, *result))
                continue
            for window in (2048, 16384):
                words, directory, _ = check_flat(ids, experts, bits, window)
                prefix = (model, sample, offset, layer, *ids.shape, experts, bits, window)
                flat_bytes = words.nbytes + directory.nbytes
                if args.estimate_rank_spacing:
                    tree, _ = check_tree(ids, experts, bits, window, 2)
                    sizes = estimate_rank_spacing(ids, experts, bits, window, spacings)
                    assert sizes[0] == tree.nbytes
                    writer.writerow((*prefix, flat_bytes, *sizes))
                    continue
                for depth in (1, 2):
                    tree, modes = check_tree(ids, experts, bits, window, depth, args.rank_spacing, args.compact,
                                             args.centered, args.implicit_offsets)
                    writer.writerow((*prefix, depth, flat_bytes, tree.nbytes, *modes, True))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
