"""Compare locally recoded expert IDs on the rounded-cutoff routing path."""

import argparse
import csv
import sys
from functools import partial
from pathlib import Path

import numpy as np

from experiments.compact_moe_route.bench_key_partition_cutoffs import pack_values
from experiments.compact_moe_route.bench_sparse_cutoffs import count_sample_density_cases
from experiments.compact_moe_route.check_cutoffs import cutoff_inputs, granite_cases, qwen_cases


def words_for(count, bits):
    return (count * bits + 31) // 32


def encode_experts(ids, experts, residue, rank_bits, window):
    expert = ids.ravel()
    width = (experts - 1).bit_length()
    groups = (len(expert) + window - 1) // window
    headers = np.empty((groups, 4), dtype="<u4")
    data = bytearray(headers.nbytes)
    codes = []
    payload_word = 0
    modes = [0, 0, 0]
    for group in range(groups):
        start = group * window
        local = expert[start:start + window]
        local_residue = residue[start:start + window]
        count = len(local)
        frequencies = np.bincount(local, minlength=experts)
        active = np.flatnonzero(frequencies)
        active = active[np.argsort(-frequencies[active], kind="stable")]
        dictionary_bytes = 4 * words_for(len(active), 8)
        full_width = int(len(active) - 1).bit_length()
        options = [(4 * words_for(count, width + rank_bits), 0, width, 0, count)]
        options.append((4 * words_for(count, full_width + rank_bits) + dictionary_bytes,
                        1, full_width, 0, count))
        prefix = np.cumsum(frequencies[active])
        mask_bytes = window // 8 + window // 32
        for hot_width in range(full_width):
            hot_symbols = 1 << hot_width
            hot = int(prefix[hot_symbols - 1])
            cold_width = int(len(active) - hot_symbols - 1).bit_length()
            size = 4 * (words_for(hot, hot_width + rank_bits)
                        + words_for(count - hot, cold_width + rank_bits))
            options.append((size + dictionary_bytes + mask_bytes, 2, hot_width, cold_width, hot))
        _, mode, short_width, long_width, short_count = min(options)
        modes[mode] += 1
        bitmap_offset = 0
        dictionary_offset = 0
        if mode == 0:
            short = local
            short_residue = local_residue
        else:
            inverse = np.empty(experts, dtype=np.uint16)
            inverse[active] = np.arange(len(active))
            recoded = inverse[local]
            dictionary_offset = len(data)
            data.extend(active.astype(np.uint8).tobytes())
            data.extend(bytes((-len(data)) % 4))
            if mode == 1:
                short, short_residue = recoded, local_residue
            else:
                second = recoded >= (1 << short_width)
                short, short_residue = recoded[~second], local_residue[~second]
                cold = recoded[second] - (1 << short_width)
                bitmap_offset = len(data) // 4
                mask = np.zeros(window, dtype=np.uint8)
                mask[:count] = second
                data.extend(np.packbits(mask, bitorder="little").tobytes())
                populations = mask.reshape(-1, 64).sum(axis=1)
                data.extend((populations.cumsum() - populations).astype("<u2").tobytes())
        headers[group] = (payload_word, bitmap_offset, dictionary_offset,
                          short_width | (long_width << 4) | (short_count << 8) | (mode << 24))
        width_total = short_width + rank_bits
        stream = pack_values((short.astype(np.int64) << rank_bits) | short_residue,
                             width_total, words_for(short_count, width_total))
        codes.append(stream)
        payload_word += len(stream)
        if mode == 2:
            width_total = long_width + rank_bits
            stream = pack_values((cold.astype(np.int64) << rank_bits) | local_residue[second],
                                 width_total, words_for(len(cold), width_total))
            codes.append(stream)
            payload_word += len(stream)
    data[:headers.nbytes] = headers.tobytes()
    plain_bytes = 4 * words_for(len(expert), width + rank_bits)
    if 4 * payload_word + len(data) >= plain_bytes:
        raw = (expert.astype(np.int64) << rank_bits) | residue
        return pack_values(raw, width + rank_bits, plain_bytes // 4), np.empty(0, dtype="<u4"), (groups, 0, 0)
    return np.concatenate(codes), np.frombuffer(data, dtype="<u4").copy(), tuple(modes)


def unpack(padded, start, position, width):
    word, shift = np.divmod(position, 32)
    lo = padded[start + word]
    hi = padded[start + word + 1]
    return ((lo | (hi << np.uint64(32))) >> shift.astype(np.uint64)).astype(np.int64) & ((1 << width) - 1)


def decode_experts(payload, directory, count, experts, rank_bits, window):
    padded = np.r_[payload, np.uint32(0)].astype(np.uint64)
    if not len(directory):
        width = rank_bits + (experts - 1).bit_length()
        codes = unpack(padded, 0, np.arange(count) * width, width)
        return codes >> rank_bits, codes & ((1 << rank_bits) - 1)
    group_count = (count + window - 1) // window
    decoded = np.empty(count, dtype=np.int64)
    residue = np.empty_like(decoded)
    for group, header in enumerate(directory[:4 * group_count].reshape(group_count, 4)):
        offset, bitmap, dictionary, meta = map(int, header)
        start = group * window
        end = min(start + window, count)
        n = end - start
        short_width, long_width = meta & 15, (meta >> 4) & 15
        short_count, mode = (meta >> 8) & 65535, meta >> 24
        if mode == 2:
            mask = np.unpackbits(directory[bitmap:bitmap + window // 32].view(np.uint8),
                                 bitorder="little")[:n].astype(bool)
            populations = np.bincount(np.flatnonzero(mask) // 64, minlength=window // 64)
            prefix = directory[bitmap + window // 32:bitmap + 5 * window // 128].view("<u2")
            np.testing.assert_array_equal(prefix, populations.cumsum() - populations)
        else:
            mask = np.zeros(n, dtype=bool)
        combined = np.empty(n, dtype=np.int64)
        short_bits, long_bits = short_width + rank_bits, long_width + rank_bits
        combined[~mask] = unpack(padded, offset, np.arange(short_count) * short_bits, short_bits)
        if mode == 2:
            cold_count = n - short_count
            cold_offset = offset + words_for(short_count, short_bits)
            combined[mask] = (unpack(padded, cold_offset, np.arange(cold_count) * long_bits, long_bits)
                              + (1 << short_bits))
        label = combined >> rank_bits
        decoded[start:end] = label if mode == 0 else directory.view(np.uint8)[dictionary + label]
        residue[start:end] = combined & ((1 << rank_bits) - 1)
    return decoded, residue


def check(ids, experts, bits, window):
    keys, _, universe, residue, row, order = cutoff_inputs(ids, experts, bits)
    words, directory, modes = encode_experts(ids, experts, residue, bits, window)
    expert, remainder = decode_experts(words, directory, ids.size, experts, bits, window)
    np.testing.assert_array_equal(expert, ids.ravel())
    np.testing.assert_array_equal(remainder, residue)
    token = np.arange(ids.size) // ids.shape[1]
    query = expert * (universe // experts) + ((token - remainder) >> bits)
    decoded = (np.searchsorted(keys, query, side="right") << bits) | remainder
    np.testing.assert_array_equal(decoded, row)
    np.testing.assert_array_equal(np.argsort(decoded), order)
    return words, directory, modes


def compare_cuda(ids, experts, bits, windows, combine_hidden=None, online=False, allocation_only=False,
                 bounded=False):
    import torch

    from experiments.compact_moe_route.bench import bytes_used
    from experiments.compact_moe_route.bench_routing_storage import maps, time_batched
    from experiments.compact_moe_route.windowed_inverse import prepare_windowed_inverse

    x = torch.as_tensor(ids.copy(), device="cuda", dtype=torch.int32)
    opts = dict(rank_bits=bits, tiles_per_window=8)
    preparations = {
        "ef16": partial(prepare_windowed_inverse, x, experts, **opts, ef_cutoffs=16, ef_bidirectional=True,
                        ef_count_samples=True, ef_low_probes=8),
        "dense4": partial(prepare_windowed_inverse, x, experts, **opts, bitmap_cutoffs=4),
    }
    base = preparations["ef16"]()
    routes = {"ef16": (base, False), "dense4": (preparations["dense4"](), False)}
    encoded_bytes = {}
    for window in windows:
        words, directory, _ = check(ids, experts, bits, window)
        route = base
        if len(directory):
            # The existing Elias–Fano mode occupies the lowest ten bits.
            variant = abs(base.cutoff_interval) | 1024 | ((window.bit_length() - 1) << 11)
            route = base._replace(words=torch.as_tensor(words, device=x.device),
                                  directory=torch.as_tensor(directory, device=x.device),
                                  cutoff_interval=-variant)
        routes[f"local_alphabet_{window}"] = (route, not len(directory))
        if online:
            from experiments.compact_moe_route.alphabet_builder import prepare_alphabet_cutoffs

            for separate in (False, True):
                prefix = "residue_alphabet" if separate else "online_alphabet"
                name = f"{prefix}_{window}"
                preparations[name] = partial(prepare_alphabet_cutoffs, x, experts, rank_bits=bits, window=window,
                                             separate_residues=separate)
                encoded = preparations[name]()
                assert bytes_used(encoded) == bytes_used(route)
                torch.testing.assert_close(encoded.words, route.words, rtol=0, atol=0)
                routes[name] = (encoded, encoded.directory is None)
            if bounded:
                name = f"bounded_alphabet_{window}"
                preparations[name] = partial(prepare_alphabet_cutoffs, x, experts, rank_bits=bits, window=window,
                                              separate_residues=True, bounded=True)
                encoded = preparations[name]()
                directory_start = encoded.words[0].item()
                assert directory_start == (1 + route.words.numel() if len(directory) else 0)
                torch.testing.assert_close(encoded.words[1:1 + route.words.numel()], route.words, rtol=0, atol=0)
                routes[name] = (encoded, directory_start == 0)
                encoded_bytes[name] = bytes_used(route) + 4
    order = torch.argsort(x.flatten(), stable=True)
    expected_tokens, expected_ranks = (order // x.shape[1]).int(), torch.argsort(order).int()
    lookups = {name: maps(x, route) for name, (route, _) in routes.items()}
    for select, rank in lookups.values():
        torch.testing.assert_close(select(), expected_tokens, rtol=0, atol=0)
        torch.testing.assert_close(rank(), expected_ranks, rtol=0, atol=0)
    select_us = {} if allocation_only else time_batched({name: pair[0] for name, pair in lookups.items()}, 47)
    rank_us = {} if allocation_only else time_batched({name: pair[1] for name, pair in lookups.items()}, 47)
    if online:
        from experiments.compact_moe_route.bench_checkpoint import peak_bytes
        from experiments.compact_moe_route.bench_sparse_cutoffs import eager_times

        prepare_us = {} if allocation_only else eager_times(preparations)
        prepare_peak = {name: peak_bytes(call) for name, call in preparations.items()}
    if bounded:
        graph_preparations = {name: call for name, call in preparations.items()
                              if name in ("ef16", "dense4") or name.startswith("bounded_alphabet_")}
        graph_us = {} if allocation_only else time_batched(graph_preparations, 47)
    if combine_hidden:
        from experiments.compact_moe_route.bitmap_route import combine_bitmap
        from moe_forward import combine

        source = torch.empty((x.numel(), combine_hidden), device=x.device, dtype=torch.float16)
        source.normal_(generator=torch.Generator(device=x.device).manual_seed(47))
        weights = torch.full_like(x, 1 / x.shape[1], dtype=torch.float16)
        expected = combine(source, expected_ranks, weights, token_tiles=True)
        calls = {name: partial(combine_bitmap, source, None, weights, route, block=256, column_tiles=4,
                               schedule="parallel_ranks") for name, (route, _) in routes.items()}
        for call in calls.values():
            torch.testing.assert_close(call(), expected, rtol=0, atol=0)
        combine_us = time_batched(calls, 47, repeats=8)
    for name, (route, fallback) in routes.items():
        resident = bytes_used(route)
        prepared = (prepare_us.get(name, ""), prepare_peak.get(name, "")) if online else ()
        graphed = (graph_us.get(name, ""), encoded_bytes.get(name, resident)) if bounded else ()
        fused = (combine_hidden, combine_us[name], True) if combine_hidden else ()
        yield (name, resident, select_us.get(name, ""), rank_us.get(name, ""),
               fallback, True, *prepared, *graphed, *fused)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qwen_trace", type=Path)
    parser.add_argument("--granite", nargs=2, metavar=("MODEL", "CORPUS"))
    parser.add_argument("--density-sweep", action="store_true")
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--online", action="store_true", help="Compare exact eager GPU encoders and preparation costs")
    parser.add_argument("--bounded", action="store_true", help="Include fixed-capacity CUDA graph encoding")
    parser.add_argument("--allocation-only", action="store_true", help="Record allocation and correctness without timing")
    parser.add_argument("--combine-hidden", type=int, help="Also time fused combine on synthetic rows of this width")
    args = parser.parse_args()
    if args.combine_hidden is not None and (args.combine_hidden <= 0 or not args.cuda):
        parser.error("--combine-hidden requires --cuda and a positive width")
    if args.online and not args.cuda:
        parser.error("--online requires --cuda")
    if args.bounded and not args.online:
        parser.error("--bounded requires --online")
    if args.allocation_only and (not args.online or args.combine_hidden):
        parser.error("--allocation-only requires --online and excludes combine timing")
    cases = [r for r in qwen_cases(args.qwen_trace) if not args.cuda or len(r[-2]) == 12288]
    if args.density_sweep:
        cases.extend(count_sample_density_cases())
    if args.granite:
        cases.extend(granite_cases(*args.granite, device="cuda" if args.cuda else "cpu"))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    fields = ("model", "sample", "offset", "layer", "tokens", "top_k", "experts", "rank_bits")
    if args.cuda:
        columns = (*fields, "method", "resident_bytes", "select_us", "rank_us", "fallback", "maps_equal")
        if args.online:
            columns += ("prepare_eager_us", "prepare_peak_bytes")
        if args.bounded:
            columns += ("prepare_graph_us", "used_route_bytes")
        if args.combine_hidden:
            columns += ("hidden", "combine_us", "output_equal")
        writer.writerow(columns)
    else:
        writer.writerow((*fields, "window", "plain_assignment_bytes", "packed_assignment_bytes", "directory_bytes",
                         "raw_windows", "single_windows", "split_windows", "maps_equal"))
    for model, sample, offset, layer, ids, experts in cases:
        for bits in (2, 3) if model == "qwen" else (2,):
            case = (model, sample, offset, layer, *ids.shape, experts, bits)
            if args.cuda:
                for result in compare_cuda(ids, experts, bits, (2048, 16384), args.combine_hidden,
                                           args.online, args.allocation_only, args.bounded):
                    writer.writerow((*case, *result))
            else:
                for window in (1024, 2048, 4096, 8192, 16384, 32768):
                    words, directory, modes = check(ids, experts, bits, window)
                    plain_bytes = 4 * words_for(ids.size, (experts - 1).bit_length() + bits)
                    writer.writerow((*case, window, plain_bytes, words.nbytes, directory.nbytes, *modes, True))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
