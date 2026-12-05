"""Check cutoff groups with present keys, missing keys, bitmaps or ranked runs."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from experiments.compact_moe_route.check_cutoffs import check, cutoff_inputs, granite_cases, qwen_cases


PRESENT, BITMAP, MISSING, RUNS = range(4)


def encode_groups(keys, universe, width, modes):
    """Pack directory entries and byte payloads with an end sentinel."""
    groups = (universe + width - 1) // width
    field_bits = 13 if len(keys) <= 8191 else 31
    directory = np.empty(groups + 1, dtype="<u4" if field_bits == 13 else "<u8")
    edges = np.searchsorted(keys, width * np.arange(groups + 1))
    counts = [0, 0, 0, 0]
    payload = bytearray()
    for group, (first, end) in enumerate(zip(edges[:-1], edges[1:])):
        base = group * width
        span = min(width, universe - base)
        local = keys[first:end] - base
        count = len(local)
        words = (span + 31) // 32
        choices = [(count, PRESENT), (5 * words - 1, BITMAP)]
        if MISSING in modes:
            choices.append((span - count, MISSING))
        if RUNS in modes and count >= 4:
            run_first = np.r_[0, np.flatnonzero(np.diff(local) != 1) + 1]
            choices.append((3 * len(run_first), RUNS))
        _, mode = min(choices)
        directory[group] = (int(first) << (field_bits + 2)) | (len(payload) << 2) | mode
        counts[mode] += 1
        if mode == PRESENT:
            payload.extend(local.astype(np.uint8).tobytes())
        elif mode == MISSING:
            missing = np.ones(span, dtype=bool)
            missing[local] = False
            payload.extend(np.flatnonzero(missing).astype(np.uint8).tobytes())
        elif mode == RUNS:
            run_last = np.r_[run_first[1:] - 1, count - 1]
            triples = np.column_stack((local[run_first], local[run_last], run_first))
            payload.extend(triples.astype(np.uint8).tobytes())
        else:
            marked = np.zeros((words, 32), dtype=np.uint8)
            marked.flat[local] = 1
            payload.extend(np.packbits(marked, bitorder="little").tobytes())
            payload.extend(marked.sum(axis=1).cumsum()[:-1].astype(np.uint8).tobytes())
    directory[-1] = (len(keys) << (field_bits + 2)) | (len(payload) << 2)
    assert sum(counts) == groups
    return directory, payload, counts


def group_ranks(query, directory, payload, width):
    """Read both directory entries and count inclusive local keys."""
    field_bits = 13 if directory.itemsize == 4 else 31
    mask = (1 << field_bits) - 1
    sizes = ((directory >> 2) & mask).astype(np.int64)
    encoded = np.frombuffer(payload, dtype=np.uint8)
    group_ids = np.maximum(query, 0) // width
    order = np.argsort(group_ids, kind="stable")
    edges = np.searchsorted(group_ids[order], np.arange(len(directory) - 1), side="left")
    ranks = np.empty_like(query)
    local = np.maximum(query, 0) % width
    for group, (first, end) in enumerate(zip(edges, np.r_[edges[1:], len(query)])):
        if first == end:
            continue
        lanes = order[first:end]
        target = local[lanes]
        tag = int(directory[group])
        mode = tag & 3
        data = encoded[sizes[group]:sizes[group + 1]]
        if mode in (PRESENT, MISSING):
            found = np.searchsorted(data, target, side="right")
            rank = found if mode == PRESENT else target + 1 - found
        elif mode == RUNS:
            runs = data.reshape(-1, 3).astype(np.int64)
            previous = np.searchsorted(runs[:, 0], target, side="right") - 1
            start, last, prefix = runs[np.maximum(previous, 0)].T
            rank = np.where(previous >= 0, prefix + np.clip(target - start + 1, 0, last - start + 1), 0)
        else:
            words = (len(data) + 1) // 5
            marked = np.unpackbits(data[:words * 4], bitorder="little").reshape(words, 32)
            prefix = np.r_[0, data[words * 4:]]
            within_word = marked.cumsum(axis=1)[target // 32, target % 32]
            rank = prefix[target // 32] + within_word
        ranks[lanes] = (tag >> (field_bits + 2)) + rank
    return np.where(query >= 0, ranks, 0)


def synthetic_cases():
    tokens = 2048
    for top_k, experts in ((8, 32), (16, 32), (24, 32), (28, 32), (28, 30), (28, 29), (32, 32)):
        for seed in (19, 47):
            rng = np.random.default_rng(seed)
            scores = rng.random((tokens, experts))
            ids = np.argpartition(scores, -top_k, axis=1)[:, -top_k:]
            yield "synthetic", "uniform", seed, 0, ids, experts
            favored = rng.random((tokens // 128, experts))
            scores += 2 * np.repeat(favored, 128, axis=0)
            ids = np.argpartition(scores, -top_k, axis=1)[:, -top_k:]
            yield "synthetic", "clustered", seed, 0, ids, experts
    ids = np.tile(np.arange(8), (101, 1))
    yield "synthetic", "partial", 0, 0, ids, 19


def compare(ids, experts, bits, width):
    keys, query, universe, residue, row, permutation = cutoff_inputs(ids, experts, bits)
    plain, rounded, ef = check(ids, experts, bits)
    common = plain - 2 * len(keys)
    full, tail = divmod(universe, width)
    words = (universe + 31) // 32
    dense8 = common + 4 * words + (2 if len(keys) <= 65535 else 4) * ((words + 7) // 8)
    bitmap_capacity = full * (5 * (width // 32) - 1)
    if tail:
        bitmap_capacity += 5 * ((tail + 31) // 32) - 1
    for name, modes in (("list_bitmap", ()), ("missing", (MISSING,)), ("runs", (MISSING, RUNS))):
        directory, payload, counts = encode_groups(keys, universe, width, modes)
        ranks = group_ranks(query, directory, payload, width)
        decoded = (ranks << bits) + residue
        assert np.array_equal(decoded, row)
        assert np.array_equal(np.argsort(decoded), permutation)
        capacity = min(len(keys), bitmap_capacity)
        if MISSING in modes:
            capacity = min(capacity, universe - len(keys))
        assert len(payload) <= capacity
        yield (name, len(keys) / universe, rounded, ef, dense8, directory.nbytes, len(payload),
               common + directory.nbytes + len(payload), common + directory.nbytes + capacity, *counts, True)


def compare_cuda(ids, experts, bits, width):
    import torch

    from experiments.compact_moe_route.bench import bytes_used
    from experiments.compact_moe_route.bench_routing_storage import maps, time_batched
    from experiments.compact_moe_route.windowed_inverse import prepare_windowed_inverse

    keys, _, universe, _, _, _ = cutoff_inputs(ids, experts, bits)
    x = torch.as_tensor(ids.copy(), device="cuda", dtype=torch.int32)

    def build(**options):
        return prepare_windowed_inverse(x, experts, rank_bits=bits, tiles_per_window=8, **options)

    routes = {"rounded": build(rounded_cutoffs=True), "ef32": build(ef_cutoffs=32),
              "dense8": build(bitmap_cutoffs=8)}
    for name, modes in (("list_bitmap", ()), ("missing", (MISSING,)), ("runs", (MISSING, RUNS))):
        entries, payload, _ = encode_groups(keys, universe, width, modes)
        routes[name] = routes["rounded"]._replace(
            cutoffs=torch.as_tensor(np.frombuffer(payload, dtype=np.uint8), device=x.device),
            cutoff_highs=torch.as_tensor(entries, device=x.device),
            cutoff_bins=universe // experts, cutoff_bits=13 if entries.itemsize == 4 else 31,
            cutoff_interval=-10 if width == 128 else -11,
        )
    order = torch.argsort(x.flatten(), stable=True)
    expected_tokens = (order // x.shape[1]).int()
    expected_rows = torch.argsort(order).int()
    lookups = {name: maps(x, route) for name, route in routes.items()}
    for select, rank in lookups.values():
        torch.testing.assert_close(select(), expected_tokens, rtol=0, atol=0)
        torch.testing.assert_close(rank(), expected_rows, rtol=0, atol=0)
    select = time_batched({name: pair[0] for name, pair in lookups.items()}, 47)
    rank = time_batched({name: pair[1] for name, pair in lookups.items()}, 47)
    for name, route in routes.items():
        yield name, bytes_used(route), select[name], rank[name], True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qwen_trace", type=Path)
    parser.add_argument("--granite", nargs=2, metavar=("MODEL", "CORPUS"))
    parser.add_argument("--cuda", action="store_true", help="Time GPU lookup with pre-encoded groups")
    args = parser.parse_args()
    cases = [*qwen_cases(args.qwen_trace), *synthetic_cases()]
    if args.granite:
        cases.extend(granite_cases(*args.granite, device="cuda" if args.cuda else "cpu"))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    fields = ("model", "sample", "offset", "layer", "tokens", "top_k", "experts", "rank_bits", "group_width")
    if args.cuda:
        writer.writerow((*fields, "method", "resident_bytes", "select_us", "rank_us", "maps_equal"))
    else:
        writer.writerow((*fields, "method", "cutoff_density", "rounded_bytes", "ef32_bytes", "dense8_bytes",
                         "directory_bytes", "payload_bytes", "resident_bytes", "fixed_capacity_bytes",
                         "present_groups", "bitmap_groups", "missing_groups", "run_groups", "maps_equal"))
    compare_formats = compare_cuda if args.cuda else compare
    for model, sample, offset, layer, ids, experts in cases:
        if args.cuda and model == "qwen" and (len(ids) != 12288 or offset != 64):
            continue
        rank_widths = (3 if model == "qwen" else 2,) if args.cuda else (1, 2, 3, 4, 5)
        for bits in rank_widths:
            for width in ((256,) if args.cuda else (128, 256)):
                for result in compare_formats(ids, experts, bits, width):
                    writer.writerow((model, sample, offset, layer, *ids.shape, experts, bits, width, *result))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
