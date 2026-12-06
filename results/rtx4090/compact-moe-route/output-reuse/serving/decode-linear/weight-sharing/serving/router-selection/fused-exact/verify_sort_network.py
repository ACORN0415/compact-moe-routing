"""Exhaust finite value-order patterns through three bitonic routing networks."""

from itertools import islice

import numpy as np


def order(scores, capacity, widths):
    keys = np.zeros((len(scores), capacity), dtype=np.int8)
    ids = np.full(keys.shape, -1, dtype=np.int8)
    keys[:, :8] = scores
    ids[:, :8] = np.arange(8, dtype=np.int8)
    positions = np.arange(capacity)
    stages = 0
    for width in widths:
        gap = width // 2
        while gap:
            if gap < capacity:
                lower = positions[(positions & gap) == 0]
                upper = lower + gap
                left_key, right_key = keys[:, lower], keys[:, upper]
                left_id, right_id = ids[:, lower], ids[:, upper]
                prefer_left = ((left_key > right_key) & (left_id >= 0)) | (right_id < 0)
                reverse = (lower & width) != 0
                swap = prefer_left == reverse
                keys[:, lower] = np.where(swap, right_key, left_key)
                keys[:, upper] = np.where(swap, left_key, right_key)
                ids[:, lower] = np.where(swap, right_id, left_id)
                ids[:, upper] = np.where(swap, left_id, right_id)
                stages += 1
            gap //= 2
    return ids[:, :8], stages


def weak_orders(length):
    if length == 1:
        yield (0,)
        return
    for smaller in weak_orders(length - 1):
        groups = max(smaller) + 1
        for rank in range(groups):
            yield (*smaller, rank)
        for rank in range(groups + 1):
            shifted = tuple(value + (value >= rank) for value in smaller)
            yield (*shifted, rank)


def compare(scores):
    expected, full_stages = order(scores, 32, (2, 4, 8, 16, 32))
    short, short_stages = order(scores, 8, (2, 4, 8, 16, 32))
    simple, simple_stages = order(scores, 8, (2, 4, 8))
    match_short = int(np.all(expected == short, axis=1).sum())
    match_simple = int(np.all(expected == simple, axis=1).sum())
    assert match_short == len(scores)
    return ((full_stages, len(scores)), (short_stages, match_short), (simple_stages, match_simple))


def report(label, result, count):
    names = ("padded", "short", "ordinary_k8")
    for name, (stages, matches) in zip(names, result, strict=True):
        print(f"{label},{name},{stages},{count},{matches}")


def main():
    print("pattern_family,case,compare_stages,explicit_order_patterns,exact_order_patterns")
    n = np.arange(4**8, dtype=np.int32)[:, None]
    scores = ((n >> (2*np.arange(8)[None, :])) & 3).astype(np.int8)
    report("four_value_labels", compare(scores), len(scores))

    patterns = weak_orders(8)
    total, counts = 0, [0, 0, 0]
    while batch := list(islice(patterns, 16384)):
        result = compare(np.asarray(batch, dtype=np.int8))
        total += len(batch)
        for index, (_, accepted) in enumerate(result):
            counts[index] += accepted
    assert total == 545835
    report("all_weak_orders", [(stages, count) for (stages, _), count in zip(result, counts, strict=True)], total)


if __name__ == "__main__":
    main()
