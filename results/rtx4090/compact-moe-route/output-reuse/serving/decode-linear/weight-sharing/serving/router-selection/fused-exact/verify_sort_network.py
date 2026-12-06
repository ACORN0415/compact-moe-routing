"""Exhaust finite value-order patterns through three bitonic routing networks."""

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


def main():
    n = np.arange(4**8, dtype=np.int32)[:, None]
    scores = ((n >> (2*np.arange(8)[None, :])) & 3).astype(np.int8)
    expected, full_stages = order(scores, 32, (2, 4, 8, 16, 32))
    short, short_stages = order(scores, 8, (2, 4, 8, 16, 32))
    simple, simple_stages = order(scores, 8, (2, 4, 8))
    match_short = int(np.all(expected == short, axis=1).sum())
    match_simple = int(np.all(expected == simple, axis=1).sum())
    assert match_short == len(scores)
    print("case,compare_stages,explicit_order_patterns,exact_order_patterns")
    print(f"padded,{full_stages},{len(scores)},{len(scores)}")
    print(f"short,{short_stages},{len(scores)},{match_short}")
    print(f"ordinary_k8,{simple_stages},{len(scores)},{match_simple}")


if __name__ == "__main__":
    main()
