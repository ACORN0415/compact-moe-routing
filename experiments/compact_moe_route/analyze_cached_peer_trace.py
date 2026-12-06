"""Count geometrically feasible peer KV loans in published Mooncake request bursts."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
from math import ceil, lcm
from pathlib import Path

from experiments.compact_moe_route.analyze_cached_append_trace import MODELS, cached_requests, load_trace, write
from experiments.compact_moe_route.workspace_output import workspace_sizes


PLACEMENTS = ("both", "fc1", "fc2")
PANEL_COLS = 256
CHUNK_TOKENS = 512


def free_peer_layers(model, donor_suffix):
    """Count the donor's independent layers while the borrower uses a whole 512-token window."""
    alignment = lcm(model.intermediate, PANEL_COLS)
    page = donor_suffix * model.head_dim // alignment * alignment
    if not page:
        return dict.fromkeys(PLACEMENTS, 0)
    fc1, fc2 = workspace_sizes(CHUNK_TOKENS, 8, model.intermediate, PANEL_COLS)
    pages = ceil(fc1 / page), ceil(fc2 / page)
    return {
        name: max(0, model.layers - ceil(count / (2 * model.heads)))
        for name, count in zip(PLACEMENTS, (sum(pages), *pages), strict=True)
    }


def count_pairs(trace, model, delay, requests, *, donor_max):
    groups = defaultdict(list)
    supported = cached = 0
    for request, prefix in cached_requests(requests, model.resident_blocks, delay):
        supported += 1
        if 0 < prefix < request.prompt:
            groups[request.arrival].append(request.prompt - prefix)
            cached += 1
    total_pairs = candidate_pairs = candidate_groups = 0
    loanable = Counter()
    loanable_bursts = Counter()
    for suffixes in groups.values():
        if len(suffixes) < 2:
            continue
        total_pairs += len(suffixes) * (len(suffixes) - 1) // 2
        qualified = False
        present = set()
        for x, y in combinations(suffixes, 2):
            donor, borrower = min(x, y), max(x, y)
            if borrower < CHUNK_TOKENS or (donor_max and donor > donor_max):
                continue
            candidate_pairs += 1
            qualified = True
            for name, independent in free_peer_layers(model, donor).items():
                if independent:
                    loanable[name, "some"] += 1
                    present.add((name, "some"))
                if 2 * independent >= model.layers:
                    loanable[name, "half"] += 1
                    present.add((name, "half"))
        candidate_groups += qualified
        loanable_bursts.update(present)
    fc1, fc2 = workspace_sizes(CHUNK_TOKENS, 8, model.intermediate, PANEL_COLS)
    ext = {"both": 0, "fc1": 2 * fc2, "fc2": 2 * fc1}
    return [{
        "trace": trace, "model": model.name, "lru_blocks": model.resident_blocks, "lru_lag_ms": delay,
        "source_requests": len(requests), "supported_requests": supported, "cached_append_requests": cached,
        "same_arrival_cached_pairs": total_pairs, "candidate_pairs": candidate_pairs, "candidate_bursts": candidate_groups,
        "donor_max_tokens": donor_max or None, "borrower_window_tokens": CHUNK_TOKENS, "panel_cols": PANEL_COLS,
        "borrowed_operands": name, "required_external_workspace_bytes": ext[name],
        "pairs_with_independent_layers": loanable[name, "some"],
        "pairs_with_at_least_half_layers": loanable[name, "half"],
        "bursts_with_independent_layers": loanable_bursts[name, "some"],
        "bursts_with_at_least_half_layers": loanable_bursts[name, "half"],
    } for name in PLACEMENTS]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = []
    for name in ("conversation", "toolagent"):
        requests = load_trace(args.trace_dir / f"{name}_trace.jsonl")
        for model in MODELS:
            for delay in (50, 200, 1000):
                for donor_max in (512, 0):
                    rows.extend(count_pairs(name, model, delay, requests, donor_max=donor_max))
    write(args.output, rows)


if __name__ == "__main__":
    main()
