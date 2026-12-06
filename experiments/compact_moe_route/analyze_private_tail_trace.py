"""Screen resident decode KV tail holes as a source of expert workspace."""

import argparse
from collections import deque
from dataclasses import dataclass
from itertools import product
from math import ceil, lcm
from pathlib import Path
from statistics import median

from experiments.compact_moe_route.analyze_cached_append_trace import Model, cached_requests, load_trace, write

MODELS = (
    (Model("granite", 24, 8, 64, 512, 2, 6, 512), 1024, .04),
    (Model("granite31", 32, 8, 64, 512, 4, 8, 384), 1536, .08),
    (Model("olmoe", 16, 16, 128, 1024, 4, 8, 128), 2048, .12),
)
PANEL = 256
TOP_K = 8


@dataclass(frozen=True)
class Snapshot:
    suffix: int
    live_lengths: tuple[int, ...]


def snapshots(requests, model, prefill_ms_per_token, slots, decode_ms):
    """Use the trace arrivals with a modelled prefill lane and fixed-rate decode slots."""
    active = [deque() for _ in range(slots)]
    available = [0.] * slots
    prefill_ready = 0.
    for request, prefix in cached_requests(requests, model.resident_blocks, 200):
        start = max(request.arrival, prefill_ready)
        suffix = request.prompt - prefix
        if 0 < prefix < request.prompt:
            lengths = []
            for lane in active:
                while lane and lane[0][1] <= start:
                    lane.popleft()
                if lane and lane[0][0] <= start:
                    begin, _, prompt = lane[0]
                    lengths.append(prompt + int((start - begin) / decode_ms))
            yield Snapshot(suffix, tuple(lengths))

        prefill_ready = start + 7. + suffix * prefill_ms_per_token
        if request.output:
            lane = min(range(slots), key=available.__getitem__)
            begin = max(available[lane], prefill_ready)
            end = begin + request.output * decode_ms
            active[lane].append((begin, end, request.prompt))
            available[lane] = end


def required_pool(rows, model, normalized_values, placement):
    """Choose where the two exact buffers fit, in elements, with optimal placement."""
    fc1, fc2 = rows * TOP_K * model.intermediate, rows * TOP_K * PANEL
    external = model.scratch_mib * 2**19
    if placement == "pooled":
        return max(0, fc1 + (0 if fc2 <= normalized_values else fc2) - external)
    needed = [fc1 + fc2]
    if fc1 <= external:
        needed.append(fc2)
    if fc2 <= external or fc2 <= normalized_values:
        needed.append(fc1)
    if fc1 + fc2 <= external or (fc1 <= external and fc2 <= normalized_values):
        needed.append(0)
    return min(needed)


def covered_layers(layers, needed, available, own_per_layer):
    if available >= needed:
        return layers
    if not own_per_layer:
        return 0
    layers_required = (needed - available + own_per_layer - 1) // own_per_layer
    return max(0, layers - layers_required)


def study(trace, model, hidden, screen, slots, decode_ms, targets):
    """Grant the control whole idle blocks, future own KV and the full norm slab."""
    unit = lcm(model.intermediate, PANEL)
    for page, guard, layout, free_blocks, target, placement in product(
        (1, 8, 16, 32), (2, 4), ("head_major", "token_major"), (0, 1, 4), targets, ("operand", "pooled"),
    ):
        values_per_column = model.head_dim * (model.heads if layout == "token_major" else 1)
        planes = 2 if layout == "token_major" else 2 * model.heads
        complete_page = page * values_per_column // unit * unit * planes
        free_values = free_blocks * model.layers * complete_page
        eligible = improved = late_layer = total_layers = urgent_layers = with_incumbent = possible = 0
        loan_count = []
        for request in screen:
            if request.suffix < target:
                continue
            eligible += 1
            with_incumbent += bool(request.live_lengths)
            normalized_values = request.suffix * hidden
            needed = required_pool(target, model, normalized_values, placement)
            own_per_layer = ceil(request.suffix / page) * complete_page
            tails = sum(max(0, (-length) % page - guard) * values_per_column // unit
                        for length in request.live_lengths)
            loan = tails * unit * planes * model.layers
            possible += bool(loan)
            loan_count.append(loan * 2)
            old = covered_layers(model.layers, needed, free_values, own_per_layer)
            new = covered_layers(model.layers, needed, free_values + loan, own_per_layer)
            improved += new > old
            late_layer += new == model.layers and old != model.layers
            total_layers += new - old
            urgent_layers += min(new, model.layers - 1) - min(old, model.layers - 1)
        yield dict(trace=trace, model=model.name, slots=slots, token_period_ms=decode_ms,
                   page_tokens=page, guard_tokens=guard, layout=layout, free_blocks=free_blocks,
                   target_tokens=target, panel_cols=PANEL, placement=placement,
                   requests=eligible, requests_with_incumbents=with_incumbent,
                   requests_with_loan=possible, requests_with_more_layers=improved,
                   requests_enabling_last_layer=late_layer, additional_layers=total_layers,
                   additional_nonterminal_layers=urgent_layers,
                   median_loan_bytes=median(loan_count) if loan_count else 0,
                   max_loan_bytes=max(loan_count, default=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--targets", type=int, nargs="+", default=(256, 512))
    args = parser.parse_args()
    if min(args.targets) < 1:
        parser.error("Use positive expert window sizes")
    rows = []
    for name in ("conversation", "toolagent"):
        requests = load_trace(args.trace_dir / f"{name}_trace.jsonl")
        for model, hidden, coefficient in MODELS:
            for slots, decode_ms in product((4, 8), (12, 30, 60)):
                screen = list(snapshots(requests, model, coefficient, slots, decode_ms))
                rows.extend(study(name, model, hidden, screen, slots, decode_ms, args.targets))
    write(args.output, rows)


if __name__ == "__main__":
    main()
