"""Validate expert scratch writes in physically disjoint, fenced KV tail regions."""

import argparse
from math import lcm
from pathlib import Path

import torch
import triton

from experiments.compact_moe_route.bench import capture
from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal, capture_checkpoint
from experiments.compact_moe_route.bench_model import measure
from experiments.compact_moe_route.bench_model_peak_budget import write_csv
from experiments.compact_moe_route.bench_paged_expert_scratch import planned_route
from experiments.compact_moe_route.bench_workspace import time_calls
from experiments.compact_moe_route.joint_route import prepare_joint_route
from src.moe_forward import moe_forward


def tail_offsets(lengths, *, block, guard, planes, row_elements, unit, first_offset):
    offsets = []
    for donor, length in enumerate(lengths):
        used = length % block
        # Block-aligned requests have no allocated partial final block.
        if not used or used + guard >= block:
            continue
        for plane in range(planes):
            start = first_offset + (donor * planes + plane) * block * row_elements
            first = start + (used + guard) * row_elements
            end = start + block * row_elements
            offsets.extend(range(first, end - unit + 1, unit))
    return offsets


def compare(inputs, weights, name, args, seed):
    a, ids, probabilities = inputs[:3]
    up, down = weights
    _, intermediate, hidden = down.shape
    top_k = ids.shape[1]
    unit = lcm(intermediate, args.panel)
    shapes = {"granite": (24, 8, 64), "granite31": (32, 8, 64), "olmoe": (16, 16, 128)}
    layers, heads, dim = shapes[name]
    planes = layers * 2 * (heads if args.layout == "head_major" else 1)
    row_elements = dim if args.layout == "head_major" else heads * dim
    block_elements = planes * args.page * row_elements
    ext = int(args.scratch_mib * 2**19)
    resident_start = ext + args.free_blocks * block_elements
    if ext % unit:
        raise ValueError("Use external scratch evenly divisible by the scratch page size")

    # Both variants use the same allocation. The control cannot write the private last blocks.
    donor_count = len(args.lengths)
    storage = a.new_full((resident_start + donor_count * block_elements,), 21.5)
    control = list(range(0, ext, unit))
    for index in range(args.free_blocks * planes):
        begin = ext + index * args.page * row_elements
        end = begin + args.page * row_elements
        control.extend(range(begin, end - unit + 1, unit))
    extra = tail_offsets(args.lengths, block=args.page, guard=args.guard, planes=planes,
                         row_elements=row_elements, unit=unit, first_offset=resident_start)
    outputs = {}
    calls = {}
    geometries = {}

    def schedule(label, offsets, fixed=None):
        pages = torch.tensor(offsets, device=a.device, dtype=torch.int32)
        if fixed is None:
            sizes = [rows for rows in range(1, min(a.shape[0], args.max_chunk) + 1)
                     if triton.cdiv(rows * top_k * intermediate, unit)
                     + triton.cdiv(rows * top_k * args.panel, unit) <= len(offsets)]
            if not sizes:
                raise ValueError("External and free blocks cannot hold one row")
            window = sizes[-1]
        else:
            window = fixed
        spans = [(first, min(first + window, a.shape[0])) for first in range(0, a.shape[0], window)]
        geometry = [(first, last, triton.cdiv((last - first) * top_k * intermediate, unit),
                     triton.cdiv((last - first) * top_k * args.panel, unit)) for first, last in spans]
        used = max(p + q for _, _, p, q in geometry)
        assert used <= len(offsets)
        out = torch.empty_like(a)

        def execute():
            for first, last, fc1, fc2 in geometry:
                selected = ids[first:last]
                route = prepare_joint_route(selected, selected[:0], up.shape[0])
                planned_route(a[first:last], selected, probabilities[first:last], weights, out[first:last],
                              storage, storage, args.panel, args.block_m, page_elements=unit, page_stride=1,
                              activation_pages=pages[:fc1], panel_pages=pages[fc1:fc1 + fc2], route=route)
            return out

        calls[label], outputs[label] = execute, out
        geometries[label] = window, used, offsets[:used]

    schedule("control", control)
    schedule("tail", control + extra)
    if extra:
        # Hold the schedule fixed to price scattered physical addresses separately.
        swap = min(len(extra), len(control))
        schedule("tail_same_window", extra[:swap] + control, geometries["control"][0])

    full_route = prepare_joint_route(ids, ids[:0], up.shape[0])
    reference = moe_forward(a, up, down, ids, probabilities, route=full_route,
                            config={"BLOCK_M": args.block_m}, fused_swiglu=True)
    graphs = {}
    mem = {}
    for label, run in calls.items():
        run()
        measured, stats = measure(run, label, False, True)
        del measured
        mem[label] = stats
        graphs[label] = capture(run)[0]
        storage.fill_(21.5)
        graphs[label].replay()
        assert_bitwise_equal(outputs[label], reference)
        protected = torch.ones(storage.numel(), device=storage.device, dtype=torch.bool)
        for offset in geometries[label][2]:
            protected[offset:offset + unit] = False
        assert (storage[protected] == 21.5).all().item()
    for label, elapsed in time_calls(graphs, seed).items():
        window, used, offsets = geometries[label]
        yield dict(mode=label, window=window, launches=triton.cdiv(a.shape[0], window),
                   slot_guard_tokens=args.guard, kv_page_tokens=args.page, kv_layout=args.layout,
                   free_blocks=args.free_blocks, external_scratch_bytes=ext * 2,
                   resident_pool_bytes=storage.nbytes, scratch_page_elements=unit,
                   control_addressable_bytes=len(control) * unit * 2, loan_addressable_bytes=len(extra) * unit * 2,
                   loan_used_bytes=sum(x >= resident_start for x in offsets) * unit * 2,
                   page_map_bytes=used * 4, expert_us=elapsed, exact=True, guard_exact=True, **mem[label])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", choices=("granite", "granite31", "olmoe"))
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--page", type=int, default=16)
    parser.add_argument("--layout", choices=("head_major", "token_major"), default="head_major")
    parser.add_argument("--guard", type=int, default=2)
    parser.add_argument("--lengths", type=int, nargs="+", default=(515, 772, 1028, 1541, 645, 902, 1158, 1415))
    parser.add_argument("--free-blocks", type=int, default=1)
    parser.add_argument("--scratch-mib", type=float, required=True)
    parser.add_argument("--max-chunk", type=int, default=512)
    parser.add_argument("--panel", type=int, choices=(128, 256, 512), default=256)
    parser.add_argument("--block-m", type=int, choices=(16, 32), default=16)
    args = parser.parse_args()
    if (min(args.page, args.guard, args.max_chunk, *args.lengths) <= 0 or args.free_blocks < 0
            or args.scratch_mib <= 0):
        parser.error("Use positive geometry and a nonnegative whole-block allowance")
    _, weights, cases = capture_checkpoint(args.model, args.corpus)
    rows = []
    for (split, size), layers in cases.items():
        if size not in (512, 2048):
            continue
        for layer, inputs in layers.items():
            rows.extend(dict(model=args.checkpoint, split=split, layer=layer, tokens=size,
                             panel=args.panel, block_m=args.block_m, **row)
                        for row in compare(inputs, weights[layer], args.checkpoint, args, layer + 271))
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()
