"""Benchmark exact FC1, FC2 and combine through disjoint scratch pages."""

import argparse
import csv
from pathlib import Path

import torch
import triton

from experiments.claude_grouped_gemm.grouped_gemm import (
    DEFAULT_CONFIG, grouped_gemm_direct_kernel, num_row_slots,
)
from experiments.compact_moe_route.bench import capture
from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal, capture_checkpoint
from experiments.compact_moe_route.bench_workspace import time_calls
from src.moe_forward import _combine_kernel, prepare_route


def gemm(a, b, out, offsets, rows, cols, inner, *, token_ids=None, input_rows=0, swiglu=False,
         input_pages=None, output_pages=None, page_elements=0, output_stride=None, block_m=32,
         input_slot=None, output_slot=None, page_stride=None):
    config = {**DEFAULT_CONFIG, "BLOCK_M": block_m}
    experts = b.shape[0]
    row_slots = num_row_slots(rows, experts, block_m)
    grid = (row_slots * triton.cdiv(cols, config["BLOCK_N"]),)
    if output_stride is None:
        output_stride = cols
    workspace_slot = input_slot if input_slot is not None else output_slot
    workspace_slots = a.shape[0] if input_slot is not None else out.shape[0]
    stride = page_elements if page_stride is None else page_stride
    grouped_gemm_direct_kernel[grid](
        a, b, out, offsets, rows, cols, inner, experts, row_slots,
        inner, 1, *b.stride(), output_stride, 1,
        BLOCK_M=block_m, BLOCK_N=config["BLOCK_N"], BLOCK_K=config["BLOCK_K"],
        BLOCK_E=max(16, triton.next_power_of_2(experts)), GROUP_M=config["GROUP_M"],
        token_ids=token_ids, input_rows=input_rows, SWIGLU=swiglu,
        input_pages=input_pages, output_pages=output_pages, PAGE_ELEMENTS=page_elements,
        workspace_slot=workspace_slot, workspace_slots=workspace_slots, workspace_output_slot=output_slot,
        input_slot_stride=stride if input_slot is not None else 0,
        output_slot_stride=stride if output_slot is not None else 0,
        PAGE_STRIDE=stride,
        num_warps=config["num_warps"], num_stages=config["num_stages"],
    )


def planned_route(activation, ids, probabilities, weights, out, activated, panel, panel_cols, block_m,
                  *, page_elements, activation_pages=None, panel_pages=None, route=None,
                  activation_slot=None, panel_slot=None, specialize_page_tables=False, page_stride=None):
    gate_up, down = weights
    tokens, hidden = activation.shape
    experts, intermediate, _ = down.shape
    assignments, top_k = ids.numel(), ids.shape[1]
    stride = page_elements if page_stride is None else page_stride
    if specialize_page_tables:
        if activation_pages is not None and activation_pages.numel() == 1:
            activation_slot, activation_pages = activation_pages[0], None
        if panel_pages is not None and panel_pages.numel() == 1:
            panel_slot, panel_pages = panel_pages[0], None
    page_pair = specialize_page_tables and panel_pages is not None and panel_pages.numel() == 2
    if route is None:
        route = prepare_route(ids, experts, kernel_sort=True, index_layout="mixed")
    gemm(activation, gate_up, activated, route.offsets, assignments, intermediate, hidden,
         token_ids=route.tokens, input_rows=tokens, swiglu=True, output_pages=activation_pages,
         page_elements=page_elements, block_m=block_m, output_slot=activation_slot, page_stride=page_stride)
    for begin in range(0, hidden, panel_cols):
        width = min(hidden - begin, panel_cols)
        total = tokens * width
        gemm(activated, down[..., begin:begin + width], panel, route.offsets, assignments, width, intermediate,
             input_pages=activation_pages, output_pages=panel_pages, page_elements=page_elements,
             output_stride=panel_cols, block_m=block_m, input_slot=activation_slot, output_slot=panel_slot,
             page_stride=page_stride)
        _combine_kernel[(triton.cdiv(total, 256),)](
            panel, route.inverse, probabilities, out[:, begin:begin + width], total, panel_cols, out.stride(0),
            width, top_k, 256, source_pages=panel_pages, PAGE_ELEMENTS=page_elements,
            workspace_slot=panel_slot, workspace_slots=panel.shape[0], source_slot_stride=stride,
            SOURCE_PAGE_PAIR=page_pair, PAGE_STRIDE=stride,
        )
    return out


def compare(inputs, weights, page_bytes, panel_cols, block_m, seed):
    activation, ids, probabilities = inputs[:3]
    _, down = weights
    experts, intermediate, _ = down.shape
    assignments = ids.numel()
    page_elements = page_bytes // activation.element_size()
    if page_elements % intermediate or page_elements % panel_cols:
        raise ValueError("Each power-of-two activation or panel row must fit within one page")
    activation_pages = triton.cdiv(assignments * intermediate, page_elements)
    panel_pages = triton.cdiv(assignments * panel_cols, page_elements)
    required = activation_pages + panel_pages
    direct = activation.new_empty((required, page_elements))
    page_storage = activation.new_full((2 * required, page_elements), 57.5)
    page_ids = torch.empty(required, device=activation.device, dtype=torch.int32)
    activation_table = page_ids[:activation_pages]
    panel_table = page_ids[activation_pages:]
    contiguous_ids = torch.arange(required, device=activation.device, dtype=torch.int32)
    even_ids = 2 * contiguous_ids
    reverse_ids = even_ids.flip(0)
    separate_graph_outputs = {label: torch.empty_like(activation) for label in ("direct", "paged")}
    route = prepare_route(ids, experts, kernel_sort=True, index_layout="mixed")

    def execute(paged):
        a_pages, c_pages = (activation_table, panel_table) if paged else (None, None)
        activated = page_storage if paged else direct[:activation_pages]
        panel = page_storage if paged else direct[activation_pages:]
        out = separate_graph_outputs["paged" if paged else "direct"]
        return planned_route(activation, ids, probabilities, weights, out, activated, panel, panel_cols, block_m,
                             page_elements=page_elements, activation_pages=a_pages, panel_pages=c_pages, route=route)

    page_ids.copy_(contiguous_ids)
    direct_graph, expected = capture(lambda: execute(False))
    paged_graph, actual = capture(lambda: execute(True))
    direct_graph.replay()
    for current in (even_ids, reverse_ids, contiguous_ids, even_ids):
        page_storage.fill_(57.5)
        page_ids.copy_(current)
        paged_graph.replay()
        assert_bitwise_equal(actual, expected)
        unused = torch.ones(2 * required, device=activation.device, dtype=torch.bool)
        unused[current.to(torch.int64)] = False
        assert (page_storage[unused] == 57.5).all().item()

    for layout, candidate in (("identity", contiguous_ids), ("interleaved", even_ids), ("reversed", reverse_ids)):
        page_ids.copy_(candidate)
        for method, us in time_calls({"direct": direct_graph, layout: paged_graph}, seed).items():
            yield {"layout": layout, "method": method, "expert_us": us, "page_bytes": page_bytes,
                   "required_pages": required, "workspace_bytes": required * page_bytes,
                   "page_table_bytes": page_ids.nbytes if method != "direct" else 0,
                   "page_rounding_bytes": required * page_bytes - assignments * (intermediate + panel_cols) * 2,
                   "output_bitwise_equal": True, "unused_pages_unchanged": True}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--block-m", type=int, choices=(16, 32), required=True)
    parser.add_argument("--page-kib", type=int, nargs="+", default=(64, 256))
    parser.add_argument("--panel-width", type=int, default=256)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    model, weights, cases = capture_checkpoint(args.model, args.corpus)
    with args.output.open("w", newline="") as file:
        writer = None
        for (split, size), layers in cases.items():
            if size not in (512, 2048):
                continue
            for layer, inputs in layers.items():
                for page_kib in args.page_kib:
                    for measurement in compare(inputs, weights[layer], page_kib * 1024, args.panel_width,
                                               args.block_m, 1009 + layer):
                        row = {"model": model, "split": split, "tokens": size, "layer": layer, **measurement}
                        if writer is None:
                            writer = csv.DictWriter(file, list(row))
                            writer.writeheader()
                        writer.writerow(row)
                    file.flush()
                print(model, split, size, layer, flush=True)


if __name__ == "__main__":
    main()
