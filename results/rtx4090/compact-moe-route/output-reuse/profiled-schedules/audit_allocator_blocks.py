"""Attribute the physical Granite layer peak to each live CUDA tensor allocation."""
import argparse
import csv
from pathlib import Path

import torch

from experiments.compact_moe_route.bench_checkpoint import assert_bitwise_equal, capture_checkpoint
from experiments.compact_moe_route.bench_output_workspace import make_plan
from experiments.compact_moe_route.bench_profiled_workspace import fit_cost
from experiments.compact_moe_route.workspace_output import plan_workspace, run_output_workspace
from moe_forward import moe_forward


def resident_blocks():
    result = {}
    for segment in torch.cuda.memory._snapshot()["segments"]:
        if segment["device"] != torch.cuda.current_device():
            continue
        address = segment["address"]
        for block in segment["blocks"]:
            result[address] = (block, segment)
            address += block["size"]
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--allocator-label", required=True)
    args = parser.parse_args()
    model, weights, cases = capture_checkpoint(args.model, args.corpus)
    assert model == "granitemoe"
    observations = []
    for layer, (a, ids, probs, *_) in cases["validation", 512].items():
        up, down = weights[layer]
        experts, intermediate, hidden = down.shape
        shape = (512, hidden, intermediate, experts, ids.shape[1])
        cost = fit_cost(args.calibration, model, 16, hidden, intermediate, experts, ids.shape[1])
        reference = moe_forward(a, up, down, ids, probs, route_kernel_sort=True, fused_swiglu=True,
                                config={"BLOCK_M": 16})
        for margin in (0, .25, .5, .75, 1):
            budget = int((4.5 - margin) * 2**20)
            plans = {"existing": make_plan(shape, ("adaptive16", 128, 16), budget),
                     "measured": plan_workspace(*shape, 128, budget, reuse=True, chunk_cost=cost, cost_quantum=16)}
            for method, plan in plans.items():
                run_output_workspace(a, ids, probs, (up, down), plan, 16)
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                before = resident_blocks()
                allocated = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                blocks = []

                def inspect(**tensors):
                    live = resident_blocks()
                    for role, v in tensors.items():
                        if v is None or not v.nbytes:
                            continue
                        address = v.data_ptr()
                        record, segment = live[address]
                        previous = before.get(address)
                        assert record["state"] == "active_allocated" and record["requested_size"] == v.nbytes
                        blocks.append({"role": role, "requested_bytes": record["requested_size"],
                                       "physical_bytes": record["size"],
                                       "previous_block_bytes": previous[0]["size"] if previous else None,
                                       "previous_block_state": previous[0]["state"] if previous else None,
                                       "segment_size_bytes": segment["total_size"]})

                output = run_output_workspace(a, ids, probs, (up, down), plan, 16, allocation_probe=inspect)
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_allocated() - allocated
                assert_bitwise_equal(output, reference)
                for block in blocks:
                    observations.append({"allocator": args.allocator_label, "layer": layer, "policy": method,
                                         "planning_margin_mib": margin, "additional_peak_bytes": peak,
                                         "predicted_bytes": plan.allocated_bytes, **block})
                del output
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, observations[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(observations)


if __name__ == "__main__":
    main()
