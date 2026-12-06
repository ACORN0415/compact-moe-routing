"""Separate decode projections, attention and experts in paired Nsight Systems exports."""

import argparse
import csv
from math import ceil
from pathlib import Path
import sqlite3
from typing import NamedTuple

from experiments.compact_moe_route.bench_model_peak_budget import write_csv


class Geometry(NamedTuple):
    layers: int
    requests: int
    projection_grids: tuple[int, ...]
    router_grid: int
    vocabulary: int
    vocabulary_grid: int


MODELS = {
    "granite_conversation": Geometry(24, 8, (128, 256), 8, 49155, 3073),
    "granite31_toolagent": Geometry(32, 8, (128, 384), 10, 49155, 3073),
    "conversation": Geometry(16, 8, (512,), 16, 50304, 12576),
    "toolagent": Geometry(16, 6, (512,), 16, 50304, 12576),
}

STAGES = {
    "prefill_front", "prefill_expert", "prefill_final",
    "decode_first_front", "decode_first_tail", "decode_second",
}
KERNEL_PHASES = {"projection", "vocabulary", "expert_projection", "expert_combine"}
ROUTER_KERNELS = {
    "gatherTopK": "router_topk",
    "bitonicSortKVInPlace": "router_sort",
    "softmax_warp_forward": "router_softmax",
}


def phase(kernel, geometry, decode, profile_router=False):
    name, demangled, grid_x = kernel["kernel"], kernel["demangled"], kernel["grid_x"]
    if decode and profile_router and name == "fused_router_select":
        return "router_fused_selection"
    if decode and profile_router and name in ROUTER_KERNELS:
        return ROUTER_KERNELS[name]
    if decode and name == "decode_gemv":
        if profile_router and grid_x == geometry.router_grid:
            return "router_gemv"
        return "vocabulary" if grid_x == ceil(geometry.vocabulary / 4) else "projection"
    if "internal::gemvx::kernel" in demangled:
        if grid_x == geometry.vocabulary_grid:
            return "vocabulary"
        if decode and grid_x in geometry.projection_grids:
            return "projection"
        if decode and grid_x == geometry.router_grid:
            return "router_gemv"
    if name == "_combine_kernel":
        return "expert_combine"
    if name in {"_slot_project", "grouped_gemm_direct_kernel"}:
        return "expert_projection"
    if name.startswith("flash_fwd"):
        return "attention"
    if name.startswith("CatArrayBatchedCopy"):
        return "concatenate"
    return "other"


def summarize(database):
    with database.with_suffix(".csv").open(newline="") as handle:
        measured = list(csv.DictReader(handle))
    verified = {(r["scenario"], r["policy"], r["offset"], r["order"], r["repeat"], r["projection_policy"]): r
                for r in measured}
    if len(verified) != len(measured) or not verified or any(r["exact"] != "True" for r in measured):
        raise ValueError(f"Expected unique, verified execution rows beside {database}")
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        ranges = db.execute("""
            SELECT n.start, n.end, n.globalTid, coalesce(n.text, s.value) AS label
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
            WHERE n.end IS NOT NULL AND coalesce(n.text, s.value) LIKE 'tail-%'
            ORDER BY n.start
        """).fetchall()
        steps = [r for r in ranges if r["label"].startswith("tail-stage/")]
        methods = {r["projection_policy"] for r in measured}
        seen = set()
        for wave in (r for r in ranges if r["label"].startswith("tail-wave/")):
            _, scenario, policy, offset, order, repeat, *tag_method = wave["label"].split("/")
            if len(tag_method) == 1:
                method, = tag_method
            elif not tag_method and len(methods) == 1:
                method, = methods
            else:
                raise ValueError(f"Missing or ambiguous projection policy in {wave['label']}")
            key = scenario, policy, offset, order, repeat, method
            selected = verified[key]
            geometry = MODELS[scenario]
            router_order = selected.get("router_order")
            raw_phases = (KERNEL_PHASES | {"router_gemv", "router_fused_selection", *ROUTER_KERNELS.values()}
                          if router_order else KERNEL_PHASES)
            stages = {}
            for begin, end, thread, label in steps:
                if not (thread == wave["globalTid"] and wave["start"] <= begin <= end <= wave["end"]):
                    continue
                stage = label.removeprefix("tail-stage/")
                if stage in stages:
                    raise ValueError(f"Duplicate stage {stage} in {key}")
                launches = db.execute("""
                    SELECT r.correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME r
                    JOIN StringIds s ON s.id = r.nameId
                    WHERE r.start >= ? AND r.end <= ? AND r.globalTid = ?
                      AND s.value LIKE 'cudaGraphLaunch%'
                """, (begin, end, thread)).fetchall()
                if len(launches) != 1:
                    raise ValueError(f"Expected a single Graph launch for {key} {stage}")
                kernels = db.execute("""
                    SELECT k.start AS begin_ns, k.end AS end_ns, k.streamId AS stream, n.value AS kernel,
                           d.value AS demangled, k.gridX AS grid_x, k.gridY AS grid_y, k.gridZ AS grid_z,
                           k.blockX AS block_x, k.blockY AS block_y, k.registersPerThread AS registers,
                           coalesce(k.greenContextId, 0) AS green_context
                    FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds n ON n.id = k.shortName
                    JOIN StringIds d ON d.id = k.demangledName
                    WHERE k.correlationId = ? ORDER BY k.start
                """, launches[0]).fetchall()
                if not kernels or len({k["stream"] for k in kernels}) != 1:
                    raise ValueError(f"Expected single-stream GPU kernels for {key} {stage}")
                stages[stage] = kernels
            if stages.keys() != STAGES or key in seen:
                raise ValueError(f"Unexpected stages or duplicate execution {key}")
            seen.add(key)
            release = int(selected["release_layers"])
            expected_layers = {
                "decode_first_front": release, "decode_first_tail": geometry.layers - release,
                "decode_second": geometry.layers,
            }
            for stage, kernels in stages.items():
                decode = stage in expected_layers
                by_phase = {}
                raw = {}
                identity = dict(profile=database.stem, scenario=scenario, method=method, offset=offset,
                                order=order, repeat=repeat, stage=stage)
                for index, kernel in enumerate(kernels):
                    kind = phase(kernel, geometry, decode, profile_router=bool(router_order))
                    by_phase.setdefault(kind, []).append(kernel["end_ns"] - kernel["begin_ns"])
                    if kind in raw_phases:
                        raw.setdefault(kind, []).append(dict(**identity, index=index, phase=kind, **dict(kernel)))
                if decode:
                    launches_per_layer = 4 if method.startswith("rows") else 4 * geometry.requests
                    if len(by_phase.get("projection", [])) != expected_layers[stage] * launches_per_layer:
                        raise ValueError(f"Projection launch count differs from {key} {stage}")
                    vocabulary_calls = 0 if stage == "decode_first_front" else (
                        1 if "-head" in method else geometry.requests
                    )
                    if len(by_phase.get("vocabulary", [])) != vocabulary_calls:
                        raise ValueError(f"Vocabulary launch count differs from {key} {stage}")
                    if router_order:
                        layers = expected_layers[stage]
                        stage_router = router_order
                        if router_order == "b2-batched":
                            stage_router = "batched" if stage == "decode_second" else "singleton"
                        projection_calls = layers * (1 if stage_router == "shared" else geometry.requests)
                        selector_calls = layers * (geometry.requests if stage_router in ("singleton", "reordered") else 1)
                        if len(by_phase.get("router_gemv", [])) != projection_calls:
                            raise ValueError(f"Router projection launch count differs from {key} {stage}")
                        if stage_router.startswith("fused-"):
                            if len(by_phase.get("router_fused_selection", [])) != layers or (
                                any(name in by_phase for name in ROUTER_KERNELS.values())
                            ):
                                raise ValueError(f"Fused router launch count differs from {key} {stage}")
                        elif any(len(by_phase.get(name, [])) != selector_calls for name in ROUTER_KERNELS.values()):
                            raise ValueError(f"Router selection launch count differs from {key} {stage}")
                wall = max(k["end_ns"] for k in kernels) - min(k["begin_ns"] for k in kernels)
                for name, durations in by_phase.items():
                    yield dict(**identity, phase=name, calls=len(durations), sum_kernel_ns=sum(durations),
                               stage_gpu_span_ns=wall), raw.get(name, [])
        if seen != verified.keys():
            raise ValueError(f"NVTX observations do not match all verified rows in {database}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("kernels", type=Path)
    parser.add_argument("databases", type=Path, nargs="+")
    args = parser.parse_args()
    phases, selected = [], []
    for database in args.databases:
        for timing, raw in summarize(database):
            phases.append(timing)
            selected.extend(raw)
    write_csv(args.summary, phases)
    write_csv(args.kernels, selected)


if __name__ == "__main__":
    main()
