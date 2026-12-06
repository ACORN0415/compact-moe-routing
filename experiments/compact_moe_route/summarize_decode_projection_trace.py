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


def expert_entry_positions(kernels, phases, geometry, layers, router_order):
    projections = [i for i, name in enumerate(phases) if name == "projection"]
    gates = [i for i, name in enumerate(phases) if name == "router_gemv"]
    if len(projections) != layers * 4 or len(gates) != layers * geometry.requests:
        raise ValueError("Expert-entry ranges require four packed attention projections and singleton gates")
    boundaries = zip(projections[3::4], gates[::geometry.requests], strict=True)
    positions = []
    for output, gate in boundaries:
        indices = range(output + 1, gate)
        if not indices or any(phases[i] not in {"concatenate", "other"} for i in indices):
            raise ValueError("Unexpected kernels between the attention output and the gate")
        custom = sum(kernels[i]["kernel"] == "exact_expert_entry" for i in indices)
        if custom != int(router_order.startswith("fused-entry-")):
            raise ValueError("Unexpected exact expert-entry launch count")
        positions.extend(indices)
    return positions


def norm_projection_positions(kernels, phases, geometry, router_order):
    attention_q = [i for i, name in enumerate(phases) if name == "projection"][::4]
    vocabulary = [i for i, name in enumerate(phases) if name == "vocabulary"]
    for starts, exact, tag in (
        (attention_q, router_order in ("fused-entry-inputnorm", "fused-entry-allnorm"), "pre_attention_norm"),
        (vocabulary, router_order == "fused-entry-allnorm", "pre_vocabulary_norm"),
    ):
        for stop in starts:
            if exact:
                if stop < 1 or kernels[stop-1]["kernel"] != "exact_expert_entry":
                    raise ValueError(f"Expected exact singleton RMSNorm before {tag}")
                yield stop-1, tag
            else:
                begin = stop - 8 * geometry.requests - 1
                if (begin < 0 or phases[stop-1] != "concatenate"
                        or any(phases[i] != "other" for i in range(begin, stop-1))
                        or sum(kernels[i]["kernel"] == "reduce_kernel" for i in range(begin, stop-1))
                        != geometry.requests):
                    raise ValueError(f"Expected per-request norm and concatenate before {tag}")
                for index in range(begin, stop):
                    yield index, tag


def prefill_norm_positions(kernels, expected_layers, tokens, exact, olmoe):
    if exact:
        norms = [i for i, kernel in enumerate(kernels) if kernel["kernel"] == "exact_prefill_norm"]
        if len(norms) != 2 * expected_layers:
            raise ValueError("Unexpected number of exact prompt normalization kernels")
        return norms
    means = [i for i, kernel in enumerate(kernels)
             if ("MeanOps<float, float, float, float>" in kernel["demangled"]
                 and kernel["block_x"] == 32 and kernel["block_y"] == 16
                 and kernel["grid_x"] == ceil(tokens / 16))]
    if olmoe and len(means) == 4 * expected_layers:
        # Q/K normalization uses the same geometry between the two model normalizations.
        means = [mean for index, mean in enumerate(means) if index % 4 in (0, 3)]
    if len(means) != 2 * expected_layers:
        raise ValueError(f"Unexpected number of PyTorch prompt means: {len(means)}")
    positions = []
    for mean in means:
        if ("pow_tensor_scalar_kernel_impl<float, float>" not in kernels[mean-1]["demangled"]
                or "rsqrt_kernel_cuda" not in kernels[mean+2]["demangled"]):
            raise ValueError("Unexpected PyTorch prompt normalization sequence")
        positions.extend(range(mean - 2, mean + 6))
    return positions


def expert_epilogue_positions(kernels, phases, scenario, router_order):
    if not router_order or not router_order.startswith(("fused-entry-separate-", "fused-entry-epilogue-")):
        raise ValueError("Use the paired expert boundary profile")
    separate = router_order.startswith("fused-entry-separate-")
    operations = ("MulFunctor<float>", "CUDAFunctor_add<c10::Half>") if scenario.startswith("granite") else (
        "CUDAFunctor_add<c10::Half>",
    )
    for index, kind in enumerate(phases):
        if kind != "expert_combine":
            continue
        if separate:
            next_kernels = kernels[index + 1:index + 1 + len(operations)]
            if len(next_kernels) != len(operations) or any(
                operation not in item["demangled"] for operation, item in zip(operations, next_kernels, strict=True)
            ):
                raise ValueError("Missing packed FP16 residual operations after expert combine")
            yield from range(index + 1, index + 1 + len(operations))
        elif index + 1 < len(kernels) and any(
            operation in kernels[index + 1]["demangled"] for operation in operations
        ):
            raise ValueError("Unexpected separate residual operation after fused expert combine")


def summarize(database, *, profile_expert_entry=False, profile_norm_banks=False, profile_expert_epilogue=False,
              profile_prefill_norm=False):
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
                phases = [phase(kernel, geometry, decode, profile_router=bool(router_order)) for kernel in kernels]
                if profile_expert_entry and decode:
                    if not (method.startswith("rows") and router_order
                            and (router_order == "batched" or router_order.startswith("fused-"))):
                        raise ValueError("Expert-entry profiling requires packed attention and singleton router projections")
                    for index in expert_entry_positions(kernels, phases, geometry, expected_layers[stage], router_order):
                        phases[index] = "expert_entry"
                if profile_norm_banks and decode:
                    if router_order not in ("batched", "fused-padded", "fused-entry-direct",
                                            "fused-entry-inputnorm", "fused-entry-allnorm"):
                        raise ValueError("Expected paired PyTorch or exact normalization paths")
                    for index, tag in norm_projection_positions(kernels, phases, geometry, router_order):
                        phases[index] = tag
                if profile_prefill_norm and not decode:
                    prompt_tokens = {"granite_conversation": 386, "granite31_toolagent": 816, "toolagent": 817}
                    layers = {"prefill_front": geometry.layers - 1, "prefill_expert": 0, "prefill_final": 1}
                    for index in prefill_norm_positions(
                        kernels, layers[stage], int(selected.get("prefill_rows") or prompt_tokens[scenario]),
                        selected["prefill_exact_norm"] == "1", scenario == "toolagent",
                    ):
                        phases[index] = "prefill_rms"
                if profile_expert_epilogue and decode:
                    for index in expert_epilogue_positions(kernels, phases, scenario, router_order):
                        phases[index] = "expert_residual"
                for index, (kernel, kind) in enumerate(zip(kernels, phases, strict=True)):
                    by_phase.setdefault(kind, []).append(kernel["end_ns"] - kernel["begin_ns"])
                    if kind in raw_phases or kind in {"expert_entry", "expert_residual", "pre_attention_norm",
                                                      "pre_vocabulary_norm", "prefill_rms"}:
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
    parser.add_argument("--expert-entry", action="store_true",
                        help="Record kernels between each packed O projection and the first singleton gate")
    parser.add_argument("--normalization-banks", action="store_true",
                        help="Record the singleton norm and packing before QKV and the vocabulary projection")
    parser.add_argument("--expert-epilogue", action="store_true",
                        help="Record FP16 scaling and residual writes after the separate expert combine")
    parser.add_argument("--prefill-normalization", action="store_true",
                        help="Record the exact and native RMSNorms in the prompt lane")
    args = parser.parse_args()
    phases, selected = [], []
    for database in args.databases:
        for timing, raw in summarize(database, profile_expert_entry=args.expert_entry,
                                     profile_norm_banks=args.normalization_banks, profile_expert_epilogue=args.expert_epilogue,
                                     profile_prefill_norm=args.prefill_normalization):
            phases.append(timing)
            selected.extend(raw)
    write_csv(args.summary, phases)
    write_csv(args.kernels, selected)


if __name__ == "__main__":
    main()
