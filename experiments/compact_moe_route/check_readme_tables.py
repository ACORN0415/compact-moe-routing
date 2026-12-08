"""Recompute the figures quoted in README sections 43 to 63 from their CSVs.

Prints one line per quoted range and whether the README contains the
formatted value, so tables are checked against the data instead of by eye.
"""

import csv
import statistics
import sys
from pathlib import Path

ROOT = Path("results/rtx3080/routing-storage")


def rows(name):
    return list(csv.DictReader((ROOT / name).open()))


def span(values, digits=3):
    return f"{min(values):.{digits}f}–{max(values):.{digits}f}"


def main():
    readme = (ROOT / "README.md").read_text()
    quoted = []
    aten = rows("aten-layer.csv")
    for label, pick in (("Granite", lambda r: r["model"] == "granite"),
                        ("Qwen 2,048", lambda r: r["model"] == "qwen36" and r["tokens"] == "2048"),
                        ("Qwen 12,288", lambda r: r["model"] == "qwen36" and r["tokens"] == "12288")):
        mine = [r for r in aten if pick(r) and r["method"] == "aten_checkpoint"]
        quoted.append((f"43 {label} layer ratio", span([float(r["layer_ratio"]) for r in mine])))
        quoted.append((f"43 {label} route ratio", span([float(r["route_ratio"]) for r in mine])))
        quoted.append((f"43 {label} peak MB", f"{int(mine[0]['layer_peak_bytes']) / 2**20:.1f} MB"))
        quoted.append((f"43 {label} kept bytes", f"{int(mine[0]['kept_bytes']):,}"))
    real = rows("aten-layer-real.csv")
    for label, pick in (("Granite", lambda r: r["model"] == "granite"),
                        ("Qwen 2,048", lambda r: r["model"] == "qwen36" and r["tokens"] == "2048"),
                        ("Qwen 12,288", lambda r: r["model"] == "qwen36" and r["tokens"] == "12288")):
        mine = [r for r in real if pick(r) and r["method"] == "aten_checkpoint"]
        quoted.append((f"46 real {label} layer ratio", span([float(r["layer_ratio"]) for r in mine])))
        quoted.append((f"46 real {label} route ratio", span([float(r["route_ratio"]) for r in mine])))
        quoted.append((f"46 real {label} peak MB", f"{int(mine[0]['layer_peak_bytes']) / 2**20:,.1f} MB"))
        quoted.append((f"46 real {label} kept bytes", f"{int(mine[0]['kept_bytes']):,}"))
    for r in rows("aten-layer-large.csv"):
        if int(r["tokens"]) > 65536 and r["method"] in ("aten_checkpoint", "sorted_maps_gather"):
            quoted.append((f"46 large {r['tokens']} {r['method']} kept bytes", f"{int(r['kept_bytes']):,}"))
            quoted.append((f"46 large {r['tokens']} {r['method']} peak MB", f"{int(r['layer_peak_bytes']) / 2**20:,.1f} MB"))
            if r["method"] == "aten_checkpoint":
                quoted.append((f"46 large {r['tokens']} ratios", f"({float(r['layer_ratio']):.3f})"))
                quoted.append((f"46 large {r['tokens']} route ratio", f"({float(r['route_ratio']):.3f})"))
    split = rows("aten-layer-split.csv")
    for pick in (lambda r: r["model"] == "granite", lambda r: r["tokens"] == "12288",
                 lambda r: r["model"] == "qwen36" and r["tokens"] == "2048"):
        for method in ("aten_route_stock_sum", "sorted_route_aten_combine", "aten_checkpoint"):
            mine = [r for r in split if pick(r) and r["method"] == method]
            label = f"47 {mine[0]['model']} {mine[0]['tokens']} {method}"
            quoted.append((f"{label} layer ratio", span([float(r["layer_ratio"]) for r in mine])))
            quoted.append((f"{label} route ratio", span([float(r["route_ratio"]) for r in mine])))
            quoted.append((f"{label} peak MB", f"{int(mine[0]['layer_peak_bytes']) / 2**20:,.1f} MB"))
    stored = rows("aten-layer-map-combine.csv")
    for pick in (lambda r: r["model"] == "granite", lambda r: r["tokens"] == "12288",
                 lambda r: r["model"] == "qwen36" and r["tokens"] == "2048"):
        for method in ("sorted_maps_map_combine", "aten_maps_map_combine", "aten_checkpoint"):
            mine = [r for r in stored if pick(r) and r["method"] == method]
            label = f"48 {mine[0]['model']} {mine[0]['tokens']} {method}"
            quoted.append((f"{label} layer ratio", span([float(r["layer_ratio"]) for r in mine])))
            quoted.append((f"{label} route ratio", span([float(r["route_ratio"]) for r in mine])))
            quoted.append((f"{label} peak MB", f"{int(mine[0]['layer_peak_bytes']) / 2**20:,.1f} MB"))
            quoted.append((f"{label} kept bytes", f"{int(mine[0]['kept_bytes']):,}"))
    partition = rows("aten-layer-partition.csv")
    for pick in (lambda r: r["model"] == "granite", lambda r: r["tokens"] == "12288",
                 lambda r: r["model"] == "qwen36" and r["tokens"] == "2048"):
        for method in ("sorted_maps_map_combine", "keysort_maps_map_combine", "cumsum_maps_map_combine",
                       "aten_maps_map_combine"):
            mine = [r for r in partition if pick(r) and r["method"] == method]
            label = f"49 {mine[0]['model']} {mine[0]['tokens']} {method}"
            quoted.append((f"{label} layer ratio", span([float(r["layer_ratio"]) for r in mine])))
            quoted.append((f"{label} route ratio", span([float(r["route_ratio"]) for r in mine])))
    decode = rows("aten-layer-decode.csv")
    for model in ("granite", "qwen36"):
        for tokens in ("1", "128"):
            for method in ("sorted_maps_map_combine", "aten_maps_map_combine", "aten_checkpoint"):
                mine = [r for r in decode if r["model"] == model and r["tokens"] == tokens and r["method"] == method]
                label = f"50 {model} {tokens} {method}"
                quoted.append((f"{label} layer ratio", span([float(r["layer_ratio"]) for r in mine])))
                quoted.append((f"{label} route ratio", span([float(r["route_ratio"]) for r in mine])))
                times = [float(r["route_us"]) for r in mine]
                quoted.append((f"{label} route us", f"{min(times):.0f}–{max(times):.0f} µs"))
    for name, groups, methods in (
            ("aten-layer-partition-nosync.csv", (("granite", "2048"), ("qwen36", "2048"), ("qwen36", "12288")),
             ("sorted_maps_map_combine", "aten_maps_map_combine", "aten_checkpoint")),
            ("aten-layer-decode-nosync.csv", (("granite", "1"), ("granite", "128"), ("qwen36", "1"), ("qwen36", "128")),
             ("sorted_maps_map_combine", "aten_maps_map_combine", "aten_checkpoint"))):
        data = rows(name)
        for model, tokens in groups:
            for method in methods:
                mine = [r for r in data if r["model"] == model and r["tokens"] == tokens and r["method"] == method]
                label = f"51 {name[11:20]} {model} {tokens} {method}"
                quoted.append((f"{label} layer ratio", span([float(r["layer_ratio"]) for r in mine])))
                quoted.append((f"{label} route ratio", span([float(r["route_ratio"]) for r in mine])))
                times = [float(r["route_us"]) for r in mine]
                quoted.append((f"{label} route us", f"{min(times):,.0f}–{max(times):,.0f} µs"))
    again = [r for r in rows("aten-layer-nosync.csv") if r["method"] == "aten_checkpoint"]
    for label, pick in (("granite", lambda r: r["model"] == "granite"),
                        ("qwen 2048", lambda r: r["model"] == "qwen36" and r["tokens"] == "2048"),
                        ("qwen 12288", lambda r: r["tokens"] == "12288")):
        mine = [r for r in again if pick(r)]
        quoted.append((f"51 random {label} layer ratio", span([float(r["layer_ratio"]) for r in mine])))
        quoted.append((f"51 random {label} route ratio", span([float(r["route_ratio"]) for r in mine])))
    for r in again:
        if r["tokens"] in ("98304", "131072"):
            quoted.append((f"51 random {r['tokens']} ratios",
                           f"({float(r['route_ratio']):.3f}) | {float(r['layer_ratio']):.3f}"))
    for r in rows("aten-layer-map-combine-large.csv"):
        if r["tokens"] in ("98304", "131072") and r["method"] in ("sorted_maps_map_combine", "aten_maps_map_combine",
                                                                   "aten_checkpoint"):
            quoted.append((f"48 large {r['tokens']} {r['method']}",
                           f"{int(r['kept_bytes']):,} | {int(r['layer_peak_bytes']) / 2**20:,.1f} MB | "
                           f"{float(r['layer_us']) / 1e3:.2f} ms ({float(r['layer_ratio']):.3f}) | "
                           f"{float(r['route_us']) / 1e3:.2f} ms ({float(r['route_ratio']):.3f})"))
    for name, groups in (("aten-layer-backward.csv", (("granite", "2048"), ("qwen36", "2048"))),
                         ("aten-layer-backward-12288.csv", (("qwen36", "12288"),))):
        data = rows(name)
        for model, tokens in groups:
            for method in ("sorted_maps_scatter", "aten_checkpoint"):
                mine = [r for r in data if r["model"] == model and r["tokens"] == tokens and r["method"] == method]
                label = f"52 {model} {tokens} {method}"
                quoted.append((f"{label} step ratio", span([float(r["step_ratio"]) for r in mine])))
                quoted.append((f"{label} peak", f"{int(mine[0]['step_peak_bytes']) / 2**20:,.1f} MB"))
    for r in rows("aten-model.csv"):
        quoted.append((f"53 {r['kind']} {r['batch']}x{r['tokens']} {r['implementation']}",
                       f"{float(r['forward_us']) / 1e3:.1f} ms"))
        if r["implementation"] == "moe_checkpoint":
            quoted.append((f"53 {r['kind']} {r['batch']}x{r['tokens']} ratio",
                           f"{float(r['ratio_to_grouped_mm']):.3f} ({float(r['grouped_q1']):.3f}–{float(r['grouped_q3']):.3f})"))
    for r in rows("aten-model-split.csv"):
        if r["implementation"] in ("sort_map_combine", "checkpoint_maps", "moe_checkpoint"):
            quoted.append((f"53 split {r['kind']} {r['batch']}x{r['tokens']} {r['implementation']}",
                           f"{float(r['ratio_to_grouped_mm']):.3f} ({float(r['grouped_q1']):.3f}–{float(r['grouped_q3']):.3f})"))
    for r in rows("aten-model-train.csv"):
        quoted.append((f"53 train {r['tokens']} {r['implementation']}", f"{float(r['step_us']) / 1e3:,.1f} ms"))
        if r["implementation"] == "moe_checkpoint":
            quoted.append((f"53 train {r['tokens']} ratio",
                           f"{float(r['ratio_to_grouped_mm']):.3f} ({float(r['grouped_q1']):.3f}–{float(r['grouped_q3']):.3f})"))
    for r in rows("aten-model-batched.csv"):
        if r["implementation"] in ("batched_mm", "moe_checkpoint") and (r["kind"] == "decode" or r["tokens"] in ("128", "512") and r["batch"] == "1"):
            quoted.append((f"53 batched {r['kind']} {r['batch']}x{r['tokens']} {r['implementation']}",
                           f"{float(r['ratio_to_grouped_mm']):.3f} ({float(r['grouped_q1']):.3f}–{float(r['grouped_q3']):.3f})"))
    for r in rows("aten-model-generate.csv"):
        if r["implementation"] == "grouped_mm":
            quoted.append((f"53 generate {r['batch']} default", f"{float(r['generate_us']) / 1e3:,.1f} ms"))
        elif r["implementation"] != "eager":
            quoted.append((f"53 generate {r['batch']} {r['implementation']}",
                           f"{float(r['ratio_to_grouped_mm']):.3f} ({float(r['grouped_q1']):.3f}–{float(r['grouped_q3']):.3f})"))
    versus = rows("aten-layer-vs-transformers.csv")
    for model, tokens in (("granite", "2048"), ("qwen36", "2048"), ("qwen36", "12288")):
        for method in ("transformers_grouped_mm", "sorted_maps_gather", "sorted_maps_map_combine", "aten_maps_map_combine", "aten_checkpoint"):
            mine = [r for r in versus if r["model"] == model and r["tokens"] == tokens and r["method"] == method]
            label = f"54 {model} {tokens} {method}"
            quoted.append((f"{label} peak", f"{int(mine[0]['layer_peak_bytes']) / 2**20:,.1f} MB"))
            if method != "transformers_grouped_mm":
                quoted.append((f"{label} layer ratio", span([float(r["layer_ratio"]) for r in mine])))
                quoted.append((f"{label} route ratio", span([float(r["route_ratio"]) for r in mine])))
    versus = rows("aten-layer-vs-transformers-decode.csv")
    for model in ("granite", "qwen36"):
        for tokens in ("1", "16", "128"):
            for method in ("aten_maps_map_combine", "aten_checkpoint"):
                mine = [r for r in versus if r["model"] == model and r["tokens"] == tokens and r["method"] == method]
                quoted.append((f"54 decode {model} {tokens} {method}", span([float(r["layer_ratio"]) for r in mine])))
    for r in rows("aten-train-capacity.csv"):
        label = f"55 {r['batch']}x{r['length']} {r['implementation']}"
        quoted.append((f"{label} peak", f"{int(r['step_peak_bytes']) / 2**20:,.0f} MB"))
        quoted.append((f"{label} attention", f"{int(r['attention_retained_bytes']) / 2**20:,.0f} MB"))
        if r["implementation"] == "moe_checkpoint":
            quoted.append((f"{label} peak ratio", f"({float(r['peak_ratio_to_grouped_mm']):.3f})"))
            quoted.append((f"{label} time ratio", f"{float(r['time_ratio_to_grouped_mm']):.3f}"))
            quoted.append((f"{label} moe", f"/ {int(r['moe_retained_bytes']) / 2**20:,.0f} MB"))
    for name, columns in (("triton-model.csv", ("triton_checkpoint", "triton_mixed")),
                          ("triton-model-split.csv", ("triton_gemm_only", "triton_checkpoint"))):
        for r in rows(name):
            label = f"56 {name} {r['batch']}x{r['length']} {r['implementation']}"
            if r["implementation"] in columns:
                quoted.append((label, f"{float(r['ratio_to_grouped_mm']):.3f} ({float(r['grouped_q1']):.3f}–{float(r['grouped_q3']):.3f})"))
            elif r["implementation"] == "grouped_mm" or name == "triton-model.csv":
                quoted.append((label, f"{float(r['forward_us']) / 1e3:.1f} ms"))
    reference = rows("aten-fp32-reference.csv")
    for length in ("128", "512"):
        for name in ("eager", "grouped_mm", "moe_checkpoint"):
            mine = [r for r in reference if r["length"] == length and r["implementation"] == name and r["dtype"] == "bfloat16"]
            for column, digits in (("logits_rel_l2", 4), ("argmax_agreement", 3), ("grad_rel_l2_layer0", 3),
                                   ("grad_rel_l2_layer12", 3), ("grad_rel_l2_layer23", 3)):
                values = [float(r[column]) for r in mine]
                quoted.append((f"57 {length} {name} {column}",
                               f"{statistics.median(values):.{digits}f} ({min(values):.{digits}f}–{max(values):.{digits}f})"))
    for r in rows("triton-train.csv"):
        if r["grouped_mm_ran"] != "True":
            continue
        label = f"58 {r['batch']}x{r['length']} {r['implementation']}"
        quoted.append((f"{label} step", f"{float(r['step_ms']):.1f} ms"))
        quoted.append((f"{label} peak", f"{int(r['step_peak_bytes']) / 2**20:,.0f} MB"))
        quoted.append((f"{label} moe", f"{int(r['moe_retained_bytes']) / 2**20:,.0f} MB"))
        if r["implementation"] == "triton_train":
            quoted.append((f"{label} ratio", f"{float(r['ratio_to_grouped_mm']):.3f} ({float(r['grouped_q1']):.3f}–{float(r['grouped_q3']):.3f})"))
            quoted.append((f"{label} peak ratio", f"({float(r['peak_ratio_to_grouped_mm']):.3f})"))
    for name in ("triton-train-alone.csv", "triton-train-keep-alone.csv"):
        for r in rows(name):
            label = f"58/60 {name} {r['batch']}x{r['length']}"
            quoted.append((f"{label} step", f"{float(r['step_ms']):,.1f} ms"))
            quoted.append((f"{label} total", f"{(int(r['step_peak_bytes']) + int(r['model_and_gradient_bytes'])) / 2**30:.2f} GiB"))
    tuned = rows("triton-finetune.csv")
    for run in ("grouped_mm", "grouped_mm_again", "triton_train"):
        mine = [r for r in tuned if r["run"] == run]
        losses = [float(r["train_loss"]) for r in mine]
        quoted.append((f"59 {run} train", f"| {statistics.mean(losses[:50]):.3f} | {statistics.mean(losses[100:150]):.3f} | {statistics.mean(losses[250:]):.3f} |"))
        quoted.append((f"59 {run} held out", f"{float(mine[149]['held_out_loss']):.4f} / {float(mine[299]['held_out_loss']):.4f}"))
        quoted.append((f"59 {run} seconds", f"{float(mine[299]['seconds']):.1f} s"))
    for r in rows("triton-train-keep.csv") + rows("triton-train-checkpointed.csv") + rows("triton-train-split.csv") + rows("triton-train-fused-backward.csv") + rows("triton-train-padded.csv") + rows("triton-train-tiles128.csv") + rows("triton-train-frontier.csv"):
        label = f"60 {r['batch']}x{r['length']} {r['implementation']}"
        quoted.append((f"{label} step", f"{float(r['step_ms']):.1f} ms, {float(r['ratio_to_grouped_mm']):.3f} ({float(r['grouped_q1']):.3f}–{float(r['grouped_q3']):.3f})"))
        quoted.append((f"{label} peak", f"{int(r['step_peak_bytes']) / 2**20:,.0f} MB ({float(r['peak_ratio_to_grouped_mm']):.3f})"))
        quoted.append((f"{label} moe", f"{int(r['moe_retained_bytes']) / 2**20:,.0f} MB |"))
    for r in rows("grouped-mm-kernel.csv"):
        if r["method"] == "loop_mm" and r["kind"] != "forward":
            continue
        label = f"61 {r['tokens']} {r['method']} {r['kind']}"
        quoted.append((f"{label} time", f"{float(r['call_us']):,.0f} µs"))
        if r["method"] != "torch_grouped_mm":
            quoted.append((f"{label} ratio", f"{float(r['ratio_to_torch']):.3f} ({float(r['q1']):.3f}–{float(r['q3']):.3f})"))
    for r in rows("triton-model-padded.csv"):
        if r["implementation"] in ("padded_bmm", "triton_gemm_only", "triton_checkpoint"):
            quoted.append((f"62 {r['batch']}x{r['length']} {r['implementation']}",
                           f"{float(r['ratio_to_grouped_mm']):.3f} ({float(r['grouped_q1']):.3f}–{float(r['grouped_q3']):.3f})"))
    layer_rows = rows("triton-layer-train.csv") + rows("triton-layer-train-qwen.csv")
    for key in sorted({(r["model"], r["tokens"], r["method"]) for r in layer_rows}):
        mine = [r for r in layer_rows if (r["model"], r["tokens"], r["method"]) == key]
        quoted.append((f"63 {key} time", span([float(r["step_ms"]) for r in mine], 2) + " ms"))
        if key[2] != "grouped_mm":
            quoted.append((f"63 {key} ratio", span([float(r["step_ratio"]) for r in mine])))
            quoted.append((f"63 {key} peak ratio", "(" + span([float(r["peak_ratio"]) for r in mine]) + ")"))
    projected = rows("triton-layer-train-projected-granite.csv") + rows("triton-layer-train-projected-qwen36.csv")
    for key in sorted({(r["model"], r["tokens"], r["method"]) for r in projected if r["method"] != "grouped_mm"}):
        mine = [r for r in projected if (r["model"], r["tokens"], r["method"]) == key]
        quoted.append((f"63 projected {key} ratio", span([float(r["step_ratio"]) for r in mine])))
    for seed in (0, 1):
        long_rows = rows(f"triton-finetune-long-seed{seed}.csv")
        for run in ("grouped_mm", "grouped_mm_again", "triton_train_none"):
            mine = [r for r in long_rows if r["run"] == run]
            losses = [float(r["train_loss"]) for r in mine]
            held = [float(mine[i]["held_out_loss"]) for i in (249, 749, 1499)]
            quoted.append((f"59 long {seed} {run} train", f"| {statistics.mean(losses[:250]):.3f} | {statistics.mean(losses[500:750]):.3f} | {statistics.mean(losses[1250:]):.3f} |"))
            quoted.append((f"59 long {seed} {run} held out", f"{held[0]:.4f} / {held[1]:.4f} / {held[2]:.4f}"))
    for r in rows("segmented-checkpoints.csv"):
        if r["method"] == "segmented" and r["prepare_us"] and "seg8192" not in r["sample"]:
            quoted.append((f"44 {r['sample']} bytes", f"{int(r['resident_bytes']):,}"))
            quoted.append((f"44 {r['sample']} prepare ratio", f"({float(r['prepare_ratio']):.3f})"))
            quoted.append((f"44 {r['sample']} combine ratio", f"{float(r['combine_ratio']):.3f}"))
    for r in rows("segmented-backward.csv"):
        if r["method"] == "segmented":
            quoted.append((f"44 backward {r['sample']}",
                           f"{float(r['backward_ratio']):.3f} ({float(r['q1']):.3f}–{float(r['q3']):.3f})"))
    for r in rows("segmented-checkpoints-density.csv"):
        if r["method"] == "segmented" and r["prepare_us"] and r["model"] == "synthetic":
            for stage, digits in (("prepare", 3), ("select", 2), ("rank", 2), ("combine", 3)):
                quoted.append((f"44 density {r['sample']} {stage}", f"{float(r[stage + '_ratio']):.{digits}f}"))
    for top in (32, 8):
        for r in rows(f"segmented-window-sweep-top{top}.csv"):
            if r["tile_tokens"] == "8":
                quoted.append((f"44 sweep top-{top} w{r['window']}", f"{float(r['combine_ratio']):.3f}"))
    for r in rows("segmented-checkpoints-alternatives.csv"):
        if r["sample"] in ("layers_concat_98304", "layers_concat_131072", "layers_concat_262144") \
                and r["method"] in ("segmented", "checkpoint_int32", "packed_ids_int32"):
            quoted.append((f"44 alternatives {r['sample']} {r['method']} bytes", f"{int(r['resident_bytes']):,}"))
            quoted.append((f"44 alternatives {r['sample']} {r['method']} prepare", f"{float(r['prepare_ratio']):.3f}"))
            quoted.append((f"44 alternatives {r['sample']} {r['method']} maps",
                           f"{float(r['select_ratio']):.2f} / {float(r['rank_ratio']):.2f}"))
            quoted.append((f"44 alternatives {r['sample']} {r['method']} combine", f"{float(r['combine_ratio']):.3f}"))
    for r in rows("segmented-full-layer.csv"):
        if r["method"] == "segmented":
            quoted.append((f"45 {r['sample']} {r['tokens']} layer ratio", f"{float(r['layer_ratio']):.3f}"))
    missing = 0
    for label, value in quoted:
        found = value in readme
        missing += not found
        print("ok  " if found else "MISS", label, value)
    print(len(quoted), "figures;", missing, "not found in the README")
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
