#!/usr/bin/env python3
"""README 2·3·5절과 HANDOFF 0절(및 routing-storage/README.ko.md)에 적힌 4090 범위 수치를 원래 CSV / run1 / run2 에서 같은 식으로 다시 계산한다.
usage: python3 readme_numbers.py > ../readme-numbers.md
판정: 문서에 적힌 자릿수로 반올림했을 때 두 재측정이 모두 원래 값과 같으면 '유지', 끝자리 1 차이(반올림 경계)면 '유지(끝자리)', 그보다 크면 '수정 필요'.
"""
import csv, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]; C = R / "recheck"
SRC = {"원래": R, "run1": C / "run1", "run2": C / "run2"}
def L(d, f):
    p = d / f
    return list(csv.DictReader(p.open())) if p.exists() and p.stat().st_size else None
def F(rows, col, **eq):
    return [float(r[col]) for r in rows if all((r[k] in v if isinstance(v, (tuple, list, set)) else r[k] == v) for k, v in eq.items()) and r[col] not in ("", None)]

ITEMS = []   # (문서, 절, 항목, 문서의 값, 파일, fn(rows)->(lo, hi) or value, 형식)
def item(doc, sec, what, stated, fname, fn, fmt="{:.2f}", digits=2):
    ITEMS.append((doc, sec, what, stated, fname, fn, fmt, digits))
rng = lambda v: (min(v), max(v))
spd = lambda v: ((1 - max(v)) * 100, (1 - min(v)) * 100)   # "x% 빠름"

# README 2절
item("README 2", "54", "층 하나 순전파, aten_checkpoint 가 transformers grouped_mm 보다 빠른 정도(%)", "6~16%", "aten-layer-vs-transformers.csv", lambda r: spd(F(r, "layer_ratio", method="aten_checkpoint")), "{:.0f}", 0)
item("README 2", "53", "Granite 모델 순전파(프리필+디코드), moe_checkpoint 가 빠른 정도(%)", "3~14%", "aten-model.csv", lambda r: spd(F(r, "ratio_to_grouped_mm", implementation="moe_checkpoint")), "{:.0f}", 0)
item("README 2", "53", "Granite 학습 스텝, moe_checkpoint 가 빠른 정도(%)", "5~6%", "aten-model-train.csv", lambda r: spd(F(r, "ratio_to_grouped_mm", implementation="moe_checkpoint")), "{:.0f}", 0)
item("README 2", "53", "generate() 기본 경로(checkpoint_or_batched) 비율", "0.994~1.001", "aten-model-generate.csv", lambda r: rng(F(r, "ratio_to_grouped_mm", implementation="checkpoint_or_batched")), "{:.3f}", 3)
# README 3절
item("README 3", "56", "Granite 순전파 Triton(checkpoint) / grouped_mm", "0.54~0.75 (CSV 0.547~0.753)", "triton-model.csv", lambda r: rng(F(r, "ratio_to_grouped_mm", implementation="triton_checkpoint")), "{:.3f}", 2)
item("README 3", "56", "Granite 순전파 Triton(mixed) / grouped_mm", "(CSV 0.530~0.750)", "triton-model.csv", lambda r: rng(F(r, "ratio_to_grouped_mm", implementation="triton_mixed")), "{:.3f}", 2)
item("README 3", "58, 60", "Granite 학습 스텝, Triton 층 전 모드 / grouped_mm (1×128~1×1,024)", "0.62~0.72", "triton-train-frontier.csv", lambda r: rng(F(r, "ratio_to_grouped_mm", implementation=("triton_train_projected", "triton_train", "triton_train_output", "triton_train_none"))), "{:.3f}", 2)
item("README.ko", "58", "Granite 학습 스텝 triton_train / grouped_mm (1×128~6×512)", "(CSV 0.647~0.773)", "triton-train.csv", lambda r: rng(F(r, "ratio_to_grouped_mm", implementation="triton_train")), "{:.3f}", 2)
item("README 3 (4090 대응값)", "60", "GEMM만 교체한 학습 스텝 / grouped_mm", "(CSV 0.650~0.736)", "triton-train-frontier.csv", lambda r: rng(F(r, "ratio_to_grouped_mm", implementation="triton_gemm_only")), "{:.3f}", 2)
item("README 3 (4090 대응값)", "60", "체크포인팅한 grouped_mm 학습 스텝 / 기본", "(CSV 1.248~1.340)", "triton-train-checkpointed.csv", lambda r: rng(F(r, "ratio_to_grouped_mm", implementation="grouped_mm_checkpointed")), "{:.3f}", 2)
item("README 3", "63", "실제 Qwen 층 학습 스텝(사전 활성값 저장 모드, 하한)", "0.54 (하한)", "triton-layer-train-projected-qwen36.csv", lambda r: rng(F(r, "step_ratio", method="triton_fused_keep_projected")), "{:.3f}", 2)
item("README 3", "63", "실제 Qwen 층 학습 스텝(fused·keep_none·gemm_only, 상한 0.81)", "0.81 (상한; CSV 0.587~0.814)", "triton-layer-train-qwen.csv", lambda r: rng(F(r, "step_ratio", method=("triton_gemm_only", "triton_fused", "triton_fused_keep_none"))), "{:.3f}", 2)
item("README.ko", "63", "실제 Granite 층 학습 스텝 Triton(fused, keep_none)", "(CSV 0.389~0.668)", "triton-layer-train.csv", lambda r: rng(F(r, "step_ratio", method=("triton_fused", "triton_fused_keep_none"))), "{:.3f}", 2)
# README 5절
item("README 5 / HANDOFF 0", "61", "grouped_mm 폴백 순전파 호출 시간(ms), 128~4,096행", "0.19~0.27 ms", "grouped-mm-kernel.csv", lambda r: tuple(x / 1e3 for x in rng(F(r, "call_us", method="torch_grouped_mm", kind="forward", tokens=("16", "128", "512")))), "{:.3f}", 2)
item("README 5", "61", "Triton GEMM 배율(순전파), 128~4,096행", "2.8~3.5배", "grouped-mm-kernel.csv", lambda r: rng([1 / x for x in F(r, "ratio_to_torch", method="triton", kind="forward", tokens=("16", "128", "512"))]), "{:.2f}", 1)
item("README 5", "61", "Triton GEMM 배율(순전파), 16,384행", "1.45배", "grouped-mm-kernel.csv", lambda r: rng([1 / x for x in F(r, "ratio_to_torch", method="triton", kind="forward", tokens="2048")]), "{:.2f}", 2)
item("README 5", "62", "패딩 bmm 512토큰 순전파 / grouped_mm", "0.86", "triton-model-padded.csv", lambda r: rng(F(r, "ratio_to_grouped_mm", implementation="padded_bmm", batch="1", length="512")), "{:.3f}", 2)
item("README.ko", "62", "패딩 bmm 128토큰 순전파 / grouped_mm", "(CSV 0.587)", "triton-model-padded.csv", lambda r: rng(F(r, "ratio_to_grouped_mm", implementation="padded_bmm", batch="1", length="128")), "{:.3f}", 2)
item("README 5", "62", "패딩 bmm 2,048토큰 이상 순전파 / grouped_mm", "1.50~1.73", "triton-model-padded.csv", lambda r: rng([float(x["ratio_to_grouped_mm"]) for x in r if x["implementation"] == "padded_bmm" and int(x["tokens"]) >= 2048]), "{:.3f}", 2)
item("README 5 / HANDOFF 0", "62", "패딩 bmm 512토큰 학습 스텝 / grouped_mm", "1.05", "triton-train-padded.csv", lambda r: rng(F(r, "ratio_to_grouped_mm", implementation="padded_bmm", length="512")), "{:.3f}", 2)
item("README.ko", "62", "패딩 bmm 128토큰 학습 스텝 / grouped_mm", "0.90", "triton-train-padded.csv", lambda r: rng(F(r, "ratio_to_grouped_mm", implementation="padded_bmm", length="128")), "{:.3f}", 2)
item("README 5 / HANDOFF 0", "53", "디코드에도 네이티브 연산을 강제한 generate(), 배치 8 (빠른 정도 %)", "3.7%", "aten-model-generate.csv", lambda r: spd(F(r, "ratio_to_grouped_mm", implementation="moe_checkpoint", batch="8")), "{:.1f}", 1)
item("README 5 (참고)", "53", "같은 구성, 배치 1 비율", "(CSV 1.416)", "aten-model-generate.csv", lambda r: rng(F(r, "ratio_to_grouped_mm", implementation="moe_checkpoint", batch="1")), "{:.3f}", 2)
item("README 5 / HANDOFF 0", "53", "batched_mm 16시퀀스 디코드 / grouped_mm", "1.50", "aten-model-batched.csv", lambda r: rng(F(r, "ratio_to_grouped_mm", implementation="batched_mm", kind="decode", batch="16")), "{:.3f}", 2)
item("README 5 / HANDOFF 0", "40", "Granite 2,048토큰 병합 단독, 형식 / 혼합 폭 배열 (전 형식)", "1.26~2.62", "prob-order-timing.csv", lambda r: rng([float(x["combine_ratio"]) for x in r if x["model"] == "granite" and x["tokens"] == "2048" and not x["method"].startswith("mixed_arrays") and x["combine_ratio"]]), "{:.3f}", 2)
item("README 5", "40", "같은 항목의 절대 차이(µs)", "2~14 µs", "prob-order-timing.csv", lambda r: (lambda d: rng(d))([float(x["combine_us"]) - b for x in r if x["model"] == "granite" and x["tokens"] == "2048" and not x["method"].startswith("mixed_arrays") and x["combine_us"] for b in [min(float(y["combine_us"]) for y in r if y["model"] == "granite" and y["tokens"] == "2048" and y["sample"] == x["sample"] and y["method"] == "mixed_arrays")]]), "{:.1f}", 0)
item("README.ko", "40", "Granite 2,048토큰 체크포인트(checkpoint_512) 병합 비율", "1.26~1.29", "prob-order-timing.csv", lambda r: rng(F(r, "combine_ratio", model="granite", tokens="2048", method="checkpoint_512")), "{:.3f}", 2)
item("README.ko", "40", "JetMoE 체크포인트 형식 병합 비율(2,048·4,096토큰)", "0.74~0.87", "prob-order-timing.csv", lambda r: rng(F(r, "combine_ratio", model="jetmoe", method=("checkpoint_512", "checkpoint_packed_direct", "checkpoint_packed_ids"))), "{:.3f}", 2)
item("HANDOFF 0", "40", "Qwen 2,048토큰 같은 코드 대조군(mixed_arrays#control) 병합 비율", "0.96~1.41", "prob-order-timing.csv", lambda r: rng(F(r, "combine_ratio", model="qwen36", tokens="2048", method="mixed_arrays#control")), "{:.3f}", 2)
item("README 5", "44", "JetMoE 체크포인트 형식 병합 / 혼합 폭 배열", "0.77~0.94", "segmented-jetmoe-windows.csv", lambda r: rng([float(x["combine_ratio"]) for x in r if x["method"].startswith("checkpoint") and x["combine_ratio"]]), "{:.3f}", 2)
item("HANDOFF 0 / README.ko", "44", "top-32 밀도 입력(256×32, 131,072토큰) 분할 체크포인트 병합 비율", "1.008~1.009", "segmented-checkpoints.csv", lambda r: rng([float(x["combine_ratio"]) for x in r if x["method"] == "segmented" and "256x32" in x["sample"] and x["combine_ratio"]]), "{:.3f}", 3)
item("README.ko", "44", "분할 체크포인트 병합 비율(실제 라우트 전부)", "(CSV 1.001~1.007)", "segmented-checkpoints.csv", lambda r: rng([float(x["combine_ratio"]) for x in r if x["method"] == "segmented" and x["model"] != "synthetic" and x["combine_ratio"]]), "{:.3f}", 3)

def show(v, fmt):
    if v is None: return "없음"
    lo, hi = v
    return fmt.format(lo) if fmt.format(lo) == fmt.format(hi) else f"{fmt.format(lo)}~{fmt.format(hi)}"
def verdict(vals, digits):
    o = vals["원래"]; worst = 0
    for k in ("run1", "run2"):
        v = vals[k]
        if v is None or o is None: return "재측정 없음"
        for a, b in zip(o, v):
            d = abs(round(a, digits) - round(b, digits)) * 10 ** digits
            worst = max(worst, round(d))
    return "유지" if worst == 0 else ("유지(끝자리 1 차이)" if worst == 1 else f"수정 필요(끝자리 {worst} 차이)")
print("| 문서 | 절 | 항목 | 문서의 값 | 원래 CSV | run1 | run2 | 판정 |"); print("|---|---|---|---|---|---|---|---|")
for doc, sec, what, stated, fname, fn, fmt, digits in ITEMS:
    vals = {}
    for k, d in SRC.items():
        rows = L(d, fname)
        try: vals[k] = fn(rows) if rows else None
        except ValueError: vals[k] = None
    print(f"| {doc} | {sec} | {what} | {stated} | {show(vals['원래'], fmt)} | {show(vals['run1'], fmt)} | {show(vals['run2'], fmt)} | {verdict(vals, digits)} |")
