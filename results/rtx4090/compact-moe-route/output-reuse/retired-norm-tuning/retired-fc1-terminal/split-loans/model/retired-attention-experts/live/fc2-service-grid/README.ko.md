# OLMoE 동시 실행에서 FC2 그리드 분할과 디코드 선행

RTX 4090에서 이미 768토큰 KV가 있는 요청의 디코드 네 스텝과 OLMoE FP16 4,096토큰 프리필을 두 CUDA 스트림으로 실행했다. 두 WikiText 구간에서 각각 12개 블록을 실행했다. 블록마다 기준을 재캡처한 대조를 포함하고 각 Graph를 두 번 재생했다. 504개 기록 모두 프리필과 기존 디코드의 로짓·토큰·KV가 프로젝트 대조와 일치했다. [상태](status.csv) · [원본](raw.csv)

그리드 분할은 FC2의 타일 ID를 1,024 CTA 이하의 연속 구간으로 나눈다. 원래의 전체 그리드에서 구간 오프셋을 더한 뒤 타일 순서를 적용한다. FC1, 병합, 메모리 배치, FP16 누적 순서와 디코드 Graph는 같다. 두 묶음의 FC2 호출이 레이어당 12개에서 44개가 된다. 선행 방식은 디코드 이벤트 하나를 프리필 스트림이 기다리도록 한다. 첫 스텝 선행은 나머지 세 스텝과 프리필을 겹쳐 실행하며, 네 스텝 선행은 기존 디코드를 마친 뒤 프리필을 시작한다.

| 기준 → 후보 | 디코드 스트림 우선순위 | 새 프리필 완료 변화 | 기존 첫 디코드 변화 | 기존 네 디코드 완료 변화 | 둘 다 개선한 쌍 |
|---|---:|---:|---:|---:|---:|
| 두 묶음 → FC2 분할 | 0 | +2.84 ms | −11.88 ms | −51.64 ms | 4/24 |
| 두 묶음 → FC2 분할 | −1 | +4.12 ms | +0.97 ms | −4.61 ms | 3/24 |
| 두 묶음 → 한 스텝 선행 | 0 | +2.90 ms | −28.57 ms | −30.59 ms | 2/24 |
| 두 묶음 → 네 스텝 선행 | 0 | +10.32 ms | −27.74 ms | −119.65 ms | 0/24 |
| 기존 다섯 묶음 → 두 묶음 | −1 | −43.26 ms | −1.59 ms | −2.36 ms | 16/24 |
| 기존 다섯 묶음 → 두 묶음·한 스텝 선행 | −1 | −39.98 ms | −7.21 ms | −8.66 ms | 24/24 |
| 기존 다섯 묶음 → 두 묶음·네 스텝 선행 | 0 | −32.56 ms | −19.32 ms | −82.25 ms | 24/24 |

차이는 후보에서 기준을 뺀 쌍별 중앙값이며, 음수는 빨라진 시간이다. 시간은 두 스트림의 공통 시작 이벤트부터 잰다. 프리필 완료 시간에는 선행 스텝을 기다린 시간도 포함한다. 우선순위 0의 FC2 분할에서 디코드 4스텝 완료는 24쌍 모두 빨라졌고, 기준 재실행 사이 절대 차이의 중앙값은 3.89 ms였다. 우선순위 −1에서 FC2 분할의 디코드 개선은 23/24쌍이었으며 절대 재실행 차이 중앙값은 3.29 ms였다. [쌍별 요약](summary.csv)

두 묶음 방식끼리는 eager, Graph 생성, Graph 재생의 할당량과 예약량 피크가 모두 같다. 기존 다섯 묶음도 Graph 생성·재생의 할당·예약 피크와 eager 예약 피크가 같았다. 두 묶음 방식의 eager 할당 피크는 라우팅 맵 때문에 32 KiB 더 컸다. 위 일곱 대조의 기존 다섯 묶음 기준은 기본 FC2 그리드를 사용했고 선행 스텝 수는 0이었다.

## 두 일정에 같은 디코드 선행 적용

OLMoE FP16 4,096토큰에서 기존 다섯 묶음과 어텐션 버퍼를 재사용하는 두 묶음 모두에 같은 선행 스텝 수와 같은 디코드 스트림 우선순위를 적용했다. 두 일정 모두 기본 FC2 그리드를 사용했다. 조건마다 두 입력에서 각각 12블록을 측정했다. 아래 값은 두 묶음에서 다섯 묶음을 뺀 쌍별 중앙값이며, 괄호는 빨라진 쌍의 수다. 프리필 완료 시간에는 선행 디코드를 기다린 시간도 포함한다. [요약 CSV](matched-decode-lead/summary.csv) · [실행 상태](matched-decode-lead/status.csv)

| 양쪽 선행 스텝 | 디코드 스트림 우선순위 | 프리필 완료 변화 | 기존 첫 디코드 변화 | 기존 네 디코드 완료 변화 | 둘 다 개선한 쌍 |
|---|---:|---:|---:|---:|---:|
| 1 | −1 | −43.60 ms (24/24) | −0.24 ms | +0.15 ms (12/24) | 12/24 |
| 1 | 0 | −42.75 ms (24/24) | −0.08 ms | +27.22 ms (0/24) | 0/24 |
| 4 | 0 | −39.18 ms (24/24) | +0.08 ms | +0.09 ms (12/24) | 12/24 |

프리필은 72쌍 모두 빨라졌다. 양쪽이 1스텝을 선행한 우선순위 −1 조건과 양쪽이 4스텝을 선행한 우선순위 0 조건에서, 기존 디코드 완료 시간 차이(+0.15 ms, +0.09 ms)는 각각 기준 재실행 간 절대 차이의 중앙값(1.64 ms, 1.27 ms)보다 작았다. 우선순위 0에서 1스텝을 선행하자 남은 세 스텝과 프리필이 겹쳤고, 기존 디코드 완료는 24쌍 모두 늦어졌다. 두 완료 시간이 모두 줄었던 앞선 24/24 결과는 같은 선행 규칙에서 재현되지 않았다.

기준 재실행을 포함한 216개 기록에서 프리필과 기존 디코드의 정확성 검증을 모두 통과했다. Graph 생성과 재생의 할당·예약 피크는 두 일정에서 같았고, 두 묶음의 eager 할당 피크는 32 KiB 높았다. 측정 중 같은 GPU에 별도 프로세스가 상주했다. [원본 CSV · 우선순위 −1, 1스텝](matched-decode-lead/priority-1-lead1.csv) · [우선순위 0, 1스텝](matched-decode-lead/priority0-lead1.csv) · [우선순위 0, 4스텝](matched-decode-lead/priority0-lead4.csv)

## src/ 구조에서 다시 측정

RTX 4090에서 소스 재배치 커밋 `f35e73b`에 [재현 패치](matched-decode-lead/src-layout/experiment-src.patch)를 적용하고, 같은 OLMoE 체크포인트와 WikiText 입력으로 세 조건을 다시 실행했다. 비교당 24쌍이며, 아래 값은 두 묶음에서 다섯 묶음을 뺀 쌍별 중앙값이다. [요약 CSV](matched-decode-lead/src-layout/summary.csv) · [실행 상태](matched-decode-lead/src-layout/status.csv)

| 양쪽 선행 스텝 | 디코드 스트림 우선순위 | 프리필 완료 변화 | 기존 네 디코드 완료 변화 | 둘 다 개선한 쌍 |
|---|---:|---:|---:|---:|
| 1 | −1 | −43.98 ms (24/24) | +0.09 ms (12/24) | 12/24 |
| 1 | 0 | −39.70 ms (24/24) | +27.95 ms (0/24) | 0/24 |
| 4 | 0 | −39.74 ms (24/24) | −0.40 ms (14/24) | 14/24 |

프리필은 72쌍 모두 빨라졌다. 우선순위 0에서 양쪽이 1스텝을 선행한 경우, 기존 디코드 완료가 24쌍 모두 늦어졌다. 다른 두 조건의 디코드 완료 시간 차이는 기준 재실행 변동보다 작았다. 216개 기록 모두 프리필과 기존 디코드의 정확성 검증을 통과했고, 두 일정의 CUDA Graph 생성·재생 할당 및 예약 피크는 같았다. 측정 중 같은 GPU에 별도 프로세스가 상주했다. [원본 · 우선순위 −1, 1스텝](matched-decode-lead/src-layout/priority-1-lead1.csv) · [우선순위 0, 1스텝](matched-decode-lead/src-layout/priority0-lead1.csv) · [우선순위 0, 4스텝](matched-decode-lead/src-layout/priority0-lead4.csv)

### src/ 구조에서 재현

저장소 루트에서 GPU용 PyTorch·Triton·Transformers·PyArrow 환경을 활성화한다. `results/local/olmoe-input`의 고정 OLMoE 체크포인트와 `results/local/granite-input`의 WikiText 테스트 파일을 사용한다. [입력 준비](../../../../../../../../README.ko.md#재현)

```bash
repo=$PWD
patch=$(git ls-files '*/matched-decode-lead/src-layout/experiment-src.patch')
data="$repo/results/local"
out=$(mktemp -d "$data/matched-decode-lead-src.XXXXXX")
git worktree add --detach "$out/worktree" f35e73bdb1fac60385cb2c3ef07921c2bf6ec3f1
cd "$out/worktree"
git apply "$repo/$patch"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_ALLOC_CONF=backend:native

for spec in '-1:1' '0:1' '0:4'; do
    IFS=: read -r priority lead <<< "$spec"
    python -m experiments.compact_moe_route.bench_retired_norm_model \
        "$data/olmoe-input" "$data/granite-input/wikitext-2-raw-v1/test-00000-of-00001.parquet" \
        "$out/priority${priority}-lead${lead}.csv" \
        --tokens 4096 --budget 8.5 --terminal-fc1 --tiled-route --layer-scratch \
        --retired-attention-window 2048 --sweep-chunks 512 --no-spill-three-budget 13.25 \
        --spill-windows 536 672 840 1024 1024 --offsets 204800 271360 \
        --live-prefix 768 --live-offsets 102400 151552 --live-decode-steps 4 \
        --decode-lead-base spill5_joint --decode-lead-base hidden2_attention_reuse \
        --decode-priority "$priority" --decode-lead-steps "$lead" --verify-expert-tiles \
        --pair spill5_joint_decode_lead hidden2_attention_reuse_decode_lead \
        --paired-blocks 12 --paired-burst 2
done
```

### 초기 일곱 대조 재현

[상위 실험의 공통 옵션과 패치](../../README.ko.md)를 적용하고 [추가 패치](experiment.patch)를 적용한다. OLMoE 4,096토큰 경로에서 `--live-prefix 768 --live-decode-steps 4 --verify-expert-tiles --paired-blocks 12 --paired-burst 2`를 사용한다.

- 기본 모드는 `hidden2_attention_reuse`, 다섯 묶음 대조는 `spill5_joint`다.
- 그리드 분할 대조에는 `--fc2-grid-base hidden2_attention_reuse --fc2-cta-limit 1024`를 넣고 `--pair hidden2_attention_reuse hidden2_attention_reuse_fc2_grid`를 쓴다.
- 디코드 선행 대조에는 `--decode-lead-base hidden2_attention_reuse --decode-lead-steps 1` 또는 `4`를 넣고 후보를 `hidden2_attention_reuse_decode_lead`로 고른다. [실행 상태](status.csv)에 각 대조의 `--decode-priority`를 기록했다.
