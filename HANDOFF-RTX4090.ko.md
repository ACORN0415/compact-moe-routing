# RTX 4090에서 이어가기

2026-12-08에 RTX 3080 머신에서 작업을 멈춘 시점의 상태와, RTX 4090 머신에서 이어가는 방법입니다.
연구 결과 전체는 [results/rtx3080/routing-storage/README.md](results/rtx3080/routing-storage/README.md)에 있고, 그 문서의 Summary가 결론입니다.

**2026-12-09 갱신: 4090 재측정을 마쳤습니다.** 결과와 실제로 쓴 환경은 바로 아래 0절에 있습니다. 1절부터는 3080에서 멈춘 시점에 쓴 원래 내용이고, 2절의 할 일은 모두 끝났습니다.

## 0. RTX 4090 재측정 결과 (2026-12-08~09)

머신은 `khlee-Precision-3660`(RTX 4090, SM89, 24 GB, i9-13900K, RAM 62 GB)입니다. GPU를 쓰는 명령은 모두 `flock -x /tmp/rtx4090-research.lock` 아래에서 하나씩 돌렸고, 시간 측정은 컴파일이 돌지 않을 때만 했습니다.

### 끝낸 것

| 2절의 할 일 | 결과 |
|---|---|
| 포크 빌드와 테스트 | `moe-map-combine-experiment`(8406130)를 CUDA 12.6, `TORCH_CUDA_ARCH_LIST=8.9`로 빌드(22분, `MAX_JOBS=12`). `test/nn/test_moe_routing.py` 44개 통과, 1개 건너뜀으로 3080과 같음 |
| 43·46절 재측정 | 43~57절 전부 재측정. 262,144토큰과 실제 Qwen 크기(hidden 2,048)의 큰 배치를 새로 측정 |
| 주요 표 재현 | 40, 44, 45, 56~63절과 초기 혼합 폭 실험 재측정. 정확성 검사는 3080과 같은 행 수(924, 612, 11,400, 450)가 실패 없이 통과 |

결과 위치:

- `results/rtx4090/routing-storage/`: 3080과 같은 파일명의 CSV. 3080에 없던 측정은 이름 끝이 `-4090`입니다.
- [results/rtx4090/routing-storage/README.ko.md](results/rtx4090/routing-storage/README.ko.md): Triton 환경(40, 44, 45, 56~63절) 요약. 행 단위 비교는 `logs/compare_a.md`, `logs/compare_b.md`.
- `results/rtx4090/routing-storage/logs-aten/summary-3080-vs-4090.txt`: 네이티브 연산(43~57절) 비교표.
- `results/rtx4090/compact-moe-route/`: 초기 혼합 폭 실험.
- 최상위 [README.md](README.md)의 2·3절 표와 5절에 3080과 4090 수치를 나란히 적었습니다.

### 3080과 달라진 결론

- Triton 층의 `grouped_mm` 대비 이득이 줄었습니다. 순전파 0.54~0.75배(3080 0.49~0.82), 학습 스텝 0.62~0.72배(3080 0.49~0.62), 실제 Qwen 층 0.54~0.81배(3080 0.27~0.54)입니다. 폴백의 호출당 고정 비용이 0.19~0.27 ms로 줄었기 때문입니다(3080 0.75~0.82 ms).
- 패딩 `bmm`은 512토큰 학습 스텝에서 `grouped_mm`보다 느립니다(1.05배, 3080 0.75배).
- 네이티브 연산을 디코드에도 강제한 `generate()`가 배치 8에서 기본값보다 약 4% 빠릅니다(3.7~4.3%, 3080은 75% 느림). `batched_mm` 16시퀀스 디코드는 `grouped_mm`의 1.47~1.50배입니다(3080 0.67배).
- 2,048토큰 병합 단독 시간의 형식 간 차이가 커졌습니다(Granite 1.26~2.62배). 층 전체로는 0.93~1.02배로 3080과 같습니다.
- 6절에서 예상한 대로 SM 수(128개) 때문에 타일이 달라졌습니다. 창 크기 규칙("창 토큰 × top-k ≤ 4,096")은 4090에서도 안전하고, 3080에서 약 11%였던 top-32 밀도 입력의 병합 비용은 타일 8에서 1.008~1.009입니다.

메모리 비율(층 피크, 스텝 피크)과 기각된 가설(55, 57절)은 3080과 같습니다.

### 실제로 쓴 환경 (3절과 다른 점)

| | 3080 | 4090 |
|---|---|---|
| 드라이버 | 610.88 | 560.28.03 (CUDA 12.6까지 지원) |
| 연구 저장소 환경 | PyTorch 2.14.0+cu132 | PyTorch 2.14.0+cu126. Python 3.12.16, Triton 3.8.0, Transformers 5.22.2는 같음 |
| 포크 빌드 | CUDA 13.3 | CUDA 12.6 (`CUDA_HOME=/usr/local/cuda-12.6`). 나머지 플래그는 같음 |

- 시스템 Python은 3.10이라, 두 환경 모두 uv로 받은 Python 3.12로 venv를 만들었습니다. 포크는 Python 3.11 이상을 요구합니다.
- 위치: 연구 환경 `/home/devel/Projects/cmr-venv`, 포크 `/home/devel/Projects/pytorch-aten`(venv는 그 안의 `.venv`), 입력 데이터 `results/local/`(git 무시 대상, 약 42 GB). 각 입력 파일의 경로와 만든 명령은 `results/local/DATA_READY.md`에 있습니다.
- 포크의 서브모듈은 전체 이력 클론이 느려 일부를 `--depth 1`로 받았습니다.

### 재현할 때 알아둘 것

- **토큰 스트림.** 3080에서 WikiText를 토크나이즈한 절차가 기록에 없었습니다. 4090에서는 3080 CSV의 손실과 맞는 방식(빈 줄을 뺀 행을 `"\n"`으로 이어 토크나이즈, 354,564개, `wikitext-tokens-3080like.pt`)을 골랐고, 학습 손실이 소수 둘째~셋째 자리까지 맞습니다(1×1,024에서 1.7716 대 1.7719). 같은 폴더의 `wikitext-tokens.pt`(`"\n\n"` 연결)는 3080 스트림과 다르므로 쓰지 않습니다.
- **47절.** `--split`은 `_moe_map_combine`이 없는 빌드에서만 그 구성이 나옵니다. 4090에서는 그 속성만 지우고 실행하는 래퍼로 쟀습니다(`logs-aten/`의 실행 스크립트).
- **정정 전 기준선.** 현재 스크립트로는 `bincount` 기준선을 재현할 수 없어, `aten-layer.csv`, `-large`, `-real`, `-partition`, `-decode`는 만들지 않고 같은 구성을 `*-nosync.csv`로 쟀습니다. 3080의 `aten-layer-split.csv`와 `aten-layer-map-combine.csv`는 정정 전 기준선이라 47·48절의 3080 수치와는 기준선이 다릅니다.
- **`bench_aten_layer.py`.** 큰 배치의 전문가 크기를 고르는 `--large-shape HIDDEN INNER`(기본 256 128)와 `--only-large`를 추가했습니다. 인자를 주지 않으면 구성은 전과 같습니다.
- **과거 코드 상태의 CSV.** `triton-train-keep`, `-split`, `-tiles128`, `-fused-backward`는 다시 재지 않았습니다. 현재 코드로는 `triton-train-frontier.csv`와 `triton-finetune.csv`가 같은 구성입니다.

### 못 한 것과 남은 것

- **vLLM 0.34.0 비교.** 휠의 네이티브 확장이 `libcudart.so.13`을 요구해 이 드라이버에서 임포트되지 않습니다. 드라이버를 올리면 가능합니다.
- **OOM으로 못 잰 크기.** 스톡 기준선이 24 GB에 들어가지 않는 큰 배치(hidden 1,024의 196,608토큰 이상, hidden 2,048의 81,920토큰 이상), `batched_mm` 1×2,048과 8×512 프리필, `grouped_mm` 학습 12×512.
- **조사해서 버그가 아님을 확인한 것.** 16시퀀스 디코드에서 체크포인트 경로의 다음 토큰이 `eager`와 한 시퀀스에서 달랐습니다. `eager`의 상위 두 로짓이 bfloat16에서 정확히 동률인 자리의 반올림 뒤집힘이고, 체크포인트 연산은 참조와 비트 단위로 같았습니다. 재현 스크립트와 기록은 `results/rtx4090/routing-storage/logs-aten/decode-mismatch/`에 있습니다. 포크의 `_reference_combine`은 곱과 합을 따로 계산해서, FP32 입력에서는 커널의 `fmaf`와 1ulp 다를 수 있습니다(테스트 참조의 한계).
- **확인하지 않은 것.** Qwen 2,048토큰의 병합 단독 비율은 같은 코드 대조군이 실행마다 0.80~1.41로 흔들려 판정하지 못했습니다. 교란 감시를 붙여 두 번 다시 재도 같았으므로 외부 부하가 아니라 측정 자체가 불안정한 것입니다. 나머지 주요 표는 두 번의 재측정에서 원래 값과 일치했습니다(`results/rtx4090/routing-storage/recheck/compare.md`).
- **flash 어텐션을 켠 빌드.** 3080과 비교하려고 끈 채로 빌드했습니다. 켜면 MoE 비중이 달라지므로 따로 재야 합니다.
- 1절의 "남은 일"(긴 학습의 수렴, SM90 이상에서 SonicMoE·DeepGEMM과의 비교, 모드 자동 선택 규칙, 디코드)은 그대로입니다.

## 1. 지금 상태

### 이 저장소 (ACORN0415/compact-moe-routing)

| 브랜치 | 내용 |
|---|---|
| `main` | 라우팅 저장 형식 연구. `research/routing-storage`와 같은 내용입니다. |
| `research/routing-storage` | 위와 같음. 지금까지 연구 커밋을 쌓은 브랜치입니다. |
| `main-legacy` | 이전 main(29d8e64). src 구조, OLMoE·작업공간 실험. 새 main에는 들어 있지 않습니다. |

멈춘 뒤 4090 서버가 없어 같은 날 3080에서 작업을 다시 이어갔습니다. 그 뒤에 추가된 것은 45절(큰 배치의 층 전체 비교), 분할 체크포인트 반복 검사, 결과 README의 절 목차(`readme_contents.py`로 재생성)입니다. 포크도 3080에서 빌드·테스트를 마쳤고(82dff93), 실제 가중치와 65,536토큰 초과 측정이 46절로 들어갔습니다.

완료되어 커밋된 것(README 절 번호):

- 42절: 마스크·순위화 경로 준비 launch 4 → 3.
- 43절: 포크의 ATen 연산과 기본 PyTorch 연산(정렬·맵 저장)의 층 전체 비교. **난수 가중치**로 잰 결과입니다.
- 44절: 65,536토큰 초과 배치용 분할 체크포인트(`segmented_checkpoint_route.py`), 밀도 입력, 창 크기 규칙, 역전파.
- `check_readme_tables.py`: 43·44절에 인용한 수치 79개를 CSV에서 다시 계산해 README와 대조합니다.

커밋은 됐지만 **한 번도 실행하지 않은 것**:

- `bench_aten_layer.py`의 `--real-granite`, `--real-qwen`, `--large-tokens` 옵션.
- `dump_real_layers.py` (스크래치에서 돌린 스크립트를 인자만 붙여 옮긴 것. 옮긴 뒤에는 실행하지 않았습니다).

### PyTorch 포크 (ACORN0415/pytorch)

| 브랜치 | 상태 |
|---|---|
| `moe-checkpoint-routing-aten` (d530306) | 기존 ATen 구현 + 역전파. 3080에서 빌드·테스트된 마지막 상태는 5038af1(역전파 커밋 이전)입니다. |
| `moe-checkpoint-routing-aten-rebased` (3e36fcd) | 위 4개 커밋을 upstream main(3dd360b)에 충돌 없이 리베이스한 것. **빌드·테스트 안 됨.** |
| `moe-map-combine-experiment` (8406130) | 82dff93 위에 실험용 `_moe_map_combine`(CUDA 전용, autograd 없음)을 얹은 것. 48절 측정용이며 PR 대상이 아닙니다. |
| `moe-checkpoint-routing-aten-segments-wip` (82dff93) | 리베이스 위에 65,536토큰 상한 해제를 얹은 것. 3080에서 빌드했고 `test/nn/test_moe_routing.py` 44개 통과(1개 건너뜀). 브랜치 이름에만 wip가 남아 있습니다. |

리베이스 브랜치(3e36fcd) 자체는 따로 빌드하지 않았지만, 그 위의 82dff93이 빌드·테스트됐으므로 리베이스된 4개 커밋도 함께 검증된 셈입니다. `lintrunner -a`는 이 변경과 무관한 `torch/fx/graph.py` 구문 분석 오류 하나만 보고합니다.

## 2. 4090에서 먼저 할 일 (순서대로)

1. **포크 빌드.** 4090에서는 `moe-checkpoint-routing-aten-segments-wip`(82dff93)를 `TORCH_CUDA_ARCH_LIST=8.9`로 다시 빌드하고 `python test/nn/test_moe_routing.py`를 돌립니다. 3080에서는 이미 통과했습니다.
2. **43·46절 재측정(선택).** 실제 가중치 측정과 65,536토큰 초과 측정은 3080에서 끝나 46절에 있습니다. 큰 배치 쪽은 10 GB 한계 때문에 hidden 256의 난수 가중치로 쟀으므로, 4090에서는 실제 크기로 다시 잴 수 있습니다.
3. **4090에서 주요 표 재현.** 지금까지의 수치는 전부 RTX 3080(SM86) 한 대, 그것도 외부 GPU 부하(사용률 8~98%)가 걸린 상태에서 잰 것입니다. 4090에서 44절과 요약 표(40절)를 다시 재면 "한 기종에서만 검증"이라는 한계가 줄어듭니다. 결과는 `results/rtx4090/routing-storage/`에 따로 두는 것을 권합니다.

**기준선 정정(51절).** 43·46~50절의 기본 연산 기준선은 `torch.bincount`(호출당 약 170 µs 호스트 동기화)를 써서 네이티브 연산에 유리했습니다. `bench_aten_layer.py`는 이제 `searchsorted`를 쓰고, 46·49·50절 구성을 다시 잰 결과가 51절과 `*-nosync.csv`에 있습니다. 43절(난수 가중치)과 46절의 큰 배치도 다시 쟀습니다(`aten-layer-nosync.csv`). 262,144토큰은 3080에서 메모리가 꽉 차 기준선이 485 ms로 튀어 표에서 뺐으니, 4090에서 다시 재 볼 만합니다. 4090에서 재현할 때는 51절 수치를 기준으로 삼으면 됩니다.

**모델 전체 측정(53절).** `bench_aten_model.py`는 포크 가상환경에 `transformers==5.22.2`가 필요합니다(3080의 `/home/pytorch-aten/.venv`에는 설치함). 토큰 ID는 다른 환경에서 WikiText를 토크나이즈해 1차원 텐서로 저장한 파일을 `--tokens`로 넘깁니다. 4090에서는 flash 어텐션을 켠 빌드로 다시 재면 MoE 비중이 달라질 수 있습니다. 52절(순전파+역전파)은 `bench_aten_backward.py`, 세그먼트 검증은 `check_aten_segments.py`입니다.

**54~56절.** 54절은 `bench_aten_layer.py --split transformers`(transformers 경로 복제본이 비율 기준), 55절은 `bench_aten_train_capacity.py`(학습 용량, 부정 결과), 56절은 `bench_triton_model.py`와 `--split`입니다. 56절은 포크가 아니라 릴리스 PyTorch + Triton + transformers 환경(3080의 `/home/python-gpu-audit-vllm/.venv`)에서 돌립니다. 4090(SM89)도 SonicMoE·DeepGEMM이 안 되므로 같은 비교가 그대로 성립하고, 24 GB에서는 더 큰 형태를 잴 수 있습니다. `bench_aten_fp32_reference.py`는 FP32 모델을 기준으로 bfloat16 구현들의 로짓·그래디언트 거리를 잽니다.

**57~63절(Triton 층, 릴리스 PyTorch 환경).** 포크가 아니라 릴리스 PyTorch + Triton + transformers 환경에서 돌립니다(3080은 `/home/python-gpu-audit-vllm/.venv`).

- 학습 가능한 층: `triton_train_layer.py`. `FusedExperts`(저장 모드 `keep` = `projected`/`both`/`output`/`none`), 커널 `grouped_weight_grad`(출력 타일 128×128), `combine_backward`, `swiglu_backward`, 대조군 `TritonGroupedLinear`(GEMM만 교체)와 `padded_bmm_experts_forward`(스톡 패딩 bmm).
- 벤치: `bench_triton_model.py`(forward, `--split`, `--names`), `bench_triton_train.py`(모델 전체 학습 스텝, `--names`로 구현 선택, `grouped_mm_checkpointed` 대조군 포함), `bench_triton_finetune.py`(AdamW 300스텝 손실 곡선), `bench_triton_layer_train.py`(실제 Granite·Qwen 층 한 개, `--models`, `--methods`), `bench_grouped_mm_kernel.py`(GEMM 한 번), `bench_aten_fp32_reference.py`(FP32 기준 정확도, 포크 환경).
- 주의: CUDA OOM이 한 번 나면 그 프로세스의 컨텍스트를 못 씁니다. 스크립트는 그 형태에서 멈추고 CSV를 남기도록 돼 있습니다. 구현별 그래디언트 사본을 GPU에 쌓으면 페이징으로 시간이 망가집니다(63절에서 한 번 폐기).
- 4090에서 다시 잴 가치가 있는 것: SM89도 `grouped_mm`이 폴백이므로(61절) 같은 비교가 성립합니다. 24 GB라 `grouped_mm`이 512×N 축에서 더 멀리 가고, Qwen 층의 패딩 bmm과 모델 전체 Qwen 측정도 가능할 수 있습니다.
- 남은 일: 긴 학습의 수렴 확인(59절은 300스텝), SM90 이상에서 SonicMoE·DeepGEMM과의 비교(여기서는 불가), 모드 자동 선택 규칙, 디코드(transformers는 `batched_mm` 사용).

PR 구성에 대한 질문(체크포인트 형식이 꼭 필요한가)은 48절에서 답했습니다. 포크 실험 브랜치 `moe-map-combine-experiment`(8406130)에 저장된 맵을 읽는 융합 병합 연산을 넣어 재 보니, 정렬 없이 만든 맵을 보관하는 구성이 체크포인트 연산과 층 시간이 같습니다(51절 정정 기준 0.988~1.001). 지연과 피크에 필요한 것은 융합 병합과 정렬 없는 안정 분할 두 가지이고, 형식 자체가 더 주는 것은 보관 바이트뿐입니다. 3080의 /home/pytorch-aten에는 지금 이 실험 브랜치가 설치돼 있습니다.

## 3. 환경

3080에서 쓴 버전입니다. 4090에서 다르면 결과 문서에 적어 두세요.

- 연구 저장소: Python 3.12, PyTorch 2.14.0+cu132, Triton 3.8.0, Transformers 5.22.2, `pyarrow`, `huggingface_hub`.
- 포크: 소스 빌드. 3080에서는 CUDA 툴킷 13.3, `TORCH_CUDA_ARCH_LIST=8.6`이었습니다. **4090은 `8.9`로 바꿔야 합니다.**

포크 빌드 명령(포크 CLAUDE.md 규칙상 이 명령만 씁니다). 3080은 RAM 11 GB라 `MAX_JOBS=3`이었고, 4090 머신은 RAM에 맞춰 올리면 됩니다.

```sh
git submodule sync && git submodule update --init --recursive   # upstream이 third_party/ideep을 oneDNN으로 바꿈
export CUDA_HOME=/usr/local/cuda-13.3 TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=<RAM에 맞게> \
  USE_CUDNN=0 USE_CUSPARSELT=0 USE_CUDSS=0 USE_NCCL=0 USE_DISTRIBUTED=0 USE_FLASH_ATTENTION=0 \
  USE_MEM_EFF_ATTENTION=0 USE_FBGEMM=0 USE_FBGEMM_GENAI=0 USE_MKLDNN=0 USE_NNPACK=0 USE_XNNPACK=0 \
  USE_QNNPACK=0 USE_PYTORCH_QNNPACK=0 USE_XPU=0 USE_ROCM=0 BUILD_TEST=0
pip install -e . -v --no-build-isolation
python test/nn/test_moe_routing.py
```

커밋 전에는 `lintrunner -a`를 돌립니다. 3080에서는 변경 파일 6개에 대해 통과했습니다(무관한 `torch/fx/graph.py` 파싱 오류 하나가 같이 보고됩니다).

## 4. 입력 데이터

저장소에 없고 머신마다 다시 만들어야 하는 것들입니다.

| 데이터 | 만드는 법 | 3080에서의 위치 |
|---|---|---|
| Qwen 라우팅 트레이스 (13,203토큰 × 40층, top-8, 256 전문가) | [공개 gist](https://gist.github.com/mabaeyens/de8314ba6d90e50ce46d5dd328682e4a)의 jsonl. sha256 `55128052328e6c8d…` | `/tmp/moe-routing-traces/qwen36.jsonl` |
| Granite 모델과 WikiText | `python granite_prepare.py results/local/granite-input` | `/home/python-gpu-audit-vllm/granite-3080/model`, `…/wikitext-2-test.parquet` |
| Granite 라우팅 (`granite-route.pt`) | `python -m experiments.compact_moe_route.capture MODEL CORPUS OUT.pt` | `/home/torch-gpu-optimization/results/local/granite-route.pt` |
| JetMoE 라우팅 | `python -m experiments.compact_moe_route.capture_jetmoe_routes JETMOE_PREFIX CORPUS OUT.pt` (README 7582행 부근) | 스크래치에만 있었음 |
| Qwen 19층 전문가 가중치 | `bench_qwen_tree_layer.py`가 위치 인자 `tensor_cache` 디렉터리에 Hugging Face에서 받아 캐시 (리비전 345d467b) | `/tmp/moe-qwen36-layer19` |

Qwen 트레이스에는 확률이 없어서 Qwen의 확률은 어디서나 소프트맥스로 만든 값입니다.

## 5. 명령

모든 GPU 명령은 3080에서 `flock -x /tmp/rtx3080-research.lock` 아래에서 돌렸습니다(같은 GPU의 다른 실험과 겹치지 않게). 4090에서 GPU를 혼자 쓰면 필요 없습니다.

정확성 검사(연구 저장소, Triton 환경):

```sh
python -m experiments.compact_moe_route.check_prob_order OUT.csv --granite GRANITE_ROUTE --qwen QWEN_JSONL --jetmoe JETMOE_ROUTE   # 924행
python -m experiments.compact_moe_route.check_prob_order_graph OUT.csv --granite GRANITE_ROUTE                                     # 612회
python -m experiments.compact_moe_route.check_in_place_probs OUT.csv --granite GRANITE_ROUTE --jetmoe JETMOE_ROUTE                # 11,400회
python -m experiments.compact_moe_route.check_checkpoint_scan OUT.csv --granite GRANITE_ROUTE --qwen QWEN_JSONL                    # 450행
python -m experiments.compact_moe_route.check_readme_tables                                                                         # 79개 수치
```

44절(분할 체크포인트):

```sh
python -m experiments.compact_moe_route.bench_segmented_checkpoints OUT.csv --granite GRANITE_ROUTE --qwen QWEN_JSONL --rounds 31 --repeats 4
python -m experiments.compact_moe_route.bench_segmented_checkpoints OUT.csv --granite GRANITE_ROUTE --qwen QWEN_JSONL --only _131072   # 밀도 입력
python -m experiments.compact_moe_route.bench_segmented_backward OUT.csv --granite GRANITE_ROUTE --qwen QWEN_JSONL
python -m experiments.compact_moe_route.bench_segmented_window_sweep OUT.csv --top-k 32
python -m experiments.compact_moe_route.bench_segmented_window_maps OUT.csv
python -m experiments.compact_moe_route.bench_segmented_jetmoe_windows OUT.csv --jetmoe JETMOE_ROUTE
```

43절(포크 환경의 python으로 실행, Triton 불필요):

```sh
# 난수 가중치 (지금 43절의 표)
python -m experiments.compact_moe_route.bench_aten_layer OUT.csv --granite GRANITE_ROUTE --qwen QWEN_JSONL

# 실제 가중치: 먼저 Triton 환경에서 덤프, 그다음 포크 환경에서 측정 (3080에서 실행해 46절에 기록)
python -m experiments.compact_moe_route.dump_real_layers GRANITE_MODEL CORPUS granite-real.pt \
  --qwen-trace QWEN_JSONL --qwen-weights QWEN_TENSOR_CACHE --qwen-output qwen-real.pt
python -m experiments.compact_moe_route.bench_aten_layer OUT.csv --granite GRANITE_ROUTE --qwen QWEN_JSONL \
  --real-granite granite-real.pt --real-qwen qwen-real.pt
```

덤프는 float16이고 벤치가 bfloat16으로 바꿉니다(`grouped_mm`의 빠른 경로). Qwen 실제 가중치는 약 1.6 GB라 3080(10 GB)에서는 12,288토큰 기준선이 빠듯할 수 있었고, 4090(24 GB)에서는 여유가 있습니다.

## 6. 4090에서 달라질 수 있는 것

- 조회 커널의 타일 크기는 SM 수로 정합니다(`tokens / (4 × SM 수)`). 4090은 SM이 많아 같은 입력에서 타일이 작아질 수 있고, 그러면 맵 조회 시간의 형식 간 순위가 바뀔 수 있습니다.
- 3080의 절대 시간은 외부 부하로 흔들렸습니다(한 실행은 2.4배). 비교는 전부 같은 라운드 안의 비율로 했습니다. 4090에서 부하가 없으면 절대 시간도 쓸 수 있습니다.
- 창 크기 규칙("창 토큰 × top-k ≤ 4,096 route")은 3080에서 정한 것입니다. 4090에서 `bench_segmented_window_sweep`으로 다시 확인하세요.

## 7. 작업 규칙 (지금까지 따른 것)

- 결과는 README에 절로 추가하고 CSV와 재현 스크립트를 같이 커밋합니다. README에 옮긴 수치는 CSV와 대조합니다.
- 속도는 mixed arrays 대비 같은 라운드의 비율로 보고하고, 같은 코드의 대조군(`mixed_arrays#control`)과 GPU 텔레메트리를 같이 기록합니다.
- 경쟁 조건 검사는 수백 회 반복합니다(41절: 1회 통과율이 13~72%였던 버그가 있었습니다).
- 포크에서는 사람이 내용을 승인하기 전에 GitHub 이슈·PR을 열거나 댓글을 달지 않습니다(포크의 AI 정책).

PyTorch 본체 CUDA 커널 패치(`sampled_addmm`, `grouped_mm`)를 4090에서 다시 재는 방법은 [PYTORCH-UPSTREAM-HANDOFF.ko.md](PYTORCH-UPSTREAM-HANDOFF.ko.md)에 따로 있습니다.
