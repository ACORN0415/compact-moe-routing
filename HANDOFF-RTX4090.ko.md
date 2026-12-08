# RTX 4090에서 이어가기

2026-12-08에 RTX 3080 머신에서 작업을 멈춘 시점의 상태와, RTX 4090 머신에서 이어가는 방법입니다.
연구 결과 전체는 [results/rtx3080/routing-storage/README.md](results/rtx3080/routing-storage/README.md)에 있고, 그 문서의 Summary가 결론입니다.

## 1. 지금 상태

### 이 저장소 (ACORN0415/compact-moe-routing)

| 브랜치 | 내용 |
|---|---|
| `main` | 라우팅 저장 형식 연구. `research/routing-storage`와 같은 내용입니다. |
| `research/routing-storage` | 위와 같음. 지금까지 연구 커밋을 쌓은 브랜치입니다. |
| `main-legacy` | 이전 main(29d8e64). src 구조, OLMoE·작업공간 실험. 새 main에는 들어 있지 않습니다. |

멈춘 뒤 4090 서버가 없어 같은 날 3080에서 작업을 다시 이어갔습니다. 그 뒤에 추가된 것은 45절(큰 배치의 층 전체 비교), 분할 체크포인트 반복 검사, 결과 README의 절 목차(`readme_contents.py`로 재생성)입니다. 포크 빌드도 3080에서 다시 돌리는 중이라, 아래 포크 상태는 빌드가 끝나면 바뀝니다.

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
| `moe-checkpoint-routing-aten-segments-wip` (e883338) | 리베이스 위에 65,536토큰 상한 해제를 얹은 WIP. **컴파일된 적 없음.** |

3080에서는 리베이스 후 전체 재빌드가 996/1369에서 중단됐습니다(MAX_JOBS=3으로 약 3시간 진행). 그래서 리베이스 브랜치와 WIP 브랜치 모두 검증되지 않았습니다. WIP는 Python 참조 구현을 완전 탐색 루프와 대조했고, CUDA 스캔·조회 로직을 Python으로 흉내 내 7개 형상에서 맞는 것만 확인했습니다.

## 2. 4090에서 먼저 할 일 (순서대로)

1. **포크 빌드와 테스트.** `moe-checkpoint-routing-aten-segments-wip`를 체크아웃해 빌드하고 `python test/nn/test_moe_routing.py`를 돌립니다. 새 테스트는 `test_more_than_one_segment`, `test_one_expert_across_segments`입니다. 컴파일 오류가 나면 WIP 커밋(파일 6개)만 보면 됩니다. 통과하면 커밋 메시지에서 WIP 표시를 지우고 Test Plan을 실제 명령과 결과로 바꿉니다.
2. **43절을 실제 가중치로 재측정.** 아래 4절의 명령입니다. 지금 43절은 난수 가중치, 축소된 Qwen 크기, 포크 5038af1 기준입니다.
3. **포크에서 131,072토큰 층 측정.** `bench_aten_layer.py --large-tokens 131072`. 상한 해제가 빌드돼야 돌아갑니다.
4. **4090에서 주요 표 재현.** 지금까지의 수치는 전부 RTX 3080(SM86) 한 대, 그것도 외부 GPU 부하(사용률 8~98%)가 걸린 상태에서 잰 것입니다. 4090에서 44절과 요약 표(40절)를 다시 재면 "한 기종에서만 검증"이라는 한계가 줄어듭니다. 결과는 `results/rtx4090/routing-storage/`에 따로 두는 것을 권합니다.

열려 있는 질문 하나: 원본 PyTorch에 PR을 낸다면 체크포인트 형식이 꼭 필요한지입니다. 지연만 보면 "저장된 맵 + 융합 병합 커널"로도 층 전체 차이가 4% 이내입니다(37~40절의 mixed arrays 대조군이 그 구성). 체크포인트가 더 주는 것은 정렬 없는 준비(Granite 2,048토큰 41 → 3.3 µs, 큰 배치 154~596 → 9.5~26 µs), 준비 피크, 보관 바이트입니다. 포크에 맵 기반 융합 병합 연산이 없어서 ATen끼리의 직접 비교는 아직 없습니다.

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

# 실제 가중치: 먼저 Triton 환경에서 덤프, 그다음 포크 환경에서 측정 (둘 다 아직 실행한 적 없음)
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
