# PyTorch 본체 CUDA 커널 작업 인수인계 (RTX 4090에서 이어가기)

RTX 3080에서 만든 PyTorch 패치 세 개를 RTX 4090에서 다시 빌드해 측정하기 위한 문서다. 3080은 측정 내내 외부 GPU 부하(사용률 34~100%)가 있어 수치의 끝자리가 흔들렸다. 4090에서 할 일은 부하가 적은 상태의 재측정과 두 번째 GPU(SM89) 확인이다.

GitHub의 `pytorch/pytorch`에는 아무것도 올리지 않았다. 이슈와 PR은 사용자가 내용을 검토하고 승인한 뒤에만 만든다.

## 어디에 무엇이 있나

| 저장소 | 브랜치 | 내용 |
| --- | --- | --- |
| `ACORN0415/pytorch` | `csr-bf16-sddmm` | 커밋 `f320ed8`(BF16 `sampled_addmm` 직접 커널), `3e589ae`(행 우선 `mat2`를 열 우선으로 복사) |
| `ACORN0415/pytorch` | `grouped-mm-sm8x` | 커밋 `d809035`(SM8x에서 BF16 `grouped_mm`을 CUTLASS 커널 한 번으로 실행) |
| `ACORN0415/compact-moe-routing` | `main` | 이 문서, 벤치마크·검사 스크립트와 3080 CSV(`experiments/pytorch_upstream/`) |

두 PyTorch 브랜치 모두 기준 커밋은 `pytorch/pytorch`의 `186c856b7a68774f495510be1cf2e55344c17009`이고 서로 독립이다.

## 3080에서 나온 결과

| 패치 | 비교 대상 | 결과 |
| --- | --- | --- |
| BF16 `sampled_addmm` 직접 커널 | 이전 경로(FP32 복사 후 cuSPARSE) | 시간 0.27~0.83배, 임시 메모리는 결과 크기만 남음(이전은 결과의 3.6~11.5배) |
| 같은 커널 | FP16 cuSPARSE | 시간 0.72~1.35배 |
| `mat2` 열 우선 복사 | 열 우선 `mat2` | 임계값 위 입력에서 1.0~16배가 0.87~1.48배로. 임시 메모리는 `mat2` 크기만큼 증가 |
| SM8x `grouped_mm` | 그룹별 `mm` 루프 | 40그룹 0.07~0.83배, 128그룹 0.02~0.21배, 8그룹 균등 0.25~0.94배, 8그룹 쏠림 0.43~1.32배 |

## 4090에서 진행하는 방법

1. GPU 상태를 먼저 본다. 2026-12-08에 본 4090은 사용률 0%, 메모리 566MiB(데스크톱 프로세스뿐)였다. `nvidia-smi`의 GPU-Util이 한 자릿수일 때 잰다. 메모리 2GB 점유는 문제가 되지 않는다.
2. 포크를 받는다.

   ```
   git clone https://github.com/ACORN0415/pytorch.git pytorch-upstream && cd pytorch-upstream
   git submodule update --init --recursive
   ```

3. 두 패치를 한 번의 빌드로 재려면 측정용 브랜치를 만든다. 두 브랜치는 건드리는 파일이 겹치지 않는다.

   ```
   git checkout -b measure-4090 origin/csr-bf16-sddmm
   git cherry-pick origin/grouped-mm-sm8x
   ```

4. 빌드는 PyTorch 저장소 규칙대로 `pip install -e . -v --no-build-isolation`만 쓴다. 3080에서 쓴 환경변수는 아래와 같다. 4090에서는 `TORCH_CUDA_ARCH_LIST=8.9`로 바꾸고, `CUDA_HOME`은 설치된 툴킷에, `MAX_JOBS`는 RAM에 맞춘다(3080 머신은 RAM 11GB라 3이었다).

   ```
   CUDA_HOME=/usr/local/cuda-13.3 TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=3 USE_CUDNN=0 USE_CUSPARSELT=0 USE_CUDSS=0 USE_NCCL=0 USE_DISTRIBUTED=0 USE_FLASH_ATTENTION=0 USE_MEM_EFF_ATTENTION=0 USE_FBGEMM=0 USE_FBGEMM_GENAI=0 USE_MKLDNN=0 USE_NNPACK=0 USE_XNNPACK=0 USE_QNNPACK=0 USE_PYTORCH_QNNPACK=0 USE_XPU=0 USE_ROCM=0 BUILD_TEST=0 pip install -e . -v --no-build-isolation
   ```

   첫 빌드는 몇 시간 걸린다.

   2026-12-08 기준 4090 머신(`khlee-Precision-3660`)의 드라이버는 560.28.03이고 지원하는 CUDA는 12.6까지다. 3080에서 쓴 툴킷 13.3으로 빌드하면 이 드라이버에서 실행되지 않는다. CUDA 12.6 이하 툴킷으로 빌드하거나 드라이버를 올려야 한다. 세 패치는 CUDA 13 전용 기능을 쓰지 않는다. 기준 커밋이 CUDA 12.6 빌드를 지원하는지는 확인하지 않았다.

5. 정확도를 먼저 확인한다. 아래는 이 저장소 루트에서 실행한다.

   ```
   python <pytorch>/test/test_sparse_csr.py -k sampled_addmm
   python <pytorch>/test/test_matmul_cuda.py -k grouped
   python experiments/pytorch_upstream/sampled_addmm/check_bf16.py
   python experiments/pytorch_upstream/grouped_mm/check_sm80.py
   ```

   3080에서는 차례로 46개 중 13개 스킵, 234개 중 230개 스킵, 448개 조합, 756개 조합이 통과했다.

6. 측정한다. 결과는 `rtx4090/` 아래에 둔다.

   ```
   cd experiments/pytorch_upstream/sampled_addmm && mkdir -p rtx4090 ../grouped_mm/rtx4090
   python bench_sampled_addmm.py rtx4090/patched-contiguous.csv --layout contiguous
   python bench_sampled_addmm.py rtx4090/patched-transposed.csv --layout transposed
   python bench_layout.py rtx4090/layout-after.csv
   cd ../grouped_mm
   python bench_grouped.py rtx4090/sm80-grouped.csv
   ```

   `bench_sampled_addmm.py`의 `bf16_fp32_route`는 이전 경로를 같은 프로세스에서 재현한 대조군이고, `bench_grouped.py`의 그룹별 `mm` 루프는 폴백의 대조군이다(3080에서 폴백 자체보다 조금 빨랐으므로 보수적이다). 3080의 `patched-*.csv`는 `mat2` 복사 커밋 전에 잰 것이라, 그 커밋이 들어간 빌드에서는 `contiguous` 쪽 큰 입력이 더 빠르게 나온다. `layout-before.csv`에 해당하는 변경 전 수치는 `origin/csr-bf16-sddmm~1`(`f320ed8`)을 빌드해야 나온다.

## 4090에서 확인할 것

- `mat2` 복사 임계값(`nnz * 폭 >= 2**23`)이 4090에서도 맞는지. 3080에서는 임계값 바로 위가 잡음 범위였고, 임계값 아래에 아직 느린 입력이 있었다(폭 768, 행당 1개에서 2~4배).
- `grouped_mm`에서 그룹이 적고 한 그룹에 행이 몰릴 때 느려지는 정도(3080에서 최대 1.32배).
- Granite 모델 전체의 순전파·학습 스텝에서 `grouped_mm` 변경의 효과. 3080에서는 외부 부하 때문에 끝내지 못했다. `experiments/compact_moe_route/bench_aten_model.py`로 `eager` 대비 `grouped_mm` 비율을 변경 전(`results/rtx3080/routing-storage/aten-model.csv`, `aten-model-train.csv`)과 비교하면 된다.

## 본체에 제안할 때 알아둘 것

- 닫힌 이슈 pytorch/pytorch#186620에서 메인테이너가 Ampere용 융합 `grouped_mm` 경로는 계획이 없다고 답했다. 열린 PR #191718은 Inductor의 Triton 템플릿을 Hopper 이전에 켜는 쪽이다. `grouped-mm-sm8x`를 제안한다면 이 맥락을 먼저 언급해야 한다.
- 열린 PR #207644가 `test_sparse_csr.py`의 `sampled_addmm` 스킵 가드를 고치고 있다. 텍스트 충돌은 없다.
- 세 패치 모두 SM80·SM89 실기와 ROCm에서는 확인하지 못했다. 4090 측정이 SM89 확인이 된다.
- PyTorch의 AI 정책상 이슈·PR의 모든 내용은 사람이 검토하고 승인해야 하며, AI가 쓴 부분은 표시해야 한다.
