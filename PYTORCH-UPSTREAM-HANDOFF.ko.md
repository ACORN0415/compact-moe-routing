# PyTorch 본체 CUDA 커널 작업 인수인계

RTX 3080에서 만든 PyTorch 패치 세 개를 RTX 4090에서 다시 빌드해 측정했고, 코드 리뷰 지적을 고친 커밋을 얹었다. 이 문서는 2026-12-09 기준의 상태, 두 GPU의 결과, 남은 결정을 적는다.

3080은 측정 내내 외부 GPU 부하(사용률 34~100%)가 있었다. 4090은 GPU를 혼자 쓰는 상태(측정 직전 사용률 0~5%, 컴파일 없음)에서 쟀다. 두 머신은 CPU와 CUDA 버전도 다르므로(3080은 CUDA 13.3, 4090은 12.6), 두 GPU의 차이가 모두 GPU 아키텍처에서 온다고 볼 수는 없다.

GitHub의 `pytorch/pytorch`에는 아무것도 올리지 않았다. 이슈와 PR은 사용자가 내용을 검토하고 승인한 뒤에만 만든다.

## 어디에 무엇이 있나

| 저장소 | 브랜치 | 내용 |
| --- | --- | --- |
| `ACORN0415/pytorch` | `csr-bf16-sddmm` (헤드 `e1e1318`) | `f320ed8`(BF16 `sampled_addmm` 직접 커널), `3e589ae`(행 우선 `mat2`를 열 우선으로 복사), `e1e1318`(배치 입력을 복사 없이 읽기) |
| `ACORN0415/pytorch` | `grouped-mm-sm8x` (헤드 `c4493b5`) | `d809035`(SM8x에서 BF16 `grouped_mm`을 CUTLASS 커널 한 번으로 실행)와 리뷰 수정 `f99c8cf`, `0129850`, `9fac4b6`, `c4493b5` |
| `ACORN0415/pytorch` | `grouped-mm-sm8x-select` (헤드 `d5d27c8`) | `c4493b5` 위에 커널 선택 기준 커밋 하나. 아직 `grouped-mm-sm8x`에 얹지 않았다 |
| `ACORN0415/pytorch` | `review-fix/grouped-mm-sm8x`, `review-fix/csr-bf16-sddmm` | 위 두 헤드와 같은 커밋. 지워도 된다 |
| `ACORN0415/compact-moe-routing` | `main` | 이 문서, 벤치마크·검사 스크립트, 3080·4090 CSV(`experiments/pytorch_upstream/`) |

두 PyTorch 브랜치 모두 기준 커밋은 `pytorch/pytorch`의 `186c856b7a68774f495510be1cf2e55344c17009`이고 서로 독립이다.

4090 머신(`khlee-Precision-3660`)의 로컬 상태:

- `/home/devel/Projects/pytorch-upstream`: 브랜치 `measure-4090-select`(두 브랜치의 헤드에 선택 기준 커밋을 더한 것)가 빌드돼 있다. venv는 그 안의 `.venv`(Python 3.12), 빌드·테스트 로그는 `agent_space/`에 있다.
- `/home/devel/Projects/pytorch-review/`: 리뷰 수정용 작업 트리. 로컬 브랜치 `review-fix/grouped-mm-sm8x-size-heuristic`(`d01b96c`)에 버리기로 한 크기 기준이 있다. 푸시하지 않았다.

## 리뷰 수정 (2026-12-09)

| 커밋 | 내용 |
| --- | --- |
| `f99c8cf` | `test_matmul_cuda.py`의 무관한 포맷 변경을 되돌렸다. 기준 커밋 대비 diff가 추가한 테스트만 남는다 |
| `0129850` | 그룹 수가 1~1,023일 때만 새 커널을 고른다. 그 밖에는 폴백으로 간다. 이전에는 1,024그룹 이상에서 새로 예외가 났다 |
| `9fac4b6` | CUTLASS의 threadblock 수 조회를 장치별로 한 번만 한다. 호출당 시간 차이는 측정 한계 안이었다 |
| `c4493b5` | 선택되지 않는 (열 우선, 열 우선) 조합을 인스턴스화하지 않는다 |
| `e1e1318` | 배치(3차원) 입력에서 열 우선 복사본이 다시 행 우선으로 복사되던 것을 고쳤다. 배치 간격을 stride로 넘긴다 |

4090에서 확인한 것:

- 새 테스트 두 개(`test_grouped_gemm_bf16_many_groups`, `test_sampled_addmm_bfloat16_batched_copies`)는 SM89에서 실행돼 통과했고, 수정 전 빌드에서는 실패했다.
- 수정 전후 `bench_grouped.py` 60케이스의 시간 비율은 기하평균 0.994다(`rtx4090/sm80-grouped-review.csv`).
- 배치 + 임계값 초과 입력은 3.4~9.9배 빨라졌고, 임시 메모리는 `mat2` 크기만큼 줄었다(`rtx4090/batched-layout-*.csv`).

`e1e1318`에 딸린 동작 변화: 임계값 아래에서 행 방향이 조밀하지 않은 배치 `mat1`은 이전에는 복사한 뒤 빠른 경로를 탔는데, 이제는 2차원 입력처럼 제자리에서 원소 단위로 읽는다.

고치지 않고 남긴 리뷰 지적:

- 2D×2D `grouped_mm`이 호출마다 출력 전체를 0으로 채운다. 빈 그룹만 채우려면 새 커널이 필요하고, 그것이 더 빠른지는 재지 않았다.
- `sampled_addmm`에서 폭이 8의 배수가 아니면 한 호출 안에서 빠른 경로와 느린 경로가 섞인다.
- 임계값 아래의 행 우선 `mat2`는 여전히 원소 단위 경로다.

## 두 GPU의 결과

정확도 검사는 두 GPU에서 같은 수로 통과했다(리뷰 수정 전 기준): `test_sparse_csr.py -k sampled_addmm` 46개 중 13개 스킵, `test_matmul_cuda.py -k grouped` 234개 중 230개 스킵, `check_bf16.py` 448개 조합, `check_sm80.py` 756개 조합. 리뷰 수정 뒤에는 테스트가 늘어 4090에서 48개 중 14개 스킵, 240개 중 230개 스킵이다.

### `sampled_addmm`

| 비교 | 3080 | 4090 |
| --- | --- | --- |
| BF16 직접 커널 / 이전 경로(FP32 복사 후 cuSPARSE) | 시간 0.27~0.83배 | 0.35~0.95배 |
| BF16 직접 커널 / FP16 cuSPARSE | 0.72~1.35배 | 0.93~2.04배 |
| 임시 메모리(결과 크기 대비), 이전 경로 | 3.6~11.5배 | 3.8~11.7배 |
| 행 우선 `mat2` / 열 우선 `mat2`, 임계값 위, 복사 전 | 1.0~16배 | 3.2~17.8배 |
| 같은 비교, 복사 후 | 0.87~1.48배 | 1.05~1.44배 |

`mat2` 복사 임계값(`nnz * 폭 >= 2**23`)은 장치마다 맞는 값이 다르다.

- 4090에서는 임계값 아래에서도 복사가 이긴다. 임계값의 절반인 입력은 복사하지 않으면 3.1~3.9배, 복사하면 1.19~1.29배다. 폭 768에 행당 1개인 입력은 3.0~4.3배가 1.35~1.44배가 된다. `nnz * 폭`이 2²⁰ 이상이면 모든 dtype에서 복사가 이기고, 2¹⁹에서는 dtype에 따라 엇갈린다.
- 3080에서는 2²⁰에서 복사가 더 느렸다(그대로 0.91~1.12배, 복사 1.28~1.38배).

### `grouped_mm`

4090의 오른쪽 열은 기준 커밋을 빌드해 잰 실제 폴백과의 비교다. 3080에서는 그룹별 `mm` 루프만 대조군으로 쟀다.

| 설정 | 3080, 루프 대비 | 4090, 루프 대비 | 4090, 실제 폴백 대비 |
| --- | --- | --- | --- |
| 40그룹 | 0.07~0.83 | 0.16~1.11 | 0.20~1.06 |
| 128그룹 | 0.02~0.21 | 0.03~0.18 | 0.03~0.49 |
| 8그룹 균등 | 0.25~0.94 | 0.54~0.98 | 0.56~0.93 |
| 8그룹 쏠림 | 0.43~1.32 | 0.49~1.94 | 0.58~2.95 |

- 3080에서 쓴 "루프가 폴백보다 조금 빠르므로 보수적인 대조군"이라는 가정은 4090에서 맞지 않는다. 4090의 작은 입력에서는 폴백이 루프보다 빠르다(0.60배).
- 4090에서 새 커널이 지는 조건은 출력 타일(128×128)이 적고 K가 길 때다. 타일 수가 SM 수(128)보다 적으면 커널 시간이 행 수와 무관하게 K에 비례한다(1,024당 약 27µs). 4090에서 잰 최악은 가중치 그래디언트에서 출력 512×256, 한 그룹에 32,768행이 몰린 입력으로 11.2배다.
- 그룹이 2~8개이고 행렬이 큰 입력의 순전파는 0.31~1.09배다(`rtx4090/sm80-grouped-large.csv`).
- 가중치 그래디언트에서 출력이 크고 행이 적은 입력(4,096×1,024, 16~40그룹 균등)은 1.2~2.0배 느리다. 원인은 출력 전체를 0으로 채우는 비용이다("남은 결정" 2번).

### Granite 모델 전체 (4090, `grouped_mm` 경로)

같은 4090에서 기준 커밋 빌드와 `measure-4090` 빌드를 비교했다. 3080에서는 외부 부하 때문에 끝내지 못한 측정이다.

| 형태 | 패치 / 기준 커밋 시간 |
| --- | --- |
| 프리필 1×128, 1×512 | 0.57, 0.63 |
| 프리필 1×2,048, 8×512 | 0.93, 0.92 |
| 디코드 1, 16시퀀스 | 0.81, 0.65 |
| 학습 스텝 1×128, 1×512 | 0.66, 0.71 |

다음 토큰은 모든 형태에서 `eager`와 일치했다. flash 어텐션을 끈 빌드라 2,048토큰 형태는 어텐션 비중이 크다. `bench_aten_model.py`가 이 포크에 없는 `torch.nn._moe_routing`을 import하므로 빈 모듈을 끼워 넣는 래퍼(`pytorch-upstream/agent_space/granite/run_bench_aten_model.py`)로 돌렸다.

## 남은 결정

1. **`grouped_mm` 커널 선택 기준을 `grouped-mm-sm8x`에 얹을지.** 헤드 `c4493b5`는 그룹 수 조건만 있고 크기와 무관하게 새 커널을 고른다. 기준을 넣은 커밋 `d5d27c8`이 별도 브랜치 `grouped-mm-sm8x-select`에 있다(4090에서 빌드·테스트함, `test_matmul_cuda.py -k grouped` 244개 중 230개 스킵).

   기준은 `ceil(M/128) * ceil(N/128) < 96`이고 `K >= 512 * 그룹 수`이면 폴백이다. 오프셋은 읽지 않는다. 2D×3D에서는 전체 출력의 타일 수, 2D×2D에서는 한 그룹의 타일 수다.

   | 4090 데이터 (선택된 경로 / 둘 중 빠른 쪽) | 기준 없음: 기하평균, 최악 | 기준 적용: 기하평균, 최악 |
   | --- | --- | --- |
   | 선택 벤치 660케이스 | 1.265, 11.23 | 1.080, 4.52 |
   | 그중 균등 분포 360 | 1.152, 10.90 | 1.062, 4.44 |
   | 그중 한 그룹 쏠림 300 | 1.415, 11.23 | 1.101, 4.52 |
   | 8/40/128그룹 60케이스 | 1.039, 3.08 | 1.045, 3.13 |

   - 660케이스 중 155개가 폴백으로 갔다. 126개는 새 커널이 지던 입력(기하평균 2.59배)이고, 29개는 이기던 입력(1.66배, 최악 4.44배)이다. 선택된 경로의 시간은 항상 새 커널을 쓸 때의 기하평균 0.852배다.
   - Granite 모델 전체는 기준 적용 전후 비율이 0.988~1.004로 그대로다. 잰 형태에서는 기준에 걸리는 호출이 없다.
   - 기준이 놓치는 것: 순전파에서 작은 입력이 한 그룹에 쏠리고 `K / 그룹 수`가 512 미만인 경우(16그룹, K=4,096, 64행에서 4.52배, 8그룹 K=2,048에서 3.0~3.4배). 오프셋을 읽지 않으면 균등과 쏠림을 구분할 수 없으므로 이 한계는 남는다.
   - 3080에서는 검증하지 못했다. 3080 CSV에서 이 기준이 옮기는 입력은 2개(0.80, 0.81배로 이기던 것)뿐이고, 4090이 크게 지는 영역은 3080 CSV에 없다. 타일 임계값을 SM 수에 비례시킬 근거도 지금 데이터에는 없다(4090에서 48, 64, 96이 구분되지 않는다). 3080에서 돌릴 명령은 아래 "다시 재는 방법"에 있다.
   - 처음 제안했던 `M*K*N / 그룹 수 >= 2**32` 기준은 효과가 없어 버렸다.

   **측정 오염 주의.** 4090에서 데스크톱 앱(VUNexHub, Flutter 디버그 빌드)이 GPU를 간헐적으로 쓰는 구간이 있었고, 그 구간에서는 `torch.mm` 한 번이 7µs에서 45µs로 뛰어 비율이 새 커널 쪽으로 기울었다. `rtx4090/sm80-grouped-select.csv`는 660케이스 중 69개가, `rtx4090/sm80-grouped-large.csv`는 일부 구간(4·8그룹, 1,024×512)이 오염됐고, `rtx4090/select-criteria.txt`도 그 데이터로 만든 표다. 위 수치는 교란을 감지해 다시 잰 `rtx4090/sm80-grouped-select-{before,after}-quiet.csv`와 `select-criteria-quiet.txt`의 값이다. `bench_grouped_select.py --max-wait`가 케이스 전후로 작은 `mm`을 재서 느리면 기다렸다 다시 잰다. 다른 벤치마크에는 이 감지가 없다. 3080은 측정 내내 외부 부하가 있었으므로 같은 이유로 새 커널의 이득이 부풀려졌을 수 있다.
2. **2D×2D `grouped_mm`의 출력 0 채우기를 고칠지.** 가중치 그래디언트에서 출력이 크고 행이 적은 입력이 1.2~2.0배 느린 원인은 호출마다 출력 전체를 `zero_()`하는 비용으로 확인됐다(`rtx4090/zero-fill-probe.csv`). 출력 4,096×1,024, 40그룹, 512행에서 새 커널 0.730ms 중 0.347ms가 0 채우기이고, 이를 빼면 폴백(0.365ms)과 같다. 이기는 입력에서도 비중이 크다(40그룹 1,024×512에서 0.056ms 중 0.020ms). K가 0인 그룹의 출력만 채우는 장치 커널로 바꾸면 없앨 수 있다. 구현하지 않았다.
3. **`mat2` 복사 임계값.** 2²³은 3080에 맞춘 값이고 4090에서는 2²⁰ 근처가 맞다. 값을 그대로 둘지, 낮출지, 장치에 따라 달리할지 정해야 한다.
4. **`e1e1318`의 배치 `mat1` 동작 변화**를 받아들일지, `mat1` 쪽만 되돌릴지.

## 다시 재는 방법

1. GPU 상태를 먼저 본다. `nvidia-smi`의 GPU-Util이 한 자릿수일 때 잰다. 데스크톱 프로세스의 메모리 점유(4090에서 0.4~2.8GB)는 문제가 되지 않는다.
2. 포크를 받아 두 브랜치를 한 빌드로 합친다. 건드리는 파일이 겹치지 않는다.

   ```
   git clone https://github.com/ACORN0415/pytorch.git pytorch-upstream && cd pytorch-upstream
   git submodule update --init --recursive
   git checkout -b measure origin/csr-bf16-sddmm
   git cherry-pick 186c856b7a68774f495510be1cf2e55344c17009..origin/grouped-mm-sm8x
   ```

3. 빌드는 PyTorch 저장소 규칙대로 `pip install -e . -v --no-build-isolation`만 쓴다. 기준 커밋은 Python 3.11 이상이 필요하다. 아래는 4090에서 쓴 값이고, 3080은 `CUDA_HOME=/usr/local/cuda-13.3`, `TORCH_CUDA_ARCH_LIST=8.6`, `MAX_JOBS=3`(RAM 11GB)이었다.

   ```
   CUDA_HOME=/usr/local/cuda-12.6 TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=12 USE_CUDNN=0 USE_CUSPARSELT=0 USE_CUDSS=0 USE_NCCL=0 USE_DISTRIBUTED=0 USE_FLASH_ATTENTION=0 USE_MEM_EFF_ATTENTION=0 USE_FBGEMM=0 USE_FBGEMM_GENAI=0 USE_MKLDNN=0 USE_NNPACK=0 USE_XNNPACK=0 USE_QNNPACK=0 USE_PYTORCH_QNNPACK=0 USE_XPU=0 USE_ROCM=0 BUILD_TEST=0 pip install -e . -v --no-build-isolation
   ```

   4090 머신(32스레드, RAM 62GB)에서 첫 빌드는 약 22분, 증분 빌드는 31~50초였다. 이 머신의 드라이버는 560.28.03이고 CUDA 12.6까지 지원한다. CUDA 13.x로 빌드한 것은 이 드라이버에서 실행되지 않는다. 기준 커밋은 CUDA 12.6으로 문제없이 빌드된다.

4. 정확도를 먼저 확인한다. 아래는 이 저장소 루트에서 실행한다.

   ```
   python <pytorch>/test/test_sparse_csr.py -k sampled_addmm
   python <pytorch>/test/test_matmul_cuda.py -k grouped
   python experiments/pytorch_upstream/sampled_addmm/check_bf16.py
   python experiments/pytorch_upstream/grouped_mm/check_sm80.py
   ```

5. 측정한다. 결과는 GPU별 폴더(`rtx3080/`, `rtx4090/`)에 둔다.

   ```
   cd experiments/pytorch_upstream/sampled_addmm
   python bench_sampled_addmm.py rtx4090/patched-contiguous.csv --layout contiguous
   python bench_sampled_addmm.py rtx4090/patched-transposed.csv --layout transposed
   python bench_layout.py rtx4090/layout-after.csv
   python bench_batched_layout.py rtx4090/batched-layout-after.csv
   cd ../grouped_mm
   python bench_grouped.py rtx4090/sm80-grouped.csv
   python bench_grouped_large.py rtx4090/sm80-grouped-large.csv
   python bench_grouped_select.py rtx4090/sm80-grouped-select.csv
   ```

   - `bench_sampled_addmm.py`의 `bf16_fp32_route`는 이전 경로를 같은 프로세스에서 재현한 대조군이다.
   - `bench_grouped.py`와 `bench_grouped_large.py`의 대조군은 그룹별 `mm` 루프다. 실제 폴백과 비교하려면 기준 커밋을 빌드해 같은 스크립트를 돌린다(`rtx4090/baseline-186c856-grouped.csv`).
   - 3080에서 선택 기준을 확인하려면 외부 부하가 없을 때 `c4493b5` 빌드와 `grouped-mm-sm8x-select` 빌드에서 각각 `python bench_grouped_select.py rtx3080/sm80-grouped-select-{before,after}-quiet.csv --kn 512,256 1024,512 2048,768 4096,1024 2048,256 256,1024 --max-wait 120`을 돌리고 `python analyze_select_after.py --select <before> <after>`로 비교한다.
   - `bench_grouped_select.py`는 같은 빌드에서 폴백을 타게 하려고 K의 마지막 4개를 뺀 뷰를 넘긴다. K−4가 cuBLAS 선택을 바꾸는 경우가 있어 케이스별 루프 시간으로 보정한다.
   - 3080의 `patched-*.csv`는 `mat2` 복사 커밋 전에 잰 것이다. 4090의 같은 이름 파일은 복사 커밋이 들어간 빌드에서 쟀다.
   - 변경 전 대조군은 해당 커밋을 빌드해야 나온다: `layout-before.csv`는 `f320ed8`, `baseline-*.csv`는 기준 커밋, `batched-layout-before.csv`는 `3e589ae`.

## 본체에 제안할 때 알아둘 것

- 닫힌 이슈 pytorch/pytorch#186620에서 메인테이너가 Ampere용 융합 `grouped_mm` 경로는 계획이 없다고 답했다. 열린 PR #191718은 Inductor의 Triton 템플릿을 Hopper 이전에 켜는 쪽이다. `grouped-mm-sm8x`를 제안한다면 이 맥락을 먼저 언급해야 한다.
- 열린 PR #207644가 `test_sparse_csr.py`의 `sampled_addmm` 스킵 가드를 고치고 있다. 3080에서 확인했을 때 텍스트 충돌은 없었다. `e1e1318`이 같은 파일에 테스트를 추가했으므로 다시 확인해야 한다.
- 세 패치는 SM86(3080)과 SM89(4090)에서 확인했다. SM80 실기와 ROCm에서는 확인하지 못했다. 1,024그룹 이상 테스트가 ROCm에서 폴백으로 가는지도 확인하지 못했다.
- `mat2` 열 우선 복사는 BF16 전용이 아니다. PR 설명에 아래 문장을 넣는다.

  > The column-major copy is not specific to bfloat16: it applies to every dtype sampled_addmm accepts on CUDA (float16, bfloat16, float32, float64, complex64, complex128). For a row-major mat2 above the threshold (nnz * mat1.shape[-1] >= 2**23 and nnz >= mat2.shape[-1]) the call now allocates a temporary of the size of mat2 that it did not allocate before, so a call that previously fit in GPU memory with little headroom can now raise an out-of-memory error. The speedup was measured for float32, float16 and bfloat16 only; float64 and the complex dtypes take the same copy without a measurement.

- `lintrunner`는 `lintrunner init` 없이 돌려 "No lint issues"를 받았다. clang-format 같은 일부 린터는 돌지 않았을 수 있으므로 PR 전에 다시 돌린다.
- PyTorch의 AI 정책상 이슈·PR의 모든 내용은 사람이 검토하고 승인해야 하며, AI가 쓴 부분은 표시해야 한다.
