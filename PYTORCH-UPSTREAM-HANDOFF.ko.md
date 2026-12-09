# PyTorch 본체 CUDA 커널 작업 인수인계

RTX 3080에서 만든 PyTorch 패치 세 개를 RTX 4090에서 다시 빌드해 측정했고, 코드 리뷰 지적을 고친 커밋과 4090 측정에서 나온 수정을 얹었다. 이 문서는 2026-12-09 기준의 상태, 두 GPU의 결과, 결정한 것과 남은 한계를 적는다.

3080은 측정 내내 외부 GPU 부하(사용률 34~100%)가 있었다. 4090은 GPU를 혼자 쓰는 상태(측정 직전 사용률 0~5%, 컴파일 없음)에서 쟀다. 두 머신은 CPU와 CUDA 버전도 다르므로(3080은 CUDA 13.3, 4090은 12.6), 두 GPU의 차이가 모두 GPU 아키텍처에서 온다고 볼 수는 없다.

이 패치들은 `pytorch/pytorch`에 이슈나 PR로 내지 않고 포크(`ACORN0415/pytorch`)에만 둔다(2026-12-09 결정). `pytorch/pytorch`에는 아무것도 올리지 않았다.

2026-12-09에 첫 커밋 세 개의 작성자를 `root`에서 `ACORN0415`로 바꾸면서 두 브랜치의 커밋 해시가 모두 바뀌었다. 이 문서의 해시는 새 값이다. 예전 기록에 나오는 `d809035`, `f320ed8`, `3e589ae`는 차례로 지금의 `2069ee3`, `e1955ea`, `1aea6f1`이다.

## 어디에 무엇이 있나

| 저장소 | 브랜치 | 내용 |
| --- | --- | --- |
| `ACORN0415/pytorch` | `csr-bf16-sddmm` (헤드 `73dc757`) | `e1955ea`(BF16 `sampled_addmm` 직접 커널), `1aea6f1`(행 우선 `mat2`를 열 우선으로 복사), `3c061fa`(배치 입력을 복사 없이 읽기), `73dc757`(메모리 상한 테스트 보강) |
| `ACORN0415/pytorch` | `grouped-mm-sm8x` (헤드 `faa449e`) | `2069ee3`(SM8x에서 BF16 `grouped_mm`을 CUTLASS 커널 한 번으로 실행), 리뷰 수정 `62f99e8`, `4b3604d`, `3a2c8c1`, `5ab731e`, 커널 선택 기준 `c966d15`, 빈 그룹만 0으로 채우기 `284c4bf`, 쏠림 입력용 작은 타일과 폴백 기준 축소 `faa449e` |
| `ACORN0415/compact-moe-routing` | `main` | 이 문서, 벤치마크·검사 스크립트, 3080·4090 CSV(`experiments/pytorch_upstream/`) |

두 PyTorch 브랜치 모두 기준 커밋은 `pytorch/pytorch`의 `186c856b7a68774f495510be1cf2e55344c17009`이고 서로 독립이다.

4090 머신(`khlee-Precision-3660`)의 로컬 상태:

- `/home/devel/Projects/pytorch-upstream`: 브랜치 `measure-4090-final`이 빌드돼 있다. 두 브랜치의 헤드를 합친 것과 내용이 같고, 작성자를 바꾸기 전에 만든 것이라 커밋 해시는 원격과 다르다. venv는 그 안의 `.venv`(Python 3.12), 빌드·테스트 로그는 `agent_space/`에 있다.
- `/home/devel/Projects/pytorch-review/`: 수정용 작업 트리 두 개. `grouped-mm`의 로컬 브랜치 `grouped-mm-sm8x-select`가 원격 `grouped-mm-sm8x`와, `csr-bf16`의 `review-fix/csr-bf16-sddmm`이 원격 `csr-bf16-sddmm`과 같은 커밋이다. 로컬 브랜치 `review-fix/grouped-mm-sm8x-size-heuristic`에는 버린 크기 기준이 있고 푸시하지 않았다.

## 첫 커밋 뒤에 얹은 수정 (2026-12-09)

| 커밋 | 내용 |
| --- | --- |
| `62f99e8` | `test_matmul_cuda.py`의 무관한 포맷 변경을 되돌렸다. 기준 커밋 대비 diff가 추가한 테스트만 남는다 |
| `4b3604d` | 그룹 수가 1~1,023일 때만 새 커널을 고른다. 그 밖에는 폴백으로 간다. 이전에는 1,024그룹 이상에서 새로 예외가 났다 |
| `3a2c8c1` | CUTLASS의 threadblock 수 조회를 장치별로 한 번만 한다. 호출당 시간 차이는 측정 한계 안이었다 |
| `5ab731e` | 선택되지 않는 (열 우선, 열 우선) 조합을 인스턴스화하지 않는다 |
| `c966d15` | 출력 타일 수가 적고 K가 길면 폴백으로 보낸다(아래 "`grouped_mm` 커널 선택 기준") |
| `284c4bf` | 2D×2D에서 출력 전체를 0으로 채우지 않고, K가 0인 그룹의 출력만 장치에서 채운다 |
| `3c061fa` | 배치(3차원) 입력에서 열 우선 복사본이 다시 행 우선으로 복사되던 것을 고쳤다. 배치 간격을 stride로 넘긴다 |
| `73dc757` | 배치 복사 테스트의 메모리 상한을 "`mat2` 복사본 개수 + 0.5"로 적고, 할당 통계가 추적되지 않는 환경에서는 상한 검사만 건너뛴다 |

4090에서 확인한 것:

- 새 테스트 두 개(`test_grouped_gemm_bf16_many_groups`, `test_sampled_addmm_bfloat16_batched_copies`)는 SM89에서 실행돼 통과했고, 수정 전 빌드에서는 실패했다.
- 수정 전후 `bench_grouped.py` 60케이스의 시간 비율은 기하평균 0.994다(`rtx4090/sm80-grouped-review.csv`).
- 배치 + 임계값 초과 입력은 3.4~9.9배 빨라졌고, 임시 메모리는 `mat2` 크기만큼 줄었다(`rtx4090/batched-layout-*.csv`).
- 최종 빌드에서 `test_matmul_cuda.py -k grouped`는 256개 중 230개 스킵, `test_sparse_csr.py -k sampled_addmm`은 48개 중 14개 스킵으로 통과했고, `check_sm80.py` 756개 조합과 `check_bf16.py` 448개 조합도 통과했다.
- `lintrunner init` 뒤 두 브랜치가 바꾼 파일 전체에 린터 29개가 돌았고 지적이 없었다. 다만 저장소 설정상 CLANGFORMAT과 CLANGTIDY는 `GroupMM.cu`, `GroupedBlas.cpp`, `sparse/cuda/*`를 대상으로 하지 않는다.

`3c061fa`에 딸린 동작 변화: 임계값 아래에서 행 방향이 조밀하지 않은 배치 `mat1`은 이전에는 복사한 뒤 빠른 경로를 탔는데, 이제는 2차원 입력처럼 제자리에서 원소 단위로 읽는다.

고치지 않고 남긴 리뷰 지적:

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
- 가중치 그래디언트에서 출력이 크고 행이 적은 입력(4,096×1,024, 16~40그룹 균등)은 1.2~2.0배 느렸다. 원인은 출력 전체를 0으로 채우는 비용이었고 `284c4bf`에서 고쳤다.
- 이 절의 표는 선택 기준과 0 채우기 수정을 넣기 전(`5ab731e`까지)의 수치다. 넣은 뒤의 수치는 아래 두 절에 있다.

### Granite 모델 전체 (4090, `grouped_mm` 경로)

같은 4090에서 기준 커밋 빌드와 `measure-4090` 빌드를 비교했다. 3080에서는 외부 부하 때문에 끝내지 못한 측정이다.

| 형태 | 패치 / 기준 커밋 시간 |
| --- | --- |
| 프리필 1×128, 1×512 | 0.57, 0.63 |
| 프리필 1×2,048, 8×512 | 0.93, 0.92 |
| 디코드 1, 16시퀀스 | 0.81, 0.65 |
| 학습 스텝 1×128, 1×512 | 0.66, 0.71 |

다음 토큰은 모든 형태에서 `eager`와 일치했다. flash 어텐션을 끈 빌드라 2,048토큰 형태는 어텐션 비중이 크다. `bench_aten_model.py`가 이 포크에 없는 `torch.nn._moe_routing`을 import하므로 빈 모듈을 끼워 넣는 래퍼(`pytorch-upstream/agent_space/granite/run_bench_aten_model.py`)로 돌렸다.

## `grouped_mm` 커널 선택 기준 (`c966d15`)

`ceil(M/128) * ceil(N/128) < 96`이고 `K >= 512 * 그룹 수`이면 폴백으로 보낸다. 오프셋은 읽지 않는다. 2D×3D에서는 전체 출력의 타일 수, 2D×2D에서는 한 그룹의 타일 수다.

같은 식이 두 경우에 다른 것을 뜻한다. 2D×2D(가중치 그래디언트)에서는 K가 전체 행 수라서 `K / 그룹 수`가 그룹당 평균 행 수다. 2D×3D(순전파)에서는 K가 모든 그룹이 공유하는 내부 차원이라 `K / 그룹 수`에 물리적 의미가 없고, 측정에 맞춘 경험식이다.

| 4090 데이터 (선택된 경로 / 둘 중 빠른 쪽) | 기준 없음: 기하평균, 최악 | 기준 적용: 기하평균, 최악 |
| --- | --- | --- |
| 선택 벤치 660케이스 | 1.265, 11.23 | 1.080, 4.52 |
| 그중 균등 분포 360 | 1.152, 10.90 | 1.062, 4.44 |
| 그중 한 그룹 쏠림 300 | 1.415, 11.23 | 1.101, 4.52 |
| 8/40/128그룹 60케이스 | 1.039, 3.08 | 1.045, 3.13 |

- 660케이스 중 155개가 폴백으로 갔다. 126개는 새 커널이 지던 입력(기하평균 2.59배)이고, 29개는 이기던 입력(1.66배, 최악 4.44배)이다. 선택된 경로의 시간은 항상 새 커널을 쓸 때의 기하평균 0.852배다.
- Granite 모델 전체는 기준 적용 전후 비율이 0.988~1.004로 그대로다. 잰 형태에서는 기준에 걸리는 호출이 없다.
- 남는 한계: 순전파에서 작은 입력이 한 그룹에 쏠리고 `K / 그룹 수`가 512 미만이면 기준이 잡지 못한다(16그룹, K=4,096, 64행에서 4.52배, 8그룹 K=2,048에서 3.0~3.4배). 오프셋을 읽지 않으면 같은 형상의 균등 분포와 쏠림을 구분할 수 없다.
- 상수는 4090(SM 128개) 한 대의 측정으로 정했다. 3080 CSV에서 이 기준이 옮기는 입력은 2개(0.80, 0.81배로 이기던 것)뿐이다. 4090에서 타일 임계값 48, 64, 96은 구분되지 않아, SM 수에 비례시킬 근거는 없다.
- 처음 제안했던 `M*K*N / 그룹 수 >= 2**32` 기준은 효과가 없어 버렸다.
- 0 채우기 수정 뒤에 임계값을 다시 평가했고(`rtx4090/select-criteria-zerofill.txt`) 바꾸지 않았다. `K / 그룹 수`를 1,024로 올리면 균등 분포는 좋아지지만 쏠림의 최악이 2.46배에서 6.55배가 된다.

**측정 오염 주의.** 4090에서 데스크톱 앱(VUNexHub, Flutter 디버그 빌드)이 GPU를 간헐적으로 쓰는 구간이 있었고, 그 구간에서는 `torch.mm` 한 번이 7µs에서 45µs로 뛰어 비율이 새 커널 쪽으로 기울었다. `rtx4090/sm80-grouped-select.csv`는 660케이스 중 69개가, `rtx4090/sm80-grouped-large.csv`는 일부 구간(4·8그룹, 1,024×512)이 오염됐고, `rtx4090/select-criteria.txt`도 그 데이터로 만든 표다. 위 수치는 교란을 감지해 다시 잰 `rtx4090/sm80-grouped-select-{before,after}-quiet.csv`와 `select-criteria-quiet.txt`의 값이다. `bench_grouped_select.py --max-wait`가 케이스 전후로 작은 `mm`을 재서 느리면 기다렸다 다시 잰다. 이름이 `-disturbed.csv`로 끝나는 파일은 교란이 확인돼 다시 잰 실행의 원본이다. 3080은 측정 내내 외부 부하가 있었으므로 같은 이유로 새 커널의 이득이 부풀려졌을 수 있다.

## 쏠림 입력 수정 (`faa449e`)

선택 기준을 넣은 뒤에도 남던 쏠림 입력의 손실을 줄였다. RTX 4090, 성능 코어 고정(`taskset -c 0-15`), 960케이스(기존 660 + 한 그룹에 몰린 300)에서 쟀다. 수치는 "선택된 경로의 시간 / 같은 실행의 폴백 시간"이다. 위 절의 1.080과 4.52는 "둘 중 빠른 쪽 대비"라서 정의가 다르다.

- **지는 원인.** CUTLASS 2.x 커널은 스레드블록 하나가 출력 타일 하나를 맡는다. 128×128 타일 수가 SM 수(4090은 128)보다 적으면 대부분의 SM이 놀고, 시간이 행 수와 무관하게 K에만 비례한다. 한 그룹에 몰리면 타일 수가 최소가 되고 폴백은 `mm` 한 번으로 끝난다(64×4,096 @ 4,096×1,024: cuBLAS 9.5 µs, 커널 110 µs). 타일을 64×64로 줄이면 33 µs가 된다.
- **바꾼 것.**
  1. 128×128 기준 타일 수가 192 미만이면 64×64×32 타일을 쓴다. 형상만 본다.
  2. 폴백 기준을 96타일에서 24타일로 줄였다(`K >= 512*그룹 수`는 그대로).
  3. 2D×2D가 그 폴백 구간에 들 때만 오프셋을 호스트에서 읽어, 어떤 그룹의 행 수가 `1024 × 행 있는 그룹 수` 이상이면 폴백으로 보낸다. 이 구간은 원래 폴백이 동기화하던 곳이라 새로 동기화가 생기는 입력은 없다.

| 960케이스 | 전 (`284c4bf`) | 후 (`faa449e`) |
| --- | --- | --- |
| 최악 손실 | 4.70 | 1.37 |
| 손실 케이스 기하평균 | 1.148 (255개) | 1.043 (115개) |
| 1.25배 초과 / 2배 초과 | 46 / 14 | 1 / 0 |
| 전체 기하평균 | 0.706 | 0.556 |

- **이기던 케이스.** 705개 중 679개가 여전히 이기고, 케이스별 최대 악화는 1.14배다(타일 수 128, K=4,096).
- **남은 손실.** 1.37배는 16그룹, K=4,096, 64행이 한 그룹에 몰린 순전파다. split-K 없이는 cuBLAS와의 격차를 더 못 줄인다.
- **CPU 고정 여부.** 고정하지 않고 재도 결론이 같다(최악 4.57 → 1.45, 전체 기하평균 0.709 → 0.555).
- **Granite 모델 전체.** 0.98~1.00배로 그대로다.
- **확인하지 못한 것.** 상수 192, 24, 1024는 4090 한 대에서만 정했다. 3080(SM 68개)에서는 재지 못했다. 모든 입력에서 오프셋을 읽는 방식은 최악 1.00이 상한이지만 호출마다 5~10 µs의 동기화가 붙어 채택하지 않았다.
- **자료.** `experiments/pytorch_upstream/grouped_mm/rtx4090/skew-before-after2-{pinned,unpinned}.txt`, `sm80-grouped-skew-{before,after2}-*.csv`, `sm80-grouped-tiles-pinned.csv`. `-after-`(2 없음) 파일은 2D×3D에서도 오프셋을 읽던 중간 버전이다.

## 2D×2D의 0 채우기 제거 (`284c4bf`)

이전에는 가중치 그래디언트 경로가 호출마다 출력 전체를 `zero_()`했다. 출력 4,096×1,024, 40그룹, 512행에서 0.730ms 중 0.347ms가 그 비용이었다(`rtx4090/zero-fill-probe.csv`). K가 0보다 큰 그룹은 커널이 출력 전체를 쓰므로, K가 0인 그룹의 출력만 장치 커널이 채우도록 바꿨다. 오프셋을 호스트로 읽지 않는다.

| 출력, 행 수 (가중치 그래디언트, 균등 분포) | 전 (ms) | 후 (ms) | 폴백 (ms) |
| --- | --- | --- | --- |
| 40×4,096×1,024, 512 | 0.732 | 0.387 | 0.363 |
| 40×4,096×1,024, 8,192 | 0.964 | 0.632 | 0.687 |
| 40×2,048×768, 512 | 0.262 | 0.150 | 0.237 |
| 40×1,024×512, 512 | 0.056 | 0.036 | 0.156 |

- 선택 벤치에서 커널로 가는 가중치 그래디언트 226케이스 중 균등 분포 120개는 시간이 기하평균 0.79배가 됐고, 폴백보다 1.25배 넘게 느린 것이 9개에서 0개가 됐다. 한 그룹 쏠림 106개는 0.97배로 거의 그대로다.
- 채우기 커널 자체는 빈 그룹이 없을 때 0.003~0.014ms다(전체 memset은 0.34~3.33ms). 거의 모든 그룹이 비어 있을 때만 memset보다 약 8% 느리다.
- 순전파와 폴백 경로는 0.96~1.07배로 그대로고, Granite 모델 전체는 0.97~1.02배다.
- 추가한 테스트 `test_grouped_gemm_bf16_2d_2d_empty_groups`는 수정 전 코드에서도 통과하는 회귀 방지용이다.

## 결정한 것

- **`mat2` 복사 임계값은 2²³으로 둔다.** 3080에 맞춘 값이고 두 GPU 모두에서 손해가 없다. 4090에서는 2²⁰ 근처가 맞아 이득을 일부 놓친다(위 `sampled_addmm` 절).
- **`3c061fa`의 배치 `mat1` 동작 변화는 받아들인다.** 드문 레이아웃이고 2차원 입력과 동작이 같아진다.
- **본체에는 내지 않는다.** 결과물을 포크에만 두기로 한 사용자 결정이고 두 패치 모두에 적용된다. 기술적 이유가 있는 것은 `grouped_mm`뿐이다: 쏠림 입력 수정(`faa449e`)까지 넣어도 폴백보다 최대 1.37배 느린 입력이 남고 상수를 4090 한 대에서만 정했으며, 메인테이너가 계획이 없다고 답한 영역이다. `sampled_addmm` 패치에는 그런 이유가 없다. 두 GPU 모두에서 이전 경로보다 빠르고(0.27~0.95배) 임시 메모리가 줄며, 방침이 바뀌면 그대로 낼 수 있는 상태다.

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
   - 다른 GPU에서 선택 기준을 확인하려면 외부 부하가 없을 때 `5ab731e` 빌드와 `c966d15` 빌드에서 각각 `python bench_grouped_select.py rtx3080/sm80-grouped-select-{before,after}-quiet.csv --kn 512,256 1024,512 2048,768 4096,1024 2048,256 256,1024 --max-wait 120`을 돌리고 `python analyze_select_after.py --select <before> <after>`로 비교한다.
   - `bench_grouped_select.py`는 같은 빌드에서 폴백을 타게 하려고 K의 마지막 4개를 뺀 뷰를 넘긴다. K−4가 cuBLAS 선택을 바꾸는 경우가 있어 케이스별 루프 시간으로 보정한다.
   - 3080의 `patched-*.csv`는 `mat2` 복사 커밋 전에 잰 것이다. 4090의 같은 이름 파일은 복사 커밋이 들어간 빌드에서 쟀다.
   - 변경 전 대조군은 해당 커밋을 빌드해야 나온다: `layout-before.csv`는 `e1955ea`, `baseline-*.csv`는 기준 커밋, `batched-layout-before.csv`는 `1aea6f1`.

## 본체와의 관계 (참고)

본체에 내지 않기로 했으므로 아래는 나중에 방침이 바뀔 때를 위한 기록이다.

- 닫힌 이슈 pytorch/pytorch#186620에서 메인테이너가 Ampere용 융합 `grouped_mm` 경로는 계획이 없다고 답했다. 열린 PR #191718은 Inductor의 Triton 템플릿을 Hopper 이전에 켜는 쪽이다. `grouped-mm-sm8x`를 제안한다면 이 맥락을 먼저 언급해야 한다.
- 열린 PR #207644가 `test_sparse_csr.py`의 `sampled_addmm` 스킵 가드를 고치고 있다. 3080에서 확인했을 때 텍스트 충돌은 없었다. `3c061fa`이 같은 파일에 테스트를 추가했으므로 다시 확인해야 한다.
- 세 패치는 SM86(3080)과 SM89(4090)에서 확인했다. SM80 실기와 ROCm에서는 확인하지 못했다. 1,024그룹 이상 테스트가 ROCm에서 폴백으로 가는지도 확인하지 못했다.
- `mat2` 열 우선 복사는 BF16 전용이 아니다. PR 설명에 아래 문장을 넣는다.

  > The column-major copy is not specific to bfloat16: it applies to every dtype sampled_addmm accepts on CUDA (float16, bfloat16, float32, float64, complex64, complex128). For a row-major mat2 above the threshold (nnz * mat1.shape[-1] >= 2**23 and nnz >= mat2.shape[-1]) the call now allocates a temporary of the size of mat2 that it did not allocate before, so a call that previously fit in GPU memory with little headroom can now raise an out-of-memory error. The speedup was measured for float32, float16 and bfloat16 only; float64 and the complex dtypes take the same copy without a measurement.

- PyTorch의 AI 정책상 이슈·PR의 모든 내용은 사람이 검토하고 승인해야 하며, AI가 쓴 부분은 표시해야 한다.
