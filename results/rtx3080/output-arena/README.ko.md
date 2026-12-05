# 최종 출력의 미기록 구간을 활용하는 MoE 작업 공간

RTX 3080에서 Granite 3.0 1B A400M Instruct 실제 FP16 가중치·은닉값과 WikiText-2 실제 top-k 라우팅을 사용했다. 프리필 레이어 0·12·23과 떨어진 두 코퍼스 구간을 사용해 크기별 6개 쌍을 측정했다. 한 레이어의 top-k 이후부터 병합된 텐서가 준비될 때까지의 CUDA Graph 지연과 그래프 밖 단일 호출의 추가 PyTorch 피크 할당량을 기록했다. 피크에는 최종 출력과 임시 데이터가 들어간다. 이미 올라간 모델·입력과 그래프 풀·예약 메모리는 범위 밖이다.

## 실행 정책

토큰을 여러 묶음으로 실행한다. 앞쪽부터 토큰 출력을 확정하고, 아직 출력하지 않은 뒤쪽 구간에 FC1 활성값과 FC2 패널을 둔다. 앞쪽의 완료된 출력은 그대로 보존한다. 다음 묶음은 이전 묶음의 GPU 연산 이후에 같은 CUDA 스트림에서 실행하므로, 이미 소비된 임시 데이터를 덮어쓸 수 있다. 외부 임시 공간은 최초 필요 시에만 할당한다.

남은 토큰 수를 R, 토큰당 출력 원소 수를 H, FC1 임시 원소 수를 A, FC2 패널 임시 원소 수를 P, 외부 임시 공간 한도를 C라 하자. 한 묶음 크기는 미기록 출력의 크기 R×H에서 후보별 동시 요구량을 계산해 선택한다.

| 두 임시 버퍼의 위치 | 실행 가능한 묶음 크기 |
|---|---|
| 둘 다 미기록 출력 | floor(R×H / (H+A+P)) |
| FC1은 미기록 출력, FC2는 외부 | min(floor(R×H / (H+A)), floor(C / P)) |
| FC1은 외부, FC2는 미기록 출력 | min(floor(R×H / (H+P)), floor(C / A)) |
| 둘 다 외부 | min(R, floor(C / (A+P))) |

256열 패널 방식은 이 네 위치 중 가장 큰 실행 단위를 선택한다. 단계 겹침 변형은 FC2를 전체 폭으로 처리하고, 마지막 FC1 읽기가 끝난 후 현재 묶음의 출력 위치에 병합한다. 이때 FC1 임시 버퍼는 해당 묶음이 앞으로 쓸 행과도 겹칠 수 있다. `phasepack`과 `hybridpack`은 타이밍 전 고정된 묶음 경계를 장치에 올리고, 실행마다 두 GPU 커널이 모든 묶음의 라우팅 배열을 새 top-k로 채운다. 묶음 경계는 텐서 모양으로만 정한다.

기존 [vLLM 0.34.0](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/fused_moe/modular_kernel.py#L1112-L1172)은 한 청크의 출력과 workspace13에 같은 스토리지를 활용한다. [Pex](https://arxiv.org/abs/2211.17246)와 [vMCU](https://proceedings.mlsys.org/paper_files/paper/2024/file/d5a655b8b373737b4f2aea8f78e5e754-Paper-Conference.pdf)는 부분 실행과 텐서 아래 단위의 수명 기반 재사용을 다룬다. 이 실험의 설계 범위는 최종 토큰 출력의 **줄어드는 미기록 구간**을 반복 사용하면서 MoE 묶음 크기와 두 버퍼의 위치를 함께 정하는 정책이다.

## 결과

**주소만 바꾼 대조.** 2,048토큰에서 256열 패널과 23개 묶음의 동일 스케줄을 외부 버퍼로 실행했을 때 8,310,784 B, 출력에 빌려 썼을 때 4,392,448 B를 추가 할당했다. **47.1% 감소**이며 쌍별 지연 중앙값 변화는 **+0.22%**였다. 두 경로는 모든 사례에서 비트 단위로 일치했다. 더 간단한 전체 폭 대조에서도 서로 다른 두 실험 구간에서 메모리 절감이 재현됐다. [초기 실험](pilot-summary.txt) · [홀드아웃](validation-summary.txt) · [상한 실험](cap-summary.txt)

**4.5 MiB 상한 (4,718,592 B).** 2,048토큰에서 새 방식은 4,392,448 B와 7.26 ms를 기록했다. 같은 실험에서 상한을 통과한 기존 고정 마이크로배치 중 가장 빠른 방법은 40토큰과 256열 패널을 쓴 경로(4,687,360 B, 15.34 ms)였다. 새 방식은 6쌍 모두 빨랐고 개별 쌍 지연 변화의 중앙값은 **−52.77%**였다. 상한을 통과한 vLLM 16토큰 마이크로배치의 중앙값은 21.29 ms였고, vLLM 20토큰 경로는 4,730,368 B로 상한을 넘었다. 상한 없이 한 번에 실행한 이 프로젝트 경로는 1.11 ms와 50,364,928 B였다. vLLM에는 해당 RTX 3080 크기의 별도 튜닝 파일이 없었으며 기본 `fused_experts`를 썼다. vLLM 비교는 상대 L2 허용치를 통과했고, 프로젝트 변형 간 비교는 FP16 비트 일치가 기준이다. [원본 cap CSV](output-arena-cap.csv)

**별도 프로세스·코퍼스 재실행.** 상한에 더 가까운 고정 청크와 128·256·512열 패널을 추가했다. 새 경로는 **4,392,448 B, 9.59 ms**, 상한 안에서 가장 빠른 측정 고정 경로는 **4,711,936 B, 16.89 ms**(42토큰·256열)였다. 쌍별 개선 중앙값은 **47.68%**였고 6쌍 모두 빨랐다. vLLM 19토큰 경로도 상한을 통과했고 28.82 ms였다. 묶음 라우팅을 한 번에 구성한 `hybridpack`은 같은 23개 묶음에서 추가 피크가 34,304 B 늘었고 쌍별 지연 중앙값도 1.45% 늘어 최종 후보로 선택하지 않았다. [재실행 CSV](output-arena-cap-rerun.csv) · [요약](cap-rerun-summary.txt)

**다른 시도.** FC2의 여러 top-k 슬롯에 batched Tensor Core 연산을 적용해 각 슬롯의 FP16 반올림과 순서 고정 합산을 유지했다. 단일 토큰에서 네 슬롯 병렬화는 두 순차 융합 타일 중 빠른 값에 비해 6쌍 모두 빨랐지만, 4토큰 이상에서 이점이 유지되지 않아 주 방법론으로 선택하지 않았다. [탐색 CSV](parallel-decode.csv)

**재현 범위.** 실제 입력을 바꾼 CUDA Graph 재실행에서 출력이 일치했다. 별도 합성 테스트는 FP16·BF16, 홀수 투영 폭, 토큰 0개 및 차례로 GPU 출력 구간을 재사용할 때의 주소 범위를 검증한다. GPU는 RTX 3080 한 대다. 워크로드는 top-k 8의 Granite 프리필 전문가 단계에 한정한다. 모델 전체 메모리나 처리량은 이 실험의 측정 범위 밖이다.

## 명령

```bash
export PYTHONPATH=.
mkdir -p results/local
python experiments/compact_moe_route/check_arena.py
python experiments/compact_moe_route/bench_arena.py MODEL_DIR WIKITEXT_PARQUET \
  results/local/output-arena-cap.csv --tokens 2048 --windows 65536 69632 --seed 16 \
  --event-batches 5 --replays 5 --modes phase-16 phasepack-16 phaseext-16 \
  hybrid-16-256 hybridext-16-256 fixed-20 fixed-40-256 vllm-16 vllm-20
python experiments/compact_moe_route/bench_arena.py MODEL_DIR WIKITEXT_PARQUET \
  results/local/output-arena-cap-rerun.csv --tokens 2048 --windows 73728 77824 --seed 17 \
  --event-batches 5 --replays 4 --modes hybrid-16-256 hybridpack-16-256 \
  fixed-21 fixed-50-128 fixed-42-256 fixed-31-512 vllm-19
python experiments/compact_moe_route/summarize_arena.py \
  results/local/output-arena-cap.csv --cap-bytes 4718592
```

## RTX 4090에서 올라온 작업 공간 코드와 동일 GPU 비교

원격 `8ab142e`의 `run_workspace`와 `prepare_windows`를 가져와, 현재 출력 공간 재사용 경로와 한 프로세스 안에서 교차 측정했다. GPU는 RTX 3080이고 가중치와 활성값은 실제 Granite FP16 체크포인트를 사용했다. 2,048토큰, WikiText 오프셋 0·3072, 레이어 0·12·23이며 입력을 교체해 그래프를 재실행했다. 각 방법은 4회 재실행을 5묶음으로 측정했다. 14개 경로 × 6개 조합에서 프로젝트 기준과 FP16 출력이 비트 일치했다. 실행 경로는 RTX 4090의 공개 소스에서 가져왔고 공통 GEMM은 현 로컬 작업 트리의 버전을 사용했다. RTX 4090 원본 수치를 아래 표에 섞지 않았다.

| 경로 | 추가 피크 | GPU 지연 중앙값 |
|---|---:|---:|
| 4090 코드 전체 순서 고정 | 48.063 MiB | 1.470 ms |
| 4090 코드 256열 패널, 토큰 분할 없음 | 28.063 MiB | 1.575 ms |
| 4090 코드 128토큰 블록 정렬 | 7.064 MiB | 5.820 ms |
| 4090 코드 32토큰 블록 정렬 + 256열 패널 + M=16 | 4.492 MiB | 19.322 ms |
| 로컬 고정 42토큰 + 256열 패널 | 4.494 MiB | 18.241 ms |
| 로컬 출력 공간 재사용 + 256열 패널 | 4.189 MiB | 8.677 ms |
| 로컬 출력 공간 재사용 + 256열 패널 + M=16 | 4.189 MiB | 7.632 ms |

4.5 MiB 상한 안에서 가장 빠른 테스트 원격 경로와 비교해 출력 공간 재사용은 여섯 쌍 모두 빨랐다. 쌍별 지연 감소율 중앙값은 기본 타일 **55.09%**, 같은 M=16 타일에서 **59.78%**였다. 7.064 MiB가 허용되는 조건에서 원격 128토큰 경로의 중앙값이 더 낮았다. 양방향 비트맵은 이 비교에 포함하지 않았다. 원격 결과에서 확인한 라우팅 준비 절감은 출력 버퍼 배치와 별도의 효과다. [원본 CSV](arena-vs-4090-code.csv)

재현용 임시 트리는 `git archive 8ab142e`를 푼 뒤 현 작업 트리의 `moe_forward.py`, `experiments/claude_grouped_gemm/grouped_gemm.py`, `experiments/compact_moe_route/` 아래의 `bench.py`, `bench_checkpoint.py`, `assignment_order.py`, `output_arena.py`, `compare_4090_workspace.py`를 같은 경로에 덮어써 구성한다. 해당 루트에서 `PYTHONPATH=. python experiments/compact_moe_route/compare_4090_workspace.py MODEL_DIR WIKITEXT_PARQUET OUTPUT_CSV`를 실행한다.
