# 미기록 출력을 작업 공간으로 재사용하는 MoE 프리필

토큰 순서대로 최종 출력을 완성하면서, 현재 묶음 뒤의 미기록 출력에 FC1·SwiGLU 활성값과 FC2 열 패널을 임시로 배치한다. 각 묶음에서 두 버퍼의 배치를 함께 고려하고, 주어진 레이어 예산에 들어가는 가장 큰 다음 토큰 묶음을 선택한다. RTX 4090의 실제 FP16 체크포인트에서 고정 분할과 비교했다. [스케줄과 실행 코드](../../../../experiments/compact_moe_route/workspace_output.py) · [이전 전문가 작업 공간 실험](../workspace/README.ko.md) · [가변 FC2 패널과 토큰 묶음 공동 계획](panel-schedules/README.ko.md) · [실측 묶음 비용 대조](profiled-schedules/README.ko.md) · [정규화 입력을 반환 버퍼로 사용](input-donation/README.ko.md) · [전체 모델 피크 상한의 레이어별 MoE 일정](model-budget/README.ko.md) · [디코드와 동시 요청 서빙](serving/README.ko.md)

## 스케줄

다음 묶음이 `[s, s+n)`이면 임시로 쓸 수 있는 출력은 `out[s+n:]`이다. 완성된 행과 현재 병합 대상 행은 두 임시 버퍼의 범위 밖이다. top-k를 `K`, 은닉 폭을 `H`, 중간 폭을 `F`, FC2 열 폭을 `C`라 할 때 두 버퍼는 각각 16 B 정렬한 `2nKF` B와 `2nKC` B를 사용한다. 패널은 FC2와 병합이 끝날 때마다 다음 열 묶음에 재사용된다.

할당에는 최종 출력, 재사용하는 라우팅 배열 두 개(UInt16)와 오프셋(Int32), 전체 묶음에 걸쳐 필요한 최대 외부 임시 공간이 들어간다. 활성값과 패널 각각을 미기록 출력 또는 외부에 두는 네 배치를 검사하고, 가능한 배치 중 외부 요구량이 가장 작은 것을 사용한다. 묶음이 길어질수록 임시 공간 요구는 증가하고 가용 출력은 감소하므로 이분 탐색으로 가능한 최대 길이를 구한다. 계획은 텐서 형상과 예산에서 계산한다. 각 커널을 같은 CUDA 스트림에 제출해 다음 묶음이 앞 묶음의 임시 공간 사용이 끝난 뒤 쓰도록 한다.

고정 분할도 같은 라우팅·FC1·FC2·병합 커널을 사용하고, 외부 공간에 두 버퍼가 모두 들어가는 최대 고정 길이를 사용한다. 배치 효과만 측정하는 `same_chunks_external`은 재사용 경로의 토큰 경계·커널·타일을 그대로 두고 두 버퍼를 외부에 배치한다. 이 대조군의 피크는 원래 예산을 넘을 수 있다.

## 레이어 검증

2,048토큰 WikiText-2 프리필에서 Granite 3.0 1B A400M Instruct의 레이어 0·12·23, OLMoE-1B-7B-0924-Instruct의 레이어 0·8·15를 측정했다. 실제 은닉 입력, top-k ID와 가중치, 전문가 체크포인트 가중치를 사용했다. [입력과 체크포인트 해시](../README.ko.md#재현) · [Granite 해시](../granite.json) · [OLMoE 해시](../olmoe.json)

첫 입력 구간에서 FC2 열 폭 128·256·512·H와 GEMM M 타일 16·32·64를 탐색했다. 각 정책에서 세 레이어의 실측 추가 피크가 예산에 든 후보 중 GPU 지연 중앙값이 가장 낮은 설정을 선택했다. 3,072번째 토큰부터 시작하는 별도 구간에서 두 프로세스로 검증했다. 프로세스당 3개 레이어를 측정했으며, 각 레이어에서는 실행 순서를 섞어 3회 CUDA Graph 재실행씩 5묶음의 GPU 이벤트 시간 중앙값을 기록했다. 추가 피크는 그래프 밖 단일 호출에서 `torch.cuda.max_memory_allocated()`의 증가분이며, 캐시를 비우기 전과 후의 값 모두를 확인했다. 활성 입력과 모델 가중치, allocator의 예약 메모리는 이 증가분의 범위 밖이다.

| 모델·예산 | 선택된 고정 분할 → 재사용 열 폭/M 타일 | 묶음 수 | GPU 지연 중앙값 | 쌍별 지연 감소 | 개선 쌍 |
|---|---|---:|---:|---:|---:|
| Granite 4.5 MiB | 256/32 → 128/16 | 50 → 15 | 9.192 → 2.933 ms | 68.33% | 6/6 |
| Granite 6 MiB | 128/16 → 128/16 | 11 → 8 | 2.061 → 1.697 ms | 16.70% | 6/6 |
| OLMoE 8.5 MiB | 128/32 → 256/16 | 76 → 19 | 93.899 → 26.008 ms | 72.88% | 6/6 |

| 모델·예산 | 동일 열 폭·M 타일에서 묶음 수 | 동일 타일에서 쌍별 지연 감소 | 동일 묶음·타일에서 외부 전용 → 출력 재사용 추가 피크 | 피크 감소 |
|---|---:|---:|---:|---:|
| Granite 4.5 MiB | 42 → 15 | 65.77% | 8,274,432 → 4,717,056 B | 42.99% |
| Granite 6 MiB | 11 → 8 | 16.70% | 8,399,360 → 6,289,920 B | 25.11% |
| OLMoE 8.5 MiB | 86 → 19 | 74.43% | 15,389,184 → 8,909,312 B | 42.11% |

쌍별 감소는 같은 레이어와 프로세스에서 측정한 감소율의 중앙값이다. 동일 묶음에서 배치만 바꾼 경우 쌍별 지연 변화 중앙값은 각각 −0.15%, +0.13%, −0.02%였다. 엄격한 예산에서의 이득은 더 큰 묶음을 처리할 수 있을 때 나타났다. Granite의 여유 있는 6 MiB 조건에서는 차이가 작아졌다. OLMoE의 10 MiB 탐색은 72개 레이어·설정의 예상 피크가 예산에 들었지만 PyTorch 할당 피크는 모두 10,502,656 B로 상한을 16,896 B 넘겼다. 따라서 10 MiB에서는 승자를 선택하지 않았다. 스케줄은 512 B 단위의 텐서 할당을 추정하며 실제 allocator 동작은 별도로 측정해야 한다.

레이어의 개발·검증 CSV 354행 전부에서 같은 M 타일로 실행한 프로젝트의 무제한 Int32 전문가 경로와 FP16 전문가 출력이 비트 단위로 일치했다. 별도 검사는 작은 형상에서 네 배치의 전수 검사로 최대 묶음을 확인하고, 라우팅 ID·은닉 입력·라우팅 가중치를 바꿔 홀수 너비의 FC2 패널을 포함하는 CUDA Graph를 다시 실행했다. [검사 코드](../../../../experiments/compact_moe_route/check_output_workspace.py)

- Granite 개발 [기본](granite-development.csv) · [추가 타일](granite-development-extra.csv). 검증 4.5 MiB [101](granite-validation-tight-101.csv) · [157](granite-validation-tight-157.csv), 6 MiB [101](granite-validation-loose-101.csv) · [157](granite-validation-loose-157.csv).
- OLMoE 개발 [기본](olmoe-development.csv) · [추가 타일](olmoe-development-extra.csv). 검증 8.5 MiB [101](olmoe-validation-tight-101.csv) · [157](olmoe-validation-tight-157.csv).

## 전체 모델 프리필

2,048토큰, 배치 1, FP16에서 모든 전문가 레이어에 선택한 일정과 타일을 적용했다. SDPA와 KV 캐시를 사용했고 마지막 위치의 FP16 로짓이 무제한 프로젝트 경로와 비트 단위로 일치하는지 비교했다. 두 WikiText 구간의 각 4회 타이밍은 실행 순서를 섞은 동기화 wall time이며, 피크는 각 구간에서 allocator 캐시를 비운 별도 반복이다. 실제 전체 피크에는 가중치, attention 및 KV 캐시도 포함된다. 레이어 예산은 전문가 호출의 스케줄을 정할 때만 사용한다.

| 모델 | 정책 | 동기화 지연 중앙값 | 처리량 중앙값 (tok/s) | 전체 할당 피크 (B) | 상주량 위 추가 피크 |
|---|---|---:|---:|---:|---:|
| Granite | 무제한 | 26.182 ms | 78,222 | 2,846,688,768 | 161.05 MiB |
| Granite | 고정 분할, 4.5 MiB | 260.882 ms | 7,851 | 2,808,398,848 | 124.53 MiB |
| Granite | 출력 재사용, 4.5 MiB | 142.631 ms | 14,359 | 2,808,398,848 | 124.53 MiB |
| OLMoE | 무제한 | 58.358 ms | 35,094 | 14,251,161,088 | 385.55 MiB |
| OLMoE | 고정 분할, 8.5 MiB | 1,540.549 ms | 1,329 | 14,183,494,656 | 321.02 MiB |
| OLMoE | 출력 재사용, 8.5 MiB | 436.633 ms | 4,691 | 14,183,494,656 | 321.02 MiB |

같은 예산의 고정 분할보다 두 모델 모두 8쌍 중 8쌍에서 전체 지연이 낮았다. 쌍별 지연 감소 중앙값은 Granite 45.06%, OLMoE 71.77%였다. 두 예산 경로의 전체 모델 피크는 모델별로 같았다. 무제한 실행과 비교한 출력 재사용의 피크 절감은 Granite 36.52 MiB, OLMoE 64.53 MiB였고, 무제한 실행의 처리량이 더 높았다. 두 모델의 두 구간에서 세 경로의 타이밍·피크 60행 전부가 마지막 위치 로짓의 비트 일치 검사를 통과했다. [Granite 전체 모델 CSV](granite-model.csv) · [OLMoE 전체 모델 CSV](olmoe-model.csv)

RTX 4090, driver 560.28.03, PyTorch 2.14.1+cu126, Triton 3.8.0, Transformers 5.20.2를 사용했다. 공유 GPU에서 클록을 고정하지 않았다. 범위는 위 두 체크포인트의 단일 GPU 프리필과 프로젝트 고정 분할 대조군이다.

## FC1 작업 공간을 라우팅 준비에 먼저 사용

같은 토큰 묶음·패널·FP16 전문가 커널에서 타일 정렬의 Int32 히스토그램을 둘 위치만 바꿨다. 별도 할당 대조는 준비할 때 히스토그램을 새로 할당한다. 작업 공간 재사용은 FC1이 쓰기 전의 활성값 버퍼 앞부분을 4바이트 정렬된 Int32 뷰로 쓴다. 히스토그램의 마지막 읽기가 끝난 뒤 같은 CUDA 스트림에서 FC1이 그 영역을 덮어쓴다. 두 경로는 최종 mixed 인덱스와 Int32 오프셋을 같은 전용 버퍼에 기록한다. 짧은 묶음은 기존 단일 CTA 정렬을 사용한다.

| 모델과 예산 | 기존 / 별도 히스토그램 / FC1 재사용 레이어 추가 피크 | 타일 정렬을 사용한 묶음 |
| --- | ---: | ---: |
| Granite 4.5 MiB | 4,717,056 / 4,718,592 / 4,717,056 B | 9/15 |
| OLMoE 8.5 MiB | 8,909,312 / 8,912,384 / 8,909,312 B | 10/19 |

실제 체크포인트 레이어 세 곳에서 두 타일 정렬 경로의 FP16 결과가 기준과 비트 일치했다. 고정한 전체 모델 프리필의 두 입력에서는 재사용 타일 경로가 Granite에서 2.73–4.49% 느렸고 OLMoE에서 0.52–0.85% 빨랐다. 세 경로의 전체 모델 추가 할당과 예약 피크는 같았다. 이 비교에서 재사용으로 절약한 메모리는 히스토그램용 요청 1,536 B와 3,072 B였다. [레이어 원본 18개](route-lend-layer.csv) · [전체 모델 원본 140개](route-lend-model.csv)

레이어 재현에는 `bench_output_workspace --route-ablation --split validation --candidates reuse:128:16` 또는 OLMoE의 `reuse:256:16`을 사용한다. 전체 모델은 `bench_output_workspace_model --route-ablation`과 같은 타일의 `fixed`·`reuse` 후보를 사용한다.

## 예산을 유지한 두 FC2 패널의 교차 실행

고정 폭 일정에서 기존 미기록 출력·외부 공간에 두 번째 패널이 들어가는 묶음에 한해, 다음 FC2를 실행하면서 앞 패널을 병합했다. 같은 두 주소를 직렬로 사용하는 대조와, 기존 폭 확대·적응형 일정도 측정했다. RTX 4090의 고정 폭에서 Granite 7/15, OLMoE 6/19 묶음에 두 번째 패널이 들어갔다. 선택한 폭 확대와 적응형 일정에는 같은 크기의 패널이 더 들어가는 묶음이 없었다. 출력 열 단위의 투영·병합 중첩에는 cuDNN의 별도 SM100 구현이 있다. [cuDNN 동기화 규약](https://docs.nvidia.com/cudnn/latest/operations/MoeGroupedMatmul/streaming_signal_contract)

동일 패널과 토큰 묶음에서 두 스트림은 Granite 세 레이어 중 한 곳에서 1.2% 빨랐고 한 곳에서 19.0% 느렸다. OLMoE는 0.2–2.7% 빨랐다. 폭 확대는 Granite 세 레이어에서, OLMoE에서는 세 레이어 중 두 곳에서 이 교차 실행보다 빨랐다. 모든 비교가 예산 이내였고 FP16 출력은 비트 일치했다. 재현은 `9def53c`에 `git apply --unidiff-zero`로 패치를 적용한 뒤 `bench_output_workspace --panel-ablation --split validation`과 원본의 일정·타일·예산을 사용한다. [레이어 원본 30개](panel-overlap.csv) · [실험 패치](panel-overlap.patch)

## 미기록 출력과 외부 공간에 하나의 FC2 패널 배치

FC1의 묶음과 위치를 고정한 뒤, 미기록 출력과 외부 공간에서 각각 열 타일을 몇 개 담을 수 있는지 계산한다. 두 영역을 합쳐 FC2·병합 호출을 줄일 수 있을 때만 한 논리 패널을 나눠 쓴다. 한 FC2가 두 주소에 FP16으로 쓰고 한 병합이 읽는다. 연속 대조는 두 공간 중 한 곳에서 가능한 가장 넓은 열 타일 배치를 선택한다. 같은 논리 폭을 별도의 연속 외부 패널로 실행하는 대조에서는 외부 arena만 필요한 만큼 늘린다. 주소를 나누는 커널은 앞서 정규화 입력 일부를 재사용한 구현에서 가져왔다. [정규화 버퍼 대조](serving/README.ko.md#fc1이-읽은-정규화-버퍼에-fc2-패널의-앞-열-배치)

| 모델 · FC2 열 타일 · 레이어 예산 | 레이어당 연속 → 분리 FC2·병합 호출 수 | 연속·분리의 레이어 추가 피크 | 같은 폭의 연속 외부 피크 |
| --- | ---: | ---: | ---: |
| Granite · 64 · 4.5 MiB | 80→73 | 4,717,056 B | 5,258,752 B |
| OLMoE · 128 · 8.5 MiB · 초기 256열 | 106→98 | 8,905,216 B | 10,502,656 B |
| OLMoE · 128 · 8.5 MiB · 초기 128열 | 131→129 | 8,905,216 B | 10,502,656 B |

2,048토큰 실제 모델 프리필에서 연속 폭 대비 전체 CUDA 지연의 쌍별 감소 중앙값은 Granite 8.45%·10.39%, OLMoE −0.24%·1.32%였다. 각 모델에서 세 경로의 전체 할당·예약 피크는 같았다. 이 측정은 PyTorch eager 실행이라 GPU 커널 사이의 제출 공백을 포함한다. 두 모델의 마지막 로짓은 모두 비트 일치했고, 별도 CUDA Graph 검사는 바뀐 입력과 짧은 마지막 패널 및 외부 공간의 보호 구간을 검증했다. [레이어 72개](panel-width-split-layer.csv) · [전체 모델 168개](panel-width-split-model.csv)

Nsight의 전체 프리필 병합 시간은 Granite 2.685–2.687→2.551–2.554 ms, OLMoE 2.410–2.415→2.336–2.344 ms였다. FC2 커널 시간 합은 Granite에서 늘고 OLMoE에서 줄었다. Nsight 결과만으로 Granite의 전체 eager 지연 감소가 커널 실행 시간만큼 빨라졌다고 해석할 수 없다. [단계별 Nsight 집계](panel-width-split-nsight.csv) · [프로파일 실행 원본 36개](panel-width-split-profile.csv)

레이어 재현은 `bench_output_workspace --split-panel-ablation --fc2-block-n 64|128`에 원본의 적응형 후보를 준다. 전체 모델은 Granite `--split-panel-base adaptive16 --fc2-block-n 64`, OLMoE `--split-panel-base adaptive32 --fc2-block-n 128`을 사용한다.

별도 두 입력에서 CUDA Graph를 같은 프로세스에 캡처하고 무작위 순서로 각각 12쌍을 재생했다. 연속 폭 대비 분리 패널의 쌍별 지연 감소는 Granite −3.54%·+2.41%, OLMoE −0.07%·−0.42%였다. 같은 연속 경로를 다시 캡처한 A/A 차이는 Granite +0.46%·−1.95%, OLMoE +0.61%·−1.00%였다. Eager에서 관측한 Granite 개선은 이 Graph 반복에서 재현되지 않았다. 두 입력 A→B→A의 전체 최종 위치 로짓·토큰·KV는 무제한 실행과 비트 일치했다. 재현에는 `bench_split_panel_graph`와 원본의 적응형 후보·열 타일·예산을 사용한다. [교차 재생 192개](panel-width-split-graph.csv)

Granite의 eager Nsight 기록에서 첫 커널 시작부터 마지막 종료까지 커널이 실행 중인 시간을 합집합으로 계산했다. 연속→분리 시 활성 시간은 두 입력에서 77.076→76.309 ms, 79.327→78.030 ms였고, 그 사이 커널이 기록되지 않은 시간은 57.518→45.019 ms, 56.870→43.525 ms였다. Eager 감소의 대부분이 GPU 커널 밖에 있었다. [커널 활성 구간과 공백](panel-width-split-nsight.csv)

## 지난 묶음의 정규화 입력까지 FC2에 사용

병합 결과를 원래 잔차에 직접 합쳐 기록한다. 현재 FC1이 끝나면 현재와 이전 묶음의 RMSNorm 출력이 모두 죽으므로, 누적된 앞부분을 연속 FC2 패널로 사용한다. 대조는 현재 묶음의 죽은 행만 사용하거나 동일한 논리 폭을 별도의 연속 외부 공간에서 실행한다. 두 모델에서 토큰 512개씩 네 묶음과 FC1 타일을 고정했다. Granite는 배정 게이트를 FP32로 순서대로 누적한 값을 FP16으로 반올림한 뒤 원래 잔차 배율을 적용한다. OLMoE에서는 잔차 배율이 없다.

| 모델 · 레이어 예산 | 현재 행 → 누적 행의 패널 열 폭 | 레이어당 병합 호출 | Nsight 전체 병합 시간 | 누적 행 / 동일 폭 외부의 계산상 레이어 피크 |
| --- | --- | ---: | ---: | ---: |
| Granite · 4.5 MiB | 128씩 → 128·256·384·512 | 32→17 | 1.255→0.791 ms | 4,211,200 / 8,405,504 B |
| OLMoE · 8.5 MiB | 256씩 → 256·512·768·1,024 | 32→17 | 1.037→0.805 ms | 8,405,504 / 16,794,112 B |

현재 묶음과 누적 묶음의 eager 전체 피크는 각 모델에서 같다. 같은 폭을 외부에 두는 대조의 eager 할당 피크는 각각 4 MiB와 8 MiB 높았다. 256·320·384·416·448·456/480토큰의 외부 묶음도 같은 예산에서 비교했다. 누적 경로의 전체 CUDA Graph 지연은 이 외부 후보보다 낮았고, 현재 묶음만 재사용하는 경로 대비 차이는 작거나 입력에 따라 바뀌었다. Nsight에서 OLMoE FC1 시간도 프로파일 사이 달랐다. 표의 호출 감소는 512토큰으로 고정한 일정에서의 결과다. 한 번에 처리하는 레이어에는 다시 빌릴 이전 묶음이 없다. [모델 원본 48개](retired-norm-model.csv) · [단계별 Nsight](retired-norm-nsight.csv)

별도 두 입력과 재생 주소 A→B→A에서 무제한 기준과 전체 마지막 위치 로짓·토큰·KV가 비트 일치했다. 짧은 마지막 열 패널, 패딩이 있는 잔차 행 stride, 인접 보호 영역은 별도 Graph 검사를 통과했다. 재현에는 `bench_retired_norm_model --budget 4.5|8.5`을 사용한다. Nsight 실행의 오프셋과 외부 묶음은 원본에 기록했다.

##### 실제 native 예약 상한

한 정책을 별도 프로세스에서 캡처하고 같은 상한을 재생에도 적용했다. 기본 할당기의 Granite는 2,732 MiB에서 현재 행, 누적 행, 같은 폭의 연속 외부가 모두 완료했다. 2,730 MiB에서는 누적 행과 같은 폭 외부가 모두 캡처에 실패했다. OLMoE는 13,726 MiB에서 누적 행과 현재 행은 완료했고 같은 폭 외부는 캡처에 실패했다. 외부 경로는 13,730 MiB에서 완료했다. 13,726 MiB에서 확장 세그먼트와 12 MiB 큰 세그먼트를 함께 적용하면 OLMoE 두 경로 모두 13,596 MiB에서 완료했다. 같은 입력의 성공 실행은 로짓·KV가 정확히 일치했다. [기본 할당기 시도와 실패 단계](retired-norm-caps.csv) · [성공 재생 원본](retired-norm-cap-replays.csv) · [대안 할당기와 3B 시도](retired-norm-cap-allocator.csv)

##### 실제 Granite 3.1 3B A800M Instruct

동일한 4.5 MiB 레이어 예산과 512토큰 묶음에서 공개 체크포인트의 전체 2,048토큰 프리필을 FP16으로 실행했다. 현재 행의 128열 패널 네 묶음 대신 누적 행에 128·384·512·768열 패널을 배치했다. 레이어당 병합 호출이 48→21회, Nsight 합계가 2.473→1.373 ms로 감소했다. 두 일반 실행과 독립 프로파일의 두 입력에서 전체 CUDA Graph 중앙값은 현재 행 대비 4.36–7.76% 낮았다. 두 경로의 eager 전체 피크는 6,806,114,816 B로 같았고, 같은 폭의 외부 경로는 6 MiB 더 높았다. A→B→A의 마지막 위치 로짓·토큰·유효 KV는 비트 일치했다. [핀 고정 모델](https://huggingface.co/ibm-granite/granite-3.1-3b-a800m-instruct/tree/a02780686e08a03fe0d2679a293b5c74a90efa89) · [3B 모델 원본](retired-norm-granite31.csv) · [3B Nsight](retired-norm-granite31-nsight.csv)

별도 Graph 캡처에서 기본 할당기의 6,532 MiB 상한은 현재 행·누적 행·456토큰 외부 묶음이 충족했다. 같은 폭의 연속 외부는 이 상한에서 실패하고 6,542 MiB에서 완료했다. 누적 행은 기본 할당기 6,532 MiB에서 현재 행 대비 두 입력 각각 5.34%·6.55% 빨랐다. 같은 6,532 MiB에서 확장 세그먼트와 12 MiB 큰 세그먼트를 함께 사용하자 같은 폭의 연속 외부는 6,526 MiB에서 완료하고 누적 행은 캡처에 실패했다. 성공한 실행의 로짓과 KV는 비트 일치했다. [3B 상한 9개 원본](retired-norm-granite31-cap.csv)

## Nsight Systems 병합 커널 측정

RTX 4090에서 같은 2,048토큰 프리필을 Nsight Systems 2024.4.2로 재실행했다. 모델당 독립 캡처 2회에 WikiText 구간 2개와 구간당 무작위 순서 반복 4회를 넣었다. 각 요청을 동기화된 NVTX 범위로 표시하고, 모든 전문가 레이어에서 실행된 `_combine_kernel`의 GPU 실행 시간을 더했다. 이 합계에는 CPU 런치 시간, 커널 사이의 대기 시간, FC2가 포함되지 않는다. 각 요청의 병합 호출 수가 레이어 수 × 토큰 묶음 수 × FC2 패널 수와 일치하는지 확인했다. 모든 정책에서 마지막 FP16 로짓은 무제한 경로와 비트 단위로 일치했다.

| 모델·예산 | 정책 | 전체 모델 병합 호출 수 | 요청별 병합 GPU 시간 합계 중앙값 | 개별 병합 호출 중앙값 |
|---|---|---:|---:|---:|
| Granite 4.5 MiB | 선택된 고정 분할, 256열/M32 | 4,800 | 6.465 ms | 1.312 µs |
| Granite 4.5 MiB | 동일 타일 고정 분할, 128열/M16 | 8,064 | 10.631 ms | 1.312 µs |
| Granite 4.5 MiB | 출력 재사용, 128열/M16 | 2,880 | 3.898 ms | 1.312 µs |
| Granite | 동일 묶음·외부 전용, 128열/M16 | 2,880 | 3.907 ms | 1.312 µs |
| Granite | 무제한 | 24 | 0.272 ms | 11.288 µs |
| OLMoE 8.5 MiB | 선택된 고정 분할, 128열/M32 | 19,456 | 23.737 ms | 1.184 µs |
| OLMoE 8.5 MiB | 동일 타일 고정 분할, 256열/M16 | 11,008 | 13.691 ms | 1.184 µs |
| OLMoE 8.5 MiB | 출력 재사용, 256열/M16 | 2,432 | 3.221 ms | 1.217 µs |
| OLMoE | 동일 묶음·외부 전용, 256열/M16 | 2,432 | 3.219 ms | 1.217 µs |
| OLMoE | 무제한 | 16 | 1.113 ms | 69.824 µs |

선택된 고정 분할 대비 쌍별 병합 시간 합계 감소율의 중앙값은 Granite 39.63%(범위 39.42–39.88%), OLMoE 86.44%(85.43–86.66%)였다. 열 폭과 M 타일을 맞춘 고정 분할 대비 감소율은 Granite 63.28%(63.15–63.44%), OLMoE 76.52%(74.75–76.55%)였다. 두 비교에서 모델당 16쌍 모두 개선됐다. 개별 호출 시간 열은 요청별 호출 중앙값을 다시 중앙값으로 집계한 값이다.

같은 묶음·타일의 외부 전용 경로 대비 쌍별 감소율 중앙값은 Granite +0.23%, OLMoE −0.03%였다. 예산 안에서 더 큰 토큰 묶음을 처리하면서 병합 호출 수가 줄었고, 개별 호출 중앙값은 Granite에서 같고 OLMoE에서 소폭 늘었다. 무제한 경로의 병합 GPU 시간 합계가 가장 낮았다. [요청별 Nsight 집계 CSV](combine-nsight.csv) · [SQLite 집계 코드](../../../../experiments/compact_moe_route/summarize_output_workspace_trace.py)

## 논문 기여의 실측 범위

vLLM의 Triton MoE는 수명이 겹치지 않는 전문가 중간 버퍼를 같은 작업 공간에 둔다. Pex는 입력과 출력의 일부만 실체화하는 실행을 계획하고, vMCU는 텐서 구간의 수명과 커널 타일을 함께 관리한다. 이 구현에서는 **앞쪽 토큰 출력을 완성할 때마다 줄어드는 미기록 출력 공간에 FC1과 FC2를 어떻게 배치할지, 그리고 다음에 몇 토큰을 실행할지를 함께 선택**한다. 같은 타일의 고정 분할과 같은 묶음의 외부 공간을 모두 비교해 묶음 크기의 효과와 배치의 피크 효과를 확인했다. [vLLM Triton 전문가 작업 공간](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/fused_moe/experts/triton_moe.py#L849-L855) · [Pex](https://arxiv.org/abs/2211.17246) · [vMCU](https://arxiv.org/abs/2406.06542)

| 검증한 방법 | 효과와 조건 |
| --- | --- |
| 미기록 출력에 FC1·FC2를 배치하고 토큰 묶음을 선택 | 같은 묶음과 타일에서 레이어 추가 피크가 Granite 4.5 MiB 조건 43.0%, OLMoE 8.5 MiB 조건 42.1% 감소했다. 같은 타일의 고정 분할 대비 지연 개선은 묶음 수가 줄어드는 엄격한 예산에서 나타났다. |
| 캐시가 있는 프리필의 미기록 KV에 전문가 작업 공간 배치 | RTX 4090에서 실제 native 상한을 유지하고 외부 경로도 패널·scratch를 튜닝했다. 별도 입력의 Granite는 16.2%·18.3%, OLMoE는 약 36%의 append 지연 감소를 보였다. [외부 묶음 경계 대조](serving/kv-suffix-reuse/native-cap-window-frontier.csv) |
| 두 요청을 공동 배치하고 두 KV의 다음 레이어 공간을 함께 사용 | OLMoE 14,111 MiB에서 같은 레이어별 묶음과 패널의 외부 Graph 풀은 반복해서 캡처에 실패했고 임대는 완료됐다. 입력을 바꾼 반복에서 기존 공동 배치 대비 지연의 우열은 갈렸다. Granite의 별도 요청 임대에서는 할당기 세그먼트 조정으로 같은 외부 묶음도 상한에 들어왔다. [공동 배치 반복](serving/kv-suffix-reuse/joint-tight-repeat.csv) · [세그먼트 대조](serving/kv-suffix-reuse/peer-allocator-sensitivity.csv) |

FlashDecoding++Next는 활성값과 KV에 통합 공간을 쓰고 Ostinato는 유휴 프리필 공간을 디코드 전문가 가중치에 빌려준다. LayeredPrefill과 Quilt는 각각 레이어 그룹 단위의 LLM 서빙과 텐서 수명 기반의 추론 스케줄을 다룬다. 여기서 측정한 공동 배치는 각 요청의 유효 접두부를 보존하며, 두 attention이 현재 레이어를 쓴 뒤 다음 레이어의 미기록 KV를 한 전문가 작업 공간으로 사용한다. [FlashDecoding++Next](https://doi.org/10.1109/TC.2025.3585339) · [Ostinato](https://arxiv.org/html/2611.11533v2#S3.SS4) · [LayeredPrefill](https://proceedings.mlsys.org/paper_files/paper/2026/hash/c0f460c6d63599ea870ba9db63dc96a9-Abstract-Conference.html) · [Quilt](https://doi.org/10.1016/j.sysarc.2026.103696)

## 재현

[체크포인트와 WikiText 준비](../README.ko.md#재현) 후 저장소 루트에서 실행한다. 개발 CSV에는 `--samples 3 --replays 2`, 검증 CSV에는 `--samples 5 --replays 3`을 사용한다. [레이어 벤치마크](../../../../experiments/compact_moe_route/bench_output_workspace.py) · [전체 모델 벤치마크](../../../../experiments/compact_moe_route/bench_output_workspace_model.py)

```bash
export PYTHONPATH=.
corpus=results/local/granite-input/wikitext-2-raw-v1/test-00000-of-00001.parquet
out=results/local/output-reuse
mkdir -p "$out"
python -m experiments.compact_moe_route.check_output_workspace

for name in granite olmoe; do
  if [[ $name == granite ]]; then
    model=results/local/granite-input/model
    hidden=1024
    budgets=(4.5 6)
    tight=(fixed:256:32 fixed:128:16 reuse:128:16)
  else
    model=results/local/olmoe-input
    hidden=2048
    budgets=(8.5 10)
    tight=(fixed:128:32 fixed:256:16 reuse:256:16)
  fi
  extra=()
  for policy in fixed reuse; do
    extra+=("$policy:128:16" "$policy:128:32")
    for width in 128 256 512 "$hidden"; do
      extra+=("$policy:$width:64")
    done
  done

  python -m experiments.compact_moe_route.bench_output_workspace \
    "$model" "$corpus" "$out/$name-development.csv" --split development \
    --budgets "${budgets[@]}" --seed 47 --samples 3 --replays 2
  python -m experiments.compact_moe_route.bench_output_workspace \
    "$model" "$corpus" "$out/$name-development-extra.csv" --split development \
    --budgets "${budgets[@]}" --candidates "${extra[@]}" --seed 71 --samples 3 --replays 2

  for seed in 101 157; do
    python -m experiments.compact_moe_route.bench_output_workspace \
      "$model" "$corpus" "$out/$name-validation-tight-$seed.csv" --split validation \
      --budgets "${budgets[0]}" --candidates "${tight[@]}" --seed "$seed" --samples 5 --replays 3 --ablation
    if [[ $name == granite ]]; then
      python -m experiments.compact_moe_route.bench_output_workspace \
        "$model" "$corpus" "$out/$name-validation-loose-$seed.csv" --split validation \
        --budgets 6 --candidates fixed:128:16 reuse:128:16 --seed "$seed" --samples 5 --replays 3 --ablation
    fi
  done

  python -m experiments.compact_moe_route.bench_output_workspace_model \
    "$model" "$corpus" "$out/$name-model.csv" --budget "${budgets[0]}" \
    --candidates "${tight[0]}" "${tight[2]}" --seed 17 --repeats 4
done
```

### Nsight Systems 캡처

위와 같은 체크포인트와 `corpus` 변수를 사용한다. `.nsys-rep`과 SQLite 원본은 `results/local/nsight-output-reuse/`에 저장한다.

```bash
trace=results/local/nsight-output-reuse
mkdir -p "$trace"
for seed in 101 157; do
  for name in granite olmoe; do
    if [[ $name == granite ]]; then
      model=results/local/granite-input/model
      budget=4.5
      candidates=(fixed:256:32 reuse:128:16)
    else
      model=results/local/olmoe-input
      budget=8.5
      candidates=(fixed:128:32 reuse:256:16)
    fi
    nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
      --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite \
      --output="$trace/$name-$seed" \
      python -m experiments.compact_moe_route.bench_output_workspace_model \
      "$model" "$corpus" "$trace/$name-$seed.csv" --budget "$budget" \
      --candidates "${candidates[@]}" --nsight --repeats 4 --seed "$seed"
  done
done
python -m experiments.compact_moe_route.summarize_output_workspace_trace \
  "$trace/combine-nsight.csv" "$trace"/{granite,olmoe}-{101,157}.sqlite
```

[현재 출력 행의 미기록 열에 FC2 슬롯 배치](current-row-bands/README.ko.md)와 [공유 메모리에서 FC2 슬롯 병합](serving/warp-fc2-combine/README.ko.md)을 별도로 측정했다.

[정확한 프리필 RMSNorm의 시간, 추가 할당과 독립 Graph 상한](exact-prefill-rms/README.ko.md)도 비교했다.
