# OLMoE 전문가 작업 공간 일정의 Azure 도착 재생

RTX 4090에서 OLMoE FP16을 사용했다. 두 Azure 도착 구간은 각각 24개 요청이다. 각 구간에서 도착 시각, 출력 쿼터, KV 레이어 페이지, 디코드 경로, 두 CUDA 스트림과 고정 메모리 CPU 토큰 전달을 공유한다. 길이가 정확히 2,048토큰인 요청의 전문가 일정만 바꾼다. 해당 길이의 요청은 오프셋 114688에서 2건, 204800에서 6건이다. 그 밖의 프리필은 기존 KV 페이지 경로를 따른다. [공개 도착 입력 및 정확성 기준](https://github.com/ACORN0415/compact-moe-routing/tree/61fcb82/results/rtx4090/compact-moe-route/output-reuse/serving/decode-linear/weight-sharing/serving/trace-queue) · [실행 원본](raw.csv.gz)

| 일정 | 2,048토큰 묶음 | 전문가 작업 공간 |
|---|---|---:|
| 기존 마지막 FC1 재사용 | 512 / 512 / 512 / 512 | 8.5 MiB |
| 정규화·FC1 재사용 | 536 / 672 / 840 | 8.5 MiB |
| 더 큰 외부 작업 공간 | 712 / 712 / 624 | 11.25 MiB |
| 같은 묶음·패널의 별도 spill | 536 / 672 / 840 | 약 13.15 MiB |

## 첫 교차 반복

같은 방식 독립 재실행 대조를 포함해 두 구간에서 각각 5회씩 실행했고, 아래 표는 구간별 한 반복을 표시한다. CPU 첫 토큰과 완료 시간은 각 요청의 명시된 도착 시각부터 잰 값이다. 기존 요청 간격은 2,048토큰을 받아들이는 라운드에 제출된 기존 요청의 토큰이 CPU에서 관측된 간격 중앙값이다. 스케줄별 입장 라운드 및 기존 요청 구성은 달라질 수 있다. [집계](runs.csv) · [전문가 일정이 적용된 라운드](waves.csv) · [동일 요청·토큰·동시 디코드 폭의 부분 대조](matched_token_gaps.csv)

| 오프셋 | 일정 | 출력 토큰/s | CPU 첫 토큰 p95 | CPU 완료 p95 | 기존 요청 토큰 간격 중앙값 |
|---:|---|---:|---:|---:|---:|
| 114688 | 기존 | 77.63 | 576.74 ms | 1,224.14 ms | 81.05 ms |
| 114688 | 기존 재실행 | 77.92 | 564.59 ms | 1,208.10 ms | 78.27 ms |
| 114688 | 정규화·FC1 재사용 | 78.21 | 546.22 ms | 1,189.87 ms | 60.99 ms |
| 114688 | 더 큰 외부 | 79.28 | 505.07 ms | 1,133.42 ms | 77.01 ms |
| 114688 | 같은 묶음·패널의 별도 spill | 78.30 | 542.34 ms | 1,186.35 ms | 65.50 ms |
| 204800 | 기존 | 121.44 | 389.09 ms | 1,778.57 ms | 131.52 ms |
| 204800 | 기존 재실행 | 119.21 | 424.67 ms | 1,813.51 ms | 133.23 ms |
| 204800 | 정규화·FC1 재사용 | 124.28 | 315.21 ms | 1,652.13 ms | 100.33 ms |
| 204800 | 더 큰 외부 | 124.90 | 306.33 ms | 1,714.16 ms | 113.29 ms |
| 204800 | 같은 묶음·패널의 별도 spill | 124.92 | 307.69 ms | 1,595.86 ms | 97.14 ms |

timed 실행의 native 할당·예약 피크는 같은 오프셋 안에서 다섯 일정 모두 일치했다. 15,360 MiB native allocator 상한에서 예약 피크는 114688에서 14,944 MiB, 204800에서 14,918 MiB였다. 각 시간 실행의 입장·디코드 순서를 독립 프로세스에 재생해 총 240개 요청의 첫 로짓·KV와 모든 디코드 로짓·토큰·최종 KV가 기준과 일치했다. CPU로 전달된 토큰열도 모두 정확했다. 이 표는 구간당 한 반복의 관측이다. [상태](status.csv) · [쌍별 원본](pairs.csv)

## 재현

`c0cb094`에서 [기존 Azure 정확한 RoPE 패치](https://github.com/ACORN0415/compact-moe-routing/blob/61fcb82/results/rtx4090/compact-moe-route/output-reuse/serving/decode-linear/weight-sharing/serving/trace-queue/exact-prefill-norm/exact-rope/experiment.patch)를 먼저 적용하고 [이 실험 패치](experiment.patch)를 적용한다. 그 실험의 네 라이브러리를 `ROUTE_QUEUE_PREFETCH_LIBRARY`, `ROUTE_QUEUE_FUSED_LIBRARY`, `ROUTE_QUEUE_EXACT_ENTRY_LIBRARY`, `ROUTE_QUEUE_NORM_LIBRARY`로 지정한다. `python run_split_expert_queue.py DATA OUT --trace-archive TRACE_DIR`의 `TRACE_DIR`는 공개 도착 트레이스 결과 디렉터리다. 드라이버는 여기서 두 기준 JSON과 실행 입력을 읽고 각 시간 측정 뒤 자체 입장 순서를 검증한다. 이 첫 반복은 `--trials 1`로 재현할 수 있다. `python summarize.py OUT SUMMARY_DIR`이 처리량·지연·메모리·겹친 라운드를 집계한다.
