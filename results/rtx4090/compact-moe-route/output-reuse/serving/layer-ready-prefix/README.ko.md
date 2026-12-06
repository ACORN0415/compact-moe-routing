# 실행 중인 공유 접두부의 레이어별 KV 공개

두 번째 요청이 첫 요청의 앞부분을 공유하고 첫 요청의 하위 레이어 계산이 끝날 때 도착하는 두 요청 프리필을 RTX 4090에서 재생했다. 두 요청은 물리적으로 같은 KV를 사용한다. 첫 요청은 접두부만 기록하고 두 번째 요청은 이후 suffix에만 기록한다. 하위 레이어의 K와 V가 모두 준비되면 후속 요청의 하위 레이어를 시작하고, 상위 레이어를 시작하기 전에는 전체 접두부 완료를 기다린다. 대조는 같은 CUDA Graph 6개, Graph 풀 2개, 스트림·이벤트·입력·전문가 실행을 사용하고 후속 요청의 하위 레이어 시작만 전체 접두부 완료까지 기다린다. 두 방식 모두 첫 요청의 최종 어휘 출력과 후속 프리필을 겹칠 수 있다.

| FP16 체크포인트 · 접두부 + suffix | 첫 요청 GPU TTFT 단축 | 두 번째 GPU TTFT 단축 | 두 요청 완료 단축 | 대조 반복의 완료 차이 절대 중앙값 | 예약 피크 |
|---|---:|---:|---:|---:|---:|
| Granite 3.0 · 2,048 + 512 | −2.38 ms | +1.32 ms | +1.90 ms · 22/32 | 5.10 ms | 2,872 MiB |
| Granite 3.1 · 2,048 + 512 | −8.80 ms | +2.75 ms | +2.92 ms · 24/32 | 3.90 ms | 6,746 MiB |
| OLMoE · 2,048 + 512 | −14.40 ms | +6.31 ms | +4.27 ms · 22/32 | 6.06 ms | 14,044 MiB |

표는 두 WikiText 입력의 블록별 차이 중앙값이다. 세 모델의 합동 완료 차이는 같은 대조를 다시 실행한 A/A 절대 변동보다 작았다. 첫 요청은 측정된 2,048+512토큰 조건에서 기다리는 방식보다 늦어졌다. 512+128토큰의 Granite 3.0에서는 탐색용 여섯 쌍 모두 합동 완료가 빨랐고 중앙값은 3.15 ms였다. 이 짧은 입력의 세 번 반복을 별도 열로 남겼다. 모든 방식의 CUDA Graph 할당·예약 피크는 각 조건에서 같다. [쌍별 요약](paired-summary.csv) · [실행 상태](status.csv)

Nsight Systems로 확인한 상위 생산자와 하위 소비자 커널의 실제 겹침은 Granite 3.0에서 4.81~4.99 ms, Granite 3.1에서 12.64~12.98 ms, OLMoE에서 9.19~12.80 ms였다. 대조의 두 커널 구간은 서로 겹치지 않았다. 후속 요청의 상위 Graph는 모든 프로파일에서 상위 접두부 기록 뒤에 시작했다. [프로파일 요약](overlap.csv) · [개별 커널](kernels.csv.gz)

동일 주소에서 A→B→A를 재생하며 양쪽 요청의 마지막 FP16 로짓, 토큰, 전체 유효 KV를 독립된 순차 실행과 비교했다. 후속 요청에서 두 토큰을 더 디코드해 결과를 대조했고 공유 접두부와 끝의 보호값을 확인했다. 앞 요청의 독립 디코드에는 suffix를 별도로 할당해야 한다. TTFT는 GPU에서 토큰이 준비된 시점이며 도착 시각은 하위 레이어의 완료 이벤트다. 실제 CPU 토큰 전송이나 임의의 요청 도착은 이번 실험에 포함하지 않았다.

FlashAgents의 동시 요청 접두부 통합은 토큰 단위 prefix span을 공유한다. 이 실험의 비교 변수는 같은 물리 KV의 레이어 구간을 공개하는 시각으로 한정한다. [FlashAgents §3.2](https://openreview.net/pdf?id=m14PPUfgEc#page=5)

`bench_layer_ready_prefix MODEL CORPUS OUTPUT --prefix 2048 --suffix 512 --repeats 16`에 Granite는 `--cut 16`, OLMoE는 `--cut 8`을 사용한다. 모델별 상한과 짧은 탐색의 설정은 실행 상태에 기록했다. Nsight는 같은 설정의 `--repeats 1 --nsight`를 사용했다. `summarize_layer_ready_prefix SUMMARY KERNELS DATABASE...`가 실제 커널 교집합을 집계한다.

## 공개 도착 시계열에서의 적용 범위

Mooncake FAST'25 conversation·tool/agent 트레이스에서 입력과 디코드 예비 길이를 합해 4,096토큰 이하인 3,873·6,703개 요청을 분석했다. 512토큰 완전 블록의 해시만 비교하고, 고정 프리필 완료 지연을 10~3,500 ms, 저장 용량을 128·512블록 및 무제한으로 바꿨다. 이미 완료돼 연속해서 재사용할 수 있는 접두부의 범위를 넘는 일치만 집계했다. [고정 리비전의 공개 트레이스](https://github.com/kvcache-ai/Mooncake/blob/2e4f2c8fbf63d78d2f9594e59e4504b3d5f488af/FAST25-release/README.md)

앞 요청의 **전체 입력**이 뒤 요청의 **진부분 접두부**인 실험 형태는 조건 전체에서 관측되지 않았다. 첫 요청의 별도 suffix를 허용한 확장 조건에서는 10~1,000 ms 지연 모형에서 순차 도착 후보가 없었고 tool/agent의 동시 도착 후보는 2개였다. 3,500 ms 지연 모형에서는 순차 도착 후보가 conversation에서 2개, tool/agent에서 6~7개였다. 이 분석은 고정 지연, 블록 단위 일치, 용량별 LRU를 가정한다. 512토큰보다 짧은 접두부의 일치나 4,096토큰을 넘는 요청은 집계 범위 밖이다. [조건별 원본](trace-opportunities.csv)

`analyze_layer_ready_trace OUTPUT conversation_trace.jsonl toolagent_trace.jsonl`로 집계한다.
