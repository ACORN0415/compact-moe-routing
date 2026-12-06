# 비활성 접두부를 위한 FP16 활성값 저장과 KV 복원

새로 계산한 접두부의 각 attention에 입력되는 FP16 정규화 결과를 보관했다. 블록의 재사용 시 원래 K/V 투영, OLMoE의 K 정규화, RoPE를 실행해 쓴 KV를 복원했다. 동일한 연산을 포함하는 HCache, 활성값과 KV 블록을 혼합하는 CAPTURE, GPU의 활성 요청에 혼합 배치를 적용하는 Apt-Serve에 선례가 있다. 이 실험은 **요청 사이에 GPU에 보관하는 공유 접두부**에서 재사용 이력으로 비싼 raw KV와 복원할 블록을 선택하는 정책의 대조다. [HCache](https://arxiv.org/abs/2410.05004) · [CAPTURE](https://jaehyuk-huh.github.io/papers/lee_iccd2025_capture.pdf) · [Apt-Serve](https://arxiv.org/html/2504.07494v1)

## 실제 체크포인트로 복원 비용 측정

RTX 4090의 세 FP16 체크포인트에서 WikiText-2의 독립 입력 두 개와 접두부 길이 0·512·1,536을 사용했다. 원래 512토큰 추가 프리필에서도 같은 투영 행렬 크기를 사용했다. 복원, 독립적으로 캡처한 복원, 연속 GPU 간 복사와 고정 호스트 메모리에서의 연속 raw KV 복사가 같은 목적지에 기록했다. 복원한 블록의 모든 K·V FP16 비트와 후속 두 스텝의 로짓·토큰·유효 KV가 기준과 일치했다. 주소와 접두부를 고정한 모델·조건별 Graph를 24번 교차 재생했다.

| 체크포인트 | 블록당 raw KV / 활성값 | 복원 GPU 지연 중앙값 범위 | 고정 호스트 raw KV 복사 | 생산 시 활성값의 추가 최대 할당 |
|---|---:|---:|---:|---:|
| OLMoE-1B-7B | 64 / 32 MiB | 1.581–1.584 ms | 2.811–2.812 ms | 32 MiB |
| Granite 3.0 1B A400M | 24 / 24 MiB | 0.712–0.736 ms | 약 1.055 ms | 24 MiB |
| Granite 3.1 3B A800M | 32 / 48 MiB | 1.091–1.126 ms | 1.406–1.409 ms | 48 MiB |

원본 2,592개에는 두 생산자 Graph의 지연, 캡처 피크와 native 상한이 있다. 생산하는 동안에는 기존 raw KV와 활성값을 함께 보유한다. OLMoE에서 활성값을 추가한 생산 Graph의 최대 예약량은 입력에 따라 40–72 MiB 늘었다. 비활성 블록만 장기 저장할 때의 32 MiB 절감과 생산 피크는 별개의 측정이다. [OLMoE 원본](olmoe.csv) · [Granite 3.0 원본](granite.csv) · [Granite 3.1 원본](granite31.csv)

## 동일 GPU 및 호스트 용량을 둔 공개 도착 모형

Mooncake FAST'25 Conversation·ToolAgent의 인과적 해시 계보를 사용했다. 전체 첫 절반의 완료 시각 이전에 관측된 비루트 키 중 상위 여덟 개를 고정했고, 루트와 이 키들을 raw로, 다른 키를 활성값으로 뒀다. 후반을 빈 캐시에서 시작하고, 각 입력의 전체 블록은 도착 200 ms 뒤부터 공개할 수 있게 했다. GPU 용량은 2·4 GiB, 양쪽 호스트는 각각 1,024개의 raw 블록을 보유할 수 있다. 같은 도착에서 raw LRU, 두 번째 공개 후 비루트 블록을 수용하는 raw LRU, 두 번째 공개 후 같은 용량으로 계보별 저장 형식을 선택한 정책을 비교했다. 고정 해시 대조 네 개와 50·1,000 ms의 공개 지연도 원본에 포함했다. 전체 문맥이 4,096토큰에 들어가는 요청만 사용했다. [Mooncake 공개 트레이스](https://github.com/kvcache-ai/Mooncake/blob/2e4f2c8fbf63d78d2f9594e59e4504b3d5f488af/FAST25-release/README.md)

| 트레이스·GPU 캐시 | 두 번째 공개 raw 대비 줄인 호스트 복사 | 혼합 정책의 복원 | 호스트 1복사 대비 복원 지연 한도 |
|---|---:|---:|---:|
| Conversation 2 GiB | 154 | 315 | 48.9% |
| Conversation 4 GiB | 108 | 426 | 25.4% |
| ToolAgent 2 GiB | 147 | 281 | 52.3% |
| ToolAgent 4 GiB | 123 | 428 | 28.7% |

각 GPU 복원 시간이 호스트 복사 비용의 56.3%인 RTX 4090 실측 비율을 사용하면 이 네 조건의 직렬 시간 예산은 개선되지 않는다. 이 비교에는 활성값 저장 및 전송과 복원의 겹침 비용을 반영하지 않았다. 일부 비루트 키가 자주 재사용되는 ToolAgent 4 GiB에서는 계보별 형식 선택이 고정 해시 대조보다 복원 횟수를 크게 줄였지만, raw 대조의 수용 규칙을 개선한 효과가 더 컸다. 이 표는 도착 기록을 사용한 CPU 모형이며 서빙 지연 측정은 별도다. [정책별 원본](trace-policy.csv)

`bench_prefix_hidden_kv MODEL CORPUS OUTPUT --prefixes 0 512 1536 --offsets 207872 253952 --repeats 24`에 OLMoE 14500, Granite 3.0 3550, Granite 3.1 7650을 `--cap-mib`로 준다. 모형은 `analyze_prefix_hidden_trace OUTPUT CONVERSATION_JSONL TOOLAGENT_JSONL`로 재실행한다.

OLMoE에서 K와 V를 한 행렬곱으로 계산하는 대조도 실행했다. 하나로 붙인 가중치의 두 뷰를 원래 K·V 모듈에 다시 연결해 가중치 사본 없이 비교했다. (N)이 2,048에서 4,096으로 달라지는 투영에서 33,554,432개의 복원 원소 중 176,216–179,778개의 FP16 비트가 입력별로 달랐다. 두 원래 투영으로 복원한 기존 대조는 같은 실행에서 일치했다. `--pack-kv`는 비트가 틀린 단일 투영을 시간 비교에서 제외하고 틀린 개수를 기록한다. [원소별 비교 집계](olmoe-packed-exactness.csv) · [같은 실행의 정확한 대조 원본](olmoe-packed.csv)
