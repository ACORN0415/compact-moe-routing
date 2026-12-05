# 실제 KV 캐시의 디코드와 동시 요청 서빙

RTX 4090에서 Granite 3.0 1B A400M Instruct와 OLMoE-1B-7B-0924-Instruct를 FP16으로 실행했다. 이전에 검증한 메모리 제한 프리필 스케줄과 RMSNorm 입력 버퍼 재사용이 성장하는 KV 캐시와 동시 요청에서도 어떤 효과를 내는지 측정했다. 같은 체크포인트와 WikiText-2를 사용했다. [전체 모델 프리필](../model-budget/README.ko.md) · [모델과 데이터 해시](../../README.ko.md)

## 단일 단계의 반복 디코드

동일한 모델·정방향 코드로 만든 초기 KV 캐시에서 시작해, 각 디코드 스텝마다 실제 cache를 늘리고 greedy 토큰을 생성했다. 512토큰 프롬프트의 배치 1·4와 256토큰 프롬프트의 배치 8을 측정했다. 조건마다 개발 프롬프트에서 M16·32·64를 탐색한 뒤 입력 보존, 입력 재사용, Int32 경로의 타일을 각각 고정했다. 입력 재사용의 효과만 보려는 대조에서는 입력 보존과 같은 타일·인덱스·라우팅·FC1·FC2·병합을 사용했다. 병합 대상 저장 공간만 달랐다.

평가는 새 프롬프트 구간 두 개와 독립 프로세스 두 번에서 각각 워밍업한 16스텝을 네 번 실행했다. 예측한 토큰 전체와 모든 스텝의 FP16 로짓을 같은 배치의 프로젝트 기준과 비트 단위로 비교했다. 프로파일마다 별도 메모리 반복에서 PyTorch의 절대 할당 피크를 수집했다. 스텝 p50/p95는 같은 배치 내 CUDA 이벤트 간격이며 별도 클라이언트의 토큰 지연을 추정한 값은 아니다.

| 모델 | 배치 | 같은 타일의 입력 재사용 쌍별 wall time 감소 | 양쪽의 절대 할당 피크 |
|---|---:|---:|---:|
| Granite | 1 | +1.04% | 2,704,286,720 B |
| Granite | 4 | −0.32% | 2,783,805,440 B |
| Granite | 8 | +0.76% | 2,789,372,416 B |
| OLMoE | 1 | −0.35% | 13,918,240,768 B |
| OLMoE | 4 | +1.24% | 14,132,420,608 B |
| OLMoE | 8 | −1.12% | 14,141,153,792 B |

작은 디코드 배치에서는 버퍼 재사용을 켰을 때 모델 전체의 피크 변화가 관측되지 않았고 지연 변화는 배치에 따라 방향이 달랐다. 이 결과의 비교 변수는 정규화 입력을 반환 버퍼로 썼는지 여부다. [Granite 401](granite-decode-401.csv) · [409](granite-decode-409.csv) · [OLMoE 401](olmoe-decode-401.csv) · [409](olmoe-decode-409.csv)

## 기존 요청이 실행 중인 새 요청의 프리필

공유 가중치를 한 번 로드하고, 한 프로세스의 CUDA 스트림에서 0·2·4개의 기존 요청을 함께 처리했다. 기존 요청은 각 512토큰을 프리필하고 두 스텝을 디코드한 상태였다. 새 2,048토큰 요청이 도착하면 기존 요청들의 실제 FP16 KV 캐시를 보유한 채 새 프리필을 실행했다. 이후에는 기존 코호트(동일 길이 배치)와 새 요청을 번갈아 실행해 각각 8스텝을 디코드했다. 배경 요청 초기화 시간은 관측창 밖이다. TTFT는 새 요청 도착에서 첫 토큰까지, 기존 요청의 재개 지연은 같은 도착 시점부터 기존 코호트가 다음 토큰을 낼 때까지다. 처리량은 관측창에서 생성된 모든 토큰을 센다. 4개 기존 요청 조건에서는 새 첫 토큰 1개와 5요청 × 8스텝으로 41개다.

상한은 개발 입력의 배경 4개 조건에서 사전 지정한 입력 재사용 기준의 전체 요청 피크로 설정했다. 배경 0·2·4에 같은 절대 상한을 적용했다. 배경이 있는 조건마다 개발 입력의 실제 레이어 진입 할당량을 기록하고, 메모리에 맞는 가장 빠른 균일 후보와 레이어별 계획을 각각 선택했다. 비교군은 모두 같은 요청 순서와 디코드 경로를 사용했다. 실제 측정은 입력 구간 두 개와 프로세스 두 번에 걸쳐 시행했다. 독립 표본 단위는 여기서 사용한 프롬프트와 프로세스로 제한된다.

배경 4개에서 도착 시 상주 KV 논리 크기는 Granite 101,056,512 B, OLMoE 269,484,032 B였다. 프로그램은 매 요청에서 레이어·KV 헤드·헤드 차원·토큰 수로 계산한 크기와 실제 캐시 크기가 처음과 끝에서 같은지 확인한다. 새 프롬프트의 마지막 위치 로짓과 모든 디코드 로짓 및 greedy 토큰을 동일 스케줄의 기준 경로와 비트 단위로 비교했다.

| 모델 | 같은 절대 할당 피크 | TTFT, 균일 → 레이어별 | 쌍별 TTFT 감소 | 기존 요청의 다음 토큰 대기 감소 | 전체 처리량 변화 |
|---|---:|---:|---:|---:|---:|
| Granite | 2,909,447,680 B | 33.851 → 27.616 ms | 26.61% · 15/16쌍 | 21.18% · 15/16쌍 | +4.79% · 14/16쌍 |
| OLMoE | 14,452,971,008 B | 78.513 → 56.735 ms | 25.60% · 14/16쌍 | 21.22% · 14/16쌍 | +8.69% · 14/16쌍 |

표는 기존 요청이 4개인 조건이다. 두 모델에서 상한을 건너지 않는 가장 빠른 개발 균일 후보를 사용했고, 해당 후보와 레이어별 계획의 전체 피크가 같았다. 가장 빠른 메모리 무제한 균일 후보와 배경 요청이 없을 때 고른 계획은 배경 4개 조건의 두 모델에서 각각 20/20개 타이밍·메모리 반복에서 상한을 넘겼다. 배경 0개에서는 두 정책이 같은 일정을 골랐다. 배경 2개에서는 유의미하고 일관된 변화가 관측되지 않았다.

앞 레이어만 빠르게 바꾸는 대조도 4개 조건에서 TTFT가 Granite 23.29%, OLMoE 12.98% 줄었다. 동일 프리필 계획에서 디코드 입력 버퍼만 바꾼 기록은 별도 열에 있다. 이 실험은 한 장치의 인메모리 요청 스케줄러를 측정한다. 총 서비스 피크에는 기존 KV 캐시를 넣고, 프로세스 밖의 HBM과 네트워크는 측정 범위에서 제외했다.

- Granite 서빙 [419](granite-service-419.csv) · [431](granite-service-431.csv) · [레이어 선택 419](granite-service-419.layers.csv) · [레이어 선택 431](granite-service-431.layers.csv).
- OLMoE 서빙 [419](olmoe-service-419.csv) · [431](olmoe-service-431.csv) · [레이어 선택 419](olmoe-service-419.layers.csv) · [레이어 선택 431](olmoe-service-431.layers.csv).

## 고정 KV 캐시의 CUDA Graph 디코드

별도 실험에서 요청 크기별 고정 KV 캐시에 단일 스텝을 캡처했다. 그래프 안에서 GPU 위치 카운터로 4차원 유효 KV 마스크를 만들고, 다음 greedy 토큰을 같은 입력 주소에 기록한다. 캡처와 다른 두 프롬프트의 실제 프리필 KV를 복원해 16스텝을 재생했다. 같은 그래프 객체로 A → B → A 요청도 반복했고, 모든 레이어의 최종 캐시 위치 및 모든 스텝의 FP16 로짓과 생성 토큰이 같은 고정 캐시의 eager 실행과 일치했다.

| 모델 | 배치 | 동일 고정 캐시 eager 대비 Graph 디코드 감소 | 개선 쌍 | Graph의 모델 전체 할당 피크 |
|---|---:|---:|---:|---:|
| Granite | 1 | 59.31% | 16/16 | 2,712,370,176 B |
| Granite | 4 | 42.67% | 16/16 | 2,790,534,144 B |
| Granite | 8 | 34.20% | 15/16 | 2,797,741,568 B |
| OLMoE | 1 | 19.15% | 13/16 | 13,924,688,896 B |
| OLMoE | 4 | 1.59% | 10/16 | 14,132,620,800 B |
| OLMoE | 8 | 5.75% | 15/16 | 14,141,410,304 B |

표의 두 정책은 입력을 보존하고 M16을 공통 사용했다. Graph에서 입력 버퍼를 추가로 재사용해도 같은 모델 피크와 전용 풀을 관측했고, 일관된 지연 이점이 나오지 않았다. 그래프 전용 allocator 풀의 예약량은 개별 그래프당 22 MiB였다. 워밍업과 KV 복원은 디코드 시간에서 분리했고, 순수 캡처 시간 중앙값은 조건에 따라 약 8.8–12.0 ms였다. 해당 실험은 한 번에 그래프 인스턴스 하나를 유지한다.

DynamicCache와 StaticCache의 어텐션 실행 경로는 별도로 비교했다. 두 체크포인트에서 전체 고정/가변 캐시 로짓은 비트 일치하지 않았다. OLMoE 배치 1의 한 프롬프트에서 생성 토큰도 달랐다. 위 Graph 비교의 정확성 범위는 같은 고정 캐시와 마스크를 쓴 eager 대조다.

- Granite Graph [443](granite-graph-443.csv) · [449](granite-graph-449.csv).
- OLMoE Graph [443](olmoe-graph-443.csv) · [449](olmoe-graph-449.csv).

## 두 CUDA 스트림의 첫 토큰 실행

앞 실험에서 고정한 레이어 일정으로 4개 기존 요청을 유지한 채 새 프리필과 기존 배치의 첫 디코드를 두 스트림에 제출했다. 기존 디코드를 먼저 제출하되 GPU 완료를 기다린 뒤 프리필을 시작하는 경로와, 그 이벤트 대기를 생략하는 경로를 비교했다. 단일 스트림에서 프리필을 먼저 하는 실행도 기록했다. 두 분기의 결과를 기다린 후 나머지 스텝은 모두 같은 순서로 실행했다. 장치 첫 토큰 지연은 공통 CUDA 이벤트부터 계산했으며, 요청 관측창 전체의 동기화 wall time도 수집했다. 새 입력 구간 두 개와 두 독립 실행에서 각 정책을 네 번 비교했다. 모든 logits와 토큰은 같은 캐시 및 단일 스트림 기준과 비트 단위로 일치했다.

별도 Nsight 캡처에서는 분기별 CUDA 호출과 커널을 연결하고 두 스트림의 GPU 커널 시간 구간을 교차시켰다. Granite는 이벤트 대기가 없는 20회 중 6회에서 실제 커널이 겹쳤으며 최대 1.681 ms였다. 이 중 레이어별 계획의 4회에서는 겹침이 없었다. OLMoE는 20회 모두 겹쳤고 최대 8.123 ms였으며, 레이어별 계획의 겹침은 2.532–6.682 ms였다. 이벤트로 두 스트림을 직렬화한 대조는 두 모델 모두 20회에서 교차 시간이 0이었다.

레이어별 계획에서 이벤트 대기를 생략했을 때, 같은 두 스트림 직렬 대조 대비 전체 wall time 쌍별 증감 중앙값은 Granite +2.01%, OLMoE −0.04%였다. OLMoE는 실제 커널이 겹쳤지만 기존 요청 첫 토큰의 장치 준비 지연이 80.60% 늘었다. 두 스트림을 워밍업한 프로세스에서는 단일 스트림 제어도 앞서 정한 절대 할당 상한을 넘겼다. 추가 스트림이 상주하는 상태와 in-flight 할당을 구별할 수 있도록 할당·활성 블록·예약 피크를 각각 기록했다.

- Granite 스트림 비교 [461](granite-overlap-461.csv) · [463](granite-overlap-463.csv).
- OLMoE 스트림 비교 [461](olmoe-overlap-461.csv) · [463](olmoe-overlap-463.csv).
- [요청별 Nsight 교차 집계](overlap-nsight.csv).

별도 개발 입력에서 두 스트림을 사용하는 사전 지정 대조의 피크로 상한을 다시 정했다. 검증에서 레이어별 계획과 가장 빠른 균일 정책은 새 할당 상한(Granite 2,927,077,376 B, OLMoE 14,470,937,088 B)을 10/10개 무대기 실행에서 지켰다. 할당이 끝난 뒤 스트림 작업을 기다리는 블록도 포함하는 native allocator의 활성 상한은 Granite 2,927,077,376 B, OLMoE 14,538,205,696 B였다. 레이어별 계획은 이 상한을 Granite 10/10개, OLMoE 2/10개에서 지켰다. 동일 상한을 정하는 데 사용한 대조도 OLMoE 검증에서는 5/10개만 맞췄다. 활성 블록은 실행 간 달라질 수 있는 관측값이다. [Granite 재설정](granite-overlap-recap-503.csv) · [OLMoE 재설정](olmoe-overlap-recap-503.csv).

### 호스트 제출 순서와 KV 스트림 소유권

새 요청 프리필을 먼저 제출하고 이벤트 대기 유무를 비교했다. 정렬·프리필 정책은 고정했다. 대기 없는 Nsight 분기에서 레이어별 계획은 두 모델 모두 4/4개 추적에서 실제 커널이 겹쳤다. 교차 시간은 Granite 2.49–5.30 ms, OLMoE 13.97–17.40 ms였다. 두 모델의 대기 대조는 20/20개에서 교차 시간 0이었다. Nsight 밖에서 측정한 전체 wall time은 레이어별 계획의 대기 대조 대비 Granite 2.59%, OLMoE 1.48% 늘었다. 새 요청의 첫 토큰 준비 지연은 각각 7.12%, 30.09% 줄었고 기존 요청의 첫 토큰 준비 지연은 15.26%, 23.95% 늘었다. 같은 커널의 제출 순서로 두 요청 사이의 지연 배분이 바뀌었다. [Granite 541](granite-overlap-reverse-541.csv) · [OLMoE 541](olmoe-overlap-reverse-541.csv) · [역순 Nsight 교차 집계](reverse-overlap-nsight.csv)

별도로 기존 요청의 KV를 디코드 스트림에서 생성하고 모든 후속 디코드에서 같은 스트림을 사용했다. 새 요청도 처음부터 끝까지 프리필 스트림에 머무른다. 대조는 기존 요청을 기본 스트림에서 초기화하고, 첫 라운드 후 두 요청을 기본 스트림으로 되돌린다. 동일 워밍업 프로세스에서 첫 라운드 제출 순서, 단계별 동기화, 입력과 레이어 계획을 맞췄다. 개발 입력에서 이동 경로의 사전 지정 대조로 상한을 정했다. 표는 레이어별 계획의 이벤트 대기 없는 조건이다.

| 모델 | 양쪽 할당 피크 | 활성 블록 최대, 이동 → 스트림 유지 | 활성 상한 이내, 이동 → 스트림 유지 | 전체 wall time 변화 |
| --- | ---: | ---: | ---: | ---: |
| Granite | 2,927,077,376 B | 2,930,850,304 → 2,927,077,376 B | 9/10 → 10/10 | −1.09% |
| OLMoE | 14,470,937,088 B | 14,605,942,272 → 14,470,937,088 B | 3/10 → 10/10 | −0.87% |

OLMoE 활성 상한은 14,521,564,672 B, Granite 활성 상한은 2,927,077,376 B였다. PyTorch 활성 블록에는 프로그램이 해제했으나 다른 스트림의 사용 완료를 기다리는 할당도 포함된다. 모델별 예약 피크는 두 대조에서 같았다. 스트림 기록에 따른 지연과 스트림별 재사용 풀을 함께 바꾸므로 이 비교의 단위는 KV 소유권 정책 전체다. 두 제출 순서 및 소유권 실험에서 검증 입력의 전체 logits와 토큰이 기준과 비트 단위로 일치했다. [Granite 551](granite-overlap-locality-551.csv) · [OLMoE 551](olmoe-overlap-locality-551.csv)

독립 실행은 같은 할당·활성 상한을 고정하고 오프셋 143,360과 151,552를 사용했다. OLMoE에서 이동 경로의 활성 상한 준수는 5/10개, 원래 스트림 유지 경로는 10/10개였다. 두 실행을 합하면 각각 8/20개와 20/20개다. Granite의 재검증은 양쪽 10/10개였다. 모델별·프로세스별로 이동과 유지의 최대 할당 및 예약 피크는 같았다. [Granite 569](granite-overlap-locality-569.csv) · [OLMoE 569](olmoe-overlap-locality-569.csv)

### 제자리 KV append에서 스트림 소유권을 다시 비교

같은 고정 레이어 계획을 유지하고 캐시 구현과 스트림 소유권을 교차 실행했다. 제자리 append는 요청의 고정 용량을 확보하지만 attention에는 현재까지 채운 prefix 뷰만 제공한다. 첫 요청의 토큰 수, 후속 디코드 수, 동기화 및 상한은 유지했다. 두 입력의 logits와 토큰은 모델별·캐시별 단일 스트림 기준과 비트 단위로 일치했고, 두 캐시 기준끼리도 일치했다. 표는 레이어별 계획이 두 스트림을 기다리지 않고 올린 실행의 최대치다.

| 모델 | KV 저장 | 활성 블록 피크, 이동 → 원래 스트림 유지 | 양쪽 예약 피크 | 활성 상한 이내, 이동 → 유지 |
| --- | --- | ---: | ---: | ---: |
| Granite | 재할당 | 2,927,077,376 → 2,927,077,376 B | 3,388,997,632 B | 10/10 → 10/10 |
| Granite | 제자리 append | 2,928,846,848 → 2,928,846,848 B | 3,586,129,920 B | 0/10 → 0/10 |
| OLMoE | 재할당 | 14,572,617,216 → 14,470,937,088 B | 15,877,537,792 B | 1/10 → 10/10 |
| OLMoE | 제자리 append | 14,475,590,656 → 14,475,590,144 B | 16,154,361,856 B | 10/10 → 10/10 |

OLMoE의 재할당 캐시에서 원래 스트림을 유지하면 활성 블록 피크가 약 97 MiB 낮았다. append로 바꿨을 때 소유권 차이는 512 B였으며 예약 피크는 두 소유권에서 재할당 캐시보다 264 MiB 높았다. Granite append는 기존 활성 상한을 1,769,472 B 넘겼다. 같은 캐시 안의 소유권 변경으로 발생한 전체 지연 증감은 네 조건 모두 0.41% 이내였다. 요청 관측창 시작 이전의 실제 KV 용량도 메모리 계측에 포함했다. [Granite 재할당](granite-kv-dynamic-617.csv) · [Granite append](granite-kv-append-617.csv) · [OLMoE 재할당](olmoe-kv-dynamic-617.csv) · [OLMoE append](olmoe-kv-append-617.csv)

별도 진단은 첫 두 분기의 완료를 기다린 직후 PyTorch가 해제 대기로 기록한 블록을 읽었다. 레이어별 계획의 이 시점에서는 네 경우 모두 0 B였다. 이 스냅샷은 그 전에 기록된 활성 피크의 개별 블록을 식별하지 않는다. 스트림 소유권과 KV 저장 방식의 교차 대조가 위 피크 차이를 보여준다. [Granite 재할당 진단](granite-pending-dynamic-619.csv) · [Granite append 진단](granite-pending-append-619.csv) · [OLMoE 재할당 진단](olmoe-pending-dynamic-619.csv) · [OLMoE append 진단](olmoe-pending-append-619.csv)

OLMoE에서는 기존 KV 32개 할당을 allocator 이벤트로 추적했다. 재할당 캐시를 옮겼을 때 32개 모두 해제 요청과 완료 사이에 다른 allocator 이벤트가 있었고, 그 구간이 겹친 초기 KV의 논리 크기 피크는 96.375–144.563 MiB였다. 같은 스트림을 유지하면 32개 해제 요청과 완료가 각각 연속 이벤트로 기록됐다. append에서는 초기 KV 할당이 요청 동안 해제되지 않았다. 추적 CSV에는 주소 대신 크기와 이벤트 수를 기록했다. [재할당 추적](olmoe-kv-retirement-dynamic-659.csv) · [append 추적](olmoe-kv-retirement-append-659.csv)

### 실제 native allocator 상한의 요청 실행

독립 프로세스마다 CUDA 모델 로드 전에 PyTorch native allocator 상한을 설정했다. 같은 레이어별 MoE 계획과 재할당 KV로, 기존 4요청과 신규 1요청을 처리했다. 상한의 범위는 PyTorch native가 확보하는 CUDA 세그먼트다. GPU의 가용 메모리를 읽고 다른 작업을 위한 512 MiB 여유를 두었다. 별도 넉넉한 프로세스에서 기준 로짓·토큰 해시를 만들고, 각 상한 실행 뒤 같은 상한으로 한 번 더 계산해 확인했다. [PyTorch allocator 상한](https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.set_per_process_memory_fraction.html)

| 모델 | 개발에서 시험한 상한 | 새 입력의 고정 상한 | 새 입력의 예약 피크, 이동 → 유지 | 프로세스 누적 할당 재시도, 이동 → 유지 |
| --- | --- | ---: | ---: | ---: |
| Granite | 2,896, 2,976, 3,072 MiB | 2,976 MiB | 2,972 → 2,906 MiB | 2 → 0 |
| OLMoE | 14,224, 14,464, 14,720 MiB | 14,464 MiB | 14,454 → 14,174 MiB | 1 → 0 |

개발과 검증의 상한 실행 20회 모두 완료했고 기준과 비트 단위로 일치했다. 표의 피크와 재시도 횟수는 새 입력 두 개에서 동일했다. 실행별 상태·입력 해시·메모리·로짓 해시를 공개했다. [격리 프로세스 원본 CSV](hard-cap-cases.csv)

상한을 더 낮추면 Granite의 2,816·2,832 MiB와 OLMoE의 13,856·13,904·14,016 MiB는 양쪽 모두 측정 요청 중 OOM이었다. Granite 2,856 MiB에서는 양쪽 모두 첫 요청을 완료했고, 새 스트림에서 별도로 실행한 출력 검증이 OOM이었다. 앞서 검증한 낮은 상한인 2,896과 14,224 MiB에서는 두 새 입력 모두 양쪽에서 4/4회 완료하고 비트 단위로 일치했다. 동일 상한에서 요청 수용 여부는 두 정책에 공통이었다. [낮은 상한 원본 CSV](hard-cap-tight.csv)

## 정렬 없는 FP16 소배치 전문가 디스패치

작은 디코드 배치에서 라우터의 top-k ID를 양쪽 투영이 직접 읽는다. FC1은 토큰 행을 읽고 원래 배정 슬롯에 활성값을 쓴다. FC2도 같은 슬롯 순서로 읽고 쓴다. 병합은 기존 FP16 경계, 원래 top-k 합산 순서와 FP32 누적을 유지하고 역위치 조회 없이 슬롯을 읽는다. 실험은 유효하고 토큰별로 서로 다른 최대 8개 전문가 ID, 최대 8개 토큰을 지원한다.

- **슬롯 직접 실행**은 배정마다 하나의 GEMM 행 타일을 실행한다.
- **전문가 스캔**은 CTA가 원본 ID에서 자기 전문가에 배정된 최대 64개 슬롯을 두 32비트 워드로 만든다. 설정된 비트의 위치를 순서대로 구해 전문가별 GEMM 타일 안에 여러 토큰을 합친다.
- **첫 슬롯 소유**는 CTA 그리드를 배정으로 구성하고, 각 전문가에 처음 나타난 슬롯만 그 전문가의 전체 배정을 묶어 실행한다. 전문가 스캔과 같은 임시 워드, 배정 순서 및 GEMM을 사용한다.

정렬을 생략한 슬롯별 실행에는 이 저장소의 W8A16 정순 커널과 vLLM의 작은 배치 경로가 선례로 있다. MonoMoE도 작은 배치에서 전문가별 토큰 배열을 실체화하지 않는 접근을 FP8 Hopper에서 다룬다. 여기서의 비교 변수는 같은 FP16 GEMM·병합에서 원본 슬롯을 직접 실행하거나, 양쪽 투영의 CTA 안에서 동일 전문가 배정을 압축하는 방식이다. [vLLM 정렬 생략](https://docs.vllm.ai/en/v0.20.1/api/vllm/model_executor/layers/fused_moe/fused_moe/) · [MonoMoE](https://arxiv.org/abs/2609.04244)

첫 번째 실제 디코드 스텝의 처음·중간·마지막 레이어를 두 입력 구간에서 추출했다. 동일 M16, 128열과 K32로 개별 전문가 경로를 CUDA Graph에 담아 반복했다. 추가 피크는 그래프가 준비된 상태에서 별도 eager 호출의 상주량 증가분이다. 초기 입력과 가중치는 이미 상주한다.

| 모델·배치 | 슬롯 직접의 쌍별 전문가 GPU 시간 감소 | 전문가 스캔 | 첫 슬롯 소유 | 세 경로의 레이어 추가 피크 감소 |
|---|---:|---:|---:|---:|
| Granite · 1 | 17.34% | 2.85% | 9.17% | 1,536 B |
| Granite · 4 | 0.56% | 2.75% | 3.01% | 1,536 B |
| Granite · 8 | 4.53% | 3.34% | 2.33% | 1,536 B |
| OLMoE · 1 | 0.55% | 0.06% | −0.22% | 1,536 B |
| OLMoE · 4 | 0.70% | −2.14% | 1.03% | 1,536 B |
| OLMoE · 8 | −2.83% | 1.54% | −9.39% | 1,536 B |

각 행은 같은 캡처 입력 6개의 쌍별 중앙값이다. 세 경로 모두 별도의 라우팅 배열을 할당하지 않았다. 개별 레이어의 절약이 곧 모델 전체 할당 피크 절약으로 이어진다는 의미는 아니다. 각 경로는 같은 레이어에서 병합 출력을 비트 단위로 재현했다. 별도 경계 검사는 슬롯 31/32/63, 일부 비어 있는 전문가, 여러 토큰의 공통 전문가, 홀수 top-k, 새 ID로 그래프를 다시 실행하는 조건에서 FC1·FC2·병합을 확인한다. [Granite 커널 CSV](granite-slot-kernels-491.csv) · [OLMoE 커널 CSV](olmoe-slot-kernels-491.csv)

### 모델 디코드 경로

같은 M 타일의 정렬 실행을 기준으로, 세 경로를 앞서 사용한 두 디코드 검증 구간과 두 독립 프로세스에서 비교했다. 스텝마다 성장하는 동일한 가변 KV 캐시를 사용했다. 모든 스텝의 전체 FP16 로짓과 greedy 토큰은 프로젝트 기준과 일치했다.

| 모델 · 배치 | 슬롯 직접 쌍별 감소 | 전문가 스캔 감소 | 첫 슬롯 소유 감소 |
|---|---:|---:|---:|
| Granite · 1 | 13.40% | 13.86% | 13.62% |
| Granite · 4 | 14.91% | 14.37% | 14.27% |
| Granite · 8 | 12.34% | 13.64% | 15.06% |
| OLMoE · 1 | 8.37% | 6.87% | 7.80% |
| OLMoE · 4 | 0.48% | 0.06% | 0.20% |
| OLMoE · 8 | −2.15% | 0.08% | 0.28% |

Granite 세 배치와 OLMoE 배치 1에서는 세 경로 모두 16/16쌍에서 개선됐다. Granite 배치 8에서 첫 슬롯 소유는 단순 슬롯 직접 실행보다 12/16쌍에서 빠르고 중앙값은 2.15% 낮았다. OLMoE 배치 8에서 첫 슬롯 소유는 슬롯 직접 실행보다 14/16쌍에서 빨랐지만 정렬 경로와는 ±1% 내였다. 모든 배치에서 전체 모델의 절대 할당 피크는 기준과 같았다.

- Granite 모델 디코드 [479](granite-slots-479.csv) · [487](granite-slots-487.csv).
- OLMoE 모델 디코드 [479](olmoe-slots-479.csv) · [487](olmoe-slots-487.csv).

### 새 요청 프리필과 슬롯 디코드의 조합

기존 요청 4개와 새 요청 1개를 같은 CUDA 스트림에서 교대로 처리했다. 프리필 정책(최속 적격 균일 또는 레이어별 계획)과 디코드 커널을 교차 비교했다. 개발 후 고정한 정책을 두 새 입력(오프셋 110,592 및 118,784)과 시드 509·521에서 재실행했다. 새 요청 첫 토큰과 두 배치의 모든 후속 디코드 로짓·토큰은 기준과 비트 단위로 일치했다.

| 모델 | 프리필을 고정하고 슬롯 직접만 적용한 전체 지연 감소 | TTFT 이후 지연 감소 | 두 개선을 함께 적용한 전체 처리량 증가 | 최대 전체 할당 피크 |
|---|---:|---:|---:|---:|
| Granite | 11.60% · 16/16쌍 | 14.43% · 16/16쌍 | 16.02% · 16/16쌍 | 2,909,455,872 B |
| OLMoE | 1.33% · 12/16쌍 | 2.21% · 13/16쌍 | 10.58% · 16/16쌍 | 14,452,971,008 B |

첫 두 지연 열은 동일 레이어별 프리필과 정렬 디코드를 기준으로 한다. 조합 처리량은 상한 안의 가장 빠른 균일 프리필과 정렬 디코드를 기준으로 한다. 비교한 정책의 최대 피크는 모델별로 같았다. 슬롯 경로는 첫 토큰 이후에만 실행된다. 같은 프리필 정책에서 관측된 TTFT 변화는 별도로 기록했으며, 슬롯 최적화 효과에는 포함하지 않았다. OLMoE에서 조합으로 얻은 이득은 대부분 프리필에서 나왔다. [Granite 509](granite-service-slots-509.csv) · [521](granite-service-slots-521.csv) · [OLMoE 509](olmoe-service-slots-509.csv) · [521](olmoe-service-slots-521.csv)

## CUDA Graph에서의 슬롯 디스패치

512토큰 프롬프트에서 배치 1과 4의 16단계 디코드를 실행했다. 정렬 및 세 슬롯 경로를 동일한 고정 KV, attention, GEMM 타일, 토큰과 FP16 가중치에서 비교했다. 각 경로를 같은 그래프에서 서로 다른 프롬프트로 A→B→A 재실행하면서 모든 단계의 logits와 토큰을 검증했다. 표는 정렬 기준 대비 전체 16단계 벽시계 지연의 쌍별 감소율 중앙값이며, 양수는 개선이다.

| 모델 | 배치 | Eager direct slots | Graph direct slots | Graph expert scan | Graph first slot |
| --- | ---: | ---: | ---: | ---: | ---: |
| Granite | 1 | 13.01% | 1.60% | 9.96% | 1.96% |
| Granite | 4 | 13.90% | -1.35% | 1.42% | 0.41% |
| OLMoE | 1 | 7.09% | -1.70% | -1.75% | -1.77% |
| OLMoE | 4 | 2.31% | -3.07% | -0.72% | -1.31% |

Granite 배치 1의 expert scan은 8쌍 중 6쌍에서 빨랐다. Eager의 direct slots 이득은 Graph에서 작아지거나 역전됐다. 모델별 배치별 Graph 실행의 할당 피크는 네 경로에서 일치했고 전용 풀 예약량은 모두 22 MiB였다. 동일 고정 캐시의 검증은 모델당 220개 행 모두 비트 단위로 일치했다. [Granite 527](granite-slotgraph-527.csv) · [OLMoE 527](olmoe-slotgraph-527.csv)

## FC2 투영과 병합의 단일 커널 대조

동일 토큰의 모든 top-k FC2 행을 CTA 안의 배치 행렬곱으로 계산한 후 순서대로 FP32 FMA를 적용했다. 병합 전에 각 행을 FP16으로 반올림했다. CUDA Graph에서 두 기존 FC2·병합 경로와 비교했다. 같은 배치 행렬곱을 쓰되 FP16 패널을 별도로 쓴 다음 병합하는 대조도 포함했다. 입력과 가중치는 두 체크포인트의 형상을 따른 합성 FP16 데이터다.

| 형상 | 배치 | 가장 빠른 기존 FC2·병합 | 동일 타일의 분리형 배치 행렬곱 | 가장 빠른 융합 | 추가 할당 피크, 기존 → 융합 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Granite | 1 | 6.144 µs | 14.848 µs | 13.722 µs | 18,432 → 2,048 B |
| Granite | 4 | 9.523 µs | 21.094 µs | 19.738 µs | 73,728 → 8,192 B |
| OLMoE | 1 | 10.819 µs | 26.522 µs | 25.459 µs | 36,864 → 4,096 B |
| OLMoE | 4 | 106.778 µs | 113.526 µs | 111.514 µs | 147,456 → 16,384 B |

같은 타일을 기준으로 패널을 없애면 네 조건에서 1.06–2.01 µs가 줄었다. 네 조건 모두 기존의 최속 FC2·병합보다 느렸다. 일곱 타일·워프·파이프라인 구성 전체에서 FP16 FC2 패널과 병합 출력이 각각 기존 경로와 비트 단위로 일치했다. [FC2 및 병합 원본 CSV](fc2-combine-fusion-529.csv)

## KV 길이가 다른 요청의 전문가 배치

512토큰까지 읽은 기존 요청 4개와 2,048토큰까지 읽은 새 요청 1개의 decode를 16라운드씩 비교했다. 두 코호트의 KV, attention, RoPE, top-k 게이트 및 출력 헤드는 각각 원래 호출과 같은 형태로 실행했다. 전문가 단계에서만 결과를 모아 하나의 FP16 전문가 호출을 사용한 뒤 원래 코호트로 돌려줬다. HF 모델을 코호트별로 처음부터 끝까지 실행한 기준과 동일 모델 셸에서 두 코호트의 전문가 호출만 분리한 기준을 사용했다. ORCA는 attention을 요청별로 처리하고 다른 연산을 배치하는 선례다. ELDR는 서로 같은 전문가를 사용할 가능성이 높은 요청을 분산 디코더에 배치하는 선례다. [ORCA §3.3](https://www.usenix.org/conference/osdi22/presentation/yu) · [ELDR](https://arxiv.org/abs/2607.00466)

| 모델 | 같은 셸의 분리 direct 대비 joint direct 전체 지연 감소 | HF 순차 direct 대비 전체 지연 감소 | HF 순차 direct 대비 기존 토큰 준비 증가 |
| --- | ---: | ---: | ---: |
| Granite | 6.74% · 16/16쌍 | 9.77% · 16/16쌍 | 75.90% |
| OLMoE | 6.15% · 16/16쌍 | 8.20% · 16/16쌍 | 39.57% |

토큰 준비는 각 라운드 시작부터 기존 요청의 greedy 토큰이 GPU에서 만들어질 때까지다. 같은 셸에서 두 direct 경로의 모델별 할당 피크는 동일했다. 두 검증 입력의 첫 라운드 전체 레이어에서 새 요청의 8개 전문가 중 기존 요청과 겹치는 전문가 수 중앙값은 Granite 5개, OLMoE 4개였다. [Granite 557](granite-joint-557.csv) · [563](granite-joint-563.csv) · [공통 전문가](granite-joint-557.routes.csv) · [OLMoE 557](olmoe-joint-557.csv) · [563](olmoe-joint-563.csv) · [공통 전문가](olmoe-joint-557.routes.csv)

별도 실행에서 하나의 행 복사 커널로 세 번의 텐서 연결을 대체했다. 세 목적지 텐서의 크기는 같다. 기존 텐서 연결 대비 expert scan의 전체 지연 감소는 Granite −2.60%, OLMoE +1.30%였다. 같은 첫 슬롯 커널에서는 코호트 경계를 런타임에만 바꿔 동일 전문가가 두 코호트에 나타날 때 하나의 GEMM 타일을 공유할지 결정했다. 가중치, CTA 그리드, 텐서 연결 및 컴파일 코드는 동일하다. 공유로 인한 전체 지연 감소는 Granite +0.56%, OLMoE −0.71%였다. 이 대조만으로 전체 배치의 이득을 코호트 간 가중치 공유에 귀속할 수 없다. 이 비교와 앞선 실행의 모든 단계 로짓과 greedy 출력은 HF 순차 기준과 비트 단위로 일치했다. [Granite 571](granite-joint-extended-571.csv) · [OLMoE 571](olmoe-joint-extended-571.csv)

### 원래 코호트의 입력을 직접 읽는 슬롯 디스패치

FC1은 각 배정의 코호트에서 정규화 입력과 전문가 ID를 읽고, FC2는 같은 코호트의 ID와 전체 배정 순서의 FC1 활성값을 읽는다. 병합은 원래 코호트의 top-k 확률을 읽는다. 세 텐서를 연결하지 않고, FC1·FC2 타일과 원래 FP16 반올림·병합 순서는 유지한다. 원래 코호트가 서로 다른 메모리에 있는 조건, 타일 끝을 채우지 않는 홀수 폭, 바뀐 입력으로 재실행하는 같은 CUDA Graph를 경계 검사에 포함했다.

| 모델 | 슬롯 직접, 레이어 GPU 시간 감소 | 슬롯 직접, 전체 디코드 지연 감소 | 레이어 추가 할당 피크 감소 |
| --- | ---: | ---: | ---: |
| Granite | 8.35% · 6/6쌍 | 2.36% · 8/8쌍 | 11,264 B |
| OLMoE | 5.81% · 4/6쌍 | 1.21% · 6/8쌍 | 21,504 B |

레이어 비교는 두 프롬프트의 처음·중간·마지막 레이어에서 실제 입력, 경로 및 가중치를 추출해 같은 데이터를 반복하는 CUDA Graph 실험이다. 같은 슬롯 직접 경로에서 텐서를 연결한 대조를 기준으로 한다. 전체 비교는 다른 두 입력에서 16라운드를 실행했다. 모든 레이어의 병합 출력과 전체 디코드의 FP16 로짓·greedy 토큰이 각 비교의 기준과 비트 단위로 일치했다. 전체 모델의 슬롯 직접 할당 피크는 Granite에서 동일했고 OLMoE에서 868,352 B 줄었다. 전문가 스캔은 레이어 재실행에서 두 모델 모두 느려졌고 전체 디코드에서 이득은 작았다. [Granite 레이어](granite-joint-kernels-599.csv) · [OLMoE 레이어](olmoe-joint-kernels-599.csv) · [Granite 전체 디코드](granite-joint-virtual-601.csv) · [OLMoE 전체 디코드](olmoe-joint-virtual-601.csv)

또 다른 입력 두 개와 독립 프로세스에서 재현했다. 합친 16쌍에서 슬롯 직접 경로의 전체 지연 감소 중앙값은 Granite 2.36%·16/16쌍, OLMoE 0.94%·11/16쌍이었다. 전체 로짓과 토큰은 새 실행에서도 기준과 비트 단위로 일치했다. [Granite 607](granite-joint-virtual-607.csv) · [OLMoE 607](olmoe-joint-virtual-607.csv)

Nsight Systems는 모델당 첫 레이어의 한 입력을 독립 캡처했다. 텐서 연결 경로의 세 복사 커널(슬롯 직접 기준 Granite 5.024 µs 합계, OLMoE 5.120 µs 합계)이 사라졌고, FC1·FC2·병합 커널 각각 한 번이 남았다. 개별 커널 시간은 이 한 캡처의 값이며 위 표의 반복 계측과 구분한다. [Nsight 단계별 CSV](joint-expert-nsight.csv)

### 병합에서 잔차까지 쓰는 슬롯 경로

기존 슬롯 병합의 FP32 누적을 FP16으로 반올림하고, Granite는 잔차 배율을 적용한 뒤 다시 FP16으로 반올림한다. 이어서 원래 잔차를 읽어 더하고 최종 상태를 한 번 쓴다. 두 코호트가 함께 실행될 때 잔차도 원래 주소에서 읽는다. 대조는 같은 FC1·FC2·병합 뒤 하나의 Triton 커널로 두 코호트의 스케일과 덧셈을 실행한다. Megatron Core에는 토큰 병합 다음의 공유 전문가 덧셈과 잔차 덧셈을 융합한 선례가 있다. [Megatron Core](https://docs.nvidia.com/megatron-core/developer-guide/0.20.0/apidocs/core/core.fusions.fused_moe_residual_add.html)

| 모델 | Nsight 병합+잔차, 별도 → 융합 | 레이어 Graph 지연 감소 | 두 코호트 전체 디코드 지연 감소 |
| --- | ---: | ---: | ---: |
| Granite | 2.240 → 1.376 µs | 3.53% · 6/6쌍 | 2.94% · 16/16쌍 |
| OLMoE | 3.073 → 1.728 µs | 6.63% · 4/6쌍 | −0.20% · 8/16쌍 |

Nsight는 모델별 첫 레이어 한 입력의 GPU 커널 실행 시간 합계다. 레이어 Graph는 두 입력의 처음·중간·마지막 레이어를 재실행했다. 전체 디코드는 다른 두 입력의 16라운드를 두 독립 프로세스에서 비교했다. 모델당 300행 모두 두 코호트의 전체 로짓과 greedy 토큰이 기준과 비트 단위로 일치했다. 같은 방식의 비교에서 레이어 추가 할당 피크는 같았다. 전체 모델 할당 피크는 Granite에서 같았고 OLMoE에서 459,776 B 줄었다. [Nsight 단계](residual-combine-nsight.csv) · [Granite 레이어](granite-residual-kernels-631.csv) · [OLMoE 레이어](olmoe-residual-kernels-631.csv) · [Granite 641](granite-joint-residual-641.csv) · [643](granite-joint-residual-643.csv) · [OLMoE 641](olmoe-joint-residual-641.csv) · [643](olmoe-joint-residual-643.csv)

### 일부 레이어의 전문가 배치와 기존 요청의 준비 시간

앞쪽 L개 레이어만 전문가를 함께 실행한 뒤, 기존 요청의 남은 레이어와 출력 헤드를 끝내고 새 요청의 나머지를 실행했다. 경계 L=0은 같은 모델 셸의 기존 요청 우선 순차 실행이다. Granite는 모든 경계에서 direct slots를 사용했다. OLMoE는 함께 실행하는 레이어에서 expert scan을, 나머지 레이어에서는 direct slots를 사용했다. Laser는 서로 다른 서비스 목표를 위한 레이어 단위 스케줄링 선례다. [Laser](https://doi.org/10.1145/3774934.3786413)

두 개발 입력에서 HF 순차 direct의 기존 요청 준비 p95 중앙값에 1.25를 곱해 상한을 정했다. 16라운드의 최근접 순위 p95는 해당 반복에서 가장 느린 값이다. 반복별 p95의 중앙값이 상한 이내인 경계 중 전체 지연이 가장 짧은 경계를 고정했다. 0과 전체 깊이에서 얻은 준비 시간을 선형으로 보간한 대조도 두 모델에서 같은 경계를 골랐다. 두 새 입력과 독립 실행 두 번으로 검증했다. 표의 지연 감소는 같은 셸의 L=0 대비며, 토큰 사이 간격은 서로 연속한 실제 장치 준비 이벤트 사이의 p95다.

| 모델 | 선택 경계 L | 동결한 기존 요청 준비 상한 | 상한 준수, L=0 → 선택 → 전체 | 선택의 전체 지연 감소 | 토큰 사이 간격 p95 감소 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Granite | 12/24 | 12.721 ms | 16/16 → 8/16 → 0/16 | 2.64% | 7.34% |
| OLMoE | 8/16 | 20.267 ms | 16/16 → 15/16 → 0/16 | 4.47% | 3.93% |

같은 셸의 순차 실행 대비 최대 할당 피크는 Granite 591,360 B, OLMoE 640,512 B 늘었다. 기존 요청은 한 라운드에서 더 오래 기다려도, 라운드 전체가 빨라지면서 연속 토큰 간격은 줄 수 있다. 표는 GPU 실행 구간을 측정하며 클라이언트 서비스 수준 목표를 검증하지 않는다. 모든 검증의 FP16 로짓과 생성 토큰은 기준과 비트 단위로 일치했다. [Granite 개발](granite-prefix-development-577.csv) · [587](granite-prefix-validated-587.csv) · [593](granite-prefix-validated-593.csv) · [OLMoE 개발](olmoe-prefix-development-577.csv) · [587](olmoe-prefix-validated-587.csv) · [593](olmoe-prefix-validated-593.csv)

개발 입력의 모든 반복별 p95가 상한 이내여야 한다고 제한하면 두 모델 모두 6개 레이어를 골랐다. 세 번째 입력군에서 같은 셸의 순차 실행 대비 지연은 Granite 2.30%, OLMoE 3.42% 줄었다. 상한 준수는 Granite 7/8회, OLMoE 8/8회였다. 중앙값으로 고른 기존 경계는 동일 입력군에서 각각 4/8회와 8/8회였다. 이 측정에서 Granite의 위반은 한 번 남았고, OLMoE의 추가 보수성은 통과 횟수를 바꾸지 않았다. [Granite 613](granite-prefix-guarded-613.csv) · [OLMoE 613](olmoe-prefix-guarded-613.csv)

## 이후 레이어에 예약된 KV 공간을 프리필 작업 공간으로 재사용

한 요청의 모든 레이어 KV를 연속 버퍼에 예약한다. 각 레이어에서 attention이 현재 K/V를 채운 후, 이후 레이어가 아직 쓰지 않은 부분에 MoE의 FC1 활성값과 FC2 패널을 둔다. 같은 CUDA 스트림에서 해당 전문가 호출을 끝내고 다음 레이어가 자기 K/V를 쓴다. 이미 쓰인 KV와 attention에 노출되는 유효 prefix는 별도 영역이다. CUDA 가상 메모리 매핑으로 단계 사이 용량을 옮기는 Elastic KV Cache, 텐서 수명이 겹치지 않는 메모리를 공유하는 TVM 계획 및 부분 실행의 Pex가 인접 선행 연구다. [Elastic KV Cache](https://arxiv.org/abs/2608.23658) · [TVM USMP](https://github.com/apache/tvm-rfcs/blob/main/rfcs/0009_Unified_Static_Memory_Planning.md) · [Pex](https://arxiv.org/abs/2211.17246)

정렬 전용 작은 라우팅 경로에서 Granite 8 MiB, OLMoE 16 MiB까지 빌릴 수 있었고 두 모델의 2,048토큰 전체 할당 피크는 외부 버퍼를 쓴 같은 일정과 같았다. 1,024 및 4,088토큰에서도 출력 로짓과 후속 디코드 토큰, 전체 레이어의 K/V를 비트 단위로 확인했다. [Granite 2048](granite-kv-arena-647.csv) · [1024](granite-kv-arena-1024-653.csv) · [4088](granite-kv-arena-4088-653.csv) · [OLMoE 2048](olmoe-kv-arena-647.csv) · [1024](olmoe-kv-arena-1024-653.csv) · [4088](olmoe-kv-arena-4088-653.csv)

큰 라우팅 경로는 남은 KV 공간에 맞는 최대 묶음 2,048·1,024·512를 레이어마다 고르고, 모두 크면 작은 고정 일정으로 돌아간다. 두 큰 경로는 같은 묶음·패널·정렬·GEMM·병합을 실행하고 작업 공간의 주소만 다르게 했다. 별도 메모리 진단에서 전문가 호출 앞뒤의 피크를 나눠, 보통 경로의 최대치가 attention 등 다른 단계에서 발생하다가 큰 외부 버퍼를 쓰면 전문가 단계로 옮겨감을 확인했다.

| 모델 | 최대 빌린 공간 | 같은 일정의 전체 할당 피크, 외부 → KV 활용 | 같은 일정의 전체 지연 감소 | 기존 작은 균일 대비 지연 감소 |
| --- | ---: | ---: | ---: | ---: |
| Granite | 32 MiB | 2,830,214,656 → 2,812,945,408 B | 2.72% · 9/16쌍 | 49.67% · 16/16쌍 |
| OLMoE | 64 MiB | 14,219,613,696 → 14,202,344,448 B | −1.68% · 7/16쌍 | 59.91% · 16/16쌍 |

두 모델에서 같은 일정의 할당 피크 감소는 16.47 MiB였다. 모델별 예약 피크는 비교 경로에서 같았다. 작은 균일 대비 속도 차이에는 라우팅 묶음 변경이 포함된다. 같은 일정 비교의 지연 차이는 입력과 실행에 따라 달랐다. 두 모드 모두 프리필 로짓 및 이후 8개 디코드 스텝의 로짓·토큰·전체 KV가 기준과 비트 단위로 일치했다. [Granite 661](granite-kv-large-661.csv) · [667](granite-kv-large-667.csv) · [레이어 피크](granite-kv-large-667.layers.csv) · [OLMoE 661](olmoe-kv-large-661.csv) · [667](olmoe-kv-large-667.csv) · [레이어 피크](olmoe-kv-large-667.layers.csv)

Nsight로 한 입력에서 큰 묶음과 작은 고정 경로를 각 3회 비교했다. Granite는 병합 호출 384→96회, GPU 시간 합계 중앙값 708.928→329.315 µs였다. OLMoE는 256→56회였으나 GPU 시간 합계는 754.566→833.375 µs였다. 큰 묶음·패널을 맞춘 두 경로의 합계는 Granite 외부 323.871 µs, KV 활용 329.315 µs와 OLMoE 외부 833.767 µs, KV 활용 833.375 µs였다. [Nsight 원본 집계](kv-arena-combine-nsight.csv)

### 외부 작업 공간의 튜닝 대조

모델별로 위의 KV 활용 피크를 고정했다. 별도 개발 입력에서 384·512·768·1,024·1,536·2,048토큰과 4개 패널 폭으로, 선할당 또는 레이어별 지연 할당 KV의 외부 작업 공간을 탐색했다. 전체 할당 피크가 개발 반복 모두 상한 이내이고 프리필 중앙값이 가장 낮은 균일 후보를 각 KV 방식에서 하나씩 골랐다. 다른 두 검증 입력을 두 프로세스에서 실행했다.

| 모델 | KV 활용의 프리필 중앙값 | 최속 균일, 선할당 / 지연 할당 | 같은 큰 일정, 지연 할당 | 동결 상한 이내 |
| --- | ---: | ---: | ---: | ---: |
| Granite | 27.029 ms | 29.465 / 29.392 ms | 26.496 ms | 네 경로 각각 20/20 |
| OLMoE | 85.471 ms | 71.352 / 74.103 ms | 86.436 ms | 네 경로 각각 20/20 |

같은 큰 일정을 레이어별 지연 할당 KV에서 외부 작업 공간으로 실행했을 때도 상한을 맞췄고 지연은 두 모델에서 거의 같았다. OLMoE에서는 튜닝한 선할당 균일 정책이 KV 활용보다 16/16쌍에서 빨랐다. 따라서 고정 KV 버퍼 안의 배치 효과와 최적 실행 정책은 이 실험에서 다른 결론을 준다. [Granite 개발 677](granite-kv-catalog-development-677.csv) · [683](granite-kv-catalog-eval-683.csv) · [691](granite-kv-catalog-eval-691.csv) · [OLMoE 개발 677](olmoe-kv-catalog-development-677.csv) · [683](olmoe-kv-catalog-eval-683.csv) · [691](olmoe-kv-catalog-eval-691.csv)

### CUDA Graph 프리필에서 KV 버퍼 재사용

같은 고정 길이 프리필을 서로 다른 두 입력으로 A→B→A 재실행했다. 프리필 로짓과 첫 토큰, 모든 레이어의 KV, 그리고 뒤따르는 eager 디코드의 토큰·로짓·최종 KV를 기준과 비트 단위로 비교했다. 각 Graph가 고정 주소의 KV 한 세트를 보유하는 설정이다. PyTorch는 Graph별 전용 풀을 유지하며, Graph들이 메모리를 공유할 때에는 실행 순서와 결과의 수명을 관리해야 한다. [PyTorch Graph 메모리 관리](https://docs.pytorch.org/docs/2.15/notes/cuda.html#graph-memory-management)

| 모델 | 캡처 밖에 확보한 KV | 같은 일정 전용 풀, 외부 → KV 활용 | KV 활용 Graph 프리필 중앙값 | 가장 빠른 튜닝 균일의 전용 풀 / 시간 |
| --- | ---: | ---: | ---: | ---: |
| Granite | 96.375 MiB | 76 → 44 MiB | 26.270 ms | 44 MiB / 26.267 ms |
| OLMoE | 257 MiB | 154 → 90 MiB | 85.858 ms | 130 MiB / 72.702 ms |

같은 묶음과 패널을 쓰는 외부 대조의 중앙값은 Granite 26.216 ms, OLMoE 85.731 ms였다. 캡처마다 새 프로세스를 사용한 비교에서도 전용 풀의 감소량은 각각 32 MiB와 64 MiB였다. KV를 Graph 안에서 확보한 조건의 동일 일정 풀은 Granite 174→142 MiB, OLMoE 412→348 MiB였다. Granite에서는 튜닝 균일 경로도 같은 크기의 전용 풀에 들어갔다. OLMoE에서는 튜닝 균일이 빠르고 KV 활용이 풀을 적게 썼다. [Granite Graph 내 할당](granite-kv-arena-graph-709.csv) · [캡처 밖 KV](granite-kv-arena-graph-persistent-719.csv) · [OLMoE Graph 내 할당](olmoe-kv-arena-graph-709.csv) · [캡처 밖 KV](olmoe-kv-arena-graph-persistent-719.csv)

독립 캡처 원본은 [Granite 외부](granite-kv-arena-graph-arena_big_same_schedule-727.csv) · [Granite KV 활용](granite-kv-arena-graph-arena_big_borrow-727.csv) · [OLMoE 외부](olmoe-kv-arena-graph-arena_big_same_schedule-727.csv) · [OLMoE KV 활용](olmoe-kv-arena-graph-arena_big_borrow-727.csv)이다. 초기 Graph 실험은 [Granite 701](granite-kv-arena-graph-701.csv) · [OLMoE 701](olmoe-kv-arena-graph-701.csv)에 있다.

### 전용 풀 상한을 유지한 CUDA Graph 묶음 튜닝

Granite 44 MiB, OLMoE 90 MiB의 전용 풀 목표를 그대로 두고 다섯 패널 폭과 두 가지 라우팅 묶음 목록을 개발 입력에서 비교했다. 두 모델 모두 폭 256을 선택했다. 검증의 다른 두 입력과 독립 프로세스 두 번에서 같은 KV 활용 경로의 기존 구성과 비교했다.

| 모델 | 기존 → 튜닝 Graph 프리필 중앙값 | 쌍별 지연 감소 | 전용 풀 | 튜닝 균일 Graph |
| --- | ---: | ---: | ---: | ---: |
| Granite | 27.485 → 25.102 ms | 8.28% · 4/4쌍 | 44 MiB | 26.258 ms · 44 MiB |
| OLMoE | 86.291 → 79.787 ms | 7.28% · 4/4쌍 | 90 MiB | 72.750 ms · 130 MiB |

모든 모드는 같은 고정 목적지를 A→B→A로 재사용해 프리필 이후 8스텝까지 정확히 일치했다. 표의 시간은 두 고유 입력으로 계산했다. Granite는 기존 목록 2,048/1,024/512를, OLMoE는 2,048/1,536/1,024/768/512를 고정했다. [Granite 개발](granite-kv-graph-tuning-development-741.csv) · [743](granite-kv-graph-tuned-743.csv) · [751](granite-kv-graph-tuned-751.csv) · [OLMoE 개발](olmoe-kv-graph-tuning-development-741.csv) · [743](olmoe-kv-graph-tuned-743.csv) · [751](olmoe-kv-graph-tuned-751.csv)

### 실제 상한에서 유지할 수 있는 Graph 요청과 동시 프리필

서로 다른 프롬프트를 처리하는 Graph들을 하나의 격리 프로세스에 띄웠다. 요청마다 별도 고정 주소의 KV 목적지를 두고 모든 프리필을 먼저 재생했다. 그 상태에서 각 요청의 첫 로짓·토큰·전체 KV를 비교하고 라운드 로빈으로 8토큰을 더 디코드했다. 넉넉한 별도 프로세스의 FP16 해시를 기준으로 모든 디코드 출력과 최종 KV를 검증했다. 각 상한은 native CUDA allocator에 모델 로드 전 적용했다.

| 모델·상한 | Graph별 외부 | Graph별 KV 활용 | Graph별 튜닝 균일 | 공유 외부 공간 | 공유 Graph 풀 | 한 Graph와 KV 복사 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Granite · 3,200 MiB | 3 | 4 | 4 | 4 | 5 | 4 |
| OLMoE · 14,832 MiB | 3 | 4 | 3 | 4 | 5 | 4 |

값은 새 입력에서 3·4·5개를 각각 시험해 모든 출력을 확인한 가장 큰 요청 수다. 5개는 실험 범위의 끝이다. 앞선 OLMoE 14,688 MiB에서는 두 독립 대조가 4개 구성에서 모두 OOM이었고 공유 풀은 4개를 검증했다. 두 종류의 공유 공간과 KV 복사는 이 실험에서 직렬 재생했다. [첫 상한 원본](kv-graph-capacity.csv) · [새 입력과 좁은 상한](kv-graph-frontier.csv)

별도 조건에서는 각 요청의 Graph를 별개 CUDA 스트림에서 실행했다. Nsight에서 각 CUDA Graph 런치의 상관 ID를 이용해 GPU 커널을 연결했다. Granite의 커널 교차 구간은 48.391 ms였고 최대 네 Graph의 커널이 겹쳤다. 직렬 두 대조의 교차 시간은 0이었다. 비프로파일 실행 두 번에서 전체 4요청의 프리필 중앙값은 같은 스트림 수의 직렬 대조 112.58 ms에서 92.78 ms로 줄었고, 첫 요청 준비는 25.44 ms에서 90.15 ms로 늘었다. Graph 이후 디코드는 라운드 로빈으로 직렬 실행했다.

OLMoE의 초기 실험에서는 같은 스트림에서 캡처한 Graph를 서로 다른 스트림에 동시에 재생할 때 일부 출력이 일치하지 않았다. 타이밍 2회 중 1회에서 1/4개 요청이 일치했고 Nsight 실행에서는 0/4개가 일치했다. 직렬 대조는 두 모델에서 모두 일치했다. [초기 타이밍과 정확성](kv-graph-overlap-timing.csv) · [Graph 런치별 Nsight 교차](kv-graph-overlap-nsight.csv)

### 스트림별 캡처로 동시 재생의 정확성 복원

각 요청이 사용할 스트림에 워밍업·캡처·재생을 맞췄다. PyTorch 2.14.1은 cuBLAS 핸들과 스트림의 조합을 사용해 라이브러리 작업 공간을 관리한다. OLMoE는 동일한 14,832 MiB 상한에서 네 Graph를 유지하고, 직렬·동시·첫 요청 우선·높은 스트림 우선순위의 16회 실행에서 모두 로짓과 K/V 및 토큰이 일치했다. Granite의 3,200 MiB 상한에서는 스트림별 준비가 추가된 네 번째 캡처가 16회 모두 OOM이었다. [PyTorch cuBLAS 작업 공간 구현](https://github.com/pytorch/pytorch/blob/v2.14.1/aten/src/ATen/cuda/CublasHandlePool.cpp) · [스트림별 캡처 원본](kv-graph-owned-streams.csv) · [교차 시간](kv-graph-owned-nsight.csv)

OLMoE의 계측 제외 세 반복에서, 네 요청의 GPU 프리필 중앙값은 직렬 341.48 ms, 동시 349.48 ms, 첫 요청 우선 후 동시 352.03 ms, 높은 스트림 우선순위 336.29 ms였다. 첫 토큰 준비 중앙값은 각각 81.08, 338.56, 86.76, 139.51 ms였다. 첫 요청을 먼저 끝내는 방식은 직렬에 가까운 첫 준비 시간을 유지했다. 앞선 공유 캡처의 프로파일 정확성도 보관했다. [초기 공유 캡처 프로파일 정확성](kv-graph-overlap-nsight-checks.csv)

### 캡처된 새 요청 프리필과 진행 중인 디코드의 중첩

512토큰을 읽은 기존 요청 4개를 고정 KV 디코드 Graph로 실행하고, 새 2,048토큰 요청을 별도 프리필 Graph로 실행했다. 프리필과 디코드 각각의 워밍업·캡처·재생 스트림을 고정했다. 첫 라운드 이후 모든 조건이 같은 순서로 8개 후속 토큰을 처리했다. 디코드의 정확성 기준은 같은 고정 KV 경로의 eager 실행이며 프리필 기준은 일반 외부 작업 공간의 eager 실행이다.

| 모델 | 두 Graph의 실제 교차 | 기존 요청 먼저 제출 시 첫 라운드 / 전체 요청 지연 감소 | 새 요청 먼저 제출 시 첫 라운드 / 전체 요청 지연 감소 | 동일 일정 예약 피크 감소 |
| --- | ---: | ---: | ---: | ---: |
| Granite | 7.865–12.627 ms | 9.81% / 3.30% | 9.47% / 2.13% | 32 MiB |
| OLMoE | 10.977–16.752 ms | 2.93% / 0.88% | 1.37% / 0.53% | 64 MiB |

표의 지연은 KV 활용에서 같은 제출 순서의 직렬 대조에 대한 16쌍 중앙값이다. 직렬의 Graph 간 교차는 0이었다. 기존 요청 먼저 제출하면 Granite 기존 토큰 준비 지연은 135.28%, OLMoE는 283.88% 늘었다. 새 요청 먼저 제출하면 기존 토큰 준비는 각각 53.96%, 53.40% 빨라졌고 새 요청의 첫 토큰 준비는 각각 12.12%, 15.35% 늦었다. 저장 위치만 바꾼 비교에서 전체 할당 피크는 같았고 프리필 전용 풀의 차이가 요청 전체 예약 피크에 반영됐다.

두 입력과 두 반복 순서에서 모든 구성의 전체 디코드 로짓·토큰·최종 KV를 별도 검증했다. 최초 CSV의 일부 타이밍 행은 구성 검증을 나타낸다. OLMoE의 120개 행은 계측 직후 실제 요청의 최종 KV·토큰·로짓 해시도 일치했다. [Granite KV 활용 757](granite-mixed-graph-arena_big_borrow-757.csv) · [761](granite-mixed-graph-arena_big_borrow-761.csv) · [같은 일정 외부 757](granite-mixed-graph-arena_big_same_schedule-757.csv) · [761](granite-mixed-graph-arena_big_same_schedule-761.csv) · [OLMoE KV 활용 757](olmoe-mixed-graph-arena_big_borrow-757.csv) · [761](olmoe-mixed-graph-arena_big_borrow-761.csv) · [같은 일정 외부 757](olmoe-mixed-graph-arena_big_same_schedule-757.csv) · [761](olmoe-mixed-graph-arena_big_same_schedule-761.csv) · [Nsight](kv-mixed-graph-nsight.csv)

221184와 229376의 새 입력에서 두 시드로 반복했다. 두 배치 위치에 걸친 모델별 160개 타이밍·메모리 행과 별도 Nsight 16개 행 모두 실제 재생 직후 최종 KV·토큰·로짓이 일치했다. KV를 활용한 경로의 새 요청과 기존 디코드 첫 라운드는 Granite에서 제출 순서별로 10.61%와 10.33%, OLMoE에서 2.57%와 3.99% 짧았다. 전체 요청 시간의 감소는 각각 2.24%와 3.03%, 1.56%와 2.23%였다. Nsight에서 동시 재생의 실제 커널 교차 구간은 Granite 7.66–9.98 ms, OLMoE 10.24–15.31 ms였다. 직렬에서는 두 모델 모두 0이었다. [Granite KV 활용 783](granite-mixed-graph-arena_big_borrow-783.csv) · [787](granite-mixed-graph-arena_big_borrow-787.csv) · [외부 783](granite-mixed-graph-arena_big_same_schedule-783.csv) · [787](granite-mixed-graph-arena_big_same_schedule-787.csv) · [OLMoE KV 활용 783](olmoe-mixed-graph-arena_big_borrow-783.csv) · [787](olmoe-mixed-graph-arena_big_borrow-787.csv) · [외부 783](olmoe-mixed-graph-arena_big_same_schedule-783.csv) · [787](olmoe-mixed-graph-arena_big_same_schedule-787.csv) · [Nsight](kv-mixed-graph-validated-nsight.csv) · [계측 중 정확성 Granite](granite-mixed-graph-profile-791.csv) · [OLMoE](olmoe-mixed-graph-profile-791.csv)

### FC1 활성값과 FC2 패널의 분리 배치

같은 토큰 묶음의 FC1 활성값과 FC2 패널은 FC2 실행 중 함께 살아 있다. 기존에는 둘을 함께 다음 레이어의 미기록 KV에 넣거나, 두 공간을 모두 외부에서 할당했다. 분리 배치에서는 각 후보 묶음에 대해 두 작업 공간이 KV와 외부 메모리 중 어디에 들어가는지 계산한다. 외부 한도 안에 드는 가장 큰 묶음을 선택하고, 그 묶음에서는 외부 할당이 가장 적은 배치를 택한다. 두 배치 모두 같은 라우팅, 전문가 연산, 순서가 고정된 병합을 실행한다.

| 모델 | 외부 한도 | 분리하지 않는 Graph → 분리 Graph | 전용 풀 | 같은 묶음을 외부에 배치한 풀 |
| --- | ---: | ---: | ---: | ---: |
| Granite | 4.5 MiB | 24.904 → 24.317 ms | 44 MiB | 68 MiB |
| Granite | 16 MiB | 23.525 → 22.957 ms | 44 MiB | 68 MiB |
| OLMoE | 8.5 MiB | 79.301 → 78.024 ms | 90 MiB | 130 MiB |
| OLMoE | 16 MiB | 76.453 → 75.270 ms | 90 MiB | 130 MiB |

표는 두 고유 입력에서 따로 계산한 중앙값이다. 모든 조합에서 A→B→A로 같은 주소에 재생했고 프리필 로짓·토큰과 모든 KV, 후속 8토큰이 일치했다. 16 MiB 분리 배치는 Graph 예약량을 늘리지 않았고, Granite의 Graph 캡처 및 eager 할당 피크는 492,032 B 늘었다. 나머지 세 조합은 각 모델 내 할당 피크도 같았다. Eager에서 분리하지 않는 모드 대비 병합 호출 수는 네 조건 모두 16회 줄었다. 같은 묶음의 외부 배치는 이 단계의 실행 시간을 따로 비교하기 위한 대조다. [Granite 4.5 MiB Graph](granite-kv-graph-split-4.5-777.csv) · [16 MiB Graph](granite-kv-graph-split-16-777.csv) · [Eager 4.5 MiB](granite-kv-split-4.5-773.csv) · [16 MiB](granite-kv-split-16-773.csv) · [OLMoE 8.5 MiB Graph](olmoe-kv-graph-split-8.5-777.csv) · [16 MiB Graph](olmoe-kv-graph-split-16-777.csv) · [Eager 8.5 MiB](olmoe-kv-split-8.5-773.csv) · [16 MiB](olmoe-kv-split-16-773.csv)

### 별도 스트림 캡처의 반복과 cuBLAS 작업 공간 대조

Granite 3,904 MiB와 OLMoE 15,872 MiB에서 요청마다 스트림을 분리해 4개 프롬프트를 동시에 유지했다. 각 모델의 16개 실행에서 프리필과 후속 디코드가 모두 일치했다. Granite에서 높은 스트림 우선순위는 전체 네 요청의 프리필 벽시계 시간 109.29 ms를 85.26 ms로 줄였고, 가장 이른 요청 준비는 25.42 ms에서 51.82 ms로 늘었다. OLMoE에서는 각각 355.50→335.13 ms와 88.76→142.22 ms였다. 각 모델의 직렬 대조에서는 Nsight의 Graph 교차가 0이었으며, 높은 우선순위에서는 각각 55.56 ms, 136.27 ms가 겹쳤다. [원본 실행](kv-graph-validated-streams.csv) · [Nsight](kv-graph-validated-nsight.csv)

OLMoE의 14,832 MiB 대조에서는 cuBLAS와 cuBLASLt 작업 공간을 모두 0 B로 고정하고 그 설정에서 정확성 기준을 새로 생성했다. 공유 캡처와 별도 캡처, 직렬과 동시 재생의 조합을 두 번씩 실행해 8/8이 일치했다. 기본 작업 공간의 공유 캡처에서 발견한 불일치를 진단하는 조건이다. [원본](olmoe-graph-zero-blas-workspace.csv) · [NVIDIA의 cuBLAS 재현성 조건](https://docs.nvidia.com/cuda/archive/12.8.1/cublas/index.html#results-reproducibility)

### 디코드의 FC1·FC2 디스패치 독립 선택

FC1과 FC2에 `direct_slots`, `expert_scan`, `first_slot`을 각각 지정해 9개 조합을 시험했다. 두 단계가 달라도 활성값과 결과를 원래 top-k 순서의 슬롯에 기록한다. 실제 모델에서 B1·B4는 512토큰, B8은 256토큰의 KV를 채운 뒤 12스텝을 실행했다. 개발 입력에서 단계별 선택과 M 타일을 고르고, 별도 입력 두 개와 시드 두 개에서 검증했다.

| 모델 | 배치 | 같은 M 타일 지연 감소 | 각 경로에 고른 M 타일 지연 감소 |
| --- | ---: | ---: | ---: |
| Granite | 1 / 4 / 8 | −1.77% / −0.49% / −0.28% | −1.89% / −0.95% / −0.05% |
| OLMoE | 1 / 4 / 8 | −0.03% / −0.04% / −0.07% | −1.25% / +0.84% / −0.60% |

각 값은 FC1·FC2에 동일한 디스패치를 사용한 개발 선택을 기준으로 비교한 16쌍의 중앙값이며, 음수는 지연 증가다. 선택한 대조군의 할당 피크는 모든 쌍에서 같았다. 전체 모델 3,504개 행과 실제 라우팅 및 가중치를 사용한 전문가 단계 360개 행이 일치했다. OLMoE B4의 작은 차이는 동일 타일 조건에서는 재현되지 않아 단계별 디스패치의 속도 우위는 확인하지 못했다. [Granite 전문가 단계](granite-slot-stages-797.csv) · [809](granite-stage-dispatch-809.csv) · [811](granite-stage-dispatch-811.csv) · [OLMoE 전문가 단계](olmoe-slot-stages-797.csv) · [809](olmoe-stage-dispatch-809.csv) · [811](olmoe-stage-dispatch-811.csv)

### 같은 전문가 타일에 프리필과 디코드 배정

한 전문가에 프리필 행이 (p)개 있고 M 타일의 마지막 부분에 빈 행이 있으면, 같은 전문가로 향하는 기존 요청의 디코드 행을 그곳에 넣는다. 프리필의 정렬 결과와 디코드의 원래 top-k 슬롯을 따로 유지한다. 두 프로젝션은 서로 다른 입력 주소에서 로드하고, 병합은 두 요청 집합의 가중치를 원래 순서로 읽는다. `virtual_joint_tiles`에서는 프리필 라우팅 메타데이터를 쓰는 커널이 디코드 슬롯의 전문가별 비트마스크와 통합 오프셋도 계산한다. 두 프로젝션이 이를 읽으므로 각 후보 타일에서 디코드 ID를 다시 스캔하지 않는다. 공동 정렬과 실행하는 M 타일 수가 같으며, 별도 입력을 사용하는 공동 정렬도 대조했다. [Sarathi-Serve의 프리필·디코드 동시 배치](https://www.usenix.org/conference/osdi24/presentation/agrawal) · [MegaBlocks의 전문가 타일](https://arxiv.org/abs/2211.15841)

실제 WikiText 프리필과 512토큰 KV가 있는 네 요청의 디코드 라우팅에서, M=32의 1,024토큰 묶음은 각 조합의 디코드 행 중 평균 Granite 92.85%, OLMoE 96.11%를 기존 타일에 넣을 수 있었다. 같은 디코드 스텝을 여러 프리필 묶음의 후보로 각각 분석했으므로 이 수치는 실제 처리한 고유 디코드 토큰의 비율과 구별된다. [Granite 타일 기회 원본](granite-mixed-expert-tile-opportunities-827.csv) · [OLMoE 타일 기회 원본](olmoe-mixed-expert-tile-opportunities-827.csv)

| 모델 · 프리필 토큰 · M | 공동 정렬 전체 연결 | 공동 정렬 ID만 연결 | 통합 오프셋으로 타일 선택 | ID만 연결 대비 쌍별 중앙값 |
| --- | ---: | ---: | ---: | ---: |
| Granite · 1,024 · 32 | 328.43 µs | 335.91 µs | 315.22 µs | 6.77% 감소 · 6/6 |
| Granite · 2,048 · 32 | 526.54 µs | 520.53 µs | 507.01 µs | 2.67% 감소 · 6/6 |
| OLMoE · 1,024 · 32 | 1,802.54 µs | 1,777.15 µs | 1,845.80 µs | 1.94% 증가 · 2/6 개선 |
| OLMoE · 2,048 · 32 | 2,361.86 µs | 2,440.27 µs | 2,166.39 µs | 8.17% 감소 · 4/6 |

첫 프리필 묶음과 첫 디코드 스텝에서, 두 입력의 처음·중간·마지막 레이어 전문가를 재생한 개발 측정이다. 표에는 요청 전체 지연이 포함되지 않는다. 모델마다 252개 행에서 독립 전문가 실행과 동일한 FP16 결과를 확인했다. OLMoE의 256토큰 묶음에서도 공동 정렬이 더 빨랐다. 2,048토큰의 통합 오프셋 경로는 ID만 연결한 대조보다 추가 할당 피크를 두 모델에서 131,584 B 줄였다. [Granite 전문가 단계](granite-mixed-expert-tiles-827.csv) · [OLMoE 전문가 단계](olmoe-mixed-expert-tiles-827.csv)

## 재현

[체크포인트와 입력 준비](../../README.ko.md#재현) 후 저장소 루트에서 실행한다. 모델 경로와 출력을 바꾸어 두 체크포인트에 적용할 수 있다.

```bash
export PYTHONPATH=.
corpus=results/local/granite-input/wikitext-2-raw-v1/test-00000-of-00001.parquet
model=results/local/granite-input/model
out=results/local/serving
mkdir -p "$out"
python -m experiments.compact_moe_route.bench_decode_workspace \
  "$model" "$corpus" "$out/granite-decode-401.csv" --steps 16 --seed 401
python -m experiments.compact_moe_route.bench_serving_workspace \
  "$model" "$corpus" "$out/granite-service-419.csv" --fallback-mib 4.5 \
  --fallback-width 128 --block-m 32 --seed 419
```

디코드 독립 실행은 시드 409, 서빙 독립 실행은 시드 431을 사용했다. OLMoE는 `results/local/olmoe-input`, `--fallback-mib 8.5 --fallback-width 256 --block-m 16`이다.


고정 캐시와 CUDA Graph 비교는 별도 실행이다.

```bash
python -m experiments.compact_moe_route.bench_decode_graph \
  "$model" "$corpus" "$out/granite-graph-443.csv" --steps 16 --seed 443
```

독립 실행은 시드 449를 썼다.


정렬 없는 경로의 경계 검사, 실측 전문가 커널 및 전체 디코드 재현 명령이다.

```bash
python -m experiments.compact_moe_route.check_decode_slots
python -m experiments.compact_moe_route.bench_decode_kernels \
  "$model" "$corpus" "$out/granite-slot-kernels-491.csv"
python -m experiments.compact_moe_route.bench_decode_workspace \
  "$model" "$corpus" "$out/granite-slots-479.csv" --steps 16 --seed 479 --compare-slot-dispatch
```

두 CUDA 스트림의 할당 재검증은 `bench_serving_overlap`에 원본 서빙의 `*.layers.csv`를 주고 `--limit-from-overlap --seed 503`으로 실행했다. 기존 상한과 비교할 때에는 `--limit-bytes 2909455872`(Granite) 또는 `--limit-bytes 14453003776`(OLMoE)를 사용한다. Nsight는 `--nsight --repeats 2 --seed 467`을 추가하고, 결과 SQLite 두 개를 `summarize_serving_overlap`에 전달해 집계했다.

슬롯 디코드와 레이어별 프리필의 조합은 `bench_serving_workspace`에 `--loads 4 --decode-dispatch direct_slots expert_scan first_slot --seed 509`를 추가했다. 독립 실행은 시드 521을 사용했다.

슬롯 경로의 고정 캐시 비교는 `bench_decode_graph`에 `--profiles 1:512 4:512 --slot-methods direct_slots expert_scan first_slot --seed 527`을 추가했다.

첫 CUDA 스트림을 바꾸려면 `bench_serving_overlap`에 `--arrival-first-submit --limit-from-overlap --seed 541`을 지정한다. Nsight 교차 집계의 시드는 547이다. KV 스트림 소유권 비교는 `--compare-cache-ownership --limit-from-overlap --seed 551`을 지정한다.

FC2와 병합의 합성 입력 대조는 `python -m experiments.compact_moe_route.bench_decode_fused_combine "$out/fc2-combine-fusion-529.csv"`로 실행했다.

KV 소유권의 새 입력 검증에는 저장된 상한을 `--limit-bytes`와 `--active-limit-bytes`로 주고 `--compare-cache-ownership --offsets 143360 151552 --seed 569`를 사용했다. 두 상한은 Granite 2927077376/2927077376, OLMoE 14470937088/14521564672 B다.

KV 길이가 다른 요청은 `python -m experiments.compact_moe_route.bench_serving_joint_experts "$model" "$corpus" "$out/granite-joint-557.csv" --seed 557`로 실행했다. 독립 비교는 시드 563, 단일 복사와 전문가 코호트 경계 대조는 `--fused-packing --cohort-coalescing --seed 571`을 사용했다.

부분 배치는 `bench_serving_joint_experts`에 `--offsets 155648 163840 --prefix-cuts 0 2 4 6 8 12 18 24 --seed 577`을 추가해 개발 입력에서 비교했다. OLMoE는 `--prefix-method expert_scan --prefix-cuts 0 1 2 4 6 8 12 16`을 사용했다. 검증은 같은 경계 목록에 `--calibration`으로 해당 모델의 개발 CSV를 넘기고 `--offsets 172032 180224`와 시드 587, 593을 주었다.

두 코호트의 입력을 연결하지 않는 전체 모델 실험은 `--virtual-cohorts --offsets 188416 196608 --seed 601`이다. 레이어 실험은 `python -m experiments.compact_moe_route.bench_joint_expert_kernels "$model" "$corpus" "$out/granite-joint-kernels-599.csv"`로 재현한다. 같은 명령에 `--nsight`를 주어 CUDA Profiler API 범위를 캡처하고 `summarize_joint_expert_kernels`에 SQLite를 전달한다.

연결 제거 재현의 독립 시드는 607이며 오프셋은 204800과 212992다. 부분 배치의 엄격한 개발 기준은 기존 개발 CSV를 그대로 사용하고 `--guard-trial-p95 --offsets 221184 229376 --seed 613`을 추가했다.

KV 저장 방식 대조에는 같은 상한과 레이어 manifest로 `--compare-cache-ownership --offsets 188416 196608 --kv-storage dynamic` 또는 `append`를 지정했다. 시드는 617이다. 완료 후 블록 스냅샷은 시드 619에 `--snapshot-pending --repeats 1`을 더했다.

잔차 융합 전체 실험은 `bench_serving_joint_experts --fused-residual --offsets 237568 245760`에 시드 641과 643을 주었다. 레이어 Graph는 `bench_joint_expert_kernels --fused-residual --seed 631`이고, Nsight는 같은 명령에 `--nsight`를 추가했다.

실제 할당 상한의 독립 실행은 `bench_serving_hard_cap`으로 수행했다. 같은 체크포인트·corpus와 419 레이어 manifest를 주고 먼저 `--oracle-mode --execution prefill_first`로 기준을 만든다. 이후 동일 오프셋에서 `--cap-mib`와 해당 CSV의 `--oracle`을 주고 각각 `--execution streams_overlap` 또는 `streams_overlap_local`을 지정했다. 개발 오프셋은 102400, 검증은 188416과 196608이다.

초기 KV 해제 이력은 OLMoE에서 `--trace-kv-retirement --repeats 1 --seed 659`로 수집했다. 낮은 상한 실험은 development 구간에 Granite 2816/2832/2856 MiB, OLMoE 13856/13904/14016 MiB를 적용한 뒤 가장 낮게 두 정책이 모두 검증을 통과했던 기존 상한으로 독립 입력을 비교했다.

나중 레이어의 KV 저장소 실험은 `python -m experiments.compact_moe_route.bench_kv_arena_workspace`에 모델·corpus·출력과 Granite `--low-mib 4.5 --high-mib 9 --panel-width 512 --block-m 32`, OLMoE `--low-mib 8.5 --high-mib 18 --panel-width 1024 --block-m 16`를 지정했다. 큰 묶음과 레이어 피크는 `--large-windows 2048 1024 512 --audit` 및 시드 661, 667이다. Nsight는 `--audit` 대신 `--nsight --seed 673 --repeats 3`을 주고 `summarize_output_workspace_trace`에 SQLite를 전달했다.

CUDA Graph 프리필은 `python -m experiments.compact_moe_route.bench_kv_arena_graph`에 모델·corpus·출력 및 같은 패널 인수를 준다. 튜닝 비교는 `--offsets 204800 212992 --decode-steps 8 --catalog-reference`에 개발 CSV를, `--peak-cap-bytes`에는 위 개발 상한을 지정한다. 시드 709와 719를 사용하며 719에는 `--persistent-kv`를 준다. 727은 `--modes`로 각 대조 하나만 넘긴 독립 프로세스다.

동시 유지 실험은 `python -m experiments.compact_moe_route.bench_kv_graph_capacity`에서 `--oracle-mode --slots 5`로 기준 해시를 만든 뒤, 같은 시작 오프셋에서 `--oracle`로 읽고 `--slots` 및 `--cap-mib`를 고정해 독립 프로세스로 실행했다. 표의 새 입력 오프셋은 204800이다. 초기 Nsight 실험은 `--replay`와 `--capture-streams shared --profile-replay`를 주었고, Graph 노드 추적 SQLite를 `summarize_kv_graph_overlap`으로 집계했다.

Graph 묶음 튜닝에서는 741 개발 실행에 `--windows`로 두 목록을 각각 주고 `--panel-width`를 탐색했다. 검증은 오프셋 237568과 245760에서 선택한 목록을 고정하고 `--persistent-kv`로 재실행했다. 이전 구성의 별도 비교는 `--modes arena_big_borrow`를 사용했다.

혼합 프리필·디코드는 `bench_kv_graph_mixed_service`에 같은 모델과 패널 설정, `--prefill-mode arena_big_borrow` 또는 `arena_big_same_schedule`, 시드 757과 761을 주었다. Nsight는 `--nsight --seed 769 --repeats 2`로 노드를 캡처해 `summarize_kv_graph_overlap`으로 집계했다.

분리 배치의 Eager 실행은 `bench_kv_arena_workspace`에 `--panel-width 256 --large-windows 2048 1536 1024 768 512 --split-workspace-mib 16 --offsets 237568 245760 --seed 773 --audit`를 주었다. 작은 한도는 Granite 4.5 MiB, OLMoE 8.5 MiB다. Graph는 `bench_kv_arena_graph`에서 `--windows 2048 1536 1024 768 512 --split-workspace-mib 16 --persistent-kv --decode-steps 8 --seed 777 --modes arena_big_borrow arena_unsplit_budget arena_split_borrow arena_split_same_schedule`로 재생했다. cuBLAS 대조는 `bench_kv_graph_capacity`의 기준과 두 재생 조건 모두에 `--blas-workspace-bytes 0`을 주었다.

디코드 단계별 선택은 `bench_decode_workspace --stage-dispatch --steps 12 --offsets 155648 163840 172032`에 두 시드 809와 811을 주었다. 전문가 단계는 `bench_decode_kernels --stage-dispatch --block-m 16 --offsets 143360 151552 --seed 797`이다.

타일 여유 행 분석은 `bench_prefill_decode_tile_capacity`에 두 모델의 작업 공간 인수와 `--offsets 270336 278528`을 준다. 전문가 Graph 대조는 `--decode-steps 1 --window 256 1024 2048 --expert-output <출력 CSV>`를 더했다.
