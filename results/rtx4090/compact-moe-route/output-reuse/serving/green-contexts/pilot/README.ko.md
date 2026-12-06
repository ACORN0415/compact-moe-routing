# RTX 4090에서 Green Context로 분리한 실제 Granite 실행

RTX 4090의 128개 SM을 프리필과 디코드에 배정했다. CUDA 12.6 드라이버의 Green Context를 사용했다. B1과 B2를 같은 디코드 파티션에서 실행했고, 두 일반 CUDA 스트림과 비교했다. 프리필과 디코드 모두 기존 FP16 연산을 사용했고, 프리필의 마지막에서 두 번째 층에는 동일한 밀집 전문가 경로를 적용했다. SM 분할은 Bullet, DuetServe 및 SGLang의 PD-Multiplexing에 선례가 있다. [CUDA 12.6 Green Context](https://docs.nvidia.com/cuda/archive/12.6.1/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html) · [Bullet](https://arxiv.org/html/2504.19516v2) · [DuetServe](https://arxiv.org/abs/2511.04791) · [SGLang](https://www.lmsys.org/blog/2025-09-28-pdmux/)

128개 SM을 96/32, 64/64, 32/96으로 자르고 양쪽에서 Triton의 실제 SM 번호를 수집했다. 드라이버 Graph로 Triton, Torch 원소 연산, cuBLAS를 실행한 9개 비교에서 두 SM 집합은 겹치지 않았고 원소 연산 및 cuBLAS가 전체 SM 기준과 일치했다. Torch Graph를 만들 때 해당 Green Context를 current로 두었고, 종료 전에 같은 context에서 Graph를 해제했다. 이 해제 순서가 없던 최초 캡처는 결과 검증 뒤 프로세스 종료 중 오류가 났다. [재생한 GPU 파티션](probe.csv) · [초기 캡처 상태](context-status.csv)

| 프리필 / 디코드 SM | 신규 TTFT | 기존 첫 토큰 | 기존 두 번째 토큰 | 기존 요청 최대 토큰 간격 |
|---|---:|---:|---:|---:|
| 두 스트림 모두 128개 사용 가능 | 14.88 ms | 27.11 ms | 46.03 ms | 18.85 ms |
| 96 / 32 | 12.58 ms | 24.72 ms | 45.55 ms | 20.80 ms |
| 64 / 64 | 14.21 ms | 22.27 ms | 45.72 ms | 23.53 ms |
| 32 / 96 | 21.87 ms | 21.42 ms | 39.59 ms | 18.16 ms |

Granite 3.0 1B A400M Instruct의 실제 가중치와 [Mooncake Conversation](../../private-kv-tail/live-wave/granite/README.ko.md)에서 가져온 512+386토큰 추가, 기존 요청 여덟 개를 사용했다. 독립 입력 두 개와 GPU 제출 순서 두 가지의 탐색 시간 80개에서 공개 토큰이 일치했다. 두 제출 순서 각각의 A→B→A 재생에서 새 요청과 기존 두 디코드의 FP16 logits, 쓰기 완료 KV 및 보호값도 eager 기준과 일치했다. 네 독립 프로세스가 같은 3,508 MiB native 상한에서 캡처·재생 최대 예약량 3,452 MiB, 캡처 최대 할당량 3,545,952,256 B를 기록했다. 표는 조건당 20개 중앙값이다. [실행 원본](model-status.csv)

`e14bbce`에 `git apply --unidiff-zero experiment.patch`를 적용한다. 모델은 `bench_private_tail_wave MODEL CORPUS OUTPUT --scenario granite_conversation --policy control --dense-expert --native-cap-mib 3508 --blocks 5 --offsets 216064 258048`로 실행하고 분할은 `--decode-sms 32|64|96`을 추가한다. 마이크로 비교는 `bench_green_stream_probe --capture-mode driver --operations triton|pointwise|blas --decode-sms 32|64|96`이다. 설치된 CUDA Python 바인딩과 CUDA 12.6 드라이버를 사용했다.

같은 96/32 배정을 독립 입력의 Granite 두 모델과 OLMoE에 적용했다. 여섯 조건 모두 새 요청과 기존 요청의 두 번째 토큰 중앙값을 앞당겼으며, 일부 조건에서 기존 요청의 토큰 간격은 늘었다. [독립 입력 원본과 프로세스 메모리](../holdout/README.ko.md)
