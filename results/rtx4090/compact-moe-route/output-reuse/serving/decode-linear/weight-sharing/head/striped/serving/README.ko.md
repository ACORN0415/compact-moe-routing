# 같은 가중치 저장소를 재배치한 OLMoE 전체 모델 대조

RTX 4090에서 OLMoE의 독립 FP16 어휘 가중치 196.5 MiB를 256개 출력 행씩 재배치해 기존 GPU 저장소로 복사했다. 그 가중치의 추가 상주 사본은 없다. 변환 구간에서 추가 native 할당 피크는 1 MiB, GPU 동기화를 포함한 변환 시간은 1.40–1.42 ms였다. 기존 계산을 먼저 실행해 기준 출력을 저장한 뒤 재배치하고, 새 프리필의 어휘 출력층과 기존 요청의 어휘 출력층에 같은 물리 배치를 사용했다. 어휘 가중치와 입력 임베딩이 묶인 Granite 두 모델은 [격리된 출력층 실험](../README.ko.md)에 포함했다.

| OLMoE 업무 · SM | 경로 | 새 첫 토큰 | 기존 두 번째 토큰 | 재생 native 예약 피크 | 전체 프로세스 NVML 피크 |
|---|---|---:|---:|---:|---:|
| ToolAgent · 96/32 | 원래 어휘 호출 | 59.93 ms | 76.19 ms | 15,186 MiB | 16,280 MiB |
| ToolAgent · 96/32 | 기존 4행 커스텀 | 60.31 ms | 76.58 ms | 15,186 MiB | 16,276 MiB |
| ToolAgent · 96/32 | 재배치 후 스칼라 | 60.35 ms | 75.24 ms | 15,186 MiB | 16,276 MiB |
| ToolAgent · 96/32 | 재배치 후 벡터 | 62.00 ms | 75.73 ms | 15,186 MiB | 16,276 MiB |
| Conversation · 공유 | 원래 어휘 호출 | 67.36 ms | 93.19 ms | 15,336 MiB | 16,400 MiB |
| Conversation · 공유 | 기존 4행 커스텀 | 68.67 ms | 92.46 ms | 15,336 MiB | 16,400 MiB |
| Conversation · 공유 | 재배치 후 스칼라 | 64.80 ms | 87.55 ms | 15,336 MiB | 16,412 MiB |
| Conversation · 공유 | 재배치 후 벡터 | 66.56 ms | 91.42 ms | 15,336 MiB | 16,400 MiB |

프리필 본체는 네 경로에서 공통이고, 기존 요청의 Q/K/V/O는 같은 두 요청 커스텀 투영을 사용했다. 재배치한 어휘 경로는 신규 프리필에 한 행, 기존 요청에 CTA당 여덟 행을 사용했다. ToolAgent의 마지막 두 행은 마스킹한다. 각 경로를 독립 프로세스에서 두 입력·두 제출 순서로 실행했다. 절대 지연은 경로별 32회의 중앙값이고, 10 ms 간격으로 샘플링한 NVML 피크에는 가중치 로드 및 검증도 들어 있다. 변환은 타이밍 재생 전에 실행했다. [시간과 설정별 피크](summary.csv) · [샘플 원본](nvml-samples.csv.gz)

같은 주소에서 입력 A→B→A를 실행해 FP16 전체 logits, KV, 토큰과 보호값을 원래 체크포인트와 비교했다. 두 입력마다 네 경로의 기준 해시가 일치했고, 시간 재생 256회의 토큰도 일치했다. [ToolAgent 원본](toolagent.csv.gz) · [Conversation 원본](conversation.csv.gz) · [실행 상태](status.csv)

`e14bbce`에 `git apply --unidiff-zero experiment.patch`를 적용하고 [어휘 출력층 전체 모델 비교](../../serving/README.ko.md)와 같은 공통 인자로 실행한다. 원래 어휘 호출은 별도 옵션 없이, 기존 커스텀은 `--decode-head-rows 4`, 재배치 경로는 `--decode-head-rows 8 --decode-head-load striped_scalar|striped_vector`를 사용한다. 시나리오별 native 상한은 표와 같고, ToolAgent에는 `--decode-sms 32`를 지정한다.
