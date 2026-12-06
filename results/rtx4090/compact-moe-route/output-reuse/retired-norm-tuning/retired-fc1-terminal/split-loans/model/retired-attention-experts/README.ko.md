# 어텐션 이후의 활성값 두 개를 전문가 작업 공간으로 사용

프리필의 잔차 합산 뒤에는 그 레이어에 들어온 은닉 상태와 어텐션 출력 투영값의 마지막 읽기가 끝난다. 두 저장 공간을 FC1에서 정렬한 행의 서로 다른 부분에 배치한다. FC2에는 이후 읽기가 끝난 정규화 행이나 남은 공간을 사용한다. 원래 은닉 상태만 빌리는 일정도 함께 측정했다. [실험 패치](experiment.patch)

## RTX 4090의 OLMoE FP16 예비 검증

두 WikiText 입력을 사용했다. 각 모드의 첫 두 레이어에서 FC1·FC2 중간값을 비교하고, A→B→A 그래프 재생으로 마지막 로짓·토큰·유효 KV를 검증했다. 18개 독립 구성의 입력별 기록 36개가 정확히 일치했다. 새 할당 주소를 쓰는 분할 대조와 연속 버퍼 대조도 포함했다. [입력별 원본](smoke.csv) · [실행 상태](smoke-status.csv)

| 프리필 토큰 | 토큰 묶음 | 기존 저장 공간을 빌리는 방식 | 전용 전문가 할당 B | 새 버퍼 두 개 분할 대조 B | 모델 eager 추가 피크 B |
|---:|---|---|---:|---:|---:|
| 2,048 | 1,024 × 2 | 은닉 상태 + 어텐션 출력 | 33,280 | 16,810,496 | 76,595,712 |
| 4,096 | 2,048 × 2 | 은닉 상태 + 어텐션 출력 | 66,048 | 33,620,480 | 153,190,912 |
| 4,096 | 1,024 × 4 | 은닉 상태 + 어텐션 출력 | 33,280 | 해당 없음 | 153,158,144 |

전용 바이트는 해당 레이어에서 새로 할당한 전문가 임시 버퍼와 라우팅 맵을 합한 값이다. 재사용 경로의 바이트는 UInt16 맵 두 개와 Int32 오프셋의 할당 크기다. 두 묶음에서 재사용과 동일 분할 대조의 FC1·FC2·병합 호출은 레이어당 2·12·10회였다. 네 묶음의 연속 버퍼 대조는 33,587,712바이트를 사용했다. 같은 토큰 수와 묶음의 대조들은 표의 전체 eager 추가 피크를 그대로 보였다. 입력마다 한 번 실행한 지연은 원본에 기록했다. 반복 지연, 독립 상한, 서빙 대조를 별도로 확인한다.

## 2,048토큰 전체 프리필의 쌍별 지연

두 입력에서 모드마다 12블록을 교차 재생했다. 시간 단축은 쌍별 변화의 중앙값이며 양수는 후보가 빠른 경우다. 같은 대조를 같은 블록에서 다시 캡처해 절대 변동 중앙값도 기록했다. [쌍별 요약](paired.csv) · [360개 원본 시간 기록](paired-raw.csv) · [실행 상태](paired-status.csv)

| 대조 → 후보 | 지연 단축 ms | 지연 단축 % | 개선 쌍 | 대조 재실행 변동 ms |
|---|---:|---:|---:|---:|
| 기존 8.5 MiB 세 묶음 → 전용 FC1·FC2 버퍼 없는 두 묶음 | 18.55 | 18.29% | 24/24 | 2.24 |
| 전용 FC1·FC2 버퍼 없는 두 묶음 → 512열 외부 패널을 추가한 두 묶음 | −2.57 | −3.11% | 8/24 | 2.06 |
| 같은 두 묶음·512열 패널의 새 분할 버퍼 → 기존 두 버퍼 재사용 | 0.34 | 0.40% | 13/24 | 2.29 |
| 해제 후 연속 버퍼에 쓴 두 묶음 → 재사용과 512열 패널 | 0.78 | 0.93% | 14/24 | 3.05 |
| 11.25 MiB 외부 세 묶음 → 재사용과 512열 패널 | 15.63 | 15.58% | 24/24 | 1.85 |

전용 FC1·FC2 버퍼 없는 일정은 첫 비교에서 라우팅 맵 33,280바이트를 할당했다. 이전 일정의 전용 전문가 할당은 8,912,896바이트다. eager 예약 피크는 같았고 전체 할당 피크는 라우팅 맵 용량 차이만큼 5,120바이트 늘었다. 512열 패널을 쓰면 FC2와 병합 호출은 각각 레이어당 12→8회와 10→6회로 줄었다. 별도 분할 버퍼 대조와 연속 버퍼 대조의 지연 차이는 각 대조의 재실행 변동 안에 있었다. 360개 원본 시간 기록과 별도로 모든 모드의 프리필 로짓과 KV를 A→B→A에서 확인했다.

Granite 3.0 첫 실행은 비교용 이전 일정의 라우팅 맵까지 16,384개 배정 용량으로 늘려 4.5 MiB 예산을 넘겼다. 측정 전 스케줄 계획에서 종료됐다. 이제 각 일정에서 필요한 라우팅 맵 용량을 따로 사용한다. [첫 실행 상태](smoke-status.csv)

## Granite 두 체크포인트의 정확성과 독립 메모리 상한

라우팅 맵 용량을 분리한 뒤 Granite 두 체크포인트에서 4,096토큰을 2,048토큰씩 두 묶음으로 실행했다. 기존 두 텐서 재사용, 새 버퍼 두 개 분할, 해제 후 연속 버퍼의 세 방식 모두 첫 두 레이어의 FC1·FC2 중간값과 전체 그래프 재생의 로짓·토큰·유효 KV가 일치했다. [회복 실행 상태](granite-smoke/status.csv) · [입력별 원본](granite-smoke/raw.csv)

| 체크포인트 | 두 텐서 재사용의 전용 전문가 할당 B | 새 버퍼 두 개 분할 대조 B | 같은 모드들의 전체 eager 추가 피크 B |
|---|---:|---:|---:|
| Granite 3.0 | 66,048 | 16,843,264 | 59,900,416 |
| Granite 3.1 | 66,048 | 25,231,872 | 89,260,544 |

OLMoE 2,048토큰에서는 체크포인트를 로드하기 전부터 PyTorch native allocator 상한을 적용하고 독립 프로세스에서 여섯 일정을 비교했다. 사전 생성한 로짓·KV 지문으로 그래프의 두 입력과 A→B→A 재생을 검증했다. **13,698 MiB**에서 여섯 일정 모두 정확히 실행했고, **13,696 MiB**와 **13,694 MiB**에서는 여섯 일정 모두 그래프 캡처가 실패했다. 두 실패 상한의 열두 기록은 모두 `k_norm`에서 키 투영값을 FP32로 제곱할 때 요청된 16 MiB 할당을 가리킨다. 이 측정에서 전용 전문가 공간은 줄었고, 확인한 전체 native 상한은 같은 구간에 있었다. [상한 기록](process-cap/status.csv) · [실패 지점](process-cap/failure-frames.csv) · [성공 원본](process-cap/raw.csv) · [사전 지문](process-cap/olmoe-2048-oracle.json)

## 관련 방식과 재현

두 요청이 동시에 실행되는 경우와 Nsight 타임라인은 [동시 실행 검증](live/README.ko.md)에 있다.
같은 맵 용량에서 실제 요청 도착을 재생한 결과는 [Azure 도착 예비 실험](azure/README.ko.md)에 있다.
같은 커널 구성의 새 버퍼 대조와 Q/K 정규화의 전체 메모리 상한 실험은 [저장 공간 대조](qk-storage/README.ko.md)에 있다.

OpenXLA는 텐서 수명을 기준으로 버퍼를 배정한다. Ostinato는 프리필용 공간을 디코드 전문가 가중치에 빌려준다. Tideway는 프리필과 디코드 사이에 가중치와 활성값을 위한 VRAM 구획을 바꾼다. 이 실험에서는 같은 레이어의 잔차 합산 뒤에 확보된 두 FP16 텐서에서 FC1 행 분할과 FC2 패널의 크기를 결정한다. [OpenXLA](https://openxla.org/xla/hlo_to_thunks#buffer_assignment) · [Ostinato §3.4](https://arxiv.org/html/2611.11533v2#S3.SS4) · [Tideway §4.2](https://arxiv.org/html/2611.14848v1#S4.SS2)

`d77d7af`에 [이전 프리필 패치](../live-split-loans/experiment.patch)와 [이 패치](experiment.patch)를 순서대로 적용한다. `bench_retired_norm_model`에서 `--budget 8.5 --tiled-route --sweep-chunks 512 --terminal-fc1 --layer-scratch --offsets 204800 271360 --verify-expert-tiles --samples 1 --replays 1`을 사용한다. 2,048토큰은 `--spill-windows 536 672 840 --no-spill-three-budget 11.25 --retired-attention-window 1024`, 4,096토큰은 `--spill-windows 536 672 840 1024 1024 --no-spill-three-budget 13.25`에 `--retired-attention-window 2048` 또는 `1024`를 사용한다. `--only hidden2_attention_reuse`나 `hidden4_attention_reuse`로 재사용 일정을 선택한다. 대조는 같은 이름의 마지막 부분을 `fresh`, `release`, `inplace`로 바꾼다. 한 유형의 버퍼만 빌리는 일정은 `--retired-hidden-window 1024`와 `hidden2_hidden_reuse` 또는 `hidden4_hidden_reuse`를 사용한다.

쌍별 재생은 `--only` 대신 `--pair CONTROL CANDIDATE --paired-blocks 12 --paired-burst 2`를 사용한다. 512열 패널을 함께 쓰는 이름은 `hidden2_panel_attention_reuse`와 `hidden2_panel_attention_fresh`다.

독립 상한은 패치의 `run_retired_attention_cap.py DATA OUT SMOKE --mib 13694 13696 13698 --arms hidden2_attention_reuse hidden2_attention_fresh hidden2_attention_release hidden2_attention_inplace hidden2_panel_attention_reuse external3`로 실행한다. `SMOKE`는 OLMoE 예비 검증 원본의 디렉터리다. 드라이버는 uncapped 지문을 만든 뒤 각 설정을 격리된 프로세스로 실행한다.
