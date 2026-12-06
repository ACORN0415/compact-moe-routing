# 실측 묶음 비용으로 출력 재사용 일정 탐색

기존 일정은 묶음당 비용과 FC2 패널 개수를 합산하며, 각 패널 폭에서 가능한 가장 큰 묶음만 검사한다. 이번에는 같은 모양의 묶음을 세 실제 레이어의 가중치와 라우팅으로 CUDA Graph에서 연달아 실행해 토큰 수·패널 폭별 비용을 측정했다. 개발 입력에서 비용표를 고정하고 검증 입력에는 같은 일정을 실행했다. 두 비용 대조는 폭별 최대 묶음만 고려하는 경로와 여기에 16토큰 간격의 더 작은 경계를 추가하는 경로다. 프로파일 비용을 이용한 실행 계획에는 Alpa가, 전문가 타일을 고려한 라우팅에는 SonicMoE가 있다. 이 실험은 같은 top-k와 FP16 연산 순서를 유지한다. [기존 일정](../panel-schedules/README.ko.md) · [Alpa](https://www.usenix.org/conference/osdi22/presentation/zheng-lianmin) · [SonicMoE](https://arxiv.org/abs/2512.14080)

RTX 4090에서 검증 입력의 세 레이어와 두 프로세스를 비교했다. 표의 변화는 더 작은 경계까지 선택하는 경로의 각 쌍별 시간 감소율 중앙값이다. 레이어별 실제 추가 할당 피크를 별도로 확인했다.

| 모델 · 토큰 | 기존 비용 일정 대비 | 실측 비용·최대 묶음 대비 | 작은 경계의 추가 할당 피크 B | 명목 한도 충족 |
| --- | ---: | ---: | ---: | --- |
| Granite · 128 | +0.48% | −0.15% | 4,461,056 | 예 |
| Granite · 512 | +5.60% | +3.99% | 5,259,776 | 아니요 |
| Granite · 2,048 | +0.97% | +0.00% | 4,717,056 | 예 |
| OLMoE · 128 | −0.34% | −0.05% | 4,723,200 | 예 |
| OLMoE · 512 | −4.67% | −8.87% | 7,356,928 | 예 |
| OLMoE · 2,048 | −0.68% | −0.55% | 8,909,312 | 예 |

Granite 512토큰에서는 같은 피크로 여섯 쌍 모두 빨랐다. 피크 계측을 Graph 캡처 이전으로 옮긴 별도 반복에서는 기존 비용 일정 대비 5.63%, 실측 비용·최대 묶음 대비 4.29% 빨랐고, 여섯 쌍의 피크는 다시 5,259,776 B였다. 비교 경로 모두 4.5 MiB를 초과했다. OLMoE 512토큰에서는 더 작은 경계를 허용한 경로의 피크가 기존 비용 일정 대비 1,540,096 B 낮아졌고, 시간은 입력과 순서에 따라 섞였다. 288개 원래 실행과 48개 피크 감사 실행의 출력은 모두 기준 FP16 전문가 출력과 비트 일치했다. [Granite 원본](granite.csv) · [OLMoE 원본](olmoe.csv) · [별도 피크 감사](granite-512-memory-audit.csv)

### 요청 크기와 실제 할당의 차이

Granite 512토큰에서 PyTorch native allocator의 최대 요청 바이트와 할당 바이트를 별도로 기록했다. 여유분 없이 계획한 네 경로의 추가 요청 피크는 4,210,816–4,714,624 B였고, 추가 할당 피크는 모두 5,259,776 B였다. 요청 피크가 4.5 MiB보다 작아도 실측 할당은 한도를 넘었다.

같은 비용표를 유지하고 계획 한도에서 1 MiB를 제하면 두 실측 비용 경로는 동일한 일정과 3,666,432 B 피크를 선택했다. 한도를 같은 방식으로 줄인 기존 비용 일정은 3,658,240 B였다. 검증 여섯 쌍에서 실측 비용 경로가 모두 빨랐고, 쌍별 중앙값은 16.85% 감소했다. 여유분을 주기 전의 작은 경계 경로보다 10.87% 느렸다. 엄격한 추가 할당 한도를 만족한 결과이며, 1 MiB 여유분과 일정 수치는 Granite 512토큰 조건에서 관측했다. 96개 출력은 모두 FP16 기준과 비트 일치했다. [할당 감사 원본](granite-512-allocator-guard.csv)

### 외부 작업 공간의 할당 블록

Granite 검증 레이어 0·12·23에서 4.5 MiB 계획 한도와 0–1 MiB 여유분을 사용했다. 출력, 외부 작업 공간, 토큰 ID, 역위치, 누적 오프셋이 함께 살아 있는 시점의 PyTorch 할당 스냅샷을 읽었다. 각 구성의 다섯 블록 크기 합은 60개 실행에서 관측한 추가 할당 피크와 정확히 같았다.

| Native 설정 · 여유분 없음 | 기존 비용 일정, 요청 → 실제 추가 할당 B | 실측 비용 일정, 요청 → 실제 추가 할당 B |
| --- | ---: | ---: |
| 기본 | 4,715,008→5,259,776 | 4,211,200→5,259,776 |
| `expandable_segments:True` | 4,715,008→4,715,008 | 4,211,200→4,211,200 |

기본 설정에서 외부 작업 공간 요청은 각각 3,649,536 B와 3,145,728 B였다. 둘 다 직전까지 비활성이던 4,194,304 B 블록의 시작 주소를 받아 블록 전체 크기가 할당량에 반영됐다. 0.25 MiB 여유분에서는 같은 차이가 남았고, 0.5 MiB부터 세 레이어 모두 계획 바이트와 피크가 일치했다. 확장 세그먼트 설정에서는 30개 조건 모두 일치했다. 오프셋 128 B는 두 설정에서 512 B 블록을 사용하며 계획에도 그 단위를 반영했다. 이 계측의 대상은 한 레이어의 eager 추가 할당이다. 전체 모델의 Graph 예약량은 앞의 native 상한 실험에서 별도로 측정했다. 모든 전문가 출력은 FP16 기준과 비트 일치했다. [블록별 원본](granite-512-allocator-blocks.csv) · [PyTorch v2.14.1 블록 분할 기준](https://github.com/pytorch/pytorch/blob/v2.14.1/c10/cuda/CUDACachingAllocator.cpp#L3435-L3452)

## 재현

별도 작업 트리의 `cc8fc7c`에 [실험 패치](profiled-schedules.patch)를 `git apply --unidiff-zero`로 적용한다. `bench_profiled_workspace <model> <corpus> <output>`으로 개발 비용표를 만든다. 같은 진입점에 `--costs <calibration.csv> --budget-mib 4.5|8.5 --seed 947|953`을 지정해 검증한다. 메모리 감사에는 `--isolate-memory --sizes 512`를 더했다. 두 모델에서 패널 최소 폭 128, M 타일 16을 유지했다. [Granite 비용표](granite-calibration.csv) · [OLMoE 비용표](olmoe-calibration.csv)

요청·할당 감사에는 위 패치에 이어 [계측 패치](allocator-audit.patch)를 `git apply --unidiff-zero`로 적용한다. Granite의 두 시드에 `--sizes 512 --isolate-memory --planning-margin-mib 0|1`을 지정했다.

블록 감사에는 `cc8fc7c`에서 [실험 패치](profiled-schedules.patch)와 [블록 계측 패치](allocator-block-probe.patch)를 순서대로 `git apply --unidiff-zero`로 적용한다. 그 작업 트리를 모듈 경로에 두고 [블록 감사 스크립트](audit_allocator_blocks.py)에 모델·코퍼스·Granite 개발 비용표·출력 경로를 전달한다. 서로 다른 프로세스에서 `PYTORCH_ALLOC_CONF=backend:native`와 `backend:native,expandable_segments:True`를 설정하고 각각 `--allocator-label default`와 `expandable`을 사용했다.
