# Granite 4,096토큰 전체 모델의 다섯 묶음 대조

RTX 4090에서 두 Granite 체크포인트의 FP16 프리필을 실행했다. 4.5 MiB 전문가 작업 공간에서 기존 최대 568토큰 묶음과 마지막 FC1 재사용을 사용하는 일정과, 같은 예산에 정규화 행과 FC1 행을 함께 재사용하는 다섯 묶음을 비교했다. 별도 대조는 6.75 MiB 외부 공간의 spill 없는 다섯 묶음이다. 각 방식의 scratch는 attention·라우팅 뒤에 할당했다. 두 실제 WikiText 입력을 A→B→A 순서로 바꿔 마지막 로짓·토큰·모든 유효 KV의 FP16 정확성을 확인했다. [실행 원본](status.csv) · [쌍별 요약](pairs.csv)

| 체크포인트 | 기존 4.5 MiB 대비 지연 단축 | 같은 방식 재캡처 절대 변동 | 6.75 MiB 외부 5묶음 대비 지연 단축 |
|---|---:|---:|---:|
| Granite 3.0 | +3.78% · 22/24 | 약 1.06 ms | −3.51% · 3/24 |
| Granite 3.1 | +8.79% · 24/24 | 약 2.74 ms | −4.21% · 1/24 |

기존 여덟 묶음은 Granite 3.0에서 496·688·864·1,024·1,024, Granite 3.1에서 496·664·888·1,024·1,024의 다섯 묶음으로 줄었다. 같은 전문가 예산에서 합동 일정의 전체 eager 최대 할당량은 대조와 일치했다. 더 큰 외부 대조도 같은 eager 최대 할당량을 보였고, 같은 프로세스에 세 Graph를 둔 경우 각 비교의 예약 피크가 같았다. 결과의 범위는 4.5 MiB 전문가 작업 공간의 처리 성능이다.

[4,096토큰 패치](../late-scratch-and-4k/experiment.patch)에 `--budget 4.5 --tokens 4096 --tiled-route --sweep-chunks 568 --terminal-fc1 --no-spill-three-budget 6.75 --layer-scratch --offsets 192512 266240`을 넘긴다. `--spill-windows`는 모델별 다섯 묶음이고 기존 예산 대조는 `--pair prefix_568_terminal spill5_joint --paired-blocks 12 --paired-burst 2`를 쓴다.
