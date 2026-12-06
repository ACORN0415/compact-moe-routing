# 레이어별 scratch 수명과 OLMoE 4,096토큰 대조

모든 방식에서 전문가 scratch를 attention과 라우팅이 끝난 뒤 할당하고 병합 뒤에 반환했다. 같은 행 경계의 spill을 별도 버퍼에 쓰는 대조와, 더 큰 외부 공간의 3·5묶음 대조를 포함했다. RTX 4090의 실제 FP16 OLMoE에서 두 WikiText 입력의 최종 로짓·토큰과 모든 유효 KV를 A→B→A Graph에서 독립 기준과 비교했다. [실행 상태](status.csv) · [독립 프로세스 피크](isolated-summary.csv)

## 2,048토큰

기존 열 방식에 마지막 FC1 재사용을 추가한 대조, 8.5 MiB 공동 배치, 같은 주소 경계에서 별도 spill을 보유하는 대조, 11.25 MiB 외부 3묶음이 모두 native 13,698 MiB 상한에서 정확히 실행됐다. 네 방식의 eager 할당 피크와 독립 Graph 예약 피크가 같았다. 같은 행 분할의 별도 spill은 전문가용 저장소가 4.65 MiB 크지만, 레이어별 할당으로 전체 모델의 최대 피크에는 나타나지 않았다. 11.25 MiB 외부 3묶음은 짝비교에서 24쌍 모두 빨랐다. [쌍별 원본](pairs.csv)

## 4,096토큰

8.5 MiB 전문가 예산에서 공동 일정의 토큰 묶음은 536·672·840·1,024·1,024이고, 레이어당 FC1은 8→5회였다. 원래 512토큰 묶음과 마지막 FC1 재사용을 결합한 대조의 시간 중앙값은 244.35→191.34 ms였다. 24쌍 모두 빨랐고 쌍별 단축 중앙값은 21.61%, 독립 재캡처 절대 변동 중앙값은 0.70%였다. 동일한 다섯 묶음에서 마지막 FC1 재사용을 붙인 지연 변화는 +0.07%로 재캡처 범위였다. [원본 쌍별 값](4096-paired-terminal.csv)

외부 예산을 13.25 MiB로 높인 다섯 묶음 대조는 24쌍 모두 빨랐다. 같은 대조 안에서 외부와 공동 배치의 프리필은 각각 187.16·195.32 ms였다. 두 방식과 원래 8묶음의 개별 Graph 예약 피크는 14,044 MiB였으며 전체 eager 할당 피크도 같다. 4,096토큰에서 확인한 개선 범위는 같은 전문가 작업 공간 예산이다. [외부 대조](4096-paired-external.csv) · [개별 프로세스](isolated-summary.csv)

`d77d7af`에서 [누적 실험 패치](experiment.patch)를 적용한다. `bench_retired_norm_model`에 `--budget 8.5 --tiled-route --sweep-chunks 512 --terminal-fc1 --layer-scratch --offsets 192512 266240`을 사용한다. 2,048토큰은 `--spill-windows 536 672 840 --no-spill-three-budget 11.25`, 4,096토큰은 `--spill-windows 536 672 840 1024 1024 --no-spill-three-budget 13.25`다.
