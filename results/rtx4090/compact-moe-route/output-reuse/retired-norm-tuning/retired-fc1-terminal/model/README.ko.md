# 전체 모델과 같은 행 분할의 메모리 상한

RTX 4090의 FP16 Granite 3.0·3.1과 OLMoE에서 2,048토큰 프리필의 모든 전문가 레이어에 마지막 FC2 행 분할을 적용했다. 원래 열 방식, 독립 재캡처, 소비한 FC1 공간을 쓰는 행 분할을 두 새 WikiText 입력에서 짝지었다. 반복 네 번의 연속 Graph GPU 시간을 평균했다. 288개 타이밍 기록에서 A→B→A의 최종 로짓·토큰과 전체 유효 KV가 기준과 일치했다. [실행 상태](status.csv) · [쌍별 시간](pairs.csv)

| 모델 | 기존 열 대비 전체 지연 단축 | 독립 재캡처 절대 변동 | 같은 프로세스의 Graph 예약 피크 |
|---|---:|---:|---:|
| Granite 3.0 | +0.16% · 16/32 | 1.10% | 2,820 MiB |
| Granite 3.1 | +0.15% · 17/32 | 1.48% | 6,668 MiB |
| OLMoE | −0.46% · 10/32 | 0.72% | 13,890 MiB |

세 모델의 전체 프리필 지연 차이는 앞선 동일 방법 재캡처 변동 범위였다. 각 쌍의 eager 할당 피크는 같다. 위 예약 피크는 세 Graph를 같은 프로세스에 보관할 때의 값이다.

## 독립 프로세스의 OLMoE 상한

같은 행 분할이 마지막 FC2 결과를 별도 버퍼에 기록하는 대조를 추가했다. 세 체크포인트에 기존 열, FC1 재사용, 별도 버퍼를 각각 자체 프로세스로 측정했다. 기본 native 할당기에서 OLMoE의 별도 버퍼는 비제한 Graph 예약 피크를 13,710→13,718 MiB로, eager 할당 피크를 6 MiB 늘렸다. 13,710 MiB를 강제하면 같은 행 분할의 별도 버퍼 경로는 Graph 캡처에서 실패했고 FC1 재사용은 정확한 결과로 재생까지 완료됐다. 기존 열 방식도 해당 상한을 통과했다. [상한과 실패 단계](native/summary.csv) · [원본 상태](native/status.csv)

Granite 두 모델의 native 예약 피크에서는 같은 행 분할의 두 저장 방식 간격이 생기지 않았다. 12 MiB expandable 설정의 OLMoE는 비제한 측정에서 같은 행 분할의 예약 피크 차이가 있었지만, 13,584 MiB를 실제로 강제한 실험에서는 세 방식 모두 캡처에 실패했다. 예약 상한 결과는 해당 할당기와 입력으로 한정한다.

`bench_retired_norm_model MODEL CORPUS OUTPUT --tokens 2048 --tiled-route --sweep-chunks 512 --terminal-fc1`에 OLMoE의 `--budget 8.5`와 `--only prefix_512_terminal`을 준다. 별도 버퍼는 `--only prefix_512_terminal_disjoint`, 원래 열은 `--only prefix_512`다. 독립 상한 시험은 `--native-cap-mib 13710 --offsets 186368 266240`을 추가한다. Granite의 설정은 `--sweep-chunks 568 --budget 4.5`다.

[새 입력과 역순 실행](native/held-out/README.ko.md)에서 13,710 MiB의 두 저장 방식 차이를 다시 확인했다.
