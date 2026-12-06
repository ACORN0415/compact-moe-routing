# 가변 패널의 Nsight 병합 시간과 짧은 입력 대조

2,048토큰 첫 레이어에서 Nsight로 호출 수와 실제 kernel 시간을 검증했다. 원래 입력을 유지하고 같은 native 추가 할당으로 두 영역만 쓰는 가변 패널과 현재 출력 행까지 쓰는 가변 패널을 비교했다. 이 별도 프로파일은 각 경로 한 번의 기록이다. [Granite 3.0 단계](granite.phases.csv) · [Granite 3.1 단계](granite31.phases.csv) · [OLMoE 단계](olmoe.phases.csv)

| 모델 | 병합 호출 | 병합 GPU 시간 합계 |
|---|---:|---:|
| Granite 3.0 | 91→69 | 106.8→85.3 µs |
| Granite 3.1 | 86→62 | 105.5→80.8 µs |
| OLMoE | 109→82 | 128.2→107.3 µs |

같은 FC1 코드와 호출 수를 사용했어도 일부 레이어의 프로파일에서 FC1 시간이 크게 달랐다. 전체 Graph 지연은 반복한 [앞선 타이밍](../README.ko.md)에서 비교했다. 병합 호출 수와 해당 커널의 시간 합계는 같은 프로파일에서 직접 읽었다.

별도 짧은 입력 대조에서는 실제 128·512토큰의 WikiText-2 두 구간과 세 레이어에 같은 위치의 scratch를 사용했다. 새 경로와 대조의 실제 추가 할당을 맞춘 상태에서 무작위 순서로 각각 12블록을 재생했다. 기준 경로의 독립 Graph도 재생했다. 1,728개 타이밍의 전문가 출력 정확성 검사를 통과했다. [원본과 쌍별 집계](small-summary.csv)

| 입력과 모델 | 설정 상한 | 같은 실측 피크 · 패널 수 | 지연 단축 · 빨라진 쌍 | A/A 절대 변동 |
|---|---:|---:|---:|---:|
| 128 · Granite 3.0 | 0.40 MiB | 418,304 B · 37→26 | +4.38% · 70/72 | 0.25% |
| 128 · Granite 3.1 | 0.60 MiB | 625,152 B · 24→22 | −0.67% · 17/72 | 0.29% |
| 128 · OLMoE | 0.80 MiB | 838,144 B · 39→25 | +0.46% · 38/72 | 8.15% |
| 512 · Granite 3.0 | 1.25 MiB | 1,309,184 B · 66→45 | +3.66% · 56/72 | 8.03% |
| 512 · Granite 3.1 | 1.90 MiB | 2,515,456 B · 65→42 | +2.79% · 55/72 | 3.88% |
| 512 · OLMoE | 2.50 MiB | 2,617,856 B · 56→42 | −0.06% · 35/72 | 10.30% |

512토큰의 Granite 3.1은 두 경로의 실제 할당이 같았지만 1.90 MiB 상한을 넘었다. 그 조건은 예산을 충족한 성공으로 집계하지 않았다. Granite 3.0의 128토큰에서는 상한과 동일 피크를 만족했고 이득은 기준 반복의 변동보다 컸다. [128 Granite](granite-128.csv) · [128 Granite 3.1](granite31-128.csv) · [128 OLMoE](olmoe-128.csv) · [512 Granite](granite-512.csv) · [512 Granite 3.1](granite31-512.csv) · [512 OLMoE](olmoe-512.csv)

`d29f987`에서 [실험 패치](experiment.patch)를 적용한다. 짧은 입력에는 `bench_current_row_workspace --variable-panels --input-mode preserved --splits development validation --samples 12 --replays 6 --methods variable_split_peak variable_split_peak_repeat variable_bands_peak legacy_split`을 사용한다. 프로파일에는 `--nsight --samples 1 --replays 1`을 사용하고 SQLite의 CUDA Graph 실행을 `summarize_current_row_workspace`로 집계한다.

[같은 패널을 모든 전문가 레이어에 적용한 전체 프리필](model/README.ko.md)을 검증했다.
