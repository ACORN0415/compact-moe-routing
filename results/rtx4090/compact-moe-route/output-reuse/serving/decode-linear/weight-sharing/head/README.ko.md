# 실제 어휘 출력층의 가중치 공유

Granite 3.0과 3.1의 어휘 출력층은 FP16 49,155행, OLMoE는 50,304행이다. Ada에서 원래 단일 요청 cuBLAS를 측정해 두 Granite의 누산 레인 수 8과 OLMoE의 16을 복원했다. 각 형태에서 기준 연산과 복원한 순서는 미사용 입력 8,192개씩에서 전부 일치했다. Granite의 마지막 CTA는 남은 출력 행만 계산한다. [Granite 3.0](granite.tree.json) · [Granite 3.1](granite31.tree.json) · [OLMoE](olmoe.tree.json)

| 모델 · 동시 요청 수 | 요청마다 기존 cuBLAS | CTA당 한 요청 | 여러 요청의 계수 공유 |
|---|---:|---:|---:|
| Granite 3.0 · 2 | 163.71 µs | 321.57 µs | 163.84 µs |
| Granite 3.0 · 4 | 377.46 µs | 649.22 µs | 162.66 µs |
| Granite 3.0 · 8 | 806.91 µs | 1,320.45 µs | 320.00 µs |
| Granite 3.1 · 2 | 283.62 µs | 546.19 µs | 277.50 µs |
| Granite 3.1 · 4 | 615.41 µs | 1,086.40 µs | 283.65 µs |
| Granite 3.1 · 8 | 1,271.54 µs | 2,164.85 µs | 555.01 µs |
| OLMoE · 2 | 375.81 µs | 436.03 µs | 225.22 µs |
| OLMoE · 4 | 800.77 µs | 865.23 µs | 396.14 µs |
| OLMoE · 8 | 1,651.02 µs | 1,729.22 µs | 575.33 µs |

실제 체크포인트가 디코드 중 어휘 출력층에 넘긴 입력을 사용했다. 오프셋 112640에서 각 경로의 타일과 입력 배치를 정한 뒤 별도 오프셋 174080의 재생 중앙값을 기록했다. 주소 배열 경로는 GPU 주소 배열을 사전 배치했고, gather 경로의 시간에는 입력 복사를 포함했다. 총 5,472개 Graph 지연을 기록했다. 반복 측정을 제외한 모델·입력·정책별 검사에서 FP16 원소 89,762,856개가 단일 요청 cuBLAS와 비트 일치했다. 이 실험의 지연은 출력층만 포함한다. [Granite 3.0](granite.csv.gz) · [Granite 3.1](granite31.csv.gz) · [OLMoE](olmoe.csv.gz) · [실행 상태](status.csv)

[앞 실험과 같은 방식으로 커널을 빌드한 뒤](../README.ko.md) `python -m experiments.compact_moe_route.bench_exact_decode_head MODEL CORPUS LIBRARY OUTPUT.csv`를 실행한다.

[후속 전체 모델 대조](serving/README.ko.md)는 어휘 출력층 이외의 연산을 고정하고 실제로 두 번의 기존 디코드와 프리필을 함께 실행했다. 그 실행에 사용한 커널은 마지막 어휘 타일에서 분기하기 전에 셔플 참여 레인을 ballot으로 계산한다.

[같은 CTA 형상의 가중치 로드 대조](load-controls/README.ko.md)는 정적 명령과 실측 지연을 함께 기록했다.

- [전체 모델에서 명시적 가중치 로드 비교](load-controls/serving/README.ko.md)
- [먼저 읽는 계수 개수를 맞춘 FMA 대조](prefetch/README.ko.md)
- [가중치 물리 배치와 64비트 로드 대조](striped/README.ko.md)
