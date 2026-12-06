# 같은 실측 예약 피크에서 실행 순서를 뒤집은 대조

Granite 3.1의 6,524 MiB 상한에서 128행 단위의 정확한 PyTorch 타일과 warp 정규화를 별도 프로세스에서 비교했다. Granite 3.0의 2,732 MiB 상한에서는 원래 PyTorch의 전체 행 정규화와 비교했다. 모델과 상한마다 두 방식의 순서를 뒤집어 재실행했다. 입력은 앞 실험과 겹치지 않는 WikiText 오프셋 212992·238592이며, 각 프로세스에서 두 입력을 각각 네 번 재생했다. 마지막 FP16 로짓과 토큰, 유효 KV의 정확성 기준을 모두 통과했다. [독립 실행 상태](status.csv) · [쌍별 집계](summary.csv)

| 모델 · 실제 예약 피크 | 첫 순서의 지연 변화 | 역순 재실행의 지연 변화 |
|---|---:|---:|
| Granite 3.1 · 6,516 MiB | 17.51% 단축 · 8/8 | 19.98% 단축 · 8/8 |
| Granite 3.0 · 2,732 MiB | 4.01% 단축 · 6/8 | 1.24% 단축 · 5/8 |

비율은 입력과 반복을 짝지어 구한 중앙값이다. Granite 3.1에서 128행 PyTorch 타일은 같은 실제 피크에 들어갔으며 warp는 같은 메모리로 더 빨랐다. Granite 3.0의 전체 행 PyTorch 비교에서는 폭과 반복에 따른 차이가 작았다.

[같은 코드](../../README.ko.md)를 적용하고 `bench_exact_prefill_norm_model --budget-mib 4.5 --chunk 568 --offsets 212992 238592 --blocks 4 --stripe-rows 128`을 실행한다. Granite 3.1 대조는 `--only striped --native-cap-mib 6524`, Granite 3.0 대조는 `--only torch --native-cap-mib 2732`다. 후보는 두 모델 모두 `--only warp_norm`이다.
