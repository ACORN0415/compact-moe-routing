# FC1 gather에서 역 RMS를 적용하는 대조

첫 묶음은 원래의 정규화 값을 FC1에서 읽는다. 나머지 묶음의 FC1은 아직 건드리지 않은 residual을 gather하고, 각 행의 FP32 역 RMS와 정규화 가중치를 두 FP16 반올림 경계에 맞춰 적용한다. 이 방식은 복원 커널의 정규화 출력 쓰기와 FC1에서 해당 출력을 읽는 단계를 합친다. 전문가마다 같은 토큰을 여러 번 읽을 수 있으므로 값의 복원이 반복될 수 있다. 두 경로는 같은 정규화 저장소를 같은 512토큰 묶음의 FC2 패널로 사용한다.

RTX 4090에서 각 모델의 독립적인 입력 두 개에 대해 10개 블록씩, 별도 복원·같은 일정의 독립 캡처·gather 통합의 순서를 무작위로 바꾸었다. 아래는 독립 캡처가 아닌 첫 별도 복원 실행과 짝지은 감소율 중앙값이다.

| 모델 | 입력 205824 | 입력 253952 | 같은 일정의 변화율 |
|---|---:|---:|---:|
| Granite 3.0 1B | +1.83% | −7.23% | −3.55% / −2.02% |
| Granite 3.1 3B | +2.89% | −3.49% | +3.41% / +0.04% |
| OLMoE-1B-7B | −1.50% | −0.37% | −0.46% / −0.51% |

두 경로의 eager 추가 피크는 모델마다 같았다. 모든 경로는 전 위치 FP16 logits와 KV가 eager 대조와 일치했고, Graph A→B→A에서 마지막 위치 logits와 KV도 일치했다. 전체 프리필에서 복원 커널을 FC1에 합쳐 얻는 일관된 개선은 관측하지 못했다.

`ddf863e`에 `git apply --unidiff-zero experiment.patch`를 적용하고 `bench_retired_norm_model`을 `--tiled-route --sweep-chunks 512 --donation-inplace --layer-scratch --slab-chunks 512 --inline-slab-chunks 512 --pair slab_512 inline_slab_512 --paired-blocks 10 --validate-all-logits --offsets 205824 253952`로 실행한다. 예산은 Granite 두 모델 4.5 MiB, OLMoE 8.5 MiB이다.
