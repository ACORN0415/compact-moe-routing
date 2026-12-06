# 복원 주소를 같게 둔 대조

Granite 3.1 3B의 FP16 프리필에서 두 방식 모두 실제 원래 위치에 RMSNorm 행을 복원했다. 전체 복원 대조는 첫 묶음을 제외한 모든 행을 복원한다. 선택적 복원은 앞선 FC2 패널이 건드린 행만 복원한다. 토큰 묶음 512, 물리 주소, FP16 계산, FC2 패널과 eager 전체 추가 피크는 같았다.

| 토큰 | 레이어당 복원 행 | 검증 입력 204800 지연 감소 | 검증 입력 266240 지연 감소 | 같은 일정의 두 캡처 변화 |
|---|---:|---:|---:|---:|
| 4,096 | 3,584 → 3,584 | −0.23% | −1.06% | −0.56% / +0.08% |
| 8,192 | 7,680 → 3,584 | −0.35% | −0.79% | −0.86% / −0.68% |

각 열은 무작위 순서의 12개 짝지은 실행 블록으로 얻은 감소율 중앙값이다. 8,192토큰에서 절반 이상 복원을 생략하고도 프리필 지연은 같은 일정의 변화 범위였다. 두 입력의 모든 위치 FP16 logits와 전체 KV는 eager 대조와 비트 일치했고, Graph는 A→B→A에서 마지막 위치 logits와 전체 KV가 비트 일치했다.

`../experiment.patch`를 적용하고 `bench_retired_norm_model`에 `--budget 4.5 --tiled-route --sweep-chunks 512 --donation-inplace --layer-scratch --inplace-slab-chunks 512 --selective-slab-chunks 512 --pair inplace_slab_512 selective_512 --paired-blocks 12 --validate-all-logits --offsets 204800 266240`을 전달한다. `--tokens`는 4096 또는 8192이다.
