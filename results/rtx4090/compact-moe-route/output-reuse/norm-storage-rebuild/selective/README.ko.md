# FC2가 덮어쓴 정규화 행만 복원

한 FC2 패널이 정규화 저장소에 쓰면 앞에서부터 `할당 수 × 패널 폭`개의 FP16 원소를 사용한다. 다음 묶음의 FC1 전에 지금까지 패널이 사용한 최댓값을 행으로 올림하여, 현재 묶음의 행 가운데 실제 덮어쓴 부분만 원래 주소에 복원한다. 전체 복원 대조는 매번 현재 묶음을 저장소 앞부분에 복원한다. 따라서 첫 대조에서는 복원 행 수와 복원 주소가 함께 바뀐다. 두 경로의 토큰 묶음, FC2 패널 폭, 라우팅과 외부 공간은 같다.

RTX 4090의 세 FP16 모델에서 같은 입력마다 두 복원 방식과 동일 일정 재캡처를 12개 블록에 무작위 순서로 배치했다. 두 입력의 모든 위치 logits 및 전체 KV는 별도 eager 실행에서 일치했다. CUDA Graph의 A→B→A에서는 마지막 위치 logits와 전체 KV가 비트 단위로 일치했다.

| 모델 · 프롬프트 | 레이어당 복원 행 | 레이어당 병합 호출 | 입력 195584 지연 감소 | 입력 245760 지연 감소 | 동일 일정 변화 |
|---|---:|---:|---:|---:|---:|
| Granite 3.0 · 2,048 | 1,480 → 1,136 | 11 | +4.44% | −11.49% | +4.80% / −0.33% |
| Granite 3.1 · 4,096 | 3,584 → 3,584 | 8 | +0.87% | −0.15% | +1.01% / −1.52% |
| Granite 3.1 · 8,192 | 7,680 → 3,584 | 16 | −0.54% | −0.74% | −1.43% / +0.36% |
| OLMoE · 2,048 | 1,520 → 1,320 | 11 | −0.07% | +0.12% | −0.41% / −0.69% |

8,192토큰의 512행 묶음에서 레이어당 복원 커널을 15회에서 7회로 줄였다. 복원 행을 줄여도 전체 프리필에서 일관된 개선은 관측하지 못했다.

## 경로를 별도 프로세스에서 실행한 예약 상한

누적 RMSNorm과 선택적 복원을 묶음 512로 실행했다. 한 정책의 Graph만 상주시켜, 제한이 없는 기본 native 할당기의 관측 예약 피크와 그보다 2 MiB 작은 값에서 각각 상한을 적용했다. 동일한 상한을 expandable segments와 12 MiB large segment 설정에도 적용했다. 검증은 같은 두 입력에서 실행했으며 상한은 Graph 캡처와 timed replay 구간에 적용했다.

| 모델 · 프롬프트 | 기본 native에서 둘 다 완료 | 기본 native에서 둘 다 OOM | Expandable 12 MiB에서 둘 다 완료 |
|---|---:|---:|---:|
| Granite 3.0 · 4,096 | 2,854 MiB | 2,852 MiB | 두 상한에서 OOM |
| Granite 3.1 · 8,192 | 7,164 MiB | 7,162 MiB | 7,162·7,164 MiB |
| OLMoE · 4,096 | 14,044 MiB | 14,042 MiB | 14,042·14,044 MiB |

같은 할당기와 상한에서 두 방법의 성공 여부 및 예약 피크는 같았다. 기본 native에서 선택적 복원의 할당 피크는 Granite 3.0에서 16 KiB, Granite 3.1에서 32 KiB 낮았고 OLMoE는 같았다. 전체 30회 중 20회가 완료했고 10회는 캡처 단계에서 OOM이었다. 경로별 타이밍, 피크, 종료 상태는 `caps/`에 있다.

`5d8267a`에 `git apply --unidiff-zero experiment.patch`를 적용해 재현한다. `bench_retired_norm_model`의 공통 인수는 `--tiled-route --donation-inplace --layer-scratch --offsets 195584 245760`이다. 짝지은 실험은 `--pair slab_N selective_N --slab-chunks N --selective-slab-chunks N --paired-blocks 12 --validate-all-logits`를 사용하며 `N`은 Granite 3.0 568, Granite 3.1 512, OLMoE 528이다. 상한 실험은 `--sweep-chunks 512 --selective-slab-chunks 512 --only prefix_512|selective_512 --native-cap-mib CAP --samples 3 --replays 2`를 사용한다.
