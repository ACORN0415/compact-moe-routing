# 라우터가 끝난 정규화 저장 공간을 큰 전문가 묶음에 배정

전체 프롬프트의 RMSNorm과 라우터 호출은 그대로 유지한다. 라우터가 끝나면 행별 FP32 역 RMS만 남기고 전체 정규화 텐서를 해제한다. 외부 전문가 공간에 해제한 텐서의 용량을 합쳐 더 큰 FC1 토큰 묶음을 선택한다. FC1 gather는 원래 residual에 역 RMS와 학습된 가중치를 차례로 곱한다. 각 곱의 FP16 반올림 지점은 모델과 같다. 같은 라우팅 타일 커널과 UInt16 두 맵으로 최대 2,304토큰 묶음을 시험했다.

## 작은 레이어 예산에 고정한 대조

RTX 4090의 FP16 Granite 3.1 3B에서 기존 경로의 외부 예산을 4.5 MiB로 고정했다. 개발 입력에서 새 경로는 4,096토큰에 묶음 1,024, 8,192토큰에 묶음 2,048을 골랐다. 검증 입력에서 FC1 호출이 레이어당 각각 8→4회, 16→4회 줄었다. 누적 경로 대비 CUDA Graph 프리필 지연은 146.938→127.255 ms, 318.675→272.667 ms였다. 전자의 eager 추가 피크는 89,211,392 B로 같았고 후자는 178,405,888→178,422,272 B였다. 전체 모델의 예약 상한으로 각각 튜닝한 결과는 아래에 있다.

## FC1 내부 복원과 FC2 패널에 먼저 복원하는 비교

같은 외부 공간과 묶음에서 행 단위 복원 커널을 FC1 앞에 실행했다. 이 커널은 FC1이 읽을 값을 FC2 패널이 사용하게 될 주소에 쓴다. FC1이 끝나면 FC2가 같은 주소를 덮어쓴다. 8,192토큰에서 묶음 2,048개의 정규화 값은 6 MiB이고, 384열 FC2 패널은 12 MiB이다. 두 경로는 같은 4개의 FC1 묶음과 같은 패널을 쓰며 eager 추가 피크가 178,422,272 B로 일치했다.

검증 입력 두 개에서 12개 블록씩 무작위 순서로 Graph를 재실행했다. FC1 내부 복원은 패널에 먼저 복원하기보다 쌍별 지연 중앙값이 4,096토큰에서 0.41–1.25%, 8,192토큰에서 0.44–1.29% 높았다. 같은 일정 두 캡처의 변화는 −0.16%에서 +0.49%였다. 그래프의 마지막 위치 FP16 logits와 전체 K/V, 별도 eager 호출의 모든 위치 FP16 logits와 K/V 모두 비트 단위로 일치했다.

## 경로별 전체 모델의 같은 예약 상한

경로당 새 프로세스에 Graph 하나만 캡처했다. 새 경로가 완료한 기본 native 상한 7,164 MiB까지, 전체 정규화 저장소를 유지하는 경로에도 큰 외부 예산과 큰 타일 정렬 묶음을 허용했다. 8,192토큰의 각 검증 입력 Graph 지연은 다음과 같다.

| 경로 | `201728` | `265216` | 레이어당 FC1 묶음 |
|---|---:|---:|---:|
| 누적, 외부 4.5 MiB | 320.338 ms | 321.276 ms | 16 |
| 누적, 외부 16.5 MiB | 268.842 ms | 269.344 ms | 4 |
| 정규화 저장소 유지 후 복원, 외부 16.5 MiB | 269.260 ms | 264.808 ms | 4 |
| 패널에 복원 | 273.813 ms | 269.868 ms | 4 |
| FC1 내부 복원 | 272.579 ms | 270.801 ms | 4 |

표의 경로는 모두 예약 피크 7,511,998,464 B로 완료했다. 큰 외부 공간을 허용하면 기존 경로도 같은 네 묶음을 사용하며, 기존 정규화 저장소 복원 경로는 패널을 768열까지 넓혔다. 작은 레이어 예산을 고정했을 때의 지연 개선은 이 전체 모델 상한에서 튜닝한 대조에는 이어지지 않았다.

12 MiB 설정의 expandable allocator에서 제한을 두지 않은 FC1 내부 복원의 예약 피크는 7,042 MiB였다. 이 값을 상한으로 적용한 별도 실행에서는 13개 경로 모두 Graph 캡처에서 OOM이었다. 오류 로그의 대표적인 요청은 FP32 RMSNorm 제곱을 위한 48 MiB였다. 관측된 예약 피크와 해당 상한에 처음 캡처할 때의 성공 여부는 따로 확인해야 한다.

CUTLASS와 PyTorch의 구현은 이미 정규화를 GEMM에서 계산하는 방식을 다룬다. FlashNorm은 정규화 가중치와 역 RMS의 계산 위치를 수학적으로 바꾼다. 여기서는 전체 크기로 실행한 원래 라우터와 FP16 반올림을 보존하면서 정규화 텐서와 실제 MoE 전문가 공간의 수명을 조정했다. [CUTLASS 예제 37](https://github.com/NVIDIA/cutlass/blob/main/examples/37_gemm_layernorm_gemm_fusion/gemm_with_layernorm.h) · [PyTorch의 Lazy Pre-Norm](https://pytorch.org/blog/towards-free-normalization-fusing-normalization-into-gemm-and-attention-kernels/) · [FlashNorm](https://arxiv.org/abs/2407.09577v5)

`5d8267a`에서 `git apply --unidiff-zero experiment.patch` 후 `bench_retired_norm_model`을 실행한다. 공통 인수는 `--budget 4.5 --tiled-route --sweep-chunks 512 --donation-inplace --layer-scratch`이다. 작은 대조 스크리닝에는 4,096토큰에서 `--expanded-chunks 640 768 896 1024 1280 1408`, 8,192토큰에서 `--expanded-chunks 768 1024 1280 1536 1792 2048 2304`를 사용했다. 묶음 고정 비교에는 `--panel-rebuild-chunks N --expanded-chunks N --pair panel_rebuild_N expanded_N --paired-blocks 12 --validate-all-logits`를 추가한다. 상한에서는 경로당 `--only`와 원본 manifest의 묶음·`--control-budget`·`--native-cap-mib`를 사용한다.

## Granite 3.0과 OLMoE의 4,096토큰 스크리닝

같은 방식으로 Granite 3.0 1B와 OLMoE-1B-7B의 FP16 모델에서 외부 예산 4.5 MiB와 8.5 MiB를 각각 사용했다. 개발 입력 181248에서 두 모델 다 새 경로의 1,024토큰 묶음을 골랐다. 아래는 검증 입력 252928의 결과다.

| 모델 | 누적 / 저장소 유지 복원 / 공간을 합친 FC1 지연 | 누적 → 공간을 합친 FC1의 eager 추가 피크 |
|---|---:|---:|
| Granite 3.0 1B | 67.080 / 65.881 / 62.337 ms | 59,851,264 → 59,851,264 B |
| OLMoE-1B-7B | 239.262 / 238.552 / 168.966 ms | 153,141,760 → 153,158,144 B |

두 모델에서 FC1 묶음이 레이어당 8→4로 바뀌었다. 모든 위치 logits와 전체 KV는 별도 eager 대조에 비트 일치했고, Graph의 마지막 위치 logits와 전체 KV가 A→B→A에서 비트 일치했다. 이 행은 외부 예산을 고정한 비교다. 경로별 전체 모델 상한 비교는 Granite 3.1의 결과와 구분하여 해석한다.

`--tokens 4096 --offsets 181248 252928 --slab-chunks 512 --inline-slab-chunks 512 --validate-all-logits`를 전달했다. 후보 `--expanded-chunks`는 Granite 3.0에서 640·768·896·1,024·1,152, OLMoE에서 640·768·896·1,024·1,152·1,280이었다.
