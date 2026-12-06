# 전체 FP32 임시 텐서 없이 재현하는 FP16 프리필 RMSNorm

RTX 4090의 고정 PyTorch 2.14.1 CUDA 산술을 대상으로 한다. 연속 행이 16개 이상이고 은닉 폭이 1,024·1,536·2,048일 때, 제곱 평균의 네 FP32 누산기를 스레드마다 유지하고 원래 순서로 한 warp 안에서 합한다. 평균과 역 RMS는 FP32다. 원래 모델과 같은 FP16 변환 직후 정규화 가중치를 곱한다. attention 잔차를 융합하는 경우 Granite의 별도 FP16 배율 반올림과 FP16 덧셈을 유지한다. 소유권을 넘긴 실험에서는 이전 상태에 잔차를, attention 출력에 정규화 결과를 덮는다. [실험 코드](experiment.patch)

합성 입력의 제로, FP16 최대 유한값, 비정규 수를 포함해 토큰 수 16·17·63·512·2,048·8,192에서 FP32 역 RMS, FP16 활성값과 잔차를 검사했다. 4·8 warp 구성과 PyTorch 대조에서 일치했다. 432개 Graph 타이밍 행은 같은 주소의 입력 A→B→A 검사를 통과했다. 2,048행 잔차·정규화의 추가 할당은 기존 24.01·36.01·48.01 MiB, 별도 FP16 버퍼에 쓰는 융합 8·12·16 MiB, 입력과 attention 소유권을 넘기는 경우 0 B였다. 별도 버퍼에 쓰는 4 warp 구성의 GPU 시간은 기존 39.45·53.25·69.12 µs에서 7.17·9.22·11.75 µs로 줄었다. [합성 입력 원본](micro.csv)

## 실제 FP16 모델 전체

RTX 4090에서 WikiText-2의 별도 프롬프트 두 개, 2,048토큰으로 Granite 3.0·3.1과 OLMoE를 실행했다. 튜닝된 정규화 공간 재사용 전문가 스케줄, FP16 체크포인트와 attention을 고정했다. 원래 PyTorch, 동일 구성의 독립 Graph, FP32 작업 텐서 하나를 재사용하는 PyTorch, 정확한 정규화만, 잔차 융합, FP16 저장소까지 넘기는 경로를 비교했다. 첫 측정은 앞 레이어의 활성값 참조를 다음 attention까지 유지했다. Astra 리뷰를 반영한 재실행에서는 마지막 읽기에서 참조를 해제했고 그 수정은 모든 경로에 공통으로 적용했다. 두 설정의 타이밍 576행과 프로파일 72행에서 마지막 위치 로짓, 토큰과 유효 KV의 지문은 프로젝트 기준과 비트 일치했다. [초기 원본](retained/status.csv) · [참조 해제 후 원본](released/status.csv) · [쌍별 집계](paired-summary.csv)

| 모델 | Nsight RMSNorm 합계 · 기존 → warp | 전체 Graph 쌍별 단축 · 잔차 융합 | 같은 PyTorch 재캡처의 절대 변동 |
|---|---:|---:|---:|
| Granite 3.0 | 1.66 → 0.26 ms | +4.26% · 12/16 | 12.53% |
| Granite 3.1 | 4.08 → 0.51 ms | +0.65% · 9/16 | 5.76% |
| OLMoE | 1.78 → 0.35 ms | +1.53% · 11/16 | 1.25% |

프로파일 열은 잔차를 따로 실행하는 정규화 전용 경로와 짝을 맞췄다. 두 입력 각각에서 모델 RMSNorm의 GPU 시간 합계를 계산하고 중앙값을 냈다. OLMoE attention 내부 Q·K 정규화는 비교 범위 밖에 있다. 전체 Graph 지연 차이가 동일 재캡처의 변동보다 작은 경우도 있었다. [Granite 3.0 단계](released/granite.phases.csv) · [Granite 3.1 단계](released/granite31.phases.csv) · [OLMoE 단계](released/olmoe.phases.csv)

| 참조 해제 후 독립 Graph 예약 상한 | 원래 PyTorch | FP32 작업 텐서 하나 | warp 정규화만 / 입력 소유권 이전 |
|---|---|---|---|
| Granite 3.0 · 2,732 / 2,724 MiB | 완료 / 실패 | 완료 / 실패 | 둘 다 완료 / 둘 다 실패 |
| Granite 3.1 · 6,532 / 6,524 MiB | 완료 / 실패 | 완료 / 실패 | 둘 다 완료 / 둘 다 완료 |
| OLMoE · 13,726 / 13,714 MiB | 완료 / 완료 | 완료 / 실패 | 둘 다 완료 / 둘 다 실패 |

별도 프로세스마다 한 경로만 올려 CUDA Graph 준비, 캡처 및 재생에 기본 native 상한을 적용했다. 초기 코드에서는 OLMoE의 13,726 MiB에서 warp 경로만 완료했으나 공통 참조 수명을 줄이자 네 경로가 모두 완료했다. 수정 뒤 Granite 3.1에서는 warp 경로만 6,524 MiB를 통과했고 OLMoE에서는 원래 PyTorch만 13,714 MiB를 통과했다. 이 상한은 해당 할당기, 텐서 수명과 모형의 관측이다. [초기 상한](retained/status.csv) · [재실행 상한](released/status.csv) · [실패 시도](released/cap-failures.csv)

ExactLoop는 루프 모델에서 PyTorch 축소 순서와 반올림을 재현했고, FlashInfer는 잔차와 RMSNorm을 융합한다. 여기서는 지정한 FP16 프롬프트 축소를 한 warp에서 구현하고, 원래 PyTorch와 한 작업 텐서를 재사용하는 대조를 모두 같은 전문가 정책으로 검증했다. [ExactLoop §4.2](https://arxiv.org/html/2611.05150v1#S4.SS2) · [FlashInfer 잔차 정규화](https://docs.flashinfer.ai/generated/flashinfer.norm.fused_add_rmsnorm.html)

`203f149`에 패치를 적용한다. CUDA 12.6의 `nvcc -O3 -arch=sm_89 --fmad=false -shared -Xcompiler=-fPIC`로 `exact_prefill_norm.cu`를 빌드한다. `bench_exact_prefill_norm`은 라이브러리와 출력 CSV를 받는다. `bench_exact_prefill_norm_model`에는 체크포인트, WikiText parquet, 라이브러리, 출력 CSV, `--budget-mib 4.5|8.5 --chunk 568|512`를 전달한다. 초기 방법은 `--keep-activation-reference`를 지정한다. 독립 예약 상한은 `--only METHOD --native-cap-mib MIB`, 프로파일은 `--blocks 1 --nsight`를 사용한다.

[4,096·8,192토큰 모델 전체 대조](long-prefill/README.ko.md)에서 프롬프트 길이와 예약 상한을 바꿔 재검증했다.

[타일 단위의 정확한 PyTorch 대조](striped-control/README.ko.md)를 추가했다. 6,524 MiB에서 128행 대조도 실행됐고 warp 경로와 동일한 실제 예약 피크에서 시간을 비교했다.

[프리필·디코드 정규화를 독립적으로 바꾼 동시 실행](concurrent-wave/README.ko.md)을 세 체크포인트에서 검증했다.
