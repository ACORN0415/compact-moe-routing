# 더 긴 프리필에서 정확한 RMSNorm과 예약 상한 비교

RTX 4090의 Granite 3.0과 OLMoE는 4,096토큰, Granite 3.1은 8,192토큰으로 실제 FP16 전체 프리필을 실행했다. 여기서는 비교 경로 모두에서 마지막 읽기 직후 전문가 활성값의 참조를 해제했다. Granite의 정규화 공간 재사용 묶음은 568토큰, OLMoE는 512토큰이다. WikiText의 별도 오프셋 201728·258048을 사용했고, 각 모델의 60회 Graph 타이밍에서 마지막 로짓, 토큰과 유효 KV가 프로젝트 기준과 비트 일치했다. [Granite 3.0](granite.csv) · [Granite 3.1](granite31.csv) · [OLMoE](olmoe.csv) · [쌍별 집계](paired-summary.csv)

| 모델 | 원래 PyTorch / FP32 작업 텐서 하나 / warp와 소유권 이전 | 원래 PyTorch 대비 쌍별 지연 단축 | 재캡처의 절대 변동 |
|---|---:|---:|---:|
| Granite 3.0 · 4,096 | 68.01 / 68.75 / 63.21 ms | 6.33% · 8/10 | 6.44% |
| Granite 3.1 · 8,192 | 317.65 / 313.45 / 294.96 ms | 7.05% · 10/10 | 0.76% |
| OLMoE · 4,096 | 239.56 / 238.51 / 235.91 ms | 1.29% · 8/10 | 0.92% |

Granite 3.1에서 정규화 저장 위치와 잔차 커널을 유지한 warp 정규화만도 5.83% 단축됐고 열 쌍 모두 빨랐다. 다른 두 체크포인트의 변화는 같은 Graph 재캡처의 변동과 겹치거나 폭이 작았다.

| Granite 3.1 · 8,192 · 독립 프로세스 | 원래 PyTorch | FP32 작업 텐서 하나 | warp 정규화만 / 소유권 이전 |
|---|---|---|---|
| 기본 native · 7,164 MiB | 완료 · 7,164 MiB | 완료 · 7,116 MiB | 둘 다 완료 · 7,064 MiB |
| Expandable 12 MiB · 7,042 MiB | 캡처 OOM | 캡처 OOM | 둘 다 완료 · 7,030 MiB |

7,042 MiB에서 기본 경로와 한 작업 텐서 경로는 각각 48 MiB와 24 MiB를 추가 요청하다가 실패했다. 이 표는 568토큰 묶음에 대한 관측이다. 다른 전문가 스케줄의 앞선 실험에서는 전체 FP32 작업 텐서 하나를 재사용하는 경로도 7,042 MiB를 통과했다. Granite 3.0과 OLMoE는 이번에 택한 낮은 예약 상한에서 모든 경로가 실패했다. [전체 상한 원본](status.csv) · [정확한 비교의 실제 예약 피크](cap-summary.csv) · [앞선 2,048토큰 묶음 대조](../../norm-storage-rebuild/expanded-workspace/compact-rms/README.ko.md)

[구현과 재현](../README.ko.md)의 `bench_exact_prefill_norm_model`에 `--tokens 4096|8192 --offsets 201728 258048 --blocks 5`를 전달한다. 상한 실험은 `--only METHOD --native-cap-mib MIB`와 `PYTORCH_ALLOC_CONF=backend:native` 또는 `backend:native,expandable_segments:True,large_segment_size_mb:12`에서 각각 실행한다.

[기존에 튜닝한 2,048토큰 전문가 묶음](tuned-workspace/README.ko.md)에서 같은 실제 예약 피크의 장문 비교를 반복했다.
