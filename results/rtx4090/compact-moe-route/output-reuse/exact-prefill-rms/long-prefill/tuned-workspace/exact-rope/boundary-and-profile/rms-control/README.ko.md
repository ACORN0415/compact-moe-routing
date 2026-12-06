# 6,970 MiB에서 PyTorch RMSNorm 타일 크기 대조

RTX 4090의 FP16 Granite 3.1에서 8,192토큰 프리필을 실행했다. 세 방식 모두 제자리 RoPE, 2,048토큰 전문가 묶음, 동일 FC1·FC2 실행, 16.5 MiB 외부 전문가 예산을 사용했다. 정확한 PyTorch FP32 256행·512행 타일과 warp RMSNorm을 독립 프로세스로 실행하고, 두 번째 반복은 순서를 뒤집었다. 두 WikiText 오프셋 213504·262144를 사용했다. [실행 순서](status.csv) · [쌍별 시간과 피크](pairs.csv)

| 방식 | 첫 반복 지연 중앙값 | 역순 반복 지연 중앙값 | Graph 예약 피크 |
|---|---:|---:|---:|
| PyTorch · 256행 | 282.04 ms | 288.42 ms | 6,970 MiB |
| PyTorch · 512행 | 267.72 ms | 277.02 ms | 6,970 MiB |
| Warp | 254.20 ms | 253.12 ms | 6,970 MiB |

256행 타일 대비 쌍별 지연 단축 중앙값은 반복별 9.87%와 12.24%였다. 더 빠른 512행 대조 대비 5.05%와 8.61%였으며 네 쌍 모두 빨랐다. 세 방식은 예약 상한을 충족했고 warp의 Graph 할당 피크는 256행과 512행 대비 각각 1.5·3.0 MiB 작았다. 시간은 두 프롬프트에서 수집했으며 같은 방법의 독립 재캡처 변동은 이 실험에서 따로 추정하지 않았다.

모든 완료 실행에서 실제 Q·K 비트와 stride, Graph 마지막 로짓·토큰·유효 KV가 PyTorch 경로와 일치했다. [실험 패치](../../experiment.patch)를 적용한 뒤 부모의 실행 방식에 `--rope inplace --native-cap-mib 6970 --offsets 213504 262144 --samples 9 --replays 2`을 사용하고 `--stripe-rows 256`, `--stripe-rows 512`, `--warp-norm-library`를 바꿨다.
