# CUDA Graph Nsight Systems의 병합과 FC2 시간

두 경로 모두 2,048토큰을 512행씩 나누고 같은 타일 정렬, M=16, 레이어별 workspace 할당을 사용했다. RTX 4090에서 모델별로 프로파일 순서를 바꾸어 두 독립 입력을 재실행했다. 아래 시간은 해당 단계의 GPU 커널 합이다. 프로파일 순서와 입력을 동시에 바꿨으므로 표의 두 열에서 순서 영향과 입력 영향을 따로 추정할 수 없다.

| 모델 | 병합 호출/레이어 | 병합 누적 → 복원, 입력 253952 / 205824 | FC2 누적 → 복원, 입력 253952 / 205824 | 복원 커널 |
|---|---:|---:|---:|---:|
| Granite 3.0 1B | 17 → 8 | 0.792→0.486 / 0.792→0.499 ms | 8.349→7.289 / 8.061→7.495 ms | 0.162–0.163 ms |
| Granite 3.1 3B | 21 → 8 | 1.369→0.792 / 1.355→0.791 ms | 17.282→19.121 / 15.833→17.795 ms | 0.283–0.284 ms |
| OLMoE-1B-7B | 17 → 8 | 0.797→0.764 / 0.805→0.799 ms | 24.672→25.431 / 24.647→21.423 ms | 0.173 ms |

Granite 두 모델의 병합 GPU 시간은 두 입력에서 37–42% 줄었다. OLMoE에서는 지연 차이가 1–4%였다. Granite 3.1의 FC2 합은 두 입력 모두 늘었다. 이 효과와 복원 자체의 비용이 병합 시간의 절감을 상쇄할 수 있다. 전체 커널 시간과 라우팅 준비·FC1은 `stages.csv`, 개별 GPU 타임스탬프는 `kernel-trace.csv.gz`에 있다.

`../experiment-tuned.patch`를 적용한 `bench_retired_norm_model`에서 `--tiled-route --sweep-chunks 512 --donation-inplace --layer-scratch --slab-chunks 512 --modes prefix_512 slab_512 --samples 1 --replays 1 --nsight --offsets 205824 253952`으로 재현한다. 두 번째 캡처는 `--modes`와 `--offsets`의 순서를 각각 뒤집었다. Nsight Systems 2024.4.2로 CUDA Graph 노드 추적을 켰다. 각 Graph는 프로파일 전에 FP16 마지막 logits와 전체 KV를 대조했다.
