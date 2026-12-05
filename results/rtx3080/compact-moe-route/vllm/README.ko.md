# 실제 Granite 라우팅에서 vLLM과 비교

RTX 3080, driver 610.88, PyTorch 2.14.0+cu132, Triton 3.8.0, vLLM 0.34.0. Granite에서 수집한 검증 구간의 0·12·23번째 레이어, 프로세스 3개, 입력 크기별 9개 쌍이다. 실제 라우팅 ID와 가중치, 동일한 합성 FP16 입력과 전문가 가중치, 32전문가·top-8·H=1024·F=512를 사용했다. 전체 경로의 CUDA Graph 입력 갱신은 전문가 ID를 순환 이동하고 활성값 부호를 바꿨다. 각 비교에서 두 구현에 같은 입력을 준다. 11묶음 × 40회 CUDA Graph 재실행을 CUDA 이벤트로 교차 측정했다.

- **라우팅 준비**는 vLLM의 네이티브 `moe_prepare_scatter`를 재사용 scratch로 실행한다. 반환 메타데이터는 vLLM이 시작 오프셋과 역위치, 프로젝트가 끝 오프셋·역위치·토큰 ID다. 출력 크기는 논리적 배열 바이트다. 정렬 작업 공간과 allocator 예약 메모리는 별개다. vLLM의 역위치가 유효한 순열이고 전문가 순서·끝 오프셋이 일치하는지 확인했다.
- **출력 병합**은 `moe_unpermute`와 프로젝트의 `combine`에 같은 전문가 출력, 라우팅 가중치, 동등한 역위치를 전달한다. 양쪽 출력은 미리 할당했다. 입력 갱신 후 혼합 폭과 프로젝트 Int32는 정확히 일치했고, vLLM과 프로젝트는 설정한 오차 허용 범위를 통과했다.
- **전문가 순방향**은 `fused_experts`와 프로젝트의 라우팅 준비·SwiGLU 전문가·출력 병합을 비교한다. 시작점은 계산된 top-k다. vLLM에 해당 크기의 RTX 3080 튜닝 파일이 없어 기본값으로 실행했다. 구간별 대조는 분리 연산 출력을 사용했고 프로젝트 혼합 폭은 Int32와 정확히 일치했다. 피크 메모리는 그래프 밖에서 호출한 경우의 PyTorch 추가 할당량이다.

## 결과

| 토큰 | 준비 vLLM / 혼합 폭 (µs) | 순방향 vLLM / 혼합 폭 (µs) | 순방향 혼합 폭이 빠른 쌍 |
|---:|---:|---:|---:|
| 1 | 11.88 / 8.04 | 58.98 / 149.32 | 0/9 |
| 32 | 12.93 / 9.09 | 256.92 / 382.92 | 0/9 |
| 128 | 13.64 / 23.99 | 254.98 / 453.63 | 0/9 |
| 512 | 17.20 / 31.00 | 560.26 / 563.00 | 4/9 |
| 2,048 | 53.84 / 41.67 | 1,899.90 / 1,641.52 | 9/9 |

각 열은 9개 프로세스·레이어별 중앙값을 다시 집계한 중앙값이다. 출력 병합 단독의 쌍별 지연 변화 중앙값은 토큰 수에 따라 −3.9%~+0.2%였다. 2,048토큰에서 프로젝트 Int32 경로도 1,654.50 µs를 기록했다. 같은 크기에서 혼합 폭의 피크 추가 할당량은 50,397,696 B, 프로젝트 Int32는 50,463,232 B, vLLM은 54,609,920 B였다. 프로젝트 내부에서 인덱스 폭을 바꿔 절약한 양은 65,536 B다. [요약](summary.txt)

## 논문 결과와의 비교 범위

- [MonoMoE](https://arxiv.org/html/2609.04244v1)의 [공개 FlashInfer 경로](https://docs.flashinfer.ai/api/fused_moe.html#monomoe-single-kernel-block-fp8-sm90a)는 Hopper SM90a, Qwen3.5-35B 형태, Block FP8을 대상으로 하고 라우터도 커널에 포함한다. RTX 3080에서 해당 구현을 실측할 수 없다. 전문가 내부의 8비트 순번과 본 실험의 전체 출력 역위치는 주소 공간도 다르다.
- [One-Sided Expert-Parallel All-to-All](https://arxiv.org/html/2611.13188v1#S5.SS3)은 8×B300 NVLink에서 모델의 분산 dispatch, 전문가 연산 및 combine을 측정하고, 첫 행렬곱에 TMA gather4를 사용한다. 현재 장비는 단일 RTX 3080이다.
- [Freire 등의 CSR](https://journal.info.unlp.edu.ar/JCST/article/download/2921/1882#page=4)과 [Aliaga 등의 압축 COO](https://doi.org/10.554/IR/1000131540)는 희소 행렬의 인덱스 폭 및 GPU SpMV 관련 연구다. 원본 연산은 MoE 전문가 호출과 출력 병합을 제공하지 않는다. 프로젝트 내 [최소 폭 후보와 혼합 폭 후보의 비교](../compact-summary.txt)는 같은 MoE 연산에서 좁은 인덱스의 효과를 확인한다.

## 재현

저장소 루트에서 [라우팅 캡처](../../../../experiments/compact_moe_route/README.ko.md)를 만든 뒤 실행한다.

```bash
export PYTHONPATH=.
for seed in 1 2 3; do
  python experiments/compact_moe_route/compare_vllm.py results/local/granite-route.pt \
    "results/local/route-vllm-$seed.csv" --seed "$seed"
  python experiments/compact_moe_route/compare_vllm.py results/local/granite-route.pt \
    "results/local/combine-vllm-$seed.csv" --seed "$seed" --combine-only
done
```
