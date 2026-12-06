# vLLM과 정확한 융합 선택기의 동일 프로세스 비교

RTX 4090에서 vLLM 0.8.5, PyTorch 2.6.0+cu124, [정확한 CUDA 선택기](../../fused-exact/README.ko.md)의 15단계 경로를 같은 프로세스에서 실행했다. [동일한 체크포인트 점수](../../projection-controls/README.ko.md)를 각 Graph에 놓았다. 출력은 순서 있는 전문가 ID와 FP16 확률이다. vLLM의 FP32 확률에는 FP16 변환을 적용했다. 정확한 선택기는 Int64, vLLM은 Int32 전문가 ID를 반환했으며 수치 값과 순서를 비교했다. 같은 PyTorch 배치 Graph의 반복 측정도 섞었다.

| 실제 디코드 점수 | 기존 PyTorch 배치 · 동일 Graph 반복 | vLLM 0.8.5 | 정확한 융합 | 순서와 확률 비트 · vLLM / 정확한 융합 |
|---|---:|---:|---:|---:|
| Granite 3.0 · 8행 | 13.77 / 13.78 µs | 10.39 µs | 5.25 µs | 47/48 · 48/48 |
| Granite 3.1 · 8행 | 14.11 / 14.11 µs | 14.02 µs | 5.29 µs | 45/48 · 48/48 |
| OLMoE · 6행 | 12.73 / 12.73 µs | 8.70 µs | 5.37 µs | 36/36 · 36/36 |

배치 폭 1·2·4·6·8에서 두 입력의 첫·중간·마지막 층을 측정했다. Graph를 섞어 실행하고 32회 재생당 CUDA 이벤트 평균을 구했다. 표는 케이스마다 6개 순회와 6개 입력의 36개 측정값 중앙값이다. 정렬·확률 일치는 각 입력에서 한 번 세었다. 세 모델의 실제 점수와 두 동률군에서 정확한 융합의 전문가 순서와 확률이 모두 일치했다. 위 표 폭의 동일 점수 행은 vLLM에서 전문가 집합이 모두 같았고 순서가 모두 달랐다. 일부 인위적 softmax 경계 점수에서는 Granite의 집합도 달랐다. [원본](raw.csv.gz) · [모든 폭·동률 결과](summary.csv) · [실행 상태](status.csv)

이 비교의 시간 범위는 라우터 점수부터 전문가 ID와 FP16 확률을 쓰기까지다. 사용한 외부 구현은 vLLM 0.8.5다. `PYTHONPATH=../../fused-exact python bench_vllm_exact_selector.py FIXTURE.json.gz OUTPUT.csv LIBRARY.so`로 재실행한다. [실험 코드](bench_vllm_exact_selector.py)
