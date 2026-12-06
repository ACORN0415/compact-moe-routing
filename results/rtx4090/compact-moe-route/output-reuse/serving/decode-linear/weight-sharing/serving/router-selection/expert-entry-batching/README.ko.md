# PyTorch RMSNorm의 요청 묶음화 수치 대조

RTX 4090의 실제 FP16 Granite 3.0·3.1과 OLMoE에서 디코드의 attention 출력과 원래 잔차를 캡처했다. 두 WikiText 입력의 첫·중간·마지막 층에서 요청 폭 1·2·4·6·8을 검사했다. 개별 잔차 계산 뒤 RMSNorm만 묶어 호출하거나 잔차 덧셈과 RMSNorm을 모두 묶었다. 각 요청의 라우터 GEMV는 원래 행 크기로 유지했고, 선택은 같은 15단계 CUDA 융합을 썼다. 토큰마다 attention을 독립 실행하고 다른 연산을 묶는 방식은 ORCA의 selective batching에 선례가 있다. [ORCA](https://www.usenix.org/conference/osdi22/presentation/yu)

| 모델 | 두 연산을 묶은 잔차 일치 | 정규화 활성값 일치 | 라우터 점수 일치 | 전문가 ID와 FP16 확률 일치 |
|---|---:|---:|---:|---:|
| Granite 3.0 | 378/378 | 372/378 | 372/378 | 378/378 |
| Granite 3.1 | 378/378 | 363/378 | 372/378 | 378/378 |
| OLMoE | 378/378 | 375/378 | 378/378 | 378/378 |

같은 Graph에서 입력을 A→B→A로 바꾸고 재생 전에 출력에 0을 썼다. 표는 라우터까지 실행한 Graph를 기준으로 각 케이스의 검사 결과를 한 번씩 합쳤다. 두 묶음 방식의 정규화 값이 달라졌고, Granite 두 모델에서는 일부 점수 차이까지 전달됐다. 세 모델 모두 비트 일치 조건에서 탈락해 전체 모델 경로에 적용하지 않았다. [검사 상태](status.csv) · [폭별 결과](summary.csv) · [원본](raw.csv.gz)

라우터 선택까지 포함한 CUDA 이벤트 시간은 Granite 3.0의 8행에서 100.75→29.38 µs, Granite 3.1의 8행에서 104.10→31.39 µs, OLMoE의 6행에서 73.93→26.93 µs였다. 독립 Graph는 검사용 잔차 출력을 보관하고 기준의 활성값을 GEMV 전에 합쳤다. 따라서 이 수치는 연산 구간 대조에 한정된다. 세 모델의 전체 모델 대조는 [기존 융합 선택 결과](../fused-serving/README.ko.md)를 참고한다.

재현하려면 기존 [동시 실행 패치](../fused-serving/experiment.patch)를 적용한 작업 트리의 `experiments/compact_moe_route`에 이 디렉터리의 두 Python 파일을 놓는다. `python -m experiments.compact_moe_route.bench_decode_expert_entry MODEL CORPUS SELECTOR.so OUTPUT.csv`를 실행한다. [배치 코드](decode_expert_entry.py) · [검사 코드](bench_decode_expert_entry.py)
