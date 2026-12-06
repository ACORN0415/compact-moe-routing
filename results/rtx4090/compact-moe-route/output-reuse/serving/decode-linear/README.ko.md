# 실제 디코드 투영을 묶을 때의 FP16 비트 변화

RTX 4090의 Granite 3.0, Granite 3.1, OLMoE 실제 디코드에서 처음·중간·마지막 레이어의 Q/K/V/O 입력을 보관했다. 서로 다른 길이의 KV를 가진 실제 요청에서 독립 입력 두 개와 동시 요청 수 2·4·8을 사용했다. attention과 KV 기록은 개별 요청의 그대로 실행했다. 이 실험은 수집한 입력에 대해 각 투영만 다시 계산하며, 개별 요청의 원래 `Linear`를 FP16 기준으로 사용한다.

| 모델 | 개별 Q/K/V/O·회전 QKV에서 비트 일치한 포인터 배열 GEMV | 밀집 투영, 입력 모으기 포함 | 행렬 stride를 0으로 설정한 `torch.bmm` |
|---|---:|---:|---:|
| Granite 3.0 | 12 / 78 | 0 / 78 | 12 / 72 |
| Granite 3.1 | 15 / 78 | 0 / 78 | 15 / 72 |
| OLMoE | 0 / 78 | 0 / 78 | 0 / 72 |

포인터 배열 방식은 cuBLAS `cublasHSHgemvBatched`에 같은 읽기 전용 가중치 주소와 각 요청의 개별 입력·출력 주소를 준다. 출력 폭이 같은 Q/K/V는 같은 호출에 넣었고, 폭이 다른 Granite의 Q와 K/V는 두 호출을 사용했다. 하나의 대형 가중치 행렬을 만드는 대신 작업별 행렬 포인터를 유지해도, 배치 호출이 단일 요청과 같은 FP16 결과를 보장하지 않았다. [cuBLAS Level-2 batched GEMV](https://docs.nvidia.com/cuda/archive/12.6.3/cublas/index.html#cublas-t-gemvbatched)

세 레이어 QKV를 차례로 읽는 별도 Graph에서 한 요청의 Q/K/V를 끝내고 다음 요청을 실행하거나, Q를 모든 요청에서 끝내고 K·V로 진행하는 두 정책은 전 조건에서 비트 단위로 일치했다. 8요청에서 두 시간의 중앙값은 Granite 3.0 171.01→171.01 µs, Granite 3.1 252.62→252.93 µs, OLMoE 453.12→450.56 µs였다. 같은 OLMoE 비교의 포인터 배열 호출은 166.91 µs였고 원래 FP16과 다른 원소가 있어 전체 디코드의 정확한 대조로 사용하지 않았다. 표의 정확성은 각 조건의 GPU Graph로 계산했다. [Granite 3.0](granite.csv.gz) · [Granite 3.1](granite31.csv.gz) · [OLMoE](olmoe.csv.gz)

Yang 등은 Hopper와 Blackwell의 cuBLAS GEMM에서 부분합·병합 순서를 복원했고, CoRun은 배치 형상을 고정해 재현성을 확보했다. 이 대조의 목적은 RTX 4090에서 **이미 사용 중인** 단일 요청 FP16 투영을 보존하는 비용을 측정하는 것이다. [Yang 등](https://arxiv.org/abs/2609.11356) · [CoRun](https://arxiv.org/abs/2608.14376)

`bench_decode_linear MODEL CORPUS OUTPUT --repeats 12`로 모델마다 5,472개 GPU·호스트 측정을 재현한다. 고정 포인터 배열의 GPU 바이트를 각 행에 기록했다. 모으는 비용을 포함하는 경로는 세 레이어 QKV에서 레이어당 한 번만 Q/K/V 공통 입력을 모은다.

후속 실험에서는 SM89의 단일 요청 GEMV가 선택한 FP32 합산 순서를 복원했다. 5개 행렬 형태의 계산 트리에서 세 모델의 실제 출력 276,480개를 비트 단위로 재현했다. [합산 순서 복원과 원본](reduction-tree/README.ko.md)
