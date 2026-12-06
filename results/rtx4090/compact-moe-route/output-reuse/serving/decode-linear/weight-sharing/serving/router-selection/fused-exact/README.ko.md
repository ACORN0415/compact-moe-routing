# PyTorch의 FP16 라우터 동률 순서를 재현하는 CUDA 선택기

RTX 4090에서 이미 배치화한 PyTorch 선택과, 요청당 한 워프에서 top-k 및 softmax를 실행하는 CUDA 선택기를 비교했다. 동일한 FP16 라우터 점수를 입력하며, 전문가 ID는 원래 순서의 Int64, 라우터 확률은 FP16으로 반환한다. Granite의 32·40 전문가에서는 선택 후 top-8만 FP32로 정규화한다. OLMoE의 64 전문가에서는 FP32 softmax 결과를 만들어 그 값으로 top-k를 선택한다.

각 워프는 FP32 값의 순서를 보존하는 radix 키로 여덟 번째 임계값을 찾는다. 임계값보다 큰 항목을 전문가 인덱스 순서로 먼저 쓰고, 임계값과 같은 항목을 같은 순서로 채운다. 그런 다음 PyTorch의 작은 정렬이 사용하는 32자리 비교 교환과 동률 방향을 재현한다. 앞 8자리만 계산하는 변형은 일반 8자리 네트워크 끝에 세 단계 내림차순 병합을 두 번 더 넣는다. 동률을 포함해 라벨이 있는 8개 점수가 만들 수 있는 545,835개의 모든 순서를 열거했다. 12단계 변형과 15단계 원형은 모든 경우에 ID 순서가 같았다. 일반 6단계 8자리 정렬은 438,971개에서 일치했다. [PyTorch top-k](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/aten/src/ATen/native/cuda/TensorTopK.cu) · [정렬 비교](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/aten/src/ATen/native/cuda/SortUtils.cuh) · [순서 검사 원본](sort-network.csv)

FP32 softmax는 같은 워프의 비교·누적 순서와 마지막 나눗셈을 재현한다. 실제 점수, 동률을 만든 점수, 임의 FP16 비트 패턴, 서브노멀, 여러 범위의 정규분포, Inf·NaN을 포함해 모델별 29,016개 행에서 두 CUDA 변형 모두 전문가 ID 순서와 확률 비트가 일치했다. 별도 A→B→A Graph 재생에서도 매번 출력 버퍼를 채우기 전 오염시켜 각 변형의 모델별 추가 24개 행을 검사했다. OLMoE의 FP32 정규화 중간값 1,835,520개도 일치했다. [PyTorch softmax](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/aten/src/ATen/native/cuda/PersistentSoftmax.cuh) · [GPU 정확성 원본](exact.csv.gz) · [OLMoE FP32 원본](normalized.csv)

| 실제 디코드 점수 | 기존 배치 선택 | 15단계 융합 | 12단계 융합 | 동일 PyTorch Graph A/A |
|---|---:|---:|---:|---:|
| Granite 3.0 · 8요청 | 10.98 µs | 2.34 µs | 2.35 µs | 10.97 µs |
| Granite 3.1 · 8요청 | 11.33 µs | 2.37 µs | 2.39 µs | 11.27 µs |
| OLMoE · 6요청 | 9.86 µs | 2.46 µs | 2.49 µs | 9.84 µs |

같은 PyTorch 2.14.1·CUDA 12.6 프로세스에서 64회씩 Graph를 재생해 재생당 CUDA 이벤트 경과 시간의 중앙값을 계산했다. 측정 범위는 점수를 읽은 뒤 ID와 확률을 쓰는 구간이다. 12단계 변형에서 추가 시간 단축은 관측하지 못했다. [모든 폭의 시간](timing-summary.csv) · [타이밍 원본](timing.csv.gz) · [컴파일 자원](resource-usage.txt)

Transformer Engine도 softmax를 top-k의 전후에 두는 융합 선택을 제공한다. 여기서 고정한 수치 조건은 체크포인트별 softmax 위치와 함께, 지정한 PyTorch CUDA 버전의 32자리 네트워크가 만드는 동률 순서와 원래 FP16 확률 비트까지 재현하는 것이다. [Transformer Engine 라우터](https://docs.nvidia.com/deeplearning/transformer-engine/features/mixture_of_experts/mixture_of_experts.html#router) · [실제 점수의 vLLM 대조](../vllm-selector/README.ko.md)

이 디렉터리에서 `nvcc -O3 -arch=sm_89 -std=c++17 --shared -Xcompiler=-fPIC exact_router_selection.cu -o exact_router_selection.so`로 빌드한다. `python bench_exact_router_selection.py exact_router_selection.so FIXTURE.json.gz OUTPUT.csv`에 [저장된 모델별 점수](../projection-controls/README.ko.md)를 전달한다. CPU 정렬 대조는 `python verify_sort_network.py`로 실행한다. [검증 상태](status.csv)
