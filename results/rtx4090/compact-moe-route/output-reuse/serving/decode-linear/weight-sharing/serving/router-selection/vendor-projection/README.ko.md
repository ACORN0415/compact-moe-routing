# 포인터 배열 cuBLAS를 전체 디코드 Graph에 넣은 대조

RTX 4090에서 [같은 라우터 선택](../README.ko.md)에 세 투영을 연결했다. 기준은 singleton GEMV를 호출해 점수를 모으고, 비교 경로는 하나의 32레인 CUDA 그리드 또는 `cublasHSHgemvBatched`를 사용한다. 두 묶음 투영은 먼저 요청 활성값을 같은 방식으로 모은다. 동일 FP16 라우터 점수·선택 순서, 기존 슬롯 전문가 커널 및 나머지 모델을 사용한다. [cuBLAS API](https://docs.nvidia.com/cuda/archive/12.6.3/cublas/index.html#cublas-t-gemvbatched)

CUDA Graph 캡처에서 각 층의 가중치·입력·출력 주소를 모아, 캡처가 끝난 뒤 주소표를 한 번 업로드했다. 각 디코드 스텝과 층은 별도 주소표 행을 가진다. 재생 중에는 그 주소에서 새 활성값을 읽는다. 캡처 당시 cuBLAS가 현재 CUDA 스트림과 호스트 스칼라 모드를 사용하는지 검증했다. 주소표는 조건마다 동일하게 할당해 교차 비교의 모든 경로가 표의 상주량을 공유했다. [실험 코드](experiment.patch)

| 조건 | 주소표 | Native 예약 피크 | CUDA 준비 · 32레인 / cuBLAS | B2 CPU 토큰 단축 · 32레인 → cuBLAS | singleton의 동일 Graph A/A |
|---|---:|---:|---:|---:|---:|
| Granite 3.0 · 전체 SM | 9,216 B | 3,454 MiB | 173.57 / 193.58 ms | +0.325 ms · 20/32 | +0.259 ms |
| Granite 3.1 · 전체 SM | 12,288 B | 7,574 MiB | 229.25 / 252.06 ms | +0.573 ms · 17/32 | −3.248 ms |
| OLMoE · 디코드 32 SM | 4,608 B | 15,186 MiB | 127.57 / 136.48 ms | +1.593 ms · 19/32 | −3.469 ms |

준비 시간에는 워밍업, 단계별 Graph 캡처 및 해당하는 주소표 업로드가 들어 있다. 두 묶음 투영 사이의 CPU 공개 차이는 전체 프로세스에서 측정한 동일 Graph 비교의 변동과 겹쳤다. 모델·입력의 같은 제출 순서로 비교한 투영별 native 예약 피크는 같았으며 NVML은 경로 모두를 포함한 프로세스 최대를 기록했다. [준비·메모리](memory-and-setup.csv) · [대응 지연](pairs.csv) · [요약](summary.csv) · [NVML 원본](nvml-samples.csv.gz)

새 입력으로 재생한 A→B→A 검증에서 전체 FP16 로짓, 토큰, KV와 보호값이 기준과 일치했다. 별도로 384회 타이밍 재생에서 같은 토큰을 확인했다. [실행 원본](waves.csv.gz) · [상태](status.csv)

`e14bbce`에 `git apply --unidiff-zero experiment.patch`를 적용한다. [기존 전체 모델 대조](../README.ko.md)와 같은 설정에 `--gemv-paired router-vendor --share-decode-logits split --blocks 8 --offsets 122880 192512`를 사용한다. 마이크로 대조는 cuBLAS가 독립 입력 주소를 직접 사용한다. 이 실험은 전체 Graph에서 두 묶음 투영에 같은 입력 배치를 적용했다. [마이크로 대조](../projection-controls/README.ko.md)
