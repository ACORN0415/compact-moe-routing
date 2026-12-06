# 현재 라우팅으로 GPU에서 토큰 묶음을 정렬하는 MoE 프리필

출력 재사용의 토큰 묶음 크기는 예산으로 정한다. 같은 경계를 유지한 채 각 토큰의 top-k 전문가 집합이 비슷한 토큰을 묶으면, 작은 묶음 사이에 흩어진 전문가 행의 타일을 줄일 수 있다. 여기서는 현재 top-k에서 전문가 빈도를 세고, 빈도와 전문가 ID 순으로 순위를 부여한다. 토큰마다 순위 비트를 설정한 UInt64 집합을 만들고 안정 정렬한다. RTX 4090에서 CUDA 블록 하나가 CUB 정렬까지 실행하며 전역 메모리에는 스케줄 행에서 원래 행을 찾는 UInt16 표 하나만 남긴다. 2,048토큰에 4,096 B다. 라우트 준비가 이 표로 원래 활성값과 ID를 찾고, 기존 전문가와 병합이 같은 FP16 경계와 top-k 순서를 유지한다. 마지막 커널은 기존 잔차에 결과를 원래 행 순서로 반영한다. [실험 코드](experiment.patch)

실제 Granite 3.0·3.1과 OLMoE FP16 가중치, WikiText 프리필 2,048토큰의 첫·중간·마지막 레이어 활성값과 라우팅을 사용했다. 고정 계획 대조는 CPU에서 만든 순서표만 GPU에 전달했다. 통합 경로는 실제 attention 뒤 잔차를 사용했고, CUDA Graph 시간에 GPU 순위 계산과 정렬, 전문가 FC1·FC2, 병합과 잔차 기록을 포함했다. 반복 사이 원본 잔차를 되돌리는 벤치마크용 복사는 양쪽 타이밍에서 제외했다. CPU에서 구한 외부 입력의 빈도표를 고정하는 대조에는 추가 할당 512 B를 포함했다. 층당 예산은 외부 scratch, 출력, 라우팅 및 순서표의 관측 추가 할당 기준이다. [고정 Granite](fixed-granite.csv) · [고정 Granite 3.1](fixed-granite31.csv) · [고정 OLMoE](fixed-olmoe.csv) · [온라인 Granite](online-granite.csv) · [온라인 Granite 3.1](online-granite31.csv) · [온라인 OLMoE](online-olmoe.csv)

| RTX 4090 | 층당 상한 | 온라인 순위·정렬 GPU 시간 | 전체 예산을 쓰는 원래 순서 대비 지연 단축 | 같은 묶음과 주소 접근의 항등 순서 대비 | 같은 묶음의 M=16 활성 타일 감소 | 온라인 경로의 최대 추가 할당 |
|---|---:|---:|---:|---:|---:|---:|
| Granite 3.0 | 4.5 MiB | 20.48 µs | 32.57% · 24/24 | 31.86% · 24/24 | 4.04% | 4,717,056 B |
| Granite 3.1 | 6.75 MiB | 22.53 µs | 13.46% · 22/24 | 12.63% · 24/24 | 2.46% | 7,076,352 B |
| OLMoE | 8.5 MiB | 28.62 µs | 22.43% · 24/24 | 23.88% · 24/24 | 7.56% | 8,909,312 B |

지연과 타일 감소는 세 레이어의 24쌍 중앙값이다. 같은 묶음 대조는 동일한 UInt16 표를 읽고 같은 주소 복원 커널을 사용한다. CPU 탐욕 순서를 GPU에 미리 넣은 경우 고정 항등 순서 대비 잔차 포함 지연이 Granite 3.0·3.1과 OLMoE에서 각각 31.98%, 23.62%, 33.83% 줄었다. 이 행에는 CPU 계획 시간이 빠져 있다. 다른 입력에서 만든 순서를 그대로 적용했을 때는 세 모델에서 중앙값이 0.91–5.20% 느려졌다. 전문가별 빈도 순위만 외부 입력에서 고정하고 실제 입력의 집합을 GPU에서 정렬하면 세 모델에서 개선 방향은 유지됐고 Granite 3.1의 감소 폭은 작아졌다. [쌍별 요약](paired-summary.csv)

고정 계획의 타이밍 1,008행과 온라인 실험의 전문가 또는 전문가·잔차 타이밍 864행에서 출력 기준을 통과했다. 기준은 프로젝트의 일반 순서 실행이다. 체크포인트의 Hugging Face eager 전문가 구현과 프로젝트의 독립 FP16 연산 차이는 원본의 `checkpoint_bit_mismatches`에 기록했다. 온라인 정렬 자체는 Expert32·40·64, 토큰 1·511·512·513·2,047·2,048·2,049에서 동적·고정 순위, 중복 서명과 입력 교체 A→B→A, 순서표 양쪽 보호값을 모델별 126회 검사했다. 레이어에서도 실제 두 입력을 같은 주소에 번갈아 쓰고 순서표를 오염시킨 뒤 복원했다. 레이어 추가 피크는 eager allocator로 독립 계측했다. 전체 모델의 CUDA Graph 예약 피크와 처리량은 후속 실험에서 직접 계측한다.

ExpertFlow는 GPU에 올린 전문가와 예측한 경로를 이용해 토큰을 재배치하고, Read-ME는 전문가 활성화 패턴이 닮은 토큰끼리 묶는다. 여기서 검증한 범위는 GPU 한 장에 가중치가 상주할 때, 메모리 상한이 정한 묶음 경계를 유지하면서 실제 top-k로 순서를 즉석에서 만들고 미기록 출력 재사용에 직접 연결하는 방식이다. [ExpertFlow](https://arxiv.org/html/2410.17954v2#S3.SS3) · [Read-ME](https://papers.nips.cc/paper_files/paper/2024/file/d298cf34e4539f9134db7f38b42f69fe-Paper-Conference.pdf#page=6)

`fc50157`에서 패치를 적용한다. CUDA 12.6의 `nvcc -O3 -arch=sm_89 -shared -Xcompiler=-fPIC`로 `experiments/compact_moe_route/prefill_affinity_order.cu`를 빌드한다. `bench_prefill_affinity_gpu`와 `bench_affinity_order_online`에 모델 경로, WikiText parquet, 출력 CSV와 표의 예산을 넘긴다. 온라인 실험에는 공유 라이브러리 경로도 필요하다. 패널 폭은 Granite 3.0·3.1에서 128열, OLMoE에서 256열이다. [고정 계획 실행 상태](status-fixed.csv) · [온라인 실행 상태](status-online.csv)

[모델 전체 프리필과 독립 예약 상한](whole-prefill/README.ko.md)에서 기존 정규화 공간 재사용까지 비교했다.

[온라인 순서표와 이미 읽은 정규화 행의 결합](retired-prefix/README.ko.md)도 실험했다.
