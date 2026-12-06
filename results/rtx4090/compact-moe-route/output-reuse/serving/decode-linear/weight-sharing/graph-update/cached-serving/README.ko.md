# CUDA Graph 노드 캐시와 실행 Graph 복제의 비용

RTX 4090에서 같은 PyTorch 캡처를 사용해 두 디코드 정책을 실행했다. OLMoE는 Q/K/V/O를 CTA당 두 요청으로 고정하고 어휘 투영의 CTA당 요청 수를 1에서 4로 바꿨다. Granite 3.1은 기존 Q/K/V/O와 CTA당 두 요청을 비교했다. Mooncake ToolAgent·Conversation 구간 두 곳에서 두 제출 시점을 사용했다. 각 행에는 세 정책 순서에 걸친 120회 재생이 있고, FP16 첫 출력, 후속 로짓, KV 및 출력 보초값이 원본과 일치했다. 전체 아홉 프로세스에서 1,080회 재생이 일치했다. [실행별 원본과 종료 상태](status.csv)

| 모델과 구간 | 매번 전체 검색 | 노드 캐시로 정책 전환 | 노드 캐시에서 같은 정책 유지 | 캐시 준비 | 복제 준비 |
|---|---:|---:|---:|---:|---:|
| OLMoE ToolAgent · 디코드 32 SM | 2,527.13 µs | 45.44 µs | 36.67 µs | 2.61 ms | 47.69 ms |
| OLMoE Conversation · 전체 SM | 3,145.30 µs | 23.48 µs | 15.19 µs | 3.38 ms | 61.94 ms |
| Granite 3.1 ToolAgent · 전체 SM | 6,918.70 µs | 289.97 µs | 15.17 µs | 5.93 ms | 120.77 ms |

검색 경로는 매 작업 묶음에서 네이티브 노드와 인자를 다시 찾는다. 캐시 경로는 캡처 직후 한 번 찾고, 정책이 달라질 때 저장한 노드 인자, 커널 함수와 그리드를 적용한다. 같은 정책에서는 직전 실행 상태를 재사용한다. 전환과 유지 중앙값은 각각 57회와 63회다. OLMoE 전환에는 두 어휘 투영 노드, Granite에는 세 단계에 걸친 256개 Q/K/V/O 노드가 포함된다. 복제 경로는 수정본과 동일 정책 A/A용 복제본을 단계별로 준비하고 재생 시 드라이버 실행 객체를 선택한다. [호스트 시간과 갱신 단계 수](edit-costs.csv)

| 모델과 구간 | 네이티브 예약 피크 · 전체 검색 / 캐시 / 복제 | NVML 재생 피크 · 전체 검색 / 캐시 / 복제 | NVML 프로세스 피크 · 전체 검색 / 캐시 / 복제 |
|---|---:|---:|---:|
| OLMoE ToolAgent | 15,186 / 15,186 / 15,186 MiB | 15,778 / 15,778 / 15,936 MiB | 16,276 / 16,276 / 16,276 MiB |
| OLMoE Conversation | 15,336 / 15,336 / 15,336 MiB | 15,956 / 15,956 / 16,172 MiB | 16,400 / 16,420 / 16,400 MiB |
| Granite 3.1 ToolAgent | 7,574 / 7,574 / 7,574 MiB | 8,260 / 8,260 / 8,632 MiB | 8,568 / 8,568 / 8,632 MiB |

복제 경로는 변경된 각 단계에 드라이버 실행 객체 두 개를 추가한다. 검색 및 캐시 대비 재생 구간의 NVML 피크가 각각 158, 216, 372 MiB 올랐다. NVML은 외부에서 약 15 ms 간격으로 관측한 프로세스 트리의 합이며 재생 구간은 작업 사이 준비를 포함한다. 첫 두 구간에서 같은 수준이었던 프로세스 전체 피크에는 복제 전 검증이 포함된다. Conversation 캐시의 프로세스 전체 피크는 준비 전 20 MiB 높았다. Granite 3.1의 설정 상한은 7,706 MiB였다. [메모리 원본](memory.csv) · [샘플과 재생 경계](nvml-samples.csv.gz) · [단계 시각](phases.csv)

[수정본 하나씩 추가하는 별도 측정](clone-residency/README.ko.md)에서 수정본의 NVML 증가분은 세 조건에서 각각 78, 108, 186 MiB였다.

캐시 경로에서 갱신 CPU 시간을 차감한 두 번째 동시 요청의 지연 개선 중앙값은 OLMoE ToolAgent 4.841 ms(28/40), Conversation 1.805 ms(27/40), Granite 3.1 2.376 ms(23/40)였다. 같은 정책 A/A 차감 후 중앙값은 각각 −2.095, +0.396, −2.501 ms다. 복제 경로의 해당 개선 중앙값은 +0.939, +0.809, +0.737 ms였고, A/A는 +0.074, −0.392, +0.292 ms였다. 전략마다 별도 프로세스에서 실행했으므로 수치에는 프로세스 간 변동이 포함된다. 같은 전략의 요청별 대조와 같은 구간의 장치 피크를 함께 기록했다. [대응 지연과 A/A](paired-summary.csv)

`e14bbce`에서 `git apply --unidiff-zero experiment.patch`를 적용한다. [빌드와 입력](../../README.ko.md)을 사용하고 `bench_private_tail_wave`에 `--retarget-gemv head` 또는 `--retarget-gemv attention`과 `--phase-log PHASES.csv --graph-edit-strategy scan|cached|clone`을 전달한다. 매 실행은 `--blocks 1 --offsets 122880 192512`로 시작하고, 원본은 시나리오·디코드 SM·전략·투영·메모리 상한을 파일명에 기록한다. CUDA 실행 객체 원본의 플래그는 복제본에 동일하게 적용했다. [실험 패치](experiment.patch) · [CUDA Driver API](https://docs.nvidia.com/cuda/archive/12.6.2/cuda-driver-api/group__CUDA__GRAPH.html)
