# Azure 도착 시각을 재생한 지속 서빙

RTX 4090의 실제 FP16 Granite 3.0과 OLMoE에서 24개 요청을 처리했다. 이전 Azure Code의 도착 간격 ¼, WikiText 입력, 요청별 고정 출력 토큰 수를 유지했다. 가변 레이어 KV, 프리필 Graph 두 스트림, `direct_slots` 전문가 디스패치, GPU에서 CPU로 토큰을 보내는 방식이 같다. 두 요청 이상 디코드할 때만 Q/K/V/O를 CTA당 두 요청으로 함께 실행했고, 마지막 경로는 어휘 출력층도 CTA당 네 요청으로 함께 실행했다. [요청 길이·도착 시각·출력 쿼터](workload.csv)

| 모델·입력 오프셋 | 출력 토큰/s 기존 / QKV·O 공유 / 어휘층 추가 | CPU 첫 토큰 p95 기존→최종 | CPU 완료 p95 기존→최종 | NVML 피크 기존 / QKV·O / 최종 |
|---|---:|---:|---:|---:|
| Granite 3.0 · 114688 | 85.27 / 87.39 / 87.64 | 73.53→61.44 ms | 676.21→567.83 ms | 3,870 / 3,870 / 3,874 MiB |
| Granite 3.0 · 204800 | 142.20 / 142.98 / 143.76 | 48.80→45.25 ms | 712.14→556.37 ms | 3,798 / 3,798 / 3,800 MiB |
| OLMoE · 114688 | 75.97 / 77.31 / 77.45 | 586.01→547.17 ms | 1,316.59→1,233.12 ms | 15,600 / 15,600 / 15,600 MiB |
| OLMoE · 204800 | 115.92 / 122.26 / 122.51 | 459.20→338.98 ms | 1,794.80→1,605.82 ms | 15,536 / 15,536 / 15,536 MiB |

각 입력·경로를 독립 프로세스에서 한 번씩 시간 측정했다. 타이밍은 마지막 토큰까지 포함하며, 실제 도착 시각으로부터 CPU에서 각 토큰을 받은 시각을 기록했다. 요청 입장과 디코드 묶음 구성은 경로마다 달라질 수 있다. OLMoE 두 입력은 NVML 피크와 PyTorch native 할당·예약 피크가 세 경로에서 같았다. Granite의 최종 경로는 두 입력에서 native 예약 피크가 각각 2 MiB 늘고 native 할당 피크는 같았다. NVML은 약 10 ms 간격으로 벤치마크 프로세스 트리만 샘플링했다. 표의 피크는 타이밍 구간에서 관측한 값이며 전체 프로세스에서 관측한 피크도 같은 값이었다. [처리량·메모리·토큰 간격 집계](summary.csv) · [NVML 원본](nvml-samples.csv.gz)

세 경로가 모델·입력별로 같은 전체 CPU 토큰열을 반환했다. 각 시간 실행의 실제 입장·디코드 순서를 별도로 재생해 총 288개 요청의 첫 logits, 각 디코드 logits·토큰 및 최종 유효 KV가 기준과 비트 일치함을 확인했다. [Granite 원본 및 재생](granite.csv.gz) · [OLMoE 원본 및 재생](olmoe.csv.gz) · [실행 상태](status.csv)

[교차 순서로 두 번 더 측정한 결과](confirmation/README.ko.md)는 조건별 세 쌍의 처리량 범위, p95와 NVML 피크를 기록한다.

[배치 크기별 어휘 투영 대조](adaptive-vocabulary/README.ko.md)는 같은 도착 시각과 메모리 설정에서 4행 고정과 배치 크기별 정책을 비교했다.

[라우터 선택만 바꾼 교차 반복](router-selection/README.ko.md)은 Q/K/V/O와 어휘층을 고정해 두 모델의 처리량과 도착 지연을 대조했다.

[요청 입장 여부로 라우터 선택을 제한한 대조](router-phases/README.ko.md)는 프리필을 같이 제출하는 경우와 디코드 전용 경우를 따로 확인한다.

`09f5ae8`에서 `git apply --unidiff-zero experiment.patch`를 적용하고 [커널을 빌드한다](../../README.ko.md). 각 입력의 [Granite 114688](granite-114688-oracle.json.gz), [Granite 204800](granite-204800-oracle.json.gz), [OLMoE 114688](olmoe-114688-oracle.json.gz), [OLMoE 204800](olmoe-204800-oracle.json.gz) 기준 JSON을 풀고 `bench_kv_graph_indexed MODEL CORPUS OUTPUT ORACLE`에 다음 설정을 사용한다.

- 두 모델 모두 `--mode direct --prefill-policy arena_big_borrow --lanes 2 --survivor-decode overlap --decode-on-prefill-stream --share-shape-pools --match-static-output-copies --slots 8 --kv-overflow layer_pages --layer-page-runs 0 --short-limit 1024 --long-slot-count 2 --complete-queue --queue-decode-plan direct_slots --steps 31`을 사용한다.
- Granite는 `--cap-mib 3200 --block-m 32 --low-mib 4.5 --high-mib 9`, OLMoE는 `--cap-mib 15360 --block-m 16 --low-mib 8.5 --high-mib 18`을 사용한다. 오프셋, 프롬프트·출력 길이는 [입력 표](workload.csv)의 `--offset`, `--prompt-lengths`, `--queue-output-lengths`로 지정한다.
- 시간 측정에 `--timed-queue --cpu-delivery --queue-host-delivery pinned_stream --queue-warmup --queue-warmup-all-ready --queue-arrival-ms ... --phase-log PHASES`를 지정한다. 투영 공유에는 `--decode-gemv-library LIBRARY --decode-attention-rows 2`, 어휘층 공유에는 `--decode-vocabulary-rows 4`도 넣는다. 하위 프로세스 NVML은 `monitor_gpu_process_tree`로 기록한다.
- 정확성 재생은 시간·도착·CPU 전달 관련 인자 대신 `--queue-replay TIMED.csv`를 사용하고, 같은 투영 인자를 유지한다.

[정확한 CUDA 선택기의 Azure 대조](fused-router/README.ko.md)는 기존 PyTorch 배치 선택을 고정 기준으로 두 번 반복했다.

[정확한 잔차·RMSNorm의 Azure 대조](exact-expert-entry/README.ko.md)는 라우터와 전문가를 고정하고 여러 요청의 디코드 잔차·정규화만 바꿨다.

[단일 요청 디코드 RMSNorm의 Azure 대조](exact-singleton-norm/README.ko.md)는 다중 요청 최적화를 유지하면서 단일 요청의 세 정규화 위치를 바꿨다.

[정확한 프리필 RMSNorm의 Azure 도착 재생](exact-prefill-norm/README.ko.md)에서 디코드를 고정한 채 프리필 변화만 비교했다.
