# CUDA 실행 Graph 하나를 추가할 때의 GPU 상주량

같은 프로세스에서 원래 CUDA 실행 Graph만 있을 때, 수정된 실행 객체 하나씩을 각 해당 단계에 추가했을 때, 변경 없는 A/A용 복제본까지 추가했을 때를 측정했다. 단계마다 전체 서빙을 한 번 재생해 새 객체를 실제로 사용하고, 유휴 PyTorch 캐시를 비운 다음 200 ms 동안 NVML을 표본 추출했다. 원본·수정본·A/A를 순서대로 누적했으며 각 구간의 13–14개 표본이 모두 일정했다. [샘플과 구간 경계](nvml-samples.csv.gz) · [단계별 할당과 예약 기록](phases.csv)

| RTX 4090 서빙 조건 | 원래 실행 객체만 | 수정본 하나씩 추가 | A/A 복제본도 추가 | 첫 번째 추가분 | 해당 구간 PyTorch 예약 |
|---|---:|---:|---:|---:|---:|
| OLMoE ToolAgent · 32 SM · 어휘 투영 | 15,762 MiB | 15,840 MiB | 15,920 MiB | +78 MiB | 15,184 MiB |
| OLMoE Conversation · 전체 SM · 어휘 투영 | 15,954 MiB | 16,062 MiB | 16,170 MiB | +108 MiB | 15,334 MiB |
| Granite 3.1 ToolAgent · 전체 SM · Q/K/V/O | 8,258 MiB | 8,444 MiB | 8,630 MiB | +186 MiB | 7,572 MiB |

측정값은 각 안정 구간의 GPU 프로세스 트리 전체 상주량이다. 순서별 PyTorch 할당과 예약량이 일정한 상태에서 별도 실행 객체를 추가할 때 증가한 GPU 상주량을 기록했다. OLMoE는 해당 두 단계, Granite 3.1은 세 단계에 각각 수정 실행 객체를 추가했다. 실제 A→B→A 검증 뒤 36회 독립 타이밍 행이 같은 토큰을 반환했다. 캡처·타이밍 구간의 native 상한은 [앞 실험](../README.ko.md)과 같은 15,186 / 15,336 / 7,706 MiB였고, 잠시 멈춰 상주량을 읽는 구간도 표의 예약량을 유지했다. [상주량 원본](residency.csv) · [전체 서빙 원본](waves.csv.gz) · [실행 상태](status.csv)

[앞 실험](../README.ko.md)의 패치와 명령에 `git apply --unidiff-zero audit.patch`를 추가한다. `--graph-edit-strategy clone --clone-staged-audit --phase-log PHASES --blocks 1`로 실행한다. 동일 CUDA 컨텍스트에서 각 실행 객체를 준비하고, 외부 `monitor_gpu_process_tree`가 NVML을 기록한다. [추가 측정 패치](audit.patch)
