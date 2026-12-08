# Compact MoE Routing

전문가별로 그룹화한 MoE의 라우팅 메타데이터(전문가 순서 맵과 역위치 맵)를 무손실로 더 작게 저장하는 형식을 연구하는 PyTorch/Triton 실험입니다.

현재 결과의 요지는 다음과 같습니다. 전체 기록은 [RTX 3080 라우팅 저장 형식 연구](results/rtx3080/routing-storage/README.md)에 있습니다.

- 토큰 구간 체크포인트 형식은 맵을 저장하지 않고 라우터의 전문가 ID에서 다시 셉니다. Granite 2,048토큰 층에서 보관 바이트는 320 B이고, 혼합 폭 배열은 65,664 B입니다. 정렬이 없어 준비가 41 µs에서 3.3 µs로 줄어듭니다.
- 이것은 저장량 결과이지 속도 향상이 아닙니다. 모든 형식에 튜닝한 커널을 쓰면 층 전체 시간 차이는 4% 이내입니다(GEMM이 층의 95~98%). 라우팅 정보는 층 피크의 약 0.1%입니다.
- 기본 PyTorch 연산(안정 정렬, gather, 합산)으로 짠 라우팅과 비교하면(51절, 실제 Granite·Qwen 가중치) PyTorch 포크의 네이티브 연산이 라우팅 약 4.4배, 층 전체 11~24% 빠르고 층 피크가 38~54% 낮습니다. 이 이득은 형식이 아니라 융합 커널에서 나옵니다.
- 그 이득을 나눠 재면(47~51절) 피크 감소와 비트 단위 일치는 융합 병합 커널만으로 나오고, 정렬 없는 안정 분할 커널이 Granite 2,048토큰 층에서 5~7%, Qwen 층에서 1~2%를 더합니다. 정렬 없이 만든 맵을 그대로 보관해도 체크포인트 연산과 층 시간이 같으므로(0.988~1.001배), 체크포인트 형식 자체가 더 주는 것은 보관 바이트뿐입니다. 기본 연산으로는 안정 정렬보다 빠른 분할을 만들지 못했습니다.
- 1~128토큰의 디코드 크기에서는 기본 연산 라우팅이 307~342 µs이고 네이티브 연산은 76~105 µs이며, 층 전체는 3~30% 빠릅니다.
- 층 하나의 순전파+역전파 스텝은(52절) 10~24% 빠르고 스텝 피크가 46~58% 낮습니다.
- Granite 모델 전체를 transformers 자체의 `grouped_mm` 전문가 구현과 비교하면(53절) 네이티브 연산이 순전파를 4~9% 빠르게 하고, 피크는 같습니다. 이 포크는 flash 어텐션·cuDNN 없이 빌드돼 수치가 빌드에 따라 달라질 수 있습니다.
- 54~55절 정정: 43·46~52절의 기준선은 이 연구가 만든 것이고 transformers 자체 경로보다 6~16% 느리고 메모리를 45% 더 씁니다. transformers 경로 기준으로는 층이 5~13% 빠르고 피크가 9~33% 낮습니다. 학습 스텝 피크는 모델 수준에서 차이가 없어(비율 0.999) 학습 용량 주장은 버렸고, `generate()`는 디코드에 `batched_mm`을 쓰므로 생성 속도 이득도 없습니다.
- 56절: transformers의 융합 경로(SonicMoE, DeepGEMM)는 SM90 이상만 지원합니다. 이 저장소의 Triton 융합 층을 릴리스 PyTorch 2.14의 transformers에 등록하면 RTX 3080에서 Granite 순전파가 `grouped_mm`보다 18~51% 빠릅니다. GEMM만 바꾼 대조군과 비교하면 융합과 정렬 없는 라우팅 몫은 모델 전체의 9~18%입니다. 순전파 전용이고 SonicMoE와는 비교하지 못했습니다.
- 57절: FP32 모델을 기준으로 보면 bfloat16 구현들(`eager`, `grouped_mm`, 체크포인트)은 로짓에서 약 3%, 그래디언트에서 4~20% 떨어져 있고 서로 구분되지 않습니다. FP32 누적 결합이 모델 수준 정확도 이점으로 이어지지는 않습니다.
- 정정: 43·46~50절의 기본 연산 기준선은 `torch.bincount`(호출당 약 170 µs의 호스트 동기화)를 쓰고 있어 네이티브 연산에 유리하게 나왔습니다. 51절에서 동기화 없는 기준선으로 다시 쟀고, 위 수치는 정정된 값입니다.
- 65,536토큰을 넘는 배치는 구간별로 누적 수를 다시 시작하는 방식으로 262,144토큰까지 확인했고, PyTorch 포크의 네이티브 연산에도 반영해 테스트했습니다(46절).
- 측정은 RTX 3080 한 대에서, 일부는 외부 GPU 부하가 있는 상태로 했습니다.

RTX 4090에서 이어가는 방법과 미완료 항목은 [HANDOFF-RTX4090.ko.md](HANDOFF-RTX4090.ko.md)에 있습니다.

이 저장소의 이전 main(혼합 폭 인덱스, src 구조, OLMoE·작업공간 실험)은 [main-legacy 브랜치](https://github.com/ACORN0415/compact-moe-routing/tree/main-legacy)에 그대로 있습니다. 아래는 그 출발점이 된 혼합 폭 실험의 기록입니다.

RTX 3080에서 실제 Granite 라우팅으로 비교한 결과, 혼합 폭은 32~2,048토큰에서 라우팅 배열의 논리적 크기를 약 49~59% 줄였고, 프로젝트 Int32 경로와 FP16 출력이 검증한 90개 비교에서 일치했습니다. vLLM과의 전문 연산 비교에서는 2,048토큰에서 프로젝트 경로가 빨랐고, 1~128토큰에서는 vLLM이 빨랐습니다. 모델 전체 속도는 이 실험의 측정 범위에 포함되지 않습니다.

- [선행 연구, 형식 설계, 재현 명령](experiments/compact_moe_route/README.ko.md)
- [RTX 3080 원본 기록과 환경](results/rtx3080/compact-moe-route/)
- [RTX 3080 MoE 라우팅 저장 형식 연구와 재현 명령](results/rtx3080/routing-storage/README.md)
- [vLLM 0.34.0 비교](results/rtx3080/compact-moe-route/vllm/README.ko.md)
- [RTX 4090 실제 체크포인트의 인덱스 폭·피크 할당량 비교](results/rtx4090/compact-moe-route/README.ko.md)

## 실행 환경

RTX 3080 측정에는 Python 3.12, PyTorch 2.14.0+cu132, Triton 3.8.0, Transformers 5.22.2를 사용했습니다. 라우팅 트레이스를 수집하려면 `transformers`, `pyarrow`, `huggingface_hub`가 필요합니다. vLLM 비교에는 같은 PyTorch/CUDA 환경의 `vllm==0.34.0`이 필요합니다.

저장소 루트에서 `python granite_prepare.py results/local/granite-input`으로 고정 리비전의 Granite 모델과 WikiText를 준비한 뒤 연구 문서의 명령으로 캡처와 벤치마크를 실행할 수 있습니다.

이 실험은 [torch-gpu-optimization](https://github.com/ACORN0415/torch-gpu-optimization/tree/e9d3fa898ec9f5e5f4ad57a97481bbad6bb54d27)에서 필요한 GPU 커널과 테스트를 가져왔습니다. 체크포인트와 토큰별 라우팅 트레이스는 로컬에서 생성합니다.
