# Compact MoE Routing

전문가별로 그룹화한 MoE의 라우팅 메타데이터에서 토큰 ID와 출력 역위치의 저장 폭을 독립적으로 선택하는 PyTorch/Triton 실험입니다.

RTX 3080에서 실제 Granite 라우팅으로 비교한 결과, 혼합 폭은 32~2,048토큰에서 라우팅 배열의 논리적 크기를 약 49~59% 줄였고, 프로젝트 Int32 경로와 FP16 출력이 검증한 90개 비교에서 일치했습니다. vLLM과의 전문 연산 비교에서는 2,048토큰에서 프로젝트 경로가 빨랐고, 1~128토큰에서는 vLLM이 빨랐습니다. 모델 전체 속도는 이 실험의 측정 범위에 포함되지 않습니다.

- [선행 연구, 형식 설계, 재현 명령](experiments/compact_moe_route/README.ko.md)
- [RTX 3080 원본 기록과 환경](results/rtx3080/compact-moe-route/)
- [vLLM 0.34.0 비교](results/rtx3080/compact-moe-route/vllm/README.ko.md)
- [RTX 4090 실제 체크포인트의 인덱스 폭·피크 할당량 비교](results/rtx4090/compact-moe-route/README.ko.md)

## 저장소 구조

| 경로 | 내용 |
|---|---|
| [src/](src/) | 공용 MoE 라우팅, GEMM·디코드 커널, 양자화, 체크포인트 준비 |
| [experiments/](experiments/) | 실험용 커널, 벤치마크, 분석 및 재현 스크립트 |
| [tests/](tests/) | 그룹 GEMM과 W8A8의 CUDA 정확성 검사 |
| [results/](results/) | GPU별 측정 결과, 원본 기록, 재현용 패치 |

## 실행 환경

RTX 3080 측정에는 Python 3.12, PyTorch 2.14.0+cu132, Triton 3.8.0, Transformers 5.22.2를 사용했습니다. 라우팅 트레이스를 수집하려면 `transformers`, `pyarrow`, `huggingface_hub`가 필요합니다. vLLM 비교에는 같은 PyTorch/CUDA 환경의 `vllm==0.34.0`이 필요합니다.

저장소 루트에서 `python -m src.granite_prepare results/local/granite-input`으로 고정 리비전의 Granite 모델과 WikiText를 준비한 뒤 연구 문서의 명령으로 캡처와 벤치마크를 실행할 수 있습니다. Git 패치를 사용하는 과거 실험은 각 결과 문서에 지정된 기준 커밋에서 재현합니다.

```bash
python -m tests.grouped_gemm_test
python -m tests.moe_w8a8_test
```

이 실험은 [torch-gpu-optimization](https://github.com/ACORN0415/torch-gpu-optimization/tree/e9d3fa898ec9f5e5f4ad57a97481bbad6bb54d27)에서 필요한 GPU 커널과 테스트를 가져왔습니다. 체크포인트와 토큰별 라우팅 트레이스는 로컬에서 생성합니다.
