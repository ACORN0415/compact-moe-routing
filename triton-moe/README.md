# triton-moe

MoE 전문가 층(전문가별 게이트/업 투영, SwiGLU, 다운 투영, 라우팅 확률로 가중합)의 순전파와 역전파를 Triton 커널로 구현한 패키지입니다. 의존성은 PyTorch와 Triton뿐이고, transformers 모델에는 전문가 구현 하나로 등록해 씁니다.

이 저장소의 연구([최상위 README](../README.md) 3절, [연구 기록](../results/rtx3080/routing-storage/README.md) 56~63절)에서 조건 없이 쓸 수 있는 결과물로 남은 부분을, 실험용 스위치를 걷어 내고 따로 쓸 수 있게 정리한 것입니다. 아래 수치는 모두 그 기록과 이 디렉터리의 측정에서 가져왔고, 측정하지 않은 것은 측정하지 않았다고 적었습니다.

## 언제 이득인가

PyTorch 2.14의 `grouped_mm`은 SM90/SM100이 아닌 GPU에서 오프셋을 호스트로 복사한 뒤 전문가별로 `mm`을 호출하는 폴백으로 동작합니다. transformers의 융합 경로(SonicMoE, DeepGEMM)는 SM90 이상만 지원합니다. 그래서 RTX 30·40 계열 같은 SM90 미만 GPU에서 transformers의 가장 빠른 경로는 이 폴백이고, 이 패키지는 그 구간을 메웁니다.

Granite(전문가 32개, top-8, hidden 1,024) 모델 전체를 릴리스 PyTorch 2.14 + transformers 5.22에서 잰 시간이고, 모두 transformers `grouped_mm` 대비 비율입니다(1보다 작으면 빠름).

| 범위 | RTX 3080 (SM86) | RTX 4090 (SM89) | 연구 기록의 절 |
| --- | --- | --- | --- |
| 순전파, 128~8,192토큰 | 0.49~0.82 | 0.54~0.75 | 56 |
| 학습 스텝, 128~1,024토큰 | 0.49~0.62 | 0.62~0.72 | 58, 60 |
| 학습 스텝의 피크 메모리(스텝이 더하는 양), 512토큰 이상 | 0.42~0.71 (저장 모드에 따라) | 같음 | 60 |
| 미세조정 1,500스텝, 시드 2개 | 손실 곡선 일치, 시간 0.62 | 손실 곡선 일치, 시간 0.72~0.73 | 59 |
| 실제 Qwen 층(전문가 256개) 하나, 학습 스텝 | 0.27~0.54 | 0.54~0.81 | 63 |

읽을 때 알아야 할 것:

- **이득의 대부분은 GEMM 호출 하나의 차이입니다.** `grouped_mm` 폴백에는 호출당 고정 비용이 있고(3080 머신 0.75~0.82 ms, 4090 머신 0.19~0.27 ms), 작은 배치에서는 이것이 층 시간의 대부분입니다. GEMM만 Triton으로 바꾼 대조군이 3080의 학습 스텝에서 이미 0.56~0.67입니다. 융합(FC1 수집과 SwiGLU를 첫 GEMM 안에서 계산)과 정렬 비용 절감이 그 위에 더하는 몫은 학습 스텝의 10~14%, 순전파의 9~18%입니다(56, 60절).
- **4090에서는 이득이 줄어듭니다.** 폴백의 고정 비용이 작기 때문입니다. 이 비용은 호스트 쪽 비용이고 두 머신은 CPU도 달라서, 차이가 GPU에서 오는지 CPU에서 오는지는 가르지 못했습니다.
- **배치가 커지면 GEMM 교체만으로는 이득이 사라집니다.** 4090에서 GEMM만 바꾼 대조군은 학습 스텝 3×512에서 0.80, 10×512에서 0.97이고, 순전파 16×512~16×2,048에서는 0.97~1.03입니다. 같은 크기에서 융합 층은 학습 스텝 0.74~0.82, 순전파 0.73~0.80을 유지합니다(`results/rtx4090/routing-storage/triton-train-large-4090.csv`, `triton-model-large-4090.csv`). 큰 배치에서 남는 이득은 융합의 몫입니다.
- **메모리 절감은 이 층만의 것이 아닙니다.** `grouped_mm`을 `torch.utils.checkpoint`로 감싸도 같은 피크가 나옵니다. 같은 실행에서 잰 시간은 체크포인팅한 `grouped_mm`이 기본의 1.26~1.29배(3080), 1.25~1.34배(4090)이고 이 층의 `keep="none"`은 0.55~0.71배(3080), 0.67~0.71배(4090)입니다(128~1,024토큰, `triton-train-checkpointed.csv`). 그래서 메모리에 관한 주장은 "같은 메모리에서의 시간"으로 읽어야 합니다(60절).
- **SM90 이상에서는 비교하지 않았습니다.** 거기서는 `grouped_mm`에 네이티브 커널이 있고 SonicMoE·DeepGEMM이 기준선인데, 가진 GPU에서 실행할 수 없었습니다. 이 층이 그보다 빠르다고 볼 근거는 없습니다. SM90 이상에서 호출하면 이 사실을 경고로 한 번 알립니다.
- 모델 전체 수치는 Granite 하나, 층 단위는 Granite와 Qwen 한 층입니다. 디코드(토큰을 하나씩 생성)는 재지 않았습니다.

## 설치

```bash
git clone https://github.com/ACORN0415/compact-moe-routing
pip install ./compact-moe-routing/triton-moe            # torch, triton 만 의존
pip install "./compact-moe-routing/triton-moe[test]"    # pytest 포함
```

Python 3.10 이상, PyTorch 2.10 이상, Triton 3.8 이상을 요구합니다. 측정과 테스트는 Python 3.12, PyTorch 2.14.0, Triton 3.8.0, transformers 5.22.2에서 했고 다른 버전은 확인하지 않았습니다. transformers는 `triton_moe.hf`를 쓸 때만 필요합니다.

커널은 처음 호출될 때 Triton이 컴파일합니다(형태 조합마다 한 번, 디스크에 캐시됨). 첫 호출은 수 초가 걸릴 수 있으니 시간을 잴 때는 예열 뒤에 재야 합니다.

## 사용

### 함수 하나

```python
import torch
from triton_moe import experts_forward

tokens, top_k, experts, hidden, intermediate = 512, 8, 32, 1024, 512
x = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16, requires_grad=True)
gate_up = torch.randn(experts, 2 * intermediate, hidden, device="cuda", dtype=torch.bfloat16, requires_grad=True)
down = torch.randn(experts, hidden, intermediate, device="cuda", dtype=torch.bfloat16, requires_grad=True)
scores = torch.randn(tokens, experts, device="cuda", requires_grad=True)
weights, ids = torch.softmax(scores, dim=-1).topk(top_k, dim=-1)   # [tokens, top_k]

out = experts_forward(x, gate_up, down, ids, weights.to(x.dtype))   # [tokens, hidden]
out.float().square().mean().backward()    # x, gate_up, down, scores 모두 그래디언트를 받음
```

계산하는 함수는 다음과 같습니다.

```
out[t] = Σ_k weights[t, k] · down[e] @ (silu(g) * u),    e = ids[t, k],    [g; u] = gate_up[e] @ x[t]
```

- 가중치는 transformers와 같은 `(전문가, out, in)` 배치입니다. 복사하거나 전치하지 않고 그 자리에서 읽으므로 호출자의 파라미터가 그대로 학습됩니다.
- 그래디언트가 필요 없으면(`torch.no_grad()`, `inference_mode()`, 또는 그래디언트를 요구하는 입력이 없을 때) 아무것도 저장하지 않는 추론 경로로 실행됩니다. 추론용 함수가 따로 있지 않습니다.
- 한 토큰이 같은 전문가를 여러 번 가리켜도 됩니다(각각 독립된 배정). 토큰이 없는 전문가는 비용이 없고 그래디언트는 정확히 0입니다.

### transformers 모델에 끼워 넣기

```python
import torch
from transformers import AutoModelForCausalLM
import triton_moe.hf

model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda()
triton_moe.hf.register()                       # "triton" 이라는 전문가 구현을 등록 (keep="output")
model.set_experts_implementation("triton")     # 되돌리려면 "grouped_mm"

triton_moe.hf.register("triton_none", keep="none")   # 저장 모드별로 이름을 따로 등록할 수 있음
```

transformers는 `use_experts_implementation`으로 선언된 전문가 모듈을 레지스트리(`transformers.integrations.moe.ALL_EXPERTS_FUNCTIONS`)로 디스패치합니다. `register`는 거기에 항목 하나를 더할 뿐이고 모델 코드는 바꾸지 않습니다. 연구 벤치마크가 쓰던 방식 그대로입니다.

등록된 함수는 층이 지원하지 않는 경우(아래 표)를 스스로 가려내 transformers의 `grouped_mm` 경로로 넘기고, 이유를 경고로 한 번 알립니다. float32 모델이나 CPU에서 불러도 결과는 `grouped_mm`과 같습니다.

## 지원 범위

지원하지 않는 입력은 `experts_forward`가 계산 전에 `UnsupportedInputError`(`ValueError`의 하위 클래스)를 내고, `unsupported_reason(...)`은 같은 검사를 예외 없이 이유 문자열로 돌려줍니다. 검사는 형태·dtype·장치만 보므로 GPU 동기화가 없습니다.

| 항목 | 지원 | 벗어나면 |
| --- | --- | --- |
| 장치 | CUDA 한 장치에 모든 텐서 | 오류 (`hf`에서는 `grouped_mm`으로) |
| GPU 세대 | SM86, SM89에서 측정. 그 밖의 SM90 미만은 측정하지 않음 | SM90 이상은 경고 후 실행(비교·검증 안 됨) |
| 입력·가중치 dtype | bfloat16, float16 (셋이 같아야 함) | 오류 / `grouped_mm` |
| 확률 dtype | bfloat16, float16, float32 | 오류 / `grouped_mm` |
| 전문가 ID dtype | int32, int64 | 오류 / `grouped_mm` |
| 전문가 수 | 1~1,024 | 오류 / `grouped_mm` |
| top-k | 1~32 | 오류 / `grouped_mm` |
| 크기 | 배정 수(토큰 × top-k) × max(hidden, intermediate) < 2³¹ | 오류 / `grouped_mm` |
| 전문가 구조 (`hf`) | SwiGLU, `[gate; up]` 연결 가중치, `(전문가, out, in)` 배치, bias 없음, 전문가 뒤 norm 없음, 전문가 병렬 센티널 없음 | `grouped_mm` |
| 메모리 배치 | 임의의 스트라이드(비연속 뷰 포함) | — |
| 토큰 0개 | 빈 출력, 가중치 그래디언트 0 | — |

테스트가 덮는 범위는 전문가 1~1,024개, top-k 1~32, 토큰 1~70,000개(배정 210,000개)이고, 속도를 잰 범위는 그보다 좁습니다(전문가 32·256개, top-8, 32,768토큰까지).

알아 둘 함정:

- **범위를 벗어난 전문가 ID는 기본으로는 검사하지 않습니다.** 값을 읽으려면 호출마다 GPU 동기화가 필요하기 때문입니다. 그런 ID가 있으면 해당 토큰의 출력이 정의되지 않은 값이 됩니다(다른 토큰은 영향 없음, 메모리 접근 오류는 없음). `validate=True`를 주면 동기화 한 번을 들여 검사하고 오류를 냅니다.
- **2차 미분은 없습니다.** `create_graph=True`로 얻은 그래디언트를 다시 미분하면 오류가 납니다(조용히 0이 되지 않음).
- `torch.compile`, CUDA Graph, 여러 GPU에 걸친 모델에서는 확인하지 않았습니다.
- 출력은 `grouped_mm`과 비트 단위로 같지 않습니다. 둘 다 bfloat16 경로이고 서로의 거리는 각자와 FP32 기준 사이의 거리와 같은 수준입니다(아래 "정확성").

## 저장 모드: 메모리와 시간의 절충

`keep`은 순전파가 역전파를 위해 층 입력 외에 무엇을 남겨 둘지 정합니다. 계산하는 함수는 같고, 남기지 않은 것은 역전파에서 다시 계산합니다. 배정 수를 R = 토큰 × top-k라 하면:

| `keep` | 층마다 남기는 것 | 역전파에서 다시 하는 것 | 스텝 피크 (512토큰 이상) | 스텝 시간, 3080 | 스텝 시간, 4090 |
| --- | --- | --- | --- | --- | --- |
| `"projected"` | 게이트/업 사전 활성값 R×2·intermediate, 전문가 출력 R×hidden | 없음 | 0.710 | 0.486~0.573 | 0.622~0.666 |
| `"both"` | SwiGLU 출력 R×intermediate, 전문가 출력 R×hidden | 첫 GEMM | 0.637 | 0.484~0.601 | 0.644~0.700 |
| `"output"` (기본값) | 전문가 출력 R×hidden | 첫 GEMM, SwiGLU | 0.565 | 0.491~0.607 | 0.650~0.703 |
| `"none"` | 없음 | 두 GEMM, SwiGLU | 0.420 | 0.499~0.616 | 0.661~0.717 |

Granite 모델 전체의 학습 스텝(1×128~1×1,024)이고 모두 `grouped_mm` 대비 비율입니다(`triton-train-frontier.csv`, 60절). 피크는 모델과 그래디언트 위에 스텝이 더하는 양이고 두 GPU에서 바이트까지 같습니다. 128토큰에서는 0.861 / 0.804 / 0.746 / 0.690입니다.

층 하나만 따로 잰 시간(RTX 4090, 실제 가중치와 라우팅, 2,048토큰, 순전파+역전파, 이 디렉터리의 `benchmarks/out/20261209_1616/layer.csv`):

| 층 | `projected` | `both` | `output` | `none` |
| --- | --- | --- | --- | --- |
| Granite (전문가 32개, hidden 1,024) | 1.53 ms | 1.70 ms | 1.73 ms | 1.83 ms |
| Qwen 19층 (전문가 256개, hidden 2,048) | 6.84 ms | 8.73 ms | 8.78 ms | 9.37 ms |

기본값을 `"output"`으로 둔 근거:

- `"both"`와 시간이 구분되지 않습니다. 모델 수준에서 두 GPU 모두 사분위 범위가 겹치고(예: 4090 1×512에서 0.644 대 0.650), 층 단위에서도 0.2~1.5% 차이입니다. SwiGLU 출력은 어차피 다시 계산하는 사전 활성값에서 커널 하나로 나오기 때문입니다. 그러면서 층마다 R×intermediate를 덜 붙잡습니다(피크 0.637 → 0.565). `"both"`를 고를 이유가 측정에는 없습니다.
- `"none"`은 기본값보다 스텝 시간 1~3%(층 단위 6~7%)를 더 들여 피크를 0.420까지 낮춥니다. 메모리가 모자랄 때의 선택입니다.
- `"projected"`는 기본값보다 모델 수준에서 1~6%, 층 단위에서 11~24% 빠르고 피크는 0.710입니다. 첫 GEMM이 비싼 형태(Qwen처럼 전문가가 많고 입력이 넓은 층)에서 차이가 큽니다(63절). 메모리가 남을 때의 선택입니다.
- 어느 쪽이 맞는지는 형태와 메모리 예산에 달려 있어 자동으로 고르지 않습니다. 기본값은 "추가 GEMM 없이 줄일 수 있는 만큼 줄인" 지점입니다.

네 모드의 결과는 같아야 하고, 테스트한 형태에서는 출력과 네 그래디언트가 모두 비트 단위로 같았습니다. 구조상 보장되는 것은 `"output"`과 `"none"`의 일치이고(같은 커널을 같은 입력에 다시 돌림), `"projected"`의 순전파와 `"both"`의 역전파는 SwiGLU를 다른 커널(같은 식을 `gate·(1/(1+e⁻ᵍ))`로 씀)에서 얻으므로 반올림이 한 자리 다를 여지가 있습니다. 59절의 미세조정 검증은 `"both"`로 한 것입니다.

## 정확성

- **참조 구현 대비.** 느린 순수 PyTorch 참조 두 개와 비교합니다. (1) FP64로 계산하고 autograd로 미분한 것: 출력과 네 그래디언트(입력, 두 가중치, 확률)의 상대 L2 오차가 bfloat16에서 0.3~0.5%, float16에서 0.04~0.06%로, 저장 dtype의 정밀도 수준입니다. (2) 커널이 텐서를 저장하는 지점마다 같은 dtype으로 반올림하며 역전파를 손으로 풀어 쓴 것: 상대 L2 0.02% 이하. 두 번째 비교는 FP32 누적 순서만 다르므로 행 하나, 원소 하나가 틀려도 걸립니다(커널을 일부러 망가뜨린 네 가지 변이가 모두 실패하는 것을 확인했습니다).
- **결정성.** 원자적 덧셈을 쓰지 않고, 한 실행 안에서 다른 프로그램이 쓰는 위치를 읽는 커널이 없습니다. 같은 입력을 300번 반복해 출력과 그래디언트가 비트 단위로 같은지 5개 형태 × 4개 모드에서 확인합니다. 연구 기록 41절의 버그(프로그램 순서로는 맞지만 한 프로그램의 워프 사이에서 경쟁이 나 수백 번에 몇 번만 틀리던 커널)가 이 검사의 동기이고, 그 커널은 이 패키지에 들어 있지 않습니다.
- **모델 수준.** Granite에서 마지막 위치의 다음 토큰이 `eager`와 같고, 로짓은 `grouped_mm`과 0.22~1.12 차이입니다(같은 입력에서 `grouped_mm`과 `eager`의 차이는 0.36~1.50). 모든 위치의 로짓을 `eager`와 비교한 상대 L2는 이 층 3.1~4.1%, `grouped_mm` 3.1~4.1%로 같습니다. 학습 스텝의 손실은 2.0669 대 2.0668이고, 전문가 가중치 그래디언트는 `grouped_mm`의 것과 상대 L2 4~13%입니다. 이는 bfloat16 경로 둘 사이에서 늘 나오는 거리입니다(57절, `grouped_mm` 자신도 실행마다 비트가 달라집니다).

## 테스트

```bash
pytest triton-moe/tests                 # 전부 (RTX 4090에서 약 30초, 커널 컴파일은 처음 한 번 더)
pytest triton-moe/tests -m "not slow"   # 반복 검사와 큰 입력 제외

# 실제 모델과의 비교 (선택)
TRITON_MOE_GRANITE_MODEL=/path/to/granite/model \
TRITON_MOE_TOKENS=/path/to/token_ids.pt \
pytest triton-moe/tests -k granite -s
```

GPU가 없으면 전부 건너뜁니다. Granite 체크포인트는 저장소 루트의 `granite_prepare.py`로 받을 수 있고, `TRITON_MOE_TOKENS`를 주지 않으면 내장된 짧은 글을 토크나이즈해 씁니다.

| 파일 | 내용 |
| --- | --- |
| `test_reference.py` | 6개 형태 × 2개 dtype × 4개 모드의 출력과 네 그래디언트를 두 참조와 비교, 확률·ID dtype |
| `test_edges.py` | 한 전문가에 전부 쏠린 1~1,025행(타일 경계), 빈 전문가, 토큰 1개, top-k 1~32, 전문가 1~1,024개, 열 타일 경계, 인덱스 폭 경계(256, 512, 65,536), 토큰 0개, 큰 값 |
| `test_modes.py` | 모드 간 일치, 그래디언트 없는 경로, 일부 입력만 그래디언트를 요구할 때, 2차 미분 거부, 모드별로 붙잡는 메모리 |
| `test_determinism.py` | 300회 반복의 비트 단위 동일성, 매번 다른 입력 100개 |
| `test_inputs.py` | 지원하지 않는 입력의 오류, 2³¹ 한계, `validate`, 비연속 뷰, SM90 경고 |
| `test_transformers.py` | 레지스트리 등록, 모듈에서 `grouped_mm`과의 일치, 구조·dtype·장치 폴백, Granite 순전파와 학습 스텝(선택) |
| `test_legacy_equivalence.py` | 연구 구현과 비트 단위 동일성(저장소 안에서만 실행) |
| `test_tuning.py` | 장치별 커널 설정 선택, 설정을 바꿔도 출력·그래디언트·라우트의 비트가 같은지 |

RTX 4090, PyTorch 2.14.0+cu126, Triton 3.8.0에서 313개가 모두 통과합니다(Granite 7개 포함).

## 연구 코드와의 관계

출처는 `experiments/compact_moe_route/triton_train_layer.py`와 그것이 쓰는 `experiments/claude_grouped_gemm/grouped_gemm.py`, `moe_forward.py`입니다. 그 파일들은 기록된 CSV를 만든 코드라서 그대로 두었고, 이 패키지는 사본입니다. 연구용 벤치마크(`bench_triton_*.py`)도 계속 연구 코드를 import합니다. 그렇게 둔 이유:

- 벤치마크가 재는 구성 일부(체크포인트 라우트, 미리 전치해 둔 가중치, GEMM만 바꾼 대조군, 패딩 `bmm`)는 이 패키지에 없습니다.
- 기록된 재현 명령은 설치 없이 저장소 루트에서 `python -m experiments...`로 실행됩니다. import를 바꾸면 모든 명령에 설치 단계가 생기고, 기록된 숫자를 만든 코드와 지금 실행되는 코드가 달라집니다.

중복이 어긋나지 않도록 `tests/test_legacy_equivalence.py`가 두 구현의 출력과 그래디언트, 라우트가 비트 단위로 같은지 확인합니다(7개 형태 × 4개 모드, Granite·Qwen 층 크기 포함).

옮긴 것: 라우트 준비(512행까지는 커널 하나로 정렬, 그 위는 `torch.sort` + 커널 하나; RTX 4090에서는 4,096행까지), 슬롯 탐색 방식의 그룹 GEMM(토큰 수집과 SwiGLU 융합 포함), 토큰별 FP32 병합, 가중치 그래디언트 커널, 병합의 역전파, SwiGLU의 역전파, 네 저장 모드.

버린 것: INT8·INT4 양자화 가중치와 W8A8, 비트맵·페이로드·체크포인트 라우트, GEMM 안에서 원자적 덧셈으로 병합하는 경로, 타일 맵 스케줄러, 인덱스 폭 선택 옵션(혼합 폭으로 고정), 열 단위로 나눈 병합, 토큰 1개용 GEMV, 대조군(`TritonGroupedLinear`, 패딩 `bmm`).

더한 것:

- 입력 검사. 연구 코드의 `FusedExperts`는 비연속 `hidden`이나 확률을 받으면 오류 없이 틀린 값을 냅니다(가중치 그래디언트 커널과 병합 커널이 안쪽 스트라이드를 1로 가정). transformers가 넘기는 텐서는 연속이라 기록된 측정에는 영향이 없지만, 따로 쓰면 걸리는 함정입니다. 패키지는 연속 사본을 만들어 넘깁니다.
- 2차 미분 거부(`once_differentiable`), 병합 커널의 장치 컨텍스트, SM90 경고, transformers 구조 검사와 폴백.

같은 프로세스에서 번갈아 잰 시간(RTX 4090, 패키지 / 연구 코드, 괄호는 사분위, `benchmarks/out/20261209_1616/`). 패키지가 모든 장치에서 3080용 커널 설정을 쓰던 때의 측정이고, 그 뒤 4090에서 달라진 것은 아래 "RTX 4090용 커널 설정"에 있습니다:

| 형태 | 패키지 / 연구 코드 | 비트 |
| --- | --- | --- |
| Granite 학습 스텝 1×512, 네 모드 | 0.993~0.998 (0.988~1.005) | 손실과 마지막 층 그래디언트 동일 |
| Granite 순전파 1×128, 1×512 | 1.003, 0.997 (0.990~1.029) | 로짓 동일 |
| Granite 순전파 1×2,048, 8×512 | 0.908, 0.893 (0.889~0.911) | 로짓 동일 |
| Granite 층 하나 512, 2,048토큰, 네 모드 | 0.994~1.001 (0.987~1.004) | 출력과 그래디언트 동일 |
| Qwen 층 하나 512, 2,048토큰, 네 모드 | 0.998~1.001 (0.990~1.011) | 출력과 그래디언트 동일 |

- 학습 경로는 같은 커널이므로 시간이 같습니다(입력 검사의 비용은 잡히지 않음).
- 순전파가 2,048토큰 이상에서 9~11% 빠른 것은 가중치 배치 때문입니다. 연구용 순전파 벤치마크는 층마다 가중치를 `(전문가, in, out)`으로 한 번 복사해 두고 쟀는데, GEMM 커널은 transformers의 `(전문가, out, in)`을 전치 뷰로 읽을 때 21~28% 빠릅니다(`benchmarks/weight_layout.py`, 1,024~32,768행, 결과 비트는 같음). 512토큰 이하에서 모델 시간이 같은 것은 그 크기에서 커널 시간보다 호출 쪽 시간이 지배적이기 때문으로 보입니다(따로 확인하지는 않았습니다). 따라서 56절의 순전파 수치는 이 패키지 기준으로 약간 보수적입니다. 이 실행에서 `grouped_mm` 대비 순전파는 1×2,048이 0.636(연구 코드 0.700), 8×512가 0.631(0.706)이었습니다.
- 모델 수준에서 중간 층의 그래디언트는 비트 단위로 비교할 수 없습니다. 그 위 층들의 역전파가 전문가 구현과 무관하게(`grouped_mm`으로도) 실행마다 비트가 달라지기 때문입니다. 손실과 마지막 층의 그래디언트는 같습니다.

비교를 다시 돌리려면(저장소 안에서, 패키지를 설치한 환경으로):

```bash
python triton-moe/benchmarks/compare_research.py OUT --part model-train   --model MODEL --tokens TOKENS --shapes 1x512
python triton-moe/benchmarks/compare_research.py OUT --part model-forward --model MODEL --tokens TOKENS --shapes 1x128 1x512 1x2048 8x512
python triton-moe/benchmarks/compare_research.py OUT --part layer --real-granite GRANITE_REAL --real-qwen QWEN_REAL --models granite qwen36 --samples 1 --repeats 10
python triton-moe/benchmarks/weight_layout.py OUT
```

## RTX 4090용 커널 설정

타일 크기와 실행 옵션은 `_kernels.py`의 `BASE_TUNING`(RTX 3080에서 고른 값)에 호출 자리별로 있고, `DEVICE_TUNING`이 compute capability별로 일부 자리를 바꿉니다. 지금은 SM89(RTX 4090) 항목 하나뿐이고 다른 장치는 모두 3080 값을 그대로 씁니다. 3080에서는 다시 재지 못했으므로 3080 값은 건드리지 않았습니다.

4090에서 실제 Granite·Qwen 층으로 자리마다 스윕해(`benchmarks/tune.py`, `benchmarks/out/20261209_1655/`) 바꾼 것은 네 가지이고, 모두 3080 설정과 비트 단위로 같은 결과를 냅니다(`test_tuning.py`, `test_legacy_equivalence.py`).

| 자리 | 3080 값 | 4090 값 | 그 커널의 시간 (4090 값 / 3080 값) |
| --- | --- | --- | --- |
| 융합 GEMM (순전파 첫 GEMM) | N 128, K 32 | N 64, K 64 | Granite 0.58~0.97, Qwen 0.54~0.61 |
| 라우트 정렬을 커널 하나로 하는 한계 | 512행 | 4,096행 | 1,024~2,048행 0.43, 4,096행 0.72 |
| 역전파 dY @ down | N 128, K 32, 3단 | N 64, K 64, 2단 | 0.82~1.01 |
| down 가중치 그래디언트 | M 32, N 128, K 128 | M 16, N 64, K 256 | 0.85~1.00 |

- 큰 것은 융합 GEMM 하나입니다. K 32에서 융합 커널은 SwiGLU가 없는 같은 GEMM보다 가중치를 1.7배 느리게 읽고 있었습니다(Qwen 128토큰 839 µs 대 493 µs). K 64에서는 둘이 같아집니다. 행이 적어 가중치 읽기가 시간을 정하는 크기(Granite 512토큰 이하, Qwen 전부)에서 이득이 크고, 연산이 시간을 정하는 Granite 2,048토큰 이상에서는 3~5%입니다.
- 층 하나의 시간(3080 값 대비): 순전파 Granite 0.68 / 0.76 / 0.97 / 0.98 (128 / 512 / 2,048 / 4,096토큰), Qwen 0.64 / 0.65 / 0.68 / 0.73. 순전파+역전파(`keep="output"`) Granite 0.91 / 0.92 / 0.99 / 0.98, Qwen 0.89 / 0.88 / 0.89 / 0.91. 역전파 쪽 두 자리가 보태는 몫은 그 가운데 0~2%입니다.
- Granite 모델 전체(3080 값 대비, 괄호는 사분위; `grouped_mm` 대비는 앞이 3080 값, 뒤가 4090 값):

| 형태 | 순전파 | `grouped_mm` 대비 | 학습 스텝 (`keep="output"`) | `grouped_mm` 대비 |
| --- | --- | --- | --- | --- |
| 1×128 | 0.930 (0.921~0.940) | 0.528 → 0.491 | 0.974 (0.968~0.980) | 0.653 → 0.636 |
| 1×512 | 0.881 (0.878~0.883) | 0.553 → 0.489 | 0.988 (0.981~0.991) | 0.645 → 0.636 |
| 1×2,048 | 0.989 (0.987~0.991) | 0.636 → 0.629 | 0.997 (0.989~1.002) | 0.766 → 0.761 |
| 8×512 | 0.995 (0.993~1.004) | 0.633 → 0.630 | 0.996 (0.991~0.999) | 0.799 → 0.796 |

  모델에서 이득이 작은 형태에 몰리는 이유는 두 가지입니다. 512토큰 이하에서는 모델이 호스트에 묶여 있어(순전파 시간의 96~99%가 호출이 돌아올 때까지의 시간) 호스트 시간을 줄이는 라우트 정렬 변경이 그대로 보이고, 2,048토큰 이상에서는 융합 GEMM이 연산에 묶여 타일을 바꿔도 3~5%만 빨라지는데 전문가 층은 모델 시간의 절반입니다. 학습 스텝은 모든 형태에서 호스트에 묶여 있습니다(스텝 시간의 87~92%). 1×2,048과 8×512에서는 순전파와 학습 스텝 모두 차이가 실행 간 변동(약 1%) 안팎이라, 모델 수준에서 확인된 이득은 512토큰 이하의 것입니다.
- 바꾸지 않은 자리: SwiGLU 없는 첫 GEMM, 둘째 순전파 GEMM, dY @ gate_up, gate_up 가중치 그래디언트, 병합, SwiGLU. 스윕에서 3080 값보다 일관되게 나은 설정이 없었습니다. 병합 역전파는 블록 1,024가 Qwen 크기에서 3~25% 빨랐지만 확률 그래디언트의 누적 순서가 바뀌어 비트가 달라지고 층 시간으로는 0.5% 미만이라 채택하지 않았습니다.

측정할 때 이 머신에서 걸린 것 두 가지(`tune.py`가 둘 다 처리합니다):

- RTX 4090의 L2 캐시는 72 MB이고 Granite 층의 gate/up 가중치는 64 MB입니다. 같은 가중치로 호출 하나를 반복하면 가중치가 캐시에서 읽혀, 128토큰에서 융합 GEMM이 모델 안에서보다 2.1배 빠르게 재집니다(61 µs 대 128 µs). 층마다 가중치가 다른 모델에서는 일어나지 않는 일이라, `tune.py`는 가중치 사본 여러 벌을 돌아가며 씁니다. `weight_layout.py`는 가중치 한 벌로 재므로 Granite 크기의 작은 토큰 수에서는 같은 영향을 받습니다.
- CPU(i9-13900K, `intel_pstate` powersave)는 프로세스가 GPU를 기다리는 동안 800 MHz까지 내려가고, 그러면 호스트 쪽 시간이 7배 늘어납니다. `grouped_mm`은 거의 전부 호스트 시간이라 `grouped_mm` 대비 비율이 클럭 상태에 따라 크게 달라집니다(층 하나, Granite 4,096토큰 순전파: 클럭이 높을 때 0.49, 낮을 때 0.34; 원인을 찾던 실행에서 본 값이고 CSV로 남기지는 않았습니다). 효율 코어에 올라가도 호스트 시간이 2~3배가 됩니다. `tune.py`와 `model_tuning.py`는 성능 코어에 고정해(`taskset -c 0-15`) 돌렸고, 표본마다 짧은 파이썬 루프로 호스트 속도를 확인합니다. 위 모델 표는 그 상태의 값이고, 확인 루프 없이 잰 순전파도 0.931 / 0.877 / 0.993 / 0.998로 같았습니다.

다시 돌리려면:

```bash
taskset -c 0-15 python triton-moe/benchmarks/tune.py OUT profile --real-granite GRANITE_REAL --real-qwen QWEN_REAL
taskset -c 0-15 python triton-moe/benchmarks/tune.py OUT sweep --site gemm_fused --real-granite GRANITE_REAL --real-qwen QWEN_REAL \
    --grid BLOCK_M=32,64 BLOCK_N=64,128 BLOCK_K=32,64
taskset -c 0-15 python triton-moe/benchmarks/model_tuning.py OUT --part forward --model MODEL --tokens TOKENS --variants device
```

## 한계

- 측정은 RTX 3080과 RTX 4090 두 대, 모델 전체는 Granite 하나입니다. 다른 SM90 미만 GPU(예: SM75, SM80)에서는 실행해 보지 않았습니다.
- SM90 이상에서 SonicMoE·DeepGEMM과 비교하지 못했습니다.
- 학습 검증은 6개 층 미세조정 1,500스텝, 말뭉치 하나입니다. 긴 학습의 수렴은 확인하지 않았습니다.
- 융합 커널과 재계산으로 메모리를 줄이는 방식 모두 선행 연구가 있습니다(SonicMoE가 SM90 이상에서 비슷한 생각을 씁니다). 이 패키지가 보태는 것은 출시된 융합 경로가 없는 GPU 세대에서의 구현과 측정입니다.
- 커널 설정은 3080과 4090에서만 골랐고 장치별로 하나씩입니다. 형태(전문가당 행 수)에 따라 고르지는 않습니다. 융합 GEMM은 행이 적을 때 M 32가 Granite 128토큰에서 그 커널 기준 15% 더 빠르지만 2,048토큰 이상에서는 20% 느려, 한 값으로는 M 64를 골랐습니다.
- 저장 모드를 자동으로 고르는 규칙은 없습니다.

## 라이선스

MIT. 저장소의 [LICENSE](../LICENSE)와 같습니다.
