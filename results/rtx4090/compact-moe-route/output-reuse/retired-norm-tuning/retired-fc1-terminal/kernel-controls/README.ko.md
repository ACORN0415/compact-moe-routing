# FC2 작업 CTA와 토큰별 병합 대조

마지막 FC2 행 분할의 전문가 구간을 강제해도 유효한 GEMM 타일만큼 CTA가 실행되는 것은 아니다. 기존 kernel은 각 행 구간마다 전문가 수만큼 여유 슬롯을 둔다. 이를 줄이기 위해 열 타일당 `ceil(rows/16)`개의 고정 worker를 실행했다. 각 worker는 GPU의 잘린 전문가 오프셋으로 자기 담당 유효 타일을 찾고, 남으면 다음 차례를 처리한다. 같은 커널을 기존 열 방식과 FC1 재사용 행 방식 모두에 적용했다. [대조 코드](compact-workers/experiment.patch) · [실행 상태](compact-workers/status.csv)

| 모델 | 기존 열 방식에 고정 worker 적용 | 재사용 행 방식에 고정 worker 적용 | 고정 worker에서 열 대비 행 방식 |
|---|---:|---:|---:|
| Granite 3.0 | −5.64% | −5.47% | +0.63% |
| Granite 3.1 | −4.40% | −4.34% | +0.20% |
| OLMoE | −5.85% | +1.29% | −2.16% |

별도 대조는 마지막 FP16 병합에서만 CTA가 한 토큰의 128열을 소유하도록 한다. 라우팅 역위치와 확률을 토큰당 스칼라로 읽고 열 lane에 전달한다. 같은 128열의 평탄한 인덱싱과 비교했을 때 Granite 3.0·3.1의 쌍별 지연 단축은 +0.16%와 +0.05%, OLMoE는 −0.43%였다. 동일 Graph 재캡처 변동보다 작았다. [대조 코드](token-merge/experiment.patch) · [실행 상태](token-merge/status.csv)

두 대조 모두 두 새 WikiText 입력과 체크포인트당 세 실제 레이어를 사용하고, 각 조건의 이전 방법과 같은 실측 추가 피크에서 실행했다. FP16 FC2 할당별 값, 최종 residual과 보호 영역이 기준과 일치했다. 고정 worker와 토큰별 병합은 기본 경로로 선택하지 않았다. [쌍별 원본](paired-summary.csv)

`de29da2`에서 해당 실험만 적용하고 `bench_retired_fc1_terminal`을 실행한다. 고정 worker는 `--compact-ctas --offsets 175104 260096`, 토큰별 병합은 `--token-owned-combine --offsets 194560 257024`를 사용했다.
