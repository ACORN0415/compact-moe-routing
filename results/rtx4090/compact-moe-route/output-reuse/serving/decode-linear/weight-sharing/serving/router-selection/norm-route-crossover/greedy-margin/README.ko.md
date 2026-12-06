# Granite 3.1의 경계 토큰을 정확한 RMSNorm으로 재현

[배치 RMSNorm 교차 대조](../README.ko.md)에서 greedy 토큰이 바뀐 Granite 3.1의 WikiText 오프셋 234496을 재실행했다. 길이가 다른 요청 8개에 같은 후속 토큰을 16스텝 동안 공급했다. attention, 라우터 투영, 전문가, 병합, 어휘 투영을 같게 유지하고 전문가 앞 정규화를 요청별 PyTorch, 배치 PyTorch, [정확한 정규화](../../expert-entry-exact/README.ko.md)로 각각 계산했다. 각 실행은 독립 KV를 갱신했다.

| 정규화 | 달라진 로짓 행 / 전체 | 달라진 greedy 토큰 | 요청 인덱스 3 · 스텝 인덱스 11 상위 2개 값 | 해당 greedy 토큰 |
|---|---:|---:|---|---:|
| 요청별 PyTorch | 0/128 | 0 | 21.375 / 21.328125 | 42033 |
| 배치 PyTorch | 117/128 | 1 | 21.359375 / 21.359375 | 21981 |
| 정확한 정규화 | 0/128 | 0 | 21.375 / 21.328125 | 42033 |

요청별 기준에서 두 후보 값의 간격은 0.046875였고 배치 정규화 뒤에는 동률이었다. 이 행에서 배치 경로의 49,155개 어휘 원소 중 47,256개가 비트 단위로 달라졌다. 정확한 정규화에서는 128행 모두의 완전한 로짓을 요청별 기준과 일치시켰다. 이 결과는 선택한 입력과 teacher-forced 실행의 재현이다. [원본 384행](granite31.csv) · [실행 상태](status.csv)

`e14bbce`에 [실험 패치](experiment.patch)를 적용한다. [정확한 정규화 CUDA 라이브러리](../../expert-entry-exact/README.ko.md)를 빌드한 뒤 `bench_norm_greedy_margin --offset 234496`에 Granite 3.1 체크포인트, WikiText parquet, 라이브러리, 출력 CSV를 넘긴다.
