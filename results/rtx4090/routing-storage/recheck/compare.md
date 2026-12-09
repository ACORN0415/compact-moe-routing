# 원래 CSV 대 recheck 비교

판정: 기준선이 아닌 행에서 |재측정 비율/원래 비율 − 1| > max(3%, 사분위 범위/비율) 이면 불일치. 절대 시간은 참고(5% 초과 수만 셈).

## 벤치별 요약

| 파일 | 행(비교한 비율 수) | 비율 차이 원래↔run1 중앙값/최대 | 원래↔run2 중앙값/최대 | run1↔run2 중앙값/최대 | 절대 시간 차이 원래↔run1 중앙값/최대 | 원래↔run2 | run1↔run2 | 불일치(원래↔run1, 원래↔run2, run1↔run2) | 절대 시간 5% 초과(run1, run2) |
|---|---|---|---|---|---|---|---|---|---|
| triton-model.csv | 20 (15) | 0.4% / 1.4% | 0.4% / 2.5% | 0.5% / 1.9% | 0.4% / 1.6% | 0.3% / 4.9% | 0.4% / 3.5% | 0, 0, 0 | 0, 0 |
| triton-model-padded.csv | 25 (20) | 0.4% / 1.3% | 0.3% / 0.8% | 0.4% / 1.7% | 0.2% / 2.5% | 0.3% / 2.2% | 0.3% / 4.7% | 0, 0, 0 | 0, 0 |
| triton-train.csv | 20 (10) | 0.2% / 0.9% | 0.3% / 0.8% | 0.3% / 0.9% | 0.7% / 3.9% | 0.3% / 1.0% | 0.2% / 3.2% | 0, 0, 0 | 0, 0 |
| triton-train-frontier.csv | 24 (20) | 0.3% / 1.2% | 0.3% / 0.9% | 0.2% / 0.8% | 0.8% / 1.4% | 0.9% / 1.4% | 0.2% / 0.7% | 0, 0, 0 | 0, 0 |
| triton-train-checkpointed.csv | 9 (6) | 0.6% / 1.1% | 0.5% / 1.4% | 0.3% / 0.6% | 1.0% / 1.2% | 0.5% / 1.3% | 0.9% / 1.5% | 0, 0, 0 | 0, 0 |
| triton-train-padded.csv | 8 (6) | 0.3% / 0.7% | 0.2% / 0.8% | 0.3% / 0.6% | 0.6% / 1.0% | 0.7% / 1.3% | 0.2% / 0.6% | 0, 0, 0 | 0, 0 |
| grouped-mm-kernel.csv | 40 (30) | 0.7% / 6.6% | 1.0% / 8.8% | 0.7% / 9.6% | 0.5% / 7.1% | 0.6% / 6.1% | 0.3% / 9.6% | 1, 1, 0 | 2, 3 |
| triton-layer-train.csv | 60 (48) | 0.5% / 2.2% | 0.6% / 5.0% | 0.3% / 4.9% | 0.8% / 3.1% | 0.4% / 5.2% | 0.5% / 5.5% | 0, 0, 0 | 0, 1 |
| triton-layer-train-qwen.csv | 32 (24) | 0.1% / 1.7% | 0.2% / 1.2% | 0.2% / 1.6% | 0.1% / 1.8% | 0.1% / 2.4% | 0.1% / 2.5% | 0, 0, 0 | 0, 0 |
| triton-layer-train-projected-qwen36.csv | 32 (24) | 0.3% / 1.2% | 0.4% / 0.8% | 0.2% / 0.6% | 0.1% / 0.9% | 0.1% / 0.5% | 0.1% / 0.5% | 0, 0, 0 | 0, 0 |
| segmented-jetmoe-windows.csv | 40 (27) | 0.4% / 1.4% | 0.4% / 2.3% | 0.5% / 2.0% | 0.2% / 2.1% | 0.4% / 1.4% | 0.2% / 1.3% | 0, 0, 0 | 0, 0 |
| aten-layer-vs-transformers.csv | 50 (40) | 0.1% / 0.3% | 0.1% / 0.4% | 0.1% / 0.5% | 0.2% / 1.3% | 0.5% / 2.2% | 0.4% / 3.0% | 0, 0, 0 | 0, 0 |
| aten-model.csv | 18 (12) | 0.3% / 1.0% | 0.2% / 2.4% | 0.4% / 2.0% | 0.5% / 2.7% | 0.4% / 1.2% | 0.5% / 2.0% | 0, 0, 0 | 0, 0 |
| aten-model-train.csv | 6 (4) | 0.5% / 0.5% | 0.4% / 1.5% | 0.6% / 0.9% | 0.6% / 1.1% | 1.0% / 1.6% | 0.3% / 0.5% | 0, 0, 0 | 0, 0 |
| aten-model-generate.csv | 8 (6) | 0.6% / 1.5% | 0.2% / 0.8% | 0.6% / 1.2% | 0.5% / 2.0% | 0.2% / 1.5% | 0.4% / 2.0% | 0, 0, 0 | 0, 0 |
| aten-model-batched.csv | 22 (16) | 0.6% / 2.8% | 0.2% / 1.7% | 0.5% / 2.4% | 0.4% / 5.3% | 0.2% / 1.6% | 0.4% / 4.8% | 0, 0, 0 | 2, 0 |
| aten-layer-real-nosync.csv | 40 (30) | 0.1% / 0.7% | 0.1% / 0.3% | 0.1% / 0.6% | 0.4% / 1.8% | 0.3% / 1.7% | 0.1% / 1.4% | 0, 0, 0 | 0, 0 |
| prob-order-timing.csv | 406 (739) | 0.3% / 62.0% | 0.3% / 43.3% | 0.2% / 50.6% | 0.1% / 62.4% | 0.1% / 28.5% | 0.1% / 38.8% | 31, 34, 33 | 10, 4 |
| segmented-checkpoints.csv | 134 (117) | 0.1% / 5.0% | 0.2% / 14.1% | 0.1% / 13.9% | 0.0% / 0.7% | 0.0% / 0.5% | 0.0% / 0.2% | 1, 2, 1 | 0, 0 |

## 실행별 교란 기록 (벤치 구간)

열: 데스크톱 활동 초(VUNexHub CPU% >= 20 또는 Xorg+gnome-shell CPU% >= 10), VUNexHub GPU 메모리의 주기적 해제 횟수와 주기 밖 변화 횟수, 벤치 직전·직후 연속 프로브(64×64 mm 16번; 중앙값 ms 와 최솟값의 1.5배를 넘은 표본 비율), 컴파일 프로세스 최대 수.

| run | 벤치 | 시작 | 끝 | 초 | 데스크톱 활동 초 | VUNexHub CPU% 평균/최대 | Xorg+gnome CPU% 최대 | fb 범위 MB | 주기 해제 / 주기 밖 변화 | 프로브 전 (중앙 ms, >1.5×) | 프로브 후 | 컴파일 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| run1 | triton-model | 10:23:12 | 10:24:30 | 78 | 0 | 4.9 / 8.0 | 7.0 | 1590–2534 | 0 / 0 | 무효(휴면 프로브) | 무효(휴면 프로브) | 0 |
| run1 | triton-model-padded | 10:27:31 | 10:29:28 | 117 | 0 | 4.6 / 7.0 | 7.0 | 950–2534 | 0 / 0 | 무효(휴면 프로브) | 무효(휴면 프로브) | 0 |
| run1 | triton-train-frontier | 10:36:36 | 10:37:41 | 65 | 0 | 4.2 / 7.0 | 8.0 | 102–1126 | 0 / 0 | 0.0773, 0.00% (n=2378) | 0.0770, 0.08% (n=2463) | 0 |
| run1 | triton-train-checkpointed | 10:38:41 | 10:39:13 | 32 | 0 | 3.8 / 6.0 | 4.0 | 2022–2526 | 0 / 0 | 0.0769, 0.00% (n=2483) | 0.0762, 0.00% (n=2503) | 0 |
| run1 | triton-train | 10:39:34 | 10:40:56 | 82 | 0 | 4.2 / 7.0 | 7.0 | 2526–2534 | 0 / 0 | 0.0774, 0.00% (n=2352) | 0.0771, 0.09% (n=3230) | 0 |
| run1 | triton-train-padded | 10:41:12 | 10:41:36 | 24 | 0 | 4.8 / 8.0 | 5.0 | 98–2534 | 1 / 1 | 0.0775, 0.08% (n=3932) | 0.0778, 0.00% (n=3992) | 0 |
| run1 | grouped-mm-kernel | 10:41:50 | 10:42:27 | 37 | 0 | 5.3 / 7.0 | 8.0 | 326–914 | 0 / 0 | 0.0776, 0.00% (n=4462) | 0.0756, 0.22% (n=4112) | 0 |
| run1 | triton-layer-train | 10:42:41 | 10:42:59 | 18 | 0 | 4.7 / 6.0 | 6.0 | 1098–1410 | 0 / 0 | 0.0758, 0.27% (n=4492) | 0.0768, 0.00% (n=4125) | 0 |
| run1 | triton-layer-train-qwen | 10:43:13 | 10:43:56 | 43 | 0 | 4.2 / 6.0 | 7.0 | 1586–2274 | 0 / 0 | 0.0765, 0.02% (n=4498) | 0.0774, 0.00% (n=3789) | 0 |
| run1 | aten-layer-vs-transformers | 10:44:10 | 10:44:47 | 37 | 0 | 4.5 / 7.0 | 6.0 | 2466–2534 | 0 / 0 | 0.0774, 0.00% (n=4441) | 0.0763, 0.03% (n=3939) | 0 |
| run1 | aten-model | 10:45:01 | 10:47:01 | 120 | 0 | 4.7 / 7.0 | 5.0 | 90–2534 | 1 / 0 | 0.0771, 0.02% (n=4477) | 0.0763, 0.05% (n=4058) | 0 |
| run1 | aten-model-train | 10:47:15 | 10:49:12 | 117 | 0 | 4.9 / 7.0 | 9.0 | 706–2514 | 0 / 0 | 0.0763, 0.02% (n=4515) | 0.0786, 0.13% (n=3951) | 0 |
| run1 | aten-model-generate | 10:49:26 | 10:51:56 | 150 | 0 | 4.6 / 7.0 | 6.0 | 78–2534 | 1 / 0 | 0.0784, 0.11% (n=4413) | 0.0781, 0.04% (n=2434) | 0 |
| run1 | aten-model-batched | 10:52:21 | 10:55:49 | 208 | 0 | 4.4 / 8.0 | 9.0 | 774–2534 | 0 / 0 | 0.0765, 0.00% (n=2280) | 0.0792, 0.00% (n=2439) | 0 |
| run1 | aten-layer-real-nosync | 10:56:16 | 10:56:53 | 37 | 0 | 4.6 / 7.0 | 5.0 | 90–2534 | 1 / 0 | 0.0777, 0.00% (n=2389) | 0.0760, 0.00% (n=2514) | 0 |
| run1 | prob-order-timing | 11:00:51 | 11:01:25 | 34 | 0 | 3.9 / 6.0 | 8.0 | 2526–2534 | 0 / 0 | 0.0766, 0.00% (n=2457) | 0.0779, 0.00% (n=2444) | 0 |
| run1 | triton-layer-train-projected-qwen36 | 11:02:12 | 11:02:53 | 41 | 0 | 5.1 / 7.0 | 7.0 | 634–1290 | 0 / 0 | 0.0773, 0.00% (n=2372) | 0.0781, 0.00% (n=2709) | 0 |
| run1 | segmented-jetmoe-windows | 11:03:10 | 11:03:13 | 3 | 0 | 4.3 / 6.0 | 2.0 | 1514–1594 | 0 / 0 | 0.0776, 0.00% (n=3420) | 0.0759, 0.00% (n=2514) | 0 |
| run1 | segmented-checkpoints | 11:03:47 | 11:04:00 | 13 | 0 | 4.0 / 7.0 | 6.0 | 2082–2314 | 0 / 0 | 0.0767, 0.00% (n=2469) | 0.0752, 0.00% (n=2520) | 0 |
| run2 | triton-model | 12:00:56 | 12:02:15 | 79 | 0 | 4.3 / 6.0 | 8.0 | 86–2534 | 1 / 0 | 0.0786, 0.00% (n=2112) | 0.0766, 0.00% (n=2503) | 0 |
| run2 | triton-model-padded | 12:03:50 | 12:05:47 | 117 | 0 | 4.9 / 7.0 | 9.0 | 2078–2534 | 0 / 0 | 0.0768, 0.08% (n=2420) | 0.0760, 0.00% (n=2525) | 0 |
| run2 | triton-train-frontier | 12:06:25 | 12:07:30 | 65 | 0 | 4.1 / 7.0 | 6.0 | 82–2534 | 1 / 0 | 0.0769, 0.00% (n=2371) | 0.0778, 0.04% (n=2459) | 0 |
| run2 | triton-train-checkpointed | 12:09:21 | 12:09:54 | 33 | 0 | 4.1 / 6.0 | 6.0 | 2526–2534 | 0 / 0 | 0.0778, 0.00% (n=2383) | 0.0776, 0.00% (n=3984) | 0 |
| run2 | triton-train | 12:10:08 | 12:11:30 | 82 | 0 | 4.4 / 6.0 | 9.0 | 2526–2534 | 0 / 0 | 0.0777, 0.00% (n=4457) | 0.0761, 0.00% (n=3876) | 0 |
| run2 | triton-train-padded | 12:11:44 | 12:12:08 | 24 | 0 | 4.5 / 6.0 | 6.0 | 134–542 | 0 / 0 | 0.0763, 0.00% (n=4453) | 0.0788, 0.00% (n=3719) | 0 |
| run2 | grouped-mm-kernel | 12:12:23 | 12:12:59 | 36 | 0 | 5.1 / 7.0 | 8.0 | 734–1310 | 0 / 0 | 0.0787, 0.00% (n=4299) | 0.0760, 0.05% (n=3907) | 0 |
| run2 | triton-layer-train | 12:13:13 | 12:13:31 | 18 | 0 | 4.5 / 7.0 | 6.0 | 1502–1798 | 0 / 0 | 0.0758, 0.04% (n=4527) | 0.0772, 0.00% (n=3842) | 0 |
| run2 | triton-layer-train-qwen | 12:13:45 | 12:14:29 | 44 | 0 | 4.3 / 6.0 | 6.0 | 1982–2534 | 0 / 0 | 0.0772, 0.00% (n=4479) | 0.0770, 0.00% (n=4041) | 0 |
| run2 | aten-layer-vs-transformers | 12:14:43 | 12:15:20 | 37 | 0 | 4.8 / 8.0 | 5.0 | 2526–2534 | 0 / 0 | 0.0769, 0.00% (n=4480) | 0.0756, 0.00% (n=4077) | 0 |
| run2 | aten-model | 12:15:34 | 12:17:34 | 120 | 0 | 4.5 / 7.0 | 6.0 | 86–2534 | 1 / 0 | 0.0754, 0.00% (n=4503) | 0.0763, 0.00% (n=4160) | 0 |
| run2 | aten-model-train | 12:17:48 | 12:19:44 | 116 | 0 | 5.0 / 8.0 | 8.0 | 1118–2534 | 0 / 0 | 0.0765, 0.00% (n=4502) | 0.0778, 0.03% (n=3740) | 0 |
| run2 | aten-model-generate | 12:19:59 | 12:22:29 | 150 | 0 | 4.6 / 8.0 | 5.0 | 90–2534 | 1 / 0 | 0.0777, 0.02% (n=4350) | 0.0773, 0.00% (n=3811) | 0 |
| run2 | aten-model-batched | 15:51:02 | 15:54:30 | 208 | 0 | 4.7 / 8.0 | 8.0 | 90–2534 | 1 / 0 | 0.0760, 0.17% (n=2388) | 0.0764, 0.00% (n=3870) | 0 |
| run2 | aten-layer-real-nosync | 15:54:44 | 15:55:22 | 38 | 0 | 4.8 / 6.0 | 5.0 | 2526–2534 | 0 / 0 | 0.0773, 0.00% (n=4483) | 0.0773, 0.00% (n=3800) | 0 |
| run2 | prob-order-timing | 15:55:36 | 15:56:11 | 35 | 0 | 3.5 / 4.0 | 8.0 | 2526–2534 | 0 / 0 | 0.0773, 0.02% (n=4441) | 0.0776, 0.00% (n=3800) | 0 |
| run2 | triton-layer-train-projected-qwen36 | 15:56:25 | 15:57:07 | 42 | 0 | 4.8 / 7.0 | 6.0 | 82–2534 | 1 / 0 | 0.0776, 0.00% (n=4424) | 0.0766, 0.00% (n=3793) | 0 |
| run2 | segmented-jetmoe-windows | 15:57:22 | 15:57:24 | 2 | 0 | 4.5 / 5.0 | 0.0 | 546–618 | 0 / 0 | 0.0768, 0.00% (n=4434) | 0.0771, 0.00% (n=3838) | 0 |
| run2 | segmented-checkpoints | 15:57:38 | 15:57:52 | 14 | 0 | 3.7 / 5.0 | 6.0 | 802–1034 | 0 / 0 | 0.0772, 0.04% (n=4455) | 0.0763, 0.00% (n=2508) | 0 |

run1: 프로브 최솟값 0.0729 ms, 프로브 표본 84637개

run2: 프로브 최솟값 0.0737 ms, 프로브 표본 96794개

## 불일치 행

| 파일 | 키 | 비율 열 | 비교 | 앞 값 | 뒤 값 | 차이 | 사분위 범위 | 절대 시간 앞→뒤 | 재측정 쪽 그 행 측정 구간의 감시 기록 |
|---|---|---|---|---|---|---|---|---|---|
| grouped-mm-kernel.csv | forward 128 loop_mm | ratio_to_torch | orig→run1 | 1.088 | 1.160 | +6.6% | 6.5% | 210.7→224 | run1 행 10:42:00–10:42:07: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0 |
| grouped-mm-kernel.csv | forward 128 padded_bmm | ratio_to_torch | orig→run2 | 0.696 | 0.665 | -4.4% | 3.8% | 133.7→129.7 | run2 행 12:12:32–12:12:39: 활동 0초, CPU 최대 5%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | jetmoe offset3072_2048 real 2048 checkpoint_512 | prepare_ratio | orig→run1 | 0.104 | 0.099 | -4.9% | 2.2% | 7.652→7.68 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | jetmoe offset3072_2048 real 2048 checkpoint_512 | prepare_ratio | run1→run2 | 0.099 | 0.104 | +5.2% | 1.7% | 7.68→7.652 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0; run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer0 softmax 2048 sampled_bidir | combine_ratio | orig→run2 | 1.994 | 1.598 | -19.9% | 1.6% | 44.8→44.8 | run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer0 softmax 2048 sampled_bidir | combine_ratio | run1→run2 | 1.989 | 1.598 | -19.6% | 2.4% | 45.13→44.8 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0; run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer0 softmax 2048 cutoff_rounded | combine_ratio | orig→run2 | 1.377 | 1.101 | -20.1% | 2.5% | 30.97→31.06 | run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer0 softmax 2048 cutoff_rounded | combine_ratio | run1→run2 | 1.345 | 1.101 | -18.2% | 2.1% | 30.69→31.06 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0; run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer0 softmax 2048 cutoff_ef16 | combine_ratio | orig→run2 | 1.712 | 1.378 | -19.5% | 1.2% | 38.4→38.66 | run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer0 softmax 2048 cutoff_ef16 | combine_ratio | run1→run2 | 1.670 | 1.378 | -17.5% | 2.4% | 37.89→38.66 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0; run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer0 softmax 2048 checkpoint_512 | combine_ratio | orig→run1 | 1.067 | 1.729 | +62.0% | 3.9% | 24.19→39.3 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer0 softmax 2048 checkpoint_512 | combine_ratio | orig→run2 | 1.067 | 0.854 | -20.0% | 3.9% | 24.19→24.05 | run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer0 softmax 2048 checkpoint_512 | combine_ratio | run1→run2 | 1.729 | 0.854 | -50.6% | 3.4% | 39.3→24.05 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0; run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer0 softmax 2048 mixed_arrays#control | combine_ratio | orig→run1 | 1.411 | 0.977 | -30.7% | 3.3% | 31.49→22.14 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer0 softmax 2048 mixed_arrays#control | combine_ratio | orig→run2 | 1.411 | 0.800 | -43.3% | 2.2% | 31.49→22.5 | run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer0 softmax 2048 mixed_arrays#control | combine_ratio | run1→run2 | 0.977 | 0.800 | -18.1% | 3.3% | 22.14→22.5 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0; run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer0 softmax 2048 alphabet_order_free | combine_ratio | orig→run1 | 2.080 | 1.655 | -20.4% | 3.8% | 46.59→37.25 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer0 softmax 2048 alphabet_order_free | combine_ratio | orig→run2 | 2.080 | 1.648 | -20.8% | 2.4% | 46.59→46.21 | run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer0 softmax 2048 prob_order | combine_ratio | orig→run1 | 1.499 | 1.778 | +18.6% | 3.6% | 33.66→40.06 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer0 softmax 2048 prob_order | combine_ratio | orig→run2 | 1.499 | 1.183 | -21.1% | 3.6% | 33.66→33.15 | run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer0 softmax 2048 prob_order | combine_ratio | run1→run2 | 1.778 | 1.183 | -33.5% | 3.1% | 40.06→33.15 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0; run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer0 softmax 2048 checkpoint_packed_ids | combine_ratio | orig→run2 | 1.177 | 0.936 | -20.5% | 2.7% | 26.37→26.36 | run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer0 softmax 2048 checkpoint_packed_ids | combine_ratio | run1→run2 | 1.173 | 0.936 | -20.2% | 2.0% | 26.5→26.36 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0; run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer0 softmax 2048 checkpoint_packed_direct | combine_ratio | orig→run2 | 1.363 | 1.091 | -20.0% | 2.3% | 30.67→30.59 | run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer0 softmax 2048 checkpoint_packed_direct | combine_ratio | run1→run2 | 1.367 | 1.091 | -20.2% | 2.3% | 30.93→30.59 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0; run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer0 softmax 2048 prob_order_ties | combine_ratio | orig→run1 | 1.385 | 1.314 | -5.1% | 3.1% | 31.06→29.82 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer0 softmax 2048 prob_order_ties | combine_ratio | orig→run2 | 1.385 | 1.106 | -20.2% | 3.1% | 31.06→30.98 | run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer0 softmax 2048 prob_order_ties | combine_ratio | run1→run2 | 1.314 | 1.106 | -15.9% | 2.6% | 29.82→30.98 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0; run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer0 softmax 12288 checkpoint_packed_ids | prepare_ratio | orig→run1 | 0.135 | 0.140 | +3.5% | 1.9% | 481.3→481.3 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer0 softmax 12288 checkpoint_packed_ids | prepare_ratio | run1→run2 | 0.140 | 0.135 | -3.3% | 1.9% | 481.3→481.3 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0; run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer19 softmax 2048 sampled_bidir | combine_ratio | orig→run1 | 2.332 | 2.126 | -8.8% | 2.3% | 44.54→44.53 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer19 softmax 2048 sampled_bidir | combine_ratio | orig→run2 | 2.332 | 2.434 | +4.4% | 2.3% | 44.54→44.75 | run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer19 softmax 2048 sampled_bidir | combine_ratio | run1→run2 | 2.126 | 2.434 | +14.5% | 1.3% | 44.53→44.75 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0; run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer19 softmax 2048 cutoff_rounded | combine_ratio | orig→run1 | 1.843 | 1.666 | -9.6% | 2.2% | 35.19→34.82 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer19 softmax 2048 cutoff_rounded | combine_ratio | orig→run2 | 1.843 | 1.926 | +4.5% | 2.2% | 35.19→35.29 | run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer19 softmax 2048 cutoff_rounded | combine_ratio | run1→run2 | 1.666 | 1.926 | +15.6% | 2.2% | 34.82→35.29 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0; run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer19 softmax 2048 cutoff_ef16 | combine_ratio | orig→run1 | 2.112 | 1.927 | -8.8% | 2.0% | 40.32→40.28 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer19 softmax 2048 cutoff_ef16 | combine_ratio | orig→run2 | 2.112 | 2.199 | +4.1% | 2.0% | 40.32→40.45 | run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer19 softmax 2048 cutoff_ef16 | combine_ratio | run1→run2 | 1.927 | 2.199 | +14.1% | 1.9% | 40.28→40.45 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0; run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer19 softmax 2048 checkpoint_512 | combine_ratio | orig→run2 | 1.113 | 1.212 | +8.8% | 2.9% | 21.38→22.36 | run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer19 softmax 2048 checkpoint_512 | combine_ratio | run1→run2 | 1.101 | 1.212 | +10.0% | 2.9% | 23.04→22.36 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0; run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer19 softmax 2048 mixed_arrays#control | combine_ratio | orig→run1 | 0.957 | 1.079 | +12.7% | 2.5% | 18.3→22.53 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer19 softmax 2048 mixed_arrays#control | combine_ratio | orig→run2 | 0.957 | 1.000 | +4.4% | 2.5% | 18.3→18.43 | run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer19 softmax 2048 mixed_arrays#control | combine_ratio | run1→run2 | 1.079 | 1.000 | -7.3% | 1.9% | 22.53→18.43 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0; run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer19 softmax 2048 alphabet_order_free | combine_ratio | orig→run1 | 1.788 | 1.667 | -6.8% | 2.3% | 34.18→34.94 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer19 softmax 2048 alphabet_order_free | combine_ratio | orig→run2 | 1.788 | 1.861 | +4.1% | 2.2% | 34.18→34.14 | run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer19 softmax 2048 alphabet_order_free | combine_ratio | run1→run2 | 1.667 | 1.861 | +11.7% | 2.3% | 34.94→34.14 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0; run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer19 softmax 2048 prob_order | combine_ratio | orig→run1 | 1.517 | 1.431 | -5.6% | 1.8% | 28.9→29.95 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer19 softmax 2048 prob_order | combine_ratio | orig→run2 | 1.517 | 1.748 | +15.3% | 2.4% | 28.9→32 | run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer19 softmax 2048 prob_order | combine_ratio | run1→run2 | 1.431 | 1.748 | +22.2% | 2.4% | 29.95→32 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0; run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer19 softmax 2048 checkpoint_packed_ids | combine_ratio | orig→run1 | 1.345 | 1.203 | -10.6% | 2.1% | 25.72→25.22 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer19 softmax 2048 checkpoint_packed_ids | combine_ratio | orig→run2 | 1.345 | 1.417 | +5.3% | 2.1% | 25.72→26.11 | run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer19 softmax 2048 checkpoint_packed_ids | combine_ratio | run1→run2 | 1.203 | 1.417 | +17.8% | 1.8% | 25.22→26.11 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0; run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer19 softmax 2048 checkpoint_packed_direct | combine_ratio | orig→run1 | 1.109 | 1.068 | -3.7% | 2.1% | 21.25→22.27 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer19 softmax 2048 checkpoint_packed_direct | combine_ratio | orig→run2 | 1.109 | 1.162 | +4.8% | 2.1% | 21.25→21.36 | run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer19 softmax 2048 checkpoint_packed_direct | combine_ratio | run1→run2 | 1.068 | 1.162 | +8.8% | 2.0% | 22.27→21.36 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0; run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer19 softmax 2048 prob_order_ties | combine_ratio | orig→run1 | 1.513 | 1.409 | -6.9% | 2.6% | 28.8→29.44 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer19 softmax 2048 prob_order_ties | combine_ratio | orig→run2 | 1.513 | 1.617 | +6.8% | 2.8% | 28.8→29.57 | run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer19 softmax 2048 prob_order_ties | combine_ratio | run1→run2 | 1.409 | 1.617 | +14.8% | 2.8% | 29.44→29.57 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0; run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer19 softmax 12288 prob_order_ties | prepare_ratio | orig→run1 | 0.225 | 0.236 | +4.8% | 1.5% | 489.9→490 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer19 softmax 12288 prob_order_ties | prepare_ratio | run1→run2 | 0.236 | 0.228 | -3.2% | 1.5% | 490→489.7 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0; run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer39 softmax 2048 sampled_bidir | combine_ratio | orig→run1 | 2.351 | 2.154 | -8.4% | 2.3% | 44.54→44.8 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer39 softmax 2048 sampled_bidir | combine_ratio | orig→run2 | 2.351 | 2.424 | +3.1% | 2.3% | 44.54→44.67 | run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer39 softmax 2048 sampled_bidir | combine_ratio | run1→run2 | 2.154 | 2.424 | +12.5% | 1.9% | 44.8→44.67 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0; run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer39 softmax 2048 cutoff_rounded | combine_ratio | orig→run1 | 1.741 | 1.590 | -8.7% | 2.6% | 32.9→33.13 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer39 softmax 2048 cutoff_rounded | combine_ratio | run1→run2 | 1.590 | 1.786 | +12.3% | 3.0% | 33.13→33.01 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0; run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer39 softmax 2048 cutoff_ef16 | combine_ratio | orig→run1 | 1.793 | 1.644 | -8.3% | 2.9% | 33.92→34.18 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer39 softmax 2048 cutoff_ef16 | combine_ratio | orig→run2 | 1.793 | 1.850 | +3.2% | 2.8% | 33.92→34.05 | run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer39 softmax 2048 cutoff_ef16 | combine_ratio | run1→run2 | 1.644 | 1.850 | +12.6% | 2.9% | 34.18→34.05 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0; run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer39 softmax 2048 checkpoint_512 | combine_ratio | orig→run2 | 1.135 | 1.211 | +6.7% | 2.5% | 21.48→22.4 | run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer39 softmax 2048 checkpoint_512 | combine_ratio | run1→run2 | 1.147 | 1.211 | +5.6% | 2.5% | 23.94→22.4 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0; run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer39 softmax 2048 mixed_arrays#control | combine_ratio | orig→run1 | 0.966 | 1.056 | +9.2% | 2.8% | 18.3→21.89 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer39 softmax 2048 mixed_arrays#control | combine_ratio | orig→run2 | 0.966 | 0.999 | +3.4% | 2.8% | 18.3→18.4 | run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer39 softmax 2048 mixed_arrays#control | combine_ratio | run1→run2 | 1.056 | 0.999 | -5.3% | 2.8% | 21.89→18.4 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0; run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer39 softmax 2048 alphabet_order_free | combine_ratio | orig→run1 | 1.839 | 1.706 | -7.2% | 2.2% | 34.66→35.42 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer39 softmax 2048 alphabet_order_free | combine_ratio | run1→run2 | 1.706 | 1.882 | +10.4% | 1.8% | 35.42→34.69 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0; run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer39 softmax 2048 prob_order | combine_ratio | orig→run1 | 1.543 | 1.457 | -5.5% | 1.9% | 29.14→30.3 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer39 softmax 2048 prob_order | combine_ratio | orig→run2 | 1.543 | 1.792 | +16.1% | 2.3% | 29.14→33.14 | run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer39 softmax 2048 prob_order | combine_ratio | run1→run2 | 1.457 | 1.792 | +22.9% | 2.3% | 30.3→33.14 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0; run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer39 softmax 2048 checkpoint_packed_ids | combine_ratio | orig→run1 | 1.358 | 1.239 | -8.8% | 2.0% | 25.73→25.86 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer39 softmax 2048 checkpoint_packed_ids | combine_ratio | orig→run2 | 1.358 | 1.419 | +4.5% | 2.8% | 25.73→26.11 | run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer39 softmax 2048 checkpoint_packed_ids | combine_ratio | run1→run2 | 1.239 | 1.419 | +14.5% | 2.8% | 25.86→26.11 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0; run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer39 softmax 2048 checkpoint_packed_direct | combine_ratio | orig→run1 | 1.124 | 1.070 | -4.8% | 2.2% | 21.25→22.25 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer39 softmax 2048 checkpoint_packed_direct | combine_ratio | orig→run2 | 1.124 | 1.167 | +3.8% | 2.3% | 21.25→21.5 | run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer39 softmax 2048 checkpoint_packed_direct | combine_ratio | run1→run2 | 1.070 | 1.167 | +9.1% | 2.3% | 22.25→21.5 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0; run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer39 softmax 2048 prob_order_ties | combine_ratio | orig→run1 | 1.527 | 1.417 | -7.2% | 2.7% | 28.8→29.44 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer39 softmax 2048 prob_order_ties | combine_ratio | orig→run2 | 1.527 | 1.597 | +4.6% | 2.2% | 28.8→29.44 | run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | qwen36 layer39 softmax 2048 prob_order_ties | combine_ratio | run1→run2 | 1.417 | 1.597 | +12.7% | 2.7% | 29.44→29.44 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0; run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | synthetic clustered_32_experts softmax 12288 cutoff_ef16 | prepare_ratio | run1→run2 | 0.347 | 0.363 | +4.5% | 1.0% | 477.6→477.7 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0; run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | synthetic uniform_64_experts softmax 12288 cutoff_ef16 | prepare_ratio | orig→run1 | 0.343 | 0.364 | +5.9% | 0.5% | 477.6→477.6 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | synthetic uniform_64_experts softmax 12288 cutoff_ef16 | prepare_ratio | orig→run2 | 0.343 | 0.360 | +4.8% | 0.7% | 477.6→477.6 | run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | synthetic clustered_64_experts softmax 12288 cutoff_ef16 | prepare_ratio | orig→run2 | 0.356 | 0.345 | -3.1% | 0.7% | 477.7→477.6 | run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | synthetic uniform_128_experts softmax 12288 prob_order | prepare_ratio | orig→run1 | 0.215 | 0.228 | +5.8% | 1.2% | 490→490.1 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | synthetic uniform_128_experts softmax 12288 prob_order | prepare_ratio | orig→run2 | 0.215 | 0.227 | +5.5% | 1.2% | 490→490.1 | run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | synthetic uniform_128_experts softmax 12288 prob_order_ties | prepare_ratio | orig→run1 | 0.215 | 0.228 | +5.8% | 0.8% | 489.3→489.3 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | synthetic uniform_128_experts softmax 12288 prob_order_ties | prepare_ratio | orig→run2 | 0.215 | 0.227 | +5.5% | 0.8% | 489.3→489.3 | run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | synthetic clustered_128_experts softmax 12288 prob_order_ties | prepare_ratio | orig→run1 | 0.204 | 0.212 | +4.3% | 1.0% | 488.1→487.9 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | synthetic clustered_128_experts softmax 12288 prob_order_ties | prepare_ratio | orig→run2 | 0.204 | 0.210 | +3.2% | 1.7% | 488.1→488.1 | run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | synthetic clustered_256_experts softmax 12288 checkpoint_512 | prepare_ratio | orig→run1 | 0.107 | 0.104 | -3.3% | 2.9% | 481.1→481.2 | run1 벤치 전체: 활동 0초, CPU 최대 6%, 해제 0, 주기 밖 0 |
| prob-order-timing.csv | synthetic clustered_256_experts softmax 12288 checkpoint_512 | prepare_ratio | orig→run2 | 0.107 | 0.103 | -4.0% | 2.9% | 481.1→481.2 | run2 벤치 전체: 활동 0초, CPU 최대 4%, 해제 0, 주기 밖 0 |
| segmented-checkpoints.csv | qwen36 layers_concat_65536 65536 512 65536 checkpoint_plain | prepare_ratio | orig→run2 | 0.081 | 0.077 | -4.9% | 3.7% | 324.1→324.5 | run2 행 15:57:38–15:57:41: 활동 0초, CPU 최대 5%, 해제 0, 주기 밖 0 |
| segmented-checkpoints.csv | qwen36 layers_concat_65536 65536 512 65536 checkpoint_plain | prepare_ratio | run1→run2 | 0.080 | 0.077 | -4.2% | 3.7% | 324.3→324.5 | run1 행 11:03:47–11:03:49: 활동 0초, CPU 최대 5%, 해제 0, 주기 밖 0; run2 행 15:57:38–15:57:41: 활동 0초, CPU 최대 5%, 해제 0, 주기 밖 0 |
| segmented-checkpoints.csv | qwen36 layers_concat_131072 131072 512 65536 checkpoint_int32 | prepare_ratio | orig→run1 | 0.068 | 0.070 | +3.3% | 2.9% | 643.8→643.8 | run1 행 11:03:49–11:03:50: 활동 0초, CPU 최대 3%, 해제 0, 주기 밖 0 |
| segmented-checkpoints.csv | qwen36 layers_concat_65536_seg8192 65536 512 8192 checkpoint_plain | prepare_ratio | orig→run2 | 0.080 | 0.082 | +3.1% | 1.9% | 324.3→323.8 | run2 행 15:57:42–15:57:43: 활동 0초, CPU 최대 3%, 해제 0, 주기 밖 0 |
