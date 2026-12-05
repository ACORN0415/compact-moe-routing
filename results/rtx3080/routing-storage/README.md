# MoE routing storage on RTX 3080

The router emits a contiguous top-k expert-ID matrix. The formats below map the same
assignments to expert-major row order, preserving token order within each expert and
the original top-k slot order at reduction time. Byte counts include expert offsets
and resident routing metadata. The top-k expert IDs and probabilities already
produced by the router are excluded for every format. GPU allocator peak is reported
separately.

## 1. Sampled prefixes for the bidirectional bitmap

The existing bitmap stores an absolute row prefix beside each 32-token word.
This variant keeps one prefix per 2, 4 or 8 words. Ordered combine counts earlier
words in that group before masking the target word. FC1 searches the smaller
directory, identifies the containing word within the selected group, then uses
PTX `fns` as before. All variants use the same bitmap builder and launch count.

For Granite-1B MoE with 2,048 tokens, the six cases cover two WikiText-2 windows
and three checkpoint layers. FC2 expert rows and the final ordered output matched
the mixed-array reference bit for bit. The graph-replay timings below are medians
across the six per-case medians, with independently timed stages.

| Format | Metadata (B) | Preparation (µs) | Expert projections (µs) | Ordered combine (µs) | Total (µs) |
|---|---:|---:|---:|---:|---:|
| Mixed-width arrays, stable sort | 65,664 | 72.22 | 966.78 | 57.82 | 1,104.54 |
| Bidirectional bitmap | 12,416 | 8.35 | 970.50 | 58.97 | 1,031.58 |
| Prefix every 2 words | 10,368 | 8.06 | 964.96 | 58.98 | 1,023.55 |
| Prefix every 4 words | 9,344 | 8.73 | 974.85 | 58.97 | 1,036.35 |
| Prefix every 8 words | 8,832 | 8.06 | 964.00 | 61.02 | 1,025.22 |

The 8-word directory reduces routing storage by 28.9%. Ordered combine takes
3.5% longer on these medians, and the 0.6% total difference is too small to
claim a reliable speedup from this run. The stable sort preparation represents
this repository's explicit baseline. The CSV also includes an explicit baseline
built from the same bitmap, which controls for the preparation algorithm.

The sampled bitmap is a reference implementation. Sampled rank directories
predate this experiment, and [SPIDER](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.SEA.2024.21)
demonstrates the performance impact of their layout. The existing MoE bitmap
baseline is also related to [Triton SortTokens](https://github.com/triton-lang/triton/blob/dd1bbc52b34d202dfe5ffea1e04fb16166c5c04e/python/triton_kernels/triton_kernels/routing.py#L85-L158),
which builds an expert-major gather and a token-major scatter mapping from a bitmap.

```sh
python -m experiments.compact_moe_route.bench_bitmap MODEL WIKITEXT_PARQUET \
  results/rtx3080/routing-storage/sampled-granite.csv --sizes 128 512 2048 --sample-words 2 4 8
```

## Other representations from prior work

| Representation | Prior work | Question for GPU MoE routing |
|---|---|---|
| Sorted local positions for sparse ranges, bitmaps for dense ranges | [Roaring](https://arxiv.org/abs/1402.6407) | Can a fixed top-k assignment count reserve a small graph-capturable buffer for both representations? |
| Bucketed monotone sequences and bit-packing | [Partitioned Elias–Fano](https://pages.di.unipi.it/rossano/assets/pdf/papers/SIGIR14.pdf) | Does local token clustering repay the extra directory and decode dependencies in both lookup directions? |
| Multi-symbol sequences with rank and select | [Wavelet matrix](https://arxiv.org/abs/1405.1220) | Can sharing bits across expert IDs offset the cost of visiting several levels when loading FC1 rows and combining? |
