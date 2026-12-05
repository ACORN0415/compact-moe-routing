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

### Storage and lookup crossovers on synthetic routes

The synthetic sweep holds IDs fixed for every format, including two seeds and
both uniform assignments and 128-token stretches with a favored subset of experts.
It checks all offsets, FC1 token indices and combine row indices against mixed
arrays. Select uses the same expert-major launch and output stores for every
format. Rank uses the same token-slot launch and output stores. These kernels
measure batched metadata lookups; the Granite benchmark measures the fused
consumers. This sweep includes two off-word-boundary token counts and the
65,536-assignment prefix-width transition.

For 16-bit prefixes and arrays, with `W = ceil(T / 32)`, a sampled bitmap
stores `4*E*W + 2*E*ceil(W / sample_words) + 4*E` bytes. Mixed arrays use
`4*T*k + 4*E` in this width regime. The asymptotic storage crossover moves
from `k/E > 4.69%` at stride 1 to `k/E > 3.32%` at stride 8.
Padding and index-width transitions move the boundary for individual shapes.

| Tokens | Experts | Top-k | Mixed arrays | Bitmap | Prefix every 8 words |
|---:|---:|---:|---:|---:|---:|
| 33 | 64 | 2 | 454 B | 1,024 B | 896 B |
| 2,048 | 64 | 2 | 16,640 B | 24,832 B | 17,664 B |
| 2,048 | 64 | 4 | 33,024 B | 24,832 B | 17,664 B |
| 2,048 | 128 | 2 | 16,896 B | 49,664 B | 35,328 B |
| 8,192 | 64 | 8 | 262,400 B | 131,328 B | 73,984 B |

In all 168 cases, both mapping directions agreed exactly. The original bitmap
was smaller than mixed arrays in 100 cases. Among those it was faster at
preparation in 97, at select in 5, and at rank in 40. The stride-8 bitmap
was smaller than mixed arrays in 104 cases. Among those it was faster at
preparation in 101, at select in 6, and at rank in 23. These are strict wins
on measured medians. Near ties in the microbenchmark can change with clocks or
other GPU activity. The storage and lookup crossover sets are measurably
different. At 8,192 tokens, 64 experts and top-8, for example, the stride-8
variant takes 28% of mixed-array metadata but the expert-major select pass
has 56.0 µs median versus 11.5 µs for mixed arrays across the four routes.

```sh
python -m experiments.compact_moe_route.bench_routing_storage \
  results/rtx3080/routing-storage/sampled-synthetic.csv
```
