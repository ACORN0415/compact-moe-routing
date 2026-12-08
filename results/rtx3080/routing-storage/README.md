# MoE routing storage on RTX 3080

The router emits a contiguous top-k expert-ID matrix. The formats below map the same
assignments to expert-major row order, preserving token order within each expert and
the original top-k slot order at reduction time. Byte counts include expert offsets
and resident routing metadata. The top-k expert IDs and probabilities already
produced by the router are excluded for every format. GPU allocator peak is reported
separately. Experiments use an RTX 3080 (SM86), PyTorch 2.14.0+cu132, Triton 3.8.0,
and Transformers 5.22.2.

<!-- contents:start -->
## Contents

- [1. Sampled prefixes for the bidirectional bitmap](#1-sampled-prefixes-for-the-bidirectional-bitmap)
- [Other representations from prior work](#other-representations-from-prior-work)
- [2. Use the expert-major rank as a byte address](#2-use-the-expert-major-rank-as-a-byte-address)
- [3. Build local token lists without a temporary bitmap](#3-build-local-token-lists-without-a-temporary-bitmap)
- [4. Store expert ID and local row information together](#4-store-expert-id-and-local-row-information-together)
- [5. Tile-local permutations with run translation](#5-tile-local-permutations-with-run-translation)
- [6. Match the lifetime of the strongest explicit baselines](#6-match-the-lifetime-of-the-strongest-explicit-baselines)
- [7. Recover the upper bits of stable rows from token cutoffs](#7-recover-the-upper-bits-of-stable-rows-from-token-cutoffs)
- [8. Discard the low bits of token cutoffs exactly](#8-discard-the-low-bits-of-token-cutoffs-exactly)
- [9. Bound the borrowed router IDs with checkpoint counts](#9-bound-the-borrowed-router-ids-with-checkpoint-counts)
- [10. Order-free token expert sets](#10-order-free-token-expert-sets)
- [11. Expert-mask route on CUDA](#11-expert-mask-route-on-cuda)
- [12. Bit-packed combinadic route on CUDA](#12-bit-packed-combinadic-route-on-cuda)
- [13. Store combinadic ranks, decode them once per lookup](#13-store-combinadic-ranks-decode-them-once-per-lookup)
- [14. Rank token sets within each window's expert alphabet](#14-rank-token-sets-within-each-windows-expert-alphabet)
- [15. Timing of the order-free routes (under external load)](#15-timing-of-the-order-free-routes-under-external-load)
- [16. Window-alphabet route on CUDA](#16-window-alphabet-route-on-cuda)
- [17. Where routing bytes matter](#17-where-routing-bytes-matter)
- [18. Sequential context coding for stored routes](#18-sequential-context-coding-for-stored-routes)
- [19. Independent segments with a stored prior](#19-independent-segments-with-a-stored-prior)
- [20. One coder: segments, a shipped prior and the exact-k stop](#20-one-coder-segments-a-shipped-prior-and-the-exact-k-stop)
- [21. Native decode throughput of segmented routes](#21-native-decode-throughput-of-segmented-routes)
- [22. Random-access route coded against the previous token](#22-random-access-route-coded-against-the-previous-token)
- [23. Checkpoint route against the controls: bytes, preparation and lookup](#23-checkpoint-route-against-the-controls-bytes-preparation-and-lookup)
- [24. Size the checkpoint recount tile to the GPU](#24-size-the-checkpoint-recount-tile-to-the-gpu)
- [25. Paired combine timing: what the load allows us to resolve](#25-paired-combine-timing-what-the-load-allows-us-to-resolve)
- [26. Recover slot order from the probabilities: a strictly lossless set route](#26-recover-slot-order-from-the-probabilities-a-strictly-lossless-set-route)
- [27. Whole Granite layers: what the route format costs end to end](#27-whole-granite-layers-what-the-route-format-costs-end-to-end)
- [28. One tie-direction bit per token: almost no exceptions](#28-one-tie-direction-bit-per-token-almost-no-exceptions)
- [29. Look up the bit-mask route in one launch](#29-look-up-the-bit-mask-route-in-one-launch)
- [30. Fewer launches in preparation](#30-fewer-launches-in-preparation)
- [31. A third real model, and when the bit-mask route is the right choice](#31-a-third-real-model-and-when-the-bit-mask-route-is-the-right-choice)
- [32. Read bit-packed IDs inside the lookup kernels](#32-read-bit-packed-ids-inside-the-lookup-kernels)
- [33. Backward lookups: what a route costs while it is held](#33-backward-lookups-what-a-route-costs-while-it-is-held)
- [34. All four controls and all new routes in one run](#34-all-four-controls-and-all-new-routes-in-one-run)
- [35. Reorder the probabilities in place to cut the bit-mask preparation peak](#35-reorder-the-probabilities-in-place-to-cut-the-bit-mask-preparation-peak)
- [36. Window-aligned packed words: pack and count in one launch](#36-window-aligned-packed-words-pack-and-count-in-one-launch)
- [37. Whole Qwen layers: the route format is worth at most 1%](#37-whole-qwen-layers-the-route-format-is-worth-at-most-1)
- [38. The alphabet route in three launches: the smallest route stops being the slowest](#38-the-alphabet-route-in-three-launches-the-smallest-route-stops-being-the-slowest)
- [39. Ranked masks: the bit-mask route at the alphabet route's size](#39-ranked-masks-the-bit-mask-route-at-the-alphabet-routes-size)
- [40. All routes in one run after sections 36–39](#40-all-routes-in-one-run-after-sections-3639)
- [41. In-place probabilities for every route, and a race found on the way](#41-in-place-probabilities-for-every-route-and-a-race-found-on-the-way)
- [42. One launch fewer for mask and ranked preparation](#42-one-launch-fewer-for-mask-and-ranked-preparation)
- [43. The ATen ops against stored sort maps, whole layer, stock PyTorch only](#43-the-aten-ops-against-stored-sort-maps-whole-layer-stock-pytorch-only)
- [44. Checkpoints beyond 65,536 tokens: restart the counts per segment](#44-checkpoints-beyond-65536-tokens-restart-the-counts-per-segment)
- [45. Whole layers at large batches: does the format matter once the sort is expensive?](#45-whole-layers-at-large-batches-does-the-format-matter-once-the-sort-is-expensive)
- [46. Section 43 again with real expert weights, and above 65,536 tokens](#46-section-43-again-with-real-expert-weights-and-above-65536-tokens)
- [47. Which half gives the gain over stock ops: the routing or the reduction?](#47-which-half-gives-the-gain-over-stock-ops-the-routing-or-the-reduction)
- [48. Stored maps with a fused combine, in ATen: what is left for the format?](#48-stored-maps-with-a-fused-combine-in-aten-what-is-left-for-the-format)
- [49. Can stock ops build the maps without the stable sort?](#49-can-stock-ops-build-the-maps-without-the-stable-sort)
- [50. Decode-sized batches: 1, 16 and 128 tokens](#50-decode-sized-batches-1-16-and-128-tokens)
- [51. Correction: the stock baseline of sections 43 and 46–50 paid a host sync](#51-correction-the-stock-baseline-of-sections-43-and-4650-paid-a-host-sync)
- [52. Forward plus backward: stock sort maps against the checkpoint ops](#52-forward-plus-backward-stock-sort-maps-against-the-checkpoint-ops)
- [53. The whole Granite model against transformers' own experts implementations](#53-the-whole-granite-model-against-transformers-own-experts-implementations)
- [54. The layer again, against transformers' own grouped path](#54-the-layer-again-against-transformers-own-grouped-path)
- [55. Does the lower layer peak buy training capacity? No](#55-does-the-lower-layer-peak-buy-training-capacity-no)
- [56. A fused layer for GPUs the shipped fused paths do not support](#56-a-fused-layer-for-gpus-the-shipped-fused-paths-do-not-support)
- [57. Is the FP32-accumulating combine closer to the FP32 model? Not measurably](#57-is-the-fp32-accumulating-combine-closer-to-the-fp32-model-not-measurably)
- [58. A training step with the Triton layer: half the time, 36% less step memory](#58-a-training-step-with-the-triton-layer-half-the-time-36-less-step-memory)
- [59. A short fine-tuning run: the same loss curve within the run-to-run spread](#59-a-short-fine-tuning-run-the-same-loss-curve-within-the-run-to-run-spread)
- [60. Store less, recompute more: the step peak falls to 42% for 2–4% of the time](#60-store-less-recompute-more-the-step-peak-falls-to-42-for-24-of-the-time)
- [61. One grouped GEMM call on SM86: where the speed of sections 56–60 comes from](#61-one-grouped-gemm-call-on-sm86-where-the-speed-of-sections-5660-comes-from)
- [62. The best stock alternative at model level: padded `bmm`](#62-the-best-stock-alternative-at-model-level-padded-bmm)
- [63. One layer on real Granite and Qwen weights: is the training result specific to Granite?](#63-one-layer-on-real-granite-and-qwen-weights-is-the-training-result-specific-to-granite)

<!-- contents:end -->

## Summary

The recommended format is the token-window checkpoint route
([details](#token-window-checkpoints-without-slot-codes)). It stores each
expert's local count at every internal boundary of a fixed token window,
plus 32-bit expert ends. Lookups reuse the router's top-k ID tensor, so the
format keeps no per-slot payload. Each tile recounts its window prefix and
groups its own slots stably by expert. This yields both stable maps, and
ordered combine can reconstruct the ranks in place.

| Format | Qwen 12,288 tokens (B) | Granite 2,048 tokens (B) |
|---|---:|---:|
| Mixed-width maps (baseline) | 590,848 | 65,664 |
| Sampled bidirectional bitmap | 443,392 | 8,832 |
| Rounded cutoffs (section 8) | 160,768 | 19,072 |
| Checkpoints every 128 tokens | 49,664 | 1,088 |
| Checkpoints every 512 tokens | 12,800 | 320 |

- Correctness: the expert ends, both stable maps and FP16 combine matched the
  stable-sort reference bitwise. This held in 432 CUDA Graph replays with
  changing inputs and with real Qwen layer-19 and Granite expert weights at FC1,
  FC2, combine and full-layer output.
- Later subsections refine the checkpoint route. They add adaptive and packed
  checkpoints, shared patch slots and predictive anchors. These cut Granite
  4,096-token metadata to about 1.6 KB within a fixed, graph-capturable arena.
- Lookups also read the original int32 ID tensor (393,216 B for Qwen, 65,536 B
  for Granite). The table excludes it, as it excludes the router output for
  every format.
- Timing against the baselines (section 23, under 35–43% external GPU load
  with a same-code control run): the checkpoint route prepares 2–4× faster
  than the cutoffs and 10–12× faster than mixed arrays, with the smallest
  peak. Its FC1 and rank maps cost 1.2–2.0× the cutoffs (rank) because each
  tile recounts its window prefix. The fused combine is within 2–4% of mixed
  arrays on Granite.
- Sizing the lookup tile to the GPU (section 24) removes most of that lookup
  penalty. Checkpoint-128 then matches or beats the Elias–Fano cutoffs on
  every real case at equal bytes, and checkpoint-512 is 25% smaller on Qwen
  at 0.90–1.29× the cutoffs' lookup time.
- Combine (section 25): every compact format costs 1–8% over mixed arrays at
  2,048 tokens and 0–3% at 12,288 tokens. The fused checkpoint combine is
  within ±1% of mixed arrays at 12,288 tokens. The large cases were only
  resolved once the external video decode stopped.
- Smallest strictly lossless route (section 26): store each token's expert
  set and recover the slot order by sorting the stored probabilities, with an
  exception list for ties. It restores the router's exact ID and probability
  tensors in all 544 checks. Resident bytes fall 58% (Granite) and 20–22%
  (Qwen) below checkpoints plus UInt8 IDs, at 2.4–3.4× the map time. A
  bit-mask variant for up to 32 experts saves 46% with a faster FC1 map and a
  2.2× slower rank map. Its one-pass preparation takes 7.9 µs, below the
  Elias–Fano cutoffs' 11.1 µs. One tie-direction bit per token (section 28)
  cuts the exceptions about 100-fold on float16 and 20-fold on bfloat16 at
  the same bytes and time, so the default arena also holds bfloat16 routes.
- End to end (section 27): in whole Granite layers with real weights, the
  checkpoint route gives the fastest layer, 3–7% faster than mixed arrays,
  because the route is prepared on every forward pass and its preparation is
  9× faster. The bit-mask probability-order route with single-launch lookups
  (section 29) is 1–5% faster than mixed arrays (0.950–0.988×), level with
  the Elias–Fano cutoffs, at 46–47% fewer bytes than either.
- A third real model (section 31): JetMoE-8B's first MoE layer (8 experts,
  top-2, bfloat16 probabilities). Every format is exact there too. With two
  slots the order is worth one bit, so bit-packed IDs with checkpoints are
  the smallest fast route (1,720 B at 2,048 tokens) and the bit-mask route is
  54% larger. The bit-mask route wins when `E + 2 < k·ceil(log2 E)` bits per
  token: Granite (32 experts, top-8) and the 16-expert density inputs, where
  16-bit masks hold 43% fewer bytes than bit-packed IDs.
- Bit-packed IDs read inside the lookup kernels (section 32): no unpack
  launch and no UInt8 workspace. On JetMoE this route holds 1,720 B (59%
  below UInt8 IDs) at the UInt8 route's lookup times. On Granite it holds
  11,244 B (−33%) with the same combine time and 16–19% slower maps.
  Aligning the words to windows (section 36) packs and counts in one launch:
  the route then prepares in 3.1–4.1 µs and runs whole Granite layers and
  reuse loops at the UInt8 route's speed.
- Whole Qwen layers (section 37): with the checkpoint's 256 layer-19 expert
  matrices the two grouped GEMMs take 95–98% of a layer, so every route
  format lands within 1% of mixed arrays. The checkpoint routes are the
  fastest (0.992–0.997×) and the smallest route (probability order with
  alphabet sets, 26% below the checkpoint route) costs at most 1%.
- The smallest route made fast (section 38): the alphabet probability-order
  route now prepares in 3–4 launches instead of 7 (30–36 µs down to
  8–13 µs, below the Elias–Fano cutoffs' 11–21 µs) and looks up in two
  launches. Whole Granite layers with it went from 0.4–8.6% slower than
  mixed arrays to between 1% slower and 2% faster, at 59% fewer bytes than
  the Elias–Fano cutoffs. Decoding once per layer brings it to 2.5–3.4%
  faster, within 0.1–1.5% of the cutoffs.
- Ranked masks (section 39): store each token's expert mask as its
  fixed-width subset rank (24 bits for 32 experts and top-8) and decode it
  inside the mask kernels with two table reads. On Granite this holds
  6,980 B, the alphabet route's size (59% below the Elias–Fano cutoffs, 23%
  below bit masks), with lookups close to the bit-mask route: FC1 map
  4.0 µs, combine 1.05–1.06× mixed arrays, whole layers 2–4% faster than
  mixed arrays. It needs a 131 KB decode table shared by all routes.
- In-place probabilities for every probability-order route (section 41):
  the preparation peak on Granite falls from 42–44 KB to 9–11 KB, below
  both cutoff controls. Extending it exposed a race: with several warps per
  program a token's reordered values could be stored before another warp had
  loaded them (28–87% of top-2 alphabet preparations got spurious
  exceptions). In-place launches now use one warp; 11,400 stress
  preparations are exact.
- Backward pass (section 33): the combine's backward lookups (row gradients
  and probability gradients) read every compact route within 0–5% of mixed
  arrays at 2,048 tokens and within 1% at 12,288 tokens. All formats return
  bitwise identical gradients, and the row gradients equal autograd's
  bitwise.
- **Section 34 has the complete same-run table**: all four controls and all
  new routes on the three real models, with bytes, preparation, peak, FC1,
  rank, combine, whole layers and backward lookups. Against the best control
  in bytes (Elias–Fano cutoffs) the new routes hold 47% fewer bytes on
  Granite and JetMoE and 25% fewer on Qwen, with equal or faster preparation
  and combine.
- Current frontier of strictly lossless (slot-order-preserving) routes, from
  the section 30 run without external decode load. Bytes charge UInt8 router
  IDs where a route reads them. Combine is the ratio to mixed arrays.

  | Granite, 2,048 tokens | Resident B | Prep µs | FC1 µs | rank µs | Combine |
  |---|---:|---:|---:|---:|---:|
  | mixed arrays | 65,664 | 41.1 | 2.6 | 1.2 | 1.00 |
  | Elias–Fano cutoffs | 17,024 | 11.3 | 3.2 | 3.2 | 1.02–1.03 |
  | checkpoint 512 | 16,704 | 3.3 | 3.7 | 3.7 | 1.02–1.03 |
  | checkpoint 512, bit-packed IDs read in-kernel (section 32) | 11,244 | 5.0 | 4.4 | 4.3 | 1.02–1.04 |
  | probability order, bit-mask sets, direction bit (sections 28–30) | 9,028 | 6.3 | 3.0 | 5.1 | 1.03 |
  | probability order, alphabet sets, direction bit | 7,000 | 27.1 | 9.9 | 11.1 | 1.17–1.19 |
  | the same with fused preparation and lookups (section 38) | 7,000 | 7.2 | 8.7 | 9.1 | 1.12–1.19 |
  | probability order, ranked masks, direction bit (section 39) | 6,980 | 7.2 | 4.0 | 6.0 | 1.05–1.06 |

  | Qwen, 12,288 tokens | Resident B | Prep µs | FC1 µs | rank µs | Combine |
  |---|---:|---:|---:|---:|---:|
  | mixed arrays | 590,848 | 50.8 | 3.7 | 1.7 | 1.00 |
  | Elias–Fano cutoffs | 148,480 | 21.1 | 7.6 | 6.5 | 0.99–1.01 |
  | checkpoint 512 | 111,104 | 5.2 | 7.0 | 6.8 | 0.99–1.00 |
  | probability order, alphabet sets, direction bit | 86,632 | 31.5 | 17.0 | 19.0 | 1.01–1.02 |
  | the same with fused preparation and lookups (section 38) | 86,632 | 11.9 | 16.3 | 17.4 | 1.01 |

- A fused layer where the shipped fused paths do not run (sections 56–60):
  transformers' `sonicmoe` and `deepgemm` need SM90 or newer. Registered
  in transformers on release PyTorch 2.14, this repository's Triton layer
  makes a whole Granite forward on an RTX 3080 18–51% faster than
  `grouped_mm`; a control that swaps only the GEMM shows 9–18% of the
  model is fusion and sort-free routing and the rest is PyTorch's grouped
  GEMM on pre-Hopper GPUs. With a backward added (weight-gradient kernel,
  pre-activations recomputed instead of stored) a training step takes
  0.48–0.60 of the time and 36% less step memory at 512-token sequences;
  storing nothing for backward and repeating both GEMMs lowers the step
  peak to 42% of `grouped_mm`'s for 3% more time, so an 8 GiB budget
  holds 5 sequences instead of 2 (sections 58–60). Stock gradient
  checkpointing around `grouped_mm` reaches the same peak, at 1.26–1.29
  of the default step's time where the Triton layer takes 0.55–0.71, so
  the result is time at equal memory, not memory itself. A control that
  swaps only the GEMM (with its own backward) takes 0.57–0.67 and keeps
  `grouped_mm`'s full peak: most of the training speed is PyTorch's
  grouped GEMM on pre-Hopper GPUs (section 61), and fusion adds 10–14% of
  a step and the lower memory at that speed. A 300-step fine-tuning
  run ends at the same held-out loss with either layer (section 59). Route formats are
  again interchangeable, and no bfloat16 path is measurably closer to the
  FP32 model (section 57).

- What the formats are worth in practice (sections 37, 43, 46–55): with tuned
  kernels on every side a whole layer differs by at most 4% between formats,
  because the GEMMs take 95–98% of it, and the route is about 0.1% of a
  layer's peak. So the formats are a storage result at equal latency, not a
  speed-up over tuned stored maps. Against transformers' own grouped
  experts path (unstable sort, `grouped_mm`, bfloat16 weighted sum;
  section 54) the native checkpoint ops in the PyTorch fork make routing
  2.3–2.6× faster, a whole layer 5–13% faster and its forward peak 9–33%
  lower, and only the fused paths equal the slot-order FP32 reference
  bitwise. Taking that gain apart: a fused slot-order combine on
  transformers' own sort gives 4–10%; a sort-free stable partition adds
  6–7% of a 2,048-token Granite layer and 1–2% of a Qwen layer; and maps
  built without a sort and kept are as fast as the checkpoint ops, so the
  format itself adds only the kept bytes (320 B against 131–262 KB).
  Sections 43 and 46–52 quote larger gains (11–24% of a layer, 38–54% of
  its peak, 46–58% of a training step's peak) against this study's own
  stock baseline, which is 6–16% slower than transformers' path and keeps
  45% more memory; read them as relative to that baseline only. In the
  whole Granite model (section 53) a forward is 4–9% and a training step
  5–8% faster than with `grouped_mm` at the same peak; the lower layer peak
  buys no training capacity (step peak ratio 0.999, section 55); and
  `generate()` gains nothing, because transformers decodes with
  `batched_mm`, which beats every grouped path at one token per sequence.

- Beyond 65,536 tokens (section 44): running counts restart every 65,536
  tokens with one int32 base per expert and segment. Exact up to 262,144
  tokens, 48–504× fewer bytes and 16–25× faster preparation than int32
  mixed arrays, combine and backward within noise at top-8. The other three
  controls reject these sizes. Plain int32 counts are just as fast at twice
  the checkpoint bytes, so segmenting matters only if those bytes do. The window should hold at most 4,096 routes:
  512 tokens up to top-8, 128 for top-32 (combine 1.12–1.14 → 1.01–1.02).

- Beyond the borrowed IDs (sections 9–13): once checkpoints exist, the
  router's ID tensor dominates the resident route. Entropy-coding the IDs
  with the free per-window counts saves at most 18% for Qwen and 7% for
  Granite (section 9). Dropping the score order of each token's slots
  saves much more. The FC1 map is unchanged, and only the combine's
  summation order changes (section 10). The order-free mask (section 11)
  and bit-packed combinadic routes (sections 12–13) replace the ID
  tensor. Their resident bytes for a 2,048-token Granite layer are 8,512
  and 6,464, compared with 65,856 for int32 IDs plus checkpoints. Every
  route matched the expert-sorted reference bitwise on all real Qwen and
  Granite cases. Their timing is pending under the same load condition.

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

## 2. Use the expert-major rank as a byte address

A tile with `n` routed tokens owns exactly `n` bytes starting at its first
expert-major row. For a tile of `B` tokens, an occupied tile stores either
`n` sorted byte positions when `n < B/8`, or a `B/8`-byte bitmap when
`n >= B/8`. Empty tiles have repeated starts and use no payload bytes.
Dense tiles can leave unused bytes. The adjacent prefix or expert end gives
`n`, so the same prefix determines the byte address, the encoding, and the
global row for combining. The fixed top-k contract reserves exactly `T*k`
payload bytes without reading counts on the CPU, allocating a data-dependent
buffer, or storing a second directory for byte offsets.

The array/bitmap choice itself follows Roaring. Here the first expert row doubles
as a byte address, which trades dense-tile padding for a statically sized buffer
and direct access through the same directory. The pilot builder uses a temporary
ordinary bitmap, which is included in preparation peak.

On 2,048 tokens, 128 experts and top-2, 256-token tiles take 6,656 B, compared
with 16,896 B for mixed arrays, 49,664 B for the regular bitmap, and 35,328 B for
the sampled bitmap. The respective preparation peaks are 39,424 B, 98,304 B,
49,664 B and 35,328 B. Both mapping directions matched in all 132 cases.
The lookup penalty was visible in this sparse setting. In the four routes with
that shape, the 256-token tile select took 43.9 µs median compared with 15.6 µs
for mixed arrays and 20.2 µs for the bitmap. The 64-token tile gave a smaller
select penalty (26.9 µs) at 12,800 B. When routing is dense, the fixed
one-byte-per-assignment payload can exceed the bitmap. The dense Granite-like
shape (2,048 tokens, 32 experts, top-8) illustrates that limit even before the
fused expert benchmark.

```sh
python -m experiments.compact_moe_route.bench_routing_storage \
  results/rtx3080/routing-storage/rank-payload-synthetic.csv \
  --tokens 33 513 2048 8192 --experts 32 64 128 --top-k 2 4 8 \
  --sample-words 8 --rank-payload 32 64 128 256
```

### Real sparse routes from Switch Transformers

The replay uses the frozen
[google/switch-base-32 checkpoint](https://huggingface.co/google/switch-base-32/tree/2018338b8dad760fa7a35a754d532486ef3942f9),
encoder layer 1, on two WikiText-2 windows. The router's capacity cutoff is
set to the longest replay so every selected token retains its top-1 choice.
The benchmark executes only the model prefix through the first sparse router.
It times the route builder and both mappings, without timing the Switch experts.
Both mappings and all expert ends matched for the two windows at 33, 128, 513
and 2,048 tokens.

| Format at 2,048 tokens | Metadata (B) | Preparation peak (B) | Prepare (µs) | Select (µs) | Rank (µs) |
|---|---:|---:|---:|---:|---:|
| Mixed-width arrays | 8,320 | 49,152 | 234.59 | 20.67 | 16.03 |
| Bidirectional bitmap | 12,416 | 12,800 | 25.31 | 36.16 | 17.98 |
| Prefix every 8 words | 8,832 | 9,216 | 22.34 | 34.78 | 17.70 |
| Rank-addressed payload, 64-token tiles | 4,224 | 12,800 | 32.38 | 53.73 | 20.93 |
| Rank-addressed payload, 256-token tiles | 2,688 | 11,264 | 32.38 | 97.38 | 24.99 |

The 256-token layout reduces persistent bytes by 67.7% versus mixed arrays
and 78.4% versus the dense bitmap. Its register-intensive select pass is the
largest penalty. Wall-clock conditions varied between benchmark sweeps, so
the table makes comparisons within the matched run only.

```sh
python -m experiments.compact_moe_route.bench_switch_routes SWITCH_MODEL WIKITEXT_PARQUET \
  results/rtx3080/routing-storage/rank-payload-switch.csv
```

## 3. Build local token lists without a temporary bitmap

The list variant uses one byte for each token's position within its
32-, 64-, 128- or 256-token bucket. The expert-by-bucket prefixes give
intervals in one expert-major byte array. To build this layout, a GPU
histogram writes bucket counts directly into the eventual prefix tensor,
a scan replaces the counts in place, and a final kernel writes the byte
positions in token order. The builder reserves no temporary table of
bitmap words or sorted assignment indices.

FC1 reads the byte at the expert-major row. It locates the bucket using
the monotone directory, optionally narrowing the search with two
samples from the expert-major row order. The encoder writes a 16-bit
bucket ID every `A` rows during the same launch that stores byte
positions. For combine, short lists use a bounded parallel compare
and longer lists use binary search. The two prefixes bound each list
even when a tail bucket is only partially filled or an expert is empty.

With `M = T*k`, bucket size `B`, prefix width `w` bytes and positive
sample stride `A`, the allocated route size is
`M + w*E*ceil(T/B) + 4*E + 2*ceil(M/A)` bytes. The final term is zero
when samples are disabled. This is a tiled CSR-like list representation.
Kwon et al. already use 256-element chunks, byte positions, and cumulative
counts for [sparse CNN activations](https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/cdt2.12038).
Aliaga et al. use [8-bit within-block offsets in CSRC](https://onlinelibrary.wiley.com/doi/full/10.1002/cpe.7871)
to support direct and transposed sparse products on GPUs. Compressed CSR and
sampled select have additional precedents in
[parallel compressed column indices](https://www.cs.uaf.edu/~olawlor/papers/2013/compression/lawlor_compression_2013.pdf)
and [SPIDER](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.SEA.2024.21).
[ScatterMoE](https://openreview.net/pdf/cdd88bbc0d93c091465d35a876515b4b02729e41)
is a related MoE implementation for fusing token gather/scatter into
expert computation.

### Real Switch expert-layer replay

This replay uses the same frozen Switch router and the actual first sparse
layer's expert weights. It captures FP32 hidden states and routing scores,
then executes FC1, ReLU, FC2 and ordered combine with FP16 expert inputs and
weights. FC1 in the table is measured separately. The 2,048-token medians
aggregate both WikiText windows and two timing seeds.

| Format | Metadata (B) | Prep peak (B) | Prep (µs) | FC1 (µs) | Combine (µs) | Total (µs) |
|---|---:|---:|---:|---:|---:|---:|
| Mixed-width arrays | 8,320 | 49,152 | 39.07 | 438.59 | 20.16 | 735.58 |
| Mixed-width arrays from bitmap builder | 8,320 | 20,992 | 27.97 | 439.71 | 28.67 | 699.74 |
| Bidirectional bitmap | 12,416 | 12,800 | 51.94 | 440.19 | 27.46 | 709.18 |
| Rank-addressed payload, 256-token tiles | 2,688 | 11,264 | 28.22 | 629.70 | 24.54 | 823.38 |
| Direct 128-token lists, no samples | 3,200 | 3,584 | 16.26 | 553.15 | 21.54 | 826.24 |
| Direct 256-token lists, samples every 8 rows | 3,200 | 3,584 | 56.90 | 616.80 | 29.65 | 810.37 |

The direct list uses 61.5% fewer persistent bytes and 92.7% less
preparation peak than stable-sort mixed arrays. Compared with explicit mixed
arrays built from a bitmap, the peak drops by 82.9%. Compared with the bitmap
that both consumers read, it uses 74.2% fewer persistent bytes and 72.0% less
preparation peak. The full expert layer is slower than the baselines in this
run. All expert ends and both lookup directions matched exactly. Combine
was bitwise identical when reading the same FC2 tensor. The list and
rank-addressed payload expert pipelines had small floating-point differences
starting at FC1. At 2,048 tokens the maximum full-layer relative L2 error
was below `5.0e-6` for these paths. At 513 tokens it was below `3.8e-5`.
The CSV records the exact comparison and error magnitude for each stage.

```sh
python -m experiments.compact_moe_route.bench_switch_routes SWITCH_MODEL WIKITEXT_PARQUET \
  results/rtx3080/routing-storage/bucket-list-switch-layer.csv \
  --full-layer --tokens 513 2048 --seeds 47 53 --bucket-list 128/0 128/8 256/8
```

### Dense control using Granite MoE

Granite's top-8 of 32 experts exercises the dense side of the storage
crossover. At 2,048 tokens the existing bidirectional bitmap uses 12,416 B,
versus 17,024 B for the 256-token rank-addressed payload and 21,632 B for
sampled 128-token lists. The corresponding full expert-layer times are
1,083, 1,108, and 1,091 µs. The listed variants ran with the same projection
shape. The 128-token list reduced preparation peak relative to the
rank-addressed payload while the bitmap had the lowest peak. All FC1 and
combine indices matched the reference, and the combine stage using the same
FC2 tensor was bitwise identical in all 108 measurements. The complete
payload/list pipelines agreed with maximum relative L2 error below
`7.4e-5` across 128 and 2,048 tokens. The dense comparison supports keeping a
bitmap treatment available when many experts are selected per token.

```sh
python -m experiments.compact_moe_route.bench_bitmap MODEL WIKITEXT_PARQUET \
  results/rtx3080/routing-storage/rank-payload-granite.csv \
  --sizes 128 2048 --rank-payload 64 256 --bucket-list 128/8 256/8
```

### Batched GPU lookup timing

For the focused synthetic sweep, both timing events and 32 invocations
are captured in the same CUDA graph. This reduces the impact of CPU replay
submission gaps. The mixed arrays appear with the stable-sort and
bitmap-materializing builders. These measurements use a different timing
protocol from the earlier synthetic table.

At 2,048 tokens, 128 experts and top-2, the medians below cover all four
routes (two input patterns with two seeds apiece).

| Format | Metadata (B) | Prep peak (B) | Prep (µs) | Select (µs) | Rank (µs) |
|---|---:|---:|---:|---:|---:|
| Mixed-width arrays, stable sort | 16,896 | 98,304 | 51.68 | 1.73 | 1.38 |
| Mixed-width arrays, bitmap builder | 16,896 | 66,048 | 8.34 | 1.66 | 1.41 |
| Bidirectional bitmap | 49,664 | 49,664 | 6.19 | 3.60 | 1.71 |
| Prefix every 8 words | 35,328 | 35,328 | 6.50 | 3.38 | 2.02 |
| Rank-addressed payload, 256-token tiles | 6,656 | 39,424 | 9.60 | 10.51 | 3.44 |
| Direct 256-token lists, samples every 8 rows | 7,680 | 7,680 | 7.28 | 2.69 | 3.44 |

The direct 256-token list takes 84.5% less persistent storage and preparation
peak than the original bitmap in this shape. It improves batched select by
25.3% and doubles rank time. Compared with the rank-addressed payload, it
adds 1,024 B of resident metadata, reduces preparation peak by 80.5%, and
reduces select time by 74.4%. Across all 48 synthetic routes in this focused
sweep, the direct 256-token list used fewer bytes and ran select faster
than the original bitmap. Mixed arrays were faster at select in 46 cases
and at rank in all 48. All mapping outputs matched exactly.

```sh
python -m experiments.compact_moe_route.bench_routing_storage \
  results/rtx3080/routing-storage/bucket-list-synthetic.csv \
  --tokens 513 2048 --experts 64 128 --top-k 2 4 8 --seeds 47 53 \
  --sample-words 8 --rank-payload 64 256 --bucket-list 128/0 128/8 256/8 \
  --batched-timing --materialized-bitmap
```

### Isolating the FC1 cost while keeping the compressed route

The staged variant expands the expert-to-token lookup once, to a temporary
UInt16 vector consumed by FC1. Ordered combine still reads the compact
list directly. The vector for Switch's 2,048 routes adds 4,096 B during
FC1. The full expert-layer peak for each list was 15,732,224 B in both its
direct and staged runs, with the peak reached later in the layer.

For 128-token lists, staging reduced FC1 latency by a 31.9% median of the
four paired changes and total latency by 16.3%, with all four pairs faster.
The full staged layer then ran 5.9% faster than stable-sort mixed arrays,
2.5% slower than bitmap-built mixed arrays, and 3.0% slower than the
bidirectional bitmap on the paired medians. For the 256-token list with
samples, staging reduced full-layer latency by 14.6% versus its direct
path in the same run. Both staged methods reproduced the full-layer mixed
reference bitwise in all eight comparisons. Each timing comparison is
within the staged-select CSV, across two windows and two seeds.

This isolates a cost in the fused FC1 path even though the batched
select query itself wins over the bitmap in the sparse synthetic sweep.
For a memory-focused comparison, staged 128-token lists retain 3,200 B of
persistent metadata and a 3,584 B preparation peak. Direct list consumers
preserve the compressed format across the complete layer and have their
own measured timing and numerical error in the table above.

Separately, nine CUDA Graph replays at 8,192 tokens, 64 experts and top-8
changed the input IDs between uniform routing and all tokens selecting the
same eight experts. The lists reproduced both explicit mappings and all
expert ends, including the transition to 32-bit prefixes at 65,536 total
assignments.

```sh
python -m experiments.compact_moe_route.bench_switch_routes SWITCH_MODEL WIKITEXT_PARQUET \
  results/rtx3080/routing-storage/staged-select-switch.csv --full-layer \
  --tokens 2048 --seeds 47 53 --bucket-list 128/0 256/8 --staged-select
```

## 4. Store expert ID and local row information together

The bucket-list builder optionally replaces the top-k ID matrix at its two
consumers with one code per token slot. The low bits identify the expert.
The high bits store the rank within its token bucket in one of three ways.

- **Escape (UInt8).** Store the exact rank below a sentinel value. The
  sentinel falls back to list search.
- **Modulo (UInt8).** Store the rank modulo the available range. Check
  whether the first position is the routed token. If necessary, search
  only entries with the same residue. The lookup is exact because the
  token is known to be assigned to this expert.
- **Exact (UInt16).** Store the full bucket-local rank and add the expert
  bucket's global start. Every position in a 256-token bucket fits.

FlashInfer [MonoMoE](https://github.com/flashinfer-ai/flashinfer/blob/main/csrc/fused_moe/monomoe/src/moe_internal.h)
already records intra-expert rank for fast lookup in its fused decode
kernel. The ablation here asks whether keeping a rank residue in the
expert-ID byte benefits a sparse prefill representation. The benchmarks
account for effective resident index bytes at the consumers, with a
genuine UInt8 external ID input for ordinary implicit formats, and no
external ID input for explicit mixed arrays or coded routes. Preparation
takes the same original router IDs for each variant. The raw model
framework's liveness of the input ID tensor is outside this replay.

For 2,048 tokens, 64 experts and top-2, medians across two seeds and two
patterns are shown below. Select and rank measure metadata lookups.

| Format | Resident index bytes | Prepare (µs) | Rank (µs) |
|---|---:|---:|---:|
| Mixed arrays from bitmap | 16,640 | 5.90 | 1.21 |
| Bidirectional bitmap and UInt8 IDs | 28,928 | 4.03 | 1.49 |
| 128-token list and UInt8 IDs | 10,496 | 5.09 | 3.28 |
| List with escape code | 10,496 | 5.66 | 3.26 |
| List with modulo code | 10,496 | 5.66 | 2.56 |
| List with exact code | 14,592 | 5.70 | 1.47 |

The modulo code beat the escape code at rank in 46 of 48 routes
(21.4% lower paired median latency). Mixed arrays from a bitmap and
the bidirectional bitmap had faster rank in all 48 cases. Both mapping
directions matched exactly for every tested shape. On the actual Switch
expert layer, staged FC1 plus the escape code uses 5,248 B resident and
5,632 B in preparation peak. It tied the same-schedule bitmap to within
0.5% on the paired median across four measurements, with two wins.
Its full output agreed bitwise in all four measurements. A stronger
claim needs a layout that removes one of the remaining per-assignment
streams or reduces the directory traffic.

```sh
python -m experiments.compact_moe_route.bench_routing_storage \
  results/rtx3080/routing-storage/rank-codes-synthetic.csv --tokens 513 2048 \
  --experts 32 64 128 --top-k 2 8 --seeds 47 53 --sample-words 8 --bucket-list 128/0 \
  --rank-codes escape modulo exact --batched-timing --materialized-bitmap
python -m experiments.compact_moe_route.bench_switch_routes SWITCH_MODEL WIKITEXT_PARQUET \
  results/rtx3080/routing-storage/rank-codes-switch.csv --full-layer --tokens 2048 \
  --seeds 47 53 --bucket-list 128/0 --rank-codes escape modulo exact --staged-select
```

## 5. Tile-local permutations with run translation

A tile of `B` tokens has exactly `B*k` assignments (the final tile may be
shorter). Choose `B*k <= 256`. A byte in each original top-k slot now stores
that assignment's position in the tile's stable expert order. This is a
permutation of the consecutive integers from zero to the number of tile
assignments minus one, regardless of expert skew. Both original expert IDs
and the expert-major token list can be released after construction. FC1
temporarily expands an expert-to-token array; ordered combine decodes
directly from the byte stream. The two layers of indexing preserve the
global stable expert-major row order.

The first version uses one bitmap marking the beginning of each occupied
expert run in local ticket order and a second bitmap naming the active
experts. The packed version stores absolute bases in run order and drops
the active-expert bitmap. A third version stores the unsigned displacement
`d = global_start - local_start` for each occupied run. Every assignment
in that run translates as `global_row = ticket + d`. A 32-bit word covers
24 tickets with 24 run-start bits and an 8-bit prefix, making lookup one
header load, one population count and one displacement load. The
two-launch builder sorts each tile independently to write the byte
permutation. It packs temporary inclusive endpoints in the eventual
displacement tensor, scans the counts and overwrites that tensor in place
with the displacements.

[Barbay and Navarro](https://arxiv.org/abs/1108.4408) developed compressed
permutations using run-start bitmaps and studied both permutation
directions. The MoE-specific construction here uses the fixed top-k bound
for independent byte permutations and exploits unit-stride expert runs to
make GPU lookup an indexed translation. The antecedent applies to the
general principle of representing a permutation by runs.

Initial 32-ticket-word prototypes, with 2,048 tokens, 128 experts and
top-2, gave the following matched medians.

| Format | Resident bytes | Prep peak (B) | Prepare (µs) | Gather-map pass (µs) | Rank pass (µs) |
|---|---:|---:|---:|---:|---:|
| Mixed arrays from a bitmap | 16,896 | 66,048 | 19.54 | 1.60 | 1.28 |
| Bidirectional bitmap and UInt8 IDs | 53,760 | 49,664 | 14.40 | 3.46 | 1.58 |
| List plus modulo rank code | 12,800 | 12,800 | 18.54 | 2.72 | 2.77 |
| 128-token permutation, two masks | 9,472 | 11,776 | 19.55 | 2.03 | 1.94 |
| 128-token permutation, bases in run order | 9,216 | 13,312 | 23.90 | 1.68 | 1.60 |

The gather-map pass for permutations scatters all tokens into expert-major
order. It is measured against the full expert-major map read for other
formats. All 32 synthetic routes reconstructed both mappings exactly. On
the actual Switch layer, the 256-token packed version used 2,944 resident
bytes and 4,096 preparation-peak bytes. Its final outputs were bitwise
equal in both windows and both timing seeds.

A changing-input graph test also checked all three versions. It replays
uniform routing and routes where every token selects the same experts,
with a partially filled tile, 61 experts (including a partial expert
word), and exactly 65,536 assignments. All 27 graph replays reproduced
both mappings and the expert end offsets exactly.

### Two-launch builder and direct displacement lookup

In a new matched sweep at 2,048 tokens, 128 experts and top-2, the
128-token displacement variant retained 9,408 B and peaked at 9,728 B
during construction. The original mixed-array builder from a bitmap
retained 16,896 B and peaked at 66,048 B. Preparation took 6.03 versus
6.65 µs, the gather-map pass 1.58 versus 1.47 µs, and rank 1.50 versus
1.18 µs. The bidirectional bitmap with UInt8 IDs took 53,760 B resident
and 49,664 B preparation peak, with times of 4.88, 3.18 and 1.47 µs,
respectively. Against the earlier three-launch packed variant at the
same tile size, the two-launch path improved preparation in 16 of 16
cases and cut its paired median preparation latency by 16.2%.
Every mapping comparison in the new sweep was exact.

On the real Switch layer, 256-token displacement tiles retained
**3,040 B** and peaked at **3,584 B** in preparation. This is 63.5%
and 82.9% below the corresponding bitmap-built mixed-array numbers.
The four paired total-layer measurements gave a **0.76% higher**
median latency than bitmap-built mixed arrays and a **0.55% higher**
median than the bidirectional bitmap. Timing varied substantially
within this run. These near ties support the storage result and do
not establish a layer speedup. All eight full outputs for the two
displacement tile sizes matched bitwise. The largest activation
buffers dominate the layer peak, even with compact routing.

```sh
python -m experiments.compact_moe_route.bench_routing_storage \
  results/rtx3080/routing-storage/ticket-direct-synthetic.csv --tokens 513 2048 \
  --experts 64 128 --top-k 2 4 --seeds 47 53 --sample-words 8 --bucket-list 128/0 \
  --rank-codes modulo exact --ticket-tiles 64 128 --batched-timing --materialized-bitmap
python -m experiments.compact_moe_route.bench_switch_routes SWITCH_MODEL WIKITEXT_PARQUET \
  results/rtx3080/routing-storage/ticket-direct-switch.csv --full-layer --tokens 2048 \
  --seeds 47 53 --bucket-list 128/0 --rank-codes modulo --ticket-tiles 128 256 --staged-select
```

### Match full-layer timing with in-graph events

An independent replay records the timing events and eight layer
invocations inside each graph. The Switch replay uses two text windows
and three timing seeds. The Granite replay uses two windows and three
loaded layers at each size. Codes, route sizes and output checks are
identical in scope to the earlier layer tests.

| Workload | Variant | Resident bytes | Prep peak | Paired total vs bitmap-built mixed arrays | Paired total vs same-schedule bitmap |
|---|---|---:|---:|---:|---:|
| Switch at 2,048 tokens, top-1 | Direct, 256-token tiles | 3,040 | 3,584 | +1.42% | +1.28% |
| Granite at 512 tokens, top-8 | Direct, 32-token tiles | 5,952 | 6,656 | +0.38% | −0.41% |
| Granite at 2,048 tokens, top-8 | Direct, 32-token tiles | 23,424 | 24,064 | +0.65% | +1.45% |

All full-layer ticket outputs in this repeat were bitwise exact. The
dense Granite comparison includes a genuine UInt8 expert-ID tensor for
the bitmap. At 2,048 tokens the 8-word sampled bitmap plus IDs uses
25,216 resident bytes and has a 9,216 B preparation peak. The small
persistent-byte gain for the direct ticket format in this dense case
comes with higher preparation peak and similar end-to-end time.

```sh
python -m experiments.compact_moe_route.bench_switch_routes SWITCH_MODEL WIKITEXT_PARQUET \
  results/rtx3080/routing-storage/ticket-switch-batched.csv --full-layer --tokens 2048 \
  --seeds 47 53 71 --ticket-tiles 128 256 --batched-timing
python -m experiments.compact_moe_route.bench_bitmap GRANITE_MODEL WIKITEXT_PARQUET \
  results/rtx3080/routing-storage/ticket-granite-batched.csv --sizes 512 2048 \
  --sample-words 8 --ticket-tiles 32 --batched-timing
```

### More experts and a public Qwen3.6 trace

The displacement variant supports up to 1,024 experts when the
expert/tile grid fits the scan. Its one-byte local permutation is
independent of total expert count. The displacement stride is
`min(experts, tile_tokens * top_k)`, an upper bound on occupied runs.
When this stride is smaller than the expert count, the implementation
uses a separate dense construction grid and charges it to peak
preparation. The ordinary bitmap comparison is included only where
its word scan fits. External expert IDs use actual UInt8 through 256
experts and UInt16 above 256.

For a held-out route-pattern test, a public
[Qwen3.6-35B-A3B-4bit trace](https://gist.github.com/mabaeyens/de8314ba6d90e50ce46d5dd328682e4a)
provides 13,203 recorded decode rows for 40 MoE layers, with 256 experts
and top-8. We use layers 0, 19 and 39 and windows starting at offsets
64 and 2,112 in each of the three topics. Contiguous decode records
are batched for metadata replay. The benchmark times no expert
projections and measures no model-level decode throughput.
The raw trace is read locally. Its SHA-256 is recorded in each result.

| Qwen trace, 2,048 rows | Resident bytes | Prep peak (B) | Prepare (µs) | Gather map (µs) | Rank (µs) |
|---|---:|---:|---:|---:|---:|
| Mixed arrays from bitmap | 66,560 | 164,864 | 15.81 | 3.25 | 1.81 |
| Bidirectional bitmap | 115,712 | 99,328 | 12.48 | 15.82 | 2.54 |
| 8-word sampled bitmap | 87,040 | 70,656 | 14.96 | 14.96 | 3.34 |
| 32-token displacement tiles | 52,992 | 53,248 | 36.19 | 2.83 | 2.34 |

All 54 real trace cases reconstruct both mappings exactly. At 2,048
rows, the displacement path improves gather and rank in all 18 paired
comparisons with the ordinary bitmap. Against bitmap-built mixed
arrays, resident bytes fall by 20.4% and preparation peak by 67.7%.
The direct layout is slower to build in every paired comparison at
this size, and its rank pass trails the explicit mixed arrays.
For 2,048 synthetic tokens with 1,024 experts and top-2, the 128-token
permutation uses 17,088 resident bytes and a 50,176 B preparation peak,
versus 20,480 and 98,304 B for stable-sort mixed arrays.

```sh
python -m experiments.compact_moe_route.bench_qwen_trace QWEN_JSONL \
  results/rtx3080/routing-storage/ticket-qwen36-trace.csv
python -m experiments.compact_moe_route.bench_routing_storage \
  results/rtx3080/routing-storage/ticket-wide-synthetic.csv --tokens 512 1024 2048 \
  --experts 256 512 1024 --top-k 2 8 --seeds 47 53 --sample-words 8 \
  --ticket-tiles 32 128 --batched-timing --materialized-bitmap
```

### Parallel construction scan

CUDA activity measurements on a 2,048-row Qwen window put the original
one-CTA interval scan at 17.9 µs and tile encoding at 4.3 µs. The new
builder splits the expert-major interval scan into blocks. One pass
computes block totals, and the next evaluates each local prefix plus the
sum of prior block totals. It emits the same resident displacement
format. The plain parallel variant keeps an independent interval buffer.
A compact variant uses an auxiliary expert-presence rank directory to
locate each interval at its final packed address. It overwrites each
interval in place under exclusive ownership of its expert/tile pair.

With 256 intervals per chunk, the plain parallel builder reduced
prepare time by 67.5% paired median versus the single-CTA builder on
the 18 matched Qwen traces of 2,048 rows (18 of 18 faster). It was
also 25.4% faster than bitmap-built mixed arrays and 6.1% faster than
the ordinary bitmap on paired medians. It retains 52,992 B with an
86,528 B preparation peak. At 128 Qwen rows the extra launch is
slower than the single-CTA builder. The lookup kernels read exactly
the same layout for both builders. All 54 cases reproduced both
index mappings exactly.

```sh
python -m experiments.compact_moe_route.bench_qwen_trace QWEN_JSONL \
  results/rtx3080/routing-storage/ticket-qwen36-scan.csv --ticket-scan-blocks 128 256 512
```

### Parallel scan with packed, in-place interval storage

The compact scanner materializes only one temporary presence header per 24
experts per token tile. The header locates the unique interval written by
each occupied expert/tile pair. Both passes read that location, and the
second pass overwrites the interval with its displacement. The active
header is released after construction. Different scan chunks own disjoint
interval slots, including under replay with changed routed experts.

On the same Qwen trace windows with 2,048 rows, the 256-interval compact
scan retains **52,992 B** and reaches **56,832 B** at its preparation peak.
Compared with the plain parallel scanner it saves 34.3% of that peak with
18.4% longer construction on paired medians. Its matched comparison with
the **8-word sampled bitmap** is **39.1% less resident storage, 19.6% less
preparation peak, 7.9% faster preparation, 81.7% faster gather-map
reconstruction and 29.9% faster rank**. It wins preparation in 17 of 18
pairs, and both lookup passes in all 18. The ordinary bitmap still builds
faster in 17 of 18 pairs and the explicit mixed arrays still answer rank
faster in all 18. The compact scan also trails the bitmap formats in
preparation on the 128- and 512-row Qwen cases.
Every mapping comparison was exact. These are replayed metadata
operations, with no expert GEMMs in the Qwen trace experiment.

```sh
python -m experiments.compact_moe_route.bench_qwen_trace QWEN_JSONL \
  results/rtx3080/routing-storage/ticket-qwen36-compact-scan.csv \
  --ticket-scan-blocks 256 --ticket-compact-scans 128 256 512
```

### Stronger bitmap builder and longer traces

The bitmap now has its own chunked population-count scan. Both bitmap
representations and the materializing mixed-array preparation use the
new builder when requested. This tests whether the earlier construction
advantage came from the format or from comparing scan implementations.

| Qwen trace, 4,096 rows | Resident bytes | Prep peak (B) | Prepare (µs) | Gather map (µs) | Rank (µs) |
|---|---:|---:|---:|---:|---:|
| Mixed arrays from parallel bitmap | 132,096 | 329,216 | 11.23 | 3.10 | 1.44 |
| Parallel bidirectional bitmap | 230,400 | 198,144 | 7.36 | 19.74 | 2.43 |
| Parallel 8-word sampled bitmap | 173,056 | 140,800 | 7.68 | 18.37 | 3.49 |
| 32-token displacement tiles, compact scan | 104,960 | 111,104 | 13.60 | 2.91 | 1.98 |

At 4,096 rows, the route format reduces resident bytes by 39.3% against
the parallel sampled bitmap. The paired lookup medians improve by 84.6%
for the full gather-map pass and 39.2% for rank. The compact scan takes
79.3% longer to prepare. At 2,048 rows it also prepares more slowly than
the parallel sampled bitmap. The earlier preparation lead over the
original single-CTA sampled bitmap therefore depends on the builder.
Against bitmap-built mixed arrays, the 4,096-row format gains 20.5% in
resident bytes and 66.3% in preparation peak, while rank takes 35.7%
longer. All 27 Qwen window/layer comparisons matched both mappings.

A synthetic long sweep covers up to 8,192 tokens and 512 experts.
That recorded sweep promotes ticket displacements to 32 bits at the
65,536-assignment boundary. The follow-on variant tightens this to
65,537 because every valid displacement is at most the last row,
whereas the bitmap's prefix directory also stores empty words.

```sh
python -m experiments.compact_moe_route.bench_qwen_trace QWEN_JSONL \
  results/rtx3080/routing-storage/ticket-qwen36-long.csv --tokens 512 2048 4096 \
  --layers 0 19 39 --offsets 64 --bitmap-scan-block 256 \
  --ticket-scan-blocks 256 --ticket-compact-scans 256
python -m experiments.compact_moe_route.bench_routing_storage \
  results/rtx3080/routing-storage/ticket-long-synthetic.csv --tokens 4096 8192 \
  --experts 128 256 512 --top-k 8 --seeds 47 53 --sample-words 8 --ticket-tiles 32 \
  --bitmap-scan-block 256 --ticket-scan-blocks 256 --ticket-compact-scans 256 \
  --batched-timing --materialized-bitmap
```

### Keep 16-bit displacements above 65,536 assignments

Within a token tile, displacements are nondecreasing in occupied expert
run order. The jump between two global expert runs is at least the
length of the earlier local run. For each high-16-bit band, the builder
can store its first run and keep only the low 16 bits per displacement.
The query restores the high band by comparing the current run with
the per-tile cutoffs. This variant uses integer atomic minima in the
parallel scan and reserves one 32-bit cutoff per band and tile.

On 8,192 synthetic tokens, 256 experts and top-16, the narrow format
uses 418,816 resident bytes versus 678,912 for the full-width
displacements, a 38.3% reduction. Preparation peak drops from 703,488
to 443,392 B. Prepare time changes from 24.08 to 25.41 µs and rank
from 3.02 to 3.10 µs. The strongest sampled bitmap in that sweep uses
427,008 resident bytes and a 296,960 B preparation peak. Its builder
is faster and its gather-map and rank passes take 11.89 and 7.73 µs.
The all-width boundary and a three-band case at 262,144 assignments
also passed changing-input graph replay with both uniform and
maximally concentrated routing.

```sh
python -m experiments.compact_moe_route.bench_routing_storage \
  results/rtx3080/routing-storage/ticket-narrow-synthetic.csv --tokens 8192 \
  --experts 128 256 --top-k 8 16 --seeds 47 53 --sample-words 8 --ticket-tiles 16 32 \
  --bitmap-scan-block 256 --ticket-compact-scans 256 --ticket-narrow-scans 256 \
  --batched-timing --materialized-bitmap
```

### Real route batches above the 16-bit row boundary

Equal windows from the three Qwen topics are concatenated into a synthetic
batch of recorded decode rows. This preserves the recorded decisions
inside each window and supplies 9,216 or 12,288 rows from one layer.
It does not replay a full model batch.

A second way to construct high-bit cutoffs uses the first expert that owns a
global row in each high band. Within a tile, the experts before that
expert contribute an initial contiguous span of local tickets. A
temporary expert-presence directory identifies the span, and the low
bits of the owner's displacement plus its global expert start recover
the remaining portion. This produces one UInt16 **ticket** cutoff per
band and tile without atomic updates. An exact decoder compares the
ticket against those cutoffs. The changing-input graph check includes
a 256-active-run tile where a threshold expert is absent and a 262,144-
assignment case with three cutoffs.

| Qwen trace, 12,288 rows | Resident bytes | Prep peak (B) | Prepare (µs) | Gather map (µs) | Rank (µs) |
|---|---:|---:|---:|---:|---:|
| Mixed arrays from parallel bitmap | 590,848 | 1,378,816 | 14.61 | 3.70 | 1.65 |
| Parallel sampled bitmap | 541,696 | 444,928 | 9.26 | 37.50 | 5.87 |
| Full-width displacements | 509,440 | 527,872 | 19.18 | 4.21 | 2.62 |
| Narrow displacements, atomic run cutoffs | 314,368 | 332,800 | 19.94 | 4.19 | 2.67 |
| Narrow displacements, derived ticket cutoffs | 313,600 | 332,288 | 23.09 | 4.40 | 2.70 |

The derived cutoff saves 768 additional bytes and takes 15.3% longer
to prepare than the atomic variant on paired medians. The synthetic
three-band cases retain the same ranking, so the atomic construction
remains the faster option. The main result is the common low-width
layout. On this real trace, the atomic variant uses 42.0% fewer
resident bytes and 25.2% less preparation peak than the parallel
sampled bitmap, with faster gather and rank passes and slower
construction. All actual and synthetic mapping comparisons matched.

```sh
python -m experiments.compact_moe_route.bench_qwen_trace QWEN_JSONL \
  results/rtx3080/routing-storage/ticket-qwen36-aggregated.csv --tokens 3072 4096 \
  --layers 0 19 39 --offsets 64 256 --combine-topics --bitmap-scan-block 256 \
  --ticket-scan-blocks 256 --ticket-compact-scans 256 \
  --ticket-narrow-scans 256 --ticket-cutoff-scans 256
python -m experiments.compact_moe_route.bench_routing_storage \
  results/rtx3080/routing-storage/ticket-cutoff-synthetic.csv --tokens 8192 \
  --experts 64 128 256 --top-k 16 32 --seeds 47 53 --sample-words 8 --ticket-tiles 8 16 \
  --bitmap-scan-block 256 --ticket-compact-scans 256 --ticket-narrow-scans 256 \
  --ticket-cutoff-scans 256 --batched-timing --materialized-bitmap
```

### Compare tile-major FC2 output with direct rank lookup

The FC1 gather and FC2 destination map are expanded together from the
byte permutation. FC1 retains the same grouped schedule. FC2 writes
to tile-local expert order, then combine addresses each row directly as
`tile_base + code`. The route directory may be released after the
two temporary maps are constructed. This tests whether the remaining
combine lookup justifies changing output placement.

| Workload | Paired combine change vs direct ticket rank | Paired layer change |
|---|---:|---:|
| Switch, 2,048 tokens, top-1 | −7.34% | −0.96% |
| Granite, 512 tokens, top-8 | −2.87% | +0.06% |
| Granite, 2,048 tokens, top-8 | −2.30% | +0.32% |

The combine timing improved in all 18 paired cases, and every
full-layer result matched bitwise. The extra placement work absorbed
the gain at layer level. This variant also increases the measured
full-layer peak by 0.05–0.12% relative to its direct ticket controls
due to the larger pair of temporary maps. It gives no consistent
layer-level win over direct ticket rank or the fastest explicit
mixed-array baseline.

```sh
python -m experiments.compact_moe_route.bench_switch_routes SWITCH_MODEL WIKITEXT_PARQUET \
  results/rtx3080/routing-storage/ticket-output-switch.csv --full-layer --tokens 2048 \
  --seeds 47 53 71 --ticket-tiles 256 --ticket-output --batched-timing
python -m experiments.compact_moe_route.bench_bitmap GRANITE_MODEL WIKITEXT_PARQUET \
  results/rtx3080/routing-storage/ticket-output-granite.csv --sizes 512 2048 \
  --sample-words 8 --ticket-tiles 32 --ticket-output --batched-timing
```

## 6. Match the lifetime of the strongest explicit baselines

An explicit route can retain only its inverse permutation and scatter
the FC1 token map once before the projection. We test this control
with both stable sorting and bitmap construction. The stronger
bit-packed inverse retains exactly `ceil(log2(T*k))` bits per entry,
plus the usual expert ends. It is written word-wise from the parallel
bitmap without a full inverse temporary. FC1 scatters the token map
and combine reads each row directly from the packed integer stream.
Fixed-width [binary integer packing](https://arxiv.org/abs/1209.2137)
is established prior work.

| Workload | Tile permutation resident bytes | Direct inverse resident bytes | Bit-packed inverse resident bytes |
|---|---:|---:|---:|
| Switch, 2,048 tokens, top-1 | 3,040 | 4,224 | 2,944 |
| Qwen, 2,048 recorded rows, top-8 | 52,992 | 33,792 | 29,696 |
| Qwen, 4,096 recorded rows, top-8 | 104,960 | 66,560 | 62,464 |
| Qwen, 12,288 aggregated rows, top-8 | 314,368 | 394,240 | 209,920 |

At 12,288 Qwen rows, the packed inverse uses 209,920 resident bytes
and a 996,352 B preparation peak. The narrow tile permutation uses
314,368 and 332,800 B. In the matched replay it prepares in 20.51 µs
versus 12.67 µs for the packed inverse, and the two lookup passes
are also slower. The tile permutation's measured advantage at
these high expert counts is its lower **preparation peak**, not
resident bytes. Switch's layer outputs matched bitwise in all six
paired comparisons for the two inverse-only methods and the bit-packed
variant. Its tile format retains a much lower preparation peak
(3,584 B compared with 15,872 B for the bit-packed inverse).

```sh
python -m experiments.compact_moe_route.bench_qwen_trace QWEN_JSONL \
  results/rtx3080/routing-storage/bitpacked-qwen36.csv --tokens 2048 4096 \
  --layers 0 19 39 --offsets 64 --bitmap-scan-block 256 \
  --ticket-compact-scans 256 --inverse-only --packed-inverse
python -m experiments.compact_moe_route.bench_qwen_trace QWEN_JSONL \
  results/rtx3080/routing-storage/bitpacked-qwen36-aggregated.csv --tokens 4096 \
  --layers 0 19 39 --offsets 64 256 --combine-topics --bitmap-scan-block 256 \
  --ticket-compact-scans 256 --ticket-narrow-scans 256 --inverse-only --packed-inverse
python -m experiments.compact_moe_route.bench_switch_routes SWITCH_MODEL WIKITEXT_PARQUET \
  results/rtx3080/routing-storage/bitpacked-switch.csv --full-layer --tokens 2048 \
  --seeds 47 53 71 --ticket-tiles 256 --batched-timing --inverse-only --packed-inverse
```

The `inverse-*.csv` repeat uses the same flags with `--packed-inverse`
omitted, plus a 512-row case in the per-topic Qwen sweep.

### Byte run ends for few-expert models

When a tile has at most 16 experts, the code can store one inclusive
ticket end per possible run. The decoder counts ends smaller than the
ticket with four unsigned byte comparisons per 32-bit word. An unused
byte decodes as 255 and cannot be counted by the strict comparison.
With eight experts and 256 tile assignments, this uses 8 bytes of
run markers versus 44 bytes for the 24-ticket bitmap headers.

The first routed MLP in [JetMoE-8B](https://arxiv.org/abs/2404.07413)
has eight experts and native top-2 routing. We fetch its pinned
embedding and first-layer weights, capture the first expert router
on two text windows, and replay the routed BF16 expert computation
with the actual first-layer expert weights. The final model bias
is outside the routed calculation. Every ticket and inverse replay
matches the explicit baseline bitwise.

| JetMoE, 2,048 tokens | Resident bytes | Prep peak (B) | Prepare (µs) | Combine (µs) | Layer (µs) |
|---|---:|---:|---:|---:|---:|
| Bidirectional bitmap | 7,200 | 3,584 | 2.94 | 39.35 | 5,572 |
| Sampled bitmap | 6,304 | 3,072 | 3.07 | 39.30 | 5,575 |
| Inverse only, constructed from bitmap | 8,224 | 11,776 | 4.48 | 39.04 | 5,572 |
| Bit-packed inverse | 6,176 | 9,728 | 4.54 | 39.10 | 5,560 |
| 128-token permutations, bitmap headers | 5,088 | 6,144 | 4.02 | 39.74 | 5,556 |
| **128-token permutations, byte run ends** | **4,512** | **5,632** | **3.90** | **39.49** | **5,561** |

The byte-end variant improves on the bit-packed inverse by 26.9% in
resident bytes, 42.1% in preparation peak and 15.0% in paired median
preparation time, with four wins for each metric. The paired median
layer change is −0.11% with two wins and two losses. At 512 tokens it
still retains 12.2% fewer bytes than bit-packed inverse, while the
layer is 2.2% slower. Both bitmap builders have a lower construction
peak and faster preparation. These results establish a few-expert
storage regime even after matching the lifetime of the explicit
baseline. The high-expert Qwen regime still favors the packed inverse
for persistent size.

```sh
python -m experiments.compact_moe_route.bench_jetmoe JETMOE_PREFIX WIKITEXT_PARQUET \
  results/rtx3080/routing-storage/ticket-jetmoe.csv --download-prefix \
  --sizes 512 2048 --seeds 47 53
```

### Packed inverse construction without a dense bitmap

The packed inverse above allocates a dense expert-by-token bitmap
and a temporary scan before writing the inverse. A stronger builder
keeps one expert histogram per window of 2, 4 or 8 consecutive
tiles and scans each expert's histogram in place. One CTA per tile
then recounts the earlier assignments in its own window. A local
stable sort supplies within-tile rank, and a sort back to slot order
lets each CTA write its own packed words directly. No dense bitmap
or full inverse array is allocated. The resident format and consumers
are shared with the previous packed inverse.

| Qwen recorded rows | Builder | Resident (B) | Prepare peak (B) | Prepare (µs) | FC1 map (µs) | Combine map (µs) |
|---:|---|---:|---:|---:|---:|---:|
| 2,048 | Bitmap to packed inverse | 29,696 | 128,000 | 7.05 | 1.70 | 1.25 |
| 2,048 | 8-tile windows to packed inverse | 29,696 | 34,816 | 7.87 | 1.73 | 1.26 |
| 2,048 | Tile permutation | 52,992 | 56,832 | 8.78 | 2.02 | 1.65 |
| 4,096 | Bitmap to packed inverse | 62,464 | 259,072 | 8.35 | 2.01 | 1.36 |
| 4,096 | 8-tile windows to packed inverse | 62,464 | 71,680 | 8.86 | 1.98 | 1.33 |
| 4,096 | Tile permutation | 104,960 | 111,104 | 11.04 | 2.38 | 1.78 |
| 12,288 aggregated | Bitmap to packed inverse | 209,920 | 996,352 | 12.54 | 3.69 | 1.64 |
| 12,288 aggregated | 8-tile windows to packed inverse | 209,920 | 235,520 | 12.82 | 3.74 | 1.63 |
| 12,288 aggregated | Narrow tile permutation | 314,368 | 332,800 | 19.70 | 4.20 | 2.69 |

Both map directions agreed exactly in all 24 trace cases for each
builder. The 8-tile builder eliminates the earlier preparation-peak
advantage of tile permutations across all three Qwen sizes. At
12,288 rows it uses 76.4% less preparation peak than the bitmap-based
packer and 29.2% less than the narrow tile permutation. The
parallel sampled bitmap still prepares fastest (9.26 µs at
12,288 rows). These runs time routing only.

```sh
python -m experiments.compact_moe_route.bench_qwen_trace QWEN_JSONL \
  results/rtx3080/routing-storage/windowed-qwen36.csv --tokens 2048 4096 \
  --layers 0 19 39 --offsets 64 --bitmap-scan-block 256 \
  --ticket-compact-scans 256 --inverse-only --packed-inverse --windowed-inverse 2 4 8
python -m experiments.compact_moe_route.bench_qwen_trace QWEN_JSONL \
  results/rtx3080/routing-storage/windowed-qwen36-aggregated.csv --tokens 4096 \
  --layers 0 19 39 --offsets 64 256 --combine-topics --bitmap-scan-block 256 \
  --ticket-compact-scans 256 --ticket-narrow-scans 256 --inverse-only --packed-inverse \
  --windowed-inverse 2 4 8
```

### Bit-sliced alphabet rank for JetMoE

A stronger small-alphabet control packs the slot-ordered expert IDs
as bit planes. A 64-assignment group for eight experts has three
64-bit planes and eight 16-bit checkpoints. To find a slot's stable
row, read its expert from the same planes, intersect the planes with
that expert's bit pattern, and count matching positions before the
slot. The checkpoint already includes the expert's global start.
We scatter the FC1 gather map in one pass and decode the same
representation directly in combine. This uses the established
bit-sliced rank and checkpoint scheme from the
[AWFM-index](https://doi.org/10.1186/s13015-021-00204-6) as a
baseline. [NVBIO](https://nvlabs.github.io/nvbio/fmindex_page.html)
also provides GPU alphabet rank over packed symbols.

| JetMoE, 2,048 tokens | Resident (B) | Prepare peak (B) | Prepare (µs) | Combine (µs) | Layer (µs) |
|---|---:|---:|---:|---:|---:|
| Sampled bitmap | 6,304 | 3,072 | 3.07 | 39.10 | 5,569 |
| Bitmap to packed inverse | 6,176 | 9,728 | 4.54 | 39.10 | 5,588 |
| 8-tile windows to packed inverse | 6,176 | 7,680 | 7.49 | 38.98 | 5,595 |
| Tile permutation with byte ends | 4,512 | 5,632 | 3.97 | 39.36 | 5,597 |
| 32-assignment bit planes | 3,616 | 4,096 | 3.45 | 39.30 | 5,576 |
| 64-assignment bit planes | 2,592 | 3,072 | 3.39 | 39.42 | 5,590 |

With 64-assignment groups, this baseline uses 42.6% fewer resident
bytes than byte-end tile permutations at 2,048 tokens and 41.7%
fewer at 512 tokens. All FC1, expert, combine and full-layer outputs
are bitwise equal. The layer times remain close at 2,048 tokens.
The earlier low-expert storage lead was specific to the inverse
baseline.

```sh
python -m experiments.compact_moe_route.bench_jetmoe JETMOE_PREFIX WIKITEXT_PARQUET \
  results/rtx3080/routing-storage/planes-jetmoe.csv --sizes 512 2048 --seeds 47 53 \
  --plane-groups 32 64 --windowed-inverse 4 8
```

## 7. Recover the upper bits of stable rows from token cutoffs

A different slot-ordered format stores each expert ID together with
only the bottom `r` bits of the slot's global expert-major row. It
records one token cutoff at each positive multiple of `2^r` in
global row order, indexed directly by that multiple. Within each
expert the stable rows follow increasing token order, so the
expert's existing output interval gives the relevant slice of the
cutoff array. Counting the cutoffs at or before the queried token
recovers the upper bits. Top-k supplies distinct experts per token,
so two rows for one expert cannot tie on token ID. The builder
writes a cutoff alongside the packed code whenever it computes a
row on a sampling boundary. There is no extra packing pass or
persistent scan for the basic variant.

For example, take four top-2 tokens with expert IDs
`[2,0], [1,0], [2,1], [1,2]`. Expert 1 occupies stable rows
2–4, at tokens 1–3. With two low bits, the sole boundary is row 4,
which stores token 3. At token 2 the code for expert 1 has low
bits 3. Token 2 precedes the boundary, yielding row 3. At token 3
the code has low bits 0 and the boundary is reached, yielding row 4.
With `N=T*k` and 16-bit token IDs, the bytes are
`4E + 4*ceil(N*(max(1,ceil(log2(E)))+r)/32)
+ 2*floor((N-1)/2^r)`. The optional directory adds two-byte
quotient checkpoints at group starts to narrow the search.

Succinct sequence [rank/select and predecessor indexes](https://arxiv.org/abs/1111.2621)
provide relevant prior art. [Quasi-Succinct Indices](https://arxiv.org/abs/1206.4300)
describes splitting monotone values and sampling for efficient seeks.
The MoE-specific design here uses local monotonicity inside the
existing expert intervals to share one array sampled at **global row**
boundaries. The codes stay in the original router slot order and the
same exact row decoder serves both consumers. Novelty beyond this
specific construction requires additional prior-art comparison.

| Qwen recorded rows | Format | Resident (B) | Prepare peak (B) | Prepare (µs) | FC1 map (µs) | Combine map (µs) |
|---:|---|---:|---:|---:|---:|---:|
| 2,048 | Windowed packed inverse | 29,696 | 34,816 | 7.68 | 1.57 | 1.24 |
| 2,048 | Cutoffs, 4 low bits | 27,646 | 32,768 | 7.81 | 3.55 | 3.39 |
| 4,096 | Windowed packed inverse | 62,464 | 71,680 | 8.35 | 1.98 | 1.28 |
| 4,096 | Cutoffs, 4 low bits | 54,270 | 63,488 | 8.51 | 4.13 | 3.65 |
| 12,288 aggregated | Windowed packed inverse | 209,920 | 235,520 | 12.70 | 3.66 | 1.60 |
| 12,288 aggregated | Cutoffs, 4 low bits | 160,766 | 186,368 | 12.99 | 6.69 | 4.91 |
| 12,288 aggregated | Cutoffs, 4 low bits, 256-token directory | 185,854 | 211,456 | 14.32 | 5.06 | 3.63 |

At 12,288 recorded rows, the basic variant saves 23.4% of resident
routing bytes and 20.9% of preparation peak against the windowed
packed inverse. Prepare time is similar and both lookup passes
are slower. The 256-token directory trades some space for shorter
searches. Every configuration matches the explicit maps in all 24
trace runs. An additional 144 synthetic comparisons cover tails,
one-token batches, non-power-of-two expert counts, and clustered
and uniform routing. The Qwen timings cover routing only.

```sh
python -m experiments.compact_moe_route.bench_qwen_trace QWEN_JSONL \
  results/rtx3080/routing-storage/quotient-qwen36.csv --tokens 2048 4096 \
  --layers 0 19 39 --offsets 64 --bitmap-scan-block 256 \
  --ticket-compact-scans 256 --inverse-only --packed-inverse --windowed-inverse 8 \
  --quotient-bits 3 4 5 --quotient-directory 0 1 2 4
python -m experiments.compact_moe_route.bench_qwen_trace QWEN_JSONL \
  results/rtx3080/routing-storage/quotient-qwen36-aggregated.csv --tokens 4096 \
  --layers 0 19 39 --offsets 64 256 --combine-topics --bitmap-scan-block 256 \
  --ticket-compact-scans 256 --ticket-narrow-scans 256 --inverse-only --packed-inverse \
  --windowed-inverse 8 --quotient-bits 3 4 5 --quotient-directory 0 1 2 4
```

### Full-layer check on Granite

Granite's routed MLP has 32 experts and top-8. On its actual
checkpoint activations and expert weights, the same packed code
expands the FC1 map and decodes rows inside the ordered combine
kernel. All FC1, expert, combine and total outputs match bitwise
in both corpora across layers 0, 12 and 23 at both sizes.

| Granite, 2,048 tokens | Resident (B) | Prepare peak (B) | Prepare (µs) | Combine (µs) | Layer (µs) |
|---|---:|---:|---:|---:|---:|
| Sampled bitmap | 25,216 | 9,216 | 3.58 | 58.94 | 1,023 |
| Bitmap to packed inverse | 28,800 | 41,472 | 5.24 | 56.25 | 1,051 |
| Windowed packed inverse | 28,800 | 30,208 | 8.00 | 56.00 | 1,030 |
| Cutoffs, 4 low bits | 20,606 | 22,016 | 8.13 | 59.39 | 1,041 |
| Cutoffs, 4 low bits, 512-token directory | 20,926 | 22,528 | 9.09 | 58.87 | 1,038 |

Against the windowed packed inverse, four low bits save 28.5%
of resident bytes and 27.1% of preparation peak at 2,048 tokens.
Paired median combine time rises 6.1%, with all six cases slower.
Paired layer time rises 0.7%, with one win out of six. At 512
tokens the same format uses 16.4% fewer resident bytes. The
sampled bitmap still prepares more quickly and has a lower
preparation peak at both Granite sizes.

```sh
python -m experiments.compact_moe_route.bench_bitmap GRANITE_MODEL WIKITEXT_PARQUET \
  results/rtx3080/routing-storage/quotient-granite.csv --sizes 512 2048 \
  --sample-words 8 --batched-timing --inverse-only --packed-inverse \
  --windowed-inverse 8 --quotient-bits 3 4 5 --quotient-directory 0 2
```

### Parallel comparisons near the end of a cutoff search

The same bytes support either binary search down to one answer or
a short binary search followed by simultaneous comparisons against
2–16 adjacent cutoffs. An expert can appear at most once per token,
so a token block of size `B` contains at most `ceil(B/2^r)` cutoff
crossings for one expert. When the chosen parallel width reaches
that bound, the search loop compiles away. This is a decoder
ablation with no persistent storage difference.

On six 12,288-row Qwen replays, four-way comparisons with the
256-token directory and four low bits increase paired median
FC1-map time by 9.4% and combine-map time by 18.1%. Eight-way
comparisons increase them by 24.2% and 43.9%. On Granite, both decoders use the same 512-token directory.
The parallel decoder lowers paired median combine time
by 0.3%, with no consistent full-layer improvement. Both map
directions and the full-layer outputs continue to match exactly.

```sh
python -m experiments.compact_moe_route.bench_qwen_trace QWEN_JSONL \
  results/rtx3080/routing-storage/quotient-vector-qwen36.csv --tokens 4096 \
  --layers 0 19 39 --offsets 64 256 --combine-topics --bitmap-scan-block 256 \
  --inverse-only --packed-inverse --windowed-inverse 8 --quotient-bits 4 5 \
  --quotient-directory 0 1 --quotient-leaf 0 4 8
python -m experiments.compact_moe_route.bench_bitmap GRANITE_MODEL WIKITEXT_PARQUET \
  results/rtx3080/routing-storage/quotient-vector-granite.csv --sizes 2048 \
  --sample-words 8 --batched-timing --inverse-only --packed-inverse \
  --windowed-inverse 8 --quotient-bits 4 --quotient-directory 0 2 --quotient-leaf 0 2 4
```

### Certified interpolation of the row quotient

For each expert and token group, approximate the stable row by
interpolating between its row at the start of the group and the
number of assignments in the group. The builder flags the
descriptor if any exact row lies outside the interpolation's
centered `2^r`-row interval. In a certified group, the stored
remainder picks the unique row in that interval with the
matching low bits. An uncertified group uses the existing
cutoffs, restricted to the exact row range from the descriptor.
The builder stores the base, count and flag in one 32-bit word.
Certification is rebuilt on device for each capture replay.

The [PGM-index](https://arxiv.org/abs/1910.06169) and
[RadixSpline](https://arxiv.org/abs/2004.14541) give relevant
bounded-error position predictors. The experiment here uses a
certified interval plus a per-assignment remainder to recover
a known routed row exactly. The interpolation predicts position
and the remainder resolves it without inspecting candidate rows.

| Workload | Format | Resident (B) | Certified assignments | Prepare (µs) | Combine map or kernel (µs) |
|---|---|---:|---:|---:|---:|
| Qwen, 12,288 aggregated | Windowed packed inverse | 209,920 | — | 12.74 | 1.65 |
| Qwen, 12,288 aggregated | 5 low bits, 512-token cutoff directory | 179,710 | — | 14.43 | 3.57 |
| Qwen, 12,288 aggregated | 5 low bits, 512-token forecast | 191,486 | 80.4% | 15.68 | 3.68 |
| Granite, 2,048 tokens | Windowed packed inverse | 28,800 | — | 8.06 | 56.38 |
| Granite, 2,048 tokens | 5 low bits, 512-token cutoff directory | 21,950 | — | 9.09 | 58.62 |
| Granite, 2,048 tokens | 5 low bits, 512-token forecast | 22,142 | 87.2% | 9.60 | 57.86 |

The forecast does not improve Qwen's space–lookup tradeoff
against the two-byte cutoff directory. It lowers Granite
combine time by 2.3% paired relative to the corresponding
directory, with a 5.7% increase in preparation and a 0.1%
decrease in total layer time. All six Qwen replays per variant
match both maps exactly. Both mappings and every full-layer
stage on Granite match bitwise. CUDA Graph checks with changed
IDs also pass at 1, 2,049 and 16,384 tokens, including skew
with empty experts and the last partial token group.

```sh
python -m experiments.compact_moe_route.bench_qwen_trace QWEN_JSONL \
  results/rtx3080/routing-storage/quotient-forecast-qwen36.csv --tokens 4096 \
  --layers 0 19 39 --offsets 64 256 --combine-topics --bitmap-scan-block 256 \
  --inverse-only --packed-inverse --windowed-inverse 8 --quotient-bits 4 5 \
  --quotient-directory 0 1 2 --quotient-forecast 1 2 4
python -m experiments.compact_moe_route.bench_bitmap GRANITE_MODEL WIKITEXT_PARQUET \
  results/rtx3080/routing-storage/quotient-forecast-granite.csv --sizes 2048 \
  --sample-words 8 --batched-timing --inverse-only --packed-inverse \
  --windowed-inverse 8 --quotient-bits 4 5 --quotient-directory 0 2 \
  --quotient-forecast 2 4 8
```

### Per-assignment certification and reuse of builder checkpoints

A one-bit per-assignment certificate lets each good prediction
skip the cutoff search even if another assignment to the same
expert in the group misses the interpolation bound. This
moves the certificate from the shared descriptor to the
packed stream and removes its atomic update. A relative
variant also retains the builder's existing 16-bit expert
prefix checkpoints. The decoder reads the expert start and
two checkpoints to recover the base and slope. The last group
uses the expert end as the terminal checkpoint. This removes
the separate forecast descriptor and its construction kernel.

| Workload | Format | Resident (B) | Prepare peak (B) | Prepare (µs) | Combine map or kernel (µs) |
|---|---|---:|---:|---:|---:|
| Qwen, 12,288 aggregated | Windowed packed inverse | 209,920 | 235,520 | 12.80 | 1.63 |
| Qwen, 12,288 aggregated | 5 low bits, 512-token group certificate | 191,486 | 217,088 | 15.70 | 3.62 |
| Qwen, 12,288 aggregated | 5 low bits, 512-token relative slot certificate | 191,486 | 192,512 | 13.41 | 3.33 |
| Granite, 2,048 tokens | Windowed packed inverse | 28,800 | 30,208 | 8.06 | 56.37 |
| Granite, 2,048 tokens | 4 low bits, 64-token relative slot certificate | 24,702 | 25,600 | 7.61 | 57.79 |

On Qwen the five-bit relative format certifies 94.6% of assignments
at a 512-token group, compared with 80.4% under a per-expert group
certificate of the same span. It keeps 8.8% fewer resident bytes
and 18.3% lower preparation peak than the windowed packed inverse,
with slower lookup. Granite's 64-token relative variant certifies
99.95% of assignments with four low bits. It keeps 14.2% fewer
resident bytes than the windowed packed inverse. All recorded
maps and full layers remain exact. The earlier binary-search-only
format remains smaller.

The closest additional antecedent is [LeMonHash](https://doi.org/10.4230/LIPIcs.ESA.2023.46).
It also predicts rank and resolves ambiguity with a compact
per-key correction. Its learned buckets and retrieval structure
are a relevant baseline for claims about conveying exact rank
without full position values.

```sh
python -m experiments.compact_moe_route.bench_qwen_trace QWEN_JSONL \
  results/rtx3080/routing-storage/quotient-slot-qwen36.csv --tokens 4096 \
  --layers 0 19 39 --offsets 64 256 --combine-topics --bitmap-scan-block 256 \
  --inverse-only --packed-inverse --windowed-inverse 8 --quotient-bits 4 5 \
  --quotient-directory 0 2 --quotient-forecast 2 4 --quotient-slot 2 4 --quotient-relative 8 16
python -m experiments.compact_moe_route.bench_bitmap GRANITE_MODEL WIKITEXT_PARQUET \
  results/rtx3080/routing-storage/quotient-slot-granite.csv --sizes 2048 \
  --sample-words 8 --batched-timing --inverse-only --packed-inverse \
  --windowed-inverse 8 --quotient-bits 4 5 --quotient-directory 0 2 \
  --quotient-forecast 1 2 --quotient-slot 1 2 --quotient-relative 2 4 8
```

### External controls on the same routing IDs

The official [LeMonHash](https://doi.org/10.4230/LIPIcs.ESA.2023.46)
integer implementation can encode all assignments in one monotone
minimal perfect hash. A composite key has expert as its major
coordinate and token as its minor coordinate. Its hash value is
then exactly the stable global row. We retain one byte per slot
for the original expert sequence and four bytes per expert for
GEMM ends, in addition to the index size reported by the official
library. The CPU harness checks every forward row and the entire
reverse gather map. The reported CPU timings include neither
GPU upload nor an end-to-end CPU/GPU comparison.

| Qwen recorded rows | LeMonHash linear resident (B) | LeMonHash PGM resident (B) | Cutoffs, four low bits (B) |
|---:|---:|---:|---:|
| 2,048 | 29,478 | 27,664 | 27,646 |
| 4,096 | 55,780 | 52,084 | 54,270 |
| 12,288 aggregated | 173,876 | 149,376 | 160,766 |

At 12,288 rows, the PGM implementation uses 7.1% fewer
resident bytes than the GPU cutoff format. It takes a median
4.49 ms to sort composite keys and 9.99 ms to construct the
index on the local Ryzen 5 5600. Its result establishes a
smaller published static representation for this workload.
The cutoff representation is constructed online on the GPU
and supports exact replay with changing inputs.

The native [vLLM](https://github.com/vllm-project/vllm/blob/main/docs/design/fused_moe_modular_kernel.md)
0.34.0 scatter path also matches both stable routing maps in
all 24 cases. We preallocate the scratch as vLLM does before
timing to exclude allocator overhead. The peak column charges
that entire retained workspace once. Resident bytes in the
table refer to logical route outputs; the warm workspace
retains those outputs along with reusable scratch arrays.

| Qwen, 12,288 aggregated | Logical route (B) | Prepare peak incl. preallocation (B) | GPU prepare (µs) | FC1 map (µs) | Combine map (µs) |
|---|---:|---:|---:|---:|---:|
| vLLM warm scatter | 395,272 | 3,561,991 | 38.75 | 3.65 | 1.68 |
| Windowed packed inverse | 209,920 | 235,520 | 12.74 | 3.64 | 1.65 |
| Cutoffs, four low bits | 160,766 | 186,368 | 13.01 | 6.62 | 5.09 |
| Relative slot certificates, five low bits | 191,486 | 192,512 | 13.60 | 4.72 | 3.33 |

Against this vLLM path the cutoff format uses 59.3% fewer
resident route bytes and 94.8% lower preparation peak
with its workspace included. That workspace belongs to
the shared native scatter implementation and is reusable
across layers. This is a routing comparison on RTX 3080.
The packed inverse still leads both compact cutoff
variants in the isolated lookup passes.

Use CMake 3.25 or newer, a C++20 compiler, and Boost
headers. Pin the official LeMonHash implementation and
initialize its submodules.

```sh
git clone --recurse-submodules https://github.com/ByteHamster/LeMonHash.git LEMONHASH_DIR
git -C LEMONHASH_DIR checkout 3f6f2c120c2c60fa58d6aa58cc04845a5d35c1c4
git -C LEMONHASH_DIR submodule update --init --recursive
cmake -S experiments/compact_moe_route/lemonhash_control -B /tmp/moe-lemonhash-build \
  -DLEMONHASH_SOURCE="$(realpath LEMONHASH_DIR)" -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/moe-lemonhash-build -j4
python -m experiments.compact_moe_route.bench_lemonhash QWEN_JSONL \
  /tmp/moe-lemonhash-build/moe_lemonhash results/rtx3080/routing-storage/lemonhash-qwen36.csv \
  --tokens 2048 4096 --layers 0 19 39 --offsets 64
python -m experiments.compact_moe_route.bench_lemonhash QWEN_JSONL \
  /tmp/moe-lemonhash-build/moe_lemonhash results/rtx3080/routing-storage/lemonhash-qwen36-aggregated.csv \
  --tokens 4096 --layers 0 19 39 --offsets 64 256 --combine-topics
python -m experiments.compact_moe_route.bench_qwen_trace QWEN_JSONL \
  results/rtx3080/routing-storage/native-qwen36.csv --tokens 2048 4096 \
  --layers 0 19 39 --offsets 64 --bitmap-scan-block 256 --inverse-only --packed-inverse \
  --windowed-inverse 8 --quotient-bits 4 5 --quotient-directory 0 --quotient-relative 16 --vllm-scatter
python -m experiments.compact_moe_route.bench_qwen_trace QWEN_JSONL \
  results/rtx3080/routing-storage/native-qwen36-aggregated.csv --tokens 4096 \
  --layers 0 19 39 --offsets 64 256 --combine-topics --bitmap-scan-block 256 \
  --inverse-only --packed-inverse --windowed-inverse 8 --quotient-bits 4 5 \
  --quotient-directory 0 --quotient-relative 16 --vllm-scatter
```

## 8. Discard the low bits of token cutoffs exactly

Let `Q=2^r` and `s=R mod Q` for a queried stable row `R`
at token `t`. A cutoff at stable row `jQ` has token `a_j`.
For rows within one expert, every positive row difference is
at most the token difference because each token contributes
at most one assignment to that expert.

For an earlier or current cutoff, `R >= jQ` implies
`t-a_j >= R-jQ >= s`. Hence `t-s >= a_j`. For a later
cutoff, `R < jQ` implies `a_j-t >= jQ-R >= Q-s`.
Hence `a_j >= t-s+Q`. Comparing `floor(a_j/Q)` with
`floor((t-s)/Q)` therefore gives the exact cutoff decision
using the row residue already in the slot code. A negative
query bin precedes every cutoff of the expert.

The builder can discard the bottom `r` bits of every token
cutoff with this rule. Each rounded cutoff needs only
`max(1, ceil(log2(ceil(T/Q))))` bits. Eight-bit values go
directly to bytes. Other widths use packed 32-bit words
written by masked atomic OR. The decoder computes the
adjusted query once before searching. This works with the
same range directories and optional certificates.

### Monotone cutoff encoding

At every global row boundary store
`expert * ceil(T / Q) + floor(token / Q)`. Within an expert,
two stored boundaries are at least `Q` tokens apart. Across experts,
the expert prefix puts every boundary in a distinct range. The
composite keys are strictly increasing in global row order. A query
uses the same expert prefix and replaces the token by `t - s`. If
that adjustment crosses the start of the expert's range, the key
lands at the last bin of the preceding range. It still counts every
earlier expert's boundary and excludes every boundary of this expert.
The number of keys at or below the query is the global row quotient.

The Elias–Fano representation packs the low bits and stores the high
bits in unary. It samples every 32nd zero to locate the bucket for
the query, then searches the packed lows in that bucket. Resident
bytes include those samples, the packed assignment codes, and
expert ends. The existing fixed-width form uses the same assignment
codes and ends at a given width.

The earlier Qwen timing CSVs cover 24 routing cases and report exact
FC1 and combine maps for every measured format. At 12,288 tokens,
rounding the 3-bit-residue format cuts resident bytes from 160,766
to 153,088. The earlier median isolated combine lookup changes from
5.36 to 5.90 µs. The resident result is independent of GPU load.
The timing series predates the shared GPU lock.

| Routing input | Plain cutoffs, best bytes (residue bits) | Rounded cutoffs, best bytes (residue bits) | Elias–Fano, best bytes (residue bits) |
|---|---:|---:|---:|
| Qwen, 2,048 tokens | 27,646 (3 or 4) | 25,599 (3) | 25,344 (2) |
| Qwen, 4,096 tokens | 54,270 (3 or 4) | 50,688 (3) | 49,664 (2) |
| Qwen, 12,288 tokens | 160,766 (3 or 4) | 153,088 (3) | 146,944 (2) |
| Granite, 2,048 tokens | 20,606 (3 or 4) | 18,559 (3) | 16,768 (2) |

The comparison minimizes each representation over residue widths 1
through 5. [CUDA map verification](cutoff-encoding-cuda-maps.csv)
checks 24 Qwen trace windows and six Granite checkpoint cases on RTX
3080. All three formats reproduce both maps and the expert ends at
every tested width. The CPU byte accounting matches the CUDA tensor
allocations in all 450 comparisons. On aggregated Qwen, Elias–Fano saves 4.0% against the
best rounded format. The previously reported LeMonHash PGM index
occupies 149,376 B on the same aggregate, 1.6% more. On Granite,
Elias–Fano saves 9.7% against the best rounded format.

Run the CPU reference and untimed CUDA map verification with the
pinned Qwen trace and Granite checkpoint and corpus used above.

```sh
flock -x /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.check_cutoffs \
  QWEN_JSONL --granite GRANITE_MODEL WIKITEXT_PARQUET --cuda
```

Omit `--cuda` for a CPU reference run. CPU inference and CUDA
inference can produce different Granite expert selections. The
reference checks each capture against the stable order of its own
expert IDs. New preparation and lookup timings require a quiet
GPU and use `--rounded-cutoffs --ef-cutoffs` on the benchmark
entry points.

### Elias–Fano directory sampling

The CPU reference can count the 32-bit high-stream words a query
would read before reaching its zero delimiter. These counts include
the initial word and exclude the directory entry and the subsequent
search of low bits. Add `--bucket-stats` to the reference command to
recompute the sweeps. The following results use the two-bit residue
and report the median of per-case mean reads and the maximum across
all queries. Granite inputs were captured with CPU inference.

| Input | Zero sample interval | Mean reads | Max reads | Directory bytes |
|---|---:|---:|---:|---:|
| Qwen, 12,288 tokens | 32 | 2.99 | 22 | 1,536 |
| | 16 | 2.08 | 12 | 3,072 |
| | 8 | 1.58 | 7 | 6,144 |
| Granite, 2,048 tokens | 32 | 2.21 | 6 | 256 |
| | 16 | 1.59 | 4 | 512 |
| | 8 | 1.30 | 3 | 1,024 |

Sampling every 16 zeros would put Qwen at 148,480 resident bytes,
still below its 153,088-byte rounded format. Sampling every 8
would use 151,552 bytes. The Granite buckets reached by queries
hold at most four lows. Aggregated Qwen reaches buckets with up
to 29 lows, and in its most skewed case only 44.1% of queries have
four or fewer lows. This supports evaluating directory density
and the small-bucket search separately on GPU. The sweep models
word reads and storage and contains no measured CUDA timings.

[Per-case sampling sweep](cutoff-ef-sampling-cpu.csv)

The CUDA builder and both lookup paths now accept intervals 8, 16,
and 32. Benchmark commands take `--ef-cutoffs 8` or
`--ef-cutoffs 16`; `--ef-cutoffs` alone retains interval 32.
Add `--ef-intervals 32 16 8` to the CUDA verification command
to check all three. The byte columns in that command continue
to report the interval-32 baseline; `--bucket-stats` adds the
directory sizes at the other intervals.

Untimed RTX 3080 checks covered all six aggregated Qwen cases
and six Granite CPU-captured routing cases at residue widths
2 and 3. All intervals reproduced both maps and the expert
ends, with measured tensor sizes matching CPU byte accounting.
The fused parallel-ranks combine also matched an exact
reference at width 2, using one routing case from each model
with synthetic expert outputs and equal routing weights.

For Elias–Fano low widths 1 and 2, a bucket can contain at most
two or four entries respectively because the composite keys are
strictly increasing. The decoder loads the contiguous packed span
once, with a second 32-bit word only if the span crosses a word
boundary, then counts the in-range lows at or below the query
in parallel. This removes the per-bucket binary search for those
widths and leaves storage unchanged. Larger widths still use the
binary search. With a two-bit residue, each of the six Granite
CPU captures exercised empty buckets and spans that crossed a
32-bit word boundary.

Untimed RTX 3080 checks matched the stable maps, expert ends,
and expected resident bytes for these six Granite captures and
three synthetic cases with 8, 16, and 32 experts at top-8. The
checks covered residue widths 1, 2, and 3 and directory intervals
8, 16, and 32. Fused combine matched the reference in all nine
cases at residue width 2 for every interval, with synthetic
expert outputs and equal routing weights.

### Bitmap over rounded cutoff keys

A second representation sets bit `k` for every composite rounded
cutoff key `k`. The inclusive prefix popcount at a query key is
the stable row quotient. Store one prefix per group of 1, 2, 4,
or 8 32-bit words, then popcount the complete words in the group
before the query and the inclusive prefix of the query word.
The bitmap represents only the cutoffs. The packed assignment
codes and expert ends still account for the common part of storage.

The CPU reference verified both maps for all four directory intervals
and residue widths 1–5 on 24 Qwen trace cases and six Granite CPU
captures. Use `--bitmap-stats` to reproduce the comparison.
The byte columns specific to the bitmap in the CSV charge the
bitmap and its prefix directory; the table adds the common storage
and minimizes over residue widths for each representation.

| Input | Elias–Fano, 32-zero sample (B) | Bitmap, 1-word prefix (B) | Bitmap, 4-word prefix (B) | Bitmap, 8-word prefix (B) |
|---|---:|---:|---:|---:|
| Qwen, 2,048 tokens | 25,344 | 30,720 | 29,952 | 29,824 |
| Qwen, 4,096 tokens | 49,664 | 60,416 | 58,880 | 58,624 |
| Qwen, 12,288 tokens | 146,944 | 179,200 | 174,592 | 173,824 |
| Granite, 2,048 tokens | 16,768 | 17,536 | 16,768 | 16,640 |

In Granite, a four-word prefix matches Elias–Fano's resident
bytes and uses a mean of about 2.5 bitmap word reads per query.
The addresses within the group can be issued together. In Qwen,
the best bitmap occupies 18.3% more bytes at 12,288 tokens. At
a given residue width, the cutoff key density is approximately
`top_k / experts`: 25% for Granite and 3.125% for Qwen.
These results describe storage and modeled reads.

The CUDA builder writes the bitmap during assignment packing.
Directories with at most 1,024 groups use a single Triton scan
that writes the final prefix width directly. Larger directories
use parallel group counts and a CUDA cumulative sum. Both
routing lookup paths perform the group's popcounts in parallel.
Pass `--bitmap-cutoffs 1 2 4 8` to the routing or Granite
layer benchmark. The verification command checks the sampled
intervals and packed variants when given both `--cuda` and `--bitmap-stats`.

[Per-case bitmap sweep](cutoff-bitmap-cpu.csv)

Untimed RTX 3080 verification used all six aggregated Qwen traces
at residue width 5 and six Granite CPU captures at width 2. Both
maps, expert ends, and resident bytes matched the reference at
every interval. Four representative CUDA graphs covering both
models also reproduced fused combine after changing the IDs,
with synthetic expert outputs and equal routing weights.

### Expert-local choice of cutoff encoding

Each expert can store rounded keys in a fixed-width array, a
local Elias–Fano stream with a 32-zero directory, or a local
bitmap with a four-word prefix directory. The prototype chooses
the smallest word-aligned payload per expert. A tagged offset
charges two mode bits and a word offset per expert, using
16-bit entries below 16,384 payload words and 32-bit entries
above that. The existing expert ends give the number of
cutoffs in each expert and the count before the expert. Adding
the local inclusive rank reconstructs the global quotient.
A query below zero within the expert uses only the preceding
experts' count.

| Input | Global Elias–Fano (B) | Expert-local choice, median (B) | Expert-local range (B) |
|---|---:|---:|---:|
| Qwen, 2,048 tokens | 25,344 | 26,148 | 25,176–26,716 |
| Qwen, 4,096 tokens | 49,664 | 50,404 | 48,580–51,144 |
| Qwen, 12,288 tokens | 146,944 | 147,196 | 146,896–148,664 |
| Granite, 2,048 tokens | 16,768 | 16,284 | 16,112–16,608 |

All 24 Qwen trace cases and six Granite CPU captures reconstructed
both maps at widths 1–5. The table selects one width per workload
by the median resident size and includes the common assignment
codes and expert ends. The best expert-local width was 2 in Qwen
and 1 in Granite. Relative to the best global bitmap, Granite
saved a median 356 bytes (2.1%). The Qwen median stayed above
global Elias–Fano despite savings on individual cases. The
prototype models word-aligned payloads and validates CPU decoding
after choosing formats. It does not measure GPU lookup latency.

Run the CPU verification with `--partitioned-stats`.
[Per-case expert-local results](cutoff-expert-partition-cpu.csv)

### Shared-lock RTX 3080 timing

The Qwen run replays the six aggregated 12,288-token cases and
checks both routing maps for every row. Measurements started after
six consecutive one-second GPU utilization samples of at most 5%
(3%, 3%, 3%, 4%, 2%, and 5%). The benchmark held the shared lock
through the full run. Timing uses the existing randomized, batched
CUDA graph measurements. The table shows medians across the six
cases and compares formats measured in this same run.

| Qwen route | Resident (B) | Prepare peak (B) | Prepare (µs) | FC1 map (µs) | Combine map (µs) |
|---|---:|---:|---:|---:|---:|
| Mixed arrays | 590,848 | 3,187,200 | 53.70 | 3.89 | 1.69 |
| Windowed packed inverse | 209,920 | 235,520 | 13.62 | 3.70 | 1.63 |
| Rounded cutoffs, 2 residue bits | 160,768 | 186,368 | 15.60 | 8.14 | 6.54 |
| Elias–Fano, 2 residue bits, interval 16 | 148,480 | 174,080 | 21.92 | 8.26 | 7.71 |
| Cutoff bitmap, 5 residue bits, interval 4 | 174,592 | 200,192 | 17.07 | 4.40 | 2.59 |
| Cutoff bitmap, 5 residue bits, interval 8 | 173,824 | 199,680 | 17.01 | 5.06 | 3.71 |

Compared with the windowed inverse, the four-word cutoff bitmap
uses 16.8% fewer resident bytes and takes 58.8% longer to produce
the combine map. Compared with the two-bit Elias–Fano variant it
uses 17.6% more resident bytes and takes 66.4% less time to produce
that map.

[Qwen timing CSV](cutoff-bitmap-qwen36-timing.csv)

The Granite run captured routing and expert inputs on CUDA for
layers 0, 12, and 23 on both 2,048-token corpus windows. It held
the same lock after six preflight samples of 4%, 4%, 4%, 3%,
4%, and 3%. This benchmark times full FC1, weighted combine and
end-to-end MoE layer execution. Every cutoff variant produced
bitwise-exact outputs at each stage.

| Granite route | Resident (B) | Prepare peak (B) | Prepare (µs) | FC1 (µs) | Combine (µs) | Whole layer (µs) |
|---|---:|---:|---:|---:|---:|---:|
| Mixed stable sort | 65,664 | 677,376 | 72.45 | 633.54 | 58.05 | 1,100.48 |
| Windowed packed inverse | 28,800 | 30,208 | 7.94 | 650.04 | 57.59 | 1,046.98 |
| Rounded cutoffs, residue 3 | 18,559 | 19,968 | 8.06 | 637.57 | 60.73 | 1,041.34 |
| Elias–Fano, residue 2, interval 16 | 17,024 | 18,432 | 11.65 | 637.57 | 60.03 | 1,039.55 |
| Cutoff bitmap, residue 2, interval 4 | 16,768 | 18,432 | 10.24 | 636.35 | 58.18 | 1,026.11 |
| Cutoff bitmap, residue 2, interval 8 | 16,640 | 18,432 | 10.49 | 639.74 | 58.30 | 1,026.88 |

[Granite timing CSV](cutoff-bitmap-granite-timing.csv)

### Synthetic routing density sweep

Hold the assignment count at 16,384 (2,048 tokens, top-8) and
vary the expert count. Each density has two seeds for uniform
routing and two for routing clustered over 128-token windows.
The cutoff candidates sweep residue widths 1–5 and include all
four bitmap directory intervals and Elias–Fano interval 16.
The same run includes mixed arrays, the full token–expert
bitmap, and the windowed packed inverse.

```sh
flock -x /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_routing_storage \
  OUTPUT_CSV --tokens 2048 --experts 16 32 64 128 256 --top-k 8 \
  --patterns uniform clustered --seeds 19 47 --batched-timing \
  --inverse-only --packed-inverse --windowed-inverse 8 \
  --quotient-bits 1 2 3 4 5 --rounded-cutoffs --ef-cutoffs 16 \
  --bitmap-cutoffs 1 2 4 8 --materialized-bitmap
```

The run used the shared lock after six consecutive 3% GPU samples.
All 900 rows reproduced both reference maps. For each family in
the table, select the smallest resident format (ties go to the
lower median combine-map time). Times are the median of the four
cases for that configuration.

| Experts (density) | Smallest rounded (B) | Smallest Elias–Fano (B / combine µs) | Smallest cutoff bitmap (B / combine µs) | Windowed inverse (B / combine µs) |
|---|---:|---:|---:|---:|
| 16 (50%) | 16,447 | 14,400 / 2.97 | 12,480 / 2.24 | 28,736 / 1.26 |
| 32 (25%) | 18,559 | 17,024 / 2.93 | 16,640 / 2.14 | 28,800 / 1.25 |
| 64 (12.5%) | 20,735 | 19,712 / 3.18 | 20,864 / 2.06 | 28,928 / 1.25 |
| 128 (6.25%) | 23,039 | 22,528 / 7.89 | 25,216 / 4.69 | 29,184 / 3.01 |
| 256 (3.125%) | 25,599 | 25,600 / 10.24 | 29,824 / 6.06 | 29,696 / 3.60 |

The storage crossover lies between 12.5% and 25% in this sweep.
The bitmap was smaller than Elias–Fano at both denser points;
Elias–Fano was smaller at 12.5% and 6.25%. At 3.125%, rounded
cutoffs were the smallest measured format by one byte. The
smallest bitmap in each density used eight-word prefix groups.
For each density the corresponding bitmap produced the combine
map faster than the smallest Elias–Fano configuration. Absolute
latencies varied during the run, including on the windowed
inverse control; read the comparisons within each density.
The CSV also includes preparation, peak bytes, FC1-map lookup,
and the full token–expert bitmap and mixed-array controls.

[Density sweep CSV](cutoff-density-rtx3080.csv)

### Packed per-word bitmap prefixes

A seven-word group stores a 16-bit absolute rank and six
8-bit prefixes relative to that rank in one 64-bit entry.
The first word has an implicit relative prefix of zero.
The largest relative prefix is 192 bits, so each fits in
a byte. If there can be more than 65,535 cutoffs, the
builder uses groups of five words with a 32-bit absolute
rank and four 8-bit relative prefixes. A query then needs
one directory entry, one bitmap word and one popcount.
Set `--bitmap-cutoffs 7` to select this encoding.

On RTX 3080, both lookup maps were exact on six aggregated
Qwen cases at residue width 5 and six Granite CPU captures
at residue width 2. Edge checks exercised a route with no
positive cutoffs and a route that required 32-bit absolute
prefixes. CUDA graph replay with changed routing IDs also
matched the fused combine reference on one case per model.

A shared-lock timing run began after six one-second samples at 3–4%
GPU utilization. The six aggregated Qwen cases all reproduced both
routing maps. At residue width 5, the median results were:

| Directory | Resident (B) | Prepare peak (B) | Prepare (µs) | FC1 map (µs) | Combine map (µs) |
|---|---:|---:|---:|---:|---:|
| Per-word absolute | 179,200 | 229,376 | 20.59 | 4.37 | 2.51 |
| Four-word sample | 174,592 | 200,192 | 15.89 | 4.34 | 2.56 |
| Seven-word packed | 176,568 | 202,240 | 17.68 | 4.38 | 2.45 |
| Eight-word sample | 173,824 | 199,680 | 15.87 | 5.01 | 3.60 |

The packed directory reduces directory bytes from 6,144 to 3,512
relative to the per-word absolute variant. The paired combine-map
times varied from 2.6% faster to 2.8% slower, so the six cases do
not establish a speed improvement over that variant. Compared to
the more compact eight-word sample, the packed directory's
combine-map time was 28.8–32.1% lower across the paired cases.
The windowed packed inverse remains faster at a median of 1.62 µs.

[Per-case Qwen timing](cutoff-packed-qwen36-timing.csv)

Granite was also measured end to end on the RTX 3080 at 2,048
tokens, using the two Wikitext windows and three layers per
window. The run held the shared lock and began after six
one-second samples at 2–3% GPU utilization. All cutoff variants
produced bitwise-identical layer outputs.

| Granite, residue width 2 | Resident (B) | Prepare (µs) | FC1 (µs) | Combine (µs) | Whole layer (µs) |
|---|---:|---:|---:|---:|---:|
| Per-word absolute | 17,536 | 10.50 | 656.45 | 58.05 | 1,027.52 |
| Four-word sample | 16,768 | 10.30 | 638.52 | 57.98 | 1,037.44 |
| Seven-word packed | 17,104 | 10.88 | 635.58 | 57.92 | 1,055.42 |
| Eight-word sample | 16,640 | 10.37 | 645.12 | 58.18 | 1,052.47 |
| Elias–Fano, interval 16 | 17,024 | 11.65 | 637.31 | 59.97 | 1,051.33 |

[Per-case Granite timing](cutoff-packed-granite-timing.csv)

### Packed bitmap directory using per-word counts

An alternative directory stores the popcount of each preceding
word instead of its relative prefix. A count fits in six bits
because a word contains 32 keys. An entry therefore covers nine
words with a 16-bit absolute prefix, or six words with a 32-bit
absolute prefix. The query masks off later counts and sums the
remaining packed counts using twelve-bit lanes. It reads one
bitmap word and applies one popcount to that word. Use
`--bitmap-cutoffs 9` to include the count-based directory.

On RTX 3080 the two maps matched on six aggregated Qwen and six
CPU-captured Granite cases. Checks also covered zero cutoffs,
the 32-bit absolute-prefix path, and fused combine CUDA graph
replay after changing the expert IDs for one case per model.

On six aggregated Qwen cases, the shared-lock run started after
six one-second GPU samples at 2–4% utilization. Both maps
matched on every case. The five-bit residue results were:

| Directory | Resident (B) | Prepare peak (B) | Prepare (µs) | FC1 map (µs) | Combine map (µs) |
|---|---:|---:|---:|---:|---:|
| Four-word sample | 174,592 | 200,192 | 18.01 | 4.56 | 2.78 |
| Seven-word packed prefixes | 176,568 | 202,240 | 20.00 | 4.66 | 2.78 |
| Eight-word sample | 173,824 | 199,680 | 17.97 | 5.26 | 4.05 |
| Nine-word packed counts | 175,792 | 201,728 | 22.99 | 4.66 | 2.82 |

Relative to seven-word packed prefixes, nine-word packed counts
save 776 bytes and cost 14.7–15.2% more preparation time across
the paired cases. Combine-map timing varied from 3.1% faster to
1.3% slower between those two variants. The four-word sample
remains smaller than either packed variant in this workload.

[Per-case Qwen timing](cutoff-packed-count-qwen36-timing.csv)

### Nine-word directory construction

The ninth word contributes to the next group's absolute
prefix, but its count does not occupy a field in this group's
entry. The builder now packs the first eight counts with
eight lanes and reads the ninth word separately only when
the same kernel computes group totals. If an absolute
prefix already exists, packing does not read the ninth word.

RTX 3080 A/B used the original packing kernel from `b98f93b`
with 16 lanes for nine words and the eight-lane kernel in the
same process. Each case randomized CUDA graph replay order
across full builders with `time_batched`, using 32 prepares
per graph and nine repetitions. The run held the shared lock
after six one-second samples at 3–4% GPU utilization. Both
kernels built bit-identical directory entries throughout, and
the updated route matched both stable maps for all 18 cases.

| Workload | Residue bits | Seven-word prepare (µs) | Nine-word before (µs) | Nine-word after (µs) |
|---|---:|---:|---:|---:|
| Qwen, 12,288 tokens | 2 | 22.37 | 22.94 | 22.45 |
| Qwen, 12,288 tokens | 5 | 19.12 | 21.81 | 18.77 |
| Granite CPU captures, 2,048 tokens | 2 | 11.25 | 11.25 | 10.96 |

At residue width 5 in Qwen the six paired reductions ranged
from 13.7% to 14.2%. The A/B measures preparation; storage
and the lookup kernel are identical in both versions.

[Per-case prepare A/B](cutoff-packed-count-prepare-ab.csv)

### Cutoff bitmaps with zero words omitted

Store only nonzero 32-bit bitmap words in a contiguous payload.
Each group records its occupancy mask, the number of cutoff bits
before the group, and the number of stored words before the group.
The occupancy prefix determines where the query word would be
stored; the inclusive cutoff rank adds the popcounts of preceding
stored words and the masked query word if present.

For groups of four words, a single 64-bit entry fits two 16-bit
group prefixes, four occupancy bits, and three 8-bit rank prefixes
within the group. This variant needs at most one payload word per
query. Its 16-bit fields require both the cutoff count and the
nonzero word count to fit. The 8-, 16-, and 32-word variants use
separate prefix arrays and a 32-bit occupancy mask per group,
switching both prefix arrays to 32 bits when needed.

The CPU prototype reconstructed both routing maps in all 24 Qwen
trace cases and six Granite CPU captures for widths 1–5. Each
table entry minimizes the median resident size across those widths,
including the assignment codes and expert ends.

| Input | Dense bitmap, 8-word sample (B) | Sparse, 4-word packed (B / mean payload reads) | Sparse, 32-word sample (B / mean payload reads) | Global Elias–Fano (B) |
|---|---:|---:|---:|---:|
| Qwen, 2,048 tokens | 29,824 | 29,824 / 0.92 | 28,032 / 9.18 | 25,344 |
| Qwen, 4,096 tokens | 58,624 | 58,624 / 0.91 | 55,060 / 9.72 | 49,664 |
| Qwen, 12,288 tokens | 173,824 | 172,814 / 0.92 | 162,062 / 10.10 | 146,944 |
| Granite, 2,048 tokens | 16,640 | 17,526 / 1.00 | 16,630 / 15.30 | 16,768 |

For aggregated Qwen, the four-word packed sparse bitmap uses
1,010 fewer bytes than the compact dense bitmap, with about one
payload word per query versus 4.5. Both also read their directories.
The 32-word sparse sample reduces resident size further at the
cost of reading more payload words. Granite has almost no empty
words, so sparse storage offers little there.

These are exact CPU payloads with modeled reads. A CUDA builder
would need to allocate its payload from the runtime nonzero-word
count; retaining a dense-sized allocation would consume the
modeled savings. CUDA construction and latency are unmeasured.
Use `--sparse-bitmap-stats --bitmap-stats` to repeat the CPU check.

[Per-case sparse bitmap results](cutoff-sparse-bitmap-cpu.csv)

### Eager CUDA construction of sparse cutoff bitmaps

The CUDA builder first sets bits in a dense temporary bitmap,
scans packed group counts, reads the resulting exact payload
length on the host, and scatters only the nonzero words. The
returned route retains the exact-length payload and four-word
directory. Its 16-bit fields support at most 65,535 cutoffs, which
also bounds the number of nonzero words. Preparation is eager and
requires the host read. The already-built route supports CUDA graph
lookup replay.

Both reference maps and the expected resident byte counts matched
on six aggregated Qwen cases at each of residue widths 4 and 5,
and six real Granite CUDA captures at width 2. Synthetic checks
included a zero-length payload, partial groups, and fused combine.
Both timed runs held the shared lock after six low-utilization
samples. Preparation was measured as synchronized wall time for
both dense and sparse variants, including allocation and Python
launch overhead. The lookup timings use randomized graph replay.

| Qwen repeat, residue width 4 | Resident (B) | Prepare peak (B) | Eager prepare (µs) | FC1 map (µs) | Combine map (µs) |
|---|---:|---:|---:|---:|---:|
| Dense, four-word sample | 176,128 | 214,016 | 257.80 | 5.60 | 3.49 |
| Dense, eight-word sample | 174,592 | 200,192 | 200.71 | 5.63 | 4.37 |
| Sparse, four-word packed | 172,814 | 247,808 | 337.67 | 5.31 | 3.26 |

In the first run the corresponding combine medians were 17.34,
27.06, and 14.02 µs, respectively. The repeat preserved the
ordering but changed the magnitude, so compare within each run.
The best dense resident size across both widths was 173,824 B
at width 5, 1,010 B above the sparse option. On Granite, the
sparse format used 17,520 B versus 16,640 B for the dense
eight-word sample. The eager sparse builder's higher peak and
latency remain costs even when the resulting representation
improves lookup or resident bytes.

```sh
flock -x /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_sparse_cutoffs \
  QWEN_JSONL --granite GRANITE_MODEL WIKITEXT_PARQUET --timing
```

[Qwen and Granite](cutoff-sparse-bitmap-cuda.csv) ·
[Qwen repeat](cutoff-sparse-bitmap-cuda-repeat.csv)

### Fuse the sparse bitmap size scan

For at most 2,048 four-word groups, the builder now computes
group counts and their inclusive prefix in one Triton kernel.
The cutoff count and occupied-word count fit in separate 16-bit
fields of a 32-bit sum. Neither field can overflow on a supported
route, so the scan cannot carry from one field into the other.
Larger directories retain the parallel group counts and CUDA
cumulative sum. The host length read and exact allocation follow
the scan in either path.

A shared-lock A/B run started after six consecutive 3% utilization
samples. Both builders ran in the same process, with randomized
ordering and 12 synchronized wall-time measurements per case and
format. The baseline was `60915db`. Directory and payload bytes
matched exactly, and both maps agreed with stable sort on all 27
cases. Synthetic cases covered zero payload words and 65,535
cutoffs on both sides of the scan threshold.

| Input | Residue bits | Groups | Prepare before (µs) | Prepare after (µs) | Peak before (B) | Peak after (B) |
|---|---:|---:|---:|---:|---:|---:|
| Qwen, 12,288 tokens | 3 | 3,072 | 335.21 | 345.81 | 307,712 | 307,712 |
| Qwen, 12,288 tokens | 4 | 1,536 | 336.44 | 311.78 | 247,808 | 229,376 |
| Qwen, 12,288 tokens | 5 | 768 | 340.98 | 303.25 | 223,744 | 214,528 |
| Granite CPU captures, 2,048 tokens | 2 | 128 | 355.58 | 314.17 | 23,040 | 21,504 |

The width-3 Qwen case uses the unfused fallback in both versions.
The width-5 Qwen cases each improved, with paired prepare reductions
of 6.8–11.5%. The benchmark measures construction, including
the synchronization that still sizes the payload. It does not time
lookup.

[Per-case sparse scan A/B](cutoff-sparse-scan-ab.csv)

### Fixed-capacity sparse bitmap with an on-device fallback

A fixed-capacity route avoids the host length read. The compaction
kernel checks the scanned occupied-word count on the device. If the
sparse bitmap fits, it writes the usual sparse payload and packed
directory. If it exceeds capacity, the kernel writes the same
cutoffs in global row order as 16-bit rounded token bins into the
same payload. The first directory entry flags that mode, and the
decoder uses the expert ends to bound its binary search. Capacity
must cover at least half the cutoff count rounded up in 32-bit
words. Both modes charge the full allocated capacity and directory.

An RTX 3080 shared-lock run used 1,600 payload words at residue
width 5 on the six aggregated Qwen 12,288-token cases. Six
consecutive preflight samples were 2–3%. The two layer-0 cases
exceeded capacity. Replaying a single CUDA graph while replacing
the routing IDs with all six cases exercised switches in both
directions. Both maps and fused combine matched a stable
reference throughout. Combine verification used synthetic expert
outputs and equal routing weights. An additional untimed check
covered zero capacity with no cutoffs and the 65,535-cutoff limit.

| Qwen variant | Cases | Resident (B) | Prepare peak (B) | Eager prepare (µs) | Graph prepare (µs) | Combine map (µs) |
|---|---:|---:|---:|---:|---:|---:|
| Dense, eight-word sample | 6 | 173,824 | 199,680 | 204.01 | 17.90 | 4.13 |
| Sparse, exact allocation | 6 | 173,220 | 214,528 | 303.09 | — | 2.96 |
| Fixed capacity, sparse path | 4 | 173,312 | 214,528 | 256.84 | 20.66 | 2.83 |
| Fixed capacity, fallback | 2 | 173,312 | 214,528 | 263.55 | 24.75 | 5.41 |

The fixed route saves 512 resident bytes relative to dense at
this setting. It can build under graph capture and avoids the
exact allocation's blocking length read. The fallback cases have
a slower combine map than dense. Medians for the two fixed modes
describe different cases; use the CSV to compare paired inputs.

```sh
flock -x /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_sparse_cutoffs \
  QWEN_JSONL --qwen-rank-bits 5 --capacity-words 1600 --timing
```

[Per-case fixed-capacity benchmark](cutoff-sparse-capacity-qwen36.csv)

### Bounded groups of byte keys and bitmaps

Partition the composite key universe into groups of 128 keys.
A group with fewer than 16 cutoffs stores the local keys as
sorted bytes. A group with 16 or more stores a 128-bit bitmap.
Each payload is therefore at most one byte per cutoff, including
the last partial group. The sum of those bounds is known from
the route shape. The CUDA builder preallocates that many bytes
without reading a device length. Per-group directory entries
store the prefix cutoff count, payload offset, and payload
length. A length of 16 identifies a bitmap. The decoder reads
at most 16 bytes per query and computes the local inclusive
rank before adding the directory prefix.

One graph built the route, expanded both maps and ran fused
combine on six aggregated Qwen cases with changing IDs. The
maps and combine matched the stable reference in every case;
combine used synthetic expert outputs and equal weights. Across
those cases the number of bitmap groups varied from 4 to 49.
Edge checks included a zero-cutoff route, a partial final group,
and the 65,535-cutoff limit. Benchmarks held the shared lock
after six one-second samples at 3–4% utilization.

| Qwen, 12,288 tokens, residue width 5 | Cases | Resident (B) | Prepare peak (B) | Graph prepare (µs) | FC1 map (µs) | Combine map (µs) |
|---|---:|---:|---:|---:|---:|---:|
| Dense, eight-word sample | 6 | 173,824 | 199,680 | 18.02 | 5.52 | 4.10 |
| Fixed-capacity sparse path | 4 | 173,312 | 214,528 | 20.88 | 4.64 | 2.83 |
| Fixed-capacity fallback | 2 | 173,312 | 214,528 | 24.94 | 8.05 | 5.47 |
| Group-local key lists and bitmaps | 6 | 169,983 | 210,944 | 22.24 | 13.33 | 12.06 |

Local selection saves 3,329 resident bytes against the fixed
capacity with an all-route fallback. The lookup implementation
is slower than either path in this run. Its 16-lane byte
comparison and reduction is a candidate for further work.

```sh
flock -x /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_sparse_cutoffs \
  QWEN_JSONL --qwen-rank-bits 5 --capacity-words 1600 --local-cutoffs --timing
```

[Qwen timing CSV](cutoff-local-qwen36-timing.csv)

The two routing maps also matched on six Granite CUDA checkpoint
captures at residue width 2 in an untimed run.

### Word-level lookup for local cutoff groups

The local-list decoder compares four seven-bit keys at a time
using 32-bit arithmetic. A high bit in each byte of the broadcast
query keeps subtraction from borrowing across valid keys; the
resulting high bits can be counted directly. The bitmap decoder
uses three seven-bit word prefixes in the existing directory
entry and popcounts only the masked query word. A 32-bit read
at an unaligned byte offset uses one or two aligned word loads.
The allocation is rounded up to a whole word so the last read
stays within the payload.

The RTX 3080 A/B captured the baseline from `e136818` and the
new implementation in the same process. It held the shared lock
after six consecutive 3% GPU samples. Both implementations
reproduced both maps exactly in six Qwen cases at residue width 5
and six Granite CUDA cases at width 2. The updated format also
passed fused combine with changed IDs in one captured graph
using synthetic expert outputs and equal weights.

| Input | Variant | Resident (B) | Graph prepare (µs) | FC1 map (µs) | Combine map (µs) |
|---|---|---:|---:|---:|---:|
| Qwen, 12,288 tokens | Previous local | 169,983 | 22.05 | 13.33 | 12.03 |
| | Word lookup | 169,984 | 22.05 | 6.00 | 4.70 |
| | Four-word dense | 174,592 | 17.82 | 4.62 | 2.86 |
| Granite, 2,048 tokens | Previous local | 19,583 | 12.77 | 3.73 | 3.58 |
| | Word lookup | 19,584 | 12.85 | 3.06 | 2.93 |
| | Four-word dense | 16,768 | 9.33 | 2.03 | 1.94 |

The paired combine-map reductions for the local format were
56.8–61.8% in Qwen and 13.5–18.7% in Granite. The local format
remains smaller but slower than the sampled dense bitmap in Qwen.
In Granite the sampled dense bitmap remains both smaller and
faster at the measured width.

[Per-case word lookup A/B](cutoff-local-word-ab.csv)

### Inline small cutoff lists in directory entries

An experiment placed up to four seven-bit local keys in the
unused high bits of a list group's 64-bit directory entry.
The entry uses a flag, a three-bit count, and four seven-bit
key fields. The decoder compares inline keys with packed-byte
arithmetic. The builder skips the payload bytes for those
groups, while the fixed-capacity allocation still charges one
byte per cutoff because larger groups can require the full
budget. On aggregated Qwen, 20.6–38.7% of assignments query
groups with at most four keys.

The A/B compared `68f5566` with the inline patch in the same
process on RTX 3080. The shared lock was held after six
preflight samples at 3–5% utilization. Six cases each from
Qwen and Granite reproduced both stable maps with each
representation.

| Input | Inline keys | Resident (B) | Graph prepare (µs) | FC1 map (µs) | Combine map (µs) |
|---|---|---:|---:|---:|---:|
| Qwen, residue width 5 | Off | 169,984 | 22.06 | 6.13 | 4.72 |
| | On | 169,984 | 24.46 | 6.06 | 4.94 |
| Granite, residue width 2 | Off | 19,584 | 12.85 | 3.09 | 2.99 |
| | On | 19,584 | 14.85 | 3.07 | 2.94 |

Graph preparation was slower in all cases. The lookup comparison
did not show a consistent benefit, so the experiment is retained
as a patch. Apply it at `68f5566` to reproduce the inline variant
with the existing `bench_sparse_cutoffs --local-cutoffs` entry point.

[A/B measurements](cutoff-local-inline-ab.csv) ·
[Experiment patch](cutoff-local-inline-experiment.patch)

### 32-bit local cutoff directory

At most 8,191 cutoffs imply that the exclusive cutoff and byte
prefixes both fit in 13 bits. Pack those together with a five-bit
payload length in a 32-bit directory entry. Bitmap groups move
their three within-group word prefixes into the payload beside
the 16 bitmap bytes. Use bitmap encoding only for groups with at
least 19 cutoffs, so the payload is still bounded by one byte per
cutoff. Smaller groups continue to use sorted byte keys. The
64-bit directory remains in use above the 8,191-cutoff boundary.

CUDA checks exercised both sides of the boundary at 8,191 and
8,195 cutoffs, and the wide-directory limit of 65,535 cutoffs.
A graph that rebuilt the compact route with changing Qwen IDs
matched both stable maps and fused combine with synthetic expert
outputs and equal routing weights.

The benchmark flag `--compact-local-directory` adds the compact
variant. Pass `--local-cutoffs` as well to include the original
64-bit directory in the same benchmark. The 64-bit version
remains the default for local groups and is the fallback when the
compact variant is requested above its cutoff-count limit.

The shared-lock A/B used six low-utilization samples (3–4%)
before timing. Both directory widths recovered both stable maps
on six Qwen traces and six Granite CUDA captures. The table
reports medians from graph replay.

| Input | Directory | Resident (B) | Prepare (µs) | FC1 map (µs) | Combine map (µs) |
|---|---|---:|---:|---:|---:|
| Qwen, 12,288 tokens, residue 5 | 64-bit local | 169,984 | 22.21 | 6.51 | 4.70 |
| | 32-bit local | 166,912 | 23.74 | 6.72 | 4.99 |
| | Four-word dense | 174,592 | 17.98 | 5.02 | 2.82 |
| Granite, 2,048 tokens, residue 2 | 64-bit local | 19,584 | 12.88 | 3.12 | 2.94 |
| | 32-bit local | 19,072 | 13.58 | 3.21 | 3.12 |
| | Four-word dense | 16,768 | 9.44 | 2.08 | 1.95 |

The Qwen compact directory saves 3,072 bytes relative to the
64-bit local form and 7,680 bytes relative to the sampled dense
bitmap. It takes longer to prepare and expand the combine map.
On the Granite cases the dense bitmap remains smaller and faster.

[Per-case compact directory A/B](cutoff-local-compact-ab.csv)

### Residue-width sweep for graph-capturable cutoff formats

This sweep varies the row residue width over 3–7 for aggregated
Qwen and 1–5 for Granite checkpoint captures. It compares the
local directories to rounded and Elias–Fano cutoffs, sampled
dense cutoff bitmaps, and the windowed packed inverse. It also
records eager exact-length sparse bitmaps separately because
their preparation reads a device length on the host.

The local array/bitmap selection uses an established hybrid
bitmap technique. The cutoff representation adds the
assignment's row residue to a quotient recovered from the rank
of its adjusted key, and uses the known number of cutoffs to
bound CUDA payload allocation before observing the input.
The packed-word comparator and in-word rank are related to
prior broadword rank/select implementations.
[Roaring](https://arxiv.org/abs/1402.6407) ·
[Broadword rank/select](https://vigna.di.unimi.it/ftp/papers/Broadword.pdf)

```sh
flock -x /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_sparse_cutoffs \
  QWEN_JSONL --granite GRANITE_MODEL WIKITEXT_PARQUET \
  --qwen-rank-bits 3 4 5 6 7 --granite-rank-bits 1 2 3 4 5 \
  --local-cutoffs --compact-local-directory --comparison-formats --timing
```

The RTX 3080 run held the shared lock after six one-second
GPU samples at 2–3% utilization. Every row reproduced both
stable maps. The table reports selected median configurations
from identical Qwen or Granite input cases within the run.

| Input | Format | Residue bits | Resident (B) | Prepare peak (B) | Graph prepare (µs) | Combine map (µs) |
|---|---|---:|---:|---:|---:|---:|
| Qwen, 12,288 tokens | Elias–Fano, interval 16 | 3 | 148,480 | 174,080 | 26.78 | 9.95 |
| | Local, 32-bit directory | 4 | 160,768 | 217,088 | 30.70 | 5.79 |
| | Local, 32-bit directory | 5 | 166,912 | 207,872 | 26.43 | 5.90 |
| | Four-word dense | 5 | 174,592 | 200,192 | 20.13 | 3.29 |
| | Windowed packed inverse | — | 209,920 | 235,520 | 16.13 | 2.03 |
| Granite, 2,048 tokens | Four-word dense | 2 | 16,768 | 18,432 | 22.72 | 4.22 |
| | Eight-word dense | 2 | 16,640 | 18,432 | 23.02 | 4.69 |
| | Local, 32-bit directory | 3 | 18,816 | 22,016 | 29.49 | 6.40 |
| | Windowed packed inverse | — | 28,800 | 30,208 | 16.98 | 2.46 |

The smallest local directory in Qwen uses residue width 4.
It saves 6,144 resident bytes against width 5 but uses 9,216
more bytes during preparation. Its combine-map latency was
lower on four of the six paired inputs and higher on the
other two. In Granite, residue width 3 minimizes the size of
the compact local family, and the sampled dense bitmap still
beats it on both size and combine-map latency. The CSV includes
each case, width, and format so the choice can also be evaluated
with preparation and FC1 costs.

[Complete RTX 3080 residue-width sweep](cutoff-width-sweep-rtx3080.csv)

### 256-key local cutoff groups

The `--local-256` option doubles the group size of the compact
local directory. A group stores sorted byte keys below 39 cutoffs
and uses a 32-byte bitmap plus seven byte-sized word prefixes
otherwise. The fixed allocation bound remains one byte per cutoff.
The six-bit length field now uses the final bit of the 32-bit
directory entry. Both 13-bit prefix fields keep the same limit
of 8,191 cutoffs. Above the limit this option uses the existing
64-bit, 128-key format.

Full-byte key comparison first evaluates the low seven bits in
each byte using the packed subtraction, then resolves the high bit
separately. This prevents borrowing between byte lanes even when
a group contains key positions 128 and above. A CPU check covered
all 65,536 combinations of byte key and query value. On RTX 3080,
a replay that rebuilt the directory for changed Qwen IDs recovered
both maps and the exact fused combine result with synthetic expert
outputs and equal weights. Checks covered zero cutoffs, a partial
group, and the 64-bit directory fallback.

The shared-lock benchmark started after six consecutive 3% GPU
utilization samples. Both maps matched on six Qwen traces at
each of widths 4 and 5 and six Granite CUDA captures at each of
widths 2 and 3. The table shows medians from those same-run cases.

| Input | Residue bits | Format | Resident (B) | Graph prepare (µs) | Combine map (µs) |
|---|---:|---|---:|---:|---:|
| Qwen, 12,288 tokens | 4 | 128-key local | 160,768 | 26.30 | 5.63 |
| | 4 | 256-key local | 157,696 | 30.14 | 8.26 |
| | 4 | Elias–Fano, interval 16 | 154,624 | 22.88 | 7.41 |
| | 5 | 128-key local | 166,912 | 25.94 | 5.41 |
| | 5 | 256-key local | 165,376 | 31.33 | 7.92 |
| Granite, 2,048 tokens | 2 | Four-word dense | 16,768 | 12.96 | 2.62 |
| | 2 | 128-key local | 19,072 | 19.26 | 4.22 |
| | 2 | 256-key local | 18,816 | 22.38 | 5.79 |
| | 3 | 128-key local | 18,816 | 18.37 | 3.98 |
| | 3 | 256-key local | 18,688 | 21.30 | 5.34 |

The larger group trades roughly 47% more combine-map time for
3,072 fewer resident bytes in the width-4 local Qwen route.
In this run the same-width Elias–Fano uses fewer bytes and
produces both maps faster than the 256-key configuration.
The 128-key configuration remains the default.

```sh
flock -x /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_sparse_cutoffs \
  QWEN_JSONL --granite GRANITE_MODEL WIKITEXT_PARQUET \
  --qwen-rank-bits 4 5 --granite-rank-bits 2 3 \
  --compact-local-directory --local-256 --comparison-formats --timing
```

[Per-case 256-key results](cutoff-local-256-rtx3080.csv)

### Shorten lookup in 256-key lists

The 256-key decoder now binary-searches long sorted lists until
at most four candidates remain, then uses the existing packed
comparison for those candidates. It adds the number of keys
that the search has already counted as predecessors. Bitmap
groups, the 128-key decoder, and the allocation layout keep
their existing paths.

The shared-lock RTX 3080 A/B compared the code from `625ded8`
with this change in one process after six consecutive samples
at 2–3% GPU utilization. Both stable maps agreed for all
six Qwen cases and six Granite CUDA captures. Qwen uses residue
width 4 and Granite width 2.

| Input | Variant | Resident (B) | Graph prepare (µs) | FC1 map (µs) | Combine map (µs) |
|---|---|---:|---:|---:|---:|
| Qwen, 12,288 tokens | 256-key scan | 157,696 | 26.06 | 8.69 | 6.99 |
| | 256-key search | 157,696 | 26.09 | 6.42 | 4.83 |
| | Four-word dense | 176,128 | 22.40 | 4.90 | 3.21 |
| Granite, 2,048 tokens | 256-key scan | 18,816 | 15.69 | 4.27 | 4.22 |
| | 256-key search | 18,816 | 15.66 | 3.20 | 3.13 |
| | Four-word dense | 16,768 | 9.34 | 2.05 | 1.90 |

The paired reductions in combine-map time were 28.3–40.9% in
Qwen and 21.8–27.3% in Granite. This restores some of the lookup
cost of larger groups without giving up their directory savings.
The sampled dense bitmap still produces the maps faster in this
run, and is also the smaller of these formats in Granite.

[Per-case 256-key search A/B](cutoff-local-256-search-ab.csv)

Fused combine also matched the reference on graph replay over
changing Qwen IDs, using synthetic expert outputs and equal
routing weights.

### Local cutoff formats in real Granite layer execution

The layer benchmark now accepts `--local-cutoffs 128 256` to
include both compact directories. With `--staged-local-rank`,
each local format also runs a combine variant that expands the
inverse map once in the stable route's mixed-width index type.
The staged inverse is temporary. FC1 still expands the
expert-to-token map and runs grouped GEMM. The fused combine
variant decodes inside the weighted reduction kernel. Both
consume the same expert outputs and original routing weights.

```sh
flock -x /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_bitmap \
  GRANITE_MODEL WIKITEXT_PARQUET OUTPUT_CSV --sizes 2048 --batched-timing \
  --inverse-only --packed-inverse --windowed-inverse 8 --quotient-bits 2 3 \
  --rounded-cutoffs --ef-cutoffs 16 --bitmap-cutoffs 4 8 \
  --local-cutoffs 128 256 --staged-local-rank
```

RTX 3080 timing held the shared lock after six consecutive
one-second samples at 3–5% GPU utilization. All 156 method-case
rows produced bitwise-identical FC1, expert, combine, and final
outputs. Each method ran on the same six CUDA checkpoint
captures at 2,048 tokens. The table reports medians.

| Route (residue bits) | Resident (B) | Prepare (µs) | FC1 (µs) | Combine (µs) | Combine peak (B) | Whole layer (µs) |
|---|---:|---:|---:|---:|---:|---:|
| Windowed packed inverse | 28,800 | 7.94 | 632.83 | 57.47 | 4,194,304 | 1,017.60 |
| Four-word dense cutoff (2) | 16,768 | 10.29 | 643.20 | 58.11 | 4,194,304 | 1,028.48 |
| 128-key local, fused (2) | 19,072 | 14.53 | 634.75 | 59.07 | 4,194,304 | 1,045.25 |
| 128-key local, staged (2) | 19,072 | 14.59 | 637.18 | 61.57 | 4,227,072 | 1,041.02 |
| 256-key local, fused (3) | 18,688 | 15.61 | 637.11 | 59.65 | 4,194,304 | 1,040.06 |
| 256-key local, staged (3) | 18,688 | 15.55 | 637.06 | 61.18 | 4,227,072 | 1,044.86 |

Staging increased combine peak by 32,768 B in every local
configuration and combine latency in 23 of 24 paired cases.
It did not give a consistent full-layer benefit. The fused
local variants differ little in absolute combine time at
this hidden width despite larger differences in the isolated
map benchmark. In this Granite run the sampled dense cutoff
bitmap uses less resident memory and takes less median
full-layer time than either fused local variant in the table.

[Granite layer timings](cutoff-local-granite-layer.csv)

### Reuse decoded rows across combine columns

The quotient combine kernel can decode once per CTA and use the
same rows and weights for several adjacent output tiles. The
Granite benchmark compares a single wider tile with a sequence of
256-column tiles. Each CTA retains the original reduction order.
This does not materialize an inverse map.

```sh
flock -x /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_bitmap \
  GRANITE_MODEL WIKITEXT_PARQUET OUTPUT_CSV --sizes 2048 --batched-timing \
  --windowed-inverse 8 --quotient-bits 3 --bitmap-cutoffs 4 --local-cutoffs 128 256 \
  --local-combine-blocks 512 1024 --local-combine-reuse 2 4 --staged-local-rank
```

The Granite run used the shared lock after six 4% GPU samples.
All 114 method-case rows produced bitwise-identical FC1, expert,
combine, and final outputs on the six checkpoint captures.

| Granite, residue width 3 | Resident (B) | Combine (µs) | Whole layer (µs) |
|---|---:|---:|---:|
| Four-word dense, 256 columns | 17,664 | 58.18 | 1,037.38 |
| 128-key local, 256 columns | 18,816 | 59.07 | 1,030.77 |
| 128-key local, 512 columns | 18,816 | 57.21 | 1,025.86 |
| 128-key local, 1,024 columns | 18,816 | 56.96 | 1,056.06 |
| 128-key local, four successive 256-column tiles | 18,816 | 57.09 | 1,023.16 |
| 256-key local, 256 columns | 18,688 | 59.13 | 1,050.75 |
| 256-key local, 512 columns | 18,688 | 57.34 | 1,045.75 |
| 256-key local, four successive 256-column tiles | 18,688 | 57.09 | 1,051.20 |

The local routes improved their combine medians by about 2 µs
with wider or reused tiles. These results do not show a
consistent full-layer improvement for every setting. Each fused
variant had the same 4 MiB combine peak as its 256-column
baseline. The staged inverse used an additional 32 KiB.

[Granite layer timings](cutoff-local-tiles-granite.csv)

The Qwen combine-only check used authentic routing IDs at 12,288
tokens with synthetic 2,048-channel FP16 expert rows and equal
routing weights. The shared-lock benchmark started after six
one-second samples at 0–2% GPU utilization. All 60 graph cases
matched the bitwise reference.

| Columns per tile × tiles per CTA | 128-key local combine (µs) | 256-key local combine (µs) |
|---|---:|---:|
| 256 × 1 | 673.81 | 677.57 |
| 512 × 1 | 667.36 | 669.17 |
| 1,024 × 1 | 658.10 | 658.02 |
| 256 × 2 | 666.13 | 667.79 |
| 256 × 4 | 657.94 | 658.17 |

A single wide tile and four successive narrower tiles had
similar medians at the same coverage. Both lowered combine time
by about 2–3% relative to one 256-column tile. The routing format,
resident bytes, and weighted sum are identical across schedules.
These measurements cover combine rather than the full Qwen layer.

```sh
flock -x /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_qwen_cutoff_combine \
  QWEN_JSONL --hidden 2048
```

[Qwen combine timings](cutoff-local-tiles-qwen36.csv)

### Pair adjacent 128-key directories

An even-numbered compact group keeps the original 32-bit
directory entry. Its odd neighbor uses a 16-bit entry for the
even group's cutoff count and the odd group's own payload
length. The odd query adds the even group's cutoff count to
the pair's base rank and the even group's length to the pair's
byte offset. The payload format and fixed capacity stay the
same. A final unpaired group needs only the 32-bit entry.

The representation uses six directory bytes per full pair
instead of eight. Even-group queries still read a single
entry; odd-group queries read both. The `--paired-local-directory`
benchmark option uses this layout with compact 128-key groups.
If the cutoff count exceeds the compact directory limit,
the format uses the original 64-bit entries.

An untimed graph replay checked that changing Qwen IDs
preserved both maps and the exact fused weighted sum with
synthetic expert rows. The edge checks included zero cutoffs,
an unpaired group, and the wide-directory fallback.

The shared-lock RTX 3080 run started after six consecutive
samples at 3–5% utilization. Six cases per model and width
reproduced both maps for every format. These are same-run
medians, with Qwen traces at 12,288 tokens and Granite CUDA
captures at 2,048 tokens.

| Input | Residue bits | Unpaired bytes / combine µs | Paired bytes / combine µs |
|---|---:|---:|---:|
| Qwen | 4 | 160,768 / 7.09 | 159,232 / 6.70 |
| Qwen | 5 | 166,912 / 6.21 | 166,144 / 6.56 |
| Granite | 2 | 19,072 / 6.59 | 18,944 / 6.58 |
| Granite | 3 | 18,816 / 6.11 | 18,752 / 6.40 |

For Qwen at width 4, paired combine-map time was no higher in
any case and fell by up to 7.3%. At width 5 it rose in every
case, by 0.6–6.8%. At width 4 the sampled dense bitmap still
looked up the combine map faster, at 4.18 µs, and Elias–Fano
remained smaller, at 154,624 bytes. Pairing saves directory
bytes at each width, with lookup cost depending on the input
and decoder configuration.

```sh
flock -x /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_sparse_cutoffs \
  QWEN_JSONL --granite GRANITE_MODEL WIKITEXT_PARQUET \
  --qwen-rank-bits 4 5 --granite-rank-bits 2 3 \
  --compact-local-directory --paired-local-directory --comparison-formats --timing
```

[Per-case paired directory timing](cutoff-local-paired-timing.csv)

### Interleaved 48-bit directory pairs

The interleaved option keeps two pair headers and their two
16-bit side entries in three 32-bit words within one allocation.
The middle word holds the side entries and the outside words
hold the headers. The middle word can be partially used when
the last two groups form only one pair. An odd group still
loads its side entry, now from the same small block as its
header. The payload encoding and prefix arithmetic stay the
same. Padding may add two bytes at the end of the directory
when it contains an odd number of complete pairs.

Use `--interleaved-local-directory` alongside
`--paired-local-directory` to compare interleaved and separate
arrays. The compact fallback rules are the same.

The shared-lock run began after six samples at 3–4% GPU
utilization. The 144 rows reproduce both maps on six cases
per model and residue width. Separate CUDA tests covered one
through eight groups to check every partial block length.
A graph that rebuilt the Qwen route over changing IDs also
matched both maps and a fused combine reference with synthetic
expert rows and equal weights.

| Input | Residue bits | Resident (B), both | Separate combine map (µs) | Interleaved combine map (µs) |
|---|---:|---:|---:|---:|
| Qwen, 12,288 tokens | 4 | 159,232 | 7.57 | 7.46 |
| Qwen, 12,288 tokens | 5 | 166,144 | 7.02 | 7.01 |
| Granite, 2,048 tokens | 2 | 18,944 | 4.24 | 4.27 |
| Granite, 2,048 tokens | 3 | 18,752 | 4.19 | 4.22 |

These differences are small. Interleaving saved 512 bytes of
peak allocation at both tested Granite widths, where the
separate arrays rounded up independently. Resident bytes were
identical in all four workload and width combinations. This
comparison covers routing maps rather than whole-layer timing.

[Interleaved directory timing](cutoff-local-interleaved-timing.csv)

### Fixed blocks of rounded cutoff residuals

Group stored cutoffs in global row order into blocks of 8, 16,
32, or 64. When a block belongs to one expert, its rounded
token bins increase by at least one at each stored boundary.
Subtract the first bin and the local ordinal, then bit-pack
the nonnegative residuals. For a block that crosses experts,
or when the residuals do not reduce the aligned payload, pack
the raw local bins. The word-aligned payload has one header per
block giving its offset, base and mode or bit width. The CPU
prototype charges four bytes per header, or eight when the
payload word offset exceeds the compact header range.

Blockwise bit packing and a local base are established integer
compression techniques. The extra subtraction here comes from
the monotonicity of this routing's rounded cutoffs.
[Frame-of-reference and block bit packing](https://arxiv.org/abs/1209.2137)

The CPU test recovered both maps for 24 Qwen trace cases and
six Granite CPU captures at residue widths 1–5. The table
charges the complete route, includes aligned headers, and
uses the most compact block configuration by median within
each workload. The base-only column holds the block length
and residue width fixed to isolate the extra subtraction.

| Input | Residue bits / block cutoffs | Global rounded (B) | Frame, base only (B) | Frame, base and ordinal (B) | Best global Elias–Fano (B) |
|---|---|---:|---:|---:|---:|
| Qwen, 2,048 tokens | 3 / 64 | 25,599 | 25,728 | 25,728 | 25,344 |
| Qwen, 4,096 tokens | 3 / 64 | 50,688 | 50,920 | 50,912 | 49,664 |
| Qwen, 12,288 tokens | 3 / 32 | 153,088 | 152,958 | 152,762 | 146,944 |
| Granite, 2,048 tokens | 2 / 32 | 19,072 | 18,812 | 18,480 | 16,768 |

For aggregated Qwen, the ordinal subtraction saves a further
196 bytes at the median. The complete frame is smaller than
global rounded cutoffs on four of six cases and larger on two.
Granite's best frame configuration by bytes saves 592 bytes
against rounded cutoffs at the same width. The strongest
previously measured rounded setting (residue width 3) uses
18,559 bytes. Elias–Fano remains smaller in both models.
These results measure CPU encoding, reconstruction, and storage.
Lookup timing and online CUDA allocation remain unmeasured.

Use `--frame-stats` in the CPU verification command.
[Per-case cutoff frame results](cutoff-frame-residual-cpu.csv)

### Linear predictors for blocks of rounded cutoffs

Two additional predictors apply only to blocks that belong to
one expert. The expert predictor advances by the token-bin count
divided by the expert's stored cutoff count. The decoder can
derive that count from the expert row ends. The endpoint
predictor advances by the block's endpoint span divided by its
number of gaps and charges an extra two bytes per block to
store the span. Both use integer arithmetic. Subtract the
prediction and the minimum signed error before packing the
nonnegative residuals. The signed base uses 14 bits, with four
width bits and 14 bits for the word offset in a compact header.
Larger payloads use a wide header. Block offsets, alignment,
and span storage are included in the following sizes.

All 24 Qwen trace cases and six Granite CPU captures reproduced
both maps at residue widths 1–5. The table minimizes median
resident bytes over the tested widths and block lengths per
format.

| Input | Unit-step frame (B) | Expert slope (B) | Endpoint slope (B) | Best global Elias–Fano (B) |
|---|---:|---:|---:|---:|
| Qwen, 2,048 tokens | 25,728 | 25,728 | 25,792 | 25,344 |
| Qwen, 4,096 tokens | 50,912 | 50,856 | 50,976 | 49,664 |
| Qwen, 12,288 tokens | 152,762 | 152,344 | 151,840 | 146,944 |
| Granite, 2,048 tokens | 18,480 | 17,626 | 17,726 | 16,768 |

The best predictor on aggregated Qwen is the endpoint slope,
which saves 922 bytes over the unit-step frame. The expert
slope saves 854 bytes on Granite and avoids a stored slope
field. Global Elias–Fano remains smaller on both workloads.
The measurements concern CPU reference encoding and resident
size. Variable-width GPU preparation and direct lookup
latency remain unmeasured.

Use `--frame-stats --affine-stats` with the CPU verification command.
[Per-case affine results](cutoff-affine-frame-cpu.csv)

### Direct CUDA lookup of offline-built affine frames

The frame benchmark uploads the CPU-packed payload and directory
and uses the same GPU assignment codes and expert ends as the
rounded control. The CUDA lookup binary-searches the cutoff range
of the selected expert. It unpacks only the probed residual and
evaluates that block's integer predictor. It never expands the
cutoff array before lookup. This isolates lookup cost and resident
bytes from online encoding. Both maps were exact on six aggregated
Qwen trace cases at residue width 3 and six Granite CUDA captures
at width 2.

Timing held the shared RTX 3080 lock after six consecutive 3%
GPU utilization samples. These are same-run medians for 32-cutoff
frames and the corresponding fixed-width and Elias–Fano controls.

| Input | Format | Resident (B) | FC1 map (µs) | Combine map (µs) |
|---|---|---:|---:|---:|
| Qwen, 12,288 tokens | Fixed-width rounded | 153,088 | 8.42 | 6.69 |
| | Elias–Fano, interval 16 | 148,480 | 8.58 | 7.77 |
| | Expert-slope frames | 152,344 | 12.16 | 11.79 |
| | Endpoint-slope frames | 151,840 | 13.01 | 12.75 |
| Granite, 2,048 tokens | Fixed-width rounded | 19,072 | 7.36 | 7.25 |
| | Elias–Fano, interval 16 | 17,024 | 5.71 | 5.50 |
| | Expert-slope frames | 17,630 | 8.74 | 8.59 |
| | Endpoint-slope frames | 17,736 | 9.15 | 8.98 |

In this sweep the affine frames improve storage relative to fixed
width, with a higher direct lookup cost. Elias–Fano uses less
storage and produces both maps faster than either frame.
Preparation is offline; no comparison of CUDA construction
latency or preparation peaks is implied.

```sh
flock -x /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_cutoff_frames \
  QWEN_JSONL --granite GRANITE_MODEL WIKITEXT_PARQUET
```

[Per-case affine lookup timings](cutoff-affine-frame-cuda.csv)

Additional untimed CUDA checks covered empty and partial
frames, 64-bit headers, and exact fused combine on synthetic
expert outputs.

### Narrow affine lookup with complete block maxima

An optional table stores the last rounded token bin of each
complete 32-cutoff block in two bytes. Binary search first
locates the candidate block within the selected expert's
range, then clips the search bounds to that block. A searched
block's last cutoff belongs to the selected expert. The last
potentially partial block is left to the local search, which
can return the end of the expert range. The selected header
and optional span are loaded once for that local search.

The shared-lock RTX 3080 run started after six consecutive
GPU samples at 2–4%. All 72 rows matched both stable maps.
Each model has six cases. These are direct lookup measurements
against the same offline payloads, with and without the
additional maxima table.

| Input | Predictor | Resident B before / after | FC1 map µs before / after | Combine map µs before / after |
|---|---|---:|---:|---:|
| Qwen, 12,288 tokens, residue 3 | Expert slope | 152,344 / 153,110 | 13.20 / 10.32 | 12.29 / 9.54 |
| | Endpoint slope | 151,840 / 152,606 | 14.06 / 10.72 | 13.34 / 9.97 |
| Granite, 2,048 tokens, residue 2 | Expert slope | 17,630 / 17,884 | 11.31 / 10.67 | 11.18 / 10.54 |
| | Endpoint slope | 17,736 / 17,990 | 12.06 / 11.34 | 11.95 / 11.20 |

Both Qwen predictors improved combine-map latency in all six
cases. For endpoints the paired reduction ranged from 23.3%
to 27.9%. Elias–Fano remains smaller and faster in this run
(Qwen 148,480 B and 8.35 µs for the combine map). These
measurements exclude online encoding.

Run the affine benchmark with `--block-maxima` to include both
indexed variants.
[Per-case block maxima timings](cutoff-affine-block-maxima-cuda.csv)

Additional CUDA checks covered zero cutoffs, 31/32/33 cutoffs
around the block boundary, and wide headers. Fused synthetic
combine matched the reference on the small cases.

### Invert affine prediction bounds before local search

Within a selected frame, a local ordinal `i` has rounded
token bin `base + floor(i*n/d) + error` with
`0 <= error <= 2^width - 1`. Therefore every ordinal below
`ceil(max(query-base+1-error_max, 0)*d/n)` is a predecessor,
and no ordinal at or above
`ceil(max(query-base+1, 0)*d/n)` is a predecessor. Clip both
bounds to the selected expert and block. Only the uncertain
ordinals require residual unpacking. Raw frames and zero
endpoint slopes still use the ordinary local search.

The shared-lock run started after six consecutive GPU samples
at 2–4% utilization. All 96 results recovered both stable maps
across six cases each for Qwen and Granite. Additional checks
covered empty frames, cutoffs 31/32/33 around the boundary,
wide headers, and small fused synthetic combine cases.

| Input | Predictor | Resident bytes, both | Combine map µs, maxima only | Combine map µs, prediction bounds |
|---|---|---:|---:|---:|
| Qwen, 12,288 tokens, residue 3 | Expert slope | 153,110 | 12.24 | 11.98 |
| | Endpoint slope | 152,606 | 12.99 | 13.46 |
| Granite, 2,048 tokens, residue 2 | Expert slope | 17,884 | 12.88 | 12.05 |
| | Endpoint slope | 17,990 | 13.06 | 12.48 |

Bounds helped the expert predictor by 0.8–3.3% on the paired
Qwen cases, while slowing the endpoint predictor by 0.7–5.5%.
Both predictors were faster with bounds on Granite. Elias–Fano
still combined higher compression with faster lookup in this run.
Use `--prediction-bounds` to add the indexed variants with and
without this arithmetic to the offline frame benchmark.

[Per-case prediction-bound timings](cutoff-affine-prediction-bounds-cuda.csv)

### Parallel final probes for affine blocks

The experiment uses the block maxima index and scalar binary
steps until up to four or eight candidates remain. It then
decodes those candidates in parallel and reduces their inclusive
comparisons. All candidate probes share the selected block's
header and affine span. The encoded buffers and resident bytes
are identical to the scalar maxima-only control.

RTX 3080 timing held the shared lock after six samples at 2–3%
GPU utilization. All 120 results reproduced both stable maps.
The width-8 variant also passed tests with zero cutoffs,
31/32/33 cutoffs and wide headers, and exact fused combine on
small synthetic cases. These medians cover six cases for each
model and predictor.

| Input | Predictor | Scalar combine map (µs) | Four probes (µs) | Eight probes (µs) |
|---|---|---:|---:|---:|
| Qwen, 12,288 tokens, residue 3 | Expert slope | 8.59 | 9.97 | 15.57 |
| | Endpoint slope | 9.10 | 10.66 | 15.74 |
| Granite, 2,048 tokens, residue 2 | Expert slope | 5.07 | 5.15 | 5.66 |
| | Endpoint slope | 5.50 | 5.41 | 5.60 |

Parallel probes did not consistently improve lookup. Qwen's
combine map was slower in every paired case. The base branch
retains scalar lookup. Apply the experiment patch to
`8a414a6` and run the affine benchmark with
`--parallel-leaves 4 8` to repeat the same-run comparison.
The test uses prebuilt frames and excludes online encoding.

[Per-case probe timings](cutoff-affine-leaf-cuda.csv) ·
[Experiment patch](cutoff-affine-leaf-experiment.patch)

### Bidirectional Elias–Fano zero scans

The decoder uses the next zero sample when a bucket is in the second
half of a sampled interval and that sample exists. The reverse scan
includes the zero at the next sample, then takes the two zeros delimiting
the bucket. The last sampled interval always scans forward. Both
decoders use the same encoded buffers and sample positions.

The CPU model matched stable routing in all 150 cases across residues
1–5 and intervals 8, 16 and 32. At interval 16, the median of per-case
mean high-stream reads for Qwen 12,288-token residue 3 fell from 2.013
to 1.581, and the worst case fell from 11 reads to 7. For Granite
2,048-token residue 2, the corresponding counts fell from 1.591 to
1.340 and from 4 to 3. These counts cover word reads per query. The GPU
cost also includes lane direction selection and bit reversal.

RTX 3080 timing held the shared GPU lock after six preflight samples at
3–4% utilization. The five formats reproduced both stable maps in all
90 rows. The table gives medians over six cases per input and residue.
Select materializes the FC1 input map and rank materializes the combine
map. The timings cover those lookup kernels.
Another 42 CUDA graph replays with changed synthetic routing matched
stable maps and the forward decoder's fused combine output at intervals
8, 16 and 32, including inputs with only one sample.

| Input | Residue bits | EF16 resident bytes | EF16 peak preparation bytes | Select forward → bidirectional (µs) | Rank forward → bidirectional (µs) |
|---|---:|---:|---:|---:|---:|
| Qwen, 12,288 tokens | 2 | 148,480 | 174,080 | 15.008 → 14.384 | 13.936 → 13.312 |
| Qwen, 12,288 tokens | 3 | 148,480 | 174,080 | 13.616 → 12.432 | 12.320 → 10.624 |
| Granite, 2,048 tokens | 2 | 17,024 | 18,432 | 9.888 → 9.968 | 9.520 → 9.632 |

At residue 3, the bidirectional decoder improved both Qwen maps in all
six pairs. At residue 2 the changes varied by case. For Qwen residue 3,
`dense4` took 8.688 µs for select and 5.968 µs for rank at 191,488
resident bytes. For Granite, `dense4` took 6.272 and 5.936 µs at
16,768 bytes. The bidirectional decoder is opt-in through
`prepare_windowed_inverse(..., ef_cutoffs=16, ef_bidirectional=True)`.

Use `check_cutoffs` with `--granite MODEL CORPUS --bidirectional-stats`
to reproduce the per-query counts and `bench_sparse_cutoffs` with
`--qwen-rank-bits 2 3 --granite MODEL CORPUS --granite-rank-bits 2
--ef-bidirectional --timing` for GPU timings. Both commands accept the
Qwen trace as their positional input.

[CPU word-read counts](cutoff-ef-bidirectional-cpu.csv) ·
[RTX 3080 paired timings](cutoff-ef-bidirectional-cuda.csv)

#### FC1 and fused combine on RTX 3080

The Granite run used the checkpoint's weights, hidden states, router
probabilities and top-k experts for two 2,048-token windows and three
layers. FC1 includes temporary token map materialization and the
grouped projection. Combine reads identical FC2 rows across formats.
Total includes route preparation, both expert projections and combine.
All 48 rows passed bitwise comparisons at FC1, the expert output,
combine and total. The GPU lock was held throughout each run, with
six preflight samples at 2–5% utilization across runs.

| Granite layout, residue 2 | Resident index (B) | Peak preparation allocation (B) | FC1 (µs) | Fused combine (µs) | Total (µs) |
|---|---:|---:|---:|---:|---:|
| Forward EF16 | 17,024 | 18,432 | 635.65 | 59.97 | 1,030.46 |
| Bidirectional EF16 | 17,024 | 18,432 | 636.98 | 59.84 | 1,047.93 |
| Dense sampled cutoff bitmap (dense4) | 16,768 | 18,432 | 630.78 | 57.98 | 1,037.57 |

Values are medians over the six Granite cases. The EF16 total changed
by −3.00% to +3.65% across paired cases, with no consistent speedup.

The Qwen benchmark used six captured 12,288-token routes, residue 3,
synthetic FP16 expert outputs of width 2,048 and uniform probabilities.
It times fused combine. The four-tile configuration shares one lookup
across four column tiles. All 72 rows matched stable-sort combine at
zero tolerance. Both EF16 variants used 148,480 bytes, 22.5% below the
dense bitmap's 191,488 bytes.

| Qwen fused combine layout | Column tiles per lookup | Run 1 median (µs) | Run 2 median (µs) |
|---|---:|---:|---:|
| Forward EF16 | 1 | 664.38 | 662.59 |
| Bidirectional EF16 | 1 | 662.14 | 663.74 |
| Dense sampled cutoff bitmap (dense4) | 1 | 661.37 | 659.84 |
| Forward EF16 | 4 | 648.00 | 648.19 |
| Bidirectional EF16 | 4 | 647.87 | 647.87 |
| Dense sampled cutoff bitmap (dense4) | 4 | 645.25 | 645.31 |

The change in Qwen median fused combine time from scanning in both
directions stayed below 0.4% in both runs. The smaller Qwen route
remains competitive in fused combine, even though the standalone map
latencies differ more.

Reproduce Granite with `bench_bitmap MODEL CORPUS OUTPUT --sizes 2048
--quotient-bits 2 --bitmap-cutoffs 4 --ef-cutoffs 16 --ef-bidirectional
--batched-timing`. Reproduce either Qwen run with
`bench_qwen_cutoff_combine QWEN_TRACE --hidden 2048 --ef-bidirectional`.
Run each under the shared RTX 3080 lock.

[Granite layer timings](cutoff-ef-bidirectional-granite-layer.csv) ·
[Qwen fused combine timings](cutoff-ef-bidirectional-qwen-combine.csv)

### Missing cutoff keys and ranked runs in local groups

The CPU encoder partitions rounded cutoff keys into groups of 128
or 256. A two-bit mode selects present keys, a bitmap, missing keys,
or runs. A missing-key group computes rank by subtracting the
number of holes up to the queried bin from the length of that
prefix. A run stores its first bin, last bin, and preceding
population in three bytes. The decoder finds the latest run start
and counts only through that run's end.

The tag shares a directory entry with the global cutoff prefix
and byte offset. The following entry supplies the end offset.
Entries use 32 bits through 8,191 cutoffs and 64 bits above that.
The final sentinel participates in the reported directory size.
For a cutoff universe of size U and K stored cutoffs, the payload
is bounded by the minimum of K, U−K and the total local bitmap
payload capacity. This follows by summing the independent present,
missing and bitmap bounds, and the bound uses only the route shape.

The original Roaring paper proposed storing zero positions in very
dense containers. Roaring+Run represents consecutive integers by
their start and length. Here the group prefix and each run's local
prefix support direct inclusive rank over the rounded routing
cutoff keys. The CPU comparison uses the same directory and
bitmap payload layout for its two-mode baseline.
[Roaring and zero positions](https://arxiv.org/abs/1402.6407) ·
[Roaring+Run](https://arxiv.org/abs/1603.06549)

Both stable maps matched in all 1,770 CPU rows. Compared with
present lists and local bitmaps alone, missing keys or runs
reduced payload in 18 of 240 Qwen configurations, by at most
17 bytes, and in 7 of 60 Granite configurations, by at most
28 bytes. Each comparison holds group size and residue width
fixed. The synthetic cases include uniform and clustered
routing, fully populated routes and a short final group.

RTX 3080 timing used pre-encoded payloads and directories under the
shared GPU lock after six samples at 0–3% utilization. All 228 rows
matched both stable maps. Another 36 CUDA cases checked every key
in the group universe across all four modes, and six fused combine
checks matched stable-sort output. Timing covers FC1 and combine
map materialization. The encoder builds the variable payload on
the CPU, so online CUDA preparation time and peak are unmeasured.

| Input, 256-key groups | Residue bits | Best same-run global storage control (B / combine map µs) | Local missing keys and runs (B / combine map µs) |
|---|---:|---:|---:|
| Qwen, 12,288 tokens | 3 | EF32, 147,712 / 8.22 | 159,972 / 5.89 |
| Granite, 2,048 tokens | 2 | Dense8, 16,640 / 7.52 | 16,938.5 / 12.46 |
| Synthetic, 28 of 30 experts | 2 | Dense8, 52,336 / 3.58 | 51,789 / 4.08 |
| Synthetic, 28 of 29 experts | 2 | Dense8, 52,264 / 3.52 | 51,277 / 3.97 |
| Synthetic, all 32 experts | 2 | Dense8, 59,648 / 13.50 | 57,993 / 9.06 |

These are medians over three Qwen layers from one window, six
Granite cases and four cases per synthetic density. On Qwen,
dense8 uses 188,416 bytes and takes 4.90 µs for the combine map.
At 28 of 29 experts, the payload reaches its capacity bound,
so a shape-sized allocation preserves the storage saving.
With all experts selected, a specialized mapping
can derive the stable row from the expert and token alone.
The all-expert row above measures the generic cutoff path.

Run `bench_cutoff_group_runs QWEN_TRACE --granite MODEL CORPUS`
for CPU validation. Add `--cuda` under the RTX 3080 lock to
repeat the GPU lookup benchmark.

[CPU sizes and mode counts](cutoff-local-missing-runs-cpu.csv) ·
[RTX 3080 lookup results](cutoff-local-missing-runs-cuda.csv)

### Equal-key-range Elias–Fano partitions

Composite cutoff keys are partitioned into equal ranges. The key
directly determines the directory entry. Each range chooses the
lower-bit width that minimizes its aligned low words, unary high
words and zero directory at interval 32. The trimmed variant
shifts the local universe to its first cutoff and ends it at its
last cutoff. Queries outside those edges can take zero or the
full local population without searching the payload.

The directory uses four 32-bit words per range for the payload
offset, preceding key count, packed edges and low width. The
next entry supplies the following key count. A sentinel provides
that count for the final range. Each non-empty range concatenates
word-aligned lows, highs and samples. The sample positions use 16
bits if the high stream fits and 32 bits otherwise. All of these
buffers contribute to the resident byte count.

Partitioned Elias–Fano previously used fixed or variable numbers
of sequence elements per partition, with an index of endpoints
for search. This prototype uses fixed ranges of composite routing
keys so lookup can index the directory by arithmetic.
[Ottaviano and Venturini, Partitioned Elias–Fano Indexes](https://pages.di.unipi.it/rossano/assets/pdf/papers/SIGIR14.pdf)

Both maps matched in all 1,350 CPU rows. With 16,384-key ranges
at Qwen residue 1, the median route size moved from 160,768 bytes
for global EF32 to 158,464 bytes for fixed ranges and 158,072 bytes
for trimmed ranges. The trimmed saving ranged from 1,364 to
3,328 bytes across six cases. After sweeping residue widths,
the smallest median on aggregated Qwen stayed with global EF32
at residue 2 (146,944 bytes). The best partitioned median was
147,100 bytes with trimmed 65,536-key ranges. On Granite, the
best partitioned median was 16,800 bytes against 16,768 for
global EF32.

All 234 RTX 3080 rows matched both maps. Another 32 exhaustive
predecessor checks covered small and empty ranges, negative
queries, and both sample widths. The timing run used the shared
GPU lock following six 3% preflight samples. It used CPU-built
partitions and times map materialization. Online GPU preparation
and peak allocation were outside this measurement.

| Input | Residue bits | Global EF32 (B / combine map µs) | Trimmed 16,384-key ranges (B / combine map µs) | Bidirectional EF16 (B / combine map µs) |
|---|---:|---:|---:|---:|
| Qwen, 12,288 tokens | 1 | 160,768 / 9.81 | 158,072 / 9.10 | 166,912 / 7.07 |
| Qwen, 12,288 tokens | 2 | 146,944 / 9.10 | 147,558 / 8.66 | 148,480 / 7.06 |
| Qwen, 12,288 tokens | 3 | 147,712 / 7.55 | 148,124 / 7.84 | 148,480 / 6.34 |
| Granite, 2,048 tokens | 2 | 16,768 / 10.03 | 16,800 / 11.18 | 17,024 / 8.88 |

The table uses six cases per model. On Qwen residue 1, the paired
combine changes range from −13.1% to +8.1%. At residue 3,
global EF32 produces the smaller representation and faster
combine map in all six comparisons. The GPU decoder remains
in the experiment patch.

Run `python -m experiments.compact_moe_route.bench_key_partition_cutoffs
QWEN_TRACE --granite MODEL CORPUS` for CPU validation. Apply the
experiment patch from the repository root, then add `--cuda`
and run the same command under the RTX 3080 lock for GPU timing.

[CPU resident sizes](cutoff-ef-key-partition-cpu.csv) ·
[RTX 3080 timings](cutoff-ef-key-partition-cuda.csv) ·
[Experiment patch](cutoff-ef-key-partition-experiment.patch)

### Packed low-value probes in Elias–Fano lookup

For low widths of three through eight bits, a 32-bit window
can hold four complete low fields. The decoder reads one or two
words to align that window, compares its fields in parallel
using guard bits, and counts the matching fields with popcount.
The eight-probe variant applies the same comparison to the next
four fields. If every probe matches, binary search continues in
the remaining sorted suffix. Both variants reuse the EF16
encoded buffers and zero samples. The two-bit Granite low
fields continue to use their existing packed comparison.

This applies the broadword technique to the low fields of the
rounded routing cutoff stream. Vigna used broadword operations
for rank, select and Elias–Fano predecessor structures.
[Vigna, Broadword Implementation of Rank/Select Queries](https://vigna.di.unimi.it/papers.php)

The three shared-lock RTX 3080 lookup runs each followed six
preflight samples at 2–4% GPU utilization. All 450 rows matched
stable expert ends and both maps. Direct CUDA tests compared
786,432 generated queries across widths 3–8 with scalar
counts, and 48 fused combine checks matched the stable reference
on one Qwen route and five synthetic densities.

The following medians use six cases per input in each of the two
runs with eight-probe variants. All EF16 variants used identical
resident and peak preparation byte counts within each input.

| Input | Residue bits | EF16 resident / preparation peak (B) | Combine map run 2, bidirectional → eight probes (µs) | Combine map run 3, bidirectional → eight probes (µs) |
|---|---:|---:|---:|---:|
| Qwen, 12,288 tokens | 2 | 148,480 / 174,080 | 7.055 → 6.975 | 6.941 → 6.640 |
| Qwen, 12,288 tokens | 3 | 148,480 / 174,080 | 6.080 → 5.789 | 5.968 → 5.808 |
| Granite, 2,048 tokens | 2 | 17,024 / 18,432 | 7.120 → 7.120 | 3.120 → 3.120 |

With a two-bit Qwen residue and bidirectional search, eight probes
improved combine-map time in all 12 case/run pairs, by 0.5–13.0%.
With a three-bit residue, eight of 12 pairs improved. The change
to the four-probe and forward-only configurations was mixed.
Absolute times varied between runs. Use paired comparisons.

A separate Qwen fused combine benchmark used width-2,048 synthetic
expert rows and the same routes and equal weights across formats.
All 48 rows matched the stable reference. At four column tiles per
lookup, the bidirectional median shifted from 647.744 to 647.094 µs
with eight probes. At one tile it shifted from 669.760 to 665.976 µs.
The per-case differences varied in direction.

The preparation API takes the optional `ef_low_probes=4` or
`ef_low_probes=8` with `ef_cutoffs`. Reproduce lookup comparisons
with `bench_sparse_cutoffs QWEN_TRACE --qwen-rank-bits 2 3 --granite
MODEL CORPUS --granite-rank-bits 2 --ef-packed-head --timing`.
Use `bench_qwen_cutoff_combine QWEN_TRACE --ef-bidirectional
--ef-low-probes 8` for the fused comparison. Hold the shared RTX
3080 lock for both.

[RTX 3080 lookup runs](cutoff-ef-packed-low-cuda.csv) ·
[Qwen fused combine timings](cutoff-ef-packed-low-qwen-combine.csv)

### Narrow samples storing preceding cutoff counts

A sample at one past the j-th zero has position j plus the
number of ones before that zero. Since every one represents
a stored cutoff, subtracting the known zero ordinal bounds each
sample by the cutoff count. Lookup adds the ordinal back to
recover the same bit position, including when scanning backwards
from the next sample. The zero sentinel still encodes position zero.

The GPU builder uses 16-bit counts when positions need 32 bits
and the cutoff count fits in 16. It uses 8-bit counts for at most
255 cutoffs. With this option, routes that fit neither narrower
width use their existing positions. The high and low streams and
sample spacing are identical to the corresponding position format.
Folly's Elias–Fano skip pointers also store preceding one counts
for regularly sampled zeros. The GPU adaptation uses the smaller
field only when the route shape guarantees it, and resumes the
existing forward or bidirectional scan from the reconstructed position.
[Folly Elias–Fano encoder](https://github.com/facebook/folly/blob/main/folly/compression/elias_fano/EliasFanoCoding.h)

The RTX 3080 benchmark held the shared lock after six 4% utilization
samples. All 216 rows reproduced both stable maps and expert ends.
Another 42 CUDA checks verified the reconstructed sample positions
and both maps at cutoff counts around 255 and 65,535, at intervals
8, 16 and 32 in both directions.

| Qwen, 12,288 tokens, residue 1 | Sample interval | Resident bytes, position → count | Preparation peak bytes, position → count | Combine map µs, position → count |
|---|---:|---:|---:|---:|
| Bidirectional EF with eight packed probes | 8 | 179,200 → 166,912 | 204,800 → 192,512 | 6.944 → 7.264 |
| | 16 | 166,912 → 160,768 | 192,512 → 186,368 | 7.264 → 7.408 |
| | 32 | 160,768 → 157,696 | 186,368 → 183,296 | 8.480 → 8.592 |

The table reports medians of six cases. At equal resident and
peak bytes, the interval-16 count directory beat the interval-32
position directory in all six Qwen residue-1 combine-map comparisons.
For the tested Qwen residue widths 2–3 and Granite residue 2,
the positions already fit in 16 bits, so both options select
the position path.

A second locked run added uniform and clustered synthetic routing
at top-8 and 16, 32, 64, 128, 224 and 256 experts. Preflight was
3–4% and all 324 rows matched both maps. It repeated the equal-byte
Qwen comparison, with the interval-16 counts again faster in all
six cases. The two runs of those six Qwen cases had median combine
map times of 8.480 → 7.408 µs and 7.648 → 6.944 µs at 160,768 bytes.
In the synthetic residue-2 sweep, the 224-expert shape alone
needed 32-bit positions because its Elias–Fano bucket count crosses
the threshold. At interval 16, counts there dropped the route
from 155,264 to 149,888 bytes, with combine-map time moving from
5.280 to 5.341 µs (median of the two cases).

The fused combine runs used Qwen routing, width-2,048 synthetic
expert rows and equal weights. All 120 results matched exactly.
At residue 1 and interval 16, the four-column-tile median was
649.216 µs with positions and 648.768 µs with counts. The storage
saving carried through, while per-case fused timings showed no
consistent improvement.

Use `ef_count_samples=True` with `prepare_windowed_inverse`.
Reproduce the lookup comparison with
`bench_sparse_cutoffs QWEN_TRACE --qwen-rank-bits 1 2 3 --granite
MODEL CORPUS --granite-rank-bits 2 --ef-count-samples --timing`.
Add `--count-density-sweep` and use Qwen widths 1 and 2 for the
density run. For fused combine, use `bench_qwen_cutoff_combine
QWEN_TRACE --rank-bits 1 --ef-bidirectional --ef-low-probes 8
--ef-count-samples`. Hold the shared GPU lock during measurements.

[Actual route lookup results](cutoff-ef-count-samples-cuda.csv) ·
[Density sweep](cutoff-ef-count-samples-density.csv) ·
[Qwen fused combine](cutoff-ef-count-samples-combine.csv)

### Grouped Elias–Fano sample differences

Groups of eight samples store the first cutoff count as a
16-bit base. Every later sample stores an eight-bit difference.
Groups with any difference of 256 or more also use one 32-bit
word for the high nibbles. A 32-bit header has room for the base,
one-based patch index and the second sample's low byte. The first
sample's difference is zero, and samples two through seven
occupy six further bytes. The byte region is padded to a word.

Each group with a patch accounts for at least 256 cutoffs in a
disjoint interval of the monotone count sequence. A shape with
K cutoffs therefore reserves at most floor(K/256) patch words.
Distinct cutoff keys also bound a group's largest difference by
seven times the sample interval times the number of possible
lows in a bucket. The builder uses grouped differences when that
bound fits 12 bits and the shape-sized directory is smaller
than ordinary counts. A GPU scan assigns the patch indices
without a host length read. The layout follows frame-of-reference
coding with patches, applied to sampled zero positions with a
shape-derived capacity and random access to each sample.
[Lemire and Boytsov, SIMD integer compression](https://arxiv.org/abs/1209.2137)

The CUDA tests covered partial groups, a batch with 255 patches,
counts near the 16-bit limit, forward and bidirectional lookup,
and reuse of the same CUDA graph with changing sample values.
All 42 checks matched the scalar counts or stable routing maps.

All 462 lookup rows reproduced both maps and expert ends. The
first locked run included Qwen residue 1 and held temporary tile
checkpoint buffers until after packing. The second run includes
the density sweep and frees these buffers after the tile encoder.
It retains the same preparation allocation peak on all Qwen and
Granite pairs in the table. The two runs each passed six GPU
preflight samples, at 3–5% and 2–3% utilization, respectively.

| Second run, counts → grouped | Interval | Resident bytes | Preparation peak bytes | Graph prepare (µs) | FC1 map (µs) | Combine map (µs) |
|---|---:|---:|---:|---:|---:|---:|
| Qwen, residue 2 | 8 | 151,552 → 149,628 | 177,152 → 177,152 | 26.78 → 28.93 | 8.19 → 8.13 | 7.58 → 7.54 |
| Qwen, residue 2 | 16 | 148,480 → 147,708 | 174,080 → 174,080 | 23.30 → 24.99 | 8.62 → 8.46 | 8.10 → 7.98 |
| Qwen, residue 3 | 8 | 150,016 → 149,052 | 175,616 → 175,616 | 23.06 → 24.93 | 7.87 → 7.65 | 7.15 → 6.83 |
| Granite, residue 2 | 8 | 17,536 → 17,212 | 18,944 → 18,944 | 14.13 → 15.97 | 4.18 → 3.95 | 3.94 → 3.74 |
| Granite, residue 2 | 16 | 17,024 → 16,892 | 18,432 → 18,432 | 13.78 → 15.55 | 4.10 → 4.21 | 3.90 → 4.01 |

Each median covers six cases. With interval 8, the Qwen residue-3
and Granite residue-2 combine maps improved in all 12 paired
measurements across the two runs for each input. The extra packing
stage increased graph preparation time. In the synthetic residue-2
interval-8 sweep, savings were 1,924 bytes at five densities and
3,652 bytes at 224 experts. Lookup changes varied by density and
routing pattern.

The fused benchmark used Qwen routes, width-2,048 synthetic expert
rows and equal probabilities. All 72 rows reproduced exact output.
At residue 3 and interval 8, the median with one column tile rose
from 661.888 to 664.446 µs. With four tiles it moved from 647.670
to 647.612 µs, with per-case changes in both directions.

Use `ef_grouped_samples=True` in `prepare_windowed_inverse`.
Repeat the lookup sweep with `bench_sparse_cutoffs QWEN_TRACE
--qwen-rank-bits 2 3 --granite MODEL CORPUS --granite-rank-bits 2
--ef-grouped-samples --count-density-sweep --timing`. Repeat fused
combine with `bench_qwen_cutoff_combine QWEN_TRACE --rank-bits 3
--ef-interval 8 --ef-bidirectional --ef-low-probes 8
--ef-grouped-samples`. Hold the shared RTX 3080 lock.

[Initial lookup timings](cutoff-ef-grouped-samples-initial.csv) ·
[Lookup and density sweep](cutoff-ef-grouped-samples-density.csv) ·
[Qwen fused combine](cutoff-ef-grouped-samples-combine.csv)

### Fused construction of grouped samples

The fused builder keeps the 16-bit sample counts in one CUDA
thread block's shared memory. The prefix scan over high-stream
words gives the zero ordinals. Each word writes the sampled
counts it owns into shared memory. After synchronization, the
same block packs groups of eight and assigns the patch indices.
The output layout, shape-sized capacity and lookup kernel are
shared with the two-stage builder. The fused builder skips the
temporary global count array and the second kernel launch.
[Triton Gluon shared memory API](https://triton-lang.org/main/gluon/api/generated/triton.experimental.gluon.language.shared_memory_descriptor.html)

All 162 rows in the locked Qwen and Granite lookup comparison
matched expert ends and both stable maps. The preflight samples
were at 3%. Another 60 CUDA graph replays matched both maps
after switching between uniform and concentrated routing. Across
the 24 configurations that used the fused builder, decoded sample
positions also matched the ungrouped directory after each replay.

| Input | Interval | Preparation peak, two-stage → fused (B) | Graph preparation, two-stage → fused (µs) |
|---|---:|---:|---:|
| Qwen, residue 2 | 8 | 177,152 → 175,616 | 25.248 → 25.327 |
| Qwen, residue 2 | 16 | 174,080 → 173,568 | 21.936 → 21.326 |
| Qwen, residue 3 | 8 | 175,616 → 175,104 | 21.824 → 20.539 |
| Qwen, residue 3 | 16 | 174,080 → 174,080 | 20.128 → 18.880 |
| Granite, residue 2 | 8 | 18,944 → 18,944 | 20.256 → 18.928 |
| Granite, residue 2 | 16 | 18,432 → 18,432 | 19.664 → 18.336 |

Values are medians over six cases. On Qwen residue 3 and interval 8,
the fused grouped format retained 149,052 bytes, 964 fewer than
plain samples at the same interval. The fused preparation median
was 0.332 µs above the plain-sample median.

The density sweep added uniform and clustered top-8 routing
across six expert counts. All 324 rows matched the reference
maps. The Qwen residue-3 interval-8 graph preparation result
repeated in all six cases. Its medians were 21.760 → 20.448 µs.
For synthetic residue 3, fusion reduced the interval-8
preparation time in 11 of 12 cases and the interval-16 time in
12 of 12. The Qwen residue-2 interval-8 preparation time was
similar across both runs. The density sweep held the shared
GPU lock after six utilization samples at 0–3%.

The Qwen preparation-plus-combine run used six actual routes,
synthetic FP16 expert rows of width 2,048 and equal weights.
All 84 rows matched exact combine output. With four column
tiles, the two-stage and fused preparation medians including
combine were 669.952 and 668.736 µs. Every paired case was
faster by 0.1–0.6%. At one tile, the medians were 683.392 and
683.198 µs, with paired changes in both directions.

Enable the fused builder with `ef_grouped_samples=True,
ef_fused_samples=True` in `prepare_windowed_inverse`.
Reproduce the lookup experiment with `bench_sparse_cutoffs
QWEN_TRACE --qwen-rank-bits 2 3 --granite MODEL CORPUS
--granite-rank-bits 2 --ef-fused-samples --timing`. For the
density sweep, omit Granite and add `--count-density-sweep`.
For the combined timing use `bench_qwen_cutoff_combine
QWEN_TRACE --rank-bits 3 --ef-interval 8 --ef-bidirectional
--ef-low-probes 8 --ef-fused-samples --include-prepare`.
Run `check_ef_fused_samples` to verify graph replay and the
65,535-cutoff case with 15,872 samples. Hold the shared GPU
lock for these commands.

[Qwen and Granite results](cutoff-ef-fused-samples-cuda.csv) ·
[Density sweep](cutoff-ef-fused-samples-density.csv) ·
[Preparation and combine](cutoff-ef-fused-samples-prepare-combine.csv)

### Adjust the Elias–Fano low split at equal bytes

The default cutoff encoding uses the floor of log2(U/K) low
bits for K cutoffs in key universe U. With L low bits, the
streams contain K times L low bits and K plus ceil(U/2^L)
unary high bits, before word alignment. A smaller L leaves
fewer possible lows per bucket but creates more buckets in
the high stream. When the default bucket count is close to K,
subtracting one low bit removes close to the same number of
bits that it adds to the high stream. Doubling the zero-sample
interval then keeps the sample count fixed. The low split
changes how queries scan and compare values in the existing
lossless representation.
[Pibiri, The Elias–Fano coding method](https://jermp.github.io/assets/pdf/notes/elias_fano_notes.pdf)

The RTX 3080 A/B uses bidirectional zero scans, count samples
and up to eight packed low probes. All 216 rows matched stable
expert ends and both routing maps. The table gives six-case
medians with equal resident bytes and preparation allocation
peak within each row.

| Input | Default low bits / interval → smaller low bits / interval | Resident bytes | Preparation peak bytes | Graph prepare (µs) | FC1 map (µs) | Combine map (µs) |
|---|---|---:|---:|---:|---:|---:|
| Qwen residue 2 | 5 / 16 → 4 / 32 | 148,480 | 174,080 | 21.551 → 22.016 | 7.552 → 7.374 | 6.880 → 5.936 |
| Qwen residue 3 | 5 / 16 → 4 / 32 | 148,480 | 174,080 | 19.104 → 19.120 | 7.072 → 6.719 | 6.016 → 5.824 |
| Granite residue 2 | 2 / 16 → 1 / 32 | 17,024 | 18,432 | 12.448 → 12.704 | 3.680 → 3.680 | 3.552 → 3.536 |

At the same 148,480 bytes, Qwen with six low bits and interval
16 took 7.709 and 7.741 µs for the residue-2 and residue-3
combine maps. The narrower split improved both Qwen residue-2
maps in all six pairs. The residue-3 and Granite paired changes
varied by case.

The whole-layer Granite benchmark used checkpoint weights, hidden
states and router probabilities for the six 2,048-token cases.
All 60 rows matched FC1, expert output, combine and end-to-end
output bitwise. At 17,024 resident bytes, the default → narrower
split medians were 632.768 → 631.988 µs for FC1,
59.776 → 59.764 µs for combine, and 1,034.368 → 1,033.728 µs
for preparation through the final output. The paired changes
were mixed. Dense4 occupied 16,768 bytes and its whole-layer
median was 1,013.056 µs.

The Qwen preparation-plus-combine replay used actual routes,
synthetic width-2,048 FP16 expert outputs and equal probabilities.
All 72 rows matched the baseline output exactly. With four
column tiles per lookup the corresponding combined medians
were 669.248 → 673.920 µs. With one tile they were
687.168 → 688.256 µs, with improvements in some pairs and
regressions in others.

Set `ef_low_adjustment=-1` or `ef_low_adjustment=1` with
`prepare_windowed_inverse` to change the split by one bit.
The default remains the unadjusted width. An adjusted split
can increase fused-construction scratch. Shapes requiring
more than 64 KiB of sample scratch use the two-stage grouped
builder. The adjusted-split checks include zero low bits,
partial groups, both scan directions and a 262,143-cutoff
route with 32-bit samples.

Run `bench_sparse_cutoffs QWEN_TRACE --qwen-rank-bits 2 3
--granite MODEL CORPUS --granite-rank-bits 2 --ef-low-split
--timing` for lookup. Omit Granite and add `--count-density-sweep`
for the density repeat. Run `bench_qwen_cutoff_combine QWEN_TRACE
--rank-bits 2 --ef-interval 16 --ef-bidirectional --ef-low-split
--include-prepare` for Qwen preparation and combine. Run
`bench_bitmap MODEL CORPUS OUTPUT --sizes 2048 --quotient-bits 2
--bitmap-cutoffs 4 --ef-cutoffs 16 --ef-low-split --batched-timing`
for the Granite layer. Hold the shared RTX 3080 lock for the
GPU runs, including `check_ef_fused_samples`.

The locked density repeat added uniform and clustered routing at
six expert counts and matched the stable maps in all 432 rows.
Qwen residue 2 repeated the equal-byte improvement in all six
pairs, with a combine-map median of 6.752 → 5.776 µs. Across the
two runs, all 12 paired improvements were between 3.1% and 16.5%.
The narrower split also improved seven of ten equal-byte
synthetic residue-2 pairs. At 224 experts, the sample count
stayed fixed while the two streams grew by 2,304 bytes at
residue 2 and by 1,152 bytes at residue 3. At this density the
default bucket count exceeds the cutoff count enough to
break the equal-size comparison.

[Actual-route map sweep](cutoff-ef-low-split-cuda.csv) ·
[Density repeat](cutoff-ef-low-split-density.csv) ·
[Qwen preparation and combine](cutoff-ef-low-split-qwen-combine.csv) ·
[Granite layer results](cutoff-ef-low-split-granite-layer.csv)

### Local alphabets for packed assignment codes

The expert ID is the largest field in the slot-ordered quotient
route. A fixed assignment window can store ordinary expert IDs,
one packed dictionary of active experts, or separate packed
streams for frequent and infrequent experts. The encoder tries
power-of-two frequent alphabet sizes and picks the least costly
window mode. Each packed symbol carries the original row residue.
The cutoff keys and lookup still use the original expert ID.

The two-class mode stores a class bitmap and a 16-bit prefix per
64 assignments. A decoder reads the bit and uses the prefix and
popcount to index the selected stream. The dictionary maps that
stream's symbol back to an expert ID. Byte counts include the
directory, word alignment, dictionaries and both class streams.
When the complete windowed representation would be at least as
large, the encoder retains the ordinary assignment codes for the
route. Alphabet partitioning by frequency is established prior
work. Here the alphabets are window-local and each access returns
the expert and residue for the same original routing slot.
[Barbay et al., Efficient Fully-Compressed Sequence Representations](https://arxiv.org/abs/0911.4981)

All 396 CPU rows and 120 RTX 3080 lookup rows matched both maps.
A mixed-window CUDA check also exercised all three modes in one
route, a partial tail, and fused combine. The locked preflights
were at 2–3% utilization. The uniform synthetic sweep chose the
ordinary codes in all six densities at a 2,048-assignment window.
At the same window size, clustered synthetic routing saved
7,380 bytes at 128 experts, 12,476 at 224, and 10,772 at 256.
Qwen layer 0 and all six Granite routes chose ordinary codes in
both measured GPU window sizes.

| Qwen residue 2, 12,288 tokens | Window | Resident bytes, plain → local | FC1 map (µs) | Combine map (µs) | Fused combine (µs) |
|---|---:|---:|---:|---:|---:|
| Layer 19 | 2,048 | 148,480 → 140,290 | 7.584 → 8.352 | 7.312 → 8.064 | 647.544 → 650.034 |
| Layer 19 | 16,384 | 148,480 → 140,650 | 7.584 → 8.144 | 7.312 → 7.904 | 647.544 → 649.280 |
| Layer 39 | 16,384 | 148,480 → 146,448 | 6.848 → 7.456 | 6.320 → 6.976 | 647.606 → 649.600 |

Each row is the median of two route captures in the Qwen fused
run. The fused run used actual routes, synthetic FP16 expert
outputs of width 2,048 and four column tiles per lookup. All
48 outputs were exact. Separate map runs also slowed on
these recoded layers, with different absolute GPU latencies.
The experiment builds the dictionaries and payloads on CPU
before upload. Online GPU preparation and peak allocation
remain unmeasured.

Run `bench_cutoff_alphabet QWEN_TRACE --granite MODEL CORPUS
--density-sweep` for CPU validation. Add `--cuda` for lookup
timing. For the Qwen fused comparison, run
`bench_cutoff_alphabet QWEN_TRACE --cuda --combine-hidden 2048`.
Hold the shared RTX 3080 lock for the CUDA runs.

[CPU encoding sizes](cutoff-local-alphabet-cpu.csv) ·
[RTX 3080 map timings](cutoff-local-alphabet-cuda.csv) ·
[Qwen fused timings](cutoff-local-alphabet-combine.csv)

### Exact eager GPU construction of local alphabets

One kernel builds per-window expert histograms and sorts the
alphabet by count and then expert ID. It compares the aligned
sizes of plain, single-dictionary and two-class codes. A prefix
scan assigns offsets and produces two size totals. Eager
allocation reads these totals on the host. The emitter writes
the dictionaries, class bitmaps, prefixes and packed symbols.
Routes whose packed buffers would be larger take the plain path.

The first GPU builder reused the original packed expert and
residue codes as the emitter input. A second path plans before
building the cutoff route. When the plan saves space, the cutoff
builder emits a packed residue stream, and the emitter reads the
expert IDs from the router's input tensor. This avoids both the
temporary full-width code array and a redundant expert-ID pack.
When the plan does not compress or the residue tiles would be
unaligned, preparation uses the ordinary aligned route path.

The initial locked timing run checked 180 rows across Qwen,
Granite and six synthetic densities. The GPU builders matched
the CPU-packed words and both maps. For the two Qwen layer-19
residue-2 cases, the 2,048-slot GPU encoder used a median of
140,290 resident bytes, versus 148,480 for EF16. Eager prepare
included the host size read and rose from 241.497 to 516.780 µs.
Peak allocation rose from 174,080 to 290,048 bytes while the
old and new assignment arrays were both live. The optimized
residue stream removes that particular allocation overlap.

The separate-residue path matched the CPU words and stable maps
in all 96 allocation-only Qwen rows. Its layer-19 residue-2
medians were as follows.

| Builder | Window size (assignments) | Resident route (B) | Peak preparation allocation (B) |
|---|---:|---:|---:|
| EF16 | | 148,480 | 174,080 |
| Online alphabet, full-width temporary | 2,048 | 140,290 | 290,048 |
| Online alphabet, separate residues | 2,048 | 140,290 | 191,744 |
| Online alphabet, full-width temporary | 16,384 | 140,650 | 268,544 |
| Online alphabet, separate residues | 16,384 | 140,650 | 170,240 |

The narrower intermediate reduced the preparation peak by
98,304 bytes at either window size. At 16,384 assignments,
the resulting peak came in 3,840 bytes below EF16. Tests with
mixed window modes and a partial tail matched CPU encoding,
both maps and fused combine on 12 variants. Other checks
exercised small alphabets and a route with tile alignment
that selects the full-width path. Utilization stayed above the
quiet-run threshold during the attempts to retime the
separate-residue variant. Its timing cells remain empty.

Use `prepare_alphabet_cutoffs(..., separate_residues=True)` for
the narrower intermediate. The benchmark is
`bench_cutoff_alphabet QWEN_TRACE --granite MODEL CORPUS
--density-sweep --cuda --online`. To reproduce the allocation
table, omit Granite and the density sweep and add
`--allocation-only`. Run `check_alphabet_builder` for the
mixed-window and alignment checks. Hold the shared RTX 3080
lock for all CUDA runs.

[Initial online timings](cutoff-local-alphabet-online.csv) ·
[Separate-residue allocation checks](cutoff-local-alphabet-residue-allocation.csv)

### Fixed-capacity local alphabets under CUDA graph replay

The fixed-capacity encoder reserves one assignment buffer at the
ordinary packed size plus a four-byte header. After the GPU
prefix scan, the emitter reads the size totals on device and
decides whether the attempt saves space. If it does, the buffer
holds the packed symbols followed by their directory. Otherwise
the buffer holds ordinary packed assignments. A zero header
selects the ordinary lookup path. A nonzero header gives the
directory's word offset. Both paths share the Elias–Fano cutoff
stream and can switch within one captured graph as the IDs
change.

The buffer can hold ordinary codes for any supported input. This
removes the size synchronization from graph preparation. The
capacity reservation still counts as resident memory even for a
shorter packed payload. The benchmark reports the reservation
and the used bytes separately. Exact eager allocation is the
path that releases the unused space.
[PyTorch CUDA graph constraints](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs)

Sixteen CUDA graph replays across both window sizes and residue
widths 2–3 switched between raw, mixed and narrow assignments.
The header and packed words matched the CPU reference. Both
maps and fused combine also matched, including the partial
last window.

| Qwen layer 19, residue 2 | Resident capacity (B) | Used route bytes (B) | Eager preparation peak (B) |
|---|---:|---:|---:|
| Plain EF16 | 148,480 | 148,480 | 174,080 |
| Exact eager alphabet, 2,048 slots | 140,290 | 140,290 | 191,744 |
| Fixed-capacity alphabet, 2,048 slots | 148,484 | 140,294 | 200,192 |
| Exact eager alphabet, 16,384 slots | 140,650 | 140,650 | 170,240 |
| Fixed-capacity alphabet, 16,384 slots | 148,484 | 140,654 | 178,176 |

Values are medians from the two captured routes. The additional
four bytes are the in-buffer header. The 16,384-slot format left
7,830 bytes unused in its fixed-capacity route.

Use `prepare_alphabet_cutoffs(..., separate_residues=True,
bounded=True)` to capture and replay preparation. Run
`check_alphabet_builder` for the changing-input graph checks.
Add `--bounded` to the `bench_cutoff_alphabet --cuda --online`
comparison to include bounded preparation and the used-byte
column. Add `--allocation-only` for the correctness and
allocation run without timing. Hold the shared GPU lock.

All 300 allocation-only rows reproduced both stable routing maps
and the CPU-packed words. In the 60 fixed-capacity rows, 16 of
24 Qwen variants, five of 24 synthetic variants, and zero of
12 Granite variants fit a shorter payload. Across all 60 rows,
the reserved capacity was ordinary EF16 plus four bytes, while
used route bytes matched exact allocation plus four bytes.

The GPU utilization checks did not sustain the quiet-run
threshold for timing. This dataset records allocations and
correctness. The benchmark's eager and graph timing modes remain
available once the GPU is quiet.

[Fixed-capacity allocation and lookup checks](cutoff-local-alphabet-bounded-allocation.csv)

### Two-level frequency partitions for slot assignments

Within a window, sort active experts by assignment frequency. Split the
ordered dictionary at a boundary where one side has a power-of-two
alphabet size. At each branch, a bitmap selects the child and a 16-bit
population sample for each 64 assignments supports rank in either child.
The leaf packs its local expert code with the row residue and uses the
window dictionary to recover the expert. The planner compares the
serialized cost at depths zero through two. The costs include the
dictionary, node descriptors, rank samples and word padding. It can fall
back to ordinary packed codes for individual windows or the entire route.

Frequency-based alphabet partitioning and bitmap rank traversal have
precedent. This experiment applies them to fixed slot order with the
row residue packed into each leaf and the same Elias–Fano cutoff
stream for both encodings. The planner runs offline on the CPU. The
CUDA lookup can read up to two branch bitmaps and their rank samples
before reading the leaf code and dictionary.
[Alphabet partitioning](https://arxiv.org/abs/0911.4981) ·
[Wavelet trees and bitmap rank](https://arxiv.org/abs/1405.1220)

| Qwen route, 12,288 tokens, 16,384 slots per window, residue 2 | Flat route (B) | Depth-two route (B) | Savings (B) |
|---|---:|---:|---:|
| Layer 19, offset 64 | 140,628 | 138,308 | 2,320 |
| Layer 19, offset 256 | 140,672 | 138,860 | 1,812 |
| Layer 39, offset 64 | 146,468 | 145,516 | 952 |
| Layer 39, offset 256 | 146,428 | 145,452 | 976 |

At 16,384 slots the depth-two format saved 940–2,324 bytes in
eight of the twelve Qwen offset, layer and residue combinations.
The four layer 0 combinations tied. Granite and synthetic cases
tied at this window size. At 2,048 slots, the tree won no cases.
One level alone also won no cases at either window size.

All 120 CPU comparisons preserved both stable maps. All 120 RTX 3080
comparisons preserved both maps and matched materialized fused combine
bit for bit at width 128 in FP16. The CPU CSV counts assignment and
directory bytes. The CUDA CSV counts the complete route, including the
common cutoff and select data. CUDA and CPU each capture their own Granite
routes. The GPU quietness check did not pass, so the CUDA results cover
bytes and correctness. Preparation time and peak, FC1 timing and fused
combine timing remain unmeasured for this prototype.

Run `python -m experiments.compact_moe_route.bench_alphabet_tree QWEN_TRACE
--granite MODEL CORPUS --density-sweep`. Add `--cuda` under the shared
RTX 3080 lock for the CUDA lookup checks. Add `--mixed-tail` to include
the 6,157-token route that checked two ordinary windows and two
two-level windows, including an ordinary final window of 104 slots.

[CPU comparisons](cutoff-local-alphabet-tree-cpu.csv) ·
[RTX 3080 correctness and route bytes](cutoff-local-alphabet-tree-cuda.csv)

#### Rank-sample spacing

The CPU cost model reoptimizes the same depth-two tree for a
16-bit cumulative count every 64, 128, 256, 512 or 1,024 branch
assignments. It charges the same word-aligned bitmaps, node descriptors
and dictionaries. The modeled size at 64 equals the serialized size in
all 60 comparisons. The wider spacings are storage estimates.

| Input | Slots per window | Spacing 64 wins | Spacing 256 wins | Best saving at spacing 256 (B) |
|---|---:|---:|---:|---:|
| Qwen | 2,048 | 0 of 12 | 8 of 12 | 848 |
| Qwen | 16,384 | 8 of 12 | 12 of 12 | 5,608 |
| Granite CPU | 2,048 | 0 of 6 | 0 of 6 | 0 |
| Granite CPU | 16,384 | 0 of 6 | 4 of 6 | 200 |
| Synthetic | 2,048 | 0 of 12 | 3 of 12 | 280 |
| Synthetic | 16,384 | 0 of 12 | 1 of 12 | 1,112 |

A win uses fewer assignment and directory bytes than the flat alphabet.
At spacing 256 a branch lookup may need the population counts of up to
three preceding 64-bit words within the sample group. At 512 and 1,024
the modeled savings increase in some rows, with up to seven and fifteen
preceding words per branch, respectively. The timing trade-off remains
unmeasured.

Add `--estimate-rank-spacing` to the CPU command for this table.

[CPU rank-spacing estimates](cutoff-local-alphabet-tree-rank-spacing.csv)

The 256-assignment serializer stores one prefix for four bitmap
words. CUDA loads the sampled prefix and counts the preceding
bitmap words in that group. No extra prefix data is stored.
The serializer matched every applicable size estimate in the
60-row CPU comparison. With a partial-window Qwen case included,
all 128 CPU rows preserved both stable maps and all 128 CUDA rows
also matched FP16 fused combine bit for bit at width 128.

| CUDA route, depth two, 16,384 slots per window | Cases smaller than flat | Savings on those cases (B) |
|---|---:|---:|
| Qwen | 12 of 12 | 380–5,608 |
| Granite | 4 of 6 | 40–196 |
| Synthetic | 1 of 12 | 1,112 |

At 2,048 slots the 256-assignment format won eight Qwen cases
and three synthetic cases. It used 504 more bytes than flat on
one synthetic case at that window size. Granite tied in all six
cases at 2,048 slots. The Granite CUDA routes were captured
separately from the CPU estimates.

Add `--rank-spacing 256 --mixed-tail` to the correctness commands.
With the GPU idle and the shared lock held, `--cuda --rank-spacing 256
--timing` compares EF16, flat and both tree spacings with randomized
CUDA graph replay. It instruments the FC1 token map, the reverse
rank map and the FP16 fused combine kernel. The tree builder still
plans and serializes on the host. The preflight did not sustain
six successive samples at or below 5% during the correctness run.
A later Qwen run met that threshold and measured 24 matched
conditions. Online preparation measurements remain pending.

[256-spacing CPU round trips](cutoff-local-alphabet-tree-256-cpu.csv) ·
[256-spacing RTX 3080 verification](cutoff-local-alphabet-tree-256-cuda.csv)

| Qwen layer 19, 16,384 slots per window | Median route bytes | FC1 token map (µs) | Reverse rank map (µs) | FP16 fused combine (µs) |
|---|---:|---:|---:|---:|
| EF16 | 148,480 | 7.38 | 7.14 | 88.26 |
| Flat | 140,652 | 8.08 | 7.76 | 97.71 |
| Tree, spacing 64 | 138,584 | 8.96 | 8.61 | 106.27 |
| Tree, spacing 256 | 135,300 | 9.40 | 9.10 | 110.26 |

The table takes the median across both offsets and both residue
widths. All timed paths passed the same bitwise checks. At this
layer and window size, wider sampling saved another 3,284 route
bytes at the medians and increased fused combine time by 3.75%
compared with the tree at spacing 64. These are single-run
medians from randomized graph replay. The six preflight samples
were 2%, 2%, 2%, 3%, 2% and 0%.
[RTX 3080 Qwen lookup timings](cutoff-local-alphabet-tree-256-timing-qwen.csv)

#### Shorter tree descriptors

An eight-byte window descriptor holds only the root and
dictionary offsets. Ordinary windows use the expert width
already in the route. A 12-byte branch descriptor holds the
child offsets and combines the branch tag with the assignment
count. A four-byte leaf descriptor holds the code width and
the local dictionary offset. The same bitmaps and rank samples
follow the shorter branch descriptor.

At spacing 256, all 128 CPU and 128 CUDA rows used at most as
many route bytes as the original descriptors and preserved
both stable maps. CUDA fused combine also matched bit for bit.
The serializer prices each descriptor by its actual width
before choosing the tree or ordinary packed codes.

| CUDA input, depth two | Slots per window | Cases reduced vs. original descriptors | Best additional saving (B) |
|---|---:|---:|---:|
| Qwen | 2,048 | 8 of 12 | 2,336 |
| Qwen | 16,384 | 12 of 12 | 312 |
| Granite | 2,048 | 0 of 6 | 0 |
| Granite | 16,384 | 4 of 6 | 52 |
| Synthetic | 2,048 | 5 of 12 | 1,856 |
| Synthetic | 16,384 | 1 of 12 | 312 |

Total savings over the flat alphabet reached 3,184 bytes at
2,048 slots and 5,920 bytes at 16,384 slots on Qwen. Granite
reached 248 bytes at 16,384 slots. The table excludes the mixed
Qwen partial-window check, which was also bit-exact.

Add `--compact` to the correctness or timing commands to select
these descriptors. The timing comparison then includes both
descriptor layouts at spacing 256. The dedicated timing preflight
observed 10–29% GPU utilization over 75 samples, leaving the
lookup-time difference for the shorter descriptors unmeasured.

[Short descriptor CPU verification](cutoff-local-alphabet-tree-compact-cpu.csv) ·
[Short descriptor RTX 3080 verification](cutoff-local-alphabet-tree-compact-cuda.csv)

#### Centered rank samples in branch bitmaps

Keep one 16-bit sample for each group of four 64-bit bitmap words.
The sample gives the count before the third word instead of the
count before the first. For a slot in the first half, subtract
the count from the slot through the midpoint. For a slot in the
second half, add the count from the midpoint up to the slot.
This reads the target bitmap word and at most one adjacent word,
compared with up to three adjacent words for start-of-group
samples. The short final group treats padding as zero. Changing
the sample positions does not change the tree plan, header widths,
or resident bytes.

The midpoint technique has precedent in BiRank. Here it is applied
to a 256-assignment group with a 16-bit absolute count inside each
window-local MoE branch bitmap. The GPU decoder masks the adjacent
word for inner positions and partial groups.
[BiRank and QuadRank, SEA 2026](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.SEA.2026.20)

Add `--centered` to `--compact --rank-spacing 256` to reproduce the
format. With `--timing`, the same graph replay comparison includes
the start-sampled and midpoint-sampled routes.

The 128-row CPU and 128-row RTX 3080 correctness outputs were
byte-for-byte identical to the short-descriptor CSVs above.
The two LUTs store different counts, while their serialized sizes,
tree decisions, maps and FP16 fused combine results agree.
Additional CPU checks covered 18 branch lengths around bitmap
word and sample boundaries, including a 65,536-assignment branch.

#### Eager GPU construction of centered trees

CUDA builds window histograms, sorts the dictionary by frequency
with expert ID as the tie-breaker, and costs the power-of-two
splits at each of the two levels. The planner chooses the same
splits and offsets as the host serializer. An exclusive scan
assigns window offsets, and one eager size read chooses the
ordinary EF16 route or an exact tree allocation. The tree
emitter writes the dictionaries, descriptors, bitmaps, centered
samples and leaf codes directly on the device.

The planner stores expert IDs and inverse labels in bytes and
cumulative window populations in 16-bit values. Preparation can
emit only the packed row residues from the shared cutoff builder.
In that mode the tree emitter reads expert IDs from the router,
which removes the intermediate full-width assignment buffer.
The eager path uses up to seven emitter blocks per window and
retains a host size read before exact allocation.

Use `prepare_alphabet_tree(ids, experts, rank_bits=2, window=16384)`
to build the route. Run `python -m
experiments.compact_moe_route.bench_alphabet_tree_plan QWEN_TRACE
--granite MODEL CORPUS --density-sweep --prepare-peak` under the
shared RTX 3080 lock to verify construction and record allocation
peaks. Add `--timing` for paired eager preparation timing when
the GPU is idle.

All 66 plans matched the CPU split decisions, dictionary order,
offsets and assignment sizes. This includes two planner-only
single-expert cases. The remaining 64 cases checked actual online
construction from Qwen, Granite, clustered and uniform synthetic
routes, and the mixed partial window. Both tree builders produced
the CPU-packed words. Both stable maps and the FP16 fused combine
matched across the tree, EF16, and flat routes.

| Qwen layer 19, residue 2 | Slots per window | Resident route (B) | Preparation peak (B) |
|---|---:|---:|---:|
| EF16 | | 148,480 | 174,080 |
| Flat alphabet, separate residues | 2,048 | 140,290 | 191,744 |
| Tree, full-width temporary | 2,048 | 137,268 | 312,064 |
| Tree, separate residues | 2,048 | 137,268 | 213,760 |
| Flat alphabet, separate residues | 16,384 | 140,650 | 170,240 |
| Tree, full-width temporary | 16,384 | 134,988 | 266,496 |
| Tree, separate residues | 16,384 | 134,988 | 168,192 |

Values are medians over Qwen offsets 64 and 256. Separating the
residues drops the tree preparation peak by 98,304 bytes at each
window size. The 2,048-slot mode retains more per-window planning
scratch, which still raises the peak by 39,680 bytes relative to
EF16. The 16,384-slot mode saves 13,492 resident bytes and has a
5,888-byte lower peak relative to EF16 on these medians.

[RTX 3080 eager tree construction and allocation peaks](cutoff-local-alphabet-tree-cuda-builder.csv)

#### Graph-capturable centered trees

The fixed-capacity builder reserves the ordinary assignment size
plus one 32-bit header. CUDA chooses the body format from the
planner's size totals. A zero header selects the normal packed
assignments. A nonzero header records the number of tree words in
use. Cutoffs, select data and expert ends are shared with EF16.
Window offsets are relative to the body, so the tree payload
matches the exact-size encoder word for word.

The builder uses device-side selection during capture and replay.
An arbitrary input can still require the full ordinary payload,
so a compressed replay reduces used bytes inside the arena while
the reservation stays at ordinary EF16 plus four bytes.

Use `prepare_alphabet_tree(..., bounded=True)` to select the
graph-capturable builder. Run `python -m
experiments.compact_moe_route.bench_alphabet_tree_graph QWEN_TRACE
--granite MODEL CORPUS` under the shared GPU lock. It alternates
uniform controls and trace inputs with the same captured
preparation, both maps and fused combine. The eager allocation
benchmark also accepts `--bounded --prepare-peak`. Add
`--graph-timing` to compare EF16, the fixed-capacity flat alphabet
and the fixed-capacity tree in randomized replay.

All 96 replays across 24 captures matched the exact CPU payload
and both lookup maps, including the partial-window input. The
FP16 fused combine matched bit for bit. Thirteen captures switched
between the two formats during replay, including eight Qwen,
four Granite and one synthetic capture. The unused arena tail was
zero after each replay.

| Qwen layer 19, offset 64, residue 2 | Slots per window | Reserved route (B) | Used route on trace (B) |
|---|---:|---:|---:|
| Bounded tree | 2,048 | 148,484 | 137,344 |
| Bounded tree | 16,384 | 148,484 | 134,716 |

Under the same eager allocator peak test, the bounded builder
peaked at 225,280 and 181,760 bytes for the two window sizes,
using the median of offsets 64 and 256 on layer 19 at residue 2.
The exact-size builder peaked at 213,760 and 168,192 bytes.
All 64 full-route cases reserved exactly EF16 plus four bytes.
CUDA replay times remain unmeasured for the bounded tree.

[RTX 3080 replay verification](cutoff-local-alphabet-tree-centered-graph.csv) ·
[Fixed-capacity route and allocation peaks](cutoff-local-alphabet-tree-bounded-builder.csv)

#### Fuse tree emission with a packed population scan

The original CUDA emitter launches seven blocks per window, one
per possible node. Each present node reads the window's assignments.
The fused emitter uses one block. It classifies each slot into one of
four possible leaf ranges and emits both levels from a single inclusive scan.
The input to the scan is one in the field for that slot's leaf
and zero in the other fields. At 2,048 slots, each counter occupies
12 bits. At 16,384 slots, each occupies 15 bits. All four counters
fit in a 64-bit word, and the largest population fits in its
field without carrying into the next one.

The branch ordinal is the sum of the counters under that branch.
The branch bitmap rank comes from the counters on its right side,
and each leaf code uses its own counter. The scan changes preparation
only. It emits the same centered samples, descriptors and assignment
codes, so consumers still use the same CUDA decoder.
For a complete depth-two tree, the original kernel has two scans
per branch and one per leaf. The fused kernel derives those outputs
from its one 64-bit scan.
Packed fields with carry-free cumulative sums are a standard
broadword technique.
[Vigna, Broadword Implementation of Rank/Select Queries](https://vigna.di.unimi.it/ftp/papers/Broadword.pdf)

Use `prepare_alphabet_tree(..., fused=True)` or add `--fused` to
the eager and graph verification commands. The eager benchmark
compares both emitters when that option is present. Fewer blocks and
less repeated input work can lower traffic. With six windows at
16,384 slots, one block per window also exposes less parallel work.

All 64 complete routes in the eager comparison emitted the CPU
reference words and reproduced both maps and FP16 combine. The
two emitters had equal resident bytes and preparation allocator
peaks on every pair, including fixed-capacity construction.
The fused emitter reproduced all 96 previous CUDA graph rows.
It also passed 32 additional graph replays on skewed synthetic
inputs constructed to exercise four-leaf trees at both window sizes.

[RTX 3080 fused-emitter construction and allocation checks](cutoff-local-alphabet-tree-fused-builder.csv) ·
[Fused-emitter graph checks](cutoff-local-alphabet-tree-fused-graph.csv)

#### Checkpoint FC1, FC2 and combine with centered trees

The layer benchmark passes each route through an expert-to-token
lookup, the checkpoint's fused gate/up projection and SwiGLU,
down projection, and the ordered weighted reduction. Stable
mixed-width indices serve as the bitwise reference. The benchmark
measures allocator peaks for preparation, FC1, both expert
projections, combine and the routed expert block as a whole.

Granite used captured hidden states, expert IDs and router
probabilities from WikiText-2, along with its checkpoint matrices.
All 180 rows across 12 layer captures matched the mixed-width
reference bit for bit at FC1, FC2, isolated combine and the
complete expert output. The reference's relative L2 error
against Hugging Face's eager output ranged from 0.000288 to
0.000854. Each row measures the routed experts and excludes
attention and the residual path.

| Granite method | Tokens | Metadata (B) | With retained expert IDs (B) | Prepare peak (B) | Whole routed block peak (B) |
|---|---:|---:|---:|---:|---:|
| Mixed-width stable sort | 2,048 | 65,664 | 65,664 | 677,376 | 50,397,696 |
| Bidirectional bitmap | 2,048 | 12,416 | 28,800 | 12,800 | 50,344,448 |
| Four-word dense cutoff | 2,048 | 16,768 | 16,768 | 18,432 | 50,349,056 |
| EF16 with count samples | 2,048 | 17,024 | 17,024 | 18,432 | 50,349,056 |
| Fused tree, 16,384 slots | 2,048 | 16,882 | 16,882 | 24,576 | 50,349,056 |
| Bidirectional bitmap | 4,096 | 24,704 | 57,472 | 25,088 | 100,688,384 |
| Four-word dense cutoff | 4,096 | 33,408 | 33,408 | 35,328 | 100,697,088 |
| EF16 with count samples | 4,096 | 33,920 | 33,920 | 35,840 | 100,697,600 |
| Fused tree, 16,384 slots | 4,096 | 33,546 | 33,546 | 45,568 | 100,697,600 |

The table gives medians of six captures at each size. The
16,384-slot tree compressed four cases per size. The 2,048-slot
tree fell back to EF16 on every Granite capture. The bidirectional
bitmap had the smallest metadata and incremental allocation peak at
both lengths. It consumes retained byte expert IDs. With those included,
the four-word cutoff had the smallest resident index among the listed
methods. The peak counters measure allocations above the live inputs.

```sh
flock -x /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_bitmap \
  GRANITE_MODEL WIKITEXT_PARQUET OUTPUT_CSV --sizes 2048 4096 \
  --tree-windows 2048 16384 --quotient-bits 2 --bitmap-cutoffs 4 --allocation-only
```

Omit `--allocation-only` on a quiet GPU for timings. When eager
trees are included, preparation and whole-block timing use the
same synchronized host-call protocol for all formats. The
projection and combine stages use the graph timing protocol
selected by the benchmark flags.

[Granite checkpoint route, projection and allocation checks](cutoff-local-alphabet-tree-granite-layer.csv)

The Qwen replay uses layer 19 of the official Qwen3.6-35B-A3B
checkpoint, pinned to revision `345d467b117d1fd5eda9b879a5988de9ae5f47a7`.
The downloader reads only the two expert tensor ranges, totaling
1.5 GiB in BF16, and verifies their SHA-256 digests. The benchmark
converts both matrices to FP16. It uses the public trace's actual
expert IDs. Activations and normalized top-k probabilities are
seeded synthetic inputs because the trace records only IDs.
This checks the complete routed expert block with checkpoint matrices.
The trace SHA-256 is `55128052328e6c8d6171f396788a889f89d7d3fa7d1393089bf8fa3356466fee`.
[Pinned Qwen checkpoint](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/tree/345d467b117d1fd5eda9b879a5988de9ae5f47a7) ·
[Public Qwen routing trace](https://gist.github.com/mabaeyens/de8314ba6d90e50ce46d5dd328682e4a)

All 120 Qwen rows across eight trace cases at 2,048, 4,096,
and 12,288 tokens reproduced FC1, FC2, isolated combine and the
full routed output bit for bit. At 12,288 tokens the entries
below are medians across combined-topic offsets 64 and 256.

| Qwen layer 19 method | Resident metadata (B) | Used metadata (B) | Prepare peak (B) | Whole routed block peak (B) |
|---|---:|---:|---:|---:|
| Mixed-width stable sort | 590,848 | 590,848 | 3,187,200 | 503,907,328 |
| Bidirectional bitmap | 787,456 | 787,456 | 788,480 | 504,103,936 |
| Four-word dense cutoff | 234,496 | 234,496 | 309,248 | 503,550,976 |
| EF16 with count samples | 148,480 | 148,480 | 174,080 | 503,464,960 |
| Flat alphabet, 16,384 slots | 140,650 | 140,650 | 170,240 | 503,457,536 |
| Fused tree, 16,384 slots | 134,988 | 134,988 | 168,192 | 503,451,904 |
| Bounded fused tree, 16,384 slots | 148,484 | 134,992 | 181,760 | 503,465,472 |

The exact-size fused tree saves 13,492 bytes of metadata versus
EF16 and reduces the whole-block peak by 13,056 bytes in this
comparison. The expert tensors dominate the whole-block peak.
The focused FC1 and combine allocator peaks are equal between
the tree and EF16. The bitmap retains another 98,304 bytes of
expert IDs per 12,288-token input.

```sh
python -m experiments.compact_moe_route.bench_qwen_tree_layer QWEN_TRACE CACHE_DIR --fetch-only
flock -x /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_qwen_tree_layer \
  QWEN_TRACE CACHE_DIR > OUTPUT_CSV
```

[Qwen checkpoint route, projection and allocation checks](cutoff-local-alphabet-tree-qwen-layer.csv)

#### Centered trees with a density-dependent cutoff index

The centered tree encodes the assignment's expert label and row
residue. The cutoff index answers a separate predecessor query.
The builder now supports the ordinary four-word bitmap cutoff index
with the same tree body. The mixed route feeds the recovered expert
and residue to that bitmap lookup. Its preparation can emit the
residue-only intermediate and its fixed-capacity mode still chooses
packed assignments or the tree on each replay.

`cutoff="smallest"` selects the cutoff index from exact allocation
sizes for the input shape. It requires no device-to-host read. The
dense cost includes all bitmap words and one absolute prefix for
each four words. The prefix uses 16 or 32 bits according to the
maximum cutoff count. The EF16 calculation includes its packed lows,
unary highs and zero-sample directory. Common expert ends and the
assignment payload have the same sizes under either choice.

Use `--compare-cutoffs --bounded --prepare-peak` in the tree
allocation benchmark to compare both cutoff encodings, their tree
variants and the shape-based selection. The graph verifier accepts
`--cutoff smallest` and the checkpoint layer benchmark accepts
`--tree-cutoff smallest`.

In all 68 complete routing cases, the predicted cutoff bytes
matched actual allocation. Switching the cutoff representation
changed the raw and tree routes by exactly the same byte delta.
All variants matched the assignment bodies, both maps and FP16
combine. The selection chose four-word bitmaps for all 12
Granite rows and EF16 for all 28 Qwen rows. It chose each format
on different synthetic densities. Four synthetic rows exercised
the transition from 16-bit prefixes at 65,535 cutoffs to 32-bit
prefixes above that count.

| Granite, 2,048 tokens, residue 2, 16,384-slot tree window | Resident metadata (B) |
|---|---:|
| Plain EF16 | 17,024 |
| Plain four-word cutoff | 16,768 |
| Tree with EF16 | 16,882 |
| Tree with four-word cutoff | 16,626 |

The table uses six captured routes. At this density, the cutoff
index saves 256 bytes and the tree saves another 142 bytes at
the medians. The shape-based option selects the combined format.

[Cutoff selection, byte accounting and routing checks](cutoff-local-alphabet-tree-cutoff-selection.csv)

The Granite checkpoint layer rerun with `--tree-cutoff smallest`
matched the mixed-width reference at FC1, FC2, isolated combine and
the final routed output in all 180 comparisons. The combined
representation compressed four of the six captures at each length
in a 16,384-slot window. The table reports medians across all six.

| Granite format | Tokens | Resident metadata (B) | Prepare peak (B) | Whole routed block peak (B) |
|---|---:|---:|---:|---:|
| Plain four-word cutoff | 2,048 | 16,768 | 18,432 | 50,349,056 |
| Fused tree with four-word cutoff | 2,048 | 16,626 | 24,576 | 50,349,056 |
| Plain four-word cutoff | 4,096 | 33,408 | 35,328 | 100,697,088 |
| Fused tree with four-word cutoff | 4,096 | 33,034 | 45,056 | 100,697,088 |

[Granite checkpoint comparison with cutoff selection](cutoff-local-alphabet-tree-cutoff-granite-layer.csv)

All 128 bounded fused replays with `--cutoff smallest` reproduced
the expected payload, both maps and FP16 combine. All 48 Granite
replays used smaller reserved and used byte counts than the
EF16-backed tree.
[Cutoff selection during CUDA Graph replay](cutoff-local-alphabet-tree-cutoff-graph.csv)

#### Shorten the lifetime of tree planning data

The planner uses a cumulative expert histogram to compare every
candidate split. After choosing the tree, it keeps the counts
below the chosen splits in the upper 16 bits of their plan words.
Even the 16,384-slot window fits that field. The builder releases
the full histogram before constructing the shared cutoff index
or allocating the final arena.

The plan also keeps just the expert-to-label permutation. The
emitter writes each expert ID at its label's dictionary address,
so it can construct the serialized dictionary directly from the
inverse mapping. The on-device plan format changes. The serialized
tree and the selector for EF16 versus dense cutoffs continue to use
the existing route format.

If `A` denotes the power-of-two alphabet capacity and `G` the number
of windows, live planning tensors drop by `(3A + 2)G` bytes before
allocation rounding. With 48 Qwen windows of 2,048 slots this is
36,960 bytes. With six windows of 16,384 slots it is 4,620 bytes.

| Qwen layer 19, 12,288 tokens, residue 2 | Slots per window | Previous (B) | Shortened plan lifetime (B) |
|---|---:|---:|---:|
| Live planning tensors | 2,048 | 50,408 | 13,448 |
| Exact-size preparation peak | 2,048 | 213,760 | 176,384 |
| Fixed-capacity preparation peak | 2,048 | 225,280 | 187,904 |
| Live planning tensors | 16,384 | 6,308 | 1,688 |
| Exact-size preparation peak | 16,384 | 168,192 | 163,072 |
| Fixed-capacity preparation peak | 16,384 | 181,760 | 176,640 |

Values are medians over offsets 64 and 256. Plain EF16 peaked
at 174,080 bytes. The shorter plan brings the 2,048-slot
exact-size tree to within 2,304 bytes of that peak. The
16,384-slot exact-size tree peaks 11,008 bytes below EF16.

All 70 plans matched the CPU oracle, including the recorded
split populations. All 68 complete cases reproduced the
serialized routes, both maps and FP16 combine. Relative to the
previous plan, allocator peaks fell in 36 exact-size cases and
all 68 fixed-capacity cases. The largest peak reduction was
37,376 bytes.

[Compact-plan byte, allocation and exactness checks](cutoff-local-alphabet-tree-compact-plan.csv)

The bounded fused graph check reproduced all 128 rows of the
previous cutoff-selection graph CSV, including both formats in
the same capture. Checkpoint reruns matched FC1, FC2, isolated
combine and final routed outputs in all 180 Granite rows and
30 Qwen rows. The Qwen rerun used the two 12,288-token trace
inputs, the pinned layer-19 expert weights and the same seeded
synthetic activations and probabilities.

For the tree variants, preparation peak fell by up to 2,048
bytes in Granite and by 37,376 or 5,120 bytes in Qwen, depending
on window size. Full routed-block peaks were equal in all paired
tree comparisons. Those peaks are dominated by the expert
projection allocations in these runs.

[Granite checkpoint rerun](cutoff-local-alphabet-tree-compact-plan-granite.csv) ·
[Qwen checkpoint rerun](cutoff-local-alphabet-tree-compact-plan-qwen.csv)

#### Derive tree offsets from the serialized layout

The packed window entry is one 32-bit word containing a 23-bit
body offset in words and a 9-bit active-label count. A zero count
marks ordinary assignments. A nonzero count locates the root
after the word-padded dictionary, including when all 256 labels
are active. This replaces the separate root and dictionary
offsets in the previous window descriptor.

In a branch, one 32-bit word contains the branch tag, the
15-bit assignment count and the 16-bit relative offset to its
right child. The left child follows the bitmaps and the
word-padded centered samples. At assignment count `n`, it starts
`1 + 2 ceil(n/64) + ceil(n/512)` words after the branch.
A recoded window has fewer words than its ordinary assignment
window, which takes at most 5,632 words at 16,384 slots.
The GPU planner rejects a body capacity that would exceed the
packed window offset range.

Deriving the first child from a depth-first layout has precedent
in linear bounding volume hierarchies. Here the decoder skips a
variable-length bitmap and rank directory before reaching that
child. The planner prices the one-word branch descriptor when
it chooses splits.
[Linear BVH layout in Physically Based Rendering](https://www.pbr-book.org/4ed/Primitives_and_Intersection_Acceleration/Bounding_Volume_Hierarchies)

Use `prepare_alphabet_tree(..., implicit_offsets=True)` or add
`--implicit-offsets` to the tree planner and CUDA graph benchmarks.
In the Granite checkpoint benchmark the flag is
`--tree-implicit-offsets`. The fixed-capacity graph route keeps
its ordinary allocation bound and can use fewer bytes inside it.

| Input and window, residue 2 | Previous route (B) | Packed-offset route (B) | Saving (B) |
|---|---:|---:|---:|
| Qwen layer 19, 12,288 tokens, 2,048 slots | 137,268 | 136,316 | 952 |
| Qwen layer 19, 12,288 tokens, 16,384 slots | 134,988 | 134,868 | 120 |
| Granite, 2,048 tokens, 16,384 slots | 16,626 | 16,606 | 20 |

Qwen medians cover the two combined-topic offsets with EF16.
Granite medians cover six captures with four-word cutoffs. The
CPU-only comparison also checked 104 Qwen and synthetic cases at
both tree depths. Every case recovered both stable maps and used
at most the previous number of assignment bytes.

The CUDA planner and emitter matched the CPU words and both maps
in all 68 complete routing cases. FP16 combine matched as well.
Exact-size route bytes decreased in 38 cases and tied in 30.
Two synthetic cases changed from an ordinary route to a tree
and saved only 20 or 32 bytes. Their eager preparation peaks rose
by 14,336 or 2,048 bytes respectively. The other cases did not
show a preparation peak increase for the shape-selected cutoff.

[Packed-offset CPU checks](cutoff-local-alphabet-tree-implicit-cpu.csv) ·
[Packed-offset GPU construction and allocation checks](cutoff-local-alphabet-tree-implicit-plan.csv)

All 128 bounded fused CUDA Graph replays matched their expected
payloads, maps and FP16 combine. Used bytes fell in 42 replays
and tied in the rest. The largest difference was 952 bytes.
The reserved bytes matched the previous format for every replay.

The same four expert-block stages matched the mixed-width
reference in 180 Granite comparisons and 30 Qwen comparisons.
At 16,384 slots, the Granite tree saved 20 and 40 resident bytes
at 2,048 and 4,096 tokens. Its allocator peaks were unchanged at
those medians. On Qwen layer 19 at 12,288 tokens, using the same
checkpoint weights and seeded inputs, the 2,048-slot tree reduced
preparation and full-block peak by 768 bytes. The 16,384-slot
tree reduced both by 512 bytes.

[Packed-offset graph replay](cutoff-local-alphabet-tree-implicit-graph.csv) ·
[Granite checkpoint check](cutoff-local-alphabet-tree-implicit-granite.csv) ·
[Qwen checkpoint check](cutoff-local-alphabet-tree-implicit-qwen.csv)

#### Sub-plain graph allocation with borrowed router IDs

The bounded tree can reserve an explicit assignment budget between the
packed rank-residue size and the ordinary expert-plus-residue size. The
arena contains one header word followed by the budgeted number of body
words. The cutoff index and expert ends have their own allocations.
A nonzero header gives the length of the existing windowed tree body.
When that body exceeds the budget or the planner selects the ordinary
route, the header is zero and the body stores only rank residues in
token-slot order.

On the residue path, both map expansion and fused combine read the
expert from the router's original tensor and the residue from the
arena. Searching the shared cutoff index then gives the row quotient.
The same captured graph can change encoding as its routing changes.
The caller supplies its original contiguous token-by-top-k ID tensor
to lookup and keeps it unmodified from preparation through consumption.
Reported route bytes include the arena, cutoff index and expert ends.
The CSVs also record the bytes of the existing ID buffer, which has to
remain live. The checkpoint CSVs include that dependency in
`resident_index_bytes`. Any extended lifetime matters when the caller
would otherwise release the ID buffer before consuming the route.

Keeping the input and adding a query index follows the succinct
index model. Here the input contains token-slot expert IDs, and
the retained residue and rounded cutoffs recover the expert-major
row. The bounded arena can switch between this lookup and the
serialized tree during the same graph capture.
[Succinct indexes over original read-only data](https://arxiv.org/abs/1108.2157)

Use `prepare_alphabet_tree(..., bounded=True, assignment_budget_words=N)`
to set the body capacity directly. The graph oracle's `fit` budget
equals the expected tree size for encodable inputs. Its `below`
budget is one word smaller, subject to the residue-size floor.
The checkpoint benchmarks accept the capacity in bits per slot and
round it up to a whole word.

For Qwen layer 19 at 12,288 tokens, 2,048 slots per window and a
2-bit residue, the old bounded route reserved 148,484 bytes.
The fit budget reserves 136,392 bytes and can hold the tree
for this trace. With the same allocation, the uniform control
uses 50,180 bytes. Reducing the budget by one word switches the
same trace to the residue body, which also uses 50,180 bytes.
The original expert IDs occupy 393,216 bytes and are already
present in the graph inputs.

All 272 replays matched the expected body, both stable maps and
FP16 combine, including the unaligned top-9 case. With the fit
budget, 46 replays used the tree and 90 used residues. All 136
below-budget replays used residues. The 128 cases shared with the
previous graph suite each reserved fewer bytes with either budget.
The largest reduction was 73,728 bytes.

[Graph replay at the fit budget](cutoff-local-alphabet-tree-borrowed-graph-fit.csv) ·
[Graph replay below the tree size](cutoff-local-alphabet-tree-borrowed-graph-below.csv)

With the 9-bit budget on both Qwen trace offsets, 2,048-slot windows
used the residue path and 16,384-slot windows used the tree. Both
reserved 136,196 bytes versus 148,484 bytes for the previous bounded
layout. Median preparation and whole-block allocator peaks each fell
by 12,288 bytes at both window sizes. All 34 benchmark rows matched
the reference FC1, expert output, isolated combine and routed block
bit for bit, using the layer-19 checkpoint weights and seeded
synthetic activations and probabilities.
[Qwen checkpoint verification](cutoff-local-alphabet-tree-borrowed-qwen.csv)

At 6.95 bits per slot, Granite reserved 16,672 bytes at 2,048 tokens
and 33,208 bytes at 4,096 tokens, saving 100 and 204 bytes of route
metadata. The 2,048-slot format used residues in all 12 cases. The
16,384-slot format used the tree in eight of 12 cases. Median
preparation and whole-block allocator peaks each fell by 512 bytes
for both sizes and windows. All 204 rows matched the four reference
outputs bit for bit.
[Granite checkpoint verification](cutoff-local-alphabet-tree-borrowed-granite.csv)

```sh
for mode in fit below; do
  flock -x /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_alphabet_tree_graph \
    QWEN_JSONL --granite GRANITE_MODEL WIKITEXT_PARQUET --fused --implicit-offsets \
    --cutoff smallest --budget "$mode" > "borrowed-graph-$mode.csv"
done
flock -x /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_qwen_tree_layer \
  QWEN_JSONL QWEN_EXPERT_TENSOR_CACHE --sizes 12288 --implicit-offsets --tree-budget-bits 9 \
  > borrowed-qwen.csv
flock -x /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_bitmap \
  GRANITE_MODEL WIKITEXT_PARQUET borrowed-granite.csv --sizes 2048 4096 \
  --tree-windows 2048 16384 --tree-cutoff smallest --tree-implicit-offsets \
  --tree-budget-bits 6.95 --quotient-bits 2 --bitmap-cutoffs 4 --allocation-only
```

#### Token-window checkpoints without slot codes

Given the original token-by-slot expert IDs, the stable global row of
a slot is its expert's global start plus the number of earlier slots
assigned to that expert. Store only that expert-local count at each
internal boundary of a fixed-size token window. The count before the
first window is zero and the final counts follow from the expert ends.
For `T` tokens, `E` experts and `W` tokens per window, the route
occupies `2E(ceil(T/W)-1) + 4E` bytes. This excludes the original ID
tensor, which both lookups need.

The online builder writes nonfinal window counts directly into the
checkpoint allocation and puts the last window's counts in the
expert-ends allocation. It scans both in place. At lookup, a tile
recounts the prefix of its window before the tile and stably groups
the tile's slots by expert. Adding each slot's within-tile rank to
the expert start, the checkpoint and the recounted prefix gives
its global row. The same computation scatters tokens into FC1 order
or writes rows into token-slot order. Combine uses the latter map
with the ordered reduction. The maps are temporary. The format is
allocated by shape and uses the original ID buffer throughout the
graph.

Sampled rank indexes over a retained input and local ranks from a
stable GPU multisplit are established techniques. The route here
uses a retained top-k tensor as the ordered input and keeps only the
expert totals at fixed token boundaries. In the earlier relative
forecast in section 7, checkpoints support prediction alongside
per-slot codes and cutoffs. This layout uses the checkpoints for
exact batched rank reconstruction and makes map generation part of
lookup. The 16-bit checkpoint field assumes at most one assignment
per expert per token and at most 65,536 tokens, with the final count
stored via the 32-bit expert ends.
[Succinct indexes over original data](https://arxiv.org/abs/1108.2157) ·
[GPU Multisplit](https://arxiv.org/abs/1701.01189)

| Format | Qwen 12,288 metadata (B) | Qwen prepare peak (B) | Granite 2,048 metadata (B) | Granite prepare peak (B) |
|---|---:|---:|---:|---:|
| Mixed-width maps | 590,848 | 3,187,200 | 65,664 | 539,136 |
| Sampled bidirectional bitmap | 443,392 | 444,416 | 8,832 | 9,216 |
| Rounded cutoffs | 160,768 | 210,944 | 19,072 | 20,992 |
| Elias–Fano cutoffs, interval 16 | 148,480 | 198,656 | 17,024 | 18,944 |
| Borrowed ID and residue fallback | 50,180 | 90,112 | 6,532 | 13,824 |
| Checkpoints every 128 tokens | 49,664 | 49,664 | 1,088 | 1,536 |
| Checkpoints every 256 tokens | 25,088 | 25,088 | 576 | 1,024 |
| Checkpoints every 512 tokens | 12,800 | 12,800 | 320 | 1,024 |

Medians use six routing captures per model. Each checkpoint row
and the residue fallback also read the original 393,216-byte
Qwen or 65,536-byte Granite int32 ID tensor in the map benchmark.
The sampled bitmap uses a compact copy at lookup. The comparison
checks both maps against stable sort in all 216 rows, including
uniform and clustered inputs spanning 16 to 256 experts.
[Routing maps and preparation allocations](token-window-checkpoint-maps.csv)

All 432 CUDA Graph replays matched the stable reference ends, maps
and FP16 combine while the input IDs changed. The checks include
a single token, an unaligned top-9 partial window, empty experts,
and 65,536 assignments to one expert.
[Changing inputs under CUDA Graph replay](token-window-checkpoint-graph.csv)

In both Qwen layer-19 replays, FC1, FC2, isolated combine and the
full routed block matched bitwise. All 42 comparison rows use the
same checkpoint weights and seeded synthetic activations and
probabilities. Staging the inverse for combine adds 393,216 bytes
to the isolated combine peak compared with the bounded tree.
At 512 tokens per window, the whole block peaks 123,904 bytes
lower because its persistent route allocation is smaller.
[Qwen checkpoint verification](token-window-checkpoint-qwen.csv)

All 252 Granite rows matched the same four outputs bitwise on
the checkpoint's real activations and weights. At 512 tokens per
window the route uses 320 or 576 bytes at the two input sizes.
At 4,096 tokens the preparation peak falls from 44,032 to 1,024
bytes against the bounded tree, and the isolated combine peak
rises by 65,536 bytes for the staged map. The whole routed
block peaks 32,768 bytes lower.
[Granite checkpoint verification](token-window-checkpoint-granite.csv)

```sh
flock -x /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_checkpoint_route \
  QWEN_JSONL --granite GRANITE_MODEL WIKITEXT_PARQUET > checkpoint-maps.csv
flock -x /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_checkpoint_route \
  QWEN_JSONL --granite GRANITE_MODEL WIKITEXT_PARQUET --graph > checkpoint-graph.csv
flock -x /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_qwen_tree_layer \
  QWEN_JSONL QWEN_EXPERT_TENSOR_CACHE --sizes 12288 --implicit-offsets --tree-budget-bits 9 \
  --checkpoint-windows 64 128 256 512 > checkpoint-qwen.csv
flock -x /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_bitmap \
  GRANITE_MODEL WIKITEXT_PARQUET checkpoint-granite.csv --sizes 2048 4096 \
  --tree-windows 2048 16384 --tree-cutoff smallest --tree-implicit-offsets --tree-budget-bits 6.95 \
  --checkpoint-windows 64 128 256 512 --quotient-bits 2 --bitmap-cutoffs 4 --allocation-only
```

#### Reconstruct ranks inside ordered combine

One program handles eight tokens and up to four 128-column tiles.
It loads the applicable checkpoint, recounts the assignments
between the checkpoint and the program's first token, and gets the
local stable ranks by grouping the program's slots by expert.
A second local sort puts the resulting rows back in slot order.
The program reuses those rows across its output columns and
accumulates contributions in slot order using FP32 FMA. Combine
allocates only its output. FC1 still materializes its token map.

ScatterMoE fuses reordering with expert computation to avoid
intermediate copies. The checkpoint combine applies that
principle after FC2 and reconstructs the row indices from
counts and the caller's original IDs. Longer windows increase
the number of original slots that each program may recount.
Programs covering different column ranges can recount the same
prefix independently. In a complete 512-token window, the
64 eight-token programs together recount 31.5 window lengths
of IDs per column group, before their local sorts.
[ScatterMoE](https://arxiv.org/abs/2403.08245)

Use `--checkpoint-fused` together with `--checkpoint-windows`
in the Qwen and Granite expert-block commands above to include
the fused variant. For changing-ID graph verification add
`--fused-combine` to the graph command.

The fused combine matched the stable reference in all 432 graph
replays. The separate smoke check also matched FP16 and BF16
bitwise across four top-k shapes and three checkpoint widths,
with nonuniform weights and a partial output tile.
[Fused combine under CUDA Graph replay](token-window-checkpoint-fused-graph.csv)

All 50 Qwen checkpoint comparison rows matched bitwise through
FC1, FC2, isolated combine and the full routed block. Fusing
combine reduced the isolated peak from 50,724,864 to 50,331,648
bytes at all four tested window widths. The paired whole-block
peaks were equal.
[Qwen fused checkpoint verification](token-window-checkpoint-fused-qwen.csv)

All 300 Granite checkpoint rows matched the four reference
outputs bitwise. Isolated combine peak fell by 32,768 bytes at
2,048 tokens and 65,536 bytes at 4,096 tokens, across all four
checkpoint widths. The paired whole-block peaks were equal.
[Granite fused checkpoint verification](token-window-checkpoint-fused-granite.csv)

The WSL2 timing preflight sampled the RTX 3080 under the shared
lock with no routing kernels running. All 45 samples showed
activity on the video decoder. The sole 3% aggregate GPU sample
also showed 3% video decode. The SM clock stayed at 210 MHz
with the idle clock reason active. NVML exposed no compute
processes in any sample and could not attribute the decoding
activity to a Windows process. No speed data was collected in
that interval. The interleaved combine benchmark is available
as `bench_checkpoint_route --combine-timing`.
[Recorded GPU engine activity](token-window-checkpoint-timing-preflight.csv) ·
[NVIDIA CUDA on WSL limitations](https://docs.nvidia.com/cuda/wsl-user-guide/#known-limitations-for-linux-cuda-applications)

#### Pack 64-token counts inside 512-token checkpoints

Each 512-token block stores one 64-bit word per expert. The low
16 bits give the expert's cumulative count before the block.
The next five 7-bit fields hold the first five 64-token
segment counts. The sixth and seventh counts form a base-65
pair in the remaining 13 bits. Each count is between 0 and 64
because the router selects each expert at most once per token.
The eighth count contributes to the cumulative count of the
next block and needs no separate field. At the 65,536-token
limit, the largest block-start count is 65,024.

The builder histograms by segment and expert. It writes the
block total in the low 16 bits on its first pass. An expert-wise
scan replaces that total with the cumulative count in place.
Lookup reconstructs the prefix of the packed segment counts
with a masked sum in 14-bit lanes, then recounts IDs only
within the current 64-token segment. The same stored words
serve FC1 map expansion, staged combine and fused combine.

Hierarchical counts and arithmetic on packed lanes have
precedent in Vigna's Rank9. This layout stores counts of
assignments in a top-k router tensor. It derives the segment
prefix from bounded counts, including the two base-65 digits,
and uses that prefix to shorten the local ID recount.
[Broadword Implementation of Rank/Select Queries](https://air.unimi.it/handle/2434/39458)

For eight-token combine tiles, the maximum prefix recount falls
from 504 tokens with flat 512-token checkpoints to 56 tokens
with packed checkpoints. Over a complete window the prefix
recounts sum to 3.5 window lengths of IDs per column group,
down from 31.5. Flat 128-token checkpoints require 7.5 window
lengths. These are ID counts from the access pattern. Kernel
latency also depends on histogram, unpacking and cache costs.

Use `--packed-checkpoints` on the map, graph or expert-block
commands above. Include `--checkpoint-fused` in the expert
benchmark to compare both combine paths. The route occupies
`8E ceil(T/512) + 4E` bytes and also reads the retained original
IDs. Its allocation matches four flat 128-token checkpoints per
expert per complete 512-token block. The flat directory omits
the first zero checkpoint.

| Checkpoint format | Qwen 12,288 metadata (B) | Qwen prepare peak (B) | Granite 2,048 metadata (B) | Granite prepare peak (B) |
|---|---:|---:|---:|---:|
| Flat 512-token | 12,800 | 12,800 | 320 | 1,024 |
| Flat 128-token | 49,664 | 49,664 | 1,088 | 1,536 |
| Packed counts every 64 tokens | 50,176 | 50,176 | 1,152 | 1,536 |
| Flat 64-token | 98,816 | 98,816 | 2,112 | 2,560 |

The map benchmark uses six routing captures per checkpoint model.
Packed preparation uses the final allocation for its temporary
counts. Reported allocator peaks exclude Triton registers and
shared memory.

All 240 map comparisons reproduced expert ends and both stable
maps. The 24 packed cases also matched the serialized words
from an independent NumPy histogram, across real routes and
uniform and clustered inputs with 16 to 256 experts.
[Packed checkpoint map and allocation checks](token-window-checkpoint-packed-maps.csv)

All 432 graph replays matched the reference while inputs
changed, including 108 packed replays. Coverage includes
empty experts, an unaligned top-9 tail and a 65,536-token
route assigned entirely to one expert.
[Packed checkpoints under CUDA Graph replay](token-window-checkpoint-packed-graph.csv)

All 50 Qwen layer-19 comparisons matched FC1, FC2, combine and
the complete routed block bitwise. The replay uses actual router
IDs and checkpoint weights with seeded activations and routing
probabilities. The packed layout uses 50,176 metadata bytes in both
combine paths. Fusing the packed lookup removes the 393,216-byte
staged inverse allocation from the isolated combine peak.
[Packed checkpoints with Qwen expert projections](token-window-checkpoint-packed-qwen.csv)

All 300 Granite expert-block comparisons matched the four
reference outputs bitwise. Packed metadata is 1,152 bytes at
2,048 tokens and 2,176 bytes at 4,096 tokens. Fused combine
removes the 32,768-byte or 65,536-byte staged inverse
allocation from the isolated combine peak.
[Packed checkpoints with Granite expert projections](token-window-checkpoint-packed-granite.csv)

#### Switch between 64- and 128-token checkpoints per expert

Each 512-token block keeps a 16-bit starting count and a
32-bit word per expert. For the 64-token layout, the word
contains seven 4-bit count offsets, a 3-bit reference in
multiples of eight, and a zero mode bit. The reference is
the minimum of the first seven counts rounded down to a
multiple of eight and capped at 56. This also represents
fully populated segments with count 64.

If any offset exceeds 15, the mode bit selects three 9-bit
prefix counts at 128, 256, and 384 tokens. When a tile in an
odd 64-token segment routes to at least one such expert, it
recounts the preceding 64 tokens for the experts in that
mode. The current segment's prefix recount is shared. Both
modes write fixed-size words, and the builder reuses the
anchor allocation to hold block totals before the scan.
Total route storage is `6E ceil(T/512) + 4E` bytes.

Frame-of-reference codecs encode small differences from a
local base and can use patches for larger differences. Here
the tagged word changes the sampling interval for that
expert. The original router IDs supply the omitted detail
when the decoder needs it.
[Super-Scalar RAM-CPU Cache Compression](https://db.cs.uni-tuebingen.de/teaching/ws2526/databases-inside-and-out/papers/5_compression.pdf)

Use `--adaptive-checkpoints` in the map and graph benchmarks
or with either expert-block benchmark. It can be combined
with `--packed-checkpoints` and `--checkpoint-fused`.

| Input | Packed 64-token metadata (B) | Adaptive metadata (B) | Adaptive prepare peak (B) | Coarse entries | Tiles with an extra recount |
|---|---:|---:|---:|---:|---:|
| Qwen, 12,288 tokens | 50,176 | 37,888 | 37,888 | 1,533 / 36,864 | 3,646 / 9,216 |
| Granite, 2,048 tokens | 1,152 | 896 | 1,536 | 285 / 768 | 768 / 1,536 |

Memory figures are medians over the six captures per model.
Tile counts use eight tokens per tile and are reported per
column group. Qwen layer 0 needs an extra recount on 280 or
304 of 1,536 tiles, depending on the trace offset. Both layer
19 captures need it on all 768 odd-segment tiles. Granite's
captures also need it on every odd-segment tile. Its logical
recount therefore matches the flat 128-token checkpoint path.
The uniform inputs with 128 to 256 experts use the fine layout
throughout. The clustered inputs at those sizes have at least
one coarse expert in every odd-segment tile.

An offline Qwen check allowed any integer reference by
classifying only count spans above 15 as coarse. This still
gave an extra recount on all 1,536 odd-segment tiles across
the two layer-19 captures. At layer 0 the same check reduced
the count from 584 to 213. Finer reference quantization alone
therefore has different effects across these layers.

All 240 map comparisons matched expert ends and both stable
maps. The CPU reference also matched the adaptive mode words
and anchors in all 24 adaptive cases.
[Adaptive checkpoint map and allocation checks](token-window-checkpoint-adaptive-maps.csv)

All 560 CUDA Graph replays matched the stable reference,
including 112 adaptive replays. The changing-ID cases include
an unaligned top-9 tail, empty experts, 65,536 tokens assigned
to one expert, and 64-token bursts that force coarse entries.
[Adaptive checkpoints under CUDA Graph replay](token-window-checkpoint-adaptive-graph.csv)

All 54 Qwen layer-19 rows matched FC1, FC2, isolated combine
and the complete routed block bitwise. The replay uses actual
route IDs and checkpoint weights with seeded synthetic
activations and routing probabilities. Source layout and
ordered accumulation match the previous checkpoint comparison.
Fused adaptive combine uses 393,216 fewer peak bytes than
the staged adaptive combine.
[Adaptive checkpoints with Qwen expert projections](token-window-checkpoint-adaptive-qwen.csv)

All 324 Granite expert-block rows matched the four reference
outputs bitwise. Adaptive metadata uses 896 bytes at 2,048
tokens and 1,664 bytes at 4,096 tokens. The isolated fuse
removes 32,768 or 65,536 bytes of staged inverse allocation
at the two sizes.
[Adaptive checkpoints with Granite expert projections](token-window-checkpoint-adaptive-granite.csv)

#### Keep odd checkpoints for heavily queried coarse experts

The adaptive route can reserve a fixed number of four-byte
patches per 512-token block. Eligible experts use the coarse
layout and have at least one assignment in an odd 64-token
segment. The encoder ranks them by assignments in those
segments, breaking ties by expert number.

The 128-token prefix fits in eight bits, while the 256- and
384-token prefixes fit in nine bits each. This leaves five
bits for a one-based patch index and one bit for the layout
tag. Each patch stores the four preceding even-segment counts
in four seven-bit fields. An odd lookup adds its field to the
preceding 128-token prefix. The 64-token prefix already
exists for every even lookup, which can use the descriptor
without reading the patch table. When the reserved slots
fill, remaining experts use the coarse layout and its exact
recount.

PFOR stores exceptional values in a separate patch area.
These patches are assigned under a fixed allocation budget
by expected lookup traffic, and unpatched exceptions retain
their exact 128-token samples and use the router IDs to
recover omitted detail.
[Super-Scalar RAM-CPU Cache Compression](https://ieeexplore.ieee.org/abstract/document/1617427)

For a divisor `D`, the patch table reserves
`K = min(31, ceil(E/D))` slots per block. Route bytes are
`(6E + 4K) ceil(T/512) + 4E`, plus the retained router IDs.
Use `--promotion-divisors 8 16` with the map, graph or
expert-block benchmark. The comparison also includes the
previous formats with `--windows 128 512 --adaptive-checkpoints
--packed-checkpoints` for map and graph runs. In the
expert-block benchmarks use `--checkpoint-windows 128 512`
and `--checkpoint-fused` to include both combine paths.

| Input and format | Route bytes | Prepare peak (B) | Tiles with an extra 64-token recount |
|---|---:|---:|---:|
| Qwen, adaptive | 37,888 | 37,888 | 3,646 / 9,216 |
| Qwen, 16 patches per block | 39,424 | 39,424 | 835 / 9,216 |
| Qwen, 31 patches per block | 40,864 | 40,960 | 0 / 9,216 |
| Qwen, packed 64-token | 50,176 | 50,176 | 0 / 9,216 |
| Granite, adaptive | 896 | 1,536 | 768 / 1,536 |
| Granite, 2 patches per block | 928 | 2,048 | 760 / 1,536 |
| Granite, 4 patches per block | 960 | 2,048 | 732 / 1,536 |
| Granite, packed 64-token | 1,152 | 1,536 | 0 / 1,536 |

These are six Qwen captures at 12,288 tokens and six Granite
captures at 2,048 tokens. For eight-token combine tiles, the
31-slot layout matches the packed Qwen route's logical ID
recount while using 9,312 fewer route bytes. The four-slot
Granite layout avoids 36 further recounts and adds 512 bytes
of allocator peak. These counts describe the executed lookup
paths. Latency also depends on the patch loads and the online
sort used during preparation.

On six companion Granite captures made on CPU, 725 of 768
odd-segment tiles address more than four coarse experts.
Any four-slot selection must recount on at least those tiles.
This separate capture estimates how much room the selection
policy has at the same patch capacity.

All 264 map comparisons matched expert ends and both stable
maps. All 48 patched cases also matched independent NumPy
descriptors, anchors and patches. At divisor 8, the uniform
64-expert input has no extra recounts. All clustered inputs
still recount in every odd-segment tile at that divisor.
[Checkpoint patches, map verification and recount counts](token-window-checkpoint-promoted-maps.csv)

All 672 CUDA Graph replays matched the stable reference,
including 224 patch-enabled replays. The input changes
exercise exhausted budgets, unused slots, an unaligned top-9
tail and a 65,536-token all-to-one route.
[Checkpoint patches under CUDA Graph replay](token-window-checkpoint-promoted-graph.csv)

All 58 Qwen layer-19 rows matched FC1, FC2, combine and
complete output bitwise, using real routing decisions and
checkpoint weights with seeded activations and routing
probabilities. In both patched layouts, fusing the rank
lookup into combine removes the 393,216-byte staged inverse
allocation from the isolated combine peak.
[Checkpoint patches with Qwen expert projections](token-window-checkpoint-promoted-qwen.csv)

All 348 Granite expert-block rows matched the four reference
outputs bitwise. The four-slot route uses 960 bytes at 2,048
tokens and 1,792 bytes at 4,096 tokens. Fusing combine removes
32,768 or 65,536 bytes from the isolated combine peak.
[Checkpoint patches with Granite expert projections](token-window-checkpoint-promoted-granite.csv)

#### Share a fixed patch capacity across token blocks

The shared layout replaces the fixed-size patch table in each
512-token block with one route-wide arena and a 16-bit offset
directory. Each block still tags up to 31 candidates in
descending order of odd-segment routing traffic. When demand
exceeds the shared capacity, the allocator finds the largest
common quota that fits after clipping each block to its
candidate count. It grants the remaining slots to requesting
blocks in block order. If all candidates fit, each block
receives its full requested count. A shared budget of `kB`
slots can retain each block's first `min(k, n_i)` candidates,
where `n_i` is that block's demand. The quota is at least
`k` because those grants already fit the budget.

A prefix scan assigns offsets to the granted counts. A second
histogram reads the even segments of blocks with nonzero grants
and writes their admitted patches. Tags outside the grant are
cleared, leaving their exact coarse checkpoints. The arena is
fixed-size for CUDA Graph replay and the offset directory
records its used prefix. Odd lookups read the block offset and
the one-based local patch tag. No slot references the unused
suffix.

Prefix-sum stream compaction provides the placement primitive.
The allocator here applies a bounded common quota before the
scan, using the original router IDs for candidates that miss
the budget.
[Parallel Prefix Sum with CUDA](https://developer.nvidia.com/gpugems/gpugems3/part-vi-gpu-computing/chapter-39-parallel-prefix-sum-scan-cuda)

With `B = ceil(T/512)` blocks and divisor `D`, the arena reserves
`K = min(B * min(E, 31), ceil(BE/D))` slots. Route bytes are
`6EB + 4E + 4K + 2(B+1)`, plus the
retained router IDs. Pass `--shared-patch-divisors 12 16` to
the checkpoint benchmarks. Use `--promotion-divisors 8 16`
for the block-local comparisons.

| Routing and layout | Reserved slots | Route bytes | Prepare peak (B) | Tiles with an extra recount |
|---|---:|---:|---:|---:|
| Qwen, block-local D8 | 744 | 40,864 | 40,960 | 0 / 9,216 |
| Qwen, shared D12 | 512 | 39,986 | 40,448 | 0 / 9,216 |
| Qwen, block-local D16 | 384 | 39,424 | 39,424 | 835 / 9,216 |
| Qwen, shared D16 | 384 | 39,474 | 39,936 | 750 / 9,216 |
| Granite, block-local D8 | 16 | 960 | 2,048 | 732 / 1,536 |
| Granite, shared D12 | 11 | 950 | 2,560 | 736 / 1,536 |
| Granite, block-local D16 | 8 | 928 | 2,048 | 760 / 1,536 |
| Granite, shared D16 | 8 | 938 | 2,560 | 760 / 1,536 |

The table covers six 12,288-token Qwen captures and six
2,048-token Granite captures. At D12, Qwen keeps the same
1,532 patches across the six captures while reserving 232
fewer slots per capture. The 512-slot arena exceeds the
maximum observed request of 495. With 384 slots, sharing
retains 16 additional patches across the six Qwen captures
and saves 85 extra recounts. Granite's eight-slot results
match in patch count and recounts. Its extra offset allocation
adds 512 bytes to preparation peak.

An offline allocation by count-proportional prefix rounding
gave 1,005 extra recount tiles at the same 384-slot Qwen budget.
The common quota gives 750. The CPU comparison uses the same
per-block candidate order in both policies.

All 312 map comparisons matched the expert ends and both
stable maps. The 48 shared cases also matched independent
NumPy descriptors, anchors, offsets and the used patch prefix,
including clustered inputs that saturate the arena.
[Shared checkpoint allocation and map verification](token-window-checkpoint-shared-maps.csv)

All 560 CUDA Graph replays matched the reference, including
224 with a shared arena. On the alternating dense and bursty
input, the 12-slot arena replays with 12 and eight active
slots in turn. The nine-slot arena similarly switches between
nine and eight. Both modes use the same captured pointers.
[Shared checkpoint CUDA Graph replay](token-window-checkpoint-shared-graph.csv)

All 66 Qwen expert-block rows matched FC1, FC2, combine and
complete output bitwise. They use layer-19 checkpoint weights
and captured route decisions with seeded activations and
routing probabilities. Fusing the shared patch lookup removes
393,216 bytes of staged inverse allocation from the isolated
combine peak at both tested capacities.
[Shared checkpoints with Qwen expert projections](token-window-checkpoint-shared-qwen.csv)

All 396 Granite expert-block rows matched the reference
outputs bitwise. Shared D12 uses 950 metadata bytes at
2,048 tokens and 1,770 bytes at 4,096 tokens. Fused combine
removes 32,768 or 65,536 bytes from the isolated combine peak
at those sizes.
[Shared checkpoints with Granite expert projections](token-window-checkpoint-shared-granite.csv)

#### Select patches by complete eight-token tiles

An odd eight-token combine tile requires a recount if any
coarse expert it touches lacks a patch. The selection problem
for one block can be expressed as a hypergraph with experts
as vertices and tiles as hyperedges. A tile is covered when
the selected experts include its entire coarse-expert set.
[The Densest k-Subhypergraph Problem](https://arxiv.org/abs/1605.04284)

The tile-aware policy keeps the shared arena's existing
per-block grants. For each oversubscribed block it builds
the odd tiles' coarse-expert sets, then greedily selects
experts for the granted slots. A tile with `m` still-missing
experts contributes `floor(65536 / m^2)` to each of their
scores. Odd-segment assignment count and then expert number
break ties. The kernel counts complete tiles again after
selection and keeps traffic-ranked patches unless the new
set eliminates strictly more recounts. A block skips the
greedy loop if traffic ranking already covers every tile or
if no coarse set fits its grant.

The policy uses the same serialized descriptors, patch arena,
offsets and combine as the shared route. It adds an odd-tile
histogram and potentially several ranking iterations during
preparation. Its recount comparison targets eight-token tiles.
Other supported tile sizes still decode exactly.

Use `--shared-patch-divisors 16 --tile-patch-divisors 16` to
compare the two policies at an equal storage budget.

| Input | Extra recount tiles, traffic rank | Extra recount tiles, tile rank | Tokens recounted, traffic rank | Tokens recounted, tile rank |
|---|---:|---:|---:|---:|
| Qwen, six captures | 750 | 609 | 306,048 | 297,024 |
| Granite, six captures | 760 | 760 | 91,648 | 91,648 |
| Uniform and clustered synthetic, 12 captures | 5,948 | 5,865 | 896,768 | 891,456 |

The counts are per output column group. The tile-aware
encoder changed the patch set in 26 Qwen blocks and 28
synthetic blocks. The changed Qwen tiles remove 18.8% of
extra recounts and 2.9% of all recount tokens. Every paired
route retained the same metadata bytes and preparation
allocator peak. The Qwen medians were 39,474 and 39,936
bytes respectively, and the Granite medians were 938 and
2,560 bytes. All 288 route comparisons reconstructed both
stable maps and expert ends, including independent checks
of the tile policy's descriptors and used patches.
[Tile-aware map and allocation checks](token-window-checkpoint-tile-maps.csv)

The CPU oracle branches on one expert at a time. It drops
tiles that cannot be completed with the remaining budget
and stops searching a branch when its feasible tile count
cannot beat the incumbent. With the same per-block grants,
the exact minimum across the six Qwen captures is 579
extra recounts. Traffic ranking leaves 750 and the GPU
policy leaves 609. The oracle holds the allocator's block
grants fixed.
[Exact per-block patch-selection comparison](token-window-checkpoint-tile-oracle.csv)

```sh
python -m experiments.compact_moe_route.bench_tile_patch_oracle QWEN_JSONL --divisor 16
```

All 448 CUDA Graph replays matched the stable reference,
including 112 with tile-aware selection. The inputs vary
between replays and include an unaligned top-k tail and a
65,536-token all-to-one case. The bursty fixture alternates
between using nine and eight patch slots in one capture.
[Tile-aware checkpoint CUDA Graph replay](token-window-checkpoint-tile-graph.csv)

All 62 Qwen layer-19 rows matched FC1, FC2, combine and
complete output bitwise with real expert weights and routing
IDs and seeded activations and probabilities. Fused tile-aware
combine removes the 393,216-byte staged inverse from the
isolated combine peak.
[Tile-aware checkpoints with Qwen expert projections](token-window-checkpoint-tile-qwen.csv)

All 372 Granite expert-block rows matched the four reference
outputs bitwise. The tile-aware route uses 938 metadata bytes
at 2,048 tokens and 1,746 bytes at 4,096 tokens. Fused combine
removes 32,768 or 65,536 bytes of isolated peak allocation
at those sizes.
[Tile-aware checkpoints with Granite expert projections](token-window-checkpoint-tile-granite.csv)

#### Allocate patches by their predicted tile coverage

The shared arena can allocate slots using a coverage curve
for each 512-token block. Each odd tile gives the largest
traffic-ranked patch index among its coarse experts. Tiles
with a coarse expert outside the ranked candidates cannot
be saved by a traffic-ranked prefix. A histogram and cumulative
sum give the number of complete tiles for every grant from
zero to 31. The 32 one-byte counts per block are preparation
workspace and disappear before the route is returned.

When demand exceeds the arena, the allocator searches for
the lowest integer price for which the sum of block grants
fits. Each block maximizes `256 * complete_tiles - price *
slots`, breaking ties toward the smaller grant. Up to eight
residual upgrades prioritize additional complete tiles per
slot. A common quota fills remaining capacity. The allocator
keeps the previous common-quota grants unless the traffic
curves predict a strict improvement. Within the chosen grants,
the usual tile-aware selection can replace a traffic prefix
if that saves more complete tiles.

Choosing one patch grant per block under a route-wide budget
is a multiple-choice knapsack problem. The GPU uses priced
traffic prefixes and a bounded repair. The CPU oracle computes
each block's exact tile-completion curve and combines them
with a budget dynamic program.
[A minimal algorithm for the multiple-choice knapsack problem](https://www.sciencedirect.com/science/article/pii/037722179500015I)

The route retains the same serialized offsets and patch arena.
Use `--coverage-patch-divisors 16` with `--tile-patch-divisors 16`
to compare equal budgets. The CPU oracle also reports the
route-wide optimum when run with `--route-oracle`.

On the RTX 3080, each input retained the same metadata bytes,
patch capacity and number of promoted entries as the tile-aware
common-quota policy. Both stable maps and the expert ends matched
the reference in all 312 comparisons across 24 inputs and 13
layouts. The extra recount count never rose on these inputs.

| Input | Routes | Median metadata bytes | Median prepare peak, bytes | Extra combine-tile recounts | Tokens scanned by recounts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen 12,288 tokens | 6 | 39,474 | 39,936 → 40,960 | 609 → 251 | 297,024 → 274,112 |
| Granite 2,048 tokens | 6 | 938 | 2,560 → 3,072 | 760 → 637 | 91,648 → 83,776 |
| Synthetic density sweep | 12 | 14,834 | 15,616 → 16,640 | 5,865 → 5,138 | 891,456 → 844,928 |

[Coverage allocation map checks](token-window-checkpoint-coverage-maps.csv)

With the 384-slot budget per Qwen route, the CPU oracle lowered
the exact total from 579 with fixed block grants to 244 when
slot grants can move between blocks. The GPU reaches the exact
minimum on five of six Qwen captures. At layer 19, offset 256,
it leaves 119 recounts against the exact 112. Exact tile
selection with the GPU's grants also leaves 119, locating the
gap in how slots are split between blocks. Before reranking,
the GPU's grants leave 124 recounts with traffic prefixes, four
above the traffic-prefix optimum. The guard compares the
predicted traffic-prefix results, so the final recount count
may rise relative to the prior tile-aware policy on unseen inputs.
[Exact route-wide patch-selection comparison](token-window-checkpoint-coverage-oracle.csv)

All 560 CUDA Graph replays matched the reference, including
112 with coverage allocation. The 1,089-token bursty input
alternates between nine and eight used slots under one capture.
[Coverage allocation CUDA Graph replay](token-window-checkpoint-coverage-graph.csv)

All 66 Qwen layer-19 rows matched FC1, FC2, combine and total
output bitwise using real routing IDs and expert weights with
seeded activations and probabilities. Coverage allocation and
the common-quota tile policy had the same FC1, combine and total
allocation peaks for the corresponding staged or fused path.
[Coverage allocation with Qwen expert projections](token-window-checkpoint-coverage-qwen.csv)

All 396 Granite rows matched the same four outputs bitwise.
Coverage allocation used 938 and 1,746 metadata bytes at
2,048 and 4,096 tokens, with prepare peaks of 3,072 and 3,584
bytes. Relative to staging the inverse, fused combine reduced
its peak by 32,768 and 65,536 bytes at the respective sizes.
[Coverage allocation with Granite expert projections](token-window-checkpoint-coverage-granite.csv)

The timing run stopped at the baseline check. In 45 consecutive
samples with the display active and no compute process visible
to WSL, overall utilization ranged from 7% to 24% and video
decoder utilization from 8% to 15%. The byte and correctness
comparisons above use untimed runs under the GPU research lock.

```sh
python -m experiments.compact_moe_route.bench_checkpoint_route QWEN_JSONL \
  --granite GRANITE_MODEL CORPUS_PARQUET --windows 128 512 --packed-checkpoints \
  --adaptive-checkpoints --promotion-divisors 16 --shared-patch-divisors 16 \
  --tile-patch-divisors 16 --coverage-patch-divisors 16
python -m experiments.compact_moe_route.bench_checkpoint_route QWEN_JSONL \
  --granite GRANITE_MODEL CORPUS_PARQUET --windows 512 --graph --fused-combine \
  --adaptive-checkpoints --shared-patch-divisors 16 \
  --tile-patch-divisors 16 --coverage-patch-divisors 16
python -m experiments.compact_moe_route.bench_tile_patch_oracle QWEN_JSONL --divisor 16 --route-oracle
```

#### Exchange patch slots between blocks

For each grant, the new allocator scores the better of the
traffic prefix and the existing tile-aware greedy prefix. Each
greedy step chooses the same expert for a given prefix regardless
of the final grant, so one pass evaluates all 31 steps. The block
stores each pair of scores in a temporary 16-bit word.

The allocator seeds the search with the previous traffic-based
assignment and the priced assignment for the new curves. It
keeps the one with more complete tiles. It then makes up to four
strictly beneficial exchanges. Each step finds the best pair of
distinct donor and receiver blocks over transfer sizes 1 through
31. The search preserves the slot budget and per-block limits.
The existing patch writer realizes the score by selecting the
better expert prefix for the chosen grant. As a result, this
policy can guarantee that the number of eight-token tile recounts
does not rise relative to the previous allocator. That guarantee
applies to the counted tiles and says nothing about latency.

With a fixed block budget, selecting experts to complete the most
tiles is a densest *k*-subhypergraph problem with tile multiplicity.
The two prefixes restrict the sets considered per block. An exact
dynamic program can optimize grants across those restricted sets.
Bounded pair exchanges can miss improvements requiring several
blocks to change together.
[The Densest *k*-Subhypergraph Problem](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.APPROX-RANDOM.2016.6)

| Input | Median metadata bytes | Median prepare peak, bytes | Extra eight-token tile recounts | Tokens scanned by recounts |
| --- | ---: | ---: | ---: | ---: |
| Qwen, six 12,288-token routes | 39,474 | 40,960 → 41,472 | 251 → 244 | 274,112 → 273,664 |
| Granite, six 2,048-token routes | 938 | 3,072 → 3,072 | 637 → 635 | 83,776 → 83,648 |
| Synthetic, 12 density cases | 14,834 | 16,640 → 17,152 | 5,138 → 4,820 | 844,928 → 824,576 |

On the RTX 3080, all 336 route comparisons matched the stable
maps and expert ends. The check independently reconstructed
the patch offsets, anchor counts, checkpoint words and used patch
payloads. The six Qwen exchange results matched the unrestricted
CPU optimum at 384 slots per route, totaling 244 recounts. In
the layer-19 capture at offset 256, three exchanges lower the
recounts from 119 to 112.
[Exchange map and allocation checks](token-window-checkpoint-exchange-maps.csv) ·
[Qwen exchange and exact CPU bounds](token-window-checkpoint-exchange-oracle.csv)

All 672 CUDA Graph replays matched the stable maps and combine
reference, including 112 exchange replays. The changing bursty
input used nine and eight slots on alternating replays.
[Exchange CUDA Graph replay](token-window-checkpoint-exchange-graph.csv)

All 70 Qwen layer-19 projection rows matched the four output
stages bitwise, including the staged and fused exchange variants.
[Exchange with Qwen expert projections](token-window-checkpoint-exchange-qwen.csv)

All 420 Granite rows matched the same four stages bitwise. At
2,048 and 4,096 tokens the exchange format occupied 938 and 1,746
metadata bytes and the prepare peaks were 3,072 and 3,584 bytes.
[Exchange with Granite expert projections](token-window-checkpoint-exchange-granite.csv)

The timing baseline saw 1–2% video decoder utilization in all
45 samples and no WSL-visible compute process. The timing run
stopped at the baseline check.

Add `--exchange-patch-divisors 16` to the coverage allocation
commands to include the exchange variant. For the CPU comparison,
run the oracle with `--exchange-oracle` in place of `--route-oracle`.

#### Predict checkpoint anchors from expert ends

The prototype stores each expert's absolute anchors or residuals
against a linear estimate. For block start `s`, token count `T`
and expert total `n`, the estimate is `floor(s * n / T)`. The
decoder derives `n` by differencing the expert ends already in the
route. The first anchor is zero and is implicit. Each expert's
16-bit directory entry holds a 13-bit word offset, a two-bit
width class for 0, 4, 8 or 16 bits, and the prediction flag.
The word-aligned payload stores absolute values or ZigZag
residuals, whichever fits the narrower class.

This is a model-plus-residual encoding. LeCo also uses predictive
residuals and supports direct access. Here the endpoints of the
model are already determined by the route, so the encoding carries
no fitted model coefficients.
[LeCo: Lightweight Compression via Learning Serial Correlations](https://people.iiis.tsinghua.edu.cn/~huanchen/publications/leco-sigmod24.pdf)

| Input | Routes | Median uint16 anchor bytes | Median predicted-or-absolute anchor bytes |
| --- | ---: | ---: | ---: |
| Qwen, 12,288 tokens | 6 | 12,288 | 7,808 |
| Granite, 2,048 tokens | 6 | 256 | 192 |
| Synthetic density sweep | 12 | 4,608 | 3,108 |

Each row includes the directory and word padding. The CPU decoded
every anchor exactly on all 24 routes. The clustered 16- and 32-expert cases grow because their
payloads still use the 16-bit class and need a directory. The CPU
codec allocates the exact payload size and rejects offsets that
exceed the directory field. A GPU implementation still needs a
bounded allocation policy and measurements of FC1 and combine.
[CPU anchor encoding and round trips](token-window-checkpoint-anchor-projection.csv)

```sh
flock /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_checkpoint_anchors QWEN_JSONL \
  --granite GRANITE_MODEL CORPUS_PARQUET
```

#### Bound predictive anchors for CUDA Graphs

The CUDA builder writes the predictive or absolute anchor stream
into a fixed word arena. One directory word per expert stores the
word offset, width class and prediction flag. One additional
16-bit entry records the required payload length. Graph replays
reuse the GPU buffers and the builder reads the directory on the GPU.

If the packed stream exceeds the arena, the builder stores the
absolute anchor every four blocks in the same arena. A lookup
starts at the preceding sampled anchor. For each of at most three
skipped blocks, the existing checkpoint supplies the count for
the first 384 tokens and a histogram counts router IDs from the
final 128 tokens. The first block starts at the implicit zero anchor in
both modes. This uses sampled cumulative counts, as in two-level
rank indexes, while reusing the same bounded arena and the adaptive
checkpoint descriptors for MoE routing.
[Broadword Implementation of Rank/Select Queries](https://vigna.di.unimi.it/papers/P4.7.pdf)

`--anchor-budget-eighths 5 6` targets five or six eighths of the
raw anchor bytes, including the expert directory and excluding
the two-byte length header. The arena holds the sampled fallback
even when rounding or a small shape puts that minimum above the
target. Adding `--exchange-patch-divisors 16` also tests the
budgeted anchors with the existing patch exchange policy. Inputs
can alternate between the packed and sampled forms inside one graph
capture with a fixed arena size.

| Input | Patch exchange with raw anchors, metadata B | With 5/8 anchors, metadata B | With 6/8 anchors, metadata B | Median prepare peak, raw → 6/8 B | Fallbacks, 5/8 → 6/8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen, six 12,288-token routes | 39,474 | 34,868 | 36,404 | 41,472 → 49,664 | 4 → 0 |
| Granite, six 2,048-token routes | 938 | 844 | 876 | 3,072 → 3,584 | 6 → 0 |
| Synthetic, 12 density cases | 14,834 | 13,108 | 13,684 | 17,152 → 19,712 | 4 → 3 |

Metadata includes the full arena and excludes the borrowed router
IDs, whose size is unchanged across these three variants. The
prepare peak includes the temporary raw anchor scan and the final
arena. All 432 comparisons across 24 routes and 18 layouts matched
the two stable maps and expert ends. The independent CPU check also
matched the directory and used payload in both modes. At the 6/8
budget, the three synthetic fallbacks add 884,736 logical token
visits over the eight-token combine tiles. At the 5/8 budget, the
four Qwen fallbacks add 1,179,648. These counts omit replication
across output-column tiles.
[Bounded anchor map checks](token-window-checkpoint-predictive-maps.csv)

All 1,160 CUDA Graph replays produced the same maps and fused
combine output as the stable reference. Of the 464 predictive
anchor replays, 168 used sampled anchors. In the 4,096-token
capacity-switch fixture, each bounded layout alternated between
64 required words and zero under a single capture. The 1,089-token
bursty fixture also switched its patch usage between nine and eight
slots while switching between sampled and packed anchors.
[Bounded anchor CUDA Graph replays](token-window-checkpoint-predictive-graph.csv)

All 78 Qwen expert projection rows matched FC1, FC2, combine and
the total output bitwise. The packed 6/8 anchors fit both layer-19
routing captures. With patch exchange and fused combine, the total
allocator peak fell from 503,356,416 to 503,353,856 bytes and the
isolated FC1 and combine peaks were unchanged.
[Bounded anchors with Qwen expert projections](token-window-checkpoint-predictive-qwen.csv)

All 468 Granite rows matched the same four stages bitwise. The
6/8 layouts used packed anchors in every 2,048- and 4,096-token
expert replay. With patch exchange, the 4,096-token metadata fell
from 1,746 to 1,620 bytes. The isolated FC1 and combine peaks were
unchanged and the prepare and total peaks each rose by 512 bytes
at both sizes.
[Bounded anchors with Granite expert projections](token-window-checkpoint-predictive-granite.csv)

The speed run stopped at its baseline check. All 45 samples
showed 1–2% video decoder utilization, with 3–11% overall GPU
utilization and no WSL-visible compute process.

```sh
flock /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_checkpoint_route QWEN_JSONL \
  --granite GRANITE_MODEL CORPUS_PARQUET --windows 128 512 --packed-checkpoints \
  --adaptive-checkpoints --promotion-divisors 16 --shared-patch-divisors 16 \
  --tile-patch-divisors 16 --coverage-patch-divisors 16 --exchange-patch-divisors 16 \
  --anchor-budget-eighths 5 6
flock /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_checkpoint_route QWEN_JSONL \
  --granite GRANITE_MODEL CORPUS_PARQUET --windows 512 --graph --fused-combine \
  --adaptive-checkpoints --shared-patch-divisors 16 --tile-patch-divisors 16 \
  --coverage-patch-divisors 16 --exchange-patch-divisors 16 --anchor-budget-eighths 5 6
```

#### Spread fallback anchors across the arena

The balanced fallback packs the sample table in window order, with
two adjacent 16-bit entries per word. The pair can cross a window
boundary when the expert count is odd. For `W` windows, `E` experts
and `C` arena words, this leaves room for `G = min(W, 1 + floor(2C/E))`
groups, including the implicit zero anchor. Group `i` starts at
`floor(iW/G)`. A lookup at window `w` finds the previous sample with
`floor(((w + 1)G - 1)/W)`. The group starts are derived from the
route shape and arena size. The directory length and GPU buffers
are the same as in the four-window fallback.

The gaps between group starts differ by at most one window, which
minimizes the summed distance from the queried windows to their
previous samples when each window has the same number of queried
tiles. The final gap is among the longest, so a partial final
window reduces the cost of its last lookup. This applies the
sampled cumulative-count idea from rank indexes to an arena whose
capacity determines the sample interval for each shape. The
measured work below counts logical tail-token visits at 128 per
skipped window.
[Broadword Implementation of Rank/Select Queries](https://vigna.di.unimi.it/papers/P4.7.pdf)

| Input | Anchor budget | Routes using fallback | Logical token visits, four-window → balanced |
| --- | ---: | ---: | ---: |
| Qwen, six 12,288-token routes | 5/8 | 4 | 1,179,648 → 294,912 |
| Granite, six 2,048-token routes | 5/8 | 6 | 294,912 → 98,304 |
| Synthetic, 12 density cases | 5/8 | 4 | 1,179,648 → 294,912 |
| Synthetic, 12 density cases | 6/8 | 3 | 884,736 → 147,456 |

The Qwen 5/8 arena holds 14 samples with the balanced placement
and five with the four-window placement. The Granite 5/8 arena
holds one packed sample with the balanced placement. The 6/8
budget fits the predictive stream for all real routes in the map
sweep. The benchmark uses identical arena sizes for each pair.

All 408 RTX 3080 map comparisons matched both stable maps and
expert ends. The 96 balanced rows also matched the paired
four-window rows in resident metadata, prepare peak, packed
payload demand, fallback selection, and patch allocation. The CPU
reference reconstructed the used payload in both modes. Logical
visits exclude replication across combine output columns.
[Balanced anchor map and payload checks](token-window-checkpoint-balanced-maps.csv)

All 1,320 CUDA Graph replays matched the stable maps and fused
combine output. The balanced layouts accounted for 480 replays,
176 of which used sampled anchors. Both capacity-switch fixtures
alternated between packed and sampled anchors within one capture.
The second fixture used 17 experts, 3,583 tokens and a partial last
window, exercising sample pairs that cross the expert row boundary.
[Balanced anchor CUDA Graph replays](token-window-checkpoint-balanced-graph.csv)

A 65,536-token input with 63,488 assignments to the first of two
experts forced both layouts into fallback at a 32-word budget.
Both maps and fused combine matched bitwise. The 17-expert fixture
also recovered both maps with a nine-word API budget, the minimum
for packing its one stored sample.

All 66 Qwen expert-projection rows matched FC1, FC2, combine and
end-to-end output bitwise. The eight balanced rows all selected
the 5/8 fallback, including both layer-19 routing captures and both
the staged and fused paths. Paired layouts had identical prepare,
FC1, combine and total allocator peaks.
[Balanced anchors with Qwen expert projections](token-window-checkpoint-balanced-qwen.csv)

All 396 Granite expert-projection rows matched the same four
outputs. The 5/8 variants used the balanced fallback in all six
2,048-token inputs and two of the six 4,096-token inputs. In the
paired variants, the prepare, FC1, combine and total allocator
peaks were identical.
[Balanced anchors with Granite expert projections](token-window-checkpoint-balanced-granite.csv)

The speed run stopped at its baseline check. All 45 samples showed
2% video decoder utilization, with 3–12% overall GPU utilization
and no WSL-visible compute process.

```sh
flock /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_checkpoint_route QWEN_JSONL \
  --granite GRANITE_MODEL CORPUS_PARQUET --windows 128 512 --adaptive-checkpoints \
  --exchange-patch-divisors 16 --anchor-budget-eighths 5 6 --balanced-anchor-budget-eighths 5 6
flock /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_checkpoint_route QWEN_JSONL \
  --granite GRANITE_MODEL CORPUS_PARQUET --windows 512 --graph --fused-combine --adaptive-checkpoints \
  --exchange-patch-divisors 16 --anchor-budget-eighths 5 6 --balanced-anchor-budget-eighths 5 6
```

#### Shift the prediction residual before packing

For each expert the planner already tests an absolute anchor and
a ZigZag residual relative to the linear prediction derived from
expert ends. The shifted option also finds the smallest residual
over stored windows. It subtracts this minimum from each residual
and packs the unsigned offsets in 0, 4 or 8 bits. The implicit zero
anchor is outside this fit. The encoder selects the shifted stream
when its word count, including a header, is strictly smaller than
that of the previous choice.

Directory tag 7 identifies the shifted stream. The header contains
the ZigZag minimum in bits 0–16 and the width code above it. Each
lookup reads the header and adds the unsigned offset and the linear
prediction. Arena size, directory width and balanced fallback use
the previous allocation. Reducing the packed demand can eliminate
fallback for an entire route. A shifted expert also adds a header
load to the packed query path.

The encoding applies frame of reference to prediction errors.
LeCo describes model-plus-residual compression, and L3 maps learned
models and packed deltas to GPU storage and random access. Here the
predictor comes from the route's existing expert ends and the
per-expert choice is a word-budget calculation with a CUDA Graph
fallback.
[LeCo](https://people.iiis.tsinghua.edu.cn/~huanchen/publications/leco-sigmod24.pdf) ·
[L3](https://people.iiis.tsinghua.edu.cn/~huanchen/publications/L3-sigmod26.pdf)

| Input | Budget | Packed demand, balanced → shifted words | Fallbacks, balanced → shifted | Fallback token visits, balanced → shifted |
| --- | ---: | ---: | ---: | ---: |
| Qwen, six 12,288-token routes | 5/8 | 10,950 → 9,966 | 4 → 0 | 294,912 → 0 |
| Granite, six 2,048-token routes | 5/8 | 192 → 192 | 6 → 6 | 98,304 → 98,304 |
| Synthetic, 12 density cases | 5/8 | 9,609 → 9,029 | 4 → 3 | 294,912 → 221,184 |
| Synthetic, 12 density cases | 6/8 | 9,609 → 9,029 | 3 → 3 | 147,456 → 147,456 |

Packed demand includes headers and sums the hypothetical stream
lengths even for routes that use sampled anchors. The six Qwen
payloads all fit the 1,792-word arena with shifting. The combined
slot-exchange layouts hold the metadata at 34,868 bytes per Qwen
route. The Granite rows have only four windows, so the extra header
does not pay for a narrower payload there.

All 408 RTX 3080 map comparisons matched both stable maps and
expert ends. The 96 shifted rows preserved the paired balanced
rows' metadata bytes, prepare peak, and patch allocation. The
independent CPU reference matched the used directory and payload
in packed and sampled modes.
[Shifted anchor map and payload checks](token-window-checkpoint-shifted-maps.csv)

All 1,364 CUDA Graph replays matched both stable maps and the
fused combine output. The shifted layouts accounted for 496
replays, of which 136 used sampled fallback. In a 24-window
fixture, the shifted layout occupied exactly 14 words on one
input and zero on the next in the same capture. The 14-word
arena used packed anchors on both inputs. The balanced layout
used sampled fallback on the input with the shifted residuals.
[Shifted anchors under CUDA Graph replay](token-window-checkpoint-shifted-graph.csv)

All 66 Qwen expert-projection rows matched FC1, FC2, combine and
end-to-end output bitwise. Both layer-19 captures moved from sampled
fallback to packed anchors at 5/8 in the staged and fused paths.
The fused patch-exchange routes needed 1,780 and 1,779 words and
preserved the paired prepare, FC1, combine and total allocator peaks.
[Shifted anchors with Qwen expert projections](token-window-checkpoint-shifted-qwen.csv)

All 396 Granite expert-projection rows matched the same four
outputs. Two 4,096-token captures used 80 → 73 and 74 → 69
words. Both still exceeded the 64-word arena, so every Granite
capture kept its previous packed or sampled path. Paired memory
peaks were identical for prepare, FC1, combine and total.
[Shifted anchors with Granite expert projections](token-window-checkpoint-shifted-granite.csv)

The speed run stopped at its baseline check. All 45 samples showed
1–2% video decoder utilization, with 3–12% overall GPU utilization
and no WSL-visible compute process.

```sh
flock /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_checkpoint_route QWEN_JSONL \
  --granite GRANITE_MODEL CORPUS_PARQUET --windows 128 512 --adaptive-checkpoints \
  --exchange-patch-divisors 16 --balanced-anchor-budget-eighths 5 6 --shifted-anchor-budget-eighths 5 6
flock /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_checkpoint_route QWEN_JSONL \
  --granite GRANITE_MODEL CORPUS_PARQUET --windows 512 --graph --fused-combine --adaptive-checkpoints \
  --exchange-patch-divisors 16 --balanced-anchor-budget-eighths 5 6 --shifted-anchor-budget-eighths 5 6
```

#### Tighten the alignment between expert anchor streams

The byte layout uses the smallest address unit that spans the
fixed arena with the existing 13-bit offsets. It uses bytes through
8 KiB, halfwords through 16 KiB, and words through 32 KiB. Within
each expert's stream the anchors retain their 0-, 4-, 8- or 16-bit
widths. The shifted header takes three bytes with byte offsets
and four bytes with the wider address units. The planner includes
this header and rounds each stream to its address unit.

Directory lengths and offsets use the same units. The budget,
sampled fallback and GPU allocation remain word-based. In the
tight layouts, direct lookup loads one byte for a nibble or
an 8-bit value and two bytes for a 16-bit value. Limiting padding
reduces packed demand but can increase the number of loads per
lookup. Stream VByte separates byte-oriented integer payloads
from their control stream. L3 arranges word-aligned residuals for
sequential GPU decoding across lanes. This layout uses an offset
directory for random access to fixed-width anchor residuals and
packs short per-expert streams within a CUDA Graph arena.
[Stream VByte](https://arxiv.org/abs/1709.08990) ·
[L3](https://people.iiis.tsinghua.edu.cn/~huanchen/publications/L3-sigmod26.pdf)

| Input | Budget | Packed demand, word layout → tighter layout (bytes) | Fallbacks, word → tighter | Fallback token visits, word → tighter |
| --- | ---: | ---: | ---: | ---: |
| Qwen, six 12,288-token routes | 5/8 | 39,864 → 38,087 | 0 → 0 | 0 → 0 |
| Qwen, six 12,288-token routes | 6/8 | 39,864 → 39,532 | 0 → 0 | 0 → 0 |
| Granite, six 2,048-token routes | 5/8 | 768 → 546 | 6 → 0 | 98,304 → 0 |
| Synthetic, 12 density cases | 5/8 | 36,116 → 34,527 | 3 → 3 | 221,184 → 221,184 |

Packed demand includes headers and stream padding even when a
route stores sampled fallback. Each Granite route now needs
86–95 bytes and fits the 96-byte arena. With patch exchange,
the no-fallback metadata size falls from 876 bytes in the 6/8
word layout to 844 bytes in the 5/8 byte layout. Qwen already fits
at 5/8 with word offsets. Its 6/8 arena uses two-byte offsets,
which allow less padding reduction than the one-byte offsets at
5/8.

All 408 RTX 3080 map comparisons matched both stable maps and
expert ends. The 96 tighter-layout rows preserved the paired
layouts' metadata, prepare peak and patch allocation at equal
budgets. The CPU encoder independently checked each used
directory and payload, including sampled fallback.
[Tighter anchor map and payload checks](token-window-checkpoint-byte-maps.csv)

All 1,408 CUDA Graph replays matched both stable maps and fused
combine output. Of the 512 tighter-layout replays, 64 used sampled
anchors. In the eight-expert fixture the word stream needs 32 bytes
and falls back at the 24-byte budget. The byte stream fits exactly.
The next input in the same capture needs no payload words.
[Tighter anchors under CUDA Graph replay](token-window-checkpoint-byte-graph.csv)

All 66 Qwen expert-projection rows matched FC1, FC2, combine and
end-to-end output bitwise. The two layer-19 captures needed 6,807
and 6,802 bytes at 5/8 with the byte layout. The paired prepare,
FC1, combine and total allocator peaks were unchanged.
[Tighter anchors with Qwen expert projections](token-window-checkpoint-byte-qwen.csv)

All 396 Granite expert-projection rows matched FC1, FC2, combine
and end-to-end output bitwise. At 5/8, byte addressing eliminated
fallback on all six 2,048-token captures and the two 4,096-token
captures that had required it. The six 4,096-token streams took
221–252 bytes and fit the 256-byte arena. The paired prepare,
FC1, combine and total allocator peaks were unchanged.
[Tighter anchors with Granite expert projections](token-window-checkpoint-byte-granite.csv)

The byte and halfword paths also matched the reference with
residual shifting disabled. The separate check covered a full
24-byte arena, an arena just above 8 KiB, and sampled fallback
on a 4,097-token input.

The timing run stopped at its baseline check. All 45 samples
showed 1–2% video decoder use, with 3–13% overall GPU utilization
and no WSL-visible compute process.

```sh
flock /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_checkpoint_route QWEN_JSONL \
  --granite GRANITE_MODEL CORPUS_PARQUET --windows 128 512 --adaptive-checkpoints \
  --exchange-patch-divisors 16 --shifted-anchor-budget-eighths 5 6 --byte-anchor-budget-eighths 5 6
flock /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_checkpoint_route QWEN_JSONL \
  --granite GRANITE_MODEL CORPUS_PARQUET --windows 512 --graph --fused-combine --adaptive-checkpoints \
  --exchange-patch-divisors 16 --shifted-anchor-budget-eighths 5 6 --byte-anchor-budget-eighths 5 6
```

#### Reconstruct anchors from an eight-bit tail count during preparation

An adaptive checkpoint word already gives the expert's cumulative
count through the first 384 tokens of its window, including when
the word contains a promotion tag. The builder stores the count
of the last 128 tokens in temporary one-byte entries. Each token
can visit a given expert at most once, so the count fits in a byte.
The sum of the checkpoint prefix and the tail count gives the
entire window count. An exclusive scan across windows reconstructs
the exact anchor sequence and a reduction supplies the expert total.

The anchor planner and emitter each reconstruct this sequence on
chip. The emitter rereads the checkpoint words and tail counts
for its scan. The temporary 16-bit anchor matrix and its dedicated
per-expert scan kernel are removed from preparation. The emitter
writes the same packed or sampled payload for FC1 and combine.

Rank9 similarly reconstructs ranks from hierarchical counters.
Here the builder reconstructs per-expert anchors from an existing
checkpoint prefix and a bounded tail count, and only the
reconstruction scratch changes.
[Broadword Implementation of Rank/Select Queries](https://vigna.di.unimi.it/papers/P4.7.pdf)

| Input with patch exchange | Anchor budget | Resident metadata median (bytes) | Prepare peak median, byte anchors → tail scratch (bytes) |
| --- | ---: | ---: | ---: |
| Qwen, six 12,288-token routes | 5/8 | 34,868 | 48,128 → 41,984 |
| Qwen, six 12,288-token routes | 6/8 | 36,404 | 49,664 → 43,520 |
| Granite, six 2,048-token routes | 5/8 | 844 | 3,584 → 3,584 |
| Synthetic, 12 density cases | 5/8 | 13,108 | 18,944 → 16,640 |
| Synthetic, 12 density cases | 6/8 | 13,684 | 19,712 → 17,408 |

All 408 RTX 3080 map comparisons matched both stable maps and
expert ends. The reference also checked the checkpoint words,
anchor directory, used payload and patch words. All 96 tail-scratch
rows kept the paired byte layout's metadata size and fallback
selection. The Qwen scratch falls from 12,288 to 6,144 bytes. For
2,048-token Granite it falls from 256 to 128 bytes, which uses the
same allocator size class. The measured peak reduction for each
pair matches the scratch difference after rounding allocations to
512 bytes.
[Tail-scratch anchor and map checks](token-window-checkpoint-tail-scratch-maps.csv)

All 1,408 CUDA Graph replays, including 512 with tail scratch, matched
the reference. The cases included 65,536 tokens assigned to a single
expert, an odd number of experts with a partial last window, and live
inputs that switch between packed anchors and sampled fallback.
[Tail-scratch graph replays](token-window-checkpoint-tail-scratch-graph.csv)

Bitwise real-weight checks compared FC1, expert output, combine and
the full layer. Qwen matched across 66 cases and Granite across 396.
For the paired methods, metadata and the measured FC1, combine and
full-layer peaks were unchanged. Qwen preparation saved 6,144 bytes
per paired case. Both 2,048- and 4,096-token Granite expert runs
had identical preparation peaks.
[Qwen real-weight checks](token-window-checkpoint-tail-scratch-qwen.csv)
[Granite real-weight checks](token-window-checkpoint-tail-scratch-granite.csv)

```sh
flock /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_checkpoint_route QWEN_JSONL \
  --granite GRANITE_MODEL CORPUS_PARQUET --windows 128 512 --adaptive-checkpoints \
  --exchange-patch-divisors 16 --byte-anchor-budget-eighths 5 6 --tail-anchor-budget-eighths 5 6
flock /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_checkpoint_route QWEN_JSONL \
  --granite GRANITE_MODEL CORPUS_PARQUET --windows 512 --graph --fused-combine --adaptive-checkpoints \
  --exchange-patch-divisors 16 --byte-anchor-budget-eighths 5 6 --tail-anchor-budget-eighths 5 6
flock /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_qwen_tree_layer QWEN_JSONL QWEN_LAYER \
  --sizes 12288 --implicit-offsets --tree-budget-bits 9 --checkpoint-windows 128 512 --checkpoint-fused \
  --adaptive-checkpoints --exchange-patch-divisors 16 --byte-anchor-budget-eighths 5 --tail-anchor-budget-eighths 5
flock /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_bitmap GRANITE_MODEL CORPUS_PARQUET GRANITE_CSV \
  --sizes 2048 4096 --tree-windows 2048 16384 --tree-cutoff smallest --tree-implicit-offsets --tree-budget-bits 6.95 \
  --checkpoint-windows 128 512 --checkpoint-fused --adaptive-checkpoints --exchange-patch-divisors 16 \
  --byte-anchor-budget-eighths 5 --tail-anchor-budget-eighths 5 --quotient-bits 2 --bitmap-cutoffs 4 --allocation-only
```

After the exact checks released the GPU lock, the WSL baseline
recorded 45 samples. Forty-four showed 34–40% GPU use, and the
remaining sample showed 0%. Video decode was 7–15% and encode
was 0% throughout. No compute process was visible to WSL.
Eight follow-up samples showed 39–42% GPU use and 11–12% video
decode. This load left the preparation speed comparison pending.
[RTX 3080 desktop baseline](token-window-checkpoint-tail-scratch-desktop.csv)
[Follow-up desktop samples](token-window-checkpoint-tail-scratch-desktop-followup.csv)

The paired benchmark can record preparation on a lightly loaded
Windows desktop. It rotates and reverses the order of the byte
layout, tail scratch and a second graph of the byte layout. The
second graph measures same-code variance. Each timing averages
64 builds within one CUDA Graph and the CSV retains the six
timings and GPU telemetry for each round. Samples with known
competing GPU workloads are unsuitable for comparing speed.

```sh
flock /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_checkpoint_prepare_pairs QWEN_JSONL \
  --granite GRANITE_MODEL CORPUS_PARQUET --synthetic
```

#### Group anchors by width and store each group in window order

A checkpoint lookup needs the anchor at one window for many
experts. The tail layout stores all windows of each expert
together. The grouped layout keeps each expert's chosen exact
encoding, sorts experts by encoding and width, then stores each
window across the members of a group. The 16-bit expert directory
entry stores the group and the expert's rank within it. A 40-byte
table in the same arena gives each group's start and size. Within
a shifted group, the three-byte per-expert biases precede its
window data. A writer owns the two nibbles of each full byte,
and an odd group has one zero padding nibble per window.

The group table counts against the same arena budget as the
tail layout. Preparation uses the same eight-bit tail counts
with one extra byte per expert to identify partners that share
a byte. If the grouped payload exceeds the budget, the route
uses the balanced samples and recounts the intervening windows.

SIMD-BP128 uses vertical bit packing to place values read
together within a uniform-width block. Here the groups follow
expert-specific anchor widths, with direct lookup by window and
expert rank and a sampled fallback sized by the route's budget.
[Lemire and Boytsov, Decoding Billions of Integers per Second Through Vectorization](https://arxiv.org/abs/1209.2137)

At the 5/8 budget, the logical address model summed the unique
32-byte anchor sectors touched across experts for each window.
The model includes the packed values, bias headers and, when
used, the group table. It excludes the shared expert directory
and ignores cache reuse and individual warp instructions.

| Input | Cases packed in both layouts | Tail sectors | Grouped sectors |
| --- | ---: | ---: | ---: |
| Qwen, 12,288 tokens | 6 of 6 | 26,347 | 2,931 |
| Synthetic, varying expert counts and density | 9 of 12 | 21,575 | 2,109 |
| Granite, 2,048 tokens | 0 of 6 | | |

For Qwen the payload grew by a median of 48 bytes inside its
existing arena. All six Granite cases fit in the 96-byte arena
with expert-major anchors and fell back with the group table.
The modeled sector counts describe addresses, with speed and
hardware traffic left to measurement.
[Grouped anchor sector model](token-window-checkpoint-grouped-anchors-sectors.csv)
[NVIDIA CUDA Best Practices Guide, coalesced access](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory)

All 408 RTX 3080 map comparisons matched the stable maps and
expert ends. The independent encoder also reproduced the group
descriptors, every used byte, and the balanced samples when the
arena was too small. Resident route metadata matched the tail
layout for every paired case.

| Input with patch exchange, 5/8 budget | Resident bytes (median) | Prepare peak, tail → grouped (median bytes) | Tail → grouped fallbacks |
| --- | ---: | ---: | ---: |
| Qwen, 12,288 tokens | 34,868 | 41,984 → 42,496 | 0 → 0 |
| Granite, 2,048 tokens | 844 | 3,584 → 4,096 | 0 → 6 |
| Synthetic density cases | 13,108 | 16,640 → 17,152 | 3 → 3 |

At 6/8 the larger Qwen arena uses halfword-aligned streams in
the tail layout. The grouped layout uses byte addresses in its
table and needs 184 fewer bytes of payload at the median. Four
of six Granite routes still fall back at this budget.
[Grouped anchor map and allocation checks](token-window-checkpoint-grouped-anchors-maps.csv)

All 1,496 CUDA Graph replays were bitwise exact, including 544
with grouped anchors. The live inputs exercised changes between
packed storage and sampled fallback, all shifted widths, an odd
number of four-bit codes in one group, and the 65,536-token edge.
[Grouped anchor graph replays](token-window-checkpoint-grouped-anchors-graph.csv)

The Qwen layer check with real expert weights matched all 66
comparisons bitwise at FC1, expert output, combine and full
layer output. Across the paired Qwen runs the grouped layout
used 512 extra preparation bytes and had identical FC1,
combine and full-layer peaks. Qwen lookups borrow the router's
393,216-byte array of expert IDs, as does the tail layout.
[Grouped anchors with real Qwen layer weights](token-window-checkpoint-grouped-anchors-qwen.csv)

The Granite real-weight run matched all 396 comparisons bitwise
through the same four stages. At the 5/8 budget, all 48 grouped
comparisons fell back across the 2,048- and 4,096-token cases.
The paired tail layout stayed packed. Resident metadata and
FC1, combine and full-layer peaks matched across the pairs.
Grouped preparation used 512 extra bytes per comparison.
[Grouped anchors with real Granite layer weights](token-window-checkpoint-grouped-anchors-granite.csv)

```sh
flock /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_checkpoint_anchors QWEN_JSONL \
  --granite GRANITE_MODEL CORPUS_PARQUET --grouped-sectors 5
flock /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_checkpoint_route QWEN_JSONL \
  --granite GRANITE_MODEL CORPUS_PARQUET --windows 128 512 --adaptive-checkpoints \
  --exchange-patch-divisors 16 --tail-anchor-budget-eighths 5 6 --grouped-anchor-budget-eighths 5 6
flock /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_checkpoint_route QWEN_JSONL \
  --granite GRANITE_MODEL CORPUS_PARQUET --windows 512 --graph --fused-combine --adaptive-checkpoints \
  --exchange-patch-divisors 16 --tail-anchor-budget-eighths 5 6 --grouped-anchor-budget-eighths 5 6
flock /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_qwen_tree_layer QWEN_JSONL QWEN_LAYER \
  --sizes 12288 --implicit-offsets --tree-budget-bits 9 --checkpoint-windows 128 512 --checkpoint-fused \
  --adaptive-checkpoints --exchange-patch-divisors 16 --tail-anchor-budget-eighths 5 --grouped-anchor-budget-eighths 5
flock /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_bitmap GRANITE_MODEL CORPUS_PARQUET GRANITE_CSV \
  --sizes 2048 4096 --tree-windows 2048 16384 --tree-cutoff smallest --tree-implicit-offsets --tree-budget-bits 6.95 \
  --checkpoint-windows 128 512 --checkpoint-fused --adaptive-checkpoints --exchange-patch-divisors 16 \
  --tail-anchor-budget-eighths 5 --grouped-anchor-budget-eighths 5 --quotient-bits 2 --bitmap-cutoffs 4 --allocation-only
```

GPU use rose from 8% to 31% in the eight samples taken before
the paired run. The benchmark deferred the speed comparison.
CUDA Graph capture and replay passed a smoke check for all four
stages, with the elapsed values discarded.
[Desktop samples before grouped anchor timing](token-window-checkpoint-grouped-anchors-desktop.csv)

```sh
for stage in prepare select rank combine; do
  flock /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_checkpoint_prepare_pairs QWEN_JSONL \
    --granite GRANITE_MODEL CORPUS_PARQUET --synthetic --grouped --stage "$stage"
done
```

#### Store group counts inline for short expert directories

For 10 to 63 experts, four bits encode the group and six bits
encode an expert's rank in its group. The six high bits of
each of the first ten directory entries encode one group count.
The reader uses the same group order and the window stride to
reconstruct each start with a prefix sum. This removes the
40-byte table from the anchor arena and keeps the same resident
directory size. The layout still requires the temporary array
for experts that share a byte.

All six captured 2,048-token Granite routes fit in their 96-byte
arena. The fixed-table layout required 121–136 bytes and fell
back in all six. The inline layout required 81–96 bytes and
matched both stable maps, expert ends and fused combine bitwise.
The address model counted 54 sectors in the tail layout and 44
in the inline layout for these six routes. It treats reads of the
expert directory as common to both layouts.
[Inline-group address model](token-window-checkpoint-grouped-inline-sectors.csv)

All 264 comparisons with real Granite expert weights matched
bitwise at FC1, expert output, combine and full layer output.
All 48 inline comparisons stayed packed, including the twelve
2,048- and 4,096-token routes under staged and fused lookups,
with and without patch exchange. The fixed group table fell
back in all those comparisons. The inline layout required
224–252 bytes in the 4,096-token routes' 256-byte arena.
The fixed and inline group layouts had the same preparation
peak, and both matched the tail layout's measured FC1, combine
and full-layer peaks.
[Inline group counts with real Granite layer weights](token-window-checkpoint-grouped-inline-granite.csv)

```sh
flock /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_checkpoint_anchors QWEN_JSONL \
  --granite GRANITE_MODEL CORPUS_PARQUET --grouped-sectors 5 --inline-anchor-groups
flock /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_checkpoint_route QWEN_JSONL \
  --granite GRANITE_MODEL CORPUS_PARQUET --windows 512 --adaptive-checkpoints --exchange-patch-divisors 16 \
  --tail-anchor-budget-eighths 5 --grouped-anchor-budget-eighths 5 --inline-anchor-groups
flock /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_bitmap GRANITE_MODEL CORPUS_PARQUET GRANITE_CSV \
  --sizes 2048 4096 --checkpoint-windows 512 --checkpoint-fused --adaptive-checkpoints --exchange-patch-divisors 16 \
  --tail-anchor-budget-eighths 5 --grouped-anchor-budget-eighths 5 --inline-anchor-groups --allocation-only
```

## 9. Bound the borrowed router IDs with checkpoint counts

The token-window checkpoint route stores 320–12,800 bytes, but lookups
also read the router's ID tensor. That tensor is 1 byte per assignment
in UInt8, `ceil(log2 E)` bits when packed, and 4 bytes in the int32
used above. It is now the largest part of the resident route.

Consecutive checkpoints differ by each expert's exact count in a window.
A decoder that already holds the checkpoints therefore has a free,
exact frequency table for every window. With counts `c_1..c_E` over `n`
slots, an enumerative or arithmetic code needs at least
`log2(n! / prod c_e!)` bits per window. A second bound also removes
experts already chosen by the current token, which a sequential decoder
can track. This section reports both bounds without implementing a
codec.

Enumerative coding with known counts and semi-static arithmetic coding
are classical. Interleaved rANS shows that such codes can be decoded in
parallel on GPUs. Here the frequency table needs no extra bytes,
because the rank reconstruction already stores it. Checkpoint lookups
already scan the window prefix in order, which fits a sequential decode.
[Enumerative source encoding](https://doi.org/10.1109/TIT.1973.1054929) ·
[Massively parallel ANS decoding on GPUs](https://doi.org/10.1145/3337821.3337888)

All rows use real routes. Qwen3.6-35B-A3B (256 experts, top-8) covers
40 layers at two disjoint 4,096-token offsets of the decode trace.
Granite (32 experts, top-8) covers 24 layers of the 2,048-token
development and validation prefills. Values are bits per assignment,
totalled over all cases.

| Encoding of the IDs | Qwen | Granite |
|---|---:|---:|
| Fixed width, `ceil(log2 E)` | 8.000 | 5.000 |
| Order-0 entropy with a global table (table excluded) | 6.811 | 4.708 |
| Previous token's experts vs. others (table excluded) | 6.513 | 4.644 |
| Window counts, 64 tokens | 5.452 | 4.449 |
| Window counts, 128 tokens | 5.807 | 4.555 |
| Window counts, 256 tokens | 6.096 | 4.622 |
| Window counts, 512 tokens | 6.351 | 4.658 |

The checkpoints add 8.125, 4.125, 2.125 and 1.125 bits per Qwen
assignment and 1.031, 0.531, 0.281 and 0.156 bits per Granite assignment
at windows of 64, 128, 256 and 512 tokens. For Granite the 512-token
window is best: IDs plus checkpoints take 4.81 bits per assignment,
compared with 5.16 bits for packed 5-bit IDs plus the same checkpoints.
For Qwen the 512-token window is also best: 7.48 bits per assignment,
compared with 9.13 bits for UInt8 IDs plus checkpoints. That is 18%
less resident routing state for Qwen and 7% less for Granite. Removing
each token's already-chosen experts lowers the layer-19 window bounds
by a further 2–5% (CSV columns `window*_distinct_ids_bytes`).

Previous-token reuse ranged from 4% (Qwen layer 0) to 61% (Granite).
Even so, the two-part previous-token model saves less than the
512-token window counts. Those counts cost no extra table bytes.

Limits: these are lower bounds. A real arithmetic coder adds at most a
few bytes per window to terminate its state, and interleaved streams add
per-stream state. No codec or CUDA decoder exists yet, so preparation
and lookup costs are unknown. A decoder would have to decode the window
prefix for every FC1 and combine tile. The Qwen trace comes from
MLX 4-bit decode tokens, not a batched prefill. A useful codec could at
most remove about 18% (Qwen) or 7% (Granite) of resident routing state.
That is small next to the checkpoint savings, so this direction is
recorded as a bound rather than pursued as a format.
[ID entropy bounds](id-entropy-bounds.csv)

```sh
python -m experiments.compact_moe_route.id_entropy results/rtx3080/routing-storage/id-entropy-bounds.csv \
  --qwen QWEN_JSONL --granite GRANITE_ROUTE_PT --distinct-layers 19
```

## 10. Order-free token expert sets

> **Scope note (sections 10–22).** These sections form an auxiliary track.
> They drop the router's slot order, so the combine adds each token's
> weighted rows in a different order than the original route. They are
> therefore not lossless with respect to the original routing under this
> study's criterion, which requires the exact route including slot order.
> Sections 18–21 are also sequential replay coders rather than lookup
> formats. The main line is the slot-order-preserving checkpoint route of
> sections 7–9 (from 22779f0) and its controls; see section 23.

Section 9 counts the router's slot order as information. That order is
the score rank of each token's experts, worth `log2(k!)` bits per token
(1.91 bits per assignment at top-8). The expert-major rows do not depend
on it. Rows are stable in token order, so both the FC1 gather map and the
FC2 rows are the same for any slot order. Only two things use slot order.
The combine pairs each probability with its expert, and it adds the
weighted rows in slot order. Sorting each token's slots by expert ID at
preparation, and permuting the probabilities the same way, keeps every
assignment and its weight exactly. The route can then drop slot order
and store only the token's expert set:

- **Combinadic rank.** Sum `C(e_i, i+1)` over the ascending experts
  `e_1 < ... < e_k`. This gives one fixed-width integer per token with
  `ceil(log2 C(E, k))` bits. It is 24 bits for Granite (32 experts,
  top-8) and 49 bits for Qwen (256 experts, top-8). A greedy search over
  a binomial table decodes it.
- **Expert mask.** One `E`-bit word per token. Set bits come out in
  ascending expert order.

Under the per-window incidence bound `sum_e log2 C(W, c_e)`, an
order-free route needs 2.77 (Granite) and 4.66 (Qwen) bits per
assignment at 512-token windows. That compares with 4.66 and 6.35 bits
for the slot-ordered bound in section 9.

| Bits per assignment | Qwen | Granite |
|---|---:|---:|
| UInt8 IDs | 8.000 | 8.000 |
| Packed slot-ordered IDs | 8.000 | 5.000 |
| Combinadic rank, bit-packed | 6.125 | 3.000 |
| Combinadic rank in 16/32/64-bit words | 8.000 | 4.000 |
| Expert mask | 32.000 | 4.000 |
| Order-free bound, 512-token windows | 4.660 | 2.769 |
| Order-free bound, 128-token windows | 4.077 | 2.658 |

With 512-token checkpoints (0.156 or 1.125 bits per assignment), a
Granite route takes 3.16 bits per assignment with packed combinadic
ranks and 4.16 with masks. That compares with 5.16 for packed IDs. A Qwen
route takes 7.25 bits per assignment with packed ranks, compared with
9.13 for UInt8 IDs. After preparation the route no longer needs the
router's ID tensor.

All 128 real routes passed the checks. These are 40 Qwen layers at two
4,096-token offsets and 24 Granite layers in two 2,048-token prefills.
Combinadic and mask codes round-tripped exactly. The FC1 gather map built
from the expert-sorted slots matched the slot-ordered stable map. The
expert-major row of every slot matched once its slot was moved to its
sorted position.

The one semantic change is the combine's summation order. It now runs
in ascending expert order instead of score order. With BF16 expert rows,
FP32 accumulation and 256 columns, the reordered FP32 sums differed from
the slot-order sums in 3.6–7.6% of elements for Granite, using the
router's actual FP16 probabilities. They differed in 59–61% of elements
for Qwen, which used synthetic softmax probabilities because the trace
has no weights. After rounding to BF16, at most 0.01% of elements
differed. The result stays deterministic, but bitwise equality with a
score-ordered reference requires the same expert-ordered reference.

Prior work: the combinatorial number system and enumerative coding rank
k-subsets. The pinned Triton routing builds a token-major expert
bitmatrix as an intermediate before sorting. GShard-style dispatch
uses dense token-by-expert masks. Here the set code becomes the only
resident routing state after preparation. Token-window checkpoints
supply expert-major ranks, and the probabilities are canonicalized with
the slots.
[Combinatorial number system (Knuth, TAOCP 7.2.1.3)](https://www-cs-faculty.stanford.edu/~knuth/taocp.html) ·
[Triton SortTokens bitmatrix](https://github.com/triton-lang/triton/blob/dd1bbc52b34d202dfe5ffea1e04fb16166c5c04e/python/triton_kernels/triton_kernels/routing.py#L85-L158) ·
[GShard](https://arxiv.org/abs/2006.16668)

Limits: no CUDA decoder exists yet. A combinadic rank needs `k`
dependent table searches to decode. The checkpoint lookup decodes every
token in the window prefix, so this cost repeats in each FC1 and combine
tile. The mask decodes with population counts but only saves bytes when
`E/k < 8` (Granite, but not Qwen). Packed 49-bit Qwen ranks cross word
boundaries. Word-aligned 64-bit ranks save nothing over UInt8 IDs.
Preparation and lookup times are unmeasured.
[Order-free set checks](order-free-sets.csv)

```sh
python -m experiments.compact_moe_route.order_free_sets results/rtx3080/routing-storage/order-free-sets.csv \
  --qwen QWEN_JSONL --granite GRANITE_ROUTE_PT
```

## 11. Expert-mask route on CUDA

This section implements the order-free mask from section 10 for up to 32
experts. Preparation runs one Triton program per window. It ORs each
token's top-k IDs into an `int32` mask and writes the token's
probabilities in ascending expert order. The slot is the population
count of the lower mask bits. It also stores the window's expert counts,
then scans them into checkpoints and inclusive expert ends as in the
checkpoint route. A lookup tile expands its tokens' masks into a
token-by-expert bit matrix. An exclusive cumulative sum over tokens,
plus the checkpoint and the recounted window prefix, gives each
assignment's expert-major row. An exclusive cumulative sum over experts
gives its canonical slot. Unlike the checkpoint route, the tile needs no
sort. Combine adds the weighted rows in ascending expert order.

After preparation the route keeps masks, offsets, checkpoints and the
reordered probabilities. The router's ID tensor is no longer read. For
the 2,048-token Granite prefills the resident index is 8,512 bytes at
512-token windows and 9,280 bytes at 128-token windows. The checkpoint
route reads a borrowed 16,384-byte UInt8 or 65,536-byte int32 ID tensor
plus 320 or 1,088 bytes. Both formats keep a probability tensor of the
same size.

All 123 checks passed bitwise. They cover 96 real Granite cases (24
layers × two prefills × windows of 128 and 512) and 24 synthetic cases.
The synthetic cases include a single token, unaligned windows,
65,536 top-1 assignments and clustered routes with 1–32 experts. They
compare masks, reordered probabilities, offsets, checkpoints, the FC1
gather map, the slot-to-row map and the BF16 combine. The reference
for every comparison is the expert-sorted stable route from section 10.
In three CUDA Graph replays the router IDs and probabilities changed
between replays, and the gather map, offsets and combine still matched.

Timing is deferred. During this work the Windows desktop held the GPU
at 18–45% utilization with SM clocks of 390–465 MHz. No WSL-visible
process caused it.
[Mask route checks](mask-route-checks.csv)

```sh
flock -x /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.check_mask_route \
  results/rtx3080/routing-storage/mask-route-checks.csv --granite GRANITE_ROUTE_PT
```

## 12. Bit-packed combinadic route on CUDA

This section implements the combinadic code from section 10 for up to 256
experts and top-16, with ranks of at most 63 bits. Preparation runs one
Triton program per window. It ranks each slot among its token's experts,
writes the probabilities in that ascending order and sums
`C(e_i, i)` from a binomial table. It then ORs the rank into a
bit-packed `int32` word stream with atomics, spanning up to three words.
The window's expert counts form checkpoints as before. A lookup decodes
each token greedily, from `i = k` down to 1. Each step binary-searches
the table column `C(., i)` below the previous expert, in
`ceil(log2(E + 1))` steps. The recount of the window prefix decodes 32
tokens at a time. The tile's own tokens then give expert-major rows from
an exclusive token-wise sum of expert hits.

Resident index bytes include offsets, checkpoints and the packed ranks;
the probability tensor has the router's size in every format:

| Route | Packed ranks + checkpoints (B) | Checkpoints + borrowed UInt8 IDs (B) | Checkpoints + borrowed int32 IDs (B) |
|---|---:|---:|---:|
| Granite 2,048 tokens, 512-token windows | 6,464 | 16,704 | 65,856 |
| Granite 2,048 tokens, 128-token windows | 7,232 | 17,472 | 66,624 |
| Qwen 4,096 tokens, 512-token windows | 29,696 | 37,376 | 135,680 |

All 159 checks passed bitwise against the expert-sorted stable route.
They cover all 96 Granite cases, 20 Qwen cases (every fourth layer at
two 4,096-token offsets, with synthetic probabilities) and 40 synthetic
cases. The synthetic cases include partial last windows, 60, 64, 128 and
256 experts, top-4 and top-6, and a single token. Three CUDA Graph
replays with changing router outputs also matched. Each check compares
the decoded sets, reordered probabilities, offsets, checkpoints, both
maps and the BF16 combine.

The first version counted the window's `(token, slot)` IDs with
`tl.histogram(tl.reshape(block_2d, ...), mask=tl.reshape(mask_2d, ...))`.
With Triton 3.8 it miscounted whenever the mask was partly false. The
same values loaded as a flat 1D block, or histogrammed without a mask,
counted correctly. The fix counts flat loads at preparation and compares
expert lanes during the prefix recount. Every earlier masked histogram
in this repository takes a directly loaded 1D block; only histogram
outputs are reshaped there, so earlier results are unaffected.
[Histogram repro](../../../experiments/compact_moe_route/check_histogram_reshape.py)

Limits: the decode is `k` dependent binary searches per token. The prefix
recount repeats it for up to `W - 1` tokens per tile. FC1 and combine
cost is therefore expected to exceed the checkpoint route over borrowed
IDs, but it is unmeasured. The GPU still had external Windows load
during this work. Qwen savings over borrowed UInt8 IDs are 21% here and
need 49-bit packing.
[Combinadic route checks](combinadic-route-checks.csv)

```sh
flock -x /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.check_mask_route \
  results/rtx3080/routing-storage/combinadic-route-checks.csv --format combinadic \
  --granite GRANITE_ROUTE_PT --qwen QWEN_JSONL
flock -x /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.check_histogram_reshape
```

## 13. Store combinadic ranks, decode them once per lookup

Section 12 decodes ranks inside every lookup tile. Each 8-token combine
tile repeats `k` binary searches for every earlier token in its window.
A short smoke run under the external load suggested its combine was an
order of magnitude slower than the checkpoint route over borrowed IDs.
That run was not a measurement and is not recorded as a result.

The staged variant keeps the packed ranks as resident state. Before a
lookup it decodes every token once, in parallel and independently, into
a temporary ID workspace. That workspace is UInt8 below 256 experts and
Int16 at 256, because the checkpoint tile pads loads with `E`. The
slot-ordered checkpoint kernels then run unchanged. Their checkpoints
depend only on per-window counts, so the combinadic route's own
checkpoints serve the decoded, expert-ordered IDs directly. Combine
then adds rows in ascending expert order, matching section 10.

This changes the trade-off. Resident bytes stay at the packed rank size
(section 12 table). Each lookup adds a transient workspace of `T*k` bytes
(UInt8) or `2*T*k` bytes (Int16), plus one decode launch. The workspace
can be shared across layers. This suits routes that must stay alive for
a long time but are read rarely. One example is the per-layer routing
that training keeps for backward. With 24 Granite layers at 2,048
tokens, resident routing drops from 24 × 65,856 bytes (int32 IDs plus
512-token checkpoints) to 24 × 6,464 bytes, plus one shared
16,384-byte workspace.

All 159 checks passed bitwise, using the same cases as section 12. That
includes all 96 Granite cases, 20 Qwen cases, the synthetic edge cases
and three CUDA Graph replays with changing router outputs. Each check
compares the gather map, the slot-to-row map and the BF16 combine.
`bench_order_free.py` times the explicit, checkpoint, mask, combinadic
and staged routes in one paired, rotated run with a same-code control.
It refuses to time unless the GPU stays at no more than 5% utilization,
with no video decode, for 30 consecutive seconds. Timing remains
deferred.
[Staged combinadic checks](combinadic-staged-checks.csv)

```sh
flock -x /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.check_mask_route \
  results/rtx3080/routing-storage/combinadic-staged-checks.csv --format combinadic-staged \
  --granite GRANITE_ROUTE_PT --qwen QWEN_JSONL
flock -x /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_order_free OUT.csv \
  --granite GRANITE_ROUTE_PT --qwen QWEN_JSONL
```

## 14. Rank token sets within each window's expert alphabet

Checkpoints already give every window's per-expert counts. So the decoder
knows, without extra bytes, which experts occur in a window. A token's
sorted expert set can be ranked among the `C(a_w, k)` subsets of the
window's `a_w` active experts instead of `C(E, k)`. The rank width is
fixed within a window, so random access only needs one uint32 bit offset
per window (or a prefix sum over the count-derived widths). Decoding is
the section 13 combinadic decode followed by one lookup into the
window's compacted active-expert list. This is plain enumerative coding
(Cover, 1973) over a block-local alphabet. The only new element is that
the alphabet comes free from checkpoints the route keeps anyway.

`window_alphabet.py` measures sizes on all 40 Qwen layers (4,096-token
parts) and all 24 Granite layers (both 2,048-token parts). It compares
the following:

- the fixed combinadic rank (section 12)
- a global per-layer hot/cold split with a variable-length code (size-only)
- the window alphabet
- a per-window Bernoulli code (size-only, needs sequential decoding)
- the section 10 set bound

Values are bits per assignment. "+ckpt" adds checkpoints, int32 ends
and, for the alphabet, the window offsets.

| Model | W | Combinadic | Best hot/cold | Alphabet | Bernoulli | Set bound | Combinadic +ckpt | Alphabet +ckpt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen | 128 | 6.125 | 5.504 (h=32) | 5.121 | 4.379 | 4.077 | 10.250 | 9.277 |
| Qwen | 256 | 6.125 | 5.504 | 5.435 | 4.593 | 4.386 | 8.250 | 7.576 |
| Qwen | 512 | 6.125 | 5.504 | 5.679 | 4.797 | 4.660 | 7.250 | 6.812 |
| Granite | 128 | 3.000 | 2.944 (h=12) | 2.945 | 2.762 | 2.658 | 3.531 | 3.507 |
| Granite | 512 | 3.000 | 2.944 | 2.980 | 2.803 | 2.769 | 3.156 | 3.144 |

The gain is modest and depends on the model. For Qwen, the alphabet cuts
the best total (W512) from 7.25 to 6.81 bits per assignment, about 6%.
At W256 the cut is 8%. Small windows shrink the ranks a lot (4.27 bits
at W32), but their checkpoints cost far more than that saves. Granite
uses almost all 32 experts in every window, so the alphabet saves under
1%. The fixed per-window width still leaves 0.9 bits per assignment for
Qwen above the Bernoulli reference. Only a sequential entropy coder
could recover that, which would give up independent per-token decoding.
No GPU kernel exists for this variant yet. Its size is computed on CPU
from the same routes, and its timing is not measured.
[Window alphabet sizes](window-alphabet.csv)

```sh
python -m experiments.compact_moe_route.window_alphabet results/rtx3080/routing-storage/window-alphabet.csv \
  --granite GRANITE_ROUTE_PT --qwen QWEN_JSONL
```

## 15. Timing of the order-free routes (under external load)

`bench_order_free.py` ran with `--force` while another process kept the
GPU busy. Telemetry before and after each round showed 31-100%
utilization and SM clocks between 210 and 1,950 MHz. The run kept every
other guard: CUDA Graph timing, rotated order every round, and a repeated
same-code control. Control drift had a median of a few percent but
reached 55% in single rounds, so only medians over the 4 rounds × 3
layers (× 2 parts for Granite) are reported below. Differences below
about 20% are not resolved by this run. Hidden width is 1,024 for Granite
and 2,048 for Qwen. Qwen probabilities are synthetic, because the trace
has none.

| Model | Format | Prepare µs | Gather map µs | Combine µs | Total µs | Resident B | Prepare peak B |
|---|---|---:|---:|---:|---:|---:|---:|
| Granite 2048 | explicit | 62.1 | 0.2 | 55.7 | 118.0 | 131,200 | 539,136 |
| Granite 2048 | checkpoint128 | 5.3 | 5.1 | 57.9 | 68.3 | 66,624 | 1,536 |
| Granite 2048 | mask128 | 5.4 | 2.6 | 64.1 | 72.1 | 9,280 | 42,496 |
| Granite 2048 | combinadic128 | 8.4 | 31.7 | 403.0 | 443.1 | 7,232 | 40,960 |
| Granite 2048 | staged128 | 8.0 | 9.8 | 65.5 | 83.3 | 7,232 | 40,960 |
| Granite 2048 | staged512 | 19.9 | 10.8 | 66.6 | 97.2 | 6,464 | 40,448 |
| Qwen 4096 | explicit | 72.5 | 0.2 | 236.7 | 309.4 | 263,168 | 1,068,544 |
| Qwen 4096 | checkpoint128 | 4.5 | 5.1 | 239.3 | 248.9 | 147,968 | 16,896 |
| Qwen 4096 | combinadic128 | 9.3 | 90.0 | 1,810.8 | 1,910.1 | 41,984 | 108,032 |
| Qwen 4096 | staged128 | 9.3 | 16.3 | 252.8 | 278.4 | 41,984 | 108,032 |
| Qwen 4096 | staged512 | 21.3 | 17.4 | 253.0 | 291.7 | 29,696 | 95,744 |

The "explicit" gather map is the stored int32 array, so its gather time
is only the empty graph. Resident bytes for checkpoint routes include
the borrowed int32 router IDs.

Three results are large enough to survive the noise:

- Decoding inside every lookup tile does not work. The unstaged
  combinadic combine is 7× (Granite) and 7.6× (Qwen) slower than the
  checkpoint combine, and W512 makes it worse (940 and 5,097 µs).
- Staging fixes that. With one decode per lookup, combine is within 6-13%
  of the checkpoint route. The gather map costs 10-17 µs instead of 5-6,
  and prepare costs 8-21 µs instead of 5. Resident bytes stay 3.5-10× below
  checkpoints over borrowed IDs (Qwen 3.5-4.6×, Granite 9.2-10.2×) and
  6.3-20× below the explicit maps.
- Prepare scales with the window. One program per window does the
  sorting and packing, so W512 launches 4× fewer programs than W128 and
  prepare takes 2.3-2.5× longer.

The Granite expert mask (W128) stays close to the checkpoint route at
72 vs 68 µs total, with 9,280 resident bytes. At W512 its combine
slows down (112 µs), because each tile walks a longer window prefix.
[Order-free timing](order-free-timing.csv)

## 16. Window-alphabet route on CUDA

`alphabet_route.py` implements section 14 as a staged route. Prepare
runs three kernels. The first takes per-window histograms, which give
the raw checkpoint counts, each expert's local index and each window's
bit count. A `cumsum` turns the bit counts into window bit offsets. The
second packs the local ranks and canonical probabilities. The third
runs the usual checkpoint scans. A lookup first rebuilds each window's
ascending active-expert list from the scanned checkpoints and ends, with
one program per window. It then decodes ranks with a binary search
bounded by `a_w` instead of `E`, maps local indices through that list
into the ID workspace, and runs the slot-ordered checkpoint kernels.

All 159 checks passed bitwise, using the cases from sections 12-13:
96 Granite cases, 20 Qwen cases, the synthetic edge cases (including
`a_w = k`, where ranks take zero bits) and three CUDA Graph replays with
changing router outputs.
[Alphabet route checks](alphabet-route-checks.csv)

Paired timing ran under the same external load as section 15, with 6
rounds. The ratios below are per-round medians of the alphabet route
over the staged combinadic route at the same window.

| Model | W | Resident B (staged → alphabet) | Prepare | Gather map | Combine |
|---|---:|---:|---:|---:|---:|
| Granite 2048 | 128 | 7,232 → 7,292 | 1.51× | 1.17× | 1.03× |
| Granite 2048 | 512 | 6,464 → 6,484 | 1.20× | 1.16× | 1.02× |
| Qwen 4096 | 128 | 41,984 → 37,764 (−10.1%) | 1.49× | 1.08× | 1.01× |
| Qwen 4096 | 512 | 29,696 → 27,940 (−5.9%) | 1.24× | 1.12× | 1.01× |

Resident bytes match section 14's CPU sizes. For Qwen the alphabet saves
6-10% of resident bytes. Combine is unchanged within noise, while the
gather map gets 8-12% slower and prepare 24-49% slower, because prepare
adds a kernel and a scan. For Granite the window bit offsets cost more
than the alphabet saves, so the route is slightly larger and slower.
The window alphabet is therefore worth using only for many-expert
models whose windows leave experts unused, and only where resident
bytes matter more than prepare time.
[Alphabet route timing](alphabet-timing.csv)

```sh
flock -x /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_order_free OUT.csv \
  --granite GRANITE_ROUTE_PT --qwen QWEN_JSONL --force
flock -x /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.check_mask_route \
  results/rtx3080/routing-storage/alphabet-route-checks.csv --format alphabet \
  --granite GRANITE_ROUTE_PT --qwen QWEN_JSONL
flock -x /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_order_free OUT.csv \
  --granite GRANITE_ROUTE_PT --qwen QWEN_JSONL --force --rounds 6 \
  --formats checkpoint128 checkpoint512 staged128 staged512 alphabet128 alphabet512
```

## 17. Where routing bytes matter

`routing_bytes_model.py` puts routing state next to the tensors a training
step keeps anyway. It uses Granite (H=1024, I=512, E=32, k=8, 24 layers)
and Qwen3.6-35B-A3B (H=2048, I=512, E=256, k=8, 40 layers) from their
configs, with a grouped-GEMM SwiGLU expert block in BF16. The activations
autograd keeps per MoE layer are the gathered input, the FC1 output, the
SwiGLU output and the expert output: `T*k*(2H + 6I)` bytes. Routing state
kept for backward:

| Design | Granite T=2048 | Share | Qwen T=2048 | Share |
|---|---:|---:|---:|---:|
| explicit (int64 gather index + int32 slot map) | 196,608 B | 0.167% | 196,608 B | 0.106% |
| checkpoint (W512, router IDs borrowed from topk) | 320 B | 0.0003% | 2,560 B | 0.0014% |
| checkpoint + int32 gather index saved by `x[map]` | 65,856 B | 0.056% | 68,096 B | 0.037% |

The shares do not depend on T (checked at 2,048, 16,384 and 65,536
tokens). So in training, routing state is well under 0.2% of what autograd
keeps, whatever the format. The checkpoint route's training benefit is
time (prepare without a sort, section 15), not memory. Its memory benefit
appears only when the gather map is not saved either. That needs a gather
op that rebuilds rows in backward, and its backward is the combine with
unit weights.

Routing bytes do dominate when routes are themselves the stored data.
One example is routing replay for MoE reinforcement learning. The routes
an inference engine chose during rollouts are recorded and replayed in
training so that training uses the same experts. Per million rollout
tokens across all layers:

| Format | Granite B/token/layer | Granite total | Qwen B/token/layer | Qwen total |
|---|---:|---:|---:|---:|
| int32 IDs | 32 | 768 MB | 32 | 1,280 MB |
| UInt8 IDs | 8 | 192 MB | 8 | 320 MB |
| combinadic rank (section 12) | 3.0 | 72 MB | 6.125 | 245 MB |
| window alphabet W512 (section 14, + E-bit mask per window) | 2.99 | 71.7 MB | 5.74 | 229.7 MB |

Here order-free ranks cut storage 1.3× (Qwen) and 2.7× (Granite) below
UInt8 IDs, and 5.2× / 10.7× below int32. The window alphabet saves another
6% for Qwen and nothing for Granite. These ranks drop the router's slot order, which replay does not
need, because combine is order-free up to rounding (section 10). That is
the main limitation for bitwise replay. The probabilities must still come
from the training-time router, or be stored separately in ascending
expert order.

This is a byte model, not a measurement. Stored routes are compared by the
sizes measured in sections 12 and 14 on the real Qwen and Granite routes.
The activation terms count only the expert block's saved tensors.
[Routing bytes model](routing-bytes-model.csv)

```sh
python -m experiments.compact_moe_route.routing_bytes_model results/rtx3080/routing-storage/routing-bytes-model.csv
```

## 18. Sequential context coding for stored routes

Routes stored for replay (section 17) are read back whole, so they do not
need per-token random access. That allows a sequential adaptive code.
`adaptive_codes.py` measures ideal code lengths on all 40 Qwen layers
(the full 13,203-token trace per layer) and on all 24 Granite layers (both
2,048-token parts). Each token's set is coded as E binary decisions. Each
decision uses a Krichevsky-Trofimov estimate, adapted after every token,
for one (expert, context) pair. There is no side information.

| Bits per assignment | Qwen | Granite |
|---|---:|---:|
| combinadic rank (fixed width, section 12) | 6.125 | 3.000 |
| static per-window Bernoulli W512 + uint16 counts | 5.899 | 2.928 |
| adaptive, no context | 5.849 | 2.836 |
| context: expert in previous token | 5.070 | 2.699 |
| context: expert in previous two tokens (4 states) | 4.906 | 2.694 |
| context: count in previous 4 tokens | 4.857 | 2.771 |
| context: count in previous 8 tokens | 4.825 | 2.807 |
| context: count in previous 16 tokens | 4.825 | 2.839 |

Routing has temporal locality. In the Qwen decode trace, whether a token
picks an expert depends strongly on the previous few tokens of the same
layer. The recency count over 8 tokens comes within 0.17 bits of
section 10's W512 order-free bound (4.66), which gets per-window counts
for free. Granite's prefill routes have much less locality. Its best
context saves 10% over the combinadic rank, and longer histories make it
worse, because the context states thin out the counts over 2,048 tokens.

`route_coder.py` checks these numbers with a real coder. It uses the
LZMA-style binary range coder with 12-bit probabilities and the same
recency contexts (8 tokens for Qwen, 2 for Granite). It encodes and then
decodes layers 3, 19 and 35 of Qwen and layers 0, 11 and 23 of both
Granite parts. All nine round trips are lossless. Coded sizes stay within
0.003 bits per assignment of the ideal for Qwen. In total the coded Qwen
layers take 194,532 bytes, against 242,607 for combinadic ranks (−20%) and
316,872 for UInt8 IDs (−39%). The Granite layers take 35,242 bytes,
against 36,864 (−4%) and 98,304 (−64%). Granite layer 0 codes slightly
above the combinadic size (3.02-3.07 bits), because a 2,048-token stream
is too short for the adaptive counts to pay off.
A second mode uses the fact that every token picks exactly k experts. It
visits experts in descending recency count (ties broken by total count,
then index), stops once k experts are found, and also stops once every
remaining expert must be chosen. The order and the stopping point depend
only on decoded history, so the decoder follows the same path. All
round trips stay lossless:

| Coder mode | Qwen bytes | vs combinadic | vs UInt8 | Decisions per token | Granite bytes | vs combinadic | vs UInt8 | Decisions per token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all E experts | 194,532 | −20% | −39% | 256 | 35,242 | −4% | −64% | 32 |
| exact k, recency order | 180,969 | −25% | −43% | 133.5 | 31,248 | −15% | −68% | 23.5 |

Stopping at k removes the bits spent confirming absent experts, and it
halves the Qwen decisions per token. That also halves the serial decode
work. Qwen's stored routes come to 4.57 bits per assignment and Granite's
to 2.54, both below the order-free W512 bounds of section 10 (4.66 and
2.77). Those bounds rank sets inside windows with no model across
tokens, so this is not a contradiction.
[Ideal adaptive code lengths](adaptive-codes.csv) ·
[Range coder round trips](route-coder.csv)

Prior art and limits: context-modeled binary arithmetic coding is standard
(CABAC, PAQ-style context mixing). What is new here is only the
measurement that MoE routes have exploitable token-to-token locality, and
how much of it each context captures. The coder decides E bits per token
one after another. That is fine for replay storage, where every layer is
an independent stream and layers can decode in parallel. It is unusable
for per-token lookups inside a kernel. This reference coder runs in pure
Python and its speed was not measured. Locality was measured on a single
13,203-token decode trace. Batched serving that interleaves many requests
would have to keep one context per request stream to retain it.

```sh
python -m experiments.compact_moe_route.adaptive_codes results/rtx3080/routing-storage/adaptive-codes.csv \
  --granite GRANITE_ROUTE_PT --qwen QWEN_JSONL
python -m experiments.compact_moe_route.route_coder results/rtx3080/routing-storage/route-coder.csv \
  --granite GRANITE_ROUTE_PT --qwen QWEN_JSONL
```

## 19. Independent segments with a stored prior

Section 18's coder adapts across a whole layer stream, so one layer decodes
serially. `segmented_codes.py` cuts each stream into independent S-token
segments, so that every segment can have its own decoder. A segment
restarts its adaptive counts. To soften the restart, a stored per-layer
table holds P(chosen | expert, context state) in one byte per entry, and
the coder uses it as 64 pseudo-counts at every segment start. The table is
either fit on the coded data itself (`prior_in`, a two-pass code whose
table costs `E*(N+1)` bytes per layer) or on other data from the same
model (`prior_out`). For `prior_out`, Granite development fits the table
for the validation part, and the first half of the Qwen trace fits it for
the second half. Coded data: 24 Granite validation layers (2,048 tokens),
and the second halves of all 40 Qwen layers (6,602 tokens). Ideal code
lengths in bits per assignment, with recency contexts of 8 tokens for
Qwen and 2 for Granite:

| Segment | Qwen none | Qwen prior_in | Qwen prior_out | Granite none | Granite prior_in | Granite prior_out |
|---:|---:|---:|---:|---:|---:|---:|
| whole stream | 4.873 | | | 2.748 | | |
| 2048 | 4.843 | 4.671 | 4.740 | 2.748 | 2.730 | 2.737 |
| 512 | 5.070 | 4.664 | 4.776 | 2.788 | 2.728 | 2.746 |
| 128 | 5.773 | 4.691 | 4.869 | 2.902 | 2.726 | 2.765 |

Without a prior, 2,048-token segments cost nothing: Qwen even gains a
little from restarting, because routing drifts over the trace. Shorter
segments get expensive (+18% at 128 tokens for Qwen). A prior removes
almost all of that cost. Even fit on different data, 128-token segments
stay at the whole-stream size, 4.87 bits for Qwen and 2.77 for Granite.
These are 20% and 8% below the combinadic rank. A million rollout tokens
in 128-token segments give about 7,800 independent segments per layer,
which is enough parallelism for a GPU decoder.

The in-sample table costs 0.35 bits per assignment here for Qwen
(256 × 9 bytes per layer over only 6,602 tokens). It becomes negligible
over a million tokens, and it is not needed at all when a fixed table
from earlier data is used (`prior_out`). These are ideal code lengths.
Section 18 showed the range coder within 0.003 bits of them. Combining
segments and priors with the exact-k stop of section 18 is untested.
[Segmented code lengths](segmented-codes.csv)

```sh
python -m experiments.compact_moe_route.segmented_codes results/rtx3080/routing-storage/segmented-codes.csv \
  --granite GRANITE_ROUTE_PT --qwen QWEN_JSONL
```

## 20. One coder: segments, a shipped prior and the exact-k stop

`segmented_coder.py` combines sections 18 and 19 in a real range coder.
Each S-token segment is its own stream. It starts its adaptive counts from
a one-byte-per-entry prior table fit on other data of the same model:
Granite development for the validation part, and the first Qwen half for
the second half. So the table would ship with the model, not with the
routes. Inside a segment, experts are visited by descending recency count,
then by descending prior rate, then by index. Coding stops at k experts
(section 18). The byte counts include each stream's 5 flush bytes and a
uint32 offset per segment. Coded data: Granite validation layers 0, 11
and 23 (2,048 tokens each), and Qwen layers 3, 19 and 35 (second half,
6,601 tokens each). All 12 round trips are lossless.

| Model | Segment | Bytes | Bits per assignment | vs combinadic | vs UInt8 | Segment overhead | Decisions per token |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen | 128 | 95,218 | 4.81 | −21.5% | −39.9% | 1.5% | 149 |
| Qwen | 512 | 91,104 | 4.60 | −24.9% | −42.5% | 0.4% | 148 |
| Granite | 128 | 16,531 | 2.69 | −10.3% | −66.4% | 2.6% | 24 |
| Granite | 512 | 15,922 | 2.59 | −13.6% | −67.6% | 0.7% | 24 |

With 512-token segments, the parallel format keeps the 25% (Qwen) and 14%
(Granite) savings of the serial exact-k coder in section 18. The two used
different coded data, so the numbers are close but not directly
comparable. 128-token segments give up about 3 points in exchange for 4×
more independent decoders. Visiting likely experts first keeps the
search short: 149 of 256 decisions per token for Qwen and 24 of 32 for
Granite.

The reference coder is still pure Python, with float probabilities that
encoder and decoder compute identically. A GPU or C++ version would use
integer counts with the same contexts, and its throughput is the next
thing to measure.
[Segmented range coder round trips](segmented-coder.csv)

```sh
python -m experiments.compact_moe_route.segmented_coder results/rtx3080/routing-storage/segmented-coder.csv \
  --granite GRANITE_ROUTE_PT --qwen QWEN_JSONL
```

## 21. Native decode throughput of segmented routes

`native/route_decoder.cpp` is a C++ decoder for section 20's streams. For
each token it counting-sorts the static prior order into recency buckets,
highest recency first. That reproduces the order the Python encoder sorts
into. It uses the same double precision probability expression, so it
reads the Python-encoded bytes unchanged. `segmented_decoder_bench.py`
encodes one Granite layer (11, validation, 2,048 tokens) and one Qwen
layer (19, second half, 6,602 tokens) with a shipped prior. It then
decodes the streams with 1, 4 and 12 threads (best of 20 runs). Segments
are spread across threads, and every run checks its output against the
original routes. All runs were lossless. The 12-core CPU was shared with
a PyTorch build (load average about 3.8) during the run.

| Model | Segment | 1 thread | 4 threads | 12 threads |
|---|---:|---:|---:|---:|
| Qwen layer 19 | 128 | 0.55 M tokens/s | 1.68 M | 2.15 M |
| Qwen layer 19 | 512 | 0.55 M | 1.79 M | 2.40 M |
| Granite layer 11 | 128 | 2.33 M | 4.48 M | 2.16 M |
| Granite layer 11 | 512 | 2.28 M | 4.68 M | 2.49 M |

A single thread decodes a Qwen layer at 0.55 M tokens/s, or 4.4 M
assignments/s. That is about 150 binary decisions per token at 82 M
decisions/s. The first version rescanned the expert order for every
recency bucket and reached only 0.38 M tokens/s. Replacing the double
division with an integer expression changed nothing (0.55 M), so the
remaining cost is the serial range decoder and its branches. Granite
decodes 4× faster, with 24 decisions per token. Its inputs are small:
2,048 tokens are only 16 or 4 segments, so 12 threads mostly measure
thread start-up. Judge scaling from the Qwen rows. By these rates,
replaying a million rollout tokens over 40 Qwen layers (40 M layer-tokens)
takes about 73 s on one thread and 17-19 s on 12 threads. That is slower
than reading UInt8 IDs. It can run ahead of training as a background
loader, but it is not free. There is no GPU version.
[Native decode throughput](segmented-decoder-throughput.csv)

```sh
g++ -O3 -march=native -std=c++17 -pthread experiments/compact_moe_route/native/route_decoder.cpp -o route_decoder
python -m experiments.compact_moe_route.segmented_decoder_bench results/rtx3080/routing-storage/segmented-decoder-throughput.csv \
  --decoder ./route_decoder --granite GRANITE_ROUTE_PT --qwen QWEN_JSONL
```

## 22. Random-access route coded against the previous token

Section 18 showed that tokens share experts with their predecessors. Qwen
decode tokens share 2.80 of 8 experts with the previous token on average,
and Granite tokens 3.89. `delta_route.py` uses that inside a lookup route.
Tokens form groups of R = 32 inside W = 512 checkpoint windows. Each token
stores j, the number of experts it shares with the previous token, in a
fixed-width array of `ceil(log2(k+1))` bits. A variable-length stream
holds two combinadic ranks per token: one for which positions of the
previous sorted set are kept, and one for which of the window's other
active experts are new. The first token of a group instead stores its
window-alphabet rank (section 14). Every field width follows from j and
the window's active count, so lookups rebuild stream positions with a
prefix sum and nothing else is stored.

`delta_route_sizes.py` gives the sizes on all 40 Qwen layers (full trace)
and 24 Granite layers, sweeping W and R. With checkpoints included, W512
and R32 come to 6.23 bits per assignment for Qwen, against 6.76 for the
window alphabet and 7.17 for the combinadic rank. For Granite they come
to 3.05, against 3.15 and 3.16. That model counted a uint32 offset per
group. The implementation stores none, and instead stores j for group-first
tokens too (+0.016 bits).
[Delta route sizes](delta-route-sizes.csv)

A lookup decodes in four kernels plus a prefix sum:

1. Rebuild each window's active list from the checkpoints (section 16).
2. Compute per-token lengths from j.
3. Prefix-sum the lengths into stream positions.
4. Unrank both combinadic fields for every token in parallel. These
   binary searches do not depend on the previous token.
5. Run one short serial pass per group. In R register steps it maps kept
   positions and new indices through the previous set, sorts them and
   writes the UInt8/Int16 workspace for the checkpoint kernels.

A first version that ran everything in the serial pass needed 1.1-1.5 ms
per lookup. Splitting out the parallel unranking brought that to about
60-80 µs. Running one group per program with one warp in the serial pass
brought the serial stage from 33 to 16 µs on a Qwen layer.

All 159 checks passed bitwise, using the cases of sections 12-16 plus CUDA
Graph replays.
[Delta route checks](delta-route-checks.csv)

Paired timing with 6 rounds, under external GPU load (39-100% utilization
before rounds; same-code control drift median 0.4%, max 11.7%):

| Model | Format (W512) | Resident B | Prepare µs | Gather map µs | Combine µs | Prepare peak B |
|---|---|---:|---:|---:|---:|---:|
| Qwen 4096 | checkpoint (borrowed int32 IDs) | 135,680 | 4.7 | 6.5 | 231.6 | 4,608 |
| Qwen 4096 | staged combinadic | 29,696 | 22.4 | 17.8 | 245.5 | 95,744 |
| Qwen 4096 | window alphabet | 27,940 | 28.8 | 20.0 | 247.7 | 105,984 |
| Qwen 4096 | delta | 24,395 | 31.7 | 56.5 | 285.4 | 214,528 |
| Granite 2048 | checkpoint | 65,856 | 4.2 | 5.8 | 58.4 | 1,024 |
| Granite 2048 | staged combinadic | 6,464 | 20.2 | 11.0 | 65.1 | 40,448 |
| Granite 2048 | window alphabet | 6,484 | 24.3 | 12.9 | 66.9 | 43,008 |
| Granite 2048 | delta | 6,187 | 27.5 | 41.8 | 94.4 | 103,936 |

For Qwen, the delta route is the smallest random-access route so far:
12.7% below the window alphabet, 17.9% below staged combinadic, and 5.6×
below checkpoints over borrowed int32 IDs. Its lookups cost more. Per-round
median ratios against the window alphabet are 2.8× for the gather map and
1.15× for combine. Prepare is 1.10× slower and needs twice the transient
peak, because it holds an int64 value and an int32 position per token. For
Granite the gain is only 4.3% over staged combinadic, and the lookup costs
3.8× (gather) and 1.45× (combine), so it is not worth it there. The
remaining lookup overhead is the per-token unranking (about 20 µs on a
Qwen layer, two binary searches of up to 9 steps per element) and the
serial group pass (about 16 µs). Shorter groups would trade size for both.
The routes still drop the router's slot order (section 10).
[Delta route timing](delta-timing.csv)

```sh
python -m experiments.compact_moe_route.delta_route_sizes results/rtx3080/routing-storage/delta-route-sizes.csv \
  --granite GRANITE_ROUTE_PT --qwen QWEN_JSONL
flock -x /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.check_mask_route \
  results/rtx3080/routing-storage/delta-route-checks.csv --format delta --granite GRANITE_ROUTE_PT --qwen QWEN_JSONL
flock -x /tmp/rtx3080-research.lock python -m experiments.compact_moe_route.bench_order_free OUT.csv \
  --granite GRANITE_ROUTE_PT --qwen QWEN_JSONL --force --rounds 6 \
  --formats checkpoint512 staged512 alphabet512 delta512
```

## 23. Checkpoint route against the controls: bytes, preparation and lookup

This section closes the open item in the Summary. It times the token-window
checkpoint route (sections 7–9, from 22779f0) and all four controls in the
same process, on the same inputs. Every route here keeps the router's slot
order. Every FC1 map and rank map matched the stable-sort reference (168/168
rows in each run), and every combine output matched bitwise (216/216).

Inputs:

- Qwen3.6, 12,288 tokens, 256 experts, top-8: 3 layers × 2 offsets.
- Granite, 2,048 tokens, 32 experts, top-8: development and validation
  prefills, 3 layers each.
- Synthetic density sweep: 12,288 tokens at top-8 with 16–256 experts,
  uniform and 128-token-clustered.

Each timed stage is a CUDA Graph of 32 calls, replayed in a shuffled order
over 9 rounds (median). Combine uses hidden size 2,048 (Qwen and synthetic)
or 1,024 (Granite), in two independently shuffled passes.

**Load condition.** External Windows desktop load was present and was not
waited out. It held 35–43% GPU utilization (median) with 8–10% video decode.
A second, identical timing run (`-timing-b`) serves as the same-code control:

| Run-to-run drift | Median | p90 | Max |
|---|---:|---:|---:|
| Prepare | 1.4% | 7.3% | 83% |
| FC1 map (select) | 0.9% | 4.4% | 9.5% |
| Rank map | 0.9% | 4.8% | 12% |

Combine passes drifted 4.1% at the median and 55% at the max. Differences
smaller than about 10% in the combine are therefore not resolved.

### Bytes, preparation and lookup (run a, medians, µs)

**Resident bytes.** Metadata is what the format stores. For the formats that
read the router IDs, the second figure counts those IDs as UInt8. The harness
itself reads int32 IDs for the checkpoint route.

**Lookup columns.** `select` builds the FC1 (expert-major) map and `rank`
builds the slot→row map.

| Case | Method | Metadata B | + UInt8 IDs | Prep µs | Prep peak B | select µs | rank µs |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen | mixed arrays | 590,848 | — | 58.4 | 3,187,200 | 3.8 | 1.7 |
| Qwen | sampled bidir bitmap | 443,392 | 541,696 | 9.1 | 444,416 | 37.9 | 5.9 |
| Qwen | rounded cutoffs | 160,768 | — | 15.2 | 210,944 | 8.1 | 6.6 |
| Qwen | Elias–Fano cutoffs | 148,480 | — | 21.1 | 198,656 | 7.2 | 6.4 |
| Qwen | checkpoint 128 | 49,664 | 147,968 | 5.4 | 49,664 | 7.3 | 8.0 |
| Qwen | checkpoint 512 | 12,800 | 111,104 | 4.9 | 12,800 | 8.7 | 9.2 |
| Granite | mixed arrays | 65,664 | — | 41.8 | 539,136 | 2.6 | 1.3 |
| Granite | sampled bidir bitmap | 8,832 | 25,216 | 3.3 | 9,216 | 14.8 | 2.0 |
| Granite | rounded cutoffs | 19,072 | — | 8.5 | 20,992 | 4.2 | 4.1 |
| Granite | Elias–Fano cutoffs | 17,024 | — | 11.2 | 18,944 | 3.2 | 3.1 |
| Granite | checkpoint 128 | 1,088 | 17,472 | 4.0 | 1,536 | 4.8 | 5.3 |
| Granite | checkpoint 512 | 320 | 16,704 | 4.3 | 1,024 | 5.7 | 6.1 |

Across the density sweep the picture holds:

- Checkpoint metadata grows with experts, from 800 B to 12,800 B at a
  512-token window.
- Checkpoint preparation stays at 4.2–5.6 µs, against 49–59 µs for mixed
  arrays and 19–21 µs for Elias–Fano cutoffs.
- The checkpoint rank map costs 7.8–9.4 µs at every density.
- The bitmap's FC1 map degrades at low expert counts: 92–103 µs at 16
  experts, against 7–8 µs for checkpoints.

### Combine (ratio to mixed arrays, mean of both passes, median over cases)

| Method | Qwen | Granite | Synthetic |
|---|---:|---:|---:|
| checkpoint 512, rank map then combine | 0.97 | 1.12 | 0.96 |
| checkpoint 512, fused | 0.93 | 1.04 | 0.83 |
| checkpoint 128, fused | 0.93 | 1.02 | 0.98 |
| Elias–Fano cutoffs | 0.91 | 1.04 | 1.00 |
| rounded cutoffs | 0.91 | 1.07 | 0.95 |
| sampled bidir bitmap | 0.99 | 1.05 | 1.00 |

Granite is the only case resolved under this load: pass-to-pass spread was
below 1% there. On Granite the fused checkpoint combine costs 2–4% more than
mixed arrays, about the same as the Elias–Fano cutoffs. The staged form costs
10–12% more. The Qwen and synthetic ratios lie inside the noise.

### What this shows

- **Bytes.** The checkpoint route is the smallest slot-order-preserving
  format even when it is charged for UInt8 router IDs:
  - Qwen: 111,104 B, against 148,480 B for Elias–Fano cutoffs (−25%) and
    590,848 B for mixed arrays (−81%).
  - Granite: 16,704 B, against 17,024 B for Elias–Fano cutoffs (−2%).
  - When the IDs are borrowed from the router, checkpoint-512 metadata is
    12× (Qwen) to 53× (Granite) smaller than the Elias–Fano cutoffs.
- **Preparation.** The checkpoint route prepares fastest, with the smallest
  peak: 2–4× faster than the cutoffs, 10–12× faster than mixed arrays, and a
  peak 64–526× below mixed arrays. Only the bitmap prepares faster, and only
  on Granite.
- **Lookup cost.** This is the cost of the checkpoint route. Each FC1 or rank
  map recounts its window prefix. Against the cutoffs that is 0.9–1.8× for
  `select` and 1.2–2.0× for `rank`. Against mixed arrays it is 1.8–2.3× for
  `select` and 4.1–5.4× for `rank`. In absolute terms the gap is at most
  2.8 µs per map against the cutoffs and 7.5 µs against mixed arrays. The
  fused combine does its recount inside the combine kernel. On Granite this
  adds 2–4% to a 57 µs combine, the same as the Elias–Fano cutoffs.
- **Prior art.** Checkpointed counts are the rank/select sampling of
  succinct data structures. The cutoffs are the Elias–Fano monotone-sequence
  compression of 22779f0. The checkpoint route instead reads the router's own
  IDs and recounts a tile's window prefix inside the lookup kernel (sections
  7–8), so it stores only per-window counts. The limit is plain from the
  table: when lookups dominate (many FC1/combine
  calls per preparation, e.g. repeated backward passes), mixed arrays or
  cutoffs are faster per call.

Limits:

- All timings were taken under 35–43% external GPU load. The same-code
  control bounds the drift (table above), but absolute µs would be lower on
  an idle GPU.
- The Qwen routes come from an MLX 4-bit decode trace, not a batched prefill.
- The harness reads int32 IDs for checkpoint lookups in this section.
  Section 24 times the UInt8 configuration and finds no lookup cost.

[Timing run a](checkpoint-vs-baselines-timing-a.csv) ·
[same-code control run b](checkpoint-vs-baselines-timing-b.csv) ·
[combine](checkpoint-vs-baselines-combine.csv) ·
[GPU telemetry, 2 s samples](checkpoint-vs-baselines-telemetry.csv)

```sh
G=GRANITE_DIR   # holds model/ and wikitext-2-test.parquet
python -m experiments.compact_moe_route.bench_checkpoint_route QWEN_JSONL \
  --granite $G/model $G/wikitext-2-test.parquet --windows 128 512 --timing          # run a, then again as run b
python -m experiments.compact_moe_route.bench_checkpoint_route QWEN_JSONL \
  --granite $G/model $G/wikitext-2-test.parquet --windows 128 512 --combine-timing
# all under: flock -x /tmp/rtx3080-research.lock, with
# nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.decoder,clocks.sm,memory.used -l 2
```

## 24. Size the checkpoint recount tile to the GPU

Section 23 found one weakness in the checkpoint route: its FC1 and rank maps
cost 1.2–2.0× the cutoffs. The cause is the lookup grid, not the recount
length.

Each lookup program does two things:

1. It recounts the window prefix before its tile.
2. It sorts the tile's routes to rank them stably.

The default tile was `min(window, 128)` tokens at top-8, i.e. 1,024 routes.
A 12,288-token layer then has only 96 programs for 68 SMs, and each one runs
a 1,024-element bitonic sort. A 2,048-token Granite layer has 16 programs.

The sweep below keeps the checkpoints fixed and changes only the lookup tile.
The new `"auto"` tile targets about four programs per SM:

- Start from the largest power of two not above `tokens / (4 · SMs)`.
- Clamp it to the range `window/16` to `min(window, 128)`.
- The lower clamp keeps the recounted prefix at or below 16 tiles.

This option is for the plain checkpoint route. Packed and anchored routes keep
their default tile.

Every map at every tile matched the stable-sort reference. Each case times
the controls in the same process with the same shuffled CUDA Graph replays as
section 23.

The cases are:

- Qwen layers 0, 19 and 39 at 12,288 tokens.
- Granite development and validation layers 0, 11 and 23.
- The uniform 16–256-expert and clustered 256-expert density cases.

**Load and control.** External load was present: GPU utilization had a median
of 39–40% and a maximum of 60–73%. Run b repeated run a with the same code and
added `auto`. Between the runs the shared rows drifted 1.8% at the median,
7.1% at p90 and 10.4% at the maximum.

Results are medians over cases in run b, in µs.

| Case | Map | checkpoint-128 default | checkpoint-128 auto | checkpoint-512 default | checkpoint-512 auto | EF cutoffs | rounded cutoffs | mixed arrays |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen | select | 7.5 | 6.0 | 8.7 | 7.2 | 7.3 | 8.3 | 3.8 |
| Qwen | rank | 7.9 | 5.9 | 9.2 | 7.0 | 6.6 | 6.7 | 1.7 |
| Granite | select | 4.8 | 3.0 | 5.7 | 3.8 | 3.3 | 4.1 | 2.5 |
| Granite | rank | 5.3 | 2.9 | 6.1 | 3.7 | 3.2 | 4.0 | 1.2 |
| Synthetic | select | 7.3 | 5.6 | 8.4 | 7.0 | 6.6 | 8.2 | 2.4 |
| Synthetic | rank | 8.1 | 5.5 | 9.2 | 6.6 | 5.1 | 6.4 | 1.7 |

Per case, the `auto` tile compares as follows:

- **Against the old default:** it cuts lookup time by 16–28% on Qwen and
  33–46% on Granite.
- **Checkpoint-128 against the Elias–Fano cutoffs:**
  - Qwen: 0.75–0.88× for `select` and 0.77–1.10× for `rank`.
  - Granite: 0.88–0.97× for both.
  - Synthetic: 0.84–1.20×.
- **Checkpoint-512 against the Elias–Fano cutoffs:**
  - Qwen: 0.90–1.29×.
  - Granite: 1.11–1.25×.
  - Synthetic: 1.00–1.46×.

The fixed tile sizes show that a single size cannot serve both models:

- The best fixed tile is 32–64 tokens for Qwen and 8–16 tokens for Granite at
  a 128-token window.
- An 8-token tile at a 512-token window is the slowest choice (12–13 µs on
  Qwen), because each program then recounts up to 504 tokens.

### What changes in the trade-off

With the right grid, the checkpoint route's lookup cost is no longer a
structural penalty. Checkpoint-128 matches or beats the Elias–Fano cutoffs
on every real case. Its bytes then also match the cutoffs, counting the
router IDs as UInt8:

- Qwen: 147,968 B against 148,480 B.
- Granite: 17,472 B against 17,024 B.

Checkpoint-512 trades lookup time for bytes:

| Window | Bytes vs EF cutoffs (UInt8 IDs) | Lookup vs EF cutoffs |
|---|---|---|
| 128 | about equal (−0.3% Qwen, +2.6% Granite) | 0.75–1.10× |
| 512 | −25% Qwen, −2% Granite | 0.90–1.29× |

When the IDs are borrowed from the router, the checkpoint metadata is 3×
(checkpoint-128, Qwen) to 53× (checkpoint-512, Granite) smaller. Preparation
stays 2–4× faster than the cutoffs (section 23). Mixed arrays still give the
fastest lookups, at about 4× the bytes (counting UInt8 IDs) and a 0.5–3.2 MB
preparation peak.

Limits:

- Only the plain checkpoint route was swept. The fused combine already uses
  8-token tiles.
- The rule uses the SM count of the RTX 3080. It has not been checked on
  other GPUs.
- These are timings under load. The same-code control bounds the run-to-run
  drift at about 10%.

**Run without external load.** Run c repeated run b after the external video
decode stopped (decoder 0%, GPU utilization at a median of 7%). The ratios
did not move:

| Ratio (per case) | Run b, under load | Run c, no decode load |
|---|---:|---:|
| checkpoint-128 auto / EF cutoffs, Qwen | 0.75–1.10 | 0.73–1.09 |
| checkpoint-128 auto / EF cutoffs, Granite | 0.88–0.97 | 0.87–0.97 |
| checkpoint-512 auto / EF cutoffs, Qwen | 0.90–1.29 | 0.87–1.28 |
| checkpoint-512 auto / EF cutoffs, Granite | 1.11–1.25 | 1.12–1.25 |
| auto / old default tile, Qwen | 0.72–0.84 | 0.72–0.85 |
| auto / old default tile, Granite | 0.54–0.67 | 0.54–0.68 |

So the map timings taken under load in sections 23–24 hold. Only the large
combines needed the quieter GPU (section 25).
[Run c](checkpoint-tile-sweep-c.csv)

**Negative result: ranking without the sort.** A tile's stable rank can also
be computed without sorting, by counting for every route the earlier routes of
the tile with the same expert. Run d timed this pairwise form at 4–32 tokens
per tile (32–256 routes), after checking every map. It is slower than the
sorted `auto` tile in every case but one:

| Case (rank map, median µs) | sorted, auto tile | pairwise 4 | pairwise 8 | pairwise 16 |
|---|---:|---:|---:|---:|
| Granite, checkpoint 128 | 2.9 | 2.8 | 3.9 | 7.0 |
| Granite, checkpoint 512 | 3.7 | 4.7 | 4.9 | 7.9 |
| Qwen, checkpoint 128 | 5.7 | 9.2 | 14.6 | 28.7 |
| Qwen, checkpoint 512 | 6.9 | 18.1 | 20.7 | 31.3 |

The comparison count grows with the square of the tile, and small tiles
recount a longer prefix. The sort stays. `expand_checkpoints(..., pairwise=True)`
is kept only to reproduce this run. [Run d](checkpoint-tile-sweep-d.csv)

**UInt8 IDs are a timed configuration.** Sections 23–26 charge the
checkpoint route for UInt8 router IDs. A paired run timed the same lookups on
UInt8 and int32 ID tensors, after checking every map and combine output on
both. The UInt8/int32 time ratio was 0.94–1.07 for the FC1 and rank maps,
1.00–1.04 for the fused combine and 0.87–1.00 for preparation, over 24 cases
(Qwen at 2,048 and 12,288 tokens, Granite, windows 128 and 512). So the byte
figures with UInt8 IDs cost no lookup time.
[UInt8 ID timing](checkpoint-uint8-ids.csv) ·
[telemetry](checkpoint-uint8-ids-telemetry.csv), from
`python -m experiments.compact_moe_route.checkpoint_uint8_ids QWEN_JSONL GRANITE_ROUTE_PT`.

[Sweep run a](checkpoint-tile-sweep-a.csv) ·
[run b with auto](checkpoint-tile-sweep-b.csv) ·
[telemetry](checkpoint-tile-sweep-telemetry.csv)

```sh
python -m experiments.compact_moe_route.checkpoint_tile_sweep QWEN_JSONL GRANITE_ROUTE_PT   # run a and b under the GPU lock
```

## 25. Paired combine timing: what the load allows us to resolve

Section 23 could not resolve Qwen combine differences. This run pairs the
methods more tightly:

- All methods are shuffled inside each of 41 rounds (8 combines per graph
  replay).
- Each method is reported as its per-round ratio to mixed arrays, so slow
  drift cancels.
- A second copy of mixed arrays is the same-code control.
- The staged checkpoint combine uses the `auto` lookup tile of section 24.

Every output matched the stable-sort combine bitwise before timing. External
load was present: GPU utilization had a median of 41% and a range of 37–100%.

**Resolved cases (2,048 tokens).** The control's ratio is 0.998–1.000 with an
interquartile range below 1.1%. The table gives the range of per-case median
ratios to mixed arrays, over three Qwen layers (hidden 2,048, about 109 µs)
and six Granite cases (hidden 1,024, about 57 µs).

| Method | Qwen, 2,048 tokens | Granite, 2,048 tokens |
|---|---:|---:|
| mixed arrays (control copy) | 0.998–1.000 | 0.998–1.000 |
| checkpoint 128, fused | 1.020–1.029 | 1.011–1.034 |
| checkpoint 512, fused | 1.023–1.035 | 1.029–1.046 |
| checkpoint 128, auto rank map then combine | 1.031–1.033 | 1.050–1.059 |
| checkpoint 512, auto rank map then combine | 1.036–1.041 | 1.064–1.070 |
| Elias–Fano cutoffs | 1.018–1.036 | 1.032–1.040 |
| rounded cutoffs | 1.019–1.034 | 1.066–1.081 |

Every compact format costs 1–8% over mixed arrays in the combine. The fused
checkpoint combine costs 1.1–4.6%, the same band as the Elias–Fano cutoffs
(1.8–4.0%). The staged form adds a further 1–3 points on Granite, where the
combine itself is short.

**Unresolved cases (4,096 and 12,288 Qwen tokens).** The same-code control
has an interquartile range of 0.70–1.40, and at 4,096 tokens the timings are
bimodal (about 270 and 380 µs). No method's median ratio leaves that band.
So under this load, combine differences on outputs of 16 MB and more cannot
be measured, for any format. This is a limit of the measurement condition,
not evidence that the formats are equal there. The map timings of sections
23–24 are unaffected: their control drift stayed near 1–2% at the median.

**Follow-up without video decode.** The external video decode stopped
during a later run (decoder 0%, GPU utilization 0–99% with a median of 57%
from this benchmark itself). The same paired run then resolved the large
cases. The 12,288-token combine took about 655 µs, against 1,130–1,300 µs
under the earlier load, and the control stayed within ±1% at the median.

| Method (median ratio to mixed arrays) | Qwen, 4,096 tokens | Qwen, 12,288 tokens |
|---|---:|---:|
| mixed arrays (control copy) | 1.000–1.006 | 0.995–1.002 |
| checkpoint 128, fused | 1.001–1.016 | 0.992–1.003 |
| checkpoint 512, fused | 1.000–1.018 | 0.994–0.999 |
| checkpoint 128, auto rank map then combine | 1.013–1.022 | 1.007–1.023 |
| checkpoint 512, auto rank map then combine | 1.018–1.025 | 1.005–1.022 |
| Elias–Fano cutoffs | 1.008–1.019 | 1.003–1.006 |
| rounded cutoffs | 1.013–1.025 | 1.002–1.028 |

At 12,288 tokens the fused checkpoint combine is indistinguishable from mixed
arrays (within ±1%). The staged form costs up to 2.3%. The larger the
combine, the smaller the share of the route lookup, so the compact formats'
overhead shrinks from 1–8% at 2,048 tokens to 0–3% here.

[Paired combine](checkpoint-combine-paired.csv) ·
[telemetry](checkpoint-combine-paired-telemetry.csv) ·
[follow-up](checkpoint-combine-paired-quiet.csv) ·
[follow-up telemetry](checkpoint-combine-paired-quiet-telemetry.csv)

```sh
python -m experiments.compact_moe_route.checkpoint_combine_paired QWEN_JSONL GRANITE_ROUTE_PT   # under the GPU lock
```

## 26. Recover slot order from the probabilities: a strictly lossless set route

Sections 10–22 saved bytes by dropping the router's slot order, which is why
they are not lossless under this study's criterion. Section 9 showed that
with slot order kept, the IDs can shrink by at most 7–18%. This section
removes that conflict for routers that emit slots in score order.

**Fixed-width ordered codes do not help.** A code that keeps slot order
inside the ID code itself gains little. Indexing each slot into the window's
active experts, or ranking the ordered k-tuple among them, stays within 10%
of packed IDs on Qwen (7.20 against 8 bits per assignment at a 64-token
alphabet window, mask included) and within 2.4% on Granite (4.88 against 5
bits). [Ordered alphabet sizes](ordered-alphabet-sizes.csv), from
`python -m experiments.compact_moe_route.ordered_alphabet_sizes`.

**Observation.** The slot order is not independent information when the
probabilities are kept. In all 98,304 real Granite tokens (48 layers × 2,048
tokens, float16 probabilities), the slots are in descending probability
order. Only 1,640 tokens (1.67%) contain a tie.

**Format.**

1. Store each token's expert *set* with any order-free code. Here it is the
   window-alphabet rank of section 16.
2. Store the probabilities in ascending expert order. This is the same tensor
   size as before.
3. At lookup, sort each token's eight probabilities in descending order, with
   ties broken by ascending expert ID. This restores the slot order.
4. Keep an exception for every token whose real order differs from that rule.
   An exception is one int32: the token index (16 bits) plus the Lehmer code
   of the token's slot permutation (16 bits, enough for eight slots). A small
   kernel patches those tokens after the sort.

The implementation uses three lookup kernels:

- One rebuilds each window's active-expert list from the checkpoints.
- One unranks every token's set and writes IDs and probabilities directly in
  descending-probability order. Its search over the binomial table replaces
  the 9-step binary search. Up to 4,096 tokens the kernel is latency-bound
  and uses two 16-way steps per slot. Above that it is throughput-bound and
  uses four 4-way steps, which need fewer table loads.
- One patches the exception tokens. The FC1 map skips this kernel, because it
  does not depend on slot order.

Preparation finds the exceptions in one kernel that appends to the arena with
an atomic counter.

Lookups rebuild the router's exact `(tokens, top_k)` ID and probability
tensors and then run the unchanged checkpoint lookups. Correctness does not
depend on the descending-order assumption. A router that does not sort simply
turns every token into an exception.

**Prior art.** Dropping an order that can be re-derived from a sort key is the
standard idea behind set and multiset coding ("Toward a source coding theory
for sets", Varshney and Goyal, 2006). Exception lists are patched coding, as
in PFOR. What is specific here is the sort key: the probabilities, which the
combine must keep anyway, so the order costs no bytes beyond the exceptions.

### Correctness

All 270 checks passed. They cover the window-alphabet set code and the
bit-mask set code described below, with float16 probabilities and, for six
Granite layers, bfloat16 copies with a `tokens / 4` arena. They also cover a
synthetic density sweep of 16–256 experts. In every case:

- the restored IDs equal the router's IDs;
- the restored probabilities are bitwise equal;
- the FC1 and rank maps equal the stable sort;
- the combine is bitwise equal to the slot-order reference.

| Case | Tokens checked | Tied tokens | Exceptions | Largest per layer |
|---|---:|---:|---:|---:|
| Granite, real float16 probabilities, 48 layers | 98,304 | 1,640 | 1,058 (1.08%) | 60 of 2,048 |
| Qwen IDs with float16 softmax attached, 12,288 tokens × 3 layers | 36,864 | 514 | 249 (0.68%) | 84 |
| Adversarial: all probabilities equal | 2,048 | 2,048 | 2,048 | — |
| Adversarial: unsorted probabilities | 2,048 | 5 | 2,048 | — |
| Adversarial: probabilities in steps of 0.25 | 2,048 | 2,048 | 1,998 | — |

**CUDA Graph replays.** One captured graph holds preparation, the restore
step, both maps and the combine. It was replayed 200 times (two set codes ×
two passes × 50 routes) with different contents copied into its static input
buffers: all 48 real Granite layers, a route where every token is an
exception and a route with none. Every replay restored the exact tensors and
matched the reference maps and combine. The exception count ranged from 0 to
2,048 under the same graph. [Graph replays](prob-order-graph.csv), from
`python -m experiments.compact_moe_route.check_prob_order_graph OUT.csv --granite GRANITE_ROUTE_PT`.

The adversarial cases are still exact when the exception arena is large
enough. They need 4 B per token there. That is twice the 2 B per token
(`log2(8!)` ≈ 15.3 bits) that the order saves, so the route then loses to
plain packed IDs.

### Bytes and time

Resident bytes count the whole exception arena, sized at `tokens / 16`
entries. The arena must be fixed in advance for CUDA Graph capture. The
checkpoint route is charged UInt8 IDs.

Times are medians in µs at a 512-token window, from 31 shuffled rounds. The
same-code control stayed within ±6% for every stage. This run had no external
video decode load (decoder 0%), so the 12,288-token combine is resolved too.

| Case | Method | Resident B | Prep µs | Prep peak B | FC1 µs | rank µs | Combine vs mixed |
|---|---|---:|---:|---:|---:|---:|---:|
| Granite 2,048 | mixed arrays | 65,664 | 40.6 | 539,136 | 2.5 | 1.2 | 1.00 |
| Granite 2,048 | Elias–Fano cutoffs | 17,024 | 11.1 | 18,944 | 3.2 | 3.1 | 1.03–1.04 |
| Granite 2,048 | checkpoint 512 | 16,704 | 4.5 | 1,024 | 3.7 | 3.7 | 1.02–1.04 |
| Granite 2,048 | checkpoint 512, bit-packed IDs | 11,244 | 5.8 | 12,288 | 4.8 | 4.7 | 1.04–1.05 |
| Granite 2,048 | order-free alphabet (section 16) | 6,484 | 23.9 | 43,008 | 12.3 | — | 1.16–1.21 |
| Granite 2,048 | **probability order** | **7,000** | 27.8 | 43,008 | 9.8 | 11.9 | 1.18–1.23 |
| Granite 2,048 | **probability order, bit-mask sets** | 9,028 | 7.9 | 43,008 | 3.0 | 8.0 | 1.10–1.13 |
| Qwen 2,048 | mixed arrays | 66,560 | 43.3 | 539,136 | 2.0 | 1.2 | 1.00 |
| Qwen 2,048 | Elias–Fano cutoffs | 25,600 | 11.8 | 34,816 | 4.1 | 4.0 | 1.02–1.03 |
| Qwen 2,048 | checkpoint 512 | 18,944 | 5.0 | 2,560 | 4.1 | 4.0 | 1.02 |
| Qwen 2,048 | checkpoint 512, bit-packed IDs | 18,944 | 5.9 | 18,944 | 5.3 | 5.2 | 1.04–1.05 |
| Qwen 2,048 | order-free alphabet (section 16) | 14,548 | 26.6 | 54,272 | 18.8 | — | 1.16 |
| Qwen 2,048 | **probability order** | **15,064** | 30.6 | 54,272 | 11.4 | 13.4 | 1.12 |
| Qwen 12,288 | mixed arrays | 590,848 | 51.6 | 3,187,200 | 3.7 | 1.7 | 1.00 |
| Qwen 12,288 | Elias–Fano cutoffs | 148,480 | 21.1 | 198,656 | 7.4 | 6.8 | 1.01–1.02 |
| Qwen 12,288 | checkpoint 512 | 111,104 | 5.2 | 12,800 | 7.1 | 6.9 | 1.00 |
| Qwen 12,288 | checkpoint 512, bit-packed IDs | 111,104 | 6.8 | 111,104 | 8.3 | 8.0 | 0.99–1.00 |
| Qwen 12,288 | order-free alphabet (section 16) | 83,556 | 27.5 | 311,808 | 20.0 | — | 1.02 |
| Qwen 12,288 | **probability order** | **86,632** | 31.7 | 311,808 | 16.9 | 19.0 | 1.01–1.02 |

The order-free alphabet row does not keep slot order. It is listed only to
show what restoring the order costs on top of it.

The bit-packed row is a further control. It stores the IDs in slot order at
`ceil(log2 E)` bits each, with whole IDs per 32-bit word, and unpacks them to
UInt8 before each lookup. For Granite's 32 experts this is 11,244 B, at about
1 µs more per map than the UInt8 checkpoint route. For Qwen's 256 experts it
is the UInt8 route itself.

### Density sweep and the bit-packed control

The sweep uses 12,288 tokens at top-8 with 16–256 experts, uniform and
128-token-clustered, with float16 softmax probabilities attached in slot
order. All cases restore exactly. Bytes are at a 512-token window and count
the whole default exception arena. The controls are the checkpoint route with
UInt8 IDs and with IDs bit-packed at `ceil(log2 E)` bits.

| Experts | Probability order B (uniform / clustered) | Checkpoint + UInt8 IDs B | Checkpoint + packed IDs B | vs UInt8 | vs packed |
|---:|---:|---:|---:|---:|---:|
| 16 | 25,480 / 25,480 | 99,104 | 49,952 | −74% | −49% |
| 32 | 41,640 / 40,424 | 99,904 | 63,040 | −58% to −60% | −34% to −36% |
| 64 | 57,064 / 53,800 | 101,504 | 76,928 | −44% to −47% | −26% to −30% |
| 128 | 72,552 / 66,792 | 104,704 | 92,416 | −31% to −36% | −21% to −28% |
| 224 | 86,568 / 78,696 | 109,504 | 109,504 | −21% to −28% | −21% to −28% |
| 256 | 91,240 / 81,960 | 111,104 | 111,104 | −18% to −26% | −18% to −26% |

The saving grows as the expert count falls, because the slot order is a
larger share of a token's information when the set is small. Against
bit-packed IDs the route still saves 18–49%. The bit-mask variant holds
53,028–53,828 B at 16–32 experts: 46% below UInt8 IDs, but 6% above packed
IDs at 16 experts and 15% below them at 32. These packed figures assume
exactly `ceil(log2 E)` bits per ID. The timed packed control above keeps
whole IDs per 32-bit word, which costs up to 13% more (none at 16 experts,
6% at 32 and 64, 13% at 128).

The timing run covers the same sweep at 12,288 tokens (medians over the 12
cases, µs):

| Method | FC1 map | rank map | Combine vs mixed |
|---|---:|---:|---:|
| checkpoint 512, UInt8 IDs | 6.5–8.6 | 6.4–7.9 | 1.00 |
| checkpoint 512, bit-packed IDs | 8.0–9.9 | 7.9–9.5 | 0.99–1.00 |
| probability order, alphabet sets | 13.2–19.2 | 15.5–21.2 | 1.00–1.02 |
| probability order, bit-mask sets (16–32 experts) | 3.7–5.3 | 14.5–15.8 | 1.00–1.01 |

So across densities the alphabet variant costs about twice the checkpoint
route's map time, and nothing measurable in a 12,288-token combine. The
bit-mask variant's FC1 map is faster than the checkpoint route's.

### A cheaper set code for up to 32 experts

The order rule does not depend on how the sets are stored. For models with at
most 32 experts, one int32 bit mask per token (section 11) replaces the
window-alphabet rank. Decoding a mask needs no table search.

On Granite this variant holds 9,028 B, which is 46% below the checkpoint
route with UInt8 IDs. Its FC1 map takes 3.0 µs,
faster than the checkpoint route's 3.7 µs, because that map does not depend
on slot order and is read straight from the masks. Its rank map takes 8.0 µs,
about 2.2× the checkpoint route. Its combine costs 10–12% more than mixed
arrays. It does not apply to Qwen's 256 experts.

Preparation is one fused kernel plus the checkpoint count. For each token the
kernel sorts the top-k slots by expert ID once and from that writes the bit
mask, the probabilities in expert order and, when the probability sort would
not reproduce the slot order, the exception entry. The first version ran
these as separate launches and took 17.8 µs. The fused version takes 7.9 µs on
Granite and 8.9 µs on the 12,288-token density inputs (0.18–0.20× mixed
arrays, same-code control within ±1%). That is below the Elias–Fano cutoffs
(11.1 µs) and 1.7× the checkpoint route (4.6 µs). The mask row in the table
above is from this rerun (31 shuffled rounds, decoder 0%); the other rows
moved by at most 0.3 µs. All 270 checks and 200 graph replays were repeated
with the fused kernel and are exact.

### What this shows

- **Bytes.** This is the smallest strictly lossless route measured so far. It
  is 58% below the checkpoint route with UInt8 IDs on Granite and 20–22%
  below it on Qwen. Against the timed bit-packed control it is 38% smaller on
  Granite (7,000 against 11,244 B), and the bit-mask variant is 20% smaller. The gain equals the slot order's `log2(k!)` bits per
  token (1.91 bits per assignment) plus the window-alphabet set saving, minus
  the exception arena.
- **Time.** It is slower than the checkpoint route in every stage:
  - FC1 and rank maps take 2.4–3.4× the checkpoint route's time.
  - The combine costs 18–23% more than mixed arrays on Granite, 12% more on
    2,048 Qwen tokens and 1–2% more on 12,288 Qwen tokens.
  - Preparation takes 28–32 µs. That is 6× the checkpoint route, but below
    mixed arrays (0.59–0.72×).
- **Where the time goes.** The cost is the set code, not the order. With the
  fused multi-way decode the route is faster than the order-free alphabet
  route it is built on, although it also restores the order: 9.8–16.9 µs
  against 12.3–20.0 µs for FC1.
- **Trade-off.** The checkpoint route with UInt8 IDs remains the better
  default. For up to 32 experts, the bit-mask variant is the middle point:
  46% fewer bytes, a faster FC1 map and a slower rank map and combine. The probability-order route fits when routing state is held for a
  long time and read rarely, for example state saved across many layers for a
  later backward pass.

### How the exception rate depends on the router and the dtype

**Routers do sort.** The Hugging Face routers for Qwen3-MoE, Mixtral and the
Granite MoE models all select with `torch.topk`, which returns values in
descending order. They then renormalize the top-k values, which keeps the
order. So ties can only come from rounding to the stored dtype.

**The stored dtype sets the tie rate.** The exception count was recomputed on
the CPU for float16 and bfloat16 copies of the same probabilities. bfloat16
keeps 8 significand bits against float16's 11, so it ties more often.

| Probabilities | float16 exceptions | bfloat16 exceptions |
|---|---:|---:|
| Granite, real, 98,304 tokens | 1.08% (max 60 of 2,048 per layer) | 5.84% (max 166 of 2,048) |
| Qwen IDs, synthetic logits with std 0.5 | 1.94% | 14.30% |
| Qwen IDs, synthetic logits with std 1 | 1.05% | 8.17% |
| Qwen IDs, synthetic logits with std 2 | 0.55% | 4.52% |
| Qwen IDs, synthetic logits with std 4 | 0.26% | 2.24% |

With bfloat16 probabilities the default arena (`tokens / 16`, 6.25%) is too
small: the worst real Granite layer needs 8.1%. An arena of `tokens / 4`
covers every row above. It costs 1 B per token, half of the 2 B per token
that the order saves. The default arena costs 0.25 B per token. Flatter routers tie more often, so the arena must be sized from
measured routes of the target model. Section 28 removes most of this
requirement with one tie-direction bit per token.

**The tie-break direction matters little.** Breaking ties by descending
expert ID instead of ascending gives 588 instead of 1,058 exceptions on the
real float16 Granite routes, and 5,184 instead of 5,738 in bfloat16. The
route keeps the ascending rule.
[Exception rates](prob-order-exception-rates.csv), from
`python -m experiments.compact_moe_route.prob_order_exception_rates OUT.csv --qwen QWEN_JSONL --granite GRANITE_ROUTE_PT`.

Limits:

- The Qwen probabilities are synthetic, because the MLX trace has none. The
  Qwen exception rate is therefore an estimate. Only the Granite rate is
  measured on real router output.
- The exception arena has a fixed capacity. A layer with more exceptions than
  the arena holds needs a fallback to stored IDs, which is not built.
  `count` reports the overflow.
- No fixed-size arena can make the saving unconditional. A fallback that is
  safe for every input must be able to hold a full permutation per token,
  which is 16 bits (2 B) per token for eight slots. That is exactly what the
  order saves. So the saving exists only while the arena is smaller than
  that, and it depends on the measured tie rate of the target router. A
  caller outside a captured graph can check `count` after preparation and
  keep the router IDs for that layer instead.
- Lookups use transient workspaces of 3 B per assignment (UInt8 IDs and
  float16 probabilities in slot order), so the saving applies to state held
  between lookups, not to the lookup's own peak.
- The two-level search covers at most 256 experts.
- Exception codes hold at most eight slots and 65,536 tokens.
- The stored probabilities are in expert order. A consumer that needs
  slot-order probabilities must run the restore step.

[Checks](prob-order-checks.csv) · [timing](prob-order-timing.csv) ·
[telemetry](prob-order-telemetry.csv)

```sh
python -m experiments.compact_moe_route.check_prob_order results/rtx3080/routing-storage/prob-order-checks.csv \
  --qwen QWEN_JSONL --granite GRANITE_ROUTE_PT
python -m experiments.compact_moe_route.bench_prob_order QWEN_JSONL GRANITE_ROUTE_PT   # under the GPU lock
```

## 27. Whole Granite layers: what the route format costs end to end

Sections 23–26 time the route stages alone. This section times the whole MoE
layer with each lossless route, so that the stage differences can be read
against the work they serve.

One timed call does everything a forward pass does after the router:

1. Prepare the route from the router's IDs.
2. Build the FC1 map.
3. Run the gate/up grouped GEMM with fused SwiGLU, then the down GEMM, on the
   checkpoint's real expert weights.
4. Combine.

Inputs are the captured activations, IDs and probabilities of Granite layers
0, 12 and 23, for the development and validation prefills at 128, 512 and
2,048 tokens (18 cases). Every format's layer output matched mixed arrays
bitwise. `route only` repeats the call without the two GEMMs.

Methods were shuffled in each of 31 rounds. Ratios are per-round ratios to
mixed arrays; the table gives the range of per-case medians. The same-code
control's medians stayed within 0.995–1.009. There was no external video
decode load (decoder 0%).

| Tokens | Method | Whole layer µs | Whole layer vs mixed | Route only µs | Route only vs mixed |
|---:|---|---:|---:|---:|---:|
| 128 | mixed arrays | 279.9 | 1.00 | 26.5 | 1.00 |
| 128 | Elias–Fano cutoffs | 270.5 | 0.958–0.969 | 15.4 | 0.58–0.59 |
| 128 | checkpoint 512, UInt8 IDs | 265.3 | 0.934–0.949 | 12.3 | 0.46–0.47 |
| 128 | probability order, bit-mask sets | 273.8 | 0.968–0.978 | 19.4 | 0.67–0.73 |
| 128 | probability order, alphabet sets | 302.5 | 1.071–1.100 | 46.8 | 1.70–1.78 |
| 512 | mixed arrays | 370.3 | 1.00 | 44.5 | 1.00 |
| 512 | Elias–Fano cutoffs | 357.5 | 0.957–0.966 | 27.1 | 0.61 |
| 512 | checkpoint 512, UInt8 IDs | 351.2 | 0.937–0.948 | 24.2 | 0.54–0.55 |
| 512 | probability order, bit-mask sets | 361.1 | 0.964–0.975 | 31.6 | 0.71–0.72 |
| 512 | probability order, alphabet sets | 392.1 | 1.052–1.059 | 62.5 | 1.40–1.41 |
| 2,048 | mixed arrays | 1,042.5 | 1.00 | 98.7 | 1.00 |
| 2,048 | Elias–Fano cutoffs | 1,013.4 | 0.972–0.976 | 69.8 | 0.70–0.71 |
| 2,048 | checkpoint 512, UInt8 IDs | 1,004.8 | 0.963–0.968 | 67.5 | 0.68–0.69 |
| 2,048 | probability order, bit-mask sets | 1,021.2 | 0.973–0.976 | 75.3 | 0.75–0.77 |
| 2,048 | probability order, alphabet sets | 1,048.2 | 1.004–1.008 | 106.2 | 1.07–1.09 |

The bit-mask variant builds its FC1 map straight from the masks with the
section-11 kernel, because that map does not depend on slot order. Only the
combine restores the order.

The bit-mask rows are from a rerun with its fused preparation (section 26).
In that rerun (the linked CSV, which also holds the section 28 variant) the
mixed-array medians were 280.2, 370.4 and 1,060.2 µs, and the other formats'
ratios moved by at most 0.011.

### What this shows

- **The checkpoint route gives the fastest layer.** It is 3–7% faster than
  mixed arrays end to end at every size, and 1–2% faster than the Elias–Fano
  cutoffs. Its route work is about half of mixed arrays' at 128–512 tokens.
- **Preparation decides this, not lookups.** A forward pass prepares the route
  once and looks it up twice (FC1 and combine). Mixed arrays have the fastest
  lookups but the slowest preparation (about 41 µs against 4.5 µs), and that
  preparation is paid on every forward pass. The per-stage lookup penalty of
  sections 23–24 is therefore more than repaid.
- **The smallest routes cost little or nothing end to end.** The bit-mask
  probability-order route is 2–4% faster than mixed arrays at every size, and
  within 1% of the Elias–Fano cutoffs, at 46% fewer bytes than checkpoints
  plus UInt8 IDs. The alphabet variant costs 5–10% at 128–512
  tokens and under 1% at 2,048 tokens, at 58% fewer bytes.
- **The route is a small share of the layer.** Route work is 9–12% of the
  layer for mixed arrays and 5–7% for the checkpoint route. The grouped GEMMs
  take the rest.
- **Break-even for reuse.** See the reuse run below: the checkpoint route
  stays ahead of mixed arrays up to about 16 FC1-plus-combine pairs per
  preparation.

### Reusing one prepared route

A second run measures the case that favors fast lookups. One call prepares
the route once, then builds the FC1 map and runs the combine N times. It uses
six real Granite routes (layers 0, 11 and 23, both prefills, 2,048 tokens,
hidden 1,024) without the GEMMs. Outputs were checked bitwise. The table gives
the range of per-case median ratios to mixed arrays over 31 shuffled rounds.
The control copy stayed within 0.995–1.006.

| Lookup pairs per preparation | 1 | 4 | 16 | 64 |
|---|---:|---:|---:|---:|
| checkpoint 512, UInt8 IDs | 0.64–0.66 | 0.88–0.90 | 0.98–1.01 | 1.01–1.03 |
| Elias–Fano cutoffs | 0.70–0.71 | 0.89–0.90 | 0.97–0.99 | 0.99–1.01 |
| probability order, bit-mask sets | 0.72–0.74 | 0.95–0.97 | 1.05–1.07 | 1.08–1.10 |
| probability order, alphabet sets | 1.03–1.04 | 1.17–1.19 | 1.24–1.27 | 1.27–1.29 |

- The checkpoint route is 34–36% cheaper than mixed arrays for a single
  forward pass, equal at 16 lookup pairs and 1–3% dearer at 64.
- The Elias–Fano cutoffs follow the same curve and stay level with mixed
  arrays at 64 pairs. They are the better choice above about 16 pairs.
- The probability-order routes pay their decode on every combine. The
  bit-mask variant is 26–28% ahead for a single pass, 3–5% ahead at 4 pairs
  and 8–10% behind at 64. Both are storage formats rather than repeated-lookup
  formats.

Limits:

- Only Granite has real weights on this machine, so Qwen is not covered.
- The whole-layer call prepares the route inside every forward pass. The
  reuse run covers the other case, but without the GEMMs.
- These are forward passes only.

[Whole-layer timing](full-layer-routes.csv) ·
[telemetry](full-layer-routes-telemetry.csv) ·
[reuse run](route-reuse.csv) ·
[reuse telemetry](route-reuse-telemetry.csv)

```sh
python -m experiments.compact_moe_route.bench_full_layer GRANITE_MODEL WIKITEXT_PARQUET   # under the GPU lock
python -m experiments.compact_moe_route.bench_route_reuse GRANITE_ROUTE_PT                # under the GPU lock
```

## 28. One tie-direction bit per token: almost no exceptions

Section 26 left one open limit. The exception arena has a fixed size, and
bfloat16 probabilities tie often enough to overflow the default arena (8.1%
of tokens in the worst real Granite layer, against 6.25%).

**What the exceptions are.** On the real Granite routes, 1,046 of the 1,058
float16 exception tokens have exactly one pair of equal stored probabilities,
and 5,356 of the 5,738 bfloat16 ones. For such a token the slot order is one
of two orders: the tied pair in ascending or in descending expert ID. The
section 26 rule fixes one direction for the whole route, so about half of the
tied tokens become exceptions and each costs 4 B.

**The change.** The route stores one bit per token that selects the
tie-break direction for that token. Preparation tests both directions in the
pass that already ranks the slots. A token becomes an exception only if
neither direction reproduces its slot order. That needs two tied pairs in
opposite directions, or three or more equal values in a non-monotone order.
The restore kernels read the bit and flip the tie comparison. The exception
code and the patch kernel are unchanged. `tie_bits=True` enables it and
halves the default arena to `tokens / 32`, so the bytes stay the same: the
bitmap costs 0.125 B per token and the arena shrinks by 0.125 B per token.

### Exceptions

Counts are from the CPU script over all 48 Granite layer routes and the
synthetic Qwen probabilities of section 26.

| Probabilities | dtype | One direction (section 26) | Direction bit | Worst layer with the bit |
|---|---|---:|---:|---:|
| Granite, real, 98,304 tokens | float16 | 1,058 (1.08%) | 6 (0.006%) | 0.05% |
| Granite, real, 98,304 tokens | bfloat16 | 5,738 (5.84%) | 260 (0.26%) | 0.68% |
| Qwen IDs, synthetic std 0.5 | float16 | 1.94% | 0.05% | |
| Qwen IDs, synthetic std 0.5 | bfloat16 | 14.30% | 1.91% | |
| Qwen IDs, synthetic std 1 | bfloat16 | 8.17% | 0.71% | |
| Qwen IDs, synthetic std 2 | bfloat16 | 4.52% | 0.25% | |
| Qwen IDs, synthetic std 4 | bfloat16 | 2.24% | 0.07% | |

The new default arena holds 3.125% of the tokens. Every row above fits. The
worst real layer fills 22% of it in bfloat16 and 1.6% in float16. Without the
bit, the bfloat16 rows needed an arena of `tokens / 4` (1 B per token); with
it the route costs 0.25 B per token for bit and arena together.

### Correctness

The check script now runs every case with and without the bit: 544 rows, all
exact (IDs, probabilities bitwise, FC1 map, rank map, combine bitwise). The
real bfloat16 Granite rows run with the default arena when the bit is on and
fit (at most 8 of 64 entries). A new adversarial case has all probabilities
equal and IDs in descending order: 2,048 exceptions without the bit, none
with it. The graph check replays one captured graph over 51 inputs twice for
each of the four variants: 408 replays, all exact.

### Time and bytes

Same paired method as section 26 (31 shuffled rounds, no external decode
load, same-code control within ±1% for preparation and combine). Medians in
µs.

| Case | Route | Resident B | Exceptions | Prep | FC1 | rank | Combine vs mixed |
|---|---|---:|---:|---:|---:|---:|---:|
| Granite 2,048 | bit-mask sets | 9,028 | 18–60 | 7.9 | 3.0 | 8.1 | 1.11–1.12 |
| Granite 2,048 | bit-mask sets, direction bit | 9,028 | 0–1 | 7.8 | 3.0 | 7.2 | 1.09–1.12 |
| Granite 2,048 | alphabet sets | 7,000 | 18–60 | 27.8 | 9.9 | 12.1 | 1.19–1.20 |
| Granite 2,048 | alphabet sets, direction bit | 7,000 | 0–1 | 27.7 | 9.9 | 11.1 | 1.17–1.19 |
| Qwen 2,048 | alphabet sets | 15,064 | 14 | 30.6 | 11.5 | 13.5 | 1.13 |
| Qwen 2,048 | alphabet sets, direction bit | 15,064 | 0 | 30.2 | 11.2 | 12.1 | 1.11–1.12 |
| Qwen 12,288 | alphabet sets | 86,632 | 82–84 | 32.3 | 16.7 | 18.9 | 1.01–1.02 |
| Qwen 12,288 | alphabet sets, direction bit | 86,632 | 0–1 | 31.7 | 17.2 | 19.0 | 1.01–1.02 |

In whole Granite layers the bit-mask route with the bit runs at 0.959–0.979×
mixed arrays, against 0.964–0.978× without it in the same run.

### What this shows

- **The bit is free in bytes and time.** Resident bytes are identical.
  Preparation is unchanged within 0.6 µs. At 2,048 tokens the rank map and
  the combine are about 1 µs faster, because the patch step launches one
  program per arena entry and the arena is half as long.
- **The overflow limit moves far away.** Exceptions fall about 100-fold on
  float16 and 20-fold on bfloat16. The default arena now covers bfloat16
  routes, which section 26 could only hold with four times the arena bytes.
- **Prior art and difference.** This is patched coding with a one-bit
  selector between two predictors. Patched frame-of-reference codes
  (PFOR) keep outliers in an exception list the same way. The difference
  here is what is predicted: a per-token permutation, predicted from the
  payload's own sort order, with the bit choosing the tie direction.

Limits:

- The saving is still not unconditional. A router that does not emit slots in
  descending score order makes every token an exception, with or without the
  bit (the `unsorted` case: 2,048 of 2,048).
- Coarse probabilities with many equal values per token defeat the bit. In
  the `coarse_ties` case (values in quarters) 1,947 of 2,048 tokens remain
  exceptions.
- The Qwen rows use synthetic probabilities.
- With the bit, float16 routes would fit an arena of `tokens / 256`. That
  smaller arena was not timed.

[Checks](prob-order-checks.csv) · [graph replays](prob-order-graph.csv) ·
[exception rates](prob-order-exception-rates.csv) ·
[stage timing](prob-order-timing.csv) · [whole layers](full-layer-routes.csv)

## 29. Look up the bit-mask route in one launch

After sections 26–28 the bit-mask probability-order route was the smallest
strictly lossless route for up to 32 experts, but its combine cost 9–12% more
than mixed arrays and its rank map took twice the checkpoint route's time.
Both lookups first restored the `(tokens, top_k)` ID and probability tensors
into a workspace, patched the exception tokens, and then ran the checkpoint
kernels, which recount and sort those IDs again. That is three launches.

**The change.** Both lookups now read the stored route directly, in one
launch each.

1. A tile expands its tokens' masks into a token-by-expert bit matrix. A
   cumulative sum over tokens, plus the window checkpoint, gives every
   assignment's stable row. No ID is rebuilt and nothing is sorted (this part
   is the section 11 kernel).
2. The tile ranks each token's stored probabilities, using the token's
   tie-direction bit. That gives the router slot of each assignment.
3. The tile scans the exception arena for its own tokens and decodes their
   Lehmer codes in place. This is possible because the direction bit keeps
   the arena small (64 entries for 2,048 tokens). Arenas above 512 entries
   still use a separate patch launch that recomputes the affected output
   rows.
4. The combine adds each token's `top_k` expert rows in slot order, with the
   same `fma` sequence as the reference, so the output is bitwise equal. The
   rank map writes the rows to their slots instead.

No workspace is written by these two lookups.

### Correctness

All 544 check rows and 408 graph replays were repeated and are exact. The
rows cover both paths: real routes with the default arena use the in-tile
scan (18–60 exceptions per layer without the direction bit), and the
adversarial and graph cases with an arena of `tokens` entries use the patch
launch (up to 2,048 exceptions).

### Stages

Paired as before: 31 shuffled rounds, no external decode load, same-code
control within ±2%. Medians in µs; combine is the range of per-case ratios to
mixed arrays.

| Case | Route | Resident B | Prep | FC1 | rank | Combine vs mixed |
|---|---|---:|---:|---:|---:|---:|
| Granite 2,048 | mixed arrays | 65,664 | 41.3 | 2.6 | 1.2 | 1.00 |
| Granite 2,048 | Elias–Fano cutoffs | 17,024 | 11.3 | 3.3 | 3.2 | 1.02–1.03 |
| Granite 2,048 | checkpoint 512, UInt8 IDs | 16,704 | 4.6 | 3.7 | 3.7 | 1.03 |
| Granite 2,048 | checkpoint 512, bit-packed IDs | 11,244 | 5.9 | 4.9 | 4.8 | 1.05 |
| Granite 2,048 | bit-mask sets, section 28 lookups | 9,028 | 7.8 | 3.0 | 7.2 | 1.09–1.12 |
| Granite 2,048 | **bit-mask sets, one-launch lookups** | **9,028** | 7.9 | 3.1 | 5.1 | **1.02–1.04** |
| density 12,288, 16–32 experts | checkpoint 512, UInt8 IDs | 103,104 | 5.1 | 6.6 | 6.5 | 1.00 |
| density 12,288, 16–32 experts | bit-mask sets, section 28 lookups | 53,428 | 9.2 | 4.5 | 14.4 | 1.01 |
| density 12,288, 16–32 experts | **bit-mask sets, one-launch lookups** | **53,428** | 9.2 | 4.5 | 9.8 | **0.99** |

(The checkpoint row at 12,288 is the median over all 12 density cases; the
bit-mask rows cover the four cases with at most 32 experts.)

Without the direction bit the combine also improves at 2,048 tokens
(1.03–1.04, in-tile scan with 18–60 exceptions). At 12,288 tokens its arena
of 768 entries exceeds the in-tile limit and the patch launch makes it
slower (1.02–1.04). The rank map uses the one-launch path only with the
direction bit.

### Whole Granite layers and reuse

Same runs as section 27, repeated with the one-launch lookups. Ranges of
per-case median ratios to mixed arrays.

| Tokens | checkpoint 512, UInt8 IDs | Elias–Fano cutoffs | bit-mask sets, direction bit |
|---:|---:|---:|---:|
| 128 | 0.946–0.977 | 0.964–1.002 | 0.962–0.988 |
| 512 | 0.941–0.949 | 0.956–0.966 | 0.950–0.966 |
| 2,048 | 0.964–0.967 | 0.972–0.975 | 0.970–0.972 |

| Lookup pairs per preparation | 1 | 4 | 16 | 64 |
|---|---:|---:|---:|---:|
| checkpoint 512, UInt8 IDs | 0.64–0.66 | 0.88–0.90 | 0.98–1.00 | 1.00–1.03 |
| Elias–Fano cutoffs | 0.70–0.72 | 0.89–0.90 | 0.97–0.99 | 0.99–1.01 |
| bit-mask sets, direction bit | 0.67–0.69 | 0.88–0.90 | 0.96–0.99 | 0.99–1.01 |

### What this shows

- **For up to 32 experts the bit-mask probability-order route now matches
  the Elias–Fano cutoffs in time and halves their bytes.** On Granite it
  holds 9,028 B against 17,024 B (−47%). It prepares faster (7.9 against
  11.3 µs), has the same FC1 map and combine times, runs whole layers at the
  same speed, and follows the same reuse curve up to 64 lookup pairs. Only
  its rank map is slower (5.1 against 3.2 µs).
- **Against the checkpoint route** it holds 46% fewer bytes and has the same
  combine time. Its preparation is 3.3 µs slower, which costs 0.3–1.0% of a
  whole layer at 128–512 tokens.
- **It is no longer only a storage format.** Section 27 found it 8–10%
  behind mixed arrays at 64 lookup pairs per preparation. It is now within
  ±1.5% there.
- **Why it works.** The mask already is the per-token expert histogram that
  the checkpoint kernels rebuild by sorting IDs. Reading it directly removes
  the restore pass, the workspace writes and the sort. The direction bit
  makes the exception arena small enough to scan inside each tile.

Limits:

- At most 32 experts. Qwen's 256 experts still use the alphabet set code and
  the restore path (section 26 timings).
- The in-tile scan reads the whole arena in every tile that runs while the
  exception count is non-zero. It is bounded at 512 entries. Routers that
  need larger arenas fall back to the patch launch.
- Each exception token on the patch path recounts its window prefix alone,
  which takes about 5 µs of latency for a single token.
- The rank map remains 1.4–1.6× the checkpoint route's.
- Forward passes only.

[Checks](prob-order-checks.csv) · [graph replays](prob-order-graph.csv) ·
[stage timing](prob-order-timing.csv) · [whole layers](full-layer-routes.csv) ·
[reuse](route-reuse.csv)

## 30. Fewer launches in preparation

A route is prepared on every forward pass, and at these sizes each kernel
launch costs about 1 µs. This section removes launches from the two
recommended routes. It does not change any stored byte.

**Checkpoint route.** Preparation ran three launches: count each window,
scan the window counts per expert, scan the expert ends. The two scans are
now one single-program kernel. It loads the whole `(windows - 1) × experts`
count matrix, takes the cumulative sum over windows, and writes the running
counts and the cumulative expert ends. It is used when the padded matrix has
at most 4,096 entries. Larger matrices keep the two scans: at 8,192 entries
(Qwen, 12,288 tokens, 512-token windows) the single program was 5% slower,
and at 32,768 entries it exceeds the shared-memory limit.

**Bit-mask probability-order route.** Its fused preparation kernel now runs
32 tokens per program instead of 64. A program's time grows faster than its
tile (12.9 µs alone at 512 tokens per program against 3.1 µs at 32), so
shorter tiles are faster as long as each program still writes whole words of
the direction bitmap.

### Correctness

A new check compares the single-launch scan with the two-launch scan and with
`torch.bincount` on the CPU: 450 rows, all equal. They cover every real
route, the density inputs, UInt8 and int32 IDs, windows of 32, 128 and 512
tokens, and shapes with 1 to 65,536 tokens and 5 to 256 experts. 360 rows
take the single-launch path. The 544 route checks and 408 graph replays were
repeated and are exact.

### Preparation time

Same paired run as before (31 shuffled rounds, no external decode load,
control within ±1%). Medians in µs, with the ratio to mixed arrays.

| Case | Route | Before | Now | Now vs mixed |
|---|---|---:|---:|---:|
| Granite 2,048 | checkpoint 512 | 4.6 | 3.3 | 0.081–0.082 |
| Granite 2,048 | checkpoint 512, bit-packed IDs | 5.9 | 5.0 | 0.12 |
| Granite 2,048 | bit-mask sets, direction bit | 7.9 | 6.3 | 0.15–0.17 |
| Granite 2,048 | Elias–Fano cutoffs (control) | 11.3 | 11.3 | 0.27 |
| Qwen 2,048 | checkpoint 512 | 5.0 | 4.0 | 0.083–0.090 |
| Qwen 12,288 | checkpoint 512 (two scans kept) | 5.2 | 5.2 | 0.10 |

Lookups are unchanged. In whole Granite layers the checkpoint route stays at
0.940–0.966× mixed arrays and the bit-mask route at 0.950–0.970×. At 128
and 512 tokens there is a single window and no window scan to save, so only
the 2,048-token layers gain (route-only time 67.6 → 66.3 µs for the
checkpoint route, 70.2 → 68.3 µs for the bit-mask route).

### What this shows

- The checkpoint route now prepares 12× faster than mixed arrays and 3.4×
  faster than the Elias–Fano cutoffs on Granite.
- The bit-mask route prepares in 6.3 µs, 1.8× faster than the cutoffs, while
  holding 47% fewer bytes.
- The gain is small in a whole layer (about 0.1%), because preparation was
  already 5–7% of the route work.

Limits:

- The single-launch scan needs the count matrix in one program. Long
  sequences with many experts keep the two-launch scan.
- Launch overhead is specific to this machine (WSL2, RTX 3080).

[Scan checks](checkpoint-scan-checks.csv) · [stage timing](prob-order-timing.csv) ·
[whole layers](full-layer-routes.csv) · [reuse](route-reuse.csv)

```sh
python -m experiments.compact_moe_route.check_checkpoint_scan results/rtx3080/routing-storage/checkpoint-scan-checks.csv \
  --qwen QWEN_JSONL --granite GRANITE_ROUTE_PT
```

## 31. A third real model, and when the bit-mask route is the right choice

Sections 26–30 measured the probability-order routes on Granite (32 experts,
top-8, real float16 probabilities) and on Qwen IDs with synthetic
probabilities. This section adds a second real router and narrower masks.

**JetMoE-8B, first MoE layer.** 8 experts, top-2. The router selects with
`topk` and applies softmax to the two selected logits, so slots are in
descending probability order. Probabilities are bfloat16, the model's own
dtype. `capture_jetmoe_routes.py` records the router output for WikiText
prompts at four offsets and 512, 2,048 and 4,096 tokens (12 routes, 26,624
tokens).

**Narrow masks.** The bit mask is now stored as uint8 for up to 8 experts and
uint16 for up to 16, instead of always int32.

### Correctness

640 check rows, all exact. The 96 new rows are the 12 JetMoE routes with both
set codes, with and without the direction bit, at 128- and 512-token windows.
408 graph replays were repeated and are exact.

JetMoE has 103 tied tokens in 26,624 (0.39%). Without the direction bit all
103 are exceptions. With it there are none. For two slots this always holds
when the router sorts: the two possible orders are the two tie directions.

### JetMoE stages

Paired as before (31 shuffled rounds, no external decode load, control
within ±1% except one 4,096-token preparation at −6%). Medians in µs over
four routes per size; bytes count the whole arena.

| Tokens | Route | Resident B | Prep | Prep peak B | FC1 | rank | Combine vs mixed |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2,048 | mixed arrays | 16,416 | 28.4 | 81,920 | 2.0 | 1.1 | 1.00 |
| 2,048 | Elias–Fano cutoffs | 3,232 | 10.5 | 5,632 | 2.6 | 2.5 | 1.33–1.52 |
| 2,048 | checkpoint 512, UInt8 IDs | 4,176 | 2.9 | 1,024 | 2.4 | 2.4 | 1.04 |
| 2,048 | **checkpoint 512, bit-packed IDs** | **1,720** | 4.5 | 3,072 | 3.5 | 3.5 | 1.06–1.07 |
| 2,048 | bit-mask sets (uint8), direction bit | 2,644 | 5.2 | 12,800 | 2.0 | 2.4 | 1.04–1.05 |
| 2,048 | alphabet sets, direction bit | 1,896 | 15.0 | 14,848 | 5.6 | 6.7 | 1.15–1.17 |
| 4,096 | mixed arrays | 32,800 | 88.8 | 273,920 | 2.7 | 1.2 | 1.00 |
| 4,096 | Elias–Fano cutoffs | 6,432 | 10.5 | 8,192 | 2.8 | 2.8 | 1.35–1.36 |
| 4,096 | checkpoint 512, UInt8 IDs | 8,336 | 2.8 | 1,024 | 2.6 | 2.6 | 1.03 |
| 4,096 | **checkpoint 512, bit-packed IDs** | **3,424** | 4.5 | 4,608 | 3.6 | 3.6 | 1.04 |
| 4,096 | bit-mask sets (uint8), direction bit | 5,268 | 5.2 | 23,040 | 2.1 | 2.5 | 1.02–1.03 |
| 4,096 | alphabet sets, direction bit | 3,768 | 15.0 | 24,576 | 6.0 | 7.0 | 1.09 |

### 16 experts, top-8 (density inputs, 12,288 tokens)

| Route | Resident B | FC1 | rank | Combine vs mixed |
|---|---:|---:|---:|---:|
| Elias–Fano cutoffs | 86,080 | 4.7 | 4.4 | 1.00–1.01 |
| checkpoint 512, UInt8 IDs | 99,104 | 6.9 | 6.5 | 0.99 |
| checkpoint 512, bit-packed IDs | 49,952 | 8.7 | 8.2 | 0.98–0.99 |
| bit-mask sets (int32, section 29) | 53,428 | 4.5 | 9.8 | 0.99 |
| **bit-mask sets (uint16), direction bit** | **28,452** | 4.2 | 9.3 | 0.97–0.98 |
| alphabet sets, direction bit | 25,480 | 14.4 | 14.8 | 0.99–1.00 |

(This run's absolute preparation times for the 16-expert cases were about
three times higher than usual for every method, mixed arrays included, so
they are not listed. The ratios to mixed arrays were unchanged: 0.07 for the
checkpoint route and 0.16–0.17 for the bit-mask route.)

### What this shows

- **Every format stays exact on a second real router**, with bfloat16
  probabilities and two slots.
- **With two slots, bit-packed IDs win.** JetMoE's slot order is worth one
  bit per token and two 3-bit IDs take 6 bits. A mask takes 8 bits plus the
  direction bit. So the checkpoint route with bit-packed IDs is the smallest
  fast route: 1,720 B, 59% below UInt8 IDs and 47% below the Elias–Fano
  cutoffs. The bit-mask route is 54% larger than that. It keeps faster maps
  (FC1 2.0 against 3.5 µs, rank 2.4 against 3.5 µs) and a 1–2% faster
  combine.
- **Rule for the set code.** Per token the bit-mask route stores `E` mask
  bits, one direction bit and one arena bit (the `tokens / 32` arena of 4-byte
  entries). Bit-packed IDs store `k·ceil(log2 E)` bits. The mask is smaller
  when `E + 2 < k·ceil(log2 E)`:

  | Model shape | Mask route bits | Packed ID bits | Smaller |
  |---|---:|---:|---|
  | JetMoE, Mixtral: 8 experts, top-2 | 10 | 6 | packed IDs |
  | 16 experts, top-8 | 18 | 32 | mask (−43% measured) |
  | Granite: 32 experts, top-8 | 34 | 40 | mask (−20% measured) |
  | Qwen: 256 experts, top-8 | 258 | 64 | packed IDs, or alphabet sets |

- **A weakness of the cutoff control.** On JetMoE the Elias–Fano cutoff
  combine costs 33–52% more than mixed arrays, against 3–4% for the
  checkpoint route. With 8 experts each expert holds a quarter of the tokens
  and its cutoff search is long.

Limits:

- Only JetMoE's first layer is on this machine, so there is one layer at
  twelve prompt positions.
- The alphabet variant is the smallest in used bytes on JetMoE but not once
  the fixed arena is counted, and its maps are 2–3× slower.
- For two slots the arena is never used by a sorting router. A two-slot
  variant could drop it and store the order bit alone. That was not built,
  because bit-packed IDs would still be smaller.

[Checks](prob-order-checks.csv) · [stage timing](prob-order-timing.csv) ·
[telemetry](prob-order-telemetry.csv)

```sh
python -m experiments.compact_moe_route.capture_jetmoe_routes JETMOE_PREFIX WIKITEXT_PARQUET JETMOE_ROUTE_PT   # under the GPU lock
python -m experiments.compact_moe_route.check_prob_order results/rtx3080/routing-storage/prob-order-checks.csv \
  --qwen QWEN_JSONL --granite GRANITE_ROUTE_PT --jetmoe JETMOE_ROUTE_PT
python -m experiments.compact_moe_route.bench_prob_order QWEN_JSONL GRANITE_ROUTE_PT --jetmoe JETMOE_ROUTE_PT   # under the GPU lock
```

## 32. Read bit-packed IDs inside the lookup kernels

Section 31 found that for two slots the smallest fast route is the plain
checkpoint route with bit-packed IDs. Until now that route was only a
control: every lookup first unpacked the IDs into a UInt8 workspace with a
separate launch (`packed_ids.py`), which cost about 1 µs per map and 2–3% of
a combine, and the workspace is as large as the UInt8 IDs it replaces.

**The change.** `packed_checkpoint_route.py` gives the checkpoint lookups
their own kernels that read the packed words directly. The stored bytes are
the same as the control's: IDs in slot order at `ceil(log2 E)` bits each,
`32 // bits` whole IDs per int32 word, plus plain 512-token checkpoints.

- The tile's own IDs are extracted with one word load, a shift and a mask per
  ID.
- The window prefix is recounted in one of two ways. Per ID, as above. Or per
  word: load each prefix word once and histogram each of its `32 // bits`
  fields with a constant shift. The per-word form does fewer loads and no
  per-ID division but calls the histogram once per field. It is used when a
  window holds at least 2,048 IDs.

### Correctness

632 check rows, all exact: both maps against the stable sort and the combine
bitwise against the slot-order reference. They cover the Granite, Qwen and
JetMoE routes and the density inputs, 128- and 512-token windows, two tile
sizes, and both prefix forms.

### Stages

Paired as before (31 shuffled rounds, no external decode load, control
within ±1.5%). Medians in µs. All three bit-packed rows of a case hold the
same bytes.

| Case | Route | Resident B | Prep | FC1 | rank | Combine vs mixed |
|---|---|---:|---:|---:|---:|---:|
| JetMoE 2,048 | checkpoint 512, UInt8 IDs | 4,176 | 2.7 | 2.4 | 2.4 | 1.04 |
| JetMoE 2,048 | bit-packed, unpack first (control) | 1,720 | 4.3 | 3.5 | 3.5 | 1.06–1.07 |
| JetMoE 2,048 | **bit-packed, read in-kernel** | **1,720** | 4.3 | 2.5 | 2.5 | 1.03–1.04 |
| JetMoE 2,048 | bit-mask sets, direction bit | 2,644 | 5.1 | 2.0 | 2.4 | 1.04–1.05 |
| JetMoE 2,048 | Elias–Fano cutoffs | 3,232 | 10.4 | 2.6 | 2.5 | 1.34–1.37 |
| JetMoE 4,096 | checkpoint 512, UInt8 IDs | 8,336 | 2.9 | 2.6 | 2.5 | 1.02 |
| JetMoE 4,096 | bit-packed, unpack first (control) | 3,424 | 4.4 | 3.6 | 3.6 | 1.03–1.04 |
| JetMoE 4,096 | **bit-packed, read in-kernel** | **3,424** | 4.4 | 2.6 | 2.6 | 1.02–1.03 |
| Granite 2,048 | checkpoint 512, UInt8 IDs | 16,704 | 3.3 | 3.7 | 3.7 | 1.02–1.03 |
| Granite 2,048 | bit-packed, unpack first (control) | 11,244 | 4.9 | 4.8 | 4.8 | 1.04–1.05 |
| Granite 2,048 | **bit-packed, read in-kernel** | **11,244** | 5.0 | 4.4 | 4.3 | 1.02–1.04 |
| Granite 2,048 | bit-mask sets, direction bit | 9,028 | 6.1 | 3.0 | 5.1 | 1.02–1.04 |
| Qwen 12,288 | checkpoint 512, UInt8 IDs | 111,104 | 5.2 | 7.1 | 6.9 | 0.99 |
| Qwen 12,288 | bit-packed, unpack first (8 bits, no saving) | 111,104 | 6.8 | 8.3 | 7.9 | 0.99 |
| Qwen 12,288 | bit-packed, read in-kernel | 111,104 | 6.9 | 7.8 | 7.4 | 0.99 |

Without the per-word prefix the Granite combine was 1.05–1.07 and the Qwen
12,288-token maps took 9.5 µs, both worse than the unpacking control. With
it, on JetMoE (1,024 IDs per window) the per-word form was slower than the
per-ID form (FC1 1.22× against 1.02× the UInt8 route in a separate probe),
which is why the form is chosen by window length.

### Whole Granite layers and reuse

| Tokens | checkpoint, UInt8 IDs | bit-packed, in-kernel | bit-mask, direction bit | Elias–Fano cutoffs |
|---:|---:|---:|---:|---:|
| 128 | 0.945–0.949 | 0.960–0.966 | 0.956–0.966 | 0.965–0.969 |
| 512 | 0.942–0.948 | 0.950–0.959 | 0.952–0.958 | 0.959–0.967 |
| 2,048 | 0.963–0.965 | 0.966–0.968 | 0.967–0.968 | 0.972–0.974 |

| Lookup pairs per preparation | 1 | 4 | 16 | 64 |
|---|---:|---:|---:|---:|
| checkpoint, UInt8 IDs | 0.62–0.65 | 0.88–0.91 | 0.97–1.01 | 1.00–1.04 |
| bit-packed, in-kernel | 0.65–0.68 | 0.89–0.92 | 0.99–1.03 | 1.01–1.06 |
| bit-mask, direction bit | 0.66–0.68 | 0.87–0.90 | 0.96–1.00 | 0.98–1.03 |
| Elias–Fano cutoffs | 0.70–0.72 | 0.89–0.91 | 0.97–0.99 | 0.99–1.01 |

### What this shows

- **JetMoE: the smallest route is now also as fast as the UInt8 route.**
  1,720 B against 4,176 B (−59%), with the same FC1, rank and combine times.
  It is 47% smaller than the Elias–Fano cutoffs and its combine is 30%
  faster than theirs.
- **Granite: a second option next to the bit-mask route.** 11,244 B (−33%
  against UInt8 IDs) with the same combine time and maps 0.6–0.7 µs slower.
  The bit-mask route is 20% smaller still, with a faster FC1 map and a slower
  rank map. Whole layers run at the same speed with either (within 0.2%).
- **No lookup workspace.** The unpacking control wrote a UInt8 tensor as
  large as the IDs on every lookup. The in-kernel route writes nothing but
  its result.
- **Choice by model shape**, for strictly lossless routes with fast lookups:

  | Shape | Route | Bytes vs UInt8 IDs + checkpoints |
  |---|---|---:|
  | 8 experts, top-2 (JetMoE) | bit-packed IDs, in-kernel | −59% |
  | 16 experts, top-8 | bit-mask (uint16), direction bit | −71% |
  | 32 experts, top-8 (Granite) | bit-mask (int32), direction bit | −46% |
  | 256 experts, top-8 (Qwen) | UInt8 IDs (alphabet sets: −22%, 2–3× slower maps) | 0% |

Limits:

- The per-word prefix rule (at least 2,048 IDs per window) rests on three
  shapes: 1,024, 4,096 and 4,096 IDs per window.
- IDs are packed as whole IDs per 32-bit word, so 5-bit IDs waste 2 bits per
  word and 3-bit IDs waste 2 bits per word.
- Preparation still packs with a separate launch (4.3–5.0 µs against 2.7–3.3
  µs for UInt8 IDs).
- With 8-bit IDs packing saves nothing, and the UInt8 route stays faster.

[Checks](packed-checkpoint-checks.csv) · [stage timing](prob-order-timing.csv) ·
[whole layers](full-layer-routes.csv) · [reuse](route-reuse.csv)

```sh
python -m experiments.compact_moe_route.check_packed_checkpoint results/rtx3080/routing-storage/packed-checkpoint-checks.csv \
  --qwen QWEN_JSONL --granite GRANITE_ROUTE_PT --jetmoe JETMOE_ROUTE_PT
```

## 33. Backward lookups: what a route costs while it is held

Every earlier section timed forward passes. A route's resident bytes matter
most when it is held from the forward pass to the backward pass, so this
section measures the lookups the backward pass makes.

The forward combine is `out[t] = Σ_s probs[t, s] · source[row(t, s)]`. For an
upstream gradient `g` its backward pass needs

- `grad_source[row(t, s)] = probs[t, s] · g[t]`, one write per expert row, and
- `grad_probs[t, s] = ⟨source[row(t, s)], g[t]⟩`, one dot product per slot.

Both need `row(t, s)` for every slot, which is the slot-order rank map. (The
backward pass of the FC1 gather is a combine with unit weights, already
covered by the forward combine timings.)

`backward_route.py` computes both gradients in one launch per format. Each
format derives `row(t, s)` for a tile of 8 tokens with its forward logic and
then runs the same scatter and dot code:

| Format | How a tile gets its rows |
|---|---|
| mixed arrays | reads the stored inverse map |
| Elias–Fano cutoffs | builds the rank map with its own lookup, then the mixed-array kernel (two launches) |
| checkpoint 512, UInt8 IDs | recounts the window prefix, sorts the tile |
| checkpoint 512, bit-packed IDs | the same, reading the packed words in-kernel |
| bit-mask sets, direction bit | population counts, probability ranks, in-tile arena scan |

### Correctness

On every case all formats return bitwise identical `grad_source` and
`grad_probs`. The mixed-array result is checked against torch autograd on a
float32 copy: `grad_source` is bitwise equal after rounding to float16, and
`grad_probs` agrees to within one unit of the probability dtype's precision
(4.9e-4 relative for float16, 3.9e-3 for JetMoE's bfloat16). Autograd sums
the dot product in a different order, so bitwise equality is not expected
there.

### Time

Paired as before: 31 shuffled rounds, 4 calls per replay, no external decode
load. Medians in µs and the range of per-case median ratios to mixed arrays.
The same-code control stayed within 0.976–1.015.

| Case | Format | Resident B | Backward µs | vs mixed |
|---|---|---:|---:|---:|
| Granite 2,048, hidden 1,024 | mixed arrays | 65,664 | 117.8 | 1.00 |
| Granite 2,048 | Elias–Fano cutoffs | 17,024 | 119.5 | 1.01–1.03 |
| Granite 2,048 | checkpoint 512, UInt8 IDs | 16,704 | 121.0 | 1.00–1.04 |
| Granite 2,048 | checkpoint 512, bit-packed IDs | 11,244 | 119.9 | 0.99–1.05 |
| Granite 2,048 | bit-mask sets, direction bit | 9,028 | 118.1 | 0.98–1.02 |
| JetMoE 2,048, hidden 2,048 | mixed arrays | 16,416 | 68.5 | 1.00 |
| JetMoE 2,048 | Elias–Fano cutoffs | 3,232 | 71.2 | 1.02–1.05 |
| JetMoE 2,048 | checkpoint 512, UInt8 IDs | 4,176 | 69.8 | 1.00–1.03 |
| JetMoE 2,048 | checkpoint 512, bit-packed IDs | 1,720 | 70.3 | 1.01–1.03 |
| JetMoE 2,048 | bit-mask sets, direction bit | 2,644 | 70.3 | 1.01–1.04 |
| JetMoE 4,096 | checkpoint 512, bit-packed IDs | 3,424 | 132.2 | 1.01 |
| Qwen 2,048, hidden 2,048 | mixed arrays | 66,560 | 224.5 | 1.00 |
| Qwen 2,048 | Elias–Fano cutoffs | 25,600 | 229.1 | 1.02–1.03 |
| Qwen 2,048 | checkpoint 512, UInt8 IDs | 18,944 | 225.5 | 1.00–1.02 |
| Qwen 12,288 | mixed arrays | 590,848 | 1,297.9 | 1.00 |
| Qwen 12,288 | Elias–Fano cutoffs | 148,480 | 1,307.4 | 1.01 |
| Qwen 12,288 | checkpoint 512, UInt8 IDs | 111,104 | 1,302.5 | 1.00–1.01 |

### What this shows

- **Holding a compact route across the backward pass costs at most a few
  percent of the backward lookup.** At 2,048 tokens every compact format is
  within 0–5% of mixed arrays, which is close to the control's spread
  (±2.4%). At 12,288 tokens the difference is at most 1%.
- **The smallest routes are not the slowest.** On Granite the bit-mask route
  (9,028 B, 14% of mixed arrays) has the lowest median of the compact
  formats. On JetMoE the bit-packed route (1,720 B, 10% of mixed arrays) is
  level with the UInt8 route.
- **Why the gap is small.** The backward lookup moves `2·k` rows of `hidden`
  values per token (one read and one write per slot), twice the combine's
  traffic. Finding the rows is a small part of that.
- **Slot order still matters here.** `grad_probs` is returned in router slot
  order. The bit-mask route gets that order from the stored probabilities,
  the direction bits and the exception arena, exactly as in the forward
  combine.

Limits:

- The Elias–Fano control uses two launches (rank map, then scatter). A fused
  kernel could be slightly faster.
- The bit-mask backward lookup needs an arena of at most 512 entries (the
  in-tile scan). There is no patch-launch fallback for it.
- Only the combine's backward pass is measured, with synthetic upstream
  gradients and random expert outputs. The expert GEMM backward passes do
  not depend on the route format.
- Qwen probabilities are synthetic.

[Backward timing](backward-lookups.csv) · [telemetry](backward-lookups-telemetry.csv)

```sh
python -m experiments.compact_moe_route.bench_backward QWEN_JSONL GRANITE_ROUTE_PT --jetmoe JETMOE_ROUTE_PT   # under the GPU lock
```

## 34. All four controls and all new routes in one run

Sections 26–33 compared the new routes mostly with mixed arrays and the
Elias–Fano cutoffs. This section puts the sampled bidirectional bitmap and
the rounded cutoffs back into the same runs, so every route is measured
against all four controls under one condition.

Method, unchanged: methods shuffled in each of 31 rounds, per-round ratios to
mixed arrays, a same-code copy of mixed arrays as control, telemetry every
2 s, no external video decode load (decoder 0%) in any of the three runs. The
control stayed within 0.97–1.04 for preparation, 0.98–1.03 for the maps,
0.99–1.01 for the combine and 0.95–1.01 for the backward lookup (the Granite
backward control was the noisy one, 0.953–0.989).

Byte accounting: a route is charged every tensor it keeps after preparation.
Routes that read the router IDs in lookups (the bitmap and the UInt8
checkpoint route) are charged one byte per ID. Probabilities are needed by
every route and are not charged. Probability-order routes are charged their
whole exception arena and the direction bitmap.

Controls are configured as in sections 23–25: mixed arrays with the kernel
sort, the bitmap with 8-word samples and implicit gather, rounded cutoffs
with 2 rank bits, and Elias–Fano cutoffs with 16-key directories,
bidirectional scans, count samples and 8 low probes. The cutoff controls
have no fused backward kernel, so their backward lookup builds the rank map
and then runs the mixed-array kernel. The probability-order routes use the
direction bit. A dash marks lookups that were not built for that route.

**Granite, 2,048 tokens (32 experts, top-8, real float16 probabilities, 6 layer routes)**

| Route | Resident B | vs mixed | Prep µs | Prep peak B | FC1 µs | rank µs | Combine vs mixed | Backward vs mixed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mixed arrays (control) | 65,664 | 1.00 | 41.4 | 539,136 | 2.4 | 1.2 | 1.00 | 1.00 |
| sampled bidirectional bitmap (control) | 25,216 | 0.38 | 3.6 | 9,216 | 14.2 | 2.0 | 1.03–1.04 | 0.97–1.02 |
| rounded cutoffs (control) | 19,072 | 0.29 | 8.6 | 20,992 | 4.0 | 3.9 | 1.05–1.07 | 1.01–1.04 |
| Elias–Fano cutoffs (control) | 17,024 | 0.26 | 11.3 | 18,944 | 3.3 | 3.2 | 1.03 | 0.96–1.02 |
| checkpoint 512, UInt8 IDs | 16,704 | 0.25 | 3.5 | 1,024 | 3.7 | 3.7 | 1.01–1.03 | 1.01–1.03 |
| checkpoint 512, bit-packed IDs in-kernel | 11,244 | 0.17 | 5.0 | 12,288 | 4.4 | 4.4 | 1.02–1.04 | 1.02–1.04 |
| probability order, bit-mask sets | 9,028 | 0.14 | 6.4 | 43,520 | 3.1 | 5.1 | 1.01–1.04 | 0.97–0.99 |
| probability order, alphabet sets | 7,000 | 0.11 | 27.1 | 44,544 | 10.0 | 11.0 | 1.16–1.20 | — |

**JetMoE, 2,048 tokens (8 experts, top-2, real bfloat16 probabilities, 4 routes)**

| Route | Resident B | vs mixed | Prep µs | Prep peak B | FC1 µs | rank µs | Combine vs mixed | Backward vs mixed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mixed arrays (control) | 16,416 | 1.00 | 28.4 | 81,920 | 1.9 | 1.2 | 1.00 | 1.00 |
| sampled bidirectional bitmap (control) | 6,304 | 0.38 | 3.0 | 3,072 | 8.7 | 1.5 | 1.00–1.01 | 1.02–1.03 |
| rounded cutoffs (control) | 3,744 | 0.23 | 7.9 | 5,632 | 3.4 | 3.4 | 1.42 | 1.04–1.06 |
| Elias–Fano cutoffs (control) | 3,232 | 0.20 | 10.4 | 5,632 | 2.5 | 2.6 | 1.34–1.36 | 1.03–1.04 |
| checkpoint 512, UInt8 IDs | 4,176 | 0.25 | 2.8 | 1,024 | 2.4 | 2.4 | 1.04 | 1.01–1.03 |
| checkpoint 512, bit-packed IDs in-kernel | 1,720 | 0.10 | 4.4 | 3,072 | 2.5 | 2.5 | 1.03–1.04 | 1.02–1.04 |
| probability order, bit-mask sets | 2,644 | 0.16 | 5.1 | 12,800 | 2.0 | 2.4 | 1.04 | 1.01–1.03 |
| probability order, alphabet sets | 1,896 | 0.12 | 14.8 | 14,848 | 5.6 | 6.7 | 1.15–1.16 | — |

**Qwen, 12,288 tokens (256 experts, top-8, synthetic probabilities, 3 layers)**

| Route | Resident B | vs mixed | Prep µs | Prep peak B | FC1 µs | rank µs | Combine vs mixed | Backward vs mixed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mixed arrays (control) | 590,848 | 1.00 | 51.4 | 3,187,200 | 3.8 | 1.7 | 1.00 | 1.00 |
| sampled bidirectional bitmap (control) | 541,696 | 0.92 | 9.5 | 444,416 | 37.9 | 5.9 | 1.01–1.03 | 1.00 |
| rounded cutoffs (control) | 160,768 | 0.27 | 15.4 | 210,944 | 8.1 | 6.4 | 1.00–1.03 | 1.00–1.01 |
| Elias–Fano cutoffs (control) | 148,480 | 0.25 | 21.2 | 198,656 | 7.6 | 6.6 | 1.00 | 1.00–1.01 |
| checkpoint 512, UInt8 IDs | 111,104 | 0.19 | 5.2 | 12,800 | 7.1 | 6.9 | 0.99 | 1.00 |
| checkpoint 512, bit-packed IDs in-kernel | 111,104 | 0.19 | 6.9 | 111,104 | 7.7 | 7.4 | 0.99 | 1.00 |
| probability order, alphabet sets | 86,632 | 0.15 | 31.5 | 315,392 | 17.2 | 18.8 | 1.01 | — |

**Whole Granite layers with real weights (ratio to mixed arrays, range of per-case medians)**

| Route | 128 tokens | 512 tokens | 2,048 tokens |
|---|---:|---:|---:|
| sampled bidirectional bitmap (control) | 0.935–0.938 | 0.941–0.953 | 0.974–0.979 |
| rounded cutoffs (control) | 0.956–0.958 | 0.952–0.962 | 0.970–0.973 |
| Elias–Fano cutoffs (control) | 0.965–0.969 | 0.957–0.963 | 0.971–0.974 |
| checkpoint 512, UInt8 IDs | 0.945–0.950 | 0.938–0.947 | 0.963–0.965 |
| checkpoint 512, bit-packed IDs in-kernel | 0.960–0.968 | 0.949–0.957 | 0.965–0.967 |
| probability order, bit-mask sets | 0.961–0.966 | 0.950–0.964 | 0.967–0.968 |
| probability order, alphabet sets (no direction bit) | 1.072–1.087 | 1.049–1.057 | 1.004–1.007 |
| mixed arrays, same-code control | 0.997–1.006 | 0.992–1.001 | 0.999–1.001 |

### Density inputs (12,288 tokens, top-8, uniform and clustered routing)

Same run. Each row covers the uniform and the clustered input of one expert
count; times are medians over the two. The same-code control stayed within
0.99–1.00 for the combine and 1.00–1.01 for preparation. Bit-mask sets exist
for up to 32 experts.

| Experts | Route | Resident B (uniform / clustered if different) | vs mixed | Prep vs mixed | FC1 µs | rank µs | Combine vs mixed |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16 | mixed arrays (control) | 589,888 | 1.00 | 1.00 | 9.0 | 1.7 | 1.00 |
| 16 | sampled bidirectional bitmap (control) | 126,016 | 0.21 | 0.14 | 96.5 | 3.8 | 1.01 |
| 16 | rounded cutoffs (control) | 110,656 | 0.19 | 0.26 | 6.9 | 6.7 | 1.09–1.17 |
| 16 | Elias–Fano cutoffs (control) | 86,080 | 0.15 | 0.38–0.39 | 4.4 | 4.4 | 1.00–1.01 |
| 16 | checkpoint 512, UInt8 IDs | 99,104 | 0.17 | 0.08 | 6.5 | 6.5 | 1.00 |
| 16 | checkpoint 512, bit-packed IDs in-kernel | 49,952 | 0.08 | 0.11 | 7.4 | 7.4 | 1.00 |
| 16 | probability order, bit-mask sets | 28,452 | 0.05 | 0.16–0.17 | 4.0 | 9.4 | 0.99 |
| 16 | probability order, alphabet sets | 25,480 | 0.04 | 0.58 | 13.6 | 14.9 | 1.01 |
| 32 | mixed arrays (control) | 589,952 | 1.00 | 1.00 | 5.2 | 1.6 | 1.00 |
| 32 | sampled bidirectional bitmap (control) | 153,728 | 0.26 | 0.29 | 52.4 | 4.6 | 1.01 |
| 32 | rounded cutoffs (control) | 123,008 | 0.21 | 0.27–0.28 | 7.2 | 6.5 | 1.04–1.06 |
| 32 | Elias–Fano cutoffs (control) | 101,504 | 0.17 | 0.39–0.40 | 5.4 | 5.1 | 0.99–1.00 |
| 32 | checkpoint 512, UInt8 IDs | 99,904 | 0.17 | 0.08 | 6.5 | 6.4 | 0.99–1.00 |
| 32 | checkpoint 512, bit-packed IDs in-kernel | 67,136 | 0.11 | 0.13 | 7.0 | 6.9 | 0.99–1.00 |
| 32 | probability order, bit-mask sets | 53,828 | 0.09 | 0.17–0.18 | 5.3 | 10.3 | 0.98–0.99 |
| 32 | probability order, alphabet sets | 41,640 / 40,424 | 0.07 | 0.60 | 14.6 | 15.9 | 1.00–1.01 |
| 64 | mixed arrays (control) | 590,080 | 1.00 | 1.00 | 3.3 | 1.6 | 1.00 |
| 64 | sampled bidirectional bitmap (control) | 209,152 | 0.35 | 0.11–0.12 | 29.0 | 5.3 | 1.01–1.02 |
| 64 | rounded cutoffs (control) | 135,424 | 0.23 | 0.26–0.27 | 7.4 | 6.3 | 1.01–1.03 |
| 64 | Elias–Fano cutoffs (control) | 116,992 | 0.20 | 0.38–0.39 | 5.5 | 4.9 | 1.00 |
| 64 | checkpoint 512, UInt8 IDs | 101,504 | 0.17 | 0.09 | 6.6 | 6.5 | 0.99–1.00 |
| 64 | checkpoint 512, bit-packed IDs in-kernel | 81,844 | 0.14 | 0.13 | 6.9 | 6.8 | 0.99–1.00 |
| 64 | probability order, alphabet sets | 57,064 / 53,800 | 0.09 | 0.58–0.59 | 15.2 | 16.4 | 1.00–1.01 |
| 128 | mixed arrays (control) | 590,336 | 1.00 | 1.00 | 2.9 | 1.6 | 1.00 |
| 128 | sampled bidirectional bitmap (control) | 320,000 | 0.54 | 0.14 | 22.4 | 5.9 | 1.01–1.03 |
| 128 | rounded cutoffs (control) | 147,968 | 0.25 | 0.27 | 9.8 | 6.1 | 1.01 |
| 128 | Elias–Fano cutoffs (control) | 132,608 | 0.22 | 0.39 | 7.7 | 5.1 | 1.00 |
| 128 | checkpoint 512, UInt8 IDs | 104,704 | 0.18 | 0.09 | 8.6 | 6.5 | 0.99–1.00 |
| 128 | checkpoint 512, bit-packed IDs in-kernel | 104,704 | 0.18 | 0.13 | 10.0 | 7.7 | 0.99–1.00 |
| 128 | probability order, alphabet sets | 72,552 / 66,792 | 0.12 | 0.61 | 20.4 | 17.9 | 1.00–1.02 |
| 224 | mixed arrays (control) | 590,720 | 1.00 | 1.00 | 2.2 | 1.6 | 1.00 |
| 224 | sampled bidirectional bitmap (control) | 486,272 | 0.82 | 0.17 | 13.2 | 6.2 | 1.01–1.03 |
| 224 | rounded cutoffs (control) | 160,640 | 0.27 | 0.29–0.30 | 7.8 | 6.0 | 1.00–1.01 |
| 224 | Elias–Fano cutoffs (control) | 149,888 | 0.25 | 0.46–0.47 | 6.3 | 5.0 | 1.00 |
| 224 | checkpoint 512, UInt8 IDs | 109,504 | 0.19 | 0.10 | 7.2 | 6.8 | 0.99–1.00 |
| 224 | checkpoint 512, bit-packed IDs in-kernel | 109,504 | 0.19 | 0.13 | 7.7 | 7.3 | 0.99–1.00 |
| 224 | probability order, alphabet sets | 86,568 / 78,696 | 0.14 | 0.61 | 16.9 | 17.8 | 1.01–1.02 |
| 256 | mixed arrays (control) | 590,848 | 1.00 | 1.00 | 2.1 | 1.7 | 1.00 |
| 256 | sampled bidirectional bitmap (control) | 541,696 | 0.92 | 0.18 | 13.1 | 6.3 | 1.01–1.04 |
| 256 | rounded cutoffs (control) | 160,768 | 0.27 | 0.29–0.30 | 7.8 | 6.0 | 1.00 |
| 256 | Elias–Fano cutoffs (control) | 148,480 | 0.25 | 0.41 | 6.5 | 5.2 | 1.00 |
| 256 | checkpoint 512, UInt8 IDs | 111,104 | 0.19 | 0.10 | 7.2 | 6.8 | 0.99–1.00 |
| 256 | checkpoint 512, bit-packed IDs in-kernel | 111,104 | 0.19 | 0.13 | 7.8 | 7.4 | 0.99–1.00 |
| 256 | probability order, alphabet sets | 91,240 / 81,960 | 0.15 | 0.62 | 17.1 | 19.0 | 1.01–1.02 |

- The new routes are smaller than every control at every density. Against
  the Elias–Fano cutoffs the smallest fast route holds 67% fewer bytes at 16
  experts (bit-mask sets), 47% fewer at 32 (bit-mask sets), 30% fewer at 64
  (bit-packed IDs) and 21–27% fewer at 128–256 (checkpoints with UInt8 IDs).
- The Elias–Fano cutoffs are smaller than the checkpoint route with UInt8 IDs
  only at 16 experts (86,080 against 99,104 B). Bit-packing the IDs reverses
  that (49,952 B).
- The sampled bitmap's FC1 map grows as experts get fewer and denser: 13 µs
  at 256 experts, 96 µs at 16. Its bytes grow the other way, to 92% of mixed
  arrays at 256 experts.
- The rounded cutoffs' combine costs 9–17% at 16 experts. Every new route
  stays within 1% of mixed arrays at this size.

### What this shows

- **Bytes.** The best control is the Elias–Fano cutoffs on every model. The
  smallest new route with fast lookups is 47% below it on Granite (bit-mask
  sets, 9,028 against 17,024 B), 47% below it on JetMoE (bit-packed IDs,
  1,720 against 3,232 B) and 25% below it on Qwen (checkpoints with UInt8
  IDs, 111,104 against 148,480 B). The alphabet sets go further (59%, 41%
  and 42% below the cutoffs) but their maps are 2–3× slower.
- **Preparation.** The checkpoint route prepares fastest on every model
  (2.8–5.2 µs) with a peak of 1–13 KB. Only the sampled bitmap is close
  (3.0–9.5 µs). The cutoffs take 8–21 µs and mixed arrays 28–51 µs.
- **Maps.** Mixed arrays have the fastest maps (1.2–3.8 µs), since they
  store both. The sampled bitmap has a fast rank map but its FC1 map is the
  slowest of all (8.7–37.9 µs). The checkpoint, bit-packed and bit-mask
  routes are level with the cutoffs (2.4–7.7 µs), except the bit-mask rank
  map on Granite (5.1 µs).
- **Combine.** On Granite and Qwen every route is within 7% of mixed arrays,
  and the new routes are within 4%. On JetMoE both cutoff controls cost
  34–42% more, while the new routes cost 3–4%.
- **Whole layers.** Every compact route except the alphabet sets gives a
  faster Granite layer than mixed arrays. The checkpoint route is fastest at
  512 and 2,048 tokens. At 128 tokens the sampled bitmap is fastest
  (0.935–0.938 against 0.945–0.950), because it prepares fast and a 128-token
  layer makes its slow FC1 map cheap.
- **Backward lookups.** All routes are within 6% of mixed arrays, and within
  1% at 12,288 tokens.

So, on the measured models, a new route beats all four controls in bytes
while matching the best of them in preparation, combine, whole-layer and
backward time. The exceptions are the map times against mixed arrays, the
sampled bitmap's 128-token layer, and the bit-mask rank map.

Limits:

- Granite and JetMoE use real router outputs; Qwen's probabilities are
  synthetic and Qwen has no model weights here.
- JetMoE is one layer at four prompt positions.
- Backward lookups for the alphabet sets were not built.
- All timings are from one RTX 3080 under WSL2.

[Stage timing](prob-order-timing.csv) · [telemetry](prob-order-telemetry.csv) ·
[whole layers](full-layer-routes.csv) · [telemetry](full-layer-routes-telemetry.csv) ·
[backward lookups](backward-lookups.csv) · [telemetry](backward-lookups-telemetry.csv)

## 35. Reorder the probabilities in place to cut the bit-mask preparation peak

In section 34 the bit-mask route has the largest preparation peak of the
compact routes (43,520 B on Granite against 1,024 B for the checkpoint route
and 18,944 B for the Elias–Fano cutoffs). Three quarters of that peak is not
route state. It is the copy of the probabilities in ascending expert order
(2 B per assignment), which replaces the router's slot-order tensor.

`in_place_probs=True` writes the reordered probabilities into the caller's
tensor instead. A preparation program loads all probabilities of its 32
tokens before it stores any, and programs cover disjoint tokens.
**Correction (section 41):** that ordering only holds within one warp. The
in-place launch now uses one warp per program; with the default four warps
the alphabet route showed a real race. The route then owns the tensor. The slot-order values are
recovered by the restore step, bitwise.

| Case | Peak with a copy | Peak in place | Resident B (used) |
|---|---:|---:|---:|
| Granite 2,048 | 43,520 | 10,752 | 8,776 |
| JetMoE 2,048 | 12,800 | 4,608 | 2,388 |
| 16 experts, 12,288 tokens | 226,304 | 29,696 | 26,916 |

The in-place peak is the route itself plus the unused part of the arena.
On Granite it is below both cutoff controls (18,944 and 20,992 B) and the
bit-packed route (12,288 B).

Correctness: in all 284 bit-mask check rows the in-place route equals the
copying route (masks, probabilities, checkpoints, direction bits, exception
set), it reuses the caller's tensor, and restoring it returns the router's
probabilities bitwise. The kernel is the same, so preparation time is
unchanged; it was not timed again, because a timing loop cannot call an
in-place preparation twice on the same tensor.

Limits:

- The caller must give up the slot-order probability tensor. A consumer that
  needs it between preparation and lookup has to keep a copy or run the
  restore step.
- Only the bit-mask sets supported it here. Section 41 extends it to the
  alphabet and ranked-mask sets.

[Checks](prob-order-checks.csv) (columns `in_place_equal`, `in_place_prepare_peak_bytes`)

## 36. Window-aligned packed words: pack and count in one launch

Section 32 left the bit-packed route with a slower preparation than the
UInt8 route (4.4–5.0 against 2.8–3.5 µs), because packing was a separate
launch. A window's IDs did not start at a word boundary, so the per-window
counting kernel could not also write the words.

**The change.** Every checkpoint window now starts at a new word. One kernel
per window counts the window's experts and writes its words. With the fused
scan of section 30 preparation is two launches. The cost is at most one
partly used word per window: 4–16 B on the measured routes.

Window alignment also simplifies the lookups. A window's prefix starts at
word 0 of that window, so the per-word prefix count needs no boundary test.

### Correctness

672 check rows, all exact. They add five ragged shapes whose token counts are
not multiples of a window or of the IDs per word (1,000, 777, 1,541, 513 and
3 tokens; 3 to 256 experts; top-2 to top-8).

### Results

Same paired runs as section 34 (no external decode load, control within
±2%). "Before" is the unaligned layout of section 32 with a separate pack
launch.

| Case | Route | Resident B | Prep µs | FC1 µs | rank µs | Combine vs mixed |
|---|---|---:|---:|---:|---:|---:|
| JetMoE 2,048 | checkpoint 512, UInt8 IDs | 4,176 | 2.8 | 2.5 | 2.4 | 1.03–1.04 |
| JetMoE 2,048 | bit-packed, before | 1,720 | 4.4 | 2.5 | 2.5 | 1.03–1.04 |
| JetMoE 2,048 | **bit-packed, window-aligned** | 1,728 | 3.1 | 2.6 | 2.6 | 1.04–1.06 |
| Granite 2,048 | checkpoint 512, UInt8 IDs | 16,704 | 3.3 | 3.7 | 3.7 | 1.01–1.05 |
| Granite 2,048 | bit-packed, before | 11,244 | 5.0 | 4.4 | 4.3 | 1.02–1.04 |
| Granite 2,048 | **bit-packed, window-aligned** | 11,248 | 4.1 | 4.2 | 4.1 | 1.02–1.06 |
| 16 experts, 12,288 | checkpoint 512, UInt8 IDs | 99,104 | 3.6 | 6.4 | 6.4 | 0.99–1.00 |
| 16 experts, 12,288 | bit-packed, before | 49,952 | 5.4 | 7.4 | 7.4 | 1.00 |
| 16 experts, 12,288 | **bit-packed, window-aligned** | 49,952 | 4.0 | 6.8 | 6.8 | 0.99–1.00 |
| Qwen 12,288 (8-bit IDs) | checkpoint 512, UInt8 IDs | 111,104 | 5.2 | 7.0 | 6.9 | 1.00 |
| Qwen 12,288 (8-bit IDs) | bit-packed, window-aligned | 111,104 | 5.9 | 6.8 | 6.7 | 1.00 |

Whole Granite layers (ratio to mixed arrays) and reuse:

| Route | 128 tokens | 512 tokens | 2,048 tokens | 64 lookup pairs per preparation |
|---|---:|---:|---:|---:|
| checkpoint 512, UInt8 IDs | 0.945–0.952 | 0.939–0.960 | 0.963–0.965 | 0.99–1.03 |
| bit-packed, before (section 32) | 0.960–0.966 | 0.950–0.959 | 0.966–0.968 | 1.01–1.06 |
| **bit-packed, window-aligned** | 0.947–0.961 | 0.945–0.954 | 0.964–0.967 | 1.00–1.04 |

Backward lookups are unchanged within the control's spread (JetMoE
1.00–1.02, Granite 1.02–1.05, Qwen 1.00–1.03 against mixed arrays).

### What this shows

- **Preparation.** 4.4 → 3.1 µs on JetMoE and 5.0 → 4.1 µs on Granite. The
  gap to the UInt8 route shrinks from 1.5–1.6× to 1.1–1.25×.
- **Granite: the bit-packed route now matches the UInt8 route end to end**
  (whole layers within 0.6%, reuse within 0.5%) while holding 33% fewer
  bytes. Before, it was 1–1.5% slower at 128–512 tokens.
- **Long windows gain in lookups too.** With 4,096 IDs per window the maps
  are 0.2–0.9 µs faster than before, and on Qwen they are faster than the
  UInt8 route's. Qwen saves no bytes, though.
- **JetMoE loses a little in lookups.** With 1,024 IDs per window the extra
  window arithmetic per ID costs 0.1–0.2 µs per map and about 1% of the
  combine. Preparation gains 1.3 µs, so a forward pass still comes out ahead.

Limits:

- At most one partly used word per window (4–16 B here).
- The per-window kernel packs a whole window in one program, so its latency
  grows with the window. Windows above 512 tokens were not tried.
- The JetMoE lookup regression is small but real; the unaligned layout
  remains better for workloads that prepare once and look up many times with
  short windows.

[Checks](packed-checkpoint-checks.csv) · [stage timing](prob-order-timing.csv) ·
[whole layers](full-layer-routes.csv) · [reuse](route-reuse.csv) ·
[backward lookups](backward-lookups.csv)



## 37. Whole Qwen layers: the route format is worth at most 1%

Sections 27 and 34 timed whole layers only on Granite (32 experts, hidden
1,536 or less). This section repeats the measurement on Qwen layer 19: the
traced expert IDs (256 experts, top-8) on the checkpoint's own layer-19
expert matrices (2,048 → 2×512 → 2,048, float16).

One call prepares the route, builds the FC1 map, runs both grouped GEMMs and
combines. Every format's layer output equals the mixed-array output bitwise.
`Route only` is the same call without the GEMMs. Ratios are per-round ratios
to mixed arrays (31 shuffled rounds; median, with the two trace offsets 64
and 800 given as a range). The trace has no activations or probabilities, so
these are synthetic (normal activations; renormalized top-8 softmax of
normal logits, float16). No external decode load; the same-code control is
within ±0.5%.

| Route | 512 tokens | 2,048 tokens | 12,288 tokens | Route only, 512 | 2,048 | 12,288 |
|---|---:|---:|---:|---:|---:|---:|
| mixed arrays (µs) | 2,727–2,903 | 4,293–4,401 | 12,515–12,654 | 59 | 154–156 | 713–720 |
| mixed arrays, control | 1.000–1.005 | 0.999–1.004 | 0.998–1.000 | 1.00 | 1.00 | 1.00 |
| sampled bidirectional bitmap | 0.992–0.995 | 0.996–0.998 | 1.001–1.002 | 0.58 | 0.80 | 0.96–0.97 |
| rounded cutoffs | 0.994–1.002 | 0.993–0.996 | 1.000–1.001 | 0.65–0.66 | 0.80 | 0.96–0.97 |
| Elias–Fano cutoffs | 0.993–0.998 | 0.996–0.999 | 0.999–1.003 | 0.70 | 0.81 | 0.96 |
| **checkpoint 512, UInt8 IDs** | 0.993–0.995 | 0.993–0.995 | 0.996–0.997 | 0.64 | 0.78–0.79 | 0.93–0.94 |
| **checkpoint 512, bit-packed (8-bit) IDs** | 0.992 | 0.993–0.994 | 0.993–0.995 | 0.66 | 0.79 | 0.93–0.94 |
| probability order, alphabet sets | 1.009–1.011 | 1.004–1.007 | 1.000–1.001 | 1.35–1.36 | 1.06–1.08 | 1.00–1.01 |
| probability order, alphabet sets, direction bit | 1.007–1.009 | 1.002–1.005 | 0.997–0.999 | 1.32–1.33 | 1.05–1.06 | 1.00–1.01 |

### What this shows

- **The GEMMs dominate.** Routing (preparation, FC1 map and combine) is 2%
  of the layer at 512 tokens, 3.6% at 2,048 and 5.7% at 12,288. The
  interquartile ranges of the layer ratios overlap for all formats at
  12,288 tokens.
- **The checkpoint routes are still the fastest layer**, by 0.3–0.8%. Their
  route-only time is 0.64× mixed arrays at 512 tokens and 0.93–0.94× at
  12,288, the lowest of all formats at 2,048 and 12,288 tokens. At 512
  tokens the sampled bitmap has the lowest route-only time (0.58×).
- **The smallest strictly lossless route costs at most 1%.** The alphabet
  probability-order route holds 81,268–82,280 B at 12,288 tokens on these
  inputs (26–27% below checkpoints with UInt8 IDs at 111,104 B, 45% below
  the Elias–Fano cutoffs at 148,480 B). Its
  route-only time is 1.33–1.36× mixed arrays at 512 tokens but level at
  12,288, and the layer is 0.7–1.1% slower at 512 tokens, 0.2–0.7% at 2,048
  and level at 12,288.
- So on a 256-expert layer the choice between lossless routes can be made on
  resident bytes and preparation peak alone. On Granite (section 36 run)
  routing is 8–12% of the mixed-array layer, and the format moved the layer
  by 3–7%.

Limits:

- Synthetic activations and probabilities (real IDs and real weights). The
  exception count of the probability-order route depends on real
  probabilities. With these it is 131–136 per 12,288 tokens without the
  direction bit and 0 with it.
- One layer, two trace offsets.
- A faster grouped GEMM would raise the route's share.

[Qwen whole layers](full-layer-qwen.csv) · [telemetry](full-layer-qwen-telemetry.csv)

## 38. The alphabet route in three launches: the smallest route stops being the slowest

The probability-order route with window-alphabet sets is the smallest
strictly lossless route on every real case (7,000 B on Granite, 59% below
the Elias–Fano cutoffs). It was also the slowest: 27–36 µs to prepare and
whole Granite layers 0.4–8% slower than mixed arrays (sections 27, 34, 37).
Most of that time was launch count, not work.

**Preparation: 7 launches → 3 (4 for large count matrices).** Before: clear
the rank words, count per window, prefix-sum the window bit offsets, pack
the ranks, scan the checkpoints, scan the expert ends, find the exceptions.
Now:

1. Count per window (unchanged).
2. One scan program: running window counts, expert ends, window bit offsets,
   and it clears the exception count. Count matrices above 4,096 entries
   keep the per-expert checkpoint scan as a separate launch.
3. One pass over the router output in 32-token tiles: ranks,
   expert-order probabilities, tie-direction bits and exceptions.

Step 3 needs no cleared buffer. A tile of 32 tokens with equal-width ranks
fills a whole number of 32-bit words, and full windows hold a multiple of 32
tokens. So each program owns its words, clears them and ORs its ranks in.
The stored format does not change.

**Lookups: 3–4 launches → 2.** A decode block lies inside one window. The
program rebuilds that window's active experts from the two checkpoint rows
and maps local indices to experts by binary search over the running active
count. This replaces the active-list launch and its workspace. The decode
also scans the exception arena in place of the patch launch, and for the
FC1 map it skips the probabilities because that map does not depend on slot
order.

**Arena scan by use, not by size.** The first version scanned the whole
arena in every tile. One exception among 12,288 tokens then cost 2–5 µs,
more than the patch launch it replaced. Tiles now scan only the entries in
use, 64 at a time, and run the token match only for a chunk that holds one
of their tokens. The cost follows the exception count. The bit-mask route
uses the same scan.

### Correctness

- 380 rows compare the fused preparation with the separate passes field by
  field (used rank words, bit offsets, probabilities, checkpoints, ends,
  exception set and count, direction bits), including six ragged shapes.
  All equal.
- The 640 restore/map/combine rows and the 408 CUDA Graph replays of
  section 28 pass unchanged.

### Results

No external decode load; controls within ±1%. Preparation is a paired run
of the separate passes against the fused pass (31 shuffled rounds).

| Case | Separate µs | Fused µs | Ratio | Elias–Fano cutoffs µs | Checkpoints, UInt8 µs |
|---|---:|---:|---:|---:|---:|
| JetMoE 2,048 (8 experts, top-2) | 16.5 | 6.5 | 0.39 | 10.3 | 3.1 |
| Granite 2,048 (32, top-8) | 31.0 | 8.3 | 0.27 | 11.1 | 3.7 |
| Qwen 2,048 (256, top-8) | 32.9 | 9.9 | 0.30 | 11.9 | 3.7 |
| Qwen 12,288 | 36.2 | 13.2 | 0.37 | 21.1 | 5.1 |
| 16 experts, 12,288 | 31.7 | 10.2 | 0.32 | 18.6 | 4.0 |
| 64 experts, 12,288 | 32.6 | 11.1 | 0.34 | 19.0 | 4.7 |

Lookups with the direction bit, before → after (same bytes):

| Case | Resident B | FC1 µs | rank µs | Combine vs mixed |
|---|---:|---:|---:|---:|
| JetMoE 2,048 | 1,896 | 5.7 → 4.3 | 6.8 → 4.5 | 1.14–1.16 → 1.09–1.10 |
| Granite 2,048 | 7,000 | 10.0 → 8.7 | 11.1 → 9.1 | 1.16–1.22 → 1.12–1.19 |
| Qwen 2,048 | 15,576 | 11.0 → 10.9 | 12.0 → 11.1 | 1.11–1.12 → 1.09–1.10 |
| Qwen 12,288 | 90,472 | 16.9 → 16.3 | 18.7 → 17.4 | 1.01 → 1.01 |

Whole layers, ratio to mixed arrays (Granite: six real layers per size;
Qwen layer 19 as in section 37). "Before" is the section 36 and 37 runs.

| Layer | Tokens | Alphabet route before | Alphabet route now | Elias–Fano cutoffs | Checkpoints, UInt8 |
|---|---:|---:|---:|---:|---:|
| Granite | 128 | 1.067–1.086 | 0.996–1.010 | 0.961–0.969 | 0.944–0.951 |
| Granite | 512 | 1.045–1.059 | 0.986–1.005 | 0.958–0.972 | 0.942–0.956 |
| Granite | 2,048 | 1.004–1.007 | 0.980–0.982 | 0.972–0.973 | 0.963–0.965 |
| Qwen | 512 | 1.007–1.009 | 0.997–1.001 | 0.992–0.999 | 0.993–0.995 |
| Qwen | 2,048 | 1.002–1.005 | 0.994–0.999 | 0.994–0.998 | 0.993–0.994 |
| Qwen | 12,288 | 0.997–0.999 | 0.995–0.997 | 0.995–0.999 | 0.990–0.992 |

Route only (no GEMMs): Granite 1.68–1.76 → 0.95–1.01 at 128 tokens,
1.39 → 0.86–0.89 at 512 and 1.06–1.07 → 0.81–0.84 at 2,048. Qwen
1.32–1.33 → 0.96 at 512, 1.05–1.06 → 0.91–0.92 at 2,048 and
1.00–1.01 → 0.97–0.98 at 12,288.

### What this shows

- **The preparation gap to the controls is closed.** The alphabet route now
  prepares faster than the Elias–Fano cutoffs on every case (0.55–0.83×
  their time) while holding 39–59% fewer bytes. It is still 2.1–2.7× the
  checkpoint route's preparation, which stores no sets.
- **The smallest lossless route no longer slows a layer.** With it, whole
  Granite layers are level with mixed arrays at 128 tokens and 2% faster at
  2,048. On Qwen it is within the control's spread at every size.
- **Lookups improve less.** The combinadic unranking is real work: maps are
  still 1.7–2.6× the checkpoint route's and the Granite combine stays
  12–19% above mixed arrays. The bit-mask route (9,028 B, combine
  1.01–1.06) remains the better choice when lookups repeat per preparation.

Prior work and difference: nothing here is a new code. The stored format is
the window-alphabet combinadic of section 16 with the probability-order
rule of sections 26 and 28. The change is that word-aligned 32-token tiles
let the encoder run without a cleared buffer or a second pass, and that the
decoder derives the alphabet from the checkpoints it already reads.

Limits:

- The in-tile arena scan reads up to eight 64-entry chunks when the arena is
  full. That adversarial case (every token an exception) is checked for
  correctness but not timed.
- Arenas above 512 entries still use the patch launch.
- The fused preparation needs windows that are multiples of 32 tokens (all
  supported window sizes are).
- In the section 34 stage table the 16-expert case ran during a slow GPU
  spell in this run (all methods' preparation 2.7× slower); its preparation
  numbers above come from the paired preparation run instead.

### Decode once per layer

In a forward pass the layer calls two lookups, the FC1 map and the combine,
and each decoded the sets on its own. Restoring the slot-order tensors once
into the transient workspace and running both checkpoint lookups on it saves
one decode launch. The workspace is the one the staged lookups already use,
so resident bytes and peak do not change. Outputs stay bitwise equal.

Whole layers, ratio to mixed arrays (a separate run with the same protocol):

| Layer | Tokens | Decode per lookup | Decode once | Elias–Fano cutoffs | Route only, decode once |
|---|---:|---:|---:|---:|---:|
| Granite | 128 | 0.999–1.011 | 0.974–0.987 | 0.956–0.975 | 0.78–0.83 |
| Granite | 512 | 0.985–0.993 | 0.966–0.974 | 0.958–0.962 | 0.75–0.78 |
| Granite | 2,048 | 0.981–0.982 | 0.974–0.975 | 0.973–0.974 | 0.76–0.78 |
| Qwen | 512 | 1.000–1.002 | 0.996–1.000 | 0.996–0.999 | 0.85 |
| Qwen | 2,048 | 0.998–0.999 | 0.996–0.998 | 0.995–0.998 | 0.87 |
| Qwen | 12,288 | 0.997 | 0.995–0.997 | 1.001–1.003 | 0.96–0.97 |

With one decode per layer the smallest route runs whole Granite layers
2.5–3.4% faster than mixed arrays and within 0.1–1.5% of the Elias–Fano
cutoffs, at 59% fewer resident bytes. On Qwen it matches the cutoffs at
every size at 39% fewer bytes. It only helps when both lookups run close
together; a held route (backward pass, reuse) still decodes per lookup.

[Fused-preparation checks](alphabet-fused-prepare-checks.csv) ·
[preparation timing](alphabet-prepare.csv) · [stage timing](prob-order-timing.csv) ·
[Granite layers](full-layer-routes.csv) · [Qwen layers](full-layer-qwen.csv)

## 39. Ranked masks: the bit-mask route at the alphabet route's size

After section 38 two probability-order routes remained for up to 32
experts. Bit masks look up in one launch but spend `experts` bits per token.
Alphabet sets spend about log2 C(experts, top_k) bits but must unrank each
token by search, so every lookup is staged through an ID workspace.

**The format.** Store the mask's rank among the C(experts, top_k) masks in a
fixed width (24 bits for 32 experts and top-8, 14 for 16 and top-8, 5 for 8
and top-2), with the rank laid out for a constant-time decode. Split the
mask into its low and high 16 bits. If the low half has j bits set,

    rank = before[j] + low_rank × C(high experts, top_k − j) + high_rank

`before[j]` counts the masks with fewer than j low bits. `low_rank` and
`high_rank` are each half's rank among 16-bit words with the same number of
set bits, in increasing value.

**Decode.** Find j by comparing the rank with the class starts, divide once,
and read each half from one 65,536-entry table of 16-bit words ordered by
(set bits, value). The class starts, divisors and table bases depend only on
(experts, top_k), so they are compile-time constants in the kernels: the
class search and the division by a constant are register arithmetic, and
only the two table reads touch memory. With at most 16 experts there is one
half and one read.

**Lookups.** The bit-mask kernels of section 29 run unchanged with the mask
load replaced by this decode: single-launch FC1 map, rank map and combine,
with the tie-direction bit and in-tile exception scan. Token t's rank starts
at bit t × width, so access is random, and preparation uses the word-owning
32-token tiles of section 38 (two launches plus the checkpoint counts).

### Correctness

924 rows (every case of section 28 for alphabet, bit-mask and ranked sets,
with and without the direction bit, windows 128 and 512): restored IDs and
probabilities, expert ends, both maps and the combine are exact.

### Results

No external decode load; controls within ±1%. Resident bytes charge the
whole exception arena.

| Case | Route | Resident B | Prep µs | Peak B | FC1 µs | rank µs | Combine vs mixed |
|---|---|---:|---:|---:|---:|---:|---:|
| Granite 2,048 | Elias–Fano cutoffs | 17,024 | 11.3 | 18,944 | 3.2 | 3.1 | 1.03–1.04 |
| Granite 2,048 | bit-packed IDs, checkpoints | 11,248 | 4.1 | 12,288 | 4.2 | 4.2 | 1.03–1.04 |
| Granite 2,048 | bit masks | 9,028 | 6.2 | 43,520 | 3.0 | 5.1 | 1.03–1.04 |
| Granite 2,048 | alphabet sets | 7,000 | 7.2 | 43,008 | 8.8 | 9.3 | 1.13–1.16 |
| Granite 2,048 | **ranked masks** | **6,980** | 7.2 | 41,984 | 4.0 | 6.0 | 1.05–1.06 |
| 32 experts, 12,288 | Elias–Fano cutoffs | 101,504 | 18.8 | 108,544 | 5.4 | 5.1 | 1.01 |
| 32 experts, 12,288 | bit masks | 53,828 | 8.3 | 251,392 | 5.2 | 8.3 | 0.98–1.00 |
| 32 experts, 12,288 | alphabet sets | 41,640 | 9.5 | 243,200 | 12.4 | 13.6 | 1.00–1.01 |
| 32 experts, 12,288 | **ranked masks** | **41,540** | 9.3 | 239,616 | 7.2 | 10.2 | 0.99–1.00 |
| 16 experts, 12,288 | Elias–Fano cutoffs | 86,080 | 18.6 | 90,112 | 4.4 | 4.4 | 1.01–1.02 |
| 16 experts, 12,288 | bit-packed IDs, checkpoints | 49,952 | 4.2 | 50,688 | 6.8 | 6.9 | 0.99–1.00 |
| 16 experts, 12,288 | bit masks | 28,452 | 8.1 | 226,304 | 3.9 | 8.3 | 0.98–1.00 |
| 16 experts, 12,288 | alphabet sets | 25,480 | 9.3 | 225,792 | 11.3 | 12.6 | 1.00–1.01 |
| 16 experts, 12,288 | **ranked masks** | **25,380** | 8.7 | 223,744 | 4.7 | 9.1 | 0.98–1.00 |
| JetMoE 2,048 | bit-packed IDs, checkpoints | 1,728 | 3.1 | 3,072 | 2.6 | 2.6 | 1.04–1.05 |
| JetMoE 2,048 | bit masks | 2,644 | 5.0 | 12,800 | 2.0 | 2.4 | 1.04–1.05 |
| JetMoE 2,048 | alphabet sets | 1,896 | 5.8 | 13,312 | 4.3 | 4.5 | 1.09–1.10 |
| JetMoE 2,048 | **ranked masks** | 1,876 | 6.1 | 12,288 | 2.2 | 2.6 | 1.05–1.06 |

Whole Granite layers, ratio to mixed arrays (six real layers per size):

| Route | 128 tokens | 512 tokens | 2,048 tokens | Route only, 2,048 |
|---|---:|---:|---:|---:|
| Elias–Fano cutoffs | 0.957–0.973 | 0.957–0.966 | 0.972–0.973 | 0.70–0.71 |
| bit masks, direction bit | 0.954–0.967 | 0.951–0.963 | 0.966–0.968 | 0.68–0.70 |
| alphabet sets, decoded once per layer | 0.965–0.987 | 0.964–0.980 | 0.974–0.975 | 0.76–0.78 |
| **ranked masks, direction bit** | 0.969–0.982 | 0.961–0.980 | 0.971–0.972 | 0.71–0.73 |

### What this shows

- **Same bytes as the alphabet route, about half its lookup time.** On
  Granite the FC1 map drops from 8.8 to 4.0 µs, the rank map from 9.3 to
  6.0 µs and the combine from 1.13–1.16× to 1.05–1.06× mixed arrays, with
  20 fewer bytes because no window bit offsets are stored.
- **Against bit masks: 23% fewer bytes on Granite for about 1 µs per map**
  and 2% of the combine. With 16 experts the saving is 11% for 0.8 µs.
- **Against the best control in bytes** (Elias–Fano cutoffs) it holds 59%
  fewer bytes on Granite and prepares 1.6× faster. Its FC1 map is 0.8 µs
  slower, its rank map 2.9 µs slower, and whole layers are level at 2,048
  tokens and up to 1.5% slower at 128–512 tokens.
- **Compile-time class constants were the difference.** With the class
  starts and divisors loaded from a tensor the same route took 7.3 µs (FC1)
  and 10.0 µs (rank) on Granite, slower than staging through a workspace.
  A tile decodes its whole window prefix, so each dependent load in the
  decode is paid up to 512 times per tile.
- JetMoE (top-2) is the exception again: bit-packed IDs are 8% smaller,
  because two slots carry one bit of order and the arena costs more than it.

Prior work and difference: this is enumerative (combinatorial number
system) coding with the class/offset table decode of Raman, Raman and Rao's
succinct dictionaries, with 16-bit blocks. RRR stores a class field per
block. Here the total set-bit count is fixed, so the two class fields are
folded into one mixed-radix rank and nothing but the rank is stored. Section
12 ranked the whole set and decoded by search; the split is what makes the
decode cheap enough to run inside the lookup kernels.

Limits:

- **Shared tables.** Decoding needs a 131,072 B table and encoding another
  131,072 B, per device, for all routes, layers and shapes. They are not in
  the resident bytes above. One 2,048-token Granite sequence saves 2,048 B
  per layer against bit masks, 49 KB over 24 layers, so the decode table is
  repaid from the third held sequence. A single short route does not repay
  it. Splitting into 8-bit blocks would shrink the tables to about 1 KB at
  the cost of two more class splits; that was not tried.
- At most 32 experts (the mask kernels' limit) and ranks of at most 30 bits.
- Lookups are still slower than bit masks by the decode, most visibly in the
  rank map at 12,288 tokens with 32 experts (10.2 against 8.3 µs).
- A held route pays the decode on every lookup (next subsection).

### Held routes: CUDA Graph replay, reuse and backward lookups

- **Graph replay.** 612 replays (alphabet, bit-mask and ranked sets, with
  and without the direction bit, arena sized for every token) with changing
  inputs under one captured graph, including the all-exception inputs: all
  exact. The check now restores the router tensors explicitly, because
  single-launch lookups never fill the ID workspace.
- **Reuse** (Granite 2,048 tokens, one preparation then n FC1-map and
  combine pairs, ratio to mixed arrays):

  | Route | n = 1 | 4 | 16 | 64 |
  |---|---:|---:|---:|---:|
  | Elias–Fano cutoffs | 0.70–0.72 | 0.89–0.91 | 0.96–0.99 | 0.99–1.01 |
  | checkpoints, UInt8 IDs | 0.62–0.64 | 0.87–0.88 | 0.96–0.99 | 0.99–1.01 |
  | bit masks, direction bit | 0.65–0.67 | 0.87–0.88 | 0.95–0.97 | 0.98–1.00 |
  | **ranked masks, direction bit** | 0.69–0.70 | 0.90–0.92 | 0.99–1.01 | 1.01–1.04 |
  | alphabet sets, direction bit | 0.78–0.80 | 1.04–1.06 | 1.14–1.17 | 1.17–1.20 |

  Ranked masks stay ahead of mixed arrays up to about 16 lookup pairs per
  preparation and cost 1–4% beyond that. The alphabet route costs 17–20%.
- **Backward lookups** (row gradients and probability gradients in one
  launch, bitwise equal to mixed arrays): JetMoE 1.01–1.02× mixed arrays at
  2,048 and 4,096 tokens, Granite 0.99–1.05× (control 0.96–1.03), the same
  as the bit-mask route.

[Checks](prob-order-checks.csv) · [graph replays](prob-order-graph.csv) ·
[stage timing](prob-order-timing.csv) · [whole layers](full-layer-routes.csv) ·
[reuse](route-reuse.csv) · [backward lookups](backward-lookups.csv)

## 40. All routes in one run after sections 36–39

Section 34's table predates the window-aligned packed words (36), the fused
alphabet route (38) and ranked masks (39). This section repeats it from one
run of `bench_prob_order.py` with the current code, so every number below
was measured under the same condition.

Protocol as in section 34: all four controls and all strictly lossless
routes, prepared and looked up on the same inputs, every output checked
against the stable-sort reference before timing; CUDA-graph batched calls,
31 shuffled rounds, combine as the per-round ratio to mixed arrays. No
external decode load during the run (mean GPU utilization 68% from this
process, decoder 0%); the same-code control was within ±1%. Times are
medians over the cases of a group and byte ranges cover them.

- Resident bytes charge UInt8 router IDs to the routes that read them and
  the whole exception arena to the probability-order routes (direction bit
  on, default arena of tokens / 32 entries).
- The preparation peak of the UInt8 checkpoint route excludes the UInt8 copy
  of the router IDs, which the benchmark makes once outside the timed call.
- Ranked masks also use the shared 131 KB decode table (section 39).
- Bit masks and ranked masks exist for up to 32 experts.

**JetMoE, 2,048 tokens, 8 experts** (4 cases)

| Route | Resident B | Prep µs | Prep peak B | FC1 µs | rank µs | Combine vs mixed |
|---|---:|---:|---:|---:|---:|---:|
| mixed arrays (control) | 16,416 | 28.3 | 81,920 | 2.0 | 1.1 | 1.00 |
| sampled bidirectional bitmap (control) | 6,304 | 2.9 | 3,072 | 8.7 | 1.4 | 1.00–1.01 |
| rounded cutoffs (control) | 3,744 | 7.9 | 5,632 | 3.4 | 3.4 | 1.42–1.43 |
| Elias–Fano cutoffs (control) | 3,232 | 10.4 | 5,632 | 2.5 | 2.5 | 1.34–1.35 |
| checkpoints, UInt8 IDs | 4,176 | 2.7 | 1,024 | 2.4 | 2.4 | 1.03–1.04 |
| checkpoints, bit-packed IDs | 1,728 | 3.1 | 3,072 | 2.6 | 2.6 | 1.04–1.05 |
| probability order, bit masks | 2,644 | 5.0 | 12,800 | 2.0 | 2.4 | 1.04–1.05 |
| probability order, ranked masks | 1,876 | 6.1 | 12,288 | 2.2 | 2.6 | 1.05–1.06 |
| probability order, alphabet sets | 1,896 | 5.8 | 13,312 | 4.3 | 4.5 | 1.09–1.10 |

**JetMoE, 4,096 tokens, 8 experts** (4 cases)

| Route | Resident B | Prep µs | Prep peak B | FC1 µs | rank µs | Combine vs mixed |
|---|---:|---:|---:|---:|---:|---:|
| mixed arrays (control) | 32,800 | 86.1 | 273,920 | 2.6 | 1.2 | 1.00 |
| sampled bidirectional bitmap (control) | 12,576 | 3.2 | 5,120 | 16.6 | 1.6 | 1.01–1.02 |
| rounded cutoffs (control) | 7,712 | 7.9 | 9,216 | 3.7 | 3.7 | 1.58 |
| Elias–Fano cutoffs (control) | 6,432 | 10.4 | 8,192 | 2.8 | 2.8 | 1.36–1.37 |
| checkpoints, UInt8 IDs | 8,336 | 2.8 | 1,024 | 2.6 | 2.5 | 1.03–1.04 |
| checkpoints, bit-packed IDs | 3,440 | 3.1 | 4,608 | 2.8 | 2.8 | 1.04 |
| probability order, bit masks | 5,268 | 5.1 | 23,040 | 2.1 | 2.5 | 1.04 |
| probability order, ranked masks | 3,732 | 6.3 | 22,016 | 2.3 | 2.7 | 1.04 |
| probability order, alphabet sets | 3,768 | 6.0 | 23,040 | 4.8 | 5.1 | 1.06–1.07 |

**Granite, 2,048 tokens, 32 experts** (6 cases)

| Route | Resident B | Prep µs | Prep peak B | FC1 µs | rank µs | Combine vs mixed |
|---|---:|---:|---:|---:|---:|---:|
| mixed arrays (control) | 65,664 | 41.3 | 539,136 | 2.4 | 1.2 | 1.00 |
| sampled bidirectional bitmap (control) | 25,216 | 3.5 | 9,216 | 14.2 | 2.0 | 1.04 |
| rounded cutoffs (control) | 19,072 | 8.6 | 20,992 | 4.0 | 3.9 | 1.06–1.08 |
| Elias–Fano cutoffs (control) | 17,024 | 11.3 | 18,944 | 3.2 | 3.1 | 1.03–1.04 |
| checkpoints, UInt8 IDs | 16,704 | 3.3 | 1,024 | 3.7 | 3.7 | 1.03–1.04 |
| checkpoints, bit-packed IDs | 11,248 | 4.1 | 12,288 | 4.2 | 4.2 | 1.03–1.04 |
| probability order, bit masks | 9,028 | 6.2 | 43,520 | 3.0 | 5.1 | 1.03–1.04 |
| probability order, ranked masks | 6,980 | 7.2 | 41,984 | 4.0 | 6.0 | 1.05–1.06 |
| probability order, alphabet sets | 6,936–7,000 | 7.2 | 43,008 | 8.8 | 9.3 | 1.13–1.16 |

**Qwen, 2,048 tokens, 256 experts** (3 cases)

| Route | Resident B | Prep µs | Prep peak B | FC1 µs | rank µs | Combine vs mixed |
|---|---:|---:|---:|---:|---:|---:|
| mixed arrays (control) | 66,560 | 43.0 | 539,136 | 2.0 | 1.2 | 1.00 |
| sampled bidirectional bitmap (control) | 87,040 | 8.9 | 70,656 | 9.1 | 2.1 | 1.03–1.04 |
| rounded cutoffs (control) | 26,112 | 9.2 | 35,328 | 4.1 | 3.9 | 1.02–1.03 |
| Elias–Fano cutoffs (control) | 25,600 | 11.6 | 34,816 | 4.0 | 3.9 | 1.02 |
| checkpoints, UInt8 IDs | 18,944 | 3.8 | 2,560 | 4.0 | 3.9 | 1.02–1.03 |
| checkpoints, bit-packed IDs | 18,944 | 4.4 | 18,944 | 4.4 | 4.2 | 1.02–1.03 |
| probability order, alphabet sets | 14,552–15,576 | 8.8 | 54,272 | 10.8 | 11.1 | 1.09–1.11 |

**Qwen, 12,288 tokens, 256 experts** (3 cases)

| Route | Resident B | Prep µs | Prep peak B | FC1 µs | rank µs | Combine vs mixed |
|---|---:|---:|---:|---:|---:|---:|
| mixed arrays (control) | 590,848 | 51.1 | 3,187,200 | 3.7 | 1.6 | 1.00 |
| sampled bidirectional bitmap (control) | 541,696 | 9.4 | 444,416 | 37.7 | 5.8 | 1.02–1.03 |
| rounded cutoffs (control) | 160,768 | 15.1 | 210,944 | 7.8 | 6.4 | 1.01–1.04 |
| Elias–Fano cutoffs (control) | 148,480 | 21.0 | 198,656 | 7.1 | 6.2 | 1.00–1.01 |
| checkpoints, UInt8 IDs | 111,104 | 5.2 | 12,800 | 7.0 | 6.7 | 0.99–1.00 |
| checkpoints, bit-packed IDs | 111,104 | 5.9 | 111,104 | 6.8 | 6.7 | 1.00 |
| probability order, alphabet sets | 83,816–90,472 | 11.8 | 313,856 | 15.8 | 17.1 | 1.01–1.02 |

**density input, 12,288 tokens, 16 experts** (2 cases)

| Route | Resident B | Prep µs | Prep peak B | FC1 µs | rank µs | Combine vs mixed |
|---|---:|---:|---:|---:|---:|---:|
| mixed arrays (control) | 589,888 | 48.4 | 3,187,200 | 8.9 | 1.6 | 1.00 |
| sampled bidirectional bitmap (control) | 126,016 | 6.7 | 28,160 | 95.6 | 3.7 | 1.00–1.02 |
| rounded cutoffs (control) | 110,656 | 12.7 | 114,688 | 6.8 | 6.7 | 1.09–1.17 |
| Elias–Fano cutoffs (control) | 86,080 | 18.6 | 90,112 | 4.4 | 4.4 | 1.01–1.02 |
| checkpoints, UInt8 IDs | 99,104 | 3.8 | 1,536 | 6.4 | 6.4 | 0.99–1.00 |
| checkpoints, bit-packed IDs | 49,952 | 4.2 | 50,688 | 6.8 | 6.9 | 0.99–1.00 |
| probability order, bit masks | 28,452 | 8.1 | 226,304 | 3.9 | 8.3 | 0.98–1.00 |
| probability order, ranked masks | 25,380 | 8.7 | 223,744 | 4.7 | 9.1 | 0.98–1.00 |
| probability order, alphabet sets | 25,480 | 9.3 | 225,792 | 11.3 | 12.6 | 1.00–1.01 |

**density input, 12,288 tokens, 32 experts** (2 cases)

| Route | Resident B | Prep µs | Prep peak B | FC1 µs | rank µs | Combine vs mixed |
|---|---:|---:|---:|---:|---:|---:|
| mixed arrays (control) | 589,952 | 48.4 | 3,187,200 | 5.2 | 1.6 | 1.00 |
| sampled bidirectional bitmap (control) | 153,728 | 13.8 | 55,808 | 52.2 | 4.6 | 1.00–1.01 |
| rounded cutoffs (control) | 123,008 | 12.9 | 130,048 | 7.1 | 6.5 | 1.05–1.06 |
| Elias–Fano cutoffs (control) | 101,504 | 18.8 | 108,544 | 5.4 | 5.1 | 1.01 |
| checkpoints, UInt8 IDs | 99,904 | 4.0 | 2,048 | 6.4 | 6.4 | 0.99–1.00 |
| checkpoints, bit-packed IDs | 67,168 | 4.7 | 68,096 | 6.6 | 6.6 | 0.99–1.00 |
| probability order, bit masks | 53,828 | 8.3 | 251,392 | 5.2 | 8.3 | 0.98–1.00 |
| probability order, ranked masks | 41,540 | 9.3 | 239,616 | 7.2 | 10.2 | 0.99–1.00 |
| probability order, alphabet sets | 40,424–41,640 | 9.5 | 243,200 | 12.4 | 13.6 | 1.00–1.01 |

**density input, 12,288 tokens, 64 experts** (2 cases)

| Route | Resident B | Prep µs | Prep peak B | FC1 µs | rank µs | Combine vs mixed |
|---|---:|---:|---:|---:|---:|---:|
| mixed arrays (control) | 590,080 | 51.1 | 3,187,200 | 3.4 | 1.6 | 1.00 |
| sampled bidirectional bitmap (control) | 209,152 | 5.7 | 111,616 | 29.2 | 5.4 | 1.01–1.02 |
| rounded cutoffs (control) | 135,424 | 13.2 | 148,480 | 7.4 | 6.3 | 1.02–1.03 |
| Elias–Fano cutoffs (control) | 116,992 | 19.1 | 130,048 | 5.6 | 4.9 | 1.00–1.01 |
| checkpoints, UInt8 IDs | 101,504 | 4.4 | 3,584 | 6.6 | 6.6 | 1.00 |
| checkpoints, bit-packed IDs | 81,920 | 6.3 | 82,432 | 7.0 | 7.0 | 1.00 |
| probability order, alphabet sets | 53,800–57,064 | 9.9 | 261,632 | 13.5 | 14.6 | 1.01 |

**density input, 12,288 tokens, 128 experts** (2 cases)

| Route | Resident B | Prep µs | Prep peak B | FC1 µs | rank µs | Combine vs mixed |
|---|---:|---:|---:|---:|---:|---:|
| mixed arrays (control) | 590,336 | 50.7 | 3,187,200 | 2.5 | 1.6 | 1.00 |
| sampled bidirectional bitmap (control) | 320,000 | 7.0 | 222,208 | 18.1 | 5.9 | 1.01–1.03 |
| rounded cutoffs (control) | 147,968 | 13.7 | 173,056 | 7.6 | 6.1 | 1.01 |
| Elias–Fano cutoffs (control) | 132,608 | 19.6 | 157,696 | 6.0 | 4.9 | 1.00–1.01 |
| checkpoints, UInt8 IDs | 104,704 | 4.7 | 6,656 | 6.8 | 6.5 | 0.99–1.00 |
| checkpoints, bit-packed IDs | 104,704 | 5.2 | 104,960 | 6.9 | 6.6 | 0.99–1.00 |
| probability order, alphabet sets | 66,792–72,552 | 11.3 | 283,136 | 14.8 | 16.4 | 1.01–1.02 |

**density input, 12,288 tokens, 224 experts** (2 cases)

| Route | Resident B | Prep µs | Prep peak B | FC1 µs | rank µs | Combine vs mixed |
|---|---:|---:|---:|---:|---:|---:|
| mixed arrays (control) | 590,720 | 52.8 | 3,187,200 | 2.1 | 1.6 | 1.00 |
| sampled bidirectional bitmap (control) | 486,272 | 8.8 | 389,120 | 13.2 | 6.2 | 1.01–1.04 |
| rounded cutoffs (control) | 160,640 | 15.1 | 204,800 | 7.8 | 6.1 | 1.01 |
| Elias–Fano cutoffs (control) | 149,888 | 24.1 | 194,560 | 6.2 | 5.0 | 1.00–1.01 |
| checkpoints, UInt8 IDs | 109,504 | 5.2 | 11,776 | 7.2 | 6.9 | 1.00 |
| checkpoints, bit-packed IDs | 109,504 | 5.8 | 110,080 | 7.0 | 6.6 | 1.00–1.01 |
| probability order, alphabet sets | 78,696–86,568 | 12.0 | 306,688 | 16.1 | 16.8 | 1.02 |

**density input, 12,288 tokens, 256 experts** (2 cases)

| Route | Resident B | Prep µs | Prep peak B | FC1 µs | rank µs | Combine vs mixed |
|---|---:|---:|---:|---:|---:|---:|
| mixed arrays (control) | 590,848 | 52.0 | 3,187,200 | 2.0 | 1.7 | 1.00 |
| sampled bidirectional bitmap (control) | 541,696 | 9.5 | 444,416 | 13.1 | 6.3 | 1.01–1.04 |
| rounded cutoffs (control) | 160,768 | 15.4 | 210,944 | 7.7 | 6.0 | 1.00–1.01 |
| Elias–Fano cutoffs (control) | 148,480 | 21.1 | 198,656 | 6.5 | 5.3 | 1.00–1.01 |
| checkpoints, UInt8 IDs | 111,104 | 5.2 | 12,800 | 7.2 | 6.8 | 0.99–1.00 |
| checkpoints, bit-packed IDs | 111,104 | 5.9 | 111,104 | 7.1 | 6.7 | 0.99–1.00 |
| probability order, alphabet sets | 81,960–91,240 | 11.9 | 313,856 | 16.6 | 17.6 | 1.01–1.02 |

### Reading the tables

- **Smallest route per case.** Granite: ranked masks (6,980 B), 59% below
  the best control (Elias–Fano cutoffs, 17,024 B). JetMoE: bit-packed IDs
  with checkpoints (1,728 B), 47% below. Qwen: alphabet sets
  (83,816–90,472 B at 12,288 tokens), 39–44% below. Density inputs: ranked
  masks at 16 and 32 experts (71% and 59% below), alphabet sets from 64
  experts up.
- **Preparation.** Every new route prepares faster than both cutoff
  controls on every case: 2.7–6.3 µs for checkpoint routes, 5.0–9.3 µs for
  bit and ranked masks, 5.8–12.0 µs for alphabet sets, against 7.9–15.4 µs
  (rounded) and 10.4–24.1 µs (Elias–Fano). The sampled bitmap prepares in
  2.9–13.8 µs, but its FC1 map is 2–20× slower than the other compact
  routes'.
- **Lookups.** Mixed arrays have the fastest maps (they store them). Among
  compact routes the bit-mask route has the fastest FC1 map up to 32
  experts and the checkpoint routes and Elias–Fano cutoffs are within 1 µs
  of each other elsewhere. Ranked masks add 0.2–2 µs to the bit-mask maps.
  Alphabet sets remain the slowest maps (4.3–18 µs).
- **Combine.** At 12,288 tokens every compact route is within 2% of mixed
  arrays except the sampled bitmap (up to 4%) and the rounded cutoffs with
  few experts (up to 17%). At 2,048 tokens the
  checkpoint, bit-mask and ranked-mask routes cost 2–6%, alphabet sets
  6–16%, and the cutoffs on JetMoE 34–58%.
- **Which route.** Up to 32 experts with top_k ≥ 4: ranked masks when bytes
  matter most, bit masks when lookups repeat (section 39). Top-2: bit-packed
  IDs with checkpoints. More than 32 experts: checkpoints with UInt8 IDs for
  speed, alphabet sets for bytes; whole Qwen layers differ by less than 1%
  either way (section 37).

[Stage timing](prob-order-timing.csv) · [telemetry](prob-order-telemetry.csv)

## 41. In-place probabilities for every route, and a race found on the way

Section 40 leaves one column where the probability-order routes lose to the
controls: the preparation peak (42–44 KB on Granite against 18,944 B for the
Elias–Fano cutoffs). Three quarters of it is the copy of the probabilities
in ascending expert order. Section 35 removed that copy for bit masks by
reordering the caller's tensor in place. The fused alphabet preparation
(section 38) and ranked masks (section 39) use the same one-pass tile
structure, so `in_place_probs=True` now works for all three.

### The race

The extended check failed, but only for alphabet sets with top-2 (JetMoE):
the reordered probabilities, rank words and direction bits were right, and
the exception count was sometimes 5–22 instead of 0. Over 200 preparations
of the same input, 56 (JetMoE 2,048) and 173 (4,096 tokens, 8 experts,
top-2) were wrong.

Cause: section 35 argued that a program loads all probabilities of its
tokens before it stores any. That is true in program order, but a Triton
program runs on several warps (four by default), and program order is only
kept within a warp. One warp can store a token's reordered values while
another warp, holding other slots of the same token, has not yet loaded
them. The second warp then compares permuted values and reports a slot
order that never existed. The stored probabilities stay right because each
lane stores the value it loaded itself; only the order test reads other
slots.

The bit-mask and ranked kernels have the same structure. They never failed
(0 of 3,200 stress preparations before the fix), probably because their
tensors happen to keep a token's slots in one warp, but nothing guaranteed
it.

**Fix:** in-place preparations launch with one warp per program
(`num_warps=1`). Within a warp every load instruction precedes every store
instruction. Copying preparations keep the default.

### Correctness

- Stress: 38 groups (JetMoE, Granite float16 and bfloat16, ten synthetic
  shapes including top-1, top-2, top-3, top-5 and ragged token counts; three
  set codes) × 300 in-place preparations each = 11,400. Exception count,
  reordered probabilities, direction bits and the restored slot-order
  probabilities equal the copying preparation every time.
- The 924 check rows now run the in-place comparison for every set code
  (sets, probabilities, checkpoints, exceptions, direction bits, restore):
  all equal. 612 graph replays pass.
- Repeat run for the other kernels: the five check scripts (checkpoint scan,
  packed checkpoints, fused alphabet preparation, graph replays and the
  probability-order checks) ran ten times in a row, 30,380 rows in total,
  with no failure. An audit of every kernel that loads and stores through
  the same pointer found only prefix scans and the exception patch. There a
  lane reads back only the address it later writes, and a cross-thread
  scan or gather sits between the loads and the stores.

### Results

Preparation peak with the direction bit (allocator peak of one call):

| Case | Sets | Peak with a copy | Peak in place | Elias–Fano cutoffs |
|---|---|---:|---:|---:|
| Granite 2,048 | bit masks | 43,520 | 10,752 | 18,944 |
| Granite 2,048 | ranked masks | 41,984 | 9,216 | 18,944 |
| Granite 2,048 | alphabet | 43,008 | 10,240 | 18,944 |
| JetMoE 2,048 | bit masks | 12,800 | 4,608 | 5,632 |
| JetMoE 2,048 | ranked masks | 12,288 | 4,096 | 5,632 |
| JetMoE 2,048 | alphabet | 13,312 | 5,120 | 5,632 |
| 256 experts, 12,288 | alphabet | 313,856 | 117,248 | 198,656 |

Cost of the single warp, as the paired ratio of (copy the probabilities,
prepare in place) to (copy, prepare with a copy):

| Case | bit masks | ranked masks | alphabet |
|---|---:|---:|---:|
| JetMoE 2,048 | 1.00 | 0.97 | 0.95 |
| JetMoE 4,096 | 1.02 | 0.98 | 0.95 |
| Granite 2,048, float16 | 1.06 | 1.05 | 1.15 |
| Granite 2,048, bfloat16 | 1.06 | 1.04 | 1.16 |
| 256 experts, 12,288 | — | — | 1.06 |

### What this shows

- **Every probability-order route now has a preparation peak below the
  Elias–Fano cutoffs** on Granite (9–11 KB against 18.9 KB), JetMoE and the
  256-expert input. Only the checkpoint route with borrowed UInt8 IDs has a
  smaller peak.
- **One warp costs 0–16% of the preparation** on the real cases (0.4–1.5 µs
  on Granite) and nothing with top-2. Section 35's claim that the time is
  unchanged was not measured and is wrong for Granite by 6%.
- **Correctness checks must repeat.** The race passed a single run 13–72%
  of the time. The stress script repeats each preparation 300 times.

Limits:

- The safety argument rests on single-warp execution order. It was stressed,
  not proven for every Triton layout.
- The route owns the caller's probability tensor, as in section 35.
- Part of the timing run (synthetic shapes with top-3 to top-6) fell in a
  slow GPU spell: absolute times there are 4× higher and the in-place ratios
  1.2–1.4. They are in the CSV but not in the table above.
- `fused_alphabet=False` (the old separate passes) has no in-place mode.

[Stress and timing](in-place-probs.csv) · [checks](prob-order-checks.csv) ·
[graph replays](prob-order-graph.csv)


## 42. One launch fewer for mask and ranked preparation

The mask and ranked routes prepared in four launches: a fill that zeroed the
exception counter, the tile pass, the window count and the count scan. The
window-count kernel now takes an optional one-element pointer and its first
program stores the zero, so the fill is gone. The checkpoint count runs before
the tile pass; the stored format does not change.

Preparation against mixed arrays on the six Granite layers of the timing run
(2,048 tokens, 31 paired rounds, CUDA-graph calls):

| Route | Before (µs, ratio) | After (µs, ratio) |
| --- | --- | --- |
| masks + tie bits | 6.1–6.8, 0.147–0.165 | 5.4–6.3, 0.129–0.150 |
| ranked masks + tie bits | 7.2–7.7, 0.174–0.189 | 6.3–7.2, 0.151–0.169 |

Checks after the change: 924 route checks, 612 graph replays, 11,400 in-place
stress preparations and 450 checkpoint-scan rows, all without a failure.

Limits:

- The saving is one launch, about 0.8 µs; lookups are unchanged.
- "Before" and "after" are two separate runs, compared through their ratios
  to mixed arrays in the same run. One Granite layer of the new run
  (development0) fell in a slow GPU spell with absolute times 4.7× higher;
  its ratios (0.134, 0.155) are in range and its microseconds are left out
  of the table.
- Only the plain checkpoint layout clears the counter. The other layouts
  ignore the pointer, so a caller using them must still zero it.

[Timing](prob-order-timing.csv) · [checks](prob-order-checks.csv) ·
[graph replays](prob-order-graph.csv)

## 43. The ATen ops against stored sort maps, whole layer, stock PyTorch only

> Correction (section 51): the stock baseline in this section used `torch.bincount`, which costs a host sync of about 170 µs per call. The ratios to the stock baseline below are too favourable to the native ops; section 51 has the corrected figures.

A review of the PyTorch fork (`moe-checkpoint-routing-aten`) pointed out that
its commits compare the ATen kernels only with the Triton kernels (where
ATen is 3–34% slower) and never with the usual way of routing in PyTorch:
sort the IDs, keep the gather and inverse maps. This section measures that,
with the source-built fork alone and no Triton. Every method builds its
route, gathers the expert inputs, runs the gate/up and down grouped GEMMs
(`torch.nn.functional.grouped_mm`, bfloat16) and reduces to token order.

- `sorted_maps_gather`: stable sort, int64 gather and inverse maps, reduction
  by gathering (tokens, top-k, hidden) and summing in FP32.
- `sorted_maps_int32`: the same with int32 maps.
- `sorted_maps_scatter`: stable sort, gather map and sorted probabilities,
  reduction by `index_add_`.
- `aten_checkpoint`: `_moe_checkpoint_route`, `_permute`, `_combine`.

31 paired shuffled rounds of 5 calls, ratios to `sorted_maps_gather`:

| Case | Method | Kept bytes | Layer peak | Layer time (ratio) | Route-only time (ratio) |
| --- | --- | --- | --- | --- | --- |
| Granite, 2,048 tokens, 6 layers | sorted maps (int64) | 262,272 | 192.4 MB | 3.2–3.7 ms (1) | 1.04–1.09 ms (1) |
| | sorted maps (int32) | 131,200 | 192.3 MB | 0.948–1.032 | 0.989–1.042 |
| | sorted + `index_add_` | 163,968 | 168.3 MB | 0.982–1.087 | 1.105–1.131 |
| | ATen checkpoint | 320 | 120.1 MB | 2.3–2.6 ms (0.679–0.752) | 0.20 ms (0.181–0.190) |
| Qwen, 2,048 tokens, 3 layers | sorted maps (int64) | 263,168 | 192.4 MB | 12.3–13.8 ms (1) | 1.10–1.13 ms (1) |
| | ATen checkpoint | 2,560 | 96.1 MB | 0.928–0.933 | 0.20 ms (0.185–0.191) |
| Qwen, 12,288 tokens, 3 layers | sorted maps (int64) | 1,573,888 | 1,154.6 MB | 16.4–17.2 ms (1) | 4.8–5.1 ms (1) |
| | sorted + `index_add_` | 984,064 | 1,010.1 MB | 1.051–1.061 | 1.172–1.193 |
| | ATen checkpoint | 12,800 | 536.1 MB | 12.4–13.4 ms (0.763–0.780) | 1.0 ms (0.207–0.216) |

What this shows:

- Against stock PyTorch ops the checkpoint ops are a latency gain, not only
  a storage gain: the routing part is about 5× faster and the whole layer
  7–32% faster. The upper quartile of every layer ratio is below 1 (at most
  0.979 on Qwen 2,048 tokens, 0.902 on Granite).
- The layer's peak allocation above inputs and weights falls 38–54%. That
  comes almost entirely from the reduction, which never materializes the
  gathered (tokens, top-k, hidden) tensor; the stored maps are 0.07–0.13% of
  the baseline peak, so the smaller route is not what lowers it.
- Only the checkpoint output equals the slot-order FP32 reference bitwise in
  all 12 cases. Each sum-based baseline matches in 3 of 12 (difference up to
  2.4e-4 for the gathered sum, 9.8e-4 for `index_add_`), because their
  accumulation order is not the slot order.

Limits:

- The baseline is what a user can write with stock ops, not a tuned kernel.
  Sections 37–40 show that against tuned Triton kernels over mixed arrays the
  whole layer differs by 4% at most. So the gain here is mostly "fused native
  kernels instead of sort + gather + sum", and a fused combine over stored
  maps would get most of the time and peak benefit too. What is specific to
  the checkpoint format is the kept bytes (320 B against 131–262 KB).
- Section 46 repeats this with real expert weights and above 65,536 tokens.
- Expert weights are random with reduced shapes (hidden 1,024; inner 512 for
  Granite, 256 for Qwen); routes and Granite probabilities are real, Qwen
  probabilities are softmax values.
- Measured under external GPU load (8–83% utilization in the telemetry
  columns), one RTX 3080, the fork at 5038af1.
- `grouped_mm` with 256 groups costs about 11 ms regardless of the tokens,
  which is why the Qwen 2,048-token layers gain least.

[Whole layers with ATen ops](aten-layer.csv)

## 44. Checkpoints beyond 65,536 tokens: restart the counts per segment

The checkpoint route stores running counts as uint16, so a batch is capped
at 65,536 tokens; the review of the PyTorch fork lists that cap as a limit.
`segmented_checkpoint_route.py` restarts every expert's running count each
65,536 tokens and stores one int32 base per expert and segment (the count
before the segment). The slot in front of a segment start holds zero, so a
lookup needs no branch: start of the expert + segment base + checkpoint +
recount, one extra load. Preparation is the same three launches; the scan
writes the restarted counts and the bases together.

Prior art: this is the two-level rank directory of succinct bit vectors
(Jacobson's superblock and block counts), applied to per-expert token-window
counts. Nothing about it is new beyond that application.

Inputs: real routing decisions concatenated to large batches (the Qwen
trace layer after layer, 256 experts; all 48 Granite layer captures, 32
experts), top-8, window 512, hidden 256. 31 paired rounds of 4 calls, ratios
to mixed arrays (int32 at these sizes):

| Batch | Route | Bytes | Prepare peak | Prepare µs (ratio) | FC1 map | Rank map | Combine |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen 65,536 | mixed arrays | 3,146,752 | 16.96 MB | 154 (1) | 10 µs | 15 µs | 443 µs |
| | plain checkpoints | 66,048 | 66,048 | 9.5 (0.061) | 28 (2.80) | 38 (2.55) | 1.013 |
| | segmented, 1 segment | 66,048 | 66,048 | 10.0 (0.063) | 28 (2.80) | 37 (2.59) | 1.012 |
| Qwen 131,072 | mixed arrays | 8,389,632 | 33.91 MB | 285 (1) | 23 µs | 15 µs | 869 µs |
| | segmented, 2 segments | 132,608 | 132,608 | 13.3 (0.047) | 41 (1.81) | 45 (2.93) | 1.008 |
| Qwen 262,144 | mixed arrays | 16,778,240 | 67.82 MB | 596 (1) | 46 µs | 28 µs | 1,742 µs |
| | segmented, 4 segments | 265,728 | 265,728 | 25.6 (0.042) | 77 (1.66) | 82 (2.98) | 1.095 |
| Granite 98,304 | mixed arrays | 6,291,584 | 26.49 MB | 199 (1) | 73 µs | 10 µs | 652 µs |
| | segmented, 2 segments | 12,480 | 13,312 | 7.9 (0.040) | 31 (0.42) | 35 (3.46) | 1.007 |

- Bytes are 48–504× fewer than mixed arrays and the preparation is 16–25×
  faster (no sort), with a peak equal to the route itself instead of
  17–68 MB.
- Materializing a map by recount costs 1.7–3.5× a copy of the stored array
  (18–54 µs more), except the Granite FC1 map, which is faster. The combine,
  which never writes the map, is within 1.3% except the largest batch (1.095,
  quartiles 0.91–1.14, with the same-code control at 0.91–1.10).
- One segment stores exactly the plain route (compared bit for bit). With
  the 65,536-token batch cut into eight segments the lookups time the same as
  the plain route in the same rounds (67.3 against 67.3 µs, 72.4 against
  72.4 µs), so the base load is not measurable.
- Correctness: 21 route checks (offsets, both maps, bitwise combine), among
  them segments of 512–2,048 tokens on standard inputs, one segment per
  window, and 131,072 tokens that all pick the same eight experts (the
  largest stored count, 65,024).

Limits:

- The other three controls (sampled bitmap, rounded cutoffs, Elias–Fano
  cutoffs) reject these sizes already at 65,536 tokens, so mixed arrays are
  the only control here.
- The large batches are concatenations of real routes from different layers,
  not one captured batch of that size.
- Only the plain layout is segmented (not the packed, adaptive or anchored
  ones, nor the probability-order routes), and only in the Triton code; the
  ATen ops in the fork keep the 65,536-token cap.
- The eight-segment run and parts of the others fell under external load
  (GPU utilization 8–98% in the telemetry columns, and a PyTorch build using
  the CPU); absolute times in that run are about 2.4× higher than in the
  first row group, which is why only its same-round comparison is quoted.
- Rows per batch are limited to 2^28 routes by the combine's packed key.

### Density inputs at 131,072 tokens

Uniform and skewed (expert e weighted 1/e) top-k draws, two segments, same
pairing. Ratios to int32 mixed arrays, uniform / skewed:

| Experts × top-k | Bytes (mixed) | Prepare | FC1 map | Rank map | Combine |
| --- | --- | --- | --- | --- | --- |
| 8 × 2 | 4,144 (2,097,184) | 0.083 / 0.084 | 0.29 / 0.13 | 3.06 / 2.95 | 1.031 / 1.026 |
| 64 × 2 | 33,152 (2,097,408) | 0.083 / 0.100 | 1.89 / 0.21 | 4.52 / 3.13 | 1.020 / 1.025 |
| 32 × 8 | 16,576 (8,388,736) | 0.037 / 0.039 | 0.49 / 0.15 | 3.09 / 2.93 | 1.007 / 1.004 |
| 256 × 8 | 132,608 (8,389,632) | 0.045 / 0.045 | 2.19 / 0.19 | 2.97 / 2.97 | 1.003 / 1.008 |
| 256 × 32 | 132,608 (33,555,456) | 0.024 / 0.025 | 3.52 / 0.86 | 5.28 / 5.33 | 1.110 / 1.084 |

All ten are exact. The pattern of the real batches holds: 63–506× fewer
bytes, preparation 10–42× faster, the rank map 3–5× a copy of the stored
array (9–227 µs more), the combine within 3% except top-32. There the first
run gave 1.08–1.11 with quartiles as wide as the same-code control's; a
repeat with 101 rounds gives medians 1.108 and 1.114 against a control at
1.000 and 0.998, so the top-32 combine costs about 11% (the in-kernel
recount and sort of 256 keys per tile; not specific to segments). The FC1 map of mixed arrays is itself 3–5× slower on the
skewed draws, which is why the recount wins there.

### The top-32 cost is the window, not the format

Sweep of window and combine tile at 131,072 tokens, 256 experts (41 paired
rounds, combine ratio to mixed arrays; every variant bitwise equal):

| Window | Bytes | top-32, tile 8 | top-32, tile 4 | top-8, tile 8 |
| --- | --- | --- | --- | --- |
| 512 | 132,608 | 1.101 | 1.270 | 1.006 |
| 256 | 263,680 | 1.002 | 1.017 | 1.005 |
| 128 | 525,824 | 1.001 | 1.003 | 1.006 |
| 64 | 1,050,112 | 0.958 | 1.000 | 1.007 |
| 32 | 2,098,688 | 1.015 | 1.007 | 1.009 |

With top-32 a 512-token window holds 16,384 routes and every 8-token tile
recounts half of them on average. A 256-token window (8,192 routes) removes
the cost at twice the bytes, still 127× fewer than the 33.6 MB of mixed
arrays. Tiles of 16 tokens are 14–17% slower at top-32 for every window. So
the window should be chosen to keep window tokens × top-k at 8,192 routes
or fewer; top-8 is already there at 512. The top-32 quartiles are wide in
this run (control 0.90–1.09), so differences of a few percent between the
windows below 512 are not resolved.

The same rule lets top-2 routing use larger windows. At 131,072 tokens
with uniform top-2 draws (combine tile 8; map times are the FC1 and rank
map, about equal):

| Window | Bytes, 8 / 64 experts | Combine ratio | Map lookup |
| --- | --- | --- | --- |
| 512 | 4,144 / 33,152 | 1.028 / 1.033 | 13–15 µs |
| 1,024 | 2,096 / 16,768 | 1.031 / 1.024 | 14–16 µs |
| 2,048 | 1,072 / 8,576 | 1.023 / 1.022 | 16–17 µs |
| 4,096 | 560 / 4,480 | 1.019 / 1.021 | 24–26 µs |
| 8,192 | 304 / 2,432 | 1.564 / 1.581 (1.05–1.06 with tile 16) | not measured |

A 2,048-token window stores a quarter of the bytes of the 512-token one at
the same combine cost and 2 µs more per map; at 4,096 tokens (8,192 routes)
the maps cost 10 µs more, and beyond that the combine pays. Mixed arrays
hold 2,097,184 B here.

A first default, "the largest window of at most 4,096 routes" (2,048
tokens for top-2, 128 for top-32), was run on the density inputs against
the fixed 512-token window in the same rounds:

| Input | Window | Bytes | Combine | FC1 / rank map (µs) |
| --- | --- | --- | --- | --- |
| 8 or 64 experts, top-2 | 512 | 4,144 / 33,152 | 1.023–1.029 | 11–13 |
| | 2,048 | 1,072 / 8,576 | 1.019–1.025 | 14–16 |
| 256 experts, top-32 | 512 | 132,608 | 1.115 / 1.143 | 263–280 |
| | 128 | 525,824 | 1.009 / 1.016 | 150–166 |

Shortening the window for top-32 holds up. Lengthening it for top-2 does
not survive the real JetMoE batches (8 experts, top-2, 2,048 and 4,096
tokens, 8 captures, all exact):

| Window | Bytes, 2,048 / 4,096 tokens | Combine | FC1 map | Rank map |
| --- | --- | --- | --- | --- |
| 512 | 80 / 144 | 1.044–1.062 | 0.92–1.27 | 1.95–2.14 |
| 1,024 | 48 / 80 | 1.054–1.075 | 1.04–1.52 | 2.29–2.47 |
| 2,048 | 32 / 48 | 1.071–1.113 | 1.23–1.77 | 2.71–2.94 |

There the longer window saves 48–96 bytes of a route that is already 200×
smaller than mixed arrays (16,416 / 32,800 B) and costs 3–6% more in the
combine. So `segmented_checkpoint_route.default_window(top_k)` only
shortens: 512 tokens, cut to hold at most 4,096 routes (512 up to top-8,
128 for top-32). Longer windows stay an explicit choice for large top-2
batches.

### Two simpler alternatives: int32 counts, and bit-packed IDs

The obvious way past 65,536 tokens is to store the running counts as int32
and change nothing else; the lookup kernels read either width. A third
route packs the IDs as in section 36 and keeps int32 counts, so it needs
nothing from the router afterwards. Same paired rounds, ratios to mixed
arrays, 31 rounds:

| Batch | Route | Route bytes | + borrowed UInt8 IDs | Prepare | FC1 / rank map | Combine |
| --- | --- | --- | --- | --- | --- | --- |
| Granite 98,304 | segmented | 12,480 | 786,432 | 0.038 | 0.42 / 3.37 | 1.009 |
| | int32 counts | 24,576 | 786,432 | 0.038 | 0.42 / 3.35 | 1.009 |
| | packed IDs, int32 counts | 549,120 | 0 | 0.044 | 0.51 / 3.94 | 1.002 |
| | mixed arrays | 6,291,584 | 0 | 1 | 1 / 1 | 1 |
| Qwen 131,072 | segmented | 132,608 | 1,048,576 | 0.045 | 1.83 / 3.01 | 1.005 |
| | int32 counts | 262,144 | 1,048,576 | 0.044 | 1.83 / 2.98 | 1.005 |
| | packed IDs, int32 counts | 1,310,720 | 0 | 0.051 | 1.83 / 3.09 | 1.001 |
| | mixed arrays | 8,389,632 | 0 | 1 | 1 / 1 | 1 |
| Qwen 262,144 | segmented | 265,728 | 2,097,152 | 0.041 | 1.70 / 2.92 | 1.003 |
| | int32 counts | 524,288 | 2,097,152 | 0.040 | 1.70 / 2.91 | 1.003 |
| | packed IDs, int32 counts | 2,621,440 | 0 | 0.067 | 1.70 / 2.95 | 1.049 |
| | mixed arrays | 16,778,240 | 0 | 1 | 1 / 1 | 1 |

- Segmenting buys nothing in time over int32 counts. Over the 13 timed
  batches (three real, ten density) the segmented-to-int32 ratio is
  0.99–1.02 for both maps and 1.00–1.02 for the combine; the preparation,
  at 6–40 µs, scatters between 0.74 and 1.16 with no consistent sign. What
  segmenting saves is half of the checkpoint bytes, and on the real batches
  those are 1.6–13% of the IDs the route borrows anyway. Int32 counts are the simpler choice unless the
  checkpoint bytes themselves matter; the segmented layout keeps one dtype
  for all sizes, which is why the ATen work in the fork uses it.
- Packing the IDs helps only below 8 bits per expert: 30% fewer total bytes
  for Granite (5 bits), none for Qwen's 256 experts, where the packed route
  is the UInt8 IDs plus int32 counts. Its maps and combine match the others
  except on the largest batch (combine 1.049) and at top-32 (rank map 7.7
  against 5.3).
- All three are exact on every input (134 rows, no failure).

### Repeat stress

The scan kernel loads and stores the same checkpoint memory in one program,
the pattern behind the race of section 41, so the route was prepared 300
times on each of eight inputs (two to four segments, windows 32–512, one
segment per window, all tokens on the same experts, top-2 and top-32):
2,400 preparations, each identical to the first bit for bit, with both maps
equal to the stable sort every time.

### Backward at large batches

Batches above 65,536 tokens are mostly a training case, so the backward of
the combine (gradients for the expert rows and the probabilities in one
call) got the same treatment: rows recounted in-kernel from the segmented
route, against the kernel that reads the stored int32 map of mixed arrays.
31 paired rounds, hidden 256:

| Batch | Stored map (µs) | Segmented (ratio, quartiles) | Control quartiles | Bytes |
| --- | --- | --- | --- | --- |
| Qwen 12,288, 6 segments | 168 | 1.037 (1.027–1.046) | 0.988–1.009 | 17,920 vs 590,848 |
| Qwen 65,536 | 869 | 1.005 (0.917–1.020) | 0.985–1.011 | 66,048 vs 3,146,752 |
| Qwen 131,072 | 1,732 | 1.008 (0.890–1.094) | 0.875–1.176 | 132,608 vs 8,389,632 |
| Qwen 262,144 | 3,658 | 0.997 (0.929–1.074) | 0.932–1.070 | 265,728 vs 16,778,240 |
| Granite 98,304 | 1,617 | 0.998 (0.854–1.016) | 0.844–1.185 | 12,480 vs 6,291,584 |

Both gradients equal the stored-map result bitwise in every case, and on
the 12,288-token case the stored-map result equals torch autograd
(grad_source bitwise, grad_probs to half precision). The recount costs 3.7%
at 12,288 tokens and is inside the control's spread from 65,536 tokens up.

[Segmented checkpoints](segmented-checkpoints.csv) ·
[alternatives](segmented-checkpoints-alternatives.csv) ·
[repeat stress](segmented-repeat.csv) ·
[backward](segmented-backward.csv) ·
[density inputs](segmented-checkpoints-density.csv) ·
[top-32 repeat](segmented-checkpoints-top32.csv) ·
window sweep [top-32](segmented-window-sweep-top32.csv), [top-8](segmented-window-sweep-top8.csv),
top-2 [8 experts](segmented-window-sweep-top2-e8.csv), [64 experts](segmented-window-sweep-top2-e64.csv),
[top-2 maps](segmented-window-maps-top2.csv) ·
[default window](segmented-checkpoints-auto-window.csv) ·
[JetMoE windows](segmented-jetmoe-windows.csv)

## 45. Whole layers at large batches: does the format matter once the sort is expensive?

Section 44 shows that preparing int32 mixed arrays takes 154–596 µs at
65,536–262,144 tokens against 9.5–26 µs for segmented checkpoints. This
section puts both into a whole layer with the same tuned kernels on each
side (grouped GEMMs with gathered inputs, fused combine), so only the route
format differs. Real Granite expert weights (layers 0, 12, 23; 32 experts,
hidden 1,024) and real Granite routes concatenated across layers; 31 paired
rounds. Outputs are bitwise equal in all nine cases.

| Tokens | Layer time, mixed (ms) | Segmented, whole layer (three layers) | Segmented, routing only | Routing share of the layer |
| --- | --- | --- | --- | --- |
| 16,384 | 10.6–12.0 | 0.980, 0.980, 1.060 | 0.908–0.915 | 4–5% |
| 65,536 | 41.8–42.8 | 1.001, 0.999, 0.996 | 0.935–0.936 | 4–5% |
| 98,304 | 67.4–96.1 | 0.971, 1.000, 0.973 | 0.940–0.943 (two layers) | 4% |

- The routing part (prepare, FC1 map, combine without the GEMMs) is 6–9%
  faster with segmented checkpoints, and it is 4–5% of the layer, so the
  whole layer moves by well under 1%. No whole-layer ratio is resolved from
  its same-code control (control quartiles reach 0.87–1.25 at 16,384 tokens
  and 0.98–1.01 at 65,536).
- So the answer is no: with tuned kernels on both sides the format is a
  storage and preparation-peak result at large batches too (8,256 B against
  3,145,856 B at 65,536 tokens), not a latency result.

Limits:

- The layer inputs are random; the routes are concatenations of real
  routes from different layers.
- Layer 0 at 98,304 tokens ran while another process held GPU memory
  (7.3 GB in use at the start): its routing-only times are 25.9 ms for
  mixed arrays and 7.2 ms for segmented, ten times the other layers. That
  row is in the CSV and left out of the routing-only column above.
- External load throughout (GPU utilization 7–99% in the telemetry
  columns) and a PyTorch build on the CPU.

[Whole layers at large batches](segmented-full-layer.csv)

## 46. Section 43 again with real expert weights, and above 65,536 tokens

> Correction (section 51): the stock baseline in this section used `torch.bincount`, which costs a host sync of about 170 µs per call. The ratios to the stock baseline below are too favourable to the native ops; section 51 has the corrected figures.

Section 43 used random expert weights with reduced shapes, and the fork
rejected more than 65,536 tokens. Both limits are lifted here. The fork is
at 82dff93 (`moe-checkpoint-routing-aten-segments-wip`: section 43's ops
rebased onto upstream 3dd360b plus the segment bases of section 44, built
from source; `test/nn/test_moe_routing.py` passes 44 tests on CPU and CUDA).
Same methods, same 31 paired shuffled rounds, ratios to `sorted_maps_gather`.

### Real weights

Layer inputs, routes, probabilities and expert weights are the model's own:
Granite layers 0, 12 and 23 on two prompts (hidden 1,024, inner 512, 32
experts) and Qwen layer 19 at two trace offsets (hidden 2,048, inner 512,
256 experts).

| Case | Method | Kept bytes | Layer peak | Layer time (ratio) | Route-only time (ratio) |
| --- | --- | --- | --- | --- | --- |
| Granite, 2,048 tokens, 6 layers | sorted maps (int64) | 262,272 | 192.4 MB | 2.95–3.15 ms (1) | 1.04–1.07 ms (1) |
| | sorted maps (int32) | 131,200 | 192.3 MB | 0.996–1.028 | 0.998–1.023 |
| | sorted + `index_add_` | 163,968 | 168.3 MB | 1.032–1.047 | 1.099–1.127 |
| | ATen checkpoint | 320 | 120.1 MB | 2.09–2.29 ms (0.710–0.728) | 0.19–0.20 ms (0.183–0.190) |
| Qwen layer 19, 2,048 tokens, 2 offsets | sorted maps (int64) | 263,168 | 384.4 MB | 11.7–12.1 ms (1) | 1.72–1.74 ms (1) |
| | ATen checkpoint | 2,560 | 184.1 MB | 10.1–10.9 ms (0.875–0.899) | 0.35 ms (0.200–0.201) |
| Qwen layer 19, 12,288 tokens, 2 offsets | sorted maps (int64) | 1,573,888 | 2,306.6 MB | 27.1–27.2 ms (1) | 8.5–8.6 ms (1) |
| | sorted + `index_add_` | 984,064 | 2,018.1 MB | 1.058–1.062 | 1.182 |
| | ATen checkpoint | 12,800 | 1,064.1 MB | 20.5–20.6 ms (0.757–0.758) | 1.9 ms (0.221–0.222) |

- The section 43 result holds with real weights: routing about 5× faster,
  whole layer 10–29% faster, layer peak 38–54% lower. The upper quartile of
  every checkpoint layer ratio is below 1 (at most 0.913).
- The checkpoint output equals the slot-order FP32 reference bitwise in all
  10 cases. The three sort baselines match in 2 of 10 cases each
  (difference up to 9.8e-4).

### Above 65,536 tokens

The Qwen trace's layers one after another (top-8, 256 experts), random
weights with hidden 256 and inner 128 so that the baselines fit in 10 GB.

| Tokens | Method | Kept bytes | Layer peak | Layer time (ratio) | Route-only time (ratio) |
| --- | --- | --- | --- | --- | --- |
| 98,304 | sorted maps (int64) | 12,583,936 | 2,325.0 MB | 19.2 ms (1) | 8.7 ms (1) |
| | ATen checkpoint | 99,840 | 1,352.2 MB | 12.3 ms (0.645) | 2.0 ms (0.225) |
| 131,072 | sorted maps (int64) | 16,778,240 | 3,100.0 MB | 23.1 ms (1) | 11.5 ms (1) |
| | ATen checkpoint | 132,608 | 1,800.3 MB | 14.4 ms (0.619) | 2.6 ms (0.227) |
| 262,144 | sorted maps (int64) | 33,555,456 | 6,200.0 MB | 40.0 ms (1) | 22.8 ms (1) |
| | ATen checkpoint | 265,728 | 3,592.4 MB | 22.2 ms (0.556) | 5.2 ms (0.226) |

- The segmented ATen ops are bitwise equal to the reference at all three
  sizes, keep 126 times fewer bytes than the int64 maps and stay at 0.23 of
  the sort route's time.
- The whole-layer ratio falls with the batch (0.645 to 0.556) only because
  the layer is small here: routing is 45–57% of the baseline layer at hidden
  256, against 14–36% with the real shapes above. These rows show that the
  ops work and scale past one segment, not what a real layer gains.

Limits:

- Same reading as section 43: the baseline is stock ops, so most of the time
  and peak gain is fused kernels, not the format. What the format itself
  contributes is the kept bytes.
- The large batches use random weights with reduced shapes and a route made
  by concatenating layers.
- External load throughout (GPU utilization 12–97% in the telemetry
  columns); the 262,144-token case ran with 9.9 GB of the card's 10 GB in
  use.

### Random stress across segment boundaries

`check_aten_segments.py` draws 60 routes of 65,535 to 196,608 tokens (41
of them exactly at or next to a segment boundary; one, two or three
segments), top-k 1 to 32, 2 to 256 experts, all five window lengths, and
three skews including one expert that takes every token. For each it
compares the CUDA and CPU results of `_moe_checkpoint_route`, both
`_permute` maps, `_combine` and the expert gradient of
`_combine_backward` bitwise, the probability gradient within a tolerance
(its summation order differs by device), and the CPU maps against a stable
sort. All 60 cases pass every check.

[Segment stress](aten-segments-stress.csv)

[Real weights](aten-layer-real.csv) · [Above 65,536 tokens](aten-layer-large.csv)

## 47. Which half gives the gain over stock ops: the routing or the reduction?

> Correction (section 51): the stock baseline in this section used `torch.bincount`, which costs a host sync of about 170 µs per call. The ratios to the stock baseline below are too favourable to the native ops; section 51 has the corrected figures.

Sections 43 and 46 say that most of the gain over sort maps is "fused
kernels, not the format", without measuring it. Two hybrids swap one half
each, on the real-weight cases of section 46 (fork 82dff93, 31 paired
rounds, ratios to `sorted_maps_gather`):

- `aten_route_stock_sum`: `_moe_checkpoint_route` and both `_permute` maps
  replace the sort; the reduction stays the stock gathered sum.
- `sorted_route_aten_combine`: the stock sort makes the gather map; the
  reduction is `_moe_checkpoint_combine` (which needs the checkpoint route,
  so that is built too).

| Case | Method | Layer time (ratio) | Route-only time (ratio) | Layer peak | Bitwise |
| --- | --- | --- | --- | --- | --- |
| Granite, 2,048 tokens, 6 layers | ATen route, stock sum | 0.893–0.902 | 0.687–0.698 | 224.1 MB | 2 of 6 |
| | stock sort, ATen combine | 0.830–0.843 | 0.523–0.531 | 120.3 MB | 6 of 6 |
| | ATen checkpoint (both) | 0.706–0.730 | 0.180–0.187 | 120.1 MB | 6 of 6 |
| Qwen layer 19, 2,048 tokens, 2 offsets | ATen route, stock sum | 0.964–0.979 | 0.814–0.816 | 448.1 MB | 0 of 2 |
| | stock sort, ATen combine | 0.906–0.912 | 0.402–0.404 | 184.3 MB | 2 of 2 |
| | ATen checkpoint (both) | 0.881–0.882 | 0.200–0.202 | 184.1 MB | 2 of 2 |
| Qwen layer 19, 12,288 tokens, 2 offsets | ATen route, stock sum | 0.985–0.988 | 0.955–0.958 | 2,688.8 MB | 0 of 2 |
| | stock sort, ATen combine | 0.770–0.774 | 0.271–0.273 | 1,064.9 MB | 2 of 2 |
| | ATen checkpoint (both) | 0.757–0.759 | 0.225–0.227 | 1,064.1 MB | 2 of 2 |

What this shows:

- The fused reduction is the larger half everywhere, and at 12,288 tokens
  it is nearly all of it: swapping only the reduction gives 0.770–0.774 of
  the baseline layer against 0.757–0.759 for both halves. The peak drop
  (38–54%) and the bitwise output come with the reduction alone.
- Replacing the sort matters at small batches: on Granite it takes the
  layer from 0.830–0.843 to 0.706–0.730, because a 16,384-route stable sort
  plus the inverse scatter costs about as much as the reduction there. On
  Qwen it adds 1–3% of the layer.
- So the review's reading is confirmed with numbers: over stock PyTorch,
  the latency and peak gain is mainly a fused slot-order combine. The
  checkpoint route adds the sort-free preparation (worth 11–13% of a
  2,048-token Granite layer, 1–3% of a Qwen layer) and the
  kept bytes.

Limits:

- `sorted_route_aten_combine` still reconstructs rows from checkpoints
  inside the combine. A fused combine reading a stored inverse map does not
  exist in the fork, so this is not the "stored maps + fused combine"
  design itself; sections 37–40 measure that design with Triton kernels
  (mixed arrays), where it is within 4% of checkpoints.
- The stock-sum hybrid's peak is above the baseline's (224.1 against
  192.4 MB) because the benchmark keeps the gathered expert inputs alive
  through the reduction in that method; it is not a property of the ops.
- External load throughout (GPU utilization 1–97% in the telemetry
  columns).

[Routing and reduction swapped separately](aten-layer-split.csv)

## 48. Stored maps with a fused combine, in ATen: what is left for the format?

> Correction (section 51): the stock baseline in this section used `torch.bincount`, which costs a host sync of about 170 µs per call. The ratios to the stock baseline below are too favourable to the native ops; section 51 has the corrected figures.

The second review asked whether a PyTorch change needs the checkpoint
format at all, or only a fused combine over stored maps. Section 47 could
not answer directly because the fork had no such op. The experiment branch
`moe-map-combine-experiment` (8406130, on top of 82dff93) adds
`_moe_map_combine`: the same slot-order FP32 kernel as
`_moe_checkpoint_combine`, with the rows read from a stored
(tokens, top-k) int32 map. Its output is bitwise equal to the checkpoint
combine. Real-weight cases of section 46, 31 paired rounds, ratios to
`sorted_maps_gather`:

- `sorted_maps_map_combine`: stock stable sort, int32 gather and inverse
  maps kept, fused map combine.
- `aten_maps_map_combine`: both maps built by the checkpoint ops (no sort)
  and kept, fused map combine.

| Case | Method | Kept bytes | Layer time (ratio) | Route-only time (ratio) | Layer peak |
| --- | --- | --- | --- | --- | --- |
| Granite, 2,048 tokens, 6 layers | sort maps, map combine | 131,200 | 0.820–0.844 | 0.506–0.519 | 120.4 MB |
| | checkpoint-built maps, map combine | 131,200 | 0.711–0.729 | 0.193–0.197 | 120.3 MB |
| | ATen checkpoint | 320 | 0.708–0.722 | 0.184–0.187 | 120.1 MB |
| Qwen layer 19, 2,048 tokens, 2 offsets | sort maps, map combine | 132,096 | 0.907–0.921 | 0.397–0.400 | 184.4 MB |
| | checkpoint-built maps, map combine | 132,096 | 0.872–0.885 | 0.214–0.214 | 184.3 MB |
| | ATen checkpoint | 2,560 | 0.874–0.879 | 0.202–0.202 | 184.1 MB |
| Qwen layer 19, 12,288 tokens, 2 offsets | sort maps, map combine | 787,456 | 0.771–0.772 | 0.273–0.273 | 1,065.6 MB |
| | checkpoint-built maps, map combine | 787,456 | 0.757–0.760 | 0.230–0.230 | 1,064.9 MB |
| | ATen checkpoint | 12,800 | 0.756–0.757 | 0.226–0.226 | 1,064.1 MB |

What this shows:

- All three fused variants are bitwise equal to the slot-order reference
  in all 10 cases and have the same layer peak to within 1.5 MB. The peak
  drop and the exact output need only the fused combine.
- Once the maps are built without a sort, keeping them or reconstructing
  rows from checkpoints makes no difference to a layer: the checkpoint ops
  are at 0.988–1.009 of the kept-map variant's layer time, and their
  routing part is 2–7% faster. The lookup-time recount costs nothing
  measurable here.
- The stock sort is what costs: with the same fused combine, sort-built
  maps leave the layer 15–18% slower than the checkpoint ops on Granite,
  3–4% on Qwen at 2,048 tokens and 2% at 12,288.
- So the answer to the review's question: the latency and peak case for a
  PyTorch change rests on two things, a fused slot-order combine and a
  sort-free stable partition. The checkpoint format is one way to get the
  second (its `_permute` op is that partition), and beyond that it
  contributes only the kept bytes: 320 B against 131,200 B on Granite,
  12,800 B against 787,456 B on Qwen at 12,288 tokens, about 0.1% of the
  layer peak either way.

Limits:

- `_moe_map_combine` is an experiment: CUDA only, no autograd.
- The sort baseline is `torch.sort(stable=True)` plus an inverse scatter;
  a counting-sort op that emits both maps directly without checkpoints was
  not written, so "sort-free partition" is measured only through the
  checkpoint ops.
- External load throughout (GPU utilization 6–98% in the telemetry
  columns).

### Kept maps against checkpoints above 65,536 tokens

Measured after the correction of section 51 (sync-free stock baseline).
Qwen layers concatenated, top-8, 256 experts, random weights with hidden
256, 31 paired rounds, ratios to `sorted_maps_gather`:

| Tokens | Method | Kept bytes | Layer peak | Layer time (ratio) | Route-only time (ratio) |
| --- | --- | --- | --- | --- | --- |
| 98,304 | sort maps, map combine | 6,292,480 | 1,365.1 MB | 12.87 ms (0.675) | 2.24 ms (0.267) |
| | checkpoint-built maps, map combine | 6,292,480 | 1,358.2 MB | 12.64 ms (0.665) | 2.00 ms (0.237) |
| | ATen checkpoint | 99,840 | 1,352.2 MB | 12.47 ms (0.660) | 1.97 ms (0.233) |
| 131,072 | sort maps, map combine | 8,389,632 | 1,816.1 MB | 14.61 ms (0.635) | 2.96 ms (0.264) |
| | checkpoint-built maps, map combine | 8,389,632 | 1,808.3 MB | 14.29 ms (0.621) | 2.63 ms (0.234) |
| | ATen checkpoint | 132,608 | 1,800.3 MB | 14.12 ms (0.615) | 2.61 ms (0.231) |

All three are bitwise equal to the reference. The same holds as at 2,048
and 12,288 tokens: the checkpoint ops are at 0.987–0.988 of the kept-map
variant's layer time, inside the quartiles of both ratios, and the kept
maps cost 6–8 MB where the checkpoints cost 0.1 MB, which is 0.5% of the
layer peak. The stock sort costs 3% of these small layers.

[Above 65,536 tokens](aten-layer-map-combine-large.csv)

[Stored maps with a fused combine](aten-layer-map-combine.csv)

## 49. Can stock ops build the maps without the stable sort?

> Correction (section 51): the stock baseline in this section used `torch.bincount`, which costs a host sync of about 170 µs per call. The ratios to the stock baseline below are too favourable to the native ops; section 51 has the corrected figures.

Section 48 left one gap: "sort-free partition" was measured only through
the checkpoint ops. Here the fused map combine of section 48 is fixed and
only the way the two int32 maps are built changes (fork 8406130, real-weight
cases of section 46, 31 paired rounds, ratios to `sorted_maps_gather`):

- `sorted_maps_map_combine`: `torch.sort(stable=True)` and an inverse
  scatter (section 48's row).
- `keysort_maps_map_combine`: an ordinary sort of the unique int64 key
  `id * routes + position`, which is stable by construction.
- `cumsum_maps_map_combine`: no sort; the rank of a route is the running
  count of its expert, from `one_hot(ids).cumsum(0)` and a gather.
- `aten_maps_map_combine`: both maps from `_moe_checkpoint_permute`.

| Case | Maps built by | Layer time (ratio) | Route-only time (ratio) |
| --- | --- | --- | --- |
| Granite, 2,048 tokens, 6 layers | stable sort | 0.825–0.843 | 0.53–0.54 ms (0.507–0.520) |
| | unique-key sort | 0.868–0.884 | 0.64–0.66 ms (0.615–0.631) |
| | one-hot running counts | 1.611–1.645 | 2.92–2.94 ms (2.781–2.841) |
| | checkpoint ops | 0.712–0.728 | 0.20–0.21 ms (0.194–0.201) |
| Qwen layer 19, 2,048 tokens, 2 offsets | stable sort | 0.901–0.909 | 0.70 ms (0.404–0.411) |
| | unique-key sort | 0.910–0.916 | 0.80–0.81 ms (0.470–0.473) |
| | one-hot running counts | 1.323–1.324 | 5.50–5.51 ms (3.197–3.235) |
| | checkpoint ops | 0.877–0.885 | 0.37 ms (0.214–0.216) |
| Qwen layer 19, 12,288 tokens, 2 offsets | stable sort | 0.771–0.773 | 2.33–2.35 ms (0.274–0.276) |
| | unique-key sort | 0.776–0.777 | 2.43–2.44 ms (0.286–0.286) |
| | one-hot running counts | 1.791–1.793 | 30.0–30.1 ms (3.541–3.545) |
| | checkpoint ops | 0.757–0.759 | 1.95–1.97 ms (0.229–0.231) |

- All four are bitwise equal to the slot-order reference in all 10 cases
  and have the same layer peak to within 1.5 MB.
- No stock formulation beats the stable sort. The unique-key sort is
  4–23% slower on routing, and the sort-free running counts are 2.8–3.5
  times slower than even the unfused baseline, because they scan a
  (routes, experts) matrix: 25 million counters for 98,304 routes and 256
  experts.
- So the sort-free partition needs a native kernel; stock PyTorch has no
  cheap way to express it. With the fused combine in place, that kernel is
  worth 11–12% of a 2,048-token Granite layer, 2% of a 2,048-token Qwen
  layer and 1% of a 12,288-token one (stable sort row against checkpoint
  ops row).

Limits: the same real-weight cases and external load as section 48 (GPU
utilization 8–97% in the telemetry columns); `one_hot` running counts are
the only sort-free stock formulation tried.

[Ways to build the maps](aten-layer-partition.csv)

## 50. Decode-sized batches: 1, 16 and 128 tokens

> Correction (section 51): the stock baseline in this section used `torch.bincount`, which costs a host sync of about 170 µs per call. The ratios to the stock baseline below are too favourable to the native ops; section 51 has the corrected figures.

> Scope (section 53, "Generation"): transformers' `generate()` decodes with `batched_mm`, not a grouped path, and that is faster than every method here at these sizes. This section compares grouped paths only.

Sections 46–49 start at 2,048 tokens. Here every real-weight case is cut to
its first 1, 16 and 128 tokens (6 Granite layers, 4 Qwen layer-19 batches;
fork 8406130, 31 paired rounds of 20 calls, ratios to `sorted_maps_gather`).
Route-only times are absolute because at these sizes they are launch
overhead, not work.

| Case | Maps built by, reduction | Route-only time | Route-only ratio | Layer time (ratio) |
| --- | --- | --- | --- | --- |
| Granite, 1 token | stable sort, gathered sum | 449–482 µs | 1 | 1.01–1.09 ms (1) |
| | stable sort, map combine | 396–439 µs | 0.880–0.929 | 0.935–0.970 |
| | one-hot running counts, map combine | 648–710 µs | 1.428–1.493 | 1.181–1.215 |
| | checkpoint ops, map combine | 89–96 µs | 0.187–0.217 | 0.623–0.652 |
| | ATen checkpoint | 76–83 µs | 0.160–0.183 | 0.615–0.637 |
| Granite, 128 tokens | stable sort, gathered sum | 466–491 µs | 1 | 2.15–2.26 ms (1) |
| | stable sort, map combine | 407–444 µs | 0.873–0.908 | 0.951–0.975 |
| | checkpoint ops, map combine | 98–104 µs | 0.202–0.225 | 0.811–0.820 |
| | ATen checkpoint | 87–96 µs | 0.179–0.196 | 0.800–0.813 |
| Qwen layer 19, 1 token | stable sort, gathered sum | 482–486 µs | 1 | 1.72–1.76 ms (1) |
| | stable sort, map combine | 433–441 µs | 0.896–0.912 | 0.962–0.974 |
| | checkpoint ops, map combine | 88–91 µs | 0.184–0.189 | 0.768–0.788 |
| | ATen checkpoint | 76–78 µs | 0.159–0.160 | 0.762–0.773 |
| Qwen layer 19, 128 tokens | stable sort, gathered sum | 486–496 µs | 1 | 5.26–6.73 ms (1) |
| | stable sort, map combine | 439–447 µs | 0.903–0.910 | 0.987–0.995 |
| | checkpoint ops, map combine | 99–104 µs | 0.203–0.210 | 0.919–0.940 |
| | ATen checkpoint | 87–89 µs | 0.178–0.183 | 0.914–0.933 |

- At decode sizes the picture of section 48 reverses: the fused combine
  alone saves only 7–13% of the routing time, and almost all of the gain
  comes from replacing the sort. Routing with stock ops costs 450–500 µs
  whether there is 1 token or 128, because it is a chain of small ops
  (sort, scatter, two bincounts, cumsum, casts) whose cost is launches,
  not work; the native ops take 76–104 µs.
- The whole layer is 7–39% faster with the native ops (upper quartile of
  every checkpoint layer ratio at most 0.948).
- Reconstructing rows from checkpoints is 3–16 µs faster than keeping
  both maps (76–96 against 88–104 µs): one `_permute` launch fewer. That is
  1–2% of these layers and inside the quartiles of the layer ratios.
- All methods, the stock gathered sum included, are bitwise equal to the
  reference in all 30 cases.
- The 16-token rows are in the CSV and lie between the two sizes shown.

Limits:

- The layers here are slow for their size (a 1-token Granite layer takes
  0.6–1.1 ms) because `grouped_mm` runs every expert group, empty ones
  included; a decode path that calls only the selected experts would make
  the routing share larger, not smaller. This section compares routing
  implementations, not decode-optimized layers.
- External load throughout (GPU utilization 1–83% in the telemetry
  columns).

[Decode-sized batches](aten-layer-decode.csv)

## 51. Correction: the stock baseline of sections 43 and 46–50 paid a host sync

Timing the native ops one by one at decode sizes showed that
`torch.bincount`, which the stock baselines used for the expert end
offsets, takes about 170 µs at any size on this machine: it reads the
maximum back to the host to size its output. The same offsets from the
sorted IDs with `torch.searchsorted` take about 24 µs and no sync. A user
who cares about routing time would not write the bincount, so the stock
baselines of sections 43 and 46–50 were slower than they had to be, and
every ratio to them was too favourable to the native ops. Comparisons
among the native ops (checkpoint ops against kept maps in section 48, and
sections 44–45) are not affected.

`bench_aten_layer.py` now uses `searchsorted` in every sort-based method
(and the one-hot sums in the running-count method). The real-weight runs
of sections 46, 49 and 50 were repeated with it, same fork (8406130), same
protocol. Ratios are to `sorted_maps_gather`.

### Sections 46 and 49 again (2,048 tokens and above)

| Case | Maps built by, reduction | Kept bytes | Layer peak | Layer time (ratio) | Route-only time (ratio) |
| --- | --- | --- | --- | --- | --- |
| Granite, 2,048 tokens, 6 layers | stable sort, gathered sum | 262,272 | 192.4 MB | 2.77–2.95 ms (1) | 852–862 µs (1) |
| | stable sort, map combine | 131,200 | 120.4 MB | 0.818–0.832 | 354–362 µs (0.413–0.426) |
| | unique-key sort, map combine | 131,200 | 120.4 MB | 0.865–0.879 | 492–509 µs (0.569–0.588) |
| | one-hot running counts, map combine | 131,200 | 120.3 MB | 1.543–1.584 | 2,440–2,467 µs (2.839–2.897) |
| | checkpoint ops, map combine | 131,200 | 120.3 MB | 0.760–0.775 | 202–207 µs (0.236–0.244) |
| | ATen checkpoint | 320 | 120.1 MB | 0.751–0.772 | 190–195 µs (0.222–0.228) |
| Qwen layer 19, 2,048 tokens, 2 offsets | stable sort, gathered sum | 263,168 | 384.4 MB | 11.06–11.60 ms (1) | 1,512–1,520 µs (1) |
| | stable sort, map combine | 132,096 | 184.4 MB | 0.902–0.918 | 503–506 µs (0.327–0.331) |
| | checkpoint ops, map combine | 132,096 | 184.3 MB | 0.894–0.894 | 365–367 µs (0.241–0.243) |
| | ATen checkpoint | 2,560 | 184.1 MB | 0.887–0.906 | 344–347 µs (0.227–0.230) |
| Qwen layer 19, 12,288 tokens, 2 offsets | stable sort, gathered sum | 1,573,888 | 2,306.6 MB | 27.00–27.19 ms (1) | 8,273–8,279 µs (1) |
| | stable sort, map combine | 787,456 | 1,065.6 MB | 0.771–0.772 | 2,115–2,118 µs (0.255–0.255) |
| | checkpoint ops, map combine | 787,456 | 1,064.9 MB | 0.764–0.766 | 1,975–1,976 µs (0.237–0.238) |
| | ATen checkpoint | 12,800 | 1,064.1 MB | 0.764–0.764 | 1,885–1,899 µs (0.229–0.229) |

The plain rerun of section 46's four methods gives the same checkpoint
rows (layer 0.760–0.776 on Granite, 0.889–0.891 and 0.765–0.768 on Qwen;
routing 0.224–0.232).

### Section 50 again (1, 16 and 128 tokens)

| Case | Maps built by, reduction | Route-only time | Route-only ratio | Layer time (ratio) |
| --- | --- | --- | --- | --- |
| Granite, 1 token | stable sort, gathered sum | 312–325 µs | 1 | 0.88–0.90 ms (1) |
| | stable sort, map combine | 266–278 µs | 0.852–0.859 | 0.927–0.947 |
| | one-hot running counts, map combine | 345–364 µs | 1.116–1.125 | 1.035–1.044 |
| | checkpoint ops, map combine | 91–96 µs | 0.290–0.298 | 0.716–0.737 |
| | ATen checkpoint | 80–82 µs | 0.246–0.265 | 0.702–0.724 |
| Granite, 128 tokens | stable sort, gathered sum | 332–339 µs | 1 | 2.03–2.13 ms (1) |
| | stable sort, map combine | 279–286 µs | 0.836–0.860 | 0.964–0.980 |
| | checkpoint ops, map combine | 103–105 µs | 0.307–0.314 | 0.872–0.895 |
| | ATen checkpoint | 90–97 µs | 0.268–0.278 | 0.870–0.882 |
| Qwen layer 19, 1 token | stable sort, gathered sum | 307–313 µs | 1 | 1.57–1.60 ms (1) |
| | stable sort, map combine | 261–270 µs | 0.847–0.857 | 0.961–0.971 |
| | checkpoint ops, map combine | 89–91 µs | 0.288–0.293 | 0.846–0.858 |
| | ATen checkpoint | 76–78 µs | 0.244–0.252 | 0.840–0.847 |
| Qwen layer 19, 128 tokens | stable sort, gathered sum | 320–326 µs | 1 | 5.25–6.68 ms (1) |
| | stable sort, map combine | 272–276 µs | 0.838–0.848 | 0.980–0.995 |
| | checkpoint ops, map combine | 99–102 µs | 0.307–0.312 | 0.953–0.965 |
| | ATen checkpoint | 88–89 µs | 0.271–0.277 | 0.948–0.968 |

### Section 43 and the large batches of section 46 again (random weights)

| Case | Stock routing | ATen checkpoint, route-only (ratio) | ATen checkpoint, layer (ratio) | Layer peak, stock / checkpoint |
| --- | --- | --- | --- | --- |
| Granite, 2,048 tokens, 6 layers | 0.85–0.86 ms | 0.19–0.20 ms (0.223–0.228) | 0.754–0.766 | 192.4 / 120.1 MB |
| Qwen, 2,048 tokens, 3 layers | 0.85–0.86 ms | 0.19–0.20 ms (0.228–0.231) | 0.932–0.938 | 192.4 / 96.1 MB |
| Qwen, 12,288 tokens, 3 layers | 4.23–4.24 ms | 0.97–0.98 ms (0.228–0.231) | 0.772–0.779 | 1,154.6 / 536.1 MB |
| Qwen layers concatenated, 98,304 tokens | 8.47 ms | 1.96 ms (0.231) | 0.655 | 2,325.0 / 1,352.2 MB |
| Qwen layers concatenated, 131,072 tokens | 11.23 ms | 2.61 ms (0.231) | 0.620 | 3,100.0 / 1,800.3 MB |

The checkpoint output is bitwise equal to the reference in all 14 cases.
Section 43's ranges become 0.754–0.938 for the layer (was 0.679–0.933) and
0.223–0.231 for routing (was 0.181–0.216). The 262,144-token case is in
the CSV but not in the table: with 9.9 GB of the card's 10 GB in use the
stock baseline took 485 ms per layer in this run against 40 ms in section
46 (all three sort-based methods alike), most likely the driver paging
GPU memory rather than routing cost; this was not investigated further.
The checkpoint ops took 22.1–22.2 ms in both runs.

### What changes and what does not

| Claim | Before (with bincount) | Corrected |
| --- | --- | --- |
| Routing, native against stock, 2,048 tokens and above | about 5× faster (0.183–0.222) | about 4.4× faster (0.224–0.232) |
| Whole layer, real weights, 2,048 tokens and above | 10–29% faster | 11–24% faster |
| Layer peak | 38–54% lower | unchanged |
| Bitwise equality with the slot-order reference | checkpoint only | unchanged |
| Stock routing at 1–128 tokens | 450–500 µs | 307–342 µs |
| Native routing at 1–128 tokens | 76–104 µs | 76–105 µs |
| Whole layer at 1–128 tokens | 7–39% faster | 3–30% faster |
| Sort-free partition, share of a 2,048-token Granite layer | 11–13% | 5–7% |
| Sort-free partition, share of a Qwen layer | 1–3% | 1–2% at 2,048 tokens, 0.7% at 12,288 |
| Checkpoint ops against kept maps built without a sort | 0.988–1.009 of the layer | 0.988–1.001 (0.968–1.007 at 1–128 tokens) |

- The direction of every conclusion in sections 46–50 holds: the fused
  combine gives the peak drop and the exact output, a sort-free partition
  adds latency on top, no stock formulation beats the stable sort
  (unique-key sort 0.865–0.879 against 0.818–0.832 on Granite; running
  counts are near the baseline at 1–128 tokens and 2.8–3.6 times slower at
  2,048 and above), and keeping maps or reconstructing rows from
  checkpoints makes no resolved difference to a layer.
- The sizes shrink. In particular the sort-free partition is worth about
  half of what section 49 said on Granite, and at decode sizes the
  whole-layer gain of the native ops over stock ops is 3–30%, with the
  upper quartile of one Qwen 128-token ratio at 0.999.
- The 170 µs is 16% of the old baseline routing time at 2,048 Granite
  tokens and about 2% at 98,304 tokens, so the large-batch ratios barely
  move (0.645 to 0.655 for the layer at 98,304 tokens).
- The earlier CSVs are kept as measured; the tables in sections 46–50 are
  left as they were and each section now points here.

The Triton sections (up to 45) are not affected: `bench_routing_storage.py`
times preparation and lookups as CUDA Graph replays, and a graph cannot
contain an op that reads back to the host. Only `bench_aten_layer.py`,
which times eager calls, could carry this cost.

Limits: external load throughout (GPU utilization 1–100% in the telemetry
columns). `searchsorted` is the fastest sync-free formulation of the
offsets found among three tried (`scatter_add_` and `histc` take 63–69 µs
at one token).

[2,048 tokens and above](aten-layer-partition-nosync.csv) · [1–128 tokens](aten-layer-decode-nosync.csv) · [Section 46's methods](aten-layer-real-nosync.csv) · [Section 43 and large batches](aten-layer-nosync.csv)

## 52. Forward plus backward: stock sort maps against the checkpoint ops

Sections 43–51 are forward only. `bench_aten_backward.py` runs one training
step of the layer on the real-weight cases: the layer input (bfloat16) and
the router probabilities (FP32) require gradients, the loss is the sum of
the output, and autograd runs through each method (fork 8406130, the
sync-free stock baseline of section 51, paired shuffled rounds of 5 steps,
ratios to `sorted_maps_gather`). The checkpoint path differentiates through
`_moe_checkpoint_combine_backward`; the stock paths through `index_select`,
the gathered sum or `index_add_`.

| Case | Method | Step time (ratio) | Step peak |
| --- | --- | --- | --- |
| Granite, 2,048 tokens, 6 layers, 31 rounds | sorted maps, gathered sum | 6.16–6.48 ms (1) | 252.3 MB |
| | sorted maps, `index_add_` | 1.055–1.065 | 308.4 MB |
| | ATen checkpoint | 4.83–5.10 ms (0.777–0.790) | 136.2 MB |
| Qwen layer 19, 2,048 tokens, 2 offsets, 31 rounds | sorted maps, gathered sum | 23.9–24.7 ms (1) | 456.3 MB |
| | sorted maps, `index_add_` | 1.028–1.029 | 568.4 MB |
| | ATen checkpoint | 21.2–22.3 ms (0.893–0.901) | 200.2 MB |
| Qwen layer 19, 12,288 tokens, 2 offsets, 11 rounds | sorted maps, gathered sum | 61.2–61.3 ms (1) | 2,737.9 MB |
| | sorted maps, `index_add_` | 1.049–1.050 | 3,410.3 MB |
| | ATen checkpoint | 46.4 ms (0.757–0.758) | 1,160.5 MB |

- A training step is 10–24% faster with the checkpoint ops, about the same
  ratios as the forward pass alone (0.751–0.906 in section 51), and the
  upper quartile of every step ratio is below 1 (at most 0.918).
- The step peak above inputs and weights falls 46–58%, more than the
  forward peak (38–54%), because autograd keeps the gathered
  (tokens, top-k, hidden) tensor and its FP32 product alive for the stock
  reduction's backward.
- Gradients are close but not bitwise. The input gradient differs from
  the baseline's by at most 7.8e-3 on Granite (largest entry up to 676)
  and 4.9e-4 on Qwen (largest entry 0.11–0.19). A second run of the
  baseline differs from its first by the same maximum in 8 of the 10
  cases, since `index_select`'s backward accumulates in no fixed order; in
  one Granite case the baseline repeats exactly and the checkpoint path is
  3.9e-3 away where the largest entry is 1.4, one bfloat16 step at that
  magnitude. Probability gradients differ by at most 0.39% relative.

Limits:

- One layer, loss = sum of the output, no optimizer and no router: this is
  the cost of the layer's forward and backward, not of a training step of a
  model.
- The 12,288-token rows have 11 rounds, not 31.
- No kept-map variant: `_moe_map_combine` has no backward.
- The baseline casts the gathered rows to FP32 before the weighted sum.
  transformers' `grouped_mm` path multiplies and sums in bfloat16 and
  keeps less; against it the forward peak falls 9–33%, not 38–54%
  (section 54), and the step peak of the whole model does not fall at all
  (section 55). The 46–58% here is against this study's baseline only.
- External load throughout (GPU utilization 11–99% in the telemetry
  columns).

[2,048 tokens](aten-layer-backward.csv) · [With 12,288 tokens](aten-layer-backward-12288.csv)

## 53. The whole Granite model against transformers' own experts implementations

Every baseline so far was written for this study. transformers 5.22.2
ships its own grouped path for MoE experts, `grouped_mm_experts_forward`:
an unstable `torch.sort` of the expert IDs, `histc` for the offsets, two
`grouped_mm` calls, the routing weights multiplied into the expert rows, an
inverse gather and a reshape-and-sum. `bench_aten_model.py` runs the
unmodified `GraniteMoeForCausalLM` (24 layers, 32 experts, top-8, bfloat16)
on WikiText tokens and changes only `config._experts_implementation`:

- `eager`: the model's own Python loop over the experts that were hit.
- `grouped_mm`: the path above. It is transformers' default for a forward
  call. `generate()` replaces it with `batched_mm` while decoding (see
  "Generation" below), so the decode rows of this table compare against a
  path that `generate()` does not use.
- `moe_checkpoint`: registered by the benchmark; `_moe_checkpoint_route`
  and `_permute`, the same two grouped linears, `_moe_checkpoint_combine`.

Fork 8406130, 31 paired shuffled rounds of 3 forwards. Times are whole
model forwards; decode rows are one new token on a 512-token cached prefix.

| Shape | `eager` | `grouped_mm` | `moe_checkpoint` | Checkpoint / `grouped_mm` (quartiles) |
| --- | --- | --- | --- | --- |
| Prefill, 1 × 128 tokens | 547.3 ms | 87.2 ms | 82.4 ms | 0.934 (0.920–0.965) |
| Prefill, 1 × 512 | 533.7 ms | 83.1 ms | 78.5 ms | 0.940 (0.925–0.965) |
| Prefill, 1 × 2,048 | 682.2 ms | 226.6 ms | 217.4 ms | 0.961 (0.955–0.967) |
| Prefill, 8 × 512 | 654.1 ms | 220.1 ms | 206.4 ms | 0.937 (0.934–0.940) |
| Decode, 1 sequence | 181.5 ms | 62.7 ms | 57.3 ms | 0.907 (0.881–0.941) |
| Decode, 16 sequences | 517.2 ms | 86.9 ms | 81.0 ms | 0.929 (0.913–0.957) |

- Against the implementation people actually run, the checkpoint ops make
  the whole model 4–9% faster, resolved in every shape (upper quartile at
  most 0.967). That is the layer-level gain of section 51 (11–24% at 2,048
  tokens) diluted by attention and everything else.
- The peak allocation of a forward is the same for all three
  implementations to the byte (24.3 MB to 776.0 MB by shape): at these
  sizes it is set outside the MoE block, so the 38–54% lower layer peak of
  section 46 does not show at model level here.
- Logits differ from `eager` by 0.25–1.67 for `grouped_mm` and 0.27–1.06
  for the checkpoint path where the largest logit is 18–27, which is what
  24 layers of bfloat16 with a different accumulation order give; the next
  token agrees in every shape for both.
- The `eager` loop is 2.9–6.4 times slower than `grouped_mm` here.

Limits:

- The fork was built without flash or memory-efficient attention and
  without cuDNN, and `grouped_mm` has a fixed cost per call in this build
  (about 0.35 ms for 8 rows and 32 groups, so 48 calls are 17 ms of a
  57 ms one-token decode step). Both lower the routing share, so the 4–9%
  is specific to this build; a release build could show more or less.
- One model, one prompt stream, eager execution (no `torch.compile`, no
  CUDA Graph).
- External load throughout (GPU utilization 18–97% in the telemetry
  columns).

### The same split at model level

A second run adds two hybrids as experts implementations:
`sort_map_combine` (transformers' sort and `histc` offsets, then the
experimental `_moe_map_combine` over the stored inverse map) and
`checkpoint_maps` (both maps from the checkpoint ops, kept, same combine).
Ratios to `grouped_mm`, quartiles in brackets:

| Shape | `grouped_mm` | Sort, fused combine | Checkpoint-built maps, fused combine | `moe_checkpoint` |
| --- | --- | --- | --- | --- |
| Prefill, 1 × 128 tokens | 93.4 ms | 0.980 (0.964–0.997) | 0.950 (0.921–0.971) | 0.921 (0.906–0.950) |
| Prefill, 1 × 512 | 93.6 ms | 0.957 (0.906–0.993) | 0.922 (0.873–0.955) | 0.915 (0.870–0.936) |
| Prefill, 1 × 2,048 | 238.1 ms | 0.992 (0.986–0.999) | 0.964 (0.959–0.969) | 0.962 (0.957–0.971) |
| Prefill, 8 × 512 | 229.6 ms | 0.956 (0.955–0.962) | 0.935 (0.932–0.938) | 0.936 (0.931–0.939) |
| Decode, 1 sequence | 63.0 ms | 0.972 (0.922–0.986) | 0.900 (0.858–0.919) | 0.888 (0.860–0.904) |
| Decode, 16 sequences | 88.8 ms | 0.976 (0.937–1.004) | 0.928 (0.890–0.951) | 0.918 (0.886–0.950) |

- The second run reproduces the first: `moe_checkpoint` at 0.888–0.962 of
  `grouped_mm` (0.907–0.961 before).
- At model level the fused combine alone is worth 1–4% and removing the
  sort another 2–8%; in decode the sort removal is most of the gain, as in
  section 50.
- Keeping the maps or reconstructing rows from checkpoints is again not
  resolved: the two columns differ by at most 0.029 and their quartile
  ranges overlap in every shape.
- The three fused variants give identical maximum logit differences to
  `eager` in every shape, as expected from the same combine kernel on the
  same rows.

[Whole model, split](aten-model-split.csv)

### A training step of the whole model

`--train` times forward, the language-model loss and backward through all
24 layers (no optimizer step; parameter gradients stay allocated, so the
peak is activations). 31 paired rounds of 3 steps:

| Shape | `eager` | `grouped_mm` | `moe_checkpoint` | Checkpoint / `grouped_mm` (quartiles) | Step peak, `grouped_mm` / checkpoint |
| --- | --- | --- | --- | --- | --- |
| 1 × 128 tokens | 1,290.8 ms | 283.3 ms | 267.1 ms | 0.948 (0.929–0.956) | 473.3 / 472.9 MB |
| 1 × 512 tokens | 1,395.1 ms | 289.6 ms | 267.3 ms | 0.919 (0.904–0.935) | 1,807.8 / 1,805.9 MB |

- A step is 5–8% faster than with transformers' `grouped_mm`, resolved in
  both shapes.
- The step peak is the same to within 2 MB: at model level the activations
  kept for attention and the logits dominate, and the 46–58% lower layer
  peak of section 52 is not visible.
- Losses agree to the third decimal (2.1256, 2.1332 and 2.1279 at 128
  tokens; 2.0646, 2.0657 and 2.0651 at 512). The gradient of one expert
  weight (layer 0 `down_proj`) differs from `eager`'s by 9–15% in relative
  L2 for `grouped_mm` and 14–16% for the checkpoint path: bfloat16
  backward through 24 layers is that noisy between any two
  implementations here, so this run cannot tell them apart on gradient
  accuracy.
- A 4 × 512 batch did not fit in the card's memory with other processes
  present, so only single-sequence shapes were measured.
- Correction (section 55): a control added later shows two `grouped_mm`
  steps give the same gradient (relative L2 0.0), so the 10–16% is not
  run-to-run noise. Which path is closer to an FP32 reference is not
  measured yet.

[Whole model, training step](aten-model-train.csv)

### Generation: what `generate()` actually runs

`generate()` calls `_optimize_model_for_decode`, which switches
`grouped_mm` to `batched_mm` (a per-route weight gather and one `bmm`, no
sort) for the decode steps. A third forward run adds `batched_mm` as its
own column; ratios to `grouped_mm`:

| Shape | `grouped_mm` | `batched_mm` | `moe_checkpoint` |
| --- | --- | --- | --- |
| Prefill, 1 × 128 tokens | 98.2 ms | 3.243 (3.142–3.398) | 0.935 (0.913–0.959) |
| Prefill, 1 × 512 | 91.3 ms | 423.007 (416.029–435.868) | 0.932 (0.901–0.973) |
| Decode, 1 sequence | 60.5 ms | 0.720 (0.706–0.739) | 0.893 (0.882–0.904) |
| Decode, 16 sequences | 85.3 ms | 0.674 (0.660–0.866) | 0.932 (0.921–0.966) |

- For one new token per sequence `batched_mm` is 28–33% faster than
  `grouped_mm` and 19–28% faster than the checkpoint ops: with 8 or 128
  routes, gathering whole weight matrices beats any grouped path, and no
  routing format can help.
- `batched_mm` does not scale: it gathers one weight matrix per route, so
  a 512-token prefill peaks at 12.9 GB, runs 423 times slower than
  `grouped_mm` on this 10 GB card (the allocation spills into shared
  memory) and 2,048 tokens do not fit.

`--generate 64` then times `generate()` itself, greedy, 512-token prompt,
64 new tokens, 11 paired rounds:

| Batch | transformers default | `moe_checkpoint` everywhere | Checkpoint prefill, `batched_mm` below 64 tokens |
| --- | --- | --- | --- |
| 1 | 2,606.7 ms | 1.317 (1.292–1.365) | 0.997 (0.975–1.003) |
| 8 | 2,869.8 ms | 1.749 (1.718–1.791) | 1.002 (0.954–1.031) |

- Forcing the checkpoint ops into every decode step makes generation
  32–75% slower than transformers' default, because the default decodes
  with `batched_mm`.
- With the same switch (`checkpoint_or_batched`) generation is at parity:
  one 512-token prefill is 3% of a 64-token generation, so the 6–7%
  prefill gain is not resolved.
- So in transformers the checkpoint ops only matter for prefill-heavy or
  training workloads, and section 50's decode conclusions hold only
  against a grouped path that generation does not use.
- Sequences: at batch 1 all four implementations generate the same 64
  tokens. At batch 8 `grouped_mm`, the checkpoint path and the switched
  path each differ from `eager` in 4–5 of 8 sequences (bfloat16 with a
  different accumulation order, greedy decoding).

[Forward with `batched_mm`](aten-model-batched.csv) ·
[Generation](aten-model-generate.csv)


[Whole model](aten-model.csv)

## 54. The layer again, against transformers' own grouped path

The stock baseline of sections 43–52 (`sorted_maps_gather`) is this
study's: a stable sort, both maps, and a weighted sum in FP32.
transformers' `grouped_mm_experts_forward` differs in three ways: the sort
is unstable, the weights are multiplied into the expert rows before the
inverse gather, and the product and the sum stay in bfloat16.
`--split transformers` adds a step-for-step copy of that path
(`transformers_grouped_mm`) and makes it the ratio baseline (fork 8406130,
real weights, 31 paired rounds; 6 Granite layers, 2 Qwen batches).

| Case | Method | Route-only ratio | Layer ratio | Layer peak |
| --- | --- | --- | --- | --- |
| Granite, 2,048 tokens | transformers' path | 1 | 1 | 132.3 MB |
| | this study's stock baseline | 1.684–1.712 | 1.139–1.154 | 192.4 MB |
| | transformers' sort, fused combine | 0.692–0.708 | 0.937–0.952 | 120.4 MB |
| | checkpoint-built maps, fused combine | 0.392–0.405 | 0.873–0.893 | 120.3 MB |
| | checkpoint ops | 0.383–0.386 | 0.869–0.883 | 120.1 MB |
| Qwen, 2,048 tokens | transformers' path | 1 | 1 | 264.3 MB |
| | this study's stock baseline | 1.796–1.801 | 1.061–1.061 | 384.4 MB |
| | transformers' sort, fused combine | 0.577–0.578 | 0.963–0.965 | 184.4 MB |
| | checkpoint-built maps, fused combine | 0.426–0.426 | 0.953–0.957 | 184.3 MB |
| | checkpoint ops | 0.405–0.406 | 0.946–0.950 | 184.1 MB |
| Qwen, 12,288 tokens | transformers' path | 1 | 1 | 1,586.1 MB |
| | this study's stock baseline | 1.846–1.851 | 1.160–1.162 | 2,306.6 MB |
| | transformers' sort, fused combine | 0.467–0.468 | 0.897–0.899 | 1,065.6 MB |
| | checkpoint-built maps, fused combine | 0.439–0.442 | 0.891–0.893 | 1,064.9 MB |
| | checkpoint ops | 0.431–0.432 | 0.890–0.891 | 1,064.1 MB |

- This study's baseline was 6–16% slower than transformers' path and kept
  45% more memory. Every layer-level gain quoted against it in sections
  46–52 was too large.
- Against transformers' path the checkpoint ops make a layer 12–13%
  faster on Granite, 5% on Qwen at 2,048 tokens and 11% at 12,288
  (11–24% against the old baseline), and the forward peak is 9%, 30% and
  33% lower (38–54% before).
- The fused combine alone, on transformers' own sort, gives 5–6%, 4% and
  10%; removing the sort adds 6–7% on Granite and 1–2% on Qwen. So on
  Qwen nearly all of the gain is the fused reduction, which is the part
  with the most prior art.
- Kept maps against reconstruction from checkpoints: 0.873–0.893 and
  0.869–0.883 on Granite, within 0.007 on Qwen. Still not resolved, as in
  section 48.
- Accuracy is where the paths differ in kind. The fused paths reproduce
  the slot-order FP32 reference bit for bit in all 10 cases. transformers'
  bfloat16 sum is up to 2.0 away from it on Granite and 4.9e-4 on Qwen.
  Whether that matters at model level is not measured here.

Decode-sized batches, same baseline (31 rounds of 20 calls):

| Case | Checkpoint-built maps, fused combine | Checkpoint ops |
| --- | --- | --- |
| Granite, 1 token | 0.743–0.774 | 0.740–0.758 |
| Granite, 16 tokens | 0.894–0.923 | 0.876–0.904 |
| Granite, 128 tokens | 0.894–0.908 | 0.884–0.906 |
| Qwen, 1 token | 0.861–0.872 | 0.842–0.859 |
| Qwen, 16 tokens | 0.920–0.939 | 0.920–0.941 |
| Qwen, 128 tokens | 0.947–0.973 | 0.963–0.973 |

These are ratios to a grouped path; `generate()` uses `batched_mm` at
these sizes (section 53).

Limits: forward only; the copy of transformers' path is checked against
the library only by reading its source, not by output comparison; external
load throughout.

[2,048 and 12,288 tokens](aten-layer-vs-transformers.csv) ·
[Decode sizes](aten-layer-vs-transformers-decode.csv)

## 55. Does the lower layer peak buy training capacity? No

Section 52 found a 46–58% lower step peak for one layer. If that carried
to the model, more tokens would fit in a training step on a 10 GB card.
`bench_aten_train_capacity.py` runs a full training step of Granite
(forward, loss, backward; parameter gradients stay allocated) for
`grouped_mm` and `moe_checkpoint` and records the step peak above the
model and its gradients, the bytes autograd retains per block type
(forward hooks), the loss, and the gradient of one probe weight. The
decision rule was fixed before the run: a peak at least 10% lower keeps
the claim, less than 5% drops it. Budgets are computed from the peak
(model and gradients are 5,092 MB), not from a real out-of-memory.

| Shape | Step peak, `grouped_mm` | Step peak, checkpoint (ratio) | Retained by MoE blocks | Retained by attention | Step time ratio | Fits 8 GiB | Fits 10 GiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 × 128 tokens | 473 MB | 473 MB (0.999) | 199 / 198 MB | 72 MB | 0.933 | yes | yes |
| 1 × 256 | 827 MB | 826 MB (0.999) | 398 / 397 MB | 192 MB | 0.888 | yes | yes |
| 1 × 512 | 1,808 MB | 1,806 MB (0.999) | 796 / 794 MB | 576 MB | 0.944 | yes | yes |
| 2 × 512 | 3,615 MB | 3,612 MB (0.999) | 1,591 / 1,587 MB | 1,152 MB | 0.934 | no | yes |

- The claim is dropped: the step peak ratio is 0.999 in every shape, far
  from the 10% that would keep it. Both paths fit the same shapes under
  both budgets; 1 × 1,024 did not fit for either.
- The MoE blocks retain the same bytes with either path (within 1%).
  What autograd keeps there is the gathered input, the two grouped
  linears' activations and the expert output, which both paths need;
  transformers' bfloat16 weighted rows are small next to them. The layer
  result of section 52 came from this study's FP32 baseline.
- Time is unaffected by this: a step is 6–11% faster.
- Gradient control: two `grouped_mm` steps give the same probe gradient
  (relative L2 0.0), while the checkpoint path is 10–16% away from it
  with losses equal to the third decimal. So the distance is systematic,
  not noise. It is consistent with bfloat16 against FP32 accumulation in
  the reduction, but which of the two is closer to an FP32 model is not
  measured here.

Limits: one model, eager attention (the fork build has no flash
attention, which inflates the attention share), one prompt stream, no
optimizer step.

[Training capacity](aten-train-capacity.csv)

## 56. A fused layer for GPUs the shipped fused paths do not support

transformers ships two fused expert paths, `sonicmoe` and `deepgemm`; both
need SM90 or newer and do not load on an RTX 3080 (SM86) or 4090 (SM89).
On those cards the fastest shipped path is `grouped_mm`. `bench_triton_model.py`
registers this repository's Triton layer as an experts implementation in the
unmodified `GraniteMoeForCausalLM` and runs it on release PyTorch
2.14.0+cu132 with Triton 3.8.0 (no fork): a sort-free checkpoint route, the
FC1 gather and SwiGLU fused into the first grouped GEMM, a second grouped
GEMM and the fused slot-order FP32 combine. 31 paired shuffled rounds of 3
forwards; ratios to `grouped_mm`, quartiles in brackets.

| Shape | `eager` | `grouped_mm` | Triton, checkpoint route | Triton, stored mixed maps |
| --- | --- | --- | --- | --- |
| 1 × 128 | 514.2 ms | 70.5 ms | 0.497 (0.485–0.506) | 0.481 (0.467–0.487) |
| 1 × 512 | 513.9 ms | 69.4 ms | 0.526 (0.517–0.542) | 0.514 (0.502–0.520) |
| 1 × 2,048 | 540.2 ms | 94.3 ms | 0.675 (0.669–0.678) | 0.701 (0.695–0.705) |
| 8 × 512 | 575.9 ms | 151.9 ms | 0.741 (0.737–0.742) | 0.756 (0.752–0.758) |
| 4 × 2,048 | 684.6 ms | 281.8 ms | 0.817 (0.814–0.818) | 0.826 (0.824–0.827) |

- The whole model is 18–51% faster than with transformers' fastest path
  for this GPU, resolved in every shape. The forward peak is identical to
  the byte, and the next token agrees with `eager` in every shape.
- The route format again does not matter: checkpoints and stored mixed
  maps are within 0.03 of each other, each ahead in some shapes.
- Logits differ from `grouped_mm` by 0.22–0.75 where `grouped_mm` itself
  differs from `eager` by 0.23–1.44 (largest logit 18–26).

How much of that is only a better grouped GEMM? A second run replaces the
stored-map column with `triton_gemm_only`: transformers' path line for line
(sort, `histc`, gather, bfloat16 weighted rows, inverse gather, sum) with
only `torch` `grouped_mm` swapped for the unfused Triton GEMM.

| Shape | `grouped_mm` | Triton GEMM only | Triton fused layer | Fused / GEMM only |
| --- | --- | --- | --- | --- |
| 1 × 128 | 70.5 ms | 0.542 (0.531–0.556) | 0.488 (0.480–0.502) | 0.90 |
| 1 × 512 | 67.1 ms | 0.587 (0.572–0.597) | 0.532 (0.514–0.537) | 0.90 |
| 1 × 2,048 | 93.0 ms | 0.821 (0.815–0.825) | 0.675 (0.668–0.677) | 0.82 |
| 8 × 512 | 149.8 ms | 0.889 (0.887–0.893) | 0.739 (0.737–0.741) | 0.83 |
| 4 × 2,048 | 277.9 ms | 0.962 (0.960–0.964) | 0.819 (0.816–0.820) | 0.85 |

- At small shapes most of the gain is the GEMM call itself: `grouped_mm`
  in this PyTorch build has a fixed cost near 1 ms per call on SM86, and
  48 calls are most of a 70 ms forward. That part is a kernel-quality
  gap in PyTorch for pre-Hopper GPUs, not a routing result.
- What fusion and sort-free routing add on top of an equal GEMM is
  9–10% of the whole model at 128–512 tokens and 15–18% at 2,048–8,192
  tokens, and it grows with size while the GEMM-only gain shrinks to 4%.
  This is the part that belongs to this study, and it is larger than the
  4–9% of section 53 because there the GEMMs were PyTorch's.

Limits:

- Forward only. The Triton kernels have no backward, so no training step.
- One model (Granite, 32 experts, top-8, hidden 1,024) on one GPU. Expert
  weights are transposed once per layer into the layout the Triton GEMM
  reads (a second copy of the expert weights, made before timing).
- Not compared with SonicMoE or DeepGEMM, which cannot run here; on SM90+
  those are the baseline to beat and nothing here says how this layer
  does against them.
- Decode is not covered; transformers decodes with `batched_mm` (section
  53).
- External load throughout (GPU utilization 15–100% in the telemetry
  columns).

[Whole model, Triton layer](triton-model.csv) ·
[GEMM-only split](triton-model-split.csv)

## 57. Is the FP32-accumulating combine closer to the FP32 model? Not measurably

Section 55 left one question: the checkpoint path's gradient is 10–16%
from `grouped_mm`'s while `grouped_mm` repeats exactly, and the checkpoint
combine sums in FP32 where transformers sums in bfloat16 (up to 2.0 from
the slot-order FP32 reference in one layer, section 54). If that made the
whole model closer to FP32, accuracy would be an advantage of its own.
`bench_aten_fp32_reference.py` loads Granite in FP32 (exact, the checkpoint
is bfloat16), takes `grouped_mm` in FP32 as the reference, converts the
model back to bfloat16 and measures each implementation against it: logits
at every position, and the gradients of `down_proj` in the first, middle
and last layer. 8 prompts per length from the WikiText stream; median
(minimum–maximum) of the relative L2 distance.

| Tokens | Implementation | Logits, relative L2 | Next-token agreement | Gradient, layer 0 | Gradient, layer 12 | Gradient, layer 23 |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | `eager` | 0.0305 (0.0220–0.0324) | 0.969 (0.930–0.977) | 0.115 (0.082–0.197) | 0.102 (0.080–0.116) | 0.051 (0.037–0.065) |
| 128 | `grouped_mm` | 0.0293 (0.0258–0.0355) | 0.969 (0.953–0.984) | 0.098 (0.078–0.134) | 0.094 (0.071–0.138) | 0.050 (0.042–0.061) |
| 128 | `moe_checkpoint` | 0.0272 (0.0255–0.0390) | 0.965 (0.945–0.977) | 0.097 (0.089–0.146) | 0.094 (0.079–0.126) | 0.043 (0.037–0.057) |
| 512 | `eager` | 0.0336 (0.0261–0.0378) | 0.970 (0.955–0.984) | 0.144 (0.098–0.180) | 0.116 (0.099–0.152) | 0.053 (0.040–0.063) |
| 512 | `grouped_mm` | 0.0343 (0.0264–0.0403) | 0.968 (0.943–0.982) | 0.154 (0.106–0.191) | 0.129 (0.101–0.165) | 0.055 (0.041–0.074) |
| 512 | `moe_checkpoint` | 0.0326 (0.0278–0.0417) | 0.970 (0.959–0.979) | 0.137 (0.098–0.202) | 0.117 (0.092–0.159) | 0.054 (0.042–0.071) |

- The FP32 floor is far below all of this: `eager` in FP32 is 7e-7 to
  1e-6 from the reference in logits and 1e-6 to 8e-6 in gradients.
- Every bfloat16 implementation is about 3% from the FP32 model in
  logits and 4–20% in gradients, and their ranges overlap in every
  column. The checkpoint path is closer than `grouped_mm` in 3–7 of 8
  prompts depending on the column, with median ratios between 0.89 and
  1.03; `eager` against `grouped_mm` looks the same. No implementation is
  resolved as more accurate.
- So the 10–16% gap of section 55 is what any two bfloat16 paths show
  here: each is deterministic (a second `grouped_mm` run reproduces every
  figure exactly), and all sit at a similar distance from FP32 in
  different directions. The per-layer exactness of the fused combine does
  not survive 24 layers of bfloat16 as a model-level accuracy gain.
- Next-token agreement with the FP32 model is 96–97% for all three.

Limits: one model, 16 prompts, one loss; no training run, so nothing here
says whether either path trains better.

[FP32 reference](aten-fp32-reference.csv)

## 58. A training step with the Triton layer: half the time, 36% less step memory

Section 56 was forward only. `triton_train_layer.py` adds a backward to the
stored-map Triton layer as one `autograd.Function`:

- Forward keeps two activations per layer, the SwiGLU output
  (rows × intermediate) and the expert output (rows × hidden). The
  gathered input and the gate/up pre-activations are never stored.
- Backward recomputes the pre-activations with one grouped GEMM, takes
  the weight gradients with a new kernel (`grouped_weight_grad`,
  per-expert dYᵀX, FP32 accumulation, gather fused in), the input
  gradients with the forward GEMM kernel reading the weights in
  transformers' own (experts, out, in) layout, and scatters back to
  tokens with the fused combine at unit weights.
- Weights are read through a transposed view in the forward, so nothing
  is copied and the layer trains transformers' own parameters.

On four random layers (up to 2,048 tokens, 32 experts, hidden 1,024) the
output and all four gradients (input, both weights, probabilities) are
0.5–0.7% in relative L2 from an FP64 loop reference, the same as a
bfloat16 loop reference (0.5–0.7%).

`bench_triton_train.py` then runs a training step of the whole Granite
model (forward, loss, backward; no optimizer step; parameter gradients
stay allocated; release PyTorch 2.14.0+cu132, which has flash attention)
against transformers' `grouped_mm`. 21 paired shuffled rounds of 2 steps.
Model and gradients are 5,108 MB; the step peak is what a step adds.

| Shape | Step, `grouped_mm` | Step, Triton layer (ratio, quartiles) | Step peak, `grouped_mm` | Step peak, Triton layer (ratio) | Retained by MoE blocks | Retained by attention |
| --- | --- | --- | --- | --- | --- | --- |
| 1 × 128 | 217.3 ms | 115.9 ms, 0.541 (0.532–0.548) | 417 MB | 335 MB (0.804) | 199 MB / 78 MB | 24 MB |
| 1 × 256 | 219.3 ms | 115.7 ms, 0.531 (0.521–0.550) | 675 MB | 479 MB (0.710) | 398 MB / 157 MB | 48 MB |
| 1 × 512 | 221.6 ms | 115.7 ms, 0.525 (0.516–0.533) | 1,329 MB | 847 MB (0.637) | 796 MB / 314 MB | 97 MB |
| 2 × 512 | 237.4 ms | 159.0 ms, 0.674 (0.658–0.681) | 2,657 MB | 1,693 MB (0.637) | 1,591 MB / 627 MB | 194 MB |
| 1 × 1,024 | 235.4 ms | 160.6 ms, 0.682 (0.668–0.689) | 2,657 MB | 1,693 MB (0.637) | 1,591 MB / 627 MB | 194 MB |

- A step takes 0.525–0.541 of `grouped_mm`'s time up to 512 tokens and
  0.674–0.682 at 1,024 tokens in total, resolved in every shape.
- The step peak is 20% lower at 128 tokens and 36% lower from 512 tokens
  up. By the rule set in section 55 (at least 10% at the largest
  512-token batch both fit) the memory claim holds for this layer. The
  MoE blocks retain 61% less (627 against 1,591 MB at 1,024 tokens),
  because the gathered input and the pre-activations are recomputed
  instead of kept.
- This is not the result section 55 rejected. There the checkpoint ops
  only replaced the routing and the reduction around PyTorch's
  `grouped_mm`, which keeps those tensors either way; and that build had
  no flash attention, so attention held 576 MB at 512 tokens where it
  holds 97 MB here.
- Losses agree to the second decimal (2.0732 and 2.0691 at 512 tokens).
  The three probe gradients are 5–15% from `grouped_mm`'s in relative
  L2, the distance any two bfloat16 paths show in section 57.

Capacity. `grouped_mm` ran out of memory at 3 × 512 on this card (about
0.9 GB was in use by other processes). The Triton layer alone, 5 rounds:

| Shape | Step | Step peak | Model, gradients and peak |
| --- | --- | --- | --- |
| 3 × 512 | 198.1 ms | 2,563 MB | 7.49 GiB |
| 4 × 512 | 248.2 ms | 3,386 MB | 8.30 GiB |
| 2 × 1,024 | 254.9 ms | 3,386 MB | 8.30 GiB |
| 5 × 512 | 400.1 ms | 4,233 MB | 9.12 GiB |
| 6 × 512 | 843.4 ms | 5,079 MB | 9.95 GiB |
| 7 × 512 | 3,467.0 ms | 5,927 MB | 10.78 GiB |
| 8 × 512 | 5,399.2 ms | 6,773 MB | 11.60 GiB |

- Computed from the peaks, an 8 GiB budget holds 2 sequences of 512
  tokens with `grouped_mm` (7.58 GiB) and 3 with the Triton layer; a
  10 GiB budget holds 3 (extrapolating `grouped_mm` at 1,329 MB per
  sequence) and 6.
- On the card as it was, 3 and 4 sequences ran at the expected time. From
  5 sequences the step time grows faster than the batch and from 7 the
  allocation exceeds 10 GiB and spills into shared memory (3.5 s and
  more), so the rows from 5 up show that the step completes, not a usable
  speed.

Limits:

- One model, one prompt stream, no optimizer step and no training run:
  nothing here shows that training converges the same way.
- The backward's SwiGLU derivative, the probability gradient and the
  weighted expert gradient use stock ops with full-size temporaries; they
  are not fused, so the peak and the time can still fall.
- The recompute costs one extra grouped GEMM per layer in backward; the
  time above includes it.
- The memory comparison is against `grouped_mm`, the only shipped grouped
  path that runs on SM86. SonicMoE reports a similar activation-memory
  saving on SM90+ by a related idea and cannot be run here; this section
  does not claim the idea is new, only that it is measured on a GPU
  where no shipped fused path runs.
- External load throughout (GPU utilization 6–100% in the telemetry
  columns).

[Training step](triton-train.csv) · [Triton layer alone](triton-train-alone.csv)

## 59. A short fine-tuning run: the same loss curve within the run-to-run spread

Section 58 timed single steps. `bench_triton_finetune.py` trains: 300
AdamW steps (learning rate 3e-5, no weight decay) on WikiText-2 test
tokens, batches of 2 × 512, once per implementation from the same weights
with the same batches in the same order. Only the expert weights and
routers of the last 6 layers train, because the optimizer state of the
whole model does not fit 10 GB. Held-out loss is the mean over 16 batches
from the end of the stream. A second `grouped_mm` run with the same seed
gives the run-to-run spread.

| Run | Held-out loss before | Train loss, steps 1–50 | 101–150 | 251–300 | Held-out loss after 150 / 300 steps | Mean distance of train loss to the first run, steps 1–50 / 251–300 | Time for 300 steps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `grouped_mm` | 2.501 | 2.296 | 2.120 | 2.131 | 2.2911 / 2.2670 | – | 42.5 s |
| `grouped_mm`, same seed again | 2.501 | 2.296 | 2.120 | 2.131 | 2.2907 / 2.2670 | 0.0009 / 0.0015 | 42.3 s |
| Triton layer | 2.502 | 2.296 | 2.120 | 2.131 | 2.2910 / 2.2674 | 0.0025 / 0.0019 | 26.6 s |

- Held-out loss falls from 2.501 to 2.267 with either layer; the three
  runs end within 0.0005 of each other.
- `grouped_mm` does not repeat itself exactly: its second run differs
  from the first from step 2 on, by 0.0015 per step on average at the
  end. The Triton run is 0.0019 from the first run there (largest single
  step 0.009 against 0.005): the same order as that spread.
- The 300 steps take 0.62 of the time. Backward stops at the first
  trained layer here, so this is not the full-model ratio of section 58.

The same run at higher learning rates, where fine-tuning helps less or
hurts (the held-out loss starts at 2.501):

| Learning rate | Held-out loss after 300 steps: `grouped_mm` / again / Triton layer |
| --- | --- |
| 3e-5 | 2.267 / 2.267 / 2.267 |
| 1e-4 | 2.459 / 2.460 / 2.458 |
| 3e-4 | 3.013 / 3.005 / 3.012 |

The two layers also agree when the run goes badly.

Limits: 300 steps, one seed, 6 trained layers, bfloat16 parameters (an
update below half a unit in the last place of a weight is lost, for both
layers alike), one small corpus whose test split serves as both training
and held-out text. The run shows that the two layers train alike over
300 steps, not long-run convergence.

Rerun with the fused backward of section 60 (same settings, learning
rate 3e-5): held-out loss after 300 steps 2.2675 for `grouped_mm`, 2.2674
for its repeat and 2.2680 for the Triton layer, in 40.0 s, 39.1 s and
24.7 s. The result stands for the current code.

[Fine-tuning](triton-finetune.csv) · [Rerun with the fused backward](triton-finetune-fused-backward.csv) ·
[Learning rate 1e-4](triton-finetune-lr1e-4.csv) ·
[Learning rate 3e-4](triton-finetune-lr3e-4.csv)

### A longer run, two seeds, the layer that keeps nothing

1,500 steps (about 4.5 passes over the 330 training batches, so the run
goes from fitting into memorising), learning rate 3e-5, seeds 0 and 1
for the batch order, the current layer with `keep="none"`:

| Seed | Run | Train loss, steps 1–250 | 501–750 | 1,251–1,500 | Held-out loss after 250 / 750 / 1,500 steps | Time |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | `grouped_mm` | 2.176 | 1.703 | 0.955 | 2.2744 / 2.4081 / 2.7843 | 196.0 s |
| 0 | `grouped_mm` again | 2.176 | 1.703 | 0.955 | 2.2743 / 2.4073 / 2.7842 | 195.8 s |
| 0 | Triton, keeps nothing | 2.176 | 1.704 | 0.956 | 2.2747 / 2.4083 / 2.7883 | 122.4 s |
| 1 | `grouped_mm` | 2.162 | 1.695 | 0.941 | 2.2769 / 2.3991 / 2.7572 | 195.3 s |
| 1 | `grouped_mm` again | 2.162 | 1.695 | 0.941 | 2.2764 / 2.3992 / 2.7617 | 195.1 s |
| 1 | Triton, keeps nothing | 2.162 | 1.695 | 0.942 | 2.2769 / 2.3984 / 2.7651 | 121.4 s |

- The windowed training loss agrees to within 0.001 between all
  three runs of a seed, from 2.18 down to 0.94–0.96.
- Held-out loss follows the same path, first down to 2.27 and then up as
  the model memorises: the Triton run is within 0.01 of `grouped_mm` at
  every evaluation where the two `grouped_mm` runs are within 0.005 of
  each other.
- 1,500 steps take 121–122 s against 195–196 s (0.62).

This extends the agreement to a regime where the weights move far from
the start. It is still one model, 6 trained layers and one corpus.

[Seed 0](triton-finetune-long-seed0.csv) · [Seed 1](triton-finetune-long-seed1.csv)

## 60. Store less, recompute more: the step peak falls to 42% for 2–4% of the time

Section 58's layer keeps two activations per layer for backward. The
pre-activations are recomputed in backward anyway, so the SwiGLU output
is free to rebuild from them, and the expert output costs one more
grouped GEMM (the smaller one). `FusedExperts` takes a `keep` argument:

- `both`: section 58's layer.
- `output`: keep only the expert output; no extra GEMM.
- `none`: keep nothing but the layer input, which the model holds anyway;
  backward repeats both forward GEMMs.

All three match the FP64 loop reference as in section 58 (0.5–0.7%
relative L2 on the output and four gradients). Whole Granite training
step, release PyTorch 2.14.0+cu132, 21 paired rounds of 2 steps, ratios
to `grouped_mm`:

| Shape | Layer | Step time (ratio, quartiles) | Step peak (ratio) | Retained by MoE blocks |
| --- | --- | --- | --- | --- |
| 1 × 128 | `grouped_mm` | 216.9 ms, 1.000 (1.000–1.000) | 417 MB (1.000) | 199 MB |
| 1 × 128 | Triton, keeps both | 116.4 ms, 0.540 (0.529–0.548) | 335 MB (0.804) | 78 MB |
| 1 × 128 | Triton, keeps the expert output | 117.1 ms, 0.541 (0.529–0.554) | 311 MB (0.746) | 54 MB |
| 1 × 128 | Triton, keeps nothing | 120.4 ms, 0.561 (0.538–0.581) | 288 MB (0.690) | 6 MB |
| 1 × 512 | `grouped_mm` | 218.7 ms, 1.000 (1.000–1.000) | 1,329 MB (1.000) | 796 MB |
| 1 × 512 | Triton, keeps both | 116.2 ms, 0.536 (0.524–0.539) | 847 MB (0.637) | 314 MB |
| 1 × 512 | Triton, keeps the expert output | 117.4 ms, 0.536 (0.526–0.546) | 751 MB (0.565) | 218 MB |
| 1 × 512 | Triton, keeps nothing | 119.6 ms, 0.549 (0.539–0.556) | 559 MB (0.421) | 26 MB |
| 2 × 512 | `grouped_mm` | 236.0 ms, 1.000 (1.000–1.000) | 2,657 MB (1.000) | 1,591 MB |
| 2 × 512 | Triton, keeps both | 158.6 ms, 0.673 (0.665–0.684) | 1,693 MB (0.637) | 627 MB |
| 2 × 512 | Triton, keeps the expert output | 160.9 ms, 0.685 (0.672–0.695) | 1,501 MB (0.565) | 435 MB |
| 2 × 512 | Triton, keeps nothing | 164.8 ms, 0.701 (0.691–0.713) | 1,117 MB (0.420) | 51 MB |
| 1 × 1,024 | `grouped_mm` | 238.1 ms, 1.000 (1.000–1.000) | 2,657 MB (1.000) | 1,591 MB |
| 1 × 1,024 | Triton, keeps both | 161.8 ms, 0.681 (0.670–0.687) | 1,693 MB (0.637) | 627 MB |
| 1 × 1,024 | Triton, keeps the expert output | 163.5 ms, 0.689 (0.679–0.696) | 1,501 MB (0.565) | 435 MB |
| 1 × 1,024 | Triton, keeps nothing | 167.4 ms, 0.704 (0.697–0.711) | 1,117 MB (0.421) | 51 MB |

- Keeping nothing lowers the step peak to 0.420–0.421 of `grouped_mm`'s
  at 512 tokens and above (0.637 with both kept) and costs 2–4% of the
  step: 0.549–0.704 of `grouped_mm`'s time against 0.536–0.681.
- Keeping only the expert output is in between at no measurable cost in
  time (0.565 of the peak, time within 0.012 of the default).
- With nothing kept the MoE blocks retain 51 MB at 1,024 tokens against
  1,591 MB: what is left of a step's memory is attention, the residual
  stream and the logits.
- Loss and probe gradients are the same for the three modes to the
  digits shown in the CSV (gradient distances to `grouped_mm` within
  0.008 of each other), as they should be: the recomputed values are the
  same kernel on the same inputs.

Capacity computed from the 2 × 512 peaks (model and gradients are
5,108 MB; the peak is linear in the batch in every measured row):

| Layer | Step peak per 512-token sequence | Sequences in 8 GiB | Sequences in 10 GiB |
| --- | --- | --- | --- |
| `grouped_mm` | 1,329 MB | 2 | 3 |
| Triton, keeps both | 847 MB | 3 | 6 |
| Triton, keeps the expert output | 751 MB | 4 | 6 |
| Triton, keeps nothing | 559 MB | 5 | 9 |

The keep-nothing layer run alone at those sizes (5 rounds; `grouped_mm`
ran out of memory at 3 × 512 on this card in section 58):

| Shape | Step | Step peak | Model, gradients and peak |
| --- | --- | --- | --- |
| 4 × 512 | 256.4 ms | 2,234 MB | 7.17 GiB |
| 5 × 512 | 342.5 ms | 2,793 MB | 7.72 GiB |
| 6 × 512 | 427.6 ms | 3,351 MB | 8.26 GiB |
| 7 × 512 | 569.5 ms | 3,911 MB | 8.81 GiB |
| 8 × 512 | 697.1 ms | 4,469 MB | 9.35 GiB |
| 9 × 512 | 985.5 ms | 5,027 MB | 9.90 GiB |

- The measured peaks follow the arithmetic (559 MB per sequence), and all
  nine sequences complete on a 10 GB card that other processes share
  (about 0.9 GB in use).
- Time per sequence is 64–71 ms up to 6 sequences and rises to 81–110 ms
  from 7 to 9, where the card is full; the last rows show that the step
  fits, not a clean speed.

Limits: as in section 58 (one model, no long training run, SM86 only,
`grouped_mm` as the only baseline that runs here). The budget table is
arithmetic on measured peaks.
Recomputation in backward is a known trade (checkpointing, and SonicMoE
describes a related one); the contribution is the measurement on a GPU
class without a shipped fused path.

[Storage modes](triton-train-keep.csv) · [Keep nothing, alone](triton-train-keep-alone.csv)

### The control that matters: `grouped_mm` under gradient checkpointing

Storing nothing and recomputing is what `torch.utils.checkpoint` does for
any module. Wrapping transformers' `grouped_mm_experts_forward` in it
(non-reentrant, experts only) is a one-line change that needs no new
kernel, so it is the baseline the memory result has to be judged against.
Same benchmark, 21 paired rounds:

| Shape | Layer | Step time (ratio, quartiles) | Step peak (ratio) | Retained by MoE blocks |
| --- | --- | --- | --- | --- |
| 1 × 128 | `grouped_mm` | 219.3 ms, 1.000 (1.000–1.000) | 417 MB (1.000) | 199 MB |
| 1 × 128 | `grouped_mm` under `torch.utils.checkpoint` | 279.9 ms, 1.289 (1.251–1.302) | 288 MB (0.690) | 6 MB |
| 1 × 128 | Triton, keeps nothing | 123.6 ms, 0.563 (0.551–0.579) | 288 MB (0.690) | 6 MB |
| 1 × 512 | `grouped_mm` | 223.3 ms, 1.000 (1.000–1.000) | 1,329 MB (1.000) | 796 MB |
| 1 × 512 | `grouped_mm` under `torch.utils.checkpoint` | 284.7 ms, 1.275 (1.248–1.292) | 558 MB (0.420) | 25 MB |
| 1 × 512 | Triton, keeps nothing | 122.6 ms, 0.548 (0.542–0.555) | 559 MB (0.421) | 26 MB |
| 2 × 512 | `grouped_mm` | 237.2 ms, 1.000 (1.000–1.000) | 2,657 MB (1.000) | 1,591 MB |
| 2 × 512 | `grouped_mm` under `torch.utils.checkpoint` | 300.6 ms, 1.257 (1.227–1.294) | 1,117 MB (0.420) | 51 MB |
| 2 × 512 | Triton, keeps nothing | 168.0 ms, 0.709 (0.694–0.717) | 1,117 MB (0.420) | 51 MB |

- The memory saving is not specific to the Triton layer. Checkpointed
  `grouped_mm` reaches the same step peak to within 1 MB (0.420 of plain
  `grouped_mm` at 512 tokens and above) and the same capacity.
- What differs is the price. Checkpointing `grouped_mm` makes a step
  26–29% slower than plain `grouped_mm`; the Triton layer at the same
  peak is 29–45% faster than plain `grouped_mm`, which is
  0.43–0.56 of the checkpointed step's time.
- So the claim of sections 58 and 60 has to be read as time at equal
  memory: on this GPU the low-memory training step costs 1.26–1.29 of
  the default step with stock PyTorch and 0.55–0.71 with the Triton
  layer. The capacity table above holds for both.
- The checkpointed path reproduces plain `grouped_mm`'s loss exactly and
  its probe gradients to within 0–3% (its recomputed forward is not
  bitwise the first one: the unstable sort and the grouped kernels do
  not repeat exactly).

[With checkpointed `grouped_mm`](triton-train-checkpointed.csv)

### How much of the training speed is only the GEMM kernels?

As in section 56, a control keeps transformers' grouped path line for
line (sort, `histc`, gather, autograd SwiGLU, bfloat16 weighted rows,
inverse gather, sum) and replaces only `torch` `grouped_mm` by a Triton
grouped linear with its own backward (`TritonGroupedLinear`: the forward
GEMM, the same kernel for the input gradient and `grouped_weight_grad`
for the weight gradient). 21 paired rounds:

| Shape | Layer | Step time (ratio, quartiles) | Step peak (ratio) | Retained by MoE blocks |
| --- | --- | --- | --- | --- |
| 1 × 128 | `grouped_mm` | 219.8 ms, 1.000 (1.000–1.000) | 417 MB (1.000) | 199 MB |
| 1 × 128 | Triton GEMM only | 125.8 ms, 0.579 (0.563–0.584) | 417 MB (1.000) | 199 MB |
| 1 × 128 | Triton fused, keeps both | 119.2 ms, 0.547 (0.535–0.562) | 335 MB (0.804) | 78 MB |
| 1 × 128 | Triton fused, keeps nothing | 122.1 ms, 0.560 (0.549–0.564) | 288 MB (0.690) | 6 MB |
| 1 × 512 | `grouped_mm` | 223.3 ms, 1.000 (1.000–1.000) | 1,329 MB (1.000) | 796 MB |
| 1 × 512 | Triton GEMM only | 127.5 ms, 0.568 (0.562–0.580) | 1,329 MB (1.000) | 796 MB |
| 1 × 512 | Triton fused, keeps both | 118.6 ms, 0.534 (0.525–0.542) | 847 MB (0.637) | 314 MB |
| 1 × 512 | Triton fused, keeps nothing | 122.2 ms, 0.546 (0.536–0.556) | 559 MB (0.421) | 26 MB |
| 2 × 512 | `grouped_mm` | 239.6 ms, 1.000 (1.000–1.000) | 2,657 MB (1.000) | 1,591 MB |
| 2 × 512 | Triton GEMM only | 165.7 ms, 0.691 (0.682–0.703) | 2,657 MB (1.000) | 1,591 MB |
| 2 × 512 | Triton fused, keeps both | 161.6 ms, 0.675 (0.665–0.680) | 1,693 MB (0.637) | 627 MB |
| 2 × 512 | Triton fused, keeps nothing | 167.8 ms, 0.703 (0.693–0.710) | 1,117 MB (0.420) | 51 MB |

- Nearly all of the speed is the GEMM kernels. The GEMM-only control
  already takes 0.568–0.691 of `grouped_mm`'s step; the fused layer is
  0.93–0.97 of the control's time, so fusion and sort-free routing add
  3–7% in a training step (9–18% in a forward, section 56; the
  backward's SwiGLU derivative and scatter are still stock ops).
- The speed-up over transformers is therefore mostly a statement about
  PyTorch's `grouped_mm` on SM86, forward and backward, not about routing.
- What the fused layer adds is memory at no cost in time: the control
  keeps exactly `grouped_mm`'s peak (ratio 1.000), while the fused layer
  that keeps nothing runs in 0.96–1.01 of the control's time at
  0.420–0.690 of its peak.
- Both controls together bound the claim: against a stock low-memory
  step (checkpointed `grouped_mm`) the layer is 0.43–0.56 of the time;
  against an equally fast step (GEMM-only) it is 0.42 of the peak at
  512 tokens and above.

[Training step, GEMM-only split](triton-train-split.csv)

### Current kernels: 128 × 128 weight-gradient tiles

Section 63 changed the weight-gradient kernel's output tiles to
128 × 128. The same whole-model benchmark with that change, which is the
state of the code, 21 paired rounds:

| Shape | Layer | Step time (ratio, quartiles) | Step peak (ratio) | Retained by MoE blocks |
| --- | --- | --- | --- | --- |
| 1 × 128 | `grouped_mm` | 220.1 ms, 1.000 (1.000–1.000) | 417 MB (1.000) | 199 MB |
| 1 × 128 | Triton GEMM only | 126.0 ms, 0.580 (0.562–0.585) | 417 MB (1.000) | 199 MB |
| 1 × 128 | Triton fused, keeps both | 109.6 ms, 0.504 (0.491–0.516) | 335 MB (0.804) | 78 MB |
| 1 × 128 | Triton fused, keeps nothing | 112.6 ms, 0.519 (0.506–0.532) | 288 MB (0.690) | 6 MB |
| 1 × 512 | `grouped_mm` | 222.6 ms, 1.000 (1.000–1.000) | 1,329 MB (1.000) | 796 MB |
| 1 × 512 | Triton GEMM only | 126.4 ms, 0.571 (0.562–0.579) | 1,329 MB (1.000) | 796 MB |
| 1 × 512 | Triton fused, keeps both | 109.3 ms, 0.490 (0.482–0.498) | 847 MB (0.637) | 314 MB |
| 1 × 512 | Triton fused, keeps nothing | 111.6 ms, 0.501 (0.498–0.510) | 559 MB (0.421) | 26 MB |
| 2 × 512 | `grouped_mm` | 237.6 ms, 1.000 (1.000–1.000) | 2,657 MB (1.000) | 1,591 MB |
| 2 × 512 | Triton GEMM only | 159.0 ms, 0.670 (0.661–0.679) | 2,657 MB (1.000) | 1,591 MB |
| 2 × 512 | Triton fused, keeps both | 142.7 ms, 0.602 (0.593–0.613) | 1,693 MB (0.637) | 627 MB |
| 2 × 512 | Triton fused, keeps nothing | 147.7 ms, 0.619 (0.610–0.629) | 1,117 MB (0.420) | 51 MB |
| 1 × 1,024 | `grouped_mm` | 239.8 ms, 1.000 (1.000–1.000) | 2,657 MB (1.000) | 1,591 MB |
| 1 × 1,024 | Triton GEMM only | 161.5 ms, 0.673 (0.666–0.680) | 2,657 MB (1.000) | 1,591 MB |
| 1 × 1,024 | Triton fused, keeps both | 144.8 ms, 0.605 (0.600–0.613) | 1,693 MB (0.637) | 627 MB |
| 1 × 1,024 | Triton fused, keeps nothing | 149.6 ms, 0.625 (0.620–0.631) | 1,117 MB (0.421) | 51 MB |

- A Granite training step is 0.490–0.605 of `grouped_mm`'s with both
  activations kept, 0.501–0.625 with nothing kept (at 0.42 of the peak
  from 512 tokens up) and 0.571–0.673 for the GEMM-only control, which
  uses the same weight-gradient kernel.
- These are the figures to quote for the layer as committed; the earlier
  tables of sections 58–62 document the steps that led here.

[Training step, current kernels](triton-train-tiles128.csv)

### The whole time–memory frontier of the layer

Section 63 adds a fourth mode, `projected`: store the gate/up
pre-activations and the expert output, so backward repeats no GEMM. All
four modes and both controls in one run, current kernels, 21 paired
rounds:

| Shape | Layer | Step time (ratio, quartiles) | Step peak (ratio) | Retained by MoE blocks |
| --- | --- | --- | --- | --- |
| 1 × 128 | `grouped_mm` | 224.4 ms, 1.000 (1.000–1.000) | 417 MB (1.000) | 199 MB |
| 1 × 128 | Triton GEMM only | 127.0 ms, 0.576 (0.550–0.588) | 417 MB (1.000) | 199 MB |
| 1 × 128 | Triton fused, keeps pre-activations and output | 112.3 ms, 0.499 (0.489–0.511) | 359 MB (0.861) | 102 MB |
| 1 × 128 | Triton fused, keeps SwiGLU output and output | 114.1 ms, 0.511 (0.495–0.529) | 335 MB (0.804) | 78 MB |
| 1 × 128 | Triton fused, keeps output | 114.4 ms, 0.511 (0.494–0.525) | 311 MB (0.746) | 54 MB |
| 1 × 128 | Triton fused, keeps nothing | 115.0 ms, 0.517 (0.502–0.529) | 288 MB (0.690) | 6 MB |
| 1 × 512 | `grouped_mm` | 227.3 ms, 1.000 (1.000–1.000) | 1,329 MB (1.000) | 796 MB |
| 1 × 512 | Triton GEMM only | 127.2 ms, 0.562 (0.553–0.576) | 1,329 MB (1.000) | 796 MB |
| 1 × 512 | Triton fused, keeps pre-activations and output | 110.2 ms, 0.486 (0.481–0.495) | 943 MB (0.710) | 410 MB |
| 1 × 512 | Triton fused, keeps SwiGLU output and output | 109.5 ms, 0.484 (0.477–0.491) | 847 MB (0.637) | 314 MB |
| 1 × 512 | Triton fused, keeps output | 110.6 ms, 0.491 (0.483–0.497) | 751 MB (0.565) | 218 MB |
| 1 × 512 | Triton fused, keeps nothing | 112.9 ms, 0.499 (0.492–0.506) | 559 MB (0.421) | 26 MB |
| 2 × 512 | `grouped_mm` | 244.7 ms, 1.000 (1.000–1.000) | 2,657 MB (1.000) | 1,591 MB |
| 2 × 512 | Triton GEMM only | 165.2 ms, 0.668 (0.656–0.681) | 2,657 MB (1.000) | 1,591 MB |
| 2 × 512 | Triton fused, keeps pre-activations and output | 140.2 ms, 0.573 (0.559–0.582) | 1,885 MB (0.710) | 819 MB |
| 2 × 512 | Triton fused, keeps SwiGLU output and output | 149.5 ms, 0.601 (0.586–0.611) | 1,693 MB (0.637) | 627 MB |
| 2 × 512 | Triton fused, keeps output | 151.4 ms, 0.607 (0.583–0.622) | 1,501 MB (0.565) | 435 MB |
| 2 × 512 | Triton fused, keeps nothing | 155.1 ms, 0.616 (0.597–0.636) | 1,117 MB (0.420) | 51 MB |
| 1 × 1,024 | `grouped_mm` | 260.4 ms, 1.000 (1.000–1.000) | 2,657 MB (1.000) | 1,591 MB |
| 1 × 1,024 | Triton GEMM only | 169.5 ms, 0.655 (0.643–0.661) | 2,657 MB (1.000) | 1,591 MB |
| 1 × 1,024 | Triton fused, keeps pre-activations and output | 145.9 ms, 0.563 (0.552–0.568) | 1,885 MB (0.710) | 819 MB |
| 1 × 1,024 | Triton fused, keeps SwiGLU output and output | 152.2 ms, 0.584 (0.580–0.593) | 1,693 MB (0.637) | 627 MB |
| 1 × 1,024 | Triton fused, keeps output | 154.1 ms, 0.593 (0.583–0.597) | 1,501 MB (0.565) | 435 MB |
| 1 × 1,024 | Triton fused, keeps nothing | 158.1 ms, 0.607 (0.599–0.613) | 1,117 MB (0.421) | 51 MB |

- On Granite the four modes span 0.42 to 0.71 of `grouped_mm`'s step peak
  (from 512 tokens up) within 2–11% of each other's time: 0.486–0.573 of
  `grouped_mm`'s step when the pre-activations are stored, 0.499–0.616
  when nothing is. Recomputation costs 2–3% up to 512 tokens and 8–11%
  at 1,024, so keeping nothing is a reasonable default for this geometry.
- Every mode is faster than the GEMM-only control (0.562–0.668) and below
  its peak.
- Loss and peaks repeat the earlier tables to the digit; this run
  supersedes their times.

[Training step, all modes](triton-train-frontier.csv)

## 61. One grouped GEMM call on SM86: where the speed of sections 56–60 comes from

Sections 56 and 60 found that most of the speed-up over transformers is
the grouped GEMM itself. `bench_grouped_mm_kernel.py` times one call with
Granite's first projection shape (32 experts, 1,024 → 1,024, bfloat16) on
a real Granite route cut to 1–2,048 tokens:

- `torch.nn.functional.grouped_mm`;
- a Python loop of `torch.mm` over the experts (transformers' fallback);
- padded `bmm`, the stock one-call alternative: scatter every expert's
  rows into an (experts, largest group, hidden) tensor, one `torch.bmm`,
  gather back;
- the Triton kernel.

Then forward plus the backward that yields the input and the weight
gradient (autograd for the stock paths; forward GEMM, input-gradient GEMM
and `grouped_weight_grad` for Triton). Release PyTorch 2.14.0+cu132, 31
paired rounds of 20 calls, ratios to `grouped_mm` with quartiles.

Forward:

| Tokens (rows, largest group) | `grouped_mm` | Loop of `torch.mm` | Padded `bmm` | Triton |
| --- | --- | --- | --- | --- |
| 1 (8, 1) | 242 µs | 212 µs, 0.878 (0.840–0.898) | 417 µs, 1.712 (1.629–1.770) | 85 µs, 0.347 (0.329–0.366) |
| 16 (128, 9) | 760 µs | 1,031 µs, 1.358 (1.328–1.391) | 410 µs, 0.543 (0.523–0.563) | 135 µs, 0.178 (0.171–0.184) |
| 128 (1,024, 87) | 822 µs | 1,118 µs, 1.372 (1.329–1.405) | 414 µs, 0.495 (0.484–0.521) | 144 µs, 0.175 (0.170–0.182) |
| 512 (4,096, 352) | 750 µs | 980 µs, 1.307 (1.278–1.339) | 688 µs, 0.912 (0.894–0.934) | 247 µs, 0.331 (0.324–0.336) |
| 2,048 (16,384, 1,335) | 1,161 µs | 1,083 µs, 0.928 (0.908–0.967) | 2,199 µs, 1.919 (1.835–1.957) | 762 µs, 0.656 (0.645–0.669) |

Forward and backward:

| Tokens (rows, largest group) | `grouped_mm` | Padded `bmm` | Triton |
| --- | --- | --- | --- |
| 1 (8, 1) | 1,130 µs | 1,014 µs, 0.893 (0.863–0.934) | 276 µs, 0.244 (0.238–0.251) |
| 16 (128, 9) | 2,280 µs | 940 µs, 0.411 (0.399–0.445) | 391 µs, 0.171 (0.165–0.177) |
| 128 (1,024, 87) | 2,446 µs | 1,097 µs, 0.452 (0.433–0.464) | 452 µs, 0.185 (0.177–0.190) |
| 512 (4,096, 352) | 2,271 µs | 1,746 µs, 0.774 (0.748–0.788) | 834 µs, 0.368 (0.355–0.376) |
| 2,048 (16,384, 1,335) | 3,408 µs | 5,851 µs, 1.732 (1.685–1.743) | 2,769 µs, 0.818 (0.801–0.824) |

- `grouped_mm` costs 0.75–0.82 ms per call from 128 to 4,096 rows,
  independent of the work, and its output equals the loop of `torch.mm`
  bit for bit in every case. PyTorch's source confirms why (checked in
  the fork's tree, `aten/src/ATen/native/cuda/GroupedBlas.cpp` at
  be6edbd): `select_grouped_mm_kernel` takes the CUTLASS kernel only on
  SM90 and SM100 (and cuBLASLt on its own supported architectures);
  everything else goes to `_grouped_mm_fallback`, which copies the
  offsets to the host (a sync) and calls `mm_out` per group.
- The Triton kernel is one launch: 2.8–5.7 times faster up to 4,096
  rows and 1.5 times at 16,384 rows, where the arithmetic starts to
  dominate. Forward plus backward: 4.1–5.8 times up to 1,024 rows, 2.7
  times at 4,096, 1.2 times at 16,384.
- Padded `bmm` shows that stock PyTorch can do better than `grouped_mm`
  here without a new kernel: about 2 times faster at 128 and 1,024 rows.
  It loses again as the route skews: at 16,384 rows the largest group is
  1,335 rows against a mean of 512, so it multiplies 2.6 times the rows
  and is 1.9 times slower than `grouped_mm`. The Triton kernel is 2.8–3.0
  times faster than padded `bmm` at every size above one token.
- A Granite forward makes 48 such calls and a training step 48 forward
  and 96 backward products: at 512 tokens that is about 36 ms of the
  69 ms forward of section 56. This is the gap the GEMM-only controls
  measured.
- So the large numbers of sections 56–60 are specific to GPUs where
  `grouped_mm` has no fused kernel and to batches of a few thousand rows
  or fewer. They say nothing about SM90+, and they shrink as the batch
  grows (0.66 of a call at 16,384 rows).

Limits: one shape, one route, synthetic weights and activations; the
autograd loop of `torch.mm` (6–7 times slower than `grouped_mm`) is in
the CSV only; padded `bmm` was not run as an experts implementation in
the whole model. Triton's and padded `bmm`'s outputs differ from the loop
by at most 0.03 (bfloat16, different accumulation order).

[Grouped GEMM call](grouped-mm-kernel.csv)

### Fusing the rest of the backward

The backward measured so far used stock ops for three steps: the SwiGLU
derivative (several elementwise passes and a `cat`), the expert-output
gradient (a broadcast product and an indexed store) and the probability
gradient (a gather and a `bmm`). A stage profile put them at 30–40% of a
layer's backward. Three kernels replace them: `combine_backward` (one
program per token: writes the weighted gradient rows and the dot products
for the probability gradient), `swiglu_backward` (one elementwise pass on
the recomputed pre-activations) and `swiglu_from_projected` (the SwiGLU
output when it was not kept). Intermediates are FP32 inside the kernels.
The FP64 check still holds, slightly tighter (0.5–0.6% on all five
quantities for every mode). Same benchmark as above, 21 paired rounds:

| Shape | Layer | Step time (ratio, quartiles) | Step peak (ratio) | Retained by MoE blocks |
| --- | --- | --- | --- | --- |
| 1 × 128 | `grouped_mm` | 219.3 ms, 1.000 (1.000–1.000) | 417 MB (1.000) | 199 MB |
| 1 × 128 | Triton GEMM only | 126.7 ms, 0.579 (0.567–0.594) | 417 MB (1.000) | 199 MB |
| 1 × 128 | Triton fused, keeps both | 111.6 ms, 0.509 (0.502–0.518) | 335 MB (0.804) | 78 MB |
| 1 × 128 | Triton fused, keeps nothing | 115.0 ms, 0.523 (0.510–0.529) | 288 MB (0.690) | 6 MB |
| 1 × 512 | `grouped_mm` | 221.9 ms, 1.000 (1.000–1.000) | 1,329 MB (1.000) | 796 MB |
| 1 × 512 | Triton GEMM only | 126.2 ms, 0.570 (0.561–0.584) | 1,329 MB (1.000) | 796 MB |
| 1 × 512 | Triton fused, keeps both | 111.7 ms, 0.505 (0.496–0.508) | 847 MB (0.637) | 314 MB |
| 1 × 512 | Triton fused, keeps nothing | 114.7 ms, 0.520 (0.512–0.527) | 559 MB (0.421) | 26 MB |
| 2 × 512 | `grouped_mm` | 239.7 ms, 1.000 (1.000–1.000) | 2,657 MB (1.000) | 1,591 MB |
| 2 × 512 | Triton GEMM only | 165.3 ms, 0.690 (0.684–0.699) | 2,657 MB (1.000) | 1,591 MB |
| 2 × 512 | Triton fused, keeps both | 149.6 ms, 0.624 (0.617–0.632) | 1,693 MB (0.637) | 627 MB |
| 2 × 512 | Triton fused, keeps nothing | 154.5 ms, 0.645 (0.640–0.651) | 1,117 MB (0.420) | 51 MB |
| 1 × 1,024 | `grouped_mm` | 238.3 ms, 1.000 (1.000–1.000) | 2,657 MB (1.000) | 1,591 MB |
| 1 × 1,024 | Triton GEMM only | 167.1 ms, 0.704 (0.693–0.708) | 2,657 MB (1.000) | 1,591 MB |
| 1 × 1,024 | Triton fused, keeps both | 151.8 ms, 0.638 (0.628–0.642) | 1,693 MB (0.637) | 627 MB |
| 1 × 1,024 | Triton fused, keeps nothing | 157.2 ms, 0.659 (0.649–0.663) | 1,117 MB (0.421) | 51 MB |

- A step is now 0.505–0.638 of `grouped_mm`'s with both activations kept
  (0.525–0.682 before) and 0.520–0.659 with nothing kept (0.546–0.704).
- Against the GEMM-only control the fused layer is 0.88–0.91 of the
  time (0.93–0.97 before), and keeping nothing still beats the control:
  0.91–0.94 of its time at 0.42 of its peak from 512 tokens up. So
  with the backward fused, fusion is worth 9–12% of a training step on
  top of the GEMM kernels, close to its share of a forward (section 56).
- Peaks, retained bytes, losses and probe gradients are unchanged to the
  digits shown: the new kernels only replace transient work.
- The tables of section 58 and of the earlier parts of this section were
  measured with the stock-op backward; this table supersedes their times.

[Training step, fused backward](triton-train-fused-backward.csv)

## 62. The best stock alternative at model level: padded `bmm`

Section 61 showed that padding every expert to the largest group and
calling `torch.bmm` beats `grouped_mm` on SM86 for small batches with no
new kernel. Here it runs as an experts implementation in the whole model
(`padded_bmm_experts_forward`: transformers' sort, weighting, inverse
gather and sum; two `bmm` calls on the padded tensor; one host sync for
the largest group size). If it were as fast as the Triton layer, the
kernels of sections 56–60 would not be needed on this GPU.

Forward, release PyTorch 2.14.0+cu132, 31 paired rounds, ratios to
`grouped_mm`:

| Shape | `grouped_mm` | Padded `bmm` | Triton GEMM only | Triton fused layer |
| --- | --- | --- | --- | --- |
| 1 × 128 | 69.8 ms | 0.593 (0.587–0.602) | 0.538 (0.530–0.545) | 0.490 (0.481–0.494) |
| 1 × 512 | 67.5 ms | 0.671 (0.655–0.678) | 0.582 (0.567–0.592) | 0.526 (0.505–0.532) |
| 1 × 2,048 | 92.9 ms | 1.406 (1.395–1.409) | 0.825 (0.815–0.827) | 0.679 (0.673–0.683) |
| 8 × 512 | 149.8 ms | 1.546 (1.541–1.549) | 0.894 (0.890–0.896) | 0.742 (0.739–0.744) |
| 4 × 2,048 | 278.1 ms | 1.649 (1.647–1.650) | 0.964 (0.962–0.965) | 0.820 (0.819–0.821) |

Training step, 21 paired rounds (the fused backward of section 60):

| Shape | Layer | Step time (ratio, quartiles) | Step peak (ratio) | Retained by MoE blocks |
| --- | --- | --- | --- | --- |
| 1 × 128 | `grouped_mm` | 213.4 ms, 1.000 (1.000–1.000) | 417 MB (1.000) | 199 MB |
| 1 × 128 | Padded `bmm` | 128.3 ms, 0.601 (0.587–0.607) | 702 MB (1.681) | 484 MB |
| 1 × 128 | Triton GEMM only | 125.5 ms, 0.586 (0.571–0.591) | 417 MB (1.000) | 199 MB |
| 1 × 128 | Triton fused, keeps nothing | 114.5 ms, 0.536 (0.521–0.539) | 288 MB (0.690) | 6 MB |
| 1 × 512 | `grouped_mm` | 220.6 ms, 1.000 (1.000–1.000) | 1,329 MB (1.000) | 796 MB |
| 1 × 512 | Padded `bmm` | 164.8 ms, 0.747 (0.730–0.760) | 2,466 MB (1.856) | 1,926 MB |
| 1 × 512 | Triton GEMM only | 127.8 ms, 0.579 (0.570–0.590) | 1,329 MB (1.000) | 796 MB |
| 1 × 512 | Triton fused, keeps nothing | 113.7 ms, 0.517 (0.504–0.521) | 559 MB (0.421) | 26 MB |

- Up to 512 tokens padded `bmm` closes most of the gap in a forward:
  0.593–0.671 of `grouped_mm` against 0.538–0.582 for the Triton GEMM
  alone and 0.490–0.526 for the fused layer. So 70–80% of the forward
  gain at these sizes is available in stock PyTorch today.
- It does not scale. From 2,048 tokens it is 1.41–1.65 times slower than
  `grouped_mm` (the route skews, so the padded tensor holds 2–3 times the
  real rows) while the Triton paths stay ahead.
- In training it is 0.601–0.747 of `grouped_mm`'s time but needs 1.68–1.86
  times its step peak, because autograd keeps the padded activations; it
  ran out of memory at 2 × 512, where `grouped_mm` still fits. The fused
  layer is 0.517–0.536 of the time at 0.42–0.69 of the peak.
- This narrows what the Triton kernels are for: on SM86 they are needed
  for prefill beyond about a thousand tokens and for training; for short
  prefill a stock padded path gets within 10–15% of the GEMM-only kernel.

Limits: one model and route distribution (padding cost depends on skew);
the padded path was written for this comparison and not tuned (for
example, it could cap the padded width and loop over the overflow).

[Forward](triton-model-padded.csv) · [Training step](triton-train-padded.csv)

## 63. One layer on real Granite and Qwen weights: is the training result specific to Granite?

Sections 56–62 run one model. `bench_triton_layer_train.py` runs a
training step of a single experts layer on dumped real weights, inputs
and routes: 6 Granite layers (32 experts, hidden 1,024, intermediate 512)
and 4 batches of Qwen layer 19 (256 experts, hidden 2,048, intermediate
512), top-8, cut to 512 and 2,048 tokens. The loss is the sum of the
output times a fixed random tensor; the input, both weights and the
probabilities get gradients. `grouped_mm` is transformers' own function
called on a shim module. Release PyTorch 2.14.0+cu132, 21 paired rounds of
5 steps; the step peak is above inputs, weights, gradients and output.
The weight-gradient kernel uses 128 × 128 output tiles from here on (a
sweep found them 10–25% faster than 64 × 64 on Granite shapes and up to
35% on Qwen's).

| Case | Method | Step time | Ratio to `grouped_mm` | Step peak (ratio) |
| --- | --- | --- | --- | --- |
| Granite, 512 tokens | `grouped_mm` | 5.75–8.15 ms | 1 | 23 MB (1) |
|  | padded `bmm` | 4.25–5.27 ms | 0.657–0.824 | 83–92 MB (3.603–3.969) |
|  | Triton GEMM only | 2.13–2.99 ms | 0.351–0.371 | 23 MB (0.999–0.999) |
|  | Triton fused, keeps both | 1.50–1.83 ms | 0.227–0.265 | 29 MB (1.258–1.258) |
|  | Triton fused, keeps nothing | 1.61–1.95 ms | 0.246–0.281 | 17 MB (0.738–0.738) |
| Granite, 2,048 tokens | `grouped_mm` | 7.73–8.05 ms | 1 | 124 MB (1) |
|  | padded `bmm` | 11.31–14.49 ms | 1.402–1.870 | 274–432 MB (2.205–3.479) |
|  | Triton GEMM only | 5.64–5.74 ms | 0.697–0.734 | 124 MB (1.000–1.000) |
|  | Triton fused, keeps both | 4.51–4.64 ms | 0.560–0.591 | 116 MB (0.934–0.934) |
|  | Triton fused, keeps nothing | 4.94–5.10 ms | 0.616–0.651 | 68 MB (0.548–0.548) |
| Qwen, 512 tokens | `grouped_mm` | 22.46–26.79 ms | 1 | 38 MB (1) |
|  | Triton GEMM only | 8.06–8.34 ms | 0.312–0.355 | 38 MB (0.999–0.999) |
|  | Triton fused, keeps both | 9.08–9.47 ms | 0.356–0.404 | 46 MB (1.209–1.209) |
|  | Triton fused, keeps nothing | 9.70–10.12 ms | 0.380–0.430 | 26 MB (0.684–0.684) |
| Qwen, 2,048 tokens | `grouped_mm` | 30.05–33.31 ms | 1 | 152 MB (1) |
|  | Triton GEMM only | 15.05–15.08 ms | 0.453–0.505 | 152 MB (0.999–0.999) |
|  | Triton fused, keeps both | 15.09–15.25 ms | 0.460–0.499 | 184 MB (1.209–1.209) |
|  | Triton fused, keeps nothing | 16.24–16.42 ms | 0.493–0.543 | 104 MB (0.684–0.684) |

- The direction holds on a second geometry. On Qwen, where 256 experts
  make `grouped_mm`'s per-expert loop most expensive, the GEMM-only swap
  takes 0.312–0.355 of the step at 512 tokens and 0.453–0.505 at 2,048;
  on Granite 0.351–0.371 and 0.697–0.734.
- Fusion on top of the GEMM is not uniform. On Granite the fused layer is
  20–30% faster than the GEMM-only control. On Qwen it is level at 2,048
  tokens and 13% slower at 512. The fused layer recomputes the
  pre-activations in backward with one more first-projection GEMM, and on
  Qwen that GEMM costs about 1.3 ms at 4,096 rows (256 experts, 2,048
  inputs), more than the stock ops it lets the layer drop. A mode that
  stores the pre-activations would avoid it at the memory cost the
  GEMM-only control pays.
- At the level of one layer, keeping both activations does not lower the
  peak (0.934 on Granite at 2,048 tokens, 1.21–1.26 elsewhere): the
  backward's transients are as large as what `grouped_mm` retains. The
  model-level saving of section 58 comes from what stays allocated across
  24 layers. Keeping nothing lowers the layer peak to 0.548–0.738.
- Padded `bmm` on Granite: 0.657–0.824 at 512 tokens, 1.40–1.87 at 2,048,
  at 2.2–4.0 times the peak. It was not run on Qwen (256 padded groups of
  2,048-wide rows with gradients did not fit beside the weights).
- Outputs and all four gradients agree with `grouped_mm`'s to 0.04–1.1%
  relative L2 in every case.

Limits: one layer in isolation, so no whole-model figure for Qwen. Two
earlier runs were discarded: one kept every method's gradients on the GPU
and paged; the other used the 64 × 64 weight-gradient tiles. The
whole-model tables of sections 58–62 were measured with the 64 × 64
tiles and are not rerun.

[Granite layers](triton-layer-train.csv) · [Qwen layer 19](triton-layer-train-qwen.csv)

### Storing the pre-activations instead of recomputing them

The Qwen result above says the recomputed first GEMM is what holds the
fused layer back there. `keep="projected"` stores the gate/up
pre-activations (rows × 2 × intermediate) and the expert output; the
forward then runs the first GEMM unfused and one SwiGLU kernel, and
backward repeats no GEMM. It passes the FP64 check like the other modes.
Same layer benchmark, ratios to `grouped_mm`:

| Case | Triton GEMM only | Fused, recomputes pre-activations | Fused, stores pre-activations (step time; peak ratio) |
| --- | --- | --- | --- |
| Granite, 512 tokens | 0.363–0.376 | 0.254–0.261 | 0.235–0.242 (1.37–1.43 ms; 1.432–1.432) |
| Granite, 2,048 tokens | 0.703–0.743 | 0.565–0.593 | 0.500–0.529 (4.00–4.14 ms; 1.063–1.063) |
| Qwen, 512 tokens | 0.312–0.348 | 0.352–0.389 | 0.271–0.301 (7.04–7.24 ms; 1.314–1.314) |
| Qwen, 2,048 tokens | 0.467–0.482 | 0.467–0.486 | 0.375–0.388 (12.08–12.18 ms; 1.314–1.314) |

- With the pre-activations stored the fused layer is the fastest path on
  both geometries: 13–19% below the GEMM-only control on Qwen (where the
  recomputing mode was level or 13% behind) and 29–34% below it on
  Granite.
- The price is the layer peak, 1.06–1.43 of `grouped_mm`'s in isolation.
  At model level it is still 0.71 of `grouped_mm`'s step peak (section
  60), because `grouped_mm` also keeps the gathered input.
- So which activations to keep is a per-geometry choice: recompute
  everything where the first GEMM is cheap relative to the rest
  (Granite), keep the pre-activations where it is not and memory allows
  (Qwen's 256 wide experts).

[Granite](triton-layer-train-projected-granite.csv) · [Qwen](triton-layer-train-projected-qwen36.csv)
