"""Direct predecessor lookup in prebuilt affine frames of rounded cutoffs."""

import triton
import triton.language as tl


@triton.jit
def frame_predecessor(payload, headers, spans, maxima, ends, expert, query, valid,
                      rank_bits: tl.constexpr, bins: tl.constexpr,
                      raw_width: tl.constexpr, total: tl.constexpr, prediction_bounds: tl.constexpr):
    first = tl.load(ends + expert - 1, valid & (expert > 0), 0)
    last = tl.load(ends + expert, valid, 1) - 1
    lo = first >> rank_bits
    hi = last >> rank_bits
    if spans is None:
        count = hi - (tl.maximum(first - 1, 0) >> rank_bits)
        denominator = tl.maximum(count, 1)

    if maxima is not None:
        # A complete block's last key is in this expert whenever the
        # block intersects its range and ends before the expert's end.
        has_range = lo < hi
        lower_block = lo // 32
        # Leave the last (possibly partial) block to the local search,
        # which can also return the end of the expert's range.
        upper_block = tl.maximum(hi - 1, 0) // 32
        searching = has_range & (lower_block < upper_block)
        while tl.max(searching.to(tl.int32), 0) > 0:
            mid_block = (lower_block + upper_block) // 2
            largest = tl.load(maxima + mid_block, searching, 0).to(tl.int32)
            right = searching & (query >= largest)
            upper_block = tl.where(searching & ~right, mid_block, upper_block)
            lower_block = tl.where(right, mid_block + 1, lower_block)
            searching = has_range & (lower_block < upper_block)
        lo = tl.where(has_range, tl.maximum(lo, 32 * lower_block), lo)
        hi = tl.where(has_range, tl.minimum(hi, 32 * (lower_block + 1)), hi)
        selected = lo < hi
        fixed_header = tl.load(headers + lower_block, selected, 0)
        if spans is not None:
            fixed_span = tl.load(spans + lower_block, selected, 0).to(tl.int32)

        if prediction_bounds:
            mode = ((fixed_header >> 14) & 15).to(tl.int32)
            base = (fixed_header & 16383).to(tl.int32)
            base = tl.where(base >= 8192, base - 16384, base)
            if spans is None:
                numerator = bins
                divisor = denominator
                use_prediction = selected & (mode != 15)
            else:
                numerator = tl.maximum(fixed_span, 1)
                divisor = tl.maximum(tl.minimum(total - 32 * lower_block, 32) - 1, 1)
                use_prediction = selected & (mode != 15) & (fixed_span > 0)
            # For local ordinal i the key is base + floor(i*n/d) plus
            # a residual in [0, 2**mode - 1]. Invert both endpoint tests.
            residual_max = (1 << mode) - 1
            delta = query - base + 1
            certain_left = tl.cdiv(tl.maximum(delta - residual_max, 0) * divisor, numerator)
            possible_left = tl.cdiv(tl.maximum(delta, 0) * divisor, numerator)
            block_start = lower_block * 32
            narrowed_lo = tl.minimum(hi, tl.maximum(lo, block_start + certain_left))
            narrowed_hi = tl.minimum(hi, tl.maximum(lo, block_start + possible_left))
            lo = tl.where(use_prediction, narrowed_lo, lo)
            hi = tl.where(use_prediction, narrowed_hi, hi)

    active = lo < hi
    while tl.max(active.to(tl.int32), 0) > 0:
        mid = (lo + hi) // 2
        block = mid // 32
        local = mid % 32
        if maxima is None:
            entry = tl.load(headers + block, active, 0)
        else:
            entry = fixed_header
        mode = ((entry >> 14) & 15).to(tl.int32)
        width = tl.where(mode == 15, raw_width, mode)
        base = (entry & 16383).to(tl.int32)
        base = tl.where(base >= 8192, base - 16384, base)
        position = local * width
        word = (entry >> 18).to(tl.int32) + position // 32
        shift = position % 32
        low = tl.load(payload + word, active & (width > 0), 0)
        high = tl.load(payload + word + 1, active & (shift + width > 32), 0)
        packed = tl.inline_asm_elementwise(
            "shf.r.wrap.b32 $0, $1, $2, $3;", "=r,r,r,r", (low, high, shift),
            dtype=tl.uint32, is_pure=True, pack=1,
        )
        residual = (packed & ((1 << width) - 1)).to(tl.int32)
        if spans is None:
            step = local * bins // denominator
        else:
            if maxima is None:
                span = tl.load(spans + block, active & (mode != 15), 0).to(tl.int32)
            else:
                span = fixed_span
            length = tl.minimum(total - 32 * block, 32)
            step = local * span // tl.maximum(length - 1, 1)
        value = residual + tl.where(mode == 15, 0, base + step)
        right = active & (query >= value)
        hi = tl.where(active & ~right, mid, hi)
        lo = tl.where(right, mid + 1, lo)
        active = lo < hi
    return lo
