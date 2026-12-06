"""Packed grouped GEMM for SM86 without CPU synchronization.

Contract (matches torch.nn.functional.grouped_mm with 2-D A, 3-D B, offs):
    a    : [M, K]  fp16/bf16, rows packed by expert (expert e owns rows offs[e-1]:offs[e])
    b    : [E, K, N] same dtype, any strides (e.g. [E, N, K].transpose(-1, -2))
    offs : [E] int32 on the same CUDA device, inclusive cumulative row ends,
           non-decreasing, offs[E-1] <= M. Values are only read on the GPU.
    out  : [M, N] same dtype; rows >= offs[E-1] are left untouched (garbage if
           freshly allocated), exactly like grouped_mm.

Nothing reads offs on the host, so the call is CUDA Graph capturable and the
offset values may change between replays at a fixed (M, N, K, E).

Two schedulers share one GEMM body:

* direct ("slot search"): the grid has E + floor(M/BLOCK_M) row slots.  Expert e
  starting at row a_e owns slots s_e = floor(a_e/BLOCK_M) + e up to s_{e+1}-1,
  which is always >= ceil(len_e/BLOCK_M).  Each CTA loads all E offsets and finds
  its expert as count(s_e <= slot) - 1, then skips excess slots.
* mapped ("tile map"): a one-launch GPU kernel compacts (expert, row_start) for
  every real tile into the front of a map of the same E + floor(M/BLOCK_M) size;
  the GEMM CTA does one O(1) lookup and the excess slots all sit at the tail.
  Building the same map on the CPU once and reusing it is the static-routing
  control.
"""
import contextlib

import torch
import triton
import triton.language as tl


DEFAULT_CONFIG = dict(BLOCK_M=64, BLOCK_N=128, BLOCK_K=32, GROUP_M=8, num_warps=4, num_stages=3)


@triton.jit
def _int4_codes(pointers, packed_rows, k_left):
    packed = tl.load(pointers, mask=2 * packed_rows[:, None] < k_left, other=0).to(tl.int32)
    low = tl.trans((packed & 15) - 8)
    high = tl.trans((packed >> 4) - 8)
    return tl.trans(tl.interleave(low, high))


@triton.jit
def _int4_weight(pointers, packed_rows, k_left, scales):
    codes = _int4_codes(pointers, packed_rows, k_left)
    return codes.to(tl.float32) * tl.load(scales)[None, :]


@triton.jit
def _bitmap_token_select(words, bases, expert, rows, valid, WORDS: tl.constexpr):
    # Repeated prefix values are empty words. upper_bound selects the last
    # prefix <= row, i.e. the word containing that expert-major row.
    lo = tl.full(rows.shape, 0, tl.int32)
    hi = tl.where(valid, WORDS, 0)
    while tl.sum((lo < hi).to(tl.int32)) > 0:
        active = lo < hi
        mid = lo + (hi - lo) // 2
        base = tl.load(bases + expert * WORDS + mid, active, 0)
        lo = tl.where(active & (base <= rows), mid + 1, lo)
        hi = tl.where(active & (base > rows), mid, hi)
    word = tl.maximum(lo - 1, 0)
    mask = tl.load(words + expert * WORDS + word, valid, 0)
    base = tl.load(bases + expert * WORDS + word, valid, 0)
    bit = tl.inline_asm_elementwise(
        "fns.b32 $0, $1, 0, $2;", constraints="=r,r,r",
        args=(mask, rows - base + 1), dtype=tl.int32, is_pure=True, pack=1,
    )
    return word * 32 + bit


@triton.jit
def _page_row_address(base, pages, rows, stride, live, page_elements: tl.constexpr,
                      page_stride: tl.constexpr = 0):
    offset = rows.to(tl.int64) * stride
    physical = tl.load(pages + offset // page_elements, live, 0).to(tl.int64)
    return base + physical * (page_stride if page_stride else page_elements) + offset % page_elements


@triton.jit
def _gemm_tile(a_ptr, b_ptr, c_ptr, expert, row_start, row_end, pid_n, N, K,
               stride_am, stride_ak, stride_be, stride_bk, stride_bn, stride_cm, stride_cn,
               BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
               token_ids=None, input_rows=0, SWIGLU: tl.constexpr = False,
               combine_assignments=None, combine_weights=None, TOP_K: tl.constexpr = 1,
               weight_scales=None, INT4_GROUP: tl.constexpr = 0, scale_expert_stride=0, scale_group_stride=0,
               activation_scales=None, INT4_SCALE_AFTER_DOT: tl.constexpr = False,
               SWIGLU_IEEE: tl.constexpr = False, output_weights=None,
               ordered_carry=None, FIRST_SLOT: tl.constexpr = False,
               bitmap_words=None, bitmap_bases=None, BITMAP_WORDS: tl.constexpr = 0,
               output_route_ids=None, OUTPUT_SLOT_MAJOR: tl.constexpr = False, output_tokens=0,
               assignment_rows=None, ASSIGNMENT_TOP_K: tl.constexpr = 1,
               secondary_a=None, PRIMARY_ROWS: tl.constexpr = 0, input_assignment_rows=None,
               prefix_c=None, decode_c=None, PREFIX_ASSIGNMENTS: tl.constexpr = 0, PREFIX_COLUMNS: tl.constexpr = 0,
               output_assignment_rows=None, TOKEN_ASSIGNMENT_TOP_K: tl.constexpr = 1,
               input_pages=None, output_pages=None, PAGE_ELEMENTS: tl.constexpr = 0,
               PAGE_STRIDE: tl.constexpr = 0):
    rows = row_start + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    mask_m = rows < row_end
    mask_n = cols < N
    # Clamp masked rows/cols to a valid address so loads never form wild pointers.
    safe_rows = tl.where(mask_m, rows, row_start).to(tl.int64)
    bitmap_gather: tl.constexpr = bitmap_words is not None and output_route_ids is None
    if token_ids is not None or bitmap_gather:
        if bitmap_words is not None:
            tokens = _bitmap_token_select(bitmap_words, bitmap_bases, expert, rows, mask_m, BITMAP_WORDS)
        else:
            tokens = tl.load(token_ids + rows, mask=mask_m, other=0)
        if tokens.dtype == tl.uint8 or tokens.dtype == tl.uint16:
            tokens = tokens.to(tl.int32)
        if TOKEN_ASSIGNMENT_TOP_K != 1:
            mask_m &= tokens >= 0
            tokens = tokens // TOKEN_ASSIGNMENT_TOP_K
        mask_m = mask_m & (tokens >= 0) & (tokens < input_rows)
        safe_rows = tl.where(mask_m, tokens, 0).to(tl.int64)
    if assignment_rows is not None:
        safe_assignments = tl.where(mask_m, assignment_rows, 0).to(tl.int64)
        safe_rows = safe_assignments // ASSIGNMENT_TOP_K if SWIGLU else safe_assignments
    if input_assignment_rows is not None:
        safe_rows = tl.where(mask_m, input_assignment_rows, 0).to(tl.int64)
    safe_cols = tl.where(mask_n, cols, 0).to(tl.int64)
    if input_pages is not None:
        row_base = _page_row_address(a_ptr, input_pages, safe_rows, stride_am, mask_m, PAGE_ELEMENTS, PAGE_STRIDE)
        a_ptrs = row_base[:, None] + rk[None, :] * stride_ak
    elif secondary_a is not None:
        second = safe_rows >= PRIMARY_ROWS
        row_base = tl.where(second, secondary_a, a_ptr)
        local_rows = tl.where(second, safe_rows - PRIMARY_ROWS, safe_rows)
        a_ptrs = row_base[:, None] + local_rows[:, None] * stride_am + rk[None, :] * stride_ak
    else:
        a_ptrs = a_ptr + safe_rows[:, None] * stride_am + rk[None, :] * stride_ak
    weight_rows = tl.arange(0, BLOCK_K // 2) if INT4_GROUP else rk
    b_ptrs = (b_ptr + expert.to(tl.int64) * stride_be
              + weight_rows[:, None] * stride_bk + safe_cols[None, :] * stride_bn)
    acc_dtype: tl.constexpr = tl.float32 if activation_scales is None else tl.int32
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=acc_dtype)
    if SWIGLU:
        up_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=acc_dtype)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_left = K - k * BLOCK_K
        input_mask = rk[None, :] < k_left
        if token_ids is not None or bitmap_gather or assignment_rows is not None or input_pages is not None:
            input_mask = input_mask & mask_m[:, None]
        a = tl.load(a_ptrs, mask=input_mask, other=0.0)
        if INT4_GROUP:
            group = k * BLOCK_K // INT4_GROUP
            scale = weight_scales + expert.to(tl.int64) * scale_expert_stride + group * scale_group_stride + safe_cols
        if INT4_SCALE_AFTER_DOT:
            b = _int4_codes(b_ptrs, weight_rows, k_left).to(a.dtype)
            acc += tl.dot(a, b) * tl.load(scale)[None, :]
        elif INT4_GROUP:
            b = _int4_weight(b_ptrs, weight_rows, k_left, scale).to(a.dtype)
            acc = tl.dot(a, b, acc)
        else:
            b = tl.load(b_ptrs, mask=rk[:, None] < k_left, other=0.0).to(a.dtype)
            acc = tl.dot(a, b, acc)  # fp16/bf16 operands, fp32 accumulation
        if SWIGLU:
            if INT4_SCALE_AFTER_DOT:
                up = _int4_codes(b_ptrs + N * stride_bn, weight_rows, k_left).to(a.dtype)
                up_acc += tl.dot(a, up) * tl.load(scale + N)[None, :]
            elif INT4_GROUP:
                up = _int4_weight(b_ptrs + N * stride_bn, weight_rows, k_left, scale + N).to(a.dtype)
                up_acc = tl.dot(a, up, up_acc)
            else:
                up = tl.load(b_ptrs + N * stride_bn, mask=rk[:, None] < k_left, other=0.0).to(a.dtype)
                up_acc = tl.dot(a, up, up_acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += (BLOCK_K // 2 if INT4_GROUP else BLOCK_K) * stride_bk
    out_rows = safe_assignments if assignment_rows is not None else rows.to(tl.int64)
    if output_assignment_rows is not None:
        out_rows = tl.load(output_assignment_rows + rows, mask_m, other=0).to(tl.int64)
        mask_m &= (out_rows >= 0) & (out_rows < input_rows)
        out_rows = tl.where(mask_m, out_rows, 0)
    if output_pages is not None:
        row_base = _page_row_address(c_ptr, output_pages, out_rows, stride_cm, mask_m, PAGE_ELEMENTS, PAGE_STRIDE)
        c_ptrs = row_base[:, None] + cols[None, :] * stride_cn
    elif prefix_c is not None and pid_n * BLOCK_N < PREFIX_COLUMNS:
        decode_row = out_rows >= PREFIX_ASSIGNMENTS
        out_base = tl.where(decode_row, decode_c, prefix_c)
        prefix_row = tl.where(decode_row, out_rows - PREFIX_ASSIGNMENTS, out_rows)
        c_ptrs = out_base[:, None] + prefix_row[:, None] * PREFIX_COLUMNS + cols.to(tl.int64)[None, :]
    else:
        last_cols = cols.to(tl.int64) - PREFIX_COLUMNS
        c_ptrs = c_ptr + out_rows[:, None] * stride_cm + last_cols[None, :] * stride_cn
    if weight_scales is not None and not INT4_GROUP:
        scale = weight_scales + expert.to(tl.int64) * scale_expert_stride + safe_cols
        acc = acc.to(tl.float32) * tl.load(scale)[None, :]
        if SWIGLU:
            up_acc = up_acc.to(tl.float32) * tl.load(scale + N)[None, :]
    if activation_scales is not None:
        a_scale = tl.load(activation_scales + safe_rows)
        acc *= a_scale[:, None]
        if SWIGLU:
            up_acc *= a_scale[:, None]
    if SWIGLU:
        gate = acc.to(c_ptr.dtype.element_ty).to(tl.float32)
        if SWIGLU_IEEE:
            activated = tl.div_rn(gate, 1.0 + tl.extra.cuda.libdevice.exp(-gate))
        else:
            activated = gate / (1.0 + tl.exp(-gate))
        activated = activated.to(c_ptr.dtype.element_ty).to(tl.float32)
        acc = activated * up_acc.to(c_ptr.dtype.element_ty).to(tl.float32)
    if combine_assignments is not None:
        assignment = tl.load(combine_assignments + rows, mask=rows < row_end, other=0)
        if assignment.dtype == tl.uint8 or assignment.dtype == tl.uint16:
            assignment = assignment.to(tl.int32)
        valid = (rows < row_end) & (assignment >= 0) & (assignment < input_rows)
        probability = tl.load(combine_weights + assignment, mask=valid, other=0)
        token = (assignment // TOP_K).to(tl.int64)
        dst = c_ptr + token[:, None] * stride_cm + cols.to(tl.int64)[None, :] * stride_cn
        rounded = acc.to(a_ptr.dtype.element_ty).to(tl.float32)
        write_mask = valid[:, None] & mask_n[None, :]
        if ordered_carry is None:
            tl.atomic_add(dst, rounded * probability[:, None].to(tl.float32),
                          mask=write_mask, sem="relaxed")
        else:
            previous = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
            if not FIRST_SLOT:
                previous = tl.load(ordered_carry + token[:, None] * N + cols.to(tl.int64)[None, :],
                                   mask=write_mask, other=0)
            tl.store(dst, tl.fma(rounded, probability[:, None].to(tl.float32), previous),
                     mask=write_mask)
    elif output_route_ids is not None:
        token = _bitmap_token_select(bitmap_words, bitmap_bases, expert, rows, mask_m, BITMAP_WORDS)
        slots = tl.arange(0, triton.next_power_of_2(TOP_K))
        ids = tl.load(output_route_ids + token[:, None].to(tl.int64) * TOP_K + slots[None, :],
                      mask_m[:, None] & (slots[None, :] < TOP_K), -1).to(tl.int32)
        slot = tl.max(tl.where(ids == expert, slots[None, :], -1), 1)
        if OUTPUT_SLOT_MAJOR:
            assignment = slot.to(tl.int64) * output_tokens + token
        else:
            assignment = token.to(tl.int64) * TOP_K + slot
        dest = c_ptr + assignment[:, None] * stride_cm + cols.to(tl.int64)[None, :] * stride_cn
        tl.store(dest, acc, mask_m[:, None] & (slot[:, None] >= 0) & mask_n[None, :])
    else:
        rounded = acc.to(c_ptr.dtype.element_ty)
        if output_weights is not None:
            probability = tl.load(output_weights + rows, rows < row_end, 0)
            rounded = rounded.to(tl.float32) * probability[:, None].to(tl.float32)
        store_rows = mask_m if output_assignment_rows is not None or output_pages is not None else rows < row_end
        tl.store(c_ptrs, rounded, mask=store_rows[:, None] & mask_n[None, :])


@triton.jit
def _swizzle(pid, num_slots, N, BLOCK_N: tl.constexpr, GROUP_M: tl.constexpr):
    num_pid_n = tl.cdiv(N, BLOCK_N)
    in_group = GROUP_M * num_pid_n
    first_m = (pid // in_group) * GROUP_M
    group_size = tl.minimum(num_slots - first_m, GROUP_M)
    local = pid % in_group
    return first_m + local % group_size, local // group_size


@triton.jit
def _load_bounds(offs_ptr, expert, M, SORTED_ROW_START: tl.constexpr = 0):
    start = tl.load(offs_ptr + expert - 1, mask=expert > 0, other=0)
    end = tl.load(offs_ptr + expert)
    start = tl.minimum(tl.maximum(start - SORTED_ROW_START, 0), M)
    end = tl.minimum(tl.maximum(end - SORTED_ROW_START, start), M)
    return start, end


@triton.jit
def grouped_gemm_direct_kernel(
        a_ptr, b_ptr, c_ptr, offs_ptr, M, N, K, E, num_slots,
        stride_am, stride_ak, stride_be, stride_bk, stride_bn, stride_cm, stride_cn,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
        BLOCK_E: tl.constexpr, GROUP_M: tl.constexpr, token_ids=None, input_rows=0,
        SWIGLU: tl.constexpr = False, combine_assignments=None, combine_weights=None, TOP_K: tl.constexpr = 1,
        weight_scales=None, INT4_GROUP: tl.constexpr = 0, scale_expert_stride=0, scale_group_stride=0,
        activation_scales=None, INT4_SCALE_AFTER_DOT: tl.constexpr = False,
        ordered_carry=None, FIRST_SLOT: tl.constexpr = False,
        bitmap_words=None, bitmap_bases=None, BITMAP_WORDS: tl.constexpr = 0,
        output_route_ids=None, OUTPUT_SLOT_MAJOR: tl.constexpr = False, output_tokens=0,
        secondary_a=None, PRIMARY_ROWS: tl.constexpr = 0, tile_owners=None,
        workspace_slot=None, workspace_slots=0, input_slot_stride=0, output_slot_stride=0,
        output_assignment_rows=None, TOKEN_ASSIGNMENT_TOP_K: tl.constexpr = 1,
        input_pages=None, output_pages=None, PAGE_ELEMENTS: tl.constexpr = 0, workspace_output_slot=None,
        PAGE_STRIDE: tl.constexpr = 0, prefix_c=None, PREFIX_ASSIGNMENTS: tl.constexpr = 0,
        PREFIX_COLUMNS: tl.constexpr = 0, SORTED_ROW_START: tl.constexpr = 0):
    slot, pid_n = _swizzle(tl.program_id(0), num_slots, N, BLOCK_N, GROUP_M)
    if tile_owners is None:
        e_idx = tl.arange(0, BLOCK_E)
        live = e_idx < E
        starts = tl.load(offs_ptr + e_idx - 1, mask=live & (e_idx > 0), other=0)
        starts = tl.minimum(tl.maximum(starts - SORTED_ROW_START, 0), M)
        first_slot = starts // BLOCK_M + e_idx
        # Find the last expert that has reached its first slot.
        expert = tl.sum((live & (first_slot <= slot)).to(tl.int32), axis=0) - 1
        own_first = tl.sum(tl.where(e_idx == expert, first_slot, 0), axis=0)
    else:
        expert = tl.load(tile_owners + slot)
    start, end = _load_bounds(offs_ptr, expert, M, SORTED_ROW_START)
    if tile_owners is not None:
        own_first = start // BLOCK_M + expert
    row_start = start + (slot - own_first) * BLOCK_M
    active = row_start < end
    if workspace_slot is not None:
        target = tl.load(workspace_slot).to(tl.int64)
        active &= (target >= 0) & (target < workspace_slots)
        a_ptr += target * input_slot_stride
        if workspace_output_slot is not None:
            target_out = tl.load(workspace_output_slot).to(tl.int64)
            active &= (target_out >= 0) & (target_out < workspace_slots)
        else:
            target_out = target
        c_ptr += target_out * output_slot_stride
    if active:
        _gemm_tile(a_ptr, b_ptr, c_ptr, expert, row_start, end, pid_n, N, K,
                   stride_am, stride_ak, stride_be, stride_bk, stride_bn, stride_cm, stride_cn,
                   BLOCK_M, BLOCK_N, BLOCK_K, token_ids, input_rows, SWIGLU,
                   combine_assignments, combine_weights, TOP_K, weight_scales, INT4_GROUP,
                   scale_expert_stride, scale_group_stride, activation_scales, INT4_SCALE_AFTER_DOT,
                   ordered_carry=ordered_carry, FIRST_SLOT=FIRST_SLOT,
                   bitmap_words=bitmap_words, bitmap_bases=bitmap_bases, BITMAP_WORDS=BITMAP_WORDS,
                   output_route_ids=output_route_ids, OUTPUT_SLOT_MAJOR=OUTPUT_SLOT_MAJOR,
                   output_tokens=output_tokens, secondary_a=secondary_a, PRIMARY_ROWS=PRIMARY_ROWS,
                   output_assignment_rows=output_assignment_rows, TOKEN_ASSIGNMENT_TOP_K=TOKEN_ASSIGNMENT_TOP_K,
                   input_pages=input_pages, output_pages=output_pages, PAGE_ELEMENTS=PAGE_ELEMENTS,
                   PAGE_STRIDE=PAGE_STRIDE, prefix_c=prefix_c, decode_c=prefix_c,
                   PREFIX_ASSIGNMENTS=PREFIX_ASSIGNMENTS, PREFIX_COLUMNS=PREFIX_COLUMNS)


@triton.jit
def build_tile_map_kernel(offs_ptr, tile_expert_ptr, tile_row_ptr, M, E, num_slots,
                          BLOCK_M: tl.constexpr, BLOCK_E: tl.constexpr, BLOCK_T: tl.constexpr):
    e_idx = tl.arange(0, BLOCK_E)
    live = e_idx < E
    ends = tl.load(offs_ptr + e_idx, mask=live, other=0)
    starts = tl.load(offs_ptr + e_idx - 1, mask=live & (e_idx > 0), other=0)
    starts = tl.minimum(tl.maximum(starts, 0), M)
    ends = tl.where(live, tl.minimum(tl.maximum(ends, starts), M), starts)
    tiles = (ends - starts + BLOCK_M - 1) // BLOCK_M
    cum = tl.cumsum(tiles, axis=0)  # inclusive; padded lanes add 0 tiles
    first = cum - tiles
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    owner = (live[None, :] & (cum[None, :] <= t[:, None])).to(tl.int32)
    expert = tl.sum(owner, axis=1)  # first e with cum[e] > t; == E means excess slot
    hit = e_idx[None, :] == expert[:, None]
    row = (tl.sum(tl.where(hit, starts[None, :], 0), axis=1)
           + (t - tl.sum(tl.where(hit, first[None, :], 0), axis=1)) * BLOCK_M)
    valid = expert < E
    in_grid = t < num_slots
    tl.store(tile_expert_ptr + t, tl.where(valid, expert, -1), mask=in_grid)
    tl.store(tile_row_ptr + t, tl.where(valid, row, 0), mask=in_grid)


@triton.jit
def grouped_gemm_mapped_kernel(
        a_ptr, b_ptr, c_ptr, offs_ptr, tile_expert_ptr, tile_row_ptr, M, N, K, num_slots,
        stride_am, stride_ak, stride_be, stride_bk, stride_bn, stride_cm, stride_cn,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr):
    slot, pid_n = _swizzle(tl.program_id(0), num_slots, N, BLOCK_N, GROUP_M)
    expert = tl.load(tile_expert_ptr + slot)
    if expert >= 0:
        row_start = tl.load(tile_row_ptr + slot)
        start, end = _load_bounds(offs_ptr, expert, M)
        _gemm_tile(a_ptr, b_ptr, c_ptr, expert, row_start, end, pid_n, N, K,
                   stride_am, stride_ak, stride_be, stride_bk, stride_bn, stride_cm, stride_cn,
                   BLOCK_M, BLOCK_N, BLOCK_K)


def _on(device):
    return torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()


def num_row_slots(M, E, block_m):
    return E + M // block_m


def _check(a, b, offs, out, output_rows=None, output_columns=None, output_dtype=None,
           weight_scales=None, int4_group=0, activation_scales=None):
    if a.ndim != 2 or b.ndim != 3:
        raise ValueError("expected a [M, K] and b [E, K, N]")
    if activation_scales is None:
        if a.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("expected fp16 or bf16 activations")
    elif (a.dtype != torch.int8 or weight_scales is None or int4_group
          or output_dtype not in (torch.float16, torch.bfloat16)
          or activation_scales.shape != (a.shape[0],)
          or activation_scales.dtype != torch.float32 or activation_scales.device != a.device
          or not activation_scales.is_contiguous()):
        raise ValueError("expected INT8 activations with contiguous FP32 row scales and floating output")
    expected_k = a.shape[1]
    if int4_group:
        expected_k = triton.cdiv(expected_k, 2)
        scale_shape = (b.shape[0], triton.cdiv(a.shape[1], int4_group), b.shape[2])
        if (b.dtype != torch.uint8 or weight_scales is None or weight_scales.shape != scale_shape
                or weight_scales.device != a.device or weight_scales.dtype != torch.float32
                or weight_scales.stride(-1) != 1):
            raise ValueError("expected packed INT4 weights and column-contiguous group scales")
    elif weight_scales is None:
        if b.dtype != a.dtype:
            raise ValueError("expected floating weights to match activations")
    elif (b.dtype != torch.int8 or weight_scales.shape != (b.shape[0], b.shape[2])
          or weight_scales.device != a.device or weight_scales.dtype != torch.float32
          or weight_scales.stride(-1) != 1):
        raise ValueError("expected int8 weights and column-contiguous per-output FP32 scales")
    if expected_k != b.shape[1]:
        raise ValueError("K mismatch")
    if offs.ndim != 1 or offs.dtype != torch.int32 or offs.numel() != b.shape[0]:
        raise ValueError("expected int32 offs with one entry per expert")
    if a.device != b.device or offs.device != a.device:
        raise ValueError("a, b and offs must share a device (offs stays on the GPU)")
    if b.shape[0] == 0:
        raise ValueError("expected at least one expert")
    M = a.shape[0] if output_rows is None else output_rows
    N = b.shape[2] if output_columns is None else output_columns
    dtype = a.dtype if output_dtype is None else output_dtype
    if out is None:
        out = torch.empty((M, N), device=a.device, dtype=dtype)
    elif out.shape != (M, N) or out.dtype != dtype or out.device != a.device:
        raise ValueError("bad out tensor")
    return out


def _strides(a, b, out):
    return (a.stride(0), a.stride(1), b.stride(0), b.stride(1), b.stride(2),
            out.stride(0), out.stride(1))


def _check_indexed_workspace(slot, slots, *views, lease=None):
    device = views[0][0].device
    if slot.ndim != 0 or slot.dtype != torch.int32 or slot.device != device or slots < 1:
        raise ValueError("Expected a scalar CUDA int32 workspace slot and a positive slot count")
    for matrix, stride in views:
        if stride == 0:
            continue
        extent = (matrix.shape[0] - 1) * matrix.stride(0) + (matrix.shape[1] - 1) * matrix.stride(1) + 1
        end = matrix.storage_offset() + (slots - 1) * stride + extent
        storage_elements = matrix.untyped_storage().nbytes() // matrix.element_size()
        if lease is None:
            valid = stride >= extent
        else:
            # Adjacent candidate starts may overlap. The caller leases disjoint ranges until the join.
            origin, elements = lease
            relative = matrix.storage_offset() - origin
            valid = (stride > 0 and 0 <= origin and 0 <= relative and relative + extent <= elements
                     and origin + (slots - 1) * stride + elements <= storage_elements)
        if not valid or end > storage_elements:
            raise ValueError("Indexed matrix workspace exceeds its backing allocation or overlaps slots")


def grouped_gemm_direct(a, b, offs, out=None, config=None, *, token_ids=None, swiglu=False,
                        combine_assignments=None, combine_weights=None, weight_scales=None, int4_group=0,
                        activation_scales=None, activation_dtype=None, int4_scale_after_dot=False,
                        secondary_a=None, tile_owners=None, _indexed_workspace=None, output_assignment_rows=None,
                        token_assignment_top_k=1, _indexed_lease=None):
    """Return grouped outputs, optionally gathering token rows inside GEMM.

    With token_ids, offs splits the assignments rather than the input rows.
    Repeated token IDs are independent assignments. Supply in-range indices
    and ordered GPU offsets; forward only.
    Gather from secondary_a for IDs at or beyond the primary input's row count.
    With swiglu, the first half of the weight columns is the gate projection
    and the second half is the up projection. Outputs have half as many columns.
    With combine_assignments, add weighted rows into a zeroed FP32 output
    supplied by the caller. The assignments must be a permutation of input rows.
    With output_assignment_rows, store each computed row at its original assignment
    position. Supply a permutation over the computed rows.
    Set token_assignment_top_k when token_ids stores flattened assignment indices.
    With weight_scales, INT8 weights represent codes with one FP32 scale per output.
    Set int4_group for nibble-packed weights with contiguous group-wise FP32 scales.
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    if activation_scales is not None:
        block_k = cfg["BLOCK_K"]
        if not isinstance(block_k, int) or block_k < 32 or block_k & (block_k - 1):
            raise ValueError("W8A8 requires BLOCK_K to be a power of two >= 32")
    if int4_group and (int4_group not in (32, 64, 128) or cfg["BLOCK_K"] <= 0
                       or cfg["BLOCK_K"] % 2 or int4_group % cfg["BLOCK_K"]):
        raise ValueError("INT4 requires groups of 32, 64 or 128 and an even BLOCK_K dividing the group")
    if int4_scale_after_dot and (not int4_group or cfg["BLOCK_K"] != int4_group):
        raise ValueError("INT4 scaling after dot requires one weight group per K tile")
    if token_ids is not None:
        if (not a.is_cuda or token_ids.device != a.device or token_ids.ndim != 1
                or not token_ids.is_contiguous()
                or token_ids.dtype not in (torch.uint8, torch.uint16, torch.int32, torch.int64)):
            raise ValueError("Expected contiguous 1-D CUDA uint8, uint16, int32 or int64 token IDs")
    if not isinstance(token_assignment_top_k, int) or token_assignment_top_k < 1 or (
        token_assignment_top_k != 1 and token_ids is None
    ):
        raise ValueError("Assignment gathers require explicit indices and a positive top-k")
    if secondary_a is not None and (
        token_ids is None or a.ndim != 2 or secondary_a.ndim != 2 or a.shape[1] != secondary_a.shape[1]
        or a.device != secondary_a.device or a.dtype != secondary_a.dtype or a.stride() != secondary_a.stride()
        or activation_scales is not None
    ):
        raise ValueError("A secondary input requires shared strides, dtype and device, and explicit token IDs")
    if output_assignment_rows is not None and (
        swiglu or token_ids is not None or combine_assignments is not None or a.ndim != 2
        or output_assignment_rows.shape != (a.shape[0],)
        or output_assignment_rows.device != a.device or not output_assignment_rows.is_contiguous()
        or output_assignment_rows.dtype not in (torch.uint8, torch.uint16, torch.int32, torch.int64)
    ):
        raise ValueError("Expected an assignment permutation for the grouped down projection")
    output_rows = None if token_ids is None else token_ids.numel()
    output_dtype = activation_dtype if activation_scales is not None else None
    top_k = 1
    if combine_assignments is not None:
        if (a.ndim != 2 or swiglu or token_ids is not None or out is None or combine_weights is None
                or activation_scales is not None
                or combine_weights.ndim != 2 or combine_weights.shape[1] == 0
                or combine_assignments.ndim != 1 or combine_assignments.numel() != a.shape[0]
                or combine_weights.numel() != a.shape[0]
                or not combine_assignments.is_contiguous() or not combine_weights.is_contiguous()
                or combine_assignments.dtype not in (torch.uint8, torch.uint16, torch.int32, torch.int64)
                or combine_weights.dtype not in (torch.float16, torch.bfloat16, torch.float32)
                or combine_assignments.device != a.device or combine_weights.device != a.device):
            raise ValueError("Expected GPU assignment permutation, contiguous weights and a zeroed output")
        output_rows, top_k = combine_weights.shape
        output_dtype = torch.float32
    if swiglu and (b.ndim != 3 or b.shape[2] % 2):
        raise ValueError("SwiGLU requires an even number of weight columns")
    output_columns = b.shape[2] // 2 if swiglu else None
    out = _check(a, b, offs, out, output_rows, output_columns, output_dtype,
                 weight_scales, int4_group, activation_scales)
    primary_rows, K = a.shape
    input_rows = primary_rows + (secondary_a.shape[0] if secondary_a is not None else 0)
    M = input_rows if combine_assignments is not None else out.shape[0]
    N = out.shape[1]
    E = b.shape[0]
    if M == 0 or N == 0:
        return out
    if input_rows == 0:
        raise ValueError("Cannot gather from an empty input")
    slots = num_row_slots(M, E, cfg["BLOCK_M"])
    if tile_owners is not None and (
        tile_owners.shape != (slots,) or tile_owners.device != a.device
        or tile_owners.dtype != torch.int32 or not tile_owners.is_contiguous()
    ):
        raise ValueError("Expected a device int32 owner for each row tile slot")
    workspace = (None, 0, 0, 0) if _indexed_workspace is None else _indexed_workspace
    workspace_slot, workspace_slots, input_slot_stride, output_slot_stride = workspace
    if workspace_slot is not None:
        _check_indexed_workspace(workspace_slot, workspace_slots, (a, input_slot_stride),
                                 (out, output_slot_stride), lease=_indexed_lease)
    grid = (slots * triton.cdiv(N, cfg["BLOCK_N"]),)
    with _on(a.device):
        grouped_gemm_direct_kernel[grid](
            a, b, out, offs, M, N, K, E, slots, *_strides(a, b, out),
            BLOCK_M=cfg["BLOCK_M"], BLOCK_N=cfg["BLOCK_N"], BLOCK_K=cfg["BLOCK_K"],
            BLOCK_E=max(16, triton.next_power_of_2(E)), GROUP_M=cfg["GROUP_M"],
            token_ids=token_ids, input_rows=input_rows,
            SWIGLU=swiglu,
            combine_assignments=combine_assignments, combine_weights=combine_weights, TOP_K=top_k,
            weight_scales=weight_scales,
            INT4_GROUP=int4_group,
            scale_expert_stride=weight_scales.stride(0) if weight_scales is not None else 0,
            scale_group_stride=weight_scales.stride(1) if int4_group else 0,
            activation_scales=activation_scales, INT4_SCALE_AFTER_DOT=int4_scale_after_dot,
            secondary_a=secondary_a, PRIMARY_ROWS=primary_rows if secondary_a is not None else 0,
            tile_owners=tile_owners, workspace_slot=workspace_slot, workspace_slots=workspace_slots,
            input_slot_stride=input_slot_stride, output_slot_stride=output_slot_stride,
            output_assignment_rows=output_assignment_rows,
            TOKEN_ASSIGNMENT_TOP_K=token_assignment_top_k,
            num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
    return out


def build_tile_map(offs, M, block_m, block_t=128, out=None):
    """GPU tile map: (tile_expert, tile_row) int32 [E + M // block_m]; one launch."""
    E = offs.numel()
    slots = num_row_slots(M, E, block_m)
    if out is None:
        out = (torch.empty(slots, device=offs.device, dtype=torch.int32),
               torch.empty(slots, device=offs.device, dtype=torch.int32))
    with _on(offs.device):
        build_tile_map_kernel[(triton.cdiv(slots, block_t),)](
            offs, out[0], out[1], M, E, slots,
            BLOCK_M=block_m, BLOCK_E=max(16, triton.next_power_of_2(E)), BLOCK_T=block_t)
    return out


def build_tile_map_cpu(offs_list, M, block_m):
    """Static-routing control: same map from host offsets, built once and reused."""
    E = len(offs_list)
    slots = num_row_slots(M, E, block_m)
    tile_expert = [-1] * slots
    tile_row = [0] * slots
    t, start = 0, 0
    for e, end in enumerate(offs_list):
        for row in range(start, end, block_m):
            tile_expert[t], tile_row[t] = e, row
            t += 1
        start = end
    return (torch.tensor(tile_expert, dtype=torch.int32), torch.tensor(tile_row, dtype=torch.int32))


def grouped_gemm_mapped(a, b, offs, tile_map=None, out=None, config=None):
    """tile_map=None builds it on the GPU (included in the call); pass a prebuilt
    map (GPU-built or uploaded from build_tile_map_cpu) to reuse it."""
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    out = _check(a, b, offs, out)
    (M, K), (E, _, N) = a.shape, b.shape
    if M == 0 or N == 0:
        return out
    slots = num_row_slots(M, E, cfg["BLOCK_M"])
    if tile_map is None:
        tile_map = build_tile_map(offs, M, cfg["BLOCK_M"])
    if tile_map[0].numel() != slots or tile_map[0].device != a.device:
        raise ValueError("tile map does not match this shape / BLOCK_M / device")
    grid = (slots * triton.cdiv(N, cfg["BLOCK_N"]),)
    with _on(a.device):
        grouped_gemm_mapped_kernel[grid](
            a, b, out, offs, tile_map[0], tile_map[1], M, N, K, slots, *_strides(a, b, out),
            BLOCK_M=cfg["BLOCK_M"], BLOCK_N=cfg["BLOCK_N"], BLOCK_K=cfg["BLOCK_K"],
            GROUP_M=cfg["GROUP_M"], num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
    return out
