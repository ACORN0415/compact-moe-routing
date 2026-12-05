"""Build grouped Elias–Fano samples with a CTA-local count buffer."""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def _add(left, right):
    return left + right


@gluon.jit
def write_grouped_samples(highs, samples, words: gl.constexpr, sample_count: gl.constexpr,
                          word_block: gl.constexpr, group_block: gl.constexpr, scratch_items: gl.constexpr,
                          interval: gl.constexpr):
    word_layout: gl.constexpr = gl.BlockedLayout([1], [32], [8], [0])
    shared_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    scratch = gl.allocate_shared_memory(gl.uint16, [scratch_items], shared_layout)
    word = gl.arange(0, word_block, layout=word_layout)
    zeros = ~gl.load(highs + word, word < words, 0)
    count = gl.inline_asm_elementwise("popc.b32 $0, $1;", "=r,r", (zeros,),
                                      dtype=gl.int32, is_pure=True, pack=1)
    before = gl.associative_scan(count, 0, _add) - count
    first = (before + interval) // interval
    for step in gl.static_range(32 // interval):
        sample = first + step
        ordinal = sample * interval - before
        bit = gl.inline_asm_elementwise("fns.b32 $0, $1, 0, $2;", "=r,r,r", (zeros, ordinal),
                                        dtype=gl.int32, is_pure=True, pack=1)
        valid = (word < words) & (ordinal <= count) & (sample < sample_count)
        # Discard lanes use disjoint slots outside the real sample directory.
        address = gl.where(valid, sample, sample_count + word)
        value = (32 * word + bit + 1 - sample * interval).to(gl.uint16)
        scratch.scatter(value, address, axis=0)
    gl.barrier()

    groups: gl.constexpr = (sample_count + 7) // 8
    patches_start: gl.constexpr = groups + (6 * groups + 3) // 4
    matrix: gl.constexpr = gl.BlockedLayout([1, 1], [4, 8], [8, 1], [1, 0])
    group = gl.arange(0, group_block, layout=gl.SliceLayout(1, matrix))
    lane = gl.arange(0, 8, layout=gl.SliceLayout(0, matrix))
    index = group[:, None] * 8 + lane[None, :]
    # Sample zero is the implicit sentinel. Never read its unset shared slot.
    real = (index > 0) & (index < sample_count)
    lookup = gl.reshape(gl.where(real, index, 1), (group_block * 8,))
    counts = gl.reshape(scratch.gather(lookup, axis=0), (group_block, 8))
    value = gl.where(real, gl.convert_layout(counts, matrix).to(gl.int32), 0)
    base = gl.sum(gl.where(lane[None, :] == 0, value, 0), 1)
    delta = gl.where(real, value - base[:, None], 0).to(gl.uint32)
    wide = gl.max(delta, 1) > 255
    warp_wide = gl.convert_layout(wide.to(gl.int32), word_layout)
    patch_index = gl.convert_layout(gl.associative_scan(warp_wide, 0, _add), gl.SliceLayout(1, matrix))
    second = gl.sum(gl.where(lane[None, :] == 1, delta & 255, 0), 1)
    header = base.to(gl.uint32) | (gl.where(wide, patch_index, 0).to(gl.uint32) << 16) | (second << 24)
    gl.store(samples + group, header, group < groups)
    bytes_ptr = samples.to(gl.pointer_type(gl.uint8))
    byte = 4 * groups + 6 * group[:, None] + lane[None, :] - 2
    gl.store(bytes_ptr + byte, delta, real & (lane[None, :] >= 2))
    packed = gl.sum((delta >> 8) << (4 * lane[None, :]), 1)
    gl.store(samples + patches_start + patch_index - 1, packed, wide)
