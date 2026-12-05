"""Ordered combine with independent token rows assigned to CUDA warps."""

import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def _combine_warp(source, ids, inverse, probs, words, bases, out, rows, source_stride,
                  word_count: gl.constexpr, hidden: gl.constexpr, top_k: gl.constexpr,
                  block: gl.constexpr, warps: gl.constexpr, vector: gl.constexpr,
                  cache: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([1, vector], [1, 32], [warps, 1], [1, 0])
    token = gl.program_id(0) * warps + gl.arange(0, warps, layout=gl.SliceLayout(1, layout))
    cols = gl.program_id(1) * block + gl.arange(0, block, layout=gl.SliceLayout(0, layout))
    acc = gl.full((warps, block), 0, gl.float32, layout)
    for slot in gl.static_range(top_k):
        assignment = token * top_k + slot
        if inverse is None:
            expert = gl.load(ids + assignment, token < rows, 0).to(gl.int32)
            index = expert * word_count + token // 32
            bitmap = gl.load(words + index, token < rows, 0)
            base = gl.load(bases + index, token < rows, 0).to(gl.int32)
            earlier = (gl.full((warps,), 1, gl.uint32, gl.SliceLayout(1, layout)) << (token & 31)) - 1
            population = gl.inline_asm_elementwise(
                "popc.b32 $0, $1;", constraints="=r,r", args=(bitmap & earlier,),
                dtype=gl.int32, is_pure=True, pack=1,
            )
            row = base + population
        else:
            row = gl.load(inverse + assignment, token < rows, 0).to(gl.int32)
        value = gl.load(source + row[:, None].to(gl.int64) * source_stride + cols[None, :],
                        (token[:, None] < rows) & (cols[None, :] < hidden), 0, cache_modifier=cache)
        weight = gl.load(probs + assignment, token < rows, 0)
        acc = gl.fma(value.to(gl.float32), weight[:, None].to(gl.float32), acc)
    gl.store(out + token[:, None].to(gl.int64) * hidden + cols[None, :], acc,
             (token[:, None] < rows) & (cols[None, :] < hidden))


def combine_warp(source, probs, *, inverse=None, ids=None, route=None,
                 block=256, warps=4, vector=4, cache=""):
    tokens, top_k = probs.shape
    hidden = source.shape[1]
    out = source.new_empty((tokens, hidden))
    words, bases, word_count = (None, None, 0) if route is None else (
        route.words, route.bases, route.words.shape[1],
    )
    _combine_warp[(triton.cdiv(tokens, warps), triton.cdiv(hidden, block))](
        source, ids, inverse, probs, words, bases, out, tokens, source.stride(0),
        word_count, hidden, top_k, block, warps, vector, cache, num_warps=warps,
    )
    return out
