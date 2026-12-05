"""Fixed-width bit-packed inverse permutation for fair resident-size comparisons."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl


class PackedInverseRoute(NamedTuple):
    tokens: None
    offsets: torch.Tensor
    words: torch.Tensor
    bits: int


@triton.jit
def _unpack_row(words, assignment, valid, bits: tl.constexpr):
    position = assignment * bits
    word = position // 32
    shift = position % 32
    low = tl.load(words + word, valid, 0)
    if 32 % bits == 0:
        value = low >> shift
    else:
        high = tl.load(words + word + 1, valid & (shift + bits > 32), 0)
        value = tl.inline_asm_elementwise(
            "shf.r.wrap.b32 $0, $1, $2, $3;", constraints="=r,r,r,r",
            args=(low, high, shift), dtype=tl.uint32, is_pure=True, pack=1,
        )
    return (value & ((1 << bits) - 1)).to(tl.int32)


@triton.jit
def _expand_packed_inverse(words, destination, size: tl.constexpr, top_k: tl.constexpr,
                           bits: tl.constexpr, expert_order: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    valid = index < size
    row = _unpack_row(words, index, valid, bits)
    if expert_order:
        tl.store(destination + row, index // top_k, valid)
    else:
        tl.store(destination + index, row, valid)


def expand_packed_inverse(route, destination, top_k, *, expert_order):
    size = destination.numel()
    block = 128
    with torch.cuda.device(destination.device):
        _expand_packed_inverse[(triton.cdiv(size, block),)](
            route.words, destination, size, top_k, route.bits, expert_order, block,
        )
    return destination
