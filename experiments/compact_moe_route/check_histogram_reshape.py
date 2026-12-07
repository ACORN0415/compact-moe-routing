"""Compare tl.histogram on a reshaped 2D block, with and without a mask.

The combinadic route first counted a window's (token, slot) IDs by reshaping
a masked 2D load to 1D. That gave wrong counts when the last window was
partial. A flat 1D load with the same mask gave correct counts.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _reshaped(ids, out, valid_rows, rows: tl.constexpr, cols: tl.constexpr, bins: tl.constexpr, masked: tl.constexpr):
    r = tl.arange(0, rows)
    c = tl.arange(0, cols)
    keep = (r[:, None] < valid_rows) & (c[None, :] < cols)
    value = tl.load(ids + r[:, None] * cols + c[None, :], keep, 0)
    flat = tl.reshape(value, (rows * cols,))
    if masked:
        count = tl.histogram(flat, bins, mask=tl.reshape(keep, (rows * cols,)))
    else:
        count = tl.histogram(flat, bins)
    tl.store(out + tl.arange(0, bins), count)


@triton.jit
def _flat(ids, out, valid, size: tl.constexpr, bins: tl.constexpr):
    i = tl.arange(0, size)
    keep = i < valid
    tl.store(out + tl.arange(0, bins), tl.histogram(tl.load(ids + i, keep, 0), bins, mask=keep))


def main():
    rows, cols, bins = 512, 2, 8
    for valid_rows in (512, 33, 1):
        ids = torch.randint(1, bins, (rows, cols), dtype=torch.int32, device="cuda")
        want = torch.bincount(ids[:valid_rows].reshape(-1).long(), minlength=bins).int().cpu()
        got = {}
        for name in ("reshaped_masked", "reshaped_unmasked", "flat_masked"):
            out = torch.zeros(bins, dtype=torch.int32, device="cuda")
            if name == "flat_masked":
                _flat[(1,)](ids, out, valid_rows * cols, rows * cols, bins)
            else:
                _reshaped[(1,)](ids, out, valid_rows, rows, cols, bins, name == "reshaped_masked")
            got[name] = out.cpu()
        unmasked_want = want.clone()
        unmasked_want[0] += (rows - valid_rows) * cols  # masked loads return 0
        print(f"valid_rows={valid_rows}: reshaped+mask {torch.equal(got['reshaped_masked'], want)}, "
              f"reshaped no mask {torch.equal(got['reshaped_unmasked'], unmasked_want)}, "
              f"flat+mask {torch.equal(got['flat_masked'], want)}")
        if not torch.equal(got["reshaped_masked"], want):
            print("  want", want.tolist(), "\n  got ", got["reshaped_masked"].tolist())


if __name__ == "__main__":
    main()
