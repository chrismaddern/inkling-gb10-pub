"""A fresh union over *all* consumers, including padding. No state reuse."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _flags(A, Ptr, Live, K: tl.constexpr, M: tl.constexpr):
    expert = tl.program_id(0)
    first = tl.load(Ptr + expert)
    n = tl.load(Ptr + expert + 1) - first
    if n > 0:
        # Four 32-column words per program; both K lengths divide by 128.
        lane = tl.arange(0, 64)
        row = tl.arange(0, M)
        base = tl.program_id(1) * 64
        offs = (first + row[:, None]) * (K // 2) + base + lane[None, :]
        v = tl.load(A + offs, mask=row[:, None] < n, other=0).to(tl.int32)
        even = (tl.max(v & 7, 0) != 0).to(tl.uint32)
        odd = (tl.max(v & 112, 0) != 0).to(tl.uint32)
        bits = (even | (odd << 1)) << ((lane % 16) * 2)
        flags = tl.sum(tl.reshape(bits, (4, 16)), axis=1)
        tl.store(
            Live + expert * (K // 32) + tl.program_id(1) * 4 + tl.arange(0, 4), flags
        )


def update(a, ptr, mask, k, width):
    _flags[(128, k // 128)](a, ptr, mask, k, width, num_warps=1)
