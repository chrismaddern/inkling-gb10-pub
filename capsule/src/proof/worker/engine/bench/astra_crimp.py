"""Isolated fixed-rate NVFP4 weight-scale transport, not a model install.

One block has 64 rows. Store four independent column lanes of eight deltas
in five byte planes each. Five consecutive 64-word rows feed one K512 stage.
Rows outside a final partial stage are zero filled. Reject unencodable tiles.
"""

from __future__ import annotations

from bench import moe_independent_grouped as direct


def words(k):
    if k not in direct.KS:
        raise ValueError("unsupported projection")
    return (5 * (k // 64) + 7) // 8


def pack(vals):
    if len(vals) not in (2, 4, 8) or not all(0 <= x <= 31 for x in vals):
        raise ValueError("not representable")
    return sum(x << (5 * i) for i, x in enumerate(vals)).to_bytes(
        (5 * len(vals) + 7) // 8, "little"
    )


def recover(arr, i):
    q, r = divmod(5 * i, 8)
    out = arr[q] >> r
    if r > 3:
        out = (out & ((255 >> r) * 0x01010101)) | (
            (arr[q + 1] & ((31 >> (8 - r)) * 0x01010101)) << (8 - r)
        )
    return out & 0x1F1F1F1F


def repack(torch, data, k):
    """Checked PyTorch reference. Avoid full-size promoted copies when packing."""
    groups = k // 64
    wp = words(k)
    if (
        data.dtype != torch.uint8
        or data.shape != (128, 2304, k // 16)
        or not data.is_contiguous()
    ):
        raise ValueError("unexpected scale buffer")
    out = torch.zeros((128, 36 * wp * 64 + 64, 4), device=data.device, dtype=data.dtype)
    for a, b in zip(data.split(4), out.split(4), strict=True):
        # CUTLASS [128-row block, K64, low five row bits, high two bits, 4].
        original = a.view(4, 18, groups, 32, 2, 2, 4).permute(0, 1, 4, 2, 5, 3, 6)
        scales = original.reshape(4, 36, groups, 64, 4)
        bias = scales.amin((2, 3, 4), keepdim=True)
        delta = scales - bias
        if delta.max().item() > 31:
            raise ValueError("tile requires raw fallback, isolated probe only")
        b[:, 36 * wp * 64 : 36 * wp * 64 + 36] = bias.reshape(4, 36, 1)
        planes = b[:, : 36 * wp * 64].view(4, 36, wp, 64, 4)
        for i in range(groups):
            q, r = divmod(5 * i, 8)
            x = delta[:, :, i]
            planes[:, :, q] |= x << r
            if r > 3:
                planes[:, :, q + 1] |= x >> (8 - r)
        for i in range(groups):
            q, r = divmod(5 * i, 8)
            x = planes[:, :, q] >> r
            if r > 3:
                x |= planes[:, :, q + 1] << (8 - r)
            delta[:, :, i] = (x & 31) + bias[:, :, 0]
        if not torch.equal(delta.reshape(original.shape), original):
            raise ValueError("changed scale byte")
    return out


STAGE = """        planes = ((self.k // 64) * 5 + 7) // 8
        for part in cutlass.range_constexpr(3):
            offset = tx + part * 128
            if offset < 320:
                src_plane = stage * 320 + offset
                src_idx = Int32(0)
                nbytes = Int32(0)
                if src_plane < planes * 64:
                    src_idx = n0 * planes + src_plane
                    nbytes = Int32(4)
                copy4(sw.iterator + buffer * 64 * self.groups + offset, sfb.iterator + src_idx, nbytes)
"""
DECODE = """                        lane_row = warp * 16 + group + (lane % 2) * 8
                        low = cutlass.Uint32(sw[buffer, (half * 5) // 8, lane_row])
                        if cutlass.const_expr((half * 5) % 8 > 3):
                            high = cutlass.Uint32(sw[buffer, (half * 5) // 8 + 1, lane_row])
                            lo_mask = cutlass.Uint32(0x01010101 * (255 >> ((half * 5) % 8)))
                            hi_mask = cutlass.Uint32(0x01010101 * (31 >> (8 - ((half * 5) % 8))))
                            sfw = (((low >> ((half * 5) % 8)) & lo_mask) | ((high & hi_mask) << (8 - ((half * 5) % 8)))) + bias
                        else:
                            sfw = ((low >> ((half * 5) % 8)) & cutlass.Uint32(0x1f1f1f1f)) + bias
"""


def kernel(source):
    text = direct.generate(source)
    once = direct.replace_once
    text = once(
        text,
        "b_slab = expert * ((self.n + 127) // 128)",
        "b_pitch = self.n * ((5 * (self.k // 64) + 7) // 8) + 64",
    )
    text = once(
        text, "sfb.iterator + b_slab * slab,", "sfb.iterator + expert * b_pitch,"
    )
    text = once(
        text,
        "cute.make_layout(((self.n + 127) // 128) * slab))",
        "cute.make_layout(b_pitch))",
    )
    # Only the weight-scale path changes. Preserve activation scales, both
    # staged value copies, barrier order and the exact sequence of MMA atoms.
    start = text.index(
        "        for rep in cutlass.range_constexpr(self.tile_k // 128):"
    )
    lo = text.index("            global_row = n0 + row", start)
    end = text.index("            if row < self.rows:", lo)
    text = text[:start] + STAGE + text[start:lo] + text[end:]
    text = once(
        text,
        "        n0 = bx * 64\n",
        "        n0 = bx * 64\n        bias = cutlass.Uint32(sfb[self.n * ((5 * (self.k // 64) + 7) // 8) + bx])\n",
    )
    lo = text.index("                        sfw = cutlass.Uint32(")
    hi = text.index("                        sfx = cutlass.Uint32(", lo)
    text = text[:lo] + DECODE + text[hi:]
    compile(text, "<five-plane>", "exec")
    return text
