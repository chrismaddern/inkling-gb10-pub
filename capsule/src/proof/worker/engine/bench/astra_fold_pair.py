"""Place two adjacent 64-row sectors under the same zero decision.

Split uses the Fold block unchanged with a different source stride. Joined
issues both halves of the column from one 256-thread CTA. Same serialized
K order and independent raw or five-bit scale choice for each half.
"""

from __future__ import annotations

from bench import astra_fold as fold


def source(x, batch, tx, fused):
    if fused:
        return batch * 512 + tx * 2
    return batch * 512 + (tx // 4) * 16 + 8 * x + (tx % 4) * 2


def slot(turn, rep, tx):
    part = tx % 8
    coord = tx // 8
    row = ((rep % 2) * 16 + coord // 2) ^ part
    return turn * 8192 + (rep // 2) * 1024 + part * 128 + row * 4 + (coord % 2) * 2


def scale(bx, turn, tx):
    return bx * 128 + 64 * (tx // 128), turn * 2 + tx // 128, tx % 128


def split(source):
    s = fold.kernel(source)
    s = fold.control.codec.direct.replace_once(
        s,
        "n0 * (self.k // 8) + batch * 256 + tx * 2",
        "(n0 // 128) * (self.k * 16) + batch * 512 + coordinate * 16 + ((n0 // 64) % 2) * 8 + part * 2",
    )
    compile(s, "<fold split>", "exec")
    return s


def joined(source):
    s = fold.kernel(source)

    def change(old, new):
        nonlocal s
        s = fold.control.codec.direct.replace_once(s, old, new)

    change("grid=(self.n // 64, 128, 1)", "grid=(self.n // 128, 128, 1)")
    change("block=(128, 1, 1)", "block=(256, 1, 1)")
    change("n0 = bx * 64", "n0 = bx * 128")
    change(" + bx])", " + bx * 2 + warp // 4])")
    change("2 * (64 + self.rows)", "2 * (128 + self.rows)")
    change(
        "(2, 64, self.words), stride=(64 * self.words",
        "(2, 128, self.words), stride=(128 * self.words",
    )
    change("part = tx % 4", "part = tx % 8")
    change("coordinate = tx // 4", "coordinate = tx // 8")
    change("batch * 256 + tx * 2", "batch * 512 + tx * 2")
    change("^ (part * 2)", "^ part")
    change("buffer * 4096 + (rep // 2) * 512", "buffer * 8192 + (rep // 2) * 1024")
    change("lane8 = lane ^ (warp * 2)", "lane8 = lane ^ warp")
    change("buffer * 4096 + half * 512", "buffer * 8192 + half * 1024")
    # All threads participate in staging the activations. Both scale
    # halves below share that one handle for each input row.
    change("self.vectors + 127) // 128", "self.vectors + 255) // 256")
    change("chunk = tx + rep * 128", "chunk = tx + rep * 256")
    change(
        "row = tx // self.groups + rep * (128 // self.groups)",
        "row = tx // self.groups + rep * (256 // self.groups)",
    )
    change(
        "cutlass.range_constexpr(self.tile_k // 128)",
        "cutlass.range_constexpr(self.tile_k // 256)",
    )
    change("(2, self.groups, 64), stride=", "(4, self.groups, 64), stride=")
    change("(2, 64, self.groups), stride=", "(4, 64, self.groups), stride=")
    a = s.index("        if sfb[")
    b = s.index("        for rep in cutlass.range_constexpr(self.tile_k // 256)", a)
    block = s[a:b]
    change(
        block,
        "        sn = n0 + (tx // 128) * 64\n        bank = buffer * 2 + tx // 128\n        local_tx = tx % 128\n"
        + block.replace("n0", "sn")
        .replace("tx +", "local_tx +")
        .replace("buffer * 64", "bank * 64"),
    )
    change(
        "lane_row = warp * 16",
        "scale_bank = buffer * 2 + warp // 4\n                        lane_row = (warp % 4) * 16",
    )
    if s.count("sw[buffer,") != 4:
        raise ValueError("unexpected scale read")
    s = s.replace("sw[buffer,", "sw[scale_bank,")
    # This generator has only the K512 specialization. Make the unreachable
    # alternate scale branch syntactically independent of the K512 variables.
    change("sw[scale_bank, warp * 16", "sw[buffer * 2 + warp // 4, (warp % 4) * 16")
    compile(s, "<fold joined>", "exec")
    return s
