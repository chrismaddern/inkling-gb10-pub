"""Cold K512 overlay. Whole 64-output tiles escape to original scale bytes.

Only the decode verifier reads the side representation. One index per tile,
relative to the beginning of its expert: nonnegative is a broadcast bias,
negative is the negated offset in words of a fully raw tile. No KV changes.
"""

from __future__ import annotations
from hashlib import sha256
from pathlib import Path
import re
import time

from bench import astra_crimp as codec

MARK = "Crimp checked scales "
BANK_LIMIT = 960 * 1024**2
PINS = {
    "astra_bellows.py": "a0497936dcfde17e390038f6a7e8d1d9cc82f92838180a2f9a9fc007e98c7557",
    "astra_bellows_kernel.py": "9dba7e60933f95126c6a4e8990d57969808f8e16714a088747ce9823c25bf29d",
}
_bank = {}


def shape(k, raw):
    if not 0 <= raw <= 128 * 36:
        raise ValueError("raw tile count")
    pitch = 2304 * codec.words(k) + 64
    return pitch, 128 * pitch + raw * k


def repack(torch, data, k):
    if (
        data.dtype != torch.uint8
        or data.shape != (128, 2304, k // 16)
        or not data.is_contiguous()
    ):
        raise ValueError("scale geometry")
    groups = k // 64
    wp = codec.words(k)
    view = data.view(128, 18, groups, 32, 2, 2, 4).permute(0, 1, 4, 2, 5, 3, 6)
    bias = view.amin((3, 4, 5, 6)).reshape(128, 36)
    peak = view.amax((3, 4, 5, 6)).reshape(128, 36)
    escaped = ((peak - bias) > 31) | (bias >= 128)
    raw = int(escaped.sum().item())
    pitch, size = shape(k, raw)
    out = torch.zeros((size, 4), device=data.device, dtype=torch.uint8)
    main = out[: 128 * pitch].view(128, pitch, 4)
    bank = main[:, 36 * wp * 64 : 36 * wp * 64 + 36].view(torch.int32).squeeze(-1)
    pos = escaped.view(-1).cumsum(0, dtype=torch.int32).view(128, 36) - 1
    start = torch.arange(128, device=data.device, dtype=torch.int32)[:, None] * pitch
    bank.copy_(
        torch.where(escaped, start - (128 * pitch + pos * k), bias.int() * 0x01010101)
    )
    if not torch.equal(bank < 0, escaped):
        raise ValueError("escaped label")
    # The side stream follows the fixed slots. Pack and invert in bounded chunks.
    tail = out[128 * pitch :].view(raw, groups, 64, 4)
    for i in range(0, 128, 16):
        sl = slice(i, i + 16)
        scales = view[sl].reshape(16, 36, groups, 64, 4)
        header = bank[sl]
        mask = header < 0
        blocks = scales[mask]
        tail[pos[sl][mask].long()] = blocks
        planes = main[sl, : 36 * wp * 64].view(16, 36, wp, 64, 4)
        delta = scales - bias[sl, :, None, None, None]
        for j in range(groups):
            q, r = divmod(5 * j, 8)
            x = delta[:, :, j]
            planes[:, :, q] |= x << r
            if r > 3:
                planes[:, :, q + 1] |= x >> (8 - r)
        for j in range(groups):
            q, r = divmod(5 * j, 8)
            x = planes[:, :, q] >> r
            if r > 3:
                x |= planes[:, :, q + 1] << (8 - r)
            delta[:, :, j] = (x & 31) + header.view(torch.uint8).reshape(16, 36, 1, 4)
        # Rebuild using stored addresses, not the packing prefix sum.
        offset = (start[sl] - header - 128 * pitch)[mask]
        if not (offset % k == 0).all().item():
            raise ValueError("unaligned raw scale tile")
        delta[mask] = tail[(offset // k).long()]
        if not torch.equal(delta.reshape(view[sl].shape), view[sl]):
            raise ValueError("failed to restore every original scale byte")
    return out, raw


RAW = """        if sfb[self.n * ((5 * (self.k // 64) + 7) // 8) + n0 // 64] < 0:
            base = -sfb[self.n * ((5 * (self.k // 64) + 7) // 8) + n0 // 64]
            for rep_raw in cutlass.range_constexpr(4):
                pos_raw = tx + rep_raw * 128
                src_raw = stage * 512 + pos_raw
                at_raw = Int32(0)
                len_raw = Int32(0)
                if src_raw < self.k:
                    at_raw = base + src_raw
                    len_raw = Int32(4)
                copy4(sw.iterator + buffer * 64 * self.groups + pos_raw, sfb.iterator + at_raw, len_raw)
        else:
"""


def kernel(source):
    text = codec.kernel(source)
    once = codec.direct.replace_once
    text = once(
        text,
        "cute.make_layout(b_pitch))",
        "cute.make_layout(cute.size(sfb, mode=[0]) - expert * b_pitch))",
    )
    text = once(text, codec.STAGE, RAW + indent(codec.STAGE))
    prefix, read = codec.DECODE.split("                        low = ", 1)
    return once(
        text,
        codec.DECODE,
        prefix
        + """                        sfw = cutlass.Uint32(0)
                        if cutlass.Int32(bias) < 0:
                            sfw = cutlass.Uint32(sw[buffer, half, lane_row])
                        else:
"""
        + indent("                        low = " + read),
    )


def indent(text):
    return "".join("    " + line for line in text.splitlines(keepends=True))


def fetch(torch, sb, k):
    key = sb.data_ptr()
    if key not in _bank:
        if torch.cuda.is_current_stream_capturing() or len(_bank) >= 40:
            raise ValueError("unexpected scale owner")
        before = time.perf_counter()
        buf, raw = repack(torch, sb.view(torch.uint8).view(128, 2304, k // 16), k)
        _bank[key] = (sb, k, buf)
        if sum(x.numel() for _, _, x in _bank.values()) > BANK_LIMIT:
            raise ValueError("unexpected side bytes")
        print(
            f"{MARK}{k} {raw} {buf.numel()} {round((time.perf_counter() - before) * 1e6)}",
            flush=True,
        )
    src, width, packed = _bank[key]
    if (
        width != k
        or src.device != sb.device
        or src.numel() != sb.numel()
        or src.data_ptr() != key
    ):
        raise ValueError("unstable scale storage")
    return packed


def witness(log):
    lines = [line.split(MARK, 1)[1] for line in log.splitlines() if MARK in line]
    counts = {k: 0 for k in codec.direct.KS}
    result = {k: dict(tiles=0, raw=0, bytes=0, setup_us=0) for k in counts}
    for line in lines:
        if not re.fullmatch(r"\d+ \d+ \d+ \d+", line):
            raise ValueError("bad scale receipt")
        k, raw, n, us = map(int, line.split())
        if n != 4 * shape(k, raw)[1] or us <= 0:
            raise ValueError("scale layout mismatch")
        v = result[k]
        v["raw"] += raw
        v["tiles"] += 36 * 128
        v["bytes"] += n
        v["setup_us"] += us
        counts[k] += 1
    if (
        set(counts.values()) != {20}
        or sum(v["bytes"] for v in result.values()) > BANK_LIMIT
    ):
        raise ValueError("missing scale tensors or bank limit")
    return result


