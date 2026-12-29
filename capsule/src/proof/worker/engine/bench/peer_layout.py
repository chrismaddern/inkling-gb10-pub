def transpose(t, b, *, paired=False):
    if b.ndim != 3 or b.dtype != t.uint8 or not b.is_contiguous():
        raise ValueError("physical NVFP4 bytes")
    e, n, h = b.shape
    if n % (128 if paired else 64) or h not in (576, 1152):
        raise ValueError("unsupported weight shape")
    result = t.empty_like(b)
    for start in range(0, e, 4):
        sl = slice(start, start + 4)
        v = b[sl].view(-1, n // 64, 4, 2, 8, h).permute(0, 1, 5, 3, 2, 4)
        out = result[sl].view(-1, n // 64, h, 2, 4, 8)
        x, y = v[:, :, :, 0], v[:, :, :, 1]
        out[:, :, :, 0] = (x & 15) | (y << 4)
        out[:, :, :, 1] = (x >> 4) | (y & 240)
        for j in range(2):
            lo = (out[:, :, :, 0] >> (4 * j)) & 15
            hi = (out[:, :, :, 1] >> (4 * j)) & 15
            if not t.equal(v[:, :, :, j], lo | (hi << 4)):
                raise ValueError("weight round trip")
    if paired:
        # Interleave each pair in-place in the disposable copy. Hold at
        # most one four-expert temporary during the conversion.
        for start in range(0, e, 4):
            target = result[start : start + 4]
            tmp = target.view(-1, n // 128, 2, h * 2, 32).transpose(2, 3).contiguous()
            if not t.equal(
                tmp.transpose(2, 3), target.view(-1, n // 128, 2, h * 2, 32)
            ):
                raise ValueError("pair copy")
            target.copy_(tmp.view_as(target))
            del tmp
    return result


