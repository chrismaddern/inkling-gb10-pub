"""Fold: a sector per NVFP4 input coordinate. Isolated synthetic kernel only.

In a 64-output block, one K coordinate occupies exactly one 32-byte
sector. Two halves of one output warp share each byte. Two coordinates
become one shared-memory row; the B8 transpose and a nibble exchange
restore the original four registers before the first multiply.
"""

from __future__ import annotations

from bench import astra_crimp_native as control


def tile(data, k):
    """CPU reference for one 64-row block, including both signs of zero."""
    if k not in (1152, 2304) or len(data) != 32 * k:
        raise ValueError("tile geometry")
    result = bytearray(len(data))
    for col in range(k):
        for i in range(32):
            lo = 16 * (i // 8) + i % 8
            pos = lo * (k // 2) + col // 2
            shift = 4 * (col & 1)
            result[32 * col + i] = ((data[pos] >> shift) & 15) | (
                ((data[pos + 4 * k] >> shift) & 15) << 4
            )
    return result


def slot(col, warp):
    return (
        2048 * (col // 64)
        + 512 * warp
        + 16 * ((col % 64 // 2) ^ (warp * 2))
        + 8 * (col & 1)
    )


def merge(a, b):
    m = 0x0F0F0F0F
    return (a & m) | ((b & m) << 4), ((a >> 4) & m) | (b & (~m))


def words(rows, k):
    if (
        k not in (1152, 2304)
        or not 1 <= len(rows) <= 16
        or any(len(r) != k // 2 for r in rows)
    ):
        raise ValueError("require every consumer of one active expert")
    out = [0] * (k // 32)
    for row in rows:
        for j, b in enumerate(row):
            out[j // 16] |= (int(bool(b & 7)) | (int(bool(b & 112)) << 1)) << (
                2 * (j % 16)
            )
    return out


STAGE = """    def stage_weights(self, b, shared, tx, n0, stage, buffer, live, expert):
        part = tx % 4
        coordinate = tx // 4
        # 4 x 8 bytes per sector. All four copy lanes take the same decision.
        for rep in cutlass.range_constexpr(16):
            batch = stage * 16 + rep
            count8 = Int32(0)
            addr8 = Int32(0)
            if batch < self.k // 32:
                flags = cutlass.Uint32(live[expert * (self.k // 32) + batch])
                bit = (flags >> coordinate) & cutlass.Uint32(1)
                count8 = Int32(bit) * 8
                addr8 = n0 * (self.k // 8) + batch * 256 + tx * 2
            row8 = ((rep % 2) * 16 + coordinate // 2) ^ (part * 2)
            dest8 = buffer * 4096 + (rep // 2) * 512 + part * 128 + row8 * 4 + (coordinate % 2) * 2
            copy8(shared.iterator + dest8, b.iterator + addr8, count8)

"""

READ = """                lane8 = lane ^ (warp * 2)
                start8 = buffer * 4096 + half * 512 + warp * 128 + lane8 * 4
                e0, o0, e1, o1 = load_a4(weights.iterator + start8)
                low4 = cutlass.Uint32(0x0f0f0f0f)
                high4 = cutlass.Uint32(0xf0f0f0f0)
                a0 = Int32((cutlass.Uint32(e0) & low4) | ((cutlass.Uint32(o0) & low4) << 4))
                a1 = Int32(((cutlass.Uint32(e0) >> 4) & low4) | (cutlass.Uint32(o0) & high4))
                a2 = Int32((cutlass.Uint32(e1) & low4) | ((cutlass.Uint32(o1) & low4) << 4))
                a3 = Int32(((cutlass.Uint32(e1) >> 4) & low4) | (cutlass.Uint32(o1) & high4))
"""


def kernel(source):
    s = control.kernel(source)

    def change(old, new):
        nonlocal s
        s = control.codec.direct.replace_once(s, old, new)

    a = s.index("@dsl_user_op\ndef copy16(")
    b = s.index("@dsl_user_op\ndef load_a4(", a)
    op = s[a:b]
    change(
        op,
        op
        + op.replace("copy16(", "copy8(")
        .replace("cp.async.cg.", "cp.async.ca.")
        .replace(", 16, $2;", ", 8, $2;"),
    )
    change("x4.m8n8.shared.b16", "m16n16.x2.trans.shared.b8")
    a = s.index("    def stage_weights(")
    change(s[a : s.index("    @cute.jit", a)], STAGE)
    a = s.index("                ar = warp * 16")
    change(s[a : s.index("                for mi in", a)], READ)
    change(
        "sfb, weights, acts, sw, sx, tx, m0, n0, stage, buffer",
        "sfb, live, expert, weights, acts, sw, sx, tx, m0, n0, stage, buffer",
    )
    change(
        "self.stage_weights(b, weights, tx, n0, stage, buffer)",
        "self.stage_weights(b, weights, tx, n0, stage, buffer, live, expert)",
    )
    change(
        "sfb, weights, acts, sw, sx, tx, m0, n0, 0, 0",
        "sfb, live, expert, weights, acts, sw, sx, tx, m0, n0, 0, 0",
    )
    change(
        "                    sfb,\n                    weights,",
        "                    sfb,\n                    live,\n                    expert,\n                    weights,",
    )
    change("alpha, out_local, bx)", "alpha, out_local, bx, live, expert)")
    change("alpha, out, bx):", "alpha, out, bx, live, expert):")
    for tail in ("    ):", "        stream: cuda.CUstream,"):
        change(
            "        indptr: cute.Tensor,\n" + tail,
            "        indptr: cute.Tensor,\n        live: cute.Tensor,\n" + tail,
        )
    change("alpha, out, indptr).launch(", "alpha, out, indptr, live).launch(")
    compile(s, "<fold>", "exec")
    return s


def build(module, k, width):
    import cutlass
    import cutlass.cute as cute

    if k not in (1152, 2304) or width not in (8, 16, 32):
        raise ValueError("unsupported projection")
    op = module.GroupedIndependentSmall(2304, k, width, 512)
    fake = cute.runtime.make_fake_compact_tensor
    args = [
        fake(cutlass.Int32, (cute.sym_int(),), assumed_align=a)
        for a in (32, 32, 16, 16)
    ]
    args.extend(
        [
            fake(cutlass.Float32, (1,), assumed_align=4),
            fake(cutlass.BFloat16, (cute.sym_int(),), assumed_align=16),
            fake(cutlass.Int32, (129,), assumed_align=4),
            fake(cutlass.Int32, (128 * (k // 32),), assumed_align=16),
        ]
    )
    return cute.compile(
        op.launch,
        *args,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )
