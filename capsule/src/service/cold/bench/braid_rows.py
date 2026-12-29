"""Give each target query native decode geometry, without duplicating page maps."""

from __future__ import annotations
from bench import astra_iso as iso
from bench.wise_runtime import once


def transform(src):
    s = iso.transform(src)  # checks the entire pinned kernel and fixes the split tree
    s = once(
        s, "    QLEN: tl.constexpr,", "    PACK: tl.constexpr,\n    QLEN: tl.constexpr,"
    )
    s = once(
        s,
        "    b = tl.program_id(0) // HEADS_K",
        "    packed = tl.program_id(0) // HEADS_K\n    b = packed // PACK",
    )
    # Physical request for page and length reads. Its logical causal end
    # advances by one per verifier row, including rejected proposals.
    s = once(
        s,
        "    seqlen = tl.load(SeqLens + b)",
        "    seqlen = tl.load(SeqLens + b) - (PACK - 1) + packed % PACK",
    )
    s = once(s, "    token = b * QLEN", "    token = packed * QLEN")
    # Keep token-major Q, relative bias and split-major partial output exactly
    # as laid out. Only metadata uses a physical owner. No cache copies.
    s = once(
        s,
        "    assert qlen * batch == tokens",
        """    assert qlen * batch == tokens
    if k_scale is not None or v_scale is not None or qlen not in (1, 2, 4, 8):
        raise ValueError("expected equal-width BF16 verification")
    pack = qlen
    if pack > 1:
        seen = globals().setdefault('_braid_seen', set())
        tag = (batch, pack, window_size_left is not None)
        if tag not in seen:
            seen.add(tag)
            print('Braid attention:', *tag, flush=True)
    batch = tokens
    qlen = 1""",
    )
    s = once(
        s,
        "        heads_k,\n        qlen,",
        "        heads_k,\n        pack,\n        qlen,",
    )
    compile(s, iso.KERNEL, "exec")
    return s


def changes(root=iso.KERNEL_ROOT):
    p = root / iso.KERNEL
    return {p: transform(p.read_text())}


def inject(script):
    script = once(
        script,
        "SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=0",
        "SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=1",
    )
    script = once(
        script, "INKLING_GB10_ATTENTION_LANE=fa4", "INKLING_GB10_ATTENTION_LANE=compact"
    )
    return once(
        iso.inject(script), "bench.astra_iso install", "bench.braid_rows install"
    )


if __name__ == "__main__":
    import sys

    if sys.argv[1:] != ["install"]:
        raise SystemExit("expected install")
    for p, src in changes().items():
        p.write_text(src)
