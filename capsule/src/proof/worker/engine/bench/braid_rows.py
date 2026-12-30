"""Give each target query native decode geometry, without duplicating page maps."""

from __future__ import annotations
from bench import astra_iso as iso
from bench.wise_runtime import once


"""Index the existing BF16 one-query attention by physical owner offsets."""
def offsets(s,once):
    s=once(s,'    SeqLens,\n','    SeqLens,\n    Offsets,\n')
    s=once(s,'    b = packed // PACK','''    if USE_OFFSETS:
        # For three owners ptr[3] is the terminal sentinel, always 16.
        b = ((packed >= tl.load(Offsets + 1)).to(tl.int32)
             + (packed >= tl.load(Offsets + 2)).to(tl.int32)
             + (packed >= tl.load(Offsets + 3)).to(tl.int32))
        for edge in tl.static_range(4, OWNERS):
            b = b + (packed >= tl.load(Offsets + edge)).to(tl.int32)
    else:
        b = packed // PACK''')
    s=once(s,'    PACK: tl.constexpr,','    OWNERS: tl.constexpr,\n    USE_OFFSETS: tl.constexpr,\n    PACK: tl.constexpr,')
    s=once(s,'    seqlen = tl.load(SeqLens + b) - (PACK - 1) + packed % PACK',
        '''    if USE_OFFSETS:
        seqlen = tl.load(SeqLens + b) - tl.load(Offsets + b + 1) + packed + 1
    else:
        seqlen = tl.load(SeqLens + b) - (PACK - 1) + packed % PACK''')
    s=once(s,'    pack = qlen\n','''    from bench import compact_rows
    owners = batch
    offsets = compact_rows.prefix(batch, qlen, q.device)
    pack = qlen
''')
    s=once(s,'        seqused_k,\n        rel_bias,',
           '        seqused_k,\n        offsets if offsets is not None else seqused_k,\n        rel_bias,')
    s=once(s,'        heads_k,\n        pack,','        heads_k,\n        owners,\n        offsets is not None,\n        pack,')
    compile(s,'single-query attention','exec')
    return s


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
        """    triple = 3 <= batch <= 8 and tokens == 16 and qlen == 16//batch
    if not triple and qlen * batch != tokens:
        raise ValueError("unrecognized compact query shape")
    if k_scale is not None or v_scale is not None or (not triple and qlen not in (1, 2, 4, 8) and (batch,qlen)!=(1,16)):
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
    s = offsets(s,once)
    narrow = s
    from bench import group_wide, group_rag
    wide = group_wide.transform(s)
    rag = group_rag.transform(s)
    if group_wide.sha(wide) != group_wide.VARIANT or group_rag.sha(rag) != group_rag.VARIANT:
        raise ValueError("different grouped kernels")
    # Keep the fixed and irregular Triton entry points distinct. Inactive
    # layouts route to the unchanged Braid implementation. Four-request
    # local windows did not have consistent savings, so keep Braid there.
    prefix = s + "\n_unshared = decode_partials\n\n"
    if not (wide.startswith(prefix) and rag.startswith(prefix)):
        raise ValueError("different grouped signatures")
    tail = rag[len(prefix):]
    if tail.count("_quartet") != 2 or tail.count("_unshared(") != 1:
        raise ValueError("different grouped calls")
    tail = tail.replace("_quartet", "_irregular_quartet").replace("_unshared(", "_fixed_or_single(")
    tail = once(tail, "if (seqused_k.shape[0],tokens) not in ((3,16),(4,16)):",
        "if (seqused_k.shape[0],tokens) not in ((3,16),(4,16)) or (seqused_k.shape[0] == 4 and window_size_left is not None):")
    s = wide + "\n_fixed_or_single = decode_partials\n\n" + tail
    if not s.startswith(narrow + "\n_unshared = decode_partials\n\n"):
        raise ValueError("changed fallback")
    fallback = once(narrow, '    triple = 3 <= batch <= 8 and tokens == 16 and qlen == 16//batch\n', '    budget = 32 if batch in (7,8) else 16\n    triple = 3 <= batch <= 8 and tokens == budget and qlen == budget//batch\n    if batch in (7,8) and qlen > 1 and not triple:\n        raise ValueError("unexpected seven/eight-owner attention geometry")\n')
    s = fallback + s[len(narrow):]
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
