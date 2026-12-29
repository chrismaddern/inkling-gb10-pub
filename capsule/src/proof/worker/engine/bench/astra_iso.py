"""Keep the BF16 singleton attention arithmetic without serializing requests."""

from __future__ import annotations
from hashlib import sha256
from bench.trace import KERNEL_ROOT
from bench.wise_runtime import once

KERNEL = "inkling2_decode_attention_sm90.py"
PIN = "2a31afea7549ca4efd09216e6452547c50e9fddc7ca98f8b5bcad835b1d51c85"


def transform(src):
    if sha256(src.encode()).hexdigest() != PIN:
        raise ValueError("unrecognized attention source")
    # Only the wave-fill heuristic changes. Keep the real grid, row strides,
    # sequence lengths, page maps and writes. The ordinary selector changes
    # both split count and (at its threshold) the softmax tile width.
    text = once(
        src,
        "    max_splits = max(1, min(2 * sms // max(1, batch * heads_k), MAX_SPLITS))\n",
        "    plan_batch = 1 if qlen == 1 and k_scale is None else batch\n"
        "    max_splits = max(1, min(2 * sms // max(1, plan_batch * heads_k), MAX_SPLITS))\n",
    )
    compile(text, KERNEL, "exec")
    return text


def changes(root=KERNEL_ROOT):
    kernel = root / KERNEL
    return {kernel: transform(kernel.read_text())}


def inject(script):
    anchor = "PYTHONPATH=/opt/inkling-bench python3 -m bench.continuous install && "
    return once(
        script,
        anchor,
        "PYTHONPATH=/opt/inkling-bench python3 -m bench.astra_iso install && " + anchor,
    )


if __name__ == "__main__":
    import sys

    if sys.argv[1:] != ["install"]:
        raise SystemExit("expected install")
    for p, src in changes().items():
        p.write_text(src)
