"""Try the existing K512 direct workload inside a disposable variable-width verifier."""
from __future__ import annotations

import argparse
from collections import Counter
from contextvars import ContextVar
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
from statistics import median

from bench import moe_independent_grouped as direct
from bench import four_scales as scales
from bench import four_occupancy as occ, sector_down
from research.four_joined_gate import runtime as jg
from bench.trace import ROOT
from bench.wise_runtime import once

FLAG = 'INKLING_GB10_NARROW_PANEL'
MOUNT = '/opt/inkling-narrow-source.py'
GENERATED = Path('/tmp/inkling-narrow-k512.py')
MARK = 'Narrow: raw BF16 warmup and 44+44 target projections checked'
SCHEDULE = ('reference', 'A', 'narrow', 'A')
# The panel/narrow installers run before the server's sitecustomize is on
# PYTHONPATH. Pin the pristine image file, not the later EP compatibility edit.
MOE_SHA = '8814b6337121acc877d74dd4c638d583a43bce6f19a8cbac42996b431691b432'
EXPERTS, N = 128, 2304
_active = ContextVar('target_only_narrow', default=False)
_warm = Counter()
_captured = Counter()


def projection_sizes(k, rows):
    if k not in (1152, 2304):
        raise ValueError('unexpected exact FP4 projection width')
    # The last possible expert-local scale slab in the checked kernel.
    slabs = 1 + (rows - 1 + (EXPERTS - 1) * 127) // 128
    return dict(weight=EXPERTS * N * (k // 2), weight_scale=EXPERTS * N * (k // 16),
                activation_scale_min=slabs * 128 * (k // 16))


def target_only(experts, x, weights, ids, combine):
    if _active.get():
        raise ValueError('nested target expert dispatch')
    token = _active.set(True)
    try:
        return experts(x, weights, ids, combine=combine)
    finally:
        _active.reset(token)


@lru_cache(maxsize=6)
def _launch(k, device, tile_rows):
    import torch
    if torch.cuda.is_current_stream_capturing():
        raise ValueError('narrow target must warm both kernels before capture')
    from bench import ranked_far
    ranked_far.prime()
    return direct.prepare(_module(), N, k, tile_rows), torch.ones(1, dtype=torch.float32, device=device)


@lru_cache(maxsize=1)
def _module():
    return direct.load_generated(GENERATED)


def matmul(stock, **kw):
    if not _active.get():
        return stock(**kw)

    import torch

    a, sa, b, sb, ptr = (kw[n] for n in ('values', 'scales', 'weight', 'weight_scales', 'offsets'))
    k = a.shape[-1] * 2
    tokens = kw['tokens']
    pair = occ.shape(tokens)
    if tokens == 12:
        raise ValueError('no 12-row graph in this sealed profile')
    rows = tokens * 8
    sizes = projection_sizes(k, rows)
    if (tokens not in (4,8,16,32) or a.shape != (rows, k // 2) or b.shape != (EXPERTS, N, k // 2)
            or ptr.shape != (EXPERTS + 1,) or ptr.dtype != torch.int32 or not a.is_cuda
            or a.dtype != torch.uint8 or b.dtype != torch.uint8
            or sa.element_size() != 1 or sb.element_size() != 1
            or sa.numel() < sizes['activation_scale_min'] or sb.numel() != sizes['weight_scale']
            or any(not x.is_contiguous() or x.device != a.device for x in (a, sa, b, sb, ptr))):
        raise ValueError('narrow projection requires the checked native packed layout')
    if any(x.data_ptr() % alignment for x, alignment in ((a, 32), (b, 32), (sa, 16), (sb, 16), (ptr, 4))):
        raise ValueError('unaligned packed view')

    launch, alpha = _launch(k, a.device, max(8,tokens))
    out = torch.empty((rows, N), device=a.device, dtype=torch.bfloat16)
    # .view (not .reshape or .contiguous) cannot duplicate any weight slab.
    packed = scales.codec.fetch(torch,sb,k)
    if k == 1152:
        sector_down.down(torch,tokens,a,sa,b,packed,ptr,alpha,out,launch)
    elif k == 2304:
        jg.gate(torch,tokens,a,sa,b,packed,ptr,alpha,out,launch)
    else:
        raise ValueError('unexpected paired projection')
    capture = torch.cuda.is_current_stream_capturing()
    if not capture:
        # Check every target warmup against stock operands and raw output bits.
        # Never enter this synchronized readback after a real request starts.
        if _captured[pair,k]:
            raise ValueError('target verification lost its captured narrow graph')
        reference = stock(**kw)
        if not torch.equal(reference.view(torch.int16), out.view(torch.int16)):
            raise ValueError('target warmup changed BF16 projection bits')
    occ.record(pair,k,capture,_warm,_captured)
    return out


def instrument(text):
    if sha256(text.encode()).hexdigest() != MOE_SHA:
        raise ValueError('need the pristine target MoE')
    text = once(text, '        values, scales, amax = experts_sm120.nvfp4_routed_quantize(\n',
                '        from bench.joined_panel import matmul\n'
                '        values, scales, amax = experts_sm120.nvfp4_routed_quantize(\n')
    for lhs in ('gate_up', 'down'):
        start = f'        {lhs} = grouped_sm120.nvfp4_expert_matmul(\n'
        text = once(text, start, f'        {lhs} = matmul(grouped_sm120.nvfp4_expert_matmul,\n')
    anchor = '        weights, ids = self.gate(x)\n        if total_tokens is not None:\n'
    text = once(text, anchor, '        weights, ids = self.gate(x)\n'
                '        if (forward_batch is not None and forward_batch.forward_mode.is_target_verify()\n'
                '                and self.experts._routed_kernels == torch.uint8):\n'
                '            if total_tokens is not None or get_parallel().moe_tp_size != 1:\n'
                '                raise ValueError("narrow trace requires one owner of the grouped experts")\n'
                '            from bench.joined_panel import target_only\n'
                '            return target_only(self.experts, x, weights, ids, combine)\n'
                '        if total_tokens is not None:\n')
    text = once(text, '        weights, ids = self.gate(x)\n',
                '        if forward_batch is not None and forward_batch.forward_mode.is_target_verify():\n'
                '            from bench import solo_rows, four_occupancy\n'
                '            x = solo_rows.mask(torch,x,four_occupancy.shape(x.shape[0]))\n'
                '        weights, ids = self.gate(x)\n')
    text = occ.dense_m32.instrument(text)
    compile(text, '<narrow-experts>', 'exec')
    return text


def install(root=ROOT):
    if (os.getenv(FLAG) != "1" or os.getenv("INKLING_FULL_K512") != "1"
            or not scales.active() or os.getenv("INKLING_CONTINUOUS_POLICY") != "fixed16"):
        raise ValueError("requires isolated four-owner fixed16")
    path = root / "models/inkling_common/inkling2_moe.py"
    candidate = instrument(path.read_text())
    sector_down.install()
    jg.install(Path(MOUNT))
    scales.emit(Path(MOUNT), GENERATED)
    path.write_text(candidate)


if __name__ == "__main__":
    install()
