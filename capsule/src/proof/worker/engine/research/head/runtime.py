"""Isolated greedy-only projection hook for the panel8 development bracket."""
from __future__ import annotations

from contextvars import ContextVar
from hashlib import sha256
from pathlib import Path
import os

from research.head.tile_screen import H, T, V, TileScreen


PIN = 'f44a100b8bf4c9f123aaef54cc7d59b958c66769c60cbe94bc57f5aff8df487d'
LIB = Path('/opt/inkling-head-screen.so')
FLAG = 'INKLING_LAB_HEAD_SHA256'
INSTALLED = 'GB10 head screen installed'
WARM = 'GB10 head screen checked live warmup'
CAPTURE = 'GB10 head screen in target graph'
_active = ContextVar('inkling_target_verify', default=False)
_screen = None


def patch(src):
    from bench.wise_runtime import once
    src = once(src, '''        logits = super()._get_logits(
            hidden_states, lm_head, logits_metadata, embedding_bias, use_logits_buffer
        )''', '''        from research.head import runtime as head_screen
        in_verify = logits_metadata.forward_mode.is_target_verify()
        guard = head_screen.enter(in_verify)
        try:
            logits = super()._get_logits(
                hidden_states, lm_head, logits_metadata, embedding_bias, use_logits_buffer
            )
        finally:
            head_screen.leave(guard)''')
    src = once(src, '''        logits = super()._compute_lm_head(
            hidden_states, lm_head, embedding_bias, out=out
        )''', '''        from research.head import runtime as head_screen
        logits = head_screen.project(self, hidden_states, lm_head, embedding_bias, out)
        if logits is None:
            logits = super()._compute_lm_head(
                hidden_states, lm_head, embedding_bias, out=out
            )''')
    compile(src, '<target>', 'exec')
    return src


def enter(active):
    return _active.set(active)


def leave(token):
    _active.reset(token)


def project(lp, x, head, bias, out):
    global _screen
    if not _active.get() or tuple(x.shape) != (T,H):
        return None
    import torch
    from inkling_pico12 import patches, ops
    if (bias is not None or lp.shard_softcap != 30 or getattr(lp, 'logit_scale', None) is not None
            or lp.do_tensor_parallel_all_gather or x.dtype != torch.bfloat16 or not x.is_contiguous()):
        raise ValueError('requires unmodified single-rank verify projection')
    w = head.weight
    pack = patches.HEADS.get(w.data_ptr())
    if (pack is None or (pack.n, pack.k, pack.mt, ops.SET.wk) != (V,H,2,16)
            or not ops.eligible(x, pack) or not ops.weight_current(w, pack)):
        raise ValueError('unexpected Pico head')
    capture = torch.cuda.is_current_stream_capturing()
    if _screen is None:
        if capture:
            raise ValueError('target graph requires a warmup')
        _screen = TileScreen(LIB, w, pack.buf)
        stock = torch.empty((T,V), dtype=torch.float32, device=x.device)
        ops.gemv(x, pack, stock)
        actual = _screen.run(x, torch.empty_like(stock))
        # Compare retained bits to the live packed path, including all ties.
        expected = stock.masked_fill(~_screen.mask.bool().repeat_interleave(16)[None,:], -torch.inf)
        if (not torch.equal(expected.view(torch.int32), actual.view(torch.int32)) or
                not torch.equal(stock.argmax(1), actual.argmax(1))):
            raise ValueError('masked projection failed live warmup')
        print(WARM, flush=True)
    elif _screen.w.data_ptr() != w.data_ptr() or _screen.packed.data_ptr() != pack.buf.data_ptr():
        raise ValueError('head replaced during run')
    if not capture:
        return None
    print(CAPTURE, flush=True)
    if out is None:
        out = torch.empty((T,V), dtype=torch.float32, device=x.device)
    return _screen.run(x, out)


def install():
    from bench.trace import ROOT
    target = ROOT/'models/inkling2.py'
    if sha256(target.read_bytes()).hexdigest() != PIN or sha256(LIB.read_bytes()).hexdigest() != os.environ[FLAG]:
        raise ValueError('expected pinned image and tested library')
    target.write_text(patch(target.read_text()))
    print(INSTALLED, flush=True)


if __name__ == '__main__':
    install()
