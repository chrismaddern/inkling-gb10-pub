"""Greedy projection on verified compact 4, 8 and 16 graphs."""
from hashlib import sha256
import os
from bench import four_occupancy as occ
from research.head import runtime as stock
from research.head.runtime import LIB, FLAG, enter, leave, WARM, CAPTURE, INSTALLED
from research.compact.kernel import H, V
from research.assurance.harden import Hardened as Compact

_screen = None
_warm = set()
_captured = set()
TILES = {4:16, 8:16, 16:16}


def project(lp,x,head,bias,out):
    global _screen
    if not stock._active.get():
        return None
    import torch
    from inkling_pico12 import patches, ops
    n = x.shape[0]
    pair = occ.shape(n)
    if n == 12:
        if torch.cuda.is_current_stream_capturing():
            print("Four head: full projection at",*pair,flush=True)
        return None
    if (n not in TILES or x.shape != (n,H) or bias is not None or lp.shard_softcap != 30
            or getattr(lp,'logit_scale',None) is not None or lp.do_tensor_parallel_all_gather
            or x.dtype != torch.bfloat16 or not x.is_contiguous()):
        raise ValueError('unexpected target-verify layout')
    w = head.weight
    packed = patches.HEADS.get(w.data_ptr())
    if (packed is None or (packed.n,packed.k,packed.mt,ops.SET.wk)!=(V,H,2,16)
            or not ops.eligible(x,packed) or not ops.weight_current(w,packed)):
        raise ValueError('changed head ABI')
    capture = torch.cuda.is_current_stream_capturing()
    if _screen is None:
        if capture:
            raise ValueError('need eager warmup before capture')
        _screen = Compact(LIB,w,packed.buf)
        print("Checked hardened projection at startup",flush=True)
    elif _screen.w.data_ptr()!=w.data_ptr() or _screen.packed.data_ptr()!=packed.buf.data_ptr():
        raise ValueError('weights changed')
    tile = TILES[n]
    if pair not in _warm:
        if capture:
            raise ValueError('missing warmup')
        ref = torch.empty((n,V),device=x.device,dtype=torch.float)
        ops.gemv(x,packed,ref)
        result = _screen.run(x,torch.empty_like(ref),tile=tile)
        keep = _screen.mask[:V//tile].bool().repeat_interleave(tile)
        if os.getenv("INKLING_HIGHSEED_HEAD") == "1":
            if _screen.lib.ink_highseed() != 1:
                raise ValueError("missing high-seed kernel")
            print("Checked high-seed projection",*pair,flush=True)
        wanted = ref.masked_fill(~keep[None,:], -torch.inf)
        if (not torch.equal(wanted.view(torch.int32),result.view(torch.int32)) or
                not torch.equal(ref.argmax(1),result.argmax(1))):
            raise ValueError('warmup differs from full projection')
        # Repeat the model's actual shard softcap and removal of padded vocabulary.
        from sglang.kernels.ops.activation.softcap import softcap_inplace_logits
        for logits in (ref,result):
            softcap_inplace_logits(logits, lp.shard_softcap)
            logits[...,lp.config.vocab_size:] = float('-inf')
        if not torch.equal(ref.argmax(1),result.argmax(1)):
            raise ValueError('post-softcap winner differs')
        print('Four head: capped winner',*pair,flush=True)
        _warm.add(pair)
        print(WARM,*pair,flush=True)
    if not capture:
        return None
    if pair in _captured:
        raise ValueError('unexpected recapture')
    _captured.add(pair)
    print(CAPTURE,*pair,flush=True)
    if out is None:
        out = torch.empty((n,V),dtype=torch.float,device=x.device)
    return _screen.run(x,out,tile=tile)


def install():
    from bench.trace import ROOT
    from bench.four_head import FLAGS
    if any(os.getenv(k)!=v for k,v in FLAGS.items()) or os.getenv('INKLING_CONTINUOUS_POLICY')!='fixed16':
        raise ValueError('missing head or policy pin')
    path = ROOT/'models/inkling2.py'
    if (sha256(path.read_bytes()).hexdigest()!=stock.PIN or
            sha256(LIB.read_bytes()).hexdigest()!=os.environ[FLAG]):
        raise ValueError('unrecognized target or library')
    text = stock.patch(path.read_text())
    if text.count('from research.head import runtime as head_screen') != 2:
        raise ValueError('missing target verification hooks')
    text = text.replace('from research.head import runtime as head_screen',
                        'from research.wide import runtime as head_screen')
    compile(text,'<target>','exec')
    path.write_text(text)
    print(INSTALLED,flush=True)


if __name__ == '__main__':
    install()
