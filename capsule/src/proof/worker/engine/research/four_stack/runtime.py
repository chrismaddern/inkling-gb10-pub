"""Guarded one-source projection inside the selected small target graphs."""
from contextlib import contextmanager
from contextvars import ContextVar
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from research.four_short import kernel,screen

MODE = 'sector16'
GEOMETRY = {(6, 2): 16, (5, 3): 16, (4, 4): 16, (2, 8): 16, (3, 5): 16, (1, 16): 16}
MARK = 'Stacked G1 '
INSTALL = MARK + 'source ' + screen.GENERATED
_active = ContextVar('one_source_stacked',default=None)
_warm = set()
_captured = set()
_order = []
_fn = None


def marker(pair,capture):
    phase = 'capture' if capture else 'bits'
    return f'{MARK}{phase} {pair[0]} {pair[1]} {GEOMETRY[pair]} 28'


def audit(log):
    lines = [line[line.index(MARK):] for line in log.splitlines() if MARK in line]
    want = [INSTALL]+[marker(pair,c) for pair in GEOMETRY for c in (False,True)]
    if log.count(MARK)!=len(want) or lines!=want:
        raise ValueError('unexpected one-source graph coverage')


def install(t):
    global _fn
    from inkling_pico12 import ops,build
    s = ops.SET
    if (_fn is not None or t.cuda.is_current_stream_capturing() or t.cuda.device_count()!=1
            or t.cuda.get_device_capability()!=(12,1)
            or os.getenv('INKLING_PICO12')!='dense,lmhead,stack1'
            or (s.wk,s.pdl,s.stack1,s.stack1_fuse,s.stack1_kv_mt,s.max_m,s.stacked_max_m,s.require_cuda)
               !=(16,True,True,False,1,16,16,True)):
        raise ValueError('unexpected short projection settings')
    pico = Path(build.__file__).resolve().parent
    screen.check_source(pico)
    with TemporaryDirectory() as tmp:
        fn,digest = kernel.compile_probe(pico,Path(tmp))
    if digest!=screen.GENERATED:
        raise ValueError('wrong short source')
    _fn = fn
    original = ops.stacked_project

    def wrapper(stacked,m,plan):
        state = _active.get()
        if state is None:
            return original(stacked,m,plan)
        pair,verify,sequence = state
        if (m!=GEOMETRY[pair] or m not in (8,16) or plan.kv is not None
                or (plan.kv_lo,plan.kv_hi)!=(3072,5120)
                or (plan.full.n,plan.full.k,plan.full.mt)!=(8600,2304,1)):
            raise ValueError('unexpected short stacked layout')
        sequence.append(plan.full.buf.data_ptr())
        x = ops.as_rows(stacked,plan.full.k)
        y = t.empty((3*m,plan.full.n),device=x.device,dtype=x.dtype)
        if verify:
            y.fill_(float('nan'))
        fn('stack',m,x,plan.full.buf,plan.full.raw_tiles,y,1)
        if verify:
            reference = original(stacked,m,plan)
            for src,lo,hi in kernel.parent.project.SLICES:
                part = slice(src*m,(src+1)*m)
                a,b = y[part,lo:hi],reference[part,lo:hi]
                if not t.equal(a.view(t.int16),b.view(t.int16)) or not t.isfinite(a).all():
                    raise ValueError('changed or nonfinite stacked projection')
                for other in {0,1,2}-{src}:
                    if not t.isnan(y[other*m:(other+1)*m,lo:hi]).all():
                        raise ValueError('overwrote dormant stacked columns')
        return y

    ops.stacked_project = wrapper
    print(INSTALL,flush=True)


@contextmanager
def guard(pair,rows):
    if _active.get() is not None:
        raise ValueError('nested stack extension')
    if pair not in GEOMETRY:
        yield
        return
    import torch
    if (os.getenv('INKLING_FOUR_OCCUPANCY')!=MODE or os.getenv('INKLING_CONTINUOUS_POLICY')!='fixed16'
            or rows!=GEOMETRY[pair]):
        raise ValueError('wrong one-source policy')
    capture = torch.cuda.is_current_stream_capturing()
    if pair in _captured or capture and (pair not in _warm or _fn is None):
        raise ValueError('missing warmup or invalid recapture')
    if _fn is None:
        install(torch)
    sequence = []
    tok = _active.set((pair,pair not in _warm,sequence))
    try:
        yield
        if len(sequence)!=28 or (_order and sequence!=_order):
            raise ValueError('changed stacked visit sequence '+str(len(sequence)))
        if not _order:
            _order.extend(sequence)
        if pair not in _warm or capture:
            print(marker(pair,capture),flush=True)
            (_captured if capture else _warm).add(pair)
    finally:
        _active.reset(tok)
