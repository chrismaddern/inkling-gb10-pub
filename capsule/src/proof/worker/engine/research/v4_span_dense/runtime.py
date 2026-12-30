"""Target-only Pico and router dispatch for the 7- and 8-owner, 32-row verify graphs."""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from research.four_tall import kernel, screen

PAIRS = ((8, 4), (7, 4))
# solo_rows.mask in v3 sees all 48 gates. Joined counts the 44 NVFP4
# visits only. Four more are MXFP8 and use the very same gate.
EXPECTED = dict(q=20, stack=28, wo=48, gate=48, top8=48, nv=44, mx=4)
MARK = 'Span dense verify '
INSTALL = MARK + 'source ' + screen.GENERATED
_current = ContextVar('span_dense_verify', default=None)
_warm = set()
_captured = set()
_launch = None
_base = None


def marker(pair, capture):
    phase = 'capture' if capture else 'bits'
    return f'{MARK}{phase} {pair[0]}x32 ' + ' '.join(f'{k}={v}' for k,v in EXPECTED.items())


def audit(log):
    lines = [ln[ln.index(MARK):] for ln in log.splitlines() if MARK in ln]
    want = [INSTALL] + [marker(pair,c) for pair in PAIRS for c in (False,True)]
    if lines != want or log.count(MARK)!=len(want):
        raise ValueError('missing, repeated or reordered tall receipt')


def active():
    return _current.get() is not None


@contextmanager
def guard(pair, rows):
    if active():
        raise ValueError('nested tall call')
    if pair not in PAIRS:
        if rows not in (4,8,16) or pair[0] >= 7:
            raise ValueError('unexpected narrow shape')
        yield
        return
    import torch
    m = 32
    if rows!=m:
        raise ValueError('unexpected physical rows')
    capture = torch.cuda.is_current_stream_capturing()
    if pair in _captured or capture and (pair not in _warm or _launch is None):
        raise ValueError('missing warmup or repeated target graph')
    if _launch is None:
        install(torch)
    counts = Counter()
    token = _current.set((m,not capture and pair not in _warm,counts))
    try:
        yield
        if counts!=EXPECTED:
            raise ValueError('wrong tall dispatch '+str(dict(counts)))
        if pair not in _warm or capture:
            print(marker(pair,capture),flush=True)
            (_captured if capture else _warm).add(pair)
    finally:
        _current.reset(token)


def hooks(ops):
    """Save vanilla calls. Never extend eligible rows outside the target graph."""
    global _base
    eligible, stacked = ops.eligible, ops.stacked_eligible
    gemv, project = ops.gemv, ops.stacked_project

    def plain_ok(x,pack,max_m=None):
        state = _current.get()
        if state and ops.rows_of(x)==state[0] and max_m is None and (
                (pack.n,pack.k) in (kernel.SHAPES['q'],kernel.SHAPES['wo'])):
            return eligible(x,pack,max_m=state[0])
        return eligible(x,pack,max_m=max_m)

    def stack_ok(sources,plan,m_max=None):
        state = _current.get()
        if state and m_max is None and sources[0].shape[0]==state[0]:
            return stacked(sources,plan,m_max=state[0])
        return stacked(sources,plan,m_max=m_max)

    def plain(x2,pack,out):
        if (not active() or (pack.n,pack.k) not in (kernel.SHAPES['q'],kernel.SHAPES['wo'])):
            return gemv(x2,pack,out)
        kind = 'q' if (pack.n,pack.k)==kernel.SHAPES['q'] else 'wo'
        return dispatch(kind,x2,pack,out)

    def stack(stacked,m,plan):
        if not active():
            return project(stacked,m,plan)
        import torch
        if (plan.kv is not None or (plan.kv_lo,plan.kv_hi)!=(3072,5120)
                or m!=_current.get()[0]):
            raise ValueError('changed stacked layout')
        x = ops.as_rows(stacked,plan.full.k)
        out = torch.empty((3*m,plan.full.n),device=x.device,dtype=x.dtype)
        return dispatch('stack',x,plan.full,out)

    _base = gemv
    ops.eligible, ops.stacked_eligible = plain_ok, stack_ok
    ops.gemv, ops.stacked_project = plain, stack


def install(t):
    global _launch
    from inkling_pico12 import ops, build
    from sglang.kernels.ops.gemm import inkling2_linear, sm12x_bf16_gemv
    from sglang.kernels.ops.elementwise import inkling2_loop
    flags = {'INKLING_FOUR_OCCUPANCY':'sector16', 'INKLING_CONTINUOUS_POLICY':'fixed16',
             'INKLING_PICO12':'dense,lmhead,stack1', 'INKLING_WIDE':'0',
             'INKLING_FULL_K512':'1','INKLING_HIGHSEED_HEAD':'1'}
    s = ops.SET
    if (_launch is not None or t.cuda.is_current_stream_capturing() or t.cuda.device_count()!=1
            or t.cuda.get_device_capability()!=(12,1) or any(os.getenv(k)!=v for k,v in flags.items())
            or (s.wk,s.pdl,s.stack1,s.stack1_fuse,s.stack1_kv_mt,s.max_m,s.stacked_max_m,s.require_cuda)
               !=(16,True,True,False,1,16,16,True)):
        raise ValueError('unexpected tall runtime or Pico settings')
    for module in (inkling2_linear,sm12x_bf16_gemv,inkling2_loop):
        path = Path(module.__file__)
        if sha256(path.read_bytes()).hexdigest()!=screen.PINS[path.name]:
            raise ValueError('unexpected linear sources')
    pico = Path(build.__file__).resolve().parent
    screen.check_source(pico)
    with TemporaryDirectory() as d:
        fn,digest = kernel.compile_probe(pico,Path(d))
    if digest!=screen.GENERATED:
        raise ValueError('tall compiler input changed')
    hooks(ops)
    _launch = fn
    print(INSTALL,flush=True)


def bits(a,b):
    import torch
    view = torch.int16 if a.dtype==torch.bfloat16 else torch.int32
    if (a.dtype!=b.dtype or a.shape!=b.shape or not torch.equal(a.view(view),b.view(view))
            or not torch.isfinite(a).all()):
        raise ValueError('warmup differs from segmented projection or nonfinite')


def dispatch(kind,x,pack,out):
    import torch
    m,check,counts = _current.get()
    if (pack.n,pack.k)!=kernel.SHAPES[kind] or pack.mt!=(1 if pack.n==8600 else 2):
        raise ValueError('unexpected projection shape')
    if check:
        out.fill_(float('nan'))
    _launch(kind,m,x,pack.buf,pack.raw_tiles,out)
    if check:
        reference = torch.empty_like(out)
        for source in range(3 if kind=='stack' else 1):
            for start in range(0,m,16):
                part = slice(source*m+start,source*m+min(start+16,m))
                _base(x[part],pack,reference[part])
        for source,lo,hi in kernel.project.SLICES if kind=='stack' else ((0,0,pack.n),):
            part = slice(source*m,(source+1)*m)
            bits(out[part,lo:hi],reference[part,lo:hi])
            if kind=='stack':
                for other in {0,1,2}-{source}:
                    if not torch.isnan(out[other*m:(other+1)*m,lo:hi]).all():
                        raise ValueError('projection wrote inactive columns')
    counts[kind] += 1
    return out


def gate(x,w,groups,linear):
    import torch
    from sglang.kernels.ops.gemm import inkling2_linear as lin, sm12x_bf16_gemv as gemv
    m,check,counts = _current.get()
    if (linear is not lin.linear or groups is not lin.uses_k_groups or x.shape!=(m,2304)
            or w.shape!=(128,2304) or x.dtype!=w.dtype or x.dtype!=torch.bfloat16
            or not x.is_cuda or x.device!=w.device or not w.is_contiguous()
            or w.data_ptr()%16 or x.data_ptr()%16 or groups(x[:16],w)
            or not lin._uses_sm120_gemv(x[:16],w,None,torch.float32)):
        raise ValueError('unexpected routing gate')
    y = torch.empty((m,128),device=x.device,dtype=torch.float32)
    y = gemv.b12x_bf16_gemv(x.contiguous(),w,y)
    if check:
        bits(y,torch.cat([linear(part,w,out_dtype=torch.float32) for part in x.split(16)]))
    counts['gate'] += 1
    return y

def top8(gate,route,partials,weights,ids):
    import torch
    m,check,counts = _current.get()
    if (gate.topk!=8 or partials.shape!=(1,m,128) or weights.shape!=(m,8)
            or ids.shape!=(m,8) or weights.dtype!=torch.float32
            or ids.device!=weights.device or weights.device!=partials.device):
        raise ValueError('unexpected top-eight routing')
    if check:
        for i,part in enumerate(partials.split(16,dim=1)):
            _,expected_ids,expected_w = route(
                part.contiguous(),gate.bias,gate.topk,gate.route_scale,gate._one)
            rows = slice(i*16,(i+1)*16)
            if ids.dtype!=expected_ids.dtype or not torch.equal(ids[rows],expected_ids):
                raise ValueError('changed expert routing')
            bits(weights[rows],expected_w)
    counts['top8'] += 1


def combined(dtype,x,top_k,src2dst,out,combine):
    import torch
    m,check,counts = _current.get()
    if (combine is not False or top_k!=8 or src2dst.numel()!=m*top_k
            or out.shape!=x.shape or x.shape!=(m,2304) or out.device!=x.device
            or out.dtype!=x.dtype or x.dtype!=torch.bfloat16
            or dtype not in (torch.uint8,torch.float8_e4m3fn)):
        raise ValueError('unexpected routed epilogue')
    if check and not torch.isfinite(out).all():
        raise ValueError('nonfinite combined output')
    counts['nv' if dtype==torch.uint8 else 'mx'] += 1


def instrument(text):
    """Edit the pinned post-Joined MoE source. Leave the native combine in place."""
    once = kernel.once
    text = once(text,'        if uses_k_groups(x, self.weight):',
        '''        from research.v4_span_dense import runtime as dense_m32
        if dense_m32.active():
            partials = dense_m32.gate(x, self.weight, uses_k_groups, linear)[None]
        elif uses_k_groups(x, self.weight):''')
    text = once(text,'            return weights, ids\n        logits, ids = route_topk(',
        '''            if dense_m32.active():
                dense_m32.top8(self, route_topk, partials, weights, ids)
            return weights, ids
        logits, ids = route_topk(''')
    anchor = '        return out if combine else RoutedOutput(out, None, 0)\n\n    def _sm120_route'
    text = once(text,anchor,'''        from research.v4_span_dense import runtime as dense_m32
        if dense_m32.active():
            dense_m32.combined(self._routed_kernels, x, top_k, src2dst, out, combine)
''' + anchor)
    compile(text, '<dense-m32-moe>', 'exec')
    return text
