"""Row-local loop-controller windows for the 1M Projected Far target."""
from functools import lru_cache
from hashlib import sha256
import json

from research.controller_pass import window as w

INSTALLED = "Controller window install v1 "
READY = "Controller window BF16 replay v1"
VISIT = "CONTROLLER_WINDOW_V1 "
POST = '8d2c4cb1b1d17e7caba23cb65644fae9448547e4b395025271b21ee84137711b'


def need(ok):
    if not ok:
        raise ValueError("unexpected loop controller")


def transform(src):
    """Compose strictly after the pinned head and snapshot transforms."""
    def splice(start, end, replacement):
        nonlocal src
        need(src.count(start) == src.count(end) == 1)
        left = src.index(start)
        right = src.index(end, left)
        prior = src[left:right]
        src = src[:left] + replacement + "".join("    " + line for line in prior.splitlines(True)) + src[right:]

    splice('        attn_input = self._attention_input(\n',
           '        attention = self.attn(attn_input, positions, forward_batch, pass_idx=pass_idx)',
           '''        windowed = (messages is not None and forward_batch.forward_mode.name == "EXTEND"
                    and state.partial.shape[0] >= 1024)
        if windowed:
            from research.controller_pass import runtime as controller_window
            triple = controller_window.evaluate(self, state, messages, pass_idx, None)
            attn_input = AttentionSources(*triple.unbind(0))
        else:
''')
    splice('        mlp_input = state.mlp_input(self.layer_id, attention, rows)\n',
           '        mlp = self.mlp(\n',
           '''        if windowed:
            if rows is not None or routed:
                raise ValueError("expected full MLP inputs")
            mlp_input = controller_window.evaluate(self, state, messages, pass_idx, attention)[0]
        else:
''')
    compile(src, "<controller_window>", "exec")
    return src


def install(src, root):
    transformed = transform(src)
    need(sha256(transformed.encode()).hexdigest() == POST)
    for name in w.PINS:
        if name != 'srt/models/inkling2.py':
            w.verify(root.parent/name, name)
    print(INSTALLED + POST, flush=True)
    return transformed


@lru_cache(maxsize=1)
def ops():
    # Only the target model file has changed, authenticated at installation.
    from types import SimpleNamespace
    import torch
    from sglang.kernels.ops.attention import inkling2_attn_res as residual
    from sglang.kernels.ops.elementwise import inkling2_loop as gate
    from sglang.kernels.ops.layernorm import inkling2_rms_norm as norm
    return SimpleNamespace(res=residual.attn_res, stock=gate.message_controllers,
                           tiled=w.with_tiles(gate.message_controllers),
                           norm=lambda x, weight, out: norm.rms_norm(
                               x, weight, 1e-6, output_dtype=torch.bfloat16, out=out))


def prepare(layer, state, messages, pass_idx, attention):
    import torch
    i = layer.layer_id
    attn = attention is None
    site = w.Site(i, "attn" if attn else "mlp")
    n = len(state.partial)
    residual = state.attn_res
    need(1024 <= n <= 12288 and pass_idx in (1,2) and
         layer.config.loop_core_layers.start == 6 and residual.normalize_values and
         layer.is_local == (i%6 != 5) and residual.is_block_boundary(i) == (i%6 == 0))
    sources = (*state.blocks, state.partial)
    if not attn and not site.addend:
        sources += (attention,)
    if attn:
        norms = ((layer.attn_norm,) if layer.is_local else
                 (layer.q_input_norm,layer.k_input_norm,layer.v_input_norm))
        row = slice(0,3)
    else:
        norms = (layer.mlp_norm,)
        row = slice(3,4)
    need(all(norm.pre_weight is None and norm.output_dtype == torch.bfloat16
             and norm.eps == 1.e-6 and norm.weight is not None for norm in norms))
    scaled = residual.scaled_query(site.side, i)
    need(scaled is not None)
    case = w.Case(site, sources, attention if site.addend else None, tuple(messages.blocks),
                  scaled.view(site.queries, w.W), messages.scaled_queries[i-6,row],
                  tuple(t[row] for t in layer.controller_weights), tuple(x.weight for x in norms))
    src = sources+case.bank+case.controller+case.norms
    if site.addend:
        src += (case.addend,)
    need(all(t.dtype == torch.bfloat16 and t.is_contiguous() and t.device == state.partial.device
             for t in src))
    need(all(t.dtype == torch.float32 and t.is_contiguous() and t.device == state.partial.device
             for t in (case.query,case.message_query)))
    return case


def evaluate(layer, state, messages, pass_idx, attention):
    case = prepare(layer, state, messages, pass_idx, attention)
    n = len(state.partial)
    out = state.partial.new_empty((case.site.modules,n,w.W))
    w.segment(ops(), case, out, True)
    # Count completed contiguous runs of all 24 controller layer visits.
    record(pass_idx, case.site, n)
    return out


_seen = 0
_rows = 0


def record(pass_idx, site, n):
    global _seen, _rows
    ordinal = ((pass_idx-1)*12 + site.layer-6)*2 + int(site.side == "mlp")
    need(ordinal == _seen)
    if not _seen:
        _rows = n
    need(_rows == n)
    _seen = (_seen+1)%48
    if not _seen:
        print(VISIT + str(n), flush=True)


@lru_cache(maxsize=1)
def prime():
    import torch as t
    need(not t.cuda.is_current_stream_capturing())
    rng = t.Generator(device="cuda").manual_seed(133824)
    def random(*shape, dtype=t.bfloat16, scale=1.):
        return (t.randn(shape, generator=rng, device="cuda", dtype=t.float32)*scale).to(dtype)
    with t.inference_mode():
        for i, side in [(6,'attn'), (11,'attn'), (12,'mlp'), (13,'mlp')]:
            s = w.Site(i, side)
            c, n = s.modules, 1057
            def stream():
                return random(n,w.W)
            def query(k):
                return random(k,w.W,scale=w.W**-.5,dtype=t.float32)
            def weight(x,y):
                return random(c,x,y,scale=y**-.5)
            x = w.Case(s, tuple(stream() for _ in range(s.sources)),
                       stream() if s.addend else None, (stream(),stream()), query(s.queries),
                       query(c), (weight(w.R,2*w.W),weight(w.W,w.R),weight(w.W,w.R)),
                       tuple(random(w.W) for _ in range(s.queries)))
            left, right = [t.empty((c,n,w.W),device="cuda",dtype=t.bfloat16) for _ in range(2)]
            w.segment(ops(),x,left,False)
            w.segment(ops(),x,right,True)
            need(t.isfinite(left).all().item() and t.equal(left.view(t.int16),right.view(t.int16)))
    print(READY,flush=True)


def audit(folder, counts):
    from bench import ranked_far as far
    logs = [(folder/(stem+'.log')).read_text() for stem in ('service.startup','before','after','server')]
    for log in logs:
        need(log.count(INSTALLED+POST) == log.count(READY) == 1)
    actual = list(map(int,far.delta(VISIT, *logs[1:])))
    cuts = [json.loads(raw) for raw in far.delta(far.SNAPSHOT,*logs[1:])]
    expect = []
    for cut, offer in zip(cuts, counts['full_offers'],strict=True):
        if cut['rows'] >= 1024 and cut['status'] != 'hit':
            need(offer[3] == cut['rows'] and offer[-1] == 0)
            expect.append(cut['rows'])
    need(actual == expect)
    return dict(chunks=len(actual), rows=sum(actual), sites=len(actual)*48, model=POST)
