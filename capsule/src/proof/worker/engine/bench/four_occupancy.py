"""Exact owner totals inside the existing strided DFlash reservation."""
from contextvars import ContextVar
from research.four_stack import runtime as stack
from research.v4_span_dense import runtime as dense_m32
from bench import compact_rows as dist
from functools import lru_cache
import os

# Capture largest first. Duplicate M is intentional: slot counts and strides differ.
SHAPES = ((8, 4), (7, 4), (6, 2), (5, 3), (4, 4), (2, 8), (3, 5), (1, 16), (2, 4), (1, 8), (1, 4))
FLAGS = (dist.ARM,)
ENV = "INKLING_FOUR_OCCUPANCY"
READY = "Occupancy installed"
PANEL = "Occupancy grouped"
DRAFT = "Occupancy draft decision with q01 split16 singleton prefix"
PRICE = {4: 38.199947568853375, 8: 48.08739134059974, 16: 62.317673710483774}
_active = ContextVar("exact_physical_graph", default=None)


def physical(bs, label):
    if (bs, label) not in SHAPES:
        raise ValueError("unexpected graph label")
    return dist.budget(bs) if bs >= 3 else bs * label


def key(bs, tokens):
    if type(bs) != int or type(tokens) != int or not 1 <= bs <= 8:
        raise ValueError("invalid graph dimensions")
    w = tokens // bs
    if physical(bs, w) != tokens:
        raise ValueError("invalid graph geometry")
    # Key within the native 128-row reservation. Never use this as a row count.
    return (bs-1)*16+w


def slots(tag):
    bs = (tag-1)//16+1
    if key(bs, physical(bs,tag-(bs-1)*16)) != tag:
        raise ValueError("invalid occupancy graph")
    return bs


def validate(layout, bs, tokens):
    tag = key(bs, tokens)
    if (layout is None or layout.bs != bs or layout.total_verify_tokens != tokens
            or layout.graph_num_tokens != tokens or not dist.lengths(layout,bs,tokens)):
        raise ValueError("expected checked owner extents")
    return tag


def row_count(batch):
    if batch.spec_info.draft_token_num != 16:
        raise ValueError("expected sixteen rows reserved")
    bs, tokens = batch.batch_size, batch.input_ids.numel()
    validate(batch.ragged_verify_layout, bs, tokens)
    return tokens


def apply(forward, ids, positions, batch, **kwargs):
    if _active.get() is not None:
        raise RuntimeError("nested verifier")
    rows = row_count(batch)
    width = rows // batch.batch_size
    if ids.numel() != positions.numel() or ids.numel() != rows:
        raise ValueError("unmatched graph buffers")
    off = dist.ACTIVE.set(batch.ragged_verify_layout)
    context = _active.set((batch.batch_size, width))
    try:
        with dense_m32.guard((batch.batch_size, width), rows), stack.guard((batch.batch_size, width), rows):
            return forward(ids, positions, batch, **kwargs)
    finally:
        _active.reset(context)
        dist.ACTIVE.reset(off)


def shape(tokens):
    pair = _active.get()
    if pair is None or physical(*pair) != tokens:
        raise ValueError("expected a checked capture or warmup")
    return pair


def record(pair, k, capture, warm, captured):
    if pair not in SHAPES or k not in (1152,2304):
        raise ValueError("unexpected projection")
    if capture:
        if warm[pair,k] < 44 or captured[pair,k] >= 44:
            raise ValueError("incomplete or repeated graph")
        captured[pair,k] += 1
        if captured[pair,1152] == captured[pair,2304] == 44:
            print(PANEL,*pair,flush=True)
    else:
        if captured[pair,k]:
            raise ValueError("target left the graph")
        warm[pair,k] += 1


def propose(t, sampler, ids, scores, tokens):
    """Only the actually walked parents and conditional probabilities are read."""
    n, s, k = ids.shape
    if (n not in (1,2) or s!=15 or k!=16 or scores.shape!=(n,s,k,k)
            or tokens.shape!=(n,s) or sampler.block_size!=16):
        raise ValueError("unexpected selector")
    if n==1:
        from bench import single
        sampler.singleton_width.copy_(single.choose(t,sampler,ids,scores,tokens))
        if t.cuda.is_current_stream_capturing():
            print(DRAFT, n, flush=True)
        return
    ids,scores,tokens=ids[:,:7],scores[:,:7],tokens[:,:7]
    path = (ids==tokens[:,:,None]).int().argmax(-1)
    parent = t.cat((t.zeros_like(path[:,:1]),path[:,:-1]),1)
    walk = scores.gather(2,parent[:,:,None,None].expand(n,7,1,k)).squeeze(2)
    survival = (walk.float()/.65).softmax(-1).amax(-1).cumprod(-1)
    result = choose(n, survival[:,:3].sum(), survival.sum())
    sampler.occupancy_long.copy_(result)
    if t.cuda.is_current_stream_capturing():
        print(DRAFT, n, flush=True)


def choose(n, short, long):
    return (n+long)*PRICE[n*4] > (n+short)*PRICE[n*8]


@lru_cache(maxsize=6)
def layout(cls, bs, width, device):
    key(bs,bs*width)
    out = cls.from_verify_lens(verify_lens_cpu=[width]*bs, device=device, grid=[bs*width])
    validate(out,bs,bs*width)
    return out


def plan(cls, worker, bs, device, draft_graph):
    mode = os.environ[ENV]
    if (worker.block_size!=16 or not draft_graph or worker._verify_planner is None
            or worker.selector is None or worker._selector_sample is not None
            or worker._is_domino or mode not in FLAGS or not 1 <= bs <= 8):
        raise ValueError("expected the pinned captured draft and compact planner")
    if bs >= 3:
        sampler=worker._draft_sampler
        widths=sampler.compact_three if bs==3 else sampler.compact_lens if bs==4 else sampler.eight_plan[bs-5,:bs]
        values=tuple(widths.tolist())
        if len(values)!=bs:
            raise ValueError('wrong live request count')
        return dist.packed(cls,values,device)
    # The optional readback and
    # every compact gather/scatter are inside measured client time.
    if bs==1:
        from bench import solo_rows
        return layout(cls,1,solo_rows.dispatch(worker._draft_sampler),device)
    wide = bs <= 2 and (mode=="tails" or bool(worker._draft_sampler.occupancy_long.item()))
    return layout(cls, bs, 8 if wide else 4, device)
