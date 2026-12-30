"""Shared sampler lattice, independent allocation for each possible real prefix."""
from contextvars import ContextVar
from functools import lru_cache

ACTIVE = ContextVar('physical_verify_layout', default=None)
ROUTE = 'Three through eight verification offsets'
ARM = 'sector16'


def lengths(layout, n, rows):
    x = layout.verify_lens_cpu
    if (layout.bs != n or layout.graph_num_tokens != rows or layout.total_verify_tokens != rows
            or not isinstance(x, list) or len(x) != n or sum(x) != rows
            or any(type(i) != int or not (1 if n>=5 else 2) <= i <= (16 if n==1 else 8) for i in x)
            or not (3 <= n <= 8 and rows == 16 or n in (1, 2) and x == [rows//n]*n)):
        raise ValueError('unexpected physical verification bounds')
    return tuple(x)


def prefix(n, avg, device):
    if not (3 <= n <= 8 and avg == 16//n):
        return None
    source = ACTIVE.get()
    if (source is None or source.bs != n or source.graph_num_tokens != 16
            or source.qo_indptr_device.shape != (n+1,) or source.qo_indptr_device.stride() != (1,)
            or source.qo_indptr_device.device != device):
        raise ValueError('build the attention capture with static owner offsets')
    return source.qo_indptr_device


def allocate(t, reach, valid, out):
    """Rank only this prefix. For ties earlier slots of the same owner precede later ones."""
    n = out.numel()
    floor = 2 if n<=4 else 1
    options = reach[:n,floor-1:]
    order = t.argsort(options.reshape(-1), descending=True, stable=True)[:16-floor*n]
    owner = t.arange(n, device=reach.device, dtype=order.dtype)
    bonus = ((order[:, None]//(8-floor)) == owner).sum(0, dtype=t.int32)
    fallback = 16//n + (owner < 16%n).int()
    out.copy_(t.where(valid[:n].all(), floor+bonus, fallback))


def assign(t, sampler, ids, scores, tokens):
    n, s, k = ids.shape
    if (not 3 <= n <= 8 or s != 15 or k != 16 or scores.shape != (n, s, k, k)
            or tokens.shape != (n, s) or sampler.block_size != 16):
        raise ValueError('unexpected selector')
    s=7
    ids,scores,tokens=ids[:,:s],scores[:,:s],tokens[:,:s]
    chosen = ids == tokens[:, :, None]
    selected = chosen.int().argmax(-1)
    parent = t.cat((t.zeros_like(selected[:, :1]), selected[:, :-1]), 1)
    walk = scores.gather(2, parent[:, :, None, None].expand(n, s, 1, k)).squeeze(2)
    probs = (walk.float()/.65).softmax(-1)
    p = probs.gather(-1, selected[:, :, None]).squeeze(-1)
    reach = p.cumprod(-1)
    # These reductions are per owner. Even nonfinite input on a padded last
    # row must not force a fallback for any real three-request allocation.
    valid = chosen.any(-1).all(-1) & t.isfinite(reach).all(-1) & (p == probs.amax(-1)).all(-1)
    allocate(t, reach, valid, sampler.compact_three)
    if n >= 4:
        allocate(t, reach, valid, sampler.compact_lens)
    for real in range(5,n+1):
        allocate(t, reach, valid, sampler.eight_plan[real-5, :real])
    if t.cuda.is_current_stream_capturing():
        print(ROUTE, n, flush=True)


@lru_cache(maxsize=256)
def packed(cls, extents, device):
    if (not 3 <= len(extents) <= 8 or sum(extents) != 16 or
            any(type(i) != int or not (1 if len(extents)>=5 else 2) <= i <= 8 for i in extents)):
        raise ValueError('invalid cached physical extents')
    layout = cls.from_verify_lens(verify_lens_cpu=list(extents), device=device, grid=[16])
    if lengths(layout, len(extents), 16) != extents:
        raise ValueError('verify layout changed')
    return layout
