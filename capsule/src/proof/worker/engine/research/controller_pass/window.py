"""One row-local prefill segment. Pure schedule and private-image operator adapter.

Callers own all inputs and outputs. No graph or model is patched.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import FunctionType

W, R = 2304, 64
PINS = {
    'kernels/ops/elementwise/inkling2_loop.py': '64914ef9213420b37bdb361dfb3bdadb5ff07994deda96c548762e006927bd44',
    'srt/models/inkling_common/inkling2_loop.py': '70d8797b523b0fcdaad6e709e14bfc4bbdcc735a4b49824b430997ff1018dd78',
    'srt/models/inkling_common/inkling2_norm.py': '8b418b6d683d414bb670aaa894310dbb534f939ac0b6818664ec2b1b10dba3c1',
    'srt/models/inkling2.py': 'f44a100b8bf4c9f123aaef54cc7d59b958c66769c60cbe94bc57f5aff8df487d',
    'srt/models/inkling_common/inkling2_attn_res.py': '20fe1bdc09ae373724242f436f1a7904439aed5d5d3ecbf5dfec4061bfbf3f8c',
    'kernels/ops/attention/inkling2_attn_res.py': '23989e7c744eb5597afe1bfaf1039aaa5a4b82bdb886cdc5e252c7ed299d76cb',
    'kernels/ops/layernorm/inkling2_rms_norm.py': '570676f39b5f64985e0cded26fd6f15230bda3424f61427c01b2c8cb5e27242a',
}


def verify(path, key):
    path = Path(path)
    if path.is_symlink() or sha256(path.read_bytes()).hexdigest() != PINS[key]:
        raise ValueError('changed source ' + key)


@dataclass(frozen=True)
class Site:
    layer: int
    side: str

    def __post_init__(self):
        if self.side not in ('attn', 'mlp') or self.layer not in range(6,18):
            raise ValueError('not a core visit')

    @property
    def modules(self):
        return 3 if self.side == 'attn' else 1

    @property
    def queries(self):
        return 1 if self.layer % 6 != 5 else self.modules

    @property
    def sources(self):
        return 2 + (self.layer-1)//6 + int(self.layer % 6 == 0 and self.side == 'mlp')

    @property
    def addend(self):
        return self.side == 'mlp' and self.layer % 6 != 0

    @property
    def tile(self):
        return 96 if self.modules == 3 else 192


def spans(rows, site, treatment):
    """Keep at least 32 rows whenever tiled. No duplicates, padding or tiny decode path."""
    if not 1 <= rows <= 12288:
        raise ValueError('invalid prefill chunk')
    if not treatment or rows < 1024:
        yield slice(0, rows)
        return
    start = 0
    while rows - start > site.tile:
        size = site.tile - 32 if rows-start-site.tile < 32 else site.tile
        yield slice(start, start + size)
        start += size
    yield slice(start, rows)


@dataclass(frozen=True)
class Case:
    site: Site
    destination: tuple
    addend: object
    bank: tuple
    query: object
    message_query: object
    controller: tuple
    norms: tuple
    normalize: bool = True

    def validate(self):
        s, n = self.site, len(self.bank[0])
        if not (len(self.destination) == s.sources and
                (self.addend is not None) == s.addend and len(self.bank) == 2 and
                tuple(self.query.shape) == (s.queries, W) and
                tuple(self.message_query.shape) == (s.modules, W) and
                len(self.norms) == s.queries and len(self.controller) == 3):
            raise ValueError('wrong geometry')
        for a in self.destination + self.bank + ((self.addend,) if s.addend else ()):
            if tuple(a.shape) != (n, W):
                raise ValueError('wrong source shape')
        if [tuple(a.shape) for a in self.controller] != [
                (s.modules, R, 2*W), (s.modules, W, R), (s.modules, W, R)]:
            raise ValueError('wrong weights')
        for w in self.norms:
            if tuple(w.shape) != (W,):
                raise ValueError('wrong RMS')
        return n


def segment(op, case, out, treatment, witness=None):
    """Disjoint destination+message queries, controller and final BF16 norm.

    Never feed candidate results to the input of a later slice. The witness
    consumes ephemeral stage outputs immediately during untimed checks only.
    """
    rows = case.validate()
    s = case.site
    if tuple(out.shape) != (s.modules, rows, W):
        raise ValueError('bad output')
    tiled = treatment and rows >= 1024
    for r in spans(rows, s, treatment):
        dest = op.res([a[r] for a in case.destination],
                      case.addend[r] if s.addend else None,
                      case.query, normalize_values=case.normalize)
        msg = op.res([a[r] for a in case.bank], None, case.message_query,
                     normalize_values=True)
        # Local controller inputs are the same FP32 plane three times.
        dest = tuple(a.float() for a in dest) * (s.modules // s.queries)
        mix = op.tiled if tiled else op.stock
        mixed = mix(dest, msg, *case.controller)
        if witness is not None:
            witness(r, dest, msg, mixed)
        if not tiled and s.queries == 1 and s.modules == 3:
            op.norm(mixed, case.norms[0], out)
        else:
            for index in range(s.modules):
                op.norm(mixed[index], case.norms[index % s.queries], out[index,r])
        # Prevent even one previous tile staying live when the next call starts.
        del dest, msg, mixed


class DownGrid:
    """Preserve 5 separate 1024-element groups. Retile independent M/N only.

    The private controller selects split K for all these short strips.
    Match the original large block K=64, never change norm or mix arithmetic.
    """
    def __init__(self, op):
        self.op = op

    def __getitem__(self, grid):
        def run(x, down, p, n, rank, k, split, m, width, inner, pdl, **opts):
            if not (32 <= n <= 192 and (rank,k,split,m,width) == (64,4608,True,64,64)
                    and grid == ((n+63)//64, 1, x.shape[0]*5)
                    and opts.get('enable_fp_fusion') is False):
                raise ValueError('unexpected native split launch')
            return self.op[((n+31)//32, 2, grid[-1])](
                x, down, p, n, rank, k, split, 32, 32, 64, pdl, **opts)
        return run


def with_tiles(original):
    """Clone only Python dispatch. No globals change in the imported runtime."""
    values = dict(original.__globals__)
    values['_controller_down'] = DownGrid(values['_controller_down'])
    return FunctionType(original.__code__, values, original.__name__,
                        original.__defaults__, original.__closure__)


class Native:
    """Probe-only adapter. Requires the unmodified pinned operator files."""
    def __init__(self):
        import torch
        import sglang
        from sglang.kernels.ops.attention import inkling2_attn_res as residual
        from sglang.kernels.ops.elementwise import inkling2_loop as gate
        from sglang.kernels.ops.layernorm import inkling2_rms_norm as norm
        root = Path(sglang.__file__).resolve().parent
        for rel in PINS:
            verify(root / rel, rel)
        for mod in (residual, gate, norm):
            file = Path(mod.__file__).resolve()
            verify(file, file.relative_to(root).as_posix())
        self.res = residual.attn_res
        self.norm = lambda x, w, y: norm.rms_norm(x,w,1e-6,output_dtype=torch.bfloat16,out=y)
        self.stock = gate.message_controllers
        self.tiled = with_tiles(self.stock)
