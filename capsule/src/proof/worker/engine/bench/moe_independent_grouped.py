"""Generate a single-launch IndependentSmall graph probe from a pinned source.

The CPU-only emitter does not import or execute the source. A later lab run
can compile the emitted module; none of these changes qualify a model path.
"""
from __future__ import annotations

import argparse
import ast
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import sys

from bench.expert_projection_contract import TILE_ROWS
from bench.moe_independent_parity import UPSTREAM, UPSTREAM_SHA

EXPERTS = 128
N = 2304
KS = (1152, 2304)
TILE_N = 64
# Only the upstream 512-wide stage has matched stock BF16 on GB10. CUTLASS
# still uses K128 for the stock arm. The candidate masks the final stage.
CANDIDATE_TILE_K = 512

# The block indices and indptr reads are CTA-uniform. No thread executes
# the existing projection/barriers when the group is empty.
DISPATCH = '''        bx, expert, _ = cute.arch.block_idx()
        begin, end = indptr[expert], indptr[expert + 1]
        m = end - begin
        if m > 0 and m <= self.tile_m:
            kw = self.k // 8
            slab = 128 * (self.k // 64)
            a_slab = (begin + expert * 127) // 128
            b_slab = expert * ((self.n + 127) // 128)
            a_local = cute.make_tensor(a.iterator + begin * kw,
                                       cute.make_layout((m, kw), stride=(kw, 1)))
            b_local = cute.make_tensor(b.iterator + expert * self.n * kw,
                                       cute.make_layout((self.n, kw), stride=(kw, 1)))
            sa_local = cute.make_tensor(sfa.iterator + a_slab * slab,
                                        cute.make_layout(slab))
            sb_local = cute.make_tensor(sfb.iterator + b_slab * slab,
                                        cute.make_layout(((self.n + 127) // 128) * slab))
            out_local = cute.make_tensor(out.iterator + begin * self.n,
                                         cute.make_layout((m, self.n), stride=(self.n, 1)))
            self.project(a_local, b_local, sa_local, sb_local, alpha, out_local, bx)

    @cute.jit
    def project(self, a, b, sfa, sfb, alpha, out, bx):
        tx, _, _ = cute.arch.thread_idx()
'''


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f'expected one pinned transform anchor: {old!r}')
    return text.replace(old, new, 1)


def generate(source: bytes) -> str:
    """Derive routing and launch changes only; leave the staged arithmetic intact."""
    if sha256(source).hexdigest() != UPSTREAM_SHA:
        raise ValueError('IndependentSmall source does not match reviewed revision')
    text = source.decode()
    text = replace_once(text, 'from cutlass import Int32\n',
                        f'# Inkling: grouped dispatch derived from FlashInfer {UPSTREAM}.\n'
                        f'# Original file SHA-256: {UPSTREAM_SHA}\n'
                        'from cutlass import Int32\n')
    text = replace_once(text, 'class IndependentSmall:', 'class GroupedIndependentSmall:')
    text = replace_once(text, '        out: cute.Tensor,\n    ):\n'
                        '        tx, _, _ = cute.arch.thread_idx()\n'
                        '        tile, _, _ = cute.arch.block_idx()\n'
                        '        bx = tile % (self.n // 64)\n'
                        '        by = tile // (self.n // 64)\n',
                        '        out: cute.Tensor,\n        indptr: cute.Tensor,\n    ):\n' + DISPATCH)
    text = replace_once(text, '        m0 = by * self.tile_m\n', '        m0 = 0\n')
    text = replace_once(text, '        stream: cuda.CUstream,\n',
                        '        indptr: cute.Tensor,\n        stream: cuda.CUstream,\n')
    text = replace_once(text, 'self.kernel(a, b, sfa, sfb, alpha, out).launch(',
                        'self.kernel(a, b, sfa, sfb, alpha, out, indptr).launch(')
    text = replace_once(text, '            grid=(\n'
                        '                (self.n // 64) * cute.ceil_div(cute.size(a, mode=[0]), self.tile_m),\n'
                        '                1,\n                1,\n            ),\n',
                        f'            grid=(self.n // {TILE_N}, {EXPERTS}, 1),\n')
    ast.parse(text)
    return text


def emit(source: Path, destination: Path) -> None:
    # 'x' also prevents overwriting the caller's reviewed source or past output.
    rendered = generate(source.read_bytes())
    with destination.open('x', encoding='utf-8') as file:
        file.write(rendered)


def load_generated(path: Path):
    name = 'inkling_grouped_independent_small'
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError('expected emitted module path')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def prepare(module, n: int, k: int, tile_rows=TILE_ROWS):
    import cutlass
    import cutlass.cute as cute

    if n != N or k not in KS or tile_rows not in (8,16,32):
        raise ValueError('unsupported projection geometry')
    op = module.GroupedIndependentSmall(n, k, tile_rows, CANDIDATE_TILE_K)
    fake = cute.runtime.make_fake_compact_tensor
    args = [fake(cutlass.Int32, (cute.sym_int(),), assumed_align=32) for _ in range(2)]
    args += [fake(cutlass.Int32, (cute.sym_int(),), assumed_align=16) for _ in range(2)]
    args += [fake(cutlass.Float32, (1,), assumed_align=4),
             fake(cutlass.BFloat16, (cute.sym_int(),), assumed_align=16),
             fake(cutlass.Int32, (EXPERTS + 1,), assumed_align=4)]
    return cute.compile(op.launch, *args, cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                        options='--enable-tvm-ffi')


