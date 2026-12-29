"""Eager DFlash prefix verification on the original strided KV reservation.

Only the scheduler's live request count selects a geometry. Native compact
packing gathers tokens, positions and write slots, in that order per request;
native scatter, greedy cutoff, speculative commit and KV retirement own rollback.
"""
from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
import os

from bench.continuous_runtime import COMPACT, MAX_SLOTS, width
from bench.packed_sconv import FIXED
from bench.trace import splice

WORKER = 'speculative/dflash_worker_v2.py'
SCONV = 'layers/attention/linear/inkling_sconv_backend.py'

PINS = {
    WORKER: '99bfa181ecc7ff206953ac996740c187fcf7a68326fdaed3c7367ef7a7b27a6f',
    SCONV: '6bf451345f4d56a651bc1d0277a09076e7be677878c3e2a75c3484be976d25d3',
    'speculative/ragged_verify.py': '4fa8567baddad3fd64a2369ce0fca9aa0c7714239e386077b8c15fda76c632ab',
    'speculative/dspark_components/dspark_verify.py':
        '35b88afcce324e6795cbebf4e9ebc87d7b9a977d81b956417fc1b47186d75de8',
}


# Native frozen layout: widths and cumulative offsets only. Positions, request
# slots, draft tokens and KV writes are gathered afresh by the executor.
@lru_cache(maxsize=MAX_SLOTS, typed=True)
def plan(layout_type, n, block, device, *, policy):
    if policy not in COMPACT or block != 8:
        raise ValueError('expected compact width-eight draft')
    size = width(policy, n)
    return layout_type.from_verify_lens(verify_lens_cpu=[size] * n, device=device, grid=[size * n])


def stride(batch):
    """ShortConv must not see another request's leading rows as a draft tail."""
    layout = batch.ragged_verify_layout
    n = batch.batch_size
    rows = batch.input_ids.numel()
    if layout is None or not n or rows % n:
        raise ValueError('missing compact geometry')
    size = rows // n
    if (not 1 <= size <= batch.spec_info.draft_token_num
            or layout.graph_num_tokens != rows or layout.total_verify_tokens != rows
            or list(layout.verify_lens_cpu) != [size] * n):
        raise ValueError('expected equal, unpadded compact convolution strides')
    return size


def worker(text):
    for marker in ('cutoff_verify_lens=None if layout is None else layout.verify_lens,',
                   'cap_lens=None if layout is None else layout.verify_lens.to(torch.int32),',
                   '        verify.commit(\n'):
        if text.count(marker) != 1:
            raise ValueError('native cutoff or commit changed')
    if 'continuous_compact' in text:
        raise ValueError('duplicate compact worker')
    # Replace just the geometry decision, keeping the native confidence relay,
    # executor, stop/commit and per-request state. Do not build two layouts.
    native = '''        layout = self._verify_planner.schedule_layout(
            req_pool_indices=batch.req_pool_indices,
            prefix_lens=prefix_lens,
            device=self.device,
            confidence=confidence,
            budget=verify_token_budget,
        )
'''
    if text.count(native) != 1:
        raise ValueError('unexpected native verify planner')
    text = text.replace(native, '''        from bench.continuous_compact import plan, current_policy
        layout = plan(RaggedVerifyLayout, len(batch.seq_lens), int(self.block_size), self.device,
                      policy=current_policy())
''')
    text = splice(text, '        run_compact = self._verify_planner is not None and (\n',
                  '        if SIMULATE_ACC_LEN > 0 or batch.has_grammar or not _is_all_greedy(sampling_info):\n'
                  '            raise ValueError("continuous verification requires native greedy")\n')
    return splice(text, '        if run_compact:\n            target_out = self._run_compact_verify(\n',
                  '        if not run_compact:\n            raise ValueError("compact verification unavailable")\n')


def current_policy():
    return os.environ['INKLING_CONTINUOUS_POLICY']


def convolution(text):
    if text.count(FIXED) != 2:
        raise ValueError('expected the pinned fused and unfused verification paths')
    return text.replace(FIXED, '            from bench.continuous_compact import stride\n'
                       '            draft_token_num = stride(forward_batch)\n')


def compact_changes(root):
    sources = {}
    for name, pin in PINS.items():
        data = (root / name).read_bytes()
        if sha256(data).hexdigest() != pin:
            raise ValueError(f'unexpected compact verifier: {name}')
        sources[name] = data.decode()
    return {root / WORKER: worker(sources[WORKER]), root / SCONV: convolution(sources[SCONV])}
