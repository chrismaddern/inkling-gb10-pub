"""Scheduler → target → stream accounting for the single-rank lab server.

No retained requests or CUDA reads. The scheduler may retire a batch *after*
launching the next one; credit output only at result processing, not launch.
"""
from __future__ import annotations

from bench import four_occupancy as occ
from collections import Counter, deque
from contextvars import ContextVar
from functools import wraps
import json
import os

MARK = 'INKLING_CONTINUOUS '
DRAIN = 'INKLING_DRAIN '
POLICIES = ('target', 'fixed4', 'fixed16', 'compact8', 'adaptive')
COMPACT = ('compact8', 'adaptive')
MAX_SLOTS = 8


from bench import full_prefill as full
prefill_limits = full.limits


def width(policy, n):
    if type(n) is not int or not 1 <= n <= MAX_SLOTS or policy not in POLICIES:
        raise ValueError('unsupported running batch or policy')
    if policy == 'adaptive':
        # Keep a common, even physical stride for Inkling short convolution.
        # Twelve target rows shared across the batch; at least one guess each.
        return max(2, min(8, 2 * (6 // n)))
    return {'target': 1, 'fixed4': 4, 'fixed16': (16 if n==1 else 8), 'compact8': 8}[policy]


def _report(count, **event):
    if count & (count - 1) == 0:
        print(MARK + json.dumps(event, separators=(',', ':')), flush=True)


class Counts:
    def __init__(self, policy):
        self.policy = policy
        self.single = [0]*16
        self.pending = deque()
        self.nonuniform = self.unequal_eight = self.triples = 0
        self.calls = Counter()
        self.dense = Counter()
        self.retired = Counter()
        self.useful = Counter()
        self.accepted = Counter()
        self.prefill_rows = 0
        self.offers = []
        self.owners = {}
        self.progressing = Counter()
        self.joint_progress = Counter()
        self.peak_progress = Counter()
        self.all_progress = Counter()

    def drain(self):
        if self.pending:
            raise ValueError("outstanding physical verifier launch")
        if not self.calls:
            return
        # One exact, content-free summary per busy interval, never per token.
        steps = [dict(phase=phase, requests=n, step_rows=rows, graph=graph, calls=count)
                 for (phase, n, rows, graph), count in sorted(self.calls.items())]
        progress = [dict(requests=n, batches=count, active_rows=self.progressing[n],
                         joint_batches=self.joint_progress[n], peak_active=self.peak_progress[n],
                         useful=self.useful[n], all_active=self.all_progress[n],
                         useful_accepts=self.accepted[n])
                    for n, count in sorted(self.retired.items())]
        print(DRAIN + json.dumps(dict(policy=self.policy, dense=dict(self.dense), steps=steps, progress=progress, singleton=self.single, unequal=self.nonuniform, unequal_eight=self.unequal_eight, triples=self.triples,
                                      prefill_rows=self.prefill_rows, full_offers=self.offers), separators=(',', ':')), flush=True)
        self.__init__(self.policy)

    def forward(self, batch, graph, n):
        phase = {'TARGET_VERIFY': 'verify', 'DECODE': 'decode', 'EXTEND': 'prefill'}.get(
            batch.forward_mode.name)
        if not phase:
            return
        # The native single-token graph may gather its own inputs & positions.
        # Count the corresponding live KV writes, never the graph's padding.
        relay = phase == 'decode' and getattr(batch, 'input_ids_from_graph', False)
        rows = batch.out_cache_loc.numel() if relay else batch.input_ids.numel()
        if n != batch.batch_size or batch.req_pool_indices.numel() != n:
            raise ValueError('target did not cover the scheduled requests')
        if phase != 'prefill':
            expected = 'decode' if self.policy == 'target' else 'verify'
            if (phase != expected or not graph or occ.row_count(batch) != rows
                    or (not relay and batch.positions.numel() != rows)
                    or batch.out_cache_loc.numel() != rows):
                raise ValueError('unexpected physical target or KV geometry')
            caps = occ.dist.lengths(batch.ragged_verify_layout,n,rows)
            self.nonuniform += int(n==4 and len(set(caps))>1)
            self.unequal_eight += int(n==8 and len(set(caps))>1)
            self.triples += int(n==3 and len(set(caps))>1)
            if n==1:
                from bench import solo_rows
                logical=solo_rows.confirm(rows)
                caps=(logical,)
                self.single[logical-1]+=1
            self.pending.append(caps)
        if phase == 'prefill':
            self.offers.append(full.sample(n, rows, graph, self.owners))
            self.prefill_rows += rows
        # Aggregate prefill over chunk sizes too: bounded cardinality even for 1M.
        key = phase, n, rows if phase != 'prefill' else 0, bool(graph)
        self.calls[key] += 1
        count = self.calls[key]
        _report(count, phase=phase, policy=self.policy, requests=n, distinct=n,
                graph=bool(graph), calls=count, step_rows=rows,
                rows=rows * count if phase != 'prefill' else None)

    def progress(self, deltas):
        n = len(deltas)
        if not n:
            return
        caps = self.pending.popleft()
        if len(caps)!=n or any(d > cap for d,cap in zip(deltas,caps,strict=True)):
            raise ValueError('more useful tokens than verified rows')
        self.retired[n] += 1
        self.useful[n] += sum(deltas)
        active = sum(d > 0 for d in deltas)
        self.progressing[n] += active
        self.all_progress[n] += int(active == n)
        self.joint_progress[n] += int(active >= 2)
        self.peak_progress[n] = max(self.peak_progress[n], active)
        # A non-empty group includes one target token. Do not credit a draft
        # past a stop/cap or count an overlapped, discarded tail as progress.
        self.accepted[n] += sum(max(0, d - 1) for d in deltas)
        _report(self.retired[n], phase='retire', policy=self.policy, requests=n,
                batches=self.retired[n], useful=self.useful[n], useful_accepts=self.accepted[n])


_counts = Counts(os.environ.get('INKLING_CONTINUOUS_POLICY', 'target'))
_launch = ContextVar('scheduled_requests', default=0)


"""Only unconstrained, unadjusted greedy requests may enter these graphs."""


from bench.score_input import allowed

def supported(req):
    p = req.sampling_params
    return (p.top_k == 1 and p.top_p == 1.0 and p.min_p == 0 and p.min_new_tokens == 0
            and p.frequency_penalty == 0 and p.presence_penalty == 0 and p.repetition_penalty == 1
            and allowed(req) and not req.return_sampling_mask and not req.return_flat_raw_top_logprobs
            and req.logprob.token_ids_logprob is None
            and req.logprob.token_ids_logprob_rows is None and req.custom_logit_processor is None
            and p.logit_bias is None and not any(getattr(p, name, None) is not None for name in
                 ('regex', 'ebnf', 'json_schema', 'structural_tag', 'custom_params')))


def drain():
    _counts.drain()


def scheduled(run):
    @wraps(run)
    def bound(engine, batch, *args, **kwargs):
        reqs = batch.reqs
        n = len(reqs)
        if n:
            ordered = [r.kv.req_pool_idx for r in reqs]
            slots = set(ordered)
            indices = getattr(batch, 'req_pool_indices_cpu', None)
            if indices is not None and (indices.device.type != 'cpu' or indices.tolist() != ordered):
                raise ValueError('host KV row order differs from scheduled requests')
            if (n > MAX_SLOTS or len({r.rid for r in reqs}) != n
                    or len(slots) != n or any(type(s) is not int or not 1 <= s < 9 for s in ordered)):
                raise ValueError('missing or aliased request slots at launch')
        ctx = full.current.set(reqs)
        token = _launch.set(n)
        try:
            if batch.forward_mode.name == "EXTEND":
                from research.prompt_snapshot import cache as snapshot
                with snapshot.scheduled(engine,batch):
                    return run(engine, batch, *args, **kwargs)
            return run(engine, batch, *args, **kwargs)
        finally:
            _launch.reset(token)
            full.current.reset(ctx)
    return bound


def observe(batch, graph):
    n = _launch.get()
    if n:
        _counts.forward(batch, graph, n)


def _through_stop(req):
    # Same bound as Req.output_ids_through_stop, without slicing the output.
    size = len(req.output_ids)
    return size if req.finished_len is None else min(req.finished_len, size)


def processed(process):
    @wraps(process)
    def retire(engine, batch, *args, **kwargs):
        if batch.forward_mode.name != 'DECODE':
            return process(engine, batch, *args, **kwargs)
        before = [(req, _through_stop(req)) for req in batch.reqs]
        result = process(engine, batch, *args, **kwargs)
        _counts.progress([max(0, _through_stop(req) - size) for req, size in before])
        return result
    return retire
