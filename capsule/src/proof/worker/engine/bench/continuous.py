"""Render an isolated native SGLang continuous-batching experiment. Never starts it."""
from __future__ import annotations

import argparse
from bench import four_occupancy as occ
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path

from adaptive import render as base_render
from bench.astra_reserve import FULL
from bench.continuous_runtime import COMPACT, DRAIN, MARK, MAX_SLOTS, POLICIES, width
from bench.trace import ROOT, TP_ANCHOR, splice
from bench.wise_runtime import once

WORKER = 'managers/tp_worker.py'
SCHEDULER = 'managers/scheduler.py'
PINS = {
    WORKER: '07fbaa3e257fb0d420ef14558b7cbac36cedfe352a3516fa3c19f432f1ff685a',
    SCHEDULER: '2f925c4e8785a316cff2d2b42cf259bc3c5ca434cbb6d875b5a43f92fa4cad0d',
}
START = 'bash -lc "python3 -m sglang.launch_server'
CHUNKS = (512, 1024, 2048, 4096, 8192, 12288)


def instrument(text):
    if 'from bench.continuous_runtime import observe' in text:
        raise ValueError('continuous witness already installed')
    return splice(text, TP_ANCHOR,
                  '            from bench.continuous_runtime import observe\n'
                  '            observe(forward_batch, can_run_cuda_graph)\n', after=True)


def scheduler(text):
    if 'from bench import continuous_runtime' in text:
        raise ValueError('scheduler already instrumented')
    # Keep the native poll/abort, filter, admission, speculation and delayed
    # result paths. The scheduler alternates prefill and decode when both exist.
    anchor = '    @scheduler_stage_method(SCHEDULER_STAGE_RUN_BATCH)\n'
    text = splice(text, anchor, '    from bench import continuous_runtime as _continuous\n\n'
                  '    @_continuous.scheduled\n')
    text = splice(text, '    @scheduler_stage_method(SCHEDULER_STAGE_PROCESS_BATCH_RESULT)\n',
                  '    @_continuous.processed\n')
    text = splice(text, '        self.invariant_checker.run(CheckPhase.IDLE)\n',
                  '        self._continuous.drain()\n', after=True)
    text = splice(text, '        self._bind_pp_arrival_prefetch(req, recv_req)\n',
                  '        if not self._continuous.supported(req):\n'
                  '            self._reject_bad_request(req, "Greedy generation required. Output log probabilities support up to five alternatives")\n'
                  '            return\n')
    # Adjust BEFORE the adder charges pages. Never replace its physical pool,
    # recurrent-state, tile, chunk continuation or retraction accounting.
    return splice(text, '        num_mixed_decode_tokens = running_bs if self.is_mixed_chunk else 0\n',
                  '        chunked_prefill_size, max_prefill_tokens = self._continuous.prefill_limits(\n'
                  '            chunked_prefill_size, max_prefill_tokens, running_bs, self.page_size)\n')


def changes(root, policy):
    if policy not in POLICIES:
        raise ValueError('unknown verifier')
    result = {}
    for name, transform in ((SCHEDULER, scheduler), (WORKER, instrument)):
        path = root / name
        data = path.read_bytes()
        if sha256(data).hexdigest() != PINS[name]:
            raise ValueError(f'unexpected pinned runtime: {name}')
        result[path] = transform(data.decode())
    if policy in COMPACT:
        from bench.continuous_compact import compact_changes
        result.update(compact_changes(root))
    for path, text in result.items():
        compile(text, str(path), 'exec')
    return result


def render(recipe: bytes, *, slots: int, policy='target', chunk=1024) -> str:
    if type(slots) is not int or not 1 <= slots <= MAX_SLOTS:
        raise ValueError('running slots must be 1–8')
    if policy not in POLICIES or type(chunk) is not int or chunk not in CHUNKS:
        raise ValueError('invalid continuous policy or chunk size')
    if policy == 'target':
        script = base_render(recipe, mode='reference')
    else:
        # No one-request shortcuts, selector overwrite or fused acceptance.
        script = base_render(recipe, mode='fixed', stock_accept=True, disable_sam=True,
                             ablate_verify_kernels=True, draft_width=4 if policy == 'fixed4' else 8)
    if policy=='fixed16':
        if slots!=8:
            raise ValueError('expected eight running slots')
        script=once(script,'--speculative-num-draft-tokens 8','--speculative-num-draft-tokens 16')
    if policy in COMPACT:
        # Do not replay a graph keyed by rows: 2x4 and 1x8 have different KV
        # owners and convolution strides. Keep the matched compact control eager too.
        script = once(script, 'SGLANG_RAGGED_VERIFY_MODE=static', 'SGLANG_RAGGED_VERIFY_MODE=compact')
        script = once(script, '--attention-backend fa4', '--disable-decode-cuda-graph --attention-backend fa4')
    for key, value, default in (
        ('MAX_RUNNING_REQUESTS', slots, 48), ('CUDA_GRAPH_MAX_BS', slots, 48),
        ('CUDA_GRAPH_MAX_BS_PREFILL', 128, 12288), ('CHUNKED_PREFILL_SIZE', chunk, 12288),
        ('MAX_PREFILL_TOKENS', chunk, 12288),
    ):
        script = once(script, f'{key}="${{{key}:-{default}}}"', f'{key}={value}')
    script = once(script, '--page-size 128',
                  f'--page-size 128 --max-total-tokens {FULL} --max-queued-requests 16 '
                  '--schedule-policy fcfs --prefill-max-requests 1 --prefill-decode-interval 1 --stream-interval 1')
    script = once(script, '-e PYTHONPATH=', f'-e INKLING_CONTINUOUS_POLICY={policy} -e PYTHONPATH=')
    return once(script, START, 'bash -lc "PYTHONPATH=/opt/inkling-bench '
                'python3 -m bench.continuous install && '
                'PYTHONPATH=\\\"\\$PYTHONPATH:/opt/inkling-bench\\\" '
                'python3 -m sglang.launch_server')


def audit(lines, *, policy, slots):
    """Reduce complete post-ready intervals. Never infer sharing from SSE overlap."""
    width(policy, slots)
    from bench import full_prefill as full
    offers = []
    totals = Counter()
    # Every shape logs calls 1, 2, 4, ... . A drain alone could include
    # warmup or other traffic before the client's measurement boundary.
    samples = {}

    def reconcile(key, total):
        last_sample = samples.get(key, 0)
        if not last_sample <= total < 2 * last_sample:
            raise ValueError('incomplete target or retirement observations')
        del samples[key]

    for line in lines:
        if MARK in line:
            event = json.loads(line.split(MARK, 1)[1])
            phase, n = event['phase'], event['requests']
            if phase == 'retire':
                key, count = ('retire', n), event['batches']
            else:
                if event['distinct'] != n:
                    raise ValueError('aliased requests')
                rows = 0 if phase == 'prefill' else event['step_rows']
                key, count = (phase, n, rows, event['graph']), event['calls']
            if event['policy'] != policy or count != max(1, 2 * samples.get(key, 0)):
                raise ValueError('missing, mixed or duplicate observations')
            samples[key] = count
        if DRAIN not in line:
            continue
        record = json.loads(line.split(DRAIN, 1)[1])
        if record['policy'] != policy:
            raise ValueError('mixed services')
        calls = sum(step['calls'] for step in record['steps'] if step['phase']=='prefill')
        full.validate(record['full_offers'], calls, record['prefill_rows'])
        if sum(i[7] for i in record['full_offers'])!=sum(
                x['calls'] for x in record['steps'] if x['phase']=='prefill' and x['graph']):
            raise ValueError('wrong prefill graph tally')
        offers.extend(record['full_offers'])
        totals['intervals'] += 1
        totals['prefill_rows'] += record['prefill_rows']
        paid = Counter()
        launched = Counter()
        for step in record['steps']:
            n, calls, rows = step['requests'], step['calls'], step['step_rows']
            if type(n) is not int or not 1 <= n <= slots or type(calls) is not int or calls < 1:
                raise ValueError('unexpected request or launch count')
            reconcile((step['phase'], n, rows, step['graph']), calls)
            if step['phase'] == 'prefill':
                if n!=1:
                    raise ValueError('unexpected shared prefill')
                totals['single_prefills']+=calls
                continue
            if (step['phase'] != ('decode' if policy == 'target' else 'verify')
                    or not step['graph'] or not occ.key(n,rows)):
                raise ValueError('unexpected verifier shape')
            totals['peak_decode_requests'] = max(totals['peak_decode_requests'], n)
            launched[n] += calls
            paid[n] += calls * rows
            totals['target_rows'] += calls * rows
            totals['target_calls'] += calls
            totals['shared_calls'] += calls if n > 1 else 0
        for result in record['progress']:
            n, useful = result['requests'], result['useful']
            accepts, active = result['useful_accepts'], result['active_rows']
            joint, peak = result['joint_batches'], result['peak_active']
            if (result['batches'] != launched.pop(n, None) or not 0 <= active <= n * result['batches']
                    or not 0 <= joint <= result['batches'] or joint * 2 > active or (n == 1 and joint)
                    or not 0 <= peak <= min(n, active) or (peak >= 2) != bool(joint)
                    or accepts < 0 or accepts != useful - active or useful > min(active * width(policy, n), paid[n])):
                raise ValueError('unpaired launch or credit beyond verified rows')
            reconcile(('retire', n), result['batches'])
            totals['peak_progressing_requests'] = max(totals['peak_progressing_requests'], peak)
            totals['joint_batches'] += joint
            totals['useful'] += useful
            totals['shared_useful'] += useful if n > 1 else 0
            totals['shared_accepted'] += accepts if n > 1 else 0
        if launched or samples:
            raise ValueError('unretired target work or unpaired observations')
    if samples or not totals['useful'] or (slots > 1 and not totals['joint_batches']):
        raise ValueError('missing complete interval with useful target work or joint progress')
    if len(offers)!=totals['single_prefills'] or sum(r[3] for r in offers)!=totals['prefill_rows']:
        raise ValueError('bad prefill total')
    return dict(totals, full_offers=offers)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    launch = commands.add_parser('render', help='print a guarded script; do not execute it')
    launch.add_argument('recipe', type=Path)
    launch.add_argument('--slots', type=int, required=True)
    launch.add_argument('--policy', choices=POLICIES, default='target')
    launch.add_argument('--chunk', type=int, choices=CHUNKS, default=1024)
    proof = commands.add_parser('audit', help='check isolated post-ready log intervals offline')
    proof.add_argument('log', type=Path)
    proof.add_argument('--policy', choices=POLICIES, required=True)
    proof.add_argument('--slots', type=int, required=True)
    commands.add_parser('install', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.command == 'render':
        print(render(args.recipe.read_bytes(), slots=args.slots, policy=args.policy, chunk=args.chunk), end='')
    elif args.command == 'audit':
        with args.log.open() as stream:
            print(json.dumps(audit(stream, policy=args.policy, slots=args.slots), sort_keys=True))
    else:
        policy = os.environ['INKLING_CONTINUOUS_POLICY']
        for path, text in changes(ROOT, policy).items():
            path.write_text(text)
        print('Four head: greedy admission installed', flush=True)
        from bench import full_prefill
        print(full_prefill.MARK,flush=True)
        print('Installed native target batch shape counters:', policy, flush=True)


if __name__ == '__main__':
    main()
