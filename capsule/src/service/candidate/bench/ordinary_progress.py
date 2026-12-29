from bench.continuous import *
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
    if samples or not totals['useful']:
        raise ValueError('missing complete interval with useful target work or joint progress')
    if len(offers)!=totals['single_prefills'] or sum(r[3] for r in offers)!=totals['prefill_rows']:
        raise ValueError('bad prefill total')
    return dict(totals, full_offers=offers)
