"""Collect native generation IDs through the exact stop, once per completed request."""
from hashlib import sha256
import json
import os
from pathlib import Path

SOURCE='6190808c3dacf9c00dee6eef9c3ab53093811d59eb619a73fd282c71fa21357a'
PATH='managers/scheduler_components/output_streamer.py'
RECEIPT='/tmp/inkling-final-native.jsonl'
MARK='Checked native completion observer '
INSTALL='PYTHONPATH=/opt/inkling-bench python3 -B -m bench.four_witness && '


def emit(req,path):
    # No tensor reads, input text, prompt IDs, rerouting, or mutation.
    from array import array
    from hashlib import sha256
    import json
    import os
    def input_digest(ids):
        try:
            payload = array('I',ids).tobytes()
        except OverflowError:
            if min(ids)<0 or max(ids)>1_000_000+(1<<62)-1:
                raise
            payload = b'inkling-mm-u64-v1' + array('Q',ids).tobytes()
        return sha256(payload).hexdigest()
    row=dict(prompt_sha=input_digest(req.origin_input_ids),
        prompt=len(req.origin_input_ids),ids=list(req.output_ids_through_stop),
        finish=req.finished_reason.to_json(),cached_tokens=int(req.cached_tokens),
        cap=req.sampling_params.max_new_tokens,ignore_eos=req.sampling_params.ignore_eos,
        request_sha=sha256(req.rid.encode()).hexdigest())
    raw=(json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    fd=os.open(path,os.O_WRONLY|os.O_APPEND|os.O_NOFOLLOW)
    try:
        if os.write(fd,raw)!=len(raw):
            raise OSError('incomplete receipt')
    finally:
        os.close(fd)


def instrument(raw):
    import inspect
    if sha256(raw).hexdigest()!=SOURCE:
        raise ValueError('unrecognized native streamer')
    src=raw.decode()
    key='                req.finished_len = len(req.output_ids)\n            should_output = True\n'
    if src.count(key)!=1 or '_inkling_observe(' in src:
        raise ValueError('missing or duplicate output observer')
    src=src.replace(key,key+f'            _inkling_observe(req,{RECEIPT!r})\n')
    src+='\n\n'+inspect.getsource(emit).replace('def emit(','def _inkling_observe(')
    compile(src,PATH,'exec')
    return src


def inject(script):
    key='bash -lc "'
    if script.count(key)!=1 or 'four_witness' in script:
        raise ValueError('unexpected renderer')
    return script.replace(key,key+INSTALL)


def read(path):
    lines=path.read_text().splitlines()
    return [json.loads(line) for line in lines]


def window(before,after):
    if len(after)<=len(before) or before!=after[:len(before)]:
        raise ValueError('incomplete or inconsistent observer')
    rows=after[len(before):]
    if len({row['request_sha'] for row in after})!=len(after):
        raise ValueError('request identity reuse')
    return rows


def identities(records):
    seen={}
    for row in records:
        key=row['prompt_sha']
        ids=row['ids']
        stop=row['finish']
        if (not 0<len(ids)<=row['cap'] or not all(type(x)==int and x>=0 for x in ids)
                or type(row['prompt'])!=int or row['prompt']<1 or row['cached_tokens']!=0
                or len(key)!=64 or key in seen or not (
                    stop['type']=='length' and len(ids)==row['cap'] and stop.get('length',len(ids))==len(ids)
                    or stop['type']=='stop' and not row['ignore_eos'] and stop.get('matched')==ids[-1])):
            raise ValueError('invalid completion, cache, native stop or input identity')
        seen[key]={k:v for k,v in row.items() if k!='request_sha'}
    if not seen:
        raise ValueError('empty capture')
    return seen


def exact(rows,baseline):
    current=identities(rows)
    if baseline is not None:
        if {r['request_sha'] for r in rows}&{r['request_sha'] for r in baseline}:
            raise ValueError('reused request identity')
        expected=identities(baseline)
        if current.keys()!=expected.keys():
            raise ValueError('different inputs')
        if current!=expected:
            bad=next(k for k in current if current[k]!=expected[k])
            a,b=current[bad]['ids'],expected[bad]['ids']
            start=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
            raise ValueError(f'native mismatch at {bad[:10]} after {start} matched IDs')
    return dict(requests=len(rows),inputs=sum(r['prompt'] for r in rows),ids=sum(len(r['ids']) for r in rows),
                exact=baseline is not None,stops=sum(r['finish']['type']=='stop' for r in rows),
                identity=sha256(json.dumps(current,sort_keys=True,separators=(',',':')).encode()).hexdigest())


if __name__=='__main__':
    from bench.trace import ROOT
    path=ROOT/PATH
    text=instrument(path.read_bytes())
    os.close(os.open(RECEIPT,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600))
    path.write_text(text)
    from bench import ranked_cuts
    ranked_cuts.install(ROOT)
    print(MARK+SOURCE,flush=True)
