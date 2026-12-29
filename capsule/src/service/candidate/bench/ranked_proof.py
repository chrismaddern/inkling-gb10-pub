from collections import Counter
import json,re
from hashlib import sha256
def require(ok,label):
    if not ok:
        raise ValueError(label)

def digest(path):
    require(path.resolve(strict=True)==path and path.is_file(),'unexpected evidence path')
    return sha256(path.read_bytes()).hexdigest()

def canonical(value):
    return json.dumps(value,sort_keys=True,allow_nan=False,separators=(',',':'))

def tally(rows,native):
    result=Counter()
    seen=set()
    for row in rows:
        # Use the sealed native validator for all token fields and detailed stops.
        item=native.identities([row])
        rid=row['request_sha']
        require(all(re.fullmatch('[a-f0-9]{64}',k) for k in (rid,row['prompt_sha']))
                and rid not in seen and type(row['ignore_eos']) is bool and type(row['cap']) is int
                and type(row['cached_tokens']) is int,'invalid request identity')
        seen.add(rid)
        result[canonical(item)]+=1
    require(seen,'no native responses')
    return result,seen

def exact(rows,other,native):
    result,seen=tally(rows,native)
    if other is not None:
        expected,prior=tally(other,native)
        require(not prior&seen,'request IDs reused')
        require(expected==result,'different greedy IDs, stops or prompt identities')
    return dict(requests=len(seen),inputs=sum(r['prompt'] for r in rows),ids=sum(len(r['ids']) for r in rows),
                exact=other is not None,stops=sum(r['finish']['type']=='stop' for r in rows),
                identity=sha256(canonical(result).encode()).hexdigest())

def archive(root,relay,rows,other=None):
    index=relay.audit(root)
    path='/tokenize'
    calls=[r for r in index if r['path']!=path and r['status']==200]
    require(len(rows)==len(calls) and len(index)==len(json.loads((root/'permits.json').read_bytes())),
            'HTTP and native counts disagree')
    keys=('ordinal','path','sha256','bytes','status')
    identity=lambda entries: [[r[k] for k in keys] for r in entries]
    if other is not None:
        require(identity(index)==identity(relay.audit(other)),'request replay mismatch')
    return sha256(canonical(identity(index)).encode()).hexdigest()
