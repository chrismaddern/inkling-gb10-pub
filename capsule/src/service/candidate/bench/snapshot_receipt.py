from collections import Counter
import json
from research.prompt_snapshot.install import require,EVENT,_digest,LIMIT,upper,MAX_ROWS
from hashlib import sha256
def sha(s):
    return sha256(s.encode()).hexdigest()

def stream(raw):
    """Parse only after all bytes have already been forwarded in order."""
    done=False
    usage=finish=None
    chunks=[]
    for line in raw.splitlines():
        line=line.strip()
        if not line or line.startswith(b':'):
            continue
        need(not done and line.startswith(b'data:'))
        item=line[5:].strip()
        if item==b'[DONE]':
            done=True
            continue
        obj=json.loads(item)
        need(not obj.get('error'))
        if obj.get('usage') is not None:
            need(usage is None)
            usage=obj['usage']
        for choice in obj.get('choices') or []:
            need(choice.get('index',0)==0 and finish is None and not choice.get('delta'))
            chunks.append(choice.get('text') or '')
            finish=choice.get('finish_reason')
    text=''.join(chunks)
    need(done and text and usage and finish=='length')
    cached=usage['prompt_tokens_details']['cached_tokens']
    n,out=usage['prompt_tokens'],usage['completion_tokens']
    need(all(type(x) is int for x in (cached,n,out)) and 0<=cached<=n and n>0 and out>0)
    return dict(prompt_tokens=n,completion_tokens=out,cached_prompt_tokens=cached,
                output_sha256=sha(text),reasoning_sha256=sha(''),stream_sha256=sha(text),
                output_characters=len(text),reasoning_characters=0,stream_done_marker=True,
                finish_reason=finish)

def capture(worker,path,raw,start,send,row):
    """Observe token completion streams on both HTTP paths. Never modify a byte."""
    if path!='/v1/completions' or json.loads(raw).get('stream') is not True:
        return worker.call(path,raw,start,send)
    buf=bytearray()
    def emit(chunk):
        send(chunk)
        buf.extend(chunk)
    status=worker.call(path,raw,start,emit)
    if status==200:
        row['stream']=stream(buf)
    return status

def need(ok):
    if not ok:
        raise ValueError('ranked cache accounting mismatch')

def exact(rows,other,native):
    """Compare native content apart from independent, separately proved usage."""
    from bench import ranked_proof as proof
    if other is not None:
        # This arm is the separate greedy replay, always run the unmodified validator.
        proof.tally(rows,native)
    return proof.exact(rows,other,NativeProjection)

def physical(cuts,counts):
    # full_prefill.validate independently proves the physical ceiling in each drain.
    # Bind each snapshot to exactly that ledger, including owner on continuation.
    offers=counts['full_offers']
    need(len(cuts)==len(offers)==counts['single_prefills'] and
         sum(event['rows'] for event in cuts)==counts['prefill_rows'])
    owners={}
    for event,offer in zip(cuts,offers,strict=True):
        _,_,_,size,index,total,start,_=offer
        need((event['start'],event['rows'],event['total'])==(start,size,total))
        if index==0 and start==0:
            owners.clear()
        if start==0:
            need(index==len(owners))
            owners[index]=event['request']
        need(owners[index]==event['request'])

def audited_cuts(log, native_records, *, reported=None):
    """Use a full, contiguous post-ready log interval starting from an empty cache.

    Optional reported maps request_sha to (cache salt SHA-256 or '', API cached count).
    Always check the independent native observer's counts. Never alter its records.
    """
    seen = {}
    resident = []
    salt = live = None
    used = pos = 0
    marks = [s.split(EVENT,1)[1] for s in log.splitlines() if EVENT in s]
    require(log.count(EVENT)==len(marks) and marks,'missing prefill events')
    for raw in marks:
        event = json.loads(raw)
        require(set(event)=={'request','start','rows','total','status','salt','part','bytes','cached'}
                and all(type(event[k])==int for k in ('start','rows','total','bytes','cached')),
                'unexpected prefill event')
        req, key, status = event['request'],event['salt'],event['status']
        start,n,total,cost = (event[k] for k in ('start','rows','total','bytes'))
        require(_digest(req) and (key=='' or _digest(key)) and _digest(event['part'])
                and 0<=start<total<=1048576 and 0<n<=min(total-start,MAX_ROWS),
                'invalid cut geometry')
        if start==0:
            require(req not in seen,'reused request')
            seen[req] = [0,total,key,0]
        require(req in seen and seen[req][:3]==[start,total,key],'broken request chain')
        if status in ('hit','fill'):
            require(key and 0<cost<=upper(n),'invalid snapshot footprint')
            if start==0:
                if live is not None or key!=salt:
                    resident,used = [],0
                salt,live,pos = key,req,0
            require(live==req and salt==key,'lost ownership')
            part = (n,event['part'],cost)
            if status=='hit':
                require(pos<len(resident) and resident[pos]==part,'hit without prior identical cut')
                seen[req][3]+=n
            else:
                resident[pos:] = [part]
                used = sum(x[2] for x in resident)
                require(used<=LIMIT,'resident limit')
            pos+=1
            if start+n==total:
                del resident[pos:]
                live=None
        else:
            require(status in ('pressure','budget','bypass') and cost==0,'invalid miss')
            resident,salt,live,used = [],None,None,0
        seen[req][0]+=n
        require(seen[req][3]==event['cached'],'incorrect credit')
    rows = {x['request_sha']:x for x in native_records}
    require(len(rows)==len(native_records) and rows.keys()==seen.keys() and
            (reported is None or reported.keys()==seen.keys()),'unpaired native receipts')
    for key,(end,total,s,hits) in seen.items():
        row = rows[key]
        require(type(row['cached_tokens'])==int and row['cached_tokens']==hits
                and end==total==row['prompt'],'incomplete prefix or invalid native credit')
        if reported is not None:
            require(tuple(reported[key])==(s,hits),'API and runtime cache evidence disagree')
    tokens = sum(v[1] for v in seen.values())
    hits = sum(v[3] for v in seen.values())
    return dict(requests=len(rows),cuts=len(marks),cold_requests=sum(not v[3] for v in seen.values()),
                prompt_tokens=tokens,cached_tokens=hits,cold_pct=100*(tokens-hits)/tokens)

def identities(records):
    seen={}
    for row in records:
        key=row['prompt_sha']
        ids=row['ids']
        stop=row['finish']
        if (not 0<len(ids)<=row['cap'] or not all(type(x)==int and x>=0 for x in ids)
                or type(row['prompt'])!=int or row['prompt']<1 or not 0<=row['cached_tokens']<=row['prompt']
                or len(key)!=64 or key in seen or not (
                    stop['type']=='length' and len(ids)==row['cap'] and stop.get('length',len(ids))==len(ids)
                    or stop['type']=='stop' and not row['ignore_eos'] and stop.get('matched')==ids[-1])):
            raise ValueError('invalid completion, cache, native stop or input identity')
        seen[key]={k:v for k,v in row.items() if k not in ('request_sha','cached_tokens')}
    if not seen:
        raise ValueError('empty capture')
    return seen

class NativeProjection:
    identities=staticmethod(identities)
