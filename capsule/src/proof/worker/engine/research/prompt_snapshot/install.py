"""Host adapter and private receipt reconciliation. The default service stays cold."""
from research.projected_snapshot import live as proj
KEY='INKLING_PROJECTED_PROMPT'
from hashlib import sha256
import json
import os
import re

from research.prompt_snapshot.cache import EVENT, LIMIT, MAX_ROWS, require, upper

BASE = '695ad3cf57c120f8370f11c2562b9975f256ae672ff35a13a993341124d06695'
FLAG = 'INKLING_TEXT_SNAPSHOT'
ANCHOR = 'PYTHONPATH=/opt/inkling-bench python3 -B -m research.page_bank.install four && '
INSTALL = 'PYTHONPATH=/opt/inkling-bench python3 -B -m research.prompt_snapshot.install && '
MARK = 'Salted text snapshot installed '
PROOF = MARK + BASE + ' ' + str(LIMIT)
LABEL = '8 slots, explicit salted causal snapshot, serial prefill, 12288 at all occupancies'


def patch(raw):
    require(sha256(raw).hexdigest()==BASE,'need immutable post-head model')
    old = '            hidden = self.llm(input_ids, positions, forward_batch, input_embeds)'
    src = raw.decode()
    require(src.count(old)==1, 'unexpected model forward')
    new = '''            if forward_batch.forward_mode.name == "EXTEND":
                from research.prompt_snapshot import cache as snapshot
                hidden = snapshot.forward(self.llm, input_ids, positions, forward_batch, input_embeds)
            else:
    ''' + old
    src = src.replace(old,new)
    compile(src,'<snapshot>','exec')
    return src


def inject(script):
    require(KEY not in os.environ and KEY not in script and FLAG not in os.environ and FLAG not in script and INSTALL not in script
            and script.count(ANCHOR)==1 and script.count('-e INKLING_JOINED_GATE=1 ')==1
            and '--disable-radix-cache' in script and '--enable-cache-report' in script
            and 'MAX_RUNNING_REQUESTS=8' in script, 'not a clean full Joined command')
    return script.replace(ANCHOR,ANCHOR+INSTALL).replace('-e INKLING_JOINED_GATE=1 ',
                                                         '-e INKLING_JOINED_GATE=1 -e '+KEY+'=1 -e '+FLAG+'=1 ')


def environment(info):
    cfg = info['Config']
    cmd = ' '.join(cfg['Cmd'])
    require([v for v in cfg['Env'] if v.startswith(KEY+'=')]==[KEY+'=1'],'projected snapshot disabled')
    require([v for v in cfg['Env'] if v.startswith(FLAG+'=')]==[FLAG+'=1'] and
            cmd.count(ANCHOR+INSTALL)==1 and cmd.count(INSTALL)==1 and
            '--disable-radix-cache' in cmd and '--enable-cache-report' in cmd,
            'wrong snapshot command')


def admission(log):
    require(log.count(proj.INSTALLED)==1 and log.count(MARK)==1 and log.count(PROOF)==1 and
            log.count('INVARIANT_PREFILL_V1 '+LABEL)==1, 'unconfirmed snapshot policy')
    return {'limit':LIMIT, 'source':BASE, 'policy':LABEL}


def _digest(value):
    return type(value) is str and re.fullmatch('[0-9a-f]{64}',value) is not None


def audit(log, native_records, *, reported=None):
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
                and 0<=start<total<=1048576 and n==min(total-start,MAX_ROWS),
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


def reconcile(log, native_records, baseline, reported):
    """Require matched fresh serial cold, API usage and complete native output.

    For a separate paired test including each repeated request in BOTH lists.
    Baseline service must retain disabled reuse. The existing cold exact gate
    remains mandatory for all other tests.
    """
    from collections import Counter
    def payload(row, reference):
        ids, stop = row['ids'], row['finish']
        require(set(row)=={'prompt_sha','prompt','ids','finish','cached_tokens','cap','ignore_eos','request_sha'}
                and _digest(row['prompt_sha']) and _digest(row['request_sha']) and
                type(row['cached_tokens'])==int and 0<=row['cached_tokens']<=row['prompt']
                and (not reference or row['cached_tokens']==0)
                and type(row['prompt'])==int and row['prompt']>0 and type(row['cap'])==int
                and type(row['ignore_eos'])==bool and isinstance(ids,list) and 0<len(ids)<=row['cap']
                and all(type(i)==int and i>=0 for i in ids)
                and ((stop['type']=='length' and len(ids)==row['cap'] and stop.get('length',len(ids))==len(ids))
                     or (stop['type']=='stop' and not row['ignore_eos'] and stop.get('matched')==ids[-1])),
                'invalid completion or reference')
        return (row['prompt_sha'],row['prompt'],row['cap'],row['ignore_eos'],
                tuple(ids),json.dumps(stop,sort_keys=True))
    require(reported is not None and baseline and len(baseline)==len(native_records)
            and len({r['request_sha'] for seq in (baseline,native_records) for r in seq})==2*len(baseline),
            'missing or duplicate paired request')
    stats = audit(log,native_records,reported=reported)
    require(Counter(payload(x,False) for x in native_records)==Counter(payload(x,True) for x in baseline),
            'native prefill parity failure')
    return stats | dict(ids=sum(len(r['ids']) for r in native_records),exact=True)


if __name__=='__main__':
    from bench.trace import ROOT
    from bench import full_prefill as full
    require(full.FULL and full.LABEL==LABEL and os.getenv(FLAG)=='1' and
            os.getenv('INKLING_CONTINUOUS_POLICY')=='fixed16' and os.getenv('INKLING_JOINED_GATE')=='1'
            and os.getenv('INKLING_HIGHSEED_HEAD')=='1','wrong cache profile')
    require(os.getenv(KEY)=='1','projected switch absent')
    proj.install(ROOT)
    path = ROOT/'models/inkling2.py'
    require(path.is_file() and not path.is_symlink(),'missing target model')
    from research.controller_pass import runtime
    path.write_text(runtime.install(patch(path.read_bytes()), ROOT))
    print(PROOF,flush=True)
