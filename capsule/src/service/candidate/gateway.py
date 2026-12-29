"""Private bounded access to one previously admitted, isolated engine."""
from collections import Counter
from hashlib import sha256
import json
import os
import stat
import threading
import time

from bench import ranked_relay as relay

CANCEL=threading.Event()
MARK=b'complete\n'


def need(ok):
    if not ok:
        raise ValueError('invalid owner session')


def admission(path,raw):
    relay.classify(path,raw)
    return json.loads(raw,object_pairs_hook=relay.unique)


def finished(path):
    try:
        info=path.lstat()
    except FileNotFoundError:
        return False
    need(stat.S_ISREG(info.st_mode) and info.st_nlink==1 and info.st_uid==os.getuid()
         and not info.st_mode&0o077 and info.st_size==len(MARK) and path.read_bytes()==MARK)
    return True


def serve(name,probe,out,limit,seconds):
    need(name==relay.ACTIVE and type(limit) is int and 1<=limit<=relay.MAX_POSTS
         and type(seconds) is int and 1<=seconds<=7200)
    end=time.monotonic()+seconds
    mark=out/'finish'
    endpoint=out/'endpoint'
    ready=out/'opening'
    need(not finished(mark) and not endpoint.exists() and not endpoint.is_symlink())
    # The relay holds its archive lock on admission. Only POSTs use a permit.
    issued=0
    def permit():
        nonlocal issued
        need(issued<limit and not CANCEL.is_set() and time.monotonic()<end and not finished(mark))
        issued+=1
        return probe()
    with relay.serve(name,permit,out/'http') as url:
        need(url.startswith('http://127.0.0.1:') and url.endswith('/v1'))
        try:
            relay.save(ready,(url+'\n').encode('ascii'))
            ready.rename(endpoint)
            while not finished(mark):
                need(not CANCEL.wait(.2) and time.monotonic()<end)
            need(issued and not CANCEL.is_set() and time.monotonic()<end)
        finally:
            endpoint.unlink(missing_ok=True)
            ready.unlink(missing_ok=True)
    need(issued==len(relay.audit(out/'http'))<=limit and not CANCEL.is_set())


def generated(rows):
    return [r for r in rows if r['path']!=relay.TOKENIZE and r['status']==200]


def credit(row):
    if row['path']==relay.TEXT and row['body'].get('stream') is True:
        v=row['stream']
        need(type(v) is dict and type(v['cached_prompt_tokens']) is int
             and 0<=v['cached_prompt_tokens']<=v['prompt_tokens'] and v['stream_done_marker'] is True)
        return v['cached_prompt_tokens']
    need(row['stream'] is None)
    return 0


def compare(rows,reference,events,idx,serial):
    # Native multiset equality, cold cache checks and identical POST archives
    # have already been required by snapshot_receipt.exact and proof.archive.
    # Additionally bind the serial prompt order to each observed cache debit.
    left,right=generated(idx),generated(serial)
    need(len(rows)==len(reference)==len(left)==len(right)>0)
    starts={e['request']:e['salt'] for e in events if e['start']==0}
    need(len(starts)==len(rows))
    expected=Counter()
    def key(v,salt,reused):
        return (v['prompt_sha'],v['prompt'],v['cap'],v['ignore_eos'],len(v['ids']),
                v['finish']['type'],salt,reused)
    for a,b,n in zip(left,right,reference,strict=True):
        need(a['body']==b['body'] and a['path']==b['path'] and n['cached_tokens']==credit(b)==0)
        hit=credit(a)
        if a['stream'] is not None:
            s=a['stream']
            need((s|dict(cached_prompt_tokens=0))==b['stream'])
            need((s['prompt_tokens'],s['completion_tokens'],s['finish_reason'])==
                 (n['prompt'],len(n['ids']),n['finish']['type']))
        salt=a['body'].get('cache_salt')
        need(not hit or salt)
        expected[key(n,sha256(salt.encode()).hexdigest() if salt else '',hit)]+=1
    need(expected==Counter(key(v,starts[v['request_sha']],v['cached_tokens']) for v in rows))
