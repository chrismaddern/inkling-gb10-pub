"""Separate owner-side test for one reserved local service. No model input files."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import re
import secrets
import socket
import sys
import threading
import time


CHAT='/v1/chat/completions'
TEXT='/v1/completions'
LONG=6188
CASES=('Show a Python generator that emits overlapping windows of three measurements.',
       'Write two valid JSON objects for books with a shelf, author and loan date.',
       'Describe the process for mounting a new photograph in a museum.',
       'Return a Rust test for a function that sums an iterator of positive integers.')


def need(ok):
    if not ok:
        raise ValueError('failed owner-side check')


def plan():
    common=dict(model='Inkling-2-Mini',stream=True,stream_options=dict(include_usage=True),
                ignore_eos=True,temperature=0)
    group=[(CHAT,common|dict(max_tokens=96,reasoning_effort='low',
               messages=[dict(role='user',content=q)])) for q in CASES]
    burst=[
        'Write a Python routine to merge overlapping closed date ranges.',
        'Explain how a folded map is printed on both sides.',
        'Return a list of six book titles and page counts as JSON.',
        'Describe a simple stop for a model railway passenger service.',
        'Write a Go function to count Unicode characters in a line.',
        'Draft a checklist for preparing an outdoor group photograph.',
        'Give a TypeScript definition for a tree with named vertices.',
        'Make a small CSV table showing dates and paint colors.',
    ]
    wave=[(CHAT,common|dict(max_tokens=128,reasoning_effort='low',
               messages=[dict(role='user',content=q)])) for q in burst]
    ledger=''.join(f'Sector {i}, trays {i%37}, red {i%7}, blue {i%21}.\n' for i in range(343))
    ledger+="Write a Python function that totals trays and reports inconsistent counts."
    first,rotated=[secrets.token_urlsafe(32) for _ in range(2)]
    need(first!=rotated)
    return [group,wave]+[[(TEXT,common|dict(max_tokens=32,prompt=ledger,add_special_tokens=False,
                                        cache_salt=salt))] for salt in (first,first,rotated)]


def decode(lines,path,body):
    result=[]
    reason=[]
    end=usage=None
    done=False
    first=None
    for raw in lines:
        line=raw.strip()
        if not line or line.startswith(b':'):
            continue
        need(not done and line.startswith(b'data:'))
        payload=line[5:].strip()
        if payload==b'[DONE]':
            done=True
            continue
        data=json.loads(payload)
        need(not data.get('error'))
        if data.get('usage') is not None:
            need(usage is None)
            usage=data['usage']
        for choice in data.get('choices') or []:
            need(choice.get('index',0)==0 and end is None)
            d=choice['delta'] if path==CHAT else {'content':choice.get('text')}
            need(not d.get('tool_calls'))
            content=d.get('content') or ''
            traces=[d[k] for k in ('reasoning','reasoning_content') if d.get(k)]
            need(len(traces)<=1)
            if first is None and (content or traces):
                first=time.monotonic()
            result.append(content)
            reason.extend(traces)
            end=choice.get('finish_reason')
    need(done and first is not None and end=='length' and usage)
    n=usage['prompt_tokens']
    hit=usage['prompt_tokens_details']['cached_tokens']
    count=usage['completion_tokens']
    need(all(type(v) is int for v in (n,hit,count)) and count==body['max_tokens'] and 0<=hit<=n)
    signature=sha256(json.dumps([''.join(data) for data in (result,reason)]).encode()).hexdigest()
    return dict(prompt=n,hit=hit,count=count),first,signature


def post(endpoint,binding,barrier,pair):
    path,data=pair
    wire=json.dumps(data,separators=(',',':')).encode()
    need(path in (TEXT,CHAT) and not endpoint.is_symlink() and endpoint.read_text()==binding[0])
    c=HTTPConnection('127.0.0.1',int(binding[1]),timeout=120)
    try:
        barrier.wait(timeout=10)
        start=time.monotonic()
        c.request('POST',binding[2]+path,wire,{'Content-Type':'application/json','Connection':'close'})
        with c.getresponse() as response:
            need(response.status==200)
            info,first,digest=decode(response,path,data)
        return info|dict(first_ms=round((first-start)*1e3,3),
                         wall_ms=round((time.monotonic()-start)*1e3,3)),digest
    finally:
        c.close()


def run(root):
    need(root.resolve(strict=True)==root and root.is_dir() and root.stat().st_uid==os.getuid()
         and not root.stat().st_mode&0o077 and not (root/'candidate/finish').exists())
    endpoint=root/'candidate/endpoint'
    need(endpoint.resolve(strict=True)==endpoint and endpoint.is_file() and endpoint.stat().st_size<256)
    binding=re.fullmatch(r'http://127\.0\.0\.1:([1-9][0-9]{0,4})(/[0-9a-f]{48})/v1\n',
                         endpoint.read_text())
    need(binding and 1024<=int(binding[1])<=65535)
    results=[]
    digests=[]
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for group in plan():
            gate=threading.Barrier(len(group))
            for row,d in pool.map(lambda item:post(endpoint,binding,gate,item),group):
                results.append(row)
                digests.append(d)
    need([r['hit'] for r in results]==[0]*13+[LONG,0] and len(set(digests[-3:]))==1)
    need(all(r['prompt']==LONG for r in results[-3:]) and sum(r['count'] for r in results)==1504)
    snapshot=dict(chats=12,serial=3,observed=results,seconds=round(time.monotonic()-start,4))
    with (root/'client.json').open('x') as f:
        json.dump(snapshot,f,sort_keys=True,allow_nan=False)
    with (root/'closing').open('xb') as f:
        f.write(b'complete\n')
    (root/'closing').rename(root/'candidate/finish')


if __name__=='__main__':
    try:
        need(__debug__ and sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode
             and os.getuid()!=0 and socket.gethostname()==os.environ['INKLING_APPROVED_HOST']
             and os.environ['INKLING_RANKED_SNAPSHOT']=='explicitly-approved'
             and os.environ['INKLING_GPU_WINDOW']=='1')
        os.umask(0o077)
        folder,=sys.argv[1:]
        run(Path(folder))
    except Exception:
        sys.exit('Local exercise incomplete. Allow guarded service retirement.')
