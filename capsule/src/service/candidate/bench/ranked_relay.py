"""Private local HTTP transport for a single bounded run and fresh serial replay.

A fresh HTTP connection per request crosses a pre-opened Docker stdio channel.
The server container retains network isolation. No headers, responses, prompt
interpretation, endpoint secret or client connection details enter the index.
"""
from contextlib import contextmanager, ExitStack
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import queue
import re
import secrets
import select
import socketserver
import stat
import struct
import subprocess as sp
import threading
import time


MODEL='Inkling-2-Mini'
ACTIVE='inkling-gb10-lab-fixed'
COLD='inkling-gb10-lab-reference'
TOKENIZE='/tokenize'
CHAT='/v1/chat/completions'
TEXT='/v1/completions'
NATIVE='/generate'
MODELS='/v1/models'
POSTS=(CHAT,TEXT,TOKENIZE,NATIVE)
FALLBACK={400,404,405,422,501}
MAX_REQUEST=16<<20
MAX_RESPONSE=128<<20
MAX_POSTS=1024
WIDTH=8
LOW=18<<20
HIGH=40<<20
# Only request content is copied to the launch. A worker makes one independent
# loopback HTTP call at a time. read1 forwards available bytes with no SSE parse,
# line buffer, event aggregation or wait for a full buffer. EOF is explicit.
INNER=r'''import http.client,struct,sys
src=sys.stdin.buffer
out=sys.stdout.buffer
def put(data):
    while data:
        n=out.write(data)
        if not n: raise OSError()
        data=data[n:]
    out.flush()
put(b'READY')
for header in src:
    route,n=header.decode('ascii').split()
    n=int(n)
    if not (route=='/v1/models' and n==0 or
            route in ('/v1/chat/completions','/v1/completions','/tokenize','/generate')
            and 0<n<=16<<20):
        raise ValueError()
    body=src.read(n)
    if len(body)!=n: raise EOFError()
    conn=http.client.HTTPConnection('127.0.0.1',18888,timeout=1800)
    try:
        conn.request('POST' if n else 'GET',route,body if n else None,
                     {'Content-Type':'application/json','Connection':'close'} if n else {'Connection':'close'})
        with conn.getresponse() as res:
            if res.getheader('Content-Encoding','identity')!='identity': raise ValueError()
            kind=res.getheader('Content-Type','application/octet-stream').encode('ascii')
            put(struct.pack('!HH',res.status,len(kind))+kind)
            while True:
                part=res.read1(65536)
                if not part: break
                put(struct.pack('!I',len(part))+part)
            if res.length not in (None,0): raise EOFError()
            put(bytes(4))
    finally:
        conn.close()
'''


def need(ok):
    if not ok:
        raise ValueError('invalid ranked relay request, transport or evidence')


def unique(items):
    result=dict(items)
    need(len(items)==len(result))
    return result


def classify(path,raw):
    """Classify solely for admission. Never change the forwarded bytes."""
    need(path in POSTS and 0<len(raw)<=MAX_REQUEST)
    body=json.loads(raw,object_pairs_hook=unique)
    need(type(body) is dict)
    nll=path==NATIVE or path==TEXT and any(
        k in body for k in ('logprobs','prompt_logprobs','echo'))
    if path==NATIVE:
        need(set(body)=={'text','sampling_params','return_logprob','logprob_start_len'}
             and isinstance(body['text'],str) and body['return_logprob'] is True
             and body['logprob_start_len']==0
             and body['sampling_params']==dict(max_new_tokens=1,temperature=0))
    else:
        need(body.get('model')==MODEL)
        if path==TOKENIZE:
            need(set(body)=={'model','prompt','add_special_tokens'}
                 and body['add_special_tokens'] is False and isinstance(body['prompt'],str))
        else:
            permitted={'model','temperature','max_tokens','stream','stream_options','ignore_eos'}
            permitted.update({'messages','seed','top_p','chat_template_kwargs','reasoning_effort',
                              'tools','tool_choice','response_format','logprobs','top_logprobs'} if path==CHAT else
                             {'prompt','add_special_tokens','cache_salt','echo','logprobs','prompt_logprobs'})
            need(body.keys()<=permitted and body.get('temperature')==0
                 and type(body.get('max_tokens')) is int
                 and 0<body['max_tokens']<=(1 if nll else 16384))
            if path==CHAT:
                lp=body.get('logprobs',False)
                k=body.get('top_logprobs',0)
                need(type(lp) is bool and type(k) is int and 0<=k<=5 and (lp or not k))
                need(type(body.get('messages')) is list and body['messages'])
            else:
                need(isinstance(body.get('prompt'),(str,list)) and body['prompt'])
    return (HIGH if nll and len(raw)>32768 else LOW),nll


def command(name):
    need(name in (ACTIVE,COLD))
    return ['docker','exec','-i','-e','OPENAI_API_KEY=',name,'python3','-IBu','-c',INNER]


def wait(fd,deadline,write=False):
    left=deadline-time.monotonic()
    if left<=0 or not any(select.select([] if write else [fd],[fd] if write else [],[],left)):
        raise TimeoutError('ranked local relay timeout')


class Channel:
    def __init__(self,name):
        self.p=sp.Popen(command(name),stdin=sp.PIPE,stdout=sp.PIPE,stderr=sp.DEVNULL,bufsize=0)
        self.r=self.p.stdout.fileno()
        self.w=self.p.stdin.fileno()
        os.set_blocking(self.w,False)

    def close(self):
        self.p.stdin.close()
        self.p.stdout.close()
        try:
            need(self.p.wait(timeout=10)==0)
        except sp.TimeoutExpired:
            self.p.kill()
            self.p.wait()
            raise

    def receive(self,n,deadline):
        data=bytearray()
        while len(data)<n:
            wait(self.r,deadline)
            part=os.read(self.r,n-len(data))
            need(part)
            data.extend(part)
        return bytes(data)

    def ready(self):
        need(self.receive(5,time.monotonic()+20)==b'READY')

    def call(self,path,raw,start,send):
        need(path in POSTS and raw or path==MODELS and not raw)
        deadline=time.monotonic()+30
        for part in (f'{path} {len(raw)}\n'.encode(),raw):
            view=memoryview(part)
            while view:
                wait(self.w,deadline,True)
                n=os.write(self.w,view)
                need(n>0)
                view=view[n:]
        deadline=time.monotonic()+1800
        status,size=struct.unpack('!HH',self.receive(4,deadline))
        need(100<status<600 and 0<size<=255)
        media=self.receive(size,deadline).decode('ascii')
        need(re.fullmatch(r'[ -~]+',media))
        start(status,media)
        total=0
        while True:
            n,=struct.unpack('!I',self.receive(4,deadline))
            if not n:
                return status
            total+=n
            need(n<=65536 and total<=MAX_RESPONSE)
            send(self.receive(n,deadline))


def filename(i):
    return f'{i:04d}.json'


def save(path,raw):
    with os.fdopen(os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'wb') as f:
        f.write(raw)


def safe(path,directory=False):
    st=path.lstat()
    need(path.resolve(strict=True)==path and st.st_uid==os.getuid() and not st.st_mode&0o077
         and (stat.S_ISDIR(st.st_mode) if directory else
              stat.S_ISREG(st.st_mode) and st.st_nlink==1 and 0<st.st_size<=MAX_REQUEST))
    return path


def body(folder,row):
    raw=safe(folder/filename(row['ordinal'])).read_bytes()
    need(len(raw)==row['bytes'] and sha256(raw).hexdigest()==row['sha256'])
    return raw


def status_ok(code,nll):
    return code==200 or nll and code in FALLBACK


def audit(folder):
    """Revalidate a complete local POST archive, including exact permit order."""
    root=safe(Path(folder),True)
    rows=json.loads(safe(root/'index.json').read_bytes(),object_pairs_hook=unique)
    permits=json.loads(safe(root/'permits.json').read_bytes())
    need(type(rows) is list and 0<len(rows)<=MAX_POSTS and type(permits) is list
         and len(rows)==len(permits))
    need({p.name for p in root.iterdir()}==
         {'index.json','permits.json'}|{filename(i) for i in range(len(rows))})
    for i,(r,v) in enumerate(zip(rows,permits,strict=True)):
        need(set(r)=={'ordinal','path','sha256','bytes','available','floor','busy','status','stream'}
             and all(type(r[k]) is int for k in ('ordinal','bytes','available','floor','busy','status'))
             and r['ordinal']==i and type(v) is int and r['available']==v>=r['floor']
             and 1<=r['busy']<=min(i+1,WIDTH))
        floor,nll=classify(r['path'],body(root,r))
        need(r['floor']==floor and status_ok(r['status'],nll))
    return rows


class Archive:
    def __init__(self,folder,probe,channels):
        self.root=Path(folder)
        need(self.root.is_absolute() and self.root.resolve()==self.root)
        self.root.mkdir(mode=0o700)
        safe(self.root,True)
        self.probe=probe
        self.workers=queue.Queue()
        for channel in channels:
            self.workers.put(channel)
        self.lock=threading.Lock()
        self.failed=threading.Event()
        self.rows=[]
        self.busy=0

    def issue(self,path,raw,start,send):
        worker=self.workers.get(timeout=40)
        row=None
        try:
            if path==MODELS:
                need(not raw and not self.failed.is_set())
                return worker.call(path,raw,start,send)
            floor,nll=classify(path,raw)
            # quiet.check has cumulative state. Serialize its updates and bind
            # each permit to an immutable request before any bytes go upstream.
            with self.lock:
                i=len(self.rows)
                need(i<MAX_POSTS and not self.failed.is_set())
                save(self.root/filename(i),raw)
                available=self.probe()
                need(type(available) is int and available>=floor and not self.failed.is_set())
                row=dict(ordinal=i,path=path,bytes=len(raw),sha256=sha256(raw).hexdigest(),
                         available=available,floor=floor,busy=self.busy+1,status=None,stream=None)
                self.rows.append(row)
                self.busy+=1
            from bench import snapshot_receipt
            status=snapshot_receipt.capture(worker,path,raw,start,send,row)
            row['status']=status
            need(status_ok(status,nll))
            return status
        except BaseException:
            self.failed.set()
            raise
        finally:
            if row is not None:
                with self.lock:
                    self.busy-=1
            self.workers.put(worker)

    def finish(self):
        need(not self.failed.is_set() and self.rows and not self.busy)
        for key,data in [('permits',[r['available'] for r in self.rows]),('index',self.rows)]:
            save(self.root/(key+'.json'),json.dumps(data,sort_keys=True).encode()+b'\n')
        need(audit(self.root)==self.rows)


class Bridge(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.0'
    disable_nagle_algorithm=True

    def log_message(self,*args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(20)

    def response(self,code,kind):
        self.send_response_only(code)
        self.send_header('Content-Type',kind)
        self.send_header('Connection','close')
        self.end_headers()

    def do_request(self):
        s=self.server
        need(self.client_address[0]=='127.0.0.1' and self.path.startswith(s.prefix+'/')
             and self.headers.get_all('Host')==[f'127.0.0.1:{s.server_port}']
             and not any(k in self.headers for k in
                         ('Authorization','Proxy-Authorization','Cookie','Transfer-Encoding','Expect')))
        path=self.path[len(s.prefix):]
        if self.command=='GET':
            need(path==MODELS and self.headers.get('Content-Length','0')=='0')
            raw=b''
        else:
            need(path in POSTS and self.headers.get_all('Content-Type')==['application/json']
                 and len(self.headers.get_all('Content-Length',[]))==1
                 and re.fullmatch('[1-9][0-9]{0,7}',self.headers['Content-Length']))
            size=int(self.headers['Content-Length'])
            need(size<=MAX_REQUEST)
            raw=self.rfile.read(size)
            need(len(raw)==size)
        s.archive.issue(path,raw,self.response,self.wfile.write)

    do_POST=do_GET=do_request


class Loop(ThreadingHTTPServer):
    allow_reuse_address=False
    request_queue_size=32
    daemon_threads=False

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name,self.server_port=self.server_address

    def handle_error(self,*args):
        self.archive.failed.set()


@contextmanager
def pool(name,n):
    with ExitStack() as stack:
        channels=[]
        for _ in range(n):
            c=Channel(name)
            stack.callback(c.close)
            channels.append(c)
        for c in channels:
            c.ready()
        yield channels


@contextmanager
def serve(name,probe,folder):
    """Run under the existing guarded service lock. A new archive is required."""
    need(name==ACTIVE)
    with pool(name,WIDTH) as channels:
        archive=Archive(folder,probe,channels)
        with Loop(('127.0.0.1',0),Bridge) as server:
            server.archive=archive
            server.prefix='/'+secrets.token_hex(24)
            thread=threading.Thread(target=server.serve_forever,args=(.05,))
            thread.start()
            try:
                yield f'http://127.0.0.1:{server.server_port}{server.prefix}/v1'
            finally:
                server.shutdown()
                thread.join()
        archive.finish()


def replay(name,probe,folder,source):
    """Replay every issued POST in recorded admission order. Discard all reply bytes."""
    need(name==COLD)
    source=Path(source)
    rows=audit(source)
    with pool(name,1) as channels:
        archive=Archive(folder,probe,channels)
        for r in rows:
            code=archive.issue(r['path'],body(source,r),lambda *_:None,lambda _:None)
            need(code==r['status'])
        need(audit(source)==rows)
        archive.finish()
    return archive.rows
