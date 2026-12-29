"""Reserved GB10 host adapter for handing back the target's clean file cache at load end."""
import fcntl
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import runpy
import socket
import stat
import sys
import time

MODEL=Path(os.environ['INKLING_TARGET_ASSETS'])
SHARD=MODEL/'model-00001-of-00001.safetensors'
LOCK=Path.home()/'.local/state/inkling-gb10/pi-exclusive.lock'
WEIGHT='65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1'
DEVICE='df88111ce7b042df17e2122f6c62abff4505105e074abec6a3d788e8356d7577'
ENTRY=('owner',)
READY=b'The server is fired up and ready to roll!'
MARK=re.compile(rb'\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d PID\d+\] Load weight end\. elapsed=[\d.]+ s, '
                rb'type=Inkling2LoopForConditionalGeneration, quant=inkling2, avail mem=[\d.]+ GB, mem usage=[\d.]+ GB\.')


def need(value):
    if not value:
        raise ValueError('wrong dedicated target, host or startup sequence')


def identity(f):
    s=os.fstat(f.fileno())
    need(SHARD.resolve(strict=True)==SHARD and os.path.samestat(s,SHARD.lstat())
         and stat.S_ISREG(s.st_mode) and s.st_nlink==1 and s.st_uid==os.getuid()
         and s.st_size==19526019168 and not s.st_mode&2)
    fields=[s.st_dev,s.st_ino,s.st_mode,s.st_uid,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
    return sha256(json.dumps([WEIGHT,*fields]).encode()).hexdigest()


def source():
    return os.fdopen(os.open(SHARD,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC),'rb')


def snapshot():
    with source() as f:
        pin=identity(f)
        need(file_digest(f,'sha256').hexdigest()==WEIGHT and identity(f)==pin)
    return pin


def memory():
    data={line.split(':')[0]:int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()
          if line.split(':')[0] in ('MemFree','MemAvailable','Cached')}
    return [data[k] for k in ('MemFree','MemAvailable','Cached')]


def locked():
    # The original owner must already hold its lock. Do not acquire or release it.
    s=LOCK.lstat()
    need(stat.S_ISREG(s.st_mode) and s.st_uid==os.getuid())
    for fd in Path('/proc/self/fdinfo').iterdir():
        try:
            if not os.path.samestat(s,os.fstat(int(fd.name))):
                continue
            if re.search(r'^lock:\s*\d+:\s+FLOCK\s+ADVISORY\s+WRITE\s+'+str(os.getpid())+r'\s',
                         fd.read_text(),re.MULTILINE):
                return
        except FileNotFoundError:
            continue
        except OSError as exc:
            if exc.errno!=9:
                raise
    raise ValueError('original holder missing')


def release(pin):
    locked()
    with source() as f:
        need(identity(f)==pin)
        before=memory()
        t=time.monotonic_ns()
        os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
        elapsed=time.monotonic_ns()-t
        after=memory()
        need(identity(f)==pin)
    print('TargetCacheKiB',*before,*after,'elapsed_ns',elapsed,flush=True)


class Startup:
    """Pass through all log bytes. Never change readiness or its time limit."""
    def __init__(self,path,action):
        self.path=path
        self.action=action
        self.count=0
        self.tail=b''

    def open(self,mode):
        need(mode=='xb')
        self.out=self.path.open(mode)
        return self

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.out.close()

    def write(self,data):
        written=self.out.write(data)
        block=self.tail+data
        found=list(MARK.finditer(block))
        if found:
            need(len(found)==1 and not self.count and READY not in block[:found[0].end()])
            self.action()
            self.count+=1
            block=block[found[0].end():]
        self.tail=block[-512:]
        return written


def validate_flags(args):
    # The original host parsers also accept abbreviations and --key=value.
    # Accept only separate arguments with full names for the pinned paths.
    for flag in ('--model','--export-pin','--out'):
        need([a for a in args if a.startswith('--') and flag.startswith(a.split('=')[0])]==[flag])
        need(args.index(flag)+1<len(args))


def run(entry,pin,args):
    validate_flags(args)
    root=Path.cwd()
    need(entry in ENTRY and args.count('--model')==1 and args[args.index('--model')+1]==str(MODEL)
         and args.count('--export-pin')==1 and '--asset-inventory' not in args
         and re.fullmatch('[0-9a-f]{64}',pin)
         and sha256((root/'bench/device.py').read_bytes()).hexdigest()==DEVICE
         and sha256((root/'SHA256SUMS').read_bytes()).hexdigest()==args[args.index('--export-pin')+1])
    with source() as f:
        need(identity(f)==pin)
    sys.path.insert(0,str(root))
    from bench import device
    need(Path(device.__file__).resolve()==root/'bench/device.py' and
         device.READY==READY and 'bench.wise' not in sys.modules)
    original=device.wait_ready
    calls=[]
    def wait(name,start,timeout,log):
        need(not calls and log.name=='service.startup.log')
        listener=Startup(log,lambda:release(pin))
        calls.append(listener)
        result=original(name,start,timeout,listener)
        need(listener.count==1)
        return result
    device.wait_ready=wait
    sys.argv=[entry,*args]
    try:
        if entry=='owner':
            runpy.run_path(str(root/'owner.py'),run_name='__main__')
        else:
            runpy.run_module(entry,run_name='__main__',alter_sys=True)
    finally:
        device.wait_ready=original
    need(len(calls)==(0 if '--render-only' in args else 1))
    if calls:
        folder=Path(args[args.index('--out')+1])
        for name in ('service.startup.log','server.log'):
            raw=(folder/name).read_bytes()
            target=list(MARK.finditer(raw))
            need(len(target)==1 and target[0].end()<raw.find(READY))
    with source() as f:
        need(identity(f)==pin)


if __name__=='__main__':
    os.umask(0o077)
    need(sys.flags.isolated and sys.dont_write_bytecode and __debug__ and
         socket.gethostname()==os.environ['INKLING_APPROVED_HOST'])
    if sys.argv[1:]==['--snapshot',str(MODEL)]:
        with LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            locked()
            print(snapshot())
    else:
        run(sys.argv[1],sys.argv[2],sys.argv[3:])
