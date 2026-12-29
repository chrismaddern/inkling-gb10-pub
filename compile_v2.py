"""Build the fixed-path v2 head twice. Export only a pair matching the reviewed digest."""
import argparse
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import socket
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory, NamedTemporaryFile
import time

IMAGE = 'lmsysorg/sglang@sha256:ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf'
CONFIG = 'sha256:562da78087e2b2cdd20e57c8129f716f312e404481d5f961564d5b9bbe3f93ec'
V1 = '5bca6055cfa4a4ed30315f5eab6c51767c8468353aca38c4be9e60460bf450b7'
# Two isolated reference builds. Neither value has an operator override.
FIRST = '5069728f068c24047b763fd9550d8d4a08526464af77298a7878b39e411cd581'
SECOND = '5069728f068c24047b763fd9550d8d4a08526464af77298a7878b39e411cd581'


def expected():
    require(isinstance(FIRST,str) and re.fullmatch('[0-9a-f]{64}',FIRST) and
            FIRST==SECOND and FIRST!=V1 and FIRST!='0'*64)
    return FIRST


PICO = 'overlays/n361-s3b-p/recipe/overlay/inkling_pico12/third_party/pico'
INPUT = {
    'affq4_sm121.cuh': '2527a7921a2c4c9860e39c5b61ec2db75325b64213bf203ebc34631edf47d4e6',
    'rows.cu': 'fbf6f61df2099929bf8a7dba0ef99d6b119bfad851545e0aecf69b1ffa922f0e',
}
INCLUDES = {
    'kernels/gemv16.cu': '91230a0b0783d2af5da87d6476e60c2dc2d94d60879998e54db547dc6f01982d',
    'kernels/common.cuh': '5d96f43891a930cffa23c8649a79d28d019f7597bf5b2ac51e46eb6de5ff6e87',
    'kernels/dsk.h': 'baa1d8d7ff69d0f132acbfba354eb35dc4e5011b5f3e1ae3d177d6d1dcfb5256',
    'common/check.h': '60b3ad14b8d2291101c82f3cc8c0653a6e778b1db9abfe463992dd3737550b4f',
}
FLAGS = ['nvcc','-std=c++20','-O3','--expt-relaxed-constexpr','-arch=sm_121a',
         '--shared','-Xcompiler','-fPIC','-I','/opt/forge-stock/'+PICO]
V2_FLAGS = FLAGS[:-2]+['--frandom-seed=20261229']+FLAGS[-2:]
LIMIT = 128 << 20
NAME = 'inkling-highseed-v2-rebuild'


def require(ok):
    if not ok:
        raise ValueError('identity, isolation or build check failed')


def read(path, pin):
    st = path.lstat()
    require(path.resolve(strict=True)==path and stat.S_ISREG(st.st_mode) and
            st.st_nlink==1 and 0<st.st_size<=4<<20)
    with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),'rb') as f:
        raw = f.read(st.st_size+1)
    require(len(raw)==st.st_size and sha256(raw).hexdigest()==pin)
    return raw


def inputs(src, ext):
    for p in (src, ext):
        require(p.is_absolute() and p.resolve(strict=True)==p and p.is_dir() and
                p.stat().st_uid==os.getuid() and not p.stat().st_mode&0o077 and
                all(not os.path.lexists(q/'.git') for q in (p,*p.parents)))
    require(not src.is_relative_to(ext) and not ext.is_relative_to(src)
            and not os.path.lexists(ext/'highseed.so'))
    return ({'input/'+k:read(src/k,h) for k,h in INPUT.items()} |
            {PICO+'/'+k:read(ext/'stack'/PICO/k,h) for k,h in INCLUDES.items()})


# Only the pinned output may cross stdout. Compiler messages stay inside the container.
WORKER = r"""
from pathlib import Path
from hashlib import sha256
import json, os, subprocess, sys
root = Path('/opt/forge-stock')
out = Path('/opt/out/highseed.so')
flags,pins,expected = json.loads(sys.argv[1])
if any(Path('/dev').glob('nvidia*')) or os.path.lexists(out) or os.getuid()==0:
    raise RuntimeError('isolated CPU compilation required')
tmp = '/opt/in'
for name, pin in pins.items():
    data = (root/name).read_bytes()
    if sha256(data).hexdigest()!=pin:
        raise RuntimeError('unexpected input')
    if name.startswith('input/'):
        (Path(tmp)/Path(name).name).write_bytes(data)
subprocess.run(flags+[tmp+'/rows.cu','-o',str(out)],stdout=subprocess.DEVNULL,
               stderr=subprocess.DEVNULL,check=True,timeout=360)
if out.is_symlink() or not out.is_file() or not 0<out.stat().st_size<=128<<20:
    raise RuntimeError('missing output')
blob = out.read_bytes()
digest = sha256(blob).hexdigest()
sys.stdout.buffer.write((digest+' '+str(len(blob))+'\n').encode())
if digest==expected:
    sys.stdout.buffer.write(blob)
"""


def command(stage):
    require(re.fullmatch(r'/[a-zA-Z0-9_/.-]+',str(stage)))
    pins = {'input/'+k:h for k,h in INPUT.items()} | {PICO+'/'+k:h for k,h in INCLUDES.items()}
    tmp = ['--tmpfs','/opt/in:rw,noexec,nosuid,nodev,size=4m,mode=1777']
    return ['run','--rm','--pull=never','--runtime=runc','--network=none','--read-only',
            '--name',NAME,'--platform=linux/arm64','--user',f'{os.getuid()}:{os.getgid()}',
            '--cap-drop=ALL','--security-opt=no-new-privileges','--log-driver=none',
            '--cpus=8','--pids-limit=1024','--memory=12g','--memory-swap=12g',
            '--tmpfs','/tmp:rw,exec,nosuid,nodev,size=2g,mode=1777',
            '--tmpfs','/opt/out:rw,noexec,nosuid,nodev,size=256m,mode=1777',
            *tmp,'--mount',f'type=bind,src={stage},dst=/opt/forge-stock,readonly',
            '-e','NVIDIA_VISIBLE_DEVICES=void','-e','HOME=/tmp','-e','TMPDIR=/tmp',
            '--entrypoint','python3',IMAGE,'-IBS','-c',WORKER,json.dumps([V2_FLAGS,pins,expected()])]


def parse(raw):
    line, sep, payload = raw.partition(b'\n')
    require(sep and re.fullmatch(rb'[0-9a-f]{64} [1-9][0-9]{0,8}',line))
    h,n = line.decode().split()
    require(int(n)<=LIMIT)
    if h==expected():
        require(len(payload)==int(n) and sha256(payload).hexdigest()==expected())
    else:
        require(not payload)
    return h,int(n),payload


def pair(call, stage):
    expected()
    actual = json.loads(call('image','inspect',IMAGE))
    image, = actual
    require(image['Id']==CONFIG and image['Os']=='linux' and image['Architecture']=='arm64'
            and not image['Config'].get('Volumes'))
    def clear():
        return not call('ps','-aq','--filter','name=^/'+NAME+'$').strip()
    results = []
    for _ in range(2):
        require(clear() and not call('ps','-q').strip())
        try:
            response = call(*command(stage), timeout=420)
        finally:
            for _ in range(20):
                if clear():
                    break
                time.sleep(.25)
            require(clear() and not call('ps','-q').strip())
        results.append(parse(response))
    a,b = results
    same = a==b
    samples = [{'sha256':h,'bytes':n} for h,n,_ in results]
    ok = same and a[0]==expected()
    return dict(mode='v2-rebuild',expected=expected(),samples=samples,
                decision=('reproduced-v2' if ok else 'stable-different' if same else 'inconsistent')), (a[2] if ok else None)


def export(ext, data):
    require(data and sha256(data).hexdigest()==expected())
    # Install with no overwrite only after the entire file has been verified.
    with NamedTemporaryFile(dir=ext) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
        require(sha256(Path(f.name).read_bytes()).hexdigest()==expected())
        os.link(f.name,ext/'highseed.so',follow_symlinks=False)


def build(src,ext):
    expected()
    require(sys.platform=='linux' and os.uname().machine=='aarch64' and os.getuid()!=0 and
            socket.gethostname()==os.environ.get('INKLING_APPROVED_HOST') and
            os.environ.get('INKLING_CPU_BUILD')=='1')
    lock = Path.home()/'.local/state/inkling-gb10/pi-exclusive.lock'
    st = lock.lstat()
    require(lock.resolve(strict=True)==lock and stat.S_ISREG(st.st_mode)
            and st.st_uid==os.getuid() and st.st_nlink==1)
    with lock.open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with TemporaryDirectory(dir=ext) as work:
            isolated(src,ext,Path(work))


def isolated(src,ext,work):
    config = work/'empty'
    config.mkdir()
    stage = work/'six'
    values = inputs(src,ext)
    for name, raw in values.items():
        dst = stage/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        with dst.open('xb') as file:
            file.write(raw)

    def call(*args,timeout=20):
        return subprocess.run(['/usr/bin/docker','--config',str(config),'--host',
                               'unix:///var/run/docker.sock',*args],check=True,
                              env={'PATH':'/usr/bin:/bin','HOME':str(config)},
                              capture_output=True,timeout=timeout).stdout

    report, data = pair(call,stage)
    require(inputs(src,ext)==values)
    if data is not None:
        export(ext,data)
    report['exported'] = data is not None
    print(json.dumps(report,sort_keys=True),flush=True)
    if not report['exported']:
        sys.exit('Refused unqualified binary. No library exported.')

if __name__=='__main__':
    a = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    a.add_argument('inputs',type=Path)
    a.add_argument('external',type=Path)
    a.add_argument('--build',action='store_true',help='v2 recipe, two pinned rebuilds only')
    opts = a.parse_args()
    try:
        require(sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode and
                sys.version_info>=(3,11) and __debug__)
        os.umask(0o077)
        expected()
        inputs(opts.inputs,opts.external)
        if opts.build:
            build(opts.inputs,opts.external)
        else:
            print('Six authenticated compiler inputs. No build attempted.')
    except Exception:
        sys.exit('Rejected build. Check isolation, pins, compiler and container retirement.')
