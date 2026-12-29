"""Bounded private owner kit. No external listeners, scorer, or defaults."""
import argparse
from hashlib import sha256,file_digest
import json
import os
from pathlib import Path
import pwd
import re
import signal
import socket
import stat
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
PIN=re.compile('[a-f0-9]{64}')


def need(ok):
    if not ok:
        raise ValueError('private operator check failed')


def plain(path,folder=False):
    s=path.lstat()
    need(path.resolve(strict=True)==path and s.st_uid==os.getuid()
         and not s.st_mode&0o077 and
         (stat.S_ISDIR(s.st_mode) if folder else stat.S_ISREG(s.st_mode) and s.st_nlink==1))


def digest(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def manifest(folder,*,receipt=False):
    plain(folder,True)
    data=[]
    dirs=set()
    wanted=set()
    for p in sorted(folder.rglob('*'),key=lambda p:p.relative_to(folder).as_posix()):
        rel=p.relative_to(folder)
        need(re.fullmatch('[a-zA-Z0-9_./-]+',str(rel)))
        if p.is_dir():
            plain(p,True)
            dirs.add(rel)
        elif receipt:
            # docker cp may preserve 0644. Evidence is under an owner-only root.
            s=p.lstat()
            need(p.resolve(strict=True)==p and s.st_uid==os.getuid() and stat.S_ISREG(s.st_mode)
                 and s.st_nlink==1 and not s.st_mode&0o022)
        else:
            plain(p)
        if p.is_dir() or (not receipt and str(rel)=='SHA256SUMS'):
            continue
        wanted.update(r for r in rel.parents if r!=Path('.'))
        data.append(f'{digest(p)}  {rel}\n')
    need(dirs==wanted)
    return ''.join(data).encode()


def check_tree(root,pin):
    need(PIN.fullmatch(pin))
    data=manifest(root)
    need(sha256(data).hexdigest()==pin and (root/'SHA256SUMS').read_bytes()==data)
    arms={}
    for name in ('candidate','cold'):
        f=root/name
        raw=manifest(f)
        need((f/'SHA256SUMS').read_bytes()==raw)
        role=json.loads((f/'identity.json').read_bytes())['role']
        need(role in (('far','projected-far') if name=='candidate' else ('cold',)))
        arms[name]=sha256(raw).hexdigest()
    return arms


def unique(items):
    need(len(dict(items))==len(items))
    return dict(items)


def settings(path):
    plain(path)
    need(path.stat().st_size<=8192)
    data=json.loads(path.read_bytes(),object_pairs_hook=unique)
    need(set(data)=={'stack','model','source','head','requests','seconds','root','host'})
    need(type(data['host']) is str and re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9.-]{0,252}',data['host']))
    for k,bound in [('requests',1024),('seconds',7200)]:
        need(type(data[k]) is int and 1<=data[k]<=bound)
    paths=[path,ROOT]
    for k in ('root','model','stack','source','head'):
        v=data[k]
        p=Path(v)
        need(str(p)==v and re.fullmatch('/[a-zA-Z0-9_./-]+',v)
             and p.resolve(strict=True)==p and
             (p.is_file() if k in ('source','head') else p.is_dir()))
        need(all(not p.is_relative_to(q) and not q.is_relative_to(p) for q in paths))
        paths.append(p)
    plain(Path(data['root']),True)
    return data


def child(command,cwd,env,log):
    # Keep orchestration alive through the original service's finalizer.
    stopped=[]
    def request_stop(*_):
        stopped.append(True)
    signals=[signal.SIGINT,signal.SIGTERM,signal.SIGHUP]
    previous={s:signal.signal(s,request_stop) for s in signals}
    try:
        with log.open('xb') as stream, subprocess.Popen(command,cwd=cwd,env=env,stdin=subprocess.DEVNULL,
                stdout=stream,stderr=subprocess.STDOUT,start_new_session=True) as proc:
            while proc.poll() is None:
                if stopped:
                    proc.send_signal(signal.SIGUSR1)
                    stopped.clear()
                try:
                    proc.wait(timeout=.25)
                except subprocess.TimeoutExpired:
                    pass
            need(proc.returncode==0)
    finally:
        for s,h in previous.items():
            signal.signal(s,h)


def main():
    need(__debug__ and sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode)
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('action',choices=['inspect','render','serve','replay','check'])
    parser.add_argument('--seal',required=True)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--prove-four',action='store_true')
    parser.add_argument('--reference-pin')
    parser.add_argument('--cold-pin')
    a=parser.parse_args()
    pins=check_tree(ROOT,a.seal)
    if a.action=='inspect':
        need(not any([a.config,a.prove_four,a.reference_pin,a.cold_pin]))
        print(json.dumps(pins,sort_keys=True))
        return
    need(bool(a.reference_pin)==(a.action in ('replay','check')) and
         bool(a.cold_pin)==(a.action=='check'))
    opts=settings(a.config)
    original=digest(a.config)
    need(not a.prove_four or opts['requests']>=4)
    home=Path(pwd.getpwuid(os.getuid()).pw_dir)
    base=Path(opts['root'])
    env=dict(PATH='/usr/bin:/bin',HOME=str(home),LC_ALL='C.UTF-8')
    def args(arm):
        v=['--model',opts['model'],'--stack',opts['stack'],'--export-pin',pins[arm],
           '--out',str(base/arm),'--config',str(a.config),'--config-sha',original,
           '--requests',str(opts['requests']),'--seconds',str(opts['seconds'])]
        if arm=='candidate':
            v+=['--source',opts['source'],'--head',opts['head']]
        else:
            v+=['--reference',str(base/'candidate'),'--reference-pin',a.reference_pin or '0'*64]
        return v+(['--prove-four'] if a.prove_four else [])
    def same():
        need(original==digest(a.config) and settings(a.config)==opts and check_tree(ROOT,a.seal)==pins)
    def offline(arm,mode):
        cmd=[sys.executable,'-IBS',str(ROOT/arm/'owner.py'),*args(arm),mode]
        subprocess.run(cmd,cwd=ROOT/arm,env=env,check=True,timeout=90,
                       stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    def evidence(arm):
        return sha256(manifest(base/arm,receipt=True)).hexdigest()
    def stamp(arm):
        return json.dumps(dict(package=a.seal,arm=arm,source=pins[arm],config=original,
                          verified_after_retirement=True,strict=a.prove_four,ranked=False),
                          sort_keys=True).encode()
    def verify(arm,pin):
        need(PIN.fullmatch(pin) and evidence(arm)==pin)
        need((base/arm/'complete.json').read_bytes()==stamp(arm))
        offline(arm,'--check')
        same()
        need(evidence(arm)==pin)
    if a.action=='render':
        offline('candidate','--render-only')
        offline('cold','--render-only')
        same()
        print('Both original engine scripts authenticated. No service or binary validation.')
        return
    if a.reference_pin:
        verify('candidate',a.reference_pin)
    if a.action=='check':
        verify('cold',a.cold_pin)
        need(evidence('candidate')==a.reference_pin)
        print('Exact private pair rechecked. No ranking or promotion.')
        return
    need(os.getuid()!=0 and socket.gethostname()==opts['host']==os.environ['INKLING_APPROVED_HOST'])
    for k,v in [('INKLING_GPU_WINDOW','1'),('INKLING_RANKED_SNAPSHOT','explicitly-approved')]:
        need(os.environ.get(k)==v)
        env[k]=v
    arm='candidate' if a.action=='serve' else 'cold'
    if arm=='candidate':
        need(not list(base.iterdir()))
    need(sys.platform=='linux' and os.uname().machine=='aarch64')
    env.update(INKLING_APPROVED_HOST=opts['host'],INKLING_TARGET_ASSETS=opts['model'])
    cache=base/(arm+'-compile')
    cache.mkdir(mode=0o700)
    env['CACHE_ROOT']=str(cache)
    lock=home/'.local/state/inkling-gb10/pi-exclusive.lock'
    need(lock.resolve(strict=True)==lock and lock.is_file() and lock.stat().st_uid==os.getuid())
    warm=[sys.executable,'-IBS',str(ROOT/'warm.py')]
    token=subprocess.run([*warm,'--snapshot',opts['model']],cwd=ROOT/arm,env=env,timeout=480,
                         check=True,capture_output=True,stdin=subprocess.DEVNULL).stdout.decode().strip()
    need(PIN.fullmatch(token))
    same()
    child([*warm,'owner',token,*args(arm)],ROOT/arm,env,base/(arm+'.log'))
    same()
    if a.reference_pin:
        need(evidence('candidate')==a.reference_pin)
    offline(arm,'--check')
    same()
    with (base/arm/'complete.json').open('xb') as marker:
        marker.write(stamp(arm))
    pin=evidence(arm)
    verify(arm,pin)
    print(arm+' '+pin)


if __name__=='__main__':
    try:
        main()
    except Exception:
        sys.exit('No proof issued. Check private logs and confirm retirement before another run.')
