import hashlib, json, os, subprocess, threading, time
from pathlib import Path
from bench import astra_footprint as footprint,astra_loop,astra_startup as health,continuous as c
from bench import device, four_owner as fo, paired, paired_window as win, quiet, wise
from bench.pair_trial import save, load, Memory
from bench.qualify_queue import IDLE_CHECK
IMAGE='sha256:562da78087e2b2cdd20e57c8129f716f312e404481d5f961564d5b9bbe3f93ec'
PROFILES={'cold':('cold',1),'pair':('fixed8',2),'four':('fixed4',4),'eight':('fixed8',4)}
TARGET='b85c3cfa615fc413cc9af3379f491b963f3b586a'



def digest(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError('not an ordinary file')
    return hashlib.sha256(path.read_bytes()).hexdigest()

def seal(root,pin):
    path=root/'SHA256SUMS'
    if digest(path)!=pin:
        raise ValueError('export inventory changed')
    data=[]
    for p in sorted(root.rglob('*'),key=lambda f:f.relative_to(root).as_posix()):
        if p.is_symlink():
            raise ValueError('symlink in source')
        if p!=path and not p.is_dir():
            data.append(f'{digest(p)}  {p.relative_to(root)}\n')
    if ''.join(data).encode()!=path.read_bytes() or wise.TARGET_REVISION!=TARGET:
        raise ValueError('not the pinned sources or target')

def lines(folder,key):
    return (folder/(key+'.log')).read_text().splitlines()

def snapshot(name,path):
    wise.call('docker','exec','-e',f'PYTHONPATH={device.CLIENT}',name,'python3','-B','-c',
              IDLE_CHECK,timeout=15)
    with path.open('xb') as fp:
        wise.call('docker','logs','--timestamps',name,stdout=fp,stderr=subprocess.STDOUT,timeout=15)
    marks=win.witnesses(path.read_text().splitlines())
    if marks and c.DRAIN not in marks[-1]:
        raise ValueError('incomplete interval')

def service(a,script,ref):
    policy,slots=PROFILES[a.profile]
    out=a.out
    cold=policy=='cold'
    arm='reference' if cold else 'fixed'
    name='inkling-gb10-lab-'+arm
    opts=dict(disable_sam=True,moe_tile=None,row_attention=False,compact_attention=not cold)
    env=os.environ|dict(MODEL_DIR=str(a.model),STACK_ROOT=str(a.stack),DRAFT_MODEL_DIR=str(a.stack),
            INKLING_BENCH_ROOT=str(paired.ROOT),CONTEXT_LENGTH=str(fo.CONTEXT),
            MAX_RUNNING_REQUESTS=str(slots),CUDA_GRAPH_MAX_BS=str(slots),CUDA_GRAPH_MAX_BS_PREFILL='128',
            CHUNKED_PREFILL_SIZE='12288',MAX_PREFILL_TOKENS='12288',MEM_FRACTION_STATIC='0.82',
            DRAFT_HOT_VOCAB_N='49152')
    astra_loop.idle()
    health.probe()
    out.mkdir(mode=0o700)
    save(out/'idle.json',footprint.sample())
    m=Memory()
    watch=threading.Thread(target=m.watch,daemon=True)
    watch.start()
    start=time.monotonic_ns()
    def after():
        from bench import four_witness as native
        if (out/'service.startup.log').read_text().count(native.MARK+native.SOURCE)!=1:
            raise ValueError('missing native observer')
        active().admission((out/'service.startup.log').read_text(),policy,slots)
        return health.probe()
    try:
        wise.call('bash','-s','--','start',cwd=a.stack,input=script.encode(),env=env,timeout=40)
        if wise.check_container(name,arm,a.model,opts)!=IMAGE:
            raise ValueError('wrong pinned image')
        _,info=wise.inspect(arm)
        from bench import ranked_client
        ranked_client.secure(a,info)
        from research.prompt_snapshot import install as snap
        if (any(v.startswith(snap.FLAG+'=') for v in info['Config']['Env']) or
                snap.INSTALL in ' '.join(info['Config']['Cmd'])):
            raise ValueError('unexpected snapshot in greedy control')
        from bench import effort
        save(out/'effort.json',effort.observed(info))
        from bench import four_witness as native
        if sum(p.count(native.INSTALL) for p in info["Config"]["Cmd"])!=1:
            raise ValueError("unverified receipt launcher")
        live=dict(s.split('=',1) for s in info['Config']['Env'])
        if (live.get('SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL')!='1' or
                live.get('INKLING_CONTINUOUS_POLICY')!=(None if cold else policy) or
                (live.get('SGLANG_RAGGED_VERIFY_MODE')=='compact')!=(policy in c.COMPACT)):
            raise ValueError('wrong verifier dispatcher or policy')
        health.guarded(wise.wait_ready,after)(name,start,480,out/'service.startup.log')
        save(out/'loaded.json',footprint.sample(name))
        probe=quiet.check(out)
        if m.low['MemFree']<2<<20:
            raise ValueError('load floor')
        from bench.four_score import execute
        execute(a,name,probe,ref)
    finally:
        try:
            if wise.call('docker','ps','-aq','--filter','name=^/'+name+'$',capture_output=True,
                         timeout=10).stdout.strip():
                wise.retire(arm,out/'server.log')
        finally:
            m.stop.set()
            watch.join(3)
            save(out/'memory.json',m.result())
    astra_loop.idle()
    health.probe()
    save(out/'retired.json',footprint.sample())

PROFILE='cold'

def active():
    return fo
