import hashlib, json, os, subprocess, threading, time
from pathlib import Path
from bench import astra_footprint as footprint,astra_loop,astra_startup as health,continuous as c
from bench import device, four_owner as fo, paired, paired_window as win, quiet, wise
from bench.pair_trial import save, load, Memory
from bench.qualify_queue import IDLE_CHECK
IMAGE='sha256:562da78087e2b2cdd20e57c8129f716f312e404481d5f961564d5b9bbe3f93ec'
PROFILES={'cold':('cold',1),'pair':('fixed16',2),'four':('fixed4',4),'eight':('fixed16',4)}
TARGET='b85c3cfa615fc413cc9af3379f491b963f3b586a'
from bench import joined_head as operator, four_head as control
from research.four_joined_gate import runtime as jg, graphs
BASE='2451032dfb91c4291020d234daa25aa34ec149c4c641f6d001f312e54df6b5a6'
BURST='85ac8190a37594c04f60d4d26723a5cddac5cd820540d7e7892ecdbcc518ce8c'
COLD='9a61b4b711415cd956f8769ea3c94c17db6924f1433d27093fd7ad8cdadb61b3'
if jg.SELECTED!='867508b5e0ae4d17abb7d67158f918d6d5f8d5bdd392b2cec5c8ad8337498681' or fo.CONTEXT!=1048576:
    raise ValueError('expected 1M hinted Joined')
PROFILES['sector16']=('fixed16',8)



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
    from bench import binding
    env=os.environ|dict(TRAINED_DIR=str(binding.folder(paired.ROOT)),NARROW_SOURCE=str(a.source),HEAD_SOURCE=str(a.head),MODEL_DIR=str(a.model),STACK_ROOT=str(a.stack),DRAFT_MODEL_DIR=str(a.stack),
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
        log=(out/'service.startup.log').read_text()
        from research.prompt_snapshot import install as snap
        snap.admission(log)
        from bench import ranked_far
        ranked_far.admission(log)
        pools=active().admission(log,policy,slots)
        from bench import ranked_cuts
        ranked_cuts.verify(log,pools)
        save(out/'joined.reserve.json',reservation(pools,log,system()))
        return health.probe()
    try:
        wise.call('bash','-s','--','start',cwd=a.stack,input=script.encode(),env=env,timeout=40)
        if wise.check_container(name,arm,a.model,opts)!=IMAGE:
            raise ValueError('wrong pinned image')
        _,info=wise.inspect(arm)
        from bench import ranked_client
        ranked_client.secure(a,info)
        from research.prompt_snapshot import install as snap
        snap.environment(info)
        from bench import effort
        from bench import ranked_far
        ranked_far.environment(info)
        save(out/'effort.json',effort.observed(info))
        cfg=' '.join(info['Config']['Cmd'])
        if (cfg.count('--prefill-max-requests')!=int(not cold)
                or cfg.count('--prefill-max-requests 1 ')!=int(not cold)):
            raise ValueError('unexpected prefill configuration')
        operator.environment(info,a.source,a.head)
        from bench import four_witness as native
        if sum(p.count(native.INSTALL) for p in info["Config"]["Cmd"])!=1:
            raise ValueError("unverified receipt launcher")
        live=dict(s.split('=',1) for s in info['Config']['Env'])
        if (live.get('SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL')!='1' or
                live.get('INKLING_CONTINUOUS_POLICY')!=(None if cold else policy) or
                live.get('SGLANG_RAGGED_VERIFY_MODE')!='compact'):
            raise ValueError('wrong verifier dispatcher or policy')
        health.guarded(wise.wait_ready,after)(name,start,480,out/'service.startup.log')
        save(out/'loaded.json',footprint.sample(name))
        probe=quiet.check(out)
        if m.low['MemFree']<2<<20 or m.low['MemAvailable']<12<<20:
            raise ValueError('load floor')
        from bench.joined_score import execute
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

PROFILE='sector16'

def active():
    return operator

def system():
    return {s.split(':')[0]:int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines()
            if s.startswith(('MemFree:','MemAvailable:'))}

def reservation(pools,startup,mem):
    initial=operator.demand.validate(startup,'four',retired=False)
    return graphs.reserve(fo.CONTEXT,pools['headroom'],initial,mem)

def certify(folder,pools,log,memory):
    start=(folder/'service.startup.log').read_text()
    a=load(folder/'joined.reserve.json')
    if (log.count(jg.MARK)!=len(graphs.SHAPES)+4
            or memory['kib']['MemAvailable']<12<<20
            or a!=reservation(pools,start,a['system'])
            or a['initial']['granularity']!=pools['global_kv']['granularity']
            or operator.scales(start)!=operator.scales(log)):
        raise ValueError('changed reserve, scales or pressure')
    return dict(parent_export=BASE,joined_burst=BURST,joined_admission=a,
                head_sha=operator.LIBRARY,operator_source=operator.base.SOURCE,
                scales=operator.scales(log))

def render(a,recipe,native):
    if (a.profile!=PROFILE or PROFILE!=operator.base.MODE or a.cold_export!=COLD
            or jg.FLAG in os.environ or 'INKLING_ZERO_WATCH' in os.environ):
        raise ValueError('wrong profile, cold or flags')
    jg.generate(a.source.read_bytes())
    spec=PROFILES[PROFILE]
    script=native.inject(operator.render(recipe,*spec))
    baseline=native.inject(control.render(recipe,*spec))
    flag=f'-e {jg.FLAG}=1 '
    if (script.count(flag)!=1 or script.count(native.INSTALL)!=1
            or script.count(operator.base.INSTALL)!=1 or 'bench.narrow_panel' in script
            or script.replace(flag,'').replace(operator.base.INSTALL,control.base.INSTALL)!=baseline):
        raise ValueError('more than one intervention')
    return script
