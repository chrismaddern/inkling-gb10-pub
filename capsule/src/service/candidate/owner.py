"""One private session inside one sealed arm. No default execution."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parent
if __name__=='__main__':
    sys.path.insert(0,str(ROOT))
    sys.modules['owner']=sys.modules[__name__]
ID=json.loads((ROOT/'identity.json').read_bytes())
COLD=ID['role']=='cold'
from gateway import admission,compare,need,serve,CANCEL,credit,generated
from bench import astra_footprint,astra_startup as health,astra_loop,paired,quiet,wise
from bench import four_witness as native,paired_window as win,effort
from bench import ranked_proof as proof,ranked_relay as relay,snapshot_receipt as warm
from bench.pair_trial import save,load
from bench.correction_pilot import mounts
from bench import binding
from research.prompt_snapshot import install as snap
if COLD:
    from bench import four_trial as core
else:
    from bench import joined_score_core as core,full_prefill,ranked_cuts,ranked_far,ordinary_far,ordinary_progress


def dry(recipe,source):
    raw=recipe.read_bytes()
    need(hashlib.sha256(raw).hexdigest()=='a08f976917249ebd4fdefd4be79af62f2cdeffe271226d4a7eba9d3ced336d10')
    if COLD:
        script=effort.render(native.inject(core.fo.render(raw,'cold',1)))
    else:
        core.operator.verify(source)
        a=SimpleNamespace(profile='sector16',source=source,cold_export=core.COLD)
        script=ranked_far.inject(snap.inject(effort.render(core.render(a,raw,native))))
    script=binding.inject(script)
    need(hashlib.sha256(script.encode()).hexdigest()==ID['script'])
    subprocess.run(['bash','-n','-s'],input=script.encode(),check=True,timeout=8)
    return script


def secure(a,info):
    need(os.getuid()!=0 and info['HostConfig']['NetworkMode']=='none'
         and not info['HostConfig']['PortBindings'] and info['Image']==core.IMAGE)
    cache=Path(os.environ['CACHE_ROOT'])
    writes={'/root/.triton':cache/'triton','/tmp/torchinductor_root':cache/'inductor',
            '/root/.cache':cache/'root_cache'}
    binding.bind(a.stack,binding.folder(ROOT),info)
    allow={ROOT,a.model,a.stack,binding.folder(ROOT)}|(set() if COLD else {a.source,a.head})
    for mount in info['Mounts']:
        p=Path(mount['Source'])
        dst=mount['Destination']
        need(mount['Type']=='bind' and dst!='/var/run/docker.sock' and p.resolve(strict=True)==p)
        if mount['RW']:
            need(writes.pop(dst)==p)
        else:
            need(p in allow or p.is_relative_to(a.stack))
            allow.discard(p)
        for hidden in [a.out,a.reference,a.config]:
            if hidden:
                need(not p.is_relative_to(hidden) and not hidden.is_relative_to(p))
    need(not writes and not allow)


def rows(folder):
    return native.window(native.read(folder/'before.jsonl'),native.read(folder/'after.jsonl'))


def execute(a,name,probe,ref):
    def collect(stem):
        health.probe()
        core.snapshot(name,a.out/(stem+'.log'))
        wise.call('docker','cp',name+':'+native.RECEIPT,str(a.out/(stem+'.jsonl')),timeout=150)
    current,info=wise.inspect('reference' if COLD else 'fixed')
    need(current==name)
    secure(a,info)
    binding.active((a.out/'service.startup.log').read_text(),binding.MODEL)
    collect('before')
    deadline=time.monotonic()+a.seconds
    def permit():
        n=probe()
        need(not CANCEL.is_set() and time.monotonic()<deadline)
        return n
    try:
        if COLD:
            relay.replay(name,permit,a.out/'http',a.reference/'http')
        else:
            serve(name,permit,a.out,a.requests,a.seconds)
    finally:
        collect('after')
    save(a.out/'measured.json',astra_footprint.sample(name))
    warm.exact(rows(a.out),ref,native)


def events(folder, *, cold):
    def parts(stem):
        data=(folder/(stem+'.log')).read_text()
        items=[s.split(snap.EVENT,1)[1] for s in data.splitlines() if snap.EVENT in s]
        need(len(items)==data.count(snap.EVENT))
        return items
    pre,post=parts('before'),parts('after')
    need(pre==post[:len(pre)] and parts('server')==post)
    if cold:
        need(not post)
    lines=post[len(pre):]
    return [json.loads(v) for v in lines],'\n'.join(snap.EVENT+v for v in lines)


def records(folder):
    root=folder/'http'
    return [r|dict(body=admission(r['path'],relay.body(root,r))) for r in relay.audit(root)]


def coverage(folder,pre,post,policy,n,strict):
    # Host only. The strict path uses the original reducers verbatim.
    interval=win.interval(pre,post)
    if strict:
        counts=core.active().audit(interval,policy,n)
        need(counts['peak_progressing_requests']==n==8 and counts['all_owner_steps']>0
             and counts['all_eight_steps']>0 and counts['unequal_eight']>0
             and counts['nonuniform_calls']>0 and counts['joint_batches']>=2)
        far=ranked_far.audit(folder,counts,True)
        need(far['eligible_chunks']>0 and far['global_calls']>=8)
    else:
        with patch.object(core.c,'audit',ordinary_progress.audit):
            counts=core.active().audit(interval,policy,n,require_full=False)
        far=ordinary_far.audit(folder,counts,True)
    from bench import score_input
    counts['dense_logprob_calls']=score_input.audit(interval,core.c.DRAIN,counts)
    return counts,far


def attest(a):
    folder=a.out
    ref=rows(a.reference) if COLD else None
    result=rows(folder)
    parity=warm.exact(result,ref,native)
    need(0<parity['requests']<=a.requests and parity['exact']==COLD)
    http=proof.archive(folder/'http',relay,result,a.reference/'http' if COLD else None)
    index=records(folder)
    need(len(index)<=a.requests and len(generated(index))==len(result))
    need(load(folder/'effort.json')=={effort.KEY:effort.VALUE})
    log=(folder/'server.log').read_text()
    start=(folder/'service.startup.log').read_text()
    need(binding.active(start,binding.MODEL)==binding.active(log,binding.MODEL))
    pre,post=core.lines(folder,'before'),core.lines(folder,'after')
    need(log.count(native.MARK+native.SOURCE)==start.count(native.MARK+native.SOURCE)==1
         and win.witnesses(post)==win.witnesses(log.splitlines()))
    policy,n=core.PROFILES[core.PROFILE]
    use=core.active()
    pools=use.admission(start,policy,n)
    need(pools==use.admission(log,policy,n))
    cuts,raw=events(folder, cold=COLD)
    more={}
    if COLD:
        need(not win.witnesses(post) and snap.MARK not in start+log)
        compare(ref,result,events(a.reference, cold=False)[0],records(a.reference),index)
    else:
        ranked_cuts.verify(start,pools)
        ranked_cuts.verify(log,pools)
        counts,far=coverage(folder,pre,post,policy,n,a.prove_four)
        full_prefill.reconcile(counts,[r['prompt'] for r in result])
        need(counts['prefill_rows']==parity['inputs'] and counts['useful']==parity['ids']-len(result))
        need(snap.admission(log)==snap.admission(start))
        warm.physical(cuts,counts)
        summary=warm.audited_cuts(raw,result)
        need(summary['cached_tokens']==sum(map(credit,generated(index))))
        if a.prove_four:
            need(summary['cached_tokens']>0 and max(r['busy'] for r in generated(index))==8)
        if ID['role']=='projected-far':
            from research.projected_snapshot.live import audit
            more['projected']=audit(folder,summary)
        more.update(snapshot=summary,cut_status=dict(Counter(e['status'] for e in cuts)),counts=counts,
                    static_far=far,coverage=dict(overlap=max(r['busy'] for r in generated(index)),peak=counts['peak_progressing_requests'],
                        all_four=counts['all_owner_steps'],all_eight=counts['all_eight_steps'],joint=counts.get('joint_batches',0),
                        unequal=counts['nonuniform_calls'],eligible=far['eligible_chunks'],
                        far_calls=far['global_calls'],restored=summary['cached_tokens']))
        pools['global_kv']=core.operator.demand.validate(log,'four',retired=True)
    permits=load(folder/'http/permits.json')
    safety=quiet.verify(folder,permits)
    mem=load(folder/'memory.json')
    need(mem['kib']['MemFree']>=2<<20 and mem['kib']['MemAvailable']>=12<<20 and mem['samples']>=2)
    if not COLD:
        more.update(core.certify(folder,pools,log,mem))
        from bench import four_quays as banks
        by=counts['by_owners']
        real=sum(int(k)*v['calls'] for k,v in by.items())
        solo=by.get('1',{}).get('calls',0)
        need(n==8 and pools['swa']==51584 and banks.ROWS==147584)
        more['capacity']=dict(slots=n,swa=pools['swa'],local_rows=banks.ROWS,full=pools['full'],
              local_bytes=3*banks.ROWS*4096,window_bytes=40*pools['swa']*4096,
              margins=more['joined_admission']['margins'],target_rows=counts['target_rows'],
              useful=counts['useful'],draft_queries_excluding_padding=8*(real+solo),
              recent_projection_calls=solo,logical_prefixes=counts['singleton_prefixes'])
        from research.controller_pass import runtime as controller
        more['controller_window'] = controller.audit(folder,counts)
    return dict(native=parity,identity=ID,source_pin=a.export_pin,config_sha=a.config_sha,
                reference=a.reference_pin,strict_candidate=a.prove_four,ranked=False,
                pools=pools,http=http,memory=mem,safety=safety,**more)


def inventory(root):
    h=hashlib.sha256()
    for p in sorted(root.rglob('*'),key=lambda p:p.relative_to(root).as_posix()):
        need(not p.is_symlink() and (p.is_dir() or p.is_file()))
        if p.is_file():
            rel=p.relative_to(root).as_posix()
            need('\n' not in rel and '\r' not in rel)
            with p.open('rb') as f:
                pin=hashlib.file_digest(f,'sha256').hexdigest()
            h.update(f'{pin}  {rel}\n'.encode())
    return h.hexdigest()


def assets(a):
    wise.rt.verify(a.stack,stock=True)
    if not COLD:
        core.operator.verify(a.source)
        core.operator.library(a.head)
    pins=inventory(a.model)+inventory(a.stack)
    need(hashlib.sha256(pins.encode()).hexdigest()=='f2966b286ccb9aa4daeed8fbc5f38c4536d351c21b57936a9cd18241b37eed2f')


def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(allow_abbrev=False)
    for name in ('model','stack','source','head','reference','out','config'):
        parser.add_argument('--'+name,type=Path)
    for name in ('config-sha','export-pin','reference-pin'):
        parser.add_argument('--'+name)
    for name in ('requests','seconds'):
        parser.add_argument('--'+name,type=int)
    for name in ('prove-four','check','render-only'):
        parser.add_argument('--'+name,action='store_true')
    a=parser.parse_args()
    a.profile=core.PROFILE
    need(__debug__ and sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode
         and ROOT==paired.ROOT and core.digest(a.config)==a.config_sha)
    core.seal(ROOT,a.export_pin)
    if a.check:
        need(paired.canonical(attest(a))==paired.canonical(load(a.out/'owner.json')))
        return
    mounts(a,[p for p in (None if a.render_only else a.reference,a.source,a.head,binding.folder(ROOT)) if p])
    need(COLD==bool(a.reference) and COLD==bool(a.reference_pin))
    script=dry(a.stack/'serve_1x.sh',a.source)
    if a.render_only:
        return
    need(socket.gethostname()==os.environ['INKLING_APPROVED_HOST'] and os.getuid()!=0 and
         os.environ.get('INKLING_GPU_WINDOW')=='1' and
         os.environ.get('INKLING_RANKED_SNAPSHOT')=='explicitly-approved')
    import inspect
    need(inspect.getsourcefile(wise.wait_ready)==str(ROOT.parent/'warm.py'))
    signal.signal(signal.SIGUSR1,lambda *_:CANCEL.set())
    lock=Path.home()/'.local/state/inkling-gb10/pi-exclusive.lock'
    need(lock.resolve(strict=True)==lock and lock.is_file())
    with lock.open('a') as held:
        fcntl.flock(held,fcntl.LOCK_EX|fcntl.LOCK_NB)
        epoch=int(time.time())
        health.probe()
        astra_loop.idle()
        need(quiet.sample()['free']>=70<<20)
        assets(a)
        binding.check(binding.folder(ROOT))
        image=wise.call('docker','image','inspect',core.device.IMAGE,'--format','{{.Id}}',
                        capture_output=True,timeout=10).stdout.decode().strip()
        need(image==core.IMAGE)
        need(quiet.sample()['free']>=70<<20)
        wise.preflight(a.model)
        need(not CANCEL.is_set() and quiet.sample()['free']>=70<<20)
        ref=rows(a.reference) if COLD else None
        if COLD:
            need(0<len(ref)==len(generated(records(a.reference)))<=a.requests)
        core.service(a,script,ref)
        core.seal(ROOT,a.export_pin)
        need(script==dry(a.stack/'serve_1x.sh',a.source))
        if not COLD:
            core.operator.verify(a.source)
            core.operator.library(a.head)
        wise.rt.verify(a.stack,stock=True)
        binding.check(binding.folder(ROOT))
        info=attest(a)
        health.probe()
        astra_loop.idle()
        journal=health.journal('--since','@'+str(epoch),'-n','2049')
        need(not CANCEL.is_set() and len(journal.splitlines())<=2048 and not health.WARN.search(journal))
        save(a.out/'owner.json',info)


if __name__=='__main__':
    main()
