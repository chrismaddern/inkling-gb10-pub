"""Source for the isolated FULL build only. No torch import on host."""
from contextlib import nullcontext
from functools import lru_cache
from hashlib import sha256
import json
import os
import re


FLAG = 'INKLING_FULL_FAR'
OLD = 'INKLING_GB10_TTFT_PREFILL'
OPT = '-e '+FLAG+'=1 '
ANCHOR = 'PYTHONPATH=/opt/inkling-bench python3 -m bench.braid_rows install && '
INSTALL = 'PYTHONPATH=/opt/inkling-bench python3 -B -m bench.ranked_far && '
FENCE = 'Installed extra FULL attention warmup v3 short'
WARM = 'FULL synthetic static-far FP32 O and LSE byte-equal 4097 4225, 1408 25984, 1024 1024, 4095 8191'
REAL = 'FULL far including short launch '
ATTN = 'INKLING_GB10_STATIC_FAR_PREFILL_LAUNCHED'
BUILD = 'INKLING_GB10_STATIC_FAR_BUILD_SELECTED'
SPLIT = 'BIASFLOW_STATIC_FAR_LOOP'
SMEM = 'BIASFLOW_192_SMEM '
SNAPSHOT = 'SNAPSHOT_CUT_V1 '
OUTPUT = {
    'srt/models/inkling_common/inkling2_attn.py':'163d3be761081836b4a075449f1c008a2cf527388f1a85bfed4980abc29c6516',
    'kernels/ops/attention/flash_attn/cute/interface.py':'d8226485c44a63596a8db20fedb7e8380a859bf9791366226799bdddf345602a',
    'kernels/ops/attention/fa4_sm120/_inkling_biasflow_scope.py':'7e23652249ae39d397ac5d37543fb595d7efccc90533617e1394b697f20d4750',
    'kernels/ops/attention/fa4_sm120/runtime.py':'4196ec76a2676ea6d8cb73e89271c2dff6276c7a803f0888e5445b0a38bdf93a',
    'kernels/ops/attention/fa4_sm120/_inkling_biasflow_fwd.py':'36c4d11461a3e0e91dfde0853e131e73053e2fe5f3154884de354a45f2059bc3',
}
_witness = 0


def need(cond):
    if not cond:
        raise ValueError('unexpected ranked static-far prefill or missing proof')


def inject(script):
    mark = '-e SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=1 '
    need(FLAG not in os.environ and OLD not in os.environ and OLD not in script
         and FLAG not in script and 'bench.ranked_far' not in script
         and script.count(ANCHOR)==script.count(mark)==script.count(' --network none ')==1
         and 'MAX_RUNNING_REQUESTS=8' in script and '--prefill-max-requests 1 ' in script
         and '--disable-radix-cache' in script and 'bench.four_quays install' in script
         and script.index(ANCHOR)<script.index('bench.four_quays install'))
    need(script.count('--schedule-policy fcfs --prefill-max-requests 1 ')==1
         and '--min-free-slots-delay' not in script)
    script=script.replace('--schedule-policy fcfs ', '--schedule-policy fcfs --min-free-slots-delay 1 ')
    return script.replace(ANCHOR,INSTALL+ANCHOR).replace(mark,OPT+mark)


def environment(info):
    cfg=info['Config']
    cmd=' '.join(cfg['Cmd'])
    need([v for v in cfg['Env'] if v.partition('=')[0] in (FLAG,OLD)]==[FLAG+'=1']
         and cmd.count(INSTALL+ANCHOR)==cmd.count('bench.ranked_far')==1
         and OLD not in cmd and FLAG not in cmd
         and cmd.count('--min-free-slots-delay')==1
         and cmd.count('--schedule-policy fcfs --min-free-slots-delay 1 --prefill-max-requests 1 ')==1
         and '--disable-radix-cache' in cmd and '--prefill-max-requests 1 ' in cmd
         and cmd.index(INSTALL)<cmd.index('bench.four_quays install'))


def launches(log):
    lines=[s.split(REAL,1)[1].strip() for s in log.splitlines() if REAL in s]
    need(log.count(REAL)==len(lines) and all(re.fullmatch('[1-9][0-9]{3,4}',s) for s in lines))
    out=list(map(int,lines))
    need(all(1024<=n<=12288 for n in out))
    return out


def admission(log):
    for key in (FENCE,ATTN,WARM):
        need(log.count(key)==1)
    need(BUILD in log and log.index(FENCE)<log.index(BUILD)<log.index(ATTN)<log.index(WARM))
    builds=log.count(BUILD)
    need(builds==log.count(SPLIT)==log.count(SMEM)==len(re.findall(SMEM+r'99328(?=\r?$)',log,re.M)))
    need(not launches(log[:log.index(WARM)]))
    return builds


def delta(tag,pre,post,final):
    def rows(t):
        return [s.split(tag,1)[1] for s in t.splitlines() if tag in s]
    a,b=rows(pre),rows(post)
    need(len(a)==pre.count(tag) and len(b)==post.count(tag)==final.count(tag)
         and b[:len(a)]==a and b==rows(final))
    return b[len(a):]


def measure(start,pre,post,final,counts,snapshot):
    before=admission(start)
    builds=admission(final)
    counts_by_time=[before,admission(pre),admission(post),builds]
    need(sorted(counts_by_time)==counts_by_time and counts_by_time[-2]==builds)
    actual=list(map(int,delta(REAL,pre,post,final)))
    offers=counts['full_offers']
    parts=delta(SNAPSHOT,pre,post,final)
    need(len(parts)==(len(offers) if snapshot else 0))
    expected=[]
    hits=0
    for j,offer in enumerate(offers):
        _,_,_,n,_,total,offset,captured=offer
        if snapshot:
            e=json.loads(parts[j])
            need((offset,n,total)==(e['start'],e['rows'],e['total'])
                 and e['status'] in ('hit','fill','pressure','budget','bypass'))
            if e['status']=='hit':
                hits+=1
                continue
        if 1024<=n<=12288:
            need(captured==0)
            expected.append(n)
    need(actual and actual==[n for n in expected for _ in range(8)] and len(offers)==counts['single_prefills'])
    # A second key is not a free win. It must be counted in the real elapsed time.
    return dict(short_calls=sum(n<4096 for n in actual),eligible_chunks=len(expected),rows=sum(expected),global_calls=len(actual),
                skipped_snapshot_chunks=hits,startup_builds=before,
                measured_builds=builds-counts_by_time[1],all_builds=builds)


def audit(folder,counts,snapshot):
    return measure(*((folder/(key+'.log')).read_text()
                     for key in ('service.startup','before','after','server')),counts,snapshot)


def launched(n):
    # Source is the scoped model call. The synthetic disjoint invocation uses
    # True; real calls carry their row count. A missing call fails retirement.
    global _witness
    if n is True:
        need(_witness==0)
        _witness=1
        return
    if type(n) is str:
        need(1<=_witness<=3 and n=='short'+str(_witness))
        _witness+=1
        return
    need(_witness==4 and type(n) is int and 1024<=n<=12288)
    print(REAL+str(n),flush=True)


@lru_cache(maxsize=1)
def prime():
    import torch
    from sglang.kernels.ops.attention.flash_attention_v4_sm120 import flash_attn_with_kvcache
    from sglang.kernels.ops.attention.fa4_sm120._inkling_biasflow_scope import target_extend
    need(os.environ.get(FLAG)=='1' and not torch.cuda.is_current_stream_capturing()
         and torch.cuda.device_count()==1 and 'GB10' in torch.cuda.get_device_name()
         and _witness==0)
    with torch.inference_mode():
        compare(torch,flash_attn_with_kvcache,target_extend)
        need(_witness==1)
        for ordinal in (1,2,3):
            compare(torch,flash_attn_with_kvcache,target_extend,fragment=ordinal)
    need(_witness==4)
    print(WARM,flush=True)
    from research.controller_pass import runtime as controller
    controller.prime()


def compare(t,flash,scope,*,fragment=False):
    # Original fd1cbfc raster probe ABI. Scratch only, no shared request tables.
    nq,nk,page=((4097,4225,128),(1408,25984,128),(1024,1024,128),(4095,8191,128))[int(fragment)]
    pages=(nk+page-1)//page
    rng=t.Generator(device='cuda').manual_seed(7419501)
    def rand(*shape):
        return t.randn(shape,device='cuda',dtype=t.bfloat16,generator=rng)
    q=rand(nq,24,128)
    k,v=rand(pages+int(nk%page==0),page,8,128),rand(pages+int(nk%page==0),page,8,128)
    bias=rand(nq,24,1024)
    table=t.randperm(pages,dtype=t.int32,device='cuda',generator=rng).view(1,-1)
    i=pages if nk%page==0 else int(table[0,-1].item())
    k[i,nk%page:].fill_(float('nan'))
    v[i,nk%page:].fill_(float('nan'))
    sizes=t.tensor([nk],device='cuda',dtype=t.int32)
    indptr=t.tensor([0,nq],device='cuda',dtype=t.int32)
    def run(ctx):
        buf=t.full(q.shape,float('nan'),device='cuda',dtype=t.float32)
        with ctx:
            out,lse=flash(q,k,v,page_table=table,cache_seqlens=sizes,
                          cu_seqlens_q=indptr,max_seqlen_q=nq,max_seqlen_k=nk,
                          causal=True,num_splits=1,pack_gqa=False,rel_bias=bias,
                          out=buf,return_softmax_lse=True)
        need(out.shape==q.shape and lse.shape==(24,nq) and
             all(x.dtype==t.float32 and t.isfinite(x).all().item() for x in (out,lse)))
        return out,lse
    stock=run(nullcontext())
    trial=run(scope('short'+str(fragment) if fragment else True))
    for a,b in zip(stock,trial,strict=True):
        need(a.data_ptr()!=b.data_ptr() and t.equal(a.view(t.int32),b.view(t.int32)))


def observe(model,interface):
    # The modified expressions only pass the original rows to the observer.
    old='with target_extend(True):'
    call='            compiled_fwd(*call_args)\n'
    need(model.count(old)==1 and interface.count(call)==1)
    model=model.replace(old,'with target_extend(tokens):')
    interface=interface.replace(call,call+'''            if static_far:
                from bench.ranked_far import launched
                launched(_inkling_biasflow_active.get())
''')
    return model,interface


def changes(prior,root):
    sources=prior.stage(root)
    mdl,api=root/prior.MODEL,root/prior.INTERFACE
    sources[mdl],sources[api]=observe(sources[mdl],sources[api])
    need(sha256(sources[mdl].encode()).hexdigest()=='b407f1759ace85be9c5f215fb003c259234e00fa179ac7245ff440e6ce367bce')
    need(sources[mdl].count('4096 <= tokens <= 12288')==1)
    sources[mdl]=sources[mdl].replace('4096 <= tokens <= 12288','1024 <= tokens <= 12288')
    need({p.relative_to(root).as_posix():sha256(v.encode()).hexdigest() for p,v in sources.items()}==OUTPUT)
    for path,src in sources.items():
        compile(src,str(path),'exec')
    return sources


def install():
    import sys
    from bench import ttft_biasflow as prior
    from bench.trace import ROOT
    need(len(sys.argv)==1 and os.environ.get(FLAG)=='1' and OLD not in os.environ
         and os.environ.get('INKLING_CONTINUOUS_POLICY')=='fixed16'
         and os.environ.get('INKLING_ATTN')=='prefill_swa'
         and os.environ.get('SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL')=='1')
    root=ROOT.parent
    sources=changes(prior,root)
    for path,src in sources.items():
        path.write_text(src)
    need(all(sha256((root/name).read_bytes()).hexdigest()==pin for name,pin in OUTPUT.items()))
    print(FENCE,flush=True)


if __name__=='__main__':
    install()
