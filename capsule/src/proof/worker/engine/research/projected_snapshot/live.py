"""Scoped BF16 DFlash prompt writes. No interaction with speculative steps."""
from dataclasses import dataclass
from hashlib import sha256
import json

WORKER='speculative/dflash_worker_v2.py'
PRIOR='df16b8c454c7413eaba53e56c5730c534ab6e5c71cc01e02d7c120675eb0fc29'
POST='939200f95dca21c626af961a0d442817b1ab7c027131f549a0a40424ea39b852'
INSTALLED='Verified projected prompt worker '+POST
EVENT='PROJECTED_PROMPT_V1 '
LABEL='BF16 prompt draft KV, explicit same-salt complete cuts, no generated state'
TEMP=128<<20
DEPTHS=(0,2,4)
WIDTH=2304


def need(test):
    if not test:
        raise ValueError('inconsistent projected prompt')


def patch(raw):
    need(sha256(raw).hexdigest()==PRIOR)
    # Only the dedicated prefill append. Preserve the original plan, resolution
    # of both address spaces, post-append bonus handling and all decode paths.
    old='            self._append_target_hidden_to_draft_kv_by_loc(\n                target_hidden=logits_output.hidden_states,'
    new=('            from research.projected_snapshot import live as projected\n'
         '            projected.append(self, batch, iteration_ids,\n'
         '                target_hidden=logits_output.hidden_states,')
    need(raw.count(old.encode())==1)
    result=raw.replace(old.encode(),new.encode())
    need(sha256(result).hexdigest()==POST)
    compile(result,WORKER,'exec')
    return result


def install(root):
    path=root/WORKER
    need(not path.is_symlink() and path.is_file())
    path.write_bytes(patch(path.read_bytes()))
    need(sha256(path.read_bytes()).hexdigest()==POST)
    print(INSTALLED,flush=True)


def reserve(upper,n):
    # The last packed channel owns the exact BF16 final hidden too.
    return upper(n)+n*(5*4096-2*WIDTH)


def debit(upper,n,hit):
    # Recheck all original VMM, free-memory and pressure thresholds plus
    # output scratch even for hits. Retain the parent's 1 GiB cushion as well.
    return (0 if hit else reserve(upper,n))+5*WIDTH*2*n+TEMP


def nbytes(tensors):
    n=0
    seen=set()
    for x in tensors:
        store=x.untyped_storage()
        need(x.is_contiguous() and store.data_ptr() not in seen and
             store.nbytes()==x.element_size()*x.numel())
        seen.add(store.data_ptr())
        n+=store.nbytes()
    return n


@dataclass(frozen=True)
class Saved:
    ids:tuple
    tensors:tuple
    size:int
    draft:tuple
    identity:tuple


def freeze(t,cache,ids,pairs,outputs):
    # The parent checked the two exact BF16 shapes. Test signed zeros and
    # NaN payloads as raw bits. Never retain the borrowed capture buffer.
    hidden,aux=outputs
    need(t.equal(hidden.view(t.int16),aux[:,-WIDTH:].view(t.int16)))
    data=tuple(buf.index_select(0,idx) for buf,idx in pairs)
    packed=aux.contiguous().clone()
    size=nbytes((*data,packed))
    need(size<=cache.upper(len(ids))-2*WIDTH*len(ids))
    # Parent restore() clones both, so the view never escapes.
    return cache.Part(ids,(*data,packed[:,-WIDTH:],packed),size)


def begin(t,tx,fb,part,hit):
    need(not hasattr(tx,'projection'))
    tx.projection=(part,hit,fb.iteration_ids,tx.req.kv.req_pool_idx,
                   t.cuda.current_stream().cuda_stream)
    tx.size=part.size-int(hit)*5*4096*tx.count
    tx.completed=False


def locations(t,tx,worker,batch,plan,kw):
    part,hit,bound,owner,stream=tx.projection
    n=tx.count
    hidden=kw['target_hidden']
    pos=kw['positions']
    full=kw['cache_loc']
    local=kw['local_rows']
    need(set(kw)=={'target_hidden','positions','cache_loc','local_rows','extend_lens','swa_cache_loc'}
         and kw['swa_cache_loc'] is None and bound is plan and plan is not None
         and not tx.completed and tx.called and tx.status==('hit' if hit else 'fill')
         and tx.salt and tx.req.cache_salt==tx.salt==tx.req._user_cache_salt
         and not tx.req.output_ids and not tx.req.retracted_stain
         and batch.forward_mode.name=='EXTEND' and len(batch.reqs)==1 and batch.reqs[0] is tx.req
         and tx.req.kv.req_pool_idx==owner and 1<=owner<8
         and batch.prefix_lens==[tx.start] and batch.extend_lens==[n]
         and tx.ids==part.ids==tuple(tx.req.origin_input_ids[tx.start:tx.start+n])
         and 0<n<=12288 and tx.start+n<=tx.total==len(tx.req.origin_input_ids)
         and not t.cuda.is_current_stream_capturing() and stream==t.cuda.current_stream().cuda_stream
         and worker.lilicorr is None and not worker._use_fused_kv_materialize
         and worker.draft_kv_ring is None and not worker.use_compact_draft_cache)
    device=part.tensors[-1].device
    need(hidden.shape==(n,9216) and hidden.device==device and hidden.dtype==t.bfloat16
         and kw['extend_lens'].tolist()==[n] and batch.req_pool_indices.tolist()==[owner])
    # Use exactly the current call's write IDs. Never assume the private draft's
    # virtual slots coincide with the target's translated physical locations.
    native=worker._draft_write_ids(plan)
    need(native is not None and all(x.device==device and x.shape==(n,) and
             x.dtype in (t.int32,t.int64) for x in (pos,full,local,native)))
    need(full.data_ptr()==native.data_ptr() or t.equal(full,native))
    positions,global_ids,local_ids=t.stack((pos,full,local)).tolist()
    need(positions==list(range(tx.start,tx.start+n))
         and len(set(global_ids))==n and 128<=min(global_ids) and max(global_ids)<1081472
         and local_ids==[128+owner*16384+p%16384 for p in positions])
    return full.long(),local.long()


def buffers(t,worker,full,local):
    pool=worker.draft_model_runner.token_to_kv_pool
    need(pool._quays and len(worker.draft_model.layers)==len(pool.k_buffer)==len(pool.v_buffer)==5)
    seen=set()
    for i,layer in enumerate(worker.draft_model.layers):
        a=layer.self_attn.attn
        compact=i in DEPTHS
        need(a.layer_id==i and hasattr(a,'_quays')==compact and
             (not compact or a._quays is worker._quays))
        for buf in (pool.k_buffer[i],pool.v_buffer[i]):
            need(buf.device==full.device and buf.dtype==t.bfloat16 and buf.is_contiguous()
                 and buf.shape==((131200 if compact else 1081472),8,128)
                 and buf.data_ptr() not in seen)
            seen.add(buf.data_ptr())
            yield buf,local if compact else full


def append(worker,batch,plan,**kw):
    import torch as t
    from research.prompt_snapshot import cache as c
    tx=c._turn.get()
    original=worker._append_target_hidden_to_draft_kv_by_loc
    if tx is None or not hasattr(tx,'projection'):
        return original(**kw)
    full,local=locations(t,tx,worker,batch,plan,kw)
    pairs=tuple(buffers(t,worker,full,local))
    identity=(id(worker),*(x.data_ptr() for x,_ in pairs))
    part,hit,*_=tx.projection
    extra=5*4096*tx.count
    if hit:
        need(part.identity==identity and len(part.draft)==10 and nbytes(part.draft)==extra
             and all(value.device==full.device and value.dtype==t.bfloat16
                     and value.shape==(tx.count,8,128) for value in part.draft))
        with t.inference_mode():
            for (buf,idx),value in zip(pairs,part.draft,strict=True):
                buf.index_copy_(0,idx,value)
    else:
        # Execute the original prefill operation exactly once, including K-norm,
        # rotation, any storage transformations and all ten destination writes.
        original(**kw)
        draft=tuple(buf.index_select(0,idx) for buf,idx in pairs)
        need(nbytes(draft)==extra)
        part=Saved(part.ids,part.tensors,part.size+extra,draft,identity)
    need(part.size==tx.size+extra and part.size<=reserve(c.upper,tx.count))
    c._cache.advance(part,tx.total,hit)
    tx.completed=True


def finish(tx,total):
    if tx.status not in ('fill','hit'):
        need(not hasattr(tx,'projection'))
        return
    need(tx.completed)
    print(EVENT+json.dumps(dict(request=tx.rid,start=tx.start,rows=tx.count,
          status=tx.status,draft=5*4096*tx.count,retained=total),separators=(',',':')),flush=True)


def records(log,tag):
    rows=[json.loads(line.split(tag,1)[1]) for line in log.splitlines() if tag in line]
    need(log.count(tag)==len(rows))
    return rows


def verify(cuts,rows,summary):
    # Independent of the inherited target-only receipt replay. In particular,
    # a hit can still have a future suffix resident until the current prompt
    # ends or diverges. Charge the entire resident list at every cut.
    from research.prompt_snapshot.cache import LIMIT,upper
    pos=used=peak=0
    resident=[]
    salt=active=None
    fills=hits=0
    for cut in cuts:
        status=cut['status']
        if status not in ('hit','fill'):
            need(status in ('pressure','budget','bypass') and cut['bytes']==0)
            resident=[]
            salt=active=None
            continue
        req,start,n,key=(cut[k] for k in ('request','start','rows','salt'))
        if not start:
            if salt!=key or active is not None:
                resident=[]
            salt,active,pos=key,req,0
        need(active==req and salt==key and key and used<len(rows))
        row=rows[used]
        used+=1
        extra=n*5*4096
        cost=cut['bytes']+extra
        # 48 visits, length-three histories and two 1024 + two 2304 streams.
        conv=48*3*(2*1024+2*2304)
        state=cost-extra-4096*(8*n+40*min(1152,n))-2*9216*n
        need(2*conv<=state<=4*conv and cost<=reserve(upper,n))
        atom=(n,cut['part'],cost)
        if status=='hit':
            need(pos<len(resident) and resident[pos]==atom)
            hits+=n
        else:
            resident[pos:]=[atom]
            fills+=n
        pos+=1
        if start+n==cut['total']:
            del resident[pos:]
            active=None
        current=sum(x[2] for x in resident)
        expected=dict(request=req,start=start,rows=n,status=status,draft=extra,retained=current)
        need(current<=LIMIT and row==expected
             and all(type(row[k]) is int for k in ('start','rows','draft','retained')))
        peak=max(peak,current)
    need(used==len(rows) and hits==summary['cached_tokens'] and len(cuts)==summary['cuts'])
    return dict(peak_bytes=peak,draft_kv_bytes_restored=hits*5*4096,
                saved_rows=fills,restored_rows=hits,completed=used,worker=POST)


def audit(folder,summary):
    from research.prompt_snapshot.cache import EVENT as cut
    logs=[(folder/(key+'.log')).read_text() for key in ('service.startup','before','after','server')]
    need(all(log.count(INSTALLED)==1 for log in logs))
    def delta(tag):
        a,b,c,d=[records(log,tag) for log in logs]
        need(a==b[:len(a)] and b==c[:len(b)] and c==d)
        if tag==EVENT:
            need(not b)
        return c[len(b):]
    return verify(delta(cut),delta(EVENT),summary)
