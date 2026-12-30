"""A bounded, per-request extension to the frozen DFlash vocabulary."""
from hashlib import sha256
import json
import os
from pathlib import Path

N, H, ACTIVE, LANES = 200058, 2304, 256, 16
HOT = '32bbb9a854451827e7633b19d0bb534e697fbd6c8ee6e76dae412d2dda464a4d'
READY = 'Recent draft vocabulary bound '+HOT
CAPTURE = 'Recent draft vocabulary captured '
_state = None


def check(log, sizes):
    if (log.count(READY)!=1 or log.count(CAPTURE)!=len(sizes)
            or any(log.count(f"{CAPTURE}{n}\n")!=1 for n in sizes)):
        raise ValueError("incomplete lexical witnesses")


def bind(t, device):
    global _state
    raw = Path(os.environ['INKLING2_DRAFT_HOT_VOCAB_PATH']).read_bytes()
    if (_state is not None or t.cuda.is_current_stream_capturing() or sha256(raw).hexdigest()!=HOT
            or os.environ['INKLING2_DRAFT_HOT_VOCAB_N']!='49152'):
        raise ValueError('unexpected vocabulary or late initialization')
    hot = set(json.loads(raw)[:49152])
    if len(hot)!=49152 or not 0<=min(hot)<=max(hot)<N:
        raise ValueError('wrong stock word list')
    table = t.arange(N+1,dtype=t.long)
    table[list(hot)] = N
    _state = Recent(t,device,table)
    print(READY,flush=True)


class Recent:
    def __init__(self,t,device,table):
        self.t = t
        self.table = table.to(device)
        self.bank = t.full((9,ACTIVE+LANES+1),N,dtype=t.long,device=device)
        self.bank[:,-1].zero_()
        self.inputs = self.bank[:8].clone()
        self.stamp = t.empty((8,N+1),dtype=t.long,device=device)
        self.ranks = t.arange(ACTIVE+LANES,device=device)
        self.slots = t.arange(LANES,device=device)
        self.owners = {}
        self.staged = None

    def select(self,previous,words,ranks):
        # Write every stamp read in this same call. Distinct owner rows have
        # disjoint scratch, including a possibly padded fourth draft slot.
        t = self.t
        n = words.shape[0]
        mapped = self.table.index_select(0,words.reshape(-1).clamp(0,N)).view_as(words)
        ids = t.cat((previous,mapped),dim=1)
        positions = ranks.expand(n,-1)
        stamp = self.stamp[:n]
        stamp.scatter_reduce_(1,ids,positions,reduce='amax',include_self=False)
        keep = (stamp.gather(1,ids)==positions) & (ids<N)
        latest = t.where(keep,positions,-1).sort(dim=1).values[:,-ACTIVE:]
        return t.where(latest>=0,ids.gather(1,latest.clamp_min(0)),N)

    def key(self,req):
        slot = req.kv.req_pool_idx
        if type(slot)!=int or not 1<=slot<9 or not req.rid:
            raise ValueError('unknown lexical owner')
        stream = self.t.cuda.current_stream(self.bank.device)
        return slot,(req.rid,id(req),stream)

    def prefill(self,batch,bonus):
        t = self.t
        if self.staged is not None or len(batch.reqs)!=1 or bonus.numel()!=1:
            raise ValueError('expected serial prefill')
        req, = batch.reqs
        slot,key = self.key(req)
        start, = batch.prefix_lens
        size, = batch.extend_lens
        end = start+size
        if (not 0<size<=12288 or not 0<=start<end<=len(req.origin_input_ids)
                or batch.input_ids.numel()!=size):
            raise ValueError('wrong prefill partition')
        row = self.bank[slot]
        if start==0:
            row.fill_(N)
        elif self.owners.get(slot)!=(key,start):
            raise ValueError('unexpected lexical continuation')
        ids = batch.input_ids.reshape(1,size).long()
        ranks = t.arange(ACTIVE+size,device=row.device)
        row[:ACTIVE].copy_(self.select(row[None,:ACTIVE],ids,ranks)[0])
        # Only the final chunk's first token can reach a draft.
        row[ACTIVE].copy_(bonus.reshape(()))
        row[-1].fill_(1)
        self.owners[slot] = key,end

    def stage(self,batch):
        n = len(batch.reqs)
        if not 1<=n<=8 or self.staged is not None:
            raise ValueError('unpaired lexical stage')
        owners = tuple(self.key(req) for req in batch.reqs)
        if len({i for i,_ in owners})!=n:
            raise ValueError('aliased lexical slots')
        for j,(slot,key) in enumerate(owners):
            if self.owners.get(slot)!=(key,len(batch.reqs[j].origin_input_ids)):
                raise ValueError('uninitialized lexical owner')
            self.inputs[j].copy_(self.bank[slot])
        if n<8:
            self.inputs[n:].copy_(self.bank[0].expand(8-n,-1))
        self.staged = owners

    def commit(self,batch,words,lens):
        n = len(batch.reqs)
        if (self.staged!=tuple(self.key(req) for req in batch.reqs)
                or words.shape!=(n,LANES) or lens.shape!=(n,)):
            raise ValueError('missing lexical verification')
        for j,(slot,_) in enumerate(self.staged):
            row = self.bank[slot]
            row[:ACTIVE].copy_(self.inputs[j,:ACTIVE])
            row[ACTIVE:-1].copy_(words[j])
            row[-1].copy_(lens[j])
        self.staged = None

    def merge(self,model,h,ids,unary):
        t = self.t
        n = h.shape[0]
        head = model.lm_head.weight
        if (not 1<=n<=8 or h.shape!=(n,15 if n==1 else 7,H) or ids.shape!=(n*(15 if n==1 else 7),16)
                or unary.shape!=ids.shape or head.ndim!=2 or head.size(0)<N
                or head.size(1)!=H or head.dtype!=t.bfloat16 or not head.is_contiguous()):
            raise ValueError('unexpected draft vocabulary layout')
        active = self.inputs[:n]
        words = t.where(self.slots<active[:,-1:],active[:,ACTIVE:-1],N)
        cold = self.select(active[:,:ACTIVE],words,self.ranks)
        active[:,:ACTIVE].copy_(cold)
        if n>1:
            if t.cuda.is_current_stream_capturing():
                print(CAPTURE+str(n),flush=True)
            return ids,unary
        plane = head.index_select(0,cold.flatten().clamp_max(N-1)).view(n,ACTIVE,H)
        raw = t.bmm(h.bfloat16(),plane.transpose(1,2)).reshape(n*15,ACTIVE)
        extra = model._transform_unary_logits(raw).to(unary.dtype)
        if t.cuda.is_current_stream_capturing():
            print(CAPTURE+str(n),flush=True)
        return combine(t,ids,unary,cold,extra)


def combine(t,ids,unary,cold,extra):
    rows = cold[:,None,:].expand(-1,15,-1).reshape(-1,ACTIVE)
    valid = (rows<N) & (extra>unary.amin(-1,keepdim=True))
    mixed = t.cat((unary,extra.masked_fill(~valid,-t.inf)),-1)
    scores,rank = mixed.topk(ids.size(-1))
    words = t.cat((ids,rows.to(ids.dtype)),-1).gather(1,rank)
    changed = valid.any(-1,keepdim=True)
    return t.where(changed,words,ids),t.where(changed,scores,unary)
