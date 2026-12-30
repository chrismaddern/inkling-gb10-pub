"""One salted text-prefix snapshot, opt-in, per disposable single-TP process.

Never own a request, slot map, model output ID, sampling state or logits.
An entry is a sequence of complete, original-shape causal prefill cuts.
"""
from array import array
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from hashlib import sha256
import json

GIB = 1 << 30
LIMIT = 3 * GIB
WINDOW = 1024 + 128  # sliding horizon plus one page of boundary slack
MAX_ROWS = 12288
EVENT = 'SNAPSHOT_CUT_V1 '
_turn = ContextVar('current_prefill', default=None)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def fingerprint(ids):
    try:
        payload = array('I',ids).tobytes()
    except OverflowError:
        if min(ids)<0 or max(ids)>1_000_000+(1<<62)-1:
            raise
        payload = b'inkling-mm-u64-v1' + array('Q',ids).tobytes()
    return sha256(payload).hexdigest()


def upper(rows):
    # 8 global KV and 40 SWA visits, BF16. Last hidden plus four taps.
    # Extra 8 MiB covers all 48x4 conv slots even in FP32.
    return 4096 * (8 * rows + 40 * min(rows, WINDOW)) + rows * 5 * 2304 * 2 + (8 << 20)


def eligible(req):
    salt = req.cache_salt
    return (type(salt) is str and 0 < len(salt) <= 1024 and salt == req._user_cache_salt
            and req.input_embeds is None and req.lora_id is None and not req.return_logprob
            and not req.retracted_stain and not req.output_ids
            and not getattr(req,'return_routed_experts',False)
            and not getattr(req,'return_hidden_states',False)
            and not any(getattr(req,k,None) is not None for k in
                        ('extra_key','session','session_id','multimodal_inputs','positional_embed_overrides','custom_logit_processor')))


@dataclass(frozen=True)
class Part:
    ids: tuple
    tensors: tuple
    size: int


class Entry:
    def __init__(self):
        self.clear()

    def clear(self):
        self.salt = self.stream = None
        self.cuts = []
        self.total = 0
        self.reader = None
        self.next = self.part = 0

    def match(self, salt, reader, start, ids):
        if start == 0:
            if self.reader is not None or salt != self.salt or self.stream != reader[2:]:
                self.clear()
            self.salt, self.stream = salt, reader[2:]
            self.reader = reader
            self.next = self.part = 0
        if self.reader != reader or salt != self.salt or self.next != start:
            self.clear()
            return 'bypass', None
        if self.part < len(self.cuts):
            old = self.cuts[self.part]
            if ids == old.ids:
                return 'hit', old
            # Keep only the identical completed prefix. No change of shape.
            del self.cuts[self.part:]
            self.total = sum(c.size for c in self.cuts)
        if self.total + upper(len(ids)) > LIMIT:
            self.clear()
            return 'budget', None
        return 'fill', None

    def advance(self, part, length, hit):
        require(self.reader is not None, 'no live snapshot reader')
        if not hit:
            require(self.total+part.size <= LIMIT and self.part == len(self.cuts),
                    'snapshot oversubscription')
            self.cuts.append(part)
            self.total += part.size
        self.part += 1
        self.next += len(part.ids)
        require(self.next <= length, 'outside prompt')
        if self.next == length:
            del self.cuts[self.part:]
            self.total = sum(c.size for c in self.cuts)
            self.reader = None


_cache = Entry()


def enough(t, bank, debit):
    from pathlib import Path
    # Independent of the VMM commit guard. Leave every existing floor in force.
    info = {s.split(':')[0]:int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines()
            if s.startswith(('MemFree:', 'MemAvailable:'))}
    remaining = (bank.rows-bank.state)*32768
    need = debit + (1 << 30)
    free = t.cuda.mem_get_info()[0]
    return (info['MemAvailable'] >= 12*GIB + remaining + need and
            info['MemFree'] >= 2*GIB + min(remaining,2*GIB) + need and
            free >= 12*GIB + need)


def _indices(t, x, length, high, lower=1):
    require(x is not None and x.shape == (length,) and x.dtype in (t.int32,t.int64),
            'bad write slot vector')
    # A full copy of live indices is small, and detects sink, bounds and duplicates.
    rows = x.tolist()
    require(len(set(rows)) == length and lower <= min(rows) and max(rows)<high,
            'aliased, unbacked or sink slot')
    return x.long()


def targets(t, runner, llm, fb, count):
    from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind as Kind
    pool = runner.token_to_kv_pool
    bank = pool.full_kv_pool._demand_kv
    require(bank.rows==1081472 and bank.layers==8 and len(pool.layers_mapping)==48
            and fb.iteration_cols is None, 'changed physical KV layout')
    def loc(kind, bound):
        ids = fb.iteration_ids.write_ids(runner.runner_ids, kind=kind)
        return _indices(t,ids,count,bound,lower=128)
    full = loc(Kind.FULL,bank.state)
    swa = loc(Kind.SLIDING_WINDOW,pool.swa_kv_pool.size+128)[-WINDOW:]
    require(t.equal(full,fb.out_cache_loc) and len(llm.layers)==24, 'mismatched physical target')
    pairs = []
    local = 0
    seen = set()
    for layer in range(48):
        _, sliding = pool.layers_mapping[layer]
        local += int(sliding)
        for buf in pool.get_kv_buffer(layer):
            require(buf.dtype==t.bfloat16 and buf.shape[1:]==(8,128) and
                    buf.size(0)==(pool.swa_kv_pool.size+128 if sliding else bank.rows)
                    and buf.data_ptr() not in seen, 'unexpected KV alias or shape')
            seen.add(buf.data_ptr())
            pairs.append((buf,swa if sliding else full))
    require(local==40 and len(pairs)==96, 'wrong target KV populations')
    slots = {}
    for visit in range(48):
        owner = visit if visit<24 else 6 + (visit-24)%12
        layer = llm.layers[owner]
        for op,width in ((layer.attn.k_sconv,1024),(layer.attn.v_sconv,1024),
                         (layer.attn_sconv,2304),(layer.mlp_sconv,2304)):
            with op.state_layer_override(visit):
                meta = op._conv_state(fb)
                buf = op._sconv_cache()
            require(buf.ndim==3 and buf.shape[1:]==(3,width)
                    and buf.dtype in (t.float32,t.bfloat16,t.float16)
                    and buf.data_ptr() not in seen and meta.track_cache_indices is None,
                    'unexpected convolution state')
            seen.add(buf.data_ptr())
            idx = meta.cache_indices
            token = (idx.data_ptr(),buf.size(0))
            if token not in slots:
                slots[token] = _indices(t,idx,1,buf.size(0),lower=1)
            pairs.append((buf,slots[token]))
    return pairs


def freeze(ids, pairs, outputs):
    # index_select copies only the written rows and owns its backing storage.
    saved = tuple(buf.index_select(0,idx) for buf,idx in pairs)
    data = saved + tuple(x.clone() for x in outputs)
    size = sum(x.numel()*x.element_size() for x in data)
    require(size <= upper(len(ids)), 'unexpected activation footprint')
    return Part(ids,data,size)


def restore(part,pairs):
    require(len(part.tensors)==len(pairs)+2,'incomplete snapshot')
    for (buf,idx),value in zip(pairs,part.tensors[:-2],strict=True):
        require(value.shape==(idx.numel(),*buf.shape[1:]) and value.dtype==buf.dtype
                and value.device==buf.device,'invalid cached buffer')
    for (buf,idx),value in zip(pairs,part.tensors[:-2],strict=True):
        buf.index_copy_(0,idx,value)
    # No aliases to the immutable cache escape to the head or draft.
    return tuple(v.clone() for v in part.tensors[-2:])


class Turn:
    def __init__(self, runner, req, start, n):
        self.req = req
        self.runner = runner
        self.start = start
        self.count = n
        self.status = 'bypass'
        self.called = False
        self.size = 0
        self.ids = tuple(req.origin_input_ids[start:start+n])
        self.total = len(req.origin_input_ids)
        require(req.cached_tokens == 0 if start == 0 else 0 <= req.cached_tokens <= start,
                'preexisting unaccounted credit')
        require(0<n<=MAX_ROWS and len(self.ids)==n and start>=0, 'invalid prefill range')
        self.salt = req.cache_salt if eligible(req) else None
        self.rid = sha256(req.rid.encode()).hexdigest()

    def apply(self,llm,ids,positions,fb,embeds):
        import torch as t
        require(not self.called,'duplicate model execution')
        self.called = True
        if (not self.salt or embeds is not None or fb.contains_mm_inputs()
                or t.cuda.is_current_stream_capturing() or fb.forward_mode.name!='EXTEND'):
            return llm(ids, positions, fb, embeds)
        n, start, req = self.count,self.start,self.req
        require(fb.batch_size==1 and fb.extend_prefix_lens_cpu==[start]
                and fb.extend_seq_lens_cpu==[n] and positions.shape==ids.shape==(n,)
                and fb.req_pool_indices.tolist()==[req.kv.req_pool_idx]
                and tuple(ids.tolist())==self.ids and positions.tolist()==list(range(start,start+n))
                and self.runner.model.llm is llm, 'different scheduled and actual prefill')
        active = (self.rid,id(req),id(llm),t.cuda.current_stream().cuda_stream)
        status,old = _cache.match(self.salt,active,start,self.ids)
        self.status = status
        if status in ('budget','bypass'):
            return llm(ids,positions,fb,embeds)
        bank = self.runner.token_to_kv_pool.full_kv_pool._demand_kv
        if not enough(t,bank,upper(n) if not old else 0):
            self.status = 'pressure'
            _cache.clear()
            return llm(ids,positions,fb,embeds)
        pairs = targets(t,self.runner,llm,fb,n)
        if old:
            outputs = restore(old,pairs)
            req.cached_tokens += n
            req.cached_tokens_device += n
            part = old
        else:
            outputs = llm(ids,positions,fb,embeds)
            require(isinstance(outputs,tuple) and len(outputs)==2 and
                    outputs[0].shape==(n,2304) and outputs[1].shape==(n,9216)
                    and all(x.dtype==t.bfloat16 for x in outputs),'unknown capture format')
            part = freeze(self.ids,pairs,outputs)
        self.size = part.size
        _cache.advance(part,self.total,old is not None)
        return outputs

    def finish(self):
        if self.status=='bypass':
            _cache.clear()
        item = dict(request=self.rid, start=self.start, rows=self.count, total=self.total,
                    status=self.status, bytes=self.size, cached=self.req.cached_tokens,
                    salt=sha256(self.salt.encode()).hexdigest() if self.salt else '',
                    part=fingerprint(self.ids))
        print(EVENT+json.dumps(item,sort_keys=True,separators=(',',':')),flush=True)


@contextmanager
def scheduled(engine,batch):
    if batch.forward_mode.name!='EXTEND' or not batch.reqs:
        yield
        return
    require(len(batch.reqs)==1 and _turn.get() is None,'mixed prefill')
    tx = Turn(engine.tp_worker.model_runner,batch.reqs[0],batch.prefix_lens[0],batch.extend_lens[0])
    token = _turn.set(tx)
    try:
        yield
        tx.finish()
    except BaseException:
        _cache.clear()
        raise
    finally:
        _turn.reset(token)


def forward(llm,ids,positions,fb,embeds):
    state = _turn.get()
    if state is None:
        return llm(ids,positions,fb,embeds)
    return state.apply(llm,ids,positions,fb,embeds)
