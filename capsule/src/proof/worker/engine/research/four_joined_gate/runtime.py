"""A dedicated K2304 gate/up launch for a sealed hinted-Sector development arm."""
from collections import Counter
from bench import four_occupancy as occ
from research.four_joined_gate import graphs
if {k:occ.physical(*k) for k in occ.SHAPES}!=graphs.SHAPES:
    raise ValueError('different occupation graphs')
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import importlib.util
import os
import re
import sys
import time

FLAG='INKLING_JOINED_GATE'
MARK='JoinedGate checked '
ORIGINAL='12c0834a320e3d6f9f00df28da3cb7f83c891011d9378364365fcf76183981aa'
PLAIN='f8eefb8083538c35bd1f9afa599431953c1c2cfab879873f2d001c7a40c104d7'
HINT='867508b5e0ae4d17abb7d67158f918d6d5f8d5bdd392b2cec5c8ad8337498681'
SELECTED=HINT
PTX='cp.async.ca.shared.global [$0], [$1], 8, $2;'
PATH=Path('/tmp/inkling-joined-gate.py')
WIDTHS=(4,8,16,32)
BYTES=128*2304*1152
MASK=128*72
OWNERS=20
VISITS=44
GIB=1<<30
_bank={}
_setup_us=0


def generate(raw):
    from bench import astra_fold_pair, weight_hint
    if sha256(raw).hexdigest()!=ORIGINAL or SELECTED not in (HINT,PLAIN):
        raise ValueError('unrecognized gate source')
    code=astra_fold_pair.joined(raw)
    if sha256(code.encode()).hexdigest()!=PLAIN or code.count(PTX)!=1:
        raise ValueError('unexpected paired source')
    if SELECTED==HINT:
        code=code.replace(PTX,weight_hint.hint(PTX))
    from bench.span_pieces import grouped
    code=grouped(code)
    if sha256(code.encode()).hexdigest()!=SELECTED:
        raise ValueError('unexpected generated source')
    compile(code,str(PATH),'exec')
    return code


def enable():
    from bench import sector_down as zs
    if (os.getenv(FLAG)!='1' or os.getenv('INKLING_ZERO_WATCH') is not None or
            os.getenv('INKLING_HIGHSEED_HEAD')!='1' or not zs.enabled()):
        raise ValueError('require isolated hinted-Sector arm')


def install(source):
    enable()
    with PATH.open('x') as f:
        f.write(generate(source.read_bytes()))
    if sha256(PATH.read_bytes()).hexdigest()!=SELECTED:
        raise ValueError('install changed paired source')
    print(MARK+'built',SELECTED,flush=True)


@lru_cache(maxsize=1)
def module():
    name='inkling_joined_k2304'
    if name in sys.modules or PATH.is_symlink() or sha256(PATH.read_bytes()).hexdigest()!=SELECTED:
        raise ValueError('untrusted paired source')
    spec=importlib.util.spec_from_file_location(name,PATH)
    result=importlib.util.module_from_spec(spec)
    sys.modules[name]=result
    spec.loader.exec_module(result)
    return result


@lru_cache(maxsize=3)
def compiler(tile):
    import torch
    from bench import astra_fold
    if (tile not in (8,16,32) or torch.cuda.is_current_stream_capturing() or
            torch.cuda.device_count()!=1 or torch.cuda.get_device_capability()!=(12,1)):
        raise ValueError('require eager GB10 warmup')
    op=astra_fold.build(module(),2304,tile)
    print(MARK+'built tile',tile,SELECTED,flush=True)
    return op


def capacity(free,available,device,remaining):
    # Cover all remaining gate and down banks, 960 MiB of packed scales
    # and a full GiB of compiler, graph and bounded reordering scratch.
    reserve=remaining*(BYTES+BYTES//2)+(960<<20)+GIB
    if (not 1<=remaining<=OWNERS or device<25_000_000_000+reserve
            or available<12*GIB+reserve or free<2*GIB+BYTES+GIB):
        raise ValueError('insufficient room for joined projection')


class Schedule:
    def __init__(self):
        self.sequence=[]
        self.warm=Counter()
        self.capture=Counter()

    def record(self,width,addr,capture):
        if width not in graphs.SHAPES:
            raise ValueError('unknown physical graph')
        if not capture:
            if self.capture[width]:
                raise ValueError('eager gate after capture')
            index=self.warm[width]%VISITS
            if len(self.sequence)==index:
                self.sequence.append(addr)
            if self.sequence[index]!=addr:
                raise ValueError('changed owner order')
            self.warm[width]+=1
            return False
        i=self.capture[width]
        if (self.warm[width]<VISITS or self.warm[width]%VISITS or i>=VISITS or
                sorted(Counter(self.sequence).values())!=[1]*8+[3]*12 or self.sequence[i]!=addr):
            raise ValueError('missing or unexpected captured gate')
        self.capture[width]+=1
        return self.capture[width]==VISITS


_schedule=Schedule()


def lookup(t,b,packed,capture):
    from bench.peer_layout import transpose
    global _setup_us
    addr=b.data_ptr()
    if addr not in _bank:
        if capture or _schedule.capture or len(_bank)>=OWNERS:
            raise ValueError('unexpected new gate owner')
        mem={s.split(':')[0]:int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines()
             if s.startswith(('MemFree:','MemAvailable:'))}
        capacity(mem['MemFree'],mem['MemAvailable'],t.cuda.mem_get_info(b.device)[0],OWNERS-len(_bank))
        if any(p.data_ptr()==packed.data_ptr() for _,p,_ in _bank.values()):
            raise ValueError('aliased gate scale owner')
        start=time.monotonic_ns()
        paired=transpose(t,b,paired=True)
        t.cuda.current_stream().synchronize()
        _setup_us+=(time.monotonic_ns()-start)//1000
        if (paired.numel()!=BYTES or paired.data_ptr()%64 or paired.dtype!=t.uint8
                or paired.data_ptr()==addr or not paired.is_contiguous()):
            raise ValueError('unexpected gate bank')
        _bank[addr]=(b,packed,paired)
    src,scale,paired=_bank[addr]
    if (scale.data_ptr()!=packed.data_ptr() or scale.numel()!=packed.numel() or
            src.device!=b.device or src.shape!=b.shape):
        raise ValueError('changed gate owner')
    return paired


def witness(t,a,ptr,tokens,mask):
    """Independent warm-only check, including signs of zero and trailing expert slots."""
    sizes=ptr[1:]-ptr[:-1]
    if (ptr[0].item()!=0 or ptr[-1].item()!=tokens*8 or sizes.min().item()<0 or sizes.max().item()>tokens):
        raise ValueError('invalid routing offsets')
    owners=t.repeat_interleave(t.arange(128,device=a.device),sizes.long(),output_size=len(a))
    # A pair contributes two presence bits. Aggregate the low and high
    # magnitudes independently, then pack all 32 coordinates in K order.
    lo=(a&7)!=0
    hi=(a&112)!=0
    active=t.stack([lo,hi],dim=-1).reshape(len(a),2304).long()
    union=t.zeros((128,2304),device=a.device,dtype=t.long)
    union.scatter_reduce_(0,owners[:,None].expand_as(active),active,reduce='amax')
    expected=(union.view(128,72,32)<<t.arange(32,device=a.device)).sum(-1).int()
    if not t.equal(mask.view(128,72)[sizes>0],expected[sizes>0]):
        raise ValueError('incorrect union of routed gate consumers')


def gate(t,tokens,a,sa,b,packed,ptr,alpha,out,launch):
    from bench.astra_fold_mask import update
    enable()
    capture=t.cuda.is_current_stream_capturing()
    if (tokens not in WIDTHS or b.shape!=(128,2304,1152) or packed.dtype!=t.uint8
            or not packed.is_contiguous() or packed.device!=b.device or alpha.shape!=(1,)
            or alpha.dtype!=t.float32 or out.dtype!=t.bfloat16 or out.shape!=(tokens*8,2304)):
        raise ValueError('wrong gate geometry')
    key=occ.shape(tokens)
    op=compiler(max(8,tokens))
    paired=lookup(t,b,packed,capture)
    live=t.empty((MASK,),device=b.device,dtype=t.int32)
    inputs=(a,paired,sa,packed)
    if any(x.data_ptr()%align or x.device!=b.device for x,align in
           zip((*inputs,alpha,out,ptr,live),(32,32,16,16,4,16,4,16),strict=True)):
        raise ValueError('unaligned paired operator')
    if not capture:
        # Give invalid routing no opportunity to index outside the native slabs.
        if (ptr[0].item() or ptr[-1].item()!=tokens*8 or
                not ((ptr.diff()>=0)&(ptr.diff()<=tokens)).all().item()):
            raise ValueError('invalid eager offsets')
    update(a,ptr,live,2304,tokens)
    op(*(x.view(t.int32).view(-1) for x in inputs),alpha,out.view(-1),ptr,live)
    if not capture:
        ref=t.empty_like(out)
        launch(*(x.view(t.int32).view(-1) for x in (a,b,sa,packed)),alpha,ref.view(-1),ptr)
        if not t.equal(ref.view(t.int16),out.view(t.int16)):
            raise ValueError('raw gate BF16 disagreement with hinted Crimp')
        witness(t,a,ptr,tokens,live)
    if _schedule.record(key,b.data_ptr(),capture):
        if set(_bank)!=set(_schedule.sequence) or _setup_us<=0:
            raise ValueError('incomplete gate bank')
        print(MARK+'capture',*key,tokens,_schedule.warm[key],VISITS,OWNERS,BYTES*OWNERS,_setup_us,flush=True)

