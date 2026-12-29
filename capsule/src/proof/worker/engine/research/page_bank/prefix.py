"""Monotone physical backing for long fused KV pools on the pinned paged allocator."""
from pathlib import Path

SLOTS=1081344
PAGE=128
ROW=2048
STRIDE=65536
GIB=1<<30
VISITS=8


def prefix_pages(capacity,remaining,new):
    # Every never-issued page is still in the ordered tail. Pages queued
    # for later recycling are treated as used until merged back.
    if not (type(capacity)==type(remaining)==type(new)==int and 0<=new<=remaining<=capacity):
        raise ValueError('invalid free list or request')
    return capacity-remaining+new


def rounded(x,unit):
    return (x+unit-1)//unit*unit


def layout(rows,n,row_bytes,gran):
    # The K/V boundary need not be mapping-aligned. Attribute the boundary
    # granule to V from the very beginning. Never map it a second time.
    if not (0<n<=rows and 0<gran<=row_bytes*rows and gran&(gran-1)==0 and
            all(type(i)==int for i in (rows,n,row_bytes,gran))):
        raise ValueError('invalid geometry')
    half=rows*row_bytes
    boundary=half//gran*gran
    k=min(boundary,rounded(n*row_bytes,gran))
    v=rounded(half+n*row_bytes,gran)-boundary
    return ((0,k),(boundary,v))


def limit(needed,capacity=SLOTS,stride=STRIDE):
    if not (type(needed)==int and 0<=needed<=capacity//PAGE and capacity%PAGE==stride%PAGE==0
            and stride>0):
        raise ValueError('excess demand')
    return min(capacity,rounded(max(1,needed*PAGE),stride))+PAGE


def pressure(t,delta):
    # Check physical memory independently of the allocator's own estimate.
    info={s.split(':')[0]:int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines()
          if s.startswith(('MemFree:','MemAvailable:'))}
    free,_=t.cuda.mem_get_info()
    if (delta<0 or info['MemAvailable']<12*GIB+delta or info['MemFree']<2*GIB+delta
            or free<12*GIB+delta):
        raise MemoryError('insufficient physical backing reserve')
    return [info['MemFree'],info['MemAvailable'],free]


class Bank:
    """Keep original fused strides, zero padding and addresses across extensions."""
    def __init__(self,t,arena_type,*,layers=VISITS,stride=STRIDE):
        if t.cuda.is_current_stream_capturing() or t.cuda.current_device()!=0:
            raise RuntimeError('unexpected allocation context')
        if not (1<=layers<=VISITS and stride in (4096,STRIDE)):
            raise ValueError('unrecognized pool')
        self.layers=layers
        self.stride=stride
        self.t=t
        self.rows=SLOTS+PAGE
        self.state=0
        self.events=[]
        self.arena=arena_type(0,reserve_bytes=layers*(self.rows*2*ROW+(64<<20)))
        self.gran=g=self.arena.granularity
        if g>16<<20 or g&(g-1) or g<4096:
            raise RuntimeError('unexpected mapping granularity')
        with t.cuda.use_mem_pool(self.arena.pool):
            self.fused=[t.empty((2,self.rows,8,128),device='cuda:0',dtype=t.bfloat16) for _ in range(layers)]
        self.offsets=[x.data_ptr()-self.arena.base for x in self.fused]
        chunk=rounded(self.rows*2*ROW,g)
        last=0
        for x,start in zip(self.fused,self.offsets,strict=True):
            last_end=start+chunk
            if (not x.is_contiguous() or x.element_size()!=2 or x.numel()*2!=self.rows*2*ROW or
                    start<last or start%g or last_end>self.arena.reserved):
                raise ValueError('unexpected tensor span')
            last=last_end
        self.ensure(0)

    def ensure(self,pages):
        want=limit(pages,stride=self.stride)
        if want<=self.state:
            return
        t=self.t
        if t.cuda.is_current_stream_capturing() or t.cuda.current_device()!=0:
            raise RuntimeError('unplanned expansion within a graph')
        segments=layout(self.rows,want,ROW,self.gran)
        actual=self.arena.backed_bytes
        required=sum(n for _,n in segments)*self.layers
        t.cuda.synchronize()
        before=pressure(t,required-actual)
        for offset in self.offsets:
            for begin,size in segments:
                self.arena.commit_range(offset+begin,size)
        if self.arena.backed_bytes!=required:
            raise ValueError('mapping accounting')
        for x in self.fused:
            x[:,self.state:want].zero_()
        t.cuda.synchronize()
        after=pressure(t,0)
        self.state=want
        self.events.append(dict(pages=pages,slots=want,bytes=required,before=before,after=after))
        print('Demand KV',pages,want,required,flush=True)


def issued(allocator):
    # Called immediately after the original allocator consumed n free pages,
    # before its new slot numbers can be passed to a KV producer.
    bank=getattr(allocator._kvcache,'_demand_kv',None)
    if bank is None:
        return
    if allocator.num_pages!=SLOTS//PAGE or allocator.page_size!=PAGE:
        raise ValueError('unexpected global allocator')
    bank.ensure(prefix_pages(allocator.num_pages,len(allocator.free_pages),0))
