"""Demand backing for only the long global target on a private Quays or Berth worker."""
from hashlib import sha256
from pathlib import Path
import re
import sys

from . import prefix as p

POOLS={'solo':'8938f1dac0b35e14283f05960619c859a1fd9ea86f98d336bc07406f6a8ca381',
       'four':'664d11ba40fb209d990cef157ae908f736e7bc5deceac51998c08bbbd4fa2059'}
SOURCE={'mem_cache/kv_vmm_backing.py':'9c3e04a073e908f1af85d9d34876f3c01e7a7bde93def580945ac13c2856a333',
        'utils/cuda_vmm_utils.py':'fdd6492a5d0e30b1fd9ba069360d09edee2f321d4d5a553e0568d611df275281',
        'mem_cache/allocator/base.py':'31b465154dd894ced7edf60512deafd9c266afae8ed61c966a90b1b7f913edb1',
        'mem_cache/allocator/__init__.py':'a4a0a05c8c4a79c6550d121d4a39569674501fab325f73ecafb8f523f319dbac',
        'mem_cache/allocator/swa.py':'22f13ca7dad908ee8dde708dceeb60f6d083776a9a871ce74e2548e6cea0f859',
        'mem_cache/allocator/paged.py':'06f261a8ee2c192ddc71904a97b6a24b2117fd9ecbf0374b289396e731ee8873'}
POOL='mem_cache/memory_pool.py'
ALLOC='mem_cache/allocator/paged.py'
INSTALL='PYTHONPATH=/opt/inkling-bench python3 -B -m research.page_bank.install '
START='Long global KV '
FIRST='Long global allocator active'


def once(s,a,b):
    if s.count(a)!=1:
        raise ValueError('unexpected source '+a[:64])
    return s.replace(a,b)


def target(pool,t,padded,shape):
    from sglang.srt.mem_cache.kv_vmm_backing import KvVmmArena
    if (type(pool).__name__!='MHATokenToKVPool' or pool.page_size!=p.PAGE or pool.size!=p.SLOTS
            or pool.kv_cache_layout!='nhd' or pool.layer_num!=p.VISITS
            or padded!=p.SLOTS+p.PAGE or tuple(shape)!=(padded,8,128)
            or pool.store_dtype!=t.bfloat16 or pool.dtype!=t.bfloat16
            or getattr(pool,'_quays',False) or pool.post_capture_active
            or hasattr(pool,'_demand_kv') or pool.enable_custom_mem_pool):
        raise ValueError('unexpected target layout')
    bank=pool._demand_kv=p.Bank(t,KvVmmArena)
    print(START+'ready',bank.layers,bank.rows,bank.gran,flush=True)
    return bank.fused


def issued(alloc):
    if alloc.size!=p.SLOTS:
        return
    if type(alloc).__name__!='PagedTokenToKVPoolAllocator' or not hasattr(alloc._kvcache,'_demand_kv'):
        raise ValueError('unexpected long allocator')
    if not getattr(alloc,'_demand_first',False):
        print(FIRST,flush=True)
        alloc._demand_first=True
    p.issued(alloc)


def edit(src):
    orig='                            fused = [_zeros((2,padded,*k_shape[1:])) for _ in range(self.layer_num)]'
    return once(src,orig,'''                            if self.size==1081344:
                                from research.page_bank import install as demand
                                fused = demand.target(self,torch,padded,k_shape)
                            else:
    '''+orig)


def paths(src):
    # All three original allocation methods return the page IDs only after
    # they have removed the corresponding prefix. Demand growth happens
    # before any subsequent KV consumer can see those IDs.
    src=once(src,'from __future__ import annotations',
             'from __future__ import annotations\nfrom research.page_bank import install as demand')
    for obj,n in [('self','num_pages'),('self','num_new_pages'),('a','num_new_pages')]:
        pad=' '*(8 if obj=='self' else 12)
        old=f'{pad}{obj}.free_pages = {obj}.free_pages[{n}:]'
        src=once(src,old,old+f'\n{pad}demand.issued({obj})')
    return src


def changes(root,mode):
    sources={}
    for rel,pin in (SOURCE|{POOL:POOLS[mode]}).items():
        path=root/rel
        if path.is_symlink() or sha256(path.read_bytes()).hexdigest()!=pin:
            raise ValueError('unrecognized dependency '+rel)
        if rel in (POOL,ALLOC):
            sources[path]=(edit if rel==POOL else paths)(path.read_text())
            compile(sources[path],str(path),'exec')
    return sources


def inject(script,mode):
    tail=r'PYTHONPATH=\"\$PYTHONPATH:/opt/inkling-bench\" python3 -m sglang.launch_server'
    if (mode not in POOLS or INSTALL in script or '--disable-radix-cache' not in script or
            '--max-total-tokens 1081344 ' not in script or 'CONTEXT_LENGTH=1048576' not in script):
        raise ValueError('requires full guarded profile')
    return once(script,tail,INSTALL+mode+' && '+tail)


def validate(log,mode,*,retired):
    def lines(mark):
        return [s.split(mark,1)[1].strip() for s in log.splitlines() if mark in s]
    proof=lines(START)
    if (len(proof)!=2 or proof[0]!='installed '+mode+' '+POOLS[mode] or
            log.count(START)!=2 or log.count(FIRST) not in ((1,) if retired else (0,1))):
        raise ValueError('missing target mapping proof')
    name,layers,rows,g=proof[1].split()
    layers,rows,g=int(layers),int(rows),int(g)
    if (name!='ready' or layers!=p.VISITS or rows!=p.SLOTS+p.PAGE
            or not 4096<=g<=16<<20 or g&(g-1)):
        raise ValueError('bad global reservation')
    prev=0
    count=0
    for line in lines('Demand KV '):
        pages,slots,charged=map(int,line.split())
        if (not prev<slots==p.limit(pages) or prev==0 and pages!=0 or
                sum(n for _,n in p.layout(rows,slots,p.ROW,g))*layers!=charged):
            raise ValueError('bad physical commitment')
        prev=slots
        count+=1
    if not count or count!=log.count('Demand KV '):
        raise ValueError('unobserved backing')
    return dict(layers=layers,reserved_rows=rows,granularity=g,expansions=count-1,
                backed_rows=prev,backed_bytes=charged)


if __name__=='__main__':
    from bench.trace import ROOT
    mode,=sys.argv[1:]
    changed=changes(ROOT,mode)
    for path,value in changed.items():
        path.write_text(value)
    print(START+'installed',mode,POOLS[mode],flush=True)
