"""Four real owner counts on six sector graph keys. Safe at host import."""
import re

SHAPES={(8,4):32,(7,4):32,(6,2):16,(5,3):16,(4,4):16,(2,8):16,(3,5):16,(2,4):8,(1,16):16,(1,8):8,(1,4):4}
KEYS={f'{n}x{m}' for (n,w),m in SHAPES.items()}
MARK='JoinedGate checked '
BYTES=20*128*2304*1152
GIB=1<<30
COLD={
    1048576:'93bb4c10f9bcd552f5fd10f9f79b91107a5f0c90bf5f15034c8ac3cdc2e22115',
    65536:'0386a8f2ee5afc25895e37394602931b20b14af82b67198e7da0c686366329f9',
}


def verify(gate,down,source):
    if (gate['source']!=source or gate['bytes']!=BYTES or type(gate['setup_us'])!=int
            or gate['setup_us']<=0 or set(gate['warm'])!=KEYS or gate['warm']!=down['warm']
            or set(gate['captured'])!=KEYS or any(type(v)!=int or v<44 or v%44 for v in gate['warm'].values())
            or any(type(v)!=int or v!=44 for v in gate['captured'].values())):
        raise ValueError('incomplete joined gate evidence')


def proof(log,down,source):
    lines=[line.split(MARK,1)[1].strip() for line in log.splitlines() if MARK in line]
    if len(lines)!=15 or log.count(MARK)!=15 or lines[0]!='built '+source:
        raise ValueError('incomplete installer proof')
    tiles=set()
    warm={}
    captured={}
    setup=set()
    for line in lines[1:]:
        if line in (f'built tile {k} {source}' for k in (8,16,32)):
            tiles.add(int(line.split()[2]))
            continue
        entry=re.fullmatch(r'capture ([1-8]) (2|3|4|5|8|16) (4|8|16|32) (\d+) (\d+) 20 (\d+) (\d+)',line)
        if not entry:
            raise ValueError('unrecognized gate evidence')
        n,w,m,count,hits,size,us=map(int,entry.groups())
        key=f'{n}x{m}'
        if (key in warm or size!=BYTES or SHAPES.get((n,w))!=m or max(8,m) not in tiles):
            raise ValueError('wrong gate capture')
        warm[key]=count
        captured[key]=hits
        setup.add(us)
    if tiles!={8,16,32} or len(setup)!=1:
        raise ValueError('repeated packing or missing tile')
    gate=dict(source=source,bytes=BYTES,setup_us=setup.pop(),warm=warm,captured=captured)
    verify(gate,down,source)
    return gate


def reserve(context,gb,kv,mem):
    if context not in COLD or not (38 if context==65536 else 25)<=gb<160:
        raise ValueError('bad post-graph reserve')
    delta=step=0
    if context==1048576:
        from research.page_bank import prefix as p
        rows=p.SLOTS+p.PAGE
        if (kv['reserved_rows']!=rows or kv['backed_rows']!=p.limit(0)
                or kv['expansions'] or kv['layers']!=p.VISITS):
            raise ValueError('unexpected initial reserve')
        def total(n):
            return p.VISITS*sum(size for _,size in p.layout(rows,n,p.ROW,kv['granularity']))
        start=total(p.limit(0))
        if kv['backed_bytes']!=start:
            raise ValueError('unexpected initial commitment')
        delta=total(rows)-start
        step=total(p.limit(p.STRIDE//p.PAGE+1))-start
    elif kv is not None:
        raise ValueError('unexpected short VMM')
    margins=dict(available=mem['MemAvailable']-12*GIB-delta,
                 device=int((gb-.01)*1e9)-12*GIB-delta,
                 free_next=mem['MemFree']-2*GIB-step)
    if min(margins.values())<0:
        raise ValueError('insufficient pressure margin')
    return dict(initial=kv,system=mem,growth=delta,next_growth=step,margins=margins)
