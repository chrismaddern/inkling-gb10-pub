"""Choose short projection variants by paired time, with a stock fallback."""
from hashlib import sha256
import math
from statistics import median

from . import kernel

GENERATED='f7fd54ae073a6d418856f22753a24acc03b09788428d0dc19bd0f8d8f67bd717'
ROTATIONS={'q':4,'stack':4,'wo':12}
VISITS={'q':20,'stack':28,'wo':48}
REPS,LOOPS=12,4


def check_source(pico):
    if (not pico.is_absolute() or pico.resolve()!=pico or ':' in str(pico)
            or sha256(kernel.generate(pico).encode()).hexdigest()!=GENERATED):
        raise ValueError('wrong generated source')


def segments(m):
    if m not in (8,12,16):
        raise ValueError('stack1 range dispatch only')
    return [(0,m)]+[(i,min(i+16,3*m)) for i in range(m,3*m,16)]


def order(i):
    return (0,1,0,2,0) if not i%2 else (0,2,0,1,0)


def paired(us,g):
    control=[]; test=[]; spreads=[]
    for i,row in enumerate(us):
        j=order(i).index(g)
        a,b,c=row[j-1:j+2]
        control.append(min(a,c))
        test.append(b)
        spreads.append(abs(a-c))
    diffs=[a-b for a,b in zip(control,test,strict=True)]
    wins=sum(v>0 for v in diffs)
    delta=median(diffs)
    allowed=wins>=10 and delta>max(median(spreads),.01*median(control))
    return dict(control_us=median(control),test_us=median(test),delta_us=delta,
                wins=wins,spread_us=median(spreads),allowed=allowed)


def summarize(payload):
    if (payload['kernel']!=GENERATED or type(payload['peak'])!=int or not 0<payload['peak']<4<<30):
        raise ValueError('unexpected provenance or allocation')
    results={}
    choices={}
    savings={m:0. for m in kernel.WIDTHS}
    for r in payload['rows']:
        k,m=r['kind'],r['m']
        samples=r['us']
        if (k not in VISITS or type(m)!=int or m not in kernel.WIDTHS or (k,m) in choices
                or not all(r.get(x) is True for x in ('exact','changed','holes'))
                or type(r['rotation_bytes'])!=int or r['rotation_bytes']<115_000_000
                or len(samples)!=REPS or any(len(row)!=5 or any(
                    type(x) not in (int,float) or not math.isfinite(x) or not 0<x<100000
                    for x in row) for row in samples)):
            raise ValueError('bad observation')
        pair={g:paired(samples,g) for g in (1,2)}
        arm=max((g for g in pair if pair[g]['allowed']),key=lambda g:pair[g]['delta_us'],default=0)
        choices[k,m]=arm
        if arm:
            savings[m]+=VISITS[k]*pair[arm]['delta_us']/1000
        results[f'{k}-{m}']=dict(selected=arm,variants=pair)
    if len(choices)!=len(VISITS)*len(kernel.WIDTHS):
        raise ValueError('incomplete comparison')
    return dict(results=results,savings_ms=savings,
                decision='test M16' if savings[16]>=.3 else 'hold M16')
