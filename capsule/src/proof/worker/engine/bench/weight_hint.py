"""Source-only overlays for the two pinned production kernels."""
from hashlib import sha256

CRIMP='403f1839b47013953972761fbebab2ac7bf778298c587731139c6f333c245763'
SECTOR='7fdcda589bd635c71c92949996e944ff4ac694fb9808a7fd0e2997775b4d14c4'
ARMS=('base','values','scales','both')
PREFIX='{ .reg .b64 weight_hint; createpolicy.fractional.L2::evict_first.b64 weight_hint, 1.0; '


def once(s,a,b):
    if s.count(a)!=1:
        raise ValueError('unexpected source '+a)
    return s.replace(a,b)


def hint(s):
    if not s.startswith('cp.async.') or s.count('.shared.global ')!=1 or s[-1]!=';':
        raise ValueError('invalid copy instruction')
    return PREFIX+s[:-1].replace('.shared.global ','.shared.global.L2::cache_hint ')+', weight_hint; }'


def change(text,arm,base):
    if arm not in ARMS or sha256(text.encode()).hexdigest()!=base:
        raise ValueError('unexpected arm or source')
    return arm in ('values','both'),arm in ('scales','both')


def crimp(text,arm):
    values,scales=change(text,arm,CRIMP)
    for size,on in [(16,values),(4,scales)]:
        if not on:
            continue
        name='copy'+str(size)
        i=text.index('@dsl_user_op\ndef '+name+'(')
        j=text.index('@dsl_user_op',i+1)
        block=text[i:j]
        ptx=next(x.strip().strip('",') for x in block.splitlines() if '"cp.async.' in x)
        extra=once(once(block,'def '+name+'(','def stream'+name+'('),ptx,hint(ptx))
        text=text[:j]+extra+text[j:]
    for match in (['copy16(shared.iterator + target, b.iterator + source, count)'] if values else [])+(
            ['copy4(sw.iterator + buffer * 64 * self.groups + '+end for end in
             ('pos_raw, sfb.iterator + at_raw, len_raw)','offset, sfb.iterator + src_idx, nbytes)')] if scales else []):
        text=once(text,match,'stream'+match)
    compile(text,arm,'exec')
    return text


def sector(text,arm):
    values,scales=change(text,arm,SECTOR)
    if values or scales:
        block=text[text.index('D void copy('):text.index('D void commit()')]
        ptx='cp.async.cg.shared.global [%0],[%1],16,%2;'
        extra=once(once(block,'D void copy(','D void streamcopy('),ptx,hint(ptx))
        text=once(text,block,block+extra)
    if values:
        text=once(text,'copy(&sm.row','streamcopy(&sm.row')
    if scales:
        text=once(text,'copy(&bank','streamcopy(&bank')
    return text
