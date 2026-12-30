"""Fail-closed receipt verification. No live estimate or service launch."""
from hashlib import sha256
import math
from statistics import median

from . import kernel

PINS = {
    'inkling2_linear.py':'e3ddc96cbaa3171d381da2d5e76d3f411f5566626cf45150b3991e149511d112',
    'sm12x_bf16_gemv.py':'7b4dd7dce6b76255ac93a64ae6ab9fbec556a576858bd5a07e6bbae92968f46a',
    'inkling2_loop.py':'64914ef9213420b37bdb361dfb3bdadb5ff07994deda96c548762e006927bd44',
}
GENERATED = '513328ca66a9d75b183b7950e238137e76ace9c82d9f1debf7f037d4dcab21d2'
ROTATIONS = {'q':4,'stack':4,'wo':12,'head':1}
VISITS = {'q':20,'stack':28,'wo':48,'head':1}


def check_source(pico):
    if (not pico.is_absolute() or pico.resolve()!=pico or ':' in str(pico)
            or sha256(kernel.generate(pico).encode()).hexdigest()!=GENERATED):
        raise ValueError('wrong generated source')


def summarize(payload):
    if (payload['kernel']!=GENERATED or not 0<payload['peak']<16*2**30
            or len(payload['dispatch'])!=2):
        raise ValueError('unexpected provenance or allocation')
    for changes,m in zip(payload['dispatch'],kernel.WIDTHS,strict=True):
        limits = {'linear32':0,'linear128':m*128,'controller1':m*2304,'controller3':3*m*2304}
        if set(changes)!=set(limits) or any(type(v)!=int or not 0<=v<=limits[k] for k,v in changes.items()):
            raise ValueError('bad dispatch witness')
    expected = {(k,m) for k in VISITS for m in kernel.WIDTHS}
    times = {m:[0.]*4 for m in kernel.WIDTHS}
    for row in payload['rows']:
        k,m = row['kind'],row['m']
        samples = row['us']
        if ((k,m) not in expected or len(samples)!=4 or row['exact'] is not True
                or not 0<=row['proxy_diff']<=m*kernel.SHAPES[k][0]*ROTATIONS[k]
                or row['rotation_bytes']<115_000_000):
            raise ValueError('bad or duplicate observation')
        expected.remove((k,m))
        for i,s in enumerate(samples):
            if len(s)!=12 or any(not math.isfinite(x) or not 0<x<100000 for x in s):
                raise ValueError('bad sample')
            times[m][i] += VISITS[k]*median(s)/1000
    if expected:
        raise ValueError('incomplete capture')
    unstable = any(d[k] for d in payload['dispatch'] for k in ('controller1','controller3'))
    verdict = ('need controller parity' if unstable else
               'no dense advantage' if any(t[2]>=t[1] for t in times.values())
               else 'exact synthetic projections only')
    return dict(decision=verdict,dense_ms=times)
