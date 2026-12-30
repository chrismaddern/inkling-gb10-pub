"""Read the forty independently inverted scale matrix receipts."""
from hashlib import sha256
import os

from bench import astra_crimp_native as codec

FLAG='INKLING_CRIMP_SCALES'
KERNEL='12396a5ec2cd247c30664f64646fe9abb992f8f2489a7f1db4d3d620ab512bc8'
MARK='Checked packed K512 source '
EXPECTED={2304:(2358,565024768),1152:(1798,292056064)}


def active():
    value=os.getenv(FLAG)
    if value not in (None,'1'):
        raise ValueError('unexpected scale override')
    return value=='1'


def emit(src,dest):
    from bench import weight_hint
    raw=codec.kernel(src.read_bytes())
    from bench.span_pieces import grouped
    output=grouped(weight_hint.crimp(raw,'values'))
    with dest.open('x') as fp:
        fp.write(output)
    if sha256(dest.read_bytes()).hexdigest()!=KERNEL:
        raise ValueError('unexpected generated expert operator')
    print(MARK+KERNEL,flush=True)


def check(log,enabled):
    if not enabled:
        if MARK in log or codec.MARK in log:
            raise ValueError('compressed scales in control')
        return None
    if log.count(MARK)!=1 or log.count(MARK+KERNEL)!=1:
        raise ValueError('wrong kernel identity')
    receipt=codec.witness(log)
    if any((receipt[k]['raw'],receipt[k]['bytes'])!=v or receipt[k]['tiles']!=92160
           for k,v in EXPECTED.items()):
        raise ValueError('scale count drift')
    return receipt


def environment(info,enabled):
    got=[v for v in info['Config']['Env'] if v.startswith(FLAG+'=')]
    if got!=([FLAG+'=1'] if enabled else []):
        raise ValueError('scale environment mismatch')
