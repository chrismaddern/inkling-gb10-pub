"""Temporary BF16 projection with one group or two disjoint groups of M/2 rows."""
import ctypes as ct
from hashlib import sha256
from pathlib import Path
import subprocess

from research.four_tall import kernel as parent

SHAPES={key:parent.SHAPES[key] for key in ('q','stack','wo')}
WIDTHS=(4,8,12,16)
PARENT='513328ca66a9d75b183b7950e238137e76ace9c82d9f1debf7f037d4dcab21d2'


def generate(pico):
    src=parent.generate(pico)
    if sha256(src.encode()).hexdigest()!=PARENT:
        raise ValueError('wrong wide projection')
    once=parent.once
    src=once(src,'  int mg[G];','  static_assert(G == 1 || G == 2);\n  const int span = M/G;\n  int mg[G];')
    src=once(src,'mg[q] = min(RB, M - RB * q);','mg[q] = span;')
    # Keep the original 16-row shared reduction scratch per warp. Only the
    # global read and write base changes. Every CTA still loads the weight once.
    for row in ('r','m'):
        src=once(src,'(RB * q + '+row+')','(span * q + '+row+')')
    src=src[:src.index('template<int MT, bool STACK, class Out>')]
    return src+Path(__file__).with_name('short.cu').read_text()


def compile_probe(pico,tmp):
    from inkling_pico12 import build
    if Path(build.__file__).resolve()!=pico/'build.py':
        raise ValueError('unexpected Pico package')
    source=generate(pico)
    lib=tmp/'short.so'
    cu=tmp/'short.cu'
    with cu.open('x') as out:
        out.write(source)
    subprocess.run(['nvcc',*build.cuda_flags(),'-shared','-Xcompiler','-fPIC',
                    '-I',str(pico/'third_party/pico'),str(cu),'-o',str(lib)],check=True)
    return bind(lib),sha256(source.encode()).hexdigest()


def bind(lib):
    fn=ct.CDLL(str(lib)).run_short
    fn.argtypes=[ct.c_void_p]*4+[ct.c_int]*5
    fn.restype=ct.c_int

    def run(kind,m,x,w,raw,y,groups):
        import torch
        n,k=SHAPES[kind]
        stack=int(kind=='stack')
        r=(1+2*stack)*m
        if (type(m)!=int or m not in WIDTHS or x.shape!=(r,k) or y.shape!=(r,n)
                or type(groups)!=int or groups not in (1,2)
                or x.dtype!=torch.bfloat16 or y.dtype!=x.dtype or w.dtype!=torch.uint8
                or w.shape!=(parent.bytes_for(n,k,raw),) or not x.is_cuda
                or any(t.device!=x.device or not t.is_contiguous() or t.data_ptr()%16 for t in (x,w,y))
                or len({t.untyped_storage().data_ptr() for t in (x,w,y)})!=3):
            raise ValueError('invalid short projection buffers')
        rc=fn(x.data_ptr(),w.data_ptr(),y.data_ptr(),torch.cuda.current_stream(x.device).cuda_stream,
              n,k,m,stack,groups)
        if rc:
            raise RuntimeError('short launch failed '+str(rc))
    return run
