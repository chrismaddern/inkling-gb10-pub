"""Synthetic only. Specialize the pinned Pico groups to already normalized input."""
import ctypes as ct
from hashlib import sha256
from pathlib import Path
import subprocess

from research.tiling import project


SOURCE = 'third_party/pico/kernels/gemv16.cu'
SHAPES = {'q':(8600,2304), 'stack':(8600,2304), 'wo':(2304,3072), 'head':(201024,2304)}
WIDTHS = (24,32)


def once(s,old,new):
    if s.count(old)!=1:
        raise ValueError('changed source fragment')
    return s.replace(old,new)


def generate(pico):
    """Do not edit the source overlay. Keep the derived CU temporary in the container."""
    project.verify_pico(pico)
    src = (pico/SOURCE).read_text()
    start = src.index('template <int FMT, int MT, int G>\n__global__')
    end = src.index('\ntemplate <int FMT, int MT, int G>',start+1)
    body = src[start:end]
    # Every output CTA consumes a single source. MT=1 for stacked calls,
    # whose boundaries all align to eight columns. Empty destinations stay untouched.
    body = once(body,'int MT, int G>', 'int MT, int G, bool STACK, class Out>')
    body = once(body,'k_gemv16_rg(NormIn nin,','tall(const __nv_bfloat16* __restrict__ X,')
    body = once(body,'float* __restrict__ yf,','Out* __restrict__ Y,')
    body = once(body,'  const __nv_bfloat16* nwrow = nin.w + 8 * t;', '''
  const int source = STACK && n_cta >= 3072 && n_cta < 5120 ? (n_cta < 4096 ? 1 : 2) : 0;
  const auto* x = X + source * M * K;
  auto* out = Y + source * M * N;''')
    body = once(body,'  float rr[G], rr2[G];','')
    body = once(body,'return nin.x +','return x +')
    body = once(body,'      const uint4 wn8 = __ldg(reinterpret_cast<const uint4*>(nwrow + k0));','')
    for row,scale in [('g','rr'),('g + 8','rr2')]:
        read = '__ldg(reinterpret_cast<const uint4*>(xp(q, '+row+') + k0))'
        body = once(body,'rmsnorm8('+read+', wn8, '+scale+'[q])',read)
    lo = body.index('#pragma unroll\n',body.index('pdl_wait();'))
    hi = body.index('  for (int p = p0;',lo)
    body = body[:lo]+body[hi:]
    body = once(body,'      yf[(size_t)(RB * q + m) * N + n_cta + r] = v;', '''
      const size_t pos = (size_t)(RB * q + m) * N + n_cta + r;
      if constexpr (sizeof(Out) == sizeof(float)) out[pos] = v;
      else out[pos] = __float2bfloat16_rn(v);''')
    if any(x in body for x in ('nin.', 'rr[','rr2[','rmsnorm','wn8')):
        raise ValueError('unexpected normalization')
    return once(Path(__file__).with_name('tall.cu').read_text(),'// INSERT GROUP',body)


def compile_probe(pico,tmp):
    from inkling_pico12 import build
    if Path(build.__file__).resolve()!=pico/'build.py':
        raise ValueError('unexpected Pico module')
    source = generate(pico)
    lib = tmp/'tall.so'
    cu = tmp/'tall.cu'
    with cu.open('x') as out:
        out.write(source)
    subprocess.run(['nvcc', *build.cuda_flags(), '-shared','-Xcompiler','-fPIC',
                    '-I',str(pico/'third_party/pico'),str(cu),'-o',str(lib)],check=True)
    return bind(lib), sha256(source.encode()).hexdigest()


def bytes_for(n,k,raw):
    tiles = n*k//256
    if not 0<=raw<=tiles:
        raise ValueError('invalid escape count')
    return ((tiles*388+255)//256)*256+512*raw


def bind(lib):
    f = ct.CDLL(str(lib)).run_tall
    f.argtypes = [ct.c_void_p]*4+[ct.c_int]*4
    f.restype = ct.c_int

    def run(kind,m,x,w,raw,y):
        import torch
        n,k = SHAPES[kind]
        stack = int(kind=='stack')
        r = (1+2*stack)*m
        if (type(m)!=int or m not in WIDTHS or x.shape!=(r,k) or y.shape!=(r,n)
                or x.dtype!=torch.bfloat16 or y.dtype!=(torch.float32 if kind=='head' else x.dtype)
                or w.dtype!=torch.uint8 or w.shape!=(bytes_for(n,k,raw),) or not x.is_cuda
                or any(t.device!=x.device or not t.is_contiguous() or t.data_ptr()%16 for t in (x,w,y))
                or len({t.untyped_storage().data_ptr() for t in (x,w,y)})!=3):
            raise ValueError('invalid tall projection buffers')
        rc = f(x.data_ptr(),w.data_ptr(),y.data_ptr(),torch.cuda.current_stream(x.device).cuda_stream,
               n,k,m,stack)
        if rc:
            raise RuntimeError('projection launch failed '+str(rc))
    return run
