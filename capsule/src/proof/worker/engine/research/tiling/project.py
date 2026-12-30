"""Synthetic source projection. A graph uses four rotating packed buffers."""
import ctypes as ct
from hashlib import sha256
from pathlib import Path
import subprocess

PINS = {
    '__init__.py': '8aeb4211fa86cc155ac12af76eedea7963e96c1f43c766e3c749bcfba35ac370',
    '_hook.py': 'ee0ef2ccad715b6614ee88fedd6f5a5a67291e6c76e3fed8c9bf4bf663209858',
    'ops.py': '97329931d0e392fc5ac1292657bb9852bae973fd4336ec47dcea626bd78a09cd',
    'patches.py': '1d91c866aaa329e6045d2161a776ba6e2064f3f81b8a6a6903f0bb6c6cc3608e',
    'build.py': '0b9cd153d788be7ffed98a8bd0d7b4fbab6222f1e3c06961865a01a6cd991c44',
    'csrc/pico12_range.cu':'8babed542f329a5040a02167d6d30e880d35a4f334b457adff8489dfa198800a',
    'csrc/pico12_ext.cu': 'aab4b5396310f0f0cbe21c1fcd5906e25b8c62f18689685c48ff5f530622c7c8',
    'third_party/pico/kernels/gemv16.cu': '91230a0b0783d2af5da87d6476e60c2dc2d94d60879998e54db547dc6f01982d',
    'third_party/pico/kernels/common.cuh': '5d96f43891a930cffa23c8649a79d28d019f7597bf5b2ac51e46eb6de5ff6e87',
    'third_party/pico/kernels/dsk.h': 'baa1d8d7ff69d0f132acbfba354eb35dc4e5011b5f3e1ae3d177d6d1dcfb5256',
    'third_party/pico/common/check.h': '60b3ad14b8d2291101c82f3cc8c0653a6e778b1db9abfe463992dd3737550b4f',
}
N,K = 8600,2304
SLICES = ((0,0,3072),(1,3072,4096),(2,4096,5120),(0,5120,N))


def verify_pico(pico):
    for rel,digest in PINS.items():
        path = pico/rel
        if path.is_symlink() or not path.is_file() or sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError('changed Pico source '+rel)


def build(pico,tmp):
    from inkling_pico12 import build as upstream
    if Path(upstream.__file__).resolve()!=pico/'build.py':
        raise ValueError('unexpected Pico package')
    verify_pico(pico)
    lib = tmp/'source.so'
    cu = Path(__file__).with_name('source.cu')
    subprocess.run(['nvcc',*upstream.cuda_flags(),'-shared','-Xcompiler','-fPIC',
                    '-I',str(pico/'third_party/pico'),str(cu),'-o',str(lib)],check=True)
    return upstream.load(cache_dir=str(tmp)),upstream.load_range(cache_dir=str(tmp)),bind(lib)


def bind(path):
    lib = ct.CDLL(str(path))
    lib.project_source.argtypes = [ct.c_void_p]*4+[ct.c_int]
    lib.project_source.restype = ct.c_int
    def launch(x,pack,y,w):
        import torch
        if (w not in (4,8,16) or x.shape!=(3*w,K) or y.shape!=(3*w,N) or
            x.dtype!=torch.bfloat16 or y.dtype!=x.dtype or pack.dtype!=torch.uint8 or
            not x.is_cuda or any(t.device!=x.device or not t.is_contiguous() for t in (x,y,pack))):
            raise ValueError('bad stacked projection')
        rc = lib.project_source(x.data_ptr(),pack.data_ptr(),y.data_ptr(),
                                torch.cuda.current_stream().cuda_stream,w)
        if rc:
            raise RuntimeError('projection failed: '+str(rc))
    return launch


def probe(pico,tmp,timing):
    import torch
    base,ranges,direct = build(pico,tmp)
    opt = dict(device='cuda', dtype=torch.bfloat16)
    packs = []
    for i in range(4):
        weight = torch.rand((N,K),**opt)+0.5
        weight[::2].neg_()
        weight[1::(17+i),0] *= 2**18
        w,raw,count = base.encode(weight)
        if not 0<raw<count or base.check(w,base.tile(weight),N,K):
            raise ValueError('missing mixed coded fixture')
        packs.append((w,raw))
    if sum(w.numel() for w,_ in packs)<115_000_000:
        raise ValueError('insufficient rotation')
    for width in (4,8,16):
        m = width
        src = [torch.randn((3*m,K),**opt) for _ in packs]
        buffers = [[torch.empty((3*m,N),**opt) for _ in packs] for _ in range(2)]
        def launch(arm,j):
            w,raw = packs[j]
            x,y = src[j],buffers[arm][j]
            if arm:
                direct(x,w,y,m)
            elif m == 4:  # stock runs all twelve rows and all 8,600 columns
                base.gemv(x,w,N,K,y,1,16,True)
            else:
                ranges.gemv_range(x[:m],w,N,K,y[:m],raw,1,16,True,3072,5120,False)
                for r in range(m,3*m,16):
                    ranges.gemv_range(x[r:r+16],w,N,K,y[r:r+16],raw,1,16,True,3072,5120,True)
        def poison():
            for stack in buffers:
                for t in stack:
                    t.fill_(float('nan'))
        def check():
            for a,b in zip(*buffers,strict=True):
                for s,i,j in SLICES:
                    left = a[s*m:(s+1)*m,i:j]
                    right = b[s*m:(s+1)*m,i:j]
                    if not torch.isfinite(left).all().item() or not torch.equal(
                            left.view(torch.int16),right.view(torch.int16)):
                        raise ValueError('source projection mismatch')
                    for other in set(range(3))-{s}:
                        if not torch.isnan(b[other*m:(other+1)*m,i:j]).all().item():
                            raise ValueError('wrote unrequested slice')
        poison()
        for arm in range(2):
            for j in range(4):
                launch(arm,j)
        check()
        graphs = [torch.cuda.CUDAGraph() for _ in range(2)]
        for arm,graph in enumerate(graphs):
            with torch.cuda.graph(graph):
                for j in range(32):
                    launch(arm,j%4)
        for t in src:
            t.normal_()
        poison()
        for g in graphs:
            g.replay()
        check()
        samples = timing(graphs)
        check()
        yield dict(arm='source',width=width,k=K,exact=True,samples=samples,
                   raw_tiles=[int(n) for _,n in packs])
