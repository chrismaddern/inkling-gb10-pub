"""Binding for a pinned, eight-row, greedy-only target head experiment."""
from __future__ import annotations

import ctypes as ct
from hashlib import sha256
from pathlib import Path
import subprocess

H, V, T = 2304, 201024, 8
ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'tile_screen.cu'
SCREEN = '5ecd20d7ef0758117e25b9e68f7873a4952bef0b33dc26c58c2bb844ca87004b'
PICO = {
    'build.py': '0b9cd153d788be7ffed98a8bd0d7b4fbab6222f1e3c06961865a01a6cd991c44',
    'csrc/pico12_ext.cu': 'aab4b5396310f0f0cbe21c1fcd5906e25b8c62f18689685c48ff5f530622c7c8',
    'third_party/pico/kernels/gemv16.cu': '91230a0b0783d2af5da87d6476e60c2dc2d94d60879998e54db547dc6f01982d',
    'third_party/pico/kernels/common.cuh': '5d96f43891a930cffa23c8649a79d28d019f7597bf5b2ac51e46eb6de5ff6e87',
    'third_party/pico/kernels/dsk.h': 'baa1d8d7ff69d0f132acbfba354eb35dc4e5011b5f3e1ae3d177d6d1dcfb5256',
    'third_party/pico/common/check.h': '60b3ad14b8d2291101c82f3cc8c0653a6e778b1db9abfe463992dd3737550b4f',
}


def verify(pico, screen):
    for path, expected in [(screen/'affq4_sm121.cuh', SCREEN), *((pico/k,v) for k,v in PICO.items())]:
        if not path.is_file() or path.is_symlink() or sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('unknown head dependency ' + str(path))


def build(pico, screen, output):
    verify(pico, screen)
    if output.exists():
        raise ValueError('need a fresh output library')
    subprocess.run(['nvcc', '-std=c++20', '-O3', '--expt-relaxed-constexpr', '-arch=sm_121a',
                    '--shared', '-Xcompiler', '-fPIC', '-I', str(pico/'third_party/pico'),
                    '-I', str(screen), str(SOURCE), '-o', str(output)], check=True, timeout=360)


class TileScreen:
    """Borrow the same BF16 matrix and the same packed allocation as stock."""

    def __init__(self, library, w, packed):
        import torch
        if (w.shape != (V, H) or not w.is_cuda or w.dtype != torch.bfloat16 or not w.is_contiguous()
                or packed.device != w.device or packed.dtype != torch.uint8 or not packed.is_contiguous()
                or packed.numel() < V*H*3//2 or torch.cuda.device_count() != 1
                or torch.cuda.get_device_capability() != (12,1)):
            raise ValueError('requires the single GB10 and pinned BF16 head')
        lib = self.lib = ct.CDLL(str(library))
        lib.ink_work_bytes.argtypes = []
        lib.ink_work_bytes.restype = ct.c_size_t
        lib.ink_pack.argtypes = [ct.c_void_p]*6
        lib.ink_pack.restype = ct.c_int
        lib.ink_launch.argtypes = [ct.c_void_p]*13 + [ct.c_int]
        lib.ink_launch.restype = ct.c_int
        def alloc(dims, dtype=torch.float32):
            return torch.empty(dims, dtype=dtype, device=w.device)
        self.w, self.packed = w, packed
        self.table = (alloc((V,H//8), torch.int32), alloc((V,H//64), torch.int32),
                      alloc(V), alloc(1))
        self.ws = alloc(lib.ink_work_bytes(), torch.uint8)
        self.mode, self.seed = alloc(1, torch.int32).fill_(1), alloc(T)
        self.mask = alloc(V//16, torch.uint8)
        rc = lib.ink_pack(w.data_ptr(), *(x.data_ptr() for x in self.table),
                          torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f'head builder failed with {rc}')

    def run(self, x, y, *, force=False):
        import torch
        if (x.shape != (T,H) or x.dtype != torch.bfloat16 or not x.is_contiguous()
                or y.shape != (T,V) or y.dtype != torch.float32 or not y.is_contiguous()
                or x.device != self.w.device or y.device != x.device):
            raise ValueError('unknown head call')
        args = (x, self.w, self.packed, *self.table, self.ws, self.mode, self.seed, self.mask, y)
        rc = self.lib.ink_launch(*(a.data_ptr() for a in args),
                                 torch.cuda.current_stream().cuda_stream, int(force))
        if rc:
            raise RuntimeError(f'head execution failed with {rc}')
        return y
