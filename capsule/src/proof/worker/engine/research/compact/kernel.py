"""Variable-width screening of 8- or 16-word tiles."""
import ctypes as ct
from pathlib import Path
import subprocess

if __package__:
    from research.head.tile_screen import H, V, TileScreen, verify
else:
    from tile_screen import H, V, TileScreen, verify

SOURCE = Path(__file__).with_name('compact.cu')


def build(pico, screen, library):
    verify(pico,screen)
    if library.exists():
        raise ValueError('fresh output needed')
    subprocess.run(['nvcc', '-std=c++20', '-O3', '--expt-relaxed-constexpr', '-arch=sm_121a',
                    '--shared', '-Xcompiler', '-fPIC', '-I', str(pico/'third_party/pico'),
                    '-I', str(screen), str(SOURCE), '-o', str(library)], check=True, timeout=360)


class Compact(TileScreen):
    def __init__(self, library, w, packed):
        import torch
        super().__init__(library,w,packed)
        self.lib.ink_launch.argtypes = [ct.c_void_p]*13 + [ct.c_int]*3
        self.mask = torch.empty(V//8,device=w.device,dtype=torch.uint8)
        self.seed = torch.empty(16,device=w.device,dtype=torch.float)

    def run(self, x, y, *, force=False, tile=16):
        import torch
        t = x.shape[0]
        if (t not in (4,8,16) or tile not in (8,16) or x.shape != (t,H)
                or x.dtype != torch.bfloat16 or not x.is_contiguous() or
                y.shape != (t,V) or y.dtype != torch.float or not y.is_contiguous()
                or x.device != self.w.device or y.device != x.device):
            raise ValueError('illegal projection layout')
        args = (x,self.w,self.packed,*self.table,self.ws,self.mode,self.seed,self.mask,y)
        status = self.lib.ink_launch(*(a.data_ptr() for a in args),
            torch.cuda.current_stream().cuda_stream,int(force),t,tile)
        if status:
            raise RuntimeError(f'wide mask error {status}')
        return y
