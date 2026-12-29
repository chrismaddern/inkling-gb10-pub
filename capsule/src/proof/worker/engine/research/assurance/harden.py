"""Opt-in compact head for an isolated, immutable, single-stream replay."""
import ctypes
from hashlib import sha256
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

if __package__:
    from research.compact.kernel import SOURCE, Compact, verify
else:  # Three read-only sibling mounts in the isolated probe
    from kernel import SOURCE, Compact, verify


FLAG = 'INKLING_ASSURANCE'
HEADER = 'affq4_sm121.cuh'
AFFQ4 = '5ecd20d7ef0758117e25b9e68f7873a4952bef0b33dc26c58c2bb844ca87004b'
COMPACT = 'df2dc9db156825188796e558b5a512fc9851acbaba85ec3470775fbe6128450f'
CONTROL = '9841e52ed7c61d15cd972ada4547046648f3ffbc450851001fd6fcc4e0e90bc9'
# Absolute scalar witness threshold and additional margin beyond the default 1/8.
TIERS = ((38, 0), (48, .125), (58, .375), (68, .875), (80, 1.875))


def enabled():
    if os.getenv(FLAG) != '1':
        raise ValueError('explicit INKLING_ASSURANCE=1 required')


def pinned(path, digest):
    raw = path.read_bytes()
    if path.is_symlink() or sha256(raw).hexdigest() != digest:
        raise ValueError(f'wrong input {path.name}')
    return raw


def replace_one(text, old, new):
    if text.count(old) != 1:
        raise ValueError('ambiguous CUDA anchor')
    return text.replace(old, new)


def render(screen):
    """Transform only the verified private header, in memory. No saved fork."""
    text = pinned(screen/HEADER, AFFQ4).decode()
    for i in (0, 1):
        text = replace_one(text, f'wq{i} = fmaf((float)q{i}, scale_q, min_q);',
                           f'wq{i} = __half2float(__hfma(__uint2half_rn(q{i}), scale_h, min_h));')
        text = replace_one(text, f'e{i}  = v{i} - wq{i};',
                           f'e{i}  = fmaxf(fabsf(v{i}-wq{i}), fabsf(wq{i}) < 0x1p-14f ? fabsf(v{i}) : 0.f);')
    # Also cover norm reduction roundoff. The table holds an ordered float key.
    text = replace_one(text, 'd_max_w_l2_u32, float_to_ordered_u32(m)',
                       'd_max_w_l2_u32, float_to_ordered_u32(m * 1.0001f)')
    anchor = 'x_l2_eff[t]  = xl2 * mult * 1.0015f;'
    text = replace_one(text, anchor, anchor + '''
            if (!isfinite(tot_x2) || !isfinite(d2) || !(x_l2_eff[t] * max_wl <= 4096.f))
                fallback_flags[t] |= 1u;''')
    # Charge softcap uncertainty once per query. Keep the original |seed|>=80
    # fail-open behavior even if a positive seed is just above the boundary.
    extra = ''.join(f'a < {k}.f ? {float(delta)}f : ' for k, delta in TIERS) + '0.f'
    return replace_one(text, 'd_z_max_lb[t] = z_seed;',
                       f'const float a = fabsf(z_seed);\n            d_z_max_lb[t] = z_seed - ({extra});')


def build(pico, screen, library):
    enabled()
    verify(pico, screen)
    if library.exists() or library.is_symlink():
        raise ValueError('need a fresh private output')
    src = pinned(SOURCE, COMPACT)
    header = render(screen).encode()
    with TemporaryDirectory(prefix='ink-assurance-') as temp:
        root = Path(temp)
        (root/HEADER).write_bytes(header)
        unit = root/SOURCE.name
        unit.write_bytes(src + b'\nextern "C" int ink_assurance() { return 1; }\n')
        subprocess.run(['nvcc', '-std=c++20', '-O3', '--expt-relaxed-constexpr', '-arch=sm_121a',
                        '--shared', '-Xcompiler', '-fPIC', '-I', str(pico/'third_party/pico'),
                        str(unit), '-o', str(library)], check=True, timeout=360)
    return sha256(header).hexdigest()


def check_stats(low, high, err, bound):
    if not (all(map(math.isfinite, (low, high, err, bound))) and
            -65000 <= low <= high <= 65000 and 0 < err <= bound):
        raise ValueError('invalid BF16 range, residual or reconstructed norm')


class Hardened(Compact):
    def __init__(self, library, w, packed):
        import torch
        enabled()
        if torch.cuda.is_current_stream_capturing() or w.data_ptr() % 16 or packed.data_ptr() % 16:
            raise ValueError('require aligned immutable weights before capture')
        if ctypes.CDLL(str(library)).ink_assurance() != 1:
            raise ValueError('expected hardened library')
        super().__init__(library, w, packed)
        low, high = torch.aminmax(w)
        err, key = self.table[2:]
        bound = (key.view(torch.int32) & 0x7fffffff).view(torch.float32)[0]
        # One synchronization at startup. Triangle inequality gives ||W|| <= 2M.
        self.stats = torch.stack((low.float(), high.float(), err.amax(), bound)).tolist()
        check_stats(*self.stats)

    def run(self, x, y, *, force=False, tile=16):
        if x.data_ptr() % 16 or y.data_ptr() % 16:
            raise ValueError('unaligned input or output')
        return super().run(x, y, force=force, tile=tile)
