"""Down-only value layout. No GPU modules imported during host checks."""
from collections import Counter
import ctypes as ct
from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess

FLAG='INKLING_ZERO_DOWN'
SOURCE='491076f71b0a383dbc369c3e06873e284df5ed87b2ef8e88068cbb900b877bcb'
CODE=Path(__file__).with_name('sector.cu')
DIR=Path('/tmp/inkling-zero-down')
LIB=DIR/'sector.so'
PIN=DIR/'digest'
from bench import four_occupancy as occ
MARK='FourSector checked '
BYTES=128*2304*576
WIDTHS=(4,8,16,32)
REQUIRED=('INKLING_FULL_K512','INKLING_CRIMP_SCALES','INKLING_GB10_NARROW_PANEL','INKLING_HIGHSEED_HEAD','INKLING_ASSURANCE')
_bank={}
_seen={}
_warm=Counter()
_op=None


def enabled():
    v=os.getenv(FLAG)
    if (os.getenv(occ.ENV)!='sector16' or os.getenv('INKLING_CONTINUOUS_POLICY')!='fixed16'
            or os.getenv('SGLANG_RAGGED_VERIFY_MODE')!='compact' or os.getenv('INKLING_ZERO_WATCH') is not None):
        raise ValueError('sector16 only')
    if v!='1' or any(os.getenv(key)!='1' for key in REQUIRED):
        raise ValueError('require complete four-owner Crimp flags')
    return True


def environment(info,enabled):
    env=info['Config']['Env']
    if any(e.startswith('INKLING_ZERO_WATCH=') for e in env):
        raise ValueError('diagnostics not eligible')
    if type(enabled)!=bool or [x for x in env if x.startswith(FLAG+'=')]!=([FLAG+'=1'] if enabled else []):
        raise ValueError('unexpected zero down flag')
    if enabled and any([x for x in env if x.startswith(k+'=')]!=[k+'=1'] for k in REQUIRED):
        raise ValueError('missing original Crimp operator flags')


def digest(p):
    if p.is_symlink() or not p.is_file():
        raise ValueError('wrong projection file')
    return sha256(p.read_bytes()).hexdigest()


def install():
    if not enabled() or digest(CODE)!=SOURCE:
        raise ValueError('unexpected projection')
    DIR.mkdir(mode=0o700)
    subprocess.run(['nvcc','-O3','-std=c++17','-gencode=arch=compute_121a,code=sm_121a',
                    '-Xptxas=-v','-Xcompiler','-fPIC','--shared','--cudart','shared',
                    str(CODE),'-o',str(LIB)],check=True,timeout=180)
    built=digest(LIB)
    with PIN.open('x') as f:
        f.write(built)
    print(MARK+'built '+SOURCE+' '+built,flush=True)


class Args(ct.Structure):
    _fields_=[(x,ct.c_void_p) for x in 'a v sx sw alpha out ptr mask'.split()]


def operator(torch):
    global _op
    if _op is None:
        if (torch.cuda.is_current_stream_capturing() or torch.cuda.device_count()!=1
            or torch.cuda.get_device_capability()!=(12,1) or digest(CODE)!=SOURCE
            or DIR.is_symlink() or PIN.is_symlink()):
            raise ValueError('operator must warm on one GB10')
        binary=digest(LIB)
        if binary!=PIN.read_text():
            raise ValueError('operator changed after compilation')
        op=ct.CDLL(str(LIB)).sector
        op.argtypes=[ct.c_int,ct.POINTER(ct.c_int),Args,ct.c_void_p]
        op.restype=ct.c_int
        attr=(ct.c_int*4)()
        if op(1,attr,Args(),0) or list(attr)!=[62,0,25600,3]:
            raise ValueError('unexpected kernel footprint')
        extra=(ct.c_int*4)()
        if (op(2,extra,Args(),0) or not (0<extra[0]<=128 and extra[1]==0
                and extra[2]==25600 and 1<=extra[3]<=4)):
            raise ValueError('invalid M32 footprint')
        print('M32 down attributes',*extra,flush=True)
        print(MARK+'loaded '+binary,*attr,flush=True)
        _op=op
    return _op


def pack(torch,b):
    """Preserve 4-bit symbols including negative zero. Bound temporary slabs."""
    if tuple(b.shape[1:])!=(2304,576) or b.dtype!=torch.uint8 or not b.is_contiguous():
        raise ValueError('wrong down layout')
    bank=torch.empty((len(b),18,1152,4,8,2),device=b.device,dtype=torch.uint8)
    for i in range(0,len(b),4):
        x=b[i:i+4].view(-1,18,4,4,8,36,4,2,2)
        q=torch.stack((x&15,x>>4),dim=-1).permute(0,1,5,9,7,6,8,2,4,3)
        dst=bank[i:i+4].view(-1,18,36,2,2,4,2,4,8,2)
        dst.copy_(q[...,::2]|(q[...,1::2]<<4))
        # Independently rebuild original bytes in [expert,output,K/2] order.
        inv=torch.stack((dst&15,dst>>4),dim=-1).flatten(-2).permute(0,1,7,9,8,2,5,4,6,3)
        if not torch.equal(inv[...,0]|(inv[...,1]<<4),x):
            raise ValueError('changed FP4 nibble')
    return bank


def lookup(torch,b,packed,capture):
    addr=b.data_ptr()
    if addr not in _bank:
        if capture or _seen or len(_bank)>=20 or torch.cuda.mem_get_info(b.device)[0] < (38<<30)+(20-len(_bank))*BYTES+(256<<20):
            raise ValueError('unexpected down owner or insufficient free device memory')
        bank=pack(torch,b)
        if bank.numel()!=BYTES or bank.data_ptr()%64 or not bank.is_contiguous():
            raise ValueError('bad sector allocation')
        if any(p.data_ptr()==packed.data_ptr() for _,p,_ in _bank.values()):
            raise ValueError('aliased scale owner')
        _bank[addr]=(b,packed,bank)
    src,p,bank=_bank[addr]
    if p.data_ptr()!=packed.data_ptr() or b.device!=src.device or src.numel()!=b.numel():
        raise ValueError('unexpected down storage change')
    return bank


def observe(torch,tokens,a,sa,b,packed,ptr,alpha,out,mask,baseline):
    pass


def gate(torch,tokens,a,sa,ptr):
    pass


def down(torch,tokens,a,sa,b,packed,ptr,alpha,out,launch):
    # Called under all pre-existing narrow_panel geometry and activation checks.
    capture=torch.cuda.is_current_stream_capturing()
    if not enabled() or tokens not in WIDTHS or b.numel()!=BYTES or packed.dtype!=torch.uint8:
        raise ValueError('wrong live projection')
    pair=occ.shape(tokens)
    op=operator(torch)
    bank=lookup(torch,b,packed,capture)
    mask=torch.empty((128,144),device=b.device,dtype=torch.int32)
    inputs=Args(*(t.data_ptr() for t in (a,bank,sa,packed,alpha,out,ptr,mask)))
    if op(2 if tokens==32 else 1,None,inputs,torch.cuda.current_stream().cuda_stream):
        raise RuntimeError('zero sector launch failed')

    def baseline():
        ref=torch.empty_like(out)
        launch(*(x.view(torch.int32).view(-1) for x in (a,b,sa,packed)),alpha,ref.view(-1),ptr)
        return ref

    observe(torch,tokens,a,sa,b,packed,ptr,alpha,out,mask,baseline)
    if not capture:
        if pair in _seen or not torch.equal(out.view(torch.int16),baseline().view(torch.int16)):
            raise ValueError('unexpected eager run or raw Crimp BF16 disagreement')
    record(pair,b.data_ptr(),capture)

"""Injected into the pinned down-sector operator for the short three16 arm."""


def check(log):
    lines = [line.split(MARK,1)[1].strip() for line in log.splitlines() if MARK in line]
    error = 'invalid four-sector activation'
    if (log.count(MARK)!=len(lines) or len(lines)!=2+len(occ.SHAPES)
            or 'ZeroDown checked ' in log):
        raise ValueError(error)
    built = re.fullmatch('built '+SOURCE+' ([a-f0-9]{64})',lines[0])
    if not built or lines[1]!='loaded '+built[1]+' 62 0 25600 3':
        raise ValueError(error)
    warm = {}
    for line in lines[2:]:
        m = re.fullmatch(r'capture ([1-8]) (2|3|4|5|8|16) (4|8|16|32) (\d+) 44 20 (\d+)',line)
        if not m:
            raise ValueError(error)
        n,label,rows,reps,total = map(int,m.groups())
        pair = n,label
        if (pair in warm or occ.physical(*pair)!=rows or reps<44 or reps%44
                or total!=20*BYTES):
            raise ValueError(error)
        warm[pair] = reps
    if set(warm)!=set(occ.SHAPES):
        raise ValueError(error)
    return dict(source=SOURCE,packed='12396a5ec2cd247c30664f64646fe9abb992f8f2489a7f1db4d3d620ab512bc8', library=built[1], bytes=20*BYTES,
                warm={f'{n}x{occ.physical(n,w)}': warm[n,w] for n,w in occ.SHAPES})


_sequence = []


def record(pair, addr, capture):
    """Learn the 44 physical identities in the first eager sweep and require them forever."""
    if pair not in occ.SHAPES or addr not in _bank:
        raise ValueError('invalid four-sector owner')
    if not capture:
        if pair in _seen:
            raise ValueError('four-sector target left its graph')
        slot = _warm[pair]%44
        if slot==len(_sequence):
            _sequence.append(addr)
        if _sequence[slot]!=addr:
            raise ValueError('changed eager weight order')
        if slot==43 and (len(_bank)!=20 or sorted(Counter(_sequence).values())!=[1]*8+[3]*12):
            raise ValueError('invalid warm visits')
        _warm[pair] += 1
        return
    if len(_bank)!=20 or len(_sequence)!=44 or _warm[pair]<44 or _warm[pair]%44:
        raise ValueError('incomplete four-sector warmup')
    slot = _seen.get(pair,0)
    if slot>=44 or _sequence[slot]!=addr:
        raise ValueError('changed or duplicate capture')
    _seen[pair] = slot+1
    if slot==43:
        print(MARK+'capture', *pair, occ.physical(*pair), _warm[pair], 44, len(_bank),
              BYTES*len(_bank), flush=True)
