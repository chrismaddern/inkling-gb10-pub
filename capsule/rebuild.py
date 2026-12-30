"""Detached reconstruction only. Never execute capsule payloads or contact a service."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import sys


# Authenticate this program separately before execution. All source inputs bind to INPUTS.
INPUTS = '55cb56239cb781c6d03318843b3af3c10b887250f1e4b45c5d54235e3af5787e'
VERSION = 'source-capsule-v4'
ROOTS = {
    'proof/worker/engine':'e4e53b28c8950ea93f26a0de25796b4390178d448ced372aeb81a3fbaa3e6019',
    'service/candidate':'e81a72ffaa1b1b118276403276f669b776f39e5b1c37c24c803e355da9602258',
    'service/cold':'14ed16f8a19554e415672e74dfe56c3693da901af648787f2a16acaeef7dd8be',
    'proof':'429c4b10520d4b7d95a378c08bdb915bee245b0cbda2be84ba057780ed6eb532',
    'service':'5a69383c514ba62568d042e1dfa3dd7bf4c4abc11891752bb6a43b381c1272b1',
}
DRIVERS = {
    'proof/verify.py':'9e011c295c4b24c67f1dfe54a68b31c89bf1b2547658c8aaa37edf0e3db6e172',
    'service/run.py':'0f7cd9fb4bd4b94b59020e07bbd62194212e751fd36805d9aab296bd09def441',
}


def require(ok):
    if not ok:
        raise ValueError('private source reconstruction rejected')


def sha(data):
    return sha256(data).hexdigest()


def encode(data):
    return (json.dumps(data,sort_keys=True,separators=(',',':'))+'\n').encode()


def listing(files):
    return ''.join(f'{sha(data)}  {path}\n' for path,data in sorted(files.items())).encode()


def safe(name):
    return (isinstance(name,str) and len(name)<256 and
            all(re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.-]*',part)
                for part in name.split('/')))


def directory(root):
    require(root.is_absolute() and root.resolve(strict=True)==root and root.is_dir())
    st = root.lstat()
    require(st.st_uid==os.getuid() and not st.st_mode & 0o077)
    require(all(not os.path.lexists(r/'.git') for r in (root,*root.parents)))


def read_tree(root):
    """Read owner-private, link-free sources once. Limit all unauthenticated reads."""
    directory(root)
    stack = [root]
    paths = {}
    count = total = 0
    while stack:
        here = stack.pop()
        any_entry = False
        for p in here.iterdir():
            any_entry = True
            count += 1
            name = p.relative_to(root).as_posix()
            st = p.lstat()
            require(count<=512 and safe(name) and st.st_uid==os.getuid() and not st.st_mode&0o077)
            if stat.S_ISDIR(st.st_mode):
                stack.append(p)
                continue
            total += st.st_size
            require(total<=8<<20 and stat.S_ISREG(st.st_mode) and st.st_nlink==1
                    and 0<st.st_size<=1<<20)
            with os.fdopen(os.open(p,os.O_RDONLY|os.O_NONBLOCK|os.O_NOFOLLOW),'rb') as f:
                raw = f.read(st.st_size+1)
                require(len(raw)==st.st_size)
                for check in (os.fstat(f.fileno()),p.lstat()):
                    require(all(getattr(st,k)==getattr(check,k) for k in
                                ('st_dev','st_ino','st_mode','st_size','st_nlink','st_mtime_ns','st_ctime_ns')))
            paths[name] = raw
        require(any_entry)
    return paths


def verify_layout(files):
    """Regenerate inner inventories first. No packaged inventory is trusted or copied."""
    out = dict(files)
    require(all(safe(k) and not k.endswith('/SHA256SUMS') and
                k.startswith(('service/','proof/')) for k in out))
    for k,h in DRIVERS.items():
        require(sha(out[k])==h)
    for root,h in ROOTS.items():
        prefix = root+'/'
        table = listing({k[len(prefix):]:v for k,v in out.items() if k.startswith(prefix)})
        require(sha(table)==h)
        out[prefix+'SHA256SUMS'] = table
    return out


def selector(source, coefficients):
    """Build the exact in-memory NumPy archive from six numeric calibration arrays."""
    from base64 import b85encode
    from io import BytesIO
    import math
    from struct import pack
    from binascii import crc32
    shape = {'net.0.weight': (96,60), 'net.0.bias': (96,),
             'net.2.weight': (48,96), 'net.2.bias': (48,),
             'net.4.weight': (15,48), 'net.4.bias': (15,)}
    values = json.loads(coefficients)
    require(values.keys()==shape.keys() and encode(values)==coefficients)
    archive = BytesIO()
    directory = BytesIO()
    for name, dims in shape.items():
        row = values[name]
        require(type(row) is list and len(row)==math.prod(dims)
                and all(type(x) is float and math.isfinite(x) for x in row))
        header = "{'descr': '<f4', 'fortran_order': False, 'shape': "+repr(dims)+", }"
        payload = (b'\x93NUMPY\x01\x00v\x00'+header.ljust(117).encode()+b'\n'
                   +pack('<%df'%len(row), *row))
        # Write NumPy's uncompressed ZIP64 local headers and ZIP directory
        # directly. The zipfile module varies its small-member headers by release.
        key = (name+'.npy').encode('ascii')
        n, crc, pos = len(payload), crc32(payload), archive.tell()
        archive.write(pack('<4s5H3I2H',b'PK\x03\x04',45,0,0,0,33,crc,
                           0xffffffff,0xffffffff,len(key),20))
        archive.write(key+pack('<HHQQ',1,16,n,n)+payload)
        directory.write(pack('<4s6H3I5H2I',b'PK\x01\x02',0x032d,45,0,0,0,33,crc,n,n,
                             len(key),0,0,0,0,0o600<<16,pos)+key)
    offset = archive.tell()
    archive.write(directory.getvalue())
    archive.write(pack('<4s4H2IH',b'PK\x05\x06',0,0,len(shape),len(shape),
                       directory.tell(),offset,0))
    data = archive.getvalue()
    require(sha(data)=='92c62ab4e6e7fa01a5aaea4756e11c111d7d222494a5f9b3bb5afce93c96375d')
    require(source.count(b'MODEL = None')==1)
    return source.replace(b'MODEL = None',b'MODEL = '+repr(b85encode(data)).encode())


def materialize(src):
    require(sha(listing(src))==INPUTS)
    plan = json.loads(src['layout.json'])
    require(encode(plan)==src['layout.json'] and set(plan)=={'version','outputs','review','origins'}
            and plan['version']==VERSION)
    targets = plan['outputs']
    require(set(targets.values())|{'selector.json'}==src.keys()-{'layout.json'}==plan['review'].keys())
    for path,row in plan['review'].items():
        require(row['bytes']==len(src[path]) and row['sha256']==sha(src[path])
                and row['review']=='pending')
    src = dict(src)
    key = 'src/proof/worker/engine/bench/single.py'
    src[key] = selector(src[key],src['selector.json'])
    return verify_layout({path:src[rel] for path,rel in targets.items()})


def save(dest,files):
    directory(dest.parent)
    require(safe(dest.name) and all(safe(k) for k in files))
    dest.mkdir(mode=0o700)
    for k,data in sorted(files.items()):
        target = dest/k
        for parent in reversed(target.parents):
            if parent.is_relative_to(dest):
                parent.mkdir(mode=0o700,exist_ok=True)
        with os.fdopen(os.open(target,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600),'wb') as f:
            f.write(data)
    require(read_tree(dest)==files)


def reconstruct(root,dest):
    require(dest.is_absolute() and not dest.is_relative_to(root))
    files = read_tree(root)
    files.pop('rebuild.py')
    tree = materialize(files)
    save(dest,tree)
    return dict(version=VERSION,files=len(tree),seals=ROOTS,drivers=DRIVERS,
                launched=False,publication='hold')



def compare(root,ext):
    """Exercise both authenticated, differently scoped candidate imports without running a command."""
    import ctypes  # initialize stock modules before blocking dynamic loads
    from importlib import import_module
    from types import ModuleType
    require(ext.is_absolute() and ext.resolve(strict=True)==ext and ext.is_dir()
            and not ext.is_relative_to(root) and not root.is_relative_to(ext))
    disk = read_tree(root)
    require(verify_layout({p:v for p,v in disk.items() if not p.endswith('/SHA256SUMS')})==disk)

    def module(path):
        obj = ModuleType('detached')
        obj.__file__ = str(root/path)
        exec(compile(disk[path],obj.__file__,'exec'),obj.__dict__)
        return obj

    v = module('proof/verify.py')
    c = module('proof/worker/check.py')
    sys.addaudithook(c.deny)
    doc,files = v.kit(root/'proof',ROOTS['proof'])
    original = c.payload(root/'proof/worker')
    prefix = 'service/candidate/'
    mounted = {k[len(prefix):]:v for k,v in disk.items() if k.startswith(prefix)}
    require({k for k,v in original.items() if mounted[k]!=v}=={
        'bench/joined_score_core.py','bench/paired.py','bench/prefill_parity.py',
        'bench/wise_runtime.py','research/four_joined_gate/graphs.py'})
    require(not any(k.split('.')[0] in c.LOCAL|c.NO_GPU for k in sys.modules))
    # Run the unchanged source proof first, including header and head translation-unit checks.
    loaders = sys.meta_path.copy()
    small = v.rehearse(root/'proof',doc,files,ext)
    # Isolate the second pass. Do not let any cached worker import satisfy a host import.
    sys.meta_path[:] = loaders
    for name in tuple(sys.modules):
        if name.split('.')[0] in c.LOCAL:
            del sys.modules[name]
    sys.meta_path.insert(0,c.Sources(mounted))
    for name in c.INSTALL:
        import_module(name)
    pins = c.inputs()
    require(c.pin(pins)==c.INPUTS and len(pins)==small['runtime_files'])
    script,kernels = c.command(mounted,ext/'stack/serve_1x.sh',ext/'independent_small.py')
    writes,final = c.patches({k:c.read(ext/'sglang'/k,h) for k,h in pins.items()})
    require(sha(script)==small['command'] and len(script)==10033)
    require({k:sha(v) for k,v in kernels.items()}==small['kernel_sources'])
    require(c.pin(writes)==small['patches'] and len(writes)==25 and
            sha(listing(final))==small['aggregate_final'] and len(final)==20)
    require(not any(k.split('.')[0] in c.NO_GPU for k in sys.modules))
    require(read_tree(root)==disk)
    return dict(shared_worker_modules=len(original)-5,expanded_modules=5,
                command_bytes=len(script),ordered_edits=len(writes),launched=False,
                hardware_verified=False,publication='hold',**small)


if __name__=='__main__':
    try:
        require(sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode and
                __debug__)
        os.umask(0o077)
        if len(sys.argv)==4 and sys.argv[1]=='--compare':
            result = compare(*map(Path,sys.argv[2:]))
        else:
            require(len(sys.argv)==2)
            result = reconstruct(Path(__file__).absolute().parent,Path(sys.argv[1]))
        print(encode(result).decode(),end='')
    except Exception:
        sys.exit('Source reconstruction rejected. Discard partial output.')
