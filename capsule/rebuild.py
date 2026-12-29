"""Detached reconstruction only. Never execute capsule payloads or contact a service."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import sys


# Authenticate this program separately before execution. All source inputs bind to INPUTS.
INPUTS = '83c8eb770985d7bf248ce74add45718bd83a21d8f4d40e8523ff241bb4cb1612'
VERSION = 'source-capsule-v1'
ROOTS = {
    'proof/worker/engine':'2651ea2cfcdf4fb542b0318256304c58f815264a24b0384c35cd5e35ddead48b',
    'service/candidate':'767b5d1e4c99eb2727dad907800beb48d8cd6a5f500ee7ec1e0be2d06fda7b8c',
    'service/cold':'655b967dc8672bf5493eab1e8ce867515e606cafbede831b4a4f9fd31b0b9c45',
    'proof':'c4c8db026b1544d0168b12d043481641573c2c9debd6a195cfb2b164d30f25d1',
    'service':'3d775ac2c4a73be47f71efa9260771de4dbeda9efa1371eacccb5db3ccb9134c',
}
DRIVERS = {
    'proof/verify.py':'b06d914e623b0c2011e94e1ffef2684411aa6fafa3810705b36b39a5fabb117e',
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


def materialize(src):
    require(sha(listing(src))==INPUTS)
    plan = json.loads(src['layout.json'])
    require(encode(plan)==src['layout.json'] and set(plan)=={'version','outputs','review','origins'}
            and plan['version']==VERSION)
    targets = plan['outputs']
    require(set(targets.values())==src.keys()-{'layout.json'}==plan['review'].keys())
    for path,row in plan['review'].items():
        require(row['bytes']==len(src[path]) and row['sha256']==sha(src[path])
                and row['review']=='pending')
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
    require(sha(script)==small['command'] and len(script)==9821)
    require({k:sha(v) for k,v in kernels.items()}==small['kernel_sources'])
    require(c.pin(writes)==small['patches'] and len(writes)==22 and
            sha(listing(final))==small['aggregate_final'] and len(final)==18)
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
