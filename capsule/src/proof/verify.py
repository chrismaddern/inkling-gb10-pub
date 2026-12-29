"""Detached v1. Verify source or materialized files locally. Never launch a service."""
import argparse
import ctypes
from hashlib import sha1, sha256
from importlib import import_module
import json
import os
from pathlib import Path
import stat
import sys
from types import ModuleType

HERE = Path(__file__).absolute().parent
VERSION = 'projected-far-sources-v2'
ASSETS = 'f2966b286ccb9aa4daeed8fbc5f38c4536d351c21b57936a9cd18241b37eed2f'
CHECK = '0be0a325de0cf5b51b17786ecd4e5f8f0fa305063a156f1d15827b5f9c1db4a4'
PICO = 'stack/overlays/n361-s3b-p/recipe/overlay/inkling_pico12'
HEADER = '2527a7921a2c4c9860e39c5b61ec2db75325b64213bf203ebc34631edf47d4e6'
UNIT = 'fbf6f61df2099929bf8a7dba0ef99d6b119bfad851545e0aecf69b1ffa922f0e'
BINARY = '5069728f068c24047b763fd9550d8d4a08526464af77298a7878b39e411cd581'


def need(ok):
    if not ok:
        raise ValueError('source verification failed')


def digest(data):
    return sha256(data).hexdigest()


def encode(data):
    return (json.dumps(data,sort_keys=True,separators=(',',':'))+'\n').encode()


def listing(hashes):
    return ''.join(f'{h}  {k}\n' for k,h in sorted(hashes.items())).encode()


def walk(root,private):
    need(root.is_absolute() and root.resolve(strict=True)==root and root.is_dir())
    pending = [root]
    while pending:
        path = pending.pop()
        st = path.lstat()
        need(not private or (st.st_uid==os.getuid() and not st.st_mode & 0o077))
        if stat.S_ISDIR(st.st_mode):
            pending.extend(path.iterdir())
        else:
            need(stat.S_ISREG(st.st_mode) and st.st_nlink==1)
            yield path.relative_to(root).as_posix()


def verified(path,record,save=False):
    """Read once. Reject aliases, unbounded data or a changed file during verification."""
    need(path.is_absolute() and path.resolve(strict=True)==path)
    prior = path.lstat()
    need(stat.S_ISREG(prior.st_mode) and prior.st_nlink==1 and
         0 < prior.st_size == record['bytes'] and (not save or prior.st_size <= 4<<20))
    blob = sha1(f'blob {prior.st_size}\0'.encode(),usedforsecurity=False) if 'git' in record else None
    h = sha256()
    data = bytearray()
    left = prior.st_size
    with os.fdopen(os.open(path,os.O_RDONLY|os.O_NONBLOCK|os.O_NOFOLLOW),'rb') as f:
        while left:
            block = f.read(min(left,4<<20))
            need(block)
            left -= len(block)
            h.update(block)
            if blob is not None:
                blob.update(block)
            if save:
                data.extend(block)
        need(not f.read(1))
        for now in (os.fstat(f.fileno()),path.lstat()):
            need(all(getattr(prior,k)==getattr(now,k) for k in
                     ('st_dev','st_ino','st_mode','st_size','st_nlink','st_mtime_ns','st_ctime_ns')))
    need('sha256' in record or blob is not None)
    if blob is not None:
        need(blob.hexdigest()==record['git'])
    if 'sha256' in record:
        need(h.hexdigest()==record['sha256'])
    return bytes(data) if save else h.hexdigest()


def kit(root,seal):
    # Authenticate the entire inventory before interpreting any paths or package code.
    paths = set(walk(root,True))
    need('SHA256SUMS' in paths and (root/'SHA256SUMS').stat().st_size<20000)
    index = (root/'SHA256SUMS').read_bytes()
    need(digest(index)==seal)
    hashes = {row[66:]:row[:64] for row in index.decode().splitlines()}
    need(listing(hashes)==index and paths==set(hashes)|{'SHA256SUMS'} and
         hashes['worker/check.py']==CHECK)
    expected_dirs = {p for name in hashes for p in Path(name).parents}
    actual_dirs = {p.relative_to(root) for p in root.rglob('*') if p.is_dir()}
    need(actual_dirs==expected_dirs-{Path('.')})
    content = {k:verified(root/k,dict(bytes=(root/k).stat().st_size,sha256=h),True)
               for k,h in hashes.items()}
    doc = json.loads(content['build.json'])
    need(doc['version']==VERSION and encode(doc)==content['build.json'] and
         doc['assets_sha256']==ASSETS and doc['publication']=='hold')
    need(set(doc['members'])==set(hashes)-{'build.json'} and
         all(row['sha256']==hashes[k] and row['bytes']==len(content[k])
             for k,row in doc['members'].items()))
    return doc,content


def tree(base,files,prefix):
    expected = {k.removeprefix(prefix+'/'):v for k,v in files.items() if k.startswith(prefix+'/')}
    root = base/prefix
    need(expected and set(walk(root,False))==set(expected))
    return digest(listing({name:verified(root/name,r) for name,r in expected.items()}))


def materialized(ext,files):
    actual = digest((tree(ext,files,'model')+tree(ext,files,'stack')).encode())
    need(actual==ASSETS)
    head = ext/'highseed.so'
    need(0<head.lstat().st_size<=128<<20)
    need(verified(head,dict(bytes=head.lstat().st_size,sha256=BINARY))==BINARY)
    return actual


def rehearse(root,doc,content,ext):
    c = ModuleType('sealed_check')
    c.__file__ = str(root/'worker/check.py')
    exec(compile(content['worker/check.py'],c.__file__,'exec'),c.__dict__)
    sys.addaudithook(c.deny)
    need(not any(n.split('.')[0] in c.LOCAL|c.NO_GPU for n in sys.modules))
    body = c.payload(c.ROOT)
    sys.meta_path.insert(0,c.Sources(body))
    for name in c.INSTALL:
        import_module(name)
    pins = c.inputs()
    need(c.pin(pins)==c.INPUTS and len(pins)==39)
    files = doc['external']
    need({k[7:]:v['sha256'] for k,v in files.items() if k.startswith('sglang/')}==pins)
    if ext is None:
        return {}
    need(ext.is_absolute() and ext.resolve(strict=True)==ext and ext.is_dir()
         and not ext.is_relative_to(root) and not root.is_relative_to(ext))
    sources = {k:verified(ext/k,rec,True) for k,rec in files.items() if rec['source']}
    need(len(sources)==48)
    script,kernels = c.command(body,ext/'stack/serve_1x.sh',ext/'independent_small.py')
    from bench import ttft_biasflow
    need(not any(os.path.lexists(ext/'sglang'/n) for n in (ttft_biasflow.CANDIDATE,ttft_biasflow.SCOPE_PATH)))
    writes,changed = c.patches({k:sources['sglang/'+k] for k in pins})
    need(c.pin(writes)==c.PATCHES and len(writes)==22 and len(changed)==18)
    from research.assurance import harden
    from research.head.tile_screen import PICO as includes
    need(len(includes)==6 and all(digest(sources[PICO+'/'+k])==h for k,h in includes.items()))
    harden.verify(ext/PICO,ext)
    header = harden.render(ext).encode()
    patch = {}
    exec(compile(content['head/threshold.py'],'threshold.py','exec'),patch)
    unit = patch['patch'](content['head/compact.cu'].decode())
    need(digest(header)==HEADER and digest(unit)==UNIT and c.LIBRARY==BINARY)
    need(not any(n.split('.')[0] in c.NO_GPU for n in sys.modules))
    return dict(command=digest(script),kernel_sources={k:digest(v) for k,v in kernels.items()},
                runtime_files=len(pins),patches=c.pin(writes),final_modules=len(changed),
                aggregate_final=digest(listing({k:digest(v) for k,v in changed.items()})),
                highseed_sources=[HEADER,UNIT])


def main():
    a = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    a.add_argument('--seal',required=True)
    modes = a.add_mutually_exclusive_group(required=True)
    modes.add_argument('--review',action='store_true')
    modes.add_argument('--sources-only',type=Path)
    modes.add_argument('--assets',type=Path)
    args = a.parse_args()
    need(sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode and not sys.flags.optimize)
    doc,content = kit(HERE,args.seal)
    report = rehearse(HERE,doc,content,args.assets or args.sources_only)
    if args.assets:
        report['assets_sha256'] = materialized(args.assets,doc['external'])
        report['highseed_binary'] = BINARY
    need(kit(HERE,args.seal)[0]==doc)
    print(encode(dict(version=VERSION,kit_sha256=args.seal,cpu_sources=not args.review,
                      binary_and_models=bool(args.assets),service_verified=False,release=False,
                      **report)).decode(),end='')


if __name__=='__main__':
    try:
        main()
    except Exception:
        sys.exit('Rejected private source check. Verify trust pins, permissions and pristine inputs.')
