"""Reconstruct a detached service in a fresh owner-only directory. CPU only."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile


BASE = Path(__file__).resolve().parent
DRIVER = 'd9cf91af24852a740fff083af1a2e6b58ed04315936f1fd7fbf34784295476a3'
SERVICE = '4a65da98e9a4d4b3ab0b106ce735080abb7dbf78df0ee07da300ba76ae383c32'
PROOF = '570737275884767868950ef594ee915a15b2ba3992df73f85bae931096c37d2e'
CLIENT = '5ab7dab7269036b1428e5b5806d1c9590e7136f37e7c657edf3d89863b695d17'


def require(ok):
    if not ok:
        raise ValueError('unexpected source, path or integrity result')


def plain(path):
    st = path.lstat()
    require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_size < 1<<20)
    return path.read_bytes()


def prepare(dest):
    require(sys.version_info >= (3,11) and sys.flags.isolated and sys.flags.no_site
            and sys.dont_write_bytecode and __debug__)
    os.umask(0o077)
    root = dest.parent
    require(dest.is_absolute() and root.resolve(strict=True) == root
            and root.is_dir() and not os.path.lexists(dest)
            and root.stat().st_uid == os.getuid() and root.stat().st_mode & 0o077 == 0
            and not any(os.path.lexists(p/'.git') for p in (root,*root.parents)))
    src = BASE/'capsule'
    require(src.resolve(strict=True)==src and not dest.is_relative_to(BASE))
    require(sha256(plain(BASE/'exercise.py')).hexdigest()==CLIENT)
    # A Git checkout may be world-readable. Never run its payloads as services.
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp)
        count = size = 0
        for p in sorted(src.rglob('*')):
            target = work/p.relative_to(src)
            require(not p.is_symlink())
            if p.is_dir():
                target.mkdir()
                continue
            data = plain(p)
            count += 1
            size += len(data)
            require(count<=106 and size<=791112)
            with target.open('xb') as f:
                f.write(data)
        require((count,size)==(106,791112) and sha256(plain(work/'rebuild.py')).hexdigest()==DRIVER)
        def run(script,*args):
            cmd = [sys.executable,'-IBS',script,*args]
            return json.loads(subprocess.run(cmd,cwd=root,env={'PATH':'','HOME':str(work)},
                              capture_output=True,check=True,timeout=60).stdout)
        proof = run(work/'rebuild.py',dest)
        require(proof['files']==198 and proof['seals']['service']==SERVICE
                and proof['seals']['proof']==PROOF and proof['launched'] is False)
        arms = run(dest/'service/run.py','inspect','--seal',SERVICE)
        require(arms=={k:proof['seals']['service/'+k] for k in ('candidate','cold')})
        return proof


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('destination',type=Path)
    a = p.parse_args()
    try:
        print(json.dumps(prepare(a.destination),sort_keys=True))
    except (ValueError,KeyError,OSError,subprocess.SubprocessError):
        sys.exit('Source preparation failed. Use an intact checkout and a fresh private destination.')
