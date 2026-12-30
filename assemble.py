"""Reconstruct the exact image service, source proof and draft in a fresh directory."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json
import os
import stat
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PREPARE = 'e3486d9ebdc0b8f6fec9434184bb843b4b0008591413cb0f0305b35322118536'
RESTORE = 'c7850f7225f859de583b402b96c398a3086494cd00ceaf1d7d081fa1d409b199'
SERVICE = '5a69383c514ba62568d042e1dfa3dd7bf4c4abc11891752bb6a43b381c1272b1'
PROOF = '429c4b10520d4b7d95a378c08bdb915bee245b0cbda2be84ba057780ed6eb532'
WEIGHT = '1fc78dcfa2ed65af9457a11fd3c2f82d1f8e864e5cf7d353b6894ec7dd1ce1c4'


def require(ok,message):
    if not ok:
        raise ValueError(message)


def assemble(destination,config,seed,template,patch,mix_patch):
    require(sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode and __debug__,'use -IBS')
    parent=destination.parent
    require(destination.is_absolute() and destination.resolve()==destination and
            not os.path.lexists(destination) and parent.is_dir() and
            parent.stat().st_uid==os.getuid() and stat.S_IMODE(parent.stat().st_mode)==0o700 and
            not destination.is_relative_to(ROOT) and
            not any(os.path.lexists(p/'.git') for p in destination.parents),'fresh private path required')
    for file,pin in (('prepare.py',PREPARE),('restore_clean.py',RESTORE)):
        script=ROOT/file
        require(script.is_file() and not script.is_symlink() and script.stat().st_size<1<<20 and
                sha256(script.read_bytes()).hexdigest()==pin,'wrong operator')
    with TemporaryDirectory(dir=parent) as tmp:
        work=Path(tmp)
        staged=work/'stage'
        def run(*args):
            return subprocess.check_output([sys.executable,'-IBS',*args],cwd=work,
                                           env=dict(PATH='',HOME=tmp,TMPDIR=tmp),timeout=300)
        receipt=json.loads(run(ROOT/'prepare.py',staged))
        require(receipt['seals']['service']==SERVICE and receipt['seals']['proof']==PROOF and
                receipt['files']==242 and receipt['launched'] is False,'source reconstruction failed')
        folder=Path(run(ROOT/'restore_clean.py',config,seed,template,patch,mix_patch,staged).decode().strip())
        require(folder==staged/('draft-'+WEIGHT),'unexpected draft path')
        # Exercise the actual byte and permissions checks against the rebuilt tree.
        run('-c','import sys; from pathlib import Path; sys.path.insert(0,sys.argv[1]); '
            'from bench import binding; binding.check(binding.folder(Path(sys.argv[1])))',
            staged/'service/candidate')
        # Reserve the final name exclusively, even if another process raced us.
        # A missing receipt always means the operator must use another destination.
        destination.mkdir(mode=0o700)
        for name in (folder.name,'proof','service'):
            (staged/name).rename(destination/name)
    return dict(source=receipt,draft=WEIGHT,launched=False,hardware_verified=False,publication='hold')


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for key in ('destination','config','seed','template','patch','mix_patch'):
        parser.add_argument(key,type=Path)
    print(json.dumps(assemble(**vars(parser.parse_args())),sort_keys=True))
