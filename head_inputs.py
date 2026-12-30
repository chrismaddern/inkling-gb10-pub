"""Prepare authenticated compiler inputs locally, without loading or executing CUDA."""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys

VERIFY = '6c8af582016772b4b2bdad2bfb3bf96e85c66b99129250a7e28883e82d30ef75'
PROOF = '5800b73258b1e72562c9a30887ca4610d37921f6f095e7a7db51ecd059bad8de'
HEADER = '2527a7921a2c4c9860e39c5b61ec2db75325b64213bf203ebc34631edf47d4e6'
UNIT = 'fbf6f61df2099929bf8a7dba0ef99d6b119bfad851545e0aecf69b1ffa922f0e'


def require(ok):
    if not ok:
        raise ValueError('unexpected path, input or identity')


def generate(root, external, out):
    require(sys.version_info>=(3,11) and sys.flags.isolated and sys.dont_write_bytecode
            and sys.flags.no_site and __debug__)
    os.umask(0o077)
    parent = out.parent
    for p in (root, external, parent):
        require(p.is_absolute() and p.resolve(strict=True)==p and p.is_dir())
    require(out.is_absolute() and not os.path.lexists(out)
            and not out.is_relative_to(root) and not out.is_relative_to(external)
            and parent.stat().st_uid==os.getuid() and not parent.stat().st_mode & 0o077
            and all(not os.path.lexists(p/'.git') for p in (parent,*parent.parents)))
    driver = root/'verify.py'
    require(driver.resolve(strict=True)==driver and sha256(driver.read_bytes()).hexdigest()==VERIFY)
    # First complete the independent, read-only installer and source rehearsal.
    raw = subprocess.run([sys.executable,'-IBS',driver,'--seal',PROOF,'--sources-only',external],
                         env={'PATH':''},capture_output=True,check=True,timeout=90).stdout
    require(json.loads(raw)['highseed_sources']==[HEADER,UNIT])
    # Authenticate the program and inputs again before using their two renderers.
    import importlib.util
    spec = importlib.util.spec_from_file_location('verified_inputs',driver)
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    _, files = verifier.kit(root,PROOF)
    sys.path.insert(0, str(root/'worker/engine'))
    from research.assurance import harden
    patch = {}
    exec(compile(files['head/threshold.py'],'threshold.py','exec'),patch)
    header = harden.render(external).encode()
    unit = patch['patch'](files['head/compact.cu'].decode())
    require(sha256(header).hexdigest()==HEADER and sha256(unit).hexdigest()==UNIT)
    out.mkdir(mode=0o700)
    for key, data in (('affq4_sm121.cuh',header),('rows.cu',unit)):
        with (out/key).open('xb') as f:
            f.write(data)
        require((out/key).read_bytes()==data)
    return {'affq4_sm121.cuh':HEADER,'rows.cu':UNIT}


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for key in ('proof','external','output'):
        p.add_argument(key,type=Path)
    a = p.parse_args()
    print(json.dumps(generate(a.proof,a.external,a.output),sort_keys=True))
