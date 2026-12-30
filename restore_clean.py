"""Offline reconstruction of one private CleanCredit draft. Python 3.11+.

Only data is read from the supplied files. Model and sidecar differences
are separately bounded and authenticated, including the exact size and
SHA-256 of both starting files, both patches, and both generated files.
"""
import argparse
import hashlib
import os
from pathlib import Path
import stat
import struct
import sys
from tempfile import TemporaryDirectory
import zlib

CONFIG = (1523,'df8b1f466b0a35d6badc3e292ae94009727fe397c4335c296e99c5b86df4b4a9')
BASE = (989975648,'a22381fd44acb5b2e0a583a20537641099dc16c59b6b7c7cab7e61faa0e9e43a')
TEMPLATE = (551600700,'c6c42710f9d890776d73706f81527f175b748a85d772606c2b248a6066f5cc2d')
PATCH = (215988960,'4ad0fa7b8d2f613ca5e715968de53693e05bd299be0ea11de0f5eb300f87beb3')
MIX_PATCH = (53177843,'df2d4e39f26616198df43fa516ceae0f6d6dd3279fc446084f6e1a3fad9ca7ac')
MODEL = (989975616,'1fc78dcfa2ed65af9457a11fd3c2f82d1f8e864e5cf7d353b6894ec7dd1ce1c4')
PACK = (551600700,'5d19ce11bed1e9639ea45ebb3d25c6b1dc39f734886c9869167dcd9020439cc4')
CHUNK = 1 << 22


def require(ok,what):
    if not ok:
        raise ValueError(what)


def verify(path, expected, *, private=False):
    attrs = path.lstat()
    require(path.resolve(strict=True)==path and stat.S_ISREG(attrs.st_mode)
            and attrs.st_size==expected[0], 'wrong path, file type or size')
    if private:
        require(attrs.st_nlink==1 and attrs.st_uid==os.getuid() and
                stat.S_IMODE(attrs.st_mode)==0o600, 'unexpected output access')
    with path.open('rb') as fp:
        require(hashlib.file_digest(fp,'sha256').hexdigest()==expected[1],'wrong file digest')


def block(reference, stream):
    n = len(reference)
    require(0 < n <= CHUNK and not n%2, 'unaligned reference')
    header = stream.read(4)
    require(len(header)==4,'missing frame')
    size, = struct.unpack('<I',header)
    require(0<size<=2*n+32,'frame too large')
    encoded = stream.read(size)
    require(len(encoded)==size,'short read')
    decoder = zlib.decompressobj()
    offsets = decoder.decompress(encoded,n+1)
    require(len(offsets)==n and decoder.eof and not decoder.unused_data
            and not decoder.unconsumed_tail,'wrong expanded length or extra frame')
    mask = bytearray(n)
    mask[::2], mask[1::2] = offsets[:n//2], offsets[n//2:]
    return (int.from_bytes(reference,'little') ^ int.from_bytes(mask,'little')).to_bytes(n,'little')


def restore(original, patch, out, expected, *, backbone=False):
    with original.open('rb') as src, patch.open('rb') as diff, out.open('xb') as dst:
        if backbone:
            require(src.read(8)==struct.pack('<Q',8792) and diff.read(8)==b'PF4D001\0',
                    'wrong backbone format')
            src.seek(32)
        for raw in iter(lambda:src.read(CHUNK),b''):
            data = block(raw,diff)
            if backbone and dst.tell()==0:
                require(data[:8]==struct.pack('<Q',8760),'wrong output header')
            dst.write(data)
        require(not diff.read(1),'trailing patch data')
        dst.flush()
        os.fsync(dst.fileno())
    verify(out,expected,private=True)


def materialize(config,seed,template,patch,mix_patch,parent):
    require(parent.resolve(strict=True)==parent and parent.is_dir()
            and parent.stat().st_uid==os.getuid() and stat.S_IMODE(parent.stat().st_mode)==0o700,
            'need a private parent directory')
    target = parent/('draft-'+MODEL[1])
    require(not os.path.lexists(target),'destination already exists')
    for p,pin in ((config,CONFIG),(seed,BASE),(template,TEMPLATE),(patch,PATCH),(mix_patch,MIX_PATCH)):
        verify(p,pin)
    # Stage in the same filesystem. Publish only complete, independently rehashed files.
    with TemporaryDirectory(dir=parent) as tmp:
        stage = Path(tmp)
        folder = stage/'backbone'
        folder.mkdir(mode=0o700)
        with (folder/'config.json').open('xb') as f:
            f.write(config.read_bytes())
        verify(folder/'config.json',CONFIG,private=True)
        restore(seed,patch,folder/'model.safetensors',MODEL,backbone=True)
        restore(template,mix_patch,stage/'mix.safetensors',PACK)
        # Exclusive directory creation also refuses an empty destination created during reconstruction.
        target.mkdir(mode=0o700)
        (stage/'mix.safetensors').rename(target/'mix.safetensors')
        folder.rename(target/'backbone')
    return target


if __name__=='__main__':
    require(sys.flags.isolated and sys.flags.dont_write_bytecode and sys.flags.no_site,'use -IBS')
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for arg in ('config','seed','template','patch','mix_patch','parent'):
        parser.add_argument(arg,type=Path)
    print(materialize(**vars(parser.parse_args())))
