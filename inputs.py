"""Populate locked external inputs on operator request. This program runs no downloaded code."""
import argparse
from hashlib import sha1, sha256
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener

LOCK = Path(__file__).resolve().parent/'capsule/src/proof/build.json'
DIGEST = '3f8d8b0589a2011631412424448bc3752fb4b502b55f377d60f71737de1d7579'


def require(value):
    if not value:
        raise ValueError('input check failed')


def allowed(url, redirect=False):
    u = urlsplit(url)
    host = u.hostname or ''
    require(u.scheme=='https' and not u.netloc.endswith(':') and u.port in (None,443)
            and u.username is None and u.password is None and not u.fragment)
    require(host in ('huggingface.co','raw.githubusercontent.com')
            or (redirect and host.endswith(('.huggingface.co','.hf.co'))))


class PublisherRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        allowed(newurl, True)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def plan(full):
    data = LOCK.read_bytes()
    require(sha256(data).hexdigest()==DIGEST)
    entries = json.loads(data)['external']
    picked = []
    for key, record in sorted(entries.items()):
        if not full and not record['source']:
            continue
        require(Path(key).as_posix()==key and not Path(key).is_absolute() and '..' not in Path(key).parts)
        require(type(record['bytes']) is int and record['bytes']>=0 and ('git' in record or 'sha256' in record))
        url = record.get('raw') or record['url']
        allowed(url)
        picked.append((key, url, record))
    require(len(picked)==(610 if full else 48))
    return picked


def transfer(stream, output, record):
    remaining = record['bytes']
    git = sha1(b'blob '+str(remaining).encode()+b'\0', usedforsecurity=False)
    digest = sha256()
    while remaining:
        block = stream.read(min(4<<20,remaining))
        require(block and len(block)<=remaining)
        remaining -= len(block)
        git.update(block)
        digest.update(block)
        if output is not None:
            output.write(block)
    require(not stream.read(1))
    if 'sha256' in record:
        require(digest.hexdigest()==record['sha256'])
    if 'git' in record:
        require(git.hexdigest()==record['git'])


def present(path):
    st = path.lstat()
    require(stat.S_ISREG(st.st_mode) and not path.is_symlink() and st.st_nlink==1
            and st.st_uid==os.getuid() and path.resolve(strict=True)==path)


def populate(root, selected, fetch, local=None):
    require(root.is_absolute() and root.resolve(strict=True)==root and root.is_dir()
            and not root.stat().st_mode & 0o077 and root.stat().st_uid==os.getuid()
            and all(not os.path.lexists(p/'.git') for p in (root,*root.parents)))
    if local:
        require(local.is_absolute() and local.resolve(strict=True)==local and local.is_dir()
                and not local.is_relative_to(root) and not root.is_relative_to(local))
    net = build_opener(ProxyHandler({}),PublisherRedirect()) if fetch else None
    added = 0
    for key, url, record in selected:
        target = root/key
        for d in reversed(target.parents):
            if d!=root and d.is_relative_to(root):
                if fetch or local:
                    d.mkdir(mode=0o700,exist_ok=True)
                require(d.resolve(strict=True)==d and d.is_dir() and d.stat().st_uid==os.getuid())
        if os.path.lexists(target):
            present(target)
            with target.open('rb') as f:
                transfer(f,None,record)
            continue
        if local:
            src = local/key
            present(src)
            incoming = src.open('rb')
        else:
            require(fetch)
            allowed(url)
            incoming = net.open(url, timeout=120)
        # Each complete, verified file is a restart point. Never replace a file.
        with incoming as stream, tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            part = Path(tmp)/'part'
            with part.open('xb') as f:
                transfer(stream,f,record)
            os.link(part,target)
        added += 1
    return {'verified':len(selected),'added':added,'bytes':sum(r['bytes'] for _,_,r in selected)}


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--all',action='store_true',help='include both model trees, about 21.1 GB')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--fetch',action='store_true',help='download missing files from public publisher URLs')
    mode.add_argument('--copy',metavar='SOURCE',type=Path,help='copy missing files from a local tree')
    a = parser.parse_args()
    os.umask(0o077)
    require(sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode and __debug__)
    print(json.dumps(populate(a.directory, plan(a.all), a.fetch, a.copy),sort_keys=True))


if __name__=='__main__':
    try:
        main()
    except (ValueError,KeyError,OSError,EOFError):
        sys.exit('Input verification incomplete. Check publisher access, available space, paths and file identities.')
