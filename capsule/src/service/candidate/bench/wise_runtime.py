import os,stat,hashlib
BLOBS = {
    'config.json': (1311, '00defbc45bcc043e0fa50d07c430ee3f6c16c40f9195377371e2cb6900ed91cd'),
    'model.safetensors': (989975616, '6f4d256044de7552b8ce22d58299e8a3747a162b379762b70f74090e5a691123'),
}

STOCK = {
    'config.json': (1523, 'df8b1f466b0a35d6badc3e292ae94009727fe397c4335c296e99c5b86df4b4a9'),
    'model.safetensors': (989975648, 'a22381fd44acb5b2e0a583a20537641099dc16c59b6b7c7cab7e61faa0e9e43a'),
    'drafter-mix/Inkling-2-Mini-DFlash2-mix.safetensors': (
        551600700, 'c6c42710f9d890776d73706f81527f175b748a85d772606c2b248a6066f5cc2d'),
    'overlays/n361-s3b-p/recipe/overlay/inkling_draftbytes/hotvocab/inkling2-mini-hot-r2.json': (
        731493, '32bbb9a854451827e7633b19d0bb534e697fbd6c8ee6e76dae412d2dda464a4d'),
}

def verify(root, *, stock=False):
    entries = STOCK if stock else BLOBS
    if root.absolute() != root.resolve(strict=True) or not root.is_dir():
        raise ValueError('requires ordinary local directory')
    if not stock and set(entries) != {p.name for p in root.iterdir()}:
        raise ValueError('WiSE bundle requires exactly the config and safetensors')
    for item, (size, digest) in entries.items():
        path = root / item
        if path.is_symlink() or path.absolute() != path.resolve(strict=True):
            raise ValueError('symbolic link in draft bundle')
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW), 'rb') as stream:
            info = os.fstat(stream.fileno())
            if (not stat.S_ISREG(info.st_mode) or info.st_size != size
                    or hashlib.file_digest(stream, 'sha256').hexdigest() != digest):
                raise ValueError(f'invalid draft data: {item}')

def once(text, anchor, replacement):
    if text.count(anchor) != 1:
        raise ValueError('launcher anchor changed')
    return text.replace(anchor, replacement, 1)
