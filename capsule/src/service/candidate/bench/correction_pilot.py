import re
from bench import paired
def mounts(a, extra):
    paths = [paired.ROOT,a.stack,a.model]+extra
    if (not a.out.is_absolute() or a.out.exists() or a.out.is_symlink()
            or any(not re.fullmatch(r'/[A-Za-z0-9_./-]+',str(p)) or p!=p.resolve(strict=True)
                   or a.out.resolve().is_relative_to(p) for p in paths)
            or len(set(paths))!=len(paths) or any(p!=q and p.is_relative_to(q) for p in paths for q in paths)):
        raise ValueError('need distinct absolute private mounts and a new output directory')
