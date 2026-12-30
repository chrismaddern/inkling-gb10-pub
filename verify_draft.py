"""Verify the installed DFlash source from public inputs without modifying either file."""
import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path

MODEL = 'srt/models/dflash.py'
PATCH = 'patches/inkling2_sm121_sitecustomize.py'
UPSTREAM = '5e480f3db1809ea0fa2dada1a00e2124234fdf58bc898dc44aed41991279678d'
CUSTOMIZE = '39c670457c7bfd508c4cd6b4aeabc922d4749e1324115db126aaf4ec15f62cc7'
DEPLOYED = '4f852bebcf73aa3949b4688e4850140f2da6326b7925a6cdeea5672f2e63a8ed'


def checked(root, name, expected):
    path = root
    for part in Path(name).parts:
        path = path / part
        if path.is_symlink():
            raise ValueError(f'unexpected symlink in {name}')
    if not path.is_file() or path.stat().st_size > 1 << 20:
        raise ValueError(f'expected a regular source file at {name}')
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f'wrong input digest for {name}')
    return data


def verify(root):
    source = checked(root, 'sglang/' + MODEL, UPSTREAM).decode('utf-8')
    patch = checked(root, 'stack/' + PATCH, CUSTOMIZE)
    # Only read literal arguments to the seven unconditional draft edits.
    # Do not import either source or execute startup code.
    fn, = [n for n in ast.parse(patch).body if isinstance(n, ast.FunctionDef)
           and n.name == '_patch_inkling_dflash2_tp_safe']
    lines = []
    for node in fn.body:
        if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name) and node.value.func.id == '_edit'):
            continue
        path, old, new = map(ast.literal_eval, node.value.args)
        if path != MODEL:
            continue
        if new in source or source.count(old) != 1:
            raise ValueError('unexpected or repeated model edit')
        source = source.replace(old, new, 1)
        lines.append(node.lineno)
    if lines != [107, 118, 124, 129, 137, 144, 159]:
        raise ValueError('unexpected edit sequence')
    raw = source.encode('utf-8')
    if len(raw) != 82854 or sha256(raw).hexdigest() != DEPLOYED:
        raise ValueError('unexpected deployed model bytes')
    return dict(upstream_sha256=UPSTREAM, patch_sha256=CUSTOMIZE, edits=len(lines),
                expected_deployed_sha256=DEPLOYED, bytes=len(raw))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('inputs', type=Path)
    print(json.dumps(verify(parser.parse_args().inputs), sort_keys=True))
