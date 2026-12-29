from research.page_bank import install as demand
"""Host-only checks for a sealed greedy Highseed head on the four-slot Crimp export."""
from hashlib import sha256
import os
from pathlib import Path
import stat

from bench import joined_crimp as base
from bench.wise_runtime import once
from research.head import runtime as stock

LIBRARY = "5bca6055cfa4a4ed30315f5eab6c51767c8468353aca38c4be9e60460bf450b7"
FLAGS = {"INKLING_HIGHSEED_HEAD": "1", "INKLING_ASSURANCE": "1", stock.FLAG: LIBRARY}
INSTALL = "PYTHONPATH=/opt/inkling-bench python3 -m research.wide.runtime && "
GUARD = "Four head: greedy admission installed"
TWELVE = "Four head: full projection at"
CHECKS = ("Checked high-seed projection", stock.WARM, stock.CAPTURE, "Four head: capped winner")
verify, scales, audit = base.verify, base.scales, base.audit


def library(path):
    if not path.is_absolute() or path.resolve(strict=True) != path or not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("need original highseed.so")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW), "rb") as fp:
        st = os.fstat(fp.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_size > 128 << 20 or sha256(fp.read()).hexdigest() != LIBRARY:
            raise ValueError("unexpected head library")
    return LIBRARY


def render(recipe, policy, slots):
    src = base.render(recipe, policy, slots)
    if (any(s in src for s in (*FLAGS, str(stock.LIB), "HEAD_SOURCE", "research.wide.runtime"))
            or src.count("INKLING_PICO12=dense,lmhead,stack1") != 1 or src.count("INKLING_WIDE=0") != 1):
        raise ValueError("expected clean Pico four-owner export")
    mount = '      -v "${MODEL_DIR}:${MODEL_DIR}:ro" '
    flags = "".join(f"-e {k}={v} " for k, v in FLAGS.items())
    src = once(src, mount, mount + flags + '-v "${HEAD_SOURCE}:' + str(stock.LIB) + ':ro" ')
    return demand.inject(once(src, base.INSTALL, base.INSTALL + INSTALL),'four')


def environment(info, source, head):
    base.environment(info, source)
    if sum(x.count(demand.INSTALL+'four && ') for x in info['Config']['Cmd'])!=1:
        raise ValueError('expected demand installer')
    library(head)
    m = [x for x in info["Mounts"] if x["Destination"] == str(stock.LIB)]
    if len(m) != 1 or m[0]["RW"] is not False or m[0]["Type"] != "bind" or Path(m[0]["Source"]) != head:
        raise ValueError("wrong or writable head mount")
    cfg = info["Config"]
    for k, v in (FLAGS | {"INKLING_PICO12": "dense,lmhead,stack1", "INKLING_WIDE": "0"}).items():
        if [s for s in cfg["Env"] if s.startswith(k + "=")] != [f"{k}={v}"]:
            raise ValueError("wrong head flag")
    if sum(part.count(INSTALL) for part in cfg["Cmd"]) != 1:
        raise ValueError("missing head installation")


def admission(log, policy, slots):
    from bench import full_prefill
    full_prefill.admission(log)
    pools = base.admission(log, policy, slots)
    sizes, _ = base.base.graph(log, "target verify", slots)
    if (any(log.count(k) != 1 for k in (stock.INSTALLED, GUARD, "Checked hardened projection at startup"))
            or log.count(TWELVE)!=0
            or any(log.count(k)!=len(base.occ.SHAPES) or any(log.count(f"{k} {n} {w}\n")!=1
                    for n,w in base.occ.SHAPES) for k in CHECKS)):
        raise ValueError("incomplete head coverage")
    demand.validate(log,'four',retired=False)
    return pools
