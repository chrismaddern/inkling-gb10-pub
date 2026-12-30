"""Host checks for the four-slot, occupancy-selected Crimp development arm."""
from hashlib import sha256
import os
from pathlib import Path
import stat

from bench import four_owner as base, four_scales as evidence, joined_panel as panel
from bench import four_occupancy as occ
MODE='sector16'
from bench.wise_runtime import once

SOURCE = panel.direct.UPSTREAM_SHA
FLAGS = (panel.sector_down.FLAG, panel.FLAG, "INKLING_FULL_K512", evidence.FLAG,panel.jg.FLAG)
FULL, CONTEXT = base.FULL, base.CONTEXT
INSTALL = "PYTHONPATH=/opt/inkling-bench python3 -m bench.joined_panel && "


def verify(source):
    if (not source.is_absolute() or source.resolve(strict=True) != source
            or not stat.S_ISREG(source.lstat().st_mode)):
        raise ValueError("ordinary absolute IndependentSmall source required")
    with os.fdopen(os.open(source, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW), "rb") as f:
        s = os.fstat(f.fileno())
        if not stat.S_ISREG(s.st_mode) or s.st_size > 100_000 or sha256(f.read()).hexdigest() != SOURCE:
            raise ValueError("wrong IndependentSmall source")
    return SOURCE


def arm(policy, slots):
    if (policy, slots) != ("fixed16", 8) or type(slots) is not int:
        raise ValueError("only the four-slot fixed16 arm")


def render(recipe, policy, slots):
    arm(policy, slots)
    script = base.render(recipe, policy, slots)
    if any(name in script for name in (*FLAGS, panel.MOUNT, "NARROW_SOURCE", "bench.narrow_panel")):
        raise ValueError("operator already installed")
    mount = '      -v "${MODEL_DIR}:${MODEL_DIR}:ro" '
    opts = "".join(f"-e {name}=1 " for name in FLAGS)
    script = once(script, mount, mount + opts + '-v "${NARROW_SOURCE}:' + panel.MOUNT + ':ro" ')
    if occ.ENV in script or "--disable-decode-cuda-graph" in script:
        raise ValueError("unrecognized worker")
    script = once(script, "SGLANG_RAGGED_VERIFY_MODE=static",
                  "SGLANG_RAGGED_VERIFY_MODE=compact -e "+occ.ENV+"="+MODE)
    anchor = "PYTHONPATH=/opt/inkling-bench python3 -m bench.continuous install && "
    return once(script, anchor, anchor + anchor.replace("continuous","occupancy_install") + INSTALL)


def environment(info, source):
    if any("bench.narrow_panel" in x for x in info["Config"]["Cmd"]):
        raise ValueError("unexpected extra installer")
    verify(source)
    panel.sector_down.environment(info,True)
    m = [entry for entry in info["Mounts"] if entry["Destination"] == panel.MOUNT]
    if (len(m) != 1 or m[0]["RW"] is not False or m[0]["Type"] != "bind" or Path(m[0]["Source"]) != source):
        raise ValueError("wrong or writable operator mount")
    env = info["Config"]["Env"]
    for key, value in ((occ.ENV, MODE), ("SGLANG_RAGGED_VERIFY_MODE", "compact")):
        if [e for e in env if e.startswith(key+"=")] != [key+"="+value]:
            raise ValueError("unexpected geometry environment")
    if sum(c.count("bench.occupancy_install install && " + INSTALL) for c in info["Config"]["Cmd"]) != 1:
        raise ValueError("missing physical capture installer")
    for flag in (*FLAGS, "INKLING_CONTINUOUS_POLICY"):
        expected = "fixed16" if flag == "INKLING_CONTINUOUS_POLICY" else "1"
        if [s for s in env if s.startswith(flag + "=")] != [f"{flag}={expected}"]:
            raise ValueError("unexpected worker flag " + flag)
    if sum(part.count(INSTALL) for part in info["Config"]["Cmd"]) != 1:
        raise ValueError("missing operator installation")


def scales(log):
    return {str(k): value for k, value in evidence.check(log, True).items()}


def admission(log, policy, slots):
    from bench import solo_rows
    solo_rows.proof(log)
    arm(policy, slots)
    pools = base.admission(log, policy, slots)
    sizes, _ = base.graph(log, "target verify", slots)
    scales(log)
    drafts, _ = base.graph(log,"draft verify",slots)
    from bench import mixed, split16
    split16.proof(log,drafts)
    from bench import recent
    recent.check(log,drafts)
    mixed.proof(log,drafts)
    large = drafts & set(range(3,9))
    if (sizes != set(range(1,9)) or log.count(occ.READY+' '+MODE+'\n')!=1
            or log.count(occ.PANEL)!=len(occ.SHAPES)
            or any(log.count(f"{occ.PANEL} {n} {w}\n")!=1 for n,w in occ.SHAPES)
            or log.count(occ.dist.ROUTE)!=len(large)
            or any(log.count(f"{occ.dist.ROUTE} {n}\n")!=1 for n in large)
            or log.count(occ.DRAFT)!=2
            or any(log.count(f"{occ.DRAFT} {n}\n")!=1 for n in (1,2))):
        raise ValueError("missing graph receipts")
    down=panel.sector_down.check(log)
    joined=panel.jg.graphs.proof(log,down,panel.jg.SELECTED)
    occ.dense_m32.audit(log)
    occ.stack.audit(log)
    return dict(pools,sector=down,joined=joined)


def audit(lines, policy, slots, *, require_full=True):
    arm(policy, slots)
    counts = base.audit(lines, policy, slots, require_full=require_full)
    if any(s["graph_calls"] != s["calls"] for s in counts["by_owners"].values()):
        raise ValueError("target verification left captured graph")
    if (any(s['useful']>s['rows'] for s in counts['by_owners'].values())
            or MODE=='tails' and any(s['rows']!=s['calls']*int(n)*(8 if int(n)<=2 else 4)
                                    for n,s in counts['by_owners'].items())):
        raise ValueError("incorrect work or cap")
    return counts
