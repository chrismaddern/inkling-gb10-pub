"""Bounded pressure hold, independent of driver, swap and free-memory retirement."""

from __future__ import annotations
import json
import select
import subprocess
import time
from pathlib import Path
from bench import astra_startup, pressure


def sample():
    mem = astra_startup.probe()
    stats = {
        s.split(":")[0]: int(s.split()[1])
        for s in Path("/proc/meminfo").read_text().splitlines()
        if s.startswith(("SwapTotal:", "SwapFree:", "MemAvailable:", "MemFree:"))
    }
    psi = {
        s.split()[0]: dict(x.split("=") for x in s.split()[1:])
        for s in Path("/proc/pressure/memory").read_text().splitlines()
    }
    d = dict(
        t=time.monotonic(),
        mem=min(mem, stats["MemAvailable"]),
        free=stats["MemFree"],
        vm={
            line.split()[0]: int(line.split()[1])
            for line in Path("/proc/vmstat").read_text().splitlines()
            if line.split()[0]
            in ("compact_stall", "compact_fail", "pgscan_direct", "pswpout")
        },
        swap=stats["SwapTotal"] - stats["SwapFree"],
        avg=float(psi["some"]["avg10"]),
        full=int(psi["full"]["total"]),
    )
    return d


def hold():
    # Observe a full minute of kernel warnings. Either a warning or a journal
    # error terminates the hold early and rejects the request. Re-read the full
    # fifteen-minute history independently before the next admission.
    with subprocess.Popen(
        [
            "journalctl",
            "-k",
            "-b",
            "0",
            "-f",
            "--no-pager",
            "-q",
            "-n",
            "0",
            "-o",
            "cat",
            "--grep",
            astra_startup.WARN.pattern,
            "--case-sensitive=no",
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    ) as view:
        try:
            if select.select([view.stdout], [], [], 61)[0]:
                raise RuntimeError("kernel warning or journal failure")
        finally:
            view.terminate()
            view.wait(timeout=5)


def screen(d, first):
    # Never reset cumulative accounting during the observation interval.
    pressure.clear(d, first)
    if d["free"] < 2 << 20:
        raise RuntimeError("insufficient immediately free memory")


def needed(d, first, base):
    screen(d, first)
    if first is None:
        return False
    delta = d["full"] - base["full"]
    if delta < 0 or d["t"] < base["t"]:
        raise RuntimeError("bad counter")
    if d["avg"] >= 0.02 or delta >= 5000:
        if base != first:
            raise RuntimeError("recurrent memory pressure")
        return True
    return False


def admit(d, first, base, after):
    if needed(d, first, base):
        if (
            not after
            or after["t"] - d["t"] < 60
            or after["avg"] != 0
            or after["full"] != d["full"]
            or after["swap"] > d["swap"]
        ):
            raise RuntimeError("not quiescent")
        screen(after, first)
        return True
    if after:
        raise RuntimeError("unexpected cooldown")
    return False


def check(out):
    first = base = None
    path = out / "quiet.json"
    assert not path.exists()

    def probe():
        nonlocal first, base
        d = sample()
        after = None
        with path.open("a") as fp:
            print(json.dumps(d, allow_nan=False), file=fp, flush=True)
            if needed(d, first, base):
                hold()
                after = sample()
                print(
                    json.dumps({"clearance": after}, allow_nan=False),
                    file=fp,
                    flush=True,
                )
        if admit(d, first, base, after):
            base = after
        if first is None:
            first = base = d
        return (after or d)["mem"]

    return probe


def verify(out, mem):
    logs = iter(
        json.loads(line) for line in (out / "quiet.json").read_text().splitlines()
    )
    base = first = None
    values = []
    pause = 0
    for d in logs:
        after = next(logs)["clearance"] if needed(d, first, base) else None
        if admit(d, first, base, after):
            pause = after["t"] - d["t"]
            base = after
        if not first:
            first = base = d
        values.append((after or d)["mem"])
    assert mem and mem == values
    return dict(
        hold_s=pause, full_us_delta=d["full"] - first["full"], min_kib=min(values)
    )
