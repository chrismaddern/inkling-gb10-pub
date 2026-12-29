"""Extra paid, pre-connection pressure gates. Never override the journal check."""

from __future__ import annotations
from pathlib import Path
import time
import json
from bench import astra_startup


def clear(d, initial):
    if (
        d["mem"] < (21 if initial else 23) << 20
        or d["avg"] >= 0.10
        or d["swap"] > 65536
        or (
            initial
            and (
                d["swap"] > initial["swap"] + 8192
                or d["full"] > initial["full"] + 50000
            )
        )
    ):
        raise RuntimeError("retire for memory pressure")


def check(out):
    first = None
    path = out / "pressure.jsonl"
    assert not path.exists()

    def probe():
        nonlocal first
        mem = astra_startup.probe()
        stats = {
            s.split(":")[0]: int(s.split()[1])
            for s in Path("/proc/meminfo").read_text().splitlines()
            if s.startswith(("SwapTotal:", "SwapFree:", "MemAvailable:"))
        }
        psi = {
            s.split()[0]: dict(x.split("=") for x in s.split()[1:])
            for s in Path("/proc/pressure/memory").read_text().splitlines()
        }
        d = dict(
            t=time.monotonic(),
            mem=min(mem, stats["MemAvailable"]),
            swap=stats["SwapTotal"] - stats["SwapFree"],
            avg=float(psi["some"]["avg10"]),
            full=int(psi["full"]["total"]),
        )
        with path.open("a") as fp:
            print(json.dumps(d, allow_nan=False), file=fp)
        clear(d, first)
        if not first:
            first = d
        return d["mem"]

    return probe


def verify(out, mem):
    records = [
        json.loads(line) for line in (out / "pressure.jsonl").read_text().splitlines()
    ]
    assert [d["mem"] for d in records] == mem and mem
    for i, d in enumerate(records):
        clear(d, records[0] if i else None)
    return {
        "swap_used_max_KiB": max(d["swap"] for d in records),
        "full_us_delta": records[-1]["full"] - records[0]["full"],
        "max_some10": max(d["avg"] for d in records),
    }
