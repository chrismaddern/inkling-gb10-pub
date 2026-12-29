"""Private host-side gate after graph capture, before sending any test request."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess

MIN_KIB = 12 * 1024 * 1024
WARN = re.compile(r"out of memory|oom-kill|Xid|NVRM:.*fail", re.IGNORECASE)


def available(mem, log):
    entries = re.findall(r"^MemAvailable:\s+(\d+) kB$", mem, re.MULTILINE)
    if len(entries) != 1 or int(entries[0]) < MIN_KIB:
        raise RuntimeError("insufficient or unknown free system memory after warmup")
    if WARN.search(log):
        raise RuntimeError("driver or memory warning; retire before inference")
    return int(entries[0])


def journal(*args):
    proc = subprocess.run(
        ["journalctl", "-k", "-b", "0", "-q", "--no-pager", "-o", "cat", *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=8,
    )
    if proc.returncode or proc.stderr.strip():
        raise RuntimeError("cannot verify recent kernel history")
    return proc.stdout.decode("utf-8", "replace")


def probe():
    # Check readability even when the recent window is empty. Refuse a
    # truncated window rather than treating absent evidence as clearance.
    if not journal("-n", "1").strip():
        raise RuntimeError("kernel history unavailable")
    recent = journal("--since", "15 min ago", "-n", "2049")
    if len(recent.splitlines()) > 2048:
        raise RuntimeError("kernel history too large for a bounded check")
    return available(Path("/proc/meminfo").read_text(), recent)


def guarded(wait, check=probe):
    def ready(*args, **kwargs):
        elapsed = wait(*args, **kwargs)
        memory = check()
        print("Post-warmup check passed; available KiB", memory, flush=True)
        return elapsed

    return ready
