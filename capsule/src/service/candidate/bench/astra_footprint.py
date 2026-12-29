"""Small host-side samples between phases. Never record command lines or PIDs."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess

KEYS = (
    "MemTotal",
    "MemFree",
    "MemAvailable",
    "Active(file)",
    "Inactive(file)",
    "Cached",
    "Buffers",
    "Shmem",
    "SReclaimable",
    "KReclaimable",
    "SUnreclaim",
    "AnonPages",
    "SwapFree",
    "SwapTotal",
)


def file_estimate(stats):
    return stats["Cached"] + stats["Buffers"] - stats["Shmem"] + stats["SReclaimable"]


def totals(tasks, root, gpu):
    own = set()
    if root is not None:
        if not any(p == root for p, _, _, _ in tasks):
            raise ValueError("missing container process")
        own.add(root)
        while True:
            children = {p for p, parent, _, _ in tasks if parent in own} - own
            if not children:
                break
            own.update(children)
    result = {"gpu": len(gpu), "foreign": len(set(gpu) - own)}
    for label, take in [("owned", True), ("other", False)]:
        group = sorted(
            (
                [name, rss]
                for pid, _, name, rss in tasks
                if (pid in own) == take and rss > 0
            ),
            key=lambda p: -p[1],
        )
        result[label + "_rss"] = sum(x[1] for x in group)
        result["largest_" + label] = group[:5]
    return result


def sample(container=None):
    def capture(*args):
        return subprocess.check_output(
            args, stderr=subprocess.PIPE, text=True, timeout=8
        ).strip()

    root = (
        int(capture("docker", "inspect", "--format", "{{.State.Pid}}", container))
        if container
        else None
    )
    if root is not None and root <= 1:
        raise ValueError("service not live")
    mem = {
        s.split(":")[0]: int(s.split()[1])
        for s in Path("/proc/meminfo").read_text().splitlines()
        if s.split(":")[0] in KEYS
    }
    if len(mem) != len(KEYS):
        raise ValueError("missing memory counters")
    tasks = []
    for s in capture("ps", "-e", "-o", "pid=,ppid=,rss=,comm=").splitlines():
        pid, ppid, rss, label = s.split(maxsplit=3)
        name = re.sub("[^a-zA-Z0-9_.:-]", "_", label)[:15]
        tasks.append((int(pid), int(ppid), name, int(rss)))
    gpu = [
        int(s)
        for s in capture(
            "nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"
        ).splitlines()
    ]
    info = totals(tasks, root, gpu)
    if info["foreign"]:
        raise ValueError("another or unidentified GPU client")
    return dict(mem=mem, file_estimate_kib=file_estimate(mem), **info)
