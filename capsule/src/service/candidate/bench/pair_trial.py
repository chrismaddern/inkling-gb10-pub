import json, threading
from pathlib import Path
from bench import paired
def save(path, data):
    with path.open("x") as f:
        print(paired.canonical(data), file=f)

def load(path):
    return json.loads(path.read_bytes())

class Memory:
    def __init__(self):
        self.stop = threading.Event()
        self.low = {}
        self.count = 0
        self.complete = False

    def watch(self):
        while True:
            d = {
                s.split(":")[0]: int(s.split()[1])
                for s in Path("/proc/meminfo").read_text().splitlines()
                if s.startswith(("MemAvailable:", "MemFree:", "MemTotal:"))
            }
            assert len(d) == 3
            for k, v in d.items():
                self.low[k] = min(v, self.low.get(k, v))
            self.count += 1
            if self.stop.wait(0.05):
                break
        self.complete = True

    def result(self):
        assert self.complete and self.count > 1
        return dict(
            kib=self.low,
            samples=self.count,
            peak_unavailable_kib=self.low["MemTotal"] - self.low["MemAvailable"],
        )
