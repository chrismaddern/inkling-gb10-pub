import subprocess as sp, json
from pathlib import Path
from bench import paired
IDLE_CHECK = '''from urllib.request import urlopen
import re
with urlopen('http://127.0.0.1:18888/metrics', timeout=7) as response:
    rows = re.findall(r'^(sglang:num_running_reqs|sglang:num_queue_reqs)(?:\\{[^}]*\\})?\\s+(\\S+)$',
                      response.read(1<<20).decode(), re.M)
assert len({k for k, _ in rows}) == 2 and all(float(v) == 0 for _, v in rows), rows
'''

def call(*args, **kwargs):
    return sp.run(args, check=True, **kwargs)

def inspect(arm):
    name = f'inkling-gb10-lab-{arm}'
    info = json.loads(call('docker', 'inspect', name, capture_output=True, timeout=10).stdout)[0]
    sources = {m['Destination']: Path(m['Source']) for m in info['Mounts']}
    if (info['Name'] != '/' + name or sources.get('/opt/inkling-bench') != paired.ROOT or
            info['HostConfig']['NetworkMode'] != 'none'):
        raise ValueError('not an isolated qualification container from this checkout')
    return name, info

def retire(arm, out):
    name, info = inspect(arm)
    if info['State']['Running']:
        call('docker', 'exec', '-e', 'PYTHONPATH=/opt/inkling-bench', name,
             'python3', '-c', IDLE_CHECK, timeout=15)
        call('docker', 'stop', '--timeout', '25', name, timeout=40)
    with out.open('xb') as f:
        call('docker', 'logs', '--timestamps', name, stdout=f, stderr=sp.STDOUT, timeout=15)
    call('docker', 'rm', name, timeout=15)

def empty_gpu():
    if call('nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader',
            capture_output=True, timeout=10).stdout.strip():
        raise ValueError('GPU has a compute process; no qualification started')
