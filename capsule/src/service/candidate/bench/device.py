"""GPU-less preflight and isolated on-device measurement for the checked launcher."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import selectors
import subprocess as sp
import time

from adaptive import IMAGE, MAX_WIDTH, MODES, MOE_TILES, TABLE_NAME, WIDTH, render
from bench.paired import ROOT, canonical
from bench.prefill_parity import check_prefill_profile

READY = b'The server is fired up and ready to roll!'
CLIENT = '/opt/inkling-bench'


def run(*args, **kwargs):
    return sp.run(args, check=True, **kwargs)


def docker_exec(name, *args, **kwargs):
    # Ignore the serving overlays in the client process: none are needed to
    # collect native token IDs, and importing them twice can patch the server.
    return run('docker', 'exec', '-e', f'PYTHONPATH={CLIENT}', name, *args, **kwargs)


def preflight(model):
    image_meta = json.loads(run('docker', 'image', 'inspect', IMAGE, capture_output=True).stdout)[0]
    if (image_meta['Os'], image_meta['Architecture']) != ('linux', 'arm64'):
        raise ValueError('unexpected operating system or runtime architecture')
    # No GPU and no network access while verifying the assembled image and
    # applying its own parser to flags without importing weights or launching.
    common = ('docker', 'run', '--rm', '--pull=never', '--network', 'none', '--cap-drop', 'ALL',
              '--user', f'{os.getuid()}:{os.getgid()}',
              '--security-opt', 'no-new-privileges', '-v', f'{ROOT}:{CLIENT}:ro',
              '-v', f'{model}:/opt/model:ro', '-e', f'PYTHONPATH={CLIENT}',
              '--entrypoint', 'python3', IMAGE)
    run(*common, '-c', 'from pathlib import Path; from bench.paired import tokenizer; '
        'print(tokenizer(Path("/opt/model"))[-1])', timeout=60)
    flags = run(*common, '-m', 'sglang.launch_server', '--help', stdout=sp.PIPE, timeout=90).stdout
    for flag in (b'--kv-cache-dtype', b'--speculative-use-block-verification',
                 b'--speculative-dspark-sps-table-path', b'--cuda-graph-max-bs-decode',
                 b'--max-prefill-tokens', b'--disable-radix-cache'):
        if flag not in flags:
            raise ValueError(f'pinned image CLI is missing {flag.decode()}')
    print(canonical({'image_config': image_meta['Id'], 'architecture': 'arm64', 'preflight': 'passed'}))


def wait_ready(name, started, timeout, log):
    with sp.Popen(('docker', 'logs', '--follow', name), stdout=sp.PIPE, stderr=sp.STDOUT) as proc:
        try:
            deadline = started + timeout * 10**9
            with selectors.DefaultSelector() as sel, log.open('xb') as out:
                sel.register(proc.stdout, selectors.EVENT_READ)
                tail = b''
                while (remaining := (deadline - time.monotonic_ns()) / 10**9) > 0 and sel.select(remaining):
                    data = os.read(proc.stdout.fileno(), 65536)
                    if not data:
                        raise ValueError('server exited before its warmup completed')
                    out.write(data)
                    if READY in tail + data:
                        return time.monotonic_ns() - started
                    tail = (tail + data)[-len(READY):]
            raise TimeoutError('server warmup not complete before the startup deadline')
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except sp.TimeoutExpired:
                proc.kill()


