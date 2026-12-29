# One local candidate and one independent replay

Use a trusted single-user DGX Spark with Linux ARM64, a non-root account, working GPU access via Docker, kernel journal access and a dedicated reservation. The process must be able to read system memory, pressure and GPU state. Keep idle-device checks and ample free memory. The candidate and serial control run one at a time.

First complete the [offline rebuild](README.md#rebuild-without-hardware) and [external checks](DEPENDENCIES.md). Keep the checkout and all inputs immutable. Require a pre-existing ordinary, user-owned lock file at `$HOME/.local/state/inkling-gb10/pi-exclusive.lock`. Coordinate its use with other owners. The driver obtains the lock. Never run through an admission failure.

The host needs at least 70 GiB of **MemFree** both before and after hashing all assets. MemAvailable is a different counter. Check for other running containers, stale lab containers, other GPU processes, pressure and kernel warnings first. The operator reads 15 minutes of recent kernel messages. The child uses the account home and `PATH=/usr/bin:/bin`. The local Docker daemon, Bash, journal tools and NVIDIA utilities must work in that environment without a remote Docker context.

## Local configuration

Use a new private work area. Keep the config, the service root and the following mounts separate. Use physical absolute paths with only ASCII letters, digits, dots, underscores, slashes and hyphens. Keep both the config and the service outside the output directory. `OUTPUT` is a fresh, empty 0700 directory. `CONFIG` is a 0600 JSON file. The host string must match the approved machine's exact hostname. Replace the examples with real values in that file.

```json
{
  "host": "reserved-spark.example",
  "model": "/srv/inputs/model",
  "stack": "/srv/inputs/stack",
  "source": "/srv/inputs/independent_small.py",
  "head": "/srv/inputs/highseed.so",
  "root": "/srv/sessions/fresh",
  "requests": 7,
  "seconds": 300
}
```

To create the same configuration directly from the verified input tree, use the following in a fresh workspace on the reserved host. Check the generated host name against the reservation.

```sh
umask 077
OUTPUT="$WORK/session"
CONFIG="$WORK/config.json"
mkdir "$OUTPUT"
python3 -IBS - "$EXT" "$CONFIG" "$OUTPUT" <<'PYTHON'
from pathlib import Path
import json, socket, sys
ext, config, output = map(Path, sys.argv[1:])
spec = dict(host=socket.gethostname(), root=str(output), requests=7, seconds=300)
for k, name in [('model','model'),('stack','stack'),('source','independent_small.py'),('head','highseed.so')]:
    spec[k] = str(ext/name)
with config.open('x') as f:
    json.dump(spec, f)
PYTHON
```

Run from the checkout with `OUT`, `SEAL` and `PROOF` from the rebuild, `EXT` the verified external input tree, `CONFIG` the path to this config, and `OUTPUT` its `root`. Compare the host and reservation before setting the three explicit live acknowledgements. Set identical values in the client shell.

```sh
umask 077
python3 -IBS "$OUT/proof/verify.py" --seal "$PROOF" --assets "$EXT"
python3 -IBS "$OUT/service/run.py" render --seal "$SEAL" --config "$CONFIG" --prove-four
export INKLING_APPROVED_HOST="$(hostname)"
export INKLING_GPU_WINDOW=1
export INKLING_RANKED_SNAPSHOT=explicitly-approved
python3 -IBS "$OUT/service/run.py" serve --seal "$SEAL" --config "$CONFIG" --prove-four
```

The server stays in the foreground. Allow several minutes for initialization. Each arm starts with its own fresh compiler directory. The configured 300 seconds bounds the request window once the relay opens. Startup, shutdown and independent replay require additional time. In a second local shell, wait for `$OUTPUT/candidate/endpoint`. Do not print, share or proxy the address. Run the client once.

```sh
umask 077
python3 -IBS exercise.py "$OUTPUT"
```

It sends four concurrent chats with 96 generated IDs each, then three serial text prompts of 6,188 input IDs with 32 generated IDs each. The first and second prompts share a fresh explicit salt. The third rotates the salt. The client requires 480 output IDs in total, hit counts 0 / 6,188 / 0 for the serial requests, identical reply and reasoning digests for those three, normal length stops and complete streams. It writes a finish marker only on success.

## Independent check

Wait for the service to exit normally. Use only the 64 hex digits following each arm name. Keep the printed candidate digest as `CANDIDATE`. Run the independent reference with unchanged inputs and configuration. After successful retirement keep the second digest as `COLD`.

```sh
python3 -IBS "$OUT/service/run.py" replay --seal "$SEAL" --config "$CONFIG" \
  --prove-four --reference-pin "$CANDIDATE"
python3 -IBS "$OUT/service/run.py" check --seal "$SEAL" --config "$CONFIG" \
  --prove-four --reference-pin "$CANDIDATE" --cold-pin "$COLD"
```

The stricter check requires real simultaneous progress, unequal allocation, joint batches, actual specialized global attention and a credited restoration. It checks native IDs, detailed stops, request identities and zero independent reuse. A rejection or missing receipt is a failed attempt. Allow controlled shutdown, check for a clean device and examine local evidence before a new attempt. The two arm digests exclude the external client report. Record its independent digest with `sha256sum "$OUTPUT/client.json"`. Preserve failures. A failed attempt may leave compiler scratch in the output directory. Start each retry with a fresh output and config. Keep HTTP archives, endpoints, request state, logs and compiler scratch out of Git.
