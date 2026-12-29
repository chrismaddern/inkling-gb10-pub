# Reproduce Projected Far v2 on one Spark

Use the [measured engine](https://github.com/chrismaddern/inkling-gb10-pub/tree/656d561baf323ad3fa81e054e68e21ae187f4c70) and [SparkModelBench Protocol 5](https://github.com/Enntity/sparkmodelbench/tree/7795f1059db6fe66ace5d42981002f9770a76063). The external client measures one process across seven lanes and four capability probes. The [serial reference](RUN.md#independent-check) runs afterward to check every native ID and detailed stop.

## Before serving

1. [Check out the measured revision](README.md#check-out-the-measured-revision), [build the service](DEPENDENCIES.md) and [rehearse both arms](RUN.md). Preserve the rehearsal separately. Use a dedicated single-user machine. The endpoint and trial appear in the local client's process arguments.
2. Prepare two shells on that host. In the **server shell**, keep `RELEASE`, `OUT`, `SEAL`, `PROOF` and `EXT` from the build. Choose a fresh, empty 0700 `WORK` directory on local disk. Repeat the configuration block in [RUN.md](RUN.md#local-configuration) with **`requests=1024, seconds=7200`** in place of `requests=7, seconds=300`. Keep `--prove-four`. Both processes must start with fresh compiler directories and no prior request state.
3. In the **client shell**, set `RELEASE`, `CONFIG` and `OUTPUT` to the same absolute physical paths as the server. Keep this guide on `main` available alongside the detached checkout. Neither benchmark files nor evidence may be mounted into the service. The following commands create a separate client directory next to `OUTPUT`, outside Git and all service inputs. Run them in order with Bash and no shell tracing.

## Client setup

Use an independent checkout of the official client. Verify the pins and prepare the [quality runtime](https://github.com/Enntity/rigmark-quality/blob/818ce2781b8e2dd060f77154655abf9dcea4441f/quality_suite/Dockerfile) before starting the candidate.

```sh
set +x
set -eu
umask 077
REVISION=656d561baf323ad3fa81e054e68e21ae187f4c70
test "$(git -C "$RELEASE" rev-parse HEAD)" = "$REVISION"
test -z "$(git -C "$RELEASE" status --porcelain)"
test -d "$OUTPUT"
test -f "$CONFIG"
CLIENT="$(mktemp -d "$(dirname "$OUTPUT")/client.XXXXXXXX")"
SUITE="$CLIENT/suite"
RESULTS="$CLIENT/run"
APPLIANCE="$CLIENT/appliance.json"
mkdir "$CLIENT"/{bin,config,tmp,owned}
git clone https://github.com/Enntity/sparkmodelbench.git "$SUITE"
cd "$SUITE"
git checkout --detach 7795f1059db6fe66ace5d42981002f9770a76063
git submodule update --init --recursive
test "$(git -C upstream/rigmark rev-parse HEAD)" = 946394fa53db83a6865f6e3ae56594e1c299fb2a
test "$(git -C upstream/rigmark-quality rev-parse HEAD)" = 818ce2781b8e2dd060f77154655abf9dcea4441f
test -z "$(git status --porcelain)"
sha256sum -c - <<'PINS'
82973223b9a26cefca44ace69b6c1040249828cd6e683075901f965994a2c105  run.py
37e8267867c5a89a424bd880602eef42e55e4cab9c593a2067ab85bae7ad4664  protocol.json
aa6fc5bb280436818f1ff2a89cc7aa96a752c5484143027e793bc24817de0348  upstream/rigmark-quality/quality_suite/Dockerfile
PINS
TAG=rigmark-quality-runtime:0.4
/usr/bin/docker build -t "$TAG" upstream/rigmark-quality/quality_suite
JUDGE_IMAGE="$(/usr/bin/docker image inspect --format '{{.Id}}' "$TAG")"
printf '%s\n' "$JUDGE_IMAGE" > "$CLIENT/judge-image"
```

The recorded judge image ID was `sha256:4a883c3e6fc859bae10a3947c936028425421bedf7e7b0b1073342ca14d9752c`. Record the actual ID and any difference. A new Dockerfile build may resolve newer packages. The [judge wrapper](#judge-wrapper) below pins the local image ID, disables pulls, selects runc, tracks container IDs and applies the same 128-process, 2 GiB and two-CPU limits to gofmt. It leaves upstream checks and scoring intact.

### Prepare the two client files

The following block extracts the [appliance settings](#appliance-settings) and [judge wrapper](#judge-wrapper) from this guide. Review both before running. Use a full clone as in the README. Read the guide from `origin/main` in that clone. The service continues to run at `656d561`.

```sh
git -C "$RELEASE" show origin/main:BENCHMARK.md > "$CLIENT/guide.md"
python3 -IBS - "$CLIENT" <<'PY'
from hashlib import sha256
from pathlib import Path
import json, sys
client = Path(sys.argv[1])
guide = (client / "guide.md").read_text(encoding="utf-8")
def block(language):
    marker = "\n" + chr(96) * 3 + language + "\n"
    body, = guide.split(marker)[1:]
    return body.split("\n" + chr(96) * 3 + "\n", 1)[0].encode() + b"\n"
metadata, guard = block("json"), block("python")
assert json.loads(metadata)["build_revision"] == "656d561baf323ad3fa81e054e68e21ae187f4c70"
assert sha256(guard).hexdigest() == "ebf77a9310807db6c74a354eb597ee8afae921689f5c51629c16ecbdd9447787"
for file, data in [(client / "appliance.json", metadata), (client / "bin/docker", guard)]:
    with file.open("xb") as f:
        f.write(data)
(client / "bin/docker").chmod(0o500)
PY
```

Check `$APPLIANCE` against the actual machine, clock policy, image, hashes, settings and competing traffic. Update it for your environment before registration. A material change requires its own build identity and evidence.

### Register the trial

Use one new random trial. Record the order, settings and hashes before starting. Preserve failures. Never choose a trial based on performance.

```sh
cd "$SUITE"
test ! -e "$CLIENT/trial"
python3 -IBS - "$CLIENT/trial" <<'PY'
import secrets, sys
with open(sys.argv[1], "x") as f:
    f.write(secrets.token_hex(12))
PY
TRIAL="$(cat "$CLIENT/trial")"
(
  set -C
  {
    date -u
    git rev-parse HEAD
    git submodule status
    printf '%s\n' "$REVISION" 'low / concurrency c4 fidelity decode needles quality prefill'
    sha256sum "$CLIENT"/{trial,judge-image,guide.md,bin/docker} "$APPLIANCE" "$CONFIG" run.py protocol.json
  } > "$CLIENT/registration"
)
```

## Run the benchmark

In the **server shell**, run the asset check, render and serve commands in [RUN.md](RUN.md#local-configuration) with the new config. Wait for the endpoint. Leave the process in the foreground. Skip the synthetic exercise entirely for this pair.

In the **client shell**, use the following once. The original client had a 7,100-second wall limit. A clean environment prevents inheritance of credentials, proxy routes and Python settings. All timed requests go directly to the loopback service.

```sh
cd "$SUITE"
test -s "$OUTPUT/candidate/endpoint"
test ! -e "$OUTPUT/candidate/finish"
test -d "$OUTPUT/candidate/http"
test -z "$(ls -A "$OUTPUT/candidate/http")"
test "$(git rev-parse HEAD)" = 7795f1059db6fe66ace5d42981002f9770a76063
test "$(git -C "$RELEASE" rev-parse HEAD)" = "$REVISION"
test "$(/usr/bin/docker image inspect --format '{{.Id}}' "$TAG")" = "$JUDGE_IMAGE"
test ! -e "$RESULTS"
mkdir "$CLIENT/started"
env -i HOME="$CLIENT" PATH="$CLIENT/bin:/usr/bin:/bin" TMPDIR="$CLIENT/tmp" \
  DOCKER_CONFIG="$CLIENT/config" DOCKER_HOST=unix:///var/run/docker.sock \
  JUDGE_IMAGE="$JUDGE_IMAGE" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
  GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null NO_PROXY='*' \
  timeout --kill-after=12s 7100s python3 -B run.py --base-url "$(cat "$OUTPUT/candidate/endpoint")" \
  --model Inkling-2-Mini --metadata "$APPLIANCE" --effort low \
  --lanes concurrency c4 fidelity decode needles quality prefill \
  --comparison-id sparkmodelbench-v1 --trial "$TRIAL" --out "$RESULTS" \
  --capabilities Inkling-2-Mini --build-revision "$REVISION" \
  --skip-feature vision --skip-feature context > "$CLIENT/upstream.log" 2>&1
test ! -e "$CLIENT/guard-failed"
test -n "$(ls -A "$CLIENT/owned")"
test "$(/usr/bin/docker image inspect --format '{{.Id}}' "$TAG")" = "$JUDGE_IMAGE"
test -z "$(/usr/bin/docker ps -aq --filter 'name=^/rigmark-quality-')"
(cd "$RESULTS" && sha256sum -c SHA256SUMS)
```

## Check completeness and close the candidate

Preserve failed tasks and unsuccessful probes. Verify each attempt against its original record. A failure to finish the run, missing files, a changed image or an inconsistent receipt invalidates the pair. Keep all evidence, use controlled shutdown and check clean retirement before any new attempt.

Run this block only after the client and manifest checks above succeed. It checks coverage independently of scores, then atomically installs the private finish file. The candidate must still be running.

```sh
python3 -IBS - "$CLIENT" "$OUTPUT" "$REVISION" "$JUDGE_IMAGE" <<'PY'
from hashlib import sha256
from pathlib import Path
import json, os, sys
client, output = map(Path, sys.argv[1:3])
revision, image = sys.argv[3:]
root, candidate = client / "run", output / "candidate"
def read(path):
    return json.loads(path.read_bytes())
def digest(path):
    return sha256(path.read_bytes()).hexdigest()
r = read(root / "result.json")
c = read(root / "capabilities.json")
p = read(client / "suite/protocol.json")
model = "Inkling-2-Mini"
lanes = "concurrency c4 fidelity decode needles quality prefill".split()
assert r["model"] == model and r["protocol"] == p and r["errors"] == {}
assert r["suite"] == "7795f1059db6fe66ace5d42981002f9770a76063"
assert r["upstreams"] == {"rigmark":"946394fa53db83a6865f6e3ae56594e1c299fb2a",
                          "rigmark-quality":"818ce2781b8e2dd060f77154655abf9dcea4441f"}
assert r["effort"] == "low" and r["portable"] is False
assert r["trial"] == (client / "trial").read_text()
assert r["comparison_id"] == "sparkmodelbench-v1"
assert r["requested"] == list(r["lanes"]) == lanes and all(r["lanes"].values())
assert r["appliance"] == read(client / "appliance.json")
assert c["build_revision"] == r["appliance"]["build_revision"] == revision
assert c["result_sha256"] == digest(root / "result.json") and c["profile"] == model
assert set(c["checks"]) == {"text","chat","tools","reasoning"} and all(c["checks"].values())
names = {"CARD.md","result.json","rigmark.json","concurrency.json","fidelity.json",
         "needles.json","capabilities.json"}
names.update(f"c4-{i}.json" for i in range(p["c4"]["repetitions"] + 1))
names.update(f"prefill-{d}.json" for d in p["prefill_depths"])
assert len(p["quality_tasks"]) == 12 and list(r["lanes"]["quality"]) == p["quality_tasks"]
for task, summary in r["lanes"]["quality"].items():
    name = f"quality/{model}-{task}.json"
    names.add(name)
    q = read(root / name)
    assert q["task"] == task and q["steps"] == len(q["events"]) > 0
    assert q["runtime_image_id"] == image and q["requested_model"] == model
    assert q["model_match"] and q["observed_models"] == [model] * q["steps"]
    assert summary["passed"] == q["artefact_passed"] and summary["finished"] == q["conversation_finished"]
    assert summary["tokens"] == sum(e["usage"]["completion_tokens"] for e in q["events"])
lines = (root / "SHA256SUMS").read_text().splitlines()
assert len(lines) == len(names) == 28
assert set(lines) == {digest(root / f) + "  " + f for f in names}
assert {str(f.relative_to(root)) for f in root.rglob("*") if f.is_file()} == names | {"SHA256SUMS"}
assert not (client / "guard-failed").exists() and (candidate / "endpoint").is_file()
assert not os.path.lexists(candidate / "finish")
os.umask(0o077)
with (client / "closing").open("xb") as f:
    f.write(b"complete\n")
(client / "closing").rename(candidate / "finish")
PY
```

In the **server shell**, wait for the process to exit normally and print its digest. Run [replay and check](RUN.md#independent-check) with the same config, service inputs and `--prove-four`. The serial arm must report zero reuse and match every output ID and detailed finish record. Keep both arm digests and the original client bundle. The external run has its own `SHA256SUMS` in place of the rehearsal's synthetic report.

See the [measurement record](REVIEW.md) for the v2 identities. Keep actual endpoint addresses, client workspaces and raw results outside this repository. Follow [current submission rules](https://github.com/Enntity/sparkmodelbench/blob/main/SUBMISSIONS.md) when preparing a new benchmark submission.

## Appliance settings

<details>
<summary>Metadata for the measured configuration</summary>

```json
{
  "build_revision": "656d561baf323ad3fa81e054e68e21ae187f4c70",
  "c4_settings": "trial salt, enable_thinking false, ignore_eos true, omitted effort defaults to zero",
  "competing_traffic": "none",
  "concurrency_settings": "low effort, comparison-id nonces",
  "context_limit": 1048576,
  "context_qualification": "Configured 1048576. Support limited to 262144 pending separate evidence.",
  "default_reasoning_effort": 0,
  "drafter": "DFlash2 with bounded local history, up to eight rows per owner, sixteen shared",
  "export": "1e008f6201380d678ff1e9f1223cab0caf599366381e0fdfdc9b86f93eac89c7",
  "global_prefill": "static-far BF16 4096..12288, isolated synthetic startup",
  "gpu_clock_policy": "unknown",
  "hardware": "1x NVIDIA DGX Spark GB10, 128 GB unified",
  "highseed_sha256": "5069728f068c24047b763fd9550d8d4a08526464af77298a7878b39e411cd581",
  "image_reference": "lmsysorg/sglang@sha256:ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf",
  "kv_cache_dtype": "BF16",
  "model": "thinkingmachines/Inkling-2-Mini",
  "model_revision": "b85c3cfa615fc413cc9af3379f491b963f3b586a",
  "policy": "fixed8",
  "prefix_cache": "one explicitly salted text prefix at original cuts, 3 GiB retained tensors, per-process, pressure fallback, no logits, answers or sampling state",
  "profile": "sector16",
  "projected_prompt": "BF16 prompt draft KV, explicit same-salt complete cuts, no generated state",
  "prompt_scoring": "native full-head prefill logits, log probability generation capped at one token",
  "quantisation": "native checkpoint",
  "reasoning": "explicit low 0.2, zero does not forbid reasoning",
  "scheduler": "4 slots, serial prefill, 12288 maximum, individual greedy SWA cuts",
  "service_sha256": "4a65da98e9a4d4b3ab0b106ce735080abb7dbf78df0ee07da300ba76ae383c32",
  "serving_engine": "Projected Far (SGLang), loopback streaming relay, isolated quality judge",
  "serving_image": "sha256:562da78087e2b2cdd20e57c8129f716f312e404481d5f961564d5b9bbe3f93ec",
  "stack_revision": "88cb5ab174a088b7869509d0d1c8bb40b5ec35f1",
  "target_backing": "growing global KV in 65536-row increments",
  "topology": "single GB10, TP1/EP1",
  "verification": "greedy, no expert trimming, Joined sparse projections, Highseed vocabulary screening",
  "vision": "disabled"
}
```

</details>

## Judge wrapper

<details>
<summary>Exact client-side Docker wrapper used for the quality tasks</summary>

```python
#!/usr/bin/python3 -I
"""Restrict the official judge's Docker CLI to its exact offline runtime operations."""
import os
from pathlib import Path
import re
import subprocess
import sys

BIN='/usr/bin/docker'
TAG='rigmark-quality-runtime:0.4'
NAME=r'rigmark-quality-[0-9a-f]{12}'


def guard(ok):
    if not ok:
        raise ValueError('outside the pinned offline judge contract')


def command(args,image,temporary,owned):
    guard(re.fullmatch(r'sha256:[a-f0-9]{64}',image))
    inspect=['image','inspect','--format','{{.Id}}',TAG]
    if args==inspect:
        return args
    if args[:2]==['rm','-f']:
        guard(len(args)==3 and re.fullmatch(NAME,args[2]))
        cid=owned/args[2]
        guard(cid.is_file() and not cid.is_symlink())
        value=cid.read_text().strip()
        guard(re.fullmatch('[a-f0-9]{64}',value))
        return ['rm','-f',value]
    guard(args[:1]==['run'] and args.count(TAG)==1 and args.count('-v')==1)
    start=args.index('-v')
    prefix=args[1:start]
    tail=args[start+2:]
    guard(tail[:3]==['-w','/workspace',TAG])
    pos=args[start+1].split(':')
    guard(len(pos)==3 and pos[1]=='/workspace')
    src=Path(pos[0])
    guard(src.resolve(strict=True)==src and src.is_relative_to(temporary)
          and src.is_dir() and src!=temporary)
    flags=['--network=none','--read-only','--cap-drop=ALL','--security-opt=no-new-privileges']
    extra=['--pull=never','--runtime=runc']
    if pos[2]=='rw':
        guard(prefix[:1]==['--name'] and re.fullmatch(NAME,prefix[1]))
        guard(prefix[2:]==flags+['--pids-limit=128','--memory=2g','--cpus=2',
            f'--user={os.getuid()}:{os.getgid()}','--tmpfs=/tmp:rw,exec,nosuid,nodev,size=768m,mode=1777',
            '-e','HOME=/tmp','-e','GOCACHE=/tmp/go-cache','-e','GOPROXY=off',
            '-e','GOTOOLCHAIN=local','-e','GOSUMDB=off'])
        guard(len(tail)==6 and tail[3:5]==['/bin/sh','-c'])
        extra+=['--cidfile',str(owned/prefix[1])]
    else:
        guard(pos[2]=='ro' and prefix==['--rm',*flags,'--user=1000:1000']
              and tail[3:5]==['gofmt','-l'] and len(tail)==7)
        extra+=['--pids-limit=128','--memory=2g','--cpus=2']
    return ['run',*extra,*args[1:start+4],image,*tail[3:]]


def main():
    home=Path(os.environ['HOME'])
    image=os.environ['JUDGE_IMAGE']
    result=command(sys.argv[1:],image,Path(os.environ['TMPDIR']),home/'owned')
    actual=subprocess.check_output([BIN,'image','inspect','--format','{{.Id}}',TAG],text=True).strip()
    guard(actual==image)
    os.execv(BIN,[BIN,*result])


if __name__=='__main__':
    try:
        main()
    except Exception:
        (Path(os.environ['HOME'])/'guard-failed').touch()
        raise
```

</details>
