# Reproduce Projected Far v4 on one Spark

Use the exact frozen checkout and [SparkModelBench Protocol 6](https://github.com/Enntity/sparkmodelbench/tree/9848a42263d57ecdaee5f4553a1171a6ece8ab16). The external client measures one process across seven lanes, the shared answers-v3 capture and five capability probes. The [serial reference](RUN.md#independent-check) runs afterward to check every native ID and detailed stop.

## Before serving

1. [Check out the source](README.md#check-out-the-source), [build the service](DEPENDENCIES.md) and [rehearse both arms](RUN.md). Preserve the rehearsal separately. Use a dedicated single-user machine. The endpoint and trial appear in the local client's process arguments.
2. Prepare two shells on that host. In the **server shell**, keep `RELEASE`, `OUT`, `SEAL`, `PROOF` and `EXT` from the build. Choose a fresh, empty 0700 `WORK` directory on local disk. Repeat the configuration block in [RUN.md](RUN.md#local-configuration) with **`requests=1024, seconds=7200`** in place of `requests=15, seconds=300`. Keep `--prove-four`. Both processes must start with fresh compiler directories and no prior request state.
3. In the **client shell**, set `RELEASE`, `CONFIG` and `OUTPUT` to the same absolute physical paths as the server. Use the guide from the same frozen revision. Neither benchmark files nor evidence may be mounted into the service. The following commands create a separate client directory next to `OUTPUT`, outside Git and all service inputs. Run them in order with Bash and no shell tracing.

## Client setup

Use an independent checkout of the official client. Verify the pins and prepare the [quality runtime](https://github.com/Enntity/rigmark-quality/blob/818ce2781b8e2dd060f77154655abf9dcea4441f/quality_suite/Dockerfile) before starting the candidate.

```sh
set +x
set -eu
umask 077
REVISION="$(git -C "$RELEASE" rev-parse HEAD)"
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
git checkout --detach 9848a42263d57ecdaee5f4553a1171a6ece8ab16
git submodule update --init --recursive
test "$(git -C upstream/rigmark rev-parse HEAD)" = 946394fa53db83a6865f6e3ae56594e1c299fb2a
test "$(git -C upstream/rigmark-quality rev-parse HEAD)" = 818ce2781b8e2dd060f77154655abf9dcea4441f
test -z "$(git status --porcelain)"
sha256sum -c - <<'PINS'
1a50b6aff53c23a250dec5e53975b155aed7d55bc557cb315f688d55511eabc2  run.py
37e8267867c5a89a424bd880602eef42e55e4cab9c593a2067ab85bae7ad4664  protocol5.json
61ad9241b1ca322d2fd10f9c33d19b4277c608b869826b42439a48483cd44d64  protocol.json
2b606a33b19d10b61dfff12f19c5e167d073a6504f311a9738e47bdd9abd65d6  leaderboard/protocol6.py
e0338ceb2b60af06e41cec5da6b099d0eef74d3d646685d27ca97a5c2ad37419  leaderboard/responses.py
63458ed01ae6d2d96f69f71dbde562bc8edb16c2d79304e145aaf38a7d81f3e6  leaderboard/answer_reviews.json
283f4782e776a41c0d7c6500abe080466939d7a268ff686dc72d6ecae20b61b9  leaderboard/references/Inkling-2-Mini-answers-v3.json
dd4fdfb81b74e21d755f1c7c136ad7f48ffe9082e5f776df8aac9183486181d5  leaderboard/references/NemoChonk-Nano-95B-A7B-Preview-answers-v3.json
f34b677d8d259b028e598f2527a7e0a06ef83aed055aeb8096d31e85c2dfc01b  leaderboard/references/Qwen4-35B-A3B-answers-v3.json
aa6fc5bb280436818f1ff2a89cc7aa96a752c5484143027e793bc24817de0348  upstream/rigmark-quality/quality_suite/Dockerfile
PINS
TAG=rigmark-quality-runtime:0.4
/usr/bin/docker build -t "$TAG" upstream/rigmark-quality/quality_suite
JUDGE_IMAGE="$(/usr/bin/docker image inspect --format '{{.Id}}' "$TAG")"
printf '%s\n' "$JUDGE_IMAGE" > "$CLIENT/judge-image"
```

The expected judge image ID is `sha256:4a883c3e6fc859bae10a3947c936028425421bedf7e7b0b1073342ca14d9752c`. Record the actual ID and any difference. A new Dockerfile build may resolve newer packages. The [judge wrapper](#judge-wrapper) below pins the local image ID, disables pulls, selects runc, tracks container IDs and applies the same 128-process, 2 GiB and two-CPU limits to gofmt. It leaves upstream checks and scoring intact.

### Prepare the client files

The following block extracts the [appliance settings](#appliance-settings) and [judge wrapper](#judge-wrapper) from this guide. Review both before running. The extraction also writes the Protocol 6 execution disclosure and substitutes the current commit into the appliance description.

```sh
git -C "$RELEASE" show "$REVISION":BENCHMARK.md > "$CLIENT/guide.md"
python3 -IBS - "$CLIENT" "$REVISION" <<'PY'
from hashlib import sha256
from pathlib import Path
import json, sys
client = Path(sys.argv[1])
guide = (client / "guide.md").read_text(encoding="utf-8")
def block(language):
    marker = "\n" + chr(96) * 3 + language + "\n"
    body, = guide.split(marker)[1:]
    return body.split("\n" + chr(96) * 3 + "\n", 1)[0].encode() + b"\n"
templates, guard = json.loads(block("json")), block("python")
appliance = templates["appliance"]
assert appliance["build_revision"] == "CHECKOUT_REVISION"
appliance["build_revision"] = sys.argv[2]
def packed(data):
    return (json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n").encode()
metadata, execution = packed(appliance), packed(templates["execution"])
assert json.loads(metadata)["build_revision"] == sys.argv[2]
assert sha256(guard).hexdigest() == "ebf77a9310807db6c74a354eb597ee8afae921689f5c51629c16ecbdd9447787"
for file, data in [(client / "execution.json", execution), (client / "appliance.json", metadata), (client / "bin/docker", guard)]:
    with file.open("xb") as f:
        f.write(data)
(client / "bin/docker").chmod(0o500)
PY
```

Check `$APPLIANCE` and `$CLIENT/execution.json` against the actual machine, clock policy, image, hashes, settings and competing traffic. Update it for your environment before registration. A material change requires its own build identity and evidence.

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
    sha256sum "$CLIENT"/{trial,judge-image,guide.md,bin/docker,execution.json} "$APPLIANCE" "$CONFIG" run.py protocol.json
  } > "$CLIENT/registration"
)
```

## Run the benchmark

Inkling uses the official answers-v3 capture in `generation.json`. The runner sends eight ordinary requests twice at each load. Keep the first capture, including missing answers, incomplete pairs and any timing or overlap warnings. A local comparison cannot award review credit. Reference answers are only for the external evaluator and must stay outside the serving process.

In the **server shell**, run the asset check, render and serve commands in [RUN.md](RUN.md#local-configuration) with the new config. Wait for the endpoint. Leave the process in the foreground. Skip the synthetic exercise entirely for this pair.

In the **client shell**, use the following once. The client has a 7,100-second wall limit. A clean environment prevents inheritance of credentials, proxy routes and Python settings. All timed requests go directly to the loopback service.

```sh
cd "$SUITE"
test -s "$OUTPUT/candidate/endpoint"
test ! -e "$OUTPUT/candidate/finish"
test -d "$OUTPUT/candidate/http"
test -z "$(ls -A "$OUTPUT/candidate/http")"
test "$(git rev-parse HEAD)" = 9848a42263d57ecdaee5f4553a1171a6ece8ab16
test "$(git -C "$RELEASE" rev-parse HEAD)" = "$REVISION"
test "$(/usr/bin/docker image inspect --format '{{.Id}}' "$TAG")" = "$JUDGE_IMAGE"
test ! -e "$RESULTS"
mkdir "$CLIENT/started"
env -i HOME="$CLIENT" PATH="$CLIENT/bin:/usr/bin:/bin" TMPDIR="$CLIENT/tmp" \
  DOCKER_CONFIG="$CLIENT/config" DOCKER_HOST=unix:///var/run/docker.sock \
  JUDGE_IMAGE="$JUDGE_IMAGE" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
  GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null NO_PROXY='*' \
  timeout --kill-after=12s 7100s python3 -B run.py --protocol 6 --execution "$CLIENT/execution.json" --base-url "$(cat "$OUTPUT/candidate/endpoint")" \
  --model Inkling-2-Mini --metadata "$APPLIANCE" --effort low \
  --lanes concurrency c4 fidelity decode needles quality prefill \
  --comparison-id sparkmodelbench-v1 --trial "$TRIAL" --out "$RESULTS" \
  --capabilities Inkling-2-Mini --build-revision "$REVISION" \
  --skip-feature context > "$CLIENT/upstream.log" 2>&1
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
g = read(root / "generation.json")
assert r["execution"] == read(client / "execution.json")
assert r["protocol"]["version"] == 6 and "telemetry" in r
assert g["result_sha256"] == digest(root / "result.json") and g["build_revision"] == revision
assert g["probe"] == "answers-v3" and g["family"] == g["model"] == r["model"]
sys.path.insert(0, str(client / "suite"))
from leaderboard import protocol6
entry = dict(id="private-projection", model_family=g["family"], build_revision=revision)
report = protocol6.answers_evidence(root / "generation.json", (root / "result.json").read_bytes(), entry, r)
print(report["status"], report["readiness"], report["errors"])
p = read(client / "suite/protocol.json")
model = "Inkling-2-Mini"
lanes = "concurrency c4 fidelity decode needles quality prefill".split()
assert r["model"] == model and r["protocol"] == p and r["errors"] == {}
assert r["suite"] == "9848a42263d57ecdaee5f4553a1171a6ece8ab16"
assert r["upstreams"] == {"rigmark":"946394fa53db83a6865f6e3ae56594e1c299fb2a",
                          "rigmark-quality":"818ce2781b8e2dd060f77154655abf9dcea4441f"}
assert r["effort"] == "low" and r["portable"] is False
assert r["trial"] == (client / "trial").read_text()
assert r["comparison_id"] == "sparkmodelbench-v1"
assert r["requested"] == list(r["lanes"]) == lanes and all(r["lanes"].values())
assert r["appliance"] == read(client / "appliance.json")
assert c["build_revision"] == r["appliance"]["build_revision"] == revision
assert c["result_sha256"] == digest(root / "result.json") and c["profile"] == model
assert list(c["checks"]) == ["text", "chat", "tools", "reasoning", "vision"] and all(c["checks"].values())
names = {"CARD.md","result.json","rigmark.json","concurrency.json","fidelity.json",
         "needles.json","capabilities.json","generation.json"}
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
assert len(lines) == len(names) == 29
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

See the [build record](REVIEW.md) for the v4 identities. Keep actual endpoint addresses, client workspaces and raw results outside this repository. Follow [current submission rules](https://github.com/Enntity/sparkmodelbench/blob/main/SUBMISSIONS.md) when preparing a new benchmark submission.

## Appliance settings

<details>
<summary>Appliance and execution templates</summary>

```json
{
  "appliance": {
    "build_revision": "CHECKOUT_REVISION",
    "c4_settings": "trial salt, enable_thinking false, ignore_eos true, omitted effort defaults to zero",
    "competing_traffic": "none",
    "concurrency_settings": "low effort, comparison-id nonces",
    "context_limit": 1048576,
    "context_qualification": "Configured 1048576. Support limited to 262144 pending separate evidence.",
    "default_reasoning_effort": 0,
    "draft_mix_sha256": "5d19ce11bed1e9639ea45ebb3d25c6b1dc39f734886c9869167dcd9020439cc4",
    "draft_sha256": "1fc78dcfa2ed65af9457a11fd3c2f82d1f8e864e5cf7d353b6894ec7dd1ce1c4",
    "drafter": "CleanCredit DFlash2 with bounded local history, 16 draft positions solo with request-local vocabulary, 8 in groups, 16 target rows shared, 32 with seven or eight active clients",
    "export": "e81a72ffaa1b1b118276403276f669b776f39e5b1c37c24c803e355da9602258",
    "global_prefill": "static-far BF16 1024..12288, row-local controller at 1024+, isolated synthetic startup",
    "gpu_clock_policy": "unknown",
    "hardware": "1x NVIDIA DGX Spark GB10, 128 GB unified",
    "highseed_sha256": "5069728f068c24047b763fd9550d8d4a08526464af77298a7878b39e411cd581",
    "image_reference": "lmsysorg/sglang@sha256:ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf",
    "kv_cache_dtype": "BF16",
    "model": "thinkingmachines/Inkling-2-Mini",
    "model_revision": "b85c3cfa615fc413cc9af3379f491b963f3b586a",
    "policy": "adaptive shared rows, synthetic q01 singleton controller with active-prefix expert masks",
    "prefix_cache": "one explicitly salted text prefix at original cuts, 3 GiB retained tensors, per-process, pressure fallback, no logits, answers or sampling state",
    "profile": "cleancredit",
    "projected_prompt": "BF16 prompt draft KV, explicit same-salt complete cuts, no generated state",
    "prompt_scoring": "native full-head prefill logits, dense BF16 target projection for output logprobs, at most five alternatives",
    "quantisation": "native checkpoint",
    "reasoning": "explicit low 0.2, zero does not forbid reasoning",
    "scheduler": "8 slots, min-free-slots-delay 1, serial prefill, 12288 maximum, individual greedy SWA cuts",
    "service_sha256": "5a69383c514ba62568d042e1dfa3dd7bf4c4abc11891752bb6a43b381c1272b1",
    "serving_engine": "Projected Far v4 (SGLang), loopback streaming relay, isolated quality judge",
    "serving_image": "sha256:562da78087e2b2cdd20e57c8129f716f312e404481d5f961564d5b9bbe3f93ec",
    "stack_revision": "88cb5ab174a088b7869509d0d1c8bb40b5ec35f1",
    "target_backing": "growing global KV in 65536-row increments",
    "topology": "single GB10, TP1/EP1",
    "verification": "greedy, no expert trimming, Joined sparse projections, Highseed vocabulary screening",
    "vision": "enabled"
  },
  "execution": {
    "activation_pruning": "None. No magnitude threshold.",
    "attention": "Original causal global and sliding attention, BF16 static distant-context prefill for eligible 1024..12288-row chunks. No key dropping. Grouped BF16 history reads for up to four clients and stacked projections.",
    "batching": "Up to eight active clients (--min-free-slots-delay 1) with serial prefill in chunks of at most 12288 rows, 16 target rows shared, 32 with seven or eight active clients, one 3 GiB explicit-salt prefix with pressure bypass.",
    "draft_verification": "CleanCredit DFlash2. Diffbot via cfkydev 88cb5ab174a088b7869509d0d1c8bb40b5ec35f1. Modified BF16 draft 989975616 bytes SHA256 1fc78dcfa2ed65af9457a11fd3c2f82d1f8e864e5cf7d353b6894ec7dd1ce1c4. MXFP8 mix SHA256 5d19ce11bed1e9639ea45ebb3d25c6b1dc39f734886c9869167dcd9020439cc4. Synthetic training, target taps 5/23/41/48, FP8 hot head 49152 plus 256 recent solo IDs. Up to 15 solo or 7 shared guesses, q01 solo allocation. Target verifies the greedy prefix.",
    "experts": "Native router selects 8 of 128 experts per MoE token, no trimming (fixed count). Joined gate/up and down projections skip blocks with all-zero input.",
    "kv": "BF16 target KV. Bounded local draft history. Optional explicitly salted same-process text prefix stores BF16 draft projections at complete target cuts. No answer or logit reuse.",
    "lm_head": "Highseed AffQ4 bound screen, BF16 weights and FP32 reductions for survivors. Prompt likelihood uses the full target head. Draft vocabulary shortlisting is separate.",
    "prefill_vs_decode": "Native full-head prompt logprobs. Row-local prefill controller at 1024+ rows. Greedy speculative decode. For output logprobs project dense BF16 target rows from final hidden states, apply native softcap, require argmax agreement with ordinary target path.",
    "weights": "Thinking Machines Lab Inkling-2-Mini b85c3cfa615fc413cc9af3379f491b963f3b586a. NVFP4/MXFP8 native checkpoint, repacked expert projections. Two-scale NVFP4 activation selection. No weight pruning."
  }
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
