# Projected Far v2 for Inkling-2-Mini

Projected Far serves up to four active requests on one NVIDIA DGX Spark GB10. It pairs a patched [SGLang](https://github.com/sgl-project/sglang/tree/9724424972f0271cefe6fa3ad7b3df9c6314140d) worker with a separate serial greedy reference. Both use the [Thinking Machines checkpoint, tokenizer and template](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/b85c3cfa615fc413cc9af3379f491b963f3b586a).

[Measured source](https://github.com/chrismaddern/inkling-gb10-pub/tree/656d561baf323ad3fa81e054e68e21ae187f4c70) · [Build](DEPENDENCIES.md) · [Run](RUN.md) · [Reproduce](BENCHMARK.md) · [Verification](REVIEW.md) · [Credits](NOTICE.md)

## Performance on one Spark

One unchanged worker ran all seven [SparkModelBench Protocol 5](https://github.com/Enntity/sparkmodelbench/tree/7795f1059db6fe66ace5d42981002f9770a76063) lanes and the capability probes on December 29, 2026. The host had 128 GB of unified memory, TP=1 and EP=1. The client requested low reasoning effort.

| Workload | Tokens/s | Rate |
|---|---:|---|
| Code | 96.443 | Single request, median |
| Prose | 60.637 | Single request, median |
| Structured | 151.964 | Single request, median |
| Four concurrent requests | 154.836 | Aggregate |
| Eight concurrent requests | 148.900 | Aggregate, four active at a time |

All 15 decode gates and all 12 quality tasks passed. A fresh uncached serial replay matched **68,829 output token IDs and 249 finish records**. See [measurement details](REVIEW.md) for the scope of that check, prefix accounting and result hashes.

## What changes

- **Verification.** [Diffbot DFlash2 in the cfkydev Spark stack](https://huggingface.co/cfkydev/Inkling-2-Mini-DGX-Spark/tree/88cb5ab174a088b7869509d0d1c8bb40b5ec35f1) proposes tokens. Four active requests share up to sixteen verification positions, with at most eight per request. Additional requests queue.
- **Expert and vocabulary projections.** [Joined](capsule/src/proof/worker/engine/bench/joined_panel.py) packs expert operands and skips blocks whose relevant inputs are all zero. No experts are trimmed. [Highseed](capsule/src/proof/head/compact.cu) screens vocabulary tiles using AffQ4 bounds. Surviving tiles use the original BF16 weights and FP32 reductions. Prompt likelihoods use the full head.
- **Prefill.** A [specialized global attention kernel](capsule/src/proof/worker/engine/bench/ranked_far.py) handles eligible BF16 chunks of 4,096 to 12,288 rows. The service retains the original attention traversal and chunk boundaries.
- **Prefix reuse.** One [process-local text prefix](capsule/src/proof/worker/engine/research/projected_snapshot/live.py) can be restored at complete chunk boundaries with the same explicit salt. The 3 GiB budget includes target state and projected BF16 draft KV. Every answer is generated afresh. The serial reference disables reuse.

The service supports greedy text on a dedicated, trusted host. Vision is disabled. The supported context is 262,144 tokens with 1,048,576 configured. Explicit low effort maps to 0.2. Omitted effort selects zero and still allows reasoning. A cache salt does not authenticate a tenant.

## Check out the measured revision

Use this guide with a clean checkout of `656d561`. Its original README records the point when the code was frozen. The results and reproduction notes on `main` were written after the run. Keep this page open while following the commands.

```sh
set -eu
umask 077
git clone https://github.com/chrismaddern/inkling-gb10-pub.git projected-far
cd projected-far
REVISION=656d561baf323ad3fa81e054e68e21ae187f4c70
git checkout --detach "$REVISION"
test "$(git rev-parse HEAD)" = "$REVISION"
test "$(git rev-parse 'HEAD^{tree}')" = 8e134d916a211474482aae7b7b37e0fd4892735e
RELEASE="$(pwd -P)"
```

## Rebuild without hardware

Use a trusted, clean checkout, POSIX CPython 3.11 or later and no concurrent writers. No dependencies need to be installed for reconstruction. Use a fresh output path outside Git, under a real directory owned by the current user with mode 0700. Preserve LF and keep the capsule free of extra files, even ignored bytecode. Put the workspace on local disk with hard-link support. A RAM-backed directory competes with the model for memory on a GB10. The commands assume a disk-backed home directory.

```sh
set -eu
umask 077
WORK="$(mktemp -d "$HOME/inkling-build.XXXXXXXX")"
WORK="$(cd "$WORK" && pwd -P)"
export TMPDIR="$WORK"
python3 -IBS test_prepare.py -v
python3 -IBS test_inputs.py -v
python3 -IBS test_v2.py -v
python3 -IBS test_replay.py -v
OUT="$WORK/bundle"
python3 -IBS prepare.py "$OUT"
SEAL=4a65da98e9a4d4b3ab0b106ce735080abb7dbf78df0ee07da300ba76ae383c32
PROOF=570737275884767868950ef594ee915a15b2ba3992df73f85bae931096c37d2e
python3 -IBS "$OUT/service/run.py" inspect --seal "$SEAL"
python3 -IBS "$OUT/proof/verify.py" --seal "$PROOF" --review
```

The 106 files under [capsule](capsule/) expand to 198 files with five authenticated inventories. The source list is [layout.json](capsule/layout.json). Preparation never starts a GPU or service. Its output stays in the private workspace. Repeat in another new directory to compare builds.

## Run on a dedicated GB10

1. [Prepare the external inputs and compile Highseed](DEPENDENCIES.md#supply-external-files). Continue with the variables above. Allow 21.1 GB for 610 verified files, another 16.26 GB for compressed image layers, and space for unpacking, compilation and both runs. Weights, images and compiled libraries come separately.
2. [Check the host and run the rehearsal](RUN.md). Use Linux ARM64, a local Docker daemon with NVIDIA support, kernel journal access and at least 70 GiB of free memory as reported by `MemFree`. The seven-request exercise tests concurrent progress, prefix restoration and salt rotation. Complete the independent replay.
3. [Measure the service](BENCHMARK.md) with the pinned upstream client, a new trial and fresh processes. Preserve the original evidence and independently compare every generated ID and detailed stop.

Original project code uses the [Apache License 2.0](LICENSE). See [third-party credits and modifications](NOTICE.md) for the components used in this build.
