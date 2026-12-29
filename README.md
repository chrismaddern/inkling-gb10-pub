# Projected Far

A single-GB10 serving experiment for **Thinking Machines Inkling-2-Mini**. The package reconstructs a four-request SGLang worker and a separate, serial greedy reference from detached sources. Both use the same target, template and tokenizer. The comparison runs locally on one dedicated DGX Spark.

**Version 2 under private review.** This checkout does not yet carry a ranked measurement. Publishing it requires dependency and redistribution review, independent reproduction, hardware qualification and new evidence for the release configuration. Do not associate another launcher’s result with this revision.

## What changes

* **Verification.** DFlash2 proposes tokens. The target verifies unequal numbers of positions across up to four active requests in fixed physical batches. Joined repacks expert operands and skips blocks when every relevant input is zero. Highseed uses bounds to screen vocabulary projections. Its numerical assumptions still need review.
* **Prefill.** A specialized global attention kernel handles eligible 4,096–12,288-row BF16 chunks. It retains the original attention traversal and prefill boundaries. The logical context is 1,048,576 tokens. A configured limit alone does not demonstrate capacity.
* **Reuse.** One process-local chain stores explicitly salted text prompt state at complete chunk boundaries. The 3 GiB retained-tensor budget includes target state and projected BF16 draft KV. A miss, eviction or unsafe restore falls back to computation. All answers are generated again. A salt does not authenticate a tenant. Use only a dedicated, trusted host.
* **Limits.** This is a bounded local greedy service. Omitted reasoning effort is set to zero, which can still yield reasoning. Explicit low is 0.2. Vision is disabled. Tool support, the full native context and complete reasoning controls require separate tests. The independent reference disables prefix reuse.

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

## Prepare and run

1. Follow [dependency and compiler instructions](DEPENDENCIES.md). Check all 48 source inputs, the launcher, model trees and Highseed library. The image, external source inputs, weights and generated binaries are not distributed with this checkout.
2. Use [the owner procedure](RUN.md) to exercise the candidate and then the independent control. Require every token ID and detailed stop to match. The synthetic client exercises four simultaneous requests, prompt restoration and salt rotation. It produces no leaderboard score.
3. For a ranked run, first resolve the release gates in [REVIEW.md](REVIEW.md). Use the [external benchmark procedure](BENCHMARK.md) with the unmodified upstream client. Preserve the precise revision, raw result, checksums and all attempts.

Original code follows the repository [license](LICENSE). See [attribution and remaining review](NOTICE.md) for dependencies.
