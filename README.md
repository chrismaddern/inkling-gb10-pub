# Projected Far v4 for Inkling-2-Mini

This release candidate serves greedy text and image inputs on one NVIDIA DGX Spark GB10. It includes the serving code, a serial greedy reference, an offline verifier and instructions to reproduce both arms. See [the build record](REVIEW.md) for the scope of verification. The [v3 results](https://github.com/Enntity/sparkmodelbench/pull/276) belong to a different revision.

## What changes

* **One active request.** The CleanCredit modification of DFlash2 can propose up to 15 tokens. The controller estimates how many positions to verify and uses a request-local vocabulary. The six learned arrays in the [selector](capsule/selector.json) were fitted on synthetic development examples. The target chooses each output token.
* **Concurrent requests.** Two through six requests share 16 verification positions. Seven and eight share 32 positions with up to seven proposals per request. With five or more active requests, the scheduler reserves one verification position per request and distributes the remaining positions by expected gain. The server sets `--min-free-slots-delay 1` to admit work into the last open slot. The worker preloads prompts serially, schedules unequal widths and uses Joined projections and Highseed vocabulary screening. The target uses the native checkpoint and BF16 KV. The separately supplied draft uses modified weights.
* **Long prompts.** The prefill controller works on row windows. Eligible 1,024–12,288-row BF16 chunks use a specialized kernel for distant attention. The logical limit is 1,048,576 tokens. We limit advertised support to 262,144.
* **Reuse.** A single process-local text prefix can retain up to 3 GiB of prompt state at complete cuts, including projected draft KV. Reuse requires an explicit matching salt and matching prompt IDs. A miss or unsafe restore recomputes the prompt. All answers are generated afresh. The independent control disables reuse. A salt is not tenant authentication.
* **Scope.** Use a dedicated trusted host. Vision is enabled. Explicit low reasoning effort is 0.2. Omitted effort defaults to zero and may still produce reasoning. A request for output log probabilities uses dense target projections with a greedy winner check. Keep reasoning and visible response bytes separate.

## Check out the source

Use a clean checkout of the exact revision under review and keep the Git history. Run these commands from its root.

```sh
set -eu
umask 077
REVISION="$(git rev-parse HEAD)"
test -z "$(git status --porcelain --ignored)"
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
SEAL=5a69383c514ba62568d042e1dfa3dd7bf4c4abc11891752bb6a43b381c1272b1
PROOF=429c4b10520d4b7d95a378c08bdb915bee245b0cbda2be84ba057780ed6eb532
python3 -IBS "$OUT/service/run.py" inspect --seal "$SEAL"
python3 -IBS "$OUT/proof/verify.py" --seal "$PROOF" --review
```

The 131 files under [capsule](capsule/) expand to 242 files with five authenticated inventories. The source list is [layout.json](capsule/layout.json). Preparation never starts a GPU or service. Its output stays in the private workspace. Repeat in another new directory to compare builds.

## Run on a dedicated GB10

1. [Prepare the external inputs and compile Highseed](DEPENDENCIES.md#supply-external-files). Continue with the variables above. Allow 21.1 GB for 618 verified files, another 16.26 GB for compressed image layers, and space for unpacking, compilation and both runs. Also allow space for 269 MB of draft differences and the restored 1.54 GB draft. Complete [draft restoration](DEPENDENCIES.md#restore-the-trained-draft) before starting either arm.
2. [Check the host and run the rehearsal](RUN.md). Use Linux ARM64, a local Docker daemon with NVIDIA support, kernel journal access and at least 70 GiB of free memory as reported by `MemFree`. The 15-request exercise tests simultaneous progress at four and eight requests, prefix restoration and salt rotation. Complete the independent replay.
3. [Measure with Protocol 6](BENCHMARK.md). Use fresh processes, a new trial and an independent cold replay. Keep all raw evidence.

See [NOTICE.md](NOTICE.md) for attribution and [LICENSE](LICENSE) for the project license.
