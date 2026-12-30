# Projected Far v4 dependency setup

The source capsule reconstructs an offline verifier and a separate, bounded service adapter. It includes neither model weights nor a compiled output head. CPU verification checks source identity. It does not establish binary reproducibility, device compatibility, output parity or permission to redistribute.

## Reconstruct to a separate directory

Use POSIX CPython 3.11+, Bash and GNU `sha256sum`. Obtain the hashes below through a trusted channel independent of the files being checked. Set `RELEASE` to the source checkout containing `prepare.py`, `head_inputs.py` and `capsule/`. Set `WORK` to an empty, owner-only (0700) directory **outside any Git tree**. Use absolute physical paths, unmodified bytes, ordinary files without links, and no concurrent writers. Keep documentation and notices outside the 131-file capsule.

```sh
set -eu
umask 077
cd "$RELEASE"
OUT="$WORK/bundle"
EXT="$WORK/external"
INPUTS="$WORK/compiler"
mkdir "$EXT"
sha256sum -c - <<'HASHES'
e3486d9ebdc0b8f6fec9434184bb843b4b0008591413cb0f0305b35322118536  prepare.py
b8d46ef863bad96065b8fae5eaa316c208b21a7d0a70cee1ada8c8997b276f67  inputs.py
5da6fbae5528f409577508099b6db662fb1306ac7f010447dcd985bc3ea537bf  head_inputs.py
7ecbb19006f0067efc77eaa4f9711752b1ab9be5c195e0e4149e619cca03ea9f  capsule/rebuild.py
ff8f3223252a7f21a06ee1bd6518f6be555634ce666e89841258e2655bc05eb3  compile_v2.py
9910d4dcc4de36c0f5224afe6b11638408f21adfcfe2240649304b14cc3df333  verify_draft.py
f37ff563ac22ec0d61e4d89ae95e5f73027139efe6f0a7724b9a8d7260dd715f  assemble.py
c7850f7225f859de583b402b96c398a3086494cd00ceaf1d7d081fa1d409b199  restore_clean.py
HASHES
python3 -IBS prepare.py "$OUT"
PROOF=429c4b10520d4b7d95a378c08bdb915bee245b0cbda2be84ba057780ed6eb532
SEAL=5a69383c514ba62568d042e1dfa3dd7bf4c4abc11891752bb6a43b381c1272b1
python3 -IBS "$OUT/service/run.py" inspect --seal "$SEAL"
python3 -IBS "$OUT/proof/verify.py" --seal "$PROOF" --review
```

The preparation helper copies the capsule outside the checkout. Its reconstruction driver checks the 130 files alongside `rebuild.py` against aggregate SHA-256 `55cb56239cb781c6d03318843b3af3c10b887250f1e4b45c5d54235e3af5787e` and reconstructs 242 files. Reject partial output or any mismatch. Keep files 0600 and directories 0700. Preserve LF endings.

## Supply external files

When continuing from the [README rebuild](README.md#rebuild-without-hardware), keep its `OUT`, `SEAL` and `PROOF`. Skip the reconstruction block above. Set up new external and compiler paths once, using the existing `WORK` and `RELEASE` variables.

```sh
cd "$RELEASE"
EXT="$WORK/external"
INPUTS="$WORK/compiler"
mkdir -m 700 "$EXT"
```

Run `python3 -IBS inputs.py "$EXT" --fetch` to download the 56 source files (2.7 MB) anonymously. Add `--all` only when ready for the full set, roughly 21.1 GB plus working space. For a previously obtained ordinary file tree use `--copy "$SOURCE"` instead of `--fetch`. Omit both options to check the selected files already in place. The tool verifies each file before installing it and leaves existing files untouched. It resumes at completed files. A partial download restarts at the beginning of that file. This installer uses direct HTTPS without environment proxy settings. The copy option accepts an absolute, separate source tree of regular single-link files. A modified local file stops the operation. No API token or credentials are needed for public inputs. If a publisher restricts access, obtain the approved files directly under their terms.

Use the reconstructed `proof/build.json` as the dependency lock. Its `external` object lists all 618 paths relative to `EXT`, exact lengths, content identities and pinned URLs. Obtain files separately from the publishers under their terms. Use the `raw` URL where present, otherwise `url`. Keep only the listed bytes at each destination, without HTML pages, pointer files, local download metadata or link-based snapshot trees. A `git` value hashes the Git blob including its header. A `sha256` value hashes file contents.

| Destination under `EXT` | Pinned source | Selection |
|---|---|---|
| `sglang/` | [SGLang](https://github.com/sgl-project/sglang/tree/9724424972f0271cefe6fa3ad7b3df9c6314140d/python/sglang) | 47 pristine modules relative to `python/sglang/`, also identified by `image_path` |
| `independent_small.py` | [FlashInfer](https://github.com/flashinfer-ai/flashinfer/blob/3c1a0647e2320b35cb9793e0f16b747cad4218c1/flashinfer/gemm/kernels/sm12x_cute/independent_small.py) | SHA-256 `12c0834a320e3d6f9f00df28da3cb7f83c891011d9378364365fcf76183981aa` |
| `affq4_sm121.cuh` | [AffQ4](https://huggingface.co/cfkydev/Inkling-2-Mini-DGX-Spark/blob/230f2d39c9c81ea7e795517843b8e44dc47f70ed/patches/affq4_sm121.cuh) | A separate revision, SHA-256 `5ecd20d7ef0758117e25b9e68f7873a4952bef0b33dc26c58c2bb844ca87004b` |
| `stack/` | [DGX Spark stack](https://huggingface.co/cfkydev/Inkling-2-Mini-DGX-Spark/tree/88cb5ab174a088b7869509d0d1c8bb40b5ec35f1) | 558 files, including six Pico inputs and [serve_1x.sh](https://huggingface.co/cfkydev/Inkling-2-Mini-DGX-Spark/blob/88cb5ab174a088b7869509d0d1c8bb40b5ec35f1/serve_1x.sh) with SHA-256 `a08f976917249ebd4fdefd4be79af62f2cdeffe271226d4a7eba9d3ced336d10` |
| `model/` | [Thinking Machines Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/b85c3cfa615fc413cc9af3379f491b963f3b586a) | 11 files including tokenizer and template. Exclude the README. The weight file SHA-256 is `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1` |

Start with the 56 entries where `source` is true. They include seven files within the stack. The first command lists those destinations and URLs without contacting the network. Populate them before continuing.

```sh
python3 -IBS - "$OUT/proof/build.json" <<'PY'
import json, sys
for path, row in json.load(open(sys.argv[1], encoding='utf8'))['external'].items():
    if row['source']:
        print(path, row.get('raw', row['url']))
PY
```

```sh
python3 -IBS "$OUT/proof/verify.py" --seal "$PROOF" --sources-only "$EXT"
python3 -IBS capsule/rebuild.py --compare "$OUT" "$EXT"
```

Expect 25 ordered edits to 20 final modules with aggregate SHA-256 `f613534fb156b4feb48fb789406af5b732c84fc04f5a4aa46e2f230f33c185ab`. The comparison also checks the 10,033-byte command and three generated kernel sources without executing them.

## Prepare the Highseed compiler inputs

After both source checks pass, use the authenticated modules in a fresh interpreter. Leave the original header and source trees unchanged.

```sh
python3 -IBS head_inputs.py "$OUT/proof" "$EXT" "$INPUTS"
```

Require SHA-256 `2527a7921a2c4c9860e39c5b61ec2db75325b64213bf203ebc34631edf47d4e6` for the hardened header and `fbf6f61df2099929bf8a7dba0ef99d6b119bfad851545e0aecf69b1ffa922f0e` for `rows.cu`.

The pinned Linux ARM64 image is `lmsysorg/sglang@sha256:ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf`. Check the local image ID separately against `sha256:562da78087e2b2cdd20e57c8129f716f312e404481d5f961564d5b9bbe3f93ec`. The v2 compiler helper stages six checked files in an isolated CPU-only container with no network or GPU access. Two fresh containers must produce identical bytes matching the independent SHA-256 below. No unverified library is installed. Use a fresh external tree without any existing highseed.so. Use the local Linux ARM64 Docker socket with the image preloaded. Docker must be on /usr/bin/docker, work without root and have no other containers running. The helper shares the same reservation and lock file as the service. See [host instructions](RUN.md).

Before compiling, [prepare the lock and Docker environment](RUN.md#host-preparation) on the reserved machine. Preload and check the image before starting any service.

```sh
IMAGE=lmsysorg/sglang@sha256:ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf
/usr/bin/docker pull --platform linux/arm64 "$IMAGE"
test "$(/usr/bin/docker image inspect --format '{{.Id}}' "$IMAGE")" = sha256:562da78087e2b2cdd20e57c8129f716f312e404481d5f961564d5b9bbe3f93ec
```

```sh
python3 -IBS compile_v2.py "$INPUTS" "$EXT"
# Only on the dedicated, authorized host during its exclusive window
export INKLING_APPROVED_HOST="$(hostname)" INKLING_CPU_BUILD=1
python3 -IBS compile_v2.py "$INPUTS" "$EXT" --build
unset INKLING_CPU_BUILD
```

The canonical invocation in each fresh container uses a fixed source path and [NVCC seed](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html).

```sh
nvcc -std=c++20 -O3 --expt-relaxed-constexpr -arch=sm_121a --shared -Xcompiler -fPIC   --frandom-seed=20261229   -I /opt/forge-stock/overlays/n361-s3b-p/recipe/overlay/inkling_pico12/third_party/pico   /opt/in/rows.cu -o /opt/out/highseed.so
```

Both libraries must match SHA-256 `5069728f068c24047b763fd9550d8d4a08526464af77298a7878b39e411cd581`. The helper creates `$EXT/highseed.so` only after both match. Stop on any mismatch. The [build record](REVIEW.md) identifies the required library and service used together.

Populate the remaining locked inputs with `python3 -IBS inputs.py "$EXT" --all --fetch` or use the verified copy procedure above. Allow about 21.1 GB plus the image and build space. Check the complete trees and library without loading the binary.

```sh
python3 -IBS verify_draft.py "$EXT"
python3 -IBS "$OUT/proof/verify.py" --seal "$PROOF" --assets "$EXT"
```

Require combined model and stack inventory SHA-256 `f2966b286ccb9aa4daeed8fbc5f38c4536d351c21b57936a9cd18241b37eed2f`. This check does not verify the image, JIT results, service health or live behavior. Serving separately requires a dedicated GB10 host, exclusive lock, Linux ARM64 NVIDIA runtime, local Docker, kernel and memory diagnostics and explicit operator authorization.

The SM121 stack applies seven edits to the draft model implementation when the container starts. The input check verifies the original SGLang source. [verify_draft.py](verify_draft.py) reads the exact edit arguments from the pinned overlay and reproduces the expected deployed digest offline, without importing the overlay or modifying any source. The live worker checks that digest again before graph capture.

| DFlash source | SHA-256 |
|---|---|
| Original SGLang model | `5e480f3db1809ea0fa2dada1a00e2124234fdf58bc898dc44aed41991279678d` |
| Stack startup script | `39c670457c7bfd508c4cd6b4aeabc922d4749e1324115db126aaf4ec15f62cc7` |
| Deployed model source | `4f852bebcf73aa3949b4688e4850140f2da6326b7925a6cdeea5672f2e63a8ed` |

## Restore the trained draft

The two differences contain modified draft parameters. Use the separate
269,199,360-byte `projected-far-v4-cleancredit.tar` from the matching
[release](https://github.com/chrismaddern/inkling-gb10-pub/releases)
with its license, card, attribution and notices. Set `ARCHIVE` to the
absolute path of this file. Stop if the archive is unavailable or the
digest differs. The initial
`prepare.py` run reconstructs the service and offline proof. The following
step makes a fresh copy alongside the restored proposal weights. It
leaves the stock stack and the original reconstruction intact.

```sh
printf '%s  %s\n' '8d5c3386331088ca6d75f4aed3feb43d126702f9fab0ab7e1b6a2b83f61d1343' "$ARCHIVE" | sha256sum -c -
BUNDLE="$WORK/cleancredit"
mkdir -m 700 "$BUNDLE"
tar -xf "$ARCHIVE" -C "$BUNDLE"
printf '%s  %s\n' '812442e0dfb3d280d0bb13fe149731e70c34c0970f6e2d6ebd3577f604c45773' "$BUNDLE/SHA256SUMS" | sha256sum -c -
(cd "$BUNDLE" && sha256sum -c SHA256SUMS)
python3 -IBS "$RELEASE/assemble.py" "$WORK/assembled" \
    "$EXT/stack/config.json" "$EXT/stack/model.safetensors" \
    "$EXT/stack/drafter-mix/Inkling-2-Mini-DFlash2-mix.safetensors" \
    "$BUNDLE/model.delta" "$BUNDLE/mix.delta"
cmp "$OUT/service/SHA256SUMS" "$WORK/assembled/service/SHA256SUMS"
cmp "$OUT/proof/SHA256SUMS" "$WORK/assembled/proof/SHA256SUMS"
OUT="$WORK/assembled"
python3 -IBS "$OUT/service/run.py" inspect --seal "$SEAL"
python3 -IBS "$OUT/proof/verify.py" --seal "$PROOF" --assets "$EXT"
```

Keep `OUT` set to the assembled directory for the rehearsal, candidate
and independent replay. The trained draft remains a sibling of `service/`.
The stock target and non-speculative control use the original assets.

## Attribution and review

Keep the release license and notices alongside the capsule. Before any redistribution, review each included and generated component, including modifications and peer contributions. Preserve applicable licenses, copyright and attribution notices, identify modifications, and supply applicable NOTICE text. Review the [stack NOTICE](https://huggingface.co/cfkydev/Inkling-2-Mini-DGX-Spark/raw/88cb5ab174a088b7869509d0d1c8bb40b5ec35f1/NOTICE) and [third-party notices](https://huggingface.co/cfkydev/Inkling-2-Mini-DGX-Spark/raw/88cb5ab174a088b7869509d0d1c8bb40b5ec35f1/THIRD_PARTY_NOTICES.md), including DFlash2, Pico and NVIDIA CUTLASS. Check AffQ4, Sparkles, FlashInfer, SGLang, CUDA, model and image terms separately. The lock records identity and pending review. It confers no redistribution rights.
