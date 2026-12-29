# Projected-far v1 dependency setup

The source capsule reconstructs an offline verifier and a separate, bounded service adapter. It includes neither model weights nor a compiled output head. CPU verification checks source identity. It does not establish binary reproducibility, device compatibility, output parity or permission to redistribute.

## Reconstruct to a separate directory

Use POSIX CPython 3.11+, Bash and GNU `sha256sum`. Obtain the hashes below through a trusted channel independent of the files being checked. Set `RELEASE` to the source checkout containing `prepare.py`, `head_inputs.py` and `capsule/`. Set `WORK` to an empty, owner-only (0700) directory **outside any Git tree**. Use absolute physical paths, unmodified bytes, ordinary files without links, and no concurrent writers. Keep documentation and notices outside the 106-file capsule.

```sh
set -eu
umask 077
cd "$RELEASE"
OUT="$WORK/out"
EXT="$WORK/external"
INPUTS="$WORK/compiler"
mkdir "$EXT"
sha256sum -c - <<'HASHES'
e5e80a8d09d9d0fe34bb5a9650ec5b9fa60a38d01e5906c1d8d9ae5b13ab6c9f  prepare.py
25c1e2eea759682145506bad3225ff9bf1d3f28e8d08c7c7ff6fa997818930fb  inputs.py
cf043bc459d590411aa21fa6dd630306896507e06426fd02d9626746ecbe72f4  head_inputs.py
8e8182905a79d9ac42b79f2f3e7ff5ea079b057e8e0a91925225cac768723ab1  capsule/rebuild.py
HASHES
python3 -IBS prepare.py "$OUT"
PROOF=c4c8db026b1544d0168b12d043481641573c2c9debd6a195cfb2b164d30f25d1
SEAL=3d775ac2c4a73be47f71efa9260771de4dbeda9efa1371eacccb5db3ccb9134c
python3 -IBS "$OUT/service/run.py" inspect --seal "$SEAL"
python3 -IBS "$OUT/proof/verify.py" --seal "$PROOF" --review
```

The preparation helper copies the capsule outside the checkout. Its reconstruction driver checks the 105 files alongside `rebuild.py` against aggregate SHA-256 `83c8eb770985d7bf248ce74add45718bd83a21d8f4d40e8523ff241bb4cb1612` and reconstructs 198 files. Reject partial output or any mismatch. Keep files 0600 and directories 0700. Preserve LF endings.

## Supply external files

Run `python3 -IBS inputs.py "$EXT" --fetch` to download the 48 source files (2.6 MB) anonymously. Add `--all` only when ready for the full set, roughly 21.1 GB plus working space. For a previously obtained ordinary file tree use `--copy "$SOURCE"` instead of `--fetch`. Omit both options to check the selected files already in place. The tool verifies each file before installing it and leaves existing files untouched. It resumes at completed files. A partial download restarts at the beginning of that file. This installer uses direct HTTPS without environment proxy settings. The copy option accepts an absolute, separate source tree of regular single-link files. A modified local file stops the operation. No API token or credentials are needed for public inputs. If a publisher restricts access, obtain the approved files directly under their terms.

The original preparation example above starts from scratch. If the README rebuild is already complete, keep its OUT and SEAL values and create a new 0700 EXT directory and a fresh, absent INPUTS path in WORK.

Use the reconstructed `proof/build.json` as the dependency lock. Its `external` object lists all 610 paths relative to `EXT`, exact lengths, content identities and pinned URLs. Obtain files separately from the publishers under their terms. Use the `raw` URL where present, otherwise `url`. Keep only the listed bytes at each destination, without HTML pages, pointer files, local download metadata or link-based snapshot trees. A `git` value hashes the Git blob including its header. A `sha256` value hashes file contents.

| Destination under `EXT` | Pinned source | Selection |
|---|---|---|
| `sglang/` | [SGLang](https://github.com/sgl-project/sglang/tree/9724424972f0271cefe6fa3ad7b3df9c6314140d/python/sglang) | 39 pristine modules relative to `python/sglang/`, also identified by `image_path` |
| `independent_small.py` | [FlashInfer](https://github.com/flashinfer-ai/flashinfer/blob/3c1a0647e2320b35cb9793e0f16b747cad4218c1/flashinfer/gemm/kernels/sm12x_cute/independent_small.py) | SHA-256 `12c0834a320e3d6f9f00df28da3cb7f83c891011d9378364365fcf76183981aa` |
| `affq4_sm121.cuh` | [AffQ4](https://huggingface.co/cfkydev/Inkling-2-Mini-DGX-Spark/blob/230f2d39c9c81ea7e795517843b8e44dc47f70ed/patches/affq4_sm121.cuh) | A separate revision, SHA-256 `5ecd20d7ef0758117e25b9e68f7873a4952bef0b33dc26c58c2bb844ca87004b` |
| `stack/` | [DGX Spark stack](https://huggingface.co/cfkydev/Inkling-2-Mini-DGX-Spark/tree/88cb5ab174a088b7869509d0d1c8bb40b5ec35f1) | 558 files, including six Pico inputs and [serve_1x.sh](https://huggingface.co/cfkydev/Inkling-2-Mini-DGX-Spark/blob/88cb5ab174a088b7869509d0d1c8bb40b5ec35f1/serve_1x.sh) with SHA-256 `a08f976917249ebd4fdefd4be79af62f2cdeffe271226d4a7eba9d3ced336d10` |
| `model/` | [Thinking Machines Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/b85c3cfa615fc413cc9af3379f491b963f3b586a) | 11 files including tokenizer and template. Exclude the README. The weight file SHA-256 is `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1` |

Start with the 48 entries where `source` is true. They include seven files within the stack. The first command lists those destinations and URLs without contacting the network. Populate them before continuing.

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

Expect 22 ordered edits to 18 final modules with aggregate SHA-256 `0cc1524cafd0bb218c9ca4aa3fd1fee39c1dbab7949b8fb0e2f40f6098fa6170`. The comparison also checks the 9,821-byte command and three generated kernel sources without executing them.

## Prepare the Highseed compiler inputs

After both source checks pass, use the authenticated modules in a fresh interpreter. Leave the original header and source trees unchanged.

```sh
python3 -IBS head_inputs.py "$OUT/proof" "$EXT" "$INPUTS"
```

Require SHA-256 `2527a7921a2c4c9860e39c5b61ec2db75325b64213bf203ebc34631edf47d4e6` for the hardened header and `fbf6f61df2099929bf8a7dba0ef99d6b119bfad851545e0aecf69b1ffa922f0e` for `rows.cu`.

The pinned Linux ARM64 image is `lmsysorg/sglang@sha256:ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf`. Check the local image ID separately against `sha256:562da78087e2b2cdd20e57c8129f716f312e404481d5f961564d5b9bbe3f93ec`. Use an isolated compiler environment without network, credentials, models or GPU access. Expose only the Pico include subtree read-only at the path below. Place both files from `INPUTS` together in a fresh directory named by `FRESH`, and use an empty writable `/opt/out`. The locked invocation is

```sh
nvcc -std=c++20 -O3 --expt-relaxed-constexpr -arch=sm_121a --shared -Xcompiler -fPIC \
  -I /opt/forge-stock/overlays/n361-s3b-p/recipe/overlay/inkling_pico12/third_party/pico \
  "$FRESH/rows.cu" -o /opt/out/highseed.so
```

Rebuild independently in two fresh directories. Require both libraries to match SHA-256 `5bca6055cfa4a4ed30315f5eab6c51767c8468353aca38c4be9e60460bf450b7` before placing one at `EXT/highseed.so`. **Stop if either digest differs.** Two independent compiles with the original recipe produced different digests, and neither matched this required digest. The v1 service therefore cannot currently be rebuilt by an outside operator from these instructions alone. A different binary requires separate review and validation.

Populate the remaining locked inputs. Allow about 21.1 GB plus the image and build space. Check the complete trees and library without loading the binary.

```sh
python3 -IBS "$OUT/proof/verify.py" --seal "$PROOF" --assets "$EXT"
```

Require combined model and stack inventory SHA-256 `f2966b286ccb9aa4daeed8fbc5f38c4536d351c21b57936a9cd18241b37eed2f`. This check does not verify the image, JIT results, service health or live behavior. Serving separately requires a dedicated GB10 host, exclusive lock, Linux ARM64 NVIDIA runtime, local Docker, kernel and memory diagnostics and explicit operator authorization.

## Attribution and review

Keep the release license and notices alongside the capsule. Before any redistribution, review each included and generated component, including modifications and peer contributions. Preserve applicable licenses, copyright and attribution notices, identify modifications, and supply applicable NOTICE text. Review the [stack NOTICE](https://huggingface.co/cfkydev/Inkling-2-Mini-DGX-Spark/raw/88cb5ab174a088b7869509d0d1c8bb40b5ec35f1/NOTICE) and [third-party notices](https://huggingface.co/cfkydev/Inkling-2-Mini-DGX-Spark/raw/88cb5ab174a088b7869509d0d1c8bb40b5ec35f1/THIRD_PARTY_NOTICES.md), including DFlash2, Pico and NVIDIA CUTLASS. Check AffQ4, Sparkles, FlashInfer, SGLang, CUDA, model and image terms separately. The lock records identity and pending review. It confers no redistribution rights.
