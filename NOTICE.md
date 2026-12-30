# Projected Far credits

Projected Far is a serving configuration and source transformation kit for Inkling-2-Mini. Original contributions include the GB10 serving experiments, verifier scheduling, expert read policy, admission and prefix-state handling, activation and output checks, assembly and operator tooling. The accompanying Apache License 2.0 applies to original project code. Third-party works retain their own licenses.

## Dependencies and modifications

* [Thinking Machines Lab](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/b85c3cfa615fc413cc9af3379f491b963f3b586a) provides the Inkling-2-Mini checkpoint, configuration, tokenizer and chat template.
* [cfkydev](https://huggingface.co/cfkydev/Inkling-2-Mini-DGX-Spark/tree/88cb5ab174a088b7869509d0d1c8bb40b5ec35f1) provides the DGX Spark launcher, DFlash2 stack and overlays. The kit transforms the launcher at runtime. Retain the upstream [NOTICE](https://huggingface.co/cfkydev/Inkling-2-Mini-DGX-Spark/raw/88cb5ab174a088b7869509d0d1c8bb40b5ec35f1/NOTICE) and [third-party notices](https://huggingface.co/cfkydev/Inkling-2-Mini-DGX-Spark/raw/88cb5ab174a088b7869509d0d1c8bb40b5ec35f1/THIRD_PARTY_NOTICES.md). These credit Diffbot for DFlash2, overlay contributors, the Pico kernels and NVIDIA CUTLASS.
* [SGLang](https://github.com/sgl-project/sglang/tree/9724424972f0271cefe6fa3ad7b3df9c6314140d) is the immediate upstream serving engine. The worker transforms the selected SGLang sources in an isolated runtime. Modifications include speculative verification, state layout and retirement, attention dispatch, sparse expert reads, output selection and reporting. The source rehearsal checks 23 ordered edits to 19 files.
* [FlashInfer](https://github.com/flashinfer-ai/flashinfer/tree/3c1a0647e2320b35cb9793e0f16b747cad4218c1) supplies IndependentSmall. The worker adapts the implementation for its grouped operations. The [AffQ4 source](https://huggingface.co/cfkydev/Inkling-2-Mini-DGX-Spark/blob/230f2d39c9c81ea7e795517843b8e44dc47f70ed/patches/affq4_sm121.cuh) is a separate input. The local Highseed generator modifies the exclusion test and builds against the Pico includes.
* [SparkModelBench](https://github.com/Enntity/sparkmodelbench) by Enntity and RigMark and RigMark Quality by Alex Ellis and OpenFaaS Ltd are separate evaluation tools. The benchmark client, prompts, judge, receipts and model weights are excluded from this kit.

## Kernel authors and licenses

- **Attention.** The specialized prefill path derives a separate module from the [FlashAttention forward kernel](https://github.com/sgl-project/sglang/blob/9724424972f0271cefe6fa3ad7b3df9c6314140d/python/sglang/kernels/ops/attention/fa4_sm120/flash_fwd.py) and adapts its [runtime](https://github.com/sgl-project/sglang/blob/9724424972f0271cefe6fa3ad7b3df9c6314140d/python/sglang/kernels/ops/attention/fa4_sm120/runtime.py). Copyright © 2025 Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani and Tri Dao.
- **Expert projections.** The [grouped generator](https://github.com/chrismaddern/inkling-gb10-pub/blob/656d561baf323ad3fa81e054e68e21ae187f4c70/capsule/src/proof/worker/engine/bench/moe_independent_grouped.py) adapts [IndependentSmall](https://github.com/flashinfer-ai/flashinfer/blob/3c1a0647e2320b35cb9793e0f16b747cad4218c1/flashinfer/gemm/kernels/sm12x_cute/independent_small.py), copyright © 2026 FlashInfer team, under the [FlashInfer license](https://github.com/flashinfer-ai/flashinfer/blob/3c1a0647e2320b35cb9793e0f16b747cad4218c1/LICENSE). The upstream implementation uses [NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass/blob/b46b16d003484063bca4ed365e44095c4c6ed633/LICENSE.txt).
- **Vocabulary screening.** The head uses [Pico by Andy Shu](https://huggingface.co/cfkydev/Inkling-2-Mini-DGX-Spark/blob/88cb5ab174a088b7869509d0d1c8bb40b5ec35f1/overlays/n361-s3b-p/recipe/overlay/inkling_pico12/third_party/pico/LICENSE) and an [AffQ4 input](https://huggingface.co/cfkydev/Inkling-2-Mini-DGX-Spark/blob/230f2d39c9c81ea7e795517843b8e44dc47f70ed/patches/affq4_sm121.cuh) derived from Sparkles. Both upstream works retain their MIT notices, copyright © 2026 Andy Shu and © 2026 [Sparkles Contributors](https://github.com/devteapot/Sparkles/blob/cda61f2fc9f963a641bc293e1fb53ef36ec7ed29/LICENSE), respectively.

## Source notices

The [v2 notice archive](https://github.com/chrismaddern/inkling-gb10-pub/releases) covers the earlier build. Keep the upstream notices and project modifications with every distributed copy.

The model, image, toolchain and separately retrieved dependencies remain subject to their publishers' terms. This repository includes source transformations, excerpts and CUDA helpers. The operator obtains external inputs from the pinned sources in the [dependency guide](DEPENDENCIES.md).

## Calibration data

The singleton controller uses six project-generated arrays of numerical coefficients
fit on synthetic development trajectories. The reconstruction script converts
`capsule/selector.json` to the exact in-memory NumPy archive. No trajectories,
training prompts, target parameters or draft parameters are included.

## Modified proposal model

The service can load CleanCredit, an independently modified Diffbot
DFlash2 draft obtained through the cfkydev stack. The changes update
47 proposal matrices and their packed companion using synthetic training
data. Keep the original attribution, license, notices and modification
record with the separately supplied draft differences. The target
checkpoint is unchanged. See [the draft instructions](DEPENDENCIES.md#restore-the-trained-draft).
