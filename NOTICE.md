# Projected Far credits

Projected Far is a serving configuration and source transformation kit for Inkling-2-Mini. Original contributions include the GB10 serving experiments, verifier scheduling, expert read policy, admission and prefix-state handling, activation and output checks, assembly and operator tooling. The accompanying Apache License 2.0 applies to original project code. Third-party works retain their own licenses.

## Dependencies and modifications

* [Thinking Machines Lab](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/b85c3cfa615fc413cc9af3379f491b963f3b586a) provides the Inkling-2-Mini checkpoint, configuration, tokenizer and chat template.
* [cfkydev](https://huggingface.co/cfkydev/Inkling-2-Mini-DGX-Spark/tree/88cb5ab174a088b7869509d0d1c8bb40b5ec35f1) provides the DGX Spark launcher, DFlash2 stack and overlays. The kit transforms the launcher at runtime. Retain the upstream [NOTICE](https://huggingface.co/cfkydev/Inkling-2-Mini-DGX-Spark/raw/88cb5ab174a088b7869509d0d1c8bb40b5ec35f1/NOTICE) and [third-party notices](https://huggingface.co/cfkydev/Inkling-2-Mini-DGX-Spark/raw/88cb5ab174a088b7869509d0d1c8bb40b5ec35f1/THIRD_PARTY_NOTICES.md). These credit Diffbot for DFlash2, overlay contributors, the Pico kernels and NVIDIA CUTLASS.
* [SGLang](https://github.com/sgl-project/sglang/tree/9724424972f0271cefe6fa3ad7b3df9c6314140d) is the immediate upstream serving engine. The worker transforms the selected SGLang sources in an isolated runtime. Modifications include speculative verification, state layout and retirement, attention dispatch, sparse expert reads, output selection and reporting. The source rehearsal checks 22 ordered edits to 18 files.
* [FlashInfer](https://github.com/flashinfer-ai/flashinfer/tree/3c1a0647e2320b35cb9793e0f16b747cad4218c1) supplies IndependentSmall. The worker adapts the implementation for its grouped operations. The [AffQ4 source](https://huggingface.co/cfkydev/Inkling-2-Mini-DGX-Spark/blob/230f2d39c9c81ea7e795517843b8e44dc47f70ed/patches/affq4_sm121.cuh) is a separate input. The local Highseed generator modifies the exclusion test and builds against the Pico includes.
* [SparkModelBench](https://github.com/Enntity/sparkmodelbench) by Enntity and RigMark and RigMark Quality by Alex Ellis and OpenFaaS Ltd are separate evaluation tools. The benchmark client, prompts, judge, receipts and model weights are excluded from this kit.

## Distribution status

Review each source transformation, generated artifact and dependency with its upstream notices before distribution. This includes Apache attribution and changes, Sparkles and Pico MIT notices, FlashInfer and SGLang licenses, NVIDIA CUTLASS terms, any inherited code in patch strings, and the model, compiler and runtime image terms. This file records provenance and outstanding review. It does not establish rights to redistribute third-party artifacts.
