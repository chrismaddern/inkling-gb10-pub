# Projected Far v2 verification record

One DGX Spark GB10 ran the [measured revision](https://github.com/chrismaddern/inkling-gb10-pub/tree/656d561baf323ad3fa81e054e68e21ae187f4c70) on December 29, 2026. The [README](README.md#performance-on-one-spark) reports the rates from that trial. The source commit predates the run. Its review text and the publication field in its input lock describe the source freeze.

## Build checks

- A clean checkout contained 124 tracked files at Git tree `8e134d916a211474482aae7b7b37e0fd4892735e`. The 11 offline tests passed. The 106-file capsule rebuilt 198 files.
- All 610 external files (21,108,134,970 bytes) were downloaded without credentials and verified in full. The source comparison reproduced the 9,821-byte launcher, 22 edits to 18 modules, three generated kernels and the two compiler inputs.
- Five isolated builds on one ARM64 host produced the same 7,141,656-byte Highseed library. The [v2 compiler](compile_v2.py) fixes the source path and NVCC seed. A fresh build on another host should match the digest below before serving.
- A seven-request [rehearsal](RUN.md) checked four simultaneous requests, prefix restoration, salt rotation and an uncached replay. The measurement used new processes and a separate work directory.

## Measurement and replay

The [Protocol 5 client](BENCHMARK.md) ran concurrency, staggered four, fidelity, decode, retrieval, quality and prefill in that order. The same process then served text, chat, tools and reasoning probes. There was no competing traffic. GPU clock policy was unknown.

| Check | Observed |
|---|---|
| Decode | 15 of 15 gates passed, five examples per workload |
| Quality | 12 of 12 tasks passed across 65 turns |
| Retrieval | 23 of 24 passed, including five of six at 131,072 tokens |
| Prefix restoration | Six prescribed repeats restored 122,880 input IDs in total. All first reads were cold. |
| Greedy replay | 242 lane generations and seven probe generations, all with matching native IDs and detailed finish records |

The serial reference started after candidate shutdown with no prefix reuse. It matched 68,829 generated token IDs, 110 natural stops and 139 length limits. This comparison establishes parity for the observed requests. The [Highseed screen](capsule/src/proof/head/compact.cu) acts during verification. Prompt likelihood uses the full vocabulary head and cannot establish the accuracy of the screen.

The target uses the publisher's NVFP4/MXFP8 checkpoint, BF16 target KV and no expert trimming. The [activation quantizer](https://github.com/sgl-project/sglang/blob/9724424972f0271cefe6fa3ad7b3df9c6314140d/python/sglang/kernels/jit/csrc/inkling2/routed_quant.cuh#L40-L82) compares reconstruction errors from two scale choices. The draft uses MXFP8 and a 49,152-token shortlist. Prompt log probabilities require one generated token on the text completion or native route. Chat log probabilities are unsupported.

For a new measurement, use a fresh trial and verify all outputs. Timings depend on the trial and host. The identifiers below refer to the original build and result.

## Identities

| Object | SHA-256 |
|---|---|
| Service inventory | `4a65da98e9a4d4b3ab0b106ce735080abb7dbf78df0ee07da300ba76ae383c32` |
| Build inventory | `570737275884767868950ef594ee915a15b2ba3992df73f85bae931096c37d2e` |
| Highseed library | `5069728f068c24047b763fd9550d8d4a08526464af77298a7878b39e411cd581` |
| Tokenizer JSON | `7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6` |
| DFlash2 source weights | `a22381fd44acb5b2e0a583a20537641099dc16c59b6b7c7cab7e61faa0e9e43a` |
| Mixed draft weights | `c6c42710f9d890776d73706f81527f175b748a85d772606c2b248a6066f5cc2d` |
| Draft shortlist JSON | `32bbb9a854451827e7633b19d0bb534e697fbd6c8ee6e76dae412d2dda464a4d` |
| Protocol 5 result | `4e5a8e8911ae08e1f2048817de0e2d9424c05f61d8002d6ea9e0b3e8e75b12d6` |
| Original checksum manifest | `c185d3c635bb619006a0065f4232474df25db199d2d0989c40a73317d209e79c` |

The upstream client owns the result and the 28-file checksum manifest. Keep the raw benchmark evidence separate from the engine checkout. See [reproduction instructions](BENCHMARK.md) and [component credits](NOTICE.md).
