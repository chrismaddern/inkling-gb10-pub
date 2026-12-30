# Projected Far v4 build record

The identities below describe the source kit. A hardware result requires a complete run and replay on the frozen build. Do not transfer measurements or probe credentials from another release.

| Component | SHA-256 |
|---|---|
| `proof/worker/engine` | `e4e53b28c8950ea93f26a0de25796b4390178d448ced372aeb81a3fbaa3e6019` |
| `service/candidate` | `e81a72ffaa1b1b118276403276f669b776f39e5b1c37c24c803e355da9602258` |
| `service/cold` | `14ed16f8a19554e415672e74dfe56c3693da901af648787f2a16acaeef7dd8be` |
| `proof` | `429c4b10520d4b7d95a378c08bdb915bee245b0cbda2be84ba057780ed6eb532` |
| `service` | `5a69383c514ba62568d042e1dfa3dd7bf4c4abc11891752bb6a43b381c1272b1` |
| `proof/verify.py` | `9e011c295c4b24c67f1dfe54a68b31c89bf1b2547658c8aaa37edf0e3db6e172` |
| `service/run.py` | `0f7cd9fb4bd4b94b59020e07bbd62194212e751fd36805d9aab296bd09def441` |
| `transformed modules` | `f613534fb156b4feb48fb789406af5b732c84fc04f5a4aa46e2f230f33c185ab` |
| `Highseed library` | `5069728f068c24047b763fd9550d8d4a08526464af77298a7878b39e411cd581` |
| `serving image` | `562da78087e2b2cdd20e57c8129f716f312e404481d5f961564d5b9bbe3f93ec` |

[Reconstruct](README.md#rebuild-without-hardware) two clean copies and compare the resulting inventories. Verify the external hashes, image and two isolated compiler outputs using [the dependency guide](DEPENDENCIES.md). Check the candidate and reference on disjoint synthetic inputs before the full comparison.

The independent replay must cover every native token ID and detailed stop across the seven lanes, generation recordings and probes. Preserve the benchmark's visibility flags, trial, execution disclosure, raw results, checksums and endpoint identities. Report unsupported or unmeasured features explicitly. [The benchmark guide](BENCHMARK.md) gives the client configuration.

## Modified draft and vision

The serving kit accepts image inputs and verifies the proposal files at
load time. The offline source checks cannot establish feature accuracy,
device capacity or rank. The [dependency instructions](DEPENDENCIES.md#restore-the-trained-draft)
bind the two difference files to the original stack. The bundle manifest
SHA-256 is `812442e0dfb3d280d0bb13fe149731e70c34c0970f6e2d6ebd3577f604c45773`.
