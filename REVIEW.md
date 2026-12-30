# Projected Far v3 build record

The identities below describe the source kit. A hardware result requires a complete run and replay on the frozen build. Do not transfer measurements or probe credentials from another release.

| Component | SHA-256 |
|---|---|
| `proof/worker/engine` | `29dd314f00fdbee46a92f7898b67f216a70710101ac2fe0f2dca651eb1b9a1dc` |
| `service/candidate` | `0698723f306f59c03c4bf31bd92bba69fc04b393fcac8d91920558e7a549fe05` |
| `service/cold` | `3eb4ef3324226970072b2ba9dd7b078885abb3583dda4c102172b1e8cf97523a` |
| `proof` | `5800b73258b1e72562c9a30887ca4610d37921f6f095e7a7db51ecd059bad8de` |
| `service` | `356f9c373e5918007e0797ae037f2f4ea250bf3d246869127d8f767feaa6348f` |
| `proof/verify.py` | `6c8af582016772b4b2bdad2bfb3bf96e85c66b99129250a7e28883e82d30ef75` |
| `service/run.py` | `0f7cd9fb4bd4b94b59020e07bbd62194212e751fd36805d9aab296bd09def441` |
| `transformed modules` | `53d2773d9b7ea57a2d51f753fe06921a36d005cb9923671c03f3a8ce15e10c39` |
| `Highseed library` | `5069728f068c24047b763fd9550d8d4a08526464af77298a7878b39e411cd581` |
| `serving image` | `562da78087e2b2cdd20e57c8129f716f312e404481d5f961564d5b9bbe3f93ec` |

[Reconstruct](README.md#rebuild-without-hardware) two clean copies and compare the resulting inventories. Verify the external hashes, image and two isolated compiler outputs using [the dependency guide](DEPENDENCIES.md). Check the candidate and reference on disjoint synthetic inputs before the full comparison.

The independent replay must cover every native token ID and detailed stop across the seven lanes, generation recordings and probes. Preserve the benchmark's visibility flags, trial, execution disclosure, raw results, checksums and endpoint identities. Report unsupported or unmeasured features explicitly. [The benchmark guide](BENCHMARK.md) gives the client configuration.
