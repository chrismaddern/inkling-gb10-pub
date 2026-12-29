# Release and measurement gates

**Private review in progress. No ranked result is attached to this package.** The original research harness and this independent owner package have different host entry points and source mounts. A matching engine command is useful evidence of lineage. It cannot identify two packages as the same measured build.

## Independent checks

On December 29, 2026 a fresh private clone reconstructed all 198 files, both service inventories and the proof. The 48 required source inputs were available without credentials. Both preparations matched on the rendered command, all 22 edits to 18 modules, three generated kernel sources and the two compiler inputs. All 607 dependencies smaller than 100 MB, including those 48, were checked against their content identities. Separate one-byte range requests confirmed access and total length for the three larger files. A range response cannot attest the remaining contents. Always verify the complete local model, stack and library before serving.

The historical build produced two 7,141,656-byte libraries with different SHA-256 values in the pinned image. Neither matched the measured library. Neither was used for serving. The original historical binary is excluded from this repository. Keep that build's results separate from any new compiler recipe.

## Version 2

The new compiler recipe uses a fixed input path and seed. Three isolated builds yielded the same 7,141,656-byte library with SHA-256 `5069728f068c24047b763fd9550d8d4a08526464af77298a7878b39e411cd581`. Verify it independently before use. The candidate launch command changed only at the library identity. The ordered source edits and both compiler inputs remain the same.

The v1 synthetic replay stopped during final validation. The checker applied the control's zero-reuse rule while reading the candidate log. The corrected checker identifies the source of each log explicitly. It still rejects any snapshot event on the independent control, compares both archives, and reconciles the candidate's actual reuse. The failure remains recorded against v1. Neither a corrected audit nor a successful compiler test qualifies a new engine for ranking.

## Before releasing

- Complete source and dependency review, including credit, applicable license and modification notices, private content and distribution rights. Inspect the entire proposed release history, generated manifests and all paths an outside operator would receive.
- Confirm the operator can reconstruct this exact version without private Git objects. Check the original inputs before use. Verify compiler inputs, compiled library, container digest and installed source, template, stack, image options, kernel execution, idle-device checks, allocations and teardown.
- Verify a disjoint synthetic candidate and cold pair. Confirm progress on all four owners, prompt accounting, zero reuse after salt rotation, all native IDs and detailed stops. Preserve disjoint controls and separate quality and long-context evidence.
- Verify the relevant public artifact or recipe through an independent outside download. Document the full tested revision and setup, including any conversions. Rebuild or remeasure on any material change. The model and runtime licenses and access requirements still apply.

## Before submitting a measurement

Use the [current upstream rules](https://github.com/Enntity/sparkmodelbench/blob/main/SUBMISSIONS.md) and a clean checkout with pinned tools. Preserve one version throughout all ranked lanes. Predeclare the trial and public-safe metadata. Record the actual clock policy when known, model revision, draft, tokenizer, exact launch settings, resource and concurrency limits, prefix reuse, sampling overrides, reasoning controls and prompt-scoring differences. No seed selection or response priming.

Keep all original outputs immutable, including incomplete outcomes, timings, raw exchanges and checksum manifests. Verify independent greedy replay. Inspect duplicate and timing warnings. Use the trusted renderer for the card and validate all evidence on the staged diff against current upstream. Do not reuse historical performance receipts for a different build. Disclose distinct defaults, known limitations, corrections and repeated attempts.

Check all applicable scoring features or accurately document actual restrictions. Confirm multi-turn tools, the effect of named and numeric reasoning controls, default behavior, vision and real context capacity. Keep the same model, flags and resources. A capability supplement must match both the original result digest and exact revision.

Document publisher attribution, checkpoint treatment, persistent KV and actual serving arithmetic separately. Include NVFP4 activation scales and the precision of attention and expert operations. Disclose the Highseed exclusion path and its assumptions. Prompt scoring avoids the decode-only screen. Leave unsupported precision claims unresolved until reviewed. Seek community review under the proper upstream lineage. Maintainers decide family assignment, certification and badges.
