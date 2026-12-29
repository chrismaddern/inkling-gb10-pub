# External measurement on one reserved Spark

The service is independent of the benchmark. It handles loopback requests until its owner closes the session. Its own receipts attest service events, execution and replay only. The upstream client owns all scoring. This separation is why the service inventory and local receipts do not claim a ranked result.

## Freeze the configuration

Use the checkout's exact full Git commit as the package revision. Keep that source tree immutable. Rebuild the image inputs, both services and the compiled library as described in [the dependency guide](DEPENDENCIES.md). Verify all 610 external files and the complete library before serving. Follow [the host procedure](RUN.md) for admission and a separate seven-request rehearsal with its own greedy reference.

For a measured pair, start over with a new empty private directory, a new config and no previous request state. Set the config's `requests` to 1024 and `seconds` to 7200. Use exactly the same model, stack, library and source files as the rehearsal. Keep `--prove-four`. Each arm receives its own empty compiler directories. Before sending anything, record the client revision, build revision, launch and library hashes, fresh trial commitment, original appliance metadata and requested order. Preserve failures.

## Benchmark client

Use [SparkModelBench Protocol 5](https://github.com/Enntity/sparkmodelbench/tree/7795f1059db6fe66ace5d42981002f9770a76063) with its pinned RigMark and RigMark Quality submodules. Use a clean independent checkout outside all service inputs. Follow [upstream setup](https://github.com/Enntity/sparkmodelbench/blob/7795f1059db6fe66ace5d42981002f9770a76063/README.md#run), including its official Dockerfile and runtime tag. Verify all tool revisions. The judge uses a separate container with no network. Give the server no access to requests in advance, benchmark files, judge, reference evidence or client directories.

Run both processes on the single host. Start the candidate using the RUN instructions. In a separate shell use the official client **in place of** the synthetic exercise. Never prime the endpoint. Keep shell tracing off. Define the following private variables in the client shell.

* `SUITE` points to the clean upstream checkout, `REVISION` is the full 40-character package commit and `APPLIANCE` is the original metadata file.
* `TRIAL` is one fresh random value generated and committed before this attempt. Use the upstream default generation method with 12 random bytes represented as hex. Do not select, retry or reuse a trial based on performance.
* `OUTPUT` is the service output directory specified in the new config. `RESULTS` is a separate absent path under a private client directory for the original upstream result.

Use the service's local endpoint directly. Keep its ephemeral address private. With a preflighted runtime and the private variables above, the upstream invocation is

```sh
set -eu
umask 077
unset OPENAI_API_KEY
cd "$SUITE"
test "$(git rev-parse HEAD)" = 7795f1059db6fe66ace5d42981002f9770a76063
python3 -B run.py --base-url "$(cat "$OUTPUT/candidate/endpoint")" \
  --model Inkling-2-Mini --metadata "$APPLIANCE" --effort low \
  --lanes concurrency c4 fidelity decode needles quality prefill \
  --comparison-id sparkmodelbench-v1 --trial "$TRIAL" --out "$RESULTS" \
  --capabilities Inkling-2-Mini --build-revision "$REVISION" \
  --skip-feature vision --skip-feature context
(cd "$RESULTS" && sha256sum -c SHA256SUMS)
```

Use a trusted local owner to verify all lanes, task receipts and capabilities before closing. When complete, atomically install the file `$OUTPUT/candidate/finish` containing the ASCII bytes `complete` and one LF, mode 0600, owned by the invoking user. Use a fresh temporary file on the same filesystem outside the candidate directory. Never issue that marker for an incomplete run. On failure preserve all evidence, request controlled shutdown and check for clean retirement.

Wait for the candidate digest. Use **replay** and **check** from [RUN.md](RUN.md#independent-check) unchanged. The serial service issues the archived requests, disables reuse and verifies native IDs and detailed stops for every generation, including capability checks. Only the first service is timed by the benchmark. A failed replay invalidates the comparison.

## Disclose scope

Use the publisher's Inkling-2-Mini checkpoint, the specified DFlash2 draft and the pinned SGLang installation. No expert trimming. Report the Highseed exclusion screen and any arithmetic classification uncertainty. Context allocation is 1,048,576. The evaluation profile restricts supported context to 262,144 pending separate full-window evidence. Vision is disabled. Keep the upstream text, chat, tools and reasoning checks, including any negative outcomes. The effort setting on the client is low. The service gives omitted effort a value of zero, which can still yield reasoning. Document the actual GPU clock policy when known. Include the 3 GiB salted prompt-state cache and projected draft KV in all disclosures. No generated answer or sampling state is shared.

Keep raw evidence, trial commitments and receipts out of this engine repository. Validate the unmodified upstream card, all manifests and the proposed submission against the current upstream rules before requesting review. This procedure alone carries no ranking.
