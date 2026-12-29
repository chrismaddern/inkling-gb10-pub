"""Wire the pinned GB10 recipe to SGLang's native per-request verify planner."""
from __future__ import annotations

import hashlib
import json
import math
import re

RECIPE_SHA = "a08f976917249ebd4fdefd4be79af62f2cdeffe271226d4a7eba9d3ced336d10"
TARGET_REVISION = "b85c3cfa615fc413cc9af3379f491b963f3b586a"
IMAGE = "lmsysorg/sglang@sha256:ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf"
TABLE_NAME = "inkling-adaptive-sps.json"
MODES = ("reference", "fixed", "profile", "adaptive", "calibrate")
MAX_REQUESTS = 48
WIDTH = 8
MAX_WIDTH = 12
MOE_TILES = {
    'w13': (64, 256, (2304,)), 'w2': (64, 256, (1152,)), 'both': (64, 256, (2304, 1152)),
    'k128-w13': (32, 128, (2304,)), 'k128-both': (32, 128, (2304, 1152)),
}
MOE_RECIPE_TILES = '16:swap_ab=1,tile_n=32,tile_k=256;64:swap_ab=1,tile_n=32,tile_k=256'


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _cost_digest(raw: str | None) -> str:
    """Require measured-model shape, not SGLang's uninitialized flat table."""
    def number(x):
        return type(x) in (int, float) and math.isfinite(x)

    try:
        table = json.loads(raw) if raw is not None else None
        if not isinstance(table, dict) or set(table) != {
            "bias_seconds", "bs_probes", "alpha_seconds", "m_probes", "theta_seconds"
        }:
            raise ValueError("expected the off-diagonal SpsAdditiveCostTable")
        bias = table["bias_seconds"]
        if not number(bias) or bias <= 0:
            raise ValueError("expected positive finite bias_seconds")
        for p, v, upper in (("bs_probes", "alpha_seconds", MAX_REQUESTS),
                            ("m_probes", "theta_seconds", MAX_REQUESTS * WIDTH)):
            probes, values = table[p], table[v]
            if (not isinstance(probes, list) or len(probes) < 2
                    or any(type(x) is not int or x < 1 for x in probes)
                    or probes != sorted(set(probes)) or probes[0] != 1 or probes[-1] < upper
                    or not isinstance(values, list) or len(probes) != len(values)
                    or not all(number(x) for x in values)):
                raise ValueError(f"invalid {p}/{v}; require coverage from 1 to {upper}")
        # The additive model can use negative intercept components, but its
        # predicted step time must remain positive over the fitted domain.
        if bias + min(table["alpha_seconds"]) + min(table["theta_seconds"]) <= 0:
            raise ValueError("non-positive step time")
        if max(table["theta_seconds"]) <= min(table["theta_seconds"]):
            raise ValueError("flat token cost cannot drive adaptive work")
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"invalid GB10 cost table: {exc}") from exc
    return _digest(raw.encode("utf-8"))


def render(recipe: bytes, mode: str = "fixed", profile_json: str | None = None, *,
           ablate_verify_kernels: bool = False, stock_accept: bool = False,
           draft_width: int = WIDTH, trace_position: int | None = None,
           eager: bool = False, trace_layers: bool = False,
           compact_attention: bool = False, row_attention: bool = False,
           disable_sam: bool = False, profile_phases: bool = False,
           wide_verify: str | None = None, packed_probe: bool = False,
           kernel_trace: bool = False, draft_vocab: int = 49152,
           adaptive_width_probe: bool = False, adaptive_graph_probe: bool = False,
           moe_tile: str | None = None, packed_width_control: int | None = None,
           trace_verify_eager: bool = False, trace_kv_layer: int | None = None,
           moe_fusion_min_rows: int | None = None, trace_prefill_cut: tuple[int, int, int] | None = None,
           trace_prefill_budget: int | None = None, row_query_group: bool = False,
           prefill_profile: bool = False, suffix_shadow: bool = False, selector_shadow: bool = False,
           prefill_f2_bands: int | None = None, adaptive_graph_timing: bool = False,
           kernel_request: str | None = None, row_pair: int | None = None,
           wise16: bool = False, wise_elastic: bool = False) -> str:
    """Derive a launch script; check the exact input before editing any anchors."""
    if _digest(recipe) != RECIPE_SHA:
        raise ValueError("expected pinned cfkydev serve_1x.sh; launch not generated")
    if mode not in MODES or (profile_json is not None and mode != "adaptive"):
        raise ValueError("invalid mode or an SPS table was supplied outside adaptive mode")
    if wise_elastic and not wise16:
        raise ValueError('elastic dispatch requires the long-view draft')
    if wise16 and not (draft_width == 16 and row_pair == 4 and prefill_profile
                       and compact_attention and not (kernel_trace or adaptive_graph_probe)):
        raise ValueError('WiSE16 requires isolated four-row matched verification')
    if (type(draft_width) is not int or not 2 <= draft_width <= (16 if wise16 else MAX_WIDTH) or
            (draft_width != WIDTH and mode != 'fixed') or (draft_width > WIDTH and not row_attention)):
        raise ValueError(f'draft width 2–{WIDTH} is fixed-only, up to {MAX_WIDTH} with rowwise verification')
    if stock_accept and mode != "fixed":
        raise ValueError("the stock acceptance ablation is only meaningful in the fixed arm")
    if type(draft_vocab) is not int or draft_vocab not in (32768, 49152, 65536, 98304) or (
            draft_vocab != 49152 and mode != 'fixed'):
        raise ValueError('invalid pinned FP8 proposal head vocabulary size')
    if trace_position is not None and (type(trace_position) is not int or trace_position < 0
                                       or mode not in ("reference", "fixed")):
        raise ValueError("post-forward trace requires an absolute position and a static arm")
    if trace_layers and (trace_position is None or not eager):
        raise ValueError("internal tensor tracing requires an eager trace run")
    if trace_kv_layer is not None and (type(trace_kv_layer) is not int or trace_kv_layer < 0 or not trace_layers):
        raise ValueError('logical KV tracing requires an eager layer trace and a nonnegative layer')
    if trace_prefill_cut is not None and not (
        mode == 'fixed' and trace_layers and len(trace_prefill_cut) == 3
        and all(type(n) is int and n > 0 for n in trace_prefill_cut)
        and trace_prefill_cut[1] + trace_prefill_cut[2] < trace_prefill_cut[0]
    ):
        raise ValueError('explicit prefill cut requires a fixed, eager development trace and an intermediate boundary')
    if trace_prefill_budget is not None and (
        type(trace_prefill_budget) is not int or trace_prefill_budget < 1 or not trace_layers
    ):
        raise ValueError('prefill budget probe requires an eager development trace and a prompt length')
    if trace_verify_eager and (trace_position is None or mode != 'fixed' or eager):
        raise ValueError('verify-only eager control requires a fixed trace and otherwise live graphs')
    graph_screen = (mode == 'fixed' and prefill_profile and adaptive_graph_probe and packed_probe)
    if packed_probe and not ((mode == 'profile' or graph_screen) and eager != adaptive_graph_probe
                             and row_attention and compact_attention and ablate_verify_kernels):
        raise ValueError('packed SConv probe requires isolated one-stream verification with one execution path')
    if adaptive_width_probe and not packed_probe:
        raise ValueError('adaptive width probe requires the packed diagnostic')
    if adaptive_graph_probe and not (adaptive_width_probe and packed_probe and not eager):
        raise ValueError('adaptive graph probe requires the exclusive packed width diagnostic and graphs')
    if adaptive_graph_timing and not (graph_screen and not (suffix_shadow or row_query_group or profile_phases
                                                           or trace_position is not None)):
        raise ValueError('quiet width timing requires the isolated matched-prefill graph lane')
    if packed_width_control is not None and not (packed_width_control in (6, 8) and adaptive_width_probe
                                                  and (eager or graph_screen)):
        raise ValueError('fixed packed width controls require an isolated width diagnostic')
    if row_attention and (not compact_attention or (mode != "fixed" and not packed_probe)):
        raise ValueError("one-query verify tiling requires the fixed compact-attention arm")
    if row_query_group and not (
        mode == 'fixed' and row_attention and not eager and stock_accept and disable_sam
        and ablate_verify_kernels and trace_position is None and draft_width == WIDTH
        and moe_tile is None and moe_fusion_min_rows is None and wide_verify is None
    ):
        raise ValueError('same-head query ordering requires the graph width-eight development control')
    if prefill_profile and not (
        mode == 'fixed' and row_attention and not eager and stock_accept and disable_sam
        and ablate_verify_kernels and trace_position is None and (draft_width == WIDTH or wise16)
        and moe_tile is None and moe_fusion_min_rows is None and wide_verify is None
    ):
        raise ValueError('prefill profile requires the cold single-stream width-eight development control')
    if row_pair is not None and not (
        type(row_pair) is int and row_pair in (2, 4) and prefill_profile and draft_vocab == 49152
        and not (row_query_group or prefill_f2_bands or packed_probe or profile_phases or suffix_shadow)
    ):
        raise ValueError('shared attention requires the uninstrumented matched-prefill width-eight control')
    if prefill_f2_bands is not None and not (prefill_f2_bands in (8, 32) and prefill_profile
                                              and not packed_probe and not suffix_shadow and not row_query_group):
        raise ValueError('prefill band screen requires the uninstrumented matched-prefill control')
    if disable_sam and mode != "fixed":
        raise ValueError("suffix draft ablation applies only to the fixed arm")
    if profile_phases and (not row_attention or trace_position is not None or eager):
        raise ValueError("phase timing requires graph-based rowwise verification, without tensor tracing")
    if kernel_trace and not profile_phases:
        raise ValueError('CUDA kernel tracing requires a marked diagnostic run')
    if kernel_request is not None and not (kernel_trace and prefill_profile and not suffix_shadow
                                          and re.fullmatch('[0-9a-f]{64}', kernel_request)):
        raise ValueError('request-bound CUDA capture requires the exact development control and a digest')
    if wide_verify is not None and (wide_verify not in ('lmhead', 'dense', 'dense,lmhead')
                                    or not (ablate_verify_kernels and row_attention)):
        raise ValueError("wide verify probes require the otherwise ablated rowwise lane")
    if moe_tile is not None and (moe_tile not in MOE_TILES or mode != 'fixed' or not (
            row_attention and stock_accept and disable_sam and ablate_verify_kernels and not eager
            and draft_width == WIDTH and draft_vocab == 49152 and wide_verify is None)):
        raise ValueError('expert tiles require fixed width-8, helper-off control settings')
    if moe_fusion_min_rows is not None and (moe_fusion_min_rows not in (8, 512) or mode != 'fixed' or not (
            row_attention and stock_accept and disable_sam and ablate_verify_kernels and not eager
            and draft_width == WIDTH and draft_vocab == 49152 and moe_tile is None and wide_verify is None
            and trace_position is None)):
        raise ValueError('expert fusion requires fixed width-8, helper-off control settings')
    cost_sha = _cost_digest(profile_json) if mode == "adaptive" else None
    script = recipe.decode("utf-8")

    def replace(old, new):
        nonlocal script
        if script.count(old) != 1:
            raise ValueError(f"expected exactly one pinned launcher anchor: {old!r}")
        script = script.replace(old, new, 1)

    replace('IMAGE="${IMAGE:-lmsysorg/sglang:qwen4}"', f'IMAGE="{IMAGE}"')
    replace('"${BASH_SOURCE[0]}"', '"${BASH_SOURCE[0]:-./serve_1x.sh}"')
    replace('CONTAINER="${CONTAINER:-inkling2-1x}"', f'CONTAINER="inkling-gb10-lab-{mode}"')
    replace('HTTP_PORT="${HTTP_PORT:-8888}"', 'HTTP_PORT=18888')
    replace('--host 0.0.0.0', '--host 127.0.0.1')
    # Root needs access to private (0700) host inputs and task-owned cache
    # directories, but still cannot write read-only mounts or use the network.
    replace('--network host', '--network none --cap-drop ALL --cap-add DAC_OVERRIDE --security-opt no-new-privileges')
    replace('--ipc host', '--shm-size 8g')
    replace('    docker run -d \\', '    docker run -d --pull=never \\')
    replace('/var/tmp/inkling2-1xspark-cache', '${HOME}/.local/state/inkling-gb10/sglang-cache')
    replace('--enable-metrics --enable-cache-report --trust-remote-code',
            '--enable-metrics --enable-cache-report --disable-radix-cache')
    replace('    mkdir -p "${CACHE_ROOT}/triton"',
            '    if [[ ${INKLING_GPU_WINDOW:-0} != 1 ]]; then\n'
            '      printf \'%s\\n\' "No exclusive idle GPU window; not starting" >&2; exit 2\n'
            '    fi\n'
            '    for value in "$MODEL_DIR" "$DRAFT_MODEL_DIR" "$SERVED_NAME" "$MEM_FRACTION_STATIC" '
            '"$CHUNKED_PREFILL_SIZE" "$MAX_PREFILL_TOKENS" "$CUDA_GRAPH_MAX_BS_PREFILL" '
            '"$MAX_RUNNING_REQUESTS" "$CUDA_GRAPH_MAX_BS" "$SWA_FULL_TOKENS_RATIO" "$MAX_MAMBA_CACHE_SIZE"; do\n'
            '      [[ $value =~ ^[a-zA-Z0-9_./-]+$ ]] || { printf \'%s\\n\' "Invalid launch argument" >&2; exit 2; }\n'
            '    done\n'
            '    bench_mount=()\n'
            '    if [[ -n ${INKLING_BENCH_ROOT:-} ]]; then\n'
            '      [[ $INKLING_BENCH_ROOT = /* && $INKLING_BENCH_ROOT != *:* && -f $INKLING_BENCH_ROOT/bench/paired.py ]] || '
            '{ printf \'%s\\n\' "Invalid benchmark source directory" >&2; exit 2; }\n'
            '      bench_mount=(-v "$INKLING_BENCH_ROOT:/opt/inkling-bench:ro")\n'
            '    fi\n'
            '    mkdir -p "${CACHE_ROOT}/triton"')
    replace('      --name "${CONTAINER}"', '      "${bench_mount[@]}" \\\n      --name "${CONTAINER}"')
    no_replace = '    docker rm -f "${CONTAINER}" >/dev/null 2>&1 || true'
    replace(no_replace + '\n    docker run',
            '    for arm in reference fixed profile adaptive calibrate; do\n'
            '      if docker inspect "inkling-gb10-lab-$arm" >/dev/null 2>&1; then\n'
            '        printf \'%s\\n\' "An Inkling lab container exists; inspect it before continuing" >&2; exit 2\n'
            '      fi\n'
            '    done\n    docker run')
    replace('  stop)\n' + no_replace,
            '  stop)\n    printf \'%s\\n\' "No automated stop. Inspect the idle lab container before manually stopping it." >&2; exit 2')
    replace('--model-path ${MODEL_DIR}', f'--model-path ${{MODEL_DIR}} --revision {TARGET_REVISION}')
    replace('--dtype bfloat16', '--dtype bfloat16 --kv-cache-dtype bfloat16')
    replace('CONTEXT_LENGTH="${CONTEXT_LENGTH:-1048576}"', 'CONTEXT_LENGTH=1048576')
    replace('DRAFT_HOT_VOCAB_N="${DRAFT_HOT_VOCAB_N:-49152}"', f'DRAFT_HOT_VOCAB_N={draft_vocab}')
    env = {"SGLANG_RAGGED_VERIFY_MODE": "static", "SGLANG_SIMULATE_ACC_LEN": "-1",
           "INKLING_GB10_VERIFY_KERNELS": "ablation" if ablate_verify_kernels else "recipe",
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    if mode == "reference":
        reference_prefix = ' \\\n        --speculative-algorithm DFLASH \\\n'
        before, sep, after = script.partition(reference_prefix)
        if not sep or after.count('--speculative-use-block-verification"') != 1:
            raise ValueError('expected the pinned speculative argument block')
        script = before + '"' + after.split('--speculative-use-block-verification"', 1)[1]
    if eager:
        replace('--attention-backend fa4', '--disable-decode-cuda-graph --disable-prefill-cuda-graph --attention-backend fa4')
    installers = []
    if selector_shadow and not suffix_shadow:
        raise ValueError('learned selector analysis requires the isolated proposal shadow')
    if suffix_shadow:
        if not (prefill_profile and mode == 'fixed' and draft_width == 8 and disable_sam
                and stock_accept and row_attention and not eager and trace_position is None and not packed_probe):
            raise ValueError('suffix shadow needs the pinned width-eight development lane')
        env['INKLING_GB10_SUFFIX_SHADOW'] = '1'
        if selector_shadow:
            env['INKLING_GB10_SELECTOR_SHADOW'] = '1'
        installers.append('python3 -m bench.suffix_shadow install')
    if prefill_profile:
        from bench.prefill_parity import GREEDY_SWA

        replace('MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-48}"', 'MAX_RUNNING_REQUESTS=1')
        replace('CUDA_GRAPH_MAX_BS="${CUDA_GRAPH_MAX_BS:-48}"', 'CUDA_GRAPH_MAX_BS=1')
        replace('CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-12288}"', 'CHUNKED_PREFILL_SIZE=12288')
        replace('MAX_PREFILL_TOKENS="${MAX_PREFILL_TOKENS:-12288}"', 'MAX_PREFILL_TOKENS=12288')
        env['INKLING_GB10_PREFILL_PROFILE'] = str(GREEDY_SWA)
        installers.append('python3 -m bench.prefill_parity')
    if prefill_f2_bands is not None:
        replace('-e N52_TB=16', f'-e N52_TB={prefill_f2_bands} -e N52_MIN_TOKENS=3073')
    if trace_position is not None:
        env.update(INKLING_GB10_TRACE_POSITION=str(trace_position), SGLANG_OPT_DFLASH_DEFER_PLAIN_GATHER="0")
        if trace_verify_eager:
            env['INKLING_GB10_TRACE_VERIFY_EAGER'] = '1'
        if trace_layers:
            env["INKLING_GB10_TRACE_LAYERS"] = "1"
        if trace_kv_layer is not None:
            env['INKLING_GB10_TRACE_KV_LAYER'] = str(trace_kv_layer)
        if trace_prefill_cut is not None:
            env['INKLING_GB10_TRACE_PREFILL_CUT'] = ':'.join(map(str, trace_prefill_cut))
        if trace_prefill_budget is not None:
            env['INKLING_GB10_TRACE_PREFILL_BUDGET'] = str(trace_prefill_budget)
        installers.append('python3 -m bench.trace install')
    if row_attention:
        installers.append('python3 -m bench.row_attention')
        if row_pair is not None:
            from bench.row_attention import PAIR_ENV

            env[PAIR_ENV] = str(row_pair)
        if row_query_group:
            env['INKLING_GB10_ROW_QUERY_GROUP'] = '1'
            installers.append('python3 -m bench.row_attention --check-cuda')
    if packed_probe:
        installers.append('python3 -m bench.packed_sconv')
        env['INKLING_GB10_PACKED_DIAGNOSTIC'] = '1'
    if adaptive_width_probe:
        installers.append('python3 -m bench.adaptive_probe')
        if packed_width_control is not None:
            env['INKLING_GB10_ADAPTIVE_WIDTH_CONTROL'] = str(packed_width_control)
    if adaptive_graph_probe:
        env['INKLING_GB10_ADAPTIVE_GRAPH'] = '1'
    if adaptive_graph_timing:
        env['INKLING_GB10_ADAPTIVE_GRAPH_TIMING'] = '1'
    if profile_phases:
        installers.append('python3 -m bench.phases')
        env['INKLING_GB10_PHASE_DIAGNOSTIC'] = '1'
    profile_prefix = ''
    if kernel_trace:
        env['INKLING_GB10_KERNEL_TRACE'] = '1'
        if kernel_request is not None:
            env['INKLING_GB10_KERNEL_REQUEST'] = kernel_request
        replace('      --name "${CONTAINER}"',
                '      -v /opt/nvidia/nsight-systems/2025.3.2:/opt/inkling-nsys:ro \\\n'
                '      --name "${CONTAINER}"')
        profile_prefix = ('/opt/inkling-nsys/bin/nsys profile --trace=cuda --sample=none --cpuctxsw=none '
                          '--cuda-graph-trace=node --capture-range=cudaProfilerApi '
                          '--capture-range-end=stop --output=/tmp/inkling-cuda-profile ')
    if installers:
        replace('bash -lc "python3 -m sglang.launch_server',
                'bash -lc "' + ''.join('PYTHONPATH=/opt/inkling-bench ' + cmd + ' && ' for cmd in installers) +
                'PYTHONPATH=\\\"\\$PYTHONPATH:/opt/inkling-bench\\\" ' + profile_prefix +
                'python3 -m sglang.launch_server')
    if draft_width != WIDTH:
        replace(f"--speculative-num-draft-tokens {WIDTH}", f"--speculative-num-draft-tokens {draft_width}")
    compact = mode in ("profile", "adaptive", "calibrate") or graph_screen or wise_elastic
    if disable_sam:
        env["INKLING2_SAM_HYBRID"] = "0"
    if moe_tile is not None:
        # The <=8 rule can also affect short prefill remainders. Larger calls
        # keep the original tiles; the pinned overlay resolves it at capture.
        n, k, widths = MOE_TILES[moe_tile]
        new = ';'.join(f'8@{width}:swap_ab=1,tile_n={n},tile_k={k}' for width in widths)
        replace(f"-e INKLING_MOE_TILES='{MOE_RECIPE_TILES}'",
                f"-e INKLING_MOE_TILES='{new};{MOE_RECIPE_TILES}'")
        env['INKLING_GB10_MOE_TILE'] = moe_tile
    if moe_fusion_min_rows is not None:
        replace('-e N14_MOE=1', f'-e N14_MOE=qc -e N14_MIN_TOKENS={moe_fusion_min_rows}')
    env["INKLING_GB10_ACCEPT_LANE"] = (
        "none" if mode == "reference" else "stock" if compact or stock_accept else "recipe"
    )
    if mode != "reference":
        env["INKLING_GB10_ATTENTION_LANE"] = ("rowwise" if row_attention else "compact" if compact_attention
                                             else "fa4" if compact or ablate_verify_kernels else "recipe")
    if compact or ablate_verify_kernels:
        if not compact_attention:
            replace('SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=1', 'SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=0')
        replace('-e INKLING_WIDE=dense,lmhead -e INKLING_WIDE_SCOPE=verify',
                f'-e INKLING_WIDE={wide_verify} -e INKLING_WIDE_SCOPE=verify' if wide_verify else '-e INKLING_WIDE=0')
    if ablate_verify_kernels:
        replace('-e INKLING_SCODES=1', '-e INKLING_SCODES=0')
    if compact or stock_accept:
        replace('INKLING_DFLASH_FUSED_ACCEPT=1', 'INKLING_DFLASH_FUSED_ACCEPT=0')
    if compact:
        slots = 1 if packed_probe else MAX_REQUESTS
        if not (graph_screen or wise_elastic):
            replace('MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-48}"', f'MAX_RUNNING_REQUESTS={slots}')
            replace('CUDA_GRAPH_MAX_BS="${CUDA_GRAPH_MAX_BS:-48}"', f'CUDA_GRAPH_MAX_BS={slots}')

        env.update(SGLANG_RAGGED_VERIFY_MODE="compact", INKLING2_SAM_HYBRID="0")
        if mode in ("profile", "calibrate"):
            env["SGLANG_DSPARK_ENABLE_SPS_RECORD"] = "1"
            if mode == "calibrate":
                env["SGLANG_SIMULATE_ACC_LEN"] = "1.0"
            replace('    docker run -d --pull=never',
                    '    umask 077\n'
                    '    profile_key=$(mktemp "${CACHE_ROOT}/profile-admin.XXXXXXXX")\n'
                    '    openssl rand -hex 24 > "$profile_key"\n'
                    '    docker run -d --pull=never')
            replace('      -v "${MODEL_DIR}:${MODEL_DIR}:ro"',
                    '      -v "$profile_key:/opt/inkling-profile-admin:ro" \\\n'
                    '      -v "${MODEL_DIR}:${MODEL_DIR}:ro"')
            replace('--enable-metrics --enable-cache-report --disable-radix-cache',
                    '--enable-metrics --enable-cache-report --disable-radix-cache '
                    r'--admin-api-key \"\$(cat /opt/inkling-profile-admin)\"')
        if cost_sha is not None:
            replace('  start)\n', '  start)\n'
                    f'    table="${{STACK_ROOT}}/{TABLE_NAME}"\n'
                    f'    if ! printf \'%s  %s\\n\' \'{cost_sha}\' "$table" | sha256sum --check --status; then\n'
                    '      printf \'%s\\n\' "Missing or changed GB10 cost table: $table; not starting" >&2\n'
                    '      exit 2\n'
                    '    fi\n')
            replace('      -v "${STACK_ROOT}:${STACK_ROOT}:ro"',
                    f'      -v "${{STACK_ROOT}}/{TABLE_NAME}:/opt/{TABLE_NAME}:ro" \\\n'
                    '      -v "${STACK_ROOT}:${STACK_ROOT}:ro"')
            replace('        --speculative-use-block-verification"',
                    f'        --speculative-dspark-sps-table-path /opt/{TABLE_NAME} \\\n'
                    '        --speculative-use-block-verification"')
    flag = '      -e PYTHONPATH='
    replace(flag, ''.join(f'      -e {key}={value} \\\n' for key, value in env.items()) + flag)
    return script
