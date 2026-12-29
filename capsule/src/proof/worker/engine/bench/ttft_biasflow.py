"""Install the synthetic-verified static-far arm only in the disposable Pi lab.

The stock forward source stays untouched. Ordinary target EXTEND opts into
an explicitly separate compile-cache lane. Nonmatching invocations continue
through the unmodified stock class and compiler key.
"""
from __future__ import annotations

from hashlib import sha256
from os import environ, replace
from pathlib import Path
from stat import S_IMODE
from tempfile import NamedTemporaryFile
from textwrap import indent

from bench.biasflow_kernel import _GUARD, FORWARD, RUNTIME, _once, checked, transform
from bench.long_prefill_pins import FILES, INTERFACE

MODEL = 'srt/models/inkling_common/inkling2_attn.py'
PACKAGE = 'sglang.kernels.ops.attention.fa4_sm120'
SCOPE_PATH = 'kernels/ops/attention/fa4_sm120/_inkling_biasflow_scope.py'
CANDIDATE = 'kernels/ops/attention/fa4_sm120/_inkling_biasflow_fwd.py'
ENV = 'INKLING_GB10_TTFT_PREFILL'
INSTALLED_MARKER = 'Installed isolated Inkling static-far prefill arm'
COMPILED_MARKER = 'INKLING_GB10_STATIC_FAR_BUILD_SELECTED'
ACTIVE_MARKER = 'INKLING_GB10_STATIC_FAR_PREFILL_LAUNCHED'
DISPATCH_MARKER = 'INKLING_GB10_STATIC_FAR_DISPATCH'
DISPATCH_ARM = 'biasflow-dispatch'
PANEL8_ARM = 'panel8-long'
LONG_PREFIX = 65_536
CAPACITY = 1_048_576
SCOPE = '''from contextlib import contextmanager
from contextvars import ContextVar

active = ContextVar("inkling_biasflow_prefill", default=False)

@contextmanager
def target_extend(enabled):
    token = active.set(enabled)
    try:
        yield
    finally:
        active.reset(token)
'''
LONG_SCOPE = f'''

def checked_long_chunk(forward_batch, tokens):
    # Use only host lists from ordinary EXTEND; never synchronize a device
    # tensor to decide dispatch. Unknown metadata goes down the stock path.
    p = getattr(forward_batch, "extend_prefix_lens_cpu", None)
    q = getattr(forward_batch, "extend_seq_lens_cpu", None)
    if (getattr(forward_batch, "batch_size", None) != 1 or type(tokens) is not int
            or type(p) is not list or len(p) != 1 or type(q) is not list or len(q) != 1
            or type(p[0]) is not int or type(q[0]) is not int or q[0] != tokens):
        return False
    return {LONG_PREFIX} <= p[0] <= {CAPACITY} - tokens
'''
OBSERVER = f'''
_seen = set()

def observe(stage, flags):
    rejected = tuple(name for name, eligible in flags if not eligible)
    key = stage, rejected
    if key not in _seen:
        _seen.add(key)
        print("{DISPATCH_MARKER}", stage, ",".join(rejected) or "eligible", flush=True)
'''


def model(source: str, *, inspect: bool = False, panel8_long: bool = False) -> str:
    anchor = '''        else:
            output, lse = attn(
                q,
                k,
                v,
                forward_batch,
                return_lse=True,
                **attention_kwargs,
            )
            head_groups = None
'''
    original = anchor.removeprefix('        else:\n').removesuffix('            head_groups = None\n')
    imports = 'target_extend, checked_long_chunk' if panel8_long else 'target_extend'
    extends = ' and checked_long_chunk(forward_batch, tokens)' if panel8_long else ''
    replacement = f'''        else:
            from {PACKAGE}._inkling_biasflow_scope import {imports}
            from sglang.srt.model_executor.forward_mode import ForwardMode

            if mode is ForwardMode.EXTEND and not self.is_local and not mxfp8 and 4096 <= tokens <= 12288{extends}:
                with target_extend(True):
{indent(original, '        ').rstrip()}
            else:
{indent(original, '    ').rstrip()}
            head_groups = None
'''
    out = _once(source, anchor, replacement)
    if inspect:
        point = '        if compact:\n            output = attn(\n'
        out = _once(out, point, f'''        if not self.is_local and tokens >= 1024:
            from {PACKAGE}._inkling_biasflow_scope import observe
            from sglang.srt.model_executor.forward_mode import ForwardMode as FarForwardMode
            observe("model", (("mode", mode is FarForwardMode.EXTEND), ("ordinary", not compact and not padded),
                              ("bf16", not mxfp8), ("rows", 4096 <= tokens <= 12288)))
''' + point)
    return out


PREDICATES = (
    ('arch', 'arch // 10 == 12 and not fake_mode and arch_forward_host is not None'),
    ('plan', 'arch_forward_plan is not None and not arch_forward_plan.transpose_qk_pv and not arch_forward_plan.split_qk_n'),
    ('tile', 'arch_forward_config is not None and arch_forward_config.compile_key == (64, 128, 1, 128)'),
    ('splits', 'num_splits == 1'), ('output', 'fp32_out_one_split and lse is not None'),
    ('shape', 'batch_size == 1 and (num_head, num_head_kv, head_dim, head_dim_v, page_size) == (24, 8, 128, 128, 128)'),
    ('dtype', 'q is not None and k is not None and v is not None and qv is None and q.dtype == k.dtype == v.dtype == torch.bfloat16'),
    ('lengths', 'cu_seqlens_q is not None and cu_seqlens_k is None and seqused_k is not None and seqused_q is None'),
    ('layout', 'not qk_blockscaled and not v_blockscaled and not pack_gqa and not local and causal'),
    ('bias', 'learnable_sink is None and bias is not None and tile_bias == 64 and rel_extent_padded == 1280'),
    ('modifiers', 'score_mod is None and mask_mod is None and aux_tensors is None and not use_block_sparsity'),
)
IMPORT_SCOPE = f'    from {PACKAGE}._inkling_biasflow_scope import active as _inkling_biasflow_active\n'
KEY_GATE = (IMPORT_SCOPE + '    static_far = (\n        _inkling_biasflow_active.get()\n'
            + ''.join(f'        and ({expr})\n' for _, expr in PREDICATES) + '    )\n')
DISPATCH_GATE = (IMPORT_SCOPE + f'    from {PACKAGE}._inkling_biasflow_scope import observe\n'
                 + '    if _inkling_biasflow_active.get():\n        observe("interface", (\n'
                 + ''.join(f'            ({name!r}, ({expr})),\n' for name, expr in PREDICATES)
                 + '        ))\n')


def dispatch_summary(log: str) -> dict:
    allowed = {'model': {'mode', 'ordinary', 'bf16', 'rows'}, 'interface': {name for name, _ in PREDICATES}}
    groups = {stage: set() for stage in allowed}
    if INSTALLED_MARKER not in log or ACTIVE_MARKER in log:
        raise ValueError('dispatch observer did not run isolated from the candidate')
    for line in log.splitlines():
        if DISPATCH_MARKER not in line:
            continue
        parts = line.split(DISPATCH_MARKER, 1)[1].split()
        if len(parts) != 2 or parts[0] not in allowed:
            raise ValueError('invalid static-far diagnostic event')
        stage, reason = parts
        codes = () if reason == 'eligible' else tuple(reason.split(','))
        if not set(codes) <= allowed[stage] or len(codes) != len(set(codes)):
            raise ValueError('invalid static-far diagnostic reason')
        groups[stage].add(codes)
    return {'diagnostic_only': True, 'stock_only': True,
            'observed_rejections': {stage: sorted(codes) for stage, codes in groups.items()}}


def interface(source: str, *, inspect: bool = False) -> str:
    anchor = '    batch_invariant = is_batch_invariant()\n    compile_key = (\n'
    gate = DISPATCH_GATE if inspect else KEY_GATE
    result = _once(source, anchor, '    batch_invariant = is_batch_invariant()\n' + gate + '    compile_key = (\n')
    if inspect:
        return result  # No experimental cache key or candidate call, even on eligible inputs.
    # The normal CuTe cache may return an already compiled object and skip
    # make_kernel entirely. Keep stock behavior unchanged, but sequester
    # this experimental lane in one process, and witness a real call.
    anchor = '    if compile_key not in _flash_attn_fwd.compile_cache:\n'
    result = _once(result, anchor, '''    if static_far:
        compile_key += ("inkling-static-far-v2",)
    fwd_cache = _inkling_far_cache if static_far else _flash_attn_fwd.compile_cache
    if compile_key not in fwd_cache:
''')
    old = '_flash_attn_fwd.compile_cache[compile_key]'
    if result.count(old) != 4:
        raise ValueError('unexpected native forward cache references')
    result = result.replace(old, 'fwd_cache[compile_key]')
    result = _once(result, '_flash_attn_fwd.compile_cache = _get_jit_cache("fwd")\n',
                   '_flash_attn_fwd.compile_cache = _get_jit_cache("fwd")\n_inkling_far_cache = {}\n'
                   '_inkling_far_launched = set()\n')
    result = _once(result, '            compiled_fwd(*call_args)\n', f'''            compiled_fwd(*call_args)
            if static_far and not _inkling_far_launched:
                _inkling_far_launched.add(True)
                print("{ACTIVE_MARKER}", flush=True)
''')
    return _once(result, '                plan=arch_forward_plan,\n            )\n',
                 '                plan=arch_forward_plan,\n'
                 '                **({"inkling_static_far": True} if static_far else {}),\n            )\n')


def runtime(source: str) -> str:
    original = '        plan: Sm120ForwardPlan,\n    ) -> FlashAttentionForwardSm120:\n'
    result = _once(source, original, original.replace('    ) ->', '        inkling_static_far: bool = False,\n    ) ->'))
    guard = indent(_GUARD, '    ')
    branch = f'''        if inkling_static_far:
            from cutlass import BFloat16
{guard}            from {PACKAGE}._inkling_biasflow_fwd import FlashAttentionForwardSm120 as StaticFarForward

            Kernel = StaticFarForward
            print("{COMPILED_MARKER}", flush=True)
'''
    return _once(result, '        return Kernel(\n', branch + '        return Kernel(\n')


def stage(root: Path, *, inspect: bool = False, panel8_long: bool = False) -> dict[Path, str]:
    if inspect and panel8_long:
        raise ValueError('panel8 long requires a real, explicitly selected candidate arm')
    stock = checked(root)
    def read(relative: str) -> str:
        data = (root / relative).read_bytes()
        if sha256(data).hexdigest() != FILES[relative]:
            raise ValueError('unexpected model dispatch source')
        return data.decode()
    output = {
        root / MODEL: model(read(MODEL), inspect=inspect, panel8_long=panel8_long),
        root / INTERFACE: interface(read(INTERFACE), inspect=inspect),
        root / SCOPE_PATH: SCOPE + (OBSERVER if inspect else LONG_SCOPE if panel8_long else ''),
    }
    if not inspect:
        output[root / RUNTIME] = runtime(stock[RUNTIME].decode())
        output[root / CANDIDATE] = transform(stock, split_far=True)[FORWARD]
    if any((root / path).exists() for path in (SCOPE_PATH, CANDIDATE)):
        raise ValueError('refusing to replace an existing experimental module')
    for path, source in output.items():
        compile(source, str(path), 'exec')
    return output


