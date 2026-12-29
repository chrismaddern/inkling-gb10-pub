"""Build a synthetic-only SM120 source overlay. Never edit the installed package.

The original four math warps retain all Q/K/V/softmax operations. Warp 0
owns K and bias; the new warp 5 owns V. One 32-lane producer per ring,
not a 64-lane producer. See evidence/biasflow.md for sources and limits.
"""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from textwrap import indent

from bench.long_prefill_pins import FILES, FORWARD, PINS, RUNTIME

MARKER = 'BIASFLOW_192_SMEM'


def checked(root: Path) -> dict[str, bytes]:
    stock = {}
    for path, digest in PINS.items():
        data = (root / path).read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f'not the pinned native source: {path}')
        if path in (RUNTIME, FORWARD):
            stock[path] = data
    return stock


def _once(src: str, old: str, new: str) -> str:
    if src.count(old) != 1:
        raise ValueError(f'nonunique biasflow anchor: {old[:55].strip()}')
    return src.replace(old, new, 1)


_GUARD = '''        if not (
            Kernel is FlashAttentionForwardSm120 and dtype == BFloat16
            and head_dim == head_dim_v == 128 and qhead_per_kvhead == 3
            and paged_kv and not pack_gqa and is_causal and not is_local
            and config.compile_key == (64, 128, 1, 128)
            and has_bias and bias_block_size == 64 and rel_extent_padded == 1280
            and is_split_kv and plan.num_splits == 1 and not plan.split_qk_n
            and score_mod is None and mask_mod is None and not has_aux_tensors
        ):
            raise ValueError("unsupported biasflow specialization")
'''

_LAUNCH = f'''        assert self.num_threads == self.num_mma_threads == self.num_qk_threads == 128
        assert self.num_dma_threads == 32 and not self.paged_tma
        assert not self._uses_split_pv_warps() and self.bias_block_size == self.tile_m == 64
        # Batch, head count and physical page size are fixed by the synthetic
        # caller; tensor sizes can be symbolic while tracing this function.
        assert mO.element_type == Float32 and mLSE is not None and learnable_sink is None
        assert mPageTable is not None and mCuSeqlensQ is not None and mSeqUsedK is not None
        assert mCuSeqlensK is None and mSeqUsedQ is None
        assert 96 * 1024 <= SharedStorage.size_in_bytes() <= 99 * 1024
        print("{MARKER}", SharedStorage.size_in_bytes())
'''


def _independent(src: str) -> str:
    # Append one warp *after* all original threads. No consumer, empty-split,
    # named-barrier or descriptor-prefetch lane changes. Warp 5 gets local IDs.
    start = src.index('                elif warp_idx == 0:\n                    if const_expr(mPageTable is None):')
    call = src.index('                        self.load_paged_persistent(\n', start)
    stop = src.index('                elif warp_idx <= self.num_threads //', call)
    v_call = _once(src[call:stop], '                            tidx,\n',
                   '                            tidx - 160,\n                            v_only=True,\n')
    src = (src[:stop] + '                elif warp_idx == 5:\n' +
           '\n'.join(line[4:] for line in v_call.splitlines()) + '\n' + src[stop:])
    src = _once(src, 'block=[self.num_threads + self._num_dma_threads(), 1, 1]',
                'block=[192, 1, 1]')

    # Split the existing producer at compile time. Keep identical page lookup,
    # row predicates, transpose, commit and phase advances on the owning warp.
    begin = src.index('    def load_paged_persistent(')
    end = src.index('    @cute.jit', begin)
    body = src[begin:end]
    body = _once(body, '        tidx: Int32,\n',
                 '        tidx: Int32,\n        v_only: cutlass.Constexpr = False,\n')
    a = body.index('        bias_max_idx, num_bias_loads = Int32(0), Int32(0)')
    b = body.index('        if const_expr(self.paged_tma):', a)
    c = body.index('        paged_kv_manager = Sm120PagedKVManager.create(', b)
    d = body.index('            if const_expr(self.has_bias):', c)
    e = body.index('            pipeline_v.producer_acquire(', d)
    f = body.index('        pipeline_k.producer_tail(', e)
    # TMA K/V is explicitly excluded. V never acquires a bias barrier, and
    # only the K warp touches the dependent shear grid and bias descriptor.
    body = (body[:a] + '        if const_expr(not v_only):\n' + indent(body[a:b], '    ')
            + body[c:d] + '            if const_expr(v_only):\n' + indent(body[e:f], '    ')
            + '            else:\n' + indent(body[d:e], '    ')
            + '''        if const_expr(v_only):
            pipeline_v.producer_tail(producer_state_v)
        else:
            pipeline_k.producer_tail(producer_state_k)

''')
    return src[:begin] + body + src[end:]


def _matrix(src: str) -> str:
    # Accumulator-layout matrix loads (SGLang #55118), full-height only. The
    # ABI/height guards exclude the short-verify arithmetic changes in that PR.
    point = '                        sV=sV,\n                    )\n                mask = AttentionMask('
    src = _once(src, point, '''                        sV=sV,
                        bias_reader=cute.make_tiled_copy_C(
                            smem_copy_atom_QK, tiled_mma_qk
                        ).get_slice(tidx),
                    )
                mask = AttentionMask(''')
    src = _once(src, '        thr_mma_qk: cute.TiledMma,\n        sBias: cute.Tensor,',
                '        bias_reader: cute.TiledCopy,\n        sBias: cute.Tensor,')
    src = _once(src, '                mma_params.thr_mma_qk,\n                sBias,',
                '                smem_copy_params.bias_reader,\n                sBias,')
    start = src.index('            cS = cute.make_identity_tensor(', src.index('    def apply_sheared_bias('))
    end = src.index('            pipeline_bias.consumer_release(consumer_state)', start)
    return src[:start] + '''            source = bias_reader.partition_S(sBias)
            bias = cute.make_fragment_like(acc_S, self.dtype)
            cute.copy(bias_reader, source[None, None, None, consumer_state.index],
                      bias_reader.retile(bias))
            for i in cutlass.range(cute.size(acc_S.shape), unroll_full=True):
                acc_S[i] = acc_S[i] * base_softmax_scale
                acc_S[i] = acc_S[i] + bias[i].to(self.qk_acc_dtype)
''' + src[end:]


FAR_CUT = 'max(n_block_min_before_local_mask, min(n_block_upper, n_block_max - num_bias_loads))'
FAR_MARKER = 'BIASFLOW_STATIC_FAR_LOOP'


def _static_far(src: str) -> str:
    first = src.index('            for n_tile in cutlass.range(\n                n_block_upper - n_block_min_before_local_mask')
    last = src.index('            if const_expr(self.is_local and block_info.window_size_left is not None):', first)
    middle = src[first:last]
    near = _once(middle, 'n_block_upper - n_block_min_before_local_mask', 'n_block_upper - bias_cut')
    near = _once(near, 'apply_bias=(\n                        n_block_upper - n_tile - 1 >= n_block_max - num_bias_loads\n                    ),',
                 'apply_bias=True,')
    far = _once(near, 'n_block_upper - bias_cut', 'bias_cut - n_block_min_before_local_mask')
    far = _once(far, 'n_block_upper - n_tile - 1,', 'bias_cut - n_tile - 1,')
    far = _once(far, 'apply_bias=True,', 'apply_bias=False,\n                    ttft_unbiased=True,')
    src = src[:first] + f'            bias_cut = {FAR_CUT}\n' + near + far + src[last:]
    first = src.index('    def compute_one_n_block(\n')
    work = src[first:]
    work = _once(work, '        check_inf: cutlass.Constexpr = True,\n',
                 '        check_inf: cutlass.Constexpr = True,\n        ttft_unbiased: cutlass.Constexpr[bool] = False,\n')
    work = _once(work, '        if const_expr(self.has_bias):\n            self.apply_sheared_bias(\n', '''        if const_expr(ttft_unbiased):
            for i in cutlass.range(cute.size(acc_S.shape), unroll_full=True):
                acc_S[i] = acc_S[i] * base_softmax_scale
        elif const_expr(self.has_bias):
            self.apply_sheared_bias(
''')
    return src[:first] + work


def transform(stock: dict[str, bytes], *, split_far: bool = False) -> dict[str, str]:
    for name in (RUNTIME, FORWARD):
        if sha256(stock[name]).hexdigest() != FILES[name]:
            raise ValueError('wrong runtime or forward kernel')
    runtime = _once(stock[RUNTIME].decode(), 'from cutlass import Int32\n',
                    'from cutlass import BFloat16, Int32\n')
    runtime = _once(runtime, '        return Kernel(\n', _GUARD + '        return Kernel(\n')
    forward = _matrix(_independent(stock[FORWARD].decode()))
    anchor = '        grid_dim = TileScheduler.get_grid_shape(tile_sched_params)\n'
    launch = _LAUNCH
    if split_far:
        forward = _static_far(forward)
        launch += f'        print("{FAR_MARKER}")\n'
    forward = _once(forward, anchor, anchor + launch)
    changed = {RUNTIME: runtime, FORWARD: forward}
    for name, text in changed.items():
        compile(text, name, 'exec')
    return changed
