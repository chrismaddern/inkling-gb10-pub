"""First-two-owner BF16 attention. Preserve every live row's original split and arithmetic."""
from hashlib import sha256
from textwrap import indent

KERNEL = 'inkling2_decode_attention_sm90.py'
RAW = '2a31afea7549ca4efd09216e6452547c50e9fddc7ca98f8b5bcad835b1d51c85'
BRAID = '4365ccdfa8040c2ebb2bea07cc22377db3d07caff47a09647655248734712454'
VARIANT = '74615cad57c1b6300bace89f7823c2a24f0ad704d8cdaf971c6a8316ea64655c'


def sha(text):
    return sha256(text.encode()).hexdigest()


def once(src, old, new):
    if src.count(old) != 1:
        raise ValueError('unexpected generator source')
    return src.replace(old,new)


def transform(stock):
    if sha(stock) != BRAID:
        raise ValueError('8e Braid required')
    # Regenerate from the pinned service. No arithmetic copied from another kernel.
    body = stock[stock.index('@triton.jit\ndef _decode_partials('):stock.index('def decode_partials(')]
    body = once(body, 'def _decode_partials(', 'def _quartet(')
    body = once(body, '    packed = tl.program_id(0) // HEADS_K',
                      '    packed = (tl.program_id(0) // HEADS_K) * 4')
    start = body.index('    first = 0')
    end = body.index('    rows = tl.arange(')
    body = body[:start] + '''    stop = seqlen + 3
    first = 0
    last_first = 0
    if WINDOW >= 0:
        first = tl.maximum(seqlen - QLEN - WINDOW, 0)
        last_first = tl.maximum(stop - QLEN - WINDOW, 0)
    begin = first // BLOCK_N
    finish = tl.cdiv(seqlen, BLOCK_N)
    same = (begin == last_first // BLOCK_N) & (finish == tl.cdiv(stop, BLOCK_N))
''' + body[end:]
    body = once(body, 'head_mask = rows < QLEN * GROUP', 'head_mask = rows < 4 * GROUP')
    prefix, rest = body.split('    for tile in range(tile_lo, tile_hi):\n')
    update, tail = rest.split('    stat = ')
    update = once(update, 'valid = (pos < seqlen)', 'valid = (pos < stop)')
    # Causal and window masks already use the individual query's q_pos. A
    # common tile range needs no per-row selects on the FP32 accumulator.
    guarded = update
    for name in ('l', 'acc', 'm'):
        anchor = '        ' + name + ' = '
        line, = [row for row in guarded.splitlines() if row.startswith(anchor)]
        owns = 'owns[:, None]' if name == 'acc' else 'owns'
        guarded = once(guarded, line, f'{anchor}tl.where({owns}, {line[len(anchor):]}, {name})')
    body = prefix + '''    if same:
        step = tl.cdiv(finish - begin, splits)
        start = begin + split * step
        end = tl.minimum(start + step, finish)
        for tile in range(start, end):
''' + indent(update, '    ') + '''    else:
        # Boundary group. Keep each query's original native split. Compact
        # only the gap before the rightmost interval, ignoring empty lanes.
        lo_row = tl.full((ROWS,), 0, tl.int32)
        if WINDOW >= 0:
            lo_row = tl.maximum(q_pos - WINDOW, 0) // BLOCK_N
        hi_row = tl.cdiv(q_pos + 1, BLOCK_N)
        per = tl.cdiv(hi_row - lo_row, splits)
        lo = lo_row + split * per
        hi = tl.minimum(lo + per, hi_row)
        live = head_mask & (hi > lo)
        start = tl.min(tl.where(live, lo, 2147483647), 0)
        end = tl.max(tl.where(live, hi, 0), 0)
        start = tl.minimum(start, end)
        right = tl.max(tl.where(live, lo, 0), 0)
        before = tl.max(tl.where(live & (lo < right), hi, start), 0)
        gap = tl.maximum(right - before, 0)
        for index in range(start, end - gap):
            tile = index + tl.where(index >= before, gap, 0)
            owns = (tile >= lo) & (tile < hi)
''' + indent(guarded,'    ') + '    stat = ' + tail
    wrapper = stock[stock.index('def decode_partials('):]
    anchor = '    tokens, heads_q, head_dim = q.shape\n'
    wrapper = once(wrapper, anchor, anchor + '''    if (seqused_k.shape[0],tokens) not in ((1,8),(1,16),(2,16)):
        return _unshared(q,k_cache,v_cache,page_table,seqused_k,rel_bias,softmax_scale,
                         window_size_left=window_size_left,k_scale=k_scale,v_scale=v_scale)
    if (heads_q != 24 or head_dim != 128 or k_cache.shape[1:] != (128,8,128)
            or page_table.shape[0] != seqused_k.shape[0] or window_size_left not in (None,1023)
            or any(x.dtype != torch.bfloat16 for x in (q,k_cache,v_cache))):
        raise ValueError('unexpected owner plan')
''')
    wrapper = once(wrapper,'_decode_partials[(batch * heads_k, splits)]',
                   '_quartet[(batch // 4 * heads_k, splits)]')
    wrapper = once(wrapper,'num_stages=2 if qlen == 1 else 3,',
                   'num_stages=1,')
    result = stock + '\n_unshared = decode_partials\n\n' + body + wrapper
    compile(result, KERNEL, 'exec')
    return result
