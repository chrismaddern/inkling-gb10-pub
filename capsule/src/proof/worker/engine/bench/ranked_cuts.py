"""Bound each continuation by the empty single-request window, independent of other users."""
from hashlib import sha256

CHUNK=12288
WINDOW=1024
PAGE=128
PHYSICAL=26112
CONTEXT=1<<20
MARK='Checked per-request greedy prefill geometry '
SCHEDULER='a94c0068be304688b873465873931cb238a2e2f72f58644b39a2794b5295f5d5'
BUDGET='c4ed5cf47bb088156a5d3bede87b9c6e56a7605eadc8690341439fb18aa47ad0'


def schedule(size):
    # Under overlap, when admitting chunk i, the last completed eviction
    # is from the start of chunk i-1, less one chunk and one local window.
    # One additional page is reserved by the native SWA budget.
    if size<=2*CHUNK+PAGE or size%PAGE:
        raise ValueError('unsupported pool')
    offsets={}
    prev=start=0
    while start<CONTEXT:
        retired=max(0,prev-CHUNK-WINDOW)
        cap=min(CHUNK,size-PAGE-(start-retired))
        if cap<=0 or cap%PAGE:
            raise ValueError('impossible prefill schedule')
        offsets[start]=cap
        prev,start=start,start+cap
    return offsets


CAPS=schedule(PHYSICAL)


def limit(prefix,offered,page):
    if (type(prefix)!=int or prefix not in CAPS or type(offered)!=int
            or offered<=0 or page!=PAGE):
        raise ValueError('invalid native continuation budget')
    return min(CAPS[prefix],offered)


def transform(raw):
    if sha256(raw).hexdigest()!=SCHEDULER:
        raise ValueError('different scheduler')
    src=raw.decode()
    marker='        _rem_tokens = self.grid_continuation_limit(_rem_tokens, cand_extend_input_len)\n'
    insert=('        from bench import ranked_cuts\n'
            '        _rem_tokens = ranked_cuts.limit(req.prefix_len, _rem_tokens, self.page_size)\n')
    if src.count(marker)!=1:
        raise ValueError('ambiguous continuation')
    result=src.replace(marker,marker+insert)
    compile(result,'schedule_policy.py','exec')
    return result


def install(root):
    path=root/'managers/schedule_policy.py'
    if sha256((root/'mem_cache/prefill_budget.py').read_bytes()).hexdigest()!=BUDGET:
        raise ValueError('different prefill budget')
    path.write_text(transform(path.read_bytes()))
    print(MARK+SCHEDULER,flush=True)


def verify(log,pools):
    if log.count(MARK+SCHEDULER)!=1 or pools['swa']!=51584:
        raise ValueError('unconfirmed per-request prefill profile')
