"""Disposable four-slot fixed-width worker only: bound local draft storage.

Never truncate global KV or change attention lengths. Each slot has a disjoint
bank; positions, not the target allocator's IDs or batch order, select rows.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
import os
import sys

PAGE = 128
FULL = 1081344
LOCAL = (0, 2, 4)
RING = 16384
BANKS = 9  # including the scheduler's dummy slot zero
ROWS = PAGE + BANKS * RING
POOL = "mem_cache/memory_pool.py"
WORKER = "speculative/dflash_worker_v2.py"
FA = "layers/attention/flashattention_backend.py"
PINS = {
    POOL: "4727fc80803cacb36047b28a22d0e820eb4e9fe45c11b95ede43d4abb060e91e",
    WORKER: "99bfa181ecc7ff206953ac996740c187fcf7a68326fdaed3c7367ef7a7b27a6f",
    FA: "9555d619d07d920e9aff54dca6bc46e61b060ba05c9016263fbf68db4fd47017",
}
INSTALLED = "Quays: eight slots installed"
READY = "Quays: draft windows checked"
POOLS = "Quays: BF16 rows 147584 1081472 147584 1081472 147584"
GRAPH = "Quays: captured "
ALLOCATING = ContextVar("draft_only", default=False)


def saving():
    return len(LOCAL) * (FULL + PAGE - ROWS) * 2 * 8 * 128 * 2


def address(owner, pos):
    if owner not in range(BANKS) or not 0 <= pos < FULL:
        raise ValueError("invalid owner or slot")
    return PAGE + owner * RING + pos % RING


def page(owner, idx):
    return address(owner, idx * PAGE) // PAGE


def window(layer):
    i = layer.layer_id
    if (
        i not in range(5)
        or layer.window_anchor_at_start
        or (layer.tp_k_head_num, layer.tp_v_head_num, layer.head_dim) != (8, 8, 128)
        or layer.sliding_window_size != (2047 if i in LOCAL else -1)
    ):
        raise ValueError("unmatched local/global draft")
    return i in LOCAL


def admission(log):
    if any(log.count(s + "\n") != 1 for s in (INSTALLED, READY, POOLS)) or any(
        f"{GRAPH}{b} {i}\n" not in log for b in (1, 2, 4, 8) for i in LOCAL
    ):
        raise ValueError("missing four-slot captures or allocations")


def policy_width():
    return {'fixed4': 4, 'fixed16': 16}[os.environ['INKLING_CONTINUOUS_POLICY']]


class Banks:
    def __init__(self, t, device):
        self.width = policy_width()
        self.t = t
        self.bases = t.arange(BANKS, device=device, dtype=t.int64) * RING + PAGE
        self.tables = (
            self.bases[:, None] // PAGE
            + t.arange(FULL // PAGE, device=device)[None, :] % (RING // PAGE)
        ).int()
        # Stage unambiguous dummy locations before the first live replay.
        self.dummy = t.arange(8 * self.width, device=device, dtype=t.int64) + PAGE
        self.scratch = self.dummy.clone()
        self.active = self.tables[:1].expand(8, -1).clone()
        self.seen = set()

    def write(self, owners, positions, lens=None):
        n = owners.numel()
        if (
            not 1 <= n <= 8
            or positions.numel() > 12288
            or positions.dtype != self.t.int64
        ):
            raise ValueError("unexpected local writes")
        starts = self.bases.index_select(0, owners.reshape(-1))
        if lens is None:
            if positions.numel() != n * self.width:
                raise ValueError("wrong fixed stride")
            return (positions.view(n, self.width) % RING + starts[:, None]).flatten()
        if len(lens) != n or min(lens) < 0 or sum(lens) != positions.numel():
            raise ValueError("unexpected prefill partition")
        offsets = self.t.cat(
            [starts[i].expand(length) for i, length in enumerate(lens)]
        )
        return positions.flatten() % RING + offsets

    def locations(self,n):
        from bench import mixed
        return self.scratch[:16] if n==1 else mixed.gather(self.scratch[:n*16],n)

    def stage(self, owners, positions):
        n = owners.numel()
        loc = self.write(owners, positions)
        self.scratch[: n * self.width].copy_(loc)
        self.active[:n].copy_(self.tables.index_select(0, owners.reshape(-1)))
        if n < 8:
            k = n * self.width
            self.scratch[k:].copy_(self.dummy[k:])
            self.active[n:].copy_(self.tables[:1].expand(8 - n, -1))
        return loc

    def read(self, layer, pages, shape, window_size, kwargs):
        n, cols = pages.shape
        if (
            not window(layer)
            or window_size != (2047, 2047)
            or not 1 <= n <= 8
            or not 0 < cols <= FULL // PAGE
            or tuple(shape) != (ROWS // PAGE, PAGE, 8, 128)
            or "max_seqlen_k" in kwargs
        ):
            raise ValueError("unsupported local plan")
        if (
            self.t.cuda.is_current_stream_capturing()
            and (n, layer.layer_id) not in self.seen
        ):
            self.seen.add((n, layer.layer_id))
            print(f"{GRAPH}{n} {layer.layer_id}", flush=True)
        # Preserve FA4's original planning bound rather than inferring the
        # logical history size from the shorter physical bank.
        kwargs["max_seqlen_k"] = FULL + PAGE
        return self.active[:n, :cols].contiguous()


@contextmanager
def allocate(worker, t):
    if (
        ALLOCATING.get()
        or worker.use_compact_draft_cache
        or worker.block_size != policy_width()
        or worker.draft_kv_ring is not None
        or worker._use_fused_kv_materialize
        or type(worker.draft_model).__name__ != "DFlash2DraftModel"
    ):
        raise ValueError("only stock split-rotary draft supported")
    layers = [m.self_attn.attn for m in worker.draft_model.layers]
    if [layer.layer_id for layer in layers] != list(range(5)) or tuple(
        i for i, layer in enumerate(layers) if window(layer)
    ) != LOCAL:
        raise ValueError("layer order")
    token = ALLOCATING.set(True)
    try:
        yield
    finally:
        ALLOCATING.reset(token)
    runner = worker.draft_model_runner
    p = runner.token_to_kv_pool
    if (
        not getattr(p, "_quays", False)
        or not 8 <= runner.req_to_token_pool.size < BANKS
    ):
        raise ValueError("unexpected private pool or owner range")
    rows = [ROWS if i in LOCAL else FULL + PAGE for i in range(5)]
    for bufs in (p.k_buffer, p.v_buffer):
        if len(bufs) != 5 or any(
            tuple(x.shape) != (r, 8, 128)
            or not x.is_contiguous()
            or x.dtype != t.bfloat16
            for x, r in zip(bufs, rows)
        ):
            raise ValueError("unverified draft backing")
    if p.get_kv_size_bytes() != (sum(rows) * 2048,) * 2:
        raise ValueError("unverified draft allocation")
    # Count actual storage, not views of the original full-depth allocation.
    stores = {
        x.untyped_storage().data_ptr(): x.untyped_storage().nbytes()
        for x in (*p.k_buffer, *p.v_buffer)
    }
    if len(stores) != 5 or sum(stores.values()) != sum(rows) * 4096:
        raise ValueError("unexpected physical storage")
    print(
        f"Quays: allocated {sum(stores.values())} bytes in place of {5 * (FULL + PAGE) * 4096}",
        flush=True,
    )
    print(POOLS, flush=True)
    worker._quays = Banks(t, worker.device)
    from bench.split16 import Bounds
    from bench import mixed
    mixed.bind(worker.draft_model)
    bounds = Bounds(t,worker.device)
    for layer in layers:
        if hasattr(layer,'_split16'):
            raise ValueError('duplicate partition')
        layer._split16 = bounds
    for i in LOCAL:
        layers[i]._quays = worker._quays
    print(READY, flush=True)


def allocate_halves(p, zeros, padded, shape, t):
    if (
        type(p).__name__ != "MHATokenToKVPool"
        or p.kv_cache_layout != "nhd"
        or p.store_dtype != t.bfloat16
        or p.page_size != PAGE
        or p.start_layer != 0
        or p.layer_num != 5
        or p.size != FULL
        or padded != FULL + PAGE
        or tuple(shape) != (padded, 8, 128)
    ):
        raise ValueError("unsupported private draft pool")
    p._quays = True
    return [zeros((2, ROWS if i in LOCAL else padded, 8, 128)) for i in range(5)]


def once(src, a, b):
    if src.count(a) != 1:
        raise ValueError("source anchor mismatch: " + a[:64])
    return src.replace(a, b)


def pool(src):
    a = """                        fused = [
                            _zeros((2, padded, *k_shape[1:]))
                            for _ in range(self.layer_num)
                        ]"""
    src = once(
        src,
        a,
        """                        from bench import four_quays
                        if four_quays.ALLOCATING.get():
                            fused = four_quays.allocate_halves(self,_zeros,padded,k_shape,torch)
                        else:
                            fused = [_zeros((2,padded,*k_shape[1:])) for _ in range(self.layer_num)]""",
    )
    a = "        # Derive from the real buffers when they exist (covers arbitrary layouts,"
    src = once(
        src,
        a,
        """        if getattr(self,'_quays',False):
            return [KvBufferDesc(f'{k}{i}', tuple(x.shape), row_bytes=x.stride(0)*itemsize,tokens_per_row=1)
                    for k,bufs in [('k',self.k_buffer),('v',self.v_buffer)] for i,x in enumerate(bufs)]
"""
        + a,
    )
    # A single slot index cannot be applied to all the banks. No transfers,
    # migration, disaggregation or physical slot moves in this isolated build.
    start = src.index("class MHATokenToKVPool(")
    for method in (
        "get_contiguous_buf_infos",
        "get_cpu_copy",
        "load_cpu_copy",
        "move_kv_cache",
    ):
        i = src.index("):\n", src.index("    def " + method + "(", start)) + 2
        src = (
            src[:i]
            + """\n        if getattr(self,'_quays',False):
            raise RuntimeError('unsupported mixed-pool transfer')"""
            + src[i:]
        )
    return src


def worker(src):
    a = """        with draft_tp_context(self.draft_parallel_layout):
            self._draft_worker.alloc_memory_pool("""
    src = once(
        src,
        a,
        """        from bench import four_quays
        with draft_tp_context(self.draft_parallel_layout), four_quays.allocate(self,torch):
            self._draft_worker.alloc_memory_pool(""",
    )
    a = "            draft_out = self.draft_model_runner.forward(forward_batch)"
    src = once(
        src,
        a,
        "            local_rows = self._quays.stage(batch.req_pool_indices,positions)\n"
        + a,
    )
    a = "                target_hidden=logits_output.hidden_states,\n                cache_loc=draft_cache_loc,"
    src = once(
        src,
        a,
        a
        + "\n                local_rows=self._quays.write(batch.req_pool_indices,positions.to(torch.int64),batch.extend_lens),",
    )
    for fn in (
        "_append_target_hidden_to_draft_kv_by_loc",
        "_append_target_hidden_sequential",
        "_append_target_hidden_decode",
    ):
        i = src.index("    def " + fn + "(")
        marker = "        self,\n" if fn.endswith("_sequential") else "        *,\n"
        j = src.index(marker, i) + len(marker)
        if j - i > 150:
            raise ValueError("signature")
        src = src[:j] + "        local_rows,\n" + src[j:]
    for a, b in (
        (
            "            target_hidden=hidden.reshape(-1, hidden.shape[-1]),",
            "local_rows",
        ),
        (
            "                cache_loc_2d=cache_loc_2d,\n                commit_lens=commit_lens,",
            "local_rows",
        ),
        (
            "                    cache_loc_2d=loc_buf.view(cache_loc_2d.shape),",
            "bank_buf",
        ),
        (
            "                ctx_cache_loc=cache_loc,\n                ctx_swa_cache_loc=swa_cache_loc,",
            "local_rows",
        ),
    ):
        src = once(
            src, a, a + "\n" + a[: len(a) - len(a.lstrip())] + "local_rows=" + b + ","
        )
    src = once(
        src,
        "inputs = (target_hidden, cache_loc, positions, commit_lens)",
        "inputs = (target_hidden, cache_loc, positions, commit_lens, local_rows)",
    )
    src = once(
        src,
        "hidden_buf, loc_buf, pos_buf, commit_buf = static",
        "hidden_buf, loc_buf, pos_buf, commit_buf, bank_buf = static",
    )
    a = "        # `cache_loc` arrives in the draft pool's id space"
    src = once(
        src,
        a,
        """        if self._use_fused_kv_materialize or swa_cache_loc is not None or local_rows.numel()!=num_tokens:
            raise RuntimeError('unexpected mixed draft append')
"""
        + a,
    )
    for a, b in [
        (
            "                            cache_loc_2d,",
            "local_rows.view_as(cache_loc_2d)",
        ),
        ("                    ctx_cache_loc,", "local_rows"),
    ]:
        src = once(
            src,
            "\n"
            + a
            + "\n"
            + " " * (len(a) - len(a.lstrip()))
            + "window_locs=layer_window_locs(",
            "\n"
            + " " * (len(a) - len(a.lstrip()))
            + b
            + ' if hasattr(attn.attn,"_quays") else '
            + a.strip()
            + "\n"
            + " " * (len(a) - len(a.lstrip()))
            + "window_locs=layer_window_locs(",
        )
    return src


def attention(src):
    src, decode = src.split("    def forward_decode(")
    # Do not allow any draft writes via a forward path that is not banked.
    i = decode.index("        if layer.window_anchor_at_start:")
    a = "    def get_fused_kv_write_buffers(self, layer, forward_batch):\n"
    src = once(src, a, a + "        if hasattr(layer,'_quays'): return None\n")
    decode = (
        decode[:i]
        + "        if hasattr(layer,'_quays'): raise RuntimeError('draft decode path')\n"
        + decode[i:]
    )
    a = """                        KVWriteLoc.for_layer(
                            forward_batch,
                            layer,
                            window_locs=window_write_locs(
                                self.runner_ids, self.forward_metadata.swa_out_cache_loc
                            ),
                        ),"""
    src = once(
        src,
        a,
        """                        KVWriteLoc(layer._quays.locations(forward_batch.batch_size),physical=True)
                        if hasattr(layer,'_quays') else
"""
        + a,
    )
    src += "    def forward_decode(" + decode
    a = """                q = q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim)
                result = self.flash_attn_with_kvcache(
                    q=q,
                    k_cache=key_cache,"""
    return once(
        src,
        a,
        """                if hasattr(layer,'_quays'):
                    if (ver!=4 or causal or use_cascade_attn or return_lse or use_local_attn
                        or not forward_batch.forward_mode.is_target_verify() or not save_kv_cache
                        or self.use_sliding_window_kv_pool or q.shape[0]!=(16 if page_table.shape[0]==1 else 8*page_table.shape[0])):
                        raise ValueError('unexpected local draft invocation')
                    page_table=layer._quays.read(layer,page_table,key_cache.shape,window_size,kwargs)
"""
        + a.replace("                result =", """                if hasattr(layer,'_split16'):
                    if (ver!=4 or causal or use_cascade_attn or return_lse or use_local_attn
                            or not forward_batch.forward_mode.is_target_verify() or not save_kv_cache):
                        raise ValueError('unsupported split16 draft read')
                    page_table,cache_seqlens,cu_seqlens_q,cu_seqlens_k,max_seqlen_q = layer._split16.read(
                        layer.layer_id,q,page_table,cache_seqlens)
                result ="""),
    )


def transform(key, raw):
    if sha256(raw).hexdigest() != PINS.get(key):
        raise ValueError("wrong runtime: " + key)
    src = {POOL: pool, WORKER: worker, FA: attention}[key](raw.decode())
    compile(src, key, "exec")
    return src


def changes(root):
    return {root / k: transform(k, (root / k).read_bytes()) for k in PINS}


def inject(script):
    a = "PYTHONPATH=/opt/inkling-bench python3 -m bench.braid_rows install && "
    if (
        "MAX_RUNNING_REQUESTS=8\n" not in script
        or sum(script.count("INKLING_CONTINUOUS_POLICY=" + key + " ") for key in ("fixed4","fixed16")) != 1
        or "--disable-radix-cache" not in script
    ):
        raise ValueError("requires isolated four-slot build")
    return once(
        script,
        a,
        a + "PYTHONPATH=/opt/inkling-bench python3 -m bench.four_quays install && ",
    )


if __name__ == "__main__":
    from bench.trace import ROOT

    if (
        sys.argv[1:] != ["install"]
        or os.getenv("INKLING_CONTINUOUS_POLICY") not in ("fixed4", "fixed16")
    ):
        raise SystemExit("private four-slot only")
    for path, src in changes(ROOT).items():
        path.write_text(src)
    print(INSTALLED, flush=True)
