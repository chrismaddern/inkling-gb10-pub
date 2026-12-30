"""Pin every touched runtime file and install only inside the disposable target."""
from hashlib import sha256
import os

RUNNER = "model_executor/runner/decode_cuda_graph_runner.py"
WORKER = "speculative/dflash_worker_v2.py"
SCONV = "layers/attention/linear/inkling_sconv_backend.py"
PINS = {
    "models/inkling_common/kernels/sconv.py": "779a4509611eae50f91092383e54270d6734dfe3159988dc25c552888f06a534",
    "models/inkling_common/inkling2_sconv.py": "2de58deae0ec10dc853fa2f5314e934284cf9b7c6500e4e4ed9a512062238363",
    "../kernels/ops/mamba/inkling2_sconv.py": "1c5386ee3aeafd77731c015f6b42490106d1c6cad40729b2c02266928e46dc19",
    RUNNER: "3abc297f772027f3b173dcaf3748ec813ddcc43e80fc9614f6c7c7a92ee32fab",
    "model_executor/runner/base_cuda_graph_runner.py": "b9bde0ecda8ec4a071f5e101b79c6d0db501504a9fa4b1dab07b2371f6438710",
    "speculative/dflash_info.py": "fbd8947a36146ea4a63e4b962e0e806de4d230f765d3c78fbcf199591da57c2e",
    WORKER: "ac0d3790adac9f0ea4e8cd9a6f6bee631330369223bf6be76efdbd5c4645e940",
    SCONV: "6bf451345f4d56a651bc1d0277a09076e7be677878c3e2a75c3484be976d25d3",
    "speculative/ragged_verify.py": "4fa8567baddad3fd64a2369ce0fca9aa0c7714239e386077b8c15fda76c632ab",
    "speculative/dspark_components/dspark_verify.py": "35b88afcce324e6795cbebf4e9ebc87d7b9a977d81b956417fc1b47186d75de8",
    "../kernels/ops/speculative/dspark/dspark_accept.py": "eb94fce7945107d776ea2a84ca2db7301874d7b568b89358b1dd0b710c74dc50",
}


def once(s, a, b, count=1):
    if s.count(a) != count:
        raise ValueError("unexpected source near "+repr(a))
    return s.replace(a,b)


def runner(s):
    # Keep original capacity, including the largest sixteen-slot strided buffers.
    s = once(s, "        self.capture_num_tokens: Optional[list[int]] = (",
             """        if self.ragged_verify_mode:
            if (self.captured_req_width != 16 or self.max_bs != 8 or
                    list(self.capture_bs)!=sorted(set(self.capture_bs)) or not {1,2,4,8} <= set(self.capture_bs) <= set(range(1,9)) or
                    self.compile_bs or self.logits_graph_variants != (None,)):
                raise ValueError('unexpected target graph recipe')
            self.capture_bs = list(range(1,9))
        self.capture_num_tokens: Optional[list[int]] = (""")
    s = once(s, "        return num_tokens if self.ragged_verify_mode else bs",
             "        return occupancy.key(bs, num_tokens) if self.ragged_verify_mode else bs")
    # Keep owner count throughout capture. Equal numbers of rows do not
    # imply interchangeable convolution windows, cache locations or queries.
    i = s.index("    def _ragged_capture_slots(")
    j = s.index("    def _stage_ragged_verify_layout(",i)
    s = s[:i]+'''    def _capture_ragged_verify_layout(self, bs: int, num_tokens: int):
        if not self.ragged_verify_mode:
            return None
        from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout
        tag = occupancy.key(bs,num_tokens)
        if tag not in self._captured_ragged_layouts:
            self._captured_ragged_layouts[tag] = RaggedVerifyLayout.from_verify_lens(
                verify_lens_cpu=[num_tokens//bs+int(i<num_tokens%bs) for i in range(bs)], device=self.device, grid=[num_tokens])
        layout = self._captured_ragged_layouts[tag]
        occupancy.validate(layout,bs,num_tokens)
        return layout

'''+s[j:]
    s = once(s, 'self._capture_ragged_verify_layout(num_tokens)', 'self._capture_ragged_verify_layout(bs,num_tokens)')
    # Immutable equal widths need no writes into captured planner state.
    i = s.index("        # Without this refresh every replay")
    j = s.index("\n    @staticmethod",i)
    if "PadVerifyLayout.execute(" not in s[i:j]:
        raise ValueError("missing native staging")
    s = s[:i]+'''        # Same total and slot count. Per-owner lengths can vary at three and four.
        cap_layout = self._captured_ragged_layouts.get(graph_size_key)
        bs = occupancy.slots(graph_size_key)
        tokens = ragged_layout.graph_num_tokens
        if (occupancy.validate(ragged_layout,bs,tokens) != graph_size_key or
                occupancy.validate(cap_layout,bs,tokens) != graph_size_key):
            raise ValueError('wrong physical replay shape')
        if 3 <= bs <= 8:
            # Same number of real owners, no graph padding. Native copy order.
            cap_layout.verify_lens.copy_(ragged_layout.verify_lens)
            cap_layout.qo_indptr_device.copy_(ragged_layout.qo_indptr_device)
            cap_layout.extend_start_loc.copy_(ragged_layout.extend_start_loc)

'''+s[j:]
    s = once(s, "forward_batch.batch_size <= self._ragged_capture_slots(admission_tokens)",
             "occupancy.validate(ragged_layout,forward_batch.batch_size,admission_tokens) in self._captured_ragged_layouts")
    a = "        capture_range = (\n"
    s = once(s,a,"""        widths = list(reversed(occupancy.SHAPES)) if self.ragged_verify_mode else [
            (n,self.captured_req_width) for n in self.capture_bs]
"""+a)
    s = once(s,"reversed(self.capture_bs)", "reversed(widths)",2)
    s = once(s,"        for bs in capture_range:", "        for bs, width in capture_range:")
    s = once(s,"                                    num_tokens=bs * self.captured_req_width,",
             "                                    num_tokens=occupancy.physical(bs,width) if self.ragged_verify_mode else bs * width,")
    s = once(s,"                                    attention_variant,\n                                )\n",
             "                                    attention_variant,\n                                    **({'width':width} if self.ragged_verify_mode else {}),\n                                )\n")
    s = once(s,"""    ):
        num_tokens = size * self.captured_req_width
        bs = self._ragged_capture_slots(num_tokens) if self.ragged_verify_mode else size""",
             """        *, width: Optional[int] = None,
    ):
        bs = size
        num_tokens = occupancy.physical(bs,width) if width is not None else bs * self.captured_req_width""")
    s = once(s,"                    out = forward(\n                        forward_batch.input_ids,",
             """                    fn = occupancy.apply if self.ragged_verify_mode else None
                    dispatch = functools.partial(fn,forward) if fn is not None else forward
                    if self.model_runner.is_draft_worker:
                        from bench import mixed
                        if fn is not None or self.captured_req_width!=16:
                            raise ValueError('unexpected draft capture path')
                        dispatch = functools.partial(mixed.dispatch,self.model_runner.model,forward)
                    out = dispatch(
                        forward_batch.input_ids,""")
    i = s.index("            raw_num_token = graph_size_key = ragged_layout.graph_num_tokens")
    j = s.index("            self._stage_ragged_verify_layout(", i)
    s = s[:i]+'''            raw_num_token = padded_num_tokens = ragged_layout.graph_num_tokens
            bs = raw_bs
            graph_size_key = occupancy.validate(ragged_layout,bs,raw_num_token)
'''+s[j:]
    s = once(s, "self._ragged_capture_slots(self._replay_graph_key.size)", "occupancy.slots(self._replay_graph_key.size)")
    s = once(s, '"num_tokens" if self.ragged_verify_mode else "bs"', '"owner-width" if self.ragged_verify_mode else "bs"')
    s = once(s, "            output = self.backend.replay(self._replay_graph_key, forward_batch)",
             """            if self.ragged_verify_mode:
                if (self.raw_bs != self.bs or self.bs != forward_batch.batch_size or
                    self._replay_graph_key.size != occupancy.validate(
                        forward_batch.ragged_verify_layout,self.bs,self.raw_num_token)):
                    raise RuntimeError("wrong occupancy replay key")
            output = self.backend.replay(self._replay_graph_key, forward_batch)""")
    return s+"\n\nimport functools\nfrom bench import four_occupancy as occupancy\n"


def worker(s):
    if (s.count("cutoff_verify_lens=None if layout is None else layout.verify_lens,")!=1
            or s.count("cap_lens=None if layout is None else layout.verify_lens.to(torch.int32),")!=1):
        raise ValueError("missing native acceptance or retirement cap")
    a = "        self.candidate_out = torch.empty(\n"
    s = once(s,a,"        self.compact_three = torch.empty((3,), dtype=torch.int32, device=device)\n        self.compact_lens = torch.empty((4,), dtype=torch.int32, device=device)\n        self.eight_plan = torch.empty((4,8), dtype=torch.int32, device=device)\n        self.occupancy_long = torch.empty((), dtype=torch.bool, device=device)\n"+a)
    a = "        self.q_out[:bs].copy_(q_rows)\n"
    s = once(s,a,a+"""        if bs <= 2:
            from bench import four_occupancy
            four_occupancy.propose(torch,self,candidate_ids,scores,tokens)
        elif 3 <= bs <= 8:
            from bench import compact_rows
            compact_rows.assign(torch,self,candidate_ids,scores,tokens)
""")
    i = s.index("        confidence, verify_token_budget, layout = self._plan_verify(")
    j = s.index("        if run_compact:",i)
    s = s[:i]+'''        from bench import four_occupancy
        if batch.has_grammar or SIMULATE_ACC_LEN > 0 or not _is_all_greedy(sampling_info):
            raise ValueError("expected unadjusted greedy verification")
        layout = four_occupancy.plan(RaggedVerifyLayout,self,bs,self.device,draft_out.can_run_graph)
        confidence, verify_token_budget, run_compact = None, layout.graph_num_tokens, True
'''+s[j:]
    return once(s, "        verify.commit(\n", """        if not can_run_cuda_graph or cap_trim_lens is None:
            raise ValueError("native target did not use a captured, bounded verification")
        verify.commit(
""")


def limit_worker(s):
    # Transform the pinned native source *after* the existing occupancy patches.
    s=once(s,'self.occupancy_long = torch.empty((), dtype=torch.bool, device=device)',
             'self.occupancy_long = torch.empty((), dtype=torch.bool, device=device)\n        self.singleton_width = torch.empty((), dtype=torch.int32, device=device)\n        from bench import single\n        single.params(torch,self.singleton_width.device)')
    s=once(s,'        if run_compact:\n            target_out = self._run_compact_verify(',
           """        from bench import solo_rows
        if bs==1:
            if self._info_dumper.enabled or self._verify_executor is None:
                raise ValueError('unsupported secondary acceptance path')
            logical_limit = self._draft_sampler.singleton_width.reshape(1).clone()
        else:
            logical_limit = layout.verify_lens
        if run_compact:
            target_out = self._run_compact_verify(""")
    s=once(s,'cutoff_verify_lens=None if layout is None else layout.verify_lens,','cutoff_verify_lens=logical_limit,')
    s=once(s,'        verify.commit(\n','        solo_rows.complete()\n        verify.commit(\n')
    s=once(s,'block_accept_lens=(\n                None if cap_trim_lens is None else commit_lens + cap_trim_lens',
           'block_accept_lens=commit_lens if bs==1 else (\n                None if cap_trim_lens is None else commit_lens + cap_trim_lens')
    # Native compact mode creates an acceptance estimator even when the width
    # decision bypasses it. Do not train its counters on masked proposals.
    s=once(s,"""                cap_trim_lens=cap_trim_lens,
                layout=layout if run_compact else None,""","""                cap_trim_lens=None if bs==1 else cap_trim_lens,
                logical_limit=logical_limit,""")
    s=once(s,"""        layout: Optional[RaggedVerifyLayout],
    ) -> None:
        gamma = int(self.block_size) - 1
        num_graded_drafts = (
            torch.full_like(correct_len, gamma)
            if layout is None
            else torch.clamp(layout.verify_lens - 1, max=gamma)
        )""","""        logical_limit: torch.Tensor,
    ) -> None:
        gamma = int(self.block_size) - 1
        num_graded_drafts = torch.clamp(logical_limit - 1, max=gamma)""")
    return once(s,'cap_lens=None if layout is None else layout.verify_lens.to(torch.int32),',
                'cap_lens=logical_limit.to(torch.int32),')


_native_worker = worker
def worker(s):
    s = limit_worker(_native_worker(s))
    return once(s,"        candidate_ids, scores = _selector_lattice(self.draft_model, hs, block_ids[:, 0])",
        """        from bench import mixed
        candidate_ids, scores = mixed.lattice(_selector_lattice,self.draft_model,hs,block_ids[:,0])""")


def conv(s):
    s=once(s,"""            draft_token_num = forward_batch.spec_info.draft_token_num
            T = B * draft_token_num
            his_kwargs = dict(his_mode=HIS_ONES, draft_token_num=draft_token_num)""",
           """            from bench.four_occupancy import row_count
            T = row_count(forward_batch)
            lens = forward_batch.ragged_verify_layout.verify_lens
            # Real positive lengths supply both the row boundaries and
            # an always-true history bit, identical to HIS_ONES.
            his_kwargs = dict(his_mode=HIS_PREFIX, extend_seq_lens=lens, his_src=lens)""")
    i = s.index("            draft_token_num = forward_batch.spec_info.draft_token_num")
    j = s.index("            has_initial_state = torch.ones(",i)
    return s[:i]+"""            query_start_loc = forward_batch.ragged_verify_layout.qo_indptr_device
"""+s[j:]


def lexical(s):
    s = once(s, "        single.params(torch,self.singleton_width.device)",
        """        single.params(torch,self.singleton_width.device)
        from bench import recent
        recent.bind(torch,self.singleton_width.device)""")
    s = once(s, "            batch_output.next_draft_input = self._make_next_draft_input_prefill(",
        """            from bench import recent
            recent._state.prefill(batch,next_token_ids)
            batch_output.next_draft_input = self._make_next_draft_input_prefill(""")
    s = once(s, "            local_rows = self._quays.stage(batch.req_pool_indices,positions)",
        """            local_rows = self._quays.stage(batch.req_pool_indices,positions)
            from bench import recent
            recent._state.stage(batch)""")
    s = once(s, "    candidate_ids = candidate_ids.view(bs, num_pred, -1)",
        """    from bench import recent
    candidate_ids, unary_logits = recent._state.merge(draft_model,pred_hidden,candidate_ids,unary_logits)
    candidate_ids = candidate_ids.view(bs, num_pred, -1)""")
    return once(s,"        solo_rows.complete()", """        solo_rows.complete()
        recent._state.commit(batch,out_tokens,commit_lens)""")


def changes(root):
    from bench import score_input
    result = {}
    for name, pin in PINS.items():
        path = root/name
        raw = path.read_bytes()
        if path.is_symlink() or sha256(raw).hexdigest()!=pin:
            raise ValueError("wrong image source "+name)
        fn = {RUNNER:runner,WORKER:lambda s:lexical(worker(s)),SCONV:conv,'speculative/dspark_components/dspark_verify.py':score_input.executor}.get(name)
        if fn is not None:
            result[path] = fn(raw.decode())
            compile(result[path],name,"exec")
    return result


if __name__=="__main__":
    from bench import four_occupancy as policy
    from bench.trace import ROOT
    mode = os.environ[policy.ENV]
    if (os.environ["INKLING_CONTINUOUS_POLICY"]!="fixed16" or mode not in policy.FLAGS
            or os.environ["SGLANG_RAGGED_VERIFY_MODE"]!="compact"):
        raise ValueError("disposable compact worker only")
    for path, text in changes(ROOT).items():
        path.write_text(text)
    print(policy.READY,mode,flush=True)
