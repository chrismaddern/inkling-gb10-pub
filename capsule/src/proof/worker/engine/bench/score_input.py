"""Greedy probabilities from complete target rows, independent of proposal logits."""
from collections import Counter
import json


def allowed(req):
    if not req.return_logprob:
        return not req.logprob.top_logprobs_num
    cap=req.sampling_params.max_new_tokens
    k=req.logprob.top_logprobs_num
    return type(cap) is int and 1<=cap<=16384 and type(k) is int and 0<=k<=5


def need(valid):
    if not valid:
        raise ValueError('unexpected target log probability path')


def executor(s):
    # After the real target forward but before compact-to-native scatter.
    a='        logits_output = target_verify.logits_output\n\n        if self.verify_epilogue is not None and target_verify.can_run_cuda_graph:'
    need(s.count(a)==1)
    return s.replace(a,'''        logits_output = target_verify.logits_output
        if batch.return_logprob:
            from bench import score_input
            logits_output.next_token_logits = score_input.dense(
                self, target_verify, layout, bs, logits_output)

        if self.verify_epilogue is not None and target_verify.can_run_cuda_graph:''')


def full(t,hidden,screened,rows,head,packed,ops,softcap,width,vocab,cap):
    # Inkling2 appends the normalized final-layer state as the last auxiliary
    # slice. Use exactly the packed target head and FP32 output ABI checked at
    # graph warmup. The original CUDA graph and its outputs are never changed.
    need(hidden.shape==(rows,4*width) and hidden.dtype==t.bfloat16
         and screened.shape==(rows,packed.n) and screened.dtype==t.float32
         and hidden.device==screened.device==head.device and head.dtype==t.bfloat16
         and (packed.k,packed.mt,ops.SET.wk)==(width,2,16)
         and head.shape==(packed.n,width) and 0<vocab<=packed.n and cap==30)
    x=hidden[:,-width:].contiguous()
    need(all(ops.eligible(v,packed) for v in x.split(16)) and ops.weight_current(head,packed))
    logits=t.empty((rows,packed.n),device=x.device,dtype=t.float32)
    for part,target in zip(x.split(16),logits.split(16),strict=True):
        ops.gemv(part,packed,target)
    softcap(logits,cap)
    logits[:,vocab:]=float('-inf')
    # Mismatch invalidates the run. Never resample, remap or change any ID.
    need(t.equal(logits.argmax(1),screened.argmax(1)))
    return logits


def dense(executor,result,layout,bs,output):
    import torch as t
    from inkling_pico12 import patches, ops
    from sglang.kernels.ops.activation.softcap import softcap_inplace_logits
    from research.wide import runtime as runtime
    from bench import four_occupancy as occ, continuous_runtime as counters
    llm=executor.model_runner.model.llm
    head=llm.lm_head.weight
    lp=llm.logits_processor
    rows=layout.total_verify_tokens
    occ.validate(layout,bs,rows)
    need(result.can_run_cuda_graph and executor.verify_epilogue is None
         and not t.cuda.is_current_stream_capturing() and head.is_cuda
         and lp.shard_softcap==30 and getattr(lp,'logit_scale',None) is None
         and not lp.do_tensor_parallel_all_gather and lp.vocab_size==runtime.V)
    packed=patches.HEADS[head.data_ptr()]
    need(packed.n==runtime.V and runtime._screen.w.data_ptr()==head.data_ptr()
         and runtime._screen.packed.data_ptr()==packed.buf.data_ptr())
    logits=full(t,output.hidden_states,output.next_token_logits,rows,head,packed,ops,
                softcap_inplace_logits,runtime.H,lp.config.vocab_size,lp.shard_softcap)
    counters._counts.dense[bs]+=1
    return logits


def audit(lines,marker,counts):
    total=Counter()
    for line in lines:
        if marker not in line:
            continue
        record=json.loads(line.split(marker,1)[1])
        observed=record['dense']
        need(type(observed) is dict)
        for key,calls in observed.items():
            paid=sum(x['calls'] for x in record['steps'] if x['phase']=='verify' and x['graph']
                     and str(x['requests'])==key)
            need(type(calls) is int and 0<calls<=paid)
            total[key]+=calls
    need(all(v<=counts['by_owners'][k]['graph_calls'] for k,v in total.items()))
    return dict(total)
