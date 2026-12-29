"""Generic prompt likelihood requests. No special treatment of a corpus or client."""
def allowed(req):
    # A one-token response uses the prefill sample alone. Longer logprob
    # generations need a decode graph that retains the full unscreened logits.
    if not req.return_logprob:
        return not req.logprob.top_logprobs_num
    return (type(req.sampling_params.max_new_tokens) is int
            and req.sampling_params.max_new_tokens==1
            and type(req.logprob.top_logprobs_num) is int
            and 0<=req.logprob.top_logprobs_num<=5)
