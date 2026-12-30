"""Capture an eight-query draft per owner on every multi-owner replay key."""
from hashlib import sha256
from pathlib import Path
import sys

# Deployed bytes after the pinned SM121 sitecustomize's seven selector edits.
# test_mixed_pin.py reconstructs these from the original SGLang model.
PIN = '4f852bebcf73aa3949b4688e4850140f2da6326b7925a6cdeea5672f2e63a8ed'
READY = 'DFlash mixed model '+PIN
MARK = 'DFlash mixed graph '
HEAD = 'DFlash mixed selector '


def bind(model):
    path = Path(sys.modules[type(model).__module__].__file__)
    if (path.name!='dflash.py' or path.is_symlink() or sha256(path.read_bytes()).hexdigest()!=PIN
            or type(model).__name__!='DFlash2DraftModel' or len(model.layers)!=5):
        raise ValueError('unexpected DFlash model')
    verify(model,16)
    print(READY,flush=True)


def proof(log,sizes):
    if log.count(READY+'\n')!=1:
        raise ValueError('unverified mixed draft model')
    for tag in (MARK,HEAD):
        if log.count(tag)!=len(sizes) or any(
                log.count(f"{tag}{n} {width(n)}\n")!=1 for n in sizes):
            raise ValueError('incomplete mixed draft capture')


def width(n):
    if not 1<=n<=8:
        raise ValueError('unexpected draft owner count')
    return 16 if n==1 else 8


def verify(model,size):
    if model.block_size!=size or any(conv is None or conv.block_size!=size for layer in model.layers
            for conv in (layer.attention_conv,layer.mlp_conv)):
        raise ValueError('wrong draft convolution stride')


def gather(x,n):
    if x.shape[0]!=16*n:
        raise ValueError('wrong draft staging buffer')
    return x.reshape(n,16,*x.shape[1:])[:,:8].contiguous().flatten(0,1)


def expand(x):
    n,s = x.shape[:2]
    if not 2<=n<=8 or s not in (7,8):
        raise ValueError('unexpected live draft shape')
    out = x.new_zeros((n,s+8,*x.shape[2:]))
    out[:,:s].copy_(x)
    return out


def dispatch(model,forward,ids,positions,batch,**kwargs):
    import torch
    n = batch.batch_size
    size = width(n)
    verify(model,16)
    if (ids.shape!=(16*n,) or positions.shape!=(16*n,) or batch.out_cache_loc.shape!=(16*n,)
            or not batch.forward_mode.is_target_verify() or set(kwargs)-{'input_embeds'}):
        raise ValueError('inconsistent mixed capture')
    if torch.cuda.is_current_stream_capturing():
        print(MARK+f"{n} {size}",flush=True)
    if size==16:
        return forward(ids,positions,batch,**kwargs)
    if kwargs.get('input_embeds') is not None:
        kwargs['input_embeds'] = gather(kwargs['input_embeds'],n)
    # Metadata has already been bound at full stride. Scope the physical
    # addresses and convolution grouping to this capture's model call only.
    original = batch.out_cache_loc
    try:
        model.set_block_size(size)
        verify(model,size)
        batch.out_cache_loc = gather(original,n)
        output = forward(gather(ids,n),gather(positions,n),batch,**kwargs)
    finally:
        batch.out_cache_loc = original
        model.set_block_size(16)
        verify(model,16)
    h = output.hidden_states
    if h.shape!=(8*n,2304) or output.next_token_logits is not None:
        raise ValueError('unexpected draft output')
    output.hidden_states = expand(h.view(n,8,2304)).flatten(0,1)
    return output


def lattice(fn,model,hidden,anchors):
    import torch
    n = hidden.shape[0]
    size = width(n)
    if hidden.shape!=(n,16,2304) or anchors.shape!=(n,):
        raise ValueError('unexpected draft selector input')
    ids,scores = fn(model,hidden[:,:size],anchors)
    if (ids.shape!=(n,size-1,16) or scores.shape!=(n,size-1,16,16)):
        raise ValueError('unexpected draft selector output')
    if torch.cuda.is_current_stream_capturing():
        print(HEAD+f"{n} {size}",flush=True)
    if size==16:
        return ids,scores
    # Native buffers stay strided. Only seven real proposals per owner
    # can reach the multi-owner physical layout, acceptance and estimator.
    return expand(ids),expand(scores)
