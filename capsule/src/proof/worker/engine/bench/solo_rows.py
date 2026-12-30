"""Singleton real-prefix masking for the unchanged four-owner physical graph set."""
from collections import Counter

MARK = 'Singleton MoE prefix captures '
_visits = Counter()
_banks = {}
_stream = None
_pending = None


def mask(t,x,pair):
    n,w=pair
    if n!=1:
        return x
    if w not in (4,8,16) or x.shape!=(w,2304) or x.dtype!=t.bfloat16 or not x.is_cuda:
        raise ValueError('unexpected singleton activation')
    capture=t.cuda.is_current_stream_capturing()
    if w not in _banks:
        if capture:
            raise ValueError('missing eager singleton mask')
        index=t.arange(w,dtype=t.int32,device=x.device)[:,None]
        _banks[w]=index,t.ones_like(index,dtype=t.bool)
    if capture:
        _visits[w]+=1
        if _visits[w]>48:
            raise ValueError('repeated singleton capture')
        if _visits[w]==48:
            print(MARK+str(w),flush=True)
    elif _visits[w]:
        raise ValueError('unexpected eager singleton after capture')
    return t.where(_banks[w][1],x,x[:1])


def dispatch(sampler):
    global _pending,_stream
    import torch as t
    decision=sampler.singleton_width
    stream=t.cuda.current_stream(decision.device)
    if (_pending is not None or decision.ndim or decision.dtype!=t.int32
            or _visits!={4:48,8:48,16:48} or _stream is not None and stream!=_stream):
        raise ValueError('bad singleton dispatch')
    _stream=stream
    d=decision.item()
    if type(d)!=int or not 1<=d<=16:
        raise ValueError('invalid row limit')
    width=4 if d<=4 else 8 if d<=8 else 16
    index,live=_banks[width]
    t.lt(index,decision,out=live)
    _pending=(d,width)
    return width


def confirm(width):
    global _pending
    if _pending is None or _pending[1]!=width:
        raise ValueError('missing or mismatched singleton verification')
    d,_=_pending
    _pending=None
    return d


def complete():
    if _pending is not None:
        raise ValueError('unobserved singleton verification')


def proof(log):
    if log.count(MARK)!=3 or any(log.count(MARK+str(w)+'\n')!=1 for w in (4,8,16)):
        raise ValueError('incomplete singleton MoE proof')


def check(hist, calls, physical, wide, useful):
    if (not isinstance(hist,list) or len(hist)!=16 or any(type(x)!=int or x<0 for x in hist)
            or not all(type(n)==int and n>=0 for n in (calls,physical,wide,useful))
            or sum(hist)!=calls or sum(hist[4:8])!=wide
            or 4*sum(hist[:4])+8*wide+16*sum(hist[8:])!=physical
            or not useful<=sum(i*x for i,x in enumerate(hist,1))<=physical):
        raise ValueError('singleton prefix and paid work disagree')
