"""Pinned q01 singleton policy for the original partitioned fifteen-step walk."""
from base64 import b85decode
from functools import lru_cache
from hashlib import sha256
import io

PIN = '92c62ab4e6e7fa01a5aaea4756e11c111d7d222494a5f9b3bb5afce93c96375d'
PRICE = (28.88,33.10,36.89,40.34,44.53,46.65,49.44,52.76,
         58.96,60.17,63.41,65.98,66.40,69.29,70.64,73.13)
MODEL = None


@lru_cache(maxsize=1)
def params(t, device):
    if device.type=='cuda' and t.cuda.is_current_stream_capturing():
        raise ValueError("q01 setup during capture")
    raw = b85decode(MODEL)
    if sha256(raw).hexdigest()!=PIN:
        raise ValueError("wrong width policy")
    return t.tensor(PRICE,device=device,dtype=t.float32),read(t,io.BytesIO(raw),device)


def choose(t, sampler, ids, scores, tokens):
    if (ids.shape!=(1,15,16) or scores.shape!=(1,15,16,16) or tokens.shape!=(1,15)
            or sampler.block_size!=16):
        raise ValueError("expected fifteen guesses at one owner")
    matches = ids==tokens.unsqueeze(-1)
    path = matches.int().argmax(-1)
    previous = t.cat((t.zeros_like(path[:,:1]),path[:,:-1]),dim=1)
    rows = scores.gather(2,previous[:,:,None,None].expand(-1,-1,1,16)).squeeze(2)
    p = t.softmax(rows.float()/.65,dim=-1).gather(2,path.unsqueeze(-1)).squeeze(-1)
    limit = cap(t,p,*params(t,ids.device))
    return t.where(matches.any(-1).all(),limit,t.ones_like(limit)).reshape(())


def read(t,path,device):
    import numpy as np
    params=[]
    with np.load(path,allow_pickle=False) as data:
        keys=set()
        for layer,(n,m) in enumerate(((96,60),(48,96),(15,48))):
            for tag,shape in [('weight',(n,m)),('bias',(n,))]:
                name=f'net.{2*layer}.{tag}'
                keys.add(name)
                a=data[name]
                if (a.dtype!=np.float32 or a.shape!=shape or not np.isfinite(a).all()
                        or not a.flags.c_contiguous):
                    raise ValueError('invalid coefficient')
                params.append(t.from_numpy(a).to(device))
        if set(data.files)!=keys:
            raise ValueError('unexpected parameters')
    return params


def cap(t,p,price,params):
    F=t.nn.functional
    if p.ndim!=2 or p.shape[1]!=15 or price.shape!=(16,):
        raise ValueError('unexpected split probabilities')
    s=p.cumprod(1)
    x=t.cat((p,s,-t.log(s.clamp_min(.001)),p*(1-p)),1)
    w0,b0,w1,b1,w2,b2=params
    x=F.silu(F.linear(x,w0,b0))
    x=F.silu(F.linear(x,w1,b1))
    gain=((10.+F.linear(x,w2,b2))*s).cumsum(1)
    value=F.pad(gain,(1,0))-price
    ok=((p>=0)&(p<=1)).all(1)&t.isfinite(value).all(1)
    return t.where(ok,1+value.argmax(1),1).to(t.int32)


