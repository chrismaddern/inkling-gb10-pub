"""Partition only DFlash's 16-query KV reads, after local page translation."""
from collections import Counter

MARK = "DFlash split16 draft capture "
_seen = Counter()


def proof(log, sizes):
    if (not {1,2,4,8} <= sizes <= set(range(1,9)) or log.count(MARK) != len(sizes)
            or any(log.count(f"{MARK}{n}\n") != 1 for n in sizes)):
        raise ValueError("missing split draft graph")


class Bounds:
    def __init__(self, t, device):
        self.t = t
        self.shifts = t.tensor([-8,0], dtype=t.int32, device=device)
        self.cu = t.arange(0,65,8,dtype=t.int32,device=device)

    def read(self, index, q, pages, ends):
        t = self.t
        n = pages.shape[0]
        if (not 1<=n<=8 or pages.ndim!=2 or ends.shape!=(n,)
                or q.shape!=((16 if n==1 else 8*n),32,128) or q.dtype!=t.bfloat16
                or q.device!=pages.device or ends.device!=self.cu.device or ends.device!=q.device
                or ends.dtype!=t.int32 or index not in range(5)):
            raise ValueError("wrong split draft plan")
        # Original slot j maps only to 2*j and 2*j+1. The two ends are
        # prefix+8 and prefix+16. A dummy slot may carry a short sentinel.
        if t.cuda.is_current_stream_capturing():
            if _seen[n]!=index:
                raise ValueError("duplicate or reordered split draft capture")
            _seen[n]+=1
            if _seen[n]==5:
                print(MARK+str(n),flush=True)
        if n>1:
            return pages.contiguous(),(ends-8).clamp_min(1),self.cu[:n+1],None,8
        pair = (ends[:,None]+self.shifts).clamp_min(1).reshape(-1)
        tables = pages[:,None,:].expand(-1,2,-1).reshape(2*n,-1).contiguous()
        return tables,pair,self.cu[:2*n+1],None,8
