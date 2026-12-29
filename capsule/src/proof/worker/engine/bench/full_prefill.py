"""One TP rank and no mixed chunks. Never increase a physical allowance."""
from collections import Counter
from contextvars import ContextVar

FULL = True
CAP = 12288
LABEL = ('4 slots, explicit salted causal snapshot, serial prefill, ' +
         ('12288 at all occupancies' if FULL else '12288 idle, 1024 with one, 512 with several'))
MARK = 'INVARIANT_PREFILL_V1 ' + LABEL
current = ContextVar('scheduled_reqs')
_offer = None


def bound(active):
    return CAP if FULL or not active else 1024 if active == 1 else 512


def limits(chunk, maximum, decoding, page):
    global _offer
    if (page != 128 or type(decoding) is not int or not 0 <= decoding <= 4 or
            any(type(i) is not int or i <= 0 for i in (chunk,maximum))):
        raise ValueError('unexpected scheduler geometry')
    # An unsuccessful poll can be superseded before any EXTEND.
    _offer = decoding,chunk,maximum
    cap = bound(decoding)
    return min(cap,chunk),min(cap,maximum)


def sample(n, rows, graph, owners):
    global _offer
    reqs = current.get()
    if n!=1 or len(reqs)!=1 or _offer is None:
        raise ValueError('unexpected prefill launch')
    req = reqs[0]
    total = len(req.origin_input_ids)
    if req.rid not in owners:
        owners[req.rid] = (len(owners),total,0)
    index,initial,start = owners[req.rid]
    if total!=initial or not 0 <= start < total or not 0 < rows <= total-start:
        raise ValueError('invalid continuation')
    owners[req.rid] = (index,total,start+rows)
    item = [*_offer,rows,index,total,start,int(bool(graph))]
    _offer = None
    return item


from bench import ranked_cuts

def validate(items,calls,rows):
    if (not isinstance(items,list) or type(calls) is not int or calls!=len(items)
            or type(rows) is not int):
        raise ValueError('inconsistent prefill tally')
    seen = {}
    for item in items:
        if not isinstance(item,list) or len(item)!=8 or any(type(x) is not int for x in item):
            raise ValueError('bad prefill event')
        active,chunk,maximum,size,index,total,start,graph = item
        if (not 0<=active<=4 or not 0<size<=min(chunk,maximum,bound(active),total-start)
                or not 0<total<=1048576 or graph not in (0,1)
                or (index not in seen and index!=len(seen))
                or seen.get(index,(total,0))!=(total,start)
                or (FULL and (start not in ranked_cuts.CAPS or size!=min(ranked_cuts.CAPS[start],total-start)))):
            raise ValueError('noncanonical prefill boundary or owner')
        seen[index]=(total,start+size)
    if sum(i[3] for i in items)!=rows or any(t!=o for t,o in seen.values()):
        raise ValueError('incomplete or unbilled prefill')


def reconcile(counts,lengths,joining=False):
    items = counts['full_offers']
    if Counter(i[5] for i in items if i[6]==0)!=Counter(lengths):
        raise ValueError('prefill lengths disagree with clients')
    if joining and any(not any(i[0]>0 and i[5]==n and i[6]==0 for i in items)
                       for n in lengths[2:]):
        raise ValueError('missing long admission alongside active decoders')


def admission(log):
    if log.count('INVARIANT_PREFILL_V1 ')!=1 or log.count(MARK)!=1:
        raise ValueError('prefill policy not confirmed')
