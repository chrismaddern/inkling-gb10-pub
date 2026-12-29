import re
from bench import continuous as c



































def pools(text, policy, slots):
    cold = policy == "cold"
    spec = policy not in ("cold", "target")
    chunk = 12288
    full = c.FULL
    sizes = re.findall(r"swa size: (\d+), full size: (\d+)", text)
    if len(sizes) != 1:
        raise ValueError("missing pool witness")
    swa = int(sizes[0][0])
    expected = [("Full ", "bfloat16", str(full)), ("SWA ", "bfloat16", str(swa))]
    if spec:
        expected.append(("", "bfloat16", str(full)))
    allocations = re.findall(
        r"(Full |SWA |)KV Cache is allocated\. dtype: torch\.(\w+), #tokens: (\d+),",
        text,
    )
    ready = re.findall(
        rf"max_total_num_tokens={full}, chunked_prefill_size={chunk}, max_prefill_tokens={chunk}, max_running_requests={slots}, context_len=1048576, available_gpu_mem=(\d+\.\d+) GB",
        text,
    )
    if (
        int(sizes[0][1]) != full
        or swa < 26112
        or swa % 128
        or allocations != expected
        or len(ready) != 1
        or float(ready[0]) < (20 if cold else 25)
    ):
        raise ValueError("unexpected BF16 pools, memory or limits")
    return dict(swa=swa, full=full, headroom=float(ready[0]))


def witnesses(rows):
    return [r for r in rows if c.MARK in r or c.DRAIN in r]


def interval(before, final):
    pre = witnesses(before)
    all_ = witnesses(final)
    if (
        (pre and c.DRAIN not in pre[-1])
        or all_[: len(pre)] != pre
        or len(all_) == len(pre)
        or c.DRAIN not in all_[-1]
    ):
        raise ValueError("not a complete isolated interval")
    return all_[len(pre) :]
