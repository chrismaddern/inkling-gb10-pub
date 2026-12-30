"""Render and audit in a disposable Quays export. No service launch here."""
from bench import four_occupancy as occ
from collections import Counter
import json
import re
from bench import astra_quays, braid_rows, continuous as c, four_quays, paired_window

FULL = c.FULL
CONTEXT = FULL - 32768
ARMS = (("cold", 1), ("fixed16", 2), ("fixed4", 4), ("fixed16", 8))


def check(policy, slots):
    if type(slots) is not int or (policy, slots) not in ARMS:
        raise ValueError("unexpected profile")
    if CONTEXT not in (65536, 1048576) or FULL != astra_quays.FULL or FULL != four_quays.FULL:
        raise ValueError("inconsistent allocation profile")


def render(recipe, policy, slots):
    check(policy, slots)
    if policy == "cold":
        script = c.base_render(recipe, mode="reference")
        for key, value, default in (
            ("MAX_RUNNING_REQUESTS", 1, 48), ("CUDA_GRAPH_MAX_BS", 1, 48),
            ("CUDA_GRAPH_MAX_BS_PREFILL", 128, 12288), ("CHUNKED_PREFILL_SIZE", 12288, 12288),
            ("MAX_PREFILL_TOKENS", 12288, 12288),
        ):
            script = c.once(script, key + '="${' + key + ':-' + str(default) + '}"', f"{key}={value}")
        return c.once(script, "--page-size 128", f"--page-size 128 --max-total-tokens {FULL}")
    q = astra_quays if slots == 2 else four_quays
    return q.inject(braid_rows.inject(c.render(recipe, slots=slots, policy=policy, chunk=12288)))


def graph(log, kind, slots):
    matches = re.findall(r"Capture " + kind + r" CUDA graph end\. bs=\[([\d, ]+)\],[^\n]*?avail mem=(\d+\.\d+) GB\.", log)
    if len(matches) != 1:
        raise ValueError("missing or duplicate graph end")
    sizes, free = matches[0]
    shapes = [int(n) for n in sizes.split(",")]
    required = {1, 2, 4, 8} if slots == 8 else set(range(1, slots + 1))
    if not required <= set(shapes) <= set(range(1, slots + 1)) or len(set(shapes)) != len(shapes):
        raise ValueError("incomplete or oversized graph capture")
    return set(shapes), float(free)


def admission(log, policy, slots):
    check(policy, slots)
    pools = paired_window.pools(log, policy, slots)
    if policy == "cold":
        _, free = graph(log, "target decode", 1)
        if (pools["swa"] != 26112 or any(m in log for m in (
                "Braid attention:", "Quays:", "Capture draft verify CUDA graph", "INKLING_CONTINUOUS "))):
            raise ValueError("unexpected greedy geometry")
    else:
        q = astra_quays if slots == 2 else four_quays
        q.admission(log)
        padded = FULL + q.PAGE
        old = padded * 5 * 4096
        actual = old - q.saving()
        target, target_free = graph(log, "target verify", slots)
        draft, draft_free = graph(log, "draft verify", slots)
        free = min(target_free, draft_free)
        width = c.width(policy, slots)
        activation = re.findall(r"Installed native target batch shape counters: (\w+)", log)
        allocation = re.findall(r"Quays: allocated (\d+) bytes in place of (\d+)", log)
        captures = re.findall(r"Quays: captured (\d+) (\d+)", log)
        braid = re.findall(r"Braid attention: (\d+) (\d+) (True|False)", log)
        if (activation != [policy] or allocation != [(str(actual), str(old))]
                or sorted(captures) != sorted((str(n), str(i)) for n in draft for i in q.LOCAL)
                or sorted(braid) != sorted((str(n), str(qw), str(w)) for n,qw in occ.SHAPES for w in (False, True))):
            raise ValueError("unexpected active policy, allocation or verifier geometry")
    pools["headroom"] = min(pools["headroom"], free)
    if pools["headroom"] < (38 if CONTEXT == 65536 else 25):
        raise ValueError("insufficient graph or startup headroom")
    return pools


def audit(lines, policy, slots, *, require_full=True):
    check(policy, slots)
    if policy == "cold" or type(require_full) is not bool:
        raise ValueError("need fixed-width scheduled interval")
    lines = list(lines)
    counts = c.audit(lines, policy=policy, slots=slots)
    from bench import solo_rows
    hist=[0]*16
    buckets = {n: Counter() for n in range(1, slots + 1)}
    for line in lines:
        if c.DRAIN not in line:
            continue
        record = json.loads(line.split(c.DRAIN, 1)[1])
        singleton=[x for x in record['steps'] if x['phase']=='verify' and x['requests']==1]
        item=record['singleton']
        solo_rows.check(item,sum(x['calls'] for x in singleton),
                        sum(x['calls']*x['step_rows'] for x in singleton),
                        sum(x['calls'] for x in singleton if x['step_rows']==8),
                        sum(x['useful'] for x in record['progress'] if x['requests']==1))
        hist=[x+y for x,y in zip(hist,item,strict=True)]
        triples = record['triples']
        if type(triples)!=int or triples!=sum(step['calls'] for step in record['steps']
                                           if step['phase']=='verify' and step['requests']==3):
            raise ValueError('missing three-owner distribution')
        counts['triple_calls']=counts.get('triple_calls',0)+triples
        wide = record['unequal_eight']
        if type(wide)!=int or not 0<=wide<=sum(x['calls'] for x in record['steps']
                                             if x['phase']=='verify' and x['requests']==8):
            raise ValueError('bad eight-request distribution')
        counts['unequal_eight']=counts.get('unequal_eight',0)+wide
        unequal = record['unequal']
        if type(unequal)!=int or not 0<=unequal<=sum(step['calls'] for step in record['steps']
                                                    if step['phase']=='verify' and step['requests']==4):
            raise ValueError('bad distribution tally')
        counts['nonuniform_calls']=counts.get('nonuniform_calls',0)+unequal
        for step in record["steps"]:
            if step["phase"] == "verify":
                calls = step["calls"]
                buckets[step["requests"]].update(calls=calls, rows=calls * step["step_rows"],
                                                 graph_calls=calls * int(step["graph"]),
                                                 wide_calls=calls*int(step["step_rows"]==8*step["requests"]))
        for row in record["progress"]:
            n = row["requests"]
            batches, active, peak = row["batches"], row["active_rows"], row["peak_active"]
            all_n, joint = row["all_active"], row["joint_batches"]
            # For n>=2 the non-full joint launches contribute between 2
            # and n-1 active requests. Singleton launches contribute 0 or 1.
            if (type(all_n) is not int or not 0 <= all_n <= batches or (peak == n) != bool(all_n)
                    or (n == 1 and all_n != active)
                    or (n >= 2 and (not all_n <= joint or (n == 2 and all_n != joint)
                        or not n * all_n + 2 * (joint - all_n) <= active <=
                        n * all_n + (n - 1) * (joint - all_n) + batches - joint))):
                raise ValueError("inconsistent all-owner progress")
            buckets[n].update(batches=batches, active_rows=active, all_active=all_n,
                              useful=row["useful"], accepted=row["useful_accepts"])
    if require_full and (not counts["nonuniform_calls"] or not counts["unequal_eight"] or not buckets[4]["all_active"] or not buckets[slots]["all_active"]):
        raise ValueError("no measured batch progressed all requested owners")
    counts["by_owners"] = {str(n): dict(row) for n, row in buckets.items() if row}
    counts['singleton_prefixes']=hist
    counts["all_owner_steps"] = buckets[4]["all_active"]
    counts["all_eight_steps"] = buckets[8]["all_active"]
    return counts
