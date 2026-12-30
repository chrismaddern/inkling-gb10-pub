import re
MODEL='1fc78dcfa2ed65af9457a11fd3c2f82d1f8e864e5cf7d353b6894ec7dd1ce1c4'
PACK='5d19ce11bed1e9639ea45ebb3d25c6b1dc39f734886c9869167dcd9020439cc4'
MARK='Verified packed Forge draft: '
TAP='Forge: verified applied target taps'
MOUNT='/opt/inkling-trained/backbone'
MESSAGES=('mx8: 30 drafter linears', 'mx8w: 20 of 30 drafter linears on b12x MXFP8 ', 'TP hot-vocab draft head ready (FP8): 49152/200058 local rows (global hot_n=49152, tp=1,')
def active(log,digest):
    rows=re.findall(re.escape(MARK)+r'([0-9a-f]{64}) (\d+)',log)
    if (not re.fullmatch('[0-9a-f]{64}',digest) or len(rows)!=1 or rows[0][0]!=digest or
        int(rows[0][1])<=0 or log.count(MARK)!=1 or log.count(TAP)!=1 or 'n295:' in log
        or any(log.count(k)!=1 for k in MESSAGES)
        or f"'speculative_draft_model_path': '{MOUNT}'" not in log):
        raise ValueError('missing active draft evidence')
    return int(rows[0][1])
