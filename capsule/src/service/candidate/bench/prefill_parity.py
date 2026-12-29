import re
PAGE = 128

GREEDY_SWA = 26112

FULL_MIN = 1048576

MARKER = 'INKLING_GB10_PREFILL_PROFILE'

def check_prefill_profile(text, arm):
    if arm not in ('reference', 'fixed'):
        raise ValueError('unsupported prefill qualification arm')
    sizes = [(int(s), int(f)) for s, f in re.findall(r'swa size: (\d+), full size: (\d+)', text)]
    if len(sizes) != 1:
        raise ValueError('missing or ambiguous physical SWA/FULL pool receipt')
    swa, full = sizes[0]
    installed = f'{MARKER} virtual_swa={GREEDY_SWA} page={PAGE} full_min={FULL_MIN}' in text
    if (swa % PAGE or full < FULL_MIN or full % PAGE or
            (arm == 'reference' and (swa != GREEDY_SWA or installed)) or
            (arm == 'fixed' and (swa < GREEDY_SWA or not installed))):
        raise ValueError('startup disagrees with the cold greedy prefill profile')
    return dict(physical_swa=swa, physical_full=full, logical_prefill_swa=GREEDY_SWA)
