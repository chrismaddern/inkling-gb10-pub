"""One SGLang environment setting, frozen before startup, absent from parent."""
import os

KEY='SGLANG_INKLING_DEFAULT_REASONING_EFFORT'
VALUE='0'
OPTION=f'-e {KEY}={VALUE} '


def render(script):
    mark='-e SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=1'
    if (KEY in script or KEY in os.environ or script.count(mark)!=1
            or script.count(' --network none ')!=1
            or script.count('--reasoning-parser inkling')!=1):
        raise ValueError('ambiguous default effort or changed server')
    if '--enable-multimodal' in script or '--disable-multimodal' in script:
        raise ValueError('conflicting image options')
    return script.replace(mark,OPTION+mark).replace('--reasoning-parser inkling',
        '--enable-multimodal --reasoning-parser inkling')


def observed(info):
    defs=[v for v in info['Config']['Env'] if v.split('=',1)[0]==KEY]
    if defs!=[KEY+'='+VALUE] or any(KEY in v for v in info['Config']['Cmd']):
        raise ValueError('missing or overridden native effort')
    cmd=' '.join(info['Config']['Cmd']).split()
    if cmd.count('--enable-multimodal')!=1 or any(
            v.startswith('--disable-multimodal') or v.startswith('--enable-multimodal=') for v in cmd):
        raise ValueError('missing or conflicting multimodal option')
    return {KEY:VALUE}
