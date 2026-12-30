"""Development-only binding for an external, immutable DFlash2 bundle."""
import hashlib
import os
from pathlib import Path
from bench.trained_pins import MODEL,PACK,MOUNT,active

CONFIG='df8b1f466b0a35d6badc3e292ae94009727fe397c4335c296e99c5b86df4b4a9'
ROOT=str(Path(MOUNT).parent)
FILES={'backbone/config.json':CONFIG,'mix.safetensors':PACK,'backbone/model.safetensors':MODEL}


def need(value):
    if not value:
        raise ValueError('unexpected draft bundle')


def check(path):
    for here,names in ((path,{'backbone','mix.safetensors'}),
                       (path/'backbone',{'config.json','model.safetensors'})):
        need(here.resolve(strict=True)==here and here.is_dir() and here.stat().st_uid==os.getuid()
             and here.stat().st_mode&0o777==0o700 and {f.name for f in here.iterdir()}==names)
    for name,pin in FILES.items():
        f=path/name
        need(not f.is_symlink() and f.is_file() and f.stat().st_nlink==1 and
             f.stat().st_uid==os.getuid() and f.stat().st_mode&0o777==0o600)
        with f.open('rb') as fp:
            need(hashlib.file_digest(fp,'sha256').hexdigest()==pin)


def folder(root):
    return root.parent.parent/('draft-'+MODEL)


def bind(stack,bundle,info):
    m,=[v for v in info['Mounts'] if Path(v['Destination']).is_relative_to(ROOT)
        or Path(v['Source']).is_relative_to(bundle)]
    need(m['Source']==str(bundle) and m['Destination']==ROOT and m['Type']=='bind' and not m['RW'])
    cfg=info['Config']
    for key,value in (('FORGE_STOCK',str(stack)),('INKLING_DFLASH_BYTES','mx8,mx8w'),
                      ('INKLING_DFLASH_MIX_PATH',ROOT+'/mix.safetensors')):
        need([v for v in cfg['Env'] if v.startswith(key+'=')]==[key+'='+value])
    cmd=' '.join(cfg['Cmd']).split()
    flag='--speculative-draft-model-path'
    need(cmd.count('bench.forge_pack')==1 and cmd.count(flag)==1 and cmd[cmd.index(flag)+1]==MOUNT
         and not any(t.startswith(flag+'=') for t in cmd))


def inject(script):
    def once(a,b):
        nonlocal script
        need(script.count(a)==1)
        script=script.replace(a,b)
    prefix='-v "${STACK_ROOT}:${STACK_ROOT}:ro" '
    once(prefix,prefix+'-v "${TRAINED_DIR}:'+ROOT+':ro" -e FORGE_STOCK="${STACK_ROOT}" ')
    once('-e INKLING_DFLASH_MIX_PATH="${DRAFTER_MIX_PATH}"',
         '-e INKLING_DFLASH_MIX_PATH='+ROOT+'/mix.safetensors')
    once('--speculative-draft-model-path ${DRAFT_MODEL_DIR}','--speculative-draft-model-path '+MOUNT)
    end='PYTHONPATH=/opt/inkling-bench python3 -B -m research.prompt_snapshot.install && '
    once(end,end+'PYTHONPATH=/opt/inkling-bench python3 -B -m bench.forge_pack && ')
    return script
