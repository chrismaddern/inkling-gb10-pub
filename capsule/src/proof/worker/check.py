"""Detached, read-only projected-far rehearsal. Never invoke a launcher."""
import argparse
import ctypes  # resolve stdlib before disabling dynamic loads
from hashlib import sha256
from importlib import import_module
from importlib.util import spec_from_loader
import json
import os
from pathlib import Path, PurePosixPath
from posixpath import normpath
import re
import stat
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
PAYLOAD = 'e4e53b28c8950ea93f26a0de25796b4390178d448ced372aeb81a3fbaa3e6019'
RECIPE = 'a08f976917249ebd4fdefd4be79af62f2cdeffe271226d4a7eba9d3ced336d10'
INDEPENDENT = '12c0834a320e3d6f9f00df28da3cb7f83c891011d9378364365fcf76183981aa'
COMMAND = '810c59edb76ae141406443f6a04524d46bec454d112ab5d5261f6311bea6cba5'
LIBRARY = '5069728f068c24047b763fd9550d8d4a08526464af77298a7878b39e411cd581'
PATCHES = '74c066c4198822f953119eb82f9c01c28c820041a0b762ff6435d46bacf00681'
INPUTS = '9f86bc45c043ec466b2c3edcd318e9e2343e9ecf7e6537410dfe230482f35952'
KERNELS = dict(
    joined='867508b5e0ae4d17abb7d67158f918d6d5f8d5bdd392b2cec5c8ad8337498681',
    crimp='12396a5ec2cd247c30664f64646fe9abb992f8f2489a7f1db4d3d620ab512bc8',
    sector='491076f71b0a383dbc369c3e06873e284df5ed87b2ef8e88068cbb900b877bcb')
INSTALL = ('bench.four_witness','bench.ranked_far','bench.braid_rows','bench.four_quays',
           'bench.continuous','bench.occupancy_install','bench.joined_panel',
           'research.wide.runtime','research.page_bank.install','research.prompt_snapshot.install','bench.forge_pack')
LOCAL = {'research','bench','adaptive'}
NO_GPU = {'torch','triton','sglang','cutlass','inkling_pico12'}
POLICY = 'managers/schedule_policy.py'
MOE = 'models/inkling_common/inkling2_moe.py'
MODEL = 'models/inkling2.py'


def require(ok):
    if not ok:
        raise ValueError('verification failed')


def digest(raw):
    return sha256(raw).hexdigest()


def pin(mapping):
    return digest(''.join(f'{mapping[k]}  {k}\n' for k in sorted(mapping)).encode())


def private(path):
    info = path.lstat()
    require(info.st_uid == os.getuid() and not info.st_mode & 0o077 and not path.is_symlink())


def read(path, expected):
    require(path.is_absolute() and path.resolve(strict=True) == path)
    with os.fdopen(os.open(path,os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK),'rb') as fp:
        st = os.fstat(fp.fileno())
        require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and 0 < st.st_size <= 4 << 20)
        data = fp.read((4 << 20)+1)
    require(digest(data) == expected)
    return data


def payload(root):
    private(root)
    require({f.name for f in root.iterdir()} == {'engine','check.py'})
    private(root/'check.py')
    require((root/'check.py').is_file() and (root/'check.py').stat().st_nlink==1)
    base = root/'engine'
    private(base)
    ledger = read(base/'SHA256SUMS',PAYLOAD).decode()
    files = {line[66:]:line[:64] for line in ledger.splitlines()}
    require(len(files)==83 and pin(files)==PAYLOAD)
    allow = set(files) | {'SHA256SUMS'}
    dirs = {p.as_posix() for k in files for p in Path(k).parents}
    stack = [base]
    while stack:
        for entry in stack.pop().iterdir():
            private(entry)
            k = entry.relative_to(base).as_posix()
            if entry.is_dir():
                require(k in dirs)
                stack.append(entry)
            else:
                require(k in allow)
    return {name:read(base/name,h) for name,h in files.items()}


class Sources:
    """Compile only authenticated local modules, without site packages or bytecode."""
    def __init__(self,files):
        self.files = files

    def find_spec(self,name,path,target=None):
        root = name.split('.')[0]
        require(root not in NO_GPU)
        if root not in LOCAL:
            return None
        key = name.replace('.','/')
        pkg = key+'.py' not in self.files
        require(not pkg or any(k.startswith(key+'/') for k in self.files))
        return spec_from_loader(name,self,is_package=pkg)

    def create_module(self,spec):
        return None

    def get_source(self,name):
        key = name.replace('.','/')
        return self.files.get(key+'.py',self.files.get(key+'/__init__.py',b'')).decode()

    def exec_module(self,module):
        # The native witness reads its own emit() with inspect.getsource().
        spec = module.__spec__
        path = spec.name.replace('.','/') + ('/__init__.py' if spec.submodule_search_locations is not None else '.py')
        module.__file__ = '/detached-engine/'+path
        exec(compile(self.get_source(spec.name),module.__file__,'exec'),module.__dict__)


def deny(event,args):
    if event.startswith(('socket.','subprocess.','ctypes.dlopen','os.spawn','os.exec')) or event in (
            'os.system','os.remove','os.rename','os.mkdir','os.link','os.symlink','os.fork','os.chmod'):
        raise RuntimeError('outside CPU rehearsal')
    if event=='open' and args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):
        raise RuntimeError('write blocked')


def inputs():
    from bench import four_witness as witness, ranked_cuts as cuts, long_prefill_pins as far
    from bench import astra_iso as braid, four_quays, continuous, occupancy_install, joined_panel
    from research.head import runtime as head
    from research.page_bank import install as demand
    values = dict(far.PINS)
    values['kernels/ops/attention/'+braid.KERNEL] = braid.PIN
    for table in ({witness.PATH:witness.SOURCE,POLICY:cuts.SCHEDULER,
                   'mem_cache/prefill_budget.py':cuts.BUDGET,MODEL:head.PIN,MOE:joined_panel.MOE_SHA},
                  four_quays.PINS,continuous.PINS,occupancy_install.PINS,demand.SOURCE):
        for rel,h in table.items():
            if table is occupancy_install.PINS and rel==four_quays.WORKER:
                continue  # preimage at this stage is Quays output
            key = normpath('srt/'+rel)
            require(key.startswith(('srt/','kernels/')) and values.setdefault(key,h)==h)
    from research.controller_pass import window
    for k,h in window.PINS.items():
        require(values.setdefault(k,h)==h)
    # The image input and the post-sitecustomize runtime model have distinct pins.
    source='5e480f3db1809ea0fa2dada1a00e2124234fdf58bc898dc44aed41991279678d'
    require(values.setdefault('srt/models/dflash.py',source)==source)
    values['srt/model_executor/model_runner_components/attention_backend_setup.py']='2fa381bfa7c7cb94b212c5883023329b75aa603c78b051e23175255080d9f765'
    return values


def command(files,recipe,source):
    from bench import joined_score_core as core, effort, four_witness, ranked_far
    from bench import astra_crimp_native, weight_hint, sector_down
    from research.four_joined_gate import runtime
    from research.prompt_snapshot import install
    raw = read(recipe,RECIPE)
    src = read(source,INDEPENDENT)
    require(core.operator.verify(source)==INDEPENDENT and core.operator.LIBRARY==LIBRARY)
    from bench.span_pieces import grouped
    kernels = dict(joined=runtime.generate(src).encode(),
                   crimp=grouped(weight_hint.crimp(astra_crimp_native.kernel(src),'values')).encode(),
                   sector=files['bench/sector.cu'])
    require({k:digest(v) for k,v in kernels.items()}==KERNELS and sector_down.SOURCE==KERNELS['sector'])
    args = SimpleNamespace(profile='sector16',cold_export=core.COLD,source=source)
    script = ranked_far.inject(install.inject(effort.render(core.render(args,raw,four_witness))))
    from bench import binding
    script = binding.inject(script)
    order = re.findall(r'python3 (?:-B )?-m ([.\w]+)',script)
    require(order==[*INSTALL,'sglang.launch_server'] and len(script.encode())==10033
            and digest(script.encode())==COMMAND)
    return script.encode(),kernels


class MemoryPath:
    """No filesystem writes. Installer changes compose against the last verified bytes."""
    def __init__(self,store,key=''):
        self.store = store
        self.key = key

    def __truediv__(self,name):
        key = normpath(self.key+'/'+name if self.key else name)
        require(key.startswith(('srt/','kernels/')) or key=='srt')
        return MemoryPath(self.store,key)

    def __str__(self):
        return self.key

    def __hash__(self):
        return hash((id(self.store),self.key))

    def __eq__(self,other):
        return isinstance(other,MemoryPath) and self.store is other.store and self.key==other.key

    def relative_to(self,base):
        require(self.store is base.store)
        return PurePosixPath(self.key).relative_to(base.key)

    def read_bytes(self):
        return self.store[self.key]

    def read_text(self):
        return self.read_bytes().decode()

    def is_symlink(self):
        return False

    def exists(self):
        return self.key in self.store


def patches(original):
    from bench import four_witness as witness, ranked_cuts as cuts, ranked_far, ttft_biasflow
    from bench import braid_rows, four_quays, continuous, occupancy_install as occ, joined_panel
    from research.head import runtime as head
    from research.page_bank import install as demand
    from research.prompt_snapshot import install
    from research.projected_snapshot import live
    store = dict(original)
    root = MemoryPath(store)
    srt = root/'srt'
    edits = {}

    def apply(step,changes):
        for path,text in changes.items():
            data = text.encode() if isinstance(text,str) else text
            compile(data,path.key,'exec')
            key = f'{step}/{path.key}'
            require(key not in edits and store.get(path.key)!=data)
            edits[key] = digest(data)
            store[path.key] = data

    apply('01',{srt/witness.PATH:witness.instrument((srt/witness.PATH).read_bytes()),
                srt/POLICY:cuts.transform((srt/POLICY).read_bytes())})
    apply('02',ranked_far.changes(ttft_biasflow,root))
    apply('03',braid_rows.changes(root/'kernels/ops/attention'))
    apply('04',four_quays.changes(srt))
    apply('05',continuous.changes(srt,'fixed16'))
    apply('06',occ.changes(srt))
    apply('07',{srt/MOE:joined_panel.instrument((srt/MOE).read_text())})
    text = head.patch((srt/MODEL).read_text())
    old = 'from research.head import runtime as head_screen'
    require(text.count(old)==2)
    apply('08',{srt/MODEL:text.replace(old,'from research.wide import runtime as head_screen')})
    apply('09',demand.changes(srt,'four'))
    from research.controller_pass import runtime as controller
    for k,h in controller.w.PINS.items():
        if k!='srt/'+MODEL:
            require(digest(store[k])==h)
    transformed = controller.transform(install.patch((srt/MODEL).read_bytes()))
    require(digest(transformed.encode())==controller.POST)
    apply('10',{srt/live.WORKER:live.patch((srt/live.WORKER).read_bytes()),
                srt/MODEL:transformed})
    from bench import forge_pack
    before = store['srt/speculative/dflash_worker_v2.py']
    require(digest(before)=='1a25350586a423fbc4d3661287628231e8ace83759f87a9a709a31c0c09bc309' and digest(store['srt/model_executor/model_runner_components/attention_backend_setup.py'])=='2fa381bfa7c7cb94b212c5883023329b75aa603c78b051e23175255080d9f765')
    apply('11',{root/'srt/speculative/dflash_worker_v2.py':forge_pack.instrument(before.decode()),
                root/'srt/model_executor/model_runner_components/attention_backend_setup.py':forge_pack.instrument_setup(store['srt/model_executor/model_runner_components/attention_backend_setup.py'].decode())})
    require(digest(store['srt/speculative/dflash_worker_v2.py'])=='4ea6a2826031ba544bf1f0710df5099136ae05498b9d98a350664adaafbd9892' and digest(store['srt/model_executor/model_runner_components/attention_backend_setup.py'])=='ed1774510bd729bd3633804e196f431759010a3250e9c608a778facf1c37b25b')
    changed = {k:v for k,v in store.items() if original.get(k)!=v}
    return edits,changed


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--inventory',action='store_true',help='list required external source digests only')
    for k in ('sglang','recipe','independent'):
        parser.add_argument('--'+k,type=Path)
    args = parser.parse_args()
    require(sys.flags.isolated and sys.dont_write_bytecode and sys.flags.no_site and not sys.flags.optimize)
    require(not any(k.split('.')[0] in LOCAL|NO_GPU for k in sys.modules))
    sys.addaudithook(deny)
    files = payload(ROOT)
    sys.meta_path.insert(0,Sources(files))
    for name in INSTALL:
        import_module(name)
    pins = inputs()
    require(pin(pins)==INPUTS)
    if args.inventory:
        require(not any((args.sglang,args.recipe,args.independent)))
        print(json.dumps(dict(runtime=pins,recipe=RECIPE,independent=INDEPENDENT,verified=False),sort_keys=True))
        return
    require(all((args.sglang,args.recipe,args.independent)))
    script,kernels = command(files,args.recipe,args.independent)
    from bench import ttft_biasflow
    require(not any(os.path.lexists(args.sglang / k)
                    for k in (ttft_biasflow.CANDIDATE,ttft_biasflow.SCOPE_PATH)))
    data = {k:read(args.sglang/k,v) for k,v in pins.items()}
    edits,changed = patches(data)
    require(pin(edits)==PATCHES and len(edits)==25 and len(changed)==20)
    require(not any(k.split('.')[0] in NO_GPU for k in sys.modules))
    print(json.dumps(dict(cpu_sources_verified=True,hardware_verified=False,publication=False,
                          script_bytes=len(script),script_sha256=digest(script),payload=PAYLOAD,
                          kernels={k:digest(v) for k,v in kernels.items()},runtime_inputs=len(pins),
                          runtime_pin=INPUTS,patch_pin=PATCHES,writes=edits,
                          final={k:digest(v) for k,v in changed.items()}),sort_keys=True))


if __name__=='__main__':
    try:
        main()
    except Exception:
        sys.exit('Rejected rehearsal. Check isolated interpreter, pristine inputs and private kit.')
