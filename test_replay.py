"""Check independent replay acceptance and rejection with the detached cold owner."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest

RELEASE = Path(__file__).resolve().parent
CHECK = r"""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

arm, work = map(Path, sys.argv[1:])
sys.path.insert(0, str(arm))
import owner as o
assert o.COLD
cold, candidate = work/'left',work/'right'
for d in (cold,candidate): d.mkdir()
tag=o.snap.EVENT
record=dict(request='b'*64,start=0,salt='c'*64)
event=tag+json.dumps(record)+'\n'
def write(d,pre,post,server=None):
    for name,text in [('before',pre),('after',post),('server',post if server is None else server)]:
        (d/(name+'.log')).write_text(text)
def rejected(fn,*args,**kwargs):
    try: fn(*args,**kwargs)
    except ValueError: return
    raise AssertionError('accepted contradictory event ledger')
marker=o.native.MARK+o.native.SOURCE+'\n'
write(cold,marker,marker)
write(candidate,'',event)
assert o.events(cold,cold=True)==([], '')
assert o.events(candidate,cold=False)[0]==[record]
rejected(o.events,candidate,cold=True)
write(candidate,event,'')
rejected(o.events,candidate,cold=False)
write(candidate,'',event,'')
rejected(o.events,candidate,cold=False)
write(candidate,'',event)
(cold/'service.startup.log').write_text(marker)
# Exercise the call site inside cold attestation. Isolate file reading from
# independent identity, native, memory, and admission checks tested elsewhere.
o.rows=lambda d:[{'arm':d.name}]
o.records=o.rows
o.warm.exact=lambda *a:dict(requests=1,exact=True)
o.proof.archive=lambda *a:'present'
o.generated=lambda ii:ii
o.load=lambda p:({o.effort.KEY:o.effort.VALUE} if p.name=='effort.json'
                 else dict(kib=dict(MemFree=3<<20,MemAvailable=13<<20),samples=2))
o.core.lines=lambda *a:[]
o.win.witnesses=lambda *a:[]
o.core.active=lambda:SimpleNamespace(admission=lambda *a:dict(ok=True))
o.quiet.verify=lambda *a:True
o.compare=Mock()
a=SimpleNamespace(out=cold,reference=candidate,requests=1,reference_pin='a'*64,
                  prove_four=True,export_pin='b'*64,config_sha='c'*64)
o.attest(a)
o.compare.assert_called_once_with(o.rows(candidate),o.rows(cold),[record],o.rows(candidate),o.rows(cold))
o.compare.reset_mock()
write(cold,marker,marker+event)
rejected(o.attest,a)
o.compare.assert_not_called()
"""


class TestReplay(unittest.TestCase):
    def test_separate_ledgers(self):
        with tempfile.TemporaryDirectory() as d:
            work=Path(d).resolve()
            kit=work/'kit'
            subprocess.run([sys.executable,'-IBS',RELEASE/'prepare.py',kit],check=True,
                           stdout=subprocess.DEVNULL,timeout=75)
            subprocess.run([sys.executable,'-IBS','-c',CHECK,kit/'service/cold',work],
                           check=True,cwd=work,timeout=60)


if __name__=='__main__':
    os.umask(0o077)
    unittest.main()
