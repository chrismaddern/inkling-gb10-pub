"""Test the v2 builder using synthetic byte streams and a mock compiler."""
import contextlib
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compile_v2 as h


GOOD = sha256(b'synthetic').hexdigest()


class Diagnostic(unittest.TestCase):
    def test_fail_closed(self):
        for a,b in [(None,None),(GOOD,None),(h.V1,h.V1),(GOOD,h.V1),('bad','bad'),('0'*64,'0'*64)]:
            with patch.object(h,'FIRST',a),patch.object(h,'SECOND',b):
                with self.assertRaises(ValueError):
                    h.pair(lambda *args:self.fail('unqualified launch'),Path('/none'))

    def test_pair(self):
        with patch.object(h,'FIRST',GOOD),patch.object(h,'SECOND',GOOD):
            for last in [b'synthetic',b'changed']:
                responses = iter([b'synthetic',last])
                def fake(*args,timeout=20):
                    if args[0]=='image':
                        return json.dumps([dict(Id=h.CONFIG,Architecture='arm64',Os='linux',Config={})])
                    if args[0]=='ps':
                        return b''
                    self.assertEqual(args[0],'run')
                    v = next(responses)
                    return (sha256(v).hexdigest()+' '+str(len(v))+'\n').encode() + (v if v==b'synthetic' else b'')
                report,data = h.pair(fake,Path('/source'))
                self.assertEqual(len(report['samples']),2)
                self.assertEqual(data,b'synthetic' if last==b'synthetic' else None)
                self.assertNotEqual(report['expected'],h.V1)

    def test_fixed_argv(self):
        with TemporaryDirectory() as d, patch.object(h,'FIRST',GOOD),patch.object(h,'SECOND',GOOD):
            root = Path(d).resolve()
            inp = root/'input'
            inp.mkdir()
            out = root/'test.bin'
            args = h.command(root)
            self.assertTrue({'--rm','--runtime=runc','--network=none','--pull=never','--read-only'}<=set(args))
            flags,pins,digest = json.loads(args[-1])
            self.assertEqual(digest,GOOD)
            self.assertEqual(len(pins),6)
            self.assertIn("tmp = '/opt/in'",h.WORKER)
            worker = (h.WORKER.replace('/opt/forge-stock',str(root))
                      .replace('/opt/in',str(inp)).replace('/opt/out/highseed.so',str(out))
                      .replace("Path('/dev')", "Path("+repr(str(root))+")"))
            def mock(cmd,**opts):
                self.assertEqual(cmd,h.FLAGS[:-2]+['--frandom-seed=20261229']+
                                 h.FLAGS[-2:]+[str(inp/'rows.cu'),'-o',str(out)])
                self.assertTrue(opts['check'])
                out.write_bytes(b'synthetic')
            encoded = json.dumps([flags,{},GOOD])
            log = io.TextIOWrapper(io.BytesIO())
            with patch.object(subprocess,'run',side_effect=mock), patch.object(os,'getuid',return_value=123):
                with patch.object(sys,'argv',['-',encoded]),contextlib.redirect_stdout(log):
                    exec(compile(worker,'mock compiler','exec'),{})
            self.assertEqual(h.parse(log.buffer.getvalue())[2],b'synthetic')


if __name__=='__main__':
    unittest.main()
