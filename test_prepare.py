"""Offline reconstruction and rejection checks. Requires no GPU or network."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent


class TestReconstruction(unittest.TestCase):
    def invoke(self, source, output, *, valid):
        cmd = [sys.executable, '-IBS', source/'prepare.py', output]
        p = subprocess.run(cmd, cwd=output.parent, env={'PATH':''}, capture_output=True, timeout=75)
        self.assertEqual(p.returncode==0, valid, p.stderr[:240])
        if valid:
            result = json.loads(p.stdout)
            self.assertEqual(result['files'],198)
            self.assertFalse(result['launched'])
            self.assertEqual(result['seals']['service'],
                             '4a65da98e9a4d4b3ab0b106ce735080abb7dbf78df0ee07da300ba76ae383c32')
            self.assertTrue(all(not f.stat().st_mode & 0o077 for f in output.rglob('*')))

    def test_reconstruct_and_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d).resolve()/'bundle'
            self.invoke(HERE, out, valid=True)
            self.invoke(HERE, out, valid=False)

    def test_reject_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            source = root/'copy'
            shutil.copytree(HERE/'capsule',source/'capsule')
            for name in ('prepare.py','exercise.py'):
                shutil.copyfile(HERE/name,source/name)
            payload = source/'capsule/layout.json'
            raw = payload.read_bytes()
            payload.write_bytes(raw.replace(b'pending',b'changed',1))
            self.invoke(source,root/'edited',valid=False)
            payload.unlink()
            payload.symlink_to(HERE/'capsule/layout.json')
            self.invoke(source,root/'linked',valid=False)
            self.assertFalse((root/'edited').exists() or (root/'linked').exists())

    def test_reject_git_and_shared_storage(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            shared = root/'public'
            shared.mkdir()
            shared.chmod(0o755)
            self.invoke(HERE,shared/'unsafe',valid=False)
            (root/'.git').mkdir()
            self.invoke(HERE,root/'unsafe',valid=False)


if __name__=='__main__':
    os.umask(0o077)
    unittest.main()
