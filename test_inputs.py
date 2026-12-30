"""Local tests for file selection, publisher identity, failure and restart."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import os
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inputs


class TestInputs(unittest.TestCase):
    def test_lock(self):
        for full, count, size in [(False,55,2710110),(True,617,21108279963)]:
            picked = inputs.plan(full)
            self.assertEqual(len(picked), count)
            self.assertEqual(sum(v['bytes'] for _,_,v in picked),size)
            self.assertTrue(all(v['source'] or full for _,_,v in picked))

    def test_limits(self):
        row = dict(bytes=3, sha256=sha256(b'abc').hexdigest())
        for data in (b'abc',b'abc0',b'ab',b'xyz'):
            if data==b'abc':
                inputs.transfer(BytesIO(data),None,row)
            else:
                with self.assertRaises(ValueError):
                    inputs.transfer(BytesIO(data),None,row)
        with self.assertRaises(ValueError):
            inputs.transfer(BytesIO(b'abc'),None,row | dict(git='0'*40))

    def test_sources(self):
        inputs.allowed('https://huggingface.co/example')
        inputs.allowed('https://media.hf.co/file',True)
        for address in ('http://huggingface.co/test','https://example.org/test',
                        'https://huggingface.co:444/','https://example.org.huggingface.co.invalid'):
            with self.assertRaises(ValueError):
                inputs.allowed(address,True)

    def test_restart(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t).resolve()
            src, dest = d/'source',d/'copy'
            src.mkdir()
            dest.mkdir()
            body = b'local test'
            (src/'item').write_bytes(body)
            one = [('item', '', dict(bytes=len(body),sha256=sha256(body).hexdigest()))]
            self.assertEqual(inputs.populate(dest,one,False,src)['added'],1)
            self.assertEqual(inputs.populate(dest,one,False,src)['added'],0)
            (dest/'item').write_bytes(b'modified')
            with self.assertRaises(ValueError):
                inputs.populate(dest,one,False,src)
            self.assertEqual((dest/'item').read_bytes(),b'modified')


if __name__=='__main__':
    os.umask(0o077)
    unittest.main()
