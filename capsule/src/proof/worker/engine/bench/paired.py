from pathlib import Path
import json
import hashlib


















ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_SHA = '7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6'
TEMPLATE_SHA = '53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc'


def canonical(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def hash_bytes(x):
    return hashlib.sha256(x).hexdigest()
