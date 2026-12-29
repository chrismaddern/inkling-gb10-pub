import json,hashlib
from pathlib import Path
EOS = 200006

FRAME = {'<|content_thinking|>':'think', '<|content_text|>':'visible', '<|end_message|>':'end'}

ROOT = Path(__file__).resolve().parents[1]

TOKENIZER_SHA = '7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6'

TEMPLATE_SHA = '53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc'

def canonical(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))

def hash_bytes(x):
    return hashlib.sha256(x).hexdigest()

def tokenizer(root):
    # Both are standalone, local-only readers of the official tokenizer/template.
    # Do not import remote model code or chat integration from a model repository.
    from jinja2 import StrictUndefined, nodes
    from jinja2.ext import Extension
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from tokenizers import Tokenizer
    token_file = root / 'tokenizer.json'
    template_file = root / 'chat_template.jinja'
    token_data, template_data = token_file.read_bytes(), template_file.read_bytes()
    if hash_bytes(token_data) != TOKENIZER_SHA or hash_bytes(template_data) != TEMPLATE_SHA:
        raise ValueError('tokenizer and template must match the exact official checkpoint')
    t = Tokenizer.from_file(str(token_file))

    class Generation(Extension):
        # HF's generation block additionally tracks assistant spans during training.
        # For generation only, its text is emitted unchanged.
        tags = {'generation'}

        def parse(self, parser):
            line = next(parser.stream).lineno
            return nodes.CallBlock(self.call_method('body'), [], [],
                                   parser.parse_statements(['name:endgeneration'], drop_needle=True)).set_lineno(line)

        def body(self, caller):
            return caller()

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, undefined=StrictUndefined,
                                        extensions=[Generation])

    def raise_exception(msg):
        raise ValueError(msg)

    env.globals['raise_exception'] = raise_exception
    template = env.from_string(template_data.decode())
    raw = json.loads(token_data)
    special = {x['id']:FRAME.get(x['content'], 'other') for x in raw['added_tokens'] if x['special']}
    if not set(FRAME.values()) <= set(special.values()) or EOS not in special:
        raise ValueError('pinned Inkling framing IDs not available')
    return t, template, special, dict(tokenizer_sha=TOKENIZER_SHA, template_sha=TEMPLATE_SHA)
