"""Pre-capture weight witness. Does not change any weights or forward methods."""

from __future__ import annotations

import os
from pathlib import Path

from bench.trace import ROOT, splice

MOUNT = '/opt/inkling-trained/backbone'
MARK = "Verified packed Forge draft: "
TAP_MARK = "Forge: verified applied target taps"


def confirm(module, expected, stock, quantize, interleave):
    import torch as t

    n = len(expected)
    live = module._idb_w8
    if (
        not t.equal(module.weight[:n], expected)
        or live.group != 32
        or not type(module.quant_method).__name__.startswith("Dfbytes")
        or not t.equal(interleave(live.scale.contiguous()), module._idf_b12x_sf)
    ):
        raise ValueError("unverified active b12x weights or scales")
    packed = quantize(expected, "mx")
    if not t.equal(live.q[:n].view(t.uint8), packed.q.view(t.uint8)) or not t.equal(
        live.scale[:n], packed.scale
    ):
        raise ValueError("inconsistent MXFP8 pack")
    old = quantize(stock, "mx")

    def unpack(p):
        return p.q.float().reshape(-1, 32) * t.exp2(
            p.scale.reshape(-1, 1).float() - 127.0
        )

    return int((unpack(packed) != unpack(old)).sum())


def recipe(worker, configured, sha, expected):
    TAPS = (5, 23, 41, 48)

    # The target constructs its capture list empty. Verify configuration
    # here and require a separate live proof at the actual target setter.
    if sha != expected:
        raise ValueError("Forge candidate digest mismatch")
    for key, actual, wanted in (
        ("configured taps", tuple(configured), TAPS),
        ("_mask_token_id", worker._mask_token_id, 200056),
        ("block_size", worker.block_size, 16),
        ("_noise_embed_scale", worker._noise_embed_scale, 1),
    ):
        if actual != wanted:
            raise ValueError(f"Forge {key}: got {actual!r}, expected {wanted!r}")
    # DFlashDraftModel copies the optional config value verbatim. Both
    # _selector_lattice and the verifier use its truth value (row 0 = anchor).
    # Only the pinned unset default and explicit False are known recipes.
    shift = worker.draft_model.shift_label
    if shift is not None and shift is not False:
        raise ValueError(f"Forge shift_label: got {shift!r}, expected None or False")
    early = tuple(worker._target_worker.model_runner.model.llm.layers_to_capture)
    print(
        f"Forge: draft constructed, shift_label={shift!r}, "
        f"effective_shift={bool(shift)}, initial taps={early}",
        flush=True,
    )


def applied(model, requested):
    TAPS = (5, 23, 41, 48)

    if tuple(requested) != TAPS:
        raise ValueError(f"Forge requested taps: {tuple(requested)}")
    actual = tuple(model.llm.layers_to_capture)
    if actual != TAPS:
        raise ValueError(f"Forge applied taps: {actual}")
    print(TAP_MARK, flush=True)


def witness(worker, configured):
    import torch
    from flashinfer import block_scale_interleave
    from inkling_draftbytes.quant import quantize
    from safetensors import safe_open
    import hashlib
    def digest(path):
        h = hashlib.sha256()
        with path.open('rb') as file:
            for data in iter(lambda: file.read(1<<20),b''):
                h.update(data)
        return h.hexdigest()
    from bench.wise_runtime import STOCK

    stack = Path(os.environ["FORGE_STOCK"])
    candidate = Path(MOUNT)
    base = stack / "model.safetensors"
    if digest(base) != STOCK["model.safetensors"][1]:
        raise ValueError("unexpected control")
    weight = candidate / "model.safetensors"
    sha = digest(weight)
    recipe(worker, configured, sha, '1fc78dcfa2ed65af9457a11fd3c2f82d1f8e864e5cf7d353b6894ec7dd1ce1c4')
    changes = []
    with (
        torch.no_grad(),
        safe_open(base, framework="pt") as stock,
        safe_open(weight, framework="pt") as selected,
    ):
        for i, layer in enumerate(worker.draft_model.layers):
            for key, module in [
                ("self_attn.q_proj", layer.self_attn.qkv_proj),
                ("self_attn.o_proj", layer.self_attn.o_proj),
                ("mlp.down_proj", layer.mlp.down_proj),
            ]:
                key = f"layers.{i}.{key}.weight"
                changes.append(
                    confirm(
                        module,
                        selected.get_tensor(key).cuda(),
                        stock.get_tensor(key).cuda(),
                        quantize,
                        block_scale_interleave,
                    )
                )
    if len(changes) != 15 or any(bool(count) != (weight != base) for count in changes):
        raise ValueError("missing or shadowed effective weight edits")
    print(MARK + sha, sum(changes), flush=True)


def instrument(src):
    if "forge_pack" in src:
        raise ValueError("duplicate witness")
    return splice(
        src,
        "        self._maybe_merge_trained_mask_embedding()\n",
        "        from bench.forge_pack import witness\n        witness(self, draft_config.target_layer_ids)\n",
    )


def instrument_setup(src):
    if "forge_pack" in src:
        raise ValueError("duplicate tap witness")
    return splice(
        src,
        "            model.set_dflash_layers_to_capture(dflash_target_layer_ids)\n",
        "            from bench.forge_pack import applied\n"
        "            applied(model, dflash_target_layer_ids)\n",
        after=True,
    )


if __name__ == "__main__":
    path = ROOT / "speculative/dflash_worker_v2.py"
    setup = ROOT / "model_executor/model_runner_components/attention_backend_setup.py"
    import hashlib
    if (hashlib.sha256(path.read_bytes()).hexdigest()!='1a25350586a423fbc4d3661287628231e8ace83759f87a9a709a31c0c09bc309' or
            hashlib.sha256(setup.read_bytes()).hexdigest()!='2fa381bfa7c7cb94b212c5883023329b75aa603c78b051e23175255080d9f765'):
        raise ValueError('unexpected source before live check')
    src = instrument(path.read_text())
    ready = instrument_setup(setup.read_text())
    path.write_text(src)
    setup.write_text(ready)
