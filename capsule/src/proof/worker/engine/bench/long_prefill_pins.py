"""Exact source pins from the native static-far experiment at 8c10e8e."""
from __future__ import annotations

CUTE = 'kernels/ops/attention/flash_attn/cute'
ARCH = 'kernels/ops/attention/fa4_sm120'
INTERFACE = f'{CUTE}/interface.py'
FORWARD = f'{ARCH}/flash_fwd.py'
RUNTIME = f'{ARCH}/runtime.py'
FILES = {
    'kernels/ops/attention/flash_attention_v4_sm120.py': '782bf70ba95075995b559576da0a6689e5a94c1c54ad67c00b68973b155ff1ca',
    INTERFACE: '13a1511e30eacc4cdf7bd62e935b641bfd1df6ef9b85dd1a06b05402883904fd',
    f'{CUTE}/shearing_bias.py': '3be560c14467c29b73f8b9b2bb368b1be549fce70c56678f8af0fab521adceb0',
    f'{CUTE}/block_info.py': '607c304d0cd123595188537a9815d69282d3a7419cb457768d8c31993f25b359',
    RUNTIME: 'e4c59666ed25aed562998d4530dab7fcb2f153fe6f88cfe27c6b879aada98063',
    FORWARD: '399410d3640eac874dceb7db4982e73c4190934715bb191592ba60e1b05a5106',
    'srt/models/inkling_common/attn.py': 'f766fd70e4a3f654473cb9103f1dd4e54f41c7dc4f5e555734253f566970e785',
    'srt/models/inkling_common/inkling2_attn.py': 'ff26efbf32a7a7ba0615443af906928873079c7d1956b88c7c75482c836ccd28',
    'srt/layers/attention/flashattention_backend.py': '9555d619d07d920e9aff54dca6bc46e61b060ba05c9016263fbf68db4fd47017',
}
PINS = FILES | {
    f'{CUTE}/flash_fwd.py': '9e113db43293073b39a86fbdc2a658efeec35681b01eede2f0770697a5d350e2',
    f'{CUTE}/named_barrier.py': '2946e51ebca45fda3f8876d1861a4c91c6e99e33d0d45ff12dd4c6dfed8c16f7',
    f'{CUTE}/pipeline.py': '71f7416f99bd187758e940d51094e881a0e485c96d5fad5224830c7d5fa1f846',
    f'{ARCH}/paged_kv.py': '99d640185f7e29fd80afd387032da6f998989dfb5fa21afe9b5dac01e45f263e',
}
