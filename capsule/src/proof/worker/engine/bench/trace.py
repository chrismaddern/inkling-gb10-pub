from pathlib import Path












ROOT = Path('/sgl-workspace/sglang/python/sglang/srt')
KERNEL_ROOT = Path('/sgl-workspace/sglang/python/sglang/kernels/ops/attention')

TP_ANCHOR = '            logits_output, can_run_cuda_graph = out.logits_output, out.can_run_graph\n'





def splice(source: str, anchor: str, trace: str, *, after: bool = False) -> str:
    if source.count(anchor) != 1:
        raise ValueError(f'expected a unique trace anchor: {anchor.strip()}')
    result = source.replace(anchor, anchor + trace if after else trace + anchor, 1)
    compile(result, '<instrumented source>', 'exec')
    return result
