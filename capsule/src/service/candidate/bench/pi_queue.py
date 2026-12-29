from adaptive import IMAGE
from bench.adaptive_probe import CONTROL_ENV, GRAPH_ENV, TIMING_ENV
from bench.device import CLIENT
from bench.qualify_queue import inspect
from bench.row_attention import PAIR_ENV
from bench.prefill_parity import MARKER, GREEDY_SWA
def check_container(name, arm, model, options):
    live_name, info = inspect(arm)
    if name != live_name or info['Config']['Image'] != IMAGE or info['HostConfig']['PortBindings']:
        raise ValueError('wrong or exposed lab container')
    mounts = {m['Destination']: m for m in info['Mounts']}
    if str(model) not in mounts or mounts[str(model)]['RW'] or mounts[CLIENT]['RW']:
        raise ValueError('weights and benchmark source must be mounted read-only')
    env = dict(item.split('=', 1) for item in info['Config']['Env'])
    if env.get(MARKER) != (str(GREEDY_SWA) if options.get('prefill_profile') else None):
        raise ValueError('unexpected logical SWA prefill option in this container')
    if env.get(PAIR_ENV) != (str(options['row_pair']) if 'row_pair' in options else None):
        raise ValueError('unexpected shared-row attention option in this container')
    if (env.get('INKLING_GB10_SUFFIX_SHADOW') == '1') != bool(options.get('suffix_shadow')):
        raise ValueError('unexpected proposal shadow option in this container')
    if (env.get('INKLING_GB10_SELECTOR_SHADOW') == '1') != bool(options.get('selector_shadow')):
        raise ValueError('unexpected learned-selector shadow option in this container')
    if ((env.get('INKLING_GB10_KERNEL_TRACE') == '1') != bool(options.get('kernel_trace'))
            or env.get('INKLING_GB10_KERNEL_REQUEST') != options.get('kernel_request')):
        raise ValueError('unexpected kernel capture configuration')
    width = options.get('packed_width_control')
    if ((env.get(GRAPH_ENV) == '1') != bool(options.get('adaptive_graph_probe')) or
            (env.get(TIMING_ENV) == '1') != bool(options.get('adaptive_graph_timing')) or
            env.get(CONTROL_ENV) != (None if width is None else str(width))):
        raise ValueError('unexpected graph width option in this container')
    bands = options.get('prefill_f2_bands')
    if bands is not None and (env.get('N52_TB') != str(bands) or env.get('N52_MIN_TOKENS') != '3073'
                              or env.get('N52_FORM') != 'f2' or env.get('N52_BAND') != '2'):
        raise ValueError('unexpected large-prefill expert lane in this container')
    if options.get('trace_position') is not None:
        kv_layer = options['trace_kv_layer']
        cut = options.get('trace_prefill_cut')
        budget = options.get('trace_prefill_budget')
        if (env.get('INKLING_GB10_TRACE_POSITION') != str(options['trace_position'])
                or (env.get('INKLING_GB10_TRACE_VERIFY_EAGER') == '1') != options['trace_verify_eager']
                or (env.get('INKLING_GB10_TRACE_LAYERS') == '1') != options['trace_layers']
                or env.get('INKLING_GB10_TRACE_KV_LAYER') != (None if kv_layer is None else str(kv_layer))
                or env.get('INKLING_GB10_TRACE_PREFILL_CUT') != (None if cut is None else ':'.join(map(str, cut)))
                or env.get('INKLING_GB10_TRACE_PREFILL_BUDGET') != (None if budget is None else str(budget))):
            raise ValueError('container did not receive the diagnostic graph settings')
    if arm == 'fixed':
        if not options['disable_sam'] or env.get('INKLING2_SAM_HYBRID') != '0' or env.get('INKLING_DFLASH_FUSED_ACCEPT') != '0':
            raise ValueError('frozen draft-only suffix and verifier settings did not apply')
        if env.get('INKLING_GB10_MOE_TILE') != options['moe_tile']:
            raise ValueError('unexpected expert tile option in this container')
        attention = 'rowwise' if options['row_attention'] else 'compact' if options['compact_attention'] else 'fa4'
        if env.get('INKLING_GB10_ATTENTION_LANE') != attention:
            raise ValueError('unexpected target attention option in this container')
        fusion = options.get('moe_fusion_min_rows')
        if fusion is not None and (env.get('N14_MOE') != 'qc' or env.get('N14_MIN_TOKENS') != str(fusion)):
            raise ValueError('unexpected expert fusion option in this container')
        if (env.get('INKLING_GB10_ROW_QUERY_GROUP') == '1') != bool(options.get('row_query_group')):
            raise ValueError('unexpected verifier query-order option in this container')
    return info['Image']  # immutable image config, not just its requested name
