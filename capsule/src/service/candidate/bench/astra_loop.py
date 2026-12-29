from bench.qualify_queue import call,empty_gpu
def idle():
    empty_gpu()
    def output(*args):
        return call(*args, capture_output=True, timeout=10).stdout.decode().strip()
    if (output('docker', 'ps', '-q') or output('docker', 'ps', '-aq', '--filter', 'name=^/inkling-gb10-lab-')
            or output('nvidia-smi', '--query-gpu=name,utilization.gpu', '--format=csv,noheader,nounits')
            != 'NVIDIA GB10, 0'):
        raise ValueError('expected one idle GB10 and no other containers')
