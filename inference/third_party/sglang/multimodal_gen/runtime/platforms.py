"""Stands in for SGLang's platform registry: the kernels only ask whether this is CUDA."""
class _Cuda:
    def is_cuda(self): return True
    def __getattr__(self, name): return lambda: False
current_platform = _Cuda()
