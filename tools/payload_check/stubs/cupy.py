import numpy as np
class _Pool:
    def free_all_blocks(self): pass
def get_default_memory_pool(): return _Pool()
def get_default_pinned_memory_pool(): return _Pool()
class cuda:
    class memory:
        OutOfMemoryError = MemoryError
    class runtime:
        @staticmethod
        def memGetInfo(): return (1, 1)
def __getattr__(n): return getattr(np, n)
