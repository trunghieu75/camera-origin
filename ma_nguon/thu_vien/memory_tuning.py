"""Linux/glibc only: return large freed buffers to the OS (no arithmetic change).

glibc raises its mmap threshold dynamically after large frees, so big temporary arrays (decoded
8K images, activations) end up in the heap and stay resident after they are freed. A fixed
threshold keeps allocations >= 1 MiB as separate mappings that are unmapped on free, and
malloc_trim(0) after each request returns the remaining free heap pages.
"""
import ctypes, sys

M_TRIM_THRESHOLD, M_MMAP_THRESHOLD = -1, -3
_libc = None


def apply(mmap_threshold=1 << 20, trim_threshold=8 << 20):
    global _libc
    if not sys.platform.startswith('linux'): return False
    try: _libc = ctypes.CDLL('libc.so.6')
    except OSError: return False
    ok = _libc.mallopt(M_MMAP_THRESHOLD, int(mmap_threshold)) == 1 and _libc.mallopt(M_TRIM_THRESHOLD, int(trim_threshold)) == 1
    return bool(ok)


def apply_trim_only():
    global _libc
    if sys.platform.startswith('linux'): _libc = ctypes.CDLL('libc.so.6')
    return _libc is not None


def trim():
    if _libc is not None: _libc.malloc_trim(0)
