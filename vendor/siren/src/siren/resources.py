"""Process-level CPU limits for the detector.

The structure factor is the only multi-core stage by default; numpy's
BLAS/LAPACK pools and NumExpr add their own worker threads.  On a laptop
those pools are what make the fan spin even for a small snapshot.  The
limits here are numerical resource guards, not detection parameters.
"""
from __future__ import annotations

import os
from . import lattice

_limiter = None


def apply(threads: int = 2) -> int:
    """Limit FFT/BLAS worker threads (default two).

    ``threads <= 0`` restores the unrestricted ``workers=-1`` behaviour.
    Returns the effective worker count (``-1`` for unrestricted).
    """
    global _limiter
    threads = int(threads)
    effective = -1 if threads <= 0 else max(1, threads)
    lattice.set_fft_workers(effective)
    if effective >= 0:
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                     "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                     "NUMEXPR_MAX_THREADS",
                     "VECLIB_MAXIMUM_THREADS"):
            os.environ[name] = str(effective)
    try:
        from threadpoolctl import threadpool_limits
    except Exception:
        _limiter = None
    else:
        if _limiter is not None:
            try:
                _limiter.__exit__(None, None, None)
            except Exception:
                pass
        _limiter = threadpool_limits(
            limits=None if effective < 0 else effective)
        _limiter.__enter__()
    return effective
