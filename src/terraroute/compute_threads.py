"""Thread budget for the gradient-boosting fits, sized to the frame being fit.

scikit-learn's ``HistGradientBoosting*`` estimators parallelise histogram
building and split search over OpenMP threads and, left alone, use every
logical CPU the process can see. Each tree node is one fork/join region, so
on the frame sizes this project fits the per-thread slice of work is a
handful of histogram bins and the fit is dominated by synchronisation.
Measured 2026-10-25 on a 64-logical-CPU (32-core, 2-way SMT, one socket)
WSL2 host, ``TerraRouteModel.fit`` wall time in seconds by OpenMP threads::

    rows   1      2      4      8     16     32     64
     180   2.2    2.5    2.8    3.6    7.2   88.0   80.2   (100-event test fit)
     900   4.1    4.6    4.8    6.1   14.1  167.4  166.7   (300 events)
    3375   5.2    5.2    5.9    7.1   19.0  163.4  165.2   (1,125-event production fit)

One thread is fastest or tied at every size the repository fits; the
break-even is roughly two thousand rows per thread, and past sixteen threads
both fits fall off a cliff. CI's 2-4 core runners never see any of this,
which is exactly why it hid.

:func:`fit_thread_count` therefore scales the thread count with the number
of training rows (:data:`ROWS_PER_THREAD`), never goes above
:data:`MAX_AUTO_THREADS`, and further caps the result by (a) the CPUs this
process may actually run on, (b) the OpenMP limit already in force
(``OMP_NUM_THREADS`` or an enclosing ``threadpool_limits``), and (c)
``TERRAROUTE_MAX_FIT_THREADS`` when set. Every cap only ever lowers the
count; nothing here raises parallelism above what the environment allowed.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager

from threadpoolctl import threadpool_info, threadpool_limits

MAX_FIT_THREADS_ENV = "TERRAROUTE_MAX_FIT_THREADS"

# Training rows per OpenMP thread before another thread pays for itself:
# two threads tied one thread at 3,375 rows in the sweep above, so the
# second thread is only asked for once there are two thousand rows for each.
ROWS_PER_THREAD = 2000

# Largest count the automatic choice will ever request. Sixteen was the
# widest pool measured without the fork/join cost going non-linear (7 s at
# 16 threads, 88 s at 32 on the 180-row fit). Raise it after measuring a
# frame large enough to benefit, not before.
MAX_AUTO_THREADS = 16


def available_cpus() -> int:
    """CPUs this process may run on: affinity mask when the OS exposes one."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def current_openmp_threads() -> int | None:
    """The OpenMP thread limit already in force, or ``None`` if no runtime is loaded."""
    limits = [
        int(info["num_threads"]) for info in threadpool_info() if info["user_api"] == "openmp"
    ]
    return min(limits) if limits else None


def max_fit_threads_from_env(environ: Mapping[str, str] = os.environ) -> int | None:
    """``TERRAROUTE_MAX_FIT_THREADS`` as a positive integer, or ``None`` when unset/blank."""
    raw = environ.get(MAX_FIT_THREADS_ENV, "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{MAX_FIT_THREADS_ENV} must be a positive integer, got {raw!r}") from None
    if value < 1:
        raise ValueError(f"{MAX_FIT_THREADS_ENV} must be a positive integer, got {raw!r}")
    return value


def fit_thread_count(
    n_rows: int,
    *,
    available: int | None = None,
    environ: Mapping[str, str] = os.environ,
) -> int:
    """Threads to give a gradient-boosting fit on ``n_rows`` training rows.

    ``max(1, n_rows // ROWS_PER_THREAD)``, capped by ``MAX_AUTO_THREADS``, by
    the CPUs available (``available`` overrides detection, for tests), by the
    OpenMP limit already in force, and by ``TERRAROUTE_MAX_FIT_THREADS``.
    Never below one.
    """
    if n_rows < 0:
        raise ValueError("n_rows must be non-negative")
    ceilings = [MAX_AUTO_THREADS, available if available is not None else available_cpus()]
    env_cap = max_fit_threads_from_env(environ)
    if env_cap is not None:
        ceilings.append(env_cap)
    openmp_limit = current_openmp_threads()
    if openmp_limit is not None:
        ceilings.append(openmp_limit)
    wanted = max(1, int(n_rows) // ROWS_PER_THREAD)
    return max(1, min(wanted, *ceilings))


@contextmanager
def fit_threads(n_rows: int) -> Iterator[int]:
    """Limit OpenMP to :func:`fit_thread_count` threads for the block; yields the count.

    Only the OpenMP pool is touched; BLAS threading is left as the caller
    had it. The previous limit is restored on exit, so nesting inside an
    outer ``threadpool_limits`` is safe.
    """
    threads = fit_thread_count(n_rows)
    with threadpool_limits(limits=threads, user_api="openmp"):
        yield threads
