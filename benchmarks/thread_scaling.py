"""
How the multi-threaded numba loop scales with the number of threads, compared
with the NumPy loop and with the branchy parallel candidate that was not
adopted. Run this on the machine you intend to use.

    python benchmarks/thread_scaling.py [n_samples] [n_steps]

Only the first n_steps selections are timed (default 3000) to keep runs short
(this is exactly kennard_stone(..., n_select=n_steps + 2)). Every step reads
about the same amount of data, so this is representative of the full run.

On Linux, check the threading layer it prints is "tbb" or "omp", not
"workqueue" (see SCALING.md).
"""

import os
import sys
import time

import numba
import numpy as np
from scipy.spatial.distance import pdist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import kennard_stone as ks  # noqa: E402
from numba_candidates import _select_serial_branchless, _setup  # noqa: E402


@numba.njit(parallel=True, cache=True)
def _select_parallel_prefix(condensed, n, order, min_dist, n_chunks, n_steps):
    # numba_candidates._select_parallel (branchy version), stopping after n_steps.
    chunk = (n + n_chunks - 1) // n_chunks
    chunk_best = np.empty(n_chunks, dtype=np.int64)
    chunk_best_dist = np.empty(n_chunks)
    for step in range(2, 2 + n_steps):
        last = order[step - 1]
        last_row_start = n * last - last * (last + 1) // 2
        for c in numba.prange(n_chunks):
            best = -1
            best_dist = -np.inf
            for k in range(c * chunk, min(n, (c + 1) * chunk)):
                if min_dist[k] == -np.inf:
                    continue
                if k < last:
                    d = condensed[n * k - k * (k + 1) // 2 + (last - k - 1)]
                else:
                    d = condensed[last_row_start + (k - last - 1)]
                if d < min_dist[k]:
                    min_dist[k] = d
                if min_dist[k] > best_dist:
                    best_dist = min_dist[k]
                    best = k
            chunk_best[c] = best
            chunk_best_dist[c] = best_dist
        best = -1
        best_dist = -np.inf
        for c in range(n_chunks):
            if chunk_best_dist[c] > best_dist:
                best_dist = chunk_best_dist[c]
                best = chunk_best[c]
        order[step] = best
        min_dist[best] = -np.inf


def best_time(fn, repeats=3):
    times, result = [], None
    for _ in range(repeats):
        t = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - t)
    return min(times), result


def main(n, n_steps):
    d = pdist(np.random.default_rng(1).normal(size=(n, 10)))
    offsets = ks._column_offsets(n)
    n_select = n_steps + 2

    def branchy(threads):
        condensed, _, order, min_dist = _setup(d)
        _select_parallel_prefix(condensed, n, order, min_dist, threads, n_steps)
        return order[:n_select]

    def serial():
        condensed, _, order, min_dist = _setup(d)
        _select_serial_branchless(condensed, n, order, min_dist, offsets, n_steps)
        return order[:n_select]

    # Compile / load from cache before timing.
    ks.kennard_stone(d[:3], use_numba=True)
    branchy(1)
    serial()

    # Note: these times include kennard_stone()'s setup (first pair, first two
    # updates), the same for every row.
    t_np, ref = best_time(lambda: ks.kennard_stone(d, n_select=n_select))
    t_s, o_s = best_time(serial)
    print(f"n_samples = {n}, first {n_steps} steps, "
          f"threading layer: {numba.threading_layer()}")
    print(f"  numpy loop (default):           {t_np:.3f} s")
    print(f"  numba, 1 thread, no prange:     {t_s:.3f} s  ({t_np / t_s:.1f}x vs numpy, "
          f"same order {np.array_equal(o_s, ref)})")
    print(f"  {'threads':>7} | {'branchy (not adopted) s':>23} | "
          f"{'use_numba=True s':>16} | vs numpy | same order")
    default_threads = numba.get_num_threads()
    for threads in [1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]:
        if threads > numba.config.NUMBA_NUM_THREADS:
            break
        numba.set_num_threads(threads)
        t_a, o_a = best_time(lambda: branchy(threads))
        t_b, o_b = best_time(lambda: ks.kennard_stone(d, n_select=n_select, use_numba=True))
        same = np.array_equal(o_a, ref) and np.array_equal(o_b, ref)
        print(f"  {threads:>7} | {t_a:>23.3f} | {t_b:>16.3f} | {t_np / t_b:>7.1f}x | {same}")
    numba.set_num_threads(default_threads)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40000
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
    main(n, steps)
