"""
Time kennard_stone() with the NumPy loop (default) and with use_numba=True,
against pdist itself for context, and against the single-threaded numba
candidate that was not adopted. Checks they all give the same order.

    python benchmarks/benchmark.py [n_samples ...]

Each timing is the best of several runs (fewer for the largest sizes).
Numba compile time is excluded (compiled before timing); numba's import time
(~1 s) is not included either - see OPTIMISATION.md.
"""

import os
import sys
import time

import numba
import numpy as np
from scipy.spatial.distance import pdist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from kennard_stone import kennard_stone  # noqa: E402
from numba_candidates import kennard_stone_numba  # noqa: E402


def best_of(fn, repeats):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return min(times)


def main(sizes):
    # Compile the numba functions (or load them from cache) before timing.
    warm = pdist(np.random.default_rng(0).normal(size=(10, 2)))
    kennard_stone(warm, use_numba=True)
    kennard_stone_numba(warm)

    print(f"threading layer: {numba.threading_layer()}, threads: {numba.get_num_threads()}")
    print(f"{'n_samples':>9} | {'condensed MB':>12} | {'pdist s':>8} | {'numpy s':>8} | "
          f"{'numba 1-thread s':>16} | {'use_numba s':>11} | {'speed-up':>8} | same order")
    print("-" * 104)
    for n in sizes:
        X = np.random.default_rng(1).normal(size=(n, 10))
        repeats = 5 if n <= 5000 else 3 if n <= 10000 else 2

        t_pdist = best_of(lambda: pdist(X), repeats)
        d = pdist(X)
        t_numpy = best_of(lambda: kennard_stone(d), repeats)
        t_serial = best_of(lambda: kennard_stone_numba(d), repeats)
        t_par = best_of(lambda: kennard_stone(d, use_numba=True), repeats)

        ref = kennard_stone(d)
        same = (np.array_equal(ref, kennard_stone_numba(d))
                and np.array_equal(ref, kennard_stone(d, use_numba=True)))

        print(f"{n:>9} | {d.nbytes / 1e6:>12.0f} | {t_pdist:>8.3f} | {t_numpy:>8.3f} | "
              f"{t_serial:>16.3f} | {t_par:>11.3f} | {t_numpy / t_par:>7.1f}x | {same}")


if __name__ == "__main__":
    sizes = [int(s) for s in sys.argv[1:]] or [1000, 2000, 5000, 10000, 20000]
    main(sizes)
