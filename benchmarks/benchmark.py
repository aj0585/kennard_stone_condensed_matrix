"""
Time kennard_stone() (pure NumPy) against pdist itself and against the numba
candidates in numba_candidates.py, and check they all give the same order.

    python benchmarks/benchmark.py [n_samples ...]

Each timing is the best of several runs (one run for the largest sizes).
"""

import os
import sys
import time

import numpy as np
from scipy.spatial.distance import pdist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from kennard_stone import kennard_stone  # noqa: E402
from numba_candidates import (kennard_stone_numba,  # noqa: E402
                              kennard_stone_numba_parallel)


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
    kennard_stone_numba(warm)
    kennard_stone_numba_parallel(warm)

    print(f"{'n_samples':>9} | {'condensed MB':>12} | {'pdist s':>8} | {'numpy s':>8} | "
          f"{'numba s':>8} | {'numba par s':>11} | same order")
    print("-" * 85)
    for n in sizes:
        X = np.random.default_rng(1).normal(size=(n, 10))
        repeats = 5 if n <= 5000 else 3 if n <= 10000 else 2

        t_pdist = best_of(lambda: pdist(X), repeats)
        d = pdist(X)
        t_numpy = best_of(lambda: kennard_stone(d), repeats)
        t_numba = best_of(lambda: kennard_stone_numba(d), repeats)
        t_par = best_of(lambda: kennard_stone_numba_parallel(d), repeats)

        ref = kennard_stone(d)
        same = (np.array_equal(ref, kennard_stone_numba(d))
                and np.array_equal(ref, kennard_stone_numba_parallel(d)))

        print(f"{n:>9} | {d.nbytes / 1e6:>12.0f} | {t_pdist:>8.3f} | {t_numpy:>8.3f} | "
              f"{t_numba:>8.3f} | {t_par:>11.3f} | {same}")


if __name__ == "__main__":
    sizes = [int(s) for s in sys.argv[1:]] or [1000, 2000, 5000, 10000, 20000]
    main(sizes)
