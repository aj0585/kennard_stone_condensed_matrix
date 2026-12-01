"""
Micro-benchmark of the scattered read alone: NumPy fancy indexing vs simple
numba loops, all reading the same column of the condensed array.

    python benchmarks/gather_micro.py [n_samples]
"""

import sys
import time

import numba
import numpy as np


@numba.njit(cache=True)
def gather_loop(condensed, offsets, p, out):
    for k in range(offsets.shape[0]):
        out[k] = condensed[offsets[k] + p]


@numba.njit(cache=True, boundscheck=False)
def gather_min_loop(condensed, offsets, p, min_dist):
    for k in range(offsets.shape[0]):
        d = condensed[offsets[k] + p]
        m = min_dist[k]
        min_dist[k] = d if d < m else m


@numba.njit(cache=True)
def gather_unsigned(condensed, offsets, p, out):
    # Unsigned indices: numba then skips the negative-index wraparound check.
    up = np.uint64(p)
    for k in range(offsets.shape[0]):
        out[k] = condensed[np.uint64(offsets[k]) + up]


@numba.njit(parallel=True, cache=True)
def gather_parallel(condensed, offsets, p, out):
    for k in numba.prange(offsets.shape[0]):
        out[k] = condensed[offsets[k] + p]


def main(n):
    condensed = np.random.default_rng(0).random(n * (n - 1) // 2)
    k = np.arange(n)
    offsets = n * k - k * (k + 1) // 2 - k - 1
    p0 = n // 2
    out = np.empty(p0)
    md = np.full(p0, np.inf)
    for f in (gather_loop, gather_unsigned, gather_parallel):
        f(condensed, offsets[:5], 10, out)
    gather_min_loop(condensed, offsets[:5], 10, md)

    def run(label, fn):
        reps = 60
        t = time.perf_counter()
        for r in range(reps):
            fn(p0 + 3 * r)
        dt = (time.perf_counter() - t) / reps
        print(f"  {label:<34} {dt / p0 * 1e9:5.2f} ns per value")

    print(f"n_samples = {n}, reading {p0} scattered values")
    run("numpy condensed[offsets[:p] + p]", lambda p: condensed[offsets[:p0] + p])
    run("numba loop", lambda p: gather_loop(condensed, offsets[:p0], p, out))
    run("numba loop + min (in place)", lambda p: gather_min_loop(condensed, offsets[:p0], p, md))
    run("numba loop, unsigned index", lambda p: gather_unsigned(condensed, offsets[:p0], p, out))
    run(f"numba prange ({numba.get_num_threads()} threads)",
        lambda p: gather_parallel(condensed, offsets[:p0], p, out))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 40000)
