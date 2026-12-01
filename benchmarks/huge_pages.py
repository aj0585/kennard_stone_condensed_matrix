"""
Linux only: effect of transparent huge pages (2 MB pages instead of 4 kB) on
the scattered reads, and on the first steps of the real selection loop.

    python benchmarks/huge_pages.py on|off [n_samples] [n_steps]

On Linux, NumPy asks the kernel for huge pages (madvise) for every large array
by default. "off" disables that before the condensed array is allocated, so
the two runs differ only in page size. Check that the kernel allows it with
    cat /sys/kernel/mm/transparent_hugepage/enabled   # [madvise] or [always]
"""

import os
import sys
import time

import numpy as np
from scipy.spatial.distance import pdist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import kennard_stone as ks  # noqa: E402


def anon_huge_pages_mb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("AnonHugePages"):
                return int(line.split()[1]) / 1024
    return float("nan")


def main(flag, n, n_steps):
    np._core.multiarray._set_madvise_hugepage(flag == "on")

    X = np.random.default_rng(1).normal(size=(n, 10))
    d = pdist(X)  # allocated after the setting above, so it follows it
    print(f"huge pages {flag}: n_samples = {n} ({d.nbytes / 1e9:.1f} GB), "
          f"AnonHugePages in use = {anon_huge_pages_mb():.0f} MB")

    # Scattered read of one column, as in benchmarks/read_pattern.py.
    k = np.arange(n)
    column_offsets = ks._row_start(k, n) - k - 1
    p = n // 2
    t = time.perf_counter()
    for r in range(50):
        col = d[column_offsets[:p] + (p + 3 * r)]
    t_col = (time.perf_counter() - t) / 50
    print(f"  scattered read: {t_col / col.size * 1e9:5.2f} ns per value")

    # First n_steps of the real NumPy selection loop.
    order = np.empty(n, dtype=np.intp)
    min_dist = np.full(n, np.inf)
    first, second = ks._furthest_pair(d, n)
    for step, q in enumerate((first, second)):
        order[step] = q
        ks._update_min_dist(d, n, min_dist, q, column_offsets)
        min_dist[q] = -np.inf
    t = time.perf_counter()
    for step in range(2, 2 + n_steps):
        q = int(np.argmax(min_dist))
        order[step] = q
        ks._update_min_dist(d, n, min_dist, q, column_offsets)
        min_dist[q] = -np.inf
    t_loop = time.perf_counter() - t
    print(f"  numpy loop, {n_steps} steps: {t_loop:.3f} s "
          f"({t_loop / n_steps * 1e3:.3f} ms per step)")


if __name__ == "__main__":
    main(sys.argv[1],
         int(sys.argv[2]) if len(sys.argv) > 2 else 40000,
         int(sys.argv[3]) if len(sys.argv) > 3 else 3000)
