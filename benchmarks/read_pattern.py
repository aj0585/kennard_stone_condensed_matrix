"""
Show where the time in one Kennard-Stone step goes: the distances from a
sample p to the samples k > p are one contiguous block of the condensed array,
while the distances to the samples k < p are scattered, one per earlier row.

    python benchmarks/read_pattern.py [n_samples]

Times reading the n_samples - 1 distances of a sample in the middle (p = n/2),
so both parts have the same number of values.
"""

import sys
import time

import numpy as np


def main(n):
    m = n * (n - 1) // 2
    # Random values are enough: only the access pattern matters here.
    condensed = np.random.default_rng(0).random(m)
    k = np.arange(n)
    column_offsets = n * k - k * (k + 1) // 2 - k - 1

    p = n // 2
    repeats = 50

    # Both parts use a different p on each repeat (p, p+3, p+6, ...), so the
    # values are not already sitting in the CPU cache from the previous repeat.
    # (Steps of 3 keep the scattered reads off cache lines just loaded too.)

    # Contiguous part (k > p): row p, a single block.
    t = time.perf_counter()
    for r in range(repeats):
        q = p + 3 * r
        start = n * q - q * (q + 1) // 2
        row_part = condensed[start:start + (n - p - 1)].copy()
    t_row = (time.perf_counter() - t) / repeats

    # Scattered part (k < p): one entry from each earlier row.
    t = time.perf_counter()
    for r in range(repeats):
        col_part = condensed[column_offsets[:p] + (p + 3 * r)]
    t_col = (time.perf_counter() - t) / repeats

    print(f"n_samples = {n}, condensed array = {condensed.nbytes / 1e9:.1f} GB")
    print(f"  contiguous ({row_part.size} values): {t_row * 1e6:8.0f} us "
          f"= {t_row / row_part.size * 1e9:5.2f} ns per value")
    print(f"  scattered  ({col_part.size} values): {t_col * 1e6:8.0f} us "
          f"= {t_col / col_part.size * 1e9:5.2f} ns per value")
    print(f"  scattered / contiguous = {t_col / t_row:.0f}x")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 30000)
