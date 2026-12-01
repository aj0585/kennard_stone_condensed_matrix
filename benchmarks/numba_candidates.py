"""
Numba versions of the Kennard-Stone selection loop that were benchmarked
and NOT adopted. Kept only so the comparisons in OPTIMISATION.md and
SCALING.md can be reproduced. The version that WAS adopted is
kennard_stone._select_remaining_numba (use_numba=True).

  _select_serial             single thread, fused loop with ifs on loaded data
  _select_parallel           the same, split over threads (prange)
  _select_serial_branchless  single thread, written like the adopted kernel

All produce exactly the same order as kennard_stone.kennard_stone.
"""

import os
import sys

import numba
import numpy as np
from scipy.spatial.distance import num_obs_y

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kennard_stone import _furthest_pair  # noqa: E402


@numba.njit(cache=True)
def _select_serial(condensed, n, order, min_dist):
    # One fused pass per step: read distance to the last selected sample,
    # update min_dist, and track the running argmax. No temporary arrays.
    for step in range(2, n):
        last = order[step - 1]
        last_row_start = n * last - last * (last + 1) // 2
        best = -1
        best_dist = -np.inf
        for k in range(n):
            if min_dist[k] == -np.inf:  # already selected
                continue
            if k < last:
                d = condensed[n * k - k * (k + 1) // 2 + (last - k - 1)]
            else:
                d = condensed[last_row_start + (k - last - 1)]
            if d < min_dist[k]:
                min_dist[k] = d
            if min_dist[k] > best_dist:  # strict '>' = first index on ties
                best_dist = min_dist[k]
                best = k
        order[step] = best
        min_dist[best] = -np.inf


@numba.njit(parallel=True, cache=True)
def _select_parallel(condensed, n, order, min_dist, n_chunks):
    # Same as _select_serial, but the k loop is split into chunks that run on
    # separate threads; each chunk reports its own argmax, then they are merged.
    chunk = (n + n_chunks - 1) // n_chunks
    chunk_best = np.empty(n_chunks, dtype=np.int64)
    chunk_best_dist = np.empty(n_chunks)
    for step in range(2, n):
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


@numba.njit(cache=True)
def _select_serial_branchless(condensed, n, order, min_dist, column_offsets, n_steps):
    # Single-threaded version of kennard_stone._select_remaining_numba (no
    # thread start-up cost per step). Runs steps 2 .. n_steps + 1.
    for step in range(2, 2 + n_steps):
        last = order[step - 1]
        last_row_start = n * last - last * (last + 1) // 2
        for k in range(last):  # k < last: scattered
            d = condensed[column_offsets[k] + last]
            m = min_dist[k]
            min_dist[k] = d if d < m else m
        for k in range(last + 1, n):  # k > last: contiguous
            d = condensed[last_row_start + (k - last - 1)]
            m = min_dist[k]
            min_dist[k] = d if d < m else m
        best = 0
        best_dist = min_dist[0]
        for k in range(1, n):
            if min_dist[k] > best_dist:
                best_dist = min_dist[k]
                best = k
        order[step] = best
        min_dist[best] = -np.inf


def _setup(condensed_distances):
    # Identical first two steps to kennard_stone.kennard_stone.
    condensed = np.asarray(condensed_distances, dtype=np.float64)
    n = num_obs_y(condensed)
    order = np.empty(n, dtype=np.intp)
    first, second = _furthest_pair(condensed, n)
    order[0], order[1] = first, second
    min_dist = np.full(n, np.inf)
    for p in (first, second):
        # distances from p via an explicit loop (setup cost is negligible)
        for k in range(n):
            if k == p:
                continue
            i, j = min(k, p), max(k, p)
            d = condensed[n * i - i * (i + 1) // 2 + (j - i - 1)]
            min_dist[k] = min(min_dist[k], d)
    min_dist[first] = min_dist[second] = -np.inf
    return condensed, n, order, min_dist


def kennard_stone_numba(condensed_distances):
    condensed, n, order, min_dist = _setup(condensed_distances)
    _select_serial(condensed, n, order, min_dist)
    return order


def kennard_stone_numba_parallel(condensed_distances):
    condensed, n, order, min_dist = _setup(condensed_distances)
    _select_parallel(condensed, n, order, min_dist, numba.get_num_threads())
    return order
