"""
Prototype: skip condensed reads that the triangle inequality proves are not
needed. Exact (same order as kennard_stone.py), but only valid for metrics
that satisfy the triangle inequality (euclidean, cityblock, chebyshev,
minkowski with p >= 1, mahalanobis, ...; NOT sqeuclidean or cosine).

    python benchmarks/pruning.py [n_samples]

The idea
--------
Every unselected sample k has a closest selected sample c = assign[k], at
distance min_dist[k]. When a new sample p is selected, k's min_dist can only
change if d(k, p) < min_dist[k]. By the triangle inequality

    d(k, p) >= d(c, p) - d(k, c) = d(c, p) - min_dist[k]

so if d(c, p) >= 2 * min_dist[k] then d(k, p) >= min_dist[k] and the read of
d(k, p) can be skipped. d(c, p) is read once per centre c per step and shared
by all samples assigned to c. As the selection grows, min_dist shrinks and
most samples are skipped.

The remaining per-step work is a sequential pass over the small arrays
min_dist and assign (n values each), which stay in cache, instead of n
scattered reads of the huge condensed array.
"""

import os
import sys
import time

import numba
import numpy as np
from scipy.spatial.distance import pdist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import kennard_stone as ks  # noqa: E402


@numba.njit(cache=True, inline="always")
def _dist(condensed, column_offsets, i, j):
    # Distance between samples i != j, read from the condensed array.
    if i < j:
        return condensed[column_offsets[i] + j]
    return condensed[column_offsets[j] + i]


@numba.njit(cache=True)
def _select_pruned(condensed, n, order, min_dist, assign, column_offsets, n_steps):
    centre_to_p = np.empty(n)                    # d(c, p) for the current p
    stamp = np.full(n, -1, dtype=np.int64)       # step at which centre_to_p[c] was read
    reads = 0
    for step in range(2, 2 + n_steps):
        p = order[step - 1]
        for k in range(n):
            m = min_dist[k]
            if m == -np.inf:  # already selected
                continue
            c = assign[k]
            if stamp[c] != step:  # first time this step we need d(c, p)
                centre_to_p[c] = _dist(condensed, column_offsets, c, p)
                stamp[c] = step
                reads += 1
            if centre_to_p[c] >= 2.0 * m:  # triangle inequality: cannot improve
                continue
            d = _dist(condensed, column_offsets, k, p)
            reads += 1
            if d < m:
                min_dist[k] = d
                assign[k] = p
        best = 0
        best_dist = min_dist[0]
        for k in range(1, n):
            if min_dist[k] > best_dist:
                best_dist = min_dist[k]
                best = k
        order[step] = best
        min_dist[best] = -np.inf
    return reads


@numba.njit(cache=True)
def _select_pruned_two_pass(condensed, n, order, min_dist, assign, column_offsets,
                            n_steps):
    # Same result as _select_pruned, but the reads of d(k, p) are not guarded
    # by an unpredictable branch:
    #   pass 1 walks the small, cached arrays and lists the samples that need
    #          a read (only the d(c, p) centre reads happen here);
    #   pass 2 reads d(k, p) for exactly those samples with no data-dependent
    #          branch, so many reads can be in flight at once.
    centre_to_p = np.empty(n)
    stamp = np.full(n, -1, dtype=np.int64)
    candidates = np.empty(n, dtype=np.int64)
    reads = 0
    for step in range(2, 2 + n_steps):
        p = order[step - 1]
        p_row_start = n * p - p * (p + 1) // 2

        # Pass 1: which samples could get closer to p?
        n_cand = 0
        for k in range(n):
            m = min_dist[k]
            if m == -np.inf:
                continue
            c = assign[k]
            if stamp[c] != step:
                centre_to_p[c] = _dist(condensed, column_offsets, c, p)
                stamp[c] = step
                reads += 1
            if centre_to_p[c] < 2.0 * m:
                candidates[n_cand] = k
                n_cand += 1
        reads += n_cand

        # Pass 2: read those distances. candidates is sorted, so all k < p come
        # first; split there so neither loop needs an if.
        split = np.searchsorted(candidates[:n_cand], p)
        for i in range(split):  # k < p: scattered
            k = candidates[i]
            d = condensed[column_offsets[k] + p]
            m = min_dist[k]
            closer = d < m
            min_dist[k] = d if closer else m
            assign[k] = p if closer else assign[k]
        for i in range(split, n_cand):  # k > p: row p
            k = candidates[i]
            d = condensed[p_row_start + (k - p - 1)]
            m = min_dist[k]
            closer = d < m
            min_dist[k] = d if closer else m
            assign[k] = p if closer else assign[k]

        best = 0
        best_dist = min_dist[0]
        for k in range(1, n):
            if min_dist[k] > best_dist:
                best_dist = min_dist[k]
                best = k
        order[step] = best
        min_dist[best] = -np.inf
    return reads


def kennard_stone_pruned(condensed_distances, n_select=None, two_pass=True):
    condensed = np.asarray(condensed_distances, dtype=np.float64)
    n = ks.num_obs_y(condensed)
    n_select = n if n_select is None else n_select
    k = np.arange(n)
    column_offsets = ks._row_start(k, n) - k - 1

    first, second = ks._furthest_pair(condensed, n)
    d_first = np.full(n, np.inf)
    d_second = np.full(n, np.inf)
    ks._update_min_dist(condensed, n, d_first, first, column_offsets)
    ks._update_min_dist(condensed, n, d_second, second, column_offsets)
    # Same tie rule as kennard_stone.py: the first centre keeps ties.
    assign = np.where(d_second < d_first, second, first).astype(np.int64)
    min_dist = np.minimum(d_first, d_second)
    min_dist[first] = min_dist[second] = -np.inf

    order = np.empty(n, dtype=np.intp)
    order[0], order[1] = first, second
    select = _select_pruned_two_pass if two_pass else _select_pruned
    reads = select(condensed, n, order, min_dist, assign, column_offsets,
                   max(0, n_select - 2))
    return order[:n_select], reads


def numpy_prefix(d, n_select):
    # kennard_stone.py's loop, stopped after n_select samples.
    n = ks.num_obs_y(d)
    k = np.arange(n)
    offsets = ks._row_start(k, n) - k - 1
    order = np.empty(n, dtype=np.intp)
    min_dist = np.full(n, np.inf)
    first, second = ks._furthest_pair(d, n)
    for step, p in enumerate((first, second)):
        order[step] = p
        ks._update_min_dist(d, n, min_dist, p, offsets)
        min_dist[p] = -np.inf
    for step in range(2, n_select):
        p = int(np.argmax(min_dist))
        order[step] = p
        ks._update_min_dist(d, n, min_dist, p, offsets)
        min_dist[p] = -np.inf
    return order[:n_select]


def datasets(n, rng):
    yield "gaussian, 10 features", rng.normal(size=(n, 10))
    # Spectra-like: 200 measured features driven by 5 underlying factors.
    latent = rng.normal(size=(n, 5))
    yield "200 features, 5 latent factors", (latent @ rng.normal(size=(5, 200))
                                             + 0.05 * rng.normal(size=(n, 200)))
    yield "gaussian, 100 features (hard)", rng.normal(size=(n, 100))


def main(n):
    warm = pdist(np.random.default_rng(0).normal(size=(10, 2)))  # compile
    kennard_stone_pruned(warm, two_pass=False)
    kennard_stone_pruned(warm, two_pass=True)
    rng = np.random.default_rng(1)
    print(f"n_samples = {n}")
    print(f"  {'data':<32} | {'selected':>8} | {'numpy s':>7} | {'pruned s':>8} | "
          f"{'2-pass s':>8} | {'reads done':>10} | same order")
    for name, X in datasets(n, rng):
        d = pdist(X)
        for frac in (0.2, 1.0):
            m = int(frac * n)
            t = time.perf_counter()
            ref = numpy_prefix(d, m)
            t_np = time.perf_counter() - t
            t = time.perf_counter()
            order_1, reads = kennard_stone_pruned(d, m, two_pass=False)
            t_1 = time.perf_counter() - t
            t = time.perf_counter()
            order_2, reads_2 = kennard_stone_pruned(d, m, two_pass=True)
            t_2 = time.perf_counter() - t
            plain_reads = (m - 2) * (n - 1)  # what kennard_stone.py reads
            same = (np.array_equal(order_1, ref) and np.array_equal(order_2, ref)
                    and reads == reads_2)
            print(f"  {name:<32} | {frac:>7.0%} | {t_np:>7.2f} | {t_1:>8.2f} | "
                  f"{t_2:>8.2f} | {reads / plain_reads:>10.1%} | {same}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20000)
