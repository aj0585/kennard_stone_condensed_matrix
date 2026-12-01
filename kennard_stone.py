"""
Kennard-Stone sample selection on a *condensed* distance matrix.

Why condensed?
--------------
A full (square) distance matrix for n samples holds n * n numbers, but it is
symmetric and its diagonal is all zeros, so only the n * (n - 1) / 2 entries
above the diagonal carry information. scipy.spatial.distance.pdist returns
exactly those entries as a flat 1-D array (the "condensed" form). Working on
that array directly halves the memory needed, which is usually the limiting
factor for Kennard-Stone on large datasets. The square matrix is never built.

Layout of the condensed array
-----------------------------
For n = 4 samples the square matrix and its condensed form are:

        0    1    2    3
    0 [ .   d01  d02  d03 ]
    1 [      .   d12  d13 ]      condensed = [d01, d02, d03, d12, d13, d23]
    2 [           .   d23 ]                   |-- row 0 --| |row 1-| row 2
    3 [                .  ]

So the upper triangle is stored row by row. Row i (the pairs (i, j) with
j > i) starts at position

    row_start(i) = n * i - i * (i + 1) // 2

and the pair (i, j), i < j, lives at

    condensed_index(i, j) = row_start(i) + (j - i - 1)

These two formulas are all that is needed to read any distance.

The algorithm
-------------
1. Select the two samples that are furthest apart.
2. For every sample not yet selected, keep track of its distance to the
   *closest* selected sample ("min_dist").
3. Repeatedly select the sample with the largest min_dist (the sample that is
   worst represented by the current selection), then update min_dist with the
   distances to that newly selected sample.

The order in which samples are selected is returned. Taking the first k of
those indices gives the k-sample Kennard-Stone selection (used here as the
test set).

Usage
-----
    from scipy.spatial.distance import pdist
    from kennard_stone import kennard_stone, get_test_set

    distances = pdist(X)                 # condensed, length n*(n-1)/2
    order = kennard_stone(distances)     # all n indices, in selection order
    X_test = get_test_set(X, order, 20)  # the first 20 selected samples

    # Large inputs: only order as many samples as the test set needs, and use
    # the multi-threaded numba loop (needs numba installed).
    order = kennard_stone(distances, n_select=20, use_numba=True)

Performance (details in OPTIMISATION.md and SCALING.md)
--------------------------------------------------------
* Each step reads the n - 1 distances from the newly selected sample p. Those
  to samples k > p are one contiguous block (row p); those to samples k < p
  are scattered, one per earlier row, and each costs a separate trip to RAM.
  For large n the scattered half is ~94% of the run time: the loop is limited
  by memory reads, not by arithmetic.
* n_select stops the loop once enough samples are selected. Every step costs
  about the same, so a 20% test set takes about 20% of the time.
* use_numba=True splits each step's reads over CPU threads so many more
  memory reads are in flight at once (~3x on a desktop; more memory channels,
  as on HPC nodes, should help further). It is off by default because for
  small inputs numba's import and thread start-up cost more than they save,
  and NumPy is the easier version to read and check.
* No code needed, but worth doing for very large inputs: run on Linux with
  transparent huge pages enabled (NumPy then uses 2 MB memory pages for the
  condensed array automatically, measured 1.5-1.65x faster), and on
  multi-socket machines start Python under `numactl --interleave=all`.
"""

import warnings

import numpy as np
from scipy.spatial.distance import num_obs_y

try:
    import numba
except ImportError:  # numba is optional; only use_numba=True needs it.
    numba = None


def _row_start(i, n):
    """Position in the condensed array where row i (pairs (i, j), j > i) begins.

    Works for a single integer i or a NumPy array of them.
    """
    return n * i - i * (i + 1) // 2


def _column_offsets(n):
    """
    column_offsets[k] = row_start(k) - k - 1 for every sample k.

    For samples k < p the distance is at row_start(k) + (p - k - 1), which is
    column_offsets[k] + p. The part that does not depend on p is computed once
    here, so each step only has to add p.
    """
    k = np.arange(n)
    return _row_start(k, n) - k - 1


def _furthest_pair(condensed, n):
    """
    Return (i, j), i < j, the pair of samples with the largest distance.

    np.argmax gives a position in the condensed array; it is turned back into
    (i, j) by finding which row of the upper triangle that position falls in.
    """
    flat = int(np.argmax(condensed))

    # Start position of every row of the upper triangle (rows 0 .. n-2).
    row_starts = _row_start(np.arange(n - 1), n)
    # The row containing `flat` is the last row that starts at or before it.
    i = int(np.searchsorted(row_starts, flat, side="right")) - 1
    # The offset inside row i gives the column, since
    # condensed_index(i, j) = row_start(i) + (j - i - 1).
    j = i + 1 + (flat - int(row_starts[i]))
    return i, j


def _update_min_dist(condensed, n, min_dist, p, column_offsets):
    """
    In place: min_dist[k] = min(min_dist[k], distance(k, p)) for every k != p.

    The distances from sample p to the other samples sit in two places in the
    condensed array:

      * samples k < p : the pair is (k, p), stored in row k at
            row_start(k) + (p - k - 1)  ==  column_offsets[k] + p
        One entry from each earlier row, so they are scattered through the
        array and gathered with an index array. This is the slow part for
        large n: every value is a separate trip to main memory.

      * samples k > p : the pairs (p, p+1), ..., (p, n-1) are all of row p,
        which is one contiguous block, so a plain slice is enough.

    min_dist[p] itself is left untouched.
    """
    # k < p (`head` is a view, so out=head writes straight into min_dist).
    # NumPy computes every index first and then reads, so the CPU can have
    # many of the slow scattered reads in flight at the same time.
    head = min_dist[:p]
    np.minimum(head, condensed[column_offsets[:p] + p], out=head)

    # k > p
    start = _row_start(p, n)
    tail = min_dist[p + 1:]
    np.minimum(tail, condensed[start:start + (n - p - 1)], out=tail)


if numba is not None:

    @numba.njit(parallel=True, cache=True)
    def _select_remaining_numba(condensed, n, order, min_dist, column_offsets,
                                n_select, n_chunks):
        """
        Multi-threaded version of the selection loop in kennard_stone().
        Fills order[2:n_select]; gives exactly the same order, ties included.

        Each step does the same work as the NumPy loop (update min_dist with
        the distances to the last selected sample, then take the argmax), but
        the n samples are split into n_chunks contiguous chunks, one per
        thread (numba.prange). Each thread updates its chunk and finds the
        largest min_dist in it; the per-chunk winners are then merged.

        Written so the CPU can keep many slow memory reads in flight:
          * The minimum is written as `d if d < m else m`, a select, not an
            `if` block. An `if` that depends on a value just loaded from RAM
            can stall the CPU until that value arrives; measured, the version
            with ifs was ~1.3x slower.
          * Samples k < last (scattered reads) and k > last (contiguous row)
            are separate loops, so there is no "which half?" test per value.
          * Indices come from the precomputed column_offsets, no division.
          * Already-selected samples need no test: their min_dist is -inf
            and min(-inf, d) stays -inf.

        Ties: within a chunk the strict '>' keeps the lowest index, and the
        chunks are merged in index order with strict '>', so the overall
        winner is the lowest index among equal maxima, like np.argmax.
        """
        chunk = (n + n_chunks - 1) // n_chunks
        chunk_best = np.empty(n_chunks, dtype=np.int64)
        chunk_best_dist = np.empty(n_chunks)

        for step in range(2, n_select):
            last = order[step - 1]  # the sample selected in the previous step
            last_row_start = n * last - last * (last + 1) // 2

            for c in numba.prange(n_chunks):  # one chunk per thread
                lo = c * chunk
                hi = min(n, lo + chunk)

                # k < last: pair (k, last) is in row k (scattered reads).
                for k in range(lo, min(hi, last)):
                    d = condensed[column_offsets[k] + last]
                    m = min_dist[k]
                    min_dist[k] = d if d < m else m

                # k > last: pair (last, k) is in row `last` (contiguous).
                for k in range(max(lo, last + 1), hi):
                    d = condensed[last_row_start + (k - last - 1)]
                    m = min_dist[k]
                    min_dist[k] = d if d < m else m

                # Largest min_dist in this chunk (-1 if every sample in it is
                # selected; its -inf distance then never wins the merge).
                best = -1
                best_dist = -np.inf
                for k in range(lo, hi):
                    if min_dist[k] > best_dist:
                        best_dist = min_dist[k]
                        best = k
                chunk_best[c] = best
                chunk_best_dist[c] = best_dist

            # Merge the per-chunk winners (in index order, so ties keep the
            # lowest index).
            best = -1
            best_dist = -np.inf
            for c in range(n_chunks):
                if chunk_best_dist[c] > best_dist:
                    best_dist = chunk_best_dist[c]
                    best = chunk_best[c]

            order[step] = best
            min_dist[best] = -np.inf


def _warn_if_slow_threading_layer():
    """
    numba runs parallel loops on a "threading layer": TBB, OpenMP, or its own
    fallback, "workqueue". Starting threads with workqueue cost ~0.4 ms per
    step in testing, which made use_numba=True about 2x *slower* than NumPy.
    Warn so that it is noticed (fix: pip install tbb, or make OpenMP available).
    """
    try:
        layer = numba.threading_layer()
    except ValueError:  # no parallel code has run yet
        return
    if layer == "workqueue":
        warnings.warn(
            "numba is using its slow 'workqueue' threading layer; "
            "use_numba=True may be slower than the NumPy loop. Install TBB "
            "(pip install tbb) or OpenMP and set NUMBA_THREADING_LAYER. "
            "See SCALING.md.",
            RuntimeWarning,
            stacklevel=3,
        )


def kennard_stone(condensed_distances, n_select=None, use_numba=False):
    """
    Order samples by Kennard-Stone selection.

    Parameters
    ----------
    condensed_distances : 1-D array
        Condensed pairwise distance matrix as returned by
        scipy.spatial.distance.pdist(X). It represents the
        (n_samples, n_samples) distance matrix, but stores only the
        n_samples * (n_samples - 1) / 2 entries above the diagonal.
    n_select : int or None
        How many samples to select. None (default) orders all n_samples.
        Selection stops after n_select samples, which saves time in
        proportion: the first n_select indices are the same either way.
    use_numba : bool
        Run the selection loop with the multi-threaded numba version
        (requires numba). Same result; worth it for large inputs only.
        The number of threads is numba's default (all cores) unless set with
        numba.set_num_threads() or the NUMBA_NUM_THREADS environment variable.

    Returns
    -------
    order : 1-D int array of length n_select (n_samples by default)
        Sample indices in the order Kennard-Stone selects them. order[:k] is
        the Kennard-Stone selection of k samples. Ties are broken in favour of
        the lowest sample index.
    """
    # No copy is made if the input is already a float64 array (as from pdist).
    condensed = np.asarray(condensed_distances, dtype=np.float64)

    # Recover n_samples from the condensed length n * (n - 1) / 2.
    # scipy raises a ValueError if the length is not a valid condensed size.
    n = num_obs_y(condensed)
    n_select = n if n_select is None else min(n_select, n)

    column_offsets = _column_offsets(n)
    order = np.empty(n, dtype=np.intp)

    # min_dist[k] = distance from sample k to its closest selected sample.
    # Nothing is selected yet, so start at +inf. Selected samples are set to
    # -inf so that argmax can never pick them again (and min() keeps them -inf).
    min_dist = np.full(n, np.inf)

    # Step 1: the two samples furthest apart are selected first.
    first, second = _furthest_pair(condensed, n)
    for step, p in enumerate((first, second)):
        order[step] = p
        _update_min_dist(condensed, n, min_dist, p, column_offsets)
        min_dist[p] = -np.inf

    # Step 2: repeatedly select the sample furthest from the current selection.
    if use_numba:
        if numba is None:
            raise ImportError("use_numba=True requires numba to be installed")
        _select_remaining_numba(condensed, n, order, min_dist, column_offsets,
                                n_select, numba.get_num_threads())
        _warn_if_slow_threading_layer()
    else:
        for step in range(2, n_select):
            # argmax returns the first maximum, so ties go to the lowest index.
            p = int(np.argmax(min_dist))
            order[step] = p

            # Adding p to the selection can only bring samples closer to it.
            _update_min_dist(condensed, n, min_dist, p, column_offsets)
            min_dist[p] = -np.inf

    return order[:n_select]


def get_test_set(X, kennard_stone_indices, n_samples):
    """
    Return the Kennard-Stone test set from the original dataset.

    Parameters
    ----------
    X : array of shape (n_total_samples, n_features)
        The original dataset (the one the distances were computed from).
    kennard_stone_indices : 1-D int array
        The selection order returned by kennard_stone().
    n_samples : int
        How many samples to put in the test set. The first n_samples indices
        of the selection order are used.

    Returns
    -------
    X_test : array of shape (n_samples, n_features)
        The selected rows of X, in Kennard-Stone selection order.
    """
    test_indices = kennard_stone_indices[:n_samples]
    return np.asarray(X)[test_indices]
