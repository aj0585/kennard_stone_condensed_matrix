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
"""

import numpy as np
from scipy.spatial.distance import num_obs_y


def _row_start(i, n):
    """Position in the condensed array where row i (pairs (i, j), j > i) begins.

    Works for a single integer i or a NumPy array of them.
    """
    return n * i - i * (i + 1) // 2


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
        array and gathered with an index array.

      * samples k > p : the pairs (p, p+1), ..., (p, n-1) are all of row p,
        which is one contiguous block, so a plain slice is enough.

    min_dist[p] itself is left untouched.
    """
    # k < p (`head` is a view, so out=head writes straight into min_dist)
    head = min_dist[:p]
    np.minimum(head, condensed[column_offsets[:p] + p], out=head)

    # k > p
    start = _row_start(p, n)
    tail = min_dist[p + 1:]
    np.minimum(tail, condensed[start:start + (n - p - 1)], out=tail)


def kennard_stone(condensed_distances):
    """
    Order all samples by Kennard-Stone selection.

    Parameters
    ----------
    condensed_distances : 1-D array
        Condensed pairwise distance matrix as returned by
        scipy.spatial.distance.pdist(X). It represents the
        (n_samples, n_samples) distance matrix, but stores only the
        n_samples * (n_samples - 1) / 2 entries above the diagonal.

    Returns
    -------
    order : 1-D int array of length n_samples
        Sample indices in the order Kennard-Stone selects them. order[:k] is
        the Kennard-Stone selection of k samples. Ties are broken in favour of
        the lowest sample index.
    """
    # No copy is made if the input is already a float64 array (as from pdist).
    condensed = np.asarray(condensed_distances, dtype=np.float64)

    # Recover n_samples from the condensed length n * (n - 1) / 2.
    # scipy raises a ValueError if the length is not a valid condensed size.
    n = num_obs_y(condensed)

    # column_offsets[k] = row_start(k) - k - 1, so that the distance between
    # samples k < p is condensed[column_offsets[k] + p]. Computed once here
    # rather than on every step of the loop.
    k = np.arange(n)
    column_offsets = _row_start(k, n) - k - 1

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
    for step in range(2, n):
        # argmax returns the first maximum, so ties go to the lowest index.
        p = int(np.argmax(min_dist))
        order[step] = p

        # Adding p to the selection can only bring samples closer to it.
        _update_min_dist(condensed, n, min_dist, p, column_offsets)
        min_dist[p] = -np.inf

    return order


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
