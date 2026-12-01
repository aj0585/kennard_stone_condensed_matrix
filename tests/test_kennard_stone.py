import os
import sys

import numpy as np
import pytest
from scipy.spatial.distance import pdist, squareform

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kennard_stone import get_test_set, kennard_stone  # noqa: E402

try:
    import numba
except ImportError:
    numba = None


def reference_kennard_stone(X, metric="euclidean"):
    """
    Textbook Kennard-Stone on the full square distance matrix.
    Used only as a ground truth to check the condensed implementation.
    """
    D = squareform(pdist(X, metric=metric))
    n = len(D)
    first, second = np.unravel_index(np.argmax(D), D.shape)
    order = [int(first), int(second)]
    remaining = [k for k in range(n) if k not in order]
    while remaining:
        # distance of every remaining sample to its closest selected sample
        min_dist = D[np.ix_(remaining, order)].min(axis=1)
        order.append(remaining.pop(int(np.argmax(min_dist))))
    return np.array(order)


# Every result check runs on both selection loops.
BACKENDS = [
    pytest.param(False, id="numpy"),
    pytest.param(True, id="numba",
                 marks=pytest.mark.skipif(numba is None, reason="numba not installed")),
]


@pytest.mark.parametrize("use_numba", BACKENDS)
@pytest.mark.parametrize("n, n_features, seed", [(2, 3, 0), (3, 2, 1), (10, 2, 2),
                                                 (57, 5, 3), (200, 10, 4)])
def test_matches_square_form_reference(use_numba, n, n_features, seed):
    X = np.random.default_rng(seed).normal(size=(n, n_features))
    order = kennard_stone(pdist(X), use_numba=use_numba)
    np.testing.assert_array_equal(order, reference_kennard_stone(X))


@pytest.mark.parametrize("use_numba", BACKENDS)
@pytest.mark.parametrize("metric", ["cityblock", "cosine", "chebyshev"])
def test_other_metrics(use_numba, metric):
    X = np.random.default_rng(5).uniform(size=(80, 4))
    order = kennard_stone(pdist(X, metric=metric), use_numba=use_numba)
    np.testing.assert_array_equal(order, reference_kennard_stone(X, metric))


@pytest.mark.parametrize("use_numba", BACKENDS)
def test_ties_broken_like_reference(use_numba):
    # Integer grid points produce many exactly equal distances.
    X = np.array([[i, j] for i in range(6) for j in range(6)], dtype=float)
    order = kennard_stone(pdist(X), use_numba=use_numba)
    np.testing.assert_array_equal(order, reference_kennard_stone(X))


@pytest.mark.parametrize("use_numba", BACKENDS)
@pytest.mark.parametrize("n_select", [0, 1, 2, 3, 25, 299, 300, 1000])
def test_n_select_gives_prefix_of_full_order(use_numba, n_select):
    d = pdist(np.random.default_rng(10).normal(size=(300, 4)))
    full = kennard_stone(d, use_numba=use_numba)
    part = kennard_stone(d, n_select=n_select, use_numba=use_numba)
    assert len(part) == min(n_select, 300)  # more than n_samples is capped
    np.testing.assert_array_equal(part, full[:n_select])


@pytest.mark.skipif(numba is None, reason="numba not installed")
@pytest.mark.parametrize("threads", [1, 2, 3, None])
def test_numba_thread_counts(threads):
    # Different chunkings, including more chunks than samples (n = 5),
    # must not change the order.
    default = numba.get_num_threads()
    try:
        numba.set_num_threads(threads or numba.config.NUMBA_NUM_THREADS)
        for n, seed in [(5, 11), (500, 12)]:
            X = np.random.default_rng(seed).normal(size=(n, 3))
            d = pdist(X)
            np.testing.assert_array_equal(kennard_stone(d, use_numba=True),
                                          kennard_stone(d, use_numba=False))
    finally:
        numba.set_num_threads(default)


@pytest.mark.skipif(numba is None, reason="numba not installed")
def test_numba_and_numpy_agree_on_larger_input():
    d = pdist(np.random.default_rng(6).normal(size=(1500, 8)))
    np.testing.assert_array_equal(kennard_stone(d, use_numba=True),
                                  kennard_stone(d, use_numba=False))


def test_returns_permutation_starting_with_furthest_pair():
    X = np.random.default_rng(7).normal(size=(300, 3))
    d = pdist(X)
    order = kennard_stone(d)
    assert sorted(order.tolist()) == list(range(300))
    D = squareform(d)
    assert D[order[0], order[1]] == D.max()


def test_accepts_list_input():
    X = np.random.default_rng(8).normal(size=(20, 2))
    d = pdist(X)
    np.testing.assert_array_equal(kennard_stone(d.tolist()), kennard_stone(d))


def test_invalid_condensed_length_raises():
    with pytest.raises(ValueError):
        kennard_stone(np.ones(4))  # 4 is not n*(n-1)/2 for any integer n


def test_get_test_set():
    X = np.random.default_rng(9).normal(size=(50, 3))
    order = kennard_stone(pdist(X))
    X_test = get_test_set(X, order, 10)
    assert X_test.shape == (10, 3)
    np.testing.assert_array_equal(X_test, X[order[:10]])
