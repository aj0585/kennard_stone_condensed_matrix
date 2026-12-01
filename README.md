# kennard_stone_condensed_matrix
Kennard-Stone implementation using the condensed distance matrix rather than the full square form distance matrix.

The square distance matrix is never built, so the distances need half the
memory (`n * (n - 1) / 2` values instead of `n * n`).

## Usage

```python
from scipy.spatial.distance import pdist
from kennard_stone import kennard_stone, get_test_set

distances = pdist(X)                  # condensed form, any pdist metric works
order = kennard_stone(distances)      # every sample index, in Kennard-Stone selection order
X_test = get_test_set(X, order, 20)   # the first 20 selected samples (rows of X)

# The indices themselves, e.g. for a train/test split:
test_idx = order[:20]
train_idx = order[20:]

# Large inputs: stop once the test set is chosen, and use all CPU cores.
order = kennard_stone(distances, n_select=20, use_numba=True)
```

* `kennard_stone(condensed_distances, n_select=None, use_numba=False)` takes
  the condensed `pdist` output that represents the `(n_samples, n_samples)`
  distance matrix and returns sample indices in the order Kennard-Stone
  selects them. The two most distant samples come first. Ties go to the
  lowest index.
  * `n_select`: stop after this many samples (default: order all of them).
    The result is the same as the first `n_select` of the full order, and
    the time saved is in proportion.
  * `use_numba`: run the selection loop on all CPU cores with numba. The
    result is identical. It is only worth it from ~10 000 samples up (1.5-2×
    at 10-20k on a desktop) and is slower for small inputs. Needs numba, and
    on Linux a proper threading layer (see OPTIMISATION.md §6).
* `get_test_set(X, kennard_stone_indices, n_samples)` returns
  `X[kennard_stone_indices[:n_samples]]`.

The algorithm and the condensed-index arithmetic are explained in the comments
at the top of [kennard_stone.py](kennard_stone.py).

* [OPTIMISATION.md](OPTIMISATION.md): every optimisation in the code, why
  it is there, and what it gains.
* [SCALING.md](SCALING.md): running on very large inputs (~400 000 samples,
  640 GB of distances). Covers the memory read bottleneck, huge pages, NUMA,
  threads, and a step-by-step guide for an HPC node.

## Setup

Python 3.12, with dependencies pinned to the scikit-learn 1.5 era in
`requirements.txt`. The implementation itself only needs NumPy and SciPy;
numba (and TBB on Linux) are optional, for `use_numba=True`.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv -r requirements.txt
```

## Tests

```powershell
.venv\Scripts\python -m pytest -q
```

The tests compare both loops (NumPy and numba) against a straightforward
square-matrix Kennard-Stone (several sizes, metrics, a tie-heavy grid,
`n_select` values and numba thread counts).

## Benchmarks

```powershell
.venv\Scripts\python benchmarks\benchmark.py                 # NumPy vs use_numba=True vs pdist
.venv\Scripts\python benchmarks\thread_scaling.py 40000 3000  # how use_numba scales with threads
```

Other scripts in `benchmarks/` reproduce the investigation in SCALING.md.
