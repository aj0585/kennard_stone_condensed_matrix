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
```

* `kennard_stone(condensed_distances)` takes the condensed `pdist` output that
  represents the `(n_samples, n_samples)` distance matrix and returns all
  `n_samples` indices in the order Kennard-Stone selects them. The two most
  distant samples come first. Ties go to the lowest index.
* `get_test_set(X, kennard_stone_indices, n_samples)` returns
  `X[kennard_stone_indices[:n_samples]]`.

The algorithm and the condensed-index arithmetic are explained in the comments
at the top of [kennard_stone.py](kennard_stone.py). Performance notes and the
benchmarks behind them (including why numba is *not* used) are in
[OPTIMISATION.md](OPTIMISATION.md).

## Setup

Python 3.12, with dependencies pinned to the scikit-learn 1.5 era in
`requirements.txt`. The implementation itself only needs NumPy and SciPy.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv -r requirements.txt
```

## Tests

```powershell
.venv\Scripts\python -m pytest -q
```

The tests compare the result against a straightforward square-matrix
Kennard-Stone (several sizes, metrics, and a tie-heavy grid).

## Benchmarks

```powershell
.venv\Scripts\python benchmarks\benchmark.py
```
