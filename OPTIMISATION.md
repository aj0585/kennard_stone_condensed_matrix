# Optimisation notes

**Short version:** `kennard_stone.py` is pure NumPy. Numba was implemented,
tested (it gives the identical selection order) and benchmarked, but it was
**not adopted**: at the sizes where run time matters it was not reliably
faster, and importing it costs more time than it saves for most inputs. The
optimisations that *are* used are all plain NumPy and are described below.

---

## 1. Condensed storage (the main point of the repo)

`scipy.spatial.distance.pdist` returns only the upper triangle of the distance
matrix as a flat array of length `n * (n - 1) / 2`. The square form
(`squareform`) would store every distance twice plus a diagonal of zeros.

| n_samples | condensed (float64) | square (float64) |
|----------:|--------------------:|-----------------:|
|    10 000 |              0.4 GB |           0.8 GB |
|    20 000 |              1.6 GB |           3.2 GB |
|    50 000 |             10.0 GB |          20.0 GB |

The implementation never builds the square matrix. Every distance is read from
the condensed array with two formulas:

```
row_start(i)          = n*i - i*(i+1)//2          # where row i of the upper triangle begins
condensed_index(i, j) = row_start(i) + (j - i - 1)   for i < j
```

Apart from the condensed array itself, `kennard_stone` keeps only a few
length-`n` arrays (`min_dist`, `order`, `column_offsets`, plus one temporary
per step). That is O(n) memory against the O(n²) of the distances, so for
anything but tiny inputs the total is very close to the condensed array alone.

**Tip:** pass the `pdist` output straight in. It is already `float64`, so
`np.asarray(..., dtype=np.float64)` does not copy it. A `float32` array or a
Python list *would* be copied, briefly doubling memory.

## 2. Incremental `min_dist` update: O(n²) instead of O(n³)

Textbook Kennard-Stone (the reference in `tests/test_kennard_stone.py`)
recomputes, at every step, the minimum distance from every remaining sample to
*all* selected samples. That is O(n · k) work at step k, O(n³) in total.

Instead, `min_dist[k]` stores sample k's distance to its closest selected
sample. When sample `p` is selected, a sample's closest selected sample can
only change to `p`, so one comparison per sample is enough:

```
min_dist = minimum(min_dist, distance(·, p))
```

That is O(n) per step and O(n²) in total, about the same as reading the
distance matrix once, which is the least any exact Kennard-Stone can do.

Selected samples are marked by setting `min_dist` to `-inf`. `argmax` can then
never pick them again, and `minimum(-inf, x)` keeps them at `-inf`, so no
separate "selected" mask is needed.

## 3. In-place update without a temporary row (≈1.4-2× faster)

The distances from the newly selected sample `p` to every other sample sit in
two places in the condensed array:

```
          k < p                               k > p
 one entry in each earlier row k        row p: one contiguous block
 at row_start(k) + (p - k - 1)          condensed[row_start(p) : row_start(p) + n-p-1]
 (scattered -> gathered by index)       (a plain slice, no copy)
```

`_update_min_dist` applies `np.minimum(..., out=...)` separately to the two
halves of `min_dist` (`min_dist[:p]` and `min_dist[p+1:]` are views, so the
result is written straight back). The first version built a full length-`n`
"row of distances" array first and then took the minimum. Skipping that array
and the extra copy made the loop about 1.4-2× faster (e.g. 0.89 s → 0.56 s at
10 000 samples).

The gather indices `row_start(k) + (p - k - 1)` are split as
`(row_start(k) - k - 1) + p`. The bracket does not depend on `p`, so it is
computed once (`column_offsets`), and each step only adds `p` to a slice of it.

## 4. Why the loop is memory-bound (and why numba could not help much)

For `k > p` the distances are one contiguous block: fast, sequential reads.
For `k < p` each distance lives in a *different row* of the upper triangle,
roughly `n - k` elements after the previous one. Every read lands on a
different cache line, so for large `n` each one is close to a trip to main
memory. Over the whole run this scattered access dominates the time.

Numba removes Python/NumPy overhead (temporary arrays, several passes per
step) but cannot change *where* the data is. Once the condensed array is much
bigger than the CPU cache (≈ a few thousand samples), both versions spend most
of their time waiting on the same memory reads.

## 5. The numba experiment

Two numba variants are in `benchmarks/numba_candidates.py`:

* **serial**: one fused loop per step that reads the distance, updates
  `min_dist`, and tracks the running argmax, with no temporary arrays.
* **parallel**: the same loop split into chunks over threads (`prange`), with
  a per-chunk argmax merged at the end of each step.

Both return exactly the same order as `kennard_stone()`, ties included (checked
by the benchmark).

Results on an i5-12600K (6 performance + 4 efficiency cores), 32 GB RAM,
Windows 11, Python 3.12, NumPy 2.0.2, SciPy 1.14.1, numba 0.60.0. Data:
10 features, Euclidean. Times in seconds; numba timed after compilation.

Run 1:

| n_samples | pdist | **numpy** | numba serial | numba parallel |
|----------:|------:|----------:|-------------:|---------------:|
|     1 000 | 0.002 | **0.007** |        0.003 |          0.007 |
|     2 000 | 0.009 | **0.017** |        0.008 |          0.015 |
|     5 000 | 0.040 | **0.131** |        0.082 |          0.057 |
|    10 000 | 0.163 | **0.539** |        0.395 |          0.186 |
|    20 000 | 0.687 | **2.268** |        1.679 |          2.946 |

Run 2 (same script, large sizes only):

| n_samples | pdist | **numpy** | numba serial | numba parallel |
|----------:|------:|----------:|-------------:|---------------:|
|     5 000 | 0.040 | **0.131** |        0.083 |          0.060 |
|    10 000 | 0.299 | **1.000** |        1.086 |          0.839 |
|    20 000 | 1.221 | **4.164** |        5.910 |          2.995 |

Reading these:

* **Small n (≤ 2 000):** numba is about 2× faster, but the whole selection
  takes ~10 ms either way.
* **Large n (10 000 to 20 000):** large-`n` timings vary by about 2× between
  runs because the loop is memory-bound (and which core type it lands on
  matters). Serial numba ranged from 1.35× faster to 1.4× *slower* than NumPy.
  Parallel numba was up to ~2× faster in some runs and slower in others.
* **Fixed cost:** `import numba` takes ~0.9 s, and loading the cached compiled
  function another ~0.3 s (~0.4 s if it has to compile). That ~1.2 s is paid
  on every new Python process. Even taking numba's best run, it saves ~0.6 s
  at 20 000 samples, so it only breaks even somewhere past ~30 000 samples
  (a 3.6 GB condensed matrix).

**Decision:** numba adds a dependency, a compile step and a second code path
for no reliable speed-up, so it is left out. The parallel version is also
noticeably harder to read (manual chunking and an argmax merge). If you
regularly run Kennard-Stone on 50 000+ samples on one machine, it is worth
re-running the benchmark there. Swapping in the parallel variant is the only
change that might pay off.

## Reproducing

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv -r requirements.txt
.venv\Scripts\python benchmarks\benchmark.py            # default sizes
.venv\Scripts\python benchmarks\benchmark.py 5000 30000 # custom sizes
```
