# Optimisation notes

This document covers every optimisation in `kennard_stone.py`, why it is
there, and what it was measured to gain. The investigation for very large
inputs (~400 000 samples) is in [SCALING.md](SCALING.md), which also explains
the "memory read problem" in more depth.

| # | optimisation | where | default | gain | added complexity |
|---|--------------|-------|---------|------|------------------|
| 1 | condensed storage | whole module | always | ½ the memory | index arithmetic |
| 2 | incremental `min_dist` | main loop | always | O(n²) instead of O(n³) | none |
| 3 | in-place update, precomputed offsets | `_update_min_dist`, `_column_offsets` | always | 1.4-2× | a few lines |
| 4 | stop after `n_select` samples | `kennard_stone(n_select=...)` | off (orders all) | time ∝ samples selected | a few lines |
| 5 | multi-threaded numba loop | `_select_remaining_numba`, `use_numba=True` | off | 1.5-2.9× for ≥ 10k samples | one ~40-line function |
| 6 | huge pages, NUMA interleaving | environment only | n/a | 1.5-1.65× (huge pages) | none |

Considered and **not** used: a single-threaded numba loop, the first
("branchy") parallel numba loop, and triangle-inequality pruning (sections 5
and 7, and SCALING.md).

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
|   400 000 |              640 GB |          1.28 TB |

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
computed once (`_column_offsets`), and each step only adds `p` to a slice of it.

## 4. Stopping after `n_select` samples

`kennard_stone(d, n_select=m)` stops once `m` samples are selected and returns
those `m` indices. They are identical to the first `m` of the full order: the
selection never looks ahead, so stopping early changes nothing before that
point (this is tested for both loops). Every step reads about the same amount
of data, so the loop time is roughly proportional to `m / n`. A 20% test set
takes about 20% of the time of ordering everything. This is the cheapest big
win for large inputs: a few lines, and nothing new to understand.

`n_select=None` (the default) orders all samples, as before. A value larger
than `n_samples` is capped at `n_samples`.

## 5. Why the loop is memory-bound

For `k > p` the distances are one contiguous block: fast, sequential reads.
For `k < p` each distance lives in a *different row* of the upper triangle,
roughly `n - k` elements after the previous one. Every read lands on a
different 64-byte cache line (of which only 8 bytes are used) and usually a
different memory page, so for large `n` each one is close to a full trip to
main memory. Measured, a scattered value costs ~16× more than a contiguous one
once the array is larger than the CPU cache, and the scattered half is ~94% of
the read time (`benchmarks/read_pattern.py`, see SCALING.md §1).

Speeding up the arithmetic therefore barely helps. What helps is having
**more reads in flight at once** (section 6), making each read **cheaper**
(huge pages, section 8), or doing **fewer** steps (section 4).

The first numba attempt is a good illustration. It was a single fused loop
("read distance, `if d < min_dist[k]`, track argmax"), and single-threaded it
was not reliably faster than NumPy: between 1.35× faster and 1.4× *slower*
over repeated runs at 10 000-20 000 samples. Part of the reason is that an
`if` on a value just loaded from RAM can stall the CPU until that value
arrives, so fewer reads overlap. NumPy's fancy indexing computes all the
addresses up front and has no such branch.

## 6. Multi-threaded numba loop (`use_numba=True`)

`_select_remaining_numba` does exactly what the NumPy loop does and returns
exactly the same order, ties included (tested with 1, 2, 3 and all threads,
including more threads than samples). Its job is to keep many more of the
slow scattered reads in flight:

* **Threads:** at each step the `n` samples are split into one contiguous
  chunk per thread (`numba.prange`). Each thread updates `min_dist` for its
  chunk and finds the largest `min_dist` in it. The per-chunk winners are then
  merged in index order, so ties still go to the lowest index, like
  `np.argmax`. Each core adds its own pool of outstanding cache misses.
* **No `if` on loaded distances:** the minimum is `d if d < m else m`, which
  compiles to a select instead of a branch. The parallel version *with*
  branches was ~1.1-1.4× slower.
* **Two loops per chunk** (scattered `k < last`, contiguous `k > last`), so
  there is no "which half?" test per value. Indices come from the
  precomputed `column_offsets`, with no division.
* **Selected samples need no test:** their `min_dist` is `-inf`, and
  `min(-inf, d)` stays `-inf`.

### Measured

i5-12600K (6 performance + 4 efficiency cores, **2 memory channels**), 16
threads. Data: 10 features, Euclidean. Whole `kennard_stone()` call, all
samples ordered, best of 2-5 runs, numba already compiled.

| n_samples | pdist | NumPy (default) | `use_numba=True`, Windows (OpenMP) | `use_numba=True`, Linux/WSL2 (TBB) |
|----------:|------:|----------------:|-----------------------------------:|-----------------------------------:|
|     1 000 | 0.002 s | 0.004-0.005 s | 0.007 s (0.7×) | 0.024 s (0.2×) |
|     2 000 | 0.005-0.009 s | 0.02 s | 0.018 s (1.2×) | 0.047 s (0.4×) |
|     5 000 | 0.04 s | 0.14-0.15 s | 0.27 s (0.6×) | 0.14 s (1.0×) |
|    10 000 | 0.14-0.32 s | 0.55-1.15 s | 0.72 s (**1.6×**) | 0.37 s (**1.5×**) |
|    20 000 | 0.62-1.33 s | 2.4-4.0 s | 2.25 s (**1.8×**) | 1.15 s (**2.1×**) |

Speed-up by thread count, 40 000 samples (6.4 GB), first 3 000 steps
(`benchmarks/thread_scaling.py`):

| threads | Windows (OpenMP) | Linux/WSL2 (TBB) |
|--------:|-----------------:|-----------------:|
|       1 | 1.1× | 0.9-1.0× |
|       4 | 1.9× | 1.6-2.3× |
|  6 - 16 | 2.1-2.2× | 1.6-2.9× |

The range on Linux comes from two kinds of run. The lower figures time the
whole call, including the fixed setup (the single-threaded `argmax` over the
6.4 GB array to find the first pair). The higher figures time the loop only.
Timings on this desktop vary by up to ~1.5× between runs because the work is
memory-bound.

The speed-up levels off around 6 threads because this desktop has only 2
memory channels. A server or HPC node with 8-12 channels per socket, and
10× more reads per step at 400 000 samples, should scale further. That is
**not measured**; run `benchmarks/thread_scaling.py` on the target machine.

### Why it is opt-in (default `use_numba=False`)

* Below ~5 000 samples it is *slower*: each step starts the thread team
  (tens of microseconds), which is more than the step's work.
* `import numba` takes ~0.9 s, and loading the compiled function from cache
  ~0.3 s more (~0.4 s if it has to compile, which `cache=True` makes a
  one-off). Below ~10 000 samples that is more than it saves.
* NumPy stays the readable reference implementation, and numba stays an
  optional dependency (`kennard_stone.py` imports without it).

### Threading layer: check it

numba runs `prange` loops on a "threading layer": TBB, OpenMP, or its own
fallback, `workqueue`. With `workqueue`, starting the threads cost ~0.4 ms
per step in testing, and `use_numba=True` was ~2× **slower** than NumPy.
`kennard_stone()` emits a `RuntimeWarning` if it finds numba on `workqueue`.

* Windows: OpenMP is normally available and picked automatically.
* Linux: `pip install tbb` (the pinned `requirements.txt` does this on Linux),
  then make its library findable, and select it:

  ```bash
  export LD_LIBRARY_PATH=$VIRTUAL_ENV/lib:$LD_LIBRARY_PATH
  export NUMBA_THREADING_LAYER=tbb      # or omp, if libgomp/libiomp is installed
  python -c "import numba; print(numba.config.THREADING_LAYER)"
  ```

  `benchmarks/benchmark.py` prints the layer it actually used.
* Thread count: numba uses all cores by default. Set `NUMBA_NUM_THREADS`
  (or call `numba.set_num_threads`) to match your job allocation on a shared
  node.

## 7. Not adopted

* **Single-threaded numba** (fused loop, or the branch-free loop without
  threads): about the same speed as NumPy (0.5-1.4× depending on the run),
  for an extra dependency. Kept in `benchmarks/numba_candidates.py`.
* **Branchy parallel numba** (`_select_parallel` in `numba_candidates.py`):
  ~1.1-1.4× slower than the adopted version. Also kept there.
* **Triangle-inequality pruning**: skips 75-90% of reads on low-dimensional
  data but was not faster, and only works for true metrics. See SCALING.md §4b
  and `benchmarks/pruning.py`.

## 8. No code needed: huge pages and NUMA

* **Huge pages (Linux).** NumPy asks the kernel for 2 MB "transparent huge
  pages" for every large array, including the one `pdist` returns. Fewer,
  larger pages make the scattered reads' address translation much cheaper:
  measured **1.5-1.65×** faster for the NumPy loop at 40 000 samples. It only
  needs the kernel to allow it (`/sys/kernel/mm/transparent_hugepage/enabled`
  showing `[always]` or `[madvise]`). Windows does not do this, which is one
  more reason to run large jobs on Linux.
* **Multi-socket machines.** Start Python under `numactl --interleave=all` so
  the condensed array is spread over every socket's memory controllers
  instead of filling up one socket first. Not measured (single-socket desktop).

Details and measurements: SCALING.md §2-3.

## Reproducing

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv -r requirements.txt
.venv\Scripts\python -m pytest -q
.venv\Scripts\python benchmarks\benchmark.py              # default sizes
.venv\Scripts\python benchmarks\benchmark.py 5000 30000   # custom sizes
.venv\Scripts\python benchmarks\thread_scaling.py 40000 3000
```

Python 3.12, NumPy 2.0.2, SciPy 1.14.1, numba 0.60.0, tbb 2021.13.1 (Linux).
