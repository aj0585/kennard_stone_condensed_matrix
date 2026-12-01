# Scaling to ~400 000 samples

Notes on running `kennard_stone()` on about 400k samples on a large machine.
They cover what the "memory read problem" is, what was measured, and what is
worth doing. Everything here keeps the condensed `pdist` design.

Two of the findings are now in the code: `n_select` (§4a) and
`use_numba=True` (§3). §6 is a step-by-step guide for a 400k run.
OPTIMISATION.md describes every optimisation in the code.

## 0. Size of the problem

| quantity (n = 400 000)               | value                         |
|--------------------------------------|-------------------------------|
| condensed distances, `n(n-1)/2`      | 8.0 × 10¹⁰ values             |
| memory for them (`pdist` → float64)  | **640 GB** (square form: 1.28 TB) |
| distance reads by `kennard_stone()`  | ≈ n per step × n steps ≈ 1.6 × 10¹¹ |

The node needs about 700 GB of free RAM for the distances alone. `pdist`
always returns float64, and a float32 copy would briefly need both at once
(960 GB), so halving it is not an option while staying with `pdist`.

## 1. What "the memory read problem" means

At every step the algorithm needs the distance from the newly selected sample
`p` to every other sample. In the condensed array those distances are in two
very different places (see the diagram at the top of `kennard_stone.py`):

```
k > p : row p of the upper triangle      -> one contiguous block
k < p : one value from each earlier row  -> scattered, each value in a different row
```

The CPU never fetches a single 8-byte number from RAM. It fetches the whole
64-byte *cache line* the number sits in. It also has to translate the address
through the page table, and the TLB cache for those translations is small.

* **Contiguous block:** one cache line serves 8 consecutive distances, and the
  hardware prefetcher sees the pattern and loads lines before they are needed.
* **Scattered values:** consecutive values are a whole row apart (up to 3.2 MB
  at 400k samples). Each one costs a full cache line (7/8 of it wasted), a
  page-table lookup, and ~80-100 ns of waiting for RAM. The prefetcher cannot
  predict it.

Measured with `benchmarks/read_pattern.py` (reading half a column each way,
cache-cold):

| n_samples | condensed size | contiguous   | scattered    | ratio |
|----------:|---------------:|-------------:|-------------:|------:|
|     5 000 |         0.1 GB | 0.84 ns/value| 7.0 ns/value |    8× |
|    30 000 |         3.6 GB | 0.49 ns/value| 8.2 ns/value |   17× |
|    50 000 |        10.0 GB | 0.55 ns/value| 8.9 ns/value |   16× |

So the scattered half of each step accounts for about **94% of the read time**.
That is what "memory-bound" meant in `OPTIMISATION.md`: the CPU spends its time
waiting for data, not computing. Faster arithmetic (numba, C) barely helps.
What helps is making each wait shorter, overlapping more waits, or waiting
less often.

The scattered reads cannot be laid out contiguously without storing each
distance twice (once per row and once per column), and that is the square
matrix again. So the options are the three below.

### Why ~8 ns and not ~90 ns?

A modern core can have roughly 10-20 cache misses in flight at once. NumPy's
fancy indexing (`condensed[column_offsets[:p] + p]`) has every address ready
up front, so the misses overlap. Code that **branches on a value it just
loaded** (e.g. `if d < min_dist[k]:` in a compiled loop) can stall on a
mispredicted branch until that load arrives, so far fewer misses overlap. This
is why the first numba version was not faster than NumPy, and why the
pruning prototype below did not pay off.

## 2. Shorter waits: huge pages (free on Linux, 1.5-1.65×)

With the normal 4 kB pages, a 640 GB array spans 160 million pages, so nearly
every scattered read also misses the TLB and has to walk the page table. With
2 MB "transparent huge pages" (THP) the walk is much cheaper.

NumPy on Linux **already asks for huge pages** for every large array
(`madvise`), and `pdist` allocates its output through NumPy, so no code change
is needed. The kernel just has to allow it. Check on the HPC node:

```bash
cat /sys/kernel/mm/transparent_hugepage/enabled   # want [always] or [madvise], not [never]
grep AnonHugePages /proc/meminfo                  # while running: should be ~ the array size
```

Measured with `benchmarks/huge_pages.py` (WSL2 Ubuntu, 40 000 samples, first
3 000 steps of the real NumPy loop):

| pages        | scattered read | NumPy loop per step |
|--------------|---------------:|--------------------:|
| 4 kB (off)   |  11.4-12.1 ns  |  0.40-0.41 ms       |
| 2 MB (on)    |   8.0-8.1 ns   |  0.24-0.27 ms       |

Windows does not do this automatically, so this is a reason to run on Linux.
1 GB pages (hugetlbfs, set up by an admin) would cover 640 GB with only 640
TLB entries and should help more. That was not measured here.

## 3. Overlapping more waits: threads (`use_numba=True`, ≈2-3× on a desktop)

**Implemented** as `kennard_stone(..., use_numba=True)` (the function is
`_select_remaining_numba` in `kennard_stone.py`; design notes in
OPTIMISATION.md §6).

Each step's reads are independent of each other, so they can be split across
threads. Each core brings its own pool of in-flight misses. The adopted
version keeps the same order and the same tie-breaking, and differs from the
first numba attempt in three ways:

* no `if` on loaded distances (the minimum is a select, so misses overlap);
* the precomputed `column_offsets` instead of a division per value;
* separate loops for the scattered (k < p) and contiguous (k > p) halves.

Measured with `benchmarks/thread_scaling.py` (WSL2, 40 000 samples, first
3 000 steps, TBB threading layer). This first run timed the selection loop
only (NumPy loop 0.82 s):

| threads | branchy numba (not adopted) | adopted numba | vs NumPy |
|--------:|----------------------------:|--------------:|---------:|
|       1 |                      1.12 s |        0.85 s |     1.0× |
|       4 |                      0.47 s |        0.36 s |     2.3× |
|       8 |                      0.42 s |        0.31 s |     2.7× |
|      12 |                      0.37 s |        0.28 s |     2.9× |
|      16 |                      0.40 s |        0.31 s |     2.7× |

Later runs timed the whole `kennard_stone()` call, which adds the fixed,
single-threaded search for the first pair (one pass over the 6.4 GB array).
They gave 1.6-1.9× from 6 threads up. End to end, ordering all 20 000 samples,
it was 1.8× (Windows, OpenMP) and 2.1× (Linux, TBB) faster than NumPy.

It levels off at about 2-3× because this desktop has 2 memory channels. HPC nodes
typically have 8-12 channels per socket, and at 400k each step has 10× more
reads to split up, so the per-step thread start-up is cheaper relative to the
work. Scaling should be better there, but it **needs measuring on the actual
node**.

Pitfall found on the way: numba's threading layer matters a lot. With the
fallback `workqueue` layer (what WSL had before installing `tbb`), starting
the threads cost ~0.4 ms per step and the parallel version was 2× *slower*
than NumPy. Use `tbb` (`pip install tbb`, then add the venv's `lib` folder to
`LD_LIBRARY_PATH`) or `omp`, and check with `numba.threading_layer()`.
`kennard_stone()` now warns if numba ends up on `workqueue`.

**Multi-socket nodes:** 640 GB will span the memory of every socket. Run under
`numactl --interleave=all python ...` so the array is spread over all memory
controllers instead of piling up on whichever socket `pdist` ran on. Not
measurable on this single-socket desktop.

## 4. Waiting less often

### 4a. Stop once the test set is chosen (`n_select`, simple, proportional)

**Implemented** as `kennard_stone(..., n_select=m)`.

By default `kennard_stone()` orders *all* n samples, but a test set only needs
the first m. Every step costs about the same, so stopping after m steps cuts
the loop time to m/n of the full run: a 20% test set takes about 20% of the
time. The m indices returned are identical to the first m of the full order.
`n_select=None` (the default) still orders everything.

### 4b. Triangle-inequality pruning (tried; not worth it)

Kennard-Stone is the same algorithm as "farthest point sampling". For true
metrics (euclidean, cityblock, chebyshev, ... but **not** sqeuclidean or
cosine), a distance read can be skipped when the triangle inequality proves it
cannot lower `min_dist`. The prototype in `benchmarks/pruning.py` is exact
(identical order):

| data (20 000 samples)            | selected | reads still needed | NumPy  | pruned | pruned, 2-pass |
|----------------------------------|---------:|-------------------:|-------:|-------:|---------------:|
| gaussian, 10 features            | 20%      | 24.6%              | 0.53 s | 0.66 s | 0.65 s         |
| gaussian, 10 features            | 100%     | 19.4%              | 2.22 s | 2.85 s | 2.61 s         |
| 200 features, 5 latent factors   | 20%      | 10.3%              | 0.55 s | 0.53 s | 0.49 s         |
| 200 features, 5 latent factors   | 100%     | 15.7%              | 2.43 s | 2.51 s | 2.49 s         |
| gaussian, 100 features           | 20%      | 98.9%              | 0.57 s | 0.94 s | 1.07 s         |

It removes 75-90% of the reads on low-dimensional data, but it is **not
faster**. Deciding which reads to skip needs a pass over all n samples every
step, and that pass costs about as much as the reads it saves. The reads that
remain are also unpredictable, so fewer of them overlap. On high-dimensional
data it barely prunes at all. Removing the per-step pass needs per-cluster
member lists (Elkan-style bookkeeping), which is a lot more complexity for an
uncertain gain. Not recommended.

## 5. Rough expectations at 400 000 samples

These are extrapolations from the measurements above, not measurements at
400k:

* `pdist` (single-threaded): ~4-6 ns per pair at 10 features → roughly 5-8
  minutes for 8 × 10¹⁰ pairs, growing with the number of features.
* Finding the first pair: one single-threaded pass over the 640 GB array,
  likely on the order of a minute (not measured).
* NumPy loop (default) on Linux with huge pages: ~200k scattered reads per
  step at ≥ 8-12 ns → about 2-3 ms per step → **~15-20 minutes for the full
  order**, or ~3-4 minutes with `n_select` set to a 20% test set.
* `use_numba=True`: divide the loop time by whatever `thread_scaling.py`
  shows on the node (2-3× here, hopefully more with more memory channels).

## 6. What was adopted, and how to run a 400k job

| step | status |
|------|--------|
| Linux with transparent huge pages | no code change; documented (1.5-1.65×) |
| `numactl --interleave=all` on multi-socket nodes | no code change; documented |
| stop after the test set (`n_select`) | **implemented** |
| multi-threaded numba loop (`use_numba=True`) | **implemented, opt-in** |
| triangle-inequality pruning | not adopted (not faster) |

Suggested run on a Linux HPC node:

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv -r requirements.txt
source .venv/bin/activate
export LD_LIBRARY_PATH=$VIRTUAL_ENV/lib:$LD_LIBRARY_PATH   # lets numba find TBB
export NUMBA_THREADING_LAYER=tbb
export NUMBA_NUM_THREADS=<cores allocated to the job>
cat /sys/kernel/mm/transparent_hugepage/enabled            # want [always] or [madvise]

# 1. Check scaling on this node first (a few minutes, needs ~6.4 GB):
python benchmarks/thread_scaling.py 40000 3000

# 2. The real job, spread over all sockets' memory:
numactl --interleave=all python my_split.py
```

where `my_split.py` does something like:

```python
from scipy.spatial.distance import pdist
from kennard_stone import kennard_stone, get_test_set

d = pdist(X)                                    # ~640 GB for 400k samples
n_test = int(0.2 * len(X))
order = kennard_stone(d, n_select=n_test, use_numba=True)
X_test = get_test_set(X, order, n_test)
```

If `thread_scaling.py` shows little gain on the node, drop `use_numba=True`.
The NumPy loop gives the identical result.

### Outside the condensed design (for completeness)

The 640 GB is the bigger obstacle than the speed. The only way around it is to
not store distances at all: compute each new sample's distances from `X` at
every step (n × features arithmetic per step, reading `X` contiguously). That
needs only O(n × features) memory and its reads are all sequential. It
abandons the `pdist`/condensed design, so it has not been explored here. It is
worth knowing it exists if the node cannot hold 640 GB.

## Reproducing

All scripts are in `benchmarks/`:

```bash
python benchmarks/read_pattern.py 30000          # contiguous vs scattered reads
python benchmarks/huge_pages.py off 40000 3000   # Linux only; compare with "on"
python benchmarks/huge_pages.py on  40000 3000
NUMBA_THREADING_LAYER=tbb python benchmarks/thread_scaling.py 40000 3000
python benchmarks/pruning.py 20000
python benchmarks/gather_micro.py 40000          # NumPy vs numba for the scattered read alone
```

Measured on an i5-12600K (6P + 4E cores, 2 memory channels), 32 GB RAM. The
Linux numbers come from WSL2 Ubuntu (16 vCPUs, 15 GB). Python 3.12, NumPy
2.0.2, SciPy 1.14.1, numba 0.60.0, tbb 2021.13.1.
