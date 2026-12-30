# cycle_count: exact k-bounded directed simple-cycle histograms

Maturity: **stable** from 0.1.0 (SemVer applies; the sequential, OpenMP and CUDA backends, the
Python binding, the `dyng cycle_count` command line and the benchmark-suite record
`benchmarks/paper/ieee_tc_dyntrucy.yaml` since 0.1.0). Header: `<dyng/cycle_count.hpp>`. Oracle: `compute`. Determinism: `exact_value`.
Ported from CycleEnumeration-GPU@0a976ad, the code of TruCy / DynTruCy (Khanda, Shovan, Satpathy,
Das; submitted to IEEE Transactions on Computers). dynG implements the exact k-bounded
enumeration of that code, **not** the paper's approximate kappa-truncated TruCy search (Section 7).

## 1. Problem

**What it computes.** Input: a directed graph with sorted rows and no parallel edges, and a length
bound k >= 2 (or no bound). Output: the histogram `counts[len]`, the number of directed simple
cycles of each length 2..k. A cycle is a closed path without repeated vertices; a 2-cycle is a
pair of opposite edges; self-loops lie on no cycle. Every cycle is counted once, from its smallest
vertex. The counts are exact: they are what the paper calls the "optimal" (reference) counts.

**Update model.** A batch of edge insertions and deletions is applied to the graph under its
`batch_semantics`, and the histogram changes by the cycles the batch destroys (counted on the
graph before the batch, G_t) and creates (counted on the graph after it, G_{t+1}), without
recounting the rest. Postcondition: `update()` equals `compute()` on the new graph exactly.

### 1.1 Graph requirements

| Requirement | Why | If not met |
|---|---|---|
| `row_order::sorted` | the searches rely on sorted rows (neighbors above the root, the ownership lookups; the CUDA kernels close cycles with one `lower_bound`) | `invalid_argument_error` naming the property and the fix |
| `multi_edges::forbid` | a cycle is a vertex sequence; parallel edges would count it once per edge choice | `invalid_argument_error` |
| weights | ignored: instantiated for `unweighted` and `int32` weights, so a weighted sssp graph with the default properties can be shared (`dyng::update(res, g, batch, tree, hist)`) | – |
| in-edges | not read (`store_transposed` is not needed; the update never transposes the graph) | – |
| vertex type | `int32_t` (the ownership table keys two 32-bit ids); offsets `int32_t` or `int64_t`; weights `unweighted` or `int32_t` | compile error: a `static_assert` in `compute`, `update` and `dyng::update` names the supported types |
| length bound (cuda) | the device searches keep their path in thread-local arrays of at most 64 vertices (`kMaxDeviceCycleLength`): the effective bound max(min(k, n), 2) must be <= 64 (a larger k is accepted while the graph has at most 64 vertices, as the original's; no bound means k = n) | `invalid_argument_error` naming 64 and the bound, before anything changes (for an update: with every vertex the batch names) |

`graph_properties::cycle_enum_compatible()` is the preset of the original: sorted rows, no
parallel edges, no weights and `batch_semantics::set()` (a deletion of a missing edge, an
insertion of an existing edge and a self-loop are no-ops; new vertex ids grow the graph). Every
other batch semantics is accepted as well: Step 0 reduces a batch to the change of the edge set
(weight-only upserts are no-ops for cycle_count). Parity with the original is defined under
`set()`. `batch_semantics::as_sets` cannot be combined with `on_existing_insert = upsert`,
`deletions_first = false`, unsorted rows or parallel edges; a graph built with such properties
throws `not_supported_error` when it is constructed.

## 2. Template mapping

```
normalize -> translate -> prepare -> [before_apply -> (AG: count -)] -> commit ->
identify_affected -> seed -> { AG: count + } -> finalize
```

cycle_count is an **aggregate-delta** problem: `detail::cycle_count_problem` in
`cpp/src/algorithms/cycle_count/problem.hpp` (the template card is at its top), run by the
framework's enactors (`docs/developer/framework.md`) with the ownership rule
`ownership::min_member` (invariant I2). The host backends run the hooks below (Tier A); the CUDA
backend is Tier B: the framework runs `normalize` and the subtraction on G_t (`count(-)`, the delete
phase of the ported kernels on the resident device graph), and `enact_fused`
(`cycle_count.enact_fused`) runs the insert phase, the histogram copy and the delta inside the same
stages as the host backends. With `engine::lean` the two phases count by joins instead (Section 4,
"The lean engine"), and `enact_lean` (`cycle_count.enact_lean`) takes the place of `enact_fused`.

| Step | Hook (profiler stage) | What it does | Original |
|---|---|---|---|
| 0 | `normalize` (`cycle_count.normalize`) | the net structural change on G_t: deletions of existing edges, insertions of new (or deleted and re-inserted) edges, each sorted by (source, destination) without repeats (from 256 changes on a bucket sort: 0.7x of the original's `std::sort` on sorted input, 0.3x on shuffled input, with no shortcut for sorted lists); self-loops dropped. Under `batch_semantics::as_sets` the framework computes it once for every result and the commit (ADR 0020); with `self_loop::keep` a self-loop stays in the lists (the graph stores it) and the phases skip it, since it lies on no cycle. On a resident CUDA graph whose host copy is stale the membership of each change in G_t is tested on the device, so a chain of updates never downloads the graph | `prepare_batch` |
| 1a | `count` on the old view = count(-) (`cycle_count.count_minus`) | for every deleted edge in id order, the cycles through it on G_t that contain no deleted edge of smaller id (ownership = the smallest id, `changed_edge_index`) | delete phase of `update_static_histogram` |
| apply | commit (`cycle_count.commit` > `graph.apply`) | the batch applied once; no transposition (the searches read the out-edges only). On cuda under set semantics without weight columns the batch is merged into the resident graph on the device | `apply_batch` (CUDA: `build_next_rows_kernel`) |
| 1b | `identify_affected` (`cycle_count.identify_affected`) | the inserted edges and their ownership index | – |
| 2 | `count` on the new view = count(+) (`cycle_count.count_plus`) | the owned cycles through every inserted edge on G_{t+1} | insert phase |
| finish | `finalize` (`cycle_count.finalize`) | counts += added - removed; a bucket that would become negative throws `internal_error` and poisons the result | `apply_histogram_delta` |

`compute()` is the static enactor: `cycle_count.reset` -> `cycle_count.count` ->
`cycle_count.finalize` (on cuda inside `cycle_count.enact_fused`, the Tier B `compute_fused`).
Under set semantics the `cycle_count.normalize` stage is called twice per update: the framework's
Step 0 and the hook that takes its lists.

The four Chapter 3 challenges: (i) the affected set is the set of change edges (a cycle changes
only if it contains a changed edge); (ii) the propagation scope is a depth-bounded search from each
change edge, no iteration; (iii) correctness under parallelism comes from ownership: a cycle
through several change edges of one phase is counted only by the smallest id, so the per-edge
searches are independent and the per-thread histograms are summed; (iv) the data structure is the
compact sorted CSR, whose sorted rows the searches rely on.

## 3. API

```cpp
using graph_t = dyng::graph<std::int32_t, std::int64_t, dyng::unweighted>;
auto edges = dyng::io::read_edge_list<std::int32_t, dyng::unweighted>("DD_A.txt");
graph_t g = graph_t::from_edges(res, edges.view(), dyng::graph_properties::cycle_enum_compatible());
dyng::cycle_count::options opt;
opt.max_length = 4;
auto hist = dyng::cycle_count::compute(res, g, opt);
auto st = dyng::cycle_count::update(res, g, batch.view(), hist);
dyng::io::write_histogram_csv(std::cout, hist.counts());   // "# cycle_size, num_of_cycles" ...
```

**Python** (`dyng.cycle_count`; the options are keywords with the C++ field names):

<!-- snippet: cycle-count-python -->
```python
import numpy as np
import dyng

# CycleEnumeration-GPU's graph: sorted rows, no parallel edges, set semantics (deleting a missing
# edge or inserting an existing one is a no-op).
src = np.array([0, 1, 2, 2, 3, 3, 1], dtype=np.int32)
dst = np.array([1, 2, 0, 3, 0, 1, 0], dtype=np.int32)
g = dyng.Graph.from_edges(src, dst, properties="cycle_enum_compatible")
hist = dyng.cycle_count.compute(g, max_length=4)          # cycles of length 2..4
print(hist.counts.tolist(), hist.total)

st = dyng.cycle_count.update(g, dyng.EdgeBatch(insert=([0], [3]), delete=([2], [0])), hist)
print(hist.to_dict(), st.cycles_removed, st.cycles_added)
assert hist.counts.tolist() == dyng.cycle_count.compute(g, max_length=4).counts.tolist()
print(dyng.io.histogram_csv(hist), end="")                # the original's CSV
```

<!-- snippet-output: cycle-count-python -->
```text
[0, 0, 1, 2, 1] 4
{2: 2, 3: 2, 4: 1} 1 2
# cycle_size, num_of_cycles
2, 2
3, 2
4, 1
Total, 5
```

`hist.counts[len]` is the number of cycles of length `len` (a zero-copy {py:class}`dyng.Array`;
indices 0 and 1 are always 0), `hist.count(len)`, `hist.total` and `hist.to_dict()` read it.
`dyng.io.read_edge_list("DD_A.txt", properties="cycle_enum_compatible")` loads a TUDataset file
the way the original's parser does, and `dyng.generators.legacy.cycle_enum_batch(g,
num_deletions=..., num_insertions=..., seed=...)` makes the original's batches, bit for bit
(`examples/python/cycle_count_update.py`). `dyng.update(g, batch, tree, hist)` updates a
cycle histogram together with `sssp` trees on one weighted graph with the default properties.

**Command line** ({doc}`../api/cli`): the histogram CSV of CycleEnumeration-GPU's `cycle-enum`,
byte for byte (here on the TUDataset fixture of the tests):

```console
$ dyng cycle_count compute --graph tudataset_A.txt --max-length 4
# cycle_size, num_of_cycles
2, 88
3, 470
4, 3388
Total, 3946
$ dyng cycle_count update --graph tudataset_A.txt --max-length 4 \
      --num-deletions 40 --num-insertions 40 --seed 1 --compare-recompute
update_seconds=...
recompute_seconds=...
match=yes
# cycle_size, num_of_cycles
2, 60
3, 341
4, 2228
Total, 2629
```

`--num-deletions`, `--num-insertions` and `--seed` generate the batch as the original's
`--deletes`, `--inserts` and `--batch-seed` do (`dyng generate cycle_enum_batch` writes it to a
file, `--batch FILE` reads it back); `--backend` and `--threads` choose the backend.

| Option | Default | Meaning |
|---|---|---|
| `max_length` | -1 | longest counted length (>= 2), or -1: no bound. The histogram has min(k, max(n, 2)) + 1 entries (no simple cycle is longer than n), so a bound far above n costs nothing. Without a bound see Section 5 for the cost per backend. Fixed at `compute()` |
| `method` | `search_method::johnson` | the search (the only one); fixed at `compute()` |
| `mode` | `cycle_mode::simple` | static simple cycles (time-window and temporal modes: 0.5); fixed at `compute()` |
| `cuda_engine` | `engine::automatic` | cuda only: `automatic` and `fused` run the fused kernels (Tier B). `lean` (new in 0.5) selects the lean engine for `update()`: the same counts by joins of neighbour lists, for cycles of up to 5 vertices (Section 4); with a longer effective bound, so also with the default bound on a graph of more than 5 vertices, `compute()` and `update()` throw `not_supported_error` before anything changes. `automatic` never chooses it. `operators` throws `not_supported_error` (there is no operators engine) |
| `scheduler` | `cuda_scheduler::work_queue` | cuda `compute()` only: the work queue, or `naive` (one thread per root; the original's debugging and parity path) |
| `work_items` | `cuda_work_items::automatic` | cuda `compute()` with the work queue: `roots`, `edges` (r -> v1, v1 > r), `two_hop` (r -> v1 -> v2, numbered implicitly), or `automatic` (the original's rule: edges up to k = 3 and at k = 4 below 16 edges per vertex, two-hop otherwise). Every cycle has exactly one prefix of each kind: the counts never depend on it |

`stats`: `batch` (the apply summary), `deletions` / `insertions` (the change edges of the two
phases), `cycles_removed` / `cycles_added`, and the inherited counters with their cycle_count
meaning: `affected` (the number of lengths whose count changed), `frontier_visits` (the change
edges searched, deletions + insertions), `iterations` (always 0: no iterative loop),
`fallback_used` (always false), `converged` (always true), `engine_used` (`engine::operators`
on the host backends; on cuda `engine::fused`, or `engine::lean` if `cuda_engine` asks for it).
Every counter is deterministic for cycle_count, including the two that `update_stats` calls
schedule-dependent. `result`: `counts()`, `count(len)`, `total()`,
`bound()` (min(k, max(n, 2))), `get_options()`, `set_options()` (the tunables `cuda_engine`,
`scheduler` and `work_items` change; `max_length`, `method` and `mode` are fixed at `compute()`
and a change throws `invalid_argument_error`), `clone()`. A result poisoned by a failed update
throws `stale_result_error` from every accessor except the `noexcept` `graph_version()`.
`dyng::update(res, g, batch, r1, r2, ...)` updates cycle_count together with other results on one
graph (e.g. sssp on a weighted graph with the default properties; weights are ignored).

The example is `examples/cpp/cycle_count_update.cpp`; the drop-in clone of the original CLI is
`tools/compat/cycle_enum` (`dyng-compat-cycle-enum`).

## 4. Backends and determinism

| Backend | compute | update |
|---|---|---|
| sequential | the original's sequential Johnson: path-membership blocking with a bound, Johnson's blocked lists without one | `update_static_histogram` |
| openmp | the original's OpenMP counter: roots in parallel (`schedule(dynamic)`), one histogram per thread | `update_static_histogram_openmp`: change edges in parallel, one histogram per thread; with one thread the sequential phases |
| cuda | the original's static CUDA counters (`count_simple_cycles_johnson_queue_device`, and `count_simple_cycles_johnson_device` with `scheduler = naive`): the exact pruned DFS (`extend_prefix`, a `lower_bound` closes each cycle), path and cursors in thread-local arrays of a compile-time capacity (4, 8, 16, 32 or 64), one per-thread histogram reduced across the warp and flushed once; the work queue: a resident grid (occupancy limit x SMs, 128 threads) claims prefix items from a global counter | `update_static_histogram_cuda`: the delete phase on the resident G_t, the insert phase on G_{t+1}; work items are (change, first hop) pairs numbered by a prefix sum; path membership instead of a visited array; an `owner[]` array per CSR position gives the ownership id of a change edge |

Determinism: **`exact_value`**. The histograms (and every `stats` counter) are identical on every
backend, thread count and run, because they are sums of integers; the order in which threads find
cycles does not matter. Counts are 64-bit; on the host backends a sum beyond 2^64 - 1 throws
`capacity_error`. On cuda the order in which the resident grid claims work items, and so the order
of the 64-bit `atomicAdd`s that flush each warp's histogram, changes from run to run; the sums do
not. Neither do the scheduler, the kind of work item or the grid size: every cycle is found from
exactly one root, one first edge and one two-hop prefix, so every choice counts each cycle once
(the CUDA tests compare every combination with the sequential count). The device sums wrap at
2^64 as the original's do (only the host-side merge of the two update phases is checked); one
length would need more than 10^19 cycles, some 10^8 times COLLAB's k = 4 total.

**CUDA work items.** A work item is a prefix of a search that one thread extends to the end:

| Call | Work items (`work_items`) | Numbered by |
|---|---|---|
| `compute()`, `scheduler = naive` | one root per thread | the thread index |
| `compute()`, work queue, `roots` | a root r | a global counter claimed by the resident grid |
| `compute()`, work queue, `edges` | an edge r -> v1 with v1 > r | `forward_rows_kernel` + a scan of the forward degrees, `fill_edge_items_kernel` |
| `compute()`, work queue, `two_hop` | a path r -> v1 -> v2 with v1, v2 > r | implicitly: `target_degree_kernel` + a scan; a thread finds its prefix by a binary search over the scanned edge items (no array of two-hop items) |
| `update()`, delete and insert phases | a (change edge, first hop from its head) pair | `item_counts_kernel` + a scan over the change edges of the phase |

`automatic` follows the original: edges up to k = 3 and, at k = 4, below 16 edges per vertex;
two-hop items otherwise. The resident grid is the occupancy limit times the number of SMs, 128
threads per block (12 x 64 blocks on an RTX A5000); the search capacity is the smallest of 4, 8,
16, 32 or 64 that holds the effective bound, fixed at compile time per kernel instantiation.

Memory. The per-thread visited marks, search stacks and counters, the ownership table and the
phase histograms live in a workspace leased from the resources handle (ADR 0015); each thread
sizes its own scratch at the start of the parallel region that uses it. The ownership table is a
flat open-addressing table whose arrays are reused (the original's `std::unordered_map` allocates
a node per change edge on every update). So once a first update of a given size has run, the
algorithm phase of an update (after the commit) allocates nothing (invariant I9), except when a
larger batch, a longer cycle than any before or a larger graph grows an array (a histogram of an
unbounded result grows with the vertex count). The per-thread counters grow with the longest
cycle actually found, not with the length bound, and the reduction reads and clears only the
lengths a search reached: an update costs what its searches cost, bounded or not.

**The CUDA backend** is the straight port of CycleEnumeration-GPU's `src/cuda` and
`src/dynamic/update_cuda_kernel.cu` (the kernels templated on the offset type: with `int32_t`
offsets they are the original's 32-bit ones). Two things differ by design:

- **The graph is resident.** A graph built with CUDA resources is uploaded once (the first
  `compute()` or `update()`), not per call as the original does. Under `batch_semantics::set()` (or
  any `as_sets` semantics) without weight columns, `update()` merges the batch into the sorted rows
  on the device (the original's `build_next_rows_kernel`, which it runs and discards), so the next
  update finds G_{t+1} on the device; the insertion ids that kernel writes are the owner array of
  the insert phase. The host copy of the graph is then stale and is downloaded when something reads
  it (`g.view()`, `g.to_csr()`, a host backend), on the stream of the resources that built the
  state. Step 0 of the next batch does not read it: it sorts the batch on the host, as the
  original's `prepare_batch` does, and tests the membership of each change in G_t with one binary
  search per change on the device, so a chain of updates stays on the device. Other semantics and
  weighted graphs apply the batch on the host and upload the new graph (ADR 0020).
- **Scratch memory is leased.** The item arrays, owner arrays, prefix sums and histograms come from
  the workspace pool of the resources handle (ADR 0015), on its stream; the original allocates them
  with `cudaMalloc` on every call (inside its timed kernel region).

The histograms are copied back to the host at the end of every call (the result is a host array on
every backend).

**The lean engine** (cuda, `cuda_engine = engine::lean`; new in 0.5) is dynG's own second engine for
`update()`. The fused engine searches paths, with one kernel that holds the path of each thread. The
lean engine joins neighbour lists, with a join of its own for each cycle length. Its counts are the
same integers, on every graph and batch that both take. `compute()` runs the same static count with
both engines, so what the option changes is the update.

For a changed edge s -> t, with N+(v) the out-neighbours and N-(v) the in-neighbours of v:

| Length | Cycle | What is counted |
|---|---|---|
| 2 | s -> t -> s | whether t -> s exists |
| 3 | s -> t -> a -> s | the common vertices of N+(t) and N-(s) |
| 4 | s -> t -> a -> b -> s | for every a in N+(t), the common vertices of N+(a) and N-(s) except t |
| 5 | s -> t -> a -> x -> b -> s | the half paths t -> a -> x and x -> b -> s that meet in the same x, without those with a = b |

- **Each cycle is counted once.** As in the fused engine, a cycle through several changed edges
  belongs to the one with the smallest position in the sorted change list of its phase. The lean
  engine needs no lookup in that list: the entries of the rows are marked if the batch changed them,
  and a marked edge u -> v has a greater position than s -> t exactly if (u, v) is greater than
  (s, t).
- **Walk or scan (bounds 3 and 4).** The engine reads the out-edges of the graph only, and finds the
  last edge of a cycle in one of two ways. It *walks* the paths from t along the out-edges and looks
  s up in the row of the last vertex. Or it *scans* all edges of the graph once, collects N-(s) for
  the source s of every changed edge, and joins the out-rows with these lists. One scan before the
  commit serves both phases: it collects the in-neighbours in G_t for the deletions and those in
  G_{t+1} for the insertions. The engine chooses for each update by the rule of Section 5, which is
  an estimate and not always right; the choice never changes a count. If a scan finds more than 64
  Mi in-neighbours, the work is divided: one scan per phase and group of sources, on the graph of
  that phase.
- **Length 5.** With a bound of 5 each phase first makes the in-neighbour lists of its whole graph,
  as scratch memory. The half paths of the smaller side of a changed edge are counted in a hash
  table of their end points x, and the half paths of the other side look their x up in it. Lengths 3
  and 4 use the in-neighbour lists as well, so nothing is scanned for them.
- **Nothing is kept in the graph or the result** for this engine between two updates, and
  `store_transposed` makes no difference. All scratch memory is leased from the workspace pool of
  the resources handle, as with the fused engine, and the pool keeps it for the next update until
  `resources::release_workspaces()`. The engine can change from one update to the next
  (`set_options()`).
- **Its kernels are loaded when they are needed.** They are a kernel group of their own
  (`cycle_count_lean`), which a process loads when it computes a result for this engine, or at its
  first update with it. `resources::warm_up()` loads it with the others.
- **Limit.** The engine has one join per length, for lengths up to 5. The effective bound
  min(k, max(n, 2)), with n after the batch, must not be larger (Section 6). With set semantics n is
  exactly the number of vertices after the batch. Without set semantics it also counts a vertex that
  the batch names only in a self-loop that is dropped, so such a batch can be refused although the
  graph would stay small enough. The limit of 64 counts n in the same way.

Scratch memory of an update. The lean engine never needs less than the fused engine: the first row
is what both hold, the others come on top of it. None of them grows with the number of cycles or
paths; a *pair* is a changed edge and one of its first hops:

| Needed for | Memory |
|---|---|
| every update, with both engines | 8 bytes per changed edge. With set semantics (`cycle_enum_compatible`) also 4 bytes per edge for the marks of the deleted edges in G_t, 4 bytes per edge for the numbers of the inserted edges in G_{t+1}, which the commit writes, and 12 bytes per vertex for the commit (16 with 64-bit offsets). Without set semantics 4 bytes per edge for the marks |
| bound 4 | 16 bytes per pair, for at most 4 Mi pairs at a time |
| a scan | 2 bits per vertex, 20 bytes per in-neighbour that it collects (room for 256 Ki of them, 5 MB, from the first scan on), 8 bytes per changed edge, 1 byte per 64 edges of the graph (rows of more than 1,024 entries are scanned in pieces, and this is the room for the list of them), and what the sort needs |
| bound 5 | 32 bytes per pair, for about 4 Mi pairs at a time (the pairs of one change are not divided), 40 bytes per changed edge (64 if the tables are divided), 4 bytes per edge and one offset per vertex for the in-neighbour lists, 1 byte per 64 edges as for a scan, 8 bytes per slot of the hash tables, at most 16 Mi slots |

An array that has to grow takes up to half as much again, so that the next update does not grow it
once more: the in-neighbours of a scan then take up to 30 bytes each. On Pokec (Section 5) the first
row is 265 MB, the whole scratch memory of the fused engine and of a lean update with a bound of 3
that walks. With a bound of 5 and 10,000 changes the lean engine holds 567 MB: the in-neighbour
lists take 140 MB of the difference and the hash tables 134 MB.

## 5. Complexity and performance notes

Exact counting is exponential in the length bound: `compute()` explores, from every root, the
simple paths of length < k over vertices above the root; `update()` explores the paths of length
< k through each change edge, on G_t for the deletions and on G_{t+1} for the insertions.

**Without a bound** (`max_length = -1`, the default) the backends differ:

| Search | Algorithm | Time |
|---|---|---|
| `compute()`, sequential | Johnson's algorithm with blocked lists (the original's `JohnsonSearch`) | O((n + m)(c + 1)) for c cycles |
| `compute()`, openmp | the original's OpenMP counter: a path search per root, no blocked lists | grows with the number of simple paths over vertices above each root: exponential even on a graph with few or no cycles (a layered DAG of 28 layers of two vertices, no cycle at all: about 1 s, doubling per layer) |
| `update()`, every backend | a path search through each change edge (the original's `count_cycles_through_edge`) | grows with the number of simple paths from the change edge's head, exponential in the same way |

For an unbounded count of a large sparse graph use the sequential backend, or set a bound. Every
search keeps its path on an explicit stack (the original recurses once per path vertex and
overflows the thread's stack at a path of about 70,000 to 200,000 vertices); a long path costs
memory (24 bytes per level), never the stack. The length bound is clamped to max(n, 2) before
anything is sized.

The timed regions are defined in `parity/timed_regions/cycle_count.toml`:

| Region | dynG | Original | Gate |
|---|---|---|---|
| `static_end_to_end` | process wall time of `dyng-compat-cycle-enum --task count` | process wall time of `cycle-enum --task count` (its RESULTS.md "OpenMP (56 threads), end to end"; the CLI has no CPU count timer) | <= 1.05x |
| `static_count` | stage `cycle_count.compute` | – | reported |
| `update` | `update_ms` = stage `cycle_count.update` (`cycle_count::update()`) | `update_seconds` (around `update_histogram`) | <= 1.05x (>= 10 ms) |
| `update_end_to_end` | process wall time of `--task update` | process wall time | <= 1.10x |

Measured in M2a (`parity/results/M2a.md`: OpenMP, 56 threads, the libgomp defaults on both
sides, the unpatched original, exclusive lock, medians of 11 A/B rounds; COLLAB 5), on the Xeon
Gold 6258R, port `0679ed1` (after the review fixes):

| Case | Region | CycleEnumeration-GPU (ms) | dynG (ms) | Ratio |
|---|---|---:|---:|---:|
| DD k = 3 | static end to end | 256.7 | 238.7 | 0.930 |
| DD k = 4 | static end to end | 251.2 | 229.6 | 0.914 |
| DD k = 5 | static end to end | 293.3 | 262.9 | 0.896 |
| DD k = 6 | static end to end | 514.5 | 373.1 | 0.725 |
| DD k = 7 | static end to end | 1,488.7 | 892.7 | 0.600 |
| GitHub k = 3 | static end to end | 719.2 | 562.4 | 0.782 |
| GitHub k = 4 | static end to end | 2,806.5 | 1,472.0 | 0.525 |
| Twitch k = 3 | static end to end | 1,812.5 | 1,537.2 | 0.848 |
| Twitch k = 4 | static end to end | 3,608.7 | 2,474.1 | 0.686 |
| COLLAB k = 3 | static end to end | 44,565.1 | 12,961.1 | 0.291 |
| DD 25K+25K, k = 4 | update | 26.1 | 16.9 | 0.646 |
| GitHub 25K+25K, k = 4 | update | 294.3 | 130.7 | 0.444 |
| Twitch 25K+25K, k = 4 | update | 157.8 | 76.1 | 0.483 |
| DD 25K+25K, k = 4 | update end to end | 368.1 | 308.5 | 0.838 |
| GitHub 25K+25K, k = 4 | update end to end | 3,283.7 | 1,769.2 | 0.539 |
| Twitch 25K+25K, k = 4 | update end to end | 4,576.7 | 3,329.1 | 0.727 |

Every gate is met, with no contaminated measurement (the harness records the foreign CPU load of
every run). Where the gains come from is measured separately (`parity/results/M2a.md`
Section 3.4, with copies of the original that differ in one change each):

- the straight-ported search is already faster than the original's with the same dense
  histogram (count 0.70-0.94): it scans 4-byte column ids, the original 24-byte adjacency entries;
- the dense per-thread histogram instead of a `std::map` increment per cycle saves about a fifth
  of the original's count at k = 4 and nothing measurable at k = 3;
- the explicit-stack searches of the review fixes scan a row in a tight loop (count 0.76-0.82 of
  the recursive port on the large cases), and the update adds each cycle to the thread's counters
  and looks ownership up in a flat table (update 0.48-0.69 of the port before the fixes).

Where the time goes in the update (DD 25K+25K, ms): normalize 2.5, count_minus 3.6, commit 6.3,
identify_affected 0.3, count_plus 3.7.

**CUDA.** The regions are those of `[reference.cycle_enum_cuda]` in the same file: the static
`kernel_ms` (CUDA events around building the work items and counting: the original's
`--report-timing` and dynG's stage `cycle_count.count`), `memcpy_ms` and `total_ms` (reported),
the update's `update_seconds` / `update_ms` (host clock around the update, as the original), and
both end-to-end times. Each is read in two scopes (`dyng-compat-cycle-enum --scope`): *original*
(the graph uploaded inside the timed call, as the original does per call) and *resident* (the
graph on the device before the call, dynG's model). The gate (the table above) is read at locked
GPU clocks (ADR 0018, `parity/cycle_count_perf.py run --backend cuda`).

Measured after the M2b review (`parity/results/M2b.md` section 8: RTX A5000, GPU clocks locked at
1695 MHz for both programs, the unpatched original, medians of 21 alternating rounds; the static
kernels at `297ece6`, the updates at `b38de7e`; the COLLAB update at the 1170 MHz lock, 11 rounds,
because the GPU cannot hold the higher clock through its 6.5 s prior, as ADR 0021 (accepted
2026-09-29) provides):

| Case | Region | CycleEnumeration-GPU (ms) | dynG, original scope (ms) | ratio | dynG, resident scope (ms) | ratio |
|---|---|---:|---:|---:|---:|---:|
| DD k = 4 | static kernel | 1.402 | 0.955 | 0.682 | 0.944 | 0.674 |
| GitHub k = 4 | static kernel | 58.302 | 58.198 | 0.998 | 58.191 | 0.998 |
| Twitch k = 4 | static kernel | 39.283 | 38.838 | 0.989 | 38.626 | 0.983 |
| COLLAB k = 3 | static kernel | 52.455 | 52.135 | 0.994 | 52.317 | 0.997 |
| DD 25K+25K, k = 4 | update | 5.579 | 3.801 | 0.681 | 3.438 | 0.616 |
| DD 50K+50K, k = 4 | update | 7.126 | 5.955 | 0.836 | 5.471 | 0.768 |
| DD 100K+100K, k = 4 | update | 10.781 | 10.027 | 0.930 | 9.476 | 0.879 |
| GitHub 25K+25K, k = 4 | update | 14.810 | 12.101 | 0.817 | 9.470 | 0.639 |
| Twitch 25K+25K, k = 4 | update | 24.820 | 20.833 | 0.839 | 9.593 | 0.386 |
| COLLAB 25K+25K, k = 4 | update (base lock) | 218.24 | 215.95 | 0.989 | 206.27 | 0.945 |

The resident scope across batches: four chained updates on the same graph and result (batches of
seeds 1-4, generated before the first; `dyng-compat-cycle-enum --chain 4`), each against the
original's per-call update. Every update after the first reads a state that a device apply
produced; Step 0 tests its changes against the device copy, so nothing is downloaded:

| Case | Original, per call (ms) | dynG steady state: median of updates 2-4 (ms) | ratio | dynG slowest update of the chain (ms) | ratio |
|---|---:|---:|---:|---:|---:|
| DD 25K+25K | 5.579 | 1.822 | 0.327 | 3.421 | 0.613 |
| DD 50K+50K | 7.126 | 3.261 | 0.458 | 5.561 | 0.780 |
| DD 100K+100K | 10.781 | 6.214 | 0.576 | 9.540 | 0.885 |
| GitHub 25K+25K | 14.810 | 5.699 | 0.385 | 9.023 | 0.609 |
| Twitch 25K+25K | 24.820 | 5.614 | 0.226 | 9.119 | 0.367 |
| COLLAB 25K+25K (base lock) | 218.24 | 211.98 | 0.971 | 217.91 | 0.998 |

The slowest update of a chain is its first (the host copy is current then and Step 0 reads it).
Before the review, the resident column above was the first update only, and every later update
of a chain downloaded G_t (on Twitch about 10-12 ms per update, and a 26 ms spike when the graph
outgrew its host arrays), which the table did not show.

Every gate read at the 1695 MHz lock is met in both scopes (<= 1.05x, <= 1.10x below 10 ms); the
COLLAB update is within the same bounds at the 1170 MHz lock, which counts as its gate reading only
once ADR 0021 is accepted. End to end 0.90-0.99x. The update regions are host clocks on both
sides (the original's region runs its Step 0 and its histogram delta on the host and has no device timer); for the cases under 10 ms dynG's CUDA-event
time of the update is recorded next to them and reads 0.1-0.2 ms above its host clock, so the host
clock hides no device time. The static kernels of 38 ms and more are the original's own kernels
and run at the same speed; DD's short kernel is faster because the original allocates its item
arrays with `cudaMalloc` inside the timed region, which dynG leases from its workspace pool. The
updates run the original's kernels too; in the original scope the difference is on the host and
in allocation (dynG's Step 0 sorts with a bucket sort, 0.7x of the original's `std::sort` on the
generator's sorted batches and 0.3x on shuffled ones, and its scratch is leased instead of
allocated per call), and in the resident scope G_t is not uploaded again (on Twitch the upload is
about 11 ms of dynG's 20.8 ms original-scope update). All 33 kernels have the original's registers,
stack and 100 % theoretical occupancy (`parity/cycle_count_perf.py kernels`), and the peak device
memory of every case equals the original's (`parity/cycle_count_perf.py memory`).

At default clocks (recorded, not gated, ADR 0018; 11 rounds; the static kernels at `94523c5`,
`parity/results/M2b.md` section 4.7, the updates after the review, section 8) the readings are the
same within a few percent:

| Case | Region | CycleEnumeration-GPU (ms) | dynG, original scope (ms) | ratio | dynG, resident scope (ms) | ratio |
|---|---|---:|---:|---:|---:|---:|
| DD k = 4 | static kernel | 1.392 | 0.975 | 0.701 | 0.959 | 0.689 |
| GitHub k = 4 | static kernel | 59.476 | 57.634 | 0.969 | 57.782 | 0.972 |
| Twitch k = 4 | static kernel | 38.681 | 38.376 | 0.992 | 38.010 | 0.983 |
| COLLAB k = 3 | static kernel | 51.306 | 51.644 | 1.007 | 51.539 | 1.005 |
| DD 25K+25K, k = 4 | update | 5.497 | 3.790 | 0.690 | 3.401 | 0.619 |
| DD 50K+50K, k = 4 | update | 6.922 | 5.883 | 0.850 | 5.488 | 0.793 |
| DD 100K+100K, k = 4 | update | 10.587 | 9.985 | 0.943 | 9.477 | 0.895 |
| GitHub 25K+25K, k = 4 | update | 14.821 | 12.050 | 0.813 | 9.420 | 0.636 |
| Twitch 25K+25K, k = 4 | update | 25.050 | 20.617 | 0.823 | 9.494 | 0.379 |
| COLLAB 25K+25K, k = 4 | update | 200.17 | 197.80 | 0.988 | 186.97 | 0.934 |

One reported region reads above the gate's bound: DD's static `total_ms` in the original scope
(upload, count and copy-back; 1.10x, not gated) includes the first allocation of the workspace's
pinned scalar buffer (about 0.85 ms), which later calls through the same resources do not pay.

The update is not always much faster than a recompute: with the original's fast static kernels,
its own measurements give update-vs-recompute ratios of 1.2x on DD, 5.2x on GitHub, 4.2x on
Twitch and 34x on COLLAB (CUDA, 25K+25K, k = 4). Speedups reported against the paper's slower
kernels do not carry over.

**The lean engine** (cuda). The work of an update beyond Step 0, the commit and the marks, with
d+(v) and d-(v) the out- and in-degree of v, m the edges of the graph, and sums over the changed
edges s -> t of a phase:

| Bound | Way | Steps |
|---|---|---|
| 3 | walk | Σ d+(t) lookups of s in a row |
| 3 | scan | m, then Σ min(d+(t), d-(s)) lookups |
| 4 | walk | Σ d+(t) + Σ over a in N+(t) of d+(a), lookups of s in a row |
| 4 | scan | m, then Σ over a in N+(t) of min(d+(a), d-(s)) lookups |
| 5 | in-rows | 2 m per phase for the in-neighbour lists, then Σ over a in N+(t) of d+(a) and Σ over b in N-(s) of d-(b), the half paths that fill or read the tables, and the lookups of lengths 3 and 4 |

A lookup is a binary search in a sorted row. The length 5 therefore costs two hops from both ends of
a changed edge instead of three hops from one end.

*The rule for bounds 3 and 4.* Before the commit the engine adds up W, the hops of all walks: Σ
d+(t) for bound 3, and Σ d+(t) + Σ over a in N+(t) of d+(a) for bound 4, over the deleted and the
inserted edges and with the degrees of G_t. It walks if W < m / 25 + 200,000 and scans otherwise. So
small batches walk, and the cost of the scan does not grow with the batch. The two constants come
from an earlier implementation and were kept. Over 55 batches on 8 graphs (the machine of the tables
below, commit `65ed0fad`, medians of 10) an update with the rule took on average 5.7 % longer than
one that is told the better way, and at worst 36 % longer (GitHub, bound 3, 30,000 changes: 2.71 ms
instead of 1.99 ms). Adding up W alone takes about 1.3 %. Where the rule is wrong, it mostly scans
although the walks would have been faster. The later readings below agree (53 batches: on average
6.7 % longer, at worst 31 %). The wrong way can cost the whole advantage: on Twitch with a bound of
4 and 10,000 changes, W is 1.7 million, the engine scans and takes 3.56 ms, the walks would take
2.73 ms, and the fused engine takes 2.91 ms. No limit on W alone is right for every graph: on Twitch
the walks still win at W = 17 million, on Pokec the scan wins at 3.2 million.

*Which engine is faster?* The lean engine gains where many paths leave a changed edge, because the
fused engine visits each of them. Where few do, both engines spend most of the time in Step 0 and
the commit, which they share, and the lean engine has work on top: the sum W, a scan, or, with a
bound of 5, two passes over the whole graph. The table gives the time of a whole `update()` with
`fused` divided by the time with `lean`, for batches of 2 to 100,000 changes. **Below 1 the fused
engine is faster.**

| Bound | Graph | 2 | 10 | 100 | 1,000 | 10,000 | 100,000 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 3 | Pokec | – | 0.98 | 0.97 | 0.97 | 1.05 | 1.24 |
| 3 | web-Google | – | 0.95 | 0.93 | 0.92 | 0.96 | 0.90 |
| 3 | GitHub | – | 1.00 | 0.95 | 0.91 | 1.02 | 0.78 |
| 3 | Twitch | – | 1.02 | 0.98 | 0.98 | 0.98 | 0.83 |
| 3 | DD | – | 0.97 | 0.85 | 0.86 | 0.90 | 0.87 |
| 4 | Pokec | – | 1.44 | 8.93 | 10.06 | 11.88 | 22.03 |
| 4 | web-Google | – | 1.16 | 1.74 | 2.15 | 1.61 | 2.37 |
| 4 | GitHub | – | 1.28 | 1.60 | 1.39 | 1.59 | 1.48 |
| 4 | Twitch | – | 1.02 | 0.98 | 0.99 | 0.82 | 1.23 |
| 4 | DD | – | 0.86 | 0.75 | 0.76 | 0.71 | 0.88 |
| 5 | Pokec | 1.32 | 2.83 | 35.05 | 67.41 | 97.38 | 134.10 |
| 5 | web-Google | 0.21 | 0.90 | 1.83 | 2.48 | 3.65 | 10.18 |
| 5 | GitHub | 0.53 | 1.24 | 2.64 | 4.19 | 9.67 | 7.88 |
| 5 | Twitch | 0.32 | 0.38 | 0.45 | 0.53 | 1.03 | 4.73 |
| 5 | DD | 0.42 | 0.49 | 0.53 | 0.62 | 0.74 | 1.23 |

- **Bound 3:** the lean engine is mostly slower, by up to 28 % (GitHub, 100,000 changes: 4.78 ms
  against 3.74 ms). The paths of the fused engine have one hop beyond the changed edge there, so
  there is little to save. It was faster by more than 5 % in one case only, on Pokec with 100,000
  changes.
- **Bound 4:** it is up to 22 times as fast on Pokec, and 1.2 to 2.4 times on web-Google and GitHub.
  On Twitch the two are within 2 % for small batches, and with 10,000 or more changes either can
  win. On DD, where a change has the fewest paths, it is slower at every size, by up to 41 % (0.92
  ms against 0.65 ms).
- **Bound 5:** each update makes the in-neighbour lists of the whole graph twice, whatever the size
  of the batch. So even 2 changes take 23.5 ms on Pokec, 6.8 ms on Twitch, 3.4 ms on web-Google, 2.6
  ms on GitHub and 0.8 ms on DD, and the fused engine is up to 4.8 times as fast there (web-Google:
  0.70 ms against 3.37 ms). The lean engine was the faster one from 2 changes on Pokec, 10 on
  GitHub, 100 on web-Google, 10,000 on Twitch and 100,000 on DD. With so few changes the time of the
  fused engine depends on which edges they are. For large batches the gain is the greatest of all
  bounds.

So keep the fused engine for a bound of 3, for small batches with a bound of 5, and where few paths
leave a vertex, as on DD and Twitch. Take the lean engine for bounds 4 and 5 on graphs with vertices
of high degree. If in doubt, time both on your own batches: `set_options()` changes the engine
between two updates.

*Conditions.* One `update()` on a graph that is resident on the GPU. Half of the changes delete
random edges, the other half insert random edges that were held out of the graph; one batch per
size. Host clock around the call, medians of 20 runs after a warm-up (5 where a run with `fused`
takes more than 0.1 s, one where it takes more than 4 s); the batch is undone after each run. The
numbers of removed and added cycles were equal in all cases. NVIDIA RTX A5000 with driver 590.48.01
at its default clocks, commit `c7460701`. DD, GitHub and Twitch are collections of many small
graphs, read as one graph each.

The graph of the social network Pokec (1.6 million vertices, 30.6 million edges) in detail. The
scratch memory is what the engine holds beside the graph (129 MB) after the update, in the workspace
pool, until `resources::release_workspaces()` (1 MB = 10^6 bytes):

| Bound | Changes | Cycles removed / added | `fused` (ms) | `lean` (ms) | Way taken | `lean`, walk (ms) | `lean`, scan (ms) | Scratch, `fused` (MB) | Scratch, `lean` (MB) |
|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 3 | 10 | 12 / 9 | 1.45 | 1.48 | walk | 1.44 | 2.01 | 265 | 265 |
| 3 | 100 | 161 / 152 | 1.45 | 1.50 | walk | 1.49 | 2.10 | 265 | 265 |
| 3 | 1,000 | 1,553 / 1,437 | 1.51 | 1.55 | walk | 1.55 | 2.17 | 265 | 265 |
| 3 | 10,000 | 15,844 / 15,744 | 3.15 | 3.00 | walk | 3.00 | 3.64 | 265 | 265 |
| 3 | 100,000 | 154,915 / 157,463 | 8.89 | 7.19 | scan | 8.96 | 7.24 | 266 | 410 |
| 4 | 10 | 290 / 168 | 2.25 | 1.56 | walk | 1.53 | 2.09 | 265 | 265 |
| 4 | 100 | 3,065 / 2,608 | 15.15 | 1.70 | walk | 1.67 | 2.19 | 265 | 265 |
| 4 | 1,000 | 31,601 / 26,820 | 23.61 | 2.35 | scan | 3.79 | 2.31 | 265 | 272 |
| 4 | 10,000 | 324,673 / 337,770 | 55.34 | 4.66 | scan | 27.05 | 4.66 | 265 | 290 |
| 4 | 100,000 | 3,287,807 / 3,480,032 | 377 | 17.13 | scan | 239 | 17.02 | 266 | 478 |
| 5 | 2 | 7,445 / 15 | 31.12 | 23.53 | in-rows | – | – | 265 | 405 |
| 5 | 10 | 8,683 / 4,226 | 66.82 | 23.62 | in-rows | – | – | 265 | 406 |
| 5 | 100 | 79,307 / 67,297 | 832 | 23.74 | in-rows | – | – | 265 | 407 |
| 5 | 1,000 | 1,048,847 / 847,268 | 1,665 | 24.70 | in-rows | – | – | 265 | 427 |
| 5 | 10,000 | 10,728,852 / 10,934,420 | 4,009 | 41.17 | in-rows | – | – | 265 | 567 |
| 5 | 100,000 | 106,426,186 / 109,487,355 | 25,662 | 191 | in-rows | – | – | 266 | 677 |

The update contains Step 0 and the commit. The scratch memory on every graph, `fused` / `lean` in
MB:

| Graph | Graph itself (MB) | Bound 3, 100,000 changes | Bound 4, 100,000 changes | Bound 5, 10 changes | Bound 5, 100,000 changes |
|---|---:|---:|---:|---:|---:|
| Pokec | 129 | 266 / 410 | 266 / 478 | 265 / 406 | 266 / 677 |
| web-Google | 24 | 53 / 87 | 53 / 100 | 51 / 79 | 53 / 210 |
| GitHub | 30 | 67 / 136 | 67 / 187 | 65 / 99 | 67 / 373 |
| Twitch | 103 | 223 / 267 | 223 / 284 | 221 / 338 | 223 / 532 |
| DD | 8 | 19 / 36 | 19 / 43 | 18 / 27 | 19 / 81 |

The lean engine never held less than the fused engine. It holds the same where it walks, and most
where it collects or tabulates much: 5.6 times as much on GitHub with a bound of 5 and 100,000
changes. A batch of 1,000,000 changes on Pokec takes 278 MB with the fused engine; with the lean
engine, which scans, it takes 1,130 MB for a bound of 3 and 1,197 MB for a bound of 4. The peak of
all device memory that dynG had allocated during an update was higher than the scratch memory by the
same amount with both engines, on Pokec by about 380 MB: with a bound of 5 it was 645 MB for the
fused engine and 786 to 1,057 MB for the lean engine.

The parts of an update with a bound of 5. The same machine and clocks, commit `65ed0fad`, whose lean
kernels have the same machine code; on sx-mathoverflow the batch deletes the oldest edges and
inserts the newest. The two columns of parts are read in further runs that wait for the GPU at the
end of each part:

| Graph | Edges | Changes | In-neighbour lists (ms) | Counting (ms) | Update (ms) | Scratch memory (MB) | Graph (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| web-Google | 5,100,039 | 10,000 | 2.67 | 0.73 | 4.17 | 92 | 24 |
| web-Google | 5,055,039 | 100,000 | 2.64 | 5.64 | 11.20 | 210 | 24 |
| Pokec | 30,617,564 | 10,000 | 21.94 | 16.44 | 41.06 | 567 | 129 |
| sx-mathoverflow | 222,991 | 10,000 | 0.34 | 25.15 | 26.19 | 218 | 1 |

`parity/cycle_count_perf.py run --backend cuda --cuda-engine lean` measures the engine on the cases
of the tables further above.

## 6. Limitations

- Exact counting is exponential in the length bound. Without a bound the OpenMP `compute()` and
  every `update()` enumerate simple **paths**, not only cycles (Section 5): their time can be
  exponential on graphs with few or no cycles, where the sequential `compute()` (Johnson) is
  linear per cycle.
- The CUDA backend counts cycles of at most 64 vertices: the effective bound max(min(k, n), 2)
  must be <= 64 (`invalid_argument_error` otherwise). Without a bound (the default options) it
  therefore works only on graphs of at most 64 vertices; set `max_length`. As in the original, a
  graph without edges counts (the zero histogram) before the bound is checked; `update()` checks
  it on every batch.
- The lean engine (cuda, `cuda_engine = engine::lean`) counts cycles of at most 5 vertices: with a
  larger effective bound `compute()` and `update()` throw `not_supported_error`, which names the
  limit and the fused engine. Without a bound it therefore works only on graphs of at most 5
  vertices. As for the limit of 64, `compute()` on a graph without edges returns the zero histogram
  before the bound is checked, and `update()` checks it on every batch.
- The lean engine is not faster in every case. With a bound of 3 it is mostly slower, with a bound
  of 5 its time does not shrink with the batch, so it can lose on small ones, and the rule that
  chooses between walks and a scan is sometimes wrong. It never needs less scratch memory than the
  fused engine (Sections 4 and 5). `automatic` does not choose between the two: it means the fused
  engine.
- On cuda the per-length sums on the device wrap at 2^64, as the original's do (only the host-side
  merge of an update's two phases throws `capacity_error`), and a normalized batch of 0x7f7f7f7f
  or more deletions or insertions exceeds the 32-bit change ids (`capacity_error`, nothing changed).
- On cuda the sort of Step 0 runs on the host, as the original's (only the membership test of the
  changes in G_t runs on the device); a fully device Step 0 is future work.
- The vertex type is `int32_t` (the ownership table keys two 32-bit ids); offsets may be 32 or 64
  bits.
- Graphs with parallel edges or unsorted rows are rejected (`invalid_argument_error`).
- No time-window or temporal modes yet (0.5), no Read-Tarjan or brute-force method. The original's CUDA time-window and temporal kernels are not ported (0.5), nor
  its environment tuning (`CYCLE_ENUM_CUDA_BLOCK_SIZE`, `CYCLE_ENUM_CUDA_BLOCKS_PER_SM`: the
  defaults, 128 threads and the occupancy limit, are fixed).
- No approximate (kappa-truncated) mode (Section 7).

## 7. Differences from the paper

The paper is TruCy / DynTruCy (A. Khanda, S. M. Shovan, A. Satpathy, S. K. Das: "TruCy:
GPU-Accelerated Cycle Enumeration for Large-Scale Static and Dynamic Networks", **submitted** to
IEEE Transactions on Computers, 2026). The code it was evaluated with is CycleEnumeration-GPU at
tag `baseline-2026-09` (`da2067d`); dynG ports the corrected version `0a976ad`.

**Exact k-bounded enumeration, not the kappa-truncated TruCy.** The paper's TruCy is an
approximate search: a truncated Johnson search with a blocked array of bounded size kappa, ranks
on the truncated blocked path (`rbpath`), iterative unblocking, zero in/out-degree pruning with
relabeling, and roots in decreasing out-degree order. When the blocked array is full, the search
from that root stops, so TruCy can miss cycles (the paper's Figs. 5, 7 and 8). That design is not
in CycleEnumeration-GPU (before or after its fixes) and **not in dynG**. Consequently:

- dynG's counts equal the exact ("optimal") counts the paper compares TruCy against, not TruCy's
  kappa-dependent counts;
- dynG's timings are for exact enumeration and are not directly comparable with kappa-bounded
  TruCy runs;
- the paper's kappa experiments (Figs. 7 and 8) cannot be reproduced with dynG. A future,
  explicitly approximate mode is possible, but no release plans it yet.

The update is the paper's DynTruCy scheme: the cycles through the deleted edges are subtracted on
G_t, those through the inserted edges added on G_{t+1}, each attributed to its smallest-id change
edge. dynG counts simple cycles only (the time-window and temporal modes of the original follow
in 0.5).

### Paper vs fixed code

The fixes between the paper's snapshot (`baseline-2026-09`) and `0a976ad`, with the labels of the
original's `CHANGES.md`, and what dynG takes from each:

| Item | Paper's code (`baseline-2026-09`) | Fixed code (`0a976ad`) | dynG |
|---|---|---|---|
| C1 Matrix Market input | symmetric files read in one direction only: lower-triangle storage became a DAG, 0 cycles | `symmetric`, `skew-symmetric`, `hermitian` add both directions; `array` and unknown banners rejected | ported (`io::read_edge_list`; fixture tests for every symmetry) |
| C4 invalid update batches | deleting a missing edge, inserting an existing edge or a self-loop gave wrong histograms; an insertion with an id >= V was dropped on the CPU (out of bounds on the GPU) | `prepare_batch` gives batches set semantics; `apply_batch` grows the graph | ported (`batch_semantics::set()`, Step 0 on G_t); 80 random arbitrary batches and the edge-set recount in CI |
| C6 CPU baselines | the bounded sequential Johnson reset O(V) state per root (O(V^2)); the OpenMP counter allocated a V-byte array per root; the update's prior and recompute always used the sequential Johnson (DD k = 3: 127 s) | bounded search without the reset, unbounded searches reset only touched vertices; per-thread buffers; the recompute uses the update's backend (DD k = 3: 2.5 s) | ported (per-thread marks leased from the workspace, sized by their own thread) |
| H1 parser | single-threaded `istringstream`, `std::set` / `std::map` interning | parallel `from_chars` parser, counting-sort CSR/CSC | ported (`io::read_edge_list`; identical vertex order and CSR) |
| H3 batch application | every touched row rescanned the whole insertion list (335 ms of DD's timed update) | O(E + B log B): both lists sorted once, one merge per touched row | ported (`graph::apply` under `set()`, byte-equal CSR; assembled in parallel blocks) |
| C9 tests | GPU tests could not fail (no device test of the default kernel, tiny graphs, a buggy oracle) | subset-DP oracles, randomized parity suites; two recorded mutations (5-cycles counted twice, weakened ownership) each fail the suite | ported (`dyng::testing` oracles; CTests `cycle_count.mutation.*` require both mutations to fail and a control copy to pass) |
| C10 build | no build type (`-O0`), CUDA architecture default never applied | Release default, sm_86 | dynG's presets; the reference is built Release as its RESULTS.md |
| K1, K2 static CUDA kernels | full-row scans, global-memory paths, one atomic per cycle; roots as work items | exact pruned DFS with a `lower_bound` closure; edge and two-hop prefix work items (3.7x to 714x faster kernels) | ported (M2b: `static_cuda.cu`, `dfs.cuh`; every scheduler and kind of work item, checked against the original's CUDA backend on the fixtures) |
| K3, C5, C7 CUDA update | a V-byte visited array per change (36 GB on GitHub: out of memory), host rebuild of G_{t+1}, context creation inside `update_seconds` | path membership, resident G_t with G_{t+1} built on the device, an `owner[]` array | ported (M2b: `cuda.cu`, `graph/apply_set_device.cu`); dynG also keeps G_{t+1} on the device for the next batch (ADR 0020) |
| C2, C3, time-window / temporal self-loops | bounded time-window Johnson undercounted; time-window Read-Tarjan wrong; self-loop start events | fixed | not ported (modes arrive in 0.5) |

Every fix keeps the counts exact. On valid inputs (the TUDataset graphs, valid batches) the
histograms of `0a976ad` are bit-identical to the paper's code on every dataset the original's
`CHANGES.md` measured, so dynG's parity against `0a976ad` is also parity with the counts the paper
used there; the counts differ only where the paper's code was wrong (C1, C4 and the time-window
modes).

## 8. Mapping from the original code

| CycleEnumeration-GPU@0a976ad | dynG |
|---|---|
| `sequential::count_simple_cycles_johnson` (`JohnsonSearch`) | `cycle_count::compute` on `resources::sequential()` (`static_sequential.cpp`) |
| `openmp::count_simple_cycles_johnson` (`count_root`) | `cycle_count::compute` on `resources::openmp(t)` (`static_openmp.cpp`) |
| `dynamic::update_static_histogram` (`accumulate_phase`) | `cycle_count::update` on `resources::sequential()` (`sequential.cpp`, `cycle_count.cpp`) |
| `dynamic::update_static_histogram_openmp` (`accumulate_phase_parallel`) | `cycle_count::update` on `resources::openmp(t)` (`openmp.cpp`) |
| `dynamic::count_cycles_through_edge`, `ChangedEdgeIndex` | `detail::count_cycles_through_edge`, `detail::changed_edge_index` (`cycles_through_edge.hpp`, `problem.hpp`) |
| `dynamic::apply_histogram_delta` | the finalize hook (`cycle_count.cpp`) |
| `dynamic::prepare_batch`, `apply_batch`, `DirectedGraph` | `detail::compute_structural_change` (Step 0 on G_t), `graph::apply` under `graph_properties::cycle_enum_compatible()` |
| `CycleHistogram` (a map), `to_csv` | `cycle_count::result` (a dense array), `io::write_histogram_csv` |
| `CycleEnumerationOptions` (`max_cycle_length`, `algorithm`, `mode`) | `cycle_count::options` (`max_length`, `method`, `mode`) |
| `cuda::extend_prefix`, `find_edge`, `dispatch_capacity`, `ThreadHistogram`, `CsrView` | `detail::extend_prefix`, `find_edge`, `dispatch_capacity`, `thread_histogram` (`dfs.cuh`), `detail::device_csr` (`util/device_csr.cuh`); the host port `detail::cycle_count_extend_prefix` (`dfs.hpp`) |
| `cuda::count_simple_cycles_johnson[_work_queue]` (`count_roots_kernel`, `count_roots_queue_kernel`, `forward_rows_kernel`, `fill_edge_items_kernel`, `target_degree_kernel`, `count_edge_items_kernel`, `count_two_hop_items_kernel`), `CudaWorkItems`, `resolve_work_items`, `plan_work_queue_launch` | `cycle_count::compute` on `resources::cuda()` (`static_cuda.cu`, same kernel names), `cycle_count::cuda_work_items`, `detail::resolve_work_items`, `detail::plan_work_queue_launch` (`work_queue.hpp`) |
| `dynamic::update_static_histogram_cuda`, `count_update_cycles_device` (`mark_owners_kernel`, `item_counts_kernel`, `count_owned_cycles_kernel`) | `cycle_count::update` on `resources::cuda()` (`cuda.cu`, same kernel names) |
| `change_rows_kernel`, `next_degree_kernel`, `build_next_rows_kernel` (G_{t+1} on the device) | `detail::apply_set_batch_device` (`graph/apply_set_device.cu`), the commit of a resident graph |
| `kMaxDeviceCycleLength` | `detail::cycle_count_max_device_length` (64) |
| `engine::count_histogram`, `engine::update_histogram` | `cycle_count::compute`, `cycle_count::update` |
| none: the lean engine is dynG's own. From the original it has the ownership rule (`count_owned_cycles_kernel`) and the marks (`mark_owners_kernel`) | `cycle_count::update` with `engine::lean` on `resources::cuda()`: `join.cuh` (what is counted for one changed edge), `lean_engine.cu` (the kernels and how the work is divided), `lean_engine.hpp` (its limit, the rule, its workspace); the rows are read through `util/row_access.cuh` |
| `cycle-enum` (CLI) | the commands `dyng cycle_count compute` (`--task count`) and `dyng cycle_count update` (`--task update`), with the flag table of {doc}`../api/cli`; for parity runs, the drop-in clone `dyng-compat-cycle-enum` (`tools/compat/cycle_enum`) |
| `generate_batch`, `read_graph_view` | `generators::legacy::cycle_enum_batch` (the command `dyng generate cycle_enum_batch`), `io::read_edge_list` |
| `tests/support/cycle_oracles.hpp`, `count_simple_cycles_bruteforce` | `testing::oracle_simple_cycles`, `testing::brute_force_simple_cycles`, `testing::edge_set_after_batch` |

## 9. How to cite

`dyng::citation("cycle_count")` returns the BibTeX entry `trucy2026` (docs/references.bib; the
paper is submitted, the entry is updated when it is accepted). Please also cite dynG itself
(`CITATION.cff`).
