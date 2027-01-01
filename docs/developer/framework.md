# The framework: the update template in code

**Status:** internal-stable from 0.1 (PLAN Section 4.5). The headers live in `cpp/src/framework/`
and are not installed; they change only with a note in the CHANGELOG and this page. This page is
the guide for writing an algorithm on the framework. The "how to add an algorithm" guide (PLAN
9.4) starts from here.

Every dynamic algorithm in dynG follows one template, the one in Chapter 3 of the thesis plus
ten mechanisms that the corrected research codes leave implicit (PLAN 4.5.1). The framework
turns that template into code:

- a **problem** is a class with *hooks*, one per step of the template;
- an **enactor** calls the hooks in a fixed order, opens one profiler stage per hook, applies the
  convergence policy, checks the device error word and measures the budget;
- **composition** lets several problems share one commit of a batch (`dyng::update(res, g, batch,
  r1, r2, ...)`).

## The template card

```text
normalize → translate → prepare → [before_apply → (AG: count −)] → commit →
identify_affected → seed → { FP: loop until is_converged | AG: count + } → finalize
```

FP is `family::fixed_point` and AG is `family::aggregate_delta`. Everything left of `commit`
reads G_t, the graph before the batch. Everything right of it reads G_{t+1}, the graph after the
batch. `translate` is on the card but has no hook yet: no algorithm uses it (mosp did not need one in
0.2; see [Differences from PLAN 4.5](#differences-from-plan-45)).

## The files

| File | Contents |
|---|---|
| `framework/problem.hpp` | `family`, `not_provided`, `problem_base<derived_t, family>` (the CRTP base with no-op default hooks) |
| `framework/enactor.hpp` | `update_enactor<problem_t>` (update), `static_enactor<problem_t>` (compute), `hook_stages` / `stages_of<problem_t>()` (stage names) |
| `framework/views.hpp` | `old_view<container_t>` (G_t), `new_view<container_t>` (G_{t+1}); invariant I1 |
| `framework/context.hpp` | `context`: the resources, the algorithm name, the workspace pool, the device error word of one run |
| `framework/policies.hpp` | `convergence`, `on_limit`, `sign`, `ownership::min_member` |
| `framework/frontier.hpp` | `internal_frontier`, the `has_empty` trait |
| `framework/budgets.hpp` | `budget`, `budget_scope`, `check_budget`, `last_budget_report` (invariant I9) |
| `framework/conformance.hpp` | the compile-time checks (`static_assert`s with plain-English messages) |
| `framework/composition.hpp` | `requested_batch`, `applied_batch` (and the hypergraph's `hyper_requested_batch`, `hyper_applied_batch`), `problem_participant<problem_t>`, `make_participant`, `update_one`, `expect_current_result`, `stamp_result` |
| `framework/composition.cpp` | `run_update()`: Step 0 of set semantics once, every before-commit half, one commit, every after-commit half |
| `framework/parts.hpp`, `parts.cpp` | `part_group`, `part_array`: the parts of a run on several GPUs, their streams, memory pools, counters and reports (ADR 0131; see [Parts](#parts)) |
| `framework/part_access.cuh` | `remote_view`, `ghost_view`: how the kernels of a part reach what other parts own, checked or as a plain access |
| `framework/workspace.hpp`, `scratch_buffer.hpp` | the workspace pool of a `resources` handle (ADR 0015) |
| `core/budget_counters.hpp` | the per-thread allocation and host-synchronization counters behind I9 |
| `core/drain_on_exception.hpp` | `drain_on_exception`: a call that puts work on the device starts with it, so that an exception waits for the stream before it leaves the call (ADR 0133) |
| `operators/execution.hpp` | `DYNG_HD`, the atomics of functors, the host executors `sequential_exec` and `openmp_exec` (0.2; see [Writing hooks with operators](#writing-hooks-with-operators)) |
| `operators/cuda_execution.cuh` | `cuda_exec`, the CUDA executor (CUDA translation units only) |
| `util/row_access.cuh` | how a lean engine reads rows: `compact_rows`, `marked_compact_rows`, `row_lower_bound`, `row_find` (see [Rows of the lean engines](#rows-of-the-lean-engines)) |

Everything new lives in `dyng::detail::framework`. The M1b/M2 pieces keep their namespace
`dyng::detail`: the workspace pool, `scratch_buffer`, `update_participant` and `run_update`.
PLAN 4.2 names `snapshot.hpp` and `budget.hpp`; this extraction calls them `views.hpp` and
`budgets.hpp`.

## Families

- **`family::fixed_point`**: a value per element, and Step 2 iterates to a fixed point. Examples:
  `sssp`, later `mosp` (by composition), `hyper_sssp`, `label_propagation`. Required hook:
  `loop` (Tier A) or `enact_fused` (Tier B).
- **`family::aggregate_delta`**: one global aggregate.
  P_{t+1} = P_t − Σ contrib(G_t, owned by the deletions) + Σ contrib(G_{t+1}, owned by the
  insertions). Step 2 is one signed count per side under an ownership rule, with no iteration.
  Examples: `cycle_count`, later `triad_count`. Required: `ownership_type`, `count` on the old
  view (the subtraction, before the commit), and `count` on the new view (Tier A) or `enact_fused`
  (Tier B).

## Writing a problem

```cpp
class my_problem : public framework::problem_base<my_problem, framework::family::fixed_point> {
 public:
  static constexpr std::string_view name = "my_algo";  // stages "my_algo.<hook>"
  using container_type = graph<std::int32_t, std::int64_t, float>;
  using stats_type = my_algo::stats;                   // derives from update_stats
  // using frontier_type = ...;                        // optional (internal_frontier)
  // using ownership_type = framework::ownership::min_member;   // aggregate_delta only

  const void* target() const noexcept { return &result_; }
  void identify_affected(framework::context&, framework::new_view<container_type>,
                         const framework::applied_batch<std::int32_t>&,
                         framework::internal_frontier&);
  void loop(framework::context&, framework::new_view<container_type>,
            framework::internal_frontier& in, framework::internal_frontier& out);
  void finalize(framework::context&, my_algo::stats&);
};
```

A default hook of `problem_base` returns `not_provided`. The enactors test the return type of each
hook call at compile time. They neither call a hook that returns `not_provided` nor open its
stage, so the profile of an algorithm lists exactly the hooks it implements. A hook the problem
defines hides the default of the same name (ordinary C++ name hiding). This is why the base has
at most one overload per hook name: `compute_fused` is the static twin of `enact_fused`, and
`seed_static` the static twin of `seed`.

### Hooks

| Hook | Stage | When | Reads |
|---|---|---|---|
| `normalize(ctx, old, batch)` | `<algo>.normalize` | Step 0: the problem's own normalization (the framework's set normalization has already run; `batch.normalized`) | G_t |
| `prepare(ctx, old, batch)` | `<algo>.prepare` | Step 0: classify, summarize, check the batch | G_t |
| `before_apply(ctx, old, batch, f)` | `<algo>.before_apply` | Step 1a: read G_t before it changes | G_t |
| `count(ctx, old, f, sign::minus, o)` | `<algo>.count_minus` | Step 1a (AG): the subtraction | G_t |
| — commit — | `<algo>.commit` / `update.commit` | `run_update()`, once for every result | |
| `identify_affected(ctx, new, applied, f)` | `<algo>.identify_affected` | Step 1b: roots, invalidation, the affected frontier | G_{t+1} |
| `seed(ctx, new, f)` | `<algo>.seed` | Step 1b: initial values of new or invalidated elements | G_{t+1} |
| `loop(ctx, new, in, out)` | `<algo>.loop` (one stage for all of Step 2) | Step 2 (FP), until `is_converged` | G_{t+1} |
| `count(ctx, new, f, sign::plus, o)` | `<algo>.count_plus` | Step 2 (AG): the addition | G_{t+1} |
| `finalize(ctx, stats)` | `<algo>.finalize` | finish: combine, apply deltas, unpack, fill the stats | – |
| `enact_fused(ctx, new, applied, stats)` | `<algo>.enact_fused` | Tier B: replaces `identify_affected` … `finalize` | G_{t+1} |
| `enact_lean(ctx, new, applied, stats)` | `<algo>.enact_lean` | the lean engine: replaces `identify_affected` … `finalize` | G_{t+1} |

compute() runs the static enactor: `reset(ctx)` (`<algo>.reset`) → `seed_static(ctx, new, f)`
(`<algo>.seed`) → `loop` until converged (FP, `<algo>.loop`) or `count(ctx, new, f, sign::plus,
o)` (AG, `<algo>.count`) → `finalize` (`<algo>.finalize`). In Tier B it runs
`compute_fused(ctx, new, stats)` (`<algo>.enact_fused`) instead, and with the lean engine
`compute_lean(ctx, new, stats)` (`<algo>.enact_lean`).

**Policy hooks** (no stage):

- `is_converged(ctx, f, iteration)`. Default: `f.empty()` for a frontier with `empty()`. For an
  `internal_frontier` it returns "the loop hook has run once", so that call iterates to the fixed
  point inside the engine.
- `convergence_policy(ctx) -> convergence`. Default: no cap.
- `select_engine(ctx) -> engine`. Default: `engine::automatic`, which resolves to `fused` when
  the problem has a fused engine and `fused_available(ctx)` says it can run in this call, and to
  `operators` otherwise, never to `lean`. A problem with a lean hook must provide `select_engine`
  (a compile-time check), because nothing else can choose that engine. A value outside the
  enumeration is an `invalid_argument_error`.
- `fused_available(ctx) -> bool`. Whether the fused engine can run in this call, for example
  `ctx.on_cuda()` (and cooperative launch). Default: not provided, read as true. A problem with
  both a Tier A engine and a fused one must provide `fused_available` or `select_engine`
  (a compile-time check), because a fused engine is written for one backend.
- `algorithm_budget(ctx) -> budget`. Default: `budget::unchecked()`.
- `recompute(ctx, new, stats)`. Needed only for `on_limit::fallback_recompute` and `over_budget`.
- `over_budget(ctx) -> bool`. The problem's own work budget of an update (0.4, ADR 0092; H-SOSP's
  work budget in hyper_sssp's host engine is its first user). update() asks it after every `loop`
  call; true ends Step 2 like the cap under `on_limit::fallback_recompute` (the `recompute` hook in
  `<algo>.recompute`, `fallback_used = true`, no `finalize`), whatever the policy's `at_limit`. A
  problem whose budget action is an error throws `convergence_error` from it (after the commit:
  the result is poisoned). compute() never asks it. A problem with it must have `recompute` (a
  compile-time check). Default: not provided, no budget.

**Lifecycle members**. The enactor and the participant adapter use them; they have no stage, and
they are the "argument validation, version check, result bookkeeping" of `<algo>.cpp` (PLAN 4.8):

- `target()`: the result's address, so that a result passed twice is rejected. Required for
  `run_update()`.
- `begin_update(ctx, old, batch)`: validate the call and bind the result before Step 0. It must
  change nothing visible, because a later participant can still reject the batch. The update
  enactor calls it first in `before_commit`, then chooses the engine.
- `resume(ctx, new, applied)`: re-bind to G_{t+1}. Grow the result for new vertices, lease and
  size the workspace, and build per-run inputs; it may open sub-stages of its own, such as
  `sssp.workspace` and `sssp.changes`.
- `end_update(ctx, new, stats)`: record the graph state the result now matches (`stamp_result`).
- `poison()`: the algorithm phase failed, so the result is unusable until it is recomputed.
- `reads_prepared_graph()`: whether the commit must build the in-edges or the device copy for
  this problem. Default true.

### The common stats

The enactor sets the fields of `update_stats` that it decides:

- `engine_used`: `fused` when `enact_fused` ran, `lean` when `enact_lean` ran, `operators`
  otherwise. `finalize` may refine it; sssp's OpenMP engine is the ported paper engine and reports
  `fused`.
- `converged`: false only under `on_limit::report`.
- `fallback_used`: true after `on_limit::fallback_recompute`, or after the problem's own budget
  (`over_budget`) was spent.

The adapter copies the commit's `apply_summary` into `stats.batch` when the stats type has that
field. The problem fills everything else in `finalize`, `enact_fused` or `enact_lean`: `affected`,
`iterations`, `frontier_visits` and its own counters.

## Tier A and Tier B

- **Tier A (framework-composed).** Steps 1b-2 are written as hooks. This is the default for new
  algorithms and for the tutorials.
- **Tier B (custom engine).** `enact_fused(ctx, new, applied, stats)` replaces `identify_affected`
  … `finalize` for one backend (usually CUDA): the persistent cooperative SOSP kernel, the
  CycleEnum work queue. The framework still owns `normalize`, `prepare`, `before_apply` and the
  AG subtraction, the commit, the stats, the profiler stages, the device error check and the
  tests. Tier B is fully legitimate. A fused paper kernel is not pushed into an abstraction that
  costs 20 %.
- **The lean engine.** `enact_lean(ctx, new, applied, stats)` and `compute_lean(ctx, new, stats)`
  have the shape of the Tier B hooks and the same split of the work with the framework. A lean
  engine stores no derived rows between updates. What it costs in time, and what scratch memory an
  update takes, differs by algorithm and is on the algorithm's page (cycle_count's needs as much
  scratch as the fused engine or more), so `engine::automatic` never picks it and a caller asks for
  it by name (`engine::lean`), which the problem returns from `select_engine`. It gives the results
  of the other engines. Its `.cu` files are a kernel group of their own, `<algo>_lean` (ADR 0109;
  `cpp/src/algorithms/cycle_count/CMakeLists.txt`), so a process that never asks for the engine
  does not load its kernels; the problem loads the group in `compute_lean` and before its first
  work in an update. An aggregate-delta problem still gets its `count(-)` on G_t and reads
  `ctx.chosen_engine() == engine::lean` there. There is no `lean_available`: `begin_update` throws
  for an input that the lean engine cannot take, or `normalize` if that depends on the batch,
  before anything changes. cycle_count has a lean engine on cuda (below). Every other algorithm
  refuses `engine::lean` on cuda itself, with a message that names the algorithm
  (`detail::throw_no_lean_engine()`, `cpp/src/core/engine_checks.hpp`); the framework's own refusal
  is behind it. The fake problems of the framework's tests have a lean engine too
  (`cpp/tests/framework/fake_problems.hpp`).

The enactor chooses the engine once, in `before_commit`, before the batch is applied:
`select_engine`, with `engine::automatic` resolved through `fused_available`. If the choice is an
engine the problem does not have or one that cannot run in this call (`fused_available` false),
or the convergence policy asks for `on_limit::fallback_recompute` and the problem has no
`recompute` hook, the enactor throws `not_supported_error` there, so the graph and the result stay
unchanged (the strong guarantee of `update()`). The choice is kept for `after_commit` and every
hook can read it through `ctx.chosen_engine()`; cycle_count's `count(-)` on G_t uses it to run
the subtraction of the fused or of the lean engine.

## Rows of the lean engines

A lean engine reads the rows of the graph through `cpp/src/util/row_access.cuh` and not through the
arrays themselves (ADR 0122). It takes the *rows type* as a template parameter, so a storage with
gaps between the rows, or with the marks inside the entries, is one more rows type and no change of
an engine. The other engines keep `util/device_csr.cuh` and `util/slack_rows.cuh`. The lean engine of
cycle_count is the first reader (`algorithms/cycle_count/join.cuh`): it reads the graph as
`marked_compact_rows`, and the in-neighbours that it collects as `gathered_rows`, a rows type of its
own with the mark inside the entry.

| Member of a rows type | Meaning |
|---|---|
| `id_type`, `position_type` | the types of a neighbour id and of an entry's position |
| `has_marks` | whether the rows know which entries the running batch changes |
| `row(v)` | the positions of row v: `row_range {begin, end, length()}` |
| `id(e)` | the neighbour id of entry e |
| `marked(e)` | whether the running batch marked entry e; only if `has_marks` |
| `visible<pass, view>(v, e)` | whether entry e of row v is in the graph that `view` names |

**Two passes, three graphs.** An update needs G_t and G_{t+1} (invariant I1). It deletes, then
inserts, and each pass has the rows of one of the two graphs. A mark says which entries the batch
changes, and the unmarked entries are the same graph in both passes, the *kept graph*: G_t without the
deletions, which is G_{t+1} without the insertions. A reader says which graph it wants:

| | The rows hold | A mark says | `row_view::old_graph` | `row_view::kept_graph` | `row_view::new_graph` | `row_view::all` |
|---|---|---|---|---|---|---|
| `row_pass::deletion` | G_t | deleted | every entry | the unmarked entries | does not compile | every entry |
| `row_pass::insertion` | G_{t+1} | inserted | does not compile | the unmarked entries | every entry | every entry |

A pass cannot show the graph of the other one, because its rows lack the edges that only the other
graph has. Read G_t in the deletion pass and G_{t+1} in the insertion pass. Two cases to keep in mind:

- An edge that the batch deletes and inserts again (the documented way to change a weight under
  `batch_semantics::set()`; `apply_summary::cancelled_pairs` counts them) is in G_t and in G_{t+1}, is
  marked in both passes, and is not in the kept graph.
- The kept graph equals G_{t+1} only for a batch without insertions, and G_t only for a batch without
  deletions.

The header has two rows types. `compact_rows<id_t, offset_t>` is a compact CSR without marks: a graph that
no batch changes, or all of the graph that a pass holds. It cannot tell which entries a batch changes,
so it has no `marked()`, and asking it for the kept graph does not compile.
`marked_compact_rows<id_t, offset_t>` adds `change_ids`, one change id or `no_change_id` per entry.

**Where the marks come from.** Two such arrays exist today, both only for `batch_semantics::as_sets`
and 32-bit vertex ids:

| Pass | Array | Exists |
|---|---|---|
| deletion | `mark_normalized_deletions()` over the resident G_t | after the call, for the running batch |
| insertion | `device_graph::insertion_ids` of G_{t+1} | if the batch was merged on the device: also no weight columns, and the device copy was resident before the batch |

In every other case `insertion_ids` is empty: a weighted graph (all of `sssp` and `mosp`), other batch
semantics and 64-bit vertex ids are applied on the host, and the device copy is uploaded again. An
engine that needs the marks of such a pass makes them first, in a kernel that looks up each change in
its row and writes its id there, as cycle_count's `mark_owners_kernel` does. `compact_rows` is no way
around it: on an uploaded G_{t+1} it shows the inserted edges like all others. The changes must be
normalized (a deletion names an edge of G_t, an insertion an edge that G_t lacks or that the batch
deletes too); under semantics other than `as_sets` the engine sees to that itself.

```cpp
// The common neighbours of s and t in the graph after the batch, during the insertion pass.
template <typename rows_t>
__device__ std::uint64_t common_neighbours(const rows_t rows, typename rows_t::id_type s,
                                           typename rows_t::id_type t) {
  constexpr auto pass = row_pass::insertion;
  constexpr auto view = row_view::new_graph;
  std::uint64_t count = 0;
  const auto range = rows.row(s);
  for (auto e = range.begin; e < range.end; ++e) {
    typename rows_t::position_type at;  // where rows.id(e) is, or would be, in the row of t
    if (rows.template visible<pass, view>(s, e) &&
        row_find<pass, view>(rows, t, rows.id(e), at)) {
      ++count;
    }
  }
  return count;
}
```

The contract:

- `row_lower_bound(rows, range, target)` and `row_find<pass, view>(rows, v, target, e)` need rows
  sorted by id without repeated ids (`row_order::sorted` with `multi_edges::forbid`); an engine that
  searches checks the graph's properties in `begin_update`. The other members do not need it.
  `row_lower_bound` compares ids and never looks at a mark; `row_find` returns true only for an
  entry that the view sees, and sets `e` in every case.
- Nothing writes to a row or its marks while a kernel reads it through the accessor, that kernel
  included: the device reads are read-only loads (`__ldg`). An engine that marks entries does it in
  a kernel of its own.
- A weight is not part of a rows type. Weights are separate columns, read at the same position `e`.
- Neither is ownership. The accessor says that an entry has a change, not which one; an engine with
  an ownership rule asks `marked(e)` and looks the change up in the sorted list of changes of its
  pass. `marked(e)` does not name the pass, so its caller has to know it.
- For storage that keeps the mark in the entry the header defines the word: `row_entry`, the id in
  bits 0 to 30 and the mark in bit 31 (`make_row_entry`, `row_id`, `row_marked`).

The header also compiles for the host, so its logic is tested without a GPU:
`cpp/tests/util/row_access_test.cpp` compares every rows type with a host model and set batches of a
graph with the graphs before and after them, the CTests `row_access.mutation.*` plant one error each
and must fail, the CTests `row_access.static_assert.*` ask questions that must not compile, and
`row_access_cuda_test.cu` runs the same checks in kernels, there with the arrays of the device apply. A new rows type joins `rows_under_test` in
`cpp/tests/util/row_access_model.hpp`. `cpp/tests/util/row_access_probe.cu` holds pairs of kernels
that do the same work through the accessor and by hand; their machine code shows that the accessor
costs nothing.

## Parts

A *part* is what one GPU does in a run on several GPUs. It owns a piece of the data, runs its own
kernels, and learns what other parts know only through arrays that say so.
`cpp/src/framework/parts.hpp` gives the parts of a run their streams and memory, and
`part_access.cuh` the views between them (ADR 0131). Several parts may share one card, so the code
can be written and tested on a machine with one GPU. The results and the counters are then right,
and the time means nothing.

**No algorithm runs on parts yet, and no public call reaches them.** The one user is a small BFS
over a split graph in the tests (`cpp/tests/framework/split_bfs.hpp`).

```cpp
using namespace dyng::detail::framework;
part_group parts(resources::cuda(0), {0, 1}, {part_poison::pattern, /*checked=*/true});
auto words = parts.make_array<std::uint64_t>("words", part_access::own, sizes);
auto inbox = parts.make_array<entry>("inbox", part_access::peers_write, capacities);
for (int p = 0; p < parts.num_parts(); ++p) {
  // Start the kernel of part p on parts.res(p).stream(), with parts.blocks(p) blocks of 1,024 threads,
  // words.own(p), inbox.view<true>(p, other) for every other part, and parts.report(p).
}
for (const part_violation& v : parts.violations()) { ... }  // waits for all parts
```

| Piece | What it is |
|---|---|
| `part_group(base, devices, options)` | one part per entry of `devices`; equal entries share a card. It refuses, before it allocates anything: no part or more than eight, a device that does not exist, a card without cooperative launch or memory pools or with more parts than multiprocessors, and two cards without peer access |
| `res(part)` | resources with the part's own stream. What they allocate is private: other cards cannot reach it |
| `blocks(part)` | the multiprocessors of the part's card over the parts on that card. Kernels that wait for each other must not have more blocks, or one of them never starts |
| `make_array(name, access, sizes)` | an array with a piece in the memory of every part. `access` says what the *other* parts may do with a piece: nothing (`own`), load (`peers_read`) or store (`peers_write`) |
| `part_array::own(p)`, `view<checked>(reader, owner)`, `ghost<checked>(p)` | a piece for its own part; the piece of `owner` for the kernels of `reader`; a piece that holds copies of values that others own |
| `report(part)`, `counters()`, `violations()` | what the kernels of a part count (exchanges, entries read, bytes for each part) and the accesses that a checked view refused |
| `held_bytes(device)`, `trim_memory()` | what the pools of the group hold on a card, and giving back what is unused |
| `poison_scratch()` | between two updates of a run with poison: the workspaces of the parts become new memory, which is filled again |

**Rules for an engine:**

- It reaches the memory of another part only through a `remote_view`, and its copies of values of
  others through a `ghost_view`. It takes `checked` as a template parameter of its kernels and
  starts the instance that `options().checked` names. There is no build option for the checks. The
  unchecked view is a pointer and the plain access: `cpp/tests/framework/part_access_probe.cu` holds
  pairs of kernels, through the view and by hand, whose machine code is compared.
- An entry has no padding, because the poison test looks at its bytes. The compiler can tell for
  integers. A struct with a floating-point member says it itself: specialize
  `entry_without_padding` for it, and assert its size.
- **The word that a part waits for** is read with `load_now()` and written with `store_now()`. `load()`
  and `store()` are plain accesses, and the compiler may take a plain load out of a loop: the kernel
  then never sees the change. Neither of the two orders the entries around it. That takes a fence for
  the whole system (`cuda::thread_scope_system`) between the entries and the word, on both sides.
- Every loop that waits for another part has a time limit and ends with an error on all parts. **The
  limit is not `clock64() - start`.** An illegal memory access of any process can set the clock of the
  card whose kernel made it back to 0, for the kernels of all processes, and the difference is then
  negative for minutes. Add up the forward steps of the clock, as `cycle_count` in
  `cpp/tests/support/cycle_count.hpp` does.
- What comes from another part is checked before it is used: an id against the number of vertices and
  its owner, a count against the capacity of the inbox. A wrong one stops all parts.
- **An exception waits for all parts** (ADR 0133). Every call that puts work on them starts with
  `drain_parts_on_exception` (`framework/parts.hpp`). `drain_on_exception`, which the framework's own
  calls use, knows the stream of one handle only, and each part has its own.
- **An update that has begun and not ended well leaves the engine without a valid state**, also after an
  `out_of_memory_error`. Mark that before the first allocation, or the next call takes the new edges
  for done and returns a wrong result.
- **Count once per thread at the end of the kernel**, or at most once per warp and round. Every call of
  a `part_report` is an atomic on one address, in a release too, and one per thread and round costs
  far more than the round's barrier.
- **Make arrays when a graph is built or grows, not in an update**, and never while a kernel runs that
  waits for another part. An array that others may use waits when it is made for the parts that get a
  piece, and when it ends for all parts, because the stream of its owner does not know whether a
  kernel of another part still reads it. Scratch is `own` or a buffer of `res(part)`; neither waits.
- A pool keeps what is freed, and none uses the memory of another one. A card holds the sum of the
  peaks of its pools: one per part on it, and the shared one. When the card has no memory left, the
  group gives back what is unused and tries once more.
- An array ends before its group.
- One host thread uses a group at a time.

**What the checks find, and what they do not.** The checked view finds an access that was not
declared or is out of range. The poison finds a value that nobody sent, in new memory: the checked
view knows the pattern in entries of 4 bytes and more, where it is a reserved value, and for smaller
ones the comparison of the two poisons remains. **Between two parts on one card nothing finds a raw
pointer into the private memory of the other:** they share an address space, and the pointer reads the
right value once its owner wrote it. If they lie on different cards the kernel ends with
`cudaErrorIllegalAddress`. **Nothing finds a raw access to a shared array against its declaration,** on
no number of cards: the shared memory is open for loads and for stores. No check of an access finds a
copy that was right once and missed a later change; only a wrong result shows it. Conformance checks
C13 to C15 put this together ({doc}`conformance`, "Checks of code on several parts").

**On two cards.** `ctest -L parts` runs everything that the visible cards allow. `ci/two_gpu.sh`
runs the tests with the labels `gpu` and `parts` with two cards and accepts no skipped test; it is
the step `two-gpu` of `ci/gpu_local.sh`. No other step sees two cards, so a new test that needs them
gets both labels also if it uses no parts, as the one of a host thread that ends with work under way on
two cards (ADR 0133):

```bash
flock -s "$DYNG_SCRATCH/perf.lock" ci/two_gpu.sh build/dev-cuda 1
```

## Writing hooks with operators

PLAN 4.5.4 wants Tier A hooks "written with operators", so that one source serves every backend.
The two tutorial algorithms (`dynamic_bfs`, `triangle_delta`; ADR 0033) do it with *executors*
(`cpp/src/operators/`, 0.2):

- a pass is a small functor, a struct of raw pointers whose `DYNG_HD void operator()(std::int64_t
  i) const` does the work of element i (a vertex, a changed edge, a frontier entry);
- an executor runs it for every element: `operators::sequential_exec` (a loop, the reference
  order), `openmp_exec` (an OpenMP loop with the handle's threads) or `cuda_exec` (a grid-stride
  kernel on the handle's stream; every instantiation registers itself for
  `resources::warm_up()`);
- words that several elements may write in one pass change through `operators::atomic_min`,
  `atomic_add`, `atomic_exchange`, `atomic_load` and `atomic_store` (CUDA atomics on the device,
  `__atomic` builtins on the host), so the same functor is correct on all three;
- `exec.read(p)` brings a scalar the pass wrote back to the host and `exec.download(host, p, n)`
  several (on CUDA a copy, a stream synchronization and `note_host_sync()`: the only host
  synchronizations of an executor), and `write`, `fill`, `copy` and `upload` move data within or
  into the backend's memory; the host executors also say how many threads they run
  (`threads()`).

An aggregate-delta count is one operator, `operators::count_delta` (`cpp/src/operators/
count_delta.hpp`, 0.3; ADR 0055; its users are `triangle_delta` and `triad_count`'s host engine,
the rule of two):

```cpp
std::int64_t delta[num_bins] = {};
const std::uint32_t status = operators::count_delta<num_bins>(
    exec, s, framework::ownership::min_member{}, n, owned_by_change{...}, scratch, delta);
```

The work of changed element i is `operator()(i, rule, bins)`: it counts the structures through i
that the ownership rule gives to i and adds them with `bins.add(bin, count)`. The rule is a
required argument with no default (I2: a call without one, or with a value that is not a rule,
stops at a static_assert); the sign is applied once per bin, to 64-bit totals (I7). On the host
executors every thread has private bins (a static partition of the elements) that are added up in
thread order, so the totals do not depend on the thread count; on cuda_exec the bins are device
words added with atomics and read once. A bin outside the range and a total past the 64-bit range
are returned as error bits for the caller to raise. `count_owned` is the same count without the
sign (a full count).

The algorithm keeps its passes in `engine.hpp` as one template on the executor behind a small
virtual interface that the problem calls (`dynamic_bfs_engine<V, E>`); `sequential.cpp`,
`openmp.cpp` and `cuda.cu` are one instantiation each. The arrays the passes use are
`scratch_buffer`s of the workspace (host memory for the host backends, device memory for cuda),
so the hooks are the same for every backend and only the executor differs.

## Frontiers

The enactor owns two frontiers of `frontier_type` for one run: the input and the output of a
loop round. It swaps them after every `loop` call. A frontier type must be default-constructible
without allocating or throwing (checked), because its storage belongs in the pooled workspace.
In 0.1 both algorithms keep their frontiers inside their engines' workspaces:

- sssp: the affected lists, the near-far piles and the invalidation lists;
- cycle_count: the change lists with their ownership index.

So `internal_frontier` is the only framework frontier. The sparse, dense, bucketed and binned
frontiers of PLAN 4.5.3 and the work items enter `frontier.hpp` with their second user (rule of
two). Until then a problem may define its own frontier type; the framework tests use a list
frontier, and `dynamic_bfs` (0.2) defines `dynamic_bfs_frontier`: which of the workspace's two
vertex lists holds the frontier and its length, known on the host, so the default `is_converged`
(`empty()`) needs no device access and the enactor runs one `loop` call per round.

## Policies

- `convergence { kind, tolerance, max_iterations = -1, at_limit = on_limit::error }`. The enactor
  applies the cap. The rule itself is evaluated by `is_converged`.
- `on_limit::error` throws `convergence_error`. `on_limit::report` finalizes the partial result
  with `converged = false`. `on_limit::fallback_recompute` calls `recompute` instead of the rest
  of Step 2 and `finalize`. compute() treats a fallback as an error, because compute() is itself
  the recomputation.
- `sign::minus` and `sign::plus` are the two sides of an aggregate-delta count.
- `ownership::min_member` is cycle_count's rule: a structure that contains several changed
  elements of one phase belongs to the changed element with the smallest id. An
  aggregate-delta problem must name its rule as `ownership_type`, and the enactor passes it to
  every count, so there is no default rule to forget (I2).

The plan's `schedule`, `sync_rule` and `tie_break` policies arrive with their first two users.
The sssp operators engine (M7) needed none of them: it has one schedule (the near-far push) and
its lowest-id rule is the packed minimum itself; label_propagation is the first candidate. The
engine choice is public: `dyng::engine`.

## Composition

`run_update(res, g, batch, participants, n, commit_stage)` (`composition.cpp`) runs these steps:

1. It stages the batch to the host.
2. Under `batch_semantics::as_sets` it normalizes the batch **once** (stage `<algo>.normalize`,
   or `update.normalize` for `dyng::update`; ADR 0020).
3. It runs every participant's before-commit half on G_t.
4. It commits once (`<algo>.commit` or `update.commit`).
5. It runs every participant's after-commit half on G_{t+1}. A participant that fails there is
   poisoned, the others still run, and the first exception is rethrown.

`problem_participant<problem_t>` is the participant of one problem: `begin_update` +
`update_enactor::before_commit`, then `update_enactor::after_commit` + `end_update`. On top of it:

- `update_one<problem_t>(res, g, batch, args...)` is the body of `<algo>::update(res, g, batch,
  r)`: the stage `<algo>.update`, one participant, the commit stage `<algo>.commit`;
- `make_participant<problem_t>(stats, args...)` is what an algorithm's `update_traits` returns
  for `dyng::update(res, g, batch, r1, r2, ...)` and `dyng::update_each`.

Algorithm-level composition is plain C++. `mosp` holds K `sssp` problems and a static `sssp` over
the combined graph; `hyper_sssp` holds one `sssp` problem over a line-graph view.

### Hypergraphs (0.3, ADR 0043)

A problem whose `container_type` is `hypergraph<V, W>` runs through the same adapter, enactors
and hooks. `composition_detail::graph_types<container>` names what differs per container:

| | graph | hypergraph |
|---|---|---|
| participant interface | `update_participant<V, E, W>` (`update.hpp`) | `hyper_update_participant<V, W>` (`hypergraph.hpp`) |
| `requested` (before the commit) | `requested_batch {edges, normalized}` | `hyper_requested_batch {hyperedges, normalized}`: `normalized` is Step 0, the transaction's `hyper_staged_batch` (the inserted rows sorted and deduplicated, the live deletions of G_t, the skipped counts) |
| `applied` (after the commit) | `applied_batch {summary, delta, normalized}` | `hyper_applied_batch {summary, record, normalized}`: `summary.inserted_ids` and the applied record (inserted ids on the host and, on CUDA, the device; deleted ids with their member sets; touched hyperedges and vertices) |
| `stats::batch` | `apply_summary` | `hyper_apply_summary` |
| `reads_prepared_graph()` | the commit prepares the in-edges / device copy (default true) | the update keeps the line graph (default false; `automatic` builds it on G_t) |

The hypergraph's `run_update()` (`cpp/src/hypergraph/hyper_update.cpp`) opens the hypergraph's
transaction (`cpp/src/hypergraph/transaction.hpp`): **begin** (placement, Step 0 once, stage
`<algo>.normalize`), every **before_apply** on G_t (its old views valid until the commit; in Debug
builds an `old_view` used after the commit throws), one **commit** (`<algo>.commit` around
`hypergraph.apply`), every **after_apply** on G_{t+1}. Read inserted ids from
`applied.summary.inserted_ids` (or the record's device copy), never predict them: the store's
best-fit reuse decides them. The internal row views (`detail::hypergraph_access::views()`, A's
key-indexed rows) are rebuilt by every commit; the public views are built on request, at most once
per version, as the container's own work. An aggregate-delta problem subtracts in `count(-)` on
the old views with the deleted ids as its frontier and adds in `count(+)` on the new views with
the inserted ids; `cpp/tests/framework/fake_hyper_problems.hpp` is the worked example.

## Invariants I1-I9

| # | Invariant | Mechanism in the framework |
|---|---|---|
| I1 | Subtract on G_t, add on G_{t+1} | `old_view` and `new_view` are distinct types, and the enactor orders the calls. In Debug builds a view checks the graph's version on every access, so an `old_view` kept past the commit throws `internal_error` (`Views.OldViewAfterTheCommitThrowsInDebugBuilds`). The AG subtraction requires a `count` on the old view (compile-time check). |
| I2 | Exactly-once counting | `ownership_type` is required for `family::aggregate_delta` and has no default. The enactor passes it to every `count`. |
| I3 | Fixed-point termination | `convergence.max_iterations` + `on_limit`, applied by the enactor. sssp needs no cap: its invalidation step routes invalidating changes and its distances only decrease. |
| I4 | No oscillating schedules | not yet: label_propagation (0.4) keeps its schedule inside the algorithm (its `damped` and `in_place` updates); `sync_rule` arrives with its second user |
| I5 | Canonical outputs | inside the algorithms (sssp's packed (distance, id) words); `tie_break` arrives with its second user |
| I6 | Race freedom | inside the algorithms (owner-group writes, documented atomics); racecheck in the GPU jobs |
| I7 | 64-bit aggregates | inside the algorithms (`count_t = uint64_t`, checked additions) |
| I8 | An oracle exists | `check_problem` requires a stats type derived from `update_stats`; the conformance kit (`DYNG_CONFORMANCE_SUITE`) checks `compute()`, the sequential backend and the oracle kind |
| I9 | Budgets of the algorithm work | `algorithm_budget` + a `budget_scope` around each half (`before_commit`, `after_commit`); `check_budget` logs an excess in `DYNG_DEBUG_BUDGETS` builds and throws under strict budgets (the conformance kit; see below) |

## Budgets (I9)

With `-DDYNG_DEBUG_BUDGETS=ON` (the default in Debug and in the `dev` preset) the library counts
two things (`core/budget_counters.hpp`, per calling thread):

- every allocation of its own memory resources (host, pinned host, CUDA stream-ordered pool);
- every host synchronization through `detail::cuda_synchronize()`, which `resources::synchronize()`
  uses, and the synchronization of a pinned deallocation.

The update enactor measures both halves of the update: `before_commit` (`begin_update`,
`normalize`, `prepare`, `before_apply` and, for `aggregate_delta`, `count(-)` on G_t) and
`after_commit` (`resume` … `finalize`, or `enact_fused`), and checks their sum. PLAN I9 names only
the phase after the commit; the half before it is measured as well because an `aggregate_delta`
problem does half of its algorithm work there (cycle_count's delete phase on the device), and an
allocation or synchronization regression there is the same class of bug. Once the result and the
workspaces are reserved, the two halves together must stay within `algorithm_budget(ctx)`, for
example `budget::steady_state(1)` for a fused CUDA engine that reads its control block back once.
The commit is not included: `run_update()` measures it separately (`last_commit_counts()`), and
container growth is reported, not failed.
`last_budget_report()` returns the last measurement on the calling thread; conformance check C8
reads it.

**What an excess does.** The check runs after the commit, so a throw there would fail, and poison,
a result that is correct. In a plain `DYNG_DEBUG_BUDGETS` build an excess is therefore logged at
`log_level::warn` and the update succeeds. Under *strict budgets* it throws `internal_error`:
`framework::set_strict_budgets(true)`, the RAII `framework::strict_budgets_scope`, or the
environment variable `DYNG_STRICT_BUDGETS=1`. Conformance check C8 and the framework's own tests
arm strict budgets, so a budget regression still fails the test suites.

**Attribution.** The counters belong to the calling thread, so library calls on other user threads
(which PLAN 4.7.4 allows on distinct containers) are not charged to an update. The worker threads
of an OpenMP region cannot name the thread that opened it; their counts (the growth of their
per-thread lists and, in the conformance executables, host heap allocations) go to one shared
tally that every snapshot includes, which is exact while one thread at a time runs OpenMP regions
of the library.

"Once reserved" is made precise by two more counters:

- **Reservations.** Code that grows a reusable array on purpose calls `detail::note_reservation()`:
  the workspace pool when it creates a workspace, `scratch_buffer::reserve` when it grows, the
  per-thread lists of the OpenMP engines (`util/thread_list.hpp`) when a thread takes a larger
  share than ever before, and the problems where they grow their workspaces or results (sssp's
  workspace and result growth, cycle_count's workspace and histogram). A phase that reserved is a
  *reserving* run: its allocations are reported, not held against the budget; its host
  synchronizations are still checked. A phase that reserved nothing must stay within the whole
  budget. C8 warms the handle up with the same shapes and then requires a run that reserves
  nothing, allocates nothing and synchronizes at most the budget.
- **Container work.** The graph's own materializations inside an update (its device copy uploaded
  on first use after a host commit, the host copy downloaded) run in a `detail::container_scope`:
  counted, recorded as container work (`budget_counters::container_allocations`,
  `container_host_syncs`) and never held against a problem's budget.
- **Instrumentation.** The profiler's synchronizations of `profiler_options::sync_stages` (and
  its CUDA event timers) run in a `detail::instrumentation_scope`: counted, recorded as
  instrumentation (`instrumentation_allocations`, `instrumentation_host_syncs`) and never held
  against a problem's budget.

The budgets of the two algorithms: no allocation once reserved; host synchronizations 0 on the
host backends, 1 for sssp's fused engine on CUDA (the control block), 3 + iterations + epochs for
sssp's operators engine on CUDA (the control block after Step 1, after the first split, after
each near-far round and after the unpack; stated after the phase, when the counts are known) and
4 for the fused engine of cycle_count on CUDA (the staging of the change lists when the graph has
no set semantics, the item counts of the delete phase on G_t and of the insert phase on G_{t+1},
and the histogram copy). The lean engine of cycle_count has 2, 6, 8 and 6 for the bounds 2, 3, 4
and 5 (`cycle_count_lean_host_syncs()` says for what), plus one for each scan that is repeated
and what each further group of sources, chunk of pairs or part of a table takes. An array of pinned
memory that a larger one replaces is a wait too, because its release waits for the stream. The run
counts all of these, and the budget is stated after the phase. Before the half before the commit
was measured (M3 review), cycle_count's budget was 2 and covered the insert phase only. The
tutorial algorithms (0.2) synchronize only in `exec.read()` on cuda: `dynamic_bfs`
`invalidation_rounds + iterations + 3` (each invalidation pass, the seed, each loop round, two in
finalize; stated after the phase), `triangle_delta` at most 2 (one per count).

These are not counted: a user-installed memory resource, `std::vector` growth of the host engines
(the conformance executables count host allocations too: `cpp/tests/conformance/
allocation_counter.cpp` replaces the global `operator new` and reports every allocation of the
measured update to `detail::note_allocation()`), and synchronizations an engine makes with the
CUDA runtime directly.
Such an engine calls `detail::note_host_sync()` next to the call. sssp's fused engine does this
at its one `cudaStreamSynchronize` (`run_persistent` in `algorithms/sssp/cuda.cu`), the operators
engine at each read-back of its control block (`read_control` in `algorithms/sssp/operators.cu`);
cycle_count's
CUDA engines at theirs (`cuda.cu`: the item count of a phase, the staging of the change lists, the
histogram copy; `static_cuda.cu`: the scalar read-backs, the end of the count, the histogram
copy), and the graph module's device paths (`graph/apply_set_device.cu`,
`graph/device_graph.cu`) at theirs.

## Device errors

A hook that reads back a device error word records it with `ctx.raise_device_error(bits,
detail)`. Reading the word back must be merged into a synchronization the hook makes anyway, for
example the control block of a persistent kernel. The enactor checks the recorded bits at the end
of each half and throws the precise exception there (`throw_device_errors`: `capacity_error`,
`invalid_argument_error` or `internal_error`). An error recorded before the commit therefore
leaves the graph unchanged. An error after it poisons the result (through `run_update`).

## How sssp and cycle_count map onto the hooks

These are the hooks and stages of the two algorithms. The migration commits keep every stage name
and scope: `parity/timed_regions/*.toml` sum these stages. Both algorithms run through the
enactors since their migration (M3; parity/results/M3.md has the log):

- **sssp** is `sssp_problem` in `algorithms/sssp/problem.hpp`, one problem type for the three
  backends. Its `select_engine` picks the Tier A hooks on the host backends (the engine of the
  call's backend, `sssp_sequential_engine` or `sssp_openmp_engine`, is bound in `resume`) and
  `options::cuda_engine` on CUDA, where `fused_available` (cooperative launch) resolves
  `engine::automatic`: `enact_fused` runs the fused engine, and the Tier A hooks run
  `sssp_cuda_operators_engine` (M7, ADR 0026; bound in `resume`, or in `bind_static` for
  compute()). Both CUDA engines report their control-block errors through
  `ctx.raise_device_error` (the operators engine in `identify_affected`).
- **cycle_count** is `cycle_count_problem` in `algorithms/cycle_count/problem.hpp`
  (`family::aggregate_delta`, `ownership_type = ownership::min_member`). The host backends run the
  Tier A hooks: `count` on the old view is the delete phase on G_t, `count` on the new view the
  insert phase on G_{t+1} (and, in compute(), the static count). On CUDA `select_engine` picks
  Tier B: the subtraction on G_t stays a framework hook (`count(-)` runs the delete phase of the
  ported kernels on the resident device graph), and `enact_fused` runs the insert phase, the copy
  of both histograms and the delta; `compute_fused` runs the static device counters. The ported
  code keeps its own stages inside `cycle_count.enact_fused` (`cycle_count.identify_affected`,
  `cycle_count.count_plus` and `cycle_count.finalize` in an update; `cycle_count.reset`,
  `cycle_count.count` and `cycle_count.finalize` in compute()), so every region of
  `parity/timed_regions/cycle_count.toml` reads the same stages as before.
  With `engine::lean` (`lean_engine.hpp`) `count(-)` plans the work, collects the in-neighbours for
  both passes and counts on G_t, and `enact_lean` counts on G_{t+1}; the stages
  `cycle_count.lean_marks`, `lean_plan`, `lean_scan`, `lean_gather`, `lean_in_rows` and `lean_count`
  name the parts. `normalize` refuses an effective bound above 5 vertices, which only the batch
  completes (it can name new vertices), and `compute_lean` runs the static device counters of the
  fused engine.

| Step | sssp (host backends) | sssp (cuda) | cycle_count (host backends) | cycle_count (cuda) |
|---|---|---|---|---|
| framework Step 0 | `sssp.normalize` (as_sets only) | same | `cycle_count.normalize` (as_sets only) | same |
| `begin_update` | backend, stale and poisoned checks, graph requirements, placement, engine | same | backend, stale and poisoned checks, graph requirements, placement; the host workspace lease | same, and the CUDA engine |
| `select_engine` | `operators` (the OpenMP engine reports `fused` in `finalize`, as since M1a) | `options::cuda_engine`: `fused` with cooperative launch, else `operators` (`automatic`) | `operators` | `fused`, or `lean` if `options::cuda_engine` asks for it |
| `normalize` | – | – | `cycle_count.normalize`: own Step 0 (other semantics; `compute_structural_change`) or the copy of the framework's lists (as_sets) | same, plus the check that the bound after the batch fits the device counters |
| `prepare` | `sssp.prepare`: weights, largest weight, delta, 62-bit check | same | – | – |
| `count(-)` | – | – | `cycle_count.count_minus`: the host phase on G_t (ownership index over the deletions) | `cycle_count.count_minus`: the change lists uploaded, the device phase on the resident G_t |
| commit | `sssp.commit` | same | `cycle_count.commit` (no transposition: `reads_prepared_graph` is false) | same (the device merge under set semantics) |
| `resume` | grow, `sssp.workspace` lease, change list, bind the backend's engine | grow, `sssp.workspace` lease, `sssp.changes` upload | the Debug check of the normalized batch, the bound after the batch | same |
| `identify_affected` | `sssp.identify_affected` (roots, subtree invalidation) | Tier B, or the operators engine's kernels (pack, roots, pointer jumping, invalidation, insertion heads; one sync) | `cycle_count.identify_affected` (the ownership index over the insertions) | Tier B |
| `seed` | `sssp.seed` (pull pass) | Tier B, or the pull kernel | – | – |
| `loop` / `count(+)` | `sssp.loop` (internal_frontier: one call runs to the fixed point) | Tier B, or the near-far rounds (one sync each) | `cycle_count.count_plus` (the host phase on G_{t+1}) | Tier B |
| `finalize` | `sssp.finalize` (parent recovery, `affected`) | Tier B, or the unpack kernels (one sync) | `cycle_count.finalize` (histogram delta, `internal_error` for a negative bucket) | Tier B |
| `enact_fused` | – | `sssp.enact_fused` (persistent cooperative kernel; its control-block errors via `raise_device_error`) | – | `cycle_count.enact_fused` > { `cycle_count.identify_affected` (the device graph), `cycle_count.count_plus` (the device phase, the histogram copy), `cycle_count.finalize` } |
| `end_update` | stamp the result, return the workspace | same | stamp the result, return the workspaces | same |
| compute() | `sssp.reset` → `sssp.seed` → `sssp.loop` → `sssp.finalize` | `compute_fused` in `sssp.enact_fused`, or the four Tier A stages (operators engine) | `cycle_count.reset` → `cycle_count.count` → `cycle_count.finalize` | `compute_fused` in `cycle_count.enact_fused` > { `cycle_count.reset`, `cycle_count.count`, `cycle_count.finalize` } |

Under set semantics `cycle_count.normalize` is called twice in `cycle_count::update`: the
framework's Step 0 in `run_update` (once for every result and the commit, ADR 0020) and the
problem's `normalize` hook, which takes the framework's lists as its change lists. The profile
has the same rows as before the migration, with `calls = 2` on that row. Under
`dyng::update(res, g, batch, ...)` the framework's Step 0 is `update.normalize`.

## The tutorial algorithms

`dynamic_bfs` (fixed point: `identify_affected` invalidates the BFS subtrees under the deleted tree
edges, `seed` pulls and offers, `loop` advances one round per call, `finalize` repairs the
parents) and `triangle_delta` (aggregate delta: `normalize` builds the two change lists on G_t,
`count` on the old view subtracts, `count` on the new view adds, both under
`ownership::min_member`) are the framework's teaching examples: Tier A on all three backends with
the executors above. Their pages have the hook tables ({doc}`../algorithms/dynamic_bfs`,
{doc}`../algorithms/triangle_delta`), and {doc}`../tutorials/your_first_dynamic_algorithm` builds
a simpler `dynamic_bfs` from the scaffold.

## Testing the framework

`cpp/tests/framework/fake_problems.hpp` has one small problem per family:

- `levels_problem`: BFS levels, fixed point, with a list frontier and a Tier B path;
- `pairs_problem`: reciprocal pairs, aggregate delta, `ownership::min_member`.

`enactor_test.cpp` checks these properties:

- the hook order and the graph version each hook sees;
- one stage per implemented hook;
- update chains equal compute;
- the cap and the three `on_limit` policies;
- Tier B;
- device errors before and after the commit;
- the Debug check of I1;
- the budgets;
- composition: two problems, one commit, equal to separate updates on copies.

`cpp/tests/compile_fail/framework_conformance.cpp` checks the `static_assert` messages of
`conformance.hpp` (CTest `framework.conformance.*`).

`cpp/tests/framework/fake_hyper_problems.hpp` has two aggregate-delta problems on the
hypergraph (overlapping pairs of hyperedges, and the sum of |e|^2); `hypergraph_update_test.cpp`
checks the transaction, `dyng::update()` over hypergraphs (one Step 0 and one commit, the order,
duplicates, the strong guarantee before the commit, poisoning after it, stale results, the line
graph prepared for its readers) and the Debug check of I1 on the hypergraph, and the kit runs the
fakes through C0-C12 on every backend (`dyng_hypergraph_kit_tests`).

`parts_test.cpp` and `parts_cuda_test.cu` check the parts on the host and on cards, with 1, 2, 4 and
8 of them. `split_bfs_test.cpp` compares the BFS of the tests on parts with `dynamic_bfs` on one
device and with a BFS of its own. `parts_private_memory.cu` is a program that must end in an illegal
access, on two cards. All have the label `parts`.

The algorithms themselves are checked by the conformance kit (C0-C12,
{doc}`conformance`), for every registered algorithm, backend and container type.

## Differences from PLAN 4.5

Recorded here, as PLAN 0.3 asks. Each keeps the plan's intent.

| PLAN 4.5.2 sketch | The framework | Why |
|---|---|---|
| `reserve(ctx, capacity)` hook | none | Workspaces are sized by their lease (ADR 0015); no enactor calls a reserve step. |
| `translate` hook | none yet | No algorithm uses it. mosp (0.2) needed none: its objective projection is `sssp::options::objective` (each objective is an sssp problem on one weight column) plus the commit's per-objective classification of insertions (`apply_delta::weight_increased`), so it has no hook of its own; hyper_sssp's `incidence_delta` (0.3) is the first planned user (rule of two). |
| a composite problem type (PLAN 4.5.2, "Composition") | none: `mosp_problem` is a hand-written `update_participant` that owns K `problem_participant<sssp_problem>` | mosp is the first composition (rule of two; ADR 0027). Each objective runs through its own `update_enactor`; mosp's participant does its finalize step's stages (`mosp.combine`, `mosp.combined_sssp`, `mosp.finalize`, `mosp.path_costs`), its I9 budget (the K sssp budgets plus the finalize step's synchronizations), its stats and its poisoning by hand. |
| `prepare(ctx, batch)` | `prepare(ctx, old_view, batch)` | sssp's prepare reads G_t (MOSP computes the weight summary before the batch). |
| – | `normalize(ctx, old_view, batch)` hook | cycle_count reduces batches of other semantics itself; the task's hook order starts with `normalize`. |
| `finalize(ctx)` | `finalize(ctx, stats&)` | The stats are filled at the end of the phase in both algorithms. |
| `count(ctx, snapshot, frontier const&, sign, ownership)` | `count(ctx, view, frontier&, sign, ownership)`, overloaded on the view type | The view type states G_t or G_{t+1} (I1); a `const&` hook also binds. |
| `enact_fused` for compute() | `compute_fused(ctx, new_view, stats&)` | One overload per hook name (name hiding); the stage is still `<algo>.enact_fused`. |
| Validation and bookkeeping | lifecycle members `begin_update`, `resume`, `end_update`, `poison`, `target` | They are the `<algo>.cpp` duties of PLAN 4.8, so the participant adapter can run any problem. |
| `run_update(ctx, g, batch, problems...)` returning a tuple | `run_update(res, g, batch, participants, n, stage)` + `problem_participant` / `update_one` / `make_participant` | The type-erased participants of M1a let `dyng::update` combine results of algorithms compiled in different translation units. |
| frontier table | `internal_frontier` only | Both algorithms keep their frontiers in their workspaces (rule of two); `dynamic_bfs` (0.2) defines its own list frontier (one user). |
| operators (PLAN 4.5.3 table) | the executors and atomics in `cpp/src/operators/` (0.2) and `count_delta` (0.3); the other operators in the algorithm folders | The tutorial algorithms are the two users of the executors; `count_delta` entered with its second user, `triad_count`'s host engine, beside `triangle_delta` (ADR 0055; cycle_count's move waits for its measurement); `advance`, `invalidate_subtree` and `intersect` have one tutorial user each, and sssp's and cycle_count's ported engines keep their own (ADR 0033). `device_frontier` stays in the line-graph merge (ADR 0055: triad_count's CUDA frontier is built by a kernel in its workspace, the merge's from host lists with buffers of its own; sharing one would change the merge). |
| Tier B replaces `identify_affected` … `finalize` | cycle_count's `enact_fused` / `compute_fused` open the ported code's own stages inside `<algo>.enact_fused` | The regions of `parity/timed_regions/cycle_count.toml` (the paper's `kernel_ms` is `cycle_count.count`) keep their stages; the only new row is `cycle_count.enact_fused` on CUDA. |
| the problem's `normalize` after the framework's | under set semantics cycle_count's `normalize` hook takes the framework's lists (a second call of the `cycle_count.normalize` stage) | The hook is Step 0 for every semantics; the stage rows are unchanged. |
| `schedule`, `sync_rule`, `tie_break` | not yet | No two users. |
| the budget policy (PLAN 4.5.3: `on_limit` on the iteration cap) | also `over_budget(ctx)`, a problem's own work budget asked after every `loop` call, ending Step 2 through `recompute` | H-SOSP's work budget counts relaxations, not iterations (M11a, ADR 0092): the fixed-point fake `test_hyper_hops` (PLAN R3) showed that the iteration cap alone cannot express it on a Tier A engine. |
| `snapshot.hpp`, `budget.hpp` | `views.hpp`, `budgets.hpp` | Names of the extraction task. |
