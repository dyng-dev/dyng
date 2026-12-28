# The conformance kit and the algorithm tooling

Every algorithm in dynG passes the same checks, on every backend of the build and every
instantiated container type, graph or hypergraph (PLAN Section 8.2). The checks, the registry
that drives them, the scaffold of a new algorithm and the files generated from the manifests are
described here.

## The registry

An algorithm is registered in one place, its manifest `cpp/src/algorithms/<name>/manifest.toml`
(PLAN Section 4.8): name, title, what it computes, family, container, tier, maturity, backends,
determinism level, oracle kind, graph requirements, citation keys, maintainers, origin and
performance tolerances. `scripts/regen.py` turns the manifests (and
`cpp/src/algorithms/planned.toml`, the algorithms whose port has not started) into:

| Generated | Content |
|---|---|
| `README.md`, `docs/index.md`, `docs/algorithms/index.md` | the algorithm tables, between `<!-- regen:algorithms begin ... -->` and `<!-- regen:algorithms end -->` |
| `.github/CODEOWNERS` | the per-algorithm block (its folder, header, tests and page), from `maintainers` |
| `cpp/src/core/registry_table.inc` | the table behind `dyng::algorithms()` and `dyng::find_algorithm()` (`<dyng/core/registry.hpp>`); an entry is compiled in when CMake builds the algorithm (`DYNG_ALGORITHM_<NAME>`) |
| `cpp/tests/conformance/registry.hpp` | the conformance kit's list: one tag per manifest and the include of each algorithm's `test_traits` |

```bash
python3 scripts/regen.py            # after editing a manifest
python3 scripts/regen.py --check    # CI: pre-commit, ci/check.sh (step regen), lint.yml
```

`regen.py` also enforces the registration rules (invariant I8): every manifest lists the
`sequential` backend first and declares an oracle kind; its cite keys exist in
`docs/references.bib`; the files every algorithm has exist (public header, `CMakeLists.txt`,
`<name>.cpp`, `problem.hpp`, `sequential.cpp`, `openmp.cpp` / `cuda.cu` for the listed backends,
the test traits, the conformance suite, the docs page); a `stable` algorithm has a CUDA backend or
a written reason; `cpp/src/algorithms/CMakeLists.txt` adds exactly the algorithms that have a
manifest. `dyng_conformance_registry_tests` checks that `dyng::algorithms()` and the kit list the
same algorithms, and CMake refuses to configure an algorithm without a conformance suite.

## The checks

`cpp/tests/conformance/conformance.hpp` defines a typed GoogleTest suite (one case per container
type of the traits), instantiated for one algorithm by the line `DYNG_CONFORMANCE_SUITE(<name>);`
in
`cpp/tests/algorithms/<name>/<name>_conformance_test.cpp`. Each algorithm has two executables:
`dyng_<name>_conformance_tests` (labels `cpu`, `conformance`, `<name>`: the sequential and OpenMP
backends) and, in CUDA builds, `dyng_<name>_conformance_cuda_tests` (labels `gpu`, `conformance`,
`<name>`: the CUDA backend, compared with the host backends). One test per check and graph type:
`sssp/conformance/v32_e64_w32.C2_UpdateChainsEqualTheOracle`.

| Check | Property |
|---|---|
| C0 | the traits agree with the registry: oracle kind, determinism level; the sequential backend first (I8); a backend of the test binary that the manifest does not list rejects `compute()` with `not_supported_error` |
| C1 | an empty batch changes nothing (`affected == 0`) |
| C2 | the oracle over random graphs (three sizes) x eight batch mixes (insert-only, delete-only, mixed, local, heavy, reweight, vertex growth, and `cancel`: mixed plus absent edges inserted and deleted and existing edges deleted and re-inserted in the same batch) x three consecutive batches x the property presets (the defaults, the defaults with `deletions_first = false`, `batch_semantics::set()`, the traits' extras): after every batch the result equals `compute()` on the new graph at the declared level, and `compute()` equals the independent oracle of the traits (sssp: Dijkstra; cycle_count: the brute-force count); for `oracle_kind::reference` both are within the declared tolerance of the converged reference |
| C3 | the backends agree with sequential, results and deterministic counters (mixes mixed, heavy, reweight, grow and cancel) |
| C4 | the fused engine equals the operators engine, and the lean engine, on a backend that has both, after `compute()` and after three consecutive batches, for every preset, the small and medium sizes and every batch mix (sssp on CUDA since M7). An engine that `compute()` refuses with `not_supported_error`, or that the backend ignores, is left out; the check is skipped where nothing was compared. The kit's own test `engines_agree_test.cpp` runs both comparisons on a fake with three engines, correct and broken |
| C5 | a batch followed by its inverse (built from the host model, with the recorded weights) returns the original result |
| C6 | two runs give identical results and deterministic counters |
| C7 | invalid input is rejected with `invalid_argument_error` and changes nothing (negative ids, a batch with the wrong number of weight columns, a missing deletion under `missing_delete::error`, the traits' invalid options and graphs), or is counted as skipped (missing deletions, and under set semantics existing insertions and self-loops); duplicates still give `compute()` |
| C8 | budgets, in `DYNG_DEBUG_BUDGETS` builds (the `dev`, `dev-cuda` and `sanitize-cuda` presets and every Debug build), under strict budgets (an excess throws; a plain Debug build only logs it): after a warm-up with the same shapes the algorithm phase reserves nothing, allocates nothing (the library's memory resources and, through the counting `operator new` of the conformance executables, the host heap) and synchronizes at most the traits' budget, which must equal the problem's `algorithm_budget` (invariant I9); the commit is reported separately. It runs with `engine::automatic` and, where a backend has them, `engine::operators` (M7: a device without cooperative launch runs the operators engine under `engine::automatic`) and `engine::lean`, each engine once, with the budget of the engine that ran. cycle_count has a lean engine on cuda, with a budget of its own (its traits' bound of 5 vertices is the longest that this engine counts). The kit has no test of its own for C8 |
| C9 | stats sanity: `0 <= affected <= n`; inserted + updated + ignored insertions + deleted + ignored deletions + dropped self-loops equals the requested operations; the vertex count; `engine_used` is set; `converged` |
| C10 | `dyng::update(res, g, batch, r1, r2)` (both result orders) equals each algorithm's update alone on a graph of its own, for every other registered algorithm of the build on the same graph type and backend, under the three semantics (the defaults, `deletions_first = false`, `set()`) with the batches mixed, cancel and grow; a result left out is stale afterwards |
| C11 | stale results are detected: after a separate `g.apply()`, on another graph with the same edges and version, and on its own graph after the result moved on with a clone (ADR 0006, "Graph identity") |
| C12 | non-default streams (CUDA): two non-blocking streams, alternated between updates, give the host backends' results |
| C13 | the algorithm on several parts (CUDA) gives the result of one device, and that of the independent oracle: 1, 2, 4 and 8 parts on one card and, if parts can lie on a second one too, 2, 4 and 8 parts on both; after `compute()` and after each of three batches, for every preset, the small and medium sizes and every batch mix. The kernels run as in a release: unchecked, without poison. Skipped where the traits have no `parts_run`, which is every algorithm today |
| C14 | the same runs with checked kernels, once with each poison: no access is refused, neither in a batch nor when the result is collected, and the two results are the same. They are compared at the algorithm's level: with `==`, and for `determinism::tolerance` with the traits' `compare`, because two runs of such an algorithm may differ by themselves. Skipped as C13 |
| C15 | not in the suite, because it needs a build of its own for each error: an engine with one planted error in the exchange between its parts must fail C13 or C14, and the same build without an error must pass both (CTests `parts.mutation.<name>`, labels `gpu`, `mutation`, `parts`) |

C13 to C15 are described in [Checks of code on several parts](#checks-of-code-on-several-parts).

Randomized checks print their seed; `DYNG_TEST_SEED=<seed> ctest -R <test>` replays one and
`DYNG_TEST_SEEDS=<n>` widens a campaign. `DYNG_TEST_ALLOCATION_TRACE=1` prints a backtrace of every
allocation that C8 counts, to find the one a failing C8 reports.

## The traits

An algorithm tells the kit what it needs in `cpp/tests/algorithms/<name>/<name>_traits.hpp`, a
specialisation of `dyng::conformance::test_traits<tags::<name>>` (the vocabulary is in
`cpp/tests/conformance/test_traits.hpp`; sssp's and cycle_count's traits are the examples):
the oracle kind and determinism level, whether it is history-independent (C5), its graph types,
result, stats and a host `snapshot` of a result, its graph requirements (`require`), the sizes of
the generated graphs (`shape`), `compute`, `update`, `take` (the snapshot), the deterministic
counters, the invalid options (C7) and the host synchronizations of its algorithm phase per
backend (C8). Optional: `compare` (required for `determinism::tolerance`), an independent
`oracle_of`, `extra_properties`, for `oracle_kind::reference`, `near_reference`, `num_weights`
(the weight columns of the kit's graphs, default 1; C7 checks `num_weights + 1` columns, C10 uses
the larger count of a pair; mosp's traits set K = 3), and `host_sync_budget(backend, stats)`, the
C8 budget of the engine that ran (`stats::engine_used` and its counters; `run_dependent_budget`
when it depends on counters the stats do not carry, and C8 then checks the problem's own bound), and
`parts_run`, the algorithm on several parts (C13, C14; below).

**Hypergraph algorithms** (0.3, ADR 0043). The checks reach the container through
`container_traits<container_t>` (`cpp/tests/conformance/containers.hpp`; the hypergraph's in
`hypergraph_generators.hpp`): its properties and presets, its host model and batch mixes, its
batch summary, its case names. A hypergraph algorithm's traits differ from a graph algorithm's in
these members only:

```cpp
using container_types = type_list<hypergraph<std::int32_t, unweighted>,
                                  hypergraph<std::int32_t, std::int32_t>>;  // not graph_types
static void require(hypergraph_properties& props);  // e.g. props.line_graph = sorted_merge
static hypergraph_shape shape(size_class size);     // {vertices, hyperedges, max |e|, max weight}
template <typename container_t>
static stats update(const resources&, container_t& h,
                    const typename container_t::batch_view_type& batch, result<container_t>& r);
// stats has `hyper_apply_summary batch` (the inserted ids among it)
```

The manifest says `container = "hypergraph"` (C0 compares it), and its `graph_requirements` name
the requirements on `hypergraph_properties` (ADR 0044). The kit then runs the same fifteen checks
(C0-C14) with:

- **presets** {`erase_first`, `insert_first`} x {`capacity_policy::escher_gpu()`,
  `mosp_escher()`, the default}, each with `require()`, plus the traits' `extra_properties()`;
- **a host model** of the live hyperedges by id: a batch's deletions name live ids (or dead,
  out-of-range, negative and repeated ones in the skip-rule mixes); the ids of the inserted
  hyperedges are recorded from `hyper_apply_summary::inserted_ids` after the step, never
  predicted (the store's best-fit reuse decides them);
- **twelve mixes**: insertions only, deletions only, mixed, delete-then-reuse within one batch,
  duplicate members, dead-id deletions, the empty batch, delete-all, re-insert, a batch larger
  than the hypergraph, ids at the index limits, and skewed cardinality (a hyperedge of more than
  1,024 members on a medium shape of more than 1,024 vertices);
- **C5** with the inverse built from the forward batch's summary and the deleted member sets
  (delete the inserted ids, insert the deleted hyperedges again: same hyperedges, other ids, so
  an id-independent result returns);
- **C7**: members below 0 or at n, an empty hyperedge, malformed offsets and bad weights are
  rejected with `invalid_argument_error`, incidence edits with `not_supported_error`, each before
  anything changes; dead, out-of-range and repeated deletions and repeated members are counted;
- **C9**: applied + skipped == requested; `ignored_deletions`, `dropped_members` and `skipped_ops`;
  the inserted ids distinct, below the bound and holding the inserted hyperedges;
- **C10** with every other algorithm on the same hypergraph type, under `erase_first` /
  `escher_gpu()` and `insert_first` / `mosp_escher()`;
- **C11, C12** as for graphs;
- **C13, C14**, once an engine runs on parts, with a `hyperedge_batch_view<V, W>` in
  `parts_run::step()` ([Checks of code on several parts](#checks-of-code-on-several-parts)).

A test-only algorithm (one the library does not register) gives its registry entry in
`static const algorithm_info* registry_entry()` and its C10 partners in `using test_partners =
type_list<tags::...>`: the kit's own hypergraph fakes do
(`cpp/tests/conformance/hypergraph_kit_traits.hpp`, `dyng_hypergraph_kit_tests`), so the
hypergraph axis is checked on every backend before the first hypergraph algorithm exists. Their
planted bug (count(+) over the ids the request would get instead of `inserted_ids`) must make the
kit fail (`conformance.mutation.frontier_requested_ids`, `parity/mutate.py` suite `kit`).

**Float slotted graphs with vertex batches** (0.4, ADR 0076). A traits that names `template
<typename graph_t> using container_axis = slotted_axis<graph_t>;` is read through the slotted
axis (`cpp/tests/conformance/slotted_generators.hpp`), whose containers are `graph<V, E, float>`
objects with `row_layout::slotted` under `batch_semantics::net_effect()`: label_propagation's.
Its models are LabelPropagation-CUDA's DynLP graphs (5,000 to 8,000 vertices, average degree 5;
`graph::with_capacity()` of their row capacities) with 70 % of the vertices present; a vertex is a
seed when `kit_seed_label(v)` gives it a class (a rule by id, so a traits' `compute()` can name the
seeds of any graph of the axis). The mixes: arrivals with labels, departures (of unlabelled
vertices, the original's rule), mixed, an insertion and a deletion of one id in one batch, and
edges between present vertices (edges withheld from earlier arrivals). C7 refuses edge
deletions (`not_supported_error`), ids and endpoints out of range, re-insertions, ids listed
twice, a labelled vertex deleted in its batch and bad labels (`invalid_argument_error`) and a row
overflow (`capacity_error`); C9 checks the vertex and entry counts of `apply_summary`. Optional
traits members for an algorithm whose levels differ per field (AD20): `affected_deterministic`
(false: `affected` is left out of the counters), `compare_across_backends()` and
`deterministic_across_backends()` (C3, C12); a container axis may give C11 a batch valid after the
separate `g.apply()` (`stale_probe`). label_propagation runs two suites, `label_propagation`
(in_place) and the test-only tag `label_propagation_damped`, each the other's C10 partner.

**Undirected graphs** (0.2, ADR 0033). When `require()` sets `graph_properties::directed = false`
(`triangle_delta`), the kit generates undirected models: each edge once, as (u, v) with u < v, its
batches name such pairs, and the graph stores both directions. The checks that count edges or
`apply_summary` counters (C2's edge count, C7's skipped operations, C9's "applied + skipped ==
requested") count each stored direction, as `apply_summary` does. C10 builds the pair's graph
with both algorithms' requirements, so an algorithm paired with `triangle_delta` is checked on
undirected graphs too.

## Checks of code on several parts

A part is what one GPU does in a run on several GPUs (`cpp/src/framework/parts.hpp`;
{doc}`framework`, "Parts"; ADR 0131). Several parts can share one card, so C13 and C14 run up to
eight parts on a machine with one GPU. No registered algorithm runs on parts yet. The checks run on
a small one that exists only in the tests, a BFS over a split graph
(`cpp/tests/framework/split_bfs.hpp`): `dyng_parts_conformance_cuda_tests`. Fakes on the host show
without a GPU that each check fails for the error that it is there to find
(`cpp/tests/conformance/parts_agree_test.cpp`, in `dyng_conformance_registry_tests`).

An algorithm joins C13 and C14 when its traits have this member, for each graph type whose engine
runs on parts:

```cpp
template <typename graph_t>
struct parts_run {
  // compute(). One part per entry of `devices`; equal entries share a card. The engine starts its
  // checked kernels if options.checked says so. The graph lies on the sequential backend.
  parts_run(const std::vector<int>& devices, const part_options& options, graph_t g);
  void step(const edge_batch_view<V, W>& batch);  // update(); the batch view of the container
  void poison_scratch();                          // part_group::poison_scratch()
  snapshot take();                                // the whole result, collected from all parts
  std::vector<part_violation> violations();       // part_group::violations()
  std::vector<part_counters> counters();          // part_group::counters()
};
```

`step()` takes the batch view of the algorithm's container: `edge_batch_view<V, W>` for a graph
algorithm, `hyperedge_batch_view<V, W>` for one on hypergraphs.

C13 also reads the counters: one set per part, and no part counts bytes that it wrote for itself or
for a part that does not exist. C14 calls `poison_scratch()` before every batch, because the workspaces
that a part keeps still hold the values of the batch before, and one that nobody sent this time would
look sent. An array that the engine itself keeps is the engine's to look after: it puts the poison back
where a value is no longer valid.

A second card counts only if parts can lie on it (`usable_cards()` in
`cpp/tests/framework/parts_support.hpp`), so two visible cards without peer access are like one: the
tests compare the placements on the first card and pass. With `DYNG_TEST_REQUIRE_TWO_GPUS=1` that is a
failure. `ci/two_gpu.sh`, the step `two-gpu` of `ci/gpu_local.sh`, sets it and shows the tests both
cards.

**What each check finds.** No single one finds everything:

| Error | C13 | C14 |
|---|---|---|
| a value that was never sent to a part | if it changes the result | yes: a checked view finds the poison (`poisoned`), or the results with the two poisons differ |
| an access through a view that the array does not declare | not on one card, where the read gives the right value | yes: `not_declared`, with the name of the array |
| an index outside an array, through a view | if it changes the result | yes: `out_of_range` |
| a copy that was right once and missed a later change | yes: the result is wrong | no: the copy holds a real value |
| a raw pointer into the private memory of another part | **only if the two parts lie on different cards**: there the kernel ends with `cudaErrorIllegalAddress`. On one card it reads whatever is there, and that is the right value as soon as the owner has written it | the same |
| a raw access to a shared array against its declaration | only if the result is wrong: the shared memory is open to all parts, for loads and for stores | the same |
| an error in the order of an exchange, such as a missing barrier | by luck | by luck. C15 shows with delays that the tests see such an error when it happens |

A failure of C14 names the first refused access of each part, for example `not_declared: words[21],
owner part 1, reader part 0, 25 refused accesses`. The poison is found only in entries of 4 bytes and
more; for smaller ones the comparison of the two poisons remains. In a checked run the pattern (every
byte 0xA5) is a reserved value: an engine that stores it itself is refused at the next read.

In a run on two cards some parts still share one. The placements 0, 1, 0, 1 and 0, 0, 1, 1 put any two
of four parts on different cards once. Eight parts only alternate, so of those, two whose numbers
differ by an even number are never apart.

**Adding a broken exchange (C15).** Every rule of an exchange that the tests are said to guard gets a
build without it. `dyng_add_exchange_mutant()` in `cpp/tests/CMakeLists.txt` makes one:

```cmake
dyng_add_exchange_mutant(
  NAME lost_entry                             # CTest parts.mutation.lost_entry
  SOURCES framework/split_bfs.cu              # the engine, compiled again for this error
  TESTS dyng_parts_kit_objects                # C13 and C14 on this engine, compiled once
  DEFINE DYNG_MUTATION_PARTS_LOST_ENTRY       # without it: the control, which must pass
)
```

The control runs every test to its end, where an error stops at the first difference, so it takes the
longest. `SHARDS <n>` divides the tests of a control into `n` CTests that run side by side. A CTest
that gets no test fails.

1. Put the error into the engine under `#ifdef DYNG_MUTATION_PARTS_<NAME>`, as one line that is
   missing or different. Nothing else may depend on the macro.
2. The tests must run to their end and fail. A crash or a hang does not count. So the receiver checks
   every id before it uses it as an index, and every wait has a time limit. If an error would end the
   process in one of the checks, `FILTER` names the tests to run.
3. An error in the order must show every time and not by luck. The function compiles the engine with
   `DYNG_PARTS_TEST_DELAY=1` for every error and for the control, and the engine then waits at named
   points: before it writes the last entry of an exchange, and before it reads how many entries came.
   The first delay is much longer than the second. The thread that sends the header, and the one
   that clears the counts, does not wait and moves no entry, and neither do the other threads of its
   warp, which wait for each other without any barrier. The comment at the top of `split_bfs.cu`
   gives the reasons.
4. Plant an undeclared read in every engine. C14 cannot see whether an engine obeys
   `options.checked`; this error, which only the checked kernels refuse, shows it.
5. Run `ctest --preset dev-cuda -R '^parts.mutation' --repeat until-fail:20`. If an error survives
   one run, repair the delays or the test.

## Adding an algorithm

```bash
python3 scripts/new_algorithm.py dynamic_kcore --family fixed_point --backends seq,omp \
    --title "Dynamic k-core decomposition" --computes "k-core numbers"
# a hypergraph algorithm (ADR 0044): the template cpp/src/algorithms/_template_hypergraph
python3 scripts/new_algorithm.py my_motifs --container hypergraph --family aggregate_delta
cmake --preset dev -DDYNG_ALGORITHMS=dynamic_kcore
cmake --build --preset dev
ctest --preset dev -L dynamic_kcore
cmake --preset cpu-only && ci/docs.sh --update-api   # the new header joins the API baseline
ci/docs.sh --no-linkcheck                            # the API page builds (Sphinx -W)
```

`scripts/new_algorithm.py` copies `cpp/src/algorithms/_template` (its `README.md` lists the
placeholders and where each file goes), keeps the parts of the chosen family and backends, adds
the `add_subdirectory()` line, a CHANGELOG entry and the API reference page
`docs/api/cpp/<name>.md` (listed in the C++ API toctree), removes a `planned.toml` entry of the
same name, formats the C++ files and runs `regen.py`. The algorithm is green on the first build:
its `update()` applies the batch and recomputes from scratch (`stats.fallback_used` is true), and
the kit checks it from then on. The new public header is not yet in the API baseline, so the docs
check fails until `ci/docs.sh --update-api` adds it (as a `tracked` header; commit the baseline
with the algorithm). `--remove` undoes a scaffold: it deletes only an algorithm whose manifest
still carries the template's "scaffolded by scripts/new_algorithm.py" line (`--force` overrides)
and puts back the `planned.toml` entry the scaffold replaced. Names that cannot compile are
refused: C++ keywords, names already declared in `namespace dyng` (`engine`, `resources`, ...) and
the generated headers `version` and `config`. The public `compute()` and `update()` are inline
wrappers that `static_assert` the instantiated graph types with a plain-English message (the rule
of sssp and cycle_count since the M3 review), so an unsupported graph type fails to compile at the
call instead of failing to link; keep the trait `detail::<name>_supported_v` in step with the
explicit instantiations. The scaffold writes graph algorithms (`--container graph`, the default)
and hypergraph algorithms (`--container hypergraph`: the placeholder counts incidences, or labels
the components through hyperedges; its `update_traits` takes hypergraphs only,
`detail::is_hypergraph_v`), on the host backends; a CUDA backend is added by hand (graphs: the
pattern of the tutorial algorithms `dynamic_bfs` and `triangle_delta`, the passes as functors in
`engine.hpp`, run by the executors of `cpp/src/operators/`, one instantiation per backend file,
ADR 0033; hypergraphs: kernels over the internal row views of
`detail::hypergraph_access::views()`, as the kit's fakes in
`cpp/tests/framework/fake_hyper_kernels.cu`).

Then, in the order of PLAN Section 9.4: write `compute()` (the sequential static solve) and the
traits; make the update incremental in `problem.hpp` (the template card at its top names the hooks
of the family; {doc}`framework`), until the placeholder's `fallback_used` is gone and the kit is
still green; add backends; write the bindings, the CLI command and the example; fill the docs page
(the required sections of PLAN Section 9.5); register a benchmark; add the citation; open the pull
request with the checklist.

`ci/scaffold_check.sh` (CTest `scaffold.new_algorithm`, label `scaffold`; step `scaffold` of
`ci/check.sh`; job `scaffold` of `cpu.yml`) keeps the templates honest: in a throwaway copy of the
tree it scaffolds one graph and one hypergraph algorithm of each family and the tutorial's `my_bfs`
(with the files of
`examples/tutorial_algorithms/my_bfs/` put in, as {doc}`../tutorials/your_first_dynamic_algorithm`
has the reader write them), checks `regen.py --check`, the formatting and
`ci/github_meta_check.py` (the generated CODEOWNERS lines), builds every target of the subset
`-DDYNG_ALGORITHMS=<the probes and my_bfs>` (to which the build adds sssp; Debug, warnings as
errors, budgets on), runs their conformance kits, hand
cases and the registry test, runs the docs steps on the result (Doxygen with the coverage check,
`ci/docs.sh --update-api`, which must add only the probes' and my_bfs's headers to the baseline,
and the Sphinx
build with warnings as errors; skipped with a message when Doxygen or Sphinx is not installed),
removes them again and checks that nothing is left behind.
