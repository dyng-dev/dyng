# ADR 0122: The engine `lean`: one name, its refusals, its hooks and how it reads rows

- **Status:** Accepted (2026-12-24, by the author's merge of pull request #30, `d0321c2`; GOVERNANCE.md,
  approvals log). `dyng::engine::lean` joins a frozen enumeration and becomes a public option of six
  algorithms, and names are the author's decision (GOVERNANCE.md, "Delegation of technical ADRs").
  So is item 9, how ADR 0024 is read while the lean engines land: it concerns a protocol. The other
  items are technical. The amendment of 2026-12-25 ("What the first lean engine showed", at the end) is
  accepted, too (2026-12-29, by the author's merge of pull request #33, `810abfa`).
- **Date:** 2026-12-22 (amended 2026-12-25)
- **Deciders:** S M Shovan (the name and item 9); the rest prepared by the AI assistant
- **Builds on:** ADR 0017 (engine selection before any change), ADR 0026 (the engine choice and
  `engine::operators`), ADR 0022 (the conformance kit), ADR 0024 (dynG against dynG), ADR 0020 (the
  resident device graph).

## Context

The CUDA engines of 0.4 are ports of research codes, and they buy time with memory: an engine
stores rows that can be derived from the graph (the in-edges beside the out-edges, the line graph of
a hypergraph, a second copy of the graph while a batch is applied). On a large graph these rows, not
the graph, decide whether an update fits on the card. An engine that stores none of them is useful
beside the existing ones, for every algorithm that has a CUDA backend with this option: `sssp`,
`mosp`, `cycle_count`, `triad_count`, `label_propagation` and `hyper_sssp`.

Such engines will come one algorithm at a time. What they share has to exist before the first one:
the name a caller writes, what the other five answer meanwhile, the place in the framework where a
third engine runs, the tests that compare it with the engines that exist, and one way to read rows
that does not tie an engine to the storage of today.

Two facts of the code shape the decision. The framework's choice of an engine returned a value it
did not know unchecked, and the enactor then ran the operators engine (or the fused one), so a new
value would have run another engine without a word. And an update sees two graphs, G_t and G_{t+1}
(invariant I1), which today means two sets of rows, one of the derived copies this engine is to
avoid.

## Decision

1. **One name for all six.** `dyng::engine::lean`, appended to `enum class engine` (value 3),
   `"lean"` in Python and on the command line. It names a property, not an algorithm: the engine
   stores no derived rows and trades time for memory. What each lean engine keeps besides the graph
   is on its algorithm page.
2. **It never changes a result.** A lean engine gives what the other engines of the algorithm give,
   after every batch: the same bytes for `sssp`, `mosp` and `hyper_sssp` (distances and lowest-id
   parents), equal counts for `cycle_count` and `triad_count`, and for `label_propagation` what its
   schedule promises between engines. The option is a choice of resources, not of semantics.
   Conformance check C4 compares it like the operators engine.
3. **Refusals.** Until an algorithm has a lean engine, `compute()` and `update()` on cuda with
   `engine::lean` throw `not_supported_error` before anything changes: the graph, its version and
   every result stay as they were, no result is poisoned, and the next update may use another
   engine. The message names the call, the algorithm and the engines that exist. In a
   `dyng::update()` of several results one that asks for `lean` refuses for all. `set_options()`
   accepts the value, as it accepts every value of the enumeration; the next cuda `update()`
   refuses. The host backends ignore the option, as before. An algorithm whose lean engine cannot
   take some input (a layout, a parameter) refuses that input in the same way and at the same time,
   before the commit.

   A value outside the enumeration (a cast integer) is an `invalid_argument_error` wherever an
   algorithm reads the value. `cycle_count`, `triad_count` and `hyper_sssp` check it with their
   other options on every backend, as before. `sssp` and `mosp` now check it on cuda in
   `compute()`, `update()` and `mosp::result::from_arrays()`, and `label_propagation` in
   `update()`: there it used to run the operators engine. Not checked, as before: `set_options()`
   and the host backends of these three, and `label_propagation::compute()`, which runs the same
   kernel for every engine.
4. **`engine::automatic` stays what it is.** It never resolves to `lean`, also not where the fused
   engine cannot run. Whether a lean engine becomes the default of an algorithm is decided in a
   release review, with that algorithm's readings of time and memory.
5. **Gates name their engine before a default changes.** The paper engines stay in the library and
   selectable as `engine::fused`: they are what the parity gates measure. A gate that runs the
   default would silently measure another engine on the day the default changes, and today most of
   them do:
   - every cuda suite in `benchmarks/paper/` runs the default. Only the `mosp` suite writes it down
     (`ipdps25_dynamosp_mosp.yaml`, `engine: automatic`), and `parity/bench_suite.py` reads and
     passes that field for `mosp` alone;
   - the compat programs of `sssp` and `mosp`, `label_propagation` and `hyper_sssp` start from
     `automatic`. Those of `cycle_count` and `triad_count` have no option for the engine;
   - the configuration `cuda` of `parity/compare.py` and the `hyper_sssp` replays of the release
     certificate (`--cuda-engine automatic`, `docs/developer/release.md`) mean the ported kernels
     and say "default". The `label_propagation` replays do name their engine (`cuda-fused`).

   So before the default of an algorithm changes, its suite, the suite checker, its compat program
   and its certificate commands must name `fused`. Nothing of this is touched here, because
   committed records carry the values of today: a suite and its records change together.
6. **Hooks of the framework.** A problem brings a lean engine as two optional hooks,
   `enact_lean(ctx, new, applied, stats)` for `update()` and `compute_lean(ctx, new, stats)` for
   `compute()`, twins of `enact_fused` and `compute_fused` with the stage `<algo>.enact_lean` and
   `engine_used = lean`. The engine is chosen before the commit, as every engine is. `engine::lean`
   without the hook is refused there, behind the algorithm's own check. A problem with a lean hook
   must provide `select_engine` (a compile-time check), because `automatic` never chooses it. An
   aggregate-delta problem still counts its subtraction on G_t and reads the choice from the
   context. `docs/developer/framework.md` has the details.
7. **How a lean engine reads rows.** Only through `cpp/src/util/row_access.cuh` (internal, namespace
   `dyng::detail`). A *rows type* answers four questions about the storage behind it: the positions
   of a row (`row(v)`), the neighbour id of an entry (`id(e)`), whether the running batch marked the
   entry (`marked(e)`), and whether the entry is in the graph the reader asks for
   (`visible<pass, view>(v, e)`). Two searches, `row_lower_bound` and `row_find`, are written once on
   top of it. The contract:
   - *Two passes, three graphs.* An update deletes, then inserts. The rows of the deletion pass
     hold G_t and a mark says "deleted"; the rows of the insertion pass hold G_{t+1} and a mark
     says "inserted". The unmarked entries are the same graph in both passes, the *kept graph*: G_t
     without the deletions, which is G_{t+1} without the insertions. A reader of the deletion pass
     can ask for the old graph or the kept graph, a reader of the insertion pass for the new graph
     or the kept graph.
   - *A pass cannot show the graph of the other one.* Its rows lack the edges that only the other
     graph has, and an edge that the batch deletes and inserts again
     (`apply_summary::cancelled_pairs`) is in both graphs although both passes mark it. The answer
     would be the kept graph under another name, so asking for it does not compile. An engine that
     needs both graphs reads each in its pass.
   - *The marks come from a normalized batch:* a deletion names an edge of G_t, an insertion an
     edge that G_t lacks or that the batch deletes too. This is what Step 0 of
     `batch_semantics::as_sets` leaves; under other semantics an engine brings its changes into
     this form first.
   - *`visible` and `row_find` name the pass and the view* as template arguments, so a kernel that
     asks them says what it takes a mark for. `marked(e)` is the raw mark, and its caller has to
     know the pass; it is there for engines with an ownership rule.
   - *The rows are sorted by id* for the two searches, and an id occurs once in a row. The searches
     compare ids; a mark does not take part in the order.
   - *Nothing writes to a row while a kernel reads it through the accessor.* The device reads are
     read-only loads.
   - *Weights are separate columns*, read at the position the accessor gives.
   - *Ownership is not part of it.* Which change of the batch an entry belongs to is looked up in the
     sorted list of changes, because not every storage has room for an id per entry.
   - *An engine takes the rows type as a template parameter.* Another storage becomes another rows
     type with the same members, and no engine changes for it.
8. **Two rows types for the storage that exists.** `compact_rows` reads a compact CSR without
   marks: a graph that no batch changes, or all of the graph that a pass holds. It cannot tell
   which entries a batch changes, so it has no `marked()` and refuses the kept graph at compile
   time. `marked_compact_rows` adds one change id per entry; an entry is marked if a change is
   named there. For a batch under `batch_semantics::as_sets` on a graph with 32-bit vertex ids such
   arrays exist today: `mark_normalized_deletions()` makes one over the resident G_t, and
   `device_graph::insertion_ids` is one of G_{t+1}, but only after a batch that was merged on the
   device, which also requires a graph without weight columns. After every other batch the graph is
   uploaded again and `insertion_ids` is empty: every graph of `sssp` and `mosp`, for example.
   There an engine marks the entries of its changes itself before it reads the pass, as
   `cycle_count` does today. For storage that keeps the mark in the entry the header defines the
   word, the id in bits 0 to 30 and the mark in bit 31. It defines no such storage.
   `util/device_csr.cuh` and `util/slack_rows.cuh` stay with the engines that use them, whose code
   does not change.
9. **ADR 0024 while the lean engines land.** Each of these changes adds an engine beside others that
   must not move. Such a change reads, with the complete protocol of ADR 0024 (layouts, modes, the bar
   of 1.02, the longer reading), the regions whose code or host path it touched. A region whose device
   code is identical (`parity/sass_identity.py --all`) and whose host path is unchanged needs no
   reading. The whole set is read before a release, as before. This narrows when a region is read, not
   how: no bar, no protocol and no gate against the originals changes.

## Consequences

- `enum class engine` is a frozen declaration and grows by one value, so the pull request carries the
  label `api-change` and a CHANGELOG entry. A `switch` over the engines without a `default` gets a
  compiler warning.
- No algorithm gains or loses anything yet. The first lean engine removes its own refusal and its own
  case of `cpp/tests/algorithms/lean_engine_test.cpp`; C4 and C8 of the conformance kit then run on it
  without a change to the kit.
- The accessor is tested without a GPU, because its header also compiles for the host: against a
  host model on every rows type, with eleven planted errors that the tests must find (CTests
  `row_access.mutation.*`), and with a storage of the tests' own (gaps between the rows, the mark
  in the entry) that shows that the searches do not depend on the layout. Set batches with edges
  that they delete and insert again are applied to a graph, and what each view shows is compared
  with the graphs before and after the batch. The same checks run in device kernels, there with the
  arrays that the device apply leaves. The questions that must not compile are tests as well
  (CTests `row_access.static_assert.*`).
- The accessor must cost nothing. `cpp/tests/util/row_access_probe.cu` holds three pairs of kernels,
  one through the accessor and one with the loop written by hand, each for 32 and 64-bit offsets.
  Built with nvcc 13.1 for sm_86 (preset `parity-cuda`), the two kernels of every pair are the same
  instruction for instruction, once names and addresses are taken out: 80 and 96 instructions for the
  sum of a row, 48 and 56 for the binary search, 96 and 128 for the sum of the unmarked entries.
- `triad_count` and `hyper_sssp` have no tool that times two dynG builds against each other. Until one
  exists, a change of theirs is shown harmless by identical code only, and the full set of readings
  before a release does not cover them in this form.

## Alternatives

- *A name per algorithm* (`join`, `scan`, ...) would describe the method, which a caller cannot act
  on, and would add up to six values to a frozen enumeration.
- *An option of its own* (`store_derived_rows = false`) could contradict `cuda_engine`: every
  combination of the two would need a meaning.
- *Falling back to another engine with a warning* instead of refusing: a caller who asks for less
  memory would run out of it, on the graphs where it matters.
- *One array of rows for both graphs of a mixed batch*, the union of G_t and G_{t+1} with a mark of
  two bits (deleted, inserted, both). It would show either graph at any time, but it needs storage
  that holds the deleted and the inserted entries together, which a compact CSR does not, it halves
  the ids that fit beside the mark, and an update has two passes anyway (invariant I1).
- *Views `old_graph` and `new_graph` in both passes*, with the unmarked entries as the graph that
  the rows do not hold. This is right for a batch that only deletes or only inserts. For a mixed
  batch it loses edges without a word, and for an edge that is deleted and inserted again it denies
  an edge that both graphs have.

## Amendment of 2026-12-25: what the first lean engine showed

`cycle_count` has the first lean engine (cuda, cycles of up to 5 vertices). Two sentences above do
not fit it as they stand, and two rules were missing.

1. **"Trades time for memory" (item 1) is not part of what the name promises.** The property is that
   an engine stores no derived rows *between* updates. During an update the lean engine of
   `cycle_count` collects in-neighbours, and at a bound of 5 it makes the in-rows of the whole graph
   as scratch. So its scratch memory is that of the fused engine or more, never less, and it is
   often faster and sometimes slower (`docs/algorithms/cycle_count.md`, Sections 4 and 5).
   `automatic` still never picks a lean engine: which of the two costs less, in time or in memory,
   is a question per algorithm, bound and batch, and its page answers it. The texts that carried the
   sentence (the changelog, the update model, the framework page) now say this.
2. **A limit can depend on the batch (item 3).** `cycle_count` learns the length that it has to
   count from the vertices that the batch names, so it refuses in `normalize` and not in
   `begin_update`. That is before the commit too, and the graph and every result stay as they were.
3. **A lean engine is a kernel group of its own**, `<algo>_lean` (ADR 0109 part B, which has one
   group per algorithm). A group is loaded as a whole when a process first uses one of its kernels.
   With the lean kernels in the group of `cycle_count`, every process that counts cycles on cuda
   loaded 159 kernels instead of 70, also with the fused engine, which took about 3.5 ms more, once
   per process. Now a process loads them when it computes a result for the lean engine, or at its
   first lean update. The test
   `KernelGroupsOfCycleCount.OnlyAnUpdateWithTheLeanEngineLoadsItsKernels` checks it.
4. **A new engine does not move the code of the others within a cache line.** The linker puts the
   cold code and the start-up code of all objects in front of the ordinary code of the library. So
   the objects of the lean engine moved the unchanged code of the graph reader, the graph and the
   other algorithms by 32 bytes modulo 64. In the golden case `update/DD_k4_25000_25000_s1` on
   OpenMP, making the random batch then took 48.1 ms instead of 46.4 ms. The object
   `cpp/src/core/code_start.cpp` is linked first and puts the start of the ordinary code on a
   64-byte boundary, where it was by chance before; with it the batch took 46.6 ms. The reader took
   7 to 8 % more micro-operations from the slow decoder and takes as many as before with the object,
   but its time did not differ measurably. This is not one of the alignment flags that the roadmap
   defers: every other object file is the same with and without it. Code behind an object that
   changes its size still moves. The test `code_start` looks at the library.
