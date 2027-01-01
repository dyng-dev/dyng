# Add an algorithm

This is the guide for adding a dynamic algorithm to dynG (PLAN Section 9.4). Each step names the
tool or page that does the work. For a first algorithm, follow the tutorial
{doc}`../tutorials/your_first_dynamic_algorithm` first: it walks through steps 3 to 5 with a
worked example (`my_bfs`, a dynamic BFS) from a fresh clone to a green conformance kit. The two
teaching algorithms of the library, {doc}`../algorithms/dynamic_bfs` (fixed point) and
{doc}`../algorithms/triangle_delta` (aggregate delta), are complete examples of every step on all
three backends.

Before you start, read {doc}`../concepts/update_model` (the three steps of every update) and the
framework guide's template card ({doc}`../developer/framework`).

## 1. Decide the family

| Your result is ... | Family | Example |
|---|---|---|
| a value per element (vertex, edge, hyperedge) that is iterated until nothing changes | `fixed_point` | `sssp` |
| a global count that a batch changes by what it destroys and creates | `aggregate_delta` | `cycle_count` |

The family fixes the hooks you fill in (the template card) and the invariants the framework
checks for you (I1-I9, {doc}`../developer/framework`).

## 2. Open a `new_algorithm` issue

The issue form asks for the problem, the update model, the family, the backends, the static
counterpart (`compute()`), the oracle (`compute` or a converged `reference`) and the paper. A
maintainer confirms the name: it says what is computed, never the paper's acronym (ADR 0004).

## 3. Scaffold it

```bash
python3 scripts/new_algorithm.py dynamic_kcore --family fixed_point --backends seq,omp \
    --title "Dynamic k-core decomposition" --computes "k-core numbers"
cmake --preset dev -DDYNG_ALGORITHMS=dynamic_kcore
cmake --build --preset dev
ctest --preset dev -L dynamic_kcore
```

The build adds `sssp` to the list by itself (the library's generators and the composition check
C10 need it). Everything is green on the first build: the placeholder `update()` applies the batch and
recomputes (`stats.fallback_used` is true), and the conformance kit C1-C12 runs on it
({doc}`../developer/conformance`, "Adding an algorithm"). `--remove` undoes the scaffold.

## 4. Write `compute()` and the test traits

`compute()` is the sequential static solve and the oracle of every later check. The traits
(`cpp/tests/algorithms/<name>/<name>_traits.hpp`) give the kit its graph types, generators, the
comparator, the oracle kind and the determinism level.

## 5. Make it incremental

Fill the hooks of `problem.hpp` (Tier A: framework operators) until the kit is green without the
placeholder's recompute. The kit tells you which invariant a wrong hook breaks (C1 to C12, C8 for
the steady-state budgets). The tutorial does this for a fixed-point problem; for an aggregate
delta, `triangle_delta` shows the `normalize` and the two `count` hooks with an ownership rule.

## 6. Add backends

OpenMP first, then CUDA: hooks with operators first, a fused engine only when a benchmark shows
the need (Tier B, the verbatim kernels of a port). The scaffold writes the host backends; a CUDA
backend is added by hand. The tutorial algorithms show the pattern that serves every backend from
one source: each pass is a `DYNG_HD` functor in the algorithm's `engine.hpp`, run by an executor
of `cpp/src/operators/` (sequential, OpenMP, CUDA), and `sequential.cpp`, `openmp.cpp` and
`cuda.cu` are one instantiation each ({doc}`../developer/framework`, "Writing hooks with
operators"). Add `cuda` to the manifest's `backends` and `CUDA_SOURCES cuda.cu` to the
algorithm's `CMakeLists.txt`; the kit then runs in the `gpu` conformance executable too.

A synchronous call on cuda has finished its work when it returns, and also when it throws (ADR
0133). `run_update()` and the enactors see to the exceptions of the calls that go through them; any
other call that puts work on the device starts with `drain_on_exception`
(`core/drain_on_exception.hpp`), and every call ends with a wait unless it has waited for its last
work already. Add `compute()`, `update()` and the members of the result that copy to `scenarios()` in
`cpp/tests/algorithms/algorithm_threads_test.cpp`, which checks both; it fails for an algorithm with
a cuda backend that is not there. It does not notice a missing engine: add the calls of a new engine
too, one for each way through it that allocates or waits elsewhere.

## 7. Bindings, CLI and example

- **The native binding**: `python/bindings/<name>.cpp` binds the `options`, `stats` and `result`
  of the algorithm and its `compute()` / `update()` for every graph type the algorithm supports
  (the files `sssp.cpp` and `cycle_count.cpp` are the models: results live in a
  `result_holder`, arrays are exported with `export_array()`, every native call runs through
  `without_gil()` and takes the holders' locks; `common.hpp` explains the rules). Register the
  `bind_<name>()` function in `module.cpp`, and the result type in `update.cpp` when
  `dyng.update()` should accept it.
- **The typed module**: `python/dyng/<name>.py` with `Options` (a dataclass with the C++ field
  names and defaults; `python/tests/test_api_surface.py` compares the defaults with the native
  ones), `Stats`, `Result` (arrays as `dyng.Array` through `_result_array()`) and `compute()` /
  `update()`, the names mirroring the C++ ones; import it in `python/dyng/__init__.py`.
- **The stubs**: `python scripts/regen.py --stubs` regenerates `python/dyng/_core.pyi` (the CI
  check is `--stubs --check`); `ci/python.sh` also runs `mypy --strict` over the typed layer.
- **The command**: `dyng <name> compute|update` in `python/dyng/cli/_algorithms.py`
  (`add_<name>()`, registered in `python/dyng/cli/__init__.py`). Its flags are generated from
  `Options` (`add_option_flags()`), so every field gets a kebab-case flag; outputs use the
  original's formats through `dyng.io`. Document it in `docs/api/cli.md` (a test checks that
  every flag is mentioned) and compare it with the original's outputs in
  `python/tests/test_cli.py`.
- **Examples**: `examples/cpp/<name>_update.cpp` and `examples/python/<name>_update.py`, run by
  CTest and `python/tests/test_examples.py`.

## 8. The documentation page

`docs/algorithms/<name>.md` with every required section (PLAN Section 9.5): what it computes, the
update model and its hooks, the stages and their paper regions, graph requirements, backends,
determinism, the oracle, parity with the original (for a port), performance, and the citation.
The public header follows the Doxygen conventions (`@backends`, `@determinism`, `@paper`,
`@guarantee`; `ci/docs.sh` checks them) and, once reviewed, its declarations enter the API
baseline ({doc}`../developer/api_review_checklist`, "Updating the API baseline").

## 9. Benchmark it

A published algorithm gets a paper suite (`benchmarks/paper/<suite>.yaml`, run by
`parity/bench_suite.py`) and its timed regions (`parity/timed_regions/<name>.toml`).
Micro-benchmarks (nvbench / Google Benchmark) are planned for a later release; there is nothing
to register yet.

## 10. Credit

The BibTeX entry in `docs/references.bib` (and the manifest's `cite`, which feeds
`dyng::citation()`), the `CITATION.cff` reference, the CHANGELOG entry.

## 11. Open the pull request

With the pull-request checklist and, for a new public header, the API review checklist. Choose the
maturity in the manifest: `experimental` is fine for a first merge.

## Porting research code instead

A port follows the same steps from the other side: first the original is pinned and
cross-checked, then ported verbatim behind the hooks, then proved equal to it by the parity harness
(PLAN Section 6.3; {doc}`run_parity`). The guide is {doc}`port_research_code`.
