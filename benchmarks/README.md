# Benchmark suites and release certificates

This directory holds the benchmark-suite records of the papers whose code dynG ports (PLAN
Section 8.5) and, per release, the committed results: the performance gates against the pinned
originals (PLAN Section 8.6) and the parity certificate (PLAN Section 8.3). The scripts that use
them live in `parity/`: `parity/bench_suite.py` runs a suite through the A/B harness and
`parity/certify.py` writes the certificate.

```text
benchmarks/
  paper/<suite>.yaml          one machine-readable suite per paper and algorithm
  results/<version>/          what a release commits: the suite summaries, the compacted harness
                              records, the golden replays, the checks, parity.json, README.md
```

## The suites

| Suite | Algorithm | Paper | Readings |
|---|---|---|---|
| `paper/ipdps25_dynamosp_sosp.yaml` | `sssp` | DynaMOSP (IPDPS 2025, TPDS 2025): the per-objective SOSP update | roadNet-PA, roadNet-CA, rgg_n_2_20_s0, road_usa; K = 3, U[1, 100] seed 12345, source 0; 50K safe / 50K unsafe / 10K local batches (seed 777); OpenMP (28 threads pinned) and CUDA (boost clock lock) gated; CUDA at default clocks recorded; device memory |
| `paper/ieee_tc_dyntrucy.yaml` | `cycle_count` | TruCy / DynTruCy (IEEE TC) | DD, GitHub, Twitch, COLLAB; static k = 3..7, updates 25K+25K (DD also 50K and 100K), seed 1; OpenMP (56 threads) and CUDA (boost lock; the COLLAB update at the base lock, ADR 0021) gated; CUDA at default clocks recorded; device memory |
| `paper/ipdps25_dynamosp_mosp.yaml` (0.2) | `mosp` | DynaMOSP (IPDPS 2025): the MOSP update, the K per-objective updates plus the combined graph and its SOSP | the same four graphs, inputs and batches as the sssp suite (K = 3, default preferences); "(a) compute" (<= 1.05x) and "(b) end to end" (<= 1.10x, every output file written by both sides, as the originals' `bench/run.sh`) against the unpatched `bin/mosp` of MOSP-OpenMP@c352151 (28 threads pinned) and MOSP-CUDA@e220ee2 (boost clock lock); CUDA at default clocks recorded; device memory (`perf_ab.py memory --mosp`, <= 1.05x); the per-objective updates, the combined step and the path costs reported |
| `paper/ipdps26_escher.yaml` (0.3) | `triad_count` | ESCHER (IPDPS 2026): the dynamic h-motif counts of ESCHER-GPU@abcf9b2's `build/main` | coauth-DBLP (SHA-256 pinned) and syn1M / syn2M (A's generator parameters, the rows' SHA-256 per seed); 3 consecutive 50K batches, seeds 1-3; `update` of each batch and the full count (<= 1.05x) and end to end (<= 1.10x) against the unpatched `build/main`, all at the base clock lock (ADR 0021; the boost probe did not hold), 11 rounds on coauth-DBLP, 21 on syn1M / syn2M; default clocks and the 100K / 200K coauth batches recorded; the sub-stages and host syncs reported |
| `paper/ics26_dynlp.yaml` (0.4) | `label_propagation` | DynLP (ICS 2026): binary harmonic label propagation under vertex batches, as LabelPropagation-CUDA@a276a3a's `bin/dynLP` computes it | the original's configurations 50k, 500k, 5m, 5m1 and 50m, generated in-process by both sides (pinned by the golden set `label_propagation_generator`'s digests); on the damped schedule `update[sum]` (<= 1.05x) and `end_to_end` (<= 1.10x) of 50k / 500k (21 rounds) and 5m / 5m1 (11 rounds) at the boost lock the baseline recorded, and `device_memory` (the Nsight Systems peak, D1; <= 1.05x; GPU 1 in a GPU1-QUIET window), against the unpatched `bin/dynLP`, `CUDA_MODULE_LOADING=EAGER`; the in_place schedule, the default clocks, the ncu kernel table and the 50m readings (3 rounds damped, one in_place, at base) recorded; **`release-damped-50m`**, AD4's release-only 50m `update[sum]` gate (5 rounds at base, `--noGraphFiles` on both sides), read once per release with `--release-only` |
| `paper/ia3_hsosp.yaml` (0.4) | `hyper_sssp` | H-SOSP (IA3 at SC 2026): the dynamic shortest hyperpaths of MOSP_ESCHER@4b86159's `bin/hsospBench --hg` | coauth-DBLP and coauth-MAG-Geology (the golden set's digests), the hyperedge and vertex batch kinds at 25K, 50K, 100K and 200K (16 paper configurations, 3 batches each, replayed from the golden set); per batch `maintain`, `sosp_update`, `static`, `dynamic_comparable` and `dynamic`, and `load_plus_dynamic` end to end, against the unpatched `hsospBench` at the base lock (21 rounds; a 3-round boost probe per dataset recorded); `device_memory` (the nsys peak) and `graph_memory[build|b1..b3]` (B's graph_mb scope, in bytes), <= 1.05x, GPU 1 in a GPU1-QUIET window; the default clocks and the ncu kernel table recorded |
| `paper/tkde26_escher_plus.yaml` (0.3) | `triad_count` | ESCHER+ (TKDE 2026): the memory of the dynamic hypergraph and its counter; StatHyper's triad types | the same inputs; `store_memory` (dynG's store bytes against A's `deviceBytes()` after the build and every batch on coauth-DBLP, at A's two print points on syn1M / syn2M) and `device_memory` (the Nsight Systems peak of live allocations of both whole processes, decision D1), each <= 1.05x; the footprint, the peak's NVTX range and the triad bytes during `hypergraph.apply` recorded; types 1-3 on coauth_b50k_s1 and the memory at 100K / 200K batches recorded |

The mosp suite reads the gates M7 took (`parity/results/M7.md` sections 6 and 8) and is required
in every certificate from 0.2.0 on; the per-objective update alone stays in the sssp suite. The K
sweep of the TPDS 2025 extension (roadNet-CA widened to four objectives, `tpds25_dynamosp`) is
reported, not gated (M7.md section 5), and listed under `deferred` in the mosp suite; the temporal
datasets of DynTruCy (CollegeMsg, email-Eu-core, time-window mode) come with the temporal modes in
0.4 (listed under `deferred` in the suite). The two ESCHER suites read M9a's gates
(`parity/results/M9a.md`, the gates; ADR 0056) and are required in every certificate from 0.3.0
on, with the triad replays of every backend of the golden set's coverage table; ESCHER-GPU's
repository does not say which of its readings are ESCHER's and which ESCHER+'s, so the split
(timing gates in `ipdps26_escher`, memory gates and the recorded type and batch-size readings in
`tkde26_escher_plus`) is ours (ADR 0056). The DynLP suite `ics26_dynlp` reads M10a's gates
(ADR 0078; the author's decisions AD2-AD4 of 2026-10-28) and the H-SOSP suite `ia3_hsosp` M11a's
(ADR 0093; HD3-HD7); both are required in every certificate from 0.4.0 on. `ics26_dynlp`'s
`release-damped-50m` is the one release-only reading (AD4): `bench_suite.py plan`, `run` and
`summarize` leave it out unless `--release-only` is given, and its `release_gate` says whether the
certificate requires its row (`gated`) or shows it as recorded only (`recorded_only`, allowed only
when its 5 rounds take more than 2 h or more than 30 % of them are rejected, with the reason).

**rgg's unsafe50k batch equals its safe50k batch.** The original's `--safe` filter
(`filterUnsafeDeletions` of MOSP-CUDA@e220ee2) drops only the deletions that make a vertex
unreachable from the source, and none of the 25,000 seed-777 deletions of `rgg_n_2_20_s0`
(average degree about 13) does, so both directories hold byte-identical files (the same digests
in both suite files). The rgg unsafe50k readings of the sssp and mosp suites repeat the safe50k
ones and are not independent coverage of disconnecting deletions; on roadNet-PA, roadNet-CA and
road_usa the safe batch keeps 23,201, 23,319 and 21,884 of the 25,000 deletions. A disconnecting
rgg batch would be a new reading of a later suite.

## The suite format

A suite is YAML (schema 1). `parity/bench_suite.py validate` checks every key below, and checks
the file against the harness it drives, so the suite cannot silently describe something else than
what is measured.

| Key | Content |
|---|---|
| `suite`, `title`, `algorithm`, `paper` | the name (equal to the file name), what is measured, the paper and its scope |
| `harness` | the harness entry (`perf_ab.sssp`: `parity/perf_ab.py run` or `memory`; `perf_ab.mosp`: `parity/perf_ab.py mosp` or `memory --mosp`; `perf_ab.cycle_count`: `parity/perf_ab.py cycle_count run` or `memory`), the input root, the compat executable, the build presets (`parity`, `parity-cuda`), the region map |
| `graph` | sssp, mosp: K (`num_weights`), the weights' distribution and seed, the source; mosp: the preferences (`default`, all 1, the only ones the harness runs) |
| `datasets` | name, `source` (collection, id, URL), `recipe` (how the inputs are made from the source), `sha256` (one digest, or a map file -> digest relative to the input root); triad_count's synthetic datasets: `generator.parameters` (A's `n m r1 r2`) and `sha256` per seed (`s1`, ...: the rows as the golden set stores them) |
| `batches` | name, generator, sizes, `seed` (and the harness's directory for sssp and mosp); triad_count: `seeds` (the seed is the case's) and `batches` per process |
| `cases` | cycle_count: task, dataset, k, batch; the harness names a case `<dataset>_k<k>[_<D>_<I>_s<seed>]`; triad_count: a reading's `cases` are groups of the golden set `triad_count_escher_gpu`, `<dataset>_b<size>_s<seed>`, and its `patterns` A's executables (`main` = h_motif, `type1`..`type3`) |
| `backends` | threads, GPU, scopes, environment, and the baseline each backend is compared with; mosp: the CUDA engine (`engine`, `perf_ab.py mosp --cuda-engine`; `automatic` is the fused engine on the RTX A5000) |
| `runs` | sssp, mosp: alternating rounds per dataset (`default`, or per dataset); cycle_count: per reading |
| `metrics` | each gated region of `parity/timed_regions/<algorithm>.toml`, per backend: the original's timer and the dynG profiler stages it sums, and its gate kind (`compute`, `end_to_end`, `memory`, `none`) |
| `baselines` | the pinned originals (commit equal to `parity/references.toml`, variant `unpatched`) |
| `tolerance` | PLAN 8.6: `compute` 1.05, `compute_short` 1.10 below `short_region_ms` 10, `end_to_end` 1.10, `memory` 1.05 |
| `readings` | one harness invocation per dataset (sssp, mosp) or per case list (cycle_count): `kind` run or memory, backend, `clocks` (CUDA: `boost`, `base`, or `none` = default clocks), runs, `gated` (a default-clock reading is recorded and never gated, ADR 0018) |
| `paper_reference` | informational: the paper's published numbers |

`validate` requires, among others: every gated region of the region map is a metric with the same
gate and the same profiler stages; the baselines are the pinned unpatched commits; the
tolerances are the ones the harness applies; every case of a reading is a case of the harness and
of the suite; a default-clock reading is not gated.

## Running a suite

The protocol is the one of PLAN 8.6 and `parity/README.md`: parity presets; the originals built
from the unpatched `git archive` copies; every timing under the exclusive lock
`$DYNG_SCRATCH/perf.lock` (the harness takes it itself); medians of alternating rounds; the
contamination monitor repeats disturbed rounds; outputs compared in every round; CUDA on GPU 0
with the clocks locked for the whole A/B (ADRs 0018 and 0021), the default-clock reading
recorded next to it.

```bash
source scripts/dev_env.sh
parity/build_reference.sh                       # the pinned originals (unpatched + patched)
for g in roadNet-PA roadNet-CA rgg road_usa_g; do parity/perf_ab.py prepare --graph $g; done
cmake --preset parity && cmake --build --preset parity
cmake --preset parity-cuda && cmake --build --preset parity-cuda
parity/bench_suite.py validate benchmarks/paper/*.yaml
parity/bench_suite.py plan benchmarks/paper/ieee_tc_dyntrucy.yaml        # the commands, not run
parity/bench_suite.py run benchmarks/paper/ipdps25_dynamosp_sosp.yaml --version 0.1.0rc1
parity/bench_suite.py run benchmarks/paper/ieee_tc_dyntrucy.yaml --version 0.1.0rc1
parity/bench_suite.py run benchmarks/paper/ipdps25_dynamosp_mosp.yaml --version 0.2.0rc1
```

`run` first checks the SHA-256 of every input against the suite (`--no-verify-inputs` skips it),
then runs each planned command; `--skip-existing` resumes an interrupted execution, and
`--build-root` points at another checkout's build trees (for example a clean clone of the release
commit). The full records go to `$DYNG_SCRATCH/runs/bench/<version>/`, with the log of every
command (`<suite>.log`); `run` never replaces a record that exists (`--skip-existing` keeps it,
`--force` replaces it; to take a reading again, move its record to `superseded/` first).
`--readings`, `--datasets` and (sssp, mosp) `--batches` select a part, `--runs` overrides the
rounds (at least 5), and `--keep-contaminated` (sssp, mosp) makes a **diagnostic** execution for a
machine too busy for a gate run (the harness keeps and flags the rounds its contamination monitor
would repeat; the summary lists them under `contaminated`, and refuses such a record in any other
execution): such a **narrowed** execution is summarized as `<suite>.partial.json` and only into an `--out` outside
`benchmarks/results/` (a release's summary is the whole suite's; after taking readings again, run
`summarize` for the whole suite). The harness records name the NVIDIA driver and the CUDA driver
API version, and the inputs as measured: the sssp harness hashes every input file when a run
starts, the cycle_count harness hashes the datasets in the measuring process. `summarize` (run at
the end of `run`, or on its own) writes to `benchmarks/results/<version>/`:

- `<suite>-<reading>[-<dataset>].json`: each harness record, compacted (the per-round
  machine-monitor windows are dropped; the samples, verdicts, rejected rounds and clock checks are
  kept; the record names its full copy);
- `<suite>.json`: every reading with its regions (original and port medians, ratio, gate,
  verdict), the commits that were measured, the driver each record names, when the execution
  started, the inputs check and the verdict.

The summary re-derives every gate from the suite's tolerances and fails if a record's gate,
reference commit or variant, input digests, clock lock or build preset differ from the suite, if
a record is of another algorithm or other batches than the suite's (a mosp record must say
`mosp`: an sssp record of `perf_ab.py run` or `memory` without `--mosp` has the same shape), if a
mosp record has another K, other preferences or another CUDA engine, did not write the output
files, or has `invalidated` counts that differ between the two sides in a round, if
a gated reading is missing or incomplete, if a gated region exceeds its gate or is provisional
(a region under 10 ms read with fewer than 20 rounds), or if the inputs of a record are not
verified. A record's inputs are verified by the digests the harness took while measuring; a
record without such digests (the sssp records of 0.1.0rc1, whose digests are the ones
`perf_ab.py prepare` wrote; the memory records of 0.1.0rc1) is verified only if every input file
hashes to the suite's digest now **and** has not been written or replaced (modification and
status-change times) since the execution started, the first command of `<suite>.log`. It lists, without failing (PLAN 8.6:
flagged, not failed), the runs the OpenMP cycle_count harness flagged for foreign CPU load above
its threshold (the other harnesses repeat such rounds); a reading with flagged runs is read again
on a quiet machine before a release.

## The release certificate

PLAN 10.3 steps 1-3 (`docs/developer/release.md`) end in `benchmarks/results/<version>/`:

1. **The golden replays** (`parity/compare.py ... --json benchmarks/results/<version>/parity-<set>-<backend>.json`):
   every golden set of `parity/goldens.toml` on every backend it covers (sssp: sequential, OpenMP
   and CUDA; the cycle_count CPU corpus `--full`: sequential and OpenMP; the cycle_count CUDA
   corpus: cuda, cuda:resident, cuda:int64). From 0.3 also ESCHER-GPU's triad goldens
   (`triad_count_escher_gpu`): `parity/compare.py triad_count --backend <b> --counter algorithm
   --mode both --certificate benchmarks/results/<version>` for every backend of the set's
   coverage table (`goldens.toml`, decision D6: cuda every case, sequential make-test and the
   syn100k grid, openmp also the syn1m seed-1 grid and coauth_b50k_s1 for type1 and type2), by
   key and by content, covering every case the table lists (all four patterns); a replay with the
   oracle counter, a planted defect or `--no-coverage` does not count. A 0.1 or 0.2 certificate
   lists the set without requiring it. From 0.4 also LabelPropagation-CUDA's golden sets, each
   replayed and then converted (`parity/compare.py label_propagation <kind> ... --json <record>`,
   then `parity/compare.py label_propagation certificate --kind <kind> --from <record> --out
   benchmarks/results/<version>`): the generator on sequential, the stage trace on sequential
   and cuda (every case of P+), damped and hub from a parity-cuda build (`--config cuda-fused`),
   IrLP and the in_place schedule on cuda (the in_place set judged by ADR 0111's rate rule, 30
   port and 30 original runs per case, which `certify.py` recomputes from the record's tables),
   and the harmonic oracle's port replay on sequential (C) and cuda (C and L, the release replay
   at delta 1e-4); MOSP_ESCHER's H-SOSP set `hyper_sssp_mosp_escher` per its `[modes]` table
   (`by_id`, `by_id_public` and `by_key` on cuda with both CUDA engines and on sequential:
   `parity/compare.py hyper_sssp --part results --mode <m> --backend <b> [--cuda-engine
   operators] --cases <cases> --certificate benchmarks/results/<version>`) with the `slack_csr`
   store check on cuda (`--part delta --backend cuda --cases t,p`); and MOSP_ESCHER's three CBST
   trace sets replayed whole on `slack_csr` storage on every backend (`parity/compare.py
   hypergraph_ids --storage slack_csr --backend <b> --set <set> --certificate ...`).
2. **The performance gates**: `parity/bench_suite.py run` for every suite of the release's
   algorithms. `certify.py` requires the suites of `REQUIRED_SUITES` by release series:
   `ipdps25_dynamosp_sosp` (sssp) and `ieee_tc_dyntrucy` (cycle_count) from 0.1,
   `ipdps25_dynamosp_mosp` (mosp) from 0.2 (a 0.2.0rc1 or 0.2.0 certificate without the mosp
   gates fails), `ipdps26_escher` and `tkde26_escher_plus` (triad_count) from 0.3, `ics26_dynlp`
   (label_propagation) and `ia3_hsosp` (hyper_sssp) from 0.4; each summary
   must hold a gated reading of every gated metric of its suite file on every backend it is
   gated on (mosp: "(a) compute" and "(b) end to end" on OpenMP and CUDA, the device memory on
   CUDA; triad_count: `update[b1]`, `update[b2]`, `update[b3]` (a metric named as a row is read
   by that row only), `full_count`, `end_to_end`, `store_memory` and `device_memory`;
   label_propagation: `update[sum]` and `end_to_end` of every gated damped case, `device_memory`
   of the memory reading, and the 50m `update[sum]` while `release-damped-50m` is `gated`;
   hyper_sssp: every gated row of every batch of the 16 configurations, `load_plus_dynamic`,
   `device_memory` and `graph_memory`, rechecked against the records). A
   triad_count record is also refused if its cases or patterns are not the reading's, a case has
   fewer rounds than the reading's runs, a batch row is missing, the per-round guard (the counts
   both sides print equal the golden's) did not pass in every round, a contaminated round was
   kept, the contamination audit flags a gated reading (a round's load average above 16 or
   procs_blocked above 4, or a foreign GPU process), a memory case saw a foreign GPU process, or
   the store accounting misses a gated point; `recheck_gates` recomputes the `store_memory` rows
   (bytes per point) from the record like every other row.
3. **The checks**: the `asan` and `tsan` presets' test suites, `ci/gpu_local.sh` (the CUDA
   tests, the CUDA goldens and compute-sanitizer memcheck, synccheck and racecheck), the mutation
   CTests (`ctest -L mutation`) and the golden mutations (`parity/mutate.py run --json
   benchmarks/results/<version>/mutation-goldens.json`; 0.1: `mutation-sssp.json`), one
   `parity/certify.py check` each. `certify.py` requires the checks of `REQUIRED_CHECKS` by
   release series, each recorded with at least its scope: from 0.1 `asan`, `tsan`,
   `mutation-ctests` (tests), `distributions` (packaging), `check-parity` and `gpu_local` (repo,
   with the steps memcheck, synccheck and racecheck passed), and the golden mutations
   `mutation-sssp` (0.1 only, library); from 0.2 also `tsan-openmp` (tests), `mutation-goldens`
   (library) and `api-check` (repo, `ci/api_check.sh`). From 0.4 the `gpu_local` record needs the
   steps of label_propagation, `slack_csr` and hyper_sssp passed too, in **one** run of
   `ci/gpu_local.sh --preset parity-cuda` (label_propagation's step is `partial` on `dev-cuda` by
   design; two summaries are never merged), and `parity/mutate.py run` covers the suites
   `label_propagation` and `hyper_sssp` (with the `slack_csr` container's mutations). From 0.5 it also
   needs the step `two-gpu (parts on both cards, broken exchanges)` passed (ADR 0131), so the run needs a
   machine with two GPUs that reach each other's memory; on any other the step is recorded as skipped,
   and a skipped step does not certify. The `mutation-goldens` record itself is
   read: every mutation of `parity/mutate.py list` must be in it and detected, the control
   passed, its commit must have the release's library sources and every replay a golden
   manifest of `goldens.toml`. For example

   ```bash
   parity/certify.py check --version 0.1.0rc1 --name asan --command "ctest --preset asan" \
       --ctest-log asan-ctest.log --commit <the commit that was built>
   parity/certify.py check --version 0.1.0rc1 --name gpu_local --command ci/gpu_local.sh \
       --scope repo --gpu-summary build/dev-cuda/gpu_local_summary.md \
       --require-steps memcheck,synccheck,racecheck --tests-log gpu_local.log
   parity/certify.py check --version 0.1.0rc1 --name check-parity --scope repo \
       --command "ci/check.sh --parity" --result passed --evidence check-parity.log \
       --tests-log check-parity.log
   ```

   (`--ctest-log` reads ctest's summary line, `--gpu-summary` the step table of
   `ci/gpu_local.sh`, `--json-verdict` a record with a top-level `passed` such as
   `mutation-sssp.json`, `--result passed|failed --details ...` anything else); they collect in
   `checks.json`.

   Every check names the commit that was built and its **scope**, the paths that must be the
   release's (below). A ctest log (`--ctest-log`, or `--tests-log` for another log with ctest
   output, such as `ci/gpu_local.sh`'s) also gives the per-test results the committed fixtures
   need. Every log a check names is recorded with its SHA-256 and size, and an excerpt (its step
   headers and result lines) is committed under `benchmarks/results/<version>/checks/`; a check
   recorded with `--result` alone must give its log with `--evidence`. A `--gpu-summary` check
   records the steps it required (`--require-steps`; a skipped step passes only if it was not
   required).

`parity/certify.py write --dry-run <algorithm> --results <a directory outside
benchmarks/results/>` writes a dry run of one algorithm's parts (its suites and golden sets,
judged as in a release; every other required part listed as outside it), as M9a did for
triad_count before 0.3.0; it is never a release's certificate.

Then, on the committed release tree, `parity/certify.py write --version <version>` writes
`parity.json` and the generated part of `README.md` (between the `certify` markers; the text
around it is written by hand). The certificate records:

- the release commit and the commits whose builds were measured, each of which must have the
  release commit's sources in the paths of its scope (`git diff <measured> <release> --
  <paths>` is empty):

  | Scope | Paths | For |
  |---|---|---|
  | `library` | `cpp/include cpp/src cpp/CMakeLists.txt tools cmake CMakeLists.txt CMakePresets.json docs/references.bib` | the gates, the golden replays, `mutate.py` (`check --scope library`) |
  | `tests` | the library paths, `cpp/tests`, `cpp/fuzz` (the fuzzers' corpus and regressions, replayed by every test build), `examples` and `README.md` (its C++ quickstart is a test) | a C++ test suite: the sanitizer presets, `ctest -L mutation` (the default of `check`) |
  | `packaging` | the test paths, `python`, `pyproject.toml`, `VERSION`, `CHANGELOG.md`, `CITATION.cff`, the licence files (`THIRD_PARTY_LICENSES_CUDA.txt` too), every other top-level file the sdist ships (`certify.sdist_members()`, checked by `parity/tests`), `ci/wheels.sh`, `ci/wheel_check.py`, `ci/wheel-toolchain.yml`, `release.yml`, `wheels.yml`, and the CUDA plugins' build inputs (`ci/plugin_wheels.sh`, `ci/plugin_pyproject.py`, `ci/plugin_smoke.py`, `ci/without_cuda_driver.sh`, `ci/cuda_toolkit.py`, `ci/cuda_toolkits.toml`, `ci/cibw_plugin*.sh`, `ci/cibuildwheel-plugin.toml`) | the distributions (`select`, `ci/wheels.sh`, `ci/plugin_wheels.sh`, `twine check`, `wheel_check`, the fresh venvs) |
  | `repo` | every tracked file but `benchmarks/results/` | a check of the whole tree: `ci/check.sh`, `ci/gpu_local.sh` |

  `VERSION` is not a library path: it only names the build, so a release candidate's gates
  certify the final release (step 9 of `docs/developer/release.md`).

  **The one exception: generated metadata.** A measured commit whose library differs from the
  release's **only** in `METADATA_PATHS` of `certify.py` (the manifests
  `cpp/src/algorithms/<name>/manifest.toml` of every algorithm, which no build reads, and
  `cpp/src/core/registry_table.inc`, the registry table `scripts/regen.py` generates from them,
  read only by `dyng::algorithms()`) still certifies the gates, the golden replays and the golden
  mutations, in the library scope only and never a test-suite check (whose tests read the
  registry), if `equivalence.json` holds a passed pair for it whose release side has the
  release's library. The pair is written by

  ```bash
  parity/certify.py equivalence --version <version> --measured <sha> --clone <a clean clone>
  ```

  which refuses a difference outside `METADATA_PATHS`, then builds, in that one clone and with
  the measured commit's `VERSION` and build system, the presets `parity` and `parity-cuda`
  (targets `dyng-compat-mosp`, `dyng-compat-cycle-enum`) twice: at the measured commit, and with
  the release's library paths checked out over it. It compares `libdyng.so` and both compat
  tools: each must be byte-identical, or equivalent, meaning every section and symbol at the same
  address and every differing byte inside the listed functions' code (`dyng::algorithms()`) or in
  the build id, unwind and symbol tables. The 0.1.0rc1 certificate uses it (measured at
  `d13d393`, before the maturity change);
- the hardware, the CUDA and compiler versions, and the NVIDIA driver **of the measurements**:
  the one the records name (all equal, and equal to the driver seen when the certificate is
  written), or, for CUDA records that predate the per-record field (0.1.0rc1), the driver seen
  when the certificate is written, accepted only if it is shown unchanged since before the first
  measurement (the loaded kernel module, the boot time, the module file and `libcuda.so.1`
  installed before it);
- the pinned originals (commit, the local `baseline-2026-09` SHA, upstream);
- every golden set of `parity/goldens.toml` with its manifest SHA-256, the SHA-256 of every
  case and every replay's case x configuration matrix and tolerance;
- every **committed fixture set** of `cpp/tests/data` (`parity/fixtures/fixtures.toml`: the
  generator script, the original and its commit, the CTests that compare the set) with the
  SHA-256 of its files and the result of each of its tests in the release checks;
- the suites the version requires (`required_suites`, from `REQUIRED_SUITES`), the
  performance-gate table of every suite (gated, and recorded-only readings separately) and how
  each reading's inputs were verified. The table is **recomputed**, not copied: every gated row's
  medians must be those of the compacted record next to the summary, its ratio port / original,
  its gate the suite file's tolerance for the region (the short-region compute gate below
  `short_region_ms`) and `within_gate` ratio <= gate, and the summary's verdict and counts must
  agree with the rows; the README counts the recomputed rows;
- the checks, with their scopes and evidence.

It exits 1, and says why in `verdict.problems`, if any part failed or is missing (a required
suite, or a gated metric of a suite without a gated reading), if a replayed
manifest is not the one of `goldens.toml`, if a measured tree was dirty, if a suite summary is
not of the committed suite file (SHA-256), is partial, or misses, repeats or has an incomplete
reading of the suite's plan, if a summary's inputs are not verified, if a gated row does not
recompute, if a required check is missing or recorded with too narrow a scope, if the records'
drivers disagree, if a directory of `cpp/tests/data` is not in `fixtures.toml`, or if a fixture test
pattern was not passed by any release check (or failed in one).
