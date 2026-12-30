#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 The dynG Authors
# SPDX-License-Identifier: Apache-2.0
#
# The local GPU gate (PLAN Section 8.8): the author's manual GPU run before merges that touch CUDA
# code, before milestone gates and before releases. Hosted CI has no GPU; cuda-build.yml only
# compiles.
#
#   ci/gpu_local.sh                        # dev-cuda: build, tests, parity, sanitizers, tidy
#   ci/gpu_local.sh --preset sanitize-cuda
#   ci/gpu_local.sh --comment 42           # also post the summary on pull request #42 (gh CLI)
#   DYNG_GPU_SKIP="cpu tidy" ci/gpu_local.sh
#
# Steps (each can be skipped by name in DYNG_GPU_SKIP):
#   build      configure and build the preset (default dev-cuda; any *-cuda preset works)
#   gpu        ctest -L gpu: the CUDA tests
#   cpu        ctest -L cpu in the same CUDA-enabled build (the default backend becomes cuda there,
#              so the CPU suites are checked against a CUDA build too)
#   two-gpu    code on several parts, on two cards (ADR 0131): ci/two_gpu.sh runs the tests with the
#              labels gpu and parts again, now with GPU ${DYNG_TEST_GPU} and a second card visible:
#              the memory, streams and views of the parts, conformance checks C13 and C14, the
#              builds with a broken exchange that these must reject (parts.mutation.*), and the end of
#              a host thread with work under way on both cards (ADR 0133). Skipped, with the reason in
#              the log, on a machine with one card, without peer access between two, or while another
#              program computes on the second one. One test makes an illegal access on GPU
#              ${DYNG_TEST_GPU}, which can reset clock64() for all programs on that card
#   parity     the sssp golden corpus on the cuda backend with both engines (parity/compare.py
#              --configs cuda,cuda-operators through the preset's dyng-compat-mosp, which runs the
#              whole MOSP update, combined graph included): byte parity with MOSP-CUDA e220ee2 on
#              every case, and conformance check C4 (fused == operators) on the corpus;
#              and the cycle_count corpus of the original's CUDA backend (compare.py cycle_count
#              --set cycle_count_cuda --configs cuda,cuda:resident,cuda:lean through
#              dyng-compat-cycle-enum): byte parity with CycleEnumeration-GPU 0a976ad, for the
#              fused engine in both scopes and for the lean engine (cuda:lean lists the cases with
#              cycles above 5 vertices as left out); each skipped when its goldens
#              ($DYNG_SCRATCH/goldens, parity/export_goldens.py) or its compat tool are missing
#   memcheck   compute-sanitizer --tool memcheck --leak-check full on every executable with gpu
#              tests (randomized suites with DYNG_TEST_SEEDS=2). Tests that make CUDA API calls
#              fail on purpose (suite CudaApiErrors) run in a second pass without API-error
#              reporting; every other test must be free of API errors as well as of memory errors.
#              Three slow executables run as several processes side by side, with the same tests
#              (ci/split_gtest.py)
#   synccheck  compute-sanitizer --tool synccheck on the CUDA sssp suite (dyng_sssp_cuda_tests) and
#              the CUDA mosp suite (dyng_mosp_cuda_tests, DYNG_TEST_SEEDS=2):
#              no barrier errors, and every test must pass under the sanitizer's scheduling, which
#              exposes data races in the counters the tests compare exactly (M1b review: MOSP's
#              `invalidated` read raced with the insertion-head appends; about 2 minutes); and on
#              the CUDA cycle_count suite (dyng_cycle_count_cuda_tests, DYNG_TEST_SEEDS=2)
#   racecheck  compute-sanitizer --tool racecheck on the CUDA cycle_count suite (shared-memory
#              hazards of its kernels and of the CUB scans; DYNG_TEST_SEEDS=2), as one process per
#              test suite, side by side (ci/split_gtest.py)
#   plugin     the CUDA plugin wheel from Python (ADR 0030/0031): ci/plugin_wheels.sh builds the
#              core wheel and the dyng-cu13 plugin wheel of this tree (DYNG_GPU_PLUGINS, default
#              cu13, and "cu12 cu13" when a CUDA 12 toolkit is found: DYNG_CUDA12_ROOT or
#              $DYNG_SCRATCH/tools/cuda-12.9; the toolchain of ci/wheel-toolchain.yml) into
#              build/<preset>/plugin-wheels, installs them into a fresh venv (one Python,
#              DYNG_GPU_PLUGIN_PYTHONS, default python3.12) and runs the install smoke test, the
#              GPU tests of python/tests (pytest -m gpu: CUDA == sequential, goldens, device
#              arrays, fallback) and the CPU suite with DYNG_CPU_ONLY=1; with
#              DYNG_PLUGIN_INTEROP_PYTHON (a venv with PyTorch / CuPy) the GPU tests also run
#              there. Set DYNG_GPU_PLUGIN_WHEELS=<dir> to test wheels built before (that
#              directory's dist/ and core/dist/; no build). Skipped when the wheel toolchain is
#              missing.
#   cbst       the ESCHER CBST store (M8a, ADR 0038): compute-sanitizer racecheck, synccheck and
#              initcheck on the store's GPU test executables (dyng_cbst_store_tests,
#              dyng_cbst_device_tests: the committed traces of both originals,
#              dyng_cbst_coverage_tests: A's skewed and medium traces, dyng_cbst_compact_tests:
#              compact() after every op of the committed traces, and from M8a step 5
#              dyng_cbst_scenario_tests, dyng_cbst_policy_tests and dyng_cbst_graph_tests at their
#              reduced sizes, DYNG_CBST_REDUCED=1; memcheck covers them in the memcheck step), the
#              device replay of the small trace golden sets under each original's preset
#              (parity/compare.py cbst_trace --store device: escher_gpu_test, escher_gpu_targeted,
#              mosp_escher_test, mosp_escher_targeted; skipped without the goldens), the same sets
#              under dynG's default preset (field set "policy", M8a criterion 10(c)), each
#              writing its certificate record parity-<set>-device-<preset>.json to
#              $DYNG_GPU_RESULTS (default build/<preset>/cbst-records), MOSP_ESCHER's bin/main
#              recorded and replayed once (parity/cbst_trace_goldens.py once main), and the
#              lockstep with the host model over the small sets (dyng_cbst_compact_large_tests:
#              compact() after every op, and every preset's layout without compactions).
#              The CBST mutation tests cbst.mutation.* run in the ctest -L gpu step.
#   hypergraph the hypergraph container (M8b, ADRs 0041-0042): compute-sanitizer racecheck,
#              synccheck and initcheck on its GPU test executables (dyng_hypergraph_cuda_tests:
#              the container's suites on cuda, the line graph, two containers on two
#              non-blocking streams;
#              dyng_hypergraph_ids_cuda_tests: the committed batch records and A's skewed and
#              medium traces; dyng_io_cuda_tests, M8b step 4: the .dgb batch_reader staging
#              through pinned buffers to the device) at their reduced sizes (DYNG_CBST_REDUCED=1;
#              memcheck covers them in
#              the memcheck step), without the long random streams (HypergraphRandom.*,
#              HypergraphCuda.RepeatedRunsGiveIdenticalIds: under racecheck they take hours, and
#              their kernels are the ones of the other tests and of the cbst step); racecheck also
#              leaves out HypergraphCuda.TwoContainersOnTwoNonBlockingStreams (C12 with two host
#              threads: under racecheck its run time is not bounded, 59 s to more than 70 min;
#              its kernels are the single-stream tests' kernels, and synccheck and memcheck run
#              it), the kit's
#              hypergraph axis (dyng_hypergraph_kit_cuda_tests, M8b step 3: the fakes' device counts
#              over the row views; C1, C11 and C12 under the sanitizers, every check under
#              memcheck), and the container-level replays of the small golden sets on
#              cuda (parity/compare.py hypergraph_ids: escher_gpu_test and mosp_escher_test, the ids
#              and rows; escher_gpu_test and mosp_escher_test again with --line-graph, A's H2H
#              and testing::rebuild_line_graph after every batch (B's sessions: the oracle), and
#              with --legacy-generator, A's batches drawn again by generators::legacy from the
#              CUDA container; skipped without the goldens), their records in $DYNG_GPU_RESULTS (default
#              build/<preset>/hypergraph-records), the id and line-graph replays also as the
#              release certificate's hypergraph-id records (parity-<set>-hypergraph_ids-*.json,
#              M8b step 5; the large sets and the CPU backends are replayed by the release's
#              parity runs, docs/developer/release.md); and the compile-only fitness skeletons of
#              the frozen hypergraph API (dyng_api_fitness, ADR 0047) are built by the build step
#   triad      triad_count (M9a, ADRs 0052-0053): compute-sanitizer synccheck and initcheck on its
#              CUDA tests (dyng_triad_count_cuda_tests; memcheck covers them in the memcheck step);
#              memcheck, synccheck and initcheck on one coauth_b50k_s1 batch (dyng-compat-escher
#              run --input coauth-DBLP --batches 1 --batch-size 50000 --seed 1, h_motif: the full
#              count and one update; skipped without $DYNG_SCRATCH/datasets/hyper/coauth.hg);
#              racecheck on the kit's C1, C11 and C12 (dyng_triad_count_conformance_cuda_tests)
#              and on the replays of make-test, all four patterns, by key and by content
#              (parity/compare.py triad_count --counter algorithm through a racecheck wrapper of
#              dyng_triad_replay; skipped without the triad goldens); the step is "partial" when
#              the coauth batch or the replays were skipped
#   slack      slack_csr storage on the CUDA store (M11a step 3, ADR 0089): compute-sanitizer
#              memcheck, racecheck, synccheck and initcheck on the store's tests
#              (dyng_hypergraph_cuda_tests, the Slack* suites: the property matrix, the edits, the
#              overflow paths and the over-limit inputs) and on one session of MOSP_ESCHER's make
#              test with forced overflows (dyng_hsosp_replay --backend cuda on the golden T case
#              02-test_h2h_delta: headroom 1.0 on every third configuration, the CSR rebuilds and
#              the mirror re-uploads; skipped without the goldens), then the container-level
#              replay of every make-test session on cuda by id (parity/compare.py hyper_sssp
#              --part delta --backend cuda --cases t: ids, skips, pairs, the pair count,
#              candidates, csrRebuilt, mirrorReuploads and the device layout per batch; its
#              record in $DYNG_GPU_RESULTS, default build/<preset>/hsosp-records); "partial"
#              when the goldens are missing
#   hyper_sssp hyper_sssp on cuda (M11a step 4, ADRs 0091-0092): compute-sanitizer memcheck,
#              racecheck, synccheck and initcheck on its CUDA hand cases (dyng_hyper_sssp_cuda_tests:
#              both modes, the budget's recompute and error, the 2^28 weights, clones) and the
#              result replay of the committed subset (dyng_hsosp_results_cuda_tests: a forced
#              fallback, the three parity modes), and on the make-test case 07-hsospBench_smoke
#              (dyng_hsosp_replay --algorithm by_id --check-compute: 26 forced fallbacks; skipped
#              without the goldens), on both CUDA engines (M11b: the hand cases run every case on
#              engine::fused and engine::operators, the forced-fallback sessions once per engine);
#              then the result replays of every make-test session on cuda in the three modes with
#              update == compute, on both engines (parity/compare.py hyper_sssp --part results
#              --cases t --check-compute [--cuda-engine operators]; records in $DYNG_GPU_RESULTS);
#              "partial" when the goldens are missing
#
# A step is recorded passed, FAILED, skipped (DYNG_GPU_SKIP="<step> ...", or its inputs missing)
# or partial; a release certificate needs the steps of its series passed (parity/certify.py,
# GPU_LOCAL_STEPS).
#   experimental  experimental::count_local_patterns (M9b, ADR 0058): compute-sanitizer memcheck,
#              racecheck and synccheck on the CUDA runs of the tutorial's test
#              (dyng_local_patterns_tutorial_tests) and of the API tests (dyng_local_patterns_tests;
#              both are also in `ctest -L gpu`), then ci/cmake_consumer.sh on this build: a user Op
#              compiled by nvcc against the installed package, run on the GPU and the host backends,
#              and a host-only consumer of the experimental host header
#   label_propagation  label_propagation (M10a, ADRs 0074-0077): its CUDA tests, the original's
#              checker oracles (dyng_label_propagation_checker_cuda_tests: 5k5 and 50k at delta
#              1e-6, both schedules) and the conformance kit's float slotted axis
#              (dyng_label_propagation_conformance_cuda_tests); the replays of P against
#              LabelPropagation-CUDA@a276a3a's goldens (parity/compare.py label_propagation trace
#              --backend cuda; damped --config cuda-fused, which needs a parity-cuda build: the
#              step is "partial" on another preset or without the goldens), the in_place cloud
#              at 5k5 and 50k under the certificate's rate rule (inplace --rate, ADR 0111, here
#              since R040, ADR 0110: per case 30 port runs and 30 runs of the unpatched original
#              alternated on this GPU, every port run's labels, components, iteration sum and the
#              deterministic trace checked run by run, the port's runs outside the frozen
#              iteration envelope not significantly more than the original's, one-sided Fisher
#              exact test at 5 %; "partial" without the original's build) and the
#              harmonic oracle on C (oracle-port --backend cuda); compute-sanitizer memcheck on
#              dyng-compat-dynlp at 5k5 and 50k (both schedules), on the unit tests and on the
#              input-contract tests and on the slotted device apply's tests (the overflow near the
#              int32 limit), initcheck at 5k5 with and without --check, racecheck on the
#              propagation tests (the hub golden and the hand cases) and synccheck on the
#              persistent small-frontier block (the 5k5 runs, whose tail iterations run it); since
#              M10b (ADR 0101) also the operators engine: its operator tests
#              (dyng_label_propagation_operators_cuda_tests), its replay of P (operators: AD6's
#              c x eps and identical counts), memcheck at 50k, initcheck and synccheck at 5k5, and
#              racecheck on its hub golden; and (M10b, ADRs 0103-0104) row_layout::slack and the
#              streaming mode: the slack suites at 5k5 and 50k (dyng_label_propagation_slack_cuda_
#              tests and ..._slack_large_cuda_tests), memcheck of dyng-compat-dynlp --layout slack
#              --streaming-tau at 50k (both schedules) and of the slack device apply's tests
#   tidy       clang-tidy naming rules (as ci/check.sh) on the library sources with this build's
#              compile_commands.json, which covers the `#if DYNG_HAS_CUDA` branches that the CPU
#              gate does not compile (skipped if clang-tidy is missing)
#
# Machine rules (the development machine is shared): the GPU tests run on GPU ${DYNG_TEST_GPU}
# (default 1; GPU 0 is kept for performance runs, and only the step two-gpu uses it beside the test
# GPU, for a few minutes), and every heavy step takes the SHARED lock
# ${DYNG_PERF_LOCK} and runs niced, so no build or test overlaps a timing run (which takes the lock
# exclusively). Set DYNG_PERF_LOCK= (empty) to run without the lock elsewhere.
set -euo pipefail

preset="dev-cuda"
comment_pr=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --preset)
      preset="$2"
      shift 2
      ;;
    --comment)
      comment_pr="$2"
      shift 2
      ;;
    -h | --help)
      sed -n '5,/^set -euo/{/^set -euo/!p}' "${BASH_SOURCE[0]}"
      exit 0
      ;;
    *)
      echo "ci/gpu_local.sh: unknown argument '$1' (try --help)" >&2
      exit 2
      ;;
  esac
done

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}"
# shellcheck disable=SC1091
source scripts/dev_env.sh

gpu="${DYNG_TEST_GPU:-1}"
lock="${DYNG_PERF_LOCK-${DYNG_SCRATCH}/perf.lock}"
skip=" ${DYNG_GPU_SKIP:-} "
build_dir="build/${preset}"
summary="${build_dir}/gpu_local_summary.md"
sanitizer="${DYNG_COMPUTE_SANITIZER:-$(command -v compute-sanitizer || true)}"
failed=()
results=()

step() { printf '\n==> %s\n' "$*"; }
skipped() { [[ "${skip}" == *" $1 "* ]]; }
# Heavy commands: shared lock (never during an exclusive timing run), niced. With
# DYNG_LOCKLOG_MILESTONE set (M10a, M11a, ...), each first waits while another agent's GPU1-QUIET
# window of the shared calendar ($DYNG_SCRATCH/tools/locklog.py quiet-ok) is open.
heavy() {
  local calendar="${DYNG_SCRATCH:-}/tools/locklog.py"
  if [ -n "${DYNG_LOCKLOG_MILESTONE:-}" ] && [ -f "${calendar}" ]; then
    while ! python3 "${calendar}" quiet-ok "${DYNG_LOCKLOG_MILESTONE}" >/dev/null; do
      echo "waiting: a GPU1-QUIET window is open (locklog.py quiet-ok)"
      sleep 60
    done
  fi
  if [ -n "${lock}" ]; then
    flock -s "${lock}" nice -n 10 "$@"
  else
    nice -n 10 "$@"
  fi
}
# A compute-sanitizer run (every call site below). A racecheck run that ends with the sanitizer's
# "process didn't terminate successfully" while it reports no hazard, no other error or warning and
# no failed test (R031 open item 6: three such deaths since M2b, the test process ended abnormally,
# each command passing on every re-run) is run once more, and only once:
# the bounded retry of ADR 0112. Every other outcome is the run's own: any hazard, error, warning
# or failed test, and a second death, fail. The retried runs are listed under the summary's table.
sanitizer_retries=()
sanitizer_death_only() {  # <log>: the process-death outcome and nothing else
  local log="$1"
  grep -q "^========= Error: process didn't terminate successfully" "${log}" || return 1
  grep -q '^========= RACECHECK SUMMARY: ' "${log}" || return 1
  ! grep '^========= RACECHECK SUMMARY: ' "${log}" |
    grep -qv 'RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)$' || return 1
  ! grep '^========= \(Error\|Warning\)' "${log}" |
    grep -qv "^========= Error: process didn't terminate successfully" || return 1
  ! grep -q '^\[  FAILED  \]' "${log}"
}
sanitize() {  # <compute-sanitizer> <args...>: heavy, with ADR 0112's retry for racecheck only
  case " $* " in
    *" --tool racecheck "*) ;;
    *)
      heavy "$@"
      return
      ;;
  esac
  local attempt log status rc
  for attempt in 1 2; do
    log="$(mktemp "${TMPDIR:-/tmp}/dyng-racecheck.XXXXXX")"
    status="${log}.rc"
    { heavy "$@" 2>&1; echo "$?" >"${status}"; } | tee "${log}"
    rc="$(cat "${status}" 2>/dev/null || echo 1)"
    if [ "${rc}" != 0 ] && [ "${attempt}" = 1 ] && sanitizer_death_only "${log}"; then
      echo "ci/gpu_local.sh: the sanitizer's process died with no hazard, error or failed test;" \
        "running it once more (ADR 0112): ${*: -3}"
      sanitizer_retries+=("${*}")
      rm -f "${log}" "${status}"
      continue
    fi
    rm -f "${log}" "${status}"
    return "${rc}"
  done
}
# A step's result: passed, FAILED, skipped (by DYNG_GPU_SKIP or without its inputs) or partial
# (a part of it skipped because its inputs are missing). Skipped and partial are not failures here;
# a release certificate needs its series' steps passed (parity/certify.py GPU_LOCAL_STEPS).
record() {
  results+=("| $1 | $2 |")
  if [ "$2" != "passed" ] && [ "$2" != "skipped" ] && [ "$2" != "partial" ]; then
    failed+=("$1")
  fi
}

if ! skipped build; then
  step "preset ${preset}: configure and build"
  if heavy cmake --preset "${preset}" && heavy cmake --build --preset "${preset}"; then
    record build passed
  else
    record build FAILED
    echo "ci/gpu_local.sh: the build failed; nothing else can run" >&2
    exit 1
  fi
fi

export CUDA_VISIBLE_DEVICES="${gpu}"

# The CUDA tests skip (77) without a visible device; the gate must not pass by skipping.
if ! nvidia-smi -i "${gpu}" --query-gpu=name --format=csv,noheader >/dev/null 2>&1; then
  echo "ci/gpu_local.sh: GPU ${gpu} is not visible (nvidia-smi -i ${gpu}); the GPU gate needs it" >&2
  exit 1
fi

if ! skipped gpu; then
  step "ctest -L gpu (GPU ${gpu})"
  if heavy ctest --preset "${preset}" -L gpu -j 8; then
    record "ctest -L gpu" passed
  else
    record "ctest -L gpu" FAILED
  fi
fi

if ! skipped cpu; then
  step "ctest -L cpu (CUDA-enabled build)"
  if heavy ctest --preset "${preset}" -L cpu -j 16; then
    record "ctest -L cpu" passed
  else
    record "ctest -L cpu" FAILED
  fi
fi

if ! skipped two-gpu; then
  step "parts on both cards (GPU ${gpu} and a second one)"
  # The one step that uses another card than ${gpu}: the script picks it, and it alone sets both
  # visible. 77 is its status for "cannot run here"; a certificate does not take that for passed.
  two_gpu_status=0
  heavy ci/two_gpu.sh "${build_dir}" "${gpu}" || two_gpu_status=$?
  case "${two_gpu_status}" in
    0) record "two-gpu (parts on both cards, broken exchanges)" passed ;;
    77) record "two-gpu (parts on both cards, broken exchanges)" skipped ;;
    *) record "two-gpu (parts on both cards, broken exchanges)" FAILED ;;
  esac
fi

if ! skipped parity; then
  step "golden corpus on cuda (GPU ${gpu})"
  compat="${build_dir}/tools/compat/dyng-compat-mosp"
  if [ ! -f "${DYNG_SCRATCH}/goldens/sssp/MANIFEST.sha256" ] || [ ! -x "${compat}" ]; then
    echo "goldens or ${compat} missing; skipped"
    record "parity (cuda goldens)" skipped
  elif heavy python3 parity/compare.py --exe "${compat}" --configs cuda,cuda-operators --jobs 8; then
    record "parity (cuda goldens)" passed
  else
    record "parity (cuda goldens)" FAILED
  fi
  compat_cc="${build_dir}/tools/compat/dyng-compat-cycle-enum"
  if [ ! -f "${DYNG_SCRATCH}/goldens/cycle_count_cuda/MANIFEST.sha256" ] || [ ! -x "${compat_cc}" ]; then
    echo "cycle_count cuda goldens or ${compat_cc} missing; skipped"
    record "parity (cycle_count cuda goldens)" skipped
  elif heavy python3 parity/compare.py cycle_count --exe "${compat_cc}" \
    --set cycle_count_cuda --configs cuda,cuda:resident,cuda:lean; then
    record "parity (cycle_count cuda goldens)" passed
  else
    record "parity (cycle_count cuda goldens)" FAILED
  fi
fi

if ! skipped memcheck; then
  step "compute-sanitizer memcheck (GPU ${gpu})"
  if [ -z "${sanitizer}" ]; then
    echo "compute-sanitizer not found"
    record memcheck FAILED
  else
    # The executables that contain gpu-labelled tests (written by dyng_add_test at configure).
    executables=()
    if [ -f "${build_dir}/gpu_test_executables.txt" ]; then
      mapfile -t executables <"${build_dir}/gpu_test_executables.txt"
    fi
    memcheck_ok=1
    for exe in "${executables[@]}"; do
      [ -n "${exe}" ] || continue
      echo "--- $(basename "${exe}")"
      # Three slow ones run as one process per suite, or per test where the suites have few tests;
      # ci/split_gtest.py counts them. The suite HypergraphKitGenerators tests host code only: alone
      # in a process it makes no CUDA call, which compute-sanitizer reports as an error. Not split:
      # the kit of label_propagation, the slowest of all, and its checker. Measured, both gain nothing.
      split=()
      case "$(basename "${exe}")" in
        dyng_triad_count_conformance_cuda_tests) split=(--by suite) ;;
        dyng_hypergraph_kit_cuda_tests) split=(--by suite --join 'KitGenerators$') ;;
        dyng_cbst_compact_large_tests) split=(--by test) ;;
      esac
      if [ "${#split[@]}" -gt 0 ]; then
        if ! DYNG_TEST_SEEDS=2 DYNG_CBST_REDUCED=1 sanitize python3 ci/split_gtest.py \
          "${split[@]}" --exe "${exe}" --filter='-CudaApiErrors.*' \
          --gtest-arg=--gtest_brief=1 -- "${sanitizer}" --tool memcheck --leak-check full \
          --error-exitcode 1; then
          memcheck_ok=0
        fi
      elif ! DYNG_TEST_SEEDS=2 DYNG_CBST_REDUCED=1 sanitize "${sanitizer}" --tool memcheck \
        --leak-check full --error-exitcode 1 "${exe}" --gtest_filter='-CudaApiErrors.*' \
        --gtest_brief=1; then
        memcheck_ok=0
      fi
      # The second pass only where there are such tests: an executable that runs no test makes
      # no CUDA call, which compute-sanitizer reports as an error.
      if "${exe}" --gtest_list_tests --gtest_filter='CudaApiErrors.*' | grep -q '^  ' &&
        ! sanitize "${sanitizer}" --tool memcheck --leak-check full --error-exitcode 1 \
          --report-api-errors no "${exe}" --gtest_filter='CudaApiErrors.*' --gtest_brief=1; then
        memcheck_ok=0
      fi
    done
    if [ "${memcheck_ok}" = 1 ] && [ "${#executables[@]}" -gt 0 ]; then
      record memcheck passed
    else
      record memcheck FAILED
    fi
  fi
fi

if ! skipped synccheck; then
  step "compute-sanitizer synccheck, CUDA sssp suite (GPU ${gpu})"
  sssp_tests="${build_dir}/cpp/tests/dyng_sssp_cuda_tests"
  if [ -z "${sanitizer}" ]; then
    echo "compute-sanitizer not found"
    record synccheck FAILED
  elif [ ! -x "${sssp_tests}" ]; then
    echo "${sssp_tests} missing"
    record synccheck FAILED
  elif sanitize "${sanitizer}" --tool synccheck --error-exitcode 1 "${sssp_tests}" \
    --gtest_filter='-CudaApiErrors.*' --gtest_brief=1; then
    record synccheck passed
  else
    record synccheck FAILED
  fi
  mosp_tests="${build_dir}/cpp/tests/algorithms/mosp/dyng_mosp_cuda_tests"
  if [ -z "${sanitizer}" ] || [ ! -x "${mosp_tests}" ]; then
    echo "compute-sanitizer or ${mosp_tests} missing"
    record "synccheck (mosp)" FAILED
  elif DYNG_TEST_SEEDS=2 sanitize "${sanitizer}" --tool synccheck --error-exitcode 1 "${mosp_tests}" \
    --gtest_brief=1; then
    record "synccheck (mosp)" passed
  else
    record "synccheck (mosp)" FAILED
  fi
  cc_tests="${build_dir}/cpp/tests/dyng_cycle_count_cuda_tests"
  if [ -z "${sanitizer}" ] || [ ! -x "${cc_tests}" ]; then
    echo "compute-sanitizer or ${cc_tests} missing"
    record "synccheck (cycle_count)" FAILED
  elif DYNG_TEST_SEEDS=2 sanitize "${sanitizer}" --tool synccheck --error-exitcode 1 "${cc_tests}" \
    --gtest_brief=1; then
    record "synccheck (cycle_count)" passed
  else
    record "synccheck (cycle_count)" FAILED
  fi
fi

if ! skipped racecheck; then
  step "compute-sanitizer racecheck, CUDA cycle_count suite (GPU ${gpu})"
  cc_tests="${build_dir}/cpp/tests/dyng_cycle_count_cuda_tests"
  if [ -z "${sanitizer}" ] || [ ! -x "${cc_tests}" ]; then
    echo "compute-sanitizer or ${cc_tests} missing"
    record racecheck FAILED
  # Slow since the lean engine has a suite of its own, so one process per test suite. Two suites test
  # host code only and need company, as HypergraphKitGenerators above. If a process dies, the retry of
  # ADR 0112 repeats the whole step.
  elif DYNG_TEST_SEEDS=2 sanitize python3 ci/split_gtest.py --by suite \
    --join '^CycleCount(LeanRule|Options)$' --exe "${cc_tests}" --gtest-arg=--gtest_brief=1 -- \
    "${sanitizer}" --tool racecheck --racecheck-report all --error-exitcode 1; then
    record racecheck passed
  else
    record racecheck FAILED
  fi
fi

if ! skipped cbst; then
  step "the CBST store: sanitizers and the trace replays (GPU ${gpu})"
  cbst_ok=1
  cbst_exes=()
  for t in dyng_cbst_store_tests dyng_cbst_device_tests dyng_cbst_coverage_tests \
    dyng_cbst_compact_tests dyng_cbst_scenario_tests dyng_cbst_policy_tests \
    dyng_cbst_graph_tests; do
    if [ -x "${build_dir}/cpp/tests/${t}" ]; then
      cbst_exes+=("${build_dir}/cpp/tests/${t}")
    else
      echo "${build_dir}/cpp/tests/${t} missing"
      cbst_ok=0
    fi
  done
  if [ -z "${sanitizer}" ]; then
    echo "compute-sanitizer missing"
    cbst_ok=0
  else
    for tool in racecheck synccheck initcheck; do
      extra=()
      [ "${tool}" = racecheck ] && extra=(--racecheck-report all)
      for exe in "${cbst_exes[@]}"; do
        if ! DYNG_CBST_REDUCED=1 sanitize "${sanitizer}" --tool "${tool}" "${extra[@]}" \
          --error-exitcode 1 "${exe}" --gtest_brief=1; then
          echo "compute-sanitizer --tool ${tool} ${exe}: FAILED"
          cbst_ok=0
        fi
      done
    done
  fi
  if [ "${cbst_ok}" = 1 ]; then
    record "cbst sanitizers (racecheck, synccheck, initcheck)" passed
  else
    record "cbst sanitizers (racecheck, synccheck, initcheck)" FAILED
  fi
  replay="${build_dir}/cpp/tests/dyng_cbst_replay"
  # The replay records of the release certificate (parity/certify.py requires every CBST set
  # under its original's preset and dyng_default; M8a review): parity-<set>-device-<preset>.json
  # in $DYNG_GPU_RESULTS (the release's benchmarks/results/<version>), else in the build tree.
  cbst_records="${DYNG_GPU_RESULTS:-${build_dir}/cbst-records}"
  if [ ! -f "${DYNG_SCRATCH}/goldens/cbst_trace/escher_gpu_test/MANIFEST.sha256" ]; then
    echo "the CBST trace goldens are missing (parity/export_goldens.py cbst_trace); skipped"
    record "cbst replays (device, small sets)" skipped
  elif heavy python3 parity/compare.py cbst_trace --store device --replay-exe "${replay}" \
    --gpu "${gpu}" --certificate "${cbst_records}" --set cbst_trace_escher_gpu_test \
    --set cbst_trace_escher_gpu_targeted --set cbst_trace_mosp_escher_test \
    --set cbst_trace_mosp_escher_targeted; then
    record "cbst replays (device, small sets)" passed
  else
    record "cbst replays (device, small sets)" FAILED
  fi
  # The small sets under dynG's default preset (M8a step 5, criterion 10(c); field set "policy":
  # rows, avail and subtree_avail identical, the policy differences documented).
  if [ ! -f "${DYNG_SCRATCH}/goldens/cbst_trace/mosp_escher_test/MANIFEST.sha256" ]; then
    record "cbst replays (device, default preset)" skipped
  elif heavy python3 parity/compare.py cbst_trace --store device --replay-exe "${replay}" \
    --gpu "${gpu}" --certificate "${cbst_records}" --policy dyng_default \
    --set cbst_trace_escher_gpu_test --set cbst_trace_escher_gpu_targeted \
    --set cbst_trace_mosp_escher_test --set cbst_trace_mosp_escher_targeted; then
    record "cbst replays (device, default preset)" passed
  else
    record "cbst replays (device, default preset)" FAILED
  fi
  # MOSP_ESCHER's bin/main (no golden set: its graph comes from std::random_device), recorded
  # once and replayed right away under mosp_escher() (M8a review).
  if [ ! -d "${DYNG_SCRATCH}/ref/MOSP_ESCHER@4b86159/patched" ]; then
    record "cbst bin/main recorded and replayed once" skipped
  elif heavy python3 parity/cbst_trace_goldens.py once main --replay-exe "${replay}" \
    --gpu "${gpu}"; then
    record "cbst bin/main recorded and replayed once" passed
  else
    record "cbst bin/main recorded and replayed once" FAILED
  fi
  # compact() after every op of the small sets, and every preset without compactions, in
  # lockstep with the host model (M8a step 4; the policy lockstep of the M8a review).
  if [ -x "${build_dir}/cpp/tests/dyng_cbst_compact_large_tests" ] &&
    heavy python3 ci/split_gtest.py --by test \
      --exe "${build_dir}/cpp/tests/dyng_cbst_compact_large_tests"; then
    record "cbst lockstep with the host model (compact after every op; every preset)" passed
  else
    record "cbst lockstep with the host model (compact after every op; every preset)" FAILED
  fi
fi

if ! skipped hypergraph; then
  step "the hypergraph container: sanitizers and the replays (GPU ${gpu})"
  hg_ok=1
  hg_exes=()
  for t in dyng_hypergraph_cuda_tests dyng_hypergraph_ids_cuda_tests dyng_io_cuda_tests; do
    if [ -x "${build_dir}/cpp/tests/${t}" ]; then
      hg_exes+=("${build_dir}/cpp/tests/${t}")
    else
      echo "${build_dir}/cpp/tests/${t} missing"
      hg_ok=0
    fi
  done
  if [ -z "${sanitizer}" ]; then
    echo "compute-sanitizer missing"
    hg_ok=0
  else
    for tool in racecheck synccheck initcheck; do
      extra=()
      hg_filter='-HypergraphRandom.*:HypergraphCuda.RepeatedRunsGiveIdenticalIds'
      if [ "${tool}" = racecheck ]; then
        extra=(--racecheck-report all)
        # The two host threads of C12 under racecheck: 59 s in some runs, more than 400 s (and
        # once more than 70 min) in others; synccheck and memcheck keep the test (M8b step 5).
        hg_filter="${hg_filter}:HypergraphCuda.TwoContainersOnTwoNonBlockingStreams"
      fi
      for exe in "${hg_exes[@]}"; do
        if ! DYNG_CBST_REDUCED=1 sanitize "${sanitizer}" --tool "${tool}" "${extra[@]}" \
          --error-exitcode 1 "${exe}" --gtest_brief=1 --gtest_filter="${hg_filter}"; then
          echo "compute-sanitizer --tool ${tool} ${exe}: FAILED"
          hg_ok=0
        fi
      done
      kit="${build_dir}/cpp/tests/dyng_hypergraph_kit_cuda_tests"
      if [ ! -x "${kit}" ]; then
        echo "${kit} missing"
        hg_ok=0
      elif ! sanitize "${sanitizer}" --tool "${tool}" "${extra[@]}" --error-exitcode 1 "${kit}" \
        --gtest_brief=1 --gtest_filter='*.C1_*:*.C11_*:*.C12_*'; then
        echo "compute-sanitizer --tool ${tool} ${kit}: FAILED"
        hg_ok=0
      fi
    done
  fi
  if [ "${hg_ok}" = 1 ]; then
    record "hypergraph sanitizers (racecheck, synccheck, initcheck)" passed
  else
    record "hypergraph sanitizers (racecheck, synccheck, initcheck)" FAILED
  fi
  hg_tool="${build_dir}/cpp/tests/dyng_hypergraph_ids"
  hg_records="${DYNG_GPU_RESULTS:-${build_dir}/hypergraph-records}"
  if [ ! -f "${DYNG_SCRATCH}/goldens/cbst_trace/escher_gpu_test/MANIFEST.sha256" ] ||
    [ ! -f "${DYNG_SCRATCH}/goldens/cbst_trace/mosp_escher_test/MANIFEST.sha256" ]; then
    echo "the CBST trace goldens are missing (parity/export_goldens.py cbst_trace); skipped"
    record "hypergraph replays (cuda, small sets; ids, rows, line graph, legacy generator)" skipped
  elif heavy python3 parity/compare.py hypergraph_ids --backend cuda --gpu "${gpu}" --jobs 8 \
    --exe "${hg_tool}" --record "${hg_records}" --certificate "${hg_records}" \
    --set cbst_trace_escher_gpu_test --set cbst_trace_mosp_escher_test &&
    heavy python3 parity/compare.py hypergraph_ids --backend cuda --gpu "${gpu}" --jobs 8 \
      --exe "${hg_tool}" --record "${hg_records}" --certificate "${hg_records}" --line-graph \
      --mode by_id --set cbst_trace_escher_gpu_test --set cbst_trace_mosp_escher_test &&
    heavy python3 parity/compare.py hypergraph_ids --backend cuda --gpu "${gpu}" --jobs 8 \
      --exe "${hg_tool}" --record "${hg_records}" --legacy-generator --mode by_id \
      --set cbst_trace_escher_gpu_test; then
    record "hypergraph replays (cuda, small sets; ids, rows, line graph, legacy generator)" passed
  else
    record "hypergraph replays (cuda, small sets; ids, rows, line graph, legacy generator)" FAILED
  fi
fi

if ! skipped triad; then
  step "triad_count: sanitizers and the small replays (GPU ${gpu})"
  tc_ok=1
  tc_partial=0
  tc_tests="${build_dir}/cpp/tests/algorithms/triad_count/dyng_triad_count_cuda_tests"
  tc_kit="${build_dir}/cpp/tests/dyng_triad_count_conformance_cuda_tests"
  tc_replay="${build_dir}/cpp/tests/dyng_triad_replay"
  tc_driver="${build_dir}/tools/compat/dyng-compat-escher"
  coauth="${DYNG_SCRATCH}/datasets/hyper/coauth.hg"
  if [ -z "${sanitizer}" ] || [ ! -x "${tc_tests}" ] || [ ! -x "${tc_kit}" ]; then
    echo "compute-sanitizer, ${tc_tests} or ${tc_kit} missing"
    tc_ok=0
  else
    for tool in synccheck initcheck; do
      if ! sanitize "${sanitizer}" --tool "${tool}" --error-exitcode 1 \
        "${tc_tests}" --gtest_brief=1; then
        echo "compute-sanitizer --tool ${tool} ${tc_tests}: FAILED"
        tc_ok=0
      fi
    done
    if [ -f "${coauth}" ] && [ -x "${tc_driver}" ]; then
      for tool in memcheck synccheck initcheck; do
        if ! sanitize "${sanitizer}" --tool "${tool}" --error-exitcode 1 \
          "${tc_driver}" run --input "${coauth}" --batches 1 --batch-size 50000 --seed 1 \
          --pattern h_motif >/dev/null; then
          echo "compute-sanitizer --tool ${tool} (one coauth_b50k_s1 batch): FAILED"
          tc_ok=0
        fi
      done
    else
      echo "${coauth} or ${tc_driver} missing: the coauth_b50k_s1 batch is skipped"
      tc_partial=1
    fi
    if ! sanitize "${sanitizer}" --tool racecheck --racecheck-report all \
      --error-exitcode 1 "${tc_kit}" --gtest_brief=1 --gtest_filter='*.C1_*:*.C11_*:*.C12_*'; then
      echo "compute-sanitizer --tool racecheck ${tc_kit}: FAILED"
      tc_ok=0
    fi
    if [ -f "${DYNG_SCRATCH}/goldens/triad_count/escher_gpu/MANIFEST.sha256" ] &&
      [ -x "${tc_replay}" ]; then
      wrapper="$(mktemp "${DYNG_SCRATCH}/runs/triad-racecheck.XXXXXX")"
      printf '#!/bin/sh\nexec "%s" --tool racecheck --racecheck-report all --error-exitcode 1 "%s" "$@"\n' \
        "${sanitizer}" "$(realpath "${tc_replay}")" >"${wrapper}"
      chmod +x "${wrapper}"
      if ! DYNG_TRIAD_REPLAY="${wrapper}" heavy python3 parity/compare.py triad_count \
        --backend cuda --mode both --counter algorithm --cases make-test --gpu "${gpu}" --jobs 4; then
        echo "racecheck of the make-test replays: FAILED"
        tc_ok=0
      fi
      rm -f "${wrapper}"
    else
      echo "the triad goldens or ${tc_replay} missing: the racecheck of the replays is skipped"
      tc_partial=1
    fi
  fi
  if [ "${tc_ok}" = 1 ] && [ "${tc_partial}" = 1 ]; then
    record "triad_count sanitizers (synccheck, initcheck; a coauth batch; racecheck)" partial
  elif [ "${tc_ok}" = 1 ]; then
    record "triad_count sanitizers (synccheck, initcheck; a coauth batch; racecheck)" passed
  else
    record "triad_count sanitizers (synccheck, initcheck; a coauth batch; racecheck)" FAILED
  fi
fi

if ! skipped experimental; then
  step "experimental::count_local_patterns: sanitizers and the installed-package consumer (GPU ${gpu})"
  lp_ok=1
  lp_tutorial="${build_dir}/cpp/tests/experimental/dyng_local_patterns_tutorial_tests"
  lp_tests="${build_dir}/cpp/tests/experimental/dyng_local_patterns_tests"
  if [ -z "${sanitizer}" ] || [ ! -x "${lp_tutorial}" ] || [ ! -x "${lp_tests}" ]; then
    echo "compute-sanitizer, ${lp_tutorial} or ${lp_tests} missing"
    lp_ok=0
  else
    for tool in memcheck racecheck synccheck; do
      extra=()
      if [ "${tool}" = racecheck ]; then extra=(--racecheck-report all); fi
      if ! sanitize "${sanitizer}" --tool "${tool}" "${extra[@]}" --error-exitcode 1 \
        "${lp_tutorial}" --gtest_brief=1 --gtest_filter='*cuda*:Tutorial.*'; then
        echo "compute-sanitizer --tool ${tool} ${lp_tutorial}: FAILED"
        lp_ok=0
      fi
    done
    if ! sanitize "${sanitizer}" --tool memcheck --error-exitcode 1 "${lp_tests}" --gtest_brief=1 \
      --gtest_filter='*/cuda'; then
      echo "compute-sanitizer --tool memcheck ${lp_tests}: FAILED"
      lp_ok=0
    fi
  fi
  if ! heavy ci/cmake_consumer.sh "${build_dir}"; then
    echo "ci/cmake_consumer.sh ${build_dir}: FAILED"
    lp_ok=0
  fi
  if [ "${lp_ok}" = 1 ]; then
    record "count_local_patterns (sanitizers on the tutorial and API tests; nvcc consumer)" passed
  else
    record "count_local_patterns (sanitizers on the tutorial and API tests; nvcc consumer)" FAILED
  fi
fi

# The steps of 0.4 (parity/certify.py GPU_LOCAL_STEPS[(0, 4)]): each milestone adds its steps below
# its own comment.
# M10 label_propagation
if ! skipped label_propagation; then
  step "label_propagation: CUDA tests, replays and sanitizers (GPU ${gpu})"
  lpr_ok=1
  lpr_partial=0
  lpr_dir="${build_dir}/cpp/tests/algorithms/label_propagation"
  lpr_unit="${lpr_dir}/dyng_label_propagation_cuda_tests"
  lpr_checker="${lpr_dir}/dyng_label_propagation_checker_cuda_tests"
  lpr_kit="${build_dir}/cpp/tests/dyng_label_propagation_conformance_cuda_tests"
  lpr_ops="${lpr_dir}/dyng_label_propagation_operators_cuda_tests"
  # row_layout::slack and the streaming mode (M10b, ADRs 0103 and 0104): 5k5 and 50k.
  lpr_slack="${lpr_dir}/dyng_label_propagation_slack_cuda_tests"
  lpr_slack_large="${lpr_dir}/dyng_label_propagation_slack_large_cuda_tests"
  lpr_compat="${build_dir}/tools/compat/dyng-compat-dynlp"
  lpr_replay="${build_dir}/cpp/tests/dyng_lp_replay"
  lpr_p="5k5_d1e-4_s42,50k_d1e-4_s42,500k_d1e-4_s42,5k5_d1e-6_s42,50k_d1e-6_s42"
  lpr_p="${lpr_p},5k5_d1e-4_s1,5k5_d1e-4_s2,50k_d1e-4_s1,50k_d1e-4_s2"
  lpr_out="${DYNG_GPU_RESULTS:-${build_dir}/label_propagation-records}"
  mkdir -p "${lpr_out}"
  if [ -z "${sanitizer}" ] || [ ! -x "${lpr_unit}" ] || [ ! -x "${lpr_checker}" ] ||
    [ ! -x "${lpr_kit}" ] || [ ! -x "${lpr_ops}" ] || [ ! -x "${lpr_compat}" ] ||
    [ ! -x "${lpr_replay}" ] || [ ! -x "${lpr_slack}" ] || [ ! -x "${lpr_slack_large}" ]; then
    echo "compute-sanitizer or a label_propagation executable missing"
    lpr_ok=0
  else
    for exe in "${lpr_unit}" "${lpr_checker}" "${lpr_kit}" "${lpr_ops}" "${lpr_slack}" \
      "${lpr_slack_large}"; do
      if ! heavy "${exe}" --gtest_brief=1; then
        echo "$(basename "${exe}"): FAILED"
        lpr_ok=0
      fi
    done
    lpr_goldens="${DYNG_SCRATCH}/goldens/label_propagation_trace/MANIFEST.sha256"
    if [ -f "${lpr_goldens}" ]; then
      if ! heavy python3 parity/compare.py label_propagation trace --exe "${lpr_compat}" \
        --backend cuda --cases "${lpr_p}" --json "${lpr_out}/trace-cuda.json"; then
        echo "the trace replays of P on cuda: FAILED"
        lpr_ok=0
      fi
      if grep -q '^CMAKE_BUILD_TYPE:STRING=Release' "${build_dir}/CMakeCache.txt" &&
        [ "${preset}" = "parity-cuda" ]; then
        if ! heavy python3 parity/compare.py label_propagation damped --exe "${lpr_compat}" \
          --config cuda-fused --cases "${lpr_p}" --json "${lpr_out}/damped-cuda-fused.json"; then
          echo "the damped byte parity of P (cuda-fused): FAILED"
          lpr_ok=0
        fi
        # The operators engine within AD6's frozen c x eps, its counts identical (M10b, ADR 0101).
        if ! heavy python3 parity/compare.py label_propagation operators --exe "${lpr_compat}" \
          --cases "${lpr_p}" --json "${lpr_out}/operators-cuda.json"; then
          echo "the operators engine against the fused engine's bits on P: FAILED"
          lpr_ok=0
        fi
      else
        echo "the damped byte parity needs --preset parity-cuda: skipped on ${preset}"
        lpr_partial=1
      fi
      # The in_place cloud under the certificate's rate rule (ADR 0111; the author's decision of
      # 2026-11-18 moved this step to it in R040, ADR 0110): the rule's 30 port and 30 original
      # runs per case, alternated on this GPU in one session; every port run still checked run by
      # run. It needs the unpatched original (parity/build_reference.sh --variant unpatched).
      lpr_original="$(parity/build_reference.sh --variant unpatched --print-dir \
        LabelPropagation-CUDA | tail -n 1)/bin/dynLP"
      if [ ! -x "${lpr_original}" ]; then
        echo "the unpatched original ${lpr_original} is missing (parity/build_reference.sh" \
          "--variant unpatched LabelPropagation-CUDA): the in_place rate rule is skipped"
        lpr_partial=1
      elif ! heavy python3 parity/compare.py label_propagation inplace --rate \
        --exe "${lpr_compat}" --original "${lpr_original}" --cases 5k5,50k \
        --json "${lpr_out}/inplace-cuda.json"; then
        echo "the in_place cloud at 5k5 and 50k under the rate rule (ADR 0111): FAILED"
        lpr_ok=0
      fi
      if ! heavy python3 parity/compare.py label_propagation oracle-port --exe "${lpr_compat}" \
        --replay "${lpr_replay}" --backend cuda --json "${lpr_out}/oracle-cuda.json"; then
        echo "the harmonic oracle on C (cuda): FAILED"
        lpr_ok=0
      fi
    else
      echo "the label_propagation goldens are missing: the replays are skipped"
      lpr_partial=1
    fi
    lpr_tmp="$(mktemp -d "${DYNG_SCRATCH}/runs/lp-sanitize.XXXXXX")"
    lpr_run() {  # <tool> <size> <batches> <rule> [extra...]: one dyng-compat-dynlp run under a tool
      local tool="$1" n="$2" b="$3" rule="$4"
      shift 4
      sanitize "${sanitizer}" --tool "${tool}" --error-exitcode 1 "${lpr_compat}" --totalNodes "${n}" \
        --numBatches "${b}" --avgDegree 5 --delta 0.0001 --seed 42 --update "${rule}" --quiet \
        --noGraphFiles --backend cuda --output "${lpr_tmp}/out" "$@" >/dev/null
    }
    for rule in damped inplace; do
      for size in "5000 5" "50000 10"; do
        # shellcheck disable=SC2086
        if ! lpr_run memcheck ${size} "${rule}" --noValidate; then
          echo "memcheck dyng-compat-dynlp ${size} ${rule}: FAILED"
          lpr_ok=0
        fi
      done
      if ! lpr_run initcheck 5000 5 "${rule}" --noValidate ||
        ! lpr_run initcheck 5000 5 "${rule}" --validate --check; then
        echo "initcheck dyng-compat-dynlp 5k5 ${rule} (with and without --check): FAILED"
        lpr_ok=0
      fi
      if ! lpr_run synccheck 5000 5 "${rule}" --noValidate; then
        echo "synccheck dyng-compat-dynlp 5k5 ${rule} (the small-frontier block): FAILED"
        lpr_ok=0
      fi
    done
    # The operators engine (damped only; M10b, ADR 0101).
    if ! lpr_run memcheck 50000 10 damped --noValidate --cuda-engine operators ||
      ! lpr_run initcheck 5000 5 damped --noValidate --cuda-engine operators ||
      ! lpr_run synccheck 5000 5 damped --noValidate --cuda-engine operators; then
      echo "memcheck / initcheck / synccheck dyng-compat-dynlp --cuda-engine operators: FAILED"
      lpr_ok=0
    fi
    # Slack rows and the streaming threshold at 50k (M10b, ADR 0103): the moves and the arena's
    # growth on the device.
    for rule in damped inplace; do
      if ! lpr_run memcheck 50000 10 "${rule}" --noValidate --layout slack --streaming-tau; then
        echo "memcheck dyng-compat-dynlp 50k ${rule} --layout slack --streaming-tau: FAILED"
        lpr_ok=0
      fi
    done
    rm -rf "${lpr_tmp}"
    # The sweep that fails every device allocation in turn is left out (its correct handling is
    # what the plain run checks; under memcheck it would take most of the step).
    if ! sanitize "${sanitizer}" --tool memcheck --leak-check full --error-exitcode 1 "${lpr_unit}" \
      --gtest_brief=1 --gtest_filter='-LabelPropagationCuda.EachDeviceAllocationFailureKeepsTheGuarantee'; then
      echo "memcheck ${lpr_unit} (the unit and input-contract tests): FAILED"
      lpr_ok=0
    fi
    # The slotted rows' device apply (the overflow near the int32 limit, the poison; M10a review).
    lpr_graph="${build_dir}/cpp/tests/dyng_graph_cuda_tests"
    if [ ! -x "${lpr_graph}" ] || ! sanitize "${sanitizer}" --tool memcheck --error-exitcode 1 \
      "${lpr_graph}" --gtest_brief=1 --gtest_filter='SlottedCuda.*:SlackCuda.*'; then
      echo "memcheck ${lpr_graph} (the slotted and slack device applies): FAILED"
      lpr_ok=0
    fi
    if ! sanitize "${sanitizer}" --tool racecheck --racecheck-report all --error-exitcode 1 \
      "${lpr_unit}" --gtest_brief=1 \
      --gtest_filter='LabelPropagationCuda.HubGolden:LabelPropagationCuda.OperatorsEngineHubGolden:LabelPropagation.*'; then
      echo "racecheck ${lpr_unit} (the propagation tests): FAILED"
      lpr_ok=0
    fi
  fi
  if [ "${lpr_ok}" = 1 ] && [ "${lpr_partial}" = 1 ]; then
    record "label_propagation (CUDA tests, kit, replays of P, in_place cloud, oracle; sanitizers)" partial
  elif [ "${lpr_ok}" = 1 ]; then
    record "label_propagation (CUDA tests, kit, replays of P, in_place cloud, oracle; sanitizers)" passed
  else
    record "label_propagation (CUDA tests, kit, replays of P, in_place cloud, oracle; sanitizers)" FAILED
  fi
fi

# M11 slack_csr / hyper_sssp
if ! skipped slack; then
  step "slack_csr storage on cuda: sanitizers and the make-test replays (GPU ${gpu})"
  sl_ok=1
  sl_partial=0
  sl_tests="${build_dir}/cpp/tests/dyng_hypergraph_cuda_tests"
  sl_replay="${build_dir}/cpp/tests/dyng_hsosp_replay"
  sl_goldens="${DYNG_SCRATCH}/goldens/hyper_sssp/mosp_escher"
  sl_records="${DYNG_GPU_RESULTS:-${build_dir}/hsosp-records}"
  if [ -z "${sanitizer}" ] || [ ! -x "${sl_tests}" ]; then
    echo "compute-sanitizer or ${sl_tests} missing"
    sl_ok=0
  else
    for tool in memcheck racecheck synccheck initcheck; do
      extra=()
      [ "${tool}" = racecheck ] && extra=(--racecheck-report all)
      [ "${tool}" = memcheck ] && extra=(--leak-check full)
      if ! CUDA_VISIBLE_DEVICES="${gpu}" sanitize "${sanitizer}" --tool "${tool}" "${extra[@]}" \
        --error-exitcode 1 "${sl_tests}" --gtest_brief=1 --gtest_filter='*Slack*/cuda'; then
        echo "compute-sanitizer --tool ${tool} ${sl_tests} (Slack*): FAILED"
        sl_ok=0
      fi
    done
    if [ -f "${sl_goldens}/MANIFEST.sha256" ] && [ -x "${sl_replay}" ]; then
      for tool in memcheck racecheck synccheck initcheck; do
        if ! CUDA_VISIBLE_DEVICES="${gpu}" sanitize "${sanitizer}" --tool "${tool}" \
          --error-exitcode 1 "${sl_replay}" --backend cuda --no-oracle \
          "${sl_goldens}/test/02-test_h2h_delta/dump.hsd.zst" >/dev/null; then
          echo "compute-sanitizer --tool ${tool} (the forced-overflow session): FAILED"
          sl_ok=0
        fi
      done
    else
      echo "the H-SOSP goldens or ${sl_replay} missing: the forced-overflow session is skipped"
      sl_partial=1
    fi
  fi
  if [ "${sl_ok}" = 1 ] && [ "${sl_partial}" = 1 ]; then
    record "slack_csr sanitizers (all four tools; a forced-overflow session)" partial
  elif [ "${sl_ok}" = 1 ]; then
    record "slack_csr sanitizers (all four tools; a forced-overflow session)" passed
  else
    record "slack_csr sanitizers (all four tools; a forced-overflow session)" FAILED
  fi
  if [ ! -f "${sl_goldens}/MANIFEST.sha256" ] || [ ! -x "${sl_replay}" ]; then
    echo "the H-SOSP goldens or ${sl_replay} missing; skipped"
    record "slack_csr replays (cuda, make test; ids, pairs, counters, device layout)" skipped
  elif mkdir -p "${sl_records}" && heavy python3 parity/compare.py hyper_sssp --part delta \
    --backend cuda --gpu "${gpu}" --cases t --exe "${sl_replay}" \
    --record "${sl_records}"; then
    record "slack_csr replays (cuda, make test; ids, pairs, counters, device layout)" passed
  else
    record "slack_csr replays (cuda, make test; ids, pairs, counters, device layout)" FAILED
  fi
fi
if ! skipped hyper_sssp; then
  step "hyper_sssp on cuda: sanitizers and the result replays of make test (GPU ${gpu})"
  hs_ok=1
  hs_partial=0
  hs_tests="${build_dir}/cpp/tests/algorithms/hyper_sssp/dyng_hyper_sssp_cuda_tests"
  hs_results="${build_dir}/cpp/tests/dyng_hsosp_results_cuda_tests"
  hs_replay="${build_dir}/cpp/tests/dyng_hsosp_replay"
  hs_goldens="${DYNG_SCRATCH}/goldens/hyper_sssp/mosp_escher"
  hs_records="${DYNG_GPU_RESULTS:-${build_dir}/hsosp-records}"
  if [ -z "${sanitizer}" ] || [ ! -x "${hs_tests}" ] || [ ! -x "${hs_results}" ]; then
    echo "compute-sanitizer, ${hs_tests} or ${hs_results} missing"
    hs_ok=0
  else
    for tool in memcheck racecheck synccheck initcheck; do
      extra=()
      [ "${tool}" = racecheck ] && extra=(--racecheck-report all)
      [ "${tool}" = memcheck ] && extra=(--leak-check full)
      for exe in "${hs_tests}" "${hs_results}"; do
        if ! CUDA_VISIBLE_DEVICES="${gpu}" sanitize "${sanitizer}" --tool "${tool}" "${extra[@]}" \
          --error-exitcode 1 "${exe}" --gtest_brief=1; then
          echo "compute-sanitizer --tool ${tool} ${exe}: FAILED"
          hs_ok=0
        fi
      done
    done
    if [ -f "${hs_goldens}/MANIFEST.sha256" ] && [ -x "${hs_replay}" ]; then
      for tool in memcheck racecheck synccheck initcheck; do
        for engine in fused operators; do
          if ! CUDA_VISIBLE_DEVICES="${gpu}" sanitize "${sanitizer}" --tool "${tool}" \
            --error-exitcode 1 "${hs_replay}" --algorithm by_id --check-compute --backend cuda \
            --cuda-engine "${engine}" "${hs_goldens}/test/07-hsospBench_smoke/dump.hsd.zst" \
            >/dev/null; then
            echo "compute-sanitizer --tool ${tool} (the forced-fallback sessions, ${engine}): FAILED"
            hs_ok=0
          fi
        done
      done
    else
      echo "the H-SOSP goldens or ${hs_replay} missing: the forced-fallback sessions are skipped"
      hs_partial=1
    fi
  fi
  if [ "${hs_ok}" = 1 ] && [ "${hs_partial}" = 1 ]; then
    record "hyper_sssp sanitizers (all four tools; the engine's tests, forced fallbacks)" partial
  elif [ "${hs_ok}" = 1 ]; then
    record "hyper_sssp sanitizers (all four tools; the engine's tests, forced fallbacks)" passed
  else
    record "hyper_sssp sanitizers (all four tools; the engine's tests, forced fallbacks)" FAILED
  fi
  if [ ! -f "${hs_goldens}/MANIFEST.sha256" ] || [ ! -x "${hs_replay}" ]; then
    echo "the H-SOSP goldens or ${hs_replay} missing; skipped"
    record "hyper_sssp replays (cuda, make test; three modes, both engines, update == compute)" skipped
  else
    hs_replays_ok=1
    mkdir -p "${hs_records}"
    for engine in automatic operators; do
      for mode in by_id by_id_public by_key; do
        if ! heavy python3 parity/compare.py hyper_sssp --part results --mode "${mode}" \
          --backend cuda --gpu "${gpu}" --cases t --check-compute --skip-verify \
          --cuda-engine "${engine}" --exe "${hs_replay}" --record "${hs_records}"; then
          hs_replays_ok=0
        fi
      done
    done
    if [ "${hs_replays_ok}" = 1 ]; then
      record "hyper_sssp replays (cuda, make test; three modes, both engines, update == compute)" passed
    else
      record "hyper_sssp replays (cuda, make test; three modes, both engines, update == compute)" FAILED
    fi
  fi
fi

if ! skipped plugin; then
  step "the CUDA plugin wheel from Python (GPU ${gpu})"
  scratch="${DYNG_SCRATCH:-${HOME}/Projects/dyng-work}"
  toolchain="${DYNG_WHEEL_TOOLCHAIN:-${scratch}/tools/manylinux228-tc}"
  tools="${DYNG_WHEEL_TOOLS:-${scratch}/tools/wheeltools}"
  wheels="${DYNG_GPU_PLUGIN_WHEELS:-}"
  if [ -z "${wheels}" ] && { [ ! -d "${toolchain}" ] || [ ! -x "${tools}/bin/auditwheel" ]; }; then
    echo "the wheel toolchain (${toolchain}, ${tools}) is missing (docs/developer/wheels.md); skipped"
    record "plugin wheel (pytest -m gpu)" skipped
  else
    pythons="${DYNG_GPU_PLUGIN_PYTHONS:-$(command -v python3.12 || command -v python3)}"
    # Both plugins when a CUDA 12 toolkit is at hand (DYNG_CUDA12_ROOT, or the development
    # machine's ${scratch}/tools/cuda-12.9): the dyng-cu12 plugin links CUDA 12's static runtime,
    # whose kernel registration differs from CUDA 13's (ADR 0109 part B), so its install test runs
    # the CUDA backend of its own build.
    cuda12="${DYNG_CUDA12_ROOT:-${scratch}/tools/cuda-12.9}"
    if [ -z "${DYNG_GPU_PLUGINS:-}" ] && [ -x "${cuda12}/bin/nvcc" ]; then
      DYNG_GPU_PLUGINS="cu12 cu13"
      export DYNG_CUDA12_ROOT="${cuda12}"
    fi
    # The step's own GPU selection: plugin_wheels.sh sets CUDA_VISIBLE_DEVICES itself.
    if [ -n "${wheels}" ]; then
      plugin_env=(DYNG_PLUGIN_TEST_ONLY=1 "DYNG_PLUGIN_OUT=${wheels}")
    else
      plugin_env=("DYNG_PLUGIN_OUT=${repo_root}/${build_dir}/plugin-wheels")
    fi
    if heavy env -u CUDA_VISIBLE_DEVICES "${plugin_env[@]}" "DYNG_PLUGINS=${DYNG_GPU_PLUGINS:-cu13}" \
      "DYNG_WHEEL_PYTHONS=${pythons}" "DYNG_TEST_GPU=${gpu}" ci/plugin_wheels.sh; then
      record "plugin wheel (pytest -m gpu)" passed
    else
      record "plugin wheel (pytest -m gpu)" FAILED
    fi
  fi
fi

if ! skipped tidy; then
  step "clang-tidy (naming rules, library sources, CUDA branches)"
  if ! command -v clang-tidy >/dev/null 2>&1; then
    echo "clang-tidy not found; skipped"
    record clang-tidy skipped
  else
    gcc_include="$("${CXX:-g++}" -print-file-name=include)"
    # The templates cpp/src/algorithms/_template and _template_hypergraph are not compiled
    # (scripts/new_algorithm.py instantiates them), as in ci/check.sh's tidy step.
    if git ls-files 'cpp/src/*.cpp' ':!:cpp/src/algorithms/_template/*' \
      ':!:cpp/src/algorithms/_template_hypergraph/*' |
      heavy xargs -r -n 1 -P "$(nproc)" clang-tidy \
      -p "${build_dir}" --quiet --checks='-*,readability-identifier-naming' \
      --warnings-as-errors='*' "--extra-arg=-isystem${gcc_include}" \
      --extra-arg=-Wno-deprecated-declarations; then
      record clang-tidy passed
    else
      record clang-tidy FAILED
    fi
  fi
fi

mkdir -p "${build_dir}"
{
  echo "### ci/gpu_local.sh: ${preset}"
  echo
  dirty="$(git diff --quiet HEAD -- || echo ' (dirty tree)')"
  gpu_name="$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader -i "${gpu}" \
    2>/dev/null || echo "GPU ${gpu}")"
  toolkit="$(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/CUDA \1/p')"
  echo "commit $(git rev-parse --short HEAD)${dirty}; GPU ${gpu}: ${gpu_name}; ${toolkit}"
  echo
  echo "| step | result |"
  echo "|---|---|"
  printf '%s\n' "${results[@]}"
  echo
  # Outside the table (certify.py reads its rows only): the racecheck runs retried once (ADR 0112).
  if [ "${#sanitizer_retries[@]}" -eq 0 ]; then
    echo "Sanitizer runs retried after a process death (ADR 0112): none."
  else
    echo "Sanitizer runs retried after a process death (ADR 0112): ${#sanitizer_retries[@]}."
    printf -- '- %s\n' "${sanitizer_retries[@]}" | tr '|' '/'
  fi
} >"${summary}"
echo
cat "${summary}"

if [ -n "${comment_pr}" ]; then
  if command -v gh >/dev/null 2>&1; then
    gh pr comment "${comment_pr}" --body-file "${summary}"
  else
    echo "gh not found; the summary is in ${summary}" >&2
  fi
fi

if [ "${#failed[@]}" -gt 0 ]; then
  echo "ci/gpu_local.sh: FAILED: ${failed[*]}"
  exit 1
fi
echo "ci/gpu_local.sh: all steps passed"
