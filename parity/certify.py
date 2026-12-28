#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 The dynG Authors
# SPDX-License-Identifier: Apache-2.0
"""Write the parity certificate of a release (PLAN Sections 8.3 and 10.3, steps 1-3).

    parity/certify.py check --version 0.1.0rc1 --name asan --command "ctest --preset asan" \\
                            --ctest-log asan-ctest.log [--commit <sha>]
    parity/certify.py check --version 0.1.0rc1 --name gpu_local --command ci/gpu_local.sh \\
                            --gpu-summary build/dev-cuda/gpu_local_summary.md
    parity/certify.py check --version 0.1.0rc1 --name mutation-sssp \\
                            --command "parity/mutate.py run" --json-verdict mutation-sssp.json
    parity/certify.py equivalence --version 0.1.0rc1 --measured d13d393 --clone <clean clone>
    parity/certify.py write --version 0.1.0rc1 [--results benchmarks/results/0.1.0rc1]

Everything the certificate states is read from files under benchmarks/results/<version>/, which
are committed with it:

  <suite>.json      the summaries parity/bench_suite.py writes (the performance gates of
                    benchmarks/paper/<suite>.yaml against the unpatched originals) and the
                    compacted harness records next to them;
  parity-*.json     the golden replays (parity/compare.py and compare.py cycle_count --json;
                    compare.py triad_count --certificate, config <backend>[/t<N>]:triad/<mode>):
                    each golden set's manifest digest, the case x configuration matrix, the
                    tolerance and the verdict; for the CBST trace sets (kind cbst_trace, M8a)
                    the store's replays under the presets (config device:<preset>/<fields>) and,
                    from 0.3, the hypergraph container's replays of their batch records (the
                    hypergraph-id schema, config <backend>:hypergraph_ids/<feature>, M8b);
  checks.json       the other release checks (sanitizer presets, compute-sanitizer, mutation
                    CTests, check scripts), each with its command, commit, result and counts,
                    added one at a time by `certify.py check`;
  equivalence.json  (only when needed) builds of a measured commit and of the release that
                    differ only in METADATA_PATHS, compared by `certify.py equivalence`.

`write` assembles benchmarks/results/<version>/parity.json: the commit of the release and the
commits whose builds were measured (each must have the release commit's sources: `git diff
<measured> <release> -- <paths>` is empty, with the library paths of CODE_PATHS for the gates, the
replays and `check --scope library`, and the C++ tests too for a test-suite check, or the
certificate fails; the one exception is a library-scope difference confined to METADATA_PATHS for
which equivalence.json shows the measured programs unchanged), the hardware, driver, CUDA and
compiler versions, the build presets of the measured builds, the pinned originals (commit,
baseline SHA, upstream, which copy serves what), every golden set of parity/goldens.toml with its
manifest SHA-256, the SHA-256 of every case and every replay's pass/fail matrix (case x backend x
configuration), the tolerances used, the performance-gate table (every gated region: medians,
ratio, gate, verdict; the recorded default-clock readings separately) and the checks. It also
rewrites the generated part of README.md (between the certify markers) from the certificate. Exit
1 if any part failed or is missing; the certificate is written either way, with the reason.

The performance part needs the summary of every suite of REQUIRED_SUITES whose release series has
come (sssp's ipdps25_dynamosp_sosp and cycle_count's ieee_tc_dyntrucy from 0.1, mosp's
ipdps25_dynamosp_mosp from 0.2: a 0.2 certificate without the mosp gates fails; triad_count's
ipdps26_escher and tkde26_escher_plus from 0.3), and each summary must hold a gated reading of
every gated metric of its suite file on every backend it is gated on. From 0.3 the triad goldens
(kind triad_count, M9a) need the replays of every backend of their coverage table by key and by
content with the algorithm counter (TRIAD_REPLAYS_SINCE). `write --dry-run <algorithm>` judges one
algorithm's suites and golden sets only and lists every other part as outside the dry run.
Every gated row is recomputed from the compacted record next to its summary and the suite file's
tolerance (recheck_gates). The checks part needs every check of REQUIRED_CHECKS of the version's
series, each with at least its scope (and gpu_local the steps of its series, GPU_LOCAL_STEPS); the
golden-mutation record is read against `parity/mutate.py list` (golden_mutations).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from fnmatch import fnmatchcase
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SCHEMA = 1
# What a measured build is made of (the library, the compat tools, the build system, the
# bibliography compiled in for dyng::citation()), and what a test-suite check runs in addition
# (the C++ tests). The performance gates, the golden replays and the golden mutations need the
# release's library sources; a test-suite check also its tests. VERSION is deliberately not a
# library path: it only names the build (dyng::version(), the package version), and a release
# candidate's measurements certify the final release whose VERSION differs only there
# (docs/developer/release.md, step 9).
LIBRARY_PATHS = [
    "cpp/include",
    "cpp/src",
    "cpp/CMakeLists.txt",
    "tools",
    "cmake",
    "CMakeLists.txt",
    "CMakePresets.json",
    "docs/references.bib",
]
# The C++ test suites also build and run the examples and the README's C++ quickstart (extracted
# from README.md at configure time, examples/cpp/CMakeLists.txt), and replay the reader fuzzers'
# seed corpus and regressions (cpp/fuzz, in every test build).
TEST_PATHS = [*LIBRARY_PATHS, "cpp/tests", "cpp/fuzz", "examples", "README.md"]
# What the distributions are built from and checked with: every member of the sdist (the library,
# the tests, the Python package, the metadata files, the licences and the other top-level files
# pyproject.toml's sdist.exclude keeps in; parity/tests checks that sdist_members() is covered),
# the scripts and workflows that build and check the core distributions (release.yml's select,
# wheels.yml, ci/wheels.sh, ci/wheel_check.py) and those of the CUDA plugin wheels built from that
# sdist (from 0.2: ci/plugin_wheels.sh, the plugins' pyproject and licence files, the pinned
# toolkits, cibuildwheel's plugin build, the smoke test).
PACKAGING_PATHS = [
    *TEST_PATHS,
    "python",
    "pyproject.toml",
    "VERSION",
    "CHANGELOG.md",
    "CITATION.cff",
    "LICENSE",
    "LICENSES",
    "NOTICE",
    "THIRD_PARTY_LICENSES.txt",
    "THIRD_PARTY_LICENSES_CUDA.txt",
    "AUTHORS.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "REUSE.toml",
    "environment.yml",
    "ruff.toml",
    ".gitattributes",
    ".gitignore",
    "ci/wheels.sh",
    "ci/wheel_check.py",
    "ci/cibw_test.py",
    "ci/wheel-toolchain.yml",
    "ci/plugin_wheels.sh",
    "ci/plugin_pyproject.py",
    "ci/plugin_smoke.py",
    "ci/without_cuda_driver.sh",
    "ci/cuda_toolkit.py",
    "ci/cuda_toolkits.toml",
    "ci/cibw_plugin.sh",
    "ci/cibw_plugin_repair.sh",
    "ci/cibuildwheel-plugin.toml",
    ".github/workflows/release.yml",
    ".github/workflows/wheels.yml",
]
# A check of the whole tree (ci/check.sh, ci/gpu_local.sh: the scripts, the docs, the harness):
# every tracked file but the results of the releases, which are committed after the checks.
REPO_PATHS = [".", ":(exclude)benchmarks/results"]
CODE_PATHS = {
    "library": LIBRARY_PATHS,
    "tests": TEST_PATHS,
    "packaging": PACKAGING_PATHS,
    "repo": REPO_PATHS,
}
# The sources that detect the mutations of a GoogleTest suite of parity/mutate.py (the cbst,
# hypergraph, triad_count, kit and oracle suites: their executables and the committed data they
# read), beside the library: a golden-mutation record with such rows must have them too (ADR 0061
# section 4). Narrower than the tests scope: README.md, the examples and the fuzzers are not part
# of those executables, so a final release that changes only them keeps its record.
GTEST_MUTATION_PATHS = ["cpp/tests"]
# The scopes from the narrowest to the widest: a record of a wider scope covers a narrower one.
SCOPE_ORDER = ["library", "tests", "packaging", "repo"]
SCOPE_HELP = {
    "library": "a build of the library and the tools (the gates, the replays, mutate.py)",
    "tests": "a test suite of the C++ tests (the sanitizer presets, ctest -L mutation)",
    "packaging": "the distributions (select, ci/wheels.sh, twine, wheel_check, the venvs)",
    "repo": "a check of the whole tree (ci/check.sh, ci/gpu_local.sh)",
}
# The committed fixtures of cpp/tests/data: where each set comes from and the tests comparing it.
FIXTURES = REPO / "parity" / "fixtures" / "fixtures.toml"
# Library sources that no measured program reads: the algorithm registry's metadata (the manifests
# and the table scripts/regen.py generates from them). A measured commit whose
# library differs from the release's only in these files still certifies the release's
# performance gates, golden replays and golden mutations (never a test-suite check, whose tests
# read them) when equivalence.json shows, for both commits built in the same place with the same
# VERSION, that the compat tools are byte-identical and libdyng differs only inside `functions`,
# with every section and every symbol at the same address (`certify.py equivalence`).
# Every algorithm's manifest (mosp from 0.2, the tutorial algorithms too; not the `_template`).
ALGORITHM_MANIFESTS = sorted(
    p.parent.name
    for p in (REPO / "cpp" / "src" / "algorithms").glob("*/manifest.toml")
    if not p.parent.name.startswith("_")
)
METADATA_PATHS = {
    "cpp/src/core/registry_table.inc": {
        "what": "the algorithm registry table generated from the manifests by scripts/regen.py "
        "(names, titles, maturity, backends, citation keys), read only by dyng::algorithms()",
        "functions": ["dyng::algorithms()", "dyng::algorithms() [clone .cold]"],
    },
    **{
        f"cpp/src/algorithms/{name}/manifest.toml": {
            "what": f"the manifest of {name} (PLAN 4.8), read only by scripts/regen.py, which "
            "generates the registry table from it; no build reads it",
            "functions": [],
        }
        for name in ALGORITHM_MANIFESTS
    },
}
# What `equivalence` builds and compares: the measured programs and the library they load (the
# targets and files one per line; from 0.4 each milestone adds its own below its comment).
EQUIVALENCE_PRESETS = ["parity", "parity-cuda"]
EQUIVALENCE_TARGETS = [
    "dyng-compat-mosp",
    "dyng-compat-cycle-enum",
    # M10 label_propagation
    "dyng-compat-dynlp",
    # M11 slack_csr / hyper_sssp
    "dyng-compat-hsosp",
    "dyng-compat-escher",
]
EQUIVALENCE_FILES = [
    "cpp/libdyng.so",
    "tools/compat/dyng-compat-mosp",
    "tools/compat/dyng-compat-cycle-enum",
    # M10 label_propagation
    "tools/compat/dyng-compat-dynlp",
    # M11 slack_csr / hyper_sssp
    "tools/compat/dyng-compat-hsosp",
    "tools/compat/dyng-compat-escher",
]
# Sections that may differ besides the listed functions' code: the build id, the unwind tables
# (a listed function's frame range and call-site table) and the symbol tables (its size, which the
# symbol comparison restricts to the listed functions).
EQUIVALENCE_FREE_SECTIONS = {
    ".note.gnu.build-id",
    ".eh_frame",
    ".eh_frame_hdr",
    ".gcc_except_table",
    ".symtab",
    ".dynsym",
}
# The golden sets of parity/goldens.toml every certificate must replay, and the backends each
# must cover (a replay record names its configurations; "cuda" matches cuda, cuda/int64,
# cuda-operators, ...). mosp_scale (0.2, M7) is the paper-scale set of SHA-256 digests
# (`compare.py mosp_scale`); it has no manifest, so its replays must cover every case instead.
REQUIRED_REPLAYS = {
    "sssp": ["sequential", "openmp", "cuda"],
    "cycle_count": ["sequential", "openmp"],
    "cycle_count_cuda": ["cuda"],
    "mosp_scale": ["sequential", "openmp", "cuda"],
}
# The CBST trace goldens of M8a (kind "cbst_trace"): every certificate must replay each set
# through the dynG store under its original's preset and under dynG's default preset (the
# records `compare.py cbst_trace --store device --certificate <dir>` writes, as ci/gpu_local.sh
# does; config "device:<preset>/<fields>"). A set without them fails the certificate (M8a review:
# they were listed without entering the verdict).
CBST_ORIGINAL_PRESET = {"ESCHER-GPU": "escher_gpu", "MOSP_ESCHER": "mosp_escher"}
CBST_REQUIRED_PRESETS = ("<original>", "dyng_default")
# The container-level replays of the hypergraph (M8b; parity/hypergraph_ids.py, the
# hypergraph-id schema: config "<backend>[/t<N>]:hypergraph_ids/<feature>"), required from the
# 0.3 series (the hypergraph container is part of 0.3.0, Appendix F): the batch records of every
# CBST trace set with hypergraph batches replayed through dyng::hypergraph with the originals'
# ids and rows on every backend (feature: the id mode, by_id or both), and ESCHER-GPU's sets
# also with the line graph against A's H2H after every batch on cuda (feature line_graph). The
# records are written by `compare.py hypergraph_ids --certificate <results>`.
HYPERGRAPH_ID_REPLAYS = {
    "cbst_trace_escher_gpu_test": {"ids": ["sequential", "openmp", "cuda"], "line_graph": ["cuda"]},
    "cbst_trace_escher_gpu_coauth50k": {
        "ids": ["sequential", "openmp", "cuda"],
        "line_graph": ["cuda"],
    },
    "cbst_trace_escher_gpu_syn1m": {
        "ids": ["sequential", "openmp", "cuda"],
        "line_graph": ["cuda"],
    },
    "cbst_trace_mosp_escher_test": {
        "ids": ["sequential", "openmp", "cuda"],
        "whole_sessions": {"backends": ["sequential", "openmp", "cuda"], "since": (0, 4)},
    },
    "cbst_trace_mosp_escher_dblp50k_hyperedge": {
        "ids": ["sequential", "openmp", "cuda"],
        "whole_sessions": {"backends": ["sequential", "openmp", "cuda"], "since": (0, 4)},
    },
    # From 0.4 (M11a criterion 21): MOSP_ESCHER's vertex-kind DBLP sessions, which escher storage
    # stops at their first batch, replayed whole on slack_csr storage.
    "cbst_trace_mosp_escher_dblp50k_vertex": {
        "since": (0, 4),
        "whole_sessions": ["sequential", "openmp", "cuda"],
    },
}
# The series from which an entry of HYPERGRAPH_ID_REPLAYS is required: an entry's own "since", a
# feature's own ({"backends": [...], "since": (major, minor)}), else HYPERGRAPH_ID_SINCE. From 0.4
# MOSP_ESCHER's sessions replayed whole with their incidence edits on slack_csr storage (M11a: the
# M8b stop at the first vertex-kind batch removed; `hypergraph_ids.py --storage slack_csr
# --certificate`, feature slack_csr) are the feature whole_sessions; the 0.3 requirements are
# unchanged.
HYPERGRAPH_ID_SINCE = (0, 3)
# The triad_count golden replays (M9a, ADR 0056): from the 0.3 series (triad_count is part of
# 0.3.0, Appendix F; decision D2) a certificate needs, for every backend of the set's coverage
# table (parity/goldens.toml [sets.<set>.coverage], decision D6), passed replays with the
# algorithm counter by key and by content (`compare.py triad_count --counter algorithm --mode
# both --certificate <results>`: config "<backend>[/t<N>]:triad/<mode>"), covering every case
# the table gives that backend: all four patterns, h_motif and StatHyper's types 1-3. Not part of
# REQUIRED_REPLAYS: a 0.1 or 0.2 certificate lists the set without requiring it.
TRIAD_REPLAYS_SINCE = (0, 3)
TRIAD_MODES = ("by_key", "by_content")
# M10 label_propagation
# LabelPropagation-CUDA's golden kinds (M10a step 5, ADR 0078): from the 0.4 series (the
# TRIAD_REPLAYS_SINCE precedent; label_propagation is part of 0.4.0, Appendix F) a certificate
# needs each set replayed on the backends below (`compare.py label_propagation <kind> --json` and
# `compare.py label_propagation certificate`: config "<backend>:lp/<kind>"): the generator on
# sequential, the stage trace on sequential and cuda, damped byte parity and the hub golden on the
# fused engine from a parity-cuda build only (the record's build is checked), IrLP and the
# in_place distribution on cuda, and the harmonic oracle on sequential and cuda (C at delta 1e-6
# in CI, L at delta 1e-4 as the release replay: the set's coverage table). The calibrated kinds
# (inplace, oracle) pass only with the tolerance recomputed from the committed calibration record
# (frozen_tolerance_problems); the in_place set's cases by the rate rule of ADR 0111 (the author's
# decision of 2026-11-18), recomputed from the replay's tables (rate_rule_problems). A 0.3 or
# older certificate lists the sets without a verdict.
LABEL_PROPAGATION_REPLAYS_SINCE = (0, 4)
LABEL_PROPAGATION_REPLAYS = {
    "label_propagation_generator": ["sequential"],
    "label_propagation_trace": ["sequential", "cuda"],
    "label_propagation_damped": ["cuda-fused"],
    "label_propagation_hub": ["cuda-fused"],
    "label_propagation_irlp": ["cuda"],
    "label_propagation_inplace": ["cuda"],
    "label_propagation_oracle": ["sequential", "cuda"],
}
LABEL_PROPAGATION_PARITY_CUDA = ("label_propagation_damped", "label_propagation_hub")
# The cases a set without a coverage table needs on each of its backends (M10a review): its
# [sets.<name>.cases] table, the in_place thresholds' cases, or these (the hub golden has none).
LABEL_PROPAGATION_FIXED_CASES = {"label_propagation_hub": ["hub"]}
LABEL_PROPAGATION_CALIBRATED = ("label_propagation_inplace", "label_propagation_oracle")
# The features of a hypergraph-id config that count as an id replay.
HYPERGRAPH_ID_MODES = {
    "ids": ("by_id", "both"),
    "line_graph": ("line_graph",),
    "whole_sessions": ("slack_csr",),
}
# The hyper_sssp golden replays (M11a, ADR 0081; criterion 21): from the 0.4 series (hyper_sssp is
# part of 0.4.0, Appendix F) a certificate needs, for every backend and parity mode of the set's
# [modes] table (parity/goldens.toml; the coverage of HD2, decided by the author on 2026-10-28),
# passed replays (config "<backend>:hyper_sssp/<by_id|by_id_public|by_key>") covering every case
# the table gives that mode ("test" = every make-test case, "paper" = every paper configuration).
# A 0.1-0.3 certificate lists the set without a verdict.
HYPER_SSSP_REPLAYS_SINCE = (0, 4)
HYPER_SSSP_MODES = ("by_id", "by_id_public", "by_key")
# The slack_csr store check of the same set (criteria 8 and 10: ids, pairs and counters by id on
# the CUDA store, every make-test session and every paper configuration; `compare.py hyper_sssp
# --part delta --backend cuda --certificate`, config "cuda:hyper_sssp/store").
HYPER_SSSP_STORE = {"cuda": ["test", "paper"]}
# The CUDA engines whose replays a 0.4 certificate needs (M11b criterion 11; HD13, ADR 0095): every
# cuda requirement of the [modes] table holds for engine::automatic (config "cuda:...", the as-is
# kernels) and for the shared sssp engine engine::operators (`compare.py hyper_sssp --cuda-engine
# operators --certificate`, config "cuda-operators:..."). The store check is the container's, one
# for both engines.
HYPER_SSSP_CUDA_ENGINES = ("cuda", "cuda-operators")
# The performance suites a certificate needs (benchmarks/paper/<suite>.yaml), each from the release
# series on which its algorithm's gates became part of the release (PLAN 8.6, Appendix F): sssp and
# cycle_count from 0.1, mosp from 0.2 (stable in 0.2.0, the author's decision of 2026-10-07). A
# certificate of a version that does not parse as <major>.<minor> needs every suite. Each summary
# must also hold every gated metric of its suite (`missing_gates`): a reading of every gated
# region on every backend the suite gates it on. From 0.4 each milestone adds its suites below its
# comment.
REQUIRED_SUITES = {
    "ipdps25_dynamosp_sosp": {"algorithm": "sssp", "since": (0, 1)},
    "ieee_tc_dyntrucy": {"algorithm": "cycle_count", "since": (0, 1)},
    "ipdps25_dynamosp_mosp": {"algorithm": "mosp", "since": (0, 2)},
    # triad_count against ESCHER-GPU (M9a; 0.3, decision D8): the timing gates of the ESCHER paper
    # and the memory gates (store accounting, the Nsight Systems peak, decision D1) of ESCHER+.
    "ipdps26_escher": {"algorithm": "triad_count", "since": (0, 3)},
    "tkde26_escher_plus": {"algorithm": "triad_count", "since": (0, 3)},
    # M10 label_propagation
    # label_propagation against LabelPropagation-CUDA (M10a; 0.4, AD2-AD4): update[sum],
    # end_to_end and the device memory of every gate case on the damped schedule, and AD4's 50m
    # release-only reading when its release gate state is "gated" (missing_gates).
    "ics26_dynlp": {"algorithm": "label_propagation", "since": (0, 4)},
    # M11 slack_csr / hyper_sssp
    # hyper_sssp against MOSP_ESCHER (M11a; 0.4, HD3-HD6): the per-batch timing gates of the 16
    # paper configurations, end to end, and the memory gates (the nsys peak, D1; graph_mb's scope).
    "ia3_hsosp": {"algorithm": "hyper_sssp", "since": (0, 4)},
}
# The release checks a certificate needs (checks.json), each from the release series on which it
# became part of the release (docs/developer/release.md, steps 1-4), with the narrowest scope its
# record may have (a record of a wider scope covers it), "until" the series that replaced it,
# and the steps a gpu_local record must have passed. The golden mutations: mutation-sssp in 0.1,
# mutation-goldens (every mutation of `parity/mutate.py list`) from 0.2, whose record is read
# (golden_mutations()).
REQUIRED_CHECKS = {
    "asan": {"since": (0, 1), "scope": "tests"},
    "tsan": {"since": (0, 1), "scope": "tests"},
    "tsan-openmp": {"since": (0, 2), "scope": "tests"},
    "mutation-ctests": {"since": (0, 1), "scope": "tests"},
    "mutation-sssp": {"since": (0, 1), "until": (0, 2), "scope": "library"},
    "mutation-goldens": {"since": (0, 2), "scope": "library"},
    "distributions": {"since": (0, 1), "scope": "packaging"},
    "check-parity": {"since": (0, 1), "scope": "repo"},
    "api-check": {"since": (0, 2), "scope": "repo"},
    "gpu_local": {"since": (0, 1), "scope": "repo", "steps": "GPU_LOCAL_STEPS"},
}
# The steps of ci/gpu_local.sh (by their names in its summary) that a gpu_local record must have
# passed, by the release series that added them to the release (ADR 0062): a step recorded
# "skipped" (DYNG_GPU_SKIP, or inputs missing) or "partial" (a part of it skipped because its
# inputs are missing) does not count. From 0.1 the build, the GPU and CPU tests, the CUDA golden
# corpora and compute-sanitizer on sssp and cycle_count; from 0.2 mosp's synccheck, the CUDA
# plugin wheel and clang-tidy over the CUDA branches; from 0.3 the CBST store's, the hypergraph
# container's and triad_count's sanitizers and replays and count_local_patterns (R030 review: until
# then only memcheck, synccheck and racecheck were required, so a 0.3 record with the new steps
# skipped would have certified); from 0.4 the steps of M10 and M11, each milestone in its own
# commented sub-list of the one (0, 4) key (a second (0, 4) key would silently replace the first);
# from 0.5 the steps of the code on several GPUs, in the one (0, 5) key in the same way.
GPU_LOCAL_STEPS = {
    (0, 1): [
        "build",
        "ctest -L gpu",
        "ctest -L cpu",
        "parity (cuda goldens)",
        "parity (cycle_count cuda goldens)",
        "memcheck",
        "synccheck",
        "synccheck (cycle_count)",
        "racecheck",
    ],
    (0, 2): ["synccheck (mosp)", "plugin wheel (pytest -m gpu)", "clang-tidy"],
    (0, 3): [
        "cbst sanitizers (racecheck, synccheck, initcheck)",
        "cbst replays (device, small sets)",
        "cbst replays (device, default preset)",
        "cbst bin/main recorded and replayed once",
        "cbst lockstep with the host model (compact after every op; every preset)",
        "hypergraph sanitizers (racecheck, synccheck, initcheck)",
        "hypergraph replays (cuda, small sets; ids, rows, line graph, legacy generator)",
        "triad_count sanitizers (synccheck, initcheck; a coauth batch; racecheck)",
        "count_local_patterns (sanitizers on the tutorial and API tests; nvcc consumer)",
    ],
    (0, 4): [
        # M10 label_propagation
        "label_propagation (CUDA tests, kit, replays of P, in_place cloud, oracle; sanitizers)",
        # M11 slack_csr / hyper_sssp
        "slack_csr sanitizers (all four tools; a forced-overflow session)",
        "slack_csr replays (cuda, make test; ids, pairs, counters, device layout)",
        "hyper_sssp sanitizers (all four tools; the engine's tests, forced fallbacks)",
        "hyper_sssp replays (cuda, make test; three modes, both engines, update == compute)",
    ],
    (0, 5): [
        # Code on several parts (ADR 0131)
        "two-gpu (parts on both cards, broken exchanges)",
    ],
}
# The results of a step of ci/gpu_local.sh that are not a failure (only "passed" counts as run).
GPU_STEP_RESULTS_OK = ("passed", "skipped", "partial")
RELEASE_SERIES = re.compile(r"^v?(\d+)\.(\d+)(?:[.\-+a-z]|$)", re.I)
# A region of a summary named after its metric: "sosp_update obj1" (per objective),
# "update[resident]", "device_memory[original]" (cycle_count's scopes), "store_memory[b2]"
# (triad_count's store accounting per point). A metric that is itself a row ("update[b1]",
# triad_count's per-batch gate) is read by that row only (missing_gates).
REGION_SUFFIX = re.compile(r"(?: obj\d+|\[[^\]]*\])$")
# "100% tests passed out of 595" (CMake 4) or "95% tests passed, 1 tests failed out of 20".
CTEST = re.compile(r"(\d+)% tests passed(?:, (\d+) tests? failed)? out of (\d+)")
# One test of ctest's progress output: "  3/595 Test   #1: Name ......   Passed    0.09 sec"
# (or "***Failed", "***Skipped", "***Not Run", "***Timeout", "***Exception: ...").
CTEST_TEST = re.compile(
    r"^\s*\d+/\d+ Test\s+#\d+: (?P<name>.+?)\s(?:\.+\s*)?(?:\*\*\*)?(?P<status>Passed|Failed|"
    r"Skipped|Not Run|Timeout|Exception[^\d]*?|SEGFAULT|Subprocess aborted|Child aborted)"
    r"\s+[\d.]+ sec\s*$",
    re.M,
)
ANSI = re.compile(r"\x1b\[[0-9;]*m")
# The lines of an evidence file kept in its committed excerpt: step headers and result lines.
EXCERPT = re.compile(
    r"^(==>|== |###|\| |ok |rc=|Checking|.*\btests passed\b|.*\d+ passed\b|.*: OK\b|.*\bPASSED\b|"
    r".*\bFAILED\b|.*\bfailed\b|.*all (checks|steps) passed|kind=|version=|prerelease=|.*refused|"
    r"The following tests|\d+ - .*\((Skipped|Failed|Not Run|Timeout)\))"
)
EXCERPT_LINES = 400
BEGIN = "<!-- certify:begin (generated by parity/certify.py write; do not edit by hand) -->"
END = "<!-- certify:end -->"


def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(REPO), *args], text=True).strip()


def head_commit() -> tuple[str, bool]:
    head = git("rev-parse", "HEAD")
    dirty = subprocess.run(["git", "-C", str(REPO), "diff", "--quiet", "HEAD"]).returncode != 0
    return head, dirty


def resolve(commit: str) -> str | None:
    """The full SHA of `commit` (a "+dirty" suffix ignored); None if it is not a known commit."""
    base = commit.split("+", 1)[0]
    if not re.fullmatch(r"[0-9a-f]{7,40}", base):
        return None
    out = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "--verify", "--quiet", f"{base}^{{commit}}"],
        capture_output=True,
        text=True,
    )
    return out.stdout.strip() if out.returncode == 0 else None


def code_diff(commit: str, head: str, scope: str = "library") -> list[str] | None:
    """The files of CODE_PATHS[scope] that differ between `commit` and `head`; None if unknown."""
    return paths_diff(commit, head, CODE_PATHS[scope])


def paths_diff(commit: str, head: str, paths: list[str]) -> list[str] | None:
    """The files under `paths` that differ between `commit` and `head`; None if unknown."""
    base = resolve(commit)
    if base is None:
        return None
    out = git("diff", "--name-only", base, head, "--", *paths)
    return sorted(out.splitlines())


def equivalent(commit: str, head: str, diff: list[str], results: Path) -> dict | None:
    """The passed equivalence.json pair that covers `commit` -> `head` with exactly `diff`."""
    path = results / "equivalence.json"
    base = resolve(commit)
    if not diff or base is None or not set(diff) <= set(METADATA_PATHS) or not path.is_file():
        return None
    for pair in json.loads(path.read_text()).get("pairs", []):
        if (
            pair.get("passed") is True
            and resolve(pair.get("measured", "")) == base
            and sorted(pair.get("differing_paths", [])) == diff
            and code_diff(pair.get("release", ""), head) == []
        ):
            return pair
    return None


def same_code(
    commit: str, head: str, scope: str = "library", results: Path | None = None
) -> bool | None:
    """True if `commit` has the sources of `head` in CODE_PATHS[scope] (or, in the library scope
    with `results`, differs only in METADATA_PATHS with a passed equivalence record there);
    None if unknown."""
    diff = code_diff(commit, head, scope)
    if diff is None:
        return None
    if not diff:
        return True
    return (
        scope == "library"
        and results is not None
        and equivalent(commit, head, diff, results) is not None
    )


def tool_version(argv: list[str], line: int = 0) -> str | None:
    if not shutil.which(argv[0]) and not Path(argv[0]).is_file():
        return None
    try:
        out = subprocess.run(argv, capture_output=True, text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    lines = out.splitlines()
    return lines[line] if lines else None


def environment() -> dict:
    """The machine and the toolchain, without host or user names."""
    cpu = platform.processor()
    try:
        for row in open("/proc/cpuinfo"):
            if row.startswith("model name"):
                cpu = row.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    memory_gb = None
    try:
        for row in open("/proc/meminfo"):
            if row.startswith("MemTotal"):
                memory_gb = round(int(row.split()[1]) / 1024 / 1024, 1)
    except OSError:
        pass
    gpus, driver, cuda_driver = [], None, None
    if shutil.which("nvidia-smi"):
        query = "--query-gpu=index,name,driver_version,memory.total,compute_cap"
        out = subprocess.run(
            ["nvidia-smi", query, "--format=csv,noheader"], capture_output=True, text=True
        ).stdout
        for row in out.strip().splitlines():
            idx, name, drv, mem, cap = [x.strip() for x in row.split(",")]
            gpus.append({"index": int(idx), "name": name, "memory": mem, "compute_capability": cap})
            driver = drv
        banner = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
        m = re.search(r"CUDA Version:\s*([0-9.]+)", banner)
        cuda_driver = m.group(1) if m else None
    nvcc = os.environ.get("CUDACXX") or shutil.which("nvcc") or "/usr/local/cuda-13.1/bin/nvcc"
    os_name = None
    try:
        for row in open("/etc/os-release"):
            if row.startswith("PRETTY_NAME="):
                os_name = row.split("=", 1)[1].strip().strip('"')
    except OSError:
        pass
    return {
        "hardware": {
            "cpu": cpu,
            "logical_cpus": os.cpu_count(),
            "memory_gb": memory_gb,
            "gpus": gpus,
        },
        "os": {"name": os_name, "kernel": platform.release()},
        "driver": {"nvidia": driver, "cuda_driver_api": cuda_driver},
        "toolchain": {
            "cxx": tool_version(["/usr/bin/c++", "--version"]),
            "nvcc": tool_version([nvcc, "--version"], -1),
            "cmake": tool_version(["cmake", "--version"]),
            "python": platform.python_version(),
        },
    }


def file_changed(path: Path) -> datetime.datetime:
    """The last time `path` (not following a symbolic link) was written or replaced: the later
    of its modification and status-change times (a package install sets the latter)."""
    st = path.lstat()
    return datetime.datetime.fromtimestamp(max(st.st_mtime, st.st_ctime), datetime.UTC)


def driver_unchanged_since(start: datetime.datetime, version: str | None) -> dict:
    """Whether the NVIDIA driver `version` seen now is the one that ran at `start`: the loaded
    kernel module has that version, the machine booted before `start`, the module file on disk
    (the only one any load since boot can have used) has that version and was installed before
    `start`, and so was the user-space driver library libcuda.so.1 (the CUDA driver API), whose
    file name carries the version."""
    found: dict = {"since": start.strftime("%Y-%m-%dT%H:%M:%SZ"), "driver": version}
    reasons: list[str] = []

    def stamp(t: datetime.datetime) -> str:
        return t.strftime("%Y-%m-%dT%H:%M:%SZ")

    try:
        loaded = Path("/sys/module/nvidia/version").read_text().strip()
    except OSError:
        loaded = None
    found["loaded_module"] = loaded
    if version is None or loaded != version:
        reasons.append(f"the loaded module is {loaded}, nvidia-smi reports {version}")
    try:
        btime = next(int(row.split()[1]) for row in open("/proc/stat") if row.startswith("btime"))
        boot = datetime.datetime.fromtimestamp(btime, datetime.UTC)
        found["boot"] = stamp(boot)
        if boot >= start:
            reasons.append(f"the machine booted at {stamp(boot)}, after {stamp(start)}")
    except (OSError, StopIteration, ValueError):
        reasons.append("no boot time (/proc/stat)")
    modules = sorted(Path("/lib/modules", platform.release()).rglob("nvidia.ko"))
    if len(modules) != 1:
        reasons.append(f"{len(modules)} nvidia.ko files under /lib/modules/{platform.release()}")
    for module in modules[:1]:
        m = re.search(rb"(?:^|\0)version=([0-9][0-9.]*)\0", module.read_bytes())
        on_disk = m.group(1).decode() if m else None
        found["module_file"] = {
            "path": str(module),
            "version": on_disk,
            "installed": stamp(file_changed(module)),
        }
        if on_disk != loaded:
            reasons.append(f"{module} is version {on_disk}, the loaded module {loaded}")
        if file_changed(module) >= start:
            reasons.append(f"{module} was installed after {stamp(start)}")
    lib = Path("/usr/lib/x86_64-linux-gnu/libcuda.so.1")
    if lib.exists():
        target = lib.resolve()
        found["libcuda"] = {
            "link": str(lib),
            "target": str(target),
            "installed": stamp(max(file_changed(lib), file_changed(target))),
        }
        if version is None or not target.name.endswith(version):
            reasons.append(f"{target.name} is not the library of driver {version}")
        if max(file_changed(lib), file_changed(target)) >= start:
            reasons.append(f"{lib} or {target} was installed after {stamp(start)}")
    else:
        reasons.append(f"no {lib}")
    found["verified"] = not reasons
    if reasons:
        found["reasons"] = reasons
    return found


def measured_driver(perf: list[dict], now: dict, problems: list[str]) -> dict:
    """The driver of the measurements: the one the records name (all the same, and the one seen
    now when a driver is visible), or, for CUDA records that predate the field, the driver seen
    now when driver_unchanged_since shows it ran since before the first of them started."""
    named: dict[str, list[str]] = {}
    unnamed: list[tuple[str, str]] = []
    for s in perf:
        for r in s["readings"]:
            if r.get("driver"):
                named.setdefault(json.dumps(r["driver"], sort_keys=True), []).append(r["record"])
            elif r.get("backend") == "cuda" or r.get("kind") == "memory":
                start = s.get("execution_started") or r.get("date")
                unnamed.append((start, r.get("record")))
    out: dict = {"write_time": now}
    if len(named) > 1:
        problems.append(f"the records name different drivers: {sorted(named)}")
    if named:
        driver = json.loads(next(iter(named)))
        out.update(driver)
        out["source"] = f"named by {sum(len(v) for v in named.values())} records"
        if now.get("nvidia") and driver != now:
            problems.append(f"the records' driver {driver} is not the one seen now ({now})")
    if unnamed:
        start = min(parse_time(t) for t, _ in unnamed if t)
        found = driver_unchanged_since(start, now.get("nvidia"))
        out["records_without_driver"] = len(unnamed)
        out["unchanged_since_first_measurement"] = found
        if not found["verified"]:
            problems.append(
                f"{len(unnamed)} CUDA records name no driver and the driver seen now is not shown "
                f"to have run since {found['since']}: {'; '.join(found.get('reasons', []))}"
            )
        if named and json.loads(next(iter(named))) != now:
            problems.append("records with and without a driver: the named one is not today's")
        if not named:
            out.update(now)
            out["source"] = (
                "seen when the certificate was written; the records predate the per-record "
                "driver field, and the driver is shown unchanged since before the first of them "
                "(unchanged_since_first_measurement)"
            )
    if not named and not unnamed:
        out.update(now)
        out["source"] = "seen when the certificate was written (no CUDA records)"
    return out


def parse_time(text: str) -> datetime.datetime:
    stamp = datetime.datetime.fromisoformat(text.replace("Z", "+00:00"))
    return (stamp if stamp.tzinfo else stamp.replace(tzinfo=datetime.UTC)).astimezone(datetime.UTC)


def originals() -> list[dict]:
    doc = tomllib.loads((REPO / "parity" / "references.toml").read_text())
    return [
        {
            "name": r["name"],
            "commit": r["commit"],
            "baseline_tag": r.get("baseline_tag"),
            "baseline_commit": r.get("baseline_commit"),
            "upstream": r.get("upstream"),
            "export_patch": r.get("export_patch") or None,
            "toolchain": r.get("toolchain"),
            "use": "performance baselines from the unpatched git-archive copy; "
            "goldens from the patched copy",
        }
        for r in doc["reference"]
    ]


# --- Golden replays ------------------------------------------------------------------------------


def replay_set(record: dict) -> str:
    return record.get("set") or record.get("algorithm")


def replay_matrix(record: dict) -> tuple[dict, int, int]:
    """(matrix, compared, failed) of a compare.py record, as {row: {config: verdict}}."""
    matrix, compared, failed = {}, 0, 0
    for row, configs in record.get("matrix", {}).items():
        matrix[row] = {}
        for config, value in configs.items():
            if isinstance(value, dict):  # sssp: per group {cases, pass, fail}
                n, ok = value.get("cases", 0), value.get("pass", 0)
                compared += n
                failed += n - ok
                matrix[row][config] = f"{ok}/{n}" + (
                    f" failed: {value['fail']}" if value.get("fail") else ""
                )
            else:  # cycle_count: per case "equal" | "DIFFERENT" | ...
                compared += 1
                failed += value != "equal"
                matrix[row][config] = value
    return matrix, compared, failed


def hypergraph_id_requirements(name: str, version: str = "") -> dict[str, list[str]]:
    """{feature: backends} of HYPERGRAPH_ID_REPLAYS that a certificate of `version` needs for the
    set `name` (each from its feature's or its entry's "since", else HYPERGRAPH_ID_SINCE; every
    feature for an unparsable version)."""
    entry = HYPERGRAPH_ID_REPLAYS.get(name) or {}
    series = release_series(version)
    out = {}
    for feature, spec in entry.items():
        if feature == "since":
            continue
        backends = spec["backends"] if isinstance(spec, dict) else spec
        since = spec["since"] if isinstance(spec, dict) else entry.get("since", HYPERGRAPH_ID_SINCE)
        if series is None or series >= since:
            out[feature] = list(backends)
    return out


def hypergraph_id_coverage(entry: dict) -> dict[str, set[str]]:
    """{feature: backends} of the passed hypergraph-id replays of a golden-set entry. Only full
    replays count (M8b review): with the host-model lockstep, on goldens re-hashed against their
    manifest, and for the line graph with the rebuild_line_graph oracle (the record's checks)."""
    out: dict[str, set[str]] = {}
    for r in entry["replays"]:
        if not r["passed"]:
            continue
        checks = r.get("checks") or {}
        if not (checks.get("model") and checks.get("verified")):
            continue
        for c in r["configs"]:
            if ":hypergraph_ids/" not in c:
                continue
            backend = c.split(":", 1)[0].split("/")[0]
            feature = c.rsplit("/", 1)[1]
            for name, modes in HYPERGRAPH_ID_MODES.items():
                if feature in modes and (name != "line_graph" or checks.get("line_graph_oracle")):
                    out.setdefault(name, set()).add(backend)
    return out


def triad_required_cases(spec: dict) -> dict[str, set[str]]:
    """{backend: the cases the set's coverage table gives it} (goldens.toml's coverage, D6)."""
    sys.path.insert(0, str(REPO / "parity"))
    import triad_goldens

    coverage = spec.get("coverage") or {}
    return {
        backend: set(triad_goldens.coverage_cases(backend, list(items)))
        for backend, items in coverage.items()
        if backend in ("sequential", "openmp", "cuda")
    }


def hyper_sssp_required_cases(spec: dict) -> dict[str, set[str]]:
    """{"<backend>:hyper_sssp/<mode>": cases} of a hyper_sssp set's [modes] table ("test" and
    "paper" name every case of that part); a cuda mode is required of both CUDA engines
    (HYPER_SSSP_CUDA_ENGINES)."""
    cases = set(spec.get("cases", {}))
    out: dict[str, set[str]] = {}
    for backend, modes in (spec.get("modes") or {}).items():
        for mode, items in modes.items():
            if mode not in HYPER_SSSP_MODES:
                continue
            want: set[str] = set()
            for item in items:
                want |= (
                    {c for c in cases if c.startswith(item + "/")} if "/" not in item else {item}
                )
            for config in HYPER_SSSP_CUDA_ENGINES if backend == "cuda" else (backend,):
                out[f"{config}:hyper_sssp/{mode}"] = want
    for backend, items in HYPER_SSSP_STORE.items():
        want = set()
        for item in items:
            want |= {c for c in cases if c.startswith(item + "/")} if "/" not in item else {item}
        out[f"{backend}:hyper_sssp/store"] = want
    return out


def hyper_sssp_coverage(entry: dict) -> dict[str, set[str]]:
    """{config: the cases with an "equal" verdict} of the passed hyper_sssp replays of an entry."""
    out: dict[str, set[str]] = {}
    for r in entry["replays"]:
        if not r["passed"]:
            continue
        for case, row in r["matrix"].items():
            for config, verdict in row.items():
                if ":hyper_sssp/" in config and verdict == "equal":
                    out.setdefault(config, set()).add(case)
    return out


def triad_coverage(entry: dict) -> dict[str, dict[str, set[str]]]:
    """{backend: {mode: cases}} of the passed triad replays of a golden-set entry with the
    algorithm counter (the oracle's replays of the go/no-go do not count)."""
    out: dict[str, dict[str, set[str]]] = {}
    for r in entry["replays"]:
        checks = r.get("checks") or {}
        if not r["passed"] or checks.get("counter") != "algorithm" or not checks.get("coverage"):
            continue
        for c in r["configs"]:
            if ":triad/" not in c:
                continue
            backend = c.split(":", 1)[0].split("/")[0]
            mode = c.rsplit("/", 1)[1]
            cases = {case for case, row in r["matrix"].items() if row.get(c) == "equal"}
            out.setdefault(backend, {}).setdefault(mode, set()).update(cases)
    return out


def set_algorithm(name: str, spec: dict) -> str:
    """The algorithm a golden set belongs to (a dry run's scope): its kind for the triad goldens,
    "cbst" for the CBST traces, else the set's name up to its first known suffix."""
    kind = spec.get("kind", "golden")
    if kind == "triad_count":
        return "triad_count"
    if kind == "cbst_trace":
        return "cbst"
    # M10 label_propagation
    if kind.startswith("label_propagation_"):  # M10a's sets (ADR 0065)
        return "label_propagation"
    # M11 slack_csr / hyper_sssp
    if kind == "hyper_sssp":
        return "hyper_sssp"
    return "cycle_count" if name.startswith("cycle_count") else name.removesuffix("_scale")


def golden_suites(
    results: Path,
    head: str,
    problems: list[str],
    version: str = "",
    only: str | None = None,
) -> list[dict]:
    """Every golden set of parity/goldens.toml with its replays and verdict (`only`: the sets of
    one algorithm, a dry run's scope)."""
    doc = tomllib.loads((REPO / "parity" / "goldens.toml").read_text())
    replays: dict[str, list[dict]] = {}
    for path in sorted(results.glob("parity-*.json")):
        record = json.loads(path.read_text())
        replays.setdefault(replay_set(record), []).append({"file": path.name, "record": record})
    out = []
    for name, spec in doc["sets"].items():
        if only is not None and set_algorithm(name, spec) != only:
            continue
        cases = spec.get("cases", {})
        entry = {
            "set": name,
            # "cbst_trace" (the CBST trace goldens of M8a, parity/cbst_trace_goldens.py; replayed
            # by `compare.py cbst_trace`) or the golden corpora of the algorithms
            "kind": spec.get("kind", "golden"),
            "reference": spec["reference"],
            "commit": spec["commit"],
            "generated_by": spec.get("generated_by"),
            "cases": spec["num_cases"],
            # A paper-scale set (mosp_scale) stores the SHA-256 of each output file per case,
            # no files and no manifest.
            "files": spec.get("num_files", sum(len(c.get("outputs", {})) for c in cases.values())),
            "manifest_sha256": spec.get("manifest_sha256"),
            "case_sha256": {
                case: c["sha256"] if "sha256" in c else dict(sorted(c.get("outputs", {}).items()))
                for case, c in cases.items()
            },
            "replays": [],
        }
        covered = set()
        for rep in replays.get(name, []):
            record = rep["record"]
            matrix, compared, failed = replay_matrix(record)
            goldens = record.get("goldens", {})
            ok = bool(record.get("passed")) and failed == 0
            if "manifest_sha256" not in spec and "coverage" not in spec:
                replayed = sorted(record.get("cases", []))
                if replayed != sorted(cases):
                    problems.append(
                        f"{rep['file']}: replayed {len(replayed)} cases, not the "
                        f"{len(cases)} cases of goldens.toml's [sets.{name}]"
                    )
                    ok = False
            elif (
                "manifest_sha256" in spec
                and goldens.get("manifest_sha256") != spec["manifest_sha256"]
            ):
                problems.append(
                    f"{rep['file']}: replayed manifest {goldens.get('manifest_sha256')} "
                    f"is not goldens.toml's {spec['manifest_sha256']}"
                )
                ok = False
            commit = (record.get("port") or {}).get("commit", "unknown")
            code = same_code(commit, head, "library", results)
            if code is not True:
                problems.append(
                    f"{rep['file']}: measured commit {commit} does not have the release's code "
                    f"({'differs' if code is False else 'unknown'})"
                )
                ok = False
            if commit.endswith("+dirty"):
                problems.append(f"{rep['file']}: measured from a dirty tree ({commit})")
                ok = False
            configs = record.get("configs", [])
            covered |= {c.split(":")[0].split("/")[0].split("-")[0] for c in configs}
            entry["replays"].append(
                {
                    "record": rep["file"],
                    "date": record.get("date"),
                    "port_commit": commit,
                    "executable": record.get("executable"),
                    "build": record.get("build"),
                    "reference": record.get("reference"),
                    "configs": configs,
                    "checks": record.get("checks"),
                    "tolerance": record.get("tolerance"),
                    "compared": compared,
                    "failed": failed,
                    "matrix": matrix,
                    "passed": ok,
                    # The rate rule's tables of an in_place replay (ADR 0111).
                    **({"rate": record["rate"]} if "rate" in record else {}),
                }
            )
        series = release_series(version)
        triad_required = entry["kind"] == "triad_count" and (
            series is None or series >= TRIAD_REPLAYS_SINCE
        )
        if entry["kind"] == "triad_count" and not triad_required and not entry["replays"]:
            # ESCHER-GPU's triad goldens (M9a, ADR 0048): required from the 0.3 series only. A
            # 0.1 or 0.2 certificate lists the set without a verdict (None, which the
            # golden_parity verdict skips); a replay record, if there, is judged as usual.
            entry["passed"] = None
            entry["required"] = "from 0.3 on (the triad_count replays of M9a)"
            out.append(entry)
            continue
        # M10 label_propagation
        if entry["kind"].startswith("label_propagation_"):
            # LabelPropagation-CUDA's goldens (M10a, ADRs 0065, 0078): required from the 0.4
            # series; a 0.3 or older certificate lists them without a verdict (None, which the
            # golden_parity verdict skips) unless a replay record is there.
            lp_required = series is None or series >= LABEL_PROPAGATION_REPLAYS_SINCE
            if not lp_required and not entry["replays"]:
                entry["passed"] = None
                entry["required"] = "from 0.4 on (the label_propagation replays of M10a)"
                out.append(entry)
                continue
            label_propagation_replays(name, spec, entry, problems)
            out.append(entry)
            continue
        # M11 slack_csr / hyper_sssp
        hsosp_required = entry["kind"] == "hyper_sssp" and (
            series is None or series >= HYPER_SSSP_REPLAYS_SINCE
        )
        if entry["kind"] == "hyper_sssp" and not hsosp_required and not entry["replays"]:
            # MOSP_ESCHER's H-SOSP goldens (M11a, ADR 0081): required from the 0.4 series only.
            entry["passed"] = None
            entry["required"] = "from 0.4 on (the hyper_sssp replays of M11a)"
            out.append(entry)
            continue
        missing = [b for b in REQUIRED_REPLAYS.get(name, []) if b not in covered]
        if missing:
            problems.append(f"golden set {name}: no replay on {', '.join(missing)}")
        entry["required_backends"] = REQUIRED_REPLAYS.get(name, [])
        entry["passed"] = (
            bool(entry["replays"]) and not missing and all(r["passed"] for r in entry["replays"])
        )
        if triad_required:
            # Every backend of the coverage table, by key and by content, every case it lists
            # (all four patterns), with the algorithm counter (ADR 0056).
            wanted = triad_required_cases(spec)
            have = triad_coverage(entry)
            entry["required_coverage"] = {b: len(c) for b, c in sorted(wanted.items())}
            entry["triad_coverage"] = {
                b: {m: len(c) for m, c in sorted(modes.items())}
                for b, modes in sorted(have.items())
            }
            for backend, cases in sorted(wanted.items()):
                for mode in TRIAD_MODES:
                    absent = cases - have.get(backend, {}).get(mode, set())
                    if absent:
                        problems.append(
                            f"golden set {name}: {len(absent)} of the {len(cases)} cases the "
                            f"coverage table gives {backend} have no passed replay {mode} with "
                            f"the algorithm counter (first: {sorted(absent)[0]}; compare.py "
                            f"triad_count --backend {backend} --counter algorithm --mode both "
                            "--certificate <results>)"
                        )
                        entry["passed"] = False
        # M10 label_propagation
        # M11 slack_csr / hyper_sssp
        if hsosp_required:
            # Every backend and parity mode of the set's [modes] table, every case it lists.
            wanted = hyper_sssp_required_cases(spec)
            have = hyper_sssp_coverage(entry)
            entry["required_coverage"] = {c: len(cases) for c, cases in sorted(wanted.items())}
            for config, cases in sorted(wanted.items()):
                absent = cases - have.get(config, set())
                if absent:
                    problems.append(
                        f"golden set {name}: {len(absent)} of the {len(cases)} cases of {config} "
                        f"have no passed replay (first: {sorted(absent)[0]}; compare.py "
                        "hyper_sssp --certificate <results>)"
                    )
                    entry["passed"] = False
        if entry["kind"] == "cbst_trace":
            # The CBST trace goldens (M8a): replays of the dynG store under the original's preset
            # and dynG's default are required (CBST_REQUIRED_PRESETS).
            presets = {
                c.split(":", 1)[1].split("/")[0]
                for r in entry["replays"]
                for c in r["configs"]
                if c.startswith("device:")
            }
            original = CBST_ORIGINAL_PRESET.get(spec["reference"], "")
            wanted = [original if p == "<original>" else p for p in CBST_REQUIRED_PRESETS]
            absent = [p for p in wanted if p and p not in presets]
            entry["required_presets"] = wanted
            if absent:
                problems.append(
                    f"golden set {name}: no replay of the CBST store under {', '.join(absent)} "
                    "(compare.py cbst_trace --store device --certificate <results>)"
                )
                entry["passed"] = False
            wanted_ids = hypergraph_id_requirements(name, version)
            if wanted_ids:
                # The hypergraph container's replays of the set's batch records (M8b, 0.3).
                have = hypergraph_id_coverage(entry)
                entry["required_hypergraph_ids"] = wanted_ids
                entry["hypergraph_ids"] = {k: sorted(v) for k, v in sorted(have.items())}
                for feature, backends in wanted_ids.items():
                    absent = [b for b in backends if b not in have.get(feature, set())]
                    if absent:
                        problems.append(
                            f"golden set {name}: no passed hypergraph-id replay ({feature}) on "
                            f"{', '.join(absent)} (compare.py hypergraph_ids "
                            + ("--line-graph " if feature == "line_graph" else "")
                            + ("--storage slack_csr " if feature == "whole_sessions" else "")
                            + "--certificate <results>)"
                        )
                        entry["passed"] = False
        out.append(entry)
    return out


def label_propagation_replays(name: str, spec: dict, entry: dict, problems: list[str]) -> None:
    """The verdict of a label_propagation golden set (M10a step 5, ADR 0078): passed replays on
    every backend of LABEL_PROPAGATION_REPLAYS (the config's backend: "cuda-fused" counts only as
    itself), the fused-engine kinds from a parity-cuda build, the set's coverage table (the
    oracle: C on every backend, L on cuda) covered by passed cases, and for the calibrated kinds
    the frozen tolerance (frozen_tolerance_problems)."""
    wanted = LABEL_PROPAGATION_REPLAYS.get(name, [])
    entry["required_backends"] = wanted
    ok = bool(entry["replays"]) and all(r["passed"] for r in entry["replays"])
    have: dict[str, set[str]] = {}
    for r in entry["replays"]:
        for c in r["configs"]:
            backend = c.split(":", 1)[0]
            if (
                name in LABEL_PROPAGATION_PARITY_CUDA
                and (r.get("build") or {}).get("preset") != "parity-cuda"
            ):
                problems.append(
                    f"golden set {name}: {r['record']} is not from a parity-cuda build (the fused "
                    "engine's byte parity is the parity-cuda preset's, AD6)"
                )
                ok = False
                continue
            if r["passed"]:
                cases = {case for case, row in r["matrix"].items() if row.get(c) == "equal"}
                have.setdefault(backend, set()).update(cases)
    missing = [b for b in wanted if b not in have]
    if missing:
        problems.append(
            f"golden set {name}: no passed replay on {', '.join(missing)} (compare.py "
            "label_propagation <kind> --json, then compare.py label_propagation certificate)"
        )
        ok = False
    coverage = spec.get("coverage") or {
        backend: label_propagation_cases(name, spec) for backend in wanted
    }
    for backend, cases in sorted(coverage.items()):
        if not cases:
            problems.append(f"golden set {name}: goldens.toml lists no case for {backend}")
            ok = False
            continue
        absent = sorted(set(cases) - have.get(backend, set()))
        if absent:
            problems.append(
                f"golden set {name}: {len(absent)} of the {len(cases)} cases "
                f"{'its coverage table gives' if spec.get('coverage') else 'of the set need'} "
                f"{backend} have no passed replay (first: {absent[0]}; a replay of a subset "
                "certifies nothing of the rest)"
            )
            ok = False
    if name in LABEL_PROPAGATION_CALIBRATED:
        before = len(problems)
        problems += frozen_tolerance_problems(name, spec, entry)
        ok = ok and len(problems) == before
    if name == "label_propagation_damped":
        before = len(problems)
        problems += original_value_set_problems(name, entry)
        ok = ok and len(problems) == before
    entry["passed"] = ok


def label_propagation_cases(name: str, spec: dict) -> list[str]:
    """The cases of a label_propagation set that every backend of LABEL_PROPAGATION_REPLAYS must
    replay when the set has no coverage table (M10a review: the whole set, never a subset): the
    in_place thresholds' cases (the calibrated cases; the set's delta 1e-6 runs feed the class
    margin, not a replay), else the set's [sets.<name>.cases] table, else
    LABEL_PROPAGATION_FIXED_CASES."""
    if name == "label_propagation_inplace":
        return sorted(spec.get("thresholds") or {})
    if spec.get("cases"):
        return sorted(spec["cases"])
    return list(LABEL_PROPAGATION_FIXED_CASES.get(name, []))


def original_value_set_problems(name: str, entry: dict) -> list[str]:
    """The damped replay's non-deterministic counters (ADR 0100; the author's decision of
    2026-11-05): connected_components.hook_rounds may differ from the golden only by a value the
    original's own runs produce for that case and batch. The committed evidence record
    (label_propagation_port.ORIGINAL_VALUES_RECORD) must be derived from its committed twin
    records; a replay that applied a rule (its tolerance) must name that record by its SHA-256 and
    those fields alone, and every difference it accepted must have both values in the evidence's
    set of the case and batch. A replay without a rule compared every field exactly."""
    sys.path.insert(0, str(REPO / "parity"))
    import label_propagation_port as lpp

    own = lpp.original_values_problems()
    if own:
        return [f"golden set {name}: {p}" for p in own]
    record = lpp.ORIGINAL_VALUES_RECORD
    sha = hashlib.sha256(record.read_bytes()).hexdigest()
    sets = json.loads(record.read_text()).get("cases") or {}
    fields = sorted(f"{t}.{n}" for t, n in lpp.ORIGINAL_VALUE_FIELDS)
    entry["original_value_sets"] = {
        "record": record.relative_to(REPO).as_posix(), "sha256": sha, "fields": fields,
    }  # fmt: skip
    out = []
    for r in entry["replays"]:
        tol = r.get("tolerance")
        if tol is None:
            continue
        rule = tol.get("original_value_sets") if isinstance(tol, dict) else None
        if not isinstance(rule, dict) or set(tol) != {"original_value_sets"}:
            out.append(f"golden set {name}: {r['record']} applied a tolerance other than the "
                       f"original's value sets of ADR 0100 ({sorted(tol, key=str)})")  # fmt: skip
            continue
        if rule.get("sha256") != sha or sorted(rule.get("fields") or []) != fields:
            out.append(f"golden set {name}: {r['record']} applied value sets that are not the "
                       f"committed {record.name} for {fields}")  # fmt: skip
        for a in rule.get("accepted") or []:
            allowed = (sets.get(a.get("case")) or {}).get("values", {}).get(str(a.get("batch")))
            if (
                a.get("field") not in fields
                or allowed is None
                or a.get("port") not in allowed
                or a.get("golden") not in allowed
            ):
                out.append(
                    f"golden set {name}: {r['record']} accepted {a.get('field')} = "
                    f"{a.get('port')} (golden {a.get('golden')}) at {a.get('case')} batch "
                    f"{a.get('batch')}, which the original's own runs do not produce "
                    f"({allowed or 'no recorded values'})"
                )
    return out


def frozen_tolerance_problems(name: str, spec: dict, entry: dict) -> list[str]:
    """The calibrated kinds' check (M10a step 5; AD5, AD7): an approximate replay passes only if
    the tolerance it applied is the one recomputed from the committed calibration record, whose
    SHA-256 parity/goldens.toml freezes. inplace: per case T_mean, T_max and T_flips (k x the
    largest pairwise value of the reference runs, with the floors) and the iteration envelope,
    from parity/results/M10a-inplace-calibration.json, equal to the frozen thresholds; oracle:
    the bound factor 2000 (x delta), k = 3 and the class margin m of
    parity/results/M10a-class-margin.json."""
    sys.path.insert(0, str(REPO / "parity"))
    import label_propagation_goldens as lpg

    out = []
    if name == "label_propagation_inplace":
        record = REPO / "parity" / "results" / "M10a-inplace-calibration.json"
        if hashlib.sha256(record.read_bytes()).hexdigest() != spec.get("calibration_sha256"):
            return [f"golden set {name}: {record.name} is not the calibration goldens.toml froze"]
        cal = json.loads(record.read_text())
        rule = spec.get("rule") or {}
        if {k: cal["rule"].get(k) for k in ("k", "floor_mean", "floor_max")} != {
            k: rule.get(k) for k in ("k", "floor_mean", "floor_max")
        }:
            out.append(f"golden set {name}: the calibration's rule is not goldens.toml's")
        # The rate rule of the certificate (the author's decision of 2026-11-18, ADR 0111): its
        # fixed parts frozen in goldens.toml, applied by every replay (rate_rule_problems).
        rate_rule = spec.get("rate_rule") or {}
        if {k: rate_rule.get(k) for k in lpg.RATE_RULE} != lpg.RATE_RULE:
            out.append(f"golden set {name}: goldens.toml's rate_rule is not ADR 0111's "
                       f"{lpg.RATE_RULE}")  # fmt: skip
        want = {}
        for case, t in lpg.recompute_thresholds(cal).items():
            calibrated = {**t, **lpg.envelope_of(cal["cases"][case])}
            frozen = (spec.get("thresholds") or {}).get(case) or {}
            if any(frozen.get(k) != v for k, v in calibrated.items()):
                out.append(f"golden set {name}: {case}: goldens.toml's thresholds are not the "
                           "calibration's")  # fmt: skip
            want[case] = {**calibrated, "rate_rule": dict(lpg.RATE_RULE)}
    else:
        record = REPO / spec.get("class_margin_record", "parity/results/M10a-class-margin.json")
        if hashlib.sha256(record.read_bytes()).hexdigest() != spec.get("class_margin_sha256"):
            return [f"golden set {name}: {record.name} is not the class margin goldens.toml froze"]
        m = json.loads(record.read_text())["m"]
        want = {"bound_factor": spec.get("bound_factor"), "class_margin_m": m,
                "class_margin_k": spec.get("class_margin_k")}  # fmt: skip
        if want["bound_factor"] != 2000 or want["class_margin_k"] != 3:
            out.append(f"golden set {name}: AD7's bound is 2000 delta and the class rule 3m")
    entry["frozen_tolerance"] = want
    for r in entry["replays"]:
        got = r.get("tolerance")
        if name == "label_propagation_inplace":
            bad = [c for c, t in (got or {}).items() if want.get(c) != t]
            if not got or bad:
                out.append(
                    f"golden set {name}: {r['record']} applied a tolerance that is not the "
                    f"calibration's and ADR 0111's rate rule ({', '.join(bad) or 'none recorded'})"
                )
            out += rate_rule_problems(name, r)
        elif got != want:
            out.append(
                f"golden set {name}: {r['record']} applied {got}, the calibration's is {want}"
            )
    return out


def rate_rule_problems(name: str, replay: dict) -> list[str]:
    """The rate rule of the in_place certificate (the author's decision of 2026-11-18, ADR 0111),
    judged again from the replay's tables: every case the replay passed needs the rule's runs on
    both sides, the port's count of runs outside the frozen envelope not significantly higher than
    the original's (the one-sided Fisher exact test recomputed here, not read from the record),
    every port run's run-by-run checks passed and no trace mismatch."""
    sys.path.insert(0, str(REPO / "parity"))
    import label_propagation_goldens as lpg

    out = []
    tables = replay.get("rate") or {}
    for case, row in sorted((replay.get("matrix") or {}).items()):
        if "equal" not in row.values():
            continue
        t = tables.get(case)
        where = f"golden set {name}: {replay['record']}: {case}"
        if t is None:
            out.append(f"{where}: passed without the rate rule's table (ADR 0111)")
            continue
        try:
            v = lpg.rate_verdict(t["port_outside"], t["port_runs"], t["original_outside"],
                                 t["original_runs"])  # fmt: skip
        except (KeyError, TypeError, lpg.GoldenError) as e:
            out.append(f"{where}: a rate table that cannot be judged ({e})")
            continue
        if not v["enough_runs"]:
            out.append(f"{where}: {t['port_runs']} port and {t['original_runs']} original runs, "
                       f"not the rule's {lpg.RATE_RULE['runs']} each")  # fmt: skip
        if v["significantly_higher"]:
            out.append(f"{where}: the port's {t['port_outside']} of {t['port_runs']} runs outside "
                       f"the envelope, significantly more than the original's "
                       f"{t['original_outside']} of {t['original_runs']} (one-sided Fisher p "
                       f"{v['p_value']:.4g} < {lpg.RATE_RULE['alpha']})")  # fmt: skip
        if abs(float(t.get("p_value", -1)) - v["p_value"]) > 1e-12:
            out.append(f"{where}: the recorded p-value {t.get('p_value')} is not the table's "
                       f"{v['p_value']:.6g}")  # fmt: skip
        if t.get("every_port_run_checked") is not True or t.get("trace_mismatches") != 0:
            out.append(f"{where}: a port run failed the run-by-run checks (its labels, "
                       "components or iteration sum) or the trace mismatched")  # fmt: skip
    return out


# --- Committed fixtures --------------------------------------------------------------------------


def tree_digest(directory: str) -> tuple[str, int]:
    """(SHA-256 of the sorted "<sha256>  <path>" lines of the tracked files under `directory`,
    number of files), the digest rule of parity/export_goldens.py's case digests."""
    files = sorted(git("ls-files", "-z", "--", directory).split("\0"))
    lines = []
    for rel in (f for f in files if f):
        sha = hashlib.sha256((REPO / rel).read_bytes()).hexdigest()
        lines.append(f"{sha}  {Path(rel).relative_to(directory).as_posix()}\n")
    return hashlib.sha256("".join(lines).encode()).hexdigest(), len(lines)


def committed_fixtures(checklist: list[dict], problems: list[str]) -> list[dict]:
    """Every fixture set of cpp/tests/data (fixtures.toml) with its digest, the original it was
    exported from and the results of the tests that compare it in the release checks."""
    doc = tomllib.loads(FIXTURES.read_text())
    refs = {
        r["name"]: r
        for r in tomllib.loads((REPO / "parity" / "references.toml").read_text())["reference"]
    }
    listed = {Path(spec["directory"]).as_posix() for spec in doc["sets"].values()}
    tracked = {
        Path(f).parts[3]
        for f in git("ls-files", "--", "cpp/tests/data").splitlines()
        if len(Path(f).parts) > 4
    }
    for name in sorted(tracked):
        # A set may live one level deeper (cpp/tests/data/goldens/cbst_trace, M8a).
        if not any(
            d == f"cpp/tests/data/{name}" or d.startswith(f"cpp/tests/data/{name}/") for d in listed
        ):
            problems.append(f"cpp/tests/data/{name}: a fixture set fixtures.toml does not list")
    out = []
    for name, spec in doc["sets"].items():
        digest, count = tree_digest(spec["directory"])
        ref = refs.get(spec["reference"], {})
        entry = {
            "set": name,
            "directory": spec["directory"],
            "reference": spec["reference"],
            "commit": ref.get("commit"),
            "generated_by": spec["generated_by"],
            "what": spec["what"],
            "files": count,
            "sha256": digest,
            "tests": [],
        }
        ok = count > 0 and bool(ref) and (REPO / spec["generated_by"]).is_file()
        if not ok:
            problems.append(f"fixture set {name}: no files, unknown original or no generator")
        for pattern in spec["tests"]:
            runs = []
            for c in checklist:
                matched = {
                    n: st for n, st in c.get("fixture_tests", {}).items() if fnmatchcase(n, pattern)
                }
                if matched:
                    runs.append(
                        {
                            "check": c["name"],
                            "release_code": c.get("release_code", False),
                            "tests": matched,
                        }
                    )
            passed_somewhere = any(
                r["release_code"] and "Passed" in r["tests"].values() for r in runs
            )
            failed = [
                f"{r['check']}: {n} {st}"
                for r in runs
                for n, st in r["tests"].items()
                if st not in ("Passed", "Skipped", "Not Run")
            ]
            result = "passed" if passed_somewhere and not failed else "FAILED"
            if not passed_somewhere:
                problems.append(
                    f"fixture set {name}: no release check ran and passed a test {pattern}"
                )
            for f in failed:
                problems.append(f"fixture set {name}: {f}")
            entry["tests"].append({"pattern": pattern, "result": result, "runs": runs})
            ok &= result == "passed"
        entry["passed"] = ok
        out.append(entry)
    return out


# --- Performance ---------------------------------------------------------------------------------


def suite_coverage(doc: dict, where: str) -> list[str]:
    """What keeps a summary from covering its whole suite: a suite file that is not the
    committed one, a partial execution, or a planned reading x dataset that is missing,
    repeated, incomplete or without its record."""
    sys.path.insert(0, str(REPO / "parity"))
    import bench_suite

    rel = doc.get("suite_file")
    path = REPO / rel if rel else None
    if path is None or not path.is_file():
        return [f"{where}: its suite file {rel} is not in the repository"]
    if bench_suite.sha256_file(path) != doc.get("suite_sha256"):
        return [f"{where}: {rel} is not the suite that was summarized (SHA-256 differs)"]
    out = []
    if doc.get("partial"):
        out.append(f"{where}: a partial execution ({doc['partial']}), not the whole suite")
    suite = bench_suite.load_suite(path)
    if suite.get("suite") != doc.get("suite") or suite.get("algorithm") != doc.get("algorithm"):
        out.append(f"{where}: names suite {doc.get('suite')}, the file is {suite.get('suite')}")
    jobs = bench_suite.plan(
        suite, records=Path("records"), build_root=Path("build"), release_only=True
    )
    planned = [(j["reading"], j["dataset"]) for j in jobs]
    # A release-only reading (label_propagation's 50m gate of AD4) may be absent: missing_gates
    # requires its row where the release needs it.
    optional = {(j["reading"], j["dataset"]) for j in jobs if j.get("release_only")}
    got = [(r.get("reading"), r.get("dataset")) for r in doc.get("readings", [])]
    for key in planned:
        label = key[0] + (f"/{key[1]}" if key[1] else "")
        n = got.count(key)
        if n == 0 and key not in optional:
            out.append(f"{where}: the planned reading {label} is missing")
        elif n > 1:
            out.append(f"{where}: the reading {label} appears {n} times")
    for key in sorted(set(got) - set(planned), key=str):
        out.append(f"{where}: the reading {key} is not in the suite's plan")
    for r in doc.get("readings", []):
        label = f"{r.get('reading')}" + (f"/{r['dataset']}" if r.get("dataset") else "")
        if not r.get("record"):
            out.append(f"{where}: the reading {label} has no record")
        if r.get("complete") is not True:
            out.append(f"{where}: the reading {label} is not complete")
    return out


def release_series(version: str) -> tuple[int, int] | None:
    """(major, minor) of a version ("0.2.0rc1" -> (0, 2)); None if it does not parse."""
    m = RELEASE_SERIES.match(version or "")
    return (int(m[1]), int(m[2])) if m else None


def required_suites(version: str) -> dict[str, dict]:
    """The suites of REQUIRED_SUITES a certificate of `version` needs (all, for an unparsable
    version)."""
    series = release_series(version)
    return {
        name: spec
        for name, spec in REQUIRED_SUITES.items()
        if series is None or series >= spec["since"]
    }


def step_since(step: str) -> tuple[int, int]:
    """The series from which GPU_LOCAL_STEPS requires `step`."""
    return next(since for since, steps in GPU_LOCAL_STEPS.items() if step in steps)


def gpu_local_steps(version: str) -> list[str]:
    """The steps of GPU_LOCAL_STEPS a gpu_local record of `version` must have passed (every
    series' for an unparsable version)."""
    series = release_series(version)
    return [
        step
        for since, steps in sorted(GPU_LOCAL_STEPS.items())
        if series is None or series >= since
        for step in steps
    ]


def required_checks(version: str) -> dict[str, dict]:
    """The checks of REQUIRED_CHECKS a certificate of `version` needs (for an unparsable version,
    those of the newest series)."""
    series = release_series(version)
    newest = max(spec["since"] for spec in REQUIRED_CHECKS.values())
    at = series or newest
    return {
        name: spec
        for name, spec in REQUIRED_CHECKS.items()
        if at >= spec["since"] and ("until" not in spec or at < spec["until"])
    }


def sdist_members() -> list[str]:
    """The tracked files the sdist ships: every tracked file but those pyproject.toml's
    [tool.scikit-build] sdist.exclude names (gitignore-style: "dir/" a directory, a pattern
    with an inner slash anchored at the root), plus sdist.include."""
    sk = tomllib.loads((REPO / "pyproject.toml").read_text())["tool"]["scikit-build"]
    sdist = sk.get("sdist", {})
    excludes = sdist.get("exclude", [])
    includes = set(sdist.get("include", []))

    def excluded(path: str) -> bool:
        parts = path.split("/")
        for pattern in excludes:
            directory = pattern.endswith("/")
            pat = pattern.rstrip("/")
            if "/" in pat:  # anchored at the root
                if path == pat or path.startswith(pat + "/"):
                    return True
            elif directory:
                if any(fnmatchcase(part, pat) for part in parts[:-1]):
                    return True
            elif any(fnmatchcase(part, pat) for part in parts):
                return True
        return False

    files = [f for f in git("ls-files", "-z").split("\0") if f]
    return sorted(f for f in files if f in includes or not excluded(f))


def in_paths(path: str, paths: list[str]) -> bool:
    """True if `path` falls under one of `paths` (files or directories, as git pathspecs)."""
    return any(path == p or path.startswith(p.rstrip("/") + "/") or p == "." for p in paths)


def missing_gates(
    suite_file: Path, gate_table: list[dict], version: str = "", dry: bool = False
) -> list[str]:
    """The gated metrics of a suite file (metric x backend, gate other than "none") that no gated
    row of a summary's gate table reads: "<metric> (<backend>)". label_propagation's suite is
    read per gate case (lp_missing_gates)."""
    sys.path.insert(0, str(REPO / "parity"))
    import bench_suite

    suite = bench_suite.load_suite(suite_file)
    if suite.get("algorithm") == "label_propagation":
        return lp_missing_gates(suite, gate_table, version, dry)
    read = {(row.get("backend"), REGION_SUFFIX.sub("", row["region"])) for row in gate_table}
    exact = {(row.get("backend"), row["region"]) for row in gate_table}
    out = []
    for name, metric in (suite.get("metrics") or {}).items():
        for backend in suite.get("backends") or {}:
            if backend not in metric or bench_suite.metric_gate(metric, backend) == "none":
                continue
            # A metric named as a row ("update[b1]") is read by that row only.
            have = exact if REGION_SUFFIX.search(name) else read
            if (backend, name) not in have:
                out.append(f"{name} ({backend})")
    return out


def lp_release_gates(suite: dict) -> list[dict]:
    """The release-only readings of a label_propagation suite (AD4's 50m gate) with their state
    and reason."""
    return [
        {
            "reading": r["name"],
            "cases": r.get("cases", []),
            "state": (r.get("release_gate") or {}).get("state"),
            "reason": (r.get("release_gate") or {}).get("reason"),
        }
        for r in suite.get("readings", [])
        if r.get("release_only")
    ]


def lp_release_required(gate: dict, version: str, dry: bool) -> bool:
    """Whether a certificate must hold a release-only reading's row: a write (not a dry run) of
    the 0.4 series or later, when the reading's release gate state is "gated" (AD4)."""
    series = release_series(version)
    return gate["state"] == "gated" and not dry and (series is None or series >= (0, 4))


def lp_missing_gates(suite: dict, gate_table: list[dict], version: str, dry: bool) -> list[str]:
    """label_propagation's gated rows (M10a step 5; AD2, AD4): update[sum] and end_to_end of every
    case of every gated damped run reading, device_memory of every case of the gated memory
    reading (rows "<case>/damped"), and AD4's 50m update[sum] when the release-only reading is
    required (lp_release_required): "<row> (<case>)"."""
    have = {(row.get("case"), row.get("region")) for row in gate_table}
    out = []
    for r in suite.get("readings", []):
        if not r.get("gated"):
            continue
        rows = ["update[sum]", "end_to_end"] if r.get("kind") == "run" else ["device_memory"]
        if r.get("release_only"):
            gate = next(g for g in lp_release_gates(suite) if g["reading"] == r["name"])
            if not lp_release_required(gate, version, dry):
                continue
            rows = ["update[sum]"]
        for case in r.get("cases", []):
            for row in rows:
                if (f"{case}/damped", row) not in have:
                    out.append(f"{row} ({case})")
    return out


def record_region(record: dict | None, region: dict) -> dict | None:
    """The medians of `region` (a summary row) in the compacted harness record it came from:
    {"original": ..., "port": ...} in ms (a timed region), MiB (device memory) or bytes (the
    store accounting of triad_count, "store_memory[<point>]"); None if the record does not hold
    it."""
    if record is None:
        return None
    by_case = record.get("results") or {}
    case = region["case"]
    key = case if case in by_case else case.split("/", 1)[-1]
    result = by_case.get(key)
    if not isinstance(result, dict):
        return None
    if region["region"].startswith("graph_memory"):
        # hyper_sssp's graph-scope accounting (bytes per point, M11a): "graph_memory[b2]".
        for point in result.get("graph_accounting") or []:
            if point.get("row") == region["region"]:
                original = point.get("mosp_escher_graph_bytes")
                port = point.get("dyng_graph_bytes")
                return (
                    None
                    if original is None or port is None
                    else {"original": original, "port": port}
                )
        return None
    if region["region"].startswith("store_memory"):
        # triad_count's store accounting (bytes per point, M9a): "store_memory[b2]".
        for point in result.get("store_accounting") or []:
            if point.get("row") == region["region"]:
                original = point.get("escher_gpu_device_bytes")
                port = point.get("dyng_device_bytes")
                return (
                    None
                    if original is None or port is None
                    else {"original": original, "port": port}
                )
        return None
    if region.get("gate_kind") == "memory":
        side = "port" + region["region"][len("device_memory") :]
        sys.path.insert(0, str(REPO / "parity"))
        import bench_suite

        original = bench_suite.peak_mib(result.get("original"))
        port = bench_suite.peak_mib(result.get(side))
        return None if original is None or port is None else {"original": original, "port": port}
    regions = result.get("regions") or []
    if isinstance(regions, dict):  # label_propagation's records: {row: medians} (M10a)
        reg = regions.get(region["region"])
        if not isinstance(reg, dict):
            return None
        return {"original": reg.get("original_median_ms"), "port": reg.get("port_median_ms")}
    for reg in regions:
        if reg.get("region") == region["region"]:
            return {"original": reg.get("original_ms"), "port": reg.get("port_ms")}
    return None


def recheck_triad_readings(
    doc: dict, name: str, results: Path, suite: dict, problems: list[str]
) -> None:
    """triad_count's readings checked against their compacted records with bench_suite's rules
    (check_triad_record: the cases and patterns, the protocol fields, the medians and round
    counts recomputed from the samples, the guard, the audit, every required row), and every
    gated reading's summary holding every row the rule requires for each of its cases (a row
    missing from the summary is never looked up by the row checks; M9a review)."""
    sys.path.insert(0, str(REPO / "parity"))
    import bench_suite

    jobs = {
        j["reading"]: j
        for j in bench_suite.plan(suite, records=Path("records"), build_root=Path("build"))
    }
    for reading in doc.get("readings", []):
        job = jobs.get(reading.get("reading"))
        rec = reading.get("record")
        if job is None or not rec or not (results / rec).is_file():
            continue  # suite_coverage reports a reading without its record or plan
        record = json.loads((results / rec).read_text())
        where = f"{name}: {reading['reading']} ({rec})"
        bench_suite.check_triad_record(suite, job, record, where, problems)
        if not job.get("gated"):
            continue
        present = {
            (g.get("case"), g.get("region")) for g in reading.get("regions", []) if "gate" in g
        }
        for key, rows in bench_suite.triad_required_rows(suite, job, record).items():
            for row in rows:
                if (key, row) not in present:
                    problems.append(f"{where}: the summary has no gated row {row} of {key}")


def recheck_lp_readings(
    doc: dict, name: str, results: Path, suite: dict, problems: list[str]
) -> None:
    """label_propagation's readings checked against their compacted records with bench_suite's
    record rules (check_lp_record: the command and case, a parity-cuda port, the rounds against
    AD3's, the medians recomputed from the samples with one sample per round, the guard, the
    reading's clock lock; the memory readings counted, with nvidia-smi before, during and after,
    no foreign process and the side's own process seen), the recheck_triad_readings precedent
    (M10a review: the rules ran only when bench_suite built the summary, so a stale or
    hand-assembled summary passed)."""
    sys.path.insert(0, str(REPO / "parity"))
    import bench_suite

    jobs = {
        (j["reading"], j["dataset"]): j
        for j in bench_suite.plan(
            suite, records=Path("records"), build_root=Path("build"), release_only=True
        )
    }
    readings = {r["name"]: r for r in suite.get("readings", [])}
    for summary in doc.get("readings", []):
        job = jobs.get((summary.get("reading"), summary.get("dataset")))
        reading = readings.get(summary.get("reading"))
        rec = summary.get("record")
        if job is None or reading is None or not rec or not (results / rec).is_file():
            continue  # suite_coverage reports a reading without its record or plan
        record = json.loads((results / rec).read_text())
        where = f"{name}: {summary['reading']} ({rec})"
        bench_suite.check_lp_record(job, reading, record, where, problems)


def recheck_hsosp_readings(
    doc: dict, name: str, results: Path, suite: dict, problems: list[str]
) -> None:
    """hyper_sssp's readings checked against their compacted records with bench_suite's rules
    (hsosp_read_record: the configurations, the protocol fields, the probe's clocks, the medians
    and round counts recomputed from the samples, the guards, the audit, HD7's scope, every gated
    row of every batch and both memory gates), and every gated row those rules derive present in
    the summary (M11a criterion 21)."""
    sys.path.insert(0, str(REPO / "parity"))
    import bench_suite

    jobs = {
        (j["reading"], j["dataset"]): j
        for j in bench_suite.plan(suite, records=results, build_root=Path("build"))
    }
    base_name = suite["backends"]["cuda"]["baseline"]
    for reading in doc.get("readings", []):
        job = jobs.get((reading.get("reading"), reading.get("dataset")))
        rec = reading.get("record")
        if job is None or not rec or not (results / rec).is_file():
            continue  # suite_coverage reports a reading without its record or plan
        record = json.loads((results / rec).read_text())
        where = f"{name}: {reading['reading']} ({rec})"
        spec = next(r for r in suite["readings"] if r["name"] == job["reading"])
        fresh = bench_suite.hsosp_read_record(
            suite, job, spec, record, suite["tolerance"], problems, where, base_name
        )
        if not job.get("gated"):
            continue
        present = {
            (g.get("case"), g.get("region")) for g in reading.get("regions", []) if "gate" in g
        }
        for g in fresh["regions"]:
            if "gate" in g and (g["case"], g["region"]) not in present:
                problems.append(
                    f"{where}: the summary has no gated row {g['region']} of {g['case']}"
                )


def recheck_gates(doc: dict, name: str, results: Path, problems: list[str]) -> dict[int, dict]:
    """Recomputes every gated row of a summary instead of trusting its flags: the medians must be
    those of the compacted record next to it, the ratio port / original, the gate the suite
    file's tolerance for the region (bench_suite.expected_gate: the short-region compute gate
    below short_region_ms), within_gate ratio <= gate; and the summary's verdict must agree with
    the rows. Returns {id(region): the recomputed ratio, gate and within_gate}."""
    sys.path.insert(0, str(REPO / "parity"))
    import bench_suite

    rel = doc.get("suite_file")
    if rel and (REPO / rel).is_file():
        tol = bench_suite.load_suite(REPO / rel)["tolerance"]
    else:
        problems.append(f"{name}: its suite file {rel} is not in the repository")
        tol = doc.get("tolerance") or {}
    out: dict[int, dict] = {}
    exceeded = 0
    gated = 0
    for reading in doc.get("readings", []):
        rec = reading.get("record")
        record = None
        if rec and (results / rec).is_file():
            record = json.loads((results / rec).read_text())
        for region in reading.get("regions", []):
            if "gate" not in region:
                continue
            where = f"{name}: {reading.get('reading')} {region['case']} {region['region']}"
            kind = region.get("gate_kind")
            unit = (
                "bytes"
                if region["region"].startswith(("store_memory", "graph_memory"))
                else "mib"
                if kind == "memory"
                else "ms"
            )
            original, port = region.get(f"original_{unit}"), region.get(f"port_{unit}")
            if not original or port is None:
                problems.append(f"{where}: no medians to recompute the ratio from")
                out[id(region)] = {"ratio": None, "gate": region.get("gate"), "within_gate": False}
                continue
            source = record_region(record, region)
            if source is None:
                problems.append(f"{where}: not in its record {rec}")
            elif source != {"original": original, "port": port}:
                problems.append(
                    f"{where}: medians {original} / {port} differ from its record's "
                    f"{source['original']} / {source['port']}"
                )
            ratio = port / original
            if not isinstance(region.get("ratio"), int | float) or abs(
                region["ratio"] - ratio
            ) > 1e-9 * max(1.0, ratio):
                problems.append(f"{where}: ratio {region.get('ratio')} is not {port} / {original}")
            if kind == "memory":
                gate = tol.get("memory")
            elif kind in ("compute", "end_to_end"):
                gate = bench_suite.expected_gate(tol, kind, original)
            else:
                gate = None
            if gate is None or abs(region["gate"] - gate) > 1e-9:
                problems.append(
                    f"{where}: gate {region['gate']}, the suite's tolerance says {gate}"
                )
                gate = gate if gate is not None else region["gate"]
            within = ratio <= gate
            if bool(region.get("within_gate")) != within:
                problems.append(
                    f"{where}: within_gate {region.get('within_gate')} but {ratio:.4f} vs {gate}"
                )
            if reading.get("gated"):
                gated += 1
                exceeded += not within
            out[id(region)] = {"ratio": ratio, "gate": gate, "within_gate": within}
    if doc.get("algorithm") == "triad_count" and rel and (REPO / rel).is_file():
        recheck_triad_readings(doc, name, results, bench_suite.load_suite(REPO / rel), problems)
    if doc.get("algorithm") == "label_propagation" and rel and (REPO / rel).is_file():
        recheck_lp_readings(doc, name, results, bench_suite.load_suite(REPO / rel), problems)
    if doc.get("algorithm") == "hyper_sssp" and rel and (REPO / rel).is_file():
        recheck_hsosp_readings(doc, name, results, bench_suite.load_suite(REPO / rel), problems)
    verdict = doc.get("verdict") or {}
    if verdict.get("gated_regions") != gated or verdict.get("within_gate") != gated - exceeded:
        problems.append(
            f"{name}: the verdict counts {verdict.get('within_gate')} / "
            f"{verdict.get('gated_regions')} within the gate, the rows {gated - exceeded} / {gated}"
        )
    if verdict.get("passed") and exceeded:
        problems.append(
            f"{name}: the verdict says passed with {exceeded} gated rows above the gate"
        )
    return out


def performance(
    results: Path, head: str, problems: list[str], version: str = "", dry: bool = False
) -> list[dict]:
    suites = []
    for path in sorted(results.glob("*.json")):
        if path.name in ("parity.json", "checks.json", "equivalence.json") or path.name.startswith(
            "parity-"
        ):
            continue
        if path.name.endswith(".partial.json"):
            problems.append(f"{path.name}: a partial execution's summary in the release results")
            continue
        doc = json.loads(path.read_text())
        if (
            not isinstance(doc, dict)
            or "suite" not in doc
            or "verdict" not in doc
            or "readings" not in doc
        ):
            continue  # a harness record (the summaries name them)
        verdict = doc["verdict"]
        ok = bool(verdict.get("passed"))
        before = len(problems)
        recomputed = recheck_gates(doc, path.name, results, problems)
        ok = ok and len(problems) == before
        for problem in suite_coverage(doc, path.name):
            problems.append(problem)
            ok = False
        inputs = doc.get("inputs")
        if not (isinstance(inputs, dict) and inputs.get("verified") is True):
            problems.append(f"{path.name}: the inputs of the readings are not verified")
            ok = False
        for commit in doc.get("port_commits", []):
            code = same_code(commit, head, "library", results)
            if code is not True:
                problems.append(
                    f"{path.name}: measured commit {commit} does not have the release's code"
                )
                ok = False
            if commit.endswith("+dirty"):
                problems.append(f"{path.name}: measured from a dirty tree ({commit})")
                ok = False
        for reading in doc["readings"]:
            rec = reading.get("record")
            if rec and not (results / rec).is_file():
                problems.append(f"{path.name}: the record {rec} is not next to it")
                ok = False
        if not verdict.get("passed"):
            reasons = [
                *verdict.get("exceeded", []),
                *verdict.get("problems", []),
                *verdict.get("missing_or_incomplete", []),
                *verdict.get("provisional", []),
            ]
            problems.append(f"{path.name}: the suite did not pass ({'; '.join(reasons)})")
        gates, recorded = [], []
        for reading in doc["readings"]:
            for region in reading.get("regions", []):
                row = {
                    "reading": reading["reading"],
                    "backend": reading.get("backend"),
                    "clocks": reading.get("clocks"),
                    "case": region["case"],
                    "region": region["region"],
                    "ratio": region.get("ratio"),
                }
                for key in (
                    "original_ms",
                    "port_ms",
                    "original_mib",
                    "port_mib",
                    "gate",
                    "within_gate",
                    "noisy",
                ):
                    if key in region:
                        row[key] = region[key]
                if id(region) in recomputed:  # the certificate states what it recomputed
                    row |= recomputed[id(region)]
                if reading.get("gated") and "gate" in region:
                    gates.append(row)
                elif "gate" in region:
                    recorded.append(row)
        rel = doc.get("suite_file")
        release_only = []
        if rel and (REPO / rel).is_file():
            sys.path.insert(0, str(REPO / "parity"))
            import bench_suite

            suite_doc = bench_suite.load_suite(REPO / rel)
            for error in bench_suite.validate(suite_doc):
                problems.append(f"{path.name}: the suite file is not valid: {error}")
                ok = False
            missing = missing_gates(REPO / rel, gates, version, dry)
            if missing:
                problems.append(
                    f"{path.name}: no gated reading of {', '.join(missing)} (every gated metric "
                    "of the suite must be read)"
                )
                ok = False
            for gate in lp_release_gates(suite_doc):
                release_only.append(
                    gate
                    | {
                        "required": lp_release_required(gate, version, dry),
                        "status": "outside this dry run (pending R040)"
                        if dry
                        else "gated at the release"
                        if gate["state"] == "gated"
                        else f"recorded only: {gate['reason']}",
                    }
                )
        suites.append(
            {
                "suite": doc["suite"],
                "algorithm": doc["algorithm"],
                "summary": path.name,
                "suite_file": doc.get("suite_file"),
                "suite_sha256": doc.get("suite_sha256"),
                "port_commits": doc.get("port_commits"),
                "baselines": doc.get("baselines"),
                "tolerance": doc.get("tolerance"),
                "inputs": doc.get("inputs"),
                "readings": [
                    {
                        k: r.get(k)
                        for k in (
                            "reading",
                            "dataset",
                            "kind",
                            "backend",
                            "clocks",
                            "gated",
                            "record",
                            "date",
                            "protocol",
                            "complete",
                            "driver",
                        )
                    }
                    | {"inputs": (r.get("inputs") or {}).get("how")}
                    for r in doc["readings"]
                ],
                "execution_started": doc.get("execution_started"),
                "gated_regions": verdict.get("gated_regions"),
                "within_gate": verdict.get("within_gate"),
                "ratio_range": verdict.get("ratio_range"),
                "gate_table": gates,
                "recorded_not_gated": recorded,
                "release_only": release_only,
                "passed": ok,
            }
        )
    return suites


# --- Checks --------------------------------------------------------------------------------------


def parse_ctest(text: str) -> dict | None:
    matches = CTEST.findall(text)
    if not matches:
        return None
    pct, failed, total = matches[-1]
    skipped = 0
    if "The following tests did not run:" in text:
        tail = text.split("The following tests did not run:", 1)[1]
        skipped = len(re.findall(r"^\s*\d+ - .*\(Skipped\)\s*$", tail, re.M))
    return {
        "tests": int(total),
        "failed": int(failed or 0),
        "skipped": skipped,
        "percent_passed": int(pct),
    }


def parse_ctest_tests(text: str) -> dict[str, str]:
    """{test name: status} of every test in ctest's progress output (the last run of a name
    wins); the status is Passed, Failed, Skipped, Not Run, Timeout or the failure kind."""
    out: dict[str, str] = {}
    for m in CTEST_TEST.finditer(ANSI.sub("", text)):
        out[m["name"].strip()] = m["status"].strip()
    return out


def fixture_patterns() -> list[str]:
    doc = tomllib.loads(FIXTURES.read_text())
    return sorted({t for spec in doc["sets"].values() for t in spec["tests"]})


def fixture_tests(tests: dict[str, str]) -> dict[str, str]:
    """The tests of `tests` that compare a committed fixture set (fixtures.toml)."""
    patterns = fixture_patterns()
    return {n: st for n, st in sorted(tests.items()) if any(fnmatchcase(n, p) for p in patterns)}


def portable(path: Path) -> str:
    """A path relative to the repository or $DYNG_SCRATCH; never a personal absolute path."""
    p = path.resolve()
    scratch = Path(os.environ.get("DYNG_SCRATCH", Path.home() / "Projects" / "dyng-work"))
    for base, label in [(REPO, None), (scratch.resolve(), "$DYNG_SCRATCH")]:
        if p.is_relative_to(base):
            rel = p.relative_to(base).as_posix()
            return rel if label is None else f"{label}/{rel}"
    return p.name


def evidence(path: Path, results: Path, name: str, index: int) -> dict:
    """The record of one evidence file of a check: where it is, its SHA-256 and size, and a
    committed excerpt next to checks.json under checks/: the whole file when it has at most
    EXCERPT_LINES lines, else its step headers and result lines (at most EXCERPT_LINES)."""
    data = path.read_bytes()
    text = ANSI.sub("", data.decode(errors="replace"))
    lines = [line.rstrip() for line in text.splitlines()]
    whole = len(lines) <= EXCERPT_LINES
    if not whole:
        lines = [line for line in lines if EXCERPT.match(line.strip())]
    rel = Path("checks") / f"{name}{'' if index == 0 else f'-{index}'}.txt"
    (results / rel).parent.mkdir(parents=True, exist_ok=True)
    header = [
        f"# {'Copy' if whole else 'Excerpt'} of {portable(path)} (sha256 "
        f"{hashlib.sha256(data).hexdigest()}, {len(data)} bytes)"
        + ("" if whole else ": its step headers and result lines")
        + ", written by parity/certify.py check.",
    ]
    body = lines[:EXCERPT_LINES]
    if len(lines) > EXCERPT_LINES:
        body.append(f"# ... {len(lines) - EXCERPT_LINES} more lines in the full file")
    (results / rel).write_text("\n".join(header + body) + "\n")
    return {
        "file": portable(path),
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "excerpt": rel.as_posix(),
    }


def parse_gpu_summary(text: str) -> dict:
    steps = {}
    for row in text.splitlines():
        cells = [c.strip() for c in row.strip().strip("|").split("|")]
        if len(cells) == 2 and cells[0] not in ("step", "---") and not set(cells[0]) <= {"-"}:
            steps[cells[0]] = cells[1]
    return steps


def cmd_check(args: argparse.Namespace) -> int:
    results = args.results or REPO / "benchmarks" / "results" / args.version
    results.mkdir(parents=True, exist_ok=True)
    path = results / "checks.json"
    doc = json.loads(path.read_text()) if path.is_file() else {"schema": SCHEMA, "checks": []}
    entry: dict = {
        "name": args.name,
        "command": args.command,
        "commit": args.commit or head_commit()[0],
        "scope": args.scope,
    }
    entry["date"] = args.date or datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    if not (args.ctest_log or args.gpu_summary or args.json_verdict or args.result):
        raise SystemExit("check: give --ctest-log, --gpu-summary, --json-verdict or --result")
    if args.result and not args.evidence:
        raise SystemExit("check: --result needs --evidence (the log of what was run)")
    passed = True
    files = list(args.evidence or [])
    tests: dict[str, str] = {}
    if args.ctest_log:
        text = Path(args.ctest_log).read_text(errors="replace")
        counts = parse_ctest(text)
        if counts is None:
            raise SystemExit(f"{args.ctest_log}: no ctest summary line")
        entry["ctest"] = counts
        passed &= counts["failed"] == 0 and counts["tests"] > 0
        tests.update(parse_ctest_tests(text))
        files.insert(0, args.ctest_log)
    for log in args.tests_log or []:
        tests.update(parse_ctest_tests(Path(log).read_text(errors="replace")))
        files.append(log)
    if args.gpu_summary:
        steps = parse_gpu_summary(Path(args.gpu_summary).read_text())
        if not steps:
            raise SystemExit(f"{args.gpu_summary}: no step table")
        entry["steps"] = steps
        required = [x for x in (args.require_steps or "").split(",") if x]
        entry["required_steps"] = required
        passed &= all(v in GPU_STEP_RESULTS_OK for v in steps.values())
        for step in required:
            if steps.get(step) != "passed":
                entry.setdefault("missing_steps", []).append(step)
                passed = False
        files.append(args.gpu_summary)
    if args.json_verdict:
        verdict = json.loads(Path(args.json_verdict).read_text())
        entry["record"] = Path(args.json_verdict).name
        passed &= verdict.get("passed") is True
    if args.result:
        passed &= args.result == "passed"
    if tests:
        failed = sorted(n for n, st in tests.items() if st not in ("Passed", "Skipped", "Not Run"))
        passed &= not failed
        if failed:
            entry["failed_tests"] = failed
        entry["fixture_tests"] = fixture_tests(tests)
    seen: list[Path] = []
    for f in files:
        if Path(f).resolve() not in seen:
            seen.append(Path(f).resolve())
    entry["evidence"] = [evidence(f, results, args.name, i) for i, f in enumerate(seen)]
    if args.details:
        entry["details"] = args.details
    entry["result"] = "passed" if passed else "FAILED"
    doc["checks"] = [c for c in doc["checks"] if c["name"] != args.name] + [entry]
    path.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"{args.name}: {entry['result']}")
    return 0 if passed else 1


def golden_mutations(record_path: Path, head: str, results: Path) -> list[str]:
    """What is wrong with a golden-mutation record (parity/mutate.py run --json): every mutation
    of `parity/mutate.py list` must be in it and detected, the control must have passed, the
    record's commit must have the release's library sources, and every replay must have used
    a golden manifest of parity/goldens.toml (but those of a GoogleTest suite, the cbst suite of
    M8a and the hypergraph, triad_count, kit and oracle suites after it, which replay no golden
    corpus: their tests read the committed traces and fixtures of cpp/tests/data). A record with
    rows of a GoogleTest suite must also have the release's C++ test suites (GTEST_MUTATION_PATHS,
    ADR 0061 section 4): those rows are detected by the tests, so the tests that detected them
    must be the release's."""
    if not record_path.is_file():
        return [f"its record {record_path.name} is not next to checks.json"]
    sys.path.insert(0, str(REPO / "parity"))
    import mutate

    doc = json.loads(record_path.read_text())
    out = []
    rows = {r.get("name"): r for r in doc.get("results", [])}
    control = rows.pop("control", None)
    if not control or control.get("verdict") != "passed":
        out.append("the control did not pass")
    for m in mutate.MUTATIONS:
        got = rows.get(m["name"])
        if got is None:
            out.append(f"mutation {m['name']} is missing")
        elif got.get("detected") is not True or got.get("verdict") != "detected":
            out.append(f"mutation {m['name']}: {got.get('verdict')}")
    known = {m["name"] for m in mutate.MUTATIONS}
    out += [f"mutation {n} is not in parity/mutate.py" for n in sorted(set(rows) - known)]
    if doc.get("passed") is not True:
        out.append("the record says it did not pass")
    if same_code(doc.get("commit", ""), head, "library", results) is not True:
        out.append(f"its commit {doc.get('commit')} does not have the release's library sources")
    manifests = {
        spec["manifest_sha256"]
        for spec in tomllib.loads((REPO / "parity" / "goldens.toml").read_text())["sets"].values()
        if "manifest_sha256" in spec
    }
    gtest = {name for name, spec in mutate.SUITES.items() if spec.get("runner") == "gtest"}
    replays = [*(control or {}).get("replays", []), *rows.values()]
    gtest_suites = sorted({r.get("suite") for r in replays if r.get("suite") in gtest})
    if gtest_suites and paths_diff(doc.get("commit", ""), head, GTEST_MUTATION_PATHS) != []:
        out.append(
            f"its commit {doc.get('commit')} does not have the release's C++ test suites "
            f"({', '.join(GTEST_MUTATION_PATHS)}), which detected the mutations of its GoogleTest "
            f"suites ({', '.join(gtest_suites)})"
        )
    for r in replays:
        if r.get("suite") in gtest:
            continue
        digest = (r.get("goldens") or {}).get("manifest_sha256")
        if digest not in manifests:
            out.append(
                f"{r.get('name', 'control')} {r.get('suite')} {r.get('config')}: golden manifest "
                f"{digest} is not one of parity/goldens.toml"
            )
    return out


def checks(results: Path, head: str, problems: list[str], version: str = "") -> list[dict]:
    path = results / "checks.json"
    if not path.is_file():
        problems.append("checks.json is missing (sanitizers, mutation checks: certify.py check)")
        return []
    out = json.loads(path.read_text())["checks"]
    by_name = {c["name"]: c for c in out}
    for name, spec in required_checks(version).items():
        c = by_name.get(name)
        since = ".".join(map(str, spec["since"]))
        if c is None:
            problems.append(f"check {name} is missing (required from {since} on)")
            continue
        scope = c.get("scope", "tests")
        if scope not in SCOPE_ORDER or SCOPE_ORDER.index(scope) < SCOPE_ORDER.index(spec["scope"]):
            problems.append(
                f"check {name}: recorded with scope {scope}, it needs at least {spec['scope']}"
            )
        steps = gpu_local_steps(version) if spec.get("steps") == "GPU_LOCAL_STEPS" else []
        for step in steps:
            got = (c.get("steps") or {}).get(step)
            if got != "passed":
                problems.append(
                    f"check {name}: the step {step} did not pass or was not run "
                    f"({got or 'not in the record'}; required from "
                    f"{'.'.join(map(str, step_since(step)))})"
                )
    for c in out:
        code = same_code(c.get("commit", ""), head, c.get("scope", "tests"), results)
        c["release_code"] = code is True
        if c.get("result") != "passed":
            problems.append(f"check {c['name']}: {c.get('result')}")
        if code is not True:
            problems.append(
                f"check {c['name']}: commit {c.get('commit')} does not have the release's "
                f"{c.get('scope', 'tests')} sources"
            )
        if c["name"] == "mutation-goldens":
            for problem in golden_mutations(results / c.get("record", ""), head, results):
                problems.append(f"check mutation-goldens: {problem}")
    return out


# --- Equivalence of builds ----------------------------------------------------------------------


def elf_sections(path: Path) -> list[dict]:
    """The section headers of an ELF file (readelf -SW): name, type, address, offset, size,
    flags."""
    out = subprocess.run(["readelf", "-SW", str(path)], capture_output=True, text=True, check=True)
    rows = []
    pattern = (
        r"\s*\[\s*(\d+)\]\s+(\S+)\s+(\S+)\s+([0-9a-f]+)\s+([0-9a-f]+)\s+([0-9a-f]+)\s+[0-9a-f]+"
        r"\s+([A-Za-z]*)\s"
    )
    for line in out.stdout.splitlines():
        m = re.match(pattern, line)
        if m and m.group(1) != "0":
            rows.append(
                {
                    "name": m.group(2),
                    "type": m.group(3),
                    "addr": int(m.group(4), 16),
                    "offset": int(m.group(5), 16),
                    "size": int(m.group(6), 16),
                    "flags": m.group(7),
                }
            )
    return rows


def elf_symbols(path: Path) -> list[tuple[int, int, str, str]]:
    """The defined symbols with a size (nm -C -S): (address, size, type, demangled name)."""
    out = subprocess.run(
        ["nm", "-C", "-S", "--defined-only", str(path)], capture_output=True, text=True, check=True
    )
    rows = []
    for line in out.stdout.splitlines():
        m = re.match(r"([0-9a-f]+) ([0-9a-f]+) (\S) (.*)$", line)
        if m:
            rows.append((int(m.group(1), 16), int(m.group(2), 16), m.group(3), m.group(4)))
    return sorted(rows)


def differing_offsets(a: bytes, b: bytes, chunk: int = 4096) -> list[int]:
    """The offsets at which two equally long byte strings differ."""
    out = []
    for start in range(0, len(a), chunk):
        if a[start : start + chunk] != b[start : start + chunk]:
            out += [
                start + i
                for i, (x, y) in enumerate(
                    zip(a[start : start + chunk], b[start : start + chunk], strict=True)
                )
                if x != y
            ]
    return out


def compare_elf(
    a: Path,
    b: Path,
    allowed: set[str],
    *,
    sections=elf_sections,
    symbols=elf_symbols,
) -> dict:
    """Compare a measured build's file `a` with the release build's `b`: "identical" (the same
    bytes), "equivalent" (every section and symbol at the same address, symbol sizes changed only
    for `allowed` functions, and every differing byte inside an allowed function's code or a
    section of EQUIVALENCE_FREE_SECTIONS) or "different" with the reasons."""
    da, db = a.read_bytes(), b.read_bytes()
    entry: dict = {
        "sha256_measured": hashlib.sha256(da).hexdigest(),
        "sha256_release": hashlib.sha256(db).hexdigest(),
    }
    if da == db:
        return {**entry, "result": "identical"}
    reasons: list[str] = []
    if len(da) != len(db):
        reasons.append(f"sizes differ ({len(da)} / {len(db)} bytes)")
    sa, sb = sections(a), sections(b)
    key = [(s["name"], s["addr"], s["offset"], s["size"]) for s in sa]
    if key != [(s["name"], s["addr"], s["offset"], s["size"]) for s in sb]:
        reasons.append("the section layout differs")
    ya, yb = symbols(a), symbols(b)
    if [(x[0], x[2], x[3]) for x in ya] != [(x[0], x[2], x[3]) for x in yb]:
        reasons.append("the symbols differ in name, address or kind")
    else:
        resized = sorted({x[3] for x, y in zip(ya, yb, strict=True) if x[1] != y[1]} - allowed)
        if resized:
            reasons.append(f"functions changed size: {', '.join(resized[:5])}")
    functions: set[str] = set()
    counts: dict[str, int] = {}
    if not reasons:
        code = [x for x in ya + yb if x[2] in "tTwWi" and x[1] > 0]
        for off in differing_offsets(da, db):
            sec = next(
                (
                    s
                    for s in sa
                    if s["type"] != "NOBITS" and s["offset"] <= off < s["offset"] + s["size"]
                ),
                None,
            )
            name = sec["name"] if sec else "(outside every section)"
            counts[name] = counts.get(name, 0) + 1
            if sec and "X" in sec["flags"]:
                vaddr = sec["addr"] + off - sec["offset"]
                owner = next((x[3] for x in code if x[0] <= vaddr < x[0] + x[1]), None)
                functions.add(owner or f"(no function at {vaddr:#x})")
            elif name not in EQUIVALENCE_FREE_SECTIONS:
                functions.add(f"(data in {name})")
        outside = sorted(functions - allowed)
        if outside:
            reasons.append(f"bytes differ outside the allowed functions: {', '.join(outside[:5])}")
    entry.update(
        {
            "result": "different" if reasons else "equivalent",
            "differing_bytes_by_section": counts,
            "differing_functions": sorted(functions),
        }
    )
    if reasons:
        entry["reasons"] = reasons
    return entry


def cmd_equivalence(args: argparse.Namespace) -> int:
    """Build the measured commit and, in the same clone, the release's library paths over it
    (everything else, VERSION included, stays the measured commit's), then compare the files."""
    results = args.results or REPO / "benchmarks" / "results" / args.version
    results.mkdir(parents=True, exist_ok=True)
    head, dirty = head_commit()
    measured = resolve(args.measured)
    if measured is None:
        raise SystemExit(f"{args.measured}: not a commit of this repository")
    diff = code_diff(measured, head)
    assert diff is not None
    unlisted = [d for d in diff if d not in METADATA_PATHS]
    if unlisted:
        raise SystemExit(
            f"the library differs outside METADATA_PATHS ({', '.join(unlisted)}): measure again"
        )
    clone = args.clone.resolve()

    def run(*cmd: str) -> None:
        print("+", " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=clone, check=True)

    if subprocess.run(
        ["git", "-C", str(clone), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip():
        raise SystemExit(f"{clone}: not a clean clone")
    allowed = {f for path in diff for f in METADATA_PATHS[path]["functions"]}
    files: list[dict] = []
    with tempfile.TemporaryDirectory() as tmp:
        for state in ("measured", "release"):
            run("git", "checkout", "-q", "--detach", measured)
            if state == "release":
                run("git", "checkout", "-q", head, "--", *LIBRARY_PATHS)
            for preset in args.presets.split(","):
                run("cmake", "--preset", preset)
                run("cmake", "--build", "--preset", preset, "--target", *EQUIVALENCE_TARGETS)
                for rel in EQUIVALENCE_FILES:
                    src = (clone / "build" / preset / rel).resolve()
                    dst = Path(tmp) / state / preset / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
        run("git", "checkout", "-q", "--detach", measured)
        run("git", "checkout", "-q", measured, "--", ".")
        for preset in args.presets.split(","):
            for rel in EQUIVALENCE_FILES:
                a = Path(tmp) / "measured" / preset / rel
                b = Path(tmp) / "release" / preset / rel
                files.append({"preset": preset, "file": rel, **compare_elf(a, b, allowed)})
    passed = all(f["result"] in ("identical", "equivalent") for f in files)
    pair = {
        "measured": measured,
        "release": head + ("+dirty" if dirty else ""),
        "differing_paths": diff,
        "metadata": {path: METADATA_PATHS[path] for path in diff},
        "presets": args.presets.split(","),
        "how": "both built in one clone with the measured commit's VERSION and build system; the "
        "release state is the measured commit with the release's library paths checked out",
        "date": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": files,
        "passed": passed and not dirty,
    }
    path = results / "equivalence.json"
    doc = json.loads(path.read_text()) if path.is_file() else {"schema": SCHEMA, "pairs": []}
    doc["pairs"] = [
        p for p in doc["pairs"] if (p["measured"], p["release"]) != (measured, pair["release"])
    ] + [pair]
    path.write_text(json.dumps(doc, indent=1) + "\n")
    for f in files:
        extra = (
            f" ({', '.join(f.get('differing_functions', []))})"
            if f["result"] != "identical"
            else ""
        )
        print(f"{f['result']:10} {f['preset']}/{f['file']}{extra}")
        for r in f.get("reasons", []):
            print(f"           - {r}")
    if dirty:
        print("the release tree is dirty: the pair is recorded as not passed")
    print(f"equivalence {measured[:12]} -> {head[:12]}: {'passed' if pair['passed'] else 'FAILED'}")
    return 0 if pair["passed"] else 1


# --- README --------------------------------------------------------------------------------------


def fmt_ratio(rows: list[dict]) -> str:
    vals = [r["ratio"] for r in rows if r.get("ratio") is not None]
    return f"{min(vals):.3f}-{max(vals):.3f}" if vals else "-"


def readme_block(cert: dict) -> str:
    lines = [BEGIN, ""]
    v = cert["verdict"]
    lines.append(
        f"**Certificate:** `parity.json` (dynG {cert['version']}, commit `{cert['commit'][:12]}`): "
        + ("**all parts passed**." if v["passed"] else "**FAILED**: " + "; ".join(v["problems"]))
    )
    if cert.get("dry_run"):
        lines += [
            "",
            f"**Dry run** of `{cert['dry_run']['algorithm']}` only (not a release's certificate); "
            "outside it: " + "; ".join(cert["dry_run"]["outside"]) + ".",
        ]
    lines.append("")
    env = cert["environment"]
    gpu = env["hardware"]["gpus"][0]["name"] if env["hardware"]["gpus"] else "no GPU"
    lines.append(
        f"Machine: {env['hardware']['cpu']} ({env['hardware']['logical_cpus']} threads), "
        f"{len(env['hardware']['gpus'])}x {gpu}; driver {env['driver'].get('nvidia')} "
        f"(CUDA driver API {env['driver'].get('cuda_driver_api')}; "
        f"{env['driver'].get('source', 'seen when the certificate was written')}); "
        f"{env['toolchain']['nvcc']}; {env['toolchain']['cxx']}."
    )
    for e in cert.get("equivalences", []):
        files = ", ".join(f"{k} {v}" for k, v in e["files"].items())
        lines += [
            "",
            f"Measured at `{e['measured'][:12]}`, whose library differs from the release's only in "
            f"generated metadata ({', '.join(f'`{p}`' for p in e['differing_paths'])}); "
            f"`equivalence.json` compares the builds of both: {files}.",
        ]
    lines += [
        "",
        "### Golden parity",
        "",
        "| Golden set | Original | Cases | Replays (configurations: compared / failed) | Result |",
        "|---|---|---:|---|---|",
    ]
    for g in cert["golden_suites"]:
        reps = (
            "; ".join(
                f"{', '.join(r['configs'])}: {r['compared']} / {r['failed']}" for r in g["replays"]
            )
            or "none"
        )
        lines.append(
            f"| `{g['set']}` | {g['reference']}@{g['commit'][:7]} | {g['cases']} | {reps} "
            f"| {'listed' if g['passed'] is None else 'passed' if g['passed'] else 'FAILED'} |"
        )
    lines += [
        "",
        "### Committed fixtures (`cpp/tests/data`, `parity/fixtures/fixtures.toml`)",
        "",
        "| Fixture set | Original | Files | SHA-256 | Tests (checks) | Result |",
        "|---|---|---:|---|---|---|",
    ]
    for f in cert.get("committed_fixtures", []):
        names = sorted({n for t in f["tests"] for r in t["runs"] for n in r["tests"]})
        where = sorted({r["check"] for t in f["tests"] for r in t["runs"]})
        lines.append(
            f"| `{f['set']}` | {f['reference']}@{(f['commit'] or '')[:7]} | {f['files']} "
            f"| `{f['sha256'][:16]}...` | {len(f['tests'])} patterns, {len(names)} tests "
            f"({', '.join(where)}) | {'passed' if f['passed'] else 'FAILED'} |"
        )
    lines += ["", "### Performance gates (PLAN 8.6, against the unpatched originals)", ""]
    lines += [
        "| Suite | Reading | Backend (clocks) | Gated regions | Ratio range (port / original) "
        "| Result |",
        "|---|---|---|---:|---|---|",
    ]
    for s in cert["performance"]:
        by_reading: dict[str, list[dict]] = {}
        for row in s["gate_table"]:
            by_reading.setdefault(row["reading"], []).append(row)
        for reading, rows in by_reading.items():
            within = sum(1 for r in rows if r.get("within_gate"))
            clocks = f" ({rows[0]['clocks']})" if rows[0].get("clocks") else ""
            lines.append(
                f"| `{s['suite']}` | {reading} | {rows[0]['backend']}{clocks} "
                f"| {within} / {len(rows)} | {fmt_ratio(rows)} "
                f"| {'passed' if within == len(rows) else 'FAILED'} |"
            )
        rec: dict[str, list[dict]] = {}
        for row in s["recorded_not_gated"]:
            rec.setdefault(row["reading"], []).append(row)
        for reading, rows in rec.items():
            clocks = f" ({rows[0]['clocks']})" if rows[0].get("clocks") else ""
            lines.append(
                f"| `{s['suite']}` | {reading} | {rows[0]['backend']}{clocks} "
                f"| recorded, not gated ({len(rows)}) | {fmt_ratio(rows)} | - |"
            )
    lines += ["", "Inputs of the readings:", ""]
    for s in cert["performance"]:
        hows = sorted({r.get("inputs") or "not verified" for r in s["readings"]})
        lines.append(f"- `{s['suite']}`: {'; '.join(hows)}.")
    lines += [
        "",
        "### Checks",
        "",
        "| Check | Command | Scope | Result |",
        "|---|---|---|---|",
    ]
    for c in cert["checks"]:
        detail = ""
        if "ctest" in c:
            t = c["ctest"]
            skipped = f", {t['skipped']} skipped" if t.get("skipped") else ""
            detail = f" ({t['tests'] - t['failed']} / {t['tests']} tests{skipped})"
        elif "steps" in c:
            detail = " (" + ", ".join(f"{k} {v}" for k, v in c["steps"].items()) + ")"
        scope = c.get("scope", "tests")
        lines.append(f"| {c['name']} | `{c['command']}` | {scope} | {c['result']}{detail} |")
    lines += ["", END]
    return "\n".join(lines)


def update_readme(path: Path, block: str) -> None:
    text = path.read_text() if path.is_file() else ""
    if BEGIN in text and END in text:
        head, rest = text.split(BEGIN, 1)
        tail = rest.split(END, 1)[1]
        text = head + block + tail
    else:
        text = (text.rstrip() + "\n\n" if text else "") + block + "\n"
    path.write_text(text)


# --- write ---------------------------------------------------------------------------------------


def tree_version() -> str:
    """The version of the tree (VERSION)."""
    return (REPO / "VERSION").read_text().strip()


def series_problem(version: str, tree: str) -> str | None:
    """Why a certificate labelled `version` cannot be written on a tree of version `tree`: the
    rules (the required suites, golden sets and checks) follow the release series, and a label of
    another series than the tree's would pick another series' rules (M9a review: '--version 0.2.1'
    on a 0.3 tree skipped the triad requirements). None when they agree, or when either does not
    parse (an unparsable label requires everything)."""
    label, own = release_series(version), release_series(tree)
    if label is None or own is None or label == own:
        return None
    return (
        f"--version {version} is of the {label[0]}.{label[1]} series, the tree (VERSION {tree}) "
        f"of {own[0]}.{own[1]}: a certificate follows its tree's release series"
    )


def cmd_write(args: argparse.Namespace) -> int:
    results = args.results or REPO / "benchmarks" / "results" / args.version
    if not results.is_dir():
        raise SystemExit(f"{results}: no results directory")
    if (why := series_problem(args.version, tree_version())) is not None:
        raise SystemExit(f"write: {why}")
    head, dirty = head_commit()
    problems: list[str] = []
    dry = args.dry_run
    outside: list[str] = []
    if dry:
        # A dry run of one algorithm's parts (M9a step 5): its suites and golden sets are judged
        # as in a release; every other required part is listed as outside the dry run. Never a
        # release's certificate.
        if results.resolve().is_relative_to((REPO / "benchmarks" / "results").resolve()):
            raise SystemExit("write --dry-run: give --results outside benchmarks/results/")
        doc = tomllib.loads((REPO / "parity" / "goldens.toml").read_text())
        outside += [
            f"golden set {n}" for n, spec in doc["sets"].items() if set_algorithm(n, spec) != dry
        ]
        outside += [
            f"suite {n} ({spec['algorithm']})"
            for n, spec in required_suites(args.version).items()
            if spec["algorithm"] != dry
        ]
        outside += ["the release checks (checks.json)", "the committed fixtures"]
    if dirty and not args.allow_dirty:
        problems.append("the release tree is dirty (commit first, or --allow-dirty for a draft)")
    goldens = golden_suites(results, head, problems, args.version, only=dry)
    perf = performance(results, head, problems, args.version, bool(dry))
    if dry:
        perf = [s for s in perf if s["algorithm"] == dry]
        outside += [
            f"release-only reading {g['reading']} of {s['suite']} ({g['state']}; pending R040)"
            for s in perf
            for g in s.get("release_only", [])
        ]
    if not perf:
        problems.append("no performance-suite summary (parity/bench_suite.py run)")
    present = {s["suite"]: s for s in perf}
    for name, spec in required_suites(args.version).items():
        if dry and spec["algorithm"] != dry:
            continue
        if name not in present:
            since = ".".join(map(str, spec["since"]))
            problems.append(
                f"no performance suite of {spec['algorithm']}: the summary {name}.json of "
                f"benchmarks/paper/{name}.yaml is required from {since} on"
            )
        elif present[name]["algorithm"] != spec["algorithm"]:
            problems.append(f"{name}.json: algorithm {present[name]['algorithm']!r}")
    if dry:
        checklist, fixtures = [], []
    else:
        checklist = checks(results, head, problems, args.version)
        fixtures = committed_fixtures(checklist, problems)
    env = environment()
    env["driver"] = measured_driver(perf, env["driver"], problems)
    # Each measured commit once, as its full SHA (records name commits short or full).
    measured = sorted(
        {
            (resolve(c) + ("+dirty" if c.endswith("+dirty") else "")) if resolve(c) else c
            for c in (
                {r["port_commit"] for g in goldens for r in g["replays"]}
                | {c for s in perf for c in (s["port_commits"] or [])}
                | {c["commit"] for c in checklist}
            )
        }
    )
    version_file = tree_version()
    equivalences = []
    for commit in measured:
        diff = code_diff(commit, head)
        pair = equivalent(commit, head, diff or [], results)
        if pair is not None:
            equivalences.append(
                {
                    "measured": pair["measured"],
                    "release": pair["release"],
                    "differing_paths": pair["differing_paths"],
                    "files": {f"{f['preset']}/{f['file']}": f["result"] for f in pair["files"]},
                    "record": "equivalence.json",
                }
            )
    cert = {
        "schema": SCHEMA,
        "what": "dynG parity certificate (PLAN 8.3): golden parity with the pinned originals, "
        "the performance gates of PLAN 8.6 and the release checks",
        "version": args.version,
        "version_file": version_file,
        "date": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit": head + ("+dirty" if dirty else ""),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "measured_commits": measured,
        "code_paths": CODE_PATHS,
        "code_rule": "every measured commit has the release commit's sources (git diff "
        "<measured> <release> -- code_paths[scope] is empty): the library scope for the "
        "performance gates, the golden replays and the golden mutations; for a check, the scope "
        "it was recorded with (tests: a C++ test suite; packaging: the distributions; repo: a "
        "check of the whole tree but benchmarks/results). In the library scope only, a "
        "difference confined to metadata_paths is accepted when equivalence.json shows the "
        "measured programs unchanged (equivalences)",
        "metadata_paths": METADATA_PATHS,
        "equivalences": equivalences,
        "environment": env,
        "originals": originals(),
        "golden_suites": goldens,
        "committed_fixtures": fixtures,
        "required_suites": {
            name: {"algorithm": spec["algorithm"], "since": ".".join(map(str, spec["since"]))}
            for name, spec in required_suites(args.version).items()
        },
        "performance": perf,
        "checks": checklist,
    }
    if dry:
        cert["dry_run"] = {
            "algorithm": dry,
            "what": "a dry run of one algorithm's parts of a certificate: its performance "
            "suites (recheck_gates) and golden sets judged as in a release; not a release's "
            "certificate",
            "outside": outside,
        }
    cert["verdict"] = {
        "golden_parity": bool(goldens)
        and all(g["passed"] for g in goldens if g["passed"] is not None),
        "committed_fixtures": bool(fixtures) and all(f["passed"] for f in fixtures),
        "performance_gates": bool(perf) and all(s["passed"] for s in perf),
        "checks": bool(checklist) and all(c.get("result") == "passed" for c in checklist),
        "problems": problems,
    }
    if dry:
        cert["verdict"]["committed_fixtures"] = "outside this dry run"
        cert["verdict"]["checks"] = "outside this dry run"
    cert["verdict"]["passed"] = not problems and all(
        cert["verdict"][k]
        for k in ("golden_parity", "committed_fixtures", "performance_gates", "checks")
    )
    (results / "parity.json").write_text(json.dumps(cert, indent=1) + "\n")
    update_readme(results / "README.md", readme_block(cert))
    print(
        f"{results / 'parity.json'}: {'PASSED' if cert['verdict']['passed'] else 'FAILED'}"
        + (f" (a dry run of {dry}; outside it: {len(outside)} parts)" if dry else "")
    )
    for p in problems:
        print(f"  {p}")
    return 0 if cert["verdict"]["passed"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command_name", required=True)
    w = sub.add_parser("write", help="assemble parity.json and the README tables")
    w.add_argument("--version", default=(REPO / "VERSION").read_text().strip())
    w.add_argument("--results", type=Path, default=None)
    w.add_argument("--allow-dirty", action="store_true", help="a draft from an uncommitted tree")
    w.add_argument(
        "--dry-run",
        metavar="ALGORITHM",
        help="a dry run of one algorithm's suites and golden sets (every other required part is "
        "listed as outside it); --results must be outside benchmarks/results/",
    )
    e = sub.add_parser(
        "equivalence",
        help="compare the builds of a measured commit and of the release (METADATA_PATHS only)",
    )
    e.add_argument("--version", default=(REPO / "VERSION").read_text().strip())
    e.add_argument("--results", type=Path, default=None)
    e.add_argument("--measured", required=True, help="the commit whose builds were measured")
    e.add_argument(
        "--clone", required=True, type=Path, help="a clean clone with both commits (it is built)"
    )
    e.add_argument("--presets", default=",".join(EQUIVALENCE_PRESETS))
    c = sub.add_parser("check", help="record one release check in checks.json")
    c.add_argument("--version", default=(REPO / "VERSION").read_text().strip())
    c.add_argument("--results", type=Path, default=None)
    c.add_argument("--name", required=True)
    c.add_argument("--command", required=True, help="the command that was run (recorded)")
    c.add_argument("--commit", help="the commit whose build was checked (default HEAD)")
    c.add_argument("--date", help="when it ran (ISO 8601; default now)")
    c.add_argument(
        "--scope",
        choices=sorted(CODE_PATHS),
        default="tests",
        help="what the check depends on (the paths of CODE_PATHS that must be the release's): "
        + "; ".join(f"{k}: {v}" for k, v in SCOPE_HELP.items()),
    )
    c.add_argument("--ctest-log", type=Path, help="ctest's output: counts and per-test results")
    c.add_argument(
        "--tests-log",
        type=Path,
        action="append",
        help="another log with ctest output (e.g. ci/gpu_local.sh's): per-test results",
    )
    c.add_argument(
        "--evidence",
        type=Path,
        action="append",
        help="a log of what was run (required with --result): its SHA-256 is recorded and an "
        "excerpt committed under checks/",
    )
    c.add_argument("--gpu-summary", type=Path, help="ci/gpu_local.sh's gpu_local_summary.md")
    c.add_argument("--require-steps", help="with --gpu-summary: steps that must have passed")
    c.add_argument(
        "--json-verdict", type=Path, help='a JSON record with a top-level "passed" (mutate.py)'
    )
    c.add_argument("--result", choices=["passed", "failed"])
    c.add_argument("--details")
    args = parser.parse_args(argv)
    commands = {"write": cmd_write, "check": cmd_check, "equivalence": cmd_equivalence}
    return commands[args.command_name](args)


if __name__ == "__main__":
    sys.exit(main())
