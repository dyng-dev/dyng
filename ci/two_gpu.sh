#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 The dynG Authors
# SPDX-License-Identifier: Apache-2.0
#
# The tests of code on several parts, on two GPUs (ADR 0131; docs/developer/conformance.md, "Checks
# of code on several parts"): every test with the labels `gpu` and `parts` of a CUDA build, with two
# cards visible. On one card the same tests run in `ctest -L gpu`; only here do parts lie on
# different cards, where a kernel that reads memory it must not read is stopped by the hardware.
# Tests that need two cards for another reason have the labels too: a host thread that ends with work
# under way on both, and a call that throws with work under way on the card that is not current (ADR
# 0133).
#
#   ci/two_gpu.sh build/dev-cuda 1      # the build tree, and the test GPU (index or UUID)
#
# The second card is the first other one with peer access to the test GPU. The tests get both by UUID,
# the test GPU first, and DYNG_TEST_REQUIRE_TWO_GPUS=1, which turns a missing card into a failure. A
# test that skips all the same fails the script: ctest itself ends with 0 when every test skips.
#
# Exit status: 0 the tests passed; 77 skipped, with the reason in one line:
#   - the machine has one card;
#   - no other card has peer access to the test GPU (nvidia-smi topo -p2p r);
#   - another program computes on the second card, and still does after 60 seconds. A display server
#     does not count: it is no compute program for nvidia-smi.
# Everything else is a failure, also a build without such tests.
#
# This script takes NO lock. On a shared machine call it under the shared lock, as ci/gpu_local.sh
# does (its step `two-gpu`), so that it never overlaps a timing run:
#   flock -s "$DYNG_SCRATCH/perf.lock" nice -n 10 ci/two_gpu.sh build/dev-cuda 1
#
# It can disturb other programs on the test GPU: parts.private_memory_faults makes an illegal memory
# access there on purpose, which can set clock64() back to about 0 in the kernels of all processes on
# that card (ADR 0131). The shared lock does not prevent that. A kernel of another program that waits
# by `clock64() - start` may then wait for minutes; nothing else happens to it.
set -euo pipefail

usage() { sed -n '5,/^set -euo/{/^set -euo/!p}' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }
fail() {
  echo "ci/two_gpu.sh: $*" >&2
  exit 1
}
skip() {
  echo "ci/two_gpu.sh: skipped: $*"
  exit 77
}

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
  usage
  exit 0
fi
if [ "$#" -ne 2 ]; then
  echo "usage: ci/two_gpu.sh <build dir> <gpu> (try --help)" >&2
  exit 2
fi
build_dir="$1"
gpu="$2"

if ! command -v ctest >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  source "$(dirname "${BASH_SOURCE[0]}")/../scripts/dev_env.sh"
fi
[ -d "${build_dir}" ] || fail "there is no build tree ${build_dir}"

# The cards, as nvidia-smi numbers them.
cards="$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader)" || fail "nvidia-smi failed"
indices=()
uuids=()
first=""
while IFS=', ' read -r index uuid; do
  [ -n "${uuid}" ] || continue
  if [ "${index}" = "${gpu}" ] || [ "${uuid}" = "${gpu}" ]; then
    first="${#indices[@]}"
  fi
  indices+=("${index}")
  uuids+=("${uuid}")
done <<<"${cards}"
[ -n "${first}" ] || fail "nvidia-smi lists no GPU ${gpu}"
[ "${#indices[@]}" -ge 2 ] || skip "this machine has one GPU"

# The row of the test GPU in the table of peer access: "GPU1  OK  X", one column per card. The table
# has terminal codes also when it goes to a pipe.
table="$(nvidia-smi topo -p2p r)" || fail "nvidia-smi topo -p2p r failed"
table="$(sed $'s/\x1b\\[[0-9;]*m//g' <<<"${table}")"
row="$(awk -v name="GPU${indices[first]}" '$1 == name && $2 !~ /^GPU/' <<<"${table}")"
[ -n "${row}" ] || fail "nvidia-smi topo -p2p r has no row for GPU ${indices[first]}"
read -r -a access <<<"${row}"
second=""
for i in "${!indices[@]}"; do
  if [ "${i}" != "${first}" ] && [ "${access[i + 1]:-}" = "OK" ]; then
    second="${i}"
    break
  fi
done
[ -n "${second}" ] || skip "no other GPU has peer access to GPU ${indices[first]}"

# Another program on the second card: wait for its end, but not for long.
waited=0
while true; do
  programs="$(nvidia-smi -i "${uuids[second]}" --query-compute-apps=pid,process_name \
    --format=csv,noheader)" || fail "nvidia-smi --query-compute-apps failed"
  [ -n "${programs}" ] || break
  if [ "${waited}" -ge 60 ]; then
    skip "another program computes on GPU ${indices[second]}: $(head -n 1 <<<"${programs}")"
  fi
  sleep 5
  waited=$((waited + 5))
done

echo "ci/two_gpu.sh: GPU ${indices[first]} (${uuids[first]}) and GPU ${indices[second]}" \
  "(${uuids[second]})"
log="$(mktemp "${TMPDIR:-/tmp}/dyng-two-gpu.XXXXXX")"
trap 'rm -f "${log}"' EXIT
status=0
# A label is one regular expression, and a test needs both. The limit is for a test that hangs.
CUDA_VISIBLE_DEVICES="${uuids[first]},${uuids[second]}" DYNG_TEST_REQUIRE_TWO_GPUS=1 \
  ctest --test-dir "${build_dir}" --no-tests=error --output-on-failure --timeout 300 -j 8 \
  -L '^gpu$' -L '^parts$' 2>&1 | tee "${log}" || status=$?
[ "${status}" -eq 0 ] || fail "the tests failed (ctest: ${status})"
if grep -q '^The following tests did not run:' "${log}"; then
  fail "a test did not run (the list above); with two cards none may skip"
fi
echo "ci/two_gpu.sh: passed"
