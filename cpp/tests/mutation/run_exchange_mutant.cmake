# SPDX-FileCopyrightText: 2026 The dynG Authors
# SPDX-License-Identifier: Apache-2.0
#
# Runs one executable of dyng_add_exchange_mutant() (cpp/tests/CMakeLists.txt) through run_mutant.cmake,
# with the same variables (EXE, EXPECT, NAME, FILTER) and the same verdict. In addition at least one test
# must have run: a control passes also if its filter matches nothing, or if it is divided into more CTests
# than it has tests, and that shows nothing. The number comes from GoogleTest's report on this very run, so
# it counts the tests of this shard only.

set(_report "${EXE}.${NAME}.json")
file(REMOVE "${_report}")
set(ENV{GTEST_OUTPUT} "json:${_report}")
include("${CMAKE_CURRENT_LIST_DIR}/run_mutant.cmake")
file(READ "${_report}" _json)
file(REMOVE "${_report}")
string(JSON _selected GET "${_json}" tests)
string(JSON _disabled GET "${_json}" disabled)
if(NOT _selected GREATER _disabled)
  message(FATAL_ERROR "mutation ${NAME}: no test ran (filter '${FILTER}')")
endif()
