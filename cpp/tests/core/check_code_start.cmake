# SPDX-FileCopyrightText: 2026 The dynG Authors
# SPDX-License-Identifier: Apache-2.0
#
# The place of the ordinary code in the shared library (cpp/src/core/code_start.cpp). Run by CTest
# (code_start): cmake -DNM=<nm> -DLIBRARY=<libdyng.so> -P check_code_start.cmake
#
# 1. The label dyng_code_start lies on a 64-byte boundary.
# 2. The first function of core/backend.cpp, the second object of the link, has the address of the
#    label: the two are linked one after the other.
execute_process(
  COMMAND "${NM}" --defined-only "${LIBRARY}"
  OUTPUT_VARIABLE _symbols
  ERROR_VARIABLE _err
  RESULT_VARIABLE _rc
)
if(NOT _rc EQUAL 0)
  message(FATAL_ERROR "check_code_start: ${NM} failed: ${_err}")
endif()
if(NOT _symbols MATCHES "([0-9a-f]+) t dyng_code_start\n")
  message(FATAL_ERROR "check_code_start: ${LIBRARY} has no label dyng_code_start")
endif()
set(_start "${CMAKE_MATCH_1}")
if(NOT _start MATCHES "[048c]0$")
  message(FATAL_ERROR "check_code_start: the code starts at 0x${_start}, not on a cache line")
endif()
if(NOT _symbols MATCHES "${_start} T _ZN4dyng17backend_available")
  message(
    FATAL_ERROR
      "check_code_start: backend_available() is not at the label 0x${_start}. Either core/backend.cpp "
      "no longer follows code_start.cpp in the link, or it has a new first function: then name it here"
  )
endif()
message(STATUS "check_code_start: the ordinary code starts at 0x${_start}")
