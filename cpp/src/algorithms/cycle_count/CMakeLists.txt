# SPDX-FileCopyrightText: 2026 The dynG Authors
# SPDX-License-Identifier: Apache-2.0

dyng_add_algorithm(
  NAME
  cycle_count
  SOURCES
  cycle_count.cpp
  static_sequential.cpp
  static_openmp.cpp
  sequential.cpp
  openmp.cpp
  CUDA_SOURCES
  static_cuda.cu
  cuda.cu
)

# The lean engine is a kernel group of its own (ADR 0109 part B): a process that runs the fused engine
# only, the default, loads none of its kernels.
if(TARGET dyng_cycle_count AND DYNG_ENABLE_CUDA)
  dyng_add_module(NAME cycle_count_lean KERNEL_GROUP cycle_count_lean CUDA_SOURCES
                  "${CMAKE_CURRENT_SOURCE_DIR}/lean_engine.cu"
  )
endif()
