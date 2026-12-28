// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file thread_end_context_test.cpp
 * @brief The end of a host thread that used dynG, and the context of the device (ADR 0133): the
 *        wait makes no context where there is none, and it is made in a context of the program.
 *
 * An executable of its own, because one test must be the first user of the device and the other one
 * resets it. They are in the order in which they also pass in one process, as memcheck runs them.
 */
#include "support/gtest_helpers.hpp"
#include "support/thread_end.hpp"

#include <dyng/core/array_view.hpp>
#include <dyng/core/buffer.hpp>
#include <dyng/core/copy.hpp>
#include <dyng/core/resources.hpp>

#include <cuda_runtime_api.h>

#include <gtest/gtest.h>

#include <dlfcn.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using dyng::resources;
using dyng::test::expect_cuda;
using dyng::test::run_in_a_thread;
using dyng::test::spin;
using dyng::test::spin_cycles;

/// A function of the driver, which the test does not link. All of them return 0 if they succeed.
template <typename function_t>
function_t* driver_function(const char* name) {
  static void* const driver = ::dlopen("libcuda.so.1", RTLD_NOW);
  void* const function = driver != nullptr ? ::dlsym(driver, name) : nullptr;
  if (function == nullptr) throw std::runtime_error(std::string("no ") + name);
  return reinterpret_cast<function_t*>(function);
}

void expect_driver(int status, const char* what) {
  if (status != 0) throw std::runtime_error(std::string(what) + ": " + std::to_string(status));
}

/// Whether device 0 has its primary context, the one that the runtime uses.
bool has_primary_context() {
  unsigned int flags = 0;
  int active = -1;
  expect_driver(driver_function<int(int, unsigned int*, int*)>("cuDevicePrimaryCtxGetState")(
                    0, &flags, &active),
                "cuDevicePrimaryCtxGetState");
  return active != 0;
}

// The thread works in a context that the program made with the driver's interface, and the primary
// one does not exist.
TEST(CudaThreadEndContext, WaitsInAContextOfTheProgram) {
  DYNG_SKIP_IF_NO_CUDA();
  const std::vector<std::int32_t> source(4096, 7);
  void* context = nullptr;
  run_in_a_thread("a context of the program", [&] {
    expect_driver(driver_function<int(unsigned int)>("cuInit")(0), "cuInit");
    expect_driver(driver_function<int(void**, unsigned int, int)>("cuCtxCreate_v2")(&context, 0, 0),
                  "cuCtxCreate");
    const resources res = resources::cuda(0);
    dyng::buffer<std::int32_t> array(res, source.size());
    spin(cudaStreamPerThread, 10 * spin_cycles);
    dyng::copy(res, dyng::host_view(source), array.view());
    EXPECT_FALSE(has_primary_context()) << "no test";
    EXPECT_EQ(cudaStreamQuery(cudaStreamPerThread), cudaErrorNotReady) << "no test";
  });
  EXPECT_FALSE(has_primary_context()) << "the end of the thread made a context";
  expect_driver(driver_function<int(void*)>("cuCtxDestroy_v2")(context), "cuCtxDestroy");
}

// A wait for a stream makes the context of a device that was reset again.
TEST(CudaThreadEndContext, MakesNoneAfterAReset) {
  DYNG_SKIP_IF_NO_CUDA();
  run_in_a_thread("a device that was reset", [&] {
    const resources res = resources::cuda(0);
    (void)dyng::buffer<std::int32_t>(res, 4096);
    res.synchronize();
    EXPECT_TRUE(has_primary_context()) << "no test";
    expect_cuda(cudaDeviceReset());
    EXPECT_FALSE(has_primary_context()) << "no test";
  });
  EXPECT_FALSE(has_primary_context()) << "the end of the thread made a context";
}

}  // namespace
