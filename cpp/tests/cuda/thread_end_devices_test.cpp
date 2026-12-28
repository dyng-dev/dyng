// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file thread_end_devices_test.cpp
 * @brief A host thread that used two devices through dynG ends with work under way on both, and
 *        leaves the device current that was (ADR 0133). An executable of its own, with the label of
 *        the tests that are run with two cards.
 *
 * The tests skip with fewer than two visible devices; with DYNG_TEST_REQUIRE_TWO_GPUS=1 they fail.
 */
#include "support/thread_end.hpp"

#include <dyng/core/array_view.hpp>
#include <dyng/core/buffer.hpp>
#include <dyng/core/copy.hpp>
#include <dyng/core/resources.hpp>

#include <cuda_runtime_api.h>

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

namespace {

using dyng::resources;
using dyng::test::expect_cuda;
using dyng::test::queue_spin;
using dyng::test::run_in_a_thread;
using dyng::test::spin_cycles;

/// The host side of the copies. It outlives every thread.
const std::vector<std::int32_t>& source() {
  static const std::vector<std::int32_t> values(4096, 7);
  return values;
}

/// Leaves a copy under way on the calling thread's stream of `device`, behind a kernel that spins,
/// and the device current.
void leave_work_on(int device, long long cycles) {
  const resources res = resources::cuda(device);
  expect_cuda(cudaSetDevice(device));
  dyng::buffer<std::int32_t> array(res, source().size());
  queue_spin(cudaStreamPerThread, cycles);
  dyng::copy(res, dyng::host_view(source()), array.view());
}

class CudaThreadEndDevices : public ::testing::Test {
 protected:
  void SetUp() override {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess) devices = 0;
    if (devices < 2) {
      const char* const required = std::getenv("DYNG_TEST_REQUIRE_TWO_GPUS");
      if (required != nullptr && std::string_view(required) == "1") {
        FAIL() << "DYNG_TEST_REQUIRE_TWO_GPUS=1, but " << devices << " device(s) are visible";
      }
      GTEST_SKIP() << "needs two CUDA devices";
    }
    for (const int device : {1, 0}) {  // the kernel is loaded now, not in a thread
      expect_cuda(cudaSetDevice(device));
      queue_spin(cudaStreamPerThread, 1);
      expect_cuda(cudaStreamSynchronize(cudaStreamPerThread));
    }
  }
};

// The longer work is on the device that the thread used first, or on the one that it used last, so
// a wait for one of the two is not enough. The device that is current at the end is the other one.
TEST_F(CudaThreadEndDevices, WaitsForTheWorkOnBoth) {
  for (const int longer : {0, 1}) {
    for (const int first : {0, 1}) {
      SCOPED_TRACE("longer work on device " + std::to_string(longer) + ", device " +
                   std::to_string(first) + " used first");
      run_in_a_thread("work under way on two devices", [&] {
        for (const int device : {first, 1 - first}) {
          leave_work_on(device, device == longer ? 20 * spin_cycles : spin_cycles);
        }
        expect_cuda(cudaSetDevice(longer));
        EXPECT_EQ(cudaStreamQuery(cudaStreamPerThread), cudaErrorNotReady) << "no test";
        expect_cuda(cudaSetDevice(1 - longer));
      });
    }
  }
}

/// Reads which device is current when the thread destroys it.
struct device_reader {
  std::atomic<int>* seen = nullptr;
  device_reader() = default;
  device_reader(const device_reader&) = delete;
  device_reader& operator=(const device_reader&) = delete;
  ~device_reader() {
    int device = -1;
    if (seen != nullptr && cudaGetDevice(&device) == cudaSuccess) seen->store(device);
  }
};

TEST_F(CudaThreadEndDevices, LeavesTheDeviceCurrentThatWas) {
  for (const int current : {0, 1}) {
    std::atomic<int> seen{-1};
    run_in_a_thread("the current device of a thread at its end", [&] {
      // Older than the thread's first use of dynG, so it is destroyed after dynG has waited.
      thread_local device_reader reader;
      reader.seen = &seen;
      leave_work_on(0, spin_cycles);
      leave_work_on(1, spin_cycles);
      expect_cuda(cudaSetDevice(current));
    });
    EXPECT_EQ(seen.load(), current);
  }
}

}  // namespace
