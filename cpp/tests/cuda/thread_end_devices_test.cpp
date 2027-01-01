// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file thread_end_devices_test.cpp
 * @brief Work that is under way on one of two devices while the other one is current (ADR 0133): a
 *        host thread that used both through dynG waits for both at its end, and leaves the device
 *        current that was; a call that throws frees its workspace after the work on its own device.
 *        An executable of its own, with the label of the tests that are run with two cards.
 *
 * The tests skip with fewer than two visible devices; with DYNG_TEST_REQUIRE_TWO_GPUS=1 they fail.
 */
#include "core/resources_access.hpp"
#include "framework/workspace.hpp"
#include "support/thread_end.hpp"

#include <dyng/core/array_view.hpp>
#include <dyng/core/buffer.hpp>
#include <dyng/core/copy.hpp>
#include <dyng/core/memory.hpp>
#include <dyng/core/resources.hpp>
#include <dyng/core/stream.hpp>
#include <dyng/core/types.hpp>

#include <cuda_runtime_api.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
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

class TwoCudaDevices : public ::testing::Test {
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

class CudaThreadEndDevices : public TwoCudaDevices {};
class CudaWorkspaceDevices : public TwoCudaDevices {};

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

/// Page-locked memory that is freed as the library's own resource frees it: wait for the stream, then
/// free. In between it looks whether the work on `device` is finished, because cudaFreeHost() waits as
/// well with this driver, and afterwards nobody can tell.
class watching_pinned_resource {
 public:
  explicit watching_pinned_resource(int device) : device_(device) {}
  void* allocate(dyng::stream_ref s, std::size_t bytes, std::size_t alignment) {
    return upstream_.allocate(s, bytes, alignment);
  }
  void deallocate(dyng::stream_ref s, void* p, std::size_t bytes, std::size_t alignment) noexcept {
    (void)cudaStreamSynchronize(static_cast<cudaStream_t>(s.get()));
    int current = -1;
    (void)cudaGetDevice(&current);
    (void)cudaSetDevice(device_);
    if (cudaStreamQuery(cudaStreamPerThread) == cudaSuccess) ++freed_after_the_work;
    (void)cudaSetDevice(current);
    ++freed;
    upstream_.deallocate_sync(p, bytes, alignment);
  }
  void* allocate_sync(std::size_t bytes, std::size_t alignment) {
    return upstream_.allocate_sync(bytes, alignment);
  }
  void deallocate_sync(void* p, std::size_t bytes, std::size_t alignment) noexcept {
    upstream_.deallocate_sync(p, bytes, alignment);
  }
  [[nodiscard]] dyng::memory_space space() const noexcept {
    return upstream_.space();
  }
  int freed = 0;
  int freed_after_the_work = 0;

 private:
  dyng::pinned_host_memory_resource upstream_;
  int device_;
};

/// A workspace as the engines have them, with the array that the host fills for an upload.
struct upload_workspace final : dyng::detail::pooled_workspace {
  dyng::buffer<std::int32_t> staging;
  [[nodiscard]] std::size_t bytes() const noexcept override {
    return staging.size() * sizeof(std::int32_t);
  }
};

/// What stops the call of the test below.
struct planned_failure {};

// An upload out of the workspace is under way on the device of the handle, the caller has another
// device current, and the call throws. The default stream of the handle is a different one on each
// device, so the wait in front of the free has to find the right one.
TEST_F(CudaWorkspaceDevices, AnExceptionFreesPinnedMemoryAfterTheWorkOnTheDeviceOfTheHandle) {
  for (const int device : {0, 1}) {
    for (const int current : {0, 1}) {
      SCOPED_TRACE("handle on device " + std::to_string(device) + ", device " +
                   std::to_string(current) + " current");
      const resources res = resources::cuda(device);
      watching_pinned_resource pinned(device);
      dyng::buffer<std::int32_t> target(res, source().size());
      res.synchronize();
      bool thrown = false;
      try {
        auto ws = dyng::detail::resources_access::workspaces(res).acquire<upload_workspace>(res);
        ws->staging =
            dyng::buffer<std::int32_t>(source().size(), res.stream(), pinned, res.device());
        std::copy(source().begin(), source().end(), ws->staging.data());
        expect_cuda(cudaSetDevice(device));
        queue_spin(cudaStreamPerThread, 5 * spin_cycles);
        dyng::copy(res, ws->staging.view(), target.view());
        EXPECT_EQ(cudaStreamQuery(cudaStreamPerThread), cudaErrorNotReady) << "no test";
        expect_cuda(cudaSetDevice(current));
        throw planned_failure();
      } catch (const planned_failure&) {
        thrown = true;
      }
      EXPECT_TRUE(thrown);
      EXPECT_EQ(pinned.freed, 1);
      EXPECT_EQ(pinned.freed_after_the_work, 1) << "the wait was for the stream of another device";
      int left = -1;
      expect_cuda(cudaGetDevice(&left));
      EXPECT_EQ(left, current);
      EXPECT_EQ(dyng::to_vector(res, target.view()), source());
    }
  }
}

}  // namespace
