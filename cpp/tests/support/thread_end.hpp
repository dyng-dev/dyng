// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file thread_end.hpp
 * @brief Helpers of the tests about work that is under way when a call returns, or when a host
 *        thread ends (ADR 0133). For executables with hypergraph/stream_probe_kernels.cu.
 *
 * With driver 590 a host thread that has taken memory from a CUDA pool on its per-thread default
 * stream never ends if work is under way on that stream at its end, and nobody can join() it. That
 * needs a slow device or a fast thread, so it happens now and then only. These tests do not wait
 * for the accident: a kernel that spins for some milliseconds goes in front, and whatever is queued
 * behind it is under way until somebody waits.
 */
#pragma once

#include "support/join_or_die.hpp"

#include <dyng/core/error.hpp>
#include <dyng/core/memory.hpp>
#include <dyng/core/resources.hpp>
#include <dyng/core/stream.hpp>
#include <dyng/core/types.hpp>

#include <cuda_runtime_api.h>

#include <gtest/gtest.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace dyng::test::hyper {
/// Spins for about `spin_cycles` clock cycles on `stream`, then copies `n` values
/// (hypergraph/stream_probe_kernels.cu).
cudaError_t queue_delayed_copy(const std::int32_t* from, std::int32_t* to, std::size_t n,
                               long long spin_cycles, cudaStream_t stream);
}  // namespace dyng::test::hyper

namespace dyng::test {

/// The clock cycles that the kernel in front of a call spins: some 12 ms on the devices of 2020 to
/// 2025.
inline constexpr long long spin_cycles = 20000000;

/// Throws if a call of the CUDA runtime in a helper failed.
inline void expect_cuda(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

/// Queues a kernel that spins on `stream`, and nothing else (queue_spin() is for the tests).
inline void spin(cudaStream_t stream, long long cycles) {
  if (dyng::test::hyper::queue_delayed_copy(nullptr, nullptr, 0, cycles, stream) != cudaSuccess) {
    throw std::runtime_error("the kernel that spins was not queued");
  }
}

/// A stream that nothing of a test is on. mark() returns when the device has passed a mark on it:
/// at once if the device is free, later if it works for other processes too.
class side_stream {
 public:
  side_stream() {
    expect_cuda(cudaEventCreateWithFlags(&event_, cudaEventDisableTiming));
    // Streams can share a queue of the device, and then the mark would wait for the kernel that
    // spins on the other stream. Take one that does not.
    for (int attempt = 0; attempt < 16; ++attempt) {
      expect_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
      spin(cudaStreamPerThread, 10 * spin_cycles);
      mark();
      const bool passed = cudaStreamQuery(cudaStreamPerThread) == cudaErrorNotReady;
      expect_cuda(cudaStreamSynchronize(cudaStreamPerThread));
      if (passed) return;
    }
    throw std::runtime_error("no stream runs beside the one of the thread");
  }
  void mark() {
    expect_cuda(cudaEventRecord(event_, stream_));
    expect_cuda(cudaEventSynchronize(event_));
  }

 private:
  cudaStream_t stream_ = nullptr;
  cudaEvent_t event_ = nullptr;
};

/// The side stream of the program. Made before the first kernel of a test, because its constructor
/// waits for the stream of the thread.
inline side_stream& beside() {
  static side_stream side;
  return side;
}

/// Queues a kernel that spins on `stream`.
inline void queue_spin(cudaStream_t stream, long long cycles = spin_cycles) {
  (void)beside();
  spin(stream, cycles);
}

/// Whether the work on `stream` is finished. A call that has waited may leave marks behind, which
/// the device passes at once if nothing is in front of them: the event of a lease of the workspace.
/// They get the time that the device needs for a mark on another stream, and 2 ms.
inline bool is_finished(cudaStream_t stream) {
  cudaError_t state = cudaStreamQuery(stream);
  if (state != cudaErrorNotReady) return state == cudaSuccess;
  beside().mark();
  const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(2);
  do {
    state = cudaStreamQuery(stream);
  } while (state == cudaErrorNotReady && std::chrono::steady_clock::now() < end);
  return state == cudaSuccess;
}

/// A device resource that delays the stream of one allocation right in front of it, and may let
/// that allocation fail with all after it. It keeps the blocks that come back until it is
/// destroyed, so that no queued free looks like work that a call has left behind.
class delaying_resource {
 public:
  explicit delaying_resource(int device)
      : upstream_(dyng::default_device_memory_resource(device)) {}
  delaying_resource(const delaying_resource&) = delete;
  delaying_resource& operator=(const delaying_resource&) = delete;
  ~delaying_resource() {
    for (const block& b : kept_) upstream_.deallocate(b.stream, b.data, b.bytes, b.alignment);
  }
  void* allocate(dyng::stream_ref s, std::size_t bytes, std::size_t alignment) {
    if (left_ == 0) {
      reached_ = true;
      queue_spin(static_cast<cudaStream_t>(s.get()), spin_cycles / 2);
    }
    if (left_ >= 0) --left_;
    if (reached_ && fail_) throw dyng::out_of_memory_error("delaying_resource: injected failure");
    ++allocations_;
    return upstream_.allocate(s, bytes, alignment);
  }
  void deallocate(dyng::stream_ref s, void* p, std::size_t bytes, std::size_t alignment) noexcept {
    kept_.push_back({s, p, bytes, alignment});
  }
  void* allocate_sync(std::size_t bytes, std::size_t alignment) {
    return allocate(dyng::stream_ref(), bytes, alignment);
  }
  void deallocate_sync(void* p, std::size_t bytes, std::size_t alignment) noexcept {
    deallocate(dyng::stream_ref(), p, bytes, alignment);
  }
  [[nodiscard]] dyng::memory_space space() const noexcept {
    return dyng::memory_space::device;
  }
  /// Delay the stream in front of the allocation after the next n (n < 0: of none).
  void delay_after(long long n, bool fail) {
    left_ = n;
    fail_ = fail;
    reached_ = false;
  }
  /// Whether the allocation came that delay_after() named.
  [[nodiscard]] bool reached() const {
    return reached_;
  }
  /// The allocations that succeeded.
  [[nodiscard]] long long allocations() const {
    return allocations_;
  }

 private:
  struct block {
    dyng::stream_ref stream;
    void* data;
    std::size_t bytes, alignment;
  };
  dyng::memory_resource_ref upstream_;
  std::vector<block> kept_;
  long long left_ = -1, allocations_ = 0;
  bool fail_ = false, reached_ = false;
};

/// Makes one call and returns what was wrong: it threw something that it should not, or it left work
/// under way on the per-thread default stream of this thread though it must have waited.
template <typename must_wait_t>
std::string call_and_look(const std::function<void()>& call, bool may_fail,
                          const must_wait_t& must_wait) {
  std::string wrong;
  try {
    call();
  } catch (const dyng::out_of_memory_error& e) {
    if (!may_fail) wrong = e.what();
  } catch (const std::exception& e) {
    wrong = e.what();
  }
  if (!is_finished(cudaStreamPerThread)) {
    if (must_wait()) wrong += " the call left work under way on the stream of its thread";
    expect_cuda(cudaStreamSynchronize(cudaStreamPerThread));  // so that this thread ends
  }
  return wrong;
}

/// The tests of one call: `prepare` gets a handle, builds with it what the call needs, and returns
/// the call. Here a kernel that spins stands in front of the whole call. A call that takes no device
/// memory may leave that kernel alone, because it has nothing under way itself, unless `always` says
/// that it puts work on the stream.
template <typename prepare_t>
std::string delay_the_call(const prepare_t& prepare, bool always = false) {
  delaying_resource memory(0);
  dyng::resources res = dyng::resources::cuda(0);
  res.set_memory_resource(memory);
  const std::function<void()> call = prepare(res);
  res.synchronize();
  const long long before = memory.allocations();
  queue_spin(cudaStreamPerThread);
  return call_and_look(call, false, [&] { return always || memory.allocations() != before; });
}

/// Here it stands in front of every device allocation of the call in turn, which fails with all
/// after it if `fail`: a call may wait early and leave behind what it queues later. Returns at most
/// one line per allocation.
template <typename prepare_t>
std::string delay_every_allocation(const prepare_t& prepare, bool fail) {
  std::string wrong;
  for (long long allocation = 0;; ++allocation) {
    delaying_resource memory(0);
    dyng::resources res = dyng::resources::cuda(0);
    res.set_memory_resource(memory);
    const std::function<void()> call = prepare(res);
    res.synchronize();
    memory.delay_after(allocation, fail);
    const std::string error = call_and_look(call, fail, [&] { return memory.reached(); });
    if (!error.empty()) wrong += "allocation " + std::to_string(allocation) + ": " + error + "\n";
    if (!memory.reached()) return wrong;
    memory.delay_after(-1, false);
  }
}

/// Runs `work` in a thread of its own, which must end. An exception that leaves `work` is a failure
/// of the test.
template <typename work_t>
void run_in_a_thread(const std::string& what, work_t&& work) {
  std::string error;
  std::thread thread([&] {
    try {
      std::forward<work_t>(work)();
    } catch (const std::exception& e) {
      error = e.what();
    }
  });
  join_or_die(thread, what);
  EXPECT_EQ(error, "") << what;
}

}  // namespace dyng::test
