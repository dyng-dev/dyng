// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file thread_end_test.cpp
 * @brief A host thread that used a device through dynG ends, whatever is under way on its
 *        per-thread default stream (ADR 0133; support/thread_end.hpp says what happened before).
 *
 * Every thread here takes memory from the pool of the device resource and leaves with a kernel that
 * spins on its stream, mostly with work of dynG behind it. Nothing in these threads waits: that is
 * the point. The tests skip when no CUDA device is visible.
 */
#include "support/thread_end.hpp"

#include "support/gtest_helpers.hpp"

#include <dyng/core/array_view.hpp>
#include <dyng/core/buffer.hpp>
#include <dyng/core/copy.hpp>
#include <dyng/core/error.hpp>
#include <dyng/core/memory.hpp>
#include <dyng/core/resources.hpp>
#include <dyng/core/stream.hpp>

#include <cuda_runtime_api.h>

#include <gtest/gtest.h>

#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace {

using dyng::host_view;
using dyng::resources;
using dyng::test::join_or_die;
using dyng::test::queue_spin;
using dyng::test::run_in_a_thread;

constexpr std::size_t count = 4096;

/// The host side of the copies. It outlives every thread.
const std::vector<std::int32_t>& source() {
  static const std::vector<std::int32_t> values(count, 7);
  return values;
}

/// A device array of the calling thread with a copy into it, behind a kernel that spins.
dyng::buffer<std::int32_t> upload_behind_a_spin(const resources& res) {
  dyng::buffer<std::int32_t> device(res, count);
  queue_spin(static_cast<cudaStream_t>(res.stream().get()));
  dyng::copy(res, host_view(source()), device.view());
  return device;
}

/// Whether the calling thread's stream is still busy, as every one of these tests needs it.
void expect_busy(cudaStream_t stream = cudaStreamPerThread) {
  EXPECT_EQ(cudaStreamQuery(stream), cudaErrorNotReady) << "nothing is under way: no test";
}

class CudaThreadEnd : public ::testing::Test {
 protected:
  void SetUp() override {
    DYNG_SKIP_IF_NO_CUDA();
    queue_spin(cudaStreamPerThread, 1);  // the kernel is loaded now, not in a thread
    ASSERT_EQ(cudaStreamSynchronize(cudaStreamPerThread), cudaSuccess);
  }
};

TEST_F(CudaThreadEnd, AfterABufferAndACopy) {
  const resources res = resources::cuda(0);
  for (int i = 0; i < 20; ++i) {
    run_in_a_thread("a buffer and a copy", [&] {
      (void)upload_behind_a_spin(res);  // the copy, and then the free of the buffer
      expect_busy();
    });
  }
}

TEST_F(CudaThreadEnd, WithTheResultInTheHandsOfAnotherThread) {
  const resources res = resources::cuda(0);
  std::optional<dyng::buffer<std::int32_t>> result;
  run_in_a_thread("a buffer that another thread reads", [&] {
    result.emplace(upload_behind_a_spin(res));
    expect_busy();
  });
  // The thread waited for its copy, so nobody else has to order anything with it.
  EXPECT_EQ(dyng::to_vector(res, std::as_const(*result).view()), source());
}

TEST_F(CudaThreadEnd, AfterAnException) {
  const resources res = resources::cuda(0);
  run_in_a_thread("an exception behind a copy", [&] {
    try {
      const dyng::buffer<std::int32_t> device = upload_behind_a_spin(res);
      throw std::runtime_error("the caller's own");
    } catch (const std::runtime_error&) {
      expect_busy();
    }
  });
}

// The work behind the last call of dynG is the caller's own, and dynG's memory is gone already.
TEST_F(CudaThreadEnd, WithWorkOfTheCallerBehindTheLastCall) {
  const resources res = resources::cuda(0);
  run_in_a_thread("the caller's own kernel", [&] {
    (void)dyng::buffer<std::int32_t>(res, count);
    res.synchronize();
    queue_spin(cudaStreamPerThread);
    expect_busy();
  });
}

// A thread that only frees what another thread has allocated.
TEST_F(CudaThreadEnd, AfterTheFreeOfAnotherThreadsBuffer) {
  const resources res = resources::cuda(0);
  std::optional<dyng::buffer<std::int32_t>> shared;
  shared.emplace(res, count);
  res.synchronize();
  run_in_a_thread("the free of another thread's buffer", [&] {
    queue_spin(cudaStreamPerThread);
    shared.reset();
    expect_busy();
  });
}

/// Uses dynG when the thread destroys it.
struct late_user {
  const resources* res = nullptr;
  std::atomic<int>* done = nullptr;
  late_user() = default;
  late_user(const late_user&) = delete;
  late_user& operator=(const late_user&) = delete;
  ~late_user() {
    if (res == nullptr) return;
    try {
      (void)upload_behind_a_spin(*res);
      done->fetch_add(cudaStreamQuery(cudaStreamPerThread) == cudaErrorNotReady ? 1 : 100);
    } catch (...) {
      done->fetch_add(1000);
    }
  }
};

// An object of the thread that is older than its first use of dynG is destroyed after dynG has
// waited; what it does with dynG then is waited for again.
// (This test and the last one need a libstdc++ that destroys such objects before the driver cleans
// up, as those of the distributions do; ADR 0133 has the exception.)
TEST_F(CudaThreadEnd, AfterAnObjectOfTheThreadThatUsesDyngAtItsEnd) {
  const resources res = resources::cuda(0);
  std::atomic<int> done{0};
  run_in_a_thread("a thread_local object that uses dynG", [&] {
    thread_local late_user late;
    late.res = &res;
    late.done = &done;
    (void)upload_behind_a_spin(res);
    expect_busy();
  });
  EXPECT_EQ(done.load(), 1);
}

TEST_F(CudaThreadEnd, OnEveryDeviceItUsed) {
  int devices = 0;
  ASSERT_EQ(cudaGetDeviceCount(&devices), cudaSuccess);
  if (devices < 2) GTEST_SKIP() << "needs two CUDA devices";
  const resources first = resources::cuda(0);
  const resources second = resources::cuda(1);
  for (const int busy : {0, 1}) {
    SCOPED_TRACE("busy device " + std::to_string(busy));
    run_in_a_thread("two devices", [&] {
      // The device that is current at the end is not the busy one.
      (void)dyng::buffer<std::int32_t>(first, count);
      (void)dyng::buffer<std::int32_t>(second, count);
      ASSERT_EQ(cudaSetDevice(busy), cudaSuccess);
      (void)upload_behind_a_spin(busy == 0 ? first : second);
      expect_busy();
      ASSERT_EQ(cudaSetDevice(1 - busy), cudaSuccess);
    });
  }
}

// On a stream of the caller nothing is waited for: the thread ends while the work is under way.
TEST_F(CudaThreadEnd, DoesNotWaitForAStreamOfTheCaller) {
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
  {
    const resources res = resources::cuda(0, dyng::stream_ref(stream));
    dyng::buffer<std::int32_t> device(res, count);
    res.synchronize();
    run_in_a_thread("a stream of the caller", [&] {
      queue_spin(stream, 100 * dyng::test::spin_cycles);  // a second
      dyng::copy(res, host_view(source()), device.view());
    });
    expect_busy(stream);
    EXPECT_EQ(dyng::to_vector(res, std::as_const(device).view()), source());
  }
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// The wait at the end of a thread is not one of a call: no exception, no device changed, and the
// threads that go on are not held up.
TEST_F(CudaThreadEnd, ManyThreadsAtOnce) {
  const resources res = resources::cuda(0);
  std::vector<std::thread> threads;
  threads.reserve(16);
  std::atomic<int> failures{0};
  for (int t = 0; t < 16; ++t) {
    threads.emplace_back([&] {
      try {
        for (int i = 0; i < 3; ++i) (void)upload_behind_a_spin(res);
      } catch (const std::exception&) {
        failures.fetch_add(1);
      }
    });
  }
  for (std::thread& t : threads) join_or_die(t, "one of many threads");
  EXPECT_EQ(failures.load(), 0);
}

// In this suite, because compute-sanitizer reports the errors that the thread causes on purpose
// (ci/gpu_local.sh).
TEST(CudaApiErrors, AThreadEndsAfterACallThatFailed) {
  DYNG_SKIP_IF_NO_CUDA();
  const resources res = resources::cuda(0);
  run_in_a_thread("an allocation that fails behind a copy", [&] {
    const dyng::buffer<std::int32_t> device = upload_behind_a_spin(res);
    constexpr std::size_t too_much = std::size_t{1} << 43;
    EXPECT_THROW((void)dyng::buffer<std::int32_t>(res, too_much), dyng::out_of_memory_error);
    (void)cudaGetLastError();
    queue_spin(cudaStreamPerThread);
    // And an error of the runtime that nobody has asked for.
    EXPECT_NE(cudaEventRecord(nullptr, cudaStreamPerThread), cudaSuccess);
    expect_busy();
  });
}

/// Ends the process when the thread that owns it ends.
struct exit_at_thread_end {
  bool armed = false;
  exit_at_thread_end() = default;
  exit_at_thread_end(const exit_at_thread_end&) = delete;
  exit_at_thread_end& operator=(const exit_at_thread_end&) = delete;
  ~exit_at_thread_end() {
    if (armed) ::_exit(17);
  }
};

/// Whether the child ended as it should. The child itself leaves this function like its parent.
bool use_and_fork(const resources& res) {
  thread_local exit_at_thread_end last;  // older than the use of dynG, so it is destroyed after it
  last.armed = false;
  (void)upload_behind_a_spin(res);
  const pid_t child = ::fork();
  if (child == 0) {
    ::alarm(30);  // a child that hangs ends with a signal
    last.armed = true;
    return false;
  }
  int status = 0;
  const bool ended = child > 0 && ::waitpid(child, &status, 0) == child;
  return ended && WIFEXITED(status) && WEXITSTATUS(status) == 17;
}

// A forked child cannot use CUDA. Its only thread is the one that called fork(), with everything
// that dynG had remembered for its end; it ends without a wait.
TEST_F(CudaThreadEnd, InAForkedChildDoesNothing) {
  const resources res = resources::cuda(0);
  bool good = false;
  std::thread thread([&] { good = use_and_fork(res); });
  join_or_die(thread, "a thread that has called fork()");
  EXPECT_TRUE(good) << "the child did not end as it should";
}

}  // namespace
