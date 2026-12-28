// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file parts_failures_test.cpp
 * @brief The constructor, trim_memory() and reset_reports() of a part_group (framework/parts.hpp)
 *        when one of their steps fails while the parts work: the exception leaves the call when all
 *        that work is finished (ADR 0133).
 *
 * These steps fail only if the CUDA runtime reports an error, which a test cannot ask for. So this
 * program compiles framework/parts.cpp itself, with four calls replaced: one tells the test which
 * streams were made, and three fail if a test says so. The program uses this copy and not the one of
 * the library, so it has no other tests.
 */
#include "core/budget_counters.hpp"
#include "framework/parts_support.hpp"
#include "support/thread_end.hpp"
#include "util/cuda_check.hpp"

#include <dyng/config.hpp>
#include <dyng/core/copy.hpp>
#include <dyng/core/error.hpp>
#include <dyng/core/logging.hpp>
#include <dyng/core/resources.hpp>
#include <dyng/core/stream.hpp>

#include <cuda_runtime_api.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <functional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

/// Lets one call of a step fail, as long as it lives.
class failure {
 public:
  /// Call number `at` fails, the next one being 0, after it has called `meanwhile`.
  failure(failure*& step, int at, std::function<void()> meanwhile)
      : step_(step), left_(at), meanwhile_(std::move(meanwhile)) {
    step_ = this;
  }
  failure(const failure&) = delete;
  failure& operator=(const failure&) = delete;
  ~failure() {
    step_ = nullptr;
  }
  /// Asked by every call of the step.
  bool is_now() {
    if (left_-- != 0) return false;
    meanwhile_();
    return true;
  }

 private:
  failure*& step_;
  int left_;
  std::function<void()> meanwhile_;
};

// The steps, each with its failure, and the streams that were made.
failure* making_a_pool = nullptr;
failure* trimming_a_pool = nullptr;
failure* copying_to_a_report = nullptr;
std::vector<cudaStream_t> streams;

bool fails(failure* step) {
  return step != nullptr && step->is_now();
}

cudaError_t make_stream(cudaStream_t* stream, unsigned int flags) {
  const cudaError_t status = cudaStreamCreateWithFlags(stream, flags);
  if (status == cudaSuccess) streams.push_back(*stream);
  return status;
}
cudaError_t make_pool(cudaMemPool_t* pool, const cudaMemPoolProps* props) {
  return fails(making_a_pool) ? cudaErrorUnknown : cudaMemPoolCreate(pool, props);
}
cudaError_t trim_pool(cudaMemPool_t pool, std::size_t keep) {
  return fails(trimming_a_pool) ? cudaErrorUnknown : cudaMemPoolTrimTo(pool, keep);
}

}  // namespace

namespace dyng {

template <typename value_t>
void copy_or_fail(const resources& res, detail::non_deduced<array_view<const value_t>> from,
                  array_view<value_t> to) {
  if (fails(copying_to_a_report)) {
    throw cuda_error("the test lets this copy fail", static_cast<int>(cudaErrorUnknown));
  }
  copy(res, from, to);
}

}  // namespace dyng

// Whatever parts.cpp includes is included above, so only its own code is changed. GCC warns about
// types of its anonymous namespace because it takes the file for a header.
// NOLINTBEGIN
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsubobject-linkage"
#endif
#define cudaStreamCreateWithFlags make_stream
#define cudaMemPoolCreate make_pool
#define cudaMemPoolTrimTo trim_pool
#define copy copy_or_fail
#include "framework/parts.cpp"
#undef cudaStreamCreateWithFlags
#undef cudaMemPoolCreate
#undef cudaMemPoolTrimTo
#undef copy
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
// NOLINTEND

namespace {

using dyng::detail::framework::part_group;
using dyng::test::expect_cuda;
using dyng::test::placement_name;

/// Kernels that spin, with an event behind each one, which outlives the stream.
class slow_work {
 public:
  slow_work() = default;
  slow_work(const slow_work&) = delete;
  slow_work& operator=(const slow_work&) = delete;
  ~slow_work() {
    for (const cudaEvent_t event : events_) {
      (void)cudaEventSynchronize(event);
      (void)cudaEventDestroy(event);
    }
  }
  void queue(int device, cudaStream_t stream) {
    const dyng::detail::scoped_device guard(device);
    cudaEvent_t event = nullptr;
    expect_cuda(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    events_.push_back(event);
    dyng::test::spin(stream, dyng::test::spin_cycles);
    expect_cuda(cudaEventRecord(event, stream));
  }
  /// The kernels.
  [[nodiscard]] std::size_t queued() const {
    return events_.size();
  }
  /// Those of them that have not finished.
  [[nodiscard]] std::size_t under_way() const {
    return static_cast<std::size_t>(
        std::count_if(events_.begin(), events_.end(),
                      [](cudaEvent_t event) { return cudaEventQuery(event) != cudaSuccess; }));
  }

 private:
  std::vector<cudaEvent_t> events_;
};

/// Makes a call in which call number `at` of a step fails. Right before that `queue` puts kernels on
/// the streams of parts, `kernels` of them, and none may be under way when the call has thrown.
void expect_a_failure_waits(failure*& step, int at, std::size_t kernels,
                            const std::function<void(slow_work&)>& queue,
                            const std::function<void()>& call) {
  SCOPED_TRACE("call " + std::to_string(at) + " of the step fails");
  slow_work work;
  const failure planned(step, at, [&] { queue(work); });
  EXPECT_THROW(call(), dyng::cuda_error);
  EXPECT_EQ(work.under_way(), 0U);
  EXPECT_EQ(work.queued(), kernels) << "the test shows nothing";
}

/// The number of cards that parts lie on, each of which has a shared pool.
int cards_of(const std::vector<int>& devices) {
  return static_cast<int>(std::set<int>(devices.begin(), devices.end()).size());
}

/// Puts a kernel on the stream of every part.
std::function<void(slow_work&)> on_every_part(const part_group& group) {
  return [&group](slow_work& work) {
    for (int part = 0; part < group.num_parts(); ++part) {
      work.queue(group.device(part), static_cast<cudaStream_t>(group.res(part).stream().get()));
    }
  };
}

/// The shared pools are made first, and then a stream and a pool for one part after the other. When
/// the pool of a part cannot be made, the parts before it may have fills under way.
void expect_the_constructor_waits(const std::vector<int>& devices) {
  SCOPED_TRACE(placement_name(devices));
  for (std::size_t failing = 1; failing < devices.size(); ++failing) {
    streams.clear();
    const auto on_the_parts_before = [&](slow_work& work) {
      ASSERT_EQ(streams.size(), failing + 1);
      for (std::size_t part = 0; part < failing; ++part) {
        work.queue(devices[part], streams[part]);
      }
    };
    expect_a_failure_waits(making_a_pool, cards_of(devices) + static_cast<int>(failing), failing,
                           on_the_parts_before,
                           [&] { const part_group group(dyng::resources::cuda(), devices); });
  }
}

void expect_trim_memory_waits(const std::vector<int>& devices) {
  SCOPED_TRACE(placement_name(devices));
  part_group group(dyng::resources::cuda(), devices);
  const int pools = cards_of(devices) + group.num_parts();
  for (int at = 0; at < pools; ++at) {
    expect_a_failure_waits(trimming_a_pool, at, devices.size(), on_every_part(group),
                           [&] { group.trim_memory(); });
  }
  group.trim_memory();  // the group goes on
}

void expect_reset_reports_waits(const std::vector<int>& devices) {
  SCOPED_TRACE(placement_name(devices));
  part_group group(dyng::resources::cuda(), devices);
  for (int part = 0; part < group.num_parts(); ++part) {
    expect_a_failure_waits(copying_to_a_report, part, devices.size(), on_every_part(group),
                           [&] { group.reset_reports(); });
  }
  group.reset_reports();
}

TEST(PartsThatFailOnCards, TheConstructorWaits) {
  DYNG_NEED_CARDS(1);
  expect_the_constructor_waits({0, 0, 0});
}

TEST(PartsThatFailOnTwoCards, TheConstructorWaits) {
  DYNG_NEED_CARDS(2);
  expect_the_constructor_waits({0, 1, 0});
}

TEST(PartsThatFailOnCards, TrimMemoryWaits) {
  DYNG_NEED_CARDS(1);
  expect_trim_memory_waits({0, 0, 0});
}

TEST(PartsThatFailOnTwoCards, TrimMemoryWaits) {
  DYNG_NEED_CARDS(2);
  expect_trim_memory_waits({0, 1, 0});
}

TEST(PartsThatFailOnCards, ResetReportsWaits) {
  DYNG_NEED_CARDS(1);
  expect_reset_reports_waits({0, 0, 0});
}

TEST(PartsThatFailOnTwoCards, ResetReportsWaits) {
  DYNG_NEED_CARDS(2);
  expect_reset_reports_waits({0, 1, 0});
}

}  // namespace
