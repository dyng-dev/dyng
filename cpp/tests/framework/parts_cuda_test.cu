// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file parts_cuda_test.cu
 * @brief The parts of a run (framework/parts.hpp) on cards: their streams, blocks and memory, what
 *        an array and an exception wait for, the poison, the accesses of parts_test.cpp in kernels,
 *        the report and the counters, and kernels that wait: for a word of the host, and those of
 *        p = 1, 2, 4 and 8 parts for each other. The tests with parts on two cards skip if they
 *        cannot lie there (parts_support.hpp).
 */
#include "core/resources_access.hpp"
#include "framework/parts_support.hpp"
#include "framework/scratch_buffer.hpp"
#include "framework/workspace.hpp"
#include "operators/cuda_execution.cuh"
#include "support/test_seeds.hpp"
#include "support/thread_end.hpp"
#include "util/cuda_check.hpp"

#include <dyng/core/buffer.hpp>
#include <dyng/core/copy.hpp>
#include <dyng/core/error.hpp>
#include <dyng/core/resources.hpp>

#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <cooperative_groups.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

namespace framework = dyng::detail::framework;
using dyng::detail::scoped_device;
using dyng::detail::operators::cuda_exec;
using dyng::test::one_card_placements;
using dyng::test::placement_name;
using dyng::test::two_card_placements;
using framework::part_access;
using framework::part_group;
using framework::part_options;
using framework::part_poison;
using framework::remote_view;
using kind = framework::part_violation_kind;
using placements = std::vector<std::vector<int>>;

/// About 0.1 s: longer than anything that a test starts on another stream meanwhile.
constexpr long long a_while = 170'000'000;

cudaStream_t native(const dyng::resources& res) {
  return static_cast<cudaStream_t>(res.stream().get());
}

part_options poisoned(part_poison poison) {
  part_options options;
  options.poison = poison;
  return options;
}

part_group make_group(const std::vector<int>& devices, part_poison poison = part_poison::pattern) {
  return part_group(dyng::resources::cuda(), devices, poisoned(poison));
}

std::vector<std::size_t> same_size(const std::vector<int>& devices, std::size_t size) {
  return std::vector<std::size_t>(devices.size(), size);
}

// ------------------------------------------------------------------------------------------------
// Functors and kernels
// ------------------------------------------------------------------------------------------------

/// p[i] = base + i.
struct count_from {
  std::uint32_t* p;
  std::uint32_t base;
  DYNG_HD void operator()(std::int64_t i) const {
    p[i] = base + static_cast<std::uint32_t>(i);
  }
};

/// to[i] = from.load(i).
template <typename view_t>
struct load_all {
  view_t from;
  std::uint32_t* to;
  DYNG_HD void operator()(std::int64_t i) const {
    to[i] = from.load(i);
  }
};

/// to.store(i, base + i).
template <typename view_t>
struct store_all {
  view_t to;
  std::uint32_t base;
  DYNG_HD void operator()(std::int64_t i) const {
    to.store(i, base + static_cast<std::uint32_t>(i));
  }
};

/// A workspace as the engines keep them between two runs.
struct kept_copies final : dyng::detail::pooled_workspace {
  dyng::detail::scratch_buffer<std::uint32_t> values;
  [[nodiscard]] std::size_t bytes() const noexcept override {
    return values.bytes();
  }
};

/// Counts through the report, one call per thread.
struct count_work {
  framework::part_report* report;
  int to;
  DYNG_HD void operator()(std::int64_t i) const {
    report->add_entries_read(static_cast<std::uint64_t>(i));
    report->add_bytes_to(to, 8);
    if (i == 0) {
      report->add_exchange();
    }
  }
};

/// Keeps a stream busy, then copies.
__global__ void slow_copy_kernel(const std::uint32_t* from, std::uint32_t* to, std::uint32_t n,
                                 long long cycles) {
  dyng::test::cycle_count waited(clock64());
  while (waited.read(clock64()) < cycles) {
  }
  __syncthreads();
  for (std::uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
    to[i] = from[i];
  }
}

/// Queues slow_copy_kernel and does not wait for it, also in a build that checks every kernel.
void queue_slow_copy(const dyng::resources& res, const std::uint32_t* from, std::uint32_t* to,
                     std::uint32_t n, long long cycles = a_while) {
  const scoped_device guard(res.device());
  slow_copy_kernel<<<1, 256, 0, native(res)>>>(from, to, n, cycles);
  DYNG_CUDA_TRY(cudaGetLastError());
}

/// Waits until the host writes the flag, and reports what it saw last. Both words lie in host memory.
__global__ void wait_for_host_kernel(const std::uint32_t* flag, std::uint32_t* seen,
                                     long long limit) {
  dyng::test::cycle_count waited(clock64());
  while (framework::load_word_now(flag) == 0 && waited.read(clock64()) < limit) {
  }
  *seen = framework::load_word_now(flag);
}

/// Waits for a word through a view, and reports the last value that it saw. The loop ends after a
/// number of loads and does not read the clock: nothing else in it touches memory, so the compiler
/// could take a plain load out of it.
template <bool checked>
__global__ void wait_through_view_kernel(remote_view<std::uint32_t, checked> words,
                                         std::uint32_t* seen, std::int64_t loads) {
  words.store_now(1, 1U);  // the kernel runs
  std::uint32_t value = 0;
  for (std::int64_t i = 0; i < loads && value == 0; ++i) {
    value = words.load_now(0);
  }
  framework::store_word_now(seen, value);
}

/// The parts of a rendezvous: every part tells the others the number of the round and waits until
/// they have told it theirs. Both go through a view, as in an engine.
struct meet_params {
  /// [i]: the words that part i was told; word j: the last round that part j told it.
  remote_view<std::uint32_t, false> told[framework::max_parts];
  std::uint32_t* met;  ///< the last round that ended
  framework::part_report* report;
  int me;
  int parts;
  std::uint32_t rounds;
  long long limit;  ///< clock cycles of one wait
};

__global__ void meet_kernel(meet_params p) {
  auto grid = cooperative_groups::this_grid();
  for (std::uint32_t round = 1; round <= p.rounds; ++round) {
    grid.sync();
    if (grid.thread_rank() == 0) {
      for (int j = 0; j < p.parts; ++j) {
        if (j != p.me) {
          p.told[j].store_now(p.me, round);
          p.report->add_bytes_to(j, sizeof(round));
        }
      }
      __threadfence_system();
      dyng::test::cycle_count waited(clock64());
      bool all = false;
      while (!all && waited.read(clock64()) < p.limit) {
        all = true;
        for (int j = 0; j < p.parts; ++j) {
          all = all && (j == p.me || p.told[p.me].load_now(j) >= round);
        }
      }
      if (all) {
        framework::store_word_now(p.met, round);
        p.report->add_exchange();
      }
    }
    grid.sync();
    if (framework::load_word_now(p.met) != round) {
      return;  // a part is missing: every thread of the grid sees it here
    }
  }
}

/// Starts the kernels of the first `started` parts of a group and returns the last round of each.
std::vector<std::uint32_t> meet(part_group& group, int started, std::uint32_t rounds,
                                long long limit) {
  const int parts = group.num_parts();
  const std::vector<std::size_t> per_part(static_cast<std::size_t>(parts),
                                          static_cast<std::size_t>(parts));
  auto told = group.make_array<std::uint32_t>("told", part_access::peers_write, per_part);
  auto met = group.make_array<std::uint32_t>("met", part_access::own, per_part);
  for (int part = 0; part < parts; ++part) {
    const cuda_exec exec(group.res(part));
    exec.fill(told.own(part).data(), parts, std::uint32_t{0});
    exec.fill(met.own(part).data(), parts, std::uint32_t{0});
  }
  group.synchronize();
  for (int part = 0; part < started; ++part) {
    meet_params params{};
    for (int other = 0; other < parts; ++other) {
      params.told[other] = told.view<false>(part, other);
    }
    params.met = met.own(part).data();
    params.report = group.report(part);
    params.me = part;
    params.parts = parts;
    params.rounds = rounds;
    params.limit = limit;
    void* args[] = {&params};
    const scoped_device guard(group.device(part));
    DYNG_CUDA_TRY(cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(&meet_kernel),
                                              dim3(static_cast<unsigned int>(group.blocks(part))),
                                              dim3(framework::part_block_size), args, 0,
                                              native(group.res(part))));
  }
  std::vector<std::uint32_t> out;
  for (int part = 0; part < parts; ++part) {
    out.push_back(dyng::to_vector(group.res(part), met.own(part)).front());
  }
  return out;
}

/// The device as the place of the arrays and of the accesses (host_place's twin).
class device_place {
 public:
  template <typename value_t>
  value_t* put(const std::vector<value_t>& values) {
    auto copy = std::make_shared<dyng::buffer<value_t>>(res_, values.size());
    exec_.upload(copy->data(), values.data(), static_cast<std::int64_t>(values.size()));
    value_t* const data = copy->data();
    copies_.push_back(std::move(copy));
    return data;
  }
  template <typename value_t>
  std::vector<value_t> get(const value_t* data, std::size_t n) {
    std::vector<value_t> host(n);
    exec_.download(host.data(), data, static_cast<std::int64_t>(n));
    return host;
  }
  template <typename functor_t>
  void run(std::size_t n, functor_t f) {
    exec_.for_each(static_cast<std::int64_t>(n), f);
  }

 private:
  dyng::resources res_ = dyng::resources::cuda();
  cuda_exec exec_{res_};
  std::vector<std::shared_ptr<void>> copies_;
};

// ------------------------------------------------------------------------------------------------
// The accessor in kernels
// ------------------------------------------------------------------------------------------------

template <typename value_t>
class PartAccessModel : public ::testing::Test {};
TYPED_TEST_SUITE(PartAccessModel, dyng::test::entry_types, dyng::test::entry_type_name);

TYPED_TEST(PartAccessModel, RandomAccessesEqualTheModel) {
  DYNG_NEED_CARDS(1);
  dyng::test::expect_random_accesses_equal_the_model<TypeParam, device_place>(
      dyng::test::test_seeds(1310, 10));
}

/// Every part reads the arrays of every other part, or writes into them, with and without checks.
void expect_parts_reach_each_other(const placements& all) {
  constexpr std::uint32_t n = 1000;
  for (const std::vector<int>& devices : all) {
    SCOPED_TRACE(placement_name(devices));
    auto group = make_group(devices);
    const int parts = group.num_parts();
    auto labels =
        group.make_array<std::uint32_t>("labels", part_access::peers_read, same_size(devices, n));
    auto inbox =
        group.make_array<std::uint32_t>("inbox", part_access::peers_write, same_size(devices, n));
    auto out = group.make_array<std::uint32_t>("out", part_access::own, same_size(devices, n));
    for (int part = 0; part < parts; ++part) {
      cuda_exec(group.res(part)).for_each(n, count_from{labels.own(part).data(), 5000U * part});
    }
    group.synchronize();
    std::vector<std::uint32_t> expected(n);
    for (int reader = 0; reader < parts; ++reader) {
      const cuda_exec exec(group.res(reader));
      for (int owner = 0; owner < parts; ++owner) {
        SCOPED_TRACE(std::to_string(reader) + " to " + std::to_string(owner));
        for (std::uint32_t i = 0; i < n; ++i) expected[i] = 5000U * owner + i;
        exec.for_each(n, load_all<remote_view<std::uint32_t, false>>{
                             labels.view<false>(reader, owner), out.own(reader).data()});
        EXPECT_EQ(dyng::to_vector(group.res(reader), out.own(reader)), expected);
        exec.fill(out.own(reader).data(), n, 0U);
        exec.for_each(n, load_all<remote_view<std::uint32_t, true>>{
                             labels.view<true>(reader, owner), out.own(reader).data()});
        EXPECT_EQ(dyng::to_vector(group.res(reader), out.own(reader)), expected);

        const std::uint32_t base = 70000U * (reader + 1U) + 5000U * owner;
        for (std::uint32_t i = 0; i < n; ++i) expected[i] = base + i;
        exec.for_each(
            n, store_all<remote_view<std::uint32_t, true>>{inbox.view<true>(reader, owner), base});
        group.synchronize();
        EXPECT_EQ(dyng::to_vector(group.res(owner), inbox.own(owner)), expected);
        for (std::uint32_t& value : expected) ++value;
        exec.for_each(n, store_all<remote_view<std::uint32_t, false>>{
                             inbox.view<false>(reader, owner), base + 1});
        group.synchronize();
        EXPECT_EQ(dyng::to_vector(group.res(owner), inbox.own(owner)), expected);
      }
    }
    EXPECT_TRUE(group.violations().empty());
  }
}

TEST(PartsOnCards, ReachTheDeclaredArraysOnOneCard) {
  DYNG_NEED_CARDS(1);
  expect_parts_reach_each_other(one_card_placements());
}

TEST(PartsOnTwoCards, ReachTheDeclaredArraysOnTheOtherCard) {
  DYNG_NEED_CARDS(2);
  expect_parts_reach_each_other(two_card_placements());
}

/// One violation of each kind from the kernels of part 1, and one from part 0.
void expect_violations_are_named(const std::vector<int>& devices) {
  constexpr std::int64_t n = 300;
  auto group = make_group(devices);
  auto words = group.make_array<std::uint32_t>("words", part_access::own, same_size(devices, n));
  auto labels = group.make_array<std::uint32_t>("labels", part_access::peers_read, {n, n});
  auto out = group.make_array<std::uint32_t>("out", part_access::own, {n + 1, n + 1});
  for (int part = 0; part < 2; ++part) {
    cuda_exec(group.res(part)).for_each(n, count_from{words.own(part).data(), 9});
  }
  group.synchronize();
  using checked = remote_view<std::uint32_t, true>;
  const std::vector<std::uint32_t> nothing(n, 0xA5A5A5A5U);

  // The words of part 0 are real, and on another card the memory is closed: the kernel ends well
  // only because the view does not touch it.
  const cuda_exec exec(group.res(1));
  exec.for_each(n, load_all<checked>{words.view<true>(1, 0), out.own(1).data()});
  auto violations = group.violations();
  ASSERT_EQ(violations.size(), 1U);
  EXPECT_EQ(violations[0].what, kind::not_declared);
  EXPECT_EQ(violations[0].array, "words");
  EXPECT_EQ(violations[0].reader, 1);
  EXPECT_EQ(violations[0].owner, 0);
  EXPECT_GE(violations[0].index, 0);
  EXPECT_LT(violations[0].index, n);
  EXPECT_EQ(violations[0].count, n);
  auto loaded = dyng::to_vector(group.res(1), out.own(1));
  loaded.resize(n);
  EXPECT_EQ(loaded, nothing);

  group.reset_reports();
  exec.for_each(n, store_all<checked>{words.view<true>(1, 0), 0});
  ASSERT_EQ(group.violations().size(), 1U);
  EXPECT_EQ(group.violations()[0].what, kind::not_declared);
  EXPECT_EQ(dyng::to_vector(group.res(0), words.own(0)).front(), 9U) << "nothing was stored";

  group.reset_reports();
  exec.for_each(n, load_all<checked>{labels.view<true>(1, 0), out.own(1).data()});
  violations = group.violations();
  ASSERT_EQ(violations.size(), 1U);
  EXPECT_EQ(violations[0].what, kind::poisoned);
  EXPECT_EQ(violations[0].array, "labels");
  EXPECT_EQ(violations[0].count, n);

  group.reset_reports();
  cuda_exec(group.res(0)).for_each(n, count_from{labels.own(0).data(), 1});
  group.synchronize();
  exec.for_each(n + 1, load_all<checked>{labels.view<true>(1, 0), out.own(1).data()});
  violations = group.violations();
  ASSERT_EQ(violations.size(), 1U);
  EXPECT_EQ(violations[0].what, kind::out_of_range);
  EXPECT_EQ(violations[0].index, n);
  EXPECT_EQ(violations[0].count, 1);

  // The copy of part 1 was never sent. Part 0 has a violation of its own.
  group.reset_reports();
  exec.for_each(1, load_all<framework::ghost_view<std::uint32_t, true>>{labels.ghost<true>(1),
                                                                        out.own(1).data()});
  cuda_exec(group.res(0)).for_each(1, load_all<checked>{words.view<true>(0, 1), out.own(0).data()});
  violations = group.violations();
  ASSERT_EQ(violations.size(), 2U);
  EXPECT_EQ(violations[0].reader, 0);
  EXPECT_EQ(violations[0].owner, 1);
  EXPECT_EQ(violations[0].what, kind::not_declared);
  EXPECT_EQ(violations[1].reader, 1);
  EXPECT_EQ(violations[1].owner, 1);
  EXPECT_EQ(violations[1].what, kind::poisoned);
  EXPECT_EQ(violations[1].array, "labels");
}

TEST(PartsOnCards, ViolationsAreNamedOnOneCard) {
  DYNG_NEED_CARDS(1);
  expect_violations_are_named({0, 0});
}

TEST(PartsOnTwoCards, ViolationsAreNamedAndClosedMemoryIsNotTouched) {
  DYNG_NEED_CARDS(2);
  expect_violations_are_named({0, 1});
}

// ------------------------------------------------------------------------------------------------
// Streams, blocks, memory
// ------------------------------------------------------------------------------------------------

void expect_streams_and_memory_per_part(const placements& all) {
  int current = -1;
  ASSERT_EQ(cudaGetDevice(&current), cudaSuccess);
  for (const std::vector<int>& devices : all) {
    SCOPED_TRACE(placement_name(devices));
    auto group = make_group(devices);
    ASSERT_EQ(group.num_parts(), static_cast<int>(devices.size()));
    for (int part = 0; part < group.num_parts(); ++part) {
      const int device = devices[static_cast<std::size_t>(part)];
      const dyng::resources& res = group.res(part);
      EXPECT_EQ(group.device(part), device);
      EXPECT_EQ(res.device(), device);
      const auto on_card = std::count(devices.begin(), devices.end(), device);
      EXPECT_EQ(group.blocks(part),
                dyng::detail::query_cuda_device(device).multiprocessor_count / on_card);
      EXPECT_FALSE(res.stream().is_per_thread_default());
      unsigned int flags = 0;
      EXPECT_EQ(cudaStreamGetFlags(native(res), &flags), cudaSuccess);
      EXPECT_EQ(flags & cudaStreamNonBlocking, static_cast<unsigned int>(cudaStreamNonBlocking));
      for (int other = 0; other < part; ++other) {
        EXPECT_NE(res.stream(), group.res(other).stream());
        EXPECT_NE(res.memory(), group.res(other).memory());
      }
      dyng::buffer<int> scratch(res, 100);
      auto words = group.make_array<int>("words", part_access::peers_read, same_size(devices, 100));
      for (const int* const p : {scratch.data(), words.own(part).data()}) {
        cudaPointerAttributes where{};
        EXPECT_EQ(cudaPointerGetAttributes(&where, p), cudaSuccess);
        EXPECT_EQ(where.type, cudaMemoryTypeDevice);
        EXPECT_EQ(where.device, device);
      }
      EXPECT_EQ(words.own(part).device(), device);
      EXPECT_EQ(words.own(part).space(), dyng::memory_space::device);
    }
  }
  int after = -1;
  ASSERT_EQ(cudaGetDevice(&after), cudaSuccess);
  EXPECT_EQ(after, current) << "the caller's device changed";
}

TEST(PartsOnCards, HaveAStreamAndMemoryOfTheirOwn) {
  DYNG_NEED_CARDS(1);
  expect_streams_and_memory_per_part(one_card_placements());
}

TEST(PartsOnTwoCards, HaveAStreamAndMemoryOfTheirOwn) {
  DYNG_NEED_CARDS(2);
  expect_streams_and_memory_per_part(two_card_placements());
}

TEST(PartsOnCards, RefuseADeviceThatDoesNotExist) {
  DYNG_NEED_CARDS(1);
  const int count = dyng::detail::cuda_device_count();
  const dyng::resources cuda = dyng::resources::cuda();
  EXPECT_THROW(part_group(cuda, {0, count}), dyng::invalid_argument_error);
  EXPECT_THROW(part_group(cuda, {-1}), dyng::invalid_argument_error);
  EXPECT_THROW(part_group(cuda, {}), dyng::invalid_argument_error);
  EXPECT_THROW(part_group(cuda, std::vector<int>(9, 0)), dyng::invalid_argument_error);
}

void expect_poison_fills_every_allocation(const std::vector<int>& devices) {
  constexpr std::size_t n = 1013;
  for (const auto& [poison, byte] :
       {std::pair{part_poison::pattern, 0xA5}, std::pair{part_poison::zero, 0}}) {
    SCOPED_TRACE(byte);
    auto group = make_group(devices, poison);
    const std::vector<unsigned char> filled(n, static_cast<unsigned char>(byte));
    for (int part = 0; part < group.num_parts(); ++part) {
      const dyng::resources& res = group.res(part);
      const cuda_exec exec(res);
      for (int round = 0; round < 3; ++round) {  // memory that is reused is filled again
        dyng::buffer<unsigned char> scratch(res, n);
        EXPECT_EQ(dyng::to_vector(res, scratch.view()), filled);
        exec.fill(scratch.data(), static_cast<std::int64_t>(n), static_cast<unsigned char>(0x77));
      }
      dyng::memory_resource_ref memory = res.memory();
      auto* const sync = static_cast<unsigned char*>(memory.allocate_sync(n, 8));
      EXPECT_EQ(dyng::to_vector(res, dyng::array_view<unsigned char>(
                                         sync, n, dyng::memory_space::device, res.device())),
                filled);
      memory.deallocate_sync(sync, n, 8);
    }
    for (const part_access access :
         {part_access::own, part_access::peers_read, part_access::peers_write}) {
      for (int round = 0; round < 2; ++round) {
        auto bytes = group.make_array<unsigned char>("bytes", access, same_size(devices, n));
        for (int part = 0; part < group.num_parts(); ++part) {
          EXPECT_EQ(dyng::to_vector(group.res(part), bytes.own(part)), filled);
          cuda_exec(group.res(part))
              .fill(bytes.own(part).data(), static_cast<std::int64_t>(n),
                    static_cast<unsigned char>(0x77));
        }
      }
    }
  }
}

TEST(PartsOnCards, PoisonFillsEveryAllocation) {
  DYNG_NEED_CARDS(1);
  expect_poison_fills_every_allocation({0, 0});
}

TEST(PartsOnTwoCards, PoisonFillsEveryAllocation) {
  DYNG_NEED_CARDS(2);
  expect_poison_fills_every_allocation({0, 1});
}

/// The fill of a new array is ordered on its owner's stream. That stream is busy here, and another
/// part writes into the array as soon as it exists.
void expect_no_poison_after_make_array(const std::vector<int>& devices) {
  constexpr std::uint32_t n = 1 << 16;
  auto group = make_group(devices);
  dyng::buffer<std::uint32_t> from(group.res(0), n);
  dyng::buffer<std::uint32_t> to(group.res(0), n);
  queue_slow_copy(group.res(0), from.data(), to.data(), n);
  auto inbox =
      group.make_array<std::uint32_t>("inbox", part_access::peers_write, same_size(devices, n));
  cuda_exec(group.res(1))
      .for_each(n, store_all<remote_view<std::uint32_t, false>>{inbox.view<false>(1, 0), 3});
  group.synchronize();
  std::vector<std::uint32_t> expected(n);
  for (std::uint32_t i = 0; i < n; ++i) expected[i] = 3 + i;
  EXPECT_EQ(dyng::to_vector(group.res(0), inbox.own(0)), expected);
}

TEST(PartsOnCards, NoPoisonComesAfterMakeArray) {
  DYNG_NEED_CARDS(1);
  expect_no_poison_after_make_array({0, 0});
}

TEST(PartsOnTwoCards, NoPoisonComesAfterMakeArray) {
  DYNG_NEED_CARDS(2);
  expect_no_poison_after_make_array({0, 1});
}

/// An array ends while a kernel of another part still reads it, and its memory is used again.
void expect_arrays_end_after_their_readers(const std::vector<int>& devices) {
  constexpr std::uint32_t n = 1 << 16;
  auto group = make_group(devices);
  dyng::buffer<std::uint32_t> seen(group.res(1), n);
  const std::uint32_t* first = nullptr;
  {
    auto labels =
        group.make_array<std::uint32_t>("labels", part_access::peers_read, same_size(devices, n));
    cuda_exec(group.res(0)).for_each(n, count_from{labels.own(0).data(), 11});
    group.synchronize();
    first = labels.own(0).data();
    queue_slow_copy(group.res(1), first, seen.data(), n);
  }
  auto again =
      group.make_array<std::uint32_t>("again", part_access::peers_read, same_size(devices, n));
  EXPECT_EQ(again.own(0).data(), first) << "the pool gave other memory: the test shows nothing";
  std::vector<std::uint32_t> expected(n);
  for (std::uint32_t i = 0; i < n; ++i) expected[i] = 11 + i;
  EXPECT_EQ(dyng::to_vector(group.res(1), seen.view()), expected);
}

TEST(PartsOnCards, AnArrayEndsAfterItsReaders) {
  DYNG_NEED_CARDS(1);
  expect_arrays_end_after_their_readers({0, 0});
}

TEST(PartsOnTwoCards, AnArrayEndsAfterItsReaders) {
  DYNG_NEED_CARDS(2);
  expect_arrays_end_after_their_readers({0, 1});
}

/// A kernel of part 1 runs until the host lets it go. Meanwhile the host makes and ends arrays that
/// need not wait for it: `own` arrays, and one that part 1 has no piece of. If one of them waited, the
/// kernel would run into its limit and never see the flag.
void expect_arrays_do_not_wait_for_strangers(const std::vector<int>& devices) {
  constexpr std::size_t n = 1 << 16;
  constexpr long long limit = 6'000'000'000;  // about 3.5 s
  auto group = make_group(devices);
  std::uint32_t* words = nullptr;  // the flag, and what the kernel saw
  DYNG_CUDA_TRY(cudaHostAlloc(&words, 2 * sizeof(std::uint32_t), cudaHostAllocPortable));
  words[0] = 0;
  words[1] = 0;
  {
    const scoped_device guard(group.device(1));
    wait_for_host_kernel<<<1, 1, 0, native(group.res(1))>>>(words, words + 1, limit);
    DYNG_CUDA_TRY(cudaGetLastError());
  }
  {
    auto scratch =
        group.make_array<std::uint32_t>("scratch", part_access::own, same_size(devices, n));
    scratch = group.make_array<std::uint32_t>("again", part_access::own, same_size(devices, n));
  }
  auto inbox = group.make_array<std::uint32_t>("inbox", part_access::peers_write, {n, 0});
  framework::store_word_now(words, 1U);
  group.synchronize();
  EXPECT_EQ(framework::load_word_now(words + 1), 1U) << "the host waited for the kernel of part 1";
  DYNG_CUDA_TRY(cudaFreeHost(words));
}

TEST(PartsOnCards, ArraysDoNotWaitForStrangers) {
  DYNG_NEED_CARDS(1);
  expect_arrays_do_not_wait_for_strangers({0, 0});
}

TEST(PartsOnTwoCards, ArraysDoNotWaitForStrangers) {
  DYNG_NEED_CARDS(2);
  expect_arrays_do_not_wait_for_strangers({0, 1});
}

/// Three blocks of this size, one in each pool, are far more than what the pools hold for the small
/// arrays of a group: the driver gives a pool 32 MB at a time.
constexpr std::size_t large_block = std::size_t{100} << 20;
constexpr std::size_t small_arrays = std::size_t{150} << 20;

/// Makes and ends arrays in the three pools of card 0: of part 0, of part 1 and the shared one.
void use_all_pools(part_group& group, std::size_t bytes) {
  for (const int part : {0, 1}) {
    const dyng::buffer<unsigned char> scratch(group.res(part), bytes);
  }
  auto inbox = group.make_array<unsigned char>("inbox", part_access::peers_write, {bytes, 0});
}

TEST(PartsOnCards, FreedMemoryStaysInItsPoolUntilItIsTrimmed) {
  DYNG_NEED_CARDS(1);
  auto group = make_group({0, 0}, part_poison::off);
  EXPECT_LT(group.held_bytes(0), small_arrays);
  use_all_pools(group, large_block);
  EXPECT_GE(group.held_bytes(0), 3 * large_block) << "no pool uses the memory of another one";
  auto kept = group.make_array<std::uint32_t>("kept", part_access::peers_read, {1000, 1000});
  cuda_exec(group.res(0)).for_each(1000, count_from{kept.own(0).data(), 7});
  group.trim_memory();
  EXPECT_LT(group.held_bytes(0), small_arrays);
  EXPECT_EQ(dyng::to_vector(group.res(0), kept.own(0)).back(), 1006U) << "memory in use stays";
  EXPECT_THROW((void)group.held_bytes(1), dyng::invalid_argument_error) << "no part is on card 1";
}

// The driver refuses this size on every card. The pools must have given back what they do not use
// before the call gives up. (The suite whose failed CUDA calls ci/gpu_local.sh does not count.)
TEST(CudaApiErrors, AnArrayThatDoesNotFitTrimsAllPoolsFirst) {
  DYNG_NEED_CARDS(1);
  constexpr std::size_t too_much = std::size_t{1} << 40;
  auto group = make_group({0, 0});
  for (const part_access access : {part_access::own, part_access::peers_write}) {
    SCOPED_TRACE(static_cast<int>(access));
    use_all_pools(group, large_block);
    ASSERT_GE(group.held_bytes(0), 3 * large_block);
    EXPECT_THROW((void)group.make_array<unsigned char>("huge", access, {too_much, 0}),
                 dyng::out_of_memory_error);
    EXPECT_LT(group.held_bytes(0), small_arrays);
  }
  use_all_pools(group, 1000);  // the group goes on
}

// ------------------------------------------------------------------------------------------------
// Exceptions, and the end of a host thread (ADR 0133)
// ------------------------------------------------------------------------------------------------

/// Whether nothing is under way on the stream of a part.
bool is_idle(const part_group& group, int part) {
  const scoped_device guard(group.device(part));
  return cudaStreamQuery(native(group.res(part))) == cudaSuccess;
}

/// An exception leaves the scope of a guard while a kernel of every part runs. One of them takes much
/// longer than the others, each in turn: a guard that forgets this part is noticed, whichever it is.
void expect_an_exception_waits_for_all_parts(const std::vector<int>& devices) {
  constexpr std::uint32_t n = 1000;
  SCOPED_TRACE("parts on " + placement_name(devices));
  auto group = make_group(devices);
  auto from = group.make_array<std::uint32_t>("from", part_access::own, same_size(devices, n));
  auto to = group.make_array<std::uint32_t>("to", part_access::own, same_size(devices, n));
  for (int longest = 0; longest < group.num_parts(); ++longest) {
    SCOPED_TRACE("the longest kernel is that of part " + std::to_string(longest));
    try {
      const framework::drain_parts_on_exception drain(group);
      for (int part = 0; part < group.num_parts(); ++part) {
        queue_slow_copy(group.res(part), from.own(part).data(), to.own(part).data(), n,
                        part == longest ? a_while : a_while / 20);
      }
      throw std::runtime_error("of the test");
    } catch (const std::runtime_error&) {
      for (int part = 0; part < group.num_parts(); ++part) {
        EXPECT_TRUE(is_idle(group, part)) << "a kernel of part " << part << " is under way";
      }
    }
    group.synchronize();
  }
}

TEST(PartsOnCards, AnExceptionWaitsForAllParts) {
  DYNG_NEED_CARDS(1);
  expect_an_exception_waits_for_all_parts({0, 0, 0});
}

TEST(PartsOnTwoCards, AnExceptionWaitsForAllParts) {
  DYNG_NEED_CARDS(2);
  expect_an_exception_waits_for_all_parts({0, 1, 0});
  expect_an_exception_waits_for_all_parts({1, 0});
}

// The piece on one card is filled behind a kernel, and the one on the other card is more than the
// driver gives. (On one card the group waits before it tries once more, so nothing is left to see.)
TEST(CudaApiErrors, AnArrayThatFailsHasWaitedForItsFirstPieces) {
  DYNG_NEED_CARDS(2);
  constexpr std::uint32_t n = 1 << 16;
  constexpr std::size_t too_much = std::size_t{1} << 40;
  auto group = make_group({0, 1});
  dyng::buffer<std::uint32_t> from(group.res(0), n);
  dyng::buffer<std::uint32_t> to(group.res(0), n);
  queue_slow_copy(group.res(0), from.data(), to.data(), n);
  EXPECT_THROW(
      (void)group.make_array<unsigned char>("huge", part_access::peers_write, {n, too_much}),
      dyng::out_of_memory_error);
  EXPECT_TRUE(is_idle(group, 0)) << "the first piece is under way";
}

/// A host thread takes memory on its default stream, starts a kernel on the stream of every part and
/// ends. The kernels run until the host lets them go, which it does when the thread has ended. If the
/// thread waited for a part, that kernel would run into its limit and never see the flag.
void expect_a_thread_ends_beside_its_parts(const std::vector<int>& devices) {
  constexpr std::size_t bytes = 1000;
  constexpr long long limit = 6'000'000'000;  // about 3.5 s
  auto group = make_group(devices);
  std::uint32_t* words = nullptr;  // the flag, and what the kernel of each part saw
  DYNG_CUDA_TRY(
      cudaHostAlloc(&words, (1 + devices.size()) * sizeof(std::uint32_t), cudaHostAllocPortable));
  std::fill_n(words, 1 + devices.size(), 0U);
  dyng::test::run_in_a_thread("a thread that used parts", [&] {
    for (int part = 0; part < group.num_parts(); ++part) {
      dyng::memory_resource_ref memory = group.res(part).memory();
      memory.deallocate_sync(memory.allocate_sync(bytes, 8), bytes, 8);
      const scoped_device guard(group.device(part));
      wait_for_host_kernel<<<1, 1, 0, native(group.res(part))>>>(words, words + 1 + part, limit);
      DYNG_CUDA_TRY(cudaGetLastError());
    }
  });
  framework::store_word_now(words, 1U);
  group.synchronize();
  for (int part = 0; part < group.num_parts(); ++part) {
    EXPECT_EQ(framework::load_word_now(words + 1 + part), 1U)
        << "the thread waited for the kernel of part " << part;
  }
  DYNG_CUDA_TRY(cudaFreeHost(words));
}

TEST(PartsOnCards, AThreadEndsWhileItsPartsWork) {
  DYNG_NEED_CARDS(1);
  expect_a_thread_ends_beside_its_parts({0, 0});
}

TEST(PartsOnTwoCards, AThreadEndsWhileItsPartsWork) {
  DYNG_NEED_CARDS(2);
  expect_a_thread_ends_beside_its_parts({0, 1});
}

/// The workspace of a part is new memory again after poison_scratch(), as in parts_test.cpp.
TEST(PartsOnCards, PoisonScratchReachesTheWorkspaces) {
  DYNG_NEED_CARDS(1);
  constexpr std::size_t n = 1000;
  auto group = make_group({0, 0});
  const std::vector<std::uint32_t> filled(n, 0xA5A5A5A5U);
  for (int run = 0; run < 3; ++run) {
    for (int part = 0; part < 2; ++part) {
      const dyng::resources& res = group.res(part);
      auto lease = dyng::detail::resources_access::workspaces(res).acquire<kept_copies>(res);
      std::uint32_t* const values = lease->values.reserve(res, n);
      EXPECT_EQ(dyng::to_vector(res, dyng::array_view<std::uint32_t>(
                                         values, n, dyng::memory_space::device, res.device())),
                filled)
          << "part " << part << ", run " << run;
      cuda_exec(res).for_each(static_cast<std::int64_t>(n), count_from{values, 1});
    }
    group.poison_scratch();
  }
}

/// A kernel waits for a word that the host writes only when the kernel has said that it runs. A load
/// that the compiler took out of the loop would have read the word before, and the kernel would end
/// with the old value. The words lie in host memory, where a load takes about a microsecond.
template <bool checked>
void expect_a_waiting_kernel_sees_the_word() {
  constexpr std::int64_t loads = 20'000'000;
  auto group = make_group({0});
  std::uint32_t* words = nullptr;  // [0]: what the kernel waits for, [1]: it runs, [2]: what it saw
  DYNG_CUDA_TRY(cudaHostAlloc(&words, 3 * sizeof(std::uint32_t), 0));
  std::fill_n(words, 3, 0U);
  framework::checked_entries<std::uint32_t> entries;
  entries.data = words;
  entries.size = 2;
  entries.report = group.report(0);
  const remote_view<std::uint32_t, checked> view = [&] {
    if constexpr (checked) {
      return remote_view<std::uint32_t, true>(entries, true, true);
    } else {
      return remote_view<std::uint32_t, false>(words);
    }
  }();
  {
    const scoped_device guard(group.device(0));
    wait_through_view_kernel<checked><<<1, 1, 0, native(group.res(0))>>>(view, words + 2, loads);
    DYNG_CUDA_TRY(cudaGetLastError());
  }
  const auto start = std::chrono::steady_clock::now();
  while (framework::load_word_now(words + 1) == 0 &&
         std::chrono::steady_clock::now() - start < std::chrono::seconds(20)) {
    std::this_thread::yield();
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(20));  // the kernel is in its loop by now
  framework::store_word_now(words, 7U);
  group.synchronize();
  EXPECT_EQ(framework::load_word_now(words + 1), 1U) << "the kernel did not start in 20 s";
  EXPECT_EQ(framework::load_word_now(words + 2), 7U) << "the kernel never read the word again";
  EXPECT_TRUE(group.violations().empty());
  DYNG_CUDA_TRY(cudaFreeHost(words));
}

TEST(PartsOnCards, AWaitingKernelSeesTheWordOfTheHost) {
  DYNG_NEED_CARDS(1);
  expect_a_waiting_kernel_sees_the_word<false>();
  expect_a_waiting_kernel_sees_the_word<true>();
}

TEST(PartsOnCards, KernelsCountPerPart) {
  DYNG_NEED_CARDS(1);
  constexpr std::int64_t n = 5000;
  auto group = make_group({0, 0, 0});
  for (int part = 0; part < 3; ++part) {
    cuda_exec(group.res(part)).for_each(n * (part + 1), count_work{group.report(part), 2 - part});
  }
  const auto counters = group.counters();
  ASSERT_EQ(counters.size(), 3U);
  for (int part = 0; part < 3; ++part) {
    SCOPED_TRACE(part);
    const std::int64_t threads = n * (part + 1);
    const auto& seen = counters[static_cast<std::size_t>(part)];
    EXPECT_EQ(seen.exchanges, 1);
    EXPECT_EQ(seen.entries_read, threads * (threads - 1) / 2);
    std::array<std::int64_t, framework::max_parts> bytes{};
    bytes[static_cast<std::size_t>(2 - part)] = 8 * threads;
    EXPECT_EQ(seen.bytes_to, bytes);
  }
  EXPECT_TRUE(group.violations().empty());
  group.reset_reports();
  EXPECT_EQ(group.counters()[2].entries_read, 0);
}

// ------------------------------------------------------------------------------------------------
// Persistent kernels that wait for each other
// ------------------------------------------------------------------------------------------------

/// About 7 s, far more than the parts need to start.
constexpr long long patience = 12'000'000'000;

void expect_parts_meet(const placements& all) {
  constexpr std::uint32_t rounds = 200;
  for (const std::vector<int>& devices : all) {
    SCOPED_TRACE(placement_name(devices));
    auto group = make_group(devices);
    const int parts = group.num_parts();
    EXPECT_EQ(meet(group, parts, rounds, patience),
              std::vector<std::uint32_t>(devices.size(), rounds));
    const auto counters = group.counters();
    for (int part = 0; part < parts; ++part) {
      std::array<std::int64_t, framework::max_parts> bytes{};
      for (int other = 0; other < parts; ++other) {
        bytes[static_cast<std::size_t>(other)] = other == part ? 0 : 4 * rounds;
      }
      EXPECT_EQ(counters[static_cast<std::size_t>(part)].exchanges, rounds);
      EXPECT_EQ(counters[static_cast<std::size_t>(part)].bytes_to, bytes);
    }
  }
}

TEST(PartsOnCards, KernelsOfAllPartsRunAtTheSameTimeOnOneCard) {
  DYNG_NEED_CARDS(1);
  expect_parts_meet(one_card_placements());
}

TEST(PartsOnTwoCards, KernelsOfAllPartsRunAtTheSameTime) {
  DYNG_NEED_CARDS(2);
  expect_parts_meet(two_card_placements());
}

// The meeting is no accident: without one of the parts no round ends, and the others say so.
TEST(PartsOnCards, WithoutOnePartNoRoundEnds) {
  DYNG_NEED_CARDS(1);
  auto group = make_group({0, 0, 0});
  EXPECT_EQ(meet(group, 2, 5, 50'000'000), (std::vector<std::uint32_t>{0, 0, 0}));
  for (const auto& counters : group.counters()) {
    EXPECT_EQ(counters.exchanges, 0);
  }
  group.reset_reports();
  EXPECT_EQ(meet(group, 3, 5, patience), (std::vector<std::uint32_t>{5, 5, 5}))
      << "the group still works";
}

}  // namespace
