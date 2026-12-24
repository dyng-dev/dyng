// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file parts_test.cpp
 * @brief The parts of a run (framework/parts.hpp) without a GPU: which placements are refused and
 *        how the cards are shared out, on which cards the tests can put parts, the memory and the
 *        poison of the parts, what a view allows, the report and the counters; and the accessor
 *        (framework/part_access.cuh) against a host model. parts_cuda_test.cu runs the same accesses
 *        in kernels.
 *
 * The CTests `parts.mutation.access_<name>` build this file with one planted error in the accessor
 * each and run its `PartAccess*` suites; they pass when a test there fails.
 */
#include "framework/parts.hpp"

#include "core/resources_access.hpp"
#include "framework/parts_support.hpp"
#include "framework/scratch_buffer.hpp"
#include "framework/workspace.hpp"
#include "support/gtest_helpers.hpp"
#include "support/test_seeds.hpp"

#include <dyng/core/buffer.hpp>
#include <dyng/core/error.hpp>
#include <dyng/core/memory.hpp>
#include <dyng/core/resources.hpp>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

namespace framework = dyng::detail::framework;
using dyng::detail::cuda_device_properties;
using dyng::test::bytes_of;
using framework::part_access;
using framework::part_group;
using framework::part_options;
using framework::part_poison;
using kind = framework::part_violation_kind;

// A release pays nothing for the views.
static_assert(sizeof(framework::remote_view<std::uint32_t, false>) == sizeof(std::uint32_t*));
static_assert(sizeof(framework::remote_view<std::uint64_t, false>) == sizeof(std::uint64_t*));
static_assert(sizeof(framework::ghost_view<std::uint64_t, false>) == sizeof(std::uint64_t*));
static_assert(std::is_trivially_copyable_v<framework::remote_view<std::uint64_t, false>>);
static_assert(std::is_trivially_copyable_v<framework::remote_view<std::uint64_t, true>>);

// The compiler sees padding between integers. With a float member it cannot tell, and the type says it
// itself (vertex_label in parts_support.hpp); a type that says nothing is refused.
struct padded_entry {
  std::uint32_t id;
  std::uint64_t value;
};
struct silent_entry {
  std::uint32_t id;
  float value;
};
static_assert(framework::entry_without_padding<double>::value);
static_assert(framework::entry_without_padding<dyng::test::word_pair>::value);
static_assert(framework::entry_without_padding<dyng::test::vertex_label>::value);
static_assert(!framework::entry_without_padding<padded_entry>::value);
static_assert(!framework::entry_without_padding<silent_entry>::value);

// ------------------------------------------------------------------------------------------------
// The accessor
// ------------------------------------------------------------------------------------------------

template <typename value_t>
class PartAccessModel : public ::testing::Test {};
TYPED_TEST_SUITE(PartAccessModel, dyng::test::entry_types, dyng::test::entry_type_name);

TYPED_TEST(PartAccessModel, RandomAccessesEqualTheModel) {
  dyng::test::expect_random_accesses_equal_the_model<TypeParam, dyng::test::host_place>(
      dyng::test::test_seeds(1310, 20));
}

/// Ten entries with two more on each side, all written; the view shows the ten.
struct guarded_words {
  std::vector<std::uint32_t> data;
  framework::part_report report{};

  guarded_words() {
    for (std::uint32_t i = 0; i < 14; ++i) data.push_back(100 + i);
  }
  framework::checked_entries<std::uint32_t> entries() {
    framework::checked_entries<std::uint32_t> out;
    out.data = data.data() + 2;
    out.size = 10;
    out.report = &report;
    out.array = 4;
    out.owner = 1;
    return out;
  }
};

constexpr std::uint32_t pattern_word = 0xA5A5A5A5U;

TEST(PartAccess, AnUndeclaredLoadReturnsThePatternAndIsReported) {
  guarded_words words;
  const framework::remote_view<std::uint32_t, true> view(words.entries(), false, true);
  EXPECT_EQ(view.load(3), pattern_word);
  EXPECT_EQ(words.report.violations, 1U);
  EXPECT_EQ(words.report.what, kind::not_declared);
  EXPECT_EQ(words.report.array, 4);
  EXPECT_EQ(words.report.owner, 1);
  EXPECT_EQ(words.report.index, 3);
  view.store(3, 7);  // declared
  EXPECT_EQ(words.data[5], 7U);
  EXPECT_EQ(words.report.violations, 1U);
}

TEST(PartAccess, AnUndeclaredStoreWritesNothingAndIsReported) {
  guarded_words words;
  const framework::remote_view<std::uint32_t, true> view(words.entries(), true, false);
  view.store(4, 7);
  EXPECT_EQ(words.data, guarded_words().data);
  EXPECT_EQ(words.report.violations, 1U);
  EXPECT_EQ(words.report.what, kind::not_declared);
  EXPECT_EQ(words.report.index, 4);
  EXPECT_EQ(view.load(4), 106U);  // declared
  EXPECT_EQ(words.report.violations, 1U);
}

TEST(PartAccess, TheRangeIsTheArrayOfThePart) {
  for (const std::int64_t index : {std::int64_t{-1}, std::int64_t{10}, std::int64_t{11}}) {
    SCOPED_TRACE(index);
    guarded_words words;
    const framework::remote_view<std::uint32_t, true> view(words.entries(), true, true);
    EXPECT_EQ(view.load(0), 102U);
    EXPECT_EQ(view.load(9), 111U);
    EXPECT_EQ(words.report.violations, 0U);
    EXPECT_EQ(view.load(index), pattern_word);
    view.store(index, 7);
    EXPECT_EQ(words.data, guarded_words().data);
    EXPECT_EQ(words.report.violations, 2U);
    EXPECT_EQ(words.report.what, kind::out_of_range);
    EXPECT_EQ(words.report.index, index);
  }
}

TEST(PartAccess, AGhostThatNobodySentIsFound) {
  guarded_words words;
  words.data[2 + 6] = pattern_word;
  const framework::ghost_view<std::uint32_t, true> view(words.entries());
  EXPECT_EQ(view.load(5), 107U);
  EXPECT_EQ(words.report.violations, 0U);
  EXPECT_EQ(view.load(6), pattern_word);
  EXPECT_EQ(words.report.violations, 1U);
  EXPECT_EQ(words.report.what, kind::poisoned);
  EXPECT_EQ(words.report.index, 6);
  view.store(6, 40);  // the value arrives
  EXPECT_EQ(view.load(6), 40U);
  EXPECT_EQ(words.report.violations, 1U);
}

TEST(PartAccess, OnlyTheFirstViolationIsKeptAndAllAreCounted) {
  guarded_words words;
  words.data[2 + 1] = pattern_word;
  const framework::remote_view<std::uint32_t, true> view(words.entries(), true, false);
  (void)view.load(1);
  view.store(2, 7);
  (void)view.load(12);
  EXPECT_EQ(words.report.violations, 3U);
  EXPECT_EQ(words.report.what, kind::poisoned);
  EXPECT_EQ(words.report.index, 1);
}

TEST(PartAccess, ViolationsOfManyThreadsAreAllCounted) {
  guarded_words words;
  const framework::remote_view<std::uint32_t, true> view(words.entries(), false, false);
  std::vector<std::thread> threads;
  for (int t = 0; t < 4; ++t) {
    threads.emplace_back([&view, t] {
      for (int i = 0; i < 1000; ++i) {
        (void)view.load(1000 * t + i);
      }
    });
  }
  for (std::thread& thread : threads) thread.join();
  EXPECT_EQ(words.report.violations, 4000U);
  EXPECT_EQ(words.report.what, kind::not_declared);
  EXPECT_LT(words.report.index, 4000);
}

TEST(PartAccess, TheUncheckedViewsAreThePlainAccess) {
  std::vector<std::uint64_t> data{1, 2, 0xA5A5A5A5A5A5A5A5ULL, 4};
  const framework::remote_view<std::uint64_t, false> view(data.data());
  const framework::ghost_view<std::uint64_t, false> ghost(data.data());
  EXPECT_EQ(view.load(2), 0xA5A5A5A5A5A5A5A5ULL);
  EXPECT_EQ(ghost.load(3), 4U);
  view.store(0, 9);
  ghost.store(1, 8);
  EXPECT_EQ(data, (std::vector<std::uint64_t>{9, 8, 0xA5A5A5A5A5A5A5A5ULL, 4}));
}

TEST(PartAccess, AWordThatSomebodyWaitsForIsCheckedToo) {
  guarded_words words;
  words.data[2 + 6] = pattern_word;
  const framework::remote_view<std::uint32_t, true> reader(words.entries(), true, false);
  const framework::remote_view<std::uint32_t, true> writer(words.entries(), false, true);
  EXPECT_EQ(reader.load_now(3), 105U);
  writer.store_now(3, 8);
  EXPECT_EQ(reader.load_now(3), 8U);
  EXPECT_EQ(words.report.violations, 0U);
  const auto expect_refused = [&](kind what, std::int64_t index) {
    EXPECT_EQ(words.report.violations, 1U);
    EXPECT_EQ(words.report.what, what);
    EXPECT_EQ(words.report.index, index);
    words.report = {};
  };
  const std::vector<std::uint32_t> before = words.data;
  EXPECT_EQ(writer.load_now(3), pattern_word);
  expect_refused(kind::not_declared, 3);
  reader.store_now(4, 7);
  expect_refused(kind::not_declared, 4);
  EXPECT_EQ(reader.load_now(10), pattern_word);
  expect_refused(kind::out_of_range, 10);
  writer.store_now(-1, 7);
  expect_refused(kind::out_of_range, -1);
  EXPECT_EQ(words.data, before) << "a refused store wrote";
  EXPECT_EQ(reader.load_now(6), pattern_word);
  expect_refused(kind::poisoned, 6);

  std::vector<std::uint64_t> flags{1, 2};
  const framework::remote_view<std::uint64_t, false> plain(flags.data());
  plain.store_now(1, std::uint64_t{1} << 40);
  EXPECT_EQ(plain.load_now(0), 1U);
  EXPECT_EQ(plain.load_now(1), std::uint64_t{1} << 40);
}

/// One host thread waits for the word that another one writes, with and without checks.
template <bool checked>
void expect_a_waiting_thread_sees_the_word() {
  constexpr std::uint32_t rounds = 1000;
  std::vector<std::uint32_t> flags(2, 0);
  framework::part_report report{};
  framework::checked_entries<std::uint32_t> entries;
  entries.data = flags.data();
  entries.size = 2;
  entries.report = &report;
  const framework::remote_view<std::uint32_t, checked> view = [&] {
    if constexpr (checked) {
      return framework::remote_view<std::uint32_t, true>(entries, true, true);
    } else {
      return framework::remote_view<std::uint32_t, false>(flags.data());
    }
  }();
  const auto play = [&view](std::int64_t mine, std::int64_t theirs) {
    for (std::uint32_t round = 1; round <= rounds; ++round) {
      view.store_now(mine, round);
      while (view.load_now(theirs) < round) std::this_thread::yield();
    }
  };
  std::thread other([&] { play(1, 0); });
  play(0, 1);
  other.join();
  EXPECT_EQ(flags, (std::vector<std::uint32_t>{rounds, rounds}));
  EXPECT_EQ(report.violations, 0U);
}

TEST(PartAccess, AWaitingThreadSeesTheWordOfAnother) {
  expect_a_waiting_thread_sees_the_word<false>();
  expect_a_waiting_thread_sees_the_word<true>();
}

TEST(CycleCount, GoesOnAfterAResetOfTheClock) {
  dyng::test::cycle_count waited(1'000'000);
  EXPECT_EQ(waited.read(1'000'000), 0);
  EXPECT_EQ(waited.read(1'000'040), 40);
  EXPECT_EQ(waited.read(7), 40) << "the clock was set back";
  EXPECT_EQ(waited.read(17), 50);
  EXPECT_EQ(waited.read(2'000'017), 2'000'050);
}

TEST(PartAccess, FillValuesAreTheBytesOfAFill) {
  EXPECT_EQ(framework::part_fill_value<std::uint32_t>(), 0xA5A5A5A5U);
  EXPECT_EQ(framework::part_fill_value<std::uint64_t>(0), 0U);
  EXPECT_TRUE(framework::is_part_poison(framework::part_fill_value<double>()));
  EXPECT_TRUE(framework::is_part_poison(framework::part_fill_value<dyng::test::word_pair>()));
  EXPECT_FALSE(framework::is_part_poison(dyng::test::word_pair{pattern_word, 0xA5A5A5A4U}));
  EXPECT_FALSE(framework::is_part_poison(std::uint16_t{0xA5A5}));
}

// ------------------------------------------------------------------------------------------------
// Placements
// ------------------------------------------------------------------------------------------------

/// Cards that no machine has together: 0 and 1 with 64 multiprocessors, 2 with 84, 3 with 4, 4
/// without cooperative launch, 5 without memory pools. Card 2 cannot be read by card 1.
cuda_device_properties fake_card(int device) {
  DYNG_EXPECTS(device >= 0 && device < 6, "CUDA device ", device, " does not exist");
  cuda_device_properties card;
  card.ordinal = device;
  card.name = "fake " + std::to_string(device);
  card.multiprocessor_count = device == 2 ? 84 : device == 3 ? 4 : 64;
  card.cooperative_launch = device != 4;
  card.memory_pools = device != 5;
  return card;
}

bool fake_access(int device, int other) {
  EXPECT_NE(device, other) << "a card is asked about itself";
  return !(device == 1 && other == 2);
}

std::vector<int> blocks(const std::vector<int>& devices) {
  return framework::part_blocks(devices, fake_card, fake_access);
}

/// The message of the refusal of a placement, or "" if it is not refused with `error_t`.
template <typename error_t>
std::string refusal(const std::vector<int>& devices) {
  try {
    (void)blocks(devices);
  } catch (const error_t& e) {
    return e.what();
  }
  return "";
}

using ::testing::HasSubstr;

TEST(PartPlacement, ACardIsSharedByItsPartsOnly) {
  EXPECT_EQ(blocks({0}), (std::vector<int>{64}));
  EXPECT_EQ(blocks({0, 0}), (std::vector<int>{32, 32}));
  EXPECT_EQ(blocks({0, 1}), (std::vector<int>{64, 64}));
  EXPECT_EQ(blocks({0, 1, 0, 1}), (std::vector<int>{32, 32, 32, 32}));
  EXPECT_EQ(blocks(std::vector<int>(8, 0)), std::vector<int>(8, 8));
  EXPECT_EQ(blocks({1, 0, 1, 0, 1, 0, 1, 0}), std::vector<int>(8, 16));
  EXPECT_EQ(blocks({2, 2, 0, 2}), (std::vector<int>{28, 28, 64, 28}));
  EXPECT_EQ(blocks({0, 0, 0}), std::vector<int>(3, 21)) << "rounded down";
  EXPECT_EQ(blocks({3, 3, 3, 3}), std::vector<int>(4, 1));
}

TEST(PartPlacement, RefusesNoPartAndMoreThanEight) {
  EXPECT_THAT(refusal<dyng::invalid_argument_error>({}), HasSubstr("at least one part"));
  EXPECT_THAT(refusal<dyng::invalid_argument_error>(std::vector<int>(9, 0)),
              HasSubstr("at most 8 parts, not 9"));
}

TEST(PartPlacement, RefusesADeviceThatDoesNotExist) {
  EXPECT_THAT(refusal<dyng::invalid_argument_error>({0, 6}), HasSubstr("device 6 does not exist"));
  EXPECT_THAT(refusal<dyng::invalid_argument_error>({-1}), HasSubstr("device -1 does not exist"));
}

TEST(PartPlacement, RefusesACardThatCannotRunParts) {
  EXPECT_THAT(refusal<dyng::not_supported_error>({0, 4}),
              AllOf(HasSubstr("device 4 (fake 4)"), HasSubstr("cooperative launch")));
  EXPECT_THAT(refusal<dyng::not_supported_error>({5}),
              AllOf(HasSubstr("device 5 (fake 5)"), HasSubstr("cudaMallocAsync")));
  EXPECT_THAT(refusal<dyng::not_supported_error>(std::vector<int>(5, 3)),
              AllOf(HasSubstr("device 3 (fake 3)"), HasSubstr("4 multiprocessors for 5 parts")));
}

TEST(PartPlacement, RefusesAPairWithoutPeerAccess) {
  // One direction is enough to refuse, and the order of the parts does not matter.
  for (const auto& devices : {std::vector<int>{1, 2}, std::vector<int>{2, 0, 1}}) {
    EXPECT_THAT(refusal<dyng::not_supported_error>(devices),
                AllOf(HasSubstr("device 1 cannot access"), HasSubstr("device 2")));
  }
  EXPECT_EQ(blocks({0, 2}), (std::vector<int>{64, 84}));
}

/// The cards on which the tests would put parts if the fake cards `ids` were the visible ones.
dyng::test::cards_for_parts cards_of(const std::vector<int>& ids) {
  return dyng::test::find_cards_for_parts(
      static_cast<int>(ids.size()), [&](const std::vector<int>& devices) {
        std::vector<int> fakes;
        for (const int device : devices) fakes.push_back(ids.at(static_cast<std::size_t>(device)));
        (void)blocks(fakes);
      });
}

TEST(PartPlacement, TestsUseASecondCardOnlyIfPartsCanLieOnIt) {
  EXPECT_EQ(cards_of({0, 1}).count, 2);
  EXPECT_EQ(cards_of({0, 1, 5}).count, 2) << "a third card is not asked";
  EXPECT_EQ(cards_of({0, 2}).count, 2);
  // Both cards are visible, and there is peer access in one direction only.
  for (const auto& ids : {std::vector<int>{1, 2}, std::vector<int>{2, 1}}) {
    const auto cards = cards_of(ids);
    EXPECT_EQ(cards.count, 1);
    EXPECT_THAT(cards.missing, HasSubstr("no peer access"));
  }
  EXPECT_EQ(cards_of({0, 4}).count, 1);
  EXPECT_THAT(cards_of({0, 4}).missing, HasSubstr("cooperative launch"));
  EXPECT_EQ(cards_of({0}).count, 1);
  EXPECT_EQ(cards_of({0}).missing, "1 visible");
  EXPECT_EQ(cards_of({5, 0}).count, 0) << "the tests need card 0";
  EXPECT_THAT(cards_of({5, 0}).missing, HasSubstr("cudaMallocAsync"));
  EXPECT_EQ(cards_of({}).count, 0);
  EXPECT_EQ(cards_of({}).missing, "0 visible");
}

// Of four parts any two lie on different cards in one placement, so the hardware can stop a raw
// access between them.
TEST(PartPlacement, EveryPairOfFourPartsIsOnceOnTwoCards) {
  for (std::size_t first = 0; first < 4; ++first) {
    for (std::size_t second = 0; second < first; ++second) {
      bool apart = false;
      for (const std::vector<int>& devices : dyng::test::two_card_placements()) {
        apart = apart || (devices.size() == 4 && devices[first] != devices[second]);
      }
      EXPECT_TRUE(apart) << "parts " << second << " and " << first;
    }
  }
}

// ------------------------------------------------------------------------------------------------
// Groups on the host backends
// ------------------------------------------------------------------------------------------------

class PartGroup : public ::testing::TestWithParam<dyng::backend> {
 protected:
  dyng::resources base_ = dyng::test::make_resources(GetParam(), 3);
};
INSTANTIATE_TEST_SUITE_P(HostBackends, PartGroup, ::testing::ValuesIn(dyng::test::host_backends()),
                         dyng::test::backend_name());

part_options poisoned(part_poison poison) {
  part_options options;
  options.poison = poison;
  return options;
}

TEST_P(PartGroup, EveryPartIsOnDeviceZeroWithResourcesOfItsOwn) {
  const part_group group(base_, {0, 0, 0}, poisoned(part_poison::pattern));
  EXPECT_EQ(group.num_parts(), 3);
  EXPECT_EQ(group.options().poison, part_poison::pattern);
  EXPECT_FALSE(group.options().checked);
  for (int part = 0; part < 3; ++part) {
    EXPECT_EQ(group.device(part), 0);
    EXPECT_EQ(group.blocks(part), 1);
    EXPECT_EQ(group.res(part).get_backend(), GetParam());
    EXPECT_EQ(group.res(part).num_threads(), base_.num_threads());
    EXPECT_EQ(group.res(part).default_space(), dyng::memory_space::host);
    for (int other = 0; other < part; ++other) {
      EXPECT_NE(group.res(part).memory(), group.res(other).memory());
    }
  }
}

TEST_P(PartGroup, RefusesWhatAHostCannotDo) {
  EXPECT_THROW(part_group(base_, {}), dyng::invalid_argument_error);
  EXPECT_THROW(part_group(base_, std::vector<int>(9, 0)), dyng::invalid_argument_error);
  EXPECT_THROW(part_group(base_, {0, 1}), dyng::invalid_argument_error);
  EXPECT_THROW(part_group(base_, {-1}), dyng::invalid_argument_error);
}

TEST_P(PartGroup, RefusesPartsAndSizesThatDoNotExist) {
  part_group group(base_, {0, 0});
  EXPECT_THROW((void)group.res(2), dyng::invalid_argument_error);
  EXPECT_THROW((void)group.device(-1), dyng::invalid_argument_error);
  EXPECT_THROW((void)group.blocks(2), dyng::invalid_argument_error);
  EXPECT_THROW((void)group.report(2), dyng::invalid_argument_error);
  EXPECT_THROW((void)group.make_array<int>("words", part_access::own, {1, 2, 3}),
               dyng::invalid_argument_error);
  auto words = group.make_array<int>("words", part_access::peers_read, {1, 2});
  EXPECT_THROW((void)words.own(2), dyng::invalid_argument_error);
  EXPECT_THROW((void)words.view<false>(2, 0), dyng::invalid_argument_error);
  EXPECT_THROW((void)words.view<true>(2, 0), dyng::invalid_argument_error);
  EXPECT_THROW((void)words.view<true>(0, -1), dyng::invalid_argument_error);
  EXPECT_THROW((void)words.ghost<true>(2), dyng::invalid_argument_error);
  framework::part_array<int> none;
  EXPECT_THROW((void)none.own(0), dyng::invalid_argument_error);
}

TEST_P(PartGroup, PoisonFillsEveryAllocation) {
  for (const auto& [poison, byte] :
       {std::pair{part_poison::pattern, 0xA5}, std::pair{part_poison::zero, 0}}) {
    part_group group(base_, {0, 0}, poisoned(poison));
    for (int part = 0; part < 2; ++part) {
      const dyng::resources& res = group.res(part);
      // Memory that is reused is filled again.
      for (int round = 0; round < 3; ++round) {
        dyng::buffer<unsigned char> scratch(res, 1000);
        EXPECT_EQ(std::vector<unsigned char>(scratch.data(), scratch.data() + 1000),
                  std::vector<unsigned char>(1000, static_cast<unsigned char>(byte)));
        for (std::size_t i = 0; i < scratch.size(); ++i) scratch[i] = 0x77;
      }
      dyng::memory_resource_ref memory = res.memory();
      auto* const sync = static_cast<unsigned char*>(memory.allocate_sync(100, 8));
      EXPECT_EQ(std::vector<unsigned char>(sync, sync + 100),
                std::vector<unsigned char>(100, static_cast<unsigned char>(byte)));
      memory.deallocate_sync(sync, 100, 8);
    }
    for (const part_access access :
         {part_access::own, part_access::peers_read, part_access::peers_write}) {
      auto words = group.make_array<std::uint32_t>("words", access, {5, 17});
      for (int part = 0; part < 2; ++part) {
        const auto view = words.own(part);
        EXPECT_EQ(std::vector<std::uint32_t>(view.begin(), view.end()),
                  std::vector<std::uint32_t>(
                      part == 0 ? 5 : 17,
                      framework::part_fill_value<std::uint32_t>(static_cast<unsigned char>(byte))));
      }
    }
  }
}

TEST_P(PartGroup, WithoutPoisonTheMemoryIsTheOneOfARelease) {
  part_group group(base_, {0});
  EXPECT_EQ(group.res(0).memory(), dyng::memory_resource_ref(dyng::default_host_memory_resource()));
}

/// A workspace as the engines keep them between two runs.
struct kept_copies final : dyng::detail::pooled_workspace {
  dyng::detail::scratch_buffer<std::uint32_t> values;
  [[nodiscard]] std::size_t bytes() const noexcept override {
    return values.bytes();
  }
};

/// Leases the workspace of a part, returns the first value that it finds and writes one.
std::uint32_t find_and_write(const dyng::resources& res, std::uint32_t value) {
  auto lease = dyng::detail::resources_access::workspaces(res).acquire<kept_copies>(res);
  std::uint32_t* const values = lease->values.reserve(res, 100);
  const std::uint32_t found = values[0];
  values[0] = value;
  return found;
}

TEST_P(PartGroup, PoisonScratchReachesTheWorkspacesOfTheLastRun) {
  for (const auto& [poison, fill] :
       {std::pair{part_poison::pattern, pattern_word}, std::pair{part_poison::zero, 0U}}) {
    part_group group(base_, {0, 0}, poisoned(poison));
    for (int part = 0; part < 2; ++part) {
      const dyng::resources& res = group.res(part);
      EXPECT_EQ(find_and_write(res, 1003), fill) << "new memory";
      EXPECT_EQ(find_and_write(res, 1004), 1003U)
          << "a workspace that is leased again holds the values of the run before";
    }
    group.poison_scratch();
    for (int part = 0; part < 2; ++part) {
      EXPECT_EQ(find_and_write(group.res(part), 1005), fill) << "part " << part;
    }
  }
  // Without poison nothing is done: a release keeps its workspaces.
  part_group group(base_, {0});
  (void)find_and_write(group.res(0), 1006);
  group.poison_scratch();
  EXPECT_EQ(find_and_write(group.res(0), 1007), 1006U);
}

TEST_P(PartGroup, AHostHasNoPools) {
  part_group group(base_, {0, 0});
  EXPECT_EQ(group.held_bytes(0), 0U);
  EXPECT_THROW((void)group.held_bytes(1), dyng::invalid_argument_error);
  group.trim_memory();
  EXPECT_EQ(framework::part_blocks(base_, {0, 0, 0}), std::vector<int>(3, 1));
  EXPECT_THROW((void)framework::part_blocks(base_, {0, 1}), dyng::invalid_argument_error);
}

TEST_P(PartGroup, APieceHasTheSizeOfItsPart) {
  part_group group(base_, {0, 0, 0});
  auto words = group.make_array<std::uint64_t>("words", part_access::own, {3, 0, 8});
  EXPECT_EQ(words.own(0).size(), 3U);
  EXPECT_EQ(words.own(1).size(), 0U);
  EXPECT_EQ(words.own(2).size(), 8U);
  EXPECT_EQ(words.own(2).space(), dyng::memory_space::host);
  // The range that a view checks is the one of the owner, whoever reads.
  (void)words.view<true>(1, 1).load(0);
  const auto violations = group.violations();
  ASSERT_EQ(violations.size(), 1U);
  EXPECT_EQ(violations[0].what, kind::out_of_range);
  EXPECT_EQ(violations[0].index, 0);
}

TEST_P(PartGroup, AViewAllowsWhatTheArrayDeclares) {
  struct row {
    part_access access;
    bool load;
    bool store;
  };
  for (const row& expected :
       {row{part_access::own, false, false}, row{part_access::peers_read, true, false},
        row{part_access::peers_write, false, true}}) {
    SCOPED_TRACE(static_cast<int>(expected.access));
    part_group group(base_, {0, 0}, poisoned(part_poison::pattern));
    auto words = group.make_array<std::uint32_t>("words", expected.access, {4, 4});
    for (int part = 0; part < 2; ++part) {
      for (std::uint32_t i = 0; i < 4; ++i) words.own(part)[i] = 10U * (part + 1U) + i;
    }
    const auto other = words.view<true>(0, 1);
    EXPECT_EQ(other.load(2), expected.load ? 22U : pattern_word);
    EXPECT_EQ(group.violations().size(), expected.load ? 0U : 1U);
    group.reset_reports();
    other.store(3, 5);
    EXPECT_EQ(words.own(1)[3], expected.store ? 5U : 23U);
    EXPECT_EQ(group.violations().size(), expected.store ? 0U : 1U);
    group.reset_reports();
    // The part itself may do everything, through every view.
    const auto self = words.view<true>(0, 0);
    self.store(1, 6);
    EXPECT_EQ(self.load(1), 6U);
    const auto ghost = words.ghost<true>(0);
    ghost.store(1, 7);
    EXPECT_EQ(ghost.load(1), 7U);
    EXPECT_TRUE(group.violations().empty());
    // A release does not ask.
    EXPECT_EQ(words.view<false>(0, 1).load(2), 22U);
    EXPECT_EQ(words.ghost<false>(0).load(1), 7U);
    EXPECT_TRUE(group.violations().empty());
  }
}

TEST_P(PartGroup, TheFirstViolationOfEachPartIsNamed) {
  part_group group(base_, {0, 0, 0, 0}, poisoned(part_poison::pattern));
  auto labels = group.make_array<std::uint64_t>("labels", part_access::peers_read, {9, 9, 9, 9});
  {
    auto queue = group.make_array<std::uint32_t>("queue", part_access::own, {9, 9, 9, 9});
    (void)queue.view<true>(3, 1).load(5);
  }
  (void)labels.view<true>(3, 0).load(4);
  (void)labels.view<true>(3, 0).load(4);
  (void)labels.ghost<true>(1).load(8);
  const auto violations = group.violations();  // also of an array that has ended
  ASSERT_EQ(violations.size(), 2U);
  EXPECT_EQ(violations[0].what, kind::poisoned);
  EXPECT_EQ(violations[0].array, "labels");
  EXPECT_EQ(violations[0].reader, 1);
  EXPECT_EQ(violations[0].owner, 1);
  EXPECT_EQ(violations[0].index, 8);
  EXPECT_EQ(violations[0].count, 1);
  EXPECT_EQ(violations[1].what, kind::not_declared);
  EXPECT_EQ(violations[1].array, "queue");
  EXPECT_EQ(violations[1].reader, 3);
  EXPECT_EQ(violations[1].owner, 1);
  EXPECT_EQ(violations[1].index, 5);
  EXPECT_EQ(violations[1].count, 3);
  group.reset_reports();
  EXPECT_TRUE(group.violations().empty());
}

TEST_P(PartGroup, CountersArePerPart) {
  part_group group(base_, {0, 0, 0});
  for (const auto& counters : group.counters()) {
    EXPECT_EQ(counters.exchanges, 0);
    EXPECT_EQ(counters.entries_read, 0);
    EXPECT_EQ(counters.bytes_to, (std::array<std::int64_t, framework::max_parts>{}));
  }
  group.report(1)->add_exchange();
  group.report(1)->add_exchange();
  group.report(1)->add_entries_read(40);
  group.report(2)->add_entries_read(std::uint64_t{1} << 40);
  group.report(2)->add_bytes_to(0, 16);
  group.report(2)->add_bytes_to(1, 8);
  group.report(2)->add_bytes_to(0, 16);
  const auto counters = group.counters();
  ASSERT_EQ(counters.size(), 3U);
  EXPECT_EQ(counters[0].exchanges, 0);
  EXPECT_EQ(counters[1].exchanges, 2);
  EXPECT_EQ(counters[1].entries_read, 40);
  EXPECT_EQ(counters[2].exchanges, 0);
  EXPECT_EQ(counters[2].entries_read, std::int64_t{1} << 40);
  EXPECT_EQ(counters[2].bytes_to, (std::array<std::int64_t, framework::max_parts>{32, 8}));
  EXPECT_TRUE(group.violations().empty());
  group.reset_reports();
  EXPECT_EQ(group.counters()[2].bytes_to[0], 0);
}

TEST_P(PartGroup, AnArrayCanMove) {
  part_group group(base_, {0, 0});
  auto first = group.make_array<int>("first", part_access::peers_read, {2, 2});
  first.own(1)[1] = 42;
  framework::part_array<int> moved(std::move(first));
  EXPECT_EQ(moved.view<true>(0, 1).load(1), 42);
  auto second = group.make_array<int>("second", part_access::own, {1, 1});
  second = std::move(moved);
  EXPECT_EQ(second.own(1)[1], 42);
  EXPECT_THROW((void)first.own(0), dyng::invalid_argument_error);  // NOLINT: moved from
  (void)second.view<true>(0, 1).load(7);
  EXPECT_EQ(group.violations().at(0).array, "first") << "the name moves with the array";
}

}  // namespace
