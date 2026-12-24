// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file parts_support.hpp
 * @brief Shared by the tests of the parts (framework/parts.hpp, part_access.cuh): which cards parts
 *        can lie on and what a test does when one is missing, the names of violations in a failure,
 *        and random accesses through a checked view against a host model, run on the host by
 *        parts_test.cpp and in kernels by parts_cuda_test.cu.
 */
#pragma once

#include "core/cuda_runtime.hpp"
#include "framework/parts.hpp"
#include "support/cycle_count.hpp"

#include <dyng/core/error.hpp>
#include <dyng/core/resources.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <ostream>
#include <random>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace dyng::detail::framework {

/// The name of a violation in the message of a failed comparison.
inline void PrintTo(part_violation_kind kind, std::ostream* out) {  // NOLINT: the name gtest needs
  switch (kind) {
    case part_violation_kind::not_declared:
      *out << "not_declared";
      return;
    case part_violation_kind::out_of_range:
      *out << "out_of_range";
      return;
    case part_violation_kind::poisoned:
      *out << "poisoned";
      return;
  }
  *out << "kind " << static_cast<int>(kind);
}

/// A violation, the same: "poisoned: words[7], owner part 1, reader part 0, 3 refused accesses".
inline void PrintTo(const part_violation& v, std::ostream* out) {  // NOLINT: the name gtest needs
  PrintTo(v.what, out);
  *out << ": " << v.array << "[" << v.index << "], owner part " << v.owner << ", reader part "
       << v.reader << ", " << v.count << " refused accesses";
}

}  // namespace dyng::detail::framework

namespace dyng::test {
struct vertex_label;
}  // namespace dyng::test

/// The compiler cannot tell for a float member (part_access.cuh); the size is asserted below.
template <>
struct dyng::detail::framework::entry_without_padding<dyng::test::vertex_label> : std::true_type {};

namespace dyng::test {

namespace framework = detail::framework;

/// Whether a missing second card is a failure and not a reason to skip.
inline bool two_gpus_required() {
  const char* const value = std::getenv("DYNG_TEST_REQUIRE_TWO_GPUS");
  return value != nullptr && std::string_view(value) == "1";
}

/// The cards that the parts of a test can lie on.
struct cards_for_parts {
  int count = 0;        ///< 0, 1 (card 0) or 2 (cards 0 and 1)
  std::string missing;  ///< why it is not one card more
};

/**
 * @brief Find them: a second card counts only if parts can lie on both, which needs peer access in
 *        both directions, cooperative launch and memory pools.
 * @param[in] visible How many cards the process sees.
 * @param[in] place   Throws not_supported_error for a placement that a part_group refuses.
 * @return The cards.
 */
inline cards_for_parts find_cards_for_parts(
    int visible, const std::function<void(const std::vector<int>&)>& place) {
  cards_for_parts out;
  for (; out.count < 2; ++out.count) {
    if (visible <= out.count) {
      out.missing = std::to_string(visible) + " visible";
      break;
    }
    std::vector<int> devices;  // the most parts that a test puts on these cards
    for (int part = 0; part < framework::max_parts; ++part) {
      devices.push_back(part % (out.count + 1));
    }
    try {
      place(devices);
    } catch (const not_supported_error& e) {
      out.missing = e.what();
      break;
    }
  }
  return out;
}

/// The cards of this machine that parts can lie on.
inline const cards_for_parts& usable_cards() {
  static const cards_for_parts cards =
      find_cards_for_parts(detail::cuda_device_count(), [](const std::vector<int>& devices) {
        (void)framework::part_blocks(resources::cuda(), devices);
      });
  return cards;
}

/// Leave the test if parts cannot lie on `count` cards: skip it, or fail it with
/// DYNG_TEST_REQUIRE_TWO_GPUS=1.
#define DYNG_NEED_CARDS(cards)                                                              \
  do {                                                                                      \
    const ::dyng::test::cards_for_parts& usable_ = ::dyng::test::usable_cards();            \
    if (usable_.count < (cards)) {                                                          \
      if (::dyng::test::two_gpus_required()) {                                              \
        FAIL() << "DYNG_TEST_REQUIRE_TWO_GPUS=1, but the test needs " << (cards)            \
               << " card(s) for its parts: " << usable_.missing;                            \
      }                                                                                     \
      GTEST_SKIP() << "needs " << (cards) << " card(s) for its parts: " << usable_.missing; \
    }                                                                                       \
  } while (false)

/// Placements with every part on card 0.
inline std::vector<std::vector<int>> one_card_placements() {
  return {{0}, {0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0}};
}

/// Placements on cards 0 and 1. The parts alternate, and once two neighbours share a card: so any two
/// of four parts lie on different cards in one of the placements. Of eight parts, two whose numbers
/// differ by an even number always share a card.
inline std::vector<std::vector<int>> two_card_placements() {
  return {{0, 1}, {0, 1, 0, 1}, {0, 0, 1, 1}, {0, 1, 0, 1, 0, 1, 0, 1}};
}

/// "0,1,0,1", for a trace.
inline std::string placement_name(const std::vector<int>& devices) {
  std::string out;
  for (const int device : devices) {
    out += (out.empty() ? "" : ",") + std::to_string(device);
  }
  return out;
}

// ------------------------------------------------------------------------------------------------
// Random accesses against a model
// ------------------------------------------------------------------------------------------------

/// An entry of two words, as an exchange sends them.
struct word_pair {
  std::uint32_t id;
  std::uint32_t value;
};

/// An entry with a floating-point member, as the exchange of labels sends it.
struct vertex_label {
  std::uint32_t id;
  float label;
};
static_assert(sizeof(vertex_label) == sizeof(std::uint32_t) + sizeof(float));

/// The entry types of the tests: below 4 bytes there is no poison.
using entry_types = ::testing::Types<std::uint8_t, std::uint16_t, std::int32_t, std::uint64_t,
                                     float, double, word_pair, vertex_label>;

struct entry_type_name {
  template <typename value_t>
  static std::string GetName(int index) {  // NOLINT(readability-identifier-naming): gtest API
    return std::to_string(sizeof(value_t)) + "_bytes_" + std::to_string(index);
  }
};

/// The bytes of values, so that every type compares the same way.
template <typename value_t>
std::vector<int> bytes_of(const std::vector<value_t>& values) {
  std::vector<unsigned char> raw(values.size() * sizeof(value_t));
  if (!raw.empty()) {
    std::memcpy(raw.data(), values.data(), raw.size());
  }
  return {raw.begin(), raw.end()};
}

/// One access of a kernel.
template <typename value_t>
struct access_request {
  std::int64_t index;
  bool store;
  value_t value;  ///< what a store writes
};

/// Does request i through a view.
template <typename value_t, typename view_t>
struct do_requests {
  view_t view;
  const access_request<value_t>* requests;
  value_t* loaded;
  DYNG_HD void operator()(std::int64_t i) const {
    if (requests[i].store) {
      view.store(requests[i].index, requests[i].value);
    } else {
      loaded[i] = view.load(requests[i].index);
    }
  }
};

/// The host as the place of the arrays and of the accesses.
class host_place {
 public:
  template <typename value_t>
  value_t* put(const std::vector<value_t>& values) {
    auto copy = std::make_shared<std::vector<value_t>>(values);
    value_t* const data = copy->data();
    copies_.push_back(std::move(copy));
    return data;
  }
  template <typename value_t>
  std::vector<value_t> get(const value_t* data, std::size_t n) {
    return std::vector<value_t>(data, data + n);
  }
  template <typename functor_t>
  void run(std::size_t n, functor_t f) {
    for (std::size_t i = 0; i < n; ++i) {
      f(static_cast<std::int64_t>(i));
    }
  }

 private:
  std::vector<std::shared_ptr<void>> copies_;
};

/// A value that is not the poison: random bytes, or the poison with one byte changed.
template <typename value_t>
value_t random_entry(std::mt19937_64& rng) {
  unsigned char bytes[sizeof(value_t)];
  if (rng() % 2 == 0) {
    for (unsigned char& byte : bytes) {
      byte = static_cast<unsigned char>(rng() % 256);
    }
    if (sizeof(value_t) >= 4) {
      bytes[0] = 0x11;
    }
  } else {
    std::memset(bytes, 0xA5, sizeof(value_t));
    if (sizeof(value_t) >= 4) {
      bytes[rng() % sizeof(value_t)] = 0xA4;
    }
  }
  value_t value;
  std::memcpy(static_cast<void*>(&value), bytes, sizeof(value_t));
  return value;
}

/**
 * @brief Load and store at every index of an array and around it, once each and in random order,
 *        through a checked view, and compare the memory, the loaded values and the report with a
 *        model that never asks the header. The view shows the middle of a larger array, so a check
 *        that is missing reads a wrong value and does not crash.
 */
template <typename value_t, typename place_t>
void expect_accesses_equal_the_model(place_t& place, std::uint64_t seed, bool may_load,
                                     bool may_store) {
  using kind = framework::part_violation_kind;
  constexpr std::int64_t guard = 8;
  std::mt19937_64 rng(seed);
  const auto size = static_cast<std::int64_t>(rng() % 60);
  value_t poison;
  std::memset(static_cast<void*>(&poison), 0xA5, sizeof(value_t));

  std::vector<value_t> before;
  std::vector<bool> written;
  for (std::int64_t i = 0; i < size + 2 * guard; ++i) {
    written.push_back(rng() % 3 != 0);
    before.push_back(written.back() ? random_entry<value_t>(rng) : poison);
  }
  std::vector<std::int64_t> order(before.size());
  std::iota(order.begin(), order.end(), -guard);
  std::shuffle(order.begin(), order.end(), rng);
  std::vector<access_request<value_t>> requests;
  for (const std::int64_t index : order) {
    requests.push_back({index, rng() % 2 == 0, random_entry<value_t>(rng)});
  }

  // The model.
  std::vector<value_t> after = before;
  std::vector<value_t> loaded(requests.size(), value_t{});
  std::map<std::int64_t, kind> refused;  // index -> what was wrong
  for (std::size_t r = 0; r < requests.size(); ++r) {
    const auto& [index, store, value] = requests[r];
    const auto at = static_cast<std::size_t>(index + guard);
    if (!(store ? may_store : may_load)) {
      refused[index] = kind::not_declared;
    } else if (index < 0 || index >= size) {
      refused[index] = kind::out_of_range;
    } else if (store) {
      after[at] = value;
      continue;
    } else if (sizeof(value_t) >= 4 && !written[at]) {
      refused[index] = kind::poisoned;
    } else {
      loaded[r] = before[at];
      continue;
    }
    if (!store) {
      loaded[r] = poison;
    }
  }

  value_t* const data = place.put(before);
  value_t* const out = place.put(std::vector<value_t>(requests.size(), value_t{}));
  framework::part_report* const report = place.put(std::vector<framework::part_report>(1));
  framework::checked_entries<value_t> entries;
  entries.data = data + guard;
  entries.size = size;
  entries.report = report;
  entries.array = 7;
  entries.owner = 3;
  using view_type = framework::remote_view<value_t, true>;
  place.run(requests.size(),
            do_requests<value_t, view_type>{view_type(entries, may_load, may_store),
                                            place.put(requests), out});

  EXPECT_EQ(bytes_of(place.get(data, before.size())), bytes_of(after)) << "the memory";
  EXPECT_EQ(bytes_of(place.get(out, requests.size())), bytes_of(loaded)) << "the loaded values";
  const framework::part_report seen = place.get(report, 1).front();
  EXPECT_EQ(seen.violations, refused.size());
  if (seen.violations > 0) {
    // Which of them came first is not fixed in a kernel, but all fields belong to that one.
    const auto it = refused.find(seen.index);
    ASSERT_NE(it, refused.end()) << "index " << seen.index << " was no violation";
    EXPECT_EQ(seen.what, it->second) << "index " << seen.index;
    EXPECT_EQ(seen.array, 7);
    EXPECT_EQ(seen.owner, 3);
  }
}

/// The same for every declaration and several seeds.
template <typename value_t, typename place_t>
void expect_random_accesses_equal_the_model(const std::vector<std::uint64_t>& seeds) {
  for (const std::uint64_t seed : seeds) {
    for (const bool may_load : {false, true}) {
      for (const bool may_store : {false, true}) {
        SCOPED_TRACE("seed " + std::to_string(seed) + (may_load ? ", loads" : ", no loads") +
                     (may_store ? ", stores" : ", no stores"));
        place_t place;
        expect_accesses_equal_the_model<value_t>(place, seed, may_load, may_store);
      }
    }
  }
}

}  // namespace dyng::test
