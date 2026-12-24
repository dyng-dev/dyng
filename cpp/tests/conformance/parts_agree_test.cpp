// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file parts_agree_test.cpp
 * @brief The kit's checks C13 (the parts agree with one device) and C14 (no undeclared reads)
 *        exercised on the host. No registered algorithm runs on parts, and hosted CI has no GPU, so
 *        test_traits over the framework's fake levels_problem get a parts_run here: it runs the
 *        fake on one host graph, beside a real part_group on the host. A correct one must pass, and
 *        each of the errors below must fail the check that is there to find it. The split BFS runs
 *        the same checks on cards (parts_kit_test.cpp).
 */
#include "conformance/conformance.hpp"
#include "core/resources_access.hpp"
#include "framework/fake_problems.hpp"
#include "framework/parts.hpp"
#include "framework/parts_support.hpp"
#include "framework/scratch_buffer.hpp"
#include "framework/workspace.hpp"

#include <dyng/core/error.hpp>
#include <dyng/core/registry.hpp>
#include <dyng/core/resources.hpp>
#include <dyng/core/types.hpp>
#include <dyng/graph/edge_batch.hpp>
#include <dyng/graph/graph_properties.hpp>

#include <gtest/gtest-spi.h>
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace fakes = ::dyng::test::framework_fakes;
namespace fw = ::dyng::detail::framework;
namespace kit = ::dyng::conformance::kit_detail;
using batch_view = dyng::edge_batch_view<std::int32_t, dyng::unweighted>;

/// What is wrong with an algorithm on parts.
enum class fault {
  none,
  with_four_parts,     ///< a wrong result on four parts only
  after_second_batch,  ///< a wrong result after the second batch, and a right one after the third
  everywhere,          ///< one device and the parts have the same wrong result
  with_zeros,          ///< a wrong result where new memory holds zeros
  undeclared_read,     ///< one read that was not declared, and a right result
  read_in_last_take,   ///< the same, when the result is collected after the last batch
  old_scratch,  ///< from the second batch on the result uses a value that nobody sent, and the
                ///< scratch memory still holds the one of the batch before
  counts_for_itself,  ///< a part counts bytes that it wrote for itself
  throws              ///< the second batch throws, as a part that waited too long does
};

/// Scratch that a run keeps for the next one.
struct kept_copies final : dyng::detail::pooled_workspace {
  dyng::detail::scratch_buffer<std::int32_t> values;
  [[nodiscard]] std::size_t bytes() const noexcept override {
    return values.bytes();
  }
};

/// The fake on one device.
fakes::levels_result compute(const dyng::resources& res, const fakes::graph_type& g) {
  fakes::hook_log log;
  return fakes::compute_levels(res, g, 0, log);
}
fakes::levels_stats update(const dyng::resources& res, fakes::graph_type& g,
                           const batch_view& batch, fakes::levels_result& r) {
  fakes::hook_log log;
  return fw::update_one<fakes::levels_problem>(res, g, batch, r, log, fakes::levels_options{});
}

/// test_traits of the fake (the members that C13 and C14 use), without parts.
template <fault what>
struct levels_traits {
  static constexpr std::string_view name = "test_levels";
  static constexpr dyng::oracle_kind oracle = dyng::oracle_kind::compute;
  static constexpr dyng::determinism level = dyng::determinism::bitwise;
  template <typename graph_t>
  using result = fakes::levels_result;
  using stats = fakes::levels_stats;
  using snapshot = std::vector<std::int32_t>;

  static void require(dyng::graph_properties& /*props*/) {}
  static dyng::conformance::graph_shape shape(dyng::conformance::size_class size) {
    return size == dyng::conformance::size_class::small ? dyng::conformance::graph_shape{12, 30, 9}
                                                        : dyng::conformance::graph_shape{40, 90, 9};
  }
  template <typename graph_t>
  static fakes::levels_result compute(const dyng::resources& res, const graph_t& g,
                                      dyng::engine /*e*/) {
    return ::compute(res, g);
  }
  template <typename graph_t>
  static stats update(const dyng::resources& res, graph_t& g, const batch_view& batch,
                      fakes::levels_result& r) {
    return ::update(res, g, batch, r);
  }
  template <typename graph_t>
  static snapshot take(const dyng::resources& /*res*/, const fakes::levels_result& r) {
    snapshot out = r.level;
    out[1] += what == fault::everywhere ? 1 : 0;
    return out;
  }
  template <typename graph_t>
  static snapshot oracle_of(const dyng::resources& res, const graph_t& g) {
    return ::compute(res, g).level;
  }
};

/// The same with parts.
template <fault what>
struct levels_on_parts : levels_traits<what> {
  using snapshot = typename levels_traits<what>::snapshot;

  template <typename graph_t>
  class parts_run {
   public:
    parts_run(const std::vector<int>& devices, const fw::part_options& options, graph_t g)
        : group_(dyng::resources::sequential(), devices, options),
          words_(group_.make_array<std::uint32_t>("words", fw::part_access::own,
                                                  std::vector<std::size_t>(devices.size(), 8))),
          graph_(std::move(g)),
          result_(::compute(dyng::resources::sequential(), graph_)) {}

    void step(const batch_view& batch) {
      ++batches_;
      if (what == fault::throws && batches_ == 2) {
        throw dyng::internal_error("part 1 waited too long for part 0");
      }
      (void)::update(dyng::resources::sequential(), graph_, batch, result_);
      if (what == fault::undeclared_read && batches_ == 2 && group_.num_parts() > 1 &&
          group_.options().checked) {
        (void)words_.template view<true>(1, 0).load(3);
      }
      if (what == fault::counts_for_itself) {
        group_.report(0)->add_bytes_to(0, 8);
      }
      if (what == fault::old_scratch) {
        const dyng::resources& res = group_.res(0);
        auto lease = dyng::detail::resources_access::workspaces(res).acquire<kept_copies>(res);
        std::int32_t* const copies = lease->values.reserve(res, 4);
        if (batches_ == 1) {
          copies[0] = 0;  // the value that part 0 needs arrives, and never again
        }
        offset_ = copies[0];
      }
    }
    void poison_scratch() {
      group_.poison_scratch();
    }
    snapshot take() {
      ++takes_;
      if (what == fault::read_in_last_take && takes_ == 4 && group_.num_parts() > 1 &&
          group_.options().checked) {
        (void)words_.template view<true>(1, 0).load(5);
      }
      snapshot out = result_.level;
      out[2] += offset_;
      const bool wrong =
          what == fault::everywhere ||
          (what == fault::with_four_parts && group_.num_parts() == 4) ||
          (what == fault::after_second_batch && batches_ == 2) ||
          (what == fault::with_zeros && group_.options().poison == fw::part_poison::zero);
      out[1] += wrong ? 1 : 0;
      return out;
    }
    std::vector<fw::part_violation> violations() {
      return group_.violations();
    }
    std::vector<fw::part_counters> counters() {
      return group_.counters();
    }

   private:
    fw::part_group group_;
    fw::part_array<std::uint32_t> words_;
    graph_t graph_;
    fakes::levels_result result_;
    int batches_ = 0;
    int takes_ = 0;
    std::int32_t offset_ = 0;
  };
};

/// A correct algorithm whose level is `tolerance`: a run on parts may miss the result of one device by
/// 1, and two runs may differ. With `error` 2 it is wrong with zeros.
template <int error>
struct tolerant_on_parts : levels_on_parts<fault::none> {
  using snapshot = levels_on_parts<fault::none>::snapshot;
  static constexpr dyng::determinism level = dyng::determinism::tolerance;

  static ::testing::AssertionResult compare(const snapshot& a, const snapshot& b) {
    for (std::size_t v = 0; v < a.size(); ++v) {
      if (a.size() != b.size() || a[v] - b[v] > 1 || b[v] - a[v] > 1) {
        return ::testing::AssertionFailure() << "vertex " << v << " is off by more than 1";
      }
    }
    return ::testing::AssertionSuccess();
  }

  template <typename graph_t>
  class parts_run : public levels_on_parts<fault::none>::template parts_run<graph_t> {
   public:
    parts_run(const std::vector<int>& devices, const fw::part_options& options, graph_t g)
        : levels_on_parts<fault::none>::template parts_run<graph_t>(devices, options, std::move(g)),
          off_(options.poison == fw::part_poison::zero ? error : 0) {}
    snapshot take() {
      snapshot out = levels_on_parts<fault::none>::template parts_run<graph_t>::take();
      out[1] += off_;
      return out;
    }

   private:
    int off_;
  };
};

template <typename traits_t>
struct levels_case {
  using traits = traits_t;
  using graph_type = fakes::graph_type;
};

/// C13 and C14 with 1, 2, 4 and 8 parts.
template <fault what>
bool c13() {
  return kit::parts_agree<levels_case<levels_on_parts<what>>>(dyng::test::one_card_placements());
}
template <fault what>
bool c14() {
  return kit::no_undeclared_reads<levels_case<levels_on_parts<what>>>(
      dyng::test::one_card_placements());
}

TEST(ConformanceKitParts, ACorrectRunPassesBoth) {
  EXPECT_TRUE(c13<fault::none>()) << "nothing was compared";
  EXPECT_TRUE(c14<fault::none>()) << "nothing was compared";
}

TEST(ConformanceKitParts, WithoutPartsNothingIsCompared) {
  using without = levels_case<levels_traits<fault::none>>;
  EXPECT_FALSE(kit::parts_agree<without>(dyng::test::one_card_placements()));
  EXPECT_FALSE(kit::no_undeclared_reads<without>(dyng::test::one_card_placements()));
}

TEST(ConformanceKitParts, C13FindsAnErrorOnFourPartsOnly) {
  EXPECT_NONFATAL_FAILURE((void)c13<fault::with_four_parts>(), "parts on 0,0,0,0");
}

TEST(ConformanceKitParts, C13FindsAnErrorThatIsGoneAtTheEnd) {
  EXPECT_NONFATAL_FAILURE((void)c13<fault::after_second_batch>(), "after batch 1: ");
}

TEST(ConformanceKitParts, C13ComparesWithTheOracleToo) {
  EXPECT_NONFATAL_FAILURE((void)c13<fault::everywhere>(), "expected: the independent oracle");
}

TEST(ConformanceKitParts, C13FindsBytesThatAPartCountsForItself) {
  EXPECT_NONFATAL_FAILURE((void)c13<fault::counts_for_itself>(),
                          "part 0 of 1 counts 8 bytes for part 0");
}

TEST(ConformanceKitParts, ARunThatThrowsIsAFailureOfItsBatch) {
  EXPECT_NONFATAL_FAILURE((void)c13<fault::throws>(),
                          "batch 1 failed on the parts: part 1 waited too long for part 0");
  EXPECT_NONFATAL_FAILURE((void)c14<fault::throws>(),
                          "batch 1 failed on the parts: part 1 waited too long for part 0");
}

TEST(ConformanceKitParts, C14FindsAnErrorWithZerosOnly) {
  EXPECT_NONFATAL_FAILURE((void)c14<fault::with_zeros>(),
                          "the result depends on memory that nobody wrote");
  EXPECT_TRUE(c13<fault::with_zeros>()) << "C13 runs without poison";
}

// An algorithm that promises a tolerance may give other bits in every run. That is no error, and the
// message must not send its author after a read that does not exist.
TEST(ConformanceKitParts, C14ComparesAtTheLevelOfTheAlgorithm) {
  using within = levels_case<tolerant_on_parts<1>>;
  EXPECT_TRUE(kit::parts_agree<within>(dyng::test::one_card_placements()));
  EXPECT_TRUE(kit::no_undeclared_reads<within>(dyng::test::one_card_placements()));
  using beyond = levels_case<tolerant_on_parts<2>>;
  EXPECT_NONFATAL_FAILURE((void)kit::no_undeclared_reads<beyond>(dyng::test::one_card_placements()),
                          "differ by more than the algorithm's tolerance");
}

TEST(ConformanceKitParts, C14FindsAValueThatOnlyAnEarlierBatchSent) {
  EXPECT_NONFATAL_FAILURE((void)c14<fault::old_scratch>(), "after batch 1: ");
  EXPECT_TRUE(c13<fault::old_scratch>()) << "C13 is right by luck";
}

TEST(ConformanceKitParts, C14FindsAViolationWhenTheLastResultIsCollected) {
  EXPECT_NONFATAL_FAILURE((void)c14<fault::read_in_last_take>(),
                          "after batch 2: the first refused access of each part: { not_declared: "
                          "words[5], owner part 0, reader part 1");
}

TEST(ConformanceKitParts, ASecondCardIsUsedOnlyIfPartsCanLieOnIt) {
  for (const std::vector<int>& devices : kit::part_placements(1)) {
    EXPECT_EQ(devices, std::vector<int>(devices.size(), 0));
  }
  EXPECT_EQ(kit::part_placements(1), dyng::test::one_card_placements());
  EXPECT_EQ(kit::part_placements(2).size(),
            dyng::test::one_card_placements().size() + dyng::test::two_card_placements().size());
}

TEST(ConformanceKitParts, C14FindsAViolationBehindARightResult) {
  EXPECT_NONFATAL_FAILURE((void)c14<fault::undeclared_read>(),
                          "not_declared: words[3], owner part 0, reader part 1");
  EXPECT_TRUE(c13<fault::undeclared_read>()) << "C13 runs unchecked";
}

}  // namespace
