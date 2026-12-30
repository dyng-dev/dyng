// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file engines_agree_test.cpp
 * @brief The kit's check C4 (fused engine == operators engine == lean engine) exercised on a host
 *        backend. The
 *        only real algorithm with both engines on one backend is sssp on CUDA (since M7), which
 *        the CUDA conformance suite checks on a GPU; this test runs everywhere. The framework's
 *        fake levels_problem has both engines (Tier A hooks and enact_fused), so test_traits over
 *        it make C4 compare, pass for a correct fused engine, and fail for a broken one. The
 *        fake's third engine (enact_lean) does the same for the comparison with engine::lean, which
 *        no algorithm has yet.
 */
#include "conformance/conformance.hpp"
#include "framework/fake_problems.hpp"

#include <dyng/core/backend.hpp>
#include <dyng/core/error.hpp>
#include <dyng/core/registry.hpp>
#include <dyng/core/resources.hpp>
#include <dyng/core/types.hpp>
#include <dyng/graph/edge_batch.hpp>
#include <dyng/graph/graph_properties.hpp>

#include <gtest/gtest-spi.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <string_view>
#include <vector>

namespace {

namespace fakes = ::dyng::test::framework_fakes;
namespace fw = ::dyng::detail::framework;
using graph_t = fakes::graph_type;

/// A levels result that remembers the engine it was computed with (the kit's chain updates it
/// with the same engine).
struct levels_run {
  fakes::levels_result r;  ///< the result
  fakes::hook_log log;     ///< the hook calls (unused)
  bool fused = false;      ///< the engine of compute() and of every update
};

/// test_traits of the fake (the members C4 and the kit's chain use). `broken` corrupts the fused
/// engine's result.
template <bool broken>
struct levels_traits {
  static constexpr std::string_view name = "test_levels";
  static constexpr dyng::oracle_kind oracle = dyng::oracle_kind::compute;
  static constexpr dyng::determinism level = dyng::determinism::bitwise;
  template <typename graph_type>
  using result = levels_run;
  using stats = fakes::levels_stats;
  using snapshot = std::vector<std::int32_t>;

  static void require(dyng::graph_properties& /*p*/) {}
  static dyng::conformance::graph_shape shape(dyng::conformance::size_class /*size*/) {
    return {40, 90, 9};
  }
  template <typename graph_type>
  static levels_run compute(const dyng::resources& res, const graph_type& g, dyng::engine e) {
    levels_run run;
    run.fused = e == dyng::engine::fused;
    fakes::levels_options opt;
    opt.fused = run.fused;
    run.r = fakes::compute_levels(res, g, 0, run.log, opt);
    return run;
  }
  template <typename graph_type>
  static stats update(const dyng::resources& res, graph_type& g,
                      const dyng::edge_batch_view<std::int32_t, dyng::unweighted>& batch,
                      levels_run& run) {
    fakes::levels_options opt;
    opt.fused = run.fused;
    stats s = fw::update_one<fakes::levels_problem>(res, g, batch, run.r, run.log, opt);
    if (broken && run.fused && run.r.level.size() > 1) {
      run.r.level[1] += 1;  // a fused engine with a bug
    }
    return s;
  }
  template <typename graph_type>
  static snapshot take(const dyng::resources& /*res*/, const levels_run& run) {
    return run.r.level;
  }
  static std::vector<std::int64_t> deterministic(const stats& s) {
    return {s.affected};
  }
};

template <bool broken>
struct levels_case {
  using traits = levels_traits<broken>;
  using graph_type = graph_t;
};

bool engines_agree_on_sequential_with_a_broken_fused_engine() {
  return dyng::conformance::kit_detail::engines_agree<levels_case<true>>(
      {dyng::backend::sequential});
}

TEST(ConformanceKit, C4ComparesTheTwoEnginesOfAHostBackend) {
  EXPECT_TRUE(
      dyng::conformance::kit_detail::engines_agree<levels_case<false>>({dyng::backend::sequential}))
      << "C4 did not compare: the fake has both engines on the sequential backend";
}

TEST(ConformanceKit, C4FailsWhenTheEnginesDisagree) {
  EXPECT_NONFATAL_FAILURE((void)engines_agree_on_sequential_with_a_broken_fused_engine(),
                          "same<traits>(fused->take(), operators->take())");
}

// --- the third engine ----------------------------------------------------------------------------

/// What the lean engine of the traits below does.
enum class lean_engine {
  correct,  ///< the fake's
  broken,   ///< the fake's, and every update then corrupts one level
  missing   ///< compute() refuses engine::lean, as an algorithm without that engine does
};

/// A levels result with the engine that it was computed with.
struct three_engine_run {
  fakes::levels_result r;                       ///< the result
  fakes::hook_log log;                          ///< the hook calls (unused)
  dyng::engine used = dyng::engine::automatic;  ///< the engine of compute() and of every update
};

/// test_traits of the fake with its three engines; the fused and the operators engine are correct.
template <lean_engine kind>
struct three_engine_traits : levels_traits<false> {
  template <typename graph_type>
  using result = three_engine_run;

  static fakes::levels_options options_of(dyng::engine e) {
    fakes::levels_options opt;
    opt.fused = e == dyng::engine::fused;
    opt.lean = e == dyng::engine::lean;
    return opt;
  }
  template <typename graph_type>
  static three_engine_run compute(const dyng::resources& res, const graph_type& g, dyng::engine e) {
    if (kind == lean_engine::missing && e == dyng::engine::lean) {
      throw dyng::not_supported_error("test_levels::compute: there is no lean engine");
    }
    three_engine_run run;
    run.used = e;
    run.r = fakes::compute_levels(res, g, 0, run.log, options_of(e));
    return run;
  }
  template <typename graph_type>
  static stats update(const dyng::resources& res, graph_type& g,
                      const dyng::edge_batch_view<std::int32_t, dyng::unweighted>& batch,
                      three_engine_run& run) {
    const stats s =
        fw::update_one<fakes::levels_problem>(res, g, batch, run.r, run.log, options_of(run.used));
    if (kind == lean_engine::broken && run.used == dyng::engine::lean && run.r.level.size() > 1) {
      run.r.level[1] += 1;  // a lean engine with a bug
    }
    return s;
  }
  template <typename graph_type>
  static snapshot take(const dyng::resources& /*res*/, const three_engine_run& run) {
    return run.r.level;
  }
};

template <lean_engine kind>
struct three_engine_case {
  using traits = three_engine_traits<kind>;
  using graph_type = graph_t;
};

/// C4's comparison of the fused engine with `other` on the sequential backend.
template <lean_engine kind>
bool fused_agrees_with(dyng::engine other) {
  return dyng::conformance::kit_detail::engines_agree<three_engine_case<kind>>(
      {dyng::backend::sequential}, other);
}

bool lean_engine_agrees_on_sequential_with_a_broken_one() {
  return fused_agrees_with<lean_engine::broken>(dyng::engine::lean);
}

TEST(ConformanceKit, C4ComparesAThirdEngine) {
  EXPECT_TRUE(fused_agrees_with<lean_engine::correct>(dyng::engine::operators));
  EXPECT_TRUE(fused_agrees_with<lean_engine::correct>(dyng::engine::lean))
      << "C4 did not compare: the fake has a lean engine on the sequential backend";
}

TEST(ConformanceKit, C4FailsWhenTheThirdEngineDisagrees) {
  // The comparison with the operators engine does not see the broken lean engine; the one with
  // the lean engine must.
  EXPECT_TRUE(fused_agrees_with<lean_engine::broken>(dyng::engine::operators));
  EXPECT_NONFATAL_FAILURE((void)lean_engine_agrees_on_sequential_with_a_broken_one(),
                          "same<traits>(fused->take(), operators->take())");
}

TEST(ConformanceKit, C4LeavesOutAMissingThirdEngine) {
  EXPECT_FALSE(fused_agrees_with<lean_engine::missing>(dyng::engine::lean))
      << "compute() refuses engine::lean: there is nothing to compare";
  EXPECT_TRUE(fused_agrees_with<lean_engine::missing>(dyng::engine::operators));
}

}  // namespace
