// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file parts_kit_test.cpp
 * @brief The kit's checks C13 and C14 on an algorithm that runs on parts: the split BFS of the
 *        framework tests (framework/split_bfs.hpp), against dynamic_bfs on one device and the
 *        oracle of its traits. This file is also the test of C15: it is linked with a copy of the
 *        engine for every planted error, and must fail then (CTests parts.mutation.<name>).
 */
#include "conformance/conformance.hpp"
#include "framework/parts.hpp"
#include "framework/split_bfs.hpp"

#include <dyng/core/resources.hpp>
#include <dyng/graph/edge_batch.hpp>
#include <dyng/graph/graph.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <utility>
#include <vector>

namespace dyng::conformance {

// C0-C12 run on dynamic_bfs itself (its own conformance executable).
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(conformance);

namespace {

/// The traits of dynamic_bfs, whose result is the levels, with the split BFS as its run on parts.
struct split_bfs_traits : test_traits<tags::dynamic_bfs> {
  template <typename graph_t>
  class parts_run {
   public:
    parts_run(const std::vector<int>& devices, const detail::framework::part_options& options,
              graph_t g)
        : group_(resources::cuda(), devices, options), bfs_(group_, std::move(g)) {}

    void step(const edge_batch_view<typename graph_t::vertex_type, typename graph_t::weight_type>&
                  batch) {
      bfs_.update(batch);
    }
    void poison_scratch() {
      group_.poison_scratch();
    }
    snapshot take() {
      return bfs_.engine().levels();
    }
    std::vector<detail::framework::part_violation> violations() {
      return group_.violations();
    }
    std::vector<detail::framework::part_counters> counters() {
      return group_.counters();
    }

   private:
    detail::framework::part_group group_;
    test::split_bfs<graph_t> bfs_;
  };
};

template <typename graph_t>
struct split_bfs_case {
  using traits = split_bfs_traits;
  using graph_type = graph_t;
};

template <typename case_t>
class PartsKit : public ::testing::Test {};
using split_bfs_cases =
    ::testing::Types<split_bfs_case<graph<std::int32_t, std::int32_t, std::int32_t>>,
                     split_bfs_case<graph<std::int32_t, std::int64_t, std::int32_t>>>;
TYPED_TEST_SUITE(PartsKit, split_bfs_cases, case_name);

// Both fail if nothing was compared.
TYPED_TEST(PartsKit, C13_PartsAgree) {
  kit_detail::check_on_parts<TypeParam>(kit_detail::parts_agree<TypeParam>);
}

TYPED_TEST(PartsKit, C14_NoUndeclaredReads) {
  kit_detail::check_on_parts<TypeParam>(kit_detail::no_undeclared_reads<TypeParam>);
}

}  // namespace
}  // namespace dyng::conformance
