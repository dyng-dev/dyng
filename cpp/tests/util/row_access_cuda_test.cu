// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file row_access_cuda_test.cu
 * @brief The row accessor of the lean engines (util/row_access.cuh) in device kernels: the checks of
 *        row_access_test.cpp with the arrays in device memory, against the same host model
 *        (row_access_model.hpp); and marked_compact_rows over the arrays that the device apply of a
 *        set batch leaves beside a resident graph.
 */
#include "graph/graph_impl.hpp"
#include "operators/cuda_execution.cuh"
#include "util/row_access.cuh"
#include "util/row_access_model.hpp"

#include <dyng/core/buffer.hpp>
#include <dyng/core/resources.hpp>
#include <dyng/graph/edge_batch.hpp>
#include <dyng/graph/edge_list.hpp>
#include <dyng/graph/graph.hpp>
#include <dyng/graph/graph_properties.hpp>

#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <set>
#include <utility>
#include <vector>

namespace {

namespace detail = dyng::detail;
using detail::row_pass;

bool have_device() {
  int devices = 0;
  return cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0;
}

/// The device as the place of the arrays and of the work (host_place's twin).
class device_place {
 public:
  /// The pointer a rows type reads a vector through: a copy in device memory.
  template <typename value_t>
  const value_t* operator()(const std::vector<value_t>& values) {
    auto copy = std::make_shared<dyng::buffer<value_t>>(res_, values.size());
    exec_.upload(copy->data(), values.data(), static_cast<std::int64_t>(values.size()));
    const value_t* const data = copy->data();
    copies_.push_back(std::move(copy));
    return data;
  }

  /// Runs `ask(out)(i)` for i in [0, n) in a kernel and returns the n answers.
  template <typename answer_t, typename ask_t>
  std::vector<answer_t> answers(std::size_t n, ask_t ask) {
    dyng::buffer<answer_t> out(res_, n);
    exec_.for_each(static_cast<std::int64_t>(n), ask(out.data()));
    std::vector<answer_t> host(n);
    exec_.download(host.data(), out.data(), static_cast<std::int64_t>(n));
    return host;
  }

 private:
  dyng::resources res_ = dyng::resources::cuda();
  dyng::detail::operators::cuda_exec exec_{res_};
  std::vector<std::shared_ptr<void>> copies_;
};

template <typename rows_t>
class RowAccess : public ::testing::Test {};
TYPED_TEST_SUITE(RowAccess, dyng::test::rows_under_test, dyng::test::rows_type_name);

TYPED_TEST(RowAccess, RandomRowsEqualTheModel) {
  if (!have_device()) GTEST_SKIP() << "no CUDA device";
  device_place place;
  dyng::test::expect_random_rows_equal_the_model<TypeParam>(place);
}

TEST(RowPositions, OffsetsPast32Bits) {
  if (!have_device()) GTEST_SKIP() << "no CUDA device";
  device_place place;
  dyng::test::expect_offsets_past_32_bits<std::int64_t>(place);
  dyng::test::expect_offsets_past_32_bits<std::uint64_t>(place);
}

TEST(RowPositions, SearchesAtHighPositions) {
  if (!have_device()) GTEST_SKIP() << "no CUDA device";
  device_place place;
  // begin + end does not fit into 32 bits here.
  dyng::test::expect_searches_from<std::uint32_t>(place, 3000000000U);
  dyng::test::expect_searches_from<std::int64_t>(place, (std::int64_t{1} << 40) + 3);
  dyng::test::expect_searches_from<std::uint64_t>(place, (std::uint64_t{1} << 32) - 1500);
}

/// Edges as the edge lists and batches of a graph with 32-bit ids take them.
template <typename add_t>
void add_edges(const dyng::test::id_pairs& edges, add_t&& add) {
  for (const auto& [u, v] : edges) {
    add(static_cast<std::int32_t>(u), static_cast<std::int32_t>(v));
  }
}

/// A chain of random set batches on one resident graph. In each update the deletion pass reads
/// mark_normalized_deletions() over G_t and the insertion pass device_graph::insertion_ids of
/// G_{t+1}; both must show the graphs before and after the batch. A twin on the host gives them.
template <typename edge_t>
void expect_device_batches_show_the_graphs() {
  using graph_type = dyng::graph<std::int32_t, edge_t, dyng::unweighted>;
  using rows_type = detail::marked_compact_rows<std::int32_t, edge_t>;
  const dyng::resources cuda = dyng::resources::cuda();
  const dyng::resources host = dyng::resources::sequential();
  const auto props = dyng::graph_properties::cycle_enum_compatible();
  std::int64_t again = 0;
  for (const std::uint64_t seed : dyng::test::test_seeds(1222, 8)) {
    SCOPED_TRACE(dyng::test::seed_trace(seed));
    std::mt19937_64 rng(seed);
    std::set<std::pair<std::int64_t, std::int64_t>> edges;
    for (int i = 0; i < 400; ++i) {
      edges.emplace(rng() % 40, rng() % 40);
    }
    dyng::edge_list<std::int32_t, dyng::unweighted> list;
    list.num_vertices = 40;
    add_edges({edges.begin(), edges.end()},
              [&](std::int32_t u, std::int32_t v) { list.add_edge(u, v); });
    graph_type g = graph_type::from_edges(cuda, list.view(), props);
    graph_type twin = graph_type::from_edges(host, list.view(), props);
    (void)detail::graph_access::device_out(cuda, g);  // resident: the batches are merged there
    for (int step = 0; step < 5; ++step) {
      SCOPED_TRACE(step);
      device_place place;
      const dyng::test::id_rows before = dyng::test::rows_of(twin.to_csr(host));
      const dyng::test::requested_batch request = dyng::test::random_request(before, rng);
      dyng::edge_batch<std::int32_t, dyng::unweighted> batch;
      add_edges(request.deletions,
                [&](std::int32_t u, std::int32_t v) { batch.delete_edge(u, v); });
      add_edges(request.insertions,
                [&](std::int32_t u, std::int32_t v) { batch.insert_edge(u, v); });
      const dyng::test::model_batch model = dyng::test::normalized(before, request);

      detail::normalized_batch<std::int32_t> normalized;
      detail::apply_delta<std::int32_t> delta;
      detail::graph_access::normalize(cuda, g, batch.view(), normalized);
      {
        const auto& d = detail::graph_access::device_out(cuda, g);
        const std::int32_t* const deleted = detail::mark_normalized_deletions(cuda, d, normalized);
        const auto pass = dyng::test::pass_of(model, row_pass::deletion);
        dyng::test::expect_equals_the_model(
            place, rows_type{d.out_row_ptr.data(), d.out_col_ind.data(), deleted}, pass,
            dyng::test::begins_of(pass.rows));
      }
      const dyng::apply_summary summary =
          detail::graph_access::apply(cuda, g, batch.view(), &delta, &normalized);
      twin.apply(host, batch.view());
      {
        const auto& d = detail::graph_access::device_out(cuda, g);
        ASSERT_GE(d.insertion_ids.size(), static_cast<std::size_t>(d.num_edges));
        const auto pass = dyng::test::pass_of(model, row_pass::insertion);
        EXPECT_EQ(pass.new_graph, dyng::test::rows_of(twin.to_csr(host)));
        dyng::test::expect_equals_the_model(
            place, rows_type{d.out_row_ptr.data(), d.out_col_ind.data(), d.insertion_ids.data()},
            pass, dyng::test::begins_of(pass.rows));
      }
      EXPECT_EQ(summary.cancelled_pairs, dyng::test::inserted_again(model));
      again += summary.cancelled_pairs;
    }
  }
  EXPECT_GT(again, 0) << "no batch deleted an edge and inserted it again";
}

TEST(RowPasses, DeviceBatchesShowTheGraphsBeforeAndAfterThem) {
  if (!have_device()) GTEST_SKIP() << "no CUDA device";
  expect_device_batches_show_the_graphs<std::int32_t>();
  expect_device_batches_show_the_graphs<std::int64_t>();
}

/// A graph with a weight column is applied on the host and uploaded: the insertion pass has no
/// change ids, and an engine makes its marks itself.
TEST(RowPasses, AWeightedGraphHasNoInsertionIds) {
  if (!have_device()) GTEST_SKIP() << "no CUDA device";
  using graph_type = dyng::graph<std::int32_t, std::int32_t, std::int32_t>;
  const dyng::resources cuda = dyng::resources::cuda();
  dyng::edge_list<std::int32_t, std::int32_t> list;
  list.num_vertices = 3;
  list.num_weights = 1;
  list.add_edge(0, 1, {5});
  list.add_edge(1, 2, {7});
  dyng::graph_properties props = dyng::graph_properties::cycle_enum_compatible();  // as sets
  props.num_weights = 1;
  graph_type g = graph_type::from_edges(cuda, list.view(), props);
  (void)detail::graph_access::device_out(cuda, g);
  dyng::edge_batch<std::int32_t, std::int32_t> batch(1);
  batch.insert_edge(0, 2, {1});
  g.apply(cuda, batch.view());
  EXPECT_EQ(detail::graph_access::device_out(cuda, g).num_edges, 3);
  EXPECT_TRUE(detail::graph_access::device_out(cuda, g).insertion_ids.empty());
}

}  // namespace
