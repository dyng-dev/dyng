// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file graph_threads_test.cpp
 * @brief The calls of a graph on cuda are finished when they return (`@sync`), also when they
 *        throw, and a host thread that made one of them can end (ADR 0133).
 *
 * Every kind of commit is covered: the host apply (a graph with weights), the device merge of set
 * batches (no weights), and the vertex batches of slotted and of slack rows on the device. The
 * helpers and the kernel that goes in front of every call are those of support/thread_end.hpp.
 */
#include "graph/graph_impl.hpp"
#include "support/gtest_helpers.hpp"
#include "support/thread_end.hpp"

#include <dyng/core/array_view.hpp>
#include <dyng/core/resources.hpp>
#include <dyng/core/types.hpp>
#include <dyng/graph/edge_batch.hpp>
#include <dyng/graph/edge_list.hpp>
#include <dyng/graph/graph.hpp>
#include <dyng/graph/graph_properties.hpp>

#include <cuda_runtime_api.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace {

using dyng::graph_properties;
using dyng::resources;
using dyng::test::delay_every_allocation;
using dyng::test::delay_the_call;
using dyng::test::queue_spin;
using dyng::test::run_in_a_thread;

constexpr std::int32_t num_vertices = 64;

/// A kind of graph: how it is built, and batch number `step` of a stream that changes it.
struct weighted_kind {
  static constexpr const char* name = "weights, the host apply";
  using graph_t = dyng::graph<std::int32_t, std::int32_t, std::int32_t>;
  static graph_t build(const resources& res) {
    dyng::edge_list<std::int32_t, std::int32_t> list;
    list.num_vertices = num_vertices;
    list.num_weights = 1;
    for (std::int32_t v = 0; v < num_vertices; ++v)
      list.add_edge(v, (v + 1) % num_vertices, {v + 1});
    return graph_t::from_edges(res, list.view(), graph_properties::mosp_compatible());
  }
  static auto batch(int step) {
    dyng::edge_batch<std::int32_t, std::int32_t> b;
    b.insert_edge(step % num_vertices, (step + 9) % num_vertices, {3});
    return b;
  }
};

struct set_kind {
  static constexpr const char* name = "no weights, the device merge";
  using graph_t = dyng::graph<std::int32_t, std::int32_t, dyng::unweighted>;
  static graph_t build(const resources& res) {
    dyng::edge_list<std::int32_t, dyng::unweighted> list;
    list.num_vertices = num_vertices;
    for (std::int32_t v = 0; v < num_vertices; ++v) list.add_edge(v, (v + 1) % num_vertices);
    return graph_t::from_edges(res, list.view(), graph_properties::cycle_enum_compatible());
  }
  static auto batch(int step) {
    dyng::edge_batch<std::int32_t, dyng::unweighted> b;
    b.insert_edge(step % num_vertices, (step + 9) % num_vertices);
    b.delete_edge((step + 5) % num_vertices, (step + 6) % num_vertices);
    return b;
  }
};

template <dyng::row_layout layout>
struct vertex_kind {
  static constexpr const char* name = layout == dyng::row_layout::slack
                                          ? "slack rows, vertex batches"
                                          : "slotted rows, vertex batches";
  using graph_t = dyng::graph<std::int32_t, std::int32_t, float>;
  static graph_t build(const resources& res) {
    graph_properties props;
    props.directed = false;
    props.layout = layout;
    props.order = dyng::row_order::append;
    props.parallel_edges = dyng::multi_edges::allow;
    props.semantics = dyng::batch_semantics::net_effect();
    const std::vector<std::int32_t> capacity(num_vertices, 8);
    return graph_t::with_capacity(res, num_vertices, dyng::host_view(capacity), props);
  }
  /// Two vertices and an edge between them; when every id is used, the edge once more.
  static auto batch(int step) {
    dyng::edge_batch<std::int32_t, float> b;
    const std::int32_t v = 2 * step % num_vertices;
    if (step < num_vertices / 2) {
      b.insert_vertex(v);
      b.insert_vertex(v + 1);
    }
    b.insert_edge(v, v + 1, {0.5F});
    return b;
  }
};

/// One call on a graph. The thread that makes it gets `res`.
template <typename graph_t>
struct call {
  const char* name;
  std::function<void(const resources& res, graph_t& g)> run;
};

template <typename kind>
class GraphThreads : public ::testing::Test {
 protected:
  using graph_t = typename kind::graph_t;

  void SetUp() override {
    DYNG_SKIP_IF_NO_CUDA();
  }

  /// A graph with rows on the device; nothing of it is under way.
  static graph_t make(const resources& res) {
    graph_t g = kind::build(res);
    (void)g.apply(res, kind::batch(0).view());
    if (g.properties().layout == dyng::row_layout::compact) {
      (void)dyng::detail::graph_access::device_out(res, g);
    }
    res.synchronize();
    return g;
  }

  /// What support/thread_end.hpp calls: a graph, and then the call on it.
  static auto prepare(const call<graph_t>& c) {
    return [c](const resources& res) -> std::function<void()> {
      auto g = std::make_shared<graph_t>(make(res));
      return [g, c, &res] { c.run(res, *g); };
    };
  }

  static std::vector<call<graph_t>> calls() {
    return {
        {"build", [](const resources& res, graph_t& /*g*/) { (void)kind::build(res); }},
        {"apply",
         [](const resources& res, graph_t& g) { (void)g.apply(res, kind::batch(1).view()); }},
        {"reserve", [](const resources& res, graph_t& g) { g.reserve(res, 5000); }},
        {"clone", [](const resources& res, graph_t& g) { (void)g.clone(res); }},
        {"to_csr", [](const resources& res, graph_t& g) { (void)g.to_csr(res); }},
        {"check_integrity", [](const resources& res, graph_t& g) { g.check_integrity(res); }},
    };
  }
};

using kinds = ::testing::Types<weighted_kind, set_kind, vertex_kind<dyng::row_layout::slotted>,
                               vertex_kind<dyng::row_layout::slack>>;
TYPED_TEST_SUITE(GraphThreads, kinds, dyng::test::type_index_name);

TYPED_TEST(GraphThreads, ACallIsFinishedWhenItReturns) {
  for (const auto& c : this->calls()) {
    SCOPED_TRACE(std::string(TypeParam::name) + ": " + c.name);
    EXPECT_EQ(delay_the_call(this->prepare(c)), "");
    EXPECT_EQ(delay_every_allocation(this->prepare(c), false), "");
  }
}

TYPED_TEST(GraphThreads, ACallThatThrowsIsFinishedToo) {
  for (const auto& c : this->calls()) {
    SCOPED_TRACE(std::string(TypeParam::name) + ": " + c.name);
    EXPECT_EQ(delay_every_allocation(this->prepare(c), true), "");
  }
}

// What a program sees that makes a thread for every batch.
TYPED_TEST(GraphThreads, AThreadEndsAfterItsBatch) {
  const resources res = resources::cuda(0);
  auto g = this->make(res);
  for (int i = 1; i <= 40 && !this->HasFailure(); ++i) {
    run_in_a_thread(std::string(TypeParam::name) + ", thread " + std::to_string(i), [&] {
      // Every other thread has work of its own in front of the batch.
      if (i % 2 == 0) queue_spin(cudaStreamPerThread);
      (void)g.apply(res, TypeParam::batch(i).view());
    });
  }
  g.check_integrity(res);
}

}  // namespace
