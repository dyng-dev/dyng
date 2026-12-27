// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file hypergraph_threads_test.cpp
 * @brief The calls of a hypergraph on cuda are finished when they return (`@sync`), also when they
 *        throw, and a host thread that made one of them can end.
 *
 * The second part needs the first where the core does not wait for a thread that ends (ADR 0133). A
 * kernel that spins goes in front of every call and of each of its device allocations
 * (support/thread_end.hpp), so whatever the call queues behind it is still under way unless the call
 * waits.
 */
#include "hypergraph/hypergraph_support.hpp"
#include "support/gtest_helpers.hpp"
#include "support/thread_end.hpp"

#include <dyng/core/resources.hpp>
#include <dyng/core/stream.hpp>
#include <dyng/hypergraph/hypergraph.hpp>

#include <cuda_runtime_api.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace {

using dyng::hypergraph_properties;
using dyng::hypergraph_storage;
using dyng::line_graph_policy;
using dyng::resources;
using dyng::test::call_and_look;
using dyng::test::delay_every_allocation;
using dyng::test::delay_the_call;
using dyng::test::delaying_resource;
using dyng::test::is_finished;
using dyng::test::queue_spin;
using dyng::test::run_in_a_thread;
using dyng::test::hyper::rows;
using dyng::test::hyper::test_batch;
using hgraph = dyng::hypergraph<std::int32_t, std::int32_t>;

/// A hypergraph of 60 hyperedges over 40 vertices.
rows small_rows() {
  rows out;
  for (std::int32_t i = 0; i < 60; ++i) out.push_back({i % 40, (i * 7 + 1) % 40});
  for (auto& row : out) {
    if (row[0] == row[1]) row.pop_back();
  }
  return out;
}

hgraph build(const resources& res, const hypergraph_properties& props) {
  const rows initial = small_rows();
  const std::vector<std::int32_t> weights(initial.size(), 3);
  return hgraph::from_hyperedges(
      res, dyng::test::hyper::list_of<std::int32_t>(40, initial, weights).view(), props);
}

/// Five hyperedges go and six come.
dyng::hyperedge_batch<std::int32_t, std::int32_t> small_batch() {
  test_batch b;
  b.deletions = {1, 5, 9, 30, 44};
  for (std::int32_t i = 0; i < 6; ++i) {
    b.insertions.push_back({i, i + 9, i + 21});
    b.weights.push_back(i + 1);
  }
  return dyng::test::hyper::batch_of<std::int32_t>(b);
}

/// The kinds of hypergraphs on cuda.
struct kind {
  const char* name;
  hypergraph_storage storage;
  line_graph_policy line_graph;

  [[nodiscard]] hypergraph_properties props() const {
    hypergraph_properties p;
    p.storage = storage;
    p.line_graph = line_graph;
    return p;
  }
  /// A hypergraph of this kind; nothing of it is under way.
  [[nodiscard]] hgraph make(const resources& res) const {
    hgraph h = build(res, props());
    if (line_graph == line_graph_policy::automatic) (void)h.h2h();
    res.synchronize();
    return h;
  }
};

constexpr kind kinds[] = {
    {"escher, sorted_merge", hypergraph_storage::escher, line_graph_policy::sorted_merge},
    {"escher, none", hypergraph_storage::escher, line_graph_policy::none},
    {"slack_csr, none", hypergraph_storage::slack_csr, line_graph_policy::none},
    {"slack_csr, automatic", hypergraph_storage::slack_csr, line_graph_policy::automatic},
    {"slack_csr, slack_csr", hypergraph_storage::slack_csr, line_graph_policy::slack_csr},
};

/// One call on a hypergraph. The thread that makes it gets `res`.
struct call {
  const char* name;
  std::function<void(const resources& res, hgraph& h)> run;
  bool always = false;  ///< puts work on the stream of its thread whether or not it takes memory
};

std::vector<call> calls_of(const kind& k) {
  std::vector<call> calls = {
      {"from_hyperedges",
       [k](const resources& res, hgraph& /*h*/) { (void)build(res, k.props()); }},
      {"clone", [](const resources& res, hgraph& h) { (void)h.clone(res); }},
      {"h2v", [](const resources& /*res*/, hgraph& h) { (void)h.h2v(); }},
      {"v2h", [](const resources& /*res*/, hgraph& h) { (void)h.v2h(); }},
      {"to_hyperedge_list",
       [](const resources& res, hgraph& h) { (void)h.to_hyperedge_list(res); }},
      {"check_integrity", [](const resources& res, hgraph& h) { h.check_integrity(res); }},
      {"apply", [](const resources& res, hgraph& h) { (void)h.apply(res, small_batch().view()); },
       true},
  };
  if (k.line_graph != line_graph_policy::none) {
    calls.push_back({"h2h", [](const resources& /*res*/, hgraph& h) { (void)h.h2h(); }});
  }
  return calls;
}

/// What support/thread_end.hpp calls: a hypergraph of kind `k`, and then the call on it.
auto prepare(const kind& k, const call& c) {
  return [k, c](const resources& res) -> std::function<void()> {
    auto h = std::make_shared<hgraph>(k.make(res));
    return [h, c, &res] { c.run(res, *h); };
  };
}

class HypergraphThreads : public ::testing::Test {
 protected:
  void SetUp() override {
    DYNG_SKIP_IF_NO_CUDA();
  }
};

TEST_F(HypergraphThreads, ACallIsFinishedWhenItReturns) {
  for (const kind& k : kinds) {
    for (const call& c : calls_of(k)) {
      SCOPED_TRACE(std::string(k.name) + ": " + c.name);
      EXPECT_EQ(delay_the_call(prepare(k, c), c.always), "");
      EXPECT_EQ(delay_every_allocation(prepare(k, c), false), "");
    }
  }
}

TEST_F(HypergraphThreads, ACallThatThrowsIsFinishedToo) {
  for (const kind& k : kinds) {
    for (const call& c : calls_of(k)) {
      SCOPED_TRACE(std::string(k.name) + ": " + c.name);
      EXPECT_EQ(delay_every_allocation(prepare(k, c), true), "");
    }
  }
}

// A hypergraph whose stream is not the one of the call, as when it was built on a stream of the
// caller and a thread changes it through a handle of its own: the call is finished on both.
TEST_F(HypergraphThreads, ACallIsFinishedOnTheStreamOfTheHypergraphToo) {
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
  for (const kind& k : kinds) {
    bool failed = true;
    for (long long allocation = -1; failed && !HasFailure(); ++allocation) {
      SCOPED_TRACE(std::string(k.name) + ", failing allocation " + std::to_string(allocation));
      delaying_resource memory(0);
      resources own = resources::cuda(0, dyng::stream_ref(stream));
      resources res = resources::cuda(0);
      own.set_memory_resource(memory);
      res.set_memory_resource(memory);
      hgraph h = k.make(own);
      memory.delay_after(allocation, true);  // -1: none
      queue_spin(stream);
      queue_spin(cudaStreamPerThread);
      EXPECT_EQ(call_and_look([&] { (void)h.apply(res, small_batch().view()); }, true,
                              [] { return true; }),
                "");
      EXPECT_TRUE(is_finished(stream)) << "work is under way on the hypergraph's stream";
      failed = allocation < 0 || memory.reached();
      memory.delay_after(-1, false);
    }
  }
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

// What a program sees that makes a thread for every batch.
TEST_F(HypergraphThreads, AThreadEndsAfterItsBatch) {
  const resources res = resources::cuda(0);
  constexpr int threads = 40;
  for (const kind& k : kinds) {
    SCOPED_TRACE(k.name);
    hgraph h = k.make(res);
    for (int i = 0; i < threads && !HasFailure(); ++i) {
      run_in_a_thread(std::string(k.name) + ", thread " + std::to_string(i), [&] {
        // Every other thread has work of its own in front of the batch.
        if (i % 2 == 0) queue_spin(cudaStreamPerThread);
        test_batch b;
        b.insertions = {{0, 1 + i % 39}};
        b.weights = {2};
        (void)h.apply(res, dyng::test::hyper::batch_of<std::int32_t>(b).view());
      });
    }
  }
}

}  // namespace
