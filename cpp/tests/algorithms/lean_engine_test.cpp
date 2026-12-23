// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file lean_engine_test.cpp
 * @brief engine::lean as the cuda_engine option of every algorithm that has the option (sssp,
 *        mosp, cycle_count, triad_count, label_propagation, hyper_sssp):
 *
 *   - an algorithm without a lean engine (all but cycle_count, whose engine has its own suite:
 *     cycle_count/cycle_count_lean_test.cpp) refuses it on the cuda backend: compute() and update()
 *     throw a not_supported_error that names
 *     the call, the algorithm and the engines that exist, before anything changes: the graph, its
 *     version, and the bytes, the version and the usability of every result, in dyng::update()
 *     of several results also of those that did not ask for it. set_options() accepts it. The
 *     same batch then works with engine::automatic and gives what a fresh compute() gives. A
 *     result that runs its lean engine shares a batch with a result of another algorithm;
 *   - the host backends ignore the option: the results and the engine that ran are those of
 *     engine::automatic;
 *   - a value outside the enumeration is an invalid_argument_error wherever the algorithm reads the
 *     value: on every backend for the algorithms that check their options, on cuda for the others,
 *     except in compute() of label_propagation, which is the same on every engine.
 *
 * Compiled twice, as the suites of the algorithms (support/gtest_helpers.hpp: the host backends,
 * and with DYNG_TEST_CUDA=1 the cuda backend); each algorithm's part is compiled when the
 * algorithm is built (DYNG_ALGORITHM_<NAME>, a subset build of DYNG_ALGORITHMS). An algorithm that
 * gets a lean engine leaves refusing_cases and gets tests of the engine.
 */
#include "support/gtest_helpers.hpp"

#include <dyng/core/array_view.hpp>
#include <dyng/core/backend.hpp>
#include <dyng/core/error.hpp>
#include <dyng/core/registry.hpp>
#include <dyng/core/resources.hpp>
#include <dyng/core/types.hpp>
#include <dyng/graph/edge_batch.hpp>
#include <dyng/graph/edge_list.hpp>
#include <dyng/graph/graph.hpp>
#include <dyng/graph/graph_properties.hpp>
#include <dyng/hypergraph/hyperedge_batch.hpp>
#include <dyng/hypergraph/hyperedge_list.hpp>
#include <dyng/hypergraph/hypergraph.hpp>
#include <dyng/hypergraph/hypergraph_properties.hpp>
#include <dyng/update.hpp>
#if defined(DYNG_ALGORITHM_CYCLE_COUNT)
#include <dyng/cycle_count.hpp>
#endif
#if defined(DYNG_ALGORITHM_HYPER_SSSP)
#include <dyng/hyper_sssp.hpp>
#endif
#if defined(DYNG_ALGORITHM_LABEL_PROPAGATION)
#include <dyng/label_propagation.hpp>
#endif
#if defined(DYNG_ALGORITHM_MOSP)
#include <dyng/mosp.hpp>
#endif
#if defined(DYNG_ALGORITHM_SSSP)
#include <dyng/sssp.hpp>
#endif
#if defined(DYNG_ALGORITHM_TRIAD_COUNT)
#include <dyng/triad_count.hpp>
#endif

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {

using dyng::backend;
using dyng::engine;
using dyng::host_view;
using dyng::resources;
using dyng::test::host_copy;

/// What a result holds, as integers (floats by their bits): equal snapshots are equal bytes.
using snapshot = std::vector<std::int64_t>;

/// Appends a view (any memory space) to a snapshot.
template <typename view_t>
void append(snapshot& out, const view_t& view) {
  for (const auto x : host_copy(view)) {
    out.push_back(static_cast<std::int64_t>(x));
  }
}

using weighted_graph = dyng::graph<std::int32_t, std::int32_t, std::int32_t>;

/// A small weighted graph with a cycle, in-edges stored and rows sorted (what sssp, mosp and
/// cycle_count need), two weights per edge (mosp's objectives).
weighted_graph small_graph(const resources& res) {
  dyng::edge_list<std::int32_t, std::int32_t> list;
  list.num_vertices = 6;
  list.num_weights = 2;
  list.add_edge(0, 1, {4, 1});
  list.add_edge(0, 2, {1, 5});
  list.add_edge(1, 3, {2, 2});
  list.add_edge(2, 1, {1, 1});
  list.add_edge(2, 3, {7, 1});
  list.add_edge(3, 0, {3, 3});
  list.add_edge(3, 4, {2, 6});
  dyng::graph_properties props;
  props.store_transposed = true;
  return weighted_graph::from_edges(res, list.view(), props);
}

/// A batch that moves the distances, the trees and the cycle counts of small_graph().
dyng::edge_batch<std::int32_t, std::int32_t> small_graph_batch() {
  dyng::edge_batch<std::int32_t, std::int32_t> b(2);
  b.delete_edge(2, 1);
  b.insert_edge(4, 5, {1, 1});
  b.insert_edge(4, 0, {1, 2});
  b.insert_edge(0, 3, {5, 1});
  return b;
}

/// The members shared by the cases on small_graph().
struct small_graph_case {
  using container = weighted_graph;  ///< the container
  static container make(const resources& res) {
    return small_graph(res);
  }
  static auto batch() {
    return small_graph_batch();
  }
  static std::int64_t size_of(const container& g) {
    return g.num_edges();
  }
};

#if defined(DYNG_ALGORITHM_SSSP)
struct sssp_case : small_graph_case {
  static constexpr const char* name = "sssp";
  [[maybe_unused]] static constexpr const char* alternatives =
      "engine::automatic, engine::fused or engine::operators";
  static constexpr bool checks_values = false;  ///< the host backends ignore the option
  static constexpr bool compute_checks = true;  ///< compute() on cuda
  using result = dyng::sssp::result<std::int32_t>;
  static result compute(const resources& res, const container& g, engine e) {
    dyng::sssp::options opt;
    opt.cuda_engine = e;
    return dyng::sssp::compute(res, g, 0, opt);
  }
  template <typename batch_t>
  static auto update(const resources& res, container& g, const batch_t& b, result& r) {
    return dyng::sssp::update(res, g, b.view(), r);
  }
  static snapshot take(const result& r) {
    snapshot out;
    append(out, r.distances());
    append(out, r.parents());
    return out;
  }
};
#endif

#if defined(DYNG_ALGORITHM_MOSP)
struct mosp_case : small_graph_case {
  static constexpr const char* name = "mosp";
  [[maybe_unused]] static constexpr const char* alternatives =
      "engine::automatic, engine::fused or engine::operators";
  static constexpr bool checks_values = false;
  static constexpr bool compute_checks = true;
  using result = dyng::mosp::result<std::int32_t>;
  static result compute(const resources& res, const container& g, engine e) {
    dyng::mosp::options opt;
    opt.cuda_engine = e;
    return dyng::mosp::compute(res, g, 0, opt);
  }
  template <typename batch_t>
  static auto update(const resources& res, container& g, const batch_t& b, result& r) {
    return dyng::mosp::update(res, g, b.view(), r);
  }
  static snapshot take(const result& r) {
    snapshot out;
    for (int k = 0; k < r.num_objectives(); ++k) {
      append(out, r.distances(k));
      append(out, r.parents(k));
    }
    append(out, r.combined_distances());
    append(out, r.combined_parents());
    append(out, r.path_costs());
    return out;
  }
};
#endif

#if defined(DYNG_ALGORITHM_CYCLE_COUNT)
struct cycle_count_case : small_graph_case {
  static constexpr const char* name = "cycle_count";
  static constexpr bool checks_values = true;  ///< on every backend, compute() and set_options()
  static constexpr bool compute_checks = true;
  using result = dyng::cycle_count::result;
  static result compute(const resources& res, const container& g, engine e) {
    dyng::cycle_count::options opt;
    opt.max_length = 5;
    opt.cuda_engine = e;
    return dyng::cycle_count::compute(res, g, opt);
  }
  template <typename batch_t>
  static auto update(const resources& res, container& g, const batch_t& b, result& r) {
    return dyng::cycle_count::update(res, g, b.view(), r);
  }
  static snapshot take(const result& r) {
    snapshot out;
    append(out, r.counts());
    return out;
  }
};
#endif

#if defined(DYNG_ALGORITHM_TRIAD_COUNT)
struct triad_count_case {
  static constexpr const char* name = "triad_count";
  [[maybe_unused]] static constexpr const char* alternatives = "engine::automatic or engine::fused";
  static constexpr bool checks_values = true;
  static constexpr bool compute_checks = true;
  using container = dyng::hypergraph<std::int32_t, dyng::unweighted>;
  using result = dyng::triad_count::result;
  static container make(const resources& res) {
    dyng::hyperedge_list<std::int32_t, dyng::unweighted> list;
    list.num_vertices = 7;
    list.add_hyperedge({0, 1, 2});
    list.add_hyperedge({1, 2, 3});
    list.add_hyperedge({2, 3, 4});
    list.add_hyperedge({0, 4, 5});
    dyng::hypergraph_properties props;
    props.store_v2h = true;
    props.line_graph = dyng::line_graph_policy::sorted_merge;
    return container::from_hyperedges(res, list.view(), props);
  }
  static auto batch() {
    dyng::hyperedge_batch<std::int32_t, dyng::unweighted> b;
    b.delete_hyperedge(1);
    b.insert_hyperedge({2, 5, 6});
    b.insert_hyperedge({0, 1, 4});
    return b;
  }
  static std::int64_t size_of(const container& h) {
    return h.num_hyperedges();
  }
  static result compute(const resources& res, const container& h, engine e) {
    dyng::triad_count::options opt;
    opt.cuda_engine = e;
    return dyng::triad_count::compute(res, h, opt);
  }
  template <typename batch_t>
  static auto update(const resources& res, container& h, const batch_t& b, result& r) {
    return dyng::triad_count::update(res, h, b.view(), r);
  }
  static snapshot take(const result& r) {
    snapshot out;
    append(out, r.counts());
    return out;
  }
};
#endif

#if defined(DYNG_ALGORITHM_HYPER_SSSP)
struct hyper_sssp_case {
  static constexpr const char* name = "hyper_sssp";
  [[maybe_unused]] static constexpr const char* alternatives =
      "engine::automatic, engine::fused or engine::operators";
  static constexpr bool checks_values = true;
  static constexpr bool compute_checks = true;
  using container = dyng::hypergraph<std::int32_t, std::int32_t>;
  using result = dyng::hyper_sssp::result<std::int32_t>;
  static container make(const resources& res) {
    dyng::hyperedge_list<std::int32_t, std::int32_t> list;
    list.num_vertices = 8;
    list.add_hyperedge({0, 1}, 2);
    list.add_hyperedge({1, 2, 3}, 4);
    list.add_hyperedge({3, 4}, 1);
    list.add_hyperedge({4, 5, 6}, 3);
    dyng::hypergraph_properties props;
    props.storage = dyng::hypergraph_storage::slack_csr;
    props.line_graph = dyng::line_graph_policy::slack_csr;
    return container::from_hyperedges(res, list.view(), props);
  }
  static auto batch() {
    dyng::hyperedge_batch<std::int32_t, std::int32_t> b;
    b.delete_hyperedge(1);
    b.insert_hyperedge({1, 4, 7}, 1);
    return b;
  }
  static std::int64_t size_of(const container& h) {
    return h.num_hyperedges();
  }
  static result compute(const resources& res, const container& h, engine e) {
    dyng::hyper_sssp::options opt;
    opt.cuda_engine = e;
    return dyng::hyper_sssp::compute(res, h, 0, opt);
  }
  template <typename batch_t>
  static auto update(const resources& res, container& h, const batch_t& b, result& r) {
    return dyng::hyper_sssp::update(res, h, b.view(), r);
  }
  static snapshot take(const result& r) {
    snapshot out;
    append(out, r.hyperedge_distances());
    append(out, r.hyperedge_parents());
    return out;
  }
};
#endif

#if defined(DYNG_ALGORITHM_LABEL_PROPAGATION)
/// label_propagation with the schedule `rule`.
template <dyng::label_propagation::schedule rule>
struct label_propagation_case {
  static constexpr const char* name = "label_propagation";
  [[maybe_unused]] static constexpr const char* alternatives =
      "engine::automatic or engine::fused, or engine::operators with schedule::damped";
  static constexpr bool checks_values = false;
  static constexpr bool compute_checks = false;  ///< compute() is IrLP whatever the engine
  using container = dyng::graph<std::int32_t, std::int32_t, float>;
  using result = dyng::label_propagation::result<std::int32_t>;
  /// Two seeds and two unlabelled vertices between them; vertex 4 arrives with the batch.
  static container make(const resources& res) {
    dyng::graph_properties props;
    props.directed = false;
    props.layout = dyng::row_layout::slotted;
    props.order = dyng::row_order::append;
    props.parallel_edges = dyng::multi_edges::allow;
    props.semantics = dyng::batch_semantics::net_effect();
    const std::vector<std::int32_t> capacity = {2, 2, 4, 4, 2};
    container g = container::with_capacity(res, 5, host_view(capacity), props);
    dyng::edge_batch<std::int32_t, float> b;
    b.insert_vertex(0, 0);
    b.insert_vertex(1, 1);
    b.insert_vertex(2);
    b.insert_vertex(3);
    b.insert_edge(0, 2, {0.9F});
    b.insert_edge(1, 3, {0.9F});
    b.insert_edge(2, 3, {0.6F});
    (void)g.apply(res, b.view());
    return g;
  }
  static auto batch() {
    dyng::edge_batch<std::int32_t, float> b;
    b.insert_vertex(4);
    b.insert_edge(4, 2, {0.8F});
    b.insert_edge(4, 1, {0.7F});
    return b;
  }
  static std::int64_t size_of(const container& g) {
    return g.num_edges();
  }
  static result compute(const resources& res, const container& g, engine e) {
    dyng::label_propagation::options opt;
    opt.similarity_threshold = 0.5F;
    opt.tolerance = 1e-6F;
    opt.update_schedule = rule;
    opt.cuda_engine = e;
    const std::vector<std::int32_t> seeds = {0, 1};
    const std::vector<std::int8_t> labels = {0, 1};
    return dyng::label_propagation::compute(res, g, host_view(seeds), host_view(labels), opt);
  }
  template <typename batch_t>
  static auto update(const resources& res, container& g, const batch_t& b, result& r) {
    return dyng::label_propagation::update(res, g, b.view(), r);
  }
  static snapshot take(const result& r) {
    snapshot out;
    for (const float x : host_copy(r.labels())) {
      std::int32_t bits = 0;
      std::memcpy(&bits, &x, sizeof(bits));
      out.push_back(bits);
    }
    append(out, r.seed_labels());
    return out;
  }
  /// update() (DynLP) and compute() (IrLP) meet at one fixed point: the labels within a
  /// tolerance, not the bits.
  static ::testing::AssertionResult equal_to_fresh(const result& updated, const result& fresh) {
    const std::vector<float> a = host_copy(updated.labels());
    const std::vector<float> b = host_copy(fresh.labels());
    if (a.size() != b.size()) {
      return ::testing::AssertionFailure() << a.size() << " labels against " << b.size();
    }
    for (std::size_t v = 0; v < a.size(); ++v) {
      if (std::fabs(a[v] - b[v]) > 1e-3F) {
        return ::testing::AssertionFailure()
               << "the label of vertex " << v << ": " << a[v] << " against " << b[v];
      }
    }
    return ::testing::AssertionSuccess();
  }
};
using label_propagation_damped = label_propagation_case<dyng::label_propagation::schedule::damped>;
using label_propagation_in_place =
    label_propagation_case<dyng::label_propagation::schedule::in_place>;
#endif

/// Whether an updated result is what compute() gives on the same graph: the bytes, or the case's
/// own rule.
template <typename case_t, typename = void>
struct freshness {
  static ::testing::AssertionResult check(const typename case_t::result& updated,
                                          const typename case_t::result& fresh) {
    if (case_t::take(updated) == case_t::take(fresh)) {
      return ::testing::AssertionSuccess();
    }
    return ::testing::AssertionFailure() << case_t::name << ": update() differs from compute()";
  }
};
template <typename case_t>
struct freshness<case_t, std::void_t<decltype(&case_t::equal_to_fresh)>> {
  static ::testing::AssertionResult check(const typename case_t::result& updated,
                                          const typename case_t::result& fresh) {
    return case_t::equal_to_fresh(updated, fresh);
  }
};

/// The result with another engine in its options (result::set_options()).
template <typename result_t>
void ask_for(result_t& r, engine e) {
  auto opt = r.get_options();
  opt.cuda_engine = e;
  r.set_options(opt);
}

/// The backends of this executable that the case's algorithm has (the registry's list).
template <typename case_t>
std::vector<backend> backends_of() {
  const dyng::algorithm_info* info = dyng::find_algorithm(case_t::name);
  std::vector<backend> out;
  if (info == nullptr) {
    ADD_FAILURE() << case_t::name << " is not registered";
    return out;
  }
  for (const backend b : dyng::test::suite_backends()) {
    if (std::find(info->backends.begin(), info->backends.end(), b) != info->backends.end()) {
      out.push_back(b);
    }
  }
  return out;
}

/// The names of the typed cases.
struct case_names {
  template <typename case_t>
  static std::string GetName(int i) {  // NOLINT(readability-identifier-naming): gtest's name
#if defined(DYNG_ALGORITHM_LABEL_PROPAGATION)
    if (std::is_same_v<case_t, label_propagation_in_place>) {
      return "label_propagation_in_place";
    }
#endif
    (void)i;
    return case_t::name;
  }
};

/// A list of types without its first (the comma-free way to a list that starts at any case).
template <typename first_t, typename... rest_t>
struct cases_after {
  using type = ::testing::Types<rest_t...>;
};
/// Every algorithm with the option.
using all_cases = cases_after<void
#if defined(DYNG_ALGORITHM_SSSP)
                              ,
                              sssp_case
#endif
#if defined(DYNG_ALGORITHM_MOSP)
                              ,
                              mosp_case
#endif
#if defined(DYNG_ALGORITHM_CYCLE_COUNT)
                              ,
                              cycle_count_case
#endif
#if defined(DYNG_ALGORITHM_TRIAD_COUNT)
                              ,
                              triad_count_case
#endif
#if defined(DYNG_ALGORITHM_LABEL_PROPAGATION)
                              ,
                              label_propagation_damped, label_propagation_in_place
#endif
#if defined(DYNG_ALGORITHM_HYPER_SSSP)
                              ,
                              hyper_sssp_case
#endif
                              >::type;

#if defined(DYNG_TEST_CUDA) && DYNG_TEST_CUDA
/// The algorithms without a lean engine.
using refusing_cases = cases_after<void
#if defined(DYNG_ALGORITHM_SSSP)
                                   ,
                                   sssp_case
#endif
#if defined(DYNG_ALGORITHM_MOSP)
                                   ,
                                   mosp_case
#endif
#if defined(DYNG_ALGORITHM_TRIAD_COUNT)
                                   ,
                                   triad_count_case
#endif
#if defined(DYNG_ALGORITHM_LABEL_PROPAGATION)
                                   ,
                                   label_propagation_damped, label_propagation_in_place
#endif
#if defined(DYNG_ALGORITHM_HYPER_SSSP)
                                   ,
                                   hyper_sssp_case
#endif
                                   >::type;
#endif

template <typename case_t>
class LeanEngine : public ::testing::Test {
 protected:
  void SetUp() override {
    if (backends_of<case_t>().empty()) {
      GTEST_SKIP() << "no backend of " << case_t::name << " here (no CUDA device)";
    }
  }
};
TYPED_TEST_SUITE(LeanEngine, all_cases, case_names);

// A value outside the enumeration is an invalid_argument_error: from compute() and set_options() on
// every backend where the algorithm checks its options, and otherwise on cuda from compute() (not
// label_propagation's, which gives its usual result) and from an update before the commit. The host
// backends of the latter ignore the option altogether.
TYPED_TEST(LeanEngine, AnInvalidValueStaysAnInvalidArgument) {
  const auto invalid = static_cast<engine>(17);
  for (const backend b : backends_of<TypeParam>()) {
    if (!TypeParam::checks_values && b != backend::cuda) {
      continue;
    }
    SCOPED_TRACE(dyng::to_string(b));
    const resources res = dyng::test::make_resources(b, 4);
    auto g = TypeParam::make(res);
    auto r = TypeParam::compute(res, g, engine::automatic);
    const std::uint64_t version = g.version();
    const snapshot before = TypeParam::take(r);
    const auto batch = TypeParam::batch();
    if (TypeParam::compute_checks) {
      EXPECT_THROW((void)TypeParam::compute(res, g, invalid), dyng::invalid_argument_error);
    } else {
      EXPECT_EQ(TypeParam::take(TypeParam::compute(res, g, invalid)), before);
    }
    if (TypeParam::checks_values) {
      EXPECT_THROW(ask_for(r, invalid), dyng::invalid_argument_error);
      EXPECT_EQ(r.get_options().cuda_engine, engine::automatic);
    } else {
      ask_for(r, invalid);
      EXPECT_THROW((void)TypeParam::update(res, g, batch, r), dyng::invalid_argument_error);
      ask_for(r, engine::automatic);
    }
    EXPECT_EQ(g.version(), version);
    EXPECT_EQ(TypeParam::take(r), before);
    (void)TypeParam::update(res, g, batch, r);
    EXPECT_TRUE(freshness<TypeParam>::check(r, TypeParam::compute(res, g, engine::automatic)));
  }
}

#if defined(DYNG_TEST_CUDA) && DYNG_TEST_CUDA

/// Calls `f` and checks that it throws the refusal of `call` ("update", "compute").
template <typename case_t, typename function_t>
void expect_refused(const char* call, function_t&& f) {
  const std::string expected =
      std::string("dyng: ") + case_t::name + "::" + call + ": " + case_t::name +
      " has no lean engine on the cuda backend in this release; use " + case_t::alternatives;
  try {
    f();
    ADD_FAILURE() << case_t::name << "::" << call << " accepted engine::lean";
  } catch (const dyng::not_supported_error& e) {
    EXPECT_EQ(std::string(e.what()), expected);
  }
}

template <typename case_t>
class LeanEngineRefusal : public LeanEngine<case_t> {};
TYPED_TEST_SUITE(LeanEngineRefusal, refusing_cases, case_names);
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(LeanEngineRefusal);  // cycle_count alone

TYPED_TEST(LeanEngineRefusal, ComputeRefuses) {
  for (const backend b : backends_of<TypeParam>()) {
    const resources res = dyng::test::make_resources(b);
    auto g = TypeParam::make(res);
    const std::uint64_t version = g.version();
    const std::int64_t size = TypeParam::size_of(g);
    expect_refused<TypeParam>("compute", [&] { (void)TypeParam::compute(res, g, engine::lean); });
    EXPECT_EQ(g.version(), version);
    EXPECT_EQ(TypeParam::size_of(g), size);
    // The graph and the handle work as before.
    auto r = TypeParam::compute(res, g, engine::automatic);
    const auto batch = TypeParam::batch();
    (void)TypeParam::update(res, g, batch, r);
    EXPECT_TRUE(freshness<TypeParam>::check(r, TypeParam::compute(res, g, engine::automatic)));
  }
}

TYPED_TEST(LeanEngineRefusal, UpdateRefusesBeforeAnythingChanges) {
  for (const backend b : backends_of<TypeParam>()) {
    const resources res = dyng::test::make_resources(b);
    auto g = TypeParam::make(res);
    auto r = TypeParam::compute(res, g, engine::automatic);
    const std::uint64_t version = g.version();
    const std::int64_t size = TypeParam::size_of(g);
    const snapshot before = TypeParam::take(r);
    const auto batch = TypeParam::batch();
    EXPECT_NO_THROW(ask_for(r, engine::lean));  // refused by the next update, not here
    EXPECT_EQ(r.get_options().cuda_engine, engine::lean);
    for (int attempt = 0; attempt < 2; ++attempt) {  // a refusal leaves nothing behind
      expect_refused<TypeParam>("update", [&] { (void)TypeParam::update(res, g, batch, r); });
      EXPECT_EQ(g.version(), version);
      EXPECT_EQ(TypeParam::size_of(g), size);
      EXPECT_EQ(r.graph_version(), version);
      EXPECT_EQ(TypeParam::take(r), before);
    }
    // The same batch and the same result with an engine that exists.
    ask_for(r, engine::automatic);
    (void)TypeParam::update(res, g, batch, r);
    EXPECT_EQ(g.version(), version + 1);
    EXPECT_EQ(r.graph_version(), g.version());
    EXPECT_NE(TypeParam::take(r), before) << "the batch of this test changes the result";
    EXPECT_TRUE(freshness<TypeParam>::check(r, TypeParam::compute(res, g, engine::automatic)));
  }
}

TYPED_TEST(LeanEngineRefusal, OneRefusingResultOfACompositionChangesNone) {
  for (const backend b : backends_of<TypeParam>()) {
    const resources res = dyng::test::make_resources(b);
    auto g = TypeParam::make(res);
    auto plain = TypeParam::compute(res, g, engine::automatic);
    auto lean = TypeParam::compute(res, g, engine::automatic);
    ask_for(lean, engine::lean);
    const std::uint64_t version = g.version();
    const std::int64_t size = TypeParam::size_of(g);
    const snapshot before = TypeParam::take(plain);
    const auto batch = TypeParam::batch();
    const auto unchanged = [&] {
      EXPECT_EQ(g.version(), version);
      EXPECT_EQ(TypeParam::size_of(g), size);
      EXPECT_EQ(plain.graph_version(), version);
      EXPECT_EQ(lean.graph_version(), version);
      EXPECT_EQ(TypeParam::take(plain), before);
      EXPECT_EQ(TypeParam::take(lean), before);
    };
    expect_refused<TypeParam>("update",
                              [&] { (void)dyng::update(res, g, batch.view(), plain, lean); });
    unchanged();
    expect_refused<TypeParam>("update",
                              [&] { (void)dyng::update(res, g, batch.view(), lean, plain); });
    unchanged();
    ask_for(lean, engine::automatic);
    (void)dyng::update(res, g, batch.view(), plain, lean);
    EXPECT_EQ(g.version(), version + 1);
    const auto fresh = TypeParam::compute(res, g, engine::automatic);
    EXPECT_TRUE(freshness<TypeParam>::check(plain, fresh));
    EXPECT_TRUE(freshness<TypeParam>::check(lean, fresh));
  }
}

#if defined(DYNG_ALGORITHM_SSSP) && defined(DYNG_ALGORITHM_MOSP)
// The refusal of one algorithm keeps the result of another one.
TEST(LeanEngineComposition, ARefusingMospKeepsAnSsspResult) {
  if (!dyng::backend_available(backend::cuda)) {
    GTEST_SKIP() << "no CUDA device";
  }
  const resources res = resources::cuda();
  weighted_graph g = small_graph(res);
  auto tree = sssp_case::compute(res, g, engine::automatic);
  auto trees = mosp_case::compute(res, g, engine::automatic);
  ask_for(trees, engine::lean);
  const std::uint64_t version = g.version();
  const snapshot tree_before = sssp_case::take(tree);
  const snapshot trees_before = mosp_case::take(trees);
  const auto batch = small_graph_batch();
  expect_refused<mosp_case>("update",
                            [&] { (void)dyng::update(res, g, batch.view(), tree, trees); });
  EXPECT_EQ(g.version(), version);
  EXPECT_EQ(sssp_case::take(tree), tree_before);
  EXPECT_EQ(mosp_case::take(trees), trees_before);
  ask_for(trees, engine::automatic);
  (void)dyng::update(res, g, batch.view(), tree, trees);
  EXPECT_EQ(sssp_case::take(tree), sssp_case::take(sssp_case::compute(res, g, engine::automatic)));
  EXPECT_EQ(mosp_case::take(trees), mosp_case::take(mosp_case::compute(res, g, engine::automatic)));
}
#endif

#if defined(DYNG_ALGORITHM_SSSP) && defined(DYNG_ALGORITHM_CYCLE_COUNT)
// One batch for a result of the lean engine and a result of an algorithm without one: each runs its
// own engine. If the other one asks for lean too, neither changes.
TEST(LeanEngineComposition, ALeanCycleCountSharesABatchWithAnSsspResult) {
  if (!dyng::backend_available(backend::cuda)) {
    GTEST_SKIP() << "no CUDA device";
  }
  const resources res = resources::cuda();
  weighted_graph g = small_graph(res);
  dyng::cycle_count::options opt;
  opt.max_length = 4;
  opt.cuda_engine = engine::lean;
  auto tree = sssp_case::compute(res, g, engine::automatic);
  auto cycles = dyng::cycle_count::compute(res, g, opt);
  const snapshot tree_before = sssp_case::take(tree);
  const snapshot cycles_before = cycle_count_case::take(cycles);
  const auto batch = small_graph_batch();
  ask_for(tree, engine::lean);
  expect_refused<sssp_case>("update",
                            [&] { (void)dyng::update(res, g, batch.view(), cycles, tree); });
  EXPECT_EQ(g.version(), 0U);
  EXPECT_EQ(sssp_case::take(tree), tree_before);
  EXPECT_EQ(cycle_count_case::take(cycles), cycles_before);
  ask_for(tree, engine::automatic);
  const auto [of_tree, of_cycles] = dyng::update(res, g, batch.view(), tree, cycles);
  EXPECT_NE(of_tree.engine_used, engine::lean);
  EXPECT_EQ(of_cycles.engine_used, engine::lean);
  EXPECT_NE(cycle_count_case::take(cycles), cycles_before);
  EXPECT_EQ(sssp_case::take(tree), sssp_case::take(sssp_case::compute(res, g, engine::automatic)));
  opt.cuda_engine = engine::fused;
  EXPECT_EQ(cycle_count_case::take(cycles),
            cycle_count_case::take(dyng::cycle_count::compute(res, g, opt)));
}
#endif

#if defined(DYNG_ALGORITHM_SSSP) && defined(DYNG_ALGORITHM_MOSP)
// result::from_arrays(): sssp's runs no engine and keeps the option for the next update, which
// refuses; mosp's solves the combined graph with the engine of the options, so it refuses itself.
TEST(LeanEngineImport, SsspAcceptsTheOptionAndMospRefuses) {
  if (!dyng::backend_available(backend::cuda)) {
    GTEST_SKIP() << "no CUDA device";
  }
  const resources res = resources::cuda();
  weighted_graph g = small_graph(res);
  std::vector<std::vector<std::int64_t>> distances;
  std::vector<std::vector<std::int32_t>> parents;
  {
    const auto trees = mosp_case::compute(res, g, engine::automatic);
    for (int k = 0; k < trees.num_objectives(); ++k) {
      distances.push_back(host_copy(trees.distances(k)));
      parents.push_back(host_copy(trees.parents(k)));
    }
  }
  std::vector<dyng::array_view<const std::int64_t>> d;
  std::vector<dyng::array_view<const std::int32_t>> p;
  for (std::size_t k = 0; k < distances.size(); ++k) {
    d.push_back(host_view(std::as_const(distances[k])));
    p.push_back(host_view(std::as_const(parents[k])));
  }
  dyng::mosp::options multi;
  multi.cuda_engine = engine::lean;
  expect_refused<mosp_case>("result::from_arrays", [&] {
    (void)mosp_case::result::from_arrays(res, g, 0, host_view(std::as_const(d)),
                                         host_view(std::as_const(p)), true, multi);
  });
  multi.cuda_engine = static_cast<engine>(17);
  EXPECT_THROW((void)mosp_case::result::from_arrays(res, g, 0, host_view(std::as_const(d)),
                                                    host_view(std::as_const(p)), true, multi),
               dyng::invalid_argument_error);
  dyng::sssp::options single;
  single.cuda_engine = engine::lean;
  auto tree = sssp_case::result::from_arrays(res, g, 0, d[0], p[0], true, single);
  const auto batch = small_graph_batch();
  expect_refused<sssp_case>("update", [&] { (void)sssp_case::update(res, g, batch, tree); });
  EXPECT_EQ(g.version(), 0U);
}
#endif

#else  // the host backends

TYPED_TEST(LeanEngine, HostBackendsIgnoreIt) {
  for (const backend b : backends_of<TypeParam>()) {
    SCOPED_TRACE(dyng::to_string(b));
    const resources res = dyng::test::make_resources(b, 4);
    auto g_automatic = TypeParam::make(res);
    auto g_lean = TypeParam::make(res);
    auto automatic = TypeParam::compute(res, g_automatic, engine::automatic);
    auto lean = TypeParam::compute(res, g_lean, engine::lean);
    EXPECT_EQ(lean.get_options().cuda_engine, engine::lean);
    EXPECT_EQ(TypeParam::take(lean), TypeParam::take(automatic));
    const snapshot before = TypeParam::take(lean);
    const auto batch = TypeParam::batch();
    const auto s_automatic = TypeParam::update(res, g_automatic, batch, automatic);
    const auto s_lean = TypeParam::update(res, g_lean, batch, lean);
    EXPECT_EQ(s_lean.engine_used, s_automatic.engine_used);
    EXPECT_NE(s_lean.engine_used, engine::lean);
    EXPECT_NE(TypeParam::take(lean), before) << "the batch of this test changes the result";
    EXPECT_EQ(TypeParam::take(lean), TypeParam::take(automatic));
    EXPECT_TRUE(freshness<TypeParam>::check(lean, TypeParam::compute(res, g_lean, engine::lean)));
  }
}

#endif

}  // namespace
