// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file conformance.hpp
 * @brief The conformance kit (PLAN Section 8.2): checks C0-C14 for every registered algorithm,
 *        every backend of the build and every instantiated container type (graph or hypergraph),
 *        from the algorithm's test_traits (conformance/test_traits.hpp) and one line
 *
 *            DYNG_CONFORMANCE_SUITE(<name>);
 *
 *        in cpp/tests/algorithms/<name>/<name>_conformance_test.cpp.
 *
 * | Check | Property |
 * |---|---|
 * | C0  | the traits agree with the registry (the manifest): oracle kind, determinism level, a sequential backend first (invariant I8); a backend of this binary that the manifest does not list rejects compute() with not_supported_error (so the manifest cannot drop a backend the library runs) |
 * | C1  | update(empty batch) leaves the result unchanged, affected == 0 |
 * | C2  | the oracle over random graphs x sizes x batch mixes x 3 batches: oracle = compute: after every batch the result equals compute(G_i) (and an independent oracle, if the traits have one); oracle = reference: both are near the converged reference |
 * | C3  | the backends agree (sequential == OpenMP == CUDA) at the declared level, deterministic counters included |
 * | C4  | fused engine == operators engine, and fused engine == lean engine, where a backend has both |
 * | C5  | a batch followed by its inverse returns the original result (history-independent algorithms; by content where the traits give content_snapshot) |
 * | C6  | two runs give identical output and deterministic counters |
 * | C7  | invalid input is rejected with the documented exception (nothing changes) or counted as skipped |
 * | C8  | budgets (DYNG_DEBUG_BUDGETS builds): once reserved, the algorithm phase allocates nothing (library memory resources and, where the counting operator new is linked, the host heap) and synchronizes at most the problem's budget; the commit is reported separately |
 * | C9  | stats sanity: 0 <= affected <= n; applied + skipped == requested; the vertex count |
 * | C10 | dyng::update(res, g, b, r1, r2) equals each update alone on a copy of the graph, for every other registered algorithm on the same graph type |
 * | C11 | stale results are detected (a separate g.apply(), a result of another graph) |
 * | C12 | stream ordering on non-default streams (CUDA) |
 * | C13 | the algorithm on 1, 2, 4 and 8 parts, on one card and on two, gives the result of one device after every batch (CUDA; algorithms whose traits have parts_run) |
 * | C14 | the parts read nothing that they did not declare, that lies outside an array or that nobody sent, and the result is the same whatever new memory holds, at the algorithm's level (the same algorithms) |
 *
 * C15 is not in the suite: it builds an engine once per planted error of an exchange and wants C13 or
 * C14 to fail (dyng_add_exchange_mutant, cpp/tests/CMakeLists.txt).
 *
 * The checks reach the container through container_traits<container_t> (containers.hpp: the
 * graph's; hypergraph_generators.hpp: the hypergraph's; ADR 0043): its properties and presets,
 * its host model and batch mixes, its batch summary, its case names. What differs too much to be
 * data (C7's invalid batches and skip rules, C9's summary arithmetic) is container_checks<case_t,
 * container_t> below. A graph algorithm sees the kit of 0.1-0.2 unchanged.
 *
 * The suite source is compiled twice, like the algorithm suites (support/gtest_helpers.hpp): into
 * the host executable (label cpu: sequential and OpenMP) and with DYNG_TEST_CUDA=1 into the CUDA
 * executable (label gpu: cuda; the cross-backend check compares it with the host backends).
 * Every randomized check prints its seed; DYNG_TEST_SEED=<seed> replays one.
 */
#pragma once

#include "conformance/allocation_counter.hpp"
#include "conformance/containers.hpp"
#include "conformance/generators.hpp"
#include "conformance/hypergraph_generators.hpp"
#include "conformance/registry.hpp"
#include "conformance/slotted_generators.hpp"
#include "conformance/test_traits.hpp"
#include "conformance/type_list.hpp"
#include "core/budget_counters.hpp"
#include "framework/budgets.hpp"
#include "framework/parts.hpp"
#include "framework/parts_support.hpp"
#include "support/gtest_helpers.hpp"
#include "support/test_seeds.hpp"

#include <dyng/config.hpp>
#include <dyng/core/array_view.hpp>
#include <dyng/core/backend.hpp>
#include <dyng/core/error.hpp>
#include <dyng/core/registry.hpp>
#include <dyng/core/resources.hpp>
#include <dyng/core/stream.hpp>
#include <dyng/core/types.hpp>
#include <dyng/graph/apply_summary.hpp>
#include <dyng/graph/edge_batch.hpp>
#include <dyng/graph/graph.hpp>
#include <dyng/graph/graph_properties.hpp>
#include <dyng/hypergraph/hyper_apply_summary.hpp>
#include <dyng/hypergraph/hyperedge_batch.hpp>
#include <dyng/hypergraph/hypergraph.hpp>
#include <dyng/hypergraph/hypergraph_properties.hpp>
#include <dyng/update.hpp>

#include <gtest/gtest.h>

#if defined(DYNG_TEST_CUDA) && DYNG_TEST_CUDA
#include <cuda_runtime_api.h>
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace dyng::conformance {

/// The registered algorithms built into this test binary (their test_traits are defined).
using registered_algorithms = typename filter<manifest_algorithms, has_test_traits>::type;

namespace kit_detail {

template <typename traits_t, typename = void>
struct has_container_types : std::false_type {};
template <typename traits_t>
struct has_container_types<traits_t, std::void_t<typename traits_t::container_types>>
    : std::true_type {};

/// The container types of an algorithm: test_traits::container_types, or graph_types (the name
/// of 0.1-0.2, which a graph algorithm keeps).
template <typename traits_t, bool = has_container_types<traits_t>::value>
struct container_types_of {
  using type = typename traits_t::graph_types;  ///< the list
};
/// @copydoc container_types_of
template <typename traits_t>
struct container_types_of<traits_t, true> {
  using type = typename traits_t::container_types;  ///< the list
};

template <typename traits_t, typename = void>
struct has_test_partners : std::false_type {};
template <typename traits_t>
struct has_test_partners<traits_t, std::void_t<typename traits_t::test_partners>> : std::true_type {
};

/// The partners of C10: the registered algorithms of this binary, and the test-only algorithms
/// the traits list (test_traits::test_partners; the kit's own hypergraph fakes).
template <typename traits_t, bool = has_test_partners<traits_t>::value>
struct partners_of {
  using type = registered_algorithms;  ///< the list
};
/// @copydoc partners_of
template <typename traits_t>
struct partners_of<traits_t, true> {
  using type = typename concat<registered_algorithms, typename traits_t::test_partners>::type;
};

template <typename traits_t, typename graph_t, typename = void>
struct axis_key_of {
  using type = graph_t;  ///< the container type itself (graphs, hypergraphs)
};
/// The key of a container axis that a test_traits names (`template <typename graph_t> using
/// container_axis = ...;`): label_propagation's float slotted graphs with vertex batches are
/// graph<V, E, float> objects read through their own axis (slotted_generators.hpp, ADR 0076).
template <typename traits_t, typename graph_t>
struct axis_key_of<traits_t, graph_t,
                   std::void_t<typename traits_t::template container_axis<graph_t>>> {
  using type = typename traits_t::template container_axis<graph_t>;  ///< the traits' axis key
};

/// The container axis of an algorithm on one of its container types.
template <typename traits_t, typename graph_t>
using axis_of = container_traits<typename axis_key_of<traits_t, graph_t>::type>;

}  // namespace kit_detail

/// One typed case of the suite: an algorithm on one of its container types.
template <typename tag_t, typename graph_t>
struct suite_case {
  using tag = tag_t;                  ///< the algorithm's tag
  using traits = test_traits<tag_t>;  ///< its traits
  using graph_type = graph_t;         ///< the container type (a graph or a hypergraph)
};

/// The cases of an algorithm: one per container type of its traits.
template <typename tag_t>
struct cases_of {
  template <typename graph_t>
  using make = suite_case<tag_t, graph_t>;  ///< the case of one container type
  /// ::testing::Types of the cases
  using type = typename as_gtest_types<typename transform<
      typename kit_detail::container_types_of<test_traits<tag_t>>::type, make>::type>::type;
};

/// The name of a type in a case name.
template <typename type_t>
std::string type_name() {
  return container_traits<graph<std::int32_t, std::int32_t, std::int32_t>>::type_name<type_t>();
}

/// GoogleTest names of the cases: container_traits::case_name(), e.g. v32_e64_unweighted for a
/// graph, hv32_unweighted for a hypergraph.
struct case_name {
  template <typename case_t>
  static std::string GetName(int /*index*/) {  // NOLINT(readability-identifier-naming): gtest API
    return kit_detail::axis_of<typename case_t::traits, typename case_t::graph_type>::case_name();
  }
};

// ------------------------------------------------------------------------------------------------
// Registration checks (invariant I8): what DYNG_CONFORMANCE_SUITE requires at compile time
// ------------------------------------------------------------------------------------------------

namespace kit_detail {

template <typename traits_t, typename graph_t, typename = void>
struct has_compute : std::false_type {};
template <typename traits_t, typename graph_t>
struct has_compute<
    traits_t, graph_t,
    std::void_t<decltype(traits_t::template compute<graph_t>(
        std::declval<const resources&>(), std::declval<const graph_t&>(), engine::automatic))>>
    : std::true_type {};

template <typename traits_t, typename graph_t, typename = void>
struct has_update : std::false_type {};
template <typename traits_t, typename graph_t>
struct has_update<traits_t, graph_t,
                  std::void_t<decltype(traits_t::template update<graph_t>(
                      std::declval<const resources&>(), std::declval<graph_t&>(),
                      std::declval<const typename container_traits<graph_t>::batch_view_type&>(),
                      std::declval<typename traits_t::template result<graph_t>&>()))>>
    : std::true_type {};

template <typename traits_t, typename = void>
struct has_compare : std::false_type {};
template <typename traits_t>
struct has_compare<traits_t, std::void_t<decltype(traits_t::compare(
                                 std::declval<const typename traits_t::snapshot&>(),
                                 std::declval<const typename traits_t::snapshot&>()))>>
    : std::true_type {};

template <typename traits_t, typename graph_t, typename = void>
struct has_oracle_of : std::false_type {};
template <typename traits_t, typename graph_t>
struct has_oracle_of<traits_t, graph_t,
                     std::void_t<decltype(traits_t::template oracle_of<graph_t>(
                         std::declval<const resources&>(), std::declval<const graph_t&>()))>>
    : std::true_type {};

template <typename traits_t, typename graph_t, typename = void>
struct has_near_reference : std::false_type {};
template <typename traits_t, typename graph_t>
struct has_near_reference<traits_t, graph_t,
                          std::void_t<decltype(traits_t::template near_reference<graph_t>(
                              std::declval<const resources&>(), std::declval<const graph_t&>(),
                              std::declval<const typename traits_t::snapshot&>()))>>
    : std::true_type {};

/// Whether the traits compare C5 by content (test_traits::content_snapshot(res, r, g)): an
/// algorithm whose result is indexed by ids the container chooses (hyper_sssp's distances by
/// hyperedge id) is history-independent by content, not by id.
template <typename traits_t, typename graph_t, typename = void>
struct has_content_snapshot : std::false_type {};
template <typename traits_t, typename graph_t>
struct has_content_snapshot<traits_t, graph_t,
                            std::void_t<decltype(traits_t::template content_snapshot<graph_t>(
                                std::declval<const resources&>(),
                                std::declval<const typename traits_t::template result<graph_t>&>(),
                                std::declval<const graph_t&>()))>> : std::true_type {};

template <typename traits_t, typename = void>
struct has_run_budget : std::false_type {};
template <typename traits_t>
struct has_run_budget<traits_t,
                      std::void_t<decltype(traits_t::host_sync_budget(
                          backend::cuda, std::declval<const typename traits_t::stats&>()))>>
    : std::true_type {};

/// C8's expected host synchronizations of one update: test_traits::host_sync_budget(backend,
/// stats) when the traits have it (a budget that depends on the engine that ran and its counters),
/// else host_sync_budget(backend). run_dependent_budget: C8 checks the problem's own budget.
template <typename traits_t>
std::int64_t expected_host_syncs(backend b, const typename traits_t::stats& s) {
  if constexpr (has_run_budget<traits_t>::value) {
    return traits_t::host_sync_budget(b, s);
  } else {
    (void)s;
    return traits_t::host_sync_budget(b);
  }
}

template <typename traits_t, typename = void>
struct has_oracle_kind : std::false_type {};
template <typename traits_t>
struct has_oracle_kind<traits_t, std::void_t<decltype(traits_t::oracle)>>
    : std::is_same<std::decay_t<decltype(traits_t::oracle)>, oracle_kind> {};

template <typename traits_t, typename = void>
struct has_level : std::false_type {};
template <typename traits_t>
struct has_level<traits_t, std::void_t<decltype(traits_t::level)>>
    : std::is_same<std::decay_t<decltype(traits_t::level)>, determinism> {};

/// Whether stats_t has `batch` of the container's summary type (apply_summary for graphs,
/// hyper_apply_summary for hypergraphs).
template <typename stats_t, typename summary_t, typename = void>
struct has_batch : std::false_type {};
template <typename stats_t, typename summary_t>
struct has_batch<stats_t, summary_t, std::void_t<decltype(std::declval<stats_t&>().batch)>>
    : std::is_same<std::decay_t<decltype(std::declval<stats_t&>().batch)>, summary_t> {};

/// The first type of a list.
template <typename list_t>
struct first_type;
/// @copydoc first_type
template <typename first_t, typename... rest_t>
struct first_type<type_list<first_t, rest_t...>> {
  using type = first_t;  ///< the type
};
/// @copydoc first_type
template <>
struct first_type<type_list<>> {
  using type = graph<std::int32_t, std::int32_t, std::int32_t>;  ///< none: the graph's summary
};

}  // namespace kit_detail

/**
 * @brief The compile-time registration rules of one graph type of an algorithm.
 * @tparam traits_t The algorithm's traits.
 * @tparam graph_t  One of its graph types.
 * @return true.
 */
template <typename traits_t, typename graph_t>
constexpr bool registration_check_graph() {
  static_assert(kit_detail::has_compute<traits_t, graph_t>::value,
                "dyng conformance kit: an algorithm cannot be registered without compute() "
                "(invariant I8): test_traits::compute<graph_t>(res, g, engine) must exist for "
                "every graph type of graph_types");
  static_assert(kit_detail::has_update<traits_t, graph_t>::value,
                "dyng conformance kit: test_traits::update<graph_t>(res, g, batch, result) must "
                "exist for every graph type of graph_types (container type of container_types; "
                "the batch is the container's batch view)");
  static_assert(!kit_detail::has_oracle_kind<traits_t>::value ||
                    traits_t::oracle != oracle_kind::reference ||
                    kit_detail::has_near_reference<traits_t, graph_t>::value,
                "dyng conformance kit: oracle_kind::reference needs "
                "test_traits::near_reference<graph_t>(res, g, snapshot) (the converged reference "
                "and its tolerance)");
  return true;
}

/// @copydoc registration_check_graph (every graph type of a list).
template <typename traits_t, typename... graphs_t>
constexpr bool registration_check_graphs(type_list<graphs_t...> /*list*/) {
  return (registration_check_graph<traits_t, graphs_t>() && ...);
}

/**
 * @brief The compile-time registration rules of an algorithm (invariant I8, PLAN Section 8.2):
 *        DYNG_CONFORMANCE_SUITE fails to compile with these messages.
 * @tparam tag_t The algorithm's tag.
 * @return true.
 */
template <typename tag_t>
constexpr bool registration_check() {
  static_assert(has_traits<tag_t>::value,
                "dyng conformance kit: the algorithm has no test_traits specialisation; write "
                "cpp/tests/algorithms/<name>/<name>_traits.hpp (docs/developer/conformance.md)");
  using traits_t = test_traits<tag_t>;
  using containers_t = typename kit_detail::container_types_of<traits_t>::type;
  using summary_t =
      typename container_traits<typename kit_detail::first_type<containers_t>::type>::summary_type;
  static_assert(containers_t::size > 0,
                "dyng conformance kit: test_traits::graph_types lists no graph type");
  static_assert(kit_detail::has_oracle_kind<traits_t>::value,
                "dyng conformance kit: test_traits must declare its oracle kind, `static constexpr "
                "oracle_kind oracle = oracle_kind::compute;` (or reference); invariant I8");
  static_assert(kit_detail::has_level<traits_t>::value,
                "dyng conformance kit: test_traits must declare its determinism level, `static "
                "constexpr determinism level = ...;`");
  static_assert(kit_detail::has_batch<typename traits_t::stats, summary_t>::value,
                "dyng conformance kit: the algorithm's stats must derive from update_stats and "
                "contain `apply_summary batch` (`hyper_apply_summary batch` for a hypergraph "
                "algorithm; ADR 0006)");
  static_assert(!kit_detail::has_level<traits_t>::value ||
                    traits_t::level != determinism::tolerance ||
                    kit_detail::has_compare<traits_t>::value,
                "dyng conformance kit: an algorithm with determinism::tolerance must provide "
                "test_traits::compare(expected, actual) with its tolerance");
  return registration_check_graphs<traits_t>(containers_t{});
}

// ------------------------------------------------------------------------------------------------
// Helpers of the checks
// ------------------------------------------------------------------------------------------------

namespace kit_detail {

template <typename traits_t, typename = void>
struct has_registry_entry : std::false_type {};
template <typename traits_t>
struct has_registry_entry<traits_t, std::void_t<decltype(traits_t::registry_entry())>>
    : std::true_type {};

/// The algorithm's registry entry: dyng::find_algorithm(name), or, for a test-only algorithm that
/// the library does not contain (the kit's own fakes), test_traits::registry_entry().
template <typename traits_t>
const algorithm_info* info_of() {
  if constexpr (has_registry_entry<traits_t>::value) {
    return traits_t::registry_entry();
  } else {
    return find_algorithm(traits_t::name);
  }
}

/// The backends of the algorithm that this test binary runs (suite_backends() of the binary,
/// restricted to the manifest's backends).
template <typename traits_t>
std::vector<backend> backends() {
  std::vector<backend> out;
  const algorithm_info* info = info_of<traits_t>();
  if (info == nullptr) {
    return out;
  }
  for (const backend b : test::suite_backends()) {
    if (std::find(info->backends.begin(), info->backends.end(), b) != info->backends.end()) {
      out.push_back(b);
    }
  }
  return out;
}

/// The backends a cross-backend comparison runs on (sequential first).
template <typename traits_t>
std::vector<backend> comparison_backends() {
  std::vector<backend> out;
  const algorithm_info* info = info_of<traits_t>();
  if (info == nullptr) {
    return out;
  }
  for (const backend b : test::comparison_backends()) {
    if (std::find(info->backends.begin(), info->backends.end(), b) != info->backends.end()) {
      out.push_back(b);
    }
  }
  return out;
}

/// The OpenMP threads of the kit's resources: test_traits::kit_openmp_threads, else 4.
template <typename traits_t, typename = void>
struct kit_openmp_threads {
  static constexpr int value = 4;  ///< the default
};
/// The OpenMP threads a test_traits names (triad_count runs its kit on 8, M9a criterion 10).
template <typename traits_t>
struct kit_openmp_threads<traits_t, std::void_t<decltype(traits_t::kit_openmp_threads)>> {
  static constexpr int value = traits_t::kit_openmp_threads;  ///< the traits' count
};

/// The resources of a backend for the kit's case `case_t` (its traits' OpenMP thread count).
template <typename case_t>
inline resources resources_for(backend b) {
  return test::make_resources(
      b, b == backend::openmp ? kit_openmp_threads<typename case_t::traits>::value : 0);
}

/// Two snapshots at the algorithm's level (traits::compare, else ==).
template <typename traits_t>
::testing::AssertionResult same(const typename traits_t::snapshot& expected,
                                const typename traits_t::snapshot& actual) {
  if constexpr (has_compare<traits_t>::value) {
    return traits_t::compare(expected, actual);
  } else {
    if (expected == actual) {
      return ::testing::AssertionSuccess();
    }
    return ::testing::AssertionFailure() << "expected " << ::testing::PrintToString(expected)
                                         << "\n  actual " << ::testing::PrintToString(actual);
  }
}

/// The container axis of a case (containers.hpp).
template <typename case_t>
using axis = axis_of<typename case_t::traits, typename case_t::graph_type>;

/// A property preset of the checks, for the container of `case_t`.
template <typename case_t>
using preset_of = kit_preset<typename axis<case_t>::properties_type>;

/// The presets of a case (container_traits::presets: for graphs the defaults, the defaults with
/// the insertions first, set() semantics and the traits' extras; each with require()).
template <typename case_t>
std::vector<preset_of<case_t>> presets() {
  return axis<case_t>::template presets<typename case_t::traits>();
}

/// One algorithm result kept up to date on one container (the unit of every check).
template <typename case_t>
struct chain {
  using traits = typename case_t::traits;                            ///< the traits
  using graph_type = typename case_t::graph_type;                    ///< the container type
  using result_type = typename traits::template result<graph_type>;  ///< the result type
  using stats_type = typename traits::stats;                         ///< the stats type
  using batch_type = typename axis<case_t>::batch_type;              ///< the batch type
  using model_type = typename axis<case_t>::model_type;              ///< the model type
  using properties_type = typename axis<case_t>::properties_type;    ///< the properties

  resources res;                 ///< the backend
  std::optional<graph_type> g;   ///< the container
  std::optional<result_type> r;  ///< the result

  /// compute() on the model's container.
  chain(resources on, const model_type& model, const properties_type& props,
        engine e = engine::automatic)
      : res(std::move(on)) {
    g.emplace(axis<case_t>::build(model, res, props));
    r.emplace(traits::template compute<graph_type>(res, *g, e));
  }

  /// update() with a batch.
  stats_type step(const batch_type& b) {
    return traits::template update<graph_type>(res, *g, b.view(), *r);
  }

  /// A host snapshot of the result.
  [[nodiscard]] typename traits::snapshot take() const {
    return traits::template take<graph_type>(res, *r);
  }

  /// compute() on the current graph, as a snapshot.
  [[nodiscard]] typename traits::snapshot recompute() const {
    return traits::template take<graph_type>(
        res, traits::template compute<graph_type>(res, *g, engine::automatic));
  }
};

/// C2's oracle check of one chain after a batch (at the declared oracle kind).
template <typename case_t>
void expect_oracle(const chain<case_t>& c) {
  using traits = typename case_t::traits;
  using graph_t = typename case_t::graph_type;
  const auto updated = c.take();
  if constexpr (traits::oracle == oracle_kind::compute) {
    const auto computed = c.recompute();
    EXPECT_TRUE(same<traits>(computed, updated)) << "update chain != compute(G_i)";
    if constexpr (has_oracle_of<traits, graph_t>::value) {
      EXPECT_TRUE(same<traits>(traits::template oracle_of<graph_t>(c.res, *c.g), computed))
          << "compute(G_i) != the independent oracle";
    }
  } else {
    EXPECT_TRUE(traits::template near_reference<graph_t>(c.res, *c.g, updated))
        << "the update chain is not near the converged reference";
    EXPECT_TRUE(traits::template near_reference<graph_t>(c.res, *c.g, c.recompute()))
        << "compute(G_i) is not near the converged reference";
  }
}

template <typename traits_t, typename = void>
struct affected_counted : std::true_type {};
/// test_traits::affected_deterministic = false: `affected` is not a deterministic counter of the
/// algorithm (label_propagation under schedule::in_place, AD20), so the counters leave it out.
template <typename traits_t>
struct affected_counted<traits_t, std::void_t<decltype(traits_t::affected_deterministic)>>
    : std::bool_constant<traits_t::affected_deterministic> {};

/// The deterministic counters of a stats object, with the batch summary's (on container_t).
template <typename traits_t, typename container_t>
std::vector<std::int64_t> counters(const typename traits_t::stats& s) {
  std::vector<std::int64_t> out = traits_t::deterministic(s);
  if constexpr (affected_counted<traits_t>::value) {
    out.push_back(s.affected);
  }
  const std::vector<std::int64_t> b = axis_of<traits_t, container_t>::summary_counters(s.batch);
  out.insert(out.end(), b.begin(), b.end());
  return out;
}

template <typename traits_t, typename = void>
struct has_backend_counters : std::false_type {};
template <typename traits_t>
struct has_backend_counters<traits_t, std::void_t<decltype(traits_t::deterministic_across_backends(
                                          std::declval<const typename traits_t::stats&>()))>>
    : std::true_type {};

/// The counters the backends must agree on (C3): test_traits::deterministic_across_backends()
/// with the batch summary's, where the traits name a weaker cross-backend level (AD20: the
/// counters deterministic only per backend left out), else counters().
template <typename traits_t, typename container_t>
std::vector<std::int64_t> counters_across_backends(const typename traits_t::stats& s) {
  if constexpr (has_backend_counters<traits_t>::value) {
    std::vector<std::int64_t> out = traits_t::deterministic_across_backends(s);
    const std::vector<std::int64_t> b = axis_of<traits_t, container_t>::summary_counters(s.batch);
    out.insert(out.end(), b.begin(), b.end());
    return out;
  } else {
    return counters<traits_t, container_t>(s);
  }
}

template <typename traits_t, typename = void>
struct has_backend_compare : std::false_type {};
template <typename traits_t>
struct has_backend_compare<traits_t, std::void_t<decltype(traits_t::compare_across_backends(
                                         std::declval<const typename traits_t::snapshot&>(),
                                         std::declval<const typename traits_t::snapshot&>()))>>
    : std::true_type {};

/// Two snapshots of different backends (C3, C12): test_traits::compare_across_backends() where
/// the traits have it (a result bitwise per backend only, e.g. label_propagation's damped labels),
/// else same().
template <typename traits_t>
::testing::AssertionResult same_across_backends(const typename traits_t::snapshot& expected,
                                                const typename traits_t::snapshot& actual) {
  if constexpr (has_backend_compare<traits_t>::value) {
    return traits_t::compare_across_backends(expected, actual);
  } else {
    return same<traits_t>(expected, actual);
  }
}

template <typename axis_t, typename = void>
struct has_stale_probe : std::false_type {};
template <typename axis_t>
struct has_stale_probe<axis_t, std::void_t<decltype(axis_t::stale_probe(
                                   std::declval<const typename axis_t::model_type&>(),
                                   std::declval<std::mt19937_64&>()))>> : std::true_type {};

/// C11's batch for dyng::update() with the stale result: the batch the separate g.apply() applied
/// (graphs, hypergraphs), or a batch valid after it where the axis cannot give a batch twice
/// (container_traits::stale_probe: the slotted axis's single-use vertex ids).
template <typename axis_t>
typename axis_t::batch_type stale_probe(const typename axis_t::model_type& model,
                                        const typename axis_t::generated_type& gen,
                                        std::mt19937_64& rng) {
  if constexpr (has_stale_probe<axis_t>::value) {
    return axis_t::stale_probe(model, rng);
  } else {
    (void)model;
    (void)rng;
    return axis_t::batch_of(gen);
  }
}

/// A random model of a size class.
template <typename case_t>
typename axis<case_t>::model_type model_of(size_class size, std::mt19937_64& rng) {
  return axis<case_t>::template random_model<typename case_t::traits>(size, rng);
}

/**
 * C4 on `backends`: where a backend runs both the fused engine and the engine `other`
 * (engine::operators or engine::lean: compute() with engine::fused and with `other`, and the
 * updates report different stats::engine_used), the two results agree at the traits' level and so
 * do the deterministic counters, after compute() and after each of three consecutive batches, for
 * every preset, the small and medium sizes and every applicable batch mix. Returns whether some
 * backend compared (C4 is skipped if no engine compared); stops at the first disagreement. Also
 * used by the kit's own test with a fake algorithm of several engines (engines_agree_test.cpp).
 */
template <typename case_t>
bool engines_agree(const std::vector<backend>& backends, engine other = engine::operators) {
  using traits = typename case_t::traits;
  using ct = axis<case_t>;
  bool compared = false;
  for (const backend b : backends) {
    SCOPED_TRACE(std::string(to_string(b)));
    for (const auto& p : presets<case_t>()) {
      SCOPED_TRACE(p.label);
      for (const size_class size : {size_class::small, size_class::medium}) {
        for (const auto mix : ct::mixes(kit_check::c4)) {
          if (!ct::mix_applies(mix, p.props)) {
            continue;
          }
          SCOPED_TRACE("size " + std::to_string(static_cast<int>(size)) + ", mix " +
                       std::string(to_string(mix)));
          std::mt19937_64 rng(4000 + static_cast<std::uint64_t>(size) * 17 +
                              static_cast<std::uint64_t>(mix));
          typename ct::model_type model = model_of<case_t>(size, rng);
          std::optional<chain<case_t>> fused;
          std::optional<chain<case_t>> operators;  // the chain of `other`
          try {
            fused.emplace(resources_for<case_t>(b), model, p.props, engine::fused);
            operators.emplace(resources_for<case_t>(b), model, p.props, other);
          } catch (const not_supported_error&) {
            break;  // this backend does not have both engines
          }
          if (!same<traits>(fused->take(), operators->take())) {
            ADD_FAILURE() << "compute(): the fused and the " << to_string(other)
                          << " engine disagree";
            return true;
          }
          for (int step = 0; step < 3; ++step) {
            SCOPED_TRACE("batch " + std::to_string(step));
            const typename ct::generated_type gen = ct::random_batch(model, mix, rng, p.props);
            typename traits::stats sf;
            typename traits::stats so;
            try {
              sf = fused->step(ct::batch_of(gen));
              ct::observe(model, gen, sf.batch);
              so = operators->step(ct::batch_of(gen));
            } catch (const not_supported_error&) {
              break;
            }
            if (sf.engine_used == so.engine_used) {
              break;  // the backend ignores the choice (one engine)
            }
            compared = true;
            const bool agree = same<traits>(fused->take(), operators->take());
            EXPECT_TRUE(same<traits>(fused->take(), operators->take()));
            EXPECT_EQ(traits::deterministic(sf), traits::deterministic(so));
            if (!agree || traits::deterministic(sf) != traits::deterministic(so)) {
              return true;  // the first disagreement is enough (its trace names the case)
            }
          }
        }
      }
    }
  }
  return compared;
}

// ---- C13 and C14: the algorithm on parts (framework/parts.hpp) ----

/// Whether the traits run the algorithm on parts, for this container type (test_traits::parts_run).
template <typename traits_t, typename graph_t, typename = void>
struct has_parts_run : std::false_type {};
/// @copydoc has_parts_run
template <typename traits_t, typename graph_t>
struct has_parts_run<traits_t, graph_t,
                     std::void_t<decltype(sizeof(typename traits_t::template parts_run<graph_t>))>>
    : std::true_type {};

/// The placements of C13 and C14: 1, 2, 4 and 8 parts on the first card and, if parts can lie on a
/// second one too, 2, 4 and 8 parts on both.
inline std::vector<std::vector<int>> part_placements(int cards) {
  std::vector<std::vector<int>> out = test::one_card_placements();
  if (cards > 1) {
    const auto on_two = test::two_card_placements();
    out.insert(out.end(), on_two.begin(), on_two.end());
  }
  return out;
}

/// A case of C13 and C14 as one device runs it: the container before the batches, the batches, and
/// the result after compute() ([0]) and after every batch.
template <typename case_t>
struct recorded_chain {
  using traits = typename case_t::traits;          ///< the traits
  using ct = axis<case_t>;                         ///< the container axis
  using snapshot = typename traits::snapshot;      ///< a result on the host
  using graph_type = typename case_t::graph_type;  ///< the container type

  typename ct::model_type start;                     ///< the container before the batches
  typename ct::properties_type props;                ///< its properties
  std::vector<typename ct::generated_type> batches;  ///< three batches
  std::vector<snapshot> results;                     ///< of one device
  std::vector<snapshot> oracles;                     ///< test_traits::oracle_of, if there is one

  /// Runs the case on the backend of this executable (cuda, or sequential in a host one).
  recorded_chain(const typename ct::properties_type& p, size_class size, typename ct::mix_type mix,
                 std::mt19937_64& rng)
      : start(model_of<case_t>(size, rng)), props(p) {
    typename ct::model_type model = start;
    chain<case_t> one(resources_for<case_t>(test::suite_backends().at(0)), model, props);
    record(one);
    for (int step = 0; step < 3; ++step) {
      batches.push_back(ct::random_batch(model, mix, rng, props));
      ct::observe(model, batches.back(), one.step(ct::batch_of(batches.back())).batch);
      record(one);
    }
  }

 private:
  void record(const chain<case_t>& one) {
    results.push_back(one.take());
    if constexpr (has_oracle_of<traits, graph_type>::value) {
      oracles.push_back(traits::template oracle_of<graph_type>(one.res, *one.g));
    }
  }
};

/// visit(recorded_chain) for the cases of C4: every preset, the small and medium sizes and every
/// batch mix that applies. Ends early when it returns false.
template <typename case_t, typename visit_t>
void for_each_recorded_chain(visit_t visit) {
  using ct = axis<case_t>;
  for (const auto& p : presets<case_t>()) {
    SCOPED_TRACE(p.label);
    for (const size_class size : {size_class::small, size_class::medium}) {
      for (const auto mix : ct::mixes(kit_check::c4)) {
        if (!ct::mix_applies(mix, p.props)) {
          continue;
        }
        SCOPED_TRACE("size " + std::to_string(static_cast<int>(size)) + ", mix " +
                     std::string(to_string(mix)));
        std::mt19937_64 rng(13000 + static_cast<std::uint64_t>(size) * 17 +
                            static_cast<std::uint64_t>(mix));
        if (!visit(recorded_chain<case_t>(p.props, size, mix, rng))) {
          return;
        }
      }
    }
  }
}

/**
 * Runs a recorded chain on parts and asks right(run, step) after compute() (step 0) and after every
 * batch. The first answer that is not a success, or an exception, is reported and ends the run.
 * Returns whether there was none. The group of the run ends with this call, so one group is alive at
 * a time.
 */
template <typename case_t, typename right_t>
bool run_on_parts(const recorded_chain<case_t>& c, const std::vector<int>& devices,
                  const detail::framework::part_options& options, right_t right) {
  using ct = axis<case_t>;
  using graph_t = typename case_t::graph_type;
  SCOPED_TRACE("parts on " + test::placement_name(devices));
  std::string after = "compute()";
  try {
    typename case_t::traits::template parts_run<graph_t> run(
        devices, options, ct::build(c.start, resources::sequential(), c.props));
    for (std::size_t step = 0; step < c.results.size(); ++step) {
      if (step > 0) {
        after = "batch " + std::to_string(step - 1);
        if (options.poison != detail::framework::part_poison::off) {
          run.poison_scratch();  // or the scratch of the last batch would pass for sent values
        }
        run.step(ct::batch_of(c.batches[step - 1]).view());
      }
      const ::testing::AssertionResult answer = right(run, step);
      if (!answer) {
        ADD_FAILURE() << "after " << after << ": " << answer.message();
        return false;
      }
    }
  } catch (const std::exception& e) {
    ADD_FAILURE() << after << " failed on the parts: " << e.what();
    return false;
  }
  return true;
}

/// Whether there is one set of counters per part, and none counts bytes for the part itself or for a
/// part that does not exist.
inline ::testing::AssertionResult counters_are_sane(
    const std::vector<detail::framework::part_counters>& counters, std::size_t parts) {
  if (counters.size() != parts) {
    return ::testing::AssertionFailure() << counters.size() << " sets of counters";
  }
  for (std::size_t part = 0; part < parts; ++part) {
    for (std::size_t to = 0; to < counters[part].bytes_to.size(); ++to) {
      if (counters[part].bytes_to[to] != 0 && (to == part || to >= parts)) {
        return ::testing::AssertionFailure()
               << "part " << part << " of " << parts << " counts " << counters[part].bytes_to[to]
               << " bytes for part " << to;
      }
    }
  }
  return ::testing::AssertionSuccess();
}

/**
 * C13: after compute() and after each of three batches the result on parts equals the one of one
 * device at the traits' level, and the independent oracle if the traits have one, for every
 * placement and the cases of C4. The kernels run as in a release: unchecked, without poison. Returns
 * whether something was compared; stops at the first failure. The kit's own test runs it with fakes
 * (parts_agree_test.cpp).
 */
template <typename case_t>
bool parts_agree(const std::vector<std::vector<int>>& placements) {
  using traits = typename case_t::traits;
  bool compared = false;
  if constexpr (has_parts_run<traits, typename case_t::graph_type>::value) {
    for_each_recorded_chain<case_t>([&](const recorded_chain<case_t>& c) {
      for (const std::vector<int>& devices : placements) {
        compared = true;
        const auto right = [&](auto& run, std::size_t step) {
          const typename traits::snapshot mine = run.take();
          if (auto equal = same<traits>(c.results[step], mine); !equal) {
            return equal << "\n(expected: the result of one device)";
          }
          if (!c.oracles.empty()) {
            if (auto equal = same<traits>(c.oracles[step], mine); !equal) {
              return equal << "\n(expected: the independent oracle)";
            }
          }
          return counters_are_sane(run.counters(), devices.size());
        };
        if (!run_on_parts(c, devices, {}, right)) {
          return false;
        }
      }
      return true;
    });
  } else {
    (void)placements;
  }
  return compared;
}

/// Two results of the same run with other bytes in memory that nobody wrote. An algorithm that promises
/// the same bits, or the same values, must give them. One that promises a tolerance may differ from run
/// to run by itself, so its results only have to agree within it.
template <typename traits_t>
::testing::AssertionResult same_with_both_poisons(const typename traits_t::snapshot& with_pattern,
                                                  const typename traits_t::snapshot& with_zeros) {
  if constexpr (traits_t::level == determinism::tolerance) {
    if (auto equal = same<traits_t>(with_pattern, with_zeros); !equal) {
      return equal << "\n(expected: the result with the pattern; the results with the two poisons "
                      "differ by more than the algorithm's tolerance)";
    }
  } else if (!(with_pattern == with_zeros)) {
    return ::testing::AssertionFailure()
           << "the result depends on memory that nobody wrote\n  with the pattern "
           << ::testing::PrintToString(with_pattern) << "\n  with zeros "
           << ::testing::PrintToString(with_zeros);
  }
  return ::testing::AssertionSuccess();
}

/**
 * C14: the same runs with checked kernels, once with each poison, which also fills the scratch memory
 * of the parts again before every batch. No access is refused, neither in a batch nor when the result
 * is collected, and the results with the two poisons are the same (same_with_both_poisons()): one that
 * differs depends on memory that nobody wrote. Returns whether something was compared; stops at the
 * first failure.
 */
template <typename case_t>
bool no_undeclared_reads(const std::vector<std::vector<int>>& placements) {
  using traits = typename case_t::traits;
  using detail::framework::part_poison;
  bool compared = false;
  if constexpr (has_parts_run<traits, typename case_t::graph_type>::value) {
    for_each_recorded_chain<case_t>([&](const recorded_chain<case_t>& c) {
      for (const std::vector<int>& devices : placements) {
        compared = true;
        std::vector<typename traits::snapshot> with_pattern;
        for (const part_poison poison : {part_poison::pattern, part_poison::zero}) {
          SCOPED_TRACE(poison == part_poison::zero ? "new memory holds zeros"
                                                   : "new memory holds the pattern");
          detail::framework::part_options options;
          options.poison = poison;
          options.checked = true;
          const auto right = [&](auto& run, std::size_t step) {
            // First the result, then the violations: take() may run checked kernels too, and after
            // the last batch nobody would ask again.
            typename traits::snapshot mine = run.take();
            if (const auto refused = run.violations(); !refused.empty()) {
              return ::testing::AssertionFailure() << "the first refused access of each part: "
                                                   << ::testing::PrintToString(refused);
            }
            if (poison == part_poison::pattern) {
              with_pattern.push_back(std::move(mine));
              return ::testing::AssertionSuccess();
            }
            return same_with_both_poisons<traits>(with_pattern[step], mine);
          };
          if (!run_on_parts(c, devices, options, right)) {
            return false;
          }
        }
      }
      return true;
    });
  } else {
    (void)placements;
  }
  return compared;
}

/**
 * The body of C13 and C14: `compare` is parts_agree or no_undeclared_reads. Skips with a reason if
 * the traits have no parts_run, in a host executable and without a card. With
 * DYNG_TEST_REQUIRE_TWO_GPUS=1 fewer than two cards are a failure. Also run by the kit's own test on
 * an algorithm that has parts (parts_kit_test.cpp).
 */
template <typename case_t>
void check_on_parts(bool (*compare)(const std::vector<std::vector<int>>&)) {
  using traits = typename case_t::traits;
  if (!has_parts_run<traits, typename case_t::graph_type>::value) {
    GTEST_SKIP() << "no engine of " << traits::name
                 << " runs on parts (its test_traits have no parts_run)";
  }
#if defined(DYNG_TEST_CUDA) && DYNG_TEST_CUDA
  DYNG_NEED_CARDS(test::two_gpus_required() ? 2 : 1);
  EXPECT_TRUE(compare(part_placements(test::usable_cards().count))) << "nothing was compared";
#else
  (void)compare;
  GTEST_SKIP() << "CUDA only: runs in the gpu conformance executable of " << traits::name;
#endif
}

}  // namespace kit_detail

// ------------------------------------------------------------------------------------------------
// The checks that differ per container: C7's invalid input and skip rules, C9's summary arithmetic
// ------------------------------------------------------------------------------------------------

/// The container-specific parts of C7 and C9; specialised per container.
template <typename case_t, typename container_t = typename kit_detail::axis_key_of<
                               typename case_t::traits, typename case_t::graph_type>::type>
struct container_checks;

/// The graph's: the kit of 0.1-0.2, unchanged.
template <typename case_t, typename vertex_t_, typename edge_t_, typename weight_t_>
struct container_checks<case_t, graph<vertex_t_, edge_t_, weight_t_>> {
  /// C7 under one preset on one backend: invalid input is rejected with the documented exception
  /// (and changes nothing), or counted as skipped per the batch semantics.
  static void invalid_input(backend be, const kit_preset<graph_properties>& p) {
    using traits = typename case_t::traits;
    using graph_t = typename case_t::graph_type;
    using vertex_t = typename graph_t::vertex_type;
    using weight_t = typename graph_t::weight_type;
    using batch_t = edge_batch<vertex_t, weight_t>;
    constexpr bool weighted = !is_unweighted_v<weight_t>;
    // Batches with the kit graph's weight columns (test_traits::num_weights), all weights 1.
    constexpr int columns = kit_detail::weight_columns<traits>();
    const auto make_batch = []() { return weighted ? batch_t(columns) : batch_t(); };
    const auto insert = [](batch_t& b, vertex_t u, vertex_t v) {
      if constexpr (weighted) {
        const std::vector<weight_t> w(static_cast<std::size_t>(columns), weight_t{1});
        b.insert_edge(u, v, host_view(w));
      } else {
        b.insert_edge(u, v);
      }
    };
    std::mt19937_64 rng(7000);
    graph_model<graph_t> model = kit_detail::model_of<case_t>(size_class::small, rng);
    kit_detail::chain<case_t> c(kit_detail::resources_for<case_t>(be), model, p.props);
    const auto before = c.take();
    // Rejected: nothing changes, and the result stays current and usable.
    const auto expect_rejected = [&](const batch_t& b, const char* what) {
      SCOPED_TRACE(what);
      const std::uint64_t version = c.g->version();
      EXPECT_THROW((void)c.step(b), invalid_argument_error);
      EXPECT_EQ(c.g->version(), version);
      EXPECT_EQ(c.r->graph_version(), c.g->version());
      EXPECT_TRUE(kit_detail::same<traits>(before, c.take()));
    };
    {
      batch_t b = make_batch();
      insert(b, vertex_t{-1}, vertex_t{0});
      expect_rejected(b, "an insertion with a negative id");
    }
    {
      batch_t b = make_batch();
      b.delete_edge(vertex_t{0}, vertex_t{-2});
      expect_rejected(b, "a deletion with a negative id");
    }
    if constexpr (weighted) {
      // One weight column more than the graph has (K + 1 for a K-column graph).
      batch_t b(columns + 1);
      const std::vector<weight_t> w(static_cast<std::size_t>(columns) + 1, weight_t{1});
      b.insert_edge(vertex_t{0}, vertex_t{1}, host_view(w));
      expect_rejected(b, "a batch with one weight column more than the graph has");
    }
    // Bad options: each must throw invalid_argument_error.
    for (const std::function<void()>& bad : traits::invalid_options(c.res, *c.g)) {
      EXPECT_THROW(bad(), invalid_argument_error) << "an invalid option was accepted";
    }
    // The result still updates.
    EXPECT_NO_THROW((void)c.step(batch_t{}));
    // Counted as skipped: a deletion of a missing edge, and (set semantics) an insertion of an
    // existing edge and a self-loop.
    vertex_t u = 0;
    vertex_t v = 0;
    for (vertex_t x = 0; x < model.num_vertices && u == v; ++x) {
      for (vertex_t y = 0; y < model.num_vertices; ++y) {
        if (x != y && !model.has(x, y)) {
          u = x;
          v = y;
          break;
        }
      }
    }
    ASSERT_NE(u, v) << "the generated graph is complete";
    {
      batch_t b = make_batch();
      b.delete_edge(u, v);
      const auto s = c.step(b);
      EXPECT_EQ(s.batch.ignored_deletions, model.directions())
          << "a deletion of a missing edge is counted (once per stored direction)";
      EXPECT_EQ(s.affected, 0);
      EXPECT_TRUE(kit_detail::same<traits>(before, c.take()));
    }
    if (p.props.semantics.as_sets && !model.weights.empty()) {
      const auto existing = model.weights.begin()->first;
      batch_t b = make_batch();
      insert(b, existing.first, existing.second);
      insert(b, vertex_t{0}, vertex_t{0});
      const auto s = c.step(b);
      EXPECT_EQ(s.batch.ignored_insertions, model.directions())
          << "an insertion of an existing edge is counted (once per stored direction)";
      EXPECT_EQ(s.batch.dropped_self_loops, 1) << "a self-loop is dropped and counted";
      EXPECT_EQ(s.affected, 0);
      EXPECT_TRUE(kit_detail::same<traits>(before, c.take()));
    }
    // Duplicates in one batch: the result still equals compute().
    {
      batch_t b = make_batch();
      insert(b, u, v);
      insert(b, u, v);
      (void)c.step(b);
      kit_detail::expect_oracle(c);
    }
    // A deletion of a missing edge under missing_delete::error is rejected.
    {
      graph_properties strict = p.props;
      strict.semantics.on_missing_delete = batch_semantics::missing_delete::error;
      kit_detail::chain<case_t> s(kit_detail::resources_for<case_t>(be), model, strict);
      const auto strict_before = s.take();
      batch_t b = make_batch();
      b.delete_edge(u, v);
      const std::uint64_t version = s.g->version();
      EXPECT_THROW((void)s.step(b), invalid_argument_error);
      EXPECT_EQ(s.g->version(), version);
      EXPECT_TRUE(kit_detail::same<traits>(strict_before, s.take()));
    }
  }

  /// C9 after one batch: stats sanity.
  template <typename stats_t, typename generated_t, typename model_t>
  static void stats_sane(const resources& /*res*/, const stats_t& s, const generated_t& gen,
                         const model_t& model, const graph<vertex_t_, edge_t_, weight_t_>& g) {
    const apply_summary& a = s.batch;
    EXPECT_GE(s.affected, 0);
    EXPECT_LE(s.affected, std::max<std::int64_t>(a.num_vertices_after, 1));
    EXPECT_EQ(a.num_vertices_after, static_cast<std::int64_t>(g.num_vertices()));
    const auto requested =
        static_cast<std::int64_t>(gen.batch.num_insertions() + gen.batch.num_deletions()) *
        model.directions();  // an undirected graph counts each direction
    EXPECT_EQ(a.inserted_edges + a.updated_edges + a.ignored_insertions + a.deleted_edges +
                  a.ignored_deletions + a.dropped_self_loops,
              requested)
        << "applied + skipped != requested";
  }
};

/// The hypergraph's (ADR 0043).
template <typename case_t, typename vertex_t_, typename weight_t_>
struct container_checks<case_t, hypergraph<vertex_t_, weight_t_>> {
  using traits = typename case_t::traits;                        ///< the traits
  using hypergraph_t = hypergraph<vertex_t_, weight_t_>;         ///< the container
  using ct = container_traits<hypergraph_t>;                     ///< its axis
  using batch_t = hyperedge_batch<vertex_t_, weight_t_>;         ///< the owning batch
  static constexpr bool weighted = !is_unweighted_v<weight_t_>;  ///< has weights

  /// A batch view whose arrays point into `offsets`, `members`, `weights`, `deletions` and the
  /// incidence arrays (raw: the builder of hyperedge_batch does not make malformed batches).
  struct raw_batch {
    std::vector<std::int64_t> deletions;            ///< delete_hyperedges
    std::vector<std::int64_t> offsets;              ///< insert_offsets
    std::vector<vertex_t_> members;                 ///< insert_members
    std::vector<weight_t_> weights;                 ///< insert_weights
    std::vector<std::int64_t> incidence_hyperedge;  ///< insert_incidence_hyperedge
    std::vector<vertex_t_> incidence_vertex;        ///< insert_incidence_vertex

    /// The view.
    [[nodiscard]] hyperedge_batch_view<vertex_t_, weight_t_> view() const {
      hyperedge_batch_view<vertex_t_, weight_t_> v;
      v.delete_hyperedges = host_view(deletions);
      v.insert_offsets = host_view(offsets);
      v.insert_members = host_view(members);
      v.insert_weights = host_view(weights);
      v.insert_incidence_hyperedge = host_view(incidence_hyperedge);
      v.insert_incidence_vertex = host_view(incidence_vertex);
      return v;
    }
  };

  /// C7 under one preset on one backend: invalid batches are rejected before anything changes
  /// (invalid_argument_error; incidence edits under escher storage not_supported_error); skipped
  /// deletions and dropped members are counted; duplicates still give compute().
  static void invalid_input(backend be, const kit_preset<hypergraph_properties>& p) {
    std::mt19937_64 rng(7000);
    typename ct::model_type model = kit_detail::model_of<case_t>(size_class::small, rng);
    kit_detail::chain<case_t> c(kit_detail::resources_for<case_t>(be), model, p.props);
    const auto before = c.take();
    const vertex_t_ n = c.g->num_vertices();
    ASSERT_GT(n, 1) << "the small shape needs two vertices";
    // Rejected: nothing changes (version, state, contents), and the result stays current.
    const auto expect_rejected = [&](const hyperedge_batch_view<vertex_t_, weight_t_>& b,
                                     const char* what, bool not_supported) {
      SCOPED_TRACE(what);
      const std::uint64_t version = c.g->version();
      const std::int64_t live = c.g->num_hyperedges();
      const std::int64_t bound = c.g->hyperedge_id_bound();
      if (not_supported) {
        EXPECT_THROW((void)traits::template update<hypergraph_t>(c.res, *c.g, b, *c.r),
                     not_supported_error);
      } else {
        EXPECT_THROW((void)traits::template update<hypergraph_t>(c.res, *c.g, b, *c.r),
                     invalid_argument_error);
      }
      EXPECT_EQ(c.g->version(), version);
      EXPECT_EQ(c.g->num_hyperedges(), live);
      EXPECT_EQ(c.g->hyperedge_id_bound(), bound);
      EXPECT_EQ(c.r->graph_version(), c.g->version());
      EXPECT_TRUE(kit_detail::same<traits>(before, c.take()));
    };
    const auto one = [&](std::vector<vertex_t_> members, std::int64_t weight) {
      raw_batch b;
      b.offsets = {0, static_cast<std::int64_t>(members.size())};
      b.members = std::move(members);
      if constexpr (weighted) b.weights = {static_cast<weight_t_>(weight)};
      return b;
    };
    {
      const raw_batch b = one({0, -1}, 1);
      expect_rejected(b.view(), "a member with a negative id", false);
    }
    {
      const raw_batch b = one({0, n}, 1);
      expect_rejected(b.view(), "a member at num_vertices", false);
    }
    {
      raw_batch b = one({}, 1);
      expect_rejected(b.view(), "an empty hyperedge", false);
    }
    {
      raw_batch b = one({0, 1}, 1);
      b.offsets = {0, 3};  // three members announced, two given
      expect_rejected(b.view(), "malformed offsets", false);
    }
    {
      raw_batch b = one({0, 1}, 1);
      b.deletions = {0};  // the deletion must not happen either
      if constexpr (weighted) {
        b.weights = {weight_t_{0}};
        expect_rejected(b.view(), "a weight of 0", false);
      } else {
        b.weights.resize(1);
        expect_rejected(b.view(), "weights on an unweighted batch", false);
      }
    }
    if (p.props.storage == hypergraph_storage::escher) {
      // escher storage refuses incidence edits (slack_csr only in 0.4, HD9).
      raw_batch b = one({0, 1}, 1);
      b.incidence_hyperedge = {0};
      b.incidence_vertex = {1};
      expect_rejected(b.view(), "an incidence edit (slack_csr storage only)", true);
    }
    // Bad options: each must throw invalid_argument_error.
    for (const std::function<void()>& bad : traits::invalid_options(c.res, *c.g)) {
      EXPECT_THROW(bad(), invalid_argument_error) << "an invalid option was accepted";
    }
    // The result still updates.
    EXPECT_NO_THROW((void)c.step(batch_t{}));
    // Counted as skipped: dead, out-of-range and negative ids; nothing else changes.
    std::int64_t dead = -1;
    for (std::int64_t id = 0; id < c.g->hyperedge_id_bound() && dead < 0; ++id) {
      if (model.live.count(id) == 0) dead = id;
    }
    {
      batch_t b;
      b.delete_hyperedge(c.g->hyperedge_id_bound());
      b.delete_hyperedge(-7);
      b.delete_hyperedge(std::numeric_limits<std::int64_t>::max());
      if (dead >= 0) b.delete_hyperedge(dead);
      const auto s = c.step(b);
      EXPECT_EQ(s.batch.ignored_deletions, dead >= 0 ? 4 : 3)
          << "deletions of dead, out-of-range and negative ids are counted";
      EXPECT_EQ(s.batch.deleted_hyperedges, 0);
      EXPECT_EQ(s.batch.skipped_ops, s.batch.ignored_deletions + s.batch.dropped_members);
      EXPECT_EQ(s.affected, 0);
      EXPECT_TRUE(kit_detail::same<traits>(before, c.take()));
    }
    // A repeated deletion: the first deletes, the second is counted.
    if (!model.live.empty()) {
      const std::int64_t id = model.live.begin()->first;
      batch_t b;
      b.delete_hyperedge(id);
      b.delete_hyperedge(id);
      const auto s = c.step(b);
      EXPECT_EQ(s.batch.deleted_hyperedges, 1);
      EXPECT_EQ(s.batch.ignored_deletions, 1) << "a repeated deletion is counted";
      model.live.erase(id);
      kit_detail::expect_oracle(c);
    }
    // Repeated members: dropped and counted; the result still equals compute().
    {
      batch_t b;
      const std::vector<vertex_t_> members = {1, 0, 1, 0, 1};
      if constexpr (weighted) {
        b.insert_hyperedge(host_view(members), weight_t_{3});
      } else {
        b.insert_hyperedge(host_view(members));
      }
      const auto s = c.step(b);
      EXPECT_EQ(s.batch.dropped_members, 3) << "repeated members are dropped and counted";
      EXPECT_EQ(s.batch.inserted_hyperedges, 1);
      kit_detail::expect_oracle(c);
    }
  }

  /// C9 after one batch: stats sanity (the summary's arithmetic, the inserted ids, the counts the
  /// generator expects).
  template <typename stats_t>
  static void stats_sane(const resources& res, const stats_t& s,
                         const typename ct::generated_type& gen,
                         const typename ct::model_type& /*model*/, const hypergraph_t& h) {
    const hyper_apply_summary& a = s.batch;
    EXPECT_GE(s.affected, 0);
    EXPECT_LE(s.affected,
              std::max<std::int64_t>({static_cast<std::int64_t>(h.num_vertices()), a.id_bound_after,
                                      a.inserted_hyperedges + a.deleted_hyperedges, 1}));
    const auto requested = static_cast<std::int64_t>(gen.batch.view().num_insertions() +
                                                     gen.batch.view().num_deletions());
    EXPECT_EQ(a.inserted_hyperedges + a.deleted_hyperedges + a.ignored_deletions, requested)
        << "applied + skipped != requested";
    EXPECT_EQ(a.ignored_deletions, gen.expected_ignored);
    EXPECT_EQ(a.dropped_members, gen.expected_dropped);
    EXPECT_EQ(a.skipped_ops, a.ignored_deletions + a.dropped_members + gen.expected_skipped_edits)
        << "skipped_ops counts every skipped operation";
    EXPECT_EQ(a.deleted_hyperedges, static_cast<std::int64_t>(gen.deleted.size()));
    // The incidence edits (slack_csr storage): applied + skipped = requested, as the model says.
    const auto edits =
        static_cast<std::int64_t>(gen.batch.view().delete_incidence_hyperedge.size() +
                                  gen.batch.view().insert_incidence_hyperedge.size());
    EXPECT_EQ(a.inserted_incidences + a.deleted_incidences +
                  (a.skipped_ops - a.ignored_deletions - a.dropped_members),
              edits)
        << "applied + skipped != requested incidence edits";
    EXPECT_EQ(a.inserted_incidences, gen.expected_additions);
    EXPECT_EQ(a.deleted_incidences, gen.expected_removals);
    EXPECT_EQ(a.num_hyperedges_after, h.num_hyperedges());
    EXPECT_EQ(a.id_bound_after, h.hyperedge_id_bound());
    ASSERT_EQ(static_cast<std::int64_t>(a.inserted_ids.size()), a.inserted_hyperedges);
    // The inserted ids are distinct, live, below the bound and hold the inserted hyperedges.
    std::vector<std::int64_t> sorted = a.inserted_ids;
    std::sort(sorted.begin(), sorted.end());
    EXPECT_TRUE(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end())
        << "an id was given twice";
    const auto view = h.h2v();
    const std::vector<std::int64_t> ptr = to_vector(res, view.row_ptr);
    const std::vector<vertex_t_> cols = to_vector(res, view.col_ind);
    for (std::size_t i = 0; i < a.inserted_ids.size(); ++i) {
      const std::int64_t id = a.inserted_ids[i];
      ASSERT_TRUE(id >= 0 && id < a.id_bound_after) << "inserted id " << id << " is out of range";
      const std::vector<vertex_t_> row(cols.begin() + ptr[static_cast<std::size_t>(id)],
                                       cols.begin() + ptr[static_cast<std::size_t>(id) + 1]);
      EXPECT_EQ(row, gen.inserted[i].members) << "inserted hyperedge " << i << " (id " << id << ")";
    }
  }
};

/// The float slotted axis's (ADR 0076): label_propagation's similarity graphs with vertex
/// batches under net_effect() (ADR 0069).
template <typename case_t, typename vertex_t_, typename edge_t_, typename weight_t_>
struct container_checks<case_t, slotted_axis<graph<vertex_t_, edge_t_, weight_t_>>> {
  using traits = typename case_t::traits;                ///< the traits
  using graph_t = graph<vertex_t_, edge_t_, weight_t_>;  ///< the container
  using ct = container_traits<slotted_axis<graph_t>>;    ///< its axis
  using batch_t = edge_batch<vertex_t_, weight_t_>;      ///< the owning batch
  using view_t = edge_batch_view<vertex_t_, weight_t_>;  ///< the batch view
  using model_t = typename ct::model_type;               ///< the model

  /// C7 under the preset on one backend: edge deletions (not_supported_error), out-of-range ids
  /// and endpoints, re-insertions of active and deleted ids, ids listed twice, a labelled vertex
  /// deleted in the same batch, labels that do not match the insertions (invalid_argument_error),
  /// a row overflow (capacity_error) and bad options are refused before anything changes (the
  /// overflow of a CUDA graph is found on the device after the commit: the graph is poisoned);
  /// an edge to a deleted vertex is dropped and counted.
  static void invalid_input(backend be, const kit_preset<graph_properties>& p) {
    std::mt19937_64 rng(7000);
    model_t model = kit_detail::model_of<case_t>(size_class::small, rng);
    kit_detail::chain<case_t> c(kit_detail::resources_for<case_t>(be), model, p.props);
    // A departure first, so that the graph has deleted vertices.
    const auto leave = ct::random_batch(model, vertex_mix::departure, rng);
    (void)c.step(ct::batch_of(leave));
    const auto before = c.take();
    const auto n = static_cast<vertex_t_>(c.g->num_vertices());
    vertex_t_ a = -1;
    vertex_t_ b = -1;
    vertex_t_ d = -1;
    vertex_t_ z = -1;
    vertex_t_ z_seed = -1;
    for (vertex_t_ v = 0; v < n; ++v) {
      const std::uint8_t st = model.state[static_cast<std::size_t>(v)];
      if (st == model_t::active) {
        if (a < 0) {
          a = v;
        } else if (b < 0) {
          b = v;
        }
      } else if (st == model_t::deleted && d < 0) {
        d = v;
      } else if (st == model_t::inactive) {
        if (kit_seed_label(v) >= 0 && z_seed < 0) {
          z_seed = v;
        } else if (kit_seed_label(v) < 0 && z < 0) {
          z = v;
        }
      }
    }
    ASSERT_TRUE(a >= 0 && b >= 0 && d >= 0 && z >= 0 && z_seed >= 0)
        << "the small model needs active, deleted and inactive vertices";
    const auto expect_refused = [&](const view_t& v, const char* what, bool not_supported) {
      SCOPED_TRACE(what);
      const std::uint64_t version = c.g->version();
      const auto active = c.g->num_active_vertices();
      const auto edges = c.g->num_edges();
      if (not_supported) {
        EXPECT_THROW((void)traits::template update<graph_t>(c.res, *c.g, v, *c.r),
                     not_supported_error);
      } else {
        EXPECT_THROW((void)traits::template update<graph_t>(c.res, *c.g, v, *c.r),
                     invalid_argument_error);
      }
      EXPECT_EQ(c.g->version(), version);
      EXPECT_EQ(c.g->num_active_vertices(), active);
      EXPECT_EQ(c.g->num_edges(), edges);
      EXPECT_EQ(c.r->graph_version(), c.g->version());
      EXPECT_TRUE(kit_detail::same<traits>(before, c.take()));
    };
    const weight_t_ w{0.75F};
    {
      batch_t x(1);
      x.delete_edge(a, b);
      expect_refused(x.view(), "an edge deletion (not supported on slotted rows)", true);
    }
    {
      batch_t x(1);
      x.insert_vertex(n);
      expect_refused(x.view(), "an inserted id out of range", false);
    }
    {
      batch_t x(1);
      x.delete_vertex(vertex_t_{-1});
      expect_refused(x.view(), "a deleted id out of range", false);
    }
    {
      batch_t x(1);
      x.insert_vertex(z);
      x.insert_edge(z, n, {w});
      expect_refused(x.view(), "an edge endpoint out of range", false);
    }
    {
      batch_t x(1);
      x.insert_vertex(a);
      expect_refused(x.view(), "the re-insertion of an active id", false);
    }
    {
      batch_t x(1);
      x.insert_vertex(d);
      expect_refused(x.view(), "the re-insertion of a deleted id (single-use ids)", false);
    }
    {
      batch_t x(1);
      x.insert_vertex(z);
      x.insert_vertex(z);
      expect_refused(x.view(), "an id inserted twice in one batch", false);
    }
    {
      batch_t x(1);
      x.delete_vertex(a);
      x.delete_vertex(a);
      expect_refused(x.view(), "an id deleted twice in one batch", false);
    }
    {
      batch_t x(1);
      x.insert_vertex(z_seed, kit_seed_label(z_seed));
      x.delete_vertex(z_seed);
      expect_refused(x.view(), "a labelled vertex deleted in the same batch (GT and Del)", false);
    }
    {
      const std::vector<std::int8_t> labels = {0};
      view_t x;
      x.num_weights = 1;
      x.insert_vertex_labels = host_view(labels);
      expect_refused(x, "a label on a vertex not being inserted", false);
    }
    {
      const std::vector<vertex_t_> ids = {z};
      const std::vector<std::int8_t> labels = {2};
      view_t x;
      x.num_weights = 1;
      x.insert_vertices = host_view(ids);
      x.insert_vertex_labels = host_view(labels);
      expect_refused(x, "a label other than -1, 0 or 1", false);
    }
    // Bad options.
    for (const std::function<void()>& bad : traits::invalid_options(c.res, *c.g)) {
      EXPECT_THROW(bad(), invalid_argument_error) << "an invalid option was accepted";
    }
    // The result still updates.
    EXPECT_NO_THROW((void)c.step(batch_t(1)));
    // Counted: an edge to a deleted vertex is dropped (once per stored direction).
    {
      batch_t x(1);
      x.insert_edge(a, d, {w});
      const auto s = c.step(x);
      EXPECT_EQ(s.batch.dropped_insertions, 2) << "an edge to a deleted vertex is dropped";
      EXPECT_EQ(s.batch.inserted_edges, 0);
      EXPECT_TRUE(ct::matches(*c.g, model));
    }
    kit_detail::expect_oracle(c);
    // A row overflow: the edge (a, b) once more than a's row holds.
    {
      batch_t x(1);
      const auto copies =
          static_cast<std::int64_t>(model.capacity[static_cast<std::size_t>(a)]) + 1;
      for (std::int64_t i = 0; i < copies; ++i) {
        x.insert_edge(a, b, {w});
      }
      if (c.g->properties().layout == row_layout::slack) {
        // Slack rows (M10b, ADR 0103): the row moves to the tail of the arena instead (on a
        // clone: the model does not know these parallel entries).
        SCOPED_TRACE("a row overflow on slack rows: the row moves");
        graph_t copy = c.g->clone(c.res);
        const apply_summary s = copy.apply(c.res, x.view());
        EXPECT_TRUE(s.relocated_rows >= 1 || s.compactions == 1);
        EXPECT_EQ(s.inserted_edges, 2 * copies);
        EXPECT_NO_THROW(copy.check_integrity(c.res));
      } else if (be == backend::cuda) {
        // Found on the device after the commit (ADR 0074): capacity_error, the graph poisoned.
        SCOPED_TRACE("a row overflow on the device");
        EXPECT_THROW((void)c.step(x), capacity_error);
        EXPECT_ANY_THROW((void)c.g->apply(c.res, batch_t(1).view()))
            << "a poisoned graph refuses the next batch";
      } else {
        SCOPED_TRACE("a row overflow (refused before anything changes)");
        const std::uint64_t version = c.g->version();
        const auto edges = c.g->num_edges();
        const auto kept = c.take();
        EXPECT_THROW((void)c.step(x), capacity_error);
        EXPECT_EQ(c.g->version(), version);
        EXPECT_EQ(c.g->num_edges(), edges);
        EXPECT_TRUE(kit_detail::same<traits>(kept, c.take()));
        EXPECT_NO_THROW((void)c.step(batch_t(1)));
      }
    }
  }

  /// C9 after one batch: stats sanity (what the commit must report, from the model).
  template <typename stats_t, typename generated_t, typename model_type_>
  static void stats_sane(const resources& /*res*/, const stats_t& s, const generated_t& gen,
                         const model_type_& model, const graph_t& g) {
    const apply_summary& a = s.batch;
    EXPECT_GE(s.affected, 0);
    EXPECT_LE(s.affected, static_cast<std::int64_t>(g.num_vertices()));
    EXPECT_EQ(a.num_vertices_after, static_cast<std::int64_t>(g.num_vertices()));
    EXPECT_EQ(a.inserted_vertices, gen.expected_inserted) << "|Ins \\ Del|";
    EXPECT_EQ(a.deleted_vertices, gen.expected_deleted) << "|Del and V_t|";
    EXPECT_EQ(a.inserted_edges, 2 * gen.expected_live) << "the entries appended";
    EXPECT_EQ(a.dropped_insertions, 2 * gen.expected_dropped) << "the entries dropped";
    EXPECT_EQ(a.inserted_edges + a.dropped_insertions,
              2 * static_cast<std::int64_t>(gen.batch.num_insertions()))
        << "applied + skipped != requested";
    EXPECT_EQ(a.deleted_edges + a.updated_edges + a.ignored_deletions, 0);
    EXPECT_EQ(static_cast<std::int64_t>(g.num_active_vertices()), model.active_count);
  }
};

// ------------------------------------------------------------------------------------------------
// The suite
// ------------------------------------------------------------------------------------------------

/// The typed suite of the kit; DYNG_CONFORMANCE_SUITE instantiates it for one algorithm.
template <typename case_t>
class conformance : public ::testing::Test {};

TYPED_TEST_SUITE_P(conformance);

// C0: the traits agree with the registry (the manifest), which lists a sequential backend first.
TYPED_TEST_P(conformance, C0_TheTraitsAgreeWithTheRegistry) {
  using traits = typename TypeParam::traits;
  using ct = kit_detail::axis<TypeParam>;
  const algorithm_info* info = kit_detail::info_of<traits>();
  ASSERT_NE(info, nullptr) << traits::name << " is not in dyng::algorithms() (its manifest, "
                           << "scripts/regen.py, or DYNG_ALGORITHMS)";
  EXPECT_EQ(info->oracle, traits::oracle) << "the manifest's oracle differs from the traits'";
  EXPECT_EQ(info->determinism_level, traits::level) << "the manifest's determinism differs";
  ASSERT_FALSE(info->backends.empty());
  EXPECT_EQ(info->backends.front(), backend::sequential)
      << "invariant I8: every algorithm has the sequential reference backend";
  EXPECT_EQ(info->container, ct::kind)
      << "the manifest's container differs from the traits' container types";
  // The kit runs the manifest's backends only: a backend the library runs but the manifest omits
  // would lose its conformance coverage silently (and the registry would misreport it).
  using graph_t = typename TypeParam::graph_type;
  for (const backend b : test::suite_backends()) {
    if (std::find(info->backends.begin(), info->backends.end(), b) != info->backends.end()) {
      continue;
    }
    SCOPED_TRACE(std::string(to_string(b)) + " (not in the manifest)");
    std::mt19937_64 rng(10);
    const resources res = kit_detail::resources_for<TypeParam>(b);
    const graph_t g = ct::build(kit_detail::model_of<TypeParam>(size_class::tiny, rng), res,
                                kit_detail::presets<TypeParam>().front().props);
    EXPECT_THROW((void)traits::template compute<graph_t>(res, g, engine::automatic),
                 not_supported_error)
        << traits::name << " runs on " << to_string(b)
        << ", which its manifest does not list in `backends`";
  }
  if (kit_detail::backends<traits>().empty()) {
    GTEST_SKIP() << "no backend of " << traits::name << " in this test binary";
  }
}

// C1: an empty batch changes nothing.
TYPED_TEST_P(conformance, C1_AnEmptyBatchChangesNothing) {
  using traits = typename TypeParam::traits;
  using graph_t = typename TypeParam::graph_type;
  using ct = kit_detail::axis<TypeParam>;
  for (const backend b : kit_detail::backends<traits>()) {
    SCOPED_TRACE(std::string(to_string(b)));
    for (const auto& p : kit_detail::presets<TypeParam>()) {
      SCOPED_TRACE(p.label);
      for (const size_class size : {size_class::tiny, size_class::small}) {
        std::mt19937_64 rng(11);
        kit_detail::chain<TypeParam> c(kit_detail::resources_for<TypeParam>(b),
                                       kit_detail::model_of<TypeParam>(size, rng), p.props);
        const auto before = c.take();
        const std::uint64_t version = c.g->version();
        const typename kit_detail::chain<TypeParam>::batch_type empty;
        const auto s = c.step(empty);
        EXPECT_EQ(s.affected, 0);
        EXPECT_TRUE(kit_detail::same<traits>(before, c.take()));
        EXPECT_EQ(ct::changed(s.batch), 0);
        EXPECT_EQ(c.r->graph_version(), c.g->version());
        EXPECT_GE(c.g->version(), version);
        (void)sizeof(graph_t);
      }
    }
  }
}

// C2: the oracle over random graphs x sizes x batch mixes x three consecutive batches.
TYPED_TEST_P(conformance, C2_UpdateChainsEqualTheOracle) {
  using traits = typename TypeParam::traits;
  using ct = kit_detail::axis<TypeParam>;
  for (const backend b : kit_detail::backends<traits>()) {
    SCOPED_TRACE(std::string(to_string(b)));
    for (const auto& p : kit_detail::presets<TypeParam>()) {
      SCOPED_TRACE(p.label);
      for (const std::uint64_t seed : test::test_seeds(2000, 2)) {
        SCOPED_TRACE(test::seed_trace(seed));
        for (const size_class size : {size_class::tiny, size_class::small, size_class::medium}) {
          for (const auto mix : ct::mixes(kit_check::c2)) {
            if (!ct::mix_applies(mix, p.props)) {
              continue;
            }
            SCOPED_TRACE("size " + std::to_string(static_cast<int>(size)) + ", mix " +
                         std::string(to_string(mix)));
            std::mt19937_64 rng(seed * 131 + static_cast<std::uint64_t>(size) * 17 +
                                static_cast<std::uint64_t>(mix));
            typename ct::model_type model = kit_detail::model_of<TypeParam>(size, rng);
            kit_detail::chain<TypeParam> c(kit_detail::resources_for<TypeParam>(b), model, p.props);
            kit_detail::expect_oracle(c);
            for (int step = 0; step < 3; ++step) {
              SCOPED_TRACE("batch " + std::to_string(step));
              const typename ct::generated_type gen = ct::random_batch(model, mix, rng, p.props);
              ct::observe(model, gen, c.step(ct::batch_of(gen)).batch);
              ASSERT_TRUE(ct::matches(*c.g, model));
              kit_detail::expect_oracle(c);
              if (::testing::Test::HasFailure()) {
                return;  // the first failing chain is enough (its seed is in the trace)
              }
            }
          }
        }
      }
    }
  }
}

// C3: the backends agree at the declared level (sequential first, the reference).
TYPED_TEST_P(conformance, C3_BackendsAgree) {
  using traits = typename TypeParam::traits;
  using graph_t = typename TypeParam::graph_type;
  using ct = kit_detail::axis<TypeParam>;
  const std::vector<backend> backends = kit_detail::comparison_backends<traits>();
  if (backends.size() < 2) {
    GTEST_SKIP() << "only one backend of " << traits::name << " in this build";
  }
  for (const auto& p : kit_detail::presets<TypeParam>()) {
    SCOPED_TRACE(p.label);
    for (const std::uint64_t seed : test::test_seeds(3000, 2)) {
      SCOPED_TRACE(test::seed_trace(seed));
      for (const auto mix : ct::mixes(kit_check::c3)) {
        if (!ct::mix_applies(mix, p.props)) {
          continue;
        }
        SCOPED_TRACE("mix " + std::string(to_string(mix)));
        std::mt19937_64 rng(seed * 7 + static_cast<std::uint64_t>(mix));
        typename ct::model_type model = kit_detail::model_of<TypeParam>(size_class::small, rng);
        std::vector<kit_detail::chain<TypeParam>> chains;
        chains.reserve(backends.size());
        for (const backend b : backends) {
          chains.emplace_back(kit_detail::resources_for<TypeParam>(b), model, p.props);
        }
        for (std::size_t i = 1; i < chains.size(); ++i) {
          EXPECT_TRUE(kit_detail::same_across_backends<traits>(chains[0].take(), chains[i].take()))
              << "compute() on " << to_string(backends[i]) << " differs from sequential";
        }
        for (int step = 0; step < 3; ++step) {
          SCOPED_TRACE("batch " + std::to_string(step));
          const typename ct::generated_type gen = ct::random_batch(model, mix, rng, p.props);
          const auto first = chains[0].step(ct::batch_of(gen));
          ct::observe(model, gen, first.batch);
          const auto reference = kit_detail::counters_across_backends<traits, graph_t>(first);
          const auto expected = chains[0].take();
          for (std::size_t i = 1; i < chains.size(); ++i) {
            SCOPED_TRACE(std::string(to_string(backends[i])));
            EXPECT_EQ((kit_detail::counters_across_backends<traits, graph_t>(
                          chains[i].step(ct::batch_of(gen)))),
                      reference);
            EXPECT_TRUE(kit_detail::same_across_backends<traits>(expected, chains[i].take()));
          }
        }
      }
    }
  }
}

// C4: the fused engine equals the operators engine and the lean engine where a backend has both.
TYPED_TEST_P(conformance, C4_EnginesAgree) {
  using traits = typename TypeParam::traits;
  const std::vector<backend> backends = kit_detail::backends<traits>();
  bool compared = false;
  for (const engine other : {engine::operators, engine::lean}) {
    SCOPED_TRACE("fused against " + std::string(to_string(other)));
    // Every engine is compared, whatever the one before it returned.
    compared = kit_detail::engines_agree<TypeParam>(backends, other) || compared;
  }
  if (!compared) {
    GTEST_SKIP() << "no backend of " << traits::name
                 << " in this build has a fused engine and an operators or a lean engine";
  }
}

// C5: a batch followed by its inverse returns the original result.
TYPED_TEST_P(conformance, C5_ABatchAndItsInverseCancel) {
  using traits = typename TypeParam::traits;
  using graph_t = typename TypeParam::graph_type;
  if (!traits::history_independent) {
    GTEST_SKIP() << traits::name << " is not history-independent";
  }
  using ct = kit_detail::axis<TypeParam>;
  for (const backend b : kit_detail::backends<traits>()) {
    SCOPED_TRACE(std::string(to_string(b)));
    for (const auto& p : kit_detail::presets<TypeParam>()) {
      SCOPED_TRACE(p.label);
      for (const std::uint64_t seed : test::test_seeds(5000, 2)) {
        SCOPED_TRACE(test::seed_trace(seed));
        for (const auto mix : ct::mixes(kit_check::c5)) {
          if (!ct::mix_applies(mix, p.props)) {
            continue;
          }
          SCOPED_TRACE("mix " + std::string(to_string(mix)));
          std::mt19937_64 rng(seed * 3 + static_cast<std::uint64_t>(mix));
          typename ct::model_type model = kit_detail::model_of<TypeParam>(size_class::small, rng);
          kit_detail::chain<TypeParam> c(kit_detail::resources_for<TypeParam>(b), model, p.props);
          const auto before = c.take();
          // By content where the traits say so (content_snapshot: a result indexed by ids the
          // container chooses), else the snapshot itself.
          const auto content = [&c]() {
            if constexpr (kit_detail::has_content_snapshot<traits, graph_t>::value) {
              return traits::template content_snapshot<graph_t>(c.res, *c.r, *c.g);
            } else {
              return c.take();
            }
          };
          const auto before_content = content();
          const typename ct::generated_type gen = ct::random_batch(model, mix, rng, p.props);
          ASSERT_TRUE(ct::invertible(gen));
          const auto forward = c.step(ct::batch_of(gen));
          ct::observe(model, gen, forward.batch);
          // Graphs: the inverse the generator recorded (with the old weights); hypergraphs: built
          // from the forward batch's hyper_apply_summary (its inserted ids) and the deleted
          // member sets.
          const typename ct::generated_type inverse = ct::inverse(model, gen, forward.batch);
          ct::observe(model, inverse, c.step(ct::batch_of(inverse)).batch);
          if constexpr (kit_detail::has_content_snapshot<traits, graph_t>::value) {
            (void)before;
            EXPECT_EQ(before_content, content()) << "the result by content differs";
          } else {
            (void)before_content;
            EXPECT_TRUE(kit_detail::same<traits>(before, c.take()));
          }
          (void)sizeof(graph_t);
        }
      }
    }
  }
}

// C6: two runs give identical output (and deterministic counters).
TYPED_TEST_P(conformance, C6_RunsAreDeterministic) {
  using traits = typename TypeParam::traits;
  using graph_t = typename TypeParam::graph_type;
  using ct = kit_detail::axis<TypeParam>;
  for (const backend b : kit_detail::backends<traits>()) {
    SCOPED_TRACE(std::string(to_string(b)));
    for (const auto& p : kit_detail::presets<TypeParam>()) {
      SCOPED_TRACE(p.label);
      for (const size_class size : {size_class::small, size_class::medium}) {
        for (const auto mix : ct::mixes(kit_check::c6)) {
          if (!ct::mix_applies(mix, p.props)) {
            continue;
          }
          SCOPED_TRACE("mix " + std::string(to_string(mix)));
          std::mt19937_64 rng(6000 + static_cast<std::uint64_t>(mix));
          typename ct::model_type model = kit_detail::model_of<TypeParam>(size, rng);
          kit_detail::chain<TypeParam> first(kit_detail::resources_for<TypeParam>(b), model,
                                             p.props);
          kit_detail::chain<TypeParam> second(kit_detail::resources_for<TypeParam>(b), model,
                                              p.props);
          EXPECT_TRUE(kit_detail::same<traits>(first.take(), second.take()));
          for (int step = 0; step < 3; ++step) {
            const typename ct::generated_type gen = ct::random_batch(model, mix, rng, p.props);
            const auto s1 = first.step(ct::batch_of(gen));
            ct::observe(model, gen, s1.batch);
            EXPECT_EQ((kit_detail::counters<traits, graph_t>(s1)),
                      (kit_detail::counters<traits, graph_t>(second.step(ct::batch_of(gen)))));
            EXPECT_TRUE(kit_detail::same<traits>(first.take(), second.take()));
          }
        }
      }
    }
  }
}

// C7: invalid input is rejected with the documented exception (and changes nothing), or counted
// as skipped per the batch semantics (container_checks::invalid_input).
TYPED_TEST_P(conformance, C7_InvalidInputIsRejectedOrCounted) {
  using traits = typename TypeParam::traits;
  for (const backend be : kit_detail::backends<traits>()) {
    SCOPED_TRACE(std::string(to_string(be)));
    for (const auto& p : kit_detail::presets<TypeParam>()) {
      SCOPED_TRACE(p.label);
      container_checks<TypeParam>::invalid_input(be, p);
      if (::testing::Test::HasFatalFailure()) {
        return;
      }
    }
  }
}

// C8: budgets of the algorithm phase once reserved (DYNG_DEBUG_BUDGETS builds; invariant I9),
// with engine::automatic and, where a backend has them, engine::operators (a device without
// cooperative launch runs that engine under engine::automatic: M7) and engine::lean. Each engine
// is measured once.
TYPED_TEST_P(conformance, C8_TheAlgorithmPhaseStaysWithinItsBudget) {
  using traits = typename TypeParam::traits;
  using ct = kit_detail::axis<TypeParam>;
  if (!detail::budgets_enabled()) {
    GTEST_SKIP() << "not a DYNG_DEBUG_BUDGETS build (the dev presets are)";
  }
  namespace fw = ::dyng::detail::framework;
  // Strict budgets: an excess throws internal_error here (a Debug build of the library only logs
  // it, framework/budgets.hpp).
  const fw::strict_budgets_scope strict;
  for (const backend b : kit_detail::backends<traits>()) {
    SCOPED_TRACE(std::string(to_string(b)));
    for (const auto& p : kit_detail::presets<TypeParam>()) {
      SCOPED_TRACE(p.label);
      for (const size_class size : {size_class::small, size_class::medium}) {
        for (const auto mix : ct::mixes(kit_check::c8)) {
          if (!ct::mix_applies(mix, p.props)) {
            continue;
          }
          SCOPED_TRACE("mix " + std::string(to_string(mix)));
          std::vector<engine> measured_engines;  // what engine_used said of the measured updates
          const auto already_measured = [&measured_engines](engine e) {
            return std::find(measured_engines.begin(), measured_engines.end(), e) !=
                   measured_engines.end();
          };
          for (const engine e : {engine::automatic, engine::operators, engine::lean}) {
            SCOPED_TRACE("engine " + std::string(to_string(e)));
            if (already_measured(e)) {
              continue;  // engine::automatic already measured this engine
            }
            std::mt19937_64 rng(8000 + static_cast<std::uint64_t>(mix));
            typename ct::model_type model = kit_detail::model_of<TypeParam>(size, rng);
            const typename ct::model_type base = model;
            const typename ct::generated_type gen = ct::random_batch(model, mix, rng, p.props);
            const resources res = kit_detail::resources_for<TypeParam>(b);
            // The steady state ("once reserved"): a twin result on the same graph takes the same
            // batch first, so the handle's pooled workspaces have the batch's shapes; the measured
            // update then reserves nothing. The OpenMP engines' per-thread lists grow with the
            // largest share a thread has taken so far (the dynamic schedule), so a measured run
            // that still reserved is repeated after another warm-up (at most five times).
            std::optional<kit_detail::chain<TypeParam>> measured;
            fw::budget_report report;
            typename traits::stats stats{};
            bool counted = false;
            bool missing_engine = false;
            for (int attempt = 0; attempt < 5; ++attempt) {
              std::optional<kit_detail::chain<TypeParam>> warm;
              try {
                warm.emplace(res, base, p.props, e);
              } catch (const not_supported_error&) {
                missing_engine = true;  // the backend does not run this engine
                break;
              }
              (void)warm->step(ct::batch_of(gen));
              measured.emplace(res, base, p.props, e);
              host_allocation_counter armed;
              counted = armed.counting();
              try {
                stats = measured->step(ct::batch_of(gen));
              } catch (const internal_error& err) {
                ADD_FAILURE() << "the budget check failed: " << err.what();
                break;
              }
              armed.stop();
              report = fw::last_budget_report();
              if (!report.reserving()) {
                break;
              }
            }
            if (::testing::Test::HasFailure()) {
              return;
            }
            if (missing_engine || already_measured(stats.engine_used)) {
              continue;  // the backend does not have this engine (or ignores the choice)
            }
            measured_engines.push_back(stats.engine_used);
            EXPECT_TRUE(report.measured);
            EXPECT_FALSE(report.reserving())
                << "the steady-state update still reserved (" << report.used.reservations
                << " times) after five warm-ups";
            EXPECT_EQ(report.used.own_allocations(), 0)
                << report.used.allocated_bytes << " bytes"
                << (counted ? " (library memory and host heap)" : " (library memory)");
            EXPECT_EQ(report.limit.allocations, 0) << "the problem declares no steady-state budget";
            const std::int64_t expected = kit_detail::expected_host_syncs<traits>(b, stats);
            if (expected == run_dependent_budget) {
              // The budget depends on counters the stats do not carry: the problem's own bound.
              EXPECT_NE(report.limit.host_syncs, fw::budget::unlimited)
                  << "the problem declares no steady-state budget";
              EXPECT_LE(report.used.own_host_syncs(), report.limit.host_syncs);
            } else {
              EXPECT_LE(report.used.own_host_syncs(), expected);
              EXPECT_EQ(report.limit.host_syncs, expected)
                  << "the problem's budget differs from the traits'";
            }
            const detail::budget_counters commit = fw::last_commit_counts();
            ::testing::Test::RecordProperty(
                "commit_allocations_" + std::string(to_string(b)),
                static_cast<int>(commit.allocations));  // container growth: reported only
            if constexpr (traits::oracle == oracle_kind::compute) {
              EXPECT_TRUE(kit_detail::same<traits>(measured->recompute(), measured->take()));
            } else {
              // oracle_kind::reference: update() and compute() are both near the reference, not
              // equal to each other (label_propagation: DynLP and IrLP).
              EXPECT_TRUE(traits::template near_reference<typename TypeParam::graph_type>(
                  measured->res, *measured->g, measured->take()));
            }
          }
        }
      }
    }
  }
}

// C9: stats sanity.
TYPED_TEST_P(conformance, C9_StatsAreSane) {
  using traits = typename TypeParam::traits;
  using ct = kit_detail::axis<TypeParam>;
  for (const backend b : kit_detail::backends<traits>()) {
    SCOPED_TRACE(std::string(to_string(b)));
    for (const auto& p : kit_detail::presets<TypeParam>()) {
      SCOPED_TRACE(p.label);
      for (const auto mix : ct::mixes(kit_check::c9)) {
        if (!ct::mix_applies(mix, p.props)) {
          continue;
        }
        SCOPED_TRACE("mix " + std::string(to_string(mix)));
        std::mt19937_64 rng(9000 + static_cast<std::uint64_t>(mix));
        typename ct::model_type model = kit_detail::model_of<TypeParam>(size_class::small, rng);
        kit_detail::chain<TypeParam> c(kit_detail::resources_for<TypeParam>(b), model, p.props);
        for (int step = 0; step < 3; ++step) {
          const typename ct::generated_type gen = ct::random_batch(model, mix, rng, p.props);
          const auto s = c.step(ct::batch_of(gen));
          ct::observe(model, gen, s.batch);
          container_checks<TypeParam>::stats_sane(c.res, s, gen, model, *c.g);
          EXPECT_NE(s.engine_used, engine::automatic) << "the stats name the engine that ran";
          EXPECT_TRUE(s.converged);
        }
      }
    }
  }
}

// C10: one dyng::update of several results equals each update alone on a copy of the graph, for
// every other registered algorithm of this build on the same graph type and backend.
TYPED_TEST_P(conformance, C10_OneUpdateOfSeveralResultsEqualsSeparateUpdates) {
  using traits = typename TypeParam::traits;
  using graph_t = typename TypeParam::graph_type;
  using ct = kit_detail::axis<TypeParam>;
  int partners = 0;
  for_each_type(typename kit_detail::partners_of<traits>::type{}, [&](auto* partner_tag) {
    using partner_tag_t = std::remove_pointer_t<decltype(partner_tag)>;
    using partner = test_traits<partner_tag_t>;
    if constexpr (!std::is_same_v<partner_tag_t, typename TypeParam::tag> &&
                  contains_v<typename kit_detail::container_types_of<partner>::type, graph_t>) {
      using partner_case = suite_case<partner_tag_t, graph_t>;
      for (const backend b : kit_detail::backends<traits>()) {
        const std::vector<backend> theirs = kit_detail::backends<partner>();
        if (std::find(theirs.begin(), theirs.end(), b) == theirs.end()) {
          continue;
        }
        ++partners;
        SCOPED_TRACE(std::string(traits::name) + " with " + std::string(partner::name) + " on " +
                     std::string(to_string(b)));
        // A container meeting both algorithms' requirements, under each composition preset (graphs:
        // upsert_last_wins(), set(), upsert_last_wins() with the insertions first).
        const auto composition = ct::template composition_presets<traits, partner>();
        for (std::size_t variant = 0; variant < composition.size(); ++variant) {
          SCOPED_TRACE(composition[variant].label);
          const auto& props = composition[variant].props;
          std::mt19937_64 rng(10000 + static_cast<std::uint64_t>(variant));
          typename ct::model_type model =
              ct::template composition_model<traits, partner>(props, rng);
          const resources res = kit_detail::resources_for<TypeParam>(b);
          // Both results on one graph (plus one left out of the updates), and each alone on a
          // graph of its own.
          kit_detail::chain<TypeParam> joint(res, model, props);
          std::optional<typename partner::template result<graph_t>> joint_partner;
          joint_partner.emplace(
              partner::template compute<graph_t>(res, *joint.g, engine::automatic));
          std::optional<typename traits::template result<graph_t>> left_out;
          left_out.emplace(traits::template compute<graph_t>(res, *joint.g, engine::automatic));
          kit_detail::chain<TypeParam> alone(res, model, props);
          kit_detail::chain<partner_case> alone_partner(res, model, props);
          for (int step = 0; step < 3; ++step) {
            SCOPED_TRACE("batch " + std::to_string(step));
            const auto mix = ct::composition_mix(step);
            const typename ct::generated_type gen = ct::random_batch(model, mix, rng, props);
            const auto& batch = ct::batch_of(gen);
            typename traits::stats s_mine;
            typename partner::stats s_partner;
            if (step % 2 == 0) {
              std::tie(s_mine, s_partner) =
                  dyng::update(res, *joint.g, batch.view(), *joint.r, *joint_partner);
            } else {
              std::tie(s_partner, s_mine) =
                  dyng::update(res, *joint.g, batch.view(), *joint_partner, *joint.r);
            }
            ct::observe(model, gen, s_mine.batch);
            const auto a_mine = alone.step(batch);
            const auto a_partner = alone_partner.step(batch);
            EXPECT_TRUE(kit_detail::same<traits>(alone.take(), joint.take()));
            EXPECT_TRUE(kit_detail::same<partner>(
                alone_partner.take(), partner::template take<graph_t>(res, *joint_partner)));
            EXPECT_EQ((kit_detail::counters<traits, graph_t>(s_mine)),
                      (kit_detail::counters<traits, graph_t>(a_mine)));
            EXPECT_EQ((kit_detail::counters<partner, graph_t>(s_partner)),
                      (kit_detail::counters<partner, graph_t>(a_partner)));
            EXPECT_EQ(joint.r->graph_version(), joint.g->version());
            EXPECT_EQ(joint_partner->graph_version(), joint.g->version());
          }
          // C11 through composition: the result left out of the updates is stale.
          using batch_t = typename kit_detail::chain<TypeParam>::batch_type;
          EXPECT_THROW(
              (void)traits::template update<graph_t>(res, *joint.g, batch_t{}.view(), *left_out),
              stale_result_error);
          EXPECT_THROW((void)dyng::update(res, *joint.g, batch_t{}.view(), *joint.r, *left_out),
                       stale_result_error);
        }
      }
    }
  });
  if (partners == 0) {
    GTEST_SKIP() << "no other registered algorithm of this build shares this graph type and a "
                    "backend";
  }
}

// C11: stale results are detected.
TYPED_TEST_P(conformance, C11_StaleResultsAreDetected) {
  using traits = typename TypeParam::traits;
  using graph_t = typename TypeParam::graph_type;
  using ct = kit_detail::axis<TypeParam>;
  for (const backend b : kit_detail::backends<traits>()) {
    SCOPED_TRACE(std::string(to_string(b)));
    std::mt19937_64 rng(11000);
    typename ct::model_type model = kit_detail::model_of<TypeParam>(size_class::small, rng);
    const kit_detail::preset_of<TypeParam> p = kit_detail::presets<TypeParam>().front();
    kit_detail::chain<TypeParam> c(kit_detail::resources_for<TypeParam>(b), model, p.props);
    const auto before = c.take();
    // A separate g.apply(): the result is stale, and update() changes nothing.
    const typename ct::generated_type gen = ct::random_batch(model, ct::stale_mix(), rng);
    ct::observe(model, gen, c.g->apply(c.res, ct::batch_of(gen).view()));
    const std::uint64_t version = c.g->version();
    using batch_t = typename kit_detail::chain<TypeParam>::batch_type;
    EXPECT_THROW((void)c.step(batch_t{}), stale_result_error);
    const batch_t probe = kit_detail::stale_probe<ct>(model, gen, rng);
    EXPECT_THROW((void)dyng::update(c.res, *c.g, probe.view(), *c.r), stale_result_error);
    EXPECT_EQ(c.g->version(), version);
    EXPECT_TRUE(kit_detail::same<traits>(before, c.take()));
    // A result of another graph (built from the same edges, at the same version) is stale for
    // it; a clone of its own graph is the same state (ADR 0006, "Graph identity") until the two
    // diverge.
    kit_detail::chain<TypeParam> x(c.res, model, p.props);
    kit_detail::chain<TypeParam> y(c.res, model, p.props);
    ASSERT_EQ(x.g->version(), y.g->version());
    EXPECT_THROW((void)traits::template update<graph_t>(c.res, *y.g, batch_t{}.view(), *x.r),
                 stale_result_error);
    graph_t copy = x.g->clone(c.res);
    EXPECT_NO_THROW((void)traits::template update<graph_t>(c.res, copy, batch_t{}.view(), *x.r));
    EXPECT_THROW((void)x.step(batch_t{}), stale_result_error);  // x.g has not changed with copy
    // Recomputing makes it current again.
    c.r.emplace(traits::template compute<graph_t>(c.res, *c.g, engine::automatic));
    EXPECT_NO_THROW((void)c.step(batch_t{}));
  }
}

// C12: stream ordering on non-default streams (CUDA).
TYPED_TEST_P(conformance, C12_NonDefaultStreamsOrderTheWork) {
  using traits = typename TypeParam::traits;
  using graph_t = typename TypeParam::graph_type;
#if defined(DYNG_TEST_CUDA) && DYNG_TEST_CUDA
  const std::vector<backend> mine = kit_detail::backends<traits>();
  if (std::find(mine.begin(), mine.end(), backend::cuda) == mine.end()) {
    GTEST_SKIP() << "no cuda backend of " << traits::name << " in this build";
  }
  cudaStream_t a = nullptr;
  cudaStream_t s = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&a, cudaStreamNonBlocking), cudaSuccess);
  ASSERT_EQ(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), cudaSuccess);
  {
    const resources on_a = resources::cuda(0, stream_ref(a));
    const resources on_s = resources::cuda(0, stream_ref(s));
    using ct = kit_detail::axis<TypeParam>;
    for (const auto& p : kit_detail::presets<TypeParam>()) {
      SCOPED_TRACE(p.label);
      std::mt19937_64 rng(12000);
      typename ct::model_type model = kit_detail::model_of<TypeParam>(size_class::medium, rng);
      kit_detail::chain<TypeParam> host(resources::sequential(), model, p.props);
      kit_detail::chain<TypeParam> device(on_a, model, p.props);
      for (int step = 0; step < 4; ++step) {
        SCOPED_TRACE("batch " + std::to_string(step));
        const typename ct::generated_type gen = ct::random_batch(model, ct::stream_mix(step), rng);
        ct::observe(model, gen, host.step(ct::batch_of(gen)).batch);
        // Alternate the streams: each call orders its work on its own stream.
        device.res = step % 2 == 0 ? on_s : on_a;
        (void)device.step(ct::batch_of(gen));
        (void)sizeof(graph_t);
        EXPECT_TRUE(kit_detail::same_across_backends<traits>(host.take(), device.take()));
      }
    }
  }
  EXPECT_EQ(cudaStreamDestroy(a), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(s), cudaSuccess);
#else
  (void)sizeof(graph_t);
  GTEST_SKIP() << "CUDA only: runs in the gpu conformance executable of " << traits::name;
#endif
}

// C13: the algorithm on 1, 2, 4 and 8 parts gives the result of one device.
TYPED_TEST_P(conformance, C13_PartsAgree) {
  kit_detail::check_on_parts<TypeParam>(kit_detail::parts_agree<TypeParam>);
}

// C14: no part reads what it did not declare or what nobody sent.
TYPED_TEST_P(conformance, C14_NoUndeclaredReads) {
  kit_detail::check_on_parts<TypeParam>(kit_detail::no_undeclared_reads<TypeParam>);
}

REGISTER_TYPED_TEST_SUITE_P(conformance, C0_TheTraitsAgreeWithTheRegistry,
                            C1_AnEmptyBatchChangesNothing, C2_UpdateChainsEqualTheOracle,
                            C3_BackendsAgree, C4_EnginesAgree, C5_ABatchAndItsInverseCancel,
                            C6_RunsAreDeterministic, C7_InvalidInputIsRejectedOrCounted,
                            C8_TheAlgorithmPhaseStaysWithinItsBudget, C9_StatsAreSane,
                            C10_OneUpdateOfSeveralResultsEqualsSeparateUpdates,
                            C11_StaleResultsAreDetected, C12_NonDefaultStreamsOrderTheWork,
                            C13_PartsAgree, C14_NoUndeclaredReads);

}  // namespace dyng::conformance

/**
 * @brief Instantiate the conformance kit for one registered algorithm (its test_traits must be
 *        defined: include cpp/tests/conformance/registry.hpp, which includes them). Checks the
 *        registration rules at compile time (invariant I8).
 * @param algo The algorithm's name (its tag, dyng::conformance::tags::algo).
 */
#define DYNG_CONFORMANCE_SUITE(algo)                                                        \
  namespace dyng::conformance {                                                             \
  static_assert(registration_check<tags::algo>());                                          \
  INSTANTIATE_TYPED_TEST_SUITE_P(algo, conformance, cases_of<tags::algo>::type, case_name); \
  }                                                                                         \
  static_assert(true, "DYNG_CONFORMANCE_SUITE ends with a semicolon")
