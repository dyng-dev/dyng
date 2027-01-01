// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file algorithm_threads_test.cpp
 * @brief The calls of every algorithm on cuda are finished when they return (`@sync`), also when
 *        they throw, and a host thread that made one of them can end (ADR 0133).
 *
 * compute(), update() and the members of the results, among them the calls that stop early: a
 * compute() of label_propagation that ends after one iteration, an update() beyond its iteration
 * limit or its work budget. The lean engine of cycle_count (ADR 0122) runs on the ways that
 * lean_ways() lists, for a batch that is merged on the device and for one that is not. Every call
 * runs behind a kernel that spins (support/thread_end.hpp); each algorithm's part is compiled when
 * the algorithm is built (DYNG_ALGORITHM_<NAME>).
 */
#include "hypergraph/hypergraph_support.hpp"
#include "support/gtest_helpers.hpp"
#include "support/thread_end.hpp"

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
#include "algorithms/cycle_count/problem.hpp"

#include <dyng/cycle_count.hpp>
#endif
#if defined(DYNG_ALGORITHM_DYNAMIC_BFS)
#include <dyng/dynamic_bfs.hpp>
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
#if defined(DYNG_ALGORITHM_TRIANGLE_DELTA)
#include <dyng/triangle_delta.hpp>
#endif

#include <cuda_runtime_api.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <ostream>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using dyng::host_view;
using dyng::resources;
using dyng::test::delay_every_allocation;
using dyng::test::delay_the_call;
using dyng::test::queue_spin;
using dyng::test::run_in_a_thread;

/// One call. prepare() builds what the call needs with `res` and returns the call, which keeps it.
struct scenario {
  std::string name;
  std::function<std::function<void()>(const resources& res)> prepare;

  friend std::ostream& operator<<(std::ostream& out, const scenario& s) {
    return out << s.name;
  }
};

template <typename value_t>
std::shared_ptr<value_t> share(value_t value) {
  return std::make_shared<value_t>(std::move(value));
}

/// Adds compute(), update() and clone() of an algorithm: `make` builds the container, `compute` the
/// result on it, `update` applies the batch to both.
template <typename make_t, typename compute_t, typename update_t>
void add_algorithm(std::vector<scenario>& out, const std::string& name, make_t make,
                   compute_t compute, update_t update) {
  out.push_back({name + "_compute", [=](const resources& res) -> std::function<void()> {
                   auto g = share(make(res));
                   return [=, &res] { (void)compute(res, *g); };
                 }});
  out.push_back({name + "_update", [=](const resources& res) -> std::function<void()> {
                   auto g = share(make(res));
                   auto r = share(compute(res, *g));
                   return [=, &res] { update(res, *g, *r); };
                 }});
  out.push_back({name + "_clone", [=](const resources& res) -> std::function<void()> {
                   auto g = share(make(res));
                   auto r = share(compute(res, *g));
                   return [=, &res] {
                     // A handle of its own, whose first use of the engine this is.
                     resources other = resources::cuda(res.device());
                     other.set_memory_resource(res.memory());
                     (void)r->clone(other);
                   };
                 }});
}

/// Makes `call`, which must end with a convergence_error (or, where an allocation fails first, with
/// that error).
template <typename call_t>
void must_not_converge(const call_t& call) {
  try {
    call();
  } catch (const dyng::convergence_error&) {
    return;
  }
  throw std::runtime_error("the call did not stop at its limit");
}

using weighted_graph = dyng::graph<std::int32_t, std::int32_t, std::int32_t>;

/// A ring of 64 vertices with chords and two weights per edge; `directed` as the algorithm needs it.
[[maybe_unused]] weighted_graph make_graph(const resources& res, bool directed) {
  constexpr std::int32_t n = 64;
  dyng::edge_list<std::int32_t, std::int32_t> list;
  list.num_vertices = n;
  list.num_weights = 2;
  for (std::int32_t v = 0; v < n; ++v) {
    list.add_edge(v, (v + 1) % n, {2 + v % 5, 1});
    if (v % 3 == 0) list.add_edge(v, (v + 11) % n, {4, 7});
  }
  dyng::graph_properties props;
  props.directed = directed;
  props.store_transposed = true;
  return weighted_graph::from_edges(res, list.view(), props);
}

/// A batch that moves the paths and the cycles of make_graph().
[[maybe_unused]] dyng::edge_batch<std::int32_t, std::int32_t> graph_batch() {
  dyng::edge_batch<std::int32_t, std::int32_t> b(2);
  b.delete_edge(1, 2);
  b.delete_edge(9, 20);
  b.insert_edge(0, 5, {1, 1});
  b.insert_edge(5, 2, {1, 2});
  b.insert_edge(40, 3, {1, 1});
  return b;
}

/// An update() on make_graph() and its batch.
constexpr auto update_graph = [](const resources& res, auto& g, auto& r) {
  (void)dyng::update(res, g, graph_batch().view(), r);
};

/// A path of 40 hyperedges with a few shared vertices, as the algorithms on hypergraphs need it.
template <typename hypergraph_t>
[[maybe_unused]] hypergraph_t make_hypergraph(const resources& res,
                                              const dyng::hypergraph_properties& props) {
  dyng::hyperedge_list<std::int32_t, typename hypergraph_t::weight_type> list;
  list.num_vertices = 60;
  for (std::int32_t i = 0; i < 40; ++i) {
    if constexpr (dyng::is_unweighted_v<typename hypergraph_t::weight_type>) {
      list.add_hyperedge({i, i + 1, i + 9});
    } else {
      list.add_hyperedge({i, i + 1, i + 9}, 1 + i % 4);
    }
  }
  return hypergraph_t::from_hyperedges(res, list.view(), props);
}

#if defined(DYNG_ALGORITHM_SSSP) || defined(DYNG_ALGORITHM_MOSP)
template <typename value_t>
std::vector<value_t> on_host(dyng::array_view<const value_t> view) {
  return dyng::test::host_copy(view);
}
#endif

#if defined(DYNG_ALGORITHM_LABEL_PROPAGATION)
namespace lp = dyng::label_propagation;
using lp_graph = dyng::graph<std::int32_t, std::int32_t, float>;

/// A path of unlabelled vertices between two seeds; two vertices are left for the batch.
constexpr std::int32_t lp_vertices = 14;

lp_graph make_lp_graph(const resources& res) {
  dyng::graph_properties props;
  props.directed = false;
  props.layout = dyng::row_layout::slotted;
  props.order = dyng::row_order::append;
  props.parallel_edges = dyng::multi_edges::allow;
  props.semantics = dyng::batch_semantics::net_effect();
  const std::vector<std::int32_t> capacity(lp_vertices + 2, 8);
  lp_graph g = lp_graph::with_capacity(res, lp_vertices + 2, host_view(capacity), props);
  dyng::edge_batch<std::int32_t, float> b;
  for (std::int32_t v = 0; v < lp_vertices; ++v) {
    if (v < 2) {
      b.insert_vertex(v, static_cast<std::int8_t>(v));
    } else {
      b.insert_vertex(v);
      b.insert_edge(v == 2 ? 0 : v - 1, v, {0.9F});
    }
  }
  b.insert_edge(lp_vertices - 1, 1, {0.7F});
  (void)g.apply(res, b.view());
  return g;
}

lp::options lp_options(std::int64_t max_iterations, lp::on_limit action, dyng::engine engine) {
  lp::options opt;
  opt.max_iterations = max_iterations;
  opt.on_iteration_limit = action;
  opt.cuda_engine = engine;
  if (engine == dyng::engine::operators) opt.update_schedule = lp::schedule::damped;
  return opt;
}

lp::result<std::int32_t> lp_compute(const resources& res, const lp_graph& g,
                                    const lp::options& opt) {
  const std::vector<std::int32_t> seeds = {0, 1};
  const std::vector<std::int8_t> labels = {0, 1};
  return lp::compute(res, g, host_view(seeds), host_view(labels), opt);
}

void lp_update(const resources& res, lp_graph& g, lp::result<std::int32_t>& r) {
  dyng::edge_batch<std::int32_t, float> b;
  constexpr std::int32_t first = lp_vertices;
  b.insert_vertex(first);
  b.insert_vertex(first + 1);
  b.insert_edge(first, 6, {0.8F});
  b.insert_edge(first + 1, first, {0.8F});
  b.insert_edge(first + 1, 1, {0.6F});
  (void)lp::update(res, g, b.view(), r);
}

void add_label_propagation(std::vector<scenario>& out) {
  for (const dyng::engine engine : {dyng::engine::fused, dyng::engine::operators}) {
    const std::string name =
        engine == dyng::engine::fused ? "label_propagation" : "label_propagation_operators";
    add_algorithm(
        out, name, make_lp_graph,
        [engine](const resources& res, const lp_graph& g) {
          return lp_compute(res, g, lp_options(100000, lp::on_limit::report, engine));
        },
        lp_update);
    out.push_back({name + "_update_beyond_its_limit",
                   [engine](const resources& res) -> std::function<void()> {
                     auto g = share(make_lp_graph(res));
                     auto r = share(
                         lp_compute(res, *g, lp_options(100000, lp::on_limit::error, engine)));
                     r->set_options(lp_options(1, lp::on_limit::error, engine));
                     return [=, &res] { must_not_converge([&] { lp_update(res, *g, *r); }); };
                   }});
  }
  for (const std::int64_t iterations : {1, 2}) {
    const std::string name = "label_propagation_compute_" + std::to_string(iterations) + "_round";
    out.push_back({name, [iterations](const resources& res) -> std::function<void()> {
                     auto g = share(make_lp_graph(res));
                     return [=, &res] {
                       (void)lp_compute(
                           res, *g,
                           lp_options(iterations, lp::on_limit::report, dyng::engine::automatic));
                     };
                   }});
    out.push_back({name + "_error", [iterations](const resources& res) -> std::function<void()> {
                     auto g = share(make_lp_graph(res));
                     return [=, &res] {
                       must_not_converge([&] {
                         (void)lp_compute(
                             res, *g,
                             lp_options(iterations, lp::on_limit::error, dyng::engine::automatic));
                       });
                     };
                   }});
  }
  out.push_back({"label_propagation_reserve", [](const resources& res) -> std::function<void()> {
                   auto g = share(make_lp_graph(res));
                   auto r = share(lp_compute(
                       res, *g, lp_options(100000, lp::on_limit::report, dyng::engine::automatic)));
                   return [=, &res] { r->reserve(res, 100, 1000); };
                 }});
  out.push_back(
      {"label_propagation_no_vertices", [](const resources& res) -> std::function<void()> {
         return [&res] {
           dyng::graph_properties props = make_lp_graph(res).properties();
           const lp_graph g = lp_graph::with_capacity(res, 0, {}, props);
           (void)lp::compute(res, g, {}, {}, lp::options{});
         };
       }});
}
#endif

#if defined(DYNG_ALGORITHM_HYPER_SSSP)
namespace hs = dyng::hyper_sssp;
using weighted_hypergraph = dyng::hypergraph<std::int32_t, std::int32_t>;

weighted_hypergraph make_hs_hypergraph(const resources& res) {
  dyng::hypergraph_properties props;
  props.storage = dyng::hypergraph_storage::slack_csr;
  props.line_graph = dyng::line_graph_policy::slack_csr;
  return make_hypergraph<weighted_hypergraph>(res, props);
}

void hs_update(const resources& res, weighted_hypergraph& h, hs::result<std::int32_t>& r) {
  dyng::hyperedge_batch<std::int32_t, std::int32_t> b;
  b.delete_hyperedge(1);
  b.delete_hyperedge(12);
  b.insert_hyperedge({1, 30, 41}, 1);
  (void)hs::update(res, h, b.view(), r);
}

void add_hyper_sssp(std::vector<scenario>& out) {
  for (const dyng::engine engine : {dyng::engine::fused, dyng::engine::operators}) {
    const std::string name = engine == dyng::engine::fused ? "hyper_sssp" : "hyper_sssp_operators";
    add_algorithm(
        out, name, make_hs_hypergraph,
        [engine](const resources& res, const weighted_hypergraph& h) {
          hs::options opt;
          opt.cuda_engine = engine;
          return hs::compute(res, h, 0, opt);
        },
        hs_update);
    out.push_back({name + "_update_beyond_its_budget",
                   [engine](const resources& res) -> std::function<void()> {
                     hs::options opt;
                     opt.cuda_engine = engine;
                     opt.work_budget = 0;
                     opt.on_budget = hs::budget_action::error;
                     auto h = share(make_hs_hypergraph(res));
                     auto r = share(hs::compute(res, *h, 0, opt));
                     return [=, &res] { must_not_converge([&] { hs_update(res, *h, *r); }); };
                   }});
    out.push_back(
        {name + "_no_hyperedges", [engine](const resources& res) -> std::function<void()> {
           hs::options opt;
           opt.cuda_engine = engine;
           dyng::hyperedge_list<std::int32_t, std::int32_t> list;
           list.num_vertices = 4;
           dyng::hypergraph_properties props;
           props.storage = dyng::hypergraph_storage::slack_csr;
           props.line_graph = dyng::line_graph_policy::slack_csr;
           auto h = share(weighted_hypergraph::from_hyperedges(res, list.view(), props));
           return [=, &res] { (void)hs::compute(res, *h, 0, opt); };
         }});
  }
}
#endif

#if defined(DYNG_ALGORITHM_CYCLE_COUNT)
namespace cc = dyng::cycle_count;
using plain_graph = dyng::graph<std::int32_t, std::int32_t, dyng::unweighted>;

/// The edges of make_graph() without weights and under set semantics. The framework normalizes a
/// batch for this graph and merges it on the device, and gives the lean engine the marks of the
/// changed edges. On make_graph() itself the engine uploads the changes and marks them, and the
/// graph after the batch is uploaded again.
plain_graph make_plain_graph(const resources& res) {
  constexpr std::int32_t n = 64;
  dyng::edge_list<std::int32_t, dyng::unweighted> list;
  list.num_vertices = n;
  for (std::int32_t v = 0; v < n; ++v) {
    list.add_edge(v, (v + 1) % n);
    if (v % 3 == 0) list.add_edge(v, (v + 11) % n);
  }
  return plain_graph::from_edges(res, list.view(), dyng::graph_properties::cycle_enum_compatible());
}

/// The changes of graph_batch() for either graph, with an edge that closes a cycle of two vertices,
/// so that the counts change at every bound; or (`back`) those that undo them.
template <typename graph_t>
auto lean_batch(bool back) {
  using weight_t = typename graph_t::weight_type;
  const std::vector<std::pair<std::int32_t, std::int32_t>> old_edges = {{1, 2}, {9, 20}};
  const std::vector<std::pair<std::int32_t, std::int32_t>> new_edges = {
      {0, 5}, {1, 0}, {5, 2}, {40, 3}};
  constexpr bool weighted = !dyng::is_unweighted_v<weight_t>;
  dyng::edge_batch<std::int32_t, weight_t> b(weighted ? 2 : 0);
  for (const auto& [u, v] : back ? new_edges : old_edges) b.delete_edge(u, v);
  for (const auto& [u, v] : back ? old_edges : new_edges) {
    if constexpr (weighted) {
      b.insert_edge(u, v, {1, 2});
    } else {
      b.insert_edge(u, v);
    }
  }
  return b;
}

template <typename graph_t>
cc::result lean_compute(const resources& res, const graph_t& g, int max_length) {
  cc::options opt;
  opt.max_length = max_length;
  opt.cuda_engine = dyng::engine::lean;
  return cc::compute(res, g, opt);
}

/// A way through the lean engine: the bound and the internal knobs that lead there, and what the
/// counters of an update and of the next one say if both went it.
struct lean_way {
  using knobs_type = dyng::detail::cycle_count_lean_knobs;
  using counters_type = dyng::detail::cycle_count_lean_counters;
  std::string name;
  int max_length;
  knobs_type knobs;
  std::function<bool(const counters_type& first, const counters_type& second)> taken;
};

std::vector<lean_way> lean_ways() {
  using path = dyng::detail::cycle_count_lean_path;
  using counters = lean_way::counters_type;
  // The first scan finds more hits than its buffer holds, which grows, and is repeated; every row
  // of two edges is scanned in pieces. The buffer stays in the pool of the handle, so a later call
  // with the same handle scans once.
  lean_way::knobs_type scan;
  scan.path = path::scan;
  scan.first_hits = 1;
  scan.hub_entries = 1;
  // The hits are too many for one scan: each pass scans its own graph, for one group of sources
  // after the other.
  lean_way::knobs_type groups = scan;
  groups.max_hits = 2;
  // The host reads where each change begins, to cut the pairs into chunks and to share the array of
  // tables; a table that does not fit is counted in parts.
  lean_way::knobs_type parts;
  parts.pair_chunk = 6;
  parts.walk_chunk = 2;
  parts.table_slots = 3;
  parts.hub_entries = 1;
  return {
      // No last edge to find: the engine plans nothing and waits at its end only.
      {"bound_2",
       2,
       {},
       [](const counters& a, const counters& b) {
         return a.path == path::walk && b.path == path::walk &&
                a.planned_walks + b.planned_walks == 0 && a.walk_chunks + b.walk_chunks == 0;
       }},
      {"bound_3",
       3,
       {},
       [](const counters& a, const counters& b) {
         return a.path == path::walk && b.path == path::walk && a.walk_chunks > 0 &&
                b.walk_chunks > 0 && a.pair_chunks + b.pair_chunks == 0;
       }},
      {"walks",
       4,
       {},
       [](const counters& a, const counters& b) {
         return a.path == path::walk && b.path == path::walk;
       }},
      {"scan", 4, scan,
       [](const counters& a, const counters& b) {
         return a.path == path::scan && b.path == path::scan && a.scans <= 2 && b.scans == 1 &&
                a.hub_pieces > 0;
       }},
      {"groups_of_sources", 4, groups,
       [](const counters& a, const counters& b) {
         return a.path == path::scan_per_pass && b.path == path::scan_per_pass && a.groups > 2 &&
                b.groups > 2;
       }},
      {"in_rows",
       5,
       {},
       [](const counters& a, const counters& b) {
         return a.path == path::in_rows && b.path == path::in_rows && a.tables == 2 &&
                b.tables == 2 && a.table_parts + b.table_parts == 0;
       }},
      {"parts_of_tables", 5, parts,
       [](const counters& a, const counters& b) {
         return a.path == path::in_rows && b.path == path::in_rows && a.pair_chunks > 2 &&
                b.pair_chunks > 2 && a.table_parts > 0 && b.table_parts > 0;
       }},
  };
}

/// Two updates in a row: the second one finds the arrays that the first one has returned to the
/// pool. Each must have finished its work, and both must have gone the way.
///
/// The look at the stream finds a missing wait at the end of the engine by chance only. A kernel that
/// spins can stand in front of an allocation, and at a bound of 3 or more the engine waits once more
/// after its last one, so that only some microseconds of work are left, which is_finished() forgives.
/// What finds it is the count: the second update reads the totals before their copy has arrived, and
/// those of the first one are still there (AThreadEndsAfterItsCall).
template <typename graph_t, typename make_t>
void add_lean_updates(std::vector<scenario>& out, const std::string& kind, make_t make) {
  for (const lean_way& way : lean_ways()) {
    out.push_back({"cycle_count_lean_" + kind + "_" + way.name,
                   [=](const resources& res) -> std::function<void()> {
                     auto g = share(make(res));
                     auto r = share(lean_compute(res, *g, way.max_length));
                     dyng::detail::cycle_count_state& state =
                         dyng::detail::cycle_count_access::state(*r);
                     state.lean_knobs = way.knobs;
                     return [=, &res, &state] {
                       (void)cc::update(res, *g, lean_batch<graph_t>(false).view(), *r);
                       const lean_way::counters_type first = state.lean_counters;
                       if (!dyng::test::is_finished(cudaStreamPerThread))
                         throw std::runtime_error("the first update left work under way");
                       (void)cc::update(res, *g, lean_batch<graph_t>(true).view(), *r);
                       if (!way.taken(first, state.lean_counters))
                         throw std::runtime_error("the updates went another way");
                     };
                   }});
  }
}

void add_cycle_count(std::vector<scenario>& out) {
  add_algorithm(
      out, "cycle_count", [](const resources& res) { return make_graph(res, true); },
      [](const resources& res, const weighted_graph& g) {
        cc::options opt;
        opt.max_length = 5;
        return cc::compute(res, g, opt);
      },
      update_graph);
  add_algorithm(
      out, "cycle_count_lean", make_plain_graph,
      [](const resources& res, const plain_graph& g) { return lean_compute(res, g, 5); },
      [](const resources& res, plain_graph& g, cc::result& r) {
        (void)cc::update(res, g, lean_batch<plain_graph>(false).view(), r);
      });
  add_lean_updates<plain_graph>(out, "set", make_plain_graph);
  add_lean_updates<weighted_graph>(out, "upsert",
                                   [](const resources& res) { return make_graph(res, true); });
}
#endif

/// The calls of every algorithm in this build.
std::vector<scenario> scenarios() {
  std::vector<scenario> out;
#if defined(DYNG_ALGORITHM_SSSP)
  for (const dyng::engine engine : {dyng::engine::fused, dyng::engine::operators}) {
    add_algorithm(
        out, engine == dyng::engine::fused ? "sssp" : "sssp_operators",
        [](const resources& res) { return make_graph(res, true); },
        [engine](const resources& res, const weighted_graph& g) {
          dyng::sssp::options opt;
          opt.cuda_engine = engine;
          return dyng::sssp::compute(res, g, 0, opt);
        },
        update_graph);
  }
  // A tree of the caller, good and bad (a source that is not at distance 0).
  for (const bool bad : {false, true}) {
    out.push_back({bad ? "sssp_from_arrays_of_no_tree" : "sssp_from_arrays",
                   [bad](const resources& res) -> std::function<void()> {
                     auto g = share(make_graph(res, true));
                     const auto r = dyng::sssp::compute(res, *g, 0);
                     auto distances = share(on_host<std::int64_t>(r.distances()));
                     auto parents = share(on_host<std::int32_t>(r.parents()));
                     if (bad) (*distances)[0] = 1;
                     return [=, &res] {
                       bool refused = false;
                       try {
                         (void)dyng::sssp::result<std::int32_t>::from_arrays(
                             res, *g, 0, host_view(*distances), host_view(*parents));
                       } catch (const dyng::invalid_argument_error&) {
                         refused = true;
                       }
                       if (refused != bad)
                         throw std::runtime_error("the check of the tree is wrong");
                     };
                   }});
  }
#endif
#if defined(DYNG_ALGORITHM_MOSP)
  add_algorithm(
      out, "mosp", [](const resources& res) { return make_graph(res, true); },
      [](const resources& res, const weighted_graph& g) { return dyng::mosp::compute(res, g, 0); },
      update_graph);
#endif
#if defined(DYNG_ALGORITHM_CYCLE_COUNT)
  add_cycle_count(out);
#endif
#if defined(DYNG_ALGORITHM_DYNAMIC_BFS)
  add_algorithm(
      out, "dynamic_bfs", [](const resources& res) { return make_graph(res, true); },
      [](const resources& res, const weighted_graph& g) {
        return dyng::dynamic_bfs::compute(res, g);
      },
      update_graph);
#endif
#if defined(DYNG_ALGORITHM_TRIANGLE_DELTA)
  add_algorithm(
      out, "triangle_delta", [](const resources& res) { return make_graph(res, false); },
      [](const resources& res, const weighted_graph& g) {
        return dyng::triangle_delta::compute(res, g);
      },
      update_graph);
#endif
#if defined(DYNG_ALGORITHM_TRIAD_COUNT)
  using plain_hypergraph = dyng::hypergraph<std::int32_t, dyng::unweighted>;
  add_algorithm(
      out, "triad_count",
      [](const resources& res) {
        dyng::hypergraph_properties props;
        props.store_v2h = true;
        props.line_graph = dyng::line_graph_policy::sorted_merge;
        return make_hypergraph<plain_hypergraph>(res, props);
      },
      [](const resources& res, const plain_hypergraph& h) {
        return dyng::triad_count::compute(res, h);
      },
      [](const resources& res, plain_hypergraph& h, dyng::triad_count::result& r) {
        dyng::hyperedge_batch<std::int32_t, dyng::unweighted> b;
        b.delete_hyperedge(1);
        b.insert_hyperedge({2, 5, 6});
        (void)dyng::triad_count::update(res, h, b.view(), r);
      });
#endif
#if defined(DYNG_ALGORITHM_HYPER_SSSP)
  add_hyper_sssp(out);
#endif
#if defined(DYNG_ALGORITHM_LABEL_PROPAGATION)
  add_label_propagation(out);
#endif
  return out;
}

class AlgorithmThreads : public ::testing::TestWithParam<scenario> {
 protected:
  void SetUp() override {
    DYNG_SKIP_IF_NO_CUDA();
  }
};

TEST_P(AlgorithmThreads, ACallIsFinishedWhenItReturns) {
  EXPECT_EQ(delay_the_call(GetParam().prepare), "");
  EXPECT_EQ(delay_every_allocation(GetParam().prepare, false), "");
}

TEST_P(AlgorithmThreads, ACallThatThrowsIsFinishedToo) {
  EXPECT_EQ(delay_every_allocation(GetParam().prepare, true), "");
}

// What a program sees that makes a thread for every call.
TEST_P(AlgorithmThreads, AThreadEndsAfterItsCall) {
  const resources res = resources::cuda(0);
  for (int i = 0; i < 10 && !HasFailure(); ++i) {
    const std::function<void()> call = GetParam().prepare(res);
    res.synchronize();
    run_in_a_thread(GetParam().name + ", thread " + std::to_string(i), [&] {
      // Every other thread has work of its own in front of the call.
      if (i % 2 == 0) queue_spin(cudaStreamPerThread);
      call();
    });
  }
}

// The list above is written by hand. An algorithm that is missing there would not be tested, and
// nobody would notice.
TEST(AlgorithmThreadsList, HasEveryAlgorithmWithACudaBackend) {
  std::set<std::string> names;
  for (const scenario& s : scenarios()) names.insert(s.name);
  for (const dyng::algorithm_info& algorithm : dyng::algorithms()) {
    const std::vector<dyng::backend>& backends = algorithm.backends;
    if (std::find(backends.begin(), backends.end(), dyng::backend::cuda) == backends.end()) {
      continue;
    }
    for (const char* const call : {"_compute", "_update", "_clone"}) {
      EXPECT_EQ(names.count(std::string(algorithm.name) + call), 1u)
          << "add the calls of " << algorithm.name << " to scenarios() in this file (ADR 0133)";
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Calls, AlgorithmThreads, ::testing::ValuesIn(scenarios()),
                         [](const ::testing::TestParamInfo<scenario>& info) {
                           return info.param.name;
                         });

}  // namespace
