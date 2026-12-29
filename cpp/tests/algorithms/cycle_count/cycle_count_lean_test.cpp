// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file cycle_count_lean_test.cpp
 * @brief The lean engine of cycle_count (engine::lean on cuda; label gpu, skipped without a
 *        device).
 *
 *   - Counts: after every batch of a random chain the histogram equals the brute-force count, the
 *     sequential update and the fused engine, for both offset types, with and without weights,
 *     under every batch semantics (batches merged on the device and on the host), with new
 *     vertices, edges deleted and inserted again, kept self-loops, hubs and dense blocks. The
 *     bounds are 2 to 5. Every chain runs by walks, by one scan for both passes, by scans per pass
 *     and as the engine chooses, which at a bound of 5 is with the in-rows of the graph.
 *   - The split of the work: the same counts with chunks, hit buffers, tables and long rows so
 *     small that every loop runs more than once; the engine's counters say that it did.
 *   - The choice between walks and a scan: the work it is based on, both sides of the rule, and
 *     equal counts on both.
 *   - The engine as a part of the library: several results of one batch, two streams, a change of
 *     the engine between two batches, the limit of the length, the profiler stages, and the budgets
 *     of allocations and host synchronizations, also for batches that outgrow the engine's arrays.
 *
 * The mutants of the CTests `cycle_count.mutation.cuda.lean_*` are built with this file; each of
 * them must fail here. The committed histograms of the original are in
 * cycle_count_fixture_test.cpp, which runs this engine too.
 */
#include "algorithms/cycle_count/problem.hpp"
#include "core/budget_counters.hpp"
#include "core/resources_access.hpp"
#include "framework/budgets.hpp"
#include "graph/graph_impl.hpp"
#include "support/cycle_count_support.hpp"
#include "support/test_seeds.hpp"

#include <dyng/core/error.hpp>
#include <dyng/core/memory.hpp>
#include <dyng/core/profiler.hpp>
#include <dyng/core/stream.hpp>
#include <dyng/cycle_count.hpp>
#include <dyng/generators/legacy.hpp>
#include <dyng/update.hpp>

#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

using dyng::backend;
using dyng::engine;
using dyng::resources;
using dyng::unweighted;
using dyng::detail::cycle_count_access;
using dyng::detail::cycle_count_lean_counters;
using dyng::detail::cycle_count_lean_knobs;
using dyng::detail::cycle_count_lean_path;
using dyng::test::cc_batch;
using dyng::test::cc_counts;
using dyng::test::cc_edge;
using dyng::test::cc_graph;
using dyng::test::seed_trace;
using dyng::test::test_seeds;
namespace cycle_count = dyng::cycle_count;
namespace legacy = dyng::generators::legacy;
using graph_u = dyng::graph<std::int32_t, std::int64_t, unweighted>;
using graph_u32 = dyng::graph<std::int32_t, std::int32_t, unweighted>;
using graph_w = dyng::graph<std::int32_t, std::int64_t, std::int32_t>;
using graph_w32 = dyng::graph<std::int32_t, std::int32_t, std::int32_t>;
using batch_u = dyng::edge_batch<std::int32_t, unweighted>;
using hist = std::vector<std::uint64_t>;

/// Options with a length bound and an engine.
cycle_count::options with(engine e, int k) {
  cycle_count::options opt;
  opt.max_length = k;
  opt.cuda_engine = e;
  return opt;
}

/// The same result with another engine in its options.
void ask_for(cycle_count::result& r, engine e) {
  cycle_count::options opt = r.get_options();
  opt.cuda_engine = e;
  r.set_options(opt);
}

/// One way to run the lean engine.
struct lean_way {
  std::string name;              ///< for the traces
  cycle_count_lean_knobs knobs;  ///< its knobs
};

/// The default knobs with a path.
cycle_count_lean_knobs on_path(cycle_count_lean_path path) {
  cycle_count_lean_knobs knobs;
  knobs.path = path;
  return knobs;
}

/// The three paths that can be forced, with the default sizes.
const std::vector<lean_way>& every_path() {
  static const std::vector<lean_way> ways = {
      {"walk", on_path(cycle_count_lean_path::walk)},
      {"scan", on_path(cycle_count_lean_path::scan)},
      {"scan per pass", on_path(cycle_count_lean_path::scan_per_pass)}};
  return ways;
}

/// The same and the choice of the engine.
const std::vector<lean_way>& every_way() {
  static const std::vector<lean_way> ways = [] {
    std::vector<lean_way> all = every_path();
    all.push_back({"automatic", {}});
    return all;
  }();
  return ways;
}

/// The path that a way takes on a small graph, where the engine never chooses a scan, for a device
/// bound of `length` and a batch that changes something.
cycle_count_lean_path expected_path(const lean_way& way, std::int64_t length) {
  if (length < 3) {
    return cycle_count_lean_path::walk;  // there is no last edge to find
  }
  if (way.knobs.path != cycle_count_lean_path::automatic) {
    return way.knobs.path;
  }
  return length < 5 ? cycle_count_lean_path::walk : cycle_count_lean_path::in_rows;
}

cycle_count_lean_knobs& knobs_of(cycle_count::result& r) {
  return cycle_count_access::state(r).lean_knobs;
}

const cycle_count_lean_counters& counters_of(const cycle_count::result& r) {
  return cycle_count_access::state(r).lean_counters;
}

/// Every edge of the complete directed graph on n vertices.
std::vector<cc_edge> complete_graph(std::int32_t n) {
  std::vector<cc_edge> edges;
  for (std::int32_t u = 0; u < n; ++u) {
    for (std::int32_t v = 0; v < n; ++v) {
      if (u != v) {
        edges.emplace_back(u, v);
      }
    }
  }
  return edges;
}

/// The histogram of the complete directed graph on n vertices for the lengths up to k: n (n - 1)
/// ... (n - L + 1) / L cycles of length L.
hist complete_counts(std::uint64_t n, int k) {
  hist h(static_cast<std::size_t>(k) + 1, 0);
  std::uint64_t paths = n;
  for (std::uint64_t length = 2; length <= static_cast<std::uint64_t>(k); ++length) {
    paths *= n - length + 1;
    h[length] = paths / length;
  }
  return h;
}

/// The edges of a graph.
template <typename graph_t>
std::vector<cc_edge> edges_of(const resources& res, const graph_t& g) {
  const auto csr = g.to_csr(res);
  std::vector<cc_edge> edges;
  for (std::int32_t u = 0; u < g.num_vertices(); ++u) {
    for (auto e = csr.row_ptr[static_cast<std::size_t>(u)];
         e < csr.row_ptr[static_cast<std::size_t>(u) + 1]; ++e) {
      edges.emplace_back(u, csr.col_ind[static_cast<std::size_t>(e)]);
    }
  }
  return edges;
}

/// Named graph properties: the batch semantics that cycle_count accepts, directed and undirected.
std::vector<std::pair<const char*, dyng::graph_properties>> every_semantics() {
  const auto keep = dyng::batch_semantics::self_loop::keep;
  const dyng::graph_properties set = dyng::graph_properties::cycle_enum_compatible();
  dyng::graph_properties set_keep = set;
  set_keep.semantics.on_self_loop = keep;
  dyng::graph_properties undirected_set_keep = set_keep;
  undirected_set_keep.directed = false;
  const dyng::graph_properties upsert{};
  dyng::graph_properties undirected_upsert;
  undirected_upsert.directed = false;
  dyng::graph_properties ignore;
  ignore.semantics.on_existing_insert = dyng::batch_semantics::existing_insert::ignore;
  ignore.semantics.on_self_loop = keep;
  dyng::graph_properties insertions_first;
  insertions_first.semantics.deletions_first = false;
  // One list and no emplace_back: GCC 13 warns of an overflow (-Wstringop-overflow) in the growth of
  // this vector at -O3, where there is none.
  return {{"set", set},
          {"set, self-loops kept", set_keep},
          {"undirected set, self-loops kept", undirected_set_keep},
          {"upsert", upsert},
          {"undirected upsert", undirected_upsert},
          {"ignore, self-loops kept", ignore},
          {"insertions first", insertions_first}};
}

/// What a batch of a chain does.
enum class batch_kind : std::uint8_t {
  mixed,       ///< deletions and insertions, some of them of no effect
  reinserted,  ///< edges that are deleted and inserted again, and others
  deletions,   ///< deletions only
  insertions,  ///< insertions only
  growing,     ///< cycles through a new vertex
  empty        ///< nothing
};
constexpr batch_kind every_kind[] = {batch_kind::mixed,     batch_kind::reinserted,
                                     batch_kind::deletions, batch_kind::insertions,
                                     batch_kind::growing,   batch_kind::empty};

/// A random batch for `g`; the pairs may be self-loops.
template <typename graph_t>
auto random_batch(const resources& res, const graph_t& g, batch_kind kind, std::mt19937_64& rng) {
  const std::vector<cc_edge> edges = edges_of(res, g);
  const std::int32_t n = g.num_vertices();
  std::uniform_int_distribution<std::int32_t> vertex(0, std::max(n - 1, 0));
  std::vector<cc_edge> deletions;
  std::vector<cc_edge> insertions;
  if (kind != batch_kind::insertions && kind != batch_kind::empty) {
    for (std::uint64_t i = 1 + rng() % 6; i > 0; --i) {
      if (!edges.empty() && rng() % 5 != 0) {
        deletions.push_back(edges[rng() % edges.size()]);
      } else {
        deletions.emplace_back(vertex(rng), vertex(rng));
      }
    }
  }
  if (kind != batch_kind::deletions && kind != batch_kind::empty) {
    for (std::uint64_t i = 1 + rng() % 6; i > 0; --i) {
      insertions.emplace_back(vertex(rng), vertex(rng));
    }
  }
  if (kind == batch_kind::reinserted) {
    insertions.insert(insertions.end(), deletions.begin(),
                      deletions.begin() + static_cast<std::ptrdiff_t>((deletions.size() + 1) / 2));
  }
  if (kind == batch_kind::growing) {
    insertions.emplace_back(vertex(rng), n);
    insertions.emplace_back(n, vertex(rng));
    insertions.emplace_back(n, vertex(rng));
  }
  return cc_batch<typename graph_t::weight_type>(deletions, insertions);
}

/// One graph on several engines: the lean one in each of some ways and the fused one on cuda, and
/// the sequential update. step() applies a batch to each and compares everything with everything,
/// and with the brute-force count.
template <typename graph_t>
class engine_chain {
 public:
  /// With `own_handles` every way has a resources handle of its own, so none finds the buffers that
  /// another one has grown.
  engine_chain(const resources& cuda, std::int64_t n, const std::vector<cc_edge>& edges,
               const dyng::graph_properties& props, int k, const std::vector<lean_way>& ways,
               bool own_handles = false)
      : cuda_(cuda),
        k_(k),
        g_fused_(cc_graph<graph_t>(cuda, n, edges, props)),
        g_seq_(cc_graph<graph_t>(seq_, n, edges, props)),
        fused_(cycle_count::compute(cuda, g_fused_, with(engine::fused, k))),
        sequential_(cycle_count::compute(seq_, g_seq_, with(engine::automatic, k))) {
    runs_.reserve(ways.size());
    for (const lean_way& way : ways) {
      const resources res = own_handles ? resources::cuda() : cuda;
      graph_t g = cc_graph<graph_t>(res, n, edges, props);
      cycle_count::result r = cycle_count::compute(res, g, with(engine::lean, k));
      knobs_of(r) = way.knobs;
      EXPECT_EQ(cc_counts(r), cc_counts(sequential_));
      runs_.push_back({way.name, res, std::move(g), std::move(r)});
    }
  }

  template <typename batch_t>
  void step(const batch_t& b) {
    const cycle_count::stats f = cycle_count::update(cuda_, g_fused_, b.view(), fused_);
    const cycle_count::stats q = cycle_count::update(seq_, g_seq_, b.view(), sequential_);
    EXPECT_EQ(f.engine_used, engine::fused);
    EXPECT_EQ(cc_counts(fused_), cc_counts(sequential_));
    const hist brute = dyng::test::cc_resize(dyng::test::cc_brute(seq_, g_seq_, k_),
                                             cc_counts(sequential_).size());
    EXPECT_EQ(cc_counts(sequential_), brute);
    for (lean_run& run : runs_) {
      SCOPED_TRACE(run.name);
      const cycle_count::stats s = cycle_count::update(run.res, run.g, b.view(), run.r);
      EXPECT_EQ(s.engine_used, engine::lean);
      EXPECT_EQ(cc_counts(run.r), brute);
      EXPECT_EQ(cc_counts(run.r), cc_counts(sequential_));
      EXPECT_EQ(cc_counts(run.r), cc_counts(fused_));
      EXPECT_EQ(s.cycles_added, q.cycles_added);
      EXPECT_EQ(s.cycles_removed, q.cycles_removed);
      EXPECT_EQ(s.affected, q.affected);
      EXPECT_EQ(s.deletions, q.deletions);
      EXPECT_EQ(s.insertions, q.insertions);
      EXPECT_EQ(run.r.bound(), sequential_.bound());
      EXPECT_EQ(run.r.graph_version(), run.g.version());
      check_path(run, s);
    }
  }

  /// A random batch, drawn from the sequential graph (the ones on cuda stay on the device).
  void step(batch_kind kind, std::mt19937_64& rng) {
    step(random_batch(seq_, g_seq_, kind, rng));
  }

  /// What the last update did in way `i`.
  [[nodiscard]] const cycle_count_lean_counters& counters(std::size_t i = 0) const {
    return counters_of(runs_[i].r);
  }

 private:
  struct lean_run {
    std::string name;
    resources res;
    graph_t g;
    cycle_count::result r;
  };

  /// The path of the knobs ran (or walks, if there was nothing to find), and with buffers that are
  /// large enough it scanned as often as it says.
  void check_path(const lean_run& run, const cycle_count::stats& s) const {
    const cycle_count_lean_counters& did = counters_of(run.r);
    const cycle_count_lean_knobs& knobs = cycle_count_access::state(run.r).lean_knobs;
    // The bound of the device: no cycle is longer than the graph has vertices.
    const std::int64_t length = std::min<std::int64_t>(k_, run.g.num_vertices());
    const bool searched = length > 2 && s.deletions + s.insertions > 0;
    const std::int64_t passes = (s.deletions > 0 ? 1 : 0) + (s.insertions > 0 ? 1 : 0);
    if (length == 5) {
      EXPECT_EQ(did.in_row_builds, passes);
    } else if (k_ < 5) {  // else the batch may name a fifth vertex that the graph did not get
      EXPECT_EQ(did.in_row_builds, 0);
      EXPECT_EQ(did.tables, 0);
    }
    if (knobs.path == cycle_count_lean_path::automatic) {
      if (searched && (length == 5 || k_ < 5)) {
        EXPECT_EQ(did.path, expected_path({run.name, knobs}, length));
      }
      EXPECT_EQ(did.scans, 0);
      return;
    }
    if (!searched || knobs.path == cycle_count_lean_path::walk) {
      if (!searched && did.path != cycle_count_lean_path::walk) {
        return;  // the batch names a vertex that the graph did not get, so the bound was longer
      }
      EXPECT_EQ(did.path, cycle_count_lean_path::walk);
      EXPECT_EQ(did.scans, 0);
      EXPECT_EQ(did.groups, 0);
      return;
    }
    if (knobs.max_hits < cycle_count_lean_knobs{}.max_hits) {
      return;  // the tests of the split of the work look at these
    }
    if (knobs.path == cycle_count_lean_path::scan) {
      EXPECT_EQ(did.path, cycle_count_lean_path::scan);
      EXPECT_GE(did.scans, 1);  // also if the batch deletes or inserts nothing
      EXPECT_LE(did.scans, knobs.first_hits < cycle_count_lean_knobs{}.first_hits ? 2 : 1);
      EXPECT_EQ(did.groups, 0);
    } else if (knobs.path == cycle_count_lean_path::scan_per_pass) {
      EXPECT_EQ(did.path, cycle_count_lean_path::scan_per_pass);
      EXPECT_GE(did.scans, passes);
      EXPECT_EQ(did.groups, passes);
    }
  }

  resources cuda_;
  resources seq_ = resources::sequential();
  int k_;
  graph_t g_fused_;
  graph_t g_seq_;
  cycle_count::result fused_;
  cycle_count::result sequential_;
  std::vector<lean_run> runs_;
};

class CycleCountLean : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!dyng::backend_available(backend::cuda)) {
      GTEST_SKIP() << "no CUDA device or CUDA not built";
    }
    cuda_ = resources::cuda();
  }

  resources cuda_ = resources::sequential();
  resources seq_ = resources::sequential();
};

template <typename graph_t>
class CycleCountLeanTyped : public CycleCountLean {};
struct graph_names {
  template <typename graph_t>
  static std::string GetName(int) {  // NOLINT(readability-identifier-naming): gtest's name
    return std::string(sizeof(typename graph_t::edge_type) == 8 ? "offsets64" : "offsets32") +
           (dyng::is_unweighted_v<typename graph_t::weight_type> ? "_unweighted" : "_weighted");
  }
};
using graph_types = ::testing::Types<graph_u32, graph_u, graph_w32, graph_w>;
TYPED_TEST_SUITE(CycleCountLeanTyped, graph_types, graph_names);

// ---- the counts ---------------------------------------------------------------------------------

TYPED_TEST(CycleCountLeanTyped, RandomChainsMatchTheOtherCounters) {
  for (const auto& [name, props] : every_semantics()) {
    SCOPED_TRACE(name);
    for (const std::uint64_t seed : test_seeds(90210, 12)) {
      SCOPED_TRACE(seed_trace(seed));
      std::mt19937_64 rng(seed);
      // Sparse, medium, dense, and with one or two hubs.
      const dyng::test::cc_spec spec = dyng::test::cc_random_spec(rng, 3, 12);
      std::vector<cc_edge> edges = dyng::test::cc_random_edges(spec, rng);
      if (!props.directed) {
        const std::size_t m = edges.size();
        for (std::size_t i = 0; i < m; ++i) {
          edges.emplace_back(edges[i].second, edges[i].first);
        }
      }
      const int k = 2 + static_cast<int>(seed % 4);
      SCOPED_TRACE(::testing::Message() << "k=" << k);
      engine_chain<TypeParam> chain(this->cuda_, spec.vertex_count, edges, props, k, every_way());
      for (const batch_kind kind : every_kind) {
        SCOPED_TRACE(::testing::Message() << "batch kind " << static_cast<int>(kind));
        chain.step(kind, rng);
      }
    }
  }
}

// Every edge of a dense graph changes at once, so every cycle has several owners to choose from:
// the deletion of all edges removes the whole histogram, their insertion brings it back.
TYPED_TEST(CycleCountLeanTyped, AllEdgesOfADenseGraphAtOnce) {
  for (const auto& props :
       {dyng::graph_properties::cycle_enum_compatible(), dyng::graph_properties{}}) {
    for (const int k : {2, 3, 4, 5}) {
      SCOPED_TRACE(::testing::Message() << "k=" << k << " as_sets=" << props.semantics.as_sets);
      const std::vector<cc_edge> edges = complete_graph(10);
      engine_chain<TypeParam> chain(this->cuda_, 10, edges, props, k, every_way());
      chain.step(cc_batch<typename TypeParam::weight_type>(edges, {}));
      chain.step(cc_batch<typename TypeParam::weight_type>({}, edges));
      chain.step(cc_batch<typename TypeParam::weight_type>(edges, edges));
    }
  }
}

/// Every pair of edges of the complete graph on n vertices is deleted, inserted again, and changed so
/// that both lists of the batch have work, with the bound n.
void check_every_pair(const resources& cuda, std::int32_t n, const lean_way& way) {
  const resources seq = resources::sequential();
  const std::vector<cc_edge> edges = complete_graph(n);
  const hist whole = complete_counts(static_cast<std::uint64_t>(n), n);
  graph_u g = cc_graph<graph_u>(cuda, n, edges);
  cycle_count::result r = cycle_count::compute(cuda, g, with(engine::lean, n));
  knobs_of(r) = way.knobs;
  ASSERT_EQ(cc_counts(r), whole);
  for (std::size_t i = 0; i < edges.size(); ++i) {
    for (std::size_t j = i + 1; j < edges.size(); ++j) {
      SCOPED_TRACE(::testing::Message() << "edges " << i << " and " << j);
      std::vector<cc_edge> rest = edges;
      rest.erase(rest.begin() + static_cast<std::ptrdiff_t>(j));
      rest.erase(rest.begin() + static_cast<std::ptrdiff_t>(i));
      const hist without = dyng::test::cc_brute(seq, cc_graph<graph_u>(seq, n, rest), n);
      const std::vector<cc_edge> pair = {edges[i], edges[j]};
      (void)cycle_count::update(cuda, g, cc_batch<unweighted>(pair, {}).view(), r);
      EXPECT_EQ(cc_counts(r), without);
      EXPECT_EQ(counters_of(r).path, expected_path(way, n));
      (void)cycle_count::update(cuda, g, cc_batch<unweighted>({}, pair).view(), r);
      EXPECT_EQ(cc_counts(r), whole);
      // One of them goes and the other one is replaced: the first list and the second one overlap.
      const cycle_count::stats s =
          cycle_count::update(cuda, g, cc_batch<unweighted>(pair, {pair[0]}).view(), r);
      EXPECT_EQ(s.deletions, 2);
      EXPECT_EQ(s.insertions, 1);
      rest.push_back(pair[0]);
      EXPECT_EQ(cc_counts(r), dyng::test::cc_brute(seq, cc_graph<graph_u>(seq, n, rest), n));
      (void)cycle_count::update(cuda, g, cc_batch<unweighted>({}, {pair[1]}).view(), r);
      EXPECT_EQ(cc_counts(r), whole);
    }
  }
}

TEST_F(CycleCountLean, EveryPairOfChangesOfASmallGraph) {
  ASSERT_EQ(complete_counts(4, 4), (hist{0, 0, 6, 8, 6}));
  for (const lean_way& way : every_path()) {
    SCOPED_TRACE(way.name);
    check_every_pair(cuda_, 4, way);
  }
}

// The 190 pairs of the complete graph on 5 vertices, whose longest cycles have 5: every way in which
// two changes can lie on one of them.
TEST_F(CycleCountLean, EveryPairOfChangesOnCyclesOfFive) {
  ASSERT_EQ(complete_counts(5, 5), (hist{0, 0, 10, 20, 30, 24}));
  check_every_pair(cuda_, 5, {"automatic", {}});
}

// Rows longer than the pieces that the warps take, between rows of one or two entries and empty
// ones.
TEST_F(CycleCountLean, HubsAndEmptyRows) {
  for (const int k : {3, 4, 5}) {
    SCOPED_TRACE(::testing::Message() << "k=" << k);
    // At a bound of 5 the host walks through both hubs, so they are smaller there.
    const std::int32_t n = k == 5 ? 1500 : 4000;
    std::set<cc_edge> edges;
    std::mt19937_64 rng(5);
    for (std::int32_t v = 2; v < n; ++v) {
      if (v % 7 == 0) {
        continue;  // no out-edges
      }
      edges.emplace(0, v);
      edges.emplace(v, static_cast<std::int32_t>(rng() % 2));
      edges.emplace(v, static_cast<std::int32_t>(2 + rng() % static_cast<std::uint64_t>(n - 2)));
      if (v % 3 == 0) {
        edges.emplace(1, v);
      }
    }
    const std::vector<cc_edge> list(edges.begin(), edges.end());
    graph_u32 gs = cc_graph<graph_u32>(seq_, n, list);
    cycle_count::result rs = cycle_count::compute(seq_, gs, with(engine::automatic, k));
    graph_u32 gf = cc_graph<graph_u32>(cuda_, n, list);
    cycle_count::result rf = cycle_count::compute(cuda_, gf, with(engine::fused, k));
    std::vector<graph_u32> graphs;
    std::vector<cycle_count::result> results;
    for (const lean_way& way : every_way()) {
      graphs.push_back(cc_graph<graph_u32>(cuda_, n, list));
      results.push_back(cycle_count::compute(cuda_, graphs.back(), with(engine::lean, k)));
      knobs_of(results.back()) = way.knobs;
    }
    for (int step = 0; step < 3; ++step) {
      SCOPED_TRACE(::testing::Message() << "step " << step);
      std::vector<cc_edge> deletions;
      std::vector<cc_edge> insertions;
      for (int i = 0; i < 12; ++i) {
        const auto u = static_cast<std::int32_t>(2 + rng() % static_cast<std::uint64_t>(n - 2));
        const auto v = static_cast<std::int32_t>(2 + rng() % static_cast<std::uint64_t>(n - 2));
        deletions.push_back(list[rng() % list.size()]);
        deletions.emplace_back(u, static_cast<std::int32_t>(i % 2));  // into a hub
        insertions.emplace_back(v, static_cast<std::int32_t>(i % 2));
        insertions.emplace_back(static_cast<std::int32_t>(i % 2), 7 * (1 + i));  // to an empty row
      }
      const batch_u b = cc_batch<unweighted>(deletions, insertions);
      const cycle_count::stats q = cycle_count::update(seq_, gs, b.view(), rs);
      EXPECT_GT(q.cycles_added + q.cycles_removed, 0U);
      (void)cycle_count::update(cuda_, gf, b.view(), rf);
      EXPECT_EQ(cc_counts(rf), cc_counts(rs));
      for (std::size_t i = 0; i < graphs.size(); ++i) {
        const lean_way& way = every_way()[i];
        SCOPED_TRACE(way.name);
        const cycle_count::stats s = cycle_count::update(cuda_, graphs[i], b.view(), results[i]);
        EXPECT_EQ(cc_counts(results[i]), cc_counts(rs));
        EXPECT_EQ(s.cycles_added, q.cycles_added);
        EXPECT_EQ(s.cycles_removed, q.cycles_removed);
        // The row of vertex 0 is longer than hub_entries.
        const bool scans = way.knobs.path == cycle_count_lean_path::scan ||
                           way.knobs.path == cycle_count_lean_path::scan_per_pass;
        EXPECT_EQ(counters_of(results[i]).hub_pieces > 0, scans);
      }
    }
  }
}

TEST_F(CycleCountLean, GeneratedBatchesOnLargerGraphsAgreeWithTheOtherEngines) {
  for (const std::uint64_t seed : test_seeds(31415, 9)) {
    std::mt19937_64 rng(seed);
    SCOPED_TRACE(seed_trace(seed));
    dyng::test::cc_spec spec;
    spec.vertex_count = 300 + static_cast<std::int64_t>(rng() % 500);
    spec.edge_probability =
        (2.0 + static_cast<double>(rng() % 8)) / static_cast<double>(spec.vertex_count);
    const std::vector<cc_edge> edges = dyng::test::cc_random_edges(spec, rng);
    const int k = 3 + static_cast<int>(seed % 3);
    SCOPED_TRACE(::testing::Message() << "k=" << k);
    graph_u32 gs = cc_graph<graph_u32>(seq_, spec.vertex_count, edges);
    cycle_count::result rs = cycle_count::compute(seq_, gs, with(engine::automatic, k));
    graph_u32 gf = cc_graph<graph_u32>(cuda_, spec.vertex_count, edges);
    cycle_count::result rf = cycle_count::compute(cuda_, gf, with(engine::fused, k));
    std::vector<graph_u32> graphs;
    std::vector<cycle_count::result> results;
    for (const lean_way& way : every_way()) {
      graphs.push_back(cc_graph<graph_u32>(cuda_, spec.vertex_count, edges));
      results.push_back(cycle_count::compute(cuda_, graphs.back(), with(engine::lean, k)));
      knobs_of(results.back()) = way.knobs;
    }
    for (int step = 0; step < 3; ++step) {
      legacy::cycle_enum_batch_options params;
      params.num_deletions = 100;
      params.num_insertions = 100;
      params.seed = rng();
      const auto b = legacy::cycle_enum_batch(gs.to_csr(seq_).view(), params);
      const cycle_count::stats q = cycle_count::update(seq_, gs, b.view(), rs);
      (void)cycle_count::update(cuda_, gf, b.view(), rf);
      SCOPED_TRACE(::testing::Message() << "step " << step);
      EXPECT_EQ(cc_counts(rf), cc_counts(rs));
      for (std::size_t i = 0; i < graphs.size(); ++i) {
        SCOPED_TRACE(every_way()[i].name);
        const cycle_count::stats s = cycle_count::update(cuda_, graphs[i], b.view(), results[i]);
        EXPECT_EQ(cc_counts(results[i]), cc_counts(rs));
        EXPECT_EQ(s.cycles_added, q.cycles_added);
        EXPECT_EQ(s.cycles_removed, q.cycles_removed);
        EXPECT_EQ(counters_of(results[i]).path, expected_path(every_way()[i], k));
      }
    }
    for (const graph_u32& g : graphs) {
      EXPECT_FALSE(dyng::detail::graph_access::impl(g).host_current()) << "downloaded";
    }
  }
}

/// A graph on 300,000 vertices with near neighbours, 20,000 of its edges, and as many edges that it
/// does not have: these reach further than any of its own, so the batch that deletes the ones and
/// inserts the others has the batch with its lists exchanged as its inverse.
struct large_example {
  std::int32_t n = 300000;       ///< the vertices
  std::vector<cc_edge> edges;    ///< the edges of the graph
  std::vector<cc_edge> removed;  ///< the deletions of the batch
  std::vector<cc_edge> added;    ///< its insertions
};

large_example make_large_example() {
  large_example out;
  const std::int32_t n = out.n;
  std::mt19937_64 rng(99);
  std::uniform_int_distribution<std::int32_t> vertex(0, n - 1);
  std::vector<cc_edge>& pairs = out.edges;
  pairs.reserve(6 * static_cast<std::size_t>(n));
  for (std::int32_t i = 0; i < 3 * n; ++i) {
    const std::int32_t u = vertex(rng);
    const std::int32_t v = (u + 1 + static_cast<std::int32_t>(rng() % 6)) % n;
    pairs.emplace_back(u, v);
    pairs.emplace_back(v, u);
  }
  std::sort(pairs.begin(), pairs.end());
  pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
  std::set<cc_edge> deletions;
  std::set<cc_edge> insertions;
  while (deletions.size() < 20000) {
    deletions.insert(pairs[rng() % pairs.size()]);
  }
  while (insertions.size() < 20000) {
    const std::int32_t u = vertex(rng);
    insertions.emplace(u, (u + 7 + static_cast<std::int32_t>(rng() % 3)) % n);
  }
  out.removed.assign(deletions.begin(), deletions.end());
  out.added.assign(insertions.begin(), insertions.end());
  return out;
}

// More walks than the device runs at a time; then the inverse batch, which gives the first histogram
// back. The batch and its inverse take turns, each time with other paths and sizes.
TEST_F(CycleCountLean, ALargeBatchAndItsInverse) {
  const large_example example = make_large_example();
  graph_u32 g = cc_graph<graph_u32>(cuda_, example.n, example.edges);
  graph_u32 gs = cc_graph<graph_u32>(seq_, example.n, example.edges);
  cycle_count::result r = cycle_count::compute(cuda_, g, with(engine::lean, 4));
  cycle_count::result rs = cycle_count::compute(seq_, gs, with(engine::automatic, 4));
  const hist before = cc_counts(r);
  ASSERT_EQ(before, cc_counts(rs));
  const batch_u batch = cc_batch<unweighted>(example.removed, example.added);
  const batch_u back = cc_batch<unweighted>(example.added, example.removed);
  const cycle_count::stats q = cycle_count::update(seq_, gs, batch.view(), rs);
  const hist after = cc_counts(rs);
  EXPECT_NE(after, before);
  cycle_count_lean_knobs small_walk = on_path(cycle_count_lean_path::walk);
  small_walk.pair_chunk = 20000;
  small_walk.walk_chunk = 50000;
  cycle_count_lean_knobs small_scan = small_walk;
  small_scan.path = cycle_count_lean_path::scan;
  cycle_count_lean_knobs groups;
  groups.max_hits = 30000;
  const std::vector<lean_way> ways = {
      {"automatic", {}},
      {"small walk", small_walk},
      {"small scan", small_scan},
      {"walk", on_path(cycle_count_lean_path::walk)},
      {"scan per pass", on_path(cycle_count_lean_path::scan_per_pass)},
      {"groups", groups}};
  bool forward = true;
  for (const lean_way& way : ways) {
    SCOPED_TRACE(way.name);
    knobs_of(r) = way.knobs;
    const cycle_count::stats s =
        cycle_count::update(cuda_, g, forward ? batch.view() : back.view(), r);
    EXPECT_EQ(cc_counts(r), forward ? after : before);
    EXPECT_EQ(s.cycles_added, forward ? q.cycles_added : q.cycles_removed);
    EXPECT_EQ(s.cycles_removed, forward ? q.cycles_removed : q.cycles_added);
    forward = !forward;
    const cycle_count_lean_counters& did = counters_of(r);
    if (way.name == "automatic" || way.name == "walk") {
      EXPECT_EQ(did.pair_chunks, 2);  // one of each pass
      EXPECT_EQ(did.walk_chunks, 2);
    } else if (way.name != "scan per pass" && way.name != "groups") {
      EXPECT_GT(did.pair_chunks, 4);
      EXPECT_GT(did.walk_chunks, did.pair_chunks);
    }
    if (way.name == "automatic") {
      EXPECT_EQ(did.path, cycle_count_lean_path::scan);  // too much work for walks
      EXPECT_GT(did.planned_walks, 1000000U);
    } else if (way.name == "groups") {
      EXPECT_EQ(did.path, cycle_count_lean_path::scan_per_pass);
      EXPECT_GT(did.groups, 4);
      EXPECT_GT(did.hits, 4 * way.knobs.max_hits);
    }
  }
}

// The same with a bound of 5: tables that hold the half paths of thousands of changes, and tables
// that the changes share in turns.
TEST_F(CycleCountLean, ALargeBatchOnCyclesOfFiveAndItsInverse) {
  const large_example example = make_large_example();
  graph_u32 g = cc_graph<graph_u32>(cuda_, example.n, example.edges);
  cycle_count::result r = cycle_count::compute(cuda_, g, with(engine::lean, 5));
  const hist before = cc_counts(r);
  // The host need not count the whole graph: it starts from the histogram of the static counter.
  graph_u32 gs = g.clone(seq_);
  cycle_count::result rs = r.clone(seq_);
  graph_u32 gf = g.clone(cuda_);
  cycle_count::result rf = r.clone(cuda_);
  ask_for(rf, engine::fused);
  const batch_u batch = cc_batch<unweighted>(example.removed, example.added);
  const batch_u back = cc_batch<unweighted>(example.added, example.removed);
  const cycle_count::stats q = cycle_count::update(seq_, gs, batch.view(), rs);
  (void)cycle_count::update(cuda_, gf, batch.view(), rf);
  const hist after = cc_counts(rs);
  EXPECT_NE(after, before);
  EXPECT_EQ(cc_counts(rf), after);
  cycle_count_lean_knobs small_chunks;
  small_chunks.pair_chunk = 20000;
  small_chunks.walk_chunk = 50000;
  cycle_count_lean_knobs small_tables;
  small_tables.table_slots = 100000;
  cycle_count_lean_knobs small_everything = small_chunks;
  small_everything.table_slots = 5000;
  const std::vector<lean_way> ways = {{"automatic", {}},
                                      {"small chunks", small_chunks},
                                      {"small tables", small_tables},
                                      {"small everything", small_everything},
                                      {"walk", on_path(cycle_count_lean_path::walk)},
                                      {"scan", on_path(cycle_count_lean_path::scan)}};
  bool forward = true;
  for (const lean_way& way : ways) {
    SCOPED_TRACE(way.name);
    knobs_of(r) = way.knobs;
    const cycle_count::stats s =
        cycle_count::update(cuda_, g, forward ? batch.view() : back.view(), r);
    EXPECT_EQ(cc_counts(r), forward ? after : before);
    EXPECT_EQ(s.cycles_added, forward ? q.cycles_added : q.cycles_removed);
    EXPECT_EQ(s.cycles_removed, forward ? q.cycles_removed : q.cycles_added);
    forward = !forward;
    const cycle_count_lean_counters& did = counters_of(r);
    EXPECT_EQ(did.path, expected_path(way, 5));
    EXPECT_EQ(did.in_row_builds, 2);
    EXPECT_EQ(did.planned_walks, 0U);
    EXPECT_EQ(did.table_parts, 0);  // no change has 2,500 half paths on both sides
    if (way.name == "automatic") {
      EXPECT_EQ(did.pair_chunks, 2);  // one of each pass
      EXPECT_EQ(did.tables, 2);
      EXPECT_EQ(did.extra_syncs, 0);
    } else if (way.name == "small chunks") {
      EXPECT_GT(did.pair_chunks, 10);
      EXPECT_EQ(did.tables, did.pair_chunks);
      EXPECT_GT(did.walk_chunks, 3 * did.pair_chunks);
    } else if (way.name == "small tables") {
      EXPECT_EQ(did.pair_chunks, 2);
      EXPECT_GT(did.tables, 10);
      EXPECT_EQ(did.extra_syncs, 2);
    } else if (way.name == "small everything") {
      EXPECT_GT(did.pair_chunks, 10);
      EXPECT_GT(did.tables, 2 * did.pair_chunks);
    }
  }
}

// ---- the split of the work ----------------------------------------------------------------------

// In a complete graph every row has n - 1 entries, so the numbers of pairs are known: every loop of
// the engine runs exactly as often as the chunks say, and no count depends on them.
TYPED_TEST(CycleCountLeanTyped, SmallChunksRunEveryLoopAndChangeNoCount) {
  using weight_t = typename TypeParam::weight_type;
  constexpr std::int32_t n = 12;
  const std::vector<cc_edge> edges = complete_graph(n);
  const std::vector<cc_edge> some = {{0, 1}, {1, 2}, {2, 0}, {3, 0}, {5, 7}, {7, 5}, {11, 0}};
  const std::uint64_t pairs = some.size() * (n - 1);  // 77 of each pass
  const auto chunks = [](std::uint64_t total, std::uint64_t chunk) {
    return static_cast<std::int64_t>((total + chunk - 1) / chunk);
  };
  struct split {
    std::uint32_t pair_chunk;
    std::uint64_t walk_chunk;
  };
  for (const split c :
       {split{1, 1}, split{1, 1000}, split{7, 5}, split{11, 300}, split{76, 256}, split{77, 257}}) {
    std::vector<lean_way> ways = every_way();
    for (lean_way& way : ways) {
      way.knobs.pair_chunk = c.pair_chunk;
      way.knobs.walk_chunk = c.walk_chunk;
    }
    for (const int k : {2, 3, 4, 5}) {
      SCOPED_TRACE(::testing::Message() << "pair_chunk " << c.pair_chunk << " walk_chunk "
                                        << c.walk_chunk << " k=" << k);
      engine_chain<TypeParam> chain(this->cuda_, n, edges,
                                    dyng::graph_properties::cycle_enum_compatible(), k, ways);
      for (int pass = 0; pass < 2; ++pass) {  // delete the edges, then insert them again
        chain.step(pass == 0 ? cc_batch<weight_t>(some, {}) : cc_batch<weight_t>({}, some));
        for (std::size_t i = 0; i < ways.size(); ++i) {
          SCOPED_TRACE(ways[i].name);
          // N+(t) and N-(s) have n - 1 entries each, so the joins have as many elements as the
          // walks.
          const cycle_count_lean_counters& did = chain.counters(i);
          // For length 5 a change has n - 1 pairs on each side, and a chunk holds whole changes.
          const std::uint64_t together = std::max<std::uint64_t>(c.pair_chunk / (2 * (n - 1)), 1);
          const std::int64_t of_changes = chunks(some.size(), together);
          const bool automatic = ways[i].knobs.path == cycle_count_lean_path::automatic;
          const std::int64_t of_pairs = k == 4 || (k == 5 && !automatic)
                                            ? chunks(pairs, c.pair_chunk)
                                            : 0;  // the chunks that count length 4 alone
          EXPECT_EQ(did.pair_chunks, of_pairs + (k == 5 ? of_changes : 0));
          EXPECT_EQ(did.tables, k == 5 ? of_changes : 0);
          std::int64_t extra = std::max<std::int64_t>(of_pairs - 1, 0);
          if (k == 5) {  // the chunks, and the array that says where each change begins
            extra += of_changes - 1 + (of_changes > 1 ? 1 : 0);
            extra += automatic ? 0 : 2;  // the pairs and the first chunk
            extra += did.scans;          // which the bound of 5 does not plan with
          }
          EXPECT_EQ(did.extra_syncs, extra);
          if (k == 3) {
            EXPECT_EQ(did.walk_chunks, chunks(pairs, c.walk_chunk));
          } else if (k == 4) {
            EXPECT_GE(did.walk_chunks, chunks(60 * (n - 2), c.walk_chunk));
          } else if (k == 5) {
            // The half paths of both sides have more elements than length 4 has walks.
            EXPECT_GE(did.walk_chunks, chunks(2 * 60 * (n - 2), c.walk_chunk));
          } else {
            EXPECT_EQ(did.walk_chunks, 0);
          }
        }
      }
    }
  }
}

// The parts of a scan with known numbers: the complete graph on 12 vertices and 7 changes with 7
// sources. The scan finds the 11 edges into each source, which is 77 hits.
TYPED_TEST(CycleCountLeanTyped, AScanIsRepeatedDividedAndCutIntoPieces) {
  using weight_t = typename TypeParam::weight_type;
  constexpr std::int32_t n = 12;
  const std::vector<cc_edge> edges = complete_graph(n);
  const std::vector<cc_edge> some = {{0, 1}, {1, 2}, {2, 0}, {3, 0}, {5, 7}, {7, 5}, {11, 0}};
  constexpr std::uint64_t hits = 7 * (n - 1);
  cycle_count_lean_knobs repeated = on_path(cycle_count_lean_path::scan);
  repeated.first_hits = 10;
  cycle_count_lean_knobs grouped = on_path(cycle_count_lean_path::scan);
  grouped.max_hits = 20;
  cycle_count_lean_knobs small_groups = on_path(cycle_count_lean_path::scan_per_pass);
  small_groups.max_hits = 8;
  small_groups.first_hits = 1;
  cycle_count_lean_knobs pieces = on_path(cycle_count_lean_path::scan);
  pieces.hub_entries = 4;
  cycle_count_lean_knobs single_entries = on_path(cycle_count_lean_path::scan_per_pass);
  single_entries.hub_entries = 1;
  cycle_count_lean_knobs exact = on_path(cycle_count_lean_path::scan);
  exact.first_hits = hits;
  exact.max_hits = hits;
  exact.hub_entries = n - 1;
  const std::vector<lean_way> ways = {{"repeated", repeated},         {"grouped", grouped},
                                      {"small groups", small_groups}, {"pieces", pieces},
                                      {"entries", single_entries},    {"exact", exact}};
  for (const auto& props :
       {dyng::graph_properties::cycle_enum_compatible(), dyng::graph_properties{}}) {
    for (const int k : {3, 4, 5}) {
      SCOPED_TRACE(::testing::Message() << "k=" << k << " as_sets=" << props.semantics.as_sets);
      engine_chain<TypeParam> chain(this->cuda_, n, edges, props, k, ways, true);
      for (int pass = 0; pass < 2; ++pass) {  // delete the edges, then insert them again
        SCOPED_TRACE(::testing::Message() << "pass " << pass);
        chain.step(pass == 0 ? cc_batch<weight_t>(some, {}) : cc_batch<weight_t>({}, some));
        for (std::size_t i = 0; i < ways.size(); ++i) {
          SCOPED_TRACE(ways[i].name);
          const cycle_count_lean_counters& did = chain.counters(i);
          EXPECT_EQ(did.hits, hits);  // whatever was repeated is not counted twice
          const std::int64_t joins = std::max<std::int64_t>(did.groups, 1);
          // At a bound of 5 the last chunk of pairs is that of length 5. Its synchronization and
          // the one before it come on top, and so does the first scan.
          const std::int64_t of_pairs = did.pair_chunks - (k == 5 ? 1 : 0);
          EXPECT_EQ(did.extra_syncs,
                    (did.scans - 1) + (joins - 1) + (k > 3 ? of_pairs - 1 : 0) + (k == 5 ? 3 : 0));
        }
        // The first scan of a new handle finds 10 places; the buffer that has grown stays.
        EXPECT_EQ(chain.counters(0).path, cycle_count_lean_path::scan);
        EXPECT_EQ(chain.counters(0).scans, pass == 0 ? 2 : 1);
        EXPECT_EQ(chain.counters(0).hub_pieces, 0U);
        // 77 hits are too many for one scan of 20: 1 + 96 / 20 groups, after the scan that said so.
        EXPECT_EQ(chain.counters(1).path, cycle_count_lean_path::scan_per_pass);
        EXPECT_EQ(chain.counters(1).groups, 5);
        EXPECT_GE(chain.counters(1).scans, 6);
        // 8 hits are less than one source has: 1 + 96 / 8 groups, some of them empty, and the
        // buffer grows for a group that alone has more.
        EXPECT_EQ(chain.counters(2).path, cycle_count_lean_path::scan_per_pass);
        EXPECT_EQ(chain.counters(2).groups, 13);
        EXPECT_GE(chain.counters(2).scans, 14);
        // Rows of 10 and 11 entries in pieces of 4, or of 1 in the graph of the pass.
        EXPECT_EQ(chain.counters(3).scans, 1);
        EXPECT_EQ(chain.counters(3).hub_pieces, 3U * n);
        EXPECT_EQ(chain.counters(4).scans, 1);
        EXPECT_EQ(chain.counters(4).hub_pieces, edges.size());
        // Sizes that are just large enough.
        EXPECT_EQ(chain.counters(5).path, cycle_count_lean_path::scan);
        EXPECT_EQ(chain.counters(5).scans, 1);
        EXPECT_EQ(chain.counters(5).hub_pieces, 0U);
      }
    }
  }
}

// The tables of length 5 with known sizes. In the complete graph on 12 vertices each side of a
// change has far more than 6 half paths, so its table has a slot for every vertex: 12 for each of the
// 7 changes.
TYPED_TEST(CycleCountLeanTyped, TheTablesAreSharedInTurnsAndCountedInParts) {
  using weight_t = typename TypeParam::weight_type;
  constexpr std::int32_t n = 12;
  const std::vector<cc_edge> edges = complete_graph(n);
  const std::vector<cc_edge> some = {{0, 1}, {1, 2}, {2, 0}, {3, 0}, {5, 7}, {7, 5}, {11, 0}};
  struct split {
    std::uint64_t slots;     ///< the array
    std::int64_t tables;     ///< how often it is filled in a pass
    std::int64_t parts;      ///< how many of these times for a part
    std::int64_t more_sync;  ///< whether the host has to know where each change begins
  };
  const std::vector<split> splits = {{84, 1, 0, 0},   {83, 2, 0, 1},  {36, 3, 0, 1}, {12, 7, 0, 1},
                                     {11, 14, 14, 1}, {5, 21, 21, 1}, {1, 84, 84, 1}};
  std::vector<lean_way> ways;
  for (const split& s : splits) {
    lean_way way{"array of " + std::to_string(s.slots), {}};
    way.knobs.table_slots = s.slots;
    ways.push_back(way);
  }
  for (const auto& props :
       {dyng::graph_properties::cycle_enum_compatible(), dyng::graph_properties{}}) {
    SCOPED_TRACE(::testing::Message() << "as_sets=" << props.semantics.as_sets);
    engine_chain<TypeParam> chain(this->cuda_, n, edges, props, 5, ways);
    for (int pass = 0; pass < 2; ++pass) {  // delete the edges, then insert them again
      SCOPED_TRACE(::testing::Message() << "pass " << pass);
      chain.step(pass == 0 ? cc_batch<weight_t>(some, {}) : cc_batch<weight_t>({}, some));
      for (std::size_t i = 0; i < ways.size(); ++i) {
        SCOPED_TRACE(ways[i].name);
        const cycle_count_lean_counters& did = chain.counters(i);
        EXPECT_EQ(did.pair_chunks, 1);
        EXPECT_EQ(did.tables, splits[i].tables);
        EXPECT_EQ(did.table_parts, splits[i].parts);
        EXPECT_EQ(did.extra_syncs, splits[i].more_sync);
      }
    }
  }
}

// Paths with one middle vertex twice, s -> t -> a -> x -> a -> s, are no cycles: a graph that has
// many of them and not one cycle of length 5.
TEST_F(CycleCountLean, HalfPathsThroughTheSameVertexAreNoCycle) {
  // 0 -> 1 -> 2 -> 0, and 2 <-> v for ten others.
  std::vector<cc_edge> edges = {{1, 2}, {2, 0}};
  for (std::int32_t v = 3; v < 13; ++v) {
    edges.emplace_back(2, v);
    edges.emplace_back(v, 2);
  }
  engine_chain<graph_u> chain(cuda_, 13, edges, dyng::graph_properties::cycle_enum_compatible(), 5,
                              every_way());
  chain.step(cc_batch<unweighted>({}, {{0, 1}}));
  chain.step(cc_batch<unweighted>({{0, 1}}, {}));
  // Then 3 -> 0 gives the cycle 0 -> 1 -> 2 -> 3 -> 0, and 3 -> 4 -> 0 one of length 5.
  chain.step(cc_batch<unweighted>({}, {{0, 1}, {3, 0}}));
  chain.step(cc_batch<unweighted>({}, {{3, 4}, {4, 0}}));
  chain.step(cc_batch<unweighted>({{2, 0}}, {}));
}

// A graph may keep self-loops, which lie on no cycle. Every vertex of a dense graph has one here, so
// each middle vertex x of a path p -> x -> q can also be p or q. For the deletion of 0 -> 1 the
// lengths 3 and 4 start from the side with fewer first hops: from the target while every edge is
// there, and from the source without two of the edges into it. At a bound of 5 both comparisons of x
// are needed only with these two starts, and the counts of lengths 4 and 5 are wrong without them.
TEST_F(CycleCountLean, KeptSelfLoopsLieOnNoCycle) {
  constexpr std::int32_t n = 9;
  const std::vector<cc_edge> into_the_source = {{2, 0}, {3, 0}};
  const std::vector<cc_edge> changed = {{0, 1}, {4, 7}};
  for (const bool directed : {true, false}) {
    for (const bool fewer_into_the_source : {false, true}) {
      std::vector<cc_edge> edges = complete_graph(n);
      for (std::int32_t v = 0; v < n; ++v) {
        edges.emplace_back(v, v);
      }
      if (fewer_into_the_source) {
        for (const auto& [u, v] : into_the_source) {
          edges.erase(std::find(edges.begin(), edges.end(), cc_edge{u, v}));
          if (!directed) {
            edges.erase(std::find(edges.begin(), edges.end(), cc_edge{v, u}));
          }
        }
      }
      dyng::graph_properties props = dyng::graph_properties::cycle_enum_compatible();
      props.semantics.on_self_loop = dyng::batch_semantics::self_loop::keep;
      props.directed = directed;
      for (const int k : {3, 4, 5}) {
        SCOPED_TRACE(::testing::Message() << "directed=" << directed << " k=" << k
                                          << " fewer into 0: " << fewer_into_the_source);
        engine_chain<graph_u> chain(cuda_, n, edges, props, k, every_way());
        chain.step(cc_batch<unweighted>(changed, {}));
        chain.step(cc_batch<unweighted>({}, changed));
        // A self-loop that changes is on no cycle either.
        chain.step(cc_batch<unweighted>({{0, 0}, {1, 1}, {0, 1}}, {}));
        chain.step(cc_batch<unweighted>({}, {{0, 0}, {1, 1}, {0, 1}}));
      }
    }
  }
}

// Only the pairs are cut into chunks, each with fewer walks than a launch takes.
TEST_F(CycleCountLean, ChunksOfPairsAlone) {
  constexpr std::int32_t n = 12;
  const std::vector<cc_edge> some = {{0, 1}, {1, 2}, {2, 0}, {11, 5}};
  std::vector<lean_way> ways = every_path();
  for (lean_way& way : ways) {
    way.knobs.pair_chunk = 5;  // of 4 x 11 pairs
  }
  engine_chain<graph_u> chain(cuda_, n, complete_graph(n),
                              dyng::graph_properties::cycle_enum_compatible(), 4, ways);
  for (int pass = 0; pass < 2; ++pass) {
    chain.step(pass == 0 ? cc_batch<unweighted>(some, {}) : cc_batch<unweighted>({}, some));
    for (std::size_t i = 0; i < ways.size(); ++i) {
      EXPECT_EQ(chain.counters(i).pair_chunks, 9);
      EXPECT_EQ(chain.counters(i).walk_chunks, 9);
    }
  }
}

// Random graphs with random small sizes, each way on a handle of its own: chunks, hit buffers that
// overflow, groups of sources and long rows.
TYPED_TEST(CycleCountLeanTyped, RandomChainsWithSmallChunks) {
  std::int64_t splits = 0;
  std::int64_t repeated = 0;
  std::int64_t divided = 0;
  std::int64_t pieces = 0;
  std::int64_t turns = 0;
  std::int64_t parts = 0;
  for (const auto& [name, props] : every_semantics()) {
    SCOPED_TRACE(name);
    for (const std::uint64_t seed : test_seeds(60601, 6)) {
      SCOPED_TRACE(seed_trace(seed));
      std::mt19937_64 rng(seed);
      dyng::test::cc_spec spec = dyng::test::cc_random_spec(rng, 6, 12);
      spec.edge_probability = std::max(spec.edge_probability, 0.4);
      std::vector<cc_edge> edges = dyng::test::cc_random_edges(spec, rng);
      if (!props.directed) {
        const std::size_t m = edges.size();
        for (std::size_t i = 0; i < m; ++i) {
          edges.emplace_back(edges[i].second, edges[i].first);
        }
      }
      const int k = 3 + static_cast<int>(seed % 3);
      std::vector<lean_way> ways = every_path();
      ways.push_back({"groups", on_path(cycle_count_lean_path::scan)});
      ways.push_back({"automatic", {}});
      ways.push_back({"turns", {}});
      ways.push_back({"parts", {}});
      for (lean_way& way : ways) {
        way.knobs.pair_chunk = 1 + static_cast<std::uint32_t>(rng() % 5);
        // Length 5 has many more elements, and a launch for each few of them takes long.
        way.knobs.walk_chunk = (1 + rng() % 9) * (k == 5 ? 25 : 1);
        way.knobs.first_hits = 1 + rng() % 4;
        way.knobs.hub_entries = 1 + static_cast<std::uint32_t>(rng() % 3);
        way.knobs.table_slots = 1 + rng() % 16;
      }
      ways[2].knobs.max_hits = 4 + rng() % 12;
      ways[3].knobs.max_hits = 4 + rng() % 12;
      // The last two are about the tables of length 5: all changes in one chunk. A table has at most
      // one slot per vertex, and the batches add one vertex, so in an array of that size no table is
      // counted in parts and the changes take turns, while one of at most 4 slots is too small for a
      // change with 3 half paths on both sides.
      for (std::size_t i = 5; i < ways.size(); ++i) {
        ways[i].knobs.pair_chunk = 1000;
        ways[i].knobs.walk_chunk = 1000;
      }
      ways[5].knobs.table_slots = static_cast<std::uint64_t>(spec.vertex_count) + 1;
      ways[6].knobs.table_slots = 1 + rng() % 4;
      engine_chain<TypeParam> chain(this->cuda_, spec.vertex_count, edges, props, k, ways, true);
      for (const batch_kind kind : every_kind) {
        SCOPED_TRACE(::testing::Message() << "k=" << k << " batch kind " << static_cast<int>(kind));
        chain.step(kind, rng);
        for (std::size_t i = 0; i < ways.size(); ++i) {
          splits += chain.counters(i).walk_chunks > 2 ? 1 : 0;
          pieces += chain.counters(i).hub_pieces > 0 ? 1 : 0;
        }
        EXPECT_EQ(chain.counters(5).table_parts, 0);
        turns += chain.counters(5).tables > 2 ? 1 : 0;  // more than one in a pass
        parts += chain.counters(6).table_parts > 0 ? 1 : 0;
        repeated += chain.counters(1).scans > 1 ? 1 : 0;
        divided += chain.counters(2).groups > 2 ? 1 : 0;
        divided += chain.counters(3).groups > 2 ? 1 : 0;
      }
    }
  }
  if (std::getenv("DYNG_TEST_SEED") != nullptr) {
    return;  // the replay of one seed has one bound, and the tables are used only at a bound of 5
  }
  EXPECT_GT(splits, 0) << "no pass needed more than one chunk";
  EXPECT_GT(repeated, 0) << "no scan was repeated";
  EXPECT_GT(divided, 0) << "no pass needed more than one group";
  EXPECT_GT(pieces, 0) << "no row was scanned in pieces";
  EXPECT_GT(turns, 0) << "no changes took turns with the tables";
  EXPECT_GT(parts, 0) << "no table was counted in parts";
}

// ---- the choice between walks and a scan --------------------------------------------------------

// The planned work, on G_t for both lists: d+(t) per change, and at a bound of 4 the second hops.
// A target that the batch creates, and a self-loop, bring none. At a bound of 5 nothing is planned:
// the engine takes the last edges from the in-rows that length 5 needs, also if the knob names them.
TEST_F(CycleCountLean, ThePlanCountsTheHopsOfTheOldGraph) {
  constexpr std::int32_t n = 12;
  constexpr std::uint64_t row = n - 1;
  dyng::graph_properties props = dyng::graph_properties::cycle_enum_compatible();
  props.semantics.on_self_loop = dyng::batch_semantics::self_loop::keep;
  const batch_u b =
      cc_batch<unweighted>({{0, 1}, {4, 2}, {2, 3}}, {{0, n}, {n, 5}, {n, 6}, {7, 7}, {n + 1, n}});
  constexpr std::uint64_t anchors = 5;  // the deletions, n -> 5 and n -> 6
  for (const auto path :
       {cycle_count_lean_path::automatic, cycle_count_lean_path::walk, cycle_count_lean_path::scan,
        cycle_count_lean_path::scan_per_pass, cycle_count_lean_path::in_rows}) {
    const bool automatic =
        path == cycle_count_lean_path::automatic || path == cycle_count_lean_path::in_rows;
    for (const int k : {2, 3, 4, 5}) {
      SCOPED_TRACE(::testing::Message() << "path " << static_cast<int>(path) << " k=" << k);
      graph_u g = cc_graph<graph_u>(cuda_, n, complete_graph(n), props);
      cycle_count::result r = cycle_count::compute(cuda_, g, with(engine::lean, k));
      EXPECT_EQ(counters_of(r).path, cycle_count_lean_path::automatic) << "no update yet";
      knobs_of(r).path = path;
      (void)cycle_count::update(cuda_, g, b.view(), r);
      std::uint64_t planned = 0;
      if (automatic && (k == 3 || k == 4)) {
        planned = anchors * (k == 3 ? row : row + row * row);
      }
      EXPECT_EQ(counters_of(r).planned_walks, planned);
      const lean_way way{"", on_path(automatic ? cycle_count_lean_path::automatic : path)};
      EXPECT_EQ(counters_of(r).path, expected_path(way, k));
      EXPECT_EQ(cc_counts(r), dyng::test::cc_brute(seq_, g.clone(seq_), k));
    }
  }
}

TEST(CycleCountLeanRule, WalksUpToOneWalkPer25EdgesAndTheFixedCost) {
  using dyng::detail::cycle_count_lean_walks;
  EXPECT_TRUE(cycle_count_lean_walks(0, 0));
  EXPECT_TRUE(cycle_count_lean_walks(199999, 0));
  EXPECT_FALSE(cycle_count_lean_walks(200000, 0));
  EXPECT_FALSE(cycle_count_lean_walks(200000, 24));
  EXPECT_TRUE(cycle_count_lean_walks(200000, 25));
  EXPECT_TRUE(cycle_count_lean_walks(1399999, 30000000));
  EXPECT_FALSE(cycle_count_lean_walks(1400000, 30000000));
  EXPECT_FALSE(cycle_count_lean_walks(~std::uint64_t{0}, std::uint64_t{1} << 40));
}

// The complete graph on 150 vertices: 12 changes have 12 x (149 + 149 x 149) = 268,200 walks at a
// bound of 4, more than 22,350 / 25 + 200,000, and 1,788 at a bound of 3.
TEST_F(CycleCountLean, TheEngineScansADenseGraph) {
  constexpr std::int32_t n = 150;
  const std::vector<cc_edge> edges = complete_graph(n);
  std::vector<cc_edge> some;
  for (std::int32_t i = 0; i < 12; ++i) {
    some.emplace_back(i, (i + 1) % 12);  // a cycle of 12, so many cycles have several owners
  }
  for (const int k : {3, 4}) {
    SCOPED_TRACE(::testing::Message() << "k=" << k);
    graph_u32 g = cc_graph<graph_u32>(cuda_, n, edges);
    cycle_count::result r = cycle_count::compute(cuda_, g, with(engine::lean, k));
    const hist whole = complete_counts(n, k);
    ASSERT_EQ(cc_counts(r), whole);
    // The others start from the same histogram, so the host need not find 121 million cycles.
    graph_u32 gf = g.clone(cuda_);
    cycle_count::result rf = r.clone(cuda_);
    ask_for(rf, engine::fused);
    graph_u32 gs = g.clone(seq_);
    cycle_count::result rs = r.clone(seq_);
    for (int round = 0; round < 2; ++round) {
      SCOPED_TRACE(::testing::Message() << "round " << round);
      const batch_u b =
          round == 0 ? cc_batch<unweighted>(some, {}) : cc_batch<unweighted>({}, some);
      (void)cycle_count::update(cuda_, g, b.view(), r);
      (void)cycle_count::update(cuda_, gf, b.view(), rf);
      (void)cycle_count::update(seq_, gs, b.view(), rs);
      EXPECT_EQ(cc_counts(r), cc_counts(rf));
      EXPECT_EQ(cc_counts(r), cc_counts(rs));
      if (round == 0) {  // the second round plans on a graph without the 12 edges
        EXPECT_EQ(counters_of(r).planned_walks, k == 3 ? 1788U : 268200U);
      }
      EXPECT_EQ(counters_of(r).path,
                k == 3 ? cycle_count_lean_path::walk : cycle_count_lean_path::scan);
    }
    EXPECT_EQ(cc_counts(r), whole);
  }
}

// Both sides of the rule on one larger graph: a small batch walks, a large one scans, and the
// counts are those of the other path, of the fused engine and of the sequential update.
TEST_F(CycleCountLean, TheChoiceOfThePathChangesNoCount) {
  constexpr std::int32_t n = 20000;
  for (const std::uint64_t seed : test_seeds(2718, 2)) {
    SCOPED_TRACE(seed_trace(seed));
    std::mt19937_64 rng(seed);
    const auto near_edge = [&rng] {  // near neighbours, so that there are cycles to count
      const auto u = static_cast<std::int32_t>(rng() % n);
      return cc_edge{u, static_cast<std::int32_t>((u + n - 40 + rng() % 81) % n)};
    };
    std::set<cc_edge> set;
    while (set.size() < 20U * n) {
      set.insert(near_edge());
    }
    std::vector<cc_edge> edges;
    std::copy_if(set.begin(), set.end(), std::back_inserter(edges),
                 [](const cc_edge& e) { return e.first != e.second; });
    for (const int k : {3, 4}) {
      SCOPED_TRACE(::testing::Message() << "k=" << k);
      const std::vector<lean_way> ways = {
          {"automatic", {}}, every_path()[0], every_path()[1], every_path()[2]};
      std::vector<graph_u32> graphs;
      std::vector<cycle_count::result> results;
      for (const lean_way& way : ways) {
        graphs.push_back(cc_graph<graph_u32>(cuda_, n, edges));
        results.push_back(cycle_count::compute(cuda_, graphs.back(), with(engine::lean, k)));
        knobs_of(results.back()) = way.knobs;
      }
      graph_u32 gf = cc_graph<graph_u32>(cuda_, n, edges);
      cycle_count::result rf = cycle_count::compute(cuda_, gf, with(engine::fused, k));
      graph_u32 gs = cc_graph<graph_u32>(seq_, n, edges);
      cycle_count::result rs = cycle_count::compute(seq_, gs, with(engine::automatic, k));
      // About 20 walks per change at a bound of 3, and 420 at a bound of 4.
      const int large = k == 3 ? 12000 : 1000;
      bool walked = false;
      bool scanned = false;
      for (const int changes : {20, large, 40, large}) {
        SCOPED_TRACE(::testing::Message() << "2 x " << changes << " changes");
        const std::vector<cc_edge> present = edges_of(seq_, gs);
        std::vector<cc_edge> deletions;
        std::vector<cc_edge> insertions;
        for (int i = 0; i < changes; ++i) {
          deletions.push_back(present[rng() % present.size()]);
          insertions.push_back(near_edge());
        }
        const batch_u b = cc_batch<unweighted>(deletions, insertions);
        const cycle_count::stats q = cycle_count::update(seq_, gs, b.view(), rs);
        EXPECT_GT(q.cycles_removed + q.cycles_added, 0U);
        (void)cycle_count::update(cuda_, gf, b.view(), rf);
        EXPECT_EQ(cc_counts(rf), cc_counts(rs));
        for (std::size_t i = 0; i < ways.size(); ++i) {
          SCOPED_TRACE(ways[i].name);
          const cycle_count::stats s = cycle_count::update(cuda_, graphs[i], b.view(), results[i]);
          EXPECT_EQ(cc_counts(results[i]), cc_counts(rs));
          EXPECT_EQ(s.cycles_added, q.cycles_added);
          EXPECT_EQ(s.cycles_removed, q.cycles_removed);
        }
        const cycle_count_lean_counters& did = counters_of(results[0]);
        EXPECT_EQ(did.path,
                  changes < 100 ? cycle_count_lean_path::walk : cycle_count_lean_path::scan)
            << did.planned_walks << " walks";
        walked = walked || did.path == cycle_count_lean_path::walk;
        scanned = scanned || did.path == cycle_count_lean_path::scan;
      }
      EXPECT_TRUE(walked && scanned);
    }
  }
}

// ---- the engine in the library ------------------------------------------------------------------

TEST_F(CycleCountLean, SeveralResultsOfOneBatch) {
  const std::vector<cc_edge> edges = complete_graph(9);
  for (const auto& props :
       {dyng::graph_properties::cycle_enum_compatible(), dyng::graph_properties{}}) {
    for (const lean_way& way : every_way()) {
      SCOPED_TRACE(way.name + (props.semantics.as_sets ? ", set" : ", upsert"));
      graph_u g = cc_graph<graph_u>(cuda_, 9, edges, props);
      cycle_count::result lean3 = cycle_count::compute(cuda_, g, with(engine::lean, 3));
      cycle_count::result fused = cycle_count::compute(cuda_, g, with(engine::fused, 6));
      cycle_count::result lean4 = cycle_count::compute(cuda_, g, with(engine::lean, 4));
      cycle_count::result lean5 = cycle_count::compute(cuda_, g, with(engine::lean, 5));
      // Three lean results at a time: each has its own workspace between the passes.
      knobs_of(lean3) = way.knobs;
      knobs_of(lean4) = way.knobs;
      knobs_of(lean5) = way.knobs;
      const batch_u b = cc_batch<unweighted>({{0, 1}, {2, 3}, {4, 5}, {5, 4}}, {{8, 9}, {9, 0}});
      const auto [s3, sf, s4, s5] = dyng::update(cuda_, g, b.view(), lean3, fused, lean4, lean5);
      EXPECT_EQ(s3.engine_used, engine::lean);
      EXPECT_EQ(sf.engine_used, engine::fused);
      EXPECT_EQ(s4.engine_used, engine::lean);
      EXPECT_EQ(s5.engine_used, engine::lean);
      const graph_u after = g.clone(seq_);
      EXPECT_EQ(cc_counts(lean3), dyng::test::cc_brute(seq_, after, 3));
      EXPECT_EQ(cc_counts(fused), dyng::test::cc_brute(seq_, after, 6));
      EXPECT_EQ(cc_counts(lean4), dyng::test::cc_brute(seq_, after, 4));
      EXPECT_EQ(cc_counts(lean5), dyng::test::cc_brute(seq_, after, 5));
      EXPECT_GT(s4.cycles_removed, s3.cycles_removed);  // the cycles of length 4 on top
      EXPECT_GT(s5.cycles_removed, s4.cycles_removed);  // and those of length 5
      EXPECT_EQ(counters_of(lean3).path, expected_path(way, 3));
      EXPECT_EQ(counters_of(lean4).path, expected_path(way, 4));
      EXPECT_EQ(counters_of(lean5).path, expected_path(way, 5));
    }
  }
}

TEST_F(CycleCountLean, TwoStreamsInTurn) {
  cudaStream_t a = nullptr;
  cudaStream_t b = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&a, cudaStreamNonBlocking), cudaSuccess);
  ASSERT_EQ(cudaStreamCreateWithFlags(&b, cudaStreamNonBlocking), cudaSuccess);
  {
    const resources streams[] = {resources::cuda(0, dyng::stream_ref(a)),
                                 resources::cuda(0, dyng::stream_ref(b))};
    std::mt19937_64 rng(11);
    dyng::test::cc_spec spec;
    spec.vertex_count = 200;
    spec.edge_probability = 0.05;
    const std::vector<cc_edge> edges = dyng::test::cc_random_edges(spec, rng);
    for (const lean_way& way : every_way()) {
      SCOPED_TRACE(way.name);
      graph_u g = cc_graph<graph_u>(streams[0], spec.vertex_count, edges);
      graph_u gs = cc_graph<graph_u>(seq_, spec.vertex_count, edges);
      cycle_count::result r = cycle_count::compute(streams[0], g, with(engine::lean, 5));
      cycle_count::result rs = cycle_count::compute(seq_, gs, with(engine::automatic, 5));
      knobs_of(r) = way.knobs;
      for (int step = 0; step < 6; ++step) {
        const batch_u batch = random_batch(seq_, gs, every_kind[step], rng);
        const resources& res = streams[step % 2];
        (void)cycle_count::update(res, g, batch.view(), r);
        (void)cycle_count::update(seq_, gs, batch.view(), rs);
        EXPECT_EQ(cc_counts(r), cc_counts(rs)) << "step " << step;
        res.synchronize();  // the next step reads the graph on the other stream
      }
    }
  }
  ASSERT_EQ(cudaStreamSynchronize(a), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(b), cudaSuccess);
  ASSERT_EQ(cudaStreamDestroy(a), cudaSuccess);
  ASSERT_EQ(cudaStreamDestroy(b), cudaSuccess);
}

// The engine is a choice per update; it leaves nothing in the result that another one would miss.
TEST_F(CycleCountLean, TheEngineCanChangeBetweenTwoBatches) {
  for (const int k : {4, 5}) {
    SCOPED_TRACE(::testing::Message() << "k=" << k);
    std::mt19937_64 rng(3);
    dyng::test::cc_spec spec;
    spec.vertex_count = 40;
    spec.edge_probability = 0.2;
    const std::vector<cc_edge> edges = dyng::test::cc_random_edges(spec, rng);
    graph_u32 g = cc_graph<graph_u32>(cuda_, spec.vertex_count, edges);
    graph_u32 gs = cc_graph<graph_u32>(seq_, spec.vertex_count, edges);
    cycle_count::result r = cycle_count::compute(cuda_, g, with(engine::automatic, k));
    cycle_count::result rs = cycle_count::compute(seq_, gs, with(engine::automatic, k));
    std::size_t next_way = 0;
    for (const engine e : {engine::lean, engine::fused, engine::lean, engine::automatic,
                           engine::automatic, engine::lean, engine::fused, engine::lean}) {
      ask_for(r, e);
      if (e == engine::lean) {
        knobs_of(r).path = every_way()[next_way++].knobs.path;
      }
      const batch_u b = random_batch(seq_, gs, batch_kind::mixed, rng);
      const cycle_count::stats s = cycle_count::update(cuda_, g, b.view(), r);
      (void)cycle_count::update(seq_, gs, b.view(), rs);
      EXPECT_EQ(s.engine_used, e == engine::lean ? engine::lean : engine::fused);
      EXPECT_EQ(cc_counts(r), cc_counts(rs));
    }
    EXPECT_EQ(next_way, every_way().size());
    // compute() with the option runs the same static counters.
    EXPECT_EQ(cc_counts(cycle_count::compute(cuda_, g, with(engine::lean, k))), cc_counts(rs));
    // A clone keeps the knobs.
    knobs_of(r).walk_chunk = 123;
    knobs_of(r).table_slots = 456;
    knobs_of(r).path = cycle_count_lean_path::scan_per_pass;
    cycle_count::result copy = r.clone(cuda_);
    EXPECT_EQ(knobs_of(copy).walk_chunk, 123U);
    EXPECT_EQ(knobs_of(copy).table_slots, 456U);
    EXPECT_EQ(knobs_of(copy).path, cycle_count_lean_path::scan_per_pass);
  }
}

TEST_F(CycleCountLean, TheStagesNameThePartsOfTheEngine) {
  const std::vector<cc_edge> edges = complete_graph(8);
  const batch_u b = cc_batch<unweighted>({{0, 1}, {1, 2}}, {{7, 8}, {8, 0}});
  for (const int k : {4, 5}) {
    for (const lean_way& way : every_way()) {
      SCOPED_TRACE(::testing::Message() << way.name << " k=" << k);
      const auto path = way.knobs.path;
      const bool automatic = path == cycle_count_lean_path::automatic;
      dyng::profiler prof;
      resources res = resources::cuda();
      graph_u g = cc_graph<graph_u>(res, 8, edges);
      cycle_count::result r = cycle_count::compute(res, g, with(engine::lean, k));
      knobs_of(r).path = path;
      res.attach_profiler(&prof);
      (void)cycle_count::update(res, g, b.view(), r);
      res.attach_profiler(nullptr);
      const auto calls = [&](const std::string& name) {
        for (const dyng::stage_record& s : prof.stages()) {
          if (s.name == name) {
            return s.calls;
          }
        }
        return decltype(dyng::stage_record::calls){0};
      };
      EXPECT_EQ(calls("cycle_count.count_minus"), 1);
      EXPECT_EQ(calls("cycle_count.enact_lean"), 1);
      EXPECT_EQ(calls("cycle_count.enact_fused"), 0);
      EXPECT_EQ(calls("cycle_count.lean_plan"), automatic && k == 4 ? 1 : 0);
      const int scans = path == cycle_count_lean_path::scan            ? 1
                        : path == cycle_count_lean_path::scan_per_pass ? 2
                                                                       : 0;
      EXPECT_EQ(calls("cycle_count.lean_scan"), scans);
      EXPECT_EQ(calls("cycle_count.lean_gather"), scans);
      EXPECT_EQ(calls("cycle_count.lean_marks"), 1);  // the commit left the marks of the insertions
      EXPECT_EQ(calls("cycle_count.lean_in_rows"), k == 5 ? 2 : 0);
      // A forced path counts the lengths up to 4 before length 5 is counted.
      EXPECT_EQ(calls("cycle_count.lean_count"), k == 5 && !automatic ? 4 : 2);
      EXPECT_EQ(calls("cycle_count.finalize"), 1);
    }
  }
}

// ---- the limit of the length --------------------------------------------------------------------

/// Calls `f` and checks that it is refused because of the length, by the function `call`.
template <typename function_t>
void expect_length_refused(const char* call, function_t&& f) {
  try {
    f();
    ADD_FAILURE() << call << " accepted the bound";
  } catch (const dyng::not_supported_error& e) {
    const std::string what = e.what();
    const std::string limit =
        "up to " + std::to_string(dyng::detail::cycle_count_lean_max_length) + " vertices";
    EXPECT_NE(what.find(std::string("cycle_count::") + call), std::string::npos) << what;
    EXPECT_NE(what.find(limit), std::string::npos) << what;
    EXPECT_NE(what.find("engine::fused"), std::string::npos) << what;
  }
}

TEST_F(CycleCountLean, ComputeRefusesALongerBound) {
  constexpr int limit = dyng::detail::cycle_count_lean_max_length;
  const std::vector<cc_edge> edges = complete_graph(limit + 2);
  const graph_u g = cc_graph<graph_u>(cuda_, 80, edges);
  // Also bounds that no engine on cuda takes: the message names the engine that takes more.
  for (const int k : {limit + 1, limit + 2, 64, 65, 1000, -1}) {
    SCOPED_TRACE(::testing::Message() << "k=" << k);
    expect_length_refused("compute",
                          [&] { (void)cycle_count::compute(cuda_, g, with(engine::lean, k)); });
  }
  EXPECT_EQ(cc_counts(cycle_count::compute(cuda_, g, with(engine::lean, limit))),
            dyng::test::cc_brute(seq_, g.clone(seq_), limit));
  // No cycle is longer than the graph has vertices, so a small graph takes any bound.
  const graph_u small = cc_graph<graph_u>(cuda_, limit, complete_graph(limit));
  for (const int k : {limit + 1, 1000, -1}) {
    EXPECT_EQ(cc_counts(cycle_count::compute(cuda_, small, with(engine::lean, k))),
              cc_counts(cycle_count::compute(cuda_, small, with(engine::fused, k))));
  }
  // A graph without edges is counted before the check, on every engine.
  const graph_u none = cc_graph<graph_u>(cuda_, 100, {});
  EXPECT_EQ(cycle_count::compute(cuda_, none, with(engine::lean, -1)).total(), 0U);
  // The host backends ignore the option.
  const graph_u host = cc_graph<graph_u>(seq_, limit + 2, edges);
  EXPECT_EQ(cc_counts(cycle_count::compute(seq_, host, with(engine::lean, limit + 2))),
            dyng::test::cc_brute(seq_, host, limit + 2));
}

TEST_F(CycleCountLean, UpdateRefusesALongerBoundBeforeAnythingChanges) {
  constexpr std::int32_t limit = dyng::detail::cycle_count_lean_max_length;
  struct refused {
    const char* name;
    std::int32_t vertices;
    int k;
    batch_u batch;
  };
  const std::vector<refused> cases = {
      {"the bound of the options", limit + 2, limit + 2, cc_batch<unweighted>({{0, 1}}, {})},
      {"no bound", limit + 1, -1, cc_batch<unweighted>({{0, 1}}, {})},
      {"no bound, and the batch adds a vertex", limit, -1,
       cc_batch<unweighted>({{0, 1}}, {{0, limit}, {limit, 1}})},
      {"a bound that a new vertex reaches", limit, limit + 1,
       cc_batch<unweighted>({}, {{limit, 1}, {2, limit}})}};
  for (const auto& props :
       {dyng::graph_properties::cycle_enum_compatible(), dyng::graph_properties{}}) {
    for (const refused& c : cases) {
      SCOPED_TRACE(::testing::Message() << c.name << " as_sets=" << props.semantics.as_sets);
      const std::vector<cc_edge> edges = complete_graph(c.vertices);
      graph_u g = cc_graph<graph_u>(cuda_, c.vertices, edges, props);
      cycle_count::result r = cycle_count::compute(cuda_, g, with(engine::fused, c.k));
      const hist before = cc_counts(r);
      ask_for(r, engine::lean);  // accepted here, refused by the next update
      for (int attempt = 0; attempt < 2; ++attempt) {
        expect_length_refused("update",
                              [&] { (void)cycle_count::update(cuda_, g, c.batch.view(), r); });
        EXPECT_EQ(g.version(), 0U);
        EXPECT_EQ(r.graph_version(), 0U);
        EXPECT_EQ(g.num_vertices(), c.vertices);
        EXPECT_EQ(edges_of(cuda_, g), edges);
        EXPECT_EQ(cc_counts(r), before);
      }
      ask_for(r, engine::fused);
      (void)cycle_count::update(cuda_, g, c.batch.view(), r);
      EXPECT_EQ(g.version(), 1U);
      EXPECT_EQ(cc_counts(r), dyng::test::cc_resize(dyng::test::cc_brute(seq_, g.clone(seq_), c.k),
                                                    cc_counts(r).size()));
    }
  }
}

TEST_F(CycleCountLean, EmptyGraphsAndGraphsThatGrowUpToTheLimit) {
  constexpr int limit = dyng::detail::cycle_count_lean_max_length;
  for (const lean_way& way : every_way()) {
    SCOPED_TRACE(way.name);
    graph_u g = cc_graph<graph_u>(cuda_, 0, {});
    cycle_count::result r = cycle_count::compute(cuda_, g, with(engine::lean, limit));
    knobs_of(r) = way.knobs;
    EXPECT_EQ(r.total(), 0U);
    const std::vector<std::vector<cc_edge>> growth = {{},
                                                      {{0, 1}, {1, 0}},
                                                      {{1, 2}, {2, 0}},
                                                      {{2, 3}, {3, 0}, {3, 2}},
                                                      {{5, 0}, {3, 5}},
                                                      {{5, 6}, {6, 0}}};
    for (const std::vector<cc_edge>& insertions : growth) {
      const batch_u b = cc_batch<unweighted>({}, insertions);
      (void)cycle_count::update(cuda_, g, b.view(), r);
      EXPECT_EQ(cc_counts(r), dyng::test::cc_brute(seq_, g.clone(seq_), limit));
      EXPECT_EQ(r.bound(), std::max(2, std::min(limit, g.num_vertices())));
    }
    EXPECT_EQ(cc_counts(r), (hist{0, 0, 2, 1, 1, 1}));  // the cycle of 6 is not counted
    // A graph that has no edge yet, but every cycle in the batch.
    graph_u none = cc_graph<graph_u>(cuda_, limit, {});
    cycle_count::result all = cycle_count::compute(cuda_, none, with(engine::lean, limit));
    knobs_of(all) = way.knobs;
    (void)cycle_count::update(cuda_, none, cc_batch<unweighted>({}, complete_graph(limit)).view(),
                              all);
    EXPECT_EQ(cc_counts(all), complete_counts(limit, limit));
  }
}

// ---- memory and synchronizations ----------------------------------------------------------------

/// Counts the calls into an upstream device resource.
class counting_resource {
 public:
  explicit counting_resource(dyng::memory_resource_ref upstream) : upstream_(upstream) {}
  void* allocate(dyng::stream_ref s, std::size_t b, std::size_t a) {
    ++allocations;
    return upstream_.allocate(s, b, a);
  }
  void deallocate(dyng::stream_ref s, void* p, std::size_t b, std::size_t a) noexcept {
    upstream_.deallocate(s, p, b, a);
  }
  void* allocate_sync(std::size_t b, std::size_t a) {
    ++allocations;
    return upstream_.allocate_sync(b, a);
  }
  void deallocate_sync(void* p, std::size_t b, std::size_t a) noexcept {
    upstream_.deallocate_sync(p, b, a);
  }
  [[nodiscard]] dyng::memory_space space() const noexcept {
    return upstream_.space();
  }
  std::atomic<int> allocations{0};

 private:
  dyng::memory_resource_ref upstream_;
};

// Invariant I9, as SteadyStateUpdatesAllocateOnlyTheNextGraph of the fused engine: batches of one
// size allocate the next graph and nothing else once the workspaces have their sizes.
TEST_F(CycleCountLean, SteadyStateUpdatesAllocateOnlyTheNextGraph) {
  std::vector<lean_way> ways = every_way();
  ways.push_back({"divided", {}});
  ways.back().knobs.pair_chunk = 500;  // a pass has 100 changes with about 8 pairs on each side
  ways.back().knobs.table_slots = 1000;
  for (const lean_way& way : ways) {
    for (const int k : {3, 4, 5}) {
      SCOPED_TRACE(::testing::Message() << way.name << " k=" << k);
      resources res = resources::cuda();
      counting_resource counter(res.memory());
      res.set_memory_resource(counter);
      dyng::test::cc_spec spec;
      spec.vertex_count = 2000;
      spec.edge_probability = 8.0 / 2000.0;
      std::mt19937_64 rng(7);
      const std::vector<cc_edge> edges = dyng::test::cc_random_edges(spec, rng);
      graph_u32 g = cc_graph<graph_u32>(res, spec.vertex_count, edges);
      graph_u32 gs = cc_graph<graph_u32>(seq_, spec.vertex_count, edges);
      cycle_count::result r = cycle_count::compute(res, g, with(engine::lean, k));
      cycle_count::result rs = cycle_count::compute(seq_, gs, with(engine::automatic, k));
      knobs_of(r) = way.knobs;
      knobs_of(r).first_hits = 100;  // too small, so the first batch repeats its scan
      auto& pool = dyng::detail::resources_access::workspaces(res);
      for (int round = 0; round < 8; ++round) {
        SCOPED_TRACE(::testing::Message() << "batch " << round);
        legacy::cycle_enum_batch_options params;
        params.num_deletions = 100;
        params.num_insertions = 100;
        params.seed = rng();
        const auto b = legacy::cycle_enum_batch(gs.to_csr(seq_).view(), params);
        const std::uint64_t created = pool.statistics().created;
        const int before = counter.allocations.load();
        (void)cycle_count::update(res, g, b.view(), r);
        const int during = counter.allocations.load() - before;
        (void)cycle_count::update(seq_, gs, b.view(), rs);
        EXPECT_EQ(cc_counts(r), cc_counts(rs));
        EXPECT_EQ(counters_of(r).path, expected_path(way, k));
        if (round == 0 && way.knobs.path == cycle_count_lean_path::scan) {
          EXPECT_EQ(counters_of(r).scans, 2);
        }
        if (k == 5 && way.name == "divided") {
          EXPECT_GT(counters_of(r).pair_chunks, 2);
          EXPECT_GT(counters_of(r).tables, counters_of(r).pair_chunks);
        }
        if (round >= 2) {
          const int scans = way.knobs.path == cycle_count_lean_path::scan            ? 1
                            : way.knobs.path == cycle_count_lean_path::scan_per_pass ? 2
                                                                                     : 0;
          EXPECT_EQ(counters_of(r).scans, scans);
          EXPECT_EQ(during, 3);  // out_row_ptr, out_col_ind, insertion_ids
          EXPECT_EQ(pool.statistics().created, created);
        }
      }
      res.synchronize();
      g = graph_u32();
      res.release_workspaces();  // the workspaces' buffers were allocated through `counter`
    }
  }
}

// An update with work in both passes makes exactly the synchronizations that the budget of its
// bound allows, less one for a path that was not planned and less one for walks, which have no hits
// to count: with set semantics (the framework puts the change lists on the device) and without (the
// engine's workspace does). Every further scan, group and chunk of pairs is counted on top, and at a
// bound of 5 what a forced path does beside length 5. That bound plans nothing and has nothing less.
// With strict budgets an excess would throw.
TEST_F(CycleCountLean, TheBudgetIsExact) {
  if (!dyng::detail::budgets_enabled()) {
    GTEST_SKIP() << "built without DYNG_DEBUG_BUDGETS";
  }
  const dyng::detail::framework::strict_budgets_scope strict;
  EXPECT_EQ(dyng::detail::cycle_count_lean_host_syncs(2), 2);
  EXPECT_EQ(dyng::detail::cycle_count_lean_host_syncs(3), 6);
  EXPECT_EQ(dyng::detail::cycle_count_lean_host_syncs(4), 8);
  EXPECT_EQ(dyng::detail::cycle_count_lean_host_syncs(5), 6);
  // Two disjoint sets of edges take turns in the graph, so both passes of every update have work.
  const std::vector<cc_edge> first = {{0, 1}, {1, 2}, {2, 0}, {5, 4}, {9, 3}};
  const std::vector<cc_edge> second = {{1, 0}, {2, 1}, {3, 0}, {6, 4}, {8, 3}};
  std::vector<cc_edge> edges = complete_graph(14);
  edges.erase(std::remove_if(edges.begin(), edges.end(),
                             [&](const cc_edge& e) {
                               return std::find(second.begin(), second.end(), e) != second.end();
                             }),
              edges.end());
  std::vector<lean_way> ways = every_way();
  for (std::size_t i = 0; i < 4; ++i) {  // all of them again with tiny sizes
    lean_way tiny = ways[i];
    tiny.name += ", tiny";
    tiny.knobs.pair_chunk = 10;
    tiny.knobs.walk_chunk = 7;
    tiny.knobs.first_hits = 3;
    tiny.knobs.hub_entries = 2;
    tiny.knobs.table_slots = 9;
    ways.push_back(tiny);
  }
  ways.push_back({"groups", on_path(cycle_count_lean_path::scan)});
  ways.back().knobs.max_hits = 30;
  ways.push_back({"groups per pass", on_path(cycle_count_lean_path::scan_per_pass)});
  ways.back().knobs.max_hits = 30;
  for (const auto& props :
       {dyng::graph_properties::cycle_enum_compatible(), dyng::graph_properties{}}) {
    for (const lean_way& way : ways) {
      for (const int k : {2, 3, 4, 5}) {
        SCOPED_TRACE(::testing::Message()
                     << way.name << " k=" << k << " as_sets=" << props.semantics.as_sets);
        const bool tiny = way.knobs.pair_chunk == 10;
        graph_u g = cc_graph<graph_u>(cuda_, 14, edges, props);
        cycle_count::result r = cycle_count::compute(cuda_, g, with(engine::lean, k));
        knobs_of(r) = way.knobs;
        for (int round = 0; round < 4; ++round) {
          SCOPED_TRACE(::testing::Message() << "round " << round);
          const batch_u b = round % 2 == 0 ? cc_batch<unweighted>(first, second)
                                           : cc_batch<unweighted>(second, first);
          ASSERT_NO_THROW((void)cycle_count::update(cuda_, g, b.view(), r));
          const auto report = dyng::detail::framework::last_budget_report();
          ASSERT_TRUE(report.measured);
          const cycle_count_lean_counters& did = counters_of(r);
          // Length 5 has one chunk of pairs per pass, or with tiny sizes one per change: a change
          // has 26 pairs or a few less. Its table has 14 slots, one for each vertex.
          const std::int64_t of_changes = k < 5 ? 0 : tiny ? 10 : 2;
          const std::int64_t of_pairs = did.pair_chunks - of_changes;  // those of length 4 alone
          std::int64_t extra = std::max<std::int64_t>(did.scans - (k == 5 ? 0 : 1), 0) +
                               std::max<std::int64_t>(did.groups - 2, 0) +
                               std::max<std::int64_t>(of_pairs - 2, 0);
          if (k == 5) {
            const bool in_rows = did.path == cycle_count_lean_path::in_rows;
            EXPECT_EQ(in_rows, way.knobs.path == cycle_count_lean_path::automatic);
            extra += in_rows ? 0 : 4;   // the pairs and the first chunk of both passes
            extra += tiny ? 2 + 8 : 0;  // where the changes begin, and the other chunks
            extra += tiny ? 10 : 0;     // where the tables of each chunk begin
            EXPECT_EQ(did.tables, tiny ? 20 : 2);
            EXPECT_EQ(did.table_parts, tiny ? 20 : 0);
          }
          EXPECT_EQ(did.extra_syncs, extra);
          if (k == 5 && way.name == "automatic") {
            EXPECT_EQ(extra, 0);  // the number of the bound is all it takes
          }
          EXPECT_EQ(of_pairs > 2, did.path != cycle_count_lean_path::in_rows && k > 3 &&
                                      (tiny || did.groups > 2));
          EXPECT_EQ(did.groups > 2, k > 2 && way.knobs.max_hits == 30);
          EXPECT_EQ(report.limit.host_syncs, dyng::detail::cycle_count_lean_host_syncs(k) + extra);
          EXPECT_EQ(report.limit.allocations, 0);
          std::int64_t expected = report.limit.host_syncs;
          if (k == 3 || k == 4) {
            expected -= way.knobs.path != cycle_count_lean_path::automatic ? 1 : 0;
            expected -= did.path == cycle_count_lean_path::walk ? 1 : 0;
          }
          if (round > 0) {  // the first update may still have to make its staging buffer
            EXPECT_EQ(report.used.own_host_syncs(), expected);
          }
          if (round > 1) {
            EXPECT_FALSE(report.reserving());
          }
        }
      }
    }
  }
}

// The dearest update that repeats nothing: the engine plans, decides to scan, and both passes have
// work. It makes as many synchronizations as the budget of its bound, so that number has no slack.
// 120 changes point at a vertex with 2,999 out-edges, which are 359,880 walks at a bound of 3.
TEST_F(CycleCountLean, AScanThatWasPlannedUsesTheWholeBudget) {
  if (!dyng::detail::budgets_enabled()) {
    GTEST_SKIP() << "built without DYNG_DEBUG_BUDGETS";
  }
  const dyng::detail::framework::strict_budgets_scope strict;
  constexpr std::int32_t n = 3000;
  std::vector<cc_edge> edges;
  std::vector<cc_edge> first;
  std::vector<cc_edge> second;
  for (std::int32_t v = 1; v < n; ++v) {
    edges.emplace_back(0, v);
    if (v + 1 < n) {
      edges.emplace_back(v, v + 1);
    }
    if (v <= 60) {
      first.emplace_back(v, 0);
      edges.emplace_back(v, 0);
    } else if (v <= 120) {
      second.emplace_back(v, 0);
    }
  }
  for (const auto& props :
       {dyng::graph_properties::cycle_enum_compatible(), dyng::graph_properties{}}) {
    for (const int k : {3, 4}) {
      SCOPED_TRACE(::testing::Message() << "k=" << k << " as_sets=" << props.semantics.as_sets);
      graph_u g = cc_graph<graph_u>(cuda_, n, edges, props);
      graph_u gs = cc_graph<graph_u>(seq_, n, edges, props);
      cycle_count::result r = cycle_count::compute(cuda_, g, with(engine::lean, k));
      cycle_count::result rs = cycle_count::compute(seq_, gs, with(engine::automatic, k));
      for (int round = 0; round < 4; ++round) {
        SCOPED_TRACE(::testing::Message() << "round " << round);
        const batch_u b = round % 2 == 0 ? cc_batch<unweighted>(first, second)
                                         : cc_batch<unweighted>(second, first);
        ASSERT_NO_THROW((void)cycle_count::update(cuda_, g, b.view(), r));
        const auto report = dyng::detail::framework::last_budget_report();
        (void)cycle_count::update(seq_, gs, b.view(), rs);
        EXPECT_EQ(cc_counts(r), cc_counts(rs));
        const cycle_count_lean_counters& did = counters_of(r);
        EXPECT_EQ(did.path, cycle_count_lean_path::scan);
        EXPECT_GE(did.planned_walks, 120U * (n - 1));
        EXPECT_EQ(did.extra_syncs, 0);
        EXPECT_EQ(report.limit.host_syncs, dyng::detail::cycle_count_lean_host_syncs(k));
        if (round > 0) {
          EXPECT_EQ(report.used.own_host_syncs(), report.limit.host_syncs);
        }
      }
    }
  }
}

/// A batch of a growing_example.
struct growing_step {
  std::size_t deletions;     ///< the edges into the hub that it deletes
  std::size_t insertions;    ///< those that it inserts
  std::int64_t pairs_waits;  ///< the waits for a host array that outgrew its place: of the pairs
  std::int64_t cuts_waits;   ///< and of the tables
};

/// Changed edges s -> hub with known numbers: every one has a pair for each of the `leaves`
/// out-edges of the hub and one for the edge root -> s, and it lies on three cycles of length 4,
/// root -> s -> hub -> leaf -> root, and on one of length 5.
struct growing_example {
  static constexpr std::int32_t sources = 300;  ///< the first half of them starts with its edge
  std::int32_t leaves;                          ///< the out-degree of the hub, vertex 0
  std::vector<cc_edge> edges;                   ///< the edges of the graph
  std::vector<char> present;                    ///< per source: is its edge in the graph

  explicit growing_example(std::int32_t out_degree) : leaves(out_degree), present(sources, 0) {
    for (std::int32_t leaf = 1; leaf <= leaves; ++leaf) {
      edges.emplace_back(0, leaf);
    }
    for (std::int32_t s = 0; s < sources; ++s) {
      edges.emplace_back(root(), source(s));
      if (s < sources / 2) {
        present[static_cast<std::size_t>(s)] = 1;
        edges.emplace_back(source(s), 0);
      }
    }
    for (const std::int32_t leaf : {1, 2, 3}) {
      edges.emplace_back(leaf, root());
    }
    edges.emplace_back(4, 1);
  }

  [[nodiscard]] std::int32_t source(std::int32_t s) const {
    return leaves + 1 + s;
  }
  [[nodiscard]] std::int32_t root() const {
    return leaves + 1 + sources;
  }
  [[nodiscard]] std::int64_t vertices() const {
    return std::int64_t{root()} + 1;
  }
  /// The histogram of a bound of 5.
  [[nodiscard]] hist counts() const {
    const auto in = static_cast<std::uint64_t>(std::count(present.begin(), present.end(), 1));
    return {0, 0, 0, 0, 3 * in, in};
  }
  /// The next batch: the first edges that are there, and the first that are not.
  batch_u next(const growing_step& step) {
    std::vector<cc_edge> deleted;
    std::vector<cc_edge> inserted;
    for (std::int32_t s = 0; s < sources; ++s) {
      char& here = present[static_cast<std::size_t>(s)];
      if (here != 0 && deleted.size() < step.deletions) {
        deleted.emplace_back(source(s), 0);
        here = 0;
      } else if (here == 0 && inserted.size() < step.insertions) {
        inserted.emplace_back(source(s), 0);
        here = 1;
      }
    }
    EXPECT_EQ(deleted.size(), step.deletions);
    EXPECT_EQ(inserted.size(), step.insertions);
    return cc_batch<unweighted>(deleted, inserted);
  }
};

/// Batches that outgrow the host arrays of a bound of 5, with strict budgets: no update waits more
/// often than its budget says, and the budget has no slack. The wait for an array that is replaced
/// is a part of it. (A build that does not count the waits compares what the engine says of them.)
void check_growing_batches(std::int32_t leaves, const cycle_count_lean_knobs& knobs,
                           const std::vector<growing_step>& steps) {
  const dyng::detail::framework::strict_budgets_scope strict;
  for (const auto& props :
       {dyng::graph_properties::cycle_enum_compatible(), dyng::graph_properties{}}) {
    SCOPED_TRACE(::testing::Message() << "as_sets=" << props.semantics.as_sets);
    const resources res = resources::cuda();  // a new handle has no array of an earlier update
    growing_example example(leaves);
    graph_u g = cc_graph<graph_u>(res, example.vertices(), example.edges, props);
    cycle_count::result r = cycle_count::compute(res, g, with(engine::lean, 5));
    ASSERT_EQ(cc_counts(r), example.counts());
    knobs_of(r) = knobs;
    for (std::size_t i = 0; i < steps.size(); ++i) {
      const growing_step& step = steps[i];
      SCOPED_TRACE(::testing::Message() << "batch " << i << " with " << step.deletions
                                        << " deletions and " << step.insertions << " insertions");
      const batch_u b = example.next(step);
      ASSERT_NO_THROW((void)cycle_count::update(res, g, b.view(), r));
      EXPECT_EQ(cc_counts(r), example.counts());
      const cycle_count_lean_counters& did = counters_of(r);
      EXPECT_EQ(did.path, cycle_count_lean_path::in_rows);
      // A chunk holds the changes whose pairs fit it, and at least one. A pass of several chunks
      // reads where the pairs of each change begin, and a chunk whose tables do not fit their array
      // reads where those begin. A table has 6 slots, two for each half path leaf -> root -> s.
      const std::uint64_t together =
          std::max<std::uint64_t>(knobs.pair_chunk / (static_cast<std::uint64_t>(leaves) + 1), 1);
      std::int64_t chunks = 0;
      std::int64_t extra = step.pairs_waits + step.cuts_waits;
      for (const std::size_t changes : {step.deletions, step.insertions}) {
        const auto of_pass = static_cast<std::int64_t>((changes + together - 1) / together);
        chunks += of_pass;
        extra += of_pass > 1 ? of_pass : 0;  // the array, and the chunks after the first one
        for (std::uint64_t left = changes; left > 0; left -= std::min(left, together)) {
          extra += 6 * std::min(left, together) > knobs.table_slots ? 1 : 0;
        }
      }
      EXPECT_EQ(did.pair_chunks, chunks);
      EXPECT_EQ(did.extra_syncs, extra);
      const auto report = dyng::detail::framework::last_budget_report();
      EXPECT_EQ(report.measured, dyng::detail::budgets_enabled());
      EXPECT_EQ(report.limit.host_syncs, dyng::detail::cycle_count_lean_host_syncs(5) + extra);
      // The first update has no lists of an earlier one to wait for.
      if (report.measured && i > 0) {
        EXPECT_EQ(report.used.own_host_syncs(), report.limit.host_syncs);
      }
    }
  }
}

// The sizes that everybody runs: a hub of 100,000 out-edges, so the 4 Mi pairs of a chunk are those
// of 41 changes, and only a pass with more of them reads the array. The batches are not larger than
// that takes, because racecheck runs them too.
TEST_F(CycleCountLean, GrowingBatchesAtAHubStayWithinTheBudget) {
  check_growing_batches(
      100000, {},
      {{45, 5, 0, 0}, {5, 45, 0, 0}, {70, 5, 1, 0}, {5, 70, 0, 0}, {110, 5, 1, 0}, {5, 110, 0, 0}});
}

// The same with tiny sizes, where both arrays grow, together or alone, and in the middle of an
// update.
TEST_F(CycleCountLean, GrowingBatchesWithTinySizesStayWithinTheBudget) {
  constexpr std::int32_t leaves = 30;
  {
    SCOPED_TRACE("a chunk per change");
    cycle_count_lean_knobs knobs;
    knobs.pair_chunk = 40;
    check_growing_batches(leaves, knobs,
                          {{12, 12, 0, 0},
                           {12, 12, 0, 0},
                           {24, 24, 1, 0},
                           {6, 40, 1, 0},
                           {40, 6, 0, 0},
                           {56, 56, 0, 0}});
  }
  {
    SCOPED_TRACE("a table per change");
    cycle_count_lean_knobs knobs;
    knobs.table_slots = 9;
    check_growing_batches(leaves, knobs,
                          {{12, 12, 0, 0},
                           {12, 12, 0, 0},
                           {24, 24, 0, 1},
                           {6, 40, 0, 1},
                           {40, 6, 0, 0},
                           {56, 56, 0, 0}});
  }
  {
    SCOPED_TRACE("both");
    cycle_count_lean_knobs knobs;
    knobs.pair_chunk = 620;  // 20 changes
    knobs.table_slots = 9;
    check_growing_batches(leaves, knobs,
                          {{4, 4, 0, 0},
                           {4, 4, 0, 0},
                           {8, 12, 0, 1},
                           {24, 40, 1, 1},
                           {64, 64, 1, 0},
                           {64, 64, 0, 0}});
  }
}

}  // namespace
