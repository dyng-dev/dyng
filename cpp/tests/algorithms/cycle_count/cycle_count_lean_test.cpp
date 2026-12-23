// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file cycle_count_lean_test.cpp
 * @brief The lean engine of cycle_count (engine::lean on cuda; label gpu, skipped without a device).
 *
 *   - Counts: after every batch of a random chain the histogram equals the brute-force count, the
 *     sequential update and the fused engine, for both offset types, with and without weights,
 *     under every batch semantics (batches merged on the device and on the host), with new
 *     vertices, edges deleted and inserted again, kept self-loops, hubs and dense blocks.
 *   - The split of the work: the same counts with chunks so small that every loop runs more than
 *     once; the engine's counters say that it did.
 *   - The engine as a part of the library: several results of one batch, two streams, a change of
 *     the engine between two batches, the limit of the length, the profiler stages, and the budgets
 *     of allocations and host synchronizations.
 *
 * The mutants of the CTests `cycle_count.mutation.cuda.lean_*` are built with this file; each of
 * them must fail here. The committed histograms of the original are in cycle_count_fixture_test.cpp,
 * which runs this engine too.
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
  std::vector<std::pair<const char*, dyng::graph_properties>> out;
  dyng::graph_properties set = dyng::graph_properties::cycle_enum_compatible();
  out.emplace_back("set", set);
  set.semantics.on_self_loop = keep;
  out.emplace_back("set, self-loops kept", set);
  set.directed = false;
  out.emplace_back("undirected set, self-loops kept", set);
  dyng::graph_properties upsert;
  out.emplace_back("upsert", upsert);
  upsert.directed = false;
  out.emplace_back("undirected upsert", upsert);
  dyng::graph_properties ignore;
  ignore.semantics.on_existing_insert = dyng::batch_semantics::existing_insert::ignore;
  ignore.semantics.on_self_loop = keep;
  out.emplace_back("ignore, self-loops kept", ignore);
  dyng::graph_properties insertions_first;
  insertions_first.semantics.deletions_first = false;
  out.emplace_back("insertions first", insertions_first);
  return out;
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

/// One graph on three engines: lean and fused on cuda, and the sequential update. step() applies a
/// batch to each and compares everything with everything, and with the brute-force count.
template <typename graph_t>
class three_engines {
 public:
  three_engines(const resources& cuda, std::int64_t n, const std::vector<cc_edge>& edges,
                const dyng::graph_properties& props, int k, const cycle_count_lean_knobs& knobs)
      : cuda_(cuda),
        k_(k),
        g_lean_(cc_graph<graph_t>(cuda, n, edges, props)),
        g_fused_(cc_graph<graph_t>(cuda, n, edges, props)),
        g_seq_(cc_graph<graph_t>(seq_, n, edges, props)),
        lean_(cycle_count::compute(cuda, g_lean_, with(engine::lean, k))),
        fused_(cycle_count::compute(cuda, g_fused_, with(engine::fused, k))),
        sequential_(cycle_count::compute(seq_, g_seq_, with(engine::automatic, k))) {
    knobs_of(lean_) = knobs;
    EXPECT_EQ(cc_counts(lean_), cc_counts(sequential_));
  }

  template <typename batch_t>
  void step(const batch_t& b) {
    const cycle_count::stats s = cycle_count::update(cuda_, g_lean_, b.view(), lean_);
    const cycle_count::stats f = cycle_count::update(cuda_, g_fused_, b.view(), fused_);
    const cycle_count::stats q = cycle_count::update(seq_, g_seq_, b.view(), sequential_);
    EXPECT_EQ(s.engine_used, engine::lean);
    EXPECT_EQ(f.engine_used, engine::fused);
    EXPECT_EQ(cc_counts(lean_), cc_counts(sequential_));
    EXPECT_EQ(cc_counts(lean_), cc_counts(fused_));
    EXPECT_EQ(cc_counts(lean_), dyng::test::cc_resize(dyng::test::cc_brute(seq_, g_seq_, k_),
                                                      cc_counts(lean_).size()));
    EXPECT_EQ(s.cycles_added, q.cycles_added);
    EXPECT_EQ(s.cycles_removed, q.cycles_removed);
    EXPECT_EQ(s.affected, q.affected);
    EXPECT_EQ(s.deletions, q.deletions);
    EXPECT_EQ(s.insertions, q.insertions);
    EXPECT_EQ(lean_.bound(), sequential_.bound());
    EXPECT_EQ(lean_.graph_version(), g_lean_.version());
  }

  /// A random batch, drawn from the sequential graph (the one on cuda stays on the device).
  void step(batch_kind kind, std::mt19937_64& rng) {
    step(random_batch(seq_, g_seq_, kind, rng));
  }

  [[nodiscard]] const cycle_count_lean_counters& counters() const {
    return counters_of(lean_);
  }

 private:
  resources cuda_;
  resources seq_ = resources::sequential();
  int k_;
  graph_t g_lean_;
  graph_t g_fused_;
  graph_t g_seq_;
  cycle_count::result lean_;
  cycle_count::result fused_;
  cycle_count::result sequential_;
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

// ---- the counts ----------------------------------------------------------------------------------

TYPED_TEST(CycleCountLeanTyped, RandomChainsMatchTheOtherCounters) {
  for (const auto& [name, props] : every_semantics()) {
    SCOPED_TRACE(name);
    for (const std::uint64_t seed : test_seeds(90210, 9)) {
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
      const int k = 2 + static_cast<int>(seed % 3);
      SCOPED_TRACE(::testing::Message() << "k=" << k);
      three_engines<TypeParam> chain(this->cuda_, spec.vertex_count, edges, props, k, {});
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
    for (const int k : {2, 3, 4}) {
      SCOPED_TRACE(::testing::Message() << "k=" << k << " as_sets=" << props.semantics.as_sets);
      const std::vector<cc_edge> edges = complete_graph(10);
      three_engines<TypeParam> chain(this->cuda_, 10, edges, props, k, {});
      chain.step(cc_batch<typename TypeParam::weight_type>(edges, {}));
      chain.step(cc_batch<typename TypeParam::weight_type>({}, edges));
      chain.step(cc_batch<typename TypeParam::weight_type>(edges, edges));
    }
  }
}

TEST_F(CycleCountLean, EveryPairOfChangesOfASmallGraph) {
  const std::vector<cc_edge> edges = complete_graph(4);
  const graph_u base = cc_graph<graph_u>(seq_, 4, edges);
  graph_u g = cc_graph<graph_u>(cuda_, 4, edges);
  cycle_count::result r = cycle_count::compute(cuda_, g, with(engine::lean, 4));
  const hist whole = cc_counts(cycle_count::compute(seq_, base, with(engine::automatic, 4)));
  ASSERT_EQ(whole, (hist{0, 0, 6, 8, 6}));  // the cycles of the complete graph on 4 vertices
  for (std::size_t i = 0; i < edges.size(); ++i) {
    for (std::size_t j = i + 1; j < edges.size(); ++j) {
      SCOPED_TRACE(::testing::Message() << "edges " << i << " and " << j);
      std::vector<cc_edge> rest = edges;
      rest.erase(rest.begin() + static_cast<std::ptrdiff_t>(j));
      rest.erase(rest.begin() + static_cast<std::ptrdiff_t>(i));
      const std::vector<cc_edge> pair = {edges[i], edges[j]};
      (void)cycle_count::update(cuda_, g, cc_batch<unweighted>(pair, {}).view(), r);
      EXPECT_EQ(cc_counts(r), dyng::test::cc_brute(seq_, cc_graph<graph_u>(seq_, 4, rest), 4));
      (void)cycle_count::update(cuda_, g, cc_batch<unweighted>({}, pair).view(), r);
      EXPECT_EQ(cc_counts(r), whole);
    }
  }
}

// Rows longer than the pieces that the warps take, between rows of one or two entries and empty ones.
TEST_F(CycleCountLean, HubsAndEmptyRows) {
  constexpr std::int32_t n = 4000;
  std::set<cc_edge> edges;
  std::mt19937_64 rng(5);
  for (std::int32_t v = 2; v < n; ++v) {
    if (v % 7 == 0) {
      continue;  // no out-edges
    }
    edges.emplace(0, v);
    edges.emplace(v, static_cast<std::int32_t>(rng() % 2));
    edges.emplace(v, static_cast<std::int32_t>(2 + rng() % (n - 2)));
    if (v % 3 == 0) {
      edges.emplace(1, v);
    }
  }
  const std::vector<cc_edge> list(edges.begin(), edges.end());
  for (const int k : {3, 4}) {
    SCOPED_TRACE(::testing::Message() << "k=" << k);
    graph_u32 g = cc_graph<graph_u32>(cuda_, n, list);
    graph_u32 gs = cc_graph<graph_u32>(seq_, n, list);
    cycle_count::result r = cycle_count::compute(cuda_, g, with(engine::lean, k));
    cycle_count::result rs = cycle_count::compute(seq_, gs, with(engine::automatic, k));
    for (int step = 0; step < 3; ++step) {
      std::vector<cc_edge> deletions;
      std::vector<cc_edge> insertions;
      for (int i = 0; i < 12; ++i) {
        const auto u = static_cast<std::int32_t>(2 + rng() % (n - 2));
        const auto v = static_cast<std::int32_t>(2 + rng() % (n - 2));
        deletions.push_back(list[rng() % list.size()]);
        deletions.emplace_back(u, static_cast<std::int32_t>(i % 2));  // into a hub
        insertions.emplace_back(v, static_cast<std::int32_t>(i % 2));
        insertions.emplace_back(static_cast<std::int32_t>(i % 2), 7 * (1 + i));  // to an empty row
      }
      const batch_u b = cc_batch<unweighted>(deletions, insertions);
      const cycle_count::stats s = cycle_count::update(cuda_, g, b.view(), r);
      const cycle_count::stats q = cycle_count::update(seq_, gs, b.view(), rs);
      EXPECT_EQ(cc_counts(r), cc_counts(rs)) << "step " << step;
      EXPECT_EQ(s.cycles_added, q.cycles_added);
      EXPECT_EQ(s.cycles_removed, q.cycles_removed);
      EXPECT_GT(q.cycles_added + q.cycles_removed, 0U);
    }
  }
}

TEST_F(CycleCountLean, GeneratedBatchesOnLargerGraphsAgreeWithTheSequentialUpdate) {
  for (const std::uint64_t seed : test_seeds(31415, 8)) {
    std::mt19937_64 rng(seed);
    SCOPED_TRACE(seed_trace(seed));
    dyng::test::cc_spec spec;
    spec.vertex_count = 300 + static_cast<std::int64_t>(rng() % 500);
    spec.edge_probability =
        (2.0 + static_cast<double>(rng() % 8)) / static_cast<double>(spec.vertex_count);
    const std::vector<cc_edge> edges = dyng::test::cc_random_edges(spec, rng);
    const int k = 3 + static_cast<int>(seed % 2);
    graph_u32 g = cc_graph<graph_u32>(cuda_, spec.vertex_count, edges);
    graph_u32 gs = cc_graph<graph_u32>(seq_, spec.vertex_count, edges);
    cycle_count::result r = cycle_count::compute(cuda_, g, with(engine::lean, k));
    cycle_count::result rs = cycle_count::compute(seq_, gs, with(engine::automatic, k));
    for (int step = 0; step < 3; ++step) {
      legacy::cycle_enum_batch_options params;
      params.num_deletions = 100;
      params.num_insertions = 100;
      params.seed = rng();
      const auto b = legacy::cycle_enum_batch(gs.to_csr(seq_).view(), params);
      (void)cycle_count::update(cuda_, g, b.view(), r);
      (void)cycle_count::update(seq_, gs, b.view(), rs);
      EXPECT_EQ(cc_counts(r), cc_counts(rs)) << "step " << step;
    }
    EXPECT_FALSE(dyng::detail::graph_access::impl(g).host_current()) << "downloaded";
  }
}

// More walks than the device runs at a time: 300,000 vertices, 20,000 deletions and as many
// insertions; then the inverse batch with small chunks, which gives the first histogram back.
TEST_F(CycleCountLean, ALargeBatchAndItsInverse) {
  constexpr std::int32_t n = 300000;
  std::mt19937_64 rng(99);
  std::uniform_int_distribution<std::int32_t> vertex(0, n - 1);
  std::vector<cc_edge> pairs;
  pairs.reserve(6 * static_cast<std::size_t>(n));
  for (std::int32_t i = 0; i < 3 * n; ++i) {
    const std::int32_t u = vertex(rng);
    const std::int32_t v = (u + 1 + static_cast<std::int32_t>(rng() % 6)) % n;
    pairs.emplace_back(u, v);
    pairs.emplace_back(v, u);
  }
  std::sort(pairs.begin(), pairs.end());
  pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
  graph_u32 g = cc_graph<graph_u32>(cuda_, n, pairs);
  graph_u32 gs = cc_graph<graph_u32>(seq_, n, pairs);
  cycle_count::result r = cycle_count::compute(cuda_, g, with(engine::lean, 4));
  cycle_count::result rs = cycle_count::compute(seq_, gs, with(engine::automatic, 4));
  const hist before = cc_counts(r);
  EXPECT_EQ(before, cc_counts(rs));
  // The deletions are edges, and the insertions reach further than any edge of the graph, so the
  // inverse of the batch is the batch with its lists exchanged.
  std::set<cc_edge> deletions;
  std::set<cc_edge> insertions;
  while (deletions.size() < 20000) {
    deletions.insert(pairs[rng() % pairs.size()]);
  }
  while (insertions.size() < 20000) {
    const std::int32_t u = vertex(rng);
    insertions.emplace(u, (u + 7 + static_cast<std::int32_t>(rng() % 3)) % n);
  }
  const std::vector<cc_edge> removed(deletions.begin(), deletions.end());
  const std::vector<cc_edge> added(insertions.begin(), insertions.end());
  const batch_u b = cc_batch<unweighted>(removed, added);
  const cycle_count::stats s = cycle_count::update(cuda_, g, b.view(), r);
  const cycle_count::stats q = cycle_count::update(seq_, gs, b.view(), rs);
  EXPECT_EQ(cc_counts(r), cc_counts(rs));
  EXPECT_NE(cc_counts(r), before);
  EXPECT_EQ(s.cycles_added, q.cycles_added);
  EXPECT_EQ(s.cycles_removed, q.cycles_removed);
  EXPECT_EQ(counters_of(r).pair_chunks, 2);  // one of each pass
  EXPECT_EQ(counters_of(r).walk_chunks, 2);

  knobs_of(r).pair_chunk = 20000;
  knobs_of(r).walk_chunk = 50000;
  const batch_u back = cc_batch<unweighted>(added, removed);
  const cycle_count::stats t = cycle_count::update(cuda_, g, back.view(), r);
  EXPECT_EQ(cc_counts(r), before);
  EXPECT_EQ(t.cycles_added, s.cycles_removed);
  EXPECT_EQ(t.cycles_removed, s.cycles_added);
  EXPECT_GT(counters_of(r).pair_chunks, 4);
  EXPECT_GT(counters_of(r).walk_chunks, counters_of(r).pair_chunks);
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
    for (const int k : {2, 3, 4}) {
      SCOPED_TRACE(::testing::Message() << "pair_chunk " << c.pair_chunk << " walk_chunk "
                                        << c.walk_chunk << " k=" << k);
      cycle_count_lean_knobs knobs;
      knobs.pair_chunk = c.pair_chunk;
      knobs.walk_chunk = c.walk_chunk;
      three_engines<TypeParam> chain(this->cuda_, n, edges,
                                     dyng::graph_properties::cycle_enum_compatible(), k, knobs);
      for (int pass = 0; pass < 2; ++pass) {  // delete the edges, then insert them again
        chain.step(pass == 0 ? cc_batch<weight_t>(some, {}) : cc_batch<weight_t>({}, some));
        const cycle_count_lean_counters& did = chain.counters();
        EXPECT_EQ(did.path, cycle_count_lean_path::walk);
        EXPECT_EQ(did.pair_chunks, k == 4 ? chunks(pairs, c.pair_chunk) : 0);
        EXPECT_EQ(did.extra_syncs, k == 4 ? did.pair_chunks - 1 : 0);
        if (k == 3) {
          EXPECT_EQ(did.walk_chunks, chunks(pairs, c.walk_chunk));
        } else if (k == 4) {
          EXPECT_GE(did.walk_chunks, chunks(60 * (n - 2), c.walk_chunk));
        } else {
          EXPECT_EQ(did.walk_chunks, 0);
        }
      }
    }
  }
}

TYPED_TEST(CycleCountLeanTyped, RandomChainsWithSmallChunks) {
  std::int64_t splits = 0;
  for (const auto& [name, props] : every_semantics()) {
    SCOPED_TRACE(name);
    for (const std::uint64_t seed : test_seeds(60601, 4)) {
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
      cycle_count_lean_knobs knobs;
      knobs.path = cycle_count_lean_path::walk;
      knobs.pair_chunk = 1 + static_cast<std::uint32_t>(rng() % 5);
      knobs.walk_chunk = 1 + rng() % 9;
      const int k = 3 + static_cast<int>(seed % 2);
      three_engines<TypeParam> chain(this->cuda_, spec.vertex_count, edges, props, k, knobs);
      for (const batch_kind kind : every_kind) {
        SCOPED_TRACE(::testing::Message() << "k=" << k << " batch kind " << static_cast<int>(kind));
        chain.step(kind, rng);
        splits += chain.counters().walk_chunks > 2 ? 1 : 0;
      }
    }
  }
  EXPECT_GT(splits, 0) << "no pass needed more than one chunk";
}

// The planned work, on G_t for both lists: d+(t) per change, and at a bound of 4 the second hops.
// A target that the batch creates, and a self-loop, bring none.
TEST_F(CycleCountLean, ThePlanCountsTheHopsOfTheOldGraph) {
  constexpr std::int32_t n = 12;
  constexpr std::uint64_t row = n - 1;
  dyng::graph_properties props = dyng::graph_properties::cycle_enum_compatible();
  props.semantics.on_self_loop = dyng::batch_semantics::self_loop::keep;
  const batch_u b =
      cc_batch<unweighted>({{0, 1}, {4, 2}, {2, 3}}, {{0, n}, {n, 5}, {n, 6}, {7, 7}, {n + 1, n}});
  constexpr std::uint64_t anchors = 5;  // the deletions, n -> 5 and n -> 6
  for (const auto path : {cycle_count_lean_path::automatic, cycle_count_lean_path::walk}) {
    for (const int k : {2, 3, 4}) {
      SCOPED_TRACE(::testing::Message() << "path " << static_cast<int>(path) << " k=" << k);
      graph_u g = cc_graph<graph_u>(cuda_, n, complete_graph(n), props);
      cycle_count::result r = cycle_count::compute(cuda_, g, with(engine::lean, k));
      EXPECT_EQ(counters_of(r).path, cycle_count_lean_path::automatic) << "no update yet";
      knobs_of(r).path = path;
      (void)cycle_count::update(cuda_, g, b.view(), r);
      std::uint64_t planned = 0;
      if (path == cycle_count_lean_path::automatic && k > 2) {
        planned = anchors * (k == 3 ? row : row + row * row);
      }
      EXPECT_EQ(counters_of(r).planned_walks, planned);
      EXPECT_EQ(counters_of(r).path, cycle_count_lean_path::walk);
      EXPECT_EQ(cc_counts(r), dyng::test::cc_brute(seq_, g.clone(seq_), k));
    }
  }
}

// ---- the engine in the library --------------------------------------------------------------------

TEST_F(CycleCountLean, SeveralResultsOfOneBatch) {
  const std::vector<cc_edge> edges = complete_graph(9);
  for (const auto& props :
       {dyng::graph_properties::cycle_enum_compatible(), dyng::graph_properties{}}) {
    SCOPED_TRACE(props.semantics.as_sets ? "set" : "upsert");
    graph_u g = cc_graph<graph_u>(cuda_, 9, edges, props);
    cycle_count::result lean3 = cycle_count::compute(cuda_, g, with(engine::lean, 3));
    cycle_count::result fused = cycle_count::compute(cuda_, g, with(engine::fused, 6));
    cycle_count::result lean4 = cycle_count::compute(cuda_, g, with(engine::lean, 4));
    const batch_u b = cc_batch<unweighted>({{0, 1}, {2, 3}, {4, 5}, {5, 4}}, {{8, 9}, {9, 0}});
    const auto [s3, sf, s4] = dyng::update(cuda_, g, b.view(), lean3, fused, lean4);
    EXPECT_EQ(s3.engine_used, engine::lean);
    EXPECT_EQ(sf.engine_used, engine::fused);
    EXPECT_EQ(s4.engine_used, engine::lean);
    const graph_u after = g.clone(seq_);
    EXPECT_EQ(cc_counts(lean3), dyng::test::cc_brute(seq_, after, 3));
    EXPECT_EQ(cc_counts(fused), dyng::test::cc_brute(seq_, after, 6));
    EXPECT_EQ(cc_counts(lean4), dyng::test::cc_brute(seq_, after, 4));
    EXPECT_GT(s4.cycles_removed, s3.cycles_removed);  // the cycles of length 4 on top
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
    graph_u g = cc_graph<graph_u>(streams[0], spec.vertex_count, edges);
    graph_u gs = cc_graph<graph_u>(seq_, spec.vertex_count, edges);
    cycle_count::result r = cycle_count::compute(streams[0], g, with(engine::lean, 4));
    cycle_count::result rs = cycle_count::compute(seq_, gs, with(engine::automatic, 4));
    for (int step = 0; step < 6; ++step) {
      const batch_u batch = random_batch(seq_, gs, every_kind[step], rng);
      const resources& res = streams[step % 2];
      (void)cycle_count::update(res, g, batch.view(), r);
      (void)cycle_count::update(seq_, gs, batch.view(), rs);
      EXPECT_EQ(cc_counts(r), cc_counts(rs)) << "step " << step;
      res.synchronize();  // the next step reads the graph on the other stream
    }
  }
  ASSERT_EQ(cudaStreamSynchronize(a), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(b), cudaSuccess);
  ASSERT_EQ(cudaStreamDestroy(a), cudaSuccess);
  ASSERT_EQ(cudaStreamDestroy(b), cudaSuccess);
}

// The engine is a choice per update; it leaves nothing in the result that another one would miss.
TEST_F(CycleCountLean, TheEngineCanChangeBetweenTwoBatches) {
  std::mt19937_64 rng(3);
  dyng::test::cc_spec spec;
  spec.vertex_count = 40;
  spec.edge_probability = 0.2;
  const std::vector<cc_edge> edges = dyng::test::cc_random_edges(spec, rng);
  graph_u32 g = cc_graph<graph_u32>(cuda_, spec.vertex_count, edges);
  graph_u32 gs = cc_graph<graph_u32>(seq_, spec.vertex_count, edges);
  cycle_count::result r = cycle_count::compute(cuda_, g, with(engine::automatic, 4));
  cycle_count::result rs = cycle_count::compute(seq_, gs, with(engine::automatic, 4));
  for (const engine e : {engine::lean, engine::fused, engine::lean, engine::automatic,
                         engine::automatic, engine::lean}) {
    ask_for(r, e);
    const batch_u b = random_batch(seq_, gs, batch_kind::mixed, rng);
    const cycle_count::stats s = cycle_count::update(cuda_, g, b.view(), r);
    (void)cycle_count::update(seq_, gs, b.view(), rs);
    EXPECT_EQ(s.engine_used, e == engine::lean ? engine::lean : engine::fused);
    EXPECT_EQ(cc_counts(r), cc_counts(rs));
  }
  // compute() with the option runs the same static counters.
  EXPECT_EQ(cc_counts(cycle_count::compute(cuda_, g, with(engine::lean, 4))), cc_counts(rs));
  // A clone keeps the knobs.
  knobs_of(r).walk_chunk = 123;
  cycle_count::result copy = r.clone(cuda_);
  EXPECT_EQ(knobs_of(copy).walk_chunk, 123U);
}

TEST_F(CycleCountLean, TheStagesNameThePartsOfTheEngine) {
  const std::vector<cc_edge> edges = complete_graph(8);
  const batch_u b = cc_batch<unweighted>({{0, 1}, {1, 2}}, {{7, 8}, {8, 0}});
  for (const auto path : {cycle_count_lean_path::automatic, cycle_count_lean_path::walk}) {
    dyng::profiler prof;
    resources res = resources::cuda();
    graph_u g = cc_graph<graph_u>(res, 8, edges);
    cycle_count::result r = cycle_count::compute(res, g, with(engine::lean, 4));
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
    EXPECT_EQ(calls("cycle_count.lean_plan"), path == cycle_count_lean_path::automatic ? 1 : 0);
    EXPECT_EQ(calls("cycle_count.lean_marks"), 1);  // the commit left the marks of the insertions
    EXPECT_EQ(calls("cycle_count.lean_count"), 2);
    EXPECT_EQ(calls("cycle_count.finalize"), 1);
  }
}

// ---- the limit of the length ----------------------------------------------------------------------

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
  graph_u g = cc_graph<graph_u>(cuda_, 0, {});
  cycle_count::result r = cycle_count::compute(cuda_, g, with(engine::lean, 4));
  EXPECT_EQ(r.total(), 0U);
  const std::vector<std::vector<cc_edge>> growth = {
      {}, {{0, 1}, {1, 0}}, {{1, 2}, {2, 0}}, {{2, 3}, {3, 0}, {3, 2}}, {{5, 0}, {3, 5}}};
  for (const std::vector<cc_edge>& insertions : growth) {
    const batch_u b = cc_batch<unweighted>({}, insertions);
    (void)cycle_count::update(cuda_, g, b.view(), r);
    EXPECT_EQ(cc_counts(r), dyng::test::cc_brute(seq_, g.clone(seq_), 4));
    EXPECT_EQ(r.bound(), std::max(2, std::min(4, g.num_vertices())));
  }
  EXPECT_EQ(cc_counts(r), (hist{0, 0, 2, 1, 1}));  // the cycle of 5 is not counted
}

// ---- memory and synchronizations ------------------------------------------------------------------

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
  for (const int k : {3, 4}) {
    SCOPED_TRACE(::testing::Message() << "k=" << k);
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
      if (round >= 2) {
        EXPECT_EQ(during, 3);  // out_row_ptr, out_col_ind, insertion_ids
        EXPECT_EQ(pool.statistics().created, created);
      }
    }
    res.synchronize();
    g = graph_u32();
    res.release_workspaces();  // the workspaces' buffers were allocated through `counter`
  }
}

// An update with work in both passes makes exactly the synchronizations that the budget of its bound
// allows, so the budget has no slack: with set semantics (the framework puts the change lists on the
// device) and without (the engine's workspace does). Every further chunk of pairs is one more. With
// strict budgets an excess would throw.
TEST_F(CycleCountLean, TheBudgetIsExact) {
  if (!dyng::detail::budgets_enabled()) {
    GTEST_SKIP() << "built without DYNG_DEBUG_BUDGETS";
  }
  const dyng::detail::framework::strict_budgets_scope strict;
  // Two disjoint sets of edges take turns in the graph, so both passes of every update have work.
  const std::vector<cc_edge> first = {{0, 1}, {1, 2}, {2, 0}, {5, 4}, {9, 3}};
  const std::vector<cc_edge> second = {{1, 0}, {2, 1}, {3, 0}, {6, 4}, {8, 3}};
  std::vector<cc_edge> edges = complete_graph(14);
  edges.erase(std::remove_if(edges.begin(), edges.end(),
                             [&](const cc_edge& e) {
                               return std::find(second.begin(), second.end(), e) != second.end();
                             }),
              edges.end());
  for (const auto& props :
       {dyng::graph_properties::cycle_enum_compatible(), dyng::graph_properties{}}) {
    for (const std::uint32_t pair_chunk : {std::uint32_t{4} << 20, std::uint32_t{10}}) {
      for (const int k : {2, 3, 4}) {
        for (const auto path : {cycle_count_lean_path::automatic, cycle_count_lean_path::walk}) {
          SCOPED_TRACE(::testing::Message()
                       << "as_sets=" << props.semantics.as_sets << " pair_chunk " << pair_chunk
                       << " k=" << k << " path " << static_cast<int>(path));
          graph_u g = cc_graph<graph_u>(cuda_, 14, edges, props);
          cycle_count::result r = cycle_count::compute(cuda_, g, with(engine::lean, k));
          knobs_of(r).pair_chunk = pair_chunk;
          knobs_of(r).path = path;
          for (int round = 0; round < 4; ++round) {
            SCOPED_TRACE(::testing::Message() << "round " << round);
            const batch_u b = round % 2 == 0 ? cc_batch<unweighted>(first, second)
                                             : cc_batch<unweighted>(second, first);
            ASSERT_NO_THROW((void)cycle_count::update(cuda_, g, b.view(), r));
            const auto report = dyng::detail::framework::last_budget_report();
            ASSERT_TRUE(report.measured);
            const cycle_count_lean_counters& did = counters_of(r);
            EXPECT_EQ(did.extra_syncs, k == 4 ? did.pair_chunks - 2 : 0);
            EXPECT_EQ(did.extra_syncs > 0, k == 4 && pair_chunk == 10);
            EXPECT_EQ(report.limit.host_syncs,
                      dyng::detail::cycle_count_lean_host_syncs(k) + did.extra_syncs);
            EXPECT_EQ(report.limit.allocations, 0);
            std::int64_t expected = report.limit.host_syncs;
            if (path == cycle_count_lean_path::walk && k > 2) {
              --expected;  // nothing was planned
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
}

}  // namespace
