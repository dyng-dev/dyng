// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file split_bfs_test.cpp
 * @brief The split BFS (split_bfs.hpp) on p = 1, 2, 4 and 8 parts: after compute() and after every
 *        batch of random chains its levels equal dynamic_bfs on one device and a BFS written here,
 *        its parents equal that BFS, every copy of a word is the word of its owner or the poison,
 *        and the arcs that all parts read together are as many as one part reads. On trees the bytes
 *        that the parts count are the ones that a host model expects. A missing part, a message that
 *        cannot be right and an allocation that fails end in an error and never in a wrong result.
 *        The tests with parts on two cards skip if they cannot lie there (parts_support.hpp).
 */
#include "framework/split_bfs.hpp"

#include "framework/parts_support.hpp"
#include "support/test_seeds.hpp"
#include "support/thread_end.hpp"

#include <dyng/core/copy.hpp>
#include <dyng/core/error.hpp>
#include <dyng/core/memory.hpp>
#include <dyng/core/resources.hpp>
#include <dyng/core/stream.hpp>
#include <dyng/core/types.hpp>
#include <dyng/dynamic_bfs.hpp>
#include <dyng/graph/edge_batch.hpp>
#include <dyng/graph/edge_list.hpp>
#include <dyng/graph/graph.hpp>
#include <dyng/graph/graph_properties.hpp>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iterator>
#include <ostream>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace dyng::test {

/// The name of an outcome in the message of a failed comparison.
inline void PrintTo(part_outcome outcome, std::ostream* out) {  // NOLINT: the name gtest needs
  *out << to_string(outcome);
}
/// The numbers of an update, the same.
inline void PrintTo(const split_bfs_work& work, std::ostream* out) {  // NOLINT: the same
  *out << work.invalidated << " invalidated, " << work.raise_rounds << " raise rounds, "
       << work.fall_rounds << " fall rounds";
}

}  // namespace dyng::test

namespace {

namespace framework = dyng::detail::framework;
using dyng::test::one_card_placements;
using dyng::test::owner_rule;
using dyng::test::part_outcome;
using dyng::test::placement_name;
using dyng::test::split_bfs;
using dyng::test::split_bfs_options;
using dyng::test::split_bfs_work;
using dyng::test::two_card_placements;
using dyng::test::wrong_message;
using framework::part_group;
using framework::part_options;
using framework::part_poison;

using small_graph = dyng::graph<std::int32_t, std::int32_t, std::int32_t>;
using wide_graph = dyng::graph<std::int32_t, std::int64_t, std::int32_t>;
using batch_t = dyng::edge_batch<std::int32_t, std::int32_t>;
using arc = std::pair<std::int32_t, std::int32_t>;
using arc_set = std::set<arc>;

// ------------------------------------------------------------------------------------------------
// What the result must be
// ------------------------------------------------------------------------------------------------

/// The state of a graph in the test's own model, and the BFS from vertex 0 on it.
struct expected_state {
  std::int32_t n = 0;
  arc_set arcs;
  std::vector<std::int64_t> levels;   ///< -1: not reached
  std::vector<std::int64_t> parents;  ///< the lowest-id in-neighbour one level up, or -1
  std::int64_t invalidated = 0;       ///< vertices at or below a tree arc that the batch deleted
};

/// A queue BFS; then every vertex looks at all its in-neighbours.
expected_state bfs_of(std::int32_t n, const arc_set& arcs) {
  expected_state out;
  out.n = n;
  out.arcs = arcs;
  out.levels.assign(static_cast<std::size_t>(n), -1);
  out.parents.assign(static_cast<std::size_t>(n), -1);
  std::vector<std::vector<std::int32_t>> heads(static_cast<std::size_t>(n));
  for (const auto& [u, v] : arcs) heads[static_cast<std::size_t>(u)].push_back(v);
  std::deque<std::int32_t> queue{0};
  out.levels[0] = 0;
  while (!queue.empty()) {
    const auto u = static_cast<std::size_t>(queue.front());
    queue.pop_front();
    for (const std::int32_t v : heads[u]) {
      std::int64_t& level = out.levels[static_cast<std::size_t>(v)];
      if (level < 0) {
        level = out.levels[u] + 1;
        queue.push_back(v);
      }
    }
  }
  for (const auto& [u, v] : arcs) {
    const std::int64_t level = out.levels[static_cast<std::size_t>(u)];
    std::int64_t& parent = out.parents[static_cast<std::size_t>(v)];
    if (level >= 0 && out.levels[static_cast<std::size_t>(v)] == level + 1 &&
        (parent < 0 || u < parent)) {
      parent = u;
    }
  }
  return out;
}

/// The vertices whose path in the tree of `before` uses an arc that `after` does not have.
std::int64_t cut_off(const expected_state& before, const arc_set& after) {
  std::int64_t count = 0;
  for (std::int32_t v = 0; v < before.n; ++v) {
    for (std::int32_t at = v; before.parents[static_cast<std::size_t>(at)] >= 0;) {
      const auto up = static_cast<std::int32_t>(before.parents[static_cast<std::size_t>(at)]);
      if (after.count({up, at}) == 0) {
        ++count;
        break;
      }
      at = up;
    }
  }
  return count;
}

/// A graph, batches, and what must hold after compute() and after each batch.
struct chain {
  dyng::graph_properties props;
  dyng::edge_list<std::int32_t, std::int32_t> start;
  std::vector<batch_t> batches;
  std::vector<expected_state> states;  ///< [0]: after compute(), [i]: after batch i - 1

  chain(std::int32_t n, const std::vector<arc>& arcs) {
    start.num_vertices = n;
    start.num_weights = 1;
    for (const auto& [u, v] : arcs) start.add_edge(u, v, {1});
    states.push_back(bfs_of(n, arc_set(arcs.begin(), arcs.end())));
  }

  /// Adds a batch: deletions first, then insertions, as the graph applies it.
  void add(const std::vector<arc>& deleted, const std::vector<arc>& inserted) {
    batch_t batch;
    std::int32_t n = states.back().n;
    arc_set arcs = states.back().arcs;
    for (const arc& a : deleted) {
      batch.delete_edge(a.first, a.second);
      arcs.erase(a);
    }
    for (const arc& a : inserted) {
      batch.insert_edge(a.first, a.second, {2});
      arcs.insert(a);
      n = std::max({n, a.first + 1, a.second + 1});
    }
    batches.push_back(std::move(batch));
    expected_state next = bfs_of(n, arcs);
    next.invalidated = cut_off(states.back(), arcs);
    states.push_back(std::move(next));
  }
};

std::vector<arc> pick(const arc_set& from, std::size_t count, std::mt19937_64& rng) {
  std::vector<arc> out;
  std::sample(from.begin(), from.end(), std::back_inserter(out), count, rng);
  return out;
}

/// Ten batches of five kinds, each kind twice, in random order. The graph is sparse and holds a long
/// path, so that deletions cut deep trees. Some batches repeat an arc or name one that is there.
chain random_chain(std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  const auto below = [&](std::int32_t limit) {
    return static_cast<std::int32_t>(rng() % static_cast<std::uint64_t>(limit));
  };
  const std::int32_t n = 40 + below(80);
  std::vector<arc> arcs;
  for (std::int32_t v = 0; v + 1 < n / 3; ++v) arcs.emplace_back(v, v + 1);
  for (std::int32_t i = 0; i < 2 * n; ++i) arcs.emplace_back(below(n), below(n));
  chain out(n, arcs);

  std::vector<int> kinds{0, 1, 2, 3, 4, 0, 1, 2, 3, 4};
  std::shuffle(kinds.begin(), kinds.end(), rng);
  arc_set gone;  // arcs that a batch deleted and none brought back
  for (const int kind : kinds) {
    const std::int32_t now = out.states.back().n;
    const arc_set& have = out.states.back().arcs;
    const auto some = static_cast<std::size_t>(4 + below(12));
    std::vector<arc> deleted;
    std::vector<arc> inserted;
    const auto insert_some = [&] {
      inserted = pick(gone, some / 2, rng);
      while (inserted.size() < some) inserted.emplace_back(below(now), below(now));
      inserted.push_back(inserted.front());
    };
    switch (kind) {
      case 0:  // insertions only
        insert_some();
        break;
      case 1:  // deletions only, one of them of an arc that may not exist
        deleted = pick(have, some, rng);
        deleted.emplace_back(below(now), below(now));
        break;
      case 2:  // both
        deleted = pick(have, some, rng);
        insert_some();
        break;
      case 3:  // the same arcs deleted and inserted, and some that are only deleted
        inserted = pick(have, some, rng);
        deleted = inserted;
        for (const arc& a : pick(have, some / 2, rng)) deleted.push_back(a);
        inserted.emplace_back(below(now), below(now));
        deleted.push_back(inserted.back());
        break;
      default:  // new vertices, one of them without an arc
        inserted = {{below(now), now}, {now, now + 1}, {now + 1, below(now)}, {now + 3, now}};
        deleted = pick(have, 3, rng);
        break;
    }
    out.add(deleted, inserted);
    const arc_set& after = out.states.back().arcs;
    for (const arc& a : deleted) gone.insert(a);
    for (auto it = gone.begin(); it != gone.end();) {
      it = after.count(*it) != 0 ? gone.erase(it) : std::next(it);
    }
  }
  return out;
}

/// The levels of dynamic_bfs, one device and one engine, after compute() and after every batch.
std::vector<std::vector<std::int64_t>> one_device_levels(const chain& c) {
  const dyng::resources res = dyng::resources::cuda();
  small_graph g = small_graph::from_edges(res, c.start.view(), c.props);
  auto result = dyng::dynamic_bfs::compute(res, g);
  std::vector<std::vector<std::int64_t>> out{dyng::to_vector(res, result.levels())};
  for (const batch_t& batch : c.batches) {
    (void)dyng::dynamic_bfs::update(res, g, batch.view(), result);
    out.push_back(dyng::to_vector(res, result.levels()));
  }
  return out;
}

// ------------------------------------------------------------------------------------------------
// A run
// ------------------------------------------------------------------------------------------------

/// What a run counted up to one step, over all parts.
struct step_counts {
  std::int64_t entries_read = 0;
  std::int64_t exchanges = 0;    ///< of each part
  std::int64_t entry_bytes = 0;  ///< without the headers
  split_bfs_work work;
};
std::vector<std::int64_t> entries_read(const std::vector<step_counts>& steps) {
  std::vector<std::int64_t> out;
  for (const step_counts& step : steps) out.push_back(step.entries_read);
  return out;
}
std::vector<split_bfs_work> work(const std::vector<step_counts>& steps) {
  std::vector<split_bfs_work> out;
  for (const step_counts& step : steps) out.push_back(step.work);
  return out;
}

part_options options_of(part_poison poison, bool checked) {
  part_options options;
  options.poison = poison;
  options.checked = checked;
  return options;
}

/// Every word that a part holds: its own vertices, valid copies, and the poison for all others.
template <typename graph_t>
void expect_words_are_placed(const part_group& group, split_bfs<graph_t>& bfs,
                             const expected_state& state) {
  auto& engine = bfs.engine();
  const int parts = group.num_parts();
  std::vector<std::vector<std::uint64_t>> words;
  for (int part = 0; part < parts; ++part) words.push_back(engine.words(part));
  std::vector<std::set<int>> holders(static_cast<std::size_t>(state.n));
  for (const auto& [u, v] : state.arcs) {
    holders[static_cast<std::size_t>(u)].insert(engine.owner(static_cast<std::uint32_t>(v)));
  }
  const std::uint64_t poison =
      group.options().poison == part_poison::zero ? 0 : 0xA5A5A5A5A5A5A5A5U;
  for (std::int32_t v = 0; v < state.n; ++v) {
    const auto at = static_cast<std::size_t>(v);
    const int owner = engine.owner(static_cast<std::uint32_t>(v));
    for (int part = 0; part < parts; ++part) {
      const std::uint64_t word = words[static_cast<std::size_t>(part)][at];
      if (part == owner || holders[at].count(part) != 0) {
        ASSERT_EQ(word, words[static_cast<std::size_t>(owner)][at])
            << "vertex " << v << " of part " << owner << " in part " << part;
      } else if (group.options().poison != part_poison::off) {
        ASSERT_EQ(word, poison) << "vertex " << v << " of part " << owner << ": part " << part
                                << " has no arc of it";
      }
    }
  }
}

/// Runs a chain on the parts of a group and compares everything after every step.
template <typename graph_t = small_graph>
std::vector<step_counts> expect_run_is_right(const chain& c, part_group& group,
                                             split_bfs_options options = {}) {
  group.reset_reports();
  const dyng::resources host = dyng::resources::sequential();
  split_bfs<graph_t> bfs(group, graph_t::from_edges(host, c.start.view(), c.props), options);
  std::vector<step_counts> out;
  for (std::size_t step = 0; step < c.states.size(); ++step) {
    SCOPED_TRACE(step == 0 ? "after compute()" : "after batch " + std::to_string(step - 1));
    if (step > 0) bfs.update(c.batches[step - 1].view());
    const expected_state& state = c.states[step];
    EXPECT_EQ(bfs.engine().levels(), state.levels);
    EXPECT_EQ(bfs.engine().parents(), state.parents);
    EXPECT_EQ(bfs.engine().work().invalidated, state.invalidated);
    expect_words_are_placed(group, bfs, state);
    for (const auto& violation : group.violations()) {
      ADD_FAILURE() << ::testing::PrintToString(violation);
    }
    step_counts now;
    now.work = bfs.engine().work();
    const auto counters = group.counters();
    now.exchanges = counters[0].exchanges;
    for (std::size_t part = 0; part < counters.size(); ++part) {
      EXPECT_EQ(counters[part].exchanges, now.exchanges) << "part " << part;
      now.entries_read += counters[part].entries_read;
      for (std::size_t to = 0; to < counters[part].bytes_to.size(); ++to) {
        const bool other = to < counters.size() && to != part;
        const std::int64_t bytes =
            counters[part].bytes_to[to] - (other ? 8 * counters[part].exchanges : 0);
        EXPECT_TRUE(other ? bytes >= 0 : bytes == 0) << "part " << part << " to " << to;
        now.entry_bytes += bytes;
      }
    }
    out.push_back(now);
    if (::testing::Test::HasFailure()) break;  // the steps after it would only repeat it
  }
  return out;
}

/// The same with a group of its own.
template <typename graph_t = small_graph>
std::vector<step_counts> expect_run_is_right(const chain& c, const std::vector<int>& devices,
                                             part_options how, split_bfs_options options = {}) {
  SCOPED_TRACE("parts on " + placement_name(devices) + ", inboxes of " +
               std::to_string(options.inbox_capacity) + (how.checked ? ", checked" : "") +
               (how.poison == part_poison::off    ? ", no poison"
                : how.poison == part_poison::zero ? ", zeros"
                                                  : ", pattern"));
  part_group group(dyng::resources::cuda(), devices, how);
  return expect_run_is_right<graph_t>(c, group, std::move(options));
}

struct named_rule {
  std::string name;
  owner_rule rule;
};
std::vector<named_rule> owner_rules(int parts, std::uint64_t seed) {
  if (parts == 1) return {{"hash", {}}};  // every rule says the same
  return {{"hash", {}},
          {"table", dyng::test::owner_by_table(parts, seed)},
          {"one part", dyng::test::owner_is(static_cast<int>(seed) % parts)}};
}

/// Random chains with every owner rule, without poison and with both, checked and not, with small and
/// large inboxes.
void expect_random_chains_are_right(const std::vector<int>& devices) {
  for (const std::uint64_t seed : dyng::test::test_seeds(1320, 3)) {
    SCOPED_TRACE(dyng::test::seed_trace(seed));
    const chain c = random_chain(seed);
    const auto levels = one_device_levels(c);
    for (std::size_t step = 0; step < c.states.size(); ++step) {
      ASSERT_EQ(levels[step], c.states[step].levels) << "dynamic_bfs, step " << step;
    }
    const auto one_part = expect_run_is_right(c, {0}, options_of(part_poison::off, false));
    for (const named_rule& owner : owner_rules(static_cast<int>(devices.size()), seed)) {
      SCOPED_TRACE("owners: " + owner.name);
      for (const auto& [poison, checked] :
           {std::pair{part_poison::off, false}, std::pair{part_poison::pattern, false},
            std::pair{part_poison::pattern, true}, std::pair{part_poison::zero, false},
            std::pair{part_poison::zero, true}}) {
        std::array<std::vector<step_counts>, 2> of_capacity;
        for (const std::size_t large : {0U, 1U}) {
          split_bfs_options options;
          options.owner = owner.rule;
          options.inbox_capacity = large != 0 ? 4096 : 4;
          of_capacity[large] =
              expect_run_is_right(c, devices, options_of(poison, checked), options);
          if (::testing::Test::HasFailure()) return;
          EXPECT_EQ(entries_read(of_capacity[large]), entries_read(one_part));
          EXPECT_EQ(work(of_capacity[large]), work(one_part));
        }
        // One exchange for the new copies of an update and one per round, if every inbox has room.
        std::int64_t rounds = 0;
        for (const step_counts& step : one_part) {
          rounds += 1 + step.work.raise_rounds + step.work.fall_rounds;
        }
        EXPECT_EQ(of_capacity[1].back().exchanges, devices.size() > 1 ? rounds : 0);
        // An overflow costs exchanges and nothing else.
        EXPECT_EQ(of_capacity[0].back().entry_bytes, of_capacity[1].back().entry_bytes);
        EXPECT_GE(of_capacity[0].back().exchanges, of_capacity[1].back().exchanges);
        if (devices.size() == 2 && owner.name != "one part") {
          EXPECT_GT(of_capacity[0].back().exchanges, of_capacity[1].back().exchanges)
              << "no inbox was ever full: the test shows less than it says";
        }
      }
    }
  }
}

class SplitBfsOnOneCard : public ::testing::TestWithParam<int> {};
class SplitBfsOnTwoCards : public ::testing::TestWithParam<int> {};

TEST_P(SplitBfsOnOneCard, RandomChainsEqualOneDeviceAfterEveryBatch) {
  DYNG_NEED_CARDS(1);
  expect_random_chains_are_right(std::vector<int>(static_cast<std::size_t>(GetParam()), 0));
}

TEST_P(SplitBfsOnTwoCards, RandomChainsEqualOneDeviceAfterEveryBatch) {
  DYNG_NEED_CARDS(2);
  std::vector<int> devices;
  for (int part = 0; part < GetParam(); ++part) devices.push_back(part % 2);
  expect_random_chains_are_right(devices);
}

std::string parts_name(const ::testing::TestParamInfo<int>& info) {
  return std::to_string(info.param) + "_parts";
}
INSTANTIATE_TEST_SUITE_P(Parts, SplitBfsOnOneCard, ::testing::Values(1, 2, 4, 8), parts_name);
INSTANTIATE_TEST_SUITE_P(Parts, SplitBfsOnTwoCards, ::testing::Values(2, 4, 8), parts_name);

/// Runs a case on every placement, with both poisons, checked, and with a small and a large inbox.
template <typename graph_t = small_graph>
void expect_right_everywhere(const chain& c, const std::vector<std::vector<int>>& placements,
                             const owner_rule& owner = {}) {
  for (const std::vector<int>& devices : placements) {
    for (const part_poison poison : {part_poison::pattern, part_poison::zero}) {
      for (const std::uint32_t capacity : {1U, 1024U}) {
        split_bfs_options options;
        options.owner = owner;
        options.inbox_capacity = capacity;
        (void)expect_run_is_right<graph_t>(c, devices, options_of(poison, true), options);
      }
    }
  }
}

/// Fewer vertices than parts, parts without a vertex or an arc, no arc at all, and 64-bit offsets.
void expect_tiny_graphs_are_right(const std::vector<std::vector<int>>& placements) {
  chain lonely(1, {});
  lonely.add({{0, 0}}, {{0, 0}});
  lonely.add({}, {{0, 1}});
  chain path(3, {{0, 1}, {1, 2}});
  path.add({{0, 1}}, {});
  path.add({}, {{0, 2}, {2, 1}});
  path.add({{0, 2}, {2, 1}}, {{0, 1}});
  chain triangle(3, {{0, 1}, {1, 2}, {2, 0}});  // an arc into the source changes nothing
  triangle.add({{2, 0}}, {{0, 2}});
  triangle.add({{0, 1}, {0, 2}}, {});
  for (const chain* const c : {&lonely, &path, &triangle}) {
    expect_right_everywhere<small_graph>(*c, placements);
    expect_right_everywhere<wide_graph>(*c, placements);
  }
}

TEST(SplitBfsCasesOnOneCard, FewerVerticesThanParts) {
  DYNG_NEED_CARDS(1);
  expect_tiny_graphs_are_right(one_card_placements());
}

TEST(SplitBfsCasesOnTwoCards, FewerVerticesThanParts) {
  DYNG_NEED_CARDS(2);
  expect_tiny_graphs_are_right(two_card_placements());
}

/// Vertex 2 has an arc on the last part, loses it, changes its level while that part does not hold
/// it, and gets an arc there again. A part that kept the old word would use it.
void expect_a_returning_copy_is_sent_again(const std::vector<std::vector<int>>& placements) {
  chain shorter(4, {{0, 1}, {1, 2}, {2, 3}});
  shorter.add({{2, 3}}, {});
  shorter.add({}, {{0, 2}});
  shorter.add({}, {{2, 3}});
  chain lost(4, {{0, 1}, {1, 2}, {2, 3}});
  lost.add({{2, 3}}, {});
  lost.add({{1, 2}}, {});
  lost.add({}, {{2, 3}});
  lost.add({}, {{0, 2}});
  EXPECT_EQ(shorter.states.back().levels, (std::vector<std::int64_t>{0, 1, 1, 2}));
  EXPECT_EQ(lost.states[3].levels, (std::vector<std::int64_t>{0, 1, -1, -1}));
  for (const std::vector<int>& devices : placements) {
    const int last = static_cast<int>(devices.size()) - 1;
    const owner_rule owner = [last](std::uint32_t vertex) { return vertex == 3 ? last : 0; };
    expect_right_everywhere(shorter, {devices}, owner);
    expect_right_everywhere(lost, {devices}, owner);
  }
}

TEST(SplitBfsCasesOnOneCard, ACopyThatComesBackIsSentAgain) {
  DYNG_NEED_CARDS(1);
  expect_a_returning_copy_is_sent_again(one_card_placements());
}

TEST(SplitBfsCasesOnTwoCards, ACopyThatComesBackIsSentAgain) {
  DYNG_NEED_CARDS(2);
  expect_a_returning_copy_is_sent_again(two_card_placements());
}

/// 200 vertices change in one round, and all of them have an arc on every other part.
TEST(SplitBfsCasesOnOneCard, AnOverflowRepeatsTheExchangeInsideTheRound) {
  DYNG_NEED_CARDS(1);
  std::vector<arc> arcs{{0, 1}, {1, 2}};
  for (std::int32_t v = 10; v < 210; ++v) {
    arcs.emplace_back(2, v);
    for (std::int32_t head = 3; head < 10; ++head) arcs.emplace_back(v, head);
  }
  chain star(210, arcs);
  star.add({{1, 2}}, {});
  star.add({}, {{0, 2}});
  const owner_rule by_id = [](std::uint32_t vertex) { return static_cast<int>(vertex % 2); };
  std::vector<std::vector<step_counts>> runs;
  for (const std::uint32_t capacity : {1U, 4U, 4096U}) {
    split_bfs_options options;
    options.owner = by_id;
    options.inbox_capacity = capacity;
    runs.push_back(
        expect_run_is_right(star, {0, 0}, options_of(part_poison::pattern, true), options));
  }
  for (const auto& run : runs) {
    ASSERT_EQ(run.size(), 3U);
    EXPECT_EQ(entries_read(run), entries_read(runs.back()));
    EXPECT_EQ(work(run), work(runs.back()));
    EXPECT_EQ(run.back().entry_bytes, runs.back().back().entry_bytes);
  }
  // At least 100 vertices of each part go through an inbox in each of the three steps.
  EXPECT_GT(runs[0].back().exchanges, 3 * 100);
  EXPECT_GT(runs[1].back().exchanges, 3 * 100 / 4);
  EXPECT_LT(runs[2].back().exchanges, 3 * 25);
}

TEST(SplitBfsCasesOnOneCard, ParallelArcsCountOnce) {
  DYNG_NEED_CARDS(1);
  chain c(4, {{0, 1}, {0, 1}, {1, 2}, {1, 2}, {1, 3}});
  c.props = dyng::graph_properties::mosp_compatible();
  // Deletes one of the two arcs 0 -> 1: the graph still has the other.
  batch_t one;
  one.delete_edge(0, 1);
  c.batches.push_back(std::move(one));
  c.states.push_back(c.states.back());
  c.states.back().invalidated = 0;
  c.add({{0, 1}}, {});
  EXPECT_EQ(c.states.back().levels, (std::vector<std::int64_t>{0, -1, -1, -1}));
  EXPECT_EQ(one_device_levels(c)[1], c.states[1].levels);
  expect_right_everywhere(c, {{0}, {0, 0}, {0, 0, 0, 0}});
}

/// The arcs of a state as the engine takes them.
std::vector<std::uint64_t> arcs_of(const expected_state& state) {
  std::vector<std::uint64_t> out;
  for (const auto& [u, v] : state.arcs) {
    out.push_back(
        dyng::test::make_arc(static_cast<std::uint32_t>(u), static_cast<std::uint32_t>(v)));
  }
  return out;
}

/// The arcs 0 -> 1 -> ... -> n - 1.
std::vector<arc> path_of(std::int32_t n) {
  std::vector<arc> out;
  for (std::int32_t v = 0; v + 1 < n; ++v) out.emplace_back(v, v + 1);
  return out;
}

/// bytes[part][to].
using byte_table = std::vector<std::array<std::int64_t, framework::max_parts>>;

/// In a tree a vertex has one path, so its word changes at most once in an update: if it is cut off
/// or comes back. Its owner sends it then to every other part that has an arc of it, and to each such
/// part once more when it gets its first one. An entry has 12 bytes, a header 8.
void expect_the_bytes_of_a_tree(const std::vector<std::vector<int>>& placements) {
  constexpr std::int32_t n = 300;
  std::mt19937_64 rng(1337);
  std::vector<arc> arcs;
  for (std::int32_t v = 1; v < n; ++v) {
    arcs.emplace_back(static_cast<std::int32_t>(rng() % static_cast<std::uint64_t>(v)), v);
  }
  chain tree(n, arcs);
  const arc cut = arcs[0];  // 0 -> 1, with a large part of the tree below it
  tree.add({cut}, {});
  tree.add({}, {cut});
  ASSERT_GT(tree.states[1].invalidated, 20);
  for (const std::vector<int>& devices : placements) {
    for (const std::uint32_t capacity : {4U, 4096U}) {
      SCOPED_TRACE(placement_name(devices) + ", inboxes of " + std::to_string(capacity));
      part_group group(dyng::resources::cuda(), devices);
      split_bfs_options options;
      options.inbox_capacity = capacity;
      dyng::test::split_bfs_engine engine(group, options);
      std::vector<std::set<int>> held(static_cast<std::size_t>(n));  // before the step
      std::vector<std::int64_t> levels(static_cast<std::size_t>(n), -1);
      levels[0] = 0;
      for (std::size_t step = 0; step < tree.states.size(); ++step) {
        SCOPED_TRACE("step " + std::to_string(step));
        const expected_state& state = tree.states[step];
        group.reset_reports();
        engine.update(static_cast<std::uint32_t>(n), arcs_of(state));
        ASSERT_EQ(engine.levels(), state.levels);
        std::vector<std::set<int>> holds(static_cast<std::size_t>(n));
        for (const auto& [u, v] : state.arcs) {
          holds[static_cast<std::size_t>(u)].insert(engine.owner(static_cast<std::uint32_t>(v)));
        }
        byte_table expected(devices.size());
        for (std::size_t v = 0; v < holds.size(); ++v) {
          const int owner = engine.owner(static_cast<std::uint32_t>(v));
          for (const int part : holds[v]) {
            const int entries =
                (held[v].count(part) == 0 ? 1 : 0) + (levels[v] != state.levels[v] ? 1 : 0);
            if (part != owner) {
              expected[static_cast<std::size_t>(owner)][static_cast<std::size_t>(part)] +=
                  12 * entries;
            }
          }
        }
        byte_table seen;
        const auto counters = group.counters();
        for (std::size_t part = 0; part < counters.size(); ++part) {
          seen.push_back(counters[part].bytes_to);
          for (std::size_t to = 0; to < counters.size(); ++to) {
            expected[part][to] += to != part ? 8 * counters[0].exchanges : 0;
          }
        }
        EXPECT_EQ(seen, expected);
        held = holds;
        levels = state.levels;
      }
    }
  }
}

TEST(SplitBfsCasesOnOneCard, TheBytesAreThoseOfTheEntriesAndHeaders) {
  DYNG_NEED_CARDS(1);
  expect_the_bytes_of_a_tree(one_card_placements());
}

TEST(SplitBfsCasesOnTwoCards, TheBytesAreThoseOfTheEntriesAndHeaders) {
  DYNG_NEED_CARDS(2);
  expect_the_bytes_of_a_tree(two_card_placements());
}

/// Passes allocations on to another resource, and refuses one of them.
class refusing_resource {
 public:
  explicit refusing_resource(dyng::memory_resource_ref upstream) : upstream_(upstream) {}
  /// Refuse allocation number `at` from now on, the next one being 1; 0: none.
  void refuse(int at) {
    left_ = at;
  }

  void* allocate(dyng::stream_ref stream, std::size_t bytes, std::size_t alignment) {
    ask(bytes);
    return upstream_.allocate(stream, bytes, alignment);
  }
  void deallocate(dyng::stream_ref stream, void* ptr, std::size_t bytes,
                  std::size_t alignment) noexcept {
    upstream_.deallocate(stream, ptr, bytes, alignment);
  }
  void* allocate_sync(std::size_t bytes, std::size_t alignment) {
    ask(bytes);
    return upstream_.allocate_sync(bytes, alignment);
  }
  void deallocate_sync(void* ptr, std::size_t bytes, std::size_t alignment) noexcept {
    upstream_.deallocate_sync(ptr, bytes, alignment);
  }
  [[nodiscard]] dyng::memory_space space() const noexcept {
    return upstream_.space();
  }

 private:
  void ask(std::size_t bytes) {
    if (left_ > 0 && --left_ == 0) {
      throw dyng::out_of_memory_error("the test refuses " + std::to_string(bytes) + " bytes");
    }
  }

  dyng::memory_resource_ref upstream_;
  int left_ = 0;
};

/// Runs a chain once for every allocation of its first batch in the memory of one part. That
/// allocation fails, and then the same batch and the ones after it are given to the engine again. It
/// may refuse them; it must not return a wrong result. The update that fails has waited for all parts
/// when it throws, also for the kernels that spin in front of it.
void expect_no_silent_error_after_a_refused_allocation(const chain& c, int part) {
  part_group group(dyng::resources::cuda(), {0, 0});
  dyng::resources handle = group.res(part);  // shares its memory resource with the group's
  const dyng::memory_resource_ref original = handle.memory();
  refusing_resource refusing(original);
  handle.set_memory_resource(refusing);
  const auto native = [&](int p) { return static_cast<cudaStream_t>(group.res(p).stream().get()); };
  bool refused = true;
  for (int at = 1; refused; ++at) {
    SCOPED_TRACE("allocation " + std::to_string(at) + " of part " + std::to_string(part));
    ASSERT_LT(at, 100);
    split_bfs_options options;
    options.owner = [](std::uint32_t vertex) { return static_cast<int>(vertex % 2); };
    dyng::test::split_bfs_engine engine(group, options);
    const auto update = [&](std::size_t step) {
      engine.update(static_cast<std::uint32_t>(c.states[step].n), arcs_of(c.states[step]));
    };
    update(0);
    ASSERT_EQ(engine.levels(), c.states[0].levels);
    for (int p = 0; p < group.num_parts(); ++p) {  // each of them has the longest one in turn
      dyng::test::queue_spin(native(p), p == at % group.num_parts() ? dyng::test::spin_cycles
                                                                    : dyng::test::spin_cycles / 20);
    }
    refusing.refuse(at);
    refused = false;
    try {
      update(1);
    } catch (const dyng::out_of_memory_error&) {
      refused = true;
      for (int p = 0; p < group.num_parts(); ++p) {
        EXPECT_TRUE(dyng::test::is_finished(native(p))) << "work of part " << p << " is under way";
      }
    }
    refusing.refuse(0);
    for (std::size_t step = refused ? 1 : 2; step < c.states.size(); ++step) {
      SCOPED_TRACE("step " + std::to_string(step));
      try {
        update(step);
      } catch (const dyng::internal_error& e) {
        EXPECT_TRUE(refused) << e.what();
        continue;
      }
      EXPECT_EQ(engine.levels(), c.states[step].levels);
      EXPECT_EQ(engine.parents(), c.states[step].parents);
    }
    EXPECT_TRUE(refused || at > 10) << "the update allocates less than the test expects";
  }
  handle.set_memory_resource(original);
}

TEST(SplitBfsCasesOnOneCard, ARefusedAllocationIsNeverAWrongResult) {
  DYNG_NEED_CARDS(1);
  chain same_size(4, path_of(4));
  same_size.add({{0, 1}}, {});
  same_size.add({}, {{0, 2}});
  chain growing(4, path_of(4));
  growing.add({{0, 1}}, {{3, 4}, {0, 3}});
  growing.add({}, {{4, 5}, {5, 6}});
  growing.add({{0, 3}}, {{0, 6}, {6, 7}});
  for (const int part : {0, 1}) {
    expect_no_silent_error_after_a_refused_allocation(same_size, part);
    expect_no_silent_error_after_a_refused_allocation(growing, part);
  }
}

/// One part sends the next one an entry or a count that cannot be right. The receiver must find it
/// before it uses it, so its views refuse nothing, and all others must be stopped by it long before
/// they would give up on their own.
void expect_a_wrong_message_stops_all(const std::vector<std::vector<int>>& placements) {
  const chain c(64, path_of(64));  // vertex v belongs to part v % p and is sent to the next one
  for (const std::vector<int>& devices : placements) {
    const int parts = static_cast<int>(devices.size());
    if (parts == 1) continue;
    part_group group(dyng::resources::cuda(), devices, options_of(part_poison::pattern, true));
    for (const wrong_message wrong :
         {wrong_message::no_vertex, wrong_message::foreign_vertex, wrong_message::count}) {
      for (const int sender : {0, parts - 1}) {
        SCOPED_TRACE(placement_name(devices) + ", error " +
                     std::to_string(static_cast<int>(wrong)) + " of part " +
                     std::to_string(sender));
        const int receiver = (sender + 1) % parts;
        split_bfs_options options;
        options.owner = [parts](std::uint32_t vertex) {
          return static_cast<int>(vertex % static_cast<std::uint32_t>(parts));
        };
        options.wrong = wrong;
        options.wrong_part = sender;
        dyng::test::split_bfs_engine engine(group, options);
        const auto run = [&] { engine.update(64, arcs_of(c.states[0])); };
        group.reset_reports();
        const auto start = std::chrono::steady_clock::now();
        EXPECT_THAT(run, ::testing::ThrowsMessage<dyng::internal_error>(::testing::HasSubstr(
                             "part " + std::to_string(receiver) +
                             " got a message that is wrong from part " + std::to_string(sender))));
        const std::chrono::duration<double> seconds = std::chrono::steady_clock::now() - start;
        EXPECT_LT(seconds.count(), 5.0) << "a part waits 7 s before it gives up";
        std::vector<part_outcome> expected(devices.size(), part_outcome::stopped);
        expected[static_cast<std::size_t>(receiver)] = part_outcome::bad_entry;
        EXPECT_EQ(engine.outcomes(), expected);
        EXPECT_THAT(group.violations(), ::testing::IsEmpty()) << "a wrong count or id was used";
        EXPECT_THROW(run(), dyng::internal_error) << "the words are of no use any more";
      }
    }
    (void)expect_run_is_right(c, group);
  }
}

TEST(SplitBfsCasesOnOneCard, AWrongMessageIsFoundAndStopsAllParts) {
  DYNG_NEED_CARDS(1);
  expect_a_wrong_message_stops_all(one_card_placements());
}

TEST(SplitBfsCasesOnTwoCards, AWrongMessageIsFoundAndStopsAllParts) {
  DYNG_NEED_CARDS(2);
  expect_a_wrong_message_stops_all(two_card_placements());
}

/// Without one part all others must end with an error soon, and the parts can run again.
void expect_a_missing_part_is_an_error(const std::vector<std::vector<int>>& placements) {
  const chain c = random_chain(1329);
  const std::vector<std::uint64_t> arcs = arcs_of(c.states[0]);
  for (const std::vector<int>& devices : placements) {
    SCOPED_TRACE(placement_name(devices));
    const int parts = static_cast<int>(devices.size());
    part_group group(dyng::resources::cuda(), devices, options_of(part_poison::pattern, true));
    for (const int absent : {0, parts - 1}) {
      SCOPED_TRACE("without part " + std::to_string(absent));
      split_bfs_options options;
      options.wait_limit = 100'000'000;  // about 0.06 s
      options.absent_part = absent;
      dyng::test::split_bfs_engine engine(group, options);
      const auto start = std::chrono::steady_clock::now();
      const auto run = [&] { engine.update(static_cast<std::uint32_t>(c.states[0].n), arcs); };
      EXPECT_THAT(run, ::testing::ThrowsMessage<dyng::internal_error>(::testing::HasSubstr(
                           "part " + std::to_string(absent) + " did not run to its end")));
      const std::chrono::duration<double> seconds = std::chrono::steady_clock::now() - start;
      EXPECT_LT(seconds.count(), 5.0) << "the limit without an option is 7 s";
      ASSERT_EQ(engine.outcomes().size(), devices.size());
      int timed_out = 0;
      for (int part = 0; part < parts; ++part) {
        const part_outcome outcome = engine.outcomes()[static_cast<std::size_t>(part)];
        if (part == absent) {
          EXPECT_EQ(outcome, part_outcome::not_run);
        } else {
          EXPECT_THAT(outcome, ::testing::AnyOf(part_outcome::timed_out, part_outcome::stopped))
              << "part " << part;
          timed_out += outcome == part_outcome::timed_out ? 1 : 0;
        }
      }
      EXPECT_GE(timed_out, 1);
      EXPECT_THROW(run(), dyng::internal_error) << "the words are of no use any more";
      // The same group, and then another one.
      (void)expect_run_is_right(c, group);
    }
    (void)expect_run_is_right(c, devices, options_of(part_poison::zero, false));
  }
}

TEST(SplitBfsCasesOnOneCard, AMissingPartIsAnErrorOnAllOthers) {
  DYNG_NEED_CARDS(1);
  expect_a_missing_part_is_an_error({{0, 0}, {0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0}});
}

TEST(SplitBfsCasesOnTwoCards, AMissingPartIsAnErrorOnAllOthers) {
  DYNG_NEED_CARDS(2);
  expect_a_missing_part_is_an_error(two_card_placements());
}

}  // namespace
