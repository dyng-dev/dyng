// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file row_access_test.cpp
 * @brief The row accessor of the lean engines (util/row_access.cuh) on the host: random sorted rows
 *        of every rows type against the model of row_access_model.hpp, entry by entry and search by
 *        search; positions past 32 bits; the packed entry; what a mark means in each pass; and set
 *        batches of a graph, with edges that a batch deletes and inserts again, against the graphs
 *        before and after them.
 *
 * The CTests `row_access.mutation.<name>` build this file with one planted error in the header each
 * and pass when a test here fails.
 */
#include "util/row_access.cuh"

#include "graph/device_graph.hpp"
#include "graph/graph_impl.hpp"
#include "util/row_access_model.hpp"

#include <dyng/core/resources.hpp>
#include <dyng/graph/edge_batch.hpp>
#include <dyng/graph/edge_list.hpp>
#include <dyng/graph/graph.hpp>
#include <dyng/graph/graph_properties.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <set>
#include <utility>
#include <vector>

namespace {

namespace detail = dyng::detail;
using detail::row_pass;
using detail::row_view;
using dyng::test::host_place;

template <typename rows_t>
class RowAccess : public ::testing::Test {};
TYPED_TEST_SUITE(RowAccess, dyng::test::rows_under_test, dyng::test::rows_type_name);

TYPED_TEST(RowAccess, RandomRowsEqualTheModel) {
  host_place place;
  dyng::test::expect_random_rows_equal_the_model<TypeParam>(place);
}

TEST(RowPositions, OffsetsPast32Bits) {
  host_place place;
  dyng::test::expect_offsets_past_32_bits<std::int64_t>(place);
  dyng::test::expect_offsets_past_32_bits<std::uint64_t>(place);
}

TEST(RowPositions, SearchesAtHighPositions) {
  host_place place;
  // begin + end does not fit into 32 bits here.
  dyng::test::expect_searches_from<std::uint32_t>(place, 3000000000U);
  dyng::test::expect_searches_from<std::int64_t>(place, (std::int64_t{1} << 40) + 3);
  dyng::test::expect_searches_from<std::uint64_t>(place, (std::uint64_t{1} << 32) - 1500);
}

TEST(RowEntry, HoldsAnIdAndAMark) {
  for (const std::uint32_t id : {0U, 1U, 127U, 0x40000000U, 0x7ffffffeU}) {
    const detail::row_entry plain = detail::make_row_entry(id, false);
    const detail::row_entry marked = detail::make_row_entry(id, true);
    EXPECT_EQ(plain, id) << "an entry without a mark is the id";
    EXPECT_EQ(marked, id + 0x80000000U) << "the mark is bit 31";
    EXPECT_EQ(detail::row_id(plain), id);
    EXPECT_EQ(detail::row_id(marked), id);
    EXPECT_FALSE(detail::row_marked(plain));
    EXPECT_TRUE(detail::row_marked(marked));
  }
  EXPECT_EQ(detail::row_mark_bit, 0x80000000U);
  EXPECT_EQ(detail::row_id_mask, 0x7fffffffU);
}

// The table of the header, written out.
TEST(RowMarks, APassShowsItsGraphAndTheKeptGraph) {
  EXPECT_TRUE((detail::row_view_exists_v<row_pass::deletion, row_view::old_graph>));
  EXPECT_TRUE((detail::row_view_exists_v<row_pass::deletion, row_view::kept_graph>));
  EXPECT_FALSE((detail::row_view_exists_v<row_pass::deletion, row_view::new_graph>));
  EXPECT_TRUE((detail::row_view_exists_v<row_pass::deletion, row_view::all>));
  EXPECT_FALSE((detail::row_view_exists_v<row_pass::insertion, row_view::old_graph>));
  EXPECT_TRUE((detail::row_view_exists_v<row_pass::insertion, row_view::kept_graph>));
  EXPECT_TRUE((detail::row_view_exists_v<row_pass::insertion, row_view::new_graph>));
  EXPECT_TRUE((detail::row_view_exists_v<row_pass::insertion, row_view::all>));
}

TEST(RowMarks, HideAnEntryFromTheKeptGraphOnly) {
  EXPECT_TRUE((detail::row_mark_visible<row_pass::deletion, row_view::old_graph>(true)));
  EXPECT_FALSE((detail::row_mark_visible<row_pass::deletion, row_view::kept_graph>(true)));
  EXPECT_TRUE((detail::row_mark_visible<row_pass::deletion, row_view::all>(true)));
  EXPECT_FALSE((detail::row_mark_visible<row_pass::insertion, row_view::kept_graph>(true)));
  EXPECT_TRUE((detail::row_mark_visible<row_pass::insertion, row_view::new_graph>(true)));
  EXPECT_TRUE((detail::row_mark_visible<row_pass::insertion, row_view::all>(true)));

  EXPECT_TRUE((detail::row_mark_visible<row_pass::deletion, row_view::old_graph>(false)));
  EXPECT_TRUE((detail::row_mark_visible<row_pass::deletion, row_view::kept_graph>(false)));
  EXPECT_TRUE((detail::row_mark_visible<row_pass::deletion, row_view::all>(false)));
  EXPECT_TRUE((detail::row_mark_visible<row_pass::insertion, row_view::kept_graph>(false)));
  EXPECT_TRUE((detail::row_mark_visible<row_pass::insertion, row_view::new_graph>(false)));
  EXPECT_TRUE((detail::row_mark_visible<row_pass::insertion, row_view::all>(false)));
}

TEST(RowMarks, TheIdOfNoChangeIsTheOneOfTheDeviceGraph) {
  static_assert(detail::row_no_change_id == detail::no_change_id,
                "marked_compact_rows reads device_graph::insertion_ids");
  EXPECT_EQ(detail::row_no_change_id, detail::no_change_id);
}

// ------------------------------------------------------------------------------------------------
// Set batches of a graph
// ------------------------------------------------------------------------------------------------

using graph_type = dyng::graph<std::int32_t, std::int64_t, dyng::unweighted>;
using rows_type = detail::marked_compact_rows<std::int32_t, std::int64_t>;

graph_type build(std::int32_t n, const dyng::test::id_pairs& edges) {
  dyng::edge_list<std::int32_t, dyng::unweighted> list;
  list.num_vertices = n;
  for (const auto& [u, v] : edges) {
    list.add_edge(static_cast<std::int32_t>(u), static_cast<std::int32_t>(v));
  }
  return graph_type::from_edges(dyng::resources::sequential(), list.view(),
                                dyng::graph_properties::cycle_enum_compatible());
}

/// The change ids of the entries of a CSR: the position of each edge in a list of changes, as the
/// device apply and its deletion marks write them.
template <typename csr_t>
std::vector<std::int32_t> change_ids(const csr_t& host, const std::vector<std::int32_t>& sources,
                                     const std::vector<std::int32_t>& targets) {
  std::vector<std::int32_t> ids(host.col_ind.size(), detail::row_no_change_id);
  for (std::size_t i = 0; i < sources.size(); ++i) {
    const auto row = static_cast<std::size_t>(sources[i]);
    const auto end = host.col_ind.begin() + static_cast<std::ptrdiff_t>(host.row_ptr[row + 1]);
    const auto at = std::lower_bound(
        host.col_ind.begin() + static_cast<std::ptrdiff_t>(host.row_ptr[row]), end, targets[i]);
    if (at == end || *at != targets[i]) {
      ADD_FAILURE() << "change " << i << " names no entry";
      continue;
    }
    ids[static_cast<std::size_t>(at - host.col_ind.begin())] = static_cast<std::int32_t>(i);
  }
  return ids;
}

/// Applies a batch and compares what the rows show in each pass with the graphs before and after it.
/// Returns how many edges it deleted and inserted again.
std::int64_t expect_passes_show_the_graphs(graph_type& g,
                                           const dyng::test::requested_batch& request) {
  const auto res = dyng::resources::sequential();
  const auto before = g.to_csr(res);
  dyng::edge_batch<std::int32_t, dyng::unweighted> batch;
  for (const auto& [u, v] : request.deletions) {
    batch.delete_edge(static_cast<std::int32_t>(u), static_cast<std::int32_t>(v));
  }
  for (const auto& [u, v] : request.insertions) {
    batch.insert_edge(static_cast<std::int32_t>(u), static_cast<std::int32_t>(v));
  }
  detail::apply_delta<std::int32_t> delta;
  const dyng::apply_summary summary = detail::graph_access::apply(res, g, batch.view(), &delta);
  const auto after = g.to_csr(res);

  const dyng::test::model_batch model =
      dyng::test::normalized(dyng::test::rows_of(before), request);
  const auto deletion = dyng::test::pass_of(model, row_pass::deletion);
  const auto insertion = dyng::test::pass_of(model, row_pass::insertion);
  EXPECT_EQ(insertion.new_graph, dyng::test::rows_of(after)) << "the model misses G_{t+1}";
  EXPECT_EQ(summary.cancelled_pairs, dyng::test::inserted_again(model));

  host_place place;
  const std::vector<std::int32_t> deleted = change_ids(before, delta.delete_src, delta.delete_dst);
  dyng::test::expect_equals_the_model(
      place, rows_type{before.row_ptr.data(), before.col_ind.data(), deleted.data()}, deletion,
      dyng::test::begins_of(deletion.rows));
  const std::vector<std::int32_t> inserted = change_ids(after, delta.insert_src, delta.insert_dst);
  dyng::test::expect_equals_the_model(
      place, rows_type{after.row_ptr.data(), after.col_ind.data(), inserted.data()}, insertion,
      dyng::test::begins_of(insertion.rows));
  return summary.cancelled_pairs;
}

/// The ids of row v that a view shows.
template <row_pass pass, row_view view>
std::vector<std::int32_t> shown(const rows_type& rows, std::int32_t v) {
  std::vector<std::int32_t> ids;
  const auto range = rows.row(v);
  for (std::int64_t e = range.begin; e < range.end; ++e) {
    if (rows.visible<pass, view>(v, e)) {
      ids.push_back(rows.id(e));
    }
  }
  return ids;
}

// One row by hand: 0 -> 1, 0 -> 2, 0 -> 4; the batch deletes 1 and 2 and inserts 1 again and 3.
TEST(RowPasses, AnEdgeDeletedAndInsertedAgainIsInBothGraphsAndNotKept) {
  using ids = std::vector<std::int32_t>;
  constexpr std::int32_t none = detail::row_no_change_id;
  const std::vector<std::int64_t> offsets{0, 3};
  const ids old_ids{1, 2, 4};
  const ids deleted{0, 1, none};
  const rows_type old_rows{offsets.data(), old_ids.data(), deleted.data()};
  EXPECT_EQ((shown<row_pass::deletion, row_view::old_graph>(old_rows, 0)), (ids{1, 2, 4}));
  EXPECT_EQ((shown<row_pass::deletion, row_view::kept_graph>(old_rows, 0)), (ids{4}));

  const ids new_ids{1, 3, 4};
  const ids inserted{0, 1, none};
  const rows_type new_rows{offsets.data(), new_ids.data(), inserted.data()};
  EXPECT_EQ((shown<row_pass::insertion, row_view::new_graph>(new_rows, 0)), (ids{1, 3, 4}));
  EXPECT_EQ((shown<row_pass::insertion, row_view::kept_graph>(new_rows, 0)), (ids{4}));

  std::int64_t e = -1;
  EXPECT_TRUE((detail::row_find<row_pass::deletion, row_view::old_graph>(old_rows, 0, 1, e)));
  EXPECT_FALSE((detail::row_find<row_pass::deletion, row_view::kept_graph>(old_rows, 0, 1, e)));
  EXPECT_TRUE((detail::row_find<row_pass::insertion, row_view::new_graph>(new_rows, 0, 1, e)));
  EXPECT_FALSE((detail::row_find<row_pass::insertion, row_view::kept_graph>(new_rows, 0, 1, e)));
}

TEST(RowPasses, SetBatchesShowTheGraphsBeforeAndAfterThem) {
  std::int64_t again = 0;
  for (const std::uint64_t seed : dyng::test::test_seeds(1222, 20)) {
    SCOPED_TRACE(dyng::test::seed_trace(seed));
    std::mt19937_64 rng(seed);
    std::set<std::pair<std::int64_t, std::int64_t>> edges;
    for (int i = 0; i < 90; ++i) {
      edges.emplace(rng() % 20, rng() % 20);
    }
    graph_type g = build(20, {edges.begin(), edges.end()});
    for (int step = 0; step < 5; ++step) {
      SCOPED_TRACE(step);
      const auto before = dyng::test::rows_of(g.to_csr(dyng::resources::sequential()));
      again += expect_passes_show_the_graphs(g, dyng::test::random_request(before, rng));
    }
  }
  EXPECT_GT(again, 0) << "no batch deleted an edge and inserted it again";
}

TEST(RowPasses, BatchesOfOneKindAndEmptyBatches) {
  // Without insertions the kept graph is G_{t+1}, without deletions it is G_t.
  graph_type g = build(4, {{0, 1}, {0, 2}, {1, 2}, {3, 0}});
  EXPECT_EQ(expect_passes_show_the_graphs(g, {{{0, 1}, {1, 2}}, {}}), 0);
  EXPECT_EQ(expect_passes_show_the_graphs(g, {{}, {{0, 1}, {2, 3}, {4, 5}}}), 0);
  EXPECT_EQ(expect_passes_show_the_graphs(g, {{}, {}}), 0);
  EXPECT_EQ(expect_passes_show_the_graphs(g, {{{0, 1}}, {{0, 1}}}), 1);
}

TEST(RowRange, LengthIsTheNumberOfEntries) {
  EXPECT_EQ((detail::row_range<std::int32_t>{7, 7}.length()), 0);
  EXPECT_EQ((detail::row_range<std::int32_t>{7, 135}.length()), 128);
  EXPECT_EQ((detail::row_range<std::uint32_t>{0, 0xffffffffU}.length()), 0xffffffffU);
  EXPECT_EQ((detail::row_range<std::int64_t>{3, (std::int64_t{1} << 40) + 3}.length()),
            std::int64_t{1} << 40);
}

}  // namespace
