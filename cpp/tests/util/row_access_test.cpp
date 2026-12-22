// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file row_access_test.cpp
 * @brief The row accessor of the lean engines (util/row_access.cuh) on the host: random sorted rows
 *        of every rows type against the model of row_access_model.hpp, entry by entry and search by
 *        search; positions past 32 bits; the packed entry; what a mark means in each pass.
 *
 * The CTests `row_access.mutation.<name>` build this file with one planted error in the header each
 * and pass when a test here fails.
 */
#include "util/row_access.cuh"

#include "graph/device_graph.hpp"
#include "util/row_access_model.hpp"

#include <gtest/gtest.h>

#include <cstdint>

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
TEST(RowMarks, HideAnEntryFromOneGraphOnly) {
  EXPECT_TRUE((detail::row_mark_visible<row_pass::deletion, row_view::old_graph>(true)));
  EXPECT_FALSE((detail::row_mark_visible<row_pass::deletion, row_view::new_graph>(true)));
  EXPECT_TRUE((detail::row_mark_visible<row_pass::deletion, row_view::all>(true)));
  EXPECT_FALSE((detail::row_mark_visible<row_pass::insertion, row_view::old_graph>(true)));
  EXPECT_TRUE((detail::row_mark_visible<row_pass::insertion, row_view::new_graph>(true)));
  EXPECT_TRUE((detail::row_mark_visible<row_pass::insertion, row_view::all>(true)));

  EXPECT_TRUE((detail::row_mark_visible<row_pass::deletion, row_view::old_graph>(false)));
  EXPECT_TRUE((detail::row_mark_visible<row_pass::deletion, row_view::new_graph>(false)));
  EXPECT_TRUE((detail::row_mark_visible<row_pass::deletion, row_view::all>(false)));
  EXPECT_TRUE((detail::row_mark_visible<row_pass::insertion, row_view::old_graph>(false)));
  EXPECT_TRUE((detail::row_mark_visible<row_pass::insertion, row_view::new_graph>(false)));
  EXPECT_TRUE((detail::row_mark_visible<row_pass::insertion, row_view::all>(false)));
}

TEST(RowMarks, TheIdOfNoChangeIsTheOneOfTheDeviceGraph) {
  static_assert(detail::row_no_change_id == detail::no_change_id,
                "marked_compact_rows reads device_graph::insertion_ids");
  EXPECT_EQ(detail::row_no_change_id, detail::no_change_id);
}

TEST(RowRange, LengthIsTheNumberOfEntries) {
  EXPECT_EQ((detail::row_range<std::int32_t>{7, 7}.length()), 0);
  EXPECT_EQ((detail::row_range<std::int32_t>{7, 135}.length()), 128);
  EXPECT_EQ((detail::row_range<std::uint32_t>{0, 0xffffffffU}.length()), 0xffffffffU);
  EXPECT_EQ((detail::row_range<std::int64_t>{3, (std::int64_t{1} << 40) + 3}.length()),
            std::int64_t{1} << 40);
}

}  // namespace
