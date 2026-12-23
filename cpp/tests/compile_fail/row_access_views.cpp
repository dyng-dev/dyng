// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file row_access_views.cpp
 * @brief Compile-failure tests of util/row_access.cuh: a question that the rows of a pass cannot
 *        answer must stop at a static_assert, because its answer would be a wrong graph and not an
 *        error. Compiled with -fsyntax-only and one of the defines below (cpp/tests/CMakeLists.txt
 *        checks the message); without a define it compiles.
 *
 *   DYNG_CF_NEW_IN_DELETION    G_{t+1} in a deletion pass, whose rows lack the inserted edges
 *   DYNG_CF_OLD_IN_INSERTION   G_t in an insertion pass, whose rows lack the deleted edges
 *   DYNG_CF_FIND_OLD           the same through row_find()
 *   DYNG_CF_KEPT_WITHOUT_MARKS the kept graph of compact_rows, which has no marks
 *   DYNG_CF_FIND_KEPT          the same through row_find()
 *   DYNG_CF_MARKED             the mark of an entry of compact_rows
 */
#include "util/row_access.cuh"

#include <cstdint>

namespace detail = ::dyng::detail;
using detail::row_pass;
using detail::row_view;
using compact = detail::compact_rows<std::int32_t, std::int64_t>;
using marked = detail::marked_compact_rows<std::int32_t, std::int64_t>;

bool ask(const compact& plain, const marked& rows) {
  std::int64_t e = 0;
  bool sees = rows.visible<row_pass::deletion, row_view::old_graph>(0, e);
  sees = sees && rows.visible<row_pass::deletion, row_view::kept_graph>(0, e);
  sees = sees && rows.visible<row_pass::insertion, row_view::kept_graph>(0, e);
  sees = sees && rows.visible<row_pass::insertion, row_view::new_graph>(0, e);
  sees = sees && plain.visible<row_pass::deletion, row_view::old_graph>(0, e);
  sees = sees && plain.visible<row_pass::insertion, row_view::new_graph>(0, e);
  sees = sees && detail::row_find<row_pass::insertion, row_view::all>(plain, 0, 1, e);
  sees = sees && rows.marked(e);
#if defined(DYNG_CF_NEW_IN_DELETION)
  sees = sees && rows.visible<row_pass::deletion, row_view::new_graph>(0, e);
#elif defined(DYNG_CF_OLD_IN_INSERTION)
  sees = sees && rows.visible<row_pass::insertion, row_view::old_graph>(0, e);
#elif defined(DYNG_CF_FIND_OLD)
  sees = sees && detail::row_find<row_pass::insertion, row_view::old_graph>(rows, 0, 1, e);
#elif defined(DYNG_CF_KEPT_WITHOUT_MARKS)
  sees = sees && plain.visible<row_pass::insertion, row_view::kept_graph>(0, e);
#elif defined(DYNG_CF_FIND_KEPT)
  sees = sees && detail::row_find<row_pass::deletion, row_view::kept_graph>(plain, 0, 1, e);
#elif defined(DYNG_CF_MARKED)
  sees = sees && plain.marked(e);
#endif
  return sees;
}
