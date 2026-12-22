// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file row_access_model.hpp
 * @brief The host model of the row accessor's tests (util/row_access.cuh): random sorted rows, the
 *        arrays of each rows type that hold them, one functor per question to the accessor, and the
 *        comparison of its answers with the model. row_access_test.cpp runs the checks at the end
 *        of this file on the host, row_access_cuda_test.cu on the device.
 *
 * The model knows two graphs, not a mark: a batch deletes or inserts some entries, and what a reader
 * must see follows from which of the two graphs an entry is in (model_sees()). The answers come from
 * std::lower_bound over the model's rows and never from the header under test.
 */
#pragma once

#include "operators/execution.hpp"
#include "support/test_seeds.hpp"
#include "util/row_access.cuh"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace dyng::test {

using detail::row_pass;
using detail::row_view;

// ------------------------------------------------------------------------------------------------
// The model
// ------------------------------------------------------------------------------------------------

/// Which entries the batch of a model changes.
enum class marking { none, some, all };

/// One entry of a model row.
struct model_entry {
  std::int64_t id = 0;   ///< the neighbour
  bool changed = false;  ///< the batch deletes it (deletion pass) or inserted it (insertion pass)
};

/// Rows sorted by id, on the host.
using model_rows = std::vector<std::vector<model_entry>>;

/// The largest id of a graph with 32-bit vertex ids: 2^31 - 1 vertices have the ids 0 to 2^31 - 2.
inline constexpr std::int64_t largest_id = 0x7ffffffe;

/**
 * @brief Whether an entry is in the graph a reader asks for.
 *
 * A deletion pass holds the graph before the batch: every entry is in it, and the changed ones are
 * not in the graph after it. An insertion pass holds the graph after the batch: every entry is in
 * it, and the changed ones were not in the graph before it.
 */
inline bool model_sees(row_pass pass, row_view view, bool changed) {
  const bool in_old = pass == row_pass::deletion || !changed;
  const bool in_new = pass == row_pass::insertion || !changed;
  if (view == row_view::old_graph) {
    return in_old;
  }
  if (view == row_view::new_graph) {
    return in_new;
  }
  return in_old || in_new;
}

/**
 * @brief Random rows: empty ones (the first and the last among them), the lengths 1, 2, 127, 128
 *        and 129, random lengths up to 300; dense and sparse ids, 0 and `largest_id` among them.
 * @param[in] seed    The seed.
 * @param[in] changes Which entries the batch changes.
 * @param[in] wide    Also ids past 2^32 (64-bit ids only).
 */
inline model_rows random_model(std::uint64_t seed, marking changes, bool wide) {
  std::mt19937_64 rng(seed);
  const auto below = [&rng](std::int64_t n) {
    return static_cast<std::int64_t>(rng() % static_cast<std::uint64_t>(n));
  };
  std::vector<std::int64_t> lengths{1, 1, 2, 3, 127, 128, 129, 127, 128, 129, 0, 0, 255, 256, 257};
  for (int i = 0; i < 12; ++i) {
    lengths.push_back(below(301));
  }
  std::shuffle(lengths.begin(), lengths.end(), rng);
  lengths.insert(lengths.begin(), 0);
  lengths.push_back(0);
  model_rows rows;
  int single = 0;
  for (std::size_t r = 0; r < lengths.size(); ++r) {
    const std::int64_t length = lengths[r];
    std::set<std::int64_t> ids;
    if (length == 1) {
      ids.insert(single++ == 0 ? 0 : largest_id);  // the two rows of one entry
    } else if (length > 1 && r % 2 == 0) {
      ids.insert(0);
      ids.insert(largest_id);
    }
    // Every third row is dense (a target next to an id is often an id too), the others sparse.
    const std::int64_t limit = r % 3 == 0 ? 2 * length + 2
                               : wide     ? std::int64_t{1} << 40
                                          : largest_id + 1;
    while (static_cast<std::int64_t>(ids.size()) < length) {
      ids.insert(below(limit));
    }
    std::vector<model_entry> row;
    for (const std::int64_t id : ids) {
      row.push_back({id, changes == marking::all || (changes == marking::some && below(3) == 0)});
    }
    rows.push_back(std::move(row));
  }
  return rows;
}

/// The number of entries of a model.
inline std::int64_t num_entries(const model_rows& rows) {
  std::int64_t n = 0;
  for (const auto& row : rows) {
    n += static_cast<std::int64_t>(row.size());
  }
  return n;
}

// ------------------------------------------------------------------------------------------------
// Another storage: rows with gaps that keep the mark in the entry
// ------------------------------------------------------------------------------------------------

/**
 * @brief A rows type of the tests only: a begin and a length per row, gaps between the rows, rows in
 *        any order, the mark in bit 31 of the entry. It has the members of a rows type and nothing
 *        else, so the searches must work on it as on compact_rows.
 * @tparam position_t Position type.
 */
template <typename position_t>
struct packed_rows {
  using id_type = std::uint32_t;     ///< neighbour ids, below 2^31
  using position_type = position_t;  ///< entry positions

  const position_t* begins = nullptr;          ///< per row its first entry
  const std::uint32_t* lengths = nullptr;      ///< per row the number of entries
  const detail::row_entry* entries = nullptr;  ///< ids and marks

  DYNG_ROW_FN detail::row_range<position_t> row(std::uint32_t v) const {
    const position_t begin = detail::row_load(begins + v);
    return {begin, static_cast<position_t>(begin + detail::row_load(lengths + v))};
  }
  DYNG_ROW_FN std::uint32_t id(position_t e) const {
    return detail::row_id(detail::row_load(entries + e));
  }
  DYNG_ROW_FN bool marked(position_t e) const {
    return detail::row_marked(detail::row_load(entries + e));
  }
  template <row_pass pass, row_view view>
  DYNG_ROW_FN bool visible(std::uint32_t /*row*/, position_t e) const {
    return detail::row_mark_visible<pass, view>(marked(e));
  }
};

// ------------------------------------------------------------------------------------------------
// The arrays of a rows type
// ------------------------------------------------------------------------------------------------

/**
 * @brief The host arrays that hold a model for one rows type.
 *
 * `begins[v]` is where the model's row v must start. `rows(place)` gives the rows type over the
 * arrays; `place(vector)` returns the pointer to read a vector through (its own data on the host, a
 * copy on the device).
 */
template <typename rows_t>
struct row_arrays;

/// Offsets and neighbours of a compact CSR.
template <typename id_t, typename offset_t>
struct compact_arrays {
  std::vector<offset_t> offsets{0};
  std::vector<id_t> neighbors;
  std::vector<std::int64_t> begins;

  explicit compact_arrays(const model_rows& model) {
    for (const auto& row : model) {
      begins.push_back(static_cast<std::int64_t>(neighbors.size()));
      for (const model_entry& entry : row) {
        neighbors.push_back(static_cast<id_t>(entry.id));
      }
      offsets.push_back(static_cast<offset_t>(neighbors.size()));
    }
  }
};

template <typename id_t, typename offset_t>
struct row_arrays<detail::compact_rows<id_t, offset_t>> : compact_arrays<id_t, offset_t> {
  /// This type has no marks: only a model without changes fits.
  static constexpr bool has_marks = false;

  row_arrays(const model_rows& model, std::uint64_t /*seed*/)
      : compact_arrays<id_t, offset_t>(model) {}

  template <typename place_t>
  detail::compact_rows<id_t, offset_t> rows(place_t&& place) const {
    return {place(this->offsets), place(this->neighbors)};
  }
};

template <typename id_t, typename offset_t>
struct row_arrays<detail::marked_compact_rows<id_t, offset_t>> : compact_arrays<id_t, offset_t> {
  static constexpr bool has_marks = true;
  std::vector<std::int32_t> change_ids;  ///< 0 and the largest change id among them

  row_arrays(const model_rows& model, std::uint64_t seed) : compact_arrays<id_t, offset_t>(model) {
    std::mt19937_64 rng(seed);
    for (const auto& row : model) {
      for (const model_entry& entry : row) {
        const std::uint64_t draw = rng() % 4;
        const std::int32_t change = draw == 0   ? 0
                                    : draw == 1 ? detail::row_no_change_id - 1
                                                : static_cast<std::int32_t>(rng() % 100000);
        change_ids.push_back(entry.changed ? change : detail::row_no_change_id);
      }
    }
  }

  template <typename place_t>
  detail::marked_compact_rows<id_t, offset_t> rows(place_t&& place) const {
    return {place(this->offsets), place(this->neighbors), place(change_ids)};
  }
};

template <typename position_t>
struct row_arrays<packed_rows<position_t>> {
  static constexpr bool has_marks = true;
  std::vector<position_t> starts;
  std::vector<std::uint32_t> lengths;
  std::vector<detail::row_entry> entries;
  std::vector<std::int64_t> begins;

  row_arrays(const model_rows& model, std::uint64_t seed)
      : starts(model.size()), lengths(model.size()), begins(model.size()) {
    std::mt19937_64 rng(seed);
    // A gap holds what is left of removed entries: a reader that leaves its row finds an id that
    // is not in it, with a mark or without one.
    const auto gap = [&] {
      for (std::uint64_t i = 1 + rng() % 5; i > 0; --i) {
        entries.push_back(rng() % 2 == 0 ? 0x7fffffffU : 0xffffffffU);
      }
    };
    std::vector<std::size_t> order(model.size());
    for (std::size_t v = 0; v < order.size(); ++v) {
      order[v] = v;
    }
    std::shuffle(order.begin(), order.end(), rng);
    gap();
    for (const std::size_t v : order) {
      begins[v] = static_cast<std::int64_t>(entries.size());
      starts[v] = static_cast<position_t>(entries.size());
      lengths[v] = static_cast<std::uint32_t>(model[v].size());
      for (const model_entry& entry : model[v]) {
        // Written out here, so that the header's own packing is tested against it.
        entries.push_back(static_cast<std::uint32_t>(entry.id) | (entry.changed ? 1U << 31 : 0U));
      }
      gap();
    }
  }

  template <typename place_t>
  packed_rows<position_t> rows(place_t&& place) const {
    return {place(starts), place(lengths), place(entries)};
  }
};

// ------------------------------------------------------------------------------------------------
// The questions to the accessor, for any executor of operators/execution.hpp
// ------------------------------------------------------------------------------------------------

/// A row and an entry of it, or a row and an id searched in it.
struct row_question {
  std::int64_t row = 0;
  std::int64_t what = 0;
};

/// What row(v) says.
struct row_answer {
  std::int64_t begin = 0;
  std::int64_t end = 0;
  std::int64_t length = 0;
};

/// What id(), marked() and visible() say about an entry.
struct entry_answer {
  std::int64_t id = 0;
  std::uint32_t marked = 0;
  std::uint32_t visible = 0;  ///< bit 3 * pass + view
};

/// What the two searches say about an id.
struct search_answer {
  std::int64_t lower_bound = 0;
  std::uint32_t found = 0;          ///< bit 3 * pass + view
  std::int64_t positions[6] = {0};  ///< row_find()'s position, per pass and view
};

/// The bit of a pass and view pair.
DYNG_ROW_FN constexpr int pair_bit(row_pass pass, row_view view) {
  return 3 * static_cast<int>(pass) + static_cast<int>(view);
}

/// Asks row(v) for every row v.
template <typename rows_t>
struct ask_rows {
  rows_t rows;
  row_answer* out;

  DYNG_HD void operator()(std::int64_t i) const {
    const auto range = rows.row(static_cast<typename rows_t::id_type>(i));
    out[i] = {static_cast<std::int64_t>(range.begin), static_cast<std::int64_t>(range.end),
              static_cast<std::int64_t>(range.length())};
  }
};

/// Asks for the id, the mark and the six visibilities of an entry.
template <typename rows_t>
struct ask_entries {
  rows_t rows;
  const row_question* questions;
  entry_answer* out;

  template <row_pass pass, row_view view>
  DYNG_HD std::uint32_t bit(typename rows_t::id_type v, typename rows_t::position_type e) const {
    return rows.template visible<pass, view>(v, e) ? 1U << pair_bit(pass, view) : 0U;
  }

  DYNG_HD void operator()(std::int64_t i) const {
    const auto v = static_cast<typename rows_t::id_type>(questions[i].row);
    const auto e = static_cast<typename rows_t::position_type>(questions[i].what);
    entry_answer answer;
    answer.id = static_cast<std::int64_t>(rows.id(e));
    answer.marked = rows.marked(e) ? 1U : 0U;
    answer.visible = bit<row_pass::deletion, row_view::old_graph>(v, e) |
                     bit<row_pass::deletion, row_view::new_graph>(v, e) |
                     bit<row_pass::deletion, row_view::all>(v, e) |
                     bit<row_pass::insertion, row_view::old_graph>(v, e) |
                     bit<row_pass::insertion, row_view::new_graph>(v, e) |
                     bit<row_pass::insertion, row_view::all>(v, e);
    out[i] = answer;
  }
};

/// Searches an id in a row: row_lower_bound() and the six row_find().
template <typename rows_t>
struct ask_searches {
  rows_t rows;
  const row_question* questions;
  search_answer* out;

  template <row_pass pass, row_view view>
  DYNG_HD void find(typename rows_t::id_type v, typename rows_t::id_type target,
                    search_answer& answer) const {
    typename rows_t::position_type e = 0;
    if (detail::row_find<pass, view>(rows, v, target, e)) {
      answer.found |= 1U << pair_bit(pass, view);
    }
    answer.positions[pair_bit(pass, view)] = static_cast<std::int64_t>(e);
  }

  DYNG_HD void operator()(std::int64_t i) const {
    const auto v = static_cast<typename rows_t::id_type>(questions[i].row);
    const auto target = static_cast<typename rows_t::id_type>(questions[i].what);
    search_answer answer;
    answer.lower_bound =
        static_cast<std::int64_t>(detail::row_lower_bound(rows, rows.row(v), target));
    find<row_pass::deletion, row_view::old_graph>(v, target, answer);
    find<row_pass::deletion, row_view::new_graph>(v, target, answer);
    find<row_pass::deletion, row_view::all>(v, target, answer);
    find<row_pass::insertion, row_view::old_graph>(v, target, answer);
    find<row_pass::insertion, row_view::new_graph>(v, target, answer);
    find<row_pass::insertion, row_view::all>(v, target, answer);
    out[i] = answer;
  }
};

/// Every entry of the rows, by its position in the arrays.
inline std::vector<row_question> every_entry(const model_rows& model,
                                             const std::vector<std::int64_t>& begins) {
  std::vector<row_question> out;
  for (std::size_t v = 0; v < model.size(); ++v) {
    for (std::size_t j = 0; j < model[v].size(); ++j) {
      out.push_back({static_cast<std::int64_t>(v), begins[v] + static_cast<std::int64_t>(j)});
    }
  }
  return out;
}

/// The searches: in every row each of its ids, the ids next to it, the smallest and the largest id,
/// and (which no entry holds) 2^31 - 1.
inline std::vector<row_question> every_search(const model_rows& model) {
  std::vector<row_question> out;
  for (std::size_t v = 0; v < model.size(); ++v) {
    std::set<std::int64_t> targets{0, 1, largest_id - 1, largest_id, largest_id + 1};
    for (const model_entry& entry : model[v]) {
      targets.insert({std::max<std::int64_t>(entry.id - 1, 0), entry.id, entry.id + 1});
    }
    for (const std::int64_t target : targets) {
      out.push_back({static_cast<std::int64_t>(v), target});
    }
  }
  return out;
}

// ------------------------------------------------------------------------------------------------
// The comparison: the first difference in words, empty if there is none
// ------------------------------------------------------------------------------------------------

/// The names of the six pairs, by pair_bit().
inline const char* pair_name(int bit) {
  static const char* const names[] = {"<deletion, old_graph>",  "<deletion, new_graph>",
                                      "<deletion, all>",        "<insertion, old_graph>",
                                      "<insertion, new_graph>", "<insertion, all>"};
  return names[bit];
}

/// Whether the model sees an entry, for the pair of a bit.
inline bool model_sees(int bit, bool changed) {
  return model_sees(static_cast<row_pass>(bit / 3), static_cast<row_view>(bit % 3), changed);
}

/// Compares row(v) of every row.
inline std::string rows_difference(const model_rows& model, const std::vector<std::int64_t>& begins,
                                   const std::vector<row_answer>& answers) {
  std::ostringstream out;
  for (std::size_t v = 0; v < model.size(); ++v) {
    const auto length = static_cast<std::int64_t>(model[v].size());
    const row_answer& a = answers[v];
    if (a.begin != begins[v] || a.end != begins[v] + length || a.length != length) {
      out << "row " << v << ": [" << a.begin << ", " << a.end << ") length " << a.length
          << ", the model says [" << begins[v] << ", " << begins[v] + length << ") length "
          << length;
      break;
    }
  }
  return out.str();
}

/// Compares the answers about every entry, in the order of every_entry().
inline std::string entries_difference(const model_rows& model,
                                      const std::vector<entry_answer>& answers) {
  std::ostringstream out;
  std::size_t i = 0;
  for (std::size_t v = 0; v < model.size(); ++v) {
    for (const model_entry& entry : model[v]) {
      const entry_answer& a = answers[i++];
      if (a.id != entry.id || (a.marked != 0) != entry.changed) {
        out << "row " << v << ": id " << a.id << " marked " << a.marked << ", the model says id "
            << entry.id << " marked " << entry.changed;
        return out.str();
      }
      for (int bit = 0; bit < 6; ++bit) {
        const bool sees = ((a.visible >> bit) & 1U) != 0;
        if (sees != model_sees(bit, entry.changed)) {
          out << "row " << v << " id " << entry.id << " changed " << entry.changed << ": visible"
              << pair_name(bit) << " says " << sees;
          return out.str();
        }
      }
    }
  }
  return out.str();
}

/// Compares the answers of the searches.
inline std::string searches_difference(const model_rows& model,
                                       const std::vector<std::int64_t>& begins,
                                       const std::vector<row_question>& questions,
                                       const std::vector<search_answer>& answers) {
  std::ostringstream out;
  for (std::size_t i = 0; i < questions.size(); ++i) {
    const auto v = static_cast<std::size_t>(questions[i].row);
    const std::int64_t target = questions[i].what;
    const std::vector<model_entry>& row = model[v];
    const auto at =
        std::lower_bound(row.begin(), row.end(), target,
                         [](const model_entry& entry, std::int64_t id) { return entry.id < id; });
    const std::int64_t position = begins[v] + (at - row.begin());
    const bool present = at != row.end() && at->id == target;
    const search_answer& a = answers[i];
    if (a.lower_bound != position) {
      out << "row " << v << " target " << target << ": row_lower_bound " << a.lower_bound
          << ", the model says " << position;
      return out.str();
    }
    for (int bit = 0; bit < 6; ++bit) {
      const bool found = ((a.found >> bit) & 1U) != 0;
      const bool expected = present && model_sees(bit, at->changed);
      if (found != expected || a.positions[bit] != position) {
        out << "row " << v << " target " << target << ": row_find" << pair_name(bit) << " says "
            << found << " at " << a.positions[bit] << ", the model says " << expected << " at "
            << position;
        return out.str();
      }
    }
  }
  return out.str();
}

// ------------------------------------------------------------------------------------------------
// Positions that no array of a test can have
// ------------------------------------------------------------------------------------------------

/// Offsets past 2^32: rows of 5, 0, 2^32 + 7 and 3 entries. Only row() may read them, there is no
/// entry behind.
template <typename offset_t>
std::vector<offset_t> offsets_past_32_bits() {
  static_assert(sizeof(offset_t) == 8, "these offsets need 64 bits");
  const std::int64_t base = (std::int64_t{1} << 32) + 11;
  std::vector<offset_t> out;
  for (const std::int64_t step : {std::int64_t{0}, std::int64_t{5}, std::int64_t{5},
                                  (std::int64_t{1} << 32) + 12, (std::int64_t{1} << 32) + 15}) {
    out.push_back(static_cast<offset_t>(base + step));
  }
  return out;
}

/**
 * @brief Rows without memory, for searches at high positions: row v has 1000 entries from
 *        `first + 1000 v` on, entry j has the id 2 j and is marked if j is odd.
 * @tparam position_t Position type.
 */
template <typename position_t>
struct computed_rows {
  using id_type = std::int32_t;
  using position_type = position_t;

  position_t first = 0;  ///< the position of row 0

  static constexpr int row_length = 1000;

  DYNG_ROW_FN detail::row_range<position_t> row(std::int32_t v) const {
    const auto begin = static_cast<position_t>(first + static_cast<position_t>(v) * row_length);
    return {begin, static_cast<position_t>(begin + row_length)};
  }
  DYNG_ROW_FN std::int32_t id(position_t e) const {
    return 2 * static_cast<std::int32_t>((e - first) % row_length);
  }
  DYNG_ROW_FN bool marked(position_t e) const {
    return ((e - first) % row_length) % 2 != 0;
  }
  template <row_pass pass, row_view view>
  DYNG_ROW_FN bool visible(std::int32_t /*row*/, position_t e) const {
    return detail::row_mark_visible<pass, view>(marked(e));
  }
};

/// The model of `num_rows` computed_rows and where each row starts.
template <typename position_t>
model_rows computed_model(int num_rows, position_t first, std::vector<std::int64_t>& begins) {
  model_rows model(static_cast<std::size_t>(num_rows));
  begins.clear();
  for (std::size_t v = 0; v < model.size(); ++v) {
    begins.push_back(static_cast<std::int64_t>(first) +
                     static_cast<std::int64_t>(v) * computed_rows<position_t>::row_length);
    for (int j = 0; j < computed_rows<position_t>::row_length; ++j) {
      model[v].push_back({2 * std::int64_t{j}, j % 2 != 0});
    }
  }
  return model;
}

// ------------------------------------------------------------------------------------------------
// The checks, for the host and for the device
// ------------------------------------------------------------------------------------------------

/// Every rows type: 32 and 64-bit ids and offsets, signed as a graph stores them and unsigned as the
/// device kernels read them.
using rows_under_test = ::testing::Types<detail::compact_rows<std::int32_t, std::int32_t>,
                                         detail::compact_rows<std::int32_t, std::int64_t>,
                                         detail::compact_rows<std::int64_t, std::int32_t>,
                                         detail::compact_rows<std::int64_t, std::int64_t>,
                                         detail::compact_rows<std::uint32_t, std::uint32_t>,
                                         detail::compact_rows<std::uint32_t, std::uint64_t>,
                                         detail::marked_compact_rows<std::int32_t, std::int32_t>,
                                         detail::marked_compact_rows<std::int32_t, std::int64_t>,
                                         detail::marked_compact_rows<std::int64_t, std::int32_t>,
                                         detail::marked_compact_rows<std::int64_t, std::int64_t>,
                                         detail::marked_compact_rows<std::uint32_t, std::uint32_t>,
                                         detail::marked_compact_rows<std::uint32_t, std::uint64_t>,
                                         packed_rows<std::uint32_t>, packed_rows<std::int64_t>,
                                         packed_rows<std::uint64_t>>;

/// The name of a rows type in the test names.
struct rows_type_name {
  template <typename rows_t>
  static std::string GetName(
      int /*index*/) {  // NOLINT(readability-identifier-naming): gtest's name
    using id = typename rows_t::id_type;
    using position = typename rows_t::position_type;
    const auto type = [](bool is_signed, std::size_t bytes) {
      return (is_signed ? "int" : "uint") + std::to_string(8 * bytes);
    };
    const std::string kind = std::is_same_v<rows_t, detail::compact_rows<id, position>> ? "compact"
                             : std::is_same_v<rows_t, detail::marked_compact_rows<id, position>>
                                 ? "marked"
                                 : "packed";
    return kind + "_ids_" + type(std::is_signed_v<id>, sizeof(id)) + "_positions_" +
           type(std::is_signed_v<position>, sizeof(position));
  }
};

/// The host as the place of the arrays and of the work. The device's twin has the same two members.
class host_place {
 public:
  /// The pointer a rows type reads a vector through.
  template <typename value_t>
  const value_t* operator()(const std::vector<value_t>& values) {
    return values.data();
  }

  /// Runs `ask(out)(i)` for i in [0, n), where `out` has room for n answers, and returns them.
  template <typename answer_t, typename ask_t>
  std::vector<answer_t> answers(std::size_t n, ask_t ask) {
    std::vector<answer_t> out(n);
    exec_.for_each(static_cast<std::int64_t>(n), ask(out.data()));
    return out;
  }

 private:
  detail::operators::sequential_exec exec_{resources::sequential()};
};

/// Asks everything about `rows` and compares it with the model.
template <typename rows_t, typename place_t>
void expect_equals_the_model(place_t& place, const rows_t rows, const model_rows& model,
                             const std::vector<std::int64_t>& begins) {
  EXPECT_EQ(rows_difference(
                model, begins,
                place.template answers<row_answer>(
                    model.size(), [&](row_answer* out) { return ask_rows<rows_t>{rows, out}; })),
            "");
  const std::vector<row_question> entries = every_entry(model, begins);
  const row_question* const entry_questions = place(entries);
  EXPECT_EQ(entries_difference(model, place.template answers<entry_answer>(
                                          entries.size(),
                                          [&](entry_answer* out) {
                                            return ask_entries<rows_t>{rows, entry_questions, out};
                                          })),
            "");
  const std::vector<row_question> searches = every_search(model);
  const row_question* const search_questions = place(searches);
  EXPECT_EQ(searches_difference(model, begins, searches,
                                place.template answers<search_answer>(
                                    searches.size(),
                                    [&](search_answer* out) {
                                      return ask_searches<rows_t>{rows, search_questions, out};
                                    })),
            "");
}

/// Random rows of one rows type, with no, some and all entries changed by the batch.
template <typename rows_t, typename place_t>
void expect_random_rows_equal_the_model(place_t& place) {
  using arrays_type = row_arrays<rows_t>;
  for (const std::uint64_t seed : test_seeds(20261222, 3)) {
    for (const marking changes : {marking::none, marking::some, marking::all}) {
      if (changes != marking::none && !arrays_type::has_marks) {
        continue;
      }
      SCOPED_TRACE(seed_trace(seed) + ", changes " + std::to_string(static_cast<int>(changes)));
      const model_rows model = random_model(seed, changes, sizeof(typename rows_t::id_type) == 8);
      const arrays_type arrays(model, seed);
      expect_equals_the_model(place, arrays.rows(place), model, arrays.begins);
    }
  }
}

/// row() with offsets past 2^32, on both compact rows types. There are no entries to read.
template <typename offset_t, typename place_t>
void expect_offsets_past_32_bits(place_t& place) {
  const std::vector<offset_t> offsets = offsets_past_32_bits<offset_t>();
  const offset_t* const placed = place(offsets);
  const auto check = [&](const auto rows) {
    using rows_type = std::decay_t<decltype(rows)>;
    const auto answers = place.template answers<row_answer>(
        offsets.size() - 1, [&](row_answer* out) { return ask_rows<rows_type>{rows, out}; });
    for (std::size_t v = 0; v < answers.size(); ++v) {
      const auto begin = static_cast<std::int64_t>(offsets[v]);
      const auto end = static_cast<std::int64_t>(offsets[v + 1]);
      EXPECT_EQ(answers[v].begin, begin) << "row " << v;
      EXPECT_EQ(answers[v].end, end) << "row " << v;
      EXPECT_EQ(answers[v].length, end - begin) << "row " << v;
    }
  };
  check(detail::compact_rows<std::int32_t, offset_t>{placed, nullptr});
  check(detail::marked_compact_rows<std::int32_t, offset_t>{placed, nullptr, nullptr});
}

/// The searches at positions from `first` on.
template <typename position_t, typename place_t>
void expect_searches_from(place_t& place, position_t first) {
  std::vector<std::int64_t> begins;
  const model_rows model = computed_model<position_t>(3, first, begins);
  expect_equals_the_model(place, computed_rows<position_t>{first}, model, begins);
}

}  // namespace dyng::test
