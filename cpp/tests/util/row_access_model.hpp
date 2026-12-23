// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file row_access_model.hpp
 * @brief The host model of the row accessor's tests (util/row_access.cuh): random sorted rows, the
 *        arrays of each rows type that hold them, one functor per question to the accessor, and the
 *        comparison of its answers with the model. row_access_test.cpp runs the checks at the end
 *        of this file on the host, row_access_cuda_test.cu on the device.
 *
 * The model knows graphs, not marks: G_t, a batch that deletes and inserts edges, and from these two
 * by plain set operations G_{t+1} and the kept graph between them (pass_of()). What a view shows of a
 * row must be the row of the graph that the view names, no entry more and none less. A batch of the
 * model changes both lists, and some of its edges are deleted and inserted again. The expected
 * answers never come from the header under test.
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
#include <utility>
#include <vector>

namespace dyng::test {

using detail::row_pass;
using detail::row_view;

// ------------------------------------------------------------------------------------------------
// The model
// ------------------------------------------------------------------------------------------------

/// Which entries of the rows of a pass its marks name.
enum class marking { none, some, all };

/// One entry of a model row.
struct model_entry {
  std::int64_t id = 0;   ///< the neighbour
  bool changed = false;  ///< the batch deletes it (deletion pass) or inserted it (insertion pass)
};

/// Rows sorted by id, on the host.
using model_rows = std::vector<std::vector<model_entry>>;

/// The neighbour ids of each row of a graph, or the changes of each row, sorted.
using id_rows = std::vector<std::vector<std::int64_t>>;

/// The largest id of a graph with 32-bit vertex ids: 2^31 - 1 vertices have the ids 0 to 2^31 - 2.
inline constexpr std::int64_t largest_id = 0x7ffffffe;

/// Whether a sorted row has an id.
inline bool has_id(const std::vector<std::int64_t>& row, std::int64_t id) {
  return std::binary_search(row.begin(), row.end(), id);
}

/**
 * @brief A graph and a normalized batch: per row the deletions, all in G_t, and the insertions, each
 *        absent from G_t or deleted by the batch too. The batch may name more rows than G_t has.
 */
struct model_batch {
  id_rows before;      ///< G_t
  id_rows deletions;   ///< per row, as many rows as `insertions`
  id_rows insertions;  ///< per row, at least as many rows as `before`
};

/// The rows of one pass of an update, and the graphs that a reader may ask for.
struct model_pass {
  row_pass pass = row_pass::deletion;  ///< which graph the rows hold
  model_rows rows;     ///< the rows of that graph and what a mark says of each entry
  id_rows old_graph;   ///< G_t
  id_rows kept_graph;  ///< G_t without the deletions
  id_rows new_graph;   ///< G_{t+1}: the kept graph and the insertions

  /// The ids that a view must show of row v.
  [[nodiscard]] std::vector<std::int64_t> seen(row_view view, std::size_t v) const {
    switch (view) {
      case row_view::old_graph:
        return old_graph[v];
      case row_view::kept_graph:
        return kept_graph[v];
      case row_view::new_graph:
        return new_graph[v];
      case row_view::all:
        break;
    }
    std::vector<std::int64_t> ids;
    for (const model_entry& entry : rows[v]) {
      ids.push_back(entry.id);
    }
    return ids;
  }

  /// Whether a view must show an id in row v.
  [[nodiscard]] bool sees(row_view view, std::size_t v, std::int64_t id) const {
    switch (view) {
      case row_view::old_graph:
        return has_id(old_graph[v], id);
      case row_view::kept_graph:
        return has_id(kept_graph[v], id);
      case row_view::new_graph:
        return has_id(new_graph[v], id);
      case row_view::all:
        break;
    }
    return std::any_of(rows[v].begin(), rows[v].end(),
                       [id](const model_entry& entry) { return entry.id == id; });
  }
};

/// The rows that a pass of the update holds: G_t for the deletions, G_{t+1} for the insertions.
inline model_pass pass_of(const model_batch& batch, row_pass pass) {
  model_pass out;
  out.pass = pass;
  out.old_graph = batch.before;
  out.old_graph.resize(batch.insertions.size());
  for (std::size_t v = 0; v < out.old_graph.size(); ++v) {
    std::vector<std::int64_t> kept;
    for (const std::int64_t id : out.old_graph[v]) {
      if (!has_id(batch.deletions[v], id)) {
        kept.push_back(id);
      }
    }
    std::set<std::int64_t> after(kept.begin(), kept.end());
    after.insert(batch.insertions[v].begin(), batch.insertions[v].end());
    out.kept_graph.push_back(std::move(kept));
    out.new_graph.emplace_back(after.begin(), after.end());
  }
  const bool deletes = pass == row_pass::deletion;
  const id_rows& held = deletes ? out.old_graph : out.new_graph;
  const id_rows& changes = deletes ? batch.deletions : batch.insertions;
  for (std::size_t v = 0; v < (deletes ? batch.before.size() : held.size()); ++v) {
    std::vector<model_entry> row;
    for (const std::int64_t id : held[v]) {
      row.push_back({id, has_id(changes[v], id)});
    }
    out.rows.push_back(std::move(row));
  }
  return out;
}

/**
 * @brief A batch whose pass `pass` holds the rows `held` and marks their changed entries.
 *
 * The other list of the batch is made up: some of the changed entries again (the batch deletes and
 * inserts these edges), and ids that `held` does not have.
 */
inline model_batch batch_around(const model_rows& held, row_pass pass, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  model_batch batch;
  for (const auto& row : held) {
    std::set<std::int64_t> ids;
    std::set<std::int64_t> kept;
    std::vector<std::int64_t> marked;
    std::set<std::int64_t> others;
    for (const model_entry& entry : row) {
      ids.insert(entry.id);
      if (!entry.changed) {
        kept.insert(entry.id);
        continue;
      }
      marked.push_back(entry.id);
      if (rng() % 3 == 0) {
        others.insert(entry.id);
      }
    }
    for (std::uint64_t i = rng() % 5; i > 0; --i) {
      // Next to an id of the row, so that it lands between the entries.
      const std::int64_t near =
          row.empty() ? static_cast<std::int64_t>(rng() % 100) : row[rng() % row.size()].id + 1;
      if (near <= largest_id && ids.count(near) == 0) {
        others.insert(near);
      }
    }
    std::vector<std::int64_t> other(others.begin(), others.end());
    if (pass == row_pass::deletion) {
      batch.before.emplace_back(ids.begin(), ids.end());
      batch.deletions.push_back(std::move(marked));
      batch.insertions.push_back(std::move(other));
    } else {
      kept.insert(others.begin(), others.end());
      batch.before.emplace_back(kept.begin(), kept.end());
      batch.deletions.push_back(std::move(other));
      batch.insertions.push_back(std::move(marked));
    }
  }
  return batch;
}

/**
 * @brief Random rows: empty ones (the first and the last among them), the lengths 1, 2, 127, 128
 *        and 129, random lengths up to 300; dense and sparse ids, 0 and `largest_id` among them.
 * @param[in] seed    The seed.
 * @param[in] changes Which entries the marks name.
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
  static constexpr bool has_marks = true;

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
  row_arrays(const model_rows& model, std::uint64_t /*seed*/)
      : compact_arrays<id_t, offset_t>(model) {}

  template <typename place_t>
  detail::compact_rows<id_t, offset_t> rows(place_t&& place) const {
    return {place(this->offsets), place(this->neighbors)};
  }
};

template <typename id_t, typename offset_t>
struct row_arrays<detail::marked_compact_rows<id_t, offset_t>> : compact_arrays<id_t, offset_t> {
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
  std::uint32_t visible = 0;  ///< bit `view`
};

/// What the two searches say about an id.
struct search_answer {
  std::int64_t lower_bound = 0;
  std::uint32_t found = 0;          ///< bit `view`
  std::int64_t positions[4] = {0};  ///< row_find()'s position, per view
};

/// The views, in the order of their bits.
inline constexpr row_view every_view[] = {row_view::old_graph, row_view::kept_graph,
                                          row_view::new_graph, row_view::all};

/// Whether the tests ask rows of this type for a view in a pass: the graph that the pass holds, all
/// of it, and the kept graph if the rows have marks. The other questions must not compile
/// (compile_fail/row_access_views.cpp).
template <typename rows_t>
constexpr bool is_asked(row_pass pass, row_view view) {
  return view == row_view::all || (view == row_view::kept_graph && rows_t::has_marks) ||
         (view == row_view::old_graph && pass == row_pass::deletion) ||
         (view == row_view::new_graph && pass == row_pass::insertion);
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

/// Asks for the id, the mark and the visibilities of an entry.
template <typename rows_t, row_pass pass>
struct ask_entries {
  rows_t rows;
  const row_question* questions;
  entry_answer* out;

  template <row_view view>
  DYNG_HD std::uint32_t bit(typename rows_t::id_type v, typename rows_t::position_type e) const {
    bool sees = false;
    if constexpr (is_asked<rows_t>(pass, view)) {
      sees = rows.template visible<pass, view>(v, e);
    }
    return sees ? 1U << static_cast<int>(view) : 0U;
  }

  DYNG_HD void operator()(std::int64_t i) const {
    const auto v = static_cast<typename rows_t::id_type>(questions[i].row);
    const auto e = static_cast<typename rows_t::position_type>(questions[i].what);
    entry_answer answer;
    answer.id = static_cast<std::int64_t>(rows.id(e));
    if constexpr (rows_t::has_marks) {
      answer.marked = rows.marked(e) ? 1U : 0U;
    }
    answer.visible = bit<row_view::old_graph>(v, e) | bit<row_view::kept_graph>(v, e) |
                     bit<row_view::new_graph>(v, e) | bit<row_view::all>(v, e);
    out[i] = answer;
  }
};

/// Searches an id in a row: row_lower_bound() and one row_find() per view.
template <typename rows_t, row_pass pass>
struct ask_searches {
  rows_t rows;
  const row_question* questions;
  search_answer* out;

  template <row_view view>
  DYNG_HD void find(typename rows_t::id_type v, typename rows_t::id_type target,
                    search_answer& answer) const {
    if constexpr (is_asked<rows_t>(pass, view)) {
      typename rows_t::position_type e = 0;
      if (detail::row_find<pass, view>(rows, v, target, e)) {
        answer.found |= 1U << static_cast<int>(view);
      }
      answer.positions[static_cast<int>(view)] = static_cast<std::int64_t>(e);
    }
  }

  DYNG_HD void operator()(std::int64_t i) const {
    const auto v = static_cast<typename rows_t::id_type>(questions[i].row);
    const auto target = static_cast<typename rows_t::id_type>(questions[i].what);
    search_answer answer;
    answer.lower_bound =
        static_cast<std::int64_t>(detail::row_lower_bound(rows, rows.row(v), target));
    find<row_view::old_graph>(v, target, answer);
    find<row_view::kept_graph>(v, target, answer);
    find<row_view::new_graph>(v, target, answer);
    find<row_view::all>(v, target, answer);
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

/// The searches: in every row each id that it has in G_t or in G_{t+1}, the ids next to it, the
/// smallest and the largest id, and (which no entry holds) 2^31 - 1.
inline std::vector<row_question> every_search(const model_pass& model) {
  std::vector<row_question> out;
  for (std::size_t v = 0; v < model.rows.size(); ++v) {
    std::set<std::int64_t> targets{0, 1, largest_id - 1, largest_id, largest_id + 1};
    for (const id_rows* graph : {&model.old_graph, &model.new_graph}) {
      for (const std::int64_t id : (*graph)[v]) {
        targets.insert({std::max<std::int64_t>(id - 1, 0), id, id + 1});
      }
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

/// A pass and a view in words.
inline std::string pair_name(row_pass pass, row_view view) {
  static const char* const views[] = {"old_graph", "kept_graph", "new_graph", "all"};
  return std::string(pass == row_pass::deletion ? "<deletion, " : "<insertion, ") +
         views[static_cast<int>(view)] + ">";
}

/// The ids of a row in words.
inline std::string ids_text(const std::vector<std::int64_t>& ids) {
  std::string out = "{";
  for (std::size_t i = 0; i < ids.size(); ++i) {
    out += (i == 0 ? "" : ", ") + std::to_string(ids[i]);
  }
  return out + "}";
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

/// Compares the answers about every entry, in the order of every_entry(): its id and mark, and per
/// view the entries that it shows of each row.
template <typename rows_t>
std::string entries_difference(const model_pass& model, const std::vector<entry_answer>& answers) {
  std::ostringstream out;
  std::size_t first = 0;
  for (std::size_t v = 0; v < model.rows.size(); ++v) {
    const std::vector<model_entry>& row = model.rows[v];
    for (std::size_t j = 0; j < row.size(); ++j) {
      const entry_answer& a = answers[first + j];
      if (a.id != row[j].id || (a.marked != 0) != (rows_t::has_marks && row[j].changed)) {
        out << "row " << v << ": id " << a.id << " marked " << a.marked << ", the model says id "
            << row[j].id << " changed " << row[j].changed;
        return out.str();
      }
    }
    for (const row_view view : every_view) {
      if (!is_asked<rows_t>(model.pass, view)) {
        continue;
      }
      std::vector<std::int64_t> shown;
      for (std::size_t j = 0; j < row.size(); ++j) {
        if (((answers[first + j].visible >> static_cast<int>(view)) & 1U) != 0) {
          shown.push_back(row[j].id);
        }
      }
      if (shown != model.seen(view, v)) {
        out << "row " << v << ": visible" << pair_name(model.pass, view) << " shows "
            << ids_text(shown) << ", the graph has " << ids_text(model.seen(view, v));
        return out.str();
      }
    }
    first += row.size();
  }
  return out.str();
}

/// Compares the answers of the searches.
template <typename rows_t>
std::string searches_difference(const model_pass& model, const std::vector<std::int64_t>& begins,
                                const std::vector<row_question>& questions,
                                const std::vector<search_answer>& answers) {
  std::ostringstream out;
  for (std::size_t i = 0; i < questions.size(); ++i) {
    const auto v = static_cast<std::size_t>(questions[i].row);
    const std::int64_t target = questions[i].what;
    const std::vector<model_entry>& row = model.rows[v];
    const auto at =
        std::lower_bound(row.begin(), row.end(), target,
                         [](const model_entry& entry, std::int64_t id) { return entry.id < id; });
    const std::int64_t position = begins[v] + (at - row.begin());
    const search_answer& a = answers[i];
    if (a.lower_bound != position) {
      out << "row " << v << " target " << target << ": row_lower_bound " << a.lower_bound
          << ", the model says " << position;
      return out.str();
    }
    for (const row_view view : every_view) {
      if (!is_asked<rows_t>(model.pass, view)) {
        continue;
      }
      const int bit = static_cast<int>(view);
      const bool found = ((a.found >> bit) & 1U) != 0;
      const bool expected = model.sees(view, v, target);
      if (found != expected || a.positions[bit] != position) {
        out << "row " << v << " target " << target << ": row_find" << pair_name(model.pass, view)
            << " says " << found << " at " << a.positions[bit] << ", the model says " << expected
            << " at " << position;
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
  static constexpr bool has_marks = true;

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

/// Asks everything about `rows`, which hold the graph of the pass, and compares it with the model.
template <row_pass pass, typename rows_t, typename place_t>
void expect_equals_the_pass(place_t& place, const rows_t rows, const model_pass& model,
                            const std::vector<std::int64_t>& begins) {
  ASSERT_EQ(model.pass, pass);
  EXPECT_EQ(rows_difference(model.rows, begins,
                            place.template answers<row_answer>(
                                model.rows.size(),
                                [&](row_answer* out) { return ask_rows<rows_t>{rows, out}; })),
            "");
  const std::vector<row_question> entries = every_entry(model.rows, begins);
  const row_question* const entry_questions = place(entries);
  EXPECT_EQ(entries_difference<rows_t>(
                model, place.template answers<entry_answer>(entries.size(),
                                                            [&](entry_answer* out) {
                                                              return ask_entries<rows_t, pass>{
                                                                  rows, entry_questions, out};
                                                            })),
            "");
  const std::vector<row_question> searches = every_search(model);
  const row_question* const search_questions = place(searches);
  EXPECT_EQ(searches_difference<rows_t>(
                model, begins, searches,
                place.template answers<search_answer>(searches.size(),
                                                      [&](search_answer* out) {
                                                        return ask_searches<rows_t, pass>{
                                                            rows, search_questions, out};
                                                      })),
            "");
}

/// The same for the pass that the model says.
template <typename rows_t, typename place_t>
void expect_equals_the_model(place_t& place, const rows_t rows, const model_pass& model,
                             const std::vector<std::int64_t>& begins) {
  SCOPED_TRACE(model.pass == row_pass::deletion ? "deletion pass" : "insertion pass");
  if (model.pass == row_pass::deletion) {
    expect_equals_the_pass<row_pass::deletion>(place, rows, model, begins);
  } else {
    expect_equals_the_pass<row_pass::insertion>(place, rows, model, begins);
  }
}

/// The two passes that hold the rows `held`: as G_t of one batch and as G_{t+1} of another.
template <typename check_t>
void for_both_passes(const model_rows& held, std::uint64_t seed, check_t&& check) {
  for (const row_pass pass : {row_pass::deletion, row_pass::insertion}) {
    const model_pass model = pass_of(batch_around(held, pass, seed), pass);
    ASSERT_EQ(model.rows.size(), held.size());
    for (std::size_t v = 0; v < held.size(); ++v) {
      ASSERT_EQ(model.rows[v].size(), held[v].size()) << "the batch does not fit the rows";
    }
    check(model);
  }
}

/// Random rows of one rows type in both passes, with no, some and all entries changed.
template <typename rows_t, typename place_t>
void expect_random_rows_equal_the_model(place_t& place) {
  for (const std::uint64_t seed : test_seeds(20261222, 3)) {
    for (const marking changes : {marking::none, marking::some, marking::all}) {
      SCOPED_TRACE(seed_trace(seed) + ", changes " + std::to_string(static_cast<int>(changes)));
      const model_rows held = random_model(seed, changes, sizeof(typename rows_t::id_type) == 8);
      const row_arrays<rows_t> arrays(held, seed);
      const rows_t rows = arrays.rows(place);
      for_both_passes(held, seed, [&](const model_pass& model) {
        expect_equals_the_model(place, rows, model, arrays.begins);
      });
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
  const model_rows held = computed_model<position_t>(3, first, begins);
  for_both_passes(held, 1, [&](const model_pass& model) {
    expect_equals_the_model(place, computed_rows<position_t>{first}, model, begins);
  });
}

// ------------------------------------------------------------------------------------------------
// Batches of a graph
// ------------------------------------------------------------------------------------------------

/// Edges as (source, target) pairs.
using id_pairs = std::vector<std::pair<std::int64_t, std::int64_t>>;

/// The rows of a host CSR.
template <typename csr_t>
id_rows rows_of(const csr_t& host) {
  id_rows rows;
  for (std::size_t v = 0; v + 1 < host.row_ptr.size(); ++v) {
    rows.emplace_back(host.col_ind.begin() + static_cast<std::ptrdiff_t>(host.row_ptr[v]),
                      host.col_ind.begin() + static_cast<std::ptrdiff_t>(host.row_ptr[v + 1]));
  }
  return rows;
}

/// What a user hands to graph::apply(): deletions and insertions in any order, some without effect.
struct requested_batch {
  id_pairs deletions;
  id_pairs insertions;
};

/**
 * @brief A random batch for a graph: edges that it has and has not in both lists, some of its edges
 *        deleted and inserted again, and up to two new vertices.
 */
inline requested_batch random_request(const id_rows& before, std::mt19937_64& rng) {
  const auto below = [&rng](std::size_t n) { return static_cast<std::size_t>(rng() % n); };
  requested_batch batch;
  id_pairs edges;
  for (std::size_t v = 0; v < before.size(); ++v) {
    for (const std::int64_t id : before[v]) {
      edges.emplace_back(static_cast<std::int64_t>(v), id);
    }
  }
  const std::size_t n = before.size();
  for (std::size_t i = 0; i < 12; ++i) {
    batch.deletions.emplace_back(below(n), below(n));
    batch.insertions.emplace_back(below(n + 2), below(n + 2));
  }
  for (std::size_t i = 0; i < 12 && !edges.empty(); ++i) {
    batch.deletions.push_back(edges[below(edges.size())]);
    batch.insertions.push_back(edges[below(edges.size())]);
    if (i % 2 == 0) {
      batch.insertions.push_back(batch.deletions.back());
    }
  }
  return batch;
}

/// Step 0 of batch_semantics::set() on the model: no self-loops, no repeats, only deletions of edges
/// that G_t has and insertions of edges that it lacks or that the batch deletes too.
inline model_batch normalized(const id_rows& before, const requested_batch& batch) {
  std::size_t n = before.size();
  for (const auto& [u, v] : batch.insertions) {
    n = u == v ? n : std::max(n, static_cast<std::size_t>(std::max(u, v)) + 1);
  }
  std::vector<std::set<std::int64_t>> deletions(n);
  std::vector<std::set<std::int64_t>> insertions(n);
  const auto exists = [&before](std::int64_t u, std::int64_t v) {
    return static_cast<std::size_t>(u) < before.size() &&
           has_id(before[static_cast<std::size_t>(u)], v);
  };
  for (const auto& [u, v] : batch.deletions) {
    if (u != v && exists(u, v)) {
      deletions[static_cast<std::size_t>(u)].insert(v);
    }
  }
  for (const auto& [u, v] : batch.insertions) {
    if (u != v && (!exists(u, v) || deletions[static_cast<std::size_t>(u)].count(v) != 0)) {
      insertions[static_cast<std::size_t>(u)].insert(v);
    }
  }
  model_batch out;
  out.before = before;
  for (std::size_t v = 0; v < n; ++v) {
    out.deletions.emplace_back(deletions[v].begin(), deletions[v].end());
    out.insertions.emplace_back(insertions[v].begin(), insertions[v].end());
  }
  return out;
}

/// The number of edges that a normalized batch deletes and inserts again.
inline std::int64_t inserted_again(const model_batch& batch) {
  std::int64_t n = 0;
  for (std::size_t v = 0; v < batch.insertions.size(); ++v) {
    for (const std::int64_t id : batch.insertions[v]) {
      n += has_id(batch.deletions[v], id) ? 1 : 0;
    }
  }
  return n;
}

/// The first position of every row of a compact CSR.
inline std::vector<std::int64_t> begins_of(const model_rows& rows) {
  std::vector<std::int64_t> begins;
  std::int64_t begin = 0;
  for (const auto& row : rows) {
    begins.push_back(begin);
    begin += static_cast<std::int64_t>(row.size());
  }
  return begins;
}

}  // namespace dyng::test
