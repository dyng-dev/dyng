// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
// Derived from CycleEnumeration-GPU@0a976ad:include/cycle_enum/cuda/cuda_dfs.cuh (the search loop
// of lower_bound_u32, as in util/device_csr.cuh)
/**
 * @file row_access.cuh
 * @brief How the lean engines read the rows of a graph: the position range of a row, the id and the
 *        mark of an entry, the graph a reader wants to see, and the two searches in a sorted row
 *        (ADR 0122; docs/developer/framework.md, "Rows of the lean engines").
 *
 * A lean engine takes its rows as a template parameter and reads them only through the members
 * below, so another storage is added as another rows type and changes no engine. A rows type has
 *
 * | Member | Meaning |
 * |---|---|
 * | `id_type`, `position_type` | the types of a neighbour id and of an entry's position |
 * | `row(v)` | the positions of row v, a `row_range<position_type>` (empty rows have begin = end) |
 * | `id(e)` | the neighbour id of entry e, without its mark |
 * | `marked(e)` | whether the running batch marked entry e |
 * | `visible<pass, view>(v, e)` | whether entry e of row v is in the graph that `view` names |
 *
 * **Marks.** While a batch runs, one array of rows stands for two graphs, G_t before the batch and
 * G_{t+1} after it, that differ in the marked entries only:
 *
 * | Pass | The rows hold | A mark says | `old_graph` | `new_graph` | `all` |
 * |---|---|---|---|---|---|
 * | `row_pass::deletion` | G_t | deleted | every entry | unmarked entries | every entry |
 * | `row_pass::insertion` | G_{t+1} | inserted | unmarked entries | every entry | every entry |
 *
 * **Contract.**
 *
 * - The entries of a row are sorted by id and distinct. `row_lower_bound` and `row_find` need it;
 *   the other members do not. Marks do not take part in the order.
 * - Nothing writes to the rows or their marks while a kernel reads them through this header, that
 *   kernel included: the device reads are read-only loads (`__ldg`).
 * - Weights are not part of a rows type. They are separate columns, read at the same position e.
 * - Neither is ownership, the question which change of the batch an entry belongs to: an engine
 *   looks the change up in its sorted list of changes. A rows type only says whether there is one.
 *
 * The header compiles with nvcc and with a host compiler, so its logic is also tested without a GPU
 * (cpp/tests/util). `DYNG_MUTATION_ROW_ACCESS_<NAME>` builds one planted error for the mutation
 * tests (CTests `row_access.mutation.<name>`); the library never defines it.
 */
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
/// Marks a function of a rows type: inlined, for the host and for the device.
#define DYNG_ROW_FN __host__ __device__ __forceinline__
#else
/// Marks a function of a rows type: inlined, for the host and for the device.
#define DYNG_ROW_FN inline
#endif

namespace dyng::detail {

/**
 * @brief Read one element of a row array (on the device a read-only load, see the contract).
 * @tparam value_t Element type.
 * @param[in] p The element.
 * @return Its value.
 */
template <typename value_t>
[[nodiscard]] DYNG_ROW_FN value_t row_load(const value_t* p) {
#if defined(__CUDA_ARCH__)
  return __ldg(p);
#else
  return *p;
#endif
}

// ------------------------------------------------------------------------------------------------
// Entries that carry their mark
// ------------------------------------------------------------------------------------------------

/// A neighbour id and its mark in one word, for storage that keeps the mark in the entry: the id in
/// bits 0-30, the mark in bit 31. Such storage holds ids below 2^31.
using row_entry = std::uint32_t;

/// The mark of a row_entry.
inline constexpr row_entry row_mark_bit = 0x80000000U;
/// The id of a row_entry.
inline constexpr row_entry row_id_mask = 0x7fffffffU;

/**
 * @brief The entry of a neighbour.
 * @param[in] id     The neighbour id, below 2^31.
 * @param[in] marked Whether the entry is marked.
 * @return The entry.
 */
[[nodiscard]] DYNG_ROW_FN constexpr row_entry make_row_entry(std::uint32_t id, bool marked) {
  return marked ? (id | row_mark_bit) : id;
}

/**
 * @brief The neighbour id of an entry, without its mark.
 * @param[in] entry The entry.
 * @return The id.
 */
[[nodiscard]] DYNG_ROW_FN constexpr std::uint32_t row_id(row_entry entry) {
#ifdef DYNG_MUTATION_ROW_ACCESS_ID_KEEPS_MARK
  return entry;
#else
  return entry & row_id_mask;
#endif
}

/**
 * @brief Whether an entry is marked.
 * @param[in] entry The entry.
 * @return true if it is.
 */
[[nodiscard]] DYNG_ROW_FN constexpr bool row_marked(row_entry entry) {
  return (entry & row_mark_bit) != 0;
}

// ------------------------------------------------------------------------------------------------
// The graph a reader sees
// ------------------------------------------------------------------------------------------------

/// What a mark says in this pass, and which graph the rows hold (the table in the file comment).
enum class row_pass : std::uint8_t {
  deletion,  ///< the rows hold G_t, a marked entry is deleted by the batch
  insertion  ///< the rows hold G_{t+1}, a marked entry was inserted by the batch
};

/// The graph a reader wants to see.
enum class row_view : std::uint8_t {
  old_graph,  ///< G_t, the graph before the batch
  new_graph,  ///< G_{t+1}, the graph after the batch
  all         ///< every entry the rows hold, marked or not
};

/**
 * @brief Whether an entry is in the graph that `view` names.
 * @tparam pass What a mark says.
 * @tparam view The graph the reader wants to see.
 * @param[in] marked Whether the entry is marked.
 * @return true for every entry without a mark, and for a marked one where the table in the file
 *         comment says "every entry".
 */
template <row_pass pass, row_view view>
[[nodiscard]] DYNG_ROW_FN constexpr bool row_mark_visible(bool marked) {
#ifdef DYNG_MUTATION_ROW_ACCESS_OLD_SEES_INSERTED
  if (pass == row_pass::insertion && view == row_view::old_graph) {
    return true;
  }
#endif
#ifdef DYNG_MUTATION_ROW_ACCESS_NEW_SEES_DELETED
  if (pass == row_pass::deletion && view == row_view::new_graph) {
    return true;
  }
#endif
#ifdef DYNG_MUTATION_ROW_ACCESS_PASSES_SWAPPED
  constexpr row_pass meaning =
      pass == row_pass::deletion ? row_pass::insertion : row_pass::deletion;
#else
  constexpr row_pass meaning = pass;
#endif
  // The one graph that lacks the marked entries.
  constexpr row_view without_marked =
      meaning == row_pass::deletion ? row_view::new_graph : row_view::old_graph;
  return view != without_marked || !marked;
}

// ------------------------------------------------------------------------------------------------
// Rows
// ------------------------------------------------------------------------------------------------

/**
 * @brief The positions [begin, end) of a row's entries.
 * @tparam position_t Position type.
 */
template <typename position_t>
struct row_range {
  position_t begin = 0;  ///< the first entry
  position_t end = 0;    ///< one past the last entry

  /// @brief The number of entries. @return end - begin.
  [[nodiscard]] DYNG_ROW_FN constexpr position_t length() const {
#ifdef DYNG_MUTATION_ROW_ACCESS_LENGTH_PLUS_ONE
    return end - begin + 1;
#else
    return end - begin;
#endif
  }
};

/**
 * @brief The positions of row v of a compact CSR.
 * @tparam id_t     Row id type.
 * @tparam offset_t Offset type.
 * @param[in] offsets The offsets, one more than there are rows.
 * @param[in] v       The row.
 * @return offsets[v] and offsets[v + 1].
 */
template <typename id_t, typename offset_t>
[[nodiscard]] DYNG_ROW_FN row_range<offset_t> compact_row(const offset_t* offsets, id_t v) {
#ifdef DYNG_MUTATION_ROW_ACCESS_OFFSET_32
  return {static_cast<offset_t>(static_cast<std::uint32_t>(row_load(offsets + v))),
          static_cast<offset_t>(static_cast<std::uint32_t>(row_load(offsets + v + 1)))};
#else
  return {row_load(offsets + v), row_load(offsets + v + 1)};
#endif
}

/**
 * @brief The rows of a compact CSR without marks: a graph while no batch changes it.
 *
 * Nothing is marked, so every view of every pass sees every entry.
 * @tparam id_t     Vertex id type (32 or 64 bits).
 * @tparam offset_t Offset type (32 or 64 bits).
 */
template <typename id_t, typename offset_t>
struct compact_rows {
  using id_type = id_t;            ///< neighbour ids
  using position_type = offset_t;  ///< entry positions

  const offset_t* offsets = nullptr;  ///< one more than there are rows
  const id_t* neighbors = nullptr;    ///< the neighbour ids, sorted in each row

  /// @brief The positions of a row. @param[in] v The row. @return Its range.
  [[nodiscard]] DYNG_ROW_FN row_range<offset_t> row(id_t v) const {
    return compact_row(offsets, v);
  }
  /// @brief The neighbour of an entry. @param[in] e The position. @return Its id.
  [[nodiscard]] DYNG_ROW_FN id_t id(offset_t e) const {
    return row_load(neighbors + e);
  }
  /// @brief Whether an entry is marked. @return false.
  [[nodiscard]] DYNG_ROW_FN bool marked(offset_t /*e*/) const {
    return false;
  }
  /**
   * @brief Whether an entry is in the graph that `view` names.
   * @tparam pass What a mark says.
   * @tparam view The graph the reader wants to see.
   * @param[in] e The position.
   * @return true.
   */
  template <row_pass pass, row_view view>
  [[nodiscard]] DYNG_ROW_FN bool visible(id_t /*row*/, offset_t e) const {
    return row_mark_visible<pass, view>(marked(e));
  }
};

/// The value of marked_compact_rows::change_ids at an entry without a mark. It is no_change_id of
/// graph/device_graph.hpp, repeated because util/ does not include graph/ (the tests compare them).
inline constexpr std::int32_t row_no_change_id = 0x7f7f7f7f;

/**
 * @brief The rows of a compact CSR whose marks are the change ids of its entries: the arrays that a
 *        batch leaves beside a resident graph today.
 *
 * In a deletion pass `change_ids` is the array of mark_normalized_deletions() over G_t, in an
 * insertion pass device_graph::insertion_ids of G_{t+1}. An entry is marked if a change is named
 * there; which one it is does not matter here. The array must exist: a graph without one is read
 * through compact_rows.
 * @tparam id_t     Vertex id type (32 or 64 bits).
 * @tparam offset_t Offset type (32 or 64 bits).
 */
template <typename id_t, typename offset_t>
struct marked_compact_rows {
  using id_type = id_t;            ///< neighbour ids
  using position_type = offset_t;  ///< entry positions

  const offset_t* offsets = nullptr;         ///< one more than there are rows
  const id_t* neighbors = nullptr;           ///< the neighbour ids, sorted in each row
  const std::int32_t* change_ids = nullptr;  ///< per entry a change id or row_no_change_id

  /// @brief The positions of a row. @param[in] v The row. @return Its range.
  [[nodiscard]] DYNG_ROW_FN row_range<offset_t> row(id_t v) const {
    return compact_row(offsets, v);
  }
  /// @brief The neighbour of an entry. @param[in] e The position. @return Its id.
  [[nodiscard]] DYNG_ROW_FN id_t id(offset_t e) const {
    return row_load(neighbors + e);
  }
  /// @brief Whether an entry is marked. @param[in] e The position. @return Whether it has a change.
  [[nodiscard]] DYNG_ROW_FN bool marked(offset_t e) const {
#ifdef DYNG_MUTATION_ROW_ACCESS_NO_CHANGE_IS_MARKED
    return row_load(change_ids + e) <= row_no_change_id;
#else
    return row_load(change_ids + e) != row_no_change_id;
#endif
  }
  /**
   * @brief Whether an entry is in the graph that `view` names.
   * @tparam pass What a mark says.
   * @tparam view The graph the reader wants to see.
   * @param[in] e The position.
   * @return row_mark_visible() of its mark.
   */
  template <row_pass pass, row_view view>
  [[nodiscard]] DYNG_ROW_FN bool visible(id_t /*row*/, offset_t e) const {
    return row_mark_visible<pass, view>(marked(e));
  }
};

// ------------------------------------------------------------------------------------------------
// Searches in a sorted row
// ------------------------------------------------------------------------------------------------

/**
 * @brief The first position of a range whose id is not less than `target`.
 *
 * It compares ids only: a marked entry counts like any other, whatever the reader wants to see.
 * @tparam rows_t A rows type (see the file comment).
 * @param[in] rows   The rows.
 * @param[in] range  Positions of one row, sorted by id.
 * @param[in] target The id searched.
 * @return The position, range.end if every id is less.
 */
template <typename rows_t>
[[nodiscard]] DYNG_ROW_FN typename rows_t::position_type row_lower_bound(
    const rows_t rows, row_range<typename rows_t::position_type> range,
    const typename rows_t::id_type target) {
  while (range.begin < range.end) {
    const typename rows_t::position_type mid = range.begin + ((range.end - range.begin) >> 1);
    if (rows.id(mid) < target) {
      range.begin = mid + 1;
    } else {
      range.end = mid;
    }
  }
  return range.begin;
}

/**
 * @brief Find the entry `target` of a row in the graph that `view` names.
 * @tparam pass   What a mark says.
 * @tparam view   The graph the reader wants to see.
 * @tparam rows_t A rows type (see the file comment).
 * @param[in]  rows   The rows, sorted by id.
 * @param[in]  row    The row.
 * @param[in]  target The neighbour id searched.
 * @param[out] e      row_lower_bound() of `target` in the row, whether or not it is found.
 * @return true if the row has the entry and `view` sees it.
 */
template <row_pass pass, row_view view, typename rows_t>
[[nodiscard]] DYNG_ROW_FN bool row_find(const rows_t rows, const typename rows_t::id_type row,
                                        const typename rows_t::id_type target,
                                        typename rows_t::position_type& e) {
  const row_range<typename rows_t::position_type> range = rows.row(row);
  e = row_lower_bound(rows, range, target);
  if (e >= range.end || rows.id(e) != target) {
    return false;
  }
#ifdef DYNG_MUTATION_ROW_ACCESS_FIND_IGNORES_VIEW
  return true;
#else
  return rows.template visible<pass, view>(row, e);
#endif
}

}  // namespace dyng::detail
