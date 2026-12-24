// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
// Derived from CycleEnumeration-GPU@0a976ad:src/dynamic/update_cuda_kernel.cu (closes_owned: the
// ownership rule)
/**
 * @file join.cuh
 * @brief What the lean engine of cycle_count counts: the cycles that one change owns, one functor
 *        per length, over any rows type of util/row_access.cuh; and the in-neighbours that one scan
 *        of the graph collects for it (gathered_rows).
 *
 * Only CUDA translation units include this header; lean_engine.cu launches the functors.
 *
 * For a changed edge s -> t (the *anchor*, with its position w in the sorted change list of the
 * pass) the cycles of the pass's graph through it are
 *
 * | Length | The cycle | Walks: enumerated | looked up |
 * |---|---|---|---|
 * | 2 | s -> t -> s | - | s in N+(t) |
 * | 3 | s -> t -> a -> s | a in N+(t) | s in N+(a) |
 * | 4 | s -> t -> a -> b -> s | a in N+(t), b in N+(a) | s in N+(b) |
 *
 * | Length | Joins: enumerated | looked up |
 * |---|---|---|
 * | 2 | - | t in N-(s) |
 * | 3 | the shorter one of N+(t) and N-(s) | in the longer one |
 * | 4 | a in N+(t), then the shorter one of N+(a) and N-(s) | in the longer one |
 *
 * A *walk* needs the out-rows of the graph alone. A *join* also needs N-(s), the in-neighbours of
 * the source, which no graph stores for this engine: a scan of all entries collects them for the
 * sources of all changes (lean_collector), and they are read as gathered_rows.
 *
 * **One scan for both passes.** It runs on G_t, before the commit, and fills two lists of hits:
 *
 * | List | s is the source of | The hits u -> s | A mark says | Its rows |
 * |---|---|---|---|---|
 * | 0 | a deletion | every entry of G_t | deleted | N-(s) in G_t |
 * | 1 | an insertion | the entries of G_t that stay, the inserted edges | inserted | in G_{t+1} |
 *
 * An edge that the batch deletes and inserts again is marked in list 0, and a marked, inserted
 * entry of list 1. A scan for one pass alone runs on the graph of that pass and fills list 0.
 *
 * **Ownership.** A cycle through several changed edges is counted for the one with the smallest
 * position only. So a search anchored at w may use an entry only if the pass did not mark it, or if
 * it is a change with a position greater than w. This is asked for every edge of the cycle except
 * the anchor. The change list is sorted by (source, target) and holds every marked entry, so "the
 * position of u -> v is greater than w" is the same as "(u, v) is greater than (s, t)", and no
 * search in the list is needed.
 *
 * **Simple cycles.** Every new vertex is compared with all vertices before it. The rows may hold
 * self-loops (batch_semantics::self_loop::keep), which lie on no cycle, and a self-loop may be a
 * change; it is no anchor.
 *
 * **Order of the tests.** Few walks close and few entries are marked, so the last edge is looked up
 * first and the marks are read only for a walk that closes, or for a vertex that both rows of a
 * join have.
 *
 * `DYNG_MUTATION_CUDA_LEAN_<NAME>` builds one planted error for the mutation tests (CTests
 * `cycle_count.mutation.cuda.lean_<name>`); the library never defines it.
 */
#pragma once

#include "algorithms/cycle_count/dfs.cuh"
#include "algorithms/cycle_count/lean_engine.hpp"
#include "util/device_csr.cuh"
#include "util/row_access.cuh"

#include <cstdint>

namespace dyng::detail {

// ------------------------------------------------------------------------------------------------
// Rows of collected entries
// ------------------------------------------------------------------------------------------------

/**
 * @brief Rows whose entries are row_entry words: the neighbour id and its mark in 32 bits. A rows
 *        type as util/row_access.cuh asks for it, so whatever reads the rows of a graph through the
 *        accessor also reads these.
 * @tparam offset_t Offset type.
 */
template <typename offset_t>
struct gathered_rows {
  using id_type = device_vertex;   ///< neighbour ids, below 2^31
  using position_type = offset_t;  ///< entry positions
  /// The entries carry their marks.
  static constexpr bool has_marks = true;

  const offset_t* offsets = nullptr;   ///< one more than there are rows
  const row_entry* entries = nullptr;  ///< the entries; sorted by id in each row if it is searched

  /// @brief The positions of a row. @param[in] v The row. @return Its range.
  [[nodiscard]] DYNG_ROW_FN row_range<offset_t> row(const device_vertex v) const {
    return compact_row(offsets, v);
  }
  /// @brief The neighbour of an entry. @param[in] e The position. @return Its id.
  [[nodiscard]] DYNG_ROW_FN device_vertex id(const offset_t e) const {
    return row_id(row_load(entries + e));
  }
  /// @brief Whether an entry is marked. @param[in] e The position. @return Its mark.
  [[nodiscard]] DYNG_ROW_FN bool marked(const offset_t e) const {
    return row_marked(row_load(entries + e));
  }
  /**
   * @brief Whether an entry is in the graph that `view` names.
   * @tparam pass Which graph the rows hold and what a mark says.
   * @tparam view The graph the reader wants to see.
   * @param[in] e The position.
   * @return row_mark_visible() of its mark.
   */
  template <row_pass pass, row_view view>
  [[nodiscard]] DYNG_ROW_FN bool visible(const device_vertex /*row*/, const offset_t e) const {
    return row_mark_visible<pass, view>(marked(e));
  }
};

/// The collected in-neighbours N-(s). A row has less than 2^31 entries, and lean_engine.cu refuses
/// 2^32 of them together, so positions of 32 bits are enough.
using lean_in_rows = gathered_rows<std::uint32_t>;

// ------------------------------------------------------------------------------------------------
// What a kernel adds up
// ------------------------------------------------------------------------------------------------

/// The cycles of a thread by length.
using lean_counts = thread_histogram<cycle_count_lean_max_length>;

/**
 * @brief The sum of a thread, for functors that add up one number.
 */
struct lean_sum {
  unsigned long long value;  ///< the sum

  /// Set it to zero.
  __device__ __forceinline__ void clear() {
    value = 0ULL;
  }

  /**
   * @brief Add the sums of the whole warp to `total`. Every lane of the warp must call this.
   * @param[in,out] total The global sum.
   */
  __device__ __forceinline__ void flush(unsigned long long* total) const {
    unsigned long long sum = value;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      sum += __shfl_down_sync(0xffffffffU, sum, offset);
    }
    if ((threadIdx.x & 31U) == 0U && sum != 0ULL) {
      atomicAdd(total, sum);
    }
  }
};

// ------------------------------------------------------------------------------------------------
// The pass and its ownership test
// ------------------------------------------------------------------------------------------------

/**
 * @brief A changed edge that a search starts from.
 */
struct lean_anchor {
  std::uint32_t position;  ///< its position in the change list of the pass
  device_vertex source;    ///< s, where the cycle closes
  device_vertex target;    ///< t, where the walks start

  /**
   * @brief Whether a cycle can go through it.
   * @return false for a self-loop.
   */
  [[nodiscard]] __device__ __forceinline__ bool on_a_cycle() const {
    return source != target;
  }
};

/**
 * @brief One pass of an update: the rows of its graph and its sorted change list.
 * @tparam rows_t A rows type with marks (util/row_access.cuh); its rows are sorted by id.
 * @tparam pass   Which graph the rows hold and what a mark says.
 */
template <typename rows_t, row_pass pass>
struct lean_pass {
  static_assert(rows_t::has_marks, "the ownership test needs to know which entries are changes");
  using position_type = typename rows_t::position_type;  ///< entry positions
  /// The graph of the pass: every entry of its rows.
  static constexpr row_view graph =
      pass == row_pass::deletion ? row_view::old_graph : row_view::new_graph;

  rows_t rows;                           ///< G_t (deletions) or G_{t+1} (insertions)
  const device_edge* changes = nullptr;  ///< the changes of the pass, sorted by (source, target)

  /// @brief A change as an anchor. @param[in] w Its position. @return The anchor.
  [[nodiscard]] __device__ __forceinline__ lean_anchor anchor(const std::uint32_t w) const {
    const device_edge change = changes[w];
    return {w, change.source, change.target};
  }

  /**
   * @brief Whether a cycle that `a` owns may use the entry `from -> to`.
   * @param[in] a    The anchor.
   * @param[in] from The row of the entry.
   * @param[in] to   Its neighbour id.
   * @param[in] e    Its position.
   * @return true for an entry without a mark and for a change after the anchor.
   */
  [[nodiscard]] __device__ __forceinline__ bool usable(const lean_anchor a,
                                                       const device_vertex from,
                                                       const device_vertex to,
                                                       const position_type e) const {
    return owned(a, from, to, rows.marked(e));
  }

  /**
   * @brief The ownership test for an edge whose mark was read elsewhere (gathered_rows).
   * @param[in] a      The anchor.
   * @param[in] from   The tail of the edge.
   * @param[in] to     Its head.
   * @param[in] marked Whether the pass changes the edge.
   * @return true for an edge without a mark and for a change after the anchor.
   */
  [[nodiscard]] __device__ __forceinline__ bool owned(const lean_anchor a, const device_vertex from,
                                                      const device_vertex to,
                                                      const bool marked) const {
    if (!marked) {
      return true;
    }
#if defined(DYNG_MUTATION_CUDA_LEAN_WEAK_OWNERSHIP)
    // The change just before the anchor no longer takes precedence.
    if (a.position > 0 && changes[a.position - 1].source == from &&
        changes[a.position - 1].target == to) {
      return true;
    }
#endif
    return from != a.source ? from > a.source : to > a.target;
  }

  /**
   * @brief Whether `from -> s` closes a cycle that `a` owns.
   * @param[in] a    The anchor (s is its source).
   * @param[in] from The last vertex of a walk.
   * @return true if the edge exists in the graph of the pass and the anchor may use it.
   */
  [[nodiscard]] __device__ __forceinline__ bool closes(const lean_anchor a,
                                                       const device_vertex from) const {
    position_type e;
    if (!row_find<pass, graph>(rows, from, a.source, e)) {
      return false;
    }
#if defined(DYNG_MUTATION_CUDA_LEAN_LAST_EDGE_UNOWNED)
    return true;  // nobody asks who owns the last edge
#else
    return usable(a, from, a.source, e);
#endif
  }
};

// ------------------------------------------------------------------------------------------------
// The walks. One call per change: (position, sums). One call per element of a group:
// (group, index in the group, index in the launch, sums).
// ------------------------------------------------------------------------------------------------

/**
 * @brief Length 2, one call per change; also the number of its first hops, d+(t), for the longer
 *        lengths.
 * @tparam pass_t A lean_pass.
 */
template <typename pass_t>
struct lean_length_2 {
  using sums_type = lean_counts;  ///< the cycles by length

  pass_t pass;                     ///< the pass
  unsigned long long* first_hops;  ///< out: d+(t) per change; nullptr if the bound is 2

  /// @brief One change. @param[in] w Its position. @param[in,out] counts The thread's counts.
  __device__ __forceinline__ void operator()(const std::uint32_t w, lean_counts& counts) const {
    const lean_anchor a = pass.anchor(w);
    if (a.on_a_cycle() && pass.closes(a, a.target)) {
      ++counts.count[2];
    }
    if (first_hops != nullptr) {
      first_hops[w] = a.on_a_cycle() ? pass.rows.row(a.target).length() : 0ULL;
    }
  }
};

/**
 * @brief Length 3 alone, one call per pair (change, first hop).
 * @tparam pass_t A lean_pass.
 */
template <typename pass_t>
struct lean_length_3 {
  using sums_type = lean_counts;  ///< the cycles by length

  pass_t pass;  ///< the pass

  /**
   * @brief One pair.
   * @param[in]     w      The change.
   * @param[in]     j      The first hop a is the j-th neighbour of t.
   * @param[in,out] counts The thread's counts.
   */
  __device__ __forceinline__ void operator()(const std::uint32_t w, const unsigned long long j,
                                             const unsigned long long /*index*/,
                                             lean_counts& counts) const {
    const lean_anchor a = pass.anchor(w);
    const auto e = pass.rows.row(a.target).begin + static_cast<typename pass_t::position_type>(j);
    const device_vertex hop = pass.rows.id(e);
    if (hop != a.source && hop != a.target && pass.closes(a, hop) &&
        pass.usable(a, a.target, hop, e)) {
      ++counts.count[3];
    }
  }
};

/**
 * @brief Length 3, and the pairs that length 4 goes on from: one call per pair (change, first hop).
 * @tparam pass_t A lean_pass.
 */
template <typename pass_t>
struct lean_expand {
  using sums_type = lean_counts;  ///< the cycles by length

  pass_t pass;                      ///< the pass
  std::uint32_t* pair_change;       ///< out: the change of each pair
  device_vertex* pair_vertex;       ///< out: its first hop a
  unsigned long long* second_hops;  ///< out: d+(a), 0 if the change may not use t -> a

  /**
   * @brief One pair.
   * @param[in]     w      The change.
   * @param[in]     j      The first hop a is the j-th neighbour of t.
   * @param[in]     index  Where the pair is written.
   * @param[in,out] counts The thread's counts.
   */
  __device__ __forceinline__ void operator()(const std::uint32_t w, const unsigned long long j,
                                             const unsigned long long index,
                                             lean_counts& counts) const {
    const lean_anchor a = pass.anchor(w);
    const auto e = pass.rows.row(a.target).begin + static_cast<typename pass_t::position_type>(j);
    const device_vertex hop = pass.rows.id(e);
    const bool walked = hop != a.source && hop != a.target && pass.usable(a, a.target, hop, e);
    if (walked && pass.closes(a, hop)) {
      ++counts.count[3];
    }
    pair_change[index] = w;
    pair_vertex[index] = hop;
    second_hops[index] = walked ? pass.rows.row(hop).length() : 0ULL;
  }
};

/**
 * @brief Length 4, one call per walk t -> a -> b.
 * @tparam pass_t A lean_pass.
 */
template <typename pass_t>
struct lean_length_4 {
  using sums_type = lean_counts;  ///< the cycles by length

  pass_t pass;                       ///< the pass
  const std::uint32_t* pair_change;  ///< the change of each pair (lean_expand)
  const device_vertex* pair_vertex;  ///< its first hop a

  /**
   * @brief One walk.
   * @param[in]     pair   The pair (change, a).
   * @param[in]     j      The second hop b is the j-th neighbour of a.
   * @param[in,out] counts The thread's counts.
   */
  __device__ __forceinline__ void operator()(const std::uint32_t pair, const unsigned long long j,
                                             const unsigned long long /*index*/,
                                             lean_counts& counts) const {
    const lean_anchor a = pass.anchor(pair_change[pair]);
    const device_vertex first = pair_vertex[pair];
    const auto e = pass.rows.row(first).begin + static_cast<typename pass_t::position_type>(j);
    const device_vertex second = pass.rows.id(e);
#if defined(DYNG_MUTATION_CUDA_LEAN_PATH_NOT_SIMPLE)
    const bool simple = second != a.source && second != first;  // t may come twice
#else
    const bool simple = second != a.source && second != a.target && second != first;
#endif
    if (simple && pass.closes(a, second) && pass.usable(a, first, second, e)) {
      ++counts.count[4];
    }
  }
};

// ------------------------------------------------------------------------------------------------
// The joins of out-rows with the collected in-neighbours, called as the walks
// ------------------------------------------------------------------------------------------------

/**
 * @brief A pass together with the in-neighbours of the sources of its changes.
 * @tparam pass_t A lean_pass.
 * @tparam in_t   A rows type with marks; its rows are sorted by id.
 */
template <typename pass_t, typename in_t>
struct lean_join {
  using position_type = typename pass_t::position_type;   ///< entry positions of the graph
  using in_position_type = typename in_t::position_type;  ///< entry positions of `in`

  pass_t pass;                            ///< the pass
  in_t in;                                ///< N-(s) in the graph of the pass
  const std::uint32_t* in_row = nullptr;  ///< per change the row of `in` that holds N-(s)

  /// A vertex x with an edge from the row `out` and an edge x -> s.
  struct meeting {
    bool found;            ///< whether both rows have x; without it only `vertex` is set
    device_vertex vertex;  ///< x
    position_type e;       ///< the entry of x in `out`
    in_position_type f;    ///< the entry of x in N-(s)
  };

  /// @brief N-(s) of a change. @param[in] w Its position. @return The range in `in`.
  [[nodiscard]] __device__ __forceinline__ row_range<in_position_type> closing(
      const std::uint32_t w) const {
    return in.row(row_load(in_row + w));
  }

  /**
   * @brief Whether `from -> s` closes a cycle that `a` owns, as lean_pass::closes(), but looked up
   *        in N-(s).
   * @param[in] a    The anchor (s is its source).
   * @param[in] from The last vertex before s.
   * @return true if the edge exists in the graph of the pass and the anchor may use it.
   */
  [[nodiscard]] __device__ __forceinline__ bool closes(const lean_anchor a,
                                                       const device_vertex from) const {
    const row_range<in_position_type> into = closing(a.position);
    const in_position_type f = row_lower_bound(in, into, from);
    return f < into.end && in.id(f) == from && pass.owned(a, from, a.source, in.marked(f));
  }

  /**
   * @brief The number of elements of the join of a row with N-(s): the length of the shorter one.
   * @param[in] out  A row of the graph.
   * @param[in] into N-(s).
   * @return How many times meet() has to be asked.
   */
  [[nodiscard]] static __device__ __forceinline__ unsigned long long elements(
      const row_range<position_type> out, const row_range<in_position_type> into) {
    const unsigned long long a = out.length();
    const unsigned long long b = into.length();
    return a <= b ? a : b;
  }

  /**
   * @brief One element of that join: an entry of the shorter row, looked up in the longer one.
   * @param[in] out  A row of the graph.
   * @param[in] into N-(s).
   * @param[in] j    The number of the entry in the shorter row, below elements().
   * @return The vertex and whether the other row has it.
   */
  [[nodiscard]] __device__ __forceinline__ meeting meet(const row_range<position_type> out,
                                                        const row_range<in_position_type> into,
                                                        const unsigned long long j) const {
    meeting m;
    if (static_cast<unsigned long long>(out.length()) <= into.length()) {
      m.e = out.begin + static_cast<position_type>(j);
      m.vertex = pass.rows.id(m.e);
      m.f = row_lower_bound(in, into, m.vertex);
      m.found = m.f < into.end && in.id(m.f) == m.vertex;
    } else {
      m.f = into.begin + static_cast<in_position_type>(j);
      m.vertex = in.id(m.f);
      m.e = row_lower_bound(pass.rows, out, m.vertex);
      m.found = m.e < out.end && pass.rows.id(m.e) == m.vertex;
    }
    return m;
  }
};

/**
 * @brief Length 2, and the elements that the longer lengths go through: one call per change.
 *
 * A change whose N-(s) is empty lies on no cycle and gets no elements. That is also how a scan for
 * a part of the sources leaves the other changes out.
 * @tparam join_t A lean_join.
 */
template <typename join_t>
struct lean_join_starts {
  using sums_type = lean_counts;  ///< the cycles by length

  join_t join;                   ///< the pass and its N-(s)
  bool pairs;                    ///< a bound of 4: every first hop is an element
  unsigned long long* elements;  ///< out: d+(t), or the elements of the join of length 3

  /// @brief One change. @param[in] w Its position. @param[in,out] counts The thread's counts.
  __device__ __forceinline__ void operator()(const std::uint32_t w, lean_counts& counts) const {
    const lean_anchor a = join.pass.anchor(w);
    const auto into = join.closing(w);
    unsigned long long number = 0ULL;
    if (a.on_a_cycle() && into.length() > 0) {
      if (join.closes(a, a.target)) {
        ++counts.count[2];
      }
      const auto out = join.pass.rows.row(a.target);
      number = pairs ? static_cast<unsigned long long>(out.length()) : join_t::elements(out, into);
    }
    elements[w] = number;
  }
};

/**
 * @brief Length 3 alone: the join of N+(t) with N-(s), one call per element.
 * @tparam join_t A lean_join.
 */
template <typename join_t>
struct lean_join_3 {
  using sums_type = lean_counts;  ///< the cycles by length

  join_t join;  ///< the pass and its N-(s)

  /**
   * @brief One element.
   * @param[in]     w      The change.
   * @param[in]     j      The element of its join.
   * @param[in,out] counts The thread's counts.
   */
  __device__ __forceinline__ void operator()(const std::uint32_t w, const unsigned long long j,
                                             const unsigned long long /*index*/,
                                             lean_counts& counts) const {
    const lean_anchor a = join.pass.anchor(w);
    const auto m = join.meet(join.pass.rows.row(a.target), join.closing(w), j);
    if (m.found && m.vertex != a.source && m.vertex != a.target &&
        join.pass.usable(a, a.target, m.vertex, m.e) &&
        join.pass.owned(a, m.vertex, a.source, join.in.marked(m.f))) {
      ++counts.count[3];
    }
  }
};

/**
 * @brief Length 3, and the pairs that length 4 goes on from: one call per pair (change, first hop),
 *        as lean_expand.
 * @tparam join_t A lean_join.
 */
template <typename join_t>
struct lean_join_expand {
  using sums_type = lean_counts;  ///< the cycles by length

  join_t join;                      ///< the pass and its N-(s)
  std::uint32_t* pair_change;       ///< out: the change of each pair
  device_vertex* pair_vertex;       ///< out: its first hop a
  unsigned long long* second_hops;  ///< out: the elements of the join of N+(a) with N-(s), 0 if the
                                    ///< change may not use t -> a

  /**
   * @brief One pair.
   * @param[in]     w      The change.
   * @param[in]     j      The first hop a is the j-th neighbour of t.
   * @param[in]     index  Where the pair is written.
   * @param[in,out] counts The thread's counts.
   */
  __device__ __forceinline__ void operator()(const std::uint32_t w, const unsigned long long j,
                                             const unsigned long long index,
                                             lean_counts& counts) const {
    const lean_anchor a = join.pass.anchor(w);
    const auto e =
        join.pass.rows.row(a.target).begin + static_cast<typename join_t::position_type>(j);
    const device_vertex hop = join.pass.rows.id(e);
    const bool walked = hop != a.source && hop != a.target && join.pass.usable(a, a.target, hop, e);
    if (walked && join.closes(a, hop)) {
      ++counts.count[3];
    }
    pair_change[index] = w;
    pair_vertex[index] = hop;
    second_hops[index] = walked ? join_t::elements(join.pass.rows.row(hop), join.closing(w)) : 0ULL;
  }
};

/**
 * @brief Length 4: the joins of N+(a) with N-(s) for the first hops a, one call per element.
 * @tparam join_t A lean_join.
 */
template <typename join_t>
struct lean_join_4 {
  using sums_type = lean_counts;  ///< the cycles by length

  join_t join;                       ///< the pass and its N-(s)
  const std::uint32_t* pair_change;  ///< the change of each pair (lean_join_expand)
  const device_vertex* pair_vertex;  ///< its first hop a

  /**
   * @brief One element.
   * @param[in]     pair   The pair (change, a).
   * @param[in]     j      The element of its join.
   * @param[in,out] counts The thread's counts.
   */
  __device__ __forceinline__ void operator()(const std::uint32_t pair, const unsigned long long j,
                                             const unsigned long long /*index*/,
                                             lean_counts& counts) const {
    const std::uint32_t w = pair_change[pair];
    const lean_anchor a = join.pass.anchor(w);
    const device_vertex first = pair_vertex[pair];
    const auto m = join.meet(join.pass.rows.row(first), join.closing(w), j);
#if defined(DYNG_MUTATION_CUDA_LEAN_PATH_NOT_SIMPLE)
    const bool simple = m.vertex != a.source && m.vertex != first;  // t may come twice
#else
    const bool simple = m.vertex != a.source && m.vertex != a.target && m.vertex != first;
#endif
    if (m.found && simple && join.pass.usable(a, first, m.vertex, m.e) &&
        join.pass.owned(a, m.vertex, a.source, join.in.marked(m.f))) {
      ++counts.count[4];
    }
  }
};

// ------------------------------------------------------------------------------------------------
// The scan that collects the in-neighbours (the lists 0 and 1 of the file comment)
// ------------------------------------------------------------------------------------------------

/// A source wants every entry of the scanned graph, with its mark (list 0).
inline constexpr std::uint32_t lean_want_all = 1U;
/// A source wants the entries of the kept graph (list 1).
inline constexpr std::uint32_t lean_want_kept = 2U;

/**
 * @brief What each vertex wants as a source: two bits per vertex.
 */
struct lean_wanted {
  std::uint32_t* words = nullptr;  ///< 16 vertices per word, zero before the first add()

  /// @brief The size of the array. @param[in] vertices The vertices. @return Its words.
  [[nodiscard]] static constexpr std::uint64_t words_for(const std::uint64_t vertices) {
    return vertices / 16U + 1U;
  }

  /// @brief What `s` wants. @param[in] s A vertex. @return lean_want_all and lean_want_kept, or 0.
  [[nodiscard]] __device__ __forceinline__ std::uint32_t of(const device_vertex s) const {
    return (row_load(words + (s >> 4U)) >> (2U * (s & 15U))) & 3U;
  }

  /// @brief Let `s` want more. @param[in] s A vertex. @param[in] what The bits to set.
  __device__ __forceinline__ void add(const device_vertex s, const std::uint32_t what) const {
    atomicOr(words + (s >> 4U), what << (2U * (s & 15U)));
  }
};

/**
 * @brief A hit u -> s as one number: list, s, u, mark, from the top. So the sorted hits are the
 *        rows N-(s) of list 0, then those of list 1, and each row is sorted by u.
 */
struct lean_hit_format {
  int id_bits = 31;  ///< bits of a vertex id: 1 to 31

  /// @brief The bits that order the hits of both lists. @return One past the highest bit of a hit.
  [[nodiscard]] constexpr int end_bit() const {
    return 2 * id_bits + 2;
  }

  /**
   * @brief A hit.
   * @param[in] list   0 or 1.
   * @param[in] source s.
   * @param[in] from   u.
   * @param[in] marked Whether the batch changes u -> s.
   * @return The number.
   */
  [[nodiscard]] __device__ __forceinline__ unsigned long long hit(const std::uint32_t list,
                                                                  const device_vertex source,
                                                                  const device_vertex from,
                                                                  const bool marked) const {
    return (static_cast<unsigned long long>(list) << (2 * id_bits + 1)) |
           (static_cast<unsigned long long>(source) << (id_bits + 1)) |
           (static_cast<unsigned long long>(from) << 1U) | (marked ? 1ULL : 0ULL);
  }

  /// @brief The entry of a row that a hit is. @param[in] hit The hit. @return u and its mark.
  [[nodiscard]] __device__ __forceinline__ row_entry entry(const unsigned long long hit) const {
    const auto from = static_cast<std::uint32_t>(hit >> 1U) & ((1U << id_bits) - 1U);
#if defined(DYNG_MUTATION_CUDA_LEAN_GATHER_LOSES_MARK)
    return make_row_entry(from, false);
#else
    return make_row_entry(from, (hit & 1ULL) != 0ULL);
#endif
  }
};

/**
 * @brief The changes whose sources one scan serves.
 */
struct lean_scan_lists {
  const device_edge* changes = nullptr;  ///< both lists, each sorted by (source, target)
  std::uint32_t own = 0;                 ///< the changes [0, own) get list 0
  std::uint32_t all = 0;                 ///< the changes [own, all), insertions, get list 1

  /// @brief The list of a change. @param[in] w Its position. @return 0 or 1.
  [[nodiscard]] __device__ __forceinline__ std::uint32_t list_of(const std::uint32_t w) const {
    return w < own ? 0U : 1U;
  }
};

/**
 * @brief The group of a source if the sources are served by several scans: a hash of the vertex.
 * @param[in] s      The source.
 * @param[in] groups The number of groups.
 * @return Its group, below `groups`.
 */
[[nodiscard]] __device__ __forceinline__ std::uint32_t lean_source_group(
    const device_vertex s, const std::uint32_t groups) {
  return static_cast<std::uint32_t>((static_cast<unsigned long long>(s * 0x9E3779B1U) * groups) >>
                                    32U);
}

/**
 * @brief Set the bits of the sources of one group, one call per change of both lists.
 */
struct lean_want_sources {
  lean_scan_lists lists;  ///< the changes
  std::uint32_t group;    ///< the group that the scan serves
  std::uint32_t groups;   ///< how many there are
  lean_wanted wanted;     ///< out: the bits

  /// @brief One change; a self-loop lies on no cycle and wants nothing. @param[in] w Its position.
  __device__ __forceinline__ void operator()(const unsigned long long w) const {
    const device_edge change = lists.changes[w];
    if (change.source != change.target && lean_source_group(change.source, groups) == group) {
      wanted.add(change.source, lists.list_of(static_cast<std::uint32_t>(w)) == 0U
                                    ? lean_want_all
                                    : lean_want_kept);
    }
  }
};

/**
 * @brief The collector of a scan. Its functions are called by whole warps, all lanes with the same
 *        row.
 * @tparam rows_t A rows type with marks.
 */
template <typename rows_t>
struct lean_collector {
  using position_type = typename rows_t::position_type;  ///< entry positions

  rows_t rows;                 ///< the graph that is scanned
  lean_wanted wanted;          ///< what the sources want
  lean_hit_format format;      ///< how a hit is written
  std::uint64_t capacity;      ///< the hits that `hits` holds
  unsigned long long* hits;    ///< out: the hits, in any order
  unsigned long long* cursor;  ///< out: how many there are, also those past the capacity

  /**
   * @brief Append the hits of a warp: at most one per lane and list.
   * @param[in] lane   The lane.
   * @param[in] all    Whether u -> s goes to list 0.
   * @param[in] kept   Whether it goes to list 1.
   * @param[in] source s.
   * @param[in] from   u.
   * @param[in] marked Whether the batch changes the edge.
   */
  __device__ __forceinline__ void append(const unsigned int lane, const bool all, const bool kept,
                                         const device_vertex source, const device_vertex from,
                                         const bool marked) const {
    const unsigned int first = __ballot_sync(0xffffffffU, all);
    const unsigned int second = __ballot_sync(0xffffffffU, kept);
    const auto number = static_cast<unsigned int>(__popc(first) + __popc(second));
    if (number == 0U) {
      return;
    }
    unsigned long long at =
        lane == 0U ? atomicAdd(cursor, static_cast<unsigned long long>(number)) : 0ULL;
    at = __shfl_sync(0xffffffffU, at, 0);
    const unsigned int below = (1U << lane) - 1U;
    if (all) {
      put(at + __popc(first & below), format.hit(0U, source, from, marked));
    }
    if (kept) {
      put(at + __popc(first) + __popc(second & below), format.hit(1U, source, from, marked));
    }
  }

  /**
   * @brief Collect the wanted entries of a part of a row.
   * @param[in]     lane  The lane.
   * @param[in]     from  The row, u.
   * @param[in]     range The positions.
   * @param[in,out] own   The lane's hits of list 0.
   */
  __device__ __forceinline__ void collect(const unsigned int lane, const device_vertex from,
                                          const row_range<position_type> range,
                                          lean_sum& own) const {
    for (position_type first = range.begin; first < range.end; first += 32) {
      const position_type e = first + static_cast<position_type>(lane);
      device_vertex source = 0;
      std::uint32_t want = 0;
      if (e < range.end) {
        source = rows.id(e);
        want = wanted.of(source);
      }
      if (__any_sync(0xffffffffU, want != 0U) == 0) {
        continue;
      }
      const bool marked = want != 0U && rows.marked(e);
      const bool all = (want & lean_want_all) != 0U;
#if defined(DYNG_MUTATION_CUDA_LEAN_INSERTION_SEES_DELETED)
      const bool kept = (want & lean_want_kept) != 0U;  // the deleted entries too
#else
      const bool kept = (want & lean_want_kept) != 0U && !marked;
#endif
      own.value += all ? 1ULL : 0ULL;
      append(lane, all, kept, source, from, marked);
    }
  }

 private:
  /// Write a hit if there is room for it.
  __device__ __forceinline__ void put(const unsigned long long at,
                                      const unsigned long long hit) const {
    if (at < capacity) {
      hits[at] = hit;
    }
  }
};

/**
 * @brief Sorted hits as entries of gathered_rows, one call per hit.
 */
struct lean_emit_entries {
  const unsigned long long* hits;  ///< the sorted hits
  lean_hit_format format;          ///< how they are written
  row_entry* entries;              ///< out: the entries

  /// @brief One hit. @param[in] i Its position.
  __device__ __forceinline__ void operator()(const unsigned long long i) const {
    entries[i] = format.entry(hits[i]);
  }
};

/**
 * @brief The rows of the sorted hits, one call per change of both lists and one for the end.
 *
 * The rows are numbered by the changes. The changes of one source lie together in their list; the
 * last of them has the row N-(s) and the others have empty rows, so the offsets are those of
 * consecutive rows and no source has to be counted.
 */
struct lean_index_rows {
  lean_scan_lists lists;           ///< the changes
  const unsigned long long* hits;  ///< the sorted hits
  std::uint32_t number;            ///< how many there are
  lean_hit_format format;          ///< how they are written
  std::uint32_t* offsets;          ///< out: lists.all + 1 offsets
  std::uint32_t* in_row;           ///< out: per change its row, counted from the start of its list

  /// @brief One change. @param[in] i Its position, or lists.all.
  __device__ __forceinline__ void operator()(const unsigned long long i) const {
    const auto w = static_cast<std::uint32_t>(i);
    if (w == lists.all) {
      offsets[w] = number;
      return;
    }
    const device_vertex source = lists.changes[w].source;
    const std::uint32_t list = lists.list_of(w);
    const unsigned long long first = format.hit(list, source, 0U, false);
    std::uint32_t low = 0;
    std::uint32_t high = number;
    while (low < high) {
      const std::uint32_t mid = low + ((high - low) >> 1U);
      if (hits[mid] < first) {
        low = mid + 1;
      } else {
        high = mid;
      }
    }
    offsets[w] = low;
    // The last change of the list with this source: changes[last].source == source < [high].
    std::uint32_t last = w;
    high = list == 0U ? lists.own : lists.all;
    while (high - last > 1U) {
      const std::uint32_t mid = last + ((high - last) >> 1U);
      if (lists.changes[mid].source == source) {
        last = mid;
      } else {
        high = mid;
      }
    }
    in_row[w] = last - (list == 0U ? 0U : lists.own);
  }
};

// ------------------------------------------------------------------------------------------------
// The plan: what the walks of an update would cost
// ------------------------------------------------------------------------------------------------

/**
 * @brief The plan: the first hops of every change of the batch on G_t, one call per change.
 * @tparam rows_t A rows type.
 */
template <typename rows_t>
struct lean_plan_first_hops {
  using sums_type = lean_sum;  ///< all first hops

  rows_t rows;                     ///< G_t
  std::uint32_t vertex_count;      ///< its vertices; an insertion may name a later one
  const device_edge* changes;      ///< the deletions, then the insertions
  unsigned long long* first_hops;  ///< out: d+(t) per change

  /// @brief One change. @param[in] w Its position in both lists. @param[in,out] sum The sum.
  __device__ __forceinline__ void operator()(const std::uint32_t w, lean_sum& sum) const {
    const device_edge change = changes[w];
    const unsigned long long hops =
        change.source != change.target && change.target < vertex_count
            ? static_cast<unsigned long long>(rows.row(change.target).length())
            : 0ULL;
    first_hops[w] = hops;
    sum.value += hops;
  }
};

/**
 * @brief The plan: the second hops of every pair (change, first hop) on G_t, one call per pair.
 * @tparam rows_t A rows type.
 */
template <typename rows_t>
struct lean_plan_second_hops {
  using sums_type = lean_sum;  ///< all second hops

  rows_t rows;                 ///< G_t
  const device_edge* changes;  ///< the deletions, then the insertions

  /**
   * @brief One pair.
   * @param[in]     w   The change.
   * @param[in]     j   The first hop is the j-th neighbour of t.
   * @param[in,out] sum The thread's sum.
   */
  __device__ __forceinline__ void operator()(const std::uint32_t w, const unsigned long long j,
                                             const unsigned long long /*index*/,
                                             lean_sum& sum) const {
    const auto e =
        rows.row(changes[w].target).begin + static_cast<typename rows_t::position_type>(j);
    sum.value += rows.row(rows.id(e)).length();
  }
};

}  // namespace dyng::detail
