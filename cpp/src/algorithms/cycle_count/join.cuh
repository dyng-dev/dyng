// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
// Derived from CycleEnumeration-GPU@0a976ad:src/dynamic/update_cuda_kernel.cu (closes_owned: the
// ownership rule)
/**
 * @file join.cuh
 * @brief What the lean engine of cycle_count counts: the cycles that one change owns, one functor
 *        per length, over any rows type of util/row_access.cuh.
 *
 * Only CUDA translation units include this header; lean_engine.cu launches the functors.
 *
 * For a changed edge s -> t (the *anchor*, with its position w in the sorted change list of the
 * pass) the cycles of the pass's graph through it are
 *
 * | Length | The cycle | What is enumerated | What is looked up |
 * |---|---|---|---|
 * | 2 | s -> t -> s | - | s in N+(t) |
 * | 3 | s -> t -> a -> s | a in N+(t) | s in N+(a) |
 * | 4 | s -> t -> a -> b -> s | a in N+(t), b in N+(a) | s in N+(b) |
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
 * first and the marks of the walked edges are read only for a walk that closes.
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
    if (!rows.marked(e)) {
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
// The functors. One call per change: (position, sums). One call per element of a group:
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
