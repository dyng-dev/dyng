// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file lean_engine.hpp
 * @brief The lean engine of cycle_count (engine::lean on cuda; ADR 0122) as the problem's hooks
 *        call it: its limit, its internal knobs, its counters, its workspace and the four functions
 *        of an update. No CUDA header is needed to include it.
 *
 * The engine counts the cycles through each changed edge s -> t by joining neighbour lists, one
 * kernel per length, instead of searching paths with one persistent kernel as engine::fused does.
 * It stores nothing between updates, and its scratch does not grow with the length bound. The
 * counts are the same integers. An update calls, in this order:
 *
 *     begin  (on G_t)      clears the counts, plans the work and chooses the path
 *     minus  (on G_t)      the scan for both passes, the cycles through the deleted edges
 *     -- the commit --
 *     plus   (on G_{t+1})  the cycles through the inserted edges
 *     end                  copies both histograms to the host
 *
 * The last edge of a cycle is found in one of two ways, which give the same counts: by walks from t
 * along the out-edges, or by joins of the out-rows with N-(s), the in-neighbours of the source,
 * that one scan of all edges collects for the whole batch. begin() takes the cheaper one.
 *
 * The device side is in join.cuh (what is counted) and lean_engine.cu (how it is launched).
 */
#pragma once

#include "framework/scratch_buffer.hpp"
#include "framework/workspace.hpp"

#include <dyng/core/buffer.hpp>
#include <dyng/core/resources.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace dyng::detail {

template <typename edge_t>
struct cycle_device_graph;  // problem.hpp

/// The longest cycle the lean engine counts: it has one join per length.
inline constexpr int cycle_count_lean_max_length = 4;

/**
 * @brief How the lean engine finds the last edge of a cycle.
 */
enum class cycle_count_lean_path : std::uint8_t {
  automatic,     ///< the engine decides, from the work that begin() plans
  walk,          ///< walk from t along the out-edges and look the edge to s up in the last row
  scan,          ///< one scan of G_t collects N-(s) for the sources s of both passes; join with it
  scan_per_pass  ///< the same with a scan of its own graph for each pass and each group of sources
};

/**
 * @brief The internal knobs of the lean engine. Not public, and none of them changes a count: the
 *        tests set them (cycle_count_state::lean_knobs) so that every split of the work also runs
 *        on small graphs.
 */
struct cycle_count_lean_knobs {
  cycle_count_lean_path path = cycle_count_lean_path::automatic;  ///< how the last edge is found
  /// The hits that the buffer of a new workspace holds; >= 1. If a scan finds more, the buffer
  /// grows and the scan is repeated. The buffer is pooled, so later updates find it large enough.
  std::uint64_t first_hits = 256U << 10;
  /// The hits that one scan should keep at most (20 bytes each); >= 1. For more of them the sources
  /// are served in groups, by one scan per pass and group (scan_per_pass). A single source is never
  /// divided, so the buffer still grows for one with more hits.
  std::uint64_t max_hits = 64U << 20;
  std::uint32_t hub_entries = 1024;  ///< longer rows are scanned in pieces of this size; >= 1
  /// Pairs (change, first hop) that are expanded and kept in memory at a time (length 4); >= 1.
  std::uint32_t pair_chunk = 4U << 20;
  std::uint64_t walk_chunk = 16U << 20;  ///< walks, or elements of joins, per kernel launch; >= 1
};

/**
 * @brief What the last lean update did (for its budget and for the tests).
 */
struct cycle_count_lean_counters {
  /// The path that ran (automatic: no lean update ran yet; walk at a bound of 2, which needs
  /// neither).
  cycle_count_lean_path path = cycle_count_lean_path::automatic;
  /// The hops of the walks from all changes on G_t: the sum of d+(t), at a bound of 4 also of d+(a)
  /// for every a in N+(t). 0 if nothing had to be decided (a forced path, or a bound of 2).
  std::uint64_t planned_walks = 0;
  std::int64_t scans = 0;   ///< scans of all entries of a graph, repeated ones included
  std::int64_t groups = 0;  ///< scan_per_pass: groups of sources that were counted, both passes
  std::uint64_t hits = 0;   ///< in-neighbours that were collected and joined, both passes
  std::uint64_t hub_pieces = 0;  ///< pieces of the rows above hub_entries, all scans
  std::int64_t pair_chunks = 0;  ///< chunks of pairs that were expanded (length 4), both passes
  /// Launches over the walks, or the elements of the joins, of the bound's length, both passes.
  std::int64_t walk_chunks = 0;
  std::int64_t extra_syncs = 0;  ///< host synchronizations beyond cycle_count_lean_host_syncs()
};

/**
 * @brief Whether an update walks: the rule of cycle_count_lean_path::automatic. The choice never
 *        changes a count.
 *
 * A walk costs a search in a row for each of the `planned_walks`, a scan one look at each edge of
 * the graph, which the rule takes to be 25 times cheaper. A scan also has a fixed cost, so a small
 * amount of work is always walked. The two numbers come from an earlier implementation, measured on
 * one card; they are not tuned for this one.
 * @param[in] planned_walks cycle_count_lean_counters::planned_walks.
 * @param[in] edges         The edges of G_t.
 * @return true to walk, false to scan.
 */
[[nodiscard]] constexpr bool cycle_count_lean_walks(std::uint64_t planned_walks,
                                                    std::uint64_t edges) noexcept {
  return planned_walks < edges / 25U + 200000U;
}

/**
 * @brief The host synchronizations of an update that needs every step once: one scan whose hits fit
 *        the buffer, and pairs that fit one chunk. What an update repeats or splits comes on top
 *        (cycle_count_lean_counters::extra_syncs).
 *
 * Always: the staging of the change lists 1 (the framework's under set semantics, the workspace's
 * own otherwise) and the copy of both histograms 1. From length 3 on: the planned walks 1, the
 * number of hits 1, and for each pass the number of its pairs, or of the elements of its joins, 2.
 * From length 4 on: for each pass the number of walks or elements behind the pairs 2. A walk has no
 * hits to count and a forced path plans nothing, so they make one less each.
 * @param[in] length The length bound of the update.
 * @return The most that such an update makes.
 */
[[nodiscard]] constexpr std::int64_t cycle_count_lean_host_syncs(int length) noexcept {
  return 2 + (length > 2 ? 4 : 0) + (length > 3 ? 2 : 0);
}

/**
 * @brief One update as the lean engine sees it: the normalized batch, the bound and the knobs, and
 *        what the engine reports back.
 */
struct cycle_count_lean_update {
  /// The deletions, then the insertions, as (source, target) pairs on the device; each list is
  /// sorted by (source, target) and has no repeats. A position in a list is a change's id.
  const std::uint32_t* changes = nullptr;
  std::uint32_t deletions = 0;         ///< length of the first list
  std::uint32_t insertions = 0;        ///< length of the second list
  std::int64_t vertices = 0;           ///< every id in the lists and in both graphs is below it
  int length = 2;                      ///< the length bound (2 to cycle_count_lean_max_length)
  cycle_count_lean_knobs knobs;        ///< the knobs of the result
  cycle_count_lean_counters counters;  ///< written by begin(), minus() and plus()
  /// The hits of the deletions and of the insertions, if the scan for both passes found too many of
  /// them (minus() writes it); 0: not known.
  std::uint64_t known_hits[2] = {0, 0};
};

/**
 * @brief Scratch of the lean engine, leased from the workspace pool of the resources handle for one
 *        update (ADR 0015).
 * @tparam edge_t Edge offset type.
 */
template <typename edge_t>
struct cycle_count_lean_workspace final : pooled_workspace {
  scratch_buffer<std::int32_t> marks;             ///< own marks: a change id per entry of the graph
  scratch_buffer<unsigned long long> first_hops;  ///< per change its first hops, then their scan
  scratch_buffer<std::uint32_t> pair_change;      ///< per pair of a chunk: the change
  scratch_buffer<std::uint32_t> pair_vertex;      ///< per pair of a chunk: the first hop
  scratch_buffer<unsigned long long> second_hops;    ///< per pair its second hops, then their scan
  scratch_buffer<std::uint32_t> wanted;              ///< two bits per vertex: is it a source
  scratch_buffer<unsigned long long> hits;           ///< the hits of a scan
  scratch_buffer<unsigned long long> hits_sorted;    ///< the second buffer of their sort
  scratch_buffer<unsigned long long> hub_pieces;     ///< pieces of long rows: (row, number)
  scratch_buffer<unsigned long long> scan_counters;  ///< hits, hits of list 0, pieces, next row
  /// The collected in-neighbours, per entry the vertex and its mark. A scan for both passes fills
  /// this array and the next two before the commit, and the insertion pass reads them after it.
  scratch_buffer<std::uint32_t> in_entries;
  scratch_buffer<std::uint32_t> in_offsets;   ///< their rows, one per change
  scratch_buffer<std::uint32_t> in_row;       ///< per change the row of its source
  scratch_buffer<unsigned long long> totals;  ///< both histograms, then the planned walks
  scratch_buffer<unsigned char> scan_temp;    ///< CUB scratch
  buffer<unsigned long long> host_totals;     ///< pinned: read-back of `totals` and of sums

  /**
   * @brief The memory held.
   * @return Bytes of every buffer.
   */
  [[nodiscard]] std::size_t bytes() const noexcept override {
    return marks.bytes() + first_hops.bytes() + pair_change.bytes() + pair_vertex.bytes() +
           second_hops.bytes() + wanted.bytes() + hits.bytes() + hits_sorted.bytes() +
           hub_pieces.bytes() + scan_counters.bytes() + in_entries.bytes() + in_offsets.bytes() +
           in_row.bytes() + totals.bytes() + scan_temp.bytes() +
           host_totals.size() * sizeof(unsigned long long);
  }
};

/**
 * @brief Start an update: clear both histograms and choose the path. If the knobs leave it to the
 *        engine, plan the walks first (stage cycle_count.lean_plan; one host synchronization).
 * @tparam edge_t Edge offset type.
 * @param[in]     res    Resources of the CUDA backend.
 * @param[in]     graph  The resident G_t.
 * @param[in,out] update The update; its counters are reset and `path` and `planned_walks` set.
 * @param[in,out] ws     The workspace.
 */
template <typename edge_t>
void cycle_count_lean_begin(const resources& res, const cycle_device_graph<edge_t>& graph,
                            cycle_count_lean_update& update,
                            cycle_count_lean_workspace<edge_t>& ws);

/**
 * @brief The deletion pass: the cycles of G_t through the deleted edges, each counted once, for the
 *        deleted edge with the smallest id on it (stage cycle_count.lean_count).
 *
 * On the path `scan` it first scans G_t for the sources of both lists (stages
 * cycle_count.lean_scan and cycle_count.lean_gather), also if nothing is deleted. If there are more
 * than `max_hits` hits, it changes the path to `scan_per_pass`.
 *
 * `marks` holds, per entry of `graph`, the id of the deletion stored there or no_change_id;
 * nullptr: the engine marks its changes itself (stage cycle_count.lean_marks).
 * @tparam edge_t Edge offset type.
 * @param[in]     res    Resources of the CUDA backend.
 * @param[in]     graph  The resident G_t.
 * @param[in]     marks  The deletion marks, or nullptr.
 * @param[in,out] update The update (begin() has run).
 * @param[in,out] ws     The workspace.
 */
template <typename edge_t>
void cycle_count_lean_minus(const resources& res, const cycle_device_graph<edge_t>& graph,
                            const std::int32_t* marks, cycle_count_lean_update& update,
                            cycle_count_lean_workspace<edge_t>& ws);

/**
 * @brief The insertion pass: the cycles of G_{t+1} through the inserted edges, as
 *        cycle_count_lean_minus(). On the path `scan` it reads the in-neighbours that minus() left
 *        in `ws`; no other update may use the workspace in between.
 * @tparam edge_t Edge offset type.
 * @param[in]     res    Resources of the CUDA backend.
 * @param[in]     graph  The resident G_{t+1}.
 * @param[in]     marks  The ids of the insertions per entry (device_graph::insertion_ids of a batch
 *                       merged on the device), or nullptr.
 * @param[in,out] update The update (begin() has run).
 * @param[in,out] ws     The workspace.
 */
template <typename edge_t>
void cycle_count_lean_plus(const resources& res, const cycle_device_graph<edge_t>& graph,
                           const std::int32_t* marks, cycle_count_lean_update& update,
                           cycle_count_lean_workspace<edge_t>& ws);

/**
 * @brief Copy both histograms to the host (synchronizes the stream).
 * @tparam edge_t Edge offset type.
 * @param[in]     res     Resources of the CUDA backend.
 * @param[in]     update  The update.
 * @param[in,out] ws      The workspace.
 * @param[out]    removed removed[len] for len <= update.length (resized to update.length + 1).
 * @param[out]    added   added[len] for len <= update.length (resized to update.length + 1).
 */
template <typename edge_t>
void cycle_count_lean_end(const resources& res, const cycle_count_lean_update& update,
                          cycle_count_lean_workspace<edge_t>& ws,
                          std::vector<std::uint64_t>& removed, std::vector<std::uint64_t>& added);

}  // namespace dyng::detail
