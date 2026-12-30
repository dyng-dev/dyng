// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
// Derived from CycleEnumeration-GPU@0a976ad:src/dynamic/update_cuda_kernel.cu (mark_owners_kernel)
/**
 * @file lean_engine.cu
 * @brief The lean engine of cycle_count (lean_engine.hpp): the kernels that run the functors of
 *        join.cuh, and the driver that cuts their work into chunks.
 *
 * **The kernels.** lean_each_kernel calls a functor once per change and adds up what it counts;
 * lean_for_kernel does the same for a functor that only writes. lean_flat_kernel calls one per
 * element of variable-sized groups (the first hops of the changes, the second hops of the pairs,
 * the elements of the joins): the groups' sizes are prefix-summed, and the elements, numbered
 * through all groups, are dealt to warps in pieces of a fixed size, so a hub does not hold up its
 * warp. The three kernels of the scan run the collector of join.cuh over the rows of a graph, over
 * the pieces of its long rows and over the inserted edges.
 *
 * **Walks, with a bound of 4.** Per change: length 2, and d+(t). Prefix sum. The pairs (change,
 * first hop) come in chunks of at most `pair_chunk`; for each chunk the pairs are written with
 * d+(a), and length 3 is counted on the way. Prefix sum. The walks behind the chunk come in
 * launches of at most `walk_chunk`, which bounds the run time of one kernel and needs no memory.
 * With a bound of 3 the pairs are the walks and nothing is stored.
 *
 * **Joins.** The steps are the same, but the last edge comes from N-(s): with a bound of 4 a pair
 * has as many elements as the shorter one of N+(a) and N-(s), with a bound of 3 a change has as
 * many as the shorter one of N+(t) and N-(s).
 *
 * **A bound of 5.** Both sides of a change have first hops, N+(t) and N-(s), so the pairs are
 * numbered by change and side. The pairs of a chunk are written with their half paths and with the
 * elements of length 4, and length 3 is counted on the way. A chunk holds whole changes, as many as
 * have `pair_chunk` pairs together. The tables of its changes lie one after the other in an array of
 * `table_slots` slots: one launch fills them with the half paths of the smaller side of each change,
 * and one looks up those of the other side. If the tables do not fit, the changes take turns, and a
 * change whose table alone is too large is counted in parts, one per interval of middle vertices.
 *
 * **The in-rows** of a bound of 5 are made by the kernels of the scan, which go through the graph
 * twice: once to count the in-degrees, whose prefix sum gives the ends of the rows, and once to fill
 * the rows from their ends.
 *
 * **The scan.** Every source of a change gets a bit in an array of two bits per vertex (one for
 * each list of changes). Warps take rows of the graph from a shared counter, look the bit of every
 * neighbour up, and append the hits behind an atomic cursor. Rows longer than `hub_entries` are
 * listed in pieces, which a second kernel deals to warps. The sorted hits are the rows N-(s). The
 * cursor also counts the hits that found no room; then the buffer grows and the scan is repeated. A
 * list with more than `max_hits` hits is served by several scans, each for the sources whose hash
 * falls into one group.
 *
 * **Memory.** 16 bytes per pair of one chunk, 8 bytes per change, and 4 bytes per edge if the graph
 * brings no marks. A scan adds 2 bits per vertex, 20 bytes per hit, 8 bytes per change and 8 bytes
 * per piece of a long row. An array that has to grow gets half as much again as headroom, so the
 * three arrays of the hits take up to 30 bytes per hit. A bound of 5 needs 32 bytes per pair of one
 * chunk, 40 per change and 24 more if the tables are divided, 4 bytes per edge and one offset per
 * vertex for the in-rows, and 8 bytes per slot of the tables.
 *
 * The host waits for the number of hits and for the total of each prefix sum, to know how many
 * launches follow (cycle_count_lean_host_syncs() counts those waits).
 */
#include "algorithms/cycle_count/join.cuh"
#include "algorithms/cycle_count/lean_engine.hpp"
#include "algorithms/cycle_count/problem.hpp"
#include "core/budget_counters.hpp"
#include "core/cuda_runtime.hpp"
#include "core/resources_access.hpp"
#include "graph/device_graph.hpp"
#include "util/cuda_check.hpp"
#include "util/device_csr.cuh"
#include "util/kernel_registry.hpp"
#include "util/row_access.cuh"

#include <dyng/core/error.hpp>
#include <dyng/core/profiler.hpp>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace dyng::detail {

namespace {

constexpr unsigned int lean_block_size = 128;  ///< threads of a block: 4 warps
constexpr unsigned int lean_warps_per_block = lean_block_size / 32;
constexpr unsigned long long lean_piece = 256;    ///< elements a warp takes at a time
constexpr std::uint64_t lean_flat_blocks = 1024;  ///< at most that many blocks take pieces
constexpr std::uint32_t lean_scan_rows = 64;      ///< rows a warp takes at a time
constexpr std::uint64_t lean_scan_blocks = 768;   ///< at most that many blocks scan
constexpr std::uint32_t lean_most_groups = 4096;  ///< at most that many groups of sources

/// Entries of one pass in `totals`: the counts of length 0 to the longest one.
constexpr std::size_t lean_slot = cycle_count_lean_max_length + 1;
/// `totals`: the deletion pass, the insertion pass, the planned walks.
constexpr std::size_t lean_totals = 2 * lean_slot + 1;

/// Entries of `scan_counters`; the first lean_scan_results of them are read back.
enum lean_scan_counter : std::uint8_t {
  lean_at_hits,        ///< the hits of both lists, also those without room
  lean_at_own,         ///< those of list 0 (without those of the inserted edges, which are list 1)
  lean_at_pieces,      ///< the pieces of the long rows
  lean_at_row,         ///< the next row that a warp takes
  lean_scan_counters,  ///< how many counters there are
  lean_scan_results = 3  ///< how many the host reads
};

/// The most numbers that the host reads at a time, apart from the histograms and whole arrays.
constexpr std::size_t lean_most_results = 4;

// ---- kernels -----------------------------------------------------------------------------------

/// body(i, sums) for every i < count; the sums are added to `sums_out`.
template <typename body_t>
__global__ void lean_each_kernel(const std::uint32_t count, const body_t body,
                                 unsigned long long* sums_out) {
  typename body_t::sums_type sums;
  sums.clear();
  const std::uint64_t stride = std::uint64_t{gridDim.x} * blockDim.x;
  for (std::uint64_t i = std::uint64_t{blockIdx.x} * blockDim.x + threadIdx.x; i < count;
       i += stride) {
    body(static_cast<std::uint32_t>(i), sums);
  }
  sums.flush(sums_out);
}

/// body(i) for every i < count.
template <typename body_t>
__global__ void lean_for_kernel(const unsigned long long count, const body_t body) {
  const unsigned long long stride = static_cast<unsigned long long>(gridDim.x) * blockDim.x;
  for (unsigned long long i =
           static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += stride) {
    body(i);
  }
}

/// The last group in [low, high) that begins at or before `element` (low does).
__device__ __forceinline__ std::uint32_t lean_group_of(const unsigned long long* offsets,
                                                       std::uint32_t low, std::uint32_t high,
                                                       const unsigned long long element) {
  while (high - low > 1) {
    const std::uint32_t mid = low + ((high - low) >> 1);
    if (__ldg(offsets + mid) <= element) {
      low = mid;
    } else {
      high = mid;
    }
  }
  return low;
}

/// body(group, index in the group, element - first, sums) for every element of [first, last) that
/// exists: group g has the elements [offsets[g], offsets[g + 1]), and there are offsets[groups].
/// Two lanes find the groups at both ends of a piece, so the search of an element is short.
template <typename body_t>
__global__ void lean_flat_kernel(const unsigned long long* offsets, const std::uint32_t groups,
                                 const unsigned long long first, const unsigned long long last,
                                 const body_t body, unsigned long long* sums_out) {
  typename body_t::sums_type sums;
  sums.clear();
  const unsigned long long total = __ldg(offsets + groups);
  const unsigned long long end = last < total ? last : total;
  const unsigned int lane = threadIdx.x & 31U;
  const unsigned long long stride =
      static_cast<unsigned long long>(gridDim.x) * lean_warps_per_block;
  for (unsigned long long piece =
           static_cast<unsigned long long>(blockIdx.x) * lean_warps_per_block + threadIdx.x / 32U;
       first + piece * lean_piece < end; piece += stride) {
    const unsigned long long begin = first + piece * lean_piece;
    const unsigned long long stop = begin + lean_piece < end ? begin + lean_piece : end;
    std::uint32_t bound = 0;
    if (lane == 0U) {
      bound = lean_group_of(offsets, 0, groups, begin);
    } else if (lane == 31U) {
      bound = lean_group_of(offsets, 0, groups, stop - 1);
    }
    const std::uint32_t lowest = __shfl_sync(0xffffffffU, bound, 0);
    const std::uint32_t highest = __shfl_sync(0xffffffffU, bound, 31);
    for (unsigned long long element = begin + lane; element < stop; element += 32) {
      const std::uint32_t group = lean_group_of(offsets, lowest, highest + 1, element);
      body(group, element - __ldg(offsets + group), element - first, sums);
    }
  }
  sums.flush(sums_out);
}

/// The scan of the rows [0, vertex_count): the collector takes the rows of at most `hub_entries`
/// entries, and the longer ones are listed in pieces (row, number).
template <typename collector_t>
__global__ void lean_scan_kernel(const collector_t collector, const std::uint32_t vertex_count,
                                 const std::uint32_t hub_entries, unsigned long long* pieces,
                                 unsigned long long* counters) {
  const unsigned int lane = threadIdx.x & 31U;
  lean_sum own;
  own.clear();
  while (true) {
    unsigned long long next =
        lane == 0U
            ? atomicAdd(counters + lean_at_row, static_cast<unsigned long long>(lean_scan_rows))
            : 0ULL;
    next = __shfl_sync(0xffffffffU, next, 0);
    if (next >= vertex_count) {
      break;
    }
    const auto stop = static_cast<std::uint32_t>(
        next + lean_scan_rows < vertex_count ? next + lean_scan_rows : vertex_count);
    for (auto v = static_cast<std::uint32_t>(next); v < stop; ++v) {
      const auto range = collector.rows.row(v);
      if (range.length() <= hub_entries) {
        collector.collect(lane, v, range, own);
        continue;
      }
#if defined(DYNG_MUTATION_CUDA_LEAN_HUB_TAIL_DROPPED)
      const std::uint32_t number = 1;  // the rest of a long row is forgotten
#else
      const std::uint32_t number =
          (static_cast<std::uint32_t>(range.length()) - 1U) / hub_entries + 1U;
#endif
      unsigned long long at =
          lane == 0U ? atomicAdd(counters + lean_at_pieces, static_cast<unsigned long long>(number))
                     : 0ULL;
      at = __shfl_sync(0xffffffffU, at, 0);
      for (std::uint32_t piece = lane; piece < number; piece += 32U) {
        pieces[at + piece] = (static_cast<unsigned long long>(v) << 32U) | piece;
      }
    }
  }
  own.flush(counters + lean_at_own);
}

/// The scan of the pieces that lean_scan_kernel listed.
template <typename collector_t>
__global__ void lean_scan_pieces_kernel(const collector_t collector,
                                        const std::uint32_t hub_entries,
                                        const unsigned long long* pieces,
                                        unsigned long long* counters) {
  using position_type = typename collector_t::position_type;
  const unsigned int lane = threadIdx.x & 31U;
  const unsigned long long number = counters[lean_at_pieces];
  const unsigned long long stride =
      static_cast<unsigned long long>(gridDim.x) * lean_warps_per_block;
  lean_sum own;
  own.clear();
  for (unsigned long long i =
           static_cast<unsigned long long>(blockIdx.x) * lean_warps_per_block + threadIdx.x / 32U;
       i < number; i += stride) {
    const unsigned long long piece = __ldg(pieces + i);
    const auto v = static_cast<std::uint32_t>(piece >> 32U);
    auto range = collector.rows.row(v);
    range.begin += static_cast<position_type>(static_cast<std::uint32_t>(piece)) * hub_entries;
    if (range.length() > hub_entries) {
      range.end = range.begin + hub_entries;
    }
    collector.collect(lane, v, range, own);
  }
  own.flush(counters + lean_at_own);
}

/// The inserted edges u -> s whose head wants the kept graph, as marked hits of list 1. The warps
/// go through the edges as one, so that they append together.
template <typename rows_t>
__global__ void lean_scan_insertions_kernel(const lean_collector<rows_t> collector,
                                            const device_edge* insertions,
                                            const std::uint32_t count) {
  const unsigned int lane = threadIdx.x & 31U;
  const std::uint64_t stride = std::uint64_t{gridDim.x} * blockDim.x;
  for (std::uint64_t first = std::uint64_t{blockIdx.x} * blockDim.x + (threadIdx.x - lane);
       first < count; first += stride) {
    device_edge edge;
    bool kept = false;
    if (first + lane < count) {
      edge = insertions[first + lane];
      kept = (collector.wanted.of(edge.target) & lean_want_kept) != 0U;
    }
    collector.append(lane, false, kept, edge.target, edge.source, true);
  }
}

/// marks[position of change w] = w (mark_owners_kernel, on a rows type).
template <typename rows_t>
__global__ void lean_mark_kernel(const rows_t rows, const device_edge* changes,
                                 const std::uint32_t count, std::int32_t* marks) {
  const std::uint64_t stride = std::uint64_t{gridDim.x} * blockDim.x;
  for (std::uint64_t w = std::uint64_t{blockIdx.x} * blockDim.x + threadIdx.x; w < count;
       w += stride) {
    const device_edge change = changes[w];
    typename rows_t::position_type e;
    // The rows are those of the pass, so `all` is its graph; which pass it is does not matter.
    if (row_find<row_pass::deletion, row_view::all>(rows, change.source, change.target, e)) {
      marks[e] = static_cast<std::int32_t>(w);
    }
  }
}

// ---- host helpers ------------------------------------------------------------------------------

cudaStream_t native(const resources& res) noexcept {
  return static_cast<cudaStream_t>(res.stream().get());
}

/// Blocks of a kernel with one thread per element and a grid stride.
unsigned int each_grid(const std::uint64_t count) {
  const std::uint64_t blocks = (count + lean_block_size - 1) / lean_block_size;
  return static_cast<unsigned int>(std::clamp<std::uint64_t>(blocks, 1, 1U << 20));
}

template <typename body_t>
void launch_each(const resources& res, const std::uint32_t count, const body_t& body,
                 unsigned long long* sums) {
  lean_each_kernel<body_t>
      <<<each_grid(count), lean_block_size, 0, native(res)>>>(count, body, sums);
  DYNG_CHECK_KERNEL(native(res));
}

template <typename body_t>
void launch_for(const resources& res, const std::uint64_t count, const body_t& body) {
  lean_for_kernel<body_t><<<each_grid(count), lean_block_size, 0, native(res)>>>(count, body);
  DYNG_CHECK_KERNEL(native(res));
}

/// Every element of the groups: the kernel clips it at the last one, which the host need not know.
constexpr unsigned long long lean_to_the_end = std::numeric_limits<unsigned long long>::max();

template <typename body_t>
void launch_flat(const resources& res, const unsigned long long* offsets,
                 const std::uint32_t groups, const unsigned long long first,
                 const unsigned long long last, const body_t& body, unsigned long long* sums) {
  constexpr std::uint64_t per_block = lean_warps_per_block * lean_piece;
  const std::uint64_t blocks = (last - first) / per_block + 1;
  lean_flat_kernel<body_t>
      <<<static_cast<unsigned int>(std::min(blocks, lean_flat_blocks)), lean_block_size, 0,
         native(res)>>>(offsets, groups, first, last, body, sums);
  DYNG_CHECK_KERNEL(native(res));
}

/// Replace values[0..count) by the sums before them, and values[count] by the sum of all.
template <typename edge_t>
void prefix_sum(const resources& res, unsigned long long* values, const std::uint32_t count,
                cycle_count_lean_workspace<edge_t>& ws) {
  const cudaStream_t stream = native(res);
  const std::size_t entries = std::size_t{count} + 1;
  DYNG_CUDA_TRY(cudaMemsetAsync(values + count, 0, sizeof(unsigned long long), stream));
  std::size_t bytes = 0;
  DYNG_CUDA_TRY(cub::DeviceScan::ExclusiveSum(nullptr, bytes, values, values, entries, stream));
  unsigned char* temp = ws.scan_temp.reserve_with_headroom(res, std::max<std::size_t>(bytes, 1));
  DYNG_CUDA_TRY(cub::DeviceScan::ExclusiveSum(temp, bytes, values, values, entries, stream));
}

/// Copy `count` numbers of the device, at most lean_most_results, to the host (synchronizes the
/// stream).
template <typename edge_t>
const unsigned long long* read_back(const resources& res, const unsigned long long* values,
                                    const std::size_t count,
                                    cycle_count_lean_workspace<edge_t>& ws) {
  unsigned long long* host = ws.host_totals.data() + lean_totals;
  DYNG_CUDA_TRY(cudaMemcpyAsync(host, values, count * sizeof(unsigned long long),
                                cudaMemcpyDeviceToHost, native(res)));
  DYNG_CUDA_TRY(cudaStreamSynchronize(native(res)));
  note_host_sync();  // the update's budget (I9) counts it
  return host;
}

/// Copy single numbers of the device to the host, together (synchronizes the stream once).
template <std::size_t count, typename edge_t>
const unsigned long long* read_back_each(const resources& res,
                                         const unsigned long long* const (&values)[count],
                                         cycle_count_lean_workspace<edge_t>& ws) {
  static_assert(count <= lean_most_results, "host_totals has no room for more");
  unsigned long long* host = ws.host_totals.data() + lean_totals;
  for (std::size_t i = 0; i < count; ++i) {
    DYNG_CUDA_TRY(cudaMemcpyAsync(host + i, values[i], sizeof(unsigned long long),
                                  cudaMemcpyDeviceToHost, native(res)));
  }
  DYNG_CUDA_TRY(cudaStreamSynchronize(native(res)));
  note_host_sync();  // the update's budget (I9) counts it
  return host;
}

/// Copy a whole array of the device to the host (synchronizes the stream). Only a division of the
/// work that depends on every change needs it, so the fixed number of the bound has none of its
/// waits: the one for the copy, and one more if a smaller array of an earlier call is replaced.
const unsigned long long* read_array(const resources& res, const unsigned long long* values,
                                     const std::size_t count, buffer<unsigned long long>& host,
                                     cycle_count_lean_counters& counters) {
  if (host.size() < count) {
    note_reservation();  // a deliberate growth of a reusable array (I9)
#if !defined(DYNG_MUTATION_CUDA_LEAN_RELEASE_NOT_COUNTED)
    // Pinned memory waits for the stream before it is freed, and the budget counts that too.
    counters.extra_syncs += host.size() > 0 ? 1 : 0;
#endif
    host = buffer<unsigned long long>();
    host = buffer<unsigned long long>(count + count / 2, res.stream(),
                                      resources_access::staging_memory(res), res.device());
  }
  DYNG_CUDA_TRY(cudaMemcpyAsync(host.data(), values, count * sizeof(unsigned long long),
                                cudaMemcpyDeviceToHost, native(res)));
  DYNG_CUDA_TRY(cudaStreamSynchronize(native(res)));
  note_host_sync();  // the update's budget (I9) counts it
  ++counters.extra_syncs;
  return host.data();
}

/// Room for `count` entries of an array that never needs more than `limit`: headroom as in
/// scratch_buffer::reserve_with_headroom, but not beyond the limit.
template <typename value_t>
value_t* reserve_up_to(const resources& res, scratch_buffer<value_t>& array,
                       const std::uint64_t count, const std::uint64_t limit) {
  const std::uint64_t wanted =
      count <= array.capacity() ? count : std::max(count, std::min(limit, count + count / 2));
  return array.reserve(res, static_cast<std::size_t>(wanted));
}

/// fn(first, last) for consecutive ranges of at most `chunk` elements that cover [0, total).
template <typename fn_t>
void for_each_chunk(const std::uint64_t total, const std::uint64_t chunk, fn_t&& fn) {
  for (std::uint64_t first = 0; first < total; first += chunk) {
#if defined(DYNG_MUTATION_CUDA_LEAN_LAST_CHUNK_DROPPED)
    if (first > 0 && total - first <= chunk) {
      return;  // the last of several chunks is forgotten
    }
#endif
    fn(first, first + std::min(chunk, total - first));
  }
}

/// The rows of a resident graph for a pass, with its marks.
template <typename edge_t>
using lean_rows = marked_compact_rows<device_vertex, device_offset_t<edge_t>>;
/// The rows of a resident graph of which only the entries are read.
template <typename edge_t>
using lean_plain_rows = compact_rows<device_vertex, device_offset_t<edge_t>>;

template <typename edge_t>
lean_plain_rows<edge_t> plain_rows(const cycle_device_graph<edge_t>& graph) {
  return {reinterpret_cast<const device_offset_t<edge_t>*>(graph.offsets),
          reinterpret_cast<const device_vertex*>(graph.neighbors)};
}

/// The marks of a pass whose graph brings none (weights, other batch semantics, a graph uploaded
/// after the batch).
template <row_pass pass, typename edge_t>
const std::int32_t* make_marks(const resources& res, const cycle_device_graph<edge_t>& graph,
                               const device_edge* changes, const std::uint32_t count,
                               cycle_count_lean_workspace<edge_t>& ws) {
  static_assert(row_no_change_id == 0x7f7f7f7f, "the marks are cleared bytewise");
  const scoped_stage stage(res, "cycle_count.lean_marks");
  const auto entries = static_cast<std::size_t>(std::max<std::int64_t>(graph.edge_count, 1));
  std::int32_t* marks = ws.marks.reserve(res, entries);
  DYNG_CUDA_TRY(cudaMemsetAsync(marks, 0x7f, sizeof(std::int32_t) * entries, native(res)));
#if defined(DYNG_MUTATION_CUDA_LEAN_NO_MARKS_AFTER_HOST_COMMIT)
  if constexpr (pass == row_pass::insertion) {
    return marks;  // nobody owns the inserted edges of an uploaded graph
  }
#endif
  lean_mark_kernel<<<each_grid(count), lean_block_size, 0, native(res)>>>(plain_rows(graph),
                                                                          changes, count, marks);
  DYNG_CHECK_KERNEL(native(res));
  return marks;
}

/// What a pass repeated, for the synchronizations it makes beyond the fixed number.
struct lean_repeats {
  std::int64_t totals = 0;  ///< prefix sums over the changes whose total was read
  std::int64_t chunks = 0;  ///< chunks of pairs, one total each
};

/// The pairs in chunks, and the elements behind the pairs of each chunk: `expand` writes the pairs
/// and counts length 3, `last` counts length 4 (the walks and the joins do the same here).
template <typename expand_t, typename last_t, typename edge_t>
void count_over_pairs(const resources& res, const unsigned long long* first_hops,
                      const std::uint32_t changes, const std::uint64_t pairs, expand_t expand,
                      last_t last, unsigned long long* counts, cycle_count_lean_update& update,
                      lean_repeats& repeats, cycle_count_lean_workspace<edge_t>& ws) {
  const std::uint64_t pair_chunk = update.knobs.pair_chunk;
  const std::uint64_t room = std::min(pairs, pair_chunk);  // the first chunk is the largest
  expand.pair_change = reserve_up_to(res, ws.pair_change, room, pair_chunk);
  expand.pair_vertex = reserve_up_to(res, ws.pair_vertex, room, pair_chunk);
  expand.second_hops = reserve_up_to(res, ws.second_hops, room + 1, pair_chunk + 1);
  last.pair_change = expand.pair_change;
  last.pair_vertex = expand.pair_vertex;
  for_each_chunk(pairs, pair_chunk, [&](const std::uint64_t first, const std::uint64_t end) {
    const auto chunk = static_cast<std::uint32_t>(end - first);
    launch_flat(res, first_hops, changes, first, end, expand, counts);
    prefix_sum(res, expand.second_hops, chunk, ws);
    const std::uint64_t elements = *read_back(res, expand.second_hops + chunk, 1, ws);
    ++update.counters.pair_chunks;
    update.counters.extra_syncs += repeats.chunks++ > 0 ? 1 : 0;
    for_each_chunk(elements, update.knobs.walk_chunk,
                   [&](const std::uint64_t from, const std::uint64_t to) {
                     launch_flat(res, expand.second_hops, chunk, from, to, last, counts);
                     ++update.counters.walk_chunks;
                   });
  });
}

/// The same for a bound of 3: the elements behind the changes, which `last` counts.
template <typename last_t>
void count_elements(const resources& res, const unsigned long long* offsets,
                    const std::uint32_t changes, const std::uint64_t elements, const last_t& last,
                    unsigned long long* counts, cycle_count_lean_update& update) {
  for_each_chunk(elements, update.knobs.walk_chunk,
                 [&](const std::uint64_t first, const std::uint64_t end) {
                   launch_flat(res, offsets, changes, first, end, last, counts);
                   ++update.counters.walk_chunks;
                 });
}

/// The cycles of a pass by walks along the out-edges (stage cycle_count.lean_count).
template <typename pass_t, typename edge_t>
void count_by_walks(const resources& res, const pass_t& pass, const std::uint32_t changes,
                    unsigned long long* counts, cycle_count_lean_update& update,
                    cycle_count_lean_workspace<edge_t>& ws) {
  const scoped_stage stage(res, "cycle_count.lean_count");
  unsigned long long* first_hops =
      update.length < 3 ? nullptr
                        : ws.first_hops.reserve_with_headroom(res, std::size_t{changes} + 1);
  launch_each(res, changes, lean_length_2<pass_t>{pass, first_hops}, counts);
  if (update.length < 3) {
    return;
  }
  prefix_sum(res, first_hops, changes, ws);
  const std::uint64_t pairs = *read_back(res, first_hops + changes, 1, ws);
  if (update.length == 3) {
    count_elements(res, first_hops, changes, pairs, lean_length_3<pass_t>{pass}, counts, update);
    return;
  }
  lean_repeats once;
  count_over_pairs(res, first_hops, changes, pairs,
                   lean_expand<pass_t>{pass, nullptr, nullptr, nullptr},
                   lean_length_4<pass_t>{pass, nullptr, nullptr}, counts, update, once, ws);
}

/// The cycles of a pass by joins with the collected in-neighbours (stage cycle_count.lean_count).
/// The rows of its changes begin at row `base` of the workspace.
template <typename pass_t, typename edge_t>
void count_by_joins(const resources& res, const pass_t& pass, const std::uint32_t changes,
                    const std::size_t base, unsigned long long* counts,
                    cycle_count_lean_update& update, lean_repeats& repeats,
                    cycle_count_lean_workspace<edge_t>& ws) {
  const scoped_stage stage(res, "cycle_count.lean_count");
  using join_t = lean_join<pass_t, lean_in_rows>;
  const join_t join{
      pass, {ws.in_offsets.data() + base, ws.in_entries.data()}, ws.in_row.data() + base};
  unsigned long long* elements = ws.first_hops.reserve_with_headroom(res, std::size_t{changes} + 1);
  launch_each(res, changes, lean_join_starts<join_t>{join, update.length > 3, elements}, counts);
  prefix_sum(res, elements, changes, ws);
  const std::uint64_t total = *read_back(res, elements + changes, 1, ws);
  update.counters.extra_syncs += repeats.totals++ > 0 ? 1 : 0;
  if (update.length == 3) {
    count_elements(res, elements, changes, total, lean_join_3<join_t>{join}, counts, update);
    return;
  }
  count_over_pairs(res, elements, changes, total,
                   lean_join_expand<join_t>{join, nullptr, nullptr, nullptr},
                   lean_join_4<join_t>{join, nullptr, nullptr}, counts, update, repeats, ws);
}

// ---- the scan -----------------------------------------------------------------------------------

/// What a scan is for.
struct lean_scan_request {
  lean_scan_lists lists;     ///< the changes whose sources it serves
  std::uint32_t group = 0;   ///< the group of sources
  std::uint32_t groups = 1;  ///< how many groups there are
  /// Hits beyond it are only counted: the caller will ask for groups.
  std::uint64_t limit = std::numeric_limits<std::uint64_t>::max();
};

/// The hits that a scan found.
struct lean_hits {
  std::uint64_t total = 0;  ///< of both lists
  std::uint64_t own = 0;    ///< of list 0
};

/// How the hits of an update are written: the ids have as many bits as its vertices need.
lean_hit_format hit_format(const cycle_count_lean_update& update) {
  lean_hit_format format{1};
  while ((std::int64_t{1} << format.id_bits) < update.vertices) {
    ++format.id_bits;
  }
  return format;
}

/// The groups that serve the sources of `hits` hits, so that a group has about 0.8 x `max_hits`.
std::uint32_t groups_for(const std::uint64_t hits, const std::uint64_t max_hits) {
  return hits <= max_hits ? 1U
                          : static_cast<std::uint32_t>(std::min<std::uint64_t>(
                                1U + (hits + hits / 4U) / max_hits, lean_most_groups));
}

/// Room for the pieces of the rows of a graph above `hub_entries` entries.
template <typename edge_t>
unsigned long long* reserve_pieces(const resources& res, const cycle_device_graph<edge_t>& graph,
                                   const std::uint32_t hub_entries,
                                   cycle_count_lean_workspace<edge_t>& ws) {
  // A row of more than h entries has less than 2 x length / h pieces of h entries.
  return ws.hub_pieces.reserve_with_headroom(
      res,
      static_cast<std::size_t>(2U * static_cast<std::uint64_t>(graph.edge_count) / hub_entries) +
          1);
}

/// Hand every entry of a graph to a collector of join.cuh. The counters are zero before it.
template <typename collector_t, typename edge_t>
void scan_rows(const resources& res, const cycle_device_graph<edge_t>& graph,
               const collector_t& collector, const std::uint32_t hub_entries,
               unsigned long long* pieces, unsigned long long* counters) {
  const cudaStream_t stream = native(res);
  const auto edges = static_cast<std::uint64_t>(graph.edge_count);
  const auto vertices = static_cast<std::uint32_t>(graph.vertex_count);
  constexpr std::uint64_t rows_per_block = std::uint64_t{lean_scan_rows} * lean_warps_per_block;
  lean_scan_kernel<collector_t>
      <<<static_cast<unsigned int>(std::min(vertices / rows_per_block + 1, lean_scan_blocks)),
         lean_block_size, 0, stream>>>(collector, vertices, hub_entries, pieces, counters);
  DYNG_CHECK_KERNEL(stream);
  if (edges > hub_entries) {  // else no row is that long
    lean_scan_pieces_kernel<collector_t>
        <<<static_cast<unsigned int>(
               std::min(2U * edges / hub_entries / lean_warps_per_block + 1, lean_scan_blocks)),
           lean_block_size, 0, stream>>>(collector, hub_entries, pieces, counters);
    DYNG_CHECK_KERNEL(stream);
  }
}

/// One scan of all entries of a graph (stage cycle_count.lean_scan): the hits of the request are
/// left in `ws.hits`, in any order. If the buffer is too small, it grows and the scan is repeated.
template <typename edge_t>
lean_hits scan_graph(const resources& res, const cycle_device_graph<edge_t>& graph,
                     const lean_rows<edge_t>& rows, const lean_scan_request& request,
                     cycle_count_lean_update& update, cycle_count_lean_workspace<edge_t>& ws) {
  using rows_t = lean_rows<edge_t>;
  const scoped_stage stage(res, "cycle_count.lean_scan");
  const cudaStream_t stream = native(res);
  const lean_scan_lists& lists = request.lists;
  const auto edges = static_cast<std::uint64_t>(graph.edge_count);
  const std::uint32_t hub_entries = update.knobs.hub_entries;

  const auto words =
      static_cast<std::size_t>(lean_wanted::words_for(static_cast<std::uint64_t>(update.vertices)));
  const lean_wanted wanted{ws.wanted.reserve_with_headroom(res, words)};
  DYNG_CUDA_TRY(cudaMemsetAsync(wanted.words, 0, words * sizeof(std::uint32_t), stream));
  launch_for(res, lists.all, lean_want_sources{lists, request.group, request.groups, wanted});

  unsigned long long* pieces = reserve_pieces(res, graph, hub_entries, ws);
  unsigned long long* counters = ws.scan_counters.reserve(res, lean_scan_counters);
  if (ws.hits.capacity() == 0) {
    ws.hits.reserve(
        res, static_cast<std::size_t>(std::min(update.knobs.first_hits, update.knobs.max_hits)));
  }
  // No entry is more than one hit of each list, and no inserted edge more than one.
  const std::uint64_t most = 2U * edges + (lists.all - lists.own);
  while (true) {
    const std::uint64_t room = std::min<std::uint64_t>(ws.hits.capacity(), request.limit);
    const lean_collector<rows_t> collector{rows, wanted,         hit_format(update),
                                           room, ws.hits.data(), counters + lean_at_hits};
    DYNG_CUDA_TRY(
        cudaMemsetAsync(counters, 0, lean_scan_counters * sizeof(unsigned long long), stream));
    scan_rows(res, graph, collector, hub_entries, pieces, counters);
#if !defined(DYNG_MUTATION_CUDA_LEAN_INSERTIONS_MISSING)
    if (lists.all > lists.own) {
      const std::uint32_t insertions = lists.all - lists.own;
      lean_scan_insertions_kernel<rows_t><<<each_grid(insertions), lean_block_size, 0, stream>>>(
          collector, lists.changes + lists.own, insertions);
      DYNG_CHECK_KERNEL(stream);
    }
#endif
    const unsigned long long* found = read_back(res, counters, lean_scan_results, ws);
    lean_hits hits{found[lean_at_hits], found[lean_at_own]};
    update.counters.hub_pieces += found[lean_at_pieces];
    // The fixed number of a bound of 5 has no scan in it.
    const bool planned = update.length <= 4 && update.counters.scans == 0;
    ++update.counters.scans;
    update.counters.extra_syncs += planned ? 0 : 1;
#if defined(DYNG_MUTATION_CUDA_LEAN_HITS_DROPPED)
    hits.total = std::min(hits.total, room);  // what found no room is lost
#endif
    if (hits.total <= room || hits.total > request.limit) {
      return hits;
    }
    reserve_up_to(res, ws.hits, hits.total, std::min(most, request.limit));
  }
}

/// The hits of a scan as the rows N-(s) of its changes (stage cycle_count.lean_gather).
template <typename edge_t>
void gather_rows(const resources& res, const lean_scan_lists& lists, const std::uint64_t hits,
                 cycle_count_lean_update& update, cycle_count_lean_workspace<edge_t>& ws) {
  const scoped_stage stage(res, "cycle_count.lean_gather");
  if (hits > std::numeric_limits<std::uint32_t>::max()) {
    // Not even the hits fit the memory of a device today (86 GB).
    throw capacity_error(
        "dyng: cycle_count::update: the lean engine collected more than 2^32 - 1 in-neighbours of "
        "changed sources at a time; use engine::fused or smaller batches");
  }
  const cudaStream_t stream = native(res);
  const lean_hit_format format = hit_format(update);
  const std::size_t capacity = ws.hits.capacity();
  unsigned long long* sorted = ws.hits.data();
  if (hits > 1) {
    cub::DoubleBuffer<unsigned long long> keys(ws.hits.data(),
                                               ws.hits_sorted.reserve(res, capacity));
    // The mark, bit 0, orders nothing: a list has no edge twice.
    std::size_t bytes = 0;
    DYNG_CUDA_TRY(
        cub::DeviceRadixSort::SortKeys(nullptr, bytes, keys, hits, 1, format.end_bit(), stream));
    unsigned char* temp = ws.scan_temp.reserve_with_headroom(res, std::max<std::size_t>(bytes, 1));
    DYNG_CUDA_TRY(
        cub::DeviceRadixSort::SortKeys(temp, bytes, keys, hits, 1, format.end_bit(), stream));
    sorted = keys.Current();
  }
  std::uint32_t* entries = ws.in_entries.reserve(res, capacity);
  if (hits > 0) {
    launch_for(res, hits, lean_emit_entries{sorted, format, entries});
  }
  const std::size_t rows = std::size_t{lists.all} + 1;
  std::uint32_t* offsets = ws.in_offsets.reserve_with_headroom(res, rows);
  std::uint32_t* in_row = ws.in_row.reserve_with_headroom(res, rows);
  launch_for(
      res, rows,
      lean_index_rows{lists, sorted, static_cast<std::uint32_t>(hits), format, offsets, in_row});
  update.counters.hits += hits;
}

/// The scan of G_t for the sources of both lists of changes, whose rows the two passes read. If it
/// finds too many hits, each pass will scan its own graph instead, in groups.
template <typename edge_t>
void scan_for_both_passes(const resources& res, const cycle_device_graph<edge_t>& graph,
                          const std::int32_t* marks, cycle_count_lean_update& update,
                          cycle_count_lean_workspace<edge_t>& ws) {
  const lean_plain_rows<edge_t> rows = plain_rows(graph);
  lean_scan_request request;
  request.lists = {reinterpret_cast<const device_edge*>(update.changes), update.deletions,
                   update.deletions + update.insertions};
  request.limit = update.knobs.max_hits;
  const lean_hits hits =
      scan_graph(res, graph, {rows.offsets, rows.neighbors, marks}, request, update, ws);
  if (hits.total > request.limit) {
    update.counters.path = cycle_count_lean_path::scan_per_pass;
    update.known_hits[0] = hits.own;
    update.known_hits[1] = hits.total - hits.own;
    return;
  }
  gather_rows(res, request.lists, hits.total, update, ws);
}

/// The cycles of a pass by joins, with a scan of the graph of the pass for each group of sources. A
/// group is not split any further: if it has more than `max_hits` hits, the buffer grows.
template <typename pass_t, typename edge_t>
void count_by_own_scans(const resources& res, const pass_t& pass,
                        const cycle_device_graph<edge_t>& graph, const std::uint32_t changes,
                        const std::uint64_t known_hits, unsigned long long* counts,
                        cycle_count_lean_update& update, cycle_count_lean_workspace<edge_t>& ws) {
  const std::uint64_t max_hits = update.knobs.max_hits;
  lean_scan_request request;
  request.lists = {pass.changes, changes, changes};
  request.groups = groups_for(known_hits, max_hits);
  lean_repeats repeats;
  while (request.group < request.groups) {
    request.limit = request.groups == 1 ? max_hits : std::numeric_limits<std::uint64_t>::max();
    const lean_hits hits = scan_graph(res, graph, pass.rows, request, update, ws);
    if (hits.total > request.limit) {
      request.groups = groups_for(hits.total, max_hits);  // nothing was counted yet: start again
      continue;
    }
    gather_rows(res, request.lists, hits.total, update, ws);
    count_by_joins(res, pass, changes, 0, counts, update, repeats, ws);
    ++update.counters.groups;
    ++request.group;
  }
}

// ---- length 5 -----------------------------------------------------------------------------------

/// The in-rows of the graph of a pass (stage cycle_count.lean_in_rows), left in the workspace.
template <typename edge_t>
lean_graph_in_rows<device_offset_t<edge_t>> make_in_rows(const resources& res,
                                                         const cycle_device_graph<edge_t>& graph,
                                                         const lean_rows<edge_t>& rows,
                                                         cycle_count_lean_update& update,
                                                         cycle_count_lean_workspace<edge_t>& ws) {
  using offset_t = device_offset_t<edge_t>;
  const scoped_stage stage(res, "cycle_count.lean_in_rows");
  const cudaStream_t stream = native(res);
  const auto offsets_count = static_cast<std::size_t>(graph.vertex_count) + 1;
  const auto edges = static_cast<std::uint64_t>(graph.edge_count);
  const std::uint32_t hub_entries = update.knobs.hub_entries;
  offset_t* offsets = ws.graph_in_offsets.reserve_with_headroom(res, offsets_count);
  // As large as the graph, so it gets little headroom: a sixteenth of the edges.
  std::uint32_t* entries = reserve_up_to(res, ws.graph_in_entries, edges, edges + edges / 16U + 1U);
  unsigned long long* pieces = reserve_pieces(res, graph, hub_entries, ws);
  unsigned long long* counters = ws.scan_counters.reserve(res, lean_scan_counters);

  const auto clear_counters = [&] {
    DYNG_CUDA_TRY(
        cudaMemsetAsync(counters, 0, lean_scan_counters * sizeof(unsigned long long), stream));
  };
  DYNG_CUDA_TRY(cudaMemsetAsync(offsets, 0, offsets_count * sizeof(offset_t), stream));
  clear_counters();
  scan_rows(res, graph, lean_in_degrees<lean_rows<edge_t>>{rows, offsets}, hub_entries, pieces,
            counters);
  // The sums up to and with each row are the ends of the rows; the last one, of no vertex, is m.
  std::size_t bytes = 0;
  DYNG_CUDA_TRY(
      cub::DeviceScan::InclusiveSum(nullptr, bytes, offsets, offsets, offsets_count, stream));
  unsigned char* temp = ws.scan_temp.reserve_with_headroom(res, std::max<std::size_t>(bytes, 1));
  DYNG_CUDA_TRY(
      cub::DeviceScan::InclusiveSum(temp, bytes, offsets, offsets, offsets_count, stream));
  clear_counters();
  scan_rows(res, graph, lean_fill_in_rows<lean_rows<edge_t>>{rows, offsets, entries}, hub_entries,
            pieces, counters);
  ++update.counters.in_row_builds;
  return {offsets, entries};
}

/// What a filling of the array of tables serves: consecutive changes of a chunk.
struct lean_table_range {
  std::uint64_t base = 0;         ///< the slots of the changes before them
  std::uint64_t slots = 0;        ///< their slots
  std::uint64_t first_fill = 0;   ///< the first half path that fills their tables
  std::uint64_t last_fill = 0;    ///< one past the last one
  std::uint64_t first_probe = 0;  ///< the first half path that is looked up
  std::uint64_t last_probe = 0;   ///< one past the last one
  std::uint32_t part_first = 0;   ///< lean_table::part_first
  std::uint32_t part_size = 0;    ///< lean_table::part_size
};

/// The chunk that is counted: whole changes and their pairs.
struct lean_change_chunk {
  std::uint32_t first = 0;     ///< the first change
  std::uint32_t changes = 0;   ///< how many there are
  std::uint32_t pairs = 0;     ///< their pairs
  std::uint32_t vertices = 0;  ///< the vertices of the graph
};

/// Fill the tables of some changes of a chunk and look the other half paths up: the sum over x of
/// A[x] * C[x] of join.cuh for each of them.
template <typename sides_t, typename edge_t>
void count_in_tables(const resources& res, const sides_t& sides, const lean_change_chunk& chunk,
                     const lean_table_range& range, unsigned long long* counts,
                     cycle_count_lean_update& update, cycle_count_lean_workspace<edge_t>& ws) {
  // One part of a split table may be asked for less than all slots; the rest is not touched.
  unsigned long long* words = reserve_up_to(res, ws.table, range.slots, update.knobs.table_slots);
  DYNG_CUDA_TRY(cudaMemsetAsync(words, 0, static_cast<std::size_t>(range.slots) * sizeof(*words),
                                native(res)));
  const lean_table table{words,          ws.table_sizes.data(), range.base,
                         chunk.vertices, range.part_first,      range.part_size};
  const auto launch = [&](const auto& body, const unsigned long long* offsets,
                          const std::uint64_t first, const std::uint64_t last) {
    for_each_chunk(last - first, update.knobs.walk_chunk,
                   [&](const std::uint64_t from, const std::uint64_t to) {
                     launch_flat(res, offsets, chunk.pairs, first + from, first + to, body, counts);
                     ++update.counters.walk_chunks;
                   });
  };
  launch(lean_half_paths<sides_t, true>{sides, table, chunk.first, ws.pair_change.data(),
                                        ws.pair_vertex.data()},
         ws.second_hops.data(), range.first_fill, range.last_fill);
  launch(lean_half_paths<sides_t, false>{sides, table, chunk.first, ws.pair_change.data(),
                                         ws.pair_vertex.data()},
         ws.probes.data(), range.first_probe, range.last_probe);
  ++update.counters.tables;
  update.counters.table_parts += range.part_size > 0 ? 1 : 0;
}

/// The tables of a chunk whose slots do not fit the array together: the changes take turns, and the
/// table of a single change that is too large is counted in parts. The host needs to know where each
/// change begins, which is one more synchronization.
template <typename sides_t, typename edge_t>
void count_in_split_tables(const resources& res, const sides_t& sides,
                           const lean_change_chunk& chunk, const std::uint64_t first_pair,
                           unsigned long long* counts, cycle_count_lean_update& update,
                           cycle_count_lean_workspace<edge_t>& ws) {
  const std::size_t rows = std::size_t{chunk.changes} + 1;
  unsigned long long* device = ws.table_cuts.reserve_with_headroom(res, 3 * rows);
  launch_for(
      res, rows,
      lean_cut_tables{ws.first_hops.data() + 2 * std::size_t{chunk.first}, first_pair,
                      ws.table_sizes.data(), ws.second_hops.data(), ws.probes.data(), device});
  const unsigned long long* cuts = read_array(res, device, 3 * rows, ws.host_cuts, update.counters);
  const std::uint64_t table_slots = update.knobs.table_slots;
  const auto range_of = [cuts](const std::size_t from, const std::size_t to) {
    lean_table_range range;
    range.base = cuts[3 * from];
    range.slots = cuts[3 * to] - cuts[3 * from];
    range.first_fill = cuts[3 * from + 1];
    range.last_fill = cuts[3 * to + 1];
    range.first_probe = cuts[3 * from + 2];
    range.last_probe = cuts[3 * to + 2];
    return range;
  };
  std::size_t from = 0;
  while (from < chunk.changes) {
    std::size_t to = from + 1;
    while (to < chunk.changes && cuts[3 * (to + 1)] - cuts[3 * from] <= table_slots) {
      ++to;
    }
    lean_table_range range = range_of(from, to);
    from = to;
    if (range.slots <= table_slots) {
      if (range.slots > 0) {
        count_in_tables(res, sides, chunk, range, counts, update, ws);
      }
      continue;
    }
    // One change. A part has a slot for each of its vertices, so it is never too full.
    for (std::uint64_t vertex = 0; vertex < chunk.vertices; vertex += table_slots) {
      range.slots = std::min<std::uint64_t>(table_slots, chunk.vertices - vertex);
      range.part_first = static_cast<std::uint32_t>(vertex);
      range.part_size = static_cast<std::uint32_t>(range.slots);
      count_in_tables(res, sides, chunk, range, counts, update, ws);
#if defined(DYNG_MUTATION_CUDA_LEAN_TABLE_PART_TWICE)
      if (vertex == 0) {
        count_in_tables(res, sides, chunk, range, counts, update, ws);
      }
#endif
    }
  }
}

/// The cycles that the changes of one chunk own: length 5, and with `all_lengths` also 3 and 4. Its
/// pairs are those from `first_pair` on. One synchronization, and one more if the tables are split.
template <typename sides_t, typename edge_t>
void count_chunk_of_changes(const resources& res, const sides_t& sides, const bool all_lengths,
                            const std::uint32_t groups, const lean_change_chunk& chunk,
                            const std::uint64_t first_pair, unsigned long long* counts,
                            cycle_count_lean_update& update,
                            cycle_count_lean_workspace<edge_t>& ws) {
  const std::uint64_t pairs = chunk.pairs;
  const std::uint64_t most = std::uint64_t{update.knobs.pair_chunk};
  std::uint32_t* pair_group = reserve_up_to(res, ws.pair_change, pairs, most);
  std::uint32_t* pair_vertex = reserve_up_to(res, ws.pair_vertex, pairs, most);
  unsigned long long* fills = reserve_up_to(res, ws.second_hops, pairs + 1, most + 1);
  unsigned long long* probes = reserve_up_to(res, ws.probes, pairs + 1, most + 1);
  unsigned long long* searches = reserve_up_to(res, ws.searches, pairs + 1, most + 1);
  const std::size_t both = 2 * std::size_t{chunk.changes};
  unsigned long long* per_side = ws.per_side.reserve_with_headroom(res, both);
  unsigned long long* slots =
      ws.table_sizes.reserve_with_headroom(res, std::size_t{chunk.changes} + 1);
  DYNG_CUDA_TRY(cudaMemsetAsync(per_side, 0, both * sizeof(*per_side), native(res)));

  launch_flat(res, ws.first_hops.data(), groups, first_pair, first_pair + pairs,
              lean_expand_sides<sides_t>{sides, all_lengths, chunk.first, pair_group, pair_vertex,
                                         fills, searches, per_side},
              counts);
  launch_for(res, pairs, lean_choose_sides{chunk.first, pair_group, per_side, fills, probes});
  launch_for(res, chunk.changes, lean_size_tables{per_side, chunk.vertices, slots});
  prefix_sum(res, searches, chunk.pairs, ws);
  prefix_sum(res, fills, chunk.pairs, ws);
  prefix_sum(res, probes, chunk.pairs, ws);
  prefix_sum(res, slots, chunk.changes, ws);
  const unsigned long long* found = read_back_each(
      res, {searches + pairs, fills + pairs, probes + pairs, slots + chunk.changes}, ws);
  const std::uint64_t elements = found[0];
  lean_table_range whole;
  whole.last_fill = found[1];
  whole.last_probe = found[2];
  whole.slots = found[3];
  ++update.counters.pair_chunks;

  for_each_chunk(
      elements, update.knobs.walk_chunk, [&](const std::uint64_t from, const std::uint64_t to) {
        launch_flat(res, searches, chunk.pairs, from, to,
                    lean_search_sides<sides_t>{sides, all_lengths, pair_group, pair_vertex},
                    counts);
        ++update.counters.walk_chunks;
      });
  if (whole.slots > update.knobs.table_slots) {
    count_in_split_tables(res, sides, chunk, first_pair, counts, update, ws);
  } else if (whole.slots > 0) {
    count_in_tables(res, sides, chunk, whole, counts, update, ws);
  }
}

/// The cycles of length 5 of a pass from both sides, and with `all_lengths` the shorter ones too
/// (stages cycle_count.lean_in_rows and cycle_count.lean_count).
template <typename pass_t, typename edge_t>
void count_from_both_sides(const resources& res, const pass_t& pass,
                           const cycle_device_graph<edge_t>& graph, const std::uint32_t changes,
                           const bool all_lengths, unsigned long long* counts,
                           cycle_count_lean_update& update,
                           cycle_count_lean_workspace<edge_t>& ws) {
  using sides_t = lean_sides<pass_t, lean_graph_in_rows<device_offset_t<edge_t>>>;
  const sides_t sides{pass, make_in_rows(res, graph, pass.rows, update, ws)};
  const scoped_stage stage(res, "cycle_count.lean_count");
  const std::uint32_t groups = 2U * changes;  // changes are below 0x7f7f7f7f
  unsigned long long* first_hops =
      ws.first_hops.reserve_with_headroom(res, std::size_t{groups} + 1);
  launch_each(res, changes, lean_side_starts<sides_t>{sides, all_lengths, first_hops}, counts);
  prefix_sum(res, first_hops, groups, ws);
  const std::uint64_t pairs = *read_back(res, first_hops + groups, 1, ws);
  // What the fixed number of the bound allows: this one and that of one chunk, unless another path
  // counts the shorter lengths and has used them.
  update.counters.extra_syncs += all_lengths ? 0 : 1;
  bool first_chunk = all_lengths;
  const auto count = [&](const std::uint32_t from, const std::uint32_t to,
                         const std::uint64_t first_pair, const std::uint64_t last_pair) {
    if (first_pair == last_pair) {
      return;
    }
    const lean_change_chunk chunk{from, to - from,
                                  static_cast<std::uint32_t>(last_pair - first_pair),
                                  static_cast<std::uint32_t>(graph.vertex_count)};
    count_chunk_of_changes(res, sides, all_lengths, groups, chunk, first_pair, counts, update, ws);
    update.counters.extra_syncs += first_chunk ? 0 : 1;
    first_chunk = false;
  };
  const std::uint64_t pair_chunk = update.knobs.pair_chunk;
  if (pairs <= pair_chunk) {
    count(0, changes, 0, pairs);
    return;
  }
  const unsigned long long* begins =
      read_array(res, first_hops, std::size_t{groups} + 1, ws.host_pairs, update.counters);
  const auto begin_of = [begins](const std::uint32_t w) { return begins[2 * std::size_t{w}]; };
  for (std::uint32_t from = 0; from < changes;) {
    std::uint32_t to = from + 1;
    while (to < changes && begin_of(to + 1) - begin_of(from) <= pair_chunk) {
      ++to;
    }
    count(from, to, begin_of(from), begin_of(to));
    from = to;
  }
}

/// One pass: the cycles that its changes own, added to its slot of `totals`.
template <row_pass pass, typename edge_t>
void run_pass(const resources& res, const cycle_device_graph<edge_t>& graph,
              const std::int32_t* marks, cycle_count_lean_update& update,
              cycle_count_lean_workspace<edge_t>& ws) {
  constexpr bool deleting = pass == row_pass::deletion;
  const std::uint32_t changes = deleting ? update.deletions : update.insertions;
  if (changes == 0) {
    return;
  }
  const scoped_device guard(res.device());
  const std::size_t base = deleting ? std::size_t{0} : std::size_t{update.deletions};
  const auto* list = reinterpret_cast<const device_edge*>(update.changes) + base;
  if (marks == nullptr) {
    marks = make_marks<pass>(res, graph, list, changes, ws);
  }
  const lean_plain_rows<edge_t> rows = plain_rows(graph);
  const lean_pass<lean_rows<edge_t>, pass> p{{rows.offsets, rows.neighbors, marks}, list};
  unsigned long long* counts = ws.totals.data() + (deleting ? std::size_t{0} : lean_slot);
  switch (update.counters.path) {
    case cycle_count_lean_path::in_rows:
      count_from_both_sides(res, p, graph, changes, true, counts, update, ws);
      return;
    case cycle_count_lean_path::scan: {
      lean_repeats once;
      count_by_joins(res, p, changes, base, counts, update, once, ws);
      break;
    }
    case cycle_count_lean_path::scan_per_pass:
      count_by_own_scans(res, p, graph, changes, update.known_hits[deleting ? 0 : 1], counts,
                         update, ws);
      break;
    case cycle_count_lean_path::walk:
    case cycle_count_lean_path::automatic:  // begin() has decided
      count_by_walks(res, p, changes, counts, update, ws);
      break;
  }
  if (update.length > 4) {  // they count up to 4
    count_from_both_sides(res, p, graph, changes, false, counts, update, ws);
  }
}

}  // namespace

template <typename edge_t>
void cycle_count_lean_begin(const resources& res, const cycle_device_graph<edge_t>& graph,
                            cycle_count_lean_update& update,
                            cycle_count_lean_workspace<edge_t>& ws) {
  DYNG_EXPECTS(update.length >= 2 && update.length <= cycle_count_lean_max_length,
               "cycle_count: the lean engine counts cycles of 2 to ", cycle_count_lean_max_length,
               " vertices, not ", update.length);
  DYNG_EXPECTS(update.knobs.pair_chunk > 0 && update.knobs.walk_chunk > 0 &&
                   update.knobs.first_hits > 0 && update.knobs.max_hits > 0 &&
                   update.knobs.hub_entries > 0 && update.knobs.table_slots > 0,
               "cycle_count: a chunk or a buffer of the lean engine holds at least one element");
  const scoped_device guard(res.device());
  const cudaStream_t stream = native(res);
  constexpr std::size_t host_entries = lean_totals + lean_most_results;
  if (ws.host_totals.size() < host_entries) {
    ws.host_totals = buffer<unsigned long long>(
        host_entries, res.stream(), resources_access::staging_memory(res), res.device());
  }
  unsigned long long* totals = ws.totals.reserve(res, lean_totals);
  DYNG_CUDA_TRY(cudaMemsetAsync(totals, 0, sizeof(unsigned long long) * lean_totals, stream));
  update.counters = {};
  update.counters.path = cycle_count_lean_path::walk;
  const std::uint64_t changes = std::uint64_t{update.deletions} + update.insertions;
  if (update.length < 3 || changes == 0) {
    return;  // no last edge to find
  }
  const bool forced = update.knobs.path != cycle_count_lean_path::automatic &&
                      update.knobs.path != cycle_count_lean_path::in_rows;
  if (forced) {
    update.counters.path = update.knobs.path;
    return;
  }
  if (update.length > 4) {
    update.counters.path = cycle_count_lean_path::in_rows;  // length 5 needs them anyway
    return;
  }
  // The work of the walks, on G_t for both lists: what a choice of the path has to know.
  const scoped_stage stage(res, "cycle_count.lean_plan");
  const auto groups = static_cast<std::uint32_t>(changes);  // below 2 x 0x7f7f7f7f
  const auto* list = reinterpret_cast<const device_edge*>(update.changes);
  const lean_plain_rows<edge_t> rows = plain_rows(graph);
  unsigned long long* first_hops =
      ws.first_hops.reserve_with_headroom(res, static_cast<std::size_t>(changes) + 1);
  unsigned long long* planned = totals + 2 * lean_slot;
  launch_each(res, groups,
              lean_plan_first_hops<lean_plain_rows<edge_t>>{
                  rows, static_cast<std::uint32_t>(graph.vertex_count), list, first_hops},
              planned);
  if (update.length > 3) {
    prefix_sum(res, first_hops, groups, ws);
    launch_flat(res, first_hops, groups, 0, lean_to_the_end,
                lean_plan_second_hops<lean_plain_rows<edge_t>>{rows, list}, planned);
  }
  update.counters.planned_walks = *read_back(res, planned, 1, ws);
  if (!cycle_count_lean_walks(update.counters.planned_walks,
                              static_cast<std::uint64_t>(graph.edge_count))) {
    update.counters.path = cycle_count_lean_path::scan;
  }
}

template <typename edge_t>
void cycle_count_lean_minus(const resources& res, const cycle_device_graph<edge_t>& graph,
                            const std::int32_t* marks, cycle_count_lean_update& update,
                            cycle_count_lean_workspace<edge_t>& ws) {
  if (update.counters.path == cycle_count_lean_path::scan) {
    const scoped_device guard(res.device());
    if (marks == nullptr) {  // also without deletions: the scan asks for the marks of its hits
      marks = make_marks<row_pass::deletion>(
          res, graph, reinterpret_cast<const device_edge*>(update.changes), update.deletions, ws);
    }
    scan_for_both_passes(res, graph, marks, update, ws);
  }
  run_pass<row_pass::deletion>(res, graph, marks, update, ws);
}

template <typename edge_t>
void cycle_count_lean_plus(const resources& res, const cycle_device_graph<edge_t>& graph,
                           const std::int32_t* marks, cycle_count_lean_update& update,
                           cycle_count_lean_workspace<edge_t>& ws) {
  run_pass<row_pass::insertion>(res, graph, marks, update, ws);
}

template <typename edge_t>
void cycle_count_lean_end(const resources& res, const cycle_count_lean_update& update,
                          cycle_count_lean_workspace<edge_t>& ws,
                          std::vector<std::uint64_t>& removed, std::vector<std::uint64_t>& added) {
  const scoped_device guard(res.device());
  unsigned long long* host = ws.host_totals.data();
  DYNG_CUDA_TRY(cudaMemcpyAsync(host, ws.totals.data(), sizeof(unsigned long long) * 2 * lean_slot,
                                cudaMemcpyDeviceToHost, native(res)));
  DYNG_CUDA_TRY(cudaStreamSynchronize(native(res)));
  note_host_sync();  // the update's budget (I9) counts it
  const auto size = static_cast<std::ptrdiff_t>(update.length) + 1;
  removed.assign(host, host + size);
  added.assign(host + lean_slot, host + lean_slot + size);
}

#define DYNG_INSTANTIATE_CYCLE_COUNT_LEAN(E)                                              \
  template void cycle_count_lean_begin<E>(const resources&, const cycle_device_graph<E>&, \
                                          cycle_count_lean_update&,                       \
                                          cycle_count_lean_workspace<E>&);                \
  template void cycle_count_lean_minus<E>(const resources&, const cycle_device_graph<E>&, \
                                          const std::int32_t*, cycle_count_lean_update&,  \
                                          cycle_count_lean_workspace<E>&);                \
  template void cycle_count_lean_plus<E>(const resources&, const cycle_device_graph<E>&,  \
                                         const std::int32_t*, cycle_count_lean_update&,   \
                                         cycle_count_lean_workspace<E>&);                 \
  template void cycle_count_lean_end<E>(const resources&, const cycle_count_lean_update&, \
                                        cycle_count_lean_workspace<E>&,                   \
                                        std::vector<std::uint64_t>&, std::vector<std::uint64_t>&);
DYNG_INSTANTIATE_CYCLE_COUNT_LEAN(std::int32_t)
DYNG_INSTANTIATE_CYCLE_COUNT_LEAN(std::int64_t)
#undef DYNG_INSTANTIATE_CYCLE_COUNT_LEAN

// Kernel registry (resources::warm_up(); one registration per line).
template <typename edge_t>
using lean_deletions = lean_pass<lean_rows<edge_t>, row_pass::deletion>;
template <typename edge_t>
using lean_insertions = lean_pass<lean_rows<edge_t>, row_pass::insertion>;
template <typename edge_t>
using lean_deletion_joins = lean_join<lean_deletions<edge_t>, lean_in_rows>;
template <typename edge_t>
using lean_insertion_joins = lean_join<lean_insertions<edge_t>, lean_in_rows>;
template <typename edge_t>
using lean_deletion_sides =
    lean_sides<lean_deletions<edge_t>, lean_graph_in_rows<device_offset_t<edge_t>>>;
template <typename edge_t>
using lean_insertion_sides =
    lean_sides<lean_insertions<edge_t>, lean_graph_in_rows<device_offset_t<edge_t>>>;
template <typename sides_t>
using lean_fill_tables = lean_half_paths<sides_t, true>;
template <typename sides_t>
using lean_probe_tables = lean_half_paths<sides_t, false>;
DYNG_REGISTER_KERNEL(lean_each_kernel<lean_length_2<lean_deletions<std::int32_t>>>);
DYNG_REGISTER_KERNEL(lean_each_kernel<lean_length_2<lean_deletions<std::int64_t>>>);
DYNG_REGISTER_KERNEL(lean_each_kernel<lean_length_2<lean_insertions<std::int32_t>>>);
DYNG_REGISTER_KERNEL(lean_each_kernel<lean_length_2<lean_insertions<std::int64_t>>>);
DYNG_REGISTER_KERNEL(lean_each_kernel<lean_plan_first_hops<lean_plain_rows<std::int32_t>>>);
DYNG_REGISTER_KERNEL(lean_each_kernel<lean_plan_first_hops<lean_plain_rows<std::int64_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_length_3<lean_deletions<std::int32_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_length_3<lean_deletions<std::int64_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_length_3<lean_insertions<std::int32_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_length_3<lean_insertions<std::int64_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_expand<lean_deletions<std::int32_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_expand<lean_deletions<std::int64_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_expand<lean_insertions<std::int32_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_expand<lean_insertions<std::int64_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_length_4<lean_deletions<std::int32_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_length_4<lean_deletions<std::int64_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_length_4<lean_insertions<std::int32_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_length_4<lean_insertions<std::int64_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_plan_second_hops<lean_plain_rows<std::int32_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_plan_second_hops<lean_plain_rows<std::int64_t>>>);
DYNG_REGISTER_KERNEL(lean_each_kernel<lean_join_starts<lean_deletion_joins<std::int32_t>>>);
DYNG_REGISTER_KERNEL(lean_each_kernel<lean_join_starts<lean_deletion_joins<std::int64_t>>>);
DYNG_REGISTER_KERNEL(lean_each_kernel<lean_join_starts<lean_insertion_joins<std::int32_t>>>);
DYNG_REGISTER_KERNEL(lean_each_kernel<lean_join_starts<lean_insertion_joins<std::int64_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_join_3<lean_deletion_joins<std::int32_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_join_3<lean_deletion_joins<std::int64_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_join_3<lean_insertion_joins<std::int32_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_join_3<lean_insertion_joins<std::int64_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_join_expand<lean_deletion_joins<std::int32_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_join_expand<lean_deletion_joins<std::int64_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_join_expand<lean_insertion_joins<std::int32_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_join_expand<lean_insertion_joins<std::int64_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_join_4<lean_deletion_joins<std::int32_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_join_4<lean_deletion_joins<std::int64_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_join_4<lean_insertion_joins<std::int32_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_join_4<lean_insertion_joins<std::int64_t>>>);
DYNG_REGISTER_KERNEL(lean_scan_kernel<lean_collector<lean_rows<std::int32_t>>>);
DYNG_REGISTER_KERNEL(lean_scan_kernel<lean_collector<lean_rows<std::int64_t>>>);
DYNG_REGISTER_KERNEL(lean_scan_pieces_kernel<lean_collector<lean_rows<std::int32_t>>>);
DYNG_REGISTER_KERNEL(lean_scan_pieces_kernel<lean_collector<lean_rows<std::int64_t>>>);
DYNG_REGISTER_KERNEL(lean_scan_kernel<lean_in_degrees<lean_rows<std::int32_t>>>);
DYNG_REGISTER_KERNEL(lean_scan_kernel<lean_in_degrees<lean_rows<std::int64_t>>>);
DYNG_REGISTER_KERNEL(lean_scan_pieces_kernel<lean_in_degrees<lean_rows<std::int32_t>>>);
DYNG_REGISTER_KERNEL(lean_scan_pieces_kernel<lean_in_degrees<lean_rows<std::int64_t>>>);
DYNG_REGISTER_KERNEL(lean_scan_kernel<lean_fill_in_rows<lean_rows<std::int32_t>>>);
DYNG_REGISTER_KERNEL(lean_scan_kernel<lean_fill_in_rows<lean_rows<std::int64_t>>>);
DYNG_REGISTER_KERNEL(lean_scan_pieces_kernel<lean_fill_in_rows<lean_rows<std::int32_t>>>);
DYNG_REGISTER_KERNEL(lean_scan_pieces_kernel<lean_fill_in_rows<lean_rows<std::int64_t>>>);
DYNG_REGISTER_KERNEL(lean_scan_insertions_kernel<lean_rows<std::int32_t>>);
DYNG_REGISTER_KERNEL(lean_scan_insertions_kernel<lean_rows<std::int64_t>>);
DYNG_REGISTER_KERNEL(lean_each_kernel<lean_side_starts<lean_deletion_sides<std::int32_t>>>);
DYNG_REGISTER_KERNEL(lean_each_kernel<lean_side_starts<lean_deletion_sides<std::int64_t>>>);
DYNG_REGISTER_KERNEL(lean_each_kernel<lean_side_starts<lean_insertion_sides<std::int32_t>>>);
DYNG_REGISTER_KERNEL(lean_each_kernel<lean_side_starts<lean_insertion_sides<std::int64_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_expand_sides<lean_deletion_sides<std::int32_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_expand_sides<lean_deletion_sides<std::int64_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_expand_sides<lean_insertion_sides<std::int32_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_expand_sides<lean_insertion_sides<std::int64_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_search_sides<lean_deletion_sides<std::int32_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_search_sides<lean_deletion_sides<std::int64_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_search_sides<lean_insertion_sides<std::int32_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_search_sides<lean_insertion_sides<std::int64_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_fill_tables<lean_deletion_sides<std::int32_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_fill_tables<lean_deletion_sides<std::int64_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_fill_tables<lean_insertion_sides<std::int32_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_fill_tables<lean_insertion_sides<std::int64_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_probe_tables<lean_deletion_sides<std::int32_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_probe_tables<lean_deletion_sides<std::int64_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_probe_tables<lean_insertion_sides<std::int32_t>>>);
DYNG_REGISTER_KERNEL(lean_flat_kernel<lean_probe_tables<lean_insertion_sides<std::int64_t>>>);
DYNG_REGISTER_KERNEL(lean_for_kernel<lean_choose_sides>);
DYNG_REGISTER_KERNEL(lean_for_kernel<lean_size_tables>);
DYNG_REGISTER_KERNEL(lean_for_kernel<lean_cut_tables>);
DYNG_REGISTER_KERNEL(lean_for_kernel<lean_want_sources>);
DYNG_REGISTER_KERNEL(lean_for_kernel<lean_emit_entries>);
DYNG_REGISTER_KERNEL(lean_for_kernel<lean_index_rows>);
DYNG_REGISTER_KERNEL(lean_mark_kernel<lean_plain_rows<std::int32_t>>);
DYNG_REGISTER_KERNEL(lean_mark_kernel<lean_plain_rows<std::int64_t>>);

}  // namespace dyng::detail
