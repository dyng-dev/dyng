// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
// Derived from CycleEnumeration-GPU@0a976ad:src/dynamic/update_cuda_kernel.cu (mark_owners_kernel)
/**
 * @file lean_engine.cu
 * @brief The lean engine of cycle_count (lean_engine.hpp): the kernels that run the functors of
 *        join.cuh, and the driver that cuts their work into chunks.
 *
 * **Two kernels.** lean_each_kernel calls a functor once per change. lean_flat_kernel calls one per
 * element of variable-sized groups (the first hops of the changes, the second hops of the pairs):
 * the groups' sizes are prefix-summed, and the elements, numbered through all groups, are dealt to
 * warps in pieces of a fixed size, so a hub does not hold up its warp.
 *
 * **One pass, with a bound of 4.** Per change: length 2, and d+(t). Prefix sum. The pairs (change,
 * first hop) come in chunks of at most `pair_chunk`; for each chunk the pairs are written with
 * d+(a), and length 3 is counted on the way. Prefix sum. The walks behind the chunk come in launches
 * of at most `walk_chunk`, which bounds the run time of one kernel and needs no memory. The memory of
 * the engine is thus 16 bytes per pair of one chunk, 8 bytes per change, and 4 bytes per edge if the
 * graph brings no marks. With a bound of 3 the pairs are the walks and nothing is stored.
 *
 * The host waits for the total of each of these prefix sums, to know how many launches follow
 * (cycle_count_lean_host_syncs() counts those waits).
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

/// Entries of one pass in `totals`: the counts of length 0 to the longest one.
constexpr std::size_t lean_slot = cycle_count_lean_max_length + 1;
/// `totals`: the deletion pass, the insertion pass, the planned walks.
constexpr std::size_t lean_totals = 2 * lean_slot + 1;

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

/// Copy one number of the device to the host (synchronizes the stream).
template <typename edge_t>
unsigned long long read_back(const resources& res, const unsigned long long* value,
                             cycle_count_lean_workspace<edge_t>& ws) {
  unsigned long long* host = ws.host_totals.data() + lean_totals;
  DYNG_CUDA_TRY(cudaMemcpyAsync(host, value, sizeof(unsigned long long), cudaMemcpyDeviceToHost,
                                native(res)));
  DYNG_CUDA_TRY(cudaStreamSynchronize(native(res)));
  note_host_sync();  // the update's budget (I9) counts it
  return *host;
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
  const auto* list = reinterpret_cast<const device_edge*>(update.changes) +
                     (deleting ? std::size_t{0} : std::size_t{update.deletions});
  if (marks == nullptr) {
    marks = make_marks<pass>(res, graph, list, changes, ws);
  }
  const scoped_stage stage(res, "cycle_count.lean_count");
  using pass_t = lean_pass<lean_rows<edge_t>, pass>;
  const lean_plain_rows<edge_t> rows = plain_rows(graph);
  const pass_t p{{rows.offsets, rows.neighbors, marks}, list};
  unsigned long long* counts = ws.totals.data() + (deleting ? std::size_t{0} : lean_slot);

  unsigned long long* first_hops =
      update.length < 3 ? nullptr
                        : ws.first_hops.reserve_with_headroom(res, std::size_t{changes} + 1);
  launch_each(res, changes, lean_length_2<pass_t>{p, first_hops}, counts);
  if (update.length < 3) {
    return;
  }
  prefix_sum(res, first_hops, changes, ws);
  const std::uint64_t pairs = read_back(res, first_hops + changes, ws);
  const std::uint64_t walk_chunk = update.knobs.walk_chunk;
  if (update.length == 3) {
    for_each_chunk(pairs, walk_chunk, [&](const std::uint64_t first, const std::uint64_t last) {
      launch_flat(res, first_hops, changes, first, last, lean_length_3<pass_t>{p}, counts);
      ++update.counters.walk_chunks;
    });
    return;
  }

  const std::uint64_t pair_chunk = update.knobs.pair_chunk;
  const std::uint64_t room = std::min(pairs, pair_chunk);  // the first chunk is the largest
  std::uint32_t* pair_change = reserve_up_to(res, ws.pair_change, room, pair_chunk);
  std::uint32_t* pair_vertex = reserve_up_to(res, ws.pair_vertex, room, pair_chunk);
  unsigned long long* second_hops = reserve_up_to(res, ws.second_hops, room + 1, pair_chunk + 1);
  for_each_chunk(pairs, pair_chunk, [&](const std::uint64_t first, const std::uint64_t last) {
    const auto chunk = static_cast<std::uint32_t>(last - first);
    launch_flat(res, first_hops, changes, first, last,
                lean_expand<pass_t>{p, pair_change, pair_vertex, second_hops}, counts);
    prefix_sum(res, second_hops, chunk, ws);
    const std::uint64_t walks = read_back(res, second_hops + chunk, ws);
    ++update.counters.pair_chunks;
    update.counters.extra_syncs += first > 0 ? 1 : 0;
    for_each_chunk(walks, walk_chunk, [&](const std::uint64_t from, const std::uint64_t to) {
      launch_flat(res, second_hops, chunk, from, to,
                  lean_length_4<pass_t>{p, pair_change, pair_vertex}, counts);
      ++update.counters.walk_chunks;
    });
  });
}

}  // namespace

template <typename edge_t>
void cycle_count_lean_begin(const resources& res, const cycle_device_graph<edge_t>& graph,
                            cycle_count_lean_update& update,
                            cycle_count_lean_workspace<edge_t>& ws) {
  DYNG_EXPECTS(update.length >= 2 && update.length <= cycle_count_lean_max_length,
               "cycle_count: the lean engine counts cycles of 2 to ", cycle_count_lean_max_length,
               " vertices, not ", update.length);
  DYNG_EXPECTS(update.knobs.pair_chunk > 0 && update.knobs.walk_chunk > 0,
               "cycle_count: a chunk of the lean engine holds at least one element");
  const scoped_device guard(res.device());
  const cudaStream_t stream = native(res);
  if (ws.host_totals.size() < lean_totals + 1) {
    ws.host_totals = buffer<unsigned long long>(
        lean_totals + 1, res.stream(), resources_access::staging_memory(res), res.device());
  }
  unsigned long long* totals = ws.totals.reserve(res, lean_totals);
  DYNG_CUDA_TRY(cudaMemsetAsync(totals, 0, sizeof(unsigned long long) * lean_totals, stream));
  update.counters = {};
  update.counters.path = cycle_count_lean_path::walk;
  const std::uint64_t changes = std::uint64_t{update.deletions} + update.insertions;
  if (update.knobs.path != cycle_count_lean_path::automatic || update.length < 3 || changes == 0) {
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
  update.counters.planned_walks = read_back(res, planned, ws);
}

template <typename edge_t>
void cycle_count_lean_minus(const resources& res, const cycle_device_graph<edge_t>& graph,
                            const std::int32_t* marks, cycle_count_lean_update& update,
                            cycle_count_lean_workspace<edge_t>& ws) {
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
DYNG_REGISTER_KERNEL(lean_mark_kernel<lean_plain_rows<std::int32_t>>);
DYNG_REGISTER_KERNEL(lean_mark_kernel<lean_plain_rows<std::int64_t>>);

}  // namespace dyng::detail
