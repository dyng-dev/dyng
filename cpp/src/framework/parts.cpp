// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file parts.cpp
 * @brief The parts of a run: the check of a placement, the streams and pools of the parts, the
 *        poison and the reports.
 */
#include "framework/parts.hpp"

#include "core/budget_counters.hpp"

#include <dyng/config.hpp>
#include <dyng/core/copy.hpp>
#include <dyng/core/logging.hpp>
#include <dyng/core/stream.hpp>

#include <algorithm>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <optional>

#if DYNG_HAS_CUDA
#include "util/cuda_check.hpp"

#include <cuda_runtime_api.h>
#endif

namespace dyng::detail::framework {

namespace {

// ------------------------------------------------------------------------------------------------
// The placement
// ------------------------------------------------------------------------------------------------

/// The one device of a host backend. It has as many multiprocessors as there are parts, so each
/// part gets one block.
cuda_device_properties host_card(int device, std::size_t num_parts) {
  DYNG_EXPECTS(device == 0, "device ", device,
               " does not exist: on a host backend every part is on device 0");
  cuda_device_properties card;
  card.ordinal = 0;
  card.name = "host";
  card.multiprocessor_count = static_cast<int>(num_parts);
  card.cooperative_launch = true;
  card.memory_pools = true;
  return card;
}

/// Whether a kernel on `device` can read and write the memory of `other`.
bool can_access_peer([[maybe_unused]] int device, [[maybe_unused]] int other) {
#if DYNG_HAS_CUDA
  int can = 0;
  DYNG_CUDA_TRY(cudaDeviceCanAccessPeer(&can, device, other));
  return can != 0;
#else
  return false;
#endif
}

// ------------------------------------------------------------------------------------------------
// The memory of the parts
// ------------------------------------------------------------------------------------------------

/// Fill device memory on a stream.
void fill_device([[maybe_unused]] int device, [[maybe_unused]] stream_ref stream,
                 [[maybe_unused]] void* ptr, [[maybe_unused]] unsigned char byte,
                 [[maybe_unused]] std::size_t bytes) {
#if DYNG_HAS_CUDA
  const scoped_device guard(device);
  DYNG_CUDA_TRY(cudaMemsetAsync(ptr, byte, bytes, static_cast<cudaStream_t>(stream.get())));
#else
  DYNG_FAIL("device memory in a build without CUDA");
#endif
}

/// A memory resource that fills every allocation of another one. The fill of device memory is queued
/// on the stream of the allocation, before all later work on that stream; other streams must wait
/// for it (part_group::make_array).
class poisoning_memory_resource {
 public:
  poisoning_memory_resource(memory_resource_ref upstream, unsigned char byte, int device)
      : upstream_(upstream), byte_(byte), device_(device) {}

  void* allocate(stream_ref stream, std::size_t bytes, std::size_t alignment) {
    void* const ptr = upstream_.allocate(stream, bytes, alignment);
    try {
      fill(stream, ptr, bytes);
    } catch (...) {
      upstream_.deallocate(stream, ptr, bytes, alignment);
      throw;
    }
    return ptr;
  }
  void deallocate(stream_ref stream, void* ptr, std::size_t bytes, std::size_t alignment) noexcept {
    upstream_.deallocate(stream, ptr, bytes, alignment);
  }
  void* allocate_sync(std::size_t bytes, std::size_t alignment) {
    void* const ptr = upstream_.allocate_sync(bytes, alignment);
    try {
      const stream_ref stream{};
      fill(stream, ptr, bytes);
      if (space() == memory_space::device) {
        cuda_synchronize(device_, stream);
      }
    } catch (...) {
      upstream_.deallocate_sync(ptr, bytes, alignment);
      throw;
    }
    return ptr;
  }
  void deallocate_sync(void* ptr, std::size_t bytes, std::size_t alignment) noexcept {
    upstream_.deallocate_sync(ptr, bytes, alignment);
  }
  [[nodiscard]] memory_space space() const noexcept {
    return upstream_.space();
  }

 private:
  void fill(stream_ref stream, void* ptr, std::size_t bytes) const {
    if (ptr == nullptr || bytes == 0) {
      return;
    }
    if (space() == memory_space::device) {
      fill_device(device_, stream, ptr, byte_, bytes);
    } else {
      std::memset(ptr, byte_, bytes);
    }
  }

  memory_resource_ref upstream_;
  unsigned char byte_;
  int device_;
};

#if DYNG_HAS_CUDA

/// A memory pool on one card: closed to other cards, or open to those that it is made with.
class card_pool {
 public:
  /**
   * @param[in] device    The card.
   * @param[in] others    Other cards whose kernels may read and write the memory; may be empty.
   * @param[in] make_room Called when the card has no memory for an allocation, which is then tried
   *                      once more.
   */
  card_pool(int device, const std::vector<int>& others, std::function<void()> make_room)
      : device_(device), make_room_(std::move(make_room)) {
    const scoped_device guard(device);
    cudaMemPoolProps props{};
    props.allocType = cudaMemAllocationTypePinned;
    props.handleTypes = cudaMemHandleTypeNone;
    props.location.type = cudaMemLocationTypeDevice;
    props.location.id = device;
    DYNG_CUDA_TRY(cudaMemPoolCreate(&pool_, &props));
    try {
      // Freed memory stays in the pool, as in cuda_async_memory_resource.
      std::uint64_t threshold = std::numeric_limits<std::uint64_t>::max();
      DYNG_CUDA_TRY(cudaMemPoolSetAttribute(pool_, cudaMemPoolAttrReleaseThreshold, &threshold));
      std::vector<cudaMemAccessDesc> access;
      for (const int other : others) {
        cudaMemAccessDesc entry{};
        entry.location.type = cudaMemLocationTypeDevice;
        entry.location.id = other;
        entry.flags = cudaMemAccessFlagsProtReadWrite;
        access.push_back(entry);
      }
      if (!access.empty()) {
        DYNG_CUDA_TRY(cudaMemPoolSetAccess(pool_, access.data(), access.size()));
      }
    } catch (...) {
      DYNG_CUDA_TRY_NO_THROW(cudaMemPoolDestroy(pool_));
      throw;
    }
  }
  card_pool(const card_pool&) = delete;
  card_pool& operator=(const card_pool&) = delete;
  card_pool(card_pool&&) = delete;
  card_pool& operator=(card_pool&&) = delete;
  ~card_pool() {
    DYNG_CUDA_TRY_NO_THROW(cudaMemPoolDestroy(pool_));
  }

  void* allocate(stream_ref stream, std::size_t bytes, std::size_t alignment) {
    DYNG_EXPECTS(alignment <= 256, "alignment ", alignment, " is above 256 bytes");
    if (bytes == 0) {
      return nullptr;
    }
    const scoped_device guard(device_);
    note_allocation(bytes);  // invariant I9 (counts only with DYNG_DEBUG_BUDGETS)
    void* ptr = nullptr;
    cudaError_t status = cudaMallocFromPoolAsync(&ptr, bytes, pool_, native(stream));
    if (status == cudaErrorMemoryAllocation) {
      (void)cudaGetLastError();
      make_room_();
      status = cudaMallocFromPoolAsync(&ptr, bytes, pool_, native(stream));
    }
    if (status == cudaErrorMemoryAllocation) {
      (void)cudaGetLastError();
      throw out_of_memory_error(concat_message("dyng: device allocation of ", bytes,
                                               " bytes for a part on CUDA device ", device_,
                                               " failed (", cudaGetErrorString(status), ")"));
    }
    if (status != cudaSuccess) {
      throw_cuda_error(status, "cudaMallocFromPoolAsync", __FILE__, __LINE__);
    }
    return ptr;
  }
  void deallocate(stream_ref stream, void* ptr, std::size_t /*bytes*/,
                  std::size_t /*alignment*/) noexcept {
    if (ptr == nullptr) {
      return;
    }
    try {
      const scoped_device guard(device_);
      DYNG_CUDA_TRY_NO_THROW(cudaFreeAsync(ptr, native(stream)));
    } catch (...) {
      // The device could not be made current: the memory returns with the pool.
    }
  }
  void* allocate_sync(std::size_t bytes, std::size_t alignment) {
    void* const ptr = allocate(stream_ref{}, bytes, alignment);
    cuda_synchronize(device_, stream_ref{});
    return ptr;
  }
  void deallocate_sync(void* ptr, std::size_t bytes, std::size_t alignment) noexcept {
    deallocate(stream_ref{}, ptr, bytes, alignment);
    try {
      cuda_synchronize(device_, stream_ref{});
    } catch (...) {
      // A sticky error of the context; the next checked call reports it.
    }
  }
  [[nodiscard]] memory_space space() const noexcept {
    return memory_space::device;
  }

  /// What the pool holds: in use, and freed but kept.
  [[nodiscard]] std::size_t held_bytes() const {
    const scoped_device guard(device_);
    std::uint64_t bytes = 0;
    DYNG_CUDA_TRY(cudaMemPoolGetAttribute(pool_, cudaMemPoolAttrReservedMemCurrent, &bytes));
    return static_cast<std::size_t>(bytes);
  }
  /// Gives the memory that is not in use back to the card.
  void trim() {
    const scoped_device guard(device_);
    DYNG_CUDA_TRY(cudaMemPoolTrimTo(pool_, 0));
  }

 private:
  static cudaStream_t native(stream_ref stream) noexcept {
    return static_cast<cudaStream_t>(stream.get());
  }

  int device_;
  std::function<void()> make_room_;
  cudaMemPool_t pool_ = nullptr;
};

/// A stream of a part.
class part_stream {
 public:
  explicit part_stream(int device) {
    const scoped_device guard(device);
    // Non-blocking: work on the legacy default stream of the process does not wait for it.
    DYNG_CUDA_TRY(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
  }
  part_stream(const part_stream&) = delete;
  part_stream& operator=(const part_stream&) = delete;
  part_stream(part_stream&&) = delete;
  part_stream& operator=(part_stream&&) = delete;
  ~part_stream() {
    DYNG_CUDA_TRY_NO_THROW(cudaStreamDestroy(stream_));
  }
  [[nodiscard]] stream_ref get() const noexcept {
    return stream_ref(stream_);
  }

 private:
  cudaStream_t stream_ = nullptr;
};

#endif  // DYNG_HAS_CUDA

/// The fill of the poison, or nothing for part_poison::off.
std::optional<unsigned char> fill_byte(part_poison poison) {
  switch (poison) {
    case part_poison::pattern:
      return part_poison_byte;
    case part_poison::zero:
      return static_cast<unsigned char>(0);
    case part_poison::off:
      break;
  }
  return std::nullopt;
}

}  // namespace

std::vector<int> part_blocks(const resources& base, const std::vector<int>& devices) {
  if (base.get_backend() == backend::cuda) {
    return part_blocks(devices, query_cuda_device, can_access_peer);
  }
  return part_blocks(
      devices, [&](int device) { return host_card(device, devices.size()); }, can_access_peer);
}

std::vector<int> part_blocks(const std::vector<int>& devices,
                             const std::function<cuda_device_properties(int)>& card,
                             const std::function<bool(int, int)>& can_access) {
  DYNG_EXPECTS(!devices.empty(), "a group needs at least one part");
  DYNG_EXPECTS(devices.size() <= static_cast<std::size_t>(max_parts), "a group has at most ",
               max_parts, " parts, not ", devices.size());
  std::map<int, int> parts_on;  // device -> parts
  for (const int device : devices) {
    ++parts_on[device];
  }
  std::map<int, int> blocks_on;  // device -> blocks of each of its parts
  for (const auto& [device, parts] : parts_on) {
    const cuda_device_properties props = card(device);
    const auto refuse = [&, id = device](const auto&... why) {
      throw not_supported_error(
          concat_message("dyng: CUDA device ", id, " (", props.name, ") ", why...));
    };
    if (!props.cooperative_launch) {
      refuse("does not support cooperative launch, which the kernels of a part need");
    }
    if (!props.memory_pools) {
      refuse("does not support stream-ordered allocation (cudaMallocAsync), which parts need");
    }
    if (parts > props.multiprocessor_count) {
      refuse("has ", props.multiprocessor_count, " multiprocessors for ", parts,
             " parts; each part needs at least one");
    }
    blocks_on[device] = props.multiprocessor_count / parts;
  }
  for (const auto& [first, first_parts] : parts_on) {
    for (const auto& [second, second_parts] : parts_on) {
      if (first != second && !can_access(first, second)) {
        throw not_supported_error(
            concat_message("dyng: CUDA device ", first, " cannot access the memory of CUDA device ",
                           second, " (no peer access); parts on both need it"));
      }
    }
  }
  std::vector<int> blocks;
  blocks.reserve(devices.size());
  for (const int device : devices) {
    blocks.push_back(blocks_on[device]);
  }
  return blocks;
}

// ------------------------------------------------------------------------------------------------
// The group
// ------------------------------------------------------------------------------------------------

/// One part. The members are destroyed from the last to the first: buffers and workspaces before
/// the memory they came from, the memory before the stream it was released on.
struct part_group::part_state {
#if DYNG_HAS_CUDA
  std::optional<part_stream> stream;
  std::optional<card_pool> pool;  ///< private: closed to other cards
#endif
  std::optional<poisoning_memory_resource> poisoned;           ///< around the private memory
  memory_resource_ref shared{default_host_memory_resource()};  ///< of arrays that others reach
  std::optional<resources> res;
  buffer<part_report> report;
};

/// The memory that the parts on one card share with other cards.
struct shared_state {
#if DYNG_HAS_CUDA
  std::optional<card_pool> pool;
#endif
  std::optional<poisoning_memory_resource> poisoned;
};

struct part_group::group_state {
  std::vector<int> devices;
  std::vector<int> blocks;
  part_options options;
  std::vector<std::string> arrays;     ///< the name of every array made so far
  std::map<int, shared_state> shared;  ///< device -> memory; outlives the parts
  std::array<part_state, max_parts> parts;

  /// Waits for the parts on a card and gives what its pools do not use back to it. Also called while
  /// the group is made, when some parts have nothing yet.
  void make_room([[maybe_unused]] int device) {
#if DYNG_HAS_CUDA
    // Memory whose release is queued behind a kernel is still in use.
    for (std::size_t part = 0; part < devices.size(); ++part) {
      if (devices[part] == device && parts[part].res.has_value()) {
        parts[part].res->synchronize();
      }
    }
    for (std::size_t part = 0; part < devices.size(); ++part) {
      if (devices[part] == device && parts[part].pool.has_value()) {
        parts[part].pool->trim();
      }
    }
    if (const auto open = shared.find(device); open != shared.end() && open->second.pool) {
      open->second.pool->trim();
    }
#endif
  }
};

part_group::part_group(const resources& base, std::vector<int> devices, part_options options)
    : state_(std::make_unique<group_state>()) {
  const drain_parts_on_exception drain(*this);  // the fills and resets of the first parts
  state_->blocks = part_blocks(base, devices);  // every refusal
  state_->devices = std::move(devices);
  state_->options = options;
  const std::optional<unsigned char> byte = fill_byte(options.poison);
  const bool on_cuda = base.get_backend() == backend::cuda;
  // The pools end with the state, so they can refer to it.
  [[maybe_unused]] const auto make_room = [state = state_.get()](int device) {
    return [state, device] { state->make_room(device); };
  };

  for (const int device : state_->devices) {
    if (state_->shared.count(device) != 0) {
      continue;
    }
    shared_state& shared = state_->shared[device];
    memory_resource_ref memory = default_host_memory_resource();
#if DYNG_HAS_CUDA
    if (on_cuda) {
      std::vector<int> others = state_->devices;
      std::sort(others.begin(), others.end());
      others.erase(std::unique(others.begin(), others.end()), others.end());
      others.erase(std::find(others.begin(), others.end(), device));
      memory = shared.pool.emplace(device, others, make_room(device));
    }
#endif
    if (byte.has_value()) {
      memory = shared.poisoned.emplace(memory, *byte, device);
    }
    for (int part = 0; part < num_parts(); ++part) {
      if (state_->devices[static_cast<std::size_t>(part)] == device) {
        state_->parts[static_cast<std::size_t>(part)].shared = memory;
      }
    }
  }

  for (int part = 0; part < num_parts(); ++part) {
    part_state& state = state_->parts[static_cast<std::size_t>(part)];
    memory_resource_ref memory = default_host_memory_resource();
#if DYNG_HAS_CUDA
    if (on_cuda) {
      const int device = state_->devices[static_cast<std::size_t>(part)];
      state.stream.emplace(device);
      memory = state.pool.emplace(device, std::vector<int>{}, make_room(device));
      state.res.emplace(resources::cuda(device, state.stream->get(), base.num_threads()));
    }
#endif
    if (!on_cuda) {
      state.res.emplace(base.get_backend() == backend::openmp
                            ? resources::openmp(base.num_threads())
                            : resources::sequential());
    }
    if (byte.has_value()) {
      memory = state.poisoned.emplace(memory, *byte, state.res->device());
    }
    state.res->set_memory_resource(memory);
    state.report = buffer<part_report>(*state.res, 1);
  }
  reset_reports();
}

part_group::~part_group() {
  wait_noexcept();
}

int part_group::num_parts() const noexcept {
  return static_cast<int>(state_->devices.size());
}

void part_group::expect_part(int part) const {
  DYNG_EXPECTS(part >= 0 && part < num_parts(), "part ", part, " does not exist; the group has ",
               num_parts(), " part(s)");
}

int part_group::device(int part) const {
  expect_part(part);
  return state_->devices[static_cast<std::size_t>(part)];
}

int part_group::blocks(int part) const {
  expect_part(part);
  return state_->blocks[static_cast<std::size_t>(part)];
}

const part_options& part_group::options() const noexcept {
  return state_->options;
}

const resources& part_group::res(int part) const {
  expect_part(part);
  return *state_->parts[static_cast<std::size_t>(part)].res;
}

memory_resource_ref part_group::memory(int part, part_access access) const {
  return access == part_access::own ? res(part).memory()
                                    : state_->parts[static_cast<std::size_t>(part)].shared;
}

void part_group::poison_scratch() const noexcept {
  if (state_->options.poison == part_poison::off) {
    return;
  }
  for (std::size_t part = 0; part < state_->devices.size(); ++part) {
    state_->parts[part].res->release_workspaces();
  }
}

std::size_t part_group::held_bytes(int device) const {
  const auto shared = state_->shared.find(device);
  DYNG_EXPECTS(shared != state_->shared.end(), "no part is on device ", device);
  std::size_t bytes = 0;
#if DYNG_HAS_CUDA
  if (shared->second.pool.has_value()) {
    bytes += shared->second.pool->held_bytes();
  }
  for (std::size_t part = 0; part < state_->devices.size(); ++part) {
    if (state_->devices[part] == device && state_->parts[part].pool.has_value()) {
      bytes += state_->parts[part].pool->held_bytes();
    }
  }
#endif
  return bytes;
}

void part_group::trim_memory() {
  const drain_parts_on_exception drain(*this);  // an error on one card: the parts on the others
  for (const auto& [device, shared] : state_->shared) {
    state_->make_room(device);
  }
}

std::int32_t part_group::add_array(std::string name) {
  state_->arrays.push_back(std::move(name));
  return static_cast<std::int32_t>(state_->arrays.size() - 1);
}

part_report* part_group::report(int part) const {
  expect_part(part);
  return state_->parts[static_cast<std::size_t>(part)].report.data();
}

std::vector<part_report> part_group::read_reports() const {
  synchronize();
  std::vector<part_report> reports;
  reports.reserve(state_->devices.size());
  for (int part = 0; part < num_parts(); ++part) {
    const part_state& state = state_->parts[static_cast<std::size_t>(part)];
    reports.push_back(to_vector(*state.res, state.report.view()).front());
  }
  return reports;
}

std::vector<part_violation> part_group::violations() const {
  std::vector<part_violation> out;
  int reader = 0;
  for (const part_report& report : read_reports()) {
    if (report.violations > 0) {
      part_violation violation;
      violation.what = report.what;
      violation.array = state_->arrays.at(static_cast<std::size_t>(report.array));
      violation.reader = reader;
      violation.owner = report.owner;
      violation.index = report.index;
      violation.count = static_cast<std::int64_t>(report.violations);
      out.push_back(std::move(violation));
    }
    ++reader;
  }
  return out;
}

std::vector<part_counters> part_group::counters() const {
  std::vector<part_counters> out;
  for (const part_report& report : read_reports()) {
    part_counters counters;
    counters.exchanges = static_cast<std::int64_t>(report.exchanges);
    counters.entries_read = static_cast<std::int64_t>(report.entries_read);
    for (std::size_t to = 0; to < counters.bytes_to.size(); ++to) {
      counters.bytes_to[to] = static_cast<std::int64_t>(report.bytes_to[to]);
    }
    out.push_back(counters);
  }
  return out;
}

void part_group::reset_reports() {
  const drain_parts_on_exception drain(*this);  // the copies of the first parts
  synchronize();
  const std::vector<part_report> zeros(1);
  for (int part = 0; part < num_parts(); ++part) {
    part_state& state = state_->parts[static_cast<std::size_t>(part)];
    copy(*state.res, host_view(zeros), state.report.view());
  }
  synchronize();  // `zeros` ends here
}

std::exception_ptr part_group::wait_for(const std::function<bool(std::size_t)>& wanted) const {
  std::exception_ptr first;
  for (std::size_t part = 0; part < state_->devices.size(); ++part) {
    const std::optional<resources>& res = state_->parts[part].res;
    if (!res.has_value() || !wanted(part)) {
      continue;  // a part has no resources yet if the constructor of the group throws
    }
    try {
      res->synchronize();
    } catch (...) {
      if (first == nullptr) {
        first = std::current_exception();
      }
    }
  }
  return first;
}

void part_group::synchronize() const {
  if (const std::exception_ptr error = wait_for([](std::size_t) { return true; })) {
    std::rethrow_exception(error);
  }
}

std::exception_ptr part_group::wait_for_pieces(
    const std::vector<std::size_t>& size_per_part) const {
  return wait_for([&](std::size_t part) { return size_per_part[part] > 0; });
}

void part_group::wait_noexcept() const noexcept {
  try {
    synchronize();
  } catch (const std::exception& e) {
    try {
      log_message(log_level::error, e.what());
    } catch (...) {
      // A sink that throws: nothing more can be done in a destructor.
    }
  }
}

}  // namespace dyng::detail::framework
