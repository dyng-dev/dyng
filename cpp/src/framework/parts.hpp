// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file parts.hpp
 * @brief Parts: how an algorithm runs on several GPUs, or as if it did on one. A `part_group` gives
 *        each part a stream, a private memory pool and its share of a card; a `part_array` is an
 *        array with a piece in the memory of every part. No public call reaches this file.
 *
 * A part is what one GPU does in a run on several GPUs: it owns a piece of the data, runs its own
 * kernels and learns what other parts know only through arrays that say so. Several parts may share
 * one card. They then run at the same time in kernels that wait for each other, which takes p parts
 * to one GPU: right for the results and for what is counted, not for time.
 *
 * **Blocks.** Kernels that wait for each other must all be resident. A part runs its cooperative
 * kernels with `blocks(part)` blocks of `part_block_size` threads: the multiprocessors of its card
 * divided by the parts on that card. With more blocks a later part never starts.
 *
 * **Two pools.** Everything allocated through `res(part)`, and every array with `part_access::own`,
 * comes from a pool of the part that is closed to other cards: a kernel on another card that reads
 * it ends with cudaErrorIllegalAddress. Arrays with `peers_read` and `peers_write` come from a
 * second pool per card that is open to the other cards of the group (cudaMemPoolSetAccess;
 * cudaDeviceEnablePeerAccess does not open a pool). Parts on one card share its address space, so
 * between them neither pool is closed.
 *
 * **Poison.** With `part_options::poison` every allocation of both pools is filled before anyone
 * gets the pointer, so a value that a part never got is not there by luck. Two fills are needed: the
 * pattern is found by the checked views (framework/part_access.cuh), and a result that differs
 * between the pattern and zeros depends on memory that nobody wrote.
 *
 * **Host backends.** The device of every part is 0, there are no streams and the pools are host
 * memory, so the logic runs without a GPU.
 *
 * **Threads and lifetime.** One group is used by one host thread at a time. Arrays, buffers and
 * copies of `res(part)` must end before their group. The streams belong to the group: this is the
 * one place where dynG creates streams.
 */
#pragma once

#include "core/cuda_runtime.hpp"
#include "framework/part_access.cuh"

#include <dyng/core/array_view.hpp>
#include <dyng/core/buffer.hpp>
#include <dyng/core/error.hpp>
#include <dyng/core/memory.hpp>
#include <dyng/core/resources.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace dyng::detail::framework {

/// Threads per block of the cooperative kernels of a part.
inline constexpr int part_block_size = 1024;

/// What the memory of the parts holds before anyone writes it.
enum class part_poison : std::uint8_t {
  off,      ///< whatever was there, as in a release
  pattern,  ///< part_poison_byte in every byte
  zero      ///< zeros: what a value that nobody sent looks like when it does the least harm
};

/// How a group is made.
struct part_options {
  part_poison poison = part_poison::off;  ///< the fill of new memory
  bool checked = false;  ///< which instance of its kernels the engine starts (part_access.cuh)
};

/// What the kernels of one part counted.
struct part_counters {
  std::int64_t exchanges = 0;                      ///< exchanges with the other parts
  std::int64_t entries_read = 0;                   ///< entries of the graph that the part read
  std::array<std::int64_t, max_parts> bytes_to{};  ///< bytes written for each part
};

/// The first access of a part that a checked view refused, and how many there were.
struct part_violation {
  using kind = part_violation_kind;  ///< what can be wrong

  kind what = kind::not_declared;  ///< what was wrong
  std::string array;               ///< the name of the array
  int reader = -1;                 ///< the part whose kernel made the access
  int owner = -1;                  ///< the part whose memory was meant (a ghost_view: the reader)
  std::int64_t index = 0;          ///< the index
  std::int64_t count = 0;          ///< all refused accesses of this reader, this one included
};

/**
 * @brief Check a placement of parts and share the cards out.
 * @param[in] devices    The device of each part.
 * @param[in] card       The properties of a device; throws invalid_argument_error for one that does
 *                       not exist.
 * @param[in] can_access Whether the first device can read and write the memory of the second. It is
 *                       never asked about one device alone: parts on one card need no peer access.
 * @return The blocks of each part: the multiprocessors of its device over the parts on it.
 * @throws invalid_argument_error for no part, for more than max_parts, and from `card`.
 * @throws not_supported_error    if a card has no cooperative launch, no memory pools or more parts
 *                                than multiprocessors (the message names the card), or if two cards
 *                                cannot access each other (the message names the pair).
 */
[[nodiscard]] std::vector<int> part_blocks(const std::vector<int>& devices,
                                           const std::function<cuda_device_properties(int)>& card,
                                           const std::function<bool(int, int)>& can_access);

template <typename value_t>
class part_array;

/// The parts of a run: their streams, memory and reports (the file comment).
class part_group {
 public:
  /**
   * @brief Make a group. Every refusal comes before anything is allocated.
   * @param[in] base    The backend and the number of host threads; its device, stream and memory
   *                    resource are not used.
   * @param[in] devices The device of each part. Parts with equal devices share the card.
   * @param[in] options The poison, and whether the engine shall check its accesses.
   * @throws invalid_argument_error, not_supported_error as part_blocks().
   * @throws out_of_memory_error, cuda_error if the streams, pools or reports cannot be made.
   */
  part_group(const resources& base, std::vector<int> devices, part_options options = {});
  part_group(const part_group&) = delete;             ///< not copyable
  part_group& operator=(const part_group&) = delete;  ///< not copyable
  part_group(part_group&&) = delete;                  ///< not movable: arrays refer to the group
  part_group& operator=(part_group&&) = delete;       ///< not movable
  /// @brief Wait for all parts and release their memory and streams.
  ~part_group();

  /// @brief The number of parts. @return 1 to max_parts.
  [[nodiscard]] int num_parts() const noexcept;
  /// @brief The device of a part. @param[in] part The part. @return Its device, 0 on the host.
  [[nodiscard]] int device(int part) const;
  /// @brief The blocks of a cooperative kernel of a part. @param[in] part The part.
  /// @return The multiprocessors of its device over the parts on it; 1 on the host.
  [[nodiscard]] int blocks(int part) const;
  /// @brief The options of the group. @return What the constructor got.
  [[nodiscard]] const part_options& options() const noexcept;
  /**
   * @brief The resources of a part: its own non-blocking stream, and its private memory.
   * @param[in] part The part.
   * @return Resources on the part's device. Memory that they allocate is closed to other cards.
   */
  [[nodiscard]] const resources& res(int part) const;

  /**
   * @brief Make an array with a piece in the memory of every part.
   * @tparam value_t Entry type.
   * @param[in] name          The name that a violation is reported with.
   * @param[in] access        What the other parts may do with a piece.
   * @param[in] size_per_part The number of entries of each part's piece.
   * @return The array, usable by every part: the call waits for the streams that filled it.
   * @throws invalid_argument_error if there is not one size per part.
   * @throws out_of_memory_error, cuda_error if the allocation fails.
   * @sync
   */
  template <typename value_t>
  [[nodiscard]] part_array<value_t> make_array(std::string name, part_access access,
                                               const std::vector<std::size_t>& size_per_part);

  /**
   * @brief Where the kernels of a part count and report.
   * @param[in] part The part.
   * @return Its report, in the private memory of the part.
   */
  [[nodiscard]] part_report* report(int part) const;

  /**
   * @brief What checked views refused since the last reset_reports().
   * @return The first violation of each part that had one, in the order of the parts.
   * @throws cuda_error if a kernel of a part failed.
   * @sync Waits for all parts.
   */
  [[nodiscard]] std::vector<part_violation> violations() const;

  /**
   * @brief What the kernels counted since the last reset_reports().
   * @return The counters of each part.
   * @throws cuda_error if a kernel of a part failed.
   * @sync Waits for all parts.
   */
  [[nodiscard]] std::vector<part_counters> counters() const;

  /**
   * @brief Forget the violations and set every counter to zero.
   * @throws cuda_error if a kernel of a part failed.
   * @sync Waits for all parts.
   */
  void reset_reports();

  /**
   * @brief Wait for the work of every part.
   * @throws cuda_error with the first error, after every part was waited for.
   * @sync
   */
  void synchronize() const;

 private:
  template <typename value_t>
  friend class part_array;

  struct part_state;
  struct group_state;

  /// Throws unless `part` is one.
  void expect_part(int part) const;
  /// The memory that the pieces of an array of a part come from.
  [[nodiscard]] memory_resource_ref memory(int part, part_access access) const;
  /// The number of a new array; its name outlives it.
  [[nodiscard]] std::int32_t add_array(std::string name);
  /// synchronize() for destructors: errors are logged.
  void wait_noexcept() const noexcept;
  /// The reports of all parts, read back.
  [[nodiscard]] std::vector<part_report> read_reports() const;

  std::unique_ptr<group_state> state_;
};

/**
 * @brief An array with a piece in the memory of every part. It ends before its group.
 *
 * Its end waits for all parts: the memory of a piece is released in the order of its owner's stream,
 * and that stream does not know whether a kernel of another part still uses the piece.
 * @tparam value_t Entry type: trivially copyable; a checked view also needs one without padding.
 */
template <typename value_t>
class part_array {
 public:
  /// @brief No array.
  part_array() = default;
  part_array(const part_array&) = delete;             ///< not copyable
  part_array& operator=(const part_array&) = delete;  ///< not copyable
  /// @brief Take over an array. @param[in,out] other The array; left without one.
  part_array(part_array&& other) noexcept
      : group_(std::exchange(other.group_, nullptr)),
        number_(other.number_),
        access_(other.access_),
        pieces_(std::move(other.pieces_)) {}
  /// @brief End this array and take over another. @param[in,out] other The array; left without one.
  /// @return *this.
  /// @sync Waits for all parts of the group of this array.
  part_array& operator=(part_array&& other) noexcept {
    if (this != &other) {
      release();
      group_ = std::exchange(other.group_, nullptr);
      number_ = other.number_;
      access_ = other.access_;
      pieces_ = std::move(other.pieces_);
    }
    return *this;
  }
  /// @brief Release the memory. @sync Waits for all parts.
  ~part_array() {
    release();
  }

  /**
   * @brief The piece of a part, for its own kernels.
   * @param[in] part The part.
   * @return A view of its memory.
   */
  [[nodiscard]] array_view<value_t> own(int part) {
    return piece(part).view();
  }

  /**
   * @brief The piece of `owner` as the kernels of `reader` reach it.
   *
   * An undeclared access is found by the checked view when it happens, not here.
   * @tparam checked Whether every access is tested.
   * @param[in] reader The part whose kernels get the view.
   * @param[in] owner  The part whose memory it is; may be the reader.
   * @return The view.
   */
  template <bool checked>
  [[nodiscard]] remote_view<value_t, checked> view(int reader, int owner) {
    if constexpr (checked) {
      const bool same = reader == owner;
      return remote_view<value_t, true>(entries(reader, owner),
                                        same || access_ == part_access::peers_read,
                                        same || access_ == part_access::peers_write);
    } else {
      group().expect_part(reader);
      return remote_view<value_t, false>(piece(owner).data());
    }
  }

  /**
   * @brief The piece of a part as its copies of values that other parts own.
   * @tparam checked Whether every access is tested.
   * @param[in] part The part.
   * @return The view, for the kernels of that part.
   */
  template <bool checked>
  [[nodiscard]] ghost_view<value_t, checked> ghost(int part) {
    if constexpr (checked) {
      return ghost_view<value_t, true>(entries(part, part));
    } else {
      return ghost_view<value_t, false>(piece(part).data());
    }
  }

 private:
  friend class part_group;

  part_array(part_group& group, std::int32_t number, part_access access,
             std::vector<buffer<value_t>> pieces)
      : group_(&group), number_(number), access_(access), pieces_(std::move(pieces)) {}

  part_group& group() {
    DYNG_EXPECTS(group_ != nullptr, "this part_array holds no array");
    return *group_;
  }

  buffer<value_t>& piece(int part) {
    group().expect_part(part);
    return pieces_[static_cast<std::size_t>(part)];
  }

  checked_entries<value_t> entries(int reader, int owner) {
    buffer<value_t>& data = piece(owner);
    checked_entries<value_t> out;
    out.data = data.data();
    out.size = static_cast<std::int64_t>(data.size());
    out.report = group().report(reader);
    out.array = number_;
    out.owner = owner;
    return out;
  }

  void release() noexcept {
    if (group_ != nullptr) {
      group_->wait_noexcept();
      pieces_.clear();
      group_ = nullptr;
    }
  }

  part_group* group_ = nullptr;
  std::int32_t number_ = -1;
  part_access access_ = part_access::own;
  std::vector<buffer<value_t>> pieces_;
};

template <typename value_t>
part_array<value_t> part_group::make_array(std::string name, part_access access,
                                           const std::vector<std::size_t>& size_per_part) {
  DYNG_EXPECTS(size_per_part.size() == static_cast<std::size_t>(num_parts()), "array ", name,
               " has ", size_per_part.size(), " sizes for ", num_parts(), " parts");
  std::vector<buffer<value_t>> pieces;
  pieces.reserve(size_per_part.size());
  for (int part = 0; part < num_parts(); ++part) {
    pieces.emplace_back(size_per_part[static_cast<std::size_t>(part)], res(part).stream(),
                        memory(part, access), res(part).device());
  }
  // The allocation and its fill are ordered on the owner's stream only. Without the wait the fill
  // could run after another part wrote into the array.
  synchronize();
  return part_array<value_t>(*this, add_array(std::move(name)), access, std::move(pieces));
}

}  // namespace dyng::detail::framework
