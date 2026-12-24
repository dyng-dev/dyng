// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file part_access.cuh
 * @brief How the kernels of one part reach what other parts own: a view of an array in another
 *        part's memory (`remote_view`), a view of the part's own copies of values that others own
 *        (`ghost_view`), and the counters and the report that a part's kernels write.
 *
 * Parts, their memory and their arrays are made by framework/parts.hpp. An engine takes `checked`
 * as a template parameter of its kernels and starts the instance that `part_options::checked`
 * names. There is no build option for it: every build has both, so a check that a test asks for
 * never turns into no check because of the preset.
 *
 * - `checked = false`: the plain load or store. The view holds a pointer and nothing else.
 * - `checked = true`: the access is tested first. A violation is counted in the report of the part
 *   whose kernel made it, and the first one is kept with its array, the part whose memory it
 *   concerns and the index. The memory of a refused access is not touched, and a refused load
 *   returns the poison pattern.
 *
 * | Violation | `remote_view` | `ghost_view` |
 * |---|---|---|
 * | `not_declared` | a load of an array that is not `peers_read`, a store into one that is not `peers_write` | - |
 * | `out_of_range` | an index outside the array of that part | the same |
 * | `poisoned` | a load of an entry that still holds the poison: its owner never wrote it | the same: nobody sent the value |
 *
 * A part may do everything with its own memory, also through a remote_view.
 *
 * **Waiting for another part.** `load()` and `store()` are plain accesses. The compiler may read the
 * word of `while (flag.load(0) != round) {}` once, in front of the loop, and never again. A word that
 * another part changes while a kernel waits for it (a header, a flag, a stop word) is written with
 * `store_now()` and read with `load_now()`, which go to memory every time. They order nothing else:
 * what must arrive before the word needs a fence in front of it.
 *
 * **The poison pattern** is the byte 0xA5 in every byte of the entry. Only types of 4 bytes and more
 * are tested for it, because shorter ones hold it by chance. In a checked run the pattern is
 * reserved: an entry whose real value is the pattern counts as poisoned. The test needs an entry type
 * without padding; `entry_without_padding` says how a type declares that.
 *
 * **What the checks do not find.** A raw pointer into the memory of another part passes them by. On
 * two cards the hardware stops it if the array is `part_access::own` and the parts lie on different
 * cards; otherwise it reads whatever is there, and that is a real value once the owner has written
 * it. A copy that was valid once and missed a later change holds a real value too, so no view can
 * tell: only a wrong result shows it.
 *
 * The header compiles with nvcc and with a host compiler, so its logic is also tested without a GPU
 * (cpp/tests/framework). `DYNG_MUTATION_PARTS_ACCESS_<NAME>` builds one planted error for the
 * mutation tests (CTests `parts.mutation.access_<name>`); the library never defines it.
 */
#pragma once

#include "operators/execution.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace dyng::detail::framework {

/// The most parts of a group.
inline constexpr int max_parts = 8;

/// What the OTHER parts may do with an array of a part. The part itself may do everything.
enum class part_access : std::uint8_t {
  own,         ///< nothing: the array lies in memory that is closed to other cards
  peers_read,  ///< load entries
  peers_write  ///< store entries (an inbox), but not load them
};

/// What a checked view found.
enum class part_violation_kind : std::uint8_t {
  not_declared,  ///< the part_access of the array does not allow the access
  out_of_range,  ///< the index is outside the array
  poisoned       ///< the entry still holds the poison: nobody wrote it
};

/// Every byte of memory that part_poison::pattern filled and nobody wrote since.
inline constexpr unsigned char part_poison_byte = 0xA5;

/**
 * @brief A value whose bytes are all the same, as memory looks after a fill.
 * @tparam value_t Trivially copyable type.
 * @param[in] byte The byte; the default is the poison pattern.
 * @return The value.
 */
template <typename value_t>
[[nodiscard]] DYNG_HD inline value_t part_fill_value(unsigned char byte = part_poison_byte) {
  static_assert(std::is_trivially_copyable_v<value_t>, "parts: entries are copied as bytes");
  value_t value;
  memset(static_cast<void*>(&value), byte, sizeof(value_t));
  return value;
}

/**
 * @brief Whether an entry holds the poison pattern.
 * @tparam value_t Entry type.
 * @param[in] value The entry.
 * @return true if every byte is part_poison_byte; always false for types below 4 bytes.
 */
template <typename value_t>
[[nodiscard]] DYNG_HD inline bool is_part_poison(const value_t& value) {
  if constexpr (sizeof(value_t) < 4) {
    return false;
  } else {
    const auto* const bytes = reinterpret_cast<const unsigned char*>(&value);
    for (std::size_t b = 0; b < sizeof(value_t); ++b) {
      if (bytes[b] != part_poison_byte) {
        return false;
      }
    }
    return true;
  }
}

/**
 * @brief Whether every byte of an entry belongs to a member. A checked view compares all bytes with
 *        the poison, and padding, which nobody writes, would make a written entry look unwritten.
 *
 * The language can tell for types without floating-point members. A struct with one, such as
 * `struct offer { std::uint32_t id; float distance; };`, says it itself, in this namespace:
 *
 *     static_assert(sizeof(offer) == sizeof(std::uint32_t) + sizeof(float));
 *     template <>
 *     struct entry_without_padding<offer> : std::true_type {};
 * @tparam value_t Entry type.
 */
template <typename value_t>
struct entry_without_padding
    : std::bool_constant<std::is_floating_point_v<value_t> ||
                         std::has_unique_object_representations_v<value_t>> {};

/// Whether a kernel can wait for a word of this type: one load or store of the hardware.
template <typename value_t>
inline constexpr bool is_waitable_word =
    std::is_integral_v<value_t> && (sizeof(value_t) == 4 || sizeof(value_t) == 8);

/**
 * @brief Read a word that another part or thread may change while the kernel runs, from memory each
 *        time.
 * @tparam value_t An integer of 4 or 8 bytes.
 * @param[in] p The word.
 * @return Its value.
 */
template <typename value_t>
[[nodiscard]] DYNG_HD inline value_t load_word_now(const value_t* p) {
  static_assert(is_waitable_word<value_t>,
                "parts: a kernel waits for an integer of 4 or 8 bytes, which arrives in one piece");
#if defined(__CUDA_ARCH__)
  return *static_cast<const volatile value_t*>(p);
#else
  return __atomic_load_n(p, __ATOMIC_RELAXED);
#endif
}

/**
 * @brief Write a word that another part or thread may be waiting for. The store happens where it
 *        stands and is not merged with a later one.
 * @tparam value_t An integer of 4 or 8 bytes.
 * @param[out] p     The word.
 * @param[in]  value The value.
 */
template <typename value_t>
DYNG_HD inline void store_word_now(value_t* p, value_t value) {
  static_assert(is_waitable_word<value_t>,
                "parts: a kernel waits for an integer of 4 or 8 bytes, which arrives in one piece");
#if defined(__CUDA_ARCH__)
  *static_cast<volatile value_t*>(p) = value;
#else
  __atomic_store_n(p, value, __ATOMIC_RELAXED);
#endif
}

/**
 * @brief What the kernels of one part count and report. It lies in the private memory of the part;
 *        part_group::counters() and violations() read it. All threads of the part may write at once.
 *
 * **Every call is an atomic on one address, also in a release**, and the card does them one after
 * the other: 65,536 threads that count once take tens of microseconds, more than an exchange. So a
 * thread adds up what it counts and calls add_entries_read() once, when its kernel ends; a count that
 * is needed earlier is added at most once per warp and round.
 */
struct part_report {
  std::uint64_t exchanges;            ///< exchanges with the other parts
  std::uint64_t entries_read;         ///< entries of the graph that the part read
  std::uint64_t bytes_to[max_parts];  ///< bytes written for each part

  std::uint64_t violations;  ///< how many accesses a checked view refused
  // The first of them. Valid if violations > 0.
  std::int64_t index;        ///< the index
  std::int32_t array;        ///< the number of the array in the group
  std::int32_t owner;        ///< the part whose memory was meant
  part_violation_kind what;  ///< what was wrong

  /// @brief Count one exchange. One thread of the part calls it per exchange.
  DYNG_HD void add_exchange() {
    operators::atomic_add(&exchanges, 1);
  }

  /// @brief Count entries of the graph that the part read: once per thread, when its kernel ends.
  /// @param[in] count How many.
  DYNG_HD void add_entries_read(std::uint64_t count) {
    operators::atomic_add(&entries_read, count);
  }

  /// @brief Count bytes that the part wrote for part `to`. @param[in] to The part.
  /// @param[in] bytes How many.
  DYNG_HD void add_bytes_to(int to, std::uint64_t bytes) {
    operators::atomic_add(&bytes_to[to], bytes);
  }

  /**
   * @brief Count a violation and keep it if it is the first one.
   * @param[in] kind      What was wrong.
   * @param[in] in_array  The number of the array.
   * @param[in] of_part   The part whose memory was meant.
   * @param[in] at        The index.
   */
  DYNG_HD void add_violation(part_violation_kind kind, std::int32_t in_array, std::int32_t of_part,
                             std::int64_t at) {
    if (operators::atomic_add(&violations, 1) == 0) {
      what = kind;
      array = in_array;
      owner = of_part;
      index = at;
    }
  }
};

/**
 * @brief The entries of one array of one part, with what a checked access needs to know about them.
 * @tparam value_t Entry type: trivially copyable and, from 4 bytes on, without padding.
 */
template <typename value_t>
struct checked_entries {
  static_assert(std::is_trivially_copyable_v<value_t>, "parts: entries are copied as bytes");
  static_assert(
      sizeof(value_t) < 4 || entry_without_padding<value_t>::value,
      "parts: a checked view compares every byte of an entry with the poison, so the entry "
      "type must have no padding. If it has none and a floating-point member keeps the "
      "compiler from knowing, specialize dyng::detail::framework::entry_without_padding");

  value_t* data = nullptr;        ///< the first entry
  std::int64_t size = 0;          ///< the number of entries
  part_report* report = nullptr;  ///< the report of the part whose kernel holds the view
  std::int32_t array = -1;        ///< the number of the array in its group
  std::int32_t owner = -1;        ///< the part whose memory it is

  /**
   * @brief Whether an access may go to memory; if not, it is reported.
   * @param[in] declared Whether the array's part_access allows it.
   * @param[in] i        The index.
   * @return true if it is declared and in range.
   */
  [[nodiscard]] DYNG_HD bool admits([[maybe_unused]] bool declared, std::int64_t i) const {
#ifndef DYNG_MUTATION_PARTS_ACCESS_DECLARATION_IGNORED
    if (!declared) {
      report->add_violation(part_violation_kind::not_declared, array, owner, i);
      return false;
    }
#endif
#ifndef DYNG_MUTATION_PARTS_ACCESS_RANGE_IGNORED
    if (i < 0 || i >= size) {
      report->add_violation(part_violation_kind::out_of_range, array, owner, i);
      return false;
    }
#endif
    return true;
  }

  /**
   * @brief Load an entry.
   * @param[in] declared Whether the array's part_access allows it.
   * @param[in] i        The index.
   * @return The entry, or the poison pattern if the load was refused or found it.
   */
  [[nodiscard]] DYNG_HD value_t load(bool declared, std::int64_t i) const {
    return admits(declared, i) ? expect_written(data[i], i) : part_fill_value<value_t>();
  }

  /**
   * @brief load() of a word that the kernel waits for (load_word_now()).
   * @param[in] declared Whether the array's part_access allows it.
   * @param[in] i        The index.
   * @return As load(). The word needs a first value before anyone waits for it.
   */
  [[nodiscard]] DYNG_HD value_t load_now(bool declared, std::int64_t i) const {
    return admits(declared, i) ? expect_written(load_word_now(data + i), i)
                               : part_fill_value<value_t>();
  }

  /**
   * @brief Store an entry, unless the store is refused.
   * @param[in] declared Whether the array's part_access allows it.
   * @param[in] i        The index.
   * @param[in] value    The entry.
   */
  DYNG_HD void store(bool declared, std::int64_t i, const value_t& value) const {
    if (admits(declared, i)) {
      data[i] = value;
    }
  }

  /**
   * @brief store() of a word that a kernel waits for (store_word_now()).
   * @param[in] declared Whether the array's part_access allows it.
   * @param[in] i        The index.
   * @param[in] value    The word.
   */
  DYNG_HD void store_now(bool declared, std::int64_t i, value_t value) const {
    if (admits(declared, i)) {
      store_word_now(data + i, value);
    }
  }

 private:
  /// Reports entry i if it still holds the poison, and passes it on. It gets a copy: the entry in
  /// memory may change meanwhile.
  DYNG_HD value_t expect_written(value_t value, [[maybe_unused]] std::int64_t i) const {
#ifndef DYNG_MUTATION_PARTS_ACCESS_POISON_IGNORED
    if (is_part_poison(value)) {
      report->add_violation(part_violation_kind::poisoned, array, owner, i);
    }
#endif
    return value;
  }
};

/**
 * @brief An array in the memory of another part (or of the part itself).
 * @tparam value_t Entry type.
 * @tparam checked Whether every access is tested (the file comment).
 */
template <typename value_t, bool checked>
class remote_view;

/// The view of a release: a pointer, and the plain access.
template <typename value_t>
class remote_view<value_t, false> {
 public:
  /// @brief A view of nothing.
  remote_view() = default;
  /// @brief View an array. @param[in] data Its first entry.
  DYNG_HD explicit remote_view(value_t* data) : data_(data) {}

  /// @brief Load an entry. Not for a loop that waits for another part: load_now().
  /// @param[in] i The index. @return The entry.
  [[nodiscard]] DYNG_HD value_t load(std::int64_t i) const {
    return data_[i];
  }
  /// @brief Store an entry. @param[in] i The index. @param[in] value The entry.
  DYNG_HD void store(std::int64_t i, const value_t& value) const {
    data_[i] = value;
  }
  /// @brief Load a word that another part changes while the kernel waits, from memory each time.
  /// @param[in] i The index. @return The word.
  [[nodiscard]] DYNG_HD value_t load_now(std::int64_t i) const {
    return load_word_now(data_ + i);
  }
  /// @brief Store a word that a kernel of another part waits for. Fences around it are the caller's.
  /// @param[in] i The index. @param[in] value The word.
  DYNG_HD void store_now(std::int64_t i, value_t value) const {
    store_word_now(data_ + i, value);
  }

 private:
  value_t* data_ = nullptr;
};

/// The view of a test: every access is tested and a violation reported.
template <typename value_t>
class remote_view<value_t, true> {
 public:
  /// @brief A view of nothing: it must not be used.
  remote_view() = default;
  /**
   * @brief View an array.
   * @param[in] entries   The array and the report of the reader.
   * @param[in] may_load  Whether the reader declared loads.
   * @param[in] may_store Whether the reader declared stores.
   */
  DYNG_HD remote_view(const checked_entries<value_t>& entries, bool may_load, bool may_store)
      : entries_(entries), may_load_(may_load), may_store_(may_store) {}

  /// @brief Load an entry. Not for a loop that waits for another part: load_now().
  /// @param[in] i The index. @return The entry, or the poison pattern.
  [[nodiscard]] DYNG_HD value_t load(std::int64_t i) const {
    return entries_.load(may_load_, i);
  }
  /// @brief Store an entry. @param[in] i The index. @param[in] value The entry.
  DYNG_HD void store(std::int64_t i, const value_t& value) const {
    entries_.store(may_store_, i, value);
  }
  /// @brief Load a word that another part changes while the kernel waits, from memory each time.
  /// @param[in] i The index. @return The word, or the poison pattern.
  [[nodiscard]] DYNG_HD value_t load_now(std::int64_t i) const {
    return entries_.load_now(may_load_, i);
  }
  /// @brief Store a word that a kernel of another part waits for. Fences around it are the caller's.
  /// @param[in] i The index. @param[in] value The word.
  DYNG_HD void store_now(std::int64_t i, value_t value) const {
    entries_.store_now(may_store_, i, value);
  }

 private:
  checked_entries<value_t> entries_;
  bool may_load_ = false;
  bool may_store_ = false;
};

/**
 * @brief A part's own copies of values that other parts own. A copy is valid once the owner's value
 *        was sent and stored; until then it holds the poison, and a checked load finds that.
 * @tparam value_t Entry type.
 * @tparam checked Whether every access is tested (the file comment).
 */
template <typename value_t, bool checked>
class ghost_view;

/// The view of a release: a pointer, and the plain access.
template <typename value_t>
class ghost_view<value_t, false> : public remote_view<value_t, false> {
 public:
  using remote_view<value_t, false>::remote_view;
};

/// The view of a test: every access is tested and a violation reported.
template <typename value_t>
class ghost_view<value_t, true> : public remote_view<value_t, true> {
 public:
  /// @brief A view of nothing: it must not be used.
  ghost_view() = default;
  /// @brief View an array of the part itself. @param[in] entries The array and the part's report.
  DYNG_HD explicit ghost_view(const checked_entries<value_t>& entries)
      : remote_view<value_t, true>(entries, true, true) {}
};

}  // namespace dyng::detail::framework
