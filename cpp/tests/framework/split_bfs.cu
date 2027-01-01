// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file split_bfs.cu
 * @brief The kernel of the split BFS (split_bfs.hpp has the algorithm and its rules) and the host
 *        side that cuts the graph and starts one kernel per part.
 *
 * **Threads.** The kernel is cooperative and stays until the update is done. Every thread runs the
 * same loops and all decisions come from words that one thread, the leader, wrote before a barrier,
 * so all threads leave a loop together.
 *
 * **Planted errors.** `DYNG_MUTATION_PARTS_<NAME>` builds one error of an exchange, for the check
 * C15 of the conformance kit (CTests `parts.mutation.<name>`):
 *
 * | Name | What is wrong |
 * |---|---|
 * | `MISSING_BARRIER` | the header is sent before all threads wrote their entries |
 * | `EARLY_CLEAR` | the counts of the inboxes are cleared before all threads read them |
 * | `LOST_ENTRY` | entries beyond the capacity of an inbox are dropped, and `more` stays 0 |
 * | `UNDECLARED_READ` | a word is read from the private memory of its owner and not from the copy |
 * | `FIRST_ARC_NOT_SENT` | a part that gets the first arc of a vertex does not get its word |
 *
 * **Delays.** These builds, and the control without an error, have `DYNG_PARTS_TEST_DELAY=1`. The
 * constructor of the engine then sets the inbox capacity and the wait limit, and threads wait at two
 * points of an exchange: `before_last_entry()`, where a thread is about to write its last entry into
 * an inbox, and `before_reading_counts()`, where a thread is about to read how many entries came.
 * Without its barrier each of them then comes too late every time. This needs three things:
 *
 * - The first delay is much longer than the second, or the late entry would still arrive while the
 *   reader waits.
 * - The leader sends the header, so it writes no entry and does not wait, and nothing but the one
 *   barrier lies between the entries and the header.
 * - The leader clears the counts, so it does not wait and takes no entry in.
 *
 * The last two hold for the whole warp of the leader. Threads of one warp wait for each other where
 * their paths meet again, with or without a barrier in the code: an entry that a neighbour of the
 * leader writes is never late.
 */
#include "framework/parts_support.hpp"
#include "framework/split_bfs.hpp"
#include "operators/cuda_execution.cuh"
#include "operators/execution.hpp"
#include "util/cuda_check.hpp"

#include <dyng/core/buffer.hpp>
#include <dyng/core/copy.hpp>
#include <dyng/core/error.hpp>
#include <dyng/core/resources.hpp>

#include <cuda_runtime.h>

#include <cooperative_groups.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#ifndef DYNG_PARTS_TEST_DELAY
#define DYNG_PARTS_TEST_DELAY 0
#endif

namespace dyng::test {

namespace {

using detail::operators::atomic_load;
using detail::operators::atomic_min;
using detail::operators::atomic_store;
using detail::operators::cuda_exec;
using framework::ghost_view;
using framework::max_parts;
using framework::remote_view;
using entry = split_bfs_entry;

// ------------------------------------------------------------------------------------------------
// Words, headers, and what a kernel gets
// ------------------------------------------------------------------------------------------------

/// The word of a vertex that the source does not reach, and of one that lost its word.
constexpr std::uint64_t unreached = ~std::uint64_t{0};
/// The parent of the source and of an unreached vertex: no vertex has this id.
constexpr std::uint32_t no_parent = ~std::uint32_t{0};

DYNG_HD inline std::uint64_t make_word(std::uint32_t level, std::uint32_t parent) {
  return static_cast<std::uint64_t>(level) << 32 | parent;
}
DYNG_HD inline std::uint32_t level_of(std::uint64_t word) {
  return static_cast<std::uint32_t>(word >> 32);
}
DYNG_HD inline std::uint32_t parent_of(std::uint64_t word) {
  return static_cast<std::uint32_t>(word);
}
DYNG_HD inline std::uint32_t tail_of(std::uint64_t arc) {
  return static_cast<std::uint32_t>(arc >> 32);
}
DYNG_HD inline std::uint32_t head_of(std::uint64_t arc) {
  return static_cast<std::uint32_t>(arc);
}

/// A header is one word, so its number and its content arrive together: the number of the exchange
/// in the upper half, then the flags, then the count.
constexpr std::uint64_t header_busy = std::uint64_t{1} << 31;
constexpr std::uint64_t header_more = std::uint64_t{1} << 30;
constexpr std::uint64_t header_count = header_more - 1;

/// The threads of a warp: the first one is the leader's and takes no part in moving entries.
constexpr std::uint32_t warp_size = 32;

/// The parts of an update.
enum class phase : std::uint8_t { new_copies, raise, fall };

/// A copy that a part gets for the first time: the owner of `vertex` sends the word to `part`.
struct new_copy {
  std::uint32_t vertex;
  std::uint32_t part;
};

/// The counters of one part, in its private memory.
struct control {
  std::uint32_t changed;              ///< vertices in `changed`
  std::uint32_t invalid;              ///< vertices in `invalid`
  std::uint32_t frontier[2];          ///< entries in the two frontiers
  std::uint32_t outgoing[max_parts];  ///< entries in the outbox of each part
  std::uint32_t incoming[max_parts];  ///< entries in the inbox of each part; 0 between exchanges
  std::uint32_t go_on;                ///< the leader's word after a wait: 0 ends the kernel
  std::uint32_t busy;                 ///< whether any part has work, as of the last exchange
  std::uint32_t more;                 ///< whether any part has more to send, the same
  std::uint32_t raise_rounds;
  std::uint32_t fall_rounds;
  std::uint32_t exchange;  ///< the number of the last exchange
  std::uint32_t outcome;   ///< part_outcome
  std::uint32_t about;     ///< the part that `outcome` is about, if it is about one
};

/// Everything that the kernel of one part gets. Pointers without a view go to its own memory.
template <bool checked>
struct part_params {
  int me;
  int parts;
  std::uint32_t n;         ///< vertices of the graph
  std::uint32_t capacity;  ///< entries of an inbox
  std::uint32_t exchange;  ///< the number of the last exchange of the update before
  long long wait_limit;

  // The part's piece of the graph after the batch.
  const std::uint32_t* out_ptr;  ///< rows of all vertices: heads that the part owns
  const std::uint32_t* out_head;
  const std::uint32_t* in_ptr;  ///< rows of the vertices of the part: all their tails
  const std::uint32_t* in_tail;
  const std::uint8_t* owner;
  const std::uint8_t* holders;  ///< bit j: part j has a row of the vertex

  // What the batch changed. Arcs whose head the part owns, copies of vertices that it owns.
  const std::uint64_t* deleted;
  const std::uint64_t* inserted;
  const new_copy* new_copies;
  std::uint32_t num_deleted;
  std::uint32_t num_inserted;
  std::uint32_t num_new_copies;

  // The words: raw for the vertices of the part, a view for all.
  std::uint64_t* words;
  ghost_view<std::uint64_t, checked> copies;

  // Lists with room for every vertex.
  std::uint32_t* changed;  ///< owned vertices whose word changed in this round
  std::uint32_t* mark;     ///< 1 while a vertex is in `changed` (fall phase)
  std::uint32_t* invalid;  ///< owned vertices without a word after the raise phase
  entry* frontier[2];      ///< what this round expands, and the next one
  entry* outbox;           ///< n entries for each part
  std::uint64_t* offers;   ///< the offers that start the fall phase: n and one per inserted arc
  control* ctl;
  framework::part_report* report;

  // The exchange. Index j: the array in the memory of part j.
  remote_view<entry, checked> inbox[max_parts];
  remote_view<std::uint64_t, checked> header[max_parts];
  remote_view<std::uint32_t, checked> stop[max_parts];
  const std::uint64_t* my_headers;
  const std::uint32_t* my_stop;

  // What this part sends wrong to the part after it (wrong_message), or nothing.
  bool wrong_entries;
  bool wrong_count;
  std::uint32_t wrong_id;  ///< the id in its entries
#ifdef DYNG_MUTATION_PARTS_UNDECLARED_READ
  remote_view<std::uint64_t, checked> words_of[max_parts];
#endif
};

// ------------------------------------------------------------------------------------------------
// The kernel
// ------------------------------------------------------------------------------------------------

/// A word that other threads or other parts change, read from memory each time.
__device__ inline std::uint32_t read_now(const std::uint32_t* p) {
  return *static_cast<const volatile std::uint32_t*>(p);
}

/// Waits where a planted error needs it (the file comment).
__device__ inline void delay([[maybe_unused]] long long cycles) {
#if DYNG_PARTS_TEST_DELAY
  cycle_count waited(clock64());
  while (waited.read(clock64()) < cycles) {
  }
#endif
}
__device__ inline void before_last_entry() {
  delay(1'000'000);
}
__device__ inline void before_reading_counts() {
  delay(50'000);
}

/// One thread of the kernel of a part.
template <bool checked>
class part_thread {
 public:
  __device__ explicit part_thread(const part_params<checked>& params)
      : p_(params),
        ctl_(params.ctl),
        grid_(cooperative_groups::this_grid()),
        rank_(static_cast<std::uint32_t>(grid_.thread_rank())),
        threads_(static_cast<std::uint32_t>(grid_.size())),
        exchange_(params.exchange) {}

  __device__ void run() {
    const bool ended =
        send_new_copies() && do_phase<phase::raise>() && do_phase<phase::fall>();  // or an outcome
    if (arcs_ != 0) {
      // Once per thread and update: an atomic per thread and round would cost more than the exchange.
      p_.report->add_entries_read(arcs_);
    }
    if (ended && leader()) {
      ctl_->exchange = exchange_;
      end_with(part_outcome::done, p_.me);  // unless the last entries were wrong
    }
  }

 private:
  [[nodiscard]] __device__ bool leader() const {
    return rank_ == 0;
  }
  __device__ void barrier() {
    grid_.sync();
  }
  /// f(i) for every i below `count`, over all threads.
  template <typename function_t>
  __device__ void for_all(std::uint32_t count, function_t f) const {
    for (std::uint64_t i = rank_; i < count; i += threads_) {
      f(static_cast<std::uint32_t>(i));
    }
  }
  /// The first outcome stays.
  __device__ void end_with(part_outcome outcome, int about) const {
    if (atomicCAS(&ctl_->outcome, static_cast<std::uint32_t>(part_outcome::not_run),
                  static_cast<std::uint32_t>(outcome)) ==
        static_cast<std::uint32_t>(part_outcome::not_run)) {
      ctl_->about = static_cast<std::uint32_t>(about);
    }
  }
  /// Appends to a list with room for every vertex. The leader sees a failure in the next exchange.
  template <typename value_t>
  __device__ void push(std::uint32_t* size, value_t* list, const value_t& value) const {
    const std::uint32_t at = atomicAdd(size, 1U);
    if (at < p_.n) {
      list[at] = value;
    } else {
      end_with(part_outcome::list_full, p_.me);
    }
  }
  /// The size of such a list.
  [[nodiscard]] __device__ std::uint32_t size_of(const std::uint32_t* size) const {
    return min(read_now(size), p_.n);
  }
  __device__ void push_out(int to, const entry& e) const {
    push(&ctl_->outgoing[to], p_.outbox + static_cast<std::size_t>(to) * p_.n, e);
  }
  [[nodiscard]] __device__ entry entry_of(std::uint32_t v) const {
    const std::uint64_t word = atomic_load(p_.words + v);
    return {v, level_of(word), parent_of(word)};
  }

  // ---- the phases ----------------------------------------------------------------------------

  __device__ bool send_new_copies() {
#ifndef DYNG_MUTATION_PARTS_FIRST_ARC_NOT_SENT
    for_all(p_.num_new_copies, [&](std::uint32_t i) {
      const new_copy& copy = p_.new_copies[i];
      push_out(static_cast<int>(copy.part), entry_of(copy.vertex));
    });
#endif
    barrier();
    bool busy = false;
    return exchange<phase::new_copies>(busy, 0);
  }

  /// Rounds until no part has work. False if the kernel must end.
  template <phase now>
  __device__ bool do_phase() {
    if constexpr (now == phase::raise) {
      for_all(p_.num_deleted,
              [&](std::uint32_t i) { lose_word(tail_of(p_.deleted[i]), head_of(p_.deleted[i])); });
    } else {
      first_offers();
    }
    barrier();
    for (int next = 0;; next ^= 1) {
      // Every offer of the round was made: a word is final for this round.
      const std::uint32_t changed = size_of(&ctl_->changed);
      for_all(changed, [&](std::uint32_t i) { queue<now>(p_.changed[i], next); });
      barrier();
      bool busy = changed != 0;
      if (!exchange<now>(busy, next)) {
        return false;
      }
      if (leader()) {
        ctl_->changed = 0;
        ctl_->frontier[next ^ 1] = 0;  // the round before expanded it
        ++(now == phase::raise ? ctl_->raise_rounds : ctl_->fall_rounds);
      }
      barrier();
      if (!busy) {
        return true;
      }
      expand<now>(next);
      barrier();
    }
  }

  /// Queues an owned vertex whose word changed, here and at every part that has a row of it.
  template <phase now>
  __device__ void queue(std::uint32_t v, int next) const {
    if constexpr (now == phase::raise) {
      push(&ctl_->invalid, p_.invalid, v);
    } else {
      p_.mark[v] = 0;
    }
    const entry e = entry_of(v);
    const std::uint32_t holders = p_.holders[v];
    for (int j = 0; j < p_.parts; ++j) {
      if ((holders >> j & 1U) != 0) {
        if (j == p_.me) {
          push(&ctl_->frontier[next], p_.frontier[next], e);
        } else {
          push_out(j, e);
        }
      }
    }
  }

  /// Works on the rows of the queued vertices. The entries count, not the words: those may already
  /// be the ones of the next round.
  template <phase now>
  __device__ void expand(int which) {
    for_all(size_of(&ctl_->frontier[which]), [&](std::uint32_t i) {
      const entry e = p_.frontier[which][i];
      const std::uint32_t end = p_.out_ptr[e.id + 1];
      for (std::uint32_t a = p_.out_ptr[e.id]; a < end; ++a) {
        ++arcs_;
        if constexpr (now == phase::raise) {
          lose_word(e.id, p_.out_head[a]);
        } else {
          offer(p_.out_head[a], make_word(e.level + 1, e.id));
        }
      }
    });
  }

  /// Raise: `head` loses its word if `tail` is its parent. Only one arc has both, so only one thread
  /// changes the word.
  __device__ void lose_word(std::uint32_t tail, std::uint32_t head) const {
    if (parent_of(atomic_load(p_.words + head)) == tail) {
      atomic_store(p_.words + head, unreached);
      push(&ctl_->changed, p_.changed, head);
    }
  }

  /// Fall: `v` takes the word if it is smaller.
  __device__ void offer(std::uint32_t v, std::uint64_t word) const {
    if (word < atomic_min(p_.words + v, word) && atomicExch(p_.mark + v, 1U) == 0) {
      push(&ctl_->changed, p_.changed, v);
    }
  }

  /// What `tail` offers to its heads, from its word or from the copy of it.
  [[nodiscard]] __device__ std::uint64_t offer_of(std::uint32_t tail) const {
#ifdef DYNG_MUTATION_PARTS_UNDECLARED_READ
    const std::uint64_t word = p_.words_of[p_.owner[tail]].load(tail);
#else
    const std::uint64_t word = p_.copies.load(tail);
#endif
    return word == unreached ? unreached : make_word(level_of(word) + 1, tail);
  }

  /// The best offer for every vertex without a word, and one for every inserted arc. All of them are
  /// taken before the first word changes: the words of the raise phase, whatever the timing.
  __device__ void first_offers() {
    const std::uint32_t num_invalid = size_of(&ctl_->invalid);
    for_all(num_invalid, [&](std::uint32_t i) {
      const std::uint32_t v = p_.invalid[i];
      std::uint64_t best = unreached;
      for (std::uint32_t a = p_.in_ptr[v]; a < p_.in_ptr[v + 1]; ++a) {
        ++arcs_;
        const std::uint64_t word = offer_of(p_.in_tail[a]);
        best = word < best ? word : best;
      }
      p_.offers[i] = best;
    });
    for_all(p_.num_inserted, [&](std::uint32_t i) {
      p_.offers[static_cast<std::size_t>(num_invalid) + i] = offer_of(tail_of(p_.inserted[i]));
    });
    barrier();
    for_all(num_invalid, [&](std::uint32_t i) { offer(p_.invalid[i], p_.offers[i]); });
    for_all(p_.num_inserted, [&](std::uint32_t i) {
      offer(head_of(p_.inserted[i]), p_.offers[static_cast<std::size_t>(num_invalid) + i]);
    });
  }

  // ---- the exchange --------------------------------------------------------------------------

  /// The place of an inbox (or header) of `sender` among those of a part, in units of one inbox.
  [[nodiscard]] __device__ std::int64_t slot(int sender) const {
    return 2 * static_cast<std::int64_t>(sender) + (exchange_ & 1U);
  }

  /// The part and the place within its list of number i, counted through the lists of all parts.
  struct place {
    int part;
    std::uint32_t at;
  };
  [[nodiscard]] __device__ static place find(const std::uint32_t (&counts)[max_parts],
                                             std::uint32_t i) {
    int part = 0;
    while (i >= counts[part]) {
      i -= counts[part];
      ++part;
    }
    return {part, i};
  }

  /**
   * Sends the outboxes, takes the inboxes in and queues what came for the round `next`. In: whether
   * this part has work. Out: whether any part has. False if the kernel must end.
   */
  template <phase now>
  __device__ bool exchange(bool& busy, int next) {
    for (std::uint32_t sent = 0;; sent += p_.capacity) {
      ++exchange_;
      std::uint32_t counts[max_parts] = {};
      std::uint32_t total = 0;
      bool more = false;
      for (int j = 0; j < p_.parts; ++j) {
        const std::uint32_t all = size_of(&ctl_->outgoing[j]);
        const std::uint32_t left = all > sent ? all - sent : 0;
        counts[j] = min(left, p_.capacity);
        total += counts[j];
#ifndef DYNG_MUTATION_PARTS_LOST_ENTRY
        more = more || left > p_.capacity;
#endif
      }
      write_entries(counts, total, sent);
#ifndef DYNG_MUTATION_PARTS_MISSING_BARRIER
      barrier();
#endif
      if (leader()) {
        talk(counts, busy, more);
      }
      barrier();
      if (read_now(&ctl_->go_on) == 0) {
        return false;
      }
      const bool any_busy = read_now(&ctl_->busy) != 0;
      const bool any_more = read_now(&ctl_->more) != 0;
      read_entries<now>(next);
#ifndef DYNG_MUTATION_PARTS_EARLY_CLEAR
      barrier();
#endif
      if (leader()) {
        for (int j = 0; j < p_.parts; ++j) {
          ctl_->incoming[j] = 0;
          if (!any_more) {
            ctl_->outgoing[j] = 0;
          }
        }
      }
      barrier();
      if (!any_more) {
        busy = any_busy;
        return true;
      }
    }
  }

  /// The part that gets the wrong messages of this one, if it sends any.
  [[nodiscard]] __device__ int next_part() const {
    return (p_.me + 1) % p_.parts;
  }

  /// Every thread outside the leader's warp writes its share of the entries.
  __device__ void write_entries(const std::uint32_t (&counts)[max_parts], std::uint32_t total,
                                std::uint32_t sent) const {
    if (rank_ < warp_size) {
      return;
    }
    const std::uint32_t writers = threads_ - warp_size;
    for (std::uint64_t i = rank_ - warp_size; i < total; i += writers) {
      const place to = find(counts, static_cast<std::uint32_t>(i));
      const std::size_t from = static_cast<std::size_t>(to.part) * p_.n + sent + to.at;
      if (i + writers >= total) {
        before_last_entry();
      }
      entry e = p_.outbox[from];
      if (p_.wrong_entries && to.part == next_part()) {
        e.id = p_.wrong_id;
      }
      p_.inbox[to.part].store(slot(p_.me) * p_.capacity + to.at, e);
    }
  }

  /// The leader sends one header to every part and waits for all of theirs.
  __device__ void talk(const std::uint32_t (&counts)[max_parts], bool busy, bool more) const {
    ctl_->go_on = 0;
    if (read_now(&ctl_->outcome) != static_cast<std::uint32_t>(part_outcome::not_run)) {
      stop_all();
      return;
    }
    __threadfence_system();  // the entries arrive before the header
    for (int j = 0; j < p_.parts; ++j) {
      if (j != p_.me) {
        const std::uint32_t count =
            p_.wrong_count && j == next_part() ? p_.capacity + 1 : counts[j];
        p_.header[j].store_now(slot(p_.me), static_cast<std::uint64_t>(exchange_) << 32 |
                                                (busy ? header_busy : 0) |
                                                (more ? header_more : 0) | count);
        p_.report->add_bytes_to(j, counts[j] * sizeof(entry) + sizeof(std::uint64_t));
      }
    }
    __threadfence_system();
    cycle_count waited(clock64());
    for (int j = 0; j < p_.parts; ++j) {
      if (j == p_.me) {
        continue;
      }
      std::uint64_t header = atomic_load(p_.my_headers + slot(j));
      while (header >> 32 != exchange_) {
        const bool stopped = read_now(p_.my_stop) != 0;
        if (stopped || waited.read(clock64()) > p_.wait_limit) {
          end_with(stopped ? part_outcome::stopped : part_outcome::timed_out, j);
          stop_all();
          return;
        }
        header = atomic_load(p_.my_headers + slot(j));
      }
      const auto count = static_cast<std::uint32_t>(header & header_count);
      if (count > p_.capacity) {
        end_with(part_outcome::bad_entry, j);
        stop_all();
        return;
      }
      ctl_->incoming[j] = count;
      busy = busy || (header & header_busy) != 0;
      more = more || (header & header_more) != 0;
    }
    __threadfence_system();  // the entries are read after the header
    if (p_.parts > 1) {
      p_.report->add_exchange();
    }
    ctl_->busy = busy ? 1 : 0;
    ctl_->more = more ? 1 : 0;
    ctl_->go_on = 1;
  }

  /// A part that is missing or wrong ends in an error on all parts.
  __device__ void stop_all() const {
    for (int j = 0; j < p_.parts; ++j) {
      if (j != p_.me) {
        p_.stop[j].store_now(0, 1U);
      }
    }
    __threadfence_system();
  }

  /// Every thread outside the leader's warp takes its share of the entries in.
  template <phase now>
  __device__ void read_entries(int next) const {
    if (rank_ < warp_size) {
      return;
    }
    before_reading_counts();
    std::uint32_t counts[max_parts] = {};
    std::uint32_t total = 0;
    for (int j = 0; j < p_.parts; ++j) {
      counts[j] = read_now(&ctl_->incoming[j]);
      total += counts[j];
    }
    for (std::uint64_t i = rank_ - warp_size; i < total; i += threads_ - warp_size) {
      const place from = find(counts, static_cast<std::uint32_t>(i));
      take_in<now>(from.part, p_.inbox[p_.me].load(slot(from.part) * p_.capacity + from.at), next);
    }
  }

  /// Merges a word of another part into the copy of it, and queues the vertex.
  template <phase now>
  __device__ void take_in(int sender, const entry& e, int next) const {
    if (e.id >= p_.n || p_.owner[e.id] != sender) {
      end_with(part_outcome::bad_entry, sender);
      return;
    }
    std::uint64_t word = make_word(e.level, e.parent);
    if constexpr (now == phase::fall) {
      const std::uint64_t old = p_.copies.load(e.id);
      word = old < word ? old : word;
    }
    p_.copies.store(e.id, word);
    if constexpr (now != phase::new_copies) {
      push(&ctl_->frontier[next], p_.frontier[next], e);
    }
  }

  const part_params<checked>& p_;
  control* ctl_;
  cooperative_groups::grid_group grid_;
  std::uint32_t rank_;
  std::uint32_t threads_;
  std::uint32_t exchange_;  ///< the number of the exchange that runs, or of the last one
  std::uint64_t arcs_ = 0;  ///< arcs that this thread read
};

template <bool checked>
__global__ void split_bfs_kernel(part_params<checked> params) {
  part_thread<checked>(params).run();
}

// ------------------------------------------------------------------------------------------------
// The host side of one part
// ------------------------------------------------------------------------------------------------

/// words[at[i]] = word[i].
struct set_words {
  std::uint64_t* words;
  const std::uint32_t* at;
  const std::uint64_t* word;
  DYNG_HD void operator()(std::int64_t i) const {
    words[at[i]] = word[i];
  }
};

/// Rows of heads or tails, from arcs that come row by row.
struct host_rows {
  std::vector<std::uint32_t> ptr;
  std::vector<std::uint32_t> ids;

  host_rows(std::uint32_t n, const std::vector<std::pair<std::uint32_t, std::uint32_t>>& pairs)
      : ptr(static_cast<std::size_t>(n) + 1, 0) {
    ids.reserve(pairs.size());
    for (const auto& [row, id] : pairs) {
      ++ptr[row + 1];
      ids.push_back(id);
    }
    for (std::size_t row = 0; row < n; ++row) {
      ptr[row + 1] += ptr[row];
    }
  }
};

/// Host values in the private memory of a part.
template <typename value_t>
buffer<value_t> put(const resources& res, const std::vector<value_t>& values) {
  buffer<value_t> out(res, values.size());
  cuda_exec(res).upload(out.data(), values.data(), static_cast<std::int64_t>(values.size()));
  return out;
}

/// The word of a copy that is not valid; nothing if the group has no poison.
std::optional<std::uint64_t> poison_word(framework::part_poison poison) {
  switch (poison) {
    case framework::part_poison::pattern:
      return framework::part_fill_value<std::uint64_t>();
    case framework::part_poison::zero:
      return 0;
    case framework::part_poison::off:
      break;
  }
  return std::nullopt;
}

}  // namespace

owner_rule owner_by_hash(int parts) {
  return [parts](std::uint32_t vertex) {
    std::uint64_t x = vertex + 0x9E3779B97F4A7C15ULL;  // splitmix64
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return static_cast<int>((x ^ (x >> 31)) % static_cast<std::uint64_t>(parts));
  };
}

owner_rule owner_by_table(int parts, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::vector<int> table(1021);
  for (int& owner : table) {
    owner = static_cast<int>(rng() % static_cast<std::uint64_t>(parts));
  }
  return [table = std::move(table)](std::uint32_t vertex) { return table[vertex % table.size()]; };
}

owner_rule owner_is(int part) {
  return [part](std::uint32_t) { return part; };
}

std::string_view to_string(part_outcome outcome) noexcept {
  switch (outcome) {
    case part_outcome::not_run:
      return "did not run to its end";
    case part_outcome::done:
      return "done";
    case part_outcome::timed_out:
      return "waited too long for part";
    case part_outcome::stopped:
      return "was stopped while it waited for part";
    case part_outcome::bad_entry:
      return "got a message that is wrong from part";
    case part_outcome::list_full:
      return "had more vertices than a list has room for";
  }
  return "?";
}

/// What one update has to do, per part.
struct split_bfs_engine::plan {
  std::vector<std::uint8_t> holders;  ///< after the batch
  struct part {
    std::vector<std::pair<std::uint32_t, std::uint32_t>> out;  ///< (tail, head), row by row
    std::vector<std::pair<std::uint32_t, std::uint32_t>> in;   ///< (head, tail), row by row
    std::vector<std::uint64_t> deleted;
    std::vector<std::uint64_t> inserted;
    std::vector<new_copy> new_copies;
    std::vector<std::uint32_t> lost_copies;  ///< the part has no row of them any more
  };
  std::vector<part> parts;
};

split_bfs_engine::split_bfs_engine(framework::part_group& group, split_bfs_options options)
    : group_(&group), options_(std::move(options)) {
#if DYNG_PARTS_TEST_DELAY
  // The builds of the planted errors, whatever the test asks for: inboxes that are often full, and an
  // end soon after an error (about 1 s).
  options_.inbox_capacity = 4;
  options_.wait_limit = 2'000'000'000;
#endif
  DYNG_EXPECTS(options_.inbox_capacity > 0 && options_.inbox_capacity <= header_count,
               "split BFS: an inbox of ", options_.inbox_capacity, " entries");
  const framework::drain_parts_on_exception drain(group);
  const auto parts = static_cast<std::size_t>(group.num_parts());
  if (!options_.owner) {
    options_.owner = owner_by_hash(group.num_parts());
  }
  const std::size_t slots = 2 * parts;
  using framework::part_access;
  inbox_ =
      group.make_array<entry>("inbox", part_access::peers_write,
                              std::vector<std::size_t>(parts, slots * options_.inbox_capacity));
  headers_ = group.make_array<std::uint64_t>("headers", part_access::peers_write,
                                             std::vector<std::size_t>(parts, slots));
  stop_ = group.make_array<std::uint32_t>("stop", part_access::peers_write,
                                          std::vector<std::size_t>(parts, 1));
  for (int part = 0; part < group.num_parts(); ++part) {
    const cuda_exec exec(group.res(part));
    // No exchange has the number 0, so no header looks new.
    exec.fill(headers_.own(part).data(), static_cast<std::int64_t>(slots), std::uint64_t{0});
    exec.fill(stop_.own(part).data(), 1, std::uint32_t{0});
  }
  group.synchronize();  // before another part writes a header
}

void split_bfs_engine::update(std::uint32_t num_vertices, std::vector<std::uint64_t> arcs) {
  const framework::drain_parts_on_exception drain(*group_);  // uploads and kernels of other parts
  if (failed_) {
    throw internal_error("split BFS: an earlier update failed");
  }
  DYNG_EXPECTS(num_vertices >= 1 && num_vertices >= num_vertices_, "split BFS: ", num_vertices,
               " vertices after ", num_vertices_);
  DYNG_EXPECTS(std::adjacent_find(arcs.begin(), arcs.end(), std::greater_equal<>()) == arcs.end(),
               "split BFS: the arcs are not sorted, or not distinct");
  for (const std::uint64_t arc : arcs) {
    DYNG_EXPECTS(std::max(tail_of(arc), head_of(arc)) < num_vertices, "split BFS: the arc ",
                 tail_of(arc), " -> ", head_of(arc), " in a graph of ", num_vertices, " vertices");
  }
  // From here on the state belongs to neither graph, until run() has seen every part end well. A
  // failed allocation in between must not leave an engine that takes the new arcs for done.
  failed_ = true;
  grow(num_vertices);
  const plan todo = compare(arcs);
  arcs_ = std::move(arcs);
  run(todo);
  holders_ = todo.holders;
  failed_ = false;
}

/// New vertices get an owner and start unreached; the source starts at level 0.
void split_bfs_engine::grow(std::uint32_t num_vertices) {
  if (num_vertices == num_vertices_) {
    return;
  }
  const int parts = group_->num_parts();
  std::vector<std::vector<std::uint32_t>> at(static_cast<std::size_t>(parts));
  std::vector<std::vector<std::uint64_t>> word(static_cast<std::size_t>(parts));
  for (std::uint32_t v = num_vertices_; v < num_vertices; ++v) {
    const int owner = options_.owner(v);
    DYNG_EXPECTS(owner >= 0 && owner < parts, "split BFS: vertex ", v, " has the owner ", owner);
    owner_.push_back(static_cast<std::uint8_t>(owner));
    holders_.push_back(0);
    at[static_cast<std::size_t>(owner)].push_back(v);
    word[static_cast<std::size_t>(owner)].push_back(v == 0 ? make_word(0, no_parent) : unreached);
  }
  auto words = group_->make_array<std::uint64_t>(
      "words", framework::part_access::own,
      std::vector<std::size_t>(static_cast<std::size_t>(parts), num_vertices));
  for (int part = 0; part < parts; ++part) {
    const resources& res = group_->res(part);
    const cuda_exec exec(res);
    if (num_vertices_ > 0) {
      exec.copy(words.own(part).data(), words_.own(part).data(), num_vertices_);
    }
    const auto& ids = at[static_cast<std::size_t>(part)];
    const buffer<std::uint32_t> where = put(res, ids);
    const buffer<std::uint64_t> what = put(res, word[static_cast<std::size_t>(part)]);
    exec.for_each(static_cast<std::int64_t>(ids.size()),
                  set_words{words.own(part).data(), where.data(), what.data()});
  }
  words_ = std::move(words);
  num_vertices_ = num_vertices;
}

split_bfs_engine::plan split_bfs_engine::compare(const std::vector<std::uint64_t>& arcs) const {
  plan todo;
  todo.parts.resize(static_cast<std::size_t>(group_->num_parts()));
  todo.holders.assign(num_vertices_, 0);
  const auto part_of = [&](std::uint32_t vertex) -> plan::part& {
    return todo.parts[owner_[vertex]];
  };
  for (const std::uint64_t arc : arcs) {
    const std::uint32_t head = head_of(arc);
    part_of(head).out.emplace_back(tail_of(arc), head);
    part_of(head).in.emplace_back(head, tail_of(arc));
    todo.holders[tail_of(arc)] |= static_cast<std::uint8_t>(1U << owner_[head]);
  }
  for (plan::part& part : todo.parts) {
    std::sort(part.in.begin(), part.in.end());
  }
  std::vector<std::uint64_t> deleted;
  std::vector<std::uint64_t> inserted;
  std::set_difference(arcs_.begin(), arcs_.end(), arcs.begin(), arcs.end(),
                      std::back_inserter(deleted));
  std::set_difference(arcs.begin(), arcs.end(), arcs_.begin(), arcs_.end(),
                      std::back_inserter(inserted));
  for (const std::uint64_t arc : deleted) {
    part_of(head_of(arc)).deleted.push_back(arc);
  }
  for (const std::uint64_t arc : inserted) {
    part_of(head_of(arc)).inserted.push_back(arc);
  }
  for (std::uint32_t v = 0; v < num_vertices_; ++v) {
    for (std::uint32_t j = 0; j < todo.parts.size(); ++j) {
      const bool before = (holders_[v] >> j & 1U) != 0;
      const bool after = (todo.holders[v] >> j & 1U) != 0;
      if (j == owner_[v] || before == after) {
        continue;
      }
      if (after) {
        part_of(v).new_copies.push_back({v, j});
      } else {
        todo.parts[j].lost_copies.push_back(v);
      }
    }
  }
  return todo;
}

namespace {

/// The arrays of one part that live as long as an update.
struct part_memory {
  buffer<std::uint32_t> out_ptr;
  buffer<std::uint32_t> out_head;
  buffer<std::uint32_t> in_ptr;
  buffer<std::uint32_t> in_tail;
  buffer<std::uint8_t> owner;
  buffer<std::uint8_t> holders;
  buffer<std::uint64_t> deleted;
  buffer<std::uint64_t> inserted;
  buffer<new_copy> new_copies;
  buffer<std::uint32_t> changed;
  buffer<std::uint32_t> mark;
  buffer<std::uint32_t> invalid;
  std::array<buffer<entry>, 2> frontier;
  buffer<entry> outbox;
  buffer<std::uint64_t> offers;
  buffer<control> ctl;
};

/// Starts the kernel of a part on its stream.
template <bool checked>
void start_kernel(const framework::part_group& group, part_params<checked> params) {
  void* args[] = {&params};
  const resources& res = group.res(params.me);
  const detail::scoped_device guard(res.device());
  DYNG_CUDA_TRY(cudaLaunchCooperativeKernel(
      reinterpret_cast<const void*>(&split_bfs_kernel<checked>),
      dim3(static_cast<unsigned int>(group.blocks(params.me))), dim3(framework::part_block_size),
      args, 0, static_cast<cudaStream_t>(res.stream().get())));
}

}  // namespace

void split_bfs_engine::run(const plan& todo) {
  const int parts = group_->num_parts();
  const std::size_t n = num_vertices_;
  std::vector<part_memory> memory(static_cast<std::size_t>(parts));
  for (int part = 0; part < parts; ++part) {
    const plan::part& mine = todo.parts[static_cast<std::size_t>(part)];
    part_memory& mem = memory[static_cast<std::size_t>(part)];
    const resources& res = group_->res(part);
    const cuda_exec exec(res);
    const host_rows out(num_vertices_, mine.out);
    const host_rows in(num_vertices_, mine.in);
    mem.out_ptr = put(res, out.ptr);
    mem.out_head = put(res, out.ids);
    mem.in_ptr = put(res, in.ptr);
    mem.in_tail = put(res, in.ids);
    mem.owner = put(res, owner_);
    mem.holders = put(res, todo.holders);
    mem.deleted = put(res, mine.deleted);
    mem.inserted = put(res, mine.inserted);
    mem.new_copies = put(res, mine.new_copies);
    mem.changed = buffer<std::uint32_t>(res, n);
    mem.mark = put(res, std::vector<std::uint32_t>(n, 0));
    mem.invalid = buffer<std::uint32_t>(res, n);
    for (buffer<entry>& frontier : mem.frontier) {
      frontier = buffer<entry>(res, n);
    }
    mem.outbox = buffer<entry>(res, n * static_cast<std::size_t>(parts));
    mem.offers = buffer<std::uint64_t>(res, n + mine.inserted.size());
    mem.ctl = put(res, std::vector<control>(1));
    // A copy whose last arc left the part is not valid any more. It must not look as if it were, or
    // nobody would miss the word that has to be sent when the vertex gets an arc here again.
    if (const auto poison = poison_word(group_->options().poison); poison.has_value()) {
      const buffer<std::uint32_t> at = put(res, mine.lost_copies);
      const buffer<std::uint64_t> word =
          put(res, std::vector<std::uint64_t>(mine.lost_copies.size(), *poison));
      exec.for_each(static_cast<std::int64_t>(mine.lost_copies.size()),
                    set_words{words_.own(part).data(), at.data(), word.data()});
    }
  }

  const auto start = [&](auto checked_constant, int part) {
    constexpr bool checked = decltype(checked_constant)::value;
    const plan::part& mine = todo.parts[static_cast<std::size_t>(part)];
    part_memory& mem = memory[static_cast<std::size_t>(part)];
    part_params<checked> params{};
    params.me = part;
    params.parts = parts;
    params.n = num_vertices_;
    params.capacity = options_.inbox_capacity;
    params.exchange = exchange_;
    params.wait_limit = options_.wait_limit;
    params.out_ptr = mem.out_ptr.data();
    params.out_head = mem.out_head.data();
    params.in_ptr = mem.in_ptr.data();
    params.in_tail = mem.in_tail.data();
    params.owner = mem.owner.data();
    params.holders = mem.holders.data();
    params.deleted = mem.deleted.data();
    params.inserted = mem.inserted.data();
    params.new_copies = mem.new_copies.data();
    params.num_deleted = static_cast<std::uint32_t>(mine.deleted.size());
    params.num_inserted = static_cast<std::uint32_t>(mine.inserted.size());
    params.num_new_copies = static_cast<std::uint32_t>(mine.new_copies.size());
    params.words = words_.own(part).data();
    params.copies = words_.template ghost<checked>(part);
    params.changed = mem.changed.data();
    params.mark = mem.mark.data();
    params.invalid = mem.invalid.data();
    params.frontier[0] = mem.frontier[0].data();
    params.frontier[1] = mem.frontier[1].data();
    params.outbox = mem.outbox.data();
    params.offers = mem.offers.data();
    params.ctl = mem.ctl.data();
    params.report = group_->report(part);
    for (int other = 0; other < parts; ++other) {
      params.inbox[other] = inbox_.template view<checked>(part, other);
      params.header[other] = headers_.template view<checked>(part, other);
      params.stop[other] = stop_.template view<checked>(part, other);
#ifdef DYNG_MUTATION_PARTS_UNDECLARED_READ
      params.words_of[other] = words_.template view<checked>(part, other);
#endif
    }
    params.my_headers = headers_.own(part).data();
    params.my_stop = stop_.own(part).data();
    if (part == options_.wrong_part) {
      params.wrong_count = options_.wrong == wrong_message::count;
      params.wrong_entries = options_.wrong == wrong_message::no_vertex ||
                             options_.wrong == wrong_message::foreign_vertex;
      params.wrong_id = num_vertices_;
      if (options_.wrong == wrong_message::foreign_vertex) {
        const auto foreign = std::find_if(owner_.begin(), owner_.end(),
                                          [&](std::uint8_t owner) { return owner != part; });
        DYNG_EXPECTS(foreign != owner_.end(), "split BFS: part ", part, " owns every vertex");
        params.wrong_id = static_cast<std::uint32_t>(foreign - owner_.begin());
      }
    }
    start_kernel(*group_, params);
  };
  for (int part = 0; part < parts; ++part) {
    if (part == options_.absent_part) {
      continue;
    }
    if (group_->options().checked) {
      start(std::true_type{}, part);
    } else {
      start(std::false_type{}, part);
    }
  }
  group_->synchronize();

  outcomes_.clear();
  work_ = {};
  std::string wrong;
  std::vector<control> ends;
  for (int part = 0; part < parts; ++part) {
    const control end =
        to_vector(group_->res(part), memory[static_cast<std::size_t>(part)].ctl.view()).front();
    const auto outcome = static_cast<part_outcome>(end.outcome);
    outcomes_.push_back(outcome);
    ends.push_back(end);
    work_.invalidated += end.invalid;
    if (outcome != part_outcome::done) {
      wrong += "; part " + std::to_string(part) + " " + std::string(to_string(outcome));
      if (outcome != part_outcome::not_run && outcome != part_outcome::list_full) {
        wrong += " " + std::to_string(end.about);
      }
    }
  }
  if (!wrong.empty()) {
    throw internal_error("split BFS: the update failed" + wrong);
  }
  for (const control& end : ends) {
    if (end.exchange != ends[0].exchange || end.raise_rounds != ends[0].raise_rounds ||
        end.fall_rounds != ends[0].fall_rounds) {
      throw internal_error("split BFS: the parts did not do the same rounds");
    }
  }
  work_.raise_rounds = ends[0].raise_rounds;
  work_.fall_rounds = ends[0].fall_rounds;
  exchange_ = ends[0].exchange;
}

// ------------------------------------------------------------------------------------------------
// The result
// ------------------------------------------------------------------------------------------------

std::vector<std::uint64_t> split_bfs_engine::words(int part) {
  return to_vector(group_->res(part), words_.own(part));
}

std::vector<std::int64_t> split_bfs_engine::gather(bool of_levels) {
  std::vector<std::vector<std::uint64_t>> of_part;
  for (int part = 0; part < group_->num_parts(); ++part) {
    of_part.push_back(words(part));
  }
  std::vector<std::int64_t> out;
  out.reserve(num_vertices_);
  for (std::uint32_t v = 0; v < num_vertices_; ++v) {
    const std::uint64_t word = of_part[owner_[v]][v];
    const std::uint32_t half = of_levels ? level_of(word) : parent_of(word);
    out.push_back(half == ~std::uint32_t{0} ? -1 : static_cast<std::int64_t>(half));
  }
  return out;
}

std::vector<std::int64_t> split_bfs_engine::levels() {
  return gather(true);
}

std::vector<std::int64_t> split_bfs_engine::parents() {
  return gather(false);
}

}  // namespace dyng::test
