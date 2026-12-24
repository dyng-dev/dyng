// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file split_bfs.hpp
 * @brief A dynamic BFS on the parts of a group (framework/parts.hpp): the small algorithm that the
 *        checks of code for several GPUs are tried on.
 *
 * **This is test code, not an exchange layer.** It is written to be short and to break in the ways
 * that such code breaks. It promises nothing about time: it stores in-rows and one outbox per part,
 * rebuilds its rows on the host for every batch and stops all threads several times per exchange.
 *
 * **Result.** Vertex 0 is the source. Every vertex has one word, `level << 32 | parent`, and words
 * are merged by minimum: the parent is the in-neighbour with the lowest id one level up.
 *
 * **Who holds what.** Every vertex has one owner. The arc (u, v) lies at the owner of v, in the row
 * of u, so a vertex can have a row on every part and only the owner of v changes the word of v. Each
 * part has an array with room for the words of all vertices. The word of a vertex that another part
 * owns is a copy, and it is valid only where the part holds a row of that vertex. All other copies
 * hold the poison of the group, also after the last arc of a vertex left the part. Kernels read
 * copies through a ghost_view.
 *
 * **An update.** The host applies the batch to a graph on the sequential backend, compares the arcs
 * before and after (parallel arcs count once) and rebuilds the rows of the parts. Then one
 * persistent kernel per part runs, with part_group::blocks(part) blocks:
 *
 * 1. *New copies.* A vertex whose first arc came to a part sends its word there, once.
 * 2. *Raise.* The heads of deleted tree arcs lose their words, then their children, down the tree
 *    and over all parts. The phase ends when no part has work: a part that went on alone would read
 *    copies that are about to be invalid.
 * 3. *Fall.* Every vertex without a word takes the best offer of its in-neighbours, every inserted
 *    arc makes its offer, and vertices whose word changed make offers to their out-neighbours until
 *    no part has work. compute() is the update that inserts all arcs into a graph without any.
 *
 * Phases 2 and 3 go in rounds that all parts do together. A vertex is queued at most once per round,
 * its queue entry takes the word after the last offer of the round, and the next round works on the
 * entry and not on the word. So the rounds and the arcs that are read do not depend on the timing or
 * on the number of parts.
 *
 * **An exchange**, one per round: every part writes entries into its inbox at every other part
 * (fixed capacity per sender, two inboxes in turn), a barrier, then a header behind a system fence:
 * the number of the exchange, the count, whether the part has work, whether more entries wait. One
 * thread waits for the headers of all parts, all blocks apply the entries, a barrier, and the counts
 * are cleared. `more` repeats the exchange inside the round until every outbox is empty: an overflow
 * is not silent and changes nothing but the number of exchanges. Header and inbox go by the number of
 * the exchange, not of the round, and the number goes on over the updates. So the header of an
 * earlier exchange never looks like a new one.
 *
 * **Errors.** The one wait loop reads a stop word and a time limit, and every id and every count that
 * comes from another part is checked before it is used. A part that waited too long or found something
 * wrong stops all others: update() throws internal_error and outcomes() tells what each part did.
 * After any exception from the middle of an update, also an out_of_memory_error, the words belong to
 * neither graph, and every later update() is refused.
 *
 * **Planted errors** are in split_bfs.cu, one macro each. They and their control are built with
 * `DYNG_PARTS_TEST_DELAY=1`: the threads wait at two named points of the exchange, so that an error
 * is found every time and not by luck, and the engine takes a small inbox capacity and a short wait
 * limit of its own.
 */
#pragma once

#include "framework/parts.hpp"

#include <dyng/core/resources.hpp>
#include <dyng/core/types.hpp>
#include <dyng/graph/edge_batch.hpp>
#include <dyng/graph/graph.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string_view>
#include <utility>
#include <vector>

namespace dyng::test {

namespace framework = detail::framework;

/// The owner of a vertex. It is asked once per vertex, when the vertex appears.
using owner_rule = std::function<int(std::uint32_t vertex)>;
/// A hash of the id. @param[in] parts The number of parts.
[[nodiscard]] owner_rule owner_by_hash(int parts);
/// A table of random owners. @param[in] parts The number of parts. @param[in] seed The seed.
[[nodiscard]] owner_rule owner_by_table(int parts, std::uint64_t seed);
/// One part owns every vertex. @param[in] part The part.
[[nodiscard]] owner_rule owner_is(int part);

/// An arc as one number, so that a list of arcs sorts by tail, then head.
[[nodiscard]] constexpr std::uint64_t make_arc(std::uint32_t tail, std::uint32_t head) noexcept {
  return static_cast<std::uint64_t>(tail) << 32 | head;
}

/// A vertex with its word, as it is queued and sent. No padding: a checked view compares all bytes.
struct split_bfs_entry {
  std::uint32_t id;      ///< the vertex
  std::uint32_t level;   ///< the upper half of its word
  std::uint32_t parent;  ///< the lower half of its word
};

/// What a part sends wrong, for the tests of the checks that the receiver makes.
enum class wrong_message : std::uint8_t {
  none,
  no_vertex,       ///< entries with an id that the graph does not have
  foreign_vertex,  ///< entries of a vertex that the sender does not own
  count            ///< a header that counts more entries than an inbox holds
};

/// How a split BFS runs.
struct split_bfs_options {
  owner_rule owner;                           ///< who owns what; empty: owner_by_hash
  std::uint32_t inbox_capacity = 1024;        ///< entries per sender and exchange
  long long wait_limit = 12'000'000'000;      ///< clock cycles of one wait (about 7 s)
  int absent_part = -1;                       ///< a part whose kernel is never started, or -1
  wrong_message wrong = wrong_message::none;  ///< what `wrong_part` sends to the part after it
  int wrong_part = 0;                         ///< the part whose messages are wrong
};

/// How the kernel of a part ended.
enum class part_outcome : std::uint32_t {
  not_run,    ///< it was not started, or did not reach its end
  done,       ///< well
  timed_out,  ///< it waited too long for the header of another part
  stopped,    ///< another part told it to stop
  bad_entry,  ///< another part sent an entry or a count that cannot be right
  list_full   ///< more vertices than a list has room for
};
/// The name of an outcome, for messages. @param[in] outcome The outcome.
[[nodiscard]] std::string_view to_string(part_outcome outcome) noexcept;

/// What the last update did. No number depends on the placement or on the capacity of the inboxes.
struct split_bfs_work {
  std::int64_t invalidated = 0;   ///< vertices that lost their word in the raise phase
  std::int64_t raise_rounds = 0;  ///< rounds of the raise phase, the empty last one included
  std::int64_t fall_rounds = 0;   ///< rounds of the fall phase, the empty last one included
};
[[nodiscard]] inline bool operator==(const split_bfs_work& a, const split_bfs_work& b) {
  return a.invalidated == b.invalidated && a.raise_rounds == b.raise_rounds &&
         a.fall_rounds == b.fall_rounds;
}

/// The engine: the arcs of the graph before and after a batch in, words out. It ends before its
/// group. The group's options say whether its kernels check their accesses.
class split_bfs_engine {
 public:
  /**
   * @brief An engine with an empty graph.
   * @param[in] group   The parts.
   * @param[in] options How it runs.
   */
  explicit split_bfs_engine(framework::part_group& group, split_bfs_options options = {});

  /**
   * @brief Bring the words from the last graph to a new one. The first call computes them.
   * @param[in] num_vertices The vertices of the new graph: at least 1, never fewer than before.
   * @param[in] arcs         Its arcs (make_arc), sorted, each once.
   * @throws invalid_argument_error if they are not; nothing has changed then.
   * @throws internal_error if a part did not reach its end, or if an earlier update failed.
   * @throws out_of_memory_error, cuda_error from the arrays of the update. After these and an
   *         internal_error the engine is of no use: every later call throws internal_error.
   */
  void update(std::uint32_t num_vertices, std::vector<std::uint64_t> arcs);

  /// The level of every vertex, from its owner; -1 if the source does not reach it.
  [[nodiscard]] std::vector<std::int64_t> levels();
  /// The parent of every vertex, from its owner; -1 for the source and unreached vertices.
  [[nodiscard]] std::vector<std::int64_t> parents();
  /// The words that lie in the memory of a part: of its own vertices, its copies, and the poison.
  /// @param[in] part The part.
  [[nodiscard]] std::vector<std::uint64_t> words(int part);
  /// The owner of a vertex. @param[in] vertex The vertex.
  [[nodiscard]] int owner(std::uint32_t vertex) const {
    return owner_.at(vertex);
  }
  /// What the last update did.
  [[nodiscard]] const split_bfs_work& work() const noexcept {
    return work_;
  }
  /// How the kernel of each part ended in the last update.
  [[nodiscard]] const std::vector<part_outcome>& outcomes() const noexcept {
    return outcomes_;
  }

 private:
  struct plan;

  void grow(std::uint32_t num_vertices);
  [[nodiscard]] plan compare(const std::vector<std::uint64_t>& arcs) const;
  void run(const plan& todo);
  [[nodiscard]] std::vector<std::int64_t> gather(bool of_levels);

  framework::part_group* group_;
  split_bfs_options options_;
  std::uint32_t num_vertices_ = 0;
  std::vector<std::uint64_t> arcs_;     ///< of the graph that the words belong to
  std::vector<std::uint8_t> owner_;     ///< of every vertex
  std::vector<std::uint8_t> holders_;   ///< bit j: part j has a row of the vertex
  std::uint32_t exchange_ = 0;          ///< the number of the last exchange
  bool failed_ = false;                 ///< an update began and did not end well
  split_bfs_work work_;                 ///< of the last update
  std::vector<part_outcome> outcomes_;  ///< of the last update

  framework::part_array<std::uint64_t> words_;    ///< own: a word per vertex
  framework::part_array<split_bfs_entry> inbox_;  ///< peers_write: two inboxes per sender
  framework::part_array<std::uint64_t> headers_;  ///< peers_write: two headers per sender
  framework::part_array<std::uint32_t> stop_;     ///< peers_write: one word, not 0: stop
};

/**
 * @brief The engine on a dynG graph: the host applies the batches, the parts keep the words.
 * @tparam graph_t A graph type; weights are ignored.
 */
template <typename graph_t>
class split_bfs {
 public:
  using vertex_type = typename graph_t::vertex_type;  ///< vertex ids
  using weight_type = typename graph_t::weight_type;  ///< weights

  /// compute(). @param[in] group The parts. @param[in] g The graph, on a host backend.
  /// @param[in] options How it runs.
  split_bfs(framework::part_group& group, graph_t g, split_bfs_options options = {})
      : graph_(std::move(g)), engine_(group, std::move(options)) {
    follow();
  }
  /// update(). @param[in] batch The batch.
  void update(const edge_batch_view<vertex_type, weight_type>& batch) {
    graph_.apply(resources::sequential(), batch);
    follow();
  }
  /// The words and what is known about the last update.
  [[nodiscard]] split_bfs_engine& engine() noexcept {
    return engine_;
  }

 private:
  void follow() {
    const auto csr = graph_.to_csr(resources::sequential());
    std::vector<std::uint64_t> arcs;
    arcs.reserve(csr.col_ind.size());
    for (std::size_t u = 0; u + 1 < csr.row_ptr.size(); ++u) {
      for (auto a = csr.row_ptr[u]; a < csr.row_ptr[u + 1]; ++a) {
        arcs.push_back(
            make_arc(static_cast<std::uint32_t>(u),
                     static_cast<std::uint32_t>(csr.col_ind[static_cast<std::size_t>(a)])));
      }
    }
    std::sort(arcs.begin(), arcs.end());
    arcs.erase(std::unique(arcs.begin(), arcs.end()), arcs.end());
    engine_.update(static_cast<std::uint32_t>(graph_.num_vertices()), std::move(arcs));
  }

  graph_t graph_;
  split_bfs_engine engine_;
};

}  // namespace dyng::test
