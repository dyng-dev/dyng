// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file workspace.cpp
 * @brief The workspace pool (ADR 0015).
 */
#include "framework/workspace.hpp"

#include "core/budget_counters.hpp"
#include "core/cuda_runtime.hpp"

#include <algorithm>
#include <optional>
#include <utility>

namespace dyng::detail {

std::unique_ptr<pooled_workspace> workspace_pool::take(std::type_index key) {
  const std::lock_guard<std::mutex> lock(mutex_);
  ++leases_;
  ++leased_;
  // The most recently returned workspace of the type: its pages are the warmest.
  for (auto it = idle_.rbegin(); it != idle_.rend(); ++it) {
    if (it->key == key) {
      std::unique_ptr<pooled_workspace> taken = std::move(it->workspace);
      idle_.erase(std::next(it).base());
      return taken;
    }
  }
  return nullptr;
}

void workspace_pool::give_back(std::type_index key, std::unique_ptr<pooled_workspace> workspace,
                               bool discard, int device) noexcept {
  std::unique_ptr<pooled_workspace> dropped;  // destroyed after the lock is released
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    --leased_;
    if (workspace == nullptr) {
      return;
    }
    if (discard) {
      ++discarded_;
      dropped = std::move(workspace);
    } else {
      try {
        idle_.push_back(entry{key, nullptr});  // may throw; `workspace` is still here then
        idle_.back().workspace = std::move(workspace);
      } catch (...) {
        // Out of memory for the list entry: drop the workspace instead of leaking it; the next
        // lease creates a new one.
        ++discarded_;
        dropped = std::move(workspace);
      }
    }
  }
  if (dropped != nullptr && device >= 0) {
    // Work of the lease may still use the memory, and another device may be current here. Page-locked
    // memory waits for its stream before it is freed (pinned_host_memory_resource::deallocate()),
    // and the per-thread default stream means the one of the current device.
    std::optional<scoped_device> current;
    try {
      current.emplace(device);
    } catch (...) {  // NOLINT(bugprone-empty-catch): the memory is freed all the same
    }
    dropped.reset();
  }
}

void workspace_pool::note_created() noexcept {
  note_reservation();  // a new workspace is a reservation (invariant I9, budget_counters.hpp)
  const std::lock_guard<std::mutex> lock(mutex_);
  ++created_;
}

workspace_pool::~workspace_pool() {
  release_idle();
}

void workspace_pool::release_idle() noexcept {
  std::vector<entry> dropped;  // destroyed after the lock is released
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    dropped.swap(idle_);
  }
  // A device workspace's memory is released on the calling thread's stream, which need not be the
  // one its last CUDA lease used (per-thread default streams): wait for that lease's work first.
  for (entry& e : dropped) {
    if (e.workspace != nullptr) {
      e.workspace->fence().synchronize();
    }
  }
}

workspace_pool_statistics workspace_pool::statistics() const {
  const std::lock_guard<std::mutex> lock(mutex_);
  workspace_pool_statistics s;
  s.idle = idle_.size();
  s.leased = leased_;
  s.created = created_;
  s.discarded = discarded_;
  s.leases = leases_;
  for (const entry& e : idle_) {
    s.idle_bytes += e.workspace->bytes();
  }
  return s;
}

}  // namespace dyng::detail
