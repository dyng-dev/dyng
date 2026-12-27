// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file drain_on_exception.hpp
 * @brief A guard that waits for the stream of a handle when an exception leaves its scope. Host-only
 *        header.
 *
 * Two things need the wait. Queued work may still use memory that the exception frees: a pinned
 * upload array, or a host array of the scope. And the exception may end the thread: with driver 590
 * a host thread that has taken memory from a CUDA pool on its per-thread default stream and ends
 * while a copy into it is under way never ends, so that a join() of it waits for ever.
 */
#pragma once

#include "core/cuda_runtime.hpp"

#include <dyng/core/backend.hpp>
#include <dyng/core/resources.hpp>
#include <dyng/core/stream.hpp>

#include <exception>

namespace dyng::detail {

/// Waits for the stream of a CUDA handle if an exception leaves the scope. Nothing without an
/// exception, and nothing for the handle of a host backend.
class drain_on_exception {
 public:
  /// @brief Guard a scope. @param[in] res The handle whose stream is waited for.
  explicit drain_on_exception(const resources& res) noexcept
      : cuda_(res.get_backend() == backend::cuda),
        device_(res.device()),
        stream_(res.stream()),
        exceptions_(std::uncaught_exceptions()) {}
  drain_on_exception(const drain_on_exception&) = delete;             ///< not copyable
  drain_on_exception& operator=(const drain_on_exception&) = delete;  ///< not copyable
  ~drain_on_exception() {
    if (!cuda_ || std::uncaught_exceptions() <= exceptions_) {
      return;
    }
    try {
      cuda_synchronize(device_, stream_);
    } catch (...) {  // NOLINT(bugprone-empty-catch): the exception that is on its way counts
    }
  }

 private:
  bool cuda_;
  int device_;
  stream_ref stream_;
  int exceptions_;
};

}  // namespace dyng::detail
