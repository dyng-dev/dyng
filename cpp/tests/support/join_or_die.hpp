// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file join_or_die.hpp
 * @brief join() with a time limit, for tests about threads that may never end (ADR 0133).
 */
#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <string>
#include <thread>

namespace dyng::test {

/// Joins `thread`. If it has not ended after two minutes it never will: the program ends then, with a
/// failure, because a thread that hangs in the driver cannot be stopped, and because no new thread
/// of the process can use CUDA any more.
inline void join_or_die(std::thread& thread, const std::string& what) {
  std::future<void> joined = std::async(std::launch::async, [&thread] { thread.join(); });
  if (joined.wait_for(std::chrono::minutes(2)) != std::future_status::ready) {
    std::fprintf(stderr, "[  FAILED  ] %s: the thread does not end\n", what.c_str());
    std::fflush(nullptr);
    std::_Exit(1);
  }
}

}  // namespace dyng::test
