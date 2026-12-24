// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file cycle_count.hpp
 * @brief The clock of a test kernel that waits (ADR 0131, item 9). Compiles with nvcc and with a host
 *        compiler.
 */
#pragma once

#include "operators/execution.hpp"

namespace dyng::test {

/// The clock cycles that a kernel has waited. `clock64() - start` is not enough: an illegal memory
/// access of any process can set the counter of the card whose kernel made it back to 0, also for the
/// kernels of others. The difference is then negative until the counter has passed `start` again,
/// which can take minutes. This count goes on after such a step.
class cycle_count {
 public:
  /// @param[in] now The clock when the wait starts.
  DYNG_HD explicit cycle_count(long long now) : last_(now) {}
  /// @param[in] now The clock. @return The cycles since the start, without steps back.
  DYNG_HD long long read(long long now) {
    if (now > last_) {
      cycles_ += now - last_;
    }
    last_ = now;
    return cycles_;
  }

 private:
  long long last_;
  long long cycles_ = 0;
};

}  // namespace dyng::test
