// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file engine_checks.hpp
 * @brief The checks of an engine choice (dyng::engine) that every algorithm and the framework
 *        share: whether a value is one of the enumeration, and the refusal of engine::lean by an
 *        algorithm that has no lean engine.
 */
#pragma once

#include <dyng/core/error.hpp>
#include <dyng/core/types.hpp>

namespace dyng::detail {

/**
 * @brief Whether a value is an enumerator of dyng::engine (a cast integer may not be).
 * @param[in] e The value.
 * @return true for automatic, fused, operators and lean.
 */
constexpr bool is_engine(engine e) noexcept {
  switch (e) {
    case engine::automatic:
    case engine::fused:
    case engine::operators:
    case engine::lean:
      return true;
  }
  return false;
}

/**
 * @brief Refuse engine::lean on the cuda backend for an algorithm without a lean engine.
 *
 * Called by compute() and update() before anything is changed. The host backends ignore
 * options::cuda_engine and never call it.
 * @param[in] what         The call, for the message (e.g. "sssp::update").
 * @param[in] algorithm    The algorithm (e.g. "sssp").
 * @param[in] alternatives The engines that exist, as the message names them (e.g.
 *                         "engine::automatic or engine::fused").
 * @throws not_supported_error always.
 */
[[noreturn]] inline void throw_no_lean_engine(const char* what, const char* algorithm,
                                              const char* alternatives) {
  throw not_supported_error(concat_message(
      "dyng: ", what, ": ", algorithm,
      " has no lean engine on the cuda backend in this release; use ", alternatives));
}

}  // namespace dyng::detail
