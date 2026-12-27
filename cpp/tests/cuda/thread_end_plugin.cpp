// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file thread_end_plugin.cpp
 * @brief A library that uses dynG and that thread_end_dlopen_test.cpp loads, as a plugin of an
 *        application would be.
 */
#include <dyng/core/array_view.hpp>
#include <dyng/core/backend.hpp>
#include <dyng/core/buffer.hpp>
#include <dyng/core/copy.hpp>
#include <dyng/core/resources.hpp>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <vector>

namespace dyng::test::hyper {
cudaError_t queue_delayed_copy(const std::int32_t* from, std::int32_t* to, std::size_t n,
                               long long spin_cycles, cudaStream_t stream);
}  // namespace dyng::test::hyper

/// Leaves a copy under way on the per-thread default stream of the calling thread, behind a kernel
/// that spins. Returns 0 (done), 1 (no device is visible) or 2 (an error).
extern "C" __attribute__((visibility("default"))) int dyng_test_leave_work() {
  try {
    if (!dyng::backend_available(dyng::backend::cuda)) return 1;
    static const std::vector<std::int32_t> source(1000, 7);
    const dyng::resources res = dyng::resources::cuda(0);
    dyng::buffer<std::int32_t> device(res, source.size());
    if (dyng::test::hyper::queue_delayed_copy(nullptr, nullptr, 0, 100000000LL,
                                              cudaStreamPerThread) != cudaSuccess) {
      return 2;
    }
    dyng::copy(res, dyng::host_view(source), device.view());
    return cudaStreamQuery(cudaStreamPerThread) == cudaErrorNotReady ? 0 : 2;
  } catch (const std::exception&) {
    return 2;
  }
}
