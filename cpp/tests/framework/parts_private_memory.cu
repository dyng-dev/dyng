// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file parts_private_memory.cu
 * @brief The private memory of a part (framework/parts.hpp) is closed to other cards while its
 *        shared memory is open: a kernel on card 0 reads the shared array of a part on card 1, then
 *        the private one, which must end in cudaErrorIllegalAddress.
 *
 * A program of its own (CTest `parts.private_memory_faults`), because the error is final: no CUDA
 * call of the process works after it. It does not run under memcheck, which reports the access, and
 * not beside other tests: the error can set clock64() back to about 0 in every kernel on the reader's
 * card, also in those of other processes (measured; they are not disturbed otherwise). Kernels that
 * wait by the clock must bear it (support/cycle_count.hpp).
 * Exit code 77 means skipped: parts cannot lie on two cards here.
 */
#include "framework/parts_support.hpp"
#include "util/cuda_check.hpp"

#include <dyng/core/copy.hpp>
#include <dyng/core/resources.hpp>

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <exception>
#include <vector>

namespace {

namespace framework = dyng::detail::framework;
using framework::part_access;

constexpr std::uint32_t n = 4096;

__global__ void fill_kernel(std::uint32_t* to, std::uint32_t base) {
  for (std::uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
    to[i] = base + i;
  }
}

__global__ void copy_kernel(framework::remote_view<std::uint32_t, false> from, std::uint32_t* to) {
  for (std::uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
    to[i] = from.load(i);
  }
}

/// Copies through a view on the card and stream of `res`, waits and returns the error.
cudaError_t copy_and_wait(const dyng::resources& res,
                          framework::remote_view<std::uint32_t, false> from, std::uint32_t* to) {
  const dyng::detail::scoped_device guard(res.device());
  const auto stream = static_cast<cudaStream_t>(res.stream().get());
  copy_kernel<<<1, 256, 0, stream>>>(from, to);
  const cudaError_t launched = cudaGetLastError();
  return launched != cudaSuccess ? launched : cudaStreamSynchronize(stream);
}

int fail(const char* what, cudaError_t error) {
  std::printf("FAILED: %s (%s)\n", what, cudaGetErrorName(error));
  return 1;
}

int run() {
  framework::part_group group(dyng::resources::cuda(), {0, 1});
  auto shared = group.make_array<std::uint32_t>("shared", part_access::peers_read, {n, n});
  auto closed = group.make_array<std::uint32_t>("closed", part_access::own, {n, n});
  auto out = group.make_array<std::uint32_t>("out", part_access::own, {n, n});
  {
    const dyng::resources& owner = group.res(1);
    const dyng::detail::scoped_device guard(owner.device());
    const auto stream = static_cast<cudaStream_t>(owner.stream().get());
    fill_kernel<<<1, 256, 0, stream>>>(shared.own(1).data(), 100);
    fill_kernel<<<1, 256, 0, stream>>>(closed.own(1).data(), 200);
    DYNG_CUDA_TRY(cudaGetLastError());
  }
  group.synchronize();
  const std::vector<std::uint32_t> own = dyng::to_vector(group.res(1), closed.own(1));
  if (own.front() != 200 || own.back() != 200 + n - 1) {
    return fail("the owner does not read its private memory", cudaSuccess);
  }
  const dyng::resources& reader = group.res(0);
  const cudaError_t open = copy_and_wait(reader, shared.view<false>(0, 1), out.own(0).data());
  if (open != cudaSuccess) {
    return fail("the shared memory of the other card cannot be read", open);
  }
  const std::vector<std::uint32_t> seen = dyng::to_vector(reader, out.own(0));
  for (std::uint32_t i = 0; i < n; ++i) {
    if (seen[i] != 100 + i) {
      return fail("the shared memory of the other card shows wrong values", cudaSuccess);
    }
  }
  std::printf("the shared memory of the other card was read\n");
  const cudaError_t refused = copy_and_wait(reader, closed.view<false>(0, 1), out.own(0).data());
  if (refused != cudaErrorIllegalAddress) {
    return fail("the private memory of the other card did not stop the kernel", refused);
  }
  std::printf("the private memory of the other card stopped the kernel (%s)\n",
              cudaGetErrorName(refused));
  return 0;  // the arrays and the group now log the same error and do not throw
}

}  // namespace

int main() {
  try {
    const dyng::test::cards_for_parts& cards = dyng::test::usable_cards();
    if (cards.count < 2) {
      std::printf("needs 2 cards for its parts: %s\n", cards.missing.c_str());
      return dyng::test::two_gpus_required() ? 1 : 77;
    }
    return run();
  } catch (const std::exception& e) {
    std::printf("FAILED: %s\n", e.what());
    return 1;
  }
}
