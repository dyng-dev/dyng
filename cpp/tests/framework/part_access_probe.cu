// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file part_access_probe.cu
 * @brief What the view of another part's memory costs in a release: pairs of kernels that do the same
 *        work, one through remote_view<T, false> (framework/part_access.cuh) and one with a plain
 *        pointer.
 *
 * The pairs are a load, a store and the sum of an array, each for entries of 4 and of 8 bytes. The
 * tests check that both kernels of a pair give the numbers of the host. The point of the pairs is
 * their machine code: on an optimized build (preset parity-cuda) the instruction streams of
 * `<work>_view<value_t>` and `<work>_by_hand<value_t>`, normalized as parity/triad_sass.py does it,
 * must be equal, or have the same instruction count in every loop and the same registers.
 */
#include "framework/part_access.cuh"
#include "framework/parts_support.hpp"
#include "util/cuda_check.hpp"

#include <dyng/core/array_view.hpp>
#include <dyng/core/buffer.hpp>
#include <dyng/core/copy.hpp>
#include <dyng/core/resources.hpp>

#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace {

using dyng::detail::framework::remote_view;

/// Entries that one thread of the sums adds.
constexpr std::uint32_t slice = 100;

/// The number of this thread in its grid.
__device__ __forceinline__ std::uint32_t thread_number() {
  return blockIdx.x * blockDim.x + threadIdx.x;
}

template <typename value_t>
__global__ void load_view(remote_view<value_t, false> from, std::uint32_t n, value_t* out) {
  const std::uint32_t i = thread_number();
  if (i >= n) return;
  out[i] = from.load(i);
}

template <typename value_t>
__global__ void load_by_hand(const value_t* from, std::uint32_t n, value_t* out) {
  const std::uint32_t i = thread_number();
  if (i >= n) return;
  out[i] = from[i];
}

template <typename value_t>
__global__ void store_view(const value_t* from, std::uint32_t n, remote_view<value_t, false> to) {
  const std::uint32_t i = thread_number();
  if (i >= n) return;
  to.store(i, from[i]);
}

template <typename value_t>
__global__ void store_by_hand(const value_t* from, std::uint32_t n, value_t* to) {
  const std::uint32_t i = thread_number();
  if (i >= n) return;
  to[i] = from[i];
}

template <typename value_t>
__global__ void sum_view(remote_view<value_t, false> from, std::uint32_t n, value_t* out) {
  const std::uint32_t t = thread_number();
  if (t * slice >= n) return;
  value_t sum = 0;
  for (std::uint32_t i = t * slice; i < (t + 1) * slice && i < n; ++i) {
    sum += from.load(i);
  }
  out[t] = sum;
}

template <typename value_t>
__global__ void sum_by_hand(const value_t* from, std::uint32_t n, value_t* out) {
  const std::uint32_t t = thread_number();
  if (t * slice >= n) return;
  value_t sum = 0;
  for (std::uint32_t i = t * slice; i < (t + 1) * slice && i < n; ++i) {
    sum += from[i];
  }
  out[t] = sum;
}

/// An array on the device and the launches of the pairs.
template <typename value_t>
class PartAccessProbe : public ::testing::Test {
 protected:
  static constexpr std::uint32_t n = 6950;

  void SetUp() override {
    DYNG_NEED_CARDS(1);
    for (std::uint32_t i = 0; i < n; ++i) {
      values_.push_back(static_cast<value_t>(0x9E3779B97F4A7C15ULL * (i + 1)));
    }
    data_ = dyng::to_space(res(), dyng::host_view(values_), dyng::memory_space::device);
  }

  static const dyng::resources& res() {
    static const dyng::resources cuda = dyng::resources::cuda();
    return cuda;
  }

  /// Launches a kernel with one thread per entry and returns what it wrote.
  template <typename launch_t>
  std::vector<value_t> run(std::size_t size, launch_t launch) {
    dyng::buffer<value_t> out(res(), size);
    const auto stream = static_cast<cudaStream_t>(res().stream().get());
    launch(dim3((static_cast<unsigned int>(size) + 63) / 64), stream, out.data());
    DYNG_CHECK_KERNEL(stream);
    return dyng::to_vector(res(), out.view());
  }

  std::vector<value_t> values_;
  dyng::buffer<value_t> data_;
};

struct value_name {
  template <typename value_t>
  static std::string GetName(int /*index*/) {
    return std::to_string(sizeof(value_t)) + "_bytes";
  }
};
using probe_values = ::testing::Types<std::uint32_t, std::uint64_t>;
TYPED_TEST_SUITE(PartAccessProbe, probe_values, value_name);

TYPED_TEST(PartAccessProbe, LoadsAreEqual) {
  TypeParam* const data = this->data_.data();
  EXPECT_EQ(this->run(this->n,
                      [&](dim3 blocks, cudaStream_t stream, TypeParam* out) {
                        load_view<TypeParam><<<blocks, 64, 0, stream>>>(
                            remote_view<TypeParam, false>(data), this->n, out);
                      }),
            this->values_);
  EXPECT_EQ(this->run(this->n,
                      [&](dim3 blocks, cudaStream_t stream, TypeParam* out) {
                        load_by_hand<TypeParam><<<blocks, 64, 0, stream>>>(data, this->n, out);
                      }),
            this->values_);
}

TYPED_TEST(PartAccessProbe, StoresAreEqual) {
  TypeParam* const data = this->data_.data();
  EXPECT_EQ(this->run(this->n,
                      [&](dim3 blocks, cudaStream_t stream, TypeParam* out) {
                        store_view<TypeParam><<<blocks, 64, 0, stream>>>(
                            data, this->n, remote_view<TypeParam, false>(out));
                      }),
            this->values_);
  EXPECT_EQ(this->run(this->n,
                      [&](dim3 blocks, cudaStream_t stream, TypeParam* out) {
                        store_by_hand<TypeParam><<<blocks, 64, 0, stream>>>(data, this->n, out);
                      }),
            this->values_);
}

TYPED_TEST(PartAccessProbe, SumsAreEqual) {
  std::vector<TypeParam> expected((this->n + slice - 1) / slice, 0);
  for (std::uint32_t i = 0; i < this->n; ++i) {
    expected[i / slice] += this->values_[i];
  }
  TypeParam* const data = this->data_.data();
  EXPECT_EQ(this->run(expected.size(),
                      [&](dim3 blocks, cudaStream_t stream, TypeParam* out) {
                        sum_view<TypeParam><<<blocks, 64, 0, stream>>>(
                            remote_view<TypeParam, false>(data), this->n, out);
                      }),
            expected);
  EXPECT_EQ(this->run(expected.size(),
                      [&](dim3 blocks, cudaStream_t stream, TypeParam* out) {
                        sum_by_hand<TypeParam><<<blocks, 64, 0, stream>>>(data, this->n, out);
                      }),
            expected);
}

}  // namespace
