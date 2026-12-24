// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file row_access_probe.cu
 * @brief What the row accessor of the lean engines costs: pairs of kernels that do the same work, one
 *        through util/row_access.cuh and one with the CSR loop written by hand.
 *
 * The pairs are the sum of a row, the lower bound of an id in a row, and the sum of the unmarked
 * entries of a row, each with 32 and 64-bit offsets. The tests check that both kernels of a pair
 * give the numbers of the host. The point of the pairs is their machine code: on an optimized build
 * (preset parity-cuda) the instruction streams of `<work>_accessor<offset_t>` and
 * `<work>_by_hand<offset_t>`, normalized as parity/triad_sass.py does it, must be equal, or have the
 * same instruction count in every loop and the same registers (ADR 0122).
 */
#include "util/cuda_check.hpp"
#include "util/row_access.cuh"
#include "util/row_access_model.hpp"

#include <dyng/core/buffer.hpp>
#include <dyng/core/resources.hpp>

#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

namespace {

namespace detail = dyng::detail;
using detail::row_pass;
using detail::row_view;

/// The number of this thread in its grid: one row, or one search, per thread.
__device__ __forceinline__ std::uint32_t thread_number() {
  return blockIdx.x * blockDim.x + threadIdx.x;
}

// The sum of a row.

template <typename offset_t>
__global__ void row_sum_accessor(detail::compact_rows<std::uint32_t, offset_t> rows,
                                 std::uint32_t num_rows, std::uint64_t* out) {
  const std::uint32_t v = thread_number();
  if (v >= num_rows) return;
  std::uint64_t sum = 0;
  const auto range = rows.row(v);
  for (offset_t e = range.begin; e < range.end; ++e) {
    sum += rows.id(e);
  }
  out[v] = sum;
}

template <typename offset_t>
__global__ void row_sum_by_hand(const offset_t* offsets, const std::uint32_t* neighbors,
                                std::uint32_t num_rows, std::uint64_t* out) {
  const std::uint32_t v = thread_number();
  if (v >= num_rows) return;
  std::uint64_t sum = 0;
  const offset_t begin = __ldg(offsets + v);
  const offset_t end = __ldg(offsets + v + 1);
  for (offset_t e = begin; e < end; ++e) {
    sum += __ldg(neighbors + e);
  }
  out[v] = sum;
}

// The lower bound of targets[v] in row v.

template <typename offset_t>
__global__ void lower_bound_accessor(detail::compact_rows<std::uint32_t, offset_t> rows,
                                     const std::uint32_t* targets, std::uint32_t num_rows,
                                     std::uint64_t* out) {
  const std::uint32_t v = thread_number();
  if (v >= num_rows) return;
  out[v] = detail::row_lower_bound(rows, rows.row(v), targets[v]);
}

template <typename offset_t>
__global__ void lower_bound_by_hand(const offset_t* offsets, const std::uint32_t* neighbors,
                                    const std::uint32_t* targets, std::uint32_t num_rows,
                                    std::uint64_t* out) {
  const std::uint32_t v = thread_number();
  if (v >= num_rows) return;
  const std::uint32_t target = targets[v];
  offset_t begin = __ldg(offsets + v);
  offset_t end = __ldg(offsets + v + 1);
  while (begin < end) {
    const offset_t mid = begin + ((end - begin) >> 1);
    if (__ldg(neighbors + mid) < target) {
      begin = mid + 1;
    } else {
      end = mid;
    }
  }
  out[v] = begin;
}

// The sum of the entries of a row that a deletion pass leaves.

template <typename offset_t>
__global__ void unmarked_sum_accessor(detail::marked_compact_rows<std::uint32_t, offset_t> rows,
                                      std::uint32_t num_rows, std::uint64_t* out) {
  const std::uint32_t v = thread_number();
  if (v >= num_rows) return;
  std::uint64_t sum = 0;
  const auto range = rows.row(v);
  for (offset_t e = range.begin; e < range.end; ++e) {
    if (rows.template visible<row_pass::deletion, row_view::kept_graph>(v, e)) {
      sum += rows.id(e);
    }
  }
  out[v] = sum;
}

template <typename offset_t>
__global__ void unmarked_sum_by_hand(const offset_t* offsets, const std::uint32_t* neighbors,
                                     const std::int32_t* change_ids, std::uint32_t num_rows,
                                     std::uint64_t* out) {
  const std::uint32_t v = thread_number();
  if (v >= num_rows) return;
  std::uint64_t sum = 0;
  const offset_t begin = __ldg(offsets + v);
  const offset_t end = __ldg(offsets + v + 1);
  for (offset_t e = begin; e < end; ++e) {
    if (__ldg(change_ids + e) == 0x7f7f7f7f) {
      sum += __ldg(neighbors + e);
    }
  }
  out[v] = sum;
}

/// Random marked rows on the device, a search target per row, and the launches of the pairs.
template <typename offset_t>
class RowAccessProbe : public ::testing::Test {
 protected:
  void SetUp() override {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
      GTEST_SKIP() << "no CUDA device";
    }
    res_ = std::make_unique<dyng::resources>(dyng::resources::cuda());
    model_ = dyng::test::random_model(7, dyng::test::marking::some, false);
    const dyng::test::row_arrays<detail::marked_compact_rows<std::uint32_t, offset_t>> arrays(
        model_, 7);
    begins_ = arrays.begins;
    for (std::size_t v = 0; v < model_.size(); ++v) {
      // An id of the row, the id after it, or (an empty row) any id.
      targets_.push_back(model_[v].empty()
                             ? 5U
                             : static_cast<std::uint32_t>(model_[v][model_[v].size() / 2].id +
                                                          static_cast<std::int64_t>(v % 2)));
    }
    offsets_ = copy(arrays.offsets);
    neighbors_ = copy(arrays.neighbors);
    change_ids_ = copy(arrays.change_ids);
    device_targets_ = copy(targets_);
  }

  /// A copy of a host vector in device memory.
  template <typename value_t>
  std::unique_ptr<dyng::buffer<value_t>> copy(const std::vector<value_t>& values) {
    auto out = std::make_unique<dyng::buffer<value_t>>(*res_, values.size());
    DYNG_CUDA_TRY(cudaMemcpyAsync(out->data(), values.data(), values.size() * sizeof(value_t),
                                  cudaMemcpyHostToDevice, stream()));
    return out;
  }

  [[nodiscard]] cudaStream_t stream() const {
    return static_cast<cudaStream_t>(res_->stream().get());
  }

  /// Launches a kernel of the pairs with one thread per row and returns its numbers.
  template <typename kernel_t, typename... args_t>
  std::vector<std::uint64_t> run(kernel_t kernel, args_t... args) {
    const auto n = static_cast<std::uint32_t>(model_.size());
    dyng::buffer<std::uint64_t> out(*res_, n);
    kernel<<<(n + 63) / 64, 64, 0, stream()>>>(args..., n, out.data());
    DYNG_CHECK_KERNEL(stream());
    std::vector<std::uint64_t> host(n);
    DYNG_CUDA_TRY(cudaMemcpyAsync(host.data(), out.data(), n * sizeof(std::uint64_t),
                                  cudaMemcpyDeviceToHost, stream()));
    DYNG_CUDA_TRY(cudaStreamSynchronize(stream()));
    return host;
  }

  std::unique_ptr<dyng::resources> res_;
  dyng::test::model_rows model_;
  std::vector<std::int64_t> begins_;
  std::vector<std::uint32_t> targets_;
  std::unique_ptr<dyng::buffer<offset_t>> offsets_;
  std::unique_ptr<dyng::buffer<std::uint32_t>> neighbors_;
  std::unique_ptr<dyng::buffer<std::int32_t>> change_ids_;
  std::unique_ptr<dyng::buffer<std::uint32_t>> device_targets_;
};

struct offset_name {
  template <typename offset_t>
  static std::string GetName(int /*index*/) {
    return "offsets_" + std::to_string(8 * sizeof(offset_t));
  }
};
using probe_offsets = ::testing::Types<std::uint32_t, std::uint64_t>;
TYPED_TEST_SUITE(RowAccessProbe, probe_offsets, offset_name);

TYPED_TEST(RowAccessProbe, RowSumsAreEqual) {
  std::vector<std::uint64_t> expected;
  for (const auto& row : this->model_) {
    std::uint64_t sum = 0;
    for (const auto& entry : row) sum += static_cast<std::uint64_t>(entry.id);
    expected.push_back(sum);
  }
  const detail::compact_rows<std::uint32_t, TypeParam> rows{this->offsets_->data(),
                                                            this->neighbors_->data()};
  EXPECT_EQ(this->run(row_sum_accessor<TypeParam>, rows), expected);
  EXPECT_EQ(this->run(row_sum_by_hand<TypeParam>, rows.offsets, rows.neighbors), expected);
}

TYPED_TEST(RowAccessProbe, LowerBoundsAreEqual) {
  std::vector<std::uint64_t> expected;
  for (std::size_t v = 0; v < this->model_.size(); ++v) {
    const auto& row = this->model_[v];
    const auto less = std::count_if(row.begin(), row.end(), [&](const auto& entry) {
      return entry.id < static_cast<std::int64_t>(this->targets_[v]);
    });
    expected.push_back(static_cast<std::uint64_t>(this->begins_[v] + less));
  }
  const detail::compact_rows<std::uint32_t, TypeParam> rows{this->offsets_->data(),
                                                            this->neighbors_->data()};
  const std::uint32_t* const targets = this->device_targets_->data();
  EXPECT_EQ(this->run(lower_bound_accessor<TypeParam>, rows, targets), expected);
  EXPECT_EQ(this->run(lower_bound_by_hand<TypeParam>, rows.offsets, rows.neighbors, targets),
            expected);
}

TYPED_TEST(RowAccessProbe, SumsOfTheUnmarkedEntriesAreEqual) {
  std::vector<std::uint64_t> expected;
  for (const auto& row : this->model_) {
    std::uint64_t sum = 0;
    for (const auto& entry : row) {
      if (!entry.changed) sum += static_cast<std::uint64_t>(entry.id);
    }
    expected.push_back(sum);
  }
  const detail::marked_compact_rows<std::uint32_t, TypeParam> rows{
      this->offsets_->data(), this->neighbors_->data(), this->change_ids_->data()};
  EXPECT_EQ(this->run(unmarked_sum_accessor<TypeParam>, rows), expected);
  EXPECT_EQ(
      this->run(unmarked_sum_by_hand<TypeParam>, rows.offsets, rows.neighbors, rows.change_ids),
      expected);
}

}  // namespace
