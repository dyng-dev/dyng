// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file row_access_cuda_test.cu
 * @brief The row accessor of the lean engines (util/row_access.cuh) in device kernels: the checks of
 *        row_access_test.cpp with the arrays in device memory, against the same host model
 *        (row_access_model.hpp).
 */
#include "operators/cuda_execution.cuh"
#include "util/row_access.cuh"
#include "util/row_access_model.hpp"

#include <dyng/core/buffer.hpp>
#include <dyng/core/resources.hpp>

#include <cuda_runtime.h>

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace {

bool have_device() {
  int devices = 0;
  return cudaGetDeviceCount(&devices) == cudaSuccess && devices > 0;
}

/// The device as the place of the arrays and of the work (host_place's twin).
class device_place {
 public:
  /// The pointer a rows type reads a vector through: a copy in device memory.
  template <typename value_t>
  const value_t* operator()(const std::vector<value_t>& values) {
    auto copy = std::make_shared<dyng::buffer<value_t>>(res_, values.size());
    exec_.upload(copy->data(), values.data(), static_cast<std::int64_t>(values.size()));
    const value_t* const data = copy->data();
    copies_.push_back(std::move(copy));
    return data;
  }

  /// Runs `ask(out)(i)` for i in [0, n) in a kernel and returns the n answers.
  template <typename answer_t, typename ask_t>
  std::vector<answer_t> answers(std::size_t n, ask_t ask) {
    dyng::buffer<answer_t> out(res_, n);
    exec_.for_each(static_cast<std::int64_t>(n), ask(out.data()));
    std::vector<answer_t> host(n);
    exec_.download(host.data(), out.data(), static_cast<std::int64_t>(n));
    return host;
  }

 private:
  dyng::resources res_ = dyng::resources::cuda();
  dyng::detail::operators::cuda_exec exec_{res_};
  std::vector<std::shared_ptr<void>> copies_;
};

template <typename rows_t>
class RowAccess : public ::testing::Test {};
TYPED_TEST_SUITE(RowAccess, dyng::test::rows_under_test, dyng::test::rows_type_name);

TYPED_TEST(RowAccess, RandomRowsEqualTheModel) {
  if (!have_device()) GTEST_SKIP() << "no CUDA device";
  device_place place;
  dyng::test::expect_random_rows_equal_the_model<TypeParam>(place);
}

TEST(RowPositions, OffsetsPast32Bits) {
  if (!have_device()) GTEST_SKIP() << "no CUDA device";
  device_place place;
  dyng::test::expect_offsets_past_32_bits<std::int64_t>(place);
  dyng::test::expect_offsets_past_32_bits<std::uint64_t>(place);
}

TEST(RowPositions, SearchesAtHighPositions) {
  if (!have_device()) GTEST_SKIP() << "no CUDA device";
  device_place place;
  // begin + end does not fit into 32 bits here.
  dyng::test::expect_searches_from<std::uint32_t>(place, 3000000000U);
  dyng::test::expect_searches_from<std::int64_t>(place, (std::int64_t{1} << 40) + 3);
  dyng::test::expect_searches_from<std::uint64_t>(place, (std::uint64_t{1} << 32) - 1500);
}

}  // namespace
