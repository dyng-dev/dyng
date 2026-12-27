// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file thread_end_dlopen_test.cpp
 * @brief A thread that used dynG from a library that was loaded with dlopen() ends, also when the
 *        library is closed before (ADR 0133). This program does not link dynG, so dlclose() could
 *        take it away.
 */
#include "support/join_or_die.hpp"

#include <gtest/gtest.h>

#include <dlfcn.h>

#include <atomic>
#include <string>
#include <thread>

namespace {

using leave_work_t = int();

/// Loads the library in a thread, lets it leave work under way, and closes it before the thread
/// ends (`close_before`) or after.
void load_use_and_end(bool close_before) {
  std::atomic<int> status{3};
  void* library = nullptr;
  std::thread thread([&] {
    library = ::dlopen(DYNG_TEST_PLUGIN, RTLD_NOW | RTLD_LOCAL);
    if (library == nullptr) return;
    auto* leave_work = reinterpret_cast<leave_work_t*>(::dlsym(library, "dyng_test_leave_work"));
    if (leave_work != nullptr) status = leave_work();
    if (close_before) (void)::dlclose(library);
  });
  dyng::test::join_or_die(thread, close_before ? "the library is closed before the thread ends"
                                               : "the library is closed after the thread");
  ASSERT_NE(library, nullptr) << ::dlerror();
  if (!close_before) {
    EXPECT_EQ(::dlclose(library), 0);
  }
  if (status == 1) GTEST_SKIP() << "no CUDA device is visible";
  EXPECT_EQ(status, 0);
}

TEST(CudaThreadEndDlopen, TheLibraryIsClosedAfterTheThread) {
  load_use_and_end(false);
}

TEST(CudaThreadEndDlopen, TheLibraryIsClosedBeforeTheThreadEnds) {
  load_use_and_end(true);
}

}  // namespace
