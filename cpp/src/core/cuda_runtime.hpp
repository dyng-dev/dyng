// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file cuda_runtime.hpp
 * @brief Private host-side helpers of the CUDA backend: device queries, the device guard, stream
 *        synchronization, warm-up and cross-space copies (PLAN Sections 4.6 and 4.7.1).
 *
 * Host-only (no CUDA headers), so every build compiles the callers; the definitions live in
 * cuda_runtime.cpp, whose body is compiled only with DYNG_HAS_CUDA. Without CUDA, the functions
 * that need a device throw not_supported_error and cuda_device_count() returns 0.
 */
#pragma once

#include <dyng/core/memory.hpp>
#include <dyng/core/stream.hpp>

#include <cstddef>
#include <initializer_list>
#include <string>
#include <string_view>
#include <thread>

namespace dyng::detail {

/**
 * @brief What the CUDA backend records about its device once, when resources::cuda() is created
 *        (PLAN Section 4.6 rule 7: engine::automatic reads the cooperative-launch capability and
 *        the co-resident block count from here instead of querying on every call).
 */
struct cuda_device_properties {
  int ordinal = -1;                           ///< device ordinal
  std::string name;                           ///< marketing name (e.g. "NVIDIA RTX A5000")
  int major = 0;                              ///< compute capability, major
  int minor = 0;                              ///< compute capability, minor
  int multiprocessor_count = 0;               ///< SMs
  int max_threads_per_multiprocessor = 0;     ///< resident threads per SM
  int max_threads_per_block = 0;              ///< threads per block
  int max_shared_memory_per_block_optin = 0;  ///< opt-in shared memory per block (bytes)
  std::size_t total_global_memory = 0;        ///< bytes of device memory
  bool cooperative_launch = false;            ///< cudaLaunchCooperativeKernel is supported
  bool memory_pools = false;                  ///< stream-ordered allocation is supported
};

/**
 * @brief The number of CUDA devices this process can use.
 * @return 0 if CUDA is not built, no driver is loaded or no device is visible.
 */
[[nodiscard]] int cuda_device_count() noexcept;

/**
 * @brief Throw the error of a CUDA call that finds no device it can use.
 *
 * The message says why: no device is visible (the driver, `CUDA_VISIBLE_DEVICES`), or the CUDA
 * runtime cannot be initialized in this process (`cudaErrorInitializationError`), which is what a
 * process forked after its parent initialized CUDA gets (the message names fork and the remedy).
 * @throws not_supported_error always.
 */
[[noreturn]] void throw_no_cuda_device();

/**
 * @brief Query a device's properties.
 * @param[in] device Device ordinal.
 * @return The properties.
 * @throws invalid_argument_error if `device` is out of range.
 * @throws not_supported_error    if CUDA is not built or no device is visible.
 * @throws cuda_error             if the runtime reports an error.
 */
[[nodiscard]] cuda_device_properties query_cuda_device(int device);

/**
 * @brief Make a device current for the lifetime of the guard and restore the previous one.
 *
 * Cheap when the device is already current (one cudaGetDevice). The library calls it at every
 * public entry that enqueues CUDA work, so a caller's current device never matters and is never
 * changed behind its back.
 *
 * It also marks the device as used by the calling thread: when that thread ends, it waits for its
 * per-thread default stream on every device it used this way (ADR 0133; not the first thread of
 * the process). Code that puts work on a stream without this guard is not covered.
 */
class scoped_device {
 public:
  /**
   * @brief Make `device` current.
   * @param[in] device Device ordinal (>= 0).
   * @throws cuda_error if the device cannot be made current.
   */
  explicit scoped_device(int device);
  scoped_device(const scoped_device&) = delete;             ///< not copyable
  scoped_device& operator=(const scoped_device&) = delete;  ///< not copyable
  scoped_device(scoped_device&&) = delete;                  ///< not movable
  scoped_device& operator=(scoped_device&&) = delete;       ///< not movable
  /// @brief Restore the previously current device.
  ~scoped_device();

 private:
  [[maybe_unused]] int previous_ = -1;  // unused in builds without CUDA
};

/**
 * @brief Wait for a stream of a device.
 * @param[in] device Device ordinal (the per-thread default stream is per device), or -1 for the
 *                   current device.
 * @param[in] stream The stream.
 * @throws cuda_error if the runtime reports an error.
 */
void cuda_synchronize(int device, stream_ref stream);

/**
 * @brief Initialise a device ahead of timed work: create its primary context, load every kernel
 *        group (core/kernel_groups.hpp) and every registered library kernel (lazy module loading
 *        would otherwise load each one inside the first timed call; this replaces the originals'
 *        setenv("CUDA_MODULE_LOADING", "EAGER")), touch the stream and prime the memory resource
 *        with one small allocation.
 * @param[in] device Device ordinal.
 * @param[in] stream The stream of the resources.
 * @param[in] memory The memory resource of the resources.
 * @return The number of kernels loaded.
 * @throws cuda_error if the runtime reports an error.
 */
std::size_t cuda_warm_up(int device, stream_ref stream, memory_resource_ref memory);

/**
 * @brief cuda_warm_up() restricted to kernel groups (core/kernel_groups.hpp): loads the named
 *        groups, then warms up the registered kernels outside every group and those of the loaded
 *        groups; the other groups stay unloaded.
 * @param[in] device Device ordinal.
 * @param[in] stream The stream of the resources.
 * @param[in] memory The memory resource of the resources.
 * @param[in] groups The groups to load (names without a group are ignored).
 * @return The number of kernels warmed up.
 * @throws cuda_error if the runtime reports an error.
 */
std::size_t cuda_warm_up_groups(int device, stream_ref stream, memory_resource_ref memory,
                                std::initializer_list<std::string_view> groups);

/**
 * @brief Copy bytes between any two memory spaces, ordered on `stream` (cudaMemcpyAsync with
 *        cudaMemcpyDefault; unified addressing tells the runtime where each pointer lives).
 * @param[out] dst    Destination.
 * @param[in]  src    Source.
 * @param[in]  bytes  Byte count (> 0).
 * @param[in]  stream Stream the copy is ordered on.
 * @param[in]  device Device of the stream (made current for the call), or -1 for the current one.
 * @throws cuda_error if the runtime reports an error.
 */
void cuda_copy_bytes(void* dst, const void* src, std::size_t bytes, stream_ref stream, int device);

/**
 * @brief Times the work of a stream between two points with a pair of CUDA events (the device
 *        side of a profiler stage, profiler_options::cuda_events; PLAN Section 4.7.5).
 *
 * The constructor creates both events and records the first on the stream; stop() records the
 * second, waits for it and returns the elapsed device time.
 */
class cuda_event_timer {
 public:
  /**
   * @brief Create the events and record the start on `stream`.
   * @param[in] device Device of the stream (>= 0; made current for the calls).
   * @param[in] stream The stream whose work is timed.
   * @throws cuda_error          if the runtime reports an error.
   * @throws not_supported_error if CUDA is not built.
   */
  cuda_event_timer(int device, stream_ref stream);
  cuda_event_timer(const cuda_event_timer&) = delete;             ///< not copyable
  cuda_event_timer& operator=(const cuda_event_timer&) = delete;  ///< not copyable
  cuda_event_timer(cuda_event_timer&&) = delete;                  ///< not movable
  cuda_event_timer& operator=(cuda_event_timer&&) = delete;       ///< not movable
  /// @brief Destroy the events.
  ~cuda_event_timer();

  /**
   * @brief Record the end on the stream, wait for it and return the elapsed time.
   * @return Milliseconds of device time between the two events.
   * @throws cuda_error if the runtime reports an error.
   * @sync Waits for the stream up to the second event.
   */
  double stop();

 private:
  [[maybe_unused]] int device_ = -1;  // unused in builds without CUDA
  [[maybe_unused]] stream_ref stream_;
  [[maybe_unused]] void* start_ = nullptr;  // unused in builds without CUDA
  [[maybe_unused]] void* stop_ = nullptr;
};

/**
 * @brief A point in a stream's work that later work on other streams can be ordered after: one
 *        reusable CUDA event (created on first use), and the stream and host thread that recorded
 *        it (ADR 0015 item 6, M1b review).
 *
 * The per-thread default stream (`cudaStreamPerThread`) is a different stream on every host
 * thread, so "the same stream" means the same handle and, for that handle, the same thread.
 */
class cuda_stream_fence {
 public:
  cuda_stream_fence() noexcept = default;                           ///< nothing recorded
  cuda_stream_fence(const cuda_stream_fence&) = delete;             ///< not copyable
  cuda_stream_fence& operator=(const cuda_stream_fence&) = delete;  ///< not copyable
  cuda_stream_fence(cuda_stream_fence&&) = delete;                  ///< not movable
  cuda_stream_fence& operator=(cuda_stream_fence&&) = delete;       ///< not movable
  /// @brief Destroy the event (errors are logged).
  ~cuda_stream_fence();

  /**
   * @brief Record the current end of `stream`'s work (replaces an earlier record).
   * @param[in] device Device of the stream (>= 0; made current for the call).
   * @param[in] stream The stream.
   * @throws cuda_error          if the runtime reports an error.
   * @throws not_supported_error if CUDA is not built.
   * @async
   */
  void record(int device, stream_ref stream);

  /**
   * @brief Order the later work of `stream` after the recorded point (cudaStreamWaitEvent); a
   *        no-op if nothing was recorded or `stream` is the recording stream (the same handle and,
   *        for the per-thread default stream, the same host thread).
   * @param[in] device Device of the stream (>= 0; made current for the call).
   * @param[in] stream The stream that must wait.
   * @throws cuda_error if the runtime reports an error.
   * @async
   */
  void wait(int device, stream_ref stream) const;

  /**
   * @brief Block the host until the recorded point has completed (no-op if nothing was
   *        recorded; errors are logged).
   * @sync
   */
  void synchronize() const noexcept;

  /**
   * @brief Whether a point was recorded.
   * @return True after a successful record().
   */
  [[nodiscard]] bool recorded() const noexcept {
    return recorded_;
  }

 private:
  [[maybe_unused]] void* event_ = nullptr;  // cudaEvent_t; unused in builds without CUDA
  [[maybe_unused]] int device_ = -1;
  stream_ref stream_{};
  std::thread::id thread_{};
  bool recorded_ = false;
};

}  // namespace dyng::detail
