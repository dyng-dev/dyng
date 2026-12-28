// SPDX-FileCopyrightText: 2026 The dynG Authors
// SPDX-License-Identifier: Apache-2.0
/**
 * @file cuda_runtime.cpp
 * @brief Host-side helpers of the CUDA backend (device queries, device guard, synchronization,
 *        warm-up, copies). The body is compiled only with DYNG_HAS_CUDA.
 */
#include "core/cuda_runtime.hpp"

#include "core/budget_counters.hpp"

#include <dyng/config.hpp>
#include <dyng/core/error.hpp>

#if DYNG_HAS_CUDA

#include "core/kernel_groups.hpp"
#include "util/cuda_check.hpp"
#include "util/kernel_registry.hpp"

#include <dyng/core/logging.hpp>

#include <cuda_runtime_api.h>

#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>

// NOLINTBEGIN(bugprone-reserved-identifier, readability-identifier-naming): names of the C library
// and the compiler. glibc's registration of a function that runs when the calling thread ends
// (since 2.18; what a C++ thread_local object with a destructor uses, if libstdc++ knows it), and
// the handle that names this library in it.
extern "C" {
int __cxa_thread_atexit_impl(void (*function)(void*), void* object, void* library)
    __attribute__((weak));
extern void* __dso_handle __attribute__((visibility("hidden")));
}
// NOLINTEND(bugprone-reserved-identifier, readability-identifier-naming)

namespace dyng::detail {

namespace {

cudaStream_t native(stream_ref stream) noexcept {
  return static_cast<cudaStream_t>(stream.get());
}

int device_attribute(cudaDeviceAttr attribute, int device) {
  int value = 0;
  DYNG_CUDA_TRY(cudaDeviceGetAttribute(&value, attribute, device));
  return value;
}

/// The remedy for cudaErrorInitializationError, which a forked child of a CUDA process gets.
constexpr const char* fork_hint =
    "; CUDA cannot be initialized in a process forked after its parent initialized CUDA: start "
    "worker processes with the 'spawn' or 'forkserver' method (Python: "
    "multiprocessing.get_context('spawn')), or use CUDA in the parent only after the fork";

/// What a kernel without code for the current device means, with the device's compute capability.
std::string no_kernel_image_hint() {
  int device = -1;
  int major = 0;
  int minor = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
    (void)cudaGetLastError();
    return "; this build of dynG has no code for the current device";
  }
  return concat_message("; this build of dynG has no code for device ", device,
                        " (compute capability ", major, ".", minor,
                        "): dynG's release builds need compute capability 7.5 or newer");
}

/// The CUDA error message, with a remedy for the errors that have a known common cause.
std::string cuda_error_message(cudaError_t status, const char* call, const char* file, int line) {
  std::string message = concat_message("dyng: CUDA error ", cudaGetErrorName(status), " (",
                                       static_cast<int>(status), "): ", cudaGetErrorString(status),
                                       " in ", call, " (", source_basename(file), ":", line, ")");
  if (status == cudaErrorInitializationError) {
    message += fork_hint;
  } else if (status == cudaErrorNoKernelImageForDevice) {
    message += no_kernel_image_hint();
  }
  return message;
}

// ----------------------------------------------------------------------------------------------
// The end of a host thread (ADR 0133)
//
// With driver 590 a host thread never ends if it has taken memory from a CUDA pool on its
// per-thread default stream, or returned some, and work is under way on that stream when it ends:
// the driver's clean-up of the thread waits for ever, and so does every join() of it. So a thread
// that used a device through dynG waits for its stream on that device before the driver cleans up.
//
// A thread_local object with a destructor would do the same, but not everywhere: a libstdc++ that
// was built without __cxa_thread_atexit_impl runs such destructors after the driver's clean-up,
// and in a library that dlclose() has unmapped. glibc's own function runs before the clean-up,
// keeps the library mapped until the thread has ended, and can be used again while it runs, for an
// object of the thread that is destroyed later and uses dynG once more.
// ----------------------------------------------------------------------------------------------

/// The devices the calling thread has used: bit d for device d, the last bit for all from 63 on.
/// It has no destructor, so it is valid as long as the thread runs.
thread_local std::uint64_t thread_devices = 0;

/// The context in which the calling thread first used a device without a primary context: one that
/// the program made with the driver's interface. nullptr for almost every thread.
thread_local void* thread_context = nullptr;

constexpr std::uint64_t device_bit(int device) noexcept {
  return std::uint64_t{1} << std::min(device, 63);
}

/// Whether the calling thread is the first one of its process. Nothing waits at its end, which is
/// the end of the process, where CUDA must not be called any more. The thread that called fork()
/// is the first one of the child, and a child cannot use CUDA if its parent had used it before.
bool is_first_thread() noexcept {
  return static_cast<pid_t>(::syscall(SYS_gettid)) == ::getpid();
}

/// A function of the driver, or nullptr if the runtime does not find it. The runtime can neither ask
/// for a context nor wait without making one.
void* driver_function(const char* name) noexcept {
  void* function = nullptr;
  cudaDriverEntryPointQueryResult found = cudaDriverEntryPointSymbolNotFound;
#if CUDART_VERSION >= 12050
  const cudaError_t status =
      cudaGetDriverEntryPointByVersion(name, &function, 12000, cudaEnableDefault, &found);
#else
  const cudaError_t status = cudaGetDriverEntryPoint(name, &function, cudaEnableDefault, &found);
#endif
  return status == cudaSuccess && found == cudaDriverEntryPointSuccess ? function : nullptr;
}

/// Whether a device has its primary context (true if nobody can say). A wait on a device without
/// one, after cudaDeviceReset(), would create it again.
bool has_context(int device) noexcept {
  using context_state = int (*)(int device, unsigned int* flags, int* active);
  static const auto query =
      reinterpret_cast<context_state>(driver_function("cuDevicePrimaryCtxGetState"));
  unsigned int flags = 0;
  int active = 1;
  return query == nullptr || query(device, &flags, &active) != 0 || active != 0;
}

/// The context that is current in the calling thread, or nullptr. It is not nullptr after a
/// cudaDeviceReset(), and no call that succeeds tells such a context from a living one.
void* current_context() noexcept {
  using get_current = int (*)(void** context);
  static const auto query = reinterpret_cast<get_current>(driver_function("cuCtxGetCurrent"));
  void* context = nullptr;
  return query != nullptr && query(&context) == 0 ? context : nullptr;
}

/// Waits for the per-thread default stream of the context that is current, and makes none.
void wait_in_current_context() noexcept {
  using synchronize = int (*)(cudaStream_t stream);
  static const auto wait = reinterpret_cast<synchronize>(driver_function("cuStreamSynchronize"));
  if (wait != nullptr) {
    (void)wait(cudaStreamPerThread);
  }
}

/// Runs when a thread ends that used a device: waits for its per-thread default stream on every
/// device it used. Errors are ignored: nobody is left who could act on them. The wait is not one
/// of a call, so it does not count as a host synchronization (invariant I9).
void wait_at_thread_end(void* /*object*/) noexcept {
  const std::uint64_t used = std::exchange(thread_devices, 0);
  void* const context = std::exchange(thread_context, nullptr);
  int count = 0;
  int before = -1;
  if (is_first_thread() || cudaGetDeviceCount(&count) != cudaSuccess ||
      cudaGetDevice(&before) != cudaSuccess) {
    return;
  }
  // The current device first: a context of the program is current only until another device is.
  if ((used & device_bit(before)) != 0) {
    if (has_context(before)) {
      (void)cudaStreamSynchronize(cudaStreamPerThread);
    } else if (context != nullptr && context == current_context()) {
      wait_in_current_context();
    }
  }
  int current = before;
  for (int device = 0; device < count; ++device) {
    if (device == before || (used & device_bit(device)) == 0 || !has_context(device) ||
        cudaSetDevice(device) != cudaSuccess) {
      continue;
    }
    current = device;
    (void)cudaStreamSynchronize(cudaStreamPerThread);
  }
  if (current != before && has_context(before)) {
    (void)cudaSetDevice(before);  // for objects of the thread that are destroyed later
  }
}

/// Makes the end of the calling thread wait for its work on `device`. Called before work is put
/// on a stream of the device: one test of a thread_local word after the first time.
void guard_thread_end(int device) noexcept {
  const std::uint64_t bit = device_bit(device);
  if ((thread_devices & bit) != 0) {
    return;
  }
  if (thread_devices == 0 && !is_first_thread() && __cxa_thread_atexit_impl != nullptr) {
    (void)__cxa_thread_atexit_impl(&wait_at_thread_end, nullptr, &__dso_handle);
  }
  if (!has_context(device)) {
    thread_context = current_context();
  }
  thread_devices |= bit;
}

}  // namespace

void throw_no_cuda_device() {
  int count = 0;
  const cudaError_t status = cudaGetDeviceCount(&count);
  (void)cudaGetLastError();
  if (status == cudaErrorInitializationError) {
    throw not_supported_error(concat_message(
        "dyng: the cuda backend is built but the CUDA runtime cannot be initialized in this "
        "process (cudaErrorInitializationError)",
        fork_hint));
  }
  throw not_supported_error(concat_message(
      "dyng: the cuda backend is built but no CUDA device is visible (check the driver and "
      "CUDA_VISIBLE_DEVICES; ",
      cudaGetErrorName(status), ")"));
}

void throw_cuda_error(cudaError_t status, const char* call, const char* file, int line) {
  // Reset the runtime's last error, so the next DYNG_CHECK_KERNEL does not report this one again
  // (a sticky error, which corrupts the context, stays: every later call reports it).
  (void)cudaGetLastError();
  std::string message = cuda_error_message(status, call, file, line);
  if (status == cudaErrorMemoryAllocation) {
    throw out_of_memory_error(message);
  }
  throw cuda_error(message, static_cast<int>(status));
}

void log_cuda_error(cudaError_t status, const char* call, const char* file, int line) noexcept {
  (void)cudaGetLastError();
  if (status == cudaErrorCudartUnloading) {
    return;  // process teardown: the runtime already released everything
  }
  try {
    log_message(log_level::error,
                concat_message("dyng: CUDA error ", cudaGetErrorName(status), " (",
                               static_cast<int>(status), "): ", cudaGetErrorString(status), " in ",
                               call, " (", source_basename(file), ":", line, ")"));
  } catch (...) {
    // A sink that throws, or no memory for the message: nothing more can be done on this path.
  }
}

int cuda_device_count() noexcept {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess) {
    (void)cudaGetLastError();  // no driver or no device: not an error of later calls
    return 0;
  }
  return count;
}

cuda_device_properties query_cuda_device(int device) {
  const int count = cuda_device_count();
  if (count == 0) {
    throw_no_cuda_device();
  }
  DYNG_EXPECTS(device >= 0 && device < count, "CUDA device ", device, " does not exist; ", count,
               " device(s) visible");
  cudaDeviceProp prop{};
  DYNG_CUDA_TRY(cudaGetDeviceProperties(&prop, device));
  cuda_device_properties out;
  out.ordinal = device;
  out.name = prop.name;
  out.major = prop.major;
  out.minor = prop.minor;
  out.multiprocessor_count = prop.multiProcessorCount;
  out.max_threads_per_multiprocessor = prop.maxThreadsPerMultiProcessor;
  out.max_threads_per_block = prop.maxThreadsPerBlock;
  out.max_shared_memory_per_block_optin = static_cast<int>(prop.sharedMemPerBlockOptin);
  out.total_global_memory = prop.totalGlobalMem;
  out.cooperative_launch = device_attribute(cudaDevAttrCooperativeLaunch, device) != 0;
  out.memory_pools = device_attribute(cudaDevAttrMemoryPoolsSupported, device) != 0;
  return out;
}

scoped_device::scoped_device(int device) {
  DYNG_CUDA_TRY(cudaGetDevice(&previous_));
  if (previous_ != device) {
    DYNG_CUDA_TRY(cudaSetDevice(device));
  } else {
    previous_ = -1;  // nothing to restore
  }
  guard_thread_end(device);
}

scoped_device::~scoped_device() {
  if (previous_ >= 0) {
    DYNG_CUDA_TRY_NO_THROW(cudaSetDevice(previous_));
  }
}

void cuda_synchronize(int device, stream_ref stream) {
  note_host_sync();  // invariant I9 (counts only with DYNG_DEBUG_BUDGETS)
  if (device < 0) {
    DYNG_CUDA_TRY(cudaStreamSynchronize(native(stream)));
    return;
  }
  const scoped_device guard(device);
  DYNG_CUDA_TRY(cudaStreamSynchronize(native(stream)));
}

namespace {

/// The body of both warm-ups: `all` loads every group, otherwise `groups`.
std::size_t warm_up(int device, stream_ref stream, memory_resource_ref memory, bool all,
                    std::initializer_list<std::string_view> groups) {
  const scoped_device guard(device);
  // The primary context (cudaSetDevice creates it since CUDA 12; cudaFree(nullptr) is the
  // traditional way to force it on every version).
  DYNG_CUDA_TRY(cudaFree(nullptr));
  if (all) {
    kernel_groups::load_all();
  } else {
    kernel_groups::load(groups);
  }
  // cudaFuncGetAttributes loads a kernel's module under lazy loading. The kernels of a group that
  // is not loaded are not registered with the runtime yet: they are skipped.
  std::size_t loaded = 0;
  for (const kernel_entry& kernel : registered_kernels()) {
    if (kernel.group != nullptr) {
      const kernel_group* group = kernel_groups::find(kernel.group);
      if (group != nullptr && !group->loaded()) {
        continue;
      }
    }
    cudaFuncAttributes attributes{};
    const cudaError_t status = cudaFuncGetAttributes(&attributes, kernel.function);
    if (status != cudaSuccess) {
      throw_cuda_error(status, kernel.name, __FILE__, __LINE__);
    }
    ++loaded;
  }
  // Prime the memory resource (a pool reserves its first block) and the stream (the per-thread
  // default stream is created on first use).
  void* probe = memory.allocate(stream, 256, 256);
  memory.deallocate(stream, probe, 256, 256);
  DYNG_CUDA_TRY(cudaStreamSynchronize(native(stream)));
  return loaded;
}

}  // namespace

std::size_t cuda_warm_up(int device, stream_ref stream, memory_resource_ref memory) {
  return warm_up(device, stream, memory, true, {});
}

std::size_t cuda_warm_up_groups(int device, stream_ref stream, memory_resource_ref memory,
                                std::initializer_list<std::string_view> groups) {
  return warm_up(device, stream, memory, false, groups);
}

void cuda_copy_bytes(void* dst, const void* src, std::size_t bytes, stream_ref stream, int device) {
  if (device < 0) {
    DYNG_CUDA_TRY(cudaGetDevice(&device));
  }
  const scoped_device guard(device);
  DYNG_CUDA_TRY(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, native(stream)));
}

cuda_event_timer::cuda_event_timer(int device, stream_ref stream)
    : device_(device), stream_(stream) {
  const scoped_device guard(device);
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  DYNG_CUDA_TRY(cudaEventCreate(&start));
  start_ = start;
  DYNG_CUDA_TRY(cudaEventCreate(&stop));
  stop_ = stop;
  DYNG_CUDA_TRY(cudaEventRecord(start, native(stream)));
}

cuda_event_timer::~cuda_event_timer() {
  if (start_ != nullptr) {
    DYNG_CUDA_TRY_NO_THROW(cudaEventDestroy(static_cast<cudaEvent_t>(start_)));
  }
  if (stop_ != nullptr) {
    DYNG_CUDA_TRY_NO_THROW(cudaEventDestroy(static_cast<cudaEvent_t>(stop_)));
  }
}

double cuda_event_timer::stop() {
  const scoped_device guard(device_);
  const auto start = static_cast<cudaEvent_t>(start_);
  const auto stop = static_cast<cudaEvent_t>(stop_);
  DYNG_CUDA_TRY(cudaEventRecord(stop, native(stream_)));
  DYNG_CUDA_TRY(cudaEventSynchronize(stop));
  float ms = 0.0F;
  DYNG_CUDA_TRY(cudaEventElapsedTime(&ms, start, stop));
  return static_cast<double>(ms);
}

cuda_stream_fence::~cuda_stream_fence() {
  if (event_ != nullptr) {
    DYNG_CUDA_TRY_NO_THROW(cudaEventDestroy(static_cast<cudaEvent_t>(event_)));
  }
}

void cuda_stream_fence::record(int device, stream_ref stream) {
  const scoped_device guard(device);
  if (event_ == nullptr || device_ != device) {
    if (event_ != nullptr) {
      DYNG_CUDA_TRY_NO_THROW(cudaEventDestroy(static_cast<cudaEvent_t>(event_)));
      event_ = nullptr;
    }
    recorded_ = false;
    cudaEvent_t event = nullptr;
    DYNG_CUDA_TRY(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    event_ = event;
    device_ = device;
  }
  recorded_ = false;
  DYNG_CUDA_TRY(cudaEventRecord(static_cast<cudaEvent_t>(event_), native(stream)));
  stream_ = stream;
  thread_ = std::this_thread::get_id();
  recorded_ = true;
}

void cuda_stream_fence::wait(int device, stream_ref stream) const {
  if (!recorded_ || (stream == stream_ &&
                     (!stream.is_per_thread_default() || thread_ == std::this_thread::get_id()))) {
    return;
  }
  const scoped_device guard(device);
  DYNG_CUDA_TRY(cudaStreamWaitEvent(native(stream), static_cast<cudaEvent_t>(event_), 0));
}

void cuda_stream_fence::synchronize() const noexcept {
  if (recorded_) {
    DYNG_CUDA_TRY_NO_THROW(cudaEventSynchronize(static_cast<cudaEvent_t>(event_)));
  }
}

}  // namespace dyng::detail

#else  // !DYNG_HAS_CUDA

namespace dyng::detail {

namespace {

[[noreturn]] void cuda_not_built() {
  throw not_supported_error(
      "dyng: the cuda backend is not built (configure with "
      "DYNG_ENABLE_CUDA=ON)");
}

}  // namespace

int cuda_device_count() noexcept {
  return 0;
}

void throw_no_cuda_device() {
  cuda_not_built();
}

cuda_device_properties query_cuda_device(int /*device*/) {
  cuda_not_built();
}

scoped_device::scoped_device(int /*device*/) {
  cuda_not_built();
}

scoped_device::~scoped_device() = default;

void cuda_synchronize(int /*device*/, stream_ref /*stream*/) {}

std::size_t cuda_warm_up(int /*device*/, stream_ref /*stream*/, memory_resource_ref /*memory*/) {
  cuda_not_built();
}

std::size_t cuda_warm_up_groups(int /*device*/, stream_ref /*stream*/,
                                memory_resource_ref /*memory*/,
                                std::initializer_list<std::string_view> /*groups*/) {
  cuda_not_built();
}

void cuda_copy_bytes(void* /*dst*/, const void* /*src*/, std::size_t /*bytes*/,
                     stream_ref /*stream*/, int /*device*/) {
  cuda_not_built();
}

cuda_event_timer::cuda_event_timer(int /*device*/, stream_ref /*stream*/) {
  cuda_not_built();
}

cuda_event_timer::~cuda_event_timer() = default;

double cuda_event_timer::stop() {
  cuda_not_built();
}

cuda_stream_fence::~cuda_stream_fence() = default;

void cuda_stream_fence::record(int /*device*/, stream_ref /*stream*/) {
  cuda_not_built();
}

void cuda_stream_fence::wait(int /*device*/, stream_ref /*stream*/) const {}

void cuda_stream_fence::synchronize() const noexcept {}

}  // namespace dyng::detail

#endif  // DYNG_HAS_CUDA
