# Backends and resources

## One handle, chosen at run time

Every public call takes a `dyng::resources` first. It names the **backend** (`sequential`,
`openmp`, `cuda`), and for CUDA the device and the stream, and it carries the memory resource,
the copy policy and an optional profiler. The backend is a run-time choice: one build of the
library contains every backend it was compiled with, and the program picks per call. Inside the
library a single dispatch maps the choice to a compile-time backend tag once per call, so the
hot loops have no run-time branching.

The design follows RAPIDS' `raft::resources` and keeps the rule that makes it safe to embed:
**no global state**. The library never creates streams on its own, never sets environment
variables and never changes the global OpenMP thread count; two `resources` objects are
independent.

## The sequential backend is the reference

Every algorithm must have a sequential backend. It is the oracle of the tests (in the sense of
Ginkgo's reference executor): the conformance tests compare every other backend with it, and a
contributor without a GPU can develop and test a whole algorithm on it. OpenMP and CUDA are
optimizations of the same algorithm and must give the same deterministic results; each
algorithm declares its **determinism level** (for `sssp`: bit-exact on every backend).

## Copies share settings

`resources` is cheap to copy, and copies share one handle: `attach_profiler`,
`set_memory_resource` and `set_copy_policy` on any copy apply to all. This lets you pass it by
value everywhere. Settings are made during setup; for independent settings (for example two
profilers), create two `resources`.

## Memory and copies

The memory resource follows the shape of CUDA's `cuda::mr` (a non-owning
`memory_resource_ref`), so an RMM pool or a custom allocator can be plugged in without
dependencies in the public headers. The **copy policy** decides what happens when an input sits
in the wrong memory space: copy silently, copy and warn (the default inside timed benchmark
runs, so a hidden copy cannot distort a measurement), or throw.

## Synchronous and asynchronous calls

Host backends complete every call before returning. The CUDA backend orders work on the
`resources`' stream (`stream_ref`; by default the per-thread default stream); each function's
reference entry says whether it is synchronous or stream-ordered, and which calls synchronize
(for example the upload of the updated graph in `sssp::update()`). Device memory comes from the
`resources`' memory resource, by default the stream-ordered `cuda_async_memory_resource`; the
scratch memory of the algorithms belongs to the `resources` handle and is reused across calls
(ADR 0015, ADR 0016). `resources::warm_up()` pays the one-time costs (context creation, kernel
loading) before a timed region.

A graph and its results may be used through handles on different streams of the same device,
one call after another, when the caller orders the calls (an event or a synchronization between
a call on one stream and the next call on another; containers and results are not thread-safe).
Memory that a call replaces, such as the device copy of the graph's previous version or a
result's arrays outgrown by new vertices, is released in the order of that call's stream, after
the work the call queued there, whichever stream it was allocated on (ADR 0016, ADR 0120).

## Host threads

A `resources` handle may be used from any host thread. With the default stream every thread has a
stream of its own on each device, so work of different threads is not ordered unless the caller
orders it, as above.

What a thread may rely on:

- **A synchronous call has finished when it returns, and also when it throws.** Nothing that the
  call put on the device is under way then, on the stream of the caller or on that of the
  container.
- **A thread that used dynG may end at any time.** When it ends it waits for the work on its default
  stream, on every device that it used through dynG: work of asynchronous functions such as `copy()`
  and `buffer`, and the program's own work on that stream. It does not wait for streams that the
  program created. The wait matters: with some NVIDIA drivers (590 is one) a thread that ends with
  work under way on its default stream, and that has used a CUDA memory pool there, never ends, and
  `join()` waits for ever.
- **Pools of threads need nothing special**, and neither do Python's `threading`,
  `concurrent.futures` and `asyncio.to_thread`.

Three limits: after an error that makes the device unusable (an illegal address in a kernel of the
program) only `cudaDeviceReset()` helps; the first thread of the process does not wait at its end,
which is the end of the process; and a child of `fork()` cannot use CUDA at all. In dynG 0.4.0 and
earlier a thread does not wait by itself: call `resources::synchronize()` as the last thing in every
thread or task that used the device (ADR 0133).
