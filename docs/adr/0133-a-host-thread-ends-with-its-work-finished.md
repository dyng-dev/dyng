# ADR 0133: A host thread ends with its work finished

- **Status:** Accepted under delegation (2026-12-27; GOVERNANCE.md, "Delegation of technical
  ADRs"), technical scope only. A correctness fix of released code. It changes no public signature,
  no documented guarantee, no gate, protocol or parity rule; it makes calls keep a guarantee
  (`@sync`) that their documentation gives already.
- **Date:** 2026-12-27
- **Deciders:** the AI assistant, on the author's behalf
- **Builds on:** ADR 0016 (CUDA execution resources; item 10, the default stream is per thread),
  ADR 0120 (memory is released on the stream of the call), ADR 0103 and the slack hypergraph
  storage of 0.4, ADR 0024 (dynG against dynG), ADR 0131 (parts)

## Context

**The hang.** A program that made a host thread for every batch stopped now and then in `join()`.
The thread was in the driver's own clean-up, which runs when a thread ends, and waited there for
ever. Without dynG the same happens in a few lines of CUDA. With driver 590.48.01, the only one we
could test, a host thread never ends when both of these hold:

1. at any time before, it took memory from a CUDA memory pool on its per-thread default stream
   (`cudaStreamPerThread`), or returned some there; and
2. anything is under way on that stream when it ends: a copy, a memset, a kernel, a wait for an
   event, also work that has nothing to do with that memory.

After that no new thread of the process can use CUDA. Memory from `cudaMalloc`, streams that the
program created and the legacy stream are not affected, and neither is the first thread of the
process. A thread that had put a host function on the stream before (`cudaLaunchHostFunc()`) ended
in all our runs; we do not know why, and nothing here relies on it. A wait for the stream before the
driver's clean-up prevents the hang.

dynG's defaults are exactly this case: `resources::cuda()` uses the per-thread default stream, and
its default memory resource is a pool. Whether a program sees it depends on who is faster, the
device or the thread. On an idle device small copies are always faster; next to other work on the
device, or with large copies, the thread is.

**What the released 0.4.0 does.** Measured with its wheels on a busy device, one short thread per
call: `hypergraph::apply()` on `slack_csr` storage without a line graph hung, and so did
`label_propagation::compute()` when it stops or throws after its first iteration, and
`hyper_sssp::update()` with the operators engine when it throws at its work budget. The other calls
we tried did not. Pools of threads hung when they were shut down, or when the interpreter ended.

**The calls behind it.** All of these are documented `@sync`: the call returns when its work is
done. We read every public call for work that nothing waits for, and then ran each of them behind a
kernel that spins ("Tests" below). "Seen" says whether the stream was still busy when the call
returned.

| Call | What nothing waited for | Seen |
|---|---|---|
| `hypergraph::apply()`, `slack_csr` | the ids and weights of the inserted hyperedges; with a line graph the arrays of a rebuild | yes; with a line graph now and then |
| `graph::reserve()` with slotted or slack rows | the larger arrays | yes |
| `label_propagation::compute()` that ends after an odd number of iterations | the copy of the labels into place | yes |
| `label_propagation::result::reserve()` | the fills of the workspace | yes |
| any of these and most others when an exception leaves them | whatever came before the exception | yes |
| `hypergraph::apply()`, `escher`, through a handle on another stream than the hypergraph's | the copies on the stream of the call | no |
| `from_hyperedges()` and `clone()` with a line graph on `slack_csr` | the uploads of the line graph's rows | no |
| `graph::with_capacity()` with slotted rows | the fills of the row ends | no |
| `sssp::result::clone()`, the first use of a handle | the fills of the workspace | no |
| `compute()` of `label_propagation` and `hyper_sssp` on nothing (no vertex, no node) | the fills of the state | no |

The last five were finished by accident. With this driver some calls of the runtime wait for the
stream though nothing promises it: we measured `cudaFreeHost()`, `cudaFree()` and a download into
pageable memory, while `cudaHostAlloc()`, `cudaMallocAsync()` and `cudaFreeAsync()` do not wait. A
call that frees page-locked memory on its way out is therefore finished today, and would not be if
that memory came from a pool. They wait on purpose now.

## Decision

1. **A call that is `@sync` waits.** The calls of the table wait for the stream of the caller at
   their end, where they had not. A call that has waited for its last work already does not wait
   again.
2. **An exception waits, too.** `core/drain_on_exception.hpp` is a guard that waits for the stream
   of the handle when an exception leaves its scope, and does nothing otherwise. It is the first
   line of the calls that put work on the device: the graph's and the hypergraph's, `run_update()`
   for graphs and for hypergraphs, `static_enactor::run()`, and the members of the results that
   copy. The commit of a hypergraph also orders the work on the hypergraph's own stream first, so
   that the wait covers both streams when they differ. In a run on several parts (ADR 0131) every
   part has a stream of its own, so there the guard is `drain_parts_on_exception`
   (`framework/parts.hpp`), which waits for all of them. The constructor of a group of parts,
   `trim_memory()` and `reset_reports()` use it, and an engine on parts has to. `make_array()` waits
   itself, for the parts that get a piece. An `own` array waits for nothing, as `buffer` does, also
   when it cannot be made; there the guard of the engine waits.

   A workspace that the exception throws away can go before the guard waits. Its page-locked memory
   then waits for the stream itself before it is freed (ADR 0016 item 3). The per-thread default
   stream is a different one on every device, so this wait went to the wrong stream if the device of
   the handle was not the current one. The workspace pool makes that device current now. Nothing was
   seen to go wrong before, because `cudaFreeHost()` waits too, by accident as said above.
3. **A thread that ends waits, whatever it did.** Items 1 and 2 are not enough. Some functions are
   `@async` by design (`buffer`, `copy()`, `to_space()`, `batch_reader::next()`), and rule 1 of the
   hang is about the past: once a thread has used dynG, the caller's own later work on the
   per-thread default stream hangs it as well. So a thread that made a device current through dynG
   (`detail::scoped_device`, which every path to the device goes through) waits for its per-thread
   default stream when it ends, on every device it used.

**How the thread waits.** dynG registers a plain function with `__cxa_thread_atexit_impl`, the
function of glibc (2.18, from 2013; the wheels need 2.28) that runs something at the end of the
calling thread. This is what a C++ `thread_local` object with a destructor uses, too, but only if
the program's libstdc++ was built to know it. We measured the object as well:

| | the object | the function of glibc |
|---|---|---|
| the usual case | the thread ends | the thread ends |
| a libstdc++ without `__cxa_thread_atexit_impl` (that of the wheels' toolchain, and any that the program loads first) | its destructor runs after the driver's clean-up: hangs, 12 of 12 | the same as above: libstdc++ is not asked |
| that libstdc++, and the library is unloaded (`dlclose()`) while the thread lives | the destructor's code is gone: the program crashes, 24 of 24 | the library stays loaded until the thread has ended |
| an object of the program that is older than the thread's first use of dynG, and uses dynG in its own destructor | the guard is gone by then | the function is registered again and runs again |

The rest of the design follows from what happens at the end of threads and processes:

- **What a thread remembers** is one 64-bit word, a bit for each device it used, and one pointer to a
  context that is almost always null. They have no destructor, so they can be used as long as the
  thread runs. After a thread's first use of a device the cost of a call is one test of the word.
- **The first thread of the process does nothing.** It never hung, its end is the end of the
  process, and CUDA must not be called after `main()`. The same test, `gettid() == getpid()`,
  covers `fork()`: the thread that forked is the first one of the child, and a child cannot use
  CUDA if its parent had used it before.
- **No context is made.** After `cudaDeviceReset()` a wait of the runtime would create the context
  again, so the driver is asked first whether the device has one (`cuDevicePrimaryCtxGetState`). A
  program can also work without this context, in one that it made with the driver's interface. The
  thread notes that when it first uses the device, and at its end it waits through the driver
  (`cuStreamSynchronize`) if the same context is still current.
- **It never throws.** Errors of the wait are ignored, because nobody is left who could act on
  them. The device that was current is current again afterwards, unless that would make a context.
- **It is not a host synchronization of a call** and is not counted as one (invariant I9).
- **The wait is for the default stream, whatever stream the calls used.** `scoped_device` knows the
  device of a call but not its stream, and the program's own later work can be on the default stream.
  The wait creates no stream itself and sets no environment variable, but CUDA makes the default
  stream of a thread when somebody names it first. A thread that used dynG only on streams of the
  program, or of parts, therefore gets one at its end ("Cost").

**What a thread may rely on** is in "Backends and resources" of the documentation. In short: while
the program runs, a thread that used dynG may end with work under way. Two things change for
programs that worked before; they are the first two points of the next section.

## What is not covered

- **Work that waits for something which happens only after the thread has ended**, such as a host
  function on the default stream (`cudaLaunchHostFunc()`) that waits for a flag which another thread
  sets after `join()`. The thread waits for this work now, and so for itself; it does not matter on
  which stream it used dynG. **This is new:** without the wait such a thread ended in all our runs.
- **The static initialization of a library that `dlopen()` loads, if it joins a thread that uses
  dynG for the first time.** `dlopen()` holds a lock of the loader, and glibc's function needs the
  same lock to keep the library loaded, so each waits for the other. **This is new**, too: before,
  such a library was loaded. A C++ `thread_local` object with a destructor in that thread has the
  same effect, without dynG and without CUDA.
- **Threads that are joined after `main()` has returned**, by a static object of the program that is
  older than the first use of CUDA. CUDA has shut down by then and refuses every wait, so the thread
  hangs if work is under way. A static object that was made after the first use of dynG is destroyed
  before that, and its threads end.
- **Detached threads that are ending while `main()` returns.** CUDA shuts down at the same time. With
  the change 24 of 80 runs of a program with eight such threads hung or crashed. So did 29 of 80 runs
  of a program without dynG whose threads wait for their stream themselves, so a wait does not help.
- **A sticky error of the device** (an illegal address, for example). Every later call returns the
  error at once, the wait as well, and the thread hangs as before. `cudaDeviceReset()` in the thread
  helps.
- **Work that the program puts on the stream after dynG has waited**, from the destructor of a
  `thread_local` object that is older than the thread's first use of dynG, and by plain CUDA
  calls. (If it uses dynG there, the thread waits again.)
- **The same object in a program whose libstdc++ was built without `__cxa_thread_atexit_impl`**, as
  the wheels' toolchain has it. Such a libstdc++ destroys the program's `thread_local` objects
  during the driver's clean-up, too late for any wait, also when they use dynG. The tests of
  `CudaThreadEnd` that have no such object pass with it.
- **Work from the destructor of a pthread key** (`pthread_key_create()`), also when it uses dynG
  there. The C library runs these destructors after the functions that are registered with
  `__cxa_thread_atexit_impl`, so no wait follows.
- **A second context of a device.** Where the program makes contexts with the driver's interface, the
  thread waits in the one that is current when it ends, not in one that it left before. If the
  device has no primary context at that time, the thread must also have been in this context when it
  first used the device through dynG.
- **A thread that uses CUDA but never dynG.** That is the program's own.
- **The end of the thread that called `fork()`, in the child.** dynG does nothing there, but the
  driver's clean-up can hang in the child: if work was under way at `fork()`, or, where the parent
  had not used CUDA yet, if the child has used it itself. A child leaves with `_exit()` or `exec()`,
  as usual for a program that uses CUDA.
- **A first thread that ends before the process**, with `pthread_exit()` in `main()`.
- **A C library without `__cxa_thread_atexit_impl`**: items 1 and 2 hold, item 3 does nothing.

## Tests

A kernel that spins for some milliseconds goes in front of every call, and in further runs in front
of each device allocation of the call in turn, because a call may wait early and leave behind what it
queues later (`cpp/tests/support/thread_end.hpp`). The Python test puts fills of a large array in
front. So with the change no result depends on how fast the device is. Three questions are asked: is
the stream empty when the call returns; is it empty when the call throws, with every device
allocation failing in turn; does the thread end. The first two look at the stream itself, because
item 3 hides a missing wait from the third. "Empty" allows for marks that the device passes at once,
such as the event of a workspace that was given back; a mark on another stream tells how long that
takes when the device also works for other processes. A thread that has not ended after two minutes
never will: the program then stops with a failure instead of blocking the suite.

- `CudaThreadEnd` (core): a buffer and a copy, an exception, an allocation that fails, the caller's
  own kernel behind the last call, the free of another thread's memory, an object of the thread that
  uses dynG at its end, a stream of the caller (which is not waited for), many threads at once, a
  forked child.
- `CudaThreadEndDevices`: work under way on two devices, and the device that is current afterwards.
  They need two cards and have the labels of the tests that are run with two.
- `CudaWorkspaceDevices`, with the same labels: an exception throws a workspace away while a copy out
  of its page-locked memory is under way, on the current device and on the other one.
- `CudaThreadEndContext`: a context of the program, and a device that was reset.
- `CudaThreadEndDlopen`: dynG in a library that is closed before or after the end of the thread.
- `GraphThreads`, `HypergraphThreads` and `AlgorithmThreads`: every call of the containers and of
  all algorithms, with their early ends. The lean engine of `cycle_count` runs at each of its bounds,
  2 to 5, and on five ways at the last two of them; `lean_ways()` in the test lists them.
- `PartsOnCards`, `PartsOnTwoCards` and `SplitBfsCasesOnOneCard`: an exception waits for the streams
  of all parts, and a host thread ends while its parts still work.
- `PartsThatFailOnCards` and `PartsThatFailOnTwoCards`: the constructor of a group of parts,
  `trim_memory()` and `reset_reports()` when one of their steps fails. These steps fail only if the CUDA
  runtime reports an error, which a test cannot ask for. So the program of these tests compiles
  `framework/parts.cpp` itself, with calls that a test can let fail.
- `python/tests/test_threads_cuda.py`: `threading.Thread`, a pool that is shut down and one that the
  interpreter ends, in a process of its own with a time limit.

**The same C++ tests with the library from before the change.** Without those of the parts, of the lean
engine of `cycle_count` and of the workspace that is thrown away, which came later, they are 173 cases,
each run in a process of its own; 70 to 73 fail. In one run it was 73: in 20 the thread did not end, in
8 the stream was still busy when the call returned, and in 45 when it threw. Every one of them ended by
its own limit. The other cases are calls that had waited already, or that were finished by accident as
described above, and the two about a stream of the caller and a device that was reset. With the change
all 173 pass.

Seven more runs, with debug and release builds, gave 70, 72, 72, 72, 73, 73 and 73. In all of them
the same 68 cases fail; five can pass with the library from before:

- `AlgorithmThreads.ACallIsFinishedWhenItReturns` for `label_propagation_compute_1_round`,
  `label_propagation_compute_1_round_error` and `hyper_sssp_operators_update_beyond_its_budget`;
- `AlgorithmThreads.AThreadEndsAfterItsCall` for `sssp_from_arrays_of_no_tree`;
- `CudaThreadEnd.InAForkedChildDoesNothing`, which passed in 4 of 27 runs.

We looked for the reason in the first of them only. `label_propagation::compute()` that stops after
one iteration leaves a copy which comes after its last allocation and its last wait, where the tests
cannot put a kernel in front. Whether the copy is still under way when the call returns depends on
the device: in a debug build that ran alone, this case passed in 3 of 12 runs.

The updates of the lean engine of `cycle_count` have the same blind spot: from a bound of 3 on, the
engine waits once more after its last allocation. Without the wait at its end only some microseconds
of work are left, which the look at the stream allows for, so it fails now and then only. There the
count shows the missing wait: each case of `lean_ways()` makes two updates, and the second one reads
the totals before their copy has arrived and finds those of the first. `cycle_count_lean_update`
makes one update and can pass without the wait.

Of the six cases of the Python test five always fail before the change, because the process does not
end within its time limit. The sixth, a pool on `escher` storage that the interpreter ends, failed in
6 of 9 runs. With the change all six pass, also with a module that is built like the wheels.

## Cost

The wait is part of `hypergraph::apply()` on `slack_csr` now, so a small batch takes longer there.
Read with a program that calls it on 100,000 vertices and 200,000 hyperedges of four members
(100,000 with a line graph), half deletions and half insertions, before against after the change:
35 rounds of one process per side in 17 heap layouts, medians on an RTX A5000. A row with several
sizes gives the times after the change.

| Storage, changes in a batch | Until the call returns (us) | Until the stream is empty (us) |
|---|---|---|
| `slack_csr`, 10 | 21.0 -> 23.6 (ratio 1.12) | 22.4 -> 24.5 (1.10) |
| `slack_csr`, 100 | 58.4 -> 60.0 (1.03) | 59.7 -> 60.9 (1.02) |
| `slack_csr`, 1,000 | 397.6 -> 401.4 (1.01) | 399.6 -> 402.8 (1.01) |
| `slack_csr`, 10,000 | 2,814 -> 2,778 (0.99) | 2,818 -> 2,780 (0.99) |
| `slack_csr` with a line graph, 10 to 10,000 | 303 to 4,061 (1.00) | 304 to 4,062 (1.00) |
| `escher`, 10 to 10,000 | 559 to 4,393 (1.00 to 1.01) | 560 to 4,394 (1.00 to 1.01) |
| `escher` with a line graph, 10 to 10,000 | 1,115 to 5,484 (1.00 to 1.01) | 1,116 to 5,485 (1.00 to 1.01) |

In the last row 10 and 100 changes were read with 102 rounds, because the first interval of the ratio
for 10 changes was 5 % wide. The intervals for 10,000 changes on `slack_csr` are wide as well (0.94 to
1.02, and 0.98 to 1.02 with a line graph); a wait of a few microseconds cannot show there.

So the wait costs one to four microseconds in a call, and the first two rows are past the bar of 2 %
for a refactoring. That is the price of the documented promise: a caller who waits after the call,
as the second column does, pays most of it because the stream is asked twice. A thread that makes one
call and ends takes 10 to 45 microseconds longer from its creation to its join (532 -> 549 for a
batch of 100 on `slack_csr`). `copy()` of one element and `buffer` do not change beyond the noise.

These times are from one build of each side. A later build of the change read about 5 % slower for
`escher` without a line graph. That is the place of the code in the library, not the change: with
1,040 unused bytes in front, the same machine code was as fast as the library from before, and the
library from before, moved in the same way, was 4 to 7 % slower. Two builds can differ by this
much there.

A thread that used dynG only on a stream of the program pays more at its end, because CUDA makes its
default stream there: 31 -> 61 microseconds from its last statement to the return of `join()`, against
41 -> 45 for a thread on the default stream (medians of six readings with 300 threads each). The
streams take device memory: 10 MiB for 64 threads that lived at the same time, still in use after
their end, and none before the change. The alternative was to mark a thread only where a call names
the default stream. That would touch every place that makes a device current, a place that is
forgotten would bring the hang back, and the program's own work on the default stream would not be
covered. We chose the simpler rule.

**The cuda update regions of ADR 0024** that run changed code were read before against after the
change with its full protocol: 34 rounds in 17 heap layouts on an RTX A5000, and 102 rounds, which
then count, where the interval of the first reading was wider than 3 %.

| Regions | Ratio of medians |
|---|---|
| sssp on roadNet-PA, roadNet-CA and rgg, three batches each: `sosp_update` | 0.999 to 1.001 |
| the same: `apply` of the graph | 0.964 to 1.010 |
| mosp with four objectives on roadNet-CA: `compute` | 1.000 |
| cycle_count on DD, k = 4: `update` | 1.000 and 1.006 |
| label_propagation on 50k and 500k: `update` | 1.000 |
| hyper_sssp on geology and dblp: `sosp_update` | 0.998 to 1.001 |
| hypergraph on `escher`, syn1m and coauth: `apply` | 0.996 to 1.004, its deletions alone to 1.010 |
| the same: `triad_count.update` | 1.000 to 1.002 |

None is slower than the bar of 2 % allows. The batches have 10,000 changes or more, so a wait of a
few microseconds does not show. No region calls `apply()` on `slack_csr` with a small batch; that
cost is in the first table only. The host backends were not timed: the same functions run there, but
all they gain is the guard for exceptions, which stores the stream of the handle and asks twice how
many exceptions are under way.

Two readings need a word:

- `apply` of sssp's graph is host work with a fast and a slow mode. Inside a mode the ratio is 0.998
  to 1.014. The share of slow rounds differs between the sides in three of the nine readings, in
  both directions: more with the change on rgg local10k (41 against 23 of 102), fewer on roadNet-CA
  safe50k (29 against 51) and local10k (31 against 53).
- `end_to_end` of sssp and mosp reads 0.96 to 0.98. That is no gain of this change. For sssp on
  roadNet-CA and rgg the difference is in the reading of the input files, on the host and before any
  work on the device, and on roadNet-CA it stays with the build when the two sides are exchanged.
  The object files of the readers have the same machine code in both builds, so we take it for an
  effect of their place in the program, as in ADR 0062.

## Consequences

- A new `@sync` call that puts work on the device starts with `drain_on_exception` and ends with a
  wait, unless its last work was waited for already. `AlgorithmThreads` runs the calls of every
  algorithm in the build. A new algorithm adds its own there, and a test fails if one with a cuda
  backend is missing ("Add an algorithm" in the documentation). A new engine of an algorithm adds its
  calls too; no test notices if they are missing.
- Programs on 0.4.0 can call `resources::synchronize()` (Python: `Resources.synchronize()`) as the
  last thing in every thread that used the device, and in every task of a pool.
