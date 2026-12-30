# ADR 0131: Parts, and the checks of code on several GPUs

- **Status:** Accepted (2026-12-27, by the author's merge of pull request #32, `f002e74`; GOVERNANCE.md,
  approvals log). Item 8 makes a new step of the local GPU gate a condition of a 0.5 release, and
  gates are the author's decision (GOVERNANCE.md, "Delegation of technical ADRs"). The other items are
  technical.
- **Date:** 2026-12-23
- **Deciders:** S M Shovan (item 8); the rest prepared by the AI assistant
- **Builds on:** ADR 0016 (CUDA execution resources), ADR 0022 (the conformance kit), ADR 0062 (the
  steps that a certificate needs), ADR 0122 item 9 (which regions of ADR 0024 are read)
- **Number:** 0131, because the numbers before it are planned for work on other branches.

## Context

Multi-GPU support is the main item of 0.5. Code on several GPUs fails in ways that the tests of
today cannot see: a value that nobody sent and that happens to be right, an entry that comes after
its reader looked, a read of memory that lies on another card. The checks for this have to exist
before the first engine does, and they have to run where dynG is developed: hosted CI has no GPU, and
many machines have one.

Four facts shape the decision. They were measured on two RTX A5000 cards joined by NVLink, with
driver 590.48.01 and CUDA 13.1.

- Kernels that wait for each other must all be resident, or the one that is missing never starts.
- The library allocates from memory pools (`cudaMallocAsync`). `cudaDeviceEnablePeerAccess` does not
  open such a pool to another card; `cudaMemPoolSetAccess` does, without the other call. A pool that
  was not opened stays closed while another pool of the same card is open: a kernel on the other card
  that reads it ends with `cudaErrorIllegalAddress`.
- Kernels of one process on one card share an address space. Between them no pool is closed.
- An illegal memory access of a kernel can set `clock64()` back to about 0 for the kernels of all
  processes on the card whose kernel made the access. That was seen in 4 of 6 runs. The other
  processes are not disturbed otherwise.

## Decision

1. **A part** is what one GPU does in a run on several GPUs: it owns a piece of the data, runs its own
   kernels, and learns what other parts know only through arrays that say so. A `part_group` has one
   to eight parts, each placed on a device, and several may share one card
   (`cpp/src/framework/parts.hpp`). So a machine with one card runs the code of eight. That is right
   for results and for what is counted, and it says nothing about time.
2. **Blocks per part.** A cooperative kernel of a part has as many blocks of 1,024 threads as its card
   has multiprocessors, divided by the parts on *that* card. With 64 multiprocessors, eight parts on
   one card get 8 blocks each, and eight parts on two cards get 16. A card with more parts than
   multiprocessors is refused, as are cards without cooperative launch or memory pools and pairs of
   cards without peer access, before anything is allocated.
3. **Private and shared memory.** What a part allocates for itself comes from a *private* pool that no
   other card can reach. An array that other parts may read (`peers_read`) or write (`peers_write`)
   comes from a *shared* pool that is open to the cards of the group. So the hardware guards one
   thing: `own` memory against parts on another card. It does not guard it against parts on the same
   card, and it does not tell `peers_read` from `peers_write`, because the shared pool is open for
   loads and for stores. **A pool keeps what is freed, and none uses the memory of another.** A card
   holds the sum of the peaks of its pools, not the peak of their sum: `held_bytes()` tells how much,
   and `trim_memory()` gives back what is unused. An allocation that the card has no memory for does
   that once by itself before it throws `out_of_memory_error`. Making or ending an array that others
   may use waits for kernels, so an engine does it when its graph is built or grows and not in an
   update; scratch is `own` or comes from `res(part)`, which wait for nothing.
4. **A view for every access to another part.** A kernel reaches the array of another part through
   `remote_view`, and its own copies of values that others own through `ghost_view`
   (`part_access.cuh`). The checked form tests the declaration, the range and the poison, and reports
   the array, the reader, the owner and the index. The unchecked form is the plain load or store and
   compiles to the same instructions. **`checked` is a template parameter of the engine and no build
   option.** An option would be off in some preset, and the check that a test asks for would then
   check nothing there without a word. The parity build of a release is such a preset.
5. **Poison.** On request every allocation of a group is filled, once with a pattern that the checked
   views know, once with zeros. A result that differs between the two depends on memory that nobody
   wrote. The fill is queued on the stream of the allocation before the pointer is returned, so it
   comes before all later work on that stream; an array that other parts may use is returned only when
   it is done. Two limits follow:
   - The pattern (every byte 0xA5) is tested in entries of 4 bytes and more only, and there it is a
     reserved value: a checked run reports an entry that holds it, also if an engine stored it.
   - New memory is filled, and nothing else. The workspaces that a part keeps from one update to the
     next (ADR 0015) hold the values of the update before. `poison_scratch()` lets go of them, and C14
     calls it before every batch. An array that an engine keeps gets the poison back from the engine,
     wherever a value is no longer valid.
6. **What each check finds.** None finds everything, so all of them run:

   | Error | Checked view | Poison | A second card | Result against one device |
   |---|---|---|---|---|
   | a view of an array that is closed to other parts | yes | - | if the two parts lie on different cards | only if the value is wrong |
   | a load through a view of a `peers_write` array, or a store through one of a `peers_read` array | yes | - | no | only if the value is wrong |
   | an index outside an array, through a view | yes | - | - | only if the value is wrong |
   | a value that nobody sent | with the poison pattern, in entries of 4 bytes and more | yes, in new memory (item 5) | - | only if it matters |
   | a raw pointer into the private memory of another part | no | only until the owner writes it | **yes, if the two parts lie on different cards; otherwise nothing does** | on one card the value is right |
   | a raw access to a shared array against its declaration | no | only until the owner writes it | no: the shared pool is open for both | only if the value is wrong |
   | a copy that was right once and missed a later change | no: it holds a real value | no | no | yes |
   | an error in the order of an exchange | no | by luck | by luck | by luck; item 7 |

   In particular, **between two parts on one card a raw pointer into private memory is not found.**
   That holds in a run on two cards as well, for the parts that share one. The tests therefore place
   four parts as 0, 1, 0, 1 and as 0, 0, 1, 1: any two of them lie apart in one of the placements. Of
   eight parts, which only alternate, two whose numbers differ by an even number never do.
7. **Three conformance checks** (`docs/developer/conformance.md`). C13: 1, 2, 4 and 8 parts give the
   result of one device and of the oracle, after `compute()` and after every batch. C14: the same runs
   with checked kernels and both poisons refuse no access and give the same result: the same values,
   or, for an algorithm that promises only a tolerance (`determinism::tolerance`), results within it,
   because two runs of such an algorithm may differ without an error. C15: an engine with
   one planted error in its exchange fails C13 or C14, and the same build without an error passes.
   An error in the order must fail every time and not by luck, so the engine of C15 waits at named
   points. **The control waits at the same points:** it and a build with an error differ in one macro,
   and a failure comes from the error, not from the delay. No registered algorithm runs on parts yet.
   The checks run on a small BFS over a split graph that exists only in the tests, and on fakes on the
   host that show that each check can fail.
8. **The step `two-gpu` of `ci/gpu_local.sh`.** `ci/two_gpu.sh` runs the tests of the parts with two
   cards visible and fails if one of them skips. On a machine without a second card that is free and
   has peer access the step is recorded as skipped, never as passed. **A certificate of 0.5 and later
   needs it passed** (`parity/certify.py`, `GPU_LOCAL_STEPS`): 0.5 is the first series that is to run
   on several GPUs, and by item 6 one kind of error shows only there. Certificates of 0.4 do not
   change.
9. **Waiting for another part.** The word that a part waits for is read with `load_now()` and written
   with `store_now()`: the compiler may take a plain load out of the loop. Every such loop has a limit,
   so a part that is missing is an error on all others and no hang. The limit must not be
   `clock64() - start`: after a reset of the clock (Context) the difference is negative for minutes. A
   limit adds up the forward steps of the clock (`cycle_count` in
   `cpp/tests/support/cycle_count.hpp`).
10. **Nothing of this is public, and no engine uses it.** A `part_group` creates one stream per part.
    It is the one place in the library that creates streams, and no public call reaches it, so the
    promise in `dyng/core/resources.hpp` that dynG creates none still holds.

## Consequences

- The kernels, the results and the defaults of all algorithms stay as they are. The library has one
  more source file.
- A release of the 0.5 series can be certified only on a machine with two cards that reach each
  other. Development needs no second card: with one visible, the tests with parts on two cards skip,
  and the pull request says so.
- The gate now uses a second card for a few minutes. The step takes the shared lock like every other
  heavy step, so it does not overlap a timing run.
- **The step can disturb other programs on the test GPU.** `parts.private_memory_faults` makes an
  illegal access there on purpose, which can reset the clock for all kernels on that card (Context).
  The shared lock does not prevent it, because others may hold it too. A kernel that waits by
  `clock64() - start` may then wait for minutes. In this repository none is left.
- The test that reads private memory on another card ends its own process on purpose
  (`parts.private_memory_faults`). It runs alone in a CTest run, because of item 9, and is not in the
  list of executables for memcheck, which would report the access.
- C14 cannot see whether an engine starts its checked kernels when it is asked to. An engine shows
  that with one planted undeclared read (C15).
- An engine that joins C13 brings its own planted errors. The rules for the delays are in
  `docs/developer/conformance.md`.

## Alternatives

- *A build option for the checks* (item 4): it can be off without anyone noticing.
- *Only the second card, without checked views.* It finds a wrong access exactly, but it ends the
  process without the name of the array, and it finds no value that was never sent.
- *Only one card, with checked views and poison.* A raw pointer would never be found.
- *Both cards visible for all GPU tests.* The other tests need one card. This would occupy the second
  one for hours, and it would hide which tests really need it.
- *The broken exchanges as mutations of `parity/mutate.py`.* That tool rebuilds the library for every
  recorded bug and replays golden data of the originals. These errors lie in test code and have no
  golden data, so they are CTests, as `row_access.mutation.*` are.
