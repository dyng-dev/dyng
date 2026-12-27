#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 The dynG Authors
# SPDX-License-Identifier: Apache-2.0
"""Run one GoogleTest executable as several processes side by side: the same tests, sooner.

    python3 ci/split_gtest.py --exe build/dev-cuda/cpp/tests/dyng_x_tests --by test
    python3 ci/split_gtest.py --exe EXE --by suite --filter='-CudaApiErrors.*' \\
        --gtest-arg=--gtest_brief=1 -- compute-sanitizer --tool memcheck --error-exitcode 1

`--by suite` starts one process per test suite, `--by test` one per test; at most `--jobs` run at a
time. What follows `--` is put before the executable. For executables whose tests take many minutes
on one host core and little of the GPU (ci/gpu_local.sh holds the machine's shared lock meanwhile).

`--join REGEX` (with `--by suite`) gives the suites that match no process of their own: their tests
run in the process of the first other suite. For suites of host code under compute-sanitizer, which
reports a process without a CUDA call as an error.

The split must not lose a test: every process gets the exact names of its tests, and the run fails
(exit 1) when a process fails or when the number of tests it reports as run is not the number it
was given; a process that dies reports none. An executable that lists no test fails too, and so does
a list with a line that is not understood, with a name twice or with a name that a filter would read
as something else. Skipped tests count as run, as GoogleTest counts them; the summary says how many.

Each process is the leader of its own process group, and the group ends with it. On SIGINT, SIGTERM,
SIGHUP or SIGQUIT no further one starts, the running groups end, and this script ends by the same
signal. If this script is killed (SIGKILL), they go on, but they keep the lock that `flock` gave it.
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import IO, NamedTuple

RAN = re.compile(r"^\[==========\] (\d+) tests? from \d+ test suites? ran\.", re.MULTILINE)
SKIPPED = re.compile(r"^\[  SKIPPED \] (\d+) tests?[.,]", re.MULTILINE)
NAME = r"[^\s:*?-]+"  # the other characters separate names in a filter or are its wildcards
GRACE_S = 10.0  # from SIGTERM to SIGKILL for the processes of a run that is stopped
GONE_S = 10.0  # the longest wait for the end of what SIGKILL was sent to
STOP = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT)


def parse_list(text: str) -> dict[str, list[str]]:
    """The enabled tests of a --gtest_list_tests output: suite -> full names, in its order.
    Raises ValueError where a test could be lost: what comes before the first suite is the
    program's own output, after it every line must be a suite or a test."""
    suites: dict[str, list[str]] = {}
    seen: set[str] = set()
    suite = ""
    for line in text.split("\n"):  # GoogleTest escapes no other line break in a printed value
        name = re.split(r"\s+# (?:TypeParam|GetParam\(\)) = ", line, maxsplit=1)[0].rstrip()
        if re.fullmatch(NAME + r"\.", name):
            suite = name[:-1]
        elif suite and re.fullmatch("  " + NAME, name):
            full = f"{suite}.{name.strip()}"
            if full in seen:
                raise ValueError(f"the test {full} is listed twice")
            seen.add(full)
            # GoogleTest's own rule: DISABLED_*:*/DISABLED_* on the suite and on the test.
            if not any(re.search(r"(^|/)DISABLED_", part) for part in (suite, name.strip())):
                suites.setdefault(suite, []).append(full)
        elif name and (suite or name.endswith(".") or name.startswith("  ")):
            raise ValueError(f"the line {line!r} is neither a suite nor a test")
    return suites


def parts(
    suites: dict[str, list[str]], by: str, join: str | None = None
) -> list[tuple[str, list[str]]]:
    """The processes to start: (label, the full names of its tests)."""
    if by == "suite":
        joined = [suite for suite in suites if join and re.search(join, suite)]
        own = [suite for suite in suites if suite not in joined]
        if not joined or not own:
            return list(suites.items())
        first = [own[0], *joined]
        return [
            (" + ".join(first), [test for suite in first for test in suites[suite]]),
            *((suite, suites[suite]) for suite in own[1:]),
        ]
    return [(test, [test]) for tests in suites.values() for test in tests]


class Process(NamedTuple):
    """A process at work, with the file that takes its output."""

    popen: subprocess.Popen[bytes]
    output: IO[bytes]


def start(command: list[str], stderr: int | None) -> Process:
    output = tempfile.TemporaryFile()
    popen = subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=output,
        stderr=stderr,
        close_fds=False,  # the lock of `flock` is an open file; who has it open holds the lock
        start_new_session=True,
    )
    return Process(popen, output)


def end_group(leader: int, kind: signal.Signals) -> bool:
    """Signal the process group of `leader`; False when no process of it is left."""
    try:
        os.killpg(leader, kind)
    except ProcessLookupError:
        return False
    return True


def groups_at_work() -> set[int]:
    """The process groups with a process that has not ended; a zombie has."""
    groups = set()
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            state, _, group = path.read_text(errors="replace").rsplit(")", 1)[1].split()[:3]
        except OSError:  # it ended meanwhile
            continue
        if state not in "ZX":
            groups.add(int(group))
    return groups


def kill_groups(leaders: list[int]) -> set[int]:
    """Send SIGKILL to the process groups and wait until their processes have ended: until then they
    use the GPU and hold the lock. Returns the groups that had a process left."""
    left = {leader for leader in leaders if end_group(leader, signal.SIGKILL)}
    until = time.monotonic() + GONE_S
    while left and time.monotonic() < until and left & groups_at_work():
        time.sleep(0.05)
    return left


def stop(running: list[Process]) -> None:
    """End the processes and what they started, first with SIGTERM, after GRACE_S with SIGKILL."""
    until = time.monotonic() + GRACE_S
    for process in running:
        end_group(process.popen.pid, signal.SIGTERM)
    while time.monotonic() < until and any(p.popen.poll() is None for p in running):
        time.sleep(0.05)
    kill_groups([process.popen.pid for process in running])
    for process in running:
        process.popen.wait()


def run(
    commands: list[list[str]],
    jobs: int,
    signals: list[int],
    ended: Callable[[int, int, str], None],
    started: Callable[[int], None] = lambda index: None,
    stderr: int | None = subprocess.STDOUT,
) -> None:
    """Run the commands, at most `jobs` at a time, until all have ended or `signals` has one.
    ended(index, exit status, output) is called for each command that was started."""
    waiting = list(range(len(commands)))
    running: dict[int, Process] = {}

    def report(index: int) -> None:
        process = running.pop(index)
        left = kill_groups([process.popen.pid])
        with process.output as file:
            file.seek(0)
            output = file.read().decode(errors="replace")
        if left:
            output += "\nci/split_gtest.py: this process left others behind; they were ended\n"
        ended(index, process.popen.returncode, output)

    try:
        while (waiting or running) and not signals:
            while waiting and len(running) < max(1, jobs) and not signals:
                index = waiting.pop(0)
                running[index] = start(commands[index], stderr)
                started(index)
            time.sleep(0.05)
            for index in [i for i, process in running.items() if process.popen.poll() is not None]:
                report(index)
    finally:
        stop(list(running.values()))
    for index in list(running):  # after a signal: what the stopped ones had written
        report(index)


def summary(ran: int, wanted: int, skipped: int, good: bool) -> str:
    some = f" ({skipped} skipped)" if skipped else ""
    return f"{ran} of {wanted} tests ran{some}: {'OK' if good else 'FAILED'}"


def split(args: argparse.Namespace, prefix: list[str], signals: list[int]) -> bool:
    """List the tests, run them, print what they print; True when every test ran and passed."""
    listing: list[tuple[int, str]] = []
    command = [args.exe, "--gtest_list_tests", f"--gtest_filter={args.filter}"]
    run(
        [command],
        1,
        signals,
        lambda _, status, output: listing.append((status, output)),
        stderr=None,
    )
    if signals:
        return False
    [(status, text)] = listing
    try:
        work = parts(parse_list(text), args.by, args.join)
    except ValueError as error:
        print(f"ci/split_gtest.py: {args.exe}: {error}: FAILED")
        return False
    if status != 0 or not work:
        print(f"ci/split_gtest.py: {args.exe} lists no tests (exit {status}): FAILED")
        return False

    results: list[tuple[bool, int, int]] = []

    def started(index: int) -> None:
        print(f"ci/split_gtest.py: {work[index][0]}: started", flush=True)

    def ended(index: int, status: int, output: str) -> None:
        label, tests = work[index]
        counts = RAN.findall(output)
        ran = int(counts[0]) if len(counts) == 1 else 0
        skipped = sum(int(n) for n in SKIPPED.findall(output)[:1])
        good = status == 0 and ran == len(tests)
        results.append((good, ran, skipped))
        print(output, end="" if output.endswith("\n") else "\n")
        result = summary(ran, len(tests), skipped, good)
        print(f"ci/split_gtest.py: {label}: exit {status}, {result}", flush=True)

    commands = [
        [*prefix, args.exe, f"--gtest_filter={':'.join(tests)}", *args.gtest_arg]
        for _, tests in work
    ]
    run(commands, args.jobs, signals, ended, started)
    ok = not signals and len(results) == len(work) and all(good for good, _, _ in results)
    total = summary(
        sum(ran for _, ran, _ in results),
        sum(len(tests) for _, tests in work),
        sum(skipped for _, _, skipped in results),
        ok,
    )
    print(f"ci/split_gtest.py: {args.exe}: {len(work)} processes, {total}")
    return ok


def main(argv: list[str]) -> int:
    prefix: list[str] = []
    if "--" in argv:
        cut = argv.index("--")
        argv, prefix = argv[:cut], argv[cut + 1 :]
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("--exe", required=True, help="the GoogleTest executable")
    parser.add_argument("--by", choices=["suite", "test"], required=True)
    parser.add_argument("--jobs", type=int, default=4, help="processes at a time (default 4)")
    parser.add_argument("--filter", default="*", help="a gtest filter that selects the tests")
    parser.add_argument("--join", metavar="REGEX", help="suites without a process of their own")
    parser.add_argument("--gtest-arg", action="append", default=[], help="passed to each process")
    args = parser.parse_args(argv)
    if args.join is not None and args.by != "suite":
        parser.error("--join needs --by suite")

    # A handler only notes the signal, so that no process starts unnoticed. A signal that is ignored
    # (nohup, a background job of a script) stays ignored.
    signals: list[int] = []
    handled = [number for number in STOP if signal.getsignal(number) is not signal.SIG_IGN]
    before = {n: signal.signal(n, lambda number, _: signals.append(number)) for n in handled}
    ok = False
    try:
        ok = split(args, prefix, signals)
    except OSError:  # with a signal, most likely the reader of the output has ended too
        if not signals:
            raise
    finally:
        for number, handler in before.items():
            signal.signal(number, handler)
    if signals:
        # End by the signal itself: a shell goes on with its script after an ordinary exit.
        try:
            print(f"ci/split_gtest.py: stopped by signal {signals[0]}: FAILED", flush=True)
        except OSError:
            pass
        signal.signal(signals[0], signal.SIG_DFL)
        os.kill(os.getpid(), signals[0])
        return 128 + signals[0]  # the first process of a container does not end by it
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
