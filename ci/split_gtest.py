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
was given; a process that dies reports none. An executable that lists no test fails too.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

RAN = re.compile(r"^\[==========\] (\d+) tests? from \d+ test suites? ran\.", re.MULTILINE)


def parse_list(text: str) -> dict[str, list[str]]:
    """The enabled tests of a --gtest_list_tests output: suite -> full names, in its order."""
    suites: dict[str, list[str]] = {}
    suite = ""
    for line in text.splitlines():
        name = line.split("#", 1)[0].rstrip()  # "# TypeParam = ..." and "# GetParam() = ..."
        if re.fullmatch(r"\S+\.", name):
            suite = name[:-1]
        elif suite and re.fullmatch(r"  \S+", name):
            full = f"{suite}.{name.strip()}"
            if not re.search(r"(^|[./])DISABLED_", full):
                suites.setdefault(suite, []).append(full)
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


def run_part(
    prefix: list[str], exe: str, args: list[str], tests: list[str]
) -> tuple[int, int, str]:
    """Run `tests` in one process: (exit status, number of tests that ran, output)."""
    done = subprocess.run(
        [*prefix, exe, f"--gtest_filter={':'.join(tests)}", *args],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    )
    ran = RAN.findall(done.stdout)
    return done.returncode, int(ran[-1]) if len(ran) == 1 else 0, done.stdout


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

    listing = subprocess.run(
        [args.exe, "--gtest_list_tests", f"--gtest_filter={args.filter}"],
        stdout=subprocess.PIPE,
        text=True,
        check=False,
    )
    work = parts(parse_list(listing.stdout), args.by, args.join)
    if listing.returncode != 0 or not work:
        print(f"ci/split_gtest.py: {args.exe} lists no tests (exit {listing.returncode}): FAILED")
        return 1
    ok = True
    want = got = 0
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = [
            pool.submit(run_part, prefix, args.exe, args.gtest_arg, tests) for _, tests in work
        ]
        for (label, tests), future in zip(work, futures, strict=True):
            status, ran, output = future.result()
            print(output, end="" if output.endswith("\n") else "\n")
            good = status == 0 and ran == len(tests)
            print(
                f"ci/split_gtest.py: {label}: exit {status}, {ran} of {len(tests)} tests ran: "
                f"{'OK' if good else 'FAILED'}",
                flush=True,
            )
            ok = ok and good
            want += len(tests)
            got += ran
    print(
        f"ci/split_gtest.py: {args.exe}: {len(work)} processes, {got} of {want} tests ran: "
        f"{'OK' if ok else 'FAILED'}"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
