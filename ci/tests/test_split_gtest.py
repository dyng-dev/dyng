# SPDX-FileCopyrightText: 2026 The dynG Authors
# SPDX-License-Identifier: Apache-2.0
"""ci/split_gtest.py against a stand-in GoogleTest executable: every enabled test runs exactly
once, and a failing test, a process that dies, a lost test and an empty list all fail the run."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ci"))

import split_gtest  # noqa: E402

LISTING = """\
Running main() from gtest_main.cc
Alpha.
  One
  Two
  DISABLED_Three
Kit/Beta/0.  # TypeParam = int
  C1_Same
Presets/Gamma.
  OnTheSets/first  # GetParam() = "first"
  OnTheSets/second  # GetParam() = "second"
DISABLED_Delta.
  Four
"""
TESTS = [
    "Alpha.One",
    "Alpha.Two",
    "Kit/Beta/0.C1_Same",
    "Presets/Gamma.OnTheSets/first",
    "Presets/Gamma.OnTheSets/second",
]


@pytest.fixture
def exe(tmp_path: Path) -> Path:
    """Lists LISTING; otherwise logs the tests of its filter and reports them as run. A file
    `fail`, `die` or `lose` in the folder holds the name of a test that does so."""
    (tmp_path / "listing").write_text(LISTING)
    path = tmp_path / "exe"
    path.write_text(
        f"""#!{sys.executable}
import os, pathlib, sys
d = pathlib.Path({str(tmp_path)!r})
if "--gtest_list_tests" in sys.argv:
    print((d / "listing").read_text(), end="")
    sys.exit(0)
tests = [a.split("=", 1)[1] for a in sys.argv if a.startswith("--gtest_filter=")][0].split(":")
with open(d / "log", "a") as log:
    log.write("".join(f"{{os.getpid()}} {{t}} {{' '.join(sys.argv[2:])}}\\n" for t in tests))
def named(kind):
    return (d / kind).exists() and (d / kind).read_text() in tests
if named("die"):
    os.abort()
n = len(tests) - named("lose")
print(f"[==========] {{n}} test{{'' if n == 1 else 's'}} from 1 test suite ran. (1 ms total)")
print(f"[  PASSED  ] {{n}} tests.")
sys.exit(1 if named("fail") else 0)
"""
    )
    path.chmod(0o755)
    return path


def log(exe: Path) -> list[list[str]]:
    return [line.split(" ", 2) for line in (exe.parent / "log").read_text().splitlines()]


def test_the_listing_gives_the_enabled_tests_in_order() -> None:
    suites = split_gtest.parse_list(LISTING)
    assert list(suites) == ["Alpha", "Kit/Beta/0", "Presets/Gamma"]
    assert [t for tests in suites.values() for t in tests] == TESTS


@pytest.mark.parametrize(("by", "processes"), [("suite", 3), ("test", 5)])
def test_every_test_runs_once(exe: Path, capsys, by: str, processes: int) -> None:
    assert split_gtest.main(["--exe", str(exe), "--by", by, "--gtest-arg=--gtest_brief=1"]) == 0
    rows = log(exe)
    assert sorted(row[1] for row in rows) == sorted(TESTS)
    assert len({row[0] for row in rows}) == processes
    assert {row[2] for row in rows} == {"--gtest_brief=1"}
    assert f"{processes} processes, 5 of 5 tests ran: OK" in capsys.readouterr().out


def test_the_prefix_comes_before_the_executable(exe: Path, tmp_path: Path) -> None:
    tool = tmp_path / "tool"
    tool.write_text(f'#!/bin/sh\necho "$1 $2" >>"{tmp_path}/tool.log"\nshift 2\nexec "$@"\n')
    tool.chmod(0o755)
    argv = ["--exe", str(exe), "--by", "suite", "--", str(tool), "--tool", "memcheck"]
    assert split_gtest.main(argv) == 0
    assert (tmp_path / "tool.log").read_text() == "--tool memcheck\n" * 3
    assert sorted(row[1] for row in log(exe)) == sorted(TESTS)


@pytest.mark.parametrize("kind", ["fail", "die", "lose"])
@pytest.mark.parametrize("by", ["suite", "test"])
def test_a_bad_part_fails_the_run_and_the_others_still_run(
    exe: Path, capsys, kind: str, by: str
) -> None:
    (exe.parent / kind).write_text("Alpha.Two")
    assert split_gtest.main(["--exe", str(exe), "--by", by]) == 1
    assert sorted(row[1] for row in log(exe)) == sorted(TESTS)
    out = capsys.readouterr().out
    assert out.count(": FAILED\n") == 2 and out.rstrip().endswith("tests ran: FAILED")


def test_an_empty_list_fails(exe: Path, capsys) -> None:
    (exe.parent / "listing").write_text("Running main() from gtest_main.cc\n")
    assert split_gtest.main(["--exe", str(exe), "--by", "test"]) == 1
    assert "lists no tests" in capsys.readouterr().out
