# SPDX-FileCopyrightText: 2026 The dynG Authors
# SPDX-License-Identifier: Apache-2.0
"""ci/split_gtest.py against a stand-in GoogleTest executable: every enabled test runs exactly
once, and a failing test, a process that dies, a lost test and an empty list all fail the run. A run
that is stopped starts nothing more and leaves no process; a run that is killed keeps the lock."""

from __future__ import annotations

import fcntl
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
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
    """Lists LISTING, or the tests of it that a filter without wildcards names; otherwise logs the
    tests of its filter and reports them as run. A file in the folder changes what it does. With
    the name of a test: `fail`, `die`, `lose`, `skip` (the test reports itself as skipped), `twice`
    (two summaries), `bytes` (output that is not UTF-8). With a number: `status` (of the listing),
    `sleep` (seconds that each process takes), `helper` (seconds that a process takes which each one
    leaves behind), `child` (seconds of a child that each one waits for). `stubborn`: ignore
    SIGTERM."""
    (tmp_path / "listing").write_text(LISTING)
    path = tmp_path / "exe"
    path.write_text(
        f"""#!{sys.executable}
import os, pathlib, signal, subprocess, sys, time
d = pathlib.Path({str(tmp_path)!r})
def value(kind):
    return (d / kind).read_text() if (d / kind).exists() else ""
chosen = [a.split("=", 1)[1] for a in sys.argv if a.startswith("--gtest_filter=")][0]
if "--gtest_list_tests" in sys.argv:
    print("a warning on stderr", file=sys.stderr)
    suite = ""
    for line in (d / "listing").read_bytes().split(b"\\n")[:-1]:
        test = line.split(b"  # ")[0].decode(errors="replace")
        suite = suite if test.startswith("  ") else test
        if chosen == "*" or not test.startswith("  ") or suite + test.strip() in chosen.split(":"):
            sys.stdout.buffer.write(line + b"\\n")
    sys.exit(int(value("status") or 0))
if (d / "stubborn").exists():
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
tests = chosen.split(":")
def note(pid):
    with open(d / "pids", "a") as pids:
        pids.write(f"{{pid}}\\n")
def named(kind):
    return value(kind) in tests
if value("helper"):
    note(subprocess.Popen(["sleep", value("helper")]).pid)
child = value("child") and subprocess.Popen(["sleep", value("child")])
if child:
    note(child.pid)
print("at work on", chosen, flush=True)
with open(d / "log", "a") as log:
    log.write("".join(f"{{os.getpid()}} {{t}} {{' '.join(sys.argv[2:])}}\\n" for t in tests))
if child:
    child.wait()
time.sleep(float(value("sleep") or 0))
if named("die"):
    os.abort()
if named("bytes"):
    sys.stdout.buffer.write(b"\\xff\\xfe not text\\n")
    sys.stdout.flush()
n = len(tests) - named("lose")
for _ in range(1 + named("twice")):
    print(f"[==========] {{n}} test{{'' if n == 1 else 's'}} from 1 test suite ran. (1 ms total)")
print(f"[  PASSED  ] {{n - named('skip')}} tests.")
if named("skip"):
    print("[  SKIPPED ] 1 test, listed below:")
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


@pytest.mark.parametrize("kind", ["fail", "die", "lose", "twice"])
@pytest.mark.parametrize("by", ["suite", "test"])
def test_a_bad_part_fails_the_run_and_the_others_still_run(
    exe: Path, capsys, kind: str, by: str
) -> None:
    (exe.parent / kind).write_text("Alpha.Two")
    assert split_gtest.main(["--exe", str(exe), "--by", by]) == 1
    assert sorted(row[1] for row in log(exe)) == sorted(TESTS)
    out = capsys.readouterr().out
    assert out.count(": FAILED\n") == 2 and out.rstrip().endswith("tests ran: FAILED")
    for label in {row[1] if by == "test" else row[1].rsplit(".", 1)[0] for row in log(exe)}:
        assert f"ci/split_gtest.py: {label}: started\n" in out
    assert all(f"at work on {test}" in out for test in ("Alpha.One", "Kit/Beta/0.C1_Same"))


@pytest.mark.parametrize("join", ["^Kit/", "^Alpha$", "Kit|Gamma"])
def test_joined_suites_run_in_the_process_of_the_first_other_suite(
    exe: Path, capsys, join: str
) -> None:
    assert split_gtest.main(["--exe", str(exe), "--by", "suite", "--join", join]) == 0
    rows = log(exe)
    assert sorted(row[1] for row in rows) == sorted(TESTS)
    process = {row[1].rsplit(".", 1)[0]: row[0] for row in rows}
    joined = {suite for suite in process if re.search(join, suite)}
    first = next(suite for suite in split_gtest.parse_list(LISTING) if suite not in joined)
    assert {process[suite] for suite in joined} == {process[first]}
    processes = len(process) - len(joined)
    assert len(set(process.values())) == processes
    assert f"{processes} processes, 5 of 5 tests ran: OK" in capsys.readouterr().out


@pytest.mark.parametrize("join", ["Nothing", "."])
def test_a_join_of_no_suite_or_of_all_changes_nothing(exe: Path, join: str) -> None:
    assert split_gtest.main(["--exe", str(exe), "--by", "suite", "--join", join]) == 0
    assert sorted(row[1] for row in log(exe)) == sorted(TESTS)
    assert len({row[0] for row in log(exe)}) == 3


@pytest.mark.parametrize("kind", ["fail", "die", "lose"])
def test_a_bad_joined_test_fails_the_run(exe: Path, kind: str) -> None:
    (exe.parent / kind).write_text("Kit/Beta/0.C1_Same")
    assert split_gtest.main(["--exe", str(exe), "--by", "suite", "--join", "^Kit/"]) == 1
    assert sorted(row[1] for row in log(exe)) == sorted(TESTS)


def test_join_needs_by_suite(exe: Path) -> None:
    with pytest.raises(SystemExit) as error:
        split_gtest.main(["--exe", str(exe), "--by", "test", "--join", "Kit"])
    assert error.value.code == 2


def test_an_empty_list_fails(exe: Path, capsys) -> None:
    (exe.parent / "listing").write_text("Running main() from gtest_main.cc\n")
    assert split_gtest.main(["--exe", str(exe), "--by", "test"]) == 1
    assert "lists no tests" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("listing", "problem"),
    [
        ("Kit/my case.  # TypeParam = int\n  C1\n  C2\nBeta.\n  One\n", "neither"),
        ("Kit/int.\n  C1\nKit/unsigned int.\n  C1\n", "neither"),
        ("Alpha.\n  One\n  Two words\n", "neither"),
        ("Alpha.\n  One\nsome other output\n  Two\n", "neither"),
        ("  One\nAlpha.\n  Two\n", "neither"),
        ("Kit/a:b.\n  One\n", "neither"),
        ("Kit/a-b.\n  One\n", "neither"),
        ("Kit/a*.\n  One\n", "neither"),
        ("Alpha.\n  One\nBeta.\n  One\nAlpha.\n  One\n", "listed twice"),
        ("Running main() from gtest_main.cc\n", "lists no tests (exit 0)"),
    ],
)
@pytest.mark.parametrize("by", ["suite", "test"])
def test_a_list_that_could_lose_a_test_fails(
    exe: Path, capsys, by: str, listing: str, problem: str
) -> None:
    (exe.parent / "listing").write_text(listing)
    assert split_gtest.main(["--exe", str(exe), "--by", by]) == 1
    out = capsys.readouterr().out
    assert problem in out and out.endswith(": FAILED\n")
    assert not (exe.parent / "log").exists()


def test_a_listing_with_a_bad_exit_status_fails(exe: Path, capsys) -> None:
    (exe.parent / "status").write_text("3")
    assert split_gtest.main(["--exe", str(exe), "--by", "test"]) == 1
    assert capsys.readouterr().out.endswith("lists no tests (exit 3): FAILED\n")
    assert not (exe.parent / "log").exists()


def test_what_a_parameter_prints_is_not_read_as_a_list(exe: Path) -> None:
    values = [
        b"a\rDISABLED_X.",
        b"\x0c  Two",
        "\u2028DISABLED_Y.".encode(),
        b"\xff\xc3",
        b"# TypeParam = ",
    ]
    lines = [b"  P/%d  # GetParam() = %s" % (i, value) for i, value in enumerate(values)]
    listing = [b"Alpha.", *lines, b"Kit/v1.DISABLED_x.", b"  One", b"  DISABLED_Two", b""]
    (exe.parent / "listing").write_bytes(b"\n".join(listing))
    assert split_gtest.main(["--exe", str(exe), "--by", "test"]) == 0
    tests = [f"Alpha.P/{i}" for i in range(len(values))] + ["Kit/v1.DISABLED_x.One"]
    assert sorted(row[1] for row in log(exe)) == tests


def test_only_the_tests_of_the_filter_run(exe: Path, capsys) -> None:
    chosen = "--filter=Alpha.Two:Kit/Beta/0.C1_Same"
    assert split_gtest.main(["--exe", str(exe), "--by", "suite", chosen]) == 0
    assert sorted(row[1] for row in log(exe)) == ["Alpha.Two", "Kit/Beta/0.C1_Same"]
    assert "2 processes, 2 of 2 tests ran: OK" in capsys.readouterr().out


def test_output_that_is_not_text_is_printed(exe: Path, capsys) -> None:
    (exe.parent / "bytes").write_text("Alpha.Two")
    assert split_gtest.main(["--exe", str(exe), "--by", "suite"]) == 0
    assert "\ufffd\ufffd not text\n" in capsys.readouterr().out


def test_skipped_tests_are_counted_in_the_summary(exe: Path, capsys) -> None:
    (exe.parent / "skip").write_text("Alpha.Two")
    assert split_gtest.main(["--exe", str(exe), "--by", "suite"]) == 0
    out = capsys.readouterr().out
    assert "Alpha: exit 0, 2 of 2 tests ran (1 skipped): OK\n" in out
    assert out.endswith("3 processes, 5 of 5 tests ran (1 skipped): OK\n")


def wait_until(condition: Callable[[], bool], what: str) -> None:
    until = time.monotonic() + 30
    while not condition():
        assert time.monotonic() < until, what
        time.sleep(0.02)


def alive(pid: int) -> bool:
    """Not a zombie: the parent of an orphan may take a while to collect it."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (FileNotFoundError, ProcessLookupError):
        return False


def is_free(lock: Path) -> bool:
    with lock.open("w") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True


def pids(exe: Path) -> list[int]:
    """The stand-in's processes that wrote to the log, and their children and helpers."""
    path = exe.parent / "pids"
    others = path.read_text().split() if path.exists() else []
    return [int(pid) for pid in [*(row[0] for row in log(exe)), *others]]


def test_a_helper_that_is_left_behind_is_ended_and_not_waited_for(exe: Path, capsys) -> None:
    (exe.parent / "helper").write_text("40")
    begin = time.monotonic()
    assert split_gtest.main(["--exe", str(exe), "--by", "suite"]) == 0
    assert time.monotonic() - begin < 30
    assert len(pids(exe)) == 5 + 3
    assert not any(alive(pid) for pid in pids(exe))
    assert capsys.readouterr().out.count("this process left others behind; they were ended") == 3


@pytest.mark.parametrize("stopped", [False, True])
def test_what_is_killed_has_ended_when_the_script_goes_on(exe: Path, monkeypatch, stopped) -> None:
    """SIGKILL returns before the process is gone, on a busy machine long before. Here all but the
    leader of a group die 0.5 s after it."""
    killpg, late = os.killpg, []

    def slow_death(group: int, number: int) -> None:
        if number != signal.SIGKILL:
            return killpg(group, number)
        killpg(group, 0)  # raises when nothing is left, as the real one
        if stopped:
            os.kill(group, number)
        late.append(threading.Timer(0.5, killpg, (group, number)))
        late[-1].start()

    monkeypatch.setattr(split_gtest.os, "killpg", slow_death)
    if stopped:
        monkeypatch.setattr(split_gtest, "GRACE_S", 0.1)
        (exe.parent / "stubborn").touch()
        (exe.parent / "child").write_text("40")
        running = [split_gtest.start([str(exe), "--gtest_filter=A.b"], subprocess.STDOUT)]
        while not (exe.parent / "log").exists():  # written after the child has started
            time.sleep(0.05)
        split_gtest.stop(running)
    else:
        (exe.parent / "helper").write_text("40")
        assert split_gtest.main(["--exe", str(exe), "--by", "suite"]) == 0
    left = [pid for pid in pids(exe) if alive(pid)]
    for timer in late:
        timer.join()
    assert late
    assert not left


# The script as a program, with the signals as a terminal gives them, whatever pytest itself was
# started with; but the numbers in the third argument are ignored, as nohup does it.
PROGRAM = f"""
import resource, signal, sys
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))  # SIGQUIT would write one
sys.path.insert(0, {str(REPO / "ci")!r})
import split_gtest
split_gtest.GRACE_S = float(sys.argv[1])
for number in split_gtest.STOP:
    signal.signal(number, signal.SIG_IGN if str(int(number)) in sys.argv[2] else signal.SIG_DFL)
sys.exit(split_gtest.main(sys.argv[3:]))
"""


@contextmanager
def at_work(
    exe: Path, jobs: int, grace: float = 20, ignored: str = ""
) -> Iterator[subprocess.Popen[str]]:
    """The run of the five tests, one per process, when `jobs` of them are at work. It has a shared
    lock on the file `lock`, as `flock -s` starts it."""
    with (exe.parent / "lock").open("w") as file:
        fcntl.flock(file, fcntl.LOCK_SH)
        argv = [str(grace), ignored, "--exe", str(exe), "--by", "test", "--jobs", str(jobs)]
        run = subprocess.Popen(
            [sys.executable, "-c", PROGRAM, *argv],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            pass_fds=[file.fileno()],
            start_new_session=True,
        )
    try:
        path = exe.parent / "log"
        wait_until(lambda: path.exists() and len(log(exe)) >= jobs, f"{jobs} tests start")
        assert not is_free(exe.parent / "lock")
        yield run
    finally:
        run.kill()
        run.communicate()
        for pid in pids(exe):
            if alive(pid):
                os.kill(pid, signal.SIGKILL)


@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT])
@pytest.mark.parametrize("to_the_group", [True, False])
@pytest.mark.parametrize("jobs", [2, 5])
def test_a_run_that_is_stopped_starts_nothing_more_and_leaves_no_process(
    exe: Path, number: signal.Signals, to_the_group: bool, jobs: int
) -> None:
    (exe.parent / "child").write_text("40")
    with at_work(exe, jobs) as run:
        (os.killpg if to_the_group else os.kill)(run.pid, number)
        out, err = run.communicate(timeout=30)
        assert run.returncode == -number and err == "a warning on stderr\n"
        assert not any(alive(pid) for pid in pids(exe)) and len(pids(exe)) == 2 * jobs
        assert is_free(exe.parent / "lock")
        assert len(log(exe)) == jobs
        assert out.count("at work on ") == jobs and ": OK" not in out
        assert out.endswith(f"stopped by signal {int(number)}: FAILED\n")


def test_a_process_that_ignores_sigterm_is_killed(exe: Path) -> None:
    (exe.parent / "child").write_text("40")
    (exe.parent / "stubborn").touch()
    (exe.parent / "sleep").write_text("40")
    with at_work(exe, 2, grace=0.5) as run:
        run.terminate()
        run.send_signal(signal.SIGINT)
        run.communicate(timeout=30)
        assert -run.returncode in (signal.SIGTERM, signal.SIGINT)
        assert not any(alive(pid) for pid in pids(exe))
        assert is_free(exe.parent / "lock")


def test_an_ignored_signal_stays_ignored(exe: Path) -> None:
    (exe.parent / "sleep").write_text("1")
    with at_work(exe, 2, ignored=str(int(signal.SIGHUP))) as run:
        run.send_signal(signal.SIGHUP)
        out, _ = run.communicate(timeout=60)
        assert run.returncode == 0
        assert out.endswith("5 processes, 5 of 5 tests ran: OK\n")


def test_a_stopped_run_ends_by_the_signal_when_nobody_reads_its_output(exe: Path) -> None:
    (exe.parent / "sleep").write_text("40")
    with at_work(exe, 2) as run:
        assert run.stdout is not None
        run.stdout.close()  # as in `gate | tee log`: Ctrl-C ends tee at once
        run.stdout = None
        run.send_signal(signal.SIGINT)
        assert run.wait(timeout=30) == -signal.SIGINT
        assert not any(alive(pid) for pid in pids(exe))


def test_a_stopped_run_fails_where_a_signal_does_not_end_it(exe: Path, capsys, monkeypatch) -> None:
    """The first process of a container: a signal that it does not handle does not end it."""
    monkeypatch.setattr(split_gtest.os, "kill", lambda pid, number: None)
    started = split_gtest.start

    def start_and_signal(command: list[str], stderr: int | None) -> split_gtest.Process:
        if "--gtest_list_tests" not in command:
            signal.raise_signal(signal.SIGTERM)
        return started(command, stderr)

    monkeypatch.setattr(split_gtest, "start", start_and_signal)
    before = signal.getsignal(signal.SIGTERM)
    try:
        assert split_gtest.main(["--exe", str(exe), "--by", "test"]) == 128 + signal.SIGTERM
    finally:
        signal.signal(signal.SIGTERM, before)
    out = capsys.readouterr().out
    assert ": started\n" in out and out.count(": started\n") == 1
    assert "5 processes, 0 of 5 tests ran: FAILED\n" in out or "1 of 5 tests ran: FAILED\n" in out


def test_a_signal_during_the_listing_ends_the_listing(exe: Path) -> None:
    exe.write_text(f"#!/bin/sh\necho $$ T >>'{exe.parent}/log'\nexec sleep 40\n")
    with at_work(exe, 1) as run:
        run.terminate()
        out, _ = run.communicate(timeout=30)
        assert run.returncode == -signal.SIGTERM
        assert out == "ci/split_gtest.py: stopped by signal 15: FAILED\n"
        assert not any(alive(pid) for pid in pids(exe))
        assert is_free(exe.parent / "lock")


def test_the_processes_of_a_killed_run_keep_the_lock(exe: Path) -> None:
    (exe.parent / "sleep").write_text("40")
    with at_work(exe, 2) as run:
        run.kill()
        run.communicate(timeout=30)
        assert all(alive(pid) for pid in pids(exe))
        assert not is_free(exe.parent / "lock")
    wait_until(lambda: is_free(exe.parent / "lock"), "the lock is free after the last process")
