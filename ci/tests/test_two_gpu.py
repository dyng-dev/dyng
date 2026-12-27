# SPDX-FileCopyrightText: 2026 The dynG Authors
# SPDX-License-Identifier: Apache-2.0
"""ci/two_gpu.sh and the step `two-gpu` of ci/gpu_local.sh (ADR 0131), with fake nvidia-smi, ctest
and sleep: when the script skips (77) and says why, that every other trouble is a failure, what the
tests get to see when it runs them, and that the gate never records a skip as a pass."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "ci" / "two_gpu.sh"
STEP = "two-gpu (parts on both cards, broken exchanges)"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")

UUIDS = ["GPU-aaaa-0", "GPU-bbbb-1", "GPU-cccc-2"]
PASSED = "100% tests passed, 0 tests failed out of 40\n"
SKIPPED = PASSED + "\nThe following tests did not run:\n\t 7 - cuda.A.B (Skipped)\n"
FAILED = (
    "97% tests passed, 1 tests failed out of 40\n\nThe following tests FAILED:\n\t3 - A (Failed)\n"
)


def peer_table(rows: list[list[str]]) -> str:
    """The table of `nvidia-smi topo -p2p r`, with the terminal codes that it prints into a pipe too
    (driver 590) and the legend below it."""
    names = [f"GPU{i}" for i in range(len(rows))]
    head = " \t\x1b[4m" + "\t".join(names) + "\t\x1b[0m\n"
    body = "".join(f" {n}\t" + "\t".join(r) + "\t\n" for n, r in zip(names, rows, strict=True))
    return head + body + "\nLegend:\n\n  X    = Self\n  OK   = Status Ok\n  NS   = Not supported\n"


TWO = [["X", "OK"], ["OK", "X"]]


class Machine:
    """A directory of fake tools and what they answer."""

    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.bin = tmp / "bin"
        self.bin.mkdir()
        self.build = tmp / "build"
        self.build.mkdir()
        self.cards(2)
        self.peers(TWO)
        self.busy(0)
        self.tests(PASSED, 0)
        self._tool(
            "nvidia-smi",
            'case "$*" in\n'
            '  "--query-gpu=index,uuid --format=csv,noheader") cat "$d/cards" ;;\n'
            '  "topo -p2p r") cat "$d/peers" ;;\n'
            '  "-i "*" --query-compute-apps=pid,process_name --format=csv,noheader")\n'
            '    echo "$2" >>"$d/asked"\n'
            '    n=$(wc -l <"$d/asked")\n'
            '    if [ "$n" -le "$(cat "$d/busy")" ]; then echo "4711, /opt/other/program"; fi ;;\n'
            '  *) echo "fake nvidia-smi: $*" >&2; exit 9 ;;\n'
            "esac\n",
        )
        self._tool("sleep", 'echo "$1" >>"$d/slept"\n')
        self._tool(
            "ctest",
            'echo "$CUDA_VISIBLE_DEVICES ${DYNG_TEST_REQUIRE_TWO_GPUS:-unset}" >"$d/environment"\n'
            'printf "%s\\n" "$@" >"$d/arguments"\n'
            'cat "$d/output"\n'
            'exit "$(cat "$d/status")"\n',
        )

    def _tool(self, name: str, body: str) -> None:
        path = self.bin / name
        path.write_text(f'#!/usr/bin/env bash\nd="{self.tmp}"\n{body}')
        path.chmod(0o755)

    def cards(self, count: int) -> None:
        rows = "".join(f"{i}, {uuid}\n" for i, uuid in enumerate(UUIDS[:count]))
        (self.tmp / "cards").write_text(rows)

    def peers(self, rows: list[list[str]]) -> None:
        (self.tmp / "peers").write_text(peer_table(rows))

    def busy(self, polls: int) -> None:
        """Another program computes for the first `polls` questions."""
        (self.tmp / "busy").write_text(str(polls))

    def tests(self, output: str, status: int) -> None:
        (self.tmp / "output").write_text(output)
        (self.tmp / "status").write_text(str(status))

    def env(self) -> dict[str, str]:
        return {
            "PATH": f"{self.bin}:/usr/bin:/bin",
            "TMPDIR": str(self.tmp),
            "CUDA_VISIBLE_DEVICES": "1",  # as ci/gpu_local.sh exports it
        }

    def run(self, gpu: str = "1") -> tuple[int, str]:
        out = subprocess.run(
            ["bash", str(SCRIPT), str(self.build), gpu],
            capture_output=True,
            text=True,
            env=self.env(),
            timeout=60,
            check=False,
        )
        assert not list(self.tmp.glob("dyng-two-gpu.*")), "the temporary log is removed"
        return out.returncode, out.stdout + out.stderr

    def lines(self, name: str) -> list[str]:
        path = self.tmp / name
        return path.read_text().splitlines() if path.exists() else []

    @property
    def tests_ran(self) -> bool:
        return (self.tmp / "arguments").exists()


@pytest.fixture
def machine(tmp_path: Path) -> Machine:
    return Machine(tmp_path)


def skip_reason(out: str) -> str:
    """The one line that says why the script skips."""
    lines = [line for line in out.splitlines() if line]
    assert len(lines) == 1 and lines[0].startswith("ci/two_gpu.sh: skipped: "), out
    return lines[0].removeprefix("ci/two_gpu.sh: skipped: ")


def test_success_runs_the_tests_with_both_cards(machine: Machine) -> None:
    status, out = machine.run()
    assert status == 0 and out.rstrip().endswith("ci/two_gpu.sh: passed"), out
    # By UUID, the test GPU first; a missing card is a failure of the tests.
    assert machine.lines("environment") == ["GPU-bbbb-1,GPU-aaaa-0 1"]
    arguments = machine.lines("arguments")
    assert arguments[:2] == ["--test-dir", str(machine.build)]
    assert "--no-tests=error" in arguments
    labels = [arguments[i + 1] for i, a in enumerate(arguments) if a == "-L"]
    assert labels == ["^gpu$", "^parts$"], "a test needs both labels"
    # Only the second card has to be free: the lock of the caller looks after the test GPU.
    assert machine.lines("asked") == ["GPU-aaaa-0"] and not machine.lines("slept")


def test_the_test_gpu_may_be_given_by_uuid(machine: Machine) -> None:
    assert machine.run("GPU-aaaa-0")[0] == 0
    assert machine.lines("environment") == ["GPU-aaaa-0,GPU-bbbb-1 1"]


def test_one_card_skips(machine: Machine) -> None:
    machine.cards(1)
    machine.peers([["X"]])
    status, out = machine.run("0")
    assert status == 77 and skip_reason(out) == "this machine has one GPU"
    assert not machine.tests_ran


@pytest.mark.parametrize("state", ["NS", "CNS", "GNS", "TNS", "U"])
def test_no_peer_access_skips(machine: Machine, state: str) -> None:
    machine.peers([["X", state], [state, "X"]])
    status, out = machine.run()
    assert status == 77 and skip_reason(out) == "no other GPU has peer access to GPU 1"
    assert not machine.tests_ran


def test_terminal_codes_in_the_rows_do_not_matter(machine: Machine) -> None:
    """Driver 590 prints them around the header only; nothing promises that."""
    table = peer_table(TWO).replace(" GPU1\t", " \x1b[1mGPU1\x1b[0m\t")
    table = table.replace("OK\tX", "\x1b[32mOK\x1b[0m\tX")
    (machine.tmp / "peers").write_text(table)
    assert machine.run()[0] == 0
    assert machine.lines("environment") == ["GPU-bbbb-1,GPU-aaaa-0 1"]


def test_the_second_card_is_one_with_peer_access(machine: Machine) -> None:
    machine.cards(3)
    machine.peers([["X", "NS", "OK"], ["NS", "X", "OK"], ["OK", "OK", "X"]])
    assert machine.run()[0] == 0
    assert machine.lines("environment") == ["GPU-bbbb-1,GPU-cccc-2 1"]
    assert machine.lines("asked") == ["GPU-cccc-2"]


def test_a_second_card_that_stays_busy_skips_after_a_minute(machine: Machine) -> None:
    machine.busy(1000)
    status, out = machine.run()
    assert status == 77
    assert skip_reason(out) == "another program computes on GPU 0: 4711, /opt/other/program"
    assert sum(map(int, machine.lines("slept"))) == 60
    assert not machine.tests_ran


def test_a_second_card_that_becomes_free_is_used(machine: Machine) -> None:
    machine.busy(3)
    assert machine.run()[0] == 0
    assert len(machine.lines("slept")) == 3 and machine.tests_ran


@pytest.mark.parametrize(
    ("output", "ctest_status", "message"),
    [
        (FAILED, 8, "the tests failed (ctest: 8)"),
        ("No tests were found!!!\n", 8, "the tests failed (ctest: 8)"),
        # ctest ends with 0 when tests skip, also when all of them do.
        (SKIPPED, 0, "a test did not run"),
        # A ctest that itself ends with 77 is no reason to skip the step.
        (FAILED, 77, "the tests failed (ctest: 77)"),
    ],
    ids=["failed", "no-tests", "skipped", "status-77"],
)
def test_everything_else_fails(
    machine: Machine, output: str, ctest_status: int, message: str
) -> None:
    machine.tests(output, ctest_status)
    status, out = machine.run()
    assert status == 1 and message in out and output in out
    assert "ci/two_gpu.sh: passed" not in out


def test_a_tool_that_fails_is_a_failure_and_no_skip(machine: Machine) -> None:
    fake = machine.bin / "nvidia-smi"
    working = fake.read_text()
    for call in ("--query-gpu=*", "topo*", "-i*"):
        fake.write_text(
            working.replace('case "$*" in\n', f'case "$*" in\n  {call}) exit 9 ;;\n', 1)
        )
        status, out = machine.run()
        assert status == 1 and "nvidia-smi" in out, call
    fake.write_text(working)
    machine.peers([])  # a table without the test GPU
    status, out = machine.run()
    assert status == 1 and "has no row for GPU 1" in out
    assert not machine.tests_ran


def test_wrong_arguments_are_refused(machine: Machine) -> None:
    status, out = machine.run("7")
    assert status == 1 and "nvidia-smi lists no GPU 7" in out
    shutil.rmtree(machine.build)
    status, out = machine.run()
    assert status == 1 and "there is no build tree" in out
    usage = subprocess.run(["bash", str(SCRIPT)], capture_output=True, text=True, check=False)
    assert usage.returncode == 2 and "usage:" in usage.stderr


def test_the_script_takes_no_lock_and_says_so() -> None:
    text = SCRIPT.read_text()
    assert "This script takes NO lock." in text
    code = [line for line in text.splitlines() if not line.lstrip().startswith("#")]
    assert not any("flock" in line for line in code)


# --- The step of ci/gpu_local.sh -----------------------------------------------------------------


def gate_step() -> str:
    script = (REPO / "ci" / "gpu_local.sh").read_text()
    start = script.index("if ! skipped two-gpu; then\n")
    return script[start : script.index("\nfi\n", start) + 4]


def run_gate_step(tmp_path: Path, status: int, skip: str = "") -> tuple[list[str], list[str]]:
    """The step alone, with a ci/two_gpu.sh that ends with `status`; its records and what `heavy`
    was called with."""
    (tmp_path / "ci").mkdir()
    fake = tmp_path / "ci" / "two_gpu.sh"
    fake.write_text(f"#!/usr/bin/env bash\nexit {status}\n")
    fake.chmod(0o755)
    driver = (
        "set -euo pipefail\n"
        f'skip=" {skip} "\nbuild_dir=build/dev-cuda\ngpu=1\n'
        "step() { :; }\n"
        'skipped() { [[ "${skip}" == *" $1 "* ]]; }\n'
        'heavy() { echo "HEAVY $*"; "$@"; }\n'
        'record() { echo "RECORD $1=$2"; }\n' + gate_step()
    )
    out = subprocess.run(
        ["bash", "-c", driver], cwd=tmp_path, capture_output=True, text=True, check=True
    ).stdout.splitlines()
    records = [line.removeprefix("RECORD ") for line in out if line.startswith("RECORD ")]
    calls = [line.removeprefix("HEAVY ") for line in out if line.startswith("HEAVY ")]
    return records, calls


@pytest.mark.parametrize(
    ("status", "result"), [(0, "passed"), (77, "skipped"), (1, "FAILED"), (8, "FAILED")]
)
def test_the_gate_records_what_the_script_says(tmp_path: Path, status: int, result: str) -> None:
    records, calls = run_gate_step(tmp_path, status)
    assert records == [f"{STEP}={result}"]
    assert calls == ["ci/two_gpu.sh build/dev-cuda 1"], "under the shared lock"


def test_the_gate_step_can_be_skipped_by_name(tmp_path: Path) -> None:
    assert run_gate_step(tmp_path, 0, skip="cpu two-gpu tidy") == ([], [])


def test_the_other_steps_keep_the_test_gpu() -> None:
    script = (REPO / "ci" / "gpu_local.sh").read_text()
    assert script.count('export CUDA_VISIBLE_DEVICES="${gpu}"\n') == 1
    assert "CUDA_VISIBLE_DEVICES" not in gate_step()
    order = [script.index(f"if ! skipped {name}; then") for name in ("cpu", "two-gpu", "parity")]
    assert order == sorted(order)
