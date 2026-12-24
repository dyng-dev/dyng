# SPDX-FileCopyrightText: 2026 The dynG Authors
# SPDX-License-Identifier: Apache-2.0
"""The ``dyng`` command line (PLAN Section 5.6; ADR 0025) against the originals' outputs.

The committed fixtures (cpp/tests/data) were written by the pinned originals: MOSP-OpenMP
c352151's ``mospPrep`` and ``mosp`` (the files of ``dyng prep``, ``dyng sssp`` and ``dyng mosp``;
the combined-graph fixtures were also checked against MOSP-CUDA e220ee2) and
CycleEnumeration-GPU 0a976ad's ``cycle-enum`` (the standard output of ``dyng cycle_count``) and
its batch generator (``dyng generate cycle_enum_batch``). Every comparison is byte for byte.
"""

from __future__ import annotations

import dataclasses
import os
import shlex
import struct
import subprocess
import sys
from pathlib import Path

import dyng
import numpy as np
import pytest
from dyng.cli import build_parser, main
from dyng.cli._prep import CACHE_MAGIC, cache_identity

BACKENDS = ["sequential"] + (["openmp"] if dyng.config()["backends"]["openmp"] else [])


def run(capsys: pytest.CaptureFixture[str], *argv: object) -> tuple[int, str, str]:
    """Run ``dyng argv...`` in this process; (status, stdout, stderr)."""
    try:
        status = main([str(a) for a in argv])
    except SystemExit as e:  # argparse errors and --help / --version
        status = int(e.code or 0)
    out, err = capsys.readouterr()
    return status, out, err


def same_tree(a: Path, b: Path) -> None:
    """The two directories hold the same files with the same bytes."""
    files_a = sorted(p.relative_to(a) for p in a.rglob("*") if p.is_file())
    files_b = sorted(p.relative_to(b) for p in b.rglob("*") if p.is_file())
    assert files_a == files_b
    for f in files_a:
        assert (a / f).read_bytes() == (b / f).read_bytes(), f


def sssp_cases(data: Path) -> list[tuple[str, Path, int]]:
    out = []
    for line in (data / "mosp_sssp" / "cases.txt").read_text().splitlines():
        name, rel, k = line.split()
        out.append((name, data / rel, int(k)))
    return out


# -------------------------------------------------------------------------------------------------
# The parser
# -------------------------------------------------------------------------------------------------


def _subparser(*path: str) -> object:
    p = build_parser()
    for name in path:
        action = next(a for a in p._actions if a.__class__.__name__ == "_SubParsersAction")
        p = action.choices[name]  # type: ignore[attr-defined]
    return p


def _flags(parser: object) -> set[str]:
    return {s for a in parser._actions for s in a.option_strings}  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("path", "cls"),
    [
        (("sssp", "compute"), dyng.sssp.Options),
        (("sssp", "update"), dyng.sssp.Options),
        (("mosp", "compute"), dyng.mosp.Options),
        (("mosp", "update"), dyng.mosp.Options),
        (("cycle_count", "compute"), dyng.cycle_count.Options),
        (("cycle_count", "update"), dyng.cycle_count.Options),
    ],
)
def test_every_option_field_has_a_flag(path: tuple[str, ...], cls: type) -> None:
    flags = _flags(_subparser(*path))
    for f in dataclasses.fields(cls):
        if path in (("sssp", "compute"), ("mosp", "compute")) and f.name == "validate_inputs":
            # validate_inputs checks imported trees (update --init) and does nothing on compute
            assert "--validate-inputs" not in flags
            continue
        assert "--" + f.name.replace("_", "-") in flags, f.name


@pytest.mark.parametrize(
    ("path", "fn"),
    [
        (("generate", "mosp_changes"), dyng.generators.legacy.mosp_changes),
        (("generate", "cycle_enum_batch"), dyng.generators.legacy.cycle_enum_batch),
        (("cycle_count", "update"), dyng.generators.legacy.cycle_enum_batch),
    ],
)
def test_every_generator_argument_has_a_flag(path: tuple[str, ...], fn: object) -> None:
    import inspect

    flags = _flags(_subparser(*path))
    for name, p in inspect.signature(fn).parameters.items():  # type: ignore[arg-type]
        if p.kind is inspect.Parameter.KEYWORD_ONLY:
            assert "--" + name.replace("_", "-") in flags, name


def test_version_and_help(capsys: pytest.CaptureFixture[str]) -> None:
    status, out, _ = run(capsys, "--version")
    assert status == 0 and out.strip() == f"dyng {dyng.__version__}"
    for cmd in (["sssp", "update"], ["cycle_count", "compute"], ["prep", "mtx2csr"], ["convert"]):
        status, out, _ = run(capsys, *cmd, "--help")
        assert status == 0 and "usage: dyng" in out
    status, _, err = run(capsys)
    assert status == 2 and "COMMAND" in err
    status, out, _ = run(capsys, "config")
    assert status == 0 and "dyng" in out


def test_console_script_and_module(tmp_path: Path) -> None:
    env = dict(os.environ)
    out = subprocess.run(
        [sys.executable, "-m", "dyng", "--version"], capture_output=True, text=True, env=env
    )
    assert out.returncode == 0 and out.stdout.strip() == f"dyng {dyng.__version__}"
    script = Path(sys.executable).parent / "dyng"
    if not script.exists():
        pytest.skip("the console script is not installed next to this interpreter")
    out = subprocess.run([str(script), "--version"], capture_output=True, text=True, env=env)
    assert out.returncode == 0 and out.stdout.strip() == f"dyng {dyng.__version__}"


def test_cuda_backend_is_reported(capsys: pytest.CaptureFixture[str], data: Path) -> None:
    if dyng.config()["backends"]["cuda"]:
        pytest.skip("this build has the CUDA backend")
    g = data / "cycle_enum" / "parser" / "reference_sample.txt"
    status, _, err = run(capsys, "cycle_count", "compute", "--graph", g, "--backend", "cuda")
    assert status == 1 and "dyng: error:" in err and "dyng-cu1" in err


# -------------------------------------------------------------------------------------------------
# cycle_count against cycle-enum's standard output
# -------------------------------------------------------------------------------------------------

# The original's flags -> dynG's (the options' names and the generator's arguments).
_CYCLE_FLAGS = {
    "--input": "--graph",
    "--max-cycle-length": "--max-length",
    "--max-length": "--max-length",
    "--openmp-threads": "--threads",
    "--threads": "--threads",
    "--deletes": "--num-deletions",
    "--inserts": "--num-insertions",
    "--batch-seed": "--seed",
    "--batch-locality": "--locality-window",
    "--backend": "--backend",
    "--algorithm": "--method",
    "--mode": "--mode",
}


def _translate_cycle_enum(line: str, data: Path) -> list[str] | None:
    """The dyng command of a cycle-enum case line (None for a task dynG does not have)."""
    argv = shlex.split(line.replace("@DATA@", str(data / "cycle_enum")))
    task = "compute"
    out: list[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--compare-recompute":
            out.append(a)
            i += 1
            continue
        if a not in _CYCLE_FLAGS and a != "--task":
            return None
        v = argv[i + 1]
        if a == "--task":
            if v not in ("count", "update"):
                return None
            task = "compute" if v == "count" else "update"
        elif a == "--backend":
            out += ["--backend", "openmp" if v == "omp" else v]
        else:
            out += [_CYCLE_FLAGS[a], v]
        i += 2
    return ["cycle_count", task, *out]


def _cycle_enum_cases(data: Path) -> list[tuple[str, str, int]]:
    d = data / "cycle_enum" / "cli"
    lines = (d / "cases.txt").read_text().splitlines()
    return [
        (f"c{i:02d}", line, int((d / f"c{i:02d}.status").read_text()))
        for i, line in enumerate(lines)
    ]


@pytest.mark.parametrize("index", range(19))
def test_cycle_count_prints_the_originals_output(
    capsys: pytest.CaptureFixture[str], data: Path, index: int
) -> None:
    name, line, status = _cycle_enum_cases(data)[index]
    argv = _translate_cycle_enum(line, data)
    if status != 0:
        # The original's error cases: dynG fails too where its rules agree (a bound below 2, more
        # deletions than edges, a malformed or missing file; c11, `--task update` without
        # --max-cycle-length, is a usage error, status 2, as every missing flag); the others are
        # no error in dynG (`--openmp-threads 0` is the OpenMP default) or are usage errors.
        if argv is not None and name in ("c11", "c12", "c14", "c15", "c16"):
            got, out, err = run(capsys, *argv)
            expected = 2 if name == "c11" else 1
            assert got == expected and out == "" and "dyng: error:" in err, (name, err)
            if name == "c11":
                assert "requires --max-length" in err
        return
    assert argv is not None, line
    if "--backend" in argv and argv[argv.index("--backend") + 1] == "openmp":
        if "openmp" not in BACKENDS:
            pytest.skip("no OpenMP backend")
    else:
        argv += ["--backend", "sequential"]
    got, out, err = run(capsys, *argv)
    assert got == 0, err
    assert out == (data / "cycle_enum" / "cli" / f"{name}.out").read_text(), (name, argv)
    if "--compare-recompute" in argv:
        assert "match=yes" in err


@pytest.mark.parametrize("backend", BACKENDS)
def test_cycle_count_update_from_batch_files(
    capsys: pytest.CaptureFixture[str], data: Path, tmp_path: Path, backend: str
) -> None:
    g = data / "cycle_enum" / "generator" / "graph300.txt"
    gen = ["--num-deletions", "50", "--num-insertions", "60", "--seed", "12345"]
    common = ["--graph", g, "--max-length", "5", "--backend", backend]
    s1, generated, _ = run(
        capsys, "cycle_count", "update", *common, *gen, "--write-batch", tmp_path / "b.txt"
    )
    s2, text, _ = run(capsys, "generate", "cycle_enum_batch", "--graph", g, *gen)
    assert s1 == 0 and s2 == 0
    assert (tmp_path / "b.txt").read_text() == text
    s3, from_file, _ = run(capsys, "cycle_count", "update", *common, "--batch", tmp_path / "b.txt")
    assert s3 == 0 and from_file == generated
    # the same batch as MOSP files (insert.txt, delete.txt)
    ins = [ln.split()[1:] for ln in text.splitlines() if ln.startswith("+")]
    dele = [ln.split()[1:] for ln in text.splitlines() if ln.startswith("-")]
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "insert.txt").write_text("".join(f"{u} {v}\n" for u, v in ins))
    (tmp_path / "m" / "delete.txt").write_text("".join(f"{u} {v}\n" for u, v in dele))
    s4, from_mosp, _ = run(capsys, "cycle_count", "update", *common, "--changes", tmp_path / "m")
    assert s4 == 0 and from_mosp == generated
    # ... and as a .dgt batch file
    dgt = tmp_path / "b.dgt"
    dgt.write_text(
        "%dgt 1\n%batch 0\n"
        + "".join(f"-e {u} {v}\n" for u, v in dele)
        + "".join(f"+e {u} {v}\n" for u, v in ins)
    )
    s6, from_dgt, err = run(capsys, "cycle_count", "update", *common, "--batch", dgt)
    assert s6 == 0 and from_dgt == generated, err
    # the recomputed histogram of the updated graph
    cg = dyng.io.read_edge_list(g, properties="cycle_enum_compatible")
    b = dyng.generators.legacy.cycle_enum_batch(cg, num_deletions=50, num_insertions=60, seed=12345)
    cg.apply(b)
    assert generated == dyng.io.histogram_csv(dyng.cycle_count.compute(cg, max_length=5))
    s5, _, err = run(capsys, "cycle_count", "update", *common, *gen, "--batch", tmp_path / "b.txt")
    assert s5 == 2 and "one batch" in err


def test_cycle_count_cuda_engine_flag_is_ignored_on_the_host(
    capsys: pytest.CaptureFixture[str], data: Path
) -> None:
    """--cuda-engine names every engine (dyng.cycle_count.Options.cuda_engine); a host backend
    ignores it, so the lean engine's limit does not apply there."""
    g = data / "cycle_enum" / "generator" / "graph300.txt"
    gen = ["--num-deletions", "50", "--num-insertions", "60", "--seed", "12345"]
    for backend in BACKENDS:
        common = ["cycle_count", "update", "--graph", g, *gen, "--backend", backend]
        for length in (5, 6):
            texts = set()
            for engine in ("automatic", "fused", "operators", "lean"):
                status, text, err = run(
                    capsys, *common, "--max-length", length, "--cuda-engine", engine
                )
                assert status == 0, err
                texts.add(text)
            assert len(texts) == 1, (backend, length)
    status, _, err = run(capsys, *common, "--max-length", 5, "--cuda-engine", "warp")
    assert status == 2 and "invalid choice" in err


@pytest.mark.gpu
@pytest.mark.skipif(
    not dyng.config()["backends"]["cuda"],
    reason="needs a CUDA plugin module and a visible CUDA device",
)
def test_cycle_count_runs_the_lean_engine_on_cuda(
    capsys: pytest.CaptureFixture[str], data: Path
) -> None:
    g = data / "cycle_enum" / "generator" / "graph300.txt"
    common = ["--graph", g, "--backend", "cuda"]
    for length in (3, 4, 5):
        texts = {}
        for engine in ("fused", "lean"):
            status, texts[engine], err = run(
                capsys, "cycle_count", "compute", *common, "--max-length", length,
                "--cuda-engine", engine,
            )  # fmt: skip
            assert status == 0, err
        before = texts["fused"]
        assert texts["lean"] == before
        for seed in (12345, 1, 2):
            gen = ["--num-deletions", "50", "--num-insertions", "60", "--seed", seed]
            for engine in ("fused", "lean"):
                status, texts[engine], err = run(
                    capsys, "cycle_count", "update", *common, *gen, "--max-length", length,
                    "--cuda-engine", engine, "--compare-recompute",
                )  # fmt: skip
                assert status == 0 and "match=yes" in err, err
            assert texts["lean"] == texts["fused"] != before, (seed, length)
    # The engine's limit, for the update and for the count, whose default has no bound.
    limit = "lean engine counts cycles of up to 5 vertices"
    for argv in (
        ["update", *common, *gen, "--max-length", 6],
        ["compute", *common, "--max-length", 6],
        ["compute", *common],
    ):
        status, text, err = run(capsys, "cycle_count", *argv, "--cuda-engine", "lean")
        assert status == 1 and text == "" and "dyng: error:" in err and limit in err, (argv, err)


def test_text_batch_errors(capsys: pytest.CaptureFixture[str], data: Path, tmp_path: Path) -> None:
    g = data / "cycle_enum" / "parser" / "reference_sample.txt"
    for text in ("* 1 2\n", "+ 1\n", "- 1 x\n"):
        (tmp_path / "bad.txt").write_text(text)
        status, _, err = run(
            capsys,
            "cycle_count",
            "update",
            "--graph",
            g,
            "--batch",
            tmp_path / "bad.txt",
            "--max-length",
            "3",
        )
        assert status == 1 and "bad.txt:1" in err, (text, err)
    (tmp_path / "far.txt").write_text(f"+ 0 {2**40}\n")
    status, _, err = run(
        capsys,
        "cycle_count",
        "update",
        "--graph",
        g,
        "--batch",
        tmp_path / "far.txt",
        "--max-length",
        "3",
    )
    assert status == 1 and "dyng: error:" in err  # range-checked, never narrowed


# -------------------------------------------------------------------------------------------------
# sssp and prep init / expected against mospPrep and mosp
# -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_sssp_compute_and_update_equal_mosp(
    capsys: pytest.CaptureFixture[str], data: Path, tmp_path: Path, backend: str
) -> None:
    cases = sssp_cases(data)
    assert len(cases) >= 30
    for name, inp, k in cases:
        expected = data / "mosp_sssp" / name
        graph = ["--graph", inp / "graphCsr", "--num-weights", k, "--backend", backend]
        out = tmp_path / name
        status, _, err = run(capsys, "sssp", "compute", *graph, "--out", out / "c", "--quiet")
        assert status == 0, (name, err)
        same_tree(out / "c", expected / "init")
        # from the original's initial trees (the `mosp` driver), then from computed trees
        for init in (["--init", expected / "init"], []):
            status, _, err = run(
                capsys,
                "sssp",
                "update",
                *graph,
                "--changes",
                inp,
                *init,
                "--out",
                out / "u",
                "--quiet",
            )
            assert status == 0, (name, err)
            same_tree(out / "u", expected / "updated")


def test_sssp_single_objective_and_types(
    capsys: pytest.CaptureFixture[str], data: Path, tmp_path: Path
) -> None:
    inp = data / "mosp_sssp" / "c2i_1" / "input"
    expected = data / "mosp_sssp" / "c2i_1"
    for types in (["--vertex-type", "int32", "--edge-type", "int64"], ["--vertex-type", "int64"]):
        out = tmp_path / "-".join(types)
        status, text, _ = run(
            capsys,
            "sssp",
            "update",
            "--graph",
            inp / "graphCsr",
            *types,
            "--insert",
            inp / "insert.txt",
            "--delete",
            inp / "delete.txt",
            "--objective",
            "2",
            "--delta",
            "3",
            "--out",
            out,
            "--write-graph",
            out / "g",
        )
        assert status == 0
        assert "obj2: invalidated" in text and "obj0" not in text
        assert sorted(p.name for p in out.iterdir()) == [
            "gColInd.txt",
            "gRowPtr.txt",
            "gValues.txt",
            "obj2",
        ]
        same_tree(out / "obj2", expected / "updated" / "obj2")
    applied = data / "mosp_graph_io" / "testCase9"
    status, _, _ = run(
        capsys,
        "sssp",
        "update",
        "--graph",
        applied / "graphCsr",
        "--changes",
        applied,
        "--out",
        tmp_path / "t9",
        "--write-graph",
        tmp_path / "t9" / "g",
        "--quiet",
    )
    assert status == 0
    for f in ("RowPtr", "ColInd", "Values"):
        want = (applied / "applied" / f"graphCsr{f}.txt").read_bytes()
        assert (tmp_path / "t9" / f"g{f}.txt").read_bytes() == want


def test_sssp_errors(capsys: pytest.CaptureFixture[str], data: Path, tmp_path: Path) -> None:
    inp = data / "mosp_sssp" / "c2i_0" / "input"
    status, _, err = run(capsys, "sssp", "update", "--graph", inp / "graphCsr", "--out", tmp_path)
    assert status == 2 and "a batch is required" in err
    status, _, err = run(
        capsys, "sssp", "compute", "--graph", inp / "graphCsr", "--source", 99, "--out", tmp_path
    )
    assert status == 1 and "--source 99 is out of range" in err
    status, _, err = run(
        capsys, "sssp", "compute", "--graph", tmp_path / "nothing", "--out", tmp_path
    )
    assert status == 1 and "dyng: error:" in err and "dyng: error: dyng:" not in err
    # Matrix Market input without integer weights: the hint names the command-line flags
    pattern = tmp_path / "p.mtx"
    pattern.write_text("%%MatrixMarket matrix coordinate pattern general\n3 3 2\n1 2\n2 3\n")
    real = tmp_path / "r.mtx"
    real.write_text("%%MatrixMarket matrix coordinate real general\n3 3 1\n1 2 0.5\n")
    for path in (pattern, real):
        status, _, err = run(capsys, "sssp", "compute", "--graph", path, "--out", tmp_path)
        assert status == 1 and "--random-weights MIN,MAX,SEED" in err, err
        assert "weights=" not in err and "matrix_market_weights" not in err, err
    status, _, _ = run(
        capsys,
        "sssp",
        "compute",
        "--graph",
        pattern,
        "--random-weights",
        "1,9,7",
        "--out",
        tmp_path / "ok",
    )
    assert status == 0


def test_sssp_help_describes_what_unset_flags_do(capsys: pytest.CaptureFixture[str]) -> None:
    for verb in ("compute", "update"):
        with pytest.raises(SystemExit):
            main(["sssp", verb, "--help"])
        out = capsys.readouterr().out
        assert "(default: every weight column, one tree each)" in out
        assert ("--validate-inputs" in out) == (verb == "update")


@pytest.mark.parametrize("backend", BACKENDS)
def test_prep_init_and_expected(
    capsys: pytest.CaptureFixture[str], data: Path, tmp_path: Path, backend: str
) -> None:
    for name, inp, k in sssp_cases(data):
        expected = data / "mosp_sssp" / name
        status, out, err = run(
            capsys, "prep", "init", inp / "graphCsr", tmp_path / name / "i", "-k", k,
            "--backend", backend,
        )  # fmt: skip
        assert status == 0, err
        assert out.splitlines()[-1].startswith("init done in ") and out.endswith("(rc=0)\n")
        assert out.count("dijkstra obj") == len(list((expected / "init").iterdir()))
        same_tree(tmp_path / name / "i", expected / "init")
        status, _, err = run(
            capsys, "prep", "expected", inp / "graphCsr", inp, tmp_path / name / "e", "-k", k,
            "--backend", backend,
        )  # fmt: skip
        assert status == 0, err
        same_tree(tmp_path / name / "e", expected / "updated")


# -------------------------------------------------------------------------------------------------
# prep mtx2csr, widen, cache, changes
# -------------------------------------------------------------------------------------------------


def _same_csr(a: Path | str, b: Path | str) -> None:
    for f in ("RowPtr", "ColInd", "Values"):
        assert Path(f"{a}{f}.txt").read_bytes() == Path(f"{b}{f}.txt").read_bytes(), f


@pytest.mark.parametrize(
    ("mtx", "args", "prefix", "report"),
    [
        ("m0_symmetric.mtx", (3, 1, 100, 12345), "m0_k3_seed12345_", "n=6 directed edges=14"),
        ("m1_general.mtx", (1, 1, 100, 12345), "m1_k1_seed12345_", "n=5 directed edges=9"),
        ("m1_general.mtx", (4, 1, 2**31 - 1, 7), "m1_k4_seed7_", "n=5 directed edges=9"),
    ],
)
def test_prep_mtx2csr(
    capsys: pytest.CaptureFixture[str],
    data: Path,
    tmp_path: Path,
    mtx: str,
    args: tuple[int, ...],
    prefix: str,
    report: str,
) -> None:
    d = data / "mosp_graph_io" / "mtx"
    status, out, _ = run(capsys, "prep", "mtx2csr", d / mtx, f"{tmp_path}/g_", *args)
    assert status == 0
    symmetric = int("symmetric" in mtx)
    assert out.splitlines()[0] == f"mtx2csr: {report} symmetric={symmetric}"
    _same_csr(f"{tmp_path}/g_", d / prefix)
    # dyng convert does the same
    rw = ",".join(str(x) for x in args[1:])
    status, _, _ = run(
        capsys, "convert", d / mtx, f"{tmp_path}/c_", "--to", "csr", "--num-weights", args[0],
        "--random-weights", rw,
    )  # fmt: skip
    assert status == 0
    _same_csr(f"{tmp_path}/c_", d / prefix)


@pytest.mark.parametrize(
    ("source", "args", "expected"),
    [
        ("m1_k1_seed12345_", (3, 1, 100, 9), "m1_k1_seed12345_widen_k3_seed9_"),
        ("m0_k3_seed12345_", (5, 1, 2**31 - 1, 4), "m0_k3_seed12345_widen_k5_seed4_"),
        ("m0_k3_seed12345_", (3, 1, 100, 4), "m0_k3_seed12345_"),  # K unchanged: a copy
    ],
)
def test_prep_widen(
    capsys: pytest.CaptureFixture[str],
    data: Path,
    tmp_path: Path,
    source: str,
    args: tuple[int, ...],
    expected: str,
) -> None:
    d = data / "mosp_graph_io" / "mtx"
    status, out, _ = run(capsys, "prep", "widen", d / source, f"{tmp_path}/w_", *args)
    assert status == 0 and out.startswith("widen done in ") and out.endswith("(rc=0)\n")
    _same_csr(f"{tmp_path}/w_", d / expected)


def test_prep_errors(capsys: pytest.CaptureFixture[str], data: Path, tmp_path: Path) -> None:
    d = data / "mosp_graph_io" / "mtx"
    status, out, err = run(
        capsys, "prep", "widen", d / "m0_k3_seed12345_", f"{tmp_path}/w_", 2, 1, 100, 4
    )
    assert status == 1 and "graph already has 3 objectives" in err and "(rc=1)" in out
    for bad in ((0, 1, 100, 1), (33, 1, 100, 1), (1, 0, 100, 1), (1, 50, 49, 1), ("x", 1, 2, 3)):
        status, _, err = run(capsys, "prep", "mtx2csr", d / "m1_general.mtx", tmp_path / "x", *bad)
        assert status == 2 and "must be an integer in" in err, bad
    status, _, _ = run(capsys, "prep", "changes", d / "m1_k1_seed12345_", tmp_path, "--bogus", 1)
    assert status == 2
    status, out, err = run(capsys, "prep", "init", tmp_path / "missing_", tmp_path / "o")
    assert status == 1 and "dyng: error:" in err and out.endswith("(rc=1)\n")


def _changes_cases(data: Path) -> list[tuple[str, list[str]]]:
    out = []
    for line in (data / "mosp_changes" / "cases.txt").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            name, *args = shlex.split(line)
            out.append((name, args))
    return out


def test_prep_changes_equal_mosp_prep(
    capsys: pytest.CaptureFixture[str], data: Path, tmp_path: Path
) -> None:
    graph = data / "mosp_changes" / "graph" / "graphCsr"
    cases = _changes_cases(data)
    assert len(cases) >= 10
    for name, args in cases:
        expected = data / "mosp_changes" / name
        status, out, err = run(capsys, "prep", "changes", graph, tmp_path / name, *args)
        assert status == 0, (name, err)
        for f in ("insert.txt", "delete.txt"):
            assert (tmp_path / name / f).read_bytes() == (expected / f).read_bytes(), (name, f)
        report = (expected / "report.txt").read_text().strip()
        assert out.splitlines()[0] == f"changes: {report}", name


def test_generate_mosp_changes(
    capsys: pytest.CaptureFixture[str], data: Path, tmp_path: Path
) -> None:
    graph = data / "mosp_changes" / "graph" / "graphCsr"
    # `mospPrep changes --mode targeted --changes 80 --ins 50 --seed 9 --local 5 --source 7
    # --safe` with the generator's argument names
    status, out, _ = run(
        capsys, "generate", "mosp_changes", "--graph", graph, "--mode", "targeted",
        "--num-changes", 80, "--insertion-percentage", 50, "--seed", 9, "--local-hops", 5,
        "--source", 7, "--safe-deletions", "--out", tmp_path,
    )  # fmt: skip
    assert status == 0
    expected = data / "mosp_changes" / "targeted_local_safe"
    for f in ("insert.txt", "delete.txt"):
        assert (tmp_path / f).read_bytes() == (expected / f).read_bytes(), f
    assert out.strip() == f"changes: {(expected / 'report.txt').read_text().strip()}"


def test_generate_cycle_enum_batch_equals_generate_batch(
    capsys: pytest.CaptureFixture[str], data: Path, tmp_path: Path
) -> None:
    d = data / "cycle_enum" / "generator"
    lines = (d / "cases.txt").read_text().splitlines()
    assert len(lines) == 22
    for i, line in enumerate(lines):
        file, dels, ins, seed, *window = line.split()
        argv = ["generate", "cycle_enum_batch", "--graph", d / file, "--num-deletions", dels]
        argv += ["--num-insertions", ins, "--seed", seed]
        if window:
            argv += ["--locality-window", window[0]]
        expected = (d / f"g{i:02d}.expected").read_text()
        status, out, err = run(capsys, *argv, "--out", tmp_path / "b.txt")
        if expected == "error\n":
            assert status == 1 and "dyng: error:" in err, line
            continue
        assert status == 0, (line, err)
        assert (tmp_path / "b.txt").read_text() == expected, line
        status, out, _ = run(capsys, *argv)
        assert status == 0 and out == expected


def _reference_mosp_prep() -> Path | None:
    scratch = Path(os.environ.get("DYNG_SCRATCH", Path.home() / "Projects" / "dyng-work"))
    exe = scratch / "ref" / "MOSP-OpenMP@c352151" / "unpatched" / "bin" / "mospPrep"
    return exe if exe.is_file() and os.access(exe, os.X_OK) else None


def test_prep_cache(capsys: pytest.CaptureFixture[str], data: Path, tmp_path: Path) -> None:
    src = data / "mosp_sssp" / "c2i_1" / "input"
    for f in ("RowPtr", "ColInd", "Values"):
        (tmp_path / f"graphCsr{f}.txt").write_bytes((src / f"graphCsr{f}.txt").read_bytes())
    prefix = f"{tmp_path}/graphCsr"
    status, out, _ = run(capsys, "prep", "cache", prefix, tmp_path / "c" / "dyng.bin")
    assert status == 0 and out.startswith("cache done in ")
    blob = (tmp_path / "c" / "dyng.bin").read_bytes()
    # MOSPCSR2 | identity length | identity | n, K (int32) | m (int64) | rowPtr | colInd | weights
    assert blob[:8] == CACHE_MAGIC
    (length,) = struct.unpack_from("<I", blob, 8)
    identity = blob[12 : 12 + length]
    assert identity == cache_identity(prefix)
    lines = identity.decode().splitlines()
    assert lines[0] == os.path.realpath(f"{prefix}RowPtr.txt") and len(lines) == 9
    n, k, m = struct.unpack_from("<iiq", blob, 12 + length)
    g = dyng.io.read_csr_triplet(prefix, properties="mosp_compatible")
    csr = g.to_csr()
    assert (n, k, m) == (g.num_vertices, g.num_weights, g.num_edges)
    body = np.frombuffer(blob, dtype="<i4", offset=12 + length + 16)
    assert body.size == n + 1 + m * (1 + k)
    assert body[: n + 1].tolist() == csr.row_ptr.tolist()
    assert body[n + 1 : n + 1 + m].tolist() == csr.col_ind.tolist()
    assert body[n + 1 + m :].tolist() == np.asarray(csr.weights).reshape(-1).tolist()
    ref = _reference_mosp_prep()
    if ref is None:
        pytest.skip("the reference mospPrep (parity/build_reference.sh) is not built here")
    subprocess.run(
        [str(ref), "cache", prefix, str(tmp_path / "c" / "orig.bin")],
        check=True,
        capture_output=True,
    )
    assert (tmp_path / "c" / "orig.bin").read_bytes() == blob


# -------------------------------------------------------------------------------------------------
# mosp against the `mosp` driver (the fixtures, the compat driver, the original when built)
# -------------------------------------------------------------------------------------------------


def mosp_cases(data: Path) -> list[tuple[str, Path, Path, int, str]]:
    """The preference cases of cpp/tests/data/mosp_combined: (name, input, init, K, Pref)."""
    out = []
    for line in (data / "mosp_combined" / "cases.txt").read_text().splitlines():
        name, inp, init, k, pref = line.split()
        out.append((name, data / inp, data / init, int(k), pref))
    return out


def _built(*candidates: Path) -> Path | None:
    for exe in candidates:
        if exe.is_file() and os.access(exe, os.X_OK):
            return exe
    return None


def _compat_mosp() -> Path | None:
    """dyng-compat-mosp of a build tree of this checkout (DYNG_COMPAT_MOSP wins)."""
    env = os.environ.get("DYNG_COMPAT_MOSP")
    if env:
        return _built(Path(env))
    root = Path(__file__).resolve().parents[2] / "build"
    return _built(
        *(root / p / "tools" / "compat" / "dyng-compat-mosp" for p in ("dev", "parity", "cpu-only"))
    )


def _reference_mosp() -> Path | None:
    scratch = Path(os.environ.get("DYNG_SCRATCH", Path.home() / "Projects" / "dyng-work"))
    return _built(scratch / "ref" / "MOSP-OpenMP@c352151" / "unpatched" / "bin" / "mosp")


@pytest.mark.parametrize("backend", BACKENDS)
def test_mosp_update_equals_the_originals_combined_files(
    capsys: pytest.CaptureFixture[str], data: Path, tmp_path: Path, backend: str
) -> None:
    cases = mosp_cases(data)
    assert len(cases) >= 8
    for name, inp, init, k, pref in cases:
        out = tmp_path / name
        status, text, err = run(
            capsys,
            "mosp",
            "update",
            "--graph",
            inp / "graphCsr",
            "--changes",
            inp,
            "--init",
            init,
            "--num-objectives",
            k,
            "--preferences",
            pref,
            "--out",
            out,
            "--backend",
            backend,
        )
        assert status == 0, (name, err)
        assert "combined: L=" in text and "update " in text
        same_tree(out / "combinedGraph", data / "mosp_combined" / name / "combined")
        assert sorted(p.name for p in out.iterdir()) == ["combinedGraph"] + [
            f"obj{i}" for i in range(k)
        ]


def test_mosp_update_equals_the_compat_driver(
    capsys: pytest.CaptureFixture[str], data: Path, tmp_path: Path
) -> None:
    """`dyng mosp update` writes the bytes of `dyng-compat-mosp --mosp` (the clone of MOSP's
    `mosp` driver that the parity harness checks against both originals on the golden corpus)
    on every committed case: the SOSP cases with the default preferences and the preference
    cases."""
    exe = _compat_mosp()
    if exe is None:
        pytest.skip("dyng-compat-mosp is not built in this checkout (build/dev, build/parity)")
    runs: list[tuple[str, list[object], list[object]]] = []
    for name, inp, k in sssp_cases(data):
        init = data / "mosp_sssp" / name / "init"
        common = ["--graph", inp / "graphCsr", "--changes", inp, "--init", init]
        runs.append((name, [*common, "--num-weights", k], [*common, "-k", k]))
    for name, inp, init, k, pref in mosp_cases(data):
        common = ["--graph", inp / "graphCsr", "--changes", inp, "--init", init]
        ours = [*common, "--num-objectives", k, "--preferences", pref]
        runs.append((name, ours, [*common, "-k", k, "--pref", pref]))
    for name, ours, theirs in runs:
        mine, clone = tmp_path / name / "dyng", tmp_path / name / "compat"
        status, _, err = run(
            capsys, "mosp", "update", *ours, "--out", mine, "--backend", "sequential", "--quiet"
        )
        assert status == 0, (name, err)
        subprocess.run(
            [str(exe), *map(str, theirs), "--mosp", "--out", str(clone), "--backend",
             "sequential", "--quiet"],
            check=True,
            capture_output=True,
        )  # fmt: skip
        same_tree(mine, clone)


def test_mosp_update_equals_the_original_mosp(
    capsys: pytest.CaptureFixture[str], data: Path, tmp_path: Path
) -> None:
    exe = _reference_mosp()
    if exe is None:
        pytest.skip("the reference mosp (parity/build_reference.sh) is not built here")
    for name, inp, init, k, pref in mosp_cases(data):
        common = ["--graph", inp / "graphCsr", "--changes", inp, "--init", init]
        mine, orig = tmp_path / name / "dyng", tmp_path / name / "orig"
        status, _, err = run(
            capsys, "mosp", "update", *common, "--num-objectives", k, "--preferences", pref,
            "--out", mine, "--quiet",
        )  # fmt: skip
        assert status == 0, (name, err)
        subprocess.run(
            [str(exe), *map(str, common), "-k", str(k), "--pref", pref, "--out", str(orig),
             "--quiet"],
            check=True,
            capture_output=True,
            env={**os.environ, "OMP_NUM_THREADS": "2"},
        )  # fmt: skip
        same_tree(mine, orig)


@pytest.mark.parametrize("backend", BACKENDS)
def test_mosp_compute_writes_the_trees_and_the_combined_files(
    capsys: pytest.CaptureFixture[str], data: Path, tmp_path: Path, backend: str
) -> None:
    for name, inp, k in sssp_cases(data)[:12]:
        out = tmp_path / name
        status, text, err = run(
            capsys, "mosp", "compute", "--graph", inp / "graphCsr", "--num-weights", k,
            "--out", out, "--backend", backend, "--preferences", ",".join(["2"] + ["1"] * (k - 1)),
        )  # fmt: skip
        assert status == 0, (name, err)
        assert text.startswith("compute ") and "combined: L=" in text
        # the K trees are the files of `mospPrep init`
        for i in range(k):
            same_tree(out / f"obj{i}", data / "mosp_sssp" / name / "init" / f"obj{i}")
        # the combined files: the reference combined graph, Dijkstra on it, the path costs
        g = dyng.io.read_csr_triplet(inp / "graphCsr", num_weights=k, properties="mosp_compatible")
        parents = [
            dyng.io.read_parents(out / f"obj{i}" / "SSSPTreeOriginal.txt", g.num_vertices)
            for i in range(k)
        ]
        c = dyng.testing.combined_graph(parents, 0, [2] + [1] * (k - 1))
        cg = dyng.Graph.from_csr(c.row_ptr, c.col_ind, c.weights)
        d, p = dyng.testing.dijkstra(cg, 0)
        want = tmp_path / name / "want"
        dyng.io.write_distances(want / "distancesCsr.txt", d)
        dyng.io.write_parents(want / "SSSPTreeCsr.txt", p)
        dyng.io.write_path_costs(want / "mospCosts.txt", dyng.testing.mosp_path_costs(g, p, 0))
        same_tree(out / "combinedGraph", want)


def test_mosp_options_and_errors(
    capsys: pytest.CaptureFixture[str], data: Path, tmp_path: Path
) -> None:
    name, inp, init, k, pref = mosp_cases(data)[0]
    common = ["--graph", inp / "graphCsr", "--changes", inp, "--init", init]
    status, _, _ = run(
        capsys, "mosp", "update", *common, "--no-compute-path-costs", "--out", tmp_path / "a",
        "--delta", 3, "--cuda-engine", "operators", "--no-validate-inputs", "--canonicalize",
        "--write-graph", tmp_path / "a" / "g",
    )  # fmt: skip
    assert status == 0
    assert sorted(p.name for p in (tmp_path / "a" / "combinedGraph").iterdir()) == [
        "SSSPTreeCsr.txt",
        "distancesCsr.txt",
    ]
    assert (tmp_path / "a" / "gRowPtr.txt").is_file()
    status, _, err = run(
        capsys, "mosp", "update", *common, "--preferences", "4,x", "--out", tmp_path
    )
    assert status == 2 and "comma-separated integers" in err
    status, _, err = run(
        capsys, "mosp", "update", *common, "--num-objectives", 9, "--out", tmp_path / "b"
    )
    assert status == 1 and "--num-objectives 9 is out of range" in err
    status, _, err = run(
        capsys, "mosp", "update", *common, "--preferences", "1,2", "--out", tmp_path / "c"
    )
    assert status == 1 and "dyng: error:" in err  # two preferences for three objectives
    status, _, err = run(capsys, "mosp", "update", "--graph", inp / "graphCsr", "--out", tmp_path)
    assert status == 2 and "a batch is required" in err
    status, _, err = run(
        capsys, "mosp", "compute", "--graph", inp / "graphCsr", "--source", 99, "--out", tmp_path
    )
    assert status == 1 and "--source 99 is out of range" in err


def test_mosp_help_describes_the_preferences(capsys: pytest.CaptureFixture[str]) -> None:
    for verb in ("compute", "update"):
        with pytest.raises(SystemExit):
            main(["mosp", verb, "--help"])
        out = capsys.readouterr().out
        assert "--preferences N1,..,NK" in out and "(default: all 1)" in out
        assert ("--validate-inputs" in out) == (verb == "update")


def test_sssp_cuda_engine_flag_takes_every_engine(
    capsys: pytest.CaptureFixture[str], data: Path, tmp_path: Path
) -> None:
    """--cuda-engine names every engine (dyng.sssp.Options.cuda_engine; ignored on the host
    backends, so the bytes are the same)."""
    inp = data / "mosp_sssp" / "c2i_1" / "input"
    for engine in ("automatic", "fused", "operators", "lean"):
        status, text, err = run(
            capsys, "sssp", "update", "--graph", inp / "graphCsr", "--changes", inp,
            "--cuda-engine", engine, "--out", tmp_path / engine,
        )  # fmt: skip
        assert status == 0, err
        same_tree(tmp_path / engine, data / "mosp_sssp" / "c2i_1" / "updated")
    status, _, err = run(
        capsys, "sssp", "compute", "--graph", inp / "graphCsr", "--cuda-engine", "warp",
        "--out", tmp_path / "x",
    )  # fmt: skip
    assert status == 2 and "invalid choice" in err


# -------------------------------------------------------------------------------------------------
# convert
# -------------------------------------------------------------------------------------------------


def test_convert_round_trips(
    capsys: pytest.CaptureFixture[str], data: Path, tmp_path: Path
) -> None:
    prefix = data / "mosp_sssp" / "c2i_1" / "input" / "graphCsr"
    status, out, _ = run(capsys, "convert", prefix, tmp_path / "g.txt")
    assert status == 0 and out.startswith("convert: csr -> edges:")
    status, _, _ = run(
        capsys, "convert", tmp_path / "g.txt", f"{tmp_path}/back_", "--to", "csr",
        "--num-weights", 3,
    )  # fmt: skip
    assert status == 0
    _same_csr(f"{tmp_path}/back_", prefix)
    status, _, _ = run(capsys, "convert", prefix, tmp_path / "g.mtx", "--weight-column", 1)
    assert status == 0
    g = dyng.io.read_csr_triplet(prefix)
    m = dyng.io.read_matrix_market(tmp_path / "g.mtx")
    src, dst, w = g.edges()
    ms, md, mw = m.edges()
    assert sorted(zip(src.tolist(), dst.tolist(), w[:, 1].tolist(), strict=True)) == sorted(
        zip(ms.tolist(), md.tolist(), mw[:, 0].tolist(), strict=True)
    )
    (tmp_path / "u.txt").write_text("0 1\n1 2\n")
    status, _, err = run(capsys, "convert", tmp_path / "u.txt", f"{tmp_path}/x_", "--to", "csr")
    assert status == 2 and "needs weights" in err


def test_every_flag_is_documented() -> None:
    """docs/api/cli.md mentions every flag of every command (the reference stays complete)."""
    doc = Path(__file__).resolve().parents[2] / "docs" / "api" / "cli.md"
    if not doc.is_file():
        pytest.skip("docs/api/cli.md is not in this tree")
    text = doc.read_text()

    def walk(parser: object) -> set[str]:
        out = set()
        for a in parser._actions:  # type: ignore[attr-defined]
            out |= {s for s in a.option_strings if s not in ("-h", "--help")}
            for sub in getattr(a, "choices", None) or {}:
                if a.__class__.__name__ == "_SubParsersAction":
                    out |= walk(a.choices[sub])
        return out

    import re

    def documented(flag: str) -> bool:
        if flag.startswith("--no-"):  # the negative form of a boolean flag
            flag = "--" + flag[len("--no-") :]
        return re.search(rf"(?<![\w-]){re.escape(flag)}(?![\w-])", text) is not None

    missing = sorted(f for f in walk(build_parser()) if not documented(f))
    assert not missing, f"flags missing from docs/api/cli.md: {missing}"


def test_a_backend_warning_is_shown_in_the_command_lines_form() -> None:
    # The console script (or `python -m`-style call of main()) prints the BackendWarning as
    # `dyng: warning: ...`, not with the path and line of the pip-generated wrapper.
    script = Path(sys.executable).parent / "dyng"
    argv = (
        [str(script), "config"]
        if script.is_file()
        else [
            sys.executable,
            "-c",
            "import sys; from dyng.cli import main; sys.exit(main())",
            "config",
        ]
    )
    env = {**os.environ, "DYNG_CPU_ONLY": "maybe"}
    out = subprocess.run(argv, capture_output=True, text=True, env=env, cwd=Path(__file__).parent)
    assert out.returncode == 0, out.stderr
    assert "dyng: warning: DYNG_CPU_ONLY='maybe' is ignored" in out.stderr, out.stderr
    assert "BackendWarning" not in out.stderr and "sys.exit(main())" not in out.stderr
