# SPDX-FileCopyrightText: 2026 The dynG Authors
# SPDX-License-Identifier: Apache-2.0
"""``cuda_engine="lean"`` in every algorithm that has the option (C++ ``dyng::engine::lean``).

The host backends ignore the name. On the cuda backend cycle_count has a lean engine (one that
stores no derived rows), and every other algorithm raises NotSupportedError from compute() and
update() before anything changes. The command line takes the name from the options' types.
"""

from __future__ import annotations

import dataclasses
import typing
from collections.abc import Callable
from types import ModuleType
from typing import Any

import dyng
import numpy as np
import pytest
from dyng._backend import native
from dyng.cli import main

ALGORITHMS: dict[str, ModuleType] = {
    "sssp": dyng.sssp,
    "mosp": dyng.mosp,
    "cycle_count": dyng.cycle_count,
    "triad_count": dyng.triad_count,
    "label_propagation": dyng.label_propagation,
    "hyper_sssp": dyng.hyper_sssp,
}
#: The algorithms without an OpenMP backend in 0.4.
SEQUENTIAL_ONLY = ("label_propagation", "hyper_sssp")
#: The algorithms that refuse the engine on the cuda backend.
WITHOUT_LEAN = tuple(name for name in ALGORITHMS if name != "cycle_count")

needs_cuda = pytest.mark.skipif(
    not dyng.config()["backends"]["cuda"],
    reason="needs a CUDA plugin module and a visible CUDA device",
)


def _small_graph(res: dyng.Resources) -> dyng.Graph:
    return dyng.Graph.from_edges(
        [0, 0, 1, 2, 2, 3, 3],
        [1, 2, 3, 1, 3, 0, 4],
        [[4, 1], [1, 5], [2, 2], [1, 1], [7, 1], [3, 3], [2, 6]],
        num_vertices=6,
        store_transposed=True,
        resources=res,
    )


def _small_batch() -> dyng.EdgeBatch:
    return dyng.EdgeBatch(
        insert=([4, 4, 0], [5, 0, 3], [[1, 1], [1, 2], [5, 1]]), delete=([2], [1])
    )


def _similarity_graph(res: dyng.Resources) -> dyng.Graph:
    g = dyng.Graph.with_capacity([2, 2, 4, 4, 2], resources=res)
    weights = np.array([0.9, 0.9, 0.6], np.float32)
    g.apply(
        dyng.EdgeBatch(
            insert=([0, 1, 2], [2, 3, 3], weights),
            insert_vertices=[0, 1, 2, 3],
            vertex_labels=[0, 1, -1, -1],
        )
    )
    return g


def _hypergraph(res: dyng.Resources, weights: list[int] | None = None, **kw: Any) -> Any:
    lists = [[0, 1], [1, 2, 3], [2, 3, 4], [4, 5, 6]]
    return dyng.Hypergraph.from_lists(lists, weights, num_vertices=8, resources=res, **kw)


#: name -> (the container on the resources, the batch, the positional and named arguments of
#: compute(), the arrays of a result).
Case = tuple[
    Callable[[dyng.Resources], Any],
    Callable[[], Any],
    tuple[Any, ...],
    dict[str, Any],
    Callable[[Any], list[Any]],
]
CASES: dict[str, Case] = {
    "sssp": (_small_graph, _small_batch, (0,), {}, lambda r: [r.distances, r.parents]),
    "mosp": (
        _small_graph,
        _small_batch,
        (0,),
        {},
        lambda r: [r.combined_distances, r.combined_parents, r.path_costs],
    ),
    "cycle_count": (_small_graph, _small_batch, (), {"max_length": 5}, lambda r: [r.counts]),
    "triad_count": (
        _hypergraph,
        lambda: dyng.HyperedgeBatch(
            insert_hyperedges=[[2, 5, 6], [0, 1, 4]], delete_hyperedges=[1]
        ),
        (),
        {},
        lambda r: [r.counts],
    ),
    "label_propagation": (
        _similarity_graph,
        lambda: dyng.EdgeBatch(
            insert=([4, 4], [2, 1], np.array([0.8, 0.7], np.float32)), insert_vertices=[4]
        ),
        ([0, 1], [0, 1]),
        {"similarity_threshold": 0.5, "update_schedule": "damped"},
        lambda r: [r.labels],
    ),
    "hyper_sssp": (
        lambda res: _hypergraph(res, [2, 4, 1, 3], storage="slack_csr", line_graph="slack_csr"),
        lambda: dyng.HyperedgeBatch(
            insert_hyperedges=[[1, 4, 7]], insert_weights=[1], delete_hyperedges=[1]
        ),
        (0,),
        {},
        lambda r: [r.hyperedge_distances, r.hyperedge_parents],
    ),
}


def _held(name: str, result: Any) -> list[Any]:
    """The arrays of a result as lists (copied to the host)."""
    arrays = CASES[name][4](result)  # dyng.Array, or NumPy for triad_count's counts
    return [(a.to_numpy(copy=True) if isinstance(a, dyng.Array) else a).tolist() for a in arrays]


def _compute(name: str, container: Any, engine: str) -> Any:
    _, _, args, kwargs, _ = CASES[name]
    return ALGORITHMS[name].compute(container, *args, cuda_engine=engine, **kwargs)


@pytest.mark.parametrize("name", ALGORITHMS)
def test_every_options_class_takes_lean(name: str) -> None:
    options = ALGORITHMS[name].Options
    assert options().cuda_engine == "automatic"  # the default stays
    opt = options(cuda_engine="lean")
    assert opt._to_native().cuda_engine == native.Engine.lean
    hint = typing.get_type_hints(options)["cuda_engine"]
    assert typing.get_args(hint) == ("automatic", "fused", "operators", "lean")
    with pytest.raises(dyng.InvalidArgumentError, match="cuda_engine"):
        dataclasses.replace(opt, cuda_engine="leaner")._to_native()


@pytest.mark.parametrize("name", ALGORITHMS)
def test_host_backends_ignore_lean(name: str, res: dyng.Resources) -> None:
    if name in SEQUENTIAL_ONLY and res.backend != "sequential":
        pytest.skip(f"{name} has no OpenMP backend in 0.4")
    make, batch, *_ = CASES[name]
    held: dict[str, list[Any]] = {}
    engines = set()
    for engine in ("automatic", "lean"):
        container = make(res)
        result = _compute(name, container, engine)
        assert result.options.cuda_engine == engine
        first = _held(name, result)
        stats = ALGORITHMS[name].update(container, batch(), result)
        engines.add(stats.engine_used)
        held[engine] = [first, _held(name, result)]
        assert held[engine][0] != held[engine][1]  # the batch changes the result
    assert held["lean"] == held["automatic"]
    assert len(engines) == 1 and engines != {"lean"}


@pytest.mark.gpu
@needs_cuda
def test_cuda_runs_the_lean_engine_of_cycle_count() -> None:
    held: dict[str, list[Any]] = {}
    for engine in ("fused", "lean"):
        container = _small_graph(dyng.Resources.cuda(0))
        result = dyng.cycle_count.compute(container, max_length=5, cuda_engine=engine)
        assert result.options.cuda_engine == engine
        first = _held("cycle_count", result)
        stats = dyng.cycle_count.update(container, _small_batch(), result)
        assert stats.engine_used == engine
        held[engine] = [first, _held("cycle_count", result)]
        assert first != held[engine][1]  # the batch changes the result
    assert held["lean"] == held["fused"]


@pytest.mark.gpu
@needs_cuda
@pytest.mark.parametrize("max_length", [2, 3, 4, 5])
def test_cuda_lean_counts_equal_the_fused_ones_after_every_batch(max_length: int) -> None:
    n, rng = 60, np.random.default_rng(max_length)
    src, dst = rng.integers(0, n, (2, 400), dtype=np.int32)  # with self-loops and duplicates
    held: dict[str, tuple[dyng.Graph, dyng.cycle_count.Result]] = {}
    for engine in ("fused", "lean"):
        g = dyng.Graph.from_edges(src, dst, num_vertices=n, resources=dyng.Resources.cuda(0))
        held[engine] = (g, dyng.cycle_count.compute(g, max_length=max_length, cuda_engine=engine))
    removed = added = 0
    for step in range(5):
        s, d = rng.integers(0, n, (2, 80), dtype=np.int32)
        old_src, old_dst, _ = held["fused"][0].edges()
        gone = rng.permutation(old_src.size)[:40]
        # Deletions of edges that are there and of some that are not, insertions of both kinds
        # too, and one insertion that brings a new vertex.
        batch = dyng.EdgeBatch(
            insert=(np.append(s[:60], n + step), np.append(d[:60], step)),
            delete=(np.append(old_src[gone], s[60:]), np.append(old_dst[gone], d[60:])),
        )
        stats = {e: dyng.cycle_count.update(g, batch, result) for e, (g, result) in held.items()}
        assert {e: s.engine_used for e, s in stats.items()} == {"fused": "fused", "lean": "lean"}
        assert dataclasses.replace(stats["lean"], engine_used="fused") == stats["fused"], step
        assert _held("cycle_count", held["lean"][1]) == _held("cycle_count", held["fused"][1]), step
        removed += stats["lean"].cycles_removed
        added += stats["lean"].cycles_added
    assert removed > 0 and added > 0  # the batches reach the cycles
    g, result = held["lean"]
    fresh = dyng.cycle_count.compute(g, max_length=max_length)
    assert _held("cycle_count", fresh) == _held("cycle_count", result)


@pytest.mark.gpu
@needs_cuda
def test_cuda_lean_needs_a_bound_on_a_larger_graph() -> None:
    # Without a bound the longest possible cycle has as many vertices as the graph.
    assert dyng.cycle_count.Options().max_length == -1
    container = _small_graph(dyng.Resources.cuda(0))
    with pytest.raises(dyng.NotSupportedError, match="lean engine counts cycles of up to 5 "):
        dyng.cycle_count.compute(container, cuda_engine="lean")
    result = dyng.cycle_count.compute(container)
    before = _held("cycle_count", result)
    result.set_options(cuda_engine="lean")
    with pytest.raises(dyng.NotSupportedError, match="cycle_count::update: .*use max_length <= 5"):
        dyng.cycle_count.update(container, _small_batch(), result)
    assert container.version == 0 and _held("cycle_count", result) == before
    # A triangle has no longer cycle, so it needs no bound.
    triangle = dyng.Graph.from_edges(
        [0, 1, 2], [1, 2, 0], num_vertices=3, resources=dyng.Resources.cuda(0)
    )
    result = dyng.cycle_count.compute(triangle, cuda_engine="lean")
    stats = dyng.cycle_count.update(triangle, dyng.EdgeBatch(insert=([1], [0])), result)
    assert stats.engine_used == "lean"
    assert (result.count(2), result.count(3), result.total) == (1, 1, 2)


@pytest.mark.gpu
@needs_cuda
def test_cuda_names_the_longest_length_of_the_lean_engine() -> None:
    container = _small_graph(dyng.Resources.cuda(0))
    with pytest.raises(dyng.NotSupportedError, match="lean engine counts cycles of up to 5 "):
        dyng.cycle_count.compute(container, max_length=6, cuda_engine="lean")
    result = dyng.cycle_count.compute(container, max_length=6, cuda_engine="automatic")
    before = _held("cycle_count", result)
    result.set_options(cuda_engine="lean")  # refused by the next update, not here
    with pytest.raises(dyng.NotSupportedError, match="cycle_count::update: .*engine::fused"):
        dyng.cycle_count.update(container, _small_batch(), result)
    assert container.version == 0 and _held("cycle_count", result) == before


@pytest.mark.gpu
@needs_cuda
@pytest.mark.parametrize("name", WITHOUT_LEAN)
def test_cuda_refuses_lean_before_anything_changes(name: str) -> None:
    make, batch, *_ = CASES[name]
    container = make(dyng.Resources.cuda(0))
    version = container.version
    with pytest.raises(dyng.NotSupportedError, match=f"{name}::compute: {name} has no lean engine"):
        _compute(name, container, "lean")
    result = _compute(name, container, "automatic")
    before = _held(name, result)
    result.set_options(cuda_engine="lean")  # refused by the next update, not here
    with pytest.raises(dyng.NotSupportedError, match=f"{name}::update: {name} has no lean engine"):
        ALGORITHMS[name].update(container, batch(), result)
    assert container.version == version and result.graph_version == version
    assert _held(name, result) == before
    result.set_options(cuda_engine="automatic")
    ALGORITHMS[name].update(container, batch(), result)
    assert container.version == version + 1
    fresh = _compute(name, container, "automatic")
    if name == "label_propagation":  # one fixed point, not bit for bit
        np.testing.assert_allclose(_held(name, result)[0], _held(name, fresh)[0], atol=1e-3)
    else:
        assert _held(name, result) == _held(name, fresh)


@pytest.mark.parametrize("name", ALGORITHMS)
@pytest.mark.parametrize("verb", ["compute", "update"])
def test_the_command_line_offers_lean(
    name: str, verb: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as stop:
        main([name, verb, "--help"])
    assert stop.value.code == 0
    assert "{automatic,fused,operators,lean}" in "".join(capsys.readouterr().out.split())
