# SPDX-FileCopyrightText: 2026 The dynG Authors
# SPDX-License-Identifier: Apache-2.0
"""Python threads that used a CUDA device end, whatever is under way on their stream (marker gpu;
ADR 0133).

With driver 590 a thread never ended if it had taken memory from a CUDA pool on its per-thread
default stream and work was under way there: ``join()`` waited for ever, or the interpreter did at
its end. Every program here runs in a process of its own with a time limit, because a thread that
hangs in the driver cannot be stopped. Every thread takes memory from the pool itself, because only
such a thread was at risk. In front of its last call, and again at its end, it puts fills of a large
array on its stream, through the driver's own interface. They take the device some milliseconds, so
with the wait no test depends on luck. (A host function that sleeps would be simpler, but a thread
that has put one on its stream ends with every version.)
"""

from __future__ import annotations

import os
import subprocess
import sys

import dyng
import pytest

_AVAILABLE = bool(dyng.config()["backends"]["cuda"])
if os.environ.get("DYNG_REQUIRE_CUDA", "") == "1" and not _AVAILABLE:
    raise RuntimeError(
        "DYNG_REQUIRE_CUDA=1, but the active module has no usable CUDA backend: "
        f"{dyng.config()['native_module']} ({dyng.config()['selection']})"
    )

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not _AVAILABLE, reason="needs a CUDA plugin module and a visible CUDA device"
    ),
]

_PROGRAM = """
import ctypes
import threading
from concurrent.futures import ThreadPoolExecutor

import dyng

driver = ctypes.CDLL("libcuda.so.1")
CU_STREAM_PER_THREAD = ctypes.c_void_p(2)
CUDA_ERROR_NOT_READY = 600
OWN_BYTES = ctypes.c_size_t(256 << 20)


def expect(status, what):
    assert status == 0, f"{what}: {status}"


def keep_the_stream_busy():
    expect(driver.cuCtxSetCurrent(context), "cuCtxSetCurrent")
    for value in range(16):
        expect(
            driver.cuMemsetD8Async(own, ctypes.c_ubyte(value), OWN_BYTES, CU_STREAM_PER_THREAD),
            "cuMemsetD8Async",
        )


res = dyng.Resources.cuda(0)
context = ctypes.c_void_p()
expect(driver.cuDevicePrimaryCtxRetain(ctypes.byref(context), 0), "cuDevicePrimaryCtxRetain")
expect(driver.cuCtxSetCurrent(context), "cuCtxSetCurrent")
own = ctypes.c_ulonglong()
expect(driver.cuMemAlloc_v2(ctypes.byref(own), OWN_BYTES), "cuMemAlloc")
storage, line_graph = STORAGE
h = dyng.Hypergraph.from_lists(
    [[i, i + 1] for i in range(30)], num_vertices=40, storage=storage, line_graph=line_graph,
    resources=res,
)
batches = [dyng.HyperedgeBatch(insert_hyperedges=[[i, i + 9]]) for i in range(24)]
errors = []
kept = []


def work(first):
    try:
        # Memory of the pool that this thread takes itself: a small batch may need none. It is kept,
        # because freeing a container may wait for the device.
        kept.append(dyng.Hypergraph.from_lists(
            [[0, 1], [1, 2]], num_vertices=3, storage=storage, line_graph=line_graph, resources=res
        ))
        h.apply(batches[first])
        keep_the_stream_busy()
        h.apply(batches[first + 1])
        assert driver.cuStreamQuery(CU_STREAM_PER_THREAD) == 0, "apply() left work under way"
        # Work of the caller's own, which nobody waits for.
        keep_the_stream_busy()
        assert driver.cuStreamQuery(CU_STREAM_PER_THREAD) == CUDA_ERROR_NOT_READY
    except BaseException as e:
        errors.append(e)


def run():
WAYS


run()
assert not errors, errors
h.check_integrity()
assert h.num_hyperedges == 30 + 24
print("all threads have ended")
"""

_WAYS = {
    "a thread for every call": """
    for i in range(0, 24, 2):
        t = threading.Thread(target=work, args=(i,))
        t.start()
        t.join()
""",
    "a pool that is shut down": """
    with ThreadPoolExecutor(4) as pool:
        for i in range(0, 24, 2):
            pool.submit(work, i)
""",
    "a pool that the interpreter ends": """
    pool = ThreadPoolExecutor(4)
    for f in [pool.submit(work, i) for i in range(0, 24, 2)]:
        f.result()
""",
}


@pytest.mark.parametrize("way", list(_WAYS))
@pytest.mark.parametrize("storage", [("slack_csr", "none"), ("escher", "sorted_merge")])
def test_threads_end(way: str, storage: tuple[str, str]) -> None:
    program = _PROGRAM.replace("WAYS", _WAYS[way]).replace("STORAGE", repr(storage))
    try:
        done = subprocess.run(
            [sys.executable, "-c", program],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except subprocess.TimeoutExpired as e:
        pytest.fail(f"{way}: the process does not end; it has printed {e.stdout!r}")
    assert done.returncode == 0, done.stderr
    assert "all threads have ended" in done.stdout
