"""A forked child takes a lock whatever another thread was doing at the fork.

``index_lock`` and the dataset lock each guard a registry with a mutex. A thread of
the parent that sits inside the guard when the process forks leaves the child a
guard that no thread of the child will ever release, so each module's fork hook
recreates it. The child of each test takes a lock fifty times over, while the
parent's thread churns through the same registry with a slow ``os.stat`` that keeps
it inside the guard at most forks.
"""

from __future__ import annotations

import sys
import textwrap

import pytest

from tests.helpers import run_fresh

_FORKING_PROGRAM = textwrap.dedent(
    """
    import os
    import sys
    import threading
    import time
    from pathlib import Path

    IMPORT

    root = Path(sys.argv[1])
    stop = threading.Event()
    churning = threading.Event()
    real_stat = os.stat


    def slow_stat(path, *args, **kwargs):
        # The stat of a lock file runs under the registry guard, so a slow one
        # keeps a parent thread inside the guard at most forks.
        if threading.current_thread().name == "churn" and str(path).endswith(".lock"):
            time.sleep(0.005)
        return real_stat(path, *args, **kwargs)


    os.stat = slow_stat


    def churn() -> None:
        count = 0
        while not stop.is_set():
            CHURN
            count += 1
            churning.set()


    worker = threading.Thread(target=churn, name="churn")
    worker.start()
    churning.wait(10)
    pids = []
    for number in range(50):
        time.sleep(0.003)
        pid = os.fork()
        if pid == 0:
            try:
                CHILD
            except BaseException:
                os._exit(1)
            os._exit(0)
        pids.append(pid)
    deadline = time.monotonic() + 10
    exited_cleanly = 0
    for pid in pids:
        while True:
            finished, status = os.waitpid(pid, os.WNOHANG)
            if finished:
                exited_cleanly += os.waitstatus_to_exitcode(status) == 0
                break
            if time.monotonic() > deadline:
                os.kill(pid, 9)
                os.waitpid(pid, 0)
                break
            time.sleep(0.01)
    stop.set()
    worker.join()
    print(exited_cleanly)
    """
)

_LOCKS = {
    "index_lock": (
        "from mosaic.core.pipeline.index_lock import index_lock",
        'with index_lock(root / "churn" / f"index{count}.csv"): pass',
        'with index_lock(root / "children" / f"index{number}.csv", timeout=5): pass',
    ),
    "dataset_lock": (
        "from mosaic.core.pipeline.dataset_lock import shared_dataset_lock",
        'with shared_dataset_lock(root / "churn" / f"set{count}", purpose="a"): pass',
        'with shared_dataset_lock(root / "kids" / f"set{number}", purpose="b"): pass',
    ),
}


@pytest.mark.skipif(sys.platform == "win32", reason="fork is POSIX")
@pytest.mark.parametrize("module", list(_LOCKS))
def test_a_child_can_take_a_lock_whatever_another_thread_was_doing_at_the_fork(
    tmp_path_factory: pytest.TempPathFactory, module: str
) -> None:
    """The registry guard is the child's own, never one a parent thread held at the fork."""
    statement, churn, child = _LOCKS[module]
    program = (
        _FORKING_PROGRAM.replace("IMPORT", statement)
        .replace("CHURN", churn)
        .replace("CHILD", child)
    )
    root = tmp_path_factory.mktemp("guard")

    assert run_fresh(program, args=[str(root)], timeout=60) == "50"
