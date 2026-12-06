"""Two runs over one entry, with the first held at a seam while the second starts.

An export writes for a long time, so two runs overlap whenever a second starts
before the first has published. A test holds the first at a seam inside its write,
starts the second, waits for the second to report that it is waiting for the
first, and then lets the first go.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import pytest

__all__ = ["GatedSeam", "OverlappingRuns", "hold_first_call", "run_overlapping"]

_WAIT_SECONDS = 60.0


class GatedSeam:
    """A call that holds its first caller until the test releases it.

    Attributes:
        entered: Set once the first caller has reached the seam.
        release: Set by the test to let the first caller on.
    """

    def __init__(self) -> None:
        self.entered: threading.Event = threading.Event()
        self.release: threading.Event = threading.Event()
        self._lock: threading.Lock = threading.Lock()
        self._calls = 0

    @property
    def calls(self) -> int:
        """How many times the seam was reached."""
        return self._calls

    def reach(self) -> None:
        """Pass the seam. The first caller waits here until released."""
        with self._lock:
            self._calls += 1
            first = self._calls == 1
        if first:
            self.entered.set()
            assert self.release.wait(_WAIT_SECONDS), "the first run was never released"


def hold_first_call[**P, R](real: Callable[P, R], seam: GatedSeam) -> Callable[P, R]:
    """Return *real* with the first call to it held at *seam* before it runs."""

    def held(*args: P.args, **kwargs: P.kwargs) -> R:
        seam.reach()
        return real(*args, **kwargs)

    return held


@dataclass(frozen=True)
class OverlappingRuns:
    """How two overlapping runs ended.

    Attributes:
        first: The error the first run raised, or ``None`` when it returned.
        second: The error the second run raised, or ``None`` when it returned.
        stderr: What the runs printed to standard error until the first was
            released.
    """

    first: BaseException | None
    second: BaseException | None
    stderr: str


def run_overlapping(
    seam: GatedSeam,
    first: Callable[[], object],
    second: Callable[[], object],
    capsys: pytest.CaptureFixture[str],
) -> OverlappingRuns:
    """Run *first* to *seam*, start *second*, and release *first* once *second* waits.

    *second* is given until it prints that it is waiting, or until it ends, which
    is what a run that takes no claim does. Either way *first* is then released
    and both are joined.
    """
    with ThreadPoolExecutor(max_workers=2) as pool:
        first_future = pool.submit(first)
        assert seam.entered.wait(_WAIT_SECONDS), "the first run never reached the seam"
        second_future = pool.submit(second)
        stderr = ""
        deadline = time.monotonic() + _WAIT_SECONDS
        while (
            not second_future.done()
            and "waiting" not in stderr
            and time.monotonic() < deadline
        ):
            stderr += capsys.readouterr().err
            time.sleep(0.02)
        seam.release.set()
        return OverlappingRuns(
            first=first_future.exception(),
            second=second_future.exception(),
            stderr=stderr,
        )
