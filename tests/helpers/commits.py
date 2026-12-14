"""A commit of a batch run on a stepped clock, and the ids of the attempts it commits.

:func:`commit` runs :func:`~mosaic.core.pipeline.commit.commit_batch` over the
attempts that :func:`~tests.helpers.batch_attempts.write_attempt` wrote, so a wait of
the visibility limit costs no time. :func:`kill_at` kills the commit at one operation
of its view.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.commit import CommitOutcome, commit_batch
from mosaic.core.pipeline.visibility import OS_VIEW
from tests.helpers.batch_attempts import WrittenAttempt
from tests.helpers.generations import Killed, wall_clock_of
from tests.helpers.shared_fs import RecordingView, SteppedClock

__all__ = [
    "BATCH",
    "Ran",
    "commit",
    "execution_id",
    "kill_at",
]

BATCH: Final = "array-9001"
"""The batch that :func:`commit` commits unless a test names another."""


def execution_id(number: int) -> str:
    """The id of the *number*-th attempt of a test."""
    return f"01J0000000000000000000{number:04d}"


@dataclass(slots=True)
class Ran:
    """A commit and what a test watches of it."""

    outcome: CommitOutcome
    clock: SteppedClock
    link_times: list[float]
    """The time of each generation record the commit linked, after record 0."""


def commit(
    ds: Dataset,
    attempts: Sequence[WrittenAttempt | str],
    *,
    batch: str = BATCH,
    view: RecordingView | None = None,
    hook: Callable[[str, Path], None] | None = None,
    clock: SteppedClock | None = None,
) -> Ran:
    """Run the commit of *batch* over *attempts* on a stepped clock."""
    stepped = clock or SteppedClock()
    watched = view or RecordingView(OS_VIEW)
    link_times: list[float] = []

    def watch(operation: str, path: Path) -> None:
        if (
            operation == "link"
            and path.parent.parent.name == "index-generations"
            and path.name != "0.json"
        ):
            link_times.append(stepped.now)
        if hook is not None:
            hook(operation, path)

    watched.hook = watch
    names = [
        item.execution_id if isinstance(item, WrittenAttempt) else item
        for item in attempts
    ]
    outcome = commit_batch(
        ds,
        batch,
        names,
        view=watched,
        clock=stepped,
        sleep=stepped.sleep,
        wall_clock=wall_clock_of(stepped),
    )
    return Ran(outcome, stepped, link_times)


def kill_at(
    operation: str, name: str, *, directory: Path | None = None
) -> Callable[[str, Path], None]:
    """A hook that kills the commit at the first *operation* on a path called *name*."""

    def hook(seen: str, path: Path) -> None:
        if (
            seen == operation
            and path.name == name
            and (directory is None or path.parent == directory)
        ):
            raise Killed

    return hook
