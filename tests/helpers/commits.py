"""A commit of a batch run on a stepped clock, and the ids of the attempts it commits.

:func:`commit` runs :func:`~mosaic.core.pipeline.commit.commit_batch` over the
attempts that :func:`~tests.helpers.batch_attempts.write_attempt` wrote, and
:func:`commit_expecting` runs :func:`~mosaic.core.pipeline.commit.commit_tasks` over a
batch's tasks, so a wait of the visibility limit costs no time. :func:`kill_at` kills
the commit at one operation of its view. :func:`hold_commit_claim` takes the claim on a
batch's commit as a live process of another host, and :func:`write_commit_log` writes
the commit run-log that a commit of another process left, event by event.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.commit import (
    CommitOutcome,
    commit_batch,
    commit_claim_directory,
    commit_tasks,
)
from mosaic.core.pipeline.markers import new_inflight, write_inflight
from mosaic.core.pipeline.visibility import OS_VIEW
from mosaic.runlog import DroppedEntry, commit_execution_id
from tests.helpers.batch_attempts import LONG_AGO, WrittenAttempt, write_run_log
from tests.helpers.generations import Killed, wall_clock_of
from tests.helpers.shared_fs import RecordingView, SteppedClock

__all__ = [
    "BATCH",
    "Ran",
    "commit",
    "commit_expecting",
    "execution_id",
    "hold_commit_claim",
    "kill_at",
    "write_commit_log",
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


def _stepped(
    view: RecordingView | None,
    hook: Callable[[str, Path], None] | None,
    clock: SteppedClock | None,
) -> tuple[SteppedClock, RecordingView, list[float]]:
    """The clock and view of a commit, and the list that gets each generation's time."""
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
    return stepped, watched, link_times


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
    stepped, watched, link_times = _stepped(view, hook, clock)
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


def commit_expecting(
    ds: Dataset,
    tasks: int,
    *,
    batch: str = BATCH,
    view: RecordingView | None = None,
    hook: Callable[[str, Path], None] | None = None,
    clock: SteppedClock | None = None,
    on_sleep: Callable[[SteppedClock], None] | None = None,
) -> Ran:
    """Run the commit of the first *tasks* tasks of *batch* on a stepped clock.

    Args:
        ds: The dataset.
        tasks: How many tasks the batch has.
        batch: The batch.
        view: The view the commit reads through.
        hook: Called with each operation of the view and its path.
        clock: The clock to step, a fresh one by default.
        on_sleep: Called with the clock after each of the commit's sleeps, so a test
            can write an attempt as time passes.
    """
    stepped, watched, link_times = _stepped(view, hook, clock)

    def sleep(seconds: float) -> None:
        stepped.sleep(seconds)
        if on_sleep is not None:
            on_sleep(stepped)

    outcome = commit_tasks(
        ds,
        batch,
        tasks,
        view=watched,
        clock=stepped,
        sleep=sleep,
        wall_clock=wall_clock_of(stepped),
    )
    return Ran(outcome, stepped, link_times)


def hold_commit_claim(
    base_dir: Path, batch: str = BATCH, *, expires_at: str | None = None
) -> Path:
    """Take the claim on the commit of *batch* as a live process of another host.

    Args:
        base_dir: The dataset root.
        batch: The batch.
        expires_at: When the claim lapses, in ISO form. By default it lasts ten
            minutes from now.

    Returns:
        The claim's directory.
    """
    directory = commit_claim_directory(base_dir, batch)
    marker = new_inflight(
        execution_id=execution_id(900),
        host="another-host",
        pid=77,
        phase=None,
        idle_seconds=600.0,
    )
    if expires_at is not None:
        marker = marker.model_copy(update={"expires_at": expires_at})
    write_inflight(directory, marker)
    return directory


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


def write_commit_log(
    base_dir: Path,
    batch: str,
    *events: str,
    generations: Mapping[str, int] | None = None,
    dropped: Sequence[DroppedEntry] = (),
) -> Path:
    """Append the named events to the commit run-log of *batch*, and return its path.

    Each name is an event: ``started``, ``committed``, ``finished``, ``failed`` or
    ``commit_given_up``. A ``committed`` event reports *generations* and *dropped*.
    The lines append to a log that exists, as a commit placed again does.
    """
    lines: list[dict[str, object]] = []
    for name in events:
        line: dict[str, object] = {"t": LONG_AGO, "ev": name}
        if name == "committed":
            line["attempts"] = []
            line["generations"] = dict(generations or {})
            line["entries_dropped"] = [
                {"index": item.index, "run_id": item.run_id, "entry": list(item.entry)}
                for item in dropped
            ]
        elif name == "commit_given_up":
            line["reason"] = "placed again too often"
        lines.append(line)
    return write_run_log(base_dir, commit_execution_id(batch), lines)
