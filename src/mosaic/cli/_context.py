"""Dataset context helpers for the CLI (the library analogue of a DB session).

The library takes an explicit ``--manifest <dataset.yaml>`` -- there is no
``MOSAIC_DATA_ROOT`` here (that is a mosaic-api concept). Heavy imports stay
lazy so ``--help`` and the read-only commands never pull in the feature/tracking
stacks.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from mosaic.cli._io import fail
from mosaic.user_paths import user_path

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset


def load_dataset(
    manifest: Path, *, read_only: bool = False, ensure_roots: bool = True
) -> "Dataset":
    """Load the dataset at *manifest*, reporting a failure as a clean exit.

    The opening itself is :func:`~mosaic.core.dataset.open_dataset`. What stays
    here is the presentation: a CLI reports a missing or unreadable manifest as
    a one-line message and a non-zero exit, not as a traceback.

    Args:
        manifest: The manifest file, or the directory holding it.
        read_only: Open without creating the declared root directories. Every
            verb that writes nothing passes it, and so does a dry run, so that
            reading a dataset leaves its tree unchanged.
        ensure_roots: Create the declared root directories. A verb that writes
            something other than the roots passes ``False`` to open the dataset
            without creating them and without declaring itself a read.
            ``read_only`` implies ``False``.
    """
    from mosaic.core.dataset import open_dataset

    # Every `--manifest` in the CLI arrives here, so this is the one place the
    # tilde is expanded. A shell expands an unquoted `~` itself, but not a quoted
    # one, and not one that reached the argument from a script or a config file.
    manifest = user_path(manifest)
    if not manifest.exists():
        fail(f"Manifest not found: {manifest}")
    try:
        return open_dataset(manifest, ensure_roots=ensure_roots and not read_only)
    except Exception as exc:  # noqa: BLE001 - surface any load failure cleanly
        fail(f"Failed to load dataset from {manifest}: {exc}")


@contextmanager
def displayed_reads() -> Generator[None]:
    """Hold display reads for the block, in a verb that shows the dataset.

    Inside it an index changed outside the generation fence is read as the file holds
    it, at once, where a verb that plans work waits for a record and refuses. Only a
    verb that decides nothing a later step relies on enters it: the inventory, the
    description, a summary, a status and the listings. A verb that opens the dataset
    read-only to plan, verify or measure does not.
    """
    from mosaic.core.pipeline.verified_view import display_reads

    with display_reads():
        yield


def after_batches_or_exit() -> tuple[str, ...]:
    """The batches ``MOSAIC_AFTER_BATCHES`` names, or exit 2 on a name that is no batch.

    A verb that plans a child of a batched parent reads the variable here before it
    opens the dataset, so that a bad name is a usage error rather than a traceback or
    an attempt with no terminal event.
    """
    from mosaic.core.pipeline.parent_commits import after_batches_from_environment

    try:
        return after_batches_from_environment()
    except ValueError as exc:
        fail(str(exc), code=2)


@contextmanager
def definitions_of(manifest: Path | None) -> Generator[None]:
    """Hold the definition scope of the dataset at *manifest* for the block.

    The dataset is opened read-only and the scope does not load definitions, so
    the block resolves each ``def:`` slug from its sidecar and imports no source.
    A caller's scope that disables definitions stays as it is. Without a manifest
    the block holds no scope of its own, and only the built-in features are known.

    Args:
        manifest: The manifest file, or the directory holding it, or ``None``.
    """
    if manifest is None:
        yield
        return
    from mosaic.core.pipeline.definitions.scope import definition_scope

    with definition_scope(load_dataset(manifest, read_only=True), load=False):
        yield


def run_log_dir_for(ds: "Dataset") -> Path:
    """Return the run-log directory for *ds* (``<dataset_root>/.mosaic/runs``).

    This is the append-only JSONL status/progress bridge that replaced the
    per-dataset ``.mosaic.db``. It is dataset-level (not under ``features/``), so
    it works for tracking-only datasets too.
    """
    from mosaic.core.pipeline.run_log import run_log_dir

    return run_log_dir(ds.base_dir)


def attempt_facts(ds: "Dataset", execution_id: str) -> dict[str, object]:
    """What an attempt's own run-log says it did, as CLI payload keys.

    An op that lost some entities but not all is ``partial``, not ``finished``:
    it exited 0, and saying ``finished`` would report a run that published
    nothing for those entries as a clean success. ``run_feature`` already
    reports this way; ops and trackers hardcoded the literal.

    Read from the run-log rather than returned by ``run_op``, whose ``-> str``
    is also called by mosaic-queue and mosaic-api -- and the log is the record
    that survives the queue giving the child's stderr to ``DEVNULL``.
    ``reduce_run_log`` already folds the ``entry_error`` and ``parents_dropped``
    events into ``entries_failed``. Nothing new is derived here.

    ``partial`` is deliberately **not** a terminal status and is absent from
    ``runlog.TERMINAL_STATUSES``: mosaic-api's sweeper treats that set as
    terminal and would reap a live run. It is a reporting word, computed here.

    ``cache_hit`` and ``entries_written`` ride the same one read. They were
    ``None`` and absent while nothing on the op path could know either: ``run_op``
    returns a bare ``run_id``, and widening that signature is not available --
    mosaic-queue and mosaic-api call it too. The reuse sites say so on the log
    instead, which is again the channel that survives DEVNULL.

    ``cache_hit`` is ``False`` for an attempt that made no claim. Silence and a
    denial are not the same thing, but no consumer of this payload can act on the
    difference, and a tri-state in a machine payload is a shape every reader would
    have to special-case.
    """
    from mosaic.runlog import attempt_outcome, read_run

    snapshot = read_run(run_log_dir_for(ds), execution_id)
    failed = int(snapshot["entries_failed"]) if snapshot else 0
    return {
        "status": attempt_outcome("finished", failed),
        "entries_failed": failed,
        "cache_hit": bool(snapshot["cache_hit"]) if snapshot else False,
        "entries_written": int(snapshot["entries_written"]) if snapshot else 0,
    }
