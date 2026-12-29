"""A child checks the outputs of its parents' fenced entries before it plans.

A commit lists the entries whose output two writers may have written (``fenced``). A
late rename after the commit's check can still replace such an output, so a child
reads each fenced entry of its parents once, whole, before it plans, and compares the
output with the digest its row records. A match is accepted at once. A mismatch, or an
output that is absent, is a failed input (``output_replaced``), final only once the
child has seen it for the visibility limit, because a freshly renamed output can read
stale on another host.

The tests run on a stepped clock, so a wait of the visibility limit costs no time.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from collections.abc import Callable
from typing import Concatenate, Final

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import entry_label, make_entry_key
from mosaic.core.pipeline.file_digest import output_digest
from mosaic.core.pipeline.index_commit import forget_pending
from mosaic.core.pipeline.index_csv import IndexCSV
from mosaic.core.pipeline.rename_history import record_rename
from mosaic.core.pipeline.parent_commits import await_parent_batches
from mosaic.core.pipeline.rows_file import Append, row_cells
from mosaic.core.pipeline.verified_view import VerifiedView
from mosaic.core.pipeline.visibility import (
    VISIBILITY_LIMIT_VARIABLE,
    directory_changes_allowed,
)
from mosaic.core.scope import Scope
from mosaic.tracking.frame_extraction.frame_runs import (
    FramesIndexRow,
    frames_claim_key,
    frames_index_path,
    frames_run_root,
)
from mosaic.runlog import DroppedEntry, commit_execution_id, run_log_path
from tests.helpers import (
    BATCH,
    S1,
    S2,
    Changing,
    Entry,
    ENTRY_INDEX,
    FencedRow,
    Fresh,
    SteppedClock,
    absent_until_changed,
    attempt,
    commit,
    entry_append,
    entry_end_line,
    entry_start_line,
    execution_id,
    expect_entries,
    key_of,
    make_dataset,
    put_directory,
    row_of,
    run_id_line,
    take_over_token,
    write_attempt,
    write_cameras,
    write_frames_run,
)
from tests.helpers import FENCED_INDEX as INDEX


LIMIT: Final = 30.0
TAKEN: Final = b"the output the row records"
LATE: Final = b"the resumed holder's rename"


@pytest.fixture(autouse=True)
def a_short_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, str(LIMIT))


@pytest.fixture(autouse=True)
def no_held_records() -> None:
    forget_pending()


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    return make_dataset(tmp_path)


def replaced(entry: Entry) -> DroppedEntry:
    return DroppedEntry(INDEX, "r", entry, "output_replaced")


def fenced_commit(
    ds: Dataset,
    entries: tuple[Entry, ...] = (S1,),
    *,
    fenced: tuple[Entry, ...] = (S1,),
    digests: dict[Entry, str] | None = None,
    index: str = INDEX,
) -> dict[Entry, Path]:
    """Commit one attempt that rowed *entries*, with a takeover token in each *fenced* one.

    Each output is a directory that holds :data:`TAKEN`, and its row records the digest
    of that listing unless *digests* names another.

    Returns:
        The output directory of each entry.
    """
    directories = {
        entry: put_directory(ds, entry, {"frames.bin": TAKEN}) for entry in entries
    }
    rows = [
        row_of(
            entry,
            (digests or {}).get(entry, output_digest(directories[entry])),
            name=key_of(entry),
        )
        for entry in entries
    ]
    written = attempt(ds, 1, rows, entries=entries, index=index)
    for entry in fenced:
        _ = take_over_token(directories[entry], execution_id(1))
    ran = commit(ds, [written])
    assert ran.outcome.status == "finished"
    return directories


def replace_late(directory: Path) -> None:
    """Rename another writer's bytes into the output, as a resumed holder does."""
    (directory / "frames.bin").write_bytes(LATE)


def restore(directory: Path) -> None:
    (directory / "frames.bin").write_bytes(TAKEN)


def check(
    ds: Dataset, clock: SteppedClock, *, scope: Scope | None = None
) -> tuple[DroppedEntry, ...]:
    """What a child of the batch reads as dropped, on *clock*."""
    return await_parent_batches(
        ds, [BATCH], scope=scope, clock=clock, sleep=clock.sleep
    )


def test_a_late_rename_after_the_commit_is_caught_by_the_child(ds: Dataset) -> None:
    directories = fenced_commit(ds)
    replace_late(directories[S1])
    clock = SteppedClock()

    assert check(ds, clock) == (replaced(S1),)


def test_a_match_is_accepted_at_once(ds: Dataset) -> None:
    _ = fenced_commit(ds)
    clock = SteppedClock()

    assert check(ds, clock) == ()
    assert clock.sleeps == []


def test_a_mismatch_is_final_only_after_the_visibility_limit(ds: Dataset) -> None:
    directories = fenced_commit(ds)
    replace_late(directories[S1])
    clock = SteppedClock()

    assert check(ds, clock) == (replaced(S1),)
    assert sum(clock.sleeps) >= LIMIT


def test_an_output_that_turns_fresh_within_the_limit_is_accepted(ds: Dataset) -> None:
    directories = fenced_commit(ds)
    replace_late(directories[S1])
    clock = Fresh(LIMIT / 2, lambda: restore(directories[S1]))

    assert check(ds, clock) == ()
    assert clock.now < LIMIT


def test_an_output_that_stays_absent_is_dropped_after_the_limit(ds: Dataset) -> None:
    directories = fenced_commit(ds)
    shutil.rmtree(directories[S1])
    clock = SteppedClock()

    assert check(ds, clock) == (replaced(S1),)
    assert sum(clock.sleeps) >= LIMIT


def test_an_output_that_keeps_changing_is_dropped_at_twice_the_limit(
    ds: Dataset,
) -> None:
    directories = fenced_commit(ds)
    directory = directories[S1]

    def another(number: int) -> None:
        (directory / "frames.bin").write_bytes(b"x" * number)

    clock = Changing(
        [(float(second), lambda s=second: another(s)) for second in range(1, 400)]
    )
    another(0)

    assert check(ds, clock) == (replaced(S1),)
    assert 2 * LIMIT <= clock.now <= 3 * LIMIT


def test_an_entry_that_is_not_fenced_is_not_checked(ds: Dataset) -> None:
    directories = fenced_commit(ds, fenced=())
    replace_late(directories[S1])
    clock = SteppedClock()

    assert check(ds, clock) == ()
    assert clock.sleeps == []


def test_only_the_fenced_entry_of_two_is_dropped(ds: Dataset) -> None:
    directories = fenced_commit(ds, (S1, S2), fenced=(S1,))
    replace_late(directories[S1])
    replace_late(directories[S2])

    assert check(ds, SteppedClock()) == (replaced(S1),)


def test_the_output_of_each_fenced_entry_is_judged_by_its_own_row(ds: Dataset) -> None:
    directories = fenced_commit(ds, (S1, S2), fenced=(S1, S2))
    replace_late(directories[S2])

    assert check(ds, SteppedClock()) == (replaced(S2),)


def test_a_fenced_entry_outside_the_childs_scope_is_not_read(ds: Dataset) -> None:
    directories = fenced_commit(ds, (S1, S2), fenced=(S1, S2))
    replace_late(directories[S1])
    replace_late(directories[S2])

    assert check(ds, SteppedClock(), scope=Scope(entries=[S2])) == (replaced(S2),)


def list_items_as_fenced(ds: Dataset, items: list[dict[str, object]]) -> None:
    """Make *items* the ``fenced`` list of the commit's terminal event."""
    log = run_log_path(ds.base_dir, commit_execution_id(BATCH))
    lines = log.read_text().splitlines()
    last = max(number for number, line in enumerate(lines) if '"finished"' in line)
    record = json.loads(lines[last])
    record["fenced"] = items
    lines[last] = json.dumps(record)
    _ = log.write_text("\n".join(lines) + "\n")


def list_as_fenced(ds: Dataset, entry: Entry, *, index: str = INDEX) -> None:
    """Add *entry* to the entries the commit's terminal event lists as fenced.

    A commit fences no entry whose row records no digest, so a commit that listed one
    is written by hand: a row from before digests were recorded, in an entry that a
    later commit of another batch fenced.
    """
    list_items_as_fenced(ds, [{"index": index, "run_id": "r", "entry": list(entry)}])


def test_an_entry_the_terminal_event_lists_is_checked_whatever_marked_it(
    ds: Dataset,
) -> None:
    directories = fenced_commit(ds, fenced=())
    list_as_fenced(ds, S1)
    replace_late(directories[S1])

    assert check(ds, SteppedClock()) == (replaced(S1),)


def recording_paths[**Arguments](
    verify: Callable[Concatenate[VerifiedView, Path, Arguments], pd.DataFrame],
    read: list[Path],
) -> Callable[Concatenate[VerifiedView, Path, Arguments], pd.DataFrame]:
    """*verify*, with the path of each index it reads added to *read*."""

    def verified(
        target: VerifiedView,
        path: Path,
        /,
        *args: Arguments.args,
        **kwargs: Arguments.kwargs,
    ) -> pd.DataFrame:
        read.append(path)
        return verify(target, path, *args, **kwargs)

    return verified


@pytest.mark.parametrize(
    "item",
    [
        {"run_id": "r", "entry": list(S1)},
        {"index": "", "run_id": "r", "entry": list(S1)},
    ],
    ids=["no-index", "empty-index"],
)
def test_a_listed_item_that_names_no_index_is_left_out(
    ds: Dataset,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    item: dict[str, object],
) -> None:
    directories = fenced_commit(ds, fenced=())
    list_items_as_fenced(ds, [item])
    replace_late(directories[S1])
    read: list[Path] = []
    monkeypatch.setattr(
        VerifiedView, "verify", recording_paths(VerifiedView.verify, read)
    )

    assert check(ds, SteppedClock()) == ()
    assert ds.base_dir not in read
    assert capsys.readouterr().err == ""


def test_a_row_without_a_digest_is_read_unchecked(ds: Dataset) -> None:
    directories = fenced_commit(ds, fenced=(), digests={S1: ""})
    list_as_fenced(ds, S1)
    replace_late(directories[S1])
    clock = SteppedClock()

    assert check(ds, clock) == ()
    assert clock.sleeps == []


def test_the_sizing_verbs_do_not_read_the_outputs(ds: Dataset) -> None:
    directories = fenced_commit(ds)
    replace_late(directories[S1])
    clock = SteppedClock()

    found = await_parent_batches(
        ds, [BATCH], accounting=False, clock=clock, sleep=clock.sleep
    )

    assert found == ()
    assert clock.sleeps == []


def test_the_child_names_a_replaced_output_on_standard_error(
    ds: Dataset, capsys: pytest.CaptureFixture[str]
) -> None:
    directories = fenced_commit(ds)
    replace_late(directories[S1])

    _ = check(ds, SteppedClock())

    assert "output_replaced" in capsys.readouterr().err


def with_null_digests[**Arguments](
    verify: Callable[Concatenate[VerifiedView, Arguments], pd.DataFrame],
) -> Callable[Concatenate[VerifiedView, Arguments], pd.DataFrame]:
    """*verify*, with every ``output_digest`` cell of the frame it returns null."""

    def verified(
        target: VerifiedView, /, *args: Arguments.args, **kwargs: Arguments.kwargs
    ) -> pd.DataFrame:
        frame = verify(target, *args, **kwargs)
        frame["output_digest"] = float("nan")
        return frame

    return verified


def test_a_null_digest_cell_is_read_unchecked(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    directories = fenced_commit(ds)
    replace_late(directories[S1])
    monkeypatch.setattr(VerifiedView, "verify", with_null_digests(VerifiedView.verify))
    clock = SteppedClock()

    assert check(ds, clock) == ()
    assert clock.sleeps == []


def entry_index_commit(ds: Dataset) -> None:
    """Commit one attempt that rows *S1* into an index with no output family."""
    _ = expect_entries(ds, [S1])
    written = write_attempt(
        ds.base_dir,
        BATCH,
        execution_id(1),
        [entry_append([S1])],
        entries=[(key_of(S1), True)],
        run_id="r",
    )
    assert commit(ds, [written]).outcome.status == "finished"


@pytest.mark.parametrize(
    "item",
    [
        {"index": ENTRY_INDEX, "entry": list(S1)},
        {"index": ENTRY_INDEX, "run_id": "", "entry": list(S1)},
    ],
    ids=["no-run", "empty-run"],
)
def test_a_listed_item_that_names_no_run_is_left_out(
    ds: Dataset, capsys: pytest.CaptureFixture[str], item: dict[str, object]
) -> None:
    entry_index_commit(ds)
    list_items_as_fenced(ds, [item])

    assert check(ds, SteppedClock()) == ()
    assert capsys.readouterr().err == ""


def test_an_index_with_no_output_family_is_named_not_skipped_silently(
    ds: Dataset, capsys: pytest.CaptureFixture[str]
) -> None:
    entry_index_commit(ds)
    list_as_fenced(ds, S1, index=ENTRY_INDEX)

    assert check(ds, SteppedClock()) == ()

    error = capsys.readouterr().err
    assert ENTRY_INDEX in error
    assert "fenced" in error
    assert "not checked" in error


def frames_commit(ds: Dataset) -> dict[str, Path]:
    """Commit the frames of two cameras of ``g/s1``, with a takeover in the front one.

    Returns:
        Each camera's directory of frames.
    """
    root = frames_run_root(ds, "uniform", "r")
    index = ds.relative_to_root(frames_index_path(ds, "uniform"))
    write_cameras(ds, {S1: ["front", "rear"]})
    directories: dict[str, Path] = {}
    rows: list[FramesIndexRow] = []
    lines: list[dict[str, object]] = [
        run_id_line("r", rows_in=[(index, "r")], generation=-1)
    ]
    for camera in ("front", "rear"):
        directory = root / make_entry_key(*S1) / camera
        write_frames_run(directory, {0: (4, 4), 1: (4, 4)})
        directories[camera] = directory
        rows.append(
            FramesIndexRow(
                run_id="r",
                method="uniform",
                group=S1[0],
                sequence=S1[1],
                camera=camera,
                abs_path=Path(ds.relative_to_root(directory)),
                video_abs_path="",
                params_hash="h",
                output_digest=output_digest(directory),
            )
        )
        label = entry_label((*S1, camera))
        lines += [entry_start_line(label), entry_end_line(label, rowed=True)]
    claim = root / frames_claim_key(*S1, "front")
    claim.mkdir(parents=True)
    _ = take_over_token(claim, execution_id(1))
    _ = expect_entries(ds, [S1])
    written = write_attempt(
        ds.base_dir,
        BATCH,
        execution_id(1),
        [Append(index=index, family="FramesIndexRow", cells=tuple(row_cells(rows)))],
        extra_lines=lines,
    )
    assert commit(ds, [written]).outcome.status == "finished"
    return directories


def test_a_frames_camera_that_a_takeover_fenced_is_checked_by_its_own_directory(
    ds: Dataset,
) -> None:
    directories = frames_commit(ds)
    (directories["front"] / "late.png").write_bytes(LATE)
    (directories["rear"] / "late.png").write_bytes(LATE)

    found = check(ds, SteppedClock())

    assert [(item.entry, item.reason) for item in found] == [
        ((*S1, "front"), "output_replaced")
    ]


def test_a_frames_camera_whose_directory_still_matches_is_accepted_at_once(
    ds: Dataset,
) -> None:
    _ = frames_commit(ds)
    clock = SteppedClock()

    assert check(ds, clock) == ()
    assert clock.sleeps == []


def test_a_fenced_output_directory_is_changed_before_it_is_judged(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file of the directory that this host does not see yet is waited for."""
    directories = fenced_commit(ds)
    changed = absent_until_changed(monkeypatch, directories[S1] / "frames.bin")
    clock = SteppedClock()

    with directory_changes_allowed(ds.base_dir):
        assert check(ds, clock) == ()

    assert directories[S1].resolve() in changed
    assert clock.now < LIMIT


# --- A parent renamed after its commit ----------------------------------------------

FEATURE_INDEX: Final = "features/fenced/index.csv"
TRACKER_INDEX: Final = "_tracking/trex/index.csv"


def renamed_commit(ds: Dataset, index: str) -> Path:
    """Commit a fenced output in *index*, then rename its run ``r`` to ``n``.

    A feature run takes its index with it. A tracks variant leaves the run index of
    its tracker under ``r``.

    Returns:
        The output directory.
    """
    directory = fenced_commit(ds, index=index)[S1]
    feature = index == FEATURE_INDEX
    if feature:
        keys = ["run_id", "group", "sequence"]
        moved = IndexCSV(ds.base_dir / index, FencedRow, dedup_keys=keys)
        assert moved.remap_run_id("r", "n")
    _ = record_rename(
        ds.base_dir,
        kind="features" if feature else "tracks",
        storage="fenced" if feature else "",
        old_run_id="r",
        new_run_id="n",
    )
    return directory


@pytest.mark.parametrize("index", [FEATURE_INDEX, TRACKER_INDEX])
def test_a_replaced_output_of_a_renamed_parent_is_reported_under_its_present_id(
    ds: Dataset, index: str
) -> None:
    replace_late(renamed_commit(ds, index))

    dropped = check(ds, SteppedClock())

    assert dropped == (DroppedEntry(index, "n", S1, "output_replaced"),)


@pytest.mark.parametrize("index", [FEATURE_INDEX, TRACKER_INDEX])
def test_a_matching_output_of_a_renamed_parent_is_accepted(
    ds: Dataset, index: str
) -> None:
    _ = renamed_commit(ds, index)
    clock = SteppedClock()

    assert check(ds, clock) == ()
    assert clock.sleeps == []
