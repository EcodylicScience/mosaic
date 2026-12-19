"""The entries a conversion of tracks states before its first table.

A raw file that names no sequence is listed through the listing its conversion uses,
so the entries it states are the ones it converts. A promoted correction converts into
a variant of its own, which only the entries it covers owe a row in.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
import pytest
from pydantic import TypeAdapter

import mosaic.core.dataset as dataset_module
import mosaic.core.pipeline.staged_tables as staged_tables_module
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.pipeline.index_commit import (
    ROWS_BATCH_VARIABLE,
    forget_pending,
    read_index_frame,
)
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.staged_tables import TableCommitter
from mosaic.core.pipeline.tracks_index import TracksRowDraft, tracks_index_path
from mosaic.core.scope import Scope
from mosaic.core.track_converter import EntryHints
from mosaic.core.track_library.calms21 import Calms21Converter, Calms21Params
from mosaic.runlog import DroppedEntry, batch_commit_state
from mosaic.tracking import register_ops
from tests.helpers import (
    SLEAP_FORMAT,
    Killed,
    all_logged_events,
    calms21_dataset,
    commit,
    end_as_killed,
    execution_id,
    in_a_batch,
    index_sleap_import,
    sleap_imports,
    write_sleap_analysis_h5,
)

register_ops()

pytestmark = pytest.mark.usefixtures("on_a_local_disk")

ATTEMPT: Final = execution_id(81)
CALMS21: Final = "calms21_npy"

PAIRS: Final = TypeAdapter(list[dict[str, object]])

type Corrections = Mapping[str, Sequence[Entry]]


@pytest.fixture(autouse=True)
def no_held_records() -> None:
    forget_pending()


def stating(
    stated: list[tuple[list[Entry], Corrections]],
) -> Callable[[Sequence[Entry], Corrections], None]:
    """An ``on_expected`` that keeps what a conversion states."""

    def keep(entries: Sequence[Entry], corrections: Corrections) -> None:
        stated.append((list(entries), dict(corrections)))

    return keep


def multi_sequence_dataset(tmp_path: Path) -> Dataset:
    """A dataset of one CalMS21 file, which names no sequence and holds three."""
    return calms21_dataset(tmp_path, {"train": {"a": {"s1": 4, "s2": 3, "s3": 5}}})


# --- A file that names no sequence -------------------------------------------------


def test_a_file_that_names_no_sequence_states_the_entries_its_converter_lists(
    tmp_path: Path,
) -> None:
    ds = multi_sequence_dataset(tmp_path)
    stated: list[tuple[list[Entry], Corrections]] = []

    outcome = ds.convert_all_tracks(source_format=CALMS21, on_expected=stating(stated))

    assert stated == [([("train", "s1"), ("train", "s2"), ("train", "s3")], {})]
    assert outcome.converted == 3


def test_the_scope_of_a_conversion_narrows_the_entries_a_file_states(
    tmp_path: Path,
) -> None:
    ds = multi_sequence_dataset(tmp_path)
    stated: list[tuple[list[Entry], Corrections]] = []

    _ = ds.convert_all_tracks(
        source_format=CALMS21,
        scope=Scope(sequences=["s2"]),
        on_expected=stating(stated),
    )

    assert stated == [([("train", "s2")], {})]


def test_a_file_whose_listing_fails_states_no_entry_and_fails_under_its_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = multi_sequence_dataset(tmp_path)

    def unreadable(self: Calms21Converter, path: Path) -> list[tuple[str, str]]:
        del self
        msg = f"cannot list {path.name}"
        raise OSError(msg)

    monkeypatch.setattr(Calms21Converter, "enumerate_sequences", unreadable)
    stated: list[tuple[list[Entry], Corrections]] = []

    outcome = ds.convert_all_tracks(source_format=CALMS21, on_expected=stating(stated))

    assert stated == [([], {})]
    (failure,) = outcome.failures
    assert failure.key == "raw/train.npy"
    assert failure.entry is None
    assert failure.source == str(ds.base_dir / "raw" / "train.npy")


def test_the_listing_that_states_entries_is_the_one_that_converts_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = multi_sequence_dataset(tmp_path)
    listed = Calms21Converter.enumerate_sequences

    def without_the_last(self: Calms21Converter, path: Path) -> list[tuple[str, str]]:
        return listed(self, path)[:-1]

    monkeypatch.setattr(Calms21Converter, "enumerate_sequences", without_the_last)
    stated: list[tuple[list[Entry], Corrections]] = []

    outcome = ds.convert_all_tracks(source_format=CALMS21, on_expected=stating(stated))

    assert stated[0][0] == [("train", "s1"), ("train", "s2")]
    assert outcome.converted == len(stated[0][0])


def test_a_sequence_that_fails_in_a_file_of_several_names_the_file_it_came_from(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = multi_sequence_dataset(tmp_path)
    converted = Calms21Converter.convert

    def fails_on_s2(
        self: Calms21Converter, path: Path, params: Calms21Params, hints: EntryHints
    ) -> pd.DataFrame:
        if hints.sequence == "s2":
            msg = "unreadable sequence"
            raise ValueError(msg)
        return converted(self, path, params, hints)

    monkeypatch.setattr(Calms21Converter, "convert", fails_on_s2)

    outcome = ds.convert_all_tracks(source_format=CALMS21)

    (failure,) = outcome.failures
    assert failure.entry == ("train", "s2")
    assert failure.source == str(ds.base_dir / "raw" / "train.npy")
    assert outcome.converted == 2


# --- A promoted correction ---------------------------------------------------------


def corrected_dataset(tmp_path: Path) -> tuple[Dataset, str]:
    """Entries a and b with an upload each, and a promoted correction of b alone.

    Returns:
        The dataset and the variant the correction converts into.
    """
    ds, files = sleap_imports(tmp_path, "a", "b")
    correction = files["b"].with_name("corrected.rev1.h5")
    write_sleap_analysis_h5(
        correction, np.full((4, 1, 2, 2), 9.0), np.full((4, 1, 2), 0.9)
    )
    index_sleap_import(ds, correction, "b")
    return ds, ds.track_conversion_variant(SLEAP_FORMAT, None, correction=1)


def test_a_correction_states_the_entries_it_covers_beside_the_upload(
    tmp_path: Path,
) -> None:
    ds, variant = corrected_dataset(tmp_path)
    stated: list[tuple[list[Entry], Corrections]] = []

    _ = ds.convert_all_tracks(source_format=SLEAP_FORMAT, on_expected=stating(stated))

    assert stated == [([("g", "a"), ("g", "b")], {variant: [("g", "b")]})]


def rows_in_of(ds: Dataset, name: str) -> list[dict[str, object]]:
    """The pairs of attempt *name*'s declaration, as the run-log records them."""
    (declared,) = [
        event for event in all_logged_events(ds.base_dir, name) if "rows_in" in event
    ]
    return PAIRS.validate_python(declared["rows_in"])


def test_a_conversion_declares_the_upload_for_every_entry_and_a_correction_for_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, variant = corrected_dataset(tmp_path)
    in_a_batch(monkeypatch, ATTEMPT)

    upload = run_op(
        ds, "convert-tracks", {"source_format": SLEAP_FORMAT}, execution_id=ATTEMPT
    )

    declared = {pair["run_id"]: pair for pair in rows_in_of(ds, ATTEMPT)}
    assert set(declared) == {upload, variant}
    assert "entries" not in declared[upload]
    assert declared[variant]["entries"] == [["g", "b"]]


def rows_of_run(ds: Dataset, run_id: str) -> list[Entry]:
    """The entries the tracks index holds a row of *run_id* for, sorted."""
    frame = read_index_frame(tracks_index_path(ds))
    frame = frame[frame["run_id"] == run_id]
    return sorted(
        (str(group), str(sequence))
        for group, sequence in zip(frame["group"], frame["sequence"], strict=True)
    )


def test_a_completed_conversion_with_a_correction_drops_no_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, variant = corrected_dataset(tmp_path)
    in_a_batch(monkeypatch, ATTEMPT)

    upload = run_op(
        ds, "convert-tracks", {"source_format": SLEAP_FORMAT}, execution_id=ATTEMPT
    )

    state = batch_commit_state(ds.base_dir, ATTEMPT)
    assert (state.status, state.entries_dropped) == ("committed", ())
    assert rows_of_run(ds, upload) == [("g", "a"), ("g", "b")]
    assert rows_of_run(ds, variant) == [("g", "b")]


def test_a_conversion_killed_before_a_correction_row_drops_the_corrected_entry_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, variant = corrected_dataset(tmp_path)
    in_a_batch(monkeypatch, ATTEMPT)
    monkeypatch.setattr(
        dataset_module,
        "TableCommitter",
        functools.partial(TableCommitter, max_batch=1),
    )
    written = staged_tables_module.write_tracks_rows

    def kill_at_the_correction(
        target: Dataset, drafts: Sequence[TracksRowDraft]
    ) -> list[TracksRowDraft]:
        if any(draft.run_id == variant for draft in drafts):
            raise Killed
        return written(target, drafts)

    monkeypatch.setattr(
        staged_tables_module, "write_tracks_rows", kill_at_the_correction
    )

    with pytest.raises(Killed):
        _ = run_op(
            ds, "convert-tracks", {"source_format": SLEAP_FORMAT}, execution_id=ATTEMPT
        )

    end_as_killed(ds.base_dir, ATTEMPT)
    monkeypatch.delenv(ROWS_BATCH_VARIABLE)
    forget_pending()
    ran = commit(ds, [ATTEMPT], batch=ATTEMPT)

    assert ran.outcome.status == "finished"
    in_the_correction = [
        dropped for dropped in ran.outcome.entries_dropped if dropped.run_id == variant
    ]
    assert in_the_correction == [
        DroppedEntry("tracks/index.csv", variant, ("g", "b"), "row_lost")
    ]
