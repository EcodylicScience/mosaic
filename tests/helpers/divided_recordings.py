"""A recording cut into members on one frame axis, and an upstream run over it.

``divided_recording`` writes one continuous group whose members share a frame
axis, each with its tracks table and, by default, its division record. Cutting
the same total rows into twice the members gives the same rows under other
member boundaries. ``write_upstream`` writes a stand-in upstream feature run over
the members: its rows carry ``frame``, ``id`` and two payload columns that the
frame and the id alone set, and its ``params.json`` records which members the
run was asked for, so a test can leave a member unasked or asked and not held.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.helpers import make_entry_key
from mosaic.core.pipeline.index import FeatureIndexRow, feature_index
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.tracks_index import backfill_frame_extents
from mosaic.core.pipeline.types import Result
from mosaic.core.recording import OrderFacts
from tests.helpers.datasets import make_dataset
from tests.helpers.tracks import add_track_sequences

__all__ = [
    "RECORDING_GROUP",
    "UPSTREAM_FEATURE",
    "UPSTREAM_RUN",
    "DividedRecording",
    "add_member",
    "divided_recording",
    "blank_signal",
    "drop_individual_rows",
    "doubled_signal",
    "fill_break",
    "join_stores",
    "record_compositions",
    "recompose",
    "store_by_individual",
    "upstream_file",
    "write_signal_tracks",
    "write_upstream",
]

RECORDING_GROUP: Final = "rec"
"""The continuous group that :func:`divided_recording` declares."""

UPSTREAM_FEATURE: Final = "payload"
"""The storage name of the stand-in upstream feature."""

VARIANT: Final = "convert-tracks.0.1-aaaaaaaaaa"
"""The tracks variant that :func:`record_compositions` gives the members' rows."""

UPSTREAM_RUN: Final = "v1-aaaaaaaaaa"
"""The run id that :func:`write_upstream` gives its run by default."""


@dataclass(frozen=True, slots=True)
class DividedRecording:
    """A dataset that holds one recording cut into members.

    Attributes:
        ds: The dataset, whose continuous group is ``RECORDING_GROUP``.
        sequences: The members' sequence names, in recording order.
        first_frames: The first frame of each member on the shared frame axis.
        rows_per_member: The frames of each member.
        n_ids: The individuals in every frame.
        group: The members' group, ``RECORDING_GROUP`` unless a test lays an
            undivided entry beside the recording.
        division: The division record of each member, which the dataset reads, or
            ``None`` for a recording written without division records. A test
            that changes a record changes this mapping.
    """

    ds: Dataset
    sequences: tuple[str, ...]
    first_frames: tuple[int, ...]
    rows_per_member: int
    n_ids: int
    group: str = RECORDING_GROUP
    division: dict[Entry, OrderFacts] | None = None

    @property
    def entries(self) -> tuple[Entry, ...]:
        """The members' ``(group, sequence)`` in recording order."""
        return tuple((self.group, sequence) for sequence in self.sequences)

    def entry(self, position: int) -> Entry:
        """Return the member at *position* of the recording."""
        return self.entries[position]


def divided_recording(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    members: int = 4,
    total_rows: int = 40,
    n_ids: int = 2,
    breaks_before: Collection[int] = (),
    boundaries_before: Collection[int] = (),
    division_records: bool = True,
    sequences: Sequence[str] | None = None,
    group: str = RECORDING_GROUP,
    ds: Dataset | None = None,
    continuous_groups: Sequence[str] | None = None,
) -> DividedRecording:
    """Write a recording of *total_rows* frames cut into *members* members.

    Member ``k`` starts at frame ``k * total_rows // members`` on a frame axis
    that every member shares, so cutting the same *total_rows* into twice the
    members writes the same rows under other boundaries.

    Args:
        root: The dataset's directory.
        monkeypatch: Gives the dataset its division records, which the media index
            would otherwise hold.
        members: The number of members, which divides *total_rows*.
        total_rows: The recording's frames.
        n_ids: The individuals in every frame.
        breaks_before: The positions of the members that follow a gap. The
            member's frames and every later member's shift by one frame length
            so that the frame axis holds the gap, and its division record says
            so.
        boundaries_before: The positions of the members that follow a store
            boundary: their division records say that a gap precedes them, and
            their frames continue the member before without a shift.
        division_records: Whether each member has a division record. Without
            one the members are ordered by their tracks' first frame.
        sequences: The members' names in recording order, ``s00``, ``s01``, ...
            by default.
        group: The recording's continuous group.
        ds: A dataset that already holds another recording, which this one is
            written beside. A new dataset under *root* when ``None``.
        continuous_groups: The groups the dataset declares continuous, *group*
            alone by default. A second recording names both.

    Returns:
        The recording.
    """
    assert total_rows % members == 0
    rows = total_rows // members
    names = (
        tuple(sequences)
        if sequences is not None
        else tuple(f"s{position:02d}" for position in range(members))
    )
    assert len(names) == members
    breaks = set(breaks_before)
    boundaries = set(boundaries_before)
    first_frames: list[int] = []
    shift = 0
    for position in range(members):
        if position in breaks:
            shift += rows
        first_frames.append(position * rows + shift)
    facts = {
        (group, name): OrderFacts(
            first_frame=first,
            frame_count=rows,
            follows_gap=position in breaks or position in boundaries,
        )
        for position, (name, first) in enumerate(zip(names, first_frames, strict=True))
    }
    earlier = None if ds is None else ds.division_facts
    ds = make_dataset(root) if ds is None else ds
    for name, first in zip(names, first_frames, strict=True):
        add_track_sequences(
            ds, (group, name), n_rows=rows, n_ids=n_ids, start_frame=first
        )
    _ = backfill_frame_extents(ds)
    ds.set_continuous_groups(
        [group] if continuous_groups is None else list(continuous_groups)
    )
    if division_records:

        def division_facts(entries: Iterable[Entry]) -> dict[Entry, OrderFacts]:
            entries = list(entries)
            found = {} if earlier is None else dict(earlier(entries))
            found.update({entry: facts[entry] for entry in entries if entry in facts})
            return found

        monkeypatch.setattr(ds, "division_facts", division_facts)
    return DividedRecording(
        ds=ds,
        sequences=names,
        first_frames=tuple(first_frames),
        rows_per_member=rows,
        n_ids=n_ids,
        group=group,
        division=facts if division_records else None,
    )


def _upstream_rows(
    entry: Entry, first_frame: int, rows: int, n_ids: int
) -> pd.DataFrame:
    """The stand-in upstream's rows: the payload is set by the frame and the id."""
    frame = np.repeat(np.arange(first_frame, first_frame + rows, dtype=np.int64), n_ids)
    identity = np.tile(np.arange(n_ids, dtype=np.int64), rows)
    return pd.DataFrame(
        {
            "frame": frame,
            "id": identity,
            "group": entry[0],
            "sequence": entry[1],
            "payload_a": frame * 0.5 + identity,
            "payload_b": np.sqrt(frame.astype(np.float64)) - identity,
        }
    )


def write_upstream(
    recording: DividedRecording,
    *,
    asked: Collection[int] | None = None,
    asked_all: bool = False,
    not_held: Collection[int] = (),
    feature: str = UPSTREAM_FEATURE,
    run_id: str = UPSTREAM_RUN,
) -> Result:
    """Write a finished upstream feature run over the members of *recording*.

    The run holds a file for every member it was asked for and does not hold
    in *not_held*, as a run whose entry failed does.

    Args:
        recording: The recording to run over.
        asked: The positions of the members the run was asked for, every member
            when ``None``.
        asked_all: Whether the run records that an invocation asked for every
            entry of the dataset.
        not_held: The positions of members the run was asked for and holds no
            file for.
        feature: The run's storage name.
        run_id: The run's identifier.

    Returns:
        The input that names the run.
    """
    ds = recording.ds
    positions = range(len(recording.sequences)) if asked is None else sorted(set(asked))
    feature_dir = ds.get_root("features") / feature
    run_dir = feature_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    index = feature_index(feature_dir / "index.csv")
    index.ensure()
    rows: list[FeatureIndexRow] = []
    for position in positions:
        if position in not_held:
            continue
        entry = recording.entry(position)
        path = run_dir / f"{make_entry_key(*entry)}.parquet"
        _upstream_rows(
            entry,
            recording.first_frames[position],
            recording.rows_per_member,
            recording.n_ids,
        ).to_parquet(path)
        rows.append(
            FeatureIndexRow(
                run_id=run_id,
                feature=feature,
                version="0.1",
                group=entry[0],
                sequence=entry[1],
                abs_path=path,
                n_rows=recording.rows_per_member * recording.n_ids,
                params_hash="aaa",
            )
        )
    index.append(rows)
    index.mark_finished(run_id)
    asked_entries = [list(recording.entry(position)) for position in positions]
    document: dict[str, object] = {
        "_params": {},
        "_inputs": [],
        "_resolved": [],
        "_scope": {
            "entries": asked_entries,
            "asked": asked_entries,
            "asked_all": asked_all,
        },
    }
    _ = (run_dir / "params.json").write_text(json.dumps(document))
    return Result(feature=feature, run_id=run_id)


def upstream_file(
    recording: DividedRecording,
    position: int,
    *,
    feature: str = UPSTREAM_FEATURE,
    run_id: str = UPSTREAM_RUN,
) -> Path:
    """Return the file that :func:`write_upstream` wrote for the member at *position*."""
    root = recording.ds.get_root("features") / feature / run_id
    return root / f"{make_entry_key(*recording.entry(position))}.parquet"


def write_signal_tracks(recording: DividedRecording) -> None:
    """Give every member the same signal on the shared frame axis, whatever the cut.

    ``X`` and ``Y`` of an individual at a frame depend on the frame and the
    individual alone, so two cuts of one recording hold the same series. The
    tracks index rows and their frame extents stay as they were.
    """
    index = pd.read_csv(
        recording.ds.get_root("tracks") / "index.csv", dtype=str, keep_default_na=False
    )
    for row in index.to_dict("records"):
        path = Path(row["abs_path"])
        table = pd.read_parquet(path)
        frame = table["frame"].to_numpy(dtype=np.float64)
        identity = table["id"].to_numpy(dtype=np.float64)
        table["X"] = np.sin(frame / 11.0 + identity) + 0.5 * np.sin(
            frame * 1.7 + 3 * identity
        )
        table["Y"] = np.cos(frame / 17.0 - identity) + 0.5 * np.cos(
            frame * 2.3 + identity
        )
        table.to_parquet(path)


def blank_signal(
    recording: DividedRecording, individual: int, frames: Collection[int]
) -> None:
    """Make the signal of *individual* missing on *frames* of *recording*.

    ``X`` and ``Y`` are NaN on those frames in whichever member holds them, so
    the individual's series has a non-finite stretch there under any cut. Other
    recordings of the dataset are left alone.
    """
    index = pd.read_csv(
        recording.ds.get_root("tracks") / "index.csv", dtype=str, keep_default_na=False
    )
    for row in index.to_dict("records"):
        if row["group"] != recording.group:
            continue
        path = Path(row["abs_path"])
        table = pd.read_parquet(path)
        blank = (table["id"] == individual) & table["frame"].isin(list(frames))
        table.loc[blank, ["X", "Y"]] = np.nan
        table.to_parquet(path)


def drop_individual_rows(
    recording: DividedRecording, individual: int, frames: Collection[int]
) -> None:
    """Remove the rows of *individual* on *frames* from the members of *recording*.

    The individual then has no row on those frames, as one that has not yet
    entered the arena. Other recordings of the dataset are left alone.
    """
    for path in _member_tracks(recording):
        table = pd.read_parquet(path)
        gone = (table["id"] == individual) & table["frame"].isin(list(frames))
        table[~gone].reset_index(drop=True).to_parquet(path)


def store_by_individual(recording: DividedRecording) -> None:
    """Write each member's rows individual by individual, each in frame order.

    A tracker that writes one individual after another leaves a member whose
    first row belongs to the lowest id it holds, so the order in which ids first
    appear in a recording depends on how it is cut. Other recordings of the
    dataset are left alone.
    """
    for path in _member_tracks(recording):
        table = pd.read_parquet(path)
        table.sort_values(["id", "frame"], kind="stable").reset_index(
            drop=True
        ).to_parquet(path)


def _member_tracks(recording: DividedRecording) -> list[Path]:
    """Return the tracks files of the members of *recording*."""
    index = pd.read_csv(
        recording.ds.get_root("tracks") / "index.csv", dtype=str, keep_default_na=False
    )
    return [
        Path(row["abs_path"])
        for row in index.to_dict("records")
        if row["group"] == recording.group
    ]


def doubled_signal(ds: Dataset) -> Result:
    """Derive ``u`` and ``v``, the coordinates of every entry doubled, row by row.

    No cut of a recording moves a value, so the run reads as the same series
    under any cut. A run over entries it was not asked for before holds those
    too.

    Returns:
        The input that names the run.
    """
    from mosaic.behavior.feature_library.derive_columns import DeriveColumns

    return run_feature(
        ds,
        DeriveColumns(
            params={
                "columns": [
                    {"name": "u", "expr": "X * 2"},
                    {"name": "v", "expr": "Y * 2"},
                ]
            }
        ),
    )


def record_compositions(recording: DividedRecording) -> dict[Entry, str]:
    """Label the members' tracks as one variant and record each one's source composition.

    A tracks cell is the composition of a labeled variant's row, so each row of
    the tracks index names the variant ``VARIANT`` and a composition of its own,
    the members written since included. A member written by :func:`add_member`
    has no variant until this is called again.

    Returns:
        Each entry's composition, which its tracks cell then reads.
    """
    path = recording.ds.get_root("tracks") / "index.csv"
    index = pd.read_csv(path, dtype=str, keep_default_na=False)
    made = {
        (str(group), str(sequence)): f"made-{make_entry_key(str(group), str(sequence))}"
        for group, sequence in zip(index["group"], index["sequence"], strict=True)
    }
    index["run_id"] = VARIANT
    index["consumed_composition"] = [
        made[(str(group), str(sequence))]
        for group, sequence in zip(index["group"], index["sequence"], strict=True)
    ]
    index.to_csv(path, index=False)
    return made


def recompose(
    recording: DividedRecording, position: int, composition: str = "converted-again"
) -> None:
    """Record another source composition for the member at *position*.

    Stands for a conversion of the member from changed sources: its tracks cell
    then reads *composition*, as after :func:`record_compositions`.
    """
    path = recording.ds.get_root("tracks") / "index.csv"
    index = pd.read_csv(path, dtype=str, keep_default_na=False)
    group, sequence = recording.entry(position)
    named = (index["group"] == group) & (index["sequence"] == sequence)
    assert named.any()
    index.loc[named, "consumed_composition"] = composition
    index.to_csv(path, index=False)


def add_member(recording: DividedRecording, sequence: str, first_frame: int) -> Entry:
    """Write one more member of *recording*, starting at *first_frame*.

    The member has the recording's rows per member and individuals, its tracks
    index row records its frame extent, and it has no division record, so it is
    placed by its frames. Use it on a recording made without division records.

    Returns:
        The new member's ``(group, sequence)``.
    """
    entry = (recording.group, sequence)
    add_track_sequences(
        recording.ds,
        entry,
        n_rows=recording.rows_per_member,
        n_ids=recording.n_ids,
        start_frame=first_frame,
    )
    _ = backfill_frame_extents(recording.ds)
    return entry


def fill_break(recording: DividedRecording, sequence: str, first_frame: int) -> Entry:
    """Write the member that fills the break before a member, and join the two.

    The member starts at *first_frame*, has a division record that follows its
    neighbor, and the record of the member after it no longer follows a gap.
    Use it on a recording made with division records.

    Returns:
        The new member's ``(group, sequence)``.
    """
    division = recording.division
    assert division is not None
    entry = add_member(recording, sequence, first_frame)
    division[entry] = OrderFacts(
        first_frame=first_frame, frame_count=recording.rows_per_member
    )
    after = min(
        (
            member
            for member, facts in division.items()
            if (facts.first_frame or 0) > first_frame
        ),
        key=lambda member: division[member].first_frame or 0,
    )
    division[after] = replace(division[after], follows_gap=False)
    return entry


def join_stores(recording: DividedRecording, position: int) -> Entry:
    """Record that the member at *position* no longer follows a store boundary.

    Use it on a recording made with division records.

    Returns:
        The member's ``(group, sequence)``.
    """
    division = recording.division
    assert division is not None
    entry = recording.entry(position)
    division[entry] = replace(division[entry], follows_gap=False)
    return entry
