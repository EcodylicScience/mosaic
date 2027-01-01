"""What the tracks rows say of the table behind a camera view.

:class:`~mosaic.core.pipeline.tracks_index.TracksCameras` follows a row to the row
it was made from, and answers from those rows whether a table was regridded, which
first frame it was numbered from, whether it is from another file than its
entry's media are now, and whether its tool read short.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.composition import join_input_cells
from mosaic.core.pipeline.tracks_identity import write_tracks_variant
from mosaic.core.pipeline.tracks_index import (
    FrameAxisMismatch,
    Regridding,
    TracksCameras,
    cell_first_frames,
    tracks_compositions,
    tracks_index_path,
    write_tracks_row,
)

from tests.helpers import make_dataset, record_variant_camera

ENTRY = ("", "s1")

TREX = "trex.0.1-1111111111"
TREX_TWO = "trex.0.1-2222222222"
ARENAS = "assign-arenas.0.1-3333333333"
ARENAS_TWO = "assign-arenas.0.1-4444444444"
IDENTITIES = "assign-identities.0.1-5555555555"
RESAMPLED = "resample-tracks.0.1-6666666666"
UPGRADED = "convert-trex_npz.0.1-7777777777"
CONVERTED = "convert-trex_npz.0.1-8888888888"
UNNAMED = "filter-tracks.0.1-9999999999"
UNVERSIONED = "trex-aaaaaaaaaa"
FLAT = ""

PRESENT = "composition-now"
EARLIER = "composition-before"


def _table_path(ds: Dataset, variant: str, sequence: str = ENTRY[1]) -> Path:
    return ds.get_root("tracks") / variant / f"{sequence}.parquet"


def _write_row(
    ds: Dataset,
    variant: str,
    producer: str,
    *,
    sequence: str = ENTRY[1],
    source: str | None = None,
    roots: tuple[str, ...] = (),
    camera: str = "",
    media: str = "",
    media_frames: int | None = None,
    frames_read: int | None = None,
    known_tail_loss: int | None = None,
    first_frame: int | None = None,
) -> None:
    """Write the row and the table of *variant* for *sequence*.

    *source* is the variant of the table that the row's was made from. A row
    that names one records ``tracks`` as its consumed root.
    """
    out = _table_path(ds, variant, sequence)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"frame": [0, 1], "id": [0, 0]}).to_parquet(out)
    write_tracks_row(
        ds,
        run_id=variant,
        group=ENTRY[0],
        sequence=sequence,
        out_path=out,
        producer=producer,
        std_format="mosaic_v1",
        n_rows=2,
        carries_tracklets=None,
        camera=camera,
        source="" if source is None else _table_path(ds, source),
        consumed_source_roots=roots if source is None else ("tracks",),
        consumed_composition="",
        media_composition=media,
        media_frames=media_frames,
        frames_read=frames_read,
        known_tail_loss=known_tail_loss,
        first_frame=first_frame,
    )


def _remove_rows(ds: Dataset, variant: str) -> None:
    path = tracks_index_path(ds)
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows[rows["run_id"] != variant].to_csv(path, index=False)


def _tracker(
    ds: Dataset,
    variant: str = TREX,
    *,
    camera: str = "",
    media: str = "",
    media_frames: int | None = None,
    frames_read: int | None = None,
    known_tail_loss: int | None = None,
    first_frame: int | None = None,
) -> None:
    _write_row(
        ds,
        variant,
        "trex",
        roots=("media",),
        camera=camera,
        media=media,
        media_frames=media_frames,
        frames_read=frames_read,
        known_tail_loss=known_tail_loss,
        first_frame=first_frame,
    )


def _arenas(ds: Dataset, source: str, variant: str = ARENAS) -> None:
    _write_row(ds, variant, "assign-arenas", source=source)


def _identities(
    ds: Dataset,
    source: str,
    *,
    media_frames: int | None = None,
    frames_read: int | None = None,
    known_tail_loss: int | None = None,
) -> None:
    """An ``assign-identities`` row, which copies the counts of its source."""
    _write_row(
        ds,
        IDENTITIES,
        "assign-identities",
        source=source,
        media_frames=media_frames,
        frames_read=frames_read,
        known_tail_loss=known_tail_loss,
    )


def _resample(ds: Dataset, source: str) -> None:
    _write_row(ds, RESAMPLED, "resample-tracks", source=source)


def _flat(ds: Dataset) -> str:
    _write_row(ds, FLAT, "", roots=("tracks_raw",))
    return FLAT


def _arenas_over_flat(ds: Dataset) -> str:
    _ = _flat(ds)
    _arenas(ds, FLAT)
    return ARENAS


def _arenas_over_gone_unversioned(ds: Dataset) -> str:
    _arenas(ds, UNVERSIONED)
    return ARENAS


def _upgraded(ds: Dataset) -> str:
    _tracker(ds)
    _write_row(ds, UPGRADED, "convert-trex_npz", source=TREX)
    return UPGRADED


def _tracker_with_media_roots(ds: Dataset) -> str:
    _tracker(ds)
    return TREX


def _tracker_without_roots(ds: Dataset) -> str:
    _write_row(ds, TREX, "trex")
    return TREX


def _arenas_over_gone_conversion(ds: Dataset) -> str:
    _arenas(ds, CONVERTED)
    return ARENAS


def _unnamed_over_tracker(ds: Dataset) -> str:
    _tracker(ds)
    _write_row(ds, UNNAMED, "filter-tracks", source=TREX)
    return UNNAMED


def _resampled(ds: Dataset) -> str:
    _tracker(ds)
    _resample(ds, TREX)
    return RESAMPLED


def _arenas_over_resampled(ds: Dataset) -> str:
    _ = _resampled(ds)
    _arenas(ds, RESAMPLED)
    return ARENAS


def _arenas_over_removed_resampled(ds: Dataset) -> str:
    _ = _arenas_over_resampled(ds)
    _remove_rows(ds, RESAMPLED)
    return ARENAS


def _removed_resampled(ds: Dataset) -> str:
    _ = _resampled(ds)
    _remove_rows(ds, RESAMPLED)
    return RESAMPLED


def _arenas_over_removed_identities(ds: Dataset) -> str:
    _arenas(ds, IDENTITIES)
    return ARENAS


def _unrooted_arenas(ds: Dataset) -> str:
    """A row as ``index_tracks_variant`` writes it, without roots or source."""
    _write_row(ds, ARENAS, "assign-arenas")
    return ARENAS


def _arenas_over_unrooted_identities(ds: Dataset) -> str:
    _write_row(ds, IDENTITIES, "assign-identities")
    _arenas(ds, IDENTITIES)
    return ARENAS


def _unnamed_over_resampled(ds: Dataset) -> str:
    _ = _resampled(ds)
    _write_row(ds, UNNAMED, "filter-tracks", source=RESAMPLED)
    return UNNAMED


def _unnamed_without_source(ds: Dataset) -> str:
    _write_row(ds, UNNAMED, "filter-tracks", roots=("tracks",))
    return UNNAMED


def _row_without_producer(ds: Dataset) -> str:
    _write_row(ds, RESAMPLED, "")
    return RESAMPLED


def _arenas_naming_itself(ds: Dataset) -> str:
    """A damaged index, as is the next case: no op writes a cycle."""
    _arenas(ds, ARENAS)
    return ARENAS


def _arenas_and_identities_naming_each_other(ds: Dataset) -> str:
    _identities(ds, ARENAS)
    _arenas(ds, IDENTITIES)
    return ARENAS


def _conversion_over_removed_identities(ds: Dataset) -> str:
    _write_row(ds, CONVERTED, "convert-trex_npz", source=IDENTITIES)
    return CONVERTED


type Case = Callable[[Dataset], str]
"""Writes the rows of one case and returns the variant behind the view."""

REGRIDDED: list[tuple[Case, tuple[str, Regridding] | None]] = [
    (_flat, None),
    (_arenas_over_flat, None),
    (_arenas_over_gone_unversioned, None),
    (_arenas_over_gone_conversion, None),
    (_upgraded, None),
    (_tracker_with_media_roots, None),
    (_tracker_without_roots, None),
    (_unnamed_over_tracker, None),
    (_resampled, (RESAMPLED, "resampled")),
    (_arenas_over_resampled, (RESAMPLED, "resampled")),
    (_arenas_over_removed_resampled, (RESAMPLED, "resampled")),
    (_removed_resampled, (RESAMPLED, "resampled")),
    (_row_without_producer, (RESAMPLED, "resampled")),
    (_unnamed_over_resampled, (RESAMPLED, "resampled")),
    (_arenas_over_removed_identities, (IDENTITIES, "unknown_origin")),
    (_unrooted_arenas, (ARENAS, "unknown_origin")),
    (_arenas_over_unrooted_identities, (IDENTITIES, "unknown_origin")),
    (_unnamed_without_source, (UNNAMED, "unknown_origin")),
    (_arenas_naming_itself, (ARENAS, "unknown_origin")),
    (_arenas_and_identities_naming_each_other, (ARENAS, "unknown_origin")),
    (_conversion_over_removed_identities, None),
]


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    return make_dataset(tmp_path / "views", name="views")


@pytest.mark.parametrize(("case", "found"), REGRIDDED)
def test_regridded_finds_a_resampled_table_or_one_of_unknown_origin(
    ds: Dataset, case: Case, found: tuple[str, Regridding] | None
) -> None:
    variant = case(ds)

    assert TracksCameras(ds).regridded([variant], ENTRY) == found


def test_regridded_answers_for_the_variants_that_hold_a_row_of_the_entry(
    ds: Dataset,
) -> None:
    """A run reads one variant for one entry and another for another entry."""
    _tracker(ds)
    _write_row(ds, RESAMPLED, "resample-tracks", sequence="s2", source=TREX)

    assert TracksCameras(ds).regridded([RESAMPLED, TREX], ENTRY) is None


def test_regridded_judges_a_variant_that_has_no_row_at_all(ds: Dataset) -> None:
    """Its rows were removed, so nothing says that only other entries read it."""
    _ = _removed_resampled(ds)

    found = TracksCameras(ds).regridded([RESAMPLED, TREX], ENTRY)

    assert found == (RESAMPLED, "resampled")


def test_regridded_judges_every_variant_when_none_holds_a_row(ds: Dataset) -> None:
    _write_row(ds, RESAMPLED, "resample-tracks", sequence="s2", source=TREX)

    found = TracksCameras(ds).regridded([RESAMPLED], ENTRY)

    assert found == (RESAMPLED, "resampled")


def test_regridded_judges_each_of_several_variants(ds: Dataset) -> None:
    _ = _resampled(ds)

    found = TracksCameras(ds).regridded([TREX, RESAMPLED], ENTRY)

    assert found == (RESAMPLED, "resampled")


def test_sources_ends_at_a_source_whose_row_is_gone(ds: Dataset) -> None:
    _arenas(ds, IDENTITIES)
    _arenas(ds, ARENAS, ARENAS_TWO)
    cameras = TracksCameras(ds)
    index = pd.read_csv(tracks_index_path(ds), dtype=str, keep_default_na=False)
    (top,) = [
        row for row in index.to_dict(orient="records") if row["run_id"] == ARENAS_TWO
    ]

    followed = [
        (variant, None if row is None else row["run_id"])
        for variant, row in cameras.sources(top)
    ]

    assert followed == [(ARENAS, ARENAS), (IDENTITIES, None)]


def test_first_frames_of_one_variant_and_of_two(ds: Dataset) -> None:
    _tracker(ds, first_frame=100)
    _tracker(ds, TREX_TWO, first_frame=120)
    cameras = TracksCameras(ds)

    assert cameras.first_frames([TREX], ENTRY) == {100}
    assert cameras.first_frames([TREX, TREX_TWO], ENTRY) == {100, 120}


def test_first_frames_gives_none_for_an_unknown_one(ds: Dataset) -> None:
    """A conversion with a blank cell records none, and a tracker before the
    column, which records its media, numbered from frame 0."""
    _write_row(ds, CONVERTED, "convert-trex_npz", roots=("tracks_raw",), media=PRESENT)
    _tracker(ds, media=PRESENT)
    cameras = TracksCameras(ds)

    assert cameras.first_frames([CONVERTED], ENTRY) == {None}
    assert cameras.first_frames([CONVERTED, TREX, TREX_TWO], ENTRY) == {None, 0}


def _composition_cells(ds: Dataset, variants: Sequence[str]) -> str:
    return tracks_compositions(ds, variants)[ENTRY]


def test_cell_first_frames_of_the_cells_that_runs_record(ds: Dataset) -> None:
    _tracker(ds)
    _tracker(ds, TREX_TWO, first_frame=100)
    _write_row(ds, CONVERTED, "convert-trex_npz", media=PRESENT, first_frame=120)
    none = _composition_cells(ds, [TREX])
    one = _composition_cells(ds, [TREX_TWO])
    two = join_input_cells(
        [{ENTRY: one}, {ENTRY: _composition_cells(ds, [CONVERTED])}]
    )[ENTRY]

    assert cell_first_frames(none) == frozenset()
    assert cell_first_frames("") == frozenset()
    assert cell_first_frames(one) == {100}
    assert cell_first_frames(two) == {100, 120}
    assert cell_first_frames(_composition_cells(ds, [TREX_TWO, CONVERTED])) == {
        100,
        120,
    }


def _other_count(ds: Dataset) -> str:
    _tracker(ds, media=PRESENT, media_frames=100)
    return TREX


def _other_count_behind_identities(ds: Dataset) -> str:
    _tracker(ds, media=PRESENT, media_frames=100)
    _identities(ds, TREX, media_frames=100)
    return IDENTITIES


def _other_count_behind_arenas(ds: Dataset) -> str:
    _tracker(ds, media=PRESENT, media_frames=100)
    _arenas(ds, TREX)
    return ARENAS


def _other_count_behind_arenas_and_identities(ds: Dataset) -> str:
    _tracker(ds, media=PRESENT, media_frames=100)
    _identities(ds, TREX, media_frames=100)
    _arenas(ds, IDENTITIES)
    return ARENAS


OLDER_MEDIA: list[tuple[Case, tuple[str, int]]] = [
    (_other_count, (TREX, 100)),
    (_other_count_behind_identities, (IDENTITIES, 100)),
    (_other_count_behind_arenas, (TREX, 100)),
    (_other_count_behind_arenas_and_identities, (IDENTITIES, 100)),
]


@pytest.mark.parametrize(("case", "found"), OLDER_MEDIA)
def test_older_media_finds_another_count_under_an_equal_composition(
    ds: Dataset, case: Case, found: tuple[str, int]
) -> None:
    variant = case(ds)

    older = TracksCameras(ds).older_media(
        [variant], ENTRY, frames=120, composition=PRESENT
    )

    assert older == found


@pytest.mark.parametrize(
    ("recorded", "media_frames", "present"),
    [
        (EARLIER, 100, PRESENT),
        (PRESENT, 120, PRESENT),
        ("", 100, PRESENT),
        (PRESENT, 100, ""),
        ("", 100, ""),
        (PRESENT, None, PRESENT),
    ],
)
def test_older_media_accepts_another_composition_an_equal_count_and_a_blank(
    ds: Dataset, recorded: str, media_frames: int | None, present: str
) -> None:
    _tracker(ds, media=recorded, media_frames=media_frames)
    _arenas(ds, TREX)

    older = TracksCameras(ds).older_media(
        [ARENAS], ENTRY, frames=120, composition=present
    )

    assert older is None


def test_older_media_gives_nothing_past_a_gone_source(ds: Dataset) -> None:
    _identities(ds, TREX, media_frames=100)
    _arenas(ds, IDENTITIES)

    older = TracksCameras(ds).older_media(
        [ARENAS, TREX_TWO], ENTRY, frames=120, composition=PRESENT
    )

    assert older is None


def test_older_media_reads_past_a_variant_that_gives_nothing(ds: Dataset) -> None:
    _tracker(ds, media=PRESENT, media_frames=120)
    _tracker(ds, TREX_TWO, media=PRESENT, media_frames=100)

    older = TracksCameras(ds).older_media(
        [TREX, TREX_TWO], ENTRY, frames=120, composition=PRESENT
    )

    assert older == (TREX_TWO, 100)


def _mismatch(ds: Dataset) -> str:
    _tracker(ds, media_frames=100, frames_read=90)
    return TREX


def _mismatch_behind_identities(ds: Dataset) -> str:
    _tracker(ds, media_frames=100, frames_read=90)
    _identities(ds, TREX, media_frames=100, frames_read=90)
    return IDENTITIES


def _mismatch_behind_arenas(ds: Dataset) -> str:
    _tracker(ds, media_frames=100, frames_read=90)
    _arenas(ds, TREX)
    return ARENAS


def _tail_shortfall(ds: Dataset) -> str:
    _tracker(ds, media_frames=100, frames_read=97)
    return TREX


def _tail_shortfall_behind_identities(ds: Dataset) -> str:
    """The copied row's producer may lose no frame, the tool's may lose three."""
    _tracker(ds, media_frames=100, frames_read=97)
    _identities(ds, TREX, media_frames=100, frames_read=97)
    return IDENTITIES


def _measured_without_tail_loss(ds: Dataset) -> str:
    """A file measured to lose no frame at its end allows none."""
    _tracker(ds, media_frames=100, frames_read=97, known_tail_loss=0)
    return TREX


def _measured_without_tail_loss_behind_identities(ds: Dataset) -> str:
    _ = _measured_without_tail_loss(ds)
    _identities(ds, TREX, media_frames=100, frames_read=97, known_tail_loss=0)
    return IDENTITIES


def _blank_frames_read(ds: Dataset) -> str:
    _tracker(ds, media_frames=100)
    return TREX


def _blank_media_frames(ds: Dataset) -> str:
    _tracker(ds, frames_read=90)
    return TREX


def _read_more(ds: Dataset) -> str:
    _tracker(ds, media_frames=100, frames_read=130)
    return TREX


def _copied_counts_over_gone_tracker(ds: Dataset) -> str:
    _identities(ds, TREX, media_frames=100, frames_read=90)
    return IDENTITIES


SHORT_READ: list[tuple[Case, int | None]] = [
    (_mismatch, 90),
    (_mismatch_behind_identities, 90),
    (_mismatch_behind_arenas, 90),
    (_measured_without_tail_loss, 97),
    (_measured_without_tail_loss_behind_identities, 97),
    (_tail_shortfall, None),
    (_tail_shortfall_behind_identities, None),
    (_blank_frames_read, None),
    (_blank_media_frames, None),
    (_read_more, None),
    (_copied_counts_over_gone_tracker, None),
]


@pytest.mark.parametrize(("case", "read"), SHORT_READ)
def test_short_read_judges_the_tools_own_row(
    ds: Dataset, case: Case, read: int | None
) -> None:
    variant = case(ds)
    expected = (
        None
        if read is None
        else FrameAxisMismatch(TREX, ENTRY[0], ENTRY[1], read=read, media=100)
    )

    assert TracksCameras(ds).short_read([variant], ENTRY) == expected


def test_a_flat_source_table_is_not_judged_through_a_chain(ds: Dataset) -> None:
    """``sources`` yields it under the tracks root's name, without its row."""
    _write_row(
        ds,
        FLAT,
        "trex",
        roots=("media",),
        media=PRESENT,
        media_frames=100,
        frames_read=90,
    )
    _arenas(ds, FLAT)
    cameras = TracksCameras(ds)

    assert cameras.short_read([FLAT], ENTRY) is not None
    assert cameras.short_read([ARENAS], ENTRY) is None
    assert cameras.older_media([FLAT], ENTRY, frames=120, composition=PRESENT) == (
        FLAT,
        100,
    )
    assert cameras.older_media([ARENAS], ENTRY, frames=120, composition=PRESENT) is None


def _past_gone_to_a_camera_cell(ds: Dataset) -> str:
    """The gone source's record names the row before it, which has a camera."""
    _tracker(ds, camera="b")
    _ = write_tracks_variant(
        ds.get_root("tracks"),
        IDENTITIES,
        "assign-identities",
        "0.1",
        {"source_tracks_run_id": TREX},
    )
    _arenas(ds, IDENTITIES)
    return ARENAS


def _past_gone_to_an_unnamed_camera(ds: Dataset) -> str:
    _tracker(ds)
    _ = write_tracks_variant(
        ds.get_root("tracks"),
        IDENTITIES,
        "assign-identities",
        "0.1",
        {"source_tracks_run_id": TREX},
    )
    _arenas(ds, IDENTITIES)
    return ARENAS


def _gone_source_with_a_camera_in_its_record(ds: Dataset) -> str:
    record_variant_camera(ds, TREX, "c")
    _arenas(ds, TREX)
    return ARENAS


CAMERAS: list[tuple[Case, dict[str, tuple[str, bool]]]] = [
    (_flat, {FLAT: ("", False)}),
    (_arenas_over_flat, {FLAT: ("", False), ARENAS: ("", True)}),
    (_arenas_over_gone_unversioned, {ARENAS: ("", True)}),
    (_arenas_over_gone_conversion, {ARENAS: ("", False)}),
    (_upgraded, {TREX: ("", True), UPGRADED: ("", True)}),
    (_tracker_without_roots, {TREX: ("", True)}),
    (_unnamed_over_tracker, {TREX: ("", True), UNNAMED: ("", True)}),
    (_arenas_over_resampled, dict.fromkeys([TREX, RESAMPLED, ARENAS], ("", True))),
    (_arenas_over_removed_resampled, {TREX: ("", True), ARENAS: ("", True)}),
    (_unrooted_arenas, {ARENAS: ("", False)}),
    (_unnamed_without_source, {UNNAMED: ("", False)}),
    (_other_count_behind_identities, {TREX: ("", True), IDENTITIES: ("", True)}),
    (_copied_counts_over_gone_tracker, {IDENTITIES: ("", True)}),
    (_past_gone_to_a_camera_cell, {TREX: ("b", False), ARENAS: ("b", False)}),
    (_past_gone_to_an_unnamed_camera, {TREX: ("", True), ARENAS: ("", True)}),
    (_gone_source_with_a_camera_in_its_record, {ARENAS: ("c", False)}),
]


@pytest.mark.parametrize(("case", "answers"), CAMERAS)
def test_the_camera_of_each_row_follows_its_sources(
    ds: Dataset, case: Case, answers: dict[str, tuple[str, bool]]
) -> None:
    _ = case(ds)
    cameras = TracksCameras(ds)
    index = pd.read_csv(tracks_index_path(ds), dtype=str, keep_default_na=False)

    found = {
        row["run_id"]: (cameras.of(row), cameras.unknown(row))
        for row in index.to_dict(orient="records")
    }

    assert found == answers
