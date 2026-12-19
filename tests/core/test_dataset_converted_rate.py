"""An imported table is timed at its entry's media rate, else the dataset's, else refused.

A SLEAP analysis file records no frame rate. ``convert_all_tracks`` times each entry
at the explicit ``fps`` parameter, else the rate that the entry's indexed media
measured, else ``meta.fps_default``. An entry with none of the three fails alone and
the run reports ``partial``, or ``failed`` when every entry does, instead of writing
a ``time`` column at an assumed rate.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from mosaic.cli import app
from mosaic.core.dataset import Dataset
from mosaic.core.helpers import text_cell
from mosaic.core.pipeline.sequence_index import media_compositions_for
from mosaic.core.pipeline.tracks_index import (
    drifted_media_entries,
    read_first_frame,
    read_tracks_index,
)
from mosaic.core.pipeline.tracks_raw_index import TracksRawIndexScope
from mosaic.core.recording import OrderFacts
from mosaic.core.track_converter import FrameRateUnknownError
from tests.helpers import (
    TIMED_FRAMES,
    MediaClip,
    assert_tree_unchanged,
    copy_of,
    entry_media,
    make_dataset,
    project_media_compositions,
    reprobe_media,
    set_tracks_cell,
    table_stamps,
    timed_dataset,
    tracks_row,
    tree_snapshot,
    write_media_index,
    write_sleap_analysis_h5,
    write_trex_npz,
)

FRAMES = 6


def _dataset(
    tmp_path: Path,
    *,
    media: tuple[MediaClip, ...] = (),
    sequences: tuple[str, ...] = ("s1",),
    fps_default: float | None = None,
) -> Dataset:
    """A dataset with a SLEAP file per sequence in ``tracks_raw``, indexed."""
    dataset = make_dataset(tmp_path / "ds")
    if fps_default is not None:
        dataset.meta["fps_default"] = fps_default
    if media:
        write_media_index(dataset, list(media))
    raw = dataset.get_root("tracks_raw")
    for sequence in sequences:
        write_sleap_analysis_h5(
            raw / f"{sequence}.h5",
            np.random.default_rng(0).random((FRAMES, 1, 1, 2)),
        )
    _ = dataset.index_tracks_raw(
        [raw], patterns=["*.h5"], src_format="sleap_analysis_h5"
    )
    return dataset


def _time_step(dataset: Dataset, sequence: str = "s1") -> float:
    table = dataset.load_tracks("", sequence)
    return float(np.median(np.diff(np.asarray(table["time"], dtype=float))))


def _clip(
    sequence: str = "s1",
    *,
    fps: float,
    frame_count: int = FRAMES,
    uid: str | None = None,
) -> MediaClip:
    return MediaClip(
        sequence=sequence,
        filename=f"{sequence}.mp4",
        fps=fps,
        frame_count=frame_count,
        video_uuid=f"uid-{sequence}" if uid is None else uid,
    )


def _row(dataset: Dataset, sequence: str, group: str = "") -> pd.Series:
    """The one tracks row of an entry."""
    index = read_tracks_index(dataset)
    found = index[(index["group"] == group) & (index["sequence"] == sequence)]
    assert len(found) == 1
    return found.iloc[0]


@pytest.mark.parametrize("merge", [False, True], ids=["single-file", "merged"])
def test_media_at_15_fps_times_the_table_without_a_default(
    tmp_path: Path, merge: bool
) -> None:
    dataset = _dataset(tmp_path, media=(_clip(fps=15.0),))

    outcome = dataset.convert_all_tracks(merge_per_sequence=merge)

    assert outcome.ok
    table = dataset.load_tracks("", "s1")
    np.testing.assert_allclose(
        np.asarray(table["time"], dtype=float),
        np.asarray(table["frame"], dtype=float) / 15.0,
    )


@pytest.mark.parametrize("merge", [False, True], ids=["single-file", "merged"])
def test_an_entry_with_no_rate_fails_alone_and_the_run_is_partial(
    tmp_path: Path, merge: bool
) -> None:
    dataset = _dataset(
        tmp_path,
        media=(_clip("s2", fps=15.0),),
        sequences=("s1", "s2"),
    )
    failures: list[tuple[str, BaseException]] = []

    outcome = dataset.convert_all_tracks(
        merge_per_sequence=merge,
        on_failure=lambda key, exc: failures.append((key, exc)),
    )

    assert not outcome.ok
    assert outcome.failed == 1
    ((key, error),) = failures
    assert key == "s1"
    assert [failure.key for failure in outcome.failures] == ["s1"]
    (source,) = [failure.source for failure in outcome.failures]
    assert source is not None
    assert source.endswith("s1.h5")
    assert isinstance(error, FrameRateUnknownError)
    assert sorted(read_tracks_index(dataset)["sequence"]) == ["s2"]
    assert _time_step(dataset, "s2") == pytest.approx(1 / 15.0)


def test_a_run_whose_every_entry_has_no_rate_converts_nothing(
    tmp_path: Path,
) -> None:
    dataset = _dataset(tmp_path)

    outcome = dataset.convert_all_tracks()

    assert outcome.failed == 1
    assert not outcome.ok
    assert read_tracks_index(dataset).empty


def test_the_cli_fails_when_the_only_entry_is_refused(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path)

    result = CliRunner().invoke(
        app,
        [
            "convert-tracks",
            "-m",
            str(dataset.manifest_path),
            "--source-format",
            "sleap_analysis_h5",
            "--json",
        ],
    )

    assert result.exit_code != 0
    payload = json.loads(result.stdout)
    assert payload["status"] == "failed"
    assert (payload["converted"], payload["failed"]) == (0, 1)


def test_the_default_times_an_entry_without_media(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path, fps_default=24.0)

    outcome = dataset.convert_all_tracks()

    assert outcome.ok
    assert _time_step(dataset) == pytest.approx(1 / 24.0)


def test_the_media_rate_outranks_the_default(tmp_path: Path) -> None:
    dataset = _dataset(
        tmp_path,
        media=(_clip(fps=15.0),),
        fps_default=24.0,
    )

    outcome = dataset.convert_all_tracks()

    assert outcome.ok
    assert _time_step(dataset) == pytest.approx(1 / 15.0)


def test_an_explicit_rate_outranks_the_media(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path, media=(_clip(fps=15.0),))

    outcome = dataset.convert_all_tracks(params={"fps": 25.0})

    assert outcome.ok
    assert _time_step(dataset) == pytest.approx(1 / 25.0)


def test_the_legacy_default_key_is_an_explicit_rate(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path, media=(_clip(fps=15.0),))

    outcome = dataset.convert_all_tracks(params={"fps_default": 20.0})

    assert outcome.ok
    assert _time_step(dataset) == pytest.approx(1 / 20.0)


def test_the_measured_rate_does_not_move_the_variant(tmp_path: Path) -> None:
    with_media = _dataset(tmp_path / "a", media=(_clip(fps=15.0),), fps_default=24.0)
    without_media = _dataset(tmp_path / "b", fps_default=24.0)

    assert with_media.track_conversion_variant(
        "sleap_analysis_h5"
    ) == without_media.track_conversion_variant("sleap_analysis_h5")


# --- the entry's measured rate ---------------------------------------------


def test_the_measured_rate_of_an_entry_without_media_is_unknown(
    tmp_path: Path,
) -> None:
    dataset = _dataset(tmp_path)

    assert dataset.measured_entry_fps("", "s1") is None


def test_the_measured_rate_of_an_entry_without_a_media_index_is_unknown(
    tmp_path: Path,
) -> None:
    dataset = make_dataset(tmp_path / "ds")

    assert dataset.measured_entry_fps("", "s1") is None


def test_the_measured_rate_is_the_clips_rate_when_they_agree(tmp_path: Path) -> None:
    clips = tuple(
        MediaClip(
            sequence="s1",
            filename=f"s1-{order}.mp4",
            video_order=order,
            video_uuid=f"u{order}",
            fps=rate,
            frame_count=FRAMES,
        )
        for order, rate in enumerate((15.0, 15.001))
    )
    dataset = _dataset(tmp_path, media=clips)

    assert dataset.measured_entry_fps("", "s1") == pytest.approx(15.0)


def test_the_measured_rate_is_unknown_when_the_clips_disagree(tmp_path: Path) -> None:
    clips = tuple(
        MediaClip(
            sequence="s1",
            filename=f"s1-{order}.mp4",
            video_order=order,
            video_uuid=f"u{order}",
            fps=rate,
            frame_count=FRAMES,
        )
        for order, rate in enumerate((15.0, 30.0))
    )
    dataset = _dataset(tmp_path, media=clips)

    assert dataset.measured_entry_fps("", "s1") is None


def test_the_measured_rate_is_unknown_when_a_clip_is_unmeasured(
    tmp_path: Path,
) -> None:
    dataset = _dataset(tmp_path, media=(_clip(fps=0.0),))

    assert dataset.measured_entry_fps("", "s1") is None


@pytest.mark.parametrize(
    ("rates", "expected"),
    [((15.0, 15.0), 15.0), ((15.0, 30.0), None)],
    ids=["same-rate", "different-rates"],
)
def test_the_cameras_of_an_entry_share_a_rate_or_leave_it_unknown(
    tmp_path: Path, rates: tuple[float, float], expected: float | None
) -> None:
    clips = tuple(
        MediaClip(
            sequence="s1",
            filename=f"s1-{camera}.mp4",
            camera=camera,
            video_uuid=f"u-{camera}",
            fps=rate,
            frame_count=FRAMES,
        )
        for camera, rate in zip(("a", "b"), rates, strict=True)
    )
    dataset = _dataset(tmp_path, media=clips)

    assert dataset.measured_entry_fps("", "s1") == expected


# --- a continuous group --------------------------------------------------------


def _continuous_group_dataset(tmp_path: Path) -> Dataset:
    """A dataset whose group ``rec`` is continuous, with a SLEAP file per sequence."""
    dataset = make_dataset(tmp_path / "ds")
    write_media_index(
        dataset,
        [
            MediaClip(
                sequence=name,
                group="rec",
                filename=f"{name}.mp4",
                fps=15.0,
                frame_count=FRAMES,
                video_uuid=f"uid-{name}",
            )
            for name in ("s1", "s2")
        ],
    )
    project_media_compositions(dataset)
    dataset.set_continuous_groups(["rec"])
    raw = dataset.get_root("tracks_raw")
    for name in ("s1", "s2"):
        write_sleap_analysis_h5(
            raw / name / f"{name}.h5",
            np.random.default_rng(0).random((FRAMES, 1, 1, 2)),
        )
    _ = dataset.write_tracks_raw_index(
        [
            TracksRawIndexScope(
                directory=raw / name,
                group="rec",
                sequence=name,
                src_format="sleap_analysis_h5",
            )
            for name in ("s1", "s2")
        ],
        patterns="*.h5",
    )
    return dataset


def test_a_member_of_a_continuous_group_is_timed_at_the_media_rate_without_a_shift(
    tmp_path: Path,
) -> None:
    """Only a division is moved onto its recording's axes at conversion.

    A member of a declared group that is not a division starts at its own frame 0
    in a converter's table, and the measured rate times that table. Setting the rate
    does not shift ``time`` by the media frames of the members before it. Its row
    records the media the table was timed against and no first frame.
    """
    dataset = _continuous_group_dataset(tmp_path)

    outcome = dataset.convert_all_tracks()

    assert outcome.ok
    table = dataset.load_tracks("rec", "s2")
    assert list(table["frame"]) == list(range(FRAMES))
    np.testing.assert_allclose(
        np.asarray(table["time"], dtype=float),
        np.asarray(table["frame"], dtype=float) / 15.0,
    )
    row = _row(dataset, "s2", "rec")
    media = media_compositions_for(dataset, [("rec", "s2")])[("rec", "s2")]
    assert media
    assert row["consumed_media_composition"] == media
    assert text_cell(row["first_frame"]) == ""
    assert read_first_frame(row) is None


# --- the media index is read once ----------------------------------------------


def _count_media_index_reads(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count the reads of the media indexes, which each load takes with its routing."""
    reads: list[int] = []
    original = Dataset.media_routing_context

    def counted(
        self: Dataset, index_filename: str = "index.csv"
    ) -> tuple[bool, pd.DataFrame | None]:
        reads.append(1)
        return original(self, index_filename)

    monkeypatch.setattr(Dataset, "media_routing_context", counted)
    return reads


def test_the_media_index_is_read_once_for_many_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _dataset(
        tmp_path,
        media=(_clip("s1", fps=15.0), _clip("s2", fps=15.0)),
        sequences=("s1", "s2"),
    )
    reads = _count_media_index_reads(monkeypatch)

    assert dataset.measured_entry_fps("", "s1") == 15.0
    assert dataset.measured_entry_fps("", "s2") == 15.0

    assert len(reads) == 1


def test_a_rewritten_media_index_is_read_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _dataset(tmp_path, media=(_clip("s1", fps=15.0),))
    reads = _count_media_index_reads(monkeypatch)
    assert dataset.measured_entry_fps("", "s1") == 15.0

    write_media_index(dataset, [_clip("s1", fps=20.0)])

    assert dataset.measured_entry_fps("", "s1") == 20.0
    assert len(reads) == 2


def _mixed_dataset(tmp_path: Path) -> Dataset:
    """A dataset whose raw index holds a SLEAP file and a TRex file."""
    dataset = make_dataset(tmp_path / "ds")
    raw = dataset.get_root("tracks_raw")
    write_sleap_analysis_h5(
        raw / "sleap" / "s1.h5", np.random.default_rng(0).random((FRAMES, 1, 1, 2))
    )
    write_trex_npz(raw / "trex" / "t1_fish0.npz")
    dataset.write_tracks_raw_index(
        [
            TracksRawIndexScope(
                directory=raw / "sleap",
                group="",
                sequence="s1",
                src_format="sleap_analysis_h5",
            ),
            TracksRawIndexScope(
                directory=raw / "trex", group="", sequence="t1", src_format="trex_npz"
            ),
        ],
        patterns=["*.h5", "*.npz"],
    )
    return dataset


@pytest.mark.parametrize("merge", [False, True], ids=["single-file", "merged"])
def test_params_by_format_reaches_a_sleap_file_beside_a_trex_one(
    tmp_path: Path, merge: bool
) -> None:
    dataset = _mixed_dataset(tmp_path)
    params: dict[str, object] = {
        "params_by_format": {"sleap_analysis_h5": {"fps": 45.0}}
    }

    outcome = dataset.convert_all_tracks(params=params, merge_per_sequence=merge)

    assert outcome.ok
    assert outcome.converted == 2
    table = dataset.load_tracks("", "s1")
    np.testing.assert_allclose(
        np.asarray(table["time"], dtype=float),
        np.asarray(table["frame"], dtype=float) / 45.0,
    )
    assert dataset.track_conversion_variant("sleap_analysis_h5", params) in set(
        read_tracks_index(dataset)["run_id"]
    )


# --- the media's recorded frames bound the table --------------------------------


def test_an_entry_whose_table_runs_past_its_media_fails_alone_and_the_run_is_partial(
    tmp_path: Path,
) -> None:
    dataset = _dataset(
        tmp_path,
        media=(
            _clip("s1", fps=15.0, frame_count=FRAMES - 3),
            _clip("s2", fps=15.0),
        ),
        sequences=("s1", "s2"),
    )
    failures: list[tuple[str, BaseException]] = []

    outcome = dataset.convert_all_tracks(
        on_failure=lambda key, exc: failures.append((key, exc))
    )

    assert not outcome.ok
    assert outcome.failed == 1
    ((key, error),) = failures
    assert key == "s1"
    assert [failure.key for failure in outcome.failures] == ["s1"]
    (source,) = [failure.source for failure in outcome.failures]
    assert source is not None
    assert source.endswith("s1.h5")
    assert "holds frame 5" in str(error)
    assert sorted(read_tracks_index(dataset)["sequence"]) == ["s2"]


# --- the media a conversion was timed against -----------------------------------


def test_two_entries_at_different_rates_convert_into_one_variant_each_at_its_own_rate(
    tmp_path: Path,
) -> None:
    dataset = _dataset(
        tmp_path,
        media=(_clip("s1", fps=30.0), _clip("s2", fps=45.0)),
        sequences=("s1", "s2"),
    )
    project_media_compositions(dataset)

    outcome = dataset.convert_all_tracks()

    assert outcome.ok
    assert len(set(read_tracks_index(dataset)["run_id"])) == 1
    assert _time_step(dataset, "s1") == pytest.approx(1 / 30.0)
    assert _time_step(dataset, "s2") == pytest.approx(1 / 45.0)
    media = media_compositions_for(dataset, [("", "s1"), ("", "s2")])
    assert media[("", "s1")] != media[("", "s2")]
    for sequence in ("s1", "s2"):
        row = _row(dataset, sequence)
        assert row["consumed_media_composition"] == media[("", sequence)]
        assert text_cell(row["first_frame"]) == ""
        assert read_first_frame(row) is None


@pytest.mark.parametrize("merge", [False, True], ids=["single-file", "merged"])
def test_a_reprobe_after_the_rate_is_read_leaves_the_row_recording_the_media_it_was_timed_against(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, merge: bool
) -> None:
    dataset = _dataset(tmp_path, media=(_clip(fps=15.0, uid="before"),))
    project_media_compositions(dataset)
    before = media_compositions_for(dataset, [("", "s1")])[("", "s1")]
    measure = Dataset.measured_entry_fps

    def measured_then_reprobed(
        self: Dataset, group: str, sequence: str
    ) -> float | None:
        rate = measure(self, group, sequence)
        write_media_index(self, [_clip(fps=15.0, uid="after")])
        project_media_compositions(self)
        return rate

    monkeypatch.setattr(Dataset, "measured_entry_fps", measured_then_reprobed)

    outcome = dataset.convert_all_tracks(merge_per_sequence=merge)

    assert outcome.ok
    after = media_compositions_for(dataset, [("", "s1")])[("", "s1")]
    assert before and after != before
    row = _row(dataset, "s1")
    assert row["consumed_media_composition"] == before
    assert drifted_media_entries(dataset, str(row["run_id"])) == (("", "s1"),)
    variant = str(row["run_id"])
    assert not dataset.conversion_facts({variant}).is_current(variant, "", "s1")


def test_a_trex_conversion_of_an_entry_with_indexed_media_records_its_media(
    tmp_path: Path,
) -> None:
    dataset = make_dataset(tmp_path / "ds")
    raw = dataset.get_root("tracks_raw")
    write_trex_npz(raw / "t1_fish0.npz")
    _ = dataset.index_tracks_raw([raw], patterns=["*.npz"], src_format="trex_npz")
    write_media_index(dataset, [_clip("t1", fps=30.0, frame_count=100)])
    project_media_compositions(dataset)

    outcome = dataset.convert_all_tracks()

    assert outcome.ok
    media = media_compositions_for(dataset, [("", "t1")])[("", "t1")]
    assert media
    assert _row(dataset, "t1")["consumed_media_composition"] == media


def test_an_entry_without_indexed_media_records_no_media(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path, fps_default=30.0)

    outcome = dataset.convert_all_tracks()

    assert outcome.ok
    assert text_cell(_row(dataset, "s1")["consumed_media_composition"]) == ""


def test_a_media_rooted_dataset_keeps_a_blank_media_cell_on_a_sleap_row(
    tmp_path: Path,
) -> None:
    dataset = make_dataset(tmp_path / "ds", roots=("media", "tracks_raw", "tracks"))
    write_media_index(dataset, [_clip(fps=15.0)])
    raw = dataset.get_root("tracks_raw")
    write_sleap_analysis_h5(
        raw / "s1.h5", np.random.default_rng(0).random((FRAMES, 1, 1, 2))
    )
    _ = dataset.index_tracks_raw(
        [raw], patterns=["*.h5"], src_format="sleap_analysis_h5"
    )

    outcome = dataset.convert_all_tracks()

    assert outcome.ok
    assert _time_step(dataset) == pytest.approx(1 / 15.0)
    assert text_cell(_row(dataset, "s1")["consumed_media_composition"]) == ""


def test_a_division_placed_past_frame_0_records_its_first_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _continuous_group_dataset(tmp_path)
    placed = OrderFacts(
        first_frame=10,
        frame_count=FRAMES,
        follows_gap=False,
        time_offset=10 / 15.0,
    )

    def division_facts(
        entries: Iterable[tuple[str, str]],
    ) -> dict[tuple[str, str], OrderFacts]:
        return {entry: placed for entry in entries if entry == ("rec", "s2")}

    monkeypatch.setattr(dataset, "division_facts", division_facts)

    outcome = dataset.convert_all_tracks()

    assert outcome.ok
    division = _row(dataset, "s2", "rec")
    assert read_first_frame(division) == 10
    assert division["consumed_media_composition"]
    member = _row(dataset, "s1", "rec")
    assert text_cell(member["first_frame"]) == ""
    assert read_first_frame(member) is None
    assert member["consumed_media_composition"]


@pytest.mark.parametrize("merge", [False, True], ids=["single-file", "merged"])
def test_a_division_placed_at_frame_0_records_a_first_frame_of_0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, merge: bool
) -> None:
    dataset = _continuous_group_dataset(tmp_path)
    placed = OrderFacts(
        first_frame=0, frame_count=FRAMES, follows_gap=False, time_offset=0.0
    )

    def division_facts(
        entries: Iterable[tuple[str, str]],
    ) -> dict[tuple[str, str], OrderFacts]:
        return {entry: placed for entry in entries if entry == ("rec", "s1")}

    monkeypatch.setattr(dataset, "division_facts", division_facts)

    outcome = dataset.convert_all_tracks(merge_per_sequence=merge)

    assert outcome.ok
    row = _row(dataset, "s1", "rec")
    assert text_cell(row["first_frame"]) == "0"
    assert read_first_frame(row) == 0


# --- a changed media composition makes a table not current ---------------------


def _variant(dataset: Dataset) -> str:
    """The one tracks variant that *dataset* holds."""
    (variant,) = set(read_tracks_index(dataset)["run_id"])
    return variant


def _is_current(dataset: Dataset, sequence: str, group: str = "") -> bool:
    """Whether the facts of a conversion read the table of an entry as current."""
    variant = _variant(dataset)
    return dataset.conversion_facts({variant}).is_current(variant, group, sequence)


def test_a_reprobe_that_changes_one_entrys_media_reconverts_that_entry_alone(
    tmp_path: Path,
) -> None:
    dataset = timed_dataset(tmp_path / "ds", ("s1", "s2"))
    assert dataset.convert_all_tracks().ok
    before = table_stamps(dataset)
    second = tracks_row(dataset, "s2")
    reprobe_media(dataset, ("s1", "s2"), changed=("s1",))
    assert not _is_current(dataset, "s1")
    assert _is_current(dataset, "s2")

    outcome = dataset.convert_all_tracks()

    assert outcome.ok
    assert (outcome.converted, outcome.current) == (2, 1)
    after = table_stamps(dataset)
    changed = {name for name in after if after[name] != before.get(name)}
    assert len(changed) == 1
    assert next(iter(changed)).endswith("s1.parquet")
    assert tracks_row(dataset, "s1")["consumed_media_composition"] == entry_media(
        dataset, "", "s1"
    )
    assert tracks_row(dataset, "s2").equals(second)
    assert drifted_media_entries(dataset, _variant(dataset)) == ()
    assert _is_current(dataset, "s1")


def test_a_row_written_before_media_was_recorded_reconverts_once_then_stays_current(
    tmp_path: Path,
) -> None:
    dataset = timed_dataset(tmp_path / "ds", ("s1", "s2"))
    assert dataset.convert_all_tracks().ok
    set_tracks_cell(dataset, "consumed_media_composition", "", entry=("", "s1"))
    variant = _variant(dataset)
    assert drifted_media_entries(dataset, variant) == (("", "s1"),)
    assert not _is_current(dataset, "s1")
    assert _is_current(dataset, "s2")
    before = table_stamps(dataset)

    outcome = dataset.convert_all_tracks()

    assert outcome.ok
    assert (outcome.converted, outcome.current) == (2, 1)
    after = table_stamps(dataset)
    assert [name for name in after if after[name] != before[name]] == [
        f"{variant}/s1.parquet"
    ]
    assert tracks_row(dataset, "s1")["consumed_media_composition"] == entry_media(
        dataset, "", "s1"
    )
    assert drifted_media_entries(dataset, variant) == ()
    again = dataset.convert_all_tracks()
    assert (again.converted, again.current) == (2, 2)
    assert table_stamps(dataset) == after


def test_one_conversion_of_a_row_without_media_rewrites_its_table_and_a_second_does_not(
    tmp_path: Path,
) -> None:
    dataset = timed_dataset(tmp_path / "ds")
    assert dataset.convert_all_tracks().ok
    set_tracks_cell(dataset, "consumed_media_composition", "")
    raw_row = pd.Series(dataset.read_tracks_raw_index()[0])
    before = table_stamps(dataset)

    _ = dataset.convert_one_track(raw_row)

    rewritten = table_stamps(dataset)
    assert rewritten != before
    assert tracks_row(dataset, "s1")["consumed_media_composition"]
    _ = dataset.convert_one_track(raw_row)
    assert table_stamps(dataset) == rewritten


def test_a_blank_media_cell_beside_an_explicit_rate_stays_current(
    tmp_path: Path,
) -> None:
    dataset = timed_dataset(tmp_path / "ds")
    assert dataset.convert_all_tracks(params={"fps": 25.0}).ok
    set_tracks_cell(dataset, "consumed_media_composition", "")

    assert drifted_media_entries(dataset, _variant(dataset)) == ()
    assert _is_current(dataset, "s1")
    outcome = dataset.convert_all_tracks(params={"fps": 25.0})
    assert (outcome.converted, outcome.current) == (1, 1)


def test_a_blank_media_cell_of_a_trex_table_stays_current(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path / "ds")
    raw = dataset.get_root("tracks_raw")
    write_trex_npz(raw / "t1_fish0.npz")
    _ = dataset.index_tracks_raw([raw], patterns=["*.npz"], src_format="trex_npz")
    write_media_index(dataset, [_clip("t1", fps=30.0, frame_count=100)])
    project_media_compositions(dataset)
    assert dataset.convert_all_tracks().ok
    set_tracks_cell(dataset, "consumed_media_composition", "")

    assert drifted_media_entries(dataset, _variant(dataset)) == ()
    assert _is_current(dataset, "t1")
    outcome = dataset.convert_all_tracks()
    assert (outcome.converted, outcome.current) == (1, 1)


def test_a_blank_media_cell_under_another_converter_version_stays_current(
    tmp_path: Path,
) -> None:
    dataset = timed_dataset(tmp_path / "ds")
    assert dataset.convert_all_tracks().ok
    set_tracks_cell(dataset, "consumed_media_composition", "")
    variant = _variant(dataset)
    sidecar = dataset.get_root("tracks") / variant / "params.json"
    record = json.loads(sidecar.read_text())
    assert record["version"] != "0.0"
    record["version"] = "0.0"
    _ = sidecar.write_text(json.dumps(record))

    assert drifted_media_entries(dataset, variant) == ()
    assert _is_current(dataset, "s1")


def test_a_media_rooted_row_with_a_blank_cell_stays_current_after_a_reprobe(
    tmp_path: Path,
) -> None:
    dataset = make_dataset(tmp_path / "ds", roots=("media", "tracks_raw", "tracks"))
    write_media_index(dataset, [_clip(fps=15.0)])
    raw = dataset.get_root("tracks_raw")
    write_sleap_analysis_h5(
        raw / "s1.h5", np.random.default_rng(0).random((FRAMES, 1, 1, 2))
    )
    _ = dataset.index_tracks_raw(
        [raw], patterns=["*.h5"], src_format="sleap_analysis_h5"
    )
    assert dataset.convert_all_tracks().ok
    write_media_index(dataset, [_clip(fps=15.0, uid="after")])

    assert drifted_media_entries(dataset, _variant(dataset)) == ()
    assert _is_current(dataset, "s1")
    outcome = dataset.convert_all_tracks()
    assert (outcome.converted, outcome.current) == (1, 1)


def _divided(
    dataset: Dataset,
    monkeypatch: pytest.MonkeyPatch,
    first_frames: dict[str, int],
) -> None:
    """Give each sequence of *first_frames* a division row placed at its first frame."""

    def division_facts(
        entries: Iterable[tuple[str, str]],
    ) -> dict[tuple[str, str], OrderFacts]:
        return {
            entry: OrderFacts(
                first_frame=first_frames[entry[1]],
                frame_count=TIMED_FRAMES,
                follows_gap=False,
                time_offset=first_frames[entry[1]] / 15.0,
            )
            for entry in entries
            if entry[0] == "rec" and entry[1] in first_frames
        }

    monkeypatch.setattr(dataset, "division_facts", division_facts)


def test_a_division_stays_current_until_a_redivision_moves_its_first_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = timed_dataset(tmp_path / "ds", ("s1", "s2"), group="rec")
    dataset.set_continuous_groups(["rec"])
    _divided(dataset, monkeypatch, {"s1": 0, "s2": TIMED_FRAMES})
    assert dataset.convert_all_tracks().ok
    variant = _variant(dataset)
    assert read_first_frame(tracks_row(dataset, "s2", "rec")) == TIMED_FRAMES
    assert drifted_media_entries(dataset, variant) == ()
    assert _is_current(dataset, "s2", "rec")

    reprobe_media(
        dataset,
        ("s1", "s2"),
        changed=("s1",),
        group="rec",
        frame_counts={"s1": TIMED_FRAMES + 2},
    )

    assert drifted_media_entries(dataset, variant) == (("rec", "s1"), ("rec", "s2"))
    assert not _is_current(dataset, "s2", "rec")
    _divided(dataset, monkeypatch, {"s1": 0, "s2": TIMED_FRAMES + 2})
    outcome = dataset.convert_all_tracks()
    assert outcome.ok
    assert read_first_frame(tracks_row(dataset, "s2", "rec")) == TIMED_FRAMES + 2
    assert drifted_media_entries(dataset, variant) == ()
    assert _is_current(dataset, "s2", "rec")


def test_a_hand_member_stays_current_after_a_reprobe_changes_an_earlier_members_length(
    tmp_path: Path,
) -> None:
    dataset = timed_dataset(tmp_path / "ds", ("s1", "s2"), group="rec")
    dataset.set_continuous_groups(["rec"])
    assert dataset.convert_all_tracks().ok
    variant = _variant(dataset)

    reprobe_media(
        dataset,
        ("s1", "s2"),
        changed=("s1",),
        group="rec",
        frame_counts={"s1": TIMED_FRAMES + 2},
    )

    assert drifted_media_entries(dataset, variant) == (("rec", "s1"),)
    assert not _is_current(dataset, "s1", "rec")
    assert _is_current(dataset, "s2", "rec")


# --- a row read through a link --------------------------------------------------


def _linked(
    tmp_path: Path, entries: tuple[tuple[str, str], ...] | None = None
) -> tuple[Dataset, Dataset]:
    """A dataset that converted two SLEAP files, and a copy that links it."""
    source = timed_dataset(tmp_path / "source", ("s1", "s2"))
    assert source.convert_all_tracks().ok
    copy = copy_of(source, tmp_path / "copy", entries=entries)
    return source, copy


def _own_tables(dataset: Dataset) -> list[str]:
    """The tables under the tracks root of *dataset* itself."""
    return sorted(path.name for path in dataset.get_root("tracks").rglob("*.parquet"))


def test_a_linked_row_is_current_while_neither_dataset_re_probes(
    tmp_path: Path,
) -> None:
    _, copy = _linked(tmp_path)

    outcome = copy.convert_all_tracks()

    assert (outcome.converted, outcome.current) == (2, 2)
    assert _own_tables(copy) == []


def test_a_linked_row_is_not_current_after_a_reprobe_in_the_linked_dataset(
    tmp_path: Path,
) -> None:
    source, copy = _linked(tmp_path)
    variant = _variant(source)
    reprobe_media(source, ("s1", "s2"), changed=("s1",))
    assert drifted_media_entries(copy, variant) == (("", "s1"),)
    assert not copy.conversion_facts({variant}).is_current(variant, "", "s1")
    assert copy.conversion_facts({variant}).is_current(variant, "", "s2")
    before = tree_snapshot(source.base_dir)

    outcome = copy.convert_all_tracks()

    assert outcome.ok
    assert (outcome.converted, outcome.current) == (2, 1)
    assert _own_tables(copy) == ["s1.parquet"]
    assert_tree_unchanged(source.base_dir, before)
    assert drifted_media_entries(copy, variant) == ()
    assert read_tracks_index(source)["consumed_media_composition"].tolist() != [""] * 2


def test_a_linked_row_is_not_current_after_a_reprobe_in_the_reading_dataset(
    tmp_path: Path,
) -> None:
    source, copy = _linked(tmp_path)
    variant = _variant(source)
    reprobe_media(copy, ("s1", "s2"), changed=("s2",))
    assert drifted_media_entries(copy, variant) == (("", "s2"),)
    assert copy.conversion_facts({variant}).is_current(variant, "", "s1")
    assert not copy.conversion_facts({variant}).is_current(variant, "", "s2")
    before = tree_snapshot(source.base_dir)

    outcome = copy.convert_all_tracks()

    assert outcome.ok
    assert (outcome.converted, outcome.current) == (2, 1)
    assert _own_tables(copy) == ["s2.parquet"]
    assert_tree_unchanged(source.base_dir, before)
    assert drifted_media_entries(copy, variant) == ()


def test_a_stale_linked_entry_without_raw_rows_here_writes_nothing_and_stays_drifted(
    tmp_path: Path,
) -> None:
    source, copy = _linked(tmp_path, entries=(("", "s2"),))
    variant = _variant(source)
    reprobe_media(source, ("s1", "s2"), changed=("s1", "s2"))
    before = tree_snapshot(source.base_dir)

    outcome = copy.convert_all_tracks()

    assert outcome.ok
    assert _own_tables(copy) == ["s2.parquet"]
    assert_tree_unchanged(source.base_dir, before)
    assert drifted_media_entries(copy, variant) == (("", "s1"),)
    assert not copy.conversion_facts({variant}).is_current(variant, "", "s1")
