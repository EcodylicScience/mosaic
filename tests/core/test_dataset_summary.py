"""``dataset_summary``: a dataset's manifest fields, counts, track schemas and frame rates."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest
import yaml

from mosaic.core.dataset import Dataset, open_dataset
from mosaic.core.dataset_summary import (
    SUMMARY_KINDS,
    DatasetCounts,
    DatasetSummary,
    FrameRateCount,
    DividedRecordingSummary,
    RecordingDivisionSummary,
    SelectionSummary,
    TrackSchemaCount,
    UndividedRecordingSummary,
    dataset_next_steps,
    dataset_summary,
)
from mosaic.core.manifest import MANAGED_BY_KEY, DatasetTag, MediaDivision
from mosaic.core.pipeline.graph import run_pipeline
from mosaic.core.pipeline.inventory import inventory
from mosaic.core.pipeline.media_index import (
    MediaIndexScope,
    frame_from_rows,
    write_media_index_rows,
)
from mosaic.core.pipeline.models import model_run_root
from mosaic.core.pipeline import tracks_index as tracks_index_module
from mosaic.core.pipeline.tracks_index import read_tracks_index
from mosaic.core.selections import save_selection
from mosaic.tracking import dataset_inventory
from tests.helpers import (
    CONVERTED_ENTRIES,
    add_track_sequences,
    DIVISION_CREATED_UTC,
    MediaClip,
    speed_recipe,
    UPDATE_GOLDEN_ENV,
    add_recorded_variant,
    add_tracks_table,
    camera_clips,
    add_tracks_variant,
    calms21_dataset,
    converted_source,
    copy_of,
    make_dataset,
    read_golden,
    regenerate_command,
    register_trained_model,
    track_table,
    updating_golden,
    video_store_maker,
    write_golden,
    write_media_index,
)

GOLDEN = "dataset_summary_golden.json"
"""The ``mosaic describe --json`` document of the ``populated`` fixture."""

VARYING_FIELDS = ("manifest", "uuid", "created_at")
"""The summary fields that differ between two builds of one fixture."""

PIXEL_VARIANT = "convert-trex.0.2-1111111111"
LEGACY_VARIANT = "convert-trex.0.1-2222222222"
MODEL_KIND = "train-pose"
MODEL_RUN_ID = "train-pose.0.1-0123456789"


def _index_media(ds: Dataset, rates: list[object]) -> None:
    """Write an originals media index with one row per frame rate cell."""
    rows: list[dict[str, object]] = [
        {"group": "", "sequence": f"seq_{i}", "fps": rate}
        for i, rate in enumerate(rates)
    ]
    write_media_index_rows(
        ds.get_root("media_raw") / "index.csv", frame_from_rows(rows)
    )


@pytest.fixture
def populated(tmp_path: Path) -> Dataset:
    """Two tracks variants of two schemas, a feature run, a trained model and media."""
    ds = make_dataset(tmp_path / "ds", name="populated")
    add_tracks_variant(ds, PIXEL_VARIANT, "seq_a", "seq_b", std_format="mosaic_v1")
    _ = run_pipeline(ds, speed_recipe())
    add_tracks_variant(ds, LEGACY_VARIANT, "seq_c")
    run_root = model_run_root(ds, MODEL_KIND, MODEL_RUN_ID)
    run_root.mkdir(parents=True)
    weights = run_root / "best.pt"
    _ = weights.write_bytes(b"weights")
    register_trained_model(ds, MODEL_KIND, MODEL_RUN_ID, weights)
    _index_media(ds, [30.0, 30.0, 29.97, ""])
    return ds


def test_the_counts_schemas_and_frame_rates_are_read_from_the_indexes(
    populated: Dataset,
) -> None:
    summary = dataset_summary(
        populated, found=dataset_inventory(populated, kinds=SUMMARY_KINDS)
    )

    assert summary.counts == DatasetCounts(
        sequences=3,
        recordings=7,
        divided_recordings=0,
        videos=4,
        tracks_variants=2,
        feature_runs=1,
        models=1,
    )
    assert summary.track_schemas == (
        TrackSchemaCount(name="mosaic_v1", tables=2),
        TrackSchemaCount(name="trex_v1", tables=1),
    )
    assert summary.frame_rates == (
        FrameRateCount(fps=29.97, videos=1),
        FrameRateCount(fps=30.0, videos=2),
    )
    assert summary.inventory_errors == ()


def test_a_media_row_shorter_than_its_header_counts_without_a_rate(
    populated: Dataset,
) -> None:
    index = populated.get_root("media_raw") / "index.csv"
    with index.open("a", encoding="utf-8") as stream:
        _ = stream.write(",seq_short\n")

    summary = dataset_summary(
        populated, found=dataset_inventory(populated, kinds=SUMMARY_KINDS)
    )

    assert summary.counts.videos == 5
    assert summary.frame_rates == (
        FrameRateCount(fps=29.97, videos=1),
        FrameRateCount(fps=30.0, videos=2),
    )


def test_rates_within_the_store_tolerance_are_counted_as_one_rate(
    tmp_path: Path,
) -> None:
    """Each store reports the rate measured from its timestamps.

    Stores of one 20 fps camera measure 20.0000797 and 20.0001013, which differ
    by less than the store tolerance. 29.97 and 30 differ by more.
    """
    ds = make_dataset(tmp_path / "ds")
    _index_media(ds, [20.0001013, 20.0000797, 20.0, 30.0, 29.97])

    summary = dataset_summary(ds, found=dataset_inventory(ds, kinds=SUMMARY_KINDS))

    assert summary.frame_rates == (
        FrameRateCount(fps=20.0, videos=3),
        FrameRateCount(fps=29.97, videos=1),
        FrameRateCount(fps=30.0, videos=1),
    )


def test_a_kind_the_inventory_did_not_report_counts_as_unknown(
    populated: Dataset,
) -> None:
    found = inventory(populated, kinds=["feature", "tracks-variant"])

    counts = dataset_summary(populated, found=found).counts

    assert counts.models is None
    assert counts.feature_runs == 1


def test_the_manifest_fields_are_echoed(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds", name="echoed")
    ds.set_notes("pilot sessions")
    ds.define_tag(DatasetTag(name="cohort", type="text", value="spring"))
    write_media_index(ds, [MediaClip(group="night", sequence="s1")])
    ds.set_continuous_groups(["night"])
    ds.set_splits("test", ["held"])
    ds.set_splits("train", ["a"])

    summary = dataset_summary(open_dataset(ds.manifest_path, ensure_roots=False))

    assert summary.manifest == str(ds.manifest_path.absolute())
    assert summary.name == "echoed"
    assert summary.uuid == ds.uuid
    assert summary.notes == "pilot sessions"
    assert [tag.name for tag in summary.tags] == ["cohort"]
    assert summary.continuous_groups == ("night",)
    assert summary.splits == {"a": "train", "held": "test"}
    assert (summary.counts.recordings, summary.counts.divided_recordings) == (1, 1)
    assert summary.managed_by is None
    assert not summary.api_managed
    assert summary.counts.sequences == 0
    assert summary.counts.videos == 1
    assert summary.frame_rates == (FrameRateCount(fps=30.0, videos=1),)


def test_every_recording_is_listed_and_a_divided_one_with_its_first_and_last_sequence(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    write_media_index(
        ds,
        [
            MediaClip(group="night", sequence="s10", filename="s10.mp4"),
            MediaClip(group="night", sequence="s3", filename="s3.mp4"),
            MediaClip(group="night", sequence="s2", filename="s2.mp4"),
            MediaClip(group="arena", sequence="s1", filename="arena_s1.mp4"),
        ],
    )
    add_tracks_variant(ds, PIXEL_VARIANT, "s1")
    ds.set_continuous_groups(["night"])

    summary = dataset_summary(open_dataset(ds.manifest_path, ensure_roots=False))

    assert (summary.counts.recordings, summary.counts.divided_recordings) == (3, 1)
    assert summary.counts.sequences == 1
    assert summary.recordings == (
        UndividedRecordingSummary(name="s1", kind="undivided"),
        UndividedRecordingSummary(name="arena:s1", kind="undivided"),
        DividedRecordingSummary(
            name="night",
            kind="divided",
            n_sequences=3,
            first_sequence="night:s2",
            last_sequence="night:s10",
        ),
    )


def test_a_divided_recording_is_ordered_by_its_tracks_extents(
    tmp_path: Path,
) -> None:
    """The summary orders members as an overlapped run reads them.

    ``s1`` sorts first by name and starts later on the recording's frame axis.
    """
    ds = make_dataset(tmp_path / "ds")
    add_tracks_table(ds, "convert.a", track_table("night", "s1", start_frame=40))
    add_tracks_table(ds, "convert.a", track_table("night", "s2", n_rows=40))
    ds.set_continuous_groups(["night"])

    summary = dataset_summary(open_dataset(ds.manifest_path, ensure_roots=False))

    (night,) = summary.recordings
    assert isinstance(night, DividedRecordingSummary)
    assert (night.first_sequence, night.last_sequence) == ("night:s2", "night:s1")


def test_a_member_is_placed_by_the_row_of_its_known_camera(tmp_path: Path) -> None:
    """A blank tracker row of a member is no second variant of it."""
    ds = make_dataset(tmp_path / "ds")
    write_media_index(
        ds,
        camera_clips(
            ("night", "s1", ("left", "right")), ("night", "s2", ("left", "right"))
        ),
    )
    _ = add_recorded_variant(ds, "trex", ("night", "s2"))
    left = add_recorded_variant(
        ds, "trex", ("night", "s1"), ("night", "s2"), camera="left"
    )
    add_tracks_table(
        ds, left, track_table("night", "s1", start_frame=40), camera="left"
    )
    ds.set_continuous_groups(["night"])

    summary = dataset_summary(open_dataset(ds.manifest_path, ensure_roots=False))

    (night,) = summary.recordings
    assert isinstance(night, DividedRecordingSummary)
    assert (night.first_sequence, night.last_sequence) == ("night:s2", "night:s1")


def test_a_member_with_two_variants_leaves_its_recording_in_name_order(
    tmp_path: Path,
) -> None:
    """No variant is chosen for a summary, and the read does not refuse."""
    ds = make_dataset(tmp_path / "ds")
    for run_id in ("convert.a", "convert.b"):
        add_tracks_table(ds, run_id, track_table("night", "s2", start_frame=40))
        add_tracks_table(ds, run_id, track_table("night", "s10"))
    add_tracks_table(ds, "convert.a", track_table("day", "s3", start_frame=40))
    add_tracks_table(ds, "convert.a", track_table("day", "s4"))
    ds.set_continuous_groups(["night", "day"])

    summary = dataset_summary(open_dataset(ds.manifest_path, ensure_roots=False))

    by_name = {
        recording.name: (recording.first_sequence, recording.last_sequence)
        for recording in summary.recordings
        if isinstance(recording, DividedRecordingSummary)
    }
    assert by_name == {
        "night": ("night:s2", "night:s10"),
        "day": ("day:s4", "day:s3"),
    }


@pytest.mark.media
def test_a_divided_store_s_recording_states_its_rule_and_its_starts(
    tmp_path: Path, make_media_dataset: Callable[[Path], Dataset]
) -> None:
    """By camera, two stores of chunks of 5 frames at 4 fps, divided every 10.

    The second store starts an hour after the first, after a store boundary.
    """
    stores = tmp_path / "stores"
    for name, created_utc in (
        ("a", DIVISION_CREATED_UTC),
        ("b", "2021-02-19T20:22:53"),
    ):
        make = video_store_maker((5, 5, 5, 5, 2), fps=4.0, created_utc=created_utc)
        _ = make(name=name, parent=stores, extra_metadata={"camera_serial": "123"})
    ds = make_media_dataset(tmp_path / "ds")
    division = MediaDivision(frames=10, identity="camera")
    for name in ("a", "b"):
        _ = ds.write_media_index(
            [
                MediaIndexScope(
                    directory=stores / name, group="", sequence="", division=division
                )
            ]
        )

    summary = dataset_summary(open_dataset(ds.manifest_path, ensure_roots=False))

    assert summary.recordings == (
        DividedRecordingSummary(
            name="123",
            kind="divided",
            n_sequences=6,
            first_sequence="123:20210219T192253Z",
            last_sequence="123:20210219T202258Z",
            division=RecordingDivisionSummary(
                frames=10,
                chunksize=5,
                identity="camera",
                camera_serial="123",
                first_start_utc="2021-02-19T19:22:53.000000+00:00",
                last_start_utc="2021-02-19T20:22:58.000000+00:00",
                n_breaks=1,
            ),
        ),
    )


def test_a_recording_divided_by_hand_states_no_rule(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    write_media_index(
        ds, [MediaClip(group="night", sequence="s1", filename="night_s1.mp4")]
    )
    ds.set_continuous_groups(["night"])

    summary = dataset_summary(open_dataset(ds.manifest_path, ensure_roots=False))

    (night,) = summary.recordings
    assert isinstance(night, DividedRecordingSummary)
    assert night.division is None


def _index_reads_describing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recordings: int
) -> int:
    """Return how many times describing *recordings* divided recordings reads the index."""
    ds = make_dataset(tmp_path / f"ds{recordings}")
    names = [f"night{n}" for n in range(recordings)]
    for name in names:
        add_tracks_table(ds, "convert.a", track_table(name, "s1"))
    ds.set_continuous_groups(names)
    reopened = open_dataset(ds.manifest_path, ensure_roots=False)
    found = inventory(reopened, kinds=SUMMARY_KINDS)
    reads = 0
    real = tracks_index_module.read_tracks_index

    def counting(dataset: Dataset) -> pd.DataFrame:
        nonlocal reads
        reads += 1
        return real(dataset)

    with monkeypatch.context() as patch:
        patch.setattr(tracks_index_module, "read_tracks_index", counting)
        _ = dataset_summary(reopened, found=found)
    return reads


def test_the_tracks_index_is_read_once_however_many_recordings_are_divided(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    one = _index_reads_describing(tmp_path, monkeypatch, 1)

    assert _index_reads_describing(tmp_path, monkeypatch, 3) == one


def test_a_declared_group_without_entries_is_no_recording(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    write_media_index(ds, [MediaClip(group="night", sequence="s1")])
    ds.set_continuous_groups(["night"])
    write_media_index(ds, [MediaClip(group="day", sequence="s1")])

    summary = dataset_summary(open_dataset(ds.manifest_path, ensure_roots=False))

    assert summary.continuous_groups == ("night",)
    assert (summary.counts.recordings, summary.counts.divided_recordings) == (1, 0)
    assert [(recording.name, recording.kind) for recording in summary.recordings] == [
        ("day:s1", "undivided")
    ]


def test_a_managing_service_is_read_from_the_preserved_key(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    with ds.manifest_path.open("a", encoding="utf-8") as handle:
        _ = handle.write(f"{MANAGED_BY_KEY}: mosaic-api\n")

    summary = dataset_summary(open_dataset(ds.manifest_path, ensure_roots=False))

    assert summary.managed_by == "mosaic-api"
    assert summary.api_managed


def test_a_summary_without_splits_still_validates() -> None:
    """The field is additive with a default, so an older document still reads."""
    old: dict[str, object] = {
        "manifest": "m",
        "name": "n",
        "uuid": None,
        "manifest_version": 3,
        "version": "0.1",
        "created_at": None,
        "notes": "",
        "tags": [],
        "links": [],
        "continuous_groups": [],
        "managed_by": None,
        "api_managed": False,
        "counts": {
            "sequences": 0,
            "videos": 0,
            "tracks_variants": None,
            "feature_runs": None,
            "models": None,
        },
        "track_schemas": [],
        "frame_rates": [],
        "inventory_errors": [],
    }
    summary = DatasetSummary.model_validate(old)
    assert summary.splits == {}
    assert summary.selections == ()


def test_the_version_on_disk_is_reported_before_migration(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    payload = yaml.safe_load(ds.manifest_path.read_text(encoding="utf-8"))
    payload["manifest_version"] = 2
    _ = ds.manifest_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    summary = dataset_summary(open_dataset(ds.manifest_path, ensure_roots=False))

    assert summary.manifest_version == 2


def test_the_summary_dumps_as_json_and_reads_back(populated: Dataset) -> None:
    summary = dataset_summary(populated)

    assert type(summary).model_validate_json(summary.model_dump_json()) == summary


def test_a_table_missing_from_disk_is_left_out_of_every_count(
    populated: Dataset,
) -> None:
    index = read_tracks_index(populated)
    legacy = index.loc[index["run_id"] == LEGACY_VARIANT, "abs_path"].iloc[0]
    populated.resolve_path(str(legacy)).unlink()

    summary = dataset_summary(populated)

    assert summary.counts.sequences == 2
    assert summary.track_schemas == (TrackSchemaCount(name="mosaic_v1", tables=2),)


def _wire(populated: Dataset) -> dict[str, object]:
    """Return the summary's JSON document with the fields that vary per build masked."""
    document = dataset_summary(
        populated, found=dataset_inventory(populated, kinds=SUMMARY_KINDS)
    ).model_dump(mode="json")
    return {**document, **dict.fromkeys(VARYING_FIELDS, "<varies>")}


def test_the_json_document_matches_golden(populated: Dataset) -> None:
    if updating_golden():
        write_golden(GOLDEN, _wire(populated))
        pytest.skip(f"{UPDATE_GOLDEN_ENV}=1: rewrote {GOLDEN}")

    assert _wire(populated) == read_golden(GOLDEN), (
        f"The summary document changed. If the change is intended, run "
        f"`{regenerate_command(__name__)}` and review the diff."
    )


def test_the_summary_lists_each_arena_layout_by_recording(tmp_path: Path) -> None:
    from mosaic.core.arenas import ArenaLayout

    ds = make_dataset(tmp_path / "ds")
    add_track_sequences(ds, ("rec", "s1"), ("", "solo"))
    ds.set_continuous_groups(["rec"])
    grid = ArenaLayout.grid(xs=(0, 50, 100), ys=(0, 100))
    _ = ds.set_arena_layout(grid, group="rec")
    _ = ds.set_arena_layout(grid, group="", sequence="solo", camera="top")

    summary = dataset_summary(ds)

    assert [
        (
            layout.recording,
            layout.camera,
            layout.arenas,
            layout.digest,
            layout.assignment_digest,
        )
        for layout in summary.arena_layouts
    ] == [
        ("solo", "top", ("A1", "B1"), grid.digest(), grid.digest()),
        ("rec", "", ("A1", "B1"), grid.digest(), grid.digest()),
    ]


def test_the_summary_holds_both_digests_of_a_layout_with_a_boundary(
    tmp_path: Path,
) -> None:
    from mosaic.core.arenas import ArenaLayout
    from mosaic.core.regions import CircleShape

    ds = make_dataset(tmp_path / "ds")
    add_track_sequences(ds, ("", "solo"))
    plain = ArenaLayout.grid(xs=(0, 100), ys=(0, 100))
    layout = ArenaLayout.single(
        CircleShape(cx=50.0, cy=50.0, r=50.0), width=100, height=100
    )
    _ = ds.set_arena_layout(layout, group="", sequence="solo")

    (summary,) = dataset_summary(ds).arena_layouts

    assert summary.digest == layout.digest()
    assert summary.assignment_digest == plain.digest()
    assert summary.digest != summary.assignment_digest


def test_an_unreadable_arenas_index_is_an_inventory_error(tmp_path: Path) -> None:
    from mosaic.core.arenas import ArenaLayout

    ds = make_dataset(tmp_path / "ds")
    add_track_sequences(ds, ("", "solo"))
    path = ds.set_arena_layout(
        ArenaLayout.grid(xs=(0, 50), ys=(0, 100)), group="", sequence="solo"
    )
    _ = path.write_text(ArenaLayout.grid(xs=(0, 60), ys=(0, 100)).model_dump_json())

    summary = dataset_summary(ds)

    assert summary.arena_layouts == ()
    assert [error.split(":")[0] for error in summary.inventory_errors] == ["arenas"]


def test_a_missing_layout_file_is_an_inventory_error(tmp_path: Path) -> None:
    from mosaic.core.arenas import ArenaLayout

    ds = make_dataset(tmp_path / "ds")
    add_track_sequences(ds, ("", "solo"))
    path = ds.set_arena_layout(
        ArenaLayout.grid(xs=(0, 50), ys=(0, 100)), group="", sequence="solo"
    )
    path.unlink()

    summary = dataset_summary(ds)

    assert summary.arena_layouts == ()
    assert [error.split(":")[0] for error in summary.inventory_errors] == ["arenas"]


def test_a_garbled_arenas_index_is_an_inventory_error(tmp_path: Path) -> None:
    from mosaic.core.arenas import ArenaLayout
    from mosaic.core.pipeline.arena_index import arena_index_path

    ds = make_dataset(tmp_path / "ds")
    add_track_sequences(ds, ("", "solo"))
    _ = ds.set_arena_layout(
        ArenaLayout.grid(xs=(0, 50), ys=(0, 100)), group="", sequence="solo"
    )
    index = arena_index_path(ds)
    _ = index.write_text(index.read_text() + '"solo,unterminated\n')

    summary = dataset_summary(ds)

    assert summary.arena_layouts == ()
    assert [error.split(":")[0] for error in summary.inventory_errors] == ["arenas"]


def test_the_summary_lists_each_selection_by_name_count_date_and_note(
    populated: Dataset,
) -> None:
    first = save_selection(populated, "day2", [("", "seq_c")], note="late")
    second = save_selection(populated, "day1", [("", "seq_a"), ("", "seq_b")])

    summary = dataset_summary(populated)

    assert summary.selections == (
        SelectionSummary(
            name="day1", n_entries=2, created_at=second.created_at, note=""
        ),
        SelectionSummary(
            name="day2", n_entries=1, created_at=first.created_at, note="late"
        ),
    )


def test_a_dataset_without_selections_summarizes_none(populated: Dataset) -> None:
    assert dataset_summary(populated).selections == ()


def test_an_unreadable_selection_file_is_reported_among_the_errors(
    populated: Dataset,
) -> None:
    _ = save_selection(populated, "day1", [("", "seq_a")])
    directory = populated.base_dir / ".mosaic" / "selections"
    _ = (directory / "day1 (1).json").write_text("{", encoding="utf-8")

    summary = dataset_summary(populated)

    assert [item.name for item in summary.selections] == ["day1"]
    assert len(summary.inventory_errors) == 1
    assert summary.inventory_errors[0].startswith("selections: ")
    assert "day1 (1).json" in summary.inventory_errors[0]


def test_a_copy_counts_the_entries_of_its_source(tmp_path: Path) -> None:
    source = converted_source(tmp_path / "source")
    copy = copy_of(source, tmp_path / "copy")

    summary = dataset_summary(copy)

    assert summary.counts.sequences == len(CONVERTED_ENTRIES)
    assert sum(schema.tables for schema in summary.track_schemas) == len(
        CONVERTED_ENTRIES
    )


def test_a_copy_reports_the_labels_its_source_converted(tmp_path: Path) -> None:
    source = calms21_dataset(tmp_path / "source", {"train": {"a": {"s1": 4}}})
    _ = source.convert_all_labels(kind="behavior", source_format="calms21_npy")
    copy = copy_of(source, tmp_path / "copy")
    copy.add_scan_source(source.manifest.sources.labels[0])

    unlinked = copy.without_links({f"source-{source.uuid}"})

    assert not any(
        "convert-labels" in step for step in dataset_summary(copy).next_steps
    )
    assert any("convert-labels" in step for step in dataset_next_steps(unlinked))
