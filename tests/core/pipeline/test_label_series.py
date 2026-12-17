"""An editor's saved states are versioned, and the rest of ``labels_raw`` is not.

``labels_raw`` follows the truth rule: one current state per sequence, where a
change moves a composition and blocks while derivatives exist. That is wrong for
an annotation tool that saves every time it is closed, and wrong for tying a
trained model to what it saw. A *series* under the same root follows the other
rule: each changed save is a new immutable revision, revisions coexist, and
nothing ever blocks.

The two rules live under one root, so these tests are mostly about the boundary:
that the versioned files never leak into the per-sequence index, that the rule is
declared rather than inferred, and that a revision stays what it was.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.annotations.pose_annotations import (
    FrameRecording,
    PoseAnnotationSet,
    PoseFrame,
    pose_annotations_payload,
    read_pose_annotations,
)
from mosaic.core.annotations.projection import (
    COCO_EXPORT_FILENAME,
    write_keypoint_set_revision,
)
from mosaic.core.annotations.readers.coco import read_coco_keypoints
from mosaic.core.annotations.sequence_tags import resolve_sequence_tag_revision
from mosaic.core.annotations.tag_table import TagTable, tag_table_payload
from mosaic.core.dataset import Dataset
from mosaic.core.manifest import LabelsScanSource, read_manifest
from mosaic.core.pipeline import label_series_index as label_series_module
from mosaic.core.pipeline.dataset_indexes import iter_dataset_indexes
from mosaic.core.pipeline.file_digest import file_digest
from mosaic.core.pipeline.index_commit import IndexBuild, read_index_frame
from mosaic.core.pipeline.inventory import inventory
from mosaic.core.pipeline.label_series import (
    RESERVED_SERIES,
    SERIES_MARKER,
    TAG_TABLE_KEY,
    TAGS_SERIES,
    LabelRevisionRef,
    SeriesSpec,
    is_under_label_series,
    series_spec,
)
from mosaic.core.pipeline.label_series_index import (
    LabelSeriesCollisionError,
    LabelSeriesTamperedError,
    ResolvedRevision,
    SeveralOrigins,
    latest_revision,
    read_label_series,
    read_revision_manifest,
    resolve_series_refs,
    revision_export,
    write_series_revision,
)
from mosaic.core.pipeline.tracks_raw_index import iter_track_files
from mosaic.core.recording import RecordingKey
from mosaic.core.typed_attribute import TypedAttributeType
from tests.helpers import (
    add_track_sequences,
    copy_of,
    index_a_second_origin,
    make_dataset,
    pose_frame,
    pose_object,
    pose_set,
    revision_file,
    tag_table,
    write_tags,
)


def _frame(x: float, index: int) -> PoseFrame:
    return pose_frame(
        f"media/frames/kmeans/kmeans-d7968c97b0/mouse003/frame_{index:06d}.png",
        pose_object((x, 2.0), (5.0, 6.0)),
        frame_index=index,
    )


def _annotations(ds: Dataset, *xs: float) -> PoseAnnotationSet:
    return pose_set((_frame(x, i) for i, x in enumerate(xs)), image_root=ds.base_dir)


def _save(ds: Dataset, *xs: float, key: str = "17-mice") -> int:
    return write_keypoint_set_revision(
        ds, set_key=key, annotations=_annotations(ds, *xs), origin={"dolt_commit": "c"}
    ).revision


def _revision_directories(ds: Dataset, key: str = "17-mice") -> list[str]:
    """The revision directories under a keypoint set's key, by name."""
    root = ds.get_root("labels_raw") / "keypoints" / key
    return sorted(child.name for child in root.iterdir() if child.is_dir())


# ------------------------------------------------------------------ the writer


def test_a_save_that_changed_nothing_writes_nothing(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "52", name="project")

    first = write_keypoint_set_revision(
        ds,
        set_key="17-mice",
        annotations=_annotations(ds, 1.0),
        origin={"dolt_commit": "a"},
    )
    again = write_keypoint_set_revision(
        ds,
        set_key="17-mice",
        annotations=_annotations(ds, 1.0),
        origin={"dolt_commit": "b"},
    )

    assert (first.revision, first.written) == (1, True)
    assert (again.revision, again.written) == (1, False), "a new origin is not a change"
    assert len(read_label_series(ds, "keypoints")) == 1
    assert _revision_directories(ds) == ["rev1"], "no directory is left for the save"


def test_a_changed_save_is_a_new_revision_and_the_old_one_is_untouched(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "52", name="project")
    first = write_keypoint_set_revision(
        ds, set_key="17-mice", annotations=_annotations(ds, 1.0), origin={}
    )
    before = first.path.read_bytes()

    second = write_keypoint_set_revision(
        ds, set_key="17-mice", annotations=_annotations(ds, 1.5), origin={}
    )

    assert second.revision == 2 and second.written
    assert first.path.read_bytes() == before, "a revision is never rewritten"
    assert second.path.parent.name == "rev2"
    assert file_digest(second.path) == second.digest


def test_a_reverted_state_is_a_new_revision_with_the_old_digest(tmp_path: Path) -> None:
    """History is kept, and identity is content: rev3 names what rev1 named."""
    ds = make_dataset(tmp_path / "52", name="project")
    one = write_keypoint_set_revision(
        ds, set_key="k", annotations=_annotations(ds, 1.0), origin={}
    )
    _ = write_keypoint_set_revision(
        ds, set_key="k", annotations=_annotations(ds, 2.0), origin={}
    )
    three = write_keypoint_set_revision(
        ds, set_key="k", annotations=_annotations(ds, 1.0), origin={}
    )

    assert three.revision == 3
    assert three.digest == one.digest


def test_the_payload_ignores_the_order_frames_were_collected_in(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "52", name="project")
    forward = _annotations(ds, 1.0, 2.0, 3.0)
    backward = pose_set(reversed(forward.frames), image_root=ds.base_dir)

    assert pose_annotations_payload(forward) == pose_annotations_payload(backward)


def test_a_revision_names_its_images_relative_to_the_dataset(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "52", name="project")
    saved = write_keypoint_set_revision(
        ds,
        set_key="17-mice",
        annotations=_annotations(ds, 1.0),
        origin={"dolt_commit": "abc"},
    )

    document = json.loads(saved.path.read_text())
    assert document["frames"][0]["image"].startswith("media/frames/kmeans/")
    assert document["frames"][0]["sequence"] == "mouse003"

    manifest = read_revision_manifest(saved.path)
    assert manifest.origin == {"dolt_commit": "abc"}
    assert manifest.dataset_uuid == ds.uuid
    image_root = saved.path.parent / manifest.image_root
    assert image_root.resolve() == ds.base_dir.resolve()

    reread = read_pose_annotations(saved.path, image_root)
    assert reread.frames[0].sequence == "mouse003"
    assert reread.frames[0].frame_index == 0
    assert reread.resolve(reread.frames[0]).parent.is_relative_to(ds.base_dir)


def test_a_save_records_the_divided_recording_of_each_frame(tmp_path: Path) -> None:
    """The dataset's declaration replaces a recording that the caller set."""
    ds = make_dataset(tmp_path / "52", name="project")
    add_track_sequences(ds, ("night", "h01"), ("day", "h01"))
    ds.set_continuous_groups(("night",))
    stale = FrameRecording(kind="divided", key=RecordingKey("day", ""))
    frames = [
        pose_frame("frames/night/h01/frame_000000.png", group="night", sequence="h01"),
        pose_frame(
            "frames/day/h01/frame_000000.png",
            group="day",
            sequence="h01",
            recording=stale,
        ),
        pose_frame("frames/m01/frame_000000.png", sequence="m01"),
    ]

    saved = write_keypoint_set_revision(
        ds, set_key="k", annotations=pose_set(frames, image_root=ds.base_dir), origin={}
    )

    recorded = {
        frame.image_path.parts[1]: frame.recording
        for frame in read_pose_annotations(saved.path).frames
    }
    assert recorded == {
        "night": FrameRecording(kind="divided", key=RecordingKey("night", "")),
        "day": None,
        "m01": None,
    }


def test_a_group_declared_after_a_save_applies_at_the_next_save(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "52", name="project")
    add_track_sequences(ds, ("night", "h01"))
    frame = pose_frame(
        "frames/night/h01/frame_000000.png", group="night", sequence="h01"
    )
    state = pose_set([frame], image_root=ds.base_dir)

    first = write_keypoint_set_revision(ds, set_key="k", annotations=state, origin={})
    ds.set_continuous_groups(("night",))
    second = write_keypoint_set_revision(ds, set_key="k", annotations=state, origin={})

    assert (first.revision, second.revision, second.written) == (1, 2, True)
    assert read_pose_annotations(first.path).frames[0].recording is None
    assert read_pose_annotations(second.path).frames[0].recording == FrameRecording(
        kind="divided", key=RecordingKey("night", "")
    )


def test_every_revision_carries_a_coco_export_of_its_state(tmp_path: Path) -> None:
    """What another tool reads sits beside what mosaic reads, and says the same."""
    ds = make_dataset(tmp_path / "52", name="project")
    saved = write_keypoint_set_revision(
        ds, set_key="17-mice", annotations=_annotations(ds, 1.0, 2.0), origin={}
    )

    export = revision_export(saved.path, COCO_EXPORT_FILENAME)
    image_root = saved.path.parent / read_revision_manifest(saved.path).image_root
    reread = read_coco_keypoints(export, image_root)

    assert export.parent == saved.path.parent
    assert [frame.video for frame in reread.frames] == ["mouse003", "mouse003"]
    assert [frame.frame_index for frame in reread.frames] == [0, 1]
    assert reread.frames[0].objects[0].keypoints[0].x == 1.0


def test_an_export_edited_after_the_fact_is_refused_where_it_is_read(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "52", name="project")
    saved = write_keypoint_set_revision(
        ds, set_key="17-mice", annotations=_annotations(ds, 1.0), origin={}
    )
    export = saved.path.parent / COCO_EXPORT_FILENAME
    _ = export.write_text(export.read_text().replace("1.0", "1.25"))

    with pytest.raises(LabelSeriesTamperedError, match="immutable"):
        _ = revision_export(saved.path, COCO_EXPORT_FILENAME)


def test_a_tampered_export_names_its_place_in_the_series_layout(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "52", name="project")
    saved = write_keypoint_set_revision(
        ds, set_key="17-mice", annotations=_annotations(ds, 1.0), origin={}
    )
    export = saved.path.parent / COCO_EXPORT_FILENAME
    _ = export.write_text(export.read_text().replace("1.0", "1.25"))

    with pytest.raises(LabelSeriesTamperedError) as raised:
        _ = revision_export(saved.path, COCO_EXPORT_FILENAME)

    assert (
        raised.value.path == f"labels_raw/keypoints/17-mice/rev1/{COCO_EXPORT_FILENAME}"
    )
    assert str(export) in str(raised.value), "the message names the absolute file"


def test_an_export_the_series_does_not_declare_is_refused(tmp_path: Path) -> None:
    """Every revision holds the same exports, so a consumer can count on them."""
    ds = make_dataset(tmp_path / "52", name="project")

    with pytest.raises(ValueError, match="exports"):
        _ = write_series_revision(
            ds, series="keypoints", key="k", payload=b"{}", origin={}, n_records=0
        )


def test_two_saves_landing_together_never_share_a_number(tmp_path: Path) -> None:
    """Several annotators work in one set, so two closes can arrive at once."""
    ds = make_dataset(tmp_path / "52", name="project")
    results: list[int] = []
    errors: list[BaseException] = []

    def save(x: float) -> None:
        try:
            own = Dataset(manifest_path=ds.manifest_path).load()
            results.append(_save(own, x))
        except BaseException as exc:  # noqa: BLE001 - reported by the assertion below
            errors.append(exc)

    threads = [threading.Thread(target=save, args=(float(i),)) for i in range(1, 9)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert len(set(results)) == 8, "eight states, eight numbers"
    rows = read_label_series(ds, "keypoints")
    assert sorted(int(r) for r in rows["revision"]) == sorted(results), (
        "and no lost row"
    )
    assert set(_revision_directories(ds)) == {f"rev{number}" for number in results}, (
        "and no directory of a save that was renumbered"
    )


def test_a_build_that_runs_twice_creates_one_revision_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "52", name="project")
    calls: list[Path] = []
    real = label_series_module.write_index_file

    def build_twice[V](path: Path, build: Callable[[pd.DataFrame], IndexBuild[V]]) -> V:
        calls.append(path)
        _ = build(read_index_frame(path))
        return real(path, build)

    monkeypatch.setattr(label_series_module, "write_index_file", build_twice)

    assert _save(ds, 1.0) == 1

    assert len(calls) == 1
    assert _revision_directories(ds) == ["rev1"]


def test_two_saves_whose_reservations_commit_in_reverse_order_end_with_the_later_commit_latest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "52", name="project")
    real = label_series_module.write_index_file
    entered: list[bool] = []
    committed_first: list[int] = []

    def let_another_save_commit_first[V](
        path: Path, build: Callable[[pd.DataFrame], IndexBuild[V]]
    ) -> V:
        if not entered:
            entered.append(True)
            committed_first.append(_save(ds, 2.0))
        return real(path, build)

    monkeypatch.setattr(
        label_series_module, "write_index_file", let_another_save_commit_first
    )

    later = _save(ds, 1.0)

    assert committed_first == [2]
    assert later == 3, "reserved as 1, then renumbered above the revision indexed since"
    rows = read_label_series(ds, "keypoints")
    assert sorted(int(r) for r in rows["revision"]) == [2, 3]
    latest = latest_revision(rows, origin_uuid=ds.uuid or "", key="17-mice")
    assert latest is not None
    reference = make_dataset(tmp_path / "reference", name="project")
    _ = _save(reference, 1.0)
    saved_later = read_label_series(reference, "keypoints")["digest"].iloc[0]
    assert latest["digest"] == saved_later
    assert _revision_directories(ds) == ["rev2", "rev3"]


def test_a_directory_another_save_reserved_first_moves_the_number_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "52", name="project")
    key_root = ds.get_root("labels_raw") / "keypoints" / "17-mice"
    real = label_series_module.revision_dirname
    reserved: list[Path] = []

    def reserve_the_first_number_elsewhere(revision: int) -> str:
        name = real(revision)
        if not reserved:
            reserved.append(key_root / name)
            reserved[0].mkdir()
        return name

    monkeypatch.setattr(
        label_series_module, "revision_dirname", reserve_the_first_number_elsewhere
    )

    assert _save(ds, 1.0) == 2
    assert list(reserved[0].iterdir()) == [], "the other save's directory is left alone"
    assert _revision_directories(ds) == ["rev1", "rev2"]


def test_a_number_is_never_reused_after_a_lost_row(tmp_path: Path) -> None:
    """A crash between the directory and the row leaves the number occupied."""
    ds = make_dataset(tmp_path / "52", name="project")
    _ = _save(ds, 1.0)
    orphan = ds.get_root("labels_raw") / "keypoints" / "17-mice" / "rev2"
    orphan.mkdir()

    assert _save(ds, 2.0) == 3


def test_a_folder_that_already_has_the_name_is_refused(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "52", name="project")
    squatter = ds.get_root("labels_raw") / "keypoints"
    squatter.mkdir(parents=True)
    _ = (squatter / "session1.csv").write_text("Behavior,Start\n")

    with pytest.raises(LabelSeriesCollisionError, match="not a label series"):
        _ = _save(ds, 1.0)
    assert not (squatter / SERIES_MARKER).exists()


@pytest.mark.parametrize("key", ["", ".", "..", "rev3", "a/b"])
def test_a_key_has_to_name_one_directory(tmp_path: Path, key: str) -> None:
    ds = make_dataset(tmp_path / "52", name="project")
    with pytest.raises(ValueError):
        _ = write_series_revision(
            ds, series="keypoints", key=key, payload=b"{}", origin={}, n_records=0
        )


def test_the_rule_is_declared_not_inferred() -> None:
    assert series_spec("keypoints").unit == "set"
    tags = series_spec("tags")
    assert (tags.unit, tags.payload_filename, tags.format, tags.exports) == (
        "set",
        "tags.mosaic.json",
        "mosaic-tags",
        (),
    )
    with pytest.raises(KeyError, match="unknown"):
        _ = series_spec("poses")


def test_the_behavior_series_is_declared_and_no_name_is_reserved() -> None:
    assert series_spec("behavior") == SeriesSpec(
        name="behavior",
        unit="set",
        payload_filename="events.mosaic.json",
        format="mosaic-behavior-events",
        exports=("events.csv",),
    )
    assert RESERVED_SERIES == frozenset()
    source = LabelsScanSource(id="a", path="/x", series="behavior")
    assert source.series == "behavior"


# ------------------------------------------------------------- the boundary


def test_a_per_sequence_scan_never_indexes_a_series_file(tmp_path: Path) -> None:
    """The leak this prevents: a projected file read as an uploaded label file."""
    ds = make_dataset(tmp_path / "52", name="project")
    _ = _save(ds, 1.0)
    labels_raw = ds.get_root("labels_raw")
    uploaded = labels_raw / "session1.json"
    _ = uploaded.write_text("{}")

    found = [
        path for path, _stat in iter_track_files([labels_raw], ["*.json", "*.csv"])
    ]

    assert found == [uploaded.resolve()] or found == [uploaded]
    assert is_under_label_series(labels_raw / "keypoints" / "index.csv")
    assert is_under_label_series(
        labels_raw / "keypoints" / "17-mice" / "rev1" / "manifest.json"
    )


def test_a_per_sequence_scan_never_indexes_a_tags_file(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "52", name="project")
    table = tag_table(
        {("g", "s1"): {"condition": "treated"}}, {"condition": "categorical"}
    )
    _ = write_tags(ds, table)
    labels_raw = ds.get_root("labels_raw")
    uploaded = labels_raw / "session1.json"
    _ = uploaded.write_text("{}")

    found = [
        path for path, _stat in iter_track_files([labels_raw], ["*.json", "*.csv"])
    ]

    assert found == [uploaded.resolve()] or found == [uploaded]
    assert is_under_label_series(
        labels_raw / "tags" / "dataset" / "rev1" / "tags.mosaic.json"
    )


def test_a_users_own_keypoints_folder_is_still_walked(tmp_path: Path) -> None:
    """Recognized by the marker, never by the name."""
    elsewhere = tmp_path / "exports" / "keypoints"
    elsewhere.mkdir(parents=True)
    mine = elsewhere / "trial.csv"
    _ = mine.write_text("x")

    found = [
        path.name for path, _stat in iter_track_files([tmp_path / "exports"], ["*.csv"])
    ]

    assert found == ["trial.csv"]
    assert not is_under_label_series(mine)


def test_a_series_index_is_visible_to_the_portability_passes(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "52", name="project")
    assert all("keypoints" not in str(i.path) for i in iter_dataset_indexes(ds))

    _ = _save(ds, 1.0)

    series = [i for i in iter_dataset_indexes(ds) if i.path.parent.name == "keypoints"]
    assert [i.root_key for i in series] == ["labels_raw"]


# ------------------------------------------------------------- claiming revisions


def _library(tmp_path: Path, project: Dataset, *files: str) -> Dataset:
    library = make_dataset(tmp_path / "libraries" / "7", name="library")
    library.add_scan_source(
        LabelsScanSource(
            id="p52-17",
            path=str(project.get_root("labels_raw") / "keypoints" / "17-mice"),
            files=files,
            series="keypoints",
        )
    )
    _ = library.scan_labels()
    return library


def test_a_library_claims_exactly_the_revisions_it_names(tmp_path: Path) -> None:
    project = make_dataset(tmp_path / "52", name="project")
    for x in (1.0, 2.0, 3.0):
        _ = _save(project, x)

    library = _library(tmp_path, project, revision_file(2))

    rows = read_label_series(library, "keypoints")
    assert [int(r) for r in rows["revision"]] == [2]
    assert rows.iloc[0]["origin_uuid"] == project.uuid, "which dataset it came from"
    assert rows.iloc[0]["source_id"] == "p52-17"
    assert Path(rows.iloc[0]["abs_path"]).is_absolute(), (
        "a file the library does not own"
    )
    assert (library.get_root("labels_raw") / "keypoints" / SERIES_MARKER).is_file()


def test_the_series_source_survives_a_manifest_round_trip(tmp_path: Path) -> None:
    project = make_dataset(tmp_path / "52", name="project")
    _ = _save(project, 1.0)
    library = _library(tmp_path, project, revision_file(1))
    library.set_notes("the library of group 7")

    reread = read_manifest(library.manifest_path)

    assert reread.manifest_version == 3
    assert reread.sources.labels[0].series == "keypoints"
    assert reread.sources.labels[0].files == (revision_file(1),)
    assert reread.notes == "the library of group 7"


def test_a_rescan_replaces_what_the_source_claims_and_keeps_the_rest(
    tmp_path: Path,
) -> None:
    project = make_dataset(tmp_path / "52", name="project")
    for x in (1.0, 2.0):
        _ = _save(project, x)
    library = _library(tmp_path, project, revision_file(1))
    _ = _save(library, 9.0, key="own-set")

    _ = library.add_source_files("labels", "p52-17", [revision_file(2)])
    _ = library.scan_labels()

    rows = read_label_series(library, "keypoints")
    assert sorted((r["key"], int(r["revision"])) for _, r in rows.iterrows()) == [
        ("17-mice", 1),
        ("17-mice", 2),
        ("own-set", 1),
    ], "a row the library wrote itself sits under no source, so it survives"


def test_un_importing_a_revision_drops_its_row_from_the_series_index(
    tmp_path: Path,
) -> None:
    project = make_dataset(tmp_path / "52", name="project")
    for x in (1.0, 2.0):
        _ = _save(project, x)
    library = _library(tmp_path, project, revision_file(1), revision_file(2))

    removed = library.remove_source_files("labels", "p52-17", [revision_file(1)])

    assert removed == 1
    assert [int(r) for r in read_label_series(library, "keypoints")["revision"]] == [2]


def test_a_revision_edited_after_the_fact_is_refused(tmp_path: Path) -> None:
    project = make_dataset(tmp_path / "52", name="project")
    _ = _save(project, 1.0)
    payload = project.get_root("labels_raw") / "keypoints/17-mice" / revision_file(1)
    _ = payload.write_text(payload.read_text().replace("1.0", "1.25"))

    with pytest.raises(LabelSeriesTamperedError, match="immutable"):
        _ = _library(tmp_path, project, revision_file(1))


def test_a_claimed_revision_edited_after_the_fact_names_its_place_in_the_layout(
    tmp_path: Path,
) -> None:
    project = make_dataset(tmp_path / "52", name="project")
    _ = _save(project, 1.0)
    payload = project.get_root("labels_raw") / "keypoints/17-mice" / revision_file(1)
    _ = payload.write_text(payload.read_text().replace("1.0", "1.25"))

    with pytest.raises(LabelSeriesTamperedError) as raised:
        _ = _library(tmp_path, project, revision_file(1))

    assert raised.value.path == f"labels_raw/keypoints/17-mice/{revision_file(1)}"
    assert str(payload) in str(raised.value), "the message names the absolute file"


def test_a_series_source_refuses_the_per_sequence_knobs() -> None:
    with pytest.raises(ValueError, match="do not apply"):
        _ = LabelsScanSource(
            id="a", path="/x", series="keypoints", src_format="boris_aggregated_csv"
        )


def test_a_series_never_enters_a_sequence_composition(tmp_path: Path) -> None:
    """A composition that moved on every save would block every derivative."""
    ds = make_dataset(tmp_path / "52", name="project")
    sequences = ds.base_dir / "sequences.csv"
    before = sequences.read_bytes() if sequences.exists() else b""

    _ = _save(ds, 1.0)
    _ = _save(ds, 2.0)

    after = sequences.read_bytes() if sequences.exists() else b""
    assert after == before
    assert (
        not (ds.get_root("labels_raw") / "index.csv").exists()
        or "keypoints" not in (ds.get_root("labels_raw") / "index.csv").read_text()
    )


# ------------------------------------------------------------------ the inventory


def test_the_inventory_reports_a_set_and_its_revisions(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "52", name="project")
    for x in (1.0, 2.0):
        _ = _save(ds, x)

    found = inventory(ds, kinds=["label-series"])

    assert len(found.records) == 1
    record = found.records[0]
    assert record.ref.kind == "label-series"
    assert record.coverage.target == frozenset({"1", "2"})
    assert record.status == "complete"


def test_a_library_sees_a_vanished_project_as_a_row_with_no_file(
    tmp_path: Path,
) -> None:
    project = make_dataset(tmp_path / "52", name="project")
    _ = _save(project, 1.0)
    library = _library(tmp_path, project, revision_file(1))

    (project.get_root("labels_raw") / "keypoints/17-mice" / revision_file(1)).unlink()

    record = inventory(library, kinds=["label-series"]).records[0]
    assert record.status != "complete"
    assert record.orphan_rows == frozenset({"1"})


# --------------------------------------------------------------- across a link

TAG_TYPES: dict[str, TypedAttributeType] = {"treatment": "categorical"}


def _tags(value: str) -> TagTable:
    return tag_table({("g", "s1"): {"treatment": value}}, TAG_TYPES)


def _latest_ref(revision: int | None = None, origin_uuid: str = "") -> LabelRevisionRef:
    return LabelRevisionRef(
        key=TAG_TABLE_KEY, revision=revision, origin_uuid=origin_uuid
    )


def _resolve(ds: Dataset, ref: LabelRevisionRef) -> ResolvedRevision:
    (resolved,) = resolve_series_refs(ds, TAGS_SERIES, (ref,), kind="any-op")
    return resolved


@pytest.fixture
def linked_pair(tmp_path: Path) -> tuple[Dataset, Dataset]:
    """A source holding revisions 1 to 3 of the tag table, and a copy linking it."""
    source = make_dataset(tmp_path / "source", name="source")
    for value in ("a", "b", "c"):
        _ = write_tags(source, _tags(value))
    return source, copy_of(source, tmp_path / "copy")


def test_a_reference_on_a_copy_resolves_the_sources_latest_revision(
    linked_pair: tuple[Dataset, Dataset],
) -> None:
    source, copy = linked_pair

    resolved = _resolve(copy, _latest_ref())

    assert (resolved.origin_uuid, resolved.revision) == (source.uuid, 3)
    assert resolved.payload.is_relative_to(source.base_dir.resolve())
    assert resolved.payload.read_bytes() == tag_table_payload(_tags("c"))


def test_a_revision_changed_in_the_source_names_the_same_path_read_through_a_copy(
    linked_pair: tuple[Dataset, Dataset],
) -> None:
    source, copy = linked_pair
    payload = _resolve(source, _latest_ref()).payload
    _ = payload.write_bytes(payload.read_bytes() + b" ")

    with pytest.raises(LabelSeriesTamperedError) as raised:
        _ = _resolve(copy, _latest_ref())

    assert raised.value.path == f"labels_raw/tags/{TAG_TABLE_KEY}/rev3/{payload.name}"
    assert str(payload) in str(raised.value), "the message names the source's file"


def test_a_changed_save_on_a_copy_follows_the_sources_numbering(
    linked_pair: tuple[Dataset, Dataset],
) -> None:
    source, copy = linked_pair

    saved = write_tags(copy, _tags("d"))

    assert (saved.written, saved.revision, saved.origin_uuid) == (True, 4, copy.uuid)
    assert saved.path.is_relative_to(copy.base_dir)
    assert len(read_label_series(source, TAGS_SERIES)) == 3
    latest = _resolve(copy, _latest_ref())
    assert (latest.origin_uuid, latest.revision) == (copy.uuid, 4)
    earlier = _resolve(copy, _latest_ref(revision=2))
    assert (earlier.origin_uuid, earlier.revision) == (source.uuid, 2)

    _ = write_tags(source, _tags("e"))

    after = _resolve(copy, _latest_ref())
    assert (after.origin_uuid, after.revision) == (copy.uuid, 4), (
        "a later save in the source does not displace the copy's own latest"
    )


def test_a_save_of_the_sources_state_on_a_copy_writes_nothing(
    linked_pair: tuple[Dataset, Dataset],
) -> None:
    source, copy = linked_pair

    saved = write_tags(copy, _tags("c"))

    assert (saved.written, saved.revision, saved.origin_uuid) == (
        False,
        3,
        source.uuid,
    )
    assert saved.path == _resolve(source, _latest_ref()).payload
    assert read_label_series(copy, TAGS_SERIES).empty


def test_a_reference_naming_an_origin_reads_the_first_dataset_holding_it(
    linked_pair: tuple[Dataset, Dataset],
) -> None:
    source, copy = linked_pair
    _ = write_tags(copy, _tags("d"))

    from_source = _resolve(copy, _latest_ref(origin_uuid=source.uuid or ""))
    from_copy = _resolve(copy, _latest_ref(origin_uuid=copy.uuid or ""))

    assert (from_source.origin_uuid, from_source.revision) == (source.uuid, 3)
    assert (from_copy.origin_uuid, from_copy.revision) == (copy.uuid, 4)


def test_several_origins_are_refused_only_within_one_dataset(
    linked_pair: tuple[Dataset, Dataset],
) -> None:
    source, copy = linked_pair
    other = index_a_second_origin(source)

    with pytest.raises(SeveralOrigins) as raised:
        _ = _resolve(copy, _latest_ref())
    assert raised.value.origins == tuple(sorted((source.uuid or "", other)))

    saved = write_tags(copy, _tags("d"))

    resolved = _resolve(copy, _latest_ref())
    assert (resolved.origin_uuid, resolved.revision) == (copy.uuid, saved.revision), (
        "the copy's rows and the source's do not combine into one match"
    )


def test_a_copy_resolves_a_tag_revision_of_its_source(
    linked_pair: tuple[Dataset, Dataset],
) -> None:
    source, copy = linked_pair

    latest = resolve_sequence_tag_revision(copy, kind="any-op")
    named = resolve_sequence_tag_revision(copy, 2, kind="any-op")

    assert latest is not None and named is not None
    assert (latest.origin_uuid, latest.revision) == (source.uuid, 3)
    assert (named.origin_uuid, named.revision) == (source.uuid, 2)
