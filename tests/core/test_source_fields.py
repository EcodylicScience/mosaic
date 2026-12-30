"""One builder of scan sources for the CLI and the MCP, and the locked writers beside it."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pytest

from mosaic.core.dataset import open_dataset
from mosaic.core.manifest import (
    LabelsScanSource,
    MediaClock,
    MediaDivision,
    MediaScanSource,
    TracksScanSource,
)
from mosaic.core.source_fields import (
    SourceFields,
    SourceFieldsInvalid,
    scan_source_from_fields,
)
from tests.helpers import make_dataset


def test_each_kind_is_built_with_its_own_fields() -> None:
    tracks = scan_source_from_fields(
        SourceFields(
            kind="tracks",
            path="/data/calms",
            patterns=("*.npy",),
            src_format="calms21_npy",
            multi_sequences_per_file=True,
            group_from="filename",
        )
    )
    media = scan_source_from_fields(
        SourceFields(kind="media", path="/data/videos", extensions=("mp4",))
    )
    listed = scan_source_from_fields(
        SourceFields(kind="labels", path="/data/labels", id="ann", files=("a.csv",))
    )

    assert isinstance(tracks, TracksScanSource)
    assert (tracks.id, tracks.multi_sequences_per_file) == ("calms", True)
    assert isinstance(media, MediaScanSource)
    assert media.extensions == (".mp4",)
    assert isinstance(listed, LabelsScanSource)
    assert (listed.id, listed.mode) == ("ann", "files")


def test_a_media_source_takes_a_division() -> None:
    divided = scan_source_from_fields(
        SourceFields(
            kind="media",
            path="/data/stores",
            divide_frames=60000,
            recording_identity="camera",
            recording_name="cam7",
        )
    )
    whole = scan_source_from_fields(SourceFields(kind="media", path="/data/stores"))

    assert isinstance(divided, MediaScanSource)
    assert divided.division == MediaDivision(
        frames=60000, identity="camera", name="cam7"
    )
    assert isinstance(whole, MediaScanSource)
    assert whole.division is None


def test_a_media_source_takes_an_entry_pattern_and_camera_sets() -> None:
    pattern = r"^(?P<sequence>[^/]+)/(?P<camera>[^/]+)\.mp4$"
    sets = (("21000001", "21000002"), ("cam-a", "cam-b"))

    source = scan_source_from_fields(
        SourceFields(
            kind="media",
            path="/data/videos",
            entry_pattern=pattern,
            camera_sets=sets,
        )
    )

    assert source == MediaScanSource(
        id="videos", path="/data/videos", entry_pattern=pattern, camera_sets=sets
    )


def test_a_media_source_takes_a_clock() -> None:
    source = scan_source_from_fields(
        SourceFields(
            kind="media",
            path="/data/videos",
            clock={"kind": "rate_offset", "offset_s": {"": 0.5}},
        )
    )

    assert source == MediaScanSource(
        id="videos",
        path="/data/videos",
        clock=MediaClock(kind="rate_offset", offset_s={"": 0.5}),
    )


def test_a_clock_offset_takes_a_whole_float_and_a_numeric_string() -> None:
    source = scan_source_from_fields(
        SourceFields(
            kind="media",
            path="/v",
            clock={
                "kind": "frame_number_offset",
                "frame_number_offset": {"a": 79.0, "b": "3"},
                "offset_s": {"a": "0.5"},
            },
        )
    )

    assert isinstance(source, MediaScanSource)
    assert source.clock == MediaClock(
        kind="frame_number_offset",
        frame_number_offset={"a": 79, "b": 3},
        offset_s={"a": 0.5},
    )


@pytest.mark.parametrize(
    ("clock", "fragment"),
    [
        ({}, r"clock\.kind: Field required"),
        ({"kind": "affine"}, r"clock\.kind: Input should be"),
        ({"kind": "rate_offset"}, "offset_s is required"),
        ({"kind": "frame_number_offset"}, "frame_number_offset is required"),
        (
            {"kind": "timestamps", "frame_number_offset": {"a": 1}},
            "frame_number_offset applies only to",
        ),
        (
            {"kind": "rate_offset", "offset_s": {}, "reader": "frametimes_npy"},
            "reader applies only to",
        ),
        (
            {
                "kind": "frame_number_offset",
                "frame_number_offset": {"a": 1},
                "reader": "frametimes_npy",
            },
            "reader applies only to",
        ),
        (
            {"kind": "timestamps", "offset_s": {"a": float("inf")}},
            r"clock\.offset_s\.a: Input should be a finite number",
        ),
        (
            {"kind": "timestamps", "offset_s": {"a": float("nan")}},
            r"clock\.offset_s\.a: Input should be a finite number",
        ),
        (
            {"kind": "frame_number_offset", "frame_number_offset": {"a": 0.5}},
            r"clock\.frame_number_offset\.a: Input should be a valid integer",
        ),
        (
            {"kind": "timestamps", "offset_s": {"a": True}},
            r"clock\.offset_s\.a: a boolean is not a number",
        ),
        (
            {"kind": "frame_number_offset", "frame_number_offset": {"b": False}},
            r"clock\.frame_number_offset\.b: a boolean is not a number",
        ),
        ({"kind": "timestamps", "reader": "csv"}, r"clock\.reader: Input should be"),
        ({"kind": "timestamps", "clock_id": ""}, r"clock\.clock_id: .*blank or padded"),
        (
            {"kind": "timestamps", "clock_id": "  "},
            r"clock\.clock_id: .*blank or padded",
        ),
        (
            {"kind": "timestamps", "clock_id": " rig "},
            r"clock\.clock_id: .*blank or padded",
        ),
        (
            {"kind": "timestamps", "offsets": {}},
            r"clock\.offsets: Extra inputs are not permitted",
        ),
    ],
)
def test_a_clock_that_does_not_hold_together_is_refused_naming_the_field(
    clock: dict[str, object], fragment: str
) -> None:
    fields = SourceFields(kind="media", path="/v", clock=clock)

    with pytest.raises(SourceFieldsInvalid, match=fragment):
        _ = scan_source_from_fields(fields)


@pytest.mark.parametrize(
    ("fields", "fragment"),
    [
        (
            SourceFields(kind="tracks", path="/t", clock={"kind": "timestamps"}),
            "clock does not apply to a tracks source",
        ),
        (
            SourceFields(kind="labels", path="/l", clock={"kind": "timestamps"}),
            "clock does not apply to a labels source",
        ),
        (
            SourceFields(kind="media", path="/v", patterns=("*.mp4",)),
            "patterns does not apply to a media source",
        ),
        (
            SourceFields(kind="tracks", path="/t", layout="stem"),
            "layout does not apply to a tracks source",
        ),
        (
            SourceFields(kind="tracks", path="/t", files=("a.npy",), patterns=("*",)),
            "a file list and patterns",
        ),
        (
            SourceFields(kind="tracks", path="/t", series="keypoints"),
            "series applies to labels",
        ),
        (
            SourceFields(kind="labels", path="/l", series="k", src_format="x"),
            "series and src_format",
        ),
        (
            SourceFields(kind="tracks", path="/t", src_format=" "),
            "src_format must not be empty",
        ),
        (
            SourceFields(kind="tracks", path="/t", divide_frames=60000),
            "divide_frames does not apply to a tracks source",
        ),
        (
            SourceFields(kind="labels", path="/l", recording_name="r"),
            "recording_name does not apply to a labels source",
        ),
        (
            SourceFields(kind="tracks", path="/t", entry_pattern="(?P<sequence>a)"),
            "entry_pattern does not apply to a tracks source",
        ),
        (
            SourceFields(kind="tracks", path="/t", camera_sets=(("a", "b"),)),
            "camera_sets does not apply to a tracks source",
        ),
        (
            SourceFields(kind="labels", path="/l", entry_pattern="(?P<sequence>a)"),
            "entry_pattern does not apply to a labels source",
        ),
        (
            SourceFields(kind="labels", path="/l", camera_sets=(("a", "b"),)),
            "camera_sets does not apply to a labels source",
        ),
        (
            SourceFields(kind="media", path="/v", recording_identity="camera"),
            "recording_identity applies only beside divide_frames",
        ),
        (
            SourceFields(kind="media", path="/v", divide_frames=0),
            "greater than 0",
        ),
        (
            SourceFields(
                kind="media", path="/v", divide_frames=600, recording_name="a__b"
            ),
            "contains '__'",
        ),
    ],
)
def test_fields_that_do_not_make_one_source_are_refused(
    fields: SourceFields, fragment: str
) -> None:
    with pytest.raises(SourceFieldsInvalid, match=fragment):
        _ = scan_source_from_fields(fields)


def test_a_locked_declaration_keeps_what_another_writer_saved(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    other = open_dataset(ds.manifest_path)
    other.manifest.notes = "written by another process"
    other.save()

    ds.declare_scan_source(
        TracksScanSource(
            id="calms",
            path=str(tmp_path),
            patterns=("*.npy",),
            src_format="calms21_npy",
        )
    )
    ds.update_tags({"species": "mouse"})
    orphaned = ds.undeclare_scan_source("tracks", "calms")

    reread = open_dataset(ds.manifest_path).manifest
    assert reread.notes == "written by another process"
    assert [(tag.name, tag.type, tag.value) for tag in reread.tags] == [
        ("species", "text", "mouse")
    ]
    assert not reread.sources.tracks
    assert orphaned == 0


def test_tags_take_the_type_of_their_first_value_and_keep_it(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")

    ds.update_tags({"n": 2, "rate": 1.5, "pilot": None, "ok": True})
    with pytest.raises(ValueError):
        ds.update_tags({"n": "two"})
    with pytest.raises(KeyError, match="no tag named 'absent'"):
        ds.update_tags({}, remove=["absent"])

    types = {tag.name: tag.type for tag in open_dataset(ds.manifest_path).manifest.tags}
    assert types == {"n": "int", "rate": "float", "pilot": "label", "ok": "bool"}


def test_a_path_pattern_reaches_the_source_and_is_refused_beside_a_stem_pattern() -> (
    None
):
    source = scan_source_from_fields(
        SourceFields(
            kind="tracks", path="/d", group_path_pattern=r"Behavior_data/([^/]+)/"
        )
    )
    assert isinstance(source, TracksScanSource)
    assert source.group_path_pattern == r"Behavior_data/([^/]+)/"

    with pytest.raises(SourceFieldsInvalid, match="group_pattern"):
        _ = scan_source_from_fields(
            SourceFields(
                kind="tracks",
                path="/d",
                group_pattern="(a)",
                group_path_pattern="(b)/",
            )
        )


@pytest.mark.parametrize(
    "fields",
    [
        SourceFields(kind="media", path="/v", group_path_pattern="(a)/"),
        SourceFields(
            kind="labels", path="/l", series="keypoints", group_path_pattern="(a)/"
        ),
    ],
)
def test_a_path_pattern_does_not_apply_to_media_or_a_series(
    fields: SourceFields,
) -> None:
    with pytest.raises(SourceFieldsInvalid, match="group_path_pattern"):
        _ = scan_source_from_fields(fields)


@pytest.mark.parametrize("kind", ["tracks", "labels"])
def test_a_sequence_path_pattern_reaches_a_tracks_and_a_labels_source(
    kind: Literal["tracks", "labels"],
) -> None:
    source = scan_source_from_fields(
        SourceFields(kind=kind, path="/d", sequence_path_pattern=r"^([^/]+)/(day\d)/")
    )

    assert isinstance(source, (TracksScanSource, LabelsScanSource))
    assert source.sequence_path_pattern == r"^([^/]+)/(day\d)/"


def test_a_sequence_path_pattern_does_not_apply_to_media() -> None:
    with pytest.raises(SourceFieldsInvalid, match="sequence_path_pattern"):
        _ = scan_source_from_fields(
            SourceFields(kind="media", path="/v", sequence_path_pattern="(a)/")
        )


def test_a_sequence_path_pattern_is_refused_beside_a_series() -> None:
    with pytest.raises(SourceFieldsInvalid, match="series.*sequence_path_pattern"):
        _ = scan_source_from_fields(
            SourceFields(
                kind="labels",
                path="/l",
                series="keypoints",
                sequence_path_pattern="(a)/",
            )
        )


@pytest.mark.parametrize(
    ("fields", "fragment"),
    [
        (
            SourceFields(
                kind="tracks",
                path="/d",
                multi_sequences_per_file=True,
                sequence_path_pattern="^([^/]+)/",
            ),
            "multi_sequences_per_file",
        ),
        (
            SourceFields(kind="tracks", path="/d", sequence_path_pattern="^day"),
            "no capture group",
        ),
        (
            SourceFields(kind="tracks", path="/d", sequence_path_pattern="(unclosed"),
            "not a regular expression",
        ),
    ],
)
def test_a_sequence_path_pattern_that_names_no_sequence_is_refused(
    fields: SourceFields, fragment: str
) -> None:
    with pytest.raises(SourceFieldsInvalid, match=fragment) as caught:
        _ = scan_source_from_fields(fields)

    assert "sequence_path_pattern" in str(caught.value)
