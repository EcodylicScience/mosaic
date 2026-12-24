"""Which camera a variant made without a camera term read, and whether it can move.

The camera of each entry comes from the tracker's run row, from the completion marker
of an inference run, or from the first camera that the entry lists. A variant moves
only when every entry holds several cameras and was read from the same one.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.composition import MediaMember, media_composition
from mosaic.core.pipeline.entry_cameras import indexed_cameras
from mosaic.core.pipeline.inventory.cameras import resolved_pairs
from mosaic.core.pipeline.markers import PhaseMarker, write_phase_marker
from mosaic.core.pipeline.preprocess_layout import media_variant_path
from mosaic.core.pipeline.reconcile_cameras import (
    CameraReaddress,
    camera_readdress,
)
from mosaic.core.pipeline.run_commands import camera_run_clause
from mosaic.core.pipeline.sequence_index import media_compositions_for
from mosaic.core.pipeline.tracks_identity import (
    read_tracks_variant,
    tracks_run_id,
    write_tracks_variant,
)
from mosaic.core.pipeline.tracks_index import read_tracks_index
from tests.helpers import (
    PRE_CAMERA_TRACKER_HEADERS,
    PRE_CAMERA_TRACKS_HEADER,
    MediaClip,
    PreCameraEntry,
    add_media_variant,
    add_tracks_table,
    count_index_reads,
    drop_camera_column,
    make_dataset,
    record_variant_camera,
    set_tracks_cell,
    track_table,
    tree_snapshot,
    write_media_index,
    write_pre_camera_variant,
)

_A: Entry = ("", "seq_a")
_B: Entry = ("", "seq_b")
_SINGLE: Entry = ("", "seq_single")
_MEDIA = "preprocess.0.1-aaaaaaaaaa"
# The inference ops at these versions ran the cameras of an entry one at a time.
_VERSIONS = {"infer-points": "0.5", "infer-pose": "0.5", "infer-localizer": "0.4"}


def _version(kind: str) -> str:
    return _VERSIONS.get(kind, "0.1")


def _write(
    ds: Dataset,
    kind: str,
    entries: Sequence[PreCameraEntry],
    *,
    settings: Mapping[str, object] | None = None,
) -> str:
    """Write the variant of a run of *kind* at a version that tells its camera."""
    return write_pre_camera_variant(
        ds, kind, entries, settings=settings, version=_version(kind)
    )


def _dataset(base: Path) -> Dataset:
    """Two entries of the cameras ``left`` and ``right``, and one of ``left`` alone."""
    ds = make_dataset(base)
    write_media_index(
        ds,
        [
            MediaClip(
                sequence=sequence,
                camera=camera,
                filename=f"{sequence}-{camera}.mp4",
                video_uuid=f"{sequence}-{camera}",
            )
            for sequence, cameras in (
                ("seq_a", ("left", "right")),
                ("seq_b", ("left", "right")),
                ("seq_single", ("left",)),
            )
            for camera in cameras
        ],
    )
    return ds


def _clip(ds: Dataset, camera: str, sequence: str = "seq_a") -> Path:
    return ds.get_root("media_raw") / f"{sequence}-{camera}.mp4"


def _readdress(ds: Dataset, variant: str) -> CameraReaddress | None:
    sidecar = read_tracks_variant(ds.get_root("tracks"), variant)
    assert sidecar is not None
    rows = read_tracks_index(ds)
    return camera_readdress(
        ds,
        sidecar,
        rows[rows["run_id"] == variant],
        cameras=indexed_cameras(ds),
        resolved=resolved_pairs(ds),
    )


def _selected(ds: Dataset, variant: str) -> CameraReaddress:
    found = _readdress(ds, variant)
    assert found is not None
    return found


def _recovered(found: CameraReaddress) -> list[tuple[str, str, str | None]]:
    return [(item.entry[1], item.camera, item.route) for item in found.entries]


def _track_per_camera(
    ds: Dataset,
    kind: str,
    settings: Mapping[str, JsonValue],
    *entries: Entry,
    version: str = "0.1",
) -> None:
    """Write the variants that runs of *settings* over each camera write."""
    for camera in ("left", "right"):
        payload = {**settings, "camera": camera}
        variant = tracks_run_id(kind, version, payload)
        _ = write_tracks_variant(ds.get_root("tracks"), variant, kind, version, payload)
        for group, sequence in entries:
            add_tracks_table(
                ds,
                variant,
                track_table(group, sequence, n_rows=4),
                producer_run_id=variant,
                camera=camera,
            )


@pytest.mark.parametrize("kind", ["trex", "sleap", "litpose", "ultralytics"])
def test_the_indexes_of_a_variant_predate_the_camera_column(
    tmp_path: Path, kind: str
) -> None:
    ds = _dataset(tmp_path)

    _ = write_pre_camera_variant(ds, kind, [PreCameraEntry("seq_a")])

    tracks = pd.read_csv(ds.get_root("tracks") / "index.csv")
    runs = pd.read_csv(ds.get_root(kind) / "index.csv")
    assert tuple(tracks.columns) == PRE_CAMERA_TRACKS_HEADER
    assert tuple(runs.columns) == PRE_CAMERA_TRACKER_HEADERS[kind]


@pytest.mark.parametrize(
    ("kind", "route"), [("trex", "tracker_rows"), ("infer-pose", "infer_marker")]
)
def test_a_recorded_file_recovers_its_camera(
    tmp_path: Path, kind: str, route: str
) -> None:
    ds = _dataset(tmp_path)
    variant = _write(
        ds,
        kind,
        [
            PreCameraEntry(
                "seq_a",
                video=_clip(ds, "right"),
                video_uid="seq_a-right",
                composition="",
            )
        ],
        settings={"threshold": 1},
    )

    found = _selected(ds, variant)

    assert _recovered(found) == [("seq_a", "right", route)]
    assert (found.verdict, found.camera, found.run_id) == ("move", "right", variant)
    assert found.new_params == {"threshold": 1, "camera": "right"}
    assert found.new_run_id == tracks_run_id(kind, _version(kind), found.new_params)


@pytest.mark.parametrize("kind", ["trex", "sleap", "infer-pose"])
def test_a_recorded_identity_confirms_a_camera_that_is_not_the_first(
    tmp_path: Path, kind: str
) -> None:
    ds = _dataset(tmp_path)
    variant = _write(
        ds,
        kind,
        [PreCameraEntry("seq_a", video=_clip(ds, "right"), video_uid="seq_a-right")],
    )

    assert _selected(ds, variant).camera == "right"


@pytest.mark.parametrize("kind", ["trex", "sleap", "infer-pose"])
def test_a_file_of_a_later_camera_without_an_identity_contradicts(
    tmp_path: Path, kind: str
) -> None:
    """A run that named no camera read the first one, and the media is unchanged."""
    ds = _dataset(tmp_path)
    variant = _write(ds, kind, [PreCameraEntry("seq_a", video=_clip(ds, "right"))])

    found = _selected(ds, variant)

    assert _recovered(found) == [("seq_a", "", None)]
    assert found.verdict == "retrack"
    assert "seq_a: the run recorded a file of camera 'right'" in found.reason
    assert "camera 'left'" in found.reason


@pytest.mark.parametrize("kind", ["trex", "sleap", "infer-pose"])
def test_a_file_that_no_longer_holds_the_recorded_video_contradicts(
    tmp_path: Path, kind: str
) -> None:
    """The first camera does not answer over the contradiction."""
    ds = _dataset(tmp_path)
    variant = _write(
        ds,
        kind,
        [PreCameraEntry("seq_a", video=_clip(ds, "left"), video_uid="seq_a-right")],
    )

    found = _selected(ds, variant)

    assert _recovered(found) == [("seq_a", "", None)]
    assert "a file of camera 'left'" in found.reason
    assert "camera 'right'" in found.reason


@pytest.mark.parametrize("composition", ["before", ""])
@pytest.mark.parametrize("kind", ["trex", "infer-pose"])
def test_a_file_alone_confirms_no_camera_once_the_media_may_have_changed(
    tmp_path: Path, kind: str, composition: str
) -> None:
    ds = _dataset(tmp_path)
    variant = _write(
        ds,
        kind,
        [PreCameraEntry("seq_a", video=_clip(ds, "left"), composition=composition)],
    )

    assert _recovered(_selected(ds, variant)) == [("seq_a", "", None)]


def test_a_run_row_of_other_media_than_the_table_answers_nothing(
    tmp_path: Path,
) -> None:
    """A later run wrote its row and published no table."""
    ds = _dataset(tmp_path)
    current = media_compositions_for(ds, [_A])[_A]
    variant = write_pre_camera_variant(
        ds,
        "trex",
        [
            PreCameraEntry(
                "seq_a",
                video=_clip(ds, "right"),
                video_uid="seq_a-right",
                composition="before",
                run_composition=current,
            )
        ],
    )

    assert _recovered(_selected(ds, variant)) == [("seq_a", "", None)]


def test_a_table_of_unknown_media_takes_no_run_row_of_known_media(
    tmp_path: Path,
) -> None:
    """The run row may be that of a later run, which published no table."""
    ds = _dataset(tmp_path)
    variant = write_pre_camera_variant(
        ds,
        "trex",
        [
            PreCameraEntry(
                "seq_a",
                video=_clip(ds, "right"),
                video_uid="seq_a-right",
                composition="",
                run_composition=media_compositions_for(ds, [_A])[_A],
            )
        ],
    )

    assert _recovered(_selected(ds, variant)) == [("seq_a", "", None)]


def test_a_run_row_of_unknown_media_answers_for_its_table(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    variant = write_pre_camera_variant(
        ds,
        "trex",
        [
            PreCameraEntry(
                "seq_a",
                video=_clip(ds, "right"),
                video_uid="seq_a-right",
                run_composition="",
            )
        ],
    )

    assert _recovered(_selected(ds, variant)) == [("seq_a", "right", "tracker_rows")]


def test_a_trex_run_row_keeps_the_identity_of_a_swept_entry(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    variant = write_pre_camera_variant(
        ds,
        "trex",
        [
            PreCameraEntry(
                "seq_a",
                video=_clip(ds, "right"),
                video_uid="seq_a-right",
                swept=True,
            )
        ],
    )

    assert _selected(ds, variant).camera == "right"


def test_a_marker_of_another_file_says_nothing_of_the_run_row(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    variant = write_pre_camera_variant(
        ds, "sleap", [PreCameraEntry("seq_a", video=_clip(ds, "left"))]
    )
    write_phase_marker(
        ds.get_root("sleap") / variant / "seq_a",
        PhaseMarker(
            phase="track",
            source=ds.relative_to_root(_clip(ds, "right")),
            source_uid="seq_a-right",
        ),
    )

    assert _recovered(_selected(ds, variant)) == [("seq_a", "left", "tracker_rows")]


@pytest.mark.parametrize(
    ("kind", "version"),
    [
        ("infer-pose", "0.1"),
        ("infer-pose", "0.2"),
        ("infer-points", "0.1"),
        ("infer-points", "0.2"),
        ("infer-localizer", "0.1"),
    ],
)
@pytest.mark.parametrize("swept", [False, True])
def test_an_inference_version_of_one_directory_recovers_no_camera(
    tmp_path: Path, kind: str, version: str, swept: bool
) -> None:
    """The marker names the last camera, and the table may be another camera's."""
    ds = _dataset(tmp_path)
    variant = write_pre_camera_variant(
        ds,
        kind,
        [
            PreCameraEntry(
                "seq_a",
                video=_clip(ds, "left"),
                video_uid="seq_a-left",
                swept=swept,
            )
        ],
        version=version,
    )

    found = _selected(ds, variant)

    assert _recovered(found) == [("seq_a", "", None)]
    assert (found.verdict, found.camera, found.new_run_id) == ("retrack", "", "")
    assert f"seq_a: {kind} {version} ran every camera of an entry" in found.reason
    assert "one directory" in found.reason
    assert camera_run_clause(kind) in found.reason


@pytest.mark.parametrize(
    ("kind", "version"),
    [("infer-pose", "0.3"), ("infer-points", "0.3"), ("infer-localizer", "0.2")],
)
def test_the_first_inference_version_of_one_camera_moves(
    tmp_path: Path, kind: str, version: str
) -> None:
    ds = _dataset(tmp_path)
    variant = write_pre_camera_variant(
        ds,
        kind,
        [PreCameraEntry("seq_a", video=_clip(ds, "left"), video_uid="seq_a-left")],
        version=version,
    )

    found = _selected(ds, variant)

    assert _recovered(found) == [("seq_a", "left", "infer_marker")]
    assert found.verdict == "move"


@pytest.mark.parametrize("order_text", ["{}", "{}.0"])
@pytest.mark.parametrize("kind", ["trex", "sleap", "infer-pose"])
def test_the_identity_of_several_clips_confirms_their_camera(
    tmp_path: Path, kind: str, order_text: str
) -> None:
    """The clips join in ``video_order``, which pandas may write as a float."""
    ds = make_dataset(tmp_path)
    write_media_index(
        ds,
        [
            MediaClip(
                sequence="seq_a",
                camera=camera,
                filename=f"{camera}-{order}.mp4",
                video_uuid=f"{camera}-{order}",
                video_order=order,
            )
            for camera in ("left", "right")
            for order in (0, 1)
        ],
    )
    index = ds.get_root("media_raw") / "index.csv"
    media = pd.read_csv(index, dtype=str, keep_default_na=False)
    media["video_order"] = [order_text.format(cell) for cell in media["video_order"]]
    media.iloc[::-1].to_csv(index, index=False)
    composition = media_composition(
        [MediaMember(camera="", video_order=i, uid=f"right-{i}") for i in (0, 1)]
    ).digest
    variant = _write(
        ds,
        kind,
        [
            PreCameraEntry(
                "seq_a",
                video=ds.get_root("media_raw") / "right-0.mp4",
                video_uid="right-0,right-1" if kind == "trex" else composition,
            )
        ],
    )

    assert _selected(ds, variant).camera == "right"


def test_a_file_that_two_cameras_claim_answers_nothing(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    right = _clip(ds, "right")
    right.unlink()
    right.symlink_to(_clip(ds, "left"))
    variant = write_pre_camera_variant(
        ds, "trex", [PreCameraEntry("seq_a", video=_clip(ds, "left"))]
    )

    assert _recovered(_selected(ds, variant)) == [("seq_a", "left", "first_camera")]


def test_the_reason_names_a_few_entries_and_counts_the_rest(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)
    sequences = [f"s{index}" for index in range(5)]
    write_media_index(
        ds,
        [
            MediaClip(sequence=s, camera=c, filename=f"{s}-{c}.mp4")
            for s in sequences
            for c in ("left", "right")
        ],
    )
    variant = write_pre_camera_variant(
        ds, "trex", [PreCameraEntry(sequence) for sequence in sequences]
    )

    reason = _selected(ds, variant).reason

    assert "s0, s1, s2 and 2 more: no camera can be recovered" in reason
    assert "s3" not in reason


def test_recovery_resolves_the_files_of_its_own_entries_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    variant = write_pre_camera_variant(ds, "trex", [PreCameraEntry("seq_a")])
    asked: list[str] = []
    resolve_paths = Dataset.resolve_paths

    def recording(ds: Dataset, stored: Iterable[str | Path]) -> list[Path]:
        cells = [str(cell) for cell in stored]
        asked.extend(cells)
        return resolve_paths(ds, cells)

    monkeypatch.setattr(Dataset, "resolve_paths", recording)

    _ = _selected(ds, variant)

    assert any("seq_a-right" in cell for cell in asked)
    assert not any("seq_b" in cell or "seq_single" in cell for cell in asked)


@pytest.mark.parametrize("kind", ["trex", "infer-pose"])
def test_a_store_export_falls_through_to_the_first_camera(
    tmp_path: Path, kind: str
) -> None:
    ds = _dataset(tmp_path)
    variant = _write(ds, kind, [PreCameraEntry("seq_a")])

    found = _selected(ds, variant)

    assert _recovered(found) == [("seq_a", "left", "first_camera")]
    assert found.verdict == "move"


@pytest.mark.parametrize("composition", ["another", ""])
def test_the_first_camera_needs_the_composition_that_the_run_read(
    tmp_path: Path, composition: str
) -> None:
    ds = _dataset(tmp_path)
    variant = write_pre_camera_variant(
        ds, "trex", [PreCameraEntry("seq_a", composition=composition)]
    )

    found = _selected(ds, variant)

    assert _recovered(found) == [("seq_a", "", None)]
    assert (found.verdict, found.camera, found.new_run_id, found.new_params) == (
        "retrack",
        "",
        "",
        {},
    )
    assert "seq_a: no camera can be recovered" in found.reason
    assert camera_run_clause("trex") in found.reason


def test_the_first_camera_needs_a_composition_to_compare(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)
    write_media_index(
        ds,
        [
            MediaClip(sequence="seq_a", camera=camera, filename=f"{camera}.mp4")
            for camera in ("left", "right")
        ],
    )
    variant = write_pre_camera_variant(ds, "trex", [PreCameraEntry("seq_a")])

    assert _recovered(_selected(ds, variant)) == [("seq_a", "", None)]


@pytest.mark.parametrize("kind", ["trex", "infer-pose"])
def test_a_media_variant_file_recovers_through_its_variant_row(
    tmp_path: Path, kind: str
) -> None:
    ds = _dataset(tmp_path)
    for camera in ("left", "right"):
        _ = add_media_variant(ds, _MEDIA, "seq_a", camera=camera)
    variant = _write(
        ds,
        kind,
        [
            PreCameraEntry(
                "seq_a",
                video=media_variant_path(ds, _MEDIA, "", "seq_a", "right"),
                video_uid=f"uuid-{_MEDIA}--seq_a-right",
                composition="",
            )
        ],
        settings={"media": _MEDIA},
    )

    assert _selected(ds, variant).camera == "right"


def test_a_media_variant_run_does_not_match_the_entry_media(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    _ = add_media_variant(ds, _MEDIA, "seq_a", camera="right")
    variant = write_pre_camera_variant(
        ds,
        "trex",
        [PreCameraEntry("seq_a", video=_clip(ds, "right"), composition="")],
        settings={"media": _MEDIA},
    )

    assert _recovered(_selected(ds, variant)) == [("seq_a", "", None)]


def test_the_reason_of_a_move_counts_the_entries_of_each_route(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    variant = write_pre_camera_variant(
        ds,
        "trex",
        [
            PreCameraEntry("seq_a", video=_clip(ds, "left")),
            PreCameraEntry("seq_b"),
        ],
    )

    found = _selected(ds, variant)

    assert (found.verdict, found.camera) == ("move", "left")
    assert "tracker_rows: 1" in found.reason
    assert "first_camera: 1" in found.reason


def test_entries_read_from_two_cameras_are_tracked_again(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    variant = write_pre_camera_variant(
        ds,
        "trex",
        [
            PreCameraEntry("seq_a", video=_clip(ds, "left")),
            PreCameraEntry(
                "seq_b", video=_clip(ds, "right", "seq_b"), video_uid="seq_b-right"
            ),
        ],
    )

    found = _selected(ds, variant)

    assert found.verdict == "retrack"
    assert "'left' of seq_a" in found.reason
    assert "'right' of seq_b" in found.reason


def test_a_single_camera_entry_keeps_the_variant_in_place(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    variant = write_pre_camera_variant(
        ds, "trex", [PreCameraEntry("seq_a"), PreCameraEntry("seq_single")]
    )

    found = _selected(ds, variant)

    assert found.verdict == "retrack"
    assert "seq_single: not listed with two or more cameras" in found.reason


def test_a_swept_entry_whose_media_changed_is_tracked_again(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    variant = _write(
        ds,
        "infer-pose",
        [
            PreCameraEntry("seq_a"),
            PreCameraEntry(
                "seq_b",
                video=_clip(ds, "left", "seq_b"),
                composition="before",
                swept=True,
            ),
        ],
    )

    found = _selected(ds, variant)

    assert found.verdict == "retrack"
    assert "seq_b: no camera can be recovered" in found.reason


def test_a_row_of_another_run_keeps_the_variant_in_place(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    variant = write_pre_camera_variant(
        ds,
        "trex",
        [PreCameraEntry("seq_a"), PreCameraEntry("seq_b", producer_run_id="other")],
    )

    found = _selected(ds, variant)

    assert found.verdict == "retrack"
    assert f"seq_b: producer_run_id is not {variant}" in found.reason


def test_an_entry_that_owns_no_key_recovers_no_camera(tmp_path: Path) -> None:
    """Both entries write by ``a__b``, which ``("", "a__b")`` owns."""
    ds = make_dataset(tmp_path)
    owner, other = ("", "a__b"), ("a", "b")
    write_media_index(
        ds,
        [
            MediaClip(
                group=group,
                sequence=sequence,
                camera=camera,
                filename=f"{group}-{sequence}-{camera}.mp4",
                video_uuid=f"{group}-{sequence}-{camera}",
            )
            for group, sequence in (owner, other)
            for camera in ("left", "right")
        ],
    )
    for group, sequence in (owner, other):
        _ = add_media_variant(ds, _MEDIA, sequence, group=group, camera="left")
    shared_file = media_variant_path(ds, _MEDIA, *owner, "left")
    variant = _write(
        ds,
        "infer-pose",
        [PreCameraEntry(sequence=owner[1], group=owner[0], video=shared_file)],
        settings={"media": _MEDIA},
    )
    add_tracks_table(ds, variant, track_table(*other, n_rows=4))
    set_tracks_cell(
        ds,
        "consumed_media_composition",
        media_compositions_for(ds, [other])[other],
        entry=other,
    )

    found = _selected(ds, variant)

    assert [(item.entry, item.camera) for item in found.entries] == [
        (owner, "left"),
        (other, ""),
    ]


@pytest.mark.parametrize(
    "variant",
    [
        "convert-trex_npz.0.2-aaaaaaaaaa",
        "resample-tracks.0.1-bbbbbbbbbb",
    ],
)
def test_a_variant_of_a_producer_that_reads_no_media_is_not_selected(
    tmp_path: Path, variant: str
) -> None:
    ds = _dataset(tmp_path)
    record_variant_camera(ds, variant, "")
    add_tracks_table(ds, variant, track_table(*_A, n_rows=4))

    assert _readdress(ds, variant) is None


def test_a_variant_of_single_camera_entries_is_not_selected(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    variant = write_pre_camera_variant(ds, "trex", [PreCameraEntry("seq_single")])

    assert _readdress(ds, variant) is None


@pytest.mark.parametrize("dropped", [False, True])
def test_a_variant_whose_record_names_a_camera_is_not_selected(
    tmp_path: Path, dropped: bool
) -> None:
    """A release without the column drops the cell and keeps the record."""
    ds = _dataset(tmp_path)
    _track_per_camera(ds, "trex", {}, _A)
    if dropped:
        drop_camera_column(ds)
    variant = tracks_run_id("trex", "0.1", {"camera": "right"})

    assert _readdress(ds, variant) is None


def test_a_variant_tracked_again_per_camera_on_every_entry_is_resolved(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    settings: dict[str, JsonValue] = {"threshold": 1}
    variant = write_pre_camera_variant(
        ds,
        "trex",
        [
            PreCameraEntry("seq_a", composition="before"),
            PreCameraEntry("seq_b", composition="before"),
        ],
        settings=settings,
    )

    _track_per_camera(ds, "trex", settings, _A)
    assert _selected(ds, variant).verdict == "retrack"

    _track_per_camera(ds, "trex", settings, _B)
    found = _selected(ds, variant)

    assert (found.verdict, found.camera, found.new_run_id) == ("resolved", "", "")


@pytest.mark.parametrize(
    ("composition", "verdict"), [("before", "resolved"), (None, "move")]
)
def test_a_later_version_resolves_only_a_variant_whose_camera_is_lost(
    tmp_path: Path, composition: str | None, verdict: str
) -> None:
    ds = _dataset(tmp_path)
    variant = write_pre_camera_variant(
        ds,
        "trex",
        [PreCameraEntry("seq_a", composition=composition)],
        settings={"threshold": 1},
    )

    _track_per_camera(ds, "trex", {"threshold": 1, "smooth": 2}, _A, version="0.2")

    assert resolved_pairs(ds) == {(variant, *_A)}
    assert _selected(ds, variant).verdict == verdict


def test_the_camera_variants_of_one_recipe_resolve_no_other(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    entry = [PreCameraEntry("seq_a", composition="before")]
    first = write_pre_camera_variant(ds, "trex", entry, settings={"threshold": 1})
    second = write_pre_camera_variant(ds, "sleap", entry, settings={"threshold": 2})

    _track_per_camera(ds, "sleap", {"threshold": 2}, _A)

    assert _selected(ds, first).verdict == "retrack"
    assert _selected(ds, second).verdict == "resolved"


def test_recovery_reads_each_index_once_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    for sequence in ("seq_a", "seq_b"):
        _ = add_media_variant(ds, _MEDIA, sequence, camera="left")
    variant = write_pre_camera_variant(
        ds,
        "trex",
        [PreCameraEntry("seq_a"), PreCameraEntry("seq_b")],
        settings={"media": _MEDIA},
    )
    sidecar = read_tracks_variant(ds.get_root("tracks"), variant)
    assert sidecar is not None
    rows = read_tracks_index(ds)
    cameras = indexed_cameras(ds)
    before = tree_snapshot(ds.base_dir)
    reads = count_index_reads(monkeypatch)

    _ = camera_readdress(ds, sidecar, rows, cameras=cameras, resolved=frozenset())

    assert (reads.media_scopes, reads.variant_indexes, reads.compositions) == (1, 1, 1)
    assert tree_snapshot(ds.base_dir) == before


def test_rows_of_no_entry_are_not_selected(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    variant = write_pre_camera_variant(ds, "trex", [PreCameraEntry("seq_a")])
    sidecar = read_tracks_variant(ds.get_root("tracks"), variant)
    assert sidecar is not None
    rows = read_tracks_index(ds).iloc[0:0]
    empty: Sequence[tuple[str, str, str]] = ()

    found = camera_readdress(
        ds, sidecar, rows, cameras=indexed_cameras(ds), resolved=empty
    )

    assert found is None
