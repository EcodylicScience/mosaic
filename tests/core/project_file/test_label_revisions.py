"""Exporting the label revisions that lie outside a dataset, and their images."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import unicodedata
from collections.abc import Sequence
from pathlib import Path

import pytest
from pydantic import JsonValue, TypeAdapter
from typer.testing import CliRunner

from mosaic.cli import app

from mosaic.core.annotations.model import AnnotationFrame
from mosaic.core.annotations.pose_annotations import read_pose_annotations
from mosaic.core.annotations.projection import write_keypoint_set_revision
from mosaic.core.dataset import Dataset, open_dataset
from mosaic.core.manifest import LabelsScanSource, TracksScanSource
from mosaic.core.pipeline.label_series import LabelRevisionRef, series_spec
from mosaic.core.pipeline.label_series_index import (
    ResolvedRevision,
    payload_digest,
    read_label_series,
    read_revision_manifest,
    resolve_series_refs,
    series_index_path,
)
from mosaic.core.project_file import (
    ExportPlan,
    export_dataset,
    import_dataset,
    plan_export,
)
from mosaic.core.project_file.documents import ExportRefusedError
from mosaic.tracking.frame_extraction.frame_runs import video_frames_of
from tests.helpers import (
    event_set,
    extract_entry_camera,
    make_dataset,
    pose_frame,
    pose_object,
    pose_set,
    tag_table,
    write_revision,
    write_tags,
)

_JSON = TypeAdapter(dict[str, JsonValue])
_KEY = "17-mice"
_PAYLOAD = series_spec("keypoints").payload_filename
_EXPORT = series_spec("keypoints").exports[0]


def _file(path: Path, content: str = "image\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(content)
    return path


def _save(ds: Dataset, images: Sequence[Path], *, root: Path | None = None) -> Path:
    """Save a keypoint revision of *ds* over *images*, and return its payload."""
    frames = [
        pose_frame(image, pose_object((1.0, 2.0), (5.0, 6.0)), frame_index=index)
        for index, image in enumerate(images)
    ]
    revision = write_keypoint_set_revision(
        ds,
        set_key=_KEY,
        annotations=pose_set(frames, image_root=root or ds.base_dir),
        origin={},
    )
    return revision.path


def _claim(ds: Dataset, folder: Path, series: str = "keypoints") -> None:
    ds.add_scan_source(LabelsScanSource(id="points", path=str(folder), series=series))
    _ = ds.scan_labels()


def _foreign(tmp_path: Path, *names: str) -> tuple[Dataset, Dataset, list[Path]]:
    """A dataset, another that saved a keypoint revision over *names*, and images."""
    ds = make_dataset(tmp_path / "ds")
    other = make_dataset(tmp_path / "other", name="other")
    images = [_file(other.base_dir / "shots" / name, f"{name}\n") for name in names]
    return ds, other, images


def _claimed(tmp_path: Path, *names: str) -> tuple[Dataset, Dataset, list[Path]]:
    ds, other, images = _foreign(tmp_path, *names)
    _ = _save(other, images)
    _claim(ds, other.get_root("labels_raw") / "keypoints")
    return ds, other, images


def _edit_manifest(payload: Path, **changes: str) -> None:
    path = payload.parent / "manifest.json"
    document: dict[str, object] = json.loads(path.read_text())
    document.update(changes)
    _ = path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")


def _edit_images(payload: Path, *paths: str) -> None:
    """Replace the image paths of a payload, and record its new digest."""
    document = _JSON.validate_json(payload.read_bytes())
    frames = document["frames"]
    assert isinstance(frames, list)
    for frame, path in zip(frames, paths, strict=True):
        assert isinstance(frame, dict)
        frame["image"] = path
    _ = payload.write_text(json.dumps(document))
    _edit_manifest(payload, digest=payload_digest(payload.read_bytes()))


def _exported(ds: Dataset, out: Path, *, leave_out: bool = False) -> None:
    _ = export_dataset(ds, out, leave_out_missing=leave_out)


def _round_trip(ds: Dataset, tmp_path: Path, *gone: Path) -> Dataset:
    out = tmp_path / "out.mosaic"
    _exported(ds, out)
    for index, folder in enumerate((ds.base_dir, *gone)):
        _ = folder.rename(tmp_path / f"gone{index}")
    result = import_dataset(out, tmp_path / "imported")
    return open_dataset(result.manifest)


def _resolved(ds: Dataset, series: str = "keypoints") -> ResolvedRevision:
    key = read_label_series(ds, series)["key"].iloc[0]
    (found,) = resolve_series_refs(
        ds, series, [LabelRevisionRef(key=str(key))], kind="test"
    )
    return found


def _images_of(ds: Dataset) -> list[bytes]:
    """The bytes of each image that the keypoint revision of *ds* names."""
    payload = _resolved(ds).payload
    root = payload.parent / read_revision_manifest(payload).image_root
    state = read_pose_annotations(payload, root)
    return [state.resolve(frame).read_bytes() for frame in state.frames]


def _refusals(plan: ExportPlan) -> list[tuple[str, tuple[str, ...]]]:
    return [(refusal.reason, refusal.paths) for refusal in plan.refusals]


def _names(plan: ExportPlan) -> list[str]:
    return [member.name for member in plan.members]


def _left_out(plan: ExportPlan) -> list[tuple[str, str]]:
    return [(line.path, line.reason) for line in plan.report.left_out]


def _notes(plan: ExportPlan, text: str) -> list[str]:
    return [note for note in plan.report.notes if text in note]


def _image_folder(root: Path) -> str:
    digest = hashlib.sha256(root.resolve().as_posix().encode()).hexdigest()[:16]
    return f"dataset/imported/labels/_images/{digest}"


def test_a_revision_of_another_folder_keeps_its_images(tmp_path: Path) -> None:
    ds, other, _ = _claimed(tmp_path, "a.png", "b.png")
    before = _resolved(ds)

    imported = _round_trip(ds, tmp_path, other.base_dir)

    after = _resolved(imported)
    assert after.digest == before.digest
    assert after.payload.is_relative_to(imported.base_dir / "imported" / "labels")
    assert (after.payload.parent / _EXPORT).is_file()
    assert _images_of(imported) == [b"a.png\n", b"b.png\n"]


def test_the_images_go_to_a_folder_of_the_old_image_root(tmp_path: Path) -> None:
    ds, other, _ = _claimed(tmp_path, "a.png")
    payload = _resolved(ds).payload

    plan = plan_export(ds)

    assert plan.refusals == ()
    assert f"{_image_folder(other.base_dir)}/shots/a.png" in _names(plan)
    assert payload.name == _PAYLOAD
    [member] = [m for m in plan.members if m.name.endswith("rev1/manifest.json")]
    assert member.content is not None
    assert "_images" in json.loads(member.content)["image_root"]
    assert [line.member for line in plan.report.copied_in] == sorted(
        line.member for line in plan.report.copied_in
    )


def test_a_revision_that_no_source_claims_is_copied_too(tmp_path: Path) -> None:
    ds, other, _ = _claimed(tmp_path, "a.png")
    before = _resolved(ds)
    index = series_index_path(ds, "keypoints")
    kept = index.read_text()
    _ = ds.remove_scan_source("labels", "points")
    _ = index.write_text(kept)

    imported = _round_trip(ds, tmp_path, other.base_dir)

    after = _resolved(imported)
    assert after.digest == before.digest
    assert "_files" in after.payload.parts
    # A marker here would hide every file below it from a scan.
    assert not list((imported.base_dir / "imported").rglob(".mosaic-series"))
    assert _images_of(imported) == [b"a.png\n"]


def test_a_revision_over_this_dataset_keeps_each_frames_recording(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    frames = extract_entry_camera(
        ds,
        run_id="run0",
        group="G",
        sequence="S",
        camera="cam1",
        sizes={100: (64, 48), 250: (64, 48)},
    )
    payload = _save(ds, [ds.base_dir / path for path in frames.values()])
    far = tmp_path / "far" / "keypoints"
    _ = shutil.copytree(payload.parents[2], far)
    moved = far / _KEY / "rev1"
    _edit_manifest(
        moved / _PAYLOAD,
        image_root=Path(ds.base_dir).as_posix(),
    )
    shutil.rmtree(ds.get_root("labels_raw") / "keypoints")
    _claim(ds, far)

    def located(dataset: Dataset) -> list[tuple[str, str, int]]:
        found = _resolved(dataset).payload
        root = (found.parent / read_revision_manifest(found).image_root).resolve()
        state = read_pose_annotations(found, root)
        assert root == dataset.base_dir.resolve()
        return [
            (item.sequence, item.camera, item.frame_index)
            for item in video_frames_of(
                dataset,
                root,
                [
                    AnnotationFrame(
                        image_path=frame.image_path,
                        width=frame.width,
                        height=frame.height,
                        video=frame.sequence,
                        frame_index=frame.frame_index,
                    )
                    for frame in state.frames
                ],
                revision_origin="origin",
            )
        ]

    before = located(ds)
    imported = _round_trip(ds, tmp_path, tmp_path / "far")

    assert located(imported) == before
    assert before == [("S", "cam1", 100), ("S", "cam1", 250)]
    assert not (imported.base_dir / "imported" / "labels" / "_images").exists()


@pytest.mark.parametrize("path", ["{abs}", "../outside.png", "shots/../a.png"])
def test_an_unsafe_image_path_is_not_copied(tmp_path: Path, path: str) -> None:
    ds, other, images = _foreign(tmp_path, "a.png")
    payload = _save(other, images)
    _ = _file(tmp_path / "outside.png")
    named = path.format(abs=(tmp_path / "outside.png").as_posix())
    _edit_images(payload, named)
    _claim(ds, other.get_root("labels_raw") / "keypoints")

    plan = plan_export(ds)

    root = other.base_dir.resolve().as_posix()
    line = named if Path(named).is_absolute() else f"{root}/{named}"
    assert plan.refusals == ()
    assert (line, "unsafe_image_path") in _left_out(plan)
    assert not any(name.endswith(".png") for name in _names(plan))


def test_an_image_through_a_link_out_of_its_root_is_not_copied(
    tmp_path: Path,
) -> None:
    ds, other, images = _foreign(tmp_path, "a.png")
    payload = _save(other, images)
    _ = _file(tmp_path / "big" / "b.png")
    (other.base_dir / "shots" / "far").symlink_to(tmp_path / "big")
    _edit_images(payload, "shots/far/b.png")
    _claim(ds, other.get_root("labels_raw") / "keypoints")

    plan = plan_export(ds)

    assert plan.refusals == ()
    line = f"{other.base_dir.resolve().as_posix()}/shots/far/b.png"
    assert (line, "unsafe_image_path") in _left_out(plan)


@pytest.mark.parametrize("linked", ["folder", "file"])
def test_a_link_below_an_image_root_refuses(tmp_path: Path, linked: str) -> None:
    ds, other, images = _foreign(tmp_path, "a.png")
    payload = _save(other, images)
    shots = other.base_dir / "shots"
    if linked == "folder":
        _ = (other.base_dir / "alias").symlink_to(shots)
        named = "alias/a.png"
        link = other.base_dir / "alias"
    else:
        _ = (shots / "b.png").symlink_to(shots / "a.png")
        named = "shots/b.png"
        link = shots / "b.png"
    _edit_images(payload, named)
    _claim(ds, other.get_root("labels_raw") / "keypoints")

    plan = plan_export(ds)

    assert _refusals(plan) == [("raw_link", (str(link.parent.resolve() / link.name),))]


@pytest.mark.parametrize("name", ["manifest.json", _EXPORT])
def test_a_link_beside_an_outside_payload_refuses(tmp_path: Path, name: str) -> None:
    ds, other, images = _foreign(tmp_path, "a.png")
    payload = _save(other, images)
    held = payload.parent / name
    _ = held.rename(tmp_path / name)
    held.symlink_to(tmp_path / name)
    _claim(ds, other.get_root("labels_raw") / "keypoints")

    plan = plan_export(ds)

    assert _refusals(plan) == [("raw_link", (str(held.parent.resolve() / name),))]


def test_a_revision_below_a_linked_folder_refuses(tmp_path: Path) -> None:
    ds, other, images = _foreign(tmp_path, "a.png")
    _ = _save(other, images)
    series = other.get_root("labels_raw") / "keypoints"
    _ = (series / _KEY).rename(tmp_path / "moved")
    (series / _KEY).symlink_to(tmp_path / "moved")
    listed = f"{_KEY}/rev1/{_PAYLOAD}"
    ds.add_scan_source(
        LabelsScanSource(
            id="points", path=str(series), series="keypoints", files=(listed,)
        )
    )
    _ = ds.scan_labels()

    plan = plan_export(ds)

    link = series.resolve() / _KEY
    assert ("raw_link", (str(link),)) in _refusals(plan)


def test_a_missing_image_refuses_unless_left_out(tmp_path: Path) -> None:
    ds, other, images = _claimed(tmp_path, "a.png", "b.png")
    images[1].unlink()
    gone = str(other.base_dir.resolve() / "shots" / "b.png")

    plan = plan_export(ds)
    lenient = plan_export(ds, leave_out_missing=True)

    assert _refusals(plan) == [("missing", (gone,))]
    assert lenient.refusals == ()
    assert (gone, "missing") in _left_out(lenient)
    assert f"{_image_folder(other.base_dir)}/shots/a.png" in _names(lenient)


@pytest.mark.parametrize("name", ["manifest.json", _EXPORT])
def test_a_missing_file_of_a_revision_refuses(tmp_path: Path, name: str) -> None:
    ds, _, _ = _claimed(tmp_path, "a.png")
    held = _resolved(ds).payload.parent / name
    held.unlink()

    plan = plan_export(ds)

    assert _refusals(plan) == [("missing", (str(held.resolve()),))]


def test_a_manifest_that_does_not_read_refuses(tmp_path: Path) -> None:
    ds, _, _ = _claimed(tmp_path, "a.png")
    held = _resolved(ds).payload.parent / "manifest.json"
    _ = held.write_text("{")

    plan = plan_export(ds)

    assert _refusals(plan) == [("missing", (str(held.resolve()),))]


def test_a_missing_payload_keeps_its_cell_when_left_out(tmp_path: Path) -> None:
    ds, _, _ = _claimed(tmp_path, "a.png")
    payload = _resolved(ds).payload
    payload.unlink()

    plan = plan_export(ds, leave_out_missing=True)

    assert plan.refusals == ()
    assert str(payload.resolve()) in [line.path for line in plan.report.kept_paths]


def test_an_image_that_two_revisions_name_is_copied_once(tmp_path: Path) -> None:
    ds, other, images = _foreign(tmp_path, "a.png", "b.png")
    _ = _save(other, images[:1])
    _ = _save(other, images)
    _claim(ds, other.get_root("labels_raw") / "keypoints")

    plan = plan_export(ds)

    assert plan.refusals == ()
    found = [name for name in _names(plan) if name.endswith("shots/a.png")]
    assert found == [f"{_image_folder(other.base_dir)}/shots/a.png"]


_SPELLINGS = [
    ("a.png", "A.png"),
    (
        unicodedata.normalize("NFC", "\u00e9.png"),
        unicodedata.normalize("NFD", "\u00e9.png"),
    ),
]


def _spelled_twice(tmp_path: Path, first: str, second: str) -> Dataset:
    """A dataset that claims two revisions that spell one image in two ways."""
    ds, other, images = _foreign(tmp_path, first)
    _ = _save(other, images)
    later = _save(other, [*images, _file(other.base_dir / "shots" / "c.png")])
    respelled = images[0].with_name(second)
    # A file system that ignores the difference finds it. Another gets a second name.
    if not respelled.exists():
        os.link(images[0], respelled)
    _edit_images(later, f"shots/{second}", "shots/c.png")
    _claim(ds, other.get_root("labels_raw") / "keypoints")
    return ds


@pytest.mark.parametrize(("first", "second"), _SPELLINGS, ids=["case", "form"])
def test_an_image_that_two_revisions_spell_otherwise_is_copied_once(
    tmp_path: Path, first: str, second: str
) -> None:
    ds = _spelled_twice(tmp_path, first, second)

    plan = plan_export(ds)
    printed = CliRunner().invoke(
        app,
        [
            "export",
            "-m",
            str(ds.manifest_path),
            "--out",
            str(tmp_path / "o"),
            "--dry-run",
        ],
    )

    assert plan.refusals == ()
    held = [
        name.rsplit("/", 1)[1]
        for name in _names(plan)
        if name.endswith((f"shots/{first}", f"shots/{second}"))
    ]
    assert len(held) == 1
    [note] = _notes(plan, f"`shots/{first}`")
    assert f"`shots/{second}`" in note
    assert "does not find" in note
    assert note in printed.output


def test_own_revisions_that_spell_one_image_otherwise_are_reported(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    image = _file(ds.base_dir / "shots" / "a.png")
    _ = _save(ds, [image])
    later = _save(ds, [image, _file(ds.base_dir / "shots" / "c.png")])
    ignores_case = image.with_name("A.png").exists()
    if not ignores_case:
        os.link(image, image.with_name("A.png"))
    _edit_images(later, "shots/A.png", "shots/c.png")

    plan = plan_export(ds)

    assert plan.refusals == ()
    # A file system that tells them apart holds two names, and the export both.
    if ignores_case:
        [note] = _notes(plan, "`shots/A.png`")
        assert "`shots/a.png`" in note
    else:
        assert "dataset/shots/A.png" in _names(plan)
        assert "dataset/shots/a.png" in _names(plan)


def _linked_to_nested(tmp_path: Path) -> tuple[Dataset, Path]:
    """A dataset whose labels folder links to the one of a dataset inside it."""
    ds = make_dataset(tmp_path / "ds")
    other = make_dataset(ds.base_dir / "nested" / "other", name="other")
    image = _file(other.base_dir / "shots" / "a.png", "right\n")
    _ = _save(other, [image])
    shutil.rmtree(ds.get_root("labels_raw"), ignore_errors=True)
    (ds.base_dir / "labels_raw").symlink_to(other.get_root("labels_raw"))
    return ds, image


@pytest.mark.parametrize("outer", [False, True], ids=["no-file", "same-name"])
def test_an_image_that_an_import_would_read_elsewhere_refuses(
    tmp_path: Path, outer: bool
) -> None:
    ds, image = _linked_to_nested(tmp_path)
    if outer:
        _ = _file(ds.base_dir / "shots" / "a.png", "wrong\n")

    plan = plan_export(ds)

    assert _refusals(plan) == [("outside_revision", (str(image.resolve()),))]
    assert "another image" in plan.refusals[0].message


def test_an_image_that_only_an_import_would_find_is_reported(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = _save(ds, [_file(ds.base_dir / "shots" / "a.png", "ok\n")])
    held = tmp_path / "big" / "x" / "labels_raw"
    held.parent.mkdir(parents=True)
    _ = ds.get_root("labels_raw").rename(held)
    (ds.base_dir / "labels_raw").symlink_to(held)

    plan = plan_export(ds)

    assert plan.refusals == ()
    [note] = _notes(plan, "`shots/a.png`")
    assert "finds no image" in note


def test_many_images_that_only_an_import_finds_are_counted(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = _save(ds, [_file(ds.base_dir / "shots" / f"{n:02}.png") for n in range(25)])
    held = tmp_path / "big" / "x" / "labels_raw"
    held.parent.mkdir(parents=True)
    _ = ds.get_root("labels_raw").rename(held)
    (ds.base_dir / "labels_raw").symlink_to(held)

    plan = plan_export(ds)

    [note] = _notes(plan, "finds no image")
    assert "25 label image paths" in note
    assert "`shots/09.png`" in note
    assert "`shots/10.png`" not in note


def test_several_spelling_notes_are_one_line_on_screen(tmp_path: Path) -> None:
    ds, other, images = _foreign(tmp_path, "a.png", "b.png")
    _ = _save(other, images)
    later = _save(other, [*images, _file(other.base_dir / "shots" / "c.png")])
    for image in images:
        upper = image.with_name(image.name.upper())
        if not upper.exists():
            os.link(image, upper)
    _edit_images(later, "shots/A.PNG", "shots/B.PNG", "shots/c.png")
    _claim(ds, other.get_root("labels_raw") / "keypoints")

    plan = plan_export(ds)
    args = ["export", "-m", str(ds.manifest_path), "--out", str(tmp_path / "o")]
    printed = CliRunner().invoke(app, [*args, "--dry-run"])

    # The report holds each, and the screen one line for them.
    assert len(_notes(plan, "Label files spell one image")) == 2
    assert "Label files spell 2 images in more than one way" in printed.output
    assert "Label files spell one image" not in printed.output


@pytest.mark.parametrize("first", ["labels", "tracks"])
def test_a_manifest_that_another_source_takes_refuses(
    tmp_path: Path, first: str
) -> None:
    ds, other, images = _foreign(tmp_path, "a.png")
    _ = _save(other, images)
    far = other.get_root("labels_raw")
    # With no marker the folder is not held as a series that others pass over.
    (far / "keypoints" / ".mosaic-series").unlink()
    tracks = TracksScanSource(
        id="t", path=str(far), src_format="trex_npz", patterns=("manifest.json",)
    )
    if first == "tracks":
        ds.add_scan_source(tracks)
    _claim(ds, far / "keypoints")
    if first == "labels":
        ds.add_scan_source(tracks)

    plan = plan_export(ds)

    held = far.resolve() / "keypoints" / _KEY / "rev1" / "manifest.json"
    assert ("outside_files", (str(held),)) in _refusals(plan)
    [message] = [r.message for r in plan.refusals if r.paths == (str(held),)]
    assert "Another source takes the manifest" in message
    assert "Exclude it from that source" in message


def test_an_own_image_of_an_outside_revision_below_a_left_out_folder_refuses(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    other = make_dataset(tmp_path / "other", name="other")
    image = _file(ds.base_dir / "_tracking" / "x" / "a.png")
    payload = _save(other, [_file(other.base_dir / "a.png")])
    _edit_manifest(payload, image_root=ds.base_dir.as_posix())
    _edit_images(payload, image.relative_to(ds.base_dir).as_posix())
    _claim(ds, other.get_root("labels_raw") / "keypoints")

    plan = plan_export(ds)

    assert _refusals(plan) == [("outside_revision", ("_tracking/x/a.png",))]
    message = plan.refusals[0].message
    assert "(`_tracking`)" in message
    assert "save the labels again" in message


def test_a_revision_that_no_row_names_yet_is_copied_whole(tmp_path: Path) -> None:
    ds, other, images = _foreign(tmp_path, "a.png")
    _ = _save(other, images)
    ds.add_scan_source(
        LabelsScanSource(
            id="points",
            path=str(other.get_root("labels_raw") / "keypoints"),
            series="keypoints",
        )
    )

    plan = plan_export(ds)

    assert plan.refusals == ()
    held = {name.rsplit("/", 1)[1] for name in _names(plan) if "imported/" in name}
    assert {_PAYLOAD, _EXPORT, "manifest.json", "a.png"} <= held


@pytest.mark.parametrize("series", ["behavior", "tags"])
def test_an_image_root_that_no_payload_uses_does_not_refuse(
    tmp_path: Path, series: str
) -> None:
    ds = make_dataset(tmp_path / "ds")
    other = make_dataset(tmp_path / "other", name="other")
    if series == "behavior":
        _ = write_revision(other, "7", event_set())
    else:
        _ = write_tags(other, tag_table({("G", "S"): {"a": 1}}, {"a": "int"}))
    held = ds.base_dir / "incoming"
    _ = shutil.copytree(other.get_root("labels_raw") / series, held)
    _claim(ds, held, series)
    [manifest] = held.rglob("manifest.json")
    document: dict[str, object] = json.loads(manifest.read_text())
    document["image_root"] = "../../../.."
    _ = manifest.write_text(json.dumps(document))

    plan = plan_export(ds)

    assert plan.refusals == ()
    assert ("../../../..", "outside_provenance") in [
        (k.path, k.reason) for k in plan.report.kept_paths
    ]


@pytest.mark.parametrize("series", ["behavior", "tags"])
def test_a_revision_without_images_is_copied(tmp_path: Path, series: str) -> None:
    ds = make_dataset(tmp_path / "ds")
    other = make_dataset(tmp_path / "other", name="other")
    if series == "behavior":
        _ = write_revision(other, "7", event_set())
    else:
        _ = write_tags(other, tag_table({("G", "S"): {"a": 1}}, {"a": "int"}))
    _claim(ds, other.get_root("labels_raw") / series, series)
    before = _resolved(ds, series)

    imported = _round_trip(ds, tmp_path, other.base_dir)

    assert _resolved(imported, series).digest == before.digest


def test_the_series_marker_is_copied(tmp_path: Path) -> None:
    ds, _, _ = _claimed(tmp_path, "a.png")

    plan = plan_export(ds)

    [marker] = [
        n for n in _names(plan) if n.endswith(".mosaic-series") and "imported" in n
    ]
    assert marker.startswith("dataset/imported/labels/points/keypoints/")


def test_an_imported_dataset_exports_to_the_same_result(tmp_path: Path) -> None:
    ds, other, _ = _claimed(tmp_path, "a.png", "b.png")
    imported = _round_trip(ds, tmp_path, other.base_dir)

    plan = plan_export(imported)
    second = tmp_path / "second.mosaic"
    _exported(imported, second)
    again = open_dataset(import_dataset(second, tmp_path / "again").manifest)

    assert plan.refusals == ()
    assert plan.report.left_out == () or all(
        line.reason == "process_state" for line in plan.report.left_out
    )
    assert _resolved(again).digest == _resolved(imported).digest
    assert _images_of(again) == [b"a.png\n", b"b.png\n"]
    assert plan_export(again).refusals == ()


def test_label_images_outside_are_listed_for_an_own_revision(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    image = _file(tmp_path / "images" / "a.png")
    _ = _save(ds, [image])

    plan = plan_export(ds)

    assert plan.refusals == ()
    assert [(k.path, k.reason) for k in plan.report.kept_paths] == [
        (image.as_posix(), "label_payload")
    ]


def test_label_images_below_a_folder_that_is_left_out_refuse(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = _save(ds, [_file(ds.base_dir / "_tracking" / "x" / "a.png")])

    plan = plan_export(ds)

    assert _refusals(plan) == [("outside_revision", ("_tracking/x/a.png",))]


def test_an_image_path_that_leaves_the_dataset_refuses(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = _file(tmp_path / "a.png")
    payload = _save(ds, [_file(ds.base_dir / "a.png")])
    _edit_images(payload, "../a.png")

    plan = plan_export(ds)

    assert _refusals(plan) == [("outside_revision", ("../a.png",))]


def test_label_images_on_linked_storage_have_their_own_message(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    (tmp_path / "big").mkdir()
    (ds.base_dir / "shots").symlink_to(tmp_path / "big")
    image = _file(ds.base_dir / "shots" / "a.png")
    _ = _save(ds, [image])

    plan = plan_export(ds)

    assert _refusals(plan) == [("outside_revision", (str(image.resolve()),))]
    assert "reaches through a link" in plan.refusals[0].message
    assert "save the labels again in that dataset" in plan.refusals[0].message


def test_a_file_below_a_folder_that_no_export_copies_names_it(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    held = _file(ds.base_dir / "_tracking" / "a.npz")
    index = ds.get_root("features") / "index.csv"
    _ = index.write_text(f"abs_path\n{held}\n")

    with pytest.raises(ExportRefusedError) as refused:
        _exported(ds, tmp_path / "out.mosaic")

    assert refused.value.reason == "outside_files"
    assert "`_tracking`" in str(refused.value)
    assert "correct the link or the index" in str(refused.value)


def test_a_row_that_names_a_linked_payload_refuses(tmp_path: Path) -> None:
    ds, _, _ = _claimed(tmp_path, "a.png")
    payload = _resolved(ds).payload
    # A link of the same name elsewhere, with the manifest beside it.
    alias = tmp_path / "alias" / "rev1"
    _ = shutil.copytree(payload.parent, alias)
    (alias / _PAYLOAD).unlink()
    (alias / _PAYLOAD).symlink_to(payload)
    index = series_index_path(ds, "keypoints")
    kept = index.read_text().replace(str(payload), str(alias / _PAYLOAD))
    _ = ds.remove_scan_source("labels", "points")
    _ = index.write_text(kept)

    plan = plan_export(ds)

    assert ("raw_link", (str(alias.resolve() / _PAYLOAD),)) in _refusals(plan)


def test_an_export_name_that_is_a_path_refuses(tmp_path: Path) -> None:
    ds, _, _ = _claimed(tmp_path, "a.png")
    manifest = _resolved(ds).payload.parent / "manifest.json"
    document: dict[str, object] = json.loads(manifest.read_text())
    document["exports"] = {"../elsewhere.json": "0"}
    _ = manifest.write_text(json.dumps(document))
    _ = _file(manifest.parent.parent / "elsewhere.json")

    plan = plan_export(ds)

    assert _refusals(plan) == [("missing", (str(manifest.resolve()),))]


def test_a_payload_that_does_not_read_is_listed(tmp_path: Path) -> None:
    ds, other, images = _foreign(tmp_path, "a.png")
    payload = _save(other, images)
    _ = payload.write_text("{}")
    _edit_manifest(payload, digest=payload_digest(payload.read_bytes()))
    _claim(ds, other.get_root("labels_raw") / "keypoints")

    plan = plan_export(ds)

    assert plan.refusals == ()
    assert [(k.file.rsplit("/", 1)[1], k.reason) for k in plan.report.kept_paths] == [
        (_PAYLOAD, "unparsed")
    ]


def test_an_absent_image_outside_the_dataset_is_kept_for_an_own_revision(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    payload = _save(ds, [_file(ds.base_dir / "a.png")])
    _edit_images(payload, "../nothing.png")

    assert plan_export(ds).refusals == ()


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads every file")
def test_a_payload_that_cannot_be_read_keeps_its_cell(tmp_path: Path) -> None:
    ds, _, _ = _claimed(tmp_path, "a.png")
    payload = _resolved(ds).payload
    payload.chmod(0)

    plan = plan_export(ds, leave_out_missing=True)
    payload.chmod(0o644)

    assert plan.refusals == ()
    assert str(payload.resolve()) in [line.path for line in plan.report.kept_paths]


def test_a_revision_outside_labels_raw_is_judged_too(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    image = _file(tmp_path / "images" / "a.png")
    payload = _save(ds, [image])
    held = ds.base_dir / "claimed" / _KEY / "rev1"
    _ = shutil.copytree(payload.parent, held)
    shutil.rmtree(ds.get_root("labels_raw") / "keypoints")
    _claim(ds, ds.base_dir / "claimed")

    listed = plan_export(ds)
    _edit_manifest(held / _PAYLOAD, image_root="../../../..")
    leaving = plan_export(ds)

    assert [(k.path, k.reason) for k in listed.report.kept_paths] == [
        (image.as_posix(), "label_payload")
    ]
    assert _refusals(leaving) == [
        ("outside_revision", (f"claimed/{_KEY}/rev1/manifest.json",))
    ]


def test_an_image_folder_that_the_dataset_holds_is_not_taken(tmp_path: Path) -> None:
    ds, other, _ = _claimed(tmp_path, "a.png")
    folder = _image_folder(other.base_dir).removeprefix("dataset/")
    _ = _file(ds.base_dir / folder / "shots" / "a.png", "earlier\n")
    _ = _file(ds.base_dir / "imported" / ".mosaic-project-file", "{}")

    plan = plan_export(ds)

    assert plan.refusals == ()
    assert f"dataset/{folder}-2/shots/a.png" in _names(plan)


@pytest.mark.parametrize("name", [".x.tmp/a.png", "shots/.a.png.tmp"])
def test_an_outside_label_image_with_a_left_out_name_refuses(
    name: str, tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    other = make_dataset(tmp_path / "other", name="other")
    held = _file(other.base_dir / name)
    _ = _save(other, [held])
    _claim(ds, other.get_root("labels_raw") / "keypoints")

    plan = plan_export(ds)

    assert _refusals(plan) == [("outside_files", (str(held.resolve()),))]


@pytest.mark.parametrize(
    "name", ["_tracking/a.png", ".mosaic/rows/a.png", "models/k/.copy-1/a.png"]
)
def test_a_name_that_counts_only_at_its_own_place_is_copied(
    name: str, tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    other = make_dataset(tmp_path / "other", name="other")
    _ = _save(other, [_file(other.base_dir / name)])
    _claim(ds, other.get_root("labels_raw") / "keypoints")

    first = plan_export(ds)
    _ = export_dataset(ds, tmp_path / "out.mosaic")
    result = import_dataset(tmp_path / "out.mosaic", tmp_path / "imported")
    second = plan_export(open_dataset(result.manifest))

    assert first.refusals == ()
    assert second.refusals == ()
    held = {member.name for member in first.members}
    assert held <= {member.name for member in second.members}
