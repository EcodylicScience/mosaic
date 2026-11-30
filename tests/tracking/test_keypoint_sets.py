"""The revision reader: a saved keypoint set read back with its images anchored."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from mosaic.core.annotations.pose_annotations import PoseAnnotationSet, PoseFrame
from mosaic.core.annotations.projection import write_keypoint_set_revision
from mosaic.core.dataset import Dataset, open_dataset
from mosaic.core.manifest import LabelsScanSource
from mosaic.core.pipeline.label_series_index import (
    LabelSeriesTamperedError,
    ResolvedRevision,
)
from mosaic.core.stored_paths import PATH_MAP_VARIABLE
from mosaic.tracking import register_ops
from mosaic.tracking.keypoint_sets import (
    KeypointSetRef,
    read_resolved_set,
    resolve_keypoint_sets,
    revision_image_root,
)
from mosaic.tracking.ops import prepare
from mosaic.tracking.ops.prepare import PrepareTrainingDataParams, check_preparation
from tests.helpers import (
    map_prefix,
    KEYPOINTS_PAYLOAD,
    count_stats,
    make_dataset,
    pose_frame,
    pose_object,
    pose_set,
    revision_file,
)

register_ops()

SET_KEY = "17-openfield"


@pytest.fixture
def claimed(tmp_path: Path) -> tuple[Dataset, Dataset]:
    """A project that saved a frame of two recordings, and a library that claimed its revision."""
    project = make_dataset(tmp_path / "52", name="mice")
    library = make_dataset(tmp_path / "libraries" / "7", name="library")
    frames: list[PoseFrame] = []
    for sequence in ("m01", "m02"):
        relative = Path(f"media/frames/{sequence}/frame_000000.png")
        image = project.base_dir / relative
        image.parent.mkdir(parents=True)
        _ = image.write_bytes(sequence.encode())
        frames.append(
            pose_frame(
                relative, pose_object((10.0, 12.0), (30.0, 20.0)), sequence=sequence
            )
        )
    saved = write_keypoint_set_revision(
        project,
        set_key=SET_KEY,
        annotations=pose_set(frames, image_root=project.base_dir),
        origin={"dolt_commit": "c1"},
    )
    library.add_scan_source(
        LabelsScanSource(
            id="mice-set",
            path=str(project.get_root("labels_raw") / "keypoints" / SET_KEY),
            files=(revision_file(saved.revision),),
            series="keypoints",
        )
    )
    _ = library.scan_labels()
    return project, library


def test_read_resolved_set_anchors_images_at_the_manifest_image_root(
    claimed: tuple[Dataset, Dataset],
) -> None:
    project, library = claimed
    (item,) = resolve_keypoint_sets(
        library, (KeypointSetRef(set_key=SET_KEY),), kind="any-op"
    )

    state = read_resolved_set(library, item)
    root = revision_image_root(state.image_root)

    assert root.resolve() == project.base_dir.resolve()
    for frame in state.frames:
        assert (root / frame.image_path).is_file()


@pytest.fixture
def outside_image(tmp_path: Path) -> tuple[Dataset, Path, Path]:
    """A library that claims a revision whose one image lies outside every dataset.

    The image is under ``site``, so the revision records it by an absolute path.
    ``site`` is then renamed to ``mount``, as a pod mounts the storage under
    another prefix. Returns the library, ``site`` and ``mount``.
    """
    base = tmp_path.resolve()
    project = make_dataset(base / "52", name="mice")
    library = make_dataset(base / "libraries" / "7", name="library")
    site = base / "site"
    site.mkdir()
    _ = (site / "frame_000000.png").write_bytes(b"m01")
    frame = pose_frame(
        site / "frame_000000.png",
        pose_object((10.0, 12.0), (30.0, 20.0)),
        sequence="m01",
    )
    saved = write_keypoint_set_revision(
        project,
        set_key=SET_KEY,
        annotations=pose_set([frame], image_root=project.base_dir),
        origin={"dolt_commit": "c1"},
    )
    library.add_scan_source(
        LabelsScanSource(
            id="mice-set",
            path=str(project.get_root("labels_raw") / "keypoints" / SET_KEY),
            files=(revision_file(saved.revision),),
            series="keypoints",
        )
    )
    _ = library.scan_labels()
    mount = base / "mount"
    _ = site.rename(mount)
    return library, site, mount


def test_read_resolved_set_maps_an_absolute_image_path_under_the_source_prefix(
    outside_image: tuple[Dataset, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    library, site, mount = outside_image
    reference = (KeypointSetRef(set_key=SET_KEY),)
    (unmapped,) = resolve_keypoint_sets(library, reference, kind="any-op")

    recorded = read_resolved_set(library, unmapped).frames[0].image_path
    assert recorded == site / "frame_000000.png", "as recorded without the map"

    map_prefix(monkeypatch, site, mount)
    pod = open_dataset(library.manifest_path)
    (item,) = resolve_keypoint_sets(pod, reference, kind="any-op")
    state = read_resolved_set(pod, item)

    assert state.frames[0].image_path == mount / "frame_000000.png"
    assert state.resolve(state.frames[0]).is_file()


def test_read_resolved_set_makes_no_stat_of_an_absolute_image_with_no_map(
    outside_image: tuple[Dataset, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    library, site, _ = outside_image
    monkeypatch.delenv(PATH_MAP_VARIABLE, raising=False)
    unmapped = open_dataset(library.manifest_path)
    (item,) = resolve_keypoint_sets(
        unmapped, (KeypointSetRef(set_key=SET_KEY),), kind="any-op"
    )
    calls = count_stats(monkeypatch)

    image = read_resolved_set(unmapped, item).frames[0].image_path

    assert image == site / "frame_000000.png"
    assert site / "frame_000000.png" not in calls


def test_revision_image_root_refuses_a_set_without_one() -> None:
    with pytest.raises(ValueError, match="lacks an image root"):
        _ = revision_image_root(None)


def test_resolve_keypoint_sets_requires_kind_as_a_keyword() -> None:
    parameter = inspect.signature(resolve_keypoint_sets).parameters["kind"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is inspect.Parameter.empty


def test_prepare_reads_each_set_through_read_resolved_set(
    claimed: tuple[Dataset, Dataset], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, library = claimed
    read: list[str] = []
    real = prepare.read_resolved_set

    def spy(ds: Dataset, item: ResolvedRevision) -> PoseAnnotationSet:
        read.append(item.key)
        return real(ds, item)

    monkeypatch.setattr(prepare, "read_resolved_set", spy)
    check_preparation(
        library,
        PrepareTrainingDataParams(sets=(KeypointSetRef(set_key=SET_KEY),)),
    )
    assert read == [SET_KEY]


def test_resolve_keypoint_sets_refuses_a_revision_edited_in_place(
    claimed: tuple[Dataset, Dataset],
) -> None:
    project, library = claimed
    payload = (
        project.get_root("labels_raw")
        / "keypoints"
        / SET_KEY
        / "rev1"
        / KEYPOINTS_PAYLOAD
    )
    _ = payload.write_bytes(payload.read_bytes() + b" ")

    with pytest.raises(LabelSeriesTamperedError, match="immutable"):
        _ = resolve_keypoint_sets(
            library, (KeypointSetRef(set_key=SET_KEY),), kind="any-op"
        )
