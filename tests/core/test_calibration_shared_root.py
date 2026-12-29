"""A dataset whose ``cameras`` root is the directory of another root.

The two roots would own one ``index.csv``. The ``cameras`` root is then
unusable: calibrations are refused, and every pass treats the shared index as
that of the other root.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner, Result

from mosaic.cli import app

from mosaic.core.dataset import Dataset, open_dataset
from mosaic.core.pipeline.calibration_index import unmatched_calibration_findings
from mosaic.core.pipeline.camera_index import (
    CameraFile,
    CameraIndexError,
    CameraKey,
    read_camera_rows,
    stored_camera_paths,
    write_camera_files,
)
from mosaic.core.pipeline.dataset_indexes import iter_dataset_indexes
from mosaic.core.pipeline.index_commit import read_index_frame
from mosaic.core.pipeline.index_csv import index_records
from mosaic.core.recording import RecordingKey
from tests.helpers import (
    MakeStore,
    declare_media_source,
    make_dataset,
    motif_store,
    ring_system,
    scan,
    tree_bytes,
)

_RECORDING = RecordingKey("", "rec")

Share = Callable[[Dataset], None]
"""Makes the media_raw root of a dataset the directory of its cameras root."""


def _set_media_root(dataset: Dataset, path: str | Path) -> None:
    dataset.set_root("media_raw", path)
    dataset.save()


def relative(dataset: Dataset) -> None:
    _set_media_root(dataset, "cameras")


def dotted(dataset: Dataset) -> None:
    _set_media_root(dataset, "./cameras")


def absolute(dataset: Dataset) -> None:
    _set_media_root(dataset, dataset.base_dir / "cameras")


def symlinked(dataset: Dataset) -> None:
    (dataset.base_dir / "cameras").mkdir(exist_ok=True)
    (dataset.base_dir / "videos").symlink_to(
        dataset.base_dir / "cameras", target_is_directory=True
    )
    _set_media_root(dataset, "videos")


def symlinked_absolute(dataset: Dataset) -> None:
    """An absolute root is taken as written, so only the directory tells."""
    (dataset.base_dir / "cameras").mkdir(exist_ok=True)
    (dataset.base_dir / "videos").symlink_to(
        dataset.base_dir / "cameras", target_is_directory=True
    )
    _set_media_root(dataset, dataset.base_dir / "videos")


def other_case(dataset: Dataset) -> None:
    (dataset.base_dir / "cameras").mkdir(exist_ok=True)
    if not (dataset.base_dir / "Cameras").exists():
        pytest.skip("the disk tells letter cases apart")
    _set_media_root(dataset, "Cameras")


def earlier_release(dataset: Dataset) -> None:
    """A manifest without the ``cameras`` root, which opening adds."""
    relative(dataset)
    document = yaml.safe_load(dataset.manifest_path.read_text())
    del document["roots"]["cameras"]
    _ = dataset.manifest_path.write_text(yaml.safe_dump(document))


_SHARES = [
    relative,
    dotted,
    absolute,
    symlinked,
    symlinked_absolute,
    other_case,
    earlier_release,
]


def _shared(tmp_path: Path, make_imgstore: MakeStore, share: Share) -> Dataset:
    """A dataset with two cameras of one recording, scanned into the shared root."""
    dataset = make_dataset(tmp_path / "ds")
    stores = tmp_path / "stores"
    stores.mkdir()
    share(dataset)
    dataset = open_dataset(dataset.manifest_path)
    declare_media_source(dataset, stores, camera_sets=(("A", "B"),))
    for serial in "AB":
        _ = motif_store(make_imgstore, stores / f"rec.{serial}", serial)
    _ = scan(dataset)
    return dataset


def _media_index(dataset: Dataset) -> Path:
    return dataset.get_root("media_raw") / "index.csv"


def _set(dataset: Dataset) -> None:
    _ = dataset.set_calibration(ring_system("A", "B", size=None), [_RECORDING])


def _cli(*arguments: str) -> Result:
    return CliRunner().invoke(app, list(arguments))


def _files(dataset: Dataset) -> tuple[bytes, list[str]]:
    """The media index of the shared directory, and the name of each other file."""
    directory = dataset.base_dir / "cameras"
    return _media_index(dataset).read_bytes(), sorted(tree_bytes(directory))


def _message(error: pytest.ExceptionInfo[CameraIndexError]) -> str:
    message = str(error.value)
    assert "'cameras'" in message
    assert "'media_raw'" in message
    assert 'Dataset.set_root("cameras", ' in message
    return message


@pytest.mark.parametrize("share", _SHARES)
def test_calibrations_are_refused_and_the_media_index_stays(
    tmp_path: Path,
    make_imgstore: MakeStore,
    capsys: pytest.CaptureFixture[str],
    share: Share,
) -> None:
    dataset = _shared(tmp_path, make_imgstore, share)
    index = _media_index(dataset)
    assert len(dataset.read_media_index()) == 2
    before = _files(dataset)

    with pytest.raises(CameraIndexError) as refused:
        _set(dataset)
    _ = _message(refused)
    with pytest.raises(CameraIndexError):
        _ = dataset.set_calibration(
            ring_system("A", "B", size=None), [_RECORDING], dry_run=True
        )
    with pytest.raises(CameraIndexError):
        _ = dataset.calibration("", "rec")
    with pytest.raises(CameraIndexError):
        _ = dataset.calibrations()
    with pytest.raises(CameraIndexError):
        _ = read_camera_rows(dataset, "calibration")
    with pytest.raises(CameraIndexError):
        _ = stored_camera_paths(dataset, "calibration")
    for arguments in (["show"], ["show", "-r", "rec"]):
        shown = _cli("calibration", *arguments, "-m", str(dataset.manifest_path))
        assert shown.exit_code == 1
        assert "media_raw" in shown.output
    assert _files(dataset) == before

    assert unmatched_calibration_findings(dataset) == ()
    _ = capsys.readouterr()
    _ = scan(dataset)
    assert "calibration" not in capsys.readouterr().err
    assert _files(dataset) == before
    assert [i.root_key for i in iter_dataset_indexes(dataset) if i.path == index] == [
        "media_raw"
    ]


@pytest.mark.parametrize("share", [relative, symlinked, earlier_release])
def test_the_passes_over_the_indexes_leave_the_media_index_to_its_root(
    tmp_path: Path, make_imgstore: MakeStore, share: Share
) -> None:
    dataset = _shared(tmp_path, make_imgstore, share)
    shutil.rmtree(tmp_path / "stores" / "rec.B")
    index = _media_index(dataset)
    before = index.read_bytes()

    assert dataset.reindex(dry_run=False) == {}
    assert dataset.reindex("cameras", dry_run=False) == {}
    applied = _cli("reindex", "-m", str(dataset.manifest_path), "--apply")
    assert applied.exit_code == 0, applied.output
    assert index.read_bytes() == before
    _ = dataset.reconcile(apply=True)
    assert index.read_bytes() == before

    rows = index_records(read_index_frame(index))
    stores = f"{tmp_path / 'stores'}/"
    moved = f"{stores}old/"
    _ = dataset.rewrite_index_paths({stores: moved})
    assert index_records(read_index_frame(index)) == [
        {**row, "abs_path": row["abs_path"].replace(stores, moved)} for row in rows
    ]


@pytest.mark.parametrize("share", [relative, earlier_release])
def test_a_write_of_camera_files_is_refused_before_anything_is_written(
    tmp_path: Path, make_imgstore: MakeStore, share: Share
) -> None:
    dataset = _shared(tmp_path, make_imgstore, share)
    before = _files(dataset)
    file = CameraFile(
        key=CameraKey("", "rec", "A"),
        digest="0",
        width=4,
        height=4,
        provenance="declared",
        rig="0",
        text="{}",
    )

    with pytest.raises(CameraIndexError) as refused:
        _ = write_camera_files(dataset, "calibration", [file], replace_recordings=True)

    _ = _message(refused)
    assert _files(dataset) == before


def test_the_remedy_of_the_refusal_works(
    tmp_path: Path, make_imgstore: MakeStore
) -> None:
    dataset = _shared(tmp_path, make_imgstore, earlier_release)
    before = _media_index(dataset).read_bytes()

    dataset.set_root("cameras", "camera_files")
    dataset.save()
    dataset = open_dataset(dataset.manifest_path)
    _set(dataset)

    system = dataset.calibration("", "rec")
    assert system is not None
    assert sorted(system.cameras) == ["A", "B"]
    assert _media_index(dataset).read_bytes() == before


def test_another_root_of_the_directory_is_named(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path / "ds")
    dataset.set_root("tracks_raw", "cameras")

    with pytest.raises(CameraIndexError, match="'tracks_raw'"):
        _ = dataset.calibrations()


def test_a_media_root_moved_onto_stored_calibrations_can_be_moved_back(
    tmp_path: Path, make_imgstore: MakeStore
) -> None:
    def keep(dataset: Dataset) -> None:
        dataset.save()

    dataset = _shared(tmp_path, make_imgstore, keep)
    _set(dataset)
    stored = dataset.calibrations()
    earlier = dataset.get_root("media_raw")

    relative(dataset)
    with pytest.raises(
        CameraIndexError, match="set the root 'media_raw' back to its earlier directory"
    ):
        _ = dataset.calibrations()

    _set_media_root(dataset, earlier)
    assert dataset.calibrations() == stored
