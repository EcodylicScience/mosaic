"""``MOSAIC_PATH_MAP`` reaches every dataset a process opens.

A pod mounts the storage the submitting machine wrote under another prefix. Each
test builds the datasets under ``tmp_path / "site"``, renames that directory to
``tmp_path / "mount"`` and maps the one onto the other, so the source prefix does
not exist, as in a pod.
"""

from __future__ import annotations

import json
import multiprocessing as mp
from dataclasses import dataclass
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mosaic.cli import app
from mosaic.core.annotations.projection import write_keypoint_set_revision
from mosaic.core.dataset import Dataset, open_dataset
from mosaic.core.manifest import DatasetLink, LabelsScanSource
from mosaic.core.pipeline.entry_pool import worker_dataset
from mosaic.core.pipeline.label_series import LabelRevisionRef
from mosaic.core.pipeline.label_series_index import (
    read_label_series,
    resolve_series_refs,
)
from mosaic.core.pipeline.process_pool import caller_guarded_process_pool
from mosaic.core.stored_paths import PATH_MAP_VARIABLE, PathMapError
from tests.helpers import (
    make_dataset,
    pose_frame,
    pose_object,
    pose_set,
    revision_file,
)

KEY = "17-openfield"


@dataclass(frozen=True)
class Moved:
    """Datasets written under *site*, which is renamed to *mount*.

    Attributes:
        site: Where the datasets were written. It no longer exists.
        mount: Where they are.
        cell: The ``abs_path`` of the library's one keypoint revision, as the
            library recorded it: absolute, under the project, under *site*.
    """

    site: Path
    mount: Path
    cell: str

    def manifest(self, name: str) -> Path:
        return self.mount / name / "dataset.yaml"

    def map_to_mount(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(
            PATH_MAP_VARIABLE, json.dumps({str(self.site): str(self.mount)})
        )


@pytest.fixture
def moved(tmp_path: Path) -> Moved:
    """A project with a saved set, a library that claims it, and a consumer that links the library.

    The library's index names the project's file by an absolute path. The
    consumer links the library by a relative path.
    """
    site = tmp_path / "site"
    project = make_dataset(site / "project", name="project")
    frames = [pose_frame("frame.png", pose_object((10.0, 12.0), (30.0, 20.0)))]
    revision = write_keypoint_set_revision(
        project,
        set_key=KEY,
        annotations=pose_set(frames, image_root=project.base_dir),
        origin={"dolt_commit": "c1"},
    ).revision
    library = make_dataset(site / "library", name="library")
    library.add_scan_source(
        LabelsScanSource(
            id="claim",
            path=str(project.get_root("labels_raw") / "keypoints" / KEY),
            files=(revision_file(revision),),
            series="keypoints",
        )
    )
    _ = library.scan_labels()
    consumer = make_dataset(site / "consumer", name="consumer")
    _ = consumer.add_link(DatasetLink(id="library", path="../library"))
    cell = read_label_series(library, "keypoints")["abs_path"].iloc[0]
    assert cell.startswith(str(site)), "the row is absolute and out of tree"
    mount = tmp_path / "mount"
    _ = site.rename(mount)
    return Moved(site=site, mount=mount, cell=cell)


def _in_mount(moved: Moved) -> Path:
    return moved.mount / Path(moved.cell).relative_to(moved.site)


def test_a_series_row_under_the_source_prefix_resolves_under_the_destination(
    moved: Moved, monkeypatch: pytest.MonkeyPatch
) -> None:
    moved.map_to_mount(monkeypatch)
    library = open_dataset(moved.manifest("library"))

    assert library.resolve_path(moved.cell) == _in_mount(moved)
    (found,) = resolve_series_refs(
        library, "keypoints", [LabelRevisionRef(key=KEY)], kind="test"
    )
    assert found.revision == 1
    assert found.payload == _in_mount(moved)


def test_without_the_variable_the_row_stays_missing(moved: Moved) -> None:
    library = open_dataset(moved.manifest("library"))

    assert library.resolve_path(moved.cell) == Path(moved.cell)
    assert not Path(moved.cell).exists()


def test_a_malformed_value_fails_the_open(
    moved: Moved, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(PATH_MAP_VARIABLE, "not json")

    with pytest.raises(PathMapError, match=PATH_MAP_VARIABLE):
        _ = open_dataset(moved.manifest("library"))


def test_the_command_line_names_the_variable_of_a_malformed_value(
    moved: Moved, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(PATH_MAP_VARIABLE, '{"relative": "/mnt"}')

    result = CliRunner().invoke(
        app, ["describe", "--manifest", str(moved.manifest("library"))]
    )

    assert result.exit_code != 0
    assert PATH_MAP_VARIABLE in result.output


def test_a_linked_dataset_resolves_the_row_through_the_map(
    moved: Moved, monkeypatch: pytest.MonkeyPatch
) -> None:
    moved.map_to_mount(monkeypatch)
    consumer = open_dataset(moved.manifest("consumer"))

    (_own, linked) = consumer.lookup_order("labels")

    assert linked.dataset.resolve_path(moved.cell) == _in_mount(moved)


def test_an_enclosing_dataset_resolves_the_row_through_the_map(
    moved: Moved, monkeypatch: pytest.MonkeyPatch
) -> None:
    moved.map_to_mount(monkeypatch)
    consumer = open_dataset(moved.manifest("consumer"))
    inside = moved.mount / "library" / "labels_raw"

    opened = consumer.open_enclosing([inside])[inside]

    assert opened is not None
    assert opened.resolve_path(moved.cell) == _in_mount(moved)


def test_a_worker_dataset_resolves_the_row_through_the_map(
    moved: Moved, monkeypatch: pytest.MonkeyPatch
) -> None:
    moved.map_to_mount(monkeypatch)

    opened = worker_dataset(str(moved.manifest("library")))

    assert opened.resolve_path(moved.cell) == _in_mount(moved)


def resolved_in_worker(manifest: str, cell: str) -> str:
    """What a process worker's dataset makes of *cell*."""
    return str(worker_dataset(manifest).resolve_path(cell))


def test_a_pool_worker_resolves_the_row_through_the_map(
    moved: Moved, monkeypatch: pytest.MonkeyPatch
) -> None:
    moved.map_to_mount(monkeypatch)

    with caller_guarded_process_pool(1, mp.get_context("spawn")) as pool:
        answer = pool.submit(
            resolved_in_worker, str(moved.manifest("library")), moved.cell
        ).result(timeout=120)

    assert answer == str(_in_mount(moved))


def _open(moved: Moved, monkeypatch: pytest.MonkeyPatch, mapping: str) -> Dataset:
    monkeypatch.setenv(PATH_MAP_VARIABLE, mapping)
    return open_dataset(moved.manifest("library"))


def test_a_remap_after_load_adds_to_the_environment_pairs(
    moved: Moved, monkeypatch: pytest.MonkeyPatch
) -> None:
    library = _open(moved, monkeypatch, json.dumps({str(moved.site): str(moved.mount)}))

    library.remap_roots({"/other-machine": "/new-home"})

    assert library.remap_path(moved.cell) == _in_mount(moved)
    assert library.remap_path("/other-machine/x") == Path("/new-home/x")


def test_a_remap_for_the_same_source_replaces_the_environment_pair(
    moved: Moved, monkeypatch: pytest.MonkeyPatch
) -> None:
    library = _open(moved, monkeypatch, json.dumps({str(moved.site): str(moved.mount)}))

    library.remap_roots({str(moved.site): "/new-home"})

    assert library.remap_path(moved.cell) == Path("/new-home") / Path(
        moved.cell
    ).relative_to(moved.site)
    assert library.remap_path(Path("/other-machine/x")) == Path("/other-machine/x")


def test_successive_remaps_accumulate(
    moved: Moved, monkeypatch: pytest.MonkeyPatch
) -> None:
    library = _open(moved, monkeypatch, "")

    library.remap_roots({"/a": "/x"})
    library.remap_roots({"/b": "/y"})

    assert library.remap_path("/a/1") == Path("/x/1")
    assert library.remap_path("/b/1") == Path("/y/1")
