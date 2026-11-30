"""``MOSAIC_PATH_MAP`` reaches every dataset a process opens.

A pod mounts the storage the submitting machine wrote under another prefix. Each
test builds the datasets under ``tmp_path / "site"``, renames that directory to
``tmp_path / "mount"`` and maps the one onto the other, so the source prefix does
not exist, as in a pod.
"""

from __future__ import annotations

import json
import multiprocessing as mp
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mosaic.cli import app
from mosaic.cli._context import load_dataset
from mosaic.core.annotations.projection import write_keypoint_set_revision
from mosaic.core.dataset import Dataset, open_dataset
from mosaic.core.manifest import DatasetLink, LabelsScanSource, read_manifest
from mosaic.core.pipeline.entry_pool import worker_dataset
from mosaic.core.pipeline.label_series import LabelRevisionRef
from mosaic.core.pipeline.label_series_index import (
    read_label_series,
    resolve_series_refs,
)
from mosaic.core.pipeline.process_pool import caller_guarded_process_pool
from mosaic.core.stored_paths import PATH_MAP_VARIABLE, PathMapError
from tests.helpers import (
    assert_tree_unchanged,
    make_dataset,
    pose_frame,
    pose_object,
    pose_set,
    revision_file,
    tree_snapshot,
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


@dataclass(frozen=True)
class Roots:
    """A dataset whose manifest records absolute roots under *site*, renamed to *mount*.

    Attributes:
        site: Where the dataset was written. It no longer exists.
        mount: Where it is.
        manifest: The manifest under *mount*.
        recorded: The roots as ``dataset.yaml`` holds them.
    """

    site: Path
    mount: Path
    manifest: Path
    recorded: dict[str, str]

    def map_to_mount(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(
            PATH_MAP_VARIABLE, json.dumps({str(self.site): str(self.mount)})
        )

    def at_mount(self, key: str) -> Path:
        return self.mount / "ds" / key


def _absolute_roots(tmp_path: Path, *, rename: bool) -> Roots:
    site = tmp_path / "site"
    written = make_dataset(site / "ds", roots=["media_raw", "tracks"])
    recorded = dict(read_manifest(written.manifest_path).roots)
    for key in ("media_raw", "tracks"):
        assert recorded[key].startswith(str(site)), recorded
    mount = tmp_path / "mount"
    if rename:
        _ = site.rename(mount)
    where = mount if rename else site
    return Roots(
        site=site,
        mount=mount,
        manifest=where / "ds" / "dataset.yaml",
        recorded=recorded,
    )


@pytest.fixture
def roots(tmp_path: Path) -> Roots:
    return _absolute_roots(tmp_path, rename=True)


def test_an_absolute_root_under_the_source_prefix_resolves_under_the_destination(
    roots: Roots, monkeypatch: pytest.MonkeyPatch
) -> None:
    roots.map_to_mount(monkeypatch)

    opened = open_dataset(roots.manifest, ensure_roots=True)

    assert opened.get_root("media_raw") == roots.at_mount("media_raw")
    assert opened.get_root("tracks") == roots.at_mount("tracks")
    assert not roots.site.exists(), "no directory is made under the source prefix"


def test_a_root_that_exists_as_written_is_returned_as_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    here = _absolute_roots(tmp_path, rename=False)
    monkeypatch.setenv(
        PATH_MAP_VARIABLE, json.dumps({str(here.site): str(tmp_path / "elsewhere")})
    )

    opened = open_dataset(here.manifest)

    assert opened.get_root("media_raw") == here.site / "ds" / "media_raw"
    assert not (tmp_path / "elsewhere").exists()


def test_a_save_after_a_load_with_the_map_records_the_roots_as_they_were(
    roots: Roots, monkeypatch: pytest.MonkeyPatch
) -> None:
    roots.map_to_mount(monkeypatch)
    opened = open_dataset(roots.manifest)

    opened.save()

    assert read_manifest(roots.manifest).roots == roots.recorded
    assert opened.get_root("media_raw") == roots.at_mount("media_raw")


def test_a_remap_of_the_roots_leaves_the_manifest_as_recorded(
    roots: Roots,
) -> None:
    opened = open_dataset(roots.manifest, ensure_roots=False)

    opened.remap_roots({str(roots.site): str(roots.mount)})
    opened.save()

    assert opened.get_root("media_raw") == roots.at_mount("media_raw")
    assert read_manifest(roots.manifest).roots == roots.recorded


def test_a_manifest_mutation_keeps_the_mapping_of_the_roots(
    roots: Roots,
) -> None:
    opened = open_dataset(roots.manifest, ensure_roots=False)
    opened.remap_roots({str(roots.site): str(roots.mount)})

    opened.mutate_manifest(lambda manifest: None)

    assert opened.get_root("media_raw") == roots.at_mount("media_raw")
    assert opened.get_root("tracks") == roots.at_mount("tracks")
    assert not roots.site.exists()
    assert read_manifest(roots.manifest).roots == roots.recorded


def _read_only_load(manifest: Path) -> Dataset:
    return load_dataset(manifest, read_only=True)


def _open_without_roots(manifest: Path) -> Dataset:
    return open_dataset(manifest, ensure_roots=False)


@pytest.mark.parametrize(
    "opening",
    [_read_only_load, _open_without_roots],
    ids=["read_only", "ensure_roots_false"],
)
def test_a_read_only_open_with_the_map_writes_nothing(
    roots: Roots,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    opening: Callable[[Path], Dataset],
) -> None:
    roots.map_to_mount(monkeypatch)
    manifest_bytes = roots.manifest.read_bytes()
    before = tree_snapshot(tmp_path)

    opened = opening(roots.manifest)

    assert opened.get_root("media_raw") == roots.at_mount("media_raw")
    assert_tree_unchanged(tmp_path, before)
    assert roots.manifest.read_bytes() == manifest_bytes


def test_a_declared_source_path_under_the_source_prefix_resolves_under_the_destination(
    roots: Roots, monkeypatch: pytest.MonkeyPatch
) -> None:
    roots.map_to_mount(monkeypatch)
    opened = open_dataset(roots.manifest)
    source = LabelsScanSource(id="s", path=str(roots.site / "ds" / "labels"))

    assert opened.resolve_source_path(source) == roots.mount / "ds" / "labels"


def test_an_unset_variable_makes_no_stat_to_resolve_a_root_or_a_declared_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    here = _absolute_roots(tmp_path, rename=False)
    opened = open_dataset(here.manifest)
    link = DatasetLink(id="library", path=str(here.site / "library"))
    calls: list[Path] = []
    exists = Path.exists

    def counting(self: Path, *, follow_symlinks: bool = True) -> bool:
        calls.append(self)
        return exists(self, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "exists", counting)

    assert opened.get_root("media_raw") == here.site / "ds" / "media_raw"
    assert opened.resolve_link_path(link) == here.site / "library"
    assert calls == []
