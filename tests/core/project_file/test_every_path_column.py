"""Every path column of every index, over every way a file can lie behind a link."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.dataset_indexes import ROOT_SHAPES
from mosaic.core.pipeline.rows_file import index_frame_from_bytes
from mosaic.core.pipeline.tracking_roots import TRACKING_ROOTS
from mosaic.core.project_file import plan_export
from mosaic.core.project_file.path_table import (
    INDEX_PATHS,
    PathField,
    anchor_directory,
)
from tests.helpers import make_dataset

# The folder of each index below its root. An index of a tracker root lies under
# ``_tracking``, which no export copies, so none of them is here.
_FOLDERS: Final[Mapping[str, str]] = {
    root: {"per_subdir": "kind"}.get(shape, "")
    for root, shape in ROOT_SHAPES
    if shape != "label_series"
}


def _index_path(ds: Dataset, root: str) -> Path:
    if root == "preprocess":
        return ds.get_root("media") / "preprocess" / "index.csv"
    return ds.get_root(root) / _FOLDERS[root] / "index.csv"


def _file(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(path.name)
    return path


def _replace_tracking(ds: Dataset, target: Path) -> None:
    shutil.rmtree(ds.base_dir / "_tracking")
    (ds.base_dir / "_tracking").symlink_to(target)


# Each layout makes one existing file and returns how a cell names it, from the
# folder that a relative cell of the column is read against.


def _through_tracking(ds: Dataset, outside: Path, anchor: Path) -> str:
    """Outside the dataset, reached only through a ``_tracking`` that is a link."""
    _replace_tracking(ds, outside)
    return str(_file(outside / "store" / "x.dat"))


def _spelled_in_tracking(ds: Dataset, outside: Path, anchor: Path) -> str:
    return str(_file(ds.base_dir / "_tracking" / "store" / "x.dat"))


def _relative_into_tracking(ds: Dataset, outside: Path, anchor: Path) -> str:
    held = _file(ds.base_dir / "_tracking" / "store" / "x.dat")
    return os.path.relpath(held, anchor)


def _derived_into_tracking(ds: Dataset, outside: Path, anchor: Path) -> str:
    """A derived folder that is a link into ``_tracking``, and a cell past it."""
    held = _file(ds.base_dir / "_tracking" / "store" / "x.dat")
    (ds.base_dir / "features" / "derived").symlink_to(held.parent)
    return os.path.relpath(held, anchor)


def _file_link(ds: Dataset, outside: Path, anchor: Path) -> str:
    held = _file(outside / "x.dat")
    (ds.base_dir / "features" / "l.dat").symlink_to(held)
    return str(held)


def _folder_link(ds: Dataset, outside: Path, anchor: Path) -> str:
    held = _file(outside / "dir" / "x.dat")
    (ds.base_dir / "features" / "l").symlink_to(held.parent)
    return str(held)


def _nested_link(ds: Dataset, outside: Path, anchor: Path) -> str:
    held = _file(outside / "b" / "x.dat")
    (outside / "a").mkdir()
    (outside / "a" / "m").symlink_to(held.parent)
    (ds.base_dir / "features" / "l").symlink_to(outside / "a")
    return str(held)


def _overlapping_links(ds: Dataset, outside: Path, anchor: Path) -> str:
    held = _file(outside / "sub" / "x.dat")
    _replace_tracking(ds, outside)
    (ds.base_dir / "features" / "all").symlink_to(outside)
    (ds.base_dir / "features" / "one").symlink_to(held.parent)
    return str(held)


def _outside(ds: Dataset, outside: Path, anchor: Path) -> str:
    """A file outside the dataset, which no link leads to."""
    return str(_file(outside / "store" / "x.dat"))


def _relative_outside(ds: Dataset, outside: Path, anchor: Path) -> str:
    held = _file(outside / "store" / "x.dat")
    return os.path.relpath(held, anchor)


type Layout = Callable[[Dataset, Path, Path], str]

_LAYOUTS: Final[tuple[Layout, ...]] = (
    _through_tracking,
    _spelled_in_tracking,
    _relative_into_tracking,
    _derived_into_tracking,
    _file_link,
    _folder_link,
    _nested_link,
    _overlapping_links,
    _outside,
    _relative_outside,
)

_CASES: Final = [
    pytest.param(root, column, layout, id=f"{root}-{column.name}{layout.__name__}")
    for root, columns in INDEX_PATHS.items()
    if root not in TRACKING_ROOTS
    for column in columns
    for layout in _LAYOUTS
]


@pytest.mark.parametrize(("root", "column", "layout"), _CASES)
def test_an_existing_file_is_copied_listed_or_refused(
    root: str, column: PathField, layout: Layout, tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    index = _index_path(ds, root)
    anchor = anchor_directory(ds, column.anchor, index)
    cell = layout(ds, tmp_path / "outside", anchor)
    text = cell
    if column.form == "clock_source":
        text = json.dumps({"media": [{"abs_path": cell}]})
    row = dict.fromkeys(column.index_columns, "") | {column.name: text}
    index.parent.mkdir(parents=True, exist_ok=True)
    _ = index.write_text(pd.DataFrame([row]).to_csv(index=False))

    plan = plan_export(ds)

    refused = any(cell in refusal.paths for refusal in plan.refusals)
    listed = any(kept.path == cell for kept in plan.report.kept_paths)
    if refused or listed:
        return
    name = "dataset/" + index.relative_to(ds.base_dir).as_posix()
    [member] = [m for m in plan.members if m.name == name]
    content = index.read_bytes() if member.content is None else member.content
    new = str(index_frame_from_bytes(content)[column.name][0])
    if column.form == "clock_source":
        document: dict[str, list[dict[str, str]]] = json.loads(new)
        new = document["media"][0]["abs_path"]
    named = Path(os.path.normpath(anchor / new)).relative_to(ds.base_dir)
    names = {m.name for m in plan.members}
    assert f"dataset/{named.as_posix()}" in names, new
