"""Building the `Dataset` a test runs against.

This is the helper 32 test modules each wrote for themselves, under the names
``_dataset``, ``_make_dataset``, ``_new_dataset``, ``_build_dataset`` and ``ds``.
They were not written because importing a shared one was hard -- 19 modules
already imported from the shared layer -- but because the shared layer had a
*media*-shaped dataset and a fixed two-sequence scenario, and nothing for "a
dataset over these roots", which is the shape they all needed.
"""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from mosaic.core.dataset import Dataset, new_dataset_manifest
from mosaic.core.helpers import make_entry_key
from mosaic.core.pipeline.tracks_index import read_tracks_index, write_tracks_row


def make_dataset(
    base: Path,
    *,
    name: str = "t",
    roots: Sequence[str] | None = None,
    save: bool = True,
    ensure_roots: bool = True,
    uuid: str | None = None,
) -> Dataset:
    """A saved `Dataset` rooted at *base*.

    Args:
        base: The directory the dataset lives in. Created if absent.
        name: The dataset's name in its manifest. Only matters where a test
            asserts on it or needs two datasets to differ.
        roots: The root keys to declare explicitly, or None for the default set
            from `new_dataset_manifest`. A *restricted* root set is load-bearing
            in several suites -- `resolve_media_root` answers differently for a
            dataset with no `media_raw` -- so it is named rather than inferred.
        save: Whether to write the manifest. Defaults True because an unsaved
            manifest makes `base_dir` resolve to the manifest *path* rather than
            its directory, one level too deep, which silently corrupts every
            root-relative `abs_path` the dataset then writes. The four call sites
            that genuinely test the unsaved state pass `save=False` and say why.
        ensure_roots: Whether to create the root directories. A test asserting
            that a root is *absent* passes False.
        uuid: The manifest's ``uuid``, or None for a freshly minted one. A test
            whose assertions depend on a hash of the ``uuid``, such as which split
            a frame is drawn into, names one.

    Returns:
        The dataset, ready to use.

    The two branches are not two spellings of one thing, and neither can borrow
    the other's steps. With *roots* unset, `new_dataset_manifest` has already
    written a manifest, so the dataset is *read* -- and reading is what fills in
    the default root set. With *roots* given there is nothing on disk yet, so
    reading would raise, and reading is also exactly what would discard the
    declaration: `load` replaces the manifest wholesale with the file's contents.
    """
    if roots is None:
        manifest = new_dataset_manifest(name=name, base_dir=base)
        dataset = Dataset(manifest_path=manifest).load(ensure_roots=ensure_roots)
    else:
        base.mkdir(parents=True, exist_ok=True)
        dataset = Dataset(
            manifest_path=base / "dataset.yaml",
            roots={key: str(base / key) for key in roots},
        )
        if ensure_roots:
            dataset.ensure_roots()
    if uuid is not None:
        dataset.manifest = dataset.manifest.model_copy(update={"uuid": uuid})
    if save:
        dataset.save()
    return dataset


def copy_dataset(ds: Dataset, destination: Path) -> Dataset:
    """A byte-for-byte copy of *ds* at *destination*, so two runs start from one state."""
    _ = shutil.copytree(ds.base_dir, destination)
    return Dataset(manifest_path=destination / ds.manifest_path.name).load()


def tree_bytes(root: Path) -> dict[str, bytes]:
    """The bytes of every file under *root* but the index, which holds timestamps."""
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix != ".lock" and path.name != "index.csv"
    }


def files_under(root: Path) -> dict[str, bytes | None]:
    """Every path under *root* by its relative name, with a file's bytes.

    A directory's own state is left out, since a writer that tries a file and
    removes it moves the modification time of the directory it tried it in.
    """
    return {
        path.relative_to(root).as_posix(): path.read_bytes() if path.is_file() else None
        for path in sorted(root.rglob("*"))
    }


def tracks_index_rows(ds: Dataset) -> list[tuple[str, ...]]:
    """The tracks index in file order, without the columns that record when."""
    index = read_tracks_index(ds).drop(columns=["started_at", "finished_at"])
    return [tuple(str(cell) for cell in row) for row in index.to_numpy().tolist()]


def add_tracks_row(
    ds: Dataset,
    variant: str,
    table: pd.DataFrame,
    *,
    group: str = "",
    sequence: str,
    camera: str,
) -> None:
    """Write *table* as the tracks of one entry in *variant*, recording *camera*."""
    out = ds.get_root("tracks") / variant / f"{make_entry_key(group, sequence)}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out)
    write_tracks_row(
        ds,
        run_id=variant,
        group=group,
        sequence=sequence,
        out_path=out,
        producer=variant.split(".")[0],
        std_format="mosaic_v1",
        n_rows=len(table),
        carries_tracklets=None,
        camera=camera,
    )
