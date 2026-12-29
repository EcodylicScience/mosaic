"""Runs and variants moved onto a wrong id under an old scheme.

A reconcile of the dataset moves each back to the id that its record mints.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from mosaic.core.pipeline.identity_scheme import write_identity_scheme
from mosaic.core.pipeline.index import feature_index, feature_index_path
from mosaic.core.pipeline.index_csv import IndexCSV
from mosaic.core.pipeline.labels_identity import (
    label_convert_variant_payload,
    label_converter_op,
    labels_run_id,
    write_labels_variant,
)
from mosaic.core.pipeline.labels_index import labels_index, labels_index_path
from mosaic.core.pipeline.reconcile_variants import TracksReconciler, relocated_cell
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.tracks_identity import (
    convert_variant_payload,
    tracks_run_id,
    write_tracks_variant,
)
from mosaic.core.pipeline.tracks_index import (
    TracksIndexRow,
    tracks_index,
    tracks_index_path,
)
from mosaic.runlog import append_to_ended_log, read_run, run_log_dir
from tests.helpers.labels import add_labels
from tests.helpers.tracks import add_tracks_variant

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

__all__ = [
    "SHIFTED_KINDS",
    "ShiftedRun",
    "add_converted_variant",
    "remap_fails_once",
    "shift_feature_run",
    "shift_label_variant",
    "shift_tracks_variant",
    "shifted_feature_run",
    "shifted_label_variant",
    "shifted_tracks_variant",
]

_OP = "convert-trex_npz"
_VERSION = "0.1"
_PARAMS: dict[str, object] = {"threshold": 1}
_LABEL_KIND = "behavior"


@dataclass(frozen=True, slots=True)
class ShiftedRun:
    """A run or variant that sits at *old_id* and moves to *new_id*.

    Attributes:
        kind: ``features``, ``tracks`` or ``labels``.
        storage: The feature storage name, the label kind, or ``""`` for tracks.
        old_id: The wrong id it sits at.
        new_id: The id that its record mints.
        old_root: Its directory under *old_id*.
    """

    kind: str
    storage: str
    old_id: str
    new_id: str
    old_root: Path


def _flipped(run_id: str) -> str:
    prefix, digest = run_id.rsplit("-", 1)
    return f"{prefix}-{('1' if digest[-1] == '0' else '0')}{digest[1:]}"


def add_converted_variant(ds: Dataset) -> str:
    """Add a tracks variant of ``seq_a`` and ``seq_b`` with its params record."""
    run_id = tracks_run_id(_OP, _VERSION, convert_variant_payload(_PARAMS))
    add_tracks_variant(ds, run_id, "seq_a", "seq_b")
    _ = write_tracks_variant(ds.get_root("tracks"), run_id, _OP, _VERSION, _PARAMS)
    return run_id


def _log_under(ds: Dataset, run_id: str, old_id: str) -> None:
    """Give each run log that names *run_id* the id *old_id*, as if it ran under it."""
    for path in sorted(run_log_dir(ds.base_dir).glob("*.jsonl")):
        snapshot = read_run(path.parent, path.stem)
        if snapshot is not None and snapshot["run_id"] == run_id:
            append_to_ended_log(path, {"ev": "run_id", "run_id": old_id})


def shift_tracks_variant(ds: Dataset, new_id: str) -> ShiftedRun:
    """Move the tracks variant *new_id* and its logs onto a wrong id."""
    old_id = _flipped(new_id)
    root = ds.get_root("tracks")
    _ = shutil.move(str(root / new_id), str(root / old_id))
    _ = tracks_index(tracks_index_path(ds)).remap_run_id(
        new_id,
        old_id,
        path_rewrite=lambda stored: relocated_cell(
            ds, stored, root / new_id, root / old_id
        ),
        path_columns=TracksReconciler.path_columns,
    )
    _set_scheme(root / old_id, "1")
    _log_under(ds, new_id, old_id)
    return ShiftedRun("tracks", "", old_id, new_id, root / old_id)


def shifted_tracks_variant(ds: Dataset) -> ShiftedRun:
    """Add a tracks variant and move it onto a wrong id under an old scheme."""
    return shift_tracks_variant(ds, add_converted_variant(ds))


def shift_label_variant(ds: Dataset, new_id: str, label_kind: str) -> ShiftedRun:
    """Move the label variant *new_id* and its logs onto a wrong id."""
    old_id = _flipped(new_id)
    kind_root = ds.get_root("labels") / label_kind
    _ = shutil.move(str(kind_root / new_id), str(kind_root / old_id))
    _ = labels_index(labels_index_path(ds, label_kind)).remap_run_id(
        new_id,
        old_id,
        path_rewrite=lambda stored: relocated_cell(
            ds, stored, kind_root / new_id, kind_root / old_id
        ),
    )
    _set_scheme(kind_root / old_id, "0")
    _log_under(ds, new_id, old_id)
    return ShiftedRun("labels", label_kind, old_id, new_id, kind_root / old_id)


def shifted_label_variant(ds: Dataset) -> ShiftedRun:
    """Add a label variant and move it onto a wrong id under an old scheme."""
    op = label_converter_op("calms21_npy")
    new_id = labels_run_id(op, _VERSION, label_convert_variant_payload(_LABEL_KIND, {}))
    kind_root = ds.get_root("labels") / _LABEL_KIND
    _ = add_labels(ds, "", "seq_a", [(0, 0, 1, 0)], run_id=new_id)
    _ = write_labels_variant(kind_root, new_id, op, _VERSION, _LABEL_KIND, {})
    return shift_label_variant(ds, new_id, _LABEL_KIND)


def shift_feature_run(ds: Dataset, storage: str, new_id: str) -> ShiftedRun:
    """Move the feature run *new_id* of *storage* and its logs onto a wrong id."""
    old_id = _flipped(new_id)
    new_root = ds.get_root("features") / storage / new_id
    old_root = ds.get_root("features") / storage / old_id
    _ = shutil.move(str(new_root), str(old_root))
    _ = feature_index(feature_index_path(ds, storage)).remap_run_id(
        new_id,
        old_id,
        path_rewrite=lambda stored: ds.relative_to_root(old_root / Path(stored).name),
    )
    write_identity_scheme(old_root, "4")
    _log_under(ds, new_id, old_id)
    return ShiftedRun("features", storage, old_id, new_id, old_root)


def shifted_feature_run(ds: Dataset) -> ShiftedRun:
    """Run speed-angvel over a new variant and move the run onto a wrong id."""
    from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel

    _ = add_converted_variant(ds)
    new_id = run_feature(ds, SpeedAngvel()).run_id
    assert new_id is not None
    (storage,) = [path.name for path in ds.get_root("features").iterdir()]
    return shift_feature_run(ds, storage, new_id)


def _set_scheme(variant_root: Path, scheme: str) -> None:
    sidecar = variant_root / "params.json"
    document = json.loads(sidecar.read_text())
    document["identity_scheme"] = scheme
    _ = sidecar.write_text(json.dumps(document))


SHIFTED_KINDS: dict[str, Callable[[Dataset], ShiftedRun]] = {
    "features": shifted_feature_run,
    "tracks": shifted_tracks_variant,
    "labels": shifted_label_variant,
}
"""The builder of a shifted run of each kind."""


def remap_fails_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the first ``IndexCSV.remap_run_id`` raise, and the later ones run."""
    original: Callable[..., int] = IndexCSV[TracksIndexRow].remap_run_id
    calls: list[None] = []

    def stand_in(index: object, *args: object, **kwargs: object) -> int:
        calls.append(None)
        if len(calls) == 1:
            raise OSError(28, "No space left on device")
        return original(index, *args, **kwargs)

    monkeypatch.setattr(IndexCSV, "remap_run_id", stand_in)
