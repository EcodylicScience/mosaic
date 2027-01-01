"""Filesystem path helpers for trained-model artifact storage.

These resolve locations under the Dataset ``models/`` root — a model's run
directory (``models/<name>/<run_id>/``) and its ``index.csv``. They are shared,
domain-agnostic path helpers, currently used by the tracking model-training ops
(:mod:`mosaic.tracking.ops.train`) to lay out trained pose / point / localizer
models and their run index.

The module also owns the rule for whether a run under ``models/<kind>/``
finished and left its artifact (:func:`finished_artifact`), which the training
and preparation ops and both inventories ask.

Note:
    The legacy ``train_model`` scaffold and its behavior-model index
    (``ModelIndexRow`` / ``model_index``, plus ``load_model_config`` /
    ``write_model_config``) that previously lived here were removed. Behavior
    model training now runs as a *global* fit-then-apply feature via
    :func:`mosaic.core.pipeline.run.run_feature` (which persists artifacts under
    the ``features/`` root and is covered by the Job Contract).
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Final

from mosaic.core.json_value import JsonValue

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset, LinkedDataset


PREPARED_DATA_KINDS: Final[frozenset[str]] = frozenset(
    {"convert-points", "prepare-embedding-data", "prepare-training-data"}
)
"""The ``models/<kind>/`` directories that hold training *data*, not a model.

A prepared dataset lives under ``models/`` because that root is what a trainer
reads and writes. It carries no weights, so anything that judges a directory
there as a trained model has to be told which ones are not. Named here, once,
because the two readers that need it -- the trained-model inventory and the
prepared-dataset one -- would otherwise each keep a list that drifts.
"""


DATA_YAML_KINDS: Final[frozenset[str]] = frozenset(
    {"convert-points", "prepare-training-data"}
)
"""The :data:`PREPARED_DATA_KINDS` whose op writes ``models/<kind>/<run_id>/data.yaml``."""


YOLO_SPLIT_KEYS: Final = ("train", "val", "test")
"""The keys of a YOLO / POLO ``data.yaml`` that name its splits."""


def yolo_dataset_root(folder: Path, path: object) -> Path:
    """The folder that the splits of a ``data.yaml`` are relative to.

    Args:
        folder: The folder of the ``data.yaml``.
        path: The value of its ``path`` key. A string names the root, which is
            joined to *folder* when it is relative. Without one the root is *folder*.
    """
    if not isinstance(path, str):
        return folder
    return Path(path) if Path(path).is_absolute() else folder / path


def yolo_split_roots(declared: JsonValue, base: Path) -> list[Path]:
    """Resolve one split declaration to the roots it names.

    A split is a string or a list of strings, each joined to *base* and resolved,
    as ``check_det_dataset`` of Ultralytics 8.4.121 does. A string naming nothing
    that starts with ``../`` is tried again without that prefix.
    """
    if isinstance(declared, str):
        root = (base / declared).resolve()
        if not root.exists() and declared.startswith("../"):
            root = (base / declared[3:]).resolve()
        return [root]
    if isinstance(declared, list):
        return [(base / item).resolve() for item in declared if isinstance(item, str)]
    return []


def yolo_list_entries(
    listing: Path, lines: Iterable[str]
) -> Iterator[tuple[str, Path]]:
    """The lines of a ``.txt`` split list, each with the image path it names.

    Mirrors ``get_img_files`` of Ultralytics 8.4.121: a line starting with ``./``
    is placed under the folder of the list, any other is used as written.

    Args:
        listing: The list file.
        lines: Its lines, without their line breaks.

    Yields:
        ``(line, path)`` of each line.
    """
    parent = f"{listing.parent}{os.sep}"
    for line in lines:
        spelled = line.replace("./", parent, 1) if line.startswith("./") else line
        yield line, Path(spelled)


def holds_trained_models(kind: str) -> bool:
    """Whether ``models/<kind>/`` contains trained models rather than prepared data.

    Every kind but :data:`PREPARED_DATA_KINDS`, including one that no op
    registers, such as ``train-identity``, which contains TREx identity weights. The
    trained-model inventory lists these kinds, and deleting a model accepts
    exactly them, so the two agree on what a model is.
    """
    return kind not in PREPARED_DATA_KINDS


MODEL_INDEX_PATH_COLUMNS: Final[tuple[str, ...]] = (
    "best_model_path",
    "metrics_path",
    "artifact_path",
    "data_yaml",
    "data_path",
)
"""The columns of a ``models/<kind>/index.csv`` that hold a path, beside ``abs_path``.

The trained-model and the prepared-data rows share the index layout, and each
declares some of these columns. The portability passes rewrite them, and a copy
of a model's run root stores them for its destination.
"""


PREPARED_ARTIFACT_COLUMNS: Final = ("artifact_path", "data_yaml")
"""Where a prepared-data row names what a trainer is handed, newest first.

``convert-points`` records ``data_yaml``. ``prepare-training-data`` records
``artifact_path``, because its artifact is a ``data.yaml``, a ``.slp`` file or a
Lightning Pose project depending on the target. ``prepare-embedding-data``
records ``artifact_path``, its ``labels`` directory of shards.
"""


SPLIT_RECORD_FILENAME: Final = "split.csv"
"""The file in a ``prepare-training-data`` run root that records each frame's split.

A preparation writes it, and the seen frames of a model trained on the
preparation are read from it.
"""


TRAINING_PROVENANCE_FILENAME: Final = "training.json"
"""The readable record a training run leaves in its own run root.

Its own name, not the one a feature run's parameter document carries: that
name belongs to one schema with one reader, and a third document sharing it
would be a third thing to tell apart by where it was found.
"""


TRAINED_ARTIFACT_COLUMNS: Final = ("artifact_path", "best_model_path")
"""Where a trained-model row names its weights, newest first.

``artifact_path`` is what the Ultralytics-free trainers record, and
``best_model_path`` is the Ultralytics weights file.
"""


def first_stored_cell(row: Mapping[str, str], columns: Sequence[str]) -> str:
    """The first non-empty cell of *row* among *columns*, or ``""``."""
    for column in columns:
        stored = row.get(column, "").strip()
        if stored:
            return stored
    return ""


def prepared_artifact_cell(row: Mapping[str, str]) -> str:
    """The stored path of what a trainer is handed, from one prepared-data row."""
    return first_stored_cell(row, PREPARED_ARTIFACT_COLUMNS)


def finished_artifact(
    ds: Dataset, row: Mapping[str, str], columns: Sequence[str]
) -> Path | None:
    """The artifact a finished row names, when it is still on disk.

    The one rule for whether a run under ``models/<kind>/`` finished and what it
    wrote is still there. Both halves are required. The row is the only thing on
    disk that means the writer returned, because a writer that produces its
    artifact progressively leaves a plausible one behind when it is killed. The
    artifact check catches the row outliving what it points at, a swept run root
    or a hand-deleted directory, in which case the honest answer is to run again.
    A false negative costs a recompute, and a false positive hands a caller the
    wrong data or model.

    Args:
        ds: The dataset that holds the run, which the stored path is relative to.
        row: The run's index row, as strings.
        columns: The artifact cells to read, the first non-empty one winning:
            :data:`TRAINED_ARTIFACT_COLUMNS` for a model and
            :data:`PREPARED_ARTIFACT_COLUMNS` for prepared data.

    Returns:
        The resolved artifact path, or ``None`` when the row's status is not
        ``finished``, it names no artifact, or the artifact is gone.
    """
    if row.get("status", "").strip() != "finished":
        return None
    stored = first_stored_cell(row, columns)
    if not stored:
        return None
    artifact = Path(ds.resolve_path(stored))
    return artifact if artifact.exists() else None


def finished_run_artifact(
    ds: Dataset, kind: str, run_id: str, columns: Sequence[str]
) -> Path | None:
    """:func:`finished_artifact` for the last row of *run_id* in ``models/<kind>/``.

    ``None`` as well when the dataset has no index of that kind, the index names
    no such run, or it cannot be read: an unreadable index is not evidence of
    anything, so the answer is to run again.
    """
    try:
        row = model_index_row(ds, kind, run_id)
    except (OSError, ValueError, KeyError):
        return None
    if row is None:
        return None
    return finished_artifact(ds, row, columns)


def model_run_root(ds: Dataset, model_name: str, run_id: str) -> Path:
    """Return the run directory for a trained model (``models/<name>/<run_id>/``)."""
    return ds.get_root("models") / model_name / run_id


def model_index_path(ds: Dataset, model_name: str) -> Path:
    """Return the index CSV path for a model (``models/<name>/index.csv``)."""
    return ds.get_root("models") / model_name / "index.csv"


def model_index_row(ds: Dataset, model_name: str, run_id: str) -> dict[str, str] | None:
    """The last row of *run_id* in this dataset's own index of *model_name*, as strings.

    ``None`` when the dataset has no index of that kind, the index has no
    ``run_id`` column, or no row names the run. The index is read through the
    process's verified view, so the row is never older than a generation that
    this process verified.
    """
    from mosaic.core.pipeline.index_commit import read_index_frame
    from mosaic.core.pipeline.index_csv import index_records
    from mosaic.core.pipeline.verified_view import index_present

    index_path = model_index_path(ds, model_name)
    if not index_present(index_path):
        return None
    frame = read_index_frame(index_path)
    if "run_id" not in frame.columns:
        return None
    matching = [r for r in index_records(frame) if r.get("run_id", "") == run_id]
    return matching[-1] if matching else None


def model_index_row_holder(
    ds: Dataset, model_name: str, run_id: str
) -> tuple[LinkedDataset, dict[str, str]] | None:
    """The first dataset of the models lookup order whose index registers *run_id*.

    Looks in this dataset, then in each linked dataset that provides models, and
    returns that dataset with the last row of the run. ``None`` when no index
    registers it. The row's paths are relative to the dataset that wrote it.
    """
    for linked in ds.lookup_order("models"):
        found = model_index_row(linked.dataset, model_name, run_id)
        if found is not None:
            return linked, found
    return None
