"""Rows of the ``models/`` indexes, written without running the ops.

A trained model is registered the way a training op registers one, and a
prepared-data index is rewritten the way an older mosaic wrote it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Final

import pandas as pd

from mosaic.core.pipeline.models import (
    TRAINING_PROVENANCE_FILENAME,
    model_index_path,
    model_run_root,
)
from mosaic.tracking.ops.trained_models import TrainedModelIndexRow, trained_model_index
from tests.helpers.sleap import ModelSizes, write_sleap_model

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.tracking.common.detection_params import ImageSize

__all__ = [
    "PREDICTED_FRAMES_RUN_ID",
    "model_op_params",
    "register_sleap_model",
    "register_trained_model",
    "register_training_run",
    "rewrite_as_older_prepared_index",
    "training_record",
]

_NEWEST_PREPARED_COLUMNS: Final = (
    "held_out_sets",
    "n_held_out",
    "keypoint_schema",
    "track_by",
)
"""The columns that the newest rows of a prepared-data index added."""

PREDICTED_FRAMES_RUN_ID: Final = "uniform-0123456789"
"""The extraction run that a ``predict-frames`` run of :func:`model_op_params` reads."""


def register_trained_model(
    ds: Dataset,
    kind: str,
    run_id: str,
    weights: Path,
    *,
    directory: Path | None = None,
    data_path: Path | None = None,
    base_run_id: str = "",
) -> None:
    """Append a finished row for *run_id* to ``models/<kind>/index.csv``.

    The caller writes the artifact under ``models/<kind>/<run_id>/`` first.

    Args:
        ds: The dataset whose model index receives the row.
        kind: The training op kind that would have written it.
        run_id: The training run identifier.
        weights: The weights file.
        directory: The model directory holding *weights*, for a kind whose
            artifact is a directory. ``None`` registers the file itself.
        data_path: What the run trained on, or ``None`` for nothing recorded.
        base_run_id: The model that the run fine-tuned, or ``""`` for none.
    """
    artifact = directory if directory is not None else weights
    index = trained_model_index(model_index_path(ds, kind))
    index.ensure()
    index.append(
        [
            TrainedModelIndexRow(
                run_id=run_id,
                kind=kind,
                base_model="",
                base_run_id=base_run_id,
                best_model_path=ds.relative_to_root(weights),
                metrics_path="",
                n_epochs=1,
                status="finished",
                artifact_shape="file" if directory is None else "directory",
                artifact_path=ds.relative_to_root(artifact),
                model_type="",
                data_path="" if data_path is None else ds.relative_to_root(data_path),
                abs_path=Path(ds.relative_to_root(model_run_root(ds, kind, run_id))),
            )
        ]
    )
    index.mark_finished(run_id)


def register_sleap_model(
    ds: Dataset,
    run_id: str,
    weights: bytes = b"weights",
    *,
    head: str = "",
    data_path: Path | None = None,
    sizes: ModelSizes | None = None,
) -> Path:
    """Write and register one finished ``train-sleap`` model directory.

    Args:
        ds: The dataset whose model index receives the row.
        run_id: The training run identifier.
        weights: The checkpoint's bytes, whose digest is the model's identity.
        head: The head that the directory's training config selects, or ``""``
            for a directory with no training config.
        data_path: What the run trained on, or ``None`` for nothing recorded.
        sizes: The backbone stride, scale and crop size that the training config
            declares, or ``None`` for a config that declares none.

    Returns:
        The model directory, which holds ``best.ckpt``.
    """
    directory = write_sleap_model(
        model_run_root(ds, "train-sleap", run_id) / "model",
        weights,
        head=head,
        sizes=sizes,
    )
    register_trained_model(
        ds,
        "train-sleap",
        run_id,
        directory / "best.ckpt",
        directory=directory,
        data_path=data_path,
    )
    return directory


def training_record(imgsz: object) -> str:
    """The text of a ``training.json`` whose ``params.imgsz`` is *imgsz*.

    Args:
        imgsz: Any JSON value, so a test can record a size no training writes.
    """
    return json.dumps({"params": {"imgsz": imgsz}})


def register_training_run(
    ds: Dataset,
    kind: str,
    run_id: str,
    *,
    record: str | None,
) -> Path:
    """Write and register one finished training run of *kind*.

    The run's ``best.pt`` holds a few bytes.

    Args:
        ds: The dataset whose model index receives the row.
        kind: The training op kind that would have written it.
        run_id: The training run identifier.
        record: The text of the run's ``training.json``, or ``None`` for a run
            without the file.

    Returns:
        The run root.
    """
    run_root = model_run_root(ds, kind, run_id)
    run_root.mkdir(parents=True, exist_ok=True)
    if record is not None:
        _ = (run_root / TRAINING_PROVENANCE_FILENAME).write_text(
            record, encoding="utf-8"
        )
    best = run_root / "best.pt"
    _ = best.write_bytes(b"weights")
    register_trained_model(ds, kind, run_id, best)
    return run_root


def model_op_params(
    op_kind: str, model: str, *, imgsz: ImageSize | None
) -> dict[str, object]:
    """The params of *op_kind* over the model *model*, with nothing else stated.

    Args:
        op_kind: ``ultralytics``, ``predict-frames`` or an inference op.
        model: A training run id or a weights path.
        imgsz: The stated ``imgsz``, or ``None`` to leave the field out.

    Returns:
        The params as a mapping, for ``model_validate`` or a recipe step.
    """
    params: dict[str, object]
    if op_kind == "ultralytics":
        params = {"model_path": model}
    elif op_kind == "predict-frames":
        params = {"model": [model], "frames_run_id": PREDICTED_FRAMES_RUN_ID}
    else:
        params = {"model": model}
    if imgsz is not None:
        params["imgsz"] = imgsz
    return params


def rewrite_as_older_prepared_index(ds: Dataset) -> None:
    """Drop the newest columns from the ``prepare-training-data`` index of *ds*.

    Its rows then read as rows written before those columns.
    """
    path = model_index_path(ds, "prepare-training-data")
    written = pd.read_csv(path, dtype=str, keep_default_na=False)
    written.drop(columns=list(_NEWEST_PREPARED_COLUMNS)).to_csv(path, index=False)
