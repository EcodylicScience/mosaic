"""The run ids that existing predictions at 640 pixels carry.

A change of an op version, of a payload or of the size that an unset ``imgsz``
reads fails here instead of renaming runs that already exist.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest

from mosaic.core.pipeline.ops import OPS, OpIdentity
from mosaic.tracking import register_ops
from tests.helpers import make_dataset, register_training_run, training_record

register_ops()

FRAMES_RUN_ID: Final = "uniform-0123456789"
POSE_RUN_ID: Final = "train-pose.0.2-abcdef0123"
POINTS_RUN_ID: Final = "train-points.0.2-abcdef0123"
SLEAP_RUN_ID: Final = "train-sleap.0.3-abcdef0123"
LITPOSE_RUN_ID: Final = "train-litpose.0.1-abcdef0123"
LOCALIZER_RUN_ID: Final = "train-localizer.0.1-abcdef0123"


def _plan(
    root: Path,
    op_kind: str,
    model_kind: str,
    model_run_id: str,
    *,
    trained_at: int,
    stated: int | None,
) -> OpIdentity:
    """Plan *op_kind* over a registered model trained at *trained_at*.

    *stated* is the ``imgsz`` of the params, or ``None`` to leave it unset.
    """
    ds = make_dataset(root)
    _ = register_training_run(
        ds, model_kind, model_run_id, record=training_record(trained_at)
    )
    params: dict[str, object]
    if op_kind == "ultralytics":
        params = {"model_path": model_run_id}
    elif op_kind == "predict-frames":
        params = {"model": [model_run_id], "frames_run_id": FRAMES_RUN_ID}
    else:
        params = {"model": model_run_id}
    if stated is not None:
        params["imgsz"] = stated
    op = OPS[op_kind]
    return op().plan_identity(
        ds, op.Params.model_validate(params), ds.resolve_scope(None)
    )


@dataclass(frozen=True)
class Pinned:
    """An op over a model, and the ids that its run has when the model reads 640."""

    op_kind: str
    model_kind: str
    model_run_id: str
    run_id: str
    tracks_variant: str


PINNED: Final = [
    Pinned(
        "ultralytics",
        "train-pose",
        POSE_RUN_ID,
        "ultralytics.8.4-209cd144dd",
        "ultralytics.8.4-209cd144dd",
    ),
    Pinned(
        "infer-pose",
        "train-pose",
        POSE_RUN_ID,
        "infer-pose.0.5-a400d2cbd2",
        "infer-pose.0.5-a400d2cbd2",
    ),
    Pinned(
        "infer-points",
        "train-points",
        POINTS_RUN_ID,
        "infer-points.0.5-bcd574fae6",
        "infer-points.0.5-bcd574fae6",
    ),
    Pinned(
        "predict-frames", "train-pose", POSE_RUN_ID, "predict-frames.0.1-037c982812", ""
    ),
    Pinned(
        "predict-frames",
        "train-points",
        POINTS_RUN_ID,
        "predict-frames.0.1-0be21cef9c",
        "",
    ),
]
"""Both tests of a size at 640 read this table. ``predict-frames`` has no variant."""

PINNED_IDS: Final = [f"{case.op_kind}-{case.model_kind}" for case in PINNED]

NO_SIZE_READ: Final = {
    SLEAP_RUN_ID: "predict-frames.0.1-ed32be03a0",
    LITPOSE_RUN_ID: "predict-frames.0.1-031d1a583a",
}
"""The ``predict-frames`` run id over a model that reads no size, by its run id."""

LOCALIZER_RUN_IDS: Final = {
    None: "infer-localizer.0.4-03b6fb19bd",
    320: "infer-localizer.0.4-9d92f8fdf3",
}
"""The ``infer-localizer`` run id, by stated size."""


@pytest.mark.parametrize("case", PINNED, ids=PINNED_IDS)
def test_an_unset_size_keeps_the_id_of_a_model_trained_at_640(
    tmp_path: Path, case: Pinned
) -> None:
    identity = _plan(
        tmp_path,
        case.op_kind,
        case.model_kind,
        case.model_run_id,
        trained_at=640,
        stated=None,
    )

    assert identity.run_id == case.run_id
    assert identity.tracks_variant == case.tracks_variant


@pytest.mark.parametrize("case", PINNED, ids=PINNED_IDS)
def test_a_recorded_640_names_the_old_run_of_a_model_trained_at_320(
    tmp_path: Path, case: Pinned
) -> None:
    identity = _plan(
        tmp_path,
        case.op_kind,
        case.model_kind,
        case.model_run_id,
        trained_at=320,
        stated=640,
    )

    assert identity.run_id == case.run_id
    assert identity.tracks_variant == case.tracks_variant


@pytest.mark.parametrize("stated", [None, 640])
@pytest.mark.parametrize(
    ("model_kind", "model_run_id"),
    [("train-sleap", SLEAP_RUN_ID), ("train-litpose", LITPOSE_RUN_ID)],
)
def test_a_model_that_reads_no_size_keeps_its_prediction_id(
    tmp_path: Path, model_kind: str, model_run_id: str, stated: int | None
) -> None:
    identity = _plan(
        tmp_path,
        "predict-frames",
        model_kind,
        model_run_id,
        trained_at=640,
        stated=stated,
    )

    assert identity.run_id == NO_SIZE_READ[model_run_id]


@pytest.mark.parametrize("stated", [None, 320])
def test_the_localizer_keeps_its_ids(tmp_path: Path, stated: int | None) -> None:
    identity = _plan(
        tmp_path,
        "infer-localizer",
        "train-localizer",
        LOCALIZER_RUN_ID,
        trained_at=640,
        stated=stated,
    )

    assert identity.run_id == LOCALIZER_RUN_IDS[stated]
