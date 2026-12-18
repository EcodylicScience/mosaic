"""A plan over a model whose image size is ``"auto"``.

A step over a model without a training record is planned at 640. A step over a
training run that no index registers yet has no run id until the model exists,
unless its size is stated. ``predict-frames`` refuses a weights path before it
reads a size, so its cases name a registered run alone.

A step over the model of a training step in its recipe is planned at the size
that the training step states.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Final

import pytest

from mosaic.core.annotations.pose_annotations import PoseFrame
from mosaic.core.annotations.projection import write_keypoint_set_revision
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.graph import (
    PipelineRun,
    PlannedStep,
    Recipe,
    RecipeInvalid,
    StepBuildError,
    check_recipe,
    plan_pipeline,
    run_pipeline,
)
from mosaic.core.pipeline.graph.plan import IdentityUnresolved
from mosaic.core.pipeline.ops import OPS, run_op
from mosaic.tracking import register_ops
from tests.helpers import (
    PREDICTED_FRAMES_RUN_ID,
    FakeTrainer,
    copy_of,
    install_fake_point_inference,
    install_fake_pose_inference,
    install_fake_ultralytics,
    make_dataset,
    model_op_params,
    pose_frame,
    pose_object,
    pose_set,
    register_training_run,
    stub_media_dataset,
    write_data_yaml,
    write_media_index,
)

if TYPE_CHECKING:
    from mosaic.tracking.common.detection_params import ImageSize

register_ops()

STEP: Final = "predict"

POSE_RUN_ID: Final = "train-pose.0.2-abcdef0123"
POINTS_RUN_ID: Final = "train-points.0.2-abcdef0123"

OPS_OVER_MODELS: Final = [
    ("ultralytics", "train-pose", POSE_RUN_ID),
    ("infer-pose", "train-pose", POSE_RUN_ID),
    ("infer-points", "train-points", POINTS_RUN_ID),
    ("predict-frames", "train-pose", POSE_RUN_ID),
]
"""Each op that reads its model's size, with the kind and run id of a model it runs."""

OP_IDS: Final = [op_kind for op_kind, _, _ in OPS_OVER_MODELS]


def _planned(
    ds: Dataset, op_kind: str, model: str, *, stated: ImageSize
) -> PlannedStep:
    """Plan one step of *op_kind* over *model*, with ``imgsz`` *stated*."""
    recipe = Recipe.model_validate(
        {
            "steps": [
                {
                    "id": STEP,
                    "type": "op",
                    "kind": op_kind,
                    "params": model_op_params(op_kind, model, imgsz=stated),
                }
            ]
        }
    )
    return plan_pipeline(ds, recipe).step(STEP)


def _weights_path(ds: Dataset, _model_kind: str, _model_run_id: str) -> str:
    """Write weights outside a training run, and return their path."""
    path = ds.base_dir / "weights.pt"
    _ = path.write_bytes(b"weights")
    return str(path)


def _registered_run(ds: Dataset, model_kind: str, model_run_id: str) -> str:
    """Register a run without a training record."""
    _ = register_training_run(ds, model_kind, model_run_id, record=None)
    return model_run_id


CASES_WITHOUT_A_RECORD: Final = [
    pytest.param(op_kind, model_kind, model_run_id, model, id=f"{op_kind}-{model_name}")
    for op_kind, model_kind, model_run_id in OPS_OVER_MODELS
    for model_name, model in (("path", _weights_path), ("run", _registered_run))
    if not (op_kind == "predict-frames" and model is _weights_path)
]
"""Each op over a weights path and a registered run without a training record.

``predict-frames`` takes the registered run alone.
"""


@pytest.mark.parametrize(
    ("op_kind", "model_kind", "model_run_id", "model_without_a_record"),
    CASES_WITHOUT_A_RECORD,
)
def test_a_model_without_a_training_record_is_planned_at_640(
    tmp_path: Path,
    op_kind: str,
    model_kind: str,
    model_run_id: str,
    model_without_a_record: Callable[[Dataset, str, str], str],
) -> None:
    ds = make_dataset(tmp_path)
    model = model_without_a_record(ds, model_kind, model_run_id)

    auto = _planned(ds, op_kind, model, stated="auto").run_id

    assert auto is not None
    assert auto == _planned(ds, op_kind, model, stated=640).run_id


@pytest.mark.parametrize(
    ("op_kind", "model_kind", "model_run_id"), OPS_OVER_MODELS, ids=OP_IDS
)
def test_a_step_over_an_unregistered_training_is_unresolved(
    tmp_path: Path, op_kind: str, model_kind: str, model_run_id: str
) -> None:
    ds = make_dataset(tmp_path)

    auto = _planned(ds, op_kind, model_run_id, stated="auto")
    stated = _planned(ds, op_kind, model_run_id, stated=640)

    assert auto.run_id is None
    assert isinstance(auto.reason, IdentityUnresolved)
    assert "imgsz" in auto.reason.because
    assert stated.run_id is not None


TRAINING: Final = "train"

TRAINING_REFERENCE: Final = {"step": TRAINING}
"""The model of the training step, as a step of the recipe names it."""

PREPARATION: Final = "prepare"

SET_KEY: Final = "mice"

PREPARATION_PARAMS: Final = {"sets": [{"set_key": SET_KEY}], "split_by": "frame"}
"""A preparation of the set that :func:`_save_pose_set` writes.

Two recordings are too few to draw whole ones into both splits.
"""


def _recipe(*steps: dict[str, object]) -> Recipe:
    """A recipe of *steps*, in order."""
    return Recipe.model_validate({"steps": list(steps)})


def _training(kind: str, data: object, *, imgsz: int | None) -> dict[str, object]:
    """A training step of *kind* on *data*, with ``imgsz`` *imgsz* or unset."""
    params: dict[str, object] = {"data": data, "epochs": 2, "device": "cpu"}
    if imgsz is not None:
        params["imgsz"] = imgsz
    return {"id": TRAINING, "type": "op", "kind": kind, "params": params}


def _prediction(op_kind: str, stated: Mapping[str, object]) -> dict[str, object]:
    """A step of *op_kind* over the training step's model, with the params *stated*."""
    declared = OPS[op_kind].model_reference
    assert declared is not None
    params = {
        **model_op_params(op_kind, "", imgsz=None),
        declared.field: TRAINING_REFERENCE,
        **stated,
    }
    return {"id": STEP, "type": "op", "kind": op_kind, "params": params}


def _planned_over_training(
    root: Path,
    op_kind: str,
    training_kind: str,
    *,
    trained: int | None,
    stated: Mapping[str, object],
) -> PlannedStep:
    """Plan *op_kind* over a *training_kind* step of its recipe.

    *trained* is the ``imgsz`` of the training step, ``None`` to leave it unset,
    and *stated* the params that the prediction step states.
    """
    ds = make_dataset(root / "ds")
    recipe = _recipe(
        _training(training_kind, str(write_data_yaml(root)), imgsz=trained),
        _prediction(op_kind, stated),
    )
    return plan_pipeline(ds, recipe).step(STEP)


def _run_id(run: PipelineRun, step_id: str) -> str | None:
    """The id of the run that *step_id* made or reused in *run*."""
    (outcome,) = [outcome for outcome in run.outcomes if outcome.step_id == step_id]
    return outcome.run_id


PLANNED_TRAININGS: Final = [
    pytest.param(
        "ultralytics", "train-pose", install_fake_ultralytics, id="ultralytics"
    ),
    pytest.param(
        "infer-pose", "train-pose", install_fake_pose_inference, id="infer-pose"
    ),
    pytest.param(
        "infer-points", "train-points", install_fake_point_inference, id="infer-points"
    ),
]
"""Each op that reads its model's size, the training that it runs and its stand-in."""

PLANNED_TRAINING_KINDS: Final = [
    pytest.param(*planned.values[:2], id=planned.id) for planned in PLANNED_TRAININGS
]
"""Each op that reads its model's size and the training that it runs."""


@pytest.mark.parametrize(("op_kind", "training_kind", "install"), PLANNED_TRAININGS)
def test_a_step_is_planned_at_the_size_of_its_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    op_kind: str,
    training_kind: str,
    install: Callable[[pytest.MonkeyPatch], object],
) -> None:
    ds = stub_media_dataset(tmp_path / "ds", ["vid1"])
    # The inference stand-ins replace the probe that the trainer replaces.
    FakeTrainer().install(monkeypatch)
    _ = install(monkeypatch)
    recipe = _recipe(
        _training(training_kind, str(write_data_yaml(tmp_path)), imgsz=320),
        _prediction(op_kind, {}),
    )

    plan = plan_pipeline(ds, recipe)
    ran = run_pipeline(ds, recipe)
    model = plan.step(TRAINING).model_run_id
    assert model is not None
    outside = _planned(ds, op_kind, model, stated="auto")

    planned = plan.step(STEP)
    assert planned.spec.params["imgsz"] == 320
    assert planned.run_id is not None
    assert _run_id(ran, STEP) == planned.run_id
    assert outside.run_id == planned.run_id


def test_a_training_at_its_default_size_gives_640(tmp_path: Path) -> None:
    planned = _planned_over_training(
        tmp_path, "infer-pose", "train-pose", trained=None, stated={}
    )

    assert planned.spec.params["imgsz"] == 640


def test_a_step_keeps_its_stated_size(tmp_path: Path) -> None:
    planned = _planned_over_training(
        tmp_path, "infer-pose", "train-pose", trained=320, stated={"imgsz": 640}
    )

    assert planned.spec.params["imgsz"] == 640


@pytest.mark.parametrize(("op_kind", "training_kind"), PLANNED_TRAINING_KINDS)
def test_a_step_that_states_auto_takes_its_training_size(
    tmp_path: Path, op_kind: str, training_kind: str
) -> None:
    planned = _planned_over_training(
        tmp_path, op_kind, training_kind, trained=320, stated={"imgsz": "auto"}
    )

    assert planned.spec.params["imgsz"] == 320


@pytest.mark.parametrize(("op_kind", "training_kind"), PLANNED_TRAINING_KINDS)
def test_a_step_that_states_a_null_size_is_refused(
    tmp_path: Path, op_kind: str, training_kind: str
) -> None:
    with pytest.raises(RecipeInvalid) as refusal:
        _ = _planned_over_training(
            tmp_path, op_kind, training_kind, trained=320, stated={"imgsz": None}
        )

    assert [(problem.step, problem.where) for problem in refusal.value.problems] == [
        (STEP, "params.imgsz")
    ]


def _save_pose_set(ds: Dataset) -> None:
    """Save the set :data:`SET_KEY` of one mouse on three frames of two recordings."""
    frames: list[PoseFrame] = []
    for sequence in ("m01", "m02"):
        for index in range(3):
            image = Path(f"media/frames/{sequence}/frame_{index:06d}.png")
            (ds.base_dir / image).parent.mkdir(parents=True, exist_ok=True)
            _ = (ds.base_dir / image).write_bytes(f"{sequence}/{index}".encode())
            frames.append(
                pose_frame(
                    image,
                    pose_object((10.0 + index, 12.0), (30.0, 20.0)),
                    sequence=sequence,
                    frame_index=index,
                )
            )
    _ = write_keypoint_set_revision(
        ds,
        set_key=SET_KEY,
        annotations=pose_set(frames, image_root=ds.base_dir),
        origin={},
    )


def test_a_training_that_names_another_step_gives_its_size(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _save_pose_set(ds)
    _ = run_op(ds, "prepare-training-data", PREPARATION_PARAMS)
    recipe = _recipe(
        {
            "id": PREPARATION,
            "type": "op",
            "kind": "prepare-training-data",
            "params": PREPARATION_PARAMS,
        },
        _training("train-pose", {"step": PREPARATION}, imgsz=320),
        _prediction("infer-pose", {}),
    )

    planned = plan_pipeline(ds, recipe).step(STEP)

    assert planned.spec.params["imgsz"] == 320


def test_a_reused_training_gives_its_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trainer = FakeTrainer()
    trainer.install(monkeypatch)
    _ = install_fake_pose_inference(monkeypatch)
    # The data's path is part of the training's id, so both datasets name it alike.
    training = _training("train-pose", str(write_data_yaml(tmp_path)), imgsz=320)
    source = make_dataset(tmp_path / "source", name="source")
    _ = run_pipeline(source, _recipe(training))
    copy = copy_of(source, tmp_path / "copy", provides=("models",))
    write_media_index(copy, ["vid1"])
    recipe = _recipe(training, _prediction("infer-pose", {}))

    planned = plan_pipeline(copy, recipe).step(STEP)
    ran = run_pipeline(copy, recipe)

    assert trainer.calls == 1
    assert planned.spec.params["imgsz"] == 320
    assert _run_id(ran, STEP) == planned.run_id


@pytest.mark.parametrize(("op_kind", "training_kind"), PLANNED_TRAINING_KINDS)
def test_a_training_size_below_one_is_refused(
    tmp_path: Path, op_kind: str, training_kind: str
) -> None:
    with pytest.raises(StepBuildError) as refusal:
        _ = _planned_over_training(
            tmp_path, op_kind, training_kind, trained=0, stated={}
        )

    assert refusal.value.name == op_kind
    assert [location for location, _ in refusal.value.errors] == ["imgsz"]


@pytest.mark.parametrize(
    ("model", "where"),
    [
        pytest.param(TRAINING_REFERENCE, "params.model", id="value"),
        pytest.param([TRAINING_REFERENCE], "params.model[0]", id="inside-the-list"),
    ],
)
def test_predict_frames_names_no_planned_training(
    tmp_path: Path, model: object, where: str
) -> None:
    recipe = _recipe(
        _training("train-pose", str(write_data_yaml(tmp_path)), imgsz=320),
        {
            "id": STEP,
            "type": "op",
            "kind": "predict-frames",
            "params": {"model": model, "frames_run_id": PREDICTED_FRAMES_RUN_ID},
        },
    )

    problems = check_recipe(recipe)

    assert [(problem.step, problem.where) for problem in problems] == [(STEP, where)]
