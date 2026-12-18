"""The image size that a run over a trained model reads, names and sends.

The pinned run ids are those that existing predictions at 640 pixels carry. A
change of an op version, of a payload or of the size that ``imgsz`` ``"auto"``
reads fails here instead of renaming runs that already exist.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol

import pandas as pd
import pytest
from pydantic import ValidationError

from mosaic.core.dataset import Dataset
from mosaic.core.json_object import JSON_OBJECT
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.ops import OPS, OpIdentity, run_op
from mosaic.core.pipeline.tracks_identity import (
    read_tracks_variant,
    recorded_op_params,
)
from mosaic.core.pipeline.tracks_index import read_tracks_index
from mosaic.tracking import register_ops
from mosaic.tracking.frame_predictions.errors import PredictFramesInvalid
from mosaic.tracking.frame_predictions.index import prediction_kind_root
from mosaic.tracking.model_refs import (
    ModelReferenceRefusedError,
)
from tests.helpers import (
    PREDICTED_FRAMES_RUN_ID,
    extract_entry_camera,
    install_fake_point_inference,
    install_fake_pose_inference,
    install_fake_predict_images,
    install_fake_ultralytics,
    make_dataset,
    model_op_params,
    register_training_run,
    stub_media_dataset,
    training_record,
    write_ultralytics_predictions,
)

if TYPE_CHECKING:
    from mosaic.tracking.common.detection_params import ImageSize

register_ops()

POSE_RUN_ID: Final = "train-pose.0.2-abcdef0123"
POINTS_RUN_ID: Final = "train-points.0.2-abcdef0123"
SLEAP_RUN_ID: Final = "train-sleap.0.3-abcdef0123"
LITPOSE_RUN_ID: Final = "train-litpose.0.1-abcdef0123"
LOCALIZER_RUN_ID: Final = "train-localizer.0.1-abcdef0123"


def _with_model(
    ds: Dataset, model_kind: str, model_run_id: str, trained_at: int
) -> Dataset:
    """Register *model_run_id* in *ds* as a model trained at *trained_at*, and return *ds*."""
    _ = register_training_run(
        ds, model_kind, model_run_id, record=training_record(trained_at)
    )
    return ds


def _plan(
    root: Path,
    op_kind: str,
    model_kind: str,
    model_run_id: str,
    *,
    trained_at: int,
    stated: ImageSize | None,
) -> OpIdentity:
    """Plan *op_kind* over a registered model trained at *trained_at*.

    *stated* is the ``imgsz`` of the params, or ``None`` to leave the field out.
    """
    ds = _with_model(make_dataset(root), model_kind, model_run_id, trained_at)
    return _plan_over(ds, op_kind, model_run_id, stated=stated)


def _plan_over(
    ds: Dataset, op_kind: str, model: str, *, stated: ImageSize | None
) -> OpIdentity:
    """Plan *op_kind* over *model* in *ds*, with ``imgsz`` *stated* or left out."""
    op = OPS[op_kind]
    params = op.Params.model_validate(model_op_params(op_kind, model, imgsz=stated))
    return op().plan_identity(ds, params, ds.resolve_scope(None))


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
def test_auto_keeps_the_id_of_a_model_trained_at_640(
    tmp_path: Path, case: Pinned
) -> None:
    identity = _plan(
        tmp_path,
        case.op_kind,
        case.model_kind,
        case.model_run_id,
        trained_at=640,
        stated="auto",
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


@pytest.mark.parametrize("stated", ["auto", 640])
@pytest.mark.parametrize(
    ("model_kind", "model_run_id"),
    [("train-sleap", SLEAP_RUN_ID), ("train-litpose", LITPOSE_RUN_ID)],
)
def test_a_model_that_reads_no_size_keeps_its_prediction_id(
    tmp_path: Path, model_kind: str, model_run_id: str, stated: ImageSize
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


@pytest.mark.parametrize(
    ("model_kind", "model_run_id", "framework"),
    [
        ("train-sleap", SLEAP_RUN_ID, "SLEAP"),
        ("train-litpose", LITPOSE_RUN_ID, "Lightning Pose"),
    ],
)
def test_a_model_that_reads_no_size_refuses_one(
    tmp_path: Path, model_kind: str, model_run_id: str, framework: str
) -> None:
    with pytest.raises(PredictFramesInvalid) as raised:
        _ = _plan(
            tmp_path,
            "predict-frames",
            model_kind,
            model_run_id,
            trained_at=640,
            stated=320,
        )

    assert str(raised.value) == (
        f"{framework} models do not read imgsz. imgsz is read only for yolo-pose "
        "and POLO models. Leave it at its default."
    )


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


@dataclass(frozen=True)
class SizeReader:
    """An op that reads the size of its model, over a model of a kind it runs.

    Attributes:
        op_kind: The op.
        model_kind: The training kind of the model.
        model_run_id: The model's run id.
        foreign_run_id: The run id of a training kind that the op does not run.
    """

    op_kind: str
    model_kind: str
    model_run_id: str
    foreign_run_id: str


ULTRALYTICS: Final = SizeReader("ultralytics", "train-pose", POSE_RUN_ID, POINTS_RUN_ID)
INFER_POSE: Final = SizeReader("infer-pose", "train-pose", POSE_RUN_ID, POINTS_RUN_ID)
INFER_POINTS: Final = SizeReader(
    "infer-points", "train-points", POINTS_RUN_ID, POSE_RUN_ID
)
PREDICT_POSE: Final = SizeReader(
    "predict-frames", "train-pose", POSE_RUN_ID, LOCALIZER_RUN_ID
)
PREDICT_POINTS: Final = SizeReader(
    "predict-frames", "train-points", POINTS_RUN_ID, LOCALIZER_RUN_ID
)

TRACK_WRITERS: Final = [ULTRALYTICS, INFER_POSE, INFER_POINTS]
"""The readers whose runs publish tracks."""

SIZE_READERS: Final = [*TRACK_WRITERS, PREDICT_POSE, PREDICT_POINTS]


def _reader_id(reader: SizeReader) -> str:
    """Name a case of *reader* by its op and the kind of its model."""
    return f"{reader.op_kind}-{reader.model_kind}"


@pytest.mark.parametrize("reader", SIZE_READERS, ids=_reader_id)
def test_auto_is_the_size_of_the_training(tmp_path: Path, reader: SizeReader) -> None:
    ds = _with_model(
        make_dataset(tmp_path), reader.model_kind, reader.model_run_id, 320
    )

    auto = _plan_over(ds, reader.op_kind, reader.model_run_id, stated="auto")
    at_320 = _plan_over(ds, reader.op_kind, reader.model_run_id, stated=320)
    at_640 = _plan_over(ds, reader.op_kind, reader.model_run_id, stated=640)

    assert auto == at_320
    assert auto.run_id != at_640.run_id
    if OPS[reader.op_kind].writes_tracks:
        assert auto.tracks_variant != at_640.tracks_variant


@pytest.mark.parametrize("reader", [*TRACK_WRITERS, PREDICT_POSE], ids=_reader_id)
def test_a_size_is_auto_or_above_zero(reader: SizeReader) -> None:
    params = OPS[reader.op_kind].Params
    omitted = params.model_validate(
        model_op_params(reader.op_kind, reader.model_run_id, imgsz=None)
    )

    for refused in (None, "big", 0, -1):
        stated = model_op_params(reader.op_kind, reader.model_run_id, imgsz=None)
        stated["imgsz"] = refused
        with pytest.raises(ValidationError) as raised:
            _ = params.model_validate(stated)
        assert [error["loc"] for error in raised.value.errors()] == [("imgsz",)]
    accepted = [
        params.model_validate(
            model_op_params(reader.op_kind, reader.model_run_id, imgsz=size)
        ).identity_dump()["imgsz"]
        for size in ("auto", 1)
    ]

    assert omitted.identity_dump()["imgsz"] == "auto"
    assert accepted == ["auto", 1]


@pytest.mark.parametrize("reader", SIZE_READERS, ids=_reader_id)
def test_a_model_of_another_kind_is_refused_before_its_size(
    tmp_path: Path, reader: SizeReader
) -> None:
    with pytest.raises(ModelReferenceRefusedError):
        _ = _plan_over(
            make_dataset(tmp_path), reader.op_kind, reader.foreign_run_id, stated="auto"
        )


class SizedRequest(Protocol):
    """A request that sends an image size to a tool."""

    @property
    def imgsz(self) -> int: ...


class RequestRecorder(Protocol):
    """A fake tool that records each request that it received."""

    @property
    def requests(self) -> Sequence[SizedRequest]: ...


def _run_params(run_root: Path) -> dict[str, JsonValue]:
    """Return the ``run_params.json`` that a run wrote in *run_root*."""
    return JSON_OBJECT.validate_json((run_root / "run_params.json").read_bytes())


def _variant_size(ds: Dataset, reader: SizeReader) -> object:
    """Return the size in the tracks variant of a run over *reader*'s model.

    The run states ``imgsz`` as ``"auto"``.
    """
    planned = _plan_over(ds, reader.op_kind, reader.model_run_id, stated="auto")
    variant = read_tracks_variant(ds.get_root("tracks"), planned.tracks_variant)
    assert variant is not None
    return recorded_op_params(variant)["imgsz"]


def _tracker_sizes(ds: Dataset, reader: SizeReader, run_id: str) -> list[object]:
    """Return the sizes in a tracker run's variant and its ``run_params.json``."""
    run_params = _run_params(ds.get_root(reader.op_kind) / run_id)
    return [_variant_size(ds, reader), run_params["imgsz"]]


def _inference_sizes(ds: Dataset, reader: SizeReader, _run_id: str) -> list[object]:
    """Return the size in an inference run's variant."""
    return [_variant_size(ds, reader)]


def _prediction_sizes(ds: Dataset, reader: SizeReader, run_id: str) -> list[object]:
    """Return the size in the payload that a ``predict-frames`` run wrote."""
    run_root = prediction_kind_root(ds, "predict-frames") / run_id
    params = JSON_OBJECT.validate_python(_run_params(run_root)["params"])
    return [params["imgsz"]]


@dataclass(frozen=True)
class Runner:
    """An op whose run sends its model's size to a tool that a test replaces.

    Attributes:
        reader: The op and its model.
        install: Replaces the op's tool, and returns the fake that records its
            requests.
        inputs: Returns a dataset at a path with the input that the run reads,
            without the model.
        recorded: Returns each size that the run *run_id* over the model of
            *reader* wrote to disk.
    """

    reader: SizeReader
    install: Callable[[pytest.MonkeyPatch], RequestRecorder]
    inputs: Callable[[Path], Dataset]
    recorded: Callable[[Dataset, SizeReader, str], list[object]]


def _media_dataset(root: Path) -> Dataset:
    """A dataset of one stub video."""
    return stub_media_dataset(root, ["vid1"])


def _frames_dataset(root: Path) -> Dataset:
    """A dataset with one extracted frame of the run that ``predict-frames`` reads."""
    ds = make_dataset(root)
    _ = extract_entry_camera(
        ds,
        run_id=PREDICTED_FRAMES_RUN_ID,
        group="",
        sequence="s1",
        camera="",
        sizes={0: (64, 48)},
    )
    return ds


TRACK_RUNNERS: Final = [
    Runner(ULTRALYTICS, install_fake_ultralytics, _media_dataset, _tracker_sizes),
    Runner(INFER_POSE, install_fake_pose_inference, _media_dataset, _inference_sizes),
    Runner(
        INFER_POINTS, install_fake_point_inference, _media_dataset, _inference_sizes
    ),
]
"""The runs that publish tracks.

A missing model of ``predict-frames`` is tested with the op.
"""

RUNNERS: Final = [
    *TRACK_RUNNERS,
    Runner(
        PREDICT_POSE,
        partial(install_fake_predict_images, task="pose"),
        _frames_dataset,
        _prediction_sizes,
    ),
    Runner(
        PREDICT_POINTS,
        partial(install_fake_predict_images, task="locate"),
        _frames_dataset,
        _prediction_sizes,
    ),
]


def _runner_id(runner: Runner) -> str:
    """Name a case of *runner* by its op and the kind of its model."""
    return _reader_id(runner.reader)


@pytest.mark.parametrize("runner", RUNNERS, ids=_runner_id)
def test_a_run_sends_and_records_the_size_of_the_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runner: Runner
) -> None:
    reader = runner.reader
    ds = _with_model(
        runner.inputs(tmp_path), reader.model_kind, reader.model_run_id, 320
    )
    fake = runner.install(monkeypatch)

    run_id = run_op(
        ds,
        reader.op_kind,
        model_op_params(reader.op_kind, reader.model_run_id, imgsz="auto"),
    )

    assert [request.imgsz for request in fake.requests] == [320]
    assert set(runner.recorded(ds, reader, run_id)) == {320}


def _table(ds: Dataset) -> pd.DataFrame:
    """Return the one tracks table of *ds*."""
    (path,) = read_tracks_index(ds)["abs_path"].tolist()
    return pd.read_parquet(ds.resolve_path(str(path)))


def test_a_republish_rebuilds_the_table_of_the_auto_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _with_model(
        _media_dataset(tmp_path), ULTRALYTICS.model_kind, ULTRALYTICS.model_run_id, 320
    )
    _ = install_fake_ultralytics(monkeypatch)
    params = model_op_params("ultralytics", ULTRALYTICS.model_run_id, imgsz="auto")
    run_id = run_op(ds, "ultralytics", params)
    (predictions,) = (ds.get_root("ultralytics") / run_id).glob(
        "*/*.predictions.parquet"
    )
    tracked = len(_table(ds))
    write_ultralytics_predictions(predictions, n_ids=3)

    assert run_op(ds, "ultralytics", params, republish=True) == run_id
    assert len(_table(ds)) != tracked


@pytest.mark.parametrize("runner", TRACK_RUNNERS, ids=_runner_id)
def test_a_missing_model_raises_its_own_error_at_run_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runner: Runner
) -> None:
    reader = runner.reader
    ds = runner.inputs(tmp_path)
    _ = runner.install(monkeypatch)

    with pytest.raises((FileNotFoundError, KeyError)):
        _ = run_op(
            ds,
            reader.op_kind,
            model_op_params(reader.op_kind, reader.model_run_id, imgsz="auto"),
        )
