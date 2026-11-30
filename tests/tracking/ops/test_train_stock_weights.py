"""A bare Ultralytics asset name resolves through MOSAIC_PRETRAINED_DIR.

With the variable set, ``train-pose`` and ``train-points`` hand the trainer the
folder's absolute path for a stock asset name, and refuse before any run root exists
when the folder lacks the file. Every other starting point passes unchanged, and no
identifier moves.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mosaic.core.pipeline.models import model_run_root
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.pretrained import (
    PRETRAINED_DIR_VARIABLE,
    PretrainedWeightsMissing,
)
from mosaic.core.pipeline.run_log import read_runs, run_log_dir
from mosaic.tracking.external.runner.ultralytics_protocol import TrainPoseRequest
from mosaic.tracking.ops.train import PoseTrainParams, build_train_request
from tests.helpers import (
    FakeTrainer,
    make_dataset,
    pretrained_folder,
    stub_media_dataset,
    write_data_yaml,
)


def _stock_file(folder: Path, name: str) -> Path:
    """Write an Ultralytics asset of *name* into the folder and return its path."""
    path = folder / "ultralytics" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_bytes(b"stock weights")
    return path


def _pose_params(tmp_path: Path, **overrides: object) -> dict[str, object]:
    data_yaml = tmp_path / "data.yaml"
    _ = data_yaml.write_text("kpt_shape: [4, 3]\n")
    params: dict[str, object] = {
        "data": str(data_yaml),
        "epochs": 1,
        "device": "cpu",
    }
    params.update(overrides)
    return params


def _trained(monkeypatch: pytest.MonkeyPatch) -> FakeTrainer:
    trainer = FakeTrainer()
    trainer.install(monkeypatch)
    return trainer


def test_a_stock_name_becomes_the_absolute_path_in_the_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = stub_media_dataset(tmp_path / "ds", ["vid1"])
    trainer = _trained(monkeypatch)
    folder = pretrained_folder(monkeypatch, tmp_path)
    stock = _stock_file(folder, "yolo11l-pose.pt")

    _ = run_op(ds, "train-pose", _pose_params(tmp_path, model="yolo11l-pose.pt"))

    assert trainer.last_request.model == str(stock)
    assert Path(trainer.last_request.model).is_absolute()


def test_the_name_passes_verbatim_with_the_variable_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = stub_media_dataset(tmp_path / "ds", ["vid1"])
    trainer = _trained(monkeypatch)
    monkeypatch.delenv(PRETRAINED_DIR_VARIABLE, raising=False)

    _ = run_op(ds, "train-pose", _pose_params(tmp_path, model="yolo11l-pose.pt"))

    assert trainer.last_request.model == "yolo11l-pose.pt"


def test_a_path_to_weights_passes_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = stub_media_dataset(tmp_path / "ds", ["vid1"])
    trainer = _trained(monkeypatch)
    _ = pretrained_folder(monkeypatch, tmp_path)
    weights = tmp_path / "mine" / "custom.pt"
    weights.parent.mkdir()
    _ = weights.write_bytes(b"weights")

    _ = run_op(ds, "train-pose", _pose_params(tmp_path, model=str(weights)))

    assert trainer.last_request.model == str(weights)


def test_a_bare_name_that_exists_in_the_working_directory_passes_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = stub_media_dataset(tmp_path / "ds", ["vid1"])
    trainer = _trained(monkeypatch)
    _ = pretrained_folder(monkeypatch, tmp_path)
    workdir = tmp_path / "cwd"
    workdir.mkdir()
    _ = (workdir / "local.pt").write_bytes(b"weights")
    monkeypatch.chdir(workdir)

    _ = run_op(ds, "train-pose", _pose_params(tmp_path, model="local.pt"))

    assert trainer.last_request.model == "local.pt"


def test_a_yaml_config_passes_unchanged_through_train_points(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    trainer = _trained(monkeypatch)
    _ = pretrained_folder(monkeypatch, tmp_path)

    _ = run_op(
        ds,
        "train-points",
        {
            "data": str(write_data_yaml(tmp_path)),
            "epochs": 1,
            "device": "cpu",
            "model": "polo26n.yaml",
        },
    )

    assert trainer.last_request.model == "polo26n.yaml"


def test_a_resume_passes_the_last_checkpoint_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = pretrained_folder(monkeypatch, tmp_path)
    run_root = tmp_path / "run-root"
    last = run_root / "train" / "weights" / "last.pt"
    last.parent.mkdir(parents=True)
    _ = last.write_bytes(b"checkpoint")
    params = PoseTrainParams.model_validate(
        _pose_params(tmp_path, model="yolo11l-pose.pt", resume=True)
    )

    request = build_train_request(
        TrainPoseRequest,
        ds,
        params,
        run_root=run_root,
        execution_id="exec",
        base_weights="",
        data_yaml=Path(params.data),
        kind="train-pose",
    )

    assert request.model == str(last)


def test_resolved_base_weights_pass_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = pretrained_folder(monkeypatch, tmp_path)
    base = tmp_path / "base" / "best.pt"
    base.parent.mkdir()
    _ = base.write_bytes(b"weights")
    params = PoseTrainParams.model_validate(
        _pose_params(tmp_path, model="yolo11l-pose.pt", base_model=str(base))
    )

    request = build_train_request(
        TrainPoseRequest,
        ds,
        params,
        run_root=tmp_path / "run-root",
        execution_id="exec",
        base_weights=str(base),
        data_yaml=Path(params.data),
        kind="train-pose",
    )

    assert request.model == str(base)


@pytest.mark.parametrize("kind", ["train-pose", "train-points"])
def test_an_absent_file_refuses_before_a_run_root_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    ds = make_dataset(tmp_path / "ds")
    trainer = _trained(monkeypatch)
    folder = pretrained_folder(monkeypatch, tmp_path)
    params: dict[str, object] = {
        "data": str(write_data_yaml(tmp_path)),
        "epochs": 1,
        "device": "cpu",
        "model": "yolo11l-pose.pt",
    }

    with pytest.raises(PretrainedWeightsMissing) as raised:
        _ = run_op(ds, kind, params)

    assert raised.value.error_kind == "unavailable"
    message = str(raised.value)
    assert kind in message
    assert str(folder / "ultralytics" / "yolo11l-pose.pt") in message
    assert trainer.calls == 0
    (run,) = read_runs(run_log_dir(ds.base_dir), kind=kind)
    assert not model_run_root(ds, kind, run["run_id"]).exists()


def test_a_finished_run_is_reused_when_the_file_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = stub_media_dataset(tmp_path / "ds", ["vid1"])
    trainer = _trained(monkeypatch)
    folder = pretrained_folder(monkeypatch, tmp_path)
    stock = _stock_file(folder, "yolo11l-pose.pt")
    params = _pose_params(tmp_path, model="yolo11l-pose.pt")

    first = run_op(ds, "train-pose", dict(params))
    stock.unlink()
    second = run_op(ds, "train-pose", dict(params))

    assert second == first
    assert trainer.calls == 1


def test_the_run_id_is_the_same_with_and_without_the_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = _trained(monkeypatch)
    params = _pose_params(tmp_path, model="yolo11l-pose.pt")
    without = run_op(
        stub_media_dataset(tmp_path / "plain", ["vid1"]), "train-pose", dict(params)
    )
    folder = pretrained_folder(monkeypatch, tmp_path)
    _ = _stock_file(folder, "yolo11l-pose.pt")

    with_folder = run_op(
        stub_media_dataset(tmp_path / "mounted", ["vid1"]), "train-pose", dict(params)
    )

    assert with_folder == without
