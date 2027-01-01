"""A stand-in for the training tool, for suites that drive a training op.

The trainer runs in an environment mosaic does not install, so every suite that
exercises ``train-pose`` or ``train-points`` replaces the two module-scope seams
that reach it: the probe that asks what the environment holds, and the launcher
that spawns it.

**The progress it reports is written as the runner writes it** -- one JSON line
per epoch, handed to the ``on_output`` callback the op composed -- rather than
called straight into ``ctx.progress``. That distinction is the whole value of the
fake: a stand-in that called the callback directly would satisfy every assertion
about the run-log while proving nothing about whether mosaic can read what the
tool actually says.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from mosaic.core.pipeline.pretrained import PRETRAINED_DIR_VARIABLE
from mosaic.tracking.external.runner.ultralytics_protocol import (
    EpochEvent,
    ProbeResponse,
    TrainRequestBase,
    TrainStop,
)
from mosaic.tracking.pose_training.ultralytics_train import TrainingOutcome

__all__ = [
    "YOLO_TRAIN_LABEL",
    "FakeTrainer",
    "healthy_probe",
    "pretrained_folder",
    "write_data_yaml",
    "write_yolo_dataset",
]


def healthy_probe(**overrides: object) -> ProbeResponse:
    """What a well-built environment reports, with the fields a case is about replaced."""
    fields: dict[str, object] = {
        "has_ultralytics": True,
        "has_lap": True,
        "has_locate": True,
        "ultralytics_version": "8.4.63",
        "tracker_names": ["botsort"],
        "model_task": "",
        "n_keypoints": 0,
        "model_load_error": "",
        "installed_tracker_table": {},
    }
    fields.update(overrides)
    return ProbeResponse.model_validate(fields)


@dataclass
class FakeTrainer:
    """Records what the op asked for, and produces what a real run leaves behind."""

    epochs_run: int | None = None
    """How many epochs to report, or ``None`` for however many were requested."""

    stop: TrainStop = "completed"
    save_dir_override: Path | None = None
    """Where to claim the model landed, for the case where that disagrees."""

    on_call: Callable[[TrainRequestBase], None] | None = None
    """Run with the request as the trainer starts, before it writes anything."""

    calls: int = 0
    requests: list[TrainRequestBase] = field(default_factory=list)
    probes: list[str] = field(default_factory=list)

    @property
    def last_request(self) -> TrainRequestBase:
        return self.requests[-1]

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Replace both seams: the environment probe, and the launcher."""
        import mosaic.tracking.common.ultralytics_env as tool_env
        import mosaic.tracking.pose_training.ultralytics_train as train_tool

        def fake_probe(model_path: str, **_kwargs: object) -> ProbeResponse:
            self.probes.append(model_path)
            return healthy_probe(
                model_task="" if not model_path else "pose",
                n_keypoints=0 if not model_path else 4,
            )

        monkeypatch.setattr(tool_env, "probe_environment", fake_probe)
        monkeypatch.setattr(train_tool, "run_pose_training_tool", self)
        monkeypatch.setattr(train_tool, "run_point_training_tool", self)

    def __call__(
        self,
        request: TrainRequestBase,
        /,
        *,
        work_dir: Path,
        idle_timeout: float,
        cancel_check: object = None,
        on_output: object = None,
        **_kwargs: object,
    ) -> TrainingOutcome:
        del idle_timeout, cancel_check
        self.calls += 1
        self.requests.append(request)
        if self.on_call is not None:
            self.on_call(request)

        save_dir = Path(request.project_dir) / request.run_name
        (save_dir / "weights").mkdir(parents=True, exist_ok=True)
        _ = (save_dir / "weights" / "best.pt").write_bytes(b"weights")
        _ = (save_dir / "weights" / "last.pt").write_bytes(b"weights")

        completed = request.epochs if self.epochs_run is None else self.epochs_run
        rows = ["epoch,loss"]
        for epoch in range(completed):
            rows.append(f"{epoch},0.1")
            if callable(on_output):
                on_output(
                    EpochEvent(
                        event="epoch",
                        epoch=epoch,
                        total_epochs=request.epochs,
                        metrics={"loss": 0.1},
                    ).model_dump_json()
                )
        _ = (save_dir / "results.csv").write_text("\n".join(rows) + "\n")

        return TrainingOutcome(
            save_dir=self.save_dir_override or save_dir,
            epochs_completed=completed,
            stop=self.stop,
        )


def write_data_yaml(base: Path) -> Path:
    """Write a converted-dataset directory under *base* holding only ``data.yaml``.

    Its own directory because that is the layout ``convert-points`` produces, not
    because the fingerprint requires it: ``fingerprint_yolo_dataset`` digests what
    the YAML *declares*, so a data.yaml sharing a directory with anything else --
    including whatever the run itself writes -- fingerprints the same either way.
    """
    directory = base / "converted"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "data.yaml"
    _ = path.write_text("kpt_shape: [4, 3]\n")
    return path


def pretrained_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Create an empty stock-weights folder and point ``MOSAIC_PRETRAINED_DIR`` at it.

    The torch home goes under *tmp_path* too, and ``XDG_CACHE_HOME`` is removed, so
    a launch that links checkpoints writes into the test's own directory and never
    into the home of the machine that runs the suite.

    Args:
        monkeypatch: The test's patch, undone when the test ends.
        tmp_path: The test's own directory.

    Returns:
        The folder, ready to be filled with ``ultralytics/`` and
        ``torch/hub/checkpoints/`` files.
    """
    folder = tmp_path / "pretrained"
    folder.mkdir()
    monkeypatch.setenv(PRETRAINED_DIR_VARIABLE, str(folder))
    monkeypatch.setenv("TORCH_HOME", str(tmp_path / "torch-home"))
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    return folder


def _write_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_bytes(content)


YOLO_TRAIN_LABEL = b"0 0.5 0.5 0.2 0.2 0.40 0.50 2 0.60 0.50 2\n"


def write_yolo_dataset(
    root: Path, *, image: bytes = b"train-image", label: bytes = YOLO_TRAIN_LABEL
) -> Path:
    """A minimal YOLO dataset: a data.yaml naming two split directories.

    Each image has its label file under the sibling ``labels`` directory.
    ``path`` is written absolute because that is what ``make_data_yaml`` writes
    (``os.path.abspath(dataset_root)``), which is exactly the spelling the
    fingerprint must not depend on.
    """
    _write_bytes(root / "train" / "images" / "a.png", image)
    _write_bytes(root / "valid" / "images" / "b.png", b"val-image")
    _write_bytes(root / "train" / "labels" / "a.txt", label)
    _write_bytes(root / "valid" / "labels" / "b.txt", b"0 0.5 0.5 0.1 0.1\n")
    data_yaml = root / "data.yaml"
    _ = data_yaml.write_text(
        f"path: {root.resolve()}\ntrain: train/images\nval: valid/images\n"
        "nc: 1\nnames: [bee]\n"
    )
    return data_yaml
