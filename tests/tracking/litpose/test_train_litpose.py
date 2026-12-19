"""The Lightning Pose training op, with the trainer faked.

Lightning Pose is not installed on the machine this was written on, so unlike
the SLEAP side none of it has been run against the real thing. What is asserted
is the part mosaic owns: what it hands over, what it records, and that the model
type on the row comes from the artifact rather than the request.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, NamedTuple

import pytest
import yaml
from pydantic import ValidationError

from mosaic.core.narrowing import is_str_mapping
from mosaic.core.pipeline.models import model_index_path
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.pretrained import PretrainedWeightsMissing
from mosaic.core.pipeline.types import JsonValue
from mosaic.tracking import register_ops
from mosaic.tracking.litpose import training as training_module
from mosaic.tracking.litpose.templates import default_config_path
from mosaic.tracking.litpose.training import (
    LITPOSE_BACKBONE_CHECKPOINTS,
    epoch_coupled_assignments,
    litpose_device_placement,
    train_litpose,
)
from mosaic.tracking.ops.trained_models import trained_model_index
from mosaic.tracking.ops.train_litpose import TrainLitposeParams

from tests.helpers import (
    assert_judged_by_nothing,
    execution_id,
    in_a_batch,
    dotted_values,
    make_dataset,
    narrowed_params,
    pretrained_folder,
    write_litpose_model,
)

register_ops()

_ATTEMPT: Final = execution_id(97)


def _base_config(tmp_path: Path) -> Path:
    """Stand in for Lightning Pose's own ``config_default.yaml``.

    Supplied by the caller rather than generated, because Lightning Pose merges
    no defaults of its own and ships no template.
    """
    base = tmp_path / "litpose_default.yaml"
    _ = base.write_text("training:\n  num_gpus: 0\n")
    return base


def _project(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    _ = (project / "config.yaml").write_text("data:\n  num_keypoints: 3\n")
    _ = (project / "CollectedData.csv").write_text("scorer\nbodyparts\ncoords\n")
    return project


class _Launches(NamedTuple):
    """What the fake trainer was handed, one entry per launch.

    The environment is recorded beside argv because Lightning Pose takes half
    of a device request through each: the count is a config key and the
    selection is ``CUDA_VISIBLE_DEVICES``.
    """

    argv: list[list[str]]
    env: list[dict[str, str]]


def _fake_trainer(
    monkeypatch: pytest.MonkeyPatch,
    model_type: str = "heatmap",
    writes_predictions: bool = False,
) -> _Launches:
    """Stand in for Lightning Pose, writing the model directory it would have.

    *writes_predictions* says whether the run got far enough to predict on its
    labelled images. A run that never validated leaves no prediction file,
    which is the state the empty ``metrics_path`` cell records.
    """
    launches = _Launches(argv=[], env=[])

    def run(
        argv: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        **kw: object,
    ) -> tuple[str, str, int]:
        launches.argv.append(list(argv))
        launches.env.append(dict(env or {}))
        out = Path(argv[argv.index("-c") + 4])
        _ = write_litpose_model(out, model_type=model_type)
        if writes_predictions:
            _ = (out / "predictions_pixel_error.csv").write_text("head\n1.5\n")
        return ("done", "", 0)

    monkeypatch.setattr(training_module, "run_supervised", run)
    return launches


def _point_at_litpose(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "bin").mkdir(exist_ok=True)
    for name in ("litpose", "python"):
        _ = (tmp_path / "bin" / name).write_text("")
    monkeypatch.setenv("MOSAIC_LITPOSE_BIN", str(tmp_path / "bin" / "litpose"))


def test_it_registers_a_directory_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path, save=False)
    _point_at_litpose(tmp_path, monkeypatch)
    _ = _fake_trainer(monkeypatch)

    run_id = run_op(
        ds,
        "train-litpose",
        {
            "project": str(_project(tmp_path)),
            "base_config": str(_base_config(tmp_path)),
            "max_epochs": 2,
        },
    )
    assert run_id.startswith("train-litpose.")

    row = trained_model_index(model_index_path(ds, "train-litpose")).read().iloc[0]
    assert row["status"] == "finished"
    assert row["artifact_shape"] == "directory"
    assert str(row["best_model_path"]).endswith("best.ckpt")


def test_the_recorded_model_type_comes_from_the_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fake writes heatmap_mhcrnn whatever it is asked for."""
    ds = make_dataset(tmp_path, save=False)
    _point_at_litpose(tmp_path, monkeypatch)
    _ = _fake_trainer(monkeypatch, model_type="heatmap_mhcrnn")

    _ = run_op(
        ds,
        "train-litpose",
        {
            "project": str(_project(tmp_path)),
            "base_config": str(_base_config(tmp_path)),
            "model_type": "regression",
        },
    )
    row = trained_model_index(model_index_path(ds, "train-litpose")).read().iloc[0]
    assert row["model_type"] == "heatmap_mhcrnn", "read back, not echoed"


def test_the_head_and_backbone_reach_the_trainer_as_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Lightning Pose is configured by Hydra assignment, so these must be argv."""
    ds = make_dataset(tmp_path, save=False)
    _point_at_litpose(tmp_path, monkeypatch)
    launches = _fake_trainer(monkeypatch)

    _ = run_op(
        ds,
        "train-litpose",
        {
            "project": str(_project(tmp_path)),
            "base_config": str(_base_config(tmp_path)),
            "model_type": "heatmap_mhcrnn",
            "backbone": "vitb_sam",
            "max_epochs": 5,
        },
    )
    argv = launches.argv[0]
    assert "model.model_type=heatmap_mhcrnn" in argv
    assert "model.backbone=vitb_sam" in argv
    assert "training.max_epochs=5" in argv


def test_the_device_reaches_the_trainer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both halves of a device request, because Lightning Pose splits it.

    Nothing in its config names a device: ``training.num_gpus`` is a count and
    ``lightning_pose.train`` fixes ``accelerator="gpu"``. So *which* has to
    reach the subprocess through its environment, and a test asserting only on
    argv would pass while the run still landed on GPU 0.
    """
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    ds = make_dataset(tmp_path, save=False)
    _point_at_litpose(tmp_path, monkeypatch)
    launches = _fake_trainer(monkeypatch)

    _ = run_op(
        ds,
        "train-litpose",
        {
            "project": str(_project(tmp_path)),
            "base_config": str(_base_config(tmp_path)),
            "device": "1",
            "max_epochs": 5,
        },
    )

    assert "training.num_gpus=1" in launches.argv[0]
    assert launches.env[0]["CUDA_VISIBLE_DEVICES"] == "1"


def test_two_devices_are_counted_as_well_as_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The count is what makes ``0,1`` mean two GPUs rather than one."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    ds = make_dataset(tmp_path, save=False)
    _point_at_litpose(tmp_path, monkeypatch)
    launches = _fake_trainer(monkeypatch)

    _ = run_op(
        ds,
        "train-litpose",
        {
            "project": str(_project(tmp_path)),
            "base_config": str(_base_config(tmp_path)),
            "device": "0,1",
            "max_epochs": 5,
        },
    )

    assert "training.num_gpus=2" in launches.argv[0]
    assert launches.env[0]["CUDA_VISIBLE_DEVICES"] == "0,1"


def test_an_auto_device_sets_neither_half(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``auto`` leaves the choice to Lightning Pose, so it must not narrow it.

    Laying ``CUDA_VISIBLE_DEVICES`` over an environment that already carries
    one would silently override a selection the caller made outside mosaic.
    """
    ds = make_dataset(tmp_path, save=False)
    _point_at_litpose(tmp_path, monkeypatch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    launches = _fake_trainer(monkeypatch)

    _ = run_op(
        ds,
        "train-litpose",
        {
            "project": str(_project(tmp_path)),
            "base_config": str(_base_config(tmp_path)),
            "max_epochs": 5,
        },
    )

    assert not [arg for arg in launches.argv[0] if arg.startswith("training.num_gpus")]
    assert launches.env[0]["CUDA_VISIBLE_DEVICES"] == "3", "inherited, not replaced"


def test_an_index_counts_within_the_devices_a_pinned_worker_was_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A queue worker pinned to GPU 3 hands its job CUDA_VISIBLE_DEVICES=3; the
    job's ``0`` is that card. Replacing the variable would train on GPU 0, which
    another job holds."""
    ds = make_dataset(tmp_path, save=False)
    _point_at_litpose(tmp_path, monkeypatch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    launches = _fake_trainer(monkeypatch)

    _ = run_op(
        ds,
        "train-litpose",
        {
            "project": str(_project(tmp_path)),
            "base_config": str(_base_config(tmp_path)),
            "device": "0",
            "max_epochs": 5,
        },
    )

    assert launches.env[0]["CUDA_VISIBLE_DEVICES"] == "3"


def test_inherited_devices_are_named_in_the_order_asked_for() -> None:
    placement = litpose_device_placement("1,0", "GPU-aa,GPU-bb")
    assert placement.env_overlay == {"CUDA_VISIBLE_DEVICES": "GPU-bb,GPU-aa"}
    assert placement.assignments == {"training.num_gpus": 2}


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda:0", "0,x"])
def test_an_unusable_device_is_refused_at_submit(device: str) -> None:
    """Lightning Pose trains on CUDA, so a family name has nothing to set.

    Accepting one and setting nothing is the state this field was in before it
    was wired, which is what its ``unwired`` record used to say.
    """
    with pytest.raises(ValidationError, match="unusable device"):
        _ = TrainLitposeParams(project="project", device=device)


def test_the_trained_model_resolves_back_as_a_litpose_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mosaic.tracking.model_refs import resolve_model

    ds = make_dataset(tmp_path, save=False)
    _point_at_litpose(tmp_path, monkeypatch)
    _ = _fake_trainer(monkeypatch)

    run_id = run_op(
        ds,
        "train-litpose",
        {
            "project": str(_project(tmp_path)),
            "base_config": str(_base_config(tmp_path)),
        },
    )
    resolved = resolve_model(ds, run_id, "train-litpose")

    assert resolved.model_id == run_id
    assert resolved.path.is_dir()
    assert [p.name for p in resolved.significant_files] == ["config.yaml", "best.ckpt"]


def test_a_directory_that_is_not_a_project_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No config.yaml means Lightning Pose has nothing to read."""
    ds = make_dataset(tmp_path, save=False)
    _point_at_litpose(tmp_path, monkeypatch)
    _ = _fake_trainer(monkeypatch)
    bare = tmp_path / "bare"
    bare.mkdir()

    with pytest.raises(FileNotFoundError, match="no config.yaml"):
        _ = run_op(
            ds,
            "train-litpose",
            {"project": str(bare), "base_config": str(_base_config(tmp_path))},
        )


# --- what identifies a run's configuration ----------------------------------


def test_two_configs_at_one_path_are_two_runs(tmp_path: Path) -> None:
    """The config is identified by content, because a path is a location.

    Held as a path, two different Lightning Pose configurations sitting at one
    filename minted one identifier, and one configuration reachable by two paths
    minted two. `train_run_id` already says this about `base_model` -- "never the
    path itself" -- and a config carries training settings mosaic has no field
    for, so it is the same argument.
    """
    from mosaic.tracking.ops.train import train_run_id
    from mosaic.core.pipeline.file_digest import file_digest

    first = tmp_path / "cfg.yaml"
    _ = first.write_text("training:\n  num_gpus: 0\n")
    params = TrainLitposeParams(project="p", base_config=str(first))
    before = train_run_id(
        "train-litpose", "0.1", params, "data", "", extra={"config": file_digest(first)}
    )

    _ = first.write_text("training:\n  num_gpus: 1\n")  # same path, other config
    after = train_run_id(
        "train-litpose", "0.1", params, "data", "", extra={"config": file_digest(first)}
    )

    assert before != after


def test_the_same_config_at_two_paths_is_one_run(tmp_path: Path) -> None:
    """The mirror: moving a config, or vendoring it, does not fork the identity."""
    from mosaic.tracking.ops.train import train_run_id
    from mosaic.core.pipeline.file_digest import file_digest

    body = "training:\n  num_gpus: 0\n"
    here, there = tmp_path / "a.yaml", tmp_path / "b.yaml"
    _ = here.write_text(body)
    _ = there.write_text(body)

    ids = {
        train_run_id(
            "train-litpose",
            "0.1",
            TrainLitposeParams(project="p", base_config=str(path)),
            "data",
            "",
            extra={"config": file_digest(path)},
        )
        for path in (here, there)
    }

    assert len(ids) == 1


def test_an_unset_base_config_uses_the_vendored_template(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An API or app caller has no filesystem to point at, so there is a default.

    Lightning Pose ships no template, so without one carried here every caller
    would have to fetch `config_default.yaml` from its repository first.
    """
    from mosaic.tracking.litpose.templates import default_config_path

    assert default_config_path().is_file(), "the template must ship, not just exist"

    ds = make_dataset(tmp_path, save=False)
    _point_at_litpose(tmp_path, monkeypatch)
    launches = _fake_trainer(monkeypatch)
    _ = run_op(ds, "train-litpose", {"project": str(_project(tmp_path))})

    handed = Path(launches.argv[0][launches.argv[0].index("-c") + 2])
    assert handed == default_config_path()


def test_a_finished_run_is_reused_unless_overwrite_says_otherwise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reuse gate reads the ``overwrite`` argument, where it read a field.

    Both directions. An op ignoring the argument reuses forever and an op whose
    gate lost its completion half retrains forever, and one direction alone
    cannot tell those apart.
    """
    ds = make_dataset(tmp_path, save=False)
    _point_at_litpose(tmp_path, monkeypatch)
    launches = _fake_trainer(monkeypatch)
    params = {"project": str(_project(tmp_path))}

    first = run_op(ds, "train-litpose", dict(params))
    assert len(launches.argv) == 1

    assert run_op(ds, "train-litpose", dict(params)) == first
    assert len(launches.argv) == 1, "a finished run must not train again"

    assert run_op(ds, "train-litpose", dict(params), overwrite=True) == first
    assert len(launches.argv) == 2, "overwrite must reach the gate"


# --- the keys coupled to max_epochs -----------------------------------------


def _template() -> dict[str, object]:
    """The vendored config, flattened to the dotted keys an override names."""
    loaded = yaml.safe_load(default_config_path().read_text())
    assert is_str_mapping(loaded)
    return dotted_values(loaded)


def test_the_derivation_reproduces_the_template_at_its_own_length() -> None:
    """A run finished before this existed must keep training the way it did.

    Read off the template rather than restated, so the two cannot drift: if the
    vendored config's schedule changes, this says so instead of passing against
    numbers copied out of it once. Compared key for key, because a derivation
    that reproduced three of the four values would otherwise pass.
    """
    template = _template()
    max_epochs = template["training.max_epochs"]
    assert isinstance(max_epochs, int)

    derived = epoch_coupled_assignments(max_epochs)
    assert derived == {key: template[key] for key in derived}


@pytest.mark.parametrize("max_epochs", [1, 2, 3, 4, 10, 37, 300])
def test_every_milestone_stays_inside_the_training_length(max_epochs: int) -> None:
    """``ModelConfig.validate`` asserts exactly this, and dies before epoch one.

    The bound is what made every short run fail, which is every smoke test.
    """
    derived = epoch_coupled_assignments(max_epochs)
    milestones = derived["training.lr_scheduler_params.multisteplr.milestones"]
    assert isinstance(milestones, list)
    epochs = [value for value in milestones if isinstance(value, int)]
    assert len(epochs) == len(milestones), "a milestone is an epoch number"
    assert epochs, "a schedule with no milestone is not a schedule"
    assert all(1 <= epoch <= max_epochs for epoch in epochs)
    assert epochs == sorted(set(epochs))


@pytest.mark.parametrize("max_epochs", [1, 2, 3, 4, 10, 300])
def test_validation_runs_at_least_once(max_epochs: int) -> None:
    """Otherwise no checkpoint is written and the run fails having paid for it.

    Between three and four epochs the template's interval of 5 means validation
    never runs, so the checkpoint callback never fires and post-training
    evaluation dies with the model nowhere on disk.
    """
    interval = epoch_coupled_assignments(max_epochs)["training.check_val_every_n_epoch"]
    assert isinstance(interval, int)
    assert 1 <= interval <= max_epochs


@pytest.mark.parametrize("max_epochs", [1, 2, 3, 300])
def test_the_backbone_unfreezes_within_the_run(max_epochs: int) -> None:
    """Left at the template's 20, a two-epoch run trains only the head."""
    epoch = epoch_coupled_assignments(max_epochs)["training.unfreezing_epoch"]
    assert isinstance(epoch, int)
    assert 0 <= epoch < max_epochs


def test_the_coupled_keys_reach_the_trainer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Derived below ``Params``, so argv is where they become observable."""
    ds = make_dataset(tmp_path, save=False)
    _point_at_litpose(tmp_path, monkeypatch)
    launches = _fake_trainer(monkeypatch)

    _ = run_op(
        ds,
        "train-litpose",
        {
            "project": str(_project(tmp_path)),
            "base_config": str(_base_config(tmp_path)),
            "max_epochs": 2,
        },
    )

    argv = launches.argv[0]
    assert "training.max_epochs=2" in argv
    assert "training.min_epochs=2" in argv
    assert "training.check_val_every_n_epoch=1" in argv
    assert "training.unfreezing_epoch=1" in argv
    assert "training.lr_scheduler_params.multisteplr.milestones=[1, 2]" in argv


@pytest.mark.parametrize(
    ("key", "named"),
    [
        ("training.max_epochs", "max_epochs"),
        ("model.model_type", "model_type"),
        ("model.backbone", "backbone"),
        ("model", "model.model_type"),
        ("training", "training.max_epochs"),
    ],
)
def test_an_override_naming_a_path_a_field_sets_is_refused(
    key: str, named: str
) -> None:
    with pytest.raises(ValidationError) as caught:
        _ = TrainLitposeParams(project="p", litpose_overrides={key: 500})

    assert f"litpose_overrides may not set {key}" in str(caught.value)
    assert named in str(caught.value)


@pytest.mark.parametrize("key", ["++training.max_epochs", "+model.backbone", "~model"])
def test_a_hydra_marked_override_of_a_typed_path_is_refused(key: str) -> None:
    with pytest.raises(ValidationError, match="litpose_overrides may not set"):
        _ = TrainLitposeParams(project="p", litpose_overrides={key: 500})


def test_a_section_holding_the_typed_paths_is_refused_as_a_mapping() -> None:
    with pytest.raises(ValidationError, match="may not set training"):
        _ = TrainLitposeParams(
            project="p", litpose_overrides={"training": {"max_epochs": 500}}
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"model.checkpoint": "w.ckpt"},
        {"training.num_gpus": 2},
        {"training.unfreezing_epoch": 0},
        {"training.min_epochs": 3},
        {"data.image_resize_dims.height": 256},
    ],
)
def test_an_override_the_op_leaves_to_the_bag_is_accepted(
    overrides: dict[str, JsonValue],
) -> None:
    params = TrainLitposeParams(project="p", litpose_overrides=overrides)

    assert params.litpose_overrides == overrides


def test_a_narrowed_model_still_refuses_the_paths_it_does_not_decide() -> None:
    narrowed = narrowed_params(TrainLitposeParams, {"max_epochs", "device"})

    with pytest.raises(ValidationError, match="may not set"):
        _ = narrowed.model_validate(
            {"project": "p", "litpose_overrides": {"training.max_epochs": 5}}
        )


def test_the_overrides_description_names_what_is_refused() -> None:
    schema = TrainLitposeParams.model_json_schema()
    description = schema["properties"]["litpose_overrides"]["description"]

    assert "over model_type" not in description
    assert "device" in description
    assert "refused" in description


def test_an_override_still_beats_a_derived_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What ``litpose_overrides``' declaration promises, applied last."""
    ds = make_dataset(tmp_path, save=False)
    _point_at_litpose(tmp_path, monkeypatch)
    launches = _fake_trainer(monkeypatch)

    _ = run_op(
        ds,
        "train-litpose",
        {
            "project": str(_project(tmp_path)),
            "base_config": str(_base_config(tmp_path)),
            "max_epochs": 2,
            "litpose_overrides": {"training.unfreezing_epoch": 0},
        },
    )

    argv = launches.argv[0]
    assert "training.unfreezing_epoch=0" in argv
    assert "training.unfreezing_epoch=1" not in argv


def test_the_derivation_reads_nothing_but_the_training_length() -> None:
    """The reason these values may stay out of the ``run_id``.

    They are computed below ``Params``, so nothing about them reaches the
    identifier. That is sound only while they are a pure function of
    ``max_epochs``, which is hashed: a derivation reading a second input would
    let two runs share one identifier and produce different models.
    """
    assert epoch_coupled_assignments(17) == epoch_coupled_assignments(17)
    assert epoch_coupled_assignments(17) != epoch_coupled_assignments(18)


def test_the_recorded_metrics_path_holds_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A row advertising a config as its metrics is worse than advertising none.

    A reader has to open the file to discover it holds no metric, where an
    empty cell says so at a glance.
    """
    ds = make_dataset(tmp_path, save=False)
    _point_at_litpose(tmp_path, monkeypatch)
    _ = _fake_trainer(monkeypatch, writes_predictions=True)

    _ = run_op(
        ds,
        "train-litpose",
        {
            "project": str(_project(tmp_path)),
            "base_config": str(_base_config(tmp_path)),
            "max_epochs": 5,
        },
    )
    row = trained_model_index(model_index_path(ds, "train-litpose")).read().iloc[0]
    assert str(row["metrics_path"]).endswith("predictions_pixel_error.csv")


def test_a_run_that_predicted_nothing_records_no_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The empty cell is a real state, and the only honest one here."""
    ds = make_dataset(tmp_path, save=False)
    _point_at_litpose(tmp_path, monkeypatch)
    _ = _fake_trainer(monkeypatch)

    _ = run_op(
        ds,
        "train-litpose",
        {
            "project": str(_project(tmp_path)),
            "base_config": str(_base_config(tmp_path)),
            "max_epochs": 5,
        },
    )
    row = trained_model_index(model_index_path(ds, "train-litpose")).read().iloc[0]
    assert row["metrics_path"] == ""


_AP10K_FILE = "res50_ap10k_256x256-35760eb8_20211029.pth"
_APOSE_FILE = "res50_animalpose_256x256-e1f30bff_20210426.pth"


class _StockLaunch:
    """Calls ``train_litpose`` against a faked trainer, always into one run root."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        _point_at_litpose(tmp_path, monkeypatch)
        self.launches = _fake_trainer(monkeypatch)
        self.project = _project(tmp_path)
        self.base_config = _base_config(tmp_path)
        self.run_root = tmp_path / "run"

    def __call__(self, overrides: Mapping[str, JsonValue] | None = None) -> None:
        _ = train_litpose(
            self.project,
            self.run_root,
            base_config=self.base_config,
            overrides=overrides,
        )


def _checkpoint_folder(folder: Path, *names: str) -> Path:
    checkpoints = folder / "torch" / "hub" / "checkpoints"
    checkpoints.mkdir(parents=True)
    for name in names:
        _ = (checkpoints / name).write_bytes(b"weights")
    return checkpoints


def test_the_mmpose_backbones_name_their_checkpoint_files() -> None:
    assert LITPOSE_BACKBONE_CHECKPOINTS == {
        "resnet50_animal_ap10k": _AP10K_FILE,
        "resnet50_animal_apose": _APOSE_FILE,
    }


def test_the_default_backbone_without_its_checkpoint_is_not_launched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launch = _StockLaunch(tmp_path, monkeypatch)
    _ = _checkpoint_folder(pretrained_folder(monkeypatch, tmp_path))

    with pytest.raises(PretrainedWeightsMissing, match=_AP10K_FILE) as caught:
        launch()

    assert "train-litpose" in str(caught.value)
    assert launch.launches.argv == []
    assert not launch.run_root.exists()


def test_the_default_backbone_with_its_checkpoint_launches_as_without_the_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launch = _StockLaunch(tmp_path, monkeypatch)
    launch()
    folder = pretrained_folder(monkeypatch, tmp_path)
    _ = _checkpoint_folder(folder, _AP10K_FILE)

    launch()

    assert len(launch.launches.argv) == 2
    assert launch.launches.argv[1] == launch.launches.argv[0]


def test_an_override_naming_another_backbone_is_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launch = _StockLaunch(tmp_path, monkeypatch)
    _ = _checkpoint_folder(pretrained_folder(monkeypatch, tmp_path), _AP10K_FILE)

    launch()
    with pytest.raises(PretrainedWeightsMissing, match=_APOSE_FILE):
        launch({"model.backbone": "resnet50_animal_apose"})

    assert len(launch.launches.argv) == 1


def test_a_model_mapping_override_decides_the_backbone_that_is_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launch = _StockLaunch(tmp_path, monkeypatch)
    _ = _checkpoint_folder(pretrained_folder(monkeypatch, tmp_path), _AP10K_FILE)

    with pytest.raises(PretrainedWeightsMissing, match=_APOSE_FILE):
        launch({"model": {"backbone": "resnet50_animal_apose"}})

    assert launch.launches.argv == []
    assert not launch.run_root.exists()


def test_a_model_mapping_without_a_backbone_keeps_the_backbone_that_is_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launch = _StockLaunch(tmp_path, monkeypatch)
    _ = _checkpoint_folder(pretrained_folder(monkeypatch, tmp_path))

    with pytest.raises(PretrainedWeightsMissing, match=_AP10K_FILE):
        launch({"model": {"lr": 1}})

    assert launch.launches.argv == []


def test_a_model_mapping_naming_a_backbone_outside_the_table_is_not_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launch = _StockLaunch(tmp_path, monkeypatch)
    _ = _checkpoint_folder(pretrained_folder(monkeypatch, tmp_path))

    launch({"model": {"backbone": "resnet50"}})

    assert len(launch.launches.argv) == 1


def test_a_backbone_outside_the_table_launches_with_an_empty_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launch = _StockLaunch(tmp_path, monkeypatch)
    _ = _checkpoint_folder(pretrained_folder(monkeypatch, tmp_path))

    launch({"model.backbone": "resnet50"})

    assert len(launch.launches.argv) == 1


def test_an_absent_checkpoints_folder_refuses_the_default_backbone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launch = _StockLaunch(tmp_path, monkeypatch)
    _ = pretrained_folder(monkeypatch, tmp_path)

    with pytest.raises(PretrainedWeightsMissing, match=_AP10K_FILE):
        launch()

    assert launch.launches.argv == []


def test_the_default_backbone_launches_with_the_variable_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launch = _StockLaunch(tmp_path, monkeypatch)

    launch()

    assert len(launch.launches.argv) == 1


@pytest.mark.usefixtures("on_a_local_disk")
def test_a_training_in_a_batch_of_one_is_judged_by_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path, save=False)
    _point_at_litpose(tmp_path, monkeypatch)
    _ = _fake_trainer(monkeypatch)
    in_a_batch(monkeypatch, _ATTEMPT)

    _ = run_op(
        ds,
        "train-litpose",
        {
            "project": str(_project(tmp_path)),
            "base_config": str(_base_config(tmp_path)),
            "max_epochs": 2,
        },
        execution_id=_ATTEMPT,
    )

    assert_judged_by_nothing(ds.base_dir, _ATTEMPT)
