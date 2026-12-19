"""The SLEAP training op, with the trainer itself faked.

What matters here is everything around the subprocess: that the config mosaic
writes says what the parameters said, that the row records a *directory*, and
that the head is read back off the artifact rather than echoed from the request.
The last one is the point -- a row claiming a model type the directory does not
have is a row that lies about what was trained.
"""

from __future__ import annotations

import dataclasses
import json
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Final, get_args
from urllib.parse import urlparse

import pytest
import yaml
from pydantic import ValidationError

from mosaic.core.dataset import Dataset
from mosaic.core.json_object import JSON_OBJECT
from mosaic.core.json_value import JsonValue
from mosaic.core.narrowing import is_str_mapping
from mosaic.core.pipeline._utils import hash_params
from mosaic.core.pipeline.job import Cancelled
from mosaic.core.pipeline.models import (
    TRAINING_PROVENANCE_FILENAME,
    model_index_path,
    model_run_root,
)
from mosaic.core.pipeline.ops import OPS, IdentityDeferred, run_op
from mosaic.core.pipeline.pretrained import PretrainedWeightsMissing
from mosaic.core.pipeline.run_log import read_runs, run_log_dir
from mosaic.core.pipeline.subprocess_util import (
    IdleTimeoutExpired,
    ProcessCancelled,
    run_supervised,
)
from mosaic.tracking import register_ops
from mosaic.tracking.ops._common import fingerprint_dataset
from mosaic.tracking.ops.train import train_run_id
from mosaic.tracking.ops.trained_models import trained_model_index
from mosaic.tracking.ops.train_sleap import (
    MODEL_DIRECTORY,
    TrainSleapInvalid,
    TrainSleapOp,
    TrainSleapParams,
    embedding_objective,
    fingerprint_sleap_labels,
)
from mosaic.tracking.sleap.probe import (
    SleapProbeResponse,
    require_embedding_labels,
    require_identity_labels,
    require_sleap_nn,
)
from mosaic.tracking.sleap.labels import (
    SHARD_TRAIN_DIRECTORY,
    SHARD_VALIDATION_DIRECTORY,
    SleapLabelFiles,
)
from mosaic.tracking.sleap.run import SleapError, SleapNotFoundError
from mosaic.tracking.sleap import training as training_module
from mosaic.tracking.sleap.training import (
    SleapEvaluationIdleTimeoutExpired,
    DEFAULT_EMBEDDING_OBJECTIVE,
    IMAGENET_CHECKPOINTS,
    PREPARED_EMBEDDING_OBJECTIVE,
    EmbeddingObjective,
    EmbeddingPositiveScope,
    SleapBackbone,
    SleapBackboneSize,
    SleapHead,
    SleapTrainConfig,
    SLEAP_PROFILE_SETTINGS,
    SleapTrainSettings,
    effective_train_config,
    sleap_override_names_setting,
    sleap_device_overrides,
    sleap_train_config,
    suggested_sleap_heads,
    train_sleap,
)
from mosaic.tracking.sleap.version import PREPARE_EMBEDDING_DATA_KIND

from tests.helpers import (
    ModelSizes,
    assert_judged_by_nothing,
    execution_id,
    in_a_batch,
    dotted_values,
    install_sleap_probe_subprocess,
    make_dataset,
    narrowed_params,
    pretrained_folder,
    read_string_golden,
    regenerate_command,
    updating_golden,
    write_golden,
    write_sleap_model,
)

register_ops()

_ATTEMPT: Final = execution_id(96)


def _fake_trainer(
    monkeypatch: pytest.MonkeyPatch,
    head: str = "centered_instance",
    writes_training_log: bool = False,
):
    """Stand in for ``sleap-nn train``, writing the directory it would have.

    The directory holds the merged config that sleap-nn saves, which names every
    head it knows and configures *head*.

    *writes_training_log* says whether the run got far enough to log an epoch.
    A real run that did not leaves no ``training_log.csv``, which is the state
    the empty ``metrics_path`` cell records.
    """
    seen: list[list[str]] = []

    def run(argv: Sequence[str], **kw: object) -> tuple[str, str, int]:
        seen.append(list(argv))
        config_dir = Path(argv[argv.index("--config-dir") + 1])
        config = yaml.safe_load((config_dir / "config.yaml").read_text())
        produced = config_dir / config["trainer_config"]["run_name"]
        # sleap-nn reuses the base directory unless it holds a best.ckpt. Then
        # it numbers the new one with the first suffix whose directory is absent.
        if (produced / "best.ckpt").exists():
            suffix = 1
            while produced.with_name(f"{produced.name}-{suffix}").exists():
                suffix += 1
            produced = produced.with_name(f"{produced.name}-{suffix}")
        _ = write_sleap_model(produced, head=head, merged=True)
        if writes_training_log:
            _ = (produced / "training_log.csv").write_text("epoch,train_loss\n0,1.0\n")
        return ("done", "", 0)

    monkeypatch.setattr(training_module, "run_supervised", run)
    return seen


def _point_at_sleap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "bin").mkdir(exist_ok=True)
    for name in ("sleap-nn", "sleap-convert", "python"):
        _ = (tmp_path / "bin" / name).write_text("")
    monkeypatch.setenv("MOSAIC_SLEAP_BIN", str(tmp_path / "bin" / "sleap-convert"))


@pytest.fixture(autouse=True)
def _an_environment_that_can_train(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test here runs against a SLEAP install that holds sleap-nn.

    The probe is a real subprocess launch, so without a default every op test
    would try to run the empty stub ``_point_at_sleap`` writes. A test about
    what the probe found re-patches with ``install_sleap_probe_subprocess``.
    """
    _ = install_sleap_probe_subprocess(monkeypatch)


# --- the config -------------------------------------------------------------


def test_the_config_says_what_the_parameters_said() -> None:
    """Buildable without running anything, so it is assertable on its own."""
    config = sleap_train_config(
        SleapLabelFiles(train=(Path("session.slp"),), validation=()),
        Path("/runs/r1"),
        head="centroid",
        backbone="convnext",
        max_epochs=30,
        seed=7,
        validation_fraction=0.25,
        base_weights=None,
        run_name="model",
    )
    assert config["data_config"]["train_labels_path"] == ["session.slp"]
    assert config["data_config"].get("validation_fraction") == 0.25
    assert "val_labels_path" not in config["data_config"]
    assert config["model_config"]["backbone_config"] == {"convnext": {}}
    assert config["model_config"]["head_configs"] == {"centroid": {"confmaps": {}}}
    assert "pretrained_backbone_weights" not in config["model_config"]
    assert "pretrained_head_weights" not in config["model_config"]
    assert config["trainer_config"]["max_epochs"] == 30
    assert config["trainer_config"]["seed"] == 7
    assert config["trainer_config"]["save_ckpt"] is True, "otherwise nothing is written"


def test_base_weights_initialize_the_backbone_and_the_head() -> None:
    """sleap-nn's fine-tune mapping, which SLEAP's GUI and --base_checkpoint set."""
    config = sleap_train_config(
        SleapLabelFiles(train=(Path("labels.slp"),), validation=()),
        Path("/runs/r1"),
        head="centroid",
        backbone="unet",
        max_epochs=30,
        seed=7,
        validation_fraction=0.25,
        base_weights=Path("/models/base/best.ckpt"),
        run_name="model",
    )
    model_config = config["model_config"]
    assert model_config.get("pretrained_backbone_weights") == "/models/base/best.ckpt"
    assert model_config.get("pretrained_head_weights") == "/models/base/best.ckpt"
    assert "resume_ckpt_path" not in config["trainer_config"]


def test_a_validation_file_takes_the_place_of_the_validation_fraction() -> None:
    """sleap-nn validates on the file, so no fraction of the labels is held out."""
    config = sleap_train_config(
        SleapLabelFiles(
            train=(Path("labels.slp"),), validation=(Path("labels.val.slp"),)
        ),
        Path("/runs/r1"),
        head="centroid",
        backbone="unet",
        max_epochs=30,
        seed=7,
        validation_fraction=0.25,
        base_weights=None,
        run_name="model",
    )
    assert config["data_config"]["train_labels_path"] == ["labels.slp"]
    assert config["data_config"].get("val_labels_path") == ["labels.val.slp"]
    assert "validation_fraction" not in config["data_config"]


def test_the_config_lists_every_shard_in_order() -> None:
    """sleap-nn reads each list in order, and keys its videos by that order."""
    train = (Path("labels/train/shard-00000.slp"), Path("labels/train/shard-00001.slp"))
    validation = (
        Path("labels/val/shard-00000.slp"),
        Path("labels/val/shard-00001.slp"),
    )
    config = sleap_train_config(
        SleapLabelFiles(train=train, validation=validation),
        Path("/runs/r1"),
        head="embedding",
        backbone="unet",
        max_epochs=30,
        seed=7,
        validation_fraction=0.25,
        base_weights=None,
        run_name="model",
    )
    assert config["data_config"]["train_labels_path"] == [str(p) for p in train]
    assert config["data_config"].get("val_labels_path") == [str(p) for p in validation]
    assert "validation_fraction" not in config["data_config"]


def test_the_config_states_the_preprocessing_sleap_nn_reads_unmerged() -> None:
    """sleap-nn completes the config, then reads two keys off the version it did not.

    ``run_training`` passes the document through ``verify_training_cfg`` and keeps
    the completed result on ``trainer.config``, but its post-training evaluation
    reads ``ensure_rgb`` / ``ensure_grayscale`` from the raw ``config`` it was
    handed. Omitting them trains to completion, writes the checkpoint, and then
    fails the evaluation pass with ``Key 'preprocessing' is not in struct`` -- an
    error after the model is already on disk. Stated here at sleap-nn's own
    defaults, so nothing about the run changes.
    """
    config = sleap_train_config(
        SleapLabelFiles(train=(Path("session.slp"),), validation=()),
        Path("/runs/r1"),
        head="centered_instance",
        backbone="unet",
        max_epochs=1,
        seed=1,
        validation_fraction=0.1,
        base_weights=None,
        run_name="model",
    )
    assert config["data_config"]["preprocessing"] == {
        "ensure_rgb": False,
        "ensure_grayscale": False,
    }


@pytest.mark.parametrize(
    ("head", "sections"),
    [
        ("single_instance", {"confmaps"}),
        ("centroid", {"confmaps"}),
        ("centered_instance", {"confmaps"}),
        ("bottomup", {"confmaps", "pafs"}),
        ("multi_class_bottomup", {"confmaps", "class_maps"}),
        ("multi_class_topdown", {"confmaps", "class_vectors"}),
        ("embedding", {"embedding"}),
    ],
)
def test_every_head_names_its_output_sections(
    head: SleapHead, sections: set[str]
) -> None:
    """An empty head block is not a defaulted one, and sleap-nn cannot start from it.

    sleap-nn merges this config over its own structured one, where each section
    defaults to ``None``, then walks the head's sections filling ``part_names``
    and ``edges`` from the labels. A section left ``None`` has no keys to walk, so
    ``{head: {}}`` raises ``AttributeError: 'NoneType' object has no attribute
    'keys'`` in ``model_trainer._setup_head_config`` before the first epoch.
    Naming each section instantiates it at its own defaults.
    """
    config = sleap_train_config(
        SleapLabelFiles(train=(Path("session.slp"),), validation=()),
        Path("/runs/r1"),
        head=head,
        backbone="unet",
        max_epochs=1,
        seed=1,
        validation_fraction=0.1,
        base_weights=None,
        run_name="model",
    )
    written = config["model_config"]["head_configs"]
    assert set(written) == {head}
    assert set(written[head]) == sections
    if head in _POSE_HEADS:
        assert all(value == {} for value in written[head].values())


_POSE_CONFIGS_GOLDEN: Final = "sleap_pose_head_configs.json"
"""Every pose head's ``config.yaml``, stored because no run id hashes it."""

_POSE_HEADS: Final[tuple[SleapHead, ...]] = (
    "single_instance",
    "centroid",
    "centered_instance",
    "bottomup",
    "multi_class_bottomup",
    "multi_class_topdown",
)


def _pose_documents() -> dict[str, str]:
    """The ``config.yaml`` text of every pose head and backbone, by case id.

    Each pair is written twice: holding out a fraction, and with a validation
    file and base weights.
    """
    documents: dict[str, str] = {}
    for head in _POSE_HEADS:
        for backbone in get_args(SleapBackbone):
            for variant, validation, weights in (
                ("fraction", (), None),
                ("file", (Path("labels.val.slp"),), Path("/models/base/best.ckpt")),
            ):
                config = sleap_train_config(
                    SleapLabelFiles(train=(Path("labels.slp"),), validation=validation),
                    Path("/runs/r1"),
                    head=head,
                    backbone=backbone,
                    max_epochs=30,
                    seed=7,
                    validation_fraction=0.25,
                    base_weights=weights,
                    run_name="model",
                )
                documents[f"{head}/{backbone}/{variant}"] = yaml.safe_dump(
                    config, sort_keys=False
                )
    return documents


def _op_config_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """The ``config.yaml`` that a default train-sleap run writes, paths masked."""
    ds, labels, seen = _labels_and_fake_trainer(tmp_path, monkeypatch)
    run_id = run_op(
        ds,
        "train-sleap",
        {"labels": str(labels), "max_epochs": 1, "head": "centered_instance"},
    )
    config_dir = Path(seen[0][seen[0].index("--config-dir") + 1])
    text = (config_dir / "config.yaml").read_text()
    return text.replace(run_id, "<run_id>").replace(str(tmp_path), "<tmp>")


def test_every_pose_head_document_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pose head's document is byte for byte the one stored in the golden file.

    A train-sleap run id does not hash the document. A changed document
    would train a different model under an unchanged identifier.
    """
    documents = _pose_documents()
    documents["op/centered_instance/unet/fraction"] = _op_config_text(
        tmp_path, monkeypatch
    )
    if updating_golden():
        write_golden(_POSE_CONFIGS_GOLDEN, documents)
        return
    golden = read_string_golden(_POSE_CONFIGS_GOLDEN)
    assert documents == golden, regenerate_command(__name__)


# --- the embedding head -------------------------------------------------------

_EMBEDDING_LEAF: Final = "model_config.head_configs.embedding.embedding"

_DEFAULT_OBJECTIVE_TERMS: Final[dict[str, JsonValue]] = {
    "positives.scope": "global_id",
    "positives.aug_views": 2,
    "negatives.sources": ["same_frame", "in_batch"],
    "negatives.exclude_same_track": True,
    "negatives.restrict_same_video": False,
    "loss.name": "supcon",
    "loss.temperature": 0.1,
    "sampler.kind": "pk",
    "sampler.groups_per_batch": 8,
    "sampler.samples_per_group": 16,
    "use_projection": True,
    "projection_dim": 128,
}
"""sleap-nn 0.3.5's default objective, term by term."""

_PREPARED_OBJECTIVE_TERMS: Final[dict[str, JsonValue]] = {
    **_DEFAULT_OBJECTIVE_TERMS,
    "positives.scope": "tracklet",
    "negatives.restrict_same_video": True,
    "sampler.kind": "within_video",
    "sampler.samples_per_group": 8,
}
"""The objective for labels that a prepare-embedding-data run cut."""


def _embedding_document(
    backbone: SleapBackbone = "unet",
    objective: EmbeddingObjective = DEFAULT_EMBEDDING_OBJECTIVE,
) -> Mapping[str, object]:
    """The embedding head's document, read back from the YAML it is written as."""
    config = sleap_train_config(
        SleapLabelFiles(train=(Path("labels.slp"),), validation=()),
        Path("/runs/r1"),
        head="embedding",
        backbone=backbone,
        max_epochs=30,
        seed=7,
        validation_fraction=0.25,
        base_weights=None,
        run_name="model",
        objective=objective,
    )
    written: object = yaml.safe_load(yaml.safe_dump(config, sort_keys=False))
    assert is_str_mapping(written)
    return written


@pytest.mark.parametrize(
    ("backbone", "stride"), [("unet", 16), ("convnext", 64), ("swint", 64)]
)
def test_the_embedding_leaf_takes_its_stride_from_the_backbone(
    backbone: SleapBackbone, stride: int
) -> None:
    """The leaf pools at the backbone's ``max_stride``.

    A convnext or swint stride is 16 times the stem stride of 4.
    """
    values = dotted_values(_embedding_document(backbone))
    backbone_block = f"model_config.backbone_config.{backbone}"
    assert values[f"{_EMBEDDING_LEAF}.embedding_dim"] == 128
    assert values[f"{_EMBEDDING_LEAF}.output_stride"] == stride
    assert values[f"{backbone_block}.max_stride"] == stride
    assert values[f"{backbone_block}.output_stride"] == stride


@pytest.mark.parametrize(
    ("objective", "terms"),
    [
        (DEFAULT_EMBEDDING_OBJECTIVE, _DEFAULT_OBJECTIVE_TERMS),
        (PREPARED_EMBEDDING_OBJECTIVE, _PREPARED_OBJECTIVE_TERMS),
    ],
    ids=["default", "prepare-embedding-data"],
)
def test_the_embedding_leaf_writes_every_objective_term(
    objective: EmbeddingObjective, terms: dict[str, JsonValue]
) -> None:
    """The run id names the objective that trained, because every term is written."""
    leaf = dotted_values(_embedding_document(objective=objective))
    prefix = f"{_EMBEDDING_LEAF}.objective."
    written = {
        key.removeprefix(prefix): value
        for key, value in leaf.items()
        if key.startswith(prefix) and not is_str_mapping(value)
    }
    assert written == terms


def test_the_embedding_document_declares_track_names_per_video() -> None:
    """mosaic does not assert that a track name means one animal across videos."""
    values = dotted_values(_embedding_document())
    assert values["data_config.identity.track_names_are_global"] is False


def test_the_embedding_document_augments_without_erasing_appearance() -> None:
    """Small rotations and shifts, and no flips, erasing or intensity changes."""
    values = dotted_values(_embedding_document())
    geometric = "data_config.augmentation_config.geometric"
    intensity = "data_config.augmentation_config.intensity"
    assert values["data_config.use_augmentations_train"] is True
    assert {
        key: values[f"{geometric}.{key}"]
        for key in (
            "rotation_min",
            "rotation_max",
            "scale_min",
            "scale_max",
            "translate_width",
            "translate_height",
            "affine_p",
            "erase_p",
            "flip_p",
        )
    } == {
        "rotation_min": -10.0,
        "rotation_max": 10.0,
        "scale_min": 1.0,
        "scale_max": 1.0,
        "translate_width": 0.05,
        "translate_height": 0.05,
        "affine_p": 1.0,
        "erase_p": 0.0,
        "flip_p": 0.0,
    }
    assert {
        key: values[f"{intensity}.{key}"]
        for key in ("contrast_p", "brightness_p", "gaussian_noise_p")
    } == {"contrast_p": 0.0, "brightness_p": 0.0, "gaussian_noise_p": 0.0}


def test_the_embedding_document_trains_on_one_device() -> None:
    values = dotted_values(_embedding_document())
    assert values["trainer_config.trainer_devices"] == 1


def test_the_embedding_document_leaves_the_crop_size_to_sleap_nn() -> None:
    """sleap-nn sizes the crop from the labels, and an override sets it."""
    values = dotted_values(_embedding_document())
    assert "data_config.preprocessing.crop_size" not in values


@pytest.mark.parametrize(
    ("labels", "objective"),
    [
        ("prepare-embedding-data.0.1-0123456789", PREPARED_EMBEDDING_OBJECTIVE),
        ("prepare-training-data.0.3-0123456789", DEFAULT_EMBEDDING_OBJECTIVE),
        ("/data/session.slp", DEFAULT_EMBEDDING_OBJECTIVE),
    ],
)
def test_the_objective_follows_the_kind_of_the_labels(
    labels: str, objective: EmbeddingObjective
) -> None:
    """Labels named by a prepare-embedding-data run id take its objective.

    A path, which names no run, takes the default.
    """
    assert embedding_objective(labels) == objective


def test_an_embedding_run_writes_the_default_objective_for_other_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Labels that no prepare-embedding-data run cut take sleap-nn's default."""
    ds, labels, seen = _embedding_setup(
        tmp_path, monkeypatch, _PREPARE_TRAINING_DATA, track_by="alias"
    )
    _ = run_op(ds, "train-sleap", _embedding_params(labels, {_DECLARATION: True}))
    values = dotted_values(_written_config(seen[0]))
    assert values[f"{_OBJECTIVE}.positives.scope"] == "global_id"
    assert values[f"{_EMBEDDING_LEAF}.output_stride"] == 16


def test_an_embedding_run_writes_the_prepared_objective_for_its_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, labels, seen = _embedding_setup(tmp_path, monkeypatch)
    _ = run_op(ds, "train-sleap", _embedding_params(labels))
    values = dotted_values(_written_config(seen[0]))
    assert values[f"{_OBJECTIVE}.positives.scope"] == "tracklet"
    assert values[f"{_OBJECTIVE}.negatives.restrict_same_video"] is True


def test_an_override_of_an_objective_term_is_assigned_bare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The document writes every term, and Hydra requires the bare form for it.

    A leaf field that mosaic leaves to sleap-nn is appended.
    """
    ds, labels, seen = _embedding_setup(tmp_path, monkeypatch)
    _ = run_op(
        ds,
        "train-sleap",
        _embedding_params(
            labels,
            {
                f"{_OBJECTIVE}.loss.temperature": 0.07,
                f"{_EMBEDDING_LEAF}.pool": "avg",
            },
        ),
    )
    assignments = _assignments(seen[0])
    assert f"{_OBJECTIVE}.loss.temperature=0.07" in assignments
    assert f"+{_EMBEDDING_LEAF}.pool=avg" in assignments


# --- typed training settings ------------------------------------------------


def _settings_document(
    head: SleapHead, backbone: SleapBackbone, settings: SleapTrainSettings
) -> dict[str, object]:
    """The dotted values of a document written with *settings*."""
    config = sleap_train_config(
        SleapLabelFiles(train=(Path("labels.slp"),), validation=()),
        Path("/runs/r1"),
        head=head,
        backbone=backbone,
        max_epochs=30,
        seed=7,
        validation_fraction=0.25,
        base_weights=None,
        run_name="model",
        settings=settings,
    )
    written: object = yaml.safe_load(yaml.safe_dump(config, sort_keys=False))
    assert is_str_mapping(written)
    return dotted_values(written)


_EMBEDDING_TRIAL_VALUES: Final[dict[str, JsonValue]] = {
    "trainer_config.train_data_loader.batch_size": 64,
    "trainer_config.val_data_loader.batch_size": 64,
    "model_config.backbone_config.convnext.model_type": "tiny",
    "model_config.backbone_config.convnext.pre_trained_weights": (
        "ConvNeXt_Tiny_Weights"
    ),
    "model_config.backbone_config.convnext.stem_patch_stride": 4,
    "model_config.backbone_config.convnext.max_stride": 64,
    "model_config.backbone_config.convnext.output_stride": 64,
    f"{_EMBEDDING_LEAF}.output_stride": 64,
    "trainer_config.optimizer_name": "AdamW",
    "trainer_config.optimizer.lr": 1e-4,
    "data_config.preprocessing.ensure_grayscale": False,
    "data_config.data_pipeline_fw": "torch_dataset",
    "model_config.init_weights": "xavier",
    "trainer_config.eval.enabled": True,
    "trainer_config.eval.frequency": 1,
    "trainer_config.model_ckpt.monitor": "eval/val/rank1",
    "trainer_config.model_ckpt.mode": "max",
}
"""The settings of the measured embedding training, at their document keys."""


def test_an_embedding_document_writes_the_measured_settings() -> None:
    """Left unset, every typed setting takes the measured training's value.

    The checkpoint monitor names the metric that sleap-nn selects an embedding
    checkpoint on, so the written document states what selected it.
    """
    values = _settings_document("embedding", "convnext", SleapTrainSettings())
    assert {key: values.get(key) for key in _EMBEDDING_TRIAL_VALUES} == (
        _EMBEDDING_TRIAL_VALUES
    )


def test_a_swint_embedding_document_strides_its_patches_at_the_stem_stride() -> None:
    values = _settings_document("embedding", "swint", SleapTrainSettings())
    block = "model_config.backbone_config.swint"
    assert values[f"{block}.model_type"] == "tiny"
    assert values[f"{block}.pre_trained_weights"] == "Swin_T_Weights"
    assert values[f"{block}.stem_patch_stride"] == 4
    assert values[f"{block}.max_stride"] == 64


def test_a_unet_embedding_document_writes_no_convnext_setting() -> None:
    """A UNet has no size, ImageNet weights or patch stem."""
    values = _settings_document("embedding", "unet", SleapTrainSettings())
    assert values["model_config.backbone_config.unet"] == {
        "max_stride": 16,
        "output_stride": 16,
    }
    assert values["trainer_config.train_data_loader.batch_size"] == 64


def test_an_embedding_stem_stride_sets_the_stride_of_the_leaf() -> None:
    """sleap-nn sets a convnext max_stride to 16 times its stem stride.

    The stem keeps its ImageNet kernel, so the default weights still load.
    """
    values = _settings_document(
        "embedding", "convnext", SleapTrainSettings(stem_stride=2)
    )
    block = "model_config.backbone_config.convnext"
    assert values[f"{block}.pre_trained_weights"] == "ConvNeXt_Tiny_Weights"
    assert values[f"{block}.stem_patch_stride"] == 2
    assert values[f"{block}.max_stride"] == 32
    assert values[f"{_EMBEDDING_LEAF}.output_stride"] == 32


@pytest.mark.parametrize("head", ["centroid", "embedding"])
@pytest.mark.parametrize("backbone", ["convnext", "swint"])
@pytest.mark.parametrize("stem_stride", [None, 2, 4, 8])
def test_no_document_writes_a_stem_kernel(
    head: SleapHead, backbone: SleapBackbone, stem_stride: int | None
) -> None:
    """ImageNet weights load only into sleap-nn's default stem kernel of 4."""
    values = _settings_document(
        head,
        backbone,
        SleapTrainSettings(pretrained_backbone=True, stem_stride=stem_stride),
    )
    block = f"model_config.backbone_config.{backbone}"
    assert f"{block}.stem_patch_kernel" not in values
    assert f"{block}.patch_size" not in values


def test_an_unset_embedding_setting_can_be_turned_off() -> None:
    values = _settings_document(
        "embedding",
        "convnext",
        SleapTrainSettings(
            pretrained_backbone=False, ensure_grayscale=True, cache_images=True
        ),
    )
    assert "model_config.backbone_config.convnext.pre_trained_weights" not in values
    assert values["data_config.preprocessing.ensure_grayscale"] is True
    assert values["data_config.data_pipeline_fw"] == "torch_dataset_cache_img_memory"


@pytest.mark.parametrize(
    ("backbone", "settings", "expected"),
    [
        (
            "unet",
            SleapTrainSettings(batch_size=16),
            {
                "trainer_config.train_data_loader.batch_size": 16,
                "trainer_config.val_data_loader.batch_size": 16,
            },
        ),
        (
            "convnext",
            SleapTrainSettings(backbone_size="base"),
            {"model_config.backbone_config.convnext.model_type": "base"},
        ),
        (
            "convnext",
            SleapTrainSettings(pretrained_backbone=True),
            {
                "model_config.backbone_config.convnext.pre_trained_weights": (
                    "ConvNeXt_Tiny_Weights"
                )
            },
        ),
        (
            "convnext",
            SleapTrainSettings(stem_stride=4),
            {"model_config.backbone_config.convnext.stem_patch_stride": 4},
        ),
        (
            "swint",
            SleapTrainSettings(stem_stride=4),
            {"model_config.backbone_config.swint.stem_patch_stride": 4},
        ),
        (
            "unet",
            SleapTrainSettings(max_stride=32),
            {"model_config.backbone_config.unet.max_stride": 32},
        ),
        (
            "unet",
            SleapTrainSettings(optimizer="AdamW"),
            {"trainer_config.optimizer_name": "AdamW"},
        ),
        (
            "unet",
            SleapTrainSettings(learning_rate=3e-4),
            {"trainer_config.optimizer.lr": 3e-4},
        ),
        (
            "unet",
            SleapTrainSettings(ensure_grayscale=True),
            {"data_config.preprocessing.ensure_grayscale": True},
        ),
        (
            "unet",
            SleapTrainSettings(cache_images=True),
            {"data_config.data_pipeline_fw": "torch_dataset_cache_img_memory"},
        ),
        (
            "unet",
            SleapTrainSettings(input_scale=0.5),
            {"data_config.preprocessing.scale": 0.5},
        ),
        (
            "unet",
            SleapTrainSettings(filters=16),
            {"model_config.backbone_config.unet.filters": 16},
        ),
    ],
    ids=[
        "batch_size",
        "backbone_size",
        "pretrained_backbone",
        "stem_stride-convnext",
        "stem_stride-swint",
        "max_stride",
        "optimizer",
        "learning_rate",
        "ensure_grayscale",
        "cache_images",
        "input_scale",
        "filters",
    ],
)
def test_a_pose_head_writes_each_setting_it_is_given(
    backbone: SleapBackbone,
    settings: SleapTrainSettings,
    expected: dict[str, JsonValue],
) -> None:
    """A pose head writes a setting only when it is set, and none of the
    embedding's evaluation or initialization keys."""
    values = _settings_document("centroid", backbone, settings)
    assert {key: values.get(key) for key in expected} == expected
    assert "model_config.init_weights" not in values
    assert "trainer_config.eval" not in values
    assert "trainer_config.model_ckpt" not in values


@pytest.mark.parametrize(
    ("backbone", "size", "weights"),
    [
        ("convnext", "tiny", "ConvNeXt_Tiny_Weights"),
        ("convnext", "small", "ConvNeXt_Small_Weights"),
        ("convnext", "base", "ConvNeXt_Base_Weights"),
        ("convnext", "large", "ConvNeXt_Large_Weights"),
        ("swint", "tiny", "Swin_T_Weights"),
        ("swint", "small", "Swin_S_Weights"),
        ("swint", "base", "Swin_B_Weights"),
    ],
)
def test_the_imagenet_weights_match_the_backbone_size(
    backbone: SleapBackbone, size: SleapBackboneSize, weights: str
) -> None:
    values = _settings_document(
        "centroid",
        backbone,
        SleapTrainSettings(backbone_size=size, pretrained_backbone=True),
    )
    block = f"model_config.backbone_config.{backbone}"
    assert values[f"{block}.model_type"] == size
    assert values[f"{block}.pre_trained_weights"] == weights


@pytest.mark.parametrize(
    ("head", "backbone", "fields", "named"),
    [
        ("centroid", "unet", {"backbone_size": "tiny"}, "backbone_size"),
        ("embedding", "unet", {"backbone_size": "tiny"}, "backbone_size"),
        ("centroid", "unet", {"pretrained_backbone": True}, "pretrained_backbone"),
        ("centroid", "unet", {"stem_stride": 2}, "stem_stride"),
        ("embedding", "unet", {"stem_stride": 2}, "stem_stride"),
        ("centroid", "swint", {"backbone_size": "large"}, "backbone_size"),
        ("centroid", "convnext", {"max_stride": 64}, "max_stride"),
        ("embedding", "convnext", {"max_stride": 32}, "max_stride"),
        ("embedding", "swint", {"stem_stride": 2, "max_stride": 64}, "max_stride"),
        (
            "centroid",
            "convnext",
            {"pretrained_backbone": True, "ensure_grayscale": True},
            "pretrained_backbone.*ensure_grayscale",
        ),
        (
            "centered_instance",
            "swint",
            {"pretrained_backbone": True, "ensure_grayscale": True},
            "pretrained_backbone.*ensure_grayscale",
        ),
    ],
)
def test_a_setting_sleap_nn_refuses_is_refused_at_submit(
    head: SleapHead, backbone: SleapBackbone, fields: dict[str, object], named: str
) -> None:
    """Each combination that sleap-nn refuses or replaces fails validation.

    sleap-nn sets a convnext or swint max_stride to 16 times the stem stride,
    so any other max_stride would be written and not trained. A pose head
    with ImageNet weights trains on RGB whatever ensure_grayscale says.
    """
    with pytest.raises(ValidationError, match=named):
        _ = TrainSleapParams.model_validate(
            {"labels": "labels.slp", "head": head, "backbone": backbone, **fields}
        )


@pytest.mark.parametrize(
    ("fields", "named"),
    [
        ({"batch_size": 0}, "batch_size"),
        ({"stem_stride": 0}, "stem_stride"),
        ({"max_stride": 0}, "max_stride"),
        ({"learning_rate": 0.0}, "learning_rate"),
        ({"optimizer": "SGD"}, "optimizer"),
    ],
)
def test_an_out_of_range_setting_is_refused_at_submit(
    fields: dict[str, object], named: str
) -> None:
    with pytest.raises(ValidationError, match=named):
        _ = TrainSleapParams.model_validate(
            {"labels": "labels.slp", "head": "centered_instance", **fields}
        )


def test_a_settings_combination_is_refused_by_the_document_builder() -> None:
    with pytest.raises(ValueError, match="stem_stride"):
        _ = _settings_document("centroid", "unet", SleapTrainSettings(stem_stride=2))


@pytest.mark.parametrize("head", ["centroid", "embedding"])
def test_an_unset_resolution_and_width_write_no_key(head: SleapHead) -> None:
    values = _settings_document(head, "unet", SleapTrainSettings())

    assert "data_config.preprocessing.scale" not in values
    assert "model_config.backbone_config.unet.filters" not in values


def test_an_embedding_document_writes_the_resolution_and_width_it_is_given() -> None:
    values = _settings_document(
        "embedding", "unet", SleapTrainSettings(input_scale=0.5, filters=16)
    )

    assert values["data_config.preprocessing.scale"] == 0.5
    assert values["model_config.backbone_config.unet.filters"] == 16


@pytest.mark.parametrize("backbone", ["convnext", "swint"])
def test_filters_with_a_hierarchical_backbone_is_refused_naming_backbone_size(
    backbone: SleapBackbone,
) -> None:
    with pytest.raises(
        ValidationError, match=f"filters.*not to {backbone}.*backbone_size"
    ):
        _ = TrainSleapParams.model_validate(
            {
                "labels": "labels.slp",
                "head": "centered_instance",
                "backbone": backbone,
                "filters": 16,
            }
        )
    with pytest.raises(ValueError, match="backbone_size"):
        _ = _settings_document("centroid", backbone, SleapTrainSettings(filters=16))


def test_filters_with_a_base_model_is_refused_naming_the_base_width() -> None:
    """A fine-tune loads the base's tensors, and a width other than its own fails."""
    with pytest.raises(ValidationError, match=r"filters.*base_model.*width"):
        _ = TrainSleapParams.model_validate(
            {
                "labels": "labels.slp",
                "head": "centered_instance",
                "base_model": "train-sleap.0.3-0123456789",
                "filters": 16,
            }
        )


def test_filters_rate_with_a_base_model_is_refused_naming_the_base_width() -> None:
    with pytest.raises(ValidationError, match=r"filters_rate=1\.5.*base_model.*width"):
        _ = TrainSleapParams.model_validate(
            {
                "labels": "labels.slp",
                "head": "centered_instance",
                "base_model": "train-sleap.0.3-0123456789",
                "filters_rate": 1.5,
            }
        )


@pytest.mark.parametrize("backbone", ["convnext", "swint"])
def test_filters_rate_with_a_hierarchical_backbone_is_refused_naming_backbone_size(
    backbone: SleapBackbone,
) -> None:
    match = f"filters_rate applies to a unet backbone, not to {backbone}.*backbone_size"
    with pytest.raises(ValidationError, match=match):
        _ = TrainSleapParams.model_validate(
            {
                "labels": "labels.slp",
                "head": "centered_instance",
                "backbone": backbone,
                "filters_rate": 1.5,
            }
        )
    with pytest.raises(ValueError, match=match):
        _ = _settings_document(
            "centroid", backbone, SleapTrainSettings(filters_rate=1.5)
        )


def test_rotation_on_the_embedding_head_is_refused_pointing_at_the_overrides() -> None:
    match = (
        "rotation does not apply to the embedding head.*"
        "data_config.augmentation_config.geometric.rotation_min.*sleap_overrides"
    )
    with pytest.raises(ValidationError, match=match):
        _ = TrainSleapParams.model_validate(
            {"labels": "labels.slp", "head": "embedding", "rotation": 90}
        )
    with pytest.raises(ValueError, match=match):
        _ = _settings_document("embedding", "unet", SleapTrainSettings(rotation=90))


def test_output_stride_on_the_embedding_head_is_refused_pointing_at_max_stride() -> (
    None
):
    match = "output_stride does not apply to the embedding head.*Set max_stride"
    with pytest.raises(ValidationError, match=match):
        _ = TrainSleapParams.model_validate(
            {"labels": "labels.slp", "head": "embedding", "output_stride": 2}
        )
    with pytest.raises(ValueError, match=match):
        _ = _settings_document("embedding", "unet", SleapTrainSettings(output_stride=2))


@pytest.mark.parametrize("value", [3, 6, 12])
def test_an_output_stride_that_is_not_a_power_of_two_is_refused(value: int) -> None:
    match = f"output_stride={value} is not a power of two"
    with pytest.raises(ValidationError, match=match):
        _ = TrainSleapParams.model_validate(
            {"labels": "labels.slp", "head": "centroid", "output_stride": value}
        )
    with pytest.raises(ValueError, match=match):
        _ = _settings_document(
            "centroid", "unet", SleapTrainSettings(output_stride=value)
        )


def test_an_output_stride_above_the_max_stride_is_refused() -> None:
    match = r"output_stride=8 exceeds max_stride=4\. Lower output_stride or raise"
    with pytest.raises(ValidationError, match=match):
        _ = TrainSleapParams.model_validate(
            {
                "labels": "labels.slp",
                "head": "centroid",
                "output_stride": 8,
                "max_stride": 4,
            }
        )
    with pytest.raises(ValueError, match=match):
        _ = _settings_document(
            "centroid", "unet", SleapTrainSettings(output_stride=8, max_stride=4)
        )


def test_an_output_stride_equal_to_the_max_stride_validates() -> None:
    params = TrainSleapParams.model_validate(
        {
            "labels": "labels.slp",
            "head": "centroid",
            "output_stride": 4,
            "max_stride": 4,
        }
    )

    assert params.output_stride == 4


_AUGMENTATION: Final = "data_config.augmentation_config.geometric"


@pytest.mark.parametrize("head", ["centroid", "bottomup", "multi_class_topdown"])
def test_a_stated_rotation_writes_both_bounds_and_turns_augmentation_on(
    head: SleapHead,
) -> None:
    values = _settings_document(head, "unet", SleapTrainSettings(rotation=90))

    assert values[f"{_AUGMENTATION}.rotation_min"] == -90
    assert values[f"{_AUGMENTATION}.rotation_max"] == 90
    assert values["data_config.use_augmentations_train"] is True


@pytest.mark.parametrize("head", ["centroid", "bottomup", "embedding"])
def test_a_document_without_a_rotation_writes_no_pose_augmentation(
    head: SleapHead,
) -> None:
    values = _settings_document(head, "unet", SleapTrainSettings())

    assert (head == "embedding") == ("data_config.augmentation_config" in values)
    assert (head == "embedding") == ("data_config.use_augmentations_train" in values)


def test_an_override_of_use_augmentations_train_reaches_the_document() -> None:
    document = sleap_train_config(
        SleapLabelFiles(train=(Path("labels.slp"),), validation=()),
        Path("/runs/r1"),
        head="centroid",
        backbone="unet",
        max_epochs=30,
        seed=7,
        validation_fraction=0.25,
        base_weights=None,
        run_name="model",
        settings=SleapTrainSettings(rotation=90),
    )
    params = TrainSleapParams.model_validate(
        {
            "labels": "labels.slp",
            "head": "centroid",
            "rotation": 90,
            "sleap_overrides": {"data_config.use_augmentations_train": False},
        }
    )

    assert params.sleap_overrides == {"data_config.use_augmentations_train": False}
    effective = effective_train_config(
        JSON_OBJECT.validate_python(document), params.sleap_overrides or {}
    )
    assert dotted_values(effective)["data_config.use_augmentations_train"] is False
    assert dotted_values(effective)[f"{_AUGMENTATION}.rotation_max"] == 90


_STRIDE_KEYS: Final = "model_config.head_configs.{head}.{section}.output_stride"


@pytest.mark.parametrize(
    ("head", "output_stride", "max_stride", "strides"),
    [
        ("centroid", 2, None, {"confmaps": 2}),
        ("centered_instance", 4, None, {"confmaps": 4}),
        ("single_instance", 2, None, {"confmaps": 2}),
        ("bottomup", 4, None, {"confmaps": 4, "pafs": 8}),
        ("multi_class_bottomup", 2, 8, {"confmaps": 2, "class_maps": 4}),
        ("multi_class_topdown", 2, 16, {"confmaps": 2, "class_vectors": 16}),
        ("multi_class_topdown", 2, 32, {"confmaps": 2, "class_vectors": 32}),
        ("multi_class_topdown", 2, None, {"confmaps": 2, "class_vectors": 2}),
    ],
)
def test_a_stated_output_stride_writes_the_backbone_and_each_head_section(
    head: SleapHead,
    output_stride: int,
    max_stride: int | None,
    strides: dict[str, int],
) -> None:
    values = _settings_document(
        head,
        "unet",
        SleapTrainSettings(output_stride=output_stride, max_stride=max_stride),
    )

    assert values[f"{_UNET}.output_stride"] == output_stride
    for section, stride in strides.items():
        key = _STRIDE_KEYS.format(head=head, section=section)
        assert values[key] == stride
    written = {key for key in values if key.endswith(".output_stride")}
    assert len(written) == len(strides) + 1


def test_a_max_stride_override_below_the_default_governs_the_class_vectors() -> None:
    """sleap-nn raises the backbone's max_stride to the largest head stride."""
    document = sleap_train_config(
        SleapLabelFiles(train=(Path("labels.slp"),), validation=()),
        Path("/runs/r1"),
        head="multi_class_topdown",
        backbone="unet",
        max_epochs=30,
        seed=7,
        validation_fraction=0.25,
        base_weights=None,
        run_name="model",
        settings=SleapTrainSettings(output_stride=2),
    )

    effective = dotted_values(
        effective_train_config(
            JSON_OBJECT.validate_python(document), {f"{_UNET}.max_stride": 8}
        )
    )

    assert effective[f"{_UNET}.max_stride"] == 8
    class_vectors = effective[
        "model_config.head_configs.multi_class_topdown.class_vectors.output_stride"
    ]
    assert isinstance(class_vectors, int)
    assert class_vectors <= 8


def test_an_output_stride_above_the_derived_max_stride_of_convnext_is_refused() -> None:
    match = r"output_stride=64 exceeds max_stride=32\."
    with pytest.raises(ValidationError, match=match):
        _ = TrainSleapParams.model_validate(
            {
                "labels": "labels.slp",
                "head": "centroid",
                "backbone": "convnext",
                "output_stride": 64,
            }
        )
    with pytest.raises(ValueError, match=match):
        _ = _settings_document(
            "centroid", "convnext", SleapTrainSettings(output_stride=64)
        )


def test_an_unset_output_stride_and_filters_rate_write_no_key() -> None:
    values = _settings_document("bottomup", "unet", SleapTrainSettings())

    assert not [key for key in values if key.endswith(".output_stride")]
    assert f"{_UNET}.filters_rate" not in values


def test_a_stated_filters_rate_writes_the_backbone_key() -> None:
    values = _settings_document(
        "centroid", "unet", SleapTrainSettings(filters_rate=1.5)
    )

    assert values[f"{_UNET}.filters_rate"] == 1.5


def test_an_embedding_document_writes_the_filters_rate_it_is_given() -> None:
    values = _settings_document(
        "embedding", "unet", SleapTrainSettings(filters_rate=1.5)
    )

    assert values[f"{_UNET}.filters_rate"] == 1.5
    assert values[f"{_UNET}.output_stride"] == 16


@pytest.mark.parametrize(
    "fields", [{"rotation": -1.0}, {"rotation": 181.0}, {"filters_rate": 0.0}]
)
def test_an_out_of_range_rotation_or_filters_rate_is_refused_at_submit(
    fields: dict[str, object],
) -> None:
    with pytest.raises(ValidationError, match=next(iter(fields))):
        _ = TrainSleapParams.model_validate(
            {"labels": "labels.slp", "head": "centered_instance", **fields}
        )


def test_an_output_stride_below_one_is_refused_at_submit() -> None:
    with pytest.raises(ValidationError, match="output_stride"):
        _ = TrainSleapParams.model_validate(
            {"labels": "labels.slp", "head": "centroid", "output_stride": 0}
        )


def test_a_request_without_a_head_is_refused_naming_the_choice() -> None:
    with pytest.raises(ValidationError) as refused:
        _ = TrainSleapParams.model_validate({"labels": "labels.slp"})

    message = str(refused.value)
    for named in (
        "single_instance",
        "centroid",
        "centered_instance",
        "bottomup",
        "suggested_sleap_heads",
    ):
        assert named in message
    assert "Field required" not in message


def test_a_stated_head_validates() -> None:
    params = TrainSleapParams.model_validate(
        {"labels": "labels.slp", "head": "centroid"}
    )

    assert params.head == "centroid"


@pytest.mark.parametrize(
    ("count", "heads"),
    [
        (0, ("single_instance",)),
        (1, ("single_instance",)),
        (2, ("centroid", "centered_instance")),
        (9, ("centroid", "centered_instance")),
    ],
)
def test_the_suggested_heads_follow_the_most_animals_on_one_frame(
    count: int, heads: tuple[SleapHead, ...]
) -> None:
    assert suggested_sleap_heads(count) == heads


def test_a_negative_animal_count_has_no_suggested_heads() -> None:
    with pytest.raises(ValueError, match="-1"):
        _ = suggested_sleap_heads(-1)


def test_a_narrowed_model_without_a_head_validates() -> None:
    narrowed = narrowed_params(TrainSleapParams, {"head"})

    params = narrowed.model_validate({"labels": "labels.slp"})

    assert not hasattr(params, "head")


def test_a_subclass_that_defaults_the_head_validates_without_one() -> None:
    class DefaultedHead(TrainSleapParams):
        head: SleapHead = "centroid"

    params = DefaultedHead.model_validate({"labels": "labels.slp"})

    assert params.head == "centroid"
    with pytest.raises(ValidationError, match="train-sleap needs a head"):
        _ = TrainSleapParams.model_validate({"labels": "labels.slp"})


_UNET: Final = "model_config.backbone_config.unet"
_CONVNEXT: Final = "model_config.backbone_config.convnext"


@pytest.mark.parametrize(
    ("fields", "field", "key"),
    [
        ({"input_scale": 0.5}, "input_scale", "data_config.preprocessing.scale"),
        ({"filters": 16}, "filters", f"{_UNET}.filters"),
        (
            {"batch_size": 8},
            "batch_size",
            "trainer_config.train_data_loader.batch_size",
        ),
        (
            {"batch_size": 8},
            "batch_size",
            "trainer_config.val_data_loader.batch_size",
        ),
        (
            {"backbone": "convnext", "backbone_size": "small"},
            "backbone_size",
            f"{_CONVNEXT}.model_type",
        ),
        (
            {"backbone": "convnext", "pretrained_backbone": True},
            "pretrained_backbone",
            f"{_CONVNEXT}.pre_trained_weights",
        ),
        (
            {"backbone": "convnext", "stem_stride": 2},
            "stem_stride",
            f"{_CONVNEXT}.stem_patch_stride",
        ),
        ({"max_stride": 32}, "max_stride", f"{_UNET}.max_stride"),
        ({"filters_rate": 1.5}, "filters_rate", f"{_UNET}.filters_rate"),
        (
            {"rotation": 90},
            "rotation",
            "data_config.augmentation_config.geometric.rotation_min",
        ),
        (
            {"rotation": 90},
            "rotation",
            "data_config.augmentation_config.geometric.rotation_max",
        ),
        ({"output_stride": 4}, "output_stride", f"{_UNET}.output_stride"),
        (
            {"output_stride": 4},
            "output_stride",
            "model_config.head_configs.centered_instance.confmaps.output_stride",
        ),
        (
            {"head": "embedding", "max_stride": 16},
            "max_stride",
            f"{_UNET}.output_stride",
        ),
        (
            {"head": "embedding", "max_stride": 16},
            "max_stride",
            "model_config.head_configs.embedding.embedding.output_stride",
        ),
        ({"optimizer": "Adam"}, "optimizer", "trainer_config.optimizer_name"),
        ({"learning_rate": 1e-3}, "learning_rate", "trainer_config.optimizer.lr"),
        (
            {"ensure_grayscale": True},
            "ensure_grayscale",
            "data_config.preprocessing.ensure_grayscale",
        ),
        ({"cache_images": True}, "cache_images", "data_config.data_pipeline_fw"),
    ],
)
@pytest.mark.parametrize("form", ["", "+", "++", "~"])
def test_an_override_of_a_key_a_set_field_writes_is_refused_naming_the_field(
    fields: dict[str, object], field: str, key: str, form: str
) -> None:
    with pytest.raises(ValidationError, match=f"sleap_overrides.*{key}.*{field}"):
        _ = TrainSleapParams.model_validate(
            {
                "labels": "labels.slp",
                "head": "centered_instance",
                **fields,
                "sleap_overrides": {f"{form}{key}": 1},
            }
        )


@pytest.mark.parametrize(
    ("fields", "field", "key"),
    [
        ({"rotation": 90}, "rotation", _AUGMENTATION),
        ({"rotation": 90}, "rotation", "data_config.augmentation_config"),
        (
            {"output_stride": 4},
            "output_stride",
            "model_config.head_configs.centered_instance.confmaps",
        ),
    ],
)
def test_an_override_of_a_section_holding_a_set_field_is_refused(
    fields: dict[str, object], field: str, key: str
) -> None:
    with pytest.raises(ValidationError, match=f"sleap_overrides.*{key}.*{field}"):
        _ = TrainSleapParams.model_validate(
            {
                "labels": "labels.slp",
                "head": "centered_instance",
                **fields,
                "sleap_overrides": {key: {}},
            }
        )


def test_an_override_of_use_augmentations_train_beside_a_rotation_is_accepted() -> None:
    params = TrainSleapParams.model_validate(
        {
            "labels": "labels.slp",
            "head": "centered_instance",
            "rotation": 90,
            "sleap_overrides": {"data_config.use_augmentations_train": False},
        }
    )

    assert params.rotation == 90


@pytest.mark.parametrize(
    ("overrides", "unset_field"),
    [
        ({"data_config.preprocessing.scale": 0.25}, "input_scale"),
        ({f"{_UNET}.filters": 24}, "filters"),
        ({f"{_UNET}.filters_rate": 1.5}, "filters_rate"),
        (
            {f"{_AUGMENTATION}.rotation_max": 45.0},
            "rotation",
        ),
        ({"trainer_config.optimizer.lr": 5e-4}, "learning_rate"),
        ({"trainer_config.train_data_loader.batch_size": 8}, "batch_size"),
        ({"data_config.preprocessing.ensure_grayscale": True}, "ensure_grayscale"),
    ],
)
def test_an_override_of_a_key_whose_field_is_unset_is_accepted(
    overrides: dict[str, JsonValue], unset_field: str
) -> None:
    params = TrainSleapParams.model_validate(
        {
            "labels": "labels.slp",
            "head": "centered_instance",
            "sleap_overrides": overrides,
        }
    )

    assert getattr(params, unset_field) is None
    assert params.sleap_overrides == overrides


_PROFILE_ROWS: Final[dict[SleapHead, dict[str, float]]] = {
    "centroid": {
        "input_scale": 0.5,
        "filters": 16,
        "filters_rate": 2.0,
        "max_stride": 16,
        "output_stride": 2,
    },
    "centered_instance": {
        "input_scale": 1.0,
        "filters": 24,
        "filters_rate": 2.0,
        "max_stride": 16,
        "output_stride": 4,
    },
    "single_instance": {
        "input_scale": 1.0,
        "filters": 16,
        "filters_rate": 2.0,
        "max_stride": 16,
        "output_stride": 2,
    },
    "bottomup": {
        "input_scale": 1.0,
        "filters": 16,
        "filters_rate": 2.0,
        "max_stride": 32,
        "output_stride": 4,
    },
    "multi_class_bottomup": {
        "input_scale": 1.0,
        "filters": 16,
        "filters_rate": 1.5,
        "max_stride": 8,
        "output_stride": 2,
    },
    "multi_class_topdown": {
        "input_scale": 1.0,
        "filters": 16,
        "filters_rate": 1.5,
        "max_stride": 16,
        "output_stride": 2,
    },
}
"""SLEAP's shipped profile of each pose head, field by field."""

_FILLED_FIELDS: Final = (
    "input_scale",
    "filters",
    "filters_rate",
    "max_stride",
    "output_stride",
    "rotation",
)


def _validated(head: SleapHead, **fields: object) -> TrainSleapParams:
    return TrainSleapParams.model_validate(
        {"labels": "labels.slp", "head": head, **fields}
    )


def _filled(params: TrainSleapParams) -> dict[str, object]:
    return {name: getattr(params, name) for name in _FILLED_FIELDS}


@pytest.mark.parametrize("head", _POSE_HEADS)
def test_a_pose_head_on_unet_fills_its_profile_row(head: SleapHead) -> None:
    assert _filled(_validated(head)) == {**_PROFILE_ROWS[head], "rotation": 180}


def test_the_profile_table_holds_one_row_per_pose_head() -> None:
    table = SLEAP_PROFILE_SETTINGS
    assert set(table) == set(_POSE_HEADS)
    for head, row in _PROFILE_ROWS.items():
        assert dataclasses.asdict(table[head]) == {**row, "rotation": 180}


def test_a_stated_field_is_kept_and_the_others_still_fill() -> None:
    params = _validated("centered_instance", filters=32, rotation=45)

    assert params.filters == 32
    assert params.rotation == 45
    assert params.max_stride == 16
    assert params.output_stride == 4
    assert params.input_scale == 1.0


@pytest.mark.parametrize(
    ("key", "field"),
    [
        (f"{_AUGMENTATION}.rotation_min", "rotation"),
        (f"{_AUGMENTATION}.rotation_max", "rotation"),
        (_AUGMENTATION, "rotation"),
        ("data_config.augmentation_config", "rotation"),
        ("data_config.preprocessing.scale", "input_scale"),
        ("data_config.preprocessing", "input_scale"),
        (f"{_UNET}.filters", "filters"),
        (f"{_UNET}.filters_rate", "filters_rate"),
        (f"{_UNET}.max_stride", "max_stride"),
        ("model_config.head_configs.centered_instance.confmaps", "output_stride"),
    ],
)
def test_an_override_naming_a_field_leaves_it_unset(key: str, field: str) -> None:
    overrides: dict[str, JsonValue] = {key: 8 if field == "max_stride" else 1}
    params = _validated("centered_instance", sleap_overrides=overrides)

    assert getattr(params, field) is None
    assert params.sleap_overrides == overrides


@pytest.mark.parametrize(
    ("overrides", "assignment"),
    [
        (
            {f"{_AUGMENTATION}.rotation_max": 45.0},
            f"+{_AUGMENTATION}.rotation_max=45.0",
        ),
        (
            {"data_config.preprocessing.scale": 0.25},
            "+data_config.preprocessing.scale=0.25",
        ),
    ],
)
def test_an_override_naming_a_field_reaches_the_document(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, JsonValue],
    assignment: str,
) -> None:
    argv = _run_and_capture(tmp_path, monkeypatch, {"sleap_overrides": overrides})

    assert assignment in _assignments(argv)
    values = dotted_values(_written_config(argv))
    assert not set(overrides) & set(values)
    assert values[f"{_UNET}.filters"] == 24


def test_an_override_of_use_augmentations_train_reaches_the_document_and_rotation_fills(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    argv = _run_and_capture(
        tmp_path,
        monkeypatch,
        {"sleap_overrides": {"data_config.use_augmentations_train": False}},
    )

    assert "data_config.use_augmentations_train=false" in _assignments(argv)
    values = dotted_values(_written_config(argv))
    assert values[f"{_AUGMENTATION}.rotation_min"] == -180
    assert values[f"{_AUGMENTATION}.rotation_max"] == 180


@pytest.mark.parametrize("backbone", ["convnext", "swint"])
def test_a_hierarchical_backbone_fills_only_rotation_and_input_scale(
    backbone: SleapBackbone,
) -> None:
    params = TrainSleapParams.model_validate(
        {"labels": "labels.slp", "head": "centroid", "backbone": backbone}
    )

    assert _filled(params) == {
        "input_scale": 0.5,
        "filters": None,
        "filters_rate": None,
        "max_stride": None,
        "output_stride": None,
        "rotation": 180,
    }


def test_a_fine_tune_fills_only_its_rotation_and_keeps_the_rest_unset() -> None:
    params = _validated("bottomup", base_model="train-sleap.0.3-0123456789")

    assert _filled(params) == {
        "input_scale": None,
        "filters": None,
        "filters_rate": None,
        "max_stride": None,
        "output_stride": None,
        "rotation": 180,
    }


@pytest.mark.parametrize("head", _POSE_HEADS)
def test_the_document_of_each_pose_head_writes_its_rotation_and_strides(
    head: SleapHead,
) -> None:
    params = _validated(head)
    values = _settings_document(head, "unet", params.train_settings())

    assert values[f"{_AUGMENTATION}.rotation_min"] == -180
    assert values[f"{_AUGMENTATION}.rotation_max"] == 180
    assert values["data_config.use_augmentations_train"] is True
    stride = _PROFILE_ROWS[head]["output_stride"]
    assert values[f"{_UNET}.output_stride"] == stride
    assert values[_STRIDE_KEYS.format(head=head, section="confmaps")] == stride
    assert values[f"{_UNET}.max_stride"] == _PROFILE_ROWS[head]["max_stride"]
    others = {
        "bottomup": ("pafs", 2 * stride),
        "multi_class_bottomup": ("class_maps", 2 * stride),
        "multi_class_topdown": ("class_vectors", 16),
    }
    if head in others:
        section, expected = others[head]
        assert values[_STRIDE_KEYS.format(head=head, section=section)] == expected


def test_the_embedding_head_fills_nothing_and_keeps_its_augmentation() -> None:
    params = _validated("embedding")

    assert set(_filled(params).values()) == {None}
    values = _settings_document("embedding", "unet", params.train_settings())
    assert values[f"{_AUGMENTATION}.rotation_min"] == -10
    assert values[f"{_AUGMENTATION}.rotation_max"] == 10
    assert values[f"{_UNET}.output_stride"] == 16
    assert "input_scale" not in params.identity_dump()
    assert "rotation" not in params.identity_dump()


@pytest.mark.parametrize("head", _POSE_HEADS)
def test_a_request_equal_to_its_row_and_one_leaving_it_unset_name_one_run(
    head: SleapHead,
) -> None:
    unset = _validated(head)
    stated = _validated(head, **{**_PROFILE_ROWS[head], "rotation": 180})

    assert stated.identity_dump() == unset.identity_dump()
    assert train_run_id(
        "train-sleap", "0.3", stated, "fingerprint", "base"
    ) == train_run_id("train-sleap", "0.3", unset, "fingerprint", "base")


@pytest.mark.parametrize("head", ["centroid", "bottomup", "multi_class_topdown"])
def test_an_override_of_max_stride_leaves_only_it_unset_and_the_strides_fit(
    head: SleapHead,
) -> None:
    """sleap-nn raises ``max_stride`` to the largest head stride, so the
    document's section strides must stay within the override's."""
    params = _validated(head, sleap_overrides={f"{_UNET}.max_stride": 32})
    document = sleap_train_config(
        SleapLabelFiles(train=(Path("labels.slp"),), validation=()),
        Path("/runs/r1"),
        head=head,
        backbone="unet",
        max_epochs=30,
        seed=7,
        validation_fraction=0.25,
        base_weights=None,
        run_name="model",
        settings=params.train_settings(),
    )

    effective = dotted_values(
        effective_train_config(
            JSON_OBJECT.validate_python(document), params.sleap_overrides or {}
        )
    )

    assert params.max_stride is None
    assert params.output_stride == _PROFILE_ROWS[head]["output_stride"]
    assert effective[f"{_UNET}.max_stride"] == 32
    strides = [
        value for key, value in effective.items() if key.endswith(".output_stride")
    ]
    assert strides
    assert all(isinstance(value, int) and value <= 32 for value in strides)


@pytest.mark.parametrize(
    ("head", "max_stride", "section", "stride"),
    [("bottomup", 4, "pafs", 8), ("multi_class_bottomup", 1, "class_maps", 4)],
)
def test_an_override_of_max_stride_below_the_filled_sections_is_refused(
    head: SleapHead, max_stride: int, section: str, stride: int
) -> None:
    output_stride = stride // 2
    match = (
        f"output_stride={output_stride} gives the {section} section a stride of "
        f"{stride}, above the max_stride={max_stride} that sleap_overrides sets, "
        "and sleap-nn would raise max_stride to it. State a lower output_stride, "
        "or raise max_stride in sleap_overrides."
    )
    with pytest.raises(ValidationError, match=re.escape(match)):
        _ = _validated(head, sleap_overrides={f"+{_UNET}.max_stride": max_stride})


@pytest.mark.parametrize(
    "key",
    [
        "model_config.head_configs.bottomup.confmaps.output_stride",
        "model_config.head_configs.bottomup.pafs.output_stride",
    ],
)
def test_an_override_of_an_output_stride_leaves_only_it_unset(key: str) -> None:
    params = _validated("bottomup", sleap_overrides={key: 8})

    assert params.output_stride is None
    assert params.max_stride == 32


@pytest.mark.parametrize(
    ("overrides", "path"),
    [
        (
            {"model_config.head_configs.bottomup.pafs.output_stride": 64},
            "model_config.head_configs.bottomup.pafs.output_stride",
        ),
        (
            {"model_config.head_configs.bottomup.pafs": {"output_stride": 64}},
            "model_config.head_configs.bottomup.pafs.output_stride",
        ),
    ],
)
def test_an_override_of_an_output_stride_above_the_max_stride_is_refused(
    overrides: dict[str, JsonValue], path: str
) -> None:
    match = (
        f"sleap_overrides sets {path} to 64, above max_stride=32, and sleap-nn "
        "would raise max_stride to it. Lower it, or state a higher max_stride."
    )
    with pytest.raises(ValidationError, match=re.escape(match)):
        _ = _validated("bottomup", sleap_overrides=overrides)


@pytest.mark.parametrize("value", [2, 64, "${x}"])
@pytest.mark.parametrize("form", ["", "+"])
def test_an_override_of_the_backbone_output_stride_is_refused_whatever_its_value(
    form: str, value: JsonValue
) -> None:
    path = f"{_UNET}.output_stride"
    match = (
        f"sleap_overrides sets {path}, which sleap-nn replaces with the smallest "
        "head-section stride, so it is ignored. Set output_stride instead."
    )
    with pytest.raises(ValidationError, match=re.escape(match)):
        _ = _validated("bottomup", sleap_overrides={f"{form}{path}": value})


def test_an_override_of_a_stride_that_is_not_an_integer_gives_no_verdict() -> None:
    params = _validated("bottomup", sleap_overrides={f"{_UNET}.max_stride": "${x}"})

    assert params.max_stride is None
    assert params.output_stride == 4


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        (
            {"head": "bottomup", "max_stride": 4},
            "output_stride=4 gives the pafs section a stride of 8, above "
            "max_stride=4, and sleap-nn would raise max_stride to it. Lower "
            "output_stride or raise max_stride.",
        ),
        (
            {"head": "bottomup", "output_stride": 32},
            "output_stride=32 gives the pafs section a stride of 64, above "
            "max_stride=32, and sleap-nn would raise max_stride to it. Lower "
            "output_stride or raise max_stride.",
        ),
        (
            {"head": "bottomup", "max_stride": 4, "output_stride": 4},
            "output_stride=4 gives the pafs section a stride of 8, above "
            "max_stride=4, and sleap-nn would raise max_stride to it.",
        ),
        (
            {"head": "multi_class_bottomup", "max_stride": 2, "output_stride": 2},
            "output_stride=2 gives the class_maps section a stride of 4, above "
            "max_stride=2, and sleap-nn would raise max_stride to it.",
        ),
        (
            {
                "head": "bottomup",
                "backbone": "convnext",
                "stem_stride": 2,
                "output_stride": 32,
            },
            "output_stride=32 gives the pafs section a stride of 64, above "
            "max_stride=32, and sleap-nn would raise max_stride to it.",
        ),
    ],
)
def test_a_head_section_above_the_max_stride_is_refused_naming_it(
    fields: dict[str, object], match: str
) -> None:
    with pytest.raises(ValidationError, match=re.escape(match)):
        _ = TrainSleapParams.model_validate({"labels": "labels.slp", **fields})


def test_a_head_section_at_the_max_stride_validates() -> None:
    params = _validated("bottomup", max_stride=8, output_stride=4)

    assert (params.max_stride, params.output_stride) == (8, 4)


def test_a_document_builder_refuses_a_head_section_above_the_max_stride() -> None:
    with pytest.raises(ValueError, match="gives the pafs section a stride of 8"):
        _ = _settings_document(
            "bottomup", "unet", SleapTrainSettings(max_stride=4, output_stride=4)
        )


@pytest.mark.parametrize(
    ("name", "key", "expected"),
    [
        ("rotation", f"{_AUGMENTATION}.rotation_min", True),
        ("rotation", f"+{_AUGMENTATION}.rotation_max", True),
        ("rotation", _AUGMENTATION, True),
        ("rotation", "data_config", True),
        ("rotation", "data_config.use_augmentations_train", False),
        ("rotation", "data_config.preprocessing.scale", False),
        ("input_scale", "data_config.preprocessing", True),
        ("input_scale", "data_config.preprocessing.crop_size", False),
        ("max_stride", f"{_UNET}.max_stride", True),
        ("max_stride", f"{_UNET}.output_stride", False),
        ("output_stride", "model_config.head_configs.bottomup.pafs", True),
        ("output_stride", "model_config.head_configs.centroid.confmaps", False),
    ],
)
def test_the_collision_rule_restricted_to_one_setting_decides_what_an_override_names(
    name: str, key: str, expected: bool
) -> None:
    named = sleap_override_names_setting(
        {key: 1}, name, head="bottomup", backbone="unet"
    )

    assert named is expected


@pytest.mark.parametrize(
    ("key", "named"),
    [
        ("trainer_config.max_epochs", "max_epochs"),
        ("trainer_config.seed", "seed"),
        ("data_config.validation_fraction", "validation_fraction"),
        ("data_config.train_labels_path", "labels"),
        ("data_config.val_labels_path", "labels"),
        ("trainer_config.ckpt_dir", "run root"),
        ("trainer_config.run_name", "run root"),
        ("trainer_config.save_ckpt", "checkpoint"),
        ("model_config.backbone_config", "backbone"),
        ("model_config.head_configs", "head"),
        ("trainer_config", "trainer_config.max_epochs"),
        ("data_config", "data_config.train_labels_path"),
        ("model_config", "model_config.backbone_config"),
        (f"{_UNET}", "backbone"),
        ("model_config.head_configs.centered_instance", "head"),
        (f"{_CONVNEXT}.model_type", "backbone"),
        ("model_config.head_configs.bottomup.confmaps", "head"),
    ],
)
@pytest.mark.parametrize("form", ["", "+", "++", "~"])
def test_an_override_of_a_path_the_op_always_sets_is_refused(
    key: str, named: str, form: str
) -> None:
    with pytest.raises(ValidationError) as caught:
        _ = TrainSleapParams.model_validate(
            {
                "labels": "labels.slp",
                "head": "centered_instance",
                "sleap_overrides": {f"{form}{key}": 1},
            }
        )

    assert f"sleap_overrides may not set {form}{key}" in str(caught.value)
    assert named in str(caught.value)


@pytest.mark.parametrize(
    "overrides",
    [
        {"trainer_config": {"max_epochs": 500}},
        {"data_config.train_labels_path": ["other.slp"]},
        {"++trainer_config.max_epochs": 500},
    ],
)
def test_an_override_of_epochs_labels_or_a_whole_section_is_refused(
    overrides: dict[str, JsonValue],
) -> None:
    with pytest.raises(ValidationError, match="sleap_overrides may not set"):
        _ = TrainSleapParams.model_validate(
            {
                "labels": "labels.slp",
                "head": "centered_instance",
                "sleap_overrides": overrides,
            }
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"model_config.pretrained_backbone_weights": "w.ckpt"},
        {"model_config.pretrained_head_weights": "w.ckpt"},
        {"trainer_config.trainer_accelerator": "mps"},
        {"trainer_config.trainer_device_indices": [1]},
        {"data_config.preprocessing.ensure_rgb": True},
        {f"{_UNET}.up_blocks": 3},
        {"model_config.head_configs.centered_instance.confmaps.sigma": 2.5},
        {"trainer_config.eval.enabled": True},
        {"+trainer_config.profiler": "simple"},
    ],
)
def test_an_override_the_op_leaves_to_the_bag_is_accepted(
    overrides: dict[str, JsonValue],
) -> None:
    params = TrainSleapParams.model_validate(
        {
            "labels": "labels.slp",
            "head": "centered_instance",
            "backbone": "unet",
            "sleap_overrides": overrides,
        }
    )

    assert params.sleap_overrides == overrides


def test_a_key_inside_the_typed_backbone_section_is_accepted() -> None:
    overrides: dict[str, JsonValue] = {f"{_CONVNEXT}.depths": [3, 3, 9, 3]}

    params = TrainSleapParams.model_validate(
        {
            "labels": "labels.slp",
            "head": "centered_instance",
            "backbone": "convnext",
            "sleap_overrides": overrides,
        }
    )

    assert params.sleap_overrides == overrides


def test_a_key_naming_another_backbone_than_the_typed_one_is_refused() -> None:
    with pytest.raises(ValidationError, match=r"convnext.*backbone"):
        _ = TrainSleapParams.model_validate(
            {
                "labels": "labels.slp",
                "head": "centered_instance",
                "backbone": "unet",
                "sleap_overrides": {f"{_CONVNEXT}.depths": [3, 3, 9, 3]},
            }
        )


def test_a_key_naming_another_head_than_the_typed_one_is_refused() -> None:
    with pytest.raises(ValidationError, match=r"bottomup.*head"):
        _ = TrainSleapParams.model_validate(
            {
                "labels": "labels.slp",
                "head": "centroid",
                "sleap_overrides": {"model_config.head_configs.bottomup.pafs": {}},
            }
        )


def test_a_narrowed_model_still_refuses_the_paths_it_does_not_decide() -> None:
    narrowed = narrowed_params(TrainSleapParams, {"head", "backbone", "seed"})

    with pytest.raises(ValidationError, match="may not set"):
        _ = narrowed.model_validate(
            {
                "labels": "labels.slp",
                "sleap_overrides": {"trainer_config.seed": 1},
            }
        )
    params = narrowed.model_validate(
        {
            "labels": "labels.slp",
            "sleap_overrides": {f"{_CONVNEXT}.depths": [3, 3, 9, 3]},
        }
    )
    assert params.sleap_overrides is not None


@pytest.mark.parametrize(
    "fields", [{"input_scale": 0.0}, {"input_scale": -1.0}, {"filters": 0}]
)
def test_a_non_positive_resolution_or_width_is_refused_at_submit(
    fields: dict[str, object],
) -> None:
    with pytest.raises(ValidationError, match=next(iter(fields))):
        _ = TrainSleapParams.model_validate(
            {"labels": "labels.slp", "head": "centered_instance", **fields}
        )


def test_resolution_and_width_enter_the_run_id_only_when_set(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds", save=False)
    labels = tmp_path / "labels.slp"
    _ = labels.write_bytes(b"slp")
    op = TrainSleapOp()

    def run_id(**fields: object) -> str:
        params = TrainSleapParams.model_validate(
            {"labels": str(labels), "head": "centered_instance", **fields}
        )
        return op.plan_identity(ds, params, ds.resolve_scope(None)).run_id

    assert run_id(input_scale=0.5) != run_id()
    assert run_id(input_scale=0.5) != run_id(input_scale=0.25)
    assert run_id(filters=16) != run_id()
    assert run_id(filters=16) != run_id(filters=24)
    assert run_id(input_scale=0.5, filters=16) != run_id(filters=16)


def test_a_pose_run_that_sets_no_profile_field_names_the_run_of_its_row() -> None:
    """The run id of ``centered_instance`` at its profile settings, pinned."""
    params = TrainSleapParams.model_validate(
        {
            "labels": "labels/session.slp",
            "head": "centered_instance",
            "max_epochs": 10,
            "batch_size": 8,
        }
    )

    dumped = params.identity_dump()
    assert dumped["input_scale"] == 1.0
    assert dumped["filters"] == 24
    assert dumped["rotation"] == 180
    assert (
        train_run_id("train-sleap", "0.3", params, "fingerprint", "base")
        == "train-sleap.0.3-bdfb7ce498"
    )


def test_a_run_writes_its_resolution_and_width_into_the_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    argv = _run_and_capture(tmp_path, monkeypatch, {"input_scale": 0.5, "filters": 16})

    values = dotted_values(_written_config(argv))
    assert values["data_config.preprocessing.scale"] == 0.5
    assert values["model_config.backbone_config.unet.filters"] == 16


def test_an_embedding_run_writes_the_measured_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, labels, seen = _embedding_setup(tmp_path, monkeypatch)
    params = {**_embedding_params(labels), "backbone": "convnext"}
    _ = run_op(ds, "train-sleap", params)
    values = dotted_values(_written_config(seen[0]))
    assert {key: values.get(key) for key in _EMBEDDING_TRIAL_VALUES} == (
        _EMBEDDING_TRIAL_VALUES
    )


def test_a_set_field_reaches_the_written_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, labels, seen = _embedding_setup(tmp_path, monkeypatch)
    params = {**_embedding_params(labels), "batch_size": 32, "learning_rate": 5e-5}
    _ = run_op(ds, "train-sleap", params)
    values = dotted_values(_written_config(seen[0]))
    assert values["trainer_config.train_data_loader.batch_size"] == 32
    assert values["trainer_config.optimizer.lr"] == 5e-5


def test_an_override_of_a_written_setting_is_assigned_bare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """sleap_overrides still apply last, over the written settings."""
    ds, labels, seen = _embedding_setup(tmp_path, monkeypatch)
    _ = run_op(
        ds,
        "train-sleap",
        _embedding_params(labels, {"trainer_config.train_data_loader.batch_size": 8}),
    )
    assert "trainer_config.train_data_loader.batch_size=8" in _assignments(seen[0])


def test_the_settings_enter_the_run_id(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds", save=False)
    labels = tmp_path / "labels.slp"
    _ = labels.write_bytes(b"slp")
    op = TrainSleapOp()

    def run_id(**fields: object) -> str:
        params = TrainSleapParams.model_validate(
            {"labels": str(labels), "head": "centered_instance", **fields}
        )
        return op.plan_identity(ds, params, ds.resolve_scope(None)).run_id

    assert run_id() != run_id(batch_size=8)


# --- embedding refusals -----------------------------------------------------

_OBJECTIVE: Final = f"{_EMBEDDING_LEAF}.objective"
_DECLARATION: Final = "data_config.identity.track_names_are_global"
_PREPARE_TRAINING_DATA: Final = "prepare-training-data"


def _preparation(
    ds: Dataset, kind: str, *, track_by: str = "", validation: bool = True
) -> str:
    """Record a *kind* run that wrote ``labels.slp``, and return its run id.

    The row holds the cells that train-sleap reads: where the labels are and,
    for a ``prepare-training-data`` run, how its tracks were named.
    """
    run_id = f"{kind}.0.1-0123456789"
    root = model_run_root(ds, kind, run_id)
    root.mkdir(parents=True)
    labels = root / "labels.slp"
    _ = labels.write_bytes(b"slp")
    if validation:
        _ = (root / "labels.val.slp").write_bytes(b"validation slp")
    _ = model_index_path(ds, kind).write_text(
        "run_id,artifact_path,track_by\n"
        f"{run_id},{ds.relative_to_root(labels)},{track_by}\n"
    )
    return run_id


def _shard_preparation(ds: Dataset, *, validation_shards: int = 2) -> str:
    """Record a prepare-embedding-data run that wrote a shard directory.

    The directory holds two training shards and *validation_shards*
    validation shards. Returns the run id.
    """
    kind = PREPARE_EMBEDDING_DATA_KIND
    run_id = f"{kind}.0.2-0123456789"
    labels = model_run_root(ds, kind, run_id) / "labels"
    _ = _write_shards(labels / SHARD_TRAIN_DIRECTORY, 2)
    _ = _write_shards(labels / SHARD_VALIDATION_DIRECTORY, validation_shards)
    _ = model_index_path(ds, kind).write_text(
        f"run_id,artifact_path,track_by\n{run_id},{ds.relative_to_root(labels)},\n"
    )
    return run_id


def _write_shards(directory: Path, count: int) -> list[Path]:
    """Write *count* shards of distinct bytes under *directory*."""
    directory.mkdir(parents=True, exist_ok=True)
    shards = [directory / f"shard-{index:05d}.slp" for index in range(count)]
    for index, shard in enumerate(shards):
        _ = shard.write_bytes(f"{directory.name} shard {index}".encode())
    return shards


def _embedding_setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str = PREPARE_EMBEDDING_DATA_KIND,
    *,
    track_by: str = "",
    validation: bool = True,
) -> tuple[Dataset, str, list[list[str]]]:
    """A dataset holding a *kind* preparation, and a faked embedding trainer.

    Returns:
        The dataset, the preparation's run id, and the trainer's argv list.
    """
    ds = make_dataset(tmp_path / "ds", save=False)
    _point_at_sleap(tmp_path, monkeypatch)
    seen = _fake_trainer(monkeypatch, head="embedding")
    run_id = _preparation(ds, kind, track_by=track_by, validation=validation)
    return ds, run_id, seen


def _embedding_params(
    labels: str, overrides: dict[str, JsonValue] | None = None, device: str = "auto"
) -> dict[str, object]:
    return {
        "labels": labels,
        "max_epochs": 1,
        "head": "embedding",
        "sleap_overrides": overrides,
        "device": device,
    }


def _assert_refused(
    ds: Dataset,
    params: dict[str, object],
    seen: list[list[str]],
    match: str,
    *,
    by_plan: bool = True,
) -> None:
    """Assert that the run refuses *params* before any claim, and the plan too.

    A refusal leaves no run root and never reaches the trainer. *by_plan* says
    whether the refusal needs no probe, which ``plan_identity`` raises as well.
    """
    with pytest.raises(ValueError, match=match):
        _ = run_op(ds, "train-sleap", dict(params))
    assert seen == [], "the trainer must not run"
    kind_root = model_index_path(ds, "train-sleap").parent
    assert not kind_root.exists() or not any(kind_root.iterdir())
    if by_plan:
        with pytest.raises(TrainSleapInvalid, match=match):
            _ = TrainSleapOp().plan_identity(
                ds, TrainSleapParams.model_validate(params), ds.resolve_scope(None)
            )


def test_an_older_sleap_nn_is_refused_for_an_embedding_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, labels, seen = _embedding_setup(tmp_path, monkeypatch)
    _ = install_sleap_probe_subprocess(monkeypatch, sleap_nn_version="0.3.4")
    _assert_refused(
        ds, _embedding_params(labels), seen, r"'0\.3\.4'.*0\.3\.5", by_plan=False
    )


def test_a_pose_run_takes_no_release_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, labels, seen = _labels_and_fake_trainer(tmp_path, monkeypatch)
    _ = install_sleap_probe_subprocess(monkeypatch, sleap_nn_version="0.3.1")
    _ = run_op(
        ds,
        "train-sleap",
        {"labels": str(labels), "max_epochs": 1, "head": "centered_instance"},
    )
    assert len(seen) == 1


@pytest.mark.parametrize("version", ["0.4.0", "0.4.0a2", "0.4.0rc1", "0.5.0"])
def test_sleap_nn_0_4_is_refused_before_the_root_is_claimed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str
) -> None:
    ds, labels, seen = _labels_and_fake_trainer(tmp_path, monkeypatch)
    _ = install_sleap_probe_subprocess(monkeypatch, sleap_nn_version=version)
    params: dict[str, object] = {
        "labels": str(labels),
        "max_epochs": 1,
        "head": "centered_instance",
    }

    _assert_refused(ds, params, seen, rf"'{version}'.*0\.4\.0", by_plan=False)


def test_an_embedding_run_is_refused_on_sleap_nn_0_4_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, labels, seen = _embedding_setup(tmp_path, monkeypatch)
    _ = install_sleap_probe_subprocess(monkeypatch, sleap_nn_version="0.4.0a2")

    _assert_refused(
        ds, _embedding_params(labels), seen, r"'0\.4\.0a2'.*0\.4\.0", by_plan=False
    )


def test_global_id_without_the_declaration_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, labels, seen = _embedding_setup(
        tmp_path, monkeypatch, _PREPARE_TRAINING_DATA, track_by="alias"
    )
    _assert_refused(
        ds,
        _embedding_params(labels),
        seen,
        f"{_DECLARATION}.*one individual in every video",
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {f"{_OBJECTIVE}.positives.scope": "global_id"},
        {f"++{_OBJECTIVE}.positives.scope": "global_id"},
        {f"+{_OBJECTIVE}.positives": {"scope": "global_id"}},
        {f"{_OBJECTIVE}.positives": {"scope": "global_id"}},
        {_OBJECTIVE: {"positives": {"scope": "global_id"}}},
        {f"~{_OBJECTIVE}.positives.scope": None},
        {f"~{_OBJECTIVE}.positives": None},
    ],
    ids=["leaf", "++leaf", "+parent", "parent", "objective", "~leaf", "~parent"],
)
def test_every_spelling_of_global_id_needs_the_declaration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, overrides: dict[str, JsonValue]
) -> None:
    """The check reads the document after the overrides, however they reach it.

    A deleted scope takes sleap-nn's default, ``global_id``.
    """
    ds, labels, seen = _embedding_setup(tmp_path, monkeypatch)
    _assert_refused(ds, _embedding_params(labels, overrides), seen, _DECLARATION)


@pytest.mark.parametrize(
    "overrides",
    [
        {f"~{_DECLARATION}": None},
        {"~data_config.identity": None},
        {"data_config.identity": {"track_names_are_global": False}},
    ],
    ids=["~leaf", "~parent", "parent"],
)
def test_a_withdrawn_declaration_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, overrides: dict[str, JsonValue]
) -> None:
    ds, labels, seen = _embedding_setup(
        tmp_path, monkeypatch, _PREPARE_TRAINING_DATA, track_by="alias"
    )
    _assert_refused(ds, _embedding_params(labels, overrides), seen, _DECLARATION)


@pytest.mark.parametrize(
    "overrides",
    [
        {_DECLARATION: True},
        {f"++{_DECLARATION}": True},
        {"data_config.identity": {"track_names_are_global": True}},
        {"+data_config.identity": {"track_names_are_global": True}},
    ],
    ids=["leaf", "++leaf", "parent", "+parent"],
)
def test_global_id_trains_with_the_declaration_and_an_alias_preparation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, overrides: dict[str, JsonValue]
) -> None:
    ds, labels, seen = _embedding_setup(
        tmp_path, monkeypatch, _PREPARE_TRAINING_DATA, track_by="alias"
    )
    _ = run_op(ds, "train-sleap", _embedding_params(labels, overrides))
    assert len(seen) == 1


def test_global_id_on_a_preparation_not_named_by_alias_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run reads a blank ``track_by`` cell as "not alias".

    The plan cannot: a recipe that runs an older preparation again fills the
    cell before training starts. It defers the step under *require_data*, and
    without it leaves the check to the run. The refusal names both readings of
    the blank cell and the run that fills it.
    """
    ds, labels, seen = _embedding_setup(tmp_path, monkeypatch, _PREPARE_TRAINING_DATA)
    params = _embedding_params(labels, {_DECLARATION: True})
    _assert_refused(
        ds,
        params,
        seen,
        r"records no track_by.*before.*recorded.*again with the same params",
        by_plan=False,
    )
    validated = TrainSleapParams.model_validate(params)
    with pytest.raises(IdentityDeferred, match="track_by"):
        _ = TrainSleapOp().plan_identity(ds, validated, ds.resolve_scope(None))
    planned = TrainSleapOp().plan_identity(
        ds, validated, ds.resolve_scope(None), require_data=False
    )
    assert planned.run_id


def test_global_id_on_a_labels_path_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """mosaic cannot read how the tracks of a ``.slp`` were named."""
    ds, _, seen = _embedding_setup(tmp_path, monkeypatch)
    labels = _labels_with_validation(tmp_path)
    _assert_refused(
        ds,
        _embedding_params(str(labels), {_DECLARATION: True}),
        seen,
        'track_by="alias"',
    )


def test_tracklet_on_labels_no_embedding_preparation_cut_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, labels, seen = _embedding_setup(
        tmp_path, monkeypatch, _PREPARE_TRAINING_DATA, track_by="alias"
    )
    overrides: dict[str, JsonValue] = {
        f"{_OBJECTIVE}.positives.scope": "tracklet",
        f"{_OBJECTIVE}.negatives.restrict_same_video": True,
    }
    _assert_refused(
        ds,
        _embedding_params(labels, overrides),
        seen,
        "one SLEAP video per image size",
    )


def test_tracklet_across_videos_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, labels, seen = _embedding_setup(tmp_path, monkeypatch)
    overrides: dict[str, JsonValue] = {
        f"{_OBJECTIVE}.negatives.restrict_same_video": False
    }
    _assert_refused(ds, _embedding_params(labels, overrides), seen, "another window")


def test_tracklet_trains_on_an_embedding_preparation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, labels, seen = _embedding_setup(tmp_path, monkeypatch)
    _ = run_op(ds, "train-sleap", _embedding_params(labels))
    assert len(seen) == 1


def test_aug_view_trains_on_labels_without_tracks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two views of one crop need neither track names nor a second track."""
    ds, _, seen = _embedding_setup(tmp_path, monkeypatch)
    _ = install_sleap_probe_subprocess(monkeypatch, n_tracks=0)
    labels = _labels_with_validation(tmp_path)
    overrides: dict[str, JsonValue] = {f"{_OBJECTIVE}.positives.scope": "aug_view"}
    _ = run_op(ds, "train-sleap", _embedding_params(str(labels), overrides))
    assert len(seen) == 1


def test_one_track_is_refused_for_a_contrastive_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, labels, seen = _embedding_setup(tmp_path, monkeypatch)
    _ = install_sleap_probe_subprocess(monkeypatch, n_tracks=1)
    _assert_refused(ds, _embedding_params(labels), seen, "1 track", by_plan=False)


@pytest.mark.parametrize(
    ("scope", "n_tracks"), [("global_id", 0), ("tracklet", 1), ("global_id", 1)]
)
def test_the_track_count_check(scope: EmbeddingPositiveScope, n_tracks: int) -> None:
    probe = SleapProbeResponse(has_sleap_nn=True, n_tracks=n_tracks)
    with pytest.raises(ValueError, match=f"{n_tracks} track.*two individuals"):
        require_embedding_labels(
            probe, scope=scope, labels_kind=PREPARE_EMBEDDING_DATA_KIND
        )


def test_aug_view_needs_no_tracks() -> None:
    probe = SleapProbeResponse(has_sleap_nn=True, n_tracks=0)
    require_embedding_labels(probe, scope="aug_view", labels_kind="")


def test_an_embedding_run_without_a_validation_file_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A random split puts frames of one track on both sides."""
    ds, labels, seen = _embedding_setup(tmp_path, monkeypatch, validation=False)
    _assert_refused(ds, _embedding_params(labels), seen, "labels.val.slp")


@pytest.mark.parametrize(
    ("overrides", "device"),
    [
        (None, "0,1"),
        ({"++trainer_config.trainer_device_indices": [0, 1]}, "auto"),
        ({"trainer_config.trainer_devices": 2}, "auto"),
        ({"trainer_config.trainer_devices": "auto"}, "auto"),
    ],
    ids=["device", "indices", "devices", "devices-auto"],
)
def test_an_embedding_run_on_more_than_one_device_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, JsonValue] | None,
    device: str,
) -> None:
    ds, labels, seen = _embedding_setup(tmp_path, monkeypatch)
    _assert_refused(
        ds, _embedding_params(labels, overrides, device), seen, "one device"
    )


_SELECT_METRIC: Final = "++trainer_config.eval.select_metric"
_MONITOR: Final = "trainer_config.model_ckpt.monitor"
_MODE: Final = "trainer_config.model_ckpt.mode"


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({_MONITOR: "eval/val/mAP"}, "'eval/val/rank1' with mode 'max'"),
        ({_SELECT_METRIC: "mAP", _MONITOR: "eval/val/auc"}, "'eval/val/mAP'"),
        ({_SELECT_METRIC: "eer", _MODE: "max"}, "'eval/val/eer' with mode 'min'"),
        ({_SELECT_METRIC: "top5"}, "one of rank1, mAP, auc, knn_acc, eer"),
    ],
    ids=["monitor", "monitor-off-select-metric", "mode", "unknown-metric"],
)
def test_a_checkpoint_kept_off_the_selection_metric_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, JsonValue],
    match: str,
) -> None:
    """sleap-nn early-stops on select_metric and keeps the monitor's best."""
    ds, labels, seen = _embedding_setup(tmp_path, monkeypatch)
    _assert_refused(ds, _embedding_params(labels, overrides), seen, match)


@pytest.mark.parametrize(
    "overrides",
    [
        {_SELECT_METRIC: "mAP", _MONITOR: "eval/val/mAP"},
        {_SELECT_METRIC: "eer", _MONITOR: "eval/val/eer", _MODE: "min"},
        {_SELECT_METRIC: "auc", _MONITOR: "val/loss"},
    ],
    ids=["max", "min", "monitor-follows-select-metric"],
)
def test_a_checkpoint_kept_on_the_selection_metric_trains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, overrides: dict[str, JsonValue]
) -> None:
    ds, labels, seen = _embedding_setup(tmp_path, monkeypatch)
    _ = run_op(ds, "train-sleap", _embedding_params(labels, overrides))
    assert len(seen) == 1


@pytest.mark.parametrize(
    ("overrides", "monitor", "mode"),
    [
        (None, "eval/val/rank1", "max"),
        ({_SELECT_METRIC: "mAP"}, "eval/val/mAP", "max"),
        ({_SELECT_METRIC: "eer"}, "eval/val/eer", "min"),
    ],
    ids=["default", "max", "min"],
)
def test_the_written_checkpoint_monitor_follows_the_selection_metric(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, JsonValue] | None,
    monitor: str,
    mode: str,
) -> None:
    """A select_metric set through sleap_overrides also keeps the checkpoint."""
    ds, labels, seen = _embedding_setup(tmp_path, monkeypatch)
    _ = run_op(ds, "train-sleap", _embedding_params(labels, overrides))
    values = dotted_values(_written_config(seen[0]))
    assert values["trainer_config.model_ckpt.monitor"] == monitor
    assert values["trainer_config.model_ckpt.mode"] == mode


def test_an_embedding_run_on_one_cuda_index_trains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, labels, seen = _embedding_setup(tmp_path, monkeypatch)
    _ = run_op(ds, "train-sleap", _embedding_params(labels, device="1"))
    assert len(seen) == 1


@pytest.mark.parametrize(
    "overrides",
    [
        {"+trainer_config.trainer_devices": 1},
        {"~trainer_config.profiler": None},
        {"~trainer_config.trainer_devices": 3},
        {"~trainer_config.trainer_devices": None},
    ],
    ids=["+present", "~absent", "~other-value", "~devices"],
)
def test_an_override_that_hydra_rejects_is_refused_before_the_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, overrides: dict[str, JsonValue]
) -> None:
    ds, labels, seen = _embedding_setup(tmp_path, monkeypatch)
    _assert_refused(ds, _embedding_params(labels, overrides), seen, "Override")


def test_a_pose_run_refuses_an_override_that_hydra_rejects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, labels, seen = _labels_and_fake_trainer(tmp_path, monkeypatch)
    params: dict[str, object] = {
        "labels": str(labels),
        "head": "centered_instance",
        "max_epochs": 1,
        "sleap_overrides": {"+data_config.provider": "LabelsReader"},
    }
    _assert_refused(ds, params, seen, r"\+data_config\.provider")


def test_a_finished_run_records_the_sleap_nn_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Provenance in ``training.json``, which no identifier reads."""
    ds, labels, _ = _labels_and_fake_trainer(tmp_path, monkeypatch)
    _ = install_sleap_probe_subprocess(monkeypatch, sleap_nn_version="0.3.7")

    run_id = run_op(
        ds,
        "train-sleap",
        {"labels": str(labels), "max_epochs": 1, "head": "centered_instance"},
    )

    document: object = json.loads(
        (
            model_run_root(ds, "train-sleap", run_id) / TRAINING_PROVENANCE_FILENAME
        ).read_text()
    )
    assert is_str_mapping(document)
    assert document["tool_version"] == "0.3.7"


# --- the op -----------------------------------------------------------------


def test_it_registers_a_directory_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reason the model reference had to stop being a single file."""
    ds = make_dataset(tmp_path, save=False)
    _point_at_sleap(tmp_path, monkeypatch)
    _ = _fake_trainer(monkeypatch)
    labels = tmp_path / "session.slp"
    _ = labels.write_bytes(b"slp")

    run_id = run_op(
        ds, "train-sleap", {"labels": str(labels), "max_epochs": 3, "head": "centroid"}
    )
    assert run_id.startswith("train-sleap.")

    row = trained_model_index(model_index_path(ds, "train-sleap")).read().iloc[0]
    assert row["run_id"] == run_id
    assert row["status"] == "finished"
    assert row["artifact_shape"] == "directory"
    assert row["artifact_path"], "a directory artifact records where it is"
    assert str(row["best_model_path"]).endswith("best.ckpt")


def test_the_recorded_head_comes_from_the_artifact_not_the_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A row must describe what was produced, not what was asked for.

    The fake writes a centroid config whatever it is told, so a row echoing the
    request would say ``bottomup`` here.
    """
    ds = make_dataset(tmp_path, save=False)
    _point_at_sleap(tmp_path, monkeypatch)
    _ = _fake_trainer(monkeypatch, head="centroid")
    labels = tmp_path / "session.slp"
    _ = labels.write_bytes(b"slp")

    _ = run_op(
        ds, "train-sleap", {"labels": str(labels), "head": "bottomup", "max_epochs": 1}
    )
    row = trained_model_index(model_index_path(ds, "train-sleap")).read().iloc[0]
    assert row["model_type"] == "centroid", "read back off the artifact"


def test_the_trained_model_resolves_back_as_a_sleap_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The handoff the whole branch exists for: train here, track with it there."""
    from mosaic.tracking.model_refs import resolve_model

    ds = make_dataset(tmp_path, save=False)
    _point_at_sleap(tmp_path, monkeypatch)
    _ = _fake_trainer(monkeypatch)
    labels = tmp_path / "session.slp"
    _ = labels.write_bytes(b"slp")

    run_id = run_op(
        ds,
        "train-sleap",
        {"labels": str(labels), "max_epochs": 1, "head": "centered_instance"},
    )
    resolved = resolve_model(ds, run_id, "train-sleap")

    assert resolved.model_id == run_id, "named by its run, not a digest"
    assert resolved.path.is_dir(), "a directory, which is what sleap-nn predict wants"
    assert [p.name for p in resolved.significant_files] == ["best.ckpt"]


def test_different_labels_are_a_different_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path, save=False)
    _point_at_sleap(tmp_path, monkeypatch)
    _ = _fake_trainer(monkeypatch)
    first = tmp_path / "a.slp"
    _ = first.write_bytes(b"one")
    second = tmp_path / "b.slp"
    _ = second.write_bytes(b"two different bytes")

    a = run_op(
        ds,
        "train-sleap",
        {"labels": str(first), "head": "centered_instance", "max_epochs": 1},
    )
    b = run_op(
        ds,
        "train-sleap",
        {"labels": str(second), "head": "centered_instance", "max_epochs": 1},
    )
    assert a != b


def test_absent_labels_abort_before_anything_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A recorded run naming labels that were never there describes nothing."""
    ds = make_dataset(tmp_path, save=False)
    _point_at_sleap(tmp_path, monkeypatch)
    _ = _fake_trainer(monkeypatch)

    with pytest.raises(FileNotFoundError, match="No SLEAP labels exist at"):
        _ = run_op(
            ds,
            "train-sleap",
            {
                "labels": str(tmp_path / "nope.slp"),
                "head": "centered_instance",
            },
        )


def test_a_finished_run_is_reused_unless_overwrite_says_otherwise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reuse gate reads the ``overwrite`` argument, where it read a field.

    Both directions. An op ignoring the argument reuses forever and an op whose
    gate lost its completion half retrains forever, and one direction alone
    cannot tell those apart.
    """
    ds = make_dataset(tmp_path / "ds", save=False)
    _point_at_sleap(tmp_path, monkeypatch)
    seen = _fake_trainer(monkeypatch)
    # At the dataset root, beside `models/` and the run-logs, where the first
    # run's output used to move the second run's identity.
    labels = ds.base_dir / "session.slp"
    _ = labels.write_bytes(b"slp")
    params = {"labels": str(labels), "max_epochs": 1, "head": "centered_instance"}

    first = run_op(ds, "train-sleap", dict(params))
    assert len(seen) == 1

    assert run_op(ds, "train-sleap", dict(params)) == first
    assert len(seen) == 1, "a finished run must not train again"

    assert run_op(ds, "train-sleap", dict(params), overwrite=True) == first
    assert len(seen) == 2, "overwrite must reach the gate"


def _registered_model_directory(ds: Dataset, run_id: str) -> Path:
    """The directory that the run's index row registers as its artifact."""
    index = trained_model_index(model_index_path(ds, "train-sleap")).read()
    (artifact_path,) = index.loc[index["run_id"] == run_id, "artifact_path"]
    return ds.resolve_path(str(artifact_path))


def test_overwrite_trains_into_a_fresh_model_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The directory a run registers holds that run's model, not the last one's.

    sleap-nn writes ``model-1`` beside a ``model`` that exists, and the row
    would then register the old directory.
    """
    ds, labels, seen = _labels_and_fake_trainer(tmp_path, monkeypatch)
    params = {"labels": str(labels), "max_epochs": 1, "head": "centered_instance"}
    run_id = run_op(ds, "train-sleap", dict(params))
    model = _registered_model_directory(ds, run_id)
    _ = (model / "from-the-first-run.txt").write_text("stale")

    assert run_op(ds, "train-sleap", dict(params), overwrite=True) == run_id

    assert len(seen) == 2
    assert _registered_model_directory(ds, run_id) == model
    assert not (model / "from-the-first-run.txt").exists()
    assert not (model.parent / "model-1").exists()
    assert (model / "best.ckpt").exists()


def test_a_retry_after_a_failed_run_trains_into_a_fresh_model_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that died after writing part of its model leaves nothing behind."""
    ds, labels, _ = _labels_and_fake_trainer(tmp_path, monkeypatch)

    def dies_midway(argv: Sequence[str], **kw: object) -> tuple[str, str, int]:
        config_dir = Path(argv[argv.index("--config-dir") + 1])
        partial = config_dir / MODEL_DIRECTORY
        partial.mkdir()
        _ = (partial / "partial.ckpt").write_text("half")
        return ("", "out of memory", 1)

    monkeypatch.setattr(training_module, "run_supervised", dies_midway)
    params = {"labels": str(labels), "max_epochs": 1, "head": "centered_instance"}
    with pytest.raises(SleapError):
        _ = run_op(ds, "train-sleap", dict(params))

    seen = _fake_trainer(monkeypatch)
    run_id = run_op(ds, "train-sleap", dict(params))

    assert len(seen) == 1
    model = _registered_model_directory(ds, run_id)
    assert (model / "best.ckpt").exists()
    assert not (model / "partial.ckpt").exists()
    assert not (model.parent / "model-1").exists()


def test_a_run_that_writes_two_model_directories_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With two new checkpoints, the model of the attempt is ambiguous."""
    ds, labels, _ = _labels_and_fake_trainer(tmp_path, monkeypatch)

    def writes_two(argv: Sequence[str], **kw: object) -> tuple[str, str, int]:
        config_dir = Path(argv[argv.index("--config-dir") + 1])
        for name in (MODEL_DIRECTORY, f"{MODEL_DIRECTORY}-1"):
            _ = write_sleap_model(
                config_dir / name, head="centered_instance", merged=True
            )
        return ("done", "", 0)

    monkeypatch.setattr(training_module, "run_supervised", writes_two)

    with pytest.raises(RuntimeError, match="ambiguous"):
        _ = run_op(
            ds,
            "train-sleap",
            {"labels": str(labels), "max_epochs": 1, "head": "centered_instance"},
        )


def test_a_killed_trainer_is_recorded_as_cancelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A trainer killed on a cancel is a cancelled attempt, not a failed one."""
    ds = make_dataset(tmp_path / "ds", save=False)
    _point_at_sleap(tmp_path, monkeypatch)

    def killed(argv: Sequence[str], **kw: object) -> tuple[str, str, int]:
        raise ProcessCancelled(argv)

    monkeypatch.setattr(training_module, "run_supervised", killed)
    labels = ds.base_dir / "session.slp"
    _ = labels.write_bytes(b"slp")

    with pytest.raises(Cancelled):
        _ = run_op(
            ds,
            "train-sleap",
            {"labels": str(labels), "max_epochs": 1, "head": "centered_instance"},
        )

    (run,) = read_runs(run_log_dir(ds.base_dir), kind="train-sleap")
    assert run["status"] == "cancelled"
    assert run["error_json"] == ""


# --- overrides and the device ----------------------------------------------


def test_it_runs_the_train_subcommand_of_sleap_nn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``sleap-nn train`` replaces the ``sleap-nn-train`` script, and takes its flags.

    ``sleap-nn-train`` was a script of the ``sleap`` distribution, which sleap
    1.6.5 removed. sleap-nn's own ``sleap-nn`` script takes ``train
    --config-dir`` and ``--config-name`` from sleap-nn 0.3.1, so running it does
    not drop the older environments.
    """
    argv = _run_and_capture(tmp_path, monkeypatch, {"head": "centroid"})
    assert Path(argv[0]).name == "sleap-nn"
    assert argv[1:3] == ["train", "--config-dir"]
    assert argv[argv.index("--config-name") + 1] == "config"


def _assignments(argv: Sequence[str]) -> list[str]:
    """The Hydra assignments in *argv*, after ``--config-dir`` and its name."""
    return list(argv[list(argv).index("--config-name") + 2 :])


def _labels_and_fake_trainer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    head: str = "centered_instance",
    writes_training_log: bool = False,
) -> tuple[Dataset, Path, list[list[str]]]:
    """Make a dataset, labels outside it and a faked trainer of *head*.

    Returns:
        The dataset, the labels, and the list that the trainer appends each
        argv to.
    """
    ds = make_dataset(tmp_path / "ds", save=False)
    _point_at_sleap(tmp_path, monkeypatch)
    seen = _fake_trainer(
        monkeypatch, head=head, writes_training_log=writes_training_log
    )
    labels = tmp_path / "labels" / "session.slp"
    labels.parent.mkdir()
    _ = labels.write_bytes(b"slp")
    return ds, labels, seen


def _run_and_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, params: dict[str, object]
) -> list[str]:
    """Run ``train-sleap`` once and return the argv the trainer was given."""
    ds, labels, seen = _labels_and_fake_trainer(tmp_path, monkeypatch)
    _ = run_op(
        ds,
        "train-sleap",
        {"labels": str(labels), "head": "centered_instance", "max_epochs": 1, **params},
    )
    return seen[0]


def _written_config(argv: Sequence[str]) -> Mapping[str, object]:
    """The document the trainer was handed."""
    config_dir = Path(argv[argv.index("--config-dir") + 1])
    written: object = yaml.safe_load((config_dir / "config.yaml").read_text())
    assert is_str_mapping(written)
    return written


def _written_section(argv: Sequence[str], section: str) -> Mapping[str, object]:
    """One section of the document the trainer was handed."""
    written = _written_config(argv)[section]
    assert is_str_mapping(written)
    return written


def _train_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, head: str = "centered_instance"
) -> tuple[Dataset, Path, str, list[list[str]]]:
    """Train a *head* base, and return what a run fine-tuning from it needs.

    Returns:
        The dataset, the labels, the base's run id, and the trainer's argv list
        with the base's own call cleared from it.
    """
    ds, labels, seen = _labels_and_fake_trainer(tmp_path, monkeypatch, head=head)
    base = run_op(
        ds, "train-sleap", {"labels": str(labels), "max_epochs": 1, "head": head}
    )
    seen.clear()
    return ds, labels, base, seen


def test_an_override_the_config_carries_is_assigned_bare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hydra's bare form is right for a key the written document holds."""
    argv = _run_and_capture(
        tmp_path,
        monkeypatch,
        {"sleap_overrides": {"data_config.preprocessing.ensure_rgb": True}},
    )
    assert "data_config.preprocessing.ensure_rgb=true" in _assignments(argv)


def test_an_override_the_config_does_not_carry_is_appended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Matching input resolution across models needs exactly this.

    ``data_config.preprocessing`` is written and ``...scale`` is not, so the
    append form is decided per key rather than per section.
    """
    argv = _run_and_capture(
        tmp_path,
        monkeypatch,
        {"sleap_overrides": {"data_config.preprocessing.scale": 0.5}},
    )
    assert "+data_config.preprocessing.scale=0.5" in _assignments(argv)


def test_an_explicit_hydra_form_is_passed_through(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A caller who spelled the form has already answered the question."""
    argv = _run_and_capture(
        tmp_path,
        monkeypatch,
        {"sleap_overrides": {"+trainer_config.profiler": "simple"}},
    )
    assert "+trainer_config.profiler=simple" in _assignments(argv)
    assert "++trainer_config.profiler=simple" not in _assignments(argv)


@pytest.mark.parametrize(
    ("value", "spelled"),
    [
        (None, "null"),
        (True, "true"),
        (0.5, "0.5"),
        ("simple", "simple"),
        ("/data/a.slp", "/data/a.slp"),
        ("two words", "'two words'"),
        ("0.5", "'0.5'"),
        ("null", "'null'"),
        ("it's", "'it\\'s'"),
        ("${run}", "'\\${run}'"),
        (["a b", 1, None], "['a b',1,null]"),
        ({"scope": "global_id", "max_gap": None}, "{scope:global_id,max_gap:null}"),
    ],
)
def test_an_override_value_is_spelled_in_hydra_grammar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: JsonValue, spelled: str
) -> None:
    """Hydra parses each spelling back to *value*; a Python repr it does not."""
    argv = _run_and_capture(
        tmp_path,
        monkeypatch,
        {"sleap_overrides": {"+trainer_config.profiler": value}},
    )
    assert f"+trainer_config.profiler={spelled}" in _assignments(argv)


def test_every_injected_override_composes_against_the_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The guard on everything the op injects, whatever it grows next.

    Hydra refuses a bare assignment to a key the composed config does not
    already hold, so an injected override naming a key ``sleap_train_config``
    does not write kills the run before its first epoch. The written keys are
    read back off the document on disk rather than listed here, because a test
    that hard-codes them cannot notice the next key someone injects -- and
    flattened by a walk of its own rather than by ``_declared_keys``, so a walk
    that is wrong renders wrongly and reads wrongly, instead of agreeing with
    itself.

    The run under test names a base model, a device and an override. Its base
    adds declared keys to the document and injects no assignment. Its device
    injects keys that the document does not carry.
    """
    ds, labels, base, seen = _train_base(tmp_path, monkeypatch)
    _ = run_op(
        ds,
        "train-sleap",
        {
            "labels": str(labels),
            "head": "centered_instance",
            "max_epochs": 1,
            "base_model": base,
            "device": "0",
            "sleap_overrides": {"data_config.preprocessing.crop_size": 128},
        },
    )

    argv = seen[0]
    declared = dotted_values(_written_config(argv))
    assignments = _assignments(argv)
    assert assignments, "the run under test must inject something"
    for assignment in assignments:
        key = assignment.split("=", 1)[0]
        assert key.startswith(("+", "~")) or key in declared, assignment


def test_a_base_model_initializes_the_backbone_and_the_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fine-tune starts a new run from the base's checkpoint.

    Both pretrained keys name the checkpoint. The base's run is not resumed,
    which would continue its epoch count and optimizer state.
    """
    ds, labels, base, seen = _train_base(tmp_path, monkeypatch)
    _ = run_op(
        ds,
        "train-sleap",
        {
            "labels": str(labels),
            "head": "centered_instance",
            "max_epochs": 1,
            "base_model": base,
        },
    )

    checkpoint = str(
        model_run_root(ds, "train-sleap", base) / MODEL_DIRECTORY / "best.ckpt"
    )
    model_config = _written_section(seen[0], "model_config")
    assert model_config["pretrained_backbone_weights"] == checkpoint
    assert model_config["pretrained_head_weights"] == checkpoint
    written = dotted_values(_written_config(seen[0]))
    assert not [key for key in written if key.endswith("resume_ckpt_path")]
    assert not [arg for arg in _assignments(seen[0]) if "resume_ckpt_path" in arg]


@pytest.mark.parametrize("weights_name", ["best.ckpt", "best_model.h5"])
def test_a_base_with_no_readable_head_is_not_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, weights_name: str
) -> None:
    """A base whose config does not read reports no head and is not refused.

    Its weights are the checkpoint its directory holds, ``best_model.h5`` for a
    classic SLEAP model.
    """
    base = tmp_path / "base"
    base.mkdir()
    weights = base / weights_name
    _ = weights.write_bytes(b"weights")

    argv = _run_and_capture(
        tmp_path, monkeypatch, {"head": "centroid", "base_model": str(base)}
    )

    model_config = _written_section(argv, "model_config")
    assert model_config["pretrained_backbone_weights"] == str(weights)
    assert model_config["pretrained_head_weights"] == str(weights)


def test_a_base_of_another_head_is_refused_before_the_run_root_is_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A centroid base cannot initialize a centered_instance network.

    The refusal leaves no run root, no index row and no trainer call.
    """
    ds, labels, base, seen = _train_base(tmp_path, monkeypatch, head="centroid")

    with pytest.raises(ValueError, match="centroid model.*centered_instance run"):
        _ = run_op(
            ds,
            "train-sleap",
            {
                "labels": str(labels),
                "max_epochs": 1,
                "head": "centered_instance",
                "base_model": base,
            },
        )

    assert seen == [], "the trainer must not run"
    index_path = model_index_path(ds, "train-sleap")
    run_roots = sorted(
        path.name for path in index_path.parent.iterdir() if path.is_dir()
    )
    assert run_roots == [base]
    assert list(trained_model_index(index_path).read()["run_id"]) == [base]


def test_an_embedding_run_fine_tunes_from_an_embedding_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An embedding base matches, because it is a training of the embedding head."""
    ds, labels, seen = _embedding_setup(tmp_path, monkeypatch)
    base = run_op(ds, "train-sleap", _embedding_params(labels))
    seen.clear()

    run_id = run_op(
        ds, "train-sleap", {**_embedding_params(labels), "base_model": base}
    )

    assert run_id != base
    assert len(seen) == 1
    checkpoint = str(
        model_run_root(ds, "train-sleap", base) / MODEL_DIRECTORY / "best.ckpt"
    )
    model_config = _written_section(seen[0], "model_config")
    assert model_config["pretrained_backbone_weights"] == checkpoint
    assert model_config["pretrained_head_weights"] == checkpoint


def test_an_embedding_run_refuses_a_centroid_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only an embedding model initializes the embedding head."""
    ds, labels, seen = _embedding_setup(tmp_path, monkeypatch)
    base = write_sleap_model(tmp_path / "centroid", head="centroid", merged=True)

    with pytest.raises(ValueError, match="is a centroid model.*embedding run"):
        _ = run_op(
            ds,
            "train-sleap",
            {**_embedding_params(labels), "base_model": str(base)},
        )

    assert seen == [], "the trainer must not run"
    kind_root = model_index_path(ds, "train-sleap").parent
    assert not kind_root.exists() or not any(kind_root.iterdir())


@pytest.mark.parametrize("head", ["centroid", "centered_instance", "bottomup"])
def test_an_embedding_base_is_refused_before_the_run_root_is_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, head: str
) -> None:
    """An embedding model's head is no head that train-sleap trains.

    Its directory holds the merged config that sleap-nn saves, which names every
    other head too. The refusal leaves no run root and no trainer call.
    """
    ds, labels, seen = _labels_and_fake_trainer(tmp_path, monkeypatch, head=head)
    base = write_sleap_model(tmp_path / "reid", head="embedding", merged=True)

    with pytest.raises(ValueError, match=f"is an embedding model.*{head} run"):
        _ = run_op(
            ds,
            "train-sleap",
            {
                "labels": str(labels),
                "max_epochs": 1,
                "head": head,
                "base_model": str(base),
            },
        )

    assert seen == [], "the trainer must not run"
    kind_root = model_index_path(ds, "train-sleap").parent
    assert not kind_root.exists() or not any(kind_root.iterdir())


def test_an_override_of_the_pretrained_head_weights_beats_the_base_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The document declares the key, and Hydra applies the bare assignment over it."""
    ds, labels, base, seen = _train_base(tmp_path, monkeypatch)
    _ = run_op(
        ds,
        "train-sleap",
        {
            "labels": str(labels),
            "head": "centered_instance",
            "max_epochs": 1,
            "base_model": base,
            "sleap_overrides": {
                "model_config.pretrained_head_weights": "/models/other/best.ckpt"
            },
        },
    )

    assignments = _assignments(seen[0])
    assert "model_config.pretrained_head_weights=/models/other/best.ckpt" in assignments
    checkpoint = str(
        model_run_root(ds, "train-sleap", base) / MODEL_DIRECTORY / "best.ckpt"
    )
    model_config = _written_section(seen[0], "model_config")
    assert model_config["pretrained_backbone_weights"] == checkpoint


_BASE_ARCHITECTURE: Final = """\
data_config:
  preprocessing:
    scale: 0.5
model_config:
  backbone_config:
    unet:
      filters: 24
      filters_rate: 1.5
      max_stride: 32
      output_stride: 2
    convnext: null
    swint: null
  head_configs:
    bottomup:
      confmaps:
        output_stride: 2
      pafs:
        output_stride: 8
    centroid: null
"""
"""A base's training config that states its architecture and scale.

The ``pafs`` stride is 8, where the ratio of the head to its confidence maps would
give 4.
"""


def _write_base(directory: Path, config: str | None) -> Path:
    """A model directory holding weights and, when *config* is given, that config."""
    directory.mkdir(parents=True)
    _ = (directory / "best.ckpt").write_bytes(b"weights")
    if config is not None:
        _ = (directory / "training_config.yaml").write_text(config)
    return directory


def _fine_tune(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config: str | None,
    head: str = "bottomup",
    **fields: object,
) -> dict[str, object]:
    """Fine-tune *head* from a base holding *config*, and return the document's values."""
    ds, labels, seen = _labels_and_fake_trainer(tmp_path, monkeypatch, head=head)
    base = _write_base(tmp_path / "base", config)
    _ = run_op(
        ds,
        "train-sleap",
        {
            "labels": str(labels),
            "head": head,
            "max_epochs": 1,
            "base_model": str(base),
            **fields,
        },
    )
    return dotted_values(_written_config(seen[0]))


def test_a_base_that_states_its_architecture_gives_the_document_that_architecture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    values = _fine_tune(tmp_path, monkeypatch, _BASE_ARCHITECTURE)

    assert values[f"{_UNET}.filters"] == 24
    assert values[f"{_UNET}.filters_rate"] == 1.5
    assert values[f"{_UNET}.max_stride"] == 32
    assert values[f"{_UNET}.output_stride"] == 2
    assert values[_STRIDE_KEYS.format(head="bottomup", section="confmaps")] == 2
    assert values[_STRIDE_KEYS.format(head="bottomup", section="pafs")] == 8
    assert values["data_config.preprocessing.scale"] == 0.5
    assert values[f"{_AUGMENTATION}.rotation_min"] == -180
    assert values[f"{_AUGMENTATION}.rotation_max"] == 180


@pytest.mark.parametrize(
    "config", [None, "head_configs:\n  bottomup: {}\n"], ids=["no-config", "no-keys"]
)
def test_a_base_that_states_nothing_gives_the_document_none_of_the_architecture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config: str | None
) -> None:
    values = _fine_tune(tmp_path, monkeypatch, config)

    unwritten = (
        f"{_UNET}.filters",
        f"{_UNET}.filters_rate",
        f"{_UNET}.max_stride",
        f"{_UNET}.output_stride",
        _STRIDE_KEYS.format(head="bottomup", section="confmaps"),
        _STRIDE_KEYS.format(head="bottomup", section="pafs"),
        "data_config.preprocessing.scale",
    )
    assert not [key for key in unwritten if key in values]
    assert values[f"{_AUGMENTATION}.rotation_min"] == -180
    assert values[f"{_AUGMENTATION}.rotation_max"] == 180


def test_a_stated_output_stride_gives_the_sections_the_ratio_of_the_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    values = _fine_tune(tmp_path, monkeypatch, _BASE_ARCHITECTURE, output_stride=4)

    assert values[f"{_UNET}.output_stride"] == 4
    assert values[_STRIDE_KEYS.format(head="bottomup", section="confmaps")] == 4
    assert values[_STRIDE_KEYS.format(head="bottomup", section="pafs")] == 8
    assert values[f"{_UNET}.max_stride"] == 32


def test_a_stated_input_scale_beats_the_scale_of_the_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    values = _fine_tune(tmp_path, monkeypatch, _BASE_ARCHITECTURE, input_scale=0.25)

    assert values["data_config.preprocessing.scale"] == 0.25


def test_an_output_stride_above_the_max_stride_of_the_base_is_refused_at_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _BASE_ARCHITECTURE.replace("max_stride: 32", "max_stride: 4")
    ds, labels, seen = _labels_and_fake_trainer(tmp_path, monkeypatch, head="bottomup")
    base = _write_base(tmp_path / "base", config)
    params: dict[str, object] = {
        "labels": str(labels),
        "head": "bottomup",
        "max_epochs": 1,
        "base_model": str(base),
        "output_stride": 8,
    }
    _ = TrainSleapParams.model_validate(params)

    with pytest.raises(
        TrainSleapInvalid, match=r"output_stride=8 exceeds max_stride=4"
    ):
        _ = run_op(ds, "train-sleap", params)

    assert seen == [], "the trainer must not run"


def _off_ratio_base(head: str, section: str) -> str:
    """A base of *head* trained at max_stride 8 with both sections at stride 8."""
    return (
        "model_config:\n  backbone_config:\n    unet:\n      max_stride: 8\n"
        "      output_stride: 8\n  head_configs:\n"
        f"    {head}:\n      confmaps:\n        output_stride: 8\n"
        f"      {section}:\n        output_stride: 8\n"
    )


@pytest.mark.parametrize(
    ("head", "section"),
    [("bottomup", "pafs"), ("multi_class_bottomup", "class_maps")],
)
def test_a_base_whose_sections_do_not_follow_the_ratio_is_not_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, head: str, section: str
) -> None:
    values = _fine_tune(
        tmp_path, monkeypatch, _off_ratio_base(head, section), head=head
    )

    assert values[f"{_UNET}.max_stride"] == 8
    assert values[f"{_UNET}.output_stride"] == 8
    assert values[_STRIDE_KEYS.format(head=head, section="confmaps")] == 8
    assert values[_STRIDE_KEYS.format(head=head, section=section)] == 8


_WIDE_BASE: Final = """\
model_config:
  backbone_config:
    unet:
      max_stride: 16
      output_stride: 4
  head_configs:
    bottomup:
      confmaps:
        output_stride: 4
      pafs:
        output_stride: 16
"""


def test_a_max_stride_below_a_section_stride_of_the_base_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, labels, seen = _labels_and_fake_trainer(tmp_path, monkeypatch, head="bottomup")
    base = _write_base(tmp_path / "base", _WIDE_BASE)

    with pytest.raises(TrainSleapInvalid) as refused:
        _ = run_op(
            ds,
            "train-sleap",
            {
                "labels": str(labels),
                "head": "bottomup",
                "max_epochs": 1,
                "base_model": str(base),
                "max_stride": 8,
            },
        )

    assert str(refused.value) == (
        "base_model gives the pafs section a stride of 16, above max_stride=8, and "
        "sleap-nn would raise max_stride to it. Unset max_stride, or raise it."
    )
    assert seen == [], "the trainer must not run"


def test_a_max_stride_at_the_largest_section_stride_of_the_base_is_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    values = _fine_tune(tmp_path, monkeypatch, _WIDE_BASE, max_stride=16)

    assert values[f"{_UNET}.max_stride"] == 16
    assert values[_STRIDE_KEYS.format(head="bottomup", section="pafs")] == 16


_UNET_MAX_STRIDE: Final = f"{_UNET}.max_stride"


def test_a_max_stride_override_below_a_section_stride_of_the_base_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, labels, seen = _labels_and_fake_trainer(tmp_path, monkeypatch, head="bottomup")
    base = _write_base(tmp_path / "base", _WIDE_BASE)

    with pytest.raises(TrainSleapInvalid) as refused:
        _ = run_op(
            ds,
            "train-sleap",
            {
                "labels": str(labels),
                "head": "bottomup",
                "max_epochs": 1,
                "base_model": str(base),
                "sleap_overrides": {_UNET_MAX_STRIDE: 8},
            },
        )

    assert str(refused.value) == (
        "base_model gives the pafs section a stride of 16, above the max_stride=8 "
        "that sleap_overrides sets, and sleap-nn would raise max_stride to it. "
        "Raise max_stride in sleap_overrides, or drop it."
    )
    assert seen == [], "the trainer must not run"


def test_a_max_stride_override_below_the_backbone_stride_of_the_base_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _BASE_ARCHITECTURE.replace(
        "max_stride: 32\n      output_stride: 2",
        "max_stride: 32\n      output_stride: 16",
    )
    ds, labels, seen = _labels_and_fake_trainer(tmp_path, monkeypatch, head="bottomup")
    base = _write_base(tmp_path / "base", config)

    with pytest.raises(
        TrainSleapInvalid, match=r"the backbone a stride of 16.*max_stride=8"
    ):
        _ = run_op(
            ds,
            "train-sleap",
            {
                "labels": str(labels),
                "head": "bottomup",
                "max_epochs": 1,
                "base_model": str(base),
                "sleap_overrides": {_UNET_MAX_STRIDE: 8},
            },
        )

    assert seen == [], "the trainer must not run"


@pytest.mark.parametrize("stride", [16, 32])
def test_a_max_stride_override_at_or_above_the_largest_base_stride_is_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stride: int
) -> None:
    values = _fine_tune(
        tmp_path,
        monkeypatch,
        _WIDE_BASE,
        sleap_overrides={_UNET_MAX_STRIDE: stride},
    )

    assert values[_UNET_MAX_STRIDE] == 16


_PAFS_STRIDE: Final = "model_config.head_configs.bottomup.pafs.output_stride"


def test_a_section_stride_override_above_the_max_stride_of_the_base_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _BASE_ARCHITECTURE.replace("max_stride: 32", "max_stride: 4")
    ds, labels, seen = _labels_and_fake_trainer(tmp_path, monkeypatch, head="bottomup")
    base = _write_base(tmp_path / "base", config)

    with pytest.raises(TrainSleapInvalid, match=rf"{_PAFS_STRIDE} to 16.*max_stride=4"):
        _ = run_op(
            ds,
            "train-sleap",
            {
                "labels": str(labels),
                "head": "bottomup",
                "max_epochs": 1,
                "base_model": str(base),
                "sleap_overrides": {_PAFS_STRIDE: 16},
            },
        )

    assert seen == [], "the trainer must not run"


def test_a_section_stride_override_beside_a_max_stride_override_is_not_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _BASE_ARCHITECTURE.replace("max_stride: 32", "max_stride: 4")

    values = _fine_tune(
        tmp_path,
        monkeypatch,
        config,
        sleap_overrides={_PAFS_STRIDE: 16, f"{_UNET}.max_stride": 16},
    )

    assert values[f"{_UNET}.max_stride"] == 4


def test_a_fine_tune_of_the_base_run_names_the_run_the_plan_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, labels, seen = _labels_and_fake_trainer(tmp_path, monkeypatch, head="bottomup")
    base = _write_base(tmp_path / "base", _BASE_ARCHITECTURE)
    params: dict[str, object] = {
        "labels": str(labels),
        "head": "bottomup",
        "max_epochs": 1,
        "base_model": str(base),
    }
    validated = TrainSleapParams.model_validate(params)
    planned = TrainSleapOp().plan_identity(ds, validated, ds.resolve_scope(None))

    assert run_op(ds, "train-sleap", params) == planned.run_id
    assert len(seen) == 1


def test_an_embedding_fine_tune_reads_nothing_from_its_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, labels, seen = _embedding_setup(tmp_path, monkeypatch)
    base = write_sleap_model(
        tmp_path / "base",
        head="embedding",
        merged=True,
        sizes=ModelSizes(max_stride=32, scale=0.5),
    )

    _ = run_op(
        ds, "train-sleap", {**_embedding_params(labels), "base_model": str(base)}
    )

    values = dotted_values(_written_config(seen[0]))
    assert "data_config.preprocessing.scale" not in values
    assert f"{_UNET}.filters" not in values
    assert f"{_UNET}.filters_rate" not in values


@pytest.mark.parametrize(
    ("device", "expected"),
    [
        ("auto", {}),
        ("", {}),
        ("cpu", {"trainer_config.trainer_accelerator": "cpu"}),
        ("mps", {"trainer_config.trainer_accelerator": "mps"}),
        ("gpu", {"trainer_config.trainer_accelerator": "gpu"}),
        (
            "0",
            {
                "trainer_config.trainer_accelerator": "gpu",
                "trainer_config.trainer_device_indices": [0],
            },
        ),
        (
            "0,1",
            {
                "trainer_config.trainer_accelerator": "gpu",
                "trainer_config.trainer_device_indices": [0, 1],
            },
        ),
    ],
)
def test_the_device_translation(device: str, expected: dict[str, object]) -> None:
    """sleap-nn names the family and the indices separately; mosaic names one.

    ``trainer_accelerator`` alone cannot select GPU 1, and handed ``"0"`` it
    would set the family to the string ``"0"``.
    """
    assert sleap_device_overrides(device) == expected


@pytest.mark.parametrize("device", ["cuda:0", "CPU", "gpu:1", "0,x"])
def test_an_unusable_device_is_refused_at_submit(device: str) -> None:
    """A 422 the caller can act on, rather than a Hydra error on a GPU node."""
    with pytest.raises(ValidationError, match="unusable device"):
        _ = TrainSleapParams(
            labels="session.slp", head="centered_instance", device=device
        )


def test_an_auto_device_injects_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The default leaves the choice to sleap-nn, which is what auto means."""
    argv = _run_and_capture(tmp_path, monkeypatch, {"device": "auto"})
    assert not [arg for arg in _assignments(argv) if "trainer_accelerator" in arg]


def test_a_device_index_names_the_family_and_the_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both keys reach the trainer, appended because neither is written."""
    argv = _run_and_capture(tmp_path, monkeypatch, {"device": "1"})
    assignments = _assignments(argv)
    assert "+trainer_config.trainer_accelerator=gpu" in assignments
    assert "+trainer_config.trainer_device_indices=[1]" in assignments


def test_an_override_beats_the_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What ``sleap_overrides``' declaration promises."""
    argv = _run_and_capture(
        tmp_path,
        monkeypatch,
        {
            "device": "cpu",
            "sleap_overrides": {"trainer_config.trainer_accelerator": "mps"},
        },
    )
    assignments = _assignments(argv)
    assert "+trainer_config.trainer_accelerator=mps" in assignments
    assert "+trainer_config.trainer_accelerator=cpu" not in assignments


# --- stock backbone weights -------------------------------------------------

_BACKBONE_WEIGHTS_KEY: Final = "model_config.backbone_config.{}.pre_trained_weights"
_CONVNEXT_TINY_FILE: Final = "convnext_tiny-983f1562.pth"
_SWIN_TINY_FILE: Final = "swin_t-704ceda3.pth"
_SWIN_BASE_FILE: Final = "swin_b-68c6b09e.pth"


def test_the_checkpoint_table_names_the_file_of_each_enum() -> None:
    assert dict(IMAGENET_CHECKPOINTS) == {
        "ConvNeXt_Tiny_Weights": "convnext_tiny-983f1562.pth",
        "ConvNeXt_Small_Weights": "convnext_small-0c510722.pth",
        "ConvNeXt_Base_Weights": "convnext_base-6075fbad.pth",
        "ConvNeXt_Large_Weights": "convnext_large-ea097f82.pth",
        "Swin_T_Weights": "swin_t-704ceda3.pth",
        "Swin_S_Weights": "swin_s-5e29d889.pth",
        "Swin_B_Weights": "swin_b-68c6b09e.pth",
    }


@pytest.mark.identity
@pytest.mark.parametrize(("enum", "checkpoint"), sorted(IMAGENET_CHECKPOINTS.items()))
def test_a_checkpoint_name_is_the_base_name_of_torchvisions_url(
    enum: str, checkpoint: str
) -> None:
    torchvision = pytest.importorskip("torchvision")
    url: str = getattr(torchvision.models, enum).DEFAULT.url
    assert PurePosixPath(urlparse(url).path).name == checkpoint


def _stock_config(
    backbone: SleapBackbone,
    size: SleapBackboneSize | None = None,
    *,
    pretrained: bool = True,
) -> SleapTrainConfig:
    return sleap_train_config(
        SleapLabelFiles(train=(Path("labels.slp"),), validation=()),
        Path("/runs/r1"),
        head="centroid",
        backbone=backbone,
        max_epochs=1,
        seed=7,
        validation_fraction=0.25,
        base_weights=None,
        run_name="model",
        settings=SleapTrainSettings(backbone_size=size, pretrained_backbone=pretrained),
    )


class _StockLaunch:
    """Calls ``train_sleap`` against a faked trainer, always into one run root."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        _point_at_sleap(tmp_path, monkeypatch)
        self.argv: list[list[str]] = _fake_trainer(monkeypatch)
        self.labels = tmp_path / "labels.slp"
        _ = self.labels.write_bytes(b"slp")
        self.run_root = tmp_path / "run"

    def __call__(
        self,
        config: SleapTrainConfig,
        overrides: Mapping[str, JsonValue] | None = None,
    ) -> None:
        _ = train_sleap(self.labels, self.run_root, config=config, overrides=overrides)


def _checkpoint_folder(folder: Path, *names: str) -> Path:
    checkpoints = folder / "torch" / "hub" / "checkpoints"
    checkpoints.mkdir(parents=True)
    for name in names:
        _ = (checkpoints / name).write_bytes(b"weights")
    return checkpoints


def test_a_pretrained_convnext_without_its_checkpoint_is_not_launched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launch = _StockLaunch(tmp_path, monkeypatch)
    _ = _checkpoint_folder(pretrained_folder(monkeypatch, tmp_path))

    with pytest.raises(PretrainedWeightsMissing, match=_CONVNEXT_TINY_FILE) as caught:
        launch(_stock_config("convnext", "tiny"))

    assert "train-sleap" in str(caught.value)
    assert launch.argv == []
    assert not (launch.run_root / "config.yaml").exists()


def test_a_refused_retrain_keeps_the_model_it_would_have_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A retrain that is refused before it launches leaves the earlier model whole."""
    ds, labels, seen = _labels_and_fake_trainer(tmp_path, monkeypatch)
    params = {
        "labels": str(labels),
        "head": "centered_instance",
        "max_epochs": 1,
        "backbone": "convnext",
        "backbone_size": "tiny",
        "pretrained_backbone": True,
    }
    run_id = run_op(ds, "train-sleap", dict(params))
    model = _registered_model_directory(ds, run_id)
    _ = (model / "from-the-first-run.txt").write_text("kept")
    _ = _checkpoint_folder(pretrained_folder(monkeypatch, tmp_path))

    with pytest.raises(PretrainedWeightsMissing, match=_CONVNEXT_TINY_FILE):
        _ = run_op(ds, "train-sleap", dict(params), overwrite=True)

    assert len(seen) == 1
    assert (model / "from-the-first-run.txt").read_text() == "kept"
    assert (model / "best.ckpt").exists()
    assert _registered_model_directory(ds, run_id) == model


def test_an_unplaceable_install_is_refused_before_the_launch_callback_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A caller that clears an earlier model in the callback loses nothing."""
    launch = _StockLaunch(tmp_path, monkeypatch)
    called: list[str] = []

    with pytest.raises(SleapNotFoundError):
        _ = train_sleap(
            launch.labels,
            launch.run_root,
            config=_stock_config("unet", pretrained=False),
            sleap_bin="no-such-sleap-console-script",
            before_launch=lambda: called.append("cleared"),
        )

    assert called == []
    assert launch.argv == []


def test_a_pretrained_convnext_with_its_checkpoint_launches_as_without_the_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launch = _StockLaunch(tmp_path, monkeypatch)
    config = _stock_config("convnext", "tiny")
    launch(config)
    folder = pretrained_folder(monkeypatch, tmp_path)
    _ = _checkpoint_folder(folder, _CONVNEXT_TINY_FILE)

    launch(config)

    assert len(launch.argv) == 2
    assert launch.argv[1] == launch.argv[0]


def test_an_override_naming_another_backbone_weights_is_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launch = _StockLaunch(tmp_path, monkeypatch)
    _ = _checkpoint_folder(pretrained_folder(monkeypatch, tmp_path), _SWIN_TINY_FILE)
    key = _BACKBONE_WEIGHTS_KEY.format("swint")

    launch(_stock_config("swint", "tiny"))
    with pytest.raises(PretrainedWeightsMissing, match=_SWIN_BASE_FILE):
        launch(_stock_config("swint", "tiny"), {key: "Swin_B_Weights"})

    assert len(launch.argv) == 1


@pytest.mark.parametrize(
    "overrides",
    [
        {"~model_config.backbone_config.swint.pre_trained_weights": None},
        {"model_config.backbone_config.swint.pre_trained_weights": None},
        {"++model_config.backbone_config.swint.pre_trained_weights": None},
        {"model_config.backbone_config.swint.pre_trained_weights": "weights/own.pth"},
        {"model_config.backbone_config.swint.pre_trained_weights": "Swin_T_Weights"}
        | {"~model_config.backbone_config.swint.pre_trained_weights": None},
    ],
    ids=["delete", "null", "force-null", "outside-the-table", "later-delete-wins"],
)
def test_an_override_that_leaves_no_stock_weights_needs_no_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, overrides: dict[str, JsonValue]
) -> None:
    launch = _StockLaunch(tmp_path, monkeypatch)
    _ = _checkpoint_folder(pretrained_folder(monkeypatch, tmp_path))

    launch(_stock_config("swint", "tiny"), overrides)

    assert len(launch.argv) == 1


def test_a_later_override_decides_which_weights_are_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launch = _StockLaunch(tmp_path, monkeypatch)
    _ = _checkpoint_folder(pretrained_folder(monkeypatch, tmp_path), _SWIN_TINY_FILE)
    key = _BACKBONE_WEIGHTS_KEY.format("swint")

    with pytest.raises(PretrainedWeightsMissing, match=_SWIN_BASE_FILE):
        launch(
            _stock_config("swint", "tiny"),
            {key: "Swin_S_Weights", f"++{key}": "Swin_B_Weights"},
        )

    assert launch.argv == []


def test_a_swapped_backbone_is_checked_for_its_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launch = _StockLaunch(tmp_path, monkeypatch)
    _ = _checkpoint_folder(pretrained_folder(monkeypatch, tmp_path))

    with pytest.raises(PretrainedWeightsMissing, match=_CONVNEXT_TINY_FILE):
        launch(
            _stock_config("unet", pretrained=False),
            {
                "~model_config.backbone_config.unet": None,
                f"+{_BACKBONE_WEIGHTS_KEY.format('convnext')}": "ConvNeXt_Tiny_Weights",
            },
        )

    assert launch.argv == []


def test_an_override_of_the_whole_backbone_block_is_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launch = _StockLaunch(tmp_path, monkeypatch)
    _ = _checkpoint_folder(
        pretrained_folder(monkeypatch, tmp_path), _CONVNEXT_TINY_FILE
    )

    with pytest.raises(PretrainedWeightsMissing, match="convnext_base-6075fbad.pth"):
        launch(
            _stock_config("convnext", "tiny"),
            {
                "model_config.backbone_config.convnext": {
                    "pre_trained_weights": "ConvNeXt_Base_Weights"
                }
            },
        )

    assert launch.argv == []


@pytest.mark.parametrize(
    ("backbone", "size", "pretrained"),
    [("unet", None, False), ("convnext", "tiny", False)],
    ids=["unet", "convnext-from-scratch"],
)
def test_a_backbone_without_stock_weights_needs_no_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backbone: SleapBackbone,
    size: SleapBackboneSize | None,
    pretrained: bool,
) -> None:
    launch = _StockLaunch(tmp_path, monkeypatch)
    _ = _checkpoint_folder(pretrained_folder(monkeypatch, tmp_path))

    launch(_stock_config(backbone, size, pretrained=pretrained))

    assert len(launch.argv) == 1


# --- what the environment and the labels hold -------------------------------


def test_an_environment_without_the_nn_extra_is_refused() -> None:
    """A ``sleap`` install and a ``sleap[nn]`` one look identical on $PATH.

    SLEAP's console scripts belong to the ``sleap`` distribution itself, so
    the location ladder finds them either way and the run dies inside
    the subprocess. Decided from what the probe reported, so this needs no
    SLEAP at all.
    """
    probe = SleapProbeResponse(
        has_sleap_nn=False,
        sleap_nn_import_error="ModuleNotFoundError: No module named 'sleap_nn'",
    )
    with pytest.raises(SleapNotFoundError, match=r"sleap\[nn\]"):
        require_sleap_nn(probe)


def test_an_environment_that_can_train_is_not_refused() -> None:
    """The control: a refusal that fires on everything refuses nothing."""
    require_sleap_nn(SleapProbeResponse(has_sleap_nn=True, sleap_nn_version="0.3.1"))


@pytest.mark.parametrize("head", ["multi_class_bottomup", "multi_class_topdown"])
def test_an_identity_head_refuses_labels_with_no_tracks(head: str) -> None:
    """Training one of these against no classes succeeds and learns nothing."""
    probe = SleapProbeResponse(has_sleap_nn=True, n_labeled_frames=12, n_tracks=0)
    with pytest.raises(ValueError, match="carries a track"):
        require_identity_labels(probe, head, "session.slp")


@pytest.mark.parametrize(
    "head", ["single_instance", "centroid", "centered_instance", "bottomup"]
)
def test_a_head_that_classifies_nothing_needs_no_tracks(head: str) -> None:
    """Only the two identity heads have a requirement here to enforce."""
    probe = SleapProbeResponse(has_sleap_nn=True, n_labeled_frames=12, n_tracks=0)
    require_identity_labels(probe, head, "session.slp")


def test_unreadable_labels_are_refused_before_the_head_is_considered() -> None:
    """A file that did not load reports no tracks, which is not the same thing."""
    probe = SleapProbeResponse(
        has_sleap_nn=True, labels_load_error="OSError: unable to open file"
    )
    with pytest.raises(ValueError, match="would not load"):
        require_identity_labels(probe, "centered_instance", "session.slp")


def test_an_identity_head_with_no_tracks_never_reaches_the_trainer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The whole point is not paying for the run.

    Nothing may be claimed either: a refusal that left an inflight marker
    behind would hold the run root for the next half hour over a run that was
    never going to start.
    """
    ds, labels, seen = _labels_and_fake_trainer(tmp_path, monkeypatch)
    _ = install_sleap_probe_subprocess(monkeypatch, n_tracks=0)

    with pytest.raises(ValueError, match="carries a track"):
        _ = run_op(
            ds,
            "train-sleap",
            {
                "labels": str(labels),
                "head": "multi_class_topdown",
                "max_epochs": 1,
            },
        )

    assert seen == [], "the trainer must not run"
    assert not list((ds.base_dir / "models").rglob(".mosaic-inflight.json"))


def test_an_identity_head_with_tracked_labels_trains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The mirror, so the refusal is not simply refusing everything."""
    ds, labels, seen = _labels_and_fake_trainer(tmp_path, monkeypatch)
    _ = install_sleap_probe_subprocess(monkeypatch, n_tracks=4)

    _ = run_op(
        ds,
        "train-sleap",
        {"labels": str(labels), "head": "multi_class_bottomup", "max_epochs": 1},
    )
    assert len(seen) == 1


def test_a_finished_run_pays_for_no_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Probed after the reuse gate, so a cache hit costs no cold import."""
    ds, labels, _ = _labels_and_fake_trainer(tmp_path, monkeypatch)
    probed = install_sleap_probe_subprocess(monkeypatch)
    params = {"labels": str(labels), "max_epochs": 1, "head": "centered_instance"}

    first = run_op(ds, "train-sleap", dict(params))
    assert len(probed) == 1

    assert run_op(ds, "train-sleap", dict(params)) == first
    assert len(probed) == 1, "a reused run must not probe again"


def test_the_probe_is_handed_the_labels_it_reports_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both questions are answered from one launch, so both need the file."""
    ds, labels, _ = _labels_and_fake_trainer(tmp_path, monkeypatch)
    probed = install_sleap_probe_subprocess(monkeypatch)

    _ = run_op(
        ds,
        "train-sleap",
        {"labels": str(labels), "max_epochs": 1, "head": "centered_instance"},
    )
    assert str(labels) in probed[0]


def test_the_recorded_metrics_path_holds_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A row advertising a config as its metrics is worse than advertising none.

    A reader has to open the file to discover it holds no metric, where an
    empty cell says so at a glance.
    """
    ds, labels, _ = _labels_and_fake_trainer(
        tmp_path, monkeypatch, writes_training_log=True
    )

    _ = run_op(
        ds,
        "train-sleap",
        {"labels": str(labels), "max_epochs": 1, "head": "centered_instance"},
    )
    row = trained_model_index(model_index_path(ds, "train-sleap")).read().iloc[0]
    assert str(row["metrics_path"]).endswith("training_log.csv")


def test_the_recorded_epochs_are_those_the_training_log_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cap is a limit, and a run that stopped early trained fewer epochs."""
    ds, labels, _ = _labels_and_fake_trainer(
        tmp_path, monkeypatch, writes_training_log=True
    )

    _ = run_op(
        ds,
        "train-sleap",
        {"labels": str(labels), "max_epochs": 5, "head": "centered_instance"},
    )
    row = trained_model_index(model_index_path(ds, "train-sleap")).read().iloc[0]
    assert int(row["n_epochs"]) == 1, "one epoch logged under a cap of five"


def test_a_run_that_logged_no_epoch_records_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, labels, _ = _labels_and_fake_trainer(tmp_path, monkeypatch)

    _ = run_op(
        ds,
        "train-sleap",
        {"labels": str(labels), "max_epochs": 5, "head": "centered_instance"},
    )
    row = trained_model_index(model_index_path(ds, "train-sleap")).read().iloc[0]
    assert int(row["n_epochs"]) == 0


def test_a_run_that_logged_no_metrics_records_no_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The empty cell is a real state, and the only honest one here."""
    ds, labels, _ = _labels_and_fake_trainer(tmp_path, monkeypatch)

    _ = run_op(
        ds,
        "train-sleap",
        {"labels": str(labels), "max_epochs": 1, "head": "centered_instance"},
    )
    row = trained_model_index(model_index_path(ds, "train-sleap")).read().iloc[0]
    assert row["metrics_path"] == ""


# --- the validation file ---------------------------------------------------


def _labels_with_validation(tmp_path: Path) -> Path:
    """Write ``labels.slp`` and ``labels.val.slp`` beside it, as a preparation does."""
    labels = tmp_path / "labels" / "labels.slp"
    labels.parent.mkdir()
    _ = labels.write_bytes(b"slp")
    _ = (labels.parent / "labels.val.slp").write_bytes(b"validation slp")
    return labels


def test_a_validation_file_beside_the_labels_reaches_the_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds", save=False)
    _point_at_sleap(tmp_path, monkeypatch)
    seen = _fake_trainer(monkeypatch)
    labels = _labels_with_validation(tmp_path)

    _ = run_op(
        ds,
        "train-sleap",
        {"labels": str(labels), "max_epochs": 1, "head": "centered_instance"},
    )

    data_config = _written_section(seen[0], "data_config")
    assert data_config["val_labels_path"] == [str(labels.parent / "labels.val.slp")]
    assert "validation_fraction" not in data_config


def test_labels_without_a_validation_file_hold_out_the_fraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    argv = _run_and_capture(tmp_path, monkeypatch, {"validation_fraction": 0.2})

    data_config = _written_section(argv, "data_config")
    assert data_config["validation_fraction"] == 0.2
    assert "val_labels_path" not in data_config


def test_labels_without_a_validation_file_are_fingerprinted_by_their_bytes(
    tmp_path: Path,
) -> None:
    labels = tmp_path / "labels.slp"
    _ = labels.write_bytes(b"slp")

    assert fingerprint_sleap_labels(labels) == fingerprint_dataset(labels)


def test_the_validation_file_enters_the_fingerprint(tmp_path: Path) -> None:
    labels = _labels_with_validation(tmp_path)
    validation = labels.parent / "labels.val.slp"

    with_validation = fingerprint_sleap_labels(labels)

    assert with_validation == hash_params(
        {
            "labels": fingerprint_dataset(labels),
            "validation": fingerprint_dataset(validation),
        }
    )
    assert with_validation != fingerprint_dataset(labels)
    _ = validation.write_bytes(b"other validation slp")
    assert fingerprint_sleap_labels(labels) != with_validation


def test_the_recorded_data_fingerprint_is_the_one_in_the_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The row and ``training.json`` record the digest that named the run."""
    ds = make_dataset(tmp_path / "ds", save=False)
    _point_at_sleap(tmp_path, monkeypatch)
    _ = _fake_trainer(monkeypatch)
    labels = _labels_with_validation(tmp_path)

    run_id = run_op(
        ds,
        "train-sleap",
        {"labels": str(labels), "max_epochs": 1, "head": "centered_instance"},
    )

    row = trained_model_index(model_index_path(ds, "train-sleap")).read().iloc[0]
    recorded = str(row["data_fingerprint"])
    assert recorded == fingerprint_sleap_labels(labels)
    params = TrainSleapParams(
        labels=str(labels), head="centered_instance", max_epochs=1
    )
    assert run_id == train_run_id(
        "train-sleap", OPS["train-sleap"].version, params, recorded, ""
    )
    document: object = json.loads(
        (
            model_run_root(ds, "train-sleap", run_id) / TRAINING_PROVENANCE_FILENAME
        ).read_text()
    )
    assert is_str_mapping(document)
    data = document["data"]
    assert is_str_mapping(data) and data["fingerprint"] == recorded


# --- a shard directory -------------------------------------------------------


def _shard_directory(tmp_path: Path) -> tuple[Path, list[Path], list[Path]]:
    """Write a labels directory of two training and two validation shards.

    Returns:
        The directory, its training shards and its validation shards.
    """
    labels = tmp_path / "labels"
    train = _write_shards(labels / SHARD_TRAIN_DIRECTORY, 2)
    validation = _write_shards(labels / SHARD_VALIDATION_DIRECTORY, 2)
    return labels, train, validation


def test_a_shard_directory_reaches_the_config_shard_by_shard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds", save=False)
    _point_at_sleap(tmp_path, monkeypatch)
    seen = _fake_trainer(monkeypatch)
    labels, train, validation = _shard_directory(tmp_path)

    _ = run_op(
        ds,
        "train-sleap",
        {"labels": str(labels), "max_epochs": 1, "head": "centered_instance"},
    )

    data_config = _written_section(seen[0], "data_config")
    assert data_config["train_labels_path"] == [str(p) for p in train]
    assert data_config["val_labels_path"] == [str(p) for p in validation]
    assert "validation_fraction" not in data_config


def test_the_probe_is_handed_the_first_training_shard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds", save=False)
    _point_at_sleap(tmp_path, monkeypatch)
    _ = _fake_trainer(monkeypatch)
    probed = install_sleap_probe_subprocess(monkeypatch)
    labels, train, _ = _shard_directory(tmp_path)

    _ = run_op(
        ds,
        "train-sleap",
        {"labels": str(labels), "max_epochs": 1, "head": "centered_instance"},
    )

    assert str(train[0]) in probed[0]
    assert str(labels) not in probed[0]


def test_a_shard_directory_is_fingerprinted_shard_by_shard(tmp_path: Path) -> None:
    labels, train, validation = _shard_directory(tmp_path)

    assert fingerprint_sleap_labels(labels) == hash_params(
        {
            "labels": [fingerprint_dataset(p) for p in train],
            "validation": [fingerprint_dataset(p) for p in validation],
        }
    )


@pytest.mark.parametrize(
    ("side", "index"), [("train", 0), ("train", 1), ("val", 0), ("val", 1)]
)
def test_any_changed_shard_changes_the_fingerprint(
    tmp_path: Path, side: str, index: int
) -> None:
    """Rewritten at its own size, so a listing of sizes could not see it."""
    labels, train, validation = _shard_directory(tmp_path)
    before = fingerprint_sleap_labels(labels)
    shard = (train if side == "train" else validation)[index]
    _ = shard.write_bytes(bytes(reversed(shard.read_bytes())))

    assert fingerprint_sleap_labels(labels) != before


def test_a_directory_without_training_shards_is_refused(tmp_path: Path) -> None:
    labels = tmp_path / "labels"
    _ = _write_shards(labels / SHARD_VALIDATION_DIRECTORY, 1)

    with pytest.raises(FileNotFoundError, match=str(labels)):
        _ = fingerprint_sleap_labels(labels)


def test_an_embedding_run_trains_on_a_shard_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds", save=False)
    _point_at_sleap(tmp_path, monkeypatch)
    seen = _fake_trainer(monkeypatch, head="embedding")
    labels = _shard_preparation(ds)

    _ = run_op(ds, "train-sleap", _embedding_params(labels))

    root = model_run_root(ds, PREPARE_EMBEDDING_DATA_KIND, labels) / "labels"
    data_config = _written_section(seen[0], "data_config")
    assert data_config["train_labels_path"] == [
        str(root / SHARD_TRAIN_DIRECTORY / f"shard-0000{index}.slp")
        for index in range(2)
    ]
    assert data_config["val_labels_path"] == [
        str(root / SHARD_VALIDATION_DIRECTORY / f"shard-0000{index}.slp")
        for index in range(2)
    ]


@pytest.mark.parametrize("missing", ["directory", "shards"])
def test_an_embedding_run_on_a_directory_without_validation_shards_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    ds = make_dataset(tmp_path / "ds", save=False)
    _point_at_sleap(tmp_path, monkeypatch)
    seen = _fake_trainer(monkeypatch, head="embedding")
    labels = _shard_preparation(ds, validation_shards=0)
    if missing == "directory":
        root = model_run_root(ds, PREPARE_EMBEDDING_DATA_KIND, labels)
        (root / "labels" / SHARD_VALIDATION_DIRECTORY).rmdir()

    _assert_refused(ds, _embedding_params(labels), seen, "val/")


def test_a_direct_call_returns_the_directory_that_the_attempt_wrote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An earlier attempt's directory is not the model a new attempt produced.

    sleap-nn writes ``model-1`` beside a ``model`` that exists, so a caller that
    does not clear the run root first must be handed ``model-1``.
    """
    launch = _StockLaunch(tmp_path, monkeypatch)
    earlier = launch.run_root / MODEL_DIRECTORY
    _ = write_sleap_model(earlier, head="centroid", merged=True)

    produced = train_sleap(
        launch.labels,
        launch.run_root,
        config=_stock_config("unet", pretrained=False),
    )

    assert produced == launch.run_root / f"{MODEL_DIRECTORY}-1"
    assert (produced / "best.ckpt").exists()


def test_a_direct_call_reuses_a_directory_that_holds_no_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A crashed attempt leaves ``model/`` without ``best.ckpt``, and sleap-nn reuses it."""
    launch = _StockLaunch(tmp_path, monkeypatch)
    crashed = launch.run_root / MODEL_DIRECTORY
    crashed.mkdir(parents=True)
    _ = (crashed / "labels_gt.train.0.slp").write_bytes(b"slp")

    produced = train_sleap(
        launch.labels,
        launch.run_root,
        config=_stock_config("unet", pretrained=False),
    )

    assert produced == crashed


def test_a_direct_call_that_wrote_no_new_directory_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A clean exit that leaves only an earlier attempt's directory has no model."""
    launch = _StockLaunch(tmp_path, monkeypatch)
    _ = write_sleap_model(
        launch.run_root / MODEL_DIRECTORY, head="centroid", merged=True
    )

    def exits_cleanly(argv: Sequence[str], **kw: object) -> tuple[str, str, int]:
        return ("done", "", 0)

    monkeypatch.setattr(training_module, "run_supervised", exits_cleanly)

    with pytest.raises(FileNotFoundError, match="wrote no model directory"):
        _ = train_sleap(
            launch.labels,
            launch.run_root,
            config=_stock_config("unet", pretrained=False),
        )


_FINAL_EPOCH_BAR = "Epoch 0: 100%|##########| 8/8 [00:01<00:00, 6.00it/s, loss=0.5]"
_MID_TRAINING_BAR = "Epoch 0: 50%|#####     | 4/8 [00:01<00:00, 6.00it/s, loss=0.5]"


_TRAINING_FINISHED_LINE = (
    "2026-12-09 10:00:00 | INFO | sleap_nn.train:run_training:513 - "
    "Finished training at: 2026-12-09 10:00:00"
)


def _silent_after(
    bar: str, monkeypatch: pytest.MonkeyPatch, *, stderr_line: str | None = None
) -> None:
    """Run the trainer as a process that prints *bar* and then goes silent.

    *stderr_line* is written to standard error before the silence, as sleap-nn's
    logger writes.
    """
    script = (
        "import sys, time; "
        f"print({bar!r}, flush=True); "
        f"{'' if stderr_line is None else f'print({stderr_line!r}, file=sys.stderr, flush=True); '}"
        "time.sleep(30)"
    )

    def run(
        argv: Sequence[str],
        *,
        idle_timeout: float | None,
        on_output: Callable[[str], None] | None,
        on_activity: Callable[[str], None] | None,
        **_: object,
    ) -> tuple[str, str, int]:
        return run_supervised(
            [sys.executable, "-c", script],
            idle_timeout=idle_timeout,
            on_output=on_output,
            on_activity=on_activity,
        )

    monkeypatch.setattr(training_module, "run_supervised", run)


def test_an_idle_kill_after_the_final_epoch_names_the_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The silence after the last epoch is sleap-nn scoring both splits."""
    launch = _StockLaunch(tmp_path, monkeypatch)
    _silent_after(_FINAL_EPOCH_BAR, monkeypatch)

    with pytest.raises(SleapEvaluationIdleTimeoutExpired) as raised:
        _ = train_sleap(
            launch.labels,
            launch.run_root,
            config=_stock_config("unet", pretrained=False),
            idle_timeout=1.0,
        )

    message = str(raised.value)
    assert "evaluation" in message
    assert "idle_timeout" in message
    assert isinstance(raised.value, IdleTimeoutExpired)


def test_an_idle_kill_after_an_early_stop_names_the_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Early stopping ends training before the last epoch, and the log says so."""
    launch = _StockLaunch(tmp_path, monkeypatch)
    _silent_after(_MID_TRAINING_BAR, monkeypatch, stderr_line=_TRAINING_FINISHED_LINE)

    with pytest.raises(SleapEvaluationIdleTimeoutExpired, match="evaluation"):
        _ = train_sleap(
            launch.labels,
            launch.run_root,
            config=_stock_config("unet", pretrained=False),
            idle_timeout=1.0,
        )


def test_the_activity_callback_still_receives_every_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launch = _StockLaunch(tmp_path, monkeypatch)
    _silent_after(_MID_TRAINING_BAR, monkeypatch, stderr_line=_TRAINING_FINISHED_LINE)
    lines: list[str] = []

    with pytest.raises(IdleTimeoutExpired):
        _ = train_sleap(
            launch.labels,
            launch.run_root,
            config=_stock_config("unet", pretrained=False),
            idle_timeout=1.0,
            on_activity=lines.append,
        )

    assert sorted(line.strip() for line in lines) == sorted(
        [_MID_TRAINING_BAR, _TRAINING_FINISHED_LINE]
    )


def test_an_idle_kill_before_the_final_epoch_is_a_plain_idle_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launch = _StockLaunch(tmp_path, monkeypatch)
    _silent_after(_MID_TRAINING_BAR, monkeypatch)

    with pytest.raises(IdleTimeoutExpired) as raised:
        _ = train_sleap(
            launch.labels,
            launch.run_root,
            config=_stock_config("unet", pretrained=False),
            idle_timeout=1.0,
        )

    assert not isinstance(raised.value, SleapEvaluationIdleTimeoutExpired)
    assert "evaluation" not in str(raised.value)


def test_an_idle_kill_after_the_final_epoch_of_the_op_names_the_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The op's run records no row, and its error says what the silence was."""
    ds, labels, _ = _labels_and_fake_trainer(tmp_path, monkeypatch)
    _silent_after(_FINAL_EPOCH_BAR, monkeypatch)

    with pytest.raises(SleapEvaluationIdleTimeoutExpired, match="evaluation"):
        _ = run_op(
            ds,
            "train-sleap",
            {
                "labels": str(labels),
                "head": "centered_instance",
                "max_epochs": 1,
                "idle_timeout": 1.0,
            },
        )

    (run,) = read_runs(run_log_dir(ds.base_dir), kind="train-sleap")
    assert run["status"] == "failed"
    assert "evaluation" in run["error_json"]


def test_the_sleap_idle_timeout_description_covers_the_evaluation_pass() -> None:
    schema = TrainSleapParams.model_json_schema()
    description = schema["properties"]["idle_timeout"]["description"]

    assert "early stopping" in description
    assert "labeled frame" in description
    assert "without printing" in description


@pytest.mark.usefixtures("on_a_local_disk")
def test_a_training_in_a_batch_of_one_is_judged_by_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path, save=False)
    _point_at_sleap(tmp_path, monkeypatch)
    _ = _fake_trainer(monkeypatch)
    labels = tmp_path / "session.slp"
    _ = labels.write_bytes(b"slp")
    in_a_batch(monkeypatch, _ATTEMPT)

    _ = run_op(
        ds,
        "train-sleap",
        {"labels": str(labels), "max_epochs": 1, "head": "centered_instance"},
        execution_id=_ATTEMPT,
    )

    assert_judged_by_nothing(ds.base_dir, _ATTEMPT)
