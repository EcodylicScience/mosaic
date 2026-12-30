"""The smallest params dict that validates for each registered op."""

from __future__ import annotations

import copy
from collections.abc import Set as AbstractSet

from pydantic import BaseModel, create_model

from mosaic.core.pipeline.ops import OPS
from mosaic.tracking import register_ops

register_ops()

_MINIMAL: dict[str, dict[str, object]] = {
    "assign-arenas": {"source_tracks_run_id": "trex.0.1-abcdef0123"},
    "assign-identities": {
        "source_tracks_run_id": "sleap.1.6-abcdef0123",
        "references": [
            {"identity": "a", "entry": {"sequence": "s1"}, "id": 0},
            {"identity": "b", "entry": {"sequence": "s1"}, "id": 1},
        ],
    },
    "convert-labels": {"source_format": "calms21_npy"},
    "convert-points": {
        "cvat_xml": "labels_raw/cvat/annotations.xml",
        "images_dir": "labels_raw/cvat/images",
        "class_names": ["individual"],
        "radii": {"individual": 4.0},
    },
    "convert-tracks": {"source_format": "calms21_npy"},
    "export-joined": {},
    "export-sleap": {
        "model": ["train-sleap.0.3-aaaaaaaaaa"],
        "input_height": 480,
        "input_width": 640,
    },
    "export-store": {},
    "extract-frames": {},
    "infer-localizer": {"model": "models/infer-localizer/run/best.pt"},
    "infer-points": {"model": "models/infer-points/run/best.pt"},
    "infer-pose": {"model": "models/infer-pose/run/best.pt"},
    "litpose": {"model_path": "models/litpose/run"},
    "predict-frames": {
        "model": ["train-pose.0.2-abcdef0123"],
        "frames_run_id": "kmeans-0123456789",
        "imgsz": 640,
    },
    "prepare-embedding-data": {
        "sleap_run_id": "sleap.1.6-abcdef0123",
        "train_entries": [{"sequence": "s1"}],
        "val_entries": [{"sequence": "s2"}],
    },
    "prepare-training-data": {"sets": [{"set_key": "set-a"}]},
    "preprocess": {
        "steps": [{"step": "crop", "x": 0, "y": 0, "width": 320, "height": 240}]
    },
    "rebuild-lmt-events": {
        "lmt_analysis_commit": "0123456789abcdef0123456789abcdef01234567"
    },
    "resample-tracks": {
        "target_fps": 30.0,
        "source_tracks_run_id": "trex.0.1-abcdef0123",
    },
    "retire-recipes": {"retirement": {"planned_at": "2026-01-01T00:00:00+00:00"}},
    "score-predictions": {
        "prediction_runs": ["predict-frames.0.1-abcdef0123"],
        "labels": [{"set_key": "set-a"}],
    },
    "select-frames": {"source_tracks_run_id": "trex.0.1-abcdef0123"},
    "sleap": {"model_paths": ["models/sleap/run"]},
    "train-litpose": {"project": "models/train-litpose/project"},
    "train-localizer": {"dataset_dir": "datasets/localizer"},
    "train-points": {"data": "datasets/points/data.yaml"},
    "train-pose": {"data": "datasets/pose/data.yaml"},
    "train-sleap": {
        "labels": "labels_raw/sleap/labels.slp",
        "head": "centered_instance",
    },
    "transcode": {},
    "trex": {"detect_type": "background_subtraction"},
    "ultralytics": {"model_path": "models/ultralytics/run/model.pt"},
}

_RULE_REACHING: dict[str, dict[str, dict[str, object]]] = {
    "export-sleap": {"input_scale_one_model": {"input_scale": 0.5}},
    "sleap": {
        "max_tracks": {"max_tracks": 2, "candidates_method": "local_queues"},
        "max_tracks_alone": {"max_tracks": 2},
        "input_scale_one_model": {"input_scale": 0.5},
        "exported_runtime": {"runtime": "onnx", "precision": "fp32"},
        "tensorrt_device": {
            "runtime": "tensorrt",
            "precision": "fp16",
            "device": "cuda:1",
        },
    },
    "ultralytics": {"tracker_overrides": {"tracker_overrides": {"track_buffer": 60}}},
    "train-sleap": {
        "filters_on_unet": {"filters": 16},
        "scale_and_width_beside_overrides": {
            "input_scale": 0.5,
            "filters": 16,
            "sleap_overrides": {"trainer_config.profiler": "simple"},
        },
        "output_stride_with_max_stride": {"output_stride": 2, "max_stride": 16},
        "rotation_beside_overrides": {
            "rotation": 90,
            "sleap_overrides": {"trainer_config.profiler": "simple"},
        },
        "max_stride_override_governs": {
            "sleap_overrides": {"model_config.backbone_config.unet.max_stride": 32}
        },
        "output_stride_override_governs": {
            "sleap_overrides": {
                "model_config.head_configs.centered_instance.confmaps.output_stride": 2
            }
        },
        "rotation_override_governs": {
            "sleap_overrides": {
                "data_config.augmentation_config.geometric.rotation_min": -45.0
            },
        },
    },
    "trex": {
        "detect_type_in_extra_settings": {
            "detect_type": None,
            "convert_extra_settings": {"detect_type": "background_subtraction"},
        }
    },
    "train-litpose": {
        "overrides_beside_typed_fields": {
            "max_epochs": 10,
            "litpose_overrides": {"training.unfreezing_epoch": 0},
        }
    },
    "train-pose": {"train_overrides": {"train_overrides": {"lr0": 0.01}}},
    "train-points": {"train_overrides": {"train_overrides": {"lr0": 0.01}}},
    "prepare-training-data": {
        "recording_split": {"split_by": "recording"},
        "group_split": {"split_by": "group", "sequence_groups": {"s1": "a"}},
    },
    "preprocess": {"no_steps": {"steps": [], "codec": "h264"}},
    "rebuild-lmt-events": {
        "two_builders": {"builders": ["BuildEventStop", "BuildEventMove"]}
    },
    "select-frames": {
        "keypoint_name": {"head": "nose", "keypoint_names": ["nose", "tail"]}
    },
}
"""Per op kind and case name, overrides of the minimal payload that reach a rule.

Each case sets values that exercise a branch of a validator that the minimal
payload skips. The minimal payloads of the other kinds already reach every
branch of their rules.
"""

CONSUMER_OWNED: dict[str, frozenset[str]] = {
    "prepare-training-data": frozenset(
        {
            "sets",
            "target",
            "pose",
            "class_by",
            "track_by",
            "sequence_groups",
            "bbox",
            "symlink_images",
        }
    ),
    "train-litpose": frozenset(
        {"project", "device", "num_workers", "base_model", "base_config"}
    ),
    "train-points": frozenset({"data", "device", "workers", "resume", "base_model"}),
    "train-pose": frozenset({"data", "device", "workers", "resume", "base_model"}),
    "train-sleap": frozenset({"labels", "device", "num_workers", "base_model"}),
}
"""The fields a consumer of the toolkit owns for an op kind.

Each value is the union of ``REQUEST_OWNED`` and ``SERVER_OWNED`` names for the
kind in mosaic-api's ``src/mosaic_api/job_params.py``. The table is copied
here, since mosaic does not depend on mosaic-api. The model that the consumer
exposes lacks these fields and the consumer completes the payload before the
worker validates it with the full model.
"""


def narrowed_params[M: BaseModel](model: type[M], without: AbstractSet[str]) -> type[M]:
    """Return a subclass of *model* without the fields named in *without*.

    Equivalent to mosaic-api's ``narrow_owned_fields``: the subclass is made by
    ``create_model`` instead of a class statement, each field is popped from its
    ``model_fields`` with a name the model lacks passed over, and it is rebuilt
    with ``model_rebuild(force=True)``. *model* is unchanged.
    """
    narrowed = create_model(f"Narrowed{model.__name__}", __base__=model)
    for field_name in without:
        _ = narrowed.model_fields.pop(field_name, None)
    _ = narrowed.model_rebuild(force=True)
    return narrowed


def minimal_op_params(kind: str) -> dict[str, object]:
    """The smallest params dict that validates for op *kind*.

    A plain function rather than a fixture, since it is parametrized by kind.
    Every registered op is covered. A required value naming a file is shaped
    like a path under a dataset root rather than an absolute path tied to one
    machine. Validating a ``Params`` model checks the type of a path. It does
    not check that the path exists.

    Returns a copy. The values in ``_MINIMAL`` are shared across every call in
    the process, and a caller commonly mutates what it gets back.
    """
    if kind not in OPS:
        message = f"{kind!r} is not a registered op"
        raise KeyError(message)
    if kind not in _MINIMAL:
        message = f"minimal_op_params does not cover op kind {kind!r}"
        raise KeyError(message)
    return copy.deepcopy(_MINIMAL[kind])


def rule_reaching_op_params(kind: str) -> dict[str, dict[str, object]]:
    """Return the payloads of op *kind* that reach its validators, by case name.

    The ``"minimal"`` case is :func:`minimal_op_params`. Each further case is an
    entry of ``_RULE_REACHING`` merged over it. Every payload is a copy.
    """
    minimal = minimal_op_params(kind)
    cases = {"minimal": minimal}
    for case, overrides in _RULE_REACHING.get(kind, {}).items():
        cases[case] = copy.deepcopy({**minimal, **overrides})
    return cases
