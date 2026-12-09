"""What a Lightning Pose run is, declared once for every consumer.

One statement per field serves validation, run identity, invocation and
discovery. ``Field`` states the constraint pydantic enforces and
:class:`~mosaic.core.params.Declared` states the prose a client draws a control
from. Lightning Pose infers in one gated phase. Its fields do not name a phase.

The model is declared beside the integration rather than beside the op, because
:func:`~mosaic.tracking.litpose.dataset_runs.run_litpose` and
:func:`~mosaic.tracking.litpose.dataset_runs.litpose_settings` take it: declared
in ``tracking/ops/litpose.py``, the integration would import its own adapter.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Final

from pydantic import Field, field_validator

from mosaic.core.pipeline.media_input import MediaInputParams
from mosaic.core.pipeline.ops import ModelReference
from mosaic.core.pipeline.types import JsonValue
from mosaic.core.params import (
    HASH_EXCLUDE,
    Declared,
)
from mosaic.tracking.common.override_keys import (
    colliding_overrides,
    refuse_colliding_overrides,
)
from mosaic.tracking.common.params import TrackerOpParams
from mosaic.tracking.litpose.version import LITPOSE_KIND, TRAIN_LITPOSE_KIND

__all__ = ["LITPOSE_MODEL", "LitposeParams"]

_MODEL_PATH_DESCRIPTION = (
    "A trained Lightning Pose model directory (config.yaml plus a checkpoint "
    "under tb_logs/)."
)

_LITPOSE_OVERRIDES_DESCRIPTION = "Hydra config overrides applied at inference time."

_PRECISION_DESCRIPTION = "The forward-pass precision: fp32, fp16, or bf16."

_MODEL_FILE = (
    "Lightning Pose joins it under the model directory, and an absolute value "
    "loads a checkpoint from outside it"
)
_FILE_VALUED = (
    "Lightning Pose reads the file or directory it names, which mosaic neither "
    "resolves nor records in the run identity"
)

_PATH_KEYS: Final[Mapping[str, str]] = {
    "model.model_name": _MODEL_FILE,
    "model.checkpoint": _FILE_VALUED,
    "model.backbone_checkpoint": _FILE_VALUED,
    "data.data_dir": _FILE_VALUED,
    "data.video_dir": _FILE_VALUED,
    "data.csv_file": _FILE_VALUED,
    "data.camera_params_file": _FILE_VALUED,
    "data.bbox_file": _FILE_VALUED,
    "eval.test_videos_directory": _FILE_VALUED,
}
"""The Hydra config paths that Lightning Pose reads as a file or directory."""

_HYDRA_PREFIXES: Final = ("++", "+", "~")


def _config_path(key: str) -> str:
    """The config path a Hydra override key names, without its add or delete mark."""
    for prefix in _HYDRA_PREFIXES:
        if key.startswith(prefix):
            return key.removeprefix(prefix)
    return key


class LitposeParams(TrackerOpParams, MediaInputParams):
    """Parameters for the ``litpose`` tracking op and for ``run_litpose``.

    Lightning Pose predicts on every frame and does not expose a frame window.
    """

    op_kind = LITPOSE_KIND

    # model: one external Lightning Pose model directory (config.yaml plus a
    # checkpoint under tb_logs/). Part of the run_id identity -- via a content
    # digest of the weights + config, never the path itself.
    model_path: Annotated[str, Declared(_MODEL_PATH_DESCRIPTION)]
    # Hydra config overrides applied at inference time. Identity, because they
    # change the produced keypoints. JsonValue rather than object, so an
    # unrepresentable value is rejected at params construction.
    litpose_overrides: Annotated[
        dict[str, JsonValue] | None, Declared(_LITPOSE_OVERRIDES_DESCRIPTION)
    ] = None
    # execution knobs -- throughput/environment only, excluded from the run_id.
    # fp16/bf16 change the forward pass numerically but are a "how it ran" choice,
    # like SLEAP's device, so precision is excluded from identity.
    precision: Annotated[
        str,
        HASH_EXCLUDE,
        Field(examples=["fp32", "fp16", "bf16"]),
        Declared(_PRECISION_DESCRIPTION),
    ] = "fp32"

    @field_validator("litpose_overrides", check_fields=False)
    @classmethod
    def _paths_are_not_overridden(
        cls, value: dict[str, JsonValue] | None
    ) -> dict[str, JsonValue] | None:
        """Refuse an override of a config path that Lightning Pose reads as a file.

        A ``+``, ``++`` or ``~`` before a key is Hydra's mark to add, force or
        delete it, and names the same path.
        """
        refuse_colliding_overrides(
            "litpose_overrides",
            colliding_overrides(sorted(value or {}), _PATH_KEYS, path_of=_config_path),
        )
        return value


LITPOSE_MODEL: Final = ModelReference(field="model_path", kinds=(TRAIN_LITPOSE_KIND,))
"""The model Lightning Pose runs, as ``LitposeOp`` declares it.

Declared here rather than in the op module because
:func:`~mosaic.tracking.litpose.dataset_runs.run_litpose` reads it too, and
cannot import the op.
"""
