"""The stride check of an exported SLEAP input.

``sleap-nn export`` resizes the input of each model inside the graph to
``int(size * scale)`` and, in every release below 0.4, does not pad the result to
the model's ``max_stride``. A network whose input is not a multiple of its stride
returns maps that cover a different extent than the input, so the keypoints that
the graph reports are scaled along that axis. A release from 0.4 on pads the
input, and the check does not judge it.

:func:`require_stride_aligned_inputs` is the one refusal. The functions that
build its :class:`ScaledInput` read the training config of a model, which a
model directory and an export directory both hold.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import yaml

from mosaic.core.narrowing import is_object_list, is_str_mapping
from mosaic.tracking.common.release import release_numbers
from mosaic.tracking.common.sleap_export_files import TRAINING_CONFIG_FILENAMES
from mosaic.tracking.sleap.version import SLEAP_NN_BELOW

__all__ = [
    "InputKind",
    "ScaledInput",
    "config_crop_size",
    "require_stride_aligned_inputs",
    "scaled_input_of_config",
    "training_config_in",
]

type InputKind = Literal["frame", "crop"]

_ADVICE: Final[dict[InputKind, str]] = {
    "frame": "Crop or pad the media so the scaled size is a multiple of the stride.",
    "crop": (
        "Train the centered_instance model with a crop_size that is a multiple of "
        "its max_stride, because padding the media does not change a crop."
    ),
}
"""What to do about a misaligned input, by its kind."""


@dataclass(frozen=True, slots=True)
class ScaledInput:
    """The input of one network of an export, before and after its scaling.

    Attributes:
        name: What the message calls the model.
        kind: ``frame`` for a network that takes the traced frame, ``crop`` for
            the instance stage of a top-down pair, which takes the crop that the
            graph cuts.
        height: The height before scaling.
        width: The width before scaling.
        scale: The factor that the graph resizes by.
        stride: The ``max_stride`` of the model's backbone.
    """

    name: str
    kind: InputKind
    height: int
    width: int
    scale: float
    stride: int


def require_stride_aligned_inputs(
    inputs: Sequence[ScaledInput], *, sleap_nn_version: str
) -> None:
    """Refuse an input whose scaled size is not a multiple of its model's stride.

    The scaled size is ``int(size * scale)``, as sleap-nn computes it. A release
    from :data:`~mosaic.tracking.sleap.version.SLEAP_NN_BELOW` on is not judged,
    a pre-release of it included, and a version without release numbers is.

    Args:
        inputs: The network inputs of one export.
        sleap_nn_version: The sleap-nn release that makes the graph.

    Raises:
        ValueError: A scaled height or width is not a multiple of the stride. The
            message names each model, the dimension, the scaled size and the
            stride, and says how to satisfy it: crop or pad the media for a
            frame, train with another ``crop_size`` for a crop.
    """
    if release_numbers(sleap_nn_version) >= release_numbers(SLEAP_NN_BELOW):
        return
    problems = [
        (
            item.kind,
            f"{item.name}: its {item.kind} {axis} {size} scaled by {item.scale} is "
            f"{scaled}, which is not a multiple of its max_stride of {item.stride}",
        )
        for item in inputs
        for axis, size in (("height", item.height), ("width", item.width))
        if (scaled := int(size * item.scale)) % item.stride
    ]
    if not problems:
        return
    advice = " ".join(
        _ADVICE[kind] for kind in _ADVICE if any(kind == found for found, _ in problems)
    )
    msg = (
        f"{'; '.join(text for _, text in problems)}. sleap-nn releases below "
        f"{SLEAP_NN_BELOW} do not pad exported inputs to the stride, so the "
        f"keypoints of the export would be scaled along that axis. {advice} Or use "
        'runtime="checkpoint".'
    )
    raise ValueError(msg)


def training_config_in(directory: Path, label: str = "") -> Path | None:
    """Return the training config of a model in *directory*, or ``None``.

    Args:
        directory: A model directory, or an export directory.
        label: ``centroid`` or ``centered_instance`` for the copy that sleap-nn
            makes of each model of a top-down export, ``""`` for a model's own.
    """
    for filename in TRAINING_CONFIG_FILENAMES:
        stem, suffix = Path(filename).stem, Path(filename).suffix
        config = directory / (f"{stem}_{label}{suffix}" if label else filename)
        if config.is_file():
            return config
    return None


def scaled_input_of_config(
    config: Path,
    *,
    name: str,
    kind: InputKind,
    size: tuple[int, int],
    input_scale: float | None,
) -> ScaledInput | None:
    """Return the input that the graph of the model of *config* resizes.

    Args:
        config: The model's training config, which gives the stride and the scale.
        name: What the message calls the model.
        kind: ``frame`` or ``crop``.
        size: The height and width of the input before scaling: the traced frame,
            or the crop that the instance stage is exported with.
        input_scale: What ``--input-scale`` overrides the config's scale with, or
            ``None``.

    Returns:
        ``None`` when the config does not declare the stride of the backbone or a
        scale. The check leaves such a model to sleap-nn.
    """
    document = _read(config)
    stride = _max_stride(_field(document, "model_config", "backbone_config"))
    scale = input_scale if input_scale is not None else _scale(document)
    if stride is None or scale is None:
        return None
    return ScaledInput(name, kind, size[0], size[1], scale, stride)


def config_crop_size(config: Path) -> tuple[int, int] | None:
    """Return the ``crop_size`` of the model of *config* as ``(height, width)``.

    ``None`` when the config sets none or one that is not whole numbers.
    """
    crop = _field(_read(config), "data_config", "preprocessing", "crop_size")
    sizes = crop if is_object_list(crop) else [crop]
    if len(sizes) not in (1, 2):
        return None
    height = _whole_number(sizes[0])
    width = _whole_number(sizes[-1])
    if height is None or width is None:
        return None
    return height, width


def _read(config: Path) -> object:
    """The document of *config*, or ``None`` when it does not read."""
    try:
        return yaml.safe_load(config.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return None


def _field(document: object, *path: str) -> object:
    node = document
    for key in path:
        node = node.get(key) if is_str_mapping(node) else None
    return node


def _max_stride(backbones: object) -> int | None:
    """The ``max_stride`` of the one backbone that the config sets."""
    if not is_str_mapping(backbones):
        return None
    for backbone in backbones.values():
        stride = _field(backbone, "max_stride")
        if isinstance(stride, int) and not isinstance(stride, bool) and stride > 0:
            return stride
    return None


def _scale(document: object) -> float | None:
    """The preprocessing scale, the first of a list as sleap-nn reads it."""
    scale = _field(document, "data_config", "preprocessing", "scale")
    if is_object_list(scale):
        scale = scale[0] if scale else None
    if isinstance(scale, (int, float)) and not isinstance(scale, bool) and scale > 0:
        return float(scale)
    return None


def _whole_number(value: object) -> int | None:
    """*value* when it is an integer and not a flag, else ``None``."""
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None
