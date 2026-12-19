"""The stride check of an exported SLEAP input.

``sleap-nn export`` resizes the input of each model inside the graph to
``int(size * scale)`` and, in every release below 0.4, does not pad the result to
the model's ``max_stride``. A network whose input is not a multiple of its stride
returns maps that cover a different extent than the input, so the keypoints that
the graph reports are scaled along that axis. A release from 0.4 on pads the
input, and the check does not judge it.

:func:`require_stride_aligned_inputs` is the one refusal.
:func:`scaled_stage_inputs` builds its :class:`ScaledInput` from the training
configs of a model directory or an export directory.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Literal

import yaml

from mosaic.core.narrowing import is_object_list, is_str_mapping, value_at
from mosaic.tracking.common.release import release_numbers
from mosaic.tracking.common.sleap_export_files import TRAINING_CONFIG_FILENAMES
from mosaic.tracking.sleap.version import SLEAP_NN_BELOW

__all__ = [
    "BaseArchitecture",
    "InputKind",
    "ScaledInput",
    "base_architecture",
    "config_crop_size",
    "require_stride_aligned_inputs",
    "scaled_stage_inputs",
    "training_config_in",
]

type InputKind = Literal["frame", "crop"]

_ADVICE: Final[dict[InputKind, str]] = {
    "frame": "Crop or pad the media so the scaled size is a multiple of the stride.",
    "crop": (
        "Train the centered_instance model with a crop_size that, scaled by the "
        "model's scale, is a multiple of its max_stride, because padding the "
        "media does not change a crop."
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
            frame, train with a ``crop_size`` whose scaled size is a multiple of the
            stride for a crop.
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


@dataclass(frozen=True, slots=True)
class BaseArchitecture:
    """What the training configuration of a model states of its network and scale.

    Each is ``None`` or empty where the configuration does not state it.

    Attributes:
        filters: The UNet's base width.
        filters_rate: The UNet's width growth per level.
        max_stride: The UNet's ``max_stride``.
        output_stride: The UNet's ``output_stride``.
        section_strides: The ``output_stride`` of each head section that a
            trained head states, by section name.
        input_scale: ``data_config.preprocessing.scale``.
    """

    filters: int | None = None
    filters_rate: float | None = None
    max_stride: int | None = None
    output_stride: int | None = None
    section_strides: Mapping[str, int] = field(default_factory=dict[str, int])
    input_scale: float | None = None


def base_architecture(config: Path) -> BaseArchitecture:
    """Return what the training configuration *config* states of its network.

    A configuration without a ``unet`` block states only its scale, and one that
    does not read states nothing.

    Args:
        config: A training configuration, as :func:`training_config_in` finds it.
    """
    document = _read(config)
    scale = _scale(document)
    unet = value_at(document, "model_config", "backbone_config", "unet")
    if not is_str_mapping(unet):
        return BaseArchitecture(input_scale=scale)
    heads = value_at(document, "model_config", "head_configs")
    sections: dict[str, int] = {}
    for head in heads.values() if is_str_mapping(heads) else ():
        for name, section in head.items() if is_str_mapping(head) else ():
            stride = _positive_integer(value_at(section, "output_stride"))
            if stride is not None:
                _ = sections.setdefault(name, stride)
    return BaseArchitecture(
        filters=_positive_integer(unet.get("filters")),
        filters_rate=_positive_number(unet.get("filters_rate")),
        max_stride=_positive_integer(unet.get("max_stride")),
        output_stride=_positive_integer(unet.get("output_stride")),
        section_strides=sections,
        input_scale=scale,
    )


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


def scaled_stage_inputs(
    stages: Sequence[tuple[str, Path | None]],
    *,
    frame: tuple[int, int],
    crop: tuple[int, int] | None,
    input_scale: float | None,
) -> list[ScaledInput]:
    """Return the input that the graph resizes at each stage of an export.

    A single model takes the frame. In a top-down pair the centroid stage takes
    the frame and the instance stage takes the crop that the graph cuts.

    Args:
        stages: The name that the message gives a stage and the training config of
            its model, which gives the stride and the scale. A single model has
            one stage, a pair the centroid stage and then the instance stage.
        frame: The height and width of the traced frame.
        crop: The height and width of the crop that the instance stage is exported
            with, or ``None`` where it is not known.
        input_scale: What ``--input-scale`` overrides the configs' scales with, or
            ``None``.

    Returns:
        The inputs of the stages whose config declares the stride of the backbone
        and a scale, and whose size is known. The check leaves any other stage to
        sleap-nn.
    """
    inputs: list[ScaledInput] = []
    for index, (name, config) in enumerate(stages):
        instance_stage = index == 1
        size = crop if instance_stage else frame
        if config is None or size is None:
            continue
        document = _read(config)
        stride = _max_stride(value_at(document, "model_config", "backbone_config"))
        scale = input_scale if input_scale is not None else _scale(document)
        if stride is None or scale is None:
            continue
        kind: InputKind = "crop" if instance_stage else "frame"
        inputs.append(ScaledInput(name, kind, size[0], size[1], scale, stride))
    return inputs


def config_crop_size(config: Path) -> tuple[int, int] | None:
    """Return the ``crop_size`` of the model of *config* as ``(height, width)``.

    ``None`` when the config sets none or one that is not whole numbers.
    """
    crop = value_at(_read(config), "data_config", "preprocessing", "crop_size")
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


def _max_stride(backbones: object) -> int | None:
    """The ``max_stride`` of the one backbone that the config sets."""
    if not is_str_mapping(backbones):
        return None
    for backbone in backbones.values():
        stride = _positive_integer(value_at(backbone, "max_stride"))
        if stride is not None:
            return stride
    return None


def _positive_integer(value: object) -> int | None:
    """*value* when it is an integer above zero and not a flag, else ``None``."""
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return None


def _positive_number(value: object) -> float | None:
    """*value* as a float when it is a number above zero and not a flag."""
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        return float(value)
    return None


def _scale(document: object) -> float | None:
    """The preprocessing scale, the first of a list as sleap-nn reads it."""
    scale = value_at(document, "data_config", "preprocessing", "scale")
    if is_object_list(scale):
        scale = scale[0] if scale else None
    return _positive_number(scale)


def _whole_number(value: object) -> int | None:
    """*value* when it is an integer and not a flag, else ``None``."""
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None
