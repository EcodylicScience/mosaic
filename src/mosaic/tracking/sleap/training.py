"""Training a SLEAP model from a mosaic-owned labels file.

``sleap-nn train`` is configuration-driven, not flag-driven: it takes a directory
and the name of a YAML inside it, plus Hydra-style ``key=value`` overrides. So
training from mosaic means *writing* that YAML, which is what this module does --
mosaic owns the config, and the config is what makes a run reproducible.

**A generated config, not a template the user maintains.** The alternative is
asking for a config path, and then a run identifier means nothing: two runs with
the same mosaic parameters and different YAML on disk would share a name. What is
declared here reaches the identifier; what is not, cannot be varied.

**Everything sleap-nn can express is still reachable.** The typed fields are the
few decisions mosaic has an opinion about -- which head, which backbone, how long.
The rest is ``overrides``, passed through as Hydra assignments and folded into
identity, because a run trained with a different learning rate is a different
model whether or not mosaic has a field for it.

Requires:
    ``sleap-nn``, from a SLEAP install, run as ``sleap-nn train`` with the
    ``--config-dir`` / ``--config-name`` flags. sleap-nn has shipped only the
    ``sleap-nn`` script since 0.0.2. The ``sleap-nn-train`` script that mosaic
    used to run belonged to the ``sleap`` distribution (1.5.1 to 1.6.4), and
    sleap 1.6.5 removed it. The subcommand takes the same flags and works from
    sleap-nn 0.3.1, so running it drops no older environment. Tracking runs
    the same ``sleap-nn``, so the environment variables that point mosaic at
    SLEAP serve training too -- see :data:`mosaic.tracking.sleap.run.SLEAP_ENV`.
"""

from __future__ import annotations

import copy
import logging
import re
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final, Literal, NotRequired, TypedDict, get_args

import yaml

from mosaic.core.json_object import JSON_OBJECT
from mosaic.core.narrowing import is_str_mapping
from mosaic.core.pipeline.pretrained import (
    PRETRAINED_DIR_VARIABLE,
    TORCH_CHECKPOINTS_SUBFOLDER,
    stock_weights,
)
from mosaic.core.pipeline.subprocess_util import (
    ExplainedIdleTimeoutExpired,
    IdleTimeoutExpired,
    command_summary,
    run_supervised,
)
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.toolenv import subprocess_env, tool_invocation
from mosaic.tracking.common.override_keys import (
    HydraForm,
    OverrideCollision,
    colliding_overrides,
    hydra_config_path,
    split_hydra_key,
)
from mosaic.tracking.common.training_progress import lightning_epoch
from mosaic.tracking.sleap.labels import SleapLabelFiles
from mosaic.tracking.sleap.run import SLEAP_ENV, SleapError
from mosaic.tracking.sleap.stride import BaseArchitecture

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_EMBEDDING_OBJECTIVE",
    "IMAGENET_CHECKPOINTS",
    "PREPARED_EMBEDDING_OBJECTIVE",
    "SLEAP_LOADER_WORKER_KEYS",
    "SLEAP_NN_EXECUTABLE",
    "SLEAP_PROFILE_SETTINGS",
    "EmbeddingObjective",
    "EmbeddingPositiveScope",
    "EmbeddingSettings",
    "SleapBackbone",
    "SleapBackboneSize",
    "SleapHead",
    "SleapOptimizer",
    "SleapProfileSettings",
    "SleapTrainConfig",
    "SleapTrainSettings",
    "effective_train_config",
    "effective_train_settings",
    "embedding_settings",
    "largest_head_section",
    "loader_worker_keys_in",
    "refuse_overridden_max_stride_below_base_strides",
    "refuse_overridden_strides_above_max_stride",
    "sleap_device_overrides",
    "sleap_loader_overrides",
    "sleap_override_collisions",
    "sleap_override_names_setting",
    "sleap_train_config",
    "suggested_sleap_heads",
    "train_sleap",
]

SLEAP_NN_EXECUTABLE: Final = "sleap-nn"
"""Name of the executable that runs sleap-nn in its environment."""

_TRAIN_SUBCOMMAND: Final = "train"

_ACCELERATOR_FAMILIES: Final = frozenset({"cpu", "gpu", "mps"})
"""The accelerator families sleap-nn's ``trainer_accelerator`` names.

``auto`` is deliberately absent: it is sleap-nn's own default, so selecting it
means injecting nothing rather than injecting the word.
"""

SleapHead = Literal[
    "single_instance",
    "centroid",
    "centered_instance",
    "bottomup",
    "multi_class_bottomup",
    "multi_class_topdown",
    "embedding",
]
"""Which task the network is trained for.

``centroid`` and ``centered_instance`` are the two halves of a top-down model and
are trained separately; the pair is what inference is later handed, in that
order. A ``centered_instance`` or ``multi_class_topdown`` model needs a
``centroid`` training beside it, and inference refuses it alone. The
``single_instance``, ``bottomup`` and ``multi_class_bottomup`` heads each run
alone. The ``multi_class_`` heads add identity classification. ``embedding`` maps
each detection's crop to an appearance vector and predicts no pose.
"""


def suggested_sleap_heads(max_instances_per_frame: int) -> tuple[SleapHead, ...]:
    """Return the heads to train for labels with this many animals on one frame.

    One head when every labeled frame holds at most one animal, and the
    top-down pair, in the order inference takes it, otherwise. ``bottomup`` is
    the alternative for many animals and is a choice, not a suggestion.

    Args:
        max_instances_per_frame: The most animals on any one labeled frame.

    Raises:
        ValueError: *max_instances_per_frame* is negative.
    """
    if max_instances_per_frame < 0:
        msg = f"max_instances_per_frame={max_instances_per_frame} is negative."
        raise ValueError(msg)
    if max_instances_per_frame <= 1:
        return ("single_instance",)
    return ("centroid", "centered_instance")


@dataclass(frozen=True, slots=True)
class SleapProfileSettings:
    """The model settings of one pose head's SLEAP profile.

    Attributes:
        input_scale: ``data_config.preprocessing.scale``.
        filters: The UNet's base width.
        filters_rate: The UNet's width growth per level.
        max_stride: The backbone's ``max_stride``.
        output_stride: The stride of the head's confidence maps.
        rotation: The rotation bound of the augmentation, in degrees.
    """

    input_scale: float
    filters: int
    filters_rate: float
    max_stride: int
    output_stride: int
    rotation: float


_ROTATION_DEGREES: Final = 180.0

SLEAP_PROFILE_SETTINGS: Final[Mapping[SleapHead, SleapProfileSettings]] = {
    "centroid": SleapProfileSettings(0.5, 16, 2.0, 16, 2, _ROTATION_DEGREES),
    "centered_instance": SleapProfileSettings(1.0, 24, 2.0, 16, 4, _ROTATION_DEGREES),
    "single_instance": SleapProfileSettings(1.0, 16, 2.0, 16, 2, _ROTATION_DEGREES),
    "bottomup": SleapProfileSettings(1.0, 16, 2.0, 32, 4, _ROTATION_DEGREES),
    "multi_class_bottomup": SleapProfileSettings(1.0, 16, 1.5, 8, 2, _ROTATION_DEGREES),
    "multi_class_topdown": SleapProfileSettings(1.0, 16, 1.5, 16, 2, _ROTATION_DEGREES),
}
"""The settings that each pose head's unset fields take on a unet backbone.

The rows copy the profiles that SLEAP ships: ``baseline.centroid``,
``baseline_medium_rf.topdown`` (``centered_instance``),
``baseline_medium_rf.single``, ``baseline_medium_rf.bottomup``,
``baseline.multi_class_bottomup`` and ``baseline.multi_class_topdown``. Each
sets ``rotation_min`` to -180 and ``rotation_max`` to 180.
"""


SleapBackbone = Literal["unet", "convnext", "swint"]
"""The feature extractor. Orthogonal to the head, which is why it is its own
field rather than folded into a single model name."""

_HEAD_SECTIONS: Final[Mapping[SleapHead, tuple[str, ...]]] = {
    "single_instance": ("confmaps",),
    "centroid": ("confmaps",),
    "centered_instance": ("confmaps",),
    "bottomup": ("confmaps", "pafs"),
    "multi_class_bottomup": ("confmaps", "class_maps"),
    "multi_class_topdown": ("confmaps", "class_vectors"),
    "embedding": ("embedding",),
}
"""The output sections each head owns, which must be present for sleap-nn to fill.

An empty head block is **not** the same as a defaulted one. sleap-nn merges what
is written here over its own structured config, where every section defaults to
``None``; it then walks the head's sections looking for ``part_names`` and
``edges`` to fill in from the labels file, and a section left at ``None`` has no
keys to walk. Writing ``{head: {}}`` therefore reaches
``AttributeError: 'NoneType' object has no attribute 'keys'`` inside
``model_trainer._setup_head_config`` before training starts. Naming each section
as an empty mapping instantiates it at its own defaults, which is what leaves
``part_names`` and ``edges`` present-and-``None`` for sleap-nn to complete.

Listed here rather than derived from sleap-nn's classes because mosaic never
imports it: the tool lives in its own environment, and this file is the record of
what mosaic asks of it.
"""


_EMBEDDING_DIM: Final = 128
"""The length of an appearance vector, sleap-nn's default."""

SleapBackboneSize = Literal["tiny", "small", "base", "large"]
"""The size of a convnext or swint backbone. swint has no ``large``."""

SleapOptimizer = Literal["Adam", "AdamW"]
"""The optimizers sleap-nn names."""

type _HierarchicalBackbone = Literal["convnext", "swint"]


@dataclass(frozen=True, slots=True)
class _ImagenetWeights:
    """One torchvision weights enum and the checkpoint file it downloads."""

    enum: str
    """The name sleap-nn reads from ``pre_trained_weights``."""

    checkpoint: str
    """The base name of the enum's download URL, the file torch.hub caches."""


_IMAGENET_WEIGHTS: Final[
    Mapping[_HierarchicalBackbone, Mapping[SleapBackboneSize, _ImagenetWeights]]
] = {
    "convnext": {
        "tiny": _ImagenetWeights("ConvNeXt_Tiny_Weights", "convnext_tiny-983f1562.pth"),
        "small": _ImagenetWeights(
            "ConvNeXt_Small_Weights", "convnext_small-0c510722.pth"
        ),
        "base": _ImagenetWeights("ConvNeXt_Base_Weights", "convnext_base-6075fbad.pth"),
        "large": _ImagenetWeights(
            "ConvNeXt_Large_Weights", "convnext_large-ea097f82.pth"
        ),
    },
    "swint": {
        "tiny": _ImagenetWeights("Swin_T_Weights", "swin_t-704ceda3.pth"),
        "small": _ImagenetWeights("Swin_S_Weights", "swin_s-5e29d889.pth"),
        "base": _ImagenetWeights("Swin_B_Weights", "swin_b-68c6b09e.pth"),
    },
}
"""The ImageNet weights sleap-nn loads, by backbone and size."""

IMAGENET_CHECKPOINTS: Final[Mapping[str, str]] = {
    weights.enum: weights.checkpoint
    for sizes in _IMAGENET_WEIGHTS.values()
    for weights in sizes.values()
}
"""The checkpoint file torch.hub caches for each ImageNet weights enum, by enum name."""

_STOCK_WEIGHTS_REMEDY: Final = (
    f"unset {PRETRAINED_DIR_VARIABLE} to let sleap-nn download it, "
    "or set pretrained_backbone to false"
)
"""The ending of the message that names a checkpoint the folder lacks."""

_SLEAP_NN_BACKBONE_SIZE: Final[SleapBackboneSize] = "tiny"
_SLEAP_NN_STEM_STRIDE: Final = 2
_STRIDE_PER_STEM_STRIDE: Final = 16
"""sleap-nn sets a convnext or swint ``max_stride`` to 16 times its stem stride."""

_UNET_EMBEDDING_MAX_STRIDE: Final = 16
"""The UNet's default ``max_stride``, at which an embedding head pools."""

_CACHED_PIPELINE: Final = "torch_dataset_cache_img_memory"
_STREAMED_PIPELINE: Final = "torch_dataset"

EMBEDDING_SELECT_METRIC_MODES: Final[Mapping[str, Literal["min", "max"]]] = {
    "rank1": "max",
    "mAP": "max",
    "auc": "max",
    "knn_acc": "max",
    "eer": "min",
}
"""The ``eval.select_metric`` values of an embedding run, each with its checkpoint mode.

sleap-nn's own mapping, from ``ModelTrainer._setup_loggers_callbacks``.
"""

EMBEDDING_SELECT_METRIC: Final = "rank1"
"""sleap-nn's default ``eval.select_metric`` for an embedding run."""


@dataclass(frozen=True, slots=True)
class SleapTrainSettings:
    """The backbone and training settings of a document, each ``None`` when unset.

    An unset setting writes nothing for a pose head, which keeps sleap-nn's
    default. For the ``embedding`` head it takes the value of the measured
    embedding training: a batch of 64, a tiny backbone with its ImageNet
    weights at stem stride 4, AdamW at a learning rate of 1e-4, the images'
    own channels, and no image cache.

    Attributes:
        batch_size: Samples per batch of both data loaders.
        backbone_size: The convnext or swint ``model_type``.
        pretrained_backbone: Whether a convnext or swint backbone starts from
            the ImageNet weights of its size.
        stem_stride: The stride of a convnext or swint stem. Its kernel stays at
            sleap-nn's 4, the one kernel the ImageNet weights load into.
        max_stride: The backbone's ``max_stride``.
        optimizer: ``trainer_config.optimizer_name``.
        learning_rate: ``trainer_config.optimizer.lr``.
        ensure_grayscale: ``data_config.preprocessing.ensure_grayscale``.
        cache_images: Whether sleap-nn caches the decoded images in memory.
        input_scale: ``data_config.preprocessing.scale``, the resolution the
            model trains at and ``predict`` reads back per stage.
        filters: The UNet's base width, ``unet.filters``.
        rotation: The augmentation's rotation bound in degrees. Each sample
            turns by an angle from ``-rotation`` to ``rotation``.
        filters_rate: The UNet's width growth per level, ``unet.filters_rate``.
        output_stride: The stride of the confidence maps, written to the
            backbone and to each head section.
    """

    batch_size: int | None = None
    backbone_size: SleapBackboneSize | None = None
    pretrained_backbone: bool | None = None
    stem_stride: int | None = None
    max_stride: int | None = None
    optimizer: SleapOptimizer | None = None
    learning_rate: float | None = None
    ensure_grayscale: bool | None = None
    cache_images: bool | None = None
    input_scale: float | None = None
    filters: int | None = None
    rotation: float | None = None
    filters_rate: float | None = None
    output_stride: int | None = None


_UNSET_TRAIN_SETTINGS: Final = SleapTrainSettings()

_EMBEDDING_BATCH_SIZE: Final = 64
_EMBEDDING_STEM_STRIDE: Final = 4
_EMBEDDING_OPTIMIZER: Final[SleapOptimizer] = "AdamW"
_EMBEDDING_LEARNING_RATE: Final = 1e-4
"""The measured embedding training's values for an embedding head's unset settings."""


def _or[T](value: T | None, default: T) -> T:
    return default if value is None else value


def _hierarchical(backbone: SleapBackbone) -> _HierarchicalBackbone | None:
    match backbone:
        case "convnext" | "swint":
            return backbone
        case "unet":
            return None


def effective_train_settings(
    head: SleapHead, backbone: SleapBackbone, settings: SleapTrainSettings
) -> SleapTrainSettings:
    """The settings a document writes, after the head's defaults fill *settings*.

    A pose head's settings are *settings*. An embedding head fills each unset
    setting with the measured training's value, except the convnext and swint
    settings on a UNet. Its ``max_stride`` is 16 times the stem stride on
    convnext and swint, and 16 on a UNet.

    Raises:
        ValueError: A combination sleap-nn refuses, or one whose value sleap-nn
            replaces: ``backbone_size``, ``pretrained_backbone`` true or
            ``stem_stride`` with ``unet``, ``backbone_size`` ``large`` with
            ``swint``, ``filters`` with convnext or swint, whose width is
            ``backbone_size``, a convnext or swint ``max_stride`` other than 16
            times the stem stride, ``ensure_grayscale`` with ``pretrained_backbone``
            on a pose head, which sleap-nn trains on RGB, ``filters_rate`` with
            convnext or swint, ``rotation`` or ``output_stride`` on the
            embedding head, or an ``output_stride`` that is not a power of two
            or exceeds ``max_stride``. The message names the fields.
    """
    hierarchical = _hierarchical(backbone)
    if hierarchical is not None and settings.filters is not None:
        msg = (
            f"filters applies to a unet backbone, not to {hierarchical}. Its "
            "width is set by backbone_size."
        )
        raise ValueError(msg)
    if hierarchical is not None and settings.filters_rate is not None:
        msg = (
            f"filters_rate applies to a unet backbone, not to {hierarchical}. "
            "Its width is set by backbone_size."
        )
        raise ValueError(msg)
    _refuse_stride_and_rotation(head, backbone, settings)
    if hierarchical is None:
        for name, refused in (
            ("backbone_size", settings.backbone_size is not None),
            ("pretrained_backbone", settings.pretrained_backbone is True),
            ("stem_stride", settings.stem_stride is not None),
        ):
            if refused:
                msg = f"{name} applies to a convnext or swint backbone, not to unet."
                raise ValueError(msg)
    if (
        head != "embedding"
        and settings.pretrained_backbone is True
        and settings.ensure_grayscale is True
    ):
        msg = (
            "pretrained_backbone with ensure_grayscale trains a pose head on "
            "RGB images: sleap-nn converts them for the ImageNet weights. Unset "
            "ensure_grayscale or pretrained_backbone."
        )
        raise ValueError(msg)
    if head == "embedding":
        if hierarchical is None:
            stem_stride = None
            max_stride = _or(settings.max_stride, _UNET_EMBEDDING_MAX_STRIDE)
        else:
            stem_stride = _or(settings.stem_stride, _EMBEDDING_STEM_STRIDE)
            max_stride = _or(settings.max_stride, _STRIDE_PER_STEM_STRIDE * stem_stride)
        settings = SleapTrainSettings(
            batch_size=_or(settings.batch_size, _EMBEDDING_BATCH_SIZE),
            backbone_size=(
                None
                if hierarchical is None
                else _or(settings.backbone_size, _SLEAP_NN_BACKBONE_SIZE)
            ),
            pretrained_backbone=(
                settings.pretrained_backbone
                if hierarchical is None
                else _or(settings.pretrained_backbone, True)
            ),
            stem_stride=stem_stride,
            max_stride=max_stride,
            optimizer=_or(settings.optimizer, _EMBEDDING_OPTIMIZER),
            learning_rate=_or(settings.learning_rate, _EMBEDDING_LEARNING_RATE),
            ensure_grayscale=_or(settings.ensure_grayscale, False),
            cache_images=_or(settings.cache_images, False),
            input_scale=settings.input_scale,
            filters=settings.filters,
            rotation=settings.rotation,
            filters_rate=settings.filters_rate,
            output_stride=settings.output_stride,
        )
    if hierarchical is not None:
        _refuse_hierarchical_settings(hierarchical, settings)
    return settings


def _following_base(
    backbone: SleapBackbone,
    settings: SleapTrainSettings,
    base: BaseArchitecture | None,
) -> SleapTrainSettings:
    """*settings*, each unset one that *base* states set to the base's value."""
    if base is None:
        return settings
    settings = replace(
        settings, input_scale=_or(settings.input_scale, base.input_scale)
    )
    if backbone != "unet":
        return settings
    return replace(
        settings,
        filters=_or(settings.filters, base.filters),
        filters_rate=_or(settings.filters_rate, base.filters_rate),
        max_stride=_or(settings.max_stride, base.max_stride),
        output_stride=_or(settings.output_stride, base.output_stride),
    )


def _base_stride_above(
    head: SleapHead, max_stride: int, base: BaseArchitecture
) -> tuple[str, int] | None:
    """The largest stride that *base* states above *max_stride*, with what holds it.

    The name is ``"<section> section"`` or ``"backbone"``. ``None`` when *base*
    states no stride above *max_stride*.
    """
    strides = {
        f"{section} section": base.section_strides[section]
        for section in _HEAD_SECTIONS[head]
        if section in base.section_strides
    }
    if base.output_stride is not None:
        strides["backbone"] = base.output_stride
    if not strides:
        return None
    name, stride = max(strides.items(), key=lambda named: named[1])
    return (name, stride) if stride > max_stride else None


def _refuse_max_stride_below_base_strides(
    head: SleapHead,
    backbone: SleapBackbone,
    settings: SleapTrainSettings,
    base: BaseArchitecture,
) -> None:
    """Refuse a stated ``max_stride`` below a stride that *base* states.

    sleap-nn raises ``max_stride`` to the largest stride of the document without
    a message, so the run would train at a stride that its identifier does not
    name.
    """
    max_stride = settings.max_stride
    if max_stride is None or backbone != "unet":
        return
    above = _base_stride_above(head, max_stride, base)
    if above is not None:
        name, stride = above
        msg = (
            f"base_model gives the {name} a stride of {stride}, above "
            f"max_stride={max_stride}, and sleap-nn would raise max_stride to "
            "it. Unset max_stride, or raise it."
        )
        raise ValueError(msg)


def refuse_overridden_max_stride_below_base_strides(
    overrides: Mapping[str, JsonValue],
    *,
    head: SleapHead,
    backbone: SleapBackbone,
    base: BaseArchitecture,
) -> None:
    """Refuse an overridden ``max_stride`` below a stride that *base* states.

    The override counterpart of the check that
    :func:`sleap_train_config` makes of a stated ``max_stride``. Only an
    integer override of a unet's ``max_stride`` is judged.

    Args:
        overrides: The ``sleap_overrides`` bag.
        head: The typed head, a pose head.
        backbone: The typed backbone.
        base: What the training configuration of the fine-tune's base states.

    Raises:
        ValueError: An override of ``max_stride`` is below a section stride or
            the backbone stride of *base*.
    """
    if backbone != "unet":
        return
    given = _overridden_integers(
        overrides, _setting_paths("max_stride", head, backbone)
    )
    overridden = next(iter(given.values()), None)
    if overridden is None:
        return
    above = _base_stride_above(head, overridden, base)
    if above is not None:
        name, stride = above
        msg = (
            f"base_model gives the {name} a stride of {stride}, above the "
            f"max_stride={overridden} that sleap_overrides sets, and sleap-nn "
            "would raise max_stride to it. Raise max_stride in sleap_overrides, "
            "or drop it."
        )
        raise ValueError(msg)


def _refuse_stride_and_rotation(
    head: SleapHead, backbone: SleapBackbone, settings: SleapTrainSettings
) -> None:
    """Refuse a ``rotation`` or ``output_stride`` that the *head* cannot take.

    A convnext or swint ``max_stride`` is always known, 16 times the stem
    stride, so the ``output_stride`` bound holds there with ``max_stride`` unset.
    """
    if head == "embedding":
        if settings.rotation is not None:
            msg = (
                "rotation does not apply to the embedding head, which keeps its "
                "own appearance-preserving augmentation. Set "
                "data_config.augmentation_config.geometric.rotation_min and "
                "rotation_max in sleap_overrides to change it."
            )
            raise ValueError(msg)
        if settings.output_stride is not None:
            msg = (
                "output_stride does not apply to the embedding head, which "
                "pools at max_stride. Set max_stride instead."
            )
            raise ValueError(msg)
        return
    stride = settings.output_stride
    if stride is None:
        return
    if stride & (stride - 1):
        msg = (
            f"output_stride={stride} is not a power of two, which the "
            "network's upsampling levels need."
        )
        raise ValueError(msg)
    max_stride = settings.max_stride
    if max_stride is None and _hierarchical(backbone) is not None:
        stem_stride = _or(settings.stem_stride, _SLEAP_NN_STEM_STRIDE)
        max_stride = _STRIDE_PER_STEM_STRIDE * stem_stride
    if max_stride is None:
        return
    if stride > max_stride:
        msg = (
            f"output_stride={stride} exceeds max_stride={max_stride}. "
            "Lower output_stride or raise max_stride."
        )
        raise ValueError(msg)
    section, section_stride = largest_head_section(head, stride)
    if section_stride > max_stride:
        msg = (
            f"output_stride={stride} gives the {section} section a stride of "
            f"{section_stride}, above max_stride={max_stride}, and sleap-nn would "
            "raise max_stride to it. Lower output_stride or raise max_stride."
        )
        raise ValueError(msg)


def _refuse_hierarchical_settings(
    backbone: _HierarchicalBackbone, settings: SleapTrainSettings
) -> None:
    size = settings.backbone_size
    if size is not None and size not in _IMAGENET_WEIGHTS[backbone]:
        sizes = ", ".join(_IMAGENET_WEIGHTS[backbone])
        msg = f"backbone_size {size!r} is not a {backbone} size. It is one of {sizes}."
        raise ValueError(msg)
    stem_stride = _or(settings.stem_stride, _SLEAP_NN_STEM_STRIDE)
    derived = _STRIDE_PER_STEM_STRIDE * stem_stride
    if settings.max_stride is not None and settings.max_stride != derived:
        msg = (
            f"max_stride {settings.max_stride} differs from the {derived} that "
            f"sleap-nn sets for a {backbone} backbone at stem stride "
            f"{stem_stride}, 16 times the stem stride. Set stem_stride instead."
        )
        raise ValueError(msg)


def _backbone_block(
    head: SleapHead, backbone: SleapBackbone, settings: SleapTrainSettings
) -> dict[str, object]:
    """The backbone's block, holding each setting that is set."""
    block: dict[str, object] = {}
    hierarchical = _hierarchical(backbone)
    if hierarchical is not None:
        if settings.backbone_size is not None:
            block["model_type"] = settings.backbone_size
        if settings.pretrained_backbone:
            size: SleapBackboneSize = _or(
                settings.backbone_size, _SLEAP_NN_BACKBONE_SIZE
            )
            block["pre_trained_weights"] = _IMAGENET_WEIGHTS[hierarchical][size].enum
        if settings.stem_stride is not None:
            block["stem_patch_stride"] = settings.stem_stride
    if settings.filters is not None:
        block["filters"] = settings.filters
    if settings.filters_rate is not None:
        block["filters_rate"] = settings.filters_rate
    if settings.output_stride is not None:
        block["output_stride"] = settings.output_stride
    if settings.max_stride is not None:
        block["max_stride"] = settings.max_stride
        if head == "embedding":
            block["output_stride"] = settings.max_stride
    return block


_SECTION_STRIDE_RATIO: Final[Mapping[str, int]] = {
    "confmaps": 1,
    "pafs": 2,
    "class_maps": 2,
}
"""Each section's output stride as a multiple of the confidence maps' stride.

``class_vectors`` is absent: it pools at the backbone's ``max_stride``.
"""


def _head_block(
    head: SleapHead,
    settings: SleapTrainSettings,
    base_sections: Mapping[str, int],
) -> dict[str, object]:
    """The head's block, naming each section and holding its stride when set.

    A section that *base_sections* states takes that stride. Another follows the
    confidence maps' stride by its ratio. ``class_vectors`` pools at
    ``max_stride``. Without one it takes the confidence maps' stride, the
    smallest of the section strides, so the backbone's stride that sleap-nn
    derives from the sections stays the smallest and a ``max_stride`` in
    ``sleap_overrides`` still governs.
    """
    block: dict[str, object] = {section: {} for section in _HEAD_SECTIONS[head]}
    stride = settings.output_stride
    for section in block:
        if section in base_sections:
            block[section] = {"output_stride": base_sections[section]}
    if stride is None:
        return block
    for section, ratio in _SECTION_STRIDE_RATIO.items():
        if section in block and section not in base_sections:
            block[section] = {"output_stride": stride * ratio}
    if "class_vectors" in block and "class_vectors" not in base_sections:
        block["class_vectors"] = {"output_stride": _or(settings.max_stride, stride)}
    return block


def largest_head_section(head: SleapHead, output_stride: int) -> tuple[str, int]:
    """The section of *head* with the largest stride, and that stride.

    *output_stride* is the stride of the confidence maps and the other sections
    follow it. ``class_vectors`` pools at ``max_stride`` and is not counted.
    sleap-nn raises the backbone's ``max_stride`` to the largest section stride,
    so a document whose ``max_stride`` is below this trains at another stride
    than it states.
    """
    return max(
        (
            (section, output_stride * ratio)
            for section, ratio in _SECTION_STRIDE_RATIO.items()
            if section in _HEAD_SECTIONS[head]
        ),
        key=lambda section_stride: section_stride[1],
    )


EmbeddingPositiveScope = Literal["global_id", "tracklet", "aug_view"]
"""What makes two crops one identity: one track name across the labels, one
track within a video, or two augmented views of one crop."""

EmbeddingNegativeSource = Literal["same_frame", "in_batch"]
"""Where the crops of other identities come from."""

EmbeddingLoss = Literal["supcon"]
"""The contrastive loss."""

EmbeddingSampler = Literal["pk", "within_video"]
"""How a batch is drawn: groups of identities across the labels, or within one
video."""


@dataclass(frozen=True, slots=True)
class EmbeddingObjective:
    """The contrastive objective of an embedding head, every term of it.

    The document states every term rather than leaving any to sleap-nn. A
    run id then names the objective that trained even when a later sleap-nn release
    changes a default.
    """

    positive_scope: EmbeddingPositiveScope
    aug_views: int
    negative_sources: tuple[EmbeddingNegativeSource, ...]
    exclude_same_track: bool
    restrict_same_video: bool
    loss: EmbeddingLoss
    temperature: float
    sampler: EmbeddingSampler
    groups_per_batch: int
    samples_per_group: int
    use_projection: bool
    projection_dim: int

    def document(self) -> dict[str, JsonValue]:
        """The ``objective`` block of the head leaf, in sleap-nn's layout."""
        return {
            "positives": {"scope": self.positive_scope, "aug_views": self.aug_views},
            "negatives": {
                "sources": list(self.negative_sources),
                "exclude_same_track": self.exclude_same_track,
                "restrict_same_video": self.restrict_same_video,
            },
            "loss": {"name": self.loss, "temperature": self.temperature},
            "sampler": {
                "kind": self.sampler,
                "groups_per_batch": self.groups_per_batch,
                "samples_per_group": self.samples_per_group,
            },
            "use_projection": self.use_projection,
            "projection_dim": self.projection_dim,
        }


DEFAULT_EMBEDDING_OBJECTIVE: Final = EmbeddingObjective(
    positive_scope="global_id",
    aug_views=2,
    negative_sources=("same_frame", "in_batch"),
    exclude_same_track=True,
    restrict_same_video=False,
    loss="supcon",
    temperature=0.1,
    sampler="pk",
    groups_per_batch=8,
    samples_per_group=16,
    use_projection=True,
    projection_dim=128,
)
"""sleap-nn 0.3.5's default objective, for every labels reference other than a
``prepare-embedding-data`` run id."""

PREPARED_EMBEDDING_OBJECTIVE: Final = EmbeddingObjective(
    positive_scope="tracklet",
    aug_views=2,
    negative_sources=("same_frame", "in_batch"),
    exclude_same_track=True,
    restrict_same_video=True,
    loss="supcon",
    temperature=0.1,
    sampler="within_video",
    groups_per_batch=8,
    samples_per_group=8,
    use_projection=True,
    projection_dim=128,
)
"""The objective for labels that a ``prepare-embedding-data`` run cut.

Their tracks are a tracker's tracks, one video each. Positives are the crops of
one track, and negatives come from the same video.
"""

_EMBEDDING_AUGMENTATION: Final[dict[str, JsonValue]] = {
    "geometric": {
        "rotation_min": -10.0,
        "rotation_max": 10.0,
        "scale_min": 1.0,
        "scale_max": 1.0,
        "translate_width": 0.05,
        "translate_height": 0.05,
        "affine_p": 1.0,
        "erase_p": 0.0,
        "flip_p": 0.0,
    },
    "intensity": {"contrast_p": 0.0, "brightness_p": 0.0, "gaussian_noise_p": 0.0},
}
"""Augmentation that keeps appearance cues: small rotations and shifts only.

A flip, an erased patch or an intensity change can remove the mark that tells
two animals apart. The values are a starting point that no comparison chose.
"""


class _PreprocessingConfig(TypedDict):
    ensure_rgb: bool
    ensure_grayscale: bool
    # Written when its setting is set.
    scale: NotRequired[float]


class _IdentityConfig(TypedDict):
    track_names_are_global: bool


class _DataConfig(TypedDict):
    train_labels_path: list[str]
    # sleap_train_config writes exactly one of these two.
    val_labels_path: NotRequired[list[str]]
    validation_fraction: NotRequired[float]
    provider: str
    preprocessing: _PreprocessingConfig
    # Written when its setting is set, and for the embedding head.
    data_pipeline_fw: NotRequired[str]
    # Written for the embedding head only.
    identity: NotRequired[_IdentityConfig]
    # Written for the embedding head, and beside a set rotation.
    use_augmentations_train: NotRequired[bool]
    augmentation_config: NotRequired[dict[str, JsonValue]]


class _ModelConfig(TypedDict):
    backbone_config: dict[str, dict[str, object]]
    head_configs: dict[str, dict[str, object]]
    # Written for the embedding head only.
    init_weights: NotRequired[str]
    # sleap_train_config writes both or neither, from one base checkpoint.
    pretrained_backbone_weights: NotRequired[str]
    pretrained_head_weights: NotRequired[str]


class _LoaderConfig(TypedDict):
    batch_size: int


class _OptimizerConfig(TypedDict):
    lr: float


class _EvalConfig(TypedDict):
    enabled: bool
    frequency: int


class _CheckpointConfig(TypedDict):
    monitor: str
    mode: Literal["min", "max"]


class _TrainerConfig(TypedDict):
    max_epochs: int
    seed: int
    save_ckpt: bool
    ckpt_dir: str
    run_name: str
    # Written when their setting is set, and for the embedding head.
    train_data_loader: NotRequired[_LoaderConfig]
    val_data_loader: NotRequired[_LoaderConfig]
    optimizer_name: NotRequired[SleapOptimizer]
    optimizer: NotRequired[_OptimizerConfig]
    # Written for the embedding head only.
    trainer_devices: NotRequired[int]
    eval: NotRequired[_EvalConfig]
    model_ckpt: NotRequired[_CheckpointConfig]


class SleapTrainConfig(TypedDict):
    """The sleap-nn configuration document mosaic writes.

    Typed rather than a bare mapping so the sections can be read back and
    asserted on -- a config is the whole of what a run was, and a test that
    cannot index it can only check that a file exists.
    """

    data_config: _DataConfig
    model_config: _ModelConfig
    trainer_config: _TrainerConfig


def sleap_train_config(
    labels: SleapLabelFiles,
    run_root: Path,
    *,
    head: SleapHead,
    backbone: SleapBackbone,
    max_epochs: int,
    seed: int,
    validation_fraction: float,
    base_weights: Path | None,
    run_name: str,
    objective: EmbeddingObjective = DEFAULT_EMBEDDING_OBJECTIVE,
    settings: SleapTrainSettings = _UNSET_TRAIN_SETTINGS,
    select_metric: str = EMBEDDING_SELECT_METRIC,
    base: BaseArchitecture | None = None,
) -> SleapTrainConfig:
    """The training configuration, as the mapping that is written to YAML.

    Built rather than templated so it can be asserted on without running anything, which
    is what the tests do. The training files of *labels* are written as
    ``train_labels_path`` and its validation files as ``val_labels_path``, each in
    order. *validation_fraction* is written only when *labels* has no validation
    file. A *base_weights* checkpoint is written as both
    ``model_config.pretrained_backbone_weights`` and
    ``model_config.pretrained_head_weights``, sleap-nn's fine-tune mapping. The run
    starts from the base's weights at epoch zero.

    The ``embedding`` head's leaf holds the vector length, the backbone's output stride
    and every term of *objective*. No other head reads *objective*, and its default
    suits only labels that no ``prepare-embedding-data`` run cut. A caller building an
    embedding document chooses it with
    :func:`mosaic.tracking.ops.train_sleap.embedding_objective`. That head's document
    also declares track names per video, augments, and trains on one device. It
    initializes with xavier, evaluates every epoch, and keeps the checkpoint with the
    best validation *select_metric*, the ``eval.select_metric`` that sleap-nn
    early-stops an embedding run on. No other head reads *select_metric*.

    Each of *settings* is written at its sleap-nn key, as
    :func:`effective_train_settings` fills it for *head*.

    *base* is what the training configuration of a pose head's *base_weights*
    states. Each of ``filters``, ``filters_rate``, ``max_stride``,
    ``output_stride`` and ``input_scale`` that *settings* leaves unset and *base*
    states is written with the base's value, and so is the ``output_stride`` of
    each head section that *base* states while *settings* states no
    ``output_stride``. The strides of *base* are not judged against each other,
    since sleap-nn made them consistent when it saved the base, but a stated
    ``max_stride`` is judged against them. A base states no architecture to a
    convnext or swint backbone, which takes only its scale. An embedding head
    ignores *base*.

    Raises:
        ValueError: *settings* holds a combination that :func:`effective_train_settings`
            refuses, an embedding *select_metric* is not one of
            :data:`EMBEDDING_SELECT_METRIC_MODES`, or a stated ``max_stride`` is
            below a stride of *base*.
    """
    if head == "embedding":
        base = None
    following = _following_base(backbone, settings, base)
    if base is not None and settings.output_stride is None:
        _refuse_max_stride_below_base_strides(head, backbone, settings, base)
        # The base's strides were made consistent when sleap-nn saved it, and
        # its head sections need not follow the ratio that a stated
        # output_stride gives them.
        effective = replace(
            effective_train_settings(
                head, backbone, replace(following, output_stride=None)
            ),
            output_stride=following.output_stride,
        )
    else:
        effective = effective_train_settings(head, backbone, following)
    data_config: _DataConfig = {
        "train_labels_path": [str(path) for path in labels.train],
        "provider": "LabelsReader",
        # Written at sleap-nn's own defaults, and only because sleap-nn reads
        # these two off the *unmerged* document. ``run_training`` completes the
        # config through ``verify_training_cfg`` and keeps the result on
        # ``trainer.config``, but its post-training evaluation reaches back to
        # the raw ``config`` for ``ensure_rgb`` / ``ensure_grayscale`` -- so a
        # config that omits them trains to completion, writes its checkpoint,
        # and then dies on the evaluation pass with
        # ``ConfigAttributeError: Key 'preprocessing' is not in struct``.
        # Stating them changes no behavior and keeps the run from ending on an
        # error after the model is already on disk.
        "preprocessing": {
            "ensure_rgb": False,
            "ensure_grayscale": _or(effective.ensure_grayscale, False),
        },
    }
    if effective.input_scale is not None:
        data_config["preprocessing"]["scale"] = effective.input_scale
    if effective.cache_images is not None:
        data_config["data_pipeline_fw"] = (
            _CACHED_PIPELINE if effective.cache_images else _STREAMED_PIPELINE
        )
    if labels.validation:
        data_config["val_labels_path"] = [str(path) for path in labels.validation]
    else:
        data_config["validation_fraction"] = validation_fraction
    base_sections: Mapping[str, int] = (
        base.section_strides
        if base is not None and settings.output_stride is None
        else {}
    )
    model_config: _ModelConfig = {
        # The backbone takes an empty block: its fields carry real defaults, so
        # merging one over sleap-nn's structured config yields those. A head
        # does not -- see ``_HEAD_SECTIONS``.
        "backbone_config": {backbone: _backbone_block(head, backbone, effective)},
        "head_configs": {head: _head_block(head, effective, base_sections)},
    }
    if effective.rotation is not None:
        data_config["use_augmentations_train"] = True
        augmentation: dict[str, JsonValue] = {
            "geometric": {
                "rotation_min": -effective.rotation,
                "rotation_max": effective.rotation,
            }
        }
        data_config["augmentation_config"] = augmentation
    if base_weights is not None:
        model_config["pretrained_backbone_weights"] = str(base_weights)
        model_config["pretrained_head_weights"] = str(base_weights)
    trainer_config: _TrainerConfig = {
        "max_epochs": max_epochs,
        "seed": seed,
        "save_ckpt": True,
        "ckpt_dir": str(run_root),
        "run_name": run_name,
    }
    if effective.batch_size is not None:
        trainer_config["train_data_loader"] = {"batch_size": effective.batch_size}
        trainer_config["val_data_loader"] = {"batch_size": effective.batch_size}
    if effective.optimizer is not None:
        trainer_config["optimizer_name"] = effective.optimizer
    if effective.learning_rate is not None:
        trainer_config["optimizer"] = {"lr": effective.learning_rate}
    if head == "embedding":
        model_config["head_configs"][head]["embedding"] = {
            "embedding_dim": _EMBEDDING_DIM,
            "output_stride": effective.max_stride,
            "objective": objective.document(),
        }
        model_config["init_weights"] = "xavier"
        identity: _IdentityConfig = {"track_names_are_global": False}
        data_config["identity"] = identity
        data_config["use_augmentations_train"] = True
        data_config["augmentation_config"] = copy.deepcopy(_EMBEDDING_AUGMENTATION)
        trainer_config["trainer_devices"] = 1
        trainer_config["eval"] = {"enabled": True, "frequency": 1}
        mode = EMBEDDING_SELECT_METRIC_MODES.get(select_metric)
        if mode is None:
            accepted = ", ".join(EMBEDDING_SELECT_METRIC_MODES)
            msg = (
                f"select_metric is {select_metric!r}, and sleap-nn selects an "
                f"embedding checkpoint on one of {accepted}."
            )
            raise ValueError(msg)
        trainer_config["model_ckpt"] = {
            "monitor": f"eval/val/{select_metric}",
            "mode": mode,
        }
    return {
        "data_config": data_config,
        "model_config": model_config,
        "trainer_config": trainer_config,
    }


def _declared_keys(node: Mapping[str, object], prefix: str = "") -> frozenset[str]:
    """Every dotted key *node* carries, at every depth.

    Derived from the document rather than listed, so a key added to
    :func:`sleap_train_config` changes how an override naming it is rendered
    without anyone remembering to say so here.
    """
    keys: set[str] = set()
    for name, value in node.items():
        dotted = f"{prefix}{name}"
        keys.add(dotted)
        if is_str_mapping(value):
            keys |= _declared_keys(value, f"{dotted}.")
    return frozenset(keys)


def _rendered_key(declared: frozenset[str], key: str) -> tuple[HydraForm, str]:
    """The Hydra form in which *key* reaches sleap-nn, and the dotted path it names.

    ``sleap_train_config`` writes a deliberately minimal document, so most of
    what sleap-nn exposes has no key in it -- and Hydra refuses a bare
    assignment to a key the config it composed does not already hold, with
    ``Could not override '<key>'``. Every override therefore has to know whether
    mosaic happened to write its key, which is not a thing a caller can be
    expected to know. So a bare key that *declared* lacks is spelled with ``+``.
    A caller who wrote a Hydra form has answered the question, and the form is
    kept.
    """
    form, path = split_hydra_key(key)
    if not form and key not in declared:
        return "+", path
    return form, path


def _hydra_assignment(declared: frozenset[str], key: str, value: JsonValue) -> str:
    """One Hydra argument, with its key in :func:`_rendered_key`'s form.

    A deletion whose value is ``None`` carries no value.
    """
    form, path = _rendered_key(declared, key)
    if form == "~" and value is None:
        return f"~{path}"
    return f"{form}{path}={_hydra_value(value)}"


_BARE_STRING: Final = re.compile(r"[A-Za-z_/][A-Za-z0-9_\-./]*")
"""A string that Hydra's override grammar reads unquoted as that same string."""

_BARE_MAPPING_KEY: Final = re.compile(r"[A-Za-z_][A-Za-z0-9_\-]*")
"""A mapping key that Hydra's override grammar reads as that same string."""

_HYDRA_WORDS: Final = frozenset({"true", "false", "null", "inf", "nan"})
"""Words that Hydra reads unquoted, in any case, as a boolean, null or float."""

_QUOTED_ESCAPES: Final = re.compile(r"(\\*)(\$\{|'|$)")
"""What a single-quoted Hydra string escapes, with the backslashes before it.

Each takes a backslash, because a quote ends the string and ``${`` starts an
interpolation. A run of backslashes before either, or at the end, is doubled.
"""


def _hydra_value(value: JsonValue) -> str:
    """*value* in Hydra's override grammar, which parses back to the same value.

    Raises:
        ValueError: A mapping key that the grammar cannot spell as a string.
    """
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return repr(value)
    if isinstance(value, str):
        return _hydra_string(value)
    if isinstance(value, list):
        return "[" + ",".join(_hydra_value(item) for item in value) + "]"
    items = [
        f"{_hydra_mapping_key(name)}:{_hydra_value(item)}"
        for name, item in value.items()
    ]
    return "{" + ",".join(items) + "}"


def _hydra_string(text: str) -> str:
    if _BARE_STRING.fullmatch(text) and text.lower() not in _HYDRA_WORDS:
        return text
    escaped = _QUOTED_ESCAPES.sub(
        lambda match: match[1] * 2 + (f"\\{match[2]}" if match[2] else ""), text
    )
    return f"'{escaped}'"


def _hydra_mapping_key(name: str) -> str:
    if _BARE_MAPPING_KEY.fullmatch(name) and name.lower() not in _HYDRA_WORDS:
        return name
    msg = (
        f"Hydra's override grammar cannot spell the mapping key {name!r}. Set "
        "the keys below it one at a time instead."
    )
    raise ValueError(msg)


_DEVICE_COUNT_PATH: Final = ("trainer_config", "trainer_devices")
"""Where sleap-nn reads how many devices to train on. Absent, it trains on all."""


def effective_train_config(
    document: Mapping[str, JsonValue], overrides: Mapping[str, JsonValue]
) -> dict[str, JsonValue]:
    """Apply *overrides* to *document* the way Hydra 1.3 composes them for sleap-nn.

    Each override applies in order, in the form :func:`_rendered_key` gives it,
    as Hydra's ``_apply_overrides_to_config`` calls ``OmegaConf.update(cfg,
    key, value, merge=True)`` on a config in struct mode. A mapping value
    merges into a mapping at its dotted path and keeps the sibling keys there.
    Any other value replaces the value at the path. A ``+`` or ``++`` key
    creates the mappings above its path, replacing a value that is not a
    mapping. A ``~`` key deletes the path.

    Every override that Hydra rejects is refused here, before a run is
    claimed. Struct mode refuses a bare key whose path, or any
    key its mapping value would add, the running document does not hold. A
    path through a list is refused, although Hydra reads a numeric name there
    as a list index. The device-count refusal covers deletion only: the device
    check reads the returned document, where a null or a replaced
    ``trainer_config`` also leaves the count unset.

    Args:
        document: The generated training document. It is not modified.
        overrides: Hydra assignments by key, in the order sleap-nn receives
            them. A ``~`` key's value is ``None`` for a plain deletion, or the
            value that the deletion requires the path to hold.

    Returns:
        A new document, sharing no mutable value with *document* or
        *overrides*.

    Raises:
        ValueError: A ``~`` key deletes ``trainer_config.trainer_devices`` or a
            mapping that contains it, which leaves sleap-nn to train on every
            visible device. A ``~`` key names a path that is absent or null, or
            carries a value other than the one at the path. A ``+`` key names a
            path that holds a value other than null, and its own value is
            neither a mapping nor a list. A bare key names a path, or its
            mapping value a key, that the document no longer holds. A mapping
            meets a list, in either order. A path runs through a list. A
            mapping key is one that Hydra's override grammar cannot spell.
    """
    declared = _declared_keys(document)
    effective = copy.deepcopy(dict(document))
    for key, value in overrides.items():
        form, path = _rendered_key(declared, key)
        _ = _hydra_value(value)  # refuses a mapping key Hydra cannot spell
        names = tuple(path.split("."))
        present = _select(effective, names)
        if form == "~":
            _refuse_deletion(key, names, value, present)
            _delete_path(effective, names)
            continue
        if form == "+" and present is not None and not isinstance(value, dict | list):
            msg = (
                f"Override {key!r} reaches Hydra as '+{path}', which appends "
                f"{path!r}. The training document already sets it to "
                f"{present!r}, and Hydra refuses the append. Write '++{path}' "
                "to replace the value."
            )
            raise ValueError(msg)
        _merge_at(effective, names, value, key, struct=not form)
    return effective


def _refuse_deletion(
    key: str, names: tuple[str, ...], value: JsonValue, present: JsonValue | None
) -> None:
    """Raise when Hydra would refuse the deletion *key* of the value *present*."""
    if _DEVICE_COUNT_PATH[: len(names)] == names:
        msg = (
            f"Override {key!r} deletes trainer_config.trainer_devices, "
            "and sleap-nn then trains on every visible device. "
            "Set trainer_config.trainer_devices to 1 instead."
        )
        raise ValueError(msg)
    if present is None:
        msg = (
            f"Override {key!r} deletes a path that the training document does "
            "not set, and Hydra refuses it."
        )
        raise ValueError(msg)
    if value is not None and value != present:
        msg = (
            f"Override {key!r} deletes a path that holds {present!r} rather "
            f"than {value!r}, and Hydra refuses it."
        )
        raise ValueError(msg)


def _select(document: dict[str, JsonValue], names: tuple[str, ...]) -> JsonValue | None:
    """The value at *names*, or ``None`` when the path is absent, as ``OmegaConf.select``."""
    node: JsonValue = document
    for name in names:
        if not isinstance(node, dict):
            return None
        node = node.get(name)
    return node


def _delete_path(document: dict[str, JsonValue], names: tuple[str, ...]) -> None:
    """Delete the key at *names*, which :func:`_refuse_deletion` found present."""
    parent = _select(document, names[:-1])
    assert isinstance(parent, dict)
    del parent[names[-1]]


def _merge_at(
    document: dict[str, JsonValue],
    names: tuple[str, ...],
    value: JsonValue,
    key: str,
    *,
    struct: bool,
) -> None:
    """Merge or set *value* at *names* in *document*.

    With *struct*, as for Hydra's bare form, every name on the path is already
    there. Without it, as ``OmegaConf.update`` does with ``force_add`` for
    ``+`` and ``++``, an empty mapping replaces each value above the path that
    is absent or not a mapping.
    """
    parent = document
    for depth, name in enumerate(names[:-1]):
        child = parent.get(name)
        if not isinstance(child, dict):
            above = ".".join(names[: depth + 1])
            if isinstance(child, list):
                msg = (
                    f"Override {key!r} names a path through the list at "
                    f"{above!r}, which mosaic does not follow. Override the "
                    "whole list instead."
                )
                raise ValueError(msg)
            if struct:
                raise _struct_refusal(key, above)
            child = {}
            parent[name] = child
        parent = child
    if struct and names[-1] not in parent:
        raise _struct_refusal(key, ".".join(names))
    parent[names[-1]] = _merged(
        parent.get(names[-1]), value, key, ".".join(names), struct=struct
    )


def _merged(
    present: JsonValue, value: JsonValue, key: str, path: str, *, struct: bool
) -> JsonValue:
    """*value* merged over *present*, as ``OmegaConf.merge`` merges a node.

    A mapping merges into a mapping, key by key. Any other value replaces
    *present*, except that Hydra refuses to merge a mapping into a list or a
    list into a mapping. With *struct*, a mapping adds no key.
    """
    if isinstance(value, dict) and isinstance(present, dict):
        for name, item in value.items():
            where = f"{path}.{name}"
            if struct and name not in present:
                raise _struct_refusal(key, where)
            present[name] = _merged(present.get(name), item, key, where, struct=struct)
        return present
    if (isinstance(value, dict) and isinstance(present, list)) or (
        isinstance(value, list) and isinstance(present, dict)
    ):
        msg = (
            f"Override {key!r} merges {value!r} into {present!r} at {path!r}, "
            "and Hydra refuses to merge a mapping into a list or a list into a "
            f"mapping. Delete it first with '~{path}'."
        )
        raise ValueError(msg)
    return copy.deepcopy(value)


def _struct_refusal(key: str, path: str) -> ValueError:
    """Hydra's refusal of a bare key that would add *path* to its config."""
    msg = (
        f"Override {key!r} sets {path!r}, which the training document does not "
        "hold once the overrides before it apply, and Hydra refuses a bare key "
        f"that adds one. Write '++{key}' to add it."
    )
    return ValueError(msg)


_EMBEDDING_OBJECTIVE_PATH: Final = (
    "model_config",
    "head_configs",
    "embedding",
    "embedding",
    "objective",
)


@dataclass(frozen=True, slots=True)
class EmbeddingSettings:
    """What an effective embedding document asks of its labels and devices.

    A key that the document deletes, leaves null or never sets takes sleap-nn's
    default.

    Attributes:
        scope: ``objective.positives.scope``, ``global_id`` by default.
        track_names_are_global: Whether
            ``data_config.identity.track_names_are_global`` is true. False by
            default.
        restrict_same_video: Whether ``objective.negatives.restrict_same_video``
            is true. False by default.
        trainer_devices: ``trainer_config.trainer_devices`` as the document
            holds it, ``None`` when unset, which trains on every device.
        trainer_device_indices: ``trainer_config.trainer_device_indices`` as
            the document holds it, ``None`` when unset.
        select_metric: ``trainer_config.eval.select_metric``, which early
            stopping follows. ``rank1`` when unset.
        checkpoint_monitor: ``trainer_config.model_ckpt.monitor``, the metric
            whose best epoch is kept. ``val/loss`` when unset, which sleap-nn
            replaces with the selection metric.
        checkpoint_mode: ``trainer_config.model_ckpt.mode``, ``min`` when unset.
    """

    scope: EmbeddingPositiveScope
    track_names_are_global: bool
    restrict_same_video: bool
    trainer_devices: JsonValue
    trainer_device_indices: JsonValue
    select_metric: JsonValue
    checkpoint_monitor: JsonValue
    checkpoint_mode: JsonValue


def embedding_settings(document: dict[str, JsonValue]) -> EmbeddingSettings:
    """Read the settings that an embedding run checks from an effective document.

    Args:
        document: A document that :func:`effective_train_config` returned.

    Raises:
        ValueError: The positive scope is not one that sleap-nn names.
    """
    objective = _EMBEDDING_OBJECTIVE_PATH
    match _select(document, (*objective, "positives", "scope")):
        case None:
            scope = DEFAULT_EMBEDDING_OBJECTIVE.positive_scope
        case "global_id" | "tracklet" | "aug_view" as named:
            scope = named
        case other:
            accepted = ", ".join(get_args(EmbeddingPositiveScope))
            msg = (
                f"The embedding objective's positive scope is {other!r}, and "
                f"sleap-nn accepts one of {accepted}."
            )
            raise ValueError(msg)
    restrict = _select(document, (*objective, "negatives", "restrict_same_video"))
    declared = _select(document, ("data_config", "identity", "track_names_are_global"))
    return EmbeddingSettings(
        scope=scope,
        track_names_are_global=declared is True,
        restrict_same_video=(
            DEFAULT_EMBEDDING_OBJECTIVE.restrict_same_video
            if restrict is None
            else restrict is True
        ),
        trainer_devices=_select(document, _DEVICE_COUNT_PATH),
        trainer_device_indices=_select(
            document, ("trainer_config", "trainer_device_indices")
        ),
        select_metric=_or_default(
            _select(document, ("trainer_config", "eval", "select_metric")),
            EMBEDDING_SELECT_METRIC,
        ),
        checkpoint_monitor=_or_default(
            _select(document, ("trainer_config", "model_ckpt", "monitor")), "val/loss"
        ),
        checkpoint_mode=_or_default(
            _select(document, ("trainer_config", "model_ckpt", "mode")), "min"
        ),
    )


def _or_default(value: JsonValue | None, default: str) -> JsonValue:
    """*value*, or sleap-nn's *default* where the document leaves it unset."""
    return default if value is None else value


def sleap_device_overrides(device: str) -> dict[str, JsonValue]:
    """The ``trainer_config`` assignments that put training on *device*.

    sleap-nn splits the question in two, and neither half takes the spelling
    the rest of mosaic uses: ``trainer_accelerator`` is an accelerator *family*
    (``cpu`` / ``gpu`` / ``mps`` / ``auto``) and ``trainer_device_indices`` is
    the list of devices within it. Passing ``"0"`` straight through would set
    the family to the string ``"0"``. So *device* is spelled the way
    ``train-pose`` and ``train-localizer`` spell it -- a family name or a CUDA
    index -- and translated here.

    Args:
        device: ``auto`` or empty to leave the choice to sleap-nn; ``cpu``,
            ``gpu`` or ``mps`` to name a family; or a comma-separated list of
            CUDA indices such as ``0`` or ``0,1``.

    Returns:
        The Hydra assignments, empty when *device* leaves the choice open.

    Raises:
        ValueError: *device* is none of those. Raised from a field validator
            too, so an unusable value is refused when the run is submitted
            rather than on a GPU node once it is scheduled.
    """
    if device in ("", "auto"):
        return {}
    if device in _ACCELERATOR_FAMILIES:
        return {"trainer_config.trainer_accelerator": device}
    parts = [part.strip() for part in device.split(",")]
    if parts and all(part.isdigit() for part in parts):
        return {
            "trainer_config.trainer_accelerator": "gpu",
            "trainer_config.trainer_device_indices": [int(part) for part in parts],
        }
    families = ", ".join(sorted(_ACCELERATOR_FAMILIES))
    msg = (
        f"unusable device {device!r}: give 'auto', one of {families}, or a "
        f"comma-separated list of CUDA indices such as '0' or '0,1'."
    )
    raise ValueError(msg)


SLEAP_LOADER_WORKER_KEYS: Final = (
    "trainer_config.train_data_loader.num_workers",
    "trainer_config.val_data_loader.num_workers",
)
"""Where sleap-nn reads its data-loader worker count: once per loader.

Both are set from one value, because the question a caller is answering -- how
many processes may load data -- does not differ between them. Neither key is in
the document :func:`sleap_train_config` writes, so :func:`_hydra_assignment`
appends them.
"""


def sleap_loader_overrides(num_workers: int | None) -> dict[str, JsonValue]:
    """The assignments that give both of sleap-nn's data loaders *num_workers*.

    Args:
        num_workers: Worker processes per loader, or ``None`` to leave sleap-nn's
            own default, which loads in the main process.

    Returns:
        The Hydra assignments, empty for ``None``.
    """
    if num_workers is None:
        return {}
    return {key: num_workers for key in SLEAP_LOADER_WORKER_KEYS}


def _overridden_keys(
    overrides: Mapping[str, JsonValue], keys: Collection[str]
) -> list[str]:
    """The keys of *overrides* that name one of *keys*, however spelled.

    Each key is compared with its Hydra prefix removed. :func:`_hydra_assignment`
    passes a ``+``, ``++`` or ``~`` spelling through as written, so a bare
    comparison would miss ``+trainer_config.train_data_loader.num_workers``.
    """
    return sorted(key for key in overrides if hydra_config_path(key) in keys)


def loader_worker_keys_in(overrides: Mapping[str, JsonValue]) -> list[str]:
    """The keys of *overrides* that set a loader worker count, however spelled.

    Without the prefix handling of :func:`_overridden_keys`,
    ``+trainer_config.train_data_loader.num_workers`` would still reach the
    worker count through a hashed parameter.
    """
    return _overridden_keys(overrides, SLEAP_LOADER_WORKER_KEYS)


_BACKBONE_BLOCK: Final = "model_config.backbone_config.{backbone}"
_HEAD_BLOCK: Final = "model_config.head_configs.{head}"
_BACKBONE_BLOCK_PREFIX: Final = "model_config.backbone_config."
_HEAD_BLOCK_PREFIX: Final = "model_config.head_configs."

_FIXED_PATHS: Final[Mapping[str, str]] = {
    "data_config.train_labels_path": (
        "the labels parameter names the training file, and the run identity and "
        "the data fingerprint cover that file"
    ),
    "data_config.val_labels_path": (
        "the labels parameter names the validation file beside the training "
        "file, and the run identity and the data fingerprint cover it"
    ),
    "data_config.validation_fraction": "set validation_fraction instead",
    "trainer_config.max_epochs": "set max_epochs instead",
    "trainer_config.seed": "set seed instead",
    "trainer_config.ckpt_dir": (
        "the op looks for the model under its run root, where it writes it"
    ),
    "trainer_config.run_name": (
        "the op looks for the model under its run root, where it writes it"
    ),
    "trainer_config.save_ckpt": "the op reads the checkpoint that sleap-nn saves",
    "model_config.backbone_config": (
        "the backbone parameter chooses the backbone. Set a key inside the "
        "section of that backbone to tune it"
    ),
    "model_config.head_configs": (
        "the head parameter chooses the head. Set a key inside the section of "
        "that head to tune it"
    ),
}
"""The paths the document always writes, each with what to do instead.

Each is written from a field that always has a value, or fixed by the op. The
document writes ``model_config.pretrained_backbone_weights``,
``model_config.pretrained_head_weights`` and the accelerator keys only as
defaults from ``base_model`` and ``device``, so they are not listed and
``sleap_overrides`` may still set them.
"""

_SETTING_PATHS: Final[Mapping[str, tuple[str, ...]]] = {
    "batch_size": (
        "trainer_config.train_data_loader.batch_size",
        "trainer_config.val_data_loader.batch_size",
    ),
    "backbone_size": (f"{_BACKBONE_BLOCK}.model_type",),
    "pretrained_backbone": (f"{_BACKBONE_BLOCK}.pre_trained_weights",),
    "stem_stride": (f"{_BACKBONE_BLOCK}.stem_patch_stride",),
    "max_stride": (f"{_BACKBONE_BLOCK}.max_stride",),
    "optimizer": ("trainer_config.optimizer_name",),
    "learning_rate": ("trainer_config.optimizer.lr",),
    "ensure_grayscale": ("data_config.preprocessing.ensure_grayscale",),
    "cache_images": ("data_config.data_pipeline_fw",),
    "input_scale": ("data_config.preprocessing.scale",),
    "filters": (f"{_BACKBONE_BLOCK}.filters",),
    "rotation": (
        "data_config.augmentation_config.geometric.rotation_min",
        "data_config.augmentation_config.geometric.rotation_max",
    ),
    "filters_rate": (f"{_BACKBONE_BLOCK}.filters_rate",),
    "output_stride": (f"{_BACKBONE_BLOCK}.output_stride",),
}
"""The paths that each :class:`SleapTrainSettings` field writes when it is set.

An unset setting writes nothing for a pose head, so ``sleap_overrides`` is the
route to its path. ``{backbone}`` stands for the backbone's name.
"""

_EMBEDDING_STRIDE_PATHS: Final = (
    f"{_BACKBONE_BLOCK}.output_stride",
    f"{_HEAD_BLOCK}.embedding.output_stride",
)
"""The further paths that ``max_stride`` writes for the embedding head."""


def _setting_paths(
    name: str, head: SleapHead | None, backbone: SleapBackbone | None
) -> list[str]:
    """The paths the setting *name* writes, for the *head* and *backbone* named.

    A path inside the backbone's block needs *backbone*, and one inside the
    head's block needs *head*. Without it the path is not known and is omitted.
    """
    templates = list(_SETTING_PATHS[name])
    if name == "max_stride" and head == "embedding":
        templates.extend(_EMBEDDING_STRIDE_PATHS)
    if name == "output_stride" and head is not None:
        templates.extend(
            f"{_HEAD_BLOCK}.{section}.output_stride" for section in _HEAD_SECTIONS[head]
        )
    paths: list[str] = []
    for template in templates:
        if "{backbone}" in template and backbone is None:
            continue
        if "{head}" in template and head is None:
            continue
        paths.append(template.format(backbone=backbone, head=head))
    return paths


def _wrong_section_reason(
    path: str, head: SleapHead | None, backbone: SleapBackbone | None
) -> str | None:
    """Why *path* is refused for naming a backbone or head other than the typed one."""
    for prefix, block, typed, noun in (
        (_BACKBONE_BLOCK_PREFIX, "backbone_config", backbone, "backbone"),
        (_HEAD_BLOCK_PREFIX, "head_configs", head, "head"),
    ):
        if typed is None or not path.startswith(prefix):
            continue
        named = path.removeprefix(prefix).split(".", 1)[0]
        if named != typed:
            return (
                f"the {noun} parameter chooses the {noun}, {typed}, and {block} "
                f"holds the {named} section of another. Set {noun} to train it"
            )
    return None


def sleap_override_collisions(
    overrides: Mapping[str, JsonValue],
    *,
    head: SleapHead | None,
    backbone: SleapBackbone | None,
    set_settings: Collection[str],
) -> list[OverrideCollision]:
    """The keys of *overrides* that shadow what the document writes.

    A key collides when it names a path in :data:`_FIXED_PATHS`, a path written
    by a setting named in *set_settings*, the block of the typed backbone or head
    as a whole, or a section holding any of them. A key inside the typed
    backbone's or head's own block tunes it and does not collide, and a key
    naming another backbone's or head's block does. Each key is compared with
    its Hydra prefix removed.

    Args:
        overrides: The ``sleap_overrides`` bag.
        head: The typed head, ``None`` where the caller does not decide it.
        backbone: The typed backbone, ``None`` where the caller does not decide it.
        set_settings: The names of the :class:`SleapTrainSettings` fields that
            are set.
    """
    written = dict(_FIXED_PATHS)
    if backbone is not None:
        written[_BACKBONE_BLOCK.format(backbone=backbone)] = (
            "the backbone parameter chooses the backbone. Set a key inside this "
            "section to tune it"
        )
    if head is not None:
        written[_HEAD_BLOCK.format(head=head)] = (
            "the head parameter chooses the head. Set a key inside this section "
            "to tune it"
        )
    for name in sorted(set_settings):
        for path in _setting_paths(name, head, backbone):
            written[path] = f"set {name} instead"
    collisions = colliding_overrides(overrides, written, path_of=hydra_config_path)
    held = {collision.key for collision in collisions}
    for key in overrides:
        path = hydra_config_path(key)
        reason = _wrong_section_reason(path, head, backbone)
        if key not in held and reason is not None:
            collisions.append(OverrideCollision(key, path, path, reason))
    return collisions


def sleap_override_names_setting(
    overrides: Mapping[str, JsonValue],
    name: str,
    *,
    head: SleapHead | None,
    backbone: SleapBackbone | None,
) -> bool:
    """Whether a key of *overrides* names a path of the setting *name*.

    A key names a path under the collision rule of
    :func:`sleap_override_collisions`, restricted to the paths of *name*: the key
    is one of them, or a section that holds one.

    Args:
        overrides: The ``sleap_overrides`` bag.
        name: A field of :class:`SleapTrainSettings`.
        head: The typed head, ``None`` where the caller does not decide it.
        backbone: The typed backbone, ``None`` where the caller does not decide it.
    """
    written = {path: name for path in _setting_paths(name, head, backbone)}
    return bool(colliding_overrides(overrides, written, path_of=hydra_config_path))


_ABSENT: Final = object()


def _override_value_at(key: str, value: JsonValue, path: str) -> object:
    """What the override *key*=*value* gives *path*, or ``_ABSENT``.

    A key naming *path* gives its value. A key naming a section above *path*
    gives what its mapping value holds there.
    """
    prefix = hydra_config_path(key)
    if prefix == path:
        return value
    if not path.startswith(prefix + "."):
        return _ABSENT
    found: object = value
    for name in path.removeprefix(prefix + ".").split("."):
        if not isinstance(found, dict) or name not in found:
            return _ABSENT
        found = found[name]
    return found


def _overridden_integers(
    overrides: Mapping[str, JsonValue], paths: Collection[str]
) -> dict[str, int]:
    """The integer that *overrides* give each of *paths*, the last key winning.

    A path whose last value is not an integer is absent from the result.
    """
    found: dict[str, int] = {}
    for key, value in overrides.items():
        for path in paths:
            given = _override_value_at(key, value, path)
            if given is _ABSENT:
                continue
            if isinstance(given, int) and not isinstance(given, bool):
                found[path] = given
            else:
                _ = found.pop(path, None)
    return found


def refuse_overridden_strides_above_max_stride(
    overrides: Mapping[str, JsonValue],
    *,
    head: SleapHead,
    backbone: SleapBackbone,
    max_stride: int | None,
    output_stride: int | None,
) -> None:
    """Refuse an override whose stride sleap-nn would answer by raising ``max_stride``.

    sleap-nn raises the backbone's ``max_stride`` to the largest head section
    stride without a message, so the document would train at a stride that the
    run identifier does not name. Only an integer value is judged.

    Args:
        overrides: The ``sleap_overrides`` bag.
        head: The typed head, a pose head.
        backbone: The typed backbone.
        max_stride: The ``max_stride`` field after the fill, ``None`` when unset.
        output_stride: The ``output_stride`` field after the fill, ``None`` when
            unset.

    Raises:
        ValueError: An override names the backbone's ``output_stride``, which
            sleap-nn replaces. An override of ``max_stride`` is below the largest
            section stride of *output_stride*, or an override of a section's
            output stride is above *max_stride*.
    """
    backbone_path = _BACKBONE_BLOCK.format(backbone=backbone) + ".output_stride"
    if any(
        _override_value_at(key, value, backbone_path) is not _ABSENT
        for key, value in overrides.items()
    ):
        msg = (
            f"sleap_overrides sets {backbone_path}, which sleap-nn replaces with "
            "the smallest head-section stride, so it is ignored. Set "
            "output_stride instead."
        )
        raise ValueError(msg)
    given_max = _overridden_integers(
        overrides, _setting_paths("max_stride", head, backbone)
    )
    overridden = next(iter(given_max.values()), None)
    effective_max = max_stride if overridden is None else overridden
    if overridden is not None and output_stride is not None:
        section, section_stride = largest_head_section(head, output_stride)
        if section_stride > overridden:
            msg = (
                f"output_stride={output_stride} gives the {section} section a "
                f"stride of {section_stride}, above the max_stride={overridden} "
                "that sleap_overrides sets, and sleap-nn would raise max_stride "
                "to it. State a lower output_stride, or raise max_stride in "
                "sleap_overrides."
            )
            raise ValueError(msg)
    if effective_max is None:
        return
    for path, stride in _overridden_integers(
        overrides, _setting_paths("output_stride", head, backbone)
    ).items():
        if stride > effective_max:
            msg = (
                f"sleap_overrides sets {path} to {stride}, above "
                f"max_stride={effective_max}, and sleap-nn would raise "
                "max_stride to it. Lower it, or state a higher max_stride."
            )
            raise ValueError(msg)


_TRAIN_CONSUMER: Final = "train-sleap"


def _require_stock_backbone_weights(
    config: SleapTrainConfig, overrides: Mapping[str, JsonValue]
) -> None:
    """Refuse a backbone whose ImageNet checkpoint the weights folder lacks.

    Checks the ``pre_trained_weights`` of every backbone block of the document
    that sleap-nn composes from *config* and *overrides*
    (:func:`effective_train_config`), so an override that swaps the backbone or
    sets a whole block counts. A name outside :data:`IMAGENET_CHECKPOINTS` is not
    checked: sleap-nn loads it itself.

    Raises:
        PretrainedWeightsMissing: ``MOSAIC_PRETRAINED_DIR`` is set and holds no
            checkpoint for the weights that the training starts from.
        ValueError: An override is one that Hydra refuses
            (:func:`effective_train_config`).
    """
    effective = effective_train_config(JSON_OBJECT.validate_python(config), overrides)
    model_config = effective.get("model_config")
    backbones = (
        model_config.get("backbone_config") if is_str_mapping(model_config) else None
    )
    if not is_str_mapping(backbones):
        return
    for block in backbones.values():
        weights = block.get("pre_trained_weights") if is_str_mapping(block) else None
        if isinstance(weights, str) and weights in IMAGENET_CHECKPOINTS:
            _ = stock_weights(
                TORCH_CHECKPOINTS_SUBFOLDER,
                IMAGENET_CHECKPOINTS[weights],
                consumer=_TRAIN_CONSUMER,
                remedy=_STOCK_WEIGHTS_REMEDY,
            )


class SleapEvaluationIdleTimeoutExpired(ExplainedIdleTimeoutExpired):
    """An idle timeout after the trainer finished training.

    sleap-nn then predicts every labeled frame of the training and validation
    splits and prints nothing while it does, so the silence is that pass and not
    a hang. The checkpoint is on disk, but the run did not finish.
    """

    def explanation(self) -> str:
        return (
            "The trainer had finished training, so the silence is sleap-nn's "
            "evaluation after training, which predicts every labeled frame of "
            "the training and validation splits without printing. Set "
            "idle_timeout above the time that pass takes."
        )


_TRAINING_FINISHED: Final = "Finished training at"
"""What sleap-nn logs when its trainer returns, before the evaluation starts."""


class _EvaluationWatch:
    """Notes that sleap-nn finished training and went on to its evaluation.

    Two signals say so. The progress bar finishes epoch ``max_epochs - 1``, and
    sleap-nn logs :data:`_TRAINING_FINISHED`, which also comes when early
    stopping ends training before the last epoch. Each method wraps a caller's
    callback, which still receives every line.
    """

    def __init__(
        self,
        max_epochs: int,
        forward_output: Callable[[str], None] | None,
        forward_activity: Callable[[str], None] | None,
    ) -> None:
        self._last_epoch = max_epochs - 1
        self._forward_output = forward_output
        self._forward_activity = forward_activity
        self.reached = False

    def on_output(self, line: str) -> None:
        """Watch a line of standard output for the last epoch's finished bar."""
        event = lightning_epoch(line)
        if (
            event is not None
            and event.epoch == self._last_epoch
            and event.total > 0
            and event.done == event.total
        ):
            self.reached = True
        if self._forward_output is not None:
            self._forward_output(line)

    def on_activity(self, line: str) -> None:
        """Watch a line of either stream for the end of training."""
        if _TRAINING_FINISHED in line:
            self.reached = True
        if self._forward_activity is not None:
            self._forward_activity(line)


def _model_checkpoints(run_root: Path, run_name: str) -> dict[str, tuple[int, int]]:
    """The checkpoints of the model directories that sleap-nn may write.

    sleap-nn writes into *run_name* when that directory holds no ``best.ckpt``,
    and into ``<run_name>-1`` and its successors when it does.

    Returns:
        For each such directory of *run_root* that holds a ``best.ckpt``, the
        checkpoint's modification time in nanoseconds and its inode.
    """
    checkpoints: dict[str, tuple[int, int]] = {}
    for entry in run_root.iterdir():
        if entry.name != run_name and not entry.name.startswith(f"{run_name}-"):
            continue
        try:
            stat = (entry / "best.ckpt").stat()
        except OSError:
            continue
        checkpoints[entry.name] = (stat.st_mtime_ns, stat.st_ino)
    return checkpoints


def train_sleap(
    labels_path: str | Path,
    run_root: str | Path,
    *,
    config: SleapTrainConfig,
    overrides: Mapping[str, JsonValue] | None = None,
    sleap_conda_env: str | None = None,
    sleap_bin: str | Path | None = None,
    idle_timeout: float = 1800,
    max_runtime: float | None = None,
    cancel_check: Callable[[], bool] | None = None,
    on_output: Callable[[str], None] | None = None,
    on_activity: Callable[[str], None] | None = None,
    before_launch: Callable[[], None] | None = None,
) -> Path:
    """Train a SLEAP model and return the directory it produced.

    Args:
        labels_path: The ``.slp``, or the directory of ``train/`` and ``val/``
            shards, that *config* trains on.
        run_root: Where the model directory is written. The configuration is
            written here too, so a finished run carries the exact inputs it ran
            with beside its weights.
        config: The document from :func:`sleap_train_config`, written as
            ``config.yaml``. Its ``trainer_config.run_name`` names the model
            directory under *run_root*.
        overrides: Hydra assignments applied on top, for anything sleap-nn
            exposes that the document does not set. A key the document holds
            is assigned bare, and any other key is appended.
        sleap_conda_env: Run in this conda env, overriding the environment.
        sleap_bin: A SLEAP console script naming the install, overriding the
            environment.
        idle_timeout: Kill the subprocess after this long with no output.
            Generous by default -- an epoch on a large set is slow, and the
            watchdog must not mistake slow for dead.
        max_runtime: Optional absolute ceiling.
        cancel_check: Polled while the subprocess runs.
        on_output: Called with each line the trainer writes to standard output,
            for a caller parsing epochs out of them.
        on_activity: Called with each line on **either** stream, for a caller
            keeping the run root's claim alive. Both are passed straight to
            ``run_supervised``; see its two parameters of the same names.
        before_launch: Called once every refusal below has passed, and before the
            configuration is written or the trainer starts. A caller that clears
            an earlier attempt's output does it here, so a refused launch leaves
            that output in place.

    Returns:
        The model directory that this attempt wrote, which is what
        :data:`mosaic.tracking.model_refs.MODEL_KINDS` describes as a ``sleap``
        artifact and what inference is later handed.

    Raises:
        FileNotFoundError: Nothing exists at *labels_path*, or training exited
            zero without writing a checkpoint of its own.
        RuntimeError: Training wrote more than one new model directory.
        SleapNotFoundError: No SLEAP install could be located.
        SleapError: Training exited non-zero.
        SleapEvaluationIdleTimeoutExpired: The subprocess was silent for
            *idle_timeout* after training ended, at the last epoch or by early
            stopping, which is the evaluation pass of sleap-nn.
        IdleTimeoutExpired: The subprocess was silent for *idle_timeout* at any
            earlier point.
        PretrainedWeightsMissing: ``MOSAIC_PRETRAINED_DIR`` is set, and its
            torch.hub checkpoints lack the ImageNet weights that the backbone
            starts from. Nothing is written or launched.
        ValueError: An override is one that Hydra refuses
            (:func:`effective_train_config`).
    """
    labels_path = Path(labels_path)
    if not labels_path.exists():
        msg = (
            f"No SLEAP labels exist at {labels_path}: it is neither a .slp file "
            "nor a labels directory."
        )
        raise FileNotFoundError(msg)
    _require_stock_backbone_weights(config, overrides or {})
    run_root = Path(run_root)
    invocation = tool_invocation(
        SLEAP_ENV.placed(conda_env=sleap_conda_env, bin_path=sleap_bin),
        executable=SLEAP_NN_EXECUTABLE,
    )
    run_root.mkdir(parents=True, exist_ok=True)
    if before_launch is not None:
        before_launch()

    run_name = config["trainer_config"]["run_name"]
    earlier = _model_checkpoints(run_root, run_name)

    config_path = run_root / "config.yaml"
    _ = config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    declared = _declared_keys(config)

    args = [
        _TRAIN_SUBCOMMAND,
        "--config-dir",
        str(run_root),
        "--config-name",
        config_path.stem,
        *(
            _hydra_assignment(declared, key, value)
            for key, value in (overrides or {}).items()
        ),
    ]
    cmd = [*invocation, *args]
    logger.info("Running: %s", command_summary(cmd))

    watch = _EvaluationWatch(
        config["trainer_config"]["max_epochs"], on_output, on_activity
    )
    try:
        stdout, stderr, returncode = run_supervised(
            cmd,
            env=subprocess_env(),
            cancel_check=cancel_check,
            timeout=max_runtime,
            idle_timeout=idle_timeout,
            on_output=watch.on_output,
            on_activity=watch.on_activity,
        )
    except IdleTimeoutExpired as expired:
        if watch.reached:
            raise SleapEvaluationIdleTimeoutExpired(expired) from expired
        raise
    if returncode != 0:
        raise SleapError(cmd, returncode, stdout, stderr)

    after = _model_checkpoints(run_root, run_name)
    written = {
        name for name, signature in after.items() if earlier.get(name) != signature
    }
    if not written:
        raise FileNotFoundError(
            f"sleap-nn train exited cleanly but wrote no model directory under {run_root}"
        )
    if len(written) > 1:
        raise RuntimeError(
            f"sleap-nn train wrote {sorted(written)} under {run_root}, so the "
            "model of this attempt is ambiguous"
        )
    return run_root / written.pop()
