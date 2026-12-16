"""Shared timm-backbone plumbing for the identity networks.

Every identity network in this package that stands on a pretrained image
backbone needs the same five things before it can do anything of its own:
resolve a user-typed model name into something ``timm.create_model`` accepts,
build the backbone without its classifier (pretrained, or offline from the
architecture a checkpoint recorded or from timm's built-in name when a
checkpoint supplies the weights), discover the preprocessing recipe that
backbone was trained under, turn a batch of crops into a normalized tensor, and
pick a device. This module owns all five so that a network module holds only
what makes it that network.

**A backbone's recipe travels with it.** Input size and normalization statistics
are read from the loaded model's own ``pretrained_cfg`` rather than assumed, so
naming a different backbone brings its own recipe rather than inheriting the
caller's. :data:`FALLBACK_DATA_CONFIG` covers a model that declares nothing, and
:func:`data_config_from_metadata` replays a recipe a checkpoint recorded -- which
is what lets a refetched backbone reproduce the numbers a fit produced even if
its upstream repository has since edited its declared config.

Nothing here imports torch or timm at module scope: :func:`import_torch` and
:func:`import_timm` are lazy, so ``mosaic.behavior`` stays importable without the
``deep-learning`` extra installed.

Mosaic distributes no model weights. Whatever ``model_name`` a caller passes is
fetched at run time under its own license, independent of mosaic's own AGPLv3+.
See ``NOTICE``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any, Final, TypeGuard

import numpy as np

from mosaic.core.narrowing import is_str_mapping
from mosaic.optional_dependency import OptionalModule

DEFAULT_MODEL_NAME: Final = "timm/swin_large_patch4_window12_384.ms_in22k_ft_in1k"
"""The backbone loaded when ``model_name`` is not set.

MIT-licensed, and the same Swin architecture MegaDescriptor fine-tuned, so
naming ``BVRA/MegaDescriptor-L-384`` instead is a weights swap and nothing
else. Changing this line is a licensing decision, not a tuning decision.
"""

IMAGENET_MEAN: Final[tuple[float, float, float]] = (0.485, 0.456, 0.406)
IMAGENET_STD: Final[tuple[float, float, float]] = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class BackboneDataConfig:
    """The input recipe a backbone declares for itself.

    Attributes:
        image_size: ``(height, width)`` the backbone expects.
        mean: Per-channel normalization mean, in ``[0, 1]`` units.
        std: Per-channel normalization standard deviation.
    """

    image_size: tuple[int, int]
    mean: tuple[float, float, float]
    std: tuple[float, float, float]


FALLBACK_DATA_CONFIG: Final = BackboneDataConfig(
    image_size=(384, 384), mean=IMAGENET_MEAN, std=IMAGENET_STD
)
"""What to use when the backbone declares nothing.

Deliberately identical to what the embedding network hardcoded before
resolution existed, so the no-information path is the previous behavior rather
than a third one.
"""

_HUB_PREFIXES: Final = ("hf-hub:", "hf_hub:")
_LOCAL_DIR_PREFIX: Final = "local-dir:"
_TIMM_SOURCE_PREFIXES: Final = (*_HUB_PREFIXES, _LOCAL_DIR_PREFIX)


TORCH: Final = OptionalModule("torch", "deep-learning", "the identity networks")
"""PyTorch, a prerequisite of every identity network."""

TIMM: Final = OptionalModule(
    "timm", "deep-learning", "the backbone-based identity networks"
)
"""timm, a prerequisite of the networks that stand on a timm backbone.

timm requires torch. A feature declaring this one does not declare ``TORCH`` too.
"""


def import_torch() -> Any:
    """Lazily import torch, raising naming the extra that installs it."""
    return TORCH.load()


def import_timm() -> Any:
    """Lazily import timm, raising naming the extra that installs it."""
    return TIMM.load()


def resolve_timm_model_id(model_name: str) -> str:
    """The string ``timm.create_model`` should be handed for *model_name*.

    Three spellings must all work, because all three are what a user copies:

    * a bare timm architecture tag --
      ``swin_large_patch4_window12_384.ms_in22k_ft_in1k`` -- resolved through
      timm's own registry;
    * a Hugging Face hub id -- ``BVRA/MegaDescriptor-L-384``, ``timm/swin_...``
      -- which timm loads only under an explicit ``hf-hub:`` prefix;
    * either of the above already carrying its prefix.

    A hub id is exactly a name with an owner, so the ``/`` is the whole test.
    ``timm/<tag>`` carries one and is a real hub repository, so it takes the
    hub path and resolves to the same weights the bare tag does.

    Args:
        model_name: Architecture tag, hub id, or already-prefixed source.

    Returns:
        The identifier to hand ``timm.create_model``.
    """
    if model_name.startswith(_TIMM_SOURCE_PREFIXES):
        return model_name
    if "/" in model_name:
        return f"hf-hub:{model_name}"
    return model_name


def builtin_timm_name(model_name: str) -> str | None:
    """*model_name* as a name timm builds with no Hub request, or None.

    ``hf-hub:timm/convnext_tiny.fb_in1k`` and ``convnext_tiny.fb_in1k`` are the
    same architecture, but timm fetches the first one's ``config.json`` from the
    Hub even without pretrained weights. A repository under any other owner, or
    a local directory, has no built-in name and needs what it carries.

    Args:
        model_name: Architecture tag, hub id, or already-prefixed source.

    Returns:
        The tag to hand ``timm.create_model``, or None if the installed timm does
        not register the architecture, or the pretrained tag a name carries after
        the architecture.
    """
    if model_name.startswith(_LOCAL_DIR_PREFIX):
        return None
    tag = model_name
    for prefix in _HUB_PREFIXES:
        tag = tag.removeprefix(prefix)
    tag = tag.removeprefix("timm/")
    if "/" in tag:
        return None
    timm = import_timm()
    registered = timm.is_model_pretrained(tag) if "." in tag else timm.is_model(tag)
    return tag if registered else None


def create_timm_backbone(
    model_name: str,
    *,
    load_weights: bool,
    architecture: BackboneArchitecture | None = None,
) -> Any:
    """Build the timm backbone for *model_name*, without its classifier.

    Args:
        model_name: Architecture tag, hub id, or already-prefixed source.
        load_weights: Whether the caller needs the pretrained weights. False
            when the caller overwrites every weight from a checkpoint: the
            backbone is then built with random weights from *architecture* if
            given, else from timm's built-in name if timm registers the
            architecture, in both cases with no network access. Any other
            architecture still loads from its source, which it needs for its
            configuration.
        architecture: The architecture and pretrained config a checkpoint
            recorded. Used only when *load_weights* is False.

    Returns:
        The backbone, with timm's own classifier removed.

    Raises:
        OSError: If fetching from the Hugging Face cache or Hub fails. The
            message names the cache directory. A ``local-dir:`` source raises
            its own error unchanged.
    """
    timm = import_timm()
    if not load_weights:
        if architecture is not None:
            backbone = timm.create_model(
                architecture.name,
                **{
                    **architecture.model_args,
                    "pretrained": False,
                    "pretrained_cfg": architecture.pretrained_cfg,
                    "num_classes": 0,
                },
            )
            backbone.pretrained_model_args = dict(architecture.model_args)
            return backbone
        tag = builtin_timm_name(model_name)
        if tag is not None:
            return timm.create_model(tag, pretrained=False, num_classes=0)
    try:
        return timm.create_model(
            resolve_timm_model_id(model_name), pretrained=True, num_classes=0
        )
    except OSError as error:
        if model_name.startswith(_LOCAL_DIR_PREFIX):
            raise
        from huggingface_hub import constants

        msg = (
            f"Could not load the pretrained backbone {model_name!r}: {error}. "
            f"The Hugging Face cache is {constants.HF_HUB_CACHE}. It must be "
            "writable and support file locks, and the weights must be in it "
            "when the Hub is unreachable. Set HF_HOME to a directory on a local "
            "disk to move it."
        )
        raise OSError(msg) from error


def _is_object_sequence(value: object) -> TypeGuard[Sequence[object]]:
    """Whether *value* is a sequence whose items may be read as objects.

    Strings and bytes are sequences and would iterate into characters, so they
    are excluded. Every other ``Sequence`` yields items that are at least
    ``object``, which is all any caller here needs.
    """
    return not isinstance(value, (str, bytes)) and isinstance(value, Sequence)


def as_sequence(value: object) -> Sequence[object] | None:
    """*value* as a non-string sequence, or None if it is not one.

    Shared with the networks, which read the same untyped checkpoint
    metadata and need the same narrowing to walk it under strict typing.
    """
    return value if _is_object_sequence(value) else None


@dataclass(frozen=True)
class BackboneArchitecture:
    """The timm architecture a backbone resolved to, and its pretrained config.

    A checkpoint records this so that a reload which overwrites every weight can
    rebuild the backbone with no access to the repository that named it.

    Attributes:
        name: The architecture name timm registers, such as ``resnet18``.
        pretrained_cfg: The backbone's ``pretrained_cfg`` as timm reads it back:
            sequences are tuples.
        model_args: The constructor arguments a Hub ``config.json`` carried in
            its ``model_args``, which timm keeps as ``pretrained_model_args``.
            Sequences are tuples. Empty for a backbone built from the registry.
    """

    name: str
    pretrained_cfg: dict[str, object]
    model_args: dict[str, object]


ARCHITECTURE_KEY: Final = "timm_architecture"
"""Checkpoint metadata key holding :attr:`BackboneArchitecture.name`."""

PRETRAINED_CFG_KEY: Final = "timm_pretrained_cfg"
"""Checkpoint metadata key holding :attr:`BackboneArchitecture.pretrained_cfg`."""

MODEL_ARGS_KEY: Final = "timm_model_args"
"""Checkpoint metadata key holding :attr:`BackboneArchitecture.model_args`."""


_NOT_PRIMITIVE: Final = object()


def _primitive(value: object) -> object:
    """*value* as str, int, float, bool, None or a list of those, else a sentinel.

    Returns :data:`_NOT_PRIMITIVE` for anything a ``weights_only`` reader would
    refuse. Tuples become lists.
    """
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    items = as_sequence(value)
    if items is None:
        return _NOT_PRIMITIVE
    converted = [_primitive(item) for item in items]
    if any(item is _NOT_PRIMITIVE for item in converted):
        return _NOT_PRIMITIVE
    return converted


def _from_primitive(value: object) -> object:
    """Undo :func:`_primitive`: lists become tuples, the form timm declares."""
    items = as_sequence(value)
    if items is None:
        return value
    return tuple(_from_primitive(item) for item in items)


def architecture_metadata(backbone: object) -> dict[str, object]:
    """The checkpoint metadata that lets *backbone* be rebuilt without its source.

    Args:
        backbone: A constructed timm model.

    Returns:
        :data:`ARCHITECTURE_KEY`, :data:`PRETRAINED_CFG_KEY` and
        :data:`MODEL_ARGS_KEY` as primitives, or an empty mapping if the backbone
        declares no architecture, keeps no ``pretrained_model_args`` (timm before
        1.0.31 does not), or was built with an argument that cannot be recorded
        as a primitive. A rebuild without those arguments would load the weights
        into a different network, so such a backbone is left to the source
        repository's own load.
    """
    declared: object = getattr(backbone, "pretrained_cfg", None)
    if not is_str_mapping(declared):
        return {}
    name = declared.get("architecture")
    if not isinstance(name, str) or not name:
        return {}
    cfg: dict[str, object] = {}
    for key, value in declared.items():
        converted = _primitive(value)
        if converted is not _NOT_PRIMITIVE:
            cfg[key] = converted
    source_args: object = getattr(backbone, "pretrained_model_args", None)
    if not is_str_mapping(source_args):
        return {}
    model_args: dict[str, object] = {}
    for key, value in source_args.items():
        converted = _primitive(value)
        if converted is _NOT_PRIMITIVE:
            return {}
        model_args[key] = converted
    return {ARCHITECTURE_KEY: name, PRETRAINED_CFG_KEY: cfg, MODEL_ARGS_KEY: model_args}


def architecture_from_metadata(stored: object) -> BackboneArchitecture | None:
    """A checkpoint's recorded architecture, or None if it holds none usable.

    A checkpoint written before the keys existed, a malformed record, and an
    architecture the installed timm does not register all give None, and the
    caller then loads the backbone as it did before. A config key the installed
    timm has no ``PretrainedCfg`` field for, written by a newer timm, is
    dropped, because ``create_model`` rejects an unknown one.
    """
    if not is_str_mapping(stored):
        return None
    name = stored.get(ARCHITECTURE_KEY)
    cfg = stored.get(PRETRAINED_CFG_KEY)
    model_args = stored.get(MODEL_ARGS_KEY, {})
    if (
        not isinstance(name, str)
        or not name
        or not is_str_mapping(cfg)
        or not is_str_mapping(model_args)
    ):
        return None
    timm = import_timm()
    if not timm.is_model(name):
        return None
    known_keys = {field.name for field in fields(timm.models.PretrainedCfg)}
    return BackboneArchitecture(
        name=name,
        pretrained_cfg={
            key: _from_primitive(value)
            for key, value in cfg.items()
            if key in known_keys
        },
        model_args={key: _from_primitive(value) for key, value in model_args.items()},
    )


def _triple(value: object) -> tuple[float, float, float] | None:
    """The three floats in *value*, or None if it does not hold exactly three."""
    items = as_sequence(value)
    if items is None or len(items) != 3:
        return None
    numbers: list[float] = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None
        numbers.append(float(item))
    return (numbers[0], numbers[1], numbers[2])


def _pair_of_ints(value: object) -> tuple[int, int] | None:
    """The two ints in *value*, or None if it does not hold exactly two."""
    items = as_sequence(value)
    if items is None or len(items) != 2:
        return None
    sizes: list[int] = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, int):
            return None
        sizes.append(item)
    return (sizes[0], sizes[1])


def _hw_from_input_size(value: object) -> tuple[int, int] | None:
    """``(height, width)`` from a timm ``input_size``, or None if malformed.

    timm spells it ``(channels, height, width)``, so the leading channel count
    is dropped.
    """
    items = as_sequence(value)
    if items is None or len(items) != 3:
        return None
    return _pair_of_ints(items[1:])


def data_config_from_mapping(raw: Mapping[str, object]) -> BackboneDataConfig:
    """Read a timm data config, falling back per key rather than wholesale.

    A partial ``pretrained_cfg`` is a real shape -- a repository may declare
    ``mean`` and ``std`` and omit ``input_size`` -- so a missing or malformed
    key takes the fallback for that key alone and leaves the rest resolved.

    Args:
        raw: A ``timm.data.resolve_model_data_config`` result, or any mapping
            spelled the same way.

    Returns:
        The resolved config, with :data:`FALLBACK_DATA_CONFIG` supplying every
        key *raw* did not answer.
    """
    image_size = _hw_from_input_size(raw.get("input_size"))
    mean = _triple(raw.get("mean"))
    std = _triple(raw.get("std"))
    return BackboneDataConfig(
        image_size=image_size or FALLBACK_DATA_CONFIG.image_size,
        mean=mean or FALLBACK_DATA_CONFIG.mean,
        std=std or FALLBACK_DATA_CONFIG.std,
    )


def resolve_backbone_data_config(backbone: object) -> BackboneDataConfig:
    """The config *backbone* declares, or the fallback if it declares none.

    ``timm.data.resolve_model_data_config`` reads ``model.pretrained_cfg``,
    which timm's hub loader populates from the repository's ``config.json``. A
    model carrying no such config -- a locally defined architecture, say -- has
    nothing to read, and that check happens before timm is imported, so the
    fallback path costs no import.

    Args:
        backbone: A constructed timm model.

    Returns:
        The backbone's declared input size and normalization statistics.
    """
    declared: object = getattr(backbone, "pretrained_cfg", None)
    if not is_str_mapping(declared) or not declared:
        return FALLBACK_DATA_CONFIG
    timm = import_timm()
    resolved: object = timm.data.resolve_model_data_config(backbone)
    if not is_str_mapping(resolved):
        return FALLBACK_DATA_CONFIG
    return data_config_from_mapping(resolved)


def data_config_from_metadata(stored: object) -> BackboneDataConfig | None:
    """A checkpoint's recorded recipe, or None if it recorded none usable."""
    if not is_str_mapping(stored):
        return None
    image_size = _pair_of_ints(stored.get("image_size"))
    mean = _triple(stored.get("mean"))
    std = _triple(stored.get("std"))
    if image_size is None or mean is None or std is None:
        return None
    return BackboneDataConfig(image_size=image_size, mean=mean, std=std)


def normalization_tensors(config: BackboneDataConfig) -> tuple[Any, Any]:
    """``(mean, std)`` as broadcastable ``(1, 3, 1, 1)`` CPU tensors.

    CPU, not the compute device: :func:`preprocess_batch` runs entirely on CPU
    tensors and the caller moves each batch afterwards. Building these on the
    device means every call pulls them back, a host round-trip per batch.

    Args:
        config: The resolved recipe whose statistics to materialize.

    Returns:
        The mean and standard deviation tensors, in that order.
    """
    torch = import_torch()
    mean = torch.tensor(config.mean, dtype=torch.float32).reshape(1, 3, 1, 1)
    std = torch.tensor(config.std, dtype=torch.float32).reshape(1, 3, 1, 1)
    return mean, std


def preprocess_batch(
    images: np.ndarray,
    image_size: tuple[int, int],
    mean: Any,
    std: Any,
) -> Any:
    """Convert ``(N, H, W, C)`` uint8 crops to a normalized ``(N, 3, H', W')`` tensor.

    A backbone's declared ``interpolation`` and ``crop_pct`` are deliberately
    not honored. Those describe timm's evaluation transform for a *full image*
    being center-cropped; the input here is already a tight egocentric crop, so
    a 0.9 crop ratio would discard the border a discriminative marking may sit
    in. Only the input size and the normalization statistics follow the
    backbone.

    Args:
        images: ``(N, H, W, C)`` uint8 array. Grayscale (C=1) is replicated to
            3 channels, because every backbone here expects 3.
        image_size: Target ``(height, width)``; the batch is bilinear-resized
            to it when it differs.
        mean: Broadcastable mean tensor, from :func:`normalization_tensors`.
        std: Broadcastable standard-deviation tensor, likewise.

    Returns:
        The normalized float32 tensor, on CPU.

    Raises:
        ValueError: If *images* is not 4-dimensional, or carries a channel
            count other than 1 or 3.
    """
    torch = import_torch()

    if images.ndim != 4:
        msg = f"[timm-backbone] expected (N, H, W, C), got {images.shape}"
        raise ValueError(msg)
    if images.shape[-1] == 1:
        images = np.repeat(images, 3, axis=-1)
    elif images.shape[-1] != 3:
        msg = f"[timm-backbone] expected 1 or 3 channels, got {images.shape[-1]}"
        raise ValueError(msg)

    x = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255.0

    target_h, target_w = image_size
    if x.shape[-2] != target_h or x.shape[-1] != target_w:
        x = torch.nn.functional.interpolate(
            x, size=(target_h, target_w), mode="bilinear", align_corners=False
        )

    return (x - mean) / std


def resolve_device(device: str) -> Any:
    """The torch device named by *device*, or the best available under ``"auto"``.

    Args:
        device: ``"auto"``, or any string ``torch.device`` accepts.

    Returns:
        The resolved ``torch.device``. Under ``"auto"``, CUDA is preferred,
        then MPS, then CPU.
    """
    torch = import_torch()
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
