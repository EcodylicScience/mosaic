"""Resolve a model reference (artifact path or prior training run_id) to weights + lineage.

A model is not always a file. Ultralytics ships one ``best.pt``, but a Lightning
Pose model is a *directory* -- a ``config.yaml`` beside a checkpoint -- and a
SLEAP top-down model is an ordered *pair* of directories, centroid then
centered-instance, which are not interchangeable. TREx's visual-identification
weights are a third shape again: the path it wants is an extensionless prefix,
``<run_root>/identity_model``, for a file that is actually ``identity_model.pth``.

So the unit is an **artifact**, described by a per-kind spec rather than
discovered by inspection. Each spec names the shape, how many artifacts the
reference carries, and which files inside one are *significant* -- the roles that
identity is allowed to read.

That last point is the design, not an implementation detail. **Identity reads
only declared roles, so whatever a tool writes into a model directory after
training is invisible to it by construction.** Lightning Pose writes
``video_preds/`` into the directory it was loaded from; a digest over the whole
tree would change the moment inference ran, and the same model would stop
matching its own cached output. ``video_preds/`` is not part of the model, and a
spec is how that is said once instead of special-cased everywhere.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Final, Literal

import pandas as pd
import yaml

from mosaic.core.json_value import JsonValue
from mosaic.core.narrowing import is_str_mapping, value_at
from mosaic.core.pipeline._utils import hash_params
from mosaic.core.pipeline.error_kind import ClassifiedError, ErrorKind
from mosaic.user_paths import user_path
from mosaic.core.pipeline.file_digest import file_digest
from mosaic.core.pipeline.models import model_index_path, model_run_root
from mosaic.core.pipeline.op_identity import parse_op_run_id
from mosaic.core.pipeline.ops import registered_op
from mosaic.tracking.common.sleap_export_files import (
    EXPORT_METADATA_FILENAME,
    MOSAIC_EXPORT_FILENAME,
    ONNX_MODEL_FILENAME,
    SIDECAR_REMEDY,
    TRAINING_CONFIG_FILENAMES,
)
from mosaic.tracking.registration import register_ops
from mosaic.core.pipeline.variant_sidecar import observed_models

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.core.pipeline.ops import ModelReference

__all__ = [
    "Arity",
    "LOOKUP_ERRORS",
    "MODEL_IDENTITY_SCHEME",
    "MODEL_KINDS",
    "ModelArtifact",
    "ModelKindSpec",
    "ModelNotFoundError",
    "ModelReferenceRefusedError",
    "ModelRefusalReason",
    "ModelShape",
    "ResolvedModel",
    "Role",
    "RoleSpec",
    "SLEAP_EMBEDDING_HEAD",
    "SLEAP_TOPDOWN_EXPORT",
    "embedding_dim",
    "holds_model_weights",
    "model_id_for_ref",
    "model_id_for_ref_set",
    "model_kind_for",
    "observed_model_source",
    "refuse_unless_run_ids",
    "registered_run_root",
    "resolve_model",
    "resolve_model_set",
    "resolve_op_model",
    "spec_for",
]

MODEL_IDENTITY_SCHEME: Final = "1"
"""The contract turning a model reference into an identity term.

Its own family rather than a bump of ``OP_IDENTITY_SCHEME``. That constant covers
``frames``, ``transcode``, ``convert``, ``train``, ``infer`` and ``trex`` as one
payload-shape contract, and this change touches only how the last three name a
*model*. Bumping the shared number would mark ``frames`` as re-minted -- and
``frames`` is frozen permanently, because mosaic-api embeds its identifier inside
``AnnotationFrame.image_path`` on version-controlled rows carrying keypoint
labour. A marker that lies is worse than none, inside a family as much as across
families.

Born at "1" with the behaviour below, so nothing has to be retrofitted: before
this, a model reference contributed either a run identity or the *path string*,
and neither was recorded as having been produced under any contract.

Still "1" now that a reference can name a directory, because no identifier moved:
every payload spelling below reproduces what its own resolver already minted.
Note also that nothing reads this constant and nothing writes it into a run root,
unlike ``OP_IDENTITY_SCHEME``, which ``write_identity_scheme`` records on disk.
Wiring it up so ``reconcile`` can compare it is separate work; until then a bump
would be inert -- a reason to distrust one, not a reason to avoid one.
"""

ModelShape = Literal["file", "directory", "prefix"]
"""What a reference points at.

``file``
    The reference is the weights (Ultralytics ``best.pt``).
``directory``
    The reference is a directory holding the significant files (SLEAP,
    Lightning Pose).
``prefix``
    The reference is a path *stem*: the real file is ``<stem>.<ext>``, and the
    stem itself does not exist. TREx's ``visual_identification_model_path`` is
    this, and it is why the shape cannot be inferred from the filesystem -- a
    prefix fails ``Path.exists()`` exactly as a typo does.
"""

Arity = Literal["one", "ordered"]
"""How many artifacts one reference carries.

``ordered`` exists for SLEAP top-down, where the centroid and centered-instance
directories are passed in sequence and swapping them is a different model.
"""

Role = Literal["weights", "config", "sidecar"]
"""What a significant file *is*, so identity can name it without naming a path.

``sidecar`` is a file that a mosaic op writes beside what a tool produced, such as
the ``mosaic_export.json`` of an ONNX export."""


@dataclass(frozen=True, slots=True)
class RoleSpec:
    """How to find one significant file inside an artifact.

    Attributes:
        role: What the file is. Reaches the identity payload as part of its key.
        names: Candidate filenames, in preference order.
        glob: Searched, sorted, when no candidate name matched. Lightning Pose
            checkpoints live at an unpredictable
            ``tb_logs/<name>/version_*/checkpoints/*.ckpt``.
        fallback_glob: Searched only when *glob* and *names* found nothing.
        prefer: When several matched, prefer the last whose name contains this
            token -- Lightning Pose writes both ``best`` and ``last``.
        required: When False, an absent file is not an error and the role simply
            does not appear. SLEAP's config is provenance, and a model directory
            without one still runs.
        in_identity: Whether this role's digest reaches the identity payload.
            Separate from *required* because SLEAP's config is read, for
            ``model_type``, but deliberately not named.
        remedy: What to do when a required file is absent, appended to the
            error that names it.
    """

    role: Role
    names: tuple[str, ...] = ()
    glob: str = ""
    fallback_glob: str = ""
    prefer: str = ""
    required: bool = True
    in_identity: bool = True
    remedy: str = ""


@dataclass(frozen=True, slots=True)
class ModelKindSpec:
    """Everything identity needs to know about one kind of model.

    Attributes:
        shape: What a reference points at.
        arity: How many artifacts one reference carries.
        roles: The significant files, in the order errors should be raised in.
        payload_prefix: Names the identity payload's keys, as
            ``<prefix>_<role>``. ``None`` means the identity *is* the weights
            digest, unwrapped -- what a single-file model has always minted, and
            changing it would move every registered model.
        config_names: Candidate files to read ``model_type`` from. The first that
            exists is the one consulted.
        model_types: Recognised ``model_type`` tokens, in preference order,
            matched against what the parsed config *selects* -- a key with a
            non-null value, or a scalar value. Not a text scan: a framework that
            writes its merged config names every head it knows, all but one of
            them null, and a scan cannot tell the configured one from the
            candidates. This is provenance recorded on a row, not identity, so an
            unreadable config gives an empty answer rather than raising.
        head_configs_path: The keys from the config's root to the mapping that
            lists one entry per head, null but the head the model was trained
            with. A config that has the mapping is read from it alone. Empty for
            a kind whose config has no such mapping.
        model_type_key: The keys from the config's root to a scalar that names
            the model type. A config read this way gives that value when
            *model_types* lists it and ``""`` otherwise, and its text is not
            scanned: a SLEAP top-down export names ``topdown`` there, beside
            checkpoint paths that name both of its heads. Empty for a kind whose
            config has no such key.
        label: How the kind is named in an error a human reads.
    """

    shape: ModelShape = "file"
    arity: Arity = "one"
    roles: tuple[RoleSpec, ...] = (RoleSpec(role="weights"),)
    payload_prefix: str | None = None
    config_names: tuple[str, ...] = ()
    model_types: tuple[str, ...] = ()
    head_configs_path: tuple[str, ...] = ()
    model_type_key: tuple[str, ...] = ()
    label: str = "model"


# SLEAP checkpoint filenames, in preference order. ``best.ckpt`` is current
# sleap-nn; ``best_model.h5`` is a classic (<=1.4) TensorFlow UNet checkpoint,
# which sleap-nn still runs inference on.
_SLEAP_CHECKPOINTS: Final[tuple[str, ...]] = ("best.ckpt", "best_model.h5")

SLEAP_EMBEDDING_HEAD: Final = "embedding"
"""The model type of a sleap-nn re-identification model, which predicts no pose.

Recognised among the SLEAP model types so that a model that cannot track is
named, and the SLEAP training and inference paths refuse it.
"""

# Longest-first, so a ``multi_class_topdown`` config is not misread as
# ``centered_instance``. ``embedding`` is sleap-nn's re-identification model,
# recognised so that what cannot track is named and refused.
_SLEAP_HEADS: Final[tuple[str, ...]] = (
    "multi_class_bottomup",
    "multi_class_topdown",
    "centered_instance",
    "single_instance",
    SLEAP_EMBEDDING_HEAD,
    "centroid",
    "bottomup",
)

# Longest-first, so ``heatmap_mhcrnn`` is not misread as ``heatmap``.
_LITPOSE_MODEL_TYPES: Final[tuple[str, ...]] = (
    "heatmap_multiview_transformer",
    "heatmap_mhcrnn",
    "regression",
    "heatmap",
)

SLEAP_TOPDOWN_EXPORT: Final = "topdown"
"""The model type of an export of a top-down pair, which sleap-nn names itself."""

_SLEAP_EXPORT_SPEC: Final = ModelKindSpec(
    shape="directory",
    arity="one",
    # Weights first, so a directory with no graph reports that rather than a
    # missing sidecar. The metadata and the sidecar are provenance: two copies of
    # one graph are one model, whatever run or release wrote them.
    roles=(
        RoleSpec(role="weights", names=(ONNX_MODEL_FILENAME,)),
        RoleSpec(role="config", names=(EXPORT_METADATA_FILENAME,), in_identity=False),
        RoleSpec(
            role="sidecar",
            names=(MOSAIC_EXPORT_FILENAME,),
            in_identity=False,
            remedy=SIDECAR_REMEDY,
        ),
    ),
    payload_prefix="sleap_export",
    config_names=(EXPORT_METADATA_FILENAME,),
    model_types=(SLEAP_TOPDOWN_EXPORT, *_SLEAP_HEADS),
    model_type_key=("model_type",),
    label="SLEAP export",
)

_SLEAP_SPEC: Final = ModelKindSpec(
    shape="directory",
    arity="ordered",
    roles=(RoleSpec(role="weights", names=_SLEAP_CHECKPOINTS, glob="*.ckpt"),),
    payload_prefix="sleap",
    config_names=TRAINING_CONFIG_FILENAMES,
    model_types=_SLEAP_HEADS,
    head_configs_path=("model_config", "head_configs"),
    label="SLEAP model",
)

_LITPOSE_SPEC: Final = ModelKindSpec(
    shape="directory",
    # Config first, so a directory missing ``config.yaml`` reports that
    # rather than reporting the checkpoint it also does not have.
    roles=(
        RoleSpec(role="config", names=("config.yaml",)),
        RoleSpec(
            role="weights",
            glob="tb_logs/*/version_*/checkpoints/*.ckpt",
            fallback_glob="**/*.ckpt",
            prefer="best",
        ),
    ),
    payload_prefix="litpose",
    config_names=("config.yaml",),
    model_types=_LITPOSE_MODEL_TYPES,
    label="Lightning Pose model",
)

MODEL_KINDS: Final[Mapping[str, ModelKindSpec]] = {
    "sleap": _SLEAP_SPEC,
    "litpose": _LITPOSE_SPEC,
    # A training op produces its framework's shape, so it names the same spec.
    # Declared rather than left to the ``train-`` fallback: the fallback is a
    # rule about names, and a rule about names cannot tell an intended
    # inheritance from a collision. Saying it here makes the intent checkable,
    # and keeps the fallback for kinds nobody has thought about yet.
    "train-sleap": _SLEAP_SPEC,
    # What export-sleap writes: one ONNX graph of a model or of a top-down pair.
    "export-sleap": _SLEAP_EXPORT_SPEC,
    "train-litpose": _LITPOSE_SPEC,
    # TREx's visual-identification weights. The file is ``identity_model.pth``
    # and the path TREx is handed is the extensionless stem beside it, so the
    # reference cannot be probed for -- it has to be declared.
    "train-identity": ModelKindSpec(
        shape="prefix",
        roles=(RoleSpec(role="weights", names=("identity_model.pth",)),),
        label="identity model",
    ),
}
"""Per-kind specs. A kind absent here is a single weights file, which is what
every Ultralytics-backed training op produces."""

_DEFAULT_SPEC: Final = ModelKindSpec()


def spec_for(kind: str) -> ModelKindSpec:
    """The spec for *kind*, or the single-weights-file default.

    ``train-<framework>`` resolves to ``<framework>``'s spec, because a training
    op that produces a framework's model produces that framework's *shape* --
    ``train-litpose`` writes exactly the directory ``litpose`` describes. The two
    names are genuinely different things and both are needed: the op kind says
    which ``models/<kind>/index.csv`` a row lives in, the spec says what the
    artifact looks like. Deriving one from the other beats asking every caller to
    carry both.

    The fallback is narrow by construction: ``train-pose``, ``train-points`` and
    ``train-localizer`` strip to names no spec claims, so they land on the
    single-file default, which is what Ultralytics and the localizer produce.
    """
    spec = MODEL_KINDS.get(kind)
    if spec is not None:
        return spec
    framework = kind.removeprefix("train-")
    return MODEL_KINDS.get(framework, _DEFAULT_SPEC)


@dataclass(frozen=True, slots=True)
class ModelArtifact:
    """One model: where it lives, what inside it counts, and what runs it.

    Attributes:
        root: The reference itself -- the file, the directory, or the prefix.
        files: Each resolved significant file paired with its role, in spec
            order. What identity reads and what ``consumed_source_roots``
            records.
        exec_path: What the tool is handed. Differs from *root* only for a
            prefix, where the root is the stem and the file is the stem plus an
            extension.
        digest: This artifact's weights digest, kept per-artifact because
            SLEAP's payload is an ordered list of them.
    """

    root: Path
    files: tuple[tuple[Role, Path], ...]
    exec_path: Path
    digest: str

    def file_for(self, role: Role) -> Path | None:
        """The resolved file for *role*, or ``None`` when the spec made it optional."""
        for candidate_role, path in self.files:
            if candidate_role == role:
                return path
        return None


@dataclass(frozen=True, slots=True)
class ResolvedModel:
    """Weights, and what names them.

    Returned instead of a widened tuple. There are five unpack sites and the
    added field is a third string beside two that already look like identifiers;
    a positional swap between ``run_id`` and ``digest`` would type-check, run,
    and mint plausible-looking identities from the wrong value.

    ``run_id`` is the training run that produced these weights, or ``""`` for
    weights handed in as a bare path -- there is no run to name. ``digest`` is
    what makes that second case identifiable anyway.

    ``link_id`` and ``link_uuid`` say which linked dataset served a registered
    run, and are empty when this dataset's own index did. They are
    provenance and never reach identity: the run identifier already names the
    model, and naming where it was found would make one model two.

    ``members`` names each model that the references named, in reference order:
    by its training run id, or, for a model handed in by path, by the digest that
    resolving it alone reports. One reference has one member, named as
    ``model_id`` names it. A set of several has no ``run_id`` and is named by a
    digest over all its artifacts, which differs from every member's. The members
    are therefore recorded as provenance, where a search for the tracks that a
    model made finds them.

    ``model_types`` records the model type that each artifact's config selects,
    in reference order, ``""`` for an artifact without one. It is provenance,
    read from the configs while the references resolve.
    """

    artifacts: tuple[ModelArtifact, ...]
    run_id: str
    digest: str
    members: tuple[str, ...]
    model_types: tuple[str, ...] = ()
    link_id: str = ""
    link_uuid: str = ""

    @property
    def model_type(self) -> str:
        """The first model type that an artifact's config selects, else ``""``."""
        return next((found for found in self.model_types if found), "")

    @property
    def path(self) -> Path:
        """What the tool is handed, for a reference carrying one artifact.

        The first artifact when there are several, which is the centroid stage of
        a SLEAP top-down pair -- callers wanting both want :attr:`paths`.
        """
        return self.artifacts[0].exec_path

    @property
    def paths(self) -> list[Path]:
        """Every artifact's execution path, in reference order."""
        return [artifact.exec_path for artifact in self.artifacts]

    @property
    def significant_files(self) -> tuple[Path, ...]:
        """Every declared file across every artifact, in spec order.

        What ``consumed_roots_for`` is given, so a run records the bytes it
        actually read rather than a directory that may hold anything.
        """
        return tuple(
            path for artifact in self.artifacts for _role, path in artifact.files
        )

    @property
    def model_id(self) -> str:
        """What identity calls this model.

        The training run when there is one: readable, stable across a copy or a
        move, and it already names a directory a human can go and look at. The
        weights digest otherwise. **Never the path** -- a path names a location,
        and two locations hold different weights as readily as the same ones,
        which is the defect this identity closes.
        """
        return self.run_id or self.digest


# --- Resolving one artifact -------------------------------------------------


def _resolve_role(directory: Path, role: RoleSpec, spec: ModelKindSpec) -> Path | None:
    """Find *role*'s file inside *directory*, or raise when it is required.

    Named candidates first, then the glob, then the fallback glob -- each sorted,
    so a directory holding several checkpoints always resolves to the same one.
    """
    for name in role.names:
        candidate = directory / name
        if candidate.exists():
            return candidate

    matches: list[Path] = []
    if role.glob:
        matches = sorted(directory.glob(role.glob))
    if not matches and role.fallback_glob:
        matches = sorted(directory.glob(role.fallback_glob))
    if matches:
        if role.prefer:
            preferred = [m for m in matches if role.prefer in m.name.lower()]
            return preferred[-1] if preferred else matches[-1]
        return matches[0]

    if not role.required:
        return None
    wanted = " / ".join(role.names) or role.glob
    remedy = f". {role.remedy}" if role.remedy else ""
    raise FileNotFoundError(
        f"No {spec.label} {role.role} ({wanted}) found in directory: "
        f"{directory}{remedy}"
    )


def _selected_tokens(node: object, into: set[str]) -> None:
    """Collect every token the document *selects*, as opposed to merely mentions.

    A token is selected when it is a mapping key with a non-null value -- the
    shape a framework uses to say "this head, configured so" -- or when it is a
    scalar value, the shape used to say ``model_type: heatmap``. A key whose
    value is null is the opposite of a selection: it is the framework listing a
    candidate it did *not* pick.
    """
    if isinstance(node, dict):
        for key, value in node.items():  # pyright: ignore[reportUnknownVariableType]
            if isinstance(key, str) and value is not None:
                into.add(key)
            _selected_tokens(value, into)
    elif isinstance(node, list):
        for value in node:  # pyright: ignore[reportUnknownVariableType]
            _selected_tokens(value, into)
    elif isinstance(node, str):
        into.add(node)


def _configured_head(document: object, spec: ModelKindSpec) -> str | None:
    """The model type that *document*'s head mapping configures, if it has one.

    The mapping at :attr:`ModelKindSpec.head_configs_path` is where the framework
    declares the head, so it decides alone: its one non-null entry, when *spec*
    recognises it, and ``""`` otherwise -- an unrecognised head, none, or several.
    The rest of the document is not consulted. Its scalar values name heads that
    were not trained: a skeleton node or an anchor part named ``centroid`` read a
    bottom-up model as a centroid model.

    Returns:
        The configured model type, ``""`` for a mapping that names none *spec*
        recognises, or ``None`` when *spec* declares no path or *document* has no
        mapping there, and the selected tokens are read instead.
    """
    if not spec.head_configs_path:
        return None
    node = value_at(document, *spec.head_configs_path)
    if not is_str_mapping(node):
        return None
    configured = [head for head, value in node.items() if value is not None]
    if len(configured) == 1 and configured[0] in spec.model_types:
        return configured[0]
    return ""


def _read_model_type(directory: Path, spec: ModelKindSpec) -> str:
    """Best-effort ``model_type`` token from the config, for provenance.

    Parsed rather than scanned as text. A text scan cannot tell
    ``centered_instance: {...}`` from ``multi_class_topdown: null``, and a
    framework that writes its *merged* config names every head it knows -- eight
    of them null and one configured. Every SLEAP model was then recorded as
    whichever token came first in :data:`ModelKindSpec.model_types`, regardless
    of what was trained.

    A kind that declares :attr:`ModelKindSpec.model_type_key` is read from that
    key alone (:func:`_keyed_model_type`).

    A kind that declares :attr:`ModelKindSpec.head_configs_path` is read from
    that mapping wherever the config has one (:func:`_configured_head`). What the
    whole document selects is read otherwise, for every other kind and for a
    config without the mapping.

    YAML covers JSON, so one parse serves both ``config_names`` spellings. This
    is provenance recorded on a row, not identity, so an unreadable or
    unparseable config gives an empty string rather than raising -- and a
    document that parses to nothing recognisable falls back to the text scan,
    which is still right for a config that names only what it selected.

    The first config that exists is the one consulted -- a second candidate is a
    different serialisation of the same thing, not a fallback.
    """
    text = _config_text(directory, spec)
    if text is None:
        return ""
    document = _parsed_config(text)
    if spec.model_type_key:
        return _keyed_model_type(document, spec)
    configured = _configured_head(document, spec)
    if configured is not None:
        return configured
    selected: set[str] = set()
    _selected_tokens(document, selected)
    for token in spec.model_types:
        if token in selected:
            return token
    for token in spec.model_types:
        if token in text:
            return token
    return ""


def _keyed_model_type(document: object, spec: ModelKindSpec) -> str:
    """The model type that *document* names at :attr:`ModelKindSpec.model_type_key`.

    ``""`` when the key is absent, holds no string, or holds a token that *spec*
    does not list. The text of the document is not read for any other token.
    """
    node = value_at(document, *spec.model_type_key)
    if isinstance(node, str) and node in spec.model_types:
        return node
    return ""


def _config_text(directory: Path, spec: ModelKindSpec) -> str | None:
    """Return the text of the first config of *spec* in *directory*.

    ``None`` when *directory* has none of :attr:`ModelKindSpec.config_names`,
    or the first that exists does not read.
    """
    for name in spec.config_names:
        config = directory / name
        if not config.exists():
            continue
        try:
            return config.read_text()
        except OSError:
            return None
    return None


def _parsed_config(text: str) -> object:
    """Return the YAML document of *text*, or ``None`` when it does not parse."""
    try:
        document: object = yaml.safe_load(text)
    except yaml.YAMLError:
        return None
    return document


_EMBEDDING_DIM_PATH: Final = (
    "model_config",
    "head_configs",
    SLEAP_EMBEDDING_HEAD,
    "embedding",
    "embedding_dim",
)
"""Where a sleap-nn embedding model's config declares its vector length."""


def embedding_dim(resolved: ResolvedModel) -> int:
    """Return the vector length of the embedding model of *resolved*.

    Reads the first embedding model's config at
    ``model_config.head_configs.embedding.embedding.embedding_dim``.

    Args:
        resolved: A resolved SLEAP model set.

    Returns:
        The number of values in one appearance vector.

    Raises:
        ValueError: *resolved* has no embedding model, or its config declares no
            ``embedding_dim`` that is a positive integer. The message names the
            model.
    """
    if SLEAP_EMBEDDING_HEAD not in resolved.model_types:
        msg = "The model set has no embedding model and therefore no embedding_dim."
        raise ValueError(msg)
    artifact = resolved.artifacts[resolved.model_types.index(SLEAP_EMBEDDING_HEAD)]
    text = _config_text(artifact.root, _SLEAP_SPEC)
    document = None if text is None else _parsed_config(text)
    node = value_at(document, *_EMBEDDING_DIM_PATH)
    if isinstance(node, int) and not isinstance(node, bool) and node > 0:
        return node
    location = ".".join(_EMBEDDING_DIM_PATH)
    msg = (
        f"The embedding model {str(artifact.root)!r} declares {node!r} at "
        f"{location} in its training config, and an appearance vector needs a "
        "positive integer length there."
    )
    raise ValueError(msg)


def _resolve_artifact(reference: Path, spec: ModelKindSpec) -> ModelArtifact:
    """One reference -> one artifact, per *spec*'s shape."""
    if spec.shape == "file":
        if not reference.exists():
            raise FileNotFoundError(f"{spec.label} file does not exist: {reference}")
        return ModelArtifact(
            root=reference,
            files=(("weights", reference),),
            exec_path=reference,
            digest=file_digest(reference),
        )

    if spec.shape == "prefix":
        # The stem does not exist; the file beside it does. Probed only here and
        # never by inspection, so a run_id-shaped reference cannot accidentally
        # glob the working directory.
        named = [reference.parent / name for name in spec.roles[0].names]
        found = [candidate for candidate in named if candidate.exists()]
        if not found:
            found = sorted(reference.parent.glob(reference.name + ".*"))
        if not found:
            raise FileNotFoundError(f"{spec.label} prefix names no file: {reference}.*")
        return ModelArtifact(
            root=reference,
            files=(("weights", found[0]),),
            exec_path=reference,
            digest=file_digest(found[0]),
        )

    if not reference.exists():
        raise FileNotFoundError(f"{spec.label} directory does not exist: {reference}")
    if not reference.is_dir():
        raise NotADirectoryError(
            f"{spec.label} reference is not a directory: {reference}"
        )
    files: list[tuple[Role, Path]] = []
    weights: Path | None = None
    for role in spec.roles:
        resolved = _resolve_role(reference, role, spec)
        if resolved is None:
            continue
        files.append((role.role, resolved))
        if role.role == "weights":
            weights = resolved
    if weights is None:
        raise FileNotFoundError(f"{spec.label} directory has no weights: {reference}")
    return ModelArtifact(
        root=reference,
        files=tuple(files),
        exec_path=reference,
        digest=file_digest(weights),
    )


def _identity(artifacts: Sequence[ModelArtifact], spec: ModelKindSpec) -> str:
    """The digest naming *artifacts*, spelled the way *spec* declares.

    Two spellings, and the split is what keeps every existing identifier where it
    is. With no ``payload_prefix`` the identity *is* the weights digest,
    unwrapped, as a single-file model mints it. With one, it
    is ``hash_params`` over ``<prefix>_<role>`` keys, which is what the SLEAP and
    Lightning Pose resolvers already minted, down to the list-valued weights key
    SLEAP uses even for a single directory.
    """
    if spec.payload_prefix is None:
        return artifacts[0].digest

    payload: dict[str, object] = {}
    for role in spec.roles:
        if not role.in_identity:
            continue
        digests = [
            file_digest(path)
            for artifact in artifacts
            for candidate_role, path in artifact.files
            if candidate_role == role.role
        ]
        if not digests:
            continue
        payload[f"{spec.payload_prefix}_{role.role}"] = (
            digests if spec.arity == "ordered" else digests[0]
        )
    return hash_params(payload)


def _model_type_of(artifact: ModelArtifact, spec: ModelKindSpec) -> str:
    """Provenance for a directory-shaped artifact; nothing to read otherwise."""
    return _read_model_type(artifact.root, spec) if spec.shape == "directory" else ""


# --- Public entry points ----------------------------------------------------


@dataclass(frozen=True, slots=True)
class _RegisteredArtifact:
    """Where a registered run's artifact is, and which dataset's index said so.

    Attributes:
        path: The artifact that the index row names.
        run_root: The run's directory in the dataset that registers it.
        link_id: The link that served the run, or ``""`` for this dataset.
        link_uuid: The served dataset's ``uuid``, or ``""`` for this dataset.
    """

    path: Path
    run_root: Path
    link_id: str = ""
    link_uuid: str = ""


def _artifact_path_in(ds: Dataset, ref: str, kind: str) -> Path | None:
    """The artifact *ds*'s own index registers for *ref*, or ``None``.

    ``artifact_path`` when the row carries one, ``best_model_path`` otherwise --
    rows written before a model could be a directory name only the single file,
    and they must keep resolving.

    Read with ``keep_default_na=False`` so an empty cell arrives as ``""``. Left
    to its defaults, pandas turns it into ``NaN``, which is *truthy*, so an
    absent ``artifact_path`` resolved to the literal path ``nan`` instead of
    falling back.

    The cell is resolved against *ds*, the dataset that wrote it. A model index
    stores its paths relative to its own root, so a row found in a linked
    dataset and resolved against the dataset that followed the link would name
    a path under the wrong tree.
    """
    idx_path = model_index_path(ds, kind)
    if not idx_path.exists():
        return None
    df = pd.read_csv(idx_path, keep_default_na=False)
    match = df[df["run_id"].astype(str) == ref]
    if match.empty:
        return None
    row = match.iloc[0]
    stored = ""
    if "artifact_path" in match.columns:
        stored = str(row["artifact_path"]).strip()
    if not stored:
        stored = str(row["best_model_path"]).strip()
    return ds.resolve_path(stored)


def _registered_artifact(ds: Dataset, ref: str, kind: str) -> _RegisteredArtifact:
    """The artifact a registered training run left behind, or raise.

    This dataset's own index is asked first, then each linked dataset in declaration
    order. Own-first is what makes a model copied in beside a linked dataset keep
    resolving locally: the copy shares the run identifier, so both rows name the same
    content and the nearer one is the right answer.

    Raises:
        FileNotFoundError: No index for *kind* exists here or in any linked
            dataset.
        KeyError: An index exists and none of them registers *ref*.
        LinkMismatchError: A link that provides models names another dataset.
    """
    searched: list[str] = []
    any_index = False
    for linked in ds.lookup_order("models"):
        idx_path = model_index_path(linked.dataset, kind)
        searched.append(str(idx_path))
        any_index = any_index or idx_path.exists()
        found = _artifact_path_in(linked.dataset, ref, kind)
        if found is None:
            continue
        run_root = model_run_root(linked.dataset, kind, ref)
        if linked.link is None:
            return _RegisteredArtifact(path=found, run_root=run_root)
        return _RegisteredArtifact(
            path=found,
            run_root=run_root,
            link_id=linked.link_id,
            link_uuid=linked.dataset.uuid or "",
        )

    own_index = searched[0]
    searched_links = (
        f" Linked datasets searched: {', '.join(searched[1:])}."
        if len(searched) > 1
        else ""
    )
    if not any_index:
        raise FileNotFoundError(
            f"Model reference '{ref}' is not a path and {own_index} does not "
            f"exist; cannot resolve as a run_id.{searched_links}"
        )
    raise KeyError(f"No model run_id '{ref}' found in {own_index}.{searched_links}")


def _probe_path(ds: Dataset | None, ref: str) -> Path:
    """The path to probe on disk for *ref*, ``~`` expanded.

    An absolute reference resolves through *ds*, so a path that the submitting
    machine recorded is found under the mount that this machine holds it at. The
    reference string itself, which a run's params hash, is not rewritten. A
    relative reference stays relative to the working directory, and with no
    *ds* an absolute one is probed as written.
    """
    path = user_path(ref)
    if ds is None or not path.is_absolute():
        return path
    return ds.resolve_path(path)


def resolve_model(ds: Dataset, ref: str, kind: str) -> ResolvedModel:
    """Resolve a model reference to its artifact, lineage and content digest.

    *ref* is either a filesystem path to a model artifact or a prior training
    ``run_id`` in ``models/<kind>/index.csv`` -- this dataset's, or that of a
    dataset its manifest links. This powers
    retrain-from-existing-model and the trained-model -> TREx ``detect_model``
    handoff.

    A bare path is still accepted. Refusing it would break the documented
    ``detect_model=/path/to/best.pt`` workflow, and the digest is precisely the
    answer to "this reference carries no lineage", so refusal buys nothing that
    measuring does not.

    The digest is computed on both branches. For a registered model it never
    reaches identity -- ``model_id`` prefers the run -- but it is what the index
    row records and what a future integrity check would compare.

    Args:
        ds: The dataset whose ``models/`` root holds the run index.
        ref: A path to the artifact, or a registered training ``run_id``.
        kind: Selects the spec in :data:`MODEL_KINDS`. An unregistered kind
            resolves as a single weights file.

    Returns:
        The resolved model, carrying one artifact.

    Raises:
        FileNotFoundError: The reference names nothing, or the artifact is
            missing a required file.
        NotADirectoryError: A directory-shaped kind was given a file.
        KeyError: A ``run_id`` absent from this dataset's index and from every
            linked dataset's.
    """
    spec = spec_for(kind)
    # Only the filesystem probe is expanded and mapped. `ref` itself stays as given,
    # because it is also the registry key below and a run identifier never carries
    # a `~`.
    # Unexpanded, `~/models/best.pt` fails `exists()` and falls through to the
    # index, reporting a missing run_id for what is plainly a path.
    reference = _probe_path(ds, ref)
    if _looked_up(ref, reference, spec):
        return _resolve_registered(ds, ref, kind)
    artifact = _resolve_artifact(reference, spec)
    digest = _identity((artifact,), spec)
    return ResolvedModel(
        artifacts=(artifact,),
        run_id="",
        digest=digest,
        members=(digest,),
        model_types=(_model_type_of(artifact, spec),),
    )


def registered_run_root(ds: Dataset, ref: str, kind: str) -> Path | None:
    """Return the run root of the training run that *ref* names.

    *ref* is read as a path or a run id as :func:`resolve_model` reads it. A run
    id is found in this dataset's index of *kind* or in a linked dataset's. The
    weights are not opened, and the weights of a registered run are not checked
    to exist.

    Args:
        ds: The dataset whose ``models/`` root contains the run index.
        ref: A path to the weights, or a registered training ``run_id``.
        kind: The training kind whose indexes are searched.

    Returns:
        The run root in the dataset that registers the run, or ``None`` for a
        path reference, also for a path inside a run root.

    Raises:
        ModelNotFoundError: *ref* is neither an existing path nor registered
            in a reachable index of *kind*.
        LinkMismatchError: A link that provides models names another dataset.
    """
    reference = _probe_path(ds, ref)
    if not _looked_up(ref, reference, spec_for(kind)):
        return None
    try:
        registered = _registered_artifact(ds, ref, kind)
    except LOOKUP_ERRORS as error:
        raise _model_not_found(error, reference=ref, model_kind=kind) from error
    return registered.run_root


def holds_model_weights(ds: Dataset | None, ref: str, kind: str) -> bool:
    """Return whether the directory that path *ref* names holds weights of *kind*.

    Reads the weights role of the kind's spec alone, so a directory that lacks a
    config or a sidecar still holds the weights of its kind. A path that is not a
    directory, and a kind whose artifact is not one, hold none.

    Args:
        ds: Maps an absolute path that another machine recorded, or ``None``.
        ref: A path reference.
        kind: Selects the spec in :data:`MODEL_KINDS`.
    """
    spec = spec_for(kind)
    directory = _probe_path(ds, ref)
    if spec.shape != "directory" or not directory.is_dir():
        return False
    for role in spec.roles:
        if role.role != "weights":
            continue
        try:
            return _resolve_role(directory, role, spec) is not None
        except FileNotFoundError:
            return False
    return False


def _looked_up(ref: str, reference: Path, spec: ModelKindSpec) -> bool:
    """Return whether *ref* resolves through the model index rather than as a path.

    A path that exists is read as a path, whatever it is called, as
    :func:`model_id_for_ref` reads it. A prefix does not exist, because its
    weights are files beside it, so a prefix is looked up only when it is a run
    id. Probed as a path, a run id is relative to the working directory, and the
    prefix probe would read any weights found there. Any other reference that
    names no existing file is looked up, which is where a run id resolves and
    where a missing path is reported.
    """
    if reference.exists():
        return False
    if spec.shape == "prefix":
        return parse_op_run_id(ref) is not None
    return True


def _registered_reference(path: Path, spec: ModelKindSpec) -> Path:
    """Return the path that a model index row's artifact resolves as under *spec*.

    A prefix kind's row may name the weights file itself, where the tool is
    handed the stem beside it, so the file's suffix is dropped.
    """
    if spec.shape == "prefix" and path.is_file():
        return path.with_suffix("")
    return path


def _resolve_registered(ds: Dataset, ref: str, kind: str) -> ResolvedModel:
    """Return the model a registered run left behind, never probing *ref* as a path.

    Raises:
        FileNotFoundError: No index for *kind* exists here or in any link,
            or the artifact a row names is missing a required file.
        NotADirectoryError: The artifact a row names is not a directory, where
            its kind declares one.
        KeyError: An index exists and none of them registers *ref*.
    """
    spec = spec_for(kind)
    registered = _registered_artifact(ds, ref, kind)
    artifact = _resolve_artifact(_registered_reference(registered.path, spec), spec)
    return ResolvedModel(
        artifacts=(artifact,),
        run_id=ref,
        digest=_identity((artifact,), spec),
        members=(ref,),
        model_types=(_model_type_of(artifact, spec),),
        link_id=registered.link_id,
        link_uuid=registered.link_uuid,
    )


def observed_model_source(*resolved: ResolvedModel | None) -> dict[str, str]:
    """Return the models a run used and where they came from, as variant provenance.

    Merged into the ``observed`` mapping a variant sidecar records. It names
    every member of every model given, in order (:func:`observed_models`), and
    the linked datasets that served any of them. A ``None`` is a model the run
    was not given, such as TREx's identification model on a run without one.

    Provenance and never identity. The run identifier already names the model;
    which dataset happened to hold it is what a later export needs to find the
    weights, and must not make one model mint two variants. A search for the
    tracks that a model made
    (:func:`~mosaic.core.pipeline.tracks_index.tracks_made_with`) reads the
    members, which name each model of a set where the set's digest does not.
    """
    present = [model for model in resolved if model is not None]
    sources = sorted(
        {f"{model.link_id}@{model.link_uuid}" for model in present if model.link_id}
    )
    served = {"model_source": ",".join(sources)} if sources else {}
    members = [member for model in present for member in model.members]
    return {**served, **observed_models(members)}


def resolve_model_set(
    ds: Dataset | None, refs: Sequence[str], kind: str
) -> ResolvedModel:
    """Resolve an ordered set of references as one model.

    SLEAP top-down is two directories -- centroid, then centered-instance -- and
    they are not interchangeable, so the order reaches identity. Resolving here,
    before anything is minted, means an unresolvable reference aborts before any
    run root or tracks variant is written.

    A separate function rather than widening *ref* to ``str | Sequence[str]``:
    ``str`` *is* a ``Sequence[str]``, so the union cannot be discriminated and a
    caller passing one path would silently resolve it character by character.

    Args:
        ds: Resolves a registered ``run_id`` and maps an absolute path through
            the path map. ``None`` does neither, and is honest for an external
            framework model, which never consults the index.
        refs: One reference per artifact, in the order the tool expects them.
        kind: Selects the spec in :data:`MODEL_KINDS`.

    Returns:
        The resolved model, carrying one artifact per reference.

    Raises:
        ValueError: *refs* is empty.
        FileNotFoundError: A reference names nothing, or names a ``run_id``
            while *ds* is ``None``.
    """
    spec = spec_for(kind)
    if not refs:
        raise ValueError(f"resolving a {spec.label} requires at least one reference")

    artifacts: list[ModelArtifact] = []
    members: list[str] = []
    registered: list[str] = []
    served: list[_RegisteredArtifact] = []
    for ref in refs:
        reference = _probe_path(ds, ref)
        by_run = _looked_up(ref, reference, spec)
        if by_run:
            if ds is None:
                raise FileNotFoundError(
                    f"{spec.label} {reference} does not exist, and no dataset was "
                    f"given to look it up in as a run id"
                )
            found = _registered_artifact(ds, ref, kind)
            reference = _registered_reference(found.path, spec)
            registered.append(ref)
            served.append(found)
        artifact = _resolve_artifact(reference, spec)
        artifacts.append(artifact)
        # Named as resolving this reference alone names it.
        members.append(ref if by_run else _identity((artifact,), spec))

    # A run identity names one run. A set assembled from several has no single
    # one to name, so it falls back to the content digest -- exactly as
    # identifying, and it does not pretend otherwise.
    single = len(refs) == 1 and len(registered) == 1
    run_id = registered[0] if single else ""
    return ResolvedModel(
        artifacts=tuple(artifacts),
        run_id=run_id,
        digest=_identity(artifacts, spec),
        members=tuple(members),
        model_types=tuple(_model_type_of(artifact, spec) for artifact in artifacts),
        link_id=served[0].link_id if single else "",
        link_uuid=served[0].link_uuid if single else "",
    )


def model_id_for_ref(ds: Dataset | None, ref: str, kind: str) -> str:
    """What identity will call the model *ref* names, without opening it.

    The half of :func:`resolve_model` a planner needs. Resolving a reference
    reads the artifact off disk, which is exactly right when a run is about to
    load it and exactly wrong when a graph is being planned: the model may be the
    output of a training step that has not run yet, and refusing to name it would
    make a ``train -> infer`` chain unresolvable for no reason.

    It does not have to be opened, because of what ``model_id`` already is. A
    reference that *is* a training run identifier resolves to itself -- that is
    the branch ``resolve_model`` takes through the model index, and the value it
    returns is the reference. So the answer is the same whether the run has
    happened or not, and no disk is touched to get it.

    A bare weights path has no run to name, so its identity is the content digest
    and there is no shortcut: those bytes have to exist. That is not a
    limitation in practice -- a path names weights somebody already has.

    Args:
        ds: The dataset whose model index resolves a registered reference, or
            ``None`` when only the run-identifier branch may be taken.
        ref: A training ``run_id``, or a path to a weights artifact.
        kind: The model kind, selecting the spec.

    Returns:
        The value identity will use: the training run, or the content digest.

    Raises:
        FileNotFoundError: A path reference naming nothing, or a registered one
            with *ds* omitted.
    """
    if parse_op_run_id(ref) is not None and not _probe_path(ds, ref).exists():
        # A run identifier, and not something that happens to sit at that path.
        # `resolve_model` returns this same value through its index branch, so
        # taking it here agrees with execution rather than approximating it.
        return ref
    if ds is None:
        raise FileNotFoundError(
            f"model reference {ref!r} is not a run identifier and no dataset was "
            f"given to resolve it against"
        )
    return resolve_model(ds, ref, kind).model_id


def model_id_for_ref_set(ds: Dataset | None, refs: Sequence[str], kind: str) -> str:
    """The planning half of :func:`resolve_model_set`, for an ordered set.

    A set assembled from several references has no single run to name, so its
    identity is the content digest -- and a digest has to be read. The
    single-reference case is the one that shortcuts, and it is the one that
    matters: it is what makes ``train -> track`` resolvable before the model
    exists.
    """
    if len(refs) == 1:
        return model_id_for_ref(ds, refs[0], kind)
    return resolve_model_set(ds, refs, kind).model_id


# --- An op's declared model -------------------------------------------------


ModelRefusalReason = Literal["runs_no_model", "not_a_run_id", "kind_not_accepted"]
"""Why a model reference was refused.

``runs_no_model``
    The op runs no trained model, so it takes no reference at all.
``not_a_run_id``
    The reference is not a run identifier, where only one is accepted.
``kind_not_accepted``
    The reference is a run of a training kind the op does not run.
"""


class ModelReferenceRefusedError(ClassifiedError, ValueError):
    """A model reference an op's declaration does not accept.

    Raised before any weights are read or any identifier is minted.
    ``mosaic run``, ``mosaic track`` and ``mosaic pipeline plan|run|submit``
    render it as a message.

    Attributes:
        reason: Which refusal this is, for a caller that answers each one
            differently.
        op_kind: The op the reference was offered to.
        reference: The reference as given.
        accepted_kinds: The training op kinds whose run identifiers the op
            accepts. Empty for an op that runs no trained model.
    """

    error_kind: ClassVar[ErrorKind] = "invalid"

    def __init__(
        self,
        message: str,
        *,
        reason: ModelRefusalReason,
        op_kind: str,
        reference: str,
        accepted_kinds: tuple[str, ...],
    ) -> None:
        super().__init__(message)
        self.reason: ModelRefusalReason = reason
        self.op_kind: str = op_kind
        self.reference: str = reference
        self.accepted_kinds: tuple[str, ...] = accepted_kinds

    def error_reason(self) -> str:
        """Return :attr:`reason`."""
        return self.reason

    def error_detail(self) -> dict[str, JsonValue]:
        """Return the op, the reference and the kinds that the op accepts."""
        accepted: list[JsonValue] = list(self.accepted_kinds)
        return {
            "op_kind": self.op_kind,
            "reference": self.reference,
            "accepted_kinds": accepted,
        }


class ModelNotFoundError(ClassifiedError, LookupError):
    """A run identifier of an accepted kind, or a weights path, without a model.

    Raised by :func:`resolve_op_model` in place of the ``FileNotFoundError``,
    ``KeyError`` or ``NotADirectoryError`` resolution raises: no index registers
    the run, or the artifact its row names is gone or is not the shape its kind
    declares. A separate type so a caller can tell a model found nowhere from
    one of the wrong kind. Raised by :func:`registered_run_root` for a missing
    weights path and an unregistered run, and so by
    :func:`~mosaic.tracking.image_size.resolve_image_size`.
    Also raised by
    :func:`~mosaic.tracking.ops.delete_model.delete_trained_model` when no index
    row registers the run it was asked to delete.

    Attributes:
        reference: The run identifier or weights path that was looked up.
        model_kind: The training op kind whose indexes were searched.
    """

    error_kind: ClassVar[ErrorKind] = "not_found"

    def __init__(self, message: str, *, reference: str, model_kind: str) -> None:
        super().__init__(message)
        self.reference: str = reference
        self.model_kind: str = model_kind

    def error_detail(self) -> dict[str, JsonValue]:
        """Return the reference and the training op kind that was searched."""
        return {"reference": self.reference, "model_kind": self.model_kind}


LOOKUP_ERRORS: Final = (FileNotFoundError, KeyError, NotADirectoryError)
"""The errors of a model lookup for a reference without a model of its kind."""


def _model_not_found(
    error: FileNotFoundError | KeyError | NotADirectoryError,
    *,
    reference: str,
    model_kind: str,
) -> ModelNotFoundError:
    """Return the :class:`ModelNotFoundError` for a lookup that raised *error*.

    Its message is the text of *error*, without the quotes that ``str`` puts
    around the text of a ``KeyError``.
    """
    detail = str(error.args[0]) if error.args else str(error)
    return ModelNotFoundError(detail, reference=reference, model_kind=model_kind)


def model_kind_for(
    op_kind: str,
    declared: ModelReference,
    refs: list[str],
    *,
    path_kind: str | None = None,
) -> str:
    """Return the training kind that *refs* resolve under, given the op's *declared*.

    A run identifier names the training op that wrote it and resolves against
    that op's index, so its kind is read from it, and refused unless *declared*
    accepts it. A reference that is not a run identifier is a weights path,
    which the declaration does not govern, and is read as *path_kind*.

    A list, never a bare string, because a string is a sequence of strings and
    would be read one character at a time.

    Args:
        op_kind: The op the references are offered to, named in a refusal.
        declared: That op's declaration.
        refs: The references as given, in order.
        path_kind: What a weights path is read as: the op's own fallback.
            Omitted, it is the first declared kind.

    Returns:
        The kind of the first run identifier in *refs*, or *path_kind* when
        none of them is one.

    Raises:
        ModelReferenceRefusedError: A run identifier in *refs* is of a kind
            *declared* does not accept.
    """
    kind: str | None = None
    for ref in refs:
        parsed = parse_op_run_id(ref)
        if parsed is None:
            continue
        if parsed.kind not in declared.kinds:
            accepted = " or ".join(declared.kinds)
            message = (
                f"{op_kind} runs models trained by {accepted}, and {ref!r} is "
                f"a {parsed.kind} run."
            )
            raise ModelReferenceRefusedError(
                message,
                reason="kind_not_accepted",
                op_kind=op_kind,
                reference=ref,
                accepted_kinds=declared.kinds,
            )
        kind = kind or parsed.kind
    if kind is not None:
        return kind
    return path_kind if path_kind is not None else declared.kinds[0]


def refuse_unless_run_ids(
    kind: str, declared: ModelReference, refs: Sequence[str]
) -> None:
    """Refuse the first of *refs* that is not a run identifier.

    It reads the references alone. An op that takes its models by run
    identifier calls it to refuse a weights path before any file is read.
    :func:`model_kind_for` checks whether *declared* accepts each run's kind.

    Args:
        kind: The registered op kind the references are offered to.
        declared: That op's declaration. A refusal names its kinds.
        refs: The references as given, in order.

    Raises:
        ModelReferenceRefusedError: A reference is not a run identifier, with
            ``reason="not_a_run_id"``.
    """
    for ref in refs:
        if parse_op_run_id(ref) is not None:
            continue
        accepted = " or ".join(declared.kinds)
        message = (
            f"{ref!r} is not a run id. {kind} takes a model by the run id of "
            f"the {accepted} run that trained it."
        )
        raise ModelReferenceRefusedError(
            message,
            reason="not_a_run_id",
            op_kind=kind,
            reference=ref,
            accepted_kinds=declared.kinds,
        )


def resolve_op_model(ds: Dataset, kind: str, ref: str) -> ResolvedModel:
    """Check that op *kind* can run the model run *ref* names, and resolve it.

    Accepts run identifiers only, for a caller that must not hand the resolver a
    filesystem path from outside. A reference that is not a run identifier is
    refused, and a run identifier is looked up in the model indexes alone, never
    probed for as a path. :func:`resolve_model` accepts either and tries the path
    first.

    The op's :class:`~mosaic.core.pipeline.ops.ModelReference` says which
    training kinds it accepts. The run resolves against this dataset's
    ``models/<kind>/index.csv`` and then each linked dataset's. An op whose
    field takes a list resolves the one run the same way, and the caller passes
    it as a one-element list.

    Args:
        ds: The dataset whose model index, and linked datasets, hold the run.
        kind: The registered op kind the model is for.
        ref: A training run identifier.

    Returns:
        The resolved model, with one artifact.

    Raises:
        KeyError: *kind* names no registered op.
        ModelReferenceRefusedError: The op runs no trained model, *ref* is not
            a run identifier, or it is a run of a kind the op does not accept.
        ModelNotFoundError: No index registers *ref*, or the artifact its row
            names is gone or is not the shape its kind declares.
    """
    register_ops()
    declared = registered_op(kind).model_reference
    if declared is None:
        raise ModelReferenceRefusedError(
            f"{kind} runs no trained model, so it takes no model reference.",
            reason="runs_no_model",
            op_kind=kind,
            reference=ref,
            accepted_kinds=(),
        )
    refuse_unless_run_ids(kind, declared, [ref])
    model_kind = model_kind_for(kind, declared, [ref])
    try:
        return _resolve_registered(ds, ref, model_kind)
    except LOOKUP_ERRORS as error:
        raise _model_not_found(error, reference=ref, model_kind=model_kind) from error
