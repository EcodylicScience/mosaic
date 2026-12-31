"""``multi-head-classifier``: one network that predicts several overlapping behaviors.

Where ``sequence-classifier`` assigns each frame one class, this feature gives each
behavior its own sigmoid output, so behaviors that happen at once are all called. It
trains on ``multi_label_v1`` labels, which score a behavior only for the animals and
frames a person looked at, and it counts a frame in the loss for the outputs that
score it alone.

**Behaviors.** The behaviors are those of the training label files, ordered by id.
Each is a ``pair`` behavior, scored for a pair of tracks, or a ``self`` behavior,
scored for one mouse.

**Categories.** Each entry has a category: the text of its group before the first
separator, the value of a column, or one category for all. The network reads a learned
embedding of it beside every frame. Under ``heads: "per_category"`` each category has
its own output for each behavior, and a row reads its own category's outputs. Under
``shared`` the behaviors have one output each. An output that no training frame scores
writes NaN.

**Fitting.** As ``sequence-classifier``: the entries the ``templates`` run assigned to
``train`` train, on runs of consecutive frames in which any output is scored, and the
step fits once on them whatever scope it runs over. With ``cv_folds`` the training
entries are dealt into folds with the same dealing as ``sequence-classifier``, one model
is fitted without each fold, and ``cv_folds.parquet`` lists each entry's fold, category
and counts of labeled, positive and scored frames. A fold whose training frames hold no
positive of an output keeps that output, which trains on its negatives.

**Output.** One ``prob_<behavior>`` column per behavior and a ``category`` column. On a
table of pairs, each pair row holds the pair behaviors, and one self row for each frame
and focal mouse (``id2`` and ``perspective`` of -1) holds the mean of that mouse's
self behaviors over its pair rows. On a table of individuals, each row holds the self
behaviors. An entry whose category no training entry has is refused.

This module imports torch only inside the functions that fit or apply a network.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Annotated,
    ClassVar,
    Final,
    Literal,
    NotRequired,
    Self,
    TypedDict,
    final,
)

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import (
    Field,
    SerializeAsAny,
    ValidationInfo,
    field_validator,
    model_validator,
)

from mosaic.core.entry import Entry
from mosaic.core.json_value import JsonValue
from mosaic.core.multi_label import (
    MultiLabelFile,
    MultiLabelRows,
    controlled_rows,
    multi_label_file,
    multi_label_rows,
)
from mosaic.core.params import HASH_EXCLUDE, Declared
from mosaic.core.pipeline.behavior_reads import BEHAVIOR_ROOT
from mosaic.core.pipeline.column_contract import (
    META_COLUMNS_KEPT,
    Column,
    Payload,
    Prefix,
    Provides,
    Requirement,
)
from mosaic.core.pipeline.feature_levels import EmitsLevel, RelatesLevel
from mosaic.core.pipeline.loading import row_individual_pairs
from mosaic.core.pipeline.memory_need import (
    MemoryNeed,
    StepInput,
    UnknownMemoryNeed,
)
from mosaic.core.pipeline.types import (
    COLUMNS,
    DependencyLookup,
    GlobalModelParams,
    GroundTruthLabelsSource,
    InputRequire,
    Inputs,
    InputStream,
    JoblibArtifact,
    JoblibLoadSpec,
    LabeledTemplatesRef,
    Result,
)
from mosaic.core.pipeline.writers import write_parquet_atomic
from mosaic.core.revision_labels import LabelInput
from mosaic.core.spaces import TRACK_SPACES, TrackSpace

from .classifier_common import (
    CATEGORY_COLUMN,
    FOLD_TABLE_FILE,
    PROBABILITY_COLUMN,
    CvContinuousGroups,
    CvGroupBy,
    CvRecord,
    CvSeed,
    FitReporting,
    check_cross_validation,
    continuous_groups_of_training,
    cv_record,
    deal_folds,
    scoring_folds,
    standardize,
    stored_folds,
)
from .helpers import (
    check_memory_headroom,
    ensure_columns,
    entry_identity,
    meta_columns,
    refuse_repeated_series_rows,
    train_entries_and_labeled_rows_of_templates,
    write_bundle,
)
from .registry import register_feature
from .sequence_classifier import (
    APPLY_DEVICE_DESCRIPTION,
    BATCH_SIZE_DESCRIPTION,
    CLIP_DESCRIPTION,
    COLUMNS_DESCRIPTION,
    CROP_LENGTH_DESCRIPTION,
    DEVICE_DESCRIPTION,
    GRAD_CLIP_DESCRIPTION,
    HEAD_CONFIG_DESCRIPTION,
    HEAD_DESCRIPTION,
    HEAD_REVISION_DESCRIPTION,
    INPUT_DROPOUT_DESCRIPTION,
    LEARNING_RATE_DESCRIPTION,
    MIN_RUN_DESCRIPTION,
    MIN_STD,
    N_THREADS_DESCRIPTION,
    PCT_START_DESCRIPTION,
    RANDOM_STATE_DESCRIPTION,
    STEPS_DESCRIPTION,
    TORCH,
    WEIGHT_DECAY_DESCRIPTION,
    SequenceClassifier,
    SequenceClassifierModel,
    fit_environment,
)
from .sequence_heads import (
    HeadConfig,
    assemble_network,
    get_head,
    head_source_digest,
    network_reach,
)
from .sequence_series import (
    FIT_MEMORY_ADVICE,
    collect_runs,
    labeled_rows_memory_need,
    labeled_rows_preflight,
    predict_series,
    rebuild_network,
)
from .sequence_training import (
    OutputBlocks,
    Sampler,
    TrainingRun,
    apply_device_for,
    deterministic_torch,
    fit_peak_bytes,
    masked_bce_loss,
    network_state,
    predict_probabilities,
    run_statistics,
    seed_torch,
    stack_runs,
    sub_seed,
    torch_threads,
    train_network,
)

if TYPE_CHECKING:
    from torch import nn

    from mosaic.core.dataset import Dataset

__all__ = [
    "Behavior",
    "BehaviorKind",
    "CategorySource",
    "ClassWeighting",
    "HeadLayout",
    "MultiHeadClassifier",
    "MultiHeadClassifierBundle",
    "MultiHeadClassifierModel",
    "MultiHeadClassifierModelArtifact",
    "NO_CATEGORY",
    "entry_category",
    "output_class_weights",
    "resolve_behaviors",
    "series_targets",
    "train_categories",
]

log = logging.getLogger(__name__)

_FEATURE_NAME: Final = "multi-head-classifier"
_TRAINING_FILE: Final = "multi_head_classifier_model.joblib"

BehaviorKind = Literal["pair", "self"]
"""Whom a behavior is scored on: a pair of tracks, or a single mouse."""

CategorySource = Literal["group_prefix", "column", "none"]
"""Where an entry's category comes from."""

HeadLayout = Literal["per_category", "shared"]
"""One output per (category, behavior), or one per behavior."""

ClassWeighting = Literal["balanced", "sqrt", "none"]
"""How an output's positives weigh in the loss."""

NO_CATEGORY: Final = "none"
"""The one category of ``category: "none"``."""

_KINDS: Final[tuple[BehaviorKind, BehaviorKind]] = ("pair", "self")
_DOUBLE_UNDERSCORE: Final = "__"


@dataclass(frozen=True, slots=True)
class Behavior:
    """One behavior of the classifier.

    Attributes:
        identifier: Its id in the label files, after ``remap``.
        name: Its name, which its ``prob_<name>`` column carries.
        kind: ``pair`` where the files score it for a pair of tracks, ``self``
            where they score it for one mouse, ``None`` where no file scores it.
    """

    identifier: int
    name: str
    kind: BehaviorKind | None


def _controlled_flags(
    path: LabelInput,
    file: MultiLabelFile,
    remap: Mapping[int, int] | None,
    mask: Collection[int] | None,
) -> MultiLabelRows:
    """Which kinds of triples score each behavior of *file*, after the controls.

    Row 0 is ``1`` for a behavior with a scored triple whose target is a track and
    ``-1`` otherwise, row 1 the same for a triple whose target is ``-1``. The
    controls act on the rows as they act on frames, so a merged behavior holds the
    kinds of every member.
    """
    ids = tuple(int(label) for label in file.label_ids)
    column_of = {label: column for column, label in enumerate(ids)}
    flags = np.full((len(_KINDS), len(ids)), -1, dtype=np.int8)
    scored_on_pair = file.scored_target >= 0
    for row, on_pair in enumerate((True, False)):
        chosen = scored_on_pair if on_pair else ~scored_on_pair
        for label in np.unique(file.scored_label[chosen]):
            flags[row, column_of[int(label)]] = 1
    return controlled_rows(
        MultiLabelRows(
            values=flags,
            label_ids=ids,
            label_names=tuple(str(name) for name in file.label_names),
        ),
        remap=remap,
        mask=mask,
        path=path,
    )


def resolve_behaviors(
    label_files: Iterable[LabelInput],
    *,
    remap: Mapping[int, int] | None,
    mask: Collection[int] | None,
) -> tuple[Behavior, ...]:
    """The behaviors of the training files, after ``mask`` and ``remap``, ordered by id.

    A behavior's kind comes from the scored triples of every file. A behavior
    that a name of ``label_names`` gives but no file scores is kept with kind
    ``None``, and a warning names it.

    Args:
        label_files: The ``multi_label_v1`` file or revision entry of each training
            entry.
        remap: The labels source's ``remap``, or ``None``.
        mask: The labels source's ``mask``, or ``None``.

    Returns:
        The behaviors, ordered by id.

    Raises:
        ValueError: An id is named differently in two files; a behavior is
            scored both for pairs and for single mice; or a name reads as a
            class id (``PROBABILITY_COLUMN``) or contains ``__``; or a
            ``remap`` target is not an id of a file.
    """
    named: dict[int, tuple[str, LabelInput]] = {}
    scored: dict[BehaviorKind, dict[int, LabelInput]] = {kind: {} for kind in _KINDS}
    for path in label_files:
        flags = _controlled_flags(path, multi_label_file(path), remap, mask)
        for column, (identifier, name) in enumerate(
            zip(flags.label_ids, flags.label_names, strict=True)
        ):
            first = named.setdefault(identifier, (name, path))
            if first[0] != name:
                raise ValueError(
                    f"{path}: behavior id {identifier} is named {name!r} here and "
                    f"{first[0]!r} in {first[1]}. Rename it in one file, or mask or "
                    f"remap id {identifier} on the labels source."
                )
            for row, kind in enumerate(_KINDS):
                if flags.values[row, column] == 1:
                    _ = scored[kind].setdefault(identifier, path)
    behaviors = tuple(
        _behavior(identifier, named[identifier][0], scored)
        for identifier in sorted(named)
    )
    for behavior in behaviors:
        _refuse_name(behavior)
    unscored = [b.name for b in behaviors if b.kind is None]
    if unscored:
        log.warning(
            "no training file scores the behaviors %s. Their probability columns "
            "are NaN",
            unscored,
        )
    return behaviors


def _behavior(
    identifier: int, name: str, scored: Mapping[BehaviorKind, Mapping[int, LabelInput]]
) -> Behavior:
    """The behavior *identifier*, with the kind that the files score it as.

    Raises:
        ValueError: The files score it both for pairs and for single mice.
    """
    on_pair = scored["pair"].get(identifier)
    on_one = scored["self"].get(identifier)
    if on_pair is not None and on_one is not None:
        raise ValueError(
            f"behavior {name!r} (id {identifier}) is scored on a pair of tracks in "
            f"{on_pair} and on a single mouse in {on_one}, and a head takes one "
            f"kind. Mask id {identifier} on the labels source, or score it one way."
        )
    kind: BehaviorKind | None = "pair" if on_pair else "self" if on_one else None
    return Behavior(identifier, name, kind)


def _refuse_name(behavior: Behavior) -> None:
    """Refuse a name whose ``prob_<name>`` column would be misread.

    Raises:
        ValueError: The name reads as a class id, or contains ``__``.
    """
    column = f"prob_{behavior.name}"
    if PROBABILITY_COLUMN.match(column) is not None:
        raise ValueError(
            f"behavior name {behavior.name!r} (id {behavior.identifier}) reads as a "
            f"class id, because its column {column} would read as a class "
            "probability column. Rename the behavior in the label files or mask "
            f"id {behavior.identifier}."
        )
    if _DOUBLE_UNDERSCORE in behavior.name:
        raise ValueError(
            f"behavior name {behavior.name!r} (id {behavior.identifier}) contains "
            f"{_DOUBLE_UNDERSCORE!r}, which its column {column} would carry into the "
            "numbered column of an input merge. Rename the behavior in the label "
            f"files or mask id {behavior.identifier}."
        )


def entry_category(
    rows: pd.DataFrame,
    *,
    source: CategorySource,
    separator: str,
    column: str | None,
) -> str:
    """The category of the entry that *rows* belong to.

    Args:
        rows: The entry's input rows, with ``group`` and ``sequence`` columns.
        source: ``group_prefix`` takes the group's text before the first
            *separator*, or the whole group without one. ``column`` takes the one
            value of *column*. ``none`` gives :data:`NO_CATEGORY`.
        separator: Where a group's prefix ends.
        column: The text column of ``column``.

    Returns:
        The category, as text.

    Raises:
        ValueError: *column* is unset, is not a column of *rows*, holds a missing
            value or holds more than one value, under ``column``.
    """
    group = str(rows[COLUMNS.group_col].iloc[0]) if len(rows) else ""
    if source == "none":
        return NO_CATEGORY
    if source == "group_prefix":
        return group.split(separator, 1)[0]
    entry = f"{group}/{rows[COLUMNS.seq_col].iloc[0] if len(rows) else ''}"
    if column is None:
        raise ValueError(
            "category is 'column' but category_column is unset. Name the text "
            "column of the input that holds each entry's category."
        )
    if column not in rows.columns:
        raise ValueError(
            f"category_column {column!r} is not a column of the input of entry "
            f"{entry}. Name a column of the input."
        )
    values = rows[column]
    if bool(values.isna().any()):
        raise ValueError(
            f"category_column {column!r} of entry {entry} has a missing value. "
            "Fill it, or name a column that holds one value in every row."
        )
    distinct = sorted({str(value) for value in values})
    if len(distinct) > 1:
        raise ValueError(
            f"category_column {column!r} of entry {entry} holds {len(distinct)} "
            f"values {distinct[:5]}, and `category: column` needs one value per "
            "entry. Name a column with one value per entry, such as one that "
            "sequence-tag-columns writes from a sequence tag."
        )
    return distinct[0]


def train_categories(categories: Iterable[str]) -> tuple[str, ...]:
    """The sorted distinct categories of the train entries.

    A category's index in the result is its embedding row and, under
    ``per_category``, the block of its outputs.
    """
    return tuple(sorted(set(categories)))


def _refuse_pair_behaviors_on_individuals(
    label_file: LabelInput,
    remap: Mapping[int, int] | None,
    mask: Collection[int] | None,
) -> None:
    """Refuse a file that scores a behavior for pairs, for rows of single mice.

    Raises:
        ValueError: The file scores a behavior on a pair of tracks after the
            controls.
    """
    flags = _controlled_flags(label_file, multi_label_file(label_file), remap, mask)
    pair = [
        name
        for column, name in enumerate(flags.label_names)
        if flags.values[0, column] == 1
    ]
    if pair:
        raise ValueError(
            f"{label_file} scores the pair behaviors {', '.join(map(repr, pair))} "
            "on a pair of tracks, but the input rows are individual rows (column "
            "id), which carry self behaviors only. Mask the pair behaviors on the "
            "labels source, or train on pair rows."
        )


def series_targets(
    label_file: LabelInput,
    rows: pd.DataFrame,
    *,
    behaviors: Sequence[Behavior],
    remap: Mapping[int, int] | None,
    mask: Collection[int] | None,
) -> npt.NDArray[np.int8]:
    """The targets of the rows of one series, one int8 per row and behavior.

    The rows' values come from ``multi_label_rows`` with the rows' ids and
    :func:`~mosaic.core.multi_label.controlled_rows` with the labels source's
    controls. A self behavior reaches every pair row focal on its mouse through
    the wildcard rule. Under ``per_category`` the network's outputs hold a block of
    these behaviors for each category, and a row's targets belong to the block of
    its entry's category alone (:meth:`_Outputs.block_of`).

    Args:
        label_file: The entry's ``multi_label_v1`` file or revision entry.
        rows: The series' rows: pair rows (``id1``, ``id2``) or individual rows
            (``id``), with a ``frame`` column.
        behaviors: The classifier's behaviors, as :func:`resolve_behaviors`
            returns them with the same controls.
        remap: The labels source's ``remap``, or ``None``.
        mask: The labels source's ``mask``, or ``None``.

    Returns:
        An array of shape ``(len(rows), len(behaviors))``: ``1`` where the
        behavior happens, ``0`` where it was scored as not happening, ``-1``
        elsewhere. A frame is labeled when any behavior is not ``-1``.

    Raises:
        ValueError: The rows carry no integer ids; they are individual rows and
            the file scores a pair behavior; the file holds a behavior that
            *behaviors* lacks; or a ``remap`` target is not an id of the file.
    """
    ids = row_individual_pairs(rows)
    if ids is None:
        raise ValueError(
            f"{label_file}: the rows have no integer ids (id1 and id2, or id), so "
            "no behavior can be matched to them. Train on rows of pairs "
            "(id1, id2) or of individuals (id)."
        )
    if "id1" not in rows.columns or "id2" not in rows.columns:
        _refuse_pair_behaviors_on_individuals(label_file, remap, mask)
    matrix = controlled_rows(
        multi_label_rows(
            label_file, rows[COLUMNS.frame_col].to_numpy(dtype=np.int64), ids
        ),
        remap=remap,
        mask=mask,
        path=label_file,
    )
    column_of = {behavior.identifier: i for i, behavior in enumerate(behaviors)}
    values = np.full((len(rows), len(behaviors)), -1, dtype=np.int8)
    for column, (identifier, name) in enumerate(
        zip(matrix.label_ids, matrix.label_names, strict=True)
    ):
        at = column_of.get(identifier)
        if at is None or behaviors[at].name != name:
            raise ValueError(
                f"{label_file}: behavior {name!r} (id {identifier}) is not among "
                f"the classifier's behaviors {[b.name for b in behaviors]}. Resolve "
                "the behaviors from the files and controls the targets use."
            )
        values[:, at] = matrix.values[:, column]
    return values


def output_class_weights(
    positives: npt.NDArray[np.int64],
    scored: npt.NDArray[np.int64],
    how: ClassWeighting,
) -> npt.NDArray[np.float64]:
    """The weight of each output's positives in the loss, from its training cells.

    ``balanced`` is the output's negatives over its positives, ``sqrt`` the square
    root of that, ``none`` 1. Only cells whose target is 0 or 1 count. An output
    with no positive or no negative takes 1.

    Args:
        positives: The training cells of each output whose target is 1.
        scored: The training cells of each output whose target is 0 or 1.
        how: The weighting.
    """
    if how == "none":
        return np.ones(len(positives))
    negatives = scored - positives
    ratio = np.ones(len(positives))
    np.divide(negatives, positives, out=ratio, where=(positives > 0) & (negatives > 0))
    return np.sqrt(ratio) if how == "sqrt" else ratio


# --- Model artifact ---


class MultiHeadClassifierModel(SequenceClassifierModel):
    """One fitted network, as ``sequence-classifier`` stores it, and what it scored.

    ``scored`` holds one flag per output: whether any training frame of this model
    scores it. An output with no flag writes NaN.
    """

    scored: list[bool]


class MultiHeadClassifierBundle(TypedDict):
    """What a fit leaves: the models, and what rebuilds their network and its outputs.

    The behaviors are three lists of one length: their ids, their names and their
    kinds (``None`` for a behavior no file scores). ``categories`` is the sorted list
    of the train entries' categories. Under ``per_category`` the outputs are the
    behaviors of the first category, then those of the second, and so on. A
    ``category_embedding`` of 0 means the network has no category embedding.
    """

    version: str
    head: str
    head_config: dict[str, object]
    head_revision: int
    head_source_digest: str
    input_dropout: float
    clip: float
    columns: list[str]
    behavior_ids: list[int]
    behavior_names: list[str]
    behavior_kinds: list[BehaviorKind | None]
    categories: list[str]
    heads: HeadLayout
    category_embedding: int
    models: list[MultiHeadClassifierModel]
    environment: dict[str, str]
    cv: NotRequired[CvRecord]


class MultiHeadClassifierModelArtifact(JoblibArtifact[MultiHeadClassifierBundle]):
    """Fitted multi-head-classifier bundle (multi_head_classifier_model.joblib)."""

    feature: str = _FEATURE_NAME
    pattern: str = _TRAINING_FILE
    load: JoblibLoadSpec = Field(default_factory=JoblibLoadSpec)


# --- Parameters ---

_TEMPLATES_DESCRIPTION = (
    "The extract-labeled-templates run whose train entries the model fits on. Only "
    "its template_provenance.parquet is read: the model trains on the frame runs of "
    "those entries. Over a multi_label_v1 kind its split does not depend on the "
    "labels, so any one behavior projects it. The step's scope is not part of its "
    "identity: a wider scope applies the fit it has. Mutually exclusive with model."
)

_MODEL_DESCRIPTION = (
    "A pre-fitted MultiHeadClassifierModelArtifact to load instead of training. "
    "Mutually exclusive with templates."
)

_LABELS_DESCRIPTION = (
    "The multi_label_v1 labels the training entries' frames are aligned to. A frame "
    "that no behavior scores is left out of training. mask and remap act on "
    "behaviors, and behavior is refused. Required with templates."
)

_CATEGORY_DESCRIPTION = (
    "Where an entry's category comes from: group_prefix (the text of its group "
    "before category_separator), column (the one value of category_column), or none "
    "(one category for every entry)."
)

_CATEGORY_SEPARATOR_DESCRIPTION = (
    "Under group_prefix, the text that ends the category in a group's name. A group "
    "without it is its own category."
)

_CATEGORY_COLUMN_DESCRIPTION = (
    "Under column, the text column of the input with one value per entry, such as "
    "one sequence-tag-columns writes from a sequence tag. Required there and "
    "refused elsewhere."
)

_CATEGORY_EMBEDDING_DESCRIPTION = (
    "The width of the learned category embedding, joined to every frame's "
    "standardized columns. Refused at a non-default value under category none."
)

_HEADS_DESCRIPTION = (
    "per_category: one output per category and behavior, and a row reads its "
    "category's. shared: one output per behavior."
)

_CLASS_WEIGHT_DESCRIPTION = (
    "The weight of each output's positives in the loss, from its training frames: "
    "balanced is its negatives over its positives, sqrt the square root of that, "
    "none 1. An output with no positive or no negative takes 1."
)

_CV_FOLDS_DESCRIPTION = (
    "Unset, one model is fitted and scores every entry. Set to K (at least 2), the "
    "training entries are dealt into K folds as sequence-classifier deals them and K "
    "more models are fitted, each without one fold. A training entry is scored by "
    "the model that did not see it, and every other entry by the model fitted on all "
    "training runs. The fold of each entry is in cv_folds.parquet. Needs templates "
    "and is refused beside model."
)


@final
@register_feature
class MultiHeadClassifier(FitReporting):
    """Neural multi-label classifier: one sigmoid output per behavior, and category.

    Field documentation is on
    :class:`~mosaic.behavior.feature_library.multi_head_classifier.MultiHeadClassifier.Params`.
    """

    category = "global"
    costly_fit = True  # a superseded-run cleanup keeps its runs
    resource_class = "gpu"
    fitted_model_fields = ("model",)
    name = _FEATURE_NAME
    # 0.2: ``label_id``, ``chunk_id`` and ``interaction_id``, label and counter
    # columns, are no longer fitted when ``columns`` is unset
    # (``BOOKKEEPING_COLS``).
    version = "0.2"
    parallelizable = False  # one loaded network per instance, and a pass is a series
    # The fit streams the step's inputs but trains only on the entries that
    # ``templates`` assigned to train, and skips the others before touching state.
    scope_dependent = False
    fit_set_pinned_by: ClassVar[str] = "templates"
    # A run given a ``model`` fits nothing, and ``__init__`` clears this for it.
    fits = True  # learns a network
    # A self row combines the pair rows of one mouse, which its input formed
    # within an arena.
    relates: RelatesLevel = "arena-aware"
    accepts_overlap = False  # reads each series as its own sequence
    consumed_roots: tuple[str, ...] = (BEHAVIOR_ROOT,)
    prerequisites = (TORCH,)
    emits: EmitsLevel = "as-input"
    follows_ids: bool = True
    multi_label_reader: ClassVar[bool] = True
    track_spaces: ClassVar[frozenset[TrackSpace]] = frozenset(TRACK_SPACES)
    requires: ClassVar[tuple[Requirement, ...]] = (Payload(), Column(COLUMNS.frame_col))
    provides: ClassVar[Provides] = Provides(
        adds=(Prefix("prob_"), Column("category")),
        conditional=META_COLUMNS_KEPT,
    )
    ModelArtifact = MultiHeadClassifierModelArtifact

    @staticmethod
    def temporal_reach(params: MultiHeadClassifier.Params) -> int | None:
        """Frames on each side that the network reads of its input, the step's own reach.

        The head's reach and that of its refinement stages. ``None`` for a head
        whose reach no option bounds (a GRU), or one that is not registered in the
        process that asks.
        """
        try:
            return network_reach(params.head, params.head_options())
        except ValueError:
            return None

    @staticmethod
    def temporal_reach_by_option() -> dict[str, int | None]:
        """The reach of each registered head at its own defaults, as ``sequence-classifier``'s."""
        return SequenceClassifier.temporal_reach_by_option()

    class Inputs(Inputs[Result]):
        _require: ClassVar[InputRequire] = "nonempty"

    class Params(
        GlobalModelParams[MultiHeadClassifierModelArtifact, LabeledTemplatesRef]
    ):
        templates: Annotated[
            LabeledTemplatesRef | None,
            Declared(_TEMPLATES_DESCRIPTION, descriptive_name="Templates to fit on"),
        ] = None
        model: Annotated[
            MultiHeadClassifierModelArtifact | None,
            Declared(_MODEL_DESCRIPTION, descriptive_name="Trained model to use"),
        ] = Field(default_factory=MultiHeadClassifierModelArtifact)
        labels: Annotated[
            GroundTruthLabelsSource | None,
            Declared(_LABELS_DESCRIPTION, descriptive_name="Labels to use"),
        ] = None
        columns: Annotated[
            list[str] | None,
            Field(min_length=1),
            Declared(COLUMNS_DESCRIPTION, descriptive_name="Columns to use"),
        ] = None
        # --- Categories and heads ---
        category: Annotated[
            CategorySource,
            Declared(_CATEGORY_DESCRIPTION, descriptive_name="Source of category"),
        ] = "group_prefix"
        category_separator: Annotated[
            str,
            Declared(
                _CATEGORY_SEPARATOR_DESCRIPTION,
                descriptive_name="Category separator in group names",
            ),
        ] = "-"
        category_column: Annotated[
            str | None,
            Declared(_CATEGORY_COLUMN_DESCRIPTION, descriptive_name="Category column"),
        ] = None
        category_embedding: Annotated[
            int,
            Field(ge=1),
            Declared(
                _CATEGORY_EMBEDDING_DESCRIPTION,
                descriptive_name="Category embedding width",
            ),
        ] = 8
        heads: Annotated[
            HeadLayout,
            Declared(
                _HEADS_DESCRIPTION, descriptive_name="Output sharing across categories"
            ),
        ] = "per_category"
        # --- Network ---
        head: Annotated[
            str, Declared(HEAD_DESCRIPTION, descriptive_name="Network architecture")
        ] = "gru"
        head_config: Annotated[
            SerializeAsAny[HeadConfig] | None,
            Declared(HEAD_CONFIG_DESCRIPTION, descriptive_name="Network options"),
        ] = None
        head_revision: Annotated[
            int,
            Field(ge=0),
            Declared(
                HEAD_REVISION_DESCRIPTION, descriptive_name="Custom network revision"
            ),
        ] = 0
        input_dropout: Annotated[
            float,
            Field(ge=0.0, lt=1.0),
            Declared(INPUT_DROPOUT_DESCRIPTION, descriptive_name="Input dropout rate"),
        ] = 0.1
        clip: Annotated[
            float,
            Field(gt=0.0),
            Declared(CLIP_DESCRIPTION, descriptive_name="Limit on standardized values"),
        ] = 10.0
        # --- Training ---
        class_weight: Annotated[
            ClassWeighting,
            Declared(_CLASS_WEIGHT_DESCRIPTION, descriptive_name="Class weighting"),
        ] = "sqrt"
        crop_length: Annotated[
            int,
            Field(ge=2),
            Declared(
                CROP_LENGTH_DESCRIPTION,
                unit="frames",
                descriptive_name="Maximum training crop length",
            ),
        ] = 1024
        batch_size: Annotated[
            int,
            Field(ge=1),
            Declared(BATCH_SIZE_DESCRIPTION, descriptive_name="Batch size"),
        ] = 16
        steps: Annotated[
            int,
            Field(ge=1),
            Declared(
                STEPS_DESCRIPTION, unit="steps", descriptive_name="Training length"
            ),
        ] = 2500
        learning_rate: Annotated[
            float,
            Field(gt=0.0),
            Declared(LEARNING_RATE_DESCRIPTION, descriptive_name="Learning rate"),
        ] = 1e-3
        weight_decay: Annotated[
            float,
            Field(ge=0.0),
            Declared(WEIGHT_DECAY_DESCRIPTION, descriptive_name="Weight decay"),
        ] = 1e-3
        pct_start: Annotated[
            float,
            Field(gt=0.0, lt=1.0),
            Declared(
                PCT_START_DESCRIPTION, descriptive_name="Learning rate warmup fraction"
            ),
        ] = 0.1
        grad_clip: Annotated[
            float,
            Field(gt=0.0),
            Declared(GRAD_CLIP_DESCRIPTION, descriptive_name="Maximum gradient norm"),
        ] = 1.0
        min_run: Annotated[
            int,
            Field(ge=2),
            Declared(
                MIN_RUN_DESCRIPTION,
                unit="frames",
                descriptive_name="Minimum labeled run length",
            ),
        ] = 64
        random_state: Annotated[
            int, Declared(RANDOM_STATE_DESCRIPTION, descriptive_name="Random seed")
        ] = 42
        cv_folds: Annotated[
            int | None,
            Field(ge=2),
            Declared(
                _CV_FOLDS_DESCRIPTION,
                descriptive_name="Number of cross-validation folds",
            ),
        ] = None
        cv_seed: CvSeed = 0
        cv_group_by: CvGroupBy = None
        cv_continuous_groups: CvContinuousGroups = ()
        # Not HASH_EXCLUDE: a GPU and a CPU need not give one model.
        device: Annotated[
            Literal["cpu", "cuda"],
            Declared(DEVICE_DESCRIPTION, descriptive_name="Compute device"),
        ] = "cuda"
        # HASH_EXCLUDE: where and how fast a fitted network predicts changes no model.
        apply_device: Annotated[
            Literal["auto", "cpu", "cuda"],
            HASH_EXCLUDE,
            Declared(APPLY_DEVICE_DESCRIPTION, descriptive_name="Prediction device"),
        ] = "auto"
        n_threads: Annotated[
            int,
            Field(ge=1),
            HASH_EXCLUDE,
            Declared(N_THREADS_DESCRIPTION, descriptive_name="Number of CPU threads"),
        ] = 1

        @field_validator("category_separator")
        @classmethod
        def _separator_is_not_empty(cls, value: str) -> str:
            if not value:
                msg = (
                    "category_separator is '', and a group's category is its text "
                    "before the separator. Give the text that ends the category in "
                    "a group's name, such as '-'"
                )
                raise ValueError(msg)
            return value

        @field_validator("head")
        @classmethod
        def _head_is_registered(cls, value: str) -> str:
            _ = get_head(value)
            return value

        @field_validator("head_config", mode="before")
        @classmethod
        def _options_of_the_chosen_head(
            cls,
            value: Mapping[str, JsonValue] | HeadConfig | None,
            info: ValidationInfo,
        ) -> Mapping[str, JsonValue] | HeadConfig | None:
            """Read a mapping of options as those of the head that ``head`` names."""
            head = info.data.get("head")
            if not isinstance(head, str) or not isinstance(value, Mapping):
                return value
            return get_head(head).config.model_validate(value)

        @model_validator(mode="after")
        def _a_fit_and_its_labels(self) -> Self:
            """Settle the options, and name the labels of a fit and of no loaded model."""
            self.head_config = self.head_options()
            self._check_categories()
            if self.pct_start * self.steps <= 1.0:
                msg = (
                    f"pct_start {self.pct_start} of {self.steps} steps leaves no "
                    "step for the schedule to climb over, and the one-cycle "
                    "schedule needs more than one. Raise steps or pct_start"
                )
                raise ValueError(msg)
            if self.templates is not None and self.labels is None:
                msg = (
                    "labels is required with templates: the model trains on the "
                    "labeled frames of the entries the templates run assigned to "
                    "train, and reads their labels from it"
                )
                raise ValueError(msg)
            if self.labels is not None:
                self.labels.refuse_behavior(_FEATURE_NAME, "labels")
            if self.model is not None and self.labels is not None:
                msg = (
                    "labels is read when fitting from templates, and a run given "
                    "a model fits nothing"
                )
                raise ValueError(msg)
            _ = check_cross_validation(
                self.cv_folds,
                self.cv_seed,
                model_given="model" in self.model_fields_set and self.model is not None,
                cv_group_by=self.cv_group_by,
                cv_continuous_groups=self.cv_continuous_groups,
            )
            return self

        def _check_categories(self) -> None:
            """Refuse a category setting that its source does not read.

            Raises:
                ValueError: ``column`` without ``category_column``, a
                    ``category_column`` under another source, or a non-default
                    ``category_embedding`` under ``none``.
            """
            if self.category == "column" and self.category_column is None:
                msg = (
                    "category is 'column' but category_column is unset. Name the "
                    "text column of the input that holds each entry's category"
                )
                raise ValueError(msg)
            if self.category != "column" and self.category_column is not None:
                msg = (
                    f"category_column {self.category_column!r} is set and category "
                    f"is {self.category!r}, which reads no column. Remove "
                    "category_column, or set category to 'column'"
                )
                raise ValueError(msg)
            default = type(self).model_fields["category_embedding"].default
            if self.category == "none" and self.category_embedding != default:
                msg = (
                    f"category_embedding is {self.category_embedding}, and category "
                    f"is 'none', which has one category and no embedding. Leave "
                    f"category_embedding at {default}, or set category to "
                    "'group_prefix' or 'column'"
                )
                raise ValueError(msg)

        @property
        def cv_unit(self) -> Literal["sequence", "block"]:
            """What a fold holds out: always whole sequences, as the shared dealing reads it."""
            return "sequence"

        @property
        def cv_blocks_per_sequence(self) -> int | None:
            """The blocks of each entry, none for folds of whole sequences."""
            return None

        @property
        def cv_gap_frames(self) -> int:
            """The frames around a held-out block, none for folds of whole sequences."""
            return 0

        def head_options(self) -> HeadConfig:
            """Return the options of the chosen head: those given, else its defaults.

            Raises:
                ValueError: The options are those of another head.
            """
            config_class = get_head(self.head).config
            if self.head_config is None:
                return config_class()
            if not isinstance(self.head_config, config_class):
                msg = (
                    f"head_config holds {type(self.head_config).__name__} options, "
                    f"and head {self.head!r} takes {config_class.__name__}"
                )
                raise ValueError(msg)
            return self.head_config

    def __init__(
        self,
        inputs: MultiHeadClassifier.Inputs,
        params: dict[str, object] | None = None,
    ) -> None:
        self.inputs = inputs
        self.params = self.Params.from_overrides(params)
        self.fits = self.params.model is None
        self._apply_device: Literal["cpu", "cuda"] | None = None
        self._reset()

    def _reset(self) -> None:
        self._bundle: MultiHeadClassifierBundle | None = None
        self._fold_of: dict[Entry, int] = {}
        self._cv_table: pd.DataFrame | None = None
        self._train_entries: list[Entry] | None = None
        self._labeled_rows: dict[Entry, int] | None = None
        self._label_files: DependencyLookup = {}
        self._networks: dict[int, nn.Module] = {}

    # --- Feature protocol ---

    def pin_from_dataset(self, ds: Dataset) -> None:
        """Set ``cv_continuous_groups`` from the continuous groups the dataset declares."""
        self.params.cv_continuous_groups = continuous_groups_of_training(
            ds, self.params, self.params
        )

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        self._reset()
        self.fitted_entries: tuple[Entry, ...] | None = None

        cached_path = run_root / _TRAINING_FILE
        if cached_path.exists():
            bundle = MultiHeadClassifierModelArtifact().from_path(cached_path)
            self._adopt(bundle, folds=self.params.cv_folds is not None)
            return True

        if self.params.model is not None and "model" in artifact_paths:
            bundle = self.params.model.from_path(artifact_paths["model"])
            self._adopt(bundle, folds=False)
            return True

        if self.params.templates is not None and "templates" in artifact_paths:
            provenance = train_entries_and_labeled_rows_of_templates(
                artifact_paths["templates"]
            )
            if provenance is None:
                msg = (
                    f"[{self.name}] the templates run left no "
                    "template_provenance.parquet beside its templates, so the "
                    "entries it held out are unknown. Rerun extract-labeled-templates"
                )
                raise ValueError(msg)
            entries, self._labeled_rows = provenance
            self._train_entries = entries
            self.fitted_entries = tuple(sorted(entries))
            self._label_files = dependency_lookups.get("labels", {})
        return False

    def _adopt(self, bundle: MultiHeadClassifierBundle, *, folds: bool) -> None:
        """Take a loaded bundle, and its folds when *folds* asks for them."""
        current = head_source_digest(bundle["head"])
        if bundle["head_source_digest"] and current != bundle["head_source_digest"]:
            log.warning(
                "[%s] the code of head %r changed since this model was fitted "
                "(%s, now %s). The model applies the head as it is now",
                self.name,
                bundle["head"],
                bundle["head_source_digest"][:12],
                current[:12],
            )
        self._bundle = bundle
        if folds:
            self._fold_of, _ = stored_folds(
                self.name, bundle.get("cv"), "sequence", _TRAINING_FILE
            )

    def memory_need(self, step: StepInput) -> MemoryNeed | UnknownMemoryNeed:
        """The least memory that keeping and standardizing the labeled rows takes.

        The check before the fit counts the targets as well, one byte per behavior,
        and only the label files name the behaviors, so this figure leaves them
        out.
        """
        return labeled_rows_memory_need(
            step,
            columns=self.params.columns,
            target_row_bytes=0,
            per_frame=self._embedding_bytes_per_frame(),
            bound="at_least",
        )

    def save_state(self, run_root: Path) -> None:
        if self._bundle is None:
            return
        run_root.mkdir(parents=True, exist_ok=True)
        if self._cv_table is not None:
            _ = write_parquet_atomic(self._cv_table, run_root / FOLD_TABLE_FILE)
        write_bundle(run_root / _TRAINING_FILE, self._bundle)

    # --- Fitting ---

    def fit(self, inputs: InputStream) -> None:
        if self._train_entries is None:
            msg = (
                f"[{self.name}] model {self.params.model.run_id!r} did not resolve "
                "to a stored model, so there is nothing to apply and the step "
                "does not fit in its place. Check the model reference"
                if self.params.model is not None
                else f"[{self.name}] No templates loaded, so check load_state."
            )
            raise RuntimeError(msg)
        torch = TORCH.load()
        p = self.params
        labels = p.labels
        assert labels is not None, "templates validate with labels"

        behaviors = resolve_behaviors(
            [
                self._label_files[entry]
                for entry in sorted(self._train_entries)
                if entry in self._label_files
            ],
            remap=labels.remap,
            mask=labels.mask,
        )
        category_of = self._entry_categories(inputs)
        categories = train_categories(category_of.values())
        layout = _Outputs(behaviors, categories, p.heads)

        def targets_of(
            label_file: LabelInput, rows: pd.DataFrame
        ) -> npt.NDArray[np.int8]:
            return series_targets(
                label_file,
                rows,
                behaviors=behaviors,
                remap=labels.remap,
                mask=labels.mask,
            )

        per_frame = self._embedding_bytes_per_frame()
        columns, runs, _ = collect_runs(
            inputs,
            name=self.name,
            train_entries=self._train_entries,
            label_files=self._label_files,
            columns=None if p.columns is None else list(p.columns),
            min_run=p.min_run,
            by_block=False,
            targets_of=targets_of,
            output_names=[behavior.name for behavior in behaviors],
            preflight=labeled_rows_preflight(
                self.name,
                self._labeled_rows,
                target_row_bytes=len(behaviors),
                per_frame=per_frame,
            ),
        )
        n_frames = sum(len(run.y) for run in runs)
        check_memory_headroom(
            fit_peak_bytes(runs, len(columns), per_frame=per_frame),
            self.name,
            f"standardizing {n_frames:,} training frames of {len(columns)} columns",
            FIT_MEMORY_ADVICE,
        )

        training: list[list[TrainingRun[np.int8]]] = []
        if p.cv_folds is not None:
            fold_of = deal_folds(
                self.name,
                self._train_entries,
                p.cv_folds,
                p.cv_seed,
                p.cv_group_by,
                p.cv_continuous_groups,
            )
            training = [
                [run for run in runs if fold_of[run.entry] != fold]
                for fold in range(p.cv_folds)
            ]
            self._refuse_unlabeled_folds(training)
            self._fold_of = dict(fold_of)
            self._cv_table = _fold_table(fold_of, runs, category_of, layout)

        total = 1 + len(training)
        models: list[MultiHeadClassifierModel] = []
        with deterministic_torch(device=p.device, n_threads=p.n_threads):
            environment = fit_environment(torch.__version__, p.device)
            for fold, fold_runs in enumerate(training):
                self._before_fit(fold, total, whole="all runs")
                models.append(
                    self._fit_model(
                        fold_runs,
                        columns,
                        layout,
                        category_of,
                        fold,
                        sub_seed(p.random_state, "fold", fold),
                    )
                )
                self._after_fit(fold + 1, total)
            self._before_fit(total - 1, total, whole="all runs")
            models.append(
                self._fit_model(
                    runs, columns, layout, category_of, None, p.random_state
                )
            )
            self._after_fit(total, total)

        bundle: MultiHeadClassifierBundle = {
            "version": self.version,
            "head": p.head,
            "head_config": p.head_options().model_dump(),
            "head_revision": p.head_revision,
            "head_source_digest": head_source_digest(p.head),
            "input_dropout": p.input_dropout,
            "clip": p.clip,
            "columns": columns,
            "behavior_ids": [b.identifier for b in behaviors],
            "behavior_names": [b.name for b in behaviors],
            "behavior_kinds": [b.kind for b in behaviors],
            "categories": list(categories),
            "heads": p.heads,
            "category_embedding": self._embedding_width(),
            "models": models,
            "environment": environment,
        }
        if p.cv_folds is not None:
            bundle["cv"] = cv_record(
                p.cv_folds,
                p.cv_seed,
                self._fold_of,
                [],
                blocks_per_sequence=None,
                gap_frames=0,
            )
        self._bundle = bundle

    def _embedding_width(self) -> int:
        """The columns of the category embedding, 0 for a network without one."""
        p = self.params
        return 0 if p.category == "none" else p.category_embedding

    def _embedding_bytes_per_frame(self) -> int:
        """The bytes of one frame's category index, 0 for a network without one."""
        return np.dtype(np.intp).itemsize if self._embedding_width() else 0

    def _entry_categories(self, inputs: InputStream) -> dict[Entry, str]:
        """The category of each train entry.

        A category read from a column needs the entry's rows, so the inputs are
        streamed once more, and only a train entry's column is read: any other entry
        is refused alone at apply. Any other source reads the entry's name alone.
        """
        assert self._train_entries is not None
        p = self.params
        train = set(self._train_entries)
        if p.category == "column":
            categories: dict[Entry, str] = {}
            for _, df in inputs():
                entry = entry_identity(df)
                if entry in train:
                    categories[entry] = entry_category(
                        df,
                        source=p.category,
                        separator=p.category_separator,
                        column=p.category_column,
                    )
            return categories
        return {
            entry: entry_category(
                pd.DataFrame(
                    {COLUMNS.group_col: [entry[0]], COLUMNS.seq_col: [entry[1]]}
                ),
                source=p.category,
                separator=p.category_separator,
                column=None,
            )
            for entry in self._train_entries
        }

    def _refuse_unlabeled_folds(
        self, training: Sequence[Sequence[TrainingRun[np.int8]]]
    ) -> None:
        """Refuse folds whose training frames hold no labeled frame.

        Raises:
            ValueError: The model of a fold would train on nothing.
        """
        for fold, runs in enumerate(training):
            if not runs:
                msg = (
                    f"[{self.name}] the training frames of fold {fold} hold no "
                    "labeled frame, because every entry with a run of min_run "
                    "frames or more is in that fold. Deal fewer folds with "
                    "cv_folds, or label more entries"
                )
                raise ValueError(msg)

    def _fit_model(
        self,
        runs: list[TrainingRun[np.int8]],
        columns: list[str],
        layout: _Outputs,
        category_of: Mapping[Entry, str],
        fold: int | None,
        seed: int,
    ) -> MultiHeadClassifierModel:
        """Fit one network on *runs*, standardizing by their statistics."""
        p = self.params
        mean, std = run_statistics(runs, len(columns), min_std=MIN_STD)
        frames, targets = stack_runs(runs, mean, std, p.clip)
        lengths = np.array([len(r.y) for r in runs], dtype=np.intp)
        sampler = Sampler.of(lengths, p.crop_length, p.batch_size)
        positives, scored = _count_outputs(runs, layout, category_of)
        self._warn_of_outputs_without_positives(fold, layout, positives, scored)
        weights = output_class_weights(positives, scored, p.class_weight)
        width = self._embedding_width()
        # Several categories come from a category source other than ``none``, whose
        # embedding is at least one column wide, so the frames' categories are kept
        # whenever the targets are placed in blocks.
        frame_categories = (
            np.repeat(
                np.array(
                    [layout.categories.index(category_of[r.entry]) for r in runs],
                    dtype=np.intp,
                ),
                lengths,
            )
            if width
            else None
        )
        seed_torch(seed, device=p.device)
        network = assemble_network(
            p.head,
            p.head_options(),
            input_dropout=p.input_dropout,
            n_features=len(columns),
            n_classes=layout.n_outputs,
            activation="sigmoid",
            n_categories=len(layout.categories) if width else 0,
            category_embedding=width,
        )
        train_network(
            network,
            frames,
            targets,
            sampler,
            masked_bce_loss(weights.astype(np.float32)),
            steps=p.steps,
            learning_rate=p.learning_rate,
            weight_decay=p.weight_decay,
            pct_start=p.pct_start,
            grad_clip=p.grad_clip,
            seed=seed,
            device=p.device,
            check=self._check_cancel,
            categories=frame_categories,
            blocks=(
                OutputBlocks(layout.n_blocks, frame_categories)
                if frame_categories is not None and layout.n_blocks > 1
                else None
            ),
        )
        return {
            "fold": fold,
            "mean": mean.tolist(),
            "std": std.tolist(),
            "weights": network_state(network),
            "scored": (scored > 0).tolist(),
        }

    def _warn_of_outputs_without_positives(
        self,
        fold: int | None,
        layout: _Outputs,
        positives: npt.NDArray[np.int64],
        scored: npt.NDArray[np.int64],
    ) -> None:
        """Warn of each output whose training frames hold a negative and no positive."""
        heads = [
            layout.output_name(int(output))
            for output in np.flatnonzero((positives == 0) & (scored > 0))
        ]
        if heads:
            log.warning(
                "[%s] the training frames of %s hold no positive of the heads %s. "
                "Each trains on its negatives alone",
                self.name,
                "the model of all runs" if fold is None else f"fold {fold}",
                heads,
            )

    def _check_cancel(self) -> None:
        if self.cancel_token is not None:
            self.cancel_token.raise_if_cancelled()

    # --- Applying ---

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        bundle = self._bundle
        if bundle is None:
            msg = (
                f"[{self.name}] Model not fitted and fit() or load_state() has not run."
            )
            raise RuntimeError(msg)
        p = self.params
        columns = bundle["columns"]
        ensure_columns(df, [COLUMNS.frame_col, *columns])
        refuse_repeated_series_rows(df, self.name)
        entry = "/".join(entry_identity(df))
        if CATEGORY_COLUMN in df.columns and p.category_column != CATEGORY_COLUMN:
            msg = (
                f"[{self.name}] entry {entry} already has a column "
                f"{CATEGORY_COLUMN!r}, which this step writes. Rename it, or name "
                "it as category_column"
            )
            raise ValueError(msg)
        category = entry_category(
            df,
            source=p.category,
            separator=p.category_separator,
            column=p.category_column,
        )
        if category not in bundle["categories"]:
            msg = (
                f"[{self.name}] entry {entry} has category {category!r}, and the "
                f"train entries hold {bundle['categories']}. No output was fitted "
                "for it. Add a train entry of that category to the templates run, "
                "or apply a model fitted on it"
            )
            raise ValueError(msg)
        category_index = bundle["categories"].index(category)

        choice = self._scoring_models(df)
        features = df[columns].to_numpy(dtype=np.float64)
        embedded = bundle["category_embedding"] > 0

        def frames_of(index: int) -> npt.NDArray[np.float32]:
            model = bundle["models"][index]
            return standardize(
                features,
                np.asarray(model["mean"], dtype=np.float64),
                np.asarray(model["std"], dtype=np.float64),
                bundle["clip"],
            ).astype(np.float32)

        def predict(
            index: int, stretch_frames: npt.NDArray[np.float32]
        ) -> npt.NDArray[np.float64]:
            return predict_probabilities(
                self._network(index, bundle),
                stretch_frames,
                device=self._resolved_apply_device(),
                activation="sigmoid",
                category=category_index if embedded else None,
            )

        n_outputs = len(bundle["models"][0]["scored"])
        with torch_threads(p.n_threads):
            probs = predict_series(df, choice, n_outputs, frames_of, predict)
        width = len(bundle["behavior_ids"])
        own = (
            slice(category_index * width, (category_index + 1) * width)
            if bundle["heads"] == "per_category"
            else slice(0, width)
        )
        scored = np.asarray([m["scored"] for m in bundle["models"]], dtype=bool)
        chosen = np.where(scored[choice][:, own], probs[:, own], np.nan)
        return _prediction_table(df, chosen, bundle, category)

    def _scoring_models(self, df: pd.DataFrame) -> npt.NDArray[np.intp]:
        """Return the index of the model that scores the entry *df* holds.

        The entry is scored whole, by the model of its fold or the full model.
        """
        assert self._bundle is not None
        full = len(self._bundle["models"]) - 1
        folds = scoring_folds(df, self._fold_of, None, self.name)
        return np.where(folds < 0, full, folds).astype(np.intp)

    def _resolved_apply_device(self) -> Literal["cpu", "cuda"]:
        """Return the device the networks predict on, resolved once per instance."""
        if self._apply_device is None:
            self._apply_device = apply_device_for(
                self.params.apply_device, self.params.device
            )
        return self._apply_device

    def _network(self, index: int, bundle: MultiHeadClassifierBundle) -> nn.Module:
        """Return the network of model *index* in evaluation mode, built once."""
        cached = self._networks.get(index)
        if cached is not None:
            return cached
        width = bundle["category_embedding"]
        network = rebuild_network(
            bundle["head"],
            get_head(bundle["head"]).config.model_validate(bundle["head_config"]),
            input_dropout=bundle["input_dropout"],
            n_features=len(bundle["columns"]),
            n_outputs=len(bundle["models"][index]["scored"]),
            weights=bundle["models"][index]["weights"],
            device=self._resolved_apply_device(),
            activation="sigmoid",
            n_categories=len(bundle["categories"]) if width else 0,
            category_embedding=width,
        )
        self._networks[index] = network
        return network


@dataclass(frozen=True, slots=True)
class _Outputs:
    """What the outputs of the network are: a behavior of each category, or a behavior."""

    behaviors: Sequence[Behavior]
    categories: Sequence[str]
    heads: HeadLayout

    @property
    def n_blocks(self) -> int:
        """The blocks of behaviors the outputs hold: one for each category, or one."""
        return len(self.categories) if self.heads == "per_category" else 1

    @property
    def n_outputs(self) -> int:
        """The width of the network's output."""
        return len(self.behaviors) * self.n_blocks

    def block_of(self, category: str) -> int:
        """The block of outputs that the frames of *category* are targets of."""
        return self.categories.index(category) if self.heads == "per_category" else 0

    def output_name(self, output: int) -> str:
        """The head an output is: ``<category>/<behavior>``, or the behavior alone."""
        behavior = self.behaviors[output % len(self.behaviors)].name
        if self.heads == "shared":
            return behavior
        return f"{self.categories[output // len(self.behaviors)]}/{behavior}"


def _count_outputs(
    runs: Iterable[TrainingRun[np.int8]],
    layout: _Outputs,
    category_of: Mapping[Entry, str],
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """The positive and the scored cells of each output over *runs*."""
    width = len(layout.behaviors)
    positives = np.zeros(layout.n_outputs, dtype=np.int64)
    scored = np.zeros(layout.n_outputs, dtype=np.int64)
    for run in runs:
        first = layout.block_of(category_of[run.entry]) * width
        positives[first : first + width] += (run.y == 1).sum(axis=0)
        scored[first : first + width] += (run.y >= 0).sum(axis=0)
    return positives, scored


def _fold_table(
    fold_of: Mapping[Entry, int],
    runs: Iterable[TrainingRun[np.int8]],
    category_of: Mapping[Entry, str],
    layout: _Outputs,
) -> pd.DataFrame:
    """Return ``cv_folds.parquet``: each train entry's fold, category and frame counts.

    Args:
        fold_of: The fold of each train entry.
        runs: The training runs, whose labeled frames are counted.
        category_of: The category of each train entry.
        layout: The outputs, whose behaviors the counts follow.
    """
    width = len(layout.behaviors)
    labeled: dict[Entry, int] = {}
    positive: dict[Entry, npt.NDArray[np.int64]] = {}
    scored: dict[Entry, npt.NDArray[np.int64]] = {}
    for run in runs:
        labeled[run.entry] = labeled.get(run.entry, 0) + len(run.y)
        positive.setdefault(run.entry, np.zeros(width, dtype=np.int64))
        positive[run.entry] += (run.y == 1).sum(axis=0)
        scored.setdefault(run.entry, np.zeros(width, dtype=np.int64))
        scored[run.entry] += (run.y >= 0).sum(axis=0)
    none = np.zeros(width, dtype=np.int64)
    rows: list[dict[str, object]] = []
    for entry in sorted(fold_of):
        row: dict[str, object] = {
            "group": entry[0],
            "sequence": entry[1],
            "fold": fold_of[entry],
            "category": category_of.get(entry, ""),
            "n_rows": labeled.get(entry, 0),
        }
        for column, behavior in enumerate(layout.behaviors):
            row[f"positive_{behavior.name}"] = int(positive.get(entry, none)[column])
            row[f"scored_{behavior.name}"] = int(scored.get(entry, none)[column])
        rows.append(row)
    return pd.DataFrame(rows)


def _prediction_table(
    df: pd.DataFrame,
    chosen: npt.NDArray[np.float64],
    bundle: MultiHeadClassifierBundle,
    category: str,
) -> pd.DataFrame:
    """Return the output table: identity, ``prob_<behavior>`` per behavior, ``category``.

    On pair rows (``id1`` and ``id2``) each row holds the pair behaviors and has the
    self behaviors NaN, and one self row for each ``(frame, id1)`` holds the mean of
    the self behaviors over that mouse's pair rows. Its ``id2`` and ``perspective`` are
    -1 and its other columns those of the first pair row by ``(id2, perspective)``.
    On other rows each holds the self behaviors and has the pair behaviors NaN.
    """
    result = df[meta_columns(df)].copy()
    columns = [f"prob_{name}" for name in bundle["behavior_names"]]
    for column, name in enumerate(columns):
        result[name] = chosen[:, column]
    result[CATEGORY_COLUMN] = category
    pair_columns = [
        c for c, k in zip(columns, bundle["behavior_kinds"], strict=True) if k != "self"
    ]
    self_columns = [
        c for c, k in zip(columns, bundle["behavior_kinds"], strict=True) if k == "self"
    ]
    if "id1" not in result.columns or "id2" not in result.columns:
        if pair_columns:
            result[pair_columns] = np.nan
        return result
    keys = [COLUMNS.frame_col, "id1"]
    within = [c for c in ("id2", "perspective") if c in result.columns]
    ordered = result.sort_values([*keys, *within], kind="stable")
    if not self_columns:
        return ordered.reset_index(drop=True)
    own = ordered.drop_duplicates(keys, keep="first").drop(columns=self_columns)
    own = own.merge(ordered.groupby(keys)[self_columns].mean().reset_index(), on=keys)
    own[within] = -1
    own[pair_columns] = np.nan
    ordered[self_columns] = np.nan
    return pd.concat([ordered, own], ignore_index=True).sort_values(
        [*keys, *within], kind="stable", ignore_index=True
    )
