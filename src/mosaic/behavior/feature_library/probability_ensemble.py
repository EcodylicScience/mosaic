"""``probability-ensemble``: average or blend the class probabilities of several runs.

The members are classifier runs read through ``inputs`` (``xgboost``,
``lightning-action``, ``sequence-classifier``, or another ensemble). The step
writes the weighted mean of their ``prob_<class>`` columns and the class of its
highest value, with the columns and identity of any classifier.

**Weights.** ``uniform`` averages, as a seed average of one model does. A list
gives one weight per input, in the order of ``inputs``. ``fit`` chooses the
weights that maximize the pooled macro F1 of the blend over the training
entries, from the members' out-of-fold probabilities, on a grid over the simplex
(the first maximum in the grid's order wins, so the result does not depend on
the order entries arrive in). The score that the report gives for those weights
is optimistic by the freedom of the weights, which is one fewer than the number
of members.

**Out-of-fold members.** A member fitted with ``cv_folds`` writes
``cv_folds.parquet`` beside its output, and scores each training entry with a
model that did not see it. This step writes the same fold table when every
member has one and the tables agree on ``group``, ``sequence`` and ``fold``,
because an average of out-of-fold probabilities is still out-of-fold, and a
further ensemble finds the table where it finds a classifier's. It writes none
when no member has one. The count columns of a member's table are not compared:
``xgboost`` counts sampled template rows and ``sequence-classifier`` counts
labeled frames.

A member fitted with ``cv_unit="block"`` writes a table with one row per block, with
the block's ``start`` and ``stop`` frames. Such tables agree only when they also
agree on those bounds, and a table by sequence never agrees with one by block. The
blend writes the table with the bounds, and ``weights="fit"`` pools the labeled rows
by frame: a row is out of fold where its frame falls in a block, whichever fold's
model scored it, and a row in no block is left out of the fit.

``uniform`` and listed weights fit nothing and need no fold table, so members of
which some have one and some do not, or whose folds differ, are averaged all the
same, and the step writes no fold table for them. ``weights="fit"`` refuses
such members, and a member without a fold table, so that an in-sample probability
never chooses a weight.

**Scope.** The fitted weights come from the members' fold entries, so the run
id does not cover the step's scope: the step fits once, and a wider scope applies
the stored weights to the new entries. The first run of ``weights="fit"`` has to
be asked for over a scope that holds the fold entries.

**Thresholds.** ``decision_threshold`` takes a float, a mapping from class to
threshold, or ``{"step": <id>}`` naming a ``tune-threshold`` run, whose
``thresholds.parquet`` then applies. A one-member ensemble over a classifier is the
step that applies a tuned threshold to it, because a classifier cannot name the
tuning of its own run.

**Column names.** An input merge keeps the first input's ``prob_<class>`` and
numbers the same column of input *i* ``prob_<class>__<i>``
(:func:`~mosaic.core.pipeline.loading.merge_naming`). The members must write the
same classes.

**One head.** A ``multi-head-classifier`` writes ``prob_<behavior>`` for each
behavior, which is a binary problem apiece. ``head`` names the behavior to blend:
each member's ``prob_<head>`` is the probability of class 1, ``default_class`` is 0,
and the output holds ``prob_0``, ``prob_1`` and ``predicted_label``, with the
members' ``category`` when every member has one. A row that no weighted member
holds a probability for (NaN) is not a row of the head and is dropped before the
blend and, with ``weights="fit"``, before the labels are read: the pair rows of a
self behavior, the self rows of a pair behavior, and the rows of a category that does
not score it. With ``head_category`` only the rows of that category are kept, and
the thresholds of ``decision_threshold`` must be those tuned on the same ``head`` and
``head_category``. The merge numbers a later member's column only where it collides,
so each member's own columns are read from the footers of its outputs, and an input
with no output that has rows is refused.

A member's ``cv_folds.parquet`` that holds each entry's ``category`` passes it on in
the blend's: every member must write it, and they must agree on each entry.

**Blend by behavior.** With ``blend="behaviors"`` the members are multi-head classifier
runs, or blends of them by behavior, which write the same ``prob_<behavior>`` columns.
Each behavior's column is the weighted mean of the members' columns, with a member of
weight 0 left out. A cell that a counting member leaves NaN stays NaN, since the pair
rows of a self behavior and the self rows of a pair behavior hold none, and the
behaviors are not normalized against each other. The output holds the identity columns,
the ``prob_<behavior>`` columns in the first member's order and the members' ``category``
when every member has one, and no ``predicted_label``. ``head``, ``weights="fit"``, a
``decision_threshold`` and a ``default_class`` each read one head, so they go with
``blend="classes"`` alone. A blend by behavior is what a ``tune-threshold`` or a
head-selected ensemble reads in place of one multi-head run.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Annotated, ClassVar, Final, Literal, NoReturn, Self, final, override

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import Field, model_validator

from mosaic.core.pipeline.behavior_reads import BEHAVIOR_ROOT
from mosaic.core.pipeline.feature_levels import RelatesLevel
from mosaic.core.entry import Entry
from mosaic.core.helpers import UNLABELED
from mosaic.core.params import Declared, Params
from mosaic.core.spaces import TRACK_SPACES, TrackSpace
from mosaic.core.pipeline._utils import atomic_write
from mosaic.core.pipeline.column_contract import (
    META_COLUMNS_KEPT,
    Column,
    Conditional,
    ParamColumn,
    ParamIs,
    Prefix,
    Provides,
    Requirement,
    When,
    kept,
)
from mosaic.core.pipeline.loading import (
    expands_individuals,
    labels_for_rows,
    merge_step,
)
from mosaic.core.pipeline.parquet_reader import read_footer
from mosaic.core.pipeline.types import (
    DependencyLookup,
    GroundTruthLabelsSource,
    InputRequire,
    Inputs,
    InputStream,
    Result,
)
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.writers import write_parquet_atomic
from mosaic.core.strict_model import StrictModel

from .classifier_common import (
    CATEGORY_COLUMN,
    HEAD_CLASSES,
    FOLD_TABLE_FILE,
    PROBABILITY_COLUMN,
    DERIVED_FIT_SCOPE_REMEDY,
    DEFAULT_CLASS_DESCRIPTION,
    FoldLookup,
    ThresholdsArtifact,
    TunedDecisionThreshold,
    assemble_prediction,
    fold_table_categories,
    head_rows,
    member_column_sets,
    pooled_class_scores,
    input_fold_table_path,
    label_controls_in_play,
    probability_classes,
    refuse_behavior_columns,
    refuse_unpredicted_classes,
    read_fold_table,
    refuse_entries_outside_scope,
    refuse_head_selection,
    tuned_threshold,
)
from .helpers import ensure_columns, entry_identity, meta_columns
from .registry import register_feature

__all__ = [
    "MAX_GRID_POINTS",
    "ProbabilityEnsembleFeature",
    "member_probabilities",
    "member_probability_column",
    "simplex_grid",
]

MAX_GRID_POINTS: Final = 20_000
"""The most weight vectors that ``weights="fit"`` searches."""

_NO_PROBABILITIES: Final = (
    "[probability-ensemble] the inputs have no prob_<class> columns. "
    "Its inputs are classifier runs"
)

_NO_BEHAVIOR_COLUMNS: Final = (
    "[probability-ensemble] the inputs have no prob_<behavior> columns. Its inputs "
    "are multi-head classifier runs"
)

_BEHAVIOR_REMEDY: Final = (
    "Set head to the behavior to blend, such as head: {behavior!r}, or set blend "
    "to 'behaviors' to blend every behavior"
)

_BLEND_DESCRIPTION = (
    "classes blends the members' prob_<class> columns into one prediction. "
    "behaviors blends the prob_<behavior> columns of multi-head classifier runs "
    "behavior by behavior, writes no predicted_label, and reads no head, no "
    "default_class, no decision_threshold and no fitted weights."
)

_DEFAULT_CLASS_DESCRIPTION = (
    DEFAULT_CLASS_DESCRIPTION
    + " Required with blend classes, and refused with blend behaviors, which "
    "writes no label."
)

_HEAD_DESCRIPTION = (
    "The behavior of a multi-head classifier to blend, as a binary problem: each "
    "member's prob_<head> column is the probability of class 1, and default_class is "
    "0. Rows that no member holds a probability for are not rows of the head. "
    "Unset, the members' prob_<class> columns are the classes."
)

_HEAD_CATEGORY_DESCRIPTION = (
    "With head, the category whose rows to blend, from the members' category "
    "column. Rows of other categories are dropped, and a decision_threshold that "
    "names a tune-threshold run must have been tuned on the same category."
)

_WEIGHTS_DESCRIPTION = (
    "How the members' probabilities are combined. uniform averages them. A "
    "list gives one non-negative weight per input, in the order of inputs, "
    "and the weights are scaled to sum to 1. fit chooses the weights that "
    "maximize the pooled macro F1 of the blend over the training entries of "
    "the members' cross-validation folds, which needs labels and members fitted "
    "with cv_folds."
)

_LABELS_DESCRIPTION = (
    "The ground-truth labels that fit scores the blend against. Only with weights fit."
)

_SCORE_CLASSES_DESCRIPTION = (
    "The classes that the macro F1 of fit averages over, such as every "
    "behavior but other. Unset, every class that a labeled frame has. Only with "
    "weights fit."
)

_GRID_STEP_DESCRIPTION = (
    "The spacing of the weights that fit tries. It must divide 1, and the "
    "search refuses a grid of more than 20,000 weight vectors, which a "
    "coarser step or fewer members avoids. Only with weights fit."
)


@dataclass(frozen=True)
class _MemberColumns:
    """The merged names of the columns that a head or a behavior blend reads.

    Attributes:
        probability: For each behavior read, the name of its ``prob_<behavior>``
            in each input, in input order. A head reads one behavior, and a blend
            by behavior reads every behavior its inputs write.
        category: The name of ``category`` of each input, ``None`` when no input
            writes one.
    """

    probability: dict[str, tuple[str, ...]]
    category: tuple[str, ...] | None


def _merged_names(
    sets: Sequence[frozenset[str]], *, expands: bool
) -> list[dict[str, str]]:
    """Return the name that each input's columns have in the merged input.

    Replays the merge's naming from the inputs' column sets, in input order, as the
    merge applies it: a payload column that an earlier input has is numbered
    ``<column>__<position>``, and a column that is dropped has no name.
    """
    names = [{column: column for column in sets[0]}]
    merged = sets[0]
    for position, columns in enumerate(sets[1:], start=1):
        naming = merge_step(
            merged, columns, position, cross_join=False, expands_individuals=expands
        ).naming
        names.append(
            {
                column: naming.renamed.get(column, column)
                for column in columns
                if column not in naming.dropped
            }
        )
        merged = naming.columns
    return names


def _joined_category(
    df: pd.DataFrame, columns: _MemberColumns
) -> npt.NDArray[np.object_]:
    """Return the one ``category`` of each row of the merged input.

    Raises:
        ValueError: Two inputs name different categories for one row.
    """
    assert columns.category is not None, "the inputs write a category"
    joined = df[columns.category[0]]
    for position, name in enumerate(columns.category[1:], start=1):
        other = df[name]
        differs = (joined.notna() & other.notna() & (joined != other)).to_numpy()
        if differs.any():
            row = int(np.flatnonzero(differs)[0])
            msg = (
                f"[probability-ensemble] input {position} names the category "
                f"{other.iloc[row]!r} for row {row}, where input 0 names "
                f"{joined.iloc[row]!r}. A row has one category. Read members that "
                "agree on it"
            )
            raise ValueError(msg)
        joined = joined.combine_first(other)
    return joined.to_numpy(dtype=object)


def _refuse_without_classes(columns: Iterable[object]) -> NoReturn:
    """Refuse a merged input that has no ``prob_<class>`` column."""
    refuse_behavior_columns(
        columns,
        feature="probability-ensemble",
        empty=_NO_PROBABILITIES,
        remedy=_BEHAVIOR_REMEDY,
    )


def _inputs_phrase(positions: Sequence[int]) -> str:
    """Name inputs by position: ``input 1`` or ``inputs 0, 2``."""
    label = "input" if len(positions) == 1 else "inputs"
    return f"{label} {', '.join(str(position) for position in positions)}"


class _EnsembleState(StrictModel):
    """What a run keeps of its fit: the weights its inputs are combined by."""

    weights: list[float]


def member_probability_column(label: int, position: int) -> str:
    """Return the column that input *position* contributes for class *label*.

    The first input keeps ``prob_<class>``, and a later one is numbered by the
    merge of the step's inputs.
    """
    return f"prob_{label}" if position == 0 else f"prob_{label}__{position}"


def member_probabilities(
    df: pd.DataFrame, classes: Sequence[int], members: int
) -> npt.NDArray[np.float64]:
    """Return the probabilities of every member, one row per row of *df*.

    Args:
        df: The merged inputs of the step.
        classes: The classes, in column order.
        members: The number of inputs.

    Returns:
        An array of shape ``(rows, members, classes)``.

    Raises:
        ValueError: A member lacks the probability column of a class.
    """
    names = [
        [member_probability_column(label, position) for label in classes]
        for position in range(members)
    ]
    missing = [
        f"member {position} ({name})"
        for position, row in enumerate(names)
        for name in row
        if name not in df.columns
    ]
    if missing:
        msg = (
            "[probability-ensemble] the members do not write the same classes: "
            f"no column for {', '.join(missing[:5])}"
        )
        raise ValueError(msg)
    return np.stack([df[row].to_numpy(dtype=np.float64) for row in names], axis=1)


def simplex_grid(members: int, parts: int) -> Iterator[tuple[int, ...]]:
    """Yield every way to split *parts* units among *members* non-negative integers.

    The order is lexicographic, ``(0, ..., 0, parts)`` first, so a tie between
    two weight vectors is broken the same way on every machine.
    """
    if members == 1:
        yield (parts,)
        return
    for first in range(parts + 1):
        for rest in simplex_grid(members - 1, parts - first):
            yield (first, *rest)


def _pooled_macro_f1(
    truth: npt.NDArray[np.intp],
    predicted: npt.NDArray[np.intp],
    labels: Sequence[int],
    average_over: Sequence[int] | None,
) -> float:
    """Score predictions by the pooled counts, with the formula of ``evaluate-labels``."""
    return pooled_class_scores(truth, predicted, labels, average_over)["macro_f1"]


@final
@register_feature
class ProbabilityEnsembleFeature:
    """Average or blend the class probabilities of several classifier runs.

    Reads two or more runs that write ``prob_<class>`` columns and writes their
    weighted mean as a classifier would: ``prob_<class>`` and
    ``predicted_label``. The weights are uniform, listed, or fitted on the
    members' out-of-fold probabilities against labels. When every member writes
    the same ``cv_folds.parquet`` this step writes it too, so the blend is
    out-of-fold wherever its members are.

    Field documentation is on
    :class:`~mosaic.behavior.feature_library.probability_ensemble.ProbabilityEnsembleFeature.Params`.
    """

    category = "global"
    costly_fit = False  # a fit scores a grid of weights and reads no model
    name = "probability-ensemble"
    # 0.2: the run id no longer covers the step's scope. The members' fold table
    # names the entries the weights are chosen on, so a wider scope applies the
    # weights it has. Fixed weights no longer check the members' fold tables.
    version = "0.2"
    parallelizable = True
    # ``weights="fit"`` streams its inputs but scores only the entries of the
    # members' ``cv_folds.parquet``, and skips the others before touching state.
    scope_dependent = False
    fit_set_pinned_by: ClassVar[str] = "inputs"
    # Every other mode fits nothing, and ``__init__`` clears this for them.
    fits = True  # learns its weights in fit mode
    relates: RelatesLevel = "none"
    accepts_overlap = False  # computes within a row
    temporal_reach = 0  # blends the members' probabilities of one row
    consumed_roots: tuple[str, ...] = (BEHAVIOR_ROOT,)
    emits: EmitsLevel = "as-input"
    follows_ids: bool = True
    track_spaces: ClassVar[frozenset[TrackSpace]] = frozenset(TRACK_SPACES)
    requires: ClassVar[tuple[Requirement, ...]] = (
        Prefix("prob_"),
        ParamColumn("head", prefix="prob_"),
        When(Column(CATEGORY_COLUMN), (ParamIs("head_category"),)),
    )
    provides: ClassVar[Provides] = Provides(
        adds=(Prefix("prob_"),),
        conditional=(
            Conditional(
                Column("predicted_label"), when_param="blend", when_equals="classes"
            ),
            *META_COLUMNS_KEPT,
            *kept(CATEGORY_COLUMN),
        ),
    )

    class Inputs(Inputs[Result]):
        _require: ClassVar[InputRequire] = "nonempty"

    class Params(Params):
        weights: Annotated[
            list[float] | Literal["uniform", "fit"],
            Declared(_WEIGHTS_DESCRIPTION, descriptive_name="Weights of the inputs"),
        ] = "uniform"
        labels: Annotated[
            GroundTruthLabelsSource | None,
            Declared(_LABELS_DESCRIPTION, descriptive_name="Labels to use"),
        ] = None
        score_classes: Annotated[
            list[int] | None,
            Declared(
                _SCORE_CLASSES_DESCRIPTION,
                descriptive_name="Classes averaged in macro F1",
            ),
        ] = None
        grid_step: Annotated[
            float,
            Field(gt=0.0, le=0.5),
            Declared(_GRID_STEP_DESCRIPTION, descriptive_name="Weight search step"),
        ] = 0.05
        decision_threshold: TunedDecisionThreshold = None
        head: Annotated[
            str | None,
            Declared(
                _HEAD_DESCRIPTION, descriptive_name="Multi-head classifier behavior"
            ),
        ] = None
        head_category: Annotated[
            str | None,
            Declared(
                _HEAD_CATEGORY_DESCRIPTION, descriptive_name="Entry category to use"
            ),
        ] = None
        blend: Annotated[
            Literal["classes", "behaviors"],
            Declared(_BLEND_DESCRIPTION, descriptive_name="Probabilities to blend"),
        ] = "classes"
        default_class: Annotated[
            int | None,
            Declared(_DEFAULT_CLASS_DESCRIPTION, descriptive_name="Fallback class"),
        ] = None

        @override
        def identity_dump(self) -> dict[str, object]:
            """The hashed params, less the settings that are unset or at a default.

            A run that selects no head, blends classes and names its default class
            has the identity it had before the head selectors and the blend existed.
            """
            return self.drop_at_default(
                super().identity_dump(),
                ("head", "head_category", "blend", "default_class"),
            )

        @model_validator(mode="after")
        def _the_blend_decides_what_is_read(self) -> Self:
            """Require default_class for classes; refuse head settings for behaviors."""
            if self.blend == "classes":
                if self.default_class is None:
                    msg = (
                        "default_class is required with blend 'classes': it is the "
                        "class of a row that no class claims. Set default_class, or "
                        "set blend to 'behaviors', which writes no label"
                    )
                    raise ValueError(msg)
                return self
            refused = {
                "head": self.head,
                "weights": self.weights if self.weights == "fit" else None,
                "decision_threshold": self.decision_threshold,
                "default_class": self.default_class,
            }
            for field, value in refused.items():
                if value is not None:
                    msg = (
                        f"{field} {value!r} cannot go with "
                        "blend 'behaviors': it reads one head, which head selects "
                        "under blend 'classes'. Remove it, or set blend to "
                        "'classes'"
                    )
                    raise ValueError(msg)
            return self

        @model_validator(mode="after")
        def _a_head_is_a_binary_problem(self) -> Self:
            """Refuse a head category without a head, and a head with a default class."""
            refuse_head_selection(
                self.head,
                self.head_category,
                self.default_class,
                feature="probability-ensemble",
            )
            return self

        @model_validator(mode="after")
        def _only_a_fit_takes_its_settings(self) -> Self:
            """Name the settings of a fit, and of no other mode."""
            if isinstance(self.weights, list):
                if not self.weights:
                    msg = "weights lists no weight"
                    raise ValueError(msg)
                if not all(math.isfinite(w) and w >= 0.0 for w in self.weights):
                    msg = "weights must be finite and not negative"
                    raise ValueError(msg)
                if sum(self.weights) <= 0.0:
                    msg = "weights must not all be 0"
                    raise ValueError(msg)
            if self.weights == "fit":
                if self.labels is None:
                    msg = (
                        "labels is required with weights fit: the weights are "
                        "chosen against them"
                    )
                    raise ValueError(msg)
                return self
            fit_only = [
                name
                for name in ("labels", "score_classes", "grid_step")
                if name in self.model_fields_set and getattr(self, name) is not None
            ]
            if fit_only:
                msg = f"{', '.join(fit_only)} only apply with weights fit"
                raise ValueError(msg)
            return self

    def __init__(
        self,
        inputs: ProbabilityEnsembleFeature.Inputs,
        params: dict[str, object] | None = None,
    ) -> None:
        self.inputs = inputs
        self.params = self.Params.from_overrides(params)
        self.fits = self.params.weights == "fit"
        self._members = len(inputs.root)
        if (
            isinstance(self.params.weights, list)
            and len(self.params.weights) != self._members
        ):
            msg = (
                f"[{self.name}] weights lists {len(self.params.weights)} "
                f"weight{'' if len(self.params.weights) == 1 else 's'} and the "
                f"step has {self._members} input{'' if self._members == 1 else 's'}"
            )
            raise ValueError(msg)

        self._weights: npt.NDArray[np.float64] | None = None
        # A threshold that names a ``tune-threshold`` run is read in load_state.
        self._threshold: float | Mapping[int, float] | None = (
            None
            if isinstance(self.params.decision_threshold, ThresholdsArtifact)
            else self.params.decision_threshold
        )
        self._report: dict[str, object] | None = None
        self._cv_table: pd.DataFrame | None = None
        self._label_files: DependencyLookup = {}
        self._controls_in_play: bool = False
        self._member_columns: _MemberColumns | None = None

    def _class_default(self) -> int:
        """Return ``default_class``, which a blend of classes always has."""
        default_class = self.params.default_class
        assert default_class is not None, "a blend of classes validates default_class"
        return default_class

    # --- Feature protocol ---

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        self._weights = None
        self._report = None
        self._label_files = {}
        self._controls_in_play = False
        self.fitted_entries: tuple[Entry, ...] | None = None
        if self.params.blend == "classes":
            self._threshold = tuned_threshold(
                self.name,
                self.params.decision_threshold,
                artifact_paths,
                self._class_default(),
                self.inputs,
                self.params.head,
                self.params.head_category,
            )
        self._member_columns = self._read_member_columns(dependency_lookups)
        self._cv_table = self._members_fold_table(dependency_lookups)

        cached = run_root / "ensemble.json"
        if cached.exists():
            stored = _EnsembleState.model_validate_json(cached.read_text())
            self._weights = np.asarray(stored.weights, dtype=np.float64)
            return True
        self._label_files = dependency_lookups.get("labels", {})
        if self.params.weights == "fit":
            self._controls_in_play = label_controls_in_play(
                self.params.labels, dependency_lookups
            )
            if self._cv_table is not None:
                self.fitted_entries = tuple(
                    sorted(FoldLookup.from_table(self._cv_table).entries)
                )
        return False

    def fit(self, inputs: InputStream) -> None:
        weights = self.params.weights
        if weights == "uniform":
            chosen = np.ones(self._members)
            self._report = {"weights": "uniform"}
        elif isinstance(weights, list):
            chosen = np.asarray(weights, dtype=np.float64)
            self._report = {"weights": "listed"}
        else:
            chosen, self._report = self._fit_weights(inputs)
        self._weights = chosen / chosen.sum()
        self._report["weights_used"] = [float(w) for w in self._weights]

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        if self._weights is None:
            msg = f"[{self.name}] no weights -- call fit() or load_state() first"
            raise RuntimeError(msg)
        if (
            isinstance(self.params.decision_threshold, ThresholdsArtifact)
            and self._threshold is None
        ):
            msg = f"[{self.name}] no thresholds -- call load_state() first"
            raise RuntimeError(msg)
        ensure_columns(df, ["frame"])
        active = self._weights > 0.0
        if self.params.blend == "behaviors":
            return self._apply_behaviors(df, active)
        if self.params.head is not None:
            return self._apply_head(df, active)
        classes = probability_classes(df.columns)
        if not classes:
            _refuse_without_classes(df.columns)
        probs = member_probabilities(df, classes, self._members)
        # A member with no weight does not decide a row, whatever it holds.
        blended = np.einsum("m,nmc->nc", self._weights[active], probs[:, active, :])
        return assemble_prediction(
            df,
            blended,
            classes,
            self._threshold,
            self._class_default(),
        )

    def save_state(self, run_root: Path) -> None:
        if self._weights is None or self._report is None:
            return
        run_root.mkdir(parents=True, exist_ok=True)
        if self._cv_table is not None:
            _ = write_parquet_atomic(self._cv_table, run_root / FOLD_TABLE_FILE)
        report = json.dumps(self._report, indent=2)
        atomic_write(
            run_root / "ensemble_report.json",
            lambda temporary: temporary.write_text(report),
        )
        # The state goes last: its presence is what makes the run a cache.
        state = _EnsembleState(weights=[float(w) for w in self._weights])
        atomic_write(
            run_root / "ensemble.json",
            lambda temporary: temporary.write_text(state.model_dump_json()),
        )

    # --- One head ---

    def _read_member_columns(
        self, dependency_lookups: dict[str, DependencyLookup]
    ) -> _MemberColumns | None:
        """Name the columns a head or a blend by behavior reads from each member.

        Each member's own column set comes from its outputs' footers, and the merge's
        naming is replayed over them. A blend of classes without a head reads none.

        Raises:
            ValueError: A member has no output with rows, lacks ``prob_<head>``,
                writes other behaviors than the first member or an integer-class
                column under ``blend="behaviors"``, or some members write
                ``category`` and some do not.
        """
        head = self.params.head
        by_behavior = self.params.blend == "behaviors"
        if head is None and not by_behavior:
            return None
        sets = member_column_sets(
            [
                dependency_lookups.get(f"_input_{position}", {})
                for position in range(self._members)
            ],
            feature=self.name,
        )
        wanted = (
            "the behaviors of blend 'behaviors'"
            if head is None
            else f"the column 'prob_{head}' of head {head!r}"
        )
        for position, columns in enumerate(sets):
            if not columns:
                msg = (
                    f"[{self.name}] input {position} has no output with rows, so "
                    f"{wanted} cannot be read from it. Run that input first, or "
                    "read a run that has rows"
                )
                raise ValueError(msg)
        if head is None:
            behaviors = self._behaviors_of(sets)
        else:
            behaviors = {head: head}
            self._refuse_missing_head(sets, head)
        carrying = [
            position for position, cols in enumerate(sets) if CATEGORY_COLUMN in cols
        ]
        if 0 < len(carrying) < len(sets):
            lacking = [p for p in range(len(sets)) if p not in carrying]
            msg = (
                f"[{self.name}] the column {CATEGORY_COLUMN!r} is written by "
                f"{_inputs_phrase(carrying)} and not by {_inputs_phrase(lacking)}. "
                "Read inputs of which all or none write it"
            )
            raise ValueError(msg)
        names = _merged_names(sets, expands=expands_individuals(self))
        return _MemberColumns(
            probability={
                behavior: tuple(name[f"prob_{behavior}"] for name in names)
                for behavior in behaviors
            },
            category=tuple(name[CATEGORY_COLUMN] for name in names)
            if carrying
            else None,
        )

    def _refuse_missing_head(self, sets: Sequence[frozenset[str]], head: str) -> None:
        """Refuse a member that has no ``prob_<head>`` column, naming its columns.

        Raises:
            ValueError: A member lacks the column of the head.
        """
        column = f"prob_{head}"
        for position, columns in enumerate(sets):
            if column not in columns:
                have = sorted(name for name in columns if name.startswith("prob_"))
                msg = (
                    f"[{self.name}] input {position} has no column {column!r} for "
                    f"head {head!r}, and holds the prob_ columns {have}. Set head "
                    "to a behavior that every input writes"
                )
                raise ValueError(msg)

    def _behaviors_of(self, sets: Sequence[frozenset[str]]) -> dict[str, str]:
        """Return the behaviors that every member writes, keyed by themselves.

        Raises:
            ValueError: A member writes an integer-class column or no behavior
                column, or other behaviors than the first member.
        """
        written: list[frozenset[str]] = []
        for position, columns in enumerate(sets):
            probabilities = sorted(name for name in columns if name.startswith("prob_"))
            classes = [name for name in probabilities if PROBABILITY_COLUMN.match(name)]
            if classes:
                msg = (
                    f"[{self.name}] input {position} writes the integer-class column "
                    f"{classes[0]!r}, and blend 'behaviors' blends the behavior "
                    "columns of multi-head runs. Read multi-head runs, or set blend "
                    "to 'classes' to blend classes"
                )
                raise ValueError(msg)
            if not probabilities:
                msg = (
                    f"[{self.name}] input {position} writes no prob_<behavior> "
                    "column, and blend 'behaviors' blends them. Read multi-head runs"
                )
                raise ValueError(msg)
            written.append(
                frozenset(name.removeprefix("prob_") for name in probabilities)
            )
        for position, behaviors in enumerate(written[1:], start=1):
            if behaviors != written[0]:
                msg = (
                    f"[{self.name}] input {position} writes the behaviors "
                    f"{sorted(behaviors)}, and input 0 writes {sorted(written[0])}: "
                    f"input {position} lacks {sorted(written[0] - behaviors)} and "
                    f"adds {sorted(behaviors - written[0])}. Blend runs that write "
                    "the same behaviors"
                )
                raise ValueError(msg)
        return {behavior: behavior for behavior in sorted(written[0])}

    def _require_columns(self, df: pd.DataFrame, columns: _MemberColumns) -> None:
        """Check that the merged input holds every column that *columns* names.

        Raises:
            ValueError: A named column is missing.
        """
        named = [*columns.probability.values()]
        if columns.category is not None:
            named.append(columns.category)
        for names in named:
            for position, name in enumerate(names):
                if name not in df.columns:
                    msg = (
                        f"[{self.name}] the merged input has no column {name!r} for "
                        f"input {position}. Its outputs for this entry do not hold "
                        "the columns that its other outputs do"
                    )
                    raise ValueError(msg)

    def _head_rows(
        self, df: pd.DataFrame, columns: _MemberColumns, active: npt.NDArray[np.bool_]
    ) -> tuple[pd.DataFrame, npt.NDArray[np.float64], npt.NDArray[np.object_] | None]:
        """Narrow the merged input to the rows of the head.

        A row is one of the head when a member that counts holds a probability for
        it and, under ``head_category``, it is of that category.

        Args:
            df: The merged input of one entry.
            columns: The members' column names.
            active: Which members count: those with weight, or every member while
                the weights are chosen.

        Returns:
            The rows of the head, each member's ``prob_<head>`` on them (rows by
            members), and their category, ``None`` when the members write none.

        Raises:
            ValueError: A merged column is missing, or members name different
                categories for one row.
        """
        head = self.params.head
        assert head is not None, "a head reads rows of the head"
        self._require_columns(df, columns)
        probabilities = np.column_stack(
            [df[name].to_numpy(dtype=np.float64) for name in columns.probability[head]]
        )
        category = None if columns.category is None else _joined_category(df, columns)
        held = np.where(np.isnan(probabilities[:, active]).all(axis=1), np.nan, 0.0)
        view = pd.DataFrame({f"prob_{head}": held})
        if category is not None:
            view[CATEGORY_COLUMN] = category
        rows = head_rows(
            view, head, CATEGORY_COLUMN, self.params.head_category, feature=self.name
        )
        keep = rows.index.to_numpy()
        return (
            df.iloc[keep],
            probabilities[keep],
            None if category is None else category[keep],
        )

    def _apply_head(
        self, df: pd.DataFrame, active: npt.NDArray[np.bool_]
    ) -> pd.DataFrame:
        """Blend the probability of the head over the members, on the rows of the head."""
        assert self._weights is not None, "apply checked the weights"
        if self._member_columns is None:
            msg = f"[{self.name}] no member columns -- call load_state() first"
            raise RuntimeError(msg)
        rows, probabilities, category = self._head_rows(
            df, self._member_columns, active
        )
        blended = np.einsum("m,nm->n", self._weights[active], probabilities[:, active])
        result = assemble_prediction(
            rows,
            np.column_stack([1.0 - blended, blended]),
            list(HEAD_CLASSES),
            self._threshold,
            self._class_default(),
        )
        if category is not None:
            result[CATEGORY_COLUMN] = category
        return result

    def _apply_behaviors(
        self, df: pd.DataFrame, active: npt.NDArray[np.bool_]
    ) -> pd.DataFrame:
        """Blend each behavior's probability over the members, row by row.

        A cell that a member that counts leaves NaN is NaN in the blend, and the
        behaviors are not normalized against each other.
        """
        assert self._weights is not None, "apply checked the weights"
        columns = self._member_columns
        if columns is None:
            msg = f"[{self.name}] no member columns -- call load_state() first"
            raise RuntimeError(msg)
        self._require_columns(df, columns)
        result = df[meta_columns(df)].copy()
        first_names = {
            names[0]: behavior for behavior, names in columns.probability.items()
        }
        for column in df.columns:
            behavior = first_names.get(str(column))
            if behavior is None:
                continue
            probabilities = np.column_stack(
                [
                    df[name].to_numpy(dtype=np.float64)
                    for name in columns.probability[behavior]
                ]
            )
            result[f"prob_{behavior}"] = np.einsum(
                "m,nm->n", self._weights[active], probabilities[:, active]
            )
        if columns.category is not None:
            result[CATEGORY_COLUMN] = _joined_category(df, columns)
        return result

    # --- Folds ---

    def _members_fold_table(
        self, dependency_lookups: dict[str, DependencyLookup]
    ) -> pd.DataFrame | None:
        """Return the fold table that every member shares, ``None`` when none has one.

        Only ``weights="fit"`` needs the table, so only it is refused members that
        cannot give one. Fixed weights fit nothing: members of which some have a
        table and some do not, or whose folds differ, give ``None`` and no table is
        written for the blend, because it is not out of fold wherever they differ.

        A table that every member's ``cv_folds.parquet`` agrees on is written with
        the entries' ``category`` where every member's file has the column.

        Raises:
            ValueError: ``weights="fit"`` and an input resolved no output, some
                members have a table and some do not, the tables disagree on
                the fold of an entry, or some tables have a ``category`` and some
                do not or they disagree on the category of an entry.
        """
        fitting = self.params.weights == "fit"
        tables: list[pd.DataFrame | None] = []
        paths: list[Path] = []
        unresolved: list[str] = []
        for position in range(self._members):
            lookup = dependency_lookups.get(f"_input_{position}", {})
            if not lookup:
                unresolved.append(str(position))
                tables.append(None)
                continue
            path = input_fold_table_path(lookup)
            tables.append(None if path is None else read_fold_table(path))
            if path is not None:
                paths.append(path)
        if unresolved and fitting:
            msg = (
                f"[{self.name}] inputs {', '.join(unresolved)} resolved no output "
                "entry, so their cv_folds.parquet cannot be read. Run the members "
                "first"
            )
            raise ValueError(msg)
        present = [table for table in tables if table is not None]
        if not present:
            return None
        without = [str(i) for i, table in enumerate(tables) if table is None]
        if without:
            if not fitting:
                return None
            msg = (
                f"[{self.name}] inputs {', '.join(without)} write no cv_folds.parquet "
                "and the others do. Average runs that were all fitted with cv_folds, "
                "or none of them"
            )
            raise ValueError(msg)
        first = present[0]
        for position, table in enumerate(present[1:], start=1):
            if not table.equals(first):
                if not fitting:
                    return None
                msg = (
                    f"[{self.name}] input {position} deals its cross-validation "
                    "folds differently from input 0, so no entry is out of fold "
                    "for all members. Fit the members with one templates run and "
                    "one cv_seed"
                )
                raise ValueError(msg)
        return self._with_categories(first, paths)

    def _with_categories(
        self, table: pd.DataFrame, paths: Sequence[Path]
    ) -> pd.DataFrame:
        """Return the shared fold table with the category each member's table gives.

        Raises:
            ValueError: Some members' tables have a ``category`` and some do not, or
                they disagree on the category of an entry.
        """
        holding = [
            position
            for position, path in enumerate(paths)
            if CATEGORY_COLUMN in (column.name for column in read_footer(path).columns)
        ]
        if not holding:
            return table
        if len(holding) < len(paths):
            lacking = [p for p in range(len(paths)) if p not in holding]
            msg = (
                f"[{self.name}] the {FOLD_TABLE_FILE} of {_inputs_phrase(lacking)} "
                f"has no {CATEGORY_COLUMN!r} column, and the others have one. Fit the "
                "members with one multi-head classifier, or none of them"
            )
            raise ValueError(msg)
        first = fold_table_categories(paths[0])
        for position, path in enumerate(paths[1:], start=1):
            other = fold_table_categories(path)
            for entry in sorted(first):
                if other[entry] != first[entry]:
                    msg = (
                        f"[{self.name}] input {position} gives the entry "
                        f"{entry[0]}/{entry[1]} the category {other[entry]!r} in "
                        f"its {FOLD_TABLE_FILE}, and input 0 gives {first[entry]!r}. "
                        "An entry has one category. Fit the members with one "
                        "category source"
                    )
                    raise ValueError(msg)
        return table.assign(
            **{
                CATEGORY_COLUMN: [
                    first[(str(group), str(sequence))]
                    for group, sequence in zip(
                        table["group"], table["sequence"], strict=True
                    )
                ]
            }
        )

    # --- Fitting the weights ---

    def _fit_weights(
        self, inputs: InputStream
    ) -> tuple[npt.NDArray[np.float64], dict[str, object]]:
        """Choose the weights that maximize the pooled macro F1 over the fold entries."""
        parts = round(1.0 / self.params.grid_step)
        if abs(parts * self.params.grid_step - 1.0) > 1e-9:
            msg = f"[{self.name}] grid_step {self.params.grid_step} does not divide 1"
            raise ValueError(msg)
        points = math.comb(parts + self._members - 1, self._members - 1)
        if points > MAX_GRID_POINTS:
            msg = (
                f"[{self.name}] a grid of step {self.params.grid_step} over "
                f"{self._members} members has {points:,} weight vectors, over the "
                f"limit of {MAX_GRID_POINTS:,}. Raise grid_step, or average the "
                "runs of one model first and blend the averages"
            )
            raise ValueError(msg)

        if self._cv_table is None:
            msg = (
                f"[{self.name}] weights fit chooses the weights on out-of-fold "
                "probabilities, and no input writes cv_folds.parquet. Fit the "
                "members with cv_folds"
            )
            raise ValueError(msg)
        source = self.params.labels
        assert source is not None, "weights fit validates with labels"
        folds = FoldLookup.from_table(self._cv_table)
        fit_entries = folds.entries
        seen: set[tuple[str, str]] = set()
        head = self.params.head
        classes: list[int] | None = None if head is None else list(HEAD_CLASSES)
        probability_blocks: list[npt.NDArray[np.float64]] = []
        truth_blocks: list[npt.NDArray[np.int64]] = []
        for _, df in inputs():
            entry = entry_identity(df)
            if entry not in fit_entries:
                continue
            seen.add(entry)
            label_file = self._label_files.get(entry)
            if label_file is None:
                continue
            ensure_columns(df, ["frame"])
            if head is None:
                if classes is None:
                    classes = probability_classes(df.columns)
                    if not classes:
                        _refuse_without_classes(df.columns)
                probs = member_probabilities(df, classes, self._members)
            else:
                assert self._member_columns is not None, "load_state read the columns"
                df, member_head, _ = self._head_rows(
                    df, self._member_columns, np.ones(self._members, dtype=np.bool_)
                )
                probs = np.stack([1.0 - member_head, member_head], axis=2)
            labels = labels_for_rows(label_file, df, source)
            keep = (
                (labels != UNLABELED)
                & ~np.isnan(probs).any(axis=(1, 2))
                & (folds.folds(entry, df["frame"].to_numpy()) >= 0)
            )
            probability_blocks.append(probs[keep])
            truth_blocks.append(labels[keep])

        refuse_entries_outside_scope(
            self.name,
            "entries of the members' folds",
            fit_entries,
            self._label_files,
            seen,
            consequence=(
                "The weights would be chosen on fewer entries than the members "
                "were fitted on."
            ),
            remedy=DERIVED_FIT_SCOPE_REMEDY,
        )
        if classes is None or not probability_blocks:
            msg = (
                f"[{self.name}] no labeled frame of the members' fold entries "
                "reached the fit"
            )
            raise ValueError(msg)

        probabilities = np.concatenate(probability_blocks)
        truth = np.concatenate(truth_blocks)
        if truth.size == 0:
            msg = (
                f"[{self.name}] the labels cover no frame of the members' fold entries"
            )
            raise ValueError(msg)
        present = {int(v) for v in np.unique(truth)}
        if self._controls_in_play:
            refuse_unpredicted_classes(self.name, present, classes)
        labels_all = sorted(set(classes) | present)
        position_of = {label: index for index, label in enumerate(labels_all)}
        truth_index = np.array([position_of[int(v)] for v in truth], dtype=np.intp)
        class_index = np.array([position_of[label] for label in classes], dtype=np.intp)
        stacked = np.ascontiguousarray(probabilities.transpose(1, 0, 2))
        average_over = self.params.score_classes

        def score(weights: npt.NDArray[np.float64]) -> float:
            blended = np.tensordot(weights, stacked, axes=([0], [0]))
            predicted = class_index[np.argmax(blended, axis=1)]
            return _pooled_macro_f1(truth_index, predicted, labels_all, average_over)

        best_score = -1.0
        best = np.full(self._members, 1.0 / self._members)
        for units in simplex_grid(self._members, parts):
            weights = np.asarray(units, dtype=np.float64) / parts
            value = score(weights)
            if value > best_score:
                best_score, best = value, weights
        singles = [score(np.eye(self._members)[i]) for i in range(self._members)]
        report: dict[str, object] = {
            "weights": "fit",
            "objective": best_score,
            "member_objectives": singles,
            "uniform_objective": score(np.full(self._members, 1.0 / self._members)),
            "score_classes": None if average_over is None else list(average_over),
            "grid_step": self.params.grid_step,
            "grid_points": points,
            "n_entries": len(seen),
            "n_frames": int(truth.size),
        }
        return best, report
