"""``evaluate-labels``: score a run's predictions against ground-truth labels.

The step a supervised chain ends with. Under a step scope naming the test
groups, it scores a classifier fitted on the training groups, in the same
request that fitted it. Its report is ``metrics.json``, an
:class:`~mosaic.core.evaluation.EvaluationReport` over every entry it scored,
beside ``confusion.parquet``; each output row is one entry's own score, and its
true positives, false positives and false negatives per class
(``tp_<class>``, ``fp_<class>`` and ``fn_<class>``). Those counts add across
entries, so the score of any set of entries, and a bootstrap over them, follow
from the output (:func:`~mosaic.core.evaluation.pool_entry_counts` and
:func:`~mosaic.core.evaluation.bootstrap_sequences`).

**Which rows are scored.** Each row is labeled by its own frame and individuals
(:func:`~mosaic.core.pipeline.loading.labels_for_rows`), so a pair row takes the
label of its own direction, and a row no label covers is unlabeled and dropped,
never class 0. A pair output holds each pair twice per frame, and
``perspective`` says which rows to score (:data:`~mosaic.core.evaluation.Perspective`).

**Labeled rows with no prediction.** An upstream feature drops rows, such as the
frames of a pair where one animal is untracked, and a model that is scored only on
the rows it predicts is rewarded for dropping the hard ones. With
``unpredicted="miss"``, the default, the rows scored are every labeled row of each
label file: each frame and individuals that an event covers whose class is not
unlabeled, including an explicit background event, in the row space of the
prediction table (:func:`~mosaic.core.pipeline.loading.unpredicted_label_rows`).
Such a row with no prediction row, or a missing prediction, is a false negative of
its labeled class and a hit or a false positive of no class
(:data:`~mosaic.core.evaluation.NO_CLASS`). A frame the file leaves to its
background class has no event, so it is not a row. For a ``multi_label_v1`` file read
through ``labels.behavior``, a labeled row is a frame that a scored range of the
behavior covers, on the ids of that range. Under an int ``perspective``
only the labeled rows of that direction count, ``pooled`` counts both as separate
rows, and ``mean_probabilities`` counts a pair once per frame. A labeled entry that
the step's scope names and no input holds counts in full, and has no row in the
output. With ``unpredicted="skip"`` only the rows a table holds with a prediction
are scored. The report's ``n_unpredicted`` and ``n_unpredicted_entries`` count the
misses, and each output row's ``n_unpredicted`` those of its entry.

**Two modes.** ``classifier`` scores predicted classes. ``clusters`` scores a
clustering: through ``label_map`` when one is given, a map fitted on other
entries by ``fit-label-map``, and otherwise through the majority mapping of the
rows that have a cluster, whose accuracy is the clustering's purity when none is
unpredicted and which no row is held out of. A row with no prediction has no
cluster, so it is a miss through the map and is left out of the majority map and
of the agreement scores. The report's ``label_map_source`` says which, and the
cluster by class counts are ``cluster_confusion.parquet``.

**Several inputs are one stack.** Give the step several classifier runs over
disjoint entries, such as one run per fold, and it scores their union: each
entry is read from the one input that holds it, and the same prediction column
is scored throughout, so the report equals scoring the concatenated rows. An
entry that two inputs both hold is refused, because it would count twice. Other
steps join several inputs column-wise instead, and this one declares
``stacks_inputs``.

**The bootstrap.** With ``bootstrap`` above 0 the report also holds the
percentile intervals of accuracy, macro F1, kappa and each class's F1, from
:func:`~mosaic.core.evaluation.bootstrap_sequences` over the entries that scored
a row, sorted by ``(group, sequence)`` so the draws do not depend on the order
the entries arrive in. The entry is the resampled unit, and divisions of one
recording are resampled as separate entries. In ``clusters`` mode it needs a
``label_map``, because the majority map is fitted on the scored rows and a
resample of entries does not refit it.

**Average precision.** ``metrics=["average_precision"]`` adds each class's step-wise
average precision (``ClassScore.average_precision``) and its mean over
``average_over`` (``mean_average_precision``), ranked by the ``prob_<class>``
column of each class over the rows that F1 scores. A labeled row with no
prediction ranks last, at probability 0. Under ``perspective="mean_probabilities"``
the rows ranked are the averaged pairs. A class with no ``prob_`` column ranks every
row at 0, so its score is its share of the rows. With ``bootstrap`` above 0 the
intervals are taken over the same resampled entries as the others, with the average
precision recomputed from the rows of each resample, because it does not pool from
counts. The step refuses ``metrics`` in ``clusters`` mode and over an input with no
``prob_<class>`` column. Left unset, the run's identity and report are as before.
The per-entry output rows carry no average precision, and ``pool_reports`` leaves
it out.

The labels come from the run's dependency lookup, so a ``labels`` reference to a
``convert-labels`` step scores against the variant that step wrote.

**Remap, mask and label map.** ``labels.remap`` and ``labels.mask`` rewrite the
truth before it is scored, and ``label_map`` maps the predictions. A
``fit-label-map`` step that fits the map takes the same ``remap``, and its map
then targets the remapped classes. In ``classifier`` mode over an input with
``prob_<class>`` columns, where this step's labels or a run upstream of its
inputs set ``remap`` or ``mask``, a truth class that the input writes no
probability for is refused: the classifier's labels were controlled one way and
this step's another.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, ClassVar, Literal, Self, final, override

import numpy as np
import pandas as pd
from pydantic import Field, model_validator

from mosaic.core.pipeline.behavior_reads import BEHAVIOR_ROOT
from mosaic.core.pipeline.feature_levels import RelatesLevel
from mosaic.core.evaluation import (
    NO_CLASS,
    ClassificationScores,
    ClassScore,
    EvaluationReport,
    LabelMapSource,
    SequenceBootstrap,
    average_precision_scores,
    bootstrap_average_precision,
    bootstrap_sequences,
    classification_scores,
    cluster_contingency,
    cluster_label_scores,
    entry_counts,
    majority_mapping,
    probability_columns,
    select_scored_rows,
)
from mosaic.core.helpers import UNLABELED
from mosaic.core.params import Declared, Params
from mosaic.core.spaces import TRACK_SPACES, TrackSpace
from mosaic.core.pipeline._utils import atomic_write
from mosaic.core.pipeline.column_contract import (
    Column,
    ParamColumn,
    Prefix,
    Provides,
    Requirement,
    kept,
)
from mosaic.core.pipeline.loading import (
    RowLayout,
    UnpredictedRows,
    label_class_names,
    labels_for_rows,
    unpredicted_label_rows,
)
from mosaic.core.pipeline.types import (
    COLUMNS as C,
)
from mosaic.core.pipeline.types import (
    DependencyLookup,
    GroundTruthLabelsSource,
    Inputs,
    InputStream,
    Result,
)
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.writers import write_parquet_atomic
from mosaic.core.resample import check_bootstrap_settings
from mosaic.core.scope import Scope

from .classifier_common import (
    UNPREDICTED_DESCRIPTION,
    Unpredicted,
    label_controls_in_play,
    probability_classes,
    refuse_unpredicted_classes,
)
from .fit_label_map import LabelMapRef, read_label_map
from .helpers import ensure_columns, entry_identity
from .registry import register_feature

if TYPE_CHECKING:
    from mosaic.core.pipeline._utils import ResolvedScope

METRICS_FILE = "metrics.json"
"""The report a run writes, an :class:`~mosaic.core.evaluation.EvaluationReport`."""

CONFUSION_FILE = "confusion.parquet"
"""The confusion matrix: a row per true class, a ``predicted_<k>`` column per class."""

CLUSTER_CONFUSION_FILE = "cluster_confusion.parquet"
"""In clusters mode, a row per cluster and a ``class_<k>`` column per class."""

_CLUSTER_KEYS = (
    "ARI",
    "AMI",
    "homogeneity",
    "completeness",
    "v_measure",
    "purity",
    "hungarian_accuracy",
    "hungarian_one_to_one",
    "n_clusters",
)
"""The scores of :func:`cluster_label_scores` that the report keeps."""

_LABELS_DESCRIPTION = (
    "The ground-truth labels to score against, resolved from "
    "labels/<kind>/index.csv. A {step: <id>} reference names a convert-labels "
    "step and pins the variant it writes."
)
_MODE_DESCRIPTION = (
    "classifier scores predicted classes. clusters scores a clustering, mapped "
    "to classes through label_map, or through the majority class of each "
    "cluster among the scored rows when label_map is unset."
)
_PREDICTION_COLUMN_DESCRIPTION = (
    "The column holding each row's prediction: a class in classifier mode, "
    "a cluster in clusters mode."
)
_PROBABILITY_PREFIX_DESCRIPTION = (
    "The prefix of the per-class probability columns that perspective "
    "'mean_probabilities' averages, as prob_<class>."
)
_PERSPECTIVE_DESCRIPTION = (
    "Which rows of a pair output to score: the rows of one perspective, "
    "'pooled' for both, or 'mean_probabilities' to average a pair's two rows. "
    "Unset scores the rows as they are, and refuses rows of more than one "
    "perspective."
)
_UNPREDICTED_DESCRIPTION = (
    UNPREDICTED_DESCRIPTION
    + " A labeled entry that the step's scope names and no input holds counts "
    "in full. Under mean_probabilities a pair is one row whichever direction the "
    "label names. In clusters mode a missed row has no cluster: it is a miss "
    "of its class in the scores through the label map, and is left out of the "
    "majority map and of the cluster agreement scores."
)
_MISSING_LABEL_DESCRIPTION = (
    "What an entry with no label file does: drop leaves it out of the score, "
    "error fails the run."
)
_CLASSES_DESCRIPTION = (
    "The classes to report, in order. Unset reports every class a row holds or "
    "is predicted as."
)
_AVERAGE_OVER_DESCRIPTION = (
    "The classes macro_f1 averages over, such as every behavior but other. "
    "Unset averages over every class a scored row holds."
)
_BOOTSTRAP_DESCRIPTION = (
    "The number of resamples of entries behind the report's intervals on "
    "accuracy, macro F1, kappa, per-class F1 and, when metrics asks for it, "
    "average precision, with 0 computing none."
)
_METRICS_DESCRIPTION = (
    "Further scores to report. average_precision adds each class's step-wise "
    "average precision and its mean over average_over, ranked by the "
    "probability_prefix columns over the scored rows; a labeled row with no "
    "prediction ranks last. Needs classifier mode and an input with probability "
    "columns. Empty reports the scores that need no probabilities."
)
_BOOTSTRAP_SEED_DESCRIPTION = (
    "The random seed of the bootstrap, left at 0 when bootstrap is 0."
)
_BOOTSTRAP_CONFIDENCE_DESCRIPTION = (
    "The width of the bootstrap intervals, between 0 and 1 exclusive, left at "
    "0.95 when bootstrap is 0."
)
_LABEL_MAP_DESCRIPTION = (
    "In clusters mode, a cluster to class map fitted on other entries by "
    "fit-label-map, as {step: <id>}."
)


@dataclass(frozen=True)
class _EntryRows:
    """One entry's scored rows, and the rows it left out or scored as misses.

    Attributes:
        frame: ``_label`` and ``_prediction`` of each scored row, and with
            ``metrics`` a ``_prob<class>`` column per probability column of the
            input (NaN on a row the input lacks).
        n_unlabeled: Rows left out because no label covers them.
        n_missing: Rows of the input whose prediction is missing.
        n_conflicting: Pairs dropped for carrying two labels.
        n_unpredicted: Scored rows with no prediction.
    """

    frame: pd.DataFrame
    n_unlabeled: int
    n_missing: int
    n_conflicting: int
    n_unpredicted: int


@dataclass(frozen=True)
class _ScoredEntry:
    """One entry's scored rows, as arrays, for the bootstrap and average precision.

    Attributes:
        group: The entry's group.
        sequence: The entry's sequence.
        true: The true class of each scored row.
        pred: The predicted class of each scored row.
        probabilities: By class, the probability of each scored row, for the
            classes the input has a column for. Empty without ``metrics``, and for
            an entry with no table.
    """

    group: str
    sequence: str
    true: np.ndarray
    pred: np.ndarray
    probabilities: dict[int, np.ndarray]


@dataclass
class _Totals:
    """What a run counts over its entries, beside the scored rows."""

    n_entries: int = 0
    n_unlabeled: int = 0
    n_missing: int = 0
    n_conflicting: int = 0
    n_unpredicted: int = 0
    n_unpredicted_entries: int = 0

    def add(self, entry: _EntryRows) -> None:
        """Count one entry that has a table."""
        self.n_entries += 1
        self.n_unlabeled += entry.n_unlabeled
        self.n_missing += entry.n_missing
        self.n_conflicting += entry.n_conflicting
        self.n_unpredicted += entry.n_unpredicted


_PROBABILITY = "_prob"
"""The prefix of the ``_prob<class>`` columns of a scored entry's rows."""


def _probabilities_of(frame: pd.DataFrame) -> dict[int, np.ndarray]:
    """The probability of each scored row of *frame*, by class."""
    return {
        int(name.removeprefix(_PROBABILITY)): frame[name].to_numpy(dtype=np.float64)
        for name in frame.columns
        if name.startswith(_PROBABILITY)
    }


def _ranked_rows(
    entries: list[_ScoredEntry], classes: list[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The true class, the probability per class, and the entry of every row.

    A class an entry has no probability column for is probability 0 on its rows,
    as is a row that no prediction covers.
    """
    probabilities = [np.zeros((entry.true.size, len(classes))) for entry in entries]
    for matrix, entry in zip(probabilities, entries, strict=True):
        for index, label in enumerate(classes):
            if label in entry.probabilities:
                matrix[:, index] = entry.probabilities[label]
    if not entries:
        return (
            np.empty(0, dtype=np.int64),
            np.empty((0, len(classes))),
            np.empty(0, dtype=np.intp),
        )
    return (
        np.concatenate([entry.true for entry in entries]),
        np.concatenate(probabilities),
        np.repeat(np.arange(len(entries)), [entry.true.size for entry in entries]),
    )


@final
@register_feature
class EvaluateLabels:
    """Score a run's predictions or clusters against ground-truth labels.

    Writes ``metrics.json`` (accuracy, macro F1, Cohen's kappa, per-class
    precision, recall and F1, average precision when ``metrics`` asks for it,
    the bootstrap intervals when ``bootstrap`` is above 0, and the clustering
    scores in clusters mode) and
    ``confusion.parquet`` over every entry it scored, ``cluster_confusion.parquet``
    in clusters mode, and one row per entry with its score and its per-class
    counts. Several inputs stack: their entries are unioned, and an entry held by
    more than one input is refused.

    Field documentation is on
    :class:`~mosaic.behavior.feature_library.evaluate_labels.EvaluateLabels.Params`.
    """

    category = "summary"
    name = "evaluate-labels"
    version = "0.3"
    parallelizable = False
    scope_dependent = True
    fits = False  # it scores a model's output and learns nothing from it
    stacks_inputs = True  # several inputs are runs over disjoint entries
    relates: RelatesLevel = "none"
    accepts_overlap = False
    consumed_roots: tuple[str, ...] = (BEHAVIOR_ROOT,)
    emits: EmitsLevel = "unidentified"
    follows_ids: bool = True
    track_spaces: ClassVar[frozenset[TrackSpace]] = frozenset(TRACK_SPACES)
    report_file: ClassVar[str] = METRICS_FILE
    """The file of a run that the MCP report resource serves."""
    run_tables: ClassVar[tuple[str, ...]] = (CONFUSION_FILE,)
    """The parquet tables its run root holds beside the report."""
    requires: ClassVar[tuple[Requirement, ...]] = (
        Column(C.frame_col),
        ParamColumn("prediction_column"),
    )
    provides: ClassVar[Provides] = Provides(
        adds=(
            Column("n_scored"),
            Column("n_unlabeled"),
            Column("n_unpredicted"),
            Column("accuracy"),
            Column("macro_f1"),
            Prefix("tp_"),
            Prefix("fp_"),
            Prefix("fn_"),
        ),
        conditional=kept(C.group_col, C.seq_col),
    )

    class Inputs(Inputs[Result]):
        pass

    class Params(Params):
        focus_parameters: ClassVar[tuple[str, ...]] = ("labels", "mode", "perspective")

        labels: Annotated[
            GroundTruthLabelsSource,
            Declared(_LABELS_DESCRIPTION, descriptive_name="Labels to use"),
        ] = Field(default_factory=GroundTruthLabelsSource)
        mode: Annotated[
            Literal["classifier", "clusters"],
            Declared(_MODE_DESCRIPTION, descriptive_name="Type of prediction scored"),
        ] = "classifier"
        prediction_column: Annotated[
            str,
            Declared(
                _PREDICTION_COLUMN_DESCRIPTION, descriptive_name="Prediction column"
            ),
        ] = "predicted_label"
        probability_prefix: Annotated[
            str,
            Declared(
                _PROBABILITY_PREFIX_DESCRIPTION,
                descriptive_name="Prefix of probability columns",
            ),
        ] = "prob_"
        perspective: Annotated[
            int | Literal["pooled", "mean_probabilities"] | None,
            Declared(
                _PERSPECTIVE_DESCRIPTION, descriptive_name="Pair perspective to use"
            ),
        ] = None
        unpredicted: Annotated[
            Unpredicted,
            Declared(
                _UNPREDICTED_DESCRIPTION,
                descriptive_name="Treatment of unpredicted rows",
            ),
        ] = "miss"
        missing_label: Annotated[
            Literal["drop", "error"],
            Declared(
                _MISSING_LABEL_DESCRIPTION,
                descriptive_name="Treatment of unlabeled entries",
            ),
        ] = "drop"
        classes: Annotated[
            list[int] | None,
            Declared(_CLASSES_DESCRIPTION, descriptive_name="Classes to include"),
        ] = None
        average_over: Annotated[
            list[int] | None,
            Declared(
                _AVERAGE_OVER_DESCRIPTION,
                descriptive_name="Classes averaged in macro F1",
            ),
        ] = None
        label_map: Annotated[
            LabelMapRef | None,
            Declared(
                _LABEL_MAP_DESCRIPTION, descriptive_name="Map from clusters to classes"
            ),
        ] = None
        metrics: Annotated[
            list[Literal["average_precision"]],
            Declared(_METRICS_DESCRIPTION, descriptive_name="Extra scores to report"),
        ] = Field(default_factory=list)
        bootstrap: Annotated[
            int,
            Declared(
                _BOOTSTRAP_DESCRIPTION, descriptive_name="Number of bootstrap resamples"
            ),
        ] = Field(default=0, ge=0)
        bootstrap_seed: Annotated[
            int,
            Declared(
                _BOOTSTRAP_SEED_DESCRIPTION,
                descriptive_name="Random seed for bootstrap",
            ),
        ] = 0
        bootstrap_confidence: Annotated[
            float,
            Declared(
                _BOOTSTRAP_CONFIDENCE_DESCRIPTION,
                descriptive_name="Bootstrap confidence level",
            ),
        ] = 0.95

        @model_validator(mode="after")
        def _metrics_apply(self) -> Self:
            if len(set(self.metrics)) != len(self.metrics):
                msg = "metrics names a metric more than once."
                raise ValueError(msg)
            if self.metrics and self.mode == "clusters":
                msg = (
                    "metrics ranks rows by the probability of each class, and clusters "
                    "mode scores cluster ids, which carry none."
                )
                raise ValueError(msg)
            return self

        @model_validator(mode="after")
        def _bootstrap_settings_apply(self) -> Self:
            if self.bootstrap == 0:
                if self.bootstrap_seed != 0 or self.bootstrap_confidence != 0.95:
                    msg = (
                        "bootstrap_seed and bootstrap_confidence apply only when "
                        "bootstrap is above 0."
                    )
                    raise ValueError(msg)
                return self
            check_bootstrap_settings(self.bootstrap, self.bootstrap_confidence)
            if self.mode == "clusters" and self.label_map is None:
                msg = (
                    "bootstrap in clusters mode needs a label_map: without one the "
                    "majority map is fitted on the scored rows, and a resample of "
                    "entries does not refit it."
                )
                raise ValueError(msg)
            return self

        @override
        def identity_dump(self) -> dict[str, object]:
            """The hashed params, less the settings a run leaves unused.

            A run without a bootstrap has the identity it had before the settings
            existed. The validator leaves the seed and the confidence at their
            defaults then, so leaving them out loses nothing. A run with no
            ``metrics`` has the identity it had before the field existed.
            """
            dumped = self.drop_at_default(super().identity_dump(), ("metrics",))
            if self.bootstrap == 0:
                for name in ("bootstrap", "bootstrap_seed", "bootstrap_confidence"):
                    del dumped[name]
            return dumped

    def __init__(
        self, inputs: EvaluateLabels.Inputs, params: dict[str, object] | None = None
    ) -> None:
        self.inputs = inputs
        self.params = self.Params.from_overrides(params)
        self._labels_lookup: DependencyLookup = {}
        self._label_map: dict[int, int] | None = None
        self._report: EvaluationReport | None = None
        self._contingency: pd.DataFrame | None = None
        self._names: dict[int, str] = {}
        self._controls_in_play: bool = False
        self._scope = Scope()
        self._layout: RowLayout | None = None

    # --- Feature protocol ---

    def set_scope(self, scope: ResolvedScope) -> None:
        """Take the selector that names which labeled entries the score covers."""
        self._scope = scope.selector

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        self._labels_lookup = dependency_lookups.get("labels", {})
        self._label_map = None
        self._report = None
        self._contingency = None
        self._names = {}
        self._controls_in_play = False
        self._layout = None
        if self.params.label_map is not None and "label_map" in artifact_paths:
            self._label_map = read_label_map(artifact_paths["label_map"])
        path = run_root / METRICS_FILE
        if path.exists():
            self._report = EvaluationReport.model_validate_json(path.read_text())
            if self._label_map is None and self._report.label_map:
                self._label_map = dict(self._report.label_map)
            return True
        if self.params.mode == "classifier":
            self._controls_in_play = label_controls_in_play(
                self.params.labels, dependency_lookups
            )
        return False

    def fit(self, inputs: InputStream) -> None:
        if self.params.mode == "clusters" and self.params.label_map is not None:
            if self._label_map is None:
                msg = (
                    "[evaluate-labels] label_map names no saved map. Reference "
                    "a fit-label-map step that has run."
                )
                raise RuntimeError(msg)
        true: list[np.ndarray] = []
        pred: list[np.ndarray] = []
        scored_entries: list[_ScoredEntry] = []
        seen: set[tuple[str, str]] = set()
        totals = _Totals()
        input_classes: set[int] = set()
        for _key, df in inputs():
            seen.add(entry_identity(df))
            scored = self._scored(df)
            if scored is None:
                continue
            input_classes.update(probability_classes(df.columns))
            totals.add(scored)
            true.append(scored.frame["_label"].to_numpy(dtype=np.int32))
            pred.append(scored.frame["_prediction"].to_numpy(dtype=np.int32))
            group, sequence = entry_identity(df)
            scored_entries.append(
                _ScoredEntry(
                    group, sequence, true[-1], pred[-1], _probabilities_of(scored.frame)
                )
            )
        for (group, sequence), absent in self._without_table(seen):
            totals.n_entries += 1
            totals.n_unpredicted_entries += 1
            totals.n_unpredicted += int(absent.labels.size)
            totals.n_conflicting += absent.n_conflicting
            true.append(absent.labels.astype(np.int32))
            pred.append(np.full(absent.labels.size, NO_CLASS, dtype=np.int32))
            scored_entries.append(_ScoredEntry(group, sequence, true[-1], pred[-1], {}))
        y_true = np.concatenate(true) if true else np.empty(0, dtype=np.int32)
        y_pred = np.concatenate(pred) if pred else np.empty(0, dtype=np.int32)
        if self._controls_in_play and input_classes:
            refuse_unpredicted_classes(
                self.name, (int(v) for v in np.unique(y_true)), input_classes
            )
        self._report = self._evaluate(y_true, y_pred, totals)
        if "average_precision" in self.params.metrics:
            self._report = self._with_average_precision(self._report, scored_entries)
        if self.params.bootstrap > 0:
            self._report = self._report.model_copy(
                update={"bootstrap": self._bootstrap(self._report, scored_entries)}
            )

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        if self._report is None:
            msg = "evaluate-labels has not scored its entries yet."
            raise RuntimeError(msg)
        group, sequence = entry_identity(df)
        scored = self._scored(df)
        row: dict[str, object] = {
            C.group_col: group,
            C.seq_col: sequence,
            "n_scored": 0,
            "n_unlabeled": 0,
            "n_unpredicted": 0,
            "accuracy": float("nan"),
            "macro_f1": float("nan"),
        }
        y_true = y_pred = np.empty(0, dtype=np.int64)
        if scored is not None:
            y_true = scored.frame["_label"].to_numpy(dtype=np.int64)
            y_pred = scored.frame["_prediction"].to_numpy(dtype=np.int64)
            row["n_unlabeled"] = scored.n_unlabeled
            row["n_unpredicted"] = scored.n_unpredicted
        # Every entry names the report's classes, so the rows stack into one table.
        classes = self._report.classes
        scores = self._entry_scores(y_true, y_pred, classes)
        row["n_scored"] = scores["n_samples"]
        if scores["n_samples"]:
            row["accuracy"] = scores["accuracy"]
            row["macro_f1"] = scores["macro_f1"]
        row.update(entry_counts(scores, classes))
        return pd.DataFrame([row])

    def save_state(self, run_root: Path) -> None:
        if self._report is None:
            return
        report = self._report
        classes = report.classes
        confusion = pd.DataFrame(
            np.asarray(report.confusion, dtype=np.int64).reshape(
                len(classes), len(classes)
            ),
            columns=[f"predicted_{value}" for value in classes],
        )
        confusion.insert(0, "label", classes)
        _ = write_parquet_atomic(confusion, run_root / CONFUSION_FILE)
        if self._contingency is not None:
            _ = write_parquet_atomic(
                self._contingency, run_root / CLUSTER_CONFUSION_FILE
            )
        atomic_write(
            run_root / METRICS_FILE,
            lambda tmp: tmp.write_text(report.model_dump_json(indent=2) + "\n"),
        )

    # --- scoring ---

    def _scored(self, df: pd.DataFrame) -> _EntryRows | None:
        """One entry's scored rows: ``_label`` and ``_prediction`` beside its keys.

        Under ``unpredicted="miss"`` a labeled row with no prediction is scored
        as :data:`~mosaic.core.evaluation.NO_CLASS`: a row of *df* whose
        prediction is missing, and a labeled row of the label file that *df* has
        no row for. Returns ``None`` for an entry with no label file under
        ``missing_label="drop"``.
        """
        column = self.params.prediction_column
        ensure_columns(df, [C.frame_col, column])
        group, sequence = entry_identity(df)
        path = self._labels_lookup.get((group, sequence))
        if path is None:
            if self.params.missing_label == "error":
                msg = (
                    f"[evaluate-labels] entry ({group!r}, {sequence!r}) has no "
                    "label file, and missing_label is 'error'."
                )
                raise ValueError(msg)
            return None
        if not self._names:
            self._names = label_class_names(path, self.params.labels)
        rows = df.assign(_label=labels_for_rows(path, df, self.params.labels))
        selected = select_scored_rows(
            rows,
            perspective=self.params.perspective,
            prediction_column=column,
            label_column="_label",
            probability_prefix=self.params.probability_prefix,
        )
        frame = selected.frame
        missing = frame[column].isna().to_numpy()
        counts_misses = self.params.unpredicted == "miss"
        if not counts_misses:
            frame = frame.loc[~missing]
        unlabeled = (frame["_label"] == UNLABELED).to_numpy()
        frame = frame.loc[~unlabeled]
        out = pd.DataFrame(
            {
                "_label": frame["_label"].to_numpy(dtype=np.int64),
                "_prediction": frame[column].fillna(NO_CLASS).to_numpy(dtype=np.int64),
                **self._probability_columns(df, frame, (group, sequence)),
            }
        )
        n_unpredicted = int(frame[column].isna().sum())
        n_conflicting = selected.n_conflicting
        if counts_misses:
            absent = unpredicted_label_rows(
                path, self.params.labels, self._layout_of(df), df
            )
            out = pd.concat(
                [
                    out,
                    pd.DataFrame(
                        {
                            "_label": absent.labels,
                            "_prediction": np.full(
                                absent.labels.size, NO_CLASS, dtype=np.int64
                            ),
                        }
                    ),
                ],
                ignore_index=True,
            )
            n_unpredicted += int(absent.labels.size)
            n_conflicting += absent.n_conflicting
        return _EntryRows(
            frame=out,
            n_unlabeled=int(unlabeled.sum()),
            n_missing=int(missing.sum()),
            n_conflicting=n_conflicting,
            n_unpredicted=n_unpredicted,
        )

    def _probability_columns(
        self, df: pd.DataFrame, frame: pd.DataFrame, entry: tuple[str, str]
    ) -> dict[str, np.ndarray]:
        """The ``prob_<class>`` columns of the rows *frame*, none without metrics.

        Raises:
            ValueError: ``metrics`` asks for a score that ranks by probability and
                *df* has no column of the probability prefix.
        """
        if not self.params.metrics:
            return {}
        prefix = self.params.probability_prefix
        columns = probability_columns(df.columns, prefix)
        if not columns:
            msg = (
                f"[evaluate-labels] metrics asks for average_precision, and entry "
                f"({entry[0]!r}, {entry[1]!r}) has no {prefix}<class> column to rank "
                "its rows by."
            )
            raise ValueError(msg)
        return {
            f"{_PROBABILITY}{label}": frame[name].to_numpy(dtype=np.float64)
            for label, name in columns.items()
        }

    def _layout_of(self, df: pd.DataFrame) -> RowLayout:
        """The rows of *df* as the label file's events address them.

        Under an int ``perspective`` only the labeled rows of that direction
        count. Unset, a table of one perspective counts that direction alone, as
        its rows are scored, and ``pooled`` counts both directions. The layout of
        the first entry with rows is kept for an entry that has no table.
        """
        perspective = self.params.perspective
        direction = perspective if isinstance(perspective, int) else None
        if perspective is None and "perspective" in df.columns:
            held = df["perspective"].dropna().unique()
            direction = int(held[0]) if len(held) == 1 else None
        layout = RowLayout.of(
            df, direction=direction, undirected=perspective == "mean_probabilities"
        )
        if df.empty:
            return self._layout or layout
        self._layout = self._layout or layout
        return layout

    def _without_table(
        self, seen: set[tuple[str, str]]
    ) -> Iterator[tuple[tuple[str, str], UnpredictedRows]]:
        """The labeled entries the scope names that no input holds, with their rows.

        Nothing under ``unpredicted="skip"``, nor for a step whose scope names no
        entry: an unset scope leaves the entries to the inputs, whose runs may
        cover only part of the dataset, as the runs of one fold do. An entry
        with no labeled row is not yielded.

        Raises:
            ValueError: No input entry gave the layout of the rows, so the
                labeled rows of the others cannot be laid out.
        """
        if self.params.unpredicted != "miss" or self._scope.is_unset:
            return
        selected = self._scope.selecting()
        for entry in sorted(self._labels_lookup):
            if entry in seen or not selected(entry):
                continue
            if self._layout is None:
                msg = (
                    "[evaluate-labels] no input entry holds a row, so the labeled "
                    f"rows of ({entry[0]!r}, {entry[1]!r}) cannot be laid out. "
                    "Score the entries the inputs hold, or set unpredicted to 'skip'."
                )
                raise ValueError(msg)
            absent = unpredicted_label_rows(
                self._labels_lookup[entry], self.params.labels, self._layout
            )
            if absent.labels.size:
                yield entry, absent

    def _entry_scores(
        self, y_true: np.ndarray, y_pred: np.ndarray, classes: list[int]
    ) -> ClassificationScores:
        """One entry's scores over the report's *classes*, its predictions mapped."""
        return classification_scores(
            y_true,
            self._mapped(y_pred),
            classes=classes,
            average_over=self.params.average_over,
        )

    def _with_average_precision(
        self, report: EvaluationReport, entries: list[_ScoredEntry]
    ) -> EvaluationReport:
        """*report* with each class's average precision and their mean."""
        y_true, probabilities, _ = _ranked_rows(entries, report.classes)
        scores = average_precision_scores(
            y_true,
            probabilities,
            classes=report.classes,
            average_over=report.average_over,
        )
        by_class = {
            row["label"]: row["average_precision"] for row in scores["per_class"]
        }
        return report.model_copy(
            update={
                "mean_average_precision": scores["mean"],
                "per_class": [
                    score.model_copy(
                        update={"average_precision": by_class[score.label]}
                    )
                    for score in report.per_class
                ],
            }
        )

    def _bootstrap(
        self, report: EvaluationReport, entries: list[_ScoredEntry]
    ) -> SequenceBootstrap | None:
        """The bootstrap over the entries that scored a row, ``None`` with none.

        The entries are sorted by ``(group, sequence)``, so the draws do not
        depend on the order the entries arrive in. With ``metrics`` the average
        precision is taken again over the rows of each resample.
        """
        scored = sorted(
            (entry for entry in entries if entry.true.size),
            key=lambda entry: (entry.group, entry.sequence),
        )
        if not scored:
            return None
        rows = [
            {
                C.group_col: entry.group,
                C.seq_col: entry.sequence,
                **entry_counts(
                    self._entry_scores(entry.true, entry.pred, report.classes),
                    report.classes,
                ),
            }
            for entry in scored
        ]
        bootstrap = SequenceBootstrap.of(
            bootstrap_sequences(
                pd.DataFrame(rows),
                random_state=self.params.bootstrap_seed,
                n_boot=self.params.bootstrap,
                confidence=self.params.bootstrap_confidence,
                average_over=report.average_over,
            )
        )
        if "average_precision" not in self.params.metrics:
            return bootstrap
        y_true, probabilities, entry_of_row = _ranked_rows(scored, report.classes)
        return bootstrap.with_average_precision(
            bootstrap_average_precision(
                y_true,
                probabilities,
                entry_of_row,
                classes=report.classes,
                average_over=report.average_over,
                random_state=self.params.bootstrap_seed,
                n_boot=self.params.bootstrap,
                confidence=self.params.bootstrap_confidence,
            )
        )

    def _mapped(self, predictions: np.ndarray) -> np.ndarray:
        """*predictions* as classes: unchanged for a classifier, mapped for clusters."""
        if self.params.mode == "classifier" or self._label_map is None:
            return predictions
        mapping = self._label_map
        return np.array(
            [mapping.get(int(value), NO_CLASS) for value in predictions],
            dtype=np.int64,
        )

    def _evaluate(
        self, y_true: np.ndarray, y_pred: np.ndarray, totals: _Totals
    ) -> EvaluationReport:
        """The report over every scored row of every entry."""
        clusters: dict[str, float | int | bool] = {}
        source: LabelMapSource = ""
        if self.params.mode == "clusters":
            # A row with no prediction has no cluster: the map and the agreement
            # scores read the rows that have one.
            clustered = y_pred != NO_CLASS
            with_cluster = (y_true[clustered], y_pred[clustered])
            if self.params.label_map is not None:
                source = "fit-label-map"
            else:
                source = "scored_rows"
                self._label_map = majority_mapping(*with_cluster)
            scored = cluster_label_scores(*with_cluster)
            for key in _CLUSTER_KEYS:
                value = scored[key]
                if isinstance(value, bool | int | float):
                    clusters[key] = value
            self._contingency = cluster_contingency(*with_cluster)
        mapped = self._mapped(y_pred)
        classes = self.params.classes
        if self.params.mode == "clusters":
            known = sorted({int(value) for value in y_true})
            classes = classes if classes is not None else known
        scores = classification_scores(
            y_true, mapped, classes=classes, average_over=self.params.average_over
        )
        listed = [value for value in scores["classes"] if value != NO_CLASS]
        keep = [scores["classes"].index(value) for value in listed]
        confusion = np.asarray(scores["confusion"])[np.ix_(keep, keep)]
        return EvaluationReport(
            mode=self.params.mode,
            n_entries=totals.n_entries,
            n_scored=scores["n_samples"],
            n_unlabeled=totals.n_unlabeled,
            n_missing_prediction=totals.n_missing,
            n_unpredicted=totals.n_unpredicted,
            n_unpredicted_entries=totals.n_unpredicted_entries,
            n_conflicting=totals.n_conflicting,
            perspective=self.params.perspective,
            accuracy=scores["accuracy"],
            macro_f1=scores["macro_f1"],
            kappa=None if np.isnan(scores["kappa"]) else scores["kappa"],
            average_over=scores["average_over"],
            classes=listed,
            per_class=[
                ClassScore(
                    label=row["label"],
                    name=self._names.get(row["label"], ""),
                    precision=row["precision"],
                    recall=row["recall"],
                    f1=row["f1"],
                    support=row["support"],
                    predicted=row["predicted"],
                )
                for row in scores["per_class"]
                if row["label"] != NO_CLASS
            ],
            confusion=confusion.astype(int).tolist(),
            clusters=clusters,
            label_map=dict(self._label_map or {})
            if self.params.mode == "clusters"
            else {},
            label_map_source=source,
        )


def read_report(run_root: Path) -> EvaluationReport | None:
    """The report an ``evaluate-labels`` run saved, or ``None`` when it has none."""
    path = run_root / METRICS_FILE
    if not path.exists():
        return None
    return EvaluationReport.model_validate(json.loads(path.read_text()))
