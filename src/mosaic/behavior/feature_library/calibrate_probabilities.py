"""``calibrate-probabilities``: map a classifier's class probabilities onto the frequencies they stand for.

The input is one classifier run, or an ensemble of them, fitted with ``cv_folds``:
it writes ``cv_folds.parquet`` beside its output and scores every training entry
with a model that did not see it. This step fits a map from each class's
probability to the frequency of that class among the labeled rows with that
probability, one class against the rest, and writes calibrated ``prob_<class>``
columns with the columns and identity of any classifier. A model that reports 0.9
for a class that is right 0.6 of the time then reports 0.6, so an ensemble
averages members on one scale and a reader of ``prob_<class>`` can take it as a
frequency.

**Methods.** ``platt`` fits a logistic map of the probability's logit, two numbers
per class, with Platt's smoothed targets so that a class the model separates
perfectly keeps a finite slope. It suits a few labeled rows and a miscalibration
that is a stretch of the logit. ``isotonic`` fits the monotone step map that
minimizes the squared error, which follows any monotone miscalibration and needs
the rows to do it.

**Out of fold.** The maps are fitted on the input's out-of-fold probabilities
against the labels, and a row of fold ``k`` of ``cv_folds.parquet`` is calibrated
by the maps fitted on the rows of the other folds, so a calibrated row of a
training entry is calibrated by a map that did not see it. A row of an entry the
fold table does not hold, and a row of a block table that falls in no block, is
calibrated by the maps fitted on every fold. The step copies the input's fold
table to its own run, so ``tune-threshold``, ``smooth-probabilities`` and
``probability-ensemble`` downstream find it where they find a classifier's. A fold
table with one fold has no other fold to fit on and is refused, as is a class that
the rows outside a fold hold no row of, or only rows of.

**Normalizing.** The classes are calibrated one against the rest, so the calibrated
probabilities of a row need not sum to 1. With ``normalize`` each row is divided
by its sum, which a row whose calibrated probabilities are all 0 is spared. The
report scores the result as written.

**Scope.** The maps come from the entries of the input's ``cv_folds.parquet``, so
the run id does not cover the step's scope: the step fits once, and a wider scope
applies the stored maps to the new entries. The first run has to be asked for over
a scope that holds the fold entries.

**Output.** ``prob_<class>`` calibrated, ``predicted_label`` as the class of the
highest calibrated probability (``default_class`` for a row with no probability),
and the input's identity columns. A row with a NaN probability stays NaN. A
``multi-head-classifier`` writes one probability column per behavior, which this
step refuses.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import (
    Annotated,
    ClassVar,
    Final,
    Literal,
    NoReturn,
    Self,
    final,
)

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import Field, model_validator
from scipy.special import expit

from mosaic.core.entry import Entry
from mosaic.core.helpers import UNLABELED
from mosaic.core.params import Declared, Params
from mosaic.core.pipeline._utils import atomic_write
from mosaic.core.pipeline.column_contract import (
    META_COLUMNS_KEPT,
    Column,
    Prefix,
    Provides,
    Requirement,
)
from mosaic.core.pipeline.feature_levels import EmitsLevel, RelatesLevel
from mosaic.core.pipeline.loading import labels_for_rows
from mosaic.core.pipeline.types import (
    DependencyLookup,
    GroundTruthLabelsSource,
    InputRequire,
    Inputs,
    InputStream,
    Result,
)
from mosaic.core.pipeline.writers import write_parquet_atomic
from mosaic.core.spaces import TRACK_SPACES, TrackSpace
from mosaic.core.strict_model import StrictModel

from .classifier_common import (
    DERIVED_FIT_SCOPE_REMEDY,
    FOLD_TABLE_FILE,
    FoldLookup,
    assemble_prediction,
    input_fold_table_path,
    label_controls_in_play,
    probability_classes,
    read_fold_table,
    refuse_behavior_columns,
    refuse_entries_outside_scope,
    refuse_unpredicted_classes,
)
from .helpers import ensure_columns, entry_identity
from .registry import register_feature

log = logging.getLogger(__name__)

__all__ = ["CALIBRATION_REPORT_FILE", "CalibrateProbabilitiesFeature"]

CALIBRATION_REPORT_FILE: Final = "calibration_report.json"
"""What the step calls its report, beside its saved maps."""

_STATE_FILE: Final = "calibration.json"

_ALL_FOLDS: Final = -1
"""The key of the maps fitted on every fold, for a row that no fold scored."""

_LOGIT_FLOOR: Final = 1e-6
"""A probability is clipped to this far from 0 and 1 before its logit is taken."""

_MAX_NEWTON_STEPS: Final = 100
_NEWTON_TOLERANCE: Final = 1e-10

_NO_PROBABILITIES: Final = (
    "[calibrate-probabilities] the input has no prob_<class> columns. Its input "
    "is a classifier run or an ensemble of them"
)

_BEHAVIOR_REMEDY: Final = (
    "Calibrate a classifier that writes one prob_<class> column per class"
)

_LABELS_DESCRIPTION = (
    "The ground-truth labels the maps are fitted against, resolved from "
    "labels/<kind>/index.csv. A {step: <id>} reference names a convert-labels "
    "step and pins the variant it writes."
)

_METHOD_DESCRIPTION = (
    "The map fitted for each class: platt is a logistic map of the "
    "probability's logit, two numbers per class, which suits few labeled rows "
    "and a probability that is too confident or too timid. isotonic is the "
    "monotone step map of least squared error, which follows any monotone "
    "miscalibration and needs many rows."
)

_NORMALIZE_DESCRIPTION = (
    "Divide each row by the sum of its calibrated class probabilities, so that "
    "they sum to 1 as a classifier's do. The classes are calibrated one against "
    "the rest, so without it a row's probabilities need not sum to 1. A row "
    "whose calibrated probabilities are all 0 stays as it is."
)

_DEFAULT_CLASS_DESCRIPTION = (
    "The class that predicted_label gives a row with no probabilities. Every "
    "other row takes the class of its highest calibrated probability."
)


class _Platt(StrictModel):
    """The logistic map ``expit(slope * logit(p) + intercept)``."""

    kind: Literal["platt"] = "platt"
    slope: float
    intercept: float

    def apply(self, probs: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Return the calibrated probabilities of *probs*, NaN where they are NaN."""
        return expit(self.slope * _logit(probs) + self.intercept)


class _Isotonic(StrictModel):
    """The piecewise linear map through the knots of an isotonic fit, flat past the ends."""

    kind: Literal["isotonic"] = "isotonic"
    x: list[float]
    y: list[float]

    def apply(self, probs: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Return the calibrated probabilities of *probs*, NaN where they are NaN."""
        return np.interp(probs, self.x, self.y)


type _ClassMap = Annotated[_Platt | _Isotonic, Field(discriminator="kind")]


class _State(StrictModel):
    """What a run keeps of its fit: a map for each class, for each fold left out.

    ``maps`` is keyed by the fold whose rows the maps were fitted without, and by
    ``"-1"`` for the maps fitted on every fold. Each list follows ``classes``.
    """

    classes: list[int]
    maps: dict[str, list[_ClassMap]]

    def maps_without(self, fold: int) -> list[_ClassMap]:
        """Return the maps fitted without *fold*, or on every fold for a fold with none."""
        return self.maps.get(str(fold), self.maps[str(_ALL_FOLDS)])


def _logit(probs: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    clipped = np.clip(probs, _LOGIT_FLOOR, 1.0 - _LOGIT_FLOOR)
    return np.log(clipped / (1.0 - clipped))


def _fit_platt(probs: npt.NDArray[np.float64], hit: npt.NDArray[np.bool_]) -> _Platt:
    """Fit a logistic map of the logit of *probs* to *hit* by Newton's method.

    The targets are Platt's: ``(n+ + 1) / (n+ + 2)`` for a hit and ``1 / (n- + 2)``
    for a miss, so that a perfectly separated class has a finite minimum. The loss
    is convex, and a step that does not lower it is halved, so the result does not
    depend on the start.
    """
    z = _logit(probs)
    positives = int(hit.sum())
    negatives = int(hit.size) - positives
    target = np.where(
        hit, (positives + 1.0) / (positives + 2.0), 1.0 / (negatives + 2.0)
    )

    def loss(slope: float, intercept: float) -> float:
        score = slope * z + intercept
        return float(np.sum(np.logaddexp(0.0, score) - target * score))

    slope, intercept = 1.0, 0.0
    current = loss(slope, intercept)
    for _ in range(_MAX_NEWTON_STEPS):
        q = expit(slope * z + intercept)
        residual = q - target
        weight = q * (1.0 - q)
        hessian = np.array(
            [
                [np.sum(weight * z * z), np.sum(weight * z)],
                [np.sum(weight * z), np.sum(weight)],
            ]
        )
        hessian += np.eye(2) * 1e-9 * max(float(np.trace(hessian)), 1.0)
        step = np.linalg.solve(
            hessian, np.array([np.sum(residual * z), np.sum(residual)])
        )
        scale = 1.0
        while scale > 1e-12:
            candidate = loss(slope - scale * step[0], intercept - scale * step[1])
            if candidate <= current:
                break
            scale /= 2.0
        else:
            break
        slope -= scale * float(step[0])
        intercept -= scale * float(step[1])
        current = candidate
        if scale * float(np.abs(step).max()) < _NEWTON_TOLERANCE:
            break
    return _Platt(slope=slope, intercept=intercept)


def _fit_isotonic(
    probs: npt.NDArray[np.float64], hit: npt.NDArray[np.bool_]
) -> _Isotonic:
    """Fit the monotone map of least squared error from *probs* to *hit*."""
    from sklearn.isotonic import IsotonicRegression

    regression = IsotonicRegression(
        y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip"
    )
    _ = regression.fit(probs, hit.astype(np.float64))
    return _Isotonic(
        x=[float(v) for v in regression.X_thresholds_],
        y=[float(v) for v in regression.y_thresholds_],
    )


@dataclass(frozen=True)
class _Rows:
    """The labeled out-of-fold rows of every fold entry, pooled in entry order.

    Attributes:
        probabilities: One row per labeled row, one column per class.
        truth: The labeled class of each row.
        fold: The fold of the entry, or block, each row came from.
    """

    probabilities: npt.NDArray[np.float64]
    truth: npt.NDArray[np.int64]
    fold: npt.NDArray[np.intp]


def _refuse_behavior_columns(columns: list[object]) -> NoReturn:
    """Refuse an input whose ``prob_`` columns are not class columns."""
    refuse_behavior_columns(
        columns,
        feature="calibrate-probabilities",
        empty=_NO_PROBABILITIES,
        remedy=_BEHAVIOR_REMEDY,
    )


@final
@register_feature
class CalibrateProbabilitiesFeature:
    """Calibrate a cross-validated classifier's class probabilities.

    Reads one classifier run, or an ensemble of them, fitted with ``cv_folds``, and
    fits a Platt or isotonic map per class on its out-of-fold probabilities against
    labels. Writes the calibrated probabilities as a classifier would, each row
    calibrated by maps that did not see its fold, and a report of the Brier score
    before and after.

    Field documentation is on
    :class:`~mosaic.behavior.feature_library.calibrate_probabilities.CalibrateProbabilitiesFeature.Params`.
    """

    category = "global"
    costly_fit = (
        False  # a fit solves a two-parameter logistic or a monotone fit per class
    )
    name = "calibrate-probabilities"
    version = "0.1"
    parallelizable = True
    # fit() streams the input but reads only the entries of its ``cv_folds.parquet``
    # and skips the others before touching state.
    scope_dependent = False
    fit_set_pinned_by: ClassVar[str] = "inputs"
    fits = True  # learns its maps from the input's out-of-fold probabilities
    temporal_reach = 0  # maps each row from its own probabilities
    relates: RelatesLevel = "none"
    accepts_overlap = False  # computes within a row
    consumed_roots: tuple[str, ...] = ()
    emits: EmitsLevel = "as-input"
    follows_ids: bool = True
    track_spaces: ClassVar[frozenset[TrackSpace]] = frozenset(TRACK_SPACES)
    requires: ClassVar[tuple[Requirement, ...]] = (
        Prefix("prob_"),
        Column("frame"),
    )
    provides: ClassVar[Provides] = Provides(
        adds=(Prefix("prob_"), Column("predicted_label")),
        conditional=META_COLUMNS_KEPT,
    )

    class Inputs(Inputs[Result]):
        _require: ClassVar[InputRequire] = "nonempty"

        @model_validator(mode="after")
        def _one_classifier(self) -> Self:
            """Calibrate one run, whose fold table names the entries."""
            if len(self.root) != 1:
                msg = (
                    "calibrate-probabilities reads one classifier run, or one "
                    f"ensemble of them, and got {len(self.root)} inputs"
                )
                raise ValueError(msg)
            return self

    class Params(Params):
        labels: Annotated[GroundTruthLabelsSource, Declared(_LABELS_DESCRIPTION)] = (
            Field(default_factory=GroundTruthLabelsSource)
        )
        method: Annotated[
            Literal["platt", "isotonic"], Declared(_METHOD_DESCRIPTION)
        ] = "platt"
        normalize: Annotated[bool, Declared(_NORMALIZE_DESCRIPTION)] = True
        default_class: Annotated[int, Declared(_DEFAULT_CLASS_DESCRIPTION)]

    def __init__(
        self,
        inputs: CalibrateProbabilitiesFeature.Inputs,
        params: dict[str, object] | None = None,
    ) -> None:
        self.inputs = inputs
        self.params = self.Params.from_overrides(params)
        self._state: _State | None = None
        self._report: dict[str, object] | None = None
        self._fold_table: pd.DataFrame | None = None
        self._folds: FoldLookup | None = None
        self._label_files: DependencyLookup = {}
        self._controls_in_play: bool = False

    # --- Feature protocol ---

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        self._state = None
        self._report = None
        self._label_files = {}
        self.fitted_entries: tuple[Entry, ...] | None = None
        path = input_fold_table_path(dependency_lookups.get("_input_0", {}))
        self._fold_table = None if path is None else read_fold_table(path)
        self._folds = (
            None
            if self._fold_table is None
            else FoldLookup.from_table(self._fold_table)
        )
        cached = run_root / _STATE_FILE
        if cached.exists():
            self._state = _State.model_validate_json(cached.read_text())
            return True
        if self._folds is not None:
            self.fitted_entries = tuple(sorted(self._folds.entries))
        self._label_files = dependency_lookups.get("labels", {})
        self._controls_in_play = label_controls_in_play(
            self.params.labels, dependency_lookups
        )
        return False

    def fit(self, inputs: InputStream) -> None:
        self._state, self._report = self._calibrate_rows(inputs)

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        if self._state is None:
            msg = f"[{self.name}] no maps -- call fit() or load_state() first"
            raise RuntimeError(msg)
        ensure_columns(df, ["frame"])
        classes = probability_classes(df.columns)
        if not classes:
            _refuse_behavior_columns(list(df.columns))
        if classes != self._state.classes:
            msg = (
                f"[{self.name}] the maps were fitted for classes "
                f"{self._state.classes} and this input writes {classes}"
            )
            raise ValueError(msg)
        probs = df[[f"prob_{cls}" for cls in classes]].to_numpy(dtype=np.float64)
        folds = (
            np.full(len(df), _ALL_FOLDS, dtype=np.intp)
            if self._folds is None or df.empty
            else self._folds.scoring_folds(df, self.name)
        )
        calibrated = self._calibrated(self._state, probs, folds)
        return assemble_prediction(
            df, calibrated, classes, None, self.params.default_class
        )

    def save_state(self, run_root: Path) -> None:
        if self._state is None or self._report is None:
            return
        run_root.mkdir(parents=True, exist_ok=True)
        if self._fold_table is not None:
            _ = write_parquet_atomic(self._fold_table, run_root / FOLD_TABLE_FILE)
        report = json.dumps(self._report, indent=2)
        atomic_write(
            run_root / CALIBRATION_REPORT_FILE,
            lambda temporary: temporary.write_text(report),
        )
        # The maps go last: their presence is what makes the run a cache.
        state = self._state.model_dump_json()
        atomic_write(
            run_root / _STATE_FILE, lambda temporary: temporary.write_text(state)
        )

    # --- Calibration ---

    def _calibrated(
        self,
        state: _State,
        probs: npt.NDArray[np.float64],
        folds: npt.NDArray[np.intp],
    ) -> npt.NDArray[np.float64]:
        """Return *probs* mapped, each row by the maps fitted without its fold."""
        calibrated = np.full(probs.shape, np.nan)
        for fold in np.unique(folds):
            rows = folds == fold
            for column, class_map in enumerate(state.maps_without(int(fold))):
                calibrated[rows, column] = class_map.apply(probs[rows, column])
        if self.params.normalize:
            total = calibrated.sum(axis=1, keepdims=True)
            calibrated = np.divide(
                calibrated, total, out=calibrated.copy(), where=total > 0.0
            )
        return calibrated

    def _fit_class(
        self, probs: npt.NDArray[np.float64], hit: npt.NDArray[np.bool_]
    ) -> _ClassMap:
        if self.params.method == "platt":
            return _fit_platt(probs, hit)
        return _fit_isotonic(probs, hit)

    def _fit_maps(
        self, rows: _Rows, classes: list[int], leaving_out: int | None
    ) -> list[_ClassMap]:
        """Fit a map per class on the rows outside fold *leaving_out*, or on every row.

        Raises:
            ValueError: A class has no row of its own, or only rows of its own,
                among the rows fitted on.
        """
        used = (
            np.ones(rows.truth.size, dtype=np.bool_)
            if leaving_out is None
            else rows.fold != leaving_out
        )
        found: list[_ClassMap] = []
        for column, cls in enumerate(classes):
            hit = rows.truth[used] == cls
            if hit.all() or not hit.any():
                where = (
                    ""
                    if leaving_out is None
                    else f" outside fold {leaving_out}, which a row of that fold is calibrated by"
                )
                kind = "of another class" if hit.all() else "of its own"
                msg = (
                    f"[{self.name}] class {cls} has no labeled out-of-fold row "
                    f"{kind}{where}, so no map can be fitted for it. Fit the "
                    "classifier with fewer cv_folds, or with a fold table whose "
                    "folds each leave rows of every class"
                )
                raise ValueError(msg)
            found.append(self._fit_class(rows.probabilities[used, column], hit))
        return found

    def _collect(
        self, inputs: InputStream, folds: FoldLookup
    ) -> tuple[list[int], _Rows, int]:
        """Read the labeled out-of-fold rows of the fold entries, pooled in entry order.

        A row with a NaN probability, or none of whose frame falls in a fold, is
        left out.

        Returns:
            The classes of the input, the pooled rows and the number of entries read.
        """
        fold_entries = folds.entries
        seen: set[Entry] = set()
        classes: list[int] | None = None
        blocks: dict[
            Entry,
            tuple[npt.NDArray[np.float64], npt.NDArray[np.int64], npt.NDArray[np.intp]],
        ] = {}
        for _, df in inputs():
            entry = entry_identity(df)
            if entry not in fold_entries:
                continue
            seen.add(entry)
            label_file = self._label_files.get(entry)
            if label_file is None:
                continue
            ensure_columns(df, ["frame"])
            found = probability_classes(df.columns)
            if not found:
                _refuse_behavior_columns(list(df.columns))
            if classes is not None and found != classes:
                msg = (
                    f"[{self.name}] entry {entry[0]}/{entry[1]} writes the classes "
                    f"{found} and an earlier entry writes {classes}"
                )
                raise ValueError(msg)
            classes = found
            probs = df[[f"prob_{cls}" for cls in classes]].to_numpy(dtype=np.float64)
            labels = labels_for_rows(label_file, df, self.params.labels)
            row_folds = folds.folds(entry, df["frame"].to_numpy())
            keep = (
                (labels != UNLABELED)
                & (row_folds >= 0)
                & np.isfinite(probs).all(axis=1)
            )
            blocks[entry] = (
                probs[keep],
                labels[keep].astype(np.int64),
                row_folds[keep],
            )
        refuse_entries_outside_scope(
            self.name,
            "entries of the input's folds",
            fold_entries,
            self._label_files,
            seen,
            consequence=(
                "The maps would be fitted on fewer entries than the input was "
                "fitted on."
            ),
            remedy=DERIVED_FIT_SCOPE_REMEDY,
        )
        if classes is None or not blocks:
            msg = (
                f"[{self.name}] no labeled frame of the input's fold entries "
                "reached the fit"
            )
            raise ValueError(msg)
        order = sorted(blocks)
        rows = _Rows(
            np.concatenate([blocks[entry][0] for entry in order]),
            np.concatenate([blocks[entry][1] for entry in order]),
            np.concatenate([blocks[entry][2] for entry in order]),
        )
        if rows.truth.size == 0:
            msg = f"[{self.name}] the labels cover no frame of the input's fold entries"
            raise ValueError(msg)
        return classes, rows, len(seen)

    def _calibrate_rows(self, inputs: InputStream) -> tuple[_State, dict[str, object]]:
        """Fit the maps of every fold left out, and report the Brier score they leave."""
        if self._folds is None:
            msg = (
                f"[{self.name}] the maps are fitted on out-of-fold probabilities, "
                "and the input writes no cv_folds.parquet. Fit the classifier, or "
                "every member of the ensemble, with cv_folds"
            )
            raise ValueError(msg)
        classes, rows, n_entries = self._collect(inputs, self._folds)
        present = {int(v) for v in np.unique(rows.truth)}
        if self._controls_in_play:
            refuse_unpredicted_classes(self.name, present, classes)
        fold_ids = sorted(int(v) for v in np.unique(rows.fold))
        if len(fold_ids) < 2:
            msg = (
                f"[{self.name}] a row is calibrated by maps fitted on the other "
                "folds, and the labeled rows are all in one fold. Fit the "
                "classifier with at least two folds"
            )
            raise ValueError(msg)
        maps = {str(_ALL_FOLDS): self._fit_maps(rows, classes, None)}
        for fold in fold_ids:
            maps[str(fold)] = self._fit_maps(rows, classes, fold)
        state = _State(classes=classes, maps=maps)
        calibrated = self._calibrated(state, rows.probabilities, rows.fold)
        return state, self._report_of(rows, calibrated, classes, fold_ids, n_entries)

    def _report_of(
        self,
        rows: _Rows,
        calibrated: npt.NDArray[np.float64],
        classes: list[int],
        fold_ids: list[int],
        n_entries: int,
    ) -> dict[str, object]:
        """Return the Brier score of the rows as the model wrote them and as calibrated."""
        hit = (rows.truth[:, None] == np.asarray(classes)[None, :]).astype(np.float64)
        raw = ((rows.probabilities - hit) ** 2).mean(axis=0)
        after = ((calibrated - hit) ** 2).mean(axis=0)
        return {
            "method": self.params.method,
            "normalize": self.params.normalize,
            "classes": classes,
            "folds": fold_ids,
            "n_entries": n_entries,
            "n_rows": int(rows.truth.size),
            "brier": {"raw": float(raw.sum()), "calibrated": float(after.sum())},
            "per_class": {
                str(cls): {
                    "base_rate": float(hit[:, column].mean()),
                    "brier_raw": float(raw[column]),
                    "brier_calibrated": float(after[column]),
                }
                for column, cls in enumerate(classes)
            },
            "caveat": (
                "Each row is scored with maps fitted on the other folds. The "
                "classifier's hyperparameters were chosen on these same rows, "
                "which this estimate does not correct."
            ),
        }
