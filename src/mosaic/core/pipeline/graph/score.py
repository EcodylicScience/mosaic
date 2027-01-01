"""Scoring a finished recipe on held-out data that is added afterwards.

An agent builds a recipe and fits its models on the training groups. The
held-out data stays out of the dataset it can read, and an operator scores the
recipe on it with :func:`score_heldout`. The score means something only if the
data is new to every fit, so the function is built around one check: the run id
of every step of the recipe is compared before and after the held-out data is
added, and a step whose id moved is a step that would be fitted again on
different data. Nothing is run then.

**It works on a copy.** The study is copied to ``out`` and the held-out source,
its conversion, the evaluation steps and the reports all go there. The agent's
dataset is opened read-only and left as it was, and a report written beside the
copy is not served by any resource of the study. A dry run that names a group
already in the dataset (:class:`str` as *heldout*) needs no copy at all, because
nothing is added, and plans the study in place.

**The steps, in order.**

1. Plan the recipe on the copy, which still holds the training data only, and
   record the run id and status of every step (``scoring/state.json``). This plan
   and the later ones cover the entries with tracks and the held-out ones, not
   every video of the study.
2. Declare the held-out file or directory as a tracks source and a labels source,
   scan them and convert them. The conversion calls take the params of the
   recipe's own ``convert-tracks`` and ``convert-labels`` steps, because the
   variant a step names derives from them and a default would mint another. A
   convert *step* is not used for this: the plan counts converted entries as its
   target and would report itself complete without converting the new file.
   The conversion converts every raw file of the format that has no table, the
   study's own included, so the held-out entries are the new entries of the
   variant whose raw files the held-out tracks source holds. A sequence whose
   files are partly held out, or are both held out and the study's, is refused,
   and so is a held-out entry whose labels are from a file outside the held-out
   labels source.
3. Append one ``evaluate-labels`` step per answer step, scored over the held-out
   entries only, and plan the recipe again. The scope names a group only when
   every entry of the group is held out.
4. Compare the run ids of the recipe's own steps with step 1.
5. Submit the scoring recipe and run it. Every step that is scope-free computes
   the held-out entries it is missing and nothing else.
6. Read each evaluation's ``metrics.json`` and write ``test_scores.json`` and
   ``test_scores.txt`` beside the copy's manifest. A step that fails ends the scoring,
   unless the evaluations expand per camera.

A group whose role in the manifest's ``splits`` is ``test`` or ``sealed`` can be
named instead of a file. It is already in the dataset, so steps 2 and 4 have
nothing to add or compare, and the planner's held-out guard
(:func:`~.heldout.held_out_fit_problem`) is what stops a fit from covering it.

**A recipe whose steps expand per camera is scored one camera at a time.** The labels
name no camera, so each camera's answer is scored against the one label file of its
entry. The cameras of an entry film the same animals at the same time, so the report
gives no figure over cameras. A step that fails takes the score of its own camera alone:
the others are scored, and warnings name the step and each evaluation that did not
finish.

The module imports nothing from ``behavior`` or ``tracking``. An evaluation's
report is read through :func:`~.inventory.params.read_linked_run_report` and
:class:`~mosaic.core.evaluation.EvaluationReport`.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Final, Literal

from pydantic import Field, field_validator

from mosaic.core.entry import Entry, entry_token
from mosaic.core.evaluation import SequenceBootstrap
from mosaic.core.json_value import JsonValue
from mosaic.core.scope import Scope
from mosaic.core.splits import HELD_OUT_ROLES, role_of
from mosaic.core.strict_model import StrictModel, is_none
from mosaic.core.wording import and_listed
from mosaic.runlog import read_entry_errors, run_log_dir
from mosaic.user_paths import user_path

from .._views import written_frame_camera
from ..conversion_output import STORE_TABLE_REMEDY, SourceConversionRefused
from ..dataset_lock import dataset_lock_holders_path
from ..error_kind import ClassifiedError, ErrorKind
from ..index_lock import LOCK_SUFFIX
from ..inventory.params import RunKey, linked_run_params, upstream_runs
from ..inventory.scan import narrow_target, tracked_entries
from ..entry_cameras import indexed_cameras
from ..entry_keys import media_index_entries
from ..labels_index import labels_rows, select_label_variant_rows
from ..track_universe import current_run_id
from .digest import recipe_digest
from .heldout import listed
from .model import (
    FeatureStepSpec,
    OpStepSpec,
    Recipe,
    StepRef,
    UnknownCameraWire,
    params_step_refs,
)
from .plan import (
    MISSING_SAMPLE,
    Plan,
    PlannedStep,
    ViewGap,
    plan_pipeline,
    step_target,
)
from .cameras import request_recipe
from .request import PlanChanged, Request, submit_request
from .resolve import feature_class_for_slug
from .rollup import blocked_by
from .run import CoverageShortfall, run_pipeline
from .step_ids import expanded_step_id, split_step_id
from ..tracks_index import unknown_camera_message
from .serialize import plan_fingerprint, unknown_camera_wire
from .step_preflight import EarlierResultKept
from .topo import ancestors_of, children_of

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence

    import pandas as pd

    from mosaic.core.dataset import Dataset
    from mosaic.core.pipeline.scan_claim import ScanClaim
    from mosaic.core.evaluation import EvaluationReport
    from mosaic.core.pipeline.job import CancelToken
    from mosaic.core.pipeline.parallelism import ParallelSettings

__all__ = [
    "HELDOUT_SOURCE_ID",
    "GroupScore",
    "HeldOutFiles",
    "MemberScore",
    "ModelScore",
    "MovedRunId",
    "SCORES_JSON",
    "SCORES_TXT",
    "ScoreAnswers",
    "ScoreProtocol",
    "ScoreRefused",
    "ScoreResult",
    "UnscoredModel",
    "md5_of_file",
    "pooled_group_scores",
    "run_group_scores",
    "score_heldout",
]

HELDOUT_SOURCE_ID: Final = "heldout"
"""The id of the tracks source and of the labels source that hold the held-out data."""

SCORING_DIR: Final = "scoring"
"""Where, under the copy, the scoring recipe, the plans and the state are kept."""

SCORES_JSON: Final = "test_scores.json"
SCORES_TXT: Final = "test_scores.txt"
"""The reports, written into the copy's directory."""

EVALUATION_PREFIX: Final = "test__"
"""What an evaluation step's id starts with, followed by the step it scores."""

_COPY_MARKER: Final = "copy-complete"
"""Written last into ``scoring/`` of a copy, so ``--reuse`` can tell a finished copy
of this study from a directory that merely holds a manifest."""

_STATE_FILE: Final = "state.json"
_EVALUATE: Final = "evaluate-labels"
_DEFAULT_REPORT_FILE: Final = "metrics.json"


class ScoreRefused(ClassifiedError):
    """A scoring that cannot proceed as asked, with the reason in its message."""

    error_kind: ClassVar[ErrorKind] = "invalid"


# --- the inputs -----------------------------------------------------------------


class ScoreAnswers(StrictModel):
    """The steps to score, grouped under the name they are reported by.

    Attributes:
        models: Each name mapped to the ids of the steps that answer it. One name
            with several steps is one model fitted several times (seeds), and its
            row of the table is the mean and standard deviation over them. A step
            listed under two names is evaluated once.
    """

    models: dict[str, list[str]]

    @field_validator("models")
    @classmethod
    def _each_name_has_steps(cls, models: dict[str, list[str]]) -> dict[str, list[str]]:
        if not models:
            raise ValueError("models names no model to score")
        for name, steps in models.items():
            if not name.strip():
                raise ValueError("a model name must not be empty")
            if not steps:
                raise ValueError(f"model {name!r} lists no step")
            if len(set(steps)) != len(steps):
                raise ValueError(f"model {name!r} lists a step twice")
        return models


class ScoreProtocol(StrictModel):
    """How an evaluation scores a step's predictions.

    The fields are those of ``evaluate-labels`` that decide what is counted, and
    each left unset keeps that step's own default.

    Attributes:
        perspective: Which rows of a pair output to score: one individual's
            perspective as an integer, ``"pooled"`` or ``"mean_probabilities"``.
        average_over: The classes the macro F1 averages over.
        classes: The classes to report, in order.
        prediction_column: The column holding each row's predicted class.
        bootstrap: The number of entry resamples behind the interval of each
            score. Unset or 0 computes none.
        bootstrap_seed: The seed of the resamples.
        bootstrap_confidence: The width of the intervals, between 0 and 1.
    """

    perspective: int | Literal["pooled", "mean_probabilities"] | None = None
    average_over: list[int] | None = None
    classes: list[int] | None = None
    prediction_column: str | None = None
    bootstrap: int | None = None
    bootstrap_seed: int | None = None
    bootstrap_confidence: float | None = None

    def evaluation_params(self, labels_step: str) -> dict[str, JsonValue]:
        """The params of one ``evaluate-labels`` step scored under this protocol."""
        params: dict[str, JsonValue] = {"labels": {"step": labels_step}}
        if self.perspective is not None:
            params["perspective"] = self.perspective
        if self.average_over is not None:
            params["average_over"] = list(self.average_over)
        if self.classes is not None:
            params["classes"] = list(self.classes)
        if self.prediction_column is not None:
            params["prediction_column"] = self.prediction_column
        if self.bootstrap is not None:
            params["bootstrap"] = self.bootstrap
        if self.bootstrap_seed is not None:
            params["bootstrap_seed"] = self.bootstrap_seed
        if self.bootstrap_confidence is not None:
            params["bootstrap_confidence"] = self.bootstrap_confidence
        return params


@dataclass(frozen=True, slots=True)
class HeldOutFiles:
    """Held-out raw files to declare as a tracks source and a labels source.

    The converter formats come from the recipe's own ``convert-tracks`` and
    ``convert-labels`` steps, so a format is given here only to check it.

    Attributes:
        tracks: A file, or a directory searched recursively.
        labels: Where the labels are, when they are not beside the tracks.
        src_format: The raw format, which must be the one the recipe converts.
        patterns: Globs selecting files under a directory. Unset takes the
            source's defaults.
        multi_sequences_per_file: One file holds several sequences.
        group_from: ``filename`` or ``parent``, for multi-sequence files.
        group_pattern: A regex extracting the group from a path.
    """

    tracks: Path
    labels: Path | None = None
    src_format: str | None = None
    patterns: tuple[str, ...] | None = None
    multi_sequences_per_file: bool = False
    group_from: str | None = None
    group_pattern: str | None = None


# --- the result -----------------------------------------------------------------


class MovedRunId(StrictModel):
    """A step of the recipe whose run id changed when the held-out data joined.

    ``before`` is ``None`` for a step that was not planned before, such as the fit of
    a camera that only the held-out entries have, and ``after`` for one that no longer
    is.
    """

    step: str
    before: str | None
    after: str | None

    def __str__(self) -> str:
        return f"RUN IDS CHANGED: {self.step} {self.before} -> {self.after}"


class GroupScore(StrictModel):
    """One group's score, pooled from the counts of its entries.

    The counts of every entry of the group are added and scored once, so a long
    sequence weighs more than a short one and the score does not depend on how the
    group is divided into sequences. It is not the mean of the entries' own scores,
    which count a class an entry lacks as 0 when ``average_over`` names it.

    The macro F1 averages over the classes of the run's report (its
    ``average_over``: the protocol's, or every class with a labeled row anywhere
    in the run). A class that the whole group lacks therefore scores 0 in it.

    Attributes:
        n_entries: Entries of the group that were scored.
        n_scored: Rows scored.
        accuracy: The share of scored rows predicted correctly.
        macro_f1: Mean F1 over the protocol's classes.
        kappa: Cohen's kappa of the pooled counts, ``None`` where it is undefined.
        per_class_f1: The F1 of each class, by the class's name or number.
    """

    n_entries: int
    n_scored: int
    accuracy: float | None
    macro_f1: float | None
    kappa: float | None
    per_class_f1: dict[str, float | None]


class MemberScore(StrictModel):
    """One answer step's score on the held-out entries.

    Attributes:
        step: The answer step that was scored, by its planned id:
            ``<step>@<camera>`` for one camera of a step that the plan expands.
        evaluation: The ``evaluate-labels`` step that scored it.
        run_id: The evaluation's run.
        n_scored: Rows scored.
        accuracy: The share of scored rows predicted correctly.
        macro_f1: Mean F1 over the protocol's classes.
        kappa: Cohen's kappa, ``None`` where it is undefined.
        per_class_f1: The F1 of each class, by the class's name or number.
        bootstrap: The report's sequence-bootstrap intervals, ``None`` unless the
            protocol asked for a bootstrap.
        per_group: The same scores for each group alone, by the group's name,
            pooled from the counts of its entries.
    """

    step: str
    evaluation: str
    run_id: str
    n_scored: int
    accuracy: float | None
    macro_f1: float | None
    kappa: float | None
    per_class_f1: dict[str, float | None]
    bootstrap: SequenceBootstrap | None = None
    per_group: dict[str, GroupScore] = {}


class ModelScore(StrictModel):
    """One name of the answers for one camera: its members, their mean and spread.

    ``camera`` is absent from the dump, and ``None`` here, for the steps of the name
    that the plan does not expand per camera. For a step that it expands, ``camera`` is
    the camera scored, or ``""`` for the entries of one camera.

    ``macro_f1_sd``, ``kappa_sd`` and the spreads of ``per_class_sd`` are ``None``
    for an item with one member. ``kappa_mean`` and ``kappa_sd`` are over the
    members with a kappa.
    """

    name: str
    camera: str | None = Field(default=None, exclude_if=is_none)
    members: list[MemberScore]
    macro_f1_mean: float | None
    macro_f1_sd: float | None
    kappa_mean: float | None
    kappa_sd: float | None
    per_class_mean: dict[str, float | None]
    per_class_sd: dict[str, float | None]


class UnscoredModel(StrictModel):
    """A name of the answers for one camera that no evaluation gave a score.

    ``name`` and ``camera`` are those a :class:`ModelScore` would have. ``reason``
    names each of its evaluations that did not finish, with its status.
    """

    name: str
    camera: str | None = Field(default=None, exclude_if=is_none)
    reason: str


class ScoreResult(StrictModel):
    """What :func:`score_heldout` found.

    Attributes:
        out: The scored copy, or the study itself for a dry run in place.
        dry_run: Whether it stopped before running anything.
        heldout_scope: The held-out entries as a scope selector.
        heldout_entries: How many entries that is, or ``None`` when the group was
            already in the dataset.
        steps_before: The run id and status of each of the recipe's planned steps
            before the held-out data joined, less those that covered no entry.
        moved: The steps whose run id differs afterwards, and the fits that were not
            planned before. Non-empty means nothing was run.
        warnings: Things the operator should read: answer steps that were not
            complete, evaluations that did not finish, names scored per camera.
        plan_fingerprint: The fingerprint of the scoring plan, which
            ``--expect-plan`` of a later run compares.
        request_id: The submitted request, empty when nothing ran.
        models: The scores, in the order of the answers: one item per name and
            camera. Within a name the steps without a camera come first, then the
            entries of one camera, then the cameras in sorted order.
        unscored: The names and cameras without a score, in the same order. Empty
            when each was scored, and when nothing was run.
        table: The scores as text, as written to ``test_scores.txt``.
        files: The report files written.
        unknown_camera: The entries whose tracks were made before per-camera
            tracking and are not read, with the variants that hold them.
    """

    out: str
    dry_run: bool
    heldout_scope: dict[str, JsonValue]
    heldout_entries: int | None
    steps_before: dict[str, dict[str, str | None]]
    moved: list[MovedRunId]
    warnings: list[str]
    plan_fingerprint: str
    request_id: str = ""
    models: list[ModelScore] = []
    unscored: list[UnscoredModel] = []
    table: str = ""
    files: list[str] = []
    unknown_camera: tuple[UnknownCameraWire, ...] = ()


class _Record(StrictModel):
    run_id: str | None
    status: str
    fits: bool = True


class _State(StrictModel):
    """What a rerun with ``reuse`` must not recompute: the train-only plan.

    ``entries_before`` is the tracks variant's entries before the held-out source
    was converted, which a rerun after a partly failed conversion cannot read off
    the copy, since the first attempt converted some. ``inputs`` names the held-out
    data and the step scopes the copy was started with.

    ``heldout`` and ``entries`` are written once the held-out data is converted, and
    a rerun that finds ``heldout`` converts nothing. The scope that it scores is
    worked out again from the copy's indexes.
    """

    recipe: str
    before: dict[str, _Record]
    tracks_variant: str = ""
    entries_before: list[list[str]] | None = None
    inputs: str = ""
    heldout: dict[str, JsonValue] | None = None
    entries: int | None = None


# --- helpers ----------------------------------------------------------------------


def _silent(line: str) -> None:
    """The default *notify*: say nothing."""


def md5_of_file(path: Path) -> str:
    """The MD5 hex digest of *path*, read in blocks."""
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _only_op(recipe: Recipe, kind: str) -> OpStepSpec | None:
    found = [
        step
        for step in recipe.steps
        if isinstance(step, OpStepSpec) and step.kind == kind
    ]
    if len(found) > 1:
        ids = [step.id for step in found]
        raise ScoreRefused(
            f"the recipe has {len(found)} {kind} steps ({ids}); scoring needs one, "
            "because the variant it converts the held-out data into derives from it"
        )
    return found[0] if found else None


def _check_answers(recipe: Recipe, answers: ScoreAnswers) -> None:
    for name, steps in answers.models.items():
        for step_id in steps:
            try:
                step = recipe.step(step_id)
            except KeyError:
                raise ScoreRefused(
                    f"the answers name step {step_id!r} under {name!r}, which is "
                    f"not a step of the recipe. Its steps: {list(recipe.ids)}"
                ) from None
            if not isinstance(step, FeatureStepSpec):
                raise ScoreRefused(
                    f"the answers name step {step_id!r} under {name!r}, which runs "
                    "an op. An answer is a feature step that writes predictions."
                )


def _copy_study(study: Dataset, out: Path, *, reuse: bool) -> Dataset:
    """Copy the study's directory to *out* and open the copy.

    The driver leases are left behind, because a lease names a process of the
    study, and so are the lock sidecars and the holder records of the dataset lock,
    because a process that holds a lock loses it by opening the file. Everything
    else is copied, so the copy plans as the study does.
    """
    from mosaic.core.dataset import open_dataset

    source = study.base_dir.resolve()
    target = user_path(out).resolve()
    if target == source or source in target.parents or target in source.parents:
        raise ScoreRefused(
            f"--out {target} and the study {source} contain one another; the "
            "scored copy goes in a directory of its own"
        )
    manifest = target / study.manifest_path.name
    marker = target / SCORING_DIR / _COPY_MARKER
    if target.exists() and any(target.iterdir()):
        if not reuse:
            raise ScoreRefused(
                f"{target} exists. Pass --reuse to continue with the copy it holds"
            )
        if not manifest.exists():
            raise ScoreRefused(f"{target} holds no {manifest.name}; it is not a copy")
        if not marker.is_file() or marker.read_text(encoding="utf-8") != _copy_id(
            study
        ):
            raise ScoreRefused(
                f"{target} is not a complete scoring copy of this study, so held-out "
                "data would be written into something else. Use a new --out"
            )
    else:
        holders = dataset_lock_holders_path(source).name

        def skip(directory: str, names: list[str]) -> list[str]:
            skipped = [name for name in names if name.endswith(LOCK_SUFFIX)]
            if Path(directory).name == ".mosaic":
                skipped.extend(["drivers", holders])
            return skipped

        _ = shutil.copytree(
            source, target, symlinks=True, ignore=skip, dirs_exist_ok=True
        )
        marker.parent.mkdir(exist_ok=True)
        _ = marker.write_text(_copy_id(study), encoding="utf-8")
    return open_dataset(manifest)


def _copy_id(study: Dataset) -> str:
    """What the marker of a finished copy of *study* holds: the study's own uuid."""
    return study.uuid or ""


def _check_heldout_role(ds: Dataset, group: str) -> None:
    """Refuse a ``--heldout`` name that is not a group of role test or sealed."""
    role = role_of(ds, group)
    if role not in HELD_OUT_ROLES:
        raise ScoreRefused(
            f"--heldout {group!r} is neither an existing path nor a group whose "
            f"role is test or sealed (its role: {role}). Give a file or a "
            "directory, or set the role with 'mosaic splits set'"
        )


def _plan(
    ds: Dataset,
    recipe: Recipe,
    step_scopes: Mapping[str, Scope],
    heldout: Scope | None = None,
) -> tuple[Plan, Scope | None]:
    """The recipe planned over the finished study, and the request scope of that plan.

    A recipe that tracks covers the videos without tracks too. A scoring covers the
    entries with tracks and those that *heldout* selects, so that the tracker starts
    for no other video and no fit covers one. The request scope then names these
    entries. It is ``None``, and the plan unscoped, where that leaves nothing out, as
    in a study where no entry has tracks yet. Problems are kept on the plan.
    """
    plan = plan_pipeline(ds, recipe, step_scopes=step_scopes, refuse=False)
    tracked = tracked_entries(ds)
    held = frozenset[Entry]()
    if heldout is not None:
        held = narrow_target(plan.scope, heldout)
    untracked = plan.scope - tracked - held
    if not untracked or not plan.scope & tracked:
        return plan, None
    kept = Scope(entries=sorted(plan.scope - untracked))
    narrowed = plan_pipeline(
        ds, recipe, scope=kept, step_scopes=step_scopes, refuse=False
    )
    return narrowed, kept


def _refuse_problems(plan: Plan, what: str, remedy: str = "") -> None:
    if plan.problems:
        listed = "; ".join(str(problem) for problem in plan.problems)
        if remedy:
            # A problem may or may not end its last sentence.
            listed = f"{listed.removesuffix('.')}. {remedy}"
        raise ScoreRefused(f"the {what} plan has problems: {listed}")


def _records(plan: Plan) -> dict[str, _Record]:
    """The run of each planned step, less the steps that cover no entry."""
    return {
        step.step_id: _Record(run_id=step.run_id, status=step.status, fits=step.fits)
        for step in plan.steps
        if not step.emptied
    }


def _inputs_digest(heldout: HeldOutFiles | str, scopes: Mapping[str, Scope]) -> str:
    """Name the held-out data and the step scopes a copy is started with."""
    named: object = heldout
    if isinstance(heldout, HeldOutFiles):
        named = {
            "tracks": str(user_path(heldout.tracks).resolve()),
            "labels": None
            if heldout.labels is None
            else str(user_path(heldout.labels).resolve()),
            "src_format": heldout.src_format,
            "patterns": heldout.patterns,
            "multi_sequences_per_file": heldout.multi_sequences_per_file,
            "group_from": heldout.group_from,
            "group_pattern": heldout.group_pattern,
        }
    document = {
        "heldout": named,
        "step_scopes": {
            step: scope.model_dump(mode="json", exclude_none=True)
            for step, scope in sorted(scopes.items())
        },
    }
    text = json.dumps(document, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _read_state(work: Path) -> _State | None:
    path = work / _STATE_FILE
    if not path.exists():
        return None
    return _State.model_validate_json(path.read_text(encoding="utf-8"))


def _write_state(work: Path, state: _State) -> None:
    _ = (work / _STATE_FILE).write_text(
        state.model_dump_json(indent=1), encoding="utf-8"
    )


def _declared(ds: Dataset, kind: Literal["tracks", "labels"]) -> bool:
    return any(source.id == HELDOUT_SOURCE_ID for source in ds.scan_sources(kind))


def _declare_sources(
    ds: Dataset,
    files: HeldOutFiles,
    tracks_format: str,
    labels_format: str,
) -> None:
    """Declare the held-out data as a tracks source and a labels source."""
    from mosaic.core.manifest import LabelsScanSource, TracksScanSource

    def declaration(where: Path, src_format: str) -> dict[str, object]:
        where = user_path(where).resolve()
        if not where.exists():
            raise ScoreRefused(f"{where} does not exist")
        found: dict[str, object] = {
            "id": HELDOUT_SOURCE_ID,
            "src_format": src_format,
            "multi_sequences_per_file": files.multi_sequences_per_file,
        }
        if where.is_file():
            # One file is a file source, which claims exactly that file.
            found["path"] = str(where.parent)
            found["files"] = (where.name,)
        else:
            found["path"] = str(where)
            if files.patterns is not None:
                found["patterns"] = files.patterns
        if files.group_from is not None:
            found["group_from"] = files.group_from
        if files.group_pattern is not None:
            found["group_pattern"] = files.group_pattern
        return found

    try:
        if not _declared(ds, "tracks"):
            ds.add_scan_source(
                TracksScanSource.model_validate(
                    declaration(files.tracks, tracks_format)
                )
            )
        if not _declared(ds, "labels"):
            ds.add_scan_source(
                LabelsScanSource.model_validate(
                    declaration(files.labels or files.tracks, labels_format)
                )
            )
    except ValueError as error:
        raise ScoreRefused(
            f"the held-out source cannot be declared: {error}"
        ) from error


def _variant_sources(ds: Dataset, variant: str) -> dict[Entry, str]:
    """Each entry of the tracks variant *variant*, and the source its row records."""
    from ..tracks_index import tracks_rows

    index = tracks_rows(ds)
    rows = index[index["run_id"] == variant]
    return {
        (str(group), str(sequence)): str(source)
        for group, sequence, source in zip(
            rows["group"], rows["sequence"], rows["source_abs_path"], strict=True
        )
    }


def _raw_tracks_rows(ds: Dataset) -> list[dict[str, str]]:
    """The raw tracks files that *ds* itself indexes."""
    from ..tracks_raw_index import read_tracks_raw_index

    return read_tracks_raw_index(ds.get_root("tracks_raw") / "index.csv")


def _study_files(study: Dataset, ds: Dataset) -> frozenset[str]:
    """The raw tracks files that *study* indexes, as *ds*, its copy, names them.

    Each file is there as the index stores it and as the file it names, in the study
    and in the copy, which holds its own copy of a file inside the study.
    """
    cells = [row["abs_path"] for row in _raw_tracks_rows(study) if row["abs_path"]]
    return frozenset(cells).union(
        str(dataset.resolved_stored_path(cell))
        for dataset in (study, ds)
        for cell in cells
    )


def _heldout_claim(ds: Dataset, kind: Literal["tracks", "labels"]) -> ScanClaim:
    """The files that the held-out source of *kind* holds."""
    if not _declared(ds, kind):
        raise ScoreRefused(
            f"the copy no longer declares the {HELDOUT_SOURCE_ID!r} {kind} source, "
            "so the held-out entries cannot be told. Remove --reuse and --out, and "
            "start again"
        )
    [source] = ds.scan_sources(kind, only=[HELDOUT_SOURCE_ID])
    return ds.source_claim(source)


def _entry_files(
    ds: Dataset, tracks_step: OpStepSpec, tracks_variant: str
) -> dict[Entry, set[str]]:
    """The raw files of each entry that the copy knows of, as the indexes store them.

    Those are the source that the entry's row of *tracks_variant* records, and every
    raw file of the recipe's format that the copy indexes under its name, which a
    format that merges files per sequence reads together. An entry that is indexed
    but not yet converted has its raw files alone.
    """
    from ..convert_ops import ConvertTracksParams

    src_format = ConvertTracksParams.model_validate(tracks_step.params).source_format
    files: dict[Entry, set[str]] = {}
    for entry, cell in _variant_sources(ds, tracks_variant).items():
        files[entry] = {cell} if cell else set()
    for row in _raw_tracks_rows(ds):
        if row["src_format"] == src_format and row["sequence"]:
            entry = (row["group"], row["sequence"])
            files.setdefault(entry, set()).add(row["abs_path"])
    return files


def _refuse_held_out_study_entries(
    ds: Dataset,
    files: Mapping[Entry, set[str]],
    before: set[Entry],
    claim: ScanClaim,
) -> None:
    """Refuse an entry of *before* that has a file in the held-out source."""
    for entry in sorted(before):
        claimed = sorted(
            str(path)
            for cell in files.get(entry, ())
            if claim.claims(path := ds.resolved_stored_path(cell))
        )
        if claimed:
            raise ScoreRefused(
                f"entry {entry_token(*entry)!r} is already in the study's tracks "
                f"variant, and {listed(claimed, MISSING_SAMPLE)} of the held-out "
                "source is made into it, so it is not new data. Leave the file out "
                "of --heldout, or give a different recording a name of its own, "
                "delete --out and score again"
            )


def _indexed_refusal(study: Dataset, entry: Entry, indexed: Sequence[Path]) -> str:
    """Why *entry* is not held out: the study's raw tracks index names *indexed*."""
    named = listed(sorted(map(str, indexed)), MISSING_SAMPLE)
    options = f"--manifest {study.manifest_path} --kind tracks --id leftover"
    return (
        f"entry {entry_token(*entry)!r} is made from {named}, which the study's raw "
        "tracks index names, so it is not new data. A file of training data does not "
        "belong in --heldout: take it out, delete --out and score again. If instead "
        "its row is left over from a source that the study no longer declares, and "
        "the study is not to train on the file, drop the row with "
        f"'mosaic sources add {options} --path <held-out folder> "
        "--src-format <format>' and then "
        f"'mosaic sources remove {options} --drop-rows'. When --heldout is one file, "
        "--path is its folder and the add takes --file <name> too. For a folder of "
        "files other than .npy, .h5 and .csv, it takes --patterns. The removal drops "
        "the rows of the files that the new source claims and no other source does. "
        "Then "
        "delete --out and score again"
    )


def _heldout_entries(
    study: Dataset,
    ds: Dataset,
    tracks_step: OpStepSpec,
    tracks_variant: str,
    before: set[Entry],
) -> list[Entry]:
    """The held-out entries of the converted copy.

    An entry is held out when it is not in *before* and the held-out tracks source
    holds its raw files. A new entry made of the study's own raw files is not held
    out.

    Raises:
        ScoreRefused: An entry of *before* has a file in the held-out source. A new
            entry's raw files cannot be told, lie partly in the held-out source, or
            lie in it and are indexed by the study too. Or no entry is held out.
    """
    claim = _heldout_claim(ds, "tracks")
    files = _entry_files(ds, tracks_step, tracks_variant)
    _refuse_held_out_study_entries(ds, files, before, claim)
    study_files = _study_files(study, ds)
    held: list[Entry] = []
    for entry in sorted(_variant_sources(ds, tracks_variant).keys() - before):
        paths = {cell: ds.resolved_stored_path(cell) for cell in files[entry]}
        claimed = {cell for cell, path in paths.items() if claim.claims(path)}
        known = {
            cell
            for cell, path in paths.items()
            if cell in study_files or str(path) in study_files
        }
        if not claimed:
            if paths and len(known) == len(paths):
                continue
            unknown = sorted(str(paths[cell]) for cell in paths.keys() - known)
            made_from = (
                f"is made from {listed(unknown, MISSING_SAMPLE)}"
                if unknown
                else "records no raw file"
            )
            raise ScoreRefused(
                f"entry {entry_token(*entry)!r} {made_from}, which neither the "
                "held-out source nor the study holds, so it cannot be told whether "
                "it is held out. Restore the held-out files, or delete --out and "
                "score again"
            )
        others = sorted(str(paths[cell]) for cell in paths.keys() - claimed)
        if others:
            raise ScoreRefused(
                f"entry {entry_token(*entry)!r} is made from files of the held-out "
                f"source and from {listed(others, MISSING_SAMPLE)}, which is not in "
                "it. Name the held-out sequences apart from the study's, delete "
                "--out and score again"
            )
        if known:
            indexed = [paths[cell] for cell in known]
            raise ScoreRefused(_indexed_refusal(study, entry, indexed))
        held.append(entry)
    if not held:
        raise ScoreRefused(
            "the held-out source added no entry to the tracks variant "
            f"{tracks_variant}. Check its path, patterns and format"
        )
    return held


def _heldout_scope(ds: Dataset, held: Sequence[Entry]) -> Scope:
    """*held* as a scope that selects nothing else.

    A group selector takes every entry of the group, whatever holds it, so it stands
    only for groups whose entries, of any tracks variant or of the media, are all
    held out.
    """
    groups = sorted({group for group, _ in held})
    others = (tracked_entries(ds) | media_index_entries(ds)) - set(held)
    if any(group in groups for group, _ in others):
        return Scope(entries=list(held))
    return Scope(groups=groups)


def _check_heldout_labels(
    ds: Dataset,
    labels_step: OpStepSpec,
    labels_variant: str,
    held: Sequence[Entry],
) -> list[str]:
    """Refuse a held-out entry with labels of another file, and warn of gaps.

    The labels are those of *labels_variant*, which the evaluations read. A held-out
    entry without a label is scored on nothing, and a label of the held-out source
    for an entry that is not held out is not scored: each is a warning.

    Raises:
        ScoreRefused: The labels of a held-out entry are from a file that the
            held-out labels source does not hold.
    """
    from ..convert_ops import ConvertLabelsParams

    kind = ConvertLabelsParams.model_validate(labels_step.params).kind
    claim = _heldout_claim(ds, "labels")
    rows = select_label_variant_rows(labels_rows(ds, kind), labels_variant, kind=kind)
    sources = {
        (str(group), str(sequence)): str(source)
        for group, sequence, source in zip(
            rows["group"], rows["sequence"], rows["source_abs_path"], strict=True
        )
    }
    claimed = {
        entry
        for entry, source in sources.items()
        if source and claim.claims(ds.resolved_stored_path(source))
    }
    for entry in sorted(held):
        if entry in sources and entry not in claimed:
            source = sources[entry]
            made_from = (
                str(ds.resolved_stored_path(source)) if source else "no recorded file"
            )
            raise ScoreRefused(
                f"the labels of the held-out entry {entry_token(*entry)!r} are from "
                f"{made_from}, which the held-out labels source does not hold, so "
                "they may be the study's own. If the held-out recording is another "
                "one, give it a name of its own. If it is the same, and it is not "
                "training data, take its labels out of the study, and give them in the "
                "held-out labels (--labels-path). Then delete --out and score again"
            )
    warnings: list[str] = []
    unlabeled = [entry_token(*entry) for entry in sorted(set(held) - sources.keys())]
    if unlabeled:
        warnings.append(
            "no labels were converted for the held-out entries "
            f"{listed(unlabeled, MISSING_SAMPLE)}, so no evaluation counts them. Give "
            "their labels in the held-out labels, delete --out and score again"
        )
    unscored = [entry_token(*entry) for entry in sorted(claimed - set(held))]
    if unscored:
        warnings.append(
            f"the held-out labels name {listed(unscored, MISSING_SAMPLE)}, not among "
            "the held-out entries and not scored: no held-out tracks were converted "
            "under that name. Either the held-out tracks lack it, or a raw file of "
            "the study with the same group and sequence took the name. Add its tracks "
            "to the held-out files, or give the held-out sequence a name of its own, "
            "then delete --out and score again"
        )
    return warnings


def _add_heldout(
    ds: Dataset,
    files: HeldOutFiles,
    tracks_step: OpStepSpec,
    labels_step: OpStepSpec,
    tracks_variant: str,
    before: set[Entry],
    say: Callable[[str], None],
) -> None:
    """Declare, scan and convert the held-out data.

    A held-out file whose sequence is named as one of *before* is refused before
    anything is converted.
    """
    from ..convert_ops import ConvertLabelsParams, ConvertTracksParams

    tracks = ConvertTracksParams.model_validate(tracks_step.params)
    labels = ConvertLabelsParams.model_validate(labels_step.params)
    for given, wanted in (
        (files.src_format, tracks.source_format),
        (files.src_format, labels.source_format),
    ):
        if given is not None and given != wanted:
            raise ScoreRefused(
                f"--src-format {given!r} differs from the format {wanted!r} that the "
                "recipe converts. The held-out data is converted by the recipe's own "
                "steps, so it must be of that format"
            )
    _declare_sources(ds, files, tracks.source_format, labels.source_format)
    say(f"scan the held-out source {HELDOUT_SOURCE_ID!r}")
    _ = ds.scan_tracks(only=[HELDOUT_SOURCE_ID])
    _ = ds.scan_labels(only=[HELDOUT_SOURCE_ID])
    _refuse_held_out_study_entries(
        ds,
        _entry_files(ds, tracks_step, tracks_variant),
        before,
        _heldout_claim(ds, "tracks"),
    )
    say("convert it with the recipe's own convert-tracks and convert-labels params")
    try:
        converted = ds.convert_all_tracks(
            params=dict(tracks.params),
            merge_per_sequence=tracks.merge_per_sequence,
            group_from=tracks.group_from,
            store=tracks.store,
            source_format=tracks.source_format,
        )
    except SourceConversionRefused as refusal:
        # The reason without the remedy, which names an option of another command.
        reason = str(refusal).removesuffix(f" {STORE_TABLE_REMEDY}")
        msg = (
            f"step {tracks_step.id!r} of the recipe cannot convert the held-out "
            f'data without a stored table: {reason} Set store: "table" on step '
            f"{tracks_step.id!r}, run the recipe on the dataset again, delete --out "
            "and score again."
        )
        raise ScoreRefused(msg) from refusal
    if converted.failed:
        raise ScoreRefused(
            f"{converted.failed} held-out raw file(s) or sequence(s) did not convert. "
            "Fix the files and run again with --reuse. To change a source option "
            "(--patterns, --group-from, ...), delete --out and start again"
        )
    try:
        _ = ds.convert_all_labels(
            kind=labels.kind,
            params=dict(labels.params),
            source_format=labels.source_format,
        )
    except ClassifiedError:
        raise
    except ValueError as error:
        msg = (
            f"the labels cannot be converted: {str(error).removesuffix('.')}. "
            "Then delete --out and score again"
        )
        raise ScoreRefused(msg) from error


def _evaluation_steps(
    recipe: Recipe,
    answers: ScoreAnswers,
    labels_step: str,
    protocol: ScoreProtocol,
) -> tuple[list[FeatureStepSpec], dict[str, str]]:
    """One evaluation per answer step, and the answer step each one scores."""
    steps: list[FeatureStepSpec] = []
    scored: dict[str, str] = {}
    for answer in dict.fromkeys(
        step for steps in answers.models.values() for step in steps
    ):
        identifier = f"{EVALUATION_PREFIX}{answer}"
        if identifier in recipe.ids:
            raise ScoreRefused(
                f"the recipe already has a step {identifier!r}, which is the id the "
                f"evaluation of {answer!r} takes"
            )
        steps.append(
            FeatureStepSpec(
                id=identifier,
                feature=_EVALUATE,
                inputs=[StepRef(step=answer)],
                params=protocol.evaluation_params(labels_step),
            )
        )
        scored[identifier] = answer
    return steps, scored


def _moved(
    before: Mapping[str, _Record], plan: Plan
) -> tuple[list[MovedRunId], list[str]]:
    """The steps that would be fitted again, and the steps that only re-score.

    A step whose run id changed is fitted again only if it fits. One that learns
    nothing, such as the recipe's own ``evaluate-labels``, moves because it covers
    the held-out entries too and is computed again over them, and the score of a
    model is not disturbed by it.

    A fitting step of *plan* that *before* lacks would be fitted for the first time, on
    the held-out entries of a camera that no training entry has, so it is reported too.
    """
    after = plan.run_ids
    refit: list[MovedRunId] = []
    rescored: list[str] = []
    for step, record in before.items():
        if after.get(step) == record.run_id:
            continue
        if record.fits:
            refit.append(
                MovedRunId(step=step, before=record.run_id, after=after.get(step))
            )
        else:
            rescored.append(step)
    refit.extend(
        MovedRunId(step=planned.step_id, before=None, after=planned.run_id)
        for planned in plan.steps
        if planned.fits and not planned.emptied and planned.step_id not in before
    )
    return refit, rescored


@dataclass(frozen=True, slots=True)
class _Evaluation:
    """A planned evaluation that covers entries.

    Attributes:
        answer: The recipe's id of the step that it scores.
        camera: The camera that it scores, ``""`` for the entries of one camera of a
            step that the plan expands, and ``None`` for a step that it does not.
        planned: The evaluation as planned.
    """

    answer: str
    camera: str | None
    planned: PlannedStep

    @property
    def answer_step(self) -> str:
        """The planned id of the step that it scores."""
        if not self.camera:
            return self.answer
        return expanded_step_id(self.answer, self.camera)


def _evaluations(plan: Plan, scored: Mapping[str, str]) -> list[_Evaluation]:
    """The evaluations of *scored* as *plan* has them, less those that cover no entry."""
    found: list[_Evaluation] = []
    for identifier, answer in scored.items():
        expanded = plan.expansions.get(identifier)
        for planned_id in (identifier,) if expanded is None else expanded:
            planned = plan.step(planned_id)
            if not planned.emptied:
                camera = None if expanded is None else split_step_id(planned_id)[1]
                found.append(_Evaluation(answer, camera, planned))
    return found


def _camera_warning(name: str, cameras: Collection[str]) -> str | None:
    """What a reader of the scores of *name* has to know of its *cameras*.

    Args:
        name: A name of the answers.
        cameras: The cameras that it is scored for, with ``""`` for the entries of one
            camera.

    Returns:
        The warning, ``None`` when no camera is named.
    """
    named = sorted(camera for camera in cameras if camera)
    if not named:
        return None
    beside = ", and once for the entries with one camera" if "" in cameras else ""
    if len(named) == 1:
        return (
            f"{name} is scored for camera {named[0]}{beside}. The labels name no "
            "camera, and the camera is scored against the labels of its entry"
        )
    subject = "The cameras" if beside else "They"
    return (
        f"{name} is scored once per camera, {and_listed(named)}{beside}. {subject} film "
        "the same animals at the same time, so the scores are not independent and are "
        "not averaged. The labels name no camera, and each camera is scored against the "
        "labels of its entry. Read only the camera that the labels were made on, unless "
        "they hold for every camera"
    )


_EARLIER_RESULT_REMEDY: Final = (
    "Restore their rows and score again: --reuse reads the data in the --out copy, "
    "and a new --out copies the study as it is."
)

_CAMERA_REMEDY: Final = (
    "Index and track the camera, or score held-out data without the entry, in a new "
    "--out"
)

_SHORTFALL_REMEDY: Final = (
    "Complete the steps above it, or score held-out data without the missing "
    "entries, in a new --out"
)

_EVALUATION_REMEDY: Final = (
    "A scoring sets the scope of its evaluations itself, so a step scope cannot "
    "leave an entry out of one. Score held-out data without the entry, or index and "
    "track a camera that it lacks, in a new --out"
)


def _gap_reasons(gaps: Sequence[ViewGap], which: str = "a held-out entry") -> list[str]:
    """One sentence for each step of *gaps*, naming what its entries lack.

    Args:
        gaps: The entries that a step over several cameras lacks some of.
        which: What the sentence calls an entry of them.
    """
    found: dict[str, list[str]] = {}
    for gap in gaps:
        found.setdefault(gap.step, []).append(gap.finding)
    return [
        f"step {step!r} cannot read {which}: {listed(findings, MISSING_SAMPLE)}"
        for step, findings in found.items()
    ]


def _read_below(recipe: Recipe, plan: Plan, gap: ViewGap) -> bool:
    """Whether a step that reads the step of *gap* covers its entry.

    Such a step is refused ``coverage_shortfall`` once the run has failed the entry.
    """
    return any(
        not planned.emptied and gap.entry in step_target(planned, plan)
        for child in children_of(recipe, gap.step)
        for planned in map(plan.step, plan.expansions.get(child, (child,)))
    )


def _attempted(planned: PlannedStep) -> frozenset[Entry]:
    """The entries that a run of *planned* computes.

    Those of its target that it lacks, and those of its target that drifted.
    """
    coverage = planned.coverage
    return coverage.missing | (set(planned.drift) & coverage.target)


def _gaps_to_compute(plan: Plan) -> list[ViewGap]:
    """The gaps of *plan* whose entry their step computes in a run.

    The run reuses the rows of every other entry, whatever cameras the entry has now.
    """
    return [
        gap for gap in plan.view_gaps if gap.entry in _attempted(plan.step(gap.step))
    ]


def _has_result(plan: Plan, gap: ViewGap) -> bool:
    """Whether the step of *gap* holds rows of its entry, which a failure leaves."""
    return gap.entry not in plan.step(gap.step).coverage.missing


def _fail_as_a_whole(plan: Plan, gaps: Sequence[ViewGap]) -> frozenset[str]:
    """The steps of *gaps* whose every entry still to compute lacks a camera.

    A run of such a step fails every entry that it attempts, and therefore fails as
    a whole (:class:`~mosaic.core.pipeline.run.AllEntriesFailed`).
    """
    lacking: dict[str, set[Entry]] = {}
    for gap in gaps:
        lacking.setdefault(gap.step, set()).add(gap.entry)
    failing: set[str] = set()
    for step, entries in lacking.items():
        attempted = _attempted(plan.step(step))
        if attempted and attempted <= entries:
            failing.add(step)
    return frozenset(failing)


def _gaps_that_cost_scores(
    recipe: Recipe,
    plan: Plan,
    gaps: Sequence[ViewGap],
    evaluated: Sequence[_Evaluation],
    failing: Collection[str],
) -> list[ViewGap]:
    """The gaps of *gaps* that keep a score from being written.

    A step of *failing* fails, and a step that reads the lined-up rows of an entry
    which gets none is refused. Either ends the scoring, unless the evaluations
    expand per camera: a step that does not finish then takes only the scores that
    are computed from it. A drifted entry of another step keeps its earlier rows,
    which are read.
    """
    per_camera = any(each.camera is not None for each in evaluated)
    scored = {step for each in evaluated for step in ancestors_of(recipe, each.answer)}
    return [
        gap
        for gap in gaps
        if (
            gap.step in failing
            or (not _has_result(plan, gap) and _read_below(recipe, plan, gap))
        )
        and (not per_camera or gap.step in scored)
    ]


def _gap_warnings(
    plan: Plan,
    gaps: Sequence[ViewGap],
    costly: Sequence[ViewGap],
    outside: Sequence[ViewGap],
    failing: Collection[str],
    *,
    per_camera: bool,
) -> list[str]:
    """What the lined-up views of the entries lack, before anything runs.

    Args:
        plan: The plan of the scoring.
        gaps: Each held-out entry that a step over several cameras has to compute
            and lacks some of.
        costly: Those that keep a score from being written.
        outside: The entries outside the held-out data that keep one from being
            written.
        failing: The steps that fail as a whole.
        per_camera: Whether the evaluations expand per camera.
    """
    ended = (
        "no score that is computed from it is written"
        if per_camera
        else "the scoring ends without a score"
    )
    whole = [
        f"{reason}. Every entry that the step still has to compute lacks a camera "
        f"that it reads, so the step fails as a whole and {ended}. {_CAMERA_REMEDY}"
        for reason in _gap_reasons([gap for gap in costly if gap.step in failing])
    ]
    lost = [
        f"{reason}. The run fails such an entry view_missing, and a step below that "
        "depends on its scope, such as an evaluation, is then refused "
        "coverage_shortfall, so the other held-out entries get no score from it "
        f"either. {_CAMERA_REMEDY}"
        for reason in _gap_reasons([gap for gap in costly if gap.step not in failing])
    ]
    spared = [gap for gap in gaps if gap not in costly]
    unread = [
        f"{reason}. The run fails such an entry view_missing, and the scores do not "
        "read it"
        for reason in _gap_reasons(
            [gap for gap in spared if not _has_result(plan, gap)]
        )
    ]
    kept = [
        f"{reason}. The run fails such an entry view_missing and keeps its earlier "
        "result"
        for reason in _gap_reasons([gap for gap in spared if _has_result(plan, gap)])
    ]
    beyond = [
        f"{reason}. The run cannot compute the entry, so {ended}. Index and track "
        "the camera, or narrow the step and every step that reads it to the entries "
        "that have every camera, with step scopes of the scoring, in a new --out"
        for reason in _gap_reasons(outside, "an entry outside the held-out data")
    ]
    return whole + lost + beyond + unread + kept


def _scoring_shortfall(
    error: CoverageShortfall, gaps: Sequence[ViewGap]
) -> CoverageShortfall:
    """*error* with what a scoring can do, in place of the options of a run."""
    detail = str(error.detail["detail"])
    reasons = "".join(f" {reason}." for reason in _gap_reasons(gaps))
    remedy = _CAMERA_REMEDY if gaps else _SHORTFALL_REMEDY
    return CoverageShortfall(
        error.step_id,
        error.covered,
        error.target,
        detail,
        message=(
            f"step {error.step_id!r} would run over {error.covered} of "
            f"{error.target} entries: {detail}.{reasons} {remedy}"
        ),
    )


def _left_out_warning(
    ds: Dataset,
    name: str,
    steps: Collection[str],
    evaluated: Sequence[_Evaluation],
    heldout: frozenset[Entry],
) -> str | None:
    """The held-out entries that no evaluation of a step of *name* covers.

    Args:
        ds: The dataset that is scored.
        name: A name of the answers.
        steps: The answer steps of the name.
        evaluated: The evaluations of the plan.
        heldout: The held-out entries.

    Returns:
        The warning, ``None`` when each step is evaluated over every entry.
    """
    missed: set[Entry] = set()
    for step in steps:
        covered = [
            each.planned.coverage.target for each in evaluated if each.answer == step
        ]
        missed |= heldout.difference(*covered)
    if not missed:
        return None
    cameras = indexed_cameras(ds)
    named = listed(
        [
            f"{entry_token(*entry)} ("
            + (
                "it has one camera, and a step over camera views reads the entries "
                "of several cameras alone"
                if len(cameras.get(entry, ())) == 1
                else "it has no table of the cameras that the step reads"
            )
            + ")"
            for entry in sorted(missed)
        ],
        MISSING_SAMPLE,
    )
    return (
        f"{name} is not scored on {named}. The score covers the other held-out entries"
    )


def _reference_cameras(ds: Dataset, recipe: Recipe, answer: str) -> list[str]:
    """The cameras on whose frames lined-up rows behind the step *answer* are, sorted.

    The walk follows the inputs and the params references of *answer*, up to each step
    whose feature states a frame camera
    (:func:`~.._views.written_frame_camera`). A param that names a run ends the walk
    over the recipe, and each such run records its own
    (:attr:`~..inventory.params.RunParams.output_frame_camera`), as do the runs
    upstream of it, fits included.
    """
    cameras: set[str] = set()
    runs: list[RunKey] = []
    pending = [answer]
    seen: set[str] = set()
    while pending:
        step = recipe.step(pending.pop())
        if step.id in seen or not isinstance(step, FeatureStepSpec):
            continue
        seen.add(step.id)
        feature_class = feature_class_for_slug(step.feature)
        if feature_class is not None:
            camera = written_frame_camera(feature_class, step.params)
            if camera is not None:
                cameras.add(camera)
                continue
        pending.extend(item.step for item in step.inputs if isinstance(item, StepRef))
        pending.extend(ref.step for ref in params_step_refs(step.params).values())
        for value in step.params.values():
            match value:
                case {"feature": str(storage), "run_id": str(run_id)}:
                    runs.append((storage, run_id))
                case {"feature": str(storage)}:
                    runs.append((storage, current_run_id(ds, storage)))
                case _:
                    pass
    for _, params in upstream_runs(ds, runs, read_params=linked_run_params(ds)):
        if params is not None and params.output_frame_camera is not None:
            cameras.add(params.output_frame_camera)
    return sorted(cameras)


def _reference_warning(name: str, cameras: Collection[str]) -> str | None:
    """What a reader of the scores of *name* has to know of lined-up rows behind it.

    Args:
        name: The name of the answers.
        cameras: The reference cameras behind its steps.

    Returns:
        The warning, ``None`` when no camera is named.
    """
    if not cameras:
        return None
    quoted = and_listed([repr(camera) for camera in sorted(cameras)])
    subject = (
        f"the reference camera, camera {quoted}"
        if len(cameras) == 1
        else f"the reference cameras, {quoted}"
    )
    condition = (
        "the labels were made on the frames of that camera"
        if len(cameras) == 1
        else "the labels that each step reads were made on the frames of the camera "
        "that its rows are lined up on"
    )
    return (
        f"{name} is scored over lined-up views. The labels name no camera and are "
        f"read on the frames of {subject}. Read the score only if {condition}"
    )


def _lost_entries(ds: Dataset, request: Request, failed: Collection[str]) -> list[str]:
    """One line for each step of *request* that lost entries, naming the first.

    A step of *failed* has its own line, and kept no result to be read.
    """
    lines: list[str] = []
    for step, execution_id in request.step_executions.items():
        if step in failed:
            continue
        page = read_entry_errors(
            run_log_dir(ds.base_dir), execution_id, limit=MISSING_SAMPLE
        )
        total = page["total"]
        if not total:
            continue
        named = ", ".join(record["key"] for record in page["items"])
        if page["has_more"]:
            named += f" and {total - len(page['items'])} more"
        counted = f"{total} entries" if total != 1 else "1 entry"
        lines.append(
            f"{step} lost {counted}: {named}. Where a lost entry has an earlier "
            "result, it is still in place and is read"
        )
    return lines


def _failure(error: Exception) -> str:
    """Why a step failed, without the option of a run that a scoring does not have."""
    if isinstance(error, EarlierResultKept):
        return f"{error.detail['detail']}. {_EARLIER_RESULT_REMEDY}"
    if isinstance(error, CoverageShortfall):
        found = f"{error.covered} of {error.target} entries"
        return f"it would run over {found}: {error.detail['detail']}"
    return str(error)


def _finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _read_report(ds: Dataset, storage: str, run_id: str) -> EvaluationReport | None:
    from mosaic.core.evaluation import EvaluationReport

    from ..inventory.params import read_linked_run_report
    from .resolve import feature_class_for_slug

    named: object = getattr(
        feature_class_for_slug(_EVALUATE), "report_file", _DEFAULT_REPORT_FILE
    )
    name = named if isinstance(named, str) else _DEFAULT_REPORT_FILE
    raw = read_linked_run_report(ds, storage, run_id, name)
    return None if raw is None else EvaluationReport.model_validate(raw)


def pooled_group_scores(
    entries: Mapping[str, Sequence[pd.DataFrame]],
    report: EvaluationReport,
) -> dict[str, GroupScore]:
    """The score of each group, pooled from the counts of its entries.

    Args:
        entries: Each group's entries, one row each, with the ``tp_<class>``,
            ``fp_<class>`` and ``fn_<class>`` columns of an ``evaluate-labels``
            run.
        report: The run's report, which names the classes ``macro_f1`` averages
            over and the classes' names.

    Returns:
        One :class:`GroupScore` per group, sorted by name. A class in
        ``report.average_over`` that no entry of the group holds scores 0.
    """
    import pandas as pd

    from mosaic.core.evaluation import pool_entry_counts

    names = {row.label: row.name or str(row.label) for row in report.per_class}
    scores: dict[str, GroupScore] = {}
    for group in sorted(entries):
        rows = pd.concat(entries[group], ignore_index=True)
        pooled = pool_entry_counts(rows, average_over=report.average_over)
        scores[group] = GroupScore(
            n_entries=len(rows),
            n_scored=pooled["n_samples"],
            accuracy=_finite(pooled["accuracy"]),
            macro_f1=_finite(pooled["macro_f1"]),
            kappa=_finite(pooled["kappa"]),
            per_class_f1={
                names.get(row["label"], str(row["label"])): _finite(row["f1"])
                for row in pooled["per_class"]
            },
        )
    return scores


def run_group_scores(
    ds: Dataset, storage: str, run_id: str, report: EvaluationReport
) -> dict[str, GroupScore]:
    """The scores of each group of a finished evaluation run."""
    import pandas as pd

    from ..index import feature_run_rows

    try:
        indexed = feature_run_rows(ds, storage, run_id, filter_ext=".parquet")
    except FileNotFoundError:
        return {}
    tables: dict[str, list[pd.DataFrame]] = {}
    for group, path in zip(indexed["group"], indexed["abs_path"], strict=True):
        tables.setdefault(str(group), []).append(
            pd.read_parquet(ds.resolve_path(str(path)))
        )
    return pooled_group_scores(tables, report)


def _member(
    step: str,
    evaluation: str,
    run_id: str,
    report: EvaluationReport,
    per_group: dict[str, GroupScore],
) -> MemberScore:
    return MemberScore(
        step=step,
        evaluation=evaluation,
        run_id=run_id,
        n_scored=report.n_scored,
        accuracy=_finite(report.accuracy),
        macro_f1=_finite(report.macro_f1),
        kappa=report.kappa,
        per_class_f1={
            row.name or str(row.label): _finite(row.f1) for row in report.per_class
        },
        bootstrap=report.bootstrap,
        per_group=per_group,
    )


def _mean_sd(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    return statistics.mean(values), (
        statistics.stdev(values) if len(values) > 1 else None
    )


def _model(name: str, camera: str | None, members: list[MemberScore]) -> ModelScore:
    classes = list(
        dict.fromkeys(label for member in members for label in member.per_class_f1)
    )
    macro_mean, macro_sd = _mean_sd(
        [m.macro_f1 for m in members if m.macro_f1 is not None]
    )
    kappa_mean, kappa_sd = _mean_sd([m.kappa for m in members if m.kappa is not None])
    means: dict[str, float | None] = {}
    spreads: dict[str, float | None] = {}
    for label in classes:
        means[label], spreads[label] = _mean_sd(
            [v for m in members if (v := m.per_class_f1.get(label)) is not None]
        )
    return ModelScore(
        name=name,
        camera=camera,
        members=members,
        macro_f1_mean=macro_mean,
        macro_f1_sd=macro_sd,
        kappa_mean=kappa_mean,
        kappa_sd=kappa_sd,
        per_class_mean=means,
        per_class_sd=spreads,
    )


def _models(
    answers: ScoreAnswers, members: Mapping[tuple[str, str | None], MemberScore]
) -> list[ModelScore]:
    """One item per name and camera, over the *members* keyed by answer and camera."""
    models: list[ModelScore] = []
    for name, steps in answers.models.items():
        cameras = {camera for answer, camera in members if answer in steps}
        for camera in sorted(cameras, key=lambda each: (each is not None, each or "")):
            of_camera = [
                members[key] for step in steps if (key := (step, camera)) in members
            ]
            models.append(_model(name, camera, of_camera))
    return models


def _unscored(
    answers: ScoreAnswers,
    evaluations: Sequence[_Evaluation],
    members: Mapping[tuple[str, str | None], MemberScore],
    unfinished: Mapping[str, str],
) -> list[UnscoredModel]:
    """One item per name and camera of *answers* with no score among *members*.

    *unfinished* holds, by evaluation step, why each that gave no score gave none.
    """
    found: list[UnscoredModel] = []
    for name, steps in answers.models.items():
        of_name = [each for each in evaluations if each.answer in steps]
        cameras = {each.camera for each in of_name}
        for camera in sorted(cameras, key=lambda each: (each is not None, each or "")):
            if any((step, camera) in members for step in steps):
                continue
            reason = "; ".join(
                unfinished[each.planned.step_id]
                for each in of_name
                if each.camera == camera
            )
            found.append(UnscoredModel(name=name, camera=camera, reason=reason))
        if not of_name:
            reason = "no evaluation of it covers a held-out entry"
            found.append(UnscoredModel(name=name, reason=reason))
    return found


def _heading(model: ModelScore) -> str:
    """What heads the blocks of *model* in the table: its name and its camera."""
    if model.camera is None:
        return f"[{model.name}]"
    if not model.camera:
        return f"[{model.name}] entries of one camera"
    return f"[{model.name}] camera {model.camera}"


def _cell(mean: float | None, sd: float | None) -> str:
    if mean is None:
        return "-"
    return f"{mean:.4f}" if sd is None else f"{mean:.4f}±{sd:.4f}"


_INTERVAL_WIDTH: Final = 20


def _interval_cell(bootstrap: SequenceBootstrap | None) -> str:
    """The macro F1 interval of a bootstrap as ``[lower, upper]``, ``-`` without one."""
    if bootstrap is None:
        return "-"
    interval = bootstrap.macro_f1
    return f"[{interval.lower:.4f}, {interval.upper:.4f}]"


def _table(models: list[ModelScore]) -> str:
    """The scores as one block per item: a row per step, then mean and spread.

    A name with a bootstrapped member has a macro F1 interval column after kappa.
    """
    lines: list[str] = []
    for model in models:
        classes = list(model.per_class_mean)
        shows_interval = any(member.bootstrap is not None for member in model.members)
        lines.append(_heading(model))
        header = f"{'model step':<24}{'macro F1':>15}{'kappa':>15}"
        if shows_interval:
            header += f"{'macro F1 interval':>{_INTERVAL_WIDTH}}"
        header += "".join(f"{label:>15}" for label in classes) + f"{'rows':>10}"
        lines.append(header)
        for member in model.members:
            row = (
                f"{member.step:<24}{_cell(member.macro_f1, None):>15}"
                f"{_cell(member.kappa, None):>15}"
            )
            if shows_interval:
                row += f"{_interval_cell(member.bootstrap):>{_INTERVAL_WIDTH}}"
            row += "".join(
                f"{_cell(member.per_class_f1.get(label), None):>15}"
                for label in classes
            )
            lines.append(row + f"{member.n_scored:>10}")
        if len(model.members) > 1:
            row = (
                f"{'mean ± sd':<24}{_cell(model.macro_f1_mean, model.macro_f1_sd):>15}"
                f"{_cell(model.kappa_mean, model.kappa_sd):>15}"
            )
            if shows_interval:
                row += " " * _INTERVAL_WIDTH
            row += "".join(
                f"{_cell(model.per_class_mean[label], model.per_class_sd[label]):>15}"
                for label in classes
            )
            lines.append(row)
        lines.append("")
        lines.extend(_group_lines(model, classes))
    return "\n".join(lines).rstrip() + "\n"


def _group_lines(model: ModelScore, classes: list[str]) -> list[str]:
    """A block per group of an item's scores, pooled within the group.

    Empty when the members scored one group only, whose scores are the item's.
    """
    groups = list(
        dict.fromkeys(group for member in model.members for group in member.per_group)
    )
    if len(groups) < 2:
        return []
    lines = [f"{_heading(model)} by group"]
    header = f"{'group':<16}{'model step':<24}{'macro F1':>15}{'kappa':>15}"
    lines.append(
        header + "".join(f"{label:>15}" for label in classes) + f"{'rows':>10}"
    )
    for group in groups:
        for member in model.members:
            score = member.per_group.get(group)
            if score is None:
                continue
            row = (
                f"{group:<16}{member.step:<24}{_cell(score.macro_f1, None):>15}"
                f"{_cell(score.kappa, None):>15}"
            )
            row += "".join(
                f"{_cell(score.per_class_f1.get(label), None):>15}" for label in classes
            )
            lines.append(row + f"{score.n_scored:>10}")
    lines.append("")
    return lines


# --- the entry point -----------------------------------------------------------------


def score_heldout(
    study: Dataset,
    recipe: Recipe,
    *,
    answers: ScoreAnswers,
    heldout: HeldOutFiles | str,
    out: Path,
    protocol: ScoreProtocol | None = None,
    step_scopes: Mapping[str, Scope] | None = None,
    reuse: bool = False,
    dry_run: bool = False,
    expect_plan: str | None = None,
    parallel: ParallelSettings | None = None,
    cancel_token: CancelToken | None = None,
    notify: Callable[[str], None] | None = None,
) -> ScoreResult:
    """Score *recipe*'s answer steps on held-out data added after the fact.

    Args:
        study: The agent's dataset. It is read and never written.
        recipe: The finished recipe. It needs one ``convert-labels`` step, and a
            ``convert-tracks`` step when *heldout* is files.
        answers: The steps to score, by name.
        heldout: Held-out files to add, or the name of a group already in the
            dataset whose role is ``test`` or ``sealed``.
        out: The directory the copy of the study goes to, and where the reports
            are written. It must not exist (or be empty) unless *reuse* is set.
        protocol: How the evaluations score. Unset takes ``evaluate-labels``'s
            defaults.
        step_scopes: The step scopes the recipe was run with, such as those that
            narrow the fitting steps to the training groups. The ``scope`` of a
            recipe step applies without one, so only a scope that replaces or
            narrows it is repeated here.
        reuse: Continue with the copy in *out*, after a failure or a dry run. The
            train-only plan recorded in it is the one compared.
        dry_run: Stop after the run id comparison. Nothing is run or scored. A
            group named by *heldout* is planned on the study itself, which is
            then not written at all.
        expect_plan: The fingerprint of the scoring plan that a dry run printed.
            The run is refused if the plan has changed since.
        parallel: How many entries a step computes at once.
        cancel_token: Fired to stop the run.
        notify: Called with a line for each stage.

    Returns:
        The result. Its ``moved`` is non-empty when a step of the recipe would be
        fitted again, and then nothing was run.

    Raises:
        ScoreRefused: The inputs do not fit, the dataset refuses the plan, or the
            held-out source cannot be added. Or no evaluation finished, and the
            message then names each one.
        RecipeInvalid: The recipe is malformed.
        PlanChanged: *expect_plan* differs from the scoring plan.
        StepRefused: A step declined to run. This and any other error of a step are
            raised as :func:`~.run.run_pipeline` raises them, unless the evaluations
            expand per camera. The evaluations that finished are then scored, and
            ``ScoreRefused`` is raised when none did.
        Cancelled: *cancel_token* fired.
    """
    say: Callable[[str], None] = _silent if notify is None else notify
    protocol = protocol or ScoreProtocol()
    scopes = dict(step_scopes or {})
    files = None if isinstance(heldout, str) else heldout
    labels_step = _only_op(recipe, "convert-labels")
    tracks_step = _only_op(recipe, "convert-tracks")
    if labels_step is None:
        raise ScoreRefused(
            "the recipe has no convert-labels step. The evaluations read the "
            "labels variant that step names"
        )
    if files is not None and tracks_step is None:
        raise ScoreRefused(
            "the recipe has no convert-tracks step, so the variant to convert the "
            "held-out files into is not known"
        )
    _check_answers(recipe, answers)
    # What is known without the copy is refused before the study is copied.
    evaluations, scored = _evaluation_steps(recipe, answers, labels_step.id, protocol)
    if isinstance(heldout, str):
        _check_heldout_role(study, heldout)
    if files is not None:
        for where in (files.tracks, files.labels):
            if where is not None and not user_path(where).exists():
                raise ScoreRefused(f"{where} does not exist")

    in_place = dry_run and files is None
    if in_place:
        ds = study
        work: Path | None = None
        say("plan on the study itself: a group in the dataset needs no copy")
    else:
        say(f"copy {study.base_dir} -> {out}")
        ds = _copy_study(study, out, reuse=reuse)
        work = ds.base_dir / SCORING_DIR
        work.mkdir(exist_ok=True)
    state = None if work is None or not reuse else _read_state(work)
    digest = recipe_digest(recipe)
    warnings: list[str] = []

    # 1. the train-only plan
    inputs = _inputs_digest(heldout, scopes)
    if state is not None and state.recipe == digest:
        if state.inputs and state.inputs != inputs:
            raise ScoreRefused(
                f"the copy in {out} was started with other --heldout data or "
                "step scopes than this run names, so the plan recorded in it does "
                "not apply. Give the same ones, or remove --reuse and start again "
                "in a new --out"
            )
        say("use the train-only plan recorded in the copy")
        before = state.before
    else:
        if files is not None and (_declared(ds, "tracks") or _declared(ds, "labels")):
            recorded_for = (
                "holds no record of the plan before it was added"
                if state is None
                else "holds the plan of another recipe, not this one"
            )
            raise ScoreRefused(
                f"the copy already declares the {HELDOUT_SOURCE_ID!r} source but "
                f"{recorded_for}, so a moved run id could not be seen. Remove "
                "--reuse and --out, and start again"
            )
        say("plan the recipe on the data it was built on")
        first, _ = _plan(ds, recipe, scopes)
        _refuse_problems(first, "train-only")
        before = _records(first)
        variant = (
            "" if tracks_step is None else first.step(tracks_step.id).tracks_variant
        )
        state = _State(
            recipe=digest, before=before, tracks_variant=variant, inputs=inputs
        )
        if work is not None:
            _write_state(work, state)
    unfinished = [
        step for step, record in before.items() if record.status != "complete"
    ]
    if unfinished:
        warnings.append(
            f"not complete before scoring: {', '.join(unfinished)}. The recipe was "
            "not fully computed in its own dataset, so scoring computes the rest"
        )

    # 2. the held-out data
    entries: int | None = None
    if isinstance(heldout, str):
        # Again on the copy, which a reused directory may have changed.
        _check_heldout_role(ds, heldout)
        scope = Scope(groups=[heldout])
    else:
        if tracks_step is None or not state.tracks_variant:
            raise ScoreRefused(
                "the recipe's convert-tracks step names no tracks variant, so the "
                "held-out data cannot be located after it is converted"
            )
        converted = state.heldout is not None
        recorded = state.entries_before
        if converted:
            say("the held-out data is already converted in the copy")
        else:
            if recorded is None:
                # Recorded before the conversion, so that a rerun after some of the
                # files failed still counts the ones that converted as new.
                recorded = [
                    list(entry)
                    for entry in sorted(_variant_sources(ds, state.tracks_variant))
                ]
                state = state.model_copy(update={"entries_before": recorded})
                if work is not None:
                    _write_state(work, state)
        before_conversion = {(group, sequence) for group, sequence in recorded or []}
        if not converted:
            _add_heldout(
                ds,
                heldout,
                tracks_step,
                labels_step,
                state.tracks_variant,
                before_conversion,
                say,
            )
        held = _heldout_entries(
            study, ds, tracks_step, state.tracks_variant, before_conversion
        )
        scope = _heldout_scope(ds, held)
        entries = len(held)
        labels_variant = state.before[labels_step.id].run_id
        if not labels_variant:
            raise ScoreRefused(
                "the recipe's convert-labels step names no labels variant, so the "
                "held-out labels cannot be checked"
            )
        warnings += _check_heldout_labels(ds, labels_step, labels_variant, held)
        if work is not None:
            state = state.model_copy(
                update={
                    "heldout": scope.model_dump(mode="json", exclude_none=True),
                    "entries": entries,
                }
            )
            _write_state(work, state)

    # 3. the scoring recipe and its plan
    scoring = recipe.model_copy(
        update={
            "name": f"{recipe.name or 'recipe'}-heldout",
            "steps": [*recipe.steps, *evaluations],
        }
    )
    all_scopes = {**scopes, **{step.id: scope for step in evaluations}}
    say("plan the recipe with the held-out data and the evaluations")
    after, request_scope = _plan(ds, scoring, all_scopes, scope)
    held_out = narrow_target(after.scope, scope)
    unmet = _gaps_to_compute(after)
    gaps = [gap for gap in unmet if gap.entry in held_out]
    about_evaluations = any(
        problem.step.startswith(EVALUATION_PREFIX) for problem in after.problems
    )
    _refuse_problems(
        after, "scoring", _EVALUATION_REMEDY if gaps or about_evaluations else ""
    )
    fingerprint = plan_fingerprint(after)
    if after.unknown_camera:
        say(unknown_camera_message(after.unknown_camera))
    if work is not None:
        _ = (work / "scoring-recipe.json").write_text(
            scoring.model_dump_json(indent=1), encoding="utf-8"
        )

    # 4. did any step of the recipe move?
    moved, rescored = _moved(before, after)
    if rescored:
        warnings.append(
            f"{', '.join(rescored)} cover(s) the held-out entries and run over "
            "them too. They fit nothing, so no model changed"
        )
    evaluated = _evaluations(after, scored)
    failing = _fail_as_a_whole(after, unmet)
    costly = _gaps_that_cost_scores(scoring, after, gaps, evaluated, failing)
    per_camera = any(each.camera is not None for each in evaluated)
    # The run computes what a step still lacks outside the held-out data too.
    outside = _gaps_that_cost_scores(
        scoring,
        after,
        [gap for gap in unmet if gap.entry not in held_out],
        evaluated,
        failing,
    )
    warnings.extend(
        _gap_warnings(after, gaps, costly, outside, failing, per_camera=per_camera)
    )
    for name, steps in answers.models.items():
        left_out = _left_out_warning(ds, name, steps, evaluated, held_out)
        if left_out is not None:
            warnings.append(left_out)
        caution = _camera_warning(
            name,
            {
                each.camera
                for each in evaluated
                if each.camera is not None and each.answer in steps
            },
        )
        if caution is not None:
            warnings.append(caution)
        lined = _reference_warning(
            name,
            {
                camera
                for step in steps
                for camera in _reference_cameras(ds, scoring, step)
            },
        )
        if lined is not None:
            warnings.append(lined)
    result = ScoreResult(
        out=str(ds.base_dir),
        dry_run=dry_run,
        heldout_scope=scope.model_dump(mode="json", exclude_none=True),
        heldout_entries=entries,
        steps_before={
            step: {"run_id": record.run_id, "status": record.status}
            for step, record in before.items()
        },
        moved=moved,
        warnings=warnings,
        plan_fingerprint=fingerprint,
        unknown_camera=unknown_camera_wire(after.unknown_camera),
    )
    if expect_plan is not None and expect_plan != fingerprint and (moved or dry_run):
        # Otherwise ``submit_request`` compares it, below.
        raise PlanChanged(expected=expect_plan, found=fingerprint)
    if moved or dry_run:
        return result

    # 5. run it
    say(
        "run: the held-out entries' features, the answers' predictions, the evaluations"
    )
    submitted = submit_request(
        ds,
        scoring,
        scope=request_scope,
        step_scopes=all_scopes,
        expect_plan=expect_plan,
    ).request
    failures: dict[str, Exception] = {}
    stopped: dict[str, str] = {}
    try:
        _ = run_pipeline(
            ds,
            scoring,
            request=submitted,
            cancel_token=cancel_token,
            parallel=parallel,
            on_step_error=failures.__setitem__,
        )
    except Exception as error:
        if not per_camera or error not in failures.values():
            if isinstance(error, EarlierResultKept):
                raise error.with_remedy(_EARLIER_RESULT_REMEDY) from error
            if isinstance(error, CoverageShortfall):
                raise _scoring_shortfall(error, costly) from error
            raise
        warnings.extend(
            f"{step} failed: {_failure(failed)}" for step, failed in failures.items()
        )
        driven = request_recipe(scoring, submitted)
        for step in failures:
            below = blocked_by(driven, submitted, step)
            stopped |= dict.fromkeys(below, "below a failed step")
        stopped |= dict.fromkeys(failures, "failed")
    warnings.extend(_lost_entries(ds, submitted, failures))

    # 6. the scores
    final, _ = _plan(ds, scoring, all_scopes, scope)
    drifted, _ = _moved(before, final)
    if drifted:
        return result.model_copy(
            update={
                "moved": drifted,
                "request_id": submitted.request_id,
                "warnings": warnings,
            }
        )
    members: dict[tuple[str, str | None], MemberScore] = {}
    finals = _evaluations(final, scored)
    unfinished_evaluations: dict[str, str] = {}
    for evaluation in finals:
        planned = evaluation.planned
        # A run that an unscored step finished earlier may be of an answer that has
        # changed since.
        report = (
            _read_report(ds, planned.storage_name, planned.run_id)
            if planned.step_id not in stopped
            and planned.run_id
            and planned.has_complete_run
            else None
        )
        if report is None:
            status = stopped.get(planned.step_id, planned.status)
            why = f"{planned.step_id} did not finish ({status})"
            unfinished_evaluations[planned.step_id] = why
            warnings.append(f"{why}; no score")
            continue
        members[evaluation.answer, evaluation.camera] = _member(
            evaluation.answer_step,
            planned.step_id,
            planned.run_id or "",
            report,
            run_group_scores(ds, planned.storage_name, planned.run_id or "", report),
        )
    models = _models(answers, members)
    if not models:
        raise ScoreRefused(
            "no evaluation finished, so there is nothing to score: "
            + "; ".join(warnings)
        ) from next(iter(failures.values()), None)
    table = _table(models)
    finished = result.model_copy(
        update={
            "request_id": submitted.request_id,
            "models": models,
            "unscored": _unscored(answers, finals, members, unfinished_evaluations),
            "table": table,
            "warnings": warnings,
            "files": [str(ds.base_dir / SCORES_JSON), str(ds.base_dir / SCORES_TXT)],
        }
    )
    _ = (ds.base_dir / SCORES_TXT).write_text(table, encoding="utf-8")
    _ = (ds.base_dir / SCORES_JSON).write_text(
        finished.model_dump_json(indent=1), encoding="utf-8"
    )
    return finished
