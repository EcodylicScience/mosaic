"""What the inventory reports: coverage, artifact records, and one status rule.

**Coverage is not a boolean, and its key type is not one type.** A step covering
50 of 90 sequences is not "done", and it becomes less done the moment the scope
widens to 120 -- so what is reported is *which* entries exist, never a flag. And
the thing covered differs by artifact kind: a feature run covers
``(group, sequence)``, a frame run and a media variant cover a
``(group, sequence, camera)`` because the cameras of one recording share an
entry, and a trained model is one artifact that is covered or is not. Transcode
covers *media rows*, and has no run-addressed directory at all.

That last case is why :class:`Coverage` is generic in its key and why the lookup
takes a per-kind ``ref``. Under one signature -- ``coverage(storage, run_id)`` --
transcode has no run identifier to pass, its "run root" does not exist, and an
already-clean corpus reads as permanently incomplete: nothing is missing because
nothing was ever supposed to be produced, but a directory-shaped check finds no
directory and says zero. A decider acting on that resubmits the same work every
tick, forever.

**Status is derived, never stored.** Every value here is recomputed from the
record each time it is asked for. Nothing in this package writes a status cell,
because a stored one goes stale and forks from the artifacts it describes --
which is the failure mode that makes people mark tasks succeeded by hand.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import astuple, dataclass, field
from pathlib import Path
from typing import ClassVar, Literal, Protocol, overload

from mosaic.core.entry import CameraEntry, Entry

# Both names are imported here to annotate the records below, and neither is
# re-exported. The package facade refuses ``from
# mosaic.core.pipeline.inventory import Entry`` because the aliases moved to
# ``mosaic.core.entry``; an import naming this module instead reaches them
# through the binding above, which is an implementation detail rather than a
# second supported spelling.
from mosaic.core.scope import Scope

from ..artifact_kinds import (
    ARTIFACT_KINDS,
    ARTIFACT_STATUSES,
    ArtifactKind,
    ArtifactStatus,
    is_artifact_kind,
    is_artifact_status,
)
from ..index import FitDrift
from .params import ParamsState, RunParams

__all__ = [
    "ARTIFACT_KINDS",
    "ARTIFACT_STATUSES",
    "AnyRecord",
    "ArtifactKind",
    "ArtifactRecord",
    "ArtifactRef",
    "ArtifactStatus",
    "CameraRecord",
    "CamerasUnknown",
    "Coverage",
    "DatasetInventory",
    "EntryRecord",
    "FeatureRunRef",
    "FramePredictionsRef",
    "FrameRunRef",
    "FrameSelectionRef",
    "InventoryScope",
    "LabelSeriesRef",
    "LabelsVariantRef",
    "MediaDerivativeRef",
    "MediaVariantRef",
    "PredictionScoreRef",
    "PreparedDatasetRef",
    "TrackerRunRef",
    "TracksVariantRef",
    "TrainedModelRef",
    "UnitRecord",
    "artifact_label",
    "classify",
    "is_artifact_kind",
    "is_artifact_status",
    "merged_coverage",
    "reclassify",
    "shared_camera",
]

Target = Literal["analysis", "playback"]
"""Which transcode a media derivative serves."""


@dataclass(frozen=True, slots=True)
class Coverage[KeyT]:
    """Which of the wanted keys an artifact actually holds.

    ``covered`` and ``missing`` are derived rather than stored, so the three
    cannot drift apart. ``present`` is stored rather than only ``covered``,
    because a run holding entries nobody asked for is real information -- it is
    what a widened scope will find already computed -- and because the
    empty-target case has to mean "anything at all", which is inexpressible from
    ``covered`` alone.
    """

    target: frozenset[KeyT]
    present: frozenset[KeyT]
    covers_all: bool = False
    """A single artifact answering for every key, whatever the target holds.

    What a global fit's ``__global__`` marker means: one output, not one per
    entry, so asking which entries it covers is the wrong question.
    """

    @property
    def covered(self) -> frozenset[KeyT]:
        """The wanted keys this artifact holds."""
        return self.present & self.target

    @property
    def missing(self) -> frozenset[KeyT]:
        """The wanted keys it does not."""
        return self.target - self.present

    @property
    def is_satisfied(self) -> bool:
        """Does this artifact answer for everything that was wanted?

        An empty target means nothing was asked for, and the honest answer is
        then "whatever is here" -- which is the rule the completeness predicate
        this replaced already applied, preserved rather than tidied away.
        """
        if self.covers_all:
            return True
        if not self.target:
            return bool(self.present)
        return not self.missing


def merged_coverage[KeyT](
    coverages: Iterable[Coverage[KeyT]], target: frozenset[KeyT]
) -> Coverage[KeyT]:
    """Join measures of one artifact taken in several datasets against *target*.

    A run may be held in part by a dataset and in part by the datasets it links,
    each measured over its own files.

    Args:
        coverages: The measure of each dataset's part.
        target: The reading dataset's target, which the result keeps.

    Returns:
        A coverage of *target* whose present keys are the union of every
        measure's, and which covers all when any measure does.
    """
    present: set[KeyT] = set()
    covers_all = False
    for coverage in coverages:
        present |= coverage.present
        covers_all = covers_all or coverage.covers_all
    return Coverage(target=target, present=frozenset(present), covers_all=covers_all)


# --- refs: the per-kind key an artifact is looked up by ----------------------


@dataclass(frozen=True, slots=True)
class FeatureRunRef:
    """One feature run: ``features/<name>/<run_id>/``."""

    kind: ClassVar[ArtifactKind] = "feature"
    name: str
    run_id: str


@dataclass(frozen=True, slots=True)
class TracksVariantRef:
    """One tracks recipe: ``tracks/<variant>/``. ``""`` names the unlabelled tables."""

    kind: ClassVar[ArtifactKind] = "tracks-variant"
    run_id: str


@dataclass(frozen=True, slots=True)
class LabelsVariantRef:
    """One converted-label variant: ``labels/<kind>/<run_id>/``."""

    kind: ClassVar[ArtifactKind] = "labels-variant"
    label_kind: str
    run_id: str


@dataclass(frozen=True, slots=True)
class LabelSeriesRef:
    """One key of a versioned label series: ``labels_raw/<series>/<key>/``.

    It carries no run identifier, because nothing computed it: a series is an
    editor's saved states, and each revision is addressed by its number and its
    content digest. ``origin_uuid`` is the dataset the revisions were written in,
    which is this one for a project and another for a library that claimed them.
    """

    kind: ClassVar[ArtifactKind] = "label-series"
    series: str
    key: str
    origin_uuid: str = ""


@dataclass(frozen=True, slots=True)
class TrackerRunRef:
    """One tracker or inference run under ``_tracking/<root_key>/<run_id>/``."""

    kind: ClassVar[ArtifactKind] = "tracker-run"
    root_key: str
    run_id: str


@dataclass(frozen=True, slots=True)
class FrameRunRef:
    """One frame-extraction run: ``frames/<method>/<run_id>/``."""

    kind: ClassVar[ArtifactKind] = "frame-run"
    method: str
    run_id: str


@dataclass(frozen=True, slots=True)
class FramePredictionsRef:
    """One predict-frames run: ``frame_predictions/predict-frames/<run_id>/``.

    A run predicts the frames of one extraction run, ``frames_run_id``, and writes
    one file per entry camera.
    """

    kind: ClassVar[ArtifactKind] = "frame-predictions"
    run_id: str
    frames_run_id: str


@dataclass(frozen=True, slots=True)
class PredictionScoreRef:
    """One score-predictions run: ``frame_predictions/score-predictions/<run_id>/``."""

    kind: ClassVar[ArtifactKind] = "prediction-score"
    run_id: str


@dataclass(frozen=True, slots=True)
class FrameSelectionRef:
    """One select-frames run: ``selections/select-frames/<run_id>/``.

    A run selects frames from the entries of one tracks variant,
    ``source_tracks_run_id``, and writes one file per entry.
    """

    kind: ClassVar[ArtifactKind] = "frame-selection"
    run_id: str
    source_tracks_run_id: str


@dataclass(frozen=True, slots=True)
class TrainedModelRef:
    """One trained model: ``models/<op_kind>/<run_id>/``."""

    kind: ClassVar[ArtifactKind] = "trained-model"
    op_kind: str
    run_id: str


@dataclass(frozen=True, slots=True)
class PreparedDatasetRef:
    """One prepared training dataset: ``models/<op_kind>/<run_id>/``.

    It shares the ``models/`` root with the models trained from it, because that
    root is a contract -- what a trainer reads and writes -- rather than a
    provenance. It is its own kind because it is not a model: it has no weights,
    so judging it by the trained-model rule reported every one as damaged.
    """

    kind: ClassVar[ArtifactKind] = "prepared-dataset"
    op_kind: str
    run_id: str


@dataclass(frozen=True, slots=True)
class MediaDerivativeRef:
    """Every media row's derivative for one target.

    The one ref carrying no run identifier, because transcode mints none that
    addresses anything: its output is named by recipe and reuse is gated by the
    filename plus the forward link on the source row. There is one of these per
    target per dataset, not one per run.
    """

    kind: ClassVar[ArtifactKind] = "media-derivative"
    target: Target


@dataclass(frozen=True, slots=True)
class MediaVariantRef:
    """One media variant: ``media/preprocess/<run_id>/``, a file per entry camera."""

    kind: ClassVar[ArtifactKind] = "media-variant"
    run_id: str


type ArtifactRef = (
    FeatureRunRef
    | TracksVariantRef
    | LabelsVariantRef
    | LabelSeriesRef
    | TrackerRunRef
    | FrameRunRef
    | FramePredictionsRef
    | PredictionScoreRef
    | FrameSelectionRef
    | TrainedModelRef
    | PreparedDatasetRef
    | MediaDerivativeRef
    | MediaVariantRef
)


def artifact_label(ref: ArtifactRef) -> str:
    """Name an artifact by its kind and identifiers, as a refusal lists it."""
    return " ".join([ref.kind, *(str(value) for value in astuple(ref))])


# --- the record ---------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ArtifactRecord[KeyT]:
    """Everything the inventory knows about one artifact.

    Generic in the coverage key so the per-kind difference is in the type rather
    than in a comment. ``orphan_rows`` and ``orphan_files`` are kept apart
    because they mean opposite things: a row with no file is damage, a file with
    no row is the ordinary state of a run still writing.
    """

    ref: ArtifactRef
    name: str
    """A human-facing name: the feature storage, the label kind, the op kind."""
    run_id: str
    """Empty for a media derivative, which has no addressing run identifier."""
    coverage: Coverage[KeyT]
    status: ArtifactStatus
    run_root: Path | None = None
    """Where the outputs live, or ``None`` for a kind with no run directory."""
    index_path: Path | None = None
    params: RunParams | None = None
    params_state: ParamsState = "absent"
    rows: frozenset[KeyT] = frozenset()
    """What the index says this run holds, as against what disk holds."""
    orphan_rows: frozenset[KeyT] = frozenset()
    orphan_files: frozenset[KeyT] = frozenset()
    unfinished_rows: frozenset[KeyT] = frozenset()
    """The rows that record no finish, filled for a run index keyed by row.

    A run writes a key's file before it marks the key's row finished. A reader
    that reuses only finished rows counts such a key as unwritten. Every other
    kind leaves it empty.
    """
    drift: tuple[Entry, ...] = ()
    """Entries whose recorded source composition no longer matches the present.

    Complete and loadable, but superseded. Reported rather than refused: a
    drifted run is exactly what a comparison across revisions needs.
    """
    refit: FitDrift | None = None
    """What changed under the run's fit, set when the fit's inputs have drifted.

    The run's rows then read as drifted whole, because a fit written again
    recomputes every entry it is asked for.
    """
    identity_scheme: str = ""
    started_at: str = ""
    finished_at: str = ""
    ended: bool = False
    """Whether every attempt that named this run has ended, read from the run-logs.

    Read only for a feature run that has no finish and holds a file without an
    index row, the one case whose status it decides, and ``False`` for every other
    artifact. A run with no attempt in the run-logs has not ended.
    """
    upstreams: tuple[str, ...] = ()
    extra: dict[str, frozenset[str]] = field(default_factory=dict)
    """Per-kind detail with nowhere else to live, e.g. transcode's two remedies.

    Deliberately narrow and deliberately named as an exception: anything a second
    kind needs becomes a field.
    """
    link_id: str = ""
    """The link of the dataset that holds the artifact for the reading dataset.

    ``""`` when the reading dataset holds the artifact's run directory, or holds
    the artifact at all for a kind without one. Otherwise ``run_root`` is the
    linked dataset's.
    """
    linked_only: frozenset[KeyT] = frozenset()
    """The present keys that only a linked dataset holds.

    Filled for a feature run, a tracks variant and a frame run. Empty for every
    other kind and for an artifact no link adds to.
    """
    camera: str = ""
    """The camera that every row of a tracks variant or a tracker run names.

    ``""`` when the rows name no camera, name different ones, or mix a named one
    with a blank, and for every other kind.
    """


def shared_camera(cells: Iterable[str]) -> str:
    """Return the camera that every one of *cells* names, else ``""``."""
    named = set(cells)
    return named.pop() if len(named) == 1 else ""


@dataclass(frozen=True, slots=True)
class CamerasUnknown:
    """A multi-camera entry with tracker or ``infer-*`` rows of unknown camera.

    Attributes:
        group: The entry's group.
        sequence: The entry's sequence.
        variants: The tracks variants of those rows, sorted.
        resolved: Whether every camera of the entry is tracked again by the
            recipe of each of those variants, at its version or a later one.
    """

    group: str
    sequence: str
    variants: tuple[str, ...]
    resolved: bool


type EntryRecord = ArtifactRecord[Entry]
type CameraRecord = ArtifactRecord[CameraEntry]
type UnitRecord = ArtifactRecord[str]
type AnyRecord = EntryRecord | CameraRecord | UnitRecord


# --- status, decided in exactly one place -------------------------------------


def classify(
    *,
    satisfied: bool,
    any_covered: bool,
    orphan_rows: bool,
    orphan_files: bool,
    drifted: bool,
    finished: bool,
    ended: bool = False,
) -> ArtifactStatus:
    """The one place an artifact's status is decided.

    Takes facts rather than the record, so the rule is readable as a rule and
    every caller reaches the same verdict from the same evidence.

    Precedence, highest first:

    1. ``inconsistent`` -- the index and the files disagree. **Except** while the
       run is unfinished and may still be writing: outputs are written before their
       index rows, so files ahead of rows is what a run in progress looks like, and
       calling that damage would make every live run red. A run that ended without
       recording a finish has no writer left to catch its rows up, so its files
       ahead of rows are damage.
    2. ``complete-but-drifted`` -- satisfied, but a source moved underneath it.
       Superseded is not invalid.
    3. ``complete``.
    4. ``partial`` -- some of it is here and some is not. Its own value rather
       than folded into ``absent``, because "nothing has run" and "89 of 90" call
       for different actions and reporting the second as the first is a lie a
       coverage bar cannot recover from.
    5. ``absent``.

    Args:
        satisfied: Whether coverage answers for everything wanted.
        any_covered: Whether it answers for anything wanted.
        orphan_rows: Whether the index names entries disk does not hold.
        orphan_files: Whether disk holds entries the index does not name.
        drifted: Whether any recorded source composition has moved.
        finished: Whether the run recorded a finish. An unfinished run is
            expected to have files ahead of rows.
        ended: Whether no attempt of an unfinished run may still be writing.

    Returns:
        The status, which is never stored anywhere.
    """
    if orphan_rows or (orphan_files and (finished or ended)):
        return "inconsistent"
    if satisfied and drifted:
        return "complete-but-drifted"
    if satisfied:
        return "complete"
    if any_covered:
        return "partial"
    return "absent"


class _StatusFacts(Protocol):
    """The facts of a record that its status reads, whatever its coverage key."""

    @property
    def orphan_rows(self) -> frozenset[object]: ...

    @property
    def orphan_files(self) -> frozenset[object]: ...

    @property
    def drift(self) -> tuple[Entry, ...]: ...

    @property
    def finished_at(self) -> str: ...

    @property
    def ended(self) -> bool: ...


def reclassify[KeyT](record: _StatusFacts, coverage: Coverage[KeyT]) -> ArtifactStatus:
    """Return *record*'s status measured over *coverage*, another target's coverage.

    A record's status is measured against the target its scan was given. A plan
    measuring a step against the entries it asked for, or a narrowed read of an
    unscoped inventory, measures the same artifact against another target. The
    orphans, the drift and the finish come from the record, and only the
    coverage changes.

    Args:
        record: The artifact as the inventory read it.
        coverage: The artifact's coverage of the other target.

    Returns:
        The status, through :func:`classify`.
    """
    return classify(
        satisfied=coverage.is_satisfied,
        any_covered=bool(coverage.covered) or coverage.covers_all,
        orphan_rows=bool(record.orphan_rows),
        orphan_files=bool(record.orphan_files),
        drifted=bool(record.drift),
        finished=bool(record.finished_at),
        ended=record.ended,
    )


# --- the inventory ------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class InventoryScope:
    """What an inventory was asked about, recorded so its answers can be read.

    ``selector`` narrows what counts as wanted. An unset one covers the whole
    dataset, and ``Scope(entries=[])`` covers none. ``tracks_run_id`` decides
    which tracks variant defines the entry universe, and it is not decoration:
    measuring a variant-pinned run against every entry in the index makes it
    read permanently incomplete, which is the same shape of wrong answer the
    transcode case is.
    """

    kinds: frozenset[ArtifactKind]
    selector: Scope = field(default_factory=Scope)
    tracks_run_id: str | None = None


@dataclass(frozen=True, slots=True)
class DatasetInventory:
    """What one dataset holds, as read at one moment.

    A cache and never a source of truth: the ``index.csv`` files and the files
    themselves are that, and this is a view over them. Stale is safe here -- a
    stale view causes redundant or delayed work, never wrong work -- which is why
    it is never written anywhere it could be mistaken for the record.
    """

    dataset_root: Path
    scope: InventoryScope
    records: tuple[AnyRecord, ...] = ()
    unavailable_kinds: frozenset[ArtifactKind] = frozenset()
    """Kinds that were asked for and have no contributor registered.

    Never silently empty and never an error: a caller importing only
    ``mosaic.core`` has not imported the modules that register the ops half, and
    reporting zero tracker runs would be a wrong answer rather than a missing one.
    """
    errors: tuple[str, ...] = ()
    untracked_cameras: frozenset[CameraEntry] = frozenset()
    """Each camera of a multi-camera entry that no tracker or ``infer-*`` row names.

    Read when the ``tracks-variant`` kind is, and narrowed by the scope's entries.
    """
    cameras_unknown: tuple[CamerasUnknown, ...] = ()
    """Each multi-camera entry with a tracker or ``infer-*`` row of unknown camera.

    Read and narrowed as :attr:`untracked_cameras` is, and ordered by entry.
    """

    def of_kind(self, kind: ArtifactKind) -> tuple[AnyRecord, ...]:
        """Every record of one kind, in the order they were scanned."""
        return tuple(record for record in self.records if record.ref.kind == kind)

    def record(self, ref: ArtifactRef) -> AnyRecord | None:
        """The record for *ref*, or ``None`` when the dataset holds no such artifact."""
        for record in self.records:
            if record.ref == ref:
                return record
        return None

    @overload
    def coverage(
        self,
        ref: FeatureRunRef
        | TracksVariantRef
        | LabelsVariantRef
        | TrackerRunRef
        | FrameSelectionRef,
    ) -> Coverage[Entry]: ...

    @overload
    def coverage(
        self, ref: FrameRunRef | FramePredictionsRef | MediaVariantRef
    ) -> Coverage[CameraEntry]: ...

    @overload
    def coverage(
        self, ref: TrainedModelRef | PredictionScoreRef | MediaDerivativeRef
    ) -> Coverage[str]: ...

    def coverage(
        self, ref: ArtifactRef
    ) -> Coverage[Entry] | Coverage[CameraEntry] | Coverage[str]:
        """What *ref* covers. **Never raises.**

        An artifact the dataset does not hold answers with empty coverage rather
        than a ``KeyError``, which is what makes absence something a caller can
        act on instead of something it has to guard every lookup against.
        """
        found = self.record(ref)
        if found is None:
            return Coverage[Entry](target=frozenset(), present=frozenset())
        return found.coverage

    @overload
    def rows(
        self,
        ref: FeatureRunRef
        | TracksVariantRef
        | LabelsVariantRef
        | TrackerRunRef
        | FrameSelectionRef,
    ) -> frozenset[Entry]: ...

    @overload
    def rows(
        self, ref: FrameRunRef | FramePredictionsRef | MediaVariantRef
    ) -> frozenset[CameraEntry]: ...

    @overload
    def rows(
        self, ref: TrainedModelRef | PredictionScoreRef | MediaDerivativeRef
    ) -> frozenset[str]: ...

    def rows(
        self, ref: ArtifactRef
    ) -> frozenset[Entry] | frozenset[CameraEntry] | frozenset[str]:
        """The keys that *ref*'s index rows name, typed by *ref*'s kind.

        A key appears whether or not its file exists. An artifact the dataset
        does not hold names none.
        """
        found = self.record(ref)
        return frozenset() if found is None else found.rows

    def status(self, ref: ArtifactRef) -> ArtifactStatus:
        """*ref*'s status, ``absent`` when the dataset holds no such artifact."""
        found = self.record(ref)
        return "absent" if found is None else found.status
