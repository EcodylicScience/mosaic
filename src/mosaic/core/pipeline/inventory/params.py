"""The one reader of a feature run's ``params.json``.

Three parsers read this document before this module, each shaped for its own
caller and none of them public: a typed pydantic model in ``reconcile_features``
that read every key, and two raw ``json.loads`` walks -- in ``provenance`` and in
``track_universe`` -- that read ``_resolved`` and nothing else. Three readers of
one document is three answers about what it says, and two of them had already
drifted apart on a case that matters (see :meth:`RunParams.consumed_run_ids`).

**Absent and unreadable are different answers.** The parser this replaces
returned ``None`` for both, so "this run predates provenance" and "this file is
corrupt" arrived identically and were reported with one message naming both.
:func:`read_run_params` distinguishes them, which is what lets an inventory say
``params: unknown`` rather than presenting an empty dict as the run's params.
The distinction is real rather than pedantic: the write sits inside a bare
``except Exception`` that prints and continues, so a run root can legitimately
exist with no sidecar at all.

**A block that cannot be read is dropped, never fatal.** The two raw walks
tolerated a document whose ``_resolved`` was valid and whose other keys were
junk, because they never looked at the other keys; validating the whole document
strictly would have silently emptied both provenance walks on such a file. So
:func:`read_run_params` validates, removes whatever the errors blame, and
validates again, until the document reads or nothing more can be removed. The
piece removed is the deepest one the error addresses, so one malformed
``_resolved`` entry costs that entry rather than the block. Nothing here raises
on content.

The removal is driven by pydantic's own error locations rather than a table of
which key should hold what: a table is a second statement of the schema, and it
drifts from the fields silently.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
)

from mosaic.core.filter_bounds import TimeWindow
from mosaic.core.helpers import make_entry_key
from mosaic.core.narrowing import is_str_mapping
from mosaic.core.pipeline._utils import LabelRevisionTerm
from mosaic.core.pipeline._views import is_view_edge, view_camera
from mosaic.core.pipeline.definitions.sidecar import DefinitionRef
from mosaic.core.pipeline.definitions.store import MODEL_FIELD
from mosaic.core.pipeline.input_join import InputJoin
from mosaic.core.pipeline.run_params_document import (
    JSON_DOCUMENT,
    RUN_PARAMS_NAME,
    ScopeCells,
    read_document_tolerantly,
)
from mosaic.core.pipeline.param_runs import RunReference
from mosaic.core.spaces import TrackSpace, is_track_space
from mosaic.core.pipeline.index import (
    DatasetRoots,
    FitReference,
    feature_index_path,
    feature_run_file,
    feature_run_root,
)
from mosaic.core.pipeline.generations import IndexGenerationStale
from mosaic.core.pipeline.verified_view import VerifiedView, process_view

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.core.pipeline.behavior_reads import BehaviorCompositionRead
    from mosaic.core.pipeline.tag_reads import TagCompositionRead

__all__ = [
    "BehaviorReadRecord",
    "InputSource",
    "ParamsState",
    "ResolvedRef",
    "RunKey",
    "RunParams",
    "RunParamsRead",
    "RunParamsReader",
    "ScopeBlock",
    "TagReadRecord",
    "REPORT_MAX_CHARS",
    "ReportTooLarge",
    "TracksVariantWalk",
    "features_roots",
    "linked_run_params",
    "linked_run_root",
    "named_references",
    "parse_run_params",
    "read_linked_run_params",
    "read_linked_run_report",
    "read_run_params",
    "read_run_report",
    "run_key_of",
    "run_tracks_variants",
    "upstream_runs",
]

ParamsState = Literal["present", "absent", "unreadable"]
"""Whether a run's sidecar was read, was never written, or could not be parsed."""

TRACKS_EDGE: Final = "inputs[tracks]"
"""The synthetic ``_resolved`` edge naming the tracks variants a run consumed."""

LABELS_EDGE: Final = "inputs[labels]"
"""The synthetic ``_resolved`` edge naming the label variants a run consumed."""

type RunKey = tuple[str, str]
"""A feature run: its storage directory and its run id."""

type InputSource = Literal["tracks"] | RunKey
"""One input of a feature run: the tracks tables, or the feature run it read."""

type RunParamsReader = Callable[[RunKey], RunParams | None]
"""Reads one run's params, ``None`` for a run whose ``params.json`` is absent."""


class ResolvedRef(BaseModel):
    """One ``_resolved`` entry: which concrete upstream a reference pinned to.

    ``run_id`` is ``None`` when the document recorded a JSON ``null``, and ``""``
    when it recorded an unlabelled variant. The two are not the same thing and
    are not collapsed -- see :meth:`RunParams.consumed_run_ids`.
    """

    model_config = ConfigDict(extra="ignore")

    where: str = ""
    feature: str = ""
    run_id: str | None = None
    series: str | None = None
    key: str | None = None
    origin_uuid: str | None = None
    revision: int | None = None
    digest: str | None = None
    payload_digest: str | None = None
    """The six fields from ``series`` on are set on the entry of a label series
    revision the run read, and ``None`` on every other entry."""


class TagReadRecord(BaseModel):
    """The tag revision a run read: its ``_scope.tag_read`` block.

    Attributes:
        sequence_tags: The sequence tags the run named, sorted and once each.
        origin_uuid: The manifest uuid of the dataset that saved the revision, or
            of the dataset a table not yet written was for.
        revision: The revision's number, ``None`` for a table that was not
            written.
    """

    model_config = ConfigDict(extra="ignore")

    sequence_tags: list[str] = Field(default_factory=list)
    origin_uuid: str = ""
    revision: int | None = None


class BehaviorReadRecord(BaseModel):
    """What a run read of one behavior revision through one labels source.

    One record is written for each revision and source that reads it, in
    ``_scope.behavior_reads``. It carries the source's controls as the run read them,
    because ``_params`` drops the source's ``revisions`` and ``categories`` and a
    status read rebuilds the run's cell from ``params.json`` alone.

    Attributes:
        key: The scoring's key in the ``behavior`` series.
        origin_uuid: The manifest uuid of the dataset that saved the revision, or of
            the dataset a payload not yet written was for.
        revision: The revision's number, ``None`` for a payload that was not
            written.
        categories: The ids of the categories the run read, ascending: the source's
            selection resolved against the revision's ethogram and narrowed by the
            reading, the ids read for their name alone included.
        label_format: The reading the run took.
        tracks_run_id: The tracks variant whose links name the objects.
        remap: The source's ``remap``, or ``None``.
        mask: The source's ``mask``, or ``None``.
        behavior: The source's ``behavior``, or ``None``.
    """

    model_config = ConfigDict(extra="ignore")

    key: str
    origin_uuid: str = ""
    revision: int | None = None
    categories: list[int] = Field(default_factory=list)
    label_format: Literal["individual_pair_v1", "multi_label_v1"] = "individual_pair_v1"
    tracks_run_id: str = ""
    remap: dict[int, int] | None = None
    mask: list[int] | None = None
    behavior: str | None = None


class ScopeBlock(ScopeCells):
    """The ``_scope`` block: the invocation's resolved scope and compositions.

    ``entries`` is the scope of the latest invocation. ``asked`` is the union of
    the resolved entries of every invocation of the run, and ``None`` in a file
    written before the key existed. ``asked_all`` records that an invocation of
    a scope-free run asked for every entry of the dataset, including entries
    added later. An invocation without a selector asks for every entry, and so
    does a recipe step that neither its request nor a step scope narrows.
    ``stacks_inputs`` records that the run read its inputs as runs over
    disjoint entries rather than over the entries they all hold, and is
    ``None`` in a file written before the key existed. ``tag_read`` records the
    tag revision a run that reads tags read, and is ``None`` for any other run.
    ``labels_content`` records the digests of the authored label files the run
    read, and is empty for a run that read none. ``behavior_reads`` records what the
    run read of each behavior revision, and is empty for a run that read none.
    """

    scope_dependent: bool = False
    consumed_roots: list[str] = Field(default_factory=list)
    stacks_inputs: bool | None = None
    compositions: dict[str, dict[str, str]] = Field(default_factory=dict)
    tag_read: TagReadRecord | None = None
    labels_content: list[str] = Field(default_factory=list)
    behavior_reads: list[BehaviorReadRecord] = Field(default_factory=list)


class RunParams(BaseModel):
    """A feature run's recorded ``params.json``, typed.

    Read through a model rather than raw ``json.loads`` navigation, which keeps
    the ``Any``/``Unknown`` that untyped JSON access spreads out of every caller.
    ``extra="ignore"``, so a file written by a later scheme with new keys reads
    here unchanged.

    This is **provenance, never the digest**. Nothing on it is hashed, and
    ``compute_run_id`` builds its own payload and is the only hash site.
    Reconstructing an identity from these fields would add a second.
    """

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    params: dict[str, object] = Field(default_factory=dict, alias="_params")
    inputs: list[object] = Field(default_factory=list, alias="_inputs")
    frame_range: list[object] = Field(default_factory=list, alias="_frame_range")
    overlap_frames: int = Field(0, alias="_overlap_frames")
    time_range: list[object] = Field(default_factory=list, alias="_time_range")
    join: InputJoin | None = Field(None, alias="_join")
    """The step's declared merge, ``None`` for the undeclared one and for a file
    written before the key existed."""
    scope: ScopeBlock = Field(default_factory=ScopeBlock, alias="_scope")
    resolved: list[ResolvedRef] = Field(default_factory=list, alias="_resolved")
    execution_id: str = Field("", alias="_execution_id")
    mosaic_version: str = Field("", alias="_mosaic_version")
    definition: DefinitionRef | None = Field(None, alias="_definition")
    """The feature definition that wrote the run, ``None`` for a built-in."""
    fit_references_record: list[FitReference] | None = Field(
        None, alias="_fit_references"
    )
    """The fits the run read, ``None`` for a file written before the record."""
    run_references_record: list[RunReference] = Field(
        default_factory=list, alias="_run_references"
    )
    """The runs whose tables a definition's params name."""
    output_space_record: str | None = Field(None, alias="_output_track_space")
    """The track space the run's output is in when that differs from its input's,
    ``None`` when the output keeps the space of its input and for a file written
    before the key existed. Typed as text, so a space a later release adds costs
    this one answer rather than the whole document."""

    output_frame_camera: str | None = Field(None, alias="_output_frame_camera")
    """The camera on whose frames a run over views wrote its rows, ``None`` for any
    other run."""

    @property
    def output_track_space(self) -> TrackSpace | None:
        """The recorded space of the run's output, ``None`` when it records none.

        ``None`` means the output is in the space of its input, that the file
        predates the key, or that the record names a space this release does not
        know (:attr:`records_unknown_output_space`).
        """
        record = self.output_space_record
        return record if is_track_space(record) else None

    @property
    def records_unknown_output_space(self) -> bool:
        """Whether the file records a space this release does not know.

        Written by a later release. The output is in a unit this release cannot
        name, so a reader must neither take it for its input's space nor follow
        its inputs.
        """
        record = self.output_space_record
        return record is not None and not is_track_space(record)

    @property
    def records_output_space(self) -> bool:
        """Whether the file carried ``_output_track_space`` at all.

        ``run_feature`` writes the key for every run, ``null`` for one whose output
        keeps its input's space. An absent key dates the file to before the record
        existed: the run may have changed the unit of its positions and said
        nothing, which a run that states ``null`` did not.
        """
        return "output_space_record" in self.model_fields_set

    @property
    def records_resolutions(self) -> bool:
        """Whether the file carried a ``_resolved`` block at all.

        ``run_feature`` writes the key unconditionally, empty list included, so
        an absent one dates the file to before the block existed rather than
        saying the run resolved nothing. The distinction is load-bearing and the
        default erases it: both spellings arrive here as ``[]``.
        """
        return "resolved" in self.model_fields_set

    def frames(self) -> tuple[int | None, int | None]:
        """The recorded ``(frame_start, frame_end)``, or ``(None, None)``.

        Coerced here rather than typed on the field, so a garbage
        ``_frame_range`` costs this one answer instead of the whole document.
        """
        if len(self.frame_range) != 2:
            return None, None
        start, end = self.frame_range
        return (
            start if isinstance(start, int) else None,
            end if isinstance(end, int) else None,
        )

    def time_window(self) -> TimeWindow:
        """The recorded window of ``time`` in seconds, open when none is recorded.

        A document written before time windows were hashed as seconds records
        none, and its ``_frame_range`` already holds what its time filter became.
        """
        if len(self.time_range) != 2:
            return TimeWindow()
        start, end = self.time_range
        return TimeWindow(
            float(start) if isinstance(start, (int, float)) else None,
            float(end) if isinstance(end, (int, float)) else None,
        )

    def entry_scope(self) -> set[tuple[str, str]]:
        """The ``(group, sequence)`` pairs this invocation's scope covered."""
        return self.scope.entry_scope()

    def asked_scope(self) -> set[tuple[str, str]]:
        """The ``(group, sequence)`` pairs every invocation of this run asked for.

        A file written before ``asked`` existed returns :meth:`entry_scope`, the
        latest invocation's scope.
        """
        return self.scope.asked_scope()

    def entry_compositions(
        self, entries: set[tuple[str, str]]
    ) -> dict[tuple[str, str], dict[str, str]]:
        """Rebuild ``ResolvedScope.compositions`` from the recorded ``_scope`` block.

        The block is keyed by ``make_entry_key(group, sequence)``; *entries*
        gives the inverse map back to the tuple ``ResolvedScope`` wants, so no
        key parsing is needed.
        """
        by_key = {make_entry_key(group, seq): (group, seq) for (group, seq) in entries}
        out: dict[tuple[str, str], dict[str, str]] = {}
        for entry_key, per_root in self.scope.compositions.items():
            entry = by_key.get(entry_key)
            if entry is not None:
                out[entry] = dict(per_root)
        return out

    def tag_composition_read(self) -> TagCompositionRead | None:
        """What a status read digests the run's ``tags`` cells over.

        The sequence tags the run read, over the latest revision of the origin it
        read: the reference names the recorded origin and no number. On a dataset
        with several origins the latest revision without an origin is ambiguous,
        and the origin keeps the comparison to the series the run read.

        Returns:
            The read, or ``None`` for a run that records no tag read.
        """
        from mosaic.core.pipeline.label_series import TAG_TABLE_KEY, LabelRevisionRef
        from mosaic.core.pipeline.tag_reads import TagCompositionRead

        recorded = self.scope.tag_read
        if recorded is None:
            return None
        return TagCompositionRead(
            sequence_tags=tuple(recorded.sequence_tags),
            revision=LabelRevisionRef(
                key=TAG_TABLE_KEY, origin_uuid=recorded.origin_uuid
            ),
        )

    def behavior_composition_read(self) -> BehaviorCompositionRead | None:
        """What a status read digests the run's ``behavior`` cells over.

        The recorded reads, each over the latest revision of the origin it read.

        Returns:
            The read, or ``None`` for a run that records no behavior read.
        """
        from mosaic.core.pipeline.behavior_reads import BehaviorCompositionRead

        if not self.scope.behavior_reads:
            return None
        return BehaviorCompositionRead(records=tuple(self.scope.behavior_reads))

    def variant_ids(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """The recorded ``(tracks, labels)`` variant ids, in document order.

        ``compute_run_id`` reads these off ``ResolvedScope``; the document
        records them as synthetic ``inputs[tracks]`` / ``inputs[labels]``
        entries in ``_resolved``, because they are ``ResolvedScope`` terms
        rather than ``_inputs`` fields.
        """
        tracks = [
            r.run_id for r in self.resolved if r.where == TRACKS_EDGE and r.run_id
        ]
        labels = [
            r.run_id for r in self.resolved if r.where == LABELS_EDGE and r.run_id
        ]
        return tuple(tracks), tuple(labels)

    def label_revisions(self) -> tuple[LabelRevisionTerm, ...]:
        """The label series revisions the run read, as its identity replays them.

        An entry that lacks any of the six fields is not a term and is skipped.
        """
        terms: list[LabelRevisionTerm] = []
        for ref in self.resolved:
            if (
                ref.series is None
                or ref.key is None
                or ref.origin_uuid is None
                or ref.revision is None
                or ref.digest is None
                or ref.payload_digest is None
            ):
                continue
            terms.append(
                LabelRevisionTerm(
                    series=ref.series,
                    origin_uuid=ref.origin_uuid,
                    key=ref.key,
                    digest=ref.digest,
                    revision=ref.revision,
                    payload_digest=ref.payload_digest,
                )
            )
        return tuple(terms)

    def consumed_variants(self, where: str = TRACKS_EDGE) -> frozenset[str]:
        """Named upstream variants on edge *where*.

        A falsy ``run_id`` is **dropped**: this answers a blast-radius question,
        and an unnamed variant is not a member of one.

        Deliberately not the same rule as :meth:`consumed_run_ids`. The two
        differ on exactly one case and both spellings are correct for their own
        caller, so they are two named methods rather than one with a flag.
        """
        return frozenset(
            ref.run_id for ref in self.resolved if ref.where == where and ref.run_id
        )

    def consumed_run_ids(self) -> frozenset[str]:
        """Every upstream run identifier this run read, tracks and features alike.

        **An empty ``run_id`` on a tracks edge is kept**, where
        :meth:`consumed_variants` drops it. That empty string names the
        *unlabelled* tracks variant -- every table written before variants
        existed -- and it is a real upstream. Dropped, such a run looks as though
        it consumed no tracks at all, so it never appears as another run's
        upstream and reads as a leaf of its chain forever.

        A JSON ``null`` is a different thing and is skipped: it records a
        reference that was never pinned, not a reference to the unlabelled
        variant.
        """
        return frozenset(
            ref.run_id
            for ref in self.resolved
            if ref.run_id is not None and (ref.run_id or ref.where == TRACKS_EDGE)
        )

    def consumed_tracks_variants(self) -> frozenset[str]:
        """The tracks variants on this run's tracks edge.

        The rule of :meth:`consumed_run_ids` for the tracks edge: an empty
        ``run_id`` is kept as the unlabeled variant, and a JSON ``null`` is
        skipped. ``run_feature`` records labeled variants only, so a run over the
        unlabeled tables alone records none.
        """
        return frozenset(
            ref.run_id
            for ref in self.resolved
            if ref.where == TRACKS_EDGE and ref.run_id is not None
        )

    def input_sources(self) -> tuple[InputSource, ...]:
        """The run's inputs in input order, each ``"tracks"`` or the feature run it read.

        A feature input's run is the ``inputs[<i>]`` pin of ``_resolved`` when the
        file records one, else the run id ``_inputs`` names, else ``""``. A run
        without ``_inputs`` answers for its views (:meth:`reads_views`): the run of
        each ``views[<camera>]`` entry of ``_resolved`` in recorded order, or one
        ``"tracks"`` for views over variants.
        """
        if not self.inputs:
            return self._view_sources()
        pins = {ref.where: ref.run_id for ref in self.resolved if ref.run_id}
        sources: list[InputSource] = []
        for position, item in enumerate(self.inputs):
            if item == "tracks":
                sources.append("tracks")
                continue
            named = _named_run(item)
            if named is None:
                continue
            feature, run_id = named
            sources.append((feature, pins.get(f"inputs[{position}]") or run_id))
        return tuple(sources)

    def reads_views(self) -> bool:
        """Whether the run read one table per camera, over runs or over variants."""
        return not self.inputs and bool(self._view_sources())

    def view_cameras(self) -> frozenset[str]:
        """The cameras that the recorded mapping of a views run names.

        The keys of the mapping (:meth:`reads_views`), over runs or over variants,
        and none for any other run.
        """
        if self.inputs:
            return frozenset()
        over_runs = frozenset(
            view_camera(ref.where) for ref in self.resolved if is_view_edge(ref.where)
        )
        return over_runs or frozenset(camera for camera, _ in self.variant_views())

    def _view_sources(self) -> tuple[InputSource, ...]:
        """The sources of the views of a run without ``_inputs``, empty without views.

        Views over variants are a top-level param that maps two or more names to
        tracks variants on the run's tracks edge. A run that records a tracks
        variant and no such param has no source.
        """
        runs = tuple(
            (ref.feature, ref.run_id)
            for ref in self.resolved
            if is_view_edge(ref.where) and ref.run_id
        )
        if runs:
            return runs
        return ("tracks",) if self.variant_views() else ()

    def variant_views(self) -> tuple[tuple[str, str], ...]:
        """Each camera of views over variants with its variant, in camera order.

        The cameras are sorted. Views over variants are a top-level param that
        maps two or more names to variants on the run's tracks edge. Empty for
        any other run, one over runs included.
        """
        variants = set(self.consumed_tracks_variants())
        for value in self.params.values():
            if not is_str_mapping(value) or len(value) < 2:
                continue
            views = [
                (camera, variant)
                for camera, variant in value.items()
                if isinstance(variant, str) and variant in variants
            ]
            if len(views) == len(value):
                return tuple(sorted(views))
        return ()

    def input_runs(self) -> tuple[RunKey, ...]:
        """The feature runs that :meth:`input_sources` names with a run id.

        The runs whose output this run read as data, unlike
        :meth:`upstream_references`, which also names the fits and references
        that its params read.
        """
        return tuple(
            source
            for source in self.input_sources()
            if isinstance(source, tuple) and source[1]
        )

    def fit_references(self) -> tuple[FitReference, ...]:
        """The pinned fits the run read, as its ``_fit_references`` names them.

        ``run_feature`` pinned each reference before it wrote the file, and the
        record names each fit's run id. A file without the record names the fit
        of its recorded ``_params.model`` alone, the one reference its writer
        recorded a digest for.

        Returns:
            The references in recorded order, and none for a file that records
            no fit.
        """
        if self.fit_references_record is not None:
            return tuple(self.fit_references_record)
        model = self.params.get(MODEL_FIELD)
        if not is_str_mapping(model):
            return ()
        feature = model.get("feature")
        run_id = model.get("run_id")
        if not isinstance(feature, str) or not feature:
            return ()
        if not isinstance(run_id, str) or not run_id:
            return ()
        pattern = model.get("pattern")
        return (
            FitReference(
                field=MODEL_FIELD,
                feature=feature,
                run_id=run_id,
                pattern=pattern if isinstance(pattern, str) else None,
            ),
        )

    def run_references(self) -> tuple[RunReference, ...]:
        """The runs a definition's params name, as ``_run_references`` records them.

        Returns:
            The references sorted by field, and none for a file without the key.
        """
        return tuple(self.run_references_record)

    def upstream_references(self) -> tuple[frozenset[RunKey], frozenset[str]]:
        """The feature runs this run read, as ``(pairs, storages)``.

        ``pairs`` holds the runs named with a run id, and ``storages`` the
        storages of references without one, which resolve to whichever run of
        the storage is current. A file with ``_resolved`` names them in its
        entries, the tracks and labels edges excluded. A file written before
        ``_resolved`` existed (:attr:`records_resolutions`) names them as the
        :func:`named_references` among its inputs and top-level params.
        """
        if not self.records_resolutions:
            return named_references(
                {
                    **{f"inputs[{i}]": item for i, item in enumerate(self.inputs)},
                    **self.params,
                }
            )
        pairs: set[RunKey] = set()
        storages: set[str] = set()
        for ref in self.resolved:
            if ref.where in (TRACKS_EDGE, LABELS_EDGE) or not ref.feature:
                continue
            if ref.run_id:
                pairs.add((ref.feature, ref.run_id))
            else:
                storages.add(ref.feature)
        return frozenset(pairs), frozenset(storages)


def _named_run(value: object) -> RunKey | None:
    """The ``(feature, run_id)`` that a recorded ``{feature, run_id}`` names."""
    if not is_str_mapping(value):
        return None
    feature = value.get("feature")
    run_id = value.get("run_id")
    if not isinstance(feature, str) or not feature:
        return None
    return feature, run_id if isinstance(run_id, str) else ""


def named_references(
    values: Mapping[str, object],
) -> tuple[frozenset[RunKey], frozenset[str]]:
    """The ``{feature, run_id}`` references among the values of *values*.

    Returns:
        ``(pairs, storages)``: the runs named by references with a run id, and
        the storages of references without one, which resolve to whichever run
        of the storage is current.
    """
    pairs: set[RunKey] = set()
    storages: set[str] = set()
    for value in values.values():
        named = _named_run(value)
        if named is None:
            continue
        if named[1]:
            pairs.add(named)
        else:
            storages.add(named[0])
    return frozenset(pairs), frozenset(storages)


@dataclass(frozen=True, slots=True)
class RunParamsRead:
    """The outcome of reading one run's sidecar: what it said, or why it did not."""

    state: ParamsState
    params: RunParams | None
    error: str = ""

    @property
    def finding(self) -> str:
        """A one-line reason for a report, empty when the document was read.

        Two messages where the parser this replaces had one naming both states,
        because the remedies differ: a missing sidecar is a run that predates
        provenance and cannot be recovered, an unreadable one is a file to look at.
        """
        if self.state == "absent":
            return "params.json is missing"
        if self.state == "unreadable":
            return f"params.json is unreadable: {self.error}"
        return ""


REPORT_MAX_CHARS: Final = 40_000
"""The longest report :func:`read_run_report` returns, in bytes on disk.

The read budget of the MCP server's results, which serves a report whole and
could not narrow a longer one.
"""


class ReportTooLarge(ValueError):
    """A run's report is longer than :data:`REPORT_MAX_CHARS`."""

    def __init__(self, path: Path, size: int) -> None:
        self.path: Path = path
        self.size: int = size
        super().__init__(
            f"the report at {path} holds {size} characters, more than the "
            f"{REPORT_MAX_CHARS} a reader returns"
        )


def _check_report_name(file_name: str) -> None:
    """Raise unless *file_name* is one path component."""
    if not file_name or Path(file_name).name != file_name:
        raise ValueError(f"a report file is one path component, not {file_name!r}")


def read_run_report(run_root: Path, file_name: str) -> JsonValue | None:
    """Read the JSON report a feature run saved as *file_name*, or ``None``.

    A feature that writes a report names its file in a ``report_file`` class
    attribute, as ``evaluate-labels`` names ``metrics.json``. Reads only.

    Args:
        run_root: A run directory, which need not exist.
        file_name: The report's file name inside it, one path component.

    Returns:
        The report, or ``None`` when the run has none.

    Raises:
        ValueError: *file_name* is not one path component, or the file is not
            JSON.
        ReportTooLarge: The file is longer than :data:`REPORT_MAX_CHARS`.
    """
    _check_report_name(file_name)
    path = run_root / file_name
    try:
        size = path.stat().st_size
    except FileNotFoundError:
        return None
    if size > REPORT_MAX_CHARS:
        raise ReportTooLarge(path, size)
    report: JsonValue = JSON_DOCUMENT.validate_json(path.read_text())
    return report


def read_run_params(
    run_root: Path, *, view: VerifiedView | None = None
) -> RunParamsRead:
    """Read ``<run_root>/params.json``.

    A block the model cannot read is dropped and the rest is returned, because
    the two provenance walks this reader replaced only ever looked at
    ``_resolved`` and so tolerated junk elsewhere in the document. Validating
    strictly would have silently emptied both on such a file.

    A run of a tracked feature index has its sidecar checked against the newest
    retained generation record of the index that names it. A file that differs
    from it, or is gone while the record names it, is read as ``unreadable``
    once the visibility limit has passed, and the error names the record's
    generation. A sidecar no record names reads as it is, and so does any read
    inside :func:`~mosaic.core.pipeline.verified_view.display_reads`.

    Args:
        run_root: A run directory, which need not exist.
        view: The verified view that holds the records read of the index, the
            view of this process when ``None``.

    Returns:
        A :class:`RunParamsRead` whose ``state`` distinguishes a sidecar that was
        read, one that was never written, and one that could not be parsed at
        all -- which now means only a document that is not a mapping, or one
        that differs from its generation record.

    Raises:
        ReadNotYetVerified: Inside
            :func:`~mosaic.core.pipeline.verified_view.bounded_reads`, the sidecar
            still differed from its record at the deadline, before the visibility
            limit passed. Nothing else raises.
    """
    path = run_root / RUN_PARAMS_NAME
    index = feature_index_path(features_roots(run_root), run_root.parent.name)
    try:
        body = (process_view() if view is None else view).read_sidecar(
            path, index=index
        )
        text = body.decode("utf-8")
    except FileNotFoundError:
        return RunParamsRead("absent", None)
    except IndexGenerationStale as exc:
        return RunParamsRead("unreadable", None, str(exc))
    except (OSError, UnicodeDecodeError) as exc:
        return RunParamsRead("unreadable", None, str(exc))
    return parse_run_params(text)


def parse_run_params(text: str) -> RunParamsRead:
    """Read the text of a run's ``params.json``. Never raises.

    The body of :func:`read_run_params` over text already in hand, so a writer that
    merges a document over the file it replaces reads it the way every reader does.
    """
    params, reason = read_document_tolerantly(RunParams, text)
    if params is None:
        return RunParamsRead("unreadable", None, reason)
    return RunParamsRead("present", params)


def linked_run_root(ds: Dataset, storage: str, run_id: str) -> Path:
    """The run root that holds a run's ``params.json``, found through the lookup order.

    Args:
        ds: The dataset reading, whose ``features`` lookup order decides.
        storage: The run's feature storage directory.
        run_id: The run.

    Returns:
        That run root, and the run root of *ds* itself when no dataset holds
        the file.
    """
    path = feature_run_file(ds, storage, run_id, RUN_PARAMS_NAME)
    return feature_run_root(ds, storage, run_id) if path is None else path.parent


def read_linked_run_params(ds: Dataset, storage: str, run_id: str) -> RunParamsRead:
    """Read a run's ``params.json`` from the first dataset of the lookup that has it.

    Args:
        ds: The dataset reading, whose ``features`` lookup order decides.
        storage: The run's feature storage directory.
        run_id: The run.

    Returns:
        What :func:`read_run_params` returns for that run root, and an absent
        read when no dataset holds the file.
    """
    return read_run_params(linked_run_root(ds, storage, run_id))


def linked_run_params(ds: Dataset) -> RunParamsReader:
    """The reader of a run walk over *ds*, which finds a run in a linked dataset.

    Args:
        ds: The dataset reading.

    Returns:
        A function giving each run's params as :func:`read_linked_run_params`
        reads them, and ``None`` for a run that no dataset of the lookup holds.
    """

    def read(run: RunKey) -> RunParams | None:
        return read_linked_run_params(ds, *run).params

    return read


def read_linked_run_report(
    ds: Dataset, storage: str, run_id: str, file_name: str
) -> JsonValue | None:
    """Read the report *file_name* of a run from the first dataset that holds it.

    Args:
        ds: The dataset reading, whose ``features`` lookup order decides.
        storage: The run's feature storage directory.
        run_id: The run.
        file_name: The report's file name, one path component.

    Returns:
        The report, or ``None`` when no run root holds it.

    Raises:
        ValueError: *file_name* is not one path component, or the file is not
            JSON.
        ReportTooLarge: The file is longer than :data:`REPORT_MAX_CHARS`.
    """
    _check_report_name(file_name)
    path = feature_run_file(ds, storage, run_id, file_name)
    return None if path is None else read_run_report(path.parent, file_name)


class TracksVariantWalk:
    """The tracks variants that feature runs read, reading each ``params.json`` once.

    A run that reads ``tracks`` records the variants on its tracks edge
    (:data:`TRACKS_EDGE`). A run that reads another feature's output records no
    tracks edge, because its upstream hashed the variant it read. The walk
    follows every other ``_resolved`` entry to that upstream's ``params.json``.
    A run over the unlabeled tables records no tracks edge, because
    ``run_feature`` records only labeled variants, and its walk returns an empty
    set.

    Args:
        ds: The dataset whose ``features`` root contains the runs.
        known: Params already read, keyed by run. A run listed here is not read
            from disk, so a held inventory's records answer for the runs that
            it holds.
        read_params: Reads the params of a run not in *known*, as
            :func:`upstream_runs` takes it. Without one, each is read from the
            ``features`` root of *ds*.
    """

    def __init__(
        self,
        ds: DatasetRoots,
        known: Mapping[RunKey, RunParams | None] | None = None,
        *,
        read_params: RunParamsReader | None = None,
    ) -> None:
        self._ds: DatasetRoots = ds
        self._params: dict[RunKey, RunParams | None] = dict(known or {})
        self._read_params: RunParamsReader | None = read_params

    def __call__(self, storage_name: str, run_id: str) -> frozenset[str] | None:
        """Return the tracks variants that one run read, directly or through its upstreams.

        Args:
            storage_name: The run's feature storage directory.
            run_id: The run.

        Returns:
            The variants, or ``None`` when the answer is unknown: a
            ``params.json`` on the walk is absent or unreadable, or predates the
            ``_resolved`` block (:attr:`RunParams.records_resolutions`).
        """
        variants: set[str] = set()
        start = (storage_name, run_id)
        for _, params in upstream_runs(
            self._ds, [start], self._params, read_params=self._read_params
        ):
            if params is None or not params.records_resolutions:
                return None
            variants.update(params.consumed_tracks_variants())
        return frozenset(variants)


def upstream_runs(
    ds: DatasetRoots,
    starts: Iterable[RunKey],
    cache: dict[RunKey, RunParams | None] | None = None,
    *,
    read_params: RunParamsReader | None = None,
    follow: Callable[[RunParams], Iterable[RunKey]] | None = None,
) -> Iterator[tuple[RunKey, RunParams | None]]:
    """Yield each run of *starts* and every feature run upstream of them, once.

    The starts come first, then their upstreams breadth first, each with the
    params :func:`read_run_params` reads: ``None`` when its ``params.json`` is
    absent or unreadable. A run leads to the runs named in its
    :meth:`RunParams.upstream_references`, in sorted order, and a run whose
    params are ``None`` is yielded and not followed. A step bound to an earlier
    run is that run, because its downstream recorded the bound run's id.

    Args:
        ds: The dataset whose ``features`` root holds the runs.
        starts: The runs to walk from.
        cache: Params already read, read and filled in place, so a caller that
            walks many times reads each ``params.json`` once. Without one the
            call keeps its own.
        read_params: Reads the params of each run not in *cache*, the starts
            included, where a caller holding a dataset passes
            :func:`linked_run_params`. Without one each is read from the
            ``features`` root of *ds*.
        follow: Names the runs that a run leads to, such as
            :meth:`RunParams.input_runs` for the data it read. ``None`` follows
            every upstream reference.

    Yields:
        ``(run, params)`` for each run reached.
    """
    params_of: dict[RunKey, RunParams | None] = {} if cache is None else cache
    seen: set[RunKey] = set()
    pending: deque[RunKey] = deque(starts)
    while pending:
        node = pending.popleft()
        if node in seen:
            continue
        seen.add(node)
        if node not in params_of:
            params_of[node] = (
                read_run_params(feature_run_root(ds, *node)).params
                if read_params is None
                else read_params(node)
            )
        params = params_of[node]
        yield node, params
        if params is None:
            continue
        leads_to = params.upstream_references()[0] if follow is None else follow(params)
        pending.extend(sorted(leads_to))


@dataclass(frozen=True, slots=True)
class _FeaturesRoot:
    """A dataset's ``features`` root, and no other root."""

    features: Path

    def get_root(self, key: str, /) -> Path:
        """Return the ``features`` root, and raise ``KeyError`` for any other."""
        if key != "features":
            raise KeyError(f"only the features root is known here, not {key!r}")
        return self.features


def features_roots(run_root: Path) -> DatasetRoots:
    """The roots of the dataset holding the feature run at *run_root*.

    For a caller that holds a run root and no dataset, such as a feature's
    ``load_state``. The ``features`` root is ``run_root.parent.parent``, and
    every other root raises ``KeyError``.
    """
    return _FeaturesRoot(run_root.parent.parent)


def run_key_of(run_root: Path) -> RunKey:
    """The ``(storage, run_id)`` of the feature run at *run_root*.

    Args:
        run_root: A run directory, ``<features>/<storage>/<run_id>``.
    """
    return run_root.parent.name, run_root.name


def run_tracks_variants(
    ds: DatasetRoots,
    storage_name: str,
    run_id: str,
    *,
    read_params: RunParamsReader | None = None,
) -> frozenset[str] | None:
    """Return the tracks variants that one feature run read, as :class:`TracksVariantWalk` walks them."""
    return TracksVariantWalk(ds, read_params=read_params)(storage_name, run_id)
