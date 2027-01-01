"""One resolution of each labels source, for its lookup and its identity terms.

A feature's params name a labels source in each labels field, and ``load_values``
is handed sources of its own. Resolving a source reads the rows of its kind once,
and answers from that one selection the file of each entry (the lookup a reader
is handed), the recipe variants that enter ``_labels`` and the digest of the
authored files that enters ``_labels_content``. The terms of a run's identity and
the files its readers open therefore come from one read of the index, and an
import between two reads cannot make them disagree.

A source with ``revisions`` reads the ``behavior`` series in place of the index. Its
resolution resolves each revision once, checks its digest once, and answers the
identity term of each revision, the record of what the run read, the entry parts that
the cache check compares and the lookup of one :class:`~mosaic.core.revision_labels.RevisionLabels`
for each entry the run reads, all from that one resolution.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple, TypeGuard

import pandas as pd
from pydantic import BaseModel

from mosaic.core.annotations.behavior_events import (
    BEHAVIOR_SERIES,
    BehaviorEventSet,
    read_behavior_events,
)
from mosaic.core._uncovered_labels import LabeledFrames
from mosaic.core.entry import Entry, make_entry_key
from mosaic.core.pipeline._utils import LabelRevisionTerm, ResolvedScope
from mosaic.core.pipeline.behavior_reads import (
    BehaviorCompositionRead,
    behavior_cell,
    behavior_compositions,
    behavior_root_problem,
    dataset_part,
    entry_part,
    part_digest,
    revision_digest,
)
from mosaic.core.pipeline.inventory.params import BehaviorReadRecord
from mosaic.core.pipeline.label_series import LabelRevisionRef
from mosaic.core.pipeline.label_series_index import (
    LabelSeriesTamperedError,
    SeveralOrigins,
    payload_digest,
    resolve_series_refs,
)
from mosaic.core.pipeline.labels_content import authored_labels_digest
from mosaic.core.pipeline.labels_identity import (
    TRACKS_VARIANT_TERM,
    read_labels_variant,
)
from mosaic.core.pipeline.labels_index import labels_rows, select_label_variant_rows
from mosaic.core.pipeline.loading import reads_multi_label
from mosaic.core.pipeline.manifest import (
    tracks_variants_read,
    upstream_tracks_variants,
)
from mosaic.core.pipeline.ops import IdentityDeferred
from mosaic.core.pipeline.tracks_index import (
    FrameExtents,
    read_frame_extents,
    tracks_rows,
)
from mosaic.core.pipeline.types import (
    DependencyLookup,
    Feature,
    GroundTruthLabelsSource,
    LabelsSource,
)
from mosaic.core.revision_labels import (
    CategoriesRead,
    EntryLosses,
    RevisionLabels,
    categories_read,
    entry_losses,
    parsed_events,
    selected_categories,
)

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

__all__ = [
    "LabelsTerms",
    "ResolvedLabelsSource",
    "RevisionRead",
    "RevisionsSourceRefused",
    "behavior_cells",
    "behavior_cells_now",
    "behavior_payload_entries",
    "behavior_records",
    "is_labels_source",
    "labeled_frames",
    "labels_kinds_read",
    "labels_sources",
    "labels_terms",
    "reads_revisions",
    "recorded_cells_now",
    "resolve_labels_source",
    "resolve_labels_sources",
    "resolve_run_labels",
    "scoring_revisions_read",
    "several_variants_refusal",
]


_ASKED_SHOWN = 3
"""How many of the run's entries a refusal names."""


class RevisionsSourceRefused(ValueError):
    """A source with ``revisions`` is refused, naming the rule and the params field.

    Attributes:
        field: The params field that holds the source, or its place among the label
            sources of a ``load_values`` call.
    """

    def __init__(self, field: str, message: str) -> None:
        super().__init__(message)
        self.field: str = field


@dataclass(frozen=True, eq=False)
class RevisionRead:
    """One revision that a source reads, resolved once.

    Attributes:
        key: The scoring's key.
        origin_uuid: The manifest uuid of the dataset that saved the revision, or of
            the dataset a payload not yet written is for.
        revision: The revision's number, ``None`` for a payload not yet written.
        digest: The digest of the whole payload, measured once at resolution.
        payload: The revision's file, ``None`` for a payload not yet written.
        events: The parsed payload.
        selection: The interval categories the reader learns, ascending.
        read: The categories whose events the run reads.
        dataset_part: The part of what the run reads of the revision that every
            entry shares, in the bytes the identity hashes.
    """

    key: str
    origin_uuid: str
    revision: int | None
    digest: str
    payload: Path | None
    events: BehaviorEventSet
    selection: tuple[int, ...]
    read: CategoriesRead
    dataset_part: bytes

    @cached_property
    def entries(self) -> frozenset[Entry]:
        """The ``(group, sequence)`` of each sequence the payload holds."""
        return frozenset(
            (sequence.group, sequence.sequence) for sequence in self.events.sequences
        )


@dataclass(frozen=True, eq=False)
class ResolvedLabelsSource:
    """What one labels source resolves to, from one selection of its kind's rows.

    The variants and the content digest are read at resolution. The lookup is
    built from the same selected rows the first time it is read, because it
    checks each row's file on disk, which a run's identity does not need.

    A source with ``revisions`` selects no rows. It holds the revisions it resolved
    and, beside the terms and records that the resolution answers, the entry parts
    and the losses, which are built when first read.

    Attributes:
        field: The params field that holds the source.
        source: The source as declared.
        variants: The recipe variants that the source's rows name, or the pinned
            variant alone. Empty when every selected row is authored.
        content: The digest of the authored files among the selected rows, or
            ``None`` when none is authored or a variant is pinned.
        rows: The selected rows, one for each ``(group, sequence)``.
        dataset: The dataset that resolves each row's path.
        reads: The revisions the source reads, in the order it names them.
        terms: The identity term of each revision.
        records: What the run read of each revision, as ``params.json`` records it.
        tracks_variant: The tracks variant whose links name the objects, or ``None``
            when the run's variants are not known yet.
        entries: The entries the lookup answers, ascending.
        run_entries: The entries of the run's scope.
        unavailable: Why the lookup cannot be built, or ``None``.
        label_format: The reading the run takes.
        where: What a refusal of this source names, the feature and the params field
            or the call and the place of the source.
    """

    field: str
    source: LabelsSource[str]
    variants: tuple[str, ...]
    content: str | None
    rows: pd.DataFrame
    dataset: Dataset
    reads: tuple[RevisionRead, ...] = ()
    terms: tuple[LabelRevisionTerm, ...] = ()
    records: tuple[BehaviorReadRecord, ...] = ()
    tracks_variant: str | None = None
    entries: tuple[Entry, ...] = ()
    unavailable: str | None = None
    label_format: Literal["individual_pair_v1", "multi_label_v1"] = "individual_pair_v1"
    run_entries: frozenset[Entry] = frozenset()
    where: str = ""

    @cached_property
    def lookup(self) -> DependencyLookup:
        """The file of each ``(group, sequence)`` of the rows that exists on disk.

        For a source with ``revisions``, the entry of each revision that the run
        reads, as one :class:`~mosaic.core.revision_labels.RevisionLabels`.

        Raises:
            ValueError: A source with ``revisions`` has no file to open: its payload
                was not written, or the tracks variant is not known yet.
        """
        if self.reads:
            return dict(self._revision_labels)
        lookup: DependencyLookup = {}
        for _, row in self.rows.iterrows():
            raw_path = str(row.get("abs_path", ""))
            if not raw_path:
                continue
            path = self.dataset.resolve_path(raw_path)
            if path.exists():
                key = (str(row.get("group", "")), str(row.get("sequence", "")))
                lookup[key] = path
        return lookup

    @cached_property
    def _revision_labels(self) -> Mapping[Entry, RevisionLabels]:
        if self.unavailable is not None:
            raise ValueError(self.unavailable)
        variant = self.tracks_variant
        assert variant is not None
        remap = (
            self.source.remap
            if isinstance(self.source, GroundTruthLabelsSource)
            else None
        )
        found: dict[Entry, RevisionLabels] = {}
        for entry in self.entries:
            owner = self._owner(entry)
            assert owner.payload is not None and owner.revision is not None
            found[entry] = RevisionLabels(
                payload=owner.payload,
                key=owner.key,
                revision=owner.revision,
                digest=owner.digest,
                entry=entry,
                tracks_run_id=variant,
                categories=owner.selection,
                remap=remap,
                label_format=self.label_format,
            )
        return found

    def _owner(self, entry: Entry) -> RevisionRead:
        return next(read for read in self.reads if entry in read.entries)

    def revision_of(self, entry: Entry) -> tuple[str, int]:
        """The ``(key, revision)`` of the revision that answers *entry*.

        Raises:
            ValueError: As :attr:`lookup`.
        """
        if self.unavailable is not None:
            raise ValueError(self.unavailable)
        owner = self._owner(entry)
        assert owner.revision is not None
        return owner.key, owner.revision

    def parts_of(self, entry: Entry) -> tuple[tuple[str, str], ...]:
        """The ``(key, part digest)`` of each revision the source reads, for *entry*.

        A revision that lacks the entry gives the part of no events. Empty while the
        tracks variant is not known.
        """
        variant = self.tracks_variant
        if variant is None:
            return ()
        return tuple(
            (
                read.key,
                part_digest(
                    read.dataset_part,
                    entry_part(read.events, entry, variant, read.read.events),
                ),
            )
            for read in self.reads
        )

    @cached_property
    def losses(self) -> Mapping[Entry, EntryLosses]:
        """What the run leaves out of each entry the lookup answers.

        Counted over the events the run reads, once, from the arrays' own pass.

        Raises:
            ValueError: As :attr:`lookup`.
        """
        labels = self._revision_labels
        return {
            entry: entry_losses(labels[entry], read=self._owner(entry).read)
            for entry in self.entries
        }

    def refuse_empty_lookup(self) -> None:
        """Refuse a source whose revisions hold no sequence of the run's entries.

        The lookup answers no entry, so a run has no labels to read. A notebook read
        refuses nothing here: its frames read as unlabeled.

        Raises:
            ValueError: As above, naming :attr:`where`, each revision's key and
                number and the entries the run asked for.
        """
        if not self.reads or self.entries:
            return
        named = ", ".join(
            f"{read.key!r} revision {read.revision}"
            if read.revision is not None
            else f"{read.key!r} (a payload not written yet)"
            for read in self.reads
        )
        asked = sorted(self.run_entries)
        shown = ", ".join(make_entry_key(*entry) for entry in asked[:_ASKED_SHOWN])
        more = len(asked) - _ASKED_SHOWN
        listed = f"{shown}, and {more} more" if more > 0 else shown
        msg = (
            f"{self.where}: the revisions {named} hold no sequence of the entries "
            f"the run asked for ({len(asked)}: {listed}), so there are no labels to "
            "read. Scope the run to entries the scoring scored"
        )
        raise ValueError(msg)

    def refuse_unlinked_events(self) -> None:
        """Refuse a source whose read events all lack a link in the tracks variant.

        Some entry loses an event to a missing link and no entry maps one, so the
        variant is not the one the scoring was linked to.

        Raises:
            ValueError: As above, naming the variant and ``tracks_run_id``, or as
                :attr:`lookup` when the losses cannot be counted.
        """
        losses = self.losses.values()
        if any(loss.unlinked_events for loss in losses) and not any(
            loss.mapped_events for loss in losses
        ):
            linked = {
                variant
                for read in self.reads
                for sequence in read.events.sequences
                if (sequence.group, sequence.sequence) in self.entries
                for individual in sequence.individuals
                for variant in individual.links
            }
            gone = linked - set(tracks_rows(self.dataset)["run_id"])
            advice: list[str] = []
            if not gone or linked - gone:
                advice.append(
                    "Name the variant the scoring was linked to with tracks_run_id"
                )
            if gone:
                advice.append(
                    f"The revisions link {', '.join(sorted(gone))}, which has no "
                    "tracks here. `mosaic reconcile` may have moved it. Save a new "
                    "revision that links the current id"
                )
            msg = (
                f"{self.where}: no event of the revisions maps to the tracks variant "
                f"{self.tracks_variant}, because no event's individual and partner "
                f"are linked in it. {'. '.join(advice)}"
            )
            raise ValueError(msg)


class LabelsTerms(NamedTuple):
    """The labels terms of one run's identity.

    Attributes:
        variants: The sorted recipe variants of every labels source.
        content: The sorted digests of the authored files of every labels source.
    """

    variants: tuple[str, ...]
    content: tuple[str, ...]


def is_labels_source(value: object) -> TypeGuard[LabelsSource[str]]:
    """Whether *value* is a labels source of a string kind."""
    kind: object = getattr(value, "kind", None)
    return isinstance(value, LabelsSource) and isinstance(kind, str)


def labels_sources(feature: Feature) -> tuple[tuple[str, LabelsSource[str]], ...]:
    """The labels field of *feature*'s params and its source, in field order.

    A field whose source names no kind reads nothing and is left out.
    """
    params = getattr(feature, "params", None)
    if not isinstance(params, BaseModel):
        return ()
    found: list[tuple[str, LabelsSource[str]]] = []
    for field_name in type(params).model_fields:
        value = getattr(params, field_name, None)
        if is_labels_source(value) and value.kind:
            found.append((field_name, value))
    return tuple(found)


def labels_kinds_read(feature: Feature) -> tuple[str, ...]:
    """The label kinds that *feature*'s params read, one for each labels field.

    A kind two fields name is listed twice, in field order. A source with
    ``revisions`` reads the ``behavior`` series and no index, so it is left out.
    """
    return tuple(
        source.kind
        for _, source in labels_sources(feature)
        if not reads_revisions(source)
    )


def reads_revisions(source: LabelsSource[str]) -> bool:
    """Whether *source* reads revisions of the ``behavior`` series."""
    return isinstance(source, GroundTruthLabelsSource) and source.revisions is not None


def labeled_frames(
    resolved: Mapping[str, ResolvedLabelsSource],
) -> dict[Path, LabeledFrames]:
    """The frames that each label file of *resolved* covers, where that is known.

    A conversion that places timed events on tracks records the tracks variant in
    its labels variant, and can label the frames of that table alone. The range of
    a file of any other conversion, of an authored file and of a revision is not
    known, and neither is that of an entry whose extent is unmeasured.
    """
    covered: dict[Path, LabeledFrames] = {}
    for source in resolved.values():
        if source.reads:
            continue
        variants: dict[Path, str | None] = {}
        extents: dict[str, FrameExtents] = {}
        for (group, sequence), found in source.lookup.items():
            path = Path(str(found))
            root = path.parent
            if root not in variants:
                record = read_labels_variant(root)
                placed = (
                    None if record is None else record.params.get(TRACKS_VARIANT_TERM)
                )
                variants[root] = placed if isinstance(placed, str) else None
            variant = variants[root]
            if variant is None:
                continue
            if variant not in extents:
                extents[variant] = read_frame_extents(source.dataset, variant)
            extent = extents[variant].get((group, sequence))
            if extent is not None:
                covered[path] = LabeledFrames(make_entry_key(group, sequence), *extent)
    return covered


def resolve_labels_source(
    ds: Dataset,
    feature: Feature | None,
    field: str,
    source: LabelsSource[str],
    *,
    labels_run_id: str | None = None,
    scope: ResolvedScope | None = None,
    upstream_runs: Sequence[tuple[str, str | None]] = (),
    pinned_tracks_variant: str | None = None,
    scoring_revisions: Mapping[str, int] | None = None,
    scoring_payloads: Mapping[str, bytes] | None = None,
) -> ResolvedLabelsSource:
    """Resolve *source* once, to its lookup and its identity terms.

    The rows of the source's kind are selected with
    :func:`~mosaic.core.pipeline.labels_index.select_label_variant_rows`: an entry
    takes the variant of the nearest dataset that holds a row of it, a labeled
    row supersedes an unlabeled one within that dataset, and two genuine recipes
    raise. The lookup, the variants and the digest all read that selection.

    A non-empty *labels_run_id* is taken as given. The variants then name it
    whether or not its rows exist, so a graph that pins the variant it will
    convert is named before any row of it is written and as it executes. A
    pinned variant is a recipe, whose rows are not authored, so it has no content
    digest.

    A source with ``revisions`` reads the ``behavior`` series. Each reference reads
    its own ``revision``, else the revision of *scoring_revisions* for its key, else
    the payload of *scoring_payloads* for its key, which stands in for a revision not
    written yet, else the latest indexed one. Each digest is measured once, here. The
    answer holds one :class:`~mosaic.core.pipeline._utils.LabelRevisionTerm`
    for each revision, the records of what the run read and a lookup of the entries
    that *scope* selects, which a payload that is not written cannot answer.

    Args:
        ds: The dataset that holds the labels index and resolves each row's path.
        feature: The feature that reads the source, or ``None`` for a read with
            no feature, as ``load_values`` makes.
        field: The params field that holds the source, or its place among the
            label sources of a ``load_values`` call.
        source: The labels source.
        labels_run_id: The pinned variant, or ``None`` for whichever variant each
            entry has.
        scope: The run's resolved entries, selector and tracks variants. Needed by a
            source with ``revisions``.
        upstream_runs: The ``(storage, run_id)`` of each feature input, whose runs'
            tracks variants join those of *scope*.
        pinned_tracks_variant: The tracks variant a notebook names, which a source
            with ``revisions`` reads the links of. It is refused outside a known set
            of variants and taken as given for an unknown one. ``None`` takes the
            set's one variant, and a call with no feature refuses an unknown set.
        scoring_revisions: The revision to read for each key a reference names
            without one.
        scoring_payloads: The payload to read for each such key that has no revision
            to name.

    Raises:
        AmbiguousLabelsVariant: An entry has two recipes and none is pinned.
        RevisionsSourceRefused: A source with ``revisions`` is refused, naming its
            *field*. It is a ``ValueError``. The message names the rule: the
            feature declares no ``behavior`` root, a selection, ``remap`` key or
            ``mask`` id that the reading does not write, a ``remap`` target outside
            a multi-label selection, two revisions that share an entry or differ in
            their ethogram, a set of tracks variants that is not one, a pinned
            variant outside it, or a key that several datasets indexed with no
            ``origin_uuid`` to choose one.
        IdentityDeferred: A revision is not indexed, or the tracks variants of a
            scope-dependent reader are not known yet.
        LabelSeriesTamperedError: A revision's bytes changed after it was indexed.
    """
    if reads_revisions(source):
        try:
            return _resolve_revisions(
                ds,
                feature,
                field,
                source,
                scope=scope,
                upstream_runs=upstream_runs,
                pinned_tracks_variant=pinned_tracks_variant,
                scoring_revisions=scoring_revisions,
                scoring_payloads=scoring_payloads,
            )
        except LabelSeriesTamperedError:
            raise
        except ValueError as refusal:
            raise RevisionsSourceRefused(field, str(refusal)) from refusal
    kind = source.kind
    rows = select_label_variant_rows(
        labels_rows(ds, kind), labels_run_id or None, kind=kind
    )
    variants = (
        (labels_run_id,)
        if labels_run_id
        else tuple(sorted({str(r) for r in rows["run_id"] if str(r)}))
    )
    return ResolvedLabelsSource(
        field=field,
        source=source,
        variants=variants,
        content=None if labels_run_id else authored_labels_digest(ds, kind, rows),
        rows=rows,
        dataset=ds,
    )


def _resolve_reference(
    ds: Dataset,
    name: str,
    reference: LabelRevisionRef,
    scoring_revisions: Mapping[str, int] | None,
    scoring_payloads: Mapping[str, bytes] | None,
) -> tuple[str, int | None, str, Path | None, BehaviorEventSet]:
    """``(origin, revision, digest, payload file, events)`` that *reference* reads."""
    revision = reference.revision
    if revision is None and scoring_revisions is not None:
        revision = scoring_revisions.get(reference.key)
    if revision is None and scoring_payloads is not None:
        unwritten = scoring_payloads.get(reference.key)
        if unwritten is not None:
            return (
                ds.uuid or "",
                None,
                payload_digest(unwritten),
                None,
                read_behavior_events(unwritten),
            )
    (found,) = resolve_series_refs(
        ds,
        BEHAVIOR_SERIES,
        (reference.model_copy(update={"revision": revision}),),
        kind=name,
    )
    return (
        found.origin_uuid,
        found.revision,
        found.digest,
        found.payload,
        parsed_events(found.payload),
    )


def _tracks_variant(
    ds: Dataset,
    name: str,
    where: str,
    scope: ResolvedScope,
    upstream_runs: Sequence[tuple[str, str | None]],
    *,
    defer_unknown: bool,
    pinned: str | None = None,
    reader: Literal["run", "call"] = "run",
) -> tuple[str | None, str | None]:
    """The one tracks variant the run reads, and why it is not known when it is not.

    A *pinned* variant is refused outside a known set and taken as given for an
    unknown one. Without it an unknown set defers a scope-dependent reader, and for
    a *call* with no feature it is refused, where a run's other readers learn it
    when they open a lookup.
    """
    subject = f"the {reader}"
    keyword = " Name the variant with tracks_run_id" if reader == "call" else ""
    variants = tracks_variants_read(ds, scope.tracks_variants, upstream_runs)
    if pinned is not None:
        if variants is not None and pinned not in variants:
            listed = ", ".join(sorted(variants)) or "none"
            msg = (
                f"{where}: tracks_run_id {pinned!r} is not one of the tracks "
                f"variants that {subject} reads ({listed})"
            )
            raise ValueError(msg)
        return pinned, None
    if variants is None:
        storage, run_id = next(
            (storage, run_id)
            for storage, run_id in upstream_runs
            if upstream_tracks_variants(ds, storage, run_id) is None
        )
        why = (
            f"{where}: the tracks variant is not known yet, because the run "
            f"{run_id or 'latest'} of {storage} records none"
        )
        if defer_unknown:
            raise IdentityDeferred(name, why)
        if reader == "call":
            raise ValueError(why + "." + keyword)
        return None, why
    if not variants:
        msg = (
            f"{where}: {subject} reads no tracks variant, and a revision's links "
            f"name a variant of the tracks tables.{keyword}"
        )
        raise ValueError(msg)
    if len(variants) > 1:
        raise ValueError(several_variants_refusal(where, variants, reader=reader))
    (variant,) = variants
    return variant, None


def several_variants_refusal(
    where: str, variants: Collection[str], *, reader: Literal["run", "call"] = "run"
) -> str:
    """Why a run or a call cannot read a revision over rows of two or more *variants*.

    A call picks one with ``tracks_run_id``. That keyword leaves the variants of
    the runs that a run joins as they are, so a run is told to read the revision
    before they are joined.
    """
    refusal = (
        f"{where}: the {reader} reads more than one tracks variant "
        f"({', '.join(sorted(variants))}), and a revision's links name one. "
    )
    if reader == "call":
        return refusal + "Name one variant with tracks_run_id"
    return refusal + (
        "Read the scoring before the variants are joined, over camera views with "
        "one classifier for each camera and align-views over the classifiers, or "
        "use converted labels. Where the tracks input alone holds them, name one "
        "variant with tracks_run_id"
    )


def _refuse_controls(
    where: str,
    source: GroundTruthLabelsSource,
    selection: tuple[int, ...],
    label_format: Literal["individual_pair_v1", "multi_label_v1"],
) -> None:
    """Refuse a ``remap`` key, ``mask`` id or multi-label target the reading lacks."""
    written = set(selection)
    if label_format == "individual_pair_v1":
        written.add(0)
    ids = sorted(written)
    for key in sorted(source.remap or {}):
        if key not in written:
            msg = (
                f"{where}: remap names {key}, which the reading does not write "
                f"(ids: {ids})"
            )
            raise ValueError(msg)
    for masked in source.mask or ():
        if masked not in written:
            msg = (
                f"{where}: mask names {masked}, which the reading does not write "
                f"(ids: {ids})"
            )
            raise ValueError(msg)
    if label_format == "multi_label_v1":
        for key, target in sorted((source.remap or {}).items()):
            if target not in written:
                msg = (
                    f"{where}: remap sends {key} to {target}, which is outside the "
                    f"selection {list(selection)}"
                )
                raise ValueError(msg)


def _resolve_revisions(
    ds: Dataset,
    feature: Feature | None,
    field: str,
    source: LabelsSource[str],
    *,
    scope: ResolvedScope | None,
    upstream_runs: Sequence[tuple[str, str | None]],
    pinned_tracks_variant: str | None,
    scoring_revisions: Mapping[str, int] | None,
    scoring_payloads: Mapping[str, bytes] | None,
) -> ResolvedLabelsSource:
    assert isinstance(source, GroundTruthLabelsSource) and source.revisions is not None
    name = "load_values" if feature is None else feature.name
    where = f"{name}: {field}" if feature is None else f"{name}: params.{field}"
    if feature is not None:
        problem = behavior_root_problem(feature)
        if problem is not None:
            raise ValueError(problem)
    if scope is None:
        msg = f"{where}: a source with revisions is resolved over a run's scope"
        raise ValueError(msg)
    multi_label = source.behavior is not None or reads_multi_label(feature)
    label_format: Literal["individual_pair_v1", "multi_label_v1"] = (
        "multi_label_v1" if multi_label else "individual_pair_v1"
    )
    scope_dependent = feature is not None and feature.scope_dependent

    try:
        resolved = [
            _resolve_reference(ds, name, reference, scoring_revisions, scoring_payloads)
            for reference in source.revisions
        ]
    except SeveralOrigins as several:
        raise ValueError(f"{where}: {several.args[0]}") from several
    ethogram = resolved[0][4].ethogram
    for reference, (_, _, _, _, events) in zip(source.revisions, resolved, strict=True):
        if events.ethogram != ethogram:
            msg = (
                f"{where}: the revisions {source.revisions[0].key!r} and "
                f"{reference.key!r} differ in their ethogram, and a source reads "
                "revisions of one ethogram"
            )
            raise ValueError(msg)
    try:
        selection = selected_categories(ethogram, source.categories)
    except ValueError as exc:
        raise ValueError(f"{where}: {exc}") from exc
    _refuse_controls(where, source, selection, label_format)
    read = categories_read(
        ethogram,
        source.categories,
        label_format=label_format,
        remap=source.remap,
        mask=source.mask,
        behavior=source.behavior,
    )

    reads = tuple(
        RevisionRead(
            key=reference.key,
            origin_uuid=origin,
            revision=revision,
            digest=digest,
            payload=payload,
            events=events,
            selection=selection,
            read=read,
            dataset_part=dataset_part(events, read.events, read.names_only),
        )
        for reference, (origin, revision, digest, payload, events) in zip(
            source.revisions, resolved, strict=True
        )
    )
    for position, first in enumerate(reads):
        for second in reads[position + 1 :]:
            shared = sorted(first.entries & second.entries)
            if shared:
                msg = (
                    f"{where}: the revisions {first.key!r} and {second.key!r} share "
                    f"the entry {shared[0]!r}, and a source gives each entry to one "
                    "revision"
                )
                raise ValueError(msg)

    variant, unknown = _tracks_variant(
        ds,
        name,
        where,
        scope,
        upstream_runs,
        defer_unknown=scope_dependent,
        pinned=pinned_tracks_variant,
        reader="run" if feature is not None else "call",
    )
    unavailable = unknown
    if unavailable is None and any(item.payload is None for item in reads):
        unavailable = (
            f"{where}: a payload that is not written has no file to read; write "
            "the revision first"
        )
    run_entries = frozenset(scope.entries)
    lookup_entries = _lookup_entries(scope, reads)
    hashed_entries = sorted(run_entries | set(lookup_entries))
    parts: Mapping[Entry, bytes] | None = None
    terms: list[LabelRevisionTerm] = []
    for item in reads:
        if scope_dependent:
            assert variant is not None
            parts = {
                entry: entry_part(item.events, entry, variant, read.events)
                for entry in hashed_entries
            }
        terms.append(
            LabelRevisionTerm(
                series=BEHAVIOR_SERIES,
                origin_uuid=item.origin_uuid,
                key=item.key,
                digest=revision_digest(item.dataset_part, parts),
                revision=item.revision or 0,
                payload_digest=item.digest,
            )
        )
    records = tuple(
        BehaviorReadRecord(
            key=item.key,
            origin_uuid=item.origin_uuid,
            revision=item.revision,
            categories=sorted({*read.events, *read.names_only}),
            label_format=label_format,
            tracks_run_id=variant or "",
            remap=None if source.remap is None else dict(source.remap),
            mask=None if source.mask is None else list(source.mask),
            behavior=source.behavior,
        )
        for item in reads
    )
    return ResolvedLabelsSource(
        field=field,
        source=source,
        variants=(),
        content=None,
        rows=pd.DataFrame(),
        dataset=ds,
        reads=reads,
        terms=tuple(terms),
        records=records,
        tracks_variant=variant,
        entries=lookup_entries,
        unavailable=unavailable,
        label_format=label_format,
        run_entries=run_entries,
        where=where,
    )


def _lookup_entries(
    scope: ResolvedScope, reads: Sequence[RevisionRead]
) -> tuple[Entry, ...]:
    """The entries of the payloads that the run reads.

    The run's resolved entries when its selector is unset, else each payload entry
    that the selector selects. A member without events is not in a payload.
    """
    held = sorted({entry for read in reads for entry in read.entries})
    if scope.selector.is_unset:
        return tuple(entry for entry in held if entry in scope.entries)
    selected = scope.selector.selecting()
    return tuple(entry for entry in held if selected(entry))


def _upstream_runs(
    feature: Feature, scope: ResolvedScope | None
) -> tuple[tuple[str, str | None], ...]:
    """The ``(storage, run_id)`` of each feature input of the run.

    A run that resolved its inputs names the runs it read. Before that, the inputs
    of the feature name them, a run id left unset naming the latest run.
    """
    if scope is not None and scope.feature_inputs:
        return scope.feature_inputs
    return tuple(
        (result.feature, result.run_id) for result in feature.inputs.feature_inputs
    )


def resolve_labels_sources(
    ds: Dataset,
    feature: Feature,
    *,
    labels_run_id: str | None = None,
    scope: ResolvedScope | None = None,
    scoring_revisions: Mapping[str, int] | None = None,
    scoring_payloads: Mapping[str, bytes] | None = None,
) -> dict[str, ResolvedLabelsSource]:
    """Resolve each labels source of *feature*, keyed by its params field.

    A source with ``revisions`` is resolved over *scope*, with the tracks variants
    of *scope* joined with those of each feature input's upstream run.
    """
    return {
        field: resolve_labels_source(
            ds,
            feature,
            field,
            source,
            labels_run_id=labels_run_id,
            scope=scope,
            upstream_runs=_upstream_runs(feature, scope)
            if reads_revisions(source)
            else (),
            scoring_revisions=scoring_revisions,
            scoring_payloads=scoring_payloads,
        )
        for field, source in labels_sources(feature)
    }


def resolve_run_labels(
    ds: Dataset,
    feature: Feature,
    scope: ResolvedScope,
    *,
    labels_run_id: str | None = None,
    scoring_revisions: Mapping[str, int] | None = None,
    scoring_payloads: Mapping[str, bytes] | None = None,
) -> dict[str, ResolvedLabelsSource]:
    """Resolve *feature*'s labels sources and set their terms on *scope*.

    The ``_labels`` and ``_labels_content`` terms of the run's identity come from
    the returned resolutions, which the run then reads its lookups from, so the
    identity and the files that the run reads are one read of the index. The
    revision terms of the sources that read revisions are set on
    ``scope.label_revisions``, which a caller then adds the tag term to.
    """
    resolved = resolve_labels_sources(
        ds,
        feature,
        labels_run_id=labels_run_id,
        scope=scope,
        scoring_revisions=scoring_revisions,
        scoring_payloads=scoring_payloads,
    )
    terms = labels_terms(resolved.values())
    scope.labels_variants = terms.variants
    scope.labels_content = terms.content
    scope.label_revisions = tuple(
        term for source in resolved.values() for term in source.terms
    )
    return resolved


def scoring_revisions_read(
    feature: Feature, terms: Iterable[LabelRevisionTerm]
) -> dict[str, int]:
    """The revision read for each scoring that *feature* names without a revision.

    A reference with a ``revision`` reads it and is left out, and so is a key read
    from a payload that is not written, which has no revision. *terms* are the
    identity terms of the run, whose ``behavior`` terms hold the revisions read.
    """
    unnamed = {
        reference.key
        for _, source in labels_sources(feature)
        if isinstance(source, GroundTruthLabelsSource) and source.revisions is not None
        for reference in source.revisions
        if reference.revision is None
    }
    return {
        term.key: term.revision
        for term in terms
        if term.series == BEHAVIOR_SERIES and term.key in unnamed and term.revision
    }


def behavior_records(
    resolved: Iterable[ResolvedLabelsSource],
) -> tuple[BehaviorReadRecord, ...]:
    """What the run read of each revision, one record for each revision and source."""
    return tuple(record for source in resolved for record in source.records)


def behavior_payload_entries(
    resolved: Iterable[ResolvedLabelsSource],
) -> frozenset[Entry]:
    """The ``(group, sequence)`` of each sequence of every payload the run read."""
    return frozenset(
        entry for source in resolved for read in source.reads for entry in read.entries
    )


def behavior_cells(
    resolved: Iterable[ResolvedLabelsSource], entries: Iterable[Entry]
) -> dict[Entry, str]:
    """The ``behavior`` cell of each of *entries*, over every revision the run read.

    The cell is built from the resolutions the run's identity came from, by the
    function that a status read rebuilds it with from the record. It is ``""`` for
    a run that read no revision.
    """
    sources = tuple(resolved)
    return {
        entry: behavior_cell(
            pair for source in sources for pair in source.parts_of(entry)
        )
        for entry in entries
    }


def behavior_cells_now(
    resolved: Iterable[ResolvedLabelsSource],
) -> Callable[[Collection[Entry]], Mapping[Entry, str]] | None:
    """The function that builds the ``behavior`` cells of a run over *resolved* now.

    A run and :func:`recorded_cells_now` compare what a run recorded with these
    cells, so each compares with the revision or payload that its step resolved and
    not with the latest revision.

    Returns:
        :func:`behavior_cells` over the sources that read revisions. ``None`` when no
        source reads one, and when the tracks variant of one is not known, because
        such a source has no parts to build a cell from.
    """
    sources = tuple(source for source in resolved if source.reads)
    if not sources or any(source.tracks_variant is None for source in sources):
        return None
    return lambda entries: behavior_cells(sources, entries)


def recorded_cells_now(
    ds: Dataset,
    read: BehaviorCompositionRead,
    resolved: Iterable[ResolvedLabelsSource],
    stand_in: Callable[[str], int | BehaviorEventSet | None] | None = None,
) -> Callable[[Collection[Entry]], Mapping[Entry, str]] | None:
    """The function that builds the ``behavior`` cells that a stored run has now.

    A plan and a notebook pipeline measure a stored run with it. The cells come from
    the sources that the step resolved (:func:`behavior_cells_now`). They come from
    the run's own records instead, over the events of those sources, where a source
    has no known tracks variant, and where the records differ in more than the
    revision, because a pin can name a run of other params.

    Args:
        ds: The dataset whose ``behavior`` series is read.
        read: What the run recorded of each revision it read.
        resolved: The labels sources of the step. Empty for a step without an identity.
        stand_in: Gives the revision number or the events to read for a recorded key
            that none of *resolved* reads. ``None``, and an answer of ``None``, read
            the latest revision.

    Returns:
        The function, or ``None`` when no recorded read has a given revision, so that
        each is compared with the latest.
    """
    sources = tuple(resolved)
    of_step = behavior_cells_now(sources)
    if of_step is not None and _controls(behavior_records(sources)) == (
        _controls(read.records)
    ):
        return of_step
    given: dict[tuple[str, str], int | BehaviorEventSet] = {
        (found.origin_uuid, found.key): found.events
        for source in sources
        for found in source.reads
    }
    if stand_in is not None:
        held = {key for _, key in given}
        for key in {record.key for record in read.records} - held:
            events = stand_in(key)
            if events is not None:
                given[ds.uuid or "", key] = events
    if not any((record.origin_uuid, record.key) in given for record in read.records):
        return None
    return lambda entries: behavior_compositions(ds, read, entries, given=given)


def _controls(records: Iterable[BehaviorReadRecord]) -> list[dict[str, object]]:
    """What *records* hold beside the revision read and the dataset that saved it."""
    return [
        record.model_dump(exclude={"origin_uuid", "revision"}) for record in records
    ]


def labels_terms(resolved: Iterable[ResolvedLabelsSource]) -> LabelsTerms:
    """The identity terms that *resolved* sources add together to a run."""
    sources = tuple(resolved)
    return LabelsTerms(
        variants=tuple(sorted({v for s in sources for v in s.variants})),
        content=tuple(sorted({s.content for s in sources if s.content is not None})),
    )
