"""Which derived artifacts a source change reaches.

Every column this needs is recorded: a tracks table and a feature entry each
carry the composition they were built from, and each source root's
``index.csv`` composes what that sequence is made of now
(:func:`~.sequence_index.recorded_compositions`). What was missing is the join,
and this is it. ``drifted_entries`` answers the same question for one feature run;
this answers it across the dataset and follows the edge that run cannot see.

**A query, never a stored index.** The walk builds and stores no derived index,
because an edge list is a *join over the present* rather than a baseline: a
value recomputed from the present agrees with itself by construction, which is
why it is not a baseline. Freezing it would add a staleness class -- index newer
than projection -- with no reader able to tolerate it.

**Four arms, and frames are deliberately absent.** Tracks and features are
reached directly, by the composition each recorded. Feature runs are reached
*transitively*, through a tracks variant or a label variant that moved under
them -- which matters because forty-two features declare no source root and
reach media only through tracks, so a walk without this arm stops at the tracks
table and reports nothing about everything built on it. A feature run is also
reached through the feature runs it reads: each run's ``params.json`` pins them
under ``_inputs``, and a run built on the output of a reached run is reached
with it, at any depth of a chain, whichever root the change is under.

Extracted frames are **not** walked. They record a ``media_composition`` and a
reorder does move it, but a frame set is never destroyed, so it cannot appear
in a delete set -- and this walk exists to compute one.
Leaving frames out makes that guarantee structural rather than a filter someone
can forget. It also keeps ``core`` from importing ``tracking``, which owns the
frames schema. A caller that wants to *report* affected frame sets reads that
index itself, above both layers.

**Verdicts, not decisions.** A row says what a change reached and whether the
recorded value still matches; whether that justifies deleting anything is a
separate decision, behind an explicit force.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Literal

import pandas as pd

from .index_csv import index_records
from .index import feature_rows, readable_feature_storages
from .inventory.params import read_linked_run_params
from .labels_index import labels_rows, readable_label_kinds
from .sequence_index import (
    decode_consumed_roots,
    encode_entry_composition,
    recorded_compositions,
)
from .tracks_index import consumed_compositions_for, tracks_rows

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

    from .behavior_reads import BehaviorCompositionRead
    from .tag_reads import TagCompositionRead

__all__ = [
    "PROVENANCE_COLUMNS",
    "Verdict",
    "reached_by",
]

Verdict = Literal["current", "drifted", "unknown"]
"""What comparing a recorded composition against the present says.

``unknown`` is not a hedge. It is what either side being empty means, and the
two empties are different: a recorded ``""`` is a row written before
compositions were recorded or one whose root was not establishable, a current
``""`` is a projection absent or unestablishable now. Neither is evidence of
change, and neither is evidence of safety -- which is why a deletion check
fails closed on it rather than reading it as ``current``.
"""

PROVENANCE_COLUMNS: list[str] = [
    "kind",
    "name",
    "run_id",
    "group",
    "sequence",
    "abs_path",
    "consumed_roots",
    "recorded",
    "current",
    "verdict",
    "via",
    "link_id",
]
"""The returned frame's columns, in order.

``kind``/``name``/``run_id`` locate the artifact class, ``abs_path`` the file.
``link_id`` names the link whose dataset holds the artifact, and is ``""`` for
an artifact of this dataset: a dataset deletes only what it holds, so a reader
deciding what to delete declines each row that names a link.
``via`` says how the row was reached -- ``direct`` for a recorded composition
that moved, ``tracks`` or ``labels`` for a feature run whose tracks or label
variant moved under it, ``inputs`` for a feature run built on the output of a
reached run -- because these are answerable by different evidence and a reader
deciding what to delete needs to know which. An ``inputs`` row carries the
``recorded`` and ``current`` values of the reached run that decides its
verdict, the most changed of the runs it reads.
"""


def _verdict(recorded: str, current: str) -> Verdict:
    """Compare one recorded composition against the present. See :data:`Verdict`."""
    if not recorded or not current:
        return "unknown"
    return "current" if recorded == current else "drifted"


def _row(
    *,
    kind: str,
    name: str,
    run_id: str,
    group: str,
    sequence: str,
    abs_path: str,
    consumed_roots: Iterable[str],
    recorded: str,
    current: str,
    via: str,
    link_id: str = "",
) -> dict[str, object]:
    return {
        "kind": kind,
        "name": name,
        "run_id": run_id,
        "group": group,
        "sequence": sequence,
        "abs_path": abs_path,
        "consumed_roots": ",".join(consumed_roots),
        "recorded": recorded,
        "current": current,
        "verdict": _verdict(recorded, current),
        "via": via,
        "link_id": link_id,
    }


def _tracks_rows(
    ds: Dataset,
    wanted: set[tuple[str, str]],
    root: str,
    recorded: Mapping[tuple[str, str], Mapping[str, str]],
) -> list[dict[str, object]]:
    """Tracks tables for *wanted* whose producer read *root*.

    Every variant of an entry, not the one a selector would resolve to: a change
    under ``tracks_raw`` reaches every table converted from it, and asking which
    one a feature *would* read today is a different question from which ones were
    built from bytes that moved.
    """
    frame = tracks_rows(ds)
    rows: list[dict[str, object]] = []
    for record in index_records(frame):
        entry = (str(record.get("group", "")), str(record.get("sequence", "")))
        if entry not in wanted:
            continue
        declared = decode_consumed_roots(str(record.get("consumed_source_roots", "")))
        if root not in declared:
            continue
        rows.append(
            _row(
                kind="tracks",
                name=str(record.get("producer", "")),
                run_id=str(record.get("run_id", "")),
                group=entry[0],
                sequence=entry[1],
                abs_path=str(record.get("abs_path", "")),
                consumed_roots=declared,
                recorded=str(record.get("consumed_composition", "")),
                current=consumed_compositions_for(
                    ds, [(entry, declared)], recorded=recorded
                )[0],
                via="direct",
                link_id=str(record.get("link_id", "")),
            )
        )
    return rows


def _labels_rows(
    ds: Dataset,
    wanted: set[tuple[str, str]],
    root: str,
    recorded: Mapping[tuple[str, str], Mapping[str, str]],
) -> list[dict[str, object]]:
    """Converted-label tables for *wanted* whose producer read *root*.

    The label sibling of :func:`_tracks_rows`: a change under ``labels_raw``
    reaches every scored label kind converted from it. Authored kinds record no
    consumed root and are not reached; derived kinds record their upstream root.
    The rows are those of :func:`~.labels_index.labels_rows`, and a linked row
    names its link.
    """
    rows: list[dict[str, object]] = []
    for kind in readable_label_kinds(ds):
        frame = labels_rows(ds, kind)
        for record in index_records(frame):
            entry = (str(record.get("group", "")), str(record.get("sequence", "")))
            if entry not in wanted:
                continue
            declared = decode_consumed_roots(
                str(record.get("consumed_source_roots", ""))
            )
            if root not in declared:
                continue
            rows.append(
                _row(
                    kind="labels",
                    name=str(record.get("producer", "")),
                    run_id=str(record.get("run_id", "")),
                    group=entry[0],
                    sequence=entry[1],
                    abs_path=str(record.get("abs_path", "")),
                    consumed_roots=declared,
                    recorded=str(record.get("consumed_composition", "")),
                    current=consumed_compositions_for(
                        ds, [(entry, declared)], recorded=recorded
                    )[0],
                    via="direct",
                    link_id=str(record.get("link_id", "")),
                )
            )
    return rows


def _feature_rows(
    ds: Dataset,
    wanted: set[tuple[str, str]],
    root: str,
    recorded: Mapping[tuple[str, str], Mapping[str, str]],
) -> list[dict[str, object]]:
    """Feature entries that declared *root* and recorded a composition under it.

    A run that declared ``tags`` is compared with the tag revision its
    ``params.json`` records, and one that declared ``behavior`` with the behavior
    revisions it records, each read once for each run.
    """
    from .behavior_reads import BEHAVIOR_ROOT
    from .tag_reads import TAGS_ROOT

    rows: list[dict[str, object]] = []
    reads_by_run: dict[tuple[str, str], TagCompositionRead | None] = {}
    behavior_by_run: dict[tuple[str, str], BehaviorCompositionRead | None] = {}
    for storage in readable_feature_storages(ds):
        frame = feature_rows(ds, storage)
        for record in index_records(frame):
            entry = (str(record.get("group", "")), str(record.get("sequence", "")))
            if entry not in wanted:
                continue
            declared = decode_consumed_roots(str(record.get("consumed_roots", "")))
            if root not in declared:
                continue
            run_id = str(record.get("run_id", ""))
            tags = None
            if TAGS_ROOT in declared:
                if (storage, run_id) not in reads_by_run:
                    params = read_linked_run_params(ds, storage, run_id).params
                    reads_by_run[(storage, run_id)] = (
                        None if params is None else params.tag_composition_read()
                    )
                tags = reads_by_run[(storage, run_id)]
            behavior = None
            if BEHAVIOR_ROOT in declared:
                if (storage, run_id) not in behavior_by_run:
                    params = read_linked_run_params(ds, storage, run_id).params
                    behavior_by_run[(storage, run_id)] = (
                        None if params is None else params.behavior_composition_read()
                    )
                behavior = behavior_by_run[(storage, run_id)]
            current = encode_entry_composition(
                _current_compositions(ds, entry, declared, tags, behavior, recorded),
                declared,
            )
            rows.append(
                _feature_row(
                    storage,
                    record,
                    recorded=str(record.get("consumed_composition", "")),
                    current=current,
                    via="direct",
                )
            )
    return rows


def _current_compositions(
    ds: Dataset,
    entry: tuple[str, str],
    declared: tuple[str, ...],
    tags: TagCompositionRead | None,
    behavior: BehaviorCompositionRead | None,
    recorded: Mapping[tuple[str, str], Mapping[str, str]],
) -> dict[str, str]:
    """What every source root records for *entry* now.

    The entry's layout digest joins them when *declared* holds ``arenas``, its clock
    digest when it holds ``clocks``, its digest of the tag values that *tags* names
    when it holds ``tags``, and its cell over the revisions that *behavior* records
    when it holds ``behavior``.
    """
    from .arena_index import entry_compositions

    return entry_compositions(
        ds, [entry], declared, recorded=recorded, tags=tags, behavior=behavior
    ).get(entry, {})


def _consumed_variants(
    ds: Dataset, storage: str, run_id: str, where: str = "inputs[tracks]"
) -> set[str]:
    """The upstream variants a feature run read on edge *where*, from ``params.json``.

    *where* selects the ``_resolved`` edge kind: ``inputs[tracks]`` for the
    tracks variants (the default), ``inputs[labels]`` for the label variants.
    The identifier already carries them -- ``_tracks`` / ``_labels`` are hash
    terms -- so this is the readable copy persisted for exactly this walk
    rather than a second source of truth. A run whose file is missing or
    unreadable contributes nothing, which leaves it out of the blast radius
    rather than guessing it in.

    ``consumed_variants`` drops a falsy ``run_id`` where ``track_universe``'s
    ``consumed_run_ids`` keeps one. That divergence is deliberate and is stated
    on both methods: this walk answers a blast-radius question, and an unnamed
    variant is not a member of one.
    """
    read = read_linked_run_params(ds, storage, run_id)
    if read.params is None:
        return set()
    return set(read.params.consumed_variants(where))


type _RowKey = tuple[str, str, str]
"""A feature row: its storage, its run id and its entry's :func:`_key`."""


def _row_key(row: dict[str, object]) -> _RowKey:
    return (
        str(row["name"]),
        str(row["run_id"]),
        _key((str(row["group"]), str(row["sequence"]))),
    )


def _feature_row(
    storage: str,
    record: Mapping[str, str],
    *,
    recorded: str,
    current: str,
    via: str,
) -> dict[str, object]:
    """The provenance row of the feature entry that index *record* describes."""
    return _row(
        kind="features",
        name=storage,
        run_id=str(record.get("run_id", "")),
        group=str(record.get("group", "")),
        sequence=str(record.get("sequence", "")),
        abs_path=str(record.get("abs_path", "")),
        consumed_roots=decode_consumed_roots(str(record.get("consumed_roots", ""))),
        recorded=recorded,
        current=current,
        via=via,
        link_id=str(record.get("link_id", "")),
    )


def _transitive_rows(
    ds: Dataset,
    wanted: set[tuple[str, str]],
    moved_variants: set[str],
    already: set[_RowKey],
    *,
    where: str = "inputs[tracks]",
    edge: str = "tracks",
) -> list[dict[str, object]]:
    """Feature entries reached through an upstream variant that moved under them.

    The arm that matters. Forty of the forty-two registered features declare no
    source root, so their own cell is empty and the direct arm cannot see
    them -- they read media only through tracks, and labels only through the
    ``labels/<kind>/`` tables their inputs hand them, so a labels_raw change
    reaches ``extract-labeled-templates`` only along this edge. *where* /
    *edge* select which upstream: ``inputs[tracks]`` / ``tracks`` or
    ``inputs[labels]`` / ``labels``.
    """
    if not moved_variants:
        return []
    rows: list[dict[str, object]] = []
    for storage in readable_feature_storages(ds):
        records = index_records(feature_rows(ds, storage))
        variants_by_run: dict[str, set[str]] = {}
        for record in records:
            entry = (str(record.get("group", "")), str(record.get("sequence", "")))
            if entry not in wanted:
                continue
            run_id = str(record.get("run_id", ""))
            if run_id not in variants_by_run:
                variants_by_run[run_id] = _consumed_variants(ds, storage, run_id, where)
            if not (variants_by_run[run_id] & moved_variants):
                continue
            if (storage, run_id, _key(entry)) in already:
                continue
            # The upstream table moved, not this row's own record -- which is empty
            # for a feature declaring no root. Carrying the feature's own values
            # here would report `unknown` for a row whose upstream is known to have
            # moved.
            rows.append(
                _feature_row(storage, record, recorded=edge, current="moved", via=edge)
            )
    return rows


def _feature_inputs(
    ds: Dataset, storage: str, run_id: str
) -> frozenset[tuple[str, str]]:
    """The feature runs *run_id* read as inputs, as ``(storage, run_id)`` pairs.

    Read from the inputs ``params.json`` pins. An input that names no run id is
    not a member of a blast radius, as an unnamed variant is not (see
    :func:`_consumed_variants`), and a run whose file is missing or unreadable
    contributes nothing.
    """
    read = read_linked_run_params(ds, storage, run_id)
    if read.params is None:
        return frozenset()
    return frozenset(
        source
        for source in read.params.input_sources()
        if source != "tracks" and source[1]
    )


_SEVERITY: dict[str, int] = {"current": 0, "unknown": 1, "drifted": 2}
"""How far a verdict says a change reached, for choosing among a run's upstreams."""


def _input_rows(
    ds: Dataset,
    wanted: set[tuple[str, str]],
    reached: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Feature entries built on the output of a feature run in *reached*.

    Breadth first with a visited set, so a run is listed once, at the depth it is
    first reached, and a cycle among the pins ends the walk. An entry is reached
    through the upstream run's row for the same entry, and takes the verdict of
    the most changed upstream it reads: a run over a current upstream reads
    ``current``, a member of the answer that is no candidate for deletion.
    """
    seen = {_row_key(row): row for row in reached}
    if not seen:
        return []
    inputs_by_run: dict[tuple[str, str], frozenset[tuple[str, str]]] = {}
    pending: list[tuple[dict[str, object], frozenset[_RowKey]]] = []
    for storage in readable_feature_storages(ds):
        for record in index_records(feature_rows(ds, storage)):
            entry = (str(record.get("group", "")), str(record.get("sequence", "")))
            run_id = str(record.get("run_id", ""))
            if entry not in wanted or (storage, run_id, _key(entry)) in seen:
                continue
            if (storage, run_id) not in inputs_by_run:
                inputs_by_run[(storage, run_id)] = _feature_inputs(ds, storage, run_id)
            upstream = inputs_by_run[(storage, run_id)]
            if not upstream:
                continue
            row = _feature_row(storage, record, recorded="", current="", via="inputs")
            pending.append(
                (row, frozenset((name, run, _key(entry)) for name, run in upstream))
            )

    listed: list[tuple[dict[str, object], frozenset[_RowKey]]] = []
    frontier = set(seen)
    while pending:
        found = [item for item in pending if item[1] & frontier]
        if not found:
            break
        pending = [item for item in pending if not item[1] & frontier]
        for row, _upstream in found:
            seen[_row_key(row)] = row
        frontier = {_row_key(row) for row, _upstream in found}
        listed.extend(found)

    _take_the_most_changed_upstream(seen, listed, {_row_key(row) for row in reached})
    return [row for row, _upstream in listed]


def _take_the_most_changed_upstream(
    seen: dict[_RowKey, dict[str, object]],
    listed: list[tuple[dict[str, object], frozenset[_RowKey]]],
    seeds: set[_RowKey],
) -> None:
    """Give each listed row the verdict, and the values, of its most changed upstream.

    Repeats until no row changes, because an upstream listed after the run that
    reads it can still be the more changed one. A row's severity only rises from
    the unset one, so the loop ends, and it ends on a cycle.
    """
    severity = {key: _SEVERITY[str(seen[key]["verdict"])] for key in seeds}
    for row, _upstream in listed:
        severity[_row_key(row)] = -1
    changed = True
    while changed:
        changed = False
        for row, upstream in listed:
            key = _row_key(row)
            for parent_key in sorted(upstream):
                if severity.get(parent_key, -1) <= severity[key]:
                    continue
                parent = seen[parent_key]
                severity[key] = severity[parent_key]
                row.update(
                    recorded=parent["recorded"],
                    current=parent["current"],
                    verdict=parent["verdict"],
                )
                changed = True


def _key(entry: tuple[str, str]) -> str:
    return f"{entry[0]}\x00{entry[1]}"


def reached_by(
    ds: Dataset,
    changed: Iterable[tuple[str, str]],
    root: str,
) -> pd.DataFrame:
    """Every derived artifact a change to *root* under *changed* reaches.

    *changed* is the ``(group, sequence)`` entries whose source moved, and *root*
    the root it moved under: a source root (``media_raw``, ``tracks_raw`` or
    ``labels_raw``), ``arenas`` for an entry's layout digest, ``clocks`` for its clock
    digest, or ``tags`` for the digest of an entry's named tag values. Scoping by
    root is what keeps invalidation honest across roots: uploading a video for
    visualisation changes only the media composition, so kinematic features built
    from ``tracks_raw`` that never touched a pixel are not reached at all, and
    re-scoring labels reaches only what consumed ``labels_raw``.

    Four arms reach a row, and a row is listed once, the earliest arm first:
    the tracks, label and feature rows that declared *root* (``direct``); the
    feature runs whose tracks or label variant moved under them (``tracks``,
    ``labels``); and the feature runs built on the output of a run an earlier arm
    listed (``inputs``). The last follows the feature inputs that each run's
    ``params.json`` pins under ``_inputs``, breadth first and through any depth
    of a chain, for every root. An entry reads the upstream run's row for the same
    entry, and takes the verdict of the most changed upstream it reads, so a run
    over a current upstream is a member of the answer that reads ``current``.
    A change under ``tags`` returns the runs that declare it and, as ``inputs``
    rows, the runs downstream of them.

    Usable **before** the change as well as after. Run against a dataset the
    change has not yet touched, every row reads ``current`` and the answer is the
    membership -- what *would* be reached. Run after, the rows that moved read
    ``drifted``. One function serves the preview and the audit, because the two
    ask the same question at different times.

    Returns a frame with :data:`PROVENANCE_COLUMNS`, empty (with the full schema,
    so a caller may filter it without a ``KeyError``) when nothing is reached.
    """
    wanted = {(str(group), str(sequence)) for group, sequence in changed}
    if not wanted:
        return pd.DataFrame(columns=pd.Index(PROVENANCE_COLUMNS))

    recorded = recorded_compositions(ds)
    tracks = _tracks_rows(ds, wanted, root, recorded)
    labels = _labels_rows(ds, wanted, root, recorded)
    features = _feature_rows(ds, wanted, root, recorded)

    # Only a variant that actually moved propagates. A table whose composition
    # still matches is not an edge to follow, and one whose verdict is `unknown`
    # is not either -- an absent record is not evidence of change, and inventing
    # an edge from it would delete on a guess.
    moved_tracks = {str(row["run_id"]) for row in tracks if row["verdict"] == "drifted"}
    moved_labels = {str(row["run_id"]) for row in labels if row["verdict"] == "drifted"}

    # A feature entry reached by more than one arm is listed once. The direct arm
    # wins, then the tracks-transitive arm, then the labels-transitive one, each
    # seeing what the earlier arms already claimed.
    already = {_row_key(row) for row in features}
    transitive_tracks = _transitive_rows(
        ds, wanted, moved_tracks, already, where="inputs[tracks]", edge="tracks"
    )
    already |= {_row_key(row) for row in transitive_tracks}
    transitive_labels = _transitive_rows(
        ds, wanted, moved_labels, already, where="inputs[labels]", edge="labels"
    )

    downstream = _input_rows(
        ds, wanted, [*features, *transitive_tracks, *transitive_labels]
    )

    rows = [
        *tracks,
        *labels,
        *features,
        *transitive_tracks,
        *transitive_labels,
        *downstream,
    ]
    if not rows:
        return pd.DataFrame(columns=pd.Index(PROVENANCE_COLUMNS))
    return pd.DataFrame(rows, columns=pd.Index(PROVENANCE_COLUMNS))
