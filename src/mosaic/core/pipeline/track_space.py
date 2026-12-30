"""Which track spaces a feature computes in, and the refusal when it is handed another.

A planar feature handed a world-frame table does not fail. It reads ``X`` and
``Y``, ignores ``Z``, and returns numbers that look like speeds and headings and
are the projection of the real ones onto one plane of the calibration. The schema
family already says what a table's coordinates are
(:data:`~mosaic.core.spaces.TrackSpace`). This module is where a feature says what
it computes in, and where the two are compared before any work starts.

A feature that declares nothing computes in the two 2D spaces. That is the safe
direction for a default: every feature written before 3D tables existed is
planar, and the default refuses a world table to all of them without editing one.
A feature that handles 3D, or that reads no spatial column, declares
``track_spaces`` as a class attribute. A feature whose ``Inputs`` take no tracks
is not space-checked, since the step that reads the tracks is, so a catalog lists
it under every space when it declares nothing.

A track-shaped ``Result`` records no schema, so a feature reading one is shown
the spaces of the tracks behind it (:func:`upstream_track_spaces`), at plan and at
run, unless a run on the way changed the unit of the positions. A producer that
does (``scale-to-cm`` and ``scale-to-bl`` in ``convert`` mode) defines
``output_track_space`` (:class:`~mosaic.core.pipeline.types.feature.DeclaresOutputTrackSpace`),
and ``run_feature`` records the answer in ``params.json`` as
``_output_track_space`` (:func:`recorded_output_space`). The walk reads output
footers and ``params.json``, never the producer's class, so it needs no feature
registry. The record names no run id and no composition.
"""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Iterator
from collections.abc import Set as AbstractSet
from typing import TYPE_CHECKING, Final, TypeIs

from mosaic.core.pipeline._views import views_of
from mosaic.core.pipeline.definitions.store import is_definition_slug
from mosaic.core.pipeline.inventory.params import RunParams, read_linked_run_params
from mosaic.core.pipeline.manifest import tracks_table_schemas
from mosaic.core.pipeline.refusal import Refusal
from mosaic.core.pipeline.track_universe import run_is_track_shaped
from mosaic.core.pipeline.tracks_index import (
    recorded_schema,
    AmbiguousTracksVariant,
    entry_tracks_row,
    variant_entry_rows,
)
from mosaic.core.pipeline.types.feature import DeclaresOutputTrackSpace
from mosaic.core.schema import (
    TableSchema,
    get_track_schema,
    table_space,
    table_spaces,
    uninstalled_schema_remedy,
)
from mosaic.core.spaces import TRACK_SPACES, TrackSpace, is_track_space
from mosaic.core.scope import Scope

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mosaic.core.dataset import Dataset
    from mosaic.core.entry import Entry
    from mosaic.core.json_value import JsonValue
    from mosaic.core.pipeline._utils import ResolvedScope
    from mosaic.core.pipeline.types.feature import Feature

__all__ = [
    "DEFAULT_TRACK_SPACES",
    "TablesRead",
    "TrackSpaceRefused",
    "feature_track_spaces",
    "output_space_unrecorded",
    "recorded_output_space",
    "refuse_unsupported_track_space",
    "require_pixel_positions",
    "upstream_track_spaces",
    "warn_of_unknown_spaces",
    "variant_track_spaces",
]

type TablesRead = dict[tuple[str | None, frozenset[Entry]], Mapping[Entry, TableSchema]]
"""The schema of each table already read for a tracks variant over a set of entries."""

DEFAULT_TRACK_SPACES: Final[frozenset[TrackSpace]] = frozenset({"image_px", "plane_cm"})
"""What a feature that declares no ``track_spaces`` computes in: both 2D spaces."""


def _is_set(value: object) -> TypeIs[AbstractSet[object]]:
    return isinstance(value, AbstractSet)


def feature_track_spaces(
    feature: object, *, reads_tracks: bool = True
) -> frozenset[TrackSpace]:
    """The track spaces *feature* declares, or the default for what it reads.

    Read off the instance, so a class attribute and an instance override both
    count. A declaration catalog reads it off the class.

    Args:
        feature: The feature instance, or its class.
        reads_tracks: Whether the feature's ``Inputs`` take tracks. A feature that
            takes none and declares nothing computes in every space.

    Returns:
        The declared spaces. When it declares none, every space for a feature that
        reads no tracks and :data:`DEFAULT_TRACK_SPACES` otherwise.

    Raises:
        TypeError: If the declaration is a string, is not a set, or names a value
            outside :data:`~mosaic.core.spaces.TRACK_SPACES`.
    """
    declared: object = getattr(feature, "track_spaces", None)
    if declared is None:
        return DEFAULT_TRACK_SPACES if reads_tracks else frozenset(TRACK_SPACES)
    name = (feature if isinstance(feature, type) else type(feature)).__name__
    if isinstance(declared, str) or not _is_set(declared):
        raise TypeError(
            f"{name}.track_spaces must be a set of track spaces, got {declared!r}"
        )
    unknown = sorted(repr(member) for member in declared if member not in TRACK_SPACES)
    if unknown:
        raise TypeError(
            f"{name}.track_spaces names {', '.join(unknown)}, which are not track "
            f"spaces; the track spaces are {list(TRACK_SPACES)}"
        )
    return frozenset(space for space in TRACK_SPACES if space in declared)


class TrackSpaceRefused(Refusal, ValueError):
    """A feature was handed tracks in a space it does not compute in.

    A :class:`~mosaic.core.pipeline.refusal.Refusal` with reason
    ``schema_family_mismatch``, the existing member for "these tables mean
    something this step cannot read", so the wire set does not grow. Also a
    ``ValueError``, which is what a caller of ``run_feature`` already catches for
    the mixed-schema refusal beside it.

    The detail holds ``feature``, the sorted ``accepts`` and the sorted ``found``.

    With *unreadable*, the refusal is of the tables behind a stored run, which
    cannot be read as one. The message holds that error's text, and *found* is
    empty.
    """

    def __init__(
        self,
        feature_name: str,
        accepts: AbstractSet[TrackSpace],
        found: AbstractSet[TrackSpace],
        *,
        unreadable: ValueError | None = None,
    ) -> None:
        if unreadable is not None:
            super().__init__(
                f"Feature {feature_name!r} reads a stored run whose tracks tables "
                f"cannot be read as one. {unreadable}",
                reason="schema_family_mismatch",
                detail={
                    "feature": feature_name,
                    "accepts": [*sorted(accepts)],
                    "found": [],
                },
            )
            return
        unsupported = sorted(found - accepts)
        accepted: list[JsonValue] = [*sorted(accepts)]
        resolved: list[JsonValue] = [*sorted(found)]
        if "world_m" in unsupported:
            explanation = (
                "A planar feature reading a world-frame table would compute on two "
                "of its three axes and return plausible numbers"
            )
        elif "body_lengths" in unsupported:
            explanation = (
                "These positions are in body lengths (scale-to-bl in convert mode), "
                "and a feature that reads them as another unit returns plausible "
                "numbers"
            )
        elif "plane_cm" in unsupported and "plane_cm" not in accepts:
            explanation = (
                "These positions are in centimeters, as a converted table or a "
                "centimeter schema holds them, and a feature that reads pixels would "
                "return plausible numbers"
            )
        else:
            explanation = (
                "A feature that computes in 3D needs a world-frame table "
                "(mosaic_world_v1), and a planar table has no third axis"
            )
        remedy = "run a feature that declares the space, or narrow the scope"
        if is_definition_slug(feature_name):
            remedy += (
                ". Declare `track_spaces` on the definition's class and define it again"
            )
        super().__init__(
            f"Feature {feature_name!r} computes in {sorted(accepts)} and this scope's "
            f"tracks are in {unsupported}. {explanation}; {remedy}.",
            reason="schema_family_mismatch",
            detail={"feature": feature_name, "accepts": accepted, "found": resolved},
        )


def refuse_unsupported_track_space(
    accepts: AbstractSet[TrackSpace],
    feature_name: str,
    spaces_read: AbstractSet[TrackSpace],
) -> None:
    """Raise :class:`TrackSpaceRefused` if *spaces_read* holds a space not in *accepts*.

    A run passes ``feature_track_spaces(feature)`` and a plan passes the spaces of
    the step's declaration, so both refuse through one function and one message.

    Args:
        accepts: The spaces the feature computes in.
        feature_name: Its registered name, for the message.
        spaces_read: The spaces of the track-shaped tables the scope resolved,
            ``ResolvedScope.track_spaces``.

    Raises:
        TrackSpaceRefused: If a table is in a space the feature does not accept.
    """
    if spaces_read - accepts:
        raise TrackSpaceRefused(feature_name, accepts, spaces_read)


def require_pixel_positions(
    ds: Dataset,
    group: str,
    sequence: str,
    who: str,
    *,
    schema: str | TableSchema | None = None,
    tracks_run_id: str | None = None,
) -> None:
    """Refuse to read a table's centimeter or meter coordinates as image pixels.

    Called before a step places positions on an image: drawn or cropped on video,
    compared with a pixel arena layout, or written as a pixel label. It holds
    whether the caller reads the body center or the keypoints: in every schema
    family both are in the same space, so a keypoint is no safer than ``X``.
    ``mosaic_v1`` and everything extending it store video pixels, so reading them
    is exact there.

    Two spaces are refused:

    - ``plane_cm`` (``trex_v1``, ``mosaic_cm_v1``) is centimeters, and a position
      read as pixels lands somewhere else in the frame entirely, silently, which
      is the failure this guard exists to remove.
    - ``world_m`` (``mosaic_world_v1``) is meters in a world frame, which reaches
      an image only through a projection with the recording's calibration.

    A schema that is not registered in this process is judged by the space that
    its row records. One that declares no space, or that is not registered and
    records none, is read as pixels with a warning: the process that renders or
    converts a dataset (the CLI, a queue worker) is often not the one that
    registered the plugin schema its tables carry, and refusing would stop a
    legitimate render over a fact the process cannot see.

    Which table is judged matters once an entry holds several variants. A caller
    that knows the schema of the table it was handed passes it as *schema* (a
    feature reads it off ``ResolvedScope.tracks_schemas``, an op off its index
    row). Otherwise the entry's index row is chosen the way the loader chose it,
    by ``select_variant_rows`` under *tracks_run_id*, rather than by taking
    whichever row comes first.

    A blank schema, or an entry with no row, is read as the legacy one, matching
    the scope check in ``pipeline.manifest``: the column was added after
    ``trex_v1`` was the only schema there was, so a table from that era is a TREx
    table and is refused.

    Args:
        ds: The dataset holding the tracks index.
        group: Entry group.
        sequence: Entry sequence.
        who: Name of the caller, for the message.
        schema: The schema of the table the caller holds, when it knows it, as
            its row records it. A name alone has no record.
        tracks_run_id: The tracks variant the caller read, when it does not.

    Raises:
        ValueError: If the table's space is centimeters or world meters, or if
            the entry holds two variants and neither *schema* nor
            *tracks_run_id* says which one was read.
        TrackSchemaRecordError: A ``ValueError``, if the row and the registered
            schema disagree.
    """
    table = (
        _recorded_schema(ds, group, sequence, tracks_run_id)
        if schema is None
        else TableSchema(schema)
        if isinstance(schema, str)
        else schema
    )
    recorded = table.name
    space = table_space(table)
    if space == "image_px":
        return
    head = (
        f"{who} reads the positions of {group}/{sequence} as image pixels, and this "
        f"table records schema {recorded or '(none)'!r}"
    )
    if space == "plane_cm":
        raise ValueError(
            f"{head} in space 'plane_cm', whose spatial columns are centimeters "
            "rather than image pixels. A trex_v1 table is converted to pixels by "
            "`mosaic upgrade-tracks`; a mosaic_cm_v1 table records no pixel factor "
            "and cannot be read as pixels."
        )
    if space == "world_m":
        raise ValueError(
            f"{head} in space 'world_m', whose spatial columns are meters in a "
            "world frame. They reach an image only through a projection with the "
            f"recording's calibration, which {who} does not perform."
        )
    remedy = (
        "If they are not, give the schema space='plane_cm' or extend 'mosaic_v1'."
        if get_track_schema(recorded) is not None
        else uninstalled_schema_remedy(recorded)
    )
    warnings.warn(
        f"{head}, which declares no coordinate space in this process, so its "
        f"coordinates are read as image pixels. {remedy}",
        UserWarning,
        stacklevel=2,
    )


def _recorded_schema(
    ds: Dataset, group: str, sequence: str, tracks_run_id: str | None
) -> TableSchema:
    """What an entry's tracks row records of its schema, chosen as the loader chooses.

    A blank name without a row, which reads as the legacy schema.

    Raises:
        FileNotFoundError: As the loader raises for an entry whose rows an
            unpinned read leaves out
            (:func:`~mosaic.core.pipeline.tracks_index.variant_entry_rows`).
    """
    chosen = entry_tracks_row(ds, group, sequence, tracks_run_id)
    if chosen.empty:
        if tracks_run_id is None:
            # Another entry's ambiguity is not this entry's answer.
            with contextlib.suppress(AmbiguousTracksVariant):
                _ = variant_entry_rows(ds, None, (group, sequence))
        return TableSchema("")
    return recorded_schema(chosen.iloc[0])


def _variant_track_schemas(
    ds: Dataset, variant: str | None, entries: frozenset[Entry], read: TablesRead
) -> Mapping[Entry, TableSchema]:
    """The schema of each tracks table of *variant* over *entries*, by entry.

    An entry without a table of *variant* is left out. *read* holds the answers
    already read, so callers sharing it read the tracks index once per variant
    and set of entries. An entry holding two variants under ``None`` makes the
    answer empty, because the reader's identity reports it.

    Args:
        ds: The dataset whose tracks index to read.
        variant: The tracks variant, ``""`` for the unlabeled tables, or
            ``None`` for whichever each entry has.
        entries: The entries to read.
        read: The answers already read, filled in place.
    """
    key = (variant, entries)
    if key not in read:
        try:
            read[key] = tracks_table_schemas(
                ds, variant, Scope(entries=sorted(entries))
            )
        except AmbiguousTracksVariant:
            read[key] = {}
    return read[key]


def variant_track_spaces(
    ds: Dataset, variant: str | None, entries: frozenset[Entry], read: TablesRead
) -> frozenset[TrackSpace]:
    """The spaces of the tracks tables of *variant* over *entries*.

    The schemas come from the tables, or from *read* where already answered.
    """
    return table_spaces(_variant_track_schemas(ds, variant, entries, read).values())


def upstream_track_spaces(
    ds: Dataset,
    storage: str,
    run_id: str,
    entries: frozenset[Entry],
    read: TablesRead,
) -> frozenset[TrackSpace]:
    """The spaces of the tracks behind a stored track-shaped run, over *entries*.

    A run whose output is track-shaped (:func:`run_is_track_shaped`) is in the
    space of the tracks it was made from, and each of its feature inputs is
    followed by the same rule. A run that is not track-shaped, such as a run of
    embeddings, and a run without a readable ``params.json`` contribute nothing.
    A run that records the space of its output (``_output_track_space``, written
    for ``scale-to-cm`` and ``scale-to-bl`` in ``convert`` mode) is in that space,
    and its inputs are not followed. A run that records a space this release does
    not know contributes nothing and its inputs are not followed either. A run with
    no record, such as one stored by an earlier release, keeps the space of its
    input.

    A run that read ``tracks`` is read as the resolver chose its tables: each
    labeled variant on its tracks edge
    (:meth:`RunParams.consumed_tracks_variants`) over *entries*, then the
    unlabeled tables over the entries no labeled variant holds, since an
    unlabeled row loses to a labeled one. ``run_feature`` records labeled
    variants only, and records them before its scope narrows them, so the
    entries the edge does not cover are read from the unlabeled tables.

    Args:
        ds: The dataset holding the run.
        storage: The run's feature storage directory.
        run_id: The run.
        entries: The entries whose tables to read.
        read: The answers already read, as :func:`variant_track_spaces` takes.

    Returns:
        The spaces found, empty when nothing is known.
    """
    spaces: set[TrackSpace] = set()
    for params in _reached_track_runs(ds, storage, run_id):
        if params is None or params.records_unknown_output_space:
            continue
        recorded = params.output_track_space
        if recorded is not None:
            spaces.add(recorded)
        elif "tracks" in params.input_sources():
            spaces |= _tracks_read_spaces(
                ds, params.consumed_tracks_variants(), entries, read
            )
    return frozenset(spaces)


def _reached_track_runs(
    ds: Dataset, storage: str, run_id: str
) -> Iterator[RunParams | None]:
    """The recorded parameters of each track-shaped run behind a stored run.

    The run itself and each feature input it reads, followed in turn. A run that
    records the space of its output, a known one or not, ends the walk on that
    edge: its inputs say nothing about the unit of what it returned. A run that is
    not track-shaped is left out. A track-shaped run without a readable
    ``params.json`` is yielded as ``None``, and its inputs are not followed.
    """
    seen: set[tuple[str, str]] = set()
    pending: list[tuple[str, str]] = [(storage, run_id)]
    while pending:
        run = pending.pop()
        if run in seen or not run[1]:
            continue
        seen.add(run)
        if not run_is_track_shaped(ds, *run):
            continue
        params = read_linked_run_params(ds, *run).params
        yield params
        if params is not None and params.output_space_record is None:
            pending.extend(
                source for source in params.input_sources() if isinstance(source, tuple)
            )


def output_space_unrecorded(ds: Dataset, storage: str, run_id: str) -> bool:
    """Whether a track-shaped run behind a stored run records no output space it can read.

    Such a run may have changed the unit of its positions without saying so, which
    nothing can tell from its tables: one stored before the record, one whose
    ``params.json`` is lost or unreadable, and one that records a space only a later
    release knows. A run written since states the space of its output, or states
    that it keeps its input's (``_output_track_space`` of ``null``). A reader that
    must not guess, such as ``hidra`` converting by the media scale, refuses on
    ``True``.

    Args:
        ds: The dataset holding the run.
        storage: The run's feature storage directory.
        run_id: The run.

    Returns:
        ``True`` when a track-shaped run on the walk of :func:`upstream_track_spaces`
        records nothing about its output space that this release can read.
    """
    return any(
        params is None
        or not params.records_output_space
        or params.records_unknown_output_space
        for params in _reached_track_runs(ds, storage, run_id)
    )


def declared_output_space(feature: object) -> TrackSpace | None:
    """The space *feature* says its output is in, ``None`` when it keeps its input's.

    Args:
        feature: The feature instance.

    Raises:
        TypeError: If the hook answers something that is not a track space.
    """
    if not isinstance(feature, DeclaresOutputTrackSpace):
        return None
    declared: object = feature.output_track_space()
    if declared is None:
        return None
    if not is_track_space(declared):
        raise TypeError(
            f"{type(feature).__name__}.output_track_space() answered {declared!r}, "
            f"which is not a track space; the track spaces are {list(TRACK_SPACES)}"
        )
    return declared


def recorded_output_space(
    feature: object, input_spaces: AbstractSet[TrackSpace]
) -> TrackSpace | None:
    """The space ``run_feature`` records for *feature*'s output, if it differs.

    Args:
        feature: The feature instance.
        input_spaces: The spaces of the tracks the run read
            (``ResolvedScope.track_spaces``).

    Returns:
        The declared space of the output when it is not the one space of the
        input, and ``None`` otherwise, which a reader takes as the input's space.
    """
    declared = declared_output_space(feature)
    if declared is None or set(input_spaces) == {declared}:
        return None
    return declared


def _tracks_read_spaces(
    ds: Dataset,
    variants: frozenset[str],
    entries: frozenset[Entry],
    read: TablesRead,
) -> frozenset[TrackSpace]:
    """The spaces of the tables a run over *variants* read for *entries*."""
    return table_spaces(_tracks_read_schemas(ds, variants, entries, read))


def _tracks_read_schemas(
    ds: Dataset,
    variants: frozenset[str],
    entries: frozenset[Entry],
    read: TablesRead,
) -> list[TableSchema]:
    """The schemas of the tables a run over *variants* read for *entries*."""
    schemas: list[TableSchema] = []
    covered: set[Entry] = set()
    for variant in sorted(variant for variant in variants if variant):
        tables = _variant_track_schemas(ds, variant, entries, read)
        schemas.extend(tables.values())
        covered.update(tables)
    remainder = entries - covered
    if remainder:
        schemas.extend(_variant_track_schemas(ds, "", remainder, read).values())
    return schemas


def warn_of_unknown_spaces(ds: Dataset, feature: Feature, scope: ResolvedScope) -> None:
    """Warn once when a run reads tracks whose space nothing names.

    A table of a schema that is not registered, and that records no space, is
    read by a feature that does not accept every space, because refusing it would
    stop datasets that work. The tables are those of a ``tracks`` input, and those
    behind a track-shaped feature input of unknown space. Over views they are
    those of every camera's variant, also of an entry whose cameras' tables
    record different schemas, and those behind each camera's track-shaped run of
    unknown space.

    Args:
        ds: The dataset that holds the runs and the tables.
        feature: The feature about to run.
        scope: What the run resolved.
    """
    if feature_track_spaces(feature) >= frozenset(TRACK_SPACES):
        return
    inputs = feature.inputs
    views = views_of(feature)
    reads_tracks = "tracks" in inputs.root
    if views is None and not (
        reads_tracks or getattr(type(inputs), "_track_input", False)
    ):
        return
    tables: list[TableSchema] = []
    if reads_tracks:
        tables += [
            table
            for entry in scope.entries
            if (table := scope.table_schema(entry)) is not None
        ]
    read: TablesRead = {}
    items = inputs.root if views is None else [view for _, view in views.ordered()]
    if views is not None:
        for variant in sorted(item for item in items if isinstance(item, str)):
            tables += _variant_track_schemas(
                ds, variant, frozenset(scope.entries), read
            ).values()
    feature_inputs = iter(scope.feature_inputs)
    for item, spaces in zip(items, scope.input_track_spaces, strict=False):
        if isinstance(item, str):
            continue
        storage, run_id = next(feature_inputs, (item.feature, item.run_id or ""))
        if spaces:
            continue
        for params in _reached_track_runs(ds, storage, run_id):
            if (
                params is not None
                and not params.records_unknown_output_space
                and params.output_track_space is None
                and "tracks" in params.input_sources()
            ):
                tables += _tracks_read_schemas(
                    ds,
                    params.consumed_tracks_variants(),
                    frozenset(scope.entries),
                    read,
                )
    unknown = sorted(
        {
            table.name
            for table in tables
            if table.name
            and get_track_schema(table.name) is None
            and table_space(table) is None
        }
    )
    if unknown:
        remedies = " ".join(uninstalled_schema_remedy(name) for name in unknown)
        warnings.warn(
            f"{feature.name} reads tracks of schema "
            f"{', '.join(repr(name) for name in unknown)}, which is not registered "
            f"and records no space. Nothing checks their unit. {remedies}",
            UserWarning,
            stacklevel=2,
        )
