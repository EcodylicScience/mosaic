"""Track schema system for validating standardized track DataFrames."""

from __future__ import annotations

import inspect
from collections.abc import Iterable
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, replace
from typing import Final

import pandas as pd

from mosaic.core.pose_columns import keypoint_suffixes
from mosaic.core.spaces import TrackSpace, is_track_space
from mosaic.entry_points import (
    NAMESPACED_NAME,
    InstalledOrigin,
    InstalledState,
    InstanceGroup,
    load_installed_instances,
    loading_entry_point,
)

_NO_COLUMNS: AbstractSet[str] = frozenset()
"""The empty column set, as a typed immutable default for the optional fields."""

__all__ = [
    "ARENA_COLUMN",
    "DERIVED_COLUMNS",
    "GAZE_COLUMNS",
    "HEAD_COLUMNS",
    "LEGACY_SCHEMA",
    "LMT_COLUMNS",
    "TRACK_SCHEMAS",
    "TRACK_SCHEMA_GROUP",
    "TableSchema",
    "ForbiddenTrackColumnError",
    "IncompleteTrackColumnsError",
    "TrackSchema",
    "TrackSchemaError",
    "TrackSchemaRecordError",
    "UnknownTrackSchemaError",
    "builtin_track_schemas",
    "ensure_table_schema",
    "ensure_track_schema",
    "ensure_track_schemas_registered",
    "get_track_schema",
    "keypoint_families",
    "nearest_builtin_schema",
    "refused_track_schemas",
    "register_track_schema",
    "registered_track_schemas",
    "schema_family",
    "schema_record",
    "schema_space",
    "schema_spaces",
    "table_family",
    "table_space",
    "table_spaces",
    "track_schema_origin",
    "uninstalled_schema_remedy",
]

TRACK_SCHEMA_GROUP: Final = "mosaic.track_schemas"
"""The entry point group in which an installed package declares track schemas."""

INSTALLED_STATE: Final = InstalledState()
"""What the load of the ``mosaic.track_schemas`` group has found."""

LEGACY_SCHEMA = "trex_v1"
"""What a tracks row with no recorded schema is.

The column was added after ``trex_v1`` was the only schema there was, so a blank
cell is not an unknown -- it is that one, stated by omission. Every reader that
has to decide what an unrecorded schema means reads it from here, so the two
that ask -- the scope check in ``pipeline.manifest`` and the crop features'
units guard -- cannot drift into answering differently.
"""


@dataclass(frozen=True)
class TrackSchema:
    """What a standardized track table must contain to answer to a name.

    Attributes:
        name: The registry key, and the name a converter declares it emits.
        required: Exact column names that must exist.
        required_prefixes: Prefixes of which at least one column each must exist.
        recommended: Warn-only column names.
        forbidden: Column names that must **not** be present. Checked as a
            named, closed list -- an unlisted column is still accepted, so the
            promise that additive columns are back-compatible survives intact.
        extends: The schema this one builds on, resolved at registration. Its
            required, prefix, recommended and forbidden sets are merged in, so a
            superset declares only its additions rather than restating a base
            that would then drift.
        allows: Columns this schema lifts from the base's ``forbidden`` set. How
            a tracker that genuinely *measures* a quantity the base treats as
            derived says so.
        optional_text: Columns a table may omit, and that hold text or nulls
            when present. Merged from the base like ``forbidden``.
        space: The :data:`TrackSpace` every spatial column is in. Inherited
            through ``extends``, which may not change it: a family is one space,
            which is what makes refusing a mixture of families mean something.
        pose_axes: The axes every keypoint carries, as column-prefix suffixes
            (``("X", "Y", "Z")`` means ``poseX{k}``, ``poseY{k}``, ``poseZ{k}``).
            When set, a keypoint present on some of these axes but not all of
            them raises, whatever ``strict`` says. Empty checks nothing, which is
            what every 2D schema declares. Inherited through ``extends``, which
            may not change it.
        all_or_none: Column groups that must be present entirely or not at all,
            such as a gaze ray's origin and direction. A partial group raises,
            whatever ``strict`` says. Concatenated with the base's groups on
            ``extends``.
        description: Human-readable summary, surfaced in validation output.

    The set fields are typed ``AbstractSet[str]`` rather than ``frozenset[str]``
    so a caller may pass a plain ``set`` literal, which is how every registration
    below reads. They were previously annotated ``Set[str] = None`` -- a default
    the annotation forbids, which basedpyright strict rejects on sight.

    ``recommended`` matches exact names while ``required_prefixes`` matches
    prefixes, so a prefix-shaped optional family (``poseP0``, ``poseP1``, ...)
    cannot be expressed as recommended: the literal ``"poseP"`` would match no
    column and report missing on every table. Such families are simply left
    undeclared rather than given a check that always fails.
    """

    name: str
    required: AbstractSet[str] = _NO_COLUMNS
    required_prefixes: AbstractSet[str] = _NO_COLUMNS
    recommended: AbstractSet[str] = _NO_COLUMNS
    forbidden: AbstractSet[str] = _NO_COLUMNS
    extends: str | None = None
    allows: AbstractSet[str] = _NO_COLUMNS
    optional_text: AbstractSet[str] = _NO_COLUMNS
    space: TrackSpace | None = None
    pose_axes: tuple[str, ...] = ()
    all_or_none: tuple[AbstractSet[str], ...] = ()
    description: str = ""


TRACK_SCHEMAS: dict[str, TrackSchema] = {}

_MODULES: Final[dict[str, str]] = {}
"""The module that registered each name of :data:`TRACK_SCHEMAS`."""


def register_track_schema(schema: TrackSchema) -> None:
    """Register *schema* under its declared name, resolving ``extends`` now.

    A name holds one definition, because the tables on disk record the name
    alone. A different definition under a held name is refused unless the module
    that registered the name makes the call. A notebook cell that is run again
    therefore replaces its schema. An equal definition registers from any module. Equality
    is of the resolved schemas and leaves ``description`` out.

    Resolution is eager rather than walked at validation time, so a base that is
    not registered fails at import -- where the traceback names the schema doing
    the extending -- instead of on the first table validated against it.

    Raises:
        UnknownTrackSchemaError: If ``extends`` names a schema that is not
            registered yet. Registration order is therefore base-before-derived,
            which is also the order they read in.
        TrackSchemaError: If an extension declares a ``space`` or ``pose_axes``
            different from its base's. A family is one space: register a root
            schema for another.
        ValueError: If another module holds the name with a different
            definition. Not a :class:`TrackSchemaError`, which the conversion
            loops read as an answer about a table.
    """
    frame = inspect.currentframe()
    caller = None if frame is None else frame.f_back
    module = "" if caller is None else str(caller.f_globals.get("__name__", ""))
    _register(schema, module)


def _register(schema: TrackSchema, module: str) -> None:
    """Register *schema* as the module *module* registers it."""
    if schema.extends is not None:
        base = get_track_schema(schema.extends)
        if base is None:
            known = ", ".join(sorted(TRACK_SCHEMAS)) or "(none registered)"
            raise UnknownTrackSchemaError(
                f"Schema {schema.name!r} extends {schema.extends!r}, which is not "
                f"registered. Known: {known}"
            )
        if (
            schema.space is not None
            and base.space is not None
            and schema.space != base.space
        ):
            raise TrackSchemaError(
                f"Schema {schema.name!r} declares space {schema.space!r}, but it "
                f"extends {base.name!r}, whose space is {base.space!r}. A family is "
                f"one space: register a root schema for a different one."
            )
        if schema.pose_axes and schema.pose_axes != base.pose_axes:
            raise TrackSchemaError(
                f"Schema {schema.name!r} declares pose axes {schema.pose_axes}, but "
                f"it extends {base.name!r}, whose pose axes are {base.pose_axes}."
            )
        schema = replace(
            schema,
            required=base.required | schema.required,
            required_prefixes=base.required_prefixes | schema.required_prefixes,
            recommended=base.recommended | schema.recommended,
            forbidden=(base.forbidden | schema.forbidden) - schema.allows,
            optional_text=base.optional_text | schema.optional_text,
            space=base.space if base.space is not None else schema.space,
            pose_axes=base.pose_axes,
            all_or_none=base.all_or_none + schema.all_or_none,
        )
    held = TRACK_SCHEMAS.get(schema.name)
    if held is not None:
        owner = _MODULES.get(schema.name, "")
        equal = replace(held, description="") == replace(schema, description="")
        if owner != module and not equal:
            raise ValueError(
                f"The track schema {schema.name!r} is registered by the module "
                f"{owner!r}, and the module {module!r} cannot register a different "
                "definition under it. Give the schema a name of its own."
            )
        if owner != module:
            module = owner
    TRACK_SCHEMAS[schema.name] = schema
    _MODULES[schema.name] = module


def _is_builtin(name: str) -> bool:
    return _MODULES.get(name, "").startswith("mosaic.")


def builtin_track_schemas() -> dict[str, TrackSchema]:
    """Return the schemas that ship with mosaic, by name.

    A schema counts as built in when a module under ``mosaic.`` registered it, so
    one that a notebook, a test or an installed package registers is not one. The
    generated reference and the README counts read this set.
    """
    return {name: schema for name, schema in TRACK_SCHEMAS.items() if _is_builtin(name)}


def nearest_builtin_schema(schema_name: str) -> str | None:
    """The first built-in schema on the ``extends`` chain of *schema_name*.

    The schema itself when it is built in, and ``None`` when the chain holds no
    built-in or the name is not registered.
    """
    seen: set[str] = set()
    current: str | None = schema_name
    while current is not None and current not in seen:
        seen.add(current)
        schema = TRACK_SCHEMAS.get(current)
        if schema is None:
            return None
        if _is_builtin(current):
            return current
        current = schema.extends
    return None


@dataclass(frozen=True, slots=True)
class TableSchema:
    """The schema that one tracks table records.

    Attributes:
        name: The ``std_format`` cell, ``""`` for a row written before that column.
        base: The ``std_format_base`` cell, the nearest built-in schema that the
            schema builds on, ``""`` when none is recorded.
        space: The ``std_format_space`` cell, ``""`` when none is recorded. Text,
            so that a space which only a later release knows is copied.
    """

    name: str
    base: str = ""
    space: str = ""


def schema_record(schema_name: str) -> TableSchema:
    """What a row of a table of *schema_name* records.

    The nearest built-in schema on the ``extends`` chain and the space, from the
    registry. Both are blank for a name that is not registered.
    """
    schema = get_track_schema(schema_name)
    if schema is None:
        return TableSchema(schema_name)
    return TableSchema(
        schema_name, nearest_builtin_schema(schema_name) or "", schema.space or ""
    )


def ensure_track_schemas_registered() -> bool:
    """Register every schema that installed packages declare, once per process.

    An entry point of ``mosaic.track_schemas`` names a :class:`TrackSchema` under
    its ``name``. An entry point that is refused is recorded in
    :func:`refused_track_schemas` and not registered, and this call does not raise
    for it. The built-ins are registered when this module is imported.

    Returns:
        ``False`` when the call is made while the load runs on the same thread,
        from a plugin module. Not every entry point is decided then.
    """
    INSTALLED_STATE.load_once(_load_installed_schemas)
    return INSTALLED_STATE.loaded


def registers_from_schema_module(cls: type) -> bool:
    """Whether *cls* is being registered by the import of a schema's entry point.

    A converter that such a module decorates is registered before the load of its
    own group, which therefore has to be told of it.
    """
    origin = loading_entry_point()
    return (
        origin is not None
        and origin.group == TRACK_SCHEMA_GROUP
        and not cls.__module__.startswith("mosaic.")
    )


def get_track_schema(schema_name: str) -> TrackSchema | None:
    """Return the schema registered as *schema_name*, loading the group for it.

    A name that is registered answers at once. During the load, a name whose
    entry point is not decided yet is decided first.
    """
    schema = TRACK_SCHEMAS.get(schema_name)
    if schema is None:
        loaded = ensure_track_schemas_registered()
        if not loaded and INSTALLED_STATE.decide is not None:
            INSTALLED_STATE.decide(schema_name)
        schema = TRACK_SCHEMAS.get(schema_name)
    return schema


def registered_track_schemas() -> dict[str, TrackSchema]:
    """Return every registered schema by name, the installed ones loaded."""
    _ = ensure_track_schemas_registered()
    return dict(TRACK_SCHEMAS)


def track_schema_origin(schema_name: str) -> InstalledOrigin | None:
    """Return the entry point and distribution of an installed schema.

    ``None`` for a built-in, and for a schema that a module registered itself.
    """
    _ = ensure_track_schemas_registered()
    return INSTALLED_STATE.origins.get(schema_name)


def refused_track_schemas() -> dict[str, str]:
    """Return each refused entry point's name and the message that says why."""
    _ = ensure_track_schemas_registered()
    return dict(INSTALLED_STATE.refusals)


def _name_problem(name: str) -> str | None:
    """Why *name* cannot name an installed schema, or ``None``."""
    if NAMESPACED_NAME.fullmatch(name):
        return None
    return (
        "does not name a namespace and a name joined by '__' "
        "(lowercase letters, digits and '_')"
    )


def _object_problem(name: str, schema: TrackSchema) -> str | None:
    """Why *schema* cannot be the schema of the entry point *name*, or ``None``."""
    if schema.name != name:
        return f"holds a schema named {schema.name!r}, not {name!r}"
    base = None if schema.extends is None else TRACK_SCHEMAS.get(schema.extends)
    if schema.extends is not None and base is None:
        # The registration refuses it and names the base.
        return None
    if schema.space is None and (base is None or base.space is None):
        return "holds a schema with no space, neither declared nor inherited"
    return None


def _load_installed_schemas() -> None:
    """Load every entry point of ``mosaic.track_schemas``."""
    load_installed_instances(
        InstanceGroup(
            group=TRACK_SCHEMA_GROUP,
            noun="track schema",
            base=TrackSchema,
            registry=TRACK_SCHEMAS,
            state=INSTALLED_STATE,
            builtin_names=frozenset(builtin_track_schemas()),
            register=_register,
            name_problem=_name_problem,
            object_problem=_object_problem,
            requires=lambda schema: schema.extends,
        )
    )


class TrackSchemaError(ValueError):
    """A table failed schema validation under ``strict=True``.

    Named rather than a bare ``ValueError`` so the conversion loops can let it
    through their "warn and keep going" handlers. Those exist so one broken file
    does not end a batch, which is right -- but they also swallowed the refusal a
    caller had explicitly asked for, turning ``strict_schema=True`` into a printed
    line and a silently smaller dataset. A ``ValueError`` subclass, so any caller
    already catching that keeps working.
    """


class TrackSchemaRecordError(TrackSchemaError):
    """A table's recorded base or space differs from its installed schema's."""


class UnknownTrackSchemaError(TrackSchemaError):
    """A caller named a schema that is not registered.

    A subclass of :class:`TrackSchemaError` for one reason: the conversion loops
    catch that class ahead of their bare ``except Exception`` and re-raise it, so
    naming a schema that does not exist aborts the batch. Were this a plain
    ``ValueError`` the warn-and-continue handler would swallow it per entry and
    the run would report success over a dataset nothing had validated.

    Distinct from ``TrackSchemaError`` because the two say different things: that
    one means the data is wrong, this one means the *request* is -- a typo, or a
    module whose registration was never imported.
    """


class ForbiddenTrackColumnError(TrackSchemaError):
    """A table carries a column its schema declares must not be present.

    **Raised regardless of ``strict``**, unlike a missing required column, and
    the asymmetry is deliberate. A missing column leaves a table that is merely
    incomplete: a reader asking for it gets a ``KeyError`` naming it. A
    *forbidden* column leaves a table that is confidently wrong -- a ``SPEED``
    in centimetres per second sitting in a pixel-native table reads as a
    perfectly good number, and every distance and threshold computed from it is
    off by a constant nobody recorded. Warning about that and continuing writes
    the bad table to disk, which is the failure this class exists to prevent.

    A converter whose tracker genuinely *measures* one of these declares a
    schema that ``allows`` it, which is what ``trex_v2`` does.
    """


class IncompleteTrackColumnsError(TrackSchemaError):
    """A table carries part of a column group its schema says is all or nothing.

    Raised regardless of ``strict``, for the reason a forbidden column is: the
    table is not merely incomplete but misleading. A keypoint with ``poseX``,
    ``poseY`` and no ``poseZ`` in a 3D table reads to every pair-shaped helper as
    a perfectly good 2D keypoint, and a gaze origin without its direction is a
    point nobody can tell from a measured one.
    """


def schema_family(schema_name: str) -> str:
    """The root of *schema_name*'s ``extends`` chain.

    Two schemas share a family when one guarantees everything the other's base
    does, which is the question a reader mixing tables has to answer: ``trex_v2``
    extends ``mosaic_v1``, so a feature reading the columns ``mosaic_v1``
    promises gets the same meaning from either. ``trex_v1`` is its own family --
    its spatial columns are centimetres and its ``X`` is a head position -- so
    mixing one with a ``mosaic_v1`` table is mixing units and landmarks.

    Deliberately total, never raising. An unregistered name (including the empty
    cell an index row written before schemas were recorded carries) is its own
    family: this classifies rows in order to *refuse* a bad mixture, and a
    classifier that throws on the unknown case cannot report the mixture it was
    called to find.
    """
    seen: set[str] = set()
    current = schema_name
    while current not in seen:
        seen.add(current)
        schema = get_track_schema(current)
        if schema is None or schema.extends is None:
            return current
        current = schema.extends
    return current


def keypoint_families(schema_name: str) -> frozenset[str]:
    """The column families of a table of *schema_name* that holds keypoints.

    ``poseX`` and ``poseY``, and ``pose`` plus each further axis of the schema's
    ``pose_axes``, which is ``poseZ`` for a 3D schema. Total, like
    :func:`schema_family`: a name that is not registered has the two planar ones.
    """
    schema = get_track_schema(schema_name)
    axes = ("X", "Y", *(() if schema is None else schema.pose_axes))
    return frozenset(f"pose{axis}" for axis in axes)


def schema_space(schema_name: str) -> TrackSpace | None:
    """The :data:`TrackSpace` of *schema_name*'s family, or ``None`` if unknown.

    A blank name is the legacy schema, the same reading ``schema_family``'s
    callers give an index row written before the column existed. Total, like
    ``schema_family``: a name that is not registered in this process, or a
    schema that declares no space, answers ``None`` rather than raising. A caller
    deciding whether to *draw* a table treats ``None`` as "cannot say" and warns,
    because refusing would stop a legitimate pixel table whose schema was
    registered by code this process never ran.
    """
    schema = get_track_schema(schema_family(schema_name or LEGACY_SCHEMA))
    return None if schema is None else schema.space


def schema_spaces(schema_names: Iterable[str]) -> frozenset[TrackSpace]:
    """The :data:`TrackSpace` of each of *schema_names*, those it can name.

    The one rule by which a run and a plan judge the spaces of the tracks tables
    they read: :func:`schema_space` of each, a schema that answers ``None``
    contributing nothing.
    """
    spaces: set[TrackSpace] = set()
    for name in schema_names:
        space = schema_space(name)
        if space is not None:
            spaces.add(space)
    return frozenset(spaces)


def _installed_as_recorded(table: TableSchema) -> TrackSchema | None:
    """The registered schema of *table*, checked against what the row records.

    A blank name is the legacy schema.

    Raises:
        TrackSchemaRecordError: The row records a base or a space, and the
            registered schema has another.
    """
    name = table.name or LEGACY_SCHEMA
    schema = get_track_schema(name)
    if schema is None or not (table.base or table.space):
        return schema
    installed = schema_record(name)
    if (table.base, table.space) == (installed.base, installed.space):
        return schema
    origin = track_schema_origin(name)
    source = "" if origin is None else f" of {origin.describe()}"
    raise TrackSchemaRecordError(
        f"A tracks row of schema {name!r} records base {table.base or '(none)'!r} and "
        f"space {table.space or '(none)'!r}, and the registered schema{source} has "
        f"base {installed.base or '(none)'!r} and space "
        f"{installed.space or '(none)'!r}. Install the version of the package that "
        "wrote the table, or convert it again with --overwrite."
    )


def table_family(table: TableSchema) -> str:
    """The family of the table that *table* describes.

    The registry's answer for a registered schema. For another one, the family of
    the recorded base, or the name itself when the row records none. A blank name
    is the legacy schema.

    Raises:
        TrackSchemaRecordError: As the registry and the record disagree.
    """
    name = table.name or LEGACY_SCHEMA
    if _installed_as_recorded(table) is None and table.base:
        return schema_family(table.base)
    return schema_family(name)


def table_space(table: TableSchema) -> TrackSpace | None:
    """The space of the table that *table* describes, ``None`` when it is unknown.

    The registry's answer for a registered schema, else the recorded one, which
    is unknown when this release has no such space. A blank name is the legacy
    schema.

    Raises:
        TrackSchemaRecordError: As the registry and the record disagree.
    """
    schema = _installed_as_recorded(table)
    if schema is not None:
        return schema.space
    return table.space if is_track_space(table.space) else None


def table_spaces(tables: Iterable[TableSchema]) -> frozenset[TrackSpace]:
    """The space of each of *tables*, those it can name (:func:`table_space`).

    Raises:
        TrackSchemaRecordError: As the registry and a record disagree.
    """
    return frozenset(
        space for table in set(tables) if (space := table_space(table)) is not None
    )


def _incomplete_keypoints(
    column_names: AbstractSet[str], pose_axes: tuple[str, ...]
) -> list[str]:
    """The keypoints present on some of *pose_axes* but not on all of them.

    A keypoint is named by the suffix after ``pose{axis}``, a number or a name.
    """
    by_axis = {
        axis: set(keypoint_suffixes(column_names, f"pose{axis}")) for axis in pose_axes
    }
    named_anywhere = {suffix for suffixes in by_axis.values() for suffix in suffixes}
    incomplete = {
        suffix
        for suffix in named_anywhere
        if any(suffix not in suffixes for suffixes in by_axis.values())
    }
    ordered = keypoint_suffixes((f"pose{suffix}" for suffix in incomplete), "pose")
    return [f"keypoint {suffix}" for suffix in ordered]


def uninstalled_schema_remedy(schema_name: str) -> str:
    """What to do about a schema that is not registered.

    The recorded refusal when an entry point of the name was refused, else how a
    schema comes to be registered.
    """
    refusal = refused_track_schemas().get(schema_name)
    if refusal is not None:
        return refusal
    return (
        f"Install the package that declares {schema_name!r} in the entry point group "
        f"{TRACK_SCHEMA_GROUP!r}, or, for a schema that a module registers itself, "
        "import that module so that it calls register_track_schema, in the process "
        "that runs the step."
    )


def ensure_track_schema(
    df: pd.DataFrame,
    schema_name: str,
    strict: bool = False,
    source: str = "",
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Validate that *df* satisfies the schema registered as *schema_name*.

    Args:
        df: The table to validate. Never modified.
        schema_name: A registered schema name.
        strict: Raise :class:`TrackSchemaError` when a required column or prefix
            is missing, rather than printing a report.
        source: Optional identifier (file path or sequence key) included in log
            and error messages, so the offending file can be located when
            batch-converting.

    Returns:
        ``(df, report)`` where *report* holds ``missing_required``,
        ``missing_prefixes``, ``missing_recommended`` and ``forbidden_present``.

    Raises:
        UnknownTrackSchemaError: If *schema_name* is not registered. Unknown used
            to return an empty report, which validated nothing **and** silently
            disarmed ``strict=True``, because the strict check sits below that
            early return. A dataset naming a schema that does not exist got no
            validation and no warning, and the failure surfaced later as a
            missing column deep in a feature.
        ForbiddenTrackColumnError: If the table carries a column the schema
            forbids. Raised whatever *strict* says -- see the class docstring.
        IncompleteTrackColumnsError: If a keypoint lacks one of the schema's
            ``pose_axes``, or an ``all_or_none`` group is partly present. Raised
            whatever *strict* says.
        TrackSchemaError: If *strict* and a required column or prefix is missing.
    """
    schema = get_track_schema(schema_name)
    if schema is None:
        known = ", ".join(sorted(TRACK_SCHEMAS)) or "(none registered)"
        src_tag = f" (validating {source})" if source else ""
        raise UnknownTrackSchemaError(
            f"No track schema registered as {schema_name!r}{src_tag}. Known: {known}. "
            f"{uninstalled_schema_remedy(schema_name)}"
        )
    return _validate(df, schema, strict, source)


def ensure_table_schema(
    df: pd.DataFrame,
    table: TableSchema,
    *,
    carried: AbstractSet[str] = frozenset(),
    source: str = "",
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Validate a table derived from a row that records *table*, as not strict.

    A registered schema is checked as :func:`ensure_track_schema` checks it. A
    schema that is not registered is checked against the recorded base, and a
    column that the base forbids is accepted when *carried*, the columns of the
    source table, holds it: the missing schema allowed it. A blank name is the
    legacy schema.

    Args:
        df: The table to validate. Never modified.
        table: What the source row records of its schema.
        carried: The column names of the source table.
        source: As :func:`ensure_track_schema` takes.

    Raises:
        TrackSchemaRecordError: The record differs from the registered schema.
        UnknownTrackSchemaError: The schema is not registered, and the row
            records no base that is.
        TrackSchemaError: As :func:`ensure_track_schema` raises.
    """
    name = table.name or LEGACY_SCHEMA
    if _installed_as_recorded(table) is None and table.base:
        base = get_track_schema(table.base)
        if base is not None:
            src_tag = f" {source}:" if source else ""
            print(
                f"[schema:{name}]{src_tag} not registered; checked against its "
                f"recorded base {table.base!r}"
            )
            allowed = replace(
                base, name=name, forbidden=base.forbidden - frozenset(carried)
            )
            return _validate(df, allowed, False, source)
    return ensure_track_schema(df, name, source=source)


def _validate(
    df: pd.DataFrame, schema: TrackSchema, strict: bool, source: str
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Check *df* against *schema*, as :func:`ensure_track_schema` describes."""
    schema_name = schema.name
    # Stringified once, and every check reads this rather than ``df.columns``: a
    # non-string label (an integer column name survives a parquet round trip)
    # would silently match nothing under a ``startswith`` and compare unequal to
    # every required name.
    labels: list[object] = list(df.columns)
    column_names = frozenset(str(label) for label in labels)

    missing_required = sorted(c for c in schema.required if c not in column_names)
    missing_prefixes = sorted(
        prefix
        for prefix in schema.required_prefixes
        if not any(name.startswith(prefix) for name in column_names)
    )
    missing_recommended = sorted(c for c in schema.recommended if c not in column_names)
    forbidden_present = sorted(c for c in schema.forbidden if c in column_names)

    report = {
        "missing_required": missing_required,
        "missing_prefixes": missing_prefixes,
        "missing_recommended": missing_recommended,
        "forbidden_present": forbidden_present,
    }
    src_tag = f" {source}" if source else ""
    for column in sorted(schema.optional_text & column_names):
        strange = [cell for cell in df[column].dropna() if not isinstance(cell, str)]
        if strange:
            kind = type(strange[0]).__name__
            message = (
                f"Schema '{schema_name}'{src_tag} reads '{column}' as text, and "
                f"the table holds a {kind} there. Write the names as text."
            )
            raise TrackSchemaError(message)
    if forbidden_present:
        derived = [c for c in forbidden_present if c in DERIVED_COLUMNS]
        other = [c for c in forbidden_present if c not in DERIVED_COLUMNS]
        reasons: list[str] = []
        if derived:
            reasons.append(
                f"{derived} are derived quantities a feature computes, not "
                f"measurements a tracker reports; a tracker that genuinely measures "
                f"one declares a schema that allows it."
            )
        if other:
            reasons.append(
                f"{other} cannot appear in this schema at all; its description "
                f"says why."
            )
        raise ForbiddenTrackColumnError(
            f"Schema '{schema_name}'{src_tag} forbids {forbidden_present}. "
            + " ".join(reasons)
        )
    if schema.pose_axes:
        incomplete = _incomplete_keypoints(column_names, schema.pose_axes)
        if incomplete:
            raise IncompleteTrackColumnsError(
                f"Schema '{schema_name}'{src_tag} keypoints carry every one of "
                f"{list(schema.pose_axes)} or none, and {incomplete[:5]}"
                f"{' (+more)' if len(incomplete) > 5 else ''} carry only some."
            )
    for group in schema.all_or_none:
        present = sorted(c for c in group if c in column_names)
        if present and len(present) != len(group):
            missing = sorted(c for c in group if c not in column_names)
            raise IncompleteTrackColumnsError(
                f"Schema '{schema_name}'{src_tag} carries {present} without "
                f"{missing}; those columns are present together or not at all."
            )
    if strict and (missing_required or missing_prefixes):
        raise TrackSchemaError(
            f"Schema '{schema_name}'{src_tag} validation failed: {report}"
        )
    if missing_required or missing_prefixes or missing_recommended:
        print(f"[schema:{schema_name}]{src_tag} Validation report -> {report}")
    return df, report


# Default T-Rex-like schema (flexible): must have these core columns; poseX/poseY
# are prefix-validated.
#
# Note on `group`: it is a *required column* but may be the empty string. `group`
# is an optional, coarse namespace that — together with `sequence` — forms the
# composite identity/filename key (`<group>__<seq>`, or just `<seq>` when group is
# empty). It is NOT the canonical way to categorize/group sequences for analysis:
# flexible, redefinable grouping is done with tags (owned by mosaic-api), and an
# arbitrary tag-resolved subset can be run via
# `run_feature(scope=Scope(entries=[(group, seq), ...]))`.
# `group` keeps a structural meaning only in a continuous group, which names one
# recording divided into sequences (`DatasetManifest.continuous_groups`,
# core/recording.py).
register_track_schema(
    TrackSchema(
        name="trex_v1",
        required={
            "frame",
            "time",
            "id",
            "group",
            "sequence",
        },
        required_prefixes={"poseX", "poseY"},
        recommended={
            "X#wcentroid",
            "Y#wcentroid",
            "SPEED",
            "ANGLE",
        },
        space="plane_cm",
        description="Minimal T-Rex-like per-frame, per-id tracks with centroid/pose columns. "
        "`group` is required but may be empty (an optional namespace, not the "
        "canonical grouping -- use tags / run_feature(scope=Scope(entries=...)) "
        "for that).",
    )
)


DERIVED_COLUMNS: AbstractSet[str] = frozenset(
    {
        "VX",
        "VY",
        "VZ",
        "AX",
        "AY",
        "AZ",
        "SPEED",
        "SPEED#centroid",
        "SPEED#pcentroid",
        "SPEED#wcentroid",
        "ANGLE",
        "ANGULAR_V",
        "ANGULAR_A",
        "ANGULAR_V#centroid",
        "ANGULAR_A#centroid",
        "X#wcentroid",
        "Y#wcentroid",
    }
)
"""Quantities a feature computes rather than a tracker measures.

Forbidden by ``mosaic_v1`` and allowed by ``trex_v2``, from this one list, so the
two cannot drift into disagreeing about which columns the distinction covers.

Every one of these was, at some point, written by a *converter* that derived it:
velocity by ``np.gradient``, speed by ``hypot``, heading by a principal-component
fit whose sign is arbitrary, and a ``#wcentroid`` pair that was a verbatim copy of
``X``/``Y``. Presented in the table they read as tracker output, which is what
made them worth forbidding rather than merely not writing -- the numbers are
plausible, so nothing downstream can tell a measurement from a guess.

A tracker that genuinely reports one of these is not the exception this list
overlooks; it is what ``allows`` is for.
"""


ARENA_COLUMN: Final = "arena"
"""The optional text column naming the arena of a row's body center.

The ``assign-arenas`` op writes it. A table without it has no arenas, and every
feature reads it as before.
"""

STANDARD_OPTIONAL_TEXT: AbstractSet[str] = frozenset({ARENA_COLUMN})
"""The optional text columns of the standard schemas, shared like the required ones."""


STANDARD_COLUMNS: AbstractSet[str] = frozenset(
    {
        "frame",
        "time",
        "id",
        "group",
        "sequence",
        "X",
        "Y",
    }
)
"""What every standard table must carry, whatever its unit.

Named once because two schema *families* require it -- ``mosaic_v1`` in pixels
and ``mosaic_cm_v1`` in centimetres. The second cannot inherit it, since
extending would put it in the pixel family and make the two mixable, which is the
one thing they must not be. So the set is shared here instead, and a column added
to the contract cannot reach one family and miss the other.
"""


register_track_schema(
    TrackSchema(
        name="mosaic_v1",
        required=STANDARD_COLUMNS,
        optional_text=STANDARD_OPTIONAL_TEXT,
        forbidden=DERIVED_COLUMNS,
        space="image_px",
        description=(
            "The tracker-neutral standard: per-frame, per-id tracks in video "
            "pixels. `X`/`Y` are the individual's body center -- for a pose-only "
            "tracker the mean of that frame's keypoints, for one that measures a "
            "centroid its own. A point model, which reports one position per "
            "detection and no centroid, writes the point it was trained on, and "
            "a pose with one keypoint writes that keypoint; either is the body "
            "center only when the annotated point was. Keypoints are optional: a centroid-only tracker "
            "emits none rather than copying `X`/`Y` into a fabricated `poseX0`, "
            "and the features that need keypoints refuse without them. Every "
            "spatial column is pixels; a physical unit is a feature, not a "
            "column. Derived quantities are computed by features, where the "
            "method is chosen and recorded, and the names in `DERIVED_COLUMNS` "
            "are forbidden. A converter may carry a column that its source file "
            "records, under the source's name or a declared rename, as recorded "
            "data: a tracker's smoothed position, per-frame distance or heading. "
            "It computes none of them. `group` is required but may be empty."
        ),
    )
)


register_track_schema(
    TrackSchema(
        name="trex_v2",
        extends="mosaic_v1",
        allows=DERIVED_COLUMNS,
        description=(
            "`mosaic_v1` plus what TRex genuinely measures, unscaled to pixels. "
            "TRex reports speed and heading itself, and a weighted centroid "
            "distinct from its blob centroid, so none of the derived set is "
            "forbidden here. `X`/`Y` carry the body center (TRex's `#wcentroid`), "
            "or the point a point model was trained on when TRex runs on one, "
            "and TRex's own bare `X`/`Y` -- which are the *head*, and present "
            "only where posture was calculated -- are kept as `X#head`/`Y#head`."
        ),
    )
)


LMT_COLUMNS: AbstractSet[str] = frozenset(
    {"Z#mass", "Z#front", "Z#back", "rearing", "look_up", "look_down"}
)
"""What an ``lmt_v1`` table carries beyond ``mosaic_v1``, from Live Mouse Tracker.

``Z#mass``, ``Z#front`` and ``Z#back`` are the heights of the body center, the
nose and the tail base above the cage floor, in millimeters. ``rearing``,
``look_up`` and ``look_down`` are the tracker's per-detection booleans, with a
missing cell where the database stores NULL.
"""


register_track_schema(
    TrackSchema(
        name="lmt_v1",
        extends="mosaic_v1",
        required=LMT_COLUMNS,
        description=(
            "`mosaic_v1` plus what Live Mouse Tracker measures in depth, which "
            "its recordings hold per detection. `X`/`Y` and the keypoints "
            "(`poseX0`/`poseY0` the nose, `poseX1`/`poseY1` the tail base) are "
            "pixels with y down, as `mosaic_v1` has them. The three `Z#` "
            "columns (`Z#mass`, `Z#front`, `Z#back`) are LMT's heights in "
            "millimeters, which `scale-to-cm` leaves unscaled. `rearing`, "
            "`look_up` and `look_down` are LMT's per-detection booleans, with "
            "a missing cell where the database holds none."
        ),
    )
)


register_track_schema(
    TrackSchema(
        name="mosaic_cm_v1",
        required=STANDARD_COLUMNS,
        optional_text=STANDARD_OPTIONAL_TEXT,
        allows=DERIVED_COLUMNS,
        space="plane_cm",
        description=(
            "The same contract as `trex_v2`, in centimeters rather than pixels, "
            "with `X`/`Y` still the body center. Use it for archived data whose "
            "`cm_per_pixel` factor cannot be recovered -- notably TRex exports "
            "predating TRex 2.0.0, which scaled their output without recording "
            "by how much. Its own schema family: a feature run whose scope "
            "resolves both this and a pixel schema is refused rather than mixed. "
            "For pixel data, `scale-to-cm` converts to centimeters as a recorded "
            "step instead."
        ),
    )
)


GAZE_COLUMNS: AbstractSet[str] = frozenset(
    {"gazeX", "gazeY", "gazeZ", "gazeDX", "gazeDY", "gazeDZ"}
)
"""A gaze ray in the table's frame: origin ``gazeX/Y/Z`` and unit direction ``gazeD*``.

A measurement of the tracked individual on the table's own frame axis -- an eye
tracker's ray, resampled by nothing -- which is why it is a tracks column and
not a separate stream. Present all together or not at all.
"""

HEAD_COLUMNS: AbstractSet[str] = frozenset(
    {"headX", "headY", "headZ", "headQW", "headQX", "headQY", "headQZ"}
)
"""A head pose in the table's frame: position ``headX/Y/Z`` and the head-to-world
rotation as a unit quaternion ``headQW/QX/QY/QZ`` (scalar first).

The head frame is +X forward (straight ahead of the face), +Y to the subject's
left, +Z up through the crown -- the body-frame convention, so a gaze direction
rotated into it reads as azimuth and elevation directly. A producer whose device
reports a camera pose (+X right, +Y down, +Z forward) converts it. Present all
together or not at all.
"""


register_track_schema(
    TrackSchema(
        name="mosaic_world_v1",
        required=STANDARD_COLUMNS | {"Z"},
        optional_text=STANDARD_OPTIONAL_TEXT,
        forbidden=DERIVED_COLUMNS | {"camera"},
        space="world_m",
        pose_axes=("X", "Y", "Z"),
        all_or_none=(GAZE_COLUMNS, HEAD_COLUMNS),
        description=(
            "The tracker-neutral 3D standard: per-frame, per-id tracks in meters "
            "in the recording's calibrated world frame, right-handed with +Z up. "
            "`X`/`Y`/`Z` are the individual's body center, the mean of its body "
            "keypoints for a pose producer. Keypoints are optional and, when "
            "present, carry all three axes (`poseX{k}`, `poseY{k}`, `poseZ{k}`, "
            "optionally `poseP{k}`). A gaze ray (`gaze*`) and a head pose "
            "(`head*`) may ride along, each complete or absent. A fused table "
            "spans every camera of the recording, so it carries no `camera` "
            "column; it reaches a video only through a projection with the "
            "recording's calibration. Derived quantities are forbidden, as in "
            "`mosaic_v1`. A producer converts its source's unit and axis "
            "convention into this frame and records the transform it applied."
        ),
    )
)
