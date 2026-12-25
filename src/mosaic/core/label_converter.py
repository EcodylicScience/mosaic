"""The label-converter contract: turn one raw label file into per-sequence labels.

The label sibling of :mod:`mosaic.core.track_converter`, and it exists for the
same two reasons. A label converter used to be a duck-typed class with no
``version``, no typed ``Params`` and no registered op name, whose ``convert``
both wrote the ``.npz`` files and returned the index rows -- so a re-conversion
overwrote in place and nothing about *which recipe* produced a kind reached any
identity. Labels get the tracks treatment:

- A typed ``Params`` per converter, so validation and throughput knobs sit apart
  from the parameters that determine the labels, and a label variant identity is
  a function of the parameters alone.
- A declared ``version``, a visible segment of that identity.
- ``convert`` returns *data* (:class:`LabelEntry`); the Dataset owns writing the
  ``.npz`` into the variant directory and the typed index row -- the same split
  :class:`~mosaic.core.track_converter.TrackConverter` made, so a converter
  cannot write a file the index never learns about.

``group_from`` is entry policy -- which group string to assign -- not a property
of the labels, so it is excluded from identity exactly as it is kept off the
track-converter interface: two conversions differing only in ``group_from`` are
one recipe producing differently-assigned output, not two recipes.

This module imports nothing from :mod:`mosaic.core.dataset`: the registry moving
out is what closes the converter/dataset import cycle, as it did for tracks.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    ClassVar,
    Final,
    Generic,
    TypeVar,
    override,
)

import numpy as np
from pydantic import field_validator

from mosaic.core.group_policy import DEFAULT_GROUP_POLICY, GroupPolicy, group_policy
from mosaic.core.params import (
    HASH_EXCLUDE,
    Declared,
    Params,
)
from mosaic.core.root_lookup import RootLookup
from mosaic.core.timebase import (
    first_frames_at_or_after,
    last_frames_at_or_before,
)
from mosaic.core.schema import (
    ensure_track_schemas_registered,
    registers_from_schema_module,
)
from mosaic.entry_points import (
    NAMESPACED_NAME,
    ClassGroup,
    InstalledOrigin,
    InstalledState,
    builtin_classes,
    carry_registration,
    load_installed_classes,
    qualified_name,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "ClockedLabelConverter",
    "INSTALLED_STATE",
    "LABEL_CONVERTERS",
    "LABEL_CONVERTER_GROUP",
    "LabelConvertParams",
    "LabelConverter",
    "LabelEntry",
    "TrackBounds",
    "TrackClock",
    "TracksPlacementRefused",
    "builtin_label_converters",
    "ensure_label_converters_registered",
    "entry_group",
    "get_label_converter",
    "label_converter_name",
    "label_converter_origin",
    "label_sequence_from_stem",
    "refused_label_converters",
    "register_label_converter",
    "registered_label_formats",
    "validate_label_format",
]

LABEL_CONVERTER_GROUP: Final = "mosaic.label_converters"
"""The entry point group in which an installed package declares label converters."""

_INSTALLED_KIND: Final = re.compile(r"[a-z0-9_]+")
"""The label kind of an installed converter."""

_DECLARE: Final = (
    "An installed package declares a converter in the group "
    f"{LABEL_CONVERTER_GROUP!r} under the name '<src_format>.<label_kind>'."
)
"""What a refusal says of a converter that a package declares."""

_GROUP_FROM_DESCRIPTION = (
    "Which group name a converter assigns to the output. infile assigns the "
    "group recorded inside the source file. filename, the default, assigns "
    "the raw file-level group from the labels index where the scan recorded "
    "one, and the group inside the file otherwise. Any other value is refused."
)


class TracksPlacementRefused(ValueError):
    """The tracks a conversion of timed events places its labels on are not one variant.

    Raised for entries that resolve to different tracks variants without a
    ``tracks_run_id``, for an entry that has no tracks in the variant the
    labels are placed on, and for an entry whose row there records a conversion
    whose table is not stored.
    """


@dataclass(frozen=True, slots=True)
class LabelEntry:
    """One converted sequence's labels: the ``.npz`` payload and its index facts.

    A converter returns these; the Dataset writes each ``payload`` into the
    kind's variant directory and records the typed index row. Splitting *what the
    labels are* from *where they are written* is what lets a re-conversion mint a
    new variant beside the old rather than overwrite it, and what keeps a
    converter from writing a file the index never learns about.

    ``payload`` is the ``.npz`` contents (the arrays and scalars a reader loads).
    ``label_ids`` / ``label_names`` are the kind's vocabulary, recorded on the
    index row so a listing need not open every file.
    """

    group: str
    sequence: str
    payload: Mapping[str, object]
    n_frames: int
    label_ids: tuple[int, ...] = ()
    label_names: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class TrackBounds:
    """Where one entry's tracks begin and end on its own clock.

    Attributes:
        first_frame: The frame of the first track row.
        last_frame: The frame of the last track row.
        first_time: The entry's own time of the first row, in seconds.
        last_time: The entry's own time of the last row, in seconds.
    """

    first_frame: int
    last_frame: int
    first_time: float
    last_time: float


class TrackClock:
    """The frames and times of each entry's tracks, for a converter of timed events.

    A converter of events stamped in seconds hands a second to
    :meth:`frames_at_or_before` or :meth:`frames_at_or_after` and gets the frame of
    the entry's tracks that the clock puts it on: the last frame whose ``time`` is
    at or before the second, or the first frame whose ``time`` is at or after it,
    which on a table that dropped frames is not ``seconds * fps``. The times are
    the entry's own: a division's event seconds count from the division's start,
    so the lookup subtracts the offset that its tracks' recording clock carries.
    The dataset builds the clock and passes it to a
    :class:`ClockedLabelConverter`. An entry without tracks answers ``None``, and
    the converter converts at its own rate as it did before.

    The tracks variant the frames are read from is part of the labels variant's
    identity. :attr:`used` names the entries whose frames came from tracks, so the
    dataset records the tracks source root those rows were made from, and a
    change under it shows as drift.

    Args:
        lookup: Reads one entry's tracks, ``(frames, times)`` with the times on the
            entry's own clock, or ``None`` for an entry that has none.
        skip: Whether an entry's labels are kept as they are, so its tracks are
            never read. Such an entry answers ``None`` and its converted labels are
            discarded.
    """

    def __init__(
        self,
        lookup: Callable[
            [str, str], tuple[NDArray[np.float64], NDArray[np.float64]] | None
        ],
        skip: Callable[[str, str], bool] | None = None,
    ) -> None:
        self._lookup = lookup
        self._skip = skip
        self._tracks: dict[
            tuple[str, str], tuple[NDArray[np.float64], NDArray[np.float64]] | None
        ] = {}
        self.used: set[tuple[str, str]] = set()

    def _of(
        self, group: str, sequence: str
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
        entry = (group, sequence)
        if self._skip is not None and self._skip(group, sequence):
            return None
        if entry not in self._tracks:
            self._tracks[entry] = self._lookup(group, sequence)
        tracks = self._tracks[entry]
        if tracks is not None and not np.isfinite(tracks[1]).any():
            return None
        return tracks

    def bounds(self, group: str, sequence: str) -> TrackBounds | None:
        """Where the entry's tracks begin and end, ``None`` when it has none."""
        tracks = self._of(group, sequence)
        if tracks is None:
            return None
        frames, times = tracks
        keep = np.isfinite(frames) & np.isfinite(times)
        return TrackBounds(
            first_frame=int(frames[keep].min()),
            last_frame=int(frames[keep].max()),
            first_time=float(times[keep].min()),
            last_time=float(times[keep].max()),
        )

    def frames_at_or_before(
        self, group: str, sequence: str, seconds: NDArray[np.float64]
    ) -> NDArray[np.float64] | None:
        """The last frame at or before each of *seconds*, NaN before the first row.

        Returns:
            The frames, or ``None`` when the entry has no tracks, which the
            converter answers with its own rate.
        """
        tracks = self._of(group, sequence)
        if tracks is None:
            return None
        self.used.add((group, sequence))
        return last_frames_at_or_before(tracks[0], tracks[1], seconds)

    def frames_at_or_after(
        self, group: str, sequence: str, seconds: NDArray[np.float64]
    ) -> NDArray[np.float64] | None:
        """The first frame at or after each of *seconds*, NaN past the last row.

        Returns:
            The frames, or ``None`` when the entry has no tracks, which the
            converter answers with its own rate.
        """
        tracks = self._of(group, sequence)
        if tracks is None:
            return None
        self.used.add((group, sequence))
        return first_frames_at_or_after(tracks[0], tracks[1], seconds)


class LabelConvertParams(Params):
    """Base for every label converter's parameters.

    ``group_from`` is entry policy, not a property of the labels, so it is
    excluded from identity -- flipping it must not mint a second variant of the
    same labels.
    """

    group_from: Annotated[
        GroupPolicy,
        HASH_EXCLUDE,
        Declared(
            _GROUP_FROM_DESCRIPTION,
            examples=["infile", "filename"],
            descriptive_name="Source of group name",
        ),
    ] = DEFAULT_GROUP_POLICY

    @field_validator("group_from", mode="before")
    @classmethod
    def _refuse_another_policy(cls, value: object) -> GroupPolicy:
        """Refuse a policy other than ``infile`` and ``filename``."""
        return group_policy(value)


P = TypeVar("P", bound=LabelConvertParams, default=LabelConvertParams)


class LabelConverter(Generic[P]):
    """Convert one raw label file into per-sequence :class:`LabelEntry` records.

    Subclass, declare ``src_format`` / ``label_kind`` / ``label_format`` /
    ``Params``, implement ``convert``, and override ``selects`` to convert only
    some of the format's raw files. The ``(src_format, label_kind)`` pair is the
    registry key: one raw format can feed two kinds.

    Class variables:
        src_format: The raw format this reads, matched against the
            ``labels_raw/index.csv`` ``src_format`` column.
        label_kind: The kind this produces (``"behavior"``, ``"id_tags"``, ...),
            i.e. the ``labels/<kind>/`` subdirectory.
        label_format: The on-disk payload format (e.g. ``individual_pair_v1``),
            recorded for a reader to dispatch on. A converter whose format
            depends on its params overrides :meth:`payload_format`.
        version: Declared compatibility version, a visible segment of the label
            variant identity. Declared, never detected: bump it by hand when the
            output semantics change, so a bit-identical conversion keeps its
            identity across an unrelated release.
        Params: The parameter model. Everything in it determines the labels
            except fields marked ``HASH_EXCLUDE``.
        refuses_shared_entry_keys: Whether a conversion refuses two converted
            entries of one entry key from one file, as it always does from two
            files, before it writes anything. Left ``False``, the last entry of
            a key within one file is written.
        frames_on_tracks_axis: Whether the payload's frames are already the
            frames of the entry's tracks table, so a division's events are not
            moved by its first frame.
        data_named_kinds: Whether the source names kinds of its own beside
            ``label_kind``, so that a request for any other kind reaches this
            converter too. :meth:`convert` then keeps the sequences that belong
            to the kind in :attr:`produced_kind` and leaves the rest.

    Attributes:
        produced_kind: The kind this instance converts to. ``label_kind``
            unless the registry resolved a data-named kind.
        found_kinds: The kinds of the sequences that :meth:`convert` has read,
            filled only by a converter of ``data_named_kinds``. A conversion that
            yields nothing names them, so the caller sees which kinds the files
            do hold.
    """

    src_format: ClassVar[str]
    label_kind: ClassVar[str]
    label_format: ClassVar[str] = ""
    version: ClassVar[str] = "0.1"
    Params: ClassVar[type[LabelConvertParams]] = LabelConvertParams
    refuses_shared_entry_keys: ClassVar[bool] = False
    frames_on_tracks_axis: ClassVar[bool] = False
    data_named_kinds: ClassVar[bool] = False

    def __init__(self, produced_kind: str | None = None) -> None:
        self.produced_kind: str = produced_kind or self.label_kind
        self.found_kinds: set[str] = set()

    @classmethod
    def sequence_from_stem(cls, stem: str) -> str:
        """Which sequence a raw file with this stem belongs to.

        The default is the stem itself: one file is one sequence. A format whose
        file names carry a suffix that is not part of the sequence, such as
        ``.pkg``, overrides it to drop that suffix, so the file names the entry
        of the tracks it labels.

        A classmethod, unlike
        :meth:`~mosaic.core.track_converter.TrackConverter.sequence_from_stem`,
        because a labels scan knows the format of its files and not the kind
        they convert to; :func:`label_sequence_from_stem` finds it by format.
        It describes the format's own naming and is not a ``Params`` field, so
        it cannot reach a variant identity.

        Args:
            stem: A file name without its final suffix, as ``Path.stem`` gives it.

        Returns:
            The name of the sequence the file holds.
        """
        return stem

    def selects(self, raw_row: Mapping[str, object], params: P) -> bool:
        """Whether the raw file of *raw_row* converts under *params*.

        Args:
            raw_row: The ``labels_raw/index.csv`` row of the file.
            params: Typed conversion parameters.

        Returns:
            ``True`` unless the converter's params leave the file out.
        """
        _ = raw_row, params
        return True

    def payload_format(self, params: P) -> str:
        """The ``label_format`` of the payloads that :meth:`convert` returns.

        The dataset records it on each index row and in the manifest's
        registration of the kind. A converter whose output format depends on its
        params overrides it.

        Args:
            params: Typed conversion parameters.

        Returns:
            :attr:`label_format`.
        """
        _ = params
        return self.label_format

    def input_file(
        self, path: Path, params: P, source_md5: str, root_of: RootLookup
    ) -> Path:
        """Return the file that :meth:`convert` reads for the raw file *path*.

        The default is *path* itself. A converter that reads another file in its
        place, such as a copy that a tool made of the raw file, returns that
        file's path. A file it cannot find or trust is a refusal: a
        ``ValueError`` naming the file, which refuses the conversion.

        Args:
            path: The raw label file.
            params: Typed conversion parameters.
            source_md5: The ``md5`` cell of the raw file's index row, ``""`` when
                the scan did not hash it.
            root_of: Finds a dataset root by its key, and returns ``None`` for a
                root the dataset does not declare.
        """
        _ = params, source_md5, root_of
        return path

    def convert(
        self, src_path: Path, params: P, raw_row: Mapping[str, object]
    ) -> list[LabelEntry]:
        """Read *src_path* and return one :class:`LabelEntry` per sequence.

        Args:
            src_path: The file that :meth:`input_file` returned for the raw file.
            params: Typed conversion parameters. These, plus ``src_format``,
                ``label_kind`` and ``version``, are what a label variant identity
                is made of.
            raw_row: The ``labels_raw/index.csv`` row, carrying the group hint and
                the source ``md5``. Never hashed -- the label analog of a track
                converter's :class:`~mosaic.core.track_converter.EntryHints`.
        """
        raise NotImplementedError

    def get_metadata(self) -> dict[str, object]:
        """Format-specific metadata for ``dataset.meta['labels'][kind]`` (optional)."""
        return {}


class ClockedLabelConverter(LabelConverter[P]):
    """A converter of events stamped in seconds, which reads each entry's tracks clock.

    Its ``convert`` takes a :class:`TrackClock` and maps each event second to the
    frame of the entry's tracks (``EventFrames`` in the label library does it), so a
    table that dropped frames is not timed by ``seconds * fps``. The dataset passes
    the clock to a converter of this class only. An entry whose frames came from the
    clock is on the tracks table's axis, and a division's first frame does not move
    it.
    """

    @override
    def convert(
        self,
        src_path: Path,
        params: P,
        raw_row: Mapping[str, object],
        clock: TrackClock | None = None,
    ) -> list[LabelEntry]:
        """Read *src_path* and return one :class:`LabelEntry` per sequence.

        Args:
            src_path: The file that :meth:`input_file` returned for the raw file.
            params: Typed conversion parameters.
            raw_row: The ``labels_raw/index.csv`` row. Never hashed.
            clock: Where each entry's tracks put a second. ``None`` outside a
                dataset conversion, where every entry converts at its own rate.
        """
        raise NotImplementedError


def entry_group(
    group_from: str | None, raw_row: Mapping[str, object], infile: str
) -> str:
    """The group of an entry that a raw file records under the group *infile*.

    Args:
        group_from: The conversion's ``group_from`` policy, where ``None`` names
            the default.
        raw_row: The ``labels_raw/index.csv`` row of the file.
        infile: The group that the file itself records for the entry.

    Returns:
        The raw row's group under ``filename`` when the row names one, and
        *infile* otherwise.

    Raises:
        ValueError: *group_from* is not ``infile`` or ``filename``.
    """
    policy = group_policy(group_from)
    raw_group = str(raw_row.get("group", "") or "")
    if policy == "filename" and raw_group:
        return raw_group
    return infile


LABEL_CONVERTERS: dict[tuple[str, str], type[LabelConverter[Any]]] = {}

INSTALLED_STATE: Final = InstalledState()
"""What the load of the ``mosaic.label_converters`` group has found."""


def label_converter_name(src_format: str, label_kind: str) -> str:
    """The pair as an entry point of the group names it, ``<format>.<kind>``."""
    return f"{src_format}.{label_kind}"


def register_label_converter[C: type[LabelConverter[Any]]](cls: C) -> C:
    """Register a converter under its ``(src_format, label_kind)`` pair.

    Keyed on the pair, not ``src_format`` alone, because one raw format can be a
    source for two kinds -- and, unlike a track converter, a label converter
    additionally names which kind it produces.

    A pair names one converter for the life of the process, as a track format
    does: a class of another module or qualified name is refused, and a class of
    the same module and qualified name replaces the registered one, so a notebook
    cell run again keeps working.

    Raises:
        ValueError: when *cls* declares no ``src_format`` or ``label_kind``, or
            when another class holds the pair, naming both.
    """
    carried = registers_from_schema_module(cls)
    if carried:
        # So that a built-in's pair is refused as it is from any other module.
        _import_built_in_converters()
    src_format = getattr(cls, "src_format", "")
    label_kind = getattr(cls, "label_kind", "")
    if not src_format or not label_kind:
        raise ValueError(
            f"{cls.__name__} must declare a non-empty src_format and label_kind"
        )
    registered = LABEL_CONVERTERS.get((src_format, label_kind))
    if registered is not None and qualified_name(registered) != qualified_name(cls):
        name = label_converter_name(src_format, label_kind)
        raise ValueError(
            f"The label converter {name!r} is registered to "
            f"{qualified_name(registered)}, and {qualified_name(cls)} cannot take "
            "it. Give the converter a src_format or a label_kind of its own."
        )
    LABEL_CONVERTERS[(src_format, label_kind)] = cls
    if carried and registered is None:
        carry_registration(LABEL_CONVERTERS, (src_format, label_kind))
    return cls


def _import_built_in_converters() -> None:
    """Import the module that registers the built-in label converters."""
    _ = import_module("mosaic.behavior.label_library")


def ensure_label_converters_registered() -> None:
    """Register every built-in label converter, then every installed one, once.

    A converter registers only as a side effect of importing the module that
    defines it. Nothing imports the label library, so a caller who reached a
    Dataset through ``mosaic.core`` alone held an empty registry and was told the
    format they named does not exist, when what was missing was an import they
    had no reason to know about.

    As :func:`~mosaic.core.track_converter.ensure_track_converters_registered`
    does for tracks, the built-ins are imported on every call, and not guarded on
    the registry being empty: a caller who registers a converter of their own
    first, or an installed one that loads first, would otherwise leave every
    built-in missing. Every caller therefore pays ``mosaic.behavior``'s import
    cost, which is real, because importing any part of it imports all of it.

    The converters that installed packages declare in the group
    ``mosaic.label_converters`` load on the first call of the process, after the
    built-ins. An entry point that is refused is recorded in
    :func:`refused_label_converters` and not registered, and this call does not
    raise for it.

    The import is deferred into the call rather than written at module scope:
    ``core`` is the layer ``behavior`` is built on, and the two would otherwise
    be a cycle. This is the same shape ``mosaic.core``'s own ``__getattr__``
    uses to reach the feature registry.
    """
    _import_built_in_converters()
    if not ensure_track_schemas_registered():
        # A schema's module is looking up a converter as it is imported.
        return
    INSTALLED_STATE.load_once(_load_installed_converters)


def _key_of(name: str) -> tuple[str, str] | None:
    """The ``(src_format, label_kind)`` that the entry point *name* declares."""
    src_format, dot, label_kind = name.partition(".")
    return (src_format, label_kind) if dot else None


def _name_problem(name: str) -> str | None:
    """Why *name* cannot name an installed label converter, or ``None``."""
    key = _key_of(name)
    if key is None:
        return (
            "names no label kind: the name is '<src_format>.<label_kind>', which "
            "pyproject.toml takes in quotes"
        )
    src_format, label_kind = key
    if not NAMESPACED_NAME.fullmatch(src_format):
        return (
            "does not name a namespace and a name joined by '__' before the dot "
            "(lowercase letters, digits and '_')"
        )
    if not _INSTALLED_KIND.fullmatch(label_kind):
        return (
            "does not name a label kind of lowercase letters, digits and '_' "
            "after the dot"
        )
    return None


def _converter_problem(
    name: str,
    cls: type[LabelConverter[Any]],
    settled: Mapping[tuple[str, str], type[LabelConverter[Any]]],
) -> str | None:
    """Why *cls* cannot be the converter of *name*, or ``None``."""
    src_format = getattr(cls, "src_format", "")
    label_kind = getattr(cls, "label_kind", "")
    if not (isinstance(src_format, str) and isinstance(label_kind, str)) or (
        label_converter_name(src_format, label_kind) != name
    ):
        return (
            f"whose src_format and label_kind name "
            f"{f'{src_format}.{label_kind}'!r}, not {name!r}"
        )
    others = [
        other
        for (registered, kind), other in sorted(settled.items())
        if registered == src_format and kind != label_kind
    ]
    for other in others:
        if not _same_stem_rule(cls, other):
            return (
                "which names a sequence from a file's stem by another rule than "
                f"{qualified_name(other)}, registered for the same src_format"
            )
        if cls.data_named_kinds and other.data_named_kinds:
            return (
                "which answers the kinds that no converter declares, as "
                f"{qualified_name(other)} does for the same src_format"
            )
    return None


def _load_installed_converters() -> None:
    """Load every entry point of ``mosaic.label_converters``.

    The entry point's name is ``<src_format>.<label_kind>``, whose format follows
    the track converters' namespace rule.
    :func:`~mosaic.entry_points.load_installed_classes` says what is refused.
    """
    load_installed_classes(
        ClassGroup(
            group=LABEL_CONVERTER_GROUP,
            noun="converter",
            base=LabelConverter,
            registry=LABEL_CONVERTERS,
            state=INSTALLED_STATE,
            register=register_label_converter,
            spell=lambda key: label_converter_name(*key),
            key_of=_key_of,
            name_problem=_name_problem,
            class_problem=_converter_problem,
        )
    )


def label_converter_origin(
    converter: LabelConverter[Any],
) -> InstalledOrigin | None:
    """Return the entry point and distribution of an installed converter.

    ``None`` for a built-in, and for a converter that a caller registered in Python.
    """
    ensure_label_converters_registered()
    cls = type(converter)
    return INSTALLED_STATE.origins.get(
        label_converter_name(cls.src_format, cls.label_kind)
    )


def refused_label_converters() -> dict[str, str]:
    """Return each refused entry point's name and the message that says why."""
    ensure_label_converters_registered()
    return dict(INSTALLED_STATE.refusals)


def builtin_label_converters() -> dict[tuple[str, str], type[LabelConverter[Any]]]:
    """Return the converters that ship with mosaic, by ``(src_format, label_kind)``.

    The generated reference and the README counts read this set, and so do not
    change with what a process has registered.
    """
    ensure_label_converters_registered()
    return builtin_classes(LABEL_CONVERTERS)


def registered_label_formats() -> frozenset[str]:
    """Every ``src_format`` some registered label converter claims.

    The format half of the registry's ``(src_format, label_kind)`` key, which is
    all a caller naming a *source* can be asked about -- one format may serve
    several kinds, and which kind is wanted is a question conversion asks, not
    indexing.
    """
    ensure_label_converters_registered()
    return frozenset(src_format for src_format, _kind in LABEL_CONVERTERS)


def validate_label_format(src_format: str) -> str:
    """Reject a ``src_format`` no registered label converter claims.

    Returns *src_format* unchanged, so it can wrap an assignment.

    Raises:
        ValueError: the recorded refusals of the installed entry points of
            *src_format*, else naming the formats that do exist. Checking only the format
            half is deliberate rather than a limitation: the pair is what a
            conversion resolves, and refusing at indexing on a kind nobody has
            named yet would reject a source that is going to convert fine.
    """
    known = registered_label_formats()
    if src_format not in known:
        refused = [
            message
            for name, message in sorted(INSTALLED_STATE.refusals.items())
            if name.partition(".")[0] == src_format
        ]
        if refused:
            raise ValueError(" ".join(refused))
        listed = ", ".join(sorted(known)) or "(none registered)"
        raise ValueError(
            f"No label converter registered for src_format={src_format!r}. "
            f"Known: {listed}. Write one in label_library/ and register it "
            f"before indexing, or import the module that registers yours. {_DECLARE}"
        )
    return src_format


def _same_stem_rule(
    one: type[LabelConverter[Any]], other: type[LabelConverter[Any]]
) -> bool:
    """Whether two converters name a sequence from a file's stem by one rule."""
    return one.sequence_from_stem.__func__ is other.sequence_from_stem.__func__


def label_sequence_from_stem(src_format: str) -> Callable[[str], str]:
    """Return the rule by which *src_format* names a sequence from a file's stem.

    A labels scan knows the format of its files and not the kind they convert
    to, and one format may register several kinds, so the rule is looked up by
    format. Every class registered for the format must give the same rule.

    Args:
        src_format: The raw format of the files.

    Returns:
        :meth:`LabelConverter.sequence_from_stem` of the format's classes.

    Raises:
        ValueError: *src_format* names no registered converter, or two classes
            registered for it name sequences by different rules. The second
            refusal names both classes.
    """
    _ = validate_label_format(src_format)
    classes = sorted(
        (
            cls
            for (registered, _kind), cls in LABEL_CONVERTERS.items()
            if registered == src_format
        ),
        key=lambda cls: cls.__qualname__,
    )
    first = classes[0]
    for other in classes[1:]:
        if not _same_stem_rule(other, first):
            msg = (
                f"{first.__qualname__} and {other.__qualname__} are both "
                f"registered for src_format={src_format!r} and name a "
                "sequence by different rules, so the format has no one rule "
                "for its files"
            )
            raise ValueError(msg)
    return first.sequence_from_stem


def get_label_converter(
    src_format: str, label_kind: str
) -> LabelConverter[LabelConvertParams]:
    """Instantiate the converter registered for *(src_format, label_kind)*.

    A converter of ``data_named_kinds`` that is registered for *src_format* also
    answers every kind no converter is registered for. The kind is then
    :attr:`~LabelConverter.produced_kind` of the instance. A built-in one answers
    before any other. An entry point refused for the pair itself is raised unless
    a built-in answers.

    Raises:
        ValueError: the recorded refusal of an installed entry point of the pair,
            else with the registered pairs listed, because "no converter for X"
            is almost always a typo, a missing import of the module that would
            have registered it, or a package that is not installed. The same
            exception the track resolver raises, so that one kind of mistake has
            one kind of answer wherever a format is named.
    """
    ensure_label_converters_registered()
    cls = LABEL_CONVERTERS.get((src_format, label_kind))
    if cls is not None:
        return cls()
    refusal = INSTALLED_STATE.refusals.get(label_converter_name(src_format, label_kind))
    open_kinds = [
        registered
        for (registered_format, _kind), registered in LABEL_CONVERTERS.items()
        if registered_format == src_format and registered.data_named_kinds
    ]
    built_in = builtin_classes(LABEL_CONVERTERS).values()
    open_kinds.sort(key=lambda each: each not in built_in)
    if open_kinds and (refusal is None or open_kinds[0] in built_in):
        return open_kinds[0](label_kind)
    if refusal is not None:
        raise ValueError(refusal)
    known = (
        ", ".join(sorted(label_converter_name(*key) for key in LABEL_CONVERTERS))
        or "(none registered)"
    )
    raise ValueError(
        f"No label converter registered for src_format={src_format!r}, "
        f"label_kind={label_kind!r}. Known: {known}. Write one in "
        f"label_library/ and register it, or import the module that "
        f"registers yours. {_DECLARE}"
    )
