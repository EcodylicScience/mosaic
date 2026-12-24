"""The track-converter contract: turn one raw tracks file into a standard table.

A converter used to be a bare ``Callable[[Path, dict], pd.DataFrame]`` handed an
untyped dict that the caller had **mutated with the entry's group and sequence**
just before the call. Two consequences, both fatal to a tracks hash:

- Hashing "the conversion params" would hash the sequence name, so one recipe
  applied to two hundred sequences would mint two hundred variants -- exactly
  what P2d says an identifier must not contain.
- The dict was untyped, so validation and debug flags sat beside the parameters
  that genuinely determine the output, with nothing to tell them apart.

So entry identity moves to :class:`EntryHints` -- a frozen dataclass that is
deliberately **not** a ``Params``. The type itself says "this is not hashable",
and a sequence name cannot reach a digest because it is not in the object being
digested. Throughput and validation knobs stay in ``Params`` but are marked
``HASH_EXCLUDE``, the same migration the tracking ops already completed.

``group_from`` does not appear here at all. No converter ever read it -- only the
*label* converters do -- and it is a caller-side policy about which group string
to write, resolved into a concrete group before ``convert`` is called. Left on
the interface it would put a display policy into the tracks hash, minting two
variants for bit-identical output.

**Why this module rather than ``dataset.py``.** The registry lived there, so
every converter imported ``dataset`` to register itself while ``dataset``
imported the registry to dispatch -- the cycle noted in ``dataset.py``'s own
comments, which says closing it needs the registry moved out. It is moved out
here: this module imports nothing from ``mosaic.core.dataset``.

**One declaration of ``keep_empty_frames``.** :data:`KeepEmptyFrames` is the
annotation that every converter's ``keep_empty_frames`` field uses, so its prose
is written once. Each converter chooses its default and drops the field from its
``identity_dump`` at that default through :meth:`Params.drop_at_default`, so a
conversion that never sets it keeps its variant.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Annotated, Any, ClassVar, Final, Generic, TypeVar, final, override

import pandas as pd
from pydantic import Field

from mosaic.core.entry import validate_entry_name, validate_group_name
from mosaic.core.params import (
    HASH_EXCLUDE,
    Declared,
    Params,
)
from mosaic.core.root_lookup import RootLookup
from mosaic.core.schema import (
    ensure_track_schemas_registered,
    get_track_schema,
    refused_track_schemas,
    registered_track_schemas,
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

__all__ = [
    "INSTALLED_STATE",
    "TRACK_CONVERTERS",
    "TRACK_CONVERTER_GROUP",
    "EntryHints",
    "FrameRateUnknownError",
    "REPEATED_FRAMES_REMEDY",
    "KeepEmptyFrames",
    "TimedTrackConvertParams",
    "TrackConvertParams",
    "TrackConverter",
    "builtin_track_converters",
    "conversion_rate",
    "ensure_track_converters_registered",
    "format_correction_format",
    "format_merges_per_sequence",
    "get_track_converter",
    "merge_on_column_union",
    "refused_track_converters",
    "register_track_converter",
    "track_converter_origin",
]

TRACK_CONVERTER_GROUP: Final = "mosaic.track_converters"
"""The entry point group in which an installed package declares track converters."""

REPEATED_FRAMES_REMEDY: Final = (
    "Files of one sequence that are each numbered from frame 0, such as one file "
    "per clip, repeat their frames when merged. Number the frames across the "
    "recording in the converter."
)
"""What a refusal of a merged table says to change."""

_STRICT_SCHEMA_DESCRIPTION = (
    "Raise when the converted table is missing a required column or prefix, "
    "instead of printing a validation report."
)


@dataclass(frozen=True, slots=True)
class EntryHints:
    """Which ``(group, sequence)`` the caller is asking the converter to produce.

    Passed beside the params, never merged into them, and never hashed. A
    converter may write these into its output columns and may use them to select
    one sequence out of a multi-sequence file; what it must not do is let them
    change *how* it converts, because then one recipe would be many recipes.

    Both default to empty, which means "the converter decides" -- typically from
    the filename stem.

    ``fps`` is the measured frame rate of the entry's media: the media the tool
    read, or the media indexed for an imported file. It is a fact about the entry's
    input, as the file's bytes are, and not a choice of recipe: a converter that
    reads it applies one rule to every entry, and the rate decides only the
    numbers. ``None`` means not measured. A converter of a tool that times its own
    output keeps that timing then, and a converter of a file that records no rate
    takes the rate from its params (:func:`conversion_rate`).

    ``first_frame`` is the sequence's first frame on its recording's frame axis,
    0 for an undivided recording, and like ``fps`` a fact about the entry. A
    converter numbers its table from the sequence's own first frame, and the
    caller moves it onto the recording's axis
    (:func:`~mosaic.core.pipeline.placement.place_converted`). ``time_offset``
    is the sequence's first frame on the recording's time axis, in seconds,
    which a division's rows record (``Dataset.division_facts``); ``None`` takes
    ``first_frame`` at ``fps``.

    Validated on construction, so a converter structurally cannot emit a name
    that is not usable as one path component. This is the earliest of the three
    write boundaries: catching it here names the converter in the traceback,
    rather than the index writer three frames later.
    """

    group: str = ""
    sequence: str = ""
    fps: float | None = None
    first_frame: int = 0
    time_offset: float | None = None

    def __post_init__(self) -> None:
        _ = validate_group_name(self.group)
        _ = validate_entry_name(self.sequence, "sequence")
        if self.fps is not None and not (math.isfinite(self.fps) and self.fps > 0):
            msg = (
                f"fps={self.fps} is not a measured frame rate. Pass None when "
                "the media's rate is unknown."
            )
            raise ValueError(msg)
        if self.first_frame < 0:
            msg = (
                f"first_frame={self.first_frame} is before the recording's first "
                "frame, 0."
            )
            raise ValueError(msg)


class FrameRateUnknownError(ValueError):
    """A conversion has no frame rate to time its table by."""


def conversion_rate(
    explicit: float | None, fallback: float | None, hints: EntryHints, source: str
) -> float:
    """Return the frame rate that times a table whose file records none.

    A SLEAP analysis file, a DeepLabCut export and an Ultralytics predictions file
    store frame numbers only, so ``time`` is ``frame / rate`` for a rate that the
    caller supplies. The rate is *explicit*, the converter's ``fps`` parameter,
    else the measured rate of the entry's media (``hints.fps``), else *fallback*,
    the dataset's ``fps_default``. Every such converter calls this function.

    Args:
        explicit: The converter's ``fps`` parameter, ``None`` when unset.
        fallback: The converter's ``fallback_fps`` parameter, ``None`` when unset.
        hints: The entry, whose ``fps`` is the measured rate of its media.
        source: The file being converted, which the refusal names.

    Returns:
        The positive rate.

    Raises:
        FrameRateUnknownError: If none of the three rates is known.
    """
    for rate in (explicit, hints.fps, fallback):
        if rate is not None:
            return rate
    message = (
        f"Cannot time {source}: the file records no frame rate, no fps was given, "
        "the entry's media has no measured rate, and meta.fps_default is not set. "
        "Pass fps=, index the entry's media, or set meta.fps_default."
    )
    raise FrameRateUnknownError(message)


_KEEP_EMPTY_FRAMES_DESCRIPTION = (
    "Write a row for every frame and individual that the source records, with "
    "NaN positions, keypoints and scores where it has none. Unset keeps the "
    "converter's default."
)

KeepEmptyFrames = Annotated[
    bool,
    Declared(
        _KEEP_EMPTY_FRAMES_DESCRIPTION, descriptive_name="Keep frames without data"
    ),
]
"""The type of every converter's ``keep_empty_frames`` field."""


class TrackConvertParams(Params):
    """Base for every converter's parameters.

    Carries only what every converter shares. ``strict_schema`` is validation
    strictness, not a property of the output table, so it is excluded from
    identity: flipping it must not mint a second variant of the same tracks.
    """

    strict_schema: Annotated[
        bool,
        HASH_EXCLUDE,
        Declared(
            _STRICT_SCHEMA_DESCRIPTION, descriptive_name="Reject incomplete tables"
        ),
    ] = False


_FPS_DESCRIPTION = (
    "Frame rate that derives time, taken before the entry's measured media rate and "
    "the dataset's fps_default. Leave unset to time each entry at its media's "
    "measured rate."
)

_FALLBACK_FPS_DESCRIPTION = (
    "Frame rate for an entry whose media has no measured rate. The dataset fills "
    "it from meta.fps_default."
)


class TimedTrackConvertParams(TrackConvertParams):
    """Base of a converter whose file records no frame rate.

    ``time`` is ``frame / rate`` (:func:`conversion_rate`), and the rate is
    ``fps``, else the entry's measured media rate, else ``fallback_fps``. A field
    that is unset stays out of ``identity_dump()``, and the measured rate is a fact
    about the entry (:class:`EntryHints`) and never enters it.
    """

    fps: Annotated[
        float | None,
        Field(gt=0.0, allow_inf_nan=False),
        Declared(_FPS_DESCRIPTION, descriptive_name="Frame rate"),
    ] = None
    fallback_fps: Annotated[
        float | None,
        Field(gt=0.0, allow_inf_nan=False),
        Declared(_FALLBACK_FPS_DESCRIPTION, descriptive_name="Fallback frame rate"),
    ] = None

    @override
    def identity_dump(self) -> dict[str, object]:
        """The hashed params, with each rate left out while it is unset."""
        return self.drop_at_default(super().identity_dump(), ("fps", "fallback_fps"))


P = TypeVar("P", bound=TrackConvertParams, default=TrackConvertParams)


class TrackConverter(Generic[P]):
    """Convert one raw tracks file into a schema-valid standard table.

    Mirrors ``core.pipeline.ops.Op``: a class with declared class variables and
    a typed ``Params``, registered by decorator. Subclass, declare
    ``src_format`` / ``Params``, implement ``convert``. The hooks are
    ``tracklets``, ``input_file``, ``convert``, ``frames_read``,
    ``companion_files``, ``enumerate_sequences`` and ``sequence_from_stem``.

    Class variables:
        src_format: The raw format this handles, and the registry key. One
            format per class -- a converter that reads two file formats declares
            a thin subclass per format, so a tracks variant identity names
            exactly one producer.
        version: Declared compatibility version, a visible segment of the tracks
            variant identity. **Declared, never detected**: bump it by hand when
            the output semantics change, so a bit-identical conversion keeps its
            identity across an unrelated release.
        enumerable: Whether this format can hold several sequences in one file,
            i.e. whether ``enumerate_sequences`` is implemented. A flag rather
            than a second registry keyed on the same string -- two dicts
            populated by one module is how they drift apart.
        merges_per_sequence: The mirror of ``enumerable``: whether several files
            of this format make up one sequence, as TRex's one ``.npz`` per
            individual does, so ``convert_all_tracks`` concatenates them on the
            union of their columns instead of writing a table each. Declared
            here for the reason ``enumerable`` is declared here -- the
            alternative was ``core`` comparing ``src_format`` to a literal,
            which is that second registry spelled as an ``if``, and it drifts
            from this one the first time a format is added. Not compatible with
            ``enumerable``: they are opposite claims about the same
            file/sequence relationship, and the machinery can act on only one.
        correction_format: The format a correction of this one's files is
            promoted as, or ``None`` when it is promoted as this format. A name
            means ``convert`` cannot read a file without a companion that
            ``companion_files`` finds by the source's name, which a correction
            landed alone as ``corrected.rev<N>`` lacks. Promotion then refuses
            this format and names that one. A class that names one overrides
            ``companion_files``, and the format it names is registered and is not
            its own.
        output_schema: The track schema this converter's tables answer to, and
            the single place that answer is spelled. It used to live in two
            places at once: each ``convert`` hard-coded a name while
            ``Dataset`` validated the very same frame against
            ``meta.tracks.standard_format``, so one table was checked twice
            under two independently chosen names and the index row recorded
            only the second. A dataset could carry two labels for one schema
            and no test asserted what any converter wrote.

            A ClassVar rather than a ``Params`` field on purpose: ClassVars
            never enter ``identity_dump()``, so declaring one moves no tracks
            variant. Declaring a *different* schema is a change of output
            semantics and takes a ``version`` bump like any other.

            There is no default: :func:`register_track_converter` refuses a
            class that declares none, or one that names a schema outside
            ``TRACK_SCHEMAS``. ``mosaic_v1`` is the schema of a pixel table, and
            ``trex_v1`` the legacy one whose spatial columns are centimeters
            and whose ``X`` is a head position.
        carries_tracklets: Whether the converted ``id`` follows one animal over
            time: ``True`` for a format whose ids name animals, ``False`` for one
            whose ids restart or number detections, and ``None`` when the
            format cannot say and the user is asked (:meth:`tracklets`). A
            ClassVar, so it never enters ``identity_dump()``. Every converter
            declares it, and the tracks index row records the answer.
        writes_keypoints: Whether every table the converter writes holds a
            ``poseX`` and a ``poseY`` column family, and a ``poseZ`` one under a
            schema whose ``pose_axes`` has a third axis. Recipe validation then
            guarantees those families to a step that reads this converter's
            tracks, as the converter's declared schema guarantees its required
            columns (``strict_schema`` is off by default, so this is the
            declaration and not a check of each table). ``False`` for a
            converter that writes keypoints only when its source holds a body
            or a pose model, and for one that writes none. A ClassVar, so it
            never enters ``identity_dump()``, and declaring it moves no tracks
            variant and takes no ``version`` bump. The conformance check
            converts its sample and reports a table without the families.
        Params: The parameter model. Everything in it determines the output
            except fields marked ``HASH_EXCLUDE``.
    """

    src_format: ClassVar[str]
    version: ClassVar[str] = "0.1"
    enumerable: ClassVar[bool] = False
    merges_per_sequence: ClassVar[bool] = False
    correction_format: ClassVar[str | None] = None
    output_schema: ClassVar[str]
    carries_tracklets: ClassVar[bool | None] = None
    writes_keypoints: ClassVar[bool] = False
    Params: ClassVar[type[TrackConvertParams]] = TrackConvertParams

    def tracklets(self, params: P) -> bool | None:
        """Return the tracklets answer that a conversion under *params* records.

        The class's :attr:`carries_tracklets`, unless a format lets the user
        answer through a parameter and the user did. ``None`` records a blank.
        """
        _ = params
        return self.carries_tracklets

    def input_file(
        self, path: Path, params: P, source_md5: str, root_of: RootLookup
    ) -> Path:
        """Return the file that :meth:`convert` reads for the raw file *path*.

        The default is *path* itself. A converter that reads another file in its
        place, such as a copy that a tool made of the raw file, returns that
        file's path. A file it cannot find or trust is a refusal: a
        ``ValueError`` naming the file, which fails the entry.

        Args:
            path: The raw tracks file.
            params: Typed conversion parameters.
            source_md5: The ``md5`` cell of the raw file's index row, ``""`` when
                the scan did not hash it.
            root_of: Finds a dataset root by its key, and returns ``None`` for a
                root the dataset does not declare.
        """
        _ = params, source_md5, root_of
        return path

    def convert(self, path: Path, params: P, hints: EntryHints) -> pd.DataFrame:
        """Read *path* and return one schema-valid table.

        Args:
            path: The file that :meth:`input_file` returned for the raw file.
            params: Typed conversion parameters. These, plus ``src_format`` and
                ``version``, are what the tracks variant identity is made of.
            hints: Which entry to produce. Never hashed -- see :class:`EntryHints`.
        """
        raise NotImplementedError

    def frames_read(self, path: Path) -> int | None:
        """Return the number of frames the file *path* records, or ``None``.

        The base returns ``None``: the converter records no count. An override
        returns the count from the file's shape where it can, and raises
        ``OSError`` or ``ValueError`` on a file it cannot read. An enumerable
        converter keeps the base, because one file's count is not a sequence's.
        A conversion that merges several files records the count of its first
        file, the one its tracks row names as its source. The count is
        provenance and enters no identifier.

        Args:
            path: The raw tracks file.
        """
        _ = path
        return None

    @final
    def try_frames_read(self, path: Path) -> int | None | OSError | ValueError:
        """Return :meth:`frames_read` of *path*, or the error it raised.

        The one place that decides which errors mean "the file cannot be read":
        ``OSError`` and ``ValueError``. A caller that records the count as
        provenance maps the returned error to a note or to an unanswered cell,
        and any other exception still propagates.

        Args:
            path: The raw tracks file.
        """
        try:
            return self.frames_read(path)
        except (OSError, ValueError) as error:
            return error

    def companion_files(self, path: Path) -> tuple[Path, ...]:
        """Return the files beside *path* that :meth:`convert` may read, sorted.

        Only files that exist now are listed. The base returns ``()``: the
        converter reads nothing beside its source. An override reads no file's
        content and takes no params, because a scan runs before any conversion
        has params. It lists a companion whatever the params would decide. A
        converter reads beside its source only the files this lists. A change to
        one then marks the conversion stale.

        Args:
            path: The raw tracks file.
        """
        _ = path
        return ()

    def enumerate_sequences(self, path: Path) -> list[tuple[str, str]]:
        """The ``(group, sequence)`` pairs *path* contains.

        Only meaningful when ``enumerable`` is True. Used to expand one
        multi-sequence file into one output per sequence.
        """
        raise NotImplementedError

    def sequence_from_stem(self, stem: str) -> str:
        """Which sequence a file with this stem belongs to.

        The default is the stem itself: one file is one sequence. A format that
        declares ``merges_per_sequence`` overrides this to drop whatever names
        the *individual* rather than the entry, so that its several files are
        recognized as one sequence. A format of one file per sequence overrides
        it to drop a suffix that is part of its file type, as ``sleap_slp``
        drops ``.pkg``.

        Asked of a stem rather than of a file because ``index_tracks_raw`` has
        to group the files it found into entries before it opens any of them.
        It describes the format's own naming rather than a knob, so it is not a
        ``Params`` field and cannot reach a digest: two datasets whose files are
        named differently must not be two recipes.
        """
        return stem


TRACK_CONVERTERS: dict[str, type[TrackConverter[Any]]] = {}


def register_track_converter[C: type[TrackConverter[Any]]](cls: C) -> C:
    """Register a converter class under its declared ``src_format``.

    A format names one converter for the life of the process, because a variant's
    run id carries the format and the converter's version and nothing of the
    class: a second class under the same format would write a different table
    under an id that already names another. A class of another module or
    qualified name is therefore refused.

    A class of the same module and qualified name replaces the registered one,
    so a notebook cell that defines and registers its converter keeps working
    when it is run again, and so does a module reloaded by ``%autoreload``, each
    of which builds a new class object of the same name.

    Raises:
        ValueError: when *cls* declares no ``src_format``, when it declares no
            ``output_schema`` or one that is not a registered track schema, or
            when another class holds the format, naming both.
    """
    carried = registers_from_schema_module(cls)
    if carried:
        # So that a built-in's format is refused as it is from any other module.
        _ = import_module("mosaic.core.track_library")
    src_format = getattr(cls, "src_format", "")
    if not src_format:
        raise ValueError(f"{cls.__name__} must declare a non-empty src_format")
    output_schema = getattr(cls, "output_schema", "")
    if not output_schema or get_track_schema(output_schema) is None:
        declared = (
            f"names the unregistered schema {output_schema!r}"
            if output_schema
            else "declares none"
        )
        known = ", ".join(sorted(registered_track_schemas()))
        refusal = refused_track_schemas().get(output_schema) if output_schema else None
        raise ValueError(
            f"{cls.__name__} {declared} as its output_schema. Declare one of "
            f"the registered track schemas: {known}."
            + (f" {refusal}" if refusal else "")
        )
    registered = TRACK_CONVERTERS.get(src_format)
    if registered is not None and qualified_name(registered) != qualified_name(cls):
        raise ValueError(
            f"src_format={src_format!r} is registered to "
            f"{qualified_name(registered)}, and {qualified_name(cls)} cannot "
            "take it. Give the converter a src_format of its own."
        )
    TRACK_CONVERTERS[src_format] = cls
    if carried and registered is None:
        carry_registration(TRACK_CONVERTERS, src_format)
    return cls


def get_track_converter(src_format: str) -> TrackConverter[TrackConvertParams]:
    """Instantiate the converter registered for *src_format*.

    A converter that is registered answers first, so an installed entry point
    refused for a built-in's name leaves the built-in.

    Raises:
        ValueError: when no converter holds *src_format*. The message is the
            recorded refusal of an installed entry point of that name, else the
            registered formats listed and the group in which an installed package
            declares a converter, because "no converter for X" is almost always a
            typo, a missing import of the module that would have registered it, or
            a package that is not installed. A ``ValueError`` rather than the
            ``KeyError`` a registry lookup suggests: the argument is a caller's
            choice, not a key they were handed, and the CLI interpolates the
            exception into a message where ``KeyError`` renders its own quotes.
    """
    ensure_track_converters_registered()
    cls = TRACK_CONVERTERS.get(src_format)
    if cls is not None:
        return cls()
    refusal = INSTALLED_STATE.refusals.get(src_format)
    if refusal is not None:
        raise ValueError(refusal)
    known = ", ".join(sorted(TRACK_CONVERTERS)) or "(none registered)"
    raise ValueError(
        f"No converter registered for src_format={src_format!r}. Known: {known}. "
        f"An installed package declares a converter in the group "
        f"{TRACK_CONVERTER_GROUP!r}."
    )


INSTALLED_STATE: Final = InstalledState()
"""What the load of the ``mosaic.track_converters`` group has found."""


def ensure_track_converters_registered() -> None:
    """Register every built-in converter, then every installed one, once.

    A converter registers only as a side effect of importing the module that
    defines it. ``mosaic.core`` used to perform that import on every import of
    anything beneath it, so no caller had to ask, and every consumer of every
    leaf under ``core`` paid for pandas and for h5py. It imports nothing now, so
    a caller reading the registry asks first.

    The built-ins are imported on every call, and deliberately not guarded on the
    registry being empty. The built-ins were guaranteed present before this file
    stopped importing them, and a guard on contents reverses that guarantee for
    the one caller who registers a converter of their own first: theirs fills the
    registry, the guard then returns early, and every built-in is missing for the
    rest of the process. That is the failure this function exists to prevent,
    arriving through the guard instead of a missing call. A repeat call costs one
    :data:`sys.modules` lookup, which is what the guard saved.

    The converters that installed packages declare in the group
    ``mosaic.track_converters`` load on the first call of the process, after the
    built-ins, and never again: :func:`~mosaic.entry_points.load_installed_classes`
    explains what
    each entry point must be, and an entry point that is not is recorded in
    :func:`refused_track_converters` and not registered. This call does not raise
    for one, so an installed package that fails does not take the built-ins down
    with it.

    The schemas that installed packages declare load before the converters, so
    that a converter may name one. A call made while they load, from a schema's
    module, returns after the built-ins and leaves the load of the converters to
    a later call.

    A lock serializes the load, so threads that share the registry, which is every
    worker of thread mode, wait for it and find every installed converter. A
    process worker has a registry of its own and loads on its own first call. A
    call made while the load runs on the same thread, from a plugin module that
    looks up a converter as it is imported, returns after the built-ins without
    loading again.

    Read the registry through :func:`get_track_converter`, which calls this, or
    call this before reading :data:`TRACK_CONVERTERS` directly. Reading it
    without asking gives an empty mapping rather than an error, which answers
    "no such format" for a format that is registered.
    """
    _ = import_module("mosaic.core.track_library")
    if not ensure_track_schemas_registered():
        # A schema's module is looking up a converter as it is imported.
        return
    INSTALLED_STATE.load_once(_load_installed_converters)


def _installed_format_problem(name: str) -> str | None:
    """Why *name* cannot be an installed ``src_format``, or ``None``."""
    if NAMESPACED_NAME.fullmatch(name):
        return None
    return (
        "does not name a namespace and a name joined by '__' "
        "(lowercase letters, digits and '_')"
    )


def _converter_problem(
    name: str,
    cls: type[TrackConverter[Any]],
    settled: Mapping[str, type[TrackConverter[Any]]],
) -> str | None:
    """Why *cls* cannot be the converter of the format *name*, or ``None``."""
    _ = settled
    src_format = getattr(cls, "src_format", "")
    if isinstance(src_format, str) and src_format == name:
        return None
    return f"whose src_format is {src_format!r}, not {name!r}"


def _load_installed_converters() -> None:
    """Load every entry point of ``mosaic.track_converters``.

    The entry point's name is the converter's ``src_format``, which the namespace
    rule gives a ``__`` that no built-in holds.
    :func:`~mosaic.entry_points.load_installed_classes` says what is refused.
    """
    load_installed_classes(
        ClassGroup(
            group=TRACK_CONVERTER_GROUP,
            noun="format",
            base=TrackConverter,
            registry=TRACK_CONVERTERS,
            state=INSTALLED_STATE,
            register=register_track_converter,
            spell=str,
            key_of=str,
            name_problem=_installed_format_problem,
            class_problem=_converter_problem,
        )
    )


def track_converter_origin(src_format: str) -> InstalledOrigin | None:
    """Return the entry point and distribution of an installed converter.

    ``None`` for a built-in, and for a converter that a caller registered in Python.
    """
    ensure_track_converters_registered()
    return INSTALLED_STATE.origins.get(src_format)


def refused_track_converters() -> dict[str, str]:
    """Return each refused entry point's name and the message that says why."""
    ensure_track_converters_registered()
    return dict(INSTALLED_STATE.refusals)


def builtin_track_converters() -> dict[str, type[TrackConverter[Any]]]:
    """Return the converters that ship with mosaic, by ``src_format``.

    A converter counts as built in when its class lives under ``mosaic.``, so a
    converter that a notebook or a test registers is not one. The generated
    reference and the README counts read this set, and so do not change with
    what a process has registered.
    """
    ensure_track_converters_registered()
    return builtin_classes(TRACK_CONVERTERS)


def format_merges_per_sequence(src_format: str) -> bool:
    """Whether this format's converter declares that several files are one sequence.

    A merging format names one entry from several files. A file of any other
    format that names its sequence converts into an entry of its own, and two
    such files naming one entry lose one. A format that holds several sequences
    per file is such a format too. Its file names no sequence only when the
    source is scanned with ``multi_sequences_per_file``.

    Tolerant where :func:`get_track_converter` is strict. ``index_tracks_raw``
    resolves a format the caller has just *chosen*, where a typo is worth
    refusing. This function reads a format back out of an index it did not
    necessarily write, for a bulk gesture that warns per row and keeps going. An
    unregistered format is one warning per file and not an aborted run over the
    rest of the dataset, and it counts as a format that does not merge.
    """
    converter_cls = _registered_class(src_format)
    return converter_cls is not None and converter_cls.merges_per_sequence


def format_correction_format(src_format: str) -> str | None:
    """The format a correction of *src_format* is promoted as, when it is another.

    ``None`` when a correction of the format is promoted as the format itself, and
    for a format with no registered converter. The lookup is as tolerant as
    :func:`format_merges_per_sequence`.
    """
    converter_cls = _registered_class(src_format)
    return None if converter_cls is None else converter_cls.correction_format


def _registered_class(src_format: str) -> type[TrackConverter[Any]] | None:
    """The converter registered under *src_format*, or ``None``, never a refusal."""
    ensure_track_converters_registered()
    return TRACK_CONVERTERS.get(src_format)


def merge_on_column_union(
    frames: Sequence[pd.DataFrame], *, source: str = "the merged files"
) -> pd.DataFrame:
    """Concatenate the several files of one sequence, aligned on every column.

    What ``merges_per_sequence`` means, as an operation. The files are one per
    individual and need not agree on their columns -- TRex exports the fields
    its ``output_fields`` asked for, per individual -- so a column present for
    one and absent for another survives as NaN rather than dropping for the
    whole sequence.

    Files that are clips of one sequence, each numbered from frame 0, would merge
    into a table in which one frame number names a moment in each clip, so the
    merge refuses an ``id`` whose frame range in two files overlaps. It compares
    ranges, not the order of the files, which is the order of their paths. An
    individual whose ranges in two restarted clips happen to be disjoint passes.
    A file without a ``frame`` or an ``id`` column takes no part in the check.

    Two callers reach it: ``convert_all_tracks``, for files a user uploaded, and
    the TRex bridge, for files the tracker has just written. They had a copy
    each, which is the drift a declared capability exists to avoid.

    Reindexing rather than assigning the absent columns in, as both copies did:
    that assignment mutated the frames the converter had just returned, so a
    caller holding one saw columns it never produced appear in it.

    Args:
        frames: The converted file of each part of the sequence.
        source: The sequence, which a refusal names.

    Raises:
        ValueError: If an ``id`` has overlapping frame ranges in two files. The
            message names *source*, the id and both ranges.
    """
    _refuse_overlapping_ranges(frames, source)
    seen: set[str] = set()
    for frame in frames:
        seen.update(map(str, frame.columns))
    all_columns = sorted(seen)
    return pd.concat(
        [frame.reindex(columns=all_columns) for frame in frames],
        ignore_index=True,
    )


def _refuse_overlapping_ranges(frames: Sequence[pd.DataFrame], source: str) -> None:
    """Refuse *frames* when one id covers overlapping frame ranges in two of them."""
    spans: dict[Hashable, list[tuple[float, float]]] = {}
    for frame in frames:
        if "frame" not in frame.columns or "id" not in frame.columns:
            continue
        extent = frame.groupby("id")["frame"].agg(["min", "max"]).dropna()
        for identity, low, high in zip(
            extent.index.tolist(),
            extent["min"].tolist(),
            extent["max"].tolist(),
            strict=True,
        ):
            spans.setdefault(identity, []).append((low, high))
    for identity in sorted(spans, key=str):
        ordered = sorted(spans[identity])
        reach = ordered[0]
        for span in ordered[1:]:
            if span[0] <= reach[1]:
                msg = (
                    f"{source}: id {identity} covers frames {reach[0]:g} to "
                    f"{reach[1]:g} in one file and frames {span[0]:g} to "
                    f"{span[1]:g} in another. {REPEATED_FRAMES_REMEDY}"
                )
                raise ValueError(msg)
            reach = span if span[1] > reach[1] else reach
