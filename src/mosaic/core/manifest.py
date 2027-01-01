"""The dataset manifest: what ``dataset.yaml`` holds, and how it is read and written.

The manifest is the file that makes a directory a mosaic dataset. It names the
dataset, declares its :data:`roots`, declares the :class:`ScanSources` it draws
raw media, tracks and labels from, and carries the dataset's own notes and typed
tags.

**Roots live inside the dataset; sources deliberately do not.** A root holds that
root's own ``index.csv``, so a root outside the dataset would put the index
outside too and the dataset would stop being the thing you can copy, archive or
sync -- :func:`validate_root_inside` refuses one. A *source* is the opposite: it
exists to name storage elsewhere, its files are recorded by absolute ``abs_path``
from an index that is inside, and it is never created, never validated inside,
and never walked at load time.

**This module holds the format, and nothing else.** It takes no import from
:class:`~mosaic.core.dataset.Dataset`, so the format can be read, written, tested
and reviewed without the orchestrator. ``Dataset`` chooses the manifest a dataset
has and resolves its roots.

Not to be confused with :mod:`mosaic.core.pipeline.manifest`, which builds the
in-memory table of per-sequence work a feature run will do. The two share a word
and nothing else.
"""

from __future__ import annotations

import datetime
import json
import re
import uuid as uuid_module
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Annotated, ClassVar, Final, Literal, Self, TypeGuard

import yaml
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    FiniteFloat,
    PositiveInt,
    SerializerFunctionWrapHandler,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_serializer,
    model_validator,
)

from mosaic.core.json_object import JSON_OBJECT
from mosaic.core.json_value import JsonValue
from mosaic.core.media.store_division import RecordingIdentity, recording_name_problem
from mosaic.core.strict_model import StrictModel, located
from mosaic.core.pipeline._utils import atomic_write
from mosaic.core.pipeline.artifact_kinds import (
    LINKED_KINDS as LINKED_KINDS,  # re-exported for API/tests
    LinkedKind,
)
from mosaic.core.pipeline.definitions.store import DEFINITIONS_ROOT
from mosaic.core.pipeline.error_kind import ClassifiedError, ErrorKind
from mosaic.user_paths import user_path
from mosaic.core.pipeline.label_series import series_spec
from mosaic.core.pipeline.tracking_roots import TRACKING_ROOT, TRACKING_ROOTS
from mosaic.core.typed_attribute import (
    TypedAttributeType,
    TypedAttributeValue,
    validate_constraints,
    validate_typed_value,
)

__all__ = [
    "CAMERA_SOURCES_MANIFEST_VERSION",
    "CLOCK_MANIFEST_VERSION",
    "DIVISION_MANIFEST_VERSION",
    "GROUP_PATH_MANIFEST_VERSION",
    "LINKS_MANIFEST_VERSION",
    "MANAGED_BY_KEY",
    "MANIFEST_FILENAMES",
    "MANIFEST_MARKER_KEYS",
    "MANIFEST_VERSION",
    "NOTES_MAX_CHARS",
    "SEQUENCE_PATH_MANIFEST_VERSION",
    "SEVERAL_FOLDER_GROUP_MANIFEST_VERSION",
    "SOURCE_TRACKS_MANIFEST_VERSION",
    "SPLIT_ROLES",
    "TAGS_MAX_COUNT",
    "TAG_DESCRIPTION_MAX_LENGTH",
    "TAG_NAME_MAX_LENGTH",
    "UNDIVIDED_MANIFEST_VERSION",
    "AnyScanSource",
    "DatasetLink",
    "DatasetManifest",
    "DatasetTag",
    "GroupFrom",
    "LabelsScanSource",
    "ManifestVersionError",
    "UNUSABLE_LINK_ERRORS",
    "MediaClock",
    "MediaDivision",
    "MediaLayout",
    "MediaScanSource",
    "RawScanSource",
    "ScanSource",
    "ScanSources",
    "SequenceMatchMode",
    "SourceKind",
    "SourceMode",
    "SplitRole",
    "TracksScanSource",
    "backfill_roots",
    "declared_manifest_version",
    "default_roots",
    "empty_root_template",
    "legacy_tracking_roots",
    "manifest_header",
    "manifest_payload",
    "manifest_text",
    "migrate_to_current",
    "new_manifest",
    "now_stamp",
    "is_mosaic_manifest",
    "overlapping_sources",
    "parse_manifest",
    "paths_nest",
    "read_manifest",
    "resolve_manifest_path",
    "validate_root_inside",
    "write_manifest",
    "written_manifest_version",
]


CAMERA_SOURCES_MANIFEST_VERSION: Final = 10
"""The version that a media source which names entries or cameras raises a dataset to."""

CLOCK_MANIFEST_VERSION: Final = 11
"""The version that a media source which declares a clock raises a dataset to."""

MANIFEST_VERSION: Final = CLOCK_MANIFEST_VERSION
"""The newest manifest format this code reads and writes.

Bumped only for a change that older code would misread. Reading tolerates any
version at or below this one and migrates it in memory; a *higher* one raises
:class:`ManifestVersionError` rather than being read with the wrong rules.

3 added ``series`` to a labels source. Sources forbid unknown keys, so older
code met one with a schema error naming a field, which sends a reader looking
for a typo. The bump makes it the version error it is. ``libraries`` and
``splits`` needed no bump: each is a top-level key, and unknown top-level keys
are preserved. Code older than ``splits`` carries the key through a save without
enforcing it.

4 added ``division`` to a media source, and division rows to the media index.
Older code would read a division row as its whole store. Only a dataset that
divides a store writes 4 (:func:`written_manifest_version`). Every other
dataset writes :data:`UNDIVIDED_MANIFEST_VERSION`, which older code still opens.

5 added ``group_path_pattern`` to a tracks or labels source. Sources forbid
unknown keys, so older code would meet one as a schema error naming a field.
Only a dataset with a source that declares it writes 5
(:func:`written_manifest_version`).

6 renamed ``libraries`` to ``links`` and gave each link the kinds it provides.
Code older than ``links`` would preserve the key, resolve nothing through it,
and compute into its own tree what a link holds. Only a dataset that declares a
link writes 6. A manifest below 6 reads its ``libraries`` as links that provide
models (:func:`migrate_to_current`).

7 added ``sequence_path_pattern`` to a tracks or labels source. Sources forbid
unknown keys, so older code would meet one as a schema error naming a field.
Only a dataset with a source that declares it writes 7
(:func:`written_manifest_version`).

8 let a ``group_path_pattern`` with several capture groups name the group from
all of them, joined by ``_``. Older code reads the same field and takes the
first capture alone, so it would name every group differently. Only a dataset
with a source whose group pattern has more than one capture group writes 8.

9 added ``storage`` and three more columns to the tracks index. A row that says
``source`` has no stored table, and its raw file is converted when it is read.
Older code drops the columns it does not know when it writes an index, and the
row then reads as a stored table that is missing. Only a dataset where a
conversion leaves a table unstored writes 9
(``Dataset.declare_source_tracks``).

10 added ``entry_pattern`` and ``camera_sets`` to a media source. Sources forbid
unknown keys, so older code would meet one as a schema error naming a field.
Only a dataset with a media source that declares either is raised to 10
(:func:`written_manifest_version`). It stays at 10 once no source declares one,
because a save keeps a version from 9 up (``Dataset.save``).

11 added ``clock`` to a media source. Sources forbid unknown keys, so older code
would meet it as a schema error naming the field. Only a dataset with a media
source that declares it is raised to 11 (:func:`written_manifest_version`). It
stays at 11 once no source declares one, for the same reason.
"""

SOURCE_TRACKS_MANIFEST_VERSION: Final = 9
"""The version that a dataset with tracks rows without a stored table writes."""

SEVERAL_FOLDER_GROUP_MANIFEST_VERSION: Final = 8
"""The version that a dataset with a source grouping by several captures writes."""

SEQUENCE_PATH_MANIFEST_VERSION: Final = 7
"""The version that a dataset with a source naming sequences by path writes."""

LINKS_MANIFEST_VERSION: Final = 6
"""The version that a dataset declaring a link writes."""

GROUP_PATH_MANIFEST_VERSION: Final = 5
"""The version that a dataset with a source grouping by path writes."""

DIVISION_MANIFEST_VERSION: Final = 4
"""The version that a dataset dividing a media store writes."""

UNDIVIDED_MANIFEST_VERSION: Final = 3
"""The version that a manifest of a dataset without a divided store writes."""

SplitRole = Literal["train", "test", "sealed"]
"""The role of a group in a held-out protocol.

``train`` is what a model may learn from. ``test`` is held out: it may be scored
and a fitted model may be applied to it, but no fit may include it. ``sealed`` is
held out and scored only by an operator's own gesture. See
:attr:`DatasetManifest.splits`.
"""

SPLIT_ROLES: Final[tuple[SplitRole, ...]] = ("train", "test", "sealed")
"""Every :data:`SplitRole`, in the order they are documented."""

MANIFEST_FILENAMES: Final = ("dataset.yaml", "dataset.yml", "dataset.json")
"""Names probed, in order, when a dataset *directory* is handed to a reader."""

MANIFEST_MARKER_KEYS: Final = frozenset({"manifest_version", "uuid", "roots"})
"""Top-level keys of which every manifest mosaic writes holds at least one.

Other tools write files under the names in :data:`MANIFEST_FILENAMES`, such as
an Ultralytics data YAML saved as ``dataset.yaml``. Such a file parses as a
manifest, because unknown keys are preserved and an absent version reads as 1,
so a search tells it apart by these keys.
"""

MANAGED_BY_KEY: Final = "managed_by"
"""The top-level key naming the service that manages the dataset, such as mosaic-api.

The service writes it. The manifest does not model it, so it is read from
``preserved`` and needed no version bump.
"""

NOTES_MAX_CHARS: Final = 65_536
TAGS_MAX_COUNT: Final = 200
TAG_NAME_MAX_LENGTH: Final = 64
TAG_DESCRIPTION_MAX_LENGTH: Final = 500
SOURCE_ID_MAX_LENGTH: Final = 64


MediaLayout = Literal["stem", "per_sequence"]
"""How a media scan derives identity for a file no track table names.

``stem`` is the historical heuristic: the filename stem is the sequence, so a
multi-clip sequence re-derives as one sequence per clip. ``per_sequence`` reads
the declared layout -- ``<media_raw>/<entry key>/`` -- which is what the control
plane already writes.

``stem`` remains the default deliberately: ``match_mode="prefix"`` exists to
serve split recordings under the flat layout, and flipping the default would
silently re-identify every dataset relying on it.
"""

SequenceMatchMode = Literal["exact", "prefix"]
"""How a media file's stem is matched against known sequence names.

``exact`` requires the stem to be a sequence name. ``prefix`` matches the longest
sequence name that prefixes the stem, which is how split recordings named
``session01_001.mp4``, ``session01_002.mp4`` reach sequence ``session01``.
"""

GroupFrom = Literal["filename", "parent"]
"""Where a raw scan reads the group for a file holding several sequences.

Applies only under ``multi_sequences_per_file``; outside it, ``group_pattern``
is the knob. A closed set rather than a bare string because a typo previously
reached the indexer and silently produced an empty group.
"""

SourceKind = Literal["media", "tracks", "labels"]
"""Which raw root a declared source feeds."""

SourceMode = Literal["directory", "files"]
"""Whether a source claims a whole directory or an explicit list of files.

``directory`` walks and globs. ``files`` claims exactly what it lists and nothing
else in the same directory, which is what an import that selects some of a
folder's contents needs -- no glob expresses an arbitrary subset.
"""


class ManifestVersionError(ClassifiedError, RuntimeError):
    """A manifest declares a format version this code does not know.

    Raised on read rather than guessing. A newer manifest may hold fields whose
    absence changes meaning, so reading it under this version's rules and then
    saving would drop them silently.
    """

    error_kind: ClassVar[ErrorKind] = "unavailable"


UNUSABLE_LINK_ERRORS: Final = (
    OSError,
    ValueError,
    yaml.YAMLError,
    ManifestVersionError,
)
"""What opening the manifest at a link's path raises when it cannot be used.

An ``OSError`` says the dataset is away. The others say a manifest is there that does
not parse, does not validate, is newer than this mosaic, or is another dataset's.
"""


# ---------------------------------------------------------------- roots


_DEFAULT_ROOTS: Final[dict[str, str]] = {
    # raw: uploaded or referenced, never written by mosaic
    "media_raw": "media_raw",
    "tracks_raw": "tracks_raw",
    "labels_raw": "labels_raw",
    "labels": "labels",
    # derived: computed by mosaic, regenerable
    "media": "media",
    "tracks": "tracks",
    # Raw tracker output lives under _tracking/, not tracks_raw/, so tracks_raw
    # holds only user content. The per-tool roots come from the registry rather
    # than being spelled here, so a tracker added there cannot be forgotten here.
    TRACKING_ROOT: TRACKING_ROOT,
    **{key: root.default_path for key, root in TRACKING_ROOTS.items()},
    "features": "features",
    "models": "models",
    "frames": "media/frames",
    "frame_predictions": "frame_predictions",
    "selections": "selections",
    # derived: each camera's clock, recomputable from the media and the manifest
    "clocks": "clocks",
    # declared: one file per recording, camera and kind, such as a calibration
    "cameras": "cameras",
    # declared: arena layouts, one file per recording and camera
    "arenas": "arenas",
    # declared: feature definitions, source a user reads before running it
    DEFINITIONS_ROOT: DEFINITIONS_ROOT,
}

default_roots: Final[Mapping[str, str]] = MappingProxyType(_DEFAULT_ROOTS)
"""Every root a dataset declares, and where it sits relative to the dataset.

Read-only: it is the default argument of the manifest constructor and the
template every new dataset starts from, so a caller mutating it would repoint
every dataset created afterwards in the same process.
"""

_SOURCE_ROOT_KEYS: Final[tuple[str, ...]] = ("tracks_raw", "media_raw", "labels")


def empty_root_template() -> dict[str, str]:
    """One empty-valued key per declared root -- the "nothing loaded yet" state.

    Derived from :data:`default_roots` so the two cannot drift. An empty value
    reads as unset, which is what lets a partially declared manifest resolve the
    roots it does declare and raise only for the ones it does not.
    """
    return {key: "" for key in default_roots}


def backfill_roots(roots: dict[str, str]) -> dict[str, str]:
    """Add the roots a manifest predating them does not declare.

    **Absent keys are filled; present ones are never repointed.** A dataset whose
    ``trex`` root still reads ``tracks_raw/trex`` keeps it. Silently moving it
    would orphan every run already on disk *and* strand the index that names
    them -- and the legacy location is a state the sweeper must be able to
    recognize and decline, which it cannot do if loading has quietly erased the
    evidence.

    **``media_raw`` is deliberately not in the list, and cannot be.** Filling
    ``labels_raw`` adds an empty directory to a dataset that had no labels, which
    costs nothing. Filling ``media_raw`` on a dataset whose videos are in
    ``media/`` would point it at an empty directory and make its media vanish.
    So it is the one source root that may legitimately be absent -- which is why
    the media accessors resolve their root through
    :meth:`~mosaic.core.dataset.Dataset.resolve_media_root` while the tracks and
    labels accessors can pin theirs, and why the media names do not carry a
    ``_raw`` a caller could rely on.

    In place on the mapping it is handed, and returned for the caller to assign,
    so a manifest that needs no backfill round-trips unchanged.
    """
    for key in (
        TRACKING_ROOT,
        *TRACKING_ROOTS,
        "labels_raw",
        "frame_predictions",
        "selections",
        "clocks",
        "cameras",
        "arenas",
        DEFINITIONS_ROOT,
    ):
        _ = roots.setdefault(key, _DEFAULT_ROOTS[key])
    return roots


def validate_root_inside(base_dir: Path, path: str | Path, key: str) -> Path:
    """Return *path* unchanged, or raise because it leaves the dataset.

    Roots always live inside the dataset tree, and external storage is expressed
    as :class:`ScanSources` whose files are referenced by absolute ``abs_path``
    from an index that lives inside. An outside root puts that root's own
    ``index.csv`` outside too, and then the dataset is no longer the thing you
    can copy, archive or sync.

    Absolute is fine when it lands inside. The rule is about where a root is, not
    how it is written -- and the portability pass relativizes an inside-absolute
    root on its next run anyway.

    A ``~`` is expanded before the rule is applied, so it is judged on where it
    lands. Unexpanded it would be judged on how it is written: ``~/elsewhere`` is
    not absolute, so it would be read as a path *relative* to the dataset, land
    inside, and pass -- and the literal ``~`` would then be persisted as a root
    and recreated under the dataset on every load. Expanded, it is an outside
    root and refused like any other.

    The comparison resolves both sides. An unnormalized ``..`` or a symlink would
    otherwise let a root leave the dataset while reading as though it stayed.

    Args:
        base_dir: The dataset directory the root must land inside.
        path: The candidate root, absolute or relative to *base_dir*.
        key: The root's name, for the error message.

    Returns:
        *path* as a :class:`~pathlib.Path`, unchanged.

    Raises:
        ValueError: If *path* resolves outside *base_dir*.
    """
    candidate = user_path(path)
    absolute = candidate if candidate.is_absolute() else base_dir / candidate
    resolved = absolute.resolve()
    root = base_dir.resolve()
    if resolved != root and root not in resolved.parents:
        msg = (
            f"root {key!r} would resolve outside the dataset: {resolved} is not "
            f"under {root}. Roots live inside the dataset; to use storage "
            "elsewhere, declare a scan source for it -- those may point anywhere."
        )
        raise ValueError(msg)
    return candidate


def legacy_tracking_roots(roots: Mapping[str, str]) -> dict[str, str]:
    """Tracker roots still nested inside a *source* root -- the pre-relocation layout.

    ``{root key: declared path}``, in practice ``{"trex": "tracks_raw/trex"}`` on
    a dataset converted before the relocation. Empty on a current one.

    Two callers need this and want opposite things from it. A raw-tracks scan
    wants to know that tracker output is sitting inside a source root, where its
    exclusion cannot reach; a sweeper wants to know that a root it is about to
    delete under holds user content, and to decline. Both questions are "is this
    root somewhere uploads live", so they are answered once here.

    Nested-in-a-source-root, not merely absent-from ``_tracking``: a root
    pointing *outside the dataset* is a different fault with a different repair,
    and reporting it as legacy sends someone to fix the wrong thing.
    """
    return {
        key: declared
        for key, declared in roots.items()
        if key in TRACKING_ROOTS
        and declared
        and PurePosixPath(str(declared).replace("\\", "/")).parts[:1]
        in {(source,) for source in _SOURCE_ROOT_KEYS}
    }


# ---------------------------------------------------------------- sources


_SOURCE_ID_RE: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

_ENTRY_PATTERN_GROUPS: Final = frozenset({"group", "sequence", "camera"})
"""The named groups that a media source's ``entry_pattern`` may have."""

_DISCOVERY_FIELDS: Final = frozenset(
    {"recursive", "extensions", "patterns", "exclude_patterns"}
)
"""Knobs that describe a *walk*. Meaningless once a source lists its files."""


class ScanSource(StrictModel):
    """A declared place a dataset draws raw files from.

    A source may point anywhere -- that is its purpose. Its directory is never
    created and never required to exist at load time, so a manifest naming an
    unmounted NAS still opens.

    Attributes:
        id: Stable handle, used by ``--only`` and by the messages that name a
            source. Letters, digits, dot, dash and underscore.
        path: Where the files are. Absolute, or relative to the dataset.
        files: Paths relative to *path*. Non-empty makes this a ``files`` source,
            claiming exactly these and nothing else beside them.
        recursive: Walk subdirectories. Directory mode only.
        added_at: When the source was declared, for a human reading the file.
    """

    id: str
    path: str
    files: tuple[str, ...] = ()
    recursive: bool = True
    added_at: str = ""

    @property
    def mode(self) -> SourceMode:
        """``"files"`` when this source lists its files, else ``"directory"``."""
        return "files" if self.files else "directory"

    @field_validator("id")
    @classmethod
    def _id_is_a_token(cls, value: str) -> str:
        if not _SOURCE_ID_RE.match(value):
            msg = (
                f"source id {value!r} must start with a letter or digit and hold "
                f"only letters, digits, '.', '-' and '_' "
                f"(at most {SOURCE_ID_MAX_LENGTH} characters)"
            )
            raise ValueError(msg)
        return value

    @field_validator("path")
    @classmethod
    def _path_is_not_empty(cls, value: str) -> str:
        if not value.strip():
            msg = "source path must not be empty"
            raise ValueError(msg)
        return value

    @field_validator("files")
    @classmethod
    def _files_stay_under_path(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        """Every listed file is relative, escapes nothing, and appears once.

        An absolute entry or one containing ``..`` would let the source claim
        files outside its own ``path``, which makes its claimed set unbounded --
        and the claimed set is exactly what the overlap check and the scan's
        replace scope are computed from.
        """
        seen: set[str] = set()
        for entry in value:
            if not entry.strip():
                msg = "source files must not contain an empty entry"
                raise ValueError(msg)
            if Path(entry).is_absolute():
                msg = f"source file {entry!r} must be relative to the source path"
                raise ValueError(msg)
            if ".." in PurePosixPath(entry.replace("\\", "/")).parts:
                msg = f"source file {entry!r} must not contain '..'"
                raise ValueError(msg)
            if entry in seen:
                msg = f"source file {entry!r} is listed twice"
                raise ValueError(msg)
            seen.add(entry)
        return value

    def _inapplicable_fields(self) -> frozenset[str]:
        """The knobs that mean nothing on this source, given its mode."""
        return _DISCOVERY_FIELDS if self.files else frozenset()

    @model_serializer(mode="wrap")
    def _omit_what_was_never_declared(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        """Leave an inapplicable knob out of a dump unless the source declared it.

        The rules below read ``model_fields_set`` to tell a knob the author wrote
        from one sitting at its default, and they are right to: a manifest that
        says ``recursive: true`` beside a file list is stating something false,
        even though the value is the default.

        A plain dump defeats that. It names every field, so re-parsing it made
        every file source look as though it had declared a walk, and a dataset
        holding one refused every later edit to its manifest. Omitting what was
        never declared keeps the two in step: what a dump says is what the source
        said, and ``model_validate(model_dump())`` returns the source it was given.
        """
        dumped: dict[str, object] = handler(self)
        for name in self._inapplicable_fields() - self.model_fields_set:
            _ = dumped.pop(name, None)
        return dumped

    @model_validator(mode="after")
    def _a_file_list_declares_no_walk(self) -> Self:
        if not self.files:
            return self
        declared = sorted(_DISCOVERY_FIELDS & self.model_fields_set)
        if declared:
            msg = (
                f"source {self.id!r} lists files, so {declared} "
                "do not apply -- a listed file is claimed whatever a glob says. "
                "Drop them, or drop 'files' to make this a directory source."
            )
            raise ValueError(msg)
        return self


class MediaDivision(StrictModel):
    """How a media source divides each imgstore recording it finds into sequences.

    Attributes:
        frames: The frames of a full division, a whole multiple of the store's
            ``chunksize``. A scan refuses any other value.
        identity: Whether a recording is one store, or every store of one
            camera serial.
        name: The recording's name, in place of the one its identity derives:
            ``<camera_serial>_<directory name>`` by store, the serial by camera.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    frames: PositiveInt
    identity: RecordingIdentity = "store"
    name: str | None = None

    @field_validator("name")
    @classmethod
    def _name_names_a_recording(cls, value: str | None) -> str | None:
        if value is None:
            return None
        problem = recording_name_problem(value)
        if problem is not None:
            msg = f"division name {value!r} {problem}"
            raise ValueError(msg)
        return value


def _refuse_boolean(value: object) -> object:
    """Refuse a boolean, which would otherwise count as 0 or 1."""
    if isinstance(value, bool):
        msg = "a boolean is not a number"
        raise ValueError(msg)
    return value


class MediaClock(StrictModel):
    """How the frames of a media source's cameras are timed.

    The keys of both maps are cameras as the media index names them, and ``""``
    is a camera without a name.

    Attributes:
        kind: What gives each frame its time: the frame counter, the counter
            less a declared offset, per-frame times, or the frame rate.
        offset_s: The seconds added to the source time of each camera. Required
            for ``rate_offset``.
        frame_number_offset: The number subtracted from the counter of each
            camera. Required for ``frame_number_offset`` and refused for every
            other kind.
        reader: The reader of the companion file that times a plain video, for
            ``frame_number`` and ``timestamps`` only.
        clock_id: The name of the clock of every camera the source indexes, in
            place of each camera's default.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["frame_number", "frame_number_offset", "timestamps", "rate_offset"]
    offset_s: (
        dict[str, Annotated[FiniteFloat, BeforeValidator(_refuse_boolean)]] | None
    ) = None
    frame_number_offset: (
        dict[str, Annotated[int, BeforeValidator(_refuse_boolean)]] | None
    ) = None
    reader: Literal["frametimes_npy"] | None = None
    clock_id: str | None = None

    @field_validator("clock_id")
    @classmethod
    def _clock_id_is_a_name(cls, value: str | None) -> str | None:
        if value is not None and (not value or value != value.strip()):
            msg = f"clock_id {value!r} is blank or padded"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _the_fields_belong_to_the_kind(self) -> Self:
        if self.kind == "rate_offset" and self.offset_s is None:
            msg = "offset_s is required for kind 'rate_offset'"
            raise ValueError(msg)
        offsets_counters = self.kind == "frame_number_offset"
        if offsets_counters and self.frame_number_offset is None:
            msg = "frame_number_offset is required for kind 'frame_number_offset'"
            raise ValueError(msg)
        if not offsets_counters and self.frame_number_offset is not None:
            msg = (
                "frame_number_offset applies only to kind 'frame_number_offset', "
                f"not {self.kind!r}"
            )
            raise ValueError(msg)
        if self.reader is not None and self.kind not in ("frame_number", "timestamps"):
            msg = (
                "reader applies only to kind 'frame_number' or 'timestamps', "
                f"not {self.kind!r}"
            )
            raise ValueError(msg)
        return self


class MediaScanSource(ScanSource):
    """A source feeding ``media_raw``.

    Attributes:
        extensions: Which suffixes count as media. Directory mode only.
        layout: How identity is derived for a file no track table names.
        match_mode: How a stem is matched against known sequence names.
        division: How each imgstore recording found is divided into sequences,
            ``None`` to index each store whole.
        entry_pattern: Regex searched in a video's path below *path*, with ``/``
            separators, whose named groups give the video's entry:
            ``sequence``, and optionally ``group`` and ``camera``. ``None`` names
            a video from its stem or its folder, as *layout* says. It is refused
            beside a *layout* other than ``stem``.
        camera_sets: Sets of camera serials that record together, each of at
            least two serials. A source names a serial in one set only, and two
            sources that name a serial declare the same set for it.
        clock: How the frames of the source's cameras are timed, ``None`` to
            declare nothing.
    """

    kind: Literal["media"] = "media"
    extensions: tuple[str, ...] = (".mp4", ".avi")
    layout: MediaLayout = "stem"
    match_mode: SequenceMatchMode = "exact"
    division: MediaDivision | None = None
    entry_pattern: str | None = None
    camera_sets: tuple[tuple[str, ...], ...] = ()
    clock: MediaClock | None = None

    def _inapplicable_fields(self) -> frozenset[str]:
        """The knobs of :class:`ScanSource`, and each optional one while unset."""
        declared = {
            "division": self.division is not None,
            "entry_pattern": self.entry_pattern is not None,
            "camera_sets": bool(self.camera_sets),
            "clock": self.clock is not None,
        }
        unset = frozenset(name for name, is_set in declared.items() if not is_set)
        return super()._inapplicable_fields() | unset

    @field_validator("entry_pattern")
    @classmethod
    def _entry_pattern_names_an_entry(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            compiled = re.compile(value)
        except re.error as error:
            msg = f"entry_pattern {value!r} is not a regular expression: {error}"
            raise ValueError(msg) from error
        if "sequence" not in compiled.groupindex:
            msg = (
                f"entry_pattern {value!r} has no group named 'sequence'; "
                "write it as (?P<sequence>...)"
            )
            raise ValueError(msg)
        unknown = sorted(set(compiled.groupindex) - _ENTRY_PATTERN_GROUPS)
        if unknown:
            named = ", ".join(repr(name) for name in unknown)
            msg = (
                f"entry_pattern {value!r} has the named group(s) {named}; "
                f"the names it reads are {sorted(_ENTRY_PATTERN_GROUPS)}"
            )
            raise ValueError(msg)
        return value

    @field_validator("camera_sets")
    @classmethod
    def _camera_sets_are_disjoint(
        cls, value: tuple[tuple[str, ...], ...]
    ) -> tuple[tuple[str, ...], ...]:
        named: set[str] = set()
        for serials in value:
            if len(serials) < 2:
                msg = f"camera set {list(serials)} needs at least two serials"
                raise ValueError(msg)
            own: set[str] = set()
            for serial in serials:
                if not serial or serial != serial.strip():
                    msg = f"camera set {list(serials)} has a blank or padded serial"
                    raise ValueError(msg)
                if serial in own:
                    msg = f"camera set {list(serials)} names serial {serial!r} twice"
                    raise ValueError(msg)
                if serial in named:
                    msg = f"camera_sets names serial {serial!r} in two camera sets"
                    raise ValueError(msg)
                own.add(serial)
            named |= own
        return value

    @model_validator(mode="after")
    def _an_entry_pattern_replaces_no_layout(self) -> Self:
        if self.entry_pattern is not None and self.layout != "stem":
            msg = (
                f"source {self.id!r} declares entry_pattern beside layout "
                f"{self.layout!r}; both name a video's entry, so entry_pattern "
                "takes layout 'stem' only"
            )
            raise ValueError(msg)
        return self

    @field_validator("extensions")
    @classmethod
    def _dotted_and_lowercase(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        normalized: list[str] = []
        for entry in value:
            stripped = entry.strip().lower()
            if not stripped or stripped == ".":
                msg = "source extensions must not contain an empty entry"
                raise ValueError(msg)
            normalized.append(stripped if stripped.startswith(".") else f".{stripped}")
        return tuple(normalized)


class RawScanSource(ScanSource):
    """Shared shape of a source feeding ``tracks_raw`` or ``labels_raw``.

    Attributes:
        patterns: Globs selecting files under *path*. Directory mode only.
        src_format: Which converter reads these files.
        exclude_patterns: Basename globs to skip. Directory mode only.
        multi_sequences_per_file: One file holds several sequences.
        group_from: Where the group comes from, under multi-sequence files only.
        group_pattern: Regex searched in the file stem, as the converter names
            the sequence, whose first capture group is the group. Outside
            multi-sequence files only.
        group_path_pattern: Regex searched in the file's path relative to
            *path*, with ``/`` separators, whose capture groups, joined by
            ``_`` in order, are the group. It reaches folders, which the stem
            does not.
        sequence_path_pattern: Regex searched in the file's path relative to
            *path*, with ``/`` separators, whose capture groups, joined by
            ``__`` in order, name the sequence in place of the converter's rule
            for the stem. Outside multi-sequence files only.
        md5: Checksum each file. On by default because the composition hash is
            over these checksums, and a re-index re-hashes only what changed.
    """

    patterns: tuple[str, ...]
    src_format: str
    exclude_patterns: tuple[str, ...] = ()
    multi_sequences_per_file: bool = False
    group_from: GroupFrom | None = None
    group_pattern: str | None = None
    group_path_pattern: str | None = None
    sequence_path_pattern: str | None = None
    md5: bool = True

    @field_validator("group_path_pattern", "sequence_path_pattern")
    @classmethod
    def _path_pattern_is_a_regex_with_a_group(
        cls, value: str | None, info: ValidationInfo
    ) -> str | None:
        if value is None:
            return None
        try:
            compiled = re.compile(value)
        except re.error as error:
            msg = f"{info.field_name} {value!r} is not a regular expression: {error}"
            raise ValueError(msg) from error
        if compiled.groups < 1:
            msg = (
                f"{info.field_name} {value!r} has no capture group; "
                "it names its result from the parenthesized parts"
            )
            raise ValueError(msg)
        return value

    @field_validator("src_format")
    @classmethod
    def _src_format_is_not_empty(cls, value: str) -> str:
        if not value.strip():
            msg = "source src_format must not be empty"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _one_grouping_rule(self) -> Self:
        """``group_from`` and ``group_pattern`` answer the same question.

        They apply on opposite sides of ``multi_sequences_per_file``, so
        declaring both means one of them is dead and which one depends on a flag
        elsewhere in the source. The indexer refuses the same combination.
        ``group_path_pattern`` is a third spelling of the same answer.
        """
        if self.group_pattern is not None and self.group_path_pattern is not None:
            msg = (
                f"source {self.id!r} declares both group_pattern and "
                "group_path_pattern; one reads the file stem and the other the "
                "path, so exactly one can name the group"
            )
            raise ValueError(msg)
        if self.group_from is not None and self.group_path_pattern is not None:
            msg = (
                f"source {self.id!r} declares both group_from and "
                "group_path_pattern; exactly one can name the group"
            )
            raise ValueError(msg)
        if self.group_from is not None and self.group_pattern is not None:
            msg = (
                f"source {self.id!r} declares both group_from and group_pattern; "
                "group_from applies under multi_sequences_per_file and "
                "group_pattern outside it, so exactly one can take effect"
            )
            raise ValueError(msg)
        if self.sequence_path_pattern is not None and self.multi_sequences_per_file:
            msg = (
                f"source {self.id!r} declares both sequence_path_pattern and "
                "multi_sequences_per_file; a file of several sequences has no "
                "sequence to name from its path"
            )
            raise ValueError(msg)
        if self.group_from is not None and not self.multi_sequences_per_file:
            msg = (
                f"source {self.id!r} declares group_from without "
                "multi_sequences_per_file, where it has no effect; "
                "use group_pattern instead"
            )
            raise ValueError(msg)
        return self


class TracksScanSource(RawScanSource):
    """A source feeding ``tracks_raw``."""

    kind: Literal["tracks"] = "tracks"
    patterns: tuple[str, ...] = ("*.npy", "*.h5", "*.csv")
    src_format: str = "calms21_npy"


_PER_SEQUENCE_FIELDS: Final = frozenset(
    {
        "patterns",
        "src_format",
        "exclude_patterns",
        "multi_sequences_per_file",
        "group_from",
        "group_pattern",
        "group_path_pattern",
        "sequence_path_pattern",
        "md5",
    }
)
"""Knobs that describe a per-sequence label file. Meaningless on a series source."""


class LabelsScanSource(RawScanSource):
    """A source feeding ``labels_raw``.

    Two shapes, told apart by *series*.

    Left unset, this is a source of uploaded label files: one current state per
    sequence, read by the converter *src_format* names, indexed into
    ``labels_raw/index.csv``.

    Set, it claims **revisions of a versioned label series** -- an editor's saved
    states, such as the keypoint annotator's -- usually from another dataset.
    Those are indexed into ``labels_raw/<series>/index.csv``, one row per
    revision, and never enter a per-sequence composition. File mode is the usual
    spelling: a dataset that trains a model lists exactly the revisions it
    trained on, which is also the record of what it consumed.

    Attributes:
        series: A declared label series, or ``None`` for uploaded label files.
    """

    kind: Literal["labels"] = "labels"
    patterns: tuple[str, ...] = ("*.csv", "*.npy", "*.pkl")
    src_format: str = "boris_aggregated_csv"
    series: str | None = None

    def _inapplicable_fields(self) -> frozenset[str]:
        base = super()._inapplicable_fields()
        return base | _PER_SEQUENCE_FIELDS if self.series is not None else base

    @model_validator(mode="after")
    def _a_series_declares_no_per_sequence_knobs(self) -> Self:
        """What a series holds is fixed by its declaration, not by the source.

        The payload filename and format come from the series registry. A source
        that also named a glob or a converter would be stating the same fact a
        second way, and the two could disagree. ``model_fields_set`` is read
        rather than the values, because the defaults are per-sequence defaults
        and are present on every instance; a dump leaves the undeclared ones out,
        so this holds across a round trip too.
        """
        if self.series is None:
            return self
        try:
            _ = series_spec(self.series)
        except KeyError as exc:
            raise ValueError(str(exc.args[0])) from exc
        declared = sorted(_PER_SEQUENCE_FIELDS & self.model_fields_set)
        if declared:
            msg = (
                f"source {self.id!r} claims the {self.series!r} label series, so "
                f"{declared} do not apply -- a series fixes what its files "
                "are. Drop them, or drop 'series' to make this a source of "
                "uploaded label files."
            )
            raise ValueError(msg)
        return self


AnyScanSource = MediaScanSource | TracksScanSource | LabelsScanSource


class ScanSources(StrictModel):
    """Every declared source, by the root it feeds.

    Attributes:
        media: Sources feeding ``media_raw``.
        tracks: Sources feeding ``tracks_raw``.
        labels: Sources feeding ``labels_raw``.
    """

    media: tuple[MediaScanSource, ...] = ()
    tracks: tuple[TracksScanSource, ...] = ()
    labels: tuple[LabelsScanSource, ...] = ()

    @model_validator(mode="after")
    def _ids_unique_within_a_kind(self) -> Self:
        for kind in ("media", "tracks", "labels"):
            seen: set[str] = set()
            for source in self.of_kind(kind):
                if source.id in seen:
                    msg = f"two {kind} sources share the id {source.id!r}"
                    raise ValueError(msg)
                seen.add(source.id)
        return self

    @model_validator(mode="after")
    def _media_sources_agree_on_camera_sets(self) -> Self:
        """A serial that two media sources name has the same set in both."""
        declared: dict[str, tuple[frozenset[str], str]] = {}
        for source in self.media:
            for serials in source.camera_sets:
                camera_set = frozenset(serials)
                for serial in serials:
                    other, owner = declared.setdefault(serial, (camera_set, source.id))
                    if other != camera_set:
                        msg = (
                            f"serial {serial!r} is in different camera sets of "
                            f"media sources {owner!r} and {source.id!r}"
                        )
                        raise ValueError(msg)
        return self

    def of_kind(self, kind: SourceKind) -> tuple[AnyScanSource, ...]:
        """The declared sources feeding *kind*, in declaration order."""
        if kind == "media":
            return self.media
        if kind == "tracks":
            return self.tracks
        return self.labels

    def with_kind(self, kind: SourceKind, sources: Iterable[AnyScanSource]) -> Self:
        """A copy with *kind*'s sources replaced, re-validating this collection.

        The sources are passed as model instances, not dumped to dictionaries and
        re-parsed. A dump names every field, including the ones a source left at
        its default -- and ``model_fields_set`` is exactly what tells a file-mode
        source apart from one that declared a walk. Round-tripping through a dump
        therefore made every existing file source look as though it had asked for
        ``extensions`` and ``recursive`` too, so declaring any *second* source
        failed by re-validating the first.

        The collection's own rules -- unique ids within a kind -- still run,
        which is the validation this call is for.
        """
        listed = tuple(sources)
        if kind == "media":
            return type(self)(
                media=tuple(s for s in listed if isinstance(s, MediaScanSource)),
                tracks=self.tracks,
                labels=self.labels,
            )
        if kind == "tracks":
            return type(self)(
                media=self.media,
                tracks=tuple(s for s in listed if isinstance(s, TracksScanSource)),
                labels=self.labels,
            )
        return type(self)(
            media=self.media,
            tracks=self.tracks,
            labels=tuple(s for s in listed if isinstance(s, LabelsScanSource)),
        )

    def select(
        self, kind: SourceKind, only: Sequence[str] = ()
    ) -> tuple[AnyScanSource, ...]:
        """The sources of *kind*, or just those *only* names.

        Args:
            kind: Which root's sources to return.
            only: Source ids to restrict to. Empty means all of them.

        Returns:
            The selected sources, in declaration order.

        Raises:
            KeyError: If *only* names an id this kind does not declare. The
                message lists what is declared, because the usual cause is a
                typo and the usual repair is reading the real ids.
        """
        declared = self.of_kind(kind)
        if not only:
            return declared
        wanted = set(only)
        known = {source.id for source in declared}
        missing = sorted(wanted - known)
        if missing:
            msg = (
                f"no {kind} source named {missing[0]!r}; "
                f"declared: {sorted(known) or 'none'}"
            )
            raise KeyError(msg)
        return tuple(source for source in declared if source.id in wanted)


def overlapping_sources(
    sources: Sequence[AnyScanSource],
    resolve: Callable[[str], Path],
    *,
    walk: Callable[[AnyScanSource, AnyScanSource], bool | None] | None = None,
    left_alone: Callable[[Path, Path], bool] | None = None,
) -> tuple[str, str] | None:
    """The first pair of sources whose claimed files could intersect, or ``None``.

    Two sources of one kind claiming the same file make the scan's replace scope
    ambiguous: which recipe identifies that file becomes a question about
    declaration order rather than about the manifest. Refusing at declaration
    keeps the claimed sets a partition, which is what lets a scan replace one
    source's rows without touching another's.

    The three cases, and why they differ:

    - **directory against directory** -- when either path contains the other,
      decided by *walk* where it answers, and refused otherwise. *walk* answers
      for two sources whose files a walk can tell apart, such as two tracks
      sources over one existing folder: whether a file is taken by both walks.
      Without an answer, containment is the conservative test, because a walk's
      set cannot be known without touching disk.
    - **files against files** -- refused only on a shared resolved file. Several
      import batches under one directory are legal and expected; that is the
      case selective import produces.
    - **files against directory** -- refused when the file source's path is at or
      under the directory source's tree, since the walk would claim those files
      too.

    Before these, a source whose path a directory source above it leaves alone
    claims no file that the one above claims, whatever their modes.

    Args:
        sources: The sources of one kind, including the candidate.
        resolve: Turns a declared path into an absolute one.
        walk: Given two directory sources whose paths nest, ``True`` when they
            share a file, ``False`` when they share none, and ``None`` when a
            walk cannot tell.
        left_alone: Given the path of a directory source and a path, whether that
            source leaves the path alone, as it does a folder that an export
            added below it.

    Returns:
        The ids of the first overlapping pair, or ``None``.
    """
    resolved = [(source, resolve(source.path)) for source in sources]
    for index, (left, left_path) in enumerate(resolved):
        for right, right_path in resolved[index + 1 :]:
            if left_alone is not None and (
                (left.mode == "directory" and left_alone(left_path, right_path))
                or (right.mode == "directory" and left_alone(right_path, left_path))
            ):
                continue
            if _claims_intersect(left, left_path, right, right_path, walk):
                return (left.id, right.id)
    return None


def paths_nest(left: Path, right: Path) -> bool:
    """Whether *left* and *right* are equal or one contains the other."""
    return _under_or_equal(left, right) or _under_or_equal(right, left)


def _under_or_equal(inner: Path, outer: Path) -> bool:
    return inner == outer or outer in inner.parents


def _claims_intersect(
    left: AnyScanSource,
    left_path: Path,
    right: AnyScanSource,
    right_path: Path,
    walk: Callable[[AnyScanSource, AnyScanSource], bool | None] | None,
) -> bool:
    if left.mode == "files" and right.mode == "files":
        left_files = {left_path / entry for entry in left.files}
        right_files = {right_path / entry for entry in right.files}
        return bool(left_files & right_files)
    if left.mode == "files":
        return _under_or_equal(left_path, right_path)
    if right.mode == "files":
        return _under_or_equal(right_path, left_path)
    if not paths_nest(left_path, right_path):
        return False
    shared = None if walk is None else walk(left, right)
    return shared is None or shared


# ---------------------------------------------------------------- tags


class DatasetTag(StrictModel):
    """One typed attribute describing the dataset as a whole.

    The field names match the tag definitions and assignments mosaic-api keeps
    for sequences and individuals, so a tag means the same thing on either side
    and moving one across is a mapping rather than a translation. Definition and
    value collapse into a single entry because a dataset-level tag has exactly
    one holder: there is no vocabulary shared across many targets, and so nothing
    for a constraint change to narrow *against*. Redefining a tag re-validates
    its own value and raises if it no longer fits, which is that protection one
    row wide.

    Not to be confused with the per-sequence tags mosaic-api owns, which are how
    sequences are grouped for analysis. These describe the dataset itself.

    Attributes:
        name: Case-insensitively unique within the manifest.
        type: One of the six typed-attribute types.
        type_constraints: Bounds or options, whose legal keys depend on *type*.
        value: The value, satisfying *type* and *type_constraints*. Always
            ``None`` for a ``label``, which is presence-only.
        description: What the tag means, for whoever reads it next.
        display_order: Ordering hint. Ties break on *name*.
    """

    name: str
    type: TypedAttributeType
    type_constraints: dict[str, JsonValue] = Field(default_factory=dict)
    value: TypedAttributeValue = None
    description: str | None = None
    display_order: int = 0

    @field_validator("name")
    @classmethod
    def _name_is_bounded(cls, value: str) -> str:
        if not value.strip():
            msg = "tag name must not be empty"
            raise ValueError(msg)
        if len(value) > TAG_NAME_MAX_LENGTH:
            msg = f"tag name {value!r} exceeds {TAG_NAME_MAX_LENGTH} characters"
            raise ValueError(msg)
        return value

    @field_validator("description")
    @classmethod
    def _description_is_bounded(cls, value: str | None) -> str | None:
        if value is not None and len(value) > TAG_DESCRIPTION_MAX_LENGTH:
            msg = (
                f"tag description exceeds {TAG_DESCRIPTION_MAX_LENGTH} characters "
                f"({len(value)})"
            )
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _constraints_then_value(self) -> Self:
        """Constraints first, then the value against them.

        In that order because a malformed constraint reported against a value
        sends the reader to the wrong field.

        **A ``None`` value means the tag is declared but not yet set**, and is
        legal for every type. Definition and assignment are one entry here, but
        they remain two acts: declaring that a dataset *has* a cohort is useful
        before anybody knows which cohort. ``label`` is the exception in the
        other direction -- it is presence-only, so ``None`` is not merely allowed
        but required, and that is checked rather than skipped.
        """
        try:
            validate_constraints(self.type, self.type_constraints)
            if self.value is not None or self.type == "label":
                validate_typed_value(self.type, self.type_constraints, self.value)
        except ValueError as exc:
            msg = f"tag {self.name!r}: {exc}"
            raise ValueError(msg) from exc
        return self


# ---------------------------------------------------------------- links


class DatasetLink(StrictModel):
    """Another dataset whose derived data this one may read.

    Any dataset may be linked: a group's shared library of trained models, or
    the source of a project copy. A lookup that misses this dataset's own data
    for a kind the link provides falls through to each link in declaration
    order. A model is named by its run identifier, which is content and carries
    no location, so the identifier an inference run mints is the same from every
    dataset that links the one holding the model, and the same again after the
    model is copied in beside it.

    **A link, like a source, may point outside the dataset.** It names storage
    this dataset reads and does not own, and nothing is ever written through it.

    Attributes:
        id: What the link is called. Unique within a manifest.
        path: Where the linked dataset is. Absolute, or relative to this
            dataset, which is the spelling that survives the tree being mounted
            elsewhere.
        uuid: The linked manifest's own ``uuid``, recorded when the link was
            made. It is what tells a dataset that moved from a different dataset
            now sitting at the old path; empty means it was never recorded and
            is not checked.
        added_at: When the link was declared, ISO-8601 UTC.
        provides: The kinds of derived data read through the link, each named
            once. Every kind unless declared.
    """

    id: str
    path: str
    uuid: str = ""
    added_at: str = ""
    provides: tuple[LinkedKind, ...] = LINKED_KINDS

    @field_validator("id")
    @classmethod
    def _id_is_a_safe_token(cls, value: str) -> str:
        if not _SOURCE_ID_RE.match(value):
            msg = (
                f"link id {value!r} must start with a letter or digit and hold "
                f"only letters, digits, '.', '_' and '-', up to "
                f"{SOURCE_ID_MAX_LENGTH} characters"
            )
            raise ValueError(msg)
        return value

    @field_validator("path")
    @classmethod
    def _path_is_not_empty(cls, value: str) -> str:
        if not value.strip():
            msg = "link path must not be empty"
            raise ValueError(msg)
        return value

    @field_validator("provides")
    @classmethod
    def _provides_names_each_kind_once(
        cls, value: tuple[LinkedKind, ...]
    ) -> tuple[LinkedKind, ...]:
        if not value:
            msg = "a link provides at least one kind"
            raise ValueError(msg)
        repeated = sorted({kind for kind in value if value.count(kind) > 1})
        if repeated:
            msg = f"a link names {', '.join(repeated)} more than once in provides"
            raise ValueError(msg)
        return value


# ---------------------------------------------------------------- the manifest


class DatasetManifest(BaseModel):
    """Everything ``dataset.yaml`` holds.

    Attributes:
        manifest_version: The format version the manifest is at, at least
            :data:`UNDIVIDED_MANIFEST_VERSION`. See
            :func:`written_manifest_version`.
        name: What the dataset is called.
        version: The dataset's own version string, for whoever curates it.
        uuid: Minted once at creation and never rewritten.
        created_at: When the manifest was first written, ISO-8601 UTC.
        roots: Named directories, always inside the dataset.
        sources: Declared scan recipes, which point wherever the data is.
        notes: Free text that travels with the dataset.
        tags: Typed attributes describing the dataset.
        continuous_groups: Groups whose sequences are time divisions of one
            recording rather than independent trials. See
            :meth:`is_continuous_group`.
        splits: The role of each named group in a held-out protocol, ``train``,
            ``test`` or ``sealed``. A group absent here has no role. The roles
            are an operator's declaration; mosaic reads them and does not
            enforce them against older code. See :mod:`mosaic.core.splits`.
        links: Other datasets whose derived data this one may read. See
            :class:`DatasetLink`.
        meta: Structured per-subsystem metadata, written by converters.
        preserved: Top-level keys this version does not model, kept verbatim.
        migrated_from: The version read from disk, when it was older than
            :data:`UNDIVIDED_MANIFEST_VERSION`. ``None`` otherwise.
    """

    # Tolerant where every submodel is strict. A source is a replayable recipe
    # and a tag is a typed contract, where a mistyped key means the next scan
    # runs a different recipe or a tag loses a constraint. Those models derive
    # from ``StrictModel`` and raise. An unknown key here is somebody's future
    # field, kept rather than refused.
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore")

    manifest_version: int = UNDIVIDED_MANIFEST_VERSION
    name: str = "unnamed"
    version: str = "0.1"
    uuid: str | None = None
    created_at: str | None = None
    roots: dict[str, str] = Field(default_factory=empty_root_template)
    sources: ScanSources = Field(default_factory=ScanSources)
    notes: str = ""
    tags: tuple[DatasetTag, ...] = ()
    continuous_groups: tuple[str, ...] = ()
    splits: dict[str, SplitRole] = Field(default_factory=dict)
    links: tuple[DatasetLink, ...] = ()
    meta: dict[str, JsonValue] = Field(default_factory=dict)

    # Not written as themselves: `preserved` is re-emitted by name after the
    # modeled keys, and `migrated_from` is a fact about this read, not about the
    # dataset.
    preserved: dict[str, JsonValue] = Field(default_factory=dict, exclude=True)
    migrated_from: int | None = Field(default=None, exclude=True)

    @model_validator(mode="before")
    @classmethod
    def _capture_unknown_keys(cls, data: dict[str, object]) -> dict[str, object]:
        """Move every unmodeled top-level key into ``preserved``.

        This is what makes retiring a field free. A key this version stopped
        modeling is not deleted from the file; it is carried through the
        load-and-save round trip untouched, so a manifest edited by a tool that
        knows about it keeps working.

        ``preserved`` is itself a modeled field, so it never lands in *unknown*
        and a hand-written one is simply replaced by what this read found.
        """
        known = set(cls.model_fields)
        unknown = {key: value for key, value in data.items() if key not in known}
        if not unknown:
            return data
        modeled = {key: value for key, value in data.items() if key in known}
        return {**modeled, "preserved": unknown}

    @field_validator("notes")
    @classmethod
    def _notes_is_bounded(cls, value: str) -> str:
        if len(value) > NOTES_MAX_CHARS:
            msg = (
                f"notes is {len(value)} characters, over the "
                f"{NOTES_MAX_CHARS} limit; long prose belongs in a file the "
                "dataset references rather than in the manifest"
            )
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _tags_are_uniquely_named_and_bounded(self) -> Self:
        if len(self.tags) > TAGS_MAX_COUNT:
            msg = f"manifest declares {len(self.tags)} tags, over the {TAGS_MAX_COUNT} limit"
            raise ValueError(msg)
        seen: dict[str, str] = {}
        for tag in self.tags:
            folded = tag.name.casefold()
            if folded in seen:
                msg = (
                    f"tags {seen[folded]!r} and {tag.name!r} differ only by case; "
                    "tag names are matched case-insensitively, as they are in "
                    "mosaic-api"
                )
                raise ValueError(msg)
            seen[folded] = tag.name
        return self

    @field_validator("continuous_groups")
    @classmethod
    def _continuous_groups_are_named_and_unique(
        cls, value: tuple[str, ...]
    ) -> tuple[str, ...]:
        """A continuous group must be named, and named once.

        The empty group -- legal everywhere else, because ``group`` is an
        optional namespace -- cannot be continuous. A continuous group *is* the
        recording its sequences divide, so it is the one place the name carries
        meaning rather than merely disambiguating.
        """
        seen: set[str] = set()
        for name in value:
            if not name:
                msg = (
                    "continuous_groups names the empty group. A continuous "
                    "group is the recording its sequences divide, so it has to "
                    "be named; the empty group is the absence of one."
                )
                raise ValueError(msg)
            if name in seen:
                msg = f"continuous_groups lists {name!r} more than once"
                raise ValueError(msg)
            seen.add(name)
        return value

    @field_validator("splits")
    @classmethod
    def _split_groups_are_named(
        cls, value: dict[str, SplitRole]
    ) -> dict[str, SplitRole]:
        """A role is given to a named group.

        The role of a group is a closed set, which the type enforces. The empty
        group is refused because ``group`` is an optional namespace: an empty
        name is the absence of a group, and a role on it would silently cover
        every sequence recorded without one.
        """
        if "" in value:
            msg = (
                "splits names the empty group. A role belongs to a named "
                "group; the empty group is the absence of one."
            )
            raise ValueError(msg)
        return value

    @field_validator("links")
    @classmethod
    def _link_ids_are_unique(
        cls, value: tuple[DatasetLink, ...]
    ) -> tuple[DatasetLink, ...]:
        """Two links may not share an id: removal and provenance both name one."""
        seen: set[str] = set()
        for link in value:
            if link.id in seen:
                msg = f"two links share the id {link.id!r}"
                raise ValueError(msg)
            seen.add(link.id)
        return value

    def is_continuous_group(self, group: str) -> bool:
        """Whether *group* names one recording divided into sequences.

        Every other group is a namespace, in which each entry is a recording of
        its own. :mod:`mosaic.core.recording` names an entry's recording from
        this declaration.

        A continuous group asserts two things nothing else records. Its
        sequences are ordered in time and adjacent, so a feature may read across
        a sequence boundary (``overlap_frames``); and its ``frame`` column is one
        axis spanning the whole group rather than restarting per sequence. Each
        sequence still resolves to its own media, which starts at the sequence's
        ``first_frame`` on that axis.

        The assertion is the caller's; mosaic verifies it against the recorded
        frame ranges before acting on it, and refuses where the two disagree.
        Declaration and measurement are both required and neither substitutes
        for the other: no measurement can establish that two sequences are
        divisions of one recording rather than two recordings that happen to be
        numbered consecutively, and no declaration can be trusted about an axis
        that is there to be read.
        """
        return group in self.continuous_groups

    @property
    def managed_by(self) -> JsonValue:
        """Return the value of the top-level ``managed_by`` key, ``None`` when absent."""
        return self.preserved.get(MANAGED_BY_KEY)

    @property
    def is_managed(self) -> bool:
        """Return whether a service manages the dataset: ``managed_by`` is non-empty."""
        return bool(self.managed_by)

    def tag(self, name: str) -> DatasetTag | None:
        """The tag called *name*, matched case-insensitively, or ``None``."""
        folded = name.casefold()
        for candidate in self.tags:
            if candidate.name.casefold() == folded:
                return candidate
        return None

    def ordered_tags(self) -> tuple[DatasetTag, ...]:
        """The tags by ``display_order``, ties broken on name.

        The order they are written in and the order a reader should show them.
        """
        return tuple(sorted(self.tags, key=lambda tag: (tag.display_order, tag.name)))


# ---------------------------------------------------------------- read and write


def resolve_manifest_path(path: Path) -> Path:
    """The manifest file at or named by *path*.

    A directory is probed for :data:`MANIFEST_FILENAMES` in order, so a caller
    may hand over a dataset directory instead of the file inside it.

    Raises:
        FileNotFoundError: If *path* is a directory holding none of them, or
            names a file that does not exist.
    """
    if path.is_dir():
        for candidate in MANIFEST_FILENAMES:
            probe = path / candidate
            if probe.exists():
                return probe
        msg = f"No manifest found in directory: {path}"
        raise FileNotFoundError(msg)
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def parse_manifest(path: Path) -> dict[str, JsonValue]:
    """Parse the manifest file at *path* into a mapping, unvalidated and unmigrated.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If the file is not JSON or YAML, is not a mapping, or holds a
            key or a value that JSON cannot represent.
        yaml.YAMLError: If a YAML file does not parse.
    """
    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix == ".json":
        parsed: object = json.loads(text)
    elif suffix in (".yaml", ".yml"):
        parsed = yaml.safe_load(text)
    else:
        # Unknown suffix: try YAML, which also parses JSON, then JSON for the
        # case where a stray tab or duplicate key makes YAML refuse it.
        try:
            parsed = yaml.safe_load(text)
        except yaml.YAMLError:
            parsed = json.loads(text)
    if parsed is None:
        return {}
    try:
        return JSON_OBJECT.validate_python(parsed)
    except ValidationError as exc:
        if not _is_mapping(parsed):
            msg = f"manifest {path} is a {type(parsed).__name__}, not a mapping"
            raise ValueError(msg) from exc
        # The failures of a recursive union name every member of it at every
        # level, so the document is searched for what JSON cannot hold.
        reasons = "; ".join(_outside_json(parsed, (), set())) or located(exc)
        msg = f"manifest {path}: {reasons}"
        raise ValueError(msg) from exc


def _is_mapping(value: object) -> TypeGuard[dict[object, object]]:
    return isinstance(value, dict)


def _is_container(
    value: object,
) -> TypeGuard[dict[object, object] | list[object] | tuple[object, ...]]:
    return isinstance(value, (dict, list, tuple))


def _outside_json(
    value: object, location: tuple[str, ...], above: set[int]
) -> Iterator[str]:
    """Each key and value within *value* that JSON cannot represent, with its place.

    Args:
        value: A value of a parsed document.
        location: The keys and positions that lead to it.
        above: The ids of the containers that hold it, so a YAML alias to one of
            them is followed once.
    """
    place = f"{'.'.join(location)}: " if location else ""
    if value is None or isinstance(value, (str, int, float)):
        return
    if not _is_container(value):
        yield f"{place}a {type(value).__name__} is not a JSON value; quote it"
        return
    if id(value) in above:
        return
    above.add(id(value))
    if _is_mapping(value):
        for key, item in value.items():
            if not isinstance(key, str):
                yield f"{place}the key {key!r} is not a string; quote it"
            yield from _outside_json(item, (*location, str(key)), above)
    else:
        for index, item in enumerate(value):
            yield from _outside_json(item, (*location, str(index)), above)
    above.discard(id(value))


def is_mosaic_manifest(data: Mapping[str, JsonValue]) -> bool:
    """Return whether parsed *data* holds a key of :data:`MANIFEST_MARKER_KEYS`."""
    return not MANIFEST_MARKER_KEYS.isdisjoint(data)


_LIBRARIES_KEY: Final = "libraries"
"""The key that held links below :data:`LINKS_MANIFEST_VERSION`."""


def migrate_to_current(
    data: dict[str, JsonValue], *, source: str = ""
) -> DatasetManifest:
    """Read *data* as a manifest of whatever version it declares, at the current one.

    Migration is in memory and additive. A retired key is not modeled, so it
    lands in ``preserved`` and is written back out; an absent root is backfilled;
    a version absent entirely reads as 1, because that is what every manifest
    written before versioning existed is. Below version 6, ``libraries`` is read
    as ``links`` that each provide models, the one kind that key served;
    at 6 and above it is an unmodeled key like any other.

    Args:
        data: The parsed manifest mapping.
        source: The file it came from, for the version error's message.

    Returns:
        A manifest at its version, or at :data:`UNDIVIDED_MANIFEST_VERSION` when
        it is older, with ``migrated_from`` set when the file on disk was older.

    Raises:
        ManifestVersionError: If *data* declares a version newer than this code.
        ValueError: If *data* is below version 8 and a source's
            ``group_path_pattern`` has several capture groups, which version 8
            reads as a joined group name.
    """
    declared_raw = data.get("manifest_version", 1)
    declared = declared_raw if isinstance(declared_raw, int) else 1
    _refuse_newer_version(declared, source)

    if declared < LINKS_MANIFEST_VERSION and _LIBRARIES_KEY in data:
        data = _libraries_as_links(data)
    manifest = DatasetManifest.model_validate({**data, "manifest_version": declared})
    if declared < SEVERAL_FOLDER_GROUP_MANIFEST_VERSION:
        _refuse_unnamed_extra_captures(manifest, declared)
    manifest.roots = backfill_roots(manifest.roots)
    manifest.manifest_version = max(declared, UNDIVIDED_MANIFEST_VERSION)
    current = manifest.manifest_version
    manifest.migrated_from = declared if declared != current else None
    return manifest


def _refuse_newer_version(declared: int, source: str) -> None:
    """Refuse a manifest of a version newer than this code.

    Raises:
        ManifestVersionError: If *declared* is above :data:`MANIFEST_VERSION`.
    """
    if declared <= MANIFEST_VERSION:
        return
    where = f" ({source})" if source else ""
    msg = (
        f"manifest{where} declares version {declared}, but this mosaic "
        f"writes version {MANIFEST_VERSION}. Reading it under the older "
        "rules could drop fields it holds; upgrade mosaic instead."
    )
    raise ManifestVersionError(msg)


def declared_manifest_version(path: Path) -> int | None:
    """Return the version that the manifest file at *path* declares.

    The file is read as it stands, without migration or validation.

    Args:
        path: The manifest file.

    Returns:
        The declared version, or ``None`` when no file is there, the file does
        not parse as a mapping, or it declares no whole number.

    Raises:
        ManifestVersionError: If the file is newer than this code.
        OSError: If a file is there and cannot be read.
    """
    try:
        data = parse_manifest(path)
    except (FileNotFoundError, ValueError, yaml.YAMLError):
        return None
    declared = data.get("manifest_version")
    if not isinstance(declared, int):
        return None
    _refuse_newer_version(declared, str(path))
    return declared


def _refuse_unnamed_extra_captures(manifest: DatasetManifest, declared: int) -> None:
    """Refuse a manifest below version 8 whose group pattern has several captures.

    Below version 8 only the first capture named the group. From 8 on every
    capture does, so reading such a pattern as it stands would rename each group
    and strand the tables converted under the old names.

    Raises:
        ValueError: If a tracks or labels source declares a ``group_path_pattern``
            with more than one capture group.
    """
    for source in _several_capture_group_sources(manifest):
        msg = (
            f"source {source.id!r} declares group_path_pattern "
            f"{source.group_path_pattern!r} with several capture groups at "
            f"manifest version {declared}. Before version 8 only the first "
            "capture named the group; now every capture does, joined by '_', "
            "which would rename the groups already indexed. Make the extra "
            "groups non-capturing, (?:...), to keep the names, or set "
            "manifest_version: 8 to take the joined names."
        )
        raise ValueError(msg)


def _libraries_as_links(data: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """*data* with its ``libraries`` renamed to ``links`` that provide models."""
    renamed = {key: value for key, value in data.items() if key != _LIBRARIES_KEY}
    libraries = data[_LIBRARIES_KEY]
    if isinstance(libraries, list):
        renamed["links"] = [
            {**entry, "provides": ["models"]} if isinstance(entry, dict) else entry
            for entry in libraries
        ]
    else:
        renamed["links"] = libraries
    return renamed


def read_manifest(path: Path) -> DatasetManifest:
    """Read the manifest at *path*, migrated to the current version in memory.

    **Reading never writes.** A version-1 file stays a version-1 file on disk
    until something saves it, so a read-only mount works and looking at a legacy
    dataset does not rewrite it.

    Args:
        path: The manifest file, or the dataset directory holding it.

    Returns:
        The manifest, migrated as :func:`migrate_to_current` migrates it.

    Raises:
        FileNotFoundError: If no manifest is there.
        ManifestVersionError: If the file is newer than this code.
        ValueError: If the file is not a mapping, or violates the schema.
    """
    resolved = resolve_manifest_path(path)
    return migrate_to_current(parse_manifest(resolved), source=str(resolved))


def manifest_header(version: int = UNDIVIDED_MANIFEST_VERSION) -> str:
    """The comment block written above a manifest of format *version*.

    Regenerated on each write rather than preserved, because a YAML dump cannot
    carry comments through. That is also why the block says so: durable prose
    belongs in ``notes``, which does survive.
    """
    return f"""\
# ============================================================================
# mosaic dataset manifest (v{version})
#
# roots    Named directories, ALWAYS inside this dataset. Absent keys are
#          backfilled on load; a declared one is never repointed.
# sources  Declared scan recipes. A source may point OUTSIDE the dataset on
#          purpose; its files are indexed by absolute abs_path into an index
#          that stays inside. `mosaic scan` rescans exactly this set, and a
#          source directory is never created. Give `files:` to claim an
#          explicit selection rather than everything a glob matches. A labels
#          source with `series:` claims revisions of a versioned label series
#          (an editor's saved states) instead of uploaded label files. A
#          media source with `division:` divides each imgstore recording it
#          finds into sequences of whole chunks, `frames` long. A media source
#          with `entry_pattern:` names each video's entry from its path below the
#          source, and `camera_sets:` lists the serials of cameras that record
#          together. `clock:` says how the frames of the cameras are timed.
# notes    Free text that travels with the dataset.
# tags     Typed dataset attributes: the same type / type_constraints / value
#          shape as the sequence and individual tags in mosaic-api. These
#          describe the DATASET; per-sequence tags live in mosaic-api.
# continuous_groups
#          Groups whose sequences are time divisions of ONE recording, not
#          independent trials. Their `frame` column is one axis spanning the
#          group, and each sequence's media starts at the sequence's first
#          frame on that axis. This is what `overlap_frames` reads across;
#          mosaic verifies it against the recorded frame ranges and refuses
#          where the two disagree.
# splits   The role of each named group in a held-out protocol: `train`,
#          `test` or `sealed`. Written by an operator (`mosaic splits set`);
#          the agent tools never write it. A group not listed has no role.
# links    Other datasets whose derived data this one may read: trained
#          models by run id, and the kinds named in `provides`. A link may
#          point OUTSIDE the dataset, like a source; nothing is ever written
#          through it. `uuid` is the linked dataset's own, so a dataset that
#          moved is told apart from a different dataset at the old path.
# meta     Structured per-subsystem metadata, written by converters.
#
# Comments are NOT preserved across a save: this header is regenerated and
# anything else typed here is lost. Durable prose belongs in `notes`.
# Unknown top-level KEYS are preserved verbatim.
# ============================================================================
"""


def _source_payload(source: AnyScanSource) -> dict[str, JsonValue]:
    """One source as it is written, with the knobs its mode does not use dropped.

    ``kind`` is never written: which list a source is in already says it, and a
    second copy is a fact that can disagree with the first. The discovery knobs
    are dropped in file mode because the model refuses a source that declares
    both -- writing them would produce a file this code could not read back.
    """
    payload: dict[str, JsonValue] = {"id": source.id, "path": source.path}
    series = source.series if isinstance(source, LabelsScanSource) else None
    if series is not None:
        # The whole recipe of a series source: where, which files, which series.
        # The per-sequence knobs are refused on it, so writing their defaults
        # would produce a file this code could not read back.
        if source.mode == "files":
            payload["files"] = list(source.files)
        else:
            payload["recursive"] = source.recursive
        payload["series"] = series
        if source.added_at:
            payload["added_at"] = source.added_at
        return payload
    if source.mode == "files":
        payload["files"] = list(source.files)
    else:
        payload["recursive"] = source.recursive
        if isinstance(source, MediaScanSource):
            payload["extensions"] = list(source.extensions)
        else:
            payload["patterns"] = list(source.patterns)
            if source.exclude_patterns:
                payload["exclude_patterns"] = list(source.exclude_patterns)
    if isinstance(source, MediaScanSource):
        payload["layout"] = source.layout
        payload["match_mode"] = source.match_mode
        if source.division is not None:
            payload["division"] = _division_payload(source.division)
        if source.entry_pattern is not None:
            payload["entry_pattern"] = source.entry_pattern
        if source.camera_sets:
            payload["camera_sets"] = [list(serials) for serials in source.camera_sets]
        if source.clock is not None:
            payload["clock"] = _clock_payload(source.clock)
    else:
        payload["src_format"] = source.src_format
        if source.multi_sequences_per_file:
            payload["multi_sequences_per_file"] = True
        if source.group_from is not None:
            payload["group_from"] = source.group_from
        if source.group_pattern is not None:
            payload["group_pattern"] = source.group_pattern
        if source.group_path_pattern is not None:
            payload["group_path_pattern"] = source.group_path_pattern
        if source.sequence_path_pattern is not None:
            payload["sequence_path_pattern"] = source.sequence_path_pattern
        payload["md5"] = source.md5
    if source.added_at:
        payload["added_at"] = source.added_at
    return payload


def _division_payload(division: MediaDivision) -> dict[str, JsonValue]:
    payload: dict[str, JsonValue] = {
        "frames": division.frames,
        "identity": division.identity,
    }
    if division.name is not None:
        payload["name"] = division.name
    return payload


def _clock_payload(clock: MediaClock) -> dict[str, JsonValue]:
    """One declaration as written: what it sets, each map sorted by camera."""
    payload: dict[str, JsonValue] = {"kind": clock.kind}
    if clock.offset_s is not None:
        payload["offset_s"] = dict(sorted(clock.offset_s.items()))
    if clock.frame_number_offset is not None:
        payload["frame_number_offset"] = dict(sorted(clock.frame_number_offset.items()))
    if clock.reader is not None:
        payload["reader"] = clock.reader
    if clock.clock_id is not None:
        payload["clock_id"] = clock.clock_id
    return payload


def _tag_payload(tag: DatasetTag) -> dict[str, JsonValue]:
    payload: dict[str, JsonValue] = {"name": tag.name, "type": tag.type}
    if tag.type_constraints:
        payload["type_constraints"] = dict(tag.type_constraints)
    # Written for every type but ``label``, which is presence-only. Testing the
    # type rather than the value keeps a legitimate False, 0 or "" from being
    # mistaken for "no value".
    if tag.type != "label":
        payload["value"] = tag.value
    if tag.description is not None:
        payload["description"] = tag.description
    if tag.display_order:
        payload["display_order"] = tag.display_order
    return payload


def _link_payload(link: DatasetLink) -> dict[str, JsonValue]:
    """One link as written, its ``provides`` in :data:`LINKED_KINDS` order."""
    payload: dict[str, JsonValue] = {"id": link.id, "path": link.path}
    if link.uuid:
        payload["uuid"] = link.uuid
    if link.added_at:
        payload["added_at"] = link.added_at
    payload["provides"] = [kind for kind in LINKED_KINDS if kind in link.provides]
    return payload


def _several_capture_group_sources(manifest: DatasetManifest) -> list[RawScanSource]:
    """The tracks and labels sources whose group path pattern has several captures."""
    return [
        source
        for kind in ("tracks", "labels")
        for source in manifest.sources.of_kind(kind)
        if isinstance(source, RawScanSource)
        and source.group_path_pattern is not None
        and re.compile(source.group_path_pattern).groups > 1
    ]


def written_manifest_version(manifest: DatasetManifest) -> int:
    """Return the version that *manifest* is written at.

    It is :data:`CLOCK_MANIFEST_VERSION` when a media source declares a
    ``clock``, ahead of all others,
    :data:`CAMERA_SOURCES_MANIFEST_VERSION` when a media source declares an
    ``entry_pattern`` or ``camera_sets``,
    :data:`SEVERAL_FOLDER_GROUP_MANIFEST_VERSION` when a tracks or labels
    source declares a ``group_path_pattern`` with more than one capture group,
    :data:`SEQUENCE_PATH_MANIFEST_VERSION` when a tracks or labels source
    declares a ``sequence_path_pattern``, ahead of the rest,
    :data:`LINKS_MANIFEST_VERSION` when the manifest declares a link,
    :data:`GROUP_PATH_MANIFEST_VERSION` when a tracks or labels source declares a
    ``group_path_pattern``, :data:`DIVISION_MANIFEST_VERSION` when a media source
    declares a division, and otherwise the manifest's own version:
    :data:`UNDIVIDED_MANIFEST_VERSION`, or the newer version it was read at or
    raised to. A write of division rows raises it (``Dataset.write_media_index``),
    and so does ``Dataset.declare_source_tracks``.
    """
    divides = any(
        isinstance(source, MediaScanSource) and source.division is not None
        for source in manifest.sources.of_kind("media")
    )
    names_cameras = any(
        isinstance(source, MediaScanSource)
        and (source.entry_pattern is not None or bool(source.camera_sets))
        for source in manifest.sources.of_kind("media")
    )
    declares_clock = any(
        isinstance(source, MediaScanSource) and source.clock is not None
        for source in manifest.sources.of_kind("media")
    )
    path_grouped = any(
        isinstance(source, RawScanSource) and source.group_path_pattern is not None
        for kind in ("tracks", "labels")
        for source in manifest.sources.of_kind(kind)
    )
    several_folder_grouped = bool(_several_capture_group_sources(manifest))
    path_sequenced = any(
        isinstance(source, RawScanSource) and source.sequence_path_pattern is not None
        for kind in ("tracks", "labels")
        for source in manifest.sources.of_kind(kind)
    )
    needed = (
        CLOCK_MANIFEST_VERSION
        if declares_clock
        else CAMERA_SOURCES_MANIFEST_VERSION
        if names_cameras
        else SEVERAL_FOLDER_GROUP_MANIFEST_VERSION
        if several_folder_grouped
        else SEQUENCE_PATH_MANIFEST_VERSION
        if path_sequenced
        else LINKS_MANIFEST_VERSION
        if manifest.links
        else GROUP_PATH_MANIFEST_VERSION
        if path_grouped
        else DIVISION_MANIFEST_VERSION
        if divides
        else manifest.manifest_version
    )
    return max(needed, manifest.manifest_version)


def manifest_payload(manifest: DatasetManifest) -> dict[str, JsonValue]:
    """The manifest as the mapping that gets serialized.

    Empty optional sections are omitted rather than written as placeholders, so
    a fresh dataset's manifest is short and the header is what teaches the
    format. Preserved keys come last, after everything this version models, so
    the modeled shape stays the first thing a reader sees.
    """
    payload: dict[str, JsonValue] = {
        "manifest_version": written_manifest_version(manifest),
        "name": manifest.name,
        "version": manifest.version,
    }
    if manifest.uuid:
        payload["uuid"] = manifest.uuid
    if manifest.created_at:
        payload["created_at"] = manifest.created_at
    payload["roots"] = dict(manifest.roots)

    declared: dict[str, JsonValue] = {}
    for kind in ("media", "tracks", "labels"):
        of_kind = manifest.sources.of_kind(kind)
        if of_kind:
            declared[kind] = [_source_payload(source) for source in of_kind]
    if declared:
        payload["sources"] = declared
    if manifest.notes:
        payload["notes"] = manifest.notes
    if manifest.tags:
        payload["tags"] = [_tag_payload(tag) for tag in manifest.ordered_tags()]
    if manifest.continuous_groups:
        payload["continuous_groups"] = list(manifest.continuous_groups)
    if manifest.splits:
        payload["splits"] = dict(sorted(manifest.splits.items()))
    if manifest.links:
        payload["links"] = [_link_payload(link) for link in manifest.links]
    if manifest.meta:
        payload["meta"] = dict(manifest.meta)

    for key, value in manifest.preserved.items():
        if key not in payload:
            payload[key] = value
    return payload


class _ManifestDumper(yaml.SafeDumper):
    """A dumper for a file people read: block strings and indented lists.

    Subclassed rather than registered on ``SafeDumper`` so neither the
    representer nor the indentation leaks into every other ``yaml.safe_dump`` in
    the process -- the index writers dump YAML too and want the default.
    """

    def increase_indent(self, flow: bool = False, indentless: bool = False) -> None:
        # PyYAML puts a sequence flush against the key that owns it. Correct
        # YAML, but a manifest is read by hand and a nested list of sources is
        # far easier to follow indented under its kind.
        _ = indentless
        super().increase_indent(flow=flow, indentless=False)


def _represent_str(dumper: yaml.SafeDumper, data: str) -> yaml.ScalarNode:
    """Multi-line strings as literal blocks, so ``notes`` reads as prose.

    The node is built rather than routed through ``represent_scalar``, whose only
    extra work is recording the value for anchor reuse -- and a safe dumper never
    aliases a string, so that bookkeeping is a no-op here.
    """
    _ = dumper
    style = "|" if "\n" in data else None
    return yaml.ScalarNode("tag:yaml.org,2002:str", data, style=style)


_ManifestDumper.add_representer(str, _represent_str)


def manifest_text(manifest: DatasetManifest, *, as_json: bool = False) -> str:
    """The exact bytes :func:`write_manifest` would write, as a string."""
    payload = manifest_payload(manifest)
    if as_json:
        return json.dumps(payload, indent=2) + "\n"
    body = yaml.dump(
        payload,
        Dumper=_ManifestDumper,
        sort_keys=False,
        default_flow_style=False,
        allow_unicode=True,
    )
    return manifest_header(written_manifest_version(manifest)) + body


def write_manifest(path: Path, manifest: DatasetManifest) -> None:
    """Write *manifest* to *path*, atomically.

    The serialization is chosen by *path*'s suffix -- ``.json`` writes JSON,
    anything else writes YAML. There is no stored format field to disagree with
    the name of the file it describes.

    Atomic because the manifest is a single file rewritten whole: a reader must
    never see half of one, and an interrupted write must not leave a dataset
    without a manifest at all.
    """
    text = manifest_text(manifest, as_json=path.suffix.lower() == ".json")
    atomic_write(path, lambda tmp: tmp.write_text(text, encoding="utf-8"))


def new_manifest(
    name: str,
    *,
    version: str = "0.1.0",
    roots: Mapping[str, str] | None = None,
    notes: str = "",
    tags: Sequence[DatasetTag] = (),
    sources: ScanSources | None = None,
) -> DatasetManifest:
    """A fresh manifest, with its identity minted.

    ``uuid`` and ``created_at`` are set here and never rewritten afterwards, so
    they identify the dataset rather than its most recent edit.

    Args:
        name: What the dataset is called.
        version: The dataset's own version string.
        roots: Root declarations. Defaults to :data:`default_roots`.
        notes: Free text for the dataset.
        tags: Typed attributes describing the dataset.
        sources: Declared scan recipes.

    Returns:
        The manifest. Nothing is written; see :func:`write_manifest`.
    """
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    return DatasetManifest(
        name=name,
        version=version,
        uuid=str(uuid_module.uuid4()),
        created_at=now,
        roots=dict(roots) if roots is not None else dict(default_roots),
        sources=sources if sources is not None else ScanSources(),
        notes=notes,
        tags=tuple(tags),
    )


def now_stamp() -> str:
    """An ISO-8601 UTC timestamp, for a source's ``added_at``."""
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
