"""The camera that a run reads of each entry of a media scope.

``Dataset.resolve_media_scope`` yields one entry per ``(group, sequence, camera)``,
while a tracker, an ``infer-*`` op and the ``tracks/`` layer they publish into
address an entry by ``(group, sequence)``. One rule says which camera of an entry
a run reads, and :func:`camera_read` and :func:`cameras_read` are its only
implementation. The module is in ``core`` because ``core`` may not import
``tracking``, and every consumer that must agree with a tracker about the camera
it reads calls it.

A step that places the coordinates of a table on video, such as a crop or an
overlay, takes no camera of its own. It reads the camera that the coordinates came
from, which :func:`camera_of_coordinates` decides.

With ``camera`` unset a run reads an entry's only camera, whatever its value, and
refuses an entry of several with :class:`CameraRequired`. With ``camera`` set it
reads that camera, and refuses an entry that lacks it with :class:`CameraAbsent`
when the run's scope names the entry. An unscoped run covers the entries that hold
the camera and skips the rest. A run chooses the camera from every camera that the
index lists and then routes that one (:func:`route_cameras_read`), so another camera
whose media cannot be routed neither blocks nor fails it.

Two entries of the media index can share an entry key, and their outputs one path,
as ``(a, b__c)`` and ``(a__b, c)`` do, or a nameless entry whose file is ``b.mp4``
and the entry ``b``. The entry that sorts first by ``(group, sequence)`` owns the
key (:func:`entry_key_owners`), and a consumer that writes by key loses the other
(:func:`shared_key_error`). ``Dataset.resolve_media_scope`` applies the rule to
every entry the index names, before the run's scope and before routing. Ownership
therefore depends on neither, nor on ``camera``: otherwise two runs could write one
path from two entries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from mosaic_media import MediaProbeError

from mosaic.core.helpers import is_nameless_entry, make_entry_key
from mosaic.core.pipeline.arena_index import media_cameras
from mosaic.core.pipeline.refusal import Refusal
from mosaic.core.pipeline.run_commands import (
    MANIFEST_PLACEHOLDER,
    camera_run_clause,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from mosaic.core.dataset import Dataset, MediaScope, ResolvedScopeEntry, ScopeCamera
    from mosaic.core.entry import Entry
    from mosaic.core.pipeline.refusal import RefusalReason

__all__ = [
    "CameraAbsent",
    "CameraRequired",
    "CameraUnknown",
    "CamerasRead",
    "CamerasRouted",
    "NamesCamera",
    "ResolvedEntryMedia",
    "camera_of_coordinates",
    "camera_read",
    "cameras_read",
    "entry_key_owners",
    "indexed_cameras",
    "multi_camera_entries",
    "resolve_entry_media",
    "route_cameras_read",
    "shared_key_error",
    "unheld_camera_clause",
    "unknown_camera_remedy",
    "unlisted_entry_error",
]

type ResolvedEntryMedia = list[ResolvedScopeEntry] | FileNotFoundError | MediaProbeError
"""An entry's cameras, or the error that explains why it has none."""


class _CameraRefused(Refusal):
    """An entry whose camera a run cannot read, naming the entry and its cameras.

    Attributes:
        group: The entry's group.
        sequence: The entry's sequence.
        cameras: The entry's cameras, sorted.
        camera: The camera that the entry lacks, ``""`` when the refusal is not of an
            absent camera.
    """

    def __init__(
        self,
        message: str,
        *,
        reason: RefusalReason,
        group: str,
        sequence: str,
        cameras: Iterable[str],
        camera: str,
    ) -> None:
        self.group: str = group
        self.sequence: str = sequence
        self.cameras: list[str] = sorted(cameras)
        self.camera: str = camera
        super().__init__(
            message,
            reason=reason,
            detail={
                "group": group,
                "sequence": sequence,
                "cameras": list(self.cameras),
                "camera": camera,
            },
        )


def unknown_camera_remedy(producer: str = "", camera: str = "") -> str:
    """Return what gives tracks of unknown camera a camera, for each message of one.

    Args:
        producer: The producer of the tracks, or ``""`` when it is not known.
        camera: The camera to track, or ``""`` when the message is not of one.
    """
    return (
        f"Run `mosaic reconcile -m {MANIFEST_PLACEHOLDER} --apply`, or track the entry "
        f"again with the camera set ({camera_run_clause(producer, camera)})"
    )


class CameraRequired(_CameraRefused):
    """An entry of several cameras read by a run that names none."""

    def __init__(self, group: str, sequence: str, cameras: Iterable[str]) -> None:
        names = sorted(cameras)
        super().__init__(
            f"{make_entry_key(group, sequence)} has {len(names)} cameras "
            f"({_listed(names)}), so the camera parameter must name one "
            f"({camera_run_clause()}). A recipe plans this step once per camera as "
            f"`<step>@<camera>`, and a direct run sets `camera`. mosaic prerequisites takes it in --params too",
            reason="camera_required",
            group=group,
            sequence=sequence,
            cameras=names,
            camera="",
        )


class CameraAbsent(_CameraRefused):
    """An entry that lacks the camera that a run names."""

    def __init__(
        self, group: str, sequence: str, cameras: Iterable[str], camera: str
    ) -> None:
        names = sorted(cameras)
        super().__init__(
            f"{make_entry_key(group, sequence)} has no camera {camera!r}; "
            f"its cameras are {_listed(names)}",
            reason="camera_absent",
            group=group,
            sequence=sequence,
            cameras=names,
            camera=camera,
        )


class CameraUnknown(_CameraRefused):
    """An entry of several cameras whose coordinates have no one known camera.

    The coordinates come from several cameras when *mixed* names them, and
    otherwise from an unrecorded one.
    """

    def __init__(
        self,
        group: str,
        sequence: str,
        cameras: Iterable[str],
        *,
        reader: str,
        mixed: Sequence[str] = (),
    ) -> None:
        names = sorted(cameras)
        head = (
            f"{make_entry_key(group, sequence)} has {len(names)} cameras "
            f"({_listed(names)}), and "
        )
        if mixed:
            rest = (
                f"the inputs that {reader} reads come from more than one of them "
                f"({_listed(mixed)}). Read inputs of one camera"
            )
        else:
            rest = (
                f"no camera is known for the coordinates that {reader} reads: a "
                "tracks row or a run behind them records none, and no variant "
                f"record names one. {unknown_camera_remedy()} and "
                "read those tracks"
            )
        super().__init__(
            head + rest,
            reason="camera_unknown",
            group=group,
            sequence=sequence,
            cameras=names,
            camera="",
        )


class NamesCamera(Protocol):
    """One camera of a media scope, routed or not."""

    @property
    def group(self) -> str:
        """The entry's group."""
        ...

    @property
    def sequence(self) -> str:
        """The sequence that the media scope reports."""
        ...

    @property
    def camera(self) -> str:
        """The camera, ``""`` for single-camera media."""
        ...


@dataclass(frozen=True)
class CamerasRead[C: NamesCamera]:
    """What :func:`cameras_read` decided for each entry key of a scope.

    Each key is one ``make_entry_key(group, sequence)``, in the order its first
    camera appears in the scope.

    Attributes:
        read: The camera read of each key that has one.
        refused: The refusal of each key that has none.
        skipped: The keys that an unscoped run leaves out because they lack the
            camera it names.
    """

    read: dict[str, C]
    refused: dict[str, CameraRequired | CameraAbsent]
    skipped: tuple[str, ...]


@dataclass(frozen=True)
class CamerasRouted:
    """What :func:`route_cameras_read` decided, with the camera read routed.

    Each key is as in :class:`CamerasRead`.

    Attributes:
        read: The routed camera read of each key that has one.
        unrouted: The error of each key whose camera read cannot be routed.
        refused: The refusal of each key that has no camera to read.
        named: The camera that names each key of the three: the camera read, and
            of a refused key its first.
        skipped: As :attr:`CamerasRead.skipped`.
    """

    read: dict[str, ResolvedScopeEntry]
    unrouted: dict[str, MediaProbeError]
    refused: dict[str, CameraRequired | CameraAbsent]
    named: dict[str, ScopeCamera]
    skipped: tuple[str, ...]


def entry_key_owners(named: Iterable[tuple[Entry, str]]) -> dict[str, Entry]:
    """Return the entry that owns each entry key, the one that sorts first.

    Entries are sorted by ``(group, sequence)``, whatever order the index lists
    them in.

    Args:
        named: Each indexed ``(group, sequence)`` with a key that it writes by,
            for every entry that the media index names.
    """
    owners: dict[str, Entry] = {}
    for entry, key in sorted(named):
        _ = owners.setdefault(key, entry)
    return owners


def indexed_cameras(ds: Dataset) -> dict[Entry, tuple[str, ...]]:
    """Return each named entry's cameras, sorted, from one read of the media index.

    The index is the dataset's own, so linked datasets add nothing. A nameless
    entry is left out, since each of its cameras is an entry of its own under its
    file's stem.

    Args:
        ds: The dataset. Never written to.

    Returns:
        The cameras of each entry. Empty without a media index, and for a dataset
        that declares no media root.
    """
    if not ds.has_root(ds.resolve_media_root()):
        return {}
    return {
        entry: tuple(sorted(cameras))
        for entry, cameras in media_cameras(ds).items()
        if not is_nameless_entry(*entry)
    }


def multi_camera_entries(ds: Dataset) -> dict[Entry, set[str]]:
    """Return the cameras of each entry that :func:`indexed_cameras` lists twice or more."""
    return {
        entry: set(cameras)
        for entry, cameras in indexed_cameras(ds).items()
        if len(cameras) > 1
    }


def shared_key_error(entry: Entry, key: str, owner: Entry) -> FileNotFoundError:
    """Return the error that fails *entry*, whose *key* the entry *owner* owns.

    *owner* is the entry that sorts first by ``(group, sequence)``. The remedy
    renames *entry*. After a rename of *owner* instead, the output that
    *owner* wrote under *key* could be read as that of *entry*.
    """
    message = (
        f"{entry!r} shares the output name {key} with {owner!r}, which sorts "
        f"first by group and sequence. Give {entry!r}, not the other entry, "
        "another name: rename the media file or folder that names it, then index "
        "the media again. For a declared media source, that is `mosaic scan`, "
        "after updating its file list if it has one."
    )
    return FileNotFoundError(message)


def camera_read[C: NamesCamera](
    cameras: Sequence[C], camera: str
) -> C | CameraRequired | CameraAbsent:
    """Return the camera that a run reads of one entry, or the refusal that says why.

    With *camera* unset the entry's only camera is read, whatever its value. With
    *camera* set that camera is read.

    Args:
        cameras: The entry's cameras, one entry key's worth, not empty.
        camera: The ``camera`` parameter of the run, ``""`` when unset.

    Returns:
        The camera to read. :class:`CameraRequired` when *camera* is unset and the
        entry holds several, and :class:`CameraAbsent` when *camera* is set and the
        entry lacks it.
    """
    first = cameras[0]
    names = [item.camera for item in cameras]
    if not camera:
        if len(cameras) == 1:
            return first
        return CameraRequired(first.group, first.sequence, names)
    for item in cameras:
        if item.camera == camera:
            return item
    return CameraAbsent(first.group, first.sequence, names, camera)


def camera_of_coordinates(
    ds: Dataset,
    group: str,
    sequence: str,
    *,
    coordinates: str,
    asked: str | None,
    reader: str,
    mixed: Sequence[str] = (),
) -> str | None:
    """Return the camera whose video a step places an entry's coordinates on.

    Coordinates are pixels of the camera that they were tracked on, so a known
    camera is the one read. Without one, an entry of one camera is read as *asked*
    says, and an entry of several is refused.

    Args:
        ds: The dataset.
        group: The entry's group.
        sequence: The entry's sequence.
        coordinates: The camera that the coordinates came from, ``""`` when it is
            unknown.
        asked: The camera that the caller names, or ``None``.
        reader: The name of the step, for the message.
        mixed: The cameras that the coordinates come from when they are several,
            for the message.

    Returns:
        The ``camera`` argument of ``Dataset.resolve_media``.

    Raises:
        ValueError: If *asked* names another camera than *coordinates*.
        CameraAbsent: If the media index no longer lists *coordinates*.
        CameraUnknown: If *coordinates* is unknown and the entry has several
            cameras.
        FileNotFoundError: If the media index lists no media for the entry.
    """
    if coordinates and asked is not None and asked != coordinates:
        message = (
            f"{make_entry_key(group, sequence)}: camera={asked!r} differs from "
            f"{coordinates!r}, the camera of the coordinates that {reader} reads. "
            "Leave camera unset, or read tracks of the camera it names"
        )
        raise ValueError(message)
    rows = ds.match_media_rows(group, sequence)
    cameras = {str(camera) for camera in rows["camera"].fillna("")}
    if coordinates:
        if coordinates not in cameras:
            raise CameraAbsent(group, sequence, cameras, coordinates)
        return coordinates
    if len(cameras) > 1:
        raise CameraUnknown(group, sequence, cameras, reader=reader, mixed=mixed)
    return asked


def cameras_read[C: NamesCamera](
    scope: Iterable[C],
    camera: str,
    *,
    scoped: bool,
) -> CamerasRead[C]:
    """Return the camera that a run reads of each entry key of *scope*.

    The cameras group under ``make_entry_key(group, sequence)`` of the resolved
    scope, which labels each camera of a nameless entry by its first file's stem.
    Those cameras stay separate keys, each read as an entry of one camera.

    Args:
        scope: The cameras of a media scope, routed or not.
        camera: The ``camera`` parameter of the run, ``""`` when unset.
        scoped: Whether the run's scope names its entries. An unscoped run with
            *camera* set skips an entry that lacks the camera, and a scoped run
            refuses it with :class:`CameraAbsent`.

    Returns:
        The camera read, the refusal, or the skip of each entry key.
    """
    read: dict[str, C] = {}
    refused: dict[str, CameraRequired | CameraAbsent] = {}
    skipped: list[str] = []
    for entry, cameras in _cameras_by_entry(scope).items():
        key = make_entry_key(*entry)
        decision = camera_read(cameras, camera)
        if isinstance(decision, CameraAbsent) and not scoped:
            skipped.append(key)
        elif isinstance(decision, (CameraRequired, CameraAbsent)):
            refused[key] = decision
        else:
            read[key] = decision
    return CamerasRead(read=read, refused=refused, skipped=tuple(skipped))


def route_cameras_read(
    scope: MediaScope, camera: str, *, scoped: bool
) -> CamerasRouted:
    """Choose the camera that a run reads of each entry key, then route that one.

    The choice is made from every camera that the index lists, so a camera that
    cannot be routed changes neither which camera is read nor which entries are
    refused, and fails only the run that reads it.

    Args:
        scope: What ``Dataset.media_scope`` returned.
        camera: The ``camera`` parameter of the run, ``""`` when unset.
        scoped: Whether the run's scope names its entries.
    """
    decided = cameras_read(scope.cameras, camera, scoped=scoped)
    named = dict(decided.read)
    for item in scope.cameras:
        key = make_entry_key(item.group, item.sequence)
        if key in decided.refused:
            _ = named.setdefault(key, item)
    read: dict[str, ResolvedScopeEntry] = {}
    unrouted: dict[str, MediaProbeError] = {}
    for key, chosen in decided.read.items():
        try:
            read[key] = scope.route(chosen)
        except MediaProbeError as exc:
            unrouted[key] = exc
    return CamerasRouted(read, unrouted, decided.refused, named, decided.skipped)


def unlisted_entry_error(entry: Entry) -> FileNotFoundError:
    """Return the error of *entry*, for which the media index lists no media."""
    message = f"{make_entry_key(*entry)}: the media index does not list it"
    return FileNotFoundError(message)


def unheld_camera_clause(
    scope: Iterable[NamesCamera], camera: str, decided: CamerasRouted
) -> str:
    """Return what a run that skips every entry for lack of *camera* says of it.

    Args:
        scope: What *decided* was read from, every entry of an unscoped run.
        camera: The ``camera`` parameter of the run.
        decided: What :func:`route_cameras_read` decided.

    Returns:
        A clause that follows "No media entries match the given scope" and names
        *camera* and the cameras of *scope*, or ``""`` when the run reads an entry
        or skips none.
    """
    if decided.read or decided.unrouted or not decided.skipped:
        return ""
    names = _listed(sorted({media.camera for media in scope}))
    return f": no entry holds camera {camera!r}, and the indexed cameras are {names}"


def resolve_entry_media(
    ds: Dataset,
    entries: Sequence[Entry] | None,
    *,
    shared: dict[Entry, FileNotFoundError] | None = None,
) -> dict[Entry, ResolvedEntryMedia]:
    """Return each entry's cameras, or the error that explains why it has none.

    One read of the media index resolves the entries. An entry whose media needs
    a transcode that has not run fails alone.

    Args:
        ds: The dataset.
        entries: The entries, each keyed in the result in the order given.
            Without a media index each fails with the one error that the read
            raised. An entry with neither group nor sequence resolves under its
            first file's stem, a name that the scope's read cannot key back to
            the entry. Each such entry is read separately.
            ``None`` resolves every indexed entry, as an unscoped run reads them,
            and keys each by the label that ``Dataset.resolve_media_scope`` gives
            it, in sorted order. An entry that fails to resolve is keyed as
            indexed, which differs from its label only for a nameless entry.
            Without a media index the result is empty.
        shared: As ``Dataset.resolve_media_scope`` takes it. An entry recorded
            there is not in the result.

    Returns:
        Per entry, its cameras in ``(group, sequence, camera)`` order, or the
        ``FileNotFoundError`` or ``MediaProbeError`` that resolving it raised.
    """
    failed: dict[Entry, MediaProbeError] = {}
    if entries is None:
        try:
            scope = ds.resolve_media_scope(None, errors=failed, shared=shared)
        except FileNotFoundError:
            return {}
        everything = {**_cameras_by_entry(scope), **failed}
        return {entry: everything[entry] for entry in sorted(everything)}
    nameless = [entry for entry in entries if is_nameless_entry(*entry)]
    named = [entry for entry in entries if not is_nameless_entry(*entry)]
    try:
        scope = ds.resolve_media_scope(named, errors=failed, shared=shared)
        cameras = _cameras_by_entry(scope)
        for entry in nameless:
            alone = ds.resolve_media_scope([entry], errors=failed, shared=shared)
            if alone:
                cameras[entry] = alone
    except FileNotFoundError as exc:
        return {entry: exc for entry in entries}
    resolved: dict[Entry, ResolvedEntryMedia] = {}
    for entry in entries:
        if shared and entry in shared:
            continue
        if entry in cameras:
            resolved[entry] = cameras[entry]
        elif entry in failed:
            resolved[entry] = failed[entry]
        else:
            resolved[entry] = unlisted_entry_error(entry)
    return resolved


def _cameras_by_entry[C: NamesCamera](
    scope: Iterable[C],
) -> dict[Entry, list[C]]:
    """Group a scope's cameras under their ``(group, sequence)`` label."""
    cameras: dict[Entry, list[C]] = {}
    for media in scope:
        cameras.setdefault((media.group, media.sequence), []).append(media)
    return cameras


def _listed(cameras: Iterable[str]) -> str:
    """Return *cameras* as one comma-separated phrase, naming an unnamed camera."""
    return ", ".join(name or "<unnamed>" for name in cameras)
