"""The camera that a run reads of each entry of a media scope.

``Dataset.resolve_media_scope`` yields one entry per ``(group, sequence, camera)``,
while a tracker, an ``infer-*`` op and the ``tracks/`` layer they publish into
address an entry by ``(group, sequence)``. One rule says which camera of an entry
a run reads, and :func:`camera_read` and :func:`cameras_read` are its only
implementation. The module is in ``core`` because ``core`` may not import
``tracking``, and every consumer that must agree with a tracker about the camera
it reads calls it.

With ``camera`` unset a run reads an entry's only camera, whatever its value, and
refuses an entry of several with :class:`CameraRequired`. With ``camera`` set it
reads that camera, and refuses an entry that lacks it with :class:`CameraAbsent`
when the run's scope names the entry. An unscoped run covers the entries that hold
the camera and skips the rest.

Two entries of the media index can share an entry key, and their outputs one path,
as ``(a, b__c)`` and ``(a__b, c)`` do, or a nameless entry whose file is ``b.mp4``
and the entry ``b``. The entry that the index orders first owns the key
(:func:`entry_key_owners`), and a consumer that writes by key loses the other
(:func:`shared_key_error`). ``Dataset.resolve_media_scope`` applies the rule to
every entry the index names, before the run's scope and before routing. Ownership
therefore depends on neither, nor on ``camera``: otherwise two runs could write one
path from two entries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mosaic.core.helpers import is_nameless_entry, make_entry_key
from mosaic.core.pipeline.refusal import Refusal

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from mosaic_media import MediaProbeError

    from mosaic.core.dataset import Dataset, ResolvedScopeEntry
    from mosaic.core.entry import Entry
    from mosaic.core.pipeline.refusal import RefusalReason

__all__ = [
    "CameraAbsent",
    "CameraRequired",
    "CamerasRead",
    "ResolvedEntryMedia",
    "camera_read",
    "cameras_read",
    "entry_key_owners",
    "resolve_entry_media",
    "shared_key_error",
    "unheld_camera_clause",
]

type ResolvedEntryMedia = list[ResolvedScopeEntry] | FileNotFoundError | MediaProbeError
"""An entry's cameras, or the error that explains why it has none."""


class _CameraRefused(Refusal):
    """An entry whose camera a run cannot read, naming the entry and its cameras.

    Attributes:
        group: The entry's group.
        sequence: The entry's sequence.
        cameras: The entry's cameras, sorted.
        camera: The camera the run asked for, ``""`` when it asked for none.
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


class CameraRequired(_CameraRefused):
    """An entry of several cameras read by a run that names none."""

    def __init__(self, group: str, sequence: str, cameras: Iterable[str]) -> None:
        names = sorted(cameras)
        super().__init__(
            f"{make_entry_key(group, sequence)} has {len(names)} cameras "
            f"({_listed(names)}), so the camera parameter must name one "
            '(--set camera=NAME to mosaic track, or "camera": "NAME" in --params '
            "to mosaic run and mosaic prerequisites)",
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


@dataclass(frozen=True)
class CamerasRead:
    """What :func:`cameras_read` decided for each entry key of a scope.

    Each key is one ``make_entry_key(group, sequence)``, in the order its first
    camera appears in the scope.

    Attributes:
        read: The camera read of each key that has one.
        refused: The refusal of each key that has none.
        skipped: The keys that an unscoped run leaves out because they lack the
            camera it names.
    """

    read: dict[str, ResolvedScopeEntry]
    refused: dict[str, CameraRequired | CameraAbsent]
    skipped: tuple[str, ...]


def entry_key_owners(named: Iterable[tuple[Entry, str]]) -> dict[str, Entry]:
    """Return the entry that owns each entry key, the one that the index orders first.

    Args:
        named: Each indexed ``(group, sequence)`` with a key that it writes by,
            for every entry that the media index names.
    """
    owners: dict[str, Entry] = {}
    for entry, key in sorted(named):
        _ = owners.setdefault(key, entry)
    return owners


def shared_key_error(entry: Entry, key: str, owner: Entry) -> FileNotFoundError:
    """Return the error that fails *entry*, whose *key* the entry *owner* owns.

    The remedy renames *entry*. After a rename of *owner* instead, the output that
    *owner* wrote under *key* could be read as that of *entry*.
    """
    message = (
        f"{entry!r} shares the output name {key} with {owner!r}, which is indexed "
        f"first. Give {entry!r}, not the other entry, another name: rename the "
        "media file or folder that names it, then index the media again. For a "
        "declared media source, that is `mosaic scan`, after updating its file "
        "list if it has one."
    )
    return FileNotFoundError(message)


def camera_read(
    cameras: Sequence[ResolvedScopeEntry], camera: str
) -> ResolvedScopeEntry | CameraRequired | CameraAbsent:
    """Return the camera that a run reads of one entry, or the refusal that says why.

    With *camera* unset the entry's only camera is read, whatever its value. With
    *camera* set that camera is read.

    Args:
        cameras: The entry's resolved cameras, one entry key's worth, not empty.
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


def cameras_read(
    scope: Iterable[ResolvedScopeEntry],
    camera: str,
    *,
    scoped: bool,
) -> CamerasRead:
    """Return the camera that a run reads of each entry key of *scope*.

    The cameras group under ``make_entry_key(group, sequence)`` of the resolved
    scope, which labels each camera of a nameless entry by its first file's stem.
    Those cameras stay separate keys, each read as an entry of one camera.

    Args:
        scope: What ``Dataset.resolve_media_scope`` returned.
        camera: The ``camera`` parameter of the run, ``""`` when unset.
        scoped: Whether the run's scope names its entries. An unscoped run with
            *camera* set skips an entry that lacks the camera, and a scoped run
            refuses it with :class:`CameraAbsent`.

    Returns:
        The camera read, the refusal, or the skip of each entry key.
    """
    read: dict[str, ResolvedScopeEntry] = {}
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


def unheld_camera_clause(
    scope: Iterable[ResolvedScopeEntry], camera: str, decided: CamerasRead
) -> str:
    """Return what a run that skips every entry for lack of *camera* says of it.

    Args:
        scope: What *decided* was read from, every entry of an unscoped run.
        camera: The ``camera`` parameter of the run.
        decided: What :func:`cameras_read` decided.

    Returns:
        A clause that follows "No media entries match the given scope" and names
        *camera* and the cameras of *scope*, or ``""`` when the run reads an entry
        or skips none.
    """
    if decided.read or not decided.skipped:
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
            message = f"{make_entry_key(*entry)}: the media index does not list it"
            resolved[entry] = FileNotFoundError(message)
    return resolved


def _cameras_by_entry(
    scope: Iterable[ResolvedScopeEntry],
) -> dict[Entry, list[ResolvedScopeEntry]]:
    """Group a resolved scope's cameras under their ``(group, sequence)`` label."""
    cameras: dict[Entry, list[ResolvedScopeEntry]] = {}
    for media in scope:
        cameras.setdefault((media.group, media.sequence), []).append(media)
    return cameras


def _listed(cameras: Iterable[str]) -> str:
    """Return *cameras* as one comma-separated phrase, naming an unnamed camera."""
    return ", ".join(name or "<unnamed>" for name in cameras)
