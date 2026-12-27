"""The recording and the camera of an imgstore that names no recording itself.

An imgstore without a sync uuid does not say which other stores were recorded
with it. A declared set says it: the stores of its serials that share a base name
are the cameras of one recording.

:func:`store_entry` chooses the name that an indexed store's entry is derived from,
and :func:`place_cameras` the camera of each media row of one entry. Both read what
they are given and nothing else.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .store_division import store_base_name

if TYPE_CHECKING:
    from mosaic.core.entry import Entry
    from mosaic.core.manifest import MediaScanSource


def declared_camera_sets(
    sources: Iterable[MediaScanSource],
) -> tuple[frozenset[str], ...]:
    """Return the distinct camera sets that *sources* declare.

    Args:
        sources: The media sources of a dataset.

    Returns:
        Each declared set of serials once, in the order of its first
        declaration.
    """
    return tuple(
        dict.fromkeys(
            frozenset(serials) for source in sources for serials in source.camera_sets
        )
    )


def camera_set_of(
    camera_serial: str, sync_uuid: str, camera_sets: Iterable[frozenset[str]]
) -> frozenset[str]:
    """Return the declared set that groups a store.

    Args:
        camera_serial: The store's camera serial, ``""`` without one.
        sync_uuid: The store's sync uuid, ``""`` without one.
        camera_sets: The declared sets, in which a serial occurs once.

    Returns:
        The set that holds the serial. It is empty for a serial of no set, and
        for a store with a sync uuid, which names the store's recording itself.
    """
    if sync_uuid:
        return frozenset()
    for serials in camera_sets:
        if camera_serial in serials:
            return serials
    return frozenset()


def store_sequence_name(
    dirname: str,
    camera_serial: str,
    sync_uuid: str,
    camera_sets: Iterable[frozenset[str]],
) -> str:
    """Return the name that a store shares with the other cameras of its recording.

    Args:
        dirname: The name of the store's directory.
        camera_serial: The store's camera serial, ``""`` without one.
        sync_uuid: The store's sync uuid, ``""`` without one.
        camera_sets: The declared sets.

    Returns:
        The directory name without its ``.<camera_serial>`` suffix for a store
        with a sync uuid or of a declared set. Any other store is a recording of
        its own and keeps the whole name, so ``rec.A`` and ``rec.B`` stay apart.
    """
    if sync_uuid or camera_set_of(camera_serial, sync_uuid, camera_sets):
        return store_base_name(dirname, camera_serial)
    return dirname


@dataclass(frozen=True, slots=True)
class NamedEntry:
    """A store name and the entry that it gives.

    Attributes:
        name: The name, which is the sequence where no tracks match it.
        group: The entry's group.
        sequence: The entry's sequence.
        group_safe: The group as a path component.
        sequence_safe: The sequence as a path component.
    """

    name: str
    group: str
    sequence: str
    group_safe: str
    sequence_safe: str

    @property
    def entry(self) -> Entry:
        """The ``(group, sequence)`` that the name gives."""
        return (self.group, self.sequence)

    def gave(self, entry: Entry) -> bool:
        """Whether *entry* is the one the name gives, with the tracks or without."""
        return entry in (self.entry, ("", self.name))


@dataclass(frozen=True, slots=True)
class StoreNames:
    """The two names that the entry of a store without a sync uuid can come from.

    Attributes:
        full: The directory name.
        bare: The directory name without the ``.<camera_serial>`` suffix.
        in_set: Whether a declared set holds the store's serial.
    """

    full: NamedEntry
    bare: NamedEntry
    in_set: bool

    @property
    def derived(self) -> NamedEntry:
        """The name of a store that the index does not have yet."""
        return self.bare if self.in_set else self.full


def store_entry(names: StoreNames, committed: Entry | None) -> NamedEntry | None:
    """Return the name that a store's entry is derived from on an ordinary scan.

    A set that is declared or removed after the store was indexed does not move it.

    Args:
        names: The store's two names.
        committed: The entry that a scan gave the store before, or ``None``.

    Returns:
        The name, or ``None`` for a store of a set whose committed entry neither
        name gives, which keeps that entry.
    """
    if committed is None:
        return names.derived
    if names.in_set:
        if names.bare.gave(committed):
            return names.bare
        return names.full if names.full.gave(committed) else None
    if names.bare.gave(committed) and not names.full.gave(committed):
        return names.bare
    return names.full


@dataclass(frozen=True, slots=True)
class EntryMedia:
    """One media row of an entry, as the camera of each row is chosen.

    Attributes:
        serial: The camera serial of a store, ``""`` for a store without one and for
            a plain video.
        camera: The camera that the row keeps, or ``None`` to derive it.
        indexed: The camera that the index has for the row in this entry, or
            ``None`` for a row that joins the entry.
        grouped: Whether a sync uuid or a declared set says that the store is one
            camera of several.
        holdable: Whether outputs of the indexed camera can stop a change of it.
        division: Whether the row is one division of a store. It keeps its camera
            and does not count as joining.
    """

    serial: str
    camera: str | None
    indexed: str | None = None
    grouped: bool = False
    holdable: bool = True
    division: bool = False

    @property
    def joins(self) -> bool:
        """Whether the row is new under its entry, or a plain video under its camera."""
        if self.division:
            return False
        if self.indexed is None:
            return True
        return not self.serial and self.camera not in (None, self.indexed)


@dataclass(frozen=True, slots=True)
class CameraHold:
    """Which outputs name a camera that a store would lose.

    Attributes:
        tracks: A tracks table, a tracker run or an ``infer-*`` run.
        others: A frame run, a frame prediction, a media variant, or an arena layout
            that the new camera does not find.
    """

    tracks: bool
    others: bool


@dataclass(frozen=True, slots=True)
class CameraChange:
    """A change of the camera of an entry's media.

    Attributes:
        group: The entry's group.
        sequence: The entry's sequence.
        old: The camera that the index has.
        new: The camera that the media would have.
    """

    group: str
    sequence: str
    old: str
    new: str


@dataclass(frozen=True, slots=True)
class CameraTracks:
    """One tracks row of a camera.

    Attributes:
        variant: The row's variant, ``""`` for a row that names none.
        producer: The tracker or op that made the table.
        derived: Whether the table was made from another table.
        label: How a finding names the row.
    """

    variant: str
    producer: str
    derived: bool
    label: str


@dataclass(frozen=True, slots=True)
class TrackerRun:
    """One tracker or ``infer-*`` run that has no tracks row.

    Attributes:
        producer: The tracker or op.
        run_id: The run.
    """

    producer: str
    run_id: str


@dataclass(frozen=True, slots=True)
class CameraOutputs:
    """What names one camera of an entry.

    Attributes:
        frames: The frame runs, frame predictions and media variants, by label.
        tracks: The tracks rows.
        runs: The tracker runs, by label.
        unpublished: The tracker runs without a tracks row.
        layout: Whether an arena layout is declared for the camera and the new
            camera finds none.
    """

    frames: tuple[str, ...] = ()
    tracks: tuple[CameraTracks, ...] = ()
    runs: tuple[str, ...] = ()
    unpublished: tuple[TrackerRun, ...] = ()
    layout: bool = False

    @property
    def hold(self) -> CameraHold:
        """Which of them can stop a change of the camera."""
        return CameraHold(
            tracks=bool(self.tracks or self.runs),
            others=bool(self.frames) or self.layout,
        )

    @property
    def track_labels(self) -> tuple[str, ...]:
        """The tracks and the tracker runs, by label."""
        return tuple(dict.fromkeys((*(row.label for row in self.tracks), *self.runs)))


type OutputsOf = Callable[[str, str], CameraHold]
"""What names the first camera, for a change of it to the second."""


@dataclass(frozen=True, slots=True)
class PlacedCameras:
    """The camera of each media row of one entry.

    Attributes:
        cameras: The camera of each row, in the order given.
        held: Each row that outputs keep at its camera, with the camera that it
            would take without them.
        left_out: Each row that cannot join, with the change of camera that outputs
            stopped: the store's camera and the one it would take.
    """

    cameras: tuple[str, ...]
    held: dict[int, str]
    left_out: dict[int, tuple[str, str]]


def place_cameras(media: Sequence[EntryMedia], outputs_of: OutputsOf) -> PlacedCameras:
    """Choose the camera of every media row of one entry.

    A row keeps the camera it has. A store whose camera is to be derived takes, in
    this order, the one camera that its serial has in the entry already, its serial
    when a sync uuid, a declared set or other media of the entry sets it beside
    another camera, and ``""``. Stores of one serial are one camera.

    When media joins a store at ``""``, the store takes its serial. Outputs of the
    camera ``""`` can hold it. A frame run, a frame prediction or a media variant
    always does. Tracks do only while no other media of a named camera is in the
    entry, because tracks that name no camera are not read beside a second camera in
    any case. A row that loses its camera in this write was such media in the index,
    so the tracks were not read before it either. Tracks that name a camera always
    hold it. A row that would join a
    store left at ``""`` as a clip of the same camera is left out.

    Args:
        media: Every row of the entry as the write leaves it.
        outputs_of: The outputs that a change of camera would strand.

    Returns:
        The camera of each row, and what the outputs held or kept out.
    """
    left_out: dict[int, tuple[str, str]] = {}
    while True:
        cameras, held = _placed(media, left_out, outputs_of)
        kept = [
            (item.serial, held.get(index, item.serial))
            for index, item in enumerate(media)
            if item.serial and not item.division and not cameras[index]
        ]
        joining = [
            index
            for index, item in enumerate(media)
            if index not in left_out
            and item.joins
            and not item.serial
            and not cameras[index]
        ]
        if not kept or not joining:
            return PlacedCameras(tuple(cameras), held, left_out)
        left_out.update(dict.fromkeys(joining, ("", kept[0][1])))


def _placed(
    media: Sequence[EntryMedia], left_out: Iterable[int], outputs_of: OutputsOf
) -> tuple[list[str], dict[int, str]]:
    """Choose the cameras of the rows of *media* that are not in *left_out*."""
    out = set(left_out)
    cameras = [item.camera or "" for item in media]
    held: dict[int, str] = {}
    active = [index for index in range(len(media)) if index not in out]

    def change(index: int, camera: str, *, beside_named: bool) -> None:
        """Give a row *camera*, unless outputs of its indexed camera hold it."""
        item = media[index]
        cameras[index] = camera
        if item.indexed is None or item.indexed == camera or not item.holdable:
            return
        found = outputs_of(item.indexed, camera)
        # Tracks of no named camera are not read beside a second camera anyway.
        if found.others or (found.tracks and not (beside_named and not item.indexed)):
            cameras[index] = item.indexed
            held[index] = camera

    for index in active:
        if not media[index].serial and media[index].camera is None:
            change(index, "", beside_named=False)
    joined = any(media[index].joins for index in active)
    for serial in dict.fromkeys(media[index].serial for index in active):
        if not serial:
            continue
        members = [index for index in active if media[index].serial == serial]
        others = [index for index in active if media[index].serial != serial]
        named = any(
            media[index].serial or cameras[index] or media[index].indexed
            for index in others
        )
        derives = any(media[index].camera is None for index in members)
        # The rule acts on a write that adds media or derives the store again.
        renames = bool(others) and (joined or derives)
        known = {
            camera for index in members if (camera := media[index].camera) is not None
        }
        settled = known - {""} if renames else known
        if len(settled) == 1:
            (wanted,) = settled
        elif settled or others or any(media[index].grouped for index in members):
            wanted = serial
        else:
            wanted = ""
        for index in members:
            item = media[index]
            if item.division:
                continue
            if item.camera is None or (renames and not item.camera):
                change(index, wanted, beside_named=named)
        # A further part of the recording stays with the part that is held.
        kept = {cameras[index] for index in members if index in held}
        if len(kept) == 1:
            (camera,) = kept
            for index in members:
                item = media[index]
                if item.indexed is None and not item.camera and not item.division:
                    cameras[index] = camera
    return cameras, held
