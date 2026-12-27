"""The recording and the camera of an imgstore that names no recording itself.

An imgstore without a sync uuid does not say which other stores were recorded
with it. A declared set says it: the stores of its serials that share a base name
are the cameras of one recording.

:func:`store_entry` chooses the name that an indexed store's entry is derived from,
and :func:`place_cameras` the camera of each media row of one entry. Both read what
they are given and nothing else.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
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
        camera: The camera that the row keeps, or ``None`` to derive it. A plain
            video has the camera that its scope gives.
        indexed: The camera that the index has for the row in this entry, or
            ``None`` for a row that joins the entry.
        grouped: Whether a sync uuid or a declared set says that the store is one
            camera of several.
        holdable: Whether outputs of the indexed camera can stop a change of it.
        division: Whether the row is one division of a store. It keeps its camera
            and does not count as joining.
        explicit: The camera that a scope gives a store, ``""`` for none, or ``None``
            where no scope states one.
    """

    serial: str
    camera: str | None
    indexed: str | None = None
    grouped: bool = False
    holdable: bool = True
    division: bool = False
    explicit: str | None = None

    @property
    def joins(self) -> bool:
        """Whether the row is new in its entry, or has no serial and a new camera."""
        if self.division:
            return False
        if self.indexed is None:
            return True
        camera = self.camera if self.explicit is None else self.explicit
        return not self.serial and camera not in (None, self.indexed)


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
        stopped: The rows of ``held`` whose change is due to an explicit camera, one
            of their own or one that is new to the index.
        given: The rows of a serial that take an explicit camera, their own or that
            of another part of the serial.
        shared: Each store that takes its serial because other media has the camera
            that it would have, with that camera.
    """

    cameras: tuple[str, ...]
    held: dict[int, str]
    left_out: dict[int, tuple[str, str]]
    stopped: dict[int, str]
    given: frozenset[int]
    shared: dict[int, str]


def place_cameras(media: Sequence[EntryMedia], outputs_of: OutputsOf) -> PlacedCameras:
    """Choose the camera of every media row of one entry.

    A row keeps the camera it has. A store whose camera is to be derived takes, in
    this order, the one camera that its serial has in the entry already, its serial
    when a sync uuid, a declared set or other media of the entry sets it beside
    another camera, and ``""``. Stores of one serial are one camera.

    An explicit camera replaces the one that a store has or would derive. The other
    parts of its serial take it too, unless the write gives them one of their own. One
    that the index has already reaches only the parts whose camera is derived or
    changed in this write, so a part with a camera of its own keeps it. A store does
    not share a camera with other media: where media of another serial or of none has
    the camera, the store takes its serial. The other parts of its serial then take
    the serial with it, and when the index has the serial already, that is nothing
    new for them.

    When media joins a store at ``""``, the store takes its serial. Outputs of the
    camera ``""`` can hold it. A frame run, a frame prediction or a media variant
    always does. Tracks do only while no other media of a named camera is in the
    entry, because tracks that name no camera are not read beside a second camera in
    any case. A row that loses its camera in this write was such media in the index,
    so the tracks were not read before it either. Tracks that name a camera always
    hold it. The same outputs hold a store against an explicit camera, which does not
    itself count as a second one. A row that would join a store left at ``""``, or
    at a camera that it should give up, as a clip of the same camera is left out.

    Args:
        media: Every row of the entry as the write leaves it.
        outputs_of: The outputs that a change of camera would strand.

    Returns:
        The camera of each row, and what the outputs held or kept out.
    """
    left_out: dict[int, tuple[str, str]] = {}
    while True:
        # Which cameras would be shared is settled first without the outputs, so
        # that they are asked for the changes that remain and no others.
        shared: dict[int, str] = {}
        for outputs in (_nothing_holds, outputs_of):
            while True:
                placed = _placed(media, left_out, shared, outputs)
                found = _sharing(media, left_out, placed)
                if found.keys() <= shared.keys():
                    break
                shared = found | shared
        # Each camera that a store with a serial is kept at, and the one it would take.
        kept: dict[str, str] = {}
        for index, camera in placed.held.items():
            if media[index].serial:
                at = placed.cameras[index]
                kept[at] = min(camera, kept.get(at, camera))
        for index, item in enumerate(media):
            if item.serial and not item.division and not placed.cameras[index]:
                _ = kept.setdefault("", item.serial)
        joining = {
            index: (placed.cameras[index], kept[placed.cameras[index]])
            for index, item in enumerate(media)
            if index not in left_out
            and item.joins
            and not item.serial
            and placed.cameras[index] in kept
        }
        if not joining:
            return PlacedCameras(
                tuple(placed.cameras),
                placed.held,
                left_out,
                stopped={
                    index: camera
                    for index, camera in placed.held.items()
                    if index in placed.stops
                },
                given=frozenset(placed.asked - shared.keys()),
                shared=shared,
            )
        left_out.update(joining)


def _nothing_holds(_old: str, _new: str) -> CameraHold:
    """The outputs of an entry without any."""
    return CameraHold(tracks=False, others=False)


@dataclass(frozen=True, slots=True)
class _Placed:
    """The cameras of one pass over the rows of an entry.

    Attributes:
        cameras: The camera of each row.
        held: Each row that outputs keep, with the camera that it would take.
        asked: The rows whose camera an explicit one decides.
        stops: The rows of ``asked`` that state the camera, or take one that is new
            to the index. Outputs that hold one stop the write.
    """

    cameras: list[str]
    held: dict[int, str]
    asked: set[int]
    stops: set[int]


def _sharing(
    media: Sequence[EntryMedia], left_out: Iterable[int], placed: _Placed
) -> dict[int, str]:
    """The stores that come to share a camera with other media, with that camera.

    A camera that two rows have in the index already is left to them. Of two stores
    the one that comes to the camera gives way, unless the camera is its serial. A
    further store of a serial does not come to a camera that the index has for the
    serial, unless the other media has it in the index too.

    Where a store that gives way states the camera and has its serial already, the
    other parts of the serial are left to the next pass, in which it states nothing
    new and may leave them their camera.
    """
    out = set(left_out)
    has = {
        (item.serial, item.indexed)
        for index, item in enumerate(media)
        if index not in out
    }
    found: dict[int, str] = {}
    for index, item in enumerate(media):
        camera = placed.held.get(index, placed.cameras[index])
        if not item.serial or item.division or index in out or camera == item.serial:
            continue
        new = (item.serial, camera) not in has
        for other, beside in enumerate(media):
            if (
                other in out
                or beside.serial == item.serial
                or placed.cameras[other] != camera
            ):
                continue
            gives_way = bool(beside.serial) and beside.serial != camera
            shared = beside.indexed == camera
            comes = new or (shared and item.indexed != camera)
            if comes or (not shared and not gives_way):
                found[index] = camera
    settled = {
        item.serial
        for item in (media[index] for index in found)
        if item.explicit is not None and item.indexed == item.serial
    }
    return {
        index: camera
        for index, camera in found.items()
        if media[index].explicit is not None or media[index].serial not in settled
    }


def _placed(
    media: Sequence[EntryMedia],
    left_out: Iterable[int],
    shared: Mapping[int, str],
    outputs_of: OutputsOf,
) -> _Placed:
    """Choose the cameras of the rows of *media* that are not in *left_out*.

    The rows of *shared* take their serial.
    """
    out = set(left_out)
    cameras = [
        (item.camera if item.serial or item.explicit is None else item.explicit) or ""
        for item in media
    ]
    held: dict[int, str] = {}
    asked: set[int] = set()
    stops: set[int] = set()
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
        item = media[index]
        if item.serial or item.division:
            continue
        if item.explicit is not None:
            # A file that the write gives the same camera is a clip of it.
            named = any(
                media[other].serial
                or media[other].indexed
                or cameras[other] not in ("", item.explicit)
                for other in active
                if other != index
            )
            asked.add(index)
            stops.add(index)
            change(index, item.explicit, beside_named=named)
        elif item.camera is None:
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
        derives = any(
            item.camera is None
            and (item.explicit is None or item.explicit != item.indexed)
            for item in (media[index] for index in members)
        )
        # The rule acts on a write that adds media or derives the store again.
        renames = bool(others) and (joined or derives)
        # A store that gives way to other media stands for its serial.
        given = {
            index: serial if index in shared else explicit
            for index in members
            if (explicit := media[index].explicit) is not None
        }
        restated = all(
            media[index].indexed in (camera, media[index].explicit)
            for index, camera in given.items()
        )
        spread = _spread(given.values())
        known = {
            camera
            for index in members
            if (camera := given.get(index, media[index].camera)) is not None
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
            derived = item.camera is None or (renames and not item.camera)
            explicit = item.explicit
            if explicit is None and (derived or not restated):
                explicit = spread
            if explicit is not None:
                asked.add(index)
                if item.explicit is not None or not restated:
                    stops.add(index)
            if index in shared:
                change(index, serial, beside_named=named)
            elif explicit is not None:
                change(index, explicit, beside_named=named)
            elif derived:
                change(index, wanted, beside_named=named)
        # A further part of the recording stays with the part that is held.
        kept = {cameras[index] for index in members if index in held}
        if len(kept) == 1:
            (camera,) = kept
            for index in members:
                item = media[index]
                if (
                    item.indexed is None
                    and not item.camera
                    and not item.division
                    and index not in asked
                ):
                    cameras[index] = camera
    return _Placed(cameras, held, asked, stops)


def _spread(stated: Iterable[str | None]) -> str | None:
    """The camera that the other parts of a serial take, or ``None``.

    Two cameras in *stated* do not say which one the rest has.
    """
    cameras = set(stated)
    return cameras.pop() if len(cameras) == 1 else None
