"""The rules of :func:`place_cameras`, over a sample of small entries.

An entry has up to two stores of serial ``A``, up to two of serial ``B`` and up to one
plain video. A first write builds the index, and a second one is placed over it, with
outputs of at most one part. Every index is one that a writer leaves.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import pytest

from mosaic.core.media.camera_sets import (
    CameraHold,
    EntryMedia,
    PlacedCameras,
    place_cameras,
)

SERIALS = {"a1": "A", "a2": "A", "b1": "B", "b2": "B", "video": ""}
"""The serial of each file, ``""`` for the plain video."""

STATED = (None, "", "top", "side")
"""What a scope states here.

The serial of another store is left out. A video may share that camera, and a store
that states it can lose it again to the store that has the serial.
"""

FRAMES = CameraHold(tracks=False, others=True)
TRACKS = CameraHold(tracks=True, others=False)
NOTHING = CameraHold(tracks=False, others=False)

CASES = 20_000
"""How many entries are drawn."""

type Cameras = Mapping[str, str]
"""The camera of each indexed file."""

type Scopes = Mapping[str, str | None]
"""What the scope of each written file states."""


@dataclass(frozen=True, slots=True)
class Outputs:
    """The outputs of one camera of the entry."""

    camera: str = ""
    hold: CameraHold = NOTHING

    def of(self, old: str, new: str) -> CameraHold:
        """The outputs that a change of the camera *old* would strand."""
        del new
        return self.hold if old == self.camera else NOTHING


@dataclass(frozen=True, slots=True)
class Result:
    """What a write gives, by file."""

    cameras: dict[str, str]
    held: dict[str, str]
    stopped: dict[str, str]
    left_out: dict[str, tuple[str, str]]
    given: frozenset[str]
    shared: dict[str, str]

    @property
    def refused(self) -> bool:
        """Whether ``write_media_index`` refuses the write."""
        return bool(self.stopped or self.left_out)


@dataclass(frozen=True, slots=True)
class Case:
    """One write over an index.

    Attributes:
        synced: Whether the stores have a sync uuid.
        index: The camera of each file before the write.
        scopes: The write.
        outputs: The outputs at the time of the write.
        later: The outputs when the write is repeated.
    """

    synced: bool
    index: Cameras
    scopes: Scopes
    outputs: Outputs
    later: Outputs

    def write(self) -> Result:
        """Place the write."""
        return written(self.index, self.scopes, self.outputs, synced=self.synced)


def media_of(name: str, index: Cameras, scopes: Scopes, *, synced: bool) -> EntryMedia:
    """A file of the entry, as a write of media scopes gives it to the function."""
    serial, before = SERIALS[name], index.get(name)
    if name not in scopes:
        return EntryMedia(serial, before, indexed=before)
    stated = scopes[name]
    if not serial:
        return EntryMedia(serial, stated or "", indexed=before)
    return EntryMedia(
        serial,
        None if synced else before,
        indexed=before,
        grouped=synced,
        explicit=stated,
    )


def written(
    index: Cameras,
    scopes: Scopes,
    outputs: Outputs,
    *,
    synced: bool,
    order: Sequence[str] = tuple(SERIALS),
) -> Result:
    """Place a write of *scopes* over *index*, with the rows in *order*."""
    names = [name for name in order if name in index or name in scopes]
    placed: PlacedCameras = place_cameras(
        [media_of(name, index, scopes, synced=synced) for name in names], outputs.of
    )
    return Result(
        cameras=dict(zip(names, placed.cameras, strict=True)),
        held={names[row]: camera for row, camera in placed.held.items()},
        stopped={names[row]: camera for row, camera in placed.stopped.items()},
        left_out={names[row]: change for row, change in placed.left_out.items()},
        given=frozenset(names[row] for row in placed.given),
        shared={names[row]: camera for row, camera in placed.shared.items()},
    )


def drawn(rng: random.Random) -> Case:
    """Draw one case. The index is what a first write without outputs leaves."""

    def scopes(least: int) -> dict[str, str | None]:
        names = rng.sample(tuple(SERIALS), rng.randint(least, len(SERIALS)))
        return {name: rng.choice(STATED) for name in names}

    synced = rng.random() < 0.5
    index = written({}, scopes(0), Outputs(), synced=synced).cameras
    second = scopes(1)
    before = after = Outputs()
    if index and rng.random() < 0.6:
        camera = index[rng.choice(tuple(index))]
        before = after = Outputs(camera, rng.choice((FRAMES, TRACKS)))
    else:
        done = written(index, second, before, synced=synced)
        camera = done.cameras[rng.choice(tuple(done.cameras))]
        after = Outputs(camera, rng.choice((NOTHING, FRAMES, TRACKS)))
    return Case(synced, index, second, before, after)


@pytest.fixture(scope="module")
def cases() -> list[Case]:
    """The same sample in every run."""
    rng = random.Random(5)
    return [drawn(rng) for _ in range(CASES)]


def of_serial(serial: str, cameras: Cameras) -> dict[str, str]:
    """The files of one serial with their cameras."""
    return {name: cameras[name] for name in cameras if SERIALS[name] == serial}


def split_serials(case: Case, result: Result) -> Iterator[str]:
    """The serials with one camera before and in the write, and two after it.

    A serial that has two cameras already, in the index or by the scopes of the write,
    may keep them, and outputs may hold a part at the camera that it has.
    """
    for serial in ("A", "B"):
        stated = {
            camera
            for name, camera in case.scopes.items()
            if SERIALS[name] == serial and camera is not None
        }
        indexed = set(of_serial(serial, case.index).values())
        ends = of_serial(serial, result.cameras)
        if len(stated) > 1 or len(indexed) > 1 or ends.keys() & result.held.keys():
            continue
        if len(set(ends.values())) > 1:
            yield serial


def shared_cameras(result: Result) -> Iterator[str]:
    """The cameras that media of two serials, or of one and of none, end under."""
    for camera in sorted(set(result.cameras.values())):
        names = [name for name, has in result.cameras.items() if has == camera]
        if len({SERIALS[name] for name in names}) > 1 and not (
            result.held.keys() & set(names)
        ):
            yield camera


def moved_parts(case: Case, result: Result) -> Iterator[str]:
    """The stores that lose the camera that their outputs name.

    Tracks of ``""`` name no camera. A scope can change the camera of a plain video.
    """
    camera, hold = case.outputs.camera, case.outputs.hold
    if hold.others or (hold.tracks and camera):
        for name, before in case.index.items():
            if SERIALS[name] and before == camera != result.cameras[name]:
                yield name


def restates(case: Case) -> bool:
    """Whether the write states the indexed camera of each of its files."""
    return all(
        name in case.index and case.index[name] == stated
        for name, stated in case.scopes.items()
    )


def assert_none(found: Sequence[object]) -> None:
    """Fail with how many cases break a rule, and the first of them."""
    assert not found, f"{len(found)} cases, first: {found[:3]}"


def test_the_sample_reaches_every_outcome(cases: list[Case]) -> None:
    reached: Counter[str] = Counter()
    for case in cases:
        result = case.write()
        reached["held"] += bool(result.held) and not result.refused
        reached["stopped"] += bool(result.stopped)
        reached["left out"] += bool(result.left_out)
        reached["shared"] += bool(result.shared)
        reached["restated"] += restates(case)

    assert min(reached[name] for name in reached) >= 50, reached


def test_one_serial_stays_one_camera(cases: list[Case]) -> None:
    """Unless the write or the index has two for it, or outputs hold a part."""
    assert_none(
        [
            (case, result)
            for case in cases
            for result in (case.write(),)
            if any(split_serials(case, result))
        ]
    )


def test_two_serials_do_not_share_a_camera(cases: list[Case]) -> None:
    """Nor does a store with a plain video, unless outputs hold one of them."""
    assert_none(
        [
            (case, result)
            for case in cases
            for result in (case.write(),)
            if not result.left_out and any(shared_cameras(result))
        ]
    )


def test_a_part_with_outputs_of_its_camera_keeps_it(cases: list[Case]) -> None:
    assert_none(
        [
            (case, result)
            for case in cases
            for result in (case.write(),)
            if any(moved_parts(case, result))
        ]
    )


def test_a_write_of_the_indexed_cameras_changes_nothing(cases: list[Case]) -> None:
    assert_none(
        [
            (case, result)
            for case in cases
            if restates(case)
            for result in (case.write(),)
            if result.refused or result.cameras != case.index
        ]
    )


def test_a_repeated_write_changes_nothing(cases: list[Case]) -> None:
    """Also with outputs that were made after the first one."""
    found: list[object] = []
    for case in cases:
        first = case.write()
        if first.refused:
            continue
        again = written(first.cameras, case.scopes, case.later, synced=case.synced)
        if again.refused or again.cameras != first.cameras:
            found.append((case, first, again))
    assert_none(found)


def test_the_order_of_the_rows_does_not_matter(cases: list[Case]) -> None:
    rng = random.Random(7)
    found: list[object] = []
    for case in cases:
        order = rng.sample(tuple(SERIALS), len(SERIALS))
        other = written(
            case.index, case.scopes, case.outputs, synced=case.synced, order=order
        )
        if other != case.write():
            found.append((case, order, case.write(), other))
    assert_none(found)


def test_a_further_part_does_not_join_a_camera_that_two_serials_have() -> None:
    """Outputs can hold a store at a camera that is the serial of a later one."""
    placed = place_cameras(
        [
            EntryMedia("A", "B", indexed="B"),
            EntryMedia("A", None),
            EntryMedia("B", "B", indexed="B"),
        ],
        Outputs().of,
    )

    assert placed.cameras == ("B", "A", "B")
