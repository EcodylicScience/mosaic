"""The runner's batches end, keep every frame, and contain images of one shape each.

``_decoded_batches`` hands decoded batches from a producer thread to the loop that
runs the model, through a two-slot queue. Its tests cover the moments at which the
two threads have to agree: the end of the video, an error of the read, and a loop
that stops before either.

``ImageListReader`` reads the images of ``predict-images``. Ultralytics stacks a
batch into one array. Each batch therefore contains images of one shape. The
batches follow from the images in whatever order the request lists them.
"""

from __future__ import annotations

import queue
import threading
import time
import traceback
from collections.abc import Callable, Sequence
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Final

import cv2
import numpy as np
import pytest

from mosaic.tracking.external.runner.ultralytics_protocol import ImageSource

from tests.helpers import image_mark, write_marked_images

pytestmark = pytest.mark.tracker


class _Reader:
    """A frame reader that yields *n_batches* batches and then runs dry."""

    def __init__(self, n_batches: int, batch_size: int) -> None:
        self._remaining = n_batches
        self._batch_size = batch_size

    def read_batch(self, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
        del batch_size
        if self._remaining <= 0:
            return np.empty(0, dtype=np.int64), np.empty((0, 2, 2), dtype=np.uint8)
        self._remaining -= 1
        indices = np.arange(self._batch_size, dtype=np.int64)
        return indices, np.zeros((self._batch_size, 2, 2), dtype=np.uint8)


def test_a_consumer_slower_than_the_producer_still_reaches_the_end(
    runner_module: ModuleType,
) -> None:
    """The end-of-stream sentinel is delivered however long a batch takes.

    The producer fills a two-slot queue and then finishes. If it offers the
    sentinel once, with a timeout, a consumer that has not freed a slot within
    that window never receives it and blocks on a ``get`` that never arrives --
    the whole process asleep, no output, nothing to kill it but a supervisor.

    Whether that happens is decided by how long one batch takes against the
    producer's timer, so it never happens on a fast GPU and always happens on a
    busy machine or on CPU. This test buys that certainty back: every batch here
    takes longer than the producer's window, so the old behaviour cannot pass.
    """
    reader = _Reader(n_batches=4, batch_size=2)
    seen = 0
    with runner_module._decoded_batches(reader, 2, True) as batches:
        for _indices, _frames in batches:
            seen += 1
            # Longer than the 0.5s the producer is willing to wait for a slot.
            time.sleep(0.7)
    assert seen == 4, "the loop ended early or never ended at all"


def test_every_decoded_batch_reaches_the_consumer(runner_module: ModuleType) -> None:
    """Nothing is dropped on the way through the queue, prefetching or not."""
    for prefetch in (False, True):
        reader = _Reader(n_batches=5, batch_size=3)
        with runner_module._decoded_batches(reader, 3, prefetch) as batches:
            frames = sum(len(indices) for indices, _ in batches)
        assert frames == 15, f"prefetch={prefetch} lost frames"


# --- an error of the read ----------------------------------------------------


_TIME_LIMIT: Final = 30.0
"""Seconds within which a loop over the batches has ended, or hangs."""


class _ReadFailure(Exception):
    """What a reader of a damaged video raises."""


class _Cancel(BaseException):
    """A cancel of the consumer, which is no ``Exception``."""


class _FailingReader:
    """Yield *n_batches* batches of one frame, then raise *error*.

    With *fail_after*, the failing read first waits for that event, and then long
    enough for a consumer that set it to have left its loop.
    """

    def __init__(
        self,
        n_batches: int,
        error: BaseException,
        *,
        fail_after: threading.Event | None = None,
    ) -> None:
        self._n_batches = n_batches
        self._error = error
        self._fail_after = fail_after
        self._read = 0
        self.thread: threading.Thread | None = None

    def read_batch(self, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
        del batch_size
        self.thread = threading.current_thread()
        if self._read < self._n_batches:
            self._read += 1
            indices = np.array([self._read - 1], dtype=np.int64)
            return indices, np.zeros((1, 2, 2), dtype=np.uint8)
        if self._fail_after is not None:
            assert self._fail_after.wait(_TIME_LIMIT)
            time.sleep(0.2)
        raise self._error


def _within_the_time_limit(body: Callable[[], None]) -> None:
    """Run *body* in a thread, fail if it hangs, and raise what it raised."""
    raised: list[BaseException] = []

    def run() -> None:
        try:
            body()
        except BaseException as error:
            raised.append(error)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(_TIME_LIMIT)
    assert not thread.is_alive(), "the loop over the batches hangs"
    if raised:
        raise raised[0]


@pytest.mark.parametrize("prefetch", [False, True])
@pytest.mark.parametrize(
    ("n_batches", "pause"),
    [(0, 0.0), (1, 0.0), (5, 0.0), (5, 0.7)],
    ids=["first-read", "second-read", "later-read", "queue-full"],
)
def test_a_read_error_reaches_the_consumer_after_the_batches_before_it(
    runner_module: ModuleType, prefetch: bool, n_batches: int, pause: float
) -> None:
    """The reader's own exception, with the frames of the read in its traceback."""
    error = _ReadFailure("the video ends early")
    reader = _FailingReader(n_batches, error)
    seen: list[int] = []

    def consume() -> None:
        with runner_module._decoded_batches(reader, 2, prefetch) as batches:
            for indices, _frames in batches:
                seen.extend(int(index) for index in indices)
                time.sleep(pause)

    with pytest.raises(_ReadFailure) as failure:
        _within_the_time_limit(consume)

    assert failure.value is error
    assert seen == list(range(n_batches))
    names = [frame.name for frame in traceback.extract_tb(error.__traceback__)]
    assert "read_batch" in names


def test_a_read_that_fails_outside_exception_reaches_the_consumer(
    runner_module: ModuleType,
) -> None:
    """An error that is no ``Exception`` ends neither the video nor the wait."""
    reader = _FailingReader(1, _Cancel("out of the read"))

    def consume() -> None:
        with runner_module._decoded_batches(reader, 2, True) as batches:
            for _batch in batches:
                pass

    with pytest.raises(_Cancel, match="out of the read"):
        _within_the_time_limit(consume)


def test_a_consumer_that_leaves_early_does_not_see_a_later_read_error(
    runner_module: ModuleType,
) -> None:
    reader = _FailingReader(2, _ReadFailure("past the frames that were asked for"))

    def consume() -> None:
        with runner_module._decoded_batches(reader, 2, True) as batches:
            for _batch in batches:
                # Long enough for the producer to meet the error.
                time.sleep(0.2)
                break

    _within_the_time_limit(consume)

    assert reader.thread is not None
    assert not reader.thread.is_alive()


@pytest.mark.parametrize("own", [RuntimeError, _Cancel], ids=["raise", "cancel"])
def test_the_consumers_exception_is_not_replaced_by_a_read_error(
    runner_module: ModuleType, own: type[BaseException]
) -> None:
    reader = _FailingReader(1, _ReadFailure("the video ends early"))

    def consume() -> None:
        with runner_module._decoded_batches(reader, 2, True) as batches:
            for _batch in batches:
                time.sleep(0.2)
                raise own("the consumer's own")

    with pytest.raises(own, match="the consumer's own"):
        _within_the_time_limit(consume)

    assert reader.thread is not None
    assert not reader.thread.is_alive()


def test_a_read_error_that_arrives_after_the_stop_is_dropped(
    runner_module: ModuleType,
) -> None:
    leaving = threading.Event()
    reader = _FailingReader(1, _ReadFailure("late"), fail_after=leaving)

    def consume() -> None:
        with runner_module._decoded_batches(reader, 2, True) as batches:
            for _batch in batches:
                leaving.set()
                raise RuntimeError("the consumer's own")

    with pytest.raises(RuntimeError, match="the consumer's own"):
        _within_the_time_limit(consume)

    assert reader.thread is not None
    assert not reader.thread.is_alive()


class _UndrainedQueue(queue.Queue[object]):
    """A queue that stays full: the stop frees no slot."""

    def get_nowait(self) -> object:
        raise queue.Empty


def test_the_producer_ends_at_the_stop_with_an_error_and_a_full_queue(
    runner_module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The offer of the error gives up once the run stops, as that of a batch does."""
    stand_in = SimpleNamespace(
        Queue=_UndrainedQueue, Full=queue.Full, Empty=queue.Empty
    )
    monkeypatch.setattr(runner_module, "queue", stand_in)
    reader = _FailingReader(2, _ReadFailure("nobody waits for it"))

    def consume() -> None:
        with runner_module._decoded_batches(reader, 2, True):
            # Long enough for the producer to fill the queue and meet the error.
            time.sleep(0.2)

    _within_the_time_limit(consume)

    assert reader.thread is not None
    assert not reader.thread.is_alive()


# --- a list of images --------------------------------------------------------


_SHAPES: Final = ((8, 12), (6, 10), (8, 12), (6, 10), (6, 10), (8, 12), (4, 14))
"""The ``(height, width)`` of the image at each position: three shapes, interleaved."""


def _read_all(
    runner_module: ModuleType, images: Sequence[ImageSource], batch_size: int
) -> list[tuple[list[int], np.ndarray]]:
    """Return the positions and the frames of every batch that the reader returns."""
    batches: list[tuple[list[int], np.ndarray]] = []
    with runner_module.ImageListReader(images) as reader:
        while True:
            indices, frames = reader.read_batch(batch_size)
            if len(indices) == 0:
                return batches
            batches.append(([int(index) for index in indices], frames))


@pytest.mark.parametrize(
    ("batch_size", "expected"),
    [
        (1, [[6], [1], [3], [4], [0], [2], [5]]),
        (2, [[6], [1, 3], [4], [0, 2], [5]]),
        (10, [[6], [1, 3, 4], [0, 2, 5]]),
    ],
)
def test_images_are_batched_by_shape_then_position(
    runner_module: ModuleType,
    tmp_path: Path,
    batch_size: int,
    expected: list[list[int]],
) -> None:
    """Each batch contains images of one shape, by ascending shape, then position.

    A batch ends where its shape ends, short of the batch size when it has to. Each
    image is read in BGR order, the channel order of the video reader.
    """
    images = write_marked_images(tmp_path, _SHAPES)

    batches = _read_all(runner_module, images, batch_size)

    assert len(runner_module.ImageListReader(images)) == len(_SHAPES)
    assert [positions for positions, _ in batches] == expected
    for positions, frames in batches:
        assert frames.dtype == np.uint8
        assert frames.shape == (len(positions), *_SHAPES[positions[0]], 3)
        for position, frame in zip(positions, frames, strict=True):
            assert frame.shape[:2] == _SHAPES[position]
            assert (frame == image_mark(position)).all()


def test_two_readers_of_the_same_images_give_the_same_batches(
    runner_module: ModuleType, tmp_path: Path
) -> None:
    """The batches follow from the images, whatever order the request lists them in."""
    images = write_marked_images(tmp_path, _SHAPES)

    runs = [
        _read_all(runner_module, listed, batch_size=2)
        for listed in (images, images, images[::-1])
    ]

    first = runs[0]
    for run in runs[1:]:
        assert [positions for positions, _ in run] == [
            positions for positions, _ in first
        ]
        assert [frames.tobytes() for _, frames in run] == [
            frames.tobytes() for _, frames in first
        ]


def test_two_images_at_one_position_are_refused(
    runner_module: ModuleType, tmp_path: Path
) -> None:
    """A position numbers the rows of one image."""
    first, second = write_marked_images(tmp_path, [(4, 4), (4, 4)])

    with pytest.raises(runner_module.RunnerError, match=r"positions \[0\]"):
        _ = runner_module.ImageListReader(
            [first, ImageSource(position=0, path=second.path)]
        )


def test_an_image_that_is_not_a_png_is_refused(
    runner_module: ModuleType, tmp_path: Path
) -> None:
    """The reader reads the shape of an image from its PNG header."""
    path = tmp_path / "frame.jpg"
    assert cv2.imwrite(str(path), np.zeros((4, 4, 3), np.uint8))

    with pytest.raises(runner_module.RunnerError, match="is not a PNG"):
        _ = runner_module.ImageListReader([ImageSource(position=0, path=str(path))])


def test_an_image_that_cannot_be_opened_is_refused(
    runner_module: ModuleType, tmp_path: Path
) -> None:
    """The refusal names the path that the request gave."""
    path = tmp_path / "absent.png"

    with pytest.raises(runner_module.RunnerError, match="absent.png could not be"):
        _ = runner_module.ImageListReader([ImageSource(position=0, path=str(path))])


def test_a_png_that_does_not_decode_is_refused(
    runner_module: ModuleType, tmp_path: Path
) -> None:
    """A PNG with a header and without its pixels is refused.

    The file contains only the signature and the header chunk of a PNG.
    """
    (image,) = write_marked_images(tmp_path, [(4, 4)])
    path = Path(image.path)
    _ = path.write_bytes(path.read_bytes()[:33])

    with runner_module.ImageListReader([image]) as reader:
        with pytest.raises(runner_module.RunnerError, match="could not be decoded"):
            _ = reader.read_batch(1)
