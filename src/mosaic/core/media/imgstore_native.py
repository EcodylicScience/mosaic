"""Native reader for the imgstore on-disk format (Motif / Loopbio).

An imgstore is a *directory* holding a ``metadata.yaml`` descriptor (under a
top-level ``__store`` key) plus zero-padded chunk files. Two on-disk layouts
exist:

* ``DirectoryImgStore`` writes one image file per frame into a per-chunk
  directory (``000000/000000.npy`` for the raw ``npy`` format, or
  ``000000/000000.png`` and friends for cv2 image formats), plus a per-chunk
  ``index.npz`` mapping within-chunk position to ``frame_number`` /
  ``frame_time``.
* ``VideoImgStore`` writes one video file per chunk (``000000.avi`` /
  ``.mkv`` / ``.mp4``) plus a sibling ``000000.npz`` index.

:class:`NativeStore` reads either layout without importing the ``imgstore``
package: raw/image chunks decode through numpy / cv2, and video chunks decode
through :class:`mosaic_media.io.VideoReader`.

Frame addressing follows mosaic's convention: the 0-based *contiguous*
``frame_index`` (imgstore's ``frame_index``), which is the running position
across chunks in ascending chunk order -- **not** the camera-provided,
possibly-sparse ``frame_number``. A store opened on a window
(:class:`~mosaic.core.media.store_division.StoreWindow`) counts the frames of
the window's chunks alone, from 0 at the window's first frame.
"""

from __future__ import annotations

import errno
import io
import os
import re
import warnings
from bisect import bisect_right
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
import yaml
from mosaic_media import MediaFacts, MediaProbeError
from mosaic_media.io import VideoReader

from .read_target import verified_read_facts
from .store_division import ChunkRecord, StoreWindow

# imgstore on-disk constants, inlined so reading needs no imgstore package.
_STORE_MD_FILENAME = "metadata.yaml"
_STORE_MD_KEY = "__store"
_FRAME_TIME_KEY = "frame_time"
_FRAME_NUMBER_KEY = "frame_number"

# Store classes. Loopbio's internal recorder tags video stores as
# "VideoImgStoreFFMPEG"; imgstore reads those with the plain video code path.
_DIRECTORY_STORE_CLASS = "DirectoryImgStore"
_VIDEO_STORE_CLASSES = frozenset({"VideoImgStore", "VideoImgStoreFFMPEG"})

# DirectoryImgStore image formats read through cv2.imread; "npy" through
# np.load. The "+color" variant is stripped from the stored format by the
# writer, so the metadata format is always one of these base names.
_NUMPY_IMAGE_FORMAT = "npy"
_CV2_IMAGE_FORMATS = frozenset({"tif", "png", "jpg", "ppm", "pgm", "bmp"})

# Matches cv2's "COLOR_<codec>2BGR[_<method>]" enum names.
_CV2_CODEC_PATTERN = re.compile(
    r"^COLOR_(?P<codec>[A-Za-z0-9_]+)2BGR($|(?P<method>_[A-Za-z0-9]*))"
)


def _build_encoding_enum_by_code() -> dict[str, int]:
    """Build the ``cv_<code> -> cv2 color-conversion enum`` mapping.

    Mirrors imgstore's ``ImageCodecProcessor.__init__`` (imgstore/util.py):
    scans ``dir(cv2)`` for ``COLOR_<codec>2BGR[_<method>]`` names and maps
    ``cv_<codec-lowercased-without-underscores>[_<method>]`` to the enum
    value, so a store's ``encoding`` string (as written by imgstore, e.g.
    ``cv_bayerrg`` or ``cv_yuv420p``) resolves to the same ``cv2.cvtColor``
    code imgstore itself would use. Method-suffixed bayer variants are
    skipped, matching imgstore's rule of keeping only the method-less bayer
    code per codec.
    """
    mapping: dict[str, int] = {}
    for name in dir(cv2):
        match = _CV2_CODEC_PATTERN.match(name)
        if match is None:
            continue
        enum = int(getattr(cv2, name))
        parts = match.groupdict()
        code = "cv_" + parts["codec"].lower().replace("_", "")
        method = parts.get("method")
        if method:
            if "bayer" in code:
                continue
            if method == "full":
                continue
            code += "_" + method.lower().replace("_", "")
        mapping[code] = enum
    return mapping


_ENCODING_ENUM_BY_CODE: dict[str, int] = _build_encoding_enum_by_code()


def _resolve_store_paths(path: Path | str) -> tuple[Path, Path]:
    """Return ``(basedir, metadata_path)`` for a store dir or its metadata file."""
    p = Path(path)
    if p.is_dir():
        basedir = p
        metadata_path = p / _STORE_MD_FILENAME
    elif p.name == _STORE_MD_FILENAME:
        basedir = p.parent
        metadata_path = p
    else:
        message = f"not an imgstore (no {_STORE_MD_FILENAME}): {p}"
        raise MediaProbeError(message) from _stat_error(p)
    if not metadata_path.is_file():
        message = f"imgstore metadata not found: {metadata_path}"
        raise MediaProbeError(message) from _stat_error(metadata_path)
    return basedir, metadata_path


def _stat_error(path: Path) -> OSError | None:
    """Return why *path* cannot be found, ``None`` where it is there."""
    try:
        _ = path.stat()
    except OSError as error:
        return error
    return None


def _ensure_mapping(value: object, source: Path) -> None:
    """Raise :class:`MediaProbeError` unless *value* is a mapping."""
    if not isinstance(value, dict):
        message = f"malformed imgstore metadata (expected a mapping): {source}"
        raise MediaProbeError(message)


def _ensure_sequence(value: object, source: Path) -> None:
    """Raise :class:`MediaProbeError` unless *value* is a list or tuple."""
    if not isinstance(value, (list, tuple)):
        message = f"malformed imgstore imgshape (expected a sequence): {source}"
        raise MediaProbeError(message)


def _load_chunk_index(
    index_base: Path,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64] | None] | None:
    """Read ``frame_time`` and ``frame_number`` from a chunk index.

    *index_base* is the index path (``.npz`` or ``.yaml``) without its extension
    (``.../000000/index`` for a directory store, ``.../000000`` for a video
    store). The length of the times is the number of frames in the chunk. The
    numbers are ``None`` unless ``frame_number`` can be read and is one whole
    number of the int64 range for each time.

    Returns ``None`` if neither index file exists: an interrupted or crashed
    recording can leave its final chunk without a written index, and imgstore
    skips such a chunk rather than failing the whole store.

    Raises:
        MediaProbeError: If an index file is damaged, which is corruption and not
            an interrupted recording. The message gives the file.
        OSError: If an index file cannot be read.
    """
    for extension, parse in ((".npz", _npz_index), (".yaml", _yaml_index)):
        path = Path(f"{index_base}{extension}")
        try:
            content = path.read_bytes()
        except FileNotFoundError:
            continue
        # The file is read, so whatever the parsers raise is of its content. An
        # OSError of theirs is no cause of the refusal, which would then read as a
        # failed read. A lack of memory says nothing of the content.
        try:
            return parse(content, path)
        except (MediaProbeError, MemoryError):
            raise
        except Exception as error:
            message = f"could not read the chunk index {path}: {error}"
            raise MediaProbeError(message) from None
    return None


def _npz_index(
    content: bytes, path: Path
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64] | None]:
    data = np.load(io.BytesIO(content))
    if isinstance(data, np.ndarray):
        message = f"chunk index is not an archive: {path}"
        raise MediaProbeError(message)
    if _FRAME_TIME_KEY not in data.files:
        message = f"chunk index missing {_FRAME_TIME_KEY}: {path}"
        raise MediaProbeError(message)
    times = np.asarray(data[_FRAME_TIME_KEY], dtype=np.float64).reshape(-1)
    numbers: object = None
    if _FRAME_NUMBER_KEY in data.files:
        # An object array, which is not unpickled, or a damaged member.
        try:
            numbers = data[_FRAME_NUMBER_KEY]
        except MemoryError:
            raise
        except Exception:
            numbers = None
    return times, _frame_numbers(numbers, times.size)


def _yaml_index(
    content: bytes, path: Path
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64] | None]:
    data = yaml.safe_load(content)
    _ensure_mapping(data, path)
    times = data.get(_FRAME_TIME_KEY)
    if times is None:
        message = f"chunk index missing {_FRAME_TIME_KEY}: {path}"
        raise MediaProbeError(message)
    frame_times = np.asarray(times, dtype=np.float64).reshape(-1)
    numbers = data.get(_FRAME_NUMBER_KEY)
    return frame_times, _frame_numbers(numbers, frame_times.size)


def _frame_numbers(values: object, count: int) -> npt.NDArray[np.int64] | None:
    """*values* as int64, if they are *count* int64 whole numbers in one dimension.

    The checks come before the cast, which would truncate a fraction and give a
    value that is not finite some number.
    """
    try:
        array = np.asarray(values)
    except ValueError:  # rows of several lengths
        return None
    if array.ndim != 1 or array.size != count or array.dtype.kind not in "iuf":
        return None
    if array.dtype.kind == "f" and not (
        np.isfinite(array).all() and (np.mod(array, 1) == 0).all()
    ):
        return None
    if ((array < -(2**63)) | (array >= 2**63)).any():
        return None
    return array.astype(np.int64)


def _leads_to(kind: Callable[[], bool]) -> bool:
    """Whether a listed entry is of the *kind* it is asked for.

    A link that leads nowhere is of none.

    Raises:
        OSError: If the entry cannot be read.
    """
    try:
        return kind()
    except OSError as error:
        if error.errno in (errno.ELOOP, errno.ENOTDIR):
            return False
        raise


def _chunk_record(
    chunk_id: int, path: Path, times: npt.NDArray[np.float64]
) -> ChunkRecord:
    """The record of an indexed chunk whose frames are at *times*."""
    if times.size == 0:
        return ChunkRecord(chunk_id, path, 0, None, None, 0.0)
    max_interval = float(np.diff(times).max()) if times.size > 1 else 0.0
    return ChunkRecord(
        chunk_id=chunk_id,
        path=path,
        frame_count=int(times.size),
        first_time=float(times[0]),
        last_time=float(times[-1]),
        max_interval=max_interval,
    )


def _chunksize(descriptor: dict[str, object]) -> int:
    """Return the frames per chunk that a store's descriptor declares, or ``0``."""
    value = descriptor.get("chunksize")
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return 0


def _chunk_extension(descriptor: dict[str, object]) -> str:
    """Return a video store's chunk extension (``.avi`` / ``.mkv`` / ``.mp4``)."""
    extension = descriptor.get("extension")
    if isinstance(extension, str) and extension:
        return extension
    # Backward compatibility with old stores that predate the "extension" key.
    if descriptor.get("format") == "mjpeg":
        return ".avi"
    return ".mp4"


class NativeStore:
    """Random-access reader for a single imgstore, without the imgstore package.

    Frames are addressed by the 0-based contiguous ``frame_index``. Raw and cv2
    image chunks decode through numpy / cv2; video chunks decode through
    :class:`mosaic_media.io.VideoReader`, holding one reader for the current
    chunk and rolling to the next at the chunk boundary. Frames are returned in
    the same dtype / shape / channel order the imgstore package returns, so
    downstream BGR normalization is unaffected.

    A store opened on a *window* reads only the window's chunks. Frame ``i`` is
    the ``i``-th frame of those chunks, and :attr:`frame_count`,
    :attr:`frame_times`, :attr:`frame_numbers`, :attr:`duration`,
    :meth:`chunk_table` and :meth:`chunk_spans` describe them alone. A window
    whose chunk is absent or has no index is refused, because counting past it
    would renumber the window's later frames.
    """

    def __init__(self, path: Path | str, window: StoreWindow | None = None) -> None:
        # Video-chunk reader state, set first so close() (reachable from
        # __del__) is safe even if construction raises before the rest of
        # __init__ runs (e.g. probing a malformed store).
        self._video_reader: VideoReader | None = None
        self._video_chunk_id: int | None = None
        self._video_next_offset = 0
        # Chunk facts are memoized so a store visited repeatedly pays at most
        # one probe per chunk rather than one per chunk transition.
        self._chunk_facts: dict[int, MediaFacts] = {}

        self._basedir, metadata_path = _resolve_store_paths(path)

        try:
            with metadata_path.open("r") as f:
                parsed = yaml.safe_load(f)
        except Exception as exc:
            message = f"could not read imgstore metadata: {metadata_path}"
            raise MediaProbeError(message) from exc
        _ensure_mapping(parsed, metadata_path)
        descriptor = parsed.get(_STORE_MD_KEY)
        # A missing __store key yields None, which is not a mapping.
        _ensure_mapping(descriptor, metadata_path)

        synchronization = parsed.get("synchronization")
        self._synchronization = (
            synchronization if isinstance(synchronization, str) else ""
        )
        self._format = str(descriptor.get("format", "") or "")
        encoding = descriptor.get("encoding")
        self._encoding = encoding if isinstance(encoding, str) and encoding else None
        store_class = str(descriptor.get("class", "") or "")
        self._is_video = store_class in _VIDEO_STORE_CLASSES

        raw_shape = descriptor.get("imgshape", ())
        _ensure_sequence(raw_shape, metadata_path)
        try:
            img_shape = tuple(int(v) for v in raw_shape)
        except (TypeError, ValueError) as exc:
            message = f"malformed imgstore imgshape (not numbers): {metadata_path}"
            raise MediaProbeError(message) from exc
        if len(img_shape) < 2:
            message = (
                f"malformed imgstore imgshape (need at least 2 dims): {metadata_path}"
            )
            raise MediaProbeError(message)
        if self._is_video:
            # Video encoders only write even dimensions -- VideoImgStore
            # truncates height/width down to even (`int(x) & -2`) at write
            # time, and re-applies the same correction on read for legacy
            # stores whose metadata.yaml still holds odd values. Mirror that
            # so the reported shape matches the actual decoded frame size.
            img_shape = (img_shape[0] & -2, img_shape[1] & -2, *img_shape[2:])
        # A store native color frame has a trailing 3-channel axis.
        self._color = (img_shape[-1] == 3) and (len(img_shape) == 3)
        # An encoded store always decodes to 3-channel BGR (mirrors imgstore's
        # image_shape property).
        if self._encoding is not None:
            self._image_shape: tuple[int, ...] = (img_shape[0], img_shape[1], 3)
        else:
            self._image_shape = img_shape

        self._video_ext = _chunk_extension(descriptor) if self._is_video else ""
        self._chunksize = _chunksize(descriptor)

        # Every chunk in ascending order, and for each indexed one its id and the
        # frame_index of its first frame. A chunk without an index is in the
        # table without a frame_index.
        records: list[ChunkRecord] = []
        self._chunk_ids: list[int] = []
        self._chunk_starts: list[int] = []
        chunk_times: list[npt.NDArray[np.float64]] = []
        self._times_by_chunk: dict[int, npt.NDArray[np.float64]] = {}
        chunk_numbers: list[npt.NDArray[np.int64] | None] = []
        frame_count = 0
        listed = self._discover_chunks(store_class)
        listed_at = dict(listed)
        discovered = [chunk_id for chunk_id, _ in listed]
        if window is not None:
            discovered = self._window_chunks(discovered, window)
        for chunk_id in discovered:
            index_base = self._chunk_index_base(chunk_id)
            index = _load_chunk_index(index_base)
            path = self._chunk_path(chunk_id)
            if index is None:
                # A chunk that left since it was listed left with a share, and is
                # no interrupted recording.
                _ = listed_at[chunk_id].stat()
                if window is not None:
                    message = (
                        f"chunk {chunk_id} of the imgstore {self._basedir} has no "
                        f"index, and the window of chunks {window.chunk_first}-"
                        f"{window.chunk_last} reads it"
                    )
                    raise MediaProbeError(message)
                message = f"missing index for imgstore chunk {chunk_id}, skipping: {index_base}"
                warnings.warn(message, stacklevel=2)
                records.append(ChunkRecord(chunk_id, path, None, None, None, None))
                continue
            times, numbers = index
            chunk_numbers.append(numbers)
            records.append(_chunk_record(chunk_id, path, times))
            self._chunk_ids.append(chunk_id)
            self._chunk_starts.append(frame_count)
            chunk_times.append(times)
            times.setflags(write=False)
            self._times_by_chunk[chunk_id] = times
            frame_count += len(times)
        self._chunk_table = tuple(records)

        frame_times = (
            np.concatenate(chunk_times) if chunk_times else np.empty(0, np.float64)
        )
        frame_times.setflags(write=False)
        self._frame_times = frame_times
        known = [numbers for numbers in chunk_numbers if numbers is not None]
        self._frame_numbers: npt.NDArray[np.int64] | None = None
        if len(known) == len(chunk_numbers):
            self._frame_numbers = (
                np.concatenate(known) if known else np.empty(0, np.int64)
            )
            self._frame_numbers.setflags(write=False)
        self.frame_count = frame_count
        if frame_times.size:
            self.duration = float(frame_times.max() - frame_times.min())
        else:
            self.duration = 0.0

        # Sequential cursor: the frame_index the next next_frame() returns.
        self._cursor = 0

    # --- Public metadata surface ---

    @property
    def image_shape(self) -> tuple[int, ...]:
        return self._image_shape

    @property
    def format(self) -> str:
        return self._format

    @property
    def synchronization(self) -> str:
        """How the recorder synchronized the camera, ``""`` where it does not say."""
        return self._synchronization

    @property
    def frame_times(self) -> npt.NDArray[np.float64]:
        """The ``frame_time`` of every frame, in seconds, by ``frame_index``.

        The values are the chunk indexes' own, in the order :attr:`frame_count`
        counts frames. The array is read-only.
        """
        return self._frame_times

    @property
    def frame_numbers(self) -> npt.NDArray[np.int64] | None:
        """The camera's ``frame_number`` of every frame, by ``frame_index``.

        A number skips what the camera dropped, so it can differ from the
        ``frame_index``. ``None`` when an indexed chunk has no number for each
        of its frames. The array is read-only.
        """
        return self._frame_numbers

    @property
    def is_video(self) -> bool:
        """Whether the chunks are video files rather than images or raw arrays."""
        return self._is_video

    @property
    def chunksize(self) -> int:
        """The frames per chunk that ``metadata.yaml`` declares, or ``0`` without one."""
        return self._chunksize

    @property
    def chunk_count(self) -> int:
        """The number of chunks with an index, an indexed chunk of no frames included.

        A chunk of no frames is absent from :meth:`chunk_spans`, so this can exceed
        the length of :meth:`chunk_paths`.
        """
        return len(self._chunk_ids)

    @property
    def encoding(self) -> str | None:
        """The colour conversion applied to every frame on read, if any.

        A Bayer or YUV store records sensor data that :meth:`_apply_encoding`
        turns into BGR with ``cv2.cvtColor``. What the store *holds* and what
        mosaic *reads* are then different pixels, which is exactly what a caller
        copying the chunks out has to know.
        """
        return self._encoding

    def chunk_table(self) -> tuple[ChunkRecord, ...]:
        """Every chunk of the store in ascending order, a chunk without an index included.

        A chunk without an index has ``None`` for its count and times, and a
        reader skips it. A store opened on a window lists the window's chunks.
        """
        return self._chunk_table

    def chunk_frame_times(self, chunk_id: int) -> npt.NDArray[np.float64]:
        """The ``frame_time`` of every frame of the indexed chunk *chunk_id*.

        The array is read-only.

        Raises:
            KeyError: If the store, or its window, has no indexed chunk *chunk_id*.
        """
        return self._times_by_chunk[chunk_id]

    def chunk_paths(self) -> list[Path]:
        """The store's video chunk files, in frame order.

        Empty for a store whose chunks are not video files. The order is the one
        :attr:`frame_count` counts in, so concatenating these reproduces the
        store's own frame sequence.
        """
        return [path for path, _ in self.chunk_spans()]

    def chunk_spans(self) -> list[tuple[Path, int]]:
        """The store's video chunk files with the frames each holds, in frame order.

        A chunk's count is the length of its own index, the count the store's
        ``frame_index`` advances by across it, so the counts sum to
        :attr:`frame_count`. A chunk skipped for a missing index is absent, as it
        is from what a reader of the store reads. Empty for a store whose chunks
        are not video files. A store opened on a window lists the window's
        chunks.
        """
        if not self._is_video:
            return []
        return [
            (chunk.path, chunk.frame_count)
            for chunk in self._chunk_table
            if chunk.frame_count
        ]

    # --- Chunk discovery ---

    def _discover_chunks(self, store_class: str) -> list[tuple[int, Path]]:
        """The id and the listed path of each chunk, in ascending order."""
        if not self._is_video and store_class != _DIRECTORY_STORE_CLASS:
            message = f"unsupported imgstore class: {store_class!r}"
            raise MediaProbeError(message)
        listed: list[tuple[int, Path]] = []
        with os.scandir(self._basedir) as entries:
            for entry in entries:
                path = Path(entry.path)
                if self._is_video:
                    is_chunk = path.suffix == self._video_ext and path.stem.isdigit()
                    kind = entry.is_file
                else:
                    is_chunk = path.name.isdigit()
                    kind = entry.is_dir
                if is_chunk and _leads_to(kind):
                    listed.append((int(path.stem), path))
        return sorted(listed)

    def _window_chunks(self, discovered: list[int], window: StoreWindow) -> list[int]:
        """Return the chunks of *window*, refusing a chunk that the store lacks."""
        present = set(discovered)
        wanted = list(range(window.chunk_first, window.chunk_last + 1))
        missing = [chunk_id for chunk_id in wanted if chunk_id not in present]
        if missing:
            message = (
                f"the imgstore {self._basedir} has no chunk {missing[0]}, and the "
                f"window of chunks {window.chunk_first}-{window.chunk_last} reads it"
            )
            raise MediaProbeError(message)
        return wanted

    def _chunk_path(self, chunk_id: int) -> Path:
        if self._is_video:
            return self._basedir / f"{chunk_id:06d}{self._video_ext}"
        return self._basedir / f"{chunk_id:06d}"

    def _chunk_index_base(self, chunk_id: int) -> Path:
        if self._is_video:
            return self._basedir / f"{chunk_id:06d}"
        return self._basedir / f"{chunk_id:06d}" / "index"

    # --- Reading ---

    def frame(self, frame_index: int) -> np.ndarray:
        """Return the frame at the 0-based contiguous *frame_index*."""
        if frame_index < 0 or frame_index >= self.frame_count:
            message = f"frame_index {frame_index} out of range (0, {self.frame_count})"
            raise MediaProbeError(message)
        position = bisect_right(self._chunk_starts, frame_index) - 1
        chunk_id = self._chunk_ids[position]
        offset = frame_index - self._chunk_starts[position]
        if self._is_video:
            image = self._decode_video(chunk_id, offset)
        else:
            image = self._decode_directory(chunk_id, offset)
        self._cursor = frame_index + 1
        return self._apply_encoding(image)

    def next_frame(self) -> np.ndarray:
        """Return the next frame in sequence, advancing the internal cursor."""
        if self._cursor >= self.frame_count:
            raise EOFError
        return self.frame(self._cursor)

    def _decode_directory(self, chunk_id: int, offset: int) -> np.ndarray:
        path = self._basedir / f"{chunk_id:06d}" / f"{offset:06d}.{self._format}"
        if not path.is_file():
            message = f"imgstore frame file not found: {path}"
            raise MediaProbeError(message)
        if self._format == _NUMPY_IMAGE_FORMAT:
            return np.load(path)
        if self._format in _CV2_IMAGE_FORMATS:
            flags = cv2.IMREAD_COLOR if self._color else cv2.IMREAD_GRAYSCALE
            image = cv2.imread(str(path), flags)
            if image is None:
                message = f"could not decode imgstore frame: {path}"
                raise MediaProbeError(message)
            return image
        message = f"unsupported imgstore directory format: {self._format!r}"
        raise MediaProbeError(message)

    def _decode_video(self, chunk_id: int, offset: int) -> np.ndarray:
        if chunk_id != self._video_chunk_id:
            self._close_video_reader()
            chunk_path = self._basedir / f"{chunk_id:06d}{self._video_ext}"
            if not chunk_path.is_file():
                message = f"imgstore video chunk not found: {chunk_path}"
                raise MediaProbeError(message)
            # A store chunk is trusted as known-good (written by the recording
            # software, not arriving as arbitrary uploaded media), and it has no
            # probe-derived verdict to gate a transcode target on -- its facts
            # are hand-built, not probed. "raw" here still derives a verdict and
            # still warns when the trust is misplaced; it is not a short-circuit
            # that skips the check. Probing (memoized per chunk below) replaces
            # the container-header claims VideoReader would otherwise trust with
            # a real measurement.
            facts = verified_read_facts(
                chunk_path, self._chunk_facts.get(chunk_id), "raw"
            )[0]
            self._chunk_facts[chunk_id] = facts
            self._video_reader = VideoReader(chunk_path, facts=facts)
            self._video_chunk_id = chunk_id
            self._video_next_offset = 0
        reader = self._video_reader
        if reader is None:
            message = f"imgstore video chunk reader unavailable: {chunk_id}"
            raise MediaProbeError(message)
        if offset != self._video_next_offset:
            reader.seek(offset)
            self._video_next_offset = offset
        ok, image = reader.read()
        if not ok or image is None:
            message = f"could not decode imgstore video frame: chunk {chunk_id} offset {offset}"
            raise MediaProbeError(message)
        self._video_next_offset = offset + 1
        # imgstore normalizes video frames to the store's native channel count.
        if not self._color and image.ndim == 3 and image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image

    def _apply_encoding(self, image: np.ndarray) -> np.ndarray:
        if self._encoding is None:
            return image
        enum = _ENCODING_ENUM_BY_CODE.get(self._encoding)
        if enum is None:
            message = (
                "imgstore store has an unrecognized image encoding "
                f"({self._encoding!r}); the native reader could not resolve it to a cv2 color code"
            )
            raise MediaProbeError(message)
        return cv2.cvtColor(image, enum)

    # --- Cleanup ---

    def _close_video_reader(self) -> None:
        if self._video_reader is not None:
            self._video_reader.close()
            self._video_reader = None
            self._video_chunk_id = None

    def close(self) -> None:
        self._close_video_reader()

    def __enter__(self) -> NativeStore:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
