"""The ``multi_label_v1`` label file and its reader, a rows-by-behaviors matrix.

An annotation of several behaviors that overlap in time, each scored on the pairs of
animals its annotator looked at, does not fit the one-label-per-frame arrays of the
other label formats. This file keeps what the annotator recorded: **bouts**, each a
behavior of one acting track on one target over a range of frames, and **scored
ranges**, the frames on which an annotator decided for one ``(individual, target,
behavior)`` whether the behavior happened. A frame in a bout is positive, a frame in a
scored range outside every bout is negative, and every other frame is unscored.

========================  ==========  ==================================================
key                       dtype       meaning
========================  ==========  ==================================================
``label_format``          str         ``"multi_label_v1"``
``group``, ``sequence``   str         the entry the file belongs to
``label_ids``             int32       the behavior ids, distinct and not negative
``label_names``           str         the behavior names, distinct and not empty
``seg_start_frame``       int64       a bout's first frame, inclusive
``seg_end_frame``         int64       the frame after its last, exclusive
``seg_label``             int32       its behavior id
``seg_individual``        int64       the acting track, ``-1`` for the scene
``seg_target``            int64       the track acted on, ``-1`` for self or the scene
``scored_individual``     int64       a scored range's acting track
``scored_target``         int64       its target
``scored_label``          int32       its behavior id
``scored_start_frame``    int64       its first frame, inclusive
``scored_end_frame``      int64       the frame after its last, exclusive
========================  ==========  ==================================================

The file holds no ``labels``, ``frames``, ``individual_ids`` or ``background_id``. A
reader that does not know the format refuses it instead of misreading it.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mosaic.core.revision_labels import LabelInput, RevisionLabels, open_label_arrays
from mosaic.core.label_intervals import (
    SCENE_LEVEL,
    SEG_END_FRAME,
    SEG_INDIVIDUAL,
    SEG_LABEL,
    SEG_START_FRAME,
    integer_vector,
)

MULTI_LABEL_FORMAT: Final = "multi_label_v1"
"""The ``label_format`` of a file of bouts and scored ranges of several behaviors."""

_SEG_TARGET: Final = "seg_target"
_SCORED_INDIVIDUAL: Final = "scored_individual"
_SCORED_TARGET: Final = "scored_target"
_SCORED_LABEL: Final = "scored_label"
_SCORED_START_FRAME: Final = "scored_start_frame"
_SCORED_END_FRAME: Final = "scored_end_frame"

MULTI_LABEL_FRAME_KEYS: Final = (
    SEG_START_FRAME,
    SEG_END_FRAME,
    _SCORED_START_FRAME,
    _SCORED_END_FRAME,
)
"""The arrays of a ``multi_label_v1`` file that hold frames, which placement moves."""

_BOUT_KEYS: Final = (
    SEG_START_FRAME,
    SEG_END_FRAME,
    SEG_LABEL,
    SEG_INDIVIDUAL,
    _SEG_TARGET,
)
_SCORED_KEYS: Final = (
    _SCORED_INDIVIDUAL,
    _SCORED_TARGET,
    _SCORED_LABEL,
    _SCORED_START_FRAME,
    _SCORED_END_FRAME,
)
_SCALAR_KEYS: Final = ("group", "sequence")
_REQUIRED_KEYS: Final = (
    "label_format",
    *_SCALAR_KEYS,
    "label_ids",
    "label_names",
    *_BOUT_KEYS,
    *_SCORED_KEYS,
)
_FORBIDDEN_KEYS: Final = ("background_id", "labels", "frames", "individual_ids")

_INT32_KEYS: Final = ("label_ids", SEG_LABEL, _SCORED_LABEL)
_INT64_KEYS: Final = tuple(
    key for key in (*_BOUT_KEYS, *_SCORED_KEYS) if key not in _INT32_KEYS
)

_Triple = tuple[int, int, int]
"""An ``(individual, target, behavior id)`` of an interval."""


class MultiLabelRefused(ValueError):
    """A reader of a label file's frames was given a ``multi_label_v1`` file."""


_DEFAULT_REMEDY: Final = "Read it through a labels source with `behavior`."


def multi_label_refusal(
    path: LabelInput | str, reader: str, remedy: str = _DEFAULT_REMEDY
) -> MultiLabelRefused:
    """The refusal of a ``multi_label_v1`` file for a *reader* of frames.

    A caller that already knows the file's format raises the result.

    Args:
        path: The file, or the entry of a revision, named in the message.
        reader: The public function or method that refuses, named in the message.
        remedy: What the user does instead, ended by its own punctuation. The
            default sends the reader of a label file's frames to a labels source
            with ``behavior``.

    Returns:
        The :class:`MultiLabelRefused` to raise.
    """
    return MultiLabelRefused(
        f"{path} is a {MULTI_LABEL_FORMAT} file, which {reader} cannot read "
        f"frame by frame. {remedy}"
    )


def refuse_multi_label(
    label_format: str,
    path: LabelInput | str,
    reader: str,
    remedy: str = _DEFAULT_REMEDY,
) -> None:
    """Raise :class:`MultiLabelRefused` when *label_format* is ``multi_label_v1``.

    A reader of a label file's frames calls it with the file's format before it
    reads an array this format does not hold.

    Args:
        label_format: The file's format.
        path: The file, named in the message.
        reader: The public function or method that refuses, named in the message.
        remedy: What the user does instead, ended by its own punctuation. The
            default sends the reader of a label file's frames to a labels source
            with ``behavior``.

    Raises:
        MultiLabelRefused: *label_format* is :data:`MULTI_LABEL_FORMAT`.
    """
    if label_format == MULTI_LABEL_FORMAT:
        raise multi_label_refusal(path, reader, remedy)


def _first(mask: NDArray[np.bool_]) -> int | None:
    """The first position where *mask* is true, or ``None``."""
    positions = np.flatnonzero(mask)
    return int(positions[0]) if positions.size else None


def _first_repeat(values: NDArray[np.generic]) -> int | None:
    """The first position whose value an earlier position holds, or ``None``."""
    _, first_seen = np.unique(values, return_index=True)
    repeated = np.ones(values.size, dtype=np.bool_)
    repeated[first_seen] = False
    return _first(repeated)


def _rows_by_triple(
    individual: NDArray[np.int64], target: NDArray[np.int64], label: NDArray[np.int32]
) -> dict[_Triple, NDArray[np.intp]]:
    """The positions of each ``(individual, target, label)``, in ascending order."""
    if not individual.size:
        return {}
    triples = np.column_stack([individual, target, label.astype(np.int64)])
    keys, inverse = np.unique(triples, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    order = np.argsort(inverse, kind="stable")
    boundaries = np.flatnonzero(np.diff(inverse[order])) + 1
    return {
        (int(key[0]), int(key[1]), int(key[2])): rows
        for key, rows in zip(keys, np.split(order, boundaries), strict=True)
    }


def _merged_ranges(
    starts: NDArray[np.int64], ends: NDArray[np.int64]
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """The union of ranges, as sorted disjoint ranges that touching ranges join."""
    order = np.argsort(starts, kind="stable")
    starts, ends = starts[order], ends[order]
    reach = np.maximum.accumulate(ends)
    opens = np.ones(starts.size, dtype=np.bool_)
    opens[1:] = starts[1:] > reach[:-1]
    first = np.flatnonzero(opens)
    return starts[first], np.maximum.reduceat(ends, first)


def _merged_by_triple(
    individual: NDArray[np.int64],
    target: NDArray[np.int64],
    label: NDArray[np.int32],
    start: NDArray[np.int64],
    end: NDArray[np.int64],
) -> dict[_Triple, tuple[NDArray[np.int64], NDArray[np.int64]]]:
    """Each triple's ranges, merged into sorted disjoint ranges."""
    return {
        triple: _merged_ranges(start[rows], end[rows])
        for triple, rows in _rows_by_triple(individual, target, label).items()
    }


def _holds(
    starts: NDArray[np.int64],
    ends: NDArray[np.int64],
    first: NDArray[np.int64],
    stop: NDArray[np.int64],
) -> NDArray[np.bool_]:
    """Whether a sorted disjoint range holds each of the ranges ``[first, stop)``."""
    position = np.searchsorted(starts, first, side="right") - 1
    return (position >= 0) & (stop <= ends[np.maximum(position, 0)])


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class MultiLabelFile:
    """The bouts and scored ranges of one ``multi_label_v1`` file.

    Construction validates every rule of the format and refuses the first
    offending row, naming the file. Arrays are coerced to the dtypes of the
    format, and a float frame is refused rather than truncated. The order of the
    rows carries no meaning: a reader does not depend on it, and :meth:`to_payload`
    sorts them.

    Attributes:
        source: The file the arrays were read from, named in messages. Every other
            attribute is the key of the same name in the table of this module's
            docstring.
    """

    group: str
    sequence: str
    label_ids: NDArray[np.int32]
    label_names: NDArray[np.str_]
    seg_start_frame: NDArray[np.int64]
    seg_end_frame: NDArray[np.int64]
    seg_label: NDArray[np.int32]
    seg_individual: NDArray[np.int64]
    seg_target: NDArray[np.int64]
    scored_individual: NDArray[np.int64]
    scored_target: NDArray[np.int64]
    scored_label: NDArray[np.int32]
    scored_start_frame: NDArray[np.int64]
    scored_end_frame: NDArray[np.int64]
    source: Path | None = None

    def __post_init__(self) -> None:
        where = self._where()
        for key in _INT32_KEYS:
            object.__setattr__(
                self,
                key,
                integer_vector(f"{where}: {key}", getattr(self, key), np.int32),
            )
        for key in _INT64_KEYS:
            object.__setattr__(
                self,
                key,
                integer_vector(
                    f"{where}: {key}",
                    getattr(self, key),
                    np.int64,
                    frames=key in MULTI_LABEL_FRAME_KEYS,
                ),
            )
        names = np.asarray(self.label_names)
        if names.ndim != 1:
            raise ValueError(
                f"{where}: label_names must be one-dimensional, got shape {names.shape}"
            )
        if names.size and names.dtype.kind != "U":
            raise ValueError(
                f"{where}: label_names must hold strings, got dtype {names.dtype}"
            )
        object.__setattr__(self, "label_names", names.astype(np.str_))
        _check_lengths(where, "seg_*", _BOUT_KEYS, self)
        _check_lengths(where, "scored_*", _SCORED_KEYS, self)
        self._check_vocabulary(where)
        _check_intervals(
            where,
            "bout",
            self.label_ids,
            self.seg_start_frame,
            self.seg_end_frame,
            self.seg_label,
            self.seg_individual,
            self.seg_target,
        )
        _check_intervals(
            where,
            "scored range",
            self.label_ids,
            self.scored_start_frame,
            self.scored_end_frame,
            self.scored_label,
            self.scored_individual,
            self.scored_target,
        )
        self._check_scored_ranges(where)
        self._check_bouts_are_scored(where)

    @property
    def n_frames(self) -> int:
        """One past the last scored frame, 0 when nothing is scored."""
        if not self.scored_end_frame.size:
            return 0
        return int(self.scored_end_frame.max())

    def _where(self) -> str:
        """How a message names this file."""
        if self.source is not None:
            return str(self.source)
        return f"{MULTI_LABEL_FORMAT} labels of {self.group!r} {self.sequence!r}"

    def _check_vocabulary(self, where: str) -> None:
        ids, names = self.label_ids, self.label_names
        if names.size != ids.size:
            raise ValueError(
                f"{where}: label_names has {names.size} entries for {ids.size} "
                "label_ids"
            )
        negative = _first(ids < 0)
        if negative is not None:
            raise ValueError(
                f"{where}: label_ids row {negative} is negative "
                f"({int(ids[negative])}); ids are 0 or more"
            )
        repeated = _first_repeat(ids)
        if repeated is not None:
            raise ValueError(
                f"{where}: label_ids row {repeated} repeats id {int(ids[repeated])}"
            )
        repeated = _first_repeat(names)
        if repeated is not None:
            raise ValueError(
                f"{where}: label_names row {repeated} repeats the name "
                f"{str(names[repeated])!r}"
            )
        empty = _first(names == "")
        if empty is not None:
            raise ValueError(f"{where}: label_names row {empty} is empty")

    def _check_scored_ranges(self, where: str) -> None:
        """Refuse two scored ranges of one triple that share a frame."""
        start, end = self.scored_start_frame, self.scored_end_frame
        later_rows: list[int] = []
        earlier_rows: list[int] = []
        by_triple = _rows_by_triple(
            self.scored_individual, self.scored_target, self.scored_label
        )
        for rows in by_triple.values():
            order = rows[np.lexsort((end[rows], start[rows]))]
            overlapping = start[order[1:]] < end[order[:-1]]
            later_rows.extend(order[1:][overlapping].tolist())
            earlier_rows.extend(order[:-1][overlapping].tolist())
        if later_rows:
            position = int(np.argmin(later_rows))
            later, earlier = later_rows[position], earlier_rows[position]
            raise ValueError(
                f"{where}: scored range {later} (frames {int(start[later])} to "
                f"{int(end[later])}) shares frame {int(start[later])} with scored "
                f"range {earlier} of the same (individual, target, label); ranges "
                "of one triple may touch but not overlap"
            )

    def _check_bouts_are_scored(self, where: str) -> None:
        """Refuse a bout that no scored range of its own triple holds."""
        start, end = self.seg_start_frame, self.seg_end_frame
        scored = _merged_by_triple(
            self.scored_individual,
            self.scored_target,
            self.scored_label,
            self.scored_start_frame,
            self.scored_end_frame,
        )
        unscored = np.zeros(start.size, dtype=np.bool_)
        bouts = _rows_by_triple(self.seg_individual, self.seg_target, self.seg_label)
        for triple, rows in bouts.items():
            ranges = scored.get(triple)
            if ranges is None:
                unscored[rows] = True
                continue
            unscored[rows] = ~_holds(*ranges, start[rows], end[rows])
        row = _first(unscored)
        if row is not None:
            raise ValueError(
                f"{where}: bout {row} (frames {int(start[row])} to {int(end[row])}) "
                "is not inside a scored range of its own (individual, target, "
                "label). A scored range of a wildcard triple does not hold a pair "
                "bout; score the pair"
            )

    @classmethod
    def from_npz(cls, path: Path | str) -> MultiLabelFile:
        """Read and validate a ``multi_label_v1`` file.

        Args:
            path: The ``.npz``. It is read with ``allow_pickle=False``.

        Returns:
            The file's arrays, with *path* as their source.

        Raises:
            ValueError: When the file is another format, holds a key this format
                forbids, lacks a key, or breaks a rule of the format.
        """
        path = Path(path)
        with np.load(path, allow_pickle=False) as npz:
            keys = set(npz.files)
            found = str(npz["label_format"]) if "label_format" in keys else None
            if found is not None and found != MULTI_LABEL_FORMAT:
                raise ValueError(
                    f"{path}: label_format is {found!r}, not {MULTI_LABEL_FORMAT!r}"
                )
            forbidden = [key for key in _FORBIDDEN_KEYS if key in keys]
            if forbidden:
                raise ValueError(
                    f"{path}: holds {forbidden}, which a {MULTI_LABEL_FORMAT} file "
                    "must not hold; a reader that does not know the format would "
                    "misread them"
                )
            missing = [key for key in _REQUIRED_KEYS if key not in keys]
            if missing:
                raise ValueError(f"{path}: is missing the keys {missing}")
            try:
                arrays = {key: npz[key] for key in _REQUIRED_KEYS}
            except ValueError as error:
                raise ValueError(f"{path}: {error}") from error
        return _from_arrays(arrays, where=path, source=path)

    def to_payload(self) -> dict[str, NDArray[np.generic]]:
        """The arrays to save into a ``.npz``, sorted so a set of intervals is one file.

        Bouts and scored ranges are each sorted by ``(label, individual, target,
        start, end)``.
        """
        bouts = np.lexsort(
            (
                self.seg_end_frame,
                self.seg_start_frame,
                self.seg_target,
                self.seg_individual,
                self.seg_label,
            )
        )
        scored = np.lexsort(
            (
                self.scored_end_frame,
                self.scored_start_frame,
                self.scored_target,
                self.scored_individual,
                self.scored_label,
            )
        )
        payload: dict[str, NDArray[np.generic]] = {
            "label_format": np.array(MULTI_LABEL_FORMAT),
            "group": np.array(self.group),
            "sequence": np.array(self.sequence),
            "label_ids": self.label_ids,
            "label_names": self.label_names,
        }
        for key in _BOUT_KEYS:
            payload[key] = getattr(self, key)[bouts]
        for key in _SCORED_KEYS:
            payload[key] = getattr(self, key)[scored]
        return payload


def _from_arrays(
    arrays: Mapping[str, ArrayLike], *, where: Path, source: Path | None
) -> MultiLabelFile:
    """The file of the arrays of the format's required keys, named *where*.

    The file's own construction coerces each array to its dtype and refuses a float.
    """
    for key in _SCALAR_KEYS:
        if np.ndim(arrays[key]) != 0:
            raise ValueError(
                f"{where}: {key} must be a scalar string, got shape "
                f"{np.shape(arrays[key])}"
            )
    return MultiLabelFile(
        group=str(arrays["group"]),
        sequence=str(arrays["sequence"]),
        label_ids=np.asarray(arrays["label_ids"]),
        label_names=np.asarray(arrays["label_names"]),
        seg_start_frame=np.asarray(arrays[SEG_START_FRAME]),
        seg_end_frame=np.asarray(arrays[SEG_END_FRAME]),
        seg_label=np.asarray(arrays[SEG_LABEL]),
        seg_individual=np.asarray(arrays[SEG_INDIVIDUAL]),
        seg_target=np.asarray(arrays[_SEG_TARGET]),
        scored_individual=np.asarray(arrays[_SCORED_INDIVIDUAL]),
        scored_target=np.asarray(arrays[_SCORED_TARGET]),
        scored_label=np.asarray(arrays[_SCORED_LABEL]),
        scored_start_frame=np.asarray(arrays[_SCORED_START_FRAME]),
        scored_end_frame=np.asarray(arrays[_SCORED_END_FRAME]),
        source=source,
    )


def multi_label_file(source: LabelInput | str) -> MultiLabelFile:
    """The ``multi_label_v1`` file of a label file or of one entry of a revision.

    A file is read as :meth:`MultiLabelFile.from_npz` reads it. An entry of a
    revision is built from the opener's arrays, which hold no source path.

    Args:
        source: The ``.npz`` path, or an entry of a revision read as
            ``multi_label_v1``.

    Raises:
        ValueError: The file is not a valid ``multi_label_v1`` file, or the entry is
            read as another format.
    """
    if not isinstance(source, RevisionLabels):
        return MultiLabelFile.from_npz(source)
    if source.label_format != MULTI_LABEL_FORMAT:
        raise ValueError(
            f"{source}: is read as {source.label_format}, not {MULTI_LABEL_FORMAT}"
        )
    return _from_arrays(open_label_arrays(source), where=source.payload, source=None)


def _check_lengths(
    where: str, group: str, keys: tuple[str, ...], file: MultiLabelFile
) -> None:
    """Refuse arrays of one group that differ in length."""
    sizes = {key: int(getattr(file, key).size) for key in keys}
    if len(set(sizes.values())) > 1:
        listed = ", ".join(f"{key} {size}" for key, size in sizes.items())
        raise ValueError(f"{where}: {group} arrays differ in length: {listed}")


def _check_intervals(
    where: str,
    noun: str,
    label_ids: NDArray[np.int32],
    start: NDArray[np.int64],
    end: NDArray[np.int64],
    label: NDArray[np.int32],
    individual: NDArray[np.int64],
    target: NDArray[np.int64],
) -> None:
    """Refuse the first interval of one kind that breaks a per-interval rule."""
    row = _first(~np.isin(label, label_ids))
    if row is not None:
        raise ValueError(
            f"{where}: {noun} {row} has label {int(label[row])}, which label_ids "
            "does not hold"
        )
    row = _first(start < 0)
    if row is not None:
        raise ValueError(
            f"{where}: {noun} {row} starts at frame {int(start[row])}; frames are "
            "numbered from 0"
        )
    row = _first(end <= start)
    if row is not None:
        raise ValueError(
            f"{where}: {noun} {row} ends at frame {int(end[row])}, not past its "
            f"start {int(start[row])}; the end frame is exclusive"
        )
    for name, ids in (("individual", individual), ("target", target)):
        row = _first(ids < SCENE_LEVEL)
        if row is not None:
            raise ValueError(
                f"{where}: {noun} {row} has {name} {int(ids[row])}, below {SCENE_LEVEL}"
            )
    row = _first((individual >= 0) & (individual == target))
    if row is not None:
        raise ValueError(
            f"{where}: {noun} {row} has track {int(individual[row])} as its "
            "individual and its target"
        )
    row = _first((individual == SCENE_LEVEL) & (target >= 0))
    if row is not None:
        raise ValueError(
            f"{where}: {noun} {row} is about the scene (individual {SCENE_LEVEL}) "
            f"but has track {int(target[row])} as its target"
        )


@dataclass(frozen=True, slots=True, eq=False)
class MultiLabelRows:
    """A rows-by-behaviors matrix of a ``multi_label_v1`` file.

    Attributes:
        values: One int8 per row and behavior: ``1`` where a bout covers the row,
            ``0`` where only a scored range does, ``-1`` where the row is unscored.
        label_ids: The behavior id of each column.
        label_names: The behavior name of each column.
    """

    values: NDArray[np.int8]
    label_ids: tuple[int, ...]
    label_names: tuple[str, ...]


def _row_matches(
    row_ids: NDArray[np.int64], individual: int, target: int
) -> NDArray[np.intp]:
    """The rows an interval of ``(individual, target)`` matches, by the wildcard rule.

    ``-1`` is a wildcard on either side: the interval matches a row when its
    individual is ``-1``, or the row's first id is, or they are equal, and likewise
    for the target and the row's second id.
    """
    first = (
        (individual == SCENE_LEVEL)
        | (row_ids[:, 0] == SCENE_LEVEL)
        | (row_ids[:, 0] == individual)
    )
    second = (
        (target == SCENE_LEVEL)
        | (row_ids[:, 1] == SCENE_LEVEL)
        | (row_ids[:, 1] == target)
    )
    return np.flatnonzero(first & second)


def multi_label_rows(
    path: LabelInput | str,
    frames: ArrayLike,
    row_ids: ArrayLike | None = None,
) -> MultiLabelRows:
    """Each row's value for every behavior of a ``multi_label_v1`` file.

    A row is a frame and ids ``(id1, id2)``: a pair row, ``(id, -1)`` for an
    individual row, ``(-1, -1)`` for a row without ids. An interval with ids
    ``(e1, e2)`` matches a row when ``e1`` is ``-1`` or the row's first id is or
    they are equal, and likewise for ``e2``. Every matching bout of a behavior that
    covers the frame sets ``1``, and overlapping bouts and bouts of several matching
    intervals all count. A matching scored range sets ``0`` where no bout did.

    The entry of a behavior revision labels individuals and pairs, so a row whose
    first id is ``-1`` reads ``-1`` in every column, whichever interval covers its
    frame. A file keeps the rule above.

    Args:
        path: The file, or one entry of a behavior revision read as
            ``multi_label_v1``.
        frames: Each row's frame.
        row_ids: Each row's ``(id1, id2)``, shape ``(n_rows, 2)``. ``None`` gives
            every row ``(-1, -1)``, which every interval of a file matches.

    Returns:
        The matrix and the behaviors' ids and names, in the file's order.

    Raises:
        ValueError: When the file is not a valid ``multi_label_v1`` file, *frames*
            holds a non-integer, or *row_ids* does not have one pair per frame.
    """
    file = multi_label_file(path)
    where = str(path)
    frame = integer_vector(f"{where}: frames", frames, np.int64, frames=True)
    ids: NDArray[np.int64]
    if row_ids is None:
        ids = np.full((frame.size, 2), SCENE_LEVEL, dtype=np.int64)
    else:
        given = np.asarray(row_ids)
        if given.ndim != 2 or given.shape[1] != 2:
            raise ValueError(
                f"{where}: row_ids must have shape (n_rows, 2), got {given.shape}"
            )
        if given.shape[0] != frame.size:
            raise ValueError(
                f"{where}: row_ids has {given.shape[0]} rows for {frame.size} frames"
            )
        ids = integer_vector(f"{where}: row_ids", given.reshape(-1), np.int64).reshape(
            -1, 2
        )
    column_of = {int(label): column for column, label in enumerate(file.label_ids)}
    values = np.full((frame.size, len(column_of)), -1, dtype=np.int8)
    matches: dict[tuple[int, int], NDArray[np.intp]] = {}
    scored = _merged_by_triple(
        file.scored_individual,
        file.scored_target,
        file.scored_label,
        file.scored_start_frame,
        file.scored_end_frame,
    )
    bouts = _merged_by_triple(
        file.seg_individual,
        file.seg_target,
        file.seg_label,
        file.seg_start_frame,
        file.seg_end_frame,
    )
    for ranges_by_triple, positive in ((scored, False), (bouts, True)):
        for (individual, target, label), (starts, ends) in ranges_by_triple.items():
            rows = matches.get((individual, target))
            if rows is None:
                rows = matches[individual, target] = _row_matches(
                    ids, individual, target
                )
            at = frame[rows]
            covered = rows[_holds(starts, ends, at, at + 1)]
            column = column_of[label]
            if positive:
                values[covered, column] = 1
            else:
                values[covered, column] = np.maximum(values[covered, column], 0)
    if isinstance(path, RevisionLabels):
        values[ids[:, 0] == SCENE_LEVEL] = -1
    return MultiLabelRows(
        values=values,
        label_ids=tuple(int(label) for label in file.label_ids),
        label_names=tuple(str(name) for name in file.label_names),
    )


def controlled_rows(
    rows: MultiLabelRows,
    *,
    remap: Mapping[int, int] | None,
    mask: Collection[int] | None,
    path: LabelInput | None = None,
) -> MultiLabelRows:
    """*rows* after a label source's ``mask`` and ``remap``, as columns of behaviors.

    The mask acts on the file's own ids first: a masked id contributes no cells.
    Then each remaining id sends its cells to its remap target, or to itself. A
    column's cells are the maximum over the columns sent to it: a row is
    positive where any member is positive and scored where any member is scored.
    The result has a column for each remap target and each id that is neither
    masked nor remapped, in id order, named as the file names that id. A masked id
    that is no target has no column, and a remapped id does not keep its own. A
    target that is masked holds the cells sent to it alone.

    Args:
        rows: The matrix and its behaviors.
        remap: Each id of the file mapped to the id its cells go to, or ``None``.
        mask: The ids whose cells are dropped, or ``None``.
        path: The label file *rows* come from, which a refusal names, or ``None``.

    Returns:
        A new matrix; *rows* is not changed.

    Raises:
        ValueError: A remap target is not one of the matrix's ids.
    """
    mapping = dict(remap or {})
    masked = set(mask or ())
    names = dict(zip(rows.label_ids, rows.label_names, strict=True))
    for target in mapping.values():
        if target not in names:
            where = "" if path is None else f"{path}: "
            raise ValueError(
                f"{where}remap target {target} is not one of the label ids "
                f"{list(rows.label_ids)}. Remap onto an id the file holds, or fix "
                "the file."
            )
    columns: dict[int, NDArray[np.int8]] = {}
    for position, identifier in enumerate(rows.label_ids):
        if identifier in masked:
            continue
        target = mapping.get(identifier, identifier)
        cells = rows.values[:, position]
        columns[target] = (
            np.maximum(columns[target], cells) if target in columns else cells.copy()
        )
    for identifier, target in mapping.items():
        if identifier in names and target not in columns:
            columns[target] = np.full(rows.values.shape[0], -1, dtype=np.int8)
    kept = sorted(columns)
    values = np.empty((rows.values.shape[0], len(kept)), dtype=np.int8)
    for position, identifier in enumerate(kept):
        values[:, position] = columns[identifier]
    return MultiLabelRows(
        values=values,
        label_ids=tuple(kept),
        label_names=tuple(names[identifier] for identifier in kept),
    )
