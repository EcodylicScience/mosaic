import math
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Optional, Tuple

import numpy as np
import pandas as pd

# Defined in the pandas-free leaf and re-exported, because mosaic-api imports
# them from this module.
from mosaic.core.entry import (
    from_safe_name as from_safe_name,
    make_entry_key as make_entry_key,
    parse_entry_key as parse_entry_key,
    to_safe_name as to_safe_name,
)
from mosaic.core.label_intervals import refuse_segments_only
from mosaic.core.multi_label import (
    MULTI_LABEL_FORMAT,
    MULTI_LABEL_FRAME_KEYS,
    refuse_multi_label,
)
from mosaic.core.revision_labels import LabelInput, RevisionLabels, open_label_arrays


# The spellings a table cell uses for "nothing here". A blank CSV cell reads
# back as a float NaN, and a value that has already been through ``str()`` reads
# back as the word -- so both have to mean absent, or a repaired index and a
# freshly written one disagree about the same entry.
_ABSENT_SPELLINGS: frozenset[str] = frozenset({"", "nan", "none"})


def text_cell(value: object) -> str:
    """One table cell as the text it means, absent spellings collapsed to ``""``.

    Typed ``object`` because the callers read cells off a pandas ``Series``,
    where a blank arrives as ``np.float64('nan')`` and a number as ``np.int64``.
    ``str()`` alone is not enough and is the trap this exists to close: it turns
    a missing group into the word ``nan``, which is truthy, survives
    :func:`~mosaic.core.entry.validate_entry_name`, and round-trips through
    :func:`parse_entry_key` -- so nothing downstream can tell the corruption
    from a group genuinely named ``nan``.

    The pandas missing sentinels are tested by identity and float NaN by
    ``math.isnan`` rather than by ``pd.isna``, which returns an *array* for an
    array cell and would need a bare ``except`` around every call to stay total.

    Returns:
        The trimmed text, or ``""`` when the cell means absent.
    """
    if value is None or value is pd.NA or value is pd.NaT:
        return ""
    # np.float64 subclasses float, which is what an empty CSV cell reads as.
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value).strip()
    return "" if text.lower() in _ABSENT_SPELLINGS else text


def is_nameless_entry(group: str, sequence: str) -> bool:
    """Return whether an entry's key is empty.

    The group is empty and the sequence is empty once stripped. A media scope
    names such an entry by its first file's stem instead.
    """
    return not group and not to_safe_name(sequence)


def entry_camera_path(root: Path, group: str, sequence: str, camera: str) -> Path:
    """Return the path of one camera of an entry under *root*.

    The path is ``<root>/<entry_key>`` for single-camera media, and
    ``<root>/<entry_key>/<camera>`` when *camera* names one. A store that is the
    only camera of its entry can have no camera, although it has a serial. The cameras of one
    recording do not collide. A caller that writes a file adds its suffix to the
    returned path.
    """
    entry = root / make_entry_key(group, sequence)
    return entry / camera if camera else entry


def entry_directory(root: Path, group: str, sequence: str) -> Path:
    """Where one entry's files live under *root*, the declared layout.

    **One level, named by the entry key, not ``<group>/<sequence>``.**
    ``group`` is an optional namespace and is legitimately empty, which two
    levels cannot express: ``Path(root) / "" / "seq"`` silently collapses to
    ``root/seq``, and then entry ``("", "a")`` and entry ``("a", "b")`` both
    want ``root/a`` -- one as a sequence directory, one as a group directory.
    The entry key has no such collision (``a`` versus ``a__b``), and the
    entry-name rule guarantees it is a single path component.

    It is also the spelling ``tracks/``, ``features/``, ``labels/`` and every
    tracker working directory already use, so declaring the layout introduces
    no second convention to learn. ``tracks_raw`` has the same shape, which is
    why this takes the root as an argument rather than living on one.
    """
    return root / make_entry_key(group, sequence)


# =============================================================================
# Label Format Helpers
# =============================================================================


UNLABELED: Final = -1
"""The label of a row that no label event covers.

Distinct from every class id, so a frame nobody annotated is never read as class 0
(which is ``attack`` in CalMS21). A label file states its own background class, the
class an annotator meant by "nothing happening", in ``background_id``; a file that
declares ``background_id = -1`` has none, and its unannotated rows are unlabeled.
"""


class LegacyLabelFileWarning(UserWarning):
    """A label file states no background class, so its unannotated rows were guessed.

    Written before converters recorded ``background_id``. Reconverting the labels
    (``mosaic convert-labels``) writes it and silences this warning.
    """


_NO_MATCH: Final = np.iinfo(np.int64).min
"""A row no event matched, before the background is resolved."""


def _npz_keys(npz_data: Mapping[str, object]) -> set[str]:
    """The keys of a loaded ``.npz`` or of a dict standing in for one."""
    return {str(key) for key in npz_data}


def _variant_background_label(path: Path) -> str | None:
    """The ``background_label`` param of the labels variant holding *path*, if any.

    A variant records its converter params beside the files it wrote
    (``labels_identity.write_labels_variant``).
    """
    from mosaic.core.pipeline.labels_identity import read_labels_variant

    record = read_labels_variant(path.parent)
    background = None if record is None else record.params.get("background_label")
    return background if isinstance(background, str) else None


def label_background_id(path: Path, npz: Mapping[str, object]) -> int:
    """The class a sparse label file means for a frame no event covers.

    Called only for a sparse (``individual_pair_v1``) file with at least one
    unmatched row. Resolved in this order:

    1. ``background_id`` in the file, which converters write. ``-1`` means the
       file has no background class, and its unmatched rows are unlabeled.
    2. The ``background_label`` param recorded by the labels variant the file
       belongs to, matched against ``label_names``. Exact for a BORIS file written
       before ``background_id`` existed, whatever id its background took.
    3. A class named ``"none"``, the convention ``convert_labels_custom``
       documents. Warns.
    4. Otherwise :data:`UNLABELED`. Warns. A CalMS21 file written before
       ``background_id`` is this case: every CalMS21 class is a behavior.

    Args:
        path: The label file, which locates its variant's ``params.json``.
        npz: The opened file.

    Returns:
        The background class id, or :data:`UNLABELED`.

    Warns:
        LegacyLabelFileWarning: The file states no background and the variant
            record names none, so the answer is a guess.
    """
    keys = _npz_keys(npz)
    if "background_id" in keys:
        return int(np.asarray(npz["background_id"]).item())

    names = (
        [str(name) for name in np.asarray(npz["label_names"]).ravel()]
        if "label_names" in keys
        else []
    )
    ids = (
        [int(i) for i in np.asarray(npz["label_ids"]).ravel()]
        if "label_ids" in keys
        else list(range(len(names)))
    )
    by_name = dict(zip(names, ids))

    recorded = _variant_background_label(path)
    if recorded is not None and recorded in by_name:
        return by_name[recorded]

    if "none" in by_name:
        guess, said = by_name["none"], "the class 'none'"
    else:
        guess, said = UNLABELED, "unlabeled (-1)"
    warnings.warn(
        f"{path} records no background_id, so its frames without a label event "
        f"are read as {said}. Reconvert the labels (mosaic convert-labels) to "
        f"record it.",
        LegacyLabelFileWarning,
        stacklevel=3,
    )
    return guess


def _event_ids(npz: Mapping[str, object]) -> np.ndarray:
    """The ``(n_events, 2)`` ``individual_ids`` of a sparse file."""
    individual_ids = np.asarray(npz["individual_ids"], dtype=np.int64)
    if individual_ids.ndim == 1:
        individual_ids = individual_ids.reshape(-1, 2)
    return individual_ids


def _rows_of_filter(
    individual_filter: "Tuple[int, int] | np.ndarray", n_rows: int
) -> np.ndarray:
    """*individual_filter* as one ``(id1, id2)`` per row, a single pair broadcast.

    A single pair is any two ids -- a tuple, or the list or array a caller held
    it in -- which a per-row array, two-dimensional, can never be mistaken for.
    """
    rows = np.asarray(individual_filter)
    if rows.shape == (2,):
        return np.repeat(rows.astype(np.int64).reshape(1, 2), n_rows, axis=0)
    if rows.shape != (n_rows, 2):
        raise ValueError(
            f"individual_filter must be one (id1, id2) per feature frame, shape "
            f"({n_rows}, 2); got {rows.shape}"
        )
    return rows.astype(np.int64, copy=False)


def _match_events(
    feature_frames: np.ndarray,
    row_ids: np.ndarray,
    frames: np.ndarray,
    event_ids: np.ndarray,
    *,
    own_level: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """The matches of :func:`matching_events`, by the wildcard rule or by own level."""
    positions = np.full(len(feature_frames), -1, dtype=np.int64)
    matches = np.zeros(len(feature_frames), dtype=np.int64)
    if len(feature_frames) == 0 or len(frames) == 0:
        return positions, matches
    rows = pd.DataFrame(
        {
            "row": np.arange(len(feature_frames)),
            "frame": feature_frames,
            "r1": row_ids[:, 0],
            "r2": row_ids[:, 1],
        }
    )
    events = pd.DataFrame(
        {
            "order": np.arange(len(frames)),
            "frame": frames,
            "e1": event_ids[:, 0],
            "e2": event_ids[:, 1],
        }
    )
    joined = rows.merge(events, on="frame", how="inner")
    if own_level:
        hit = (
            (joined["r1"] >= 0)
            & (joined["e1"] == joined["r1"])
            & (joined["e2"] == joined["r2"])
        )
    else:
        first = (
            (joined["e1"] == -1) | (joined["r1"] == -1) | (joined["e1"] == joined["r1"])
        )
        second = (
            (joined["e2"] == -1) | (joined["r2"] == -1) | (joined["e2"] == joined["r2"])
        )
        hit = first & second
    per_row = joined.loc[hit].groupby("row")["order"].agg(["max", "size"])
    matched_rows = per_row.index.to_numpy(dtype=np.int64)
    positions[matched_rows] = per_row["max"].to_numpy(dtype=np.int64)
    matches[matched_rows] = per_row["size"].to_numpy(dtype=np.int64)
    return positions, matches


def matching_events(
    feature_frames: np.ndarray,
    row_ids: np.ndarray,
    frames: np.ndarray,
    event_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Each row's last matching event at its frame, and how many events match it.

    ``-1`` is a wildcard on either side: event ``(e1, e2)`` matches row
    ``(r1, r2)`` at its frame iff ``e1`` is ``-1`` or ``r1`` or equals it, and
    likewise for the second id. So a scene event ``(-1, -1)`` matches every row, an
    individual event ``(i, -1)`` every pair row focal on ``i``, and a directed pair
    event only the row of that direction.

    Returns:
        Two int64 arrays, one value per row: the position in the file of the last
        matching event in file order (``-1`` for none), and the count of matching
        events.
    """
    return _match_events(feature_frames, row_ids, frames, event_ids, own_level=False)


def matching_own_level_events(
    feature_frames: np.ndarray,
    row_ids: np.ndarray,
    frames: np.ndarray,
    event_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """:func:`matching_events` for the entry of a behavior revision, by own level.

    Event ``(e1, e2)`` matches row ``(r1, r2)`` at its frame iff both ids are equal,
    and a row whose first id is ``-1`` matches no event. An individual row ``(o, -1)``
    thus matches the events ``[o, -1]`` alone and a pair row ``(o, q)`` the events
    ``[o, q]`` alone.
    """
    return _match_events(feature_frames, row_ids, frames, event_ids, own_level=True)


type EventMatcher = Callable[
    [np.ndarray, np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]
]
"""The signature of :func:`matching_events` and :func:`matching_own_level_events`."""


def events_matcher(source: "str | LabelInput") -> EventMatcher:
    """The rule that matches rows to the events of *source*.

    A file keeps the wildcard rule of :func:`matching_events`. An entry of a revision
    matches by its own level (:func:`matching_own_level_events`).
    """
    if isinstance(source, RevisionLabels):
        return matching_own_level_events
    return matching_events


def label_input(source: "str | LabelInput") -> LabelInput:
    """*source* as the opener reads it: an entry of a revision, or a file's ``Path``."""
    return source if isinstance(source, RevisionLabels) else Path(source)


def _payload_path(source: LabelInput) -> Path:
    """The file that holds *source*: the label file itself, or a revision's payload."""
    return source.payload if isinstance(source, RevisionLabels) else source


def labels_of(npz: Mapping[str, object], source: LabelInput) -> np.ndarray:
    """The ``labels`` array of a label file as ``int64``, one value per event or frame.

    Raises:
        ValueError: The array has more than one dimension, such as a dense file with
            one column per individual, which a flattening would misread.
    """
    labels = np.asarray(npz["labels"], dtype=np.int64)
    if labels.ndim > 1:
        raise ValueError(
            f"{source}: `labels` has {labels.ndim} dimensions, shape "
            f"{tuple(labels.shape)}. A label file holds one label per frame or per "
            "event, so write one column per file and read each with its own "
            "individual."
        )
    return labels.ravel()


_DIRECTED_PAIRS_SHOWN = 5


def _refuse_dropped_directed_pairs(path: LabelInput, events: "LabelEvents") -> None:
    """Refuse rows without ids over a file the symmetric deduplication would thin.

    A pair event with ``id1 > id2`` and no mirrored ``(id2, id1)`` event at its frame
    is dropped by :func:`_frame_events`, and its frame then reads unlabeled with no
    notice.

    Raises:
        ValueError: The file holds such an event, naming the file and the events.
    """
    ids = events.individual_ids
    directed = (ids[:, 0] > ids[:, 1]) & (ids[:, 1] >= 0)
    if not directed.any():
        return
    table = pd.DataFrame(
        {"frame": events.frames, "id1": ids[:, 0], "id2": ids[:, 1]}
    ).drop_duplicates()
    mirrored = table.rename(columns={"id1": "id2", "id2": "id1"})
    unmatched = (
        table.loc[table["id1"].gt(table["id2"]) & table["id2"].ge(0)]
        .merge(mirrored, on=["frame", "id1", "id2"], how="left", indicator=True)
        .query("_merge == 'left_only'")
        .sort_values(["frame", "id1", "id2"])
    )
    if unmatched.empty:
        return
    shown = ", ".join(
        f"frame {row.frame} ({row.id1}, {row.id2})"
        for row in unmatched.head(_DIRECTED_PAIRS_SHOWN).itertuples()
    )
    more = len(unmatched) - _DIRECTED_PAIRS_SHOWN
    names = shown + (f" and {more} more" if more > 0 else "")
    raise ValueError(
        f"{_payload_path(path)}: the rows carry no ids, so they are aligned by frame "
        f"alone, and {len(unmatched)} entries of the file are pairs stored in one "
        f"direction with the first id larger ({names}). The symmetric deduplication "
        "drops them as the second direction of a pair, so their frames would read "
        "unlabeled. Give the rows their ids (an `id` column, or `id1` and `id2`), or "
        "pass `deduplicate_symmetric=False` to `load_labels_for_feature_frames`."
    )


def _frame_events(
    feature_frames: np.ndarray,
    frames: np.ndarray,
    event_ids: np.ndarray,
    *,
    deduplicate_symmetric: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Each row's last event at its frame, and how many events are at that frame.

    The rule for rows that name no individual. With *deduplicate_symmetric*, a
    pair event with ``id1 > id2`` is dropped first, as the second direction of a
    pair stored both ways. An individual or scene event, with a ``-1`` side, is
    never a duplicate.

    Returns:
        Two int64 arrays, one value per row: the position in the file of the last
        remaining event at the row's frame (``-1`` for none), and the count of
        events remaining at that frame.
    """
    positions = np.full(len(feature_frames), -1, dtype=np.int64)
    matches = np.zeros(len(feature_frames), dtype=np.int64)
    kept = np.arange(len(frames), dtype=np.int64)
    if deduplicate_symmetric:
        first, second = event_ids[:, 0], event_ids[:, 1]
        kept = kept[(first <= second) | (first < 0) | (second < 0)]
    if len(feature_frames) == 0 or len(kept) == 0:
        return positions, matches
    # A stable sort keeps file order within a frame, so a frame's last entry is
    # its last event in the file.
    kept = kept[np.argsort(frames[kept], kind="stable")]
    unique, starts, counts = np.unique(
        frames[kept], return_index=True, return_counts=True
    )
    slot = np.minimum(np.searchsorted(unique, feature_frames), len(unique) - 1)
    found = unique[slot] == feature_frames
    positions[found] = kept[starts + counts - 1][slot[found]]
    matches[found] = counts[slot[found]]
    return positions, matches


@dataclass(frozen=True)
class RowEvents:
    """The event of a label file that labels each row, one value per row.

    Attributes:
        positions: The position in the file of the row's event, ``-1`` for none.
            A dense file's position is the row's frame.
        matches: The count of events matching the row. A row with ``matches``
            of 2 or more takes the last of them.
        labels: The row's label: its event's label, or, for a row with no
            event, *default_label* when given and otherwise the file's
            background class (:func:`label_background_id`) for an event file and
            :data:`UNLABELED` for a frame outside a dense file. Label controls
            are not applied.
    """

    positions: np.ndarray
    matches: np.ndarray
    labels: np.ndarray


def revision_rows_without_ids(path: RevisionLabels) -> ValueError:
    """The refusal of rows that carry no ids for an entry of a behavior revision.

    A caller that finds *path*'s rows without ids raises the result.
    """
    return ValueError(
        f"{path}: the rows carry no ids. A behavior revision labels individuals "
        "and pairs, so each row needs its ids (an `id` column, or `id1` and "
        "`id2`); a row without them would read unlabeled."
    )


def _require_own_level_rows(
    path: RevisionLabels,
    individual_filter: "Tuple[int, int] | np.ndarray | None",
    default_label: int | None,
) -> None:
    """Refuse what an entry of a revision cannot label by its own level.

    Raises:
        ValueError: A ``default_label`` is given, which an unmatched row of a
            revision is not a frame without the behavior for; or the rows carry no
            ids, which would read unlabeled on every row.
    """
    if default_label is not None:
        raise ValueError(
            f"{path}: default_label is {default_label}, which a behavior revision "
            "takes no value for: a row that no event of its own ids labels is "
            "unlabeled, not a frame without the behavior. Leave `default_label` unset."
        )
    if individual_filter is None:
        raise revision_rows_without_ids(path)


def _row_events(
    path: LabelInput,
    feature_frames: np.ndarray,
    individual_filter: "Tuple[int, int] | np.ndarray | None",
    *,
    default_label: int | None,
    deduplicate_symmetric: bool,
    reader: str,
) -> RowEvents:
    """The event labeling each frame of *feature_frames* in the file at *path*.

    :func:`load_labels_for_feature_frames` documents the arguments. *reader*
    names the public function a ``segments_v1`` file is refused for.
    """
    if isinstance(path, RevisionLabels):
        _require_own_level_rows(path, individual_filter, default_label)
    events = _read_label_events(path, reader)
    if not events.dense:
        if individual_filter is not None:
            row_ids = _rows_of_filter(individual_filter, len(feature_frames))
            positions, matches = events_matcher(path)(
                feature_frames, row_ids, events.frames, events.individual_ids
            )
        else:
            if deduplicate_symmetric:
                _refuse_dropped_directed_pairs(path, events)
            positions, matches = _frame_events(
                feature_frames,
                events.frames,
                events.individual_ids,
                deduplicate_symmetric=deduplicate_symmetric,
            )
        matched = positions >= 0
        labels = np.empty(len(feature_frames), dtype=np.int64)
        labels[matched] = events.labels[positions[matched]]
        if not matched.all():
            labels[~matched] = (
                label_file_background(path) if default_label is None else default_label
            )
        return RowEvents(positions=positions, matches=matches, labels=labels)

    dense = events.labels
    # Every frame inside a dense file is labeled, so a frame outside it is
    # outside the annotation.
    inside = (feature_frames >= 0) & (feature_frames < len(dense))
    positions = np.where(inside, feature_frames, -1).astype(np.int64)
    labels = np.full(
        len(feature_frames),
        UNLABELED if default_label is None else default_label,
        dtype=np.int64,
    )
    labels[inside] = dense[feature_frames[inside]]
    return RowEvents(
        positions=positions, matches=inside.astype(np.int64), labels=labels
    )


def label_file_background(path: "str | LabelInput") -> int:
    """The class a frame no event of the label file at *path* covers takes.

    :func:`label_background_id` for an event file, and :data:`UNLABELED` for a dense
    file, whose frames are all labeled and whose outside is unannotated.
    """
    source = label_input(path)
    arrays = open_label_arrays(source, allow_pickle=True)
    if detect_label_format(arrays) == "individual_pair_v1":
        return label_background_id(_payload_path(source), arrays)
    return UNLABELED


def label_format_of(source: "str | LabelInput", *, allow_pickle: bool) -> str:
    """The ``label_format`` of a label file or of one entry of a revision.

    Reads the one key a file records, or the arrays the heuristic needs when it
    records none, so a dense file is not decompressed for its format. An entry of a
    revision states its format.

    Args:
        source: The ``.npz`` path, or an entry of a revision.
        allow_pickle: Whether an object array of the file may be unpickled, as for
            ``np.load``.
    """
    opened = label_input(source)
    if isinstance(opened, RevisionLabels):
        return opened.label_format
    return detect_label_format(open_label_arrays(opened, allow_pickle=allow_pickle))


def detect_label_format(npz_data: Mapping[str, object]) -> str:
    """
    Detect the label format from an NPZ file's contents.

    Args:
        npz_data: Loaded NPZ data (from np.load())

    Returns:
        The file's ``label_format`` when it records one, such as ``"segments_v1"``
        or ``"multi_label_v1"``. Otherwise ``"individual_pair_v1"`` or ``"dense"``
        by the arrays it holds, else ``"unknown"``.

    Examples:
        >>> with np.load("labels.npz", allow_pickle=True) as npz:
        ...     fmt = detect_label_format(npz)
    """
    # Check for explicit label_format key
    if "label_format" in npz_data:
        fmt = str(npz_data["label_format"])
        if fmt:
            return fmt

    # Heuristic detection based on keys present
    keys = set(npz_data.keys())

    # individual_pair_v1: has frames, labels, individual_ids arrays
    if {"frames", "labels", "individual_ids"}.issubset(keys):
        return "individual_pair_v1"

    # Dense format: just has labels array (and it's likely 1D with length = n_frames)
    if "labels" in keys:
        labels = np.asarray(npz_data["labels"])
        # If labels is 1D and there's no frames array, assume dense
        if labels.ndim == 1 and "frames" not in keys:
            return "dense"

    return "unknown"


def place_label_payload(
    payload: Mapping[str, object],
    *,
    first_frame: int,
    sequence_start: int | str,
    entry: str,
) -> Mapping[str, object]:
    """Return one sequence's converted labels on its recording's frame axis.

    An ``individual_pair_v1`` payload names its events by frame, and its
    ``frames`` array gains *first_frame*, and a ``multi_label_v1`` payload's
    ``seg_*_frame`` and ``scored_*_frame`` arrays gain it. A dense payload is
    indexed by position from the sequence's first frame, which is frame
    *sequence_start* of the recording. It is refused for a sequence that starts
    past frame 0, and for a sequence of unknown start. Any other format is
    returned as it is at *first_frame* 0 and refused at another.

    Args:
        payload: The ``.npz`` contents a label converter returned.
        first_frame: The frames that the payload's events move by.
        sequence_start: The sequence's first frame on its recording's frame
            axis, or why it has none.
        entry: The entry's token, which a refusal names.

    Returns:
        The placed payload, or *payload* itself when nothing moves.

    Raises:
        ValueError: If a dense payload belongs to a sequence that does not start
            at frame 0 of its recording, or a payload of a format other than
            ``individual_pair_v1`` and ``multi_label_v1`` would move.
    """
    label_format = detect_label_format(dict(payload))
    if label_format == "dense" and sequence_start != 0:
        start = (
            f"starts at frame {sequence_start} of its recording"
            if isinstance(sequence_start, int)
            else f"lacks a known first frame on its recording ({sequence_start})"
        )
        msg = (
            f"labels of {entry!r} are dense, one label per position from the "
            f"sequence's first frame, and the sequence {start}. Convert them as "
            "individual_pair_v1 events, which name their frames."
        )
        raise ValueError(msg)
    if first_frame == 0:
        return payload
    if label_format == MULTI_LABEL_FORMAT:
        return _moved(payload, MULTI_LABEL_FRAME_KEYS, first_frame)
    if label_format != "individual_pair_v1":
        msg = (
            f"labels of {entry!r} are {label_format!r}, and only "
            f"individual_pair_v1 and {MULTI_LABEL_FORMAT} labels can be moved "
            f"onto a recording's frame axis, here by {first_frame} frames."
        )
        raise ValueError(msg)
    return _moved(payload, ("frames",), first_frame)


def _moved(
    payload: Mapping[str, object], keys: tuple[str, ...], first_frame: int
) -> Mapping[str, object]:
    """*payload* with each frame array of *keys* moved by *first_frame*."""
    placed = dict(payload)
    for key in keys:
        placed[key] = np.asarray(payload[key], dtype=np.int64) + first_frame
    return placed


def expand_labels_to_dense(
    frames: np.ndarray,
    labels: np.ndarray,
    individual_ids: Optional[np.ndarray] = None,
    n_frames: Optional[int] = None,
    default_label: int | None = None,
    individual_filter: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """
    Expand sparse event-based labels to a dense per-frame array.

    Converts from individual_pair_v1 format (sparse events) to a dense array
    where labels[i] is the label at frame i.

    Args:
        frames: 1D array of frame indices for each event, shape (n_events,)
        labels: 1D array of label IDs for each event, shape (n_events,)
        individual_ids: 2D array of [id1, id2] for each event, shape (n_events, 2).
            If provided with individual_filter, only events matching the filter
            are included.
        n_frames: Total number of frames in the dense output. If None, uses max(frames)
            + 1.
        default_label: Label value for frames without events. ``None`` (the default)
            means :data:`UNLABELED`: there is no file here to say what the background
            is.
        individual_filter: If provided, only include events where individual_ids matches
            this pair. For symmetric behaviors, you may want to filter for a specific
            direction. Use (-1, -1) for scene-level labels, (id, -1) for individual
            labels.

    Returns:
        Dense 1D array of shape (n_frames,) where output[i] is the label at frame i.
        If multiple events occur at the same frame, the last one wins.

    Examples:
        >>> frames = np.array([10, 11, 12, 50, 51])
        >>> labels = np.array([1, 1, 1, 2, 2])
        >>> dense = expand_labels_to_dense(frames, labels, n_frames=100)
        >>> dense[10:13]  # [1, 1, 1]
        >>> dense[0]      # -1 (UNLABELED)

        With individual filtering:
        >>> individual_ids = np.array([[0, 1], [0, 1], [0, 1], [1, 0], [1, 0]])
        >>> dense_01 = expand_labels_to_dense(frames, labels, individual_ids,
        ...                                    individual_filter=(0, 1))
        >>> # Only includes events where individual_ids == [0, 1]
    """
    if default_label is None:
        default_label = UNLABELED
    frames = np.asarray(frames, dtype=np.int64).ravel()
    labels = np.asarray(labels, dtype=np.int64).ravel()

    if frames.shape[0] != labels.shape[0]:
        raise ValueError(
            f"frames and labels must have same length, got {frames.shape[0]} vs {labels.shape[0]}"
        )

    if frames.shape[0] == 0:
        return np.full(n_frames or 1, default_label, dtype=np.int64)

    # Apply individual filter if specified
    if individual_filter is not None and individual_ids is not None:
        individual_ids = np.asarray(individual_ids)
        if individual_ids.ndim == 1:
            individual_ids = individual_ids.reshape(-1, 2)

        id1, id2 = individual_filter
        mask = (individual_ids[:, 0] == id1) & (individual_ids[:, 1] == id2)
        frames = frames[mask]
        labels = labels[mask]

    # Determine output size
    if n_frames is None:
        n_frames = int(frames.max()) + 1 if frames.size > 0 else 1

    # Create dense array with default label
    dense = np.full(n_frames, default_label, dtype=np.int64)

    # Fill in labeled frames (last event wins if duplicates)
    valid_mask = (frames >= 0) & (frames < n_frames)
    dense[frames[valid_mask]] = labels[valid_mask]

    return dense


def load_labels_auto(
    path: "str | LabelInput",
    n_frames: Optional[int] = None,
    default_label: int | None = None,
    individual_filter: Optional[Tuple[int, int]] = None,
    return_format: str = "dense",
    allow_pickle: bool = True,
) -> np.ndarray:
    """
    Load labels from NPZ file, auto-detecting format and converting as needed.

    Supports both dense (legacy) and individual_pair_v1 (sparse) formats. A
    ``segments_v1`` or ``multi_label_v1`` file holds no label per frame and is
    refused.

    Args:
        path: Path to the NPZ label file, or one entry of a behavior revision
        n_frames: For sparse formats, the total number of frames to expand to.
            If None, uses max(frames) + 1 from the file.
        default_label: Label for frames without an event when expanding sparse to dense.
            ``None`` (the default) takes the file's background class
            (:func:`label_background_id`), which is :data:`UNLABELED` for a file
            with none. Ignored for a dense file, which labels every frame.
        individual_filter: For individual_pair_v1 format, filter to specific
            individual pair
        return_format: Output format: "dense" returns per-frame array, "sparse" returns
            (frames, labels, individual_ids) tuple for individual_pair_v1
        allow_pickle: Whether an object array in the file may be unpickled. A reader
            acting for someone other than the file's author passes False, and a file
            that needs unpickling then raises ValueError.

    Returns:
        If return_format="dense": 1D array of shape (n_frames,)
        If return_format="sparse": tuple of (frames, labels, individual_ids)

    Raises:
        MultiLabelRefused: The file is ``multi_label_v1``.
        SegmentsOnlyLabels: The file is ``segments_v1``.

    Examples:
        >>> labels = load_labels_auto("behavior/hex_03.npz")
        >>> labels.shape  # (n_frames,)

        >>> frames, labels, ids = load_labels_auto("behavior/hex_03.npz",
        ...                                         return_format="sparse")
    """
    source = label_input(path)
    npz = open_label_arrays(source, allow_pickle=allow_pickle)
    fmt = detect_label_format(npz)
    refuse_multi_label(fmt, source, "load_labels_auto")

    if fmt == "individual_pair_v1":
        frames = np.asarray(npz["frames"], dtype=np.int64).ravel()
        labels = labels_of(npz, source)
        individual_ids = np.asarray(npz["individual_ids"])
        if individual_ids.ndim == 1:
            individual_ids = individual_ids.reshape(-1, 2)

        if return_format == "sparse":
            return frames, labels, individual_ids

        # Expand to dense. The background is read only if a frame needs it,
        # so a file every frame of which is an event never warns.
        dense = expand_labels_to_dense(
            frames,
            labels,
            individual_ids,
            n_frames=n_frames,
            default_label=_NO_MATCH if default_label is None else default_label,
            individual_filter=individual_filter,
        )
        unmatched = dense == _NO_MATCH
        if unmatched.any():
            dense[unmatched] = label_background_id(_payload_path(source), npz)
        return dense

    elif fmt == "dense" or "labels" in npz:
        labels = labels_of(npz, source)

        if return_format == "sparse":
            # Convert dense to sparse format
            frames = np.arange(len(labels), dtype=np.int64)
            individual_ids = np.full((len(labels), 2), -1, dtype=np.int64)
            return frames, labels, individual_ids

        return labels

    else:
        refuse_segments_only(fmt, _payload_path(source), "load_labels_auto")
        raise ValueError(f"Cannot load labels from {source}: unknown format '{fmt}'")


def load_labels_for_feature_frames(
    path: "str | LabelInput",
    feature_frames: np.ndarray,
    default_label: int | None = None,
    deduplicate_symmetric: bool = True,
    individual_filter: "Tuple[int, int] | np.ndarray | None" = None,
) -> np.ndarray:
    """
    Load labels from NPZ file and align to specific feature frame indices.

    This is the key function for aligning sparse event-based labels (like
    individual_pair_v1 format) with row-indexed feature data. Rather than
    expanding to a full dense array, it looks up the label for each
    specific frame in feature_frames.

    Args:
        path: Path to the NPZ label file, or one entry of a behavior revision, which
            matches each row to the events of its own ids alone and refuses a
            ``default_label`` and rows without ids (``individual_filter`` unset)
        feature_frames: 1D array of frame indices from the feature data. Each element
            specifies which video frame that feature row corresponds to.
            The output will have one label per element in feature_frames.
        default_label: Label for rows no event matches. ``None`` (the default) takes the
            file's background class (:func:`label_background_id`), read only when
            some row is unmatched, which is :data:`UNLABELED` for a file with none.
            For a dense file, a frame outside the file is :data:`UNLABELED`: every
            frame inside it is labeled, so one outside is outside the annotation.
        deduplicate_symmetric: For individual_pair_v1 format with symmetric storage
            (both [i,j] and [j,i] stored), deduplicate by keeping only id1 <= id2 pair
            events. An event with a ``-1`` side is kept. Ignored when individual_filter
            is set (filtering is more specific). Rows without ids over a file that
            holds such an event with no mirrored one at its frame are refused, because
            the deduplication would drop the event and its frame would read unlabeled;
            ``False`` keeps every event and reads them.
        individual_filter: For individual_pair_v1 format, the individuals of each row:
            an array of shape ``(len(feature_frames), 2)`` gives each row's
            ``(id1, id2)``, and a tuple is the same pair for every row. An event
            ``(e1, e2)`` labels a row ``(r1, r2)`` at its frame when each id equals the
            row's or either side is ``-1``, so a scene event labels every row, an
            individual event ``(i, -1)`` every row focal on ``i``, and a pair event only
            the row of its direction. The last matching event wins. When set,
            deduplicate_symmetric is skipped. A dense file ignores it.

    Returns:
        1D array of labels with shape (len(feature_frames),).
        labels[i] is the label for frame feature_frames[i].

    Examples:
        >>> # Feature data has 1000 rows covering frames 5000-6000
        >>> feature_frames = np.array([5000, 5001, 5002, ...])  # from parquet
        >>> labels = load_labels_for_feature_frames("behavior.npz", feature_frames)
        >>> labels.shape  # (1000,) - one label per feature row

    Notes:
        This function solves the frame coordinate alignment problem that occurs
        when:
        - Behavior labels are stored with original video frame indices (e.g.,
          15002-65927)
        - Feature data is row-indexed (0, 1, 2, ...) but each row corresponds to
          a specific video frame stored in a 'frame' column
        - The feature frame range may not fully overlap with labeled frames

        For frames without labeled events, the background is returned (see
        ``default_label``). For frames with multiple labeled events, the last one
        wins.
    """
    return _row_events(
        label_input(path),
        np.asarray(feature_frames, dtype=np.int64).ravel(),
        individual_filter,
        default_label=default_label,
        deduplicate_symmetric=deduplicate_symmetric,
        reader="load_labels_for_feature_frames",
    ).labels


def events_for_frames(
    path: "str | LabelInput",
    feature_frames: np.ndarray,
    individual_filter: "Tuple[int, int] | np.ndarray | None" = None,
) -> RowEvents:
    """The event labeling each row, by the rule of :func:`load_labels_for_feature_frames`.

    A row with individuals takes the last event matching them, and a row without
    takes the last event of its frame once reverse pair events are dropped, and is
    refused when a pair event has no mirrored one to stand for it. A
    reader gathers any other per-event column from ``positions``, so a row's
    label and that column come from one event. A dense file gives each frame
    inside it its own position and a count of 1.

    Args:
        path: The ``.npz`` label file, or one entry of a behavior revision.
        feature_frames: The frame of each row.
        individual_filter: Each row's ``(id1, id2)``, or one pair for every row,
            as :func:`load_labels_for_feature_frames` takes it. ``None`` matches
            by frame alone.

    Returns:
        The rows' event positions, match counts and labels. An unmatched row
        of an event file takes the file's background class, and a frame outside
        a dense file is :data:`UNLABELED`. Label controls are not applied.

    Raises:
        SegmentsOnlyLabels: The file is ``segments_v1``, which holds no frames.
        MultiLabelRefused: The file is ``multi_label_v1``, which a labels source reads.
        ValueError: The file is of no known label format, its ``labels`` have more than
            one dimension, or *individual_filter* is unset and a pair event is stored in
            one direction alone, with its first id the larger.
    """
    return _row_events(
        label_input(path),
        np.asarray(feature_frames, dtype=np.int64).ravel(),
        individual_filter,
        default_label=None,
        deduplicate_symmetric=True,
        reader="events_for_frames",
    )


@dataclass(frozen=True)
class LabelEvents:
    """The events of a label file, in file order.

    Attributes:
        frames: The frame of each event.
        labels: The class of each event, before label controls.
        individual_ids: The ``(id1, id2)`` of each event, shape ``(n, 2)``. ``-1``
            is a wildcard: ``(i, -1)`` labels an individual and ``(-1, -1)`` the
            scene.
        dense: Whether the file is dense, one event per frame from frame 0.
    """

    frames: np.ndarray
    labels: np.ndarray
    individual_ids: np.ndarray
    dense: bool = False


def label_events(path: "str | LabelInput") -> LabelEvents:
    """The events of the label file at *path*, as the file states them.

    A dense file is one scene event per frame it holds, labeled with the frame's
    class, so a frame the file labels :data:`UNLABELED` is an event of that class.

    Args:
        path: The ``.npz`` label file, or one entry of a behavior revision.

    Returns:
        The file's events (:class:`LabelEvents`).

    Raises:
        SegmentsOnlyLabels: The file is ``segments_v1``, which holds no frames.
        MultiLabelRefused: The file is ``multi_label_v1``, which a labels source reads.
        ValueError: The file is of no known label format, or its ``labels`` array has
            more than one dimension.
    """
    return _read_label_events(label_input(path), "label_events")


def _read_label_events(path: LabelInput, reader: str) -> LabelEvents:
    """The events of the label file at *path*, or of one entry of a revision.

    Refuses ``segments_v1`` and ``multi_label_v1``, naming *reader*.
    """
    npz = open_label_arrays(path, allow_pickle=True)
    fmt = detect_label_format(npz)
    refuse_multi_label(fmt, path, reader)
    if fmt == "individual_pair_v1":
        return LabelEvents(
            frames=np.asarray(npz["frames"], dtype=np.int64).ravel(),
            labels=labels_of(npz, path),
            individual_ids=_event_ids(npz),
        )
    if "labels" in _npz_keys(npz):
        dense = labels_of(npz, path)
        return LabelEvents(
            frames=np.arange(len(dense), dtype=np.int64),
            labels=dense,
            individual_ids=np.full((len(dense), 2), -1, dtype=np.int64),
            dense=True,
        )
    refuse_segments_only(fmt, _payload_path(path), reader)
    raise ValueError(f"Cannot load labels from {path}: unknown format '{fmt}'")


def chunk_sequence(
    df: pd.DataFrame,
    time_chunk_sec: float | None = None,
    frame_chunk: int | None = None,
):
    """
    Yield (chunk_id, df_chunk, meta) from a per-sequence DataFrame.
    If time_chunk_sec is provided and 'time' exists, chunk by time.
    Else if frame_chunk is provided and 'frame' exists, chunk by frame.
    Else yield the whole sequence as a single chunk.
    meta contains start/end frame/time if available.
    """
    frame_key = "frame" if "frame" in df.columns else None
    time_key = "time" if "time" in df.columns else None

    if time_chunk_sec and time_key in df.columns:
        starts = np.arange(
            df[time_key].min(), df[time_key].max() + time_chunk_sec, time_chunk_sec
        )
        for idx, start in enumerate(starts):
            end = start + time_chunk_sec
            mask = (df[time_key] >= start) & (df[time_key] < end)
            sub = df[mask]
            if sub.empty:
                continue
            yield (
                idx,
                sub,
                {
                    "start_time": float(start),
                    "end_time": float(end),
                    "start_frame": int(sub[frame_key].iloc[0]) if frame_key else None,
                    "end_frame": int(sub[frame_key].iloc[-1]) if frame_key else None,
                },
            )
    elif frame_chunk and frame_key in df.columns:
        frames = df[frame_key].to_numpy()
        start_frame = frames.min()
        end_frame = frames.max()
        for idx, start in enumerate(
            range(start_frame, end_frame + 1, int(frame_chunk))
        ):
            end = start + int(frame_chunk)
            mask = (df[frame_key] >= start) & (df[frame_key] < end)
            sub = df[mask]
            if sub.empty:
                continue
            yield (
                idx,
                sub,
                {
                    "start_frame": int(start),
                    "end_frame": int(end),
                    "start_time": float(sub[time_key].iloc[0]) if time_key else None,
                    "end_time": float(sub[time_key].iloc[-1]) if time_key else None,
                },
            )
    else:
        meta = {}
        if frame_key:
            meta["start_frame"] = int(df[frame_key].iloc[0])
            meta["end_frame"] = int(df[frame_key].iloc[-1])
        if time_key:
            meta["start_time"] = float(df[time_key].iloc[0])
            meta["end_time"] = float(df[time_key].iloc[-1])
        yield 0, df, meta


# =============================================================================
# Time/Frame Range Filtering
# =============================================================================


def filter_time_range(
    df: pd.DataFrame,
    filter_start_frame: Optional[int] = None,
    filter_end_frame: Optional[int] = None,
    filter_start_time: Optional[float] = None,
    filter_end_time: Optional[float] = None,
    frame_col: str = "frame",
    time_col: str = "time",
) -> pd.DataFrame:
    """
    Filter DataFrame to a time/frame range.

    Args:
        df: Input DataFrame with frame and/or time columns
        filter_start_frame: Discard frames < this value
        filter_end_frame: Discard frames >= this value
        filter_start_time: Discard rows where time < this value (seconds)
        filter_end_time: Discard rows where time >= this value (seconds)
        frame_col: Name of the frame column
        time_col: Name of the time column

    Returns:
        Filtered DataFrame with index reset
    """
    if df is None or df.empty:
        return df if df is not None else pd.DataFrame()

    mask = pd.Series(True, index=df.index)

    if filter_start_frame is not None and frame_col in df.columns:
        mask &= df[frame_col] >= filter_start_frame
    if filter_end_frame is not None and frame_col in df.columns:
        mask &= df[frame_col] < filter_end_frame
    if filter_start_time is not None and time_col in df.columns:
        mask &= df[time_col] >= filter_start_time
    if filter_end_time is not None and time_col in df.columns:
        mask &= df[time_col] < filter_end_time

    return df.loc[mask].reset_index(drop=True)


# =============================================================================
# Hierarchical Naming Helpers
#
# These derive structure by parsing the `__`-delimited group/sequence names.
# They are *legacy convenience* for datasets that encode factors in names. The
# canonical, redefinable way to group/categorize sequences is tags (owned by
# mosaic-api), resolved to an explicit subset via
# run_feature(scope=Scope(entries=...)).
# =============================================================================


def parse_compound_name(name: str, separator: str = "__") -> list[str]:
    """
    Split a compound hierarchical name into its components.

    Supports arbitrary depths (2, 3, 4+ levels).

    Args:
        name: Compound name like "individual_01__speed_3__loop_1"
        separator: The separator between hierarchy levels

    Returns:
        List of components, e.g. ["individual_01", "speed_3", "loop_1"]

    Examples:
        >>> parse_compound_name("individual_01__speed_3__loop_1")
        ['individual_01', 'speed_3', 'loop_1']

        >>> parse_compound_name("arena_1__day_015__hour_14")
        ['arena_1', 'day_015', 'hour_14']

        >>> parse_compound_name("simple_name")
        ['simple_name']
    """
    if not name:
        return []
    return name.split(separator)


def build_compound_name(*parts: str, separator: str = "__") -> str:
    """
    Join hierarchy components into a compound name.

    Supports any number of parts.

    Args:
        *parts: Hierarchy components to join, e.g. "individual_01", "speed_3", "loop_1"
        separator: The separator between hierarchy levels

    Returns:
        Compound name, e.g. "individual_01__speed_3__loop_1"

    Examples:
        >>> build_compound_name("individual_01", "speed_3", "loop_1")
        'individual_01__speed_3__loop_1'

        >>> build_compound_name("arena_1", "day_015", "hour_14")
        'arena_1__day_015__hour_14'

        >>> build_compound_name("single")
        'single'
    """
    # Filter out None and empty strings
    valid_parts = [p for p in parts if p]
    return separator.join(valid_parts)


def parse_hierarchy(
    group: str,
    sequence: str,
    level_names: list[str],
    separator: str = "__",
) -> dict[str, str | None]:
    """
    Parse group and sequence into named hierarchy levels.

    The full hierarchy is constructed by concatenating group and sequence
    components, then mapping them to the provided level names.

    Args:
        group: The group name. A group written now is one level, as
            :func:`~mosaic.core.entry.validate_group_name` refuses ``__``; an older
            group may be compound, e.g. "experiment_A__arena_1"
        sequence: The sequence name (may be compound, e.g. "day_015__hour_14")
        level_names: Names for each hierarchy level, e.g. ["experiment", "arena", "day",
            "hour"]
        separator: The separator between hierarchy levels

    Returns:
        Dictionary mapping level names to values. Missing levels are None.

    Examples:
        >>> parse_hierarchy("individual_01", "speed_3__loop_1",
        ...                 level_names=["individual", "speed", "loop"])
        {'individual': 'individual_01', 'speed': 'speed_3', 'loop': 'loop_1'}

        >>> parse_hierarchy("experiment_A__arena_1", "day_015__hour_14",
        ...                 level_names=["experiment", "arena", "day", "hour"])
        {'experiment': 'experiment_A', 'arena': 'arena_1', 'day': 'day_015', 'hour':
        'hour_14'}

        >>> # Handles fewer parts than names (missing levels are None)
        >>> parse_hierarchy("individual_01", "loop_1", level_names=["individual", "speed", "loop"])
        {'individual': 'individual_01', 'speed': 'loop_1', 'loop': None}
    """
    # Combine group and sequence parts
    group_parts = parse_compound_name(group, separator) if group else []
    seq_parts = parse_compound_name(sequence, separator) if sequence else []
    all_parts = group_parts + seq_parts

    # Map to level names
    result = {}
    for i, name in enumerate(level_names):
        result[name] = all_parts[i] if i < len(all_parts) else None

    return result


def ensure_text_column(df: pd.DataFrame, column: str, fill: str = "") -> pd.DataFrame:
    """Make sure df[column] exists with object/string dtype so string assignments won't raise warnings."""
    if column not in df.columns:
        df[column] = fill
    else:
        if df[column].dtype != object:
            df[column] = df[column].astype(object)
        if fill is not None:
            df.loc[df[column].isna(), column] = fill
    return df
