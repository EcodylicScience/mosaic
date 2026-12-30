"""Converted label and prediction files and their index rows, written as a converter
writes them, the label converters the conversion tests register, and raw predictions
tables scanned as a labels source.

A label file is ``individual_pair_v1``: one row per ``(frame, id1, id2, label)``
event, a segments-only file is ``segments_v1``, and a file of bouts and scored ranges of
several behaviors is ``multi_label_v1``. The default vocabulary is
CalMS21's, whose every class is a behavior, so the default ``background_id`` is
``-1``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Annotated, ClassVar, Final, override

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from mosaic.core.dataset import Dataset
from mosaic.core.helpers import make_entry_key
from mosaic.core.label_converter import (
    ClockedLabelConverter,
    LabelConverter,
    LabelConvertParams,
    LabelEntry,
    TrackClock,
)
from mosaic.core.label_intervals import SEGMENTS_FORMAT, LabelSegments
from mosaic.core.multi_label import MULTI_LABEL_FORMAT, MultiLabelFile
from mosaic.core.params import Declared
from mosaic.core.pipeline.labels_index import write_labels_row
from mosaic.core.pipeline.labels_source import (
    LabelsTerms,
    ResolvedLabelsSource,
    labels_terms,
    resolve_labels_sources,
)
from mosaic.core.pipeline.types import (
    DependencyLookup,
    Feature,
    LabelsSource,
)

CALMS21_NAMES: tuple[str, ...] = ("attack", "investigation", "mount", "other")
"""The CalMS21 behavior vocabulary, ids 0 to 3."""

LABELS_VARIANT = "convert-labels-calms21_npy.0.3-aaaaaaaaaa"
"""The labels variant :func:`add_labels` files its tables under."""

Event = tuple[int, int, int, int]
"""One label event: ``(frame, id1, id2, label)``."""

LISTED_FRAMES: tuple[int, ...] = (0, 3)
"""The event frames :class:`ListedEntries` gives each entry it lists."""


def write_sparse_labels(
    path: Path,
    events: Sequence[Event],
    *,
    names: Sequence[str] = CALMS21_NAMES,
    background_id: int | None = -1,
) -> Path:
    """Write an ``individual_pair_v1`` file of *events* at *path*.

    Args:
        path: The ``.npz`` to write. Its directory is created.
        events: The events, in file order.
        names: The vocabulary, ids ``0..len(names) - 1``.
        background_id: The class a frame without an event means. ``None``
            leaves the key out, as a file written before it existed did.

    Returns:
        *path*.
    """
    payload: dict[str, np.ndarray] = {
        "label_format": np.array("individual_pair_v1"),
        "frames": np.array([e[0] for e in events], dtype=np.int64),
        "individual_ids": np.array(
            [[e[1], e[2]] for e in events], dtype=np.int64
        ).reshape(-1, 2),
        "labels": np.array([e[3] for e in events], dtype=np.int64),
        "label_ids": np.arange(len(names), dtype=np.int32),
        "label_names": np.array(list(names), dtype=object),
    }
    if background_id is not None:
        payload["background_id"] = np.array(background_id, dtype=np.int32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, allow_pickle=True, **payload)
    return path


def labels_terms_of(
    ds: Dataset, feature: Feature, labels_run_id: str | None = None
) -> LabelsTerms:
    """The ``_labels`` variants and ``_labels_content`` digests of *feature*'s run."""
    resolved = resolve_labels_sources(ds, feature, labels_run_id=labels_run_id)
    return labels_terms(resolved.values())


def labels_source_of(
    ds: Dataset, field: str, source: LabelsSource[str], lookup: DependencyLookup
) -> ResolvedLabelsSource:
    """A resolution of *source* whose rows name the files of *lookup*, as a resolver answers."""
    rows = pd.DataFrame(
        {
            "group": [group for group, _ in lookup],
            "sequence": [sequence for _, sequence in lookup],
            "abs_path": [str(path) for path in lookup.values()],
        }
    )
    return ResolvedLabelsSource(
        field=field,
        source=source,
        variants=(),
        content=None,
        rows=rows,
        dataset=ds,
    )


def add_labels(
    ds: Dataset,
    group: str,
    sequence: str,
    events: Sequence[Event],
    *,
    background_id: int | None = -1,
    run_id: str = LABELS_VARIANT,
    label_kind: str = "behavior",
    source: Path | str = "",
    consumed_source_roots: Sequence[str] = (),
) -> Path:
    """Write the labels of one entry and their index row.

    Args:
        ds: The dataset.
        group: The entry's group.
        sequence: The entry's sequence.
        events: The entry's events.
        background_id: As :func:`write_sparse_labels` takes it.
        run_id: The labels variant the table is filed under.
        label_kind: The kind the table is filed under.
        source: The raw file the row records the labels as converted from.
        consumed_source_roots: The roots the row records the labels as read
            from.

    Returns:
        The written file.
    """
    path = write_sparse_labels(
        ds.get_root("labels")
        / label_kind
        / run_id
        / f"{make_entry_key(group, sequence)}.npz",
        events,
        background_id=background_id,
    )
    write_labels_row(
        ds,
        run_id=run_id,
        group=group,
        sequence=sequence,
        out_path=path,
        producer="convert-labels-calms21_npy",
        label_kind=label_kind,
        label_format="individual_pair_v1",
        n_frames=len(events),
        label_ids=",".join(str(index) for index in range(len(CALMS21_NAMES))),
        label_names=",".join(CALMS21_NAMES),
        source=source,
        consumed_source_roots=consumed_source_roots,
    )
    return path


def add_alternating_labels(
    ds: Dataset,
    variant: str,
    frames: Mapping[tuple[str, str], int],
    *,
    first_class: int,
    label_kind: str = "behavior",
) -> None:
    """Label every entry of *frames* under *variant*, alternating two classes.

    Frame ``f`` of each entry is labeled ``first_class + f % 2`` for the pair
    ``(0, 1)``, so the variants of one entry differ in the classes they hold.

    Args:
        ds: The dataset.
        variant: The labels variant the tables are filed under.
        frames: Each entry and its frame count.
        first_class: The class of the first frame.
        label_kind: The kind the tables are filed under.
    """
    for (group, sequence), count in frames.items():
        events = [(frame, 0, 1, first_class + frame % 2) for frame in range(count)]
        _ = add_labels(
            ds, group, sequence, events, run_id=variant, label_kind=label_kind
        )


def write_segments_only_labels(
    path: Path, segments: LabelSegments, *, names: Sequence[str]
) -> Path:
    """Write a ``segments_v1`` file of *segments* at *path*.

    The file contains the segment sidecar, ``label_ids`` ``0..len(names) - 1``,
    ``label_names`` and ``background_id`` ``-1``, without a dense or event array.

    Args:
        path: The ``.npz`` to write. Its directory is created.
        segments: The segments.
        names: The vocabulary, ids ``0..len(names) - 1``.

    Returns:
        *path*.
    """
    payload: dict[str, np.ndarray] = {
        "label_format": np.array(SEGMENTS_FORMAT),
        **segments.to_payload(),
        "label_ids": np.arange(len(names), dtype=np.int32),
        "label_names": np.array(list(names)),
        "background_id": np.array(-1, dtype=np.int32),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, allow_pickle=False, **payload)
    return path


def add_segments_only_labels(
    ds: Dataset,
    group: str,
    sequence: str,
    segments: LabelSegments,
    *,
    names: Sequence[str],
    run_id: str = LABELS_VARIANT,
    label_kind: str = "behavior",
) -> Path:
    """Write the segments-only labels of one entry and their index row.

    Args:
        ds: The dataset.
        group: The entry's group.
        sequence: The entry's sequence.
        segments: The entry's segments.
        names: The vocabulary, ids ``0..len(names) - 1``.
        run_id: The labels variant the file is filed under.
        label_kind: The kind the file is filed under.

    Returns:
        The written file.
    """
    path = write_segments_only_labels(
        ds.get_root("labels")
        / label_kind
        / run_id
        / f"{make_entry_key(group, sequence)}.npz",
        segments,
        names=names,
    )
    write_labels_row(
        ds,
        run_id=run_id,
        group=group,
        sequence=sequence,
        out_path=path,
        producer="convert-labels-calms21_npy",
        label_kind=label_kind,
        label_format=SEGMENTS_FORMAT,
        n_frames=int(segments.end_frame.max()) if len(segments) else 0,
        label_ids=",".join(str(index) for index in range(len(names))),
        label_names=",".join(names),
    )
    return path


Interval = tuple[int, int, int, int, int]
"""One bout or scored range: ``(individual, target, label id, start, end)``, the end
exclusive."""


def multi_label_payload(
    bouts: Sequence[Interval],
    scored: Sequence[Interval],
    *,
    names: Sequence[str],
    group: str,
    sequence: str,
) -> dict[str, NDArray[np.generic]]:
    """The arrays of a ``multi_label_v1`` file of *bouts* and *scored* ranges.

    Args:
        bouts: The bouts, in any order.
        scored: The scored ranges, in any order.
        names: The vocabulary, ids ``0..len(names) - 1``.
        group: The entry's group, which the file states.
        sequence: The entry's sequence, which the file states.

    Returns:
        The payload a converter returns and a file holds, validated and sorted.
    """

    def column(rows: Sequence[Interval], position: int) -> NDArray[np.int64]:
        return np.array([row[position] for row in rows], dtype=np.int64)

    return MultiLabelFile(
        group=group,
        sequence=sequence,
        label_ids=np.arange(len(names), dtype=np.int32),
        label_names=np.array(list(names), dtype=np.str_),
        seg_individual=column(bouts, 0),
        seg_target=column(bouts, 1),
        seg_label=column(bouts, 2).astype(np.int32),
        seg_start_frame=column(bouts, 3),
        seg_end_frame=column(bouts, 4),
        scored_individual=column(scored, 0),
        scored_target=column(scored, 1),
        scored_label=column(scored, 2).astype(np.int32),
        scored_start_frame=column(scored, 3),
        scored_end_frame=column(scored, 4),
    ).to_payload()


def write_multi_label_labels(
    path: Path,
    bouts: Sequence[Interval],
    scored: Sequence[Interval],
    *,
    names: Sequence[str],
    group: str,
    sequence: str,
) -> Path:
    """Write a ``multi_label_v1`` file of *bouts* and *scored* ranges at *path*.

    Args:
        path: The ``.npz`` to write. Its directory is created.
        bouts: The bouts, in any order.
        scored: The scored ranges, in any order.
        names: The vocabulary, ids ``0..len(names) - 1``.
        group: The entry's group, which the file states.
        sequence: The entry's sequence, which the file states.

    Returns:
        *path*.
    """
    payload = multi_label_payload(
        bouts, scored, names=names, group=group, sequence=sequence
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, allow_pickle=False, **payload)
    return path


def add_multi_label_labels(
    ds: Dataset,
    group: str,
    sequence: str,
    bouts: Sequence[Interval],
    scored: Sequence[Interval],
    *,
    names: Sequence[str],
    run_id: str = LABELS_VARIANT,
    label_kind: str = "behavior",
) -> Path:
    """Write the ``multi_label_v1`` labels of one entry and their index row.

    Args:
        ds: The dataset.
        group: The entry's group.
        sequence: The entry's sequence.
        bouts: The entry's bouts.
        scored: The entry's scored ranges.
        names: The vocabulary, ids ``0..len(names) - 1``.
        run_id: The labels variant the file is filed under.
        label_kind: The kind the file is filed under.

    Returns:
        The written file.
    """
    path = write_multi_label_labels(
        ds.get_root("labels")
        / label_kind
        / run_id
        / f"{make_entry_key(group, sequence)}.npz",
        bouts,
        scored,
        names=names,
        group=group,
        sequence=sequence,
    )
    write_labels_row(
        ds,
        run_id=run_id,
        group=group,
        sequence=sequence,
        out_path=path,
        producer="convert-labels-calms21_npy",
        label_kind=label_kind,
        label_format=MULTI_LABEL_FORMAT,
        n_frames=max((row[4] for row in (*bouts, *scored)), default=0),
        label_ids=",".join(str(index) for index in range(len(names))),
        label_names=",".join(names),
    )
    return path


PREDICTIONS_VARIANT = "convert-labels-predictions_table.0.1-dddddddddd"
"""The labels variant :func:`add_predictions` files its tables under."""


def index_boris_labels(ds: Dataset, uploads: Path, *, observation: str = "obs") -> None:
    """Index a raw BORIS export of one bout of *observation*'s subject ``ant``.

    The file is ``boris.pkl`` under *uploads*, which this creates, and its one
    entry is ``("", "<observation>__ant")``.
    """
    uploads.mkdir()
    pd.DataFrame(
        {
            "Observation id": [observation],
            "Subject": ["ant"],
            "Behavior": ["approach"],
            "Behavior type": ["STATE"],
            "Start (s)": [0.2],
            "Stop (s)": [0.5],
            "FPS": [10.0],
        }
    ).to_pickle(uploads / "boris.pkl")
    ds.index_labels_raw([uploads], patterns=["*.pkl"], src_format="boris_pandas_pickle")


def write_predictions(
    path: Path,
    events: Sequence[Event],
    *,
    classes: Sequence[int] = (0, 1),
    probabilities: Sequence[Sequence[float]] | None = None,
    folds: Sequence[int] | None = None,
    blocks: Sequence[int] | None = None,
) -> Path:
    """Write a ``predictions`` file of *events* at *path*, as ``predictions_table`` writes one.

    Args:
        path: The ``.npz`` to write. Its directory is created.
        events: The events, in file order, each predicting its label.
        classes: The class ids, which name the probability columns.
        probabilities: One row per event, one column per class, or ``None``
            for a file without probabilities.
        folds: The fold of each event, ``-1`` in sample, or ``None`` for a
            file without folds.
        blocks: The block of each event beside *folds*, or ``None``.

    Returns:
        *path*.
    """
    payload: dict[str, np.ndarray] = {
        "label_format": np.array("individual_pair_v1"),
        "frames": np.array([e[0] for e in events], dtype=np.int64),
        "individual_ids": np.array(
            [[e[1], e[2]] for e in events], dtype=np.int32
        ).reshape(-1, 2),
        "labels": np.array([e[3] for e in events], dtype=np.int32),
        "label_ids": np.array(list(classes), dtype=np.int64),
        "label_names": np.array([str(c) for c in classes], dtype=object),
        "background_id": np.array(-1, dtype=np.int32),
    }
    if probabilities is not None:
        payload["pred_classes"] = np.array(list(classes), dtype=np.int64)
        payload["pred_probabilities"] = np.array(
            probabilities, dtype=np.float64
        ).reshape(len(events), len(classes))
    if folds is not None:
        payload["pred_fold"] = np.array(list(folds), dtype=np.int64)
    if blocks is not None:
        payload["pred_block"] = np.array(list(blocks), dtype=np.int64)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, allow_pickle=True, **payload)
    return path


def add_predictions(
    ds: Dataset,
    group: str,
    sequence: str,
    events: Sequence[Event],
    *,
    classes: Sequence[int] = (0, 1),
    probabilities: Sequence[Sequence[float]] | None = None,
    folds: Sequence[int] | None = None,
) -> Path:
    """Write the ``predictions`` file of one entry and its index row.

    Args:
        ds: The dataset.
        group: The entry's group.
        sequence: The entry's sequence.
        events: The entry's events.
        classes: As :func:`write_predictions` takes it.
        probabilities: As :func:`write_predictions` takes it.
        folds: As :func:`write_predictions` takes it.

    Returns:
        The written file.
    """
    path = write_predictions(
        ds.get_root("labels")
        / "predictions"
        / PREDICTIONS_VARIANT
        / f"{make_entry_key(group, sequence)}.npz",
        events,
        classes=classes,
        probabilities=probabilities,
        folds=folds,
    )
    write_labels_row(
        ds,
        run_id=PREDICTIONS_VARIANT,
        group=group,
        sequence=sequence,
        out_path=path,
        producer="convert-labels-predictions_table",
        label_kind="predictions",
        label_format="individual_pair_v1",
        n_frames=len(events),
    )
    return path


def scan_predictions_tables(ds: Dataset, tables: Mapping[str, pd.DataFrame]) -> None:
    """Write each table as a predictions file, declare their source and scan it.

    Each table is written to ``labels_raw/predictions/<set>/predictions.parquet``,
    so a ``files`` pattern of ``labels_raw/predictions/<set>/*`` converts that
    set alone. The source reads every set as ``predictions_table`` files of
    several sequences, and its raw rows name no group, so each row's ``group``
    cell names its entry's.

    Args:
        ds: The dataset.
        tables: Each set's name, mapped to its predictions table.
    """
    from mosaic.core.manifest import LabelsScanSource

    root = ds.get_root("labels_raw") / "predictions"
    for name, table in tables.items():
        directory = root / name
        directory.mkdir(parents=True, exist_ok=True)
        table.to_parquet(directory / "predictions.parquet", index=False)
    ds.add_scan_source(
        LabelsScanSource(
            id="predictions",
            path=str(root),
            patterns=("*.parquet",),
            src_format="predictions_table",
            multi_sequences_per_file=True,
        )
    )
    _ = ds.scan_labels()


def write_lineage_run(
    features: Path,
    storage: str,
    run_id: str,
    params: Mapping[str, object],
    upstream: Sequence[tuple[str, str]] = (),
) -> Path:
    """Write the ``params.json`` of a feature run that read the runs *upstream*.

    Args:
        features: The dataset's ``features`` root.
        storage: The run's storage directory.
        run_id: The run.
        params: Its recorded ``_params``.
        upstream: The ``(storage, run_id)`` of each run it read, as its
            ``_resolved`` entries name them.

    Returns:
        The run's directory.
    """
    root = features / storage / run_id
    root.mkdir(parents=True)
    document = {
        "_params": dict(params),
        "_inputs": [],
        "_resolved": [
            {"where": f"inputs[{index}]", "feature": feature, "run_id": upstream_id}
            for index, (feature, upstream_id) in enumerate(upstream)
        ],
    }
    _ = (root / "params.json").write_text(json.dumps(document))
    return root


def write_tuned_run(
    root: Path,
    thresholds: Mapping[int, float],
    inputs: Sequence[tuple[str, str]],
    params: Mapping[str, object] | None = None,
) -> Path:
    """Write a ``tune-threshold`` run: its ``thresholds.parquet`` and ``params.json``.

    Args:
        root: The directory that holds the run, as ``root / "tune"``.
        thresholds: The threshold of each class.
        inputs: The ``(feature, run_id)`` of each run the step read.
        params: The ``_params`` the run records. Unset, none.

    Returns:
        The ``thresholds.parquet``.
    """
    from mosaic.behavior.feature_library.classifier_common import THRESHOLDS_FILE

    run = root / "tune"
    run.mkdir(parents=True)
    pd.DataFrame(
        {
            "class": np.array(list(thresholds), dtype=np.int64),
            "threshold": list(thresholds.values()),
        }
    ).to_parquet(run / THRESHOLDS_FILE)
    document = {
        "_params": dict(params or {}),
        "_inputs": [
            {"feature": feature, "run_id": run_id} for feature, run_id in inputs
        ],
    }
    _ = (run / "params.json").write_text(json.dumps(document))
    return run / THRESHOLDS_FILE


class ListedEntriesParams(LabelConvertParams):
    """The files a :class:`ListedEntries` conversion selects."""

    name: Annotated[
        str, Declared("The file-name pattern of the files that convert.")
    ] = "*"


class ListedEntries(LabelConverter[ListedEntriesParams]):
    """The entries a ``.npy`` of ``(group, sequence)`` rows lists, in its row order.

    Each entry has one ``individual_pair_v1`` event of the pair ``(0, 1)`` at
    each of :data:`LISTED_FRAMES`, labeled with the entry's row position. A file
    converts when its name matches the ``name`` pattern.
    """

    src_format: ClassVar[str] = "listed_entries_test_npy"
    label_kind: ClassVar[str] = "behavior"
    label_format: ClassVar[str] = "individual_pair_v1"
    Params: ClassVar[type[LabelConvertParams]] = ListedEntriesParams

    @override
    def selects(
        self, raw_row: Mapping[str, object], params: ListedEntriesParams
    ) -> bool:
        return fnmatchcase(Path(str(raw_row["abs_path"])).name, params.name)

    @override
    def convert(
        self,
        src_path: Path,
        params: ListedEntriesParams,
        raw_row: Mapping[str, object],
    ) -> list[LabelEntry]:
        rows = np.load(src_path).reshape(-1, 2).tolist()
        frames = np.array(LISTED_FRAMES, dtype=np.int64)
        return [
            LabelEntry(
                group=str(group),
                sequence=str(sequence),
                payload={
                    "label_format": self.label_format,
                    "frames": frames,
                    "labels": np.full(len(frames), position, dtype=np.int32),
                    "individual_ids": np.tile([0, 1], (len(frames), 1)),
                    "label_ids": np.arange(len(rows), dtype=np.int64),
                    "background_id": np.int32(-1),
                },
                n_frames=int(frames.max()) + 1,
            )
            for position, (group, sequence) in enumerate(rows)
        ]


class SecondsEntries(ListedEntries, ClockedLabelConverter[ListedEntriesParams]):
    """:class:`ListedEntries` whose one event is stamped in seconds, mapped by the tracks clock.

    Each entry has one ``individual_pair_v1`` event from :data:`EVENT_SECONDS`, on
    the frames its tracks put those seconds at, and at :data:`EVENT_RATE` without
    tracks.
    """

    src_format: ClassVar[str] = "seconds_entries_test_npy"

    @override
    def convert(
        self,
        src_path: Path,
        params: ListedEntriesParams,
        raw_row: Mapping[str, object],
        clock: TrackClock | None = None,
    ) -> list[LabelEntry]:
        from mosaic.behavior.label_library._event_frames import EventFrames

        entries: list[LabelEntry] = []
        for group, sequence in np.load(src_path).reshape(-1, 2).tolist():
            span = EventFrames(EVENT_RATE, clock, str(group), str(sequence)).span(
                *EVENT_SECONDS
            )
            frames = (
                np.empty(0, dtype=np.int64)
                if span is None
                else np.arange(span[0], span[1] + 1, dtype=np.int64)
            )
            entries.append(
                LabelEntry(
                    group=str(group),
                    sequence=str(sequence),
                    payload={
                        "label_format": self.label_format,
                        "frames": frames,
                        "labels": np.ones(len(frames), dtype=np.int32),
                        "individual_ids": np.tile([0, 1], (len(frames), 1)),
                        "label_ids": np.arange(2, dtype=np.int64),
                        "background_id": np.int32(0),
                    },
                    n_frames=int(frames.max()) + 1 if len(frames) else 0,
                )
            )
        return entries


EVENT_SECONDS: Final = (1.0, 1.5)
"""The start and stop, in seconds, of :class:`SecondsEntries`'s event."""

EVENT_RATE: Final = 4.0
"""The rate that :class:`SecondsEntries` converts at for an entry without tracks."""


class SharedKeyRefusingEntries(ListedEntries):
    """:class:`ListedEntries` refusing one entry key from two converted entries."""

    src_format: ClassVar[str] = "shared_key_refusing_test_npy"
    refuses_shared_entry_keys: ClassVar[bool] = True


class TracksAxisEntries(ListedEntries):
    """:class:`ListedEntries` whose frames are the tracks table's frames."""

    src_format: ClassVar[str] = "tracks_axis_test_npy"
    frames_on_tracks_axis: ClassVar[bool] = True


def write_listed_entries(
    directory: Path, files: Mapping[str, Sequence[tuple[str, str]]]
) -> Path:
    """Write one ``.npy`` per file stem of *files*, listing its ``(group, sequence)`` rows.

    Args:
        directory: Where the files go. Created if absent.
        files: Each file stem mapped to the entries the file lists.

    Returns:
        *directory*.
    """
    directory.mkdir(parents=True, exist_ok=True)
    for stem, entries in files.items():
        np.save(directory / f"{stem}.npy", np.array(entries, dtype=str).reshape(-1, 2))
    return directory
