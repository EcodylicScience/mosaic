"""Rows outside the frames of the tracks that labels were placed on are announced.

A conversion that places timed events on tracks can only label those frames. A
table that holds more frames, such as one lined up from two cameras, reads the
rest as the file's background class.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
import pytest

from mosaic.behavior.feature_library.event_response import EventResponse
from mosaic.behavior.feature_library.extract_labeled_templates import (
    ExtractLabeledTemplates,
)
from mosaic.behavior.feature_library.frame_aggregate import FrameAggregate
from mosaic.behavior.feature_library.label_statistics import LabelStatistics
from mosaic.behavior.feature_library.sequence_classifier import SequenceClassifier
from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.core._uncovered_labels import (
    LabeledFrames,
    collect_uncovered_rows,
    covered_by_entry,
    note_uncovered_rows,
)
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import UncoveredRowsWarning
from mosaic.core.pipeline.entry_task import (
    EntryFailure,
    EntryReport,
    EntryTask,
    run_entry,
)
from mosaic.core.pipeline.index import feature_run_root
from mosaic.core.pipeline.parallelism import ParallelMode
from mosaic.core.pipeline.run import load_values, run_feature
from mosaic.core.pipeline.types import (
    GroundTruthLabelsSource,
    Result,
    ResultColumn,
)
from mosaic.core.pipeline.types.feature import Feature
from tests.helpers import add_tracks_table, make_dataset, track_table

PLACED: Final = "convert-tracktor_corrected_tsv.0.1-aaaaaaaaaa"
WIDER: Final = "convert-tracktor_corrected_tsv.0.1-bbbbbbbbbb"
ENTRIES: Final = ("obs__ant",)
FPS: Final = 30.0


def _dataset(
    tmp_path: Path,
    *,
    entries: tuple[str, ...] = ENTRIES,
    background_label: str = "none",
    ids: int = 1,
) -> Dataset:
    """Labels placed on frames 5 to 14, and a variant that holds frames 0 to 19."""
    ds = make_dataset(tmp_path / "ds")
    for sequence in entries:
        for variant, start, rows in ((PLACED, 5, 10), (WIDER, 0, 20)):
            table = track_table("", sequence, n_rows=rows, start_frame=start, n_ids=ids)
            add_tracks_table(ds, variant, table, std_format="mosaic_v1")
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    observations = [sequence.partition("__")[0] for sequence in entries]
    subjects = [sequence.partition("__")[2] for sequence in entries]
    pd.DataFrame(
        {
            "Observation id": observations,
            "Subject": subjects,
            "Behavior": ["approach"] * len(entries),
            "Behavior type": ["STATE"] * len(entries),
            "Start (s)": [7 / FPS] * len(entries),
            "Stop (s)": [9 / FPS] * len(entries),
            "FPS": [FPS] * len(entries),
        }
    ).to_pickle(uploads / "boris.pkl")
    ds.index_labels_raw([uploads], patterns=["*.pkl"], src_format="boris_pandas_pickle")
    _ = ds.convert_all_labels(
        kind="behavior",
        source_format="boris_pandas_pickle",
        tracks_run_id=PLACED,
        background_label=background_label,
    )
    return ds


def _speed(ds: Dataset, variant: str) -> Result[str]:
    return run_feature(ds, SpeedAngvel(), tracks_run_id=variant)


def _labeled(
    ds: Dataset, variant: str, labels: GroundTruthLabelsSource
) -> tuple[pd.DataFrame, list[str]]:
    """The labeled values over *variant*, and the warnings of the read."""
    speed = _speed(ds, variant)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        values = load_values(
            ds,
            [ResultColumn(column="speed").from_result(speed), labels],
            tracks_run_id=variant,
        )
    return values, [
        str(one.message)
        for one in caught
        if issubclass(one.category, UncoveredRowsWarning)
    ]


def _behavior(**fields: object) -> GroundTruthLabelsSource:
    return GroundTruthLabelsSource.model_validate(
        {"source": "labels", "kind": "behavior", **fields}
    )


def test_rows_outside_the_placed_frames_are_announced(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)

    values, said = _labeled(ds, WIDER, _behavior())

    (message,) = said
    assert "10 rows in 1 entry" in message
    assert "obs__ant (10)" in message
    assert "mask" in message
    # The rows read the background class, as before.
    assert np.count_nonzero(values["labels-behavior"] == 0) == 17


def test_rows_on_the_placed_frames_are_not_announced(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)

    _, said = _labeled(ds, PLACED, _behavior())

    assert said == []


def test_a_masked_background_leaves_nothing_to_announce(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)

    values, said = _labeled(ds, WIDER, _behavior(mask=[0]))

    assert said == []
    assert np.count_nonzero(values["labels-behavior"] == 0) == 0


def test_a_named_background_is_still_read_outside_the_placed_frames(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path, background_label="other")

    _, said = _labeled(ds, WIDER, _behavior())

    assert len(said) == 1


def test_many_entries_are_announced_once(tmp_path: Path) -> None:
    entries = tuple(f"obs{index}__ant" for index in range(5))
    ds = _dataset(tmp_path, entries=entries)

    _, said = _labeled(ds, WIDER, _behavior())

    (message,) = said
    assert "50 rows in 5 entries" in message
    assert "and 2 more" in message


def _announced(ds: Dataset, feature: Feature) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _ = run_feature(ds, feature, tracks_run_id=WIDER)
    return [
        str(one.message)
        for one in caught
        if issubclass(one.category, UncoveredRowsWarning)
    ]


def test_a_feature_run_announces_the_rows_once(tmp_path: Path) -> None:
    entries = ("obs0__ant", "obs1__ant")
    ds = _dataset(tmp_path, entries=entries)
    feature = ExtractLabeledTemplates(
        inputs=ExtractLabeledTemplates.Inputs((_speed(ds, WIDER),)),
        params={"labels": {"source": "labels", "kind": "behavior"}, "n_total": 100},
    )

    (said,) = _announced(ds, feature)

    assert "[feature:extract-labeled-templates]: 20 rows in 2 entries" in said


@pytest.mark.parametrize("mode", ["thread", "process"])
def test_a_run_announces_the_rows_that_its_entries_read(
    tmp_path: Path, mode: ParallelMode
) -> None:
    ds = _dataset(tmp_path, entries=("obs0__ant", "obs1__ant"))
    feature = EventResponse(
        inputs=EventResponse.Inputs((_speed(ds, WIDER),)),
        params={
            "labels": {"source": "labels", "kind": "behavior"},
            "onset_classes": [1],
        },
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _ = run_feature(
            ds,
            feature,
            tracks_run_id=WIDER,
            parallel_workers=2,
            parallel_mode=mode,
        )

    (said,) = [
        str(one.message)
        for one in caught
        if issubclass(one.category, UncoveredRowsWarning)
    ]
    assert "[feature:event-response]: 20 rows in 2 entries" in said


@pytest.mark.parametrize("count", [2, 5])
def test_an_entry_task_holds_the_frames_of_its_own_label_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    """A process worker is sent its task, so a task must not grow with the run."""
    entries = tuple(f"obs{index}__ant" for index in range(count))
    ds = _dataset(tmp_path, entries=entries)
    feature = EventResponse(
        inputs=EventResponse.Inputs((_speed(ds, WIDER),)),
        params={
            "labels": {"source": "labels", "kind": "behavior"},
            "onset_classes": [1],
        },
    )
    held: dict[str, list[str]] = {}

    def recording(
        feature: Feature, task: EntryTask, after_apply: Callable[[], None] | None
    ) -> EntryReport | EntryFailure:
        held[task.key] = [frames.entry for frames in task.covered.values()]
        return run_entry(feature, task, after_apply)

    monkeypatch.setattr("mosaic.core.pipeline.run.run_entry", recording)

    _ = _announced(ds, feature)

    assert held == {entry: [entry] for entry in entries}


def test_the_label_files_of_one_entry_stay_together() -> None:
    first, second, other = Path("a/one.npz"), Path("b/one.npz"), Path("a/two.npz")
    one = LabeledFrames("obs__one", first=5, last=14)
    again = LabeledFrames("obs__one", first=0, last=19)
    two = LabeledFrames("obs__two", first=5, last=14)

    grouped = covered_by_entry({first: one, other: two, second: again})

    assert grouped == {
        "obs__one": {first: one, second: again},
        "obs__two": {other: two},
    }


def test_label_statistics_gives_those_rows_no_class(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    feature = LabelStatistics(
        inputs=LabelStatistics.Inputs((_speed(ds, WIDER),)),
        params={"fps": FPS, "labels": {"source": "labels", "kind": "behavior"}},
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = run_feature(ds, feature, tracks_run_id=WIDER)

    assert not [w for w in caught if issubclass(w.category, UncoveredRowsWarning)]
    # Only the labeled frames, 3 of the 20 of the table, hold a class.
    table = pd.read_parquet(
        feature_run_root(ds, result.feature, result.run_id or "") / "obs__ant.parquet"
    )
    assert table["usage__none"].tolist() == [0.0]
    assert table["coverage"].tolist() == pytest.approx([3 / 20])


@pytest.mark.filterwarnings("ignore::mosaic.core.pipeline.UncoveredRowsWarning")
def test_reading_an_entry_one_individual_at_a_time_counts_every_row(
    tmp_path: Path,
) -> None:
    """``sequence-classifier`` reads the labels of one individual per call."""
    pytest.importorskip("torch")
    ds = _dataset(tmp_path, ids=3)
    speed = _speed(ds, WIDER)
    templates = run_feature(
        ds,
        ExtractLabeledTemplates(
            inputs=ExtractLabeledTemplates.Inputs((speed,)),
            params={
                "labels": {"source": "labels", "kind": "behavior"},
                "n_total": 100,
                "test_fraction": 0.0,
            },
        ),
        tracks_run_id=WIDER,
    )
    classifier = SequenceClassifier(
        inputs=SequenceClassifier.Inputs((speed,)),
        params={
            "labels": {"source": "labels", "kind": "behavior"},
            "templates": {"feature": templates.feature, "run_id": templates.run_id},
            "default_class": 0,
            "device": "cpu",
            "head": "tcn",
            "head_config": {"hidden": 4, "blocks": 1},
            "batch_size": 2,
            "crop_length": 8,
            "steps": 30,
            "min_run": 3,
        },
    )

    (said,) = _announced(ds, classifier)

    # Ten frames outside the placed ones, for each of three individuals.
    assert "30 rows in 1 entry" in said


def test_one_row_read_twice_is_counted_once(tmp_path: Path) -> None:
    """An exact allocation reads the labels of each entry in two passes."""
    ds = _dataset(tmp_path)
    feature = ExtractLabeledTemplates(
        inputs=ExtractLabeledTemplates.Inputs((_speed(ds, WIDER),)),
        params={
            "labels": {"source": "labels", "kind": "behavior"},
            "n_total": 100,
            "pool": {"allocation": "exact"},
        },
    )

    (said,) = _announced(ds, feature)

    assert "10 rows in 1 entry" in said


def test_rows_that_share_a_frame_are_each_counted(tmp_path: Path) -> None:
    """A ``frame-aggregate`` table holds one row per frame and arena, without an id."""
    ds = _dataset(tmp_path)
    table = track_table("", ENTRIES[0], n_rows=20, n_ids=2)
    add_tracks_table(ds, WIDER, table.assign(arena=table["id"]), std_format="mosaic_v1")
    per_arena = run_feature(
        ds,
        FrameAggregate(params={"columns": ["X"], "aggs": ["mean"]}),
        tracks_run_id=WIDER,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        values = load_values(
            ds,
            [ResultColumn(column="X_mean").from_result(per_arena), _behavior()],
            tracks_run_id=WIDER,
        )
    (said,) = [
        str(one.message)
        for one in caught
        if issubclass(one.category, UncoveredRowsWarning)
    ]
    extracted = ExtractLabeledTemplates(
        inputs=ExtractLabeledTemplates.Inputs((per_arena,)),
        params={"labels": {"source": "labels", "kind": "behavior"}, "n_total": 100},
    )
    (announced,) = _announced(ds, extracted)

    assert len(values) == 40
    assert "20 rows in 1 entry" in said
    assert "20 rows in 1 entry" in announced


def test_rows_with_a_null_identity_are_each_counted(tmp_path: Path) -> None:
    path = tmp_path / "labels.npz"
    rows = pd.DataFrame({"frame": [0, 0], "id": [np.nan, np.nan]})
    covered = {path: LabeledFrames("obs__ant", first=5, last=14)}

    with collect_uncovered_rows(covered) as noted:
        note_uncovered_rows(path, rows, np.zeros(2, dtype=np.int64))

    assert noted.counts == {"obs__ant": 2}
