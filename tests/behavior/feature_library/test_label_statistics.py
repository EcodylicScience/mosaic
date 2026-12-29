"""``label-statistics`` reduces a label sequence to a per-individual fingerprint.

Every case is a sequence short enough that its statistics are worked out by hand
in the test: usages, bout counts and durations, transition probabilities and both
entropies. The ones that matter most are the ones a per-frame array would get
wrong without complaint -- an overlap kept from annotated segments, so usages sum
past coverage; a nested bout counted as its own bout; a state an entry never
shows reported as zero rather than as a missing column.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import override

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from mosaic.behavior.feature_library.arhmm import ArHmmFeature
from mosaic.behavior.feature_library.collective_motion_metrics import (
    CollectiveMotionMetrics,
)
from mosaic.behavior.feature_library.label_statistics import (
    LabelStatistics,
    state_suffix,
)
from mosaic.core.dataset import Dataset
from mosaic.core.helpers import make_entry_key
from mosaic.core.label_intervals import LabelSegments
from mosaic.core.multi_label import MultiLabelRefused
from mosaic.core.pipeline._utils import atomic_savez
from mosaic.core.pipeline.column_contract import (
    Column,
    ParamColumn,
    Prefix,
    contract_fields,
    param_values,
)
from mosaic.core.pipeline.graph import (
    ColumnSet,
    Recipe,
    check_recipe,
    declaration_catalog,
    resolved_levels,
)
from mosaic.core.pipeline.graph.resolve import step_type_detail
from mosaic.core.pipeline.index import feature_run_root
from mosaic.core.pipeline.graph.columns import output_columns
from mosaic.core.pipeline.labels_identity import labels_variant_root
from mosaic.core.pipeline.labels_index import write_labels_row
from mosaic.core.pipeline.run import AllEntriesFailed, run_feature
from mosaic.core.pipeline.tracks_identity import tracks_variant_root
from mosaic.core.pipeline.tracks_index import write_tracks_row
from mosaic.core.params import Params
from mosaic.core.pipeline.types import (
    DependencyLookup,
    Inputs,
    InputStream,
    Result,
    ResultColumn,
    TrackInput,
)
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.writers import write_parquet_atomic
from mosaic.core.schema import ensure_track_schema

from tests.helpers import (
    add_tracks_table,
    add_tracks_variant,
    drifted,
    assert_writes_declared_columns,
    make_dataset,
    result_outputs,
    track_table,
    write_multi_label_labels,
    write_segments_only_labels,
)

FPS = 10.0
ENTRY = ("", "s")

# label_ids 0, 1, 2 named none, rest, groom -- "none" the background class.
LABEL_IDS = np.array([0, 1, 2], dtype=np.int32)
LABEL_NAMES = np.array(["none", "rest", "groom"], dtype=object)


# --- builders ------------------------------------------------------------------


def _column_table(
    states: Mapping[int, Sequence[object]], frames: dict[int, list[int]] | None = None
) -> pd.DataFrame:
    """One row per (frame, id), carrying a categorical ``state`` column."""
    parts: list[pd.DataFrame] = []
    for ident, values in states.items():
        frame = (frames or {}).get(ident, list(range(len(values))))
        parts.append(
            pd.DataFrame(
                {
                    "frame": frame,
                    "time": [f / FPS for f in frame],
                    "id": ident,
                    "group": ENTRY[0],
                    "sequence": ENTRY[1],
                    "state": values,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def _tracks(frames: dict[int, list[int]], sequence: str = ENTRY[1]) -> pd.DataFrame:
    """A labels-free table with frame, time and id: what tracks supply."""
    parts = [
        pd.DataFrame(
            {
                "frame": frame,
                "time": [f / FPS for f in frame],
                "id": ident,
                "group": "",
                "sequence": sequence,
            }
        )
        for ident, frame in frames.items()
    ]
    return pd.concat(parts, ignore_index=True)


def _column_feature(**params: object) -> LabelStatistics:
    feature = LabelStatistics(
        params={"labels": ResultColumn(column="state"), "fps": FPS, **params}
    )
    _ = feature.load_state(Path(), {}, {})
    return feature


def _ground_truth_feature(path: Path, **params: object) -> LabelStatistics:
    feature = LabelStatistics(params={"fps": FPS, **params})
    _ = feature.load_state(Path(), {}, {"labels": {ENTRY: path}})
    return feature


def _row(out: pd.DataFrame, ident: int) -> pd.Series:
    rows = out[out["id"] == ident]
    assert len(rows) == 1
    return rows.iloc[0]


def _bits(*weights: float) -> float:
    p = np.asarray(weights, dtype=float)
    p = p[p > 0] / p.sum()
    return float(-(p * np.log2(p)).sum())


def _segments() -> LabelSegments:
    """rest [0, 10) with grooming [3, 5) nested inside it, and grooming [12, 14)."""
    return LabelSegments(
        start_frame=np.array([0, 3, 12]),
        end_frame=np.array([10, 5, 14]),
        label=np.array([1, 2, 2]),
    )


def _label_file(
    path: Path,
    segments: LabelSegments | None,
    dense: list[int] | None = None,
    quality: list[int] | None = None,
) -> Path:
    payload: dict[str, object] = {
        "label_format": "dense",
        "label_ids": LABEL_IDS,
        "label_names": LABEL_NAMES,
    }
    if quality is not None:
        payload["quality_label_ids"] = np.asarray(quality, dtype=np.int32)
    if segments is not None:
        payload["labels"] = segments.to_dense(20, policy="shortest")
        payload.update(segments.to_payload())
    else:
        payload["labels"] = np.asarray(dense, dtype=np.int32)
    atomic_savez(path, **payload)
    return path


# --- a categorical column: runs ------------------------------------------------


def test_runs_give_usage_bouts_durations_transitions_and_entropies() -> None:
    """id 0: 0 0 0 1 1 0 0 2 2 2 at 10 frames per second.

    Runs 0x3, 1x2, 0x2, 2x3. Usage 0.5 / 0.2 / 0.3. Transitions 0->1, 1->0,
    0->2: from 0 half each way, from 1 always back to 0, from 2 none. The
    transition entropy weights row 0 (1 bit) by 2/3 and row 1 (0 bits) by 1/3.
    """
    table = _column_table({0: [0, 0, 0, 1, 1, 0, 0, 2, 2, 2], 1: [1, 1, 1, 1, 1]})
    out = _column_feature(states=[0, 1, 2]).apply(table)
    row = _row(out, 0)

    assert row["n_frames"] == 10
    assert row["coverage"] == pytest.approx(1.0)
    assert row["n_bouts"] == 4
    assert row["usage__0"] == pytest.approx(0.5)
    assert row["usage__1"] == pytest.approx(0.2)
    assert row["usage__2"] == pytest.approx(0.3)
    assert (row["bouts__0"], row["bouts__1"], row["bouts__2"]) == (2, 1, 1)
    # One minute holds 600 frames; 10 frames is 1/60 of one.
    assert row["rate_per_min__0"] == pytest.approx(120.0)
    assert row["rate_per_min__1"] == pytest.approx(60.0)
    assert row["bout_mean_s__0"] == pytest.approx(0.25)
    assert row["bout_median_s__0"] == pytest.approx(0.25)
    assert row["bout_mean_s__2"] == pytest.approx(0.3)
    assert row["p__0__1"] == pytest.approx(0.5)
    assert row["p__0__2"] == pytest.approx(0.5)
    assert row["p__1__0"] == pytest.approx(1.0)
    assert row["p__1__2"] == pytest.approx(0.0)
    assert np.isnan(row["p__2__0"]) and np.isnan(row["p__2__1"])
    assert row["entropy"] == pytest.approx(_bits(0.5, 0.2, 0.3), rel=1e-6)
    assert row["transition_entropy"] == pytest.approx(2.0 / 3.0, rel=1e-6)

    other = _row(out, 1)
    assert other["n_frames"] == 5
    assert other["usage__1"] == pytest.approx(1.0)
    assert other["entropy"] == 0.0
    assert np.isnan(other["transition_entropy"])
    assert np.isnan(other["bout_mean_s__0"])
    assert other["bout_mean_s__1"] == pytest.approx(0.5)


def test_the_output_is_one_typed_row_per_individual() -> None:
    table = _column_table({3: [0, 1], 1: [1, 0]})
    out = _column_feature(states=[0, 1]).apply(table)
    assert out.columns.tolist() == [
        "group",
        "sequence",
        "id",
        "n_frames",
        "coverage",
        "n_bouts",
        "entropy",
        "transition_entropy",
        "usage__0",
        "usage__1",
        "bouts__0",
        "bouts__1",
        "rate_per_min__0",
        "rate_per_min__1",
        "bout_mean_s__0",
        "bout_mean_s__1",
        "bout_median_s__0",
        "bout_median_s__1",
        "p__0__1",
        "p__1__0",
    ]
    assert out["id"].tolist() == [1, 3]
    assert out["sequence"].tolist() == ["s", "s"]
    assert out["n_frames"].dtype == np.int64
    assert out["bouts__0"].dtype == np.int64
    assert out["usage__0"].dtype == np.float32
    assert out["p__0__1"].dtype == np.float32
    assert "frame" not in out.columns


def test_short_runs_are_dropped_before_anything_is_counted() -> None:
    """min_bout_frames=3 keeps 0x3 and 2x3; the 1x2 and 0x2 runs vanish."""
    table = _column_table({0: [0, 0, 0, 1, 1, 0, 0, 2, 2, 2]})
    row = _row(_column_feature(states=[0, 1, 2], min_bout_frames=3).apply(table), 0)
    assert row["usage__0"] == pytest.approx(0.3)
    assert row["usage__1"] == 0.0
    assert row["usage__2"] == pytest.approx(0.3)
    assert row["coverage"] == pytest.approx(0.6)
    assert row["n_bouts"] == 2
    assert row["p__0__2"] == pytest.approx(1.0)
    assert row["p__0__1"] == 0.0
    assert row["transition_entropy"] == 0.0


def test_an_ignored_state_counts_toward_frames_and_nothing_else() -> None:
    """With 1 ignored the bouts are 0, 0, 2: 0 -> 0 is no transition."""
    table = _column_table({0: [0, 0, 0, 1, 1, 0, 0, 2, 2, 2]})
    row = _row(_column_feature(states=[0, 2], ignore=[1]).apply(table), 0)
    assert "usage__1" not in row.index
    assert row["n_frames"] == 10
    assert row["usage__0"] == pytest.approx(0.5)
    assert row["coverage"] == pytest.approx(0.8)
    assert row["bouts__0"] == 2
    assert row["n_bouts"] == 3
    assert row["p__0__2"] == pytest.approx(1.0)
    assert np.isnan(row["p__2__0"])


def test_a_fixed_vocabulary_reports_an_absent_state_as_zero() -> None:
    table = _column_table({0: [0, 0, 1, 1]})
    row = _row(_column_feature(states=[0, 1, 7]).apply(table), 0)
    assert row["usage__7"] == 0.0
    assert row["bouts__7"] == 0
    assert row["rate_per_min__7"] == 0.0
    assert np.isnan(row["bout_mean_s__7"])
    assert np.isnan(row["p__7__0"])
    assert row["p__0__7"] == 0.0
    assert row["p__0__1"] == pytest.approx(1.0)


def test_a_missing_frame_ends_a_run() -> None:
    table = _column_table({0: [0] * 5}, frames={0: [0, 1, 2, 5, 6]})
    row = _row(_column_feature(states=[0]).apply(table), 0)
    assert row["n_frames"] == 5
    assert row["bouts__0"] == 2
    assert row["bout_mean_s__0"] == pytest.approx(0.25)


def test_a_table_holding_every_other_frame_is_not_cut_at_every_row() -> None:
    """A table tracked on a variant decimated by 2 holds source frames 0, 2, 4, ...

    id 0 is state 0 on frames 0-18 and state 1 on 20-38, at 30 fps from the
    time column: two bouts of ten rows, each row two frames, so 20/30 s each,
    and one bout of 0 in 40/30 s of presence -- 45 a minute. id 1 misses frame
    10, a whole sample, which ends its run of 0 there: bouts of five and four
    rows, 0.3 s on average.
    """
    full = list(range(0, 40, 2))
    table = _column_table(
        {0: [0] * 10 + [1] * 10, 1: [0] * 9 + [1] * 10},
        frames={0: full, 1: [f for f in full if f != 10]},
    )
    table["time"] = table["frame"] / 30.0
    feature = LabelStatistics(
        params={"labels": ResultColumn(column="state"), "states": [0, 1]}
    )
    _ = feature.load_state(Path(), {}, {})
    out = feature.apply(table)

    first = _row(out, 0)
    assert first["n_frames"] == 20
    assert (first["n_bouts"], first["bouts__0"], first["bouts__1"]) == (2, 1, 1)
    assert first["bout_mean_s__0"] == pytest.approx(20 / 30)
    assert first["rate_per_min__0"] == pytest.approx(45.0)
    assert first["p__0__1"] == pytest.approx(1.0)

    second = _row(out, 1)
    assert second["bouts__0"] == 2
    assert second["bout_mean_s__0"] == pytest.approx(4.5 * 2 / 30)
    assert second["usage__0"] == pytest.approx(9 / 19)


def test_min_bout_frames_counts_frames_not_rows() -> None:
    """At a step of 2, a 5-row bout is 10 frames long and a 4-row one 8."""
    table = _column_table(
        {1: [0] * 9 + [1] * 10},
        frames={1: [f for f in range(0, 40, 2) if f != 10]},
    )
    feature = _column_feature(states=[0, 1], min_bout_frames=10)
    row = _row(feature.apply(table), 1)
    assert row["bouts__0"] == 1
    assert row["usage__0"] == pytest.approx(5 / 19)
    assert row["bout_mean_s__0"] == pytest.approx(10 / FPS)


def test_the_median_bout_is_not_the_mean() -> None:
    """0 1 00 1 000000: bouts of 0 last 1, 2 and 6 frames -- mean 3, median 2."""
    table = _column_table({0: [0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0]})
    row = _row(_column_feature(states=[0, 1]).apply(table), 0)
    assert row["bout_mean_s__0"] == pytest.approx(0.3)
    assert row["bout_median_s__0"] == pytest.approx(0.2)
    assert row["bout_median_s__1"] == pytest.approx(0.1)


def test_a_null_value_is_unlabelled() -> None:
    table = _column_table({0: [0.0, 0.0, np.nan, 1.0]})
    row = _row(_column_feature(states=[0, 1]).apply(table), 0)
    assert row["coverage"] == pytest.approx(0.75)
    assert row["usage__0"] == pytest.approx(0.5)


def test_text_values_are_matched_by_name() -> None:
    table = _column_table({0: ["walk", "walk", "rest up", "walk"]})
    row = _row(_column_feature(states=["walk", "rest up"]).apply(table), 0)
    assert row["usage__walk"] == pytest.approx(0.75)
    assert row["bouts__walk"] == 2
    assert row["p__rest_up__walk"] == pytest.approx(1.0)


def test_rows_in_any_order_give_the_same_rows() -> None:
    """Interleaved ids and shuffled rows: bouts are cut per id, in frame order.

    id 4 is 0 0 1 1 0 on frames 10-14, id 2 is 1 1 1 0 on frames 3, 4, 7, 8 -- a
    gap after frame 4, so its 1s are two bouts and its transition is 1 -> 0.
    """
    table = _column_table(
        {4: [0, 0, 1, 1, 0], 2: [1, 1, 1, 0]},
        frames={4: [10, 11, 12, 13, 14], 2: [3, 4, 7, 8]},
    )
    feature = _column_feature(states=[0, 1])
    ordered = feature.apply(table)
    shuffled = feature.apply(table.sample(frac=1.0, random_state=1))
    pd.testing.assert_frame_equal(ordered, shuffled)

    four, two = _row(ordered, 4), _row(ordered, 2)
    assert (four["bouts__0"], four["bouts__1"]) == (2, 1)
    assert four["p__0__1"] == pytest.approx(1.0)
    assert four["p__1__0"] == pytest.approx(1.0)
    assert (two["bouts__0"], two["bouts__1"]) == (1, 2)
    assert two["bout_mean_s__1"] == pytest.approx(0.15)
    assert two["p__1__0"] == pytest.approx(1.0)
    assert np.isnan(two["p__0__1"])


def test_an_individual_with_no_labels_is_undefined_not_zero() -> None:
    """Every frame of id 1 is null: present, so a row, and nothing to measure."""
    table = _column_table({0: [0.0, 1.0], 1: [np.nan] * 3})
    row = _row(_column_feature(states=[0, 1]).apply(table), 1)
    assert row["n_frames"] == 3
    assert (row["coverage"], row["n_bouts"], row["usage__0"]) == (0.0, 0, 0.0)
    assert row["rate_per_min__0"] == 0.0
    for column in ("entropy", "transition_entropy", "bout_mean_s__0", "p__0__1"):
        assert np.isnan(row[column]), column


def test_two_rows_on_one_frame_with_different_labels_are_refused() -> None:
    table = _column_table({0: [0, 1]}, frames={0: [5, 5]})
    with pytest.raises(ValueError, match="two rows on frame 5"):
        _ = _column_feature(states=[0, 1]).apply(table)


@pytest.mark.parametrize("column", ["group", "sequence"])
def test_an_input_that_does_not_say_whose_entry_it_is_is_refused(
    column: str,
) -> None:
    """Defaulting a missing entry column to '' would put the row under another."""
    table = _column_table({0: [0, 1]}).drop(columns=[column])
    with pytest.raises(ValueError, match=rf"no '{column}' column"):
        _ = _column_feature(states=[0, 1]).apply(table)


def test_a_value_in_neither_states_nor_ignore_is_refused() -> None:
    table = _column_table({0: [0, 1, 5]})
    with pytest.raises(ValueError, match=r"5 is in neither states \[0, 1\] nor ignore"):
        _ = _column_feature(states=[0, 1]).apply(table)


def test_a_value_the_run_did_not_collect_names_a_refit_and_states(
    tmp_path: Path,
) -> None:
    """The user named no states, so the refusal points at none and lists none."""
    feature = _collected(tmp_path, _entry("a", list(range(100, 1100))), ignore=[9])

    with pytest.raises(ValueError) as raised:
        _ = feature.apply(_entry("a", [8]))

    message = str(raised.value)
    for part in (
        "column 'state'",
        "holds 8",
        "did not collect",
        "1,000 states",
        "ignore [9]",
        "recomputed",
        "refit=True",
        "--refit",
        "name the states with states",
    ):
        assert part in message
    assert "neither" not in message
    assert "101" not in message


def test_the_frame_rate_is_read_from_the_time_column() -> None:
    table = _column_table({0: [0, 0, 1, 1]})
    table["time"] = table["frame"] / 25.0
    feature = LabelStatistics(
        params={"labels": ResultColumn(column="state"), "states": [0, 1]}
    )
    _ = feature.load_state(Path(), {}, {})
    row = _row(feature.apply(table), 0)
    assert row["bout_mean_s__0"] == pytest.approx(2 / 25.0)


def test_no_frame_rate_and_no_time_column_is_refused() -> None:
    table = _column_table({0: [0, 0, 1, 1]}).drop(columns=["time"])
    feature = LabelStatistics(
        params={"labels": ResultColumn(column="state"), "states": [0, 1]}
    )
    _ = feature.load_state(Path(), {}, {})
    with pytest.raises(ValueError, match="needs a frame rate"):
        _ = feature.apply(table)


# --- the output pinned over gaps, a decimated axis and repeated rows ---------------


def _gappy_table() -> pd.DataFrame:
    """Three ids on a table decimated by 3, with a dropped stretch and a repeated row.

    id 0 holds frames 0, 3, ..., 21 with states 0 1 1 0 2 2 0 0, and its clock
    jumps by 2 s between frames 12 and 15. It has two rows on frame 3, both
    state 1. id 1 holds frames 6, 9, 12, 15 with states 1 1 0 0. id 2 holds one
    row, state 0 on frame 9, which has no step to a next row. The rows are
    shuffled. Usages and transition counts are powers of two, so both entropies
    are exact.
    """
    table = _column_table(
        {0: [0, 1, 1, 0, 2, 2, 0, 0], 1: [1, 1, 0, 0], 2: [0]},
        frames={0: list(range(0, 24, 3)), 1: [6, 9, 12, 15], 2: [9]},
    )
    table["time"] = table["frame"] / FPS
    table.loc[(table["id"] == 0) & (table["frame"] >= 15), "time"] += 2.0
    repeated = table[(table["id"] == 0) & (table["frame"] == 3)]
    table = pd.concat([table, repeated], ignore_index=True)
    order = np.random.default_rng(7).permutation(len(table))
    return table.iloc[order].reset_index(drop=True)


_NAN = float("nan")

# Columns the frame rate does not touch, one value per id (0, 1, then 2).
_PINNED_SHARED: dict[str, list[float]] = {
    "n_frames": [8, 4, 1],
    "coverage": [1.0, 1.0, 1.0],
    "n_bouts": [5, 2, 1],
    "entropy": [1.5, 1.0, 0.0],
    "transition_entropy": [0.5, 0.0, _NAN],
    "usage__0": [0.5, 0.5, 1.0],
    "usage__1": [0.25, 0.5, 0.0],
    "usage__2": [0.25, 0.0, 0.0],
    "bouts__0": [3, 1, 1],
    "bouts__1": [1, 1, 0],
    "bouts__2": [1, 0, 0],
    "bout_mean_s__1": [0.6000000238418579, 0.6000000238418579, _NAN],
    "bout_median_s__1": [0.6000000238418579, 0.6000000238418579, _NAN],
    "p__0__1": [0.5, _NAN, _NAN],
    "p__0__2": [0.5, _NAN, _NAN],
    "p__1__0": [1.0, 1.0, _NAN],
    "p__1__2": [0.0, 0.0, _NAN],
    "p__2__0": [1.0, _NAN, _NAN],
    "p__2__1": [0.0, _NAN, _NAN],
}


_PINNED_ORDER = [
    "n_frames",
    "coverage",
    "n_bouts",
    "entropy",
    "transition_entropy",
    "usage__0",
    "usage__1",
    "usage__2",
    "bouts__0",
    "bouts__1",
    "bouts__2",
    "rate_per_min__0",
    "rate_per_min__1",
    "rate_per_min__2",
    "bout_mean_s__0",
    "bout_mean_s__1",
    "bout_mean_s__2",
    "bout_median_s__0",
    "bout_median_s__1",
    "bout_median_s__2",
    "p__0__1",
    "p__0__2",
    "p__1__0",
    "p__1__2",
    "p__2__0",
    "p__2__1",
]


def _pinned_frame(seconds_columns: dict[str, list[float]]) -> pd.DataFrame:
    """The recorded output, columns in the feature's order and dtypes."""
    counts = {"n_frames", "n_bouts", "bouts__0", "bouts__1", "bouts__2"}
    values = {**_PINNED_SHARED, **seconds_columns}
    expected = pd.DataFrame(
        {"group": ["", "", ""], "sequence": ["s"] * 3, "id": np.array([0, 1, 2])}
    )
    for name in _PINNED_ORDER:
        expected[name] = np.array(
            values[name], dtype=np.int64 if name in counts else np.float32
        )
    return expected


def test_the_output_over_gaps_and_a_decimated_axis_is_pinned() -> None:
    """Rows last what the clock says, a dropped stretch included.

    Without ``fps`` each row lasts the seconds to the id's next row. id 0 lasts
    0.3 s a row except the row at frame 12, which holds 2.3 s across the dropped
    stretch, so its run of state 2 (frames 12 and 15) lasts 2.3 + 0.3 = 2.6 s
    and the id lasts 4.4 s in all: 3 bouts of state 0 in 4.4 s is 3 * 60 / 4.4 =
    40.909... a minute. Its run of state 1 holds two frames, 0.6 s, although a
    row of it is repeated. id 1 lasts 4 * 0.3 = 1.2 s, its last row repeating
    the period before it, and 1 bout of state 0 in 1.2 s is 50 a minute. id 2's
    one row has no step, so it takes the table's measured period, 4.1 s over 21
    frames, times the step of 3: 4.1 / 7 = 0.5857 s, and 1 bout in it is
    60 / 0.5857 = 102.4 a minute.
    """
    table = _gappy_table()
    feature = LabelStatistics(
        params={"labels": ResultColumn(column="state"), "states": [0, 1, 2]}
    )
    _ = feature.load_state(Path(), {}, {})
    out = feature.apply(table)

    expected = _pinned_frame(
        {
            "rate_per_min__0": [40.90909194946289, 50.0, 102.43902587890625],
            "rate_per_min__1": [13.636363983154297, 50.0, 0.0],
            "rate_per_min__2": [13.636363983154297, 0.0, 0.0],
            "bout_mean_s__0": [
                0.4000000059604645,
                0.6000000238418579,
                0.5857142806053162,
            ],
            "bout_mean_s__2": [2.5999999046325684, _NAN, _NAN],
            "bout_median_s__0": [
                0.30000001192092896,
                0.6000000238418579,
                0.5857142806053162,
            ],
            "bout_median_s__2": [2.5999999046325684, _NAN, _NAN],
        }
    )
    pd.testing.assert_frame_equal(out, expected, check_exact=True)

    first = _row(out, 0)
    assert first["bouts__0"] * 60 / first["rate_per_min__0"] == pytest.approx(4.4)
    assert first["bout_mean_s__2"] == pytest.approx(2.6)
    assert _row(out, 2)["bout_mean_s__0"] == pytest.approx(4.1 / 7)


def test_the_output_with_fps_set_is_pinned() -> None:
    """With ``fps`` set a row lasts ``step / fps``, whatever the clock says.

    Every row of the table lasts 3 / 10 = 0.3 s, so id 0 lasts 8 * 0.3 = 2.4 s
    and 3 bouts of state 0 are 3 * 60 / 2.4 = 75 a minute, and its run of state
    2 lasts 0.6 s, not the 2.6 s of the clock. id 2's one row lasts 0.3 s too,
    not the measured period of the clock.
    """
    out = _column_feature(states=[0, 1, 2]).apply(_gappy_table())

    expected = _pinned_frame(
        {
            "rate_per_min__0": [75.0, 50.0, 200.0],
            "rate_per_min__1": [25.0, 50.0, 0.0],
            "rate_per_min__2": [25.0, 0.0, 0.0],
            "bout_mean_s__0": [
                0.4000000059604645,
                0.6000000238418579,
                0.30000001192092896,
            ],
            "bout_mean_s__2": [0.6000000238418579, _NAN, _NAN],
            "bout_median_s__0": [
                0.30000001192092896,
                0.6000000238418579,
                0.30000001192092896,
            ],
            "bout_median_s__2": [0.6000000238418579, _NAN, _NAN],
        }
    )
    pd.testing.assert_frame_equal(out, expected, check_exact=True)

    first = _row(out, 0)
    assert first["bouts__0"] * 60 / first["rate_per_min__0"] == pytest.approx(2.4)
    assert first["bout_mean_s__1"] == pytest.approx(0.6)


# --- construction ----------------------------------------------------------------


@pytest.mark.parametrize(
    "labels",
    [
        {"kind": "segments"},
        {"feature": "arhmm", "run_id": "0.1-abc", "column": "syllable"},
    ],
)
def test_the_params_survive_the_dict_a_worker_rebuilds_them_from(
    labels: dict[str, object],
) -> None:
    """A process worker and a recipe both hand the labels source in as a dict.

    Merged into a default ground-truth source, a ResultColumn's keys would
    validate as neither member of the union.
    """
    feature = LabelStatistics(params={"labels": labels, "states": [1, "a"]})
    dumped = feature.params.model_dump()
    rebuilt = LabelStatistics(params=dumped)
    assert rebuilt.params.model_dump() == dumped
    assert type(rebuilt.params.labels) is type(feature.params.labels)


@pytest.mark.parametrize(
    ("params", "match"),
    [
        ({"states": [0, 1], "ignore": [1]}, "both states and ignore"),
        ({"states": ["rear up", "rear_up"]}, "both be spelled"),
        ({"states": [0, 0]}, "repeats"),
        ({"states": []}, "at least one"),
        ({"min_bout_frames": 0}, "greater than or equal"),
        # An infinite rate passes gt=0 and makes every presence zero minutes long.
        ({"fps": float("inf")}, "finite number"),
        ({"fps": float("nan")}, "finite number"),
        # The resolver skips an empty kind, which would fail every entry later.
        ({"labels": {"kind": ""}}, "at least 1 character"),
    ],
)
def test_an_unworkable_vocabulary_is_refused_at_construction(
    params: dict[str, object], match: str
) -> None:
    with pytest.raises(ValidationError, match=match):
        _ = LabelStatistics(params=params)


def test_state_suffixes_are_identifier_safe_and_unambiguous() -> None:
    assert state_suffix("rear up") == "rear_up"
    assert state_suffix("a__b") == "a_b"
    assert state_suffix("  Walk! ") == "Walk"
    assert state_suffix(3) == "3"
    assert state_suffix(-1) == "neg1"
    with pytest.raises(ValueError, match="no letters or digits"):
        _ = state_suffix("--")


# --- ground truth ---------------------------------------------------------------


def test_a_dense_label_file_is_scene_level_over_each_individuals_frames(
    tmp_path: Path,
) -> None:
    """Labels none none rest rest rest groom groom none none none, none ignored.

    id 0 is present on all ten frames, id 1 on frames 2-6 only, so the two share
    one sequence and differ in what they were there for.
    """
    path = _label_file(tmp_path / "s.npz", None, dense=[0, 0, 1, 1, 1, 2, 2, 0, 0, 0])
    feature = _ground_truth_feature(path, ignore=["none"])
    out = feature.apply(_tracks({0: list(range(10)), 1: [2, 3, 4, 5, 6]}))

    first = _row(out, 0)
    assert "usage__none" not in first.index
    assert first["n_frames"] == 10
    assert first["usage__rest"] == pytest.approx(0.3)
    assert first["usage__groom"] == pytest.approx(0.2)
    assert first["coverage"] == pytest.approx(0.5)
    assert first["n_bouts"] == 2
    assert first["p__rest__groom"] == pytest.approx(1.0)

    second = _row(out, 1)
    assert second["n_frames"] == 5
    assert second["usage__rest"] == pytest.approx(0.6)
    assert second["usage__groom"] == pytest.approx(0.4)
    assert second["coverage"] == pytest.approx(1.0)


def test_label_names_are_the_default_vocabulary(tmp_path: Path) -> None:
    path = _label_file(tmp_path / "s.npz", None, dense=[1, 1, 2, 2])
    out = _ground_truth_feature(path).apply(_tracks({0: [0, 1, 2, 3]}))
    row = _row(out, 0)
    assert row["usage__none"] == 0.0
    assert row["usage__rest"] == pytest.approx(0.5)


def test_states_may_name_labels_by_id(tmp_path: Path) -> None:
    path = _label_file(tmp_path / "s.npz", None, dense=[1, 1, 2, 2])
    out = _ground_truth_feature(path, states=[2, 1], ignore=[0]).apply(
        _tracks({0: [0, 1, 2, 3]})
    )
    row = _row(out, 0)
    assert row["usage__2"] == pytest.approx(0.5)
    assert row["p__1__2"] == pytest.approx(1.0)
    # Grooming is the last bout, so no transition leaves it.
    assert np.isnan(row["p__2__1"])


def test_segments_keep_their_overlap(tmp_path: Path) -> None:
    """rest [0, 10), grooming [3, 5) inside it, grooming [12, 14); 20 frames.

    Painted onto frames the nested grooming would cut rest into two bouts and
    usages would sum to coverage. Read as segments, rest is one ten-frame bout,
    grooming two two-frame bouts, and usage 0.5 + 0.2 exceeds coverage 0.6.
    """
    path = _label_file(tmp_path / "s.npz", _segments())
    row = _row(
        _ground_truth_feature(path, ignore=["none"]).apply(
            _tracks({0: list(range(20))})
        ),
        0,
    )
    assert row["usage__rest"] == pytest.approx(0.5)
    assert row["usage__groom"] == pytest.approx(0.2)
    assert row["coverage"] == pytest.approx(0.6)
    assert row["usage__rest"] + row["usage__groom"] > row["coverage"]
    assert (row["n_bouts"], row["bouts__rest"], row["bouts__groom"]) == (3, 1, 2)
    assert row["bout_mean_s__rest"] == pytest.approx(1.0)
    assert row["bout_median_s__groom"] == pytest.approx(0.2)
    # One minute holds 600 frames; 20 frames is 1/30 of one.
    assert row["rate_per_min__groom"] == pytest.approx(60.0)
    # Onset order rest, groom, groom: one transition, and groom -> groom is none.
    assert row["p__rest__groom"] == pytest.approx(1.0)
    assert np.isnan(row["p__groom__rest"])
    assert row["transition_entropy"] == 0.0
    assert row["entropy"] == pytest.approx(_bits(0.5, 0.2), rel=1e-6)


def test_a_segments_only_file_gives_the_statistics_of_its_segments(
    tmp_path: Path,
) -> None:
    """The file of :func:`test_segments_keep_their_overlap` without a dense array."""
    path = write_segments_only_labels(
        tmp_path / "s.npz", _segments(), names=["none", "rest", "groom"]
    )
    with np.load(path, allow_pickle=False) as npz:
        assert "labels" not in npz.files

    row = _row(
        _ground_truth_feature(path, ignore=["none"]).apply(
            _tracks({0: list(range(20))})
        ),
        0,
    )

    assert row["usage__rest"] == pytest.approx(0.5)
    assert row["usage__groom"] == pytest.approx(0.2)
    assert row["coverage"] == pytest.approx(0.6)
    assert (row["n_bouts"], row["bouts__rest"], row["bouts__groom"]) == (3, 1, 2)


def test_a_multi_label_file_is_refused(tmp_path: Path) -> None:
    path = write_multi_label_labels(
        tmp_path / "m.npz",
        [(0, -1, 1, 0, 10)],
        [(0, -1, 1, 0, 20)],
        names=["none", "rest"],
        group="",
        sequence="seq",
    )

    with pytest.raises(
        MultiLabelRefused,
        match=r"multi_label_v1.*label-statistics.*fingerprint counts time per state "
        r"over the whole sequence.*scores each triple over its own frames",
    ) as raised:
        _ = _ground_truth_feature(path, ignore=["none"]).apply(
            _tracks({0: list(range(20))})
        )

    assert str(path) in str(raised.value)


@pytest.mark.parametrize("events", [False, True], ids=["dense", "events"])
def test_a_multi_dimensional_labels_array_is_refused(
    tmp_path: Path, events: bool
) -> None:
    path = tmp_path / "m.npz"
    if events:
        np.savez(
            path,
            label_format=np.array("individual_pair_v1"),
            frames=np.array([0, 1]),
            individual_ids=np.array([[0, 1], [0, 1]]),
            labels=np.array([[1, 2], [1, 2]]),
            background_id=np.array(-1),
        )
    else:
        np.savez(path, labels=np.array([[1, 2]] * 4))

    with pytest.raises(
        ValueError, match=r"labels.*2 dimensions.*shape \(\d, 2\)"
    ) as raised:
        _ = _ground_truth_feature(path, states=[1, 2]).apply(_tracks({0: [0, 1, 2, 3]}))

    assert str(path) in str(raised.value)


def test_a_labels_source_with_a_behavior_is_refused_at_construction() -> None:
    """The fingerprint reads no behavior, and a set one would be hashed and ignored."""
    with pytest.raises(
        ValueError,
        match=r"label-statistics: labels\.behavior is 'rest'.*multi_label_v1.*"
        r"Leave `behavior` unset\.",
    ):
        _ = LabelStatistics(
            params={"fps": FPS, "labels": {"kind": "behavior", "behavior": "rest"}}
        )


def test_segments_on_every_other_frame_last_as_long_as_on_every_frame(
    tmp_path: Path,
) -> None:
    """The same segments over tracks holding even frames only: rest [0, 10)
    covers five rows of two frames each, so it still lasts one second, and
    every fraction is what the full table gives."""
    path = _label_file(tmp_path / "s.npz", _segments())
    row = _row(
        _ground_truth_feature(path, ignore=["none"]).apply(
            _tracks({0: list(range(0, 20, 2))})
        ),
        0,
    )
    assert row["n_frames"] == 10
    assert row["usage__rest"] == pytest.approx(0.5)
    assert row["usage__groom"] == pytest.approx(0.2)
    assert row["bout_mean_s__rest"] == pytest.approx(1.0)
    assert row["bout_mean_s__groom"] == pytest.approx(0.2)
    assert row["rate_per_min__groom"] == pytest.approx(60.0)


def test_a_segment_counts_only_the_frames_its_individual_was_present_in(
    tmp_path: Path,
) -> None:
    path = _label_file(tmp_path / "s.npz", _segments())
    row = _row(
        _ground_truth_feature(path, ignore=["none"]).apply(_tracks({0: [0, 1, 2, 3]})),
        0,
    )
    assert row["n_frames"] == 4
    assert row["usage__rest"] == pytest.approx(1.0)
    assert row["usage__groom"] == pytest.approx(0.25)
    assert row["bouts__groom"] == 1
    assert row["bout_mean_s__groom"] == pytest.approx(0.1)


def test_a_segment_naming_an_individual_counts_for_it_alone(tmp_path: Path) -> None:
    segments = LabelSegments(
        start_frame=np.array([0, 3, 12]),
        end_frame=np.array([10, 5, 14]),
        label=np.array([1, 2, 2]),
        individual=np.array([-1, 0, 1]),
    )
    path = _label_file(tmp_path / "s.npz", segments)
    out = _ground_truth_feature(path, ignore=["none"]).apply(
        _tracks({0: list(range(20)), 1: list(range(20))})
    )
    first, second = _row(out, 0), _row(out, 1)
    assert first["usage__groom"] == pytest.approx(0.1)
    assert first["coverage"] == pytest.approx(0.5)
    assert second["usage__groom"] == pytest.approx(0.1)
    assert second["coverage"] == pytest.approx(0.6)
    assert first["usage__rest"] == second["usage__rest"] == pytest.approx(0.5)


def test_min_bout_frames_drops_short_segments(tmp_path: Path) -> None:
    path = _label_file(tmp_path / "s.npz", _segments())
    row = _row(
        _ground_truth_feature(path, ignore=["none"], min_bout_frames=3).apply(
            _tracks({0: list(range(20))})
        ),
        0,
    )
    assert row["bouts__groom"] == 0
    assert row["usage__groom"] == 0.0
    assert row["coverage"] == pytest.approx(0.5)
    assert np.isnan(row["transition_entropy"])


def _event_file(path: Path) -> Path:
    """BORIS-shaped events, listed in this order:

    rest on frames 0-2 for subject 0, groom on frames 5-6 for subject 1, rest on
    frame 8 for the scene, and -- listed last -- groom on frame 2 for subject 0.
    """
    atomic_savez(
        path,
        label_format="individual_pair_v1",
        frames=np.array([0, 1, 2, 5, 6, 8, 2]),
        labels=np.array([1, 1, 1, 2, 2, 1, 2]),
        individual_ids=np.array(
            [[0, -1], [0, -1], [0, -1], [1, -1], [1, -1], [-1, -1], [0, -1]]
        ),
        label_ids=LABEL_IDS,
        label_names=LABEL_NAMES,
    )
    return path


def test_an_event_counts_for_its_subject_and_a_scene_event_for_everyone(
    tmp_path: Path,
) -> None:
    """id 0: rest rest groom . . . . . rest . -- groom on frame 2 was listed last.
    id 1: . . . . . groom groom . rest .

    A reader that dropped the individual-level events, as a symmetric
    deduplication does, would see only the scene's frame 8 for both.
    """
    path = _event_file(tmp_path / "s.npz")
    out = _ground_truth_feature(path, ignore=["none"]).apply(
        _tracks({0: list(range(10)), 1: list(range(10))})
    )
    first, second = _row(out, 0), _row(out, 1)
    assert first["usage__rest"] == pytest.approx(0.3)
    assert first["usage__groom"] == pytest.approx(0.1)
    assert (first["n_bouts"], first["bouts__rest"]) == (3, 2)
    assert first["p__rest__groom"] == pytest.approx(1.0)
    assert first["p__groom__rest"] == pytest.approx(1.0)
    assert second["usage__groom"] == pytest.approx(0.2)
    assert second["usage__rest"] == pytest.approx(0.1)
    assert second["bout_mean_s__groom"] == pytest.approx(0.2)
    assert second["p__groom__rest"] == pytest.approx(1.0)
    assert np.isnan(second["p__rest__groom"])


def test_a_label_id_of_minus_one_is_a_label_not_a_gap(tmp_path: Path) -> None:
    path = tmp_path / "s.npz"
    atomic_savez(
        path,
        labels=np.array([-1, -1, 1, 1]),
        label_ids=np.array([-1, 1]),
        label_names=np.array(["unsure", "rest"], dtype=object),
    )
    out = _ground_truth_feature(path).apply(_tracks({0: [0, 1, 2, 3, 4]}))
    row = _row(out, 0)
    assert row["usage__unsure"] == pytest.approx(0.4)
    # Frame 4 is past the dense array, and only that frame is unlabelled.
    assert row["coverage"] == pytest.approx(0.8)
    ignored = _row(
        _ground_truth_feature(path, ignore=["unsure"]).apply(_tracks({0: [0, 1]})), 0
    )
    assert ignored["coverage"] == 0.0


def test_a_label_file_without_a_vocabulary_needs_states(tmp_path: Path) -> None:
    """Defaulting to the labels present would give entries different columns."""
    path = tmp_path / "s.npz"
    atomic_savez(path, labels=np.array([3, 3, 4, 4]))
    with pytest.raises(ValueError, match="declares no label_ids"):
        _ = _ground_truth_feature(path).apply(_tracks({0: [0, 1, 2, 3]}))
    row = _row(
        _ground_truth_feature(path, states=[3, 4, 5]).apply(_tracks({0: [0, 1, 2, 3]})),
        0,
    )
    assert row["usage__3"] == pytest.approx(0.5)
    assert row["usage__5"] == 0.0


def test_ignoring_every_label_is_refused(tmp_path: Path) -> None:
    """Default states less ignore leaving nothing would emit a row of NaNs."""
    path = _label_file(tmp_path / "s.npz", None, dense=[1, 1, 2, 2])
    feature = _ground_truth_feature(path, ignore=["none", "rest", 2])
    with pytest.raises(ValueError, match=r"ignore \['none', 'rest', 2\] removes every"):
        _ = feature.apply(_tracks({0: [0, 1, 2, 3]}))


def test_a_quality_label_has_no_column_and_counts_toward_frames_only(
    tmp_path: Path,
) -> None:
    path = _label_file(tmp_path / "s.npz", None, dense=[0, 0, 1, 1, 2, 2], quality=[0])
    out = _ground_truth_feature(path).apply(_tracks({0: [0, 1, 2, 3, 4, 5]}))
    row = _row(out, 0)
    assert "usage__none" not in row.index
    assert row["n_frames"] == 6
    assert row["usage__rest"] == pytest.approx(1 / 3)
    assert row["usage__groom"] == pytest.approx(1 / 3)
    assert row["coverage"] == pytest.approx(2 / 3)


def test_a_quality_label_is_ignored_when_states_name_another_label(
    tmp_path: Path,
) -> None:
    path = _label_file(tmp_path / "s.npz", None, dense=[0, 0, 1, 1], quality=[0])
    out = _ground_truth_feature(path, states=["rest"]).apply(_tracks({0: [0, 1, 2, 3]}))
    row = _row(out, 0)
    assert "usage__none" not in row.index
    assert row["n_frames"] == 4
    assert row["usage__rest"] == pytest.approx(0.5)
    assert row["coverage"] == pytest.approx(0.5)


def test_a_quality_label_that_states_name_is_counted(tmp_path: Path) -> None:
    path = _label_file(tmp_path / "s.npz", None, dense=[0, 0, 1, 1], quality=[0])
    out = _ground_truth_feature(path, states=["none", "rest"]).apply(
        _tracks({0: [0, 1, 2, 3]})
    )
    row = _row(out, 0)
    assert row["usage__none"] == pytest.approx(0.5)
    assert row["usage__rest"] == pytest.approx(0.5)
    assert row["coverage"] == pytest.approx(1.0)


def test_a_label_in_neither_states_nor_ignore_is_refused_without_quality_ids(
    tmp_path: Path,
) -> None:
    path = _label_file(tmp_path / "s.npz", None, dense=[0, 0, 1, 1])
    feature = _ground_truth_feature(path, states=["rest"])
    with pytest.raises(ValueError, match=r"nor ignore \[\]\. Add it"):
        _ = feature.apply(_tracks({0: [0, 1, 2, 3]}))


def test_a_refusal_names_the_quality_ids_the_file_added_to_ignore(
    tmp_path: Path,
) -> None:
    path = _label_file(tmp_path / "s.npz", None, dense=[0, 1, 2, 2], quality=[0])
    feature = _ground_truth_feature(path, states=["rest"])
    with pytest.raises(
        ValueError, match=r"nor ignore \[\] plus the file's quality_label_ids \[0\]"
    ):
        _ = feature.apply(_tracks({0: [0, 1, 2, 3]}))


def test_ignoring_every_other_label_than_the_quality_labels_is_refused(
    tmp_path: Path,
) -> None:
    path = _label_file(tmp_path / "s.npz", None, dense=[0, 0, 1, 1], quality=[1, 2])
    feature = _ground_truth_feature(path, ignore=["none"])
    with pytest.raises(
        ValueError,
        match=r"ignore \['none'\] plus the file's quality_label_ids \[1, 2\] removes",
    ):
        _ = feature.apply(_tracks({0: [0, 1, 2, 3]}))


def test_an_entry_without_a_label_file_is_refused(tmp_path: Path) -> None:
    path = _label_file(tmp_path / "s.npz", None, dense=[0, 1])
    feature = _ground_truth_feature(path)
    with pytest.raises(ValueError, match="no labels/behavior file"):
        _ = feature.apply(_tracks({0: [0, 1]}, sequence="other"))


# --- a column of another feature's output ---------------------------------------


def test_a_column_named_by_feature_is_joined_on_frame_and_id(tmp_path: Path) -> None:
    """The upstream run covers frames 0-5; frames 6 and 7 are unlabelled."""
    upstream = pd.DataFrame(
        {
            "frame": list(range(6)) * 2,
            "id": [0] * 6 + [1] * 6,
            "syllable": [3, 3, 4, 4, 4, 3] + [4] * 6,
        }
    )
    path = tmp_path / "s.parquet"
    _ = write_parquet_atomic(upstream, path)
    feature = LabelStatistics(
        params={
            "labels": ResultColumn(feature="arhmm", run_id="0.1-x", column="syllable"),
            "states": [3, 4],
            "fps": FPS,
        }
    )
    _ = feature.load_state(Path(), {}, {"labels": {ENTRY: path}})
    out = feature.apply(_tracks({0: list(range(8)), 1: list(range(8))}))

    first = _row(out, 0)
    assert first["n_frames"] == 8
    assert first["usage__3"] == pytest.approx(3 / 8)
    assert first["usage__4"] == pytest.approx(3 / 8)
    assert first["coverage"] == pytest.approx(0.75)
    assert first["p__3__4"] == pytest.approx(1.0)
    assert first["p__4__3"] == pytest.approx(1.0)
    assert _row(out, 1)["usage__4"] == pytest.approx(0.75)


def test_a_column_without_ids_is_scene_level(tmp_path: Path) -> None:
    upstream = pd.DataFrame({"frame": [0, 1, 2, 3], "cluster": [0, 0, 1, 1]})
    path = tmp_path / "s.parquet"
    _ = write_parquet_atomic(upstream, path)
    feature = LabelStatistics(
        params={
            "labels": ResultColumn(feature="global-kmeans", column="cluster"),
            "states": [0, 1],
            "fps": FPS,
        }
    )
    _ = feature.load_state(Path(), {}, {"labels": {ENTRY: path}})
    out = feature.apply(_tracks({0: [0, 1, 2, 3], 1: [2, 3]}))
    assert _row(out, 0)["usage__1"] == pytest.approx(0.5)
    assert _row(out, 1)["usage__1"] == pytest.approx(1.0)


# --- through run_feature --------------------------------------------------------


def _dataset(tmp_path: Path, kind: str = "behavior") -> Dataset:
    """One ``mosaic_v1`` entry ``seq`` with two individuals over 20 frames,
    and a label file of *kind* carrying the nested segments, per individual."""
    dataset = make_dataset(tmp_path / "dataset", name="labels")
    frames = np.arange(20)
    table = pd.DataFrame(
        {
            "frame": np.concatenate([frames, frames]),
            "time": np.concatenate([frames, frames]) / FPS,
            "id": np.repeat([0, 1], 20),
            "group": "",
            "sequence": "seq",
            "X": 10.0,
            "Y": 20.0,
        }
    )
    _ = ensure_track_schema(table, "mosaic_v1", strict=True)
    tracks_run = "convert-pixels.0.1-aaaaaaaaaa"
    tracks_root = tracks_variant_root(dataset.get_root("tracks"), tracks_run)
    tracks_path = tracks_root / f"{make_entry_key('', 'seq')}.parquet"
    _ = write_parquet_atomic(table, tracks_path)
    write_tracks_row(
        dataset,
        run_id=tracks_run,
        group="",
        sequence="seq",
        out_path=tracks_path,
        producer="convert-pixels",
        std_format="mosaic_v1",
        n_rows=len(table),
        carries_tracklets=None,
        camera="",
    )

    labels_run = "convert-labels-segments.0.1-bbbbbbbbbb"
    labels_root = labels_variant_root(dataset.get_root("labels") / kind, labels_run)
    labels_root.mkdir(parents=True, exist_ok=True)
    segments = LabelSegments(
        start_frame=np.array([0, 3, 12]),
        end_frame=np.array([10, 5, 14]),
        label=np.array([1, 2, 2]),
        individual=np.array([-1, 0, 1]),
    )
    labels_path = _label_file(
        labels_root / f"{make_entry_key('', 'seq')}.npz", segments
    )
    write_labels_row(
        dataset,
        run_id=labels_run,
        group="",
        sequence="seq",
        out_path=labels_path,
        producer="convert-labels-segments",
        label_kind=kind,
        label_format="dense",
        n_frames=20,
    )
    return dataset


def test_it_runs_through_run_feature(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path)
    result = run_feature(
        dataset, LabelStatistics(params={"fps": FPS, "ignore": ["none"]})
    )
    assert result.run_id
    assert not result.failed_entries
    (parquet,) = feature_run_root(dataset, result.feature, result.run_id).glob(
        "*.parquet"
    )
    out = pd.read_parquet(parquet)
    assert out["sequence"].tolist() == ["seq", "seq"]
    first, second = _row(out, 0), _row(out, 1)
    assert first["usage__rest"] == pytest.approx(0.5)
    assert first["usage__groom"] == pytest.approx(0.1)
    assert first["coverage"] == pytest.approx(0.5)
    assert second["coverage"] == pytest.approx(0.6)
    assert second["p__rest__groom"] == pytest.approx(1.0)


def test_a_label_kind_other_than_behavior_resolves_through_its_own_index(
    tmp_path: Path,
) -> None:
    """Labels converted under ``labels/segments/`` are found by naming the kind,
    and are not what the default ``behavior`` kind resolves to."""
    dataset = _dataset(tmp_path, kind="segments")
    result = run_feature(
        dataset,
        LabelStatistics(
            params={"labels": {"kind": "segments"}, "fps": FPS, "ignore": ["none"]}
        ),
    )
    assert result.run_id
    assert not result.failed_entries
    (parquet,) = feature_run_root(dataset, result.feature, result.run_id).glob(
        "*.parquet"
    )
    assert _row(pd.read_parquet(parquet), 1)["coverage"] == pytest.approx(0.6)
    with pytest.raises(FileNotFoundError, match="kind='behavior'"):
        _ = run_feature(dataset, LabelStatistics(params={"fps": FPS}))


def test_a_repeat_is_the_same_run_and_another_setting_is_not(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path)
    first = run_feature(dataset, LabelStatistics(params={"fps": FPS}))
    again = run_feature(dataset, LabelStatistics(params={"fps": FPS}))
    assert first.run_id == again.run_id
    other = run_feature(
        dataset, LabelStatistics(params={"fps": FPS, "min_bout_frames": 2})
    )
    assert other.run_id != first.run_id


class _Syllables:
    """A stand-in upstream: a per-frame categorical column, as ``arhmm`` writes.

    State 3 on frames 0-4 and 4 after, for every individual.
    """

    name = "test-syllables"
    version = "0.1"
    parallelizable = False
    scope_dependent = False
    accepts_overlap = False
    emits: EmitsLevel = "individual"
    consumed_roots: tuple[str, ...] = ()

    class Inputs(Inputs[TrackInput]):
        pass

    class Params(Params):
        pass

    def __init__(self) -> None:
        self._inputs = self.Inputs(("tracks",))
        self._params = self.Params.from_overrides(None)

    @property
    def inputs(self) -> _Syllables.Inputs:
        return self._inputs

    @property
    def params(self) -> _Syllables.Params:
        return self._params

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        return True

    def fit(self, inputs: InputStream) -> None:
        pass

    def save_state(self, run_root: Path) -> None:
        pass

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        frame = df["frame"].to_numpy()
        return pd.DataFrame(
            {"frame": frame, "id": df["id"].to_numpy(), "syllable": 3 + (frame >= 5)}
        )


def test_a_column_of_an_upstream_run_is_read_through_its_lookup(
    tmp_path: Path,
) -> None:
    """The ResultColumn names a run; run_feature resolves it to each entry's file."""
    dataset = _dataset(tmp_path)
    upstream = run_feature(dataset, _Syllables())
    column = ResultColumn(column="syllable").from_result(upstream)
    result = run_feature(
        dataset,
        LabelStatistics(params={"labels": column, "states": [3, 4], "fps": FPS}),
    )
    assert result.run_id
    assert not result.failed_entries
    (parquet,) = feature_run_root(dataset, result.feature, result.run_id).glob(
        "*.parquet"
    )
    row = _row(pd.read_parquet(parquet), 1)
    assert row["usage__3"] == pytest.approx(0.25)
    assert row["usage__4"] == pytest.approx(0.75)
    assert row["p__3__4"] == pytest.approx(1.0)
    assert row["bout_mean_s__4"] == pytest.approx(1.5)


# --- remap and mask on the labels source ----------------------------------------


def _controlled(path: Path, **controls: object) -> LabelStatistics:
    return _ground_truth_feature(
        path, ignore=["none"], labels={"kind": "behavior", **controls}
    )


def test_a_masked_label_beside_a_label_of_minus_one_has_no_bouts(
    tmp_path: Path,
) -> None:
    """unsure unsure rest rest groom groom, groom masked: its frames are unlabelled."""
    path = tmp_path / "s.npz"
    atomic_savez(
        path,
        labels=np.array([-1, -1, 1, 1, 2, 2]),
        label_ids=np.array([-1, 1, 2]),
        label_names=np.array(["unsure", "rest", "groom"], dtype=object),
    )
    feature = _ground_truth_feature(path, labels={"kind": "behavior", "mask": [2]})
    row = _row(feature.apply(_tracks({0: list(range(6))})), 0)
    assert (row["bouts__unsure"], row["bouts__rest"]) == (1, 1)
    assert row["usage__unsure"] == pytest.approx(2 / 6)
    assert row["bouts__groom"] == 0
    assert row["usage__groom"] == 0.0
    assert row["coverage"] == pytest.approx(4 / 6)


def test_a_remapped_dense_label_counts_as_its_target(tmp_path: Path) -> None:
    path = _label_file(tmp_path / "s.npz", None, dense=[0, 0, 1, 1, 1, 2, 2, 0, 0, 0])
    row = _row(_controlled(path, remap={2: 1}).apply(_tracks({0: list(range(10))})), 0)
    assert row["usage__rest"] == pytest.approx(0.5)
    assert (row["bouts__rest"], row["bouts__groom"]) == (1, 0)


def test_masked_segments_are_dropped(tmp_path: Path) -> None:
    path = _label_file(tmp_path / "s.npz", _segments())
    row = _row(_controlled(path, mask=[2]).apply(_tracks({0: list(range(20))})), 0)
    assert (row["n_bouts"], row["bouts__rest"], row["bouts__groom"]) == (1, 1, 0)
    assert row["coverage"] == pytest.approx(0.5)


def test_remapped_segments_take_their_target(tmp_path: Path) -> None:
    path = _label_file(tmp_path / "s.npz", _segments())
    row = _row(_controlled(path, remap={2: 1}).apply(_tracks({0: list(range(20))})), 0)
    assert (row["bouts__rest"], row["bouts__groom"]) == (3, 0)


def test_masked_events_are_dropped(tmp_path: Path) -> None:
    path = _event_file(tmp_path / "s.npz")
    out = _controlled(path, mask=[2]).apply(
        _tracks({0: list(range(10)), 1: list(range(10))})
    )
    first, second = _row(out, 0), _row(out, 1)
    assert first["usage__rest"] == pytest.approx(0.4)
    assert first["bouts__groom"] == second["bouts__groom"] == 0
    assert second["usage__rest"] == pytest.approx(0.1)


# --- a table without an id ------------------------------------------------------


def _group_table(states: Sequence[object]) -> pd.DataFrame:
    """One row per frame of a group-level table: no ``id``, a ``state`` column."""
    return _column_table({0: states}).drop(columns="id")


_GROUP_STATES = [0, 0, 1, 1, 1, 0, 0, 1]


def test_a_table_without_an_id_is_one_series_and_gives_one_row() -> None:
    out = _column_feature(states=[0, 1]).apply(_group_table(_GROUP_STATES))

    assert "id" not in out.columns
    assert out[["group", "sequence"]].values.tolist() == [[ENTRY[0], ENTRY[1]]]
    with_id = _column_feature(states=[0, 1]).apply(_column_table({0: _GROUP_STATES}))
    pd.testing.assert_frame_equal(out, with_id.drop(columns="id"))


def test_a_table_without_an_id_reads_its_frame_rate_from_time() -> None:
    table = _group_table([0, 0, 1, 1])
    table["time"] = table["frame"] / 25.0
    feature = LabelStatistics(
        params={"labels": ResultColumn(column="state"), "states": [0, 1]}
    )
    _ = feature.load_state(Path(), {}, {})

    [row] = feature.apply(table).to_dict("records")

    assert row["bout_mean_s__0"] == pytest.approx(2 / 25.0)


def _two_subgroups() -> pd.DataFrame:
    """Two rows per frame, one per value of ``event``, each with its own states."""
    first = _group_table([0, 0, 1, 1, 1, 0]).assign(event=3)
    second = _group_table([1, 1, 1, 0, 0, 0]).assign(event=7)
    return pd.concat([first, second], ignore_index=True)


def test_a_subgroup_column_keys_one_row_per_value() -> None:
    table = _two_subgroups()
    out = _column_feature(states=[0, 1], subgroup_col="event").apply(table)

    assert list(out.columns[:3]) == ["group", "sequence", "event"]
    assert out["event"].tolist() == [3, 7]
    alone = _column_feature(states=[0, 1])
    for value, row in zip((3, 7), out.to_dict("records")):
        expected = alone.apply(table[table["event"] == value]).iloc[0]
        for column in expected.index:
            if column not in ("group", "sequence"):
                assert row[column] == pytest.approx(expected[column], nan_ok=True)


def test_rows_sharing_a_frame_without_a_subgroup_column_are_refused_naming_it() -> None:
    with pytest.raises(ValueError, match="two rows on frame 0.*subgroup_col"):
        _ = _column_feature(states=[0, 1]).apply(_two_subgroups())


def test_a_subgroup_column_beside_an_id_is_refused() -> None:
    table = _column_table({0: [0, 1, 1]}).assign(event=3)
    with pytest.raises(ValueError, match="subgroup_col.*id"):
        _ = _column_feature(states=[0, 1], subgroup_col="event").apply(table)


def test_a_subgroup_column_the_input_lacks_is_refused() -> None:
    with pytest.raises(ValueError, match="event"):
        _ = _column_feature(states=[0, 1], subgroup_col="event").apply(
            _group_table(_GROUP_STATES)
        )


@pytest.mark.parametrize(
    "column",
    [
        "id",
        "id1",
        "id2",
        "perspective",
        "group",
        "sequence",
        "n_frames",
        "usage__a",
        "p__a__b",
    ],
)
def test_a_subgroup_column_named_like_an_output_column_is_refused(
    column: str,
) -> None:
    with pytest.raises(ValidationError, match="subgroup_col"):
        _ = LabelStatistics(
            params={
                "labels": ResultColumn(column="state"),
                "states": [0, 1],
                "subgroup_col": column,
            }
        )


_PAIR_KEYS = ["id1", "id2", "perspective"]

# Two perspectives of one unswapped pair, and the mirrored row of the first.
_PAIR_SERIES: dict[tuple[int, int, int], list[int]] = {
    (0, 1, 0): [0, 0, 1, 1, 1, 0],
    (0, 1, 1): [1, 1, 1, 0, 0, 0],
    (1, 0, 1): [0, 1, 0, 1, 0, 1],
}


def _pair_table(
    states: Mapping[tuple[int, int, int], Sequence[object]],
    frames: Mapping[tuple[int, int, int], list[int]] | None = None,
) -> pd.DataFrame:
    """One row per (frame, pair), keyed by ``id1``, ``id2`` and ``perspective``."""
    parts: list[pd.DataFrame] = []
    for (first, second, perspective), values in states.items():
        key = (first, second, perspective)
        table = _group_table(values)
        frame = (frames or {}).get(key, list(range(len(values))))
        table["frame"] = frame
        table["time"] = [f / FPS for f in frame]
        parts.append(table.assign(id1=first, id2=second, perspective=perspective))
    return pd.concat(parts, ignore_index=True)


def _series_rows(table: pd.DataFrame, key: tuple[int, int, int]) -> pd.DataFrame:
    """The rows of the pair series *key*, without its key columns."""
    first, second, perspective = key
    chosen = (
        (table["id1"] == first)
        & (table["id2"] == second)
        & (table["perspective"] == perspective)
    )
    return table[chosen].drop(columns=_PAIR_KEYS).reset_index(drop=True)


def _assert_row_of(out: pd.DataFrame, position: int, alone: pd.DataFrame) -> None:
    """The row of *out* at *position* holds the statistics of the row of *alone*."""
    assert len(alone) == 1
    for column in alone.columns:
        if column not in ("group", "sequence"):
            expected = pytest.approx(alone[column].iloc[0], nan_ok=True)
            assert out[column].iloc[position] == expected, column


def test_pair_rows_give_one_row_per_pair_and_perspective() -> None:
    table = _pair_table(_PAIR_SERIES)
    feature = _column_feature(states=[0, 1])

    out = feature.apply(table)

    assert list(out.columns[:5]) == ["group", "sequence", *_PAIR_KEYS]
    assert out[_PAIR_KEYS].to_numpy().tolist() == [[0, 1, 0], [0, 1, 1], [1, 0, 1]]
    for position, key in enumerate(sorted(_PAIR_SERIES)):
        _assert_row_of(out, position, feature.apply(_series_rows(table, key)))


def test_pair_rows_in_any_order_give_the_same_rows() -> None:
    table = _pair_table(_PAIR_SERIES)
    feature = _column_feature(states=[0, 1])
    shuffled = table.sample(frac=1.0, random_state=1)

    pd.testing.assert_frame_equal(feature.apply(shuffled), feature.apply(table))


def test_a_bout_of_interleaved_pairs_lasts_as_it_does_for_the_pair_alone() -> None:
    """No ``fps``: each pair's seconds come from its own rows' ``time``."""
    states = {(0, 1, 0): [0, 0, 0, 1, 1, 1], (1, 0, 1): [1, 1, 0, 0, 1, 1]}
    table = _pair_table(states, {(1, 0, 1): [0, 1, 2, 6, 7, 8]})
    table = table.sort_values(["frame", "id1"], kind="stable").reset_index(drop=True)
    feature = LabelStatistics(
        params={"labels": ResultColumn(column="state"), "states": [0, 1]}
    )
    _ = feature.load_state(Path(), {}, {})

    out = feature.apply(table)

    for position, key in enumerate(sorted(states)):
        alone = feature.apply(_series_rows(table, key))
        for column in ("bout_mean_s__0", "bout_mean_s__1", "rate_per_min__1"):
            expected = pytest.approx(alone[column].iloc[0])
            assert out[column].iloc[position] == expected, column


def _pair_input() -> pd.DataFrame:
    return _pair_table(_PAIR_SERIES).drop(columns="state")


def _joined_feature(tmp_path: Path, upstream: pd.DataFrame) -> LabelStatistics:
    path = tmp_path / "s.parquet"
    _ = write_parquet_atomic(upstream, path)
    feature = LabelStatistics(
        params={
            "labels": ResultColumn(feature="arhmm", run_id="0.1-x", column="syllable"),
            "states": [3, 4],
            "fps": FPS,
        }
    )
    _ = feature.load_state(Path(), {}, {"labels": {ENTRY: path}})
    return feature


def test_a_column_of_a_pair_output_is_joined_on_frame_and_every_pair_key(
    tmp_path: Path,
) -> None:
    upstream = _pair_table(_PAIR_SERIES)
    upstream = upstream.assign(syllable=upstream["state"] + 3)
    feature = _joined_feature(tmp_path, upstream[["frame", *_PAIR_KEYS, "syllable"]])

    out = feature.apply(_pair_input())

    expected = [sum(values) / len(values) for _, values in sorted(_PAIR_SERIES.items())]
    assert out["usage__4"].tolist() == pytest.approx(expected)


def test_a_column_without_identity_columns_is_joined_on_frame_for_every_pair(
    tmp_path: Path,
) -> None:
    upstream = pd.DataFrame({"frame": range(6), "syllable": [3, 3, 3, 4, 4, 4]})
    feature = _joined_feature(tmp_path, upstream)

    out = feature.apply(_pair_input())

    assert out["usage__4"].tolist() == pytest.approx([0.5, 0.5, 0.5])


@pytest.mark.parametrize(
    "keys", [["id"], ["id1", "id2"], ["id1"], ["perspective"]], ids="+".join
)
def test_a_column_keyed_unlike_the_pairs_is_refused(
    tmp_path: Path, keys: list[str]
) -> None:
    upstream = pd.DataFrame({"frame": range(6), "syllable": 3})
    feature = _joined_feature(tmp_path, upstream.assign(**{key: 0 for key in keys}))

    with pytest.raises(ValueError) as raised:
        _ = feature.apply(_pair_input())

    message = str(raised.value)
    assert str(keys) in message
    assert str(_PAIR_KEYS) in message


def test_scene_level_segments_count_for_every_pair(tmp_path: Path) -> None:
    segments = LabelSegments(
        start_frame=np.array([0, 3]),
        end_frame=np.array([2, 5]),
        label=np.array([1, 2]),
        individual=np.array([-1, -1]),
    )
    path = _label_file(tmp_path / "s.npz", segments)

    out = _ground_truth_feature(path, ignore=["none"]).apply(_pair_input())

    assert out["bouts__rest"].tolist() == [1, 1, 1]
    assert out["bouts__groom"].tolist() == [1, 1, 1]


def test_scene_level_events_count_for_every_pair(tmp_path: Path) -> None:
    path = tmp_path / "s.npz"
    atomic_savez(
        path,
        label_format="individual_pair_v1",
        frames=np.array([0, 1, 4]),
        labels=np.array([1, 1, 2]),
        individual_ids=np.full((3, 2), -1),
        label_ids=LABEL_IDS,
        label_names=LABEL_NAMES,
    )

    out = _ground_truth_feature(path, ignore=["none"]).apply(_pair_input())

    assert out["usage__rest"].tolist() == pytest.approx([2 / 6] * 3)
    assert out["usage__groom"].tolist() == pytest.approx([1 / 6] * 3)


@pytest.mark.parametrize(
    ("kind", "count"), [("segments", 1), ("events", 6)], ids=["segments", "events"]
)
def test_a_label_naming_an_individual_refuses_a_table_of_pairs(
    tmp_path: Path, kind: str, count: int
) -> None:
    if kind == "segments":
        segments = LabelSegments(
            start_frame=np.array([0, 3]),
            end_frame=np.array([2, 5]),
            label=np.array([1, 2]),
            individual=np.array([-1, 0]),
        )
        path = _label_file(tmp_path / "s.npz", segments)
    else:
        path = _event_file(tmp_path / "s.npz")
    feature = _ground_truth_feature(path, ignore=["none"])

    with pytest.raises(ValueError, match=rf"{count} {kind}.*pairs.*scene-level"):
        _ = feature.apply(_pair_input())


def test_a_subgroup_column_beside_pair_keys_is_refused() -> None:
    table = _pair_table(_PAIR_SERIES).assign(event=3)
    with pytest.raises(ValueError, match="subgroup_col.*id1"):
        _ = _column_feature(states=[0, 1], subgroup_col="event").apply(table)


def test_a_null_pair_key_is_refused() -> None:
    table = _pair_table(_PAIR_SERIES).astype({"id2": "float64"})
    table.loc[0, "id2"] = np.nan
    with pytest.raises(ValueError, match="no id2"):
        _ = _column_feature(states=[0, 1]).apply(table)


def test_a_table_with_an_id_and_pair_keys_is_keyed_by_id() -> None:
    plain = _column_table({0: [0, 0, 1, 1], 1: [1, 1, 0, 0]})
    mixed = plain.assign(id1=0, id2=1, perspective=0)
    feature = _column_feature(states=[0, 1])

    pd.testing.assert_frame_equal(feature.apply(mixed), feature.apply(plain))


@pytest.mark.parametrize(
    "table",
    [
        _pair_table(_PAIR_SERIES),
        _column_table({0: [0, 0, 1, 1]}),
        _column_table({0: [0, 0, 1, 1]}).assign(id1=0, id2=1, perspective=0),
        _group_table([0, 0, 1, 1]),
    ],
    ids=["pairs", "individuals", "id-and-pair-keys", "no-identity"],
)
def test_the_output_holds_the_declared_columns(table: pd.DataFrame) -> None:
    feature = _column_feature(states=[0, 1])
    fields = contract_fields(LabelStatistics.requires, LabelStatistics.provides)
    columns = frozenset(str(column) for column in table.columns)
    predicted = output_columns(
        LabelStatistics.provides,
        ColumnSet(guaranteed=columns, possible=columns),
        param_values(feature.params, fields),
    )

    assert_writes_declared_columns("label-statistics", predicted, feature.apply(table))


def test_a_null_subgroup_is_refused() -> None:
    table = _two_subgroups().astype({"event": "float64"})
    table.loc[0, "event"] = np.nan
    with pytest.raises(ValueError, match="event"):
        _ = _column_feature(states=[0, 1], subgroup_col="event").apply(table)


def test_a_dense_label_file_labels_a_table_without_an_id(tmp_path: Path) -> None:
    path = _label_file(tmp_path / "s.npz", None, dense=[0, 0, 1, 1, 1, 2, 2, 0, 0, 0])
    out = _ground_truth_feature(path, ignore=["none"]).apply(
        _tracks({0: list(range(10))}).drop(columns="id")
    )

    [row] = out.to_dict("records")
    assert "id" not in out.columns
    assert row["usage__rest"] == pytest.approx(0.3)
    assert row["usage__groom"] == pytest.approx(0.2)
    assert row["p__rest__groom"] == pytest.approx(1.0)


def test_a_segment_naming_an_individual_refuses_a_table_without_an_id(
    tmp_path: Path,
) -> None:
    """Such a table takes scene-level labels only; dropping one would read as no bouts."""
    segments = LabelSegments(
        start_frame=np.array([0, 12]),
        end_frame=np.array([10, 14]),
        label=np.array([1, 2]),
        individual=np.array([-1, 0]),
    )
    path = _label_file(tmp_path / "s.npz", segments)
    with pytest.raises(ValueError, match=r"1 segments.*only scene-level"):
        _ = _ground_truth_feature(path, ignore=["none"]).apply(
            _tracks({0: list(range(20))}).drop(columns="id")
        )


def test_events_naming_an_individual_refuse_a_table_without_an_id(
    tmp_path: Path,
) -> None:
    """Every event of this file has a subject, so none could count for the one series."""
    path = _event_file(tmp_path / "s.npz")
    with pytest.raises(ValueError, match=r"6 events.*only scene-level"):
        _ = _ground_truth_feature(path, ignore=["none"]).apply(
            _tracks({0: list(range(10))}).drop(columns="id")
        )


def test_scene_level_segments_label_a_table_without_an_id(tmp_path: Path) -> None:
    segments = LabelSegments(
        start_frame=np.array([0, 12]),
        end_frame=np.array([10, 14]),
        label=np.array([1, 2]),
        individual=np.array([-1, -1]),
    )
    path = _label_file(tmp_path / "s.npz", segments)
    out = _ground_truth_feature(path, ignore=["none"]).apply(
        _tracks({0: list(range(20))}).drop(columns="id")
    )

    [row] = out.to_dict("records")
    assert (row["bouts__rest"], row["bouts__groom"]) == (1, 1)


def test_a_column_of_another_output_is_joined_on_the_subgroup(tmp_path: Path) -> None:
    table = _two_subgroups().drop(columns="state")
    upstream = pd.DataFrame(
        {
            "frame": list(range(6)) * 2,
            "event": [3] * 6 + [7] * 6,
            "syllable": [3, 3, 4, 4, 4, 3] + [4, 4, 4, 3, 3, 3],
        }
    )
    path = tmp_path / "s.parquet"
    _ = write_parquet_atomic(upstream, path)
    feature = LabelStatistics(
        params={
            "labels": ResultColumn(feature="arhmm", run_id="0.1-x", column="syllable"),
            "states": [3, 4],
            "subgroup_col": "event",
            "fps": FPS,
        }
    )
    _ = feature.load_state(Path(), {}, {"labels": {ENTRY: path}})

    out = feature.apply(table)

    assert out["event"].tolist() == [3, 7]
    assert out["usage__4"].tolist() == pytest.approx([3 / 6, 3 / 6])
    assert out["p__4__3"].tolist() == pytest.approx([1.0, 1.0])
    assert out["bouts__3"].tolist() == [2, 1]


def test_it_emits_the_level_of_its_input_and_needs_no_id() -> None:
    assert LabelStatistics.emits == "as-input"
    assert Column("id") not in LabelStatistics.requires
    assert ParamColumn("subgroup_col") in LabelStatistics.requires


def test_the_subgroup_refusal_covers_every_column_the_output_provides() -> None:
    provides = LabelStatistics.provides
    names = [
        a.name if isinstance(a, Column) else f"{a.prefix}state"
        for a in provides.adds
        if isinstance(a, (Column, Prefix))
    ]
    names += [
        f"{c.column.prefix}state"
        for c in provides.conditional
        if isinstance(c.column, Prefix)
    ]
    assert len(names) > 2

    for name in names:
        with pytest.raises(ValidationError, match="column of the output"):
            LabelStatistics(params={"fps": FPS, "subgroup_col": name})


def test_the_subgroup_column_enters_the_identity_only_when_set() -> None:
    plain = LabelStatistics(params={"fps": FPS})
    grouped = LabelStatistics(params={"fps": FPS, "subgroup_col": "event"})

    assert "subgroup_col" not in plain.params.identity_dump()
    assert grouped.params.identity_dump()["subgroup_col"] == "event"


# --- the transitions option ----------------------------------------------------


def _with_transitions(transitions: bool) -> tuple[LabelStatistics, pd.DataFrame]:
    """A feature over two individuals whose states follow one another."""
    table = _column_table({0: [0, 0, 1, 1, 0, 2, 2], 1: [2, 1, 1, 0, 0, 0, 2]})
    return _column_feature(states=[0, 1, 2], transitions=transitions), table


def test_without_transitions_only_the_transition_columns_are_left_out() -> None:
    with_them, table = _with_transitions(True)
    without, _ = _with_transitions(False)
    full = with_them.apply(table)
    dropped = [name for name in full.columns if str(name).startswith("p__")]
    assert len(dropped) == 6
    assert (full["transition_entropy"] > 0).any()

    pd.testing.assert_frame_equal(without.apply(table), full.drop(columns=dropped))


@pytest.mark.parametrize("transitions", [True, False])
def test_the_declaration_holds_the_transition_columns_only_when_written(
    transitions: bool,
) -> None:
    feature, table = _with_transitions(transitions)
    fields = contract_fields(LabelStatistics.requires, LabelStatistics.provides)
    columns = frozenset(str(column) for column in table.columns)
    predicted = output_columns(
        LabelStatistics.provides,
        ColumnSet(guaranteed=columns, possible=columns),
        param_values(feature.params, fields),
    )

    assert_writes_declared_columns("label-statistics", predicted, feature.apply(table))
    assert ("p__" in predicted.guaranteed_prefixes) == transitions
    assert ("p__" in predicted.possible_prefixes) == transitions


# --- a group-level recipe -------------------------------------------------------

_GROUP_RECIPE_STEPS: list[dict[str, object]] = [
    {
        "id": "shoal",
        "type": "feature",
        "feature": "collective-motion-metrics",
        "inputs": ["tracks"],
    },
    {
        "id": "states",
        "type": "feature",
        "feature": "arhmm",
        "inputs": [{"step": "shoal"}],
        "params": {"n_states": 2, "n_iter": 5, "backend": "numpy"},
    },
    {
        "id": "dwell",
        "type": "feature",
        "feature": "label-statistics",
        "inputs": [{"step": "states"}],
        "params": {"labels": {"column": "syllable"}, "states": [0, 1]},
    },
]


def test_a_recipe_of_group_metrics_states_and_statistics_plans() -> None:
    recipe = Recipe.model_validate({"steps": _GROUP_RECIPE_STEPS})

    assert check_recipe(recipe) == ()
    levels = resolved_levels(recipe, declaration_catalog())
    assert levels["dwell"] == levels["states"] == levels["shoal"] == "global"


def test_group_metrics_run_through_states_to_one_row_per_entry(
    tmp_path: Path,
) -> None:
    dataset = make_dataset(tmp_path / "dataset", name="group")
    add_tracks_variant(dataset, "convert-pixels.0.1-aaaaaaaaaa", "s1", "s2", n_rows=120)

    metrics = run_feature(dataset, CollectiveMotionMetrics())
    states = run_feature(
        dataset,
        ArHmmFeature(
            ArHmmFeature.Inputs((metrics,)),
            {"n_states": 2, "n_iter": 5, "backend": "numpy"},
        ),
    )
    result = run_feature(
        dataset,
        LabelStatistics(
            LabelStatistics.Inputs((states,)),
            {"labels": ResultColumn(column="syllable"), "states": [0, 1]},
        ),
    )

    assert result.run_id
    assert not result.failed_entries
    out = pd.concat(result_outputs(dataset, result).values(), ignore_index=True)
    assert sorted(out["sequence"]) == ["s1", "s2"]
    assert "id" not in out.columns
    assert (out["n_frames"] == 120).all()
    assert np.allclose(out["usage__0"] + out["usage__1"], 1.0)


# --- collected states -----------------------------------------------------------


def _stream(*tables: pd.DataFrame) -> InputStream:
    """The fit stream over *tables*, one entry each."""
    entries = [(f"entry-{index}", table) for index, table in enumerate(tables)]
    return InputStream(lambda: iter(entries), n_entries=len(entries))


def _entry(sequence: str, states: Sequence[object]) -> pd.DataFrame:
    """The column table of one individual over the entry *sequence*."""
    return _column_table({0: states}).assign(sequence=sequence)


def _collecting(run_root: Path, **params: object) -> LabelStatistics:
    """A feature that collects its states, with nothing saved under *run_root*."""
    feature = LabelStatistics(
        params={"labels": ResultColumn(column="state"), "fps": FPS, **params}
    )
    assert not feature.load_state(run_root, {}, {})
    return feature


def _collected(
    run_root: Path, *tables: pd.DataFrame, **params: object
) -> LabelStatistics:
    """A collecting feature fitted on *tables*, its states saved under *run_root*."""
    feature = _collecting(run_root, **params)
    feature.fit(_stream(*tables))
    feature.save_state(run_root)
    return feature


def _state_columns(out: pd.DataFrame) -> list[str]:
    return [
        name.removeprefix("usage__")
        for name in map(str, out.columns)
        if name.startswith("usage__")
    ]


def test_entries_that_show_different_states_get_the_same_columns(
    tmp_path: Path,
) -> None:
    first, second = _entry("a", [2, 2, 0]), _entry("b", [1, 1, 1])
    feature = _collected(tmp_path, first, second)

    one, two = feature.apply(first), feature.apply(second)

    assert one.columns.tolist() == two.columns.tolist()
    assert _state_columns(one) == ["0", "1", "2"]
    assert _row(one, 0)["usage__1"] == 0.0
    assert _row(two, 0)["usage__0"] == 0.0
    assert _row(two, 0)["usage__1"] == pytest.approx(1.0)


def test_collected_states_are_integers_then_strings_in_order(tmp_path: Path) -> None:
    """A float column holds ``2.0``, which reads as the state 2."""
    feature = _collected(tmp_path, _entry("a", [10, "b"]), _entry("b", [2.0, "a", "B"]))

    out = feature.apply(_entry("a", [10, "b"]))

    assert _state_columns(out) == ["2", "10", "B", "a", "b"]


def test_an_ignored_value_gives_no_column_and_a_null_lowers_coverage(
    tmp_path: Path,
) -> None:
    table = _entry("a", [0.0, 1.0, np.nan, 9.0])
    feature = _collected(tmp_path, table, ignore=[9])

    row = _row(feature.apply(table), 0)

    assert [name for name in row.index if str(name).startswith("usage__")] == [
        "usage__0",
        "usage__1",
    ]
    assert row["coverage"] == pytest.approx(0.5)


def test_an_empty_entry_adds_no_state(tmp_path: Path) -> None:
    table = _entry("a", [1])
    feature = _collected(tmp_path, table.iloc[:0], table)

    assert _state_columns(feature.apply(table)) == ["1"]


@pytest.mark.parametrize(
    ("values", "match"),
    [
        pytest.param(
            [0.0, 1.5], r"'state'.*\('', 'a'\).*holds 1\.5", id="a-fractional-value"
        ),
        pytest.param([np.nan, np.nan], "no value", id="no-value"),
        pytest.param([9, 9], "no value", id="only-ignored-values"),
        pytest.param(["rear up", "rear_up"], "both be spelled", id="one-suffix"),
        pytest.param([1, "1"], "both be spelled", id="an-integer-and-its-text"),
        pytest.param(
            list(range(10, 1011)), "looks like a measurement", id="a-measurement"
        ),
    ],
)
def test_a_scope_without_a_usable_vocabulary_is_refused(
    values: list[object], match: str, tmp_path: Path
) -> None:
    feature = _collecting(tmp_path, ignore=[9])

    with pytest.raises(ValueError, match=match):
        feature.fit(_stream(_entry("a", values)))


def test_a_thousand_states_are_collected_beside_ignored_values(tmp_path: Path) -> None:
    """The limit counts the states, so ``ignore`` can bring a column under it."""
    table = _entry("a", list(range(1001)))
    feature = _collected(tmp_path, table, ignore=[1000], transitions=False)

    assert len(_state_columns(feature.apply(table))) == 1000


def test_pair_rows_collect_their_states(tmp_path: Path) -> None:
    table = _pair_table(_PAIR_SERIES)
    feature = _collected(tmp_path, table)

    pd.testing.assert_frame_equal(
        feature.apply(table), _column_feature(states=[0, 1]).apply(table)
    )


def test_a_second_object_reads_the_saved_states(tmp_path: Path) -> None:
    table = _entry("a", [3, "x", 3])
    first = _collected(tmp_path, table)

    second = LabelStatistics(
        params={"labels": ResultColumn(column="state"), "fps": FPS}
    )
    assert second.load_state(tmp_path, {}, {})

    assert json.loads((tmp_path / "states.json").read_text()) == [3, "x"]
    pd.testing.assert_frame_equal(second.apply(table), first.apply(table))


def test_an_empty_root_after_a_load_holds_no_states(tmp_path: Path) -> None:
    """A fit run again offers an empty root, which forgets the loaded states."""
    table = _entry("a", [0])
    _ = _collected(tmp_path / "saved", table)
    feature = LabelStatistics(
        params={"labels": ResultColumn(column="state"), "fps": FPS}
    )
    assert feature.load_state(tmp_path / "saved", {}, {})

    assert not feature.load_state(tmp_path / "empty", {}, {})
    with pytest.raises(RuntimeError, match="not collected"):
        _ = feature.apply(table)


@pytest.mark.parametrize(
    "params",
    [
        pytest.param({}, id="ground-truth"),
        pytest.param({"labels": {"column": "state"}, "states": [0]}, id="named-states"),
    ],
)
def test_a_step_that_does_not_collect_keeps_no_state(
    params: dict[str, object], tmp_path: Path
) -> None:
    feature = LabelStatistics(params=params)

    assert feature.load_state(tmp_path, {}, {})
    feature.fit(_stream(_entry("a", [0, 1])))
    feature.save_state(tmp_path)

    assert not feature.scope_dependent
    assert list(tmp_path.iterdir()) == []


def _outputs(dataset: Dataset, feature: LabelStatistics) -> pd.DataFrame:
    result = run_feature(dataset, feature)
    assert result.run_id
    assert not result.failed_entries
    (parquet,) = feature_run_root(dataset, result.feature, result.run_id).glob(
        "*.parquet"
    )
    return pd.read_parquet(parquet)


def test_a_run_that_collects_equals_the_run_that_names_the_states(
    tmp_path: Path,
) -> None:
    """A column of a named feature, collected and named."""
    dataset = _dataset(tmp_path)
    upstream = run_feature(dataset, _Syllables())
    column = ResultColumn(column="syllable").from_result(upstream)

    collected = _outputs(
        dataset, LabelStatistics(params={"labels": column, "fps": FPS})
    )
    named = _outputs(
        dataset,
        LabelStatistics(params={"labels": column, "states": [3, 4], "fps": FPS}),
    )

    pd.testing.assert_frame_equal(collected, named)


class _States(_Syllables):
    """A stand-in upstream whose output carries its entry, with the values given."""

    name = "test-states"

    def __init__(self, values: Sequence[object]) -> None:
        super().__init__()
        self._values = tuple(values)

    @override
    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        frame = df["frame"].to_numpy()
        values = [self._values[int(at) % len(self._values)] for at in frame]
        return df[["frame", "time", "id", "group", "sequence"]].assign(
            state=pd.Series(values, index=df.index)
        )


@pytest.mark.parametrize("named", [True, False], ids=["a-named-feature", "the-input"])
def test_a_column_of_the_input_and_of_a_named_feature_collect_alike(
    named: bool, tmp_path: Path
) -> None:
    dataset = _dataset(tmp_path)
    upstream = run_feature(dataset, _States([5, 7, 7, 5]))
    feature = (
        LabelStatistics(
            params={"labels": ResultColumn(column="state").from_result(upstream)}
        )
        if named
        else LabelStatistics(
            LabelStatistics.Inputs((upstream,)),
            params={"labels": ResultColumn(column="state")},
        )
    )

    out = _outputs(dataset, feature)

    assert _state_columns(out) == ["5", "7"]
    assert _row(out, 0)["usage__5"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("values", "match"),
    [
        pytest.param([0.5], "holds 0\\.5", id="a-fractional-value"),
        pytest.param([np.nan], "no value", id="no-value"),
        pytest.param(["rear up", "rear_up"], "both be spelled", id="one-suffix"),
    ],
)
def test_a_refused_vocabulary_writes_no_output(
    values: list[object], match: str, tmp_path: Path
) -> None:
    dataset = _dataset(tmp_path)
    upstream = run_feature(dataset, _States(values))
    feature = LabelStatistics(
        params={"labels": ResultColumn(column="state").from_result(upstream)}
    )

    with pytest.raises(ValueError, match=match):
        _ = run_feature(dataset, feature)

    features = dataset.get_root("features")
    assert list(features.glob("label-statistics*/**/*.parquet")) == []


class _PerSequence(_Syllables):
    """A stand-in upstream whose values differ by sequence, given per sequence."""

    name = "test-per-sequence"

    def __init__(self, values: Mapping[str, Sequence[object]]) -> None:
        super().__init__()
        self._values = {name: tuple(of) for name, of in values.items()}

    @override
    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        values = self._values[str(df["sequence"].iloc[0])]
        state = [values[int(at) % len(values)] for at in df["frame"]]
        return df[["frame", "time", "id", "group", "sequence"]].assign(
            state=pd.Series(state, index=df.index)
        )


_PER_SEQUENCE: dict[str, Sequence[object]] = {"a": [5], "b": [7, 9]}

_FIRST_TRACKS = "convert-trex.0.2-1111111111"
_SECOND_TRACKS = "convert-trex.0.2-2222222222"


def _two_sequences(base: Path) -> Dataset:
    """A dataset of the tracks of the sequences ``a`` and ``b``."""
    dataset = make_dataset(base / "two")
    add_tracks_variant(dataset, _FIRST_TRACKS, "a", "b", std_format="mosaic_v1")
    return dataset


def _over_input(upstream: Result[str]) -> LabelStatistics:
    """A collecting step over the ``state`` column of *upstream*, its input."""
    return LabelStatistics(
        LabelStatistics.Inputs((upstream,)),
        params={"labels": ResultColumn(column="state")},
    )


def test_process_workers_give_the_output_of_one_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    alone = _two_sequences(tmp_path / "alone")
    one = run_feature(
        alone, _over_input(run_feature(alone, _PerSequence(_PER_SEQUENCE)))
    )
    pooled = _two_sequences(tmp_path / "pooled")
    upstream = run_feature(pooled, _PerSequence(_PER_SEQUENCE))

    def apply_here(_self: LabelStatistics, _df: pd.DataFrame) -> pd.DataFrame:
        raise AssertionError("an entry was computed outside the worker processes")

    # A spawned worker imports the class afresh, so it does not see the patch.
    monkeypatch.setattr(LabelStatistics, "apply", apply_here)
    two = run_feature(
        pooled, _over_input(upstream), parallel_workers=2, parallel_mode="process"
    )

    assert not two.failed_entries
    assert two.run_id == one.run_id
    expected, got = result_outputs(alone, one), result_outputs(pooled, two)
    assert got.keys() == expected.keys()
    assert len(got) == 2
    for stem, out in got.items():
        assert _state_columns(out) == ["5", "7", "9"]
        pd.testing.assert_frame_equal(out, expected[stem])


def _refuse_to_fit(_self: LabelStatistics, _inputs: InputStream) -> None:
    raise AssertionError("the scope was read again")


def test_a_repeated_run_is_served_and_collects_nothing_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _two_sequences(tmp_path)
    upstream = run_feature(dataset, _PerSequence(_PER_SEQUENCE))
    first = run_feature(dataset, _over_input(upstream))
    monkeypatch.setattr(LabelStatistics, "fit", _refuse_to_fit)

    again = run_feature(dataset, _over_input(upstream))

    assert again.cache_hit
    assert again.run_id == first.run_id


def test_a_run_stopped_after_its_states_were_saved_reuses_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _two_sequences(tmp_path)
    upstream = run_feature(dataset, _PerSequence(_PER_SEQUENCE))

    def stop(_self: LabelStatistics, _df: pd.DataFrame) -> pd.DataFrame:
        raise ValueError("stopped")

    with monkeypatch.context() as patch:
        patch.setattr(LabelStatistics, "apply", stop)
        with pytest.raises(AllEntriesFailed):
            _ = run_feature(dataset, _over_input(upstream))
    (saved,) = dataset.get_root("features").glob("label-statistics*/*/states.json")
    assert json.loads(saved.read_text()) == [5, 7, 9]

    monkeypatch.setattr(LabelStatistics, "fit", _refuse_to_fit)
    result = run_feature(dataset, _over_input(upstream))

    outputs = result_outputs(dataset, result)
    assert len(outputs) == 2
    for out in outputs.values():
        assert _state_columns(out) == ["5", "7", "9"]


def _labels_run(dataset: Dataset) -> Result[str]:
    """A run over the first tracks variant, state 5 in ``a`` and 7 in ``b``."""
    values = _PerSequence({"a": [5], "b": [7]})
    return run_feature(dataset, values, tracks_run_id=_FIRST_TRACKS)


def _recompute_in_place(dataset: Dataset, upstream: Result[str]) -> None:
    """Convert ``b`` again, and compute *upstream* again with the state 8 in it.

    The run keeps its id, and the cells it records for ``b`` move.
    """
    add_tracks_table(
        dataset,
        _FIRST_TRACKS,
        track_table("", "b", n_ids=2),
        std_format="mosaic_v1",
        consumed_composition="again",
    )
    values = _PerSequence({"a": [5], "b": [7, 8]})
    again = run_feature(dataset, values, tracks_run_id=_FIRST_TRACKS)
    assert again.run_id == upstream.run_id
    assert set(result_outputs(dataset, again)["b"]["state"]) == {7, 8}


@pytest.mark.parametrize("named", [False, True], ids=["collected", "named-states"])
def test_a_named_run_recomputed_in_place_leaves_the_states_and_rows(
    named: bool, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A limit of the step: a run that ``labels`` names is not compared.

    Its recompute in place, under its run id, neither marks the step as drifted
    nor recomputes a row. The step serves what it saved until an entry is
    computed again. Then the new value is refused, also with ``overwrite``,
    which loads the stored states. A refit collects it.

    The step reads its own tracks from another variant than the run it names,
    so only that run changes.
    """
    dataset = _two_sequences(tmp_path)
    add_tracks_variant(dataset, _SECOND_TRACKS, "a", "b", std_format="mosaic_v1")
    upstream = _labels_run(dataset)
    params: dict[str, object] = {
        "labels": ResultColumn(column="state").from_result(upstream)
    }
    if named:
        params["states"] = [5, 7]

    def statistics(*, overwrite: bool = False, refit: bool = False) -> Result[str]:
        return run_feature(
            dataset,
            LabelStatistics(params=params),
            tracks_run_id=_SECOND_TRACKS,
            overwrite=overwrite,
            refit=refit,
        )

    first = statistics()
    stored = result_outputs(dataset, first)
    _recompute_in_place(dataset, upstream)

    served = statistics()

    assert served.cache_hit
    assert served.run_id == first.run_id
    assert drifted(dataset, served) == ()
    for stem, out in result_outputs(dataset, served).items():
        assert _state_columns(out) == ["5", "7"]
        pd.testing.assert_frame_equal(out, stored[stem])

    _ = capsys.readouterr()
    overwritten = statistics(overwrite=True)

    assert len(overwritten.failed_entries) == 1
    refusal = capsys.readouterr().err
    if named:
        assert "8 is in neither states [5, 7] nor ignore []" in refusal
        return
    assert "holds 8" in refusal
    assert "'test-per-sequence__from__tracks' run named in labels" in refusal

    refitted = statistics(refit=True)

    assert refitted.run_id == first.run_id
    assert not refitted.failed_entries
    for out in result_outputs(dataset, refitted).values():
        assert _state_columns(out) == ["5", "7", "8"]


def test_the_input_run_recomputed_in_place_is_collected_again(tmp_path: Path) -> None:
    """The control of the limit above: a run read as the input is compared."""
    dataset = _two_sequences(tmp_path)
    upstream = _labels_run(dataset)
    first = run_feature(dataset, _over_input(upstream))
    _recompute_in_place(dataset, upstream)

    again = run_feature(dataset, _over_input(upstream))

    assert not again.cache_hit
    assert again.run_id == first.run_id
    for out in result_outputs(dataset, again).values():
        assert _state_columns(out) == ["5", "7", "8"]


def test_the_step_detail_says_the_step_can_depend_on_its_scope() -> None:
    detail = step_type_detail("label-statistics")

    assert detail.scope_dependent
    assert not detail.fits
