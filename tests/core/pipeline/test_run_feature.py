"""Integration tests for run_feature()."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Annotated, ClassVar

import numpy as np
import pandas as pd
import pytest

from mosaic.behavior.feature_library.collective_motion_metrics import (
    CollectiveMotionMetrics,
)
from mosaic.behavior.feature_library.local_order_metrics import LocalOrderMetrics
from mosaic.core.helpers import make_entry_key
from mosaic.core.pipeline import entry_task as entry_task_module
from mosaic.core.pipeline.graph import build_feature
from mosaic.core.pipeline.index import (
    FeatureIndexRow,
    adopt_feature_columns,
    feature_index,
    feature_index_path,
    recorded_tracks_reads,
)
from mosaic.core.pipeline.index_csv import IndexCSV
from mosaic.core.pipeline.index_lock import IndexLockTimeout
from mosaic.core.pipeline.input_join import InputJoin
from mosaic.core.pipeline.loading import (
    UNMATCHED_SAMPLE,
    join_refusal,
    load_entry_data,
)
from mosaic.core.pipeline.manifest import build_manifest
from mosaic.core.pipeline._utils import FeatureMeta
from mosaic.core.pipeline.refusal import ToolUnavailable
from mosaic.core.pipeline import run as run_module
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.tracks_index import backfill_frame_extents
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.types import (
    DependencyLookup,
    Feature,
    InputRequire,
    Inputs,
    InputStream,
    Result,
    TrackInput,
    TrackInputs,
)
from mosaic.core.params import (
    HASH_EXCLUDE,
    Params,
)
from mosaic.core.scope import Scope
from mosaic.runlog import read_run, run_log_dir
from mosaic.core.dataset import Dataset
from tests.helpers import (
    EchoFeature,
    FilteredEchoWithOverlap,
    MockDataset,
    ParallelFeature,
    RunMode,
    SidecarFeature,
    add_track_sequences,
    add_tracks_table,
    add_tracks_variant,
    assert_ran_in_mode,
    binned_run,
    declared_join_dataset,
    drifted,
    echo_of,
    entry_table,
    keyed_run,
    latest_events,
    latest_snapshot,
    make_dataset,
    run_modes,
    neighbor_cells,
    no_summary_key,
    output_bytes,
    result_run_root,
    set_tracks_cell,
    track_table,
    wrapped_write,
    stored_specs,
)

# --- Mock features ---


class _StatelessFeature:
    name = "test-stateless"
    version = "0.1"
    emits: EmitsLevel = "individual"
    parallelizable = True
    scope_dependent = False
    consumed_roots: tuple[str, ...] = ()

    class Inputs(Inputs[TrackInput]):
        pass

    class Params(Params):
        pass

    def __init__(
        self,
        inputs: _StatelessFeature.Inputs | None = None,
        params: dict[str, object] | None = None,
    ):
        self._inputs = inputs or self.Inputs(("tracks",))
        self._params = self.Params.from_overrides(params)

    @property
    def inputs(self) -> _StatelessFeature.Inputs:
        return self._inputs

    @property
    def params(self) -> _StatelessFeature.Params:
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
        return pd.DataFrame({"frame": df["frame"], "value": df["feat_a"] * 2})


class _StatefulFeature:
    name = "test-stateful"
    version = "0.1"
    emits: EmitsLevel = "individual"
    parallelizable = True
    scope_dependent = True
    consumed_roots: tuple[str, ...] = ()

    class Inputs(Inputs[TrackInput]):
        pass

    class Params(Params):
        pass

    def __init__(
        self,
        inputs: _StatefulFeature.Inputs | None = None,
        params: dict[str, object] | None = None,
    ):
        self._inputs = inputs or self.Inputs(("tracks",))
        self._params = self.Params.from_overrides(params)
        self._fitted = False
        self._mean = 0.0

    @property
    def inputs(self) -> _StatefulFeature.Inputs:
        return self._inputs

    @property
    def params(self) -> _StatefulFeature.Params:
        return self._params

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        state_path = run_root / "state.json"
        if state_path.exists():
            data = json.loads(state_path.read_text())
            self._fitted = True
            self._mean = data["mean"]
            return True
        return False

    def fit(self, factory: InputStream) -> None:
        all_values: list[float] = []
        for _key, df in factory():
            all_values.extend(df["feat_a"].tolist())
        self._mean = float(np.mean(all_values))
        self._fitted = True

    def save_state(self, run_root: Path) -> None:
        state_path = run_root / "state.json"
        state_path.write_text(json.dumps({"mean": self._mean}))

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {"frame": df["frame"], "centered": df["feat_a"] - self._mean}
        )


class _EmptyInputFeature:
    name = "test-global"
    version = "0.1"
    emits: EmitsLevel = "individual"
    parallelizable = False
    scope_dependent = False
    consumed_roots: tuple[str, ...] = ()

    class Inputs(Inputs[Result]):
        _require: ClassVar[InputRequire] = "empty"

    class Params(Params):
        pass

    def __init__(
        self,
        inputs: _EmptyInputFeature.Inputs | None = None,
        params: dict[str, object] | None = None,
    ):
        self._inputs = inputs or self.Inputs(())
        self._params = self.Params.from_overrides(params)

    @property
    def inputs(self) -> _EmptyInputFeature.Inputs:
        return self._inputs

    @property
    def params(self) -> _EmptyInputFeature.Params:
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
        return pd.DataFrame()


# --- Tests ---


def test_stateless_basic(tmp_path: Path) -> None:
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g", "s1"), ("g", "s2"))

    feature = _StatelessFeature()
    result = run_feature(ds, feature)

    assert isinstance(result, Result)
    assert result.feature == "test-stateless__from__tracks"
    assert result.run_id is not None and len(result.run_id) > 0

    # Output parquets exist
    run_root = result_run_root(ds, result)
    parquets = sorted(run_root.glob("*.parquet"))
    assert len(parquets) == 2

    # Index CSV has 2 finished rows
    idx = feature_index(feature_index_path(ds, result.feature))
    idx_df = idx.read(run_id=result.run_id)
    assert len(idx_df) == 2
    assert all(idx_df["finished_at"] != "")


def test_entries_selects_arbitrary_subset(tmp_path: Path) -> None:
    """An entries scope runs exactly the requested (group, sequence) pairs.

    Sequence name "s1" repeats across groups g1 and g2. A bare sequences
    selector would be ambiguous there. An entries one selects (g1, s1) and
    (g2, s1) while excluding (g1, s2). That is the arbitrary, tag-resolvable
    subset case.
    """
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g1", "s1"), ("g1", "s2"), ("g2", "s1"))

    feature = _StatelessFeature()
    result = run_feature(ds, feature, scope=Scope(entries=[("g1", "s1"), ("g2", "s1")]))

    run_root = result_run_root(ds, result)
    parquets = sorted(p.name for p in run_root.glob("*.parquet"))
    assert parquets == ["g1__s1.parquet", "g2__s1.parquet"]

    idx = feature_index(feature_index_path(ds, result.feature))
    idx_df = idx.read(run_id=result.run_id)
    produced = set(zip(idx_df["group"], idx_df["sequence"]))
    assert produced == {("g1", "s1"), ("g2", "s1")}


def test_stateful_fit_and_apply(tmp_path: Path) -> None:
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g", "s1"), ("g", "s2"))

    feature = _StatefulFeature()
    result = run_feature(ds, feature)

    # State file written
    run_root = result_run_root(ds, result)
    state_path = run_root / "state.json"
    assert state_path.exists()

    # Output parquets exist
    parquets = sorted(run_root.glob("*.parquet"))
    assert len(parquets) == 2

    # Verify centered values: read all input feat_a to compute expected mean
    all_feat_a: list[float] = []
    for pq_path in sorted(ds.get_root("tracks").glob("*.parquet")):
        track_df = pd.read_parquet(pq_path)
        all_feat_a.extend(track_df["feat_a"].tolist())
    expected_mean = float(np.mean(all_feat_a))

    # Check each output
    for pq_path in parquets:
        out_df = pd.read_parquet(pq_path)
        assert "centered" in out_df.columns
        # Read corresponding input to verify
        track_name = pq_path.name
        track_path = ds.get_root("tracks") / track_name
        track_df = pd.read_parquet(track_path)
        expected_centered = track_df["feat_a"].values - expected_mean
        np.testing.assert_allclose(
            out_df["centered"].values, expected_centered, atol=1e-10
        )


def test_overwrite_false_skips(tmp_path: Path) -> None:
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g", "s1"))

    feature = _StatelessFeature()

    # First run
    result1 = run_feature(ds, feature)
    run_root = result_run_root(ds, result1)
    parquets = sorted(run_root.glob("*.parquet"))
    assert len(parquets) == 1
    mtime_before = os.path.getmtime(parquets[0])

    # Second run with overwrite=False
    result2 = run_feature(ds, feature, overwrite=False)
    assert result2.run_id == result1.run_id

    parquets_after = sorted(run_root.glob("*.parquet"))
    mtime_after = os.path.getmtime(parquets_after[0])
    assert mtime_after == mtime_before


def test_global_marker(tmp_path: Path) -> None:
    ds = MockDataset(tmp_path)
    # Tracks exist but feature has empty inputs
    add_track_sequences(ds, ("g", "s1"))

    feature = _EmptyInputFeature()
    result = run_feature(ds, feature)

    assert result.feature == "test-global"

    # No parquet files in run root
    run_root = result_run_root(ds, result)
    parquets = list(run_root.glob("*.parquet"))
    assert len(parquets) == 0

    # Index CSV has a global marker row
    idx = feature_index(feature_index_path(ds, result.feature))
    idx_df = idx.read(run_id=result.run_id)
    assert len(idx_df) == 1
    assert idx_df.iloc[0]["sequence"] == "__global__"
    assert idx_df.iloc[0]["abs_path"] == ds.relative_to_root(run_root)
    assert idx_df.iloc[0]["group"] == ""


def test_frame_filter(tmp_path: Path) -> None:
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g", "s1"), n_rows=20)

    feature = _StatelessFeature()
    result = run_feature(ds, feature, filter_start_frame=5, filter_end_frame=15)

    run_root = result_run_root(ds, result)
    parquets = sorted(run_root.glob("*.parquet"))
    assert len(parquets) == 1

    out_df = pd.read_parquet(parquets[0])
    assert list(out_df["frame"]) == list(range(5, 15))


def _irregular_ds(root: Path) -> Dataset:
    """A dataset with no frame rate, and a table that dropped frames 4 to 6.

    ``time`` is ``frame / 10``, which is not ``frame / 30`` and not what any
    frame rate recorded for the dataset would give.
    """
    ds = make_dataset(root)
    table = track_table("g", "s1", n_rows=20)
    table = table[~table["frame"].isin([4, 5, 6])].reset_index(drop=True)
    table["time"] = table["frame"] / 10.0
    add_tracks_table(ds, "convert-x.0.1-aaaaaaaaaa", table)
    return ds


def _output_frames(ds: Dataset, result: Result) -> list[int]:
    (parquet,) = sorted(result_run_root(ds, result).glob("*.parquet"))
    return [int(frame) for frame in pd.read_parquet(parquet)["frame"]]


def test_a_time_window_keeps_the_rows_whose_time_is_in_it(tmp_path: Path) -> None:
    """The window reads ``time`` and needs no frame rate.

    The frames the table dropped stay out of the output.
    """
    ds = _irregular_ds(tmp_path / "ds")
    assert ds.meta_float("fps_default") is None

    result = run_feature(ds, _FrameEcho(), filter_start_time=0.5, filter_end_time=1.5)

    assert _output_frames(ds, result) == [7, 8, 9, 10, 11, 12, 13, 14]


def test_a_time_window_is_half_open_on_the_time_column(tmp_path: Path) -> None:
    ds = _irregular_ds(tmp_path / "ds")

    result = run_feature(ds, _FrameEcho(), filter_end_time=0.4)

    assert _output_frames(ds, result) == [0, 1, 2, 3]


def test_a_time_window_does_not_read_the_frame_rate(tmp_path: Path) -> None:
    """The run id and the rows are the same whatever rate the dataset records."""
    without = _irregular_ds(tmp_path / "without")
    with_rate = _irregular_ds(tmp_path / "with")
    with_rate.meta["fps_default"] = 30.0

    first = run_feature(without, _FrameEcho(), filter_start_time=0.5)
    second = run_feature(with_rate, _FrameEcho(), filter_start_time=0.5)

    assert first.run_id == second.run_id
    assert _output_frames(without, first) == _output_frames(with_rate, second)


def test_a_time_window_and_the_frame_filter_it_resembles_are_two_runs(
    tmp_path: Path,
) -> None:
    ds = _irregular_ds(tmp_path / "ds")
    ds.meta["fps_default"] = 10.0

    by_time = run_feature(ds, _FrameEcho(), filter_start_time=0.5)
    by_frame = run_feature(ds, _FrameEcho(), filter_start_frame=5)

    assert by_time.run_id != by_frame.run_id


def test_a_time_window_enters_the_run_id_as_seconds(tmp_path: Path) -> None:
    ds = _irregular_ds(tmp_path / "ds")

    early = run_feature(ds, _FrameEcho(), filter_start_time=0.5)
    late = run_feature(ds, _FrameEcho(), filter_start_time=0.6)
    again = run_feature(ds, _FrameEcho(), filter_start_time=0.5)

    assert early.run_id != late.run_id
    assert again.run_id == early.run_id


def test_a_time_window_is_recorded_beside_the_frame_range(tmp_path: Path) -> None:
    ds = _irregular_ds(tmp_path / "ds")

    result = run_feature(ds, _FrameEcho(), filter_start_time=0.5, filter_end_time=1.5)

    recorded = json.loads((result_run_root(ds, result) / "params.json").read_text())
    assert recorded["_frame_range"] == [None, None]
    assert recorded["_time_range"] == [0.5, 1.5]


def test_a_time_window_over_rows_without_time_is_refused(tmp_path: Path) -> None:
    """A window that filtered nothing would report success over unfiltered rows."""
    ds = make_dataset(tmp_path / "ds")
    table = track_table("g", "s1", n_rows=20).drop(columns=["time"])
    add_tracks_table(ds, "convert-x.0.1-aaaaaaaaaa", table)

    with pytest.raises(ValueError, match="'time' column"):
        run_feature(ds, _FrameEcho(), filter_start_time=0.5)


def test_a_time_window_reads_the_time_a_feature_passes_on(tmp_path: Path) -> None:
    """A step over another feature's output windows on the ``time`` it carries."""
    ds = _irregular_ds(tmp_path / "ds")
    upstream = run_feature(ds, _FrameEcho())

    result = run_feature(
        ds,
        _FrameEcho(_FrameEcho.Inputs((upstream,))),
        filter_start_time=0.5,
        filter_end_time=1.5,
    )

    assert _output_frames(ds, result) == [7, 8, 9, 10, 11, 12, 13, 14]


def test_a_time_window_and_overlap_are_mutually_exclusive(tmp_path: Path) -> None:
    ds = _irregular_ds(tmp_path / "ds")

    with pytest.raises(ValueError, match="mutually exclusive"):
        run_feature(ds, _FrameEcho(), overlap_frames=5, filter_start_time=0.5)


def test_scope_dependent_hashing(tmp_path: Path) -> None:
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g", "s1"), ("g", "s2"), ("g", "s3"))

    feature1 = _StatefulFeature()
    result1 = run_feature(ds, feature1, scope=Scope(sequences=["s1", "s2"]))

    feature2 = _StatefulFeature()
    result2 = run_feature(ds, feature2, scope=Scope(sequences=["s1", "s3"]))

    assert result1.run_id != result2.run_id


type _RunRecord = tuple[str | None, dict[tuple[str, str], str]]


def _run_record(ds: Dataset, result: Result) -> _RunRecord:
    """A run's id, and the stored output path of each entry it wrote."""
    index = feature_index(feature_index_path(ds, result.feature)).read()
    rows = index[index["run_id"] == result.run_id]
    return result.run_id, {
        (str(row["group"]), str(row["sequence"])): str(row["abs_path"])
        for _, row in rows.iterrows()
    }


def test_declaring_a_continuous_group_moves_no_key_run_id_or_path(
    tmp_path: Path,
) -> None:
    """A dataset of undivided entries keeps its identities when a group is declared.

    The empty-group and namespace entries keep their run ids and output paths,
    and so do the declared group's own sequences, under a scope-free and a
    scope-dependent feature.
    """
    ds = make_dataset(tmp_path / "ds")
    add_track_sequences(ds, ("", "a"), ("ns", "x"), ("rec", "s1"), ("rec", "s2"))
    undivided = Scope(entries=[("", "a"), ("ns", "x")])

    def runs(*, overwrite: bool) -> list[_RunRecord]:
        return [
            _run_record(ds, run_feature(ds, _StatelessFeature(), overwrite=overwrite)),
            _run_record(
                ds,
                run_feature(
                    ds, _StatefulFeature(), scope=undivided, overwrite=overwrite
                ),
            ),
        ]

    before = runs(overwrite=False)
    ds.set_continuous_groups(["rec"])
    after = runs(overwrite=True)

    assert after == before
    assert set(before[0][1]) == {("", "a"), ("ns", "x"), ("rec", "s1"), ("rec", "s2")}


def test_overlap_frame_filter_mutual_exclusion(tmp_path: Path) -> None:
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g", "s1"))

    feature = _StatelessFeature()
    with pytest.raises(ValueError, match="mutually exclusive"):
        run_feature(ds, feature, overlap_frames=5, filter_start_frame=0)


# --- overlap: what it refuses, and what it computes ---


def _setup_continuous(
    ds: MockDataset, n_frames: int = 10, *, contiguous: bool = True
) -> None:
    """Three sequences of one group, with recorded extents, as a real index has."""
    for index, name in enumerate(("s1", "s2", "s3")):
        start = index * n_frames if contiguous else 0
        add_track_sequences(ds, ("g", name), n_rows=n_frames, start_frame=start)
    _ = backfill_frame_extents(ds)


def _written_by_entry(
    ds: Dataset | MockDataset, result: Result
) -> dict[tuple[str, str], pd.DataFrame]:
    """Each entry's written output for *result*, read through the feature index."""
    index = feature_index(feature_index_path(ds, result.feature)).read()
    rows = index[index["run_id"] == result.run_id]
    return {
        (str(row["group"]), str(row["sequence"])): pd.read_parquet(
            ds.resolve_path(row["abs_path"])
        )
        for _, row in rows.iterrows()
    }


def test_overlap_reads_no_context_outside_a_continuous_group(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Independent sequences are not neighbors, however their frames are numbered.

    No measurement separates "two divisions of one recording" from "two
    recordings numbered consecutively". Without the declaration each entry reads
    only its own frames, writes the rows an overlap-0 run writes, and the run
    says how many entries read no context.
    """
    ds = MockDataset(tmp_path)
    _setup_continuous(ds)
    _OverlapAwareFeature.seen = []

    with_overlap = run_feature(ds, _OverlapAwareFeature(), overlap_frames=3)
    note = capsys.readouterr().err

    assert sorted(_OverlapAwareFeature.seen) == [
        list(range(0, 10)),
        list(range(10, 20)),
        list(range(20, 30)),
    ]
    assert "3 entries" in note
    assert "ds.set_continuous_groups" in note

    without = run_feature(ds, _OverlapAwareFeature(), overlap_frames=0)
    written_with = _written_by_entry(ds, with_overlap)
    written_without = _written_by_entry(ds, without)
    assert written_with.keys() == written_without.keys()
    for entry, frame in written_with.items():
        pd.testing.assert_frame_equal(frame, written_without[entry])


def test_overlap_note_counts_one_entry_in_the_singular(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One entry outside a continuous group is named as one entry."""
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g", "s1"), n_rows=10)
    _ = backfill_frame_extents(ds)

    _ = run_feature(ds, _OverlapAwareFeature(), overlap_frames=3)
    note = capsys.readouterr().err

    assert "1 entry outside a continuous group reads no context" in note


def _setup_mixed(ds: MockDataset, *, contiguous: bool = True) -> None:
    """A continuous group ``g`` beside namespace and empty-group sequences.

    ``g`` and the namespace group ``ns`` record frame extents. ``ns`` restarts
    its numbering at 0 in each sequence. The empty-group entries are added after
    the extents are measured and record none.
    """
    for index, name in enumerate(("s1", "s2", "s3")):
        start = index * 10 if contiguous else 0
        add_track_sequences(ds, ("g", name), n_rows=10, start_frame=start)
    add_track_sequences(ds, ("ns", "x"), ("ns", "y"), n_rows=10)
    _ = backfill_frame_extents(ds)
    add_track_sequences(ds, ("", "a"), ("", "b"), n_rows=10)


def test_overlap_reads_context_only_inside_the_continuous_group_of_a_mixed_dataset(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A dataset-wide overlap run succeeds beside sequences that are not divisions.

    The declared group's middle sequence sees its neighbors' frames. Every other
    entry sees only its own frames, whether its group is empty or a namespace,
    and whether or not it records a frame extent.
    """
    ds = MockDataset(tmp_path, continuous_groups=("g",))
    _setup_mixed(ds)
    _OverlapAwareFeature.seen = []

    result = run_feature(ds, _OverlapAwareFeature(), overlap_frames=3)
    note = capsys.readouterr().err

    seen = _OverlapAwareFeature.seen
    assert list(range(0, 13)) in seen
    assert list(range(7, 23)) in seen
    assert list(range(17, 30)) in seen
    assert seen.count(list(range(0, 10))) == 4
    assert "4 entries" in note

    written = _written_by_entry(ds, result)
    assert sorted(written[("g", "s2")]["frame"].unique()) == list(range(10, 20))
    for entry in (("", "a"), ("", "b"), ("ns", "x"), ("ns", "y")):
        assert sorted(written[entry]["frame"].unique()) == list(range(0, 10))


def test_overlap_refuses_a_continuous_group_that_restarts_its_numbering_in_a_mixed_dataset(
    tmp_path: Path,
) -> None:
    """Undivided entries beside a declared group leave its checks in force."""
    ds = MockDataset(tmp_path, continuous_groups=("g",))
    _setup_mixed(ds, contiguous=False)

    with pytest.raises(ValueError, match="one frame axis"):
        run_feature(ds, _OverlapAwareFeature(), overlap_frames=3)


def test_overlap_refuses_sequences_that_restart_their_frame_numbering(
    tmp_path: Path,
) -> None:
    """Segments sharing frame numbers are not one axis, declaration or not.

    This is what every mosaic converter writes today, so it is the case that has
    to fail loudly: concatenating three segments that all start at frame 0 hands
    the feature three rows for frame 7, and every sort or groupby on frame then
    interleaves or merges three recordings.
    """
    ds = MockDataset(tmp_path, continuous_groups=("g",))
    _setup_continuous(ds, contiguous=False)

    with pytest.raises(ValueError, match="one frame axis"):
        run_feature(ds, _OverlapAwareFeature(), overlap_frames=3)


def test_overlap_refuses_a_feature_that_has_not_declared_it(tmp_path: Path) -> None:
    """An undeclared feature is refused rather than assumed safe."""
    ds = MockDataset(tmp_path, continuous_groups=("g",))
    _setup_continuous(ds)

    feature = _StatelessFeature()
    assert not hasattr(type(feature), "accepts_overlap")
    with pytest.raises(AttributeError, match="accepts_overlap"):
        run_feature(ds, feature, overlap_frames=3)


class _OverlapAwareFeature(_StatelessFeature):
    """Records the frames it was handed, so the context is observable.

    Deliberately does *not* file what it saw under ``df["sequence"].iloc[0]``.
    Under overlap that row belongs to the previous sequence, so the record would
    be filed under the neighbour's name -- the very defect ``accepts_overlap``
    exists to keep out of features that cannot handle it, and it would make this
    test lie about what it observed.
    """

    name = "overlap-aware"
    accepts_overlap = True
    emits: EmitsLevel = "individual"
    seen: ClassVar[list[list[int]]] = []

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        _OverlapAwareFeature.seen.append(sorted({int(f) for f in df["frame"]}))
        out = df[["frame", "time", "id", "group", "sequence"]].copy()
        out["doubled"] = df["feat_a"].to_numpy() * 2.0
        return out


def test_overlap_gives_context_and_trims_it_back_off(tmp_path: Path) -> None:
    """The run sees the neighbours and writes only its own rows.

    Both halves matter. Without the first there is no point to the parameter;
    without the second the neighbour's rows land in this entry's parquet, which
    is what the positional trim did whenever a feature reordered or dropped rows.
    """
    ds = MockDataset(tmp_path, continuous_groups=("g",))
    _setup_continuous(ds)
    _OverlapAwareFeature.seen = []

    result = run_feature(ds, _OverlapAwareFeature(), overlap_frames=3)

    # The middle sequence covers frames 10-19 and is handed 3 on either side.
    assert list(range(7, 23)) in _OverlapAwareFeature.seen

    index = feature_index(feature_index_path(ds, result.feature)).read()
    row = index[index["sequence"] == "s2"].iloc[0]
    written = pd.read_parquet(ds.resolve_path(row["abs_path"]))
    assert sorted(written["frame"].unique()) == list(range(10, 20))
    assert set(written["sequence"]) == {"s2"}


def test_overlap_changes_the_identifier_so_it_cannot_reuse_the_cache(
    tmp_path: Path,
) -> None:
    """Two context widths are two computations, addressed apart.

    They write the same rows under the same keys with different numbers near the
    boundaries, so a shared identifier means the second run silently receives the
    first's output.
    """
    ds = MockDataset(tmp_path, continuous_groups=("g",))
    _setup_continuous(ds)
    _OverlapAwareFeature.seen = []

    without = run_feature(ds, _OverlapAwareFeature(), overlap_frames=0)
    with_context = run_feature(ds, _OverlapAwareFeature(), overlap_frames=3)

    assert without.run_id != with_context.run_id
    assert not with_context.cache_hit


# --- overlap: a cached entry whose neighbors change ---


def test_declaring_a_group_recomputes_the_entries_of_an_overlapped_run(
    tmp_path: Path,
) -> None:
    """The declaration gives each sequence neighbors, and each is recomputed.

    The run id is the same before and after the declaration, and the entries that
    read their new neighbors are recomputed under it.
    """
    ds = make_dataset(tmp_path / "ds")
    for index, name in enumerate(("s1", "s2", "s3")):
        add_track_sequences(ds, ("rec", name), n_rows=10, start_frame=index * 10)
    _ = backfill_frame_extents(ds)
    _OverlapAwareFeature.seen = []
    before = run_feature(ds, _OverlapAwareFeature(), overlap_frames=3)
    _OverlapAwareFeature.seen = []

    ds.set_continuous_groups(["rec"])
    after = run_feature(ds, _OverlapAwareFeature(), overlap_frames=3)

    assert after.run_id == before.run_id
    assert not after.cache_hit
    assert sorted(_OverlapAwareFeature.seen) == [
        list(range(0, 13)),
        list(range(7, 23)),
        list(range(17, 30)),
    ]
    assert "rec__s1" in neighbor_cells(ds, after)["s2"]
    assert "rec__s3" in neighbor_cells(ds, after)["s2"]


def test_adding_a_sequence_recomputes_only_the_sequence_before_it(
    tmp_path: Path,
) -> None:
    """A growing recording's previous last sequence reads its new successor."""
    ds = MockDataset(tmp_path, continuous_groups=("g",))
    _setup_continuous(ds)
    _ = run_feature(ds, _OverlapAwareFeature(), overlap_frames=3)
    _OverlapAwareFeature.seen = []

    add_track_sequences(ds, ("g", "s4"), n_rows=10, start_frame=30)
    _ = backfill_frame_extents(ds)
    _ = run_feature(ds, _OverlapAwareFeature(), overlap_frames=3)

    assert sorted(_OverlapAwareFeature.seen) == [
        list(range(17, 33)),
        list(range(27, 40)),
    ]


def test_an_unchanged_neighborhood_serves_every_entry(tmp_path: Path) -> None:
    """Neighbors that are as they were recompute nothing."""
    ds = MockDataset(tmp_path, continuous_groups=("g",))
    _setup_continuous(ds)
    first = run_feature(ds, _OverlapAwareFeature(), overlap_frames=3)
    _OverlapAwareFeature.seen = []

    second = run_feature(ds, _OverlapAwareFeature(), overlap_frames=3)

    assert second.run_id == first.run_id
    assert second.cache_hit
    assert _OverlapAwareFeature.seen == []


def test_a_run_without_overlap_records_no_neighbors(tmp_path: Path) -> None:
    ds = MockDataset(tmp_path, continuous_groups=("g",))
    _setup_continuous(ds)

    result = run_feature(ds, _OverlapAwareFeature(), overlap_frames=0)

    assert neighbor_cells(ds, result) == {"s1": "", "s2": "", "s3": ""}


def test_a_reconverted_neighbor_recomputes_the_sequences_that_read_it(
    tmp_path: Path,
) -> None:
    """``s1`` is converted again from changed sources, under the same variant.

    ``s1`` recomputes for its table, and ``s2`` for the neighbor it reads.
    ``s3`` reads only ``s2`` and is served.
    """
    ds = make_dataset(tmp_path / "ds")
    for index, name in enumerate(("s1", "s2", "s3")):
        add_tracks_table(
            ds,
            "convert.v1",
            track_table("rec", name, n_rows=10, start_frame=index * 10),
        )
    ds.set_continuous_groups(["rec"])
    set_tracks_cell(ds, "consumed_composition", "sources-1")
    _ = run_feature(ds, _OverlapAwareFeature(), overlap_frames=3)
    _OverlapAwareFeature.seen = []

    set_tracks_cell(ds, "consumed_composition", "sources-2", entry=("rec", "s1"))
    _ = run_feature(ds, _OverlapAwareFeature(), overlap_frames=3)

    assert sorted(_OverlapAwareFeature.seen) == [
        list(range(0, 13)),
        list(range(7, 23)),
    ]


def test_a_neighbor_republished_at_a_moved_first_frame_recomputes_its_readers(
    tmp_path: Path,
) -> None:
    """``s3`` is published again at another first frame, as a tracker republishes it.

    ``s3`` recomputes for its moved table, and ``s2`` for the neighbor it reads.
    ``s1`` reads only ``s2`` and is served.
    """
    ds = make_dataset(tmp_path / "ds")
    for index, name in enumerate(("s1", "s2", "s3")):
        add_tracks_table(
            ds,
            "convert.v1",
            track_table("rec", name, n_rows=10, start_frame=index * 10),
        )
    ds.set_continuous_groups(["rec"])
    set_tracks_cell(ds, "consumed_composition", "sources-1")
    _ = run_feature(ds, _OverlapAwareFeature(), overlap_frames=3)
    _OverlapAwareFeature.seen = []

    set_tracks_cell(ds, "first_frame", "20", entry=("rec", "s3"))
    _ = run_feature(ds, _OverlapAwareFeature(), overlap_frames=3)

    assert sorted(_OverlapAwareFeature.seen) == [
        list(range(7, 23)),
        list(range(17, 30)),
    ]


def test_an_overlapped_entry_recorded_without_its_neighbors_recomputes_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A row written before the cell existed reads blank beside a known value."""
    ds = MockDataset(tmp_path, continuous_groups=("g",))
    _setup_continuous(ds)
    result = run_feature(ds, _OverlapAwareFeature(), overlap_frames=3)
    path = feature_index_path(ds, result.feature)
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows.drop(columns=["consumed_neighbors"]).to_csv(path, index=False)
    _OverlapAwareFeature.seen = []
    _ = capsys.readouterr()

    recomputed = run_feature(ds, _OverlapAwareFeature(), overlap_frames=3)
    note = capsys.readouterr().err
    served = run_feature(ds, _OverlapAwareFeature(), overlap_frames=3)

    assert not recomputed.cache_hit
    assert len(_OverlapAwareFeature.seen) == 3
    assert "nothing records which neighbors it read" in note
    assert served.cache_hit


def test_reindexing_features_keeps_the_neighbors_an_entry_read(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    for index, name in enumerate(("s1", "s2")):
        add_track_sequences(ds, ("rec", name), n_rows=10, start_frame=index * 10)
    _ = backfill_frame_extents(ds)
    ds.set_continuous_groups(["rec"])
    result = run_feature(ds, _OverlapAwareFeature(), overlap_frames=3)
    cells = neighbor_cells(ds, result)
    index = feature_index(feature_index_path(ds, result.feature)).read()
    first = index[index["sequence"] == "s1"].iloc[0]
    ds.resolve_path(first["abs_path"]).unlink()

    _ = ds.reindex_features(result.feature, dry_run=False)

    assert neighbor_cells(ds, result) == {"s2": cells["s2"]}


def test_result_type(tmp_path: Path) -> None:
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g", "s1"))

    feature = _StatelessFeature()
    result = run_feature(ds, feature)

    assert isinstance(result, Result)
    assert isinstance(result.feature, str)
    assert isinstance(result.run_id, str)


# --- check_output / cache-hit pre-pass ---


class _CountingStateless(_StatelessFeature):
    """Stateless feature that records how many times apply() runs."""

    name = "test-counting"

    def __init__(
        self,
        inputs: _StatelessFeature.Inputs | None = None,
        params: dict[str, object] | None = None,
    ):
        super().__init__(inputs, params)
        self.apply_calls = 0

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        self.apply_calls += 1
        return super().apply(df)


class _NonCallableCheckFeature(_CountingStateless):
    """Feature that mistakenly defines check_output as a non-callable flag."""

    name = "test-noncallable-check"
    check_output = True  # type: ignore[assignment]


def test_cache_hit_skips_without_loading_input(tmp_path: Path) -> None:
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g", "s1"), ("g", "s2"))

    f1 = _CountingStateless()
    run_feature(ds, f1)
    assert f1.apply_calls == 2  # first run computes both entries

    f2 = _CountingStateless()
    run_feature(ds, f2)
    assert f2.apply_calls == 0  # all cache hits -> nothing recomputed

    # Corrupt the INPUT parquet but leave it on disk (stays in the manifest).
    # A cache hit must NOT deserialize it; loading would raise on the garbage.
    (ds.get_root("tracks") / "g__s1.parquet").write_bytes(b"not a parquet")

    f3 = _CountingStateless()
    run_feature(ds, f3)  # must not raise: cached input is never loaded
    assert f3.apply_calls == 0


def test_check_output_recomputes_corrupt_parquet(tmp_path: Path) -> None:
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g", "s1"), ("g", "s2"), n_rows=10)
    r1 = run_feature(ds, _StatelessFeature())
    run_root = result_run_root(ds, r1)
    s1_out = run_root / "g__s1.parquet"
    s2_mtime = os.path.getmtime(run_root / "g__s2.parquet")

    # Corrupt s1's OUTPUT so a deep read fails (footer + data unreadable).
    s1_out.write_bytes(b"PAR1 not a valid parquet PAR1")

    # check_output=True: deep validation fails for s1 -> recompute; s2 stays cached.
    r2 = run_feature(ds, _StatelessFeature(), check_output=True)
    assert r2.run_id == r1.run_id

    out = pd.read_parquet(s1_out)  # readable again
    assert "value" in out.columns
    assert len(out) == 10
    # s2 was a valid cache hit and must not have been rewritten.
    assert os.path.getmtime(run_root / "g__s2.parquet") == s2_mtime


def test_corrupt_output_recomputes_on_default_path(tmp_path: Path) -> None:
    # check_output=False (the default) must not crash on an unreadable cached
    # output: a truncated/corrupt footer falls through to recompute that entry.
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g", "s1"), ("g", "s2"), n_rows=10)
    f1 = _CountingStateless()
    r1 = run_feature(ds, f1)
    assert f1.apply_calls == 2
    run_root = result_run_root(ds, r1)
    s1_out = run_root / "g__s1.parquet"
    s2_mtime = os.path.getmtime(run_root / "g__s2.parquet")

    # Truncate s1's output so the footer is unreadable (output_n_rows would raise).
    s1_out.write_bytes(b"PAR1 truncated garbage")

    f2 = _CountingStateless()
    run_feature(ds, f2)  # must not raise
    assert f2.apply_calls == 1  # only s1 recomputed; s2 stayed a cache hit
    out = pd.read_parquet(s1_out)  # readable again
    assert "value" in out.columns
    assert len(out) == 10
    assert os.path.getmtime(run_root / "g__s2.parquet") == s2_mtime


def test_custom_check_output_triggers_recompute(tmp_path: Path) -> None:
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g", "s1"))
    r1 = run_feature(ds, SidecarFeature())
    flag = result_run_root(ds, r1) / "s1.flag"
    assert flag.exists()
    flag.unlink()

    # A feature's own validator runs on the default call: the side-car is restored.
    run_feature(ds, SidecarFeature())
    assert flag.exists()

    # check_output=True adds the full read and keeps the validator.
    flag.unlink()
    run_feature(ds, SidecarFeature(), check_output=True)
    assert flag.exists()


def test_noncallable_check_output_is_a_cache_hit(tmp_path: Path) -> None:
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g", "s1"))

    f1 = _NonCallableCheckFeature()
    run_feature(ds, f1)
    assert f1.apply_calls == 1

    # A non-callable check_output attribute is no validator: it must not cause a
    # TypeError, and a valid output is a cache hit on the default path.
    f2 = _NonCallableCheckFeature()
    run_feature(ds, f2)  # must not raise
    assert f2.apply_calls == 0


# --- HASH_EXCLUDE: throughput-only params don't bust the cache ---


class _ThroughputFeature(_StatelessFeature):
    """Like _StatelessFeature but with a hash-excluded throughput knob."""

    name = "test-throughput"

    class Params(Params):
        real: int = 0
        batch_size: Annotated[int, HASH_EXCLUDE] = 4


def test_hash_excluded_param_reuses_cache(tmp_path: Path) -> None:
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g", "s1"))

    # First run at batch_size=4.
    r1 = run_feature(ds, _ThroughputFeature(params={"batch_size": 4}))
    run_root = result_run_root(ds, r1)
    parquet = sorted(run_root.glob("*.parquet"))[0]
    mtime_before = os.path.getmtime(parquet)

    # Re-run at batch_size=8: same run_id, output untouched (cache reused).
    r2 = run_feature(ds, _ThroughputFeature(params={"batch_size": 8}), overwrite=False)
    assert r2.run_id == r1.run_id
    assert os.path.getmtime(parquet) == mtime_before


def test_real_param_change_busts_cache(tmp_path: Path) -> None:
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g", "s1"))

    r1 = run_feature(ds, _ThroughputFeature(params={"real": 0}))
    r2 = run_feature(ds, _ThroughputFeature(params={"real": 1}))
    assert r2.run_id != r1.run_id


# --- frame extents of a feature input over two tracks variants ---------------


class _FrameEcho:
    """Writes its input's track columns back as an output that another run reads."""

    name = "frame-echo"
    version = "0.1"
    parallelizable = True
    scope_dependent = False
    accepts_overlap = True
    emits: EmitsLevel = "individual"
    consumed_roots: tuple[str, ...] = ()

    class Inputs(TrackInputs):
        pass

    class Params(Params):
        pass

    def __init__(self, inputs: _FrameEcho.Inputs | None = None) -> None:
        self._inputs = inputs or self.Inputs(("tracks",))
        self._params = self.Params()

    @property
    def inputs(self) -> _FrameEcho.Inputs:
        return self._inputs

    @property
    def params(self) -> _FrameEcho.Params:
        return self._params

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        _ = run_root, artifact_paths, dependency_lookups
        return True

    def fit(self, inputs: InputStream) -> None:
        _ = inputs

    def save_state(self, run_root: Path) -> None:
        _ = run_root

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return df[["frame", "time", "id", "group", "sequence", "X", "Y"]].copy()


def _two_variants(tmp_path: Path, *, declared: bool) -> Dataset:
    """``rec/a``, ``rec/b`` and ``solo``, each in the variants ``convert.v1`` and ``.v2``.

    ``convert.v1`` numbers ``rec`` across the recording. ``convert.v2`` restarts
    ``rec/b`` at frame 0, and an overlapped read of its extents is refused.
    """
    ds = make_dataset(tmp_path / "ds")
    for run_id, b_start in (("convert.v1", 10), ("convert.v2", 0)):
        add_tracks_table(ds, run_id, track_table("rec", "a", n_rows=10))
        add_tracks_table(
            ds, run_id, track_table("rec", "b", n_rows=10, start_frame=b_start)
        )
        add_tracks_table(ds, run_id, track_table("", "solo", n_rows=10))
    if declared:
        ds.set_continuous_groups(["rec"])
    return ds


def _frames_written(ds: Dataset, result: Result) -> dict[tuple[str, str], list[int]]:
    """Each entry's distinct output frames for *result*, from the feature index."""
    index = feature_index(feature_index_path(ds, result.feature)).read()
    rows = index[index["run_id"] == result.run_id]
    return {
        (str(row["group"]), str(row["sequence"])): sorted(
            int(frame)
            for frame in pd.read_parquet(ds.resolve_path(row["abs_path"]))[
                "frame"
            ].unique()
        )
        for _, row in rows.iterrows()
    }


@pytest.mark.parametrize("declared", [True, False], ids=["declared", "undeclared"])
@pytest.mark.parametrize("overlap", [0, 3])
def test_a_feature_input_reads_frame_extents_under_its_upstream_variant(
    tmp_path: Path, declared: bool, overlap: int
) -> None:
    """A feature-only run needs no pinned tracks variant beside two variants.

    The upstream read ``convert.v1``, and the extents of the continuous group
    come from that variant. ``convert.v2``'s extents would refuse the overlapped run.
    """
    ds = _two_variants(tmp_path, declared=declared)
    upstream = run_feature(
        ds, _FrameEcho(), overlap_frames=overlap, tracks_run_id="convert.v1"
    )

    result = run_feature(
        ds, _FrameEcho(_FrameEcho.Inputs((upstream,))), overlap_frames=overlap
    )

    frames = _frames_written(ds, result)
    assert sorted(frames) == [("", "solo"), ("rec", "a"), ("rec", "b")]
    assert frames[("rec", "b")] == list(range(10, 20))


def test_an_upstream_of_unknown_variant_refuses_a_member_with_two_variants(
    tmp_path: Path,
) -> None:
    """Without a known variant there is no defensible choice between the two."""
    ds = _two_variants(tmp_path, declared=True)
    upstream = run_feature(ds, _FrameEcho(), tracks_run_id="convert.v1")
    (result_run_root(ds, upstream) / "params.json").unlink()
    inputs = _FrameEcho.Inputs((upstream,))

    with pytest.raises(ValueError, match="2 variants"):
        _ = build_manifest(ds, inputs)

    _ = build_manifest(ds, inputs, tracks_run_id="convert.v1")


# --- The tracklets hook ---------------------------------------------------------

_TRACKLETS_VARIANT = "convert-trex.0.2-2222222222"


class _TrackletsEcho(ParallelFeature):
    """Writes on each row what its entry's tracklets flag was handed as."""

    name = "test-tracklets-echo"
    accepts_overlap = True

    def __init__(
        self, inputs: Inputs | None = None, params: dict[str, object] | None = None
    ) -> None:
        super().__init__(inputs, params)
        self.tracklets: dict[tuple[str, str], bool | None] = {}
        self.hook_calls = 0

    def set_tracklets(self, by_entry: Mapping[tuple[str, str], bool | None]) -> None:
        self.tracklets = dict(by_entry)
        self.hook_calls += 1

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        entry = (str(df["group"].iloc[0]), str(df["sequence"].iloc[0]))
        flag = self.tracklets.get(entry, "absent")
        return pd.DataFrame(
            {
                "frame": df["frame"],
                "id": df["id"],
                "group": df["group"],
                "sequence": df["sequence"],
                "tracklets": str(flag),
            }
        )


def _echoed(ds: Dataset, result: Result) -> dict[str, str]:
    root = result_run_root(ds, result)
    found: dict[str, str] = {}
    for path in sorted(root.glob("*.parquet")):
        table = pd.read_parquet(path)
        found[str(table["sequence"].iloc[0])] = str(table["tracklets"].iloc[0])
    return found


@pytest.mark.parametrize("mode", ["thread", "process"])
def test_run_feature_passes_each_entrys_tracklets_to_the_hook(
    tmp_path: Path, mode: str
) -> None:
    ds = make_dataset(tmp_path / "ds")
    for sequence, flag in (("s_false", False), ("s_true", True), ("s_unknown", None)):
        add_tracks_variant(
            ds,
            _TRACKLETS_VARIANT,
            sequence,
            std_format="mosaic_v1",
            carries_tracklets=flag,
        )
    feature = _TrackletsEcho()

    result = run_feature(ds, feature, parallel_workers=2, parallel_mode=mode)

    assert feature.hook_calls == 1
    assert feature.tracklets == {
        ("", "s_false"): False,
        ("", "s_true"): True,
        ("", "s_unknown"): None,
    }
    assert _echoed(ds, result) == {
        "s_false": "False",
        "s_true": "True",
        "s_unknown": "None",
    }


@pytest.mark.parametrize(
    ("tracks_run_id", "expected"),
    [
        (None, {"only": "False", "both": "True"}),
        ("", {"only": "False", "both": "False"}),
    ],
    ids=["unpinned", "pinned-to-no-variant"],
)
def test_run_feature_passes_the_tracklets_of_the_unlabeled_rows_it_reads(
    tmp_path: Path, tracks_run_id: str | None, expected: dict[str, str]
) -> None:
    ds = make_dataset(tmp_path / "ds")
    for run_id, sequence, flag in (
        ("", "only", False),
        ("", "both", False),
        (_TRACKLETS_VARIANT, "both", True),
    ):
        add_tracks_variant(
            ds, run_id, sequence, std_format="mosaic_v1", carries_tracklets=flag
        )

    result = run_feature(ds, _TrackletsEcho(), tracks_run_id=tracks_run_id)

    assert _echoed(ds, result) == expected


@pytest.mark.parametrize("sequence", ["read", "other"])
def test_a_second_variant_published_while_a_run_starts_does_not_end_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sequence: str
) -> None:
    """The answers are those of the rows the manifest resolved, which came first."""
    ds = make_dataset(tmp_path / "ds")
    add_tracks_variant(
        ds,
        _TRACKLETS_VARIANT,
        "read",
        "other",
        std_format="mosaic_v1",
        carries_tracklets=False,
    )
    resolve = run_module.input_manifest

    def resolve_then_publish(*args: object, **kwargs: object) -> object:
        resolved = resolve(*args, **kwargs)  # pyright: ignore[reportArgumentType]
        add_tracks_variant(
            ds,
            "trex.0.1-bbbbbbbbbb",
            sequence,
            std_format="mosaic_v1",
            carries_tracklets=True,
        )
        return resolved

    monkeypatch.setattr(run_module, "input_manifest", resolve_then_publish)
    feature = _TrackletsEcho()

    _ = run_feature(ds, feature, scope=Scope(entries=[("", "read")]))

    assert feature.tracklets == {("", "read"): False}


def test_run_feature_passes_an_empty_map_over_a_feature_input(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    add_tracks_variant(
        ds,
        _TRACKLETS_VARIANT,
        "s_false",
        std_format="mosaic_v1",
        carries_tracklets=False,
    )
    upstream = run_feature(ds, ParallelFeature())
    feature = _TrackletsEcho(Inputs((upstream,)))

    result = run_feature(ds, feature)

    assert feature.hook_calls == 1
    assert feature.tracklets == {}
    assert _echoed(ds, result) == {"s_false": "absent"}


def _recording_of_three(tmp_path: Path) -> Dataset:
    """The continuous group ``rec`` of ``a``, ``b`` and ``c``; the ids of ``a`` restart."""
    ds = make_dataset(tmp_path / "ds")
    for position, (sequence, flag) in enumerate(
        (("a", False), ("b", True), ("c", True))
    ):
        add_tracks_table(
            ds,
            _TRACKLETS_VARIANT,
            track_table("rec", sequence, n_rows=10, n_ids=4, start_frame=10 * position),
            std_format="mosaic_v1",
            carries_tracklets=flag,
        )
    ds.set_continuous_groups(["rec"])
    return ds


@pytest.mark.parametrize(
    ("overlap", "expected"),
    [
        (0, {("rec", "b"): True}),
        (3, {("rec", "a"): False, ("rec", "b"): True, ("rec", "c"): True}),
    ],
)
def test_the_tracklets_map_covers_the_neighbors_an_overlapped_run_reads(
    tmp_path: Path, overlap: int, expected: dict[tuple[str, str], bool]
) -> None:
    ds = _recording_of_three(tmp_path)
    feature = _TrackletsEcho()

    _ = run_feature(
        ds, feature, scope=Scope(entries=[("rec", "b")]), overlap_frames=overlap
    )

    assert feature.tracklets == expected


@pytest.mark.parametrize("mode", ["thread", "process"])
@pytest.mark.parametrize(
    ("build", "column"),
    [
        (
            lambda: CollectiveMotionMetrics(params={"min_individuals": 1}),
            "group_angvel",
        ),
        (lambda: LocalOrderMetrics(params={"radius": 1e6}), "heading_x"),
    ],
    ids=["collective-motion-metrics", "local-order-metrics"],
)
def test_a_neighbor_without_tracklets_outside_the_scope_is_recognized(
    tmp_path: Path, build: Callable[[], Feature], column: str, mode: str
) -> None:
    """No id is matched from ``a`` into ``b`` when the run's scope is ``b`` alone."""
    ds = _recording_of_three(tmp_path)

    result = run_feature(
        ds,
        build(),
        scope=Scope(entries=[("rec", "b")]),
        overlap_frames=3,
        parallel_workers=2,
        parallel_mode=mode,
    )

    (path,) = result_run_root(ds, result).glob("*.parquet")
    table = pd.read_parquet(path)
    first = table["frame"] == 10
    assert first.any()
    assert table.loc[first, column].isna().all()
    assert table.loc[~first, column].notna().all()


# --- A tool the worker lacks ----------------------------------------------------


class _ToolMissing(ParallelFeature):
    """Marks each entry that it starts, and then finds that its tool is missing."""

    name = "test-tool-missing"

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        marks = Path(os.environ["MOSAIC_TEST_MARK_DIR"])
        (marks / str(df["sequence"].iloc[0])).touch()
        raise ToolUnavailable("fake-tool", "environment", "fake-tool is not set up")


def test_a_tool_unavailable_in_a_process_worker_refuses_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    sequences = [f"seq_{index}" for index in range(8)]
    add_tracks_variant(ds, _TRACKLETS_VARIANT, *sequences, std_format="mosaic_v1")
    marks = tmp_path / "marks"
    marks.mkdir()
    monkeypatch.setenv("MOSAIC_TEST_MARK_DIR", str(marks))
    workers = 2

    with pytest.raises(ToolUnavailable) as refused:
        _ = run_feature(
            ds,
            _ToolMissing(),
            parallel_workers=workers,
            parallel_mode="process",
            execution_id="TESTUNAVAILABLE",
        )

    assert refused.value.reason == "tool_unavailable"
    assert refused.value.detail == {"tool": "fake-tool", "cause": "environment"}
    snapshot = read_run(run_log_dir(ds.base_dir), "TESTUNAVAILABLE")
    assert snapshot is not None
    assert snapshot["status"] == "failed"
    recorded = json.loads(snapshot["error_json"])
    assert recorded["reason"] == "tool_unavailable"
    assert (recorded["tool"], recorded["cause"]) == ("fake-tool", "environment")
    # A future that is already running cannot be cancelled, and the pool holds
    # at most one per worker. Entries beyond those are never started.
    assert len(list(marks.iterdir())) <= workers
    assert list(ds.get_root("features").glob("*/*/*.parquet")) == []


_EXIT_VARIANT = "convert-trex.0.2-1111111111"
_EXIT_SEQUENCES = ("seq_a", "seq_b", "seq_c", "seq_d")


def _fail_the_third_write(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the third output a run writes raise ``OSError``, as a full disk does."""
    written: list[str] = []

    def before(meta: FeatureMeta) -> None:
        if len(written) == 2:
            message = "no space left on device"
            raise OSError(message)
        written.append(meta.sequence)

    monkeypatch.setattr(entry_task_module, "write_output", wrapped_write(before))


def _indexed_sequences(ds: Dataset, storage: str, run_id: str) -> list[str]:
    index = feature_index(feature_index_path(ds, storage)).read(run_id=run_id)
    return sorted(index["sequence"])


def test_an_error_while_writing_an_output_keeps_the_rows_of_the_outputs_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    add_tracks_variant(ds, _EXIT_VARIANT, *_EXIT_SEQUENCES, std_format="mosaic_v1")
    _fail_the_third_write(monkeypatch)

    with pytest.raises(OSError, match="no space left"):
        _ = run_feature(ds, ParallelFeature(), execution_id="TESTEXITROWS")

    snapshot = read_run(run_log_dir(ds.base_dir), "TESTEXITROWS")
    assert snapshot is not None
    assert snapshot["status"] == "failed"
    assert snapshot["entries_written"] == 2
    assert snapshot["run_id"] is not None
    assert _indexed_sequences(
        ds, "prov-parallel__from__tracks", snapshot["run_id"]
    ) == ["seq_a", "seq_b"]


def test_a_failed_flush_on_the_way_out_leaves_the_original_error_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    add_tracks_variant(ds, _EXIT_VARIANT, *_EXIT_SEQUENCES, std_format="mosaic_v1")
    _fail_the_third_write(monkeypatch)

    def refuse_append(
        self: IndexCSV[FeatureIndexRow], rows: list[FeatureIndexRow]
    ) -> None:
        message = "index.csv is locked"
        raise IndexLockTimeout(message)

    monkeypatch.setattr(IndexCSV, "append", refuse_append)

    with pytest.raises(OSError, match="no space left") as raised:
        _ = run_feature(ds, ParallelFeature(), execution_id="TESTEXITFLUSH")

    assert any("index.csv is locked" in note for note in raised.value.__notes__)
    snapshot = read_run(run_log_dir(ds.base_dir), "TESTEXITFLUSH")
    assert snapshot is not None
    assert snapshot["status"] == "failed"
    assert json.loads(snapshot["error_json"])["type"] == "OSError"


# --- The summary keys a step joined ---------------------------------------------


class _ArenaEcho:
    """Writes one payload column per ``(frame, id)``, and an ``arena`` when told to."""

    name = "test-echo"
    version = "0.1"
    parallelizable = True
    scope_dependent = False
    accepts_overlap = False
    emits: EmitsLevel = "individual"
    consumed_roots: tuple[str, ...] = ()
    column = "value"
    with_arena = True

    class Inputs(TrackInputs):
        pass

    class Params(Params):
        pass

    def __init__(self, inputs: _ArenaEcho.Inputs | None = None) -> None:
        self._inputs = inputs or self.Inputs(("tracks",))
        self._params = self.Params()

    @property
    def inputs(self) -> _ArenaEcho.Inputs:
        return self._inputs

    @property
    def params(self) -> _ArenaEcho.Params:
        return self._params

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        _ = run_root, artifact_paths, dependency_lookups
        return True

    def fit(self, inputs: InputStream) -> None:
        _ = inputs

    def save_state(self, run_root: Path) -> None:
        _ = run_root

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        table = pd.DataFrame(
            {"frame": df["frame"], "id": df["id"], self.column: df["feat_a"]}
        )
        if self.with_arena:
            table["arena"] = "a"
        return table


class _EchoAlpha(_ArenaEcho):
    name = "test-echo-alpha"
    column = "alpha"


class _EchoBeta(_ArenaEcho):
    name = "test-echo-beta"
    column = "beta"


class _PlainAlpha(_EchoAlpha):
    name = "test-plain-alpha"
    with_arena = False


class _PlainBeta(_EchoBeta):
    name = "test-plain-beta"
    with_arena = False


class _JoinsTwo:
    """Reads several inputs that merge, and writes ``total``, the sum of two columns."""

    name = "test-joins-two"
    version = "0.1"
    parallelizable = True
    scope_dependent = False
    accepts_overlap = False
    emits: EmitsLevel = "individual"
    consumed_roots: tuple[str, ...] = ()

    class Inputs(Inputs[TrackInput | Result]):
        pass

    class Params(Params):
        pass

    def __init__(self, inputs: _JoinsTwo.Inputs) -> None:
        self._inputs = inputs
        self._params = self.Params()
        self.apply_calls = 0
        self.columns_seen: list[list[str]] = []

    @property
    def inputs(self) -> _JoinsTwo.Inputs:
        return self._inputs

    @property
    def params(self) -> _JoinsTwo.Params:
        return self._params

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        _ = run_root, artifact_paths, dependency_lookups
        return True

    def fit(self, inputs: InputStream) -> None:
        _ = inputs

    def save_state(self, run_root: Path) -> None:
        _ = run_root

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        self.apply_calls += 1
        self.columns_seen.append(sorted(str(column) for column in df.columns))
        return self.combine(df)

    def combine(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {"frame": df["frame"], "id": df["id"], "total": df["alpha"] + df["beta"]}
        )


def _joining(ds: Dataset, *, arena: bool) -> _JoinsTwo:
    """A consumer of two upstream runs, which share ``arena`` when *arena* is set."""
    first = _EchoAlpha() if arena else _PlainAlpha()
    second = _EchoBeta() if arena else _PlainBeta()
    inputs = _JoinsTwo.Inputs((run_feature(ds, first), run_feature(ds, second)))
    return _JoinsTwo(inputs)


def _two_entry_dataset(tmp_path: Path) -> Dataset:
    ds = make_dataset(tmp_path / "ds")
    for sequence in ("s1", "s2"):
        add_tracks_table(ds, "convert.v1", track_table("g", sequence, n_rows=10))
    return ds


def _summary_cells(ds: Dataset, result: Result) -> dict[str, str]:
    index = feature_index(feature_index_path(ds, result.feature)).read(
        run_id=result.run_id
    )
    return dict(zip(index["sequence"], index["consumed_summary_join"], strict=True))


def _blank_the_cells(ds: Dataset, result: Result) -> None:
    assert result.run_id is not None
    _ = feature_index(feature_index_path(ds, result.feature)).update_cells(
        result.run_id, {"consumed_summary_join": ""}
    )


def test_a_run_records_the_summary_keys_its_inputs_joined(tmp_path: Path) -> None:
    ds = _two_entry_dataset(tmp_path)

    result = run_feature(ds, _joining(ds, arena=True))

    assert _summary_cells(ds, result) == {"s1": "arena", "s2": "arena"}


def test_a_run_whose_inputs_share_no_summary_key_records_a_blank_cell(
    tmp_path: Path,
) -> None:
    ds = _two_entry_dataset(tmp_path)

    result = run_feature(ds, _joining(ds, arena=False))

    assert _summary_cells(ds, result) == {"s1": "", "s2": ""}


def test_the_joined_arena_is_one_column_of_the_merged_input(tmp_path: Path) -> None:
    ds = _two_entry_dataset(tmp_path)
    consumer = _joining(ds, arena=True)

    _ = run_feature(ds, consumer)

    assert consumer.columns_seen
    assert all(
        "arena" in columns and "arena__1" not in columns
        for columns in consumer.columns_seen
    )


def test_a_row_with_a_blank_cell_whose_entry_joins_nothing_is_served_unchanged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _two_entry_dataset(tmp_path)
    first = run_feature(ds, _joining(ds, arena=False))
    before = output_bytes(ds, first)
    consumer = _joining(ds, arena=False)
    _ = capsys.readouterr()

    second = run_feature(ds, consumer)

    assert second.run_id == first.run_id
    assert consumer.apply_calls == 0
    assert output_bytes(ds, second) == before
    assert _summary_cells(ds, second) == {"s1": "", "s2": ""}
    stderr = capsys.readouterr().err
    assert "summary" not in stderr
    assert "cannot serve" not in stderr


def test_a_row_with_a_blank_cell_whose_entry_now_joins_arena_recomputes_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _two_entry_dataset(tmp_path)
    first = run_feature(ds, _joining(ds, arena=True))
    _blank_the_cells(ds, first)
    _ = capsys.readouterr()

    recomputing = _joining(ds, arena=True)
    second = run_feature(ds, recomputing)

    assert second.run_id == first.run_id
    assert recomputing.apply_calls == 2
    assert "the summary keys its inputs join on changed" in capsys.readouterr().err
    assert _summary_cells(ds, second) == {"s1": "arena", "s2": "arena"}

    serving = _joining(ds, arena=True)
    third = run_feature(ds, serving)

    assert third.run_id == first.run_id
    assert serving.apply_calls == 0
    assert _summary_cells(ds, third) == {"s1": "arena", "s2": "arena"}


def test_a_row_recorded_with_other_keys_recomputes(tmp_path: Path) -> None:
    ds = _two_entry_dataset(tmp_path)
    first = run_feature(ds, _joining(ds, arena=True))
    assert first.run_id is not None
    _ = feature_index(feature_index_path(ds, first.feature)).update_cells(
        first.run_id, {"consumed_summary_join": "legacy:arena"}
    )
    consumer = _joining(ds, arena=True)

    second = run_feature(ds, consumer)

    assert consumer.apply_calls == 2
    assert _summary_cells(ds, second) == {"s1": "arena", "s2": "arena"}


class _ReadsTotal(_JoinsTwo):
    """Reads the output of the consumer of two inputs, and doubles its total."""

    name = "test-reads-total"

    def combine(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {"frame": df["frame"], "id": df["id"], "double": df["total"] * 2}
        )


def _reading_total(upstream: Result) -> _ReadsTotal:
    return _ReadsTotal(_JoinsTwo.Inputs((upstream,)))


def _input_cells(ds: Dataset, result: Result) -> dict[str, str]:
    index = feature_index(feature_index_path(ds, result.feature)).read(
        run_id=result.run_id
    )
    return dict(
        zip(index["sequence"], index["consumed_input_composition"], strict=True)
    )


def test_a_downstream_entry_recomputes_once_after_its_upstream_joins_under_the_new_rule(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _two_entry_dataset(tmp_path)
    upstream = run_feature(ds, _joining(ds, arena=True))
    downstream = run_feature(ds, _reading_total(upstream))
    assert _input_cells(ds, downstream) == {
        "s1": "join=arena;/",
        "s2": "join=arena;/",
    }
    assert downstream.run_id is not None
    _blank_the_cells(ds, upstream)
    _ = feature_index(feature_index_path(ds, downstream.feature)).update_cells(
        downstream.run_id, {"consumed_input_composition": ""}
    )
    assert drifted(ds, downstream) == ()
    _ = capsys.readouterr()

    _ = run_feature(ds, _joining(ds, arena=True))

    assert _summary_cells(ds, upstream) == {"s1": "arena", "s2": "arena"}
    assert drifted(ds, downstream) == (("g", "s1"), ("g", "s2"))

    recomputing = _reading_total(upstream)
    second = run_feature(ds, recomputing)

    assert second.run_id == downstream.run_id
    assert recomputing.apply_calls == 2
    assert _input_cells(ds, second) == {"s1": "join=arena;/", "s2": "join=arena;/"}
    assert drifted(ds, downstream) == ()

    serving = _reading_total(upstream)
    third = run_feature(ds, serving)

    assert third.run_id == downstream.run_id
    assert serving.apply_calls == 0


def test_a_joined_run_marked_as_an_earlier_merge_reads_as_drifted_without_a_footer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _two_entry_dataset(tmp_path)
    consumer = _joining(ds, arena=True)
    result = run_feature(ds, consumer)
    assert drifted(ds, result) == ()
    assert result.run_id is not None
    _ = feature_index(feature_index_path(ds, result.feature)).update_cells(
        result.run_id, {"consumed_summary_join": "legacy:arena"}
    )
    counter = _FooterCount(monkeypatch)
    counter.watch(ds, (result, *consumer.inputs.feature_inputs))

    entries = drifted(ds, result)

    assert entries == (("g", "s1"), ("g", "s2"))
    assert counter.parsed == []


class _FooterCount:
    """The parquet footers parsed for the files of the runs that it watches."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from mosaic.core.pipeline import parquet_reader

        self.watched: set[Path] = set()
        self.parsed: list[Path] = []
        real = parquet_reader.parse_footer

        def counting(path: Path) -> parquet_reader.ParquetFooter:
            if path in self.watched:
                self.parsed.append(path)
            return real(path)

        monkeypatch.setattr(parquet_reader, "parse_footer", counting)

    def watch(self, ds: Dataset, results: tuple[Result, ...]) -> None:
        for result in results:
            self.watched.update(result_run_root(ds, result).glob("*.parquet"))


def test_the_cache_check_reads_one_footer_per_input_file_of_each_cached_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _two_entry_dataset(tmp_path)
    consumer = _joining(ds, arena=True)
    _ = run_feature(ds, consumer)
    counter = _FooterCount(monkeypatch)
    counter.watch(ds, consumer.inputs.feature_inputs)

    _ = run_feature(ds, _JoinsTwo(consumer.inputs))

    assert len(counter.parsed) == 4
    assert len(set(counter.parsed)) == 4


def test_the_cache_check_reads_no_input_footer_where_no_summary_key_can_be_shared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mosaic.core.pipeline.graph import columns as graph_columns

    ds = _two_entry_dataset(tmp_path)
    consumer = _joining(ds, arena=False)
    first = run_feature(ds, consumer)
    counter = _FooterCount(monkeypatch)
    counter.watch(ds, consumer.inputs.feature_inputs)
    monkeypatch.setattr(graph_columns, "may_share_summary_key", no_summary_key)
    serving = _JoinsTwo(consumer.inputs)

    second = run_feature(ds, serving)

    assert second.run_id == first.run_id
    assert serving.apply_calls == 0
    assert counter.parsed == []
    assert _summary_cells(ds, second) == {"s1": "", "s2": ""}


def test_a_row_written_before_the_summary_cell_existed_reads_blank(
    tmp_path: Path,
) -> None:
    ds = _two_entry_dataset(tmp_path)
    result = run_feature(ds, _joining(ds, arena=True))
    assert result.run_id is not None
    path = feature_index_path(ds, result.feature)
    stored = pd.read_csv(path, dtype=str, keep_default_na=False)
    older = stored.drop(columns=["consumed_summary_join"])
    older.to_csv(path, index=False)

    adopted = adopt_feature_columns(older)
    reads = recorded_tracks_reads(ds, result.feature, result.run_id)

    assert set(adopted["consumed_summary_join"]) == {""}
    assert {read.summary_join for read in reads.values()} == {""}


# --- inputs joined by the entry or by a summary key ------------------------------


class _EntryValue(_ArenaEcho):
    """One row per entry, naming nobody: the entry's first frame."""

    name = "test-entry-value"
    emits: EmitsLevel = "unidentified"

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"first_frame": [int(df["frame"].min())]})


class _ArenaCount(_ArenaEcho):
    """One row per arena, naming nobody: the rows the arena holds."""

    name = "test-arena-count"
    emits: EmitsLevel = "unidentified"

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.groupby("arena").size().reset_index(name="count")


class _FrameArenaMean(_ArenaEcho):
    """One row per frame and arena, naming nobody."""

    name = "test-frame-arena-mean"
    emits: EmitsLevel = "unidentified"

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        grouped = df.groupby(["frame", "time", "arena"])["feat_a"]
        return grouped.mean().reset_index(name="mean")


class _ReadsEntryValue(_JoinsTwo):
    name = "test-reads-entry-value"

    def combine(self, df: pd.DataFrame) -> pd.DataFrame:
        return df[["frame", "id", "alpha", "first_frame"]]


class _ReadsArenaSummaries(_JoinsTwo):
    name = "test-reads-arena-summaries"

    def combine(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {"frame": df["frame"], "id": df["id"], "total": df["count"] + df["mean"]}
        )


def test_an_entry_of_a_continuous_group_joins_the_value_of_its_own_sequence(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    for index, sequence in enumerate(("s1", "s2", "s3")):
        table = track_table("g", sequence, n_rows=10, start_frame=10 * index)
        add_tracks_table(ds, "convert.v1", table)
    ds.set_continuous_groups(["g"])
    alpha = run_feature(ds, _EchoAlpha())
    first_frames = run_feature(ds, _EntryValue())

    result = run_feature(ds, _ReadsEntryValue(_JoinsTwo.Inputs((alpha, first_frames))))

    written = _written_by_entry(ds, result)
    assert {key: set(table["first_frame"]) for key, table in written.items()} == {
        ("g", "s1"): {0},
        ("g", "s2"): {10},
        ("g", "s3"): {20},
    }
    assert {key: len(table) for key, table in written.items()} == {
        ("g", "s1"): 10,
        ("g", "s2"): 10,
        ("g", "s3"): 10,
    }


def test_the_cell_follows_a_per_arena_summary_joined_by_the_arena(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    for sequence in ("s1", "s2"):
        table = track_table("g", sequence, n_rows=10).assign(arena="a")
        add_tracks_table(ds, "convert.v1", table)
    counts = run_feature(ds, _ArenaCount())
    means = run_feature(ds, _FrameArenaMean())
    consumer = _ReadsArenaSummaries(_JoinsTwo.Inputs(("tracks", counts, means)))

    result = run_feature(ds, consumer)

    assert _summary_cells(ds, result) == {"s1": "arena", "s2": "arena"}
    assert consumer.apply_calls == 2
    assert all(
        {"arena", "count", "mean"} <= set(columns)
        and not {"arena__1", "arena__2"} & set(columns)
        for columns in consumer.columns_seen
    )


# --- the cell of a position that widens by id ------------------------------------


class _PairBins(_ArenaEcho):
    """Pair summaries per bin and arena, naming both individuals."""

    name = "test-pair-bins"
    emits: EmitsLevel = "pair"
    column = "pair_value"

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        table = pd.DataFrame(
            {
                "id1": [0, 1],
                "id2": [1, 0],
                "bin_start": 0,
                "bin_end": 10,
                self.column: [1.0, 2.0],
            }
        )
        if self.with_arena:
            table["arena"] = "a"
        return table


class _PairBinsWithoutArena(_PairBins):
    name = "test-pair-bins-plain"
    column = "pair_other"
    with_arena = False


class _IdBins(_ArenaEcho):
    """One summary row per individual, bin and arena."""

    name = "test-id-bins"

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "id": [0, 1],
                "bin_start": 0,
                "bin_end": 10,
                "arena": "a",
                "id_value": [3.0, 5.0],
            }
        )


class _WidensBins(_JoinsTwo):
    name = "test-widens-bins"
    emits: EmitsLevel = "pair"

    def combine(self, df: pd.DataFrame) -> pd.DataFrame:
        return df[["id1", "id2", "pair_value", "id_value__id1", "pair_other"]]


def test_the_cell_holds_the_keys_of_the_shared_key_join_after_a_widening_by_id(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    add_tracks_table(ds, "convert.v1", track_table("g", "s1", n_rows=10, n_ids=2))
    consumer = _WidensBins(
        _JoinsTwo.Inputs(
            (
                run_feature(ds, _PairBins()),
                run_feature(ds, _IdBins()),
                run_feature(ds, _PairBinsWithoutArena()),
            )
        )
    )

    result = run_feature(ds, consumer)

    assert consumer.apply_calls == 1
    assert _summary_cells(ds, result) == {"s1": "bin_end,bin_start"}
    assert {"arena", "arena__id1", "arena__id2"} <= set(consumer.columns_seen[0])


class _ReadsArenaCountsAndEntryValue(_JoinsTwo):
    name = "test-reads-arena-counts-and-entry-value"
    emits: EmitsLevel = "unidentified"

    def combine(self, df: pd.DataFrame) -> pd.DataFrame:
        return df[["arena", "count", "first_frame"]]


def test_a_step_joins_a_per_arena_collective_with_a_per_entry_collective_by_the_entry(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    table = track_table("g", "s1", n_rows=10, n_ids=2)
    add_tracks_table(
        ds, "convert.v1", table.assign(arena=["a", "b"] * (len(table) // 2))
    )
    counts = run_feature(ds, _ArenaCount())
    first_frames = run_feature(ds, _EntryValue())
    consumer = _ReadsArenaCountsAndEntryValue(_JoinsTwo.Inputs((counts, first_frames)))

    result = run_feature(ds, consumer)

    written = _written_by_entry(ds, result)[("g", "s1")]
    assert sorted(written["arena"]) == ["a", "b"]
    assert set(written["first_frame"]) == {0}
    assert _summary_cells(ds, result) == {"s1": ""}


# --- a step that declares how its later inputs merge ---------------------------------

_KEEP_DROP = InputJoin(missing="keep", extra="drop")


def _recorded_params(ds: Dataset, result: Result) -> dict[str, object]:
    return json.loads((result_run_root(ds, result) / "params.json").read_text())


def test_a_declared_run_has_its_own_run_id_and_records_the_join(tmp_path: Path) -> None:
    ds = declared_join_dataset(tmp_path, "s1")
    first, second = binned_run(ds, "a"), binned_run(ds, "b")

    undeclared = run_feature(ds, echo_of(first, second))
    declared = run_feature(ds, echo_of(first, second), join=_KEEP_DROP)
    refusing = run_feature(ds, echo_of(first, second), join=InputJoin())

    assert len({undeclared.run_id, declared.run_id, refusing.run_id}) == 3
    assert "_join" in _recorded_params(ds, undeclared)
    assert _recorded_params(ds, undeclared)["_join"] is None
    assert _recorded_params(ds, declared)["_join"] == {
        "missing": "keep",
        "extra": "drop",
    }
    assert _recorded_params(ds, refusing)["_join"] == {
        "missing": "keep",
        "extra": "refuse",
    }


def test_the_same_declaration_names_the_same_run(tmp_path: Path) -> None:
    ds = declared_join_dataset(tmp_path, "s1")
    first, second = binned_run(ds, "a"), binned_run(ds, "b")

    one = run_feature(ds, echo_of(first, second), join=_KEEP_DROP)
    again = run_feature(
        ds, echo_of(first, second), join=InputJoin(missing="keep", extra="drop")
    )

    assert again.run_id == one.run_id
    assert again.cache_hit


_FIRST = Result(feature="first__from__tracks", run_id="0.1-aaaaaaaaaa")
_SECOND = Result(feature="second__from__tracks", run_id="0.1-bbbbbbbbbb")


@pytest.mark.parametrize(
    "slug, inputs, sentence",
    [
        (None, [_FIRST], join_refusal(1, stacks=False, cross_join=False)),
        (
            "evaluate-labels",
            [_FIRST, _SECOND],
            join_refusal(2, stacks=True, cross_join=False),
        ),
        (
            "interaction-crop-pipeline",
            [_FIRST, _SECOND],
            join_refusal(2, stacks=False, cross_join=True),
        ),
    ],
    ids=["one-input", "evaluate-labels", "interaction-crop-pipeline"],
)
def test_a_join_where_it_has_no_meaning_is_refused_before_anything_is_resolved(
    tmp_path: Path, slug: str | None, inputs: list[Result], sentence: str
) -> None:
    ds = make_dataset(tmp_path / "ds")
    feature = (
        echo_of(*inputs)
        if slug is None
        else build_feature(slug, [item.model_dump() for item in inputs], None)
    )

    with pytest.raises(ValueError, match=re.escape(sentence)):
        _ = run_feature(ds, feature, join=InputJoin())

    assert sentence
    assert list(ds.get_root("features").iterdir()) == []


def _bins_that_differ(tmp_path: Path) -> tuple[Dataset, Result, Result]:
    """Two runs over ``s1`` and ``s2`` whose first two bins are cut at 10 and at 5."""
    ds = declared_join_dataset(tmp_path, "s1", "s2")
    return (
        ds,
        binned_run(ds, "a", edges=(0.0, 10.0, 20.0, 30.0)),
        binned_run(ds, "b", edges=(0.0, 5.0, 20.0, 30.0)),
    )


@pytest.mark.parametrize("mode", run_modes(2), ids=lambda mode: mode.name)
def test_a_dropped_row_under_extra_drop_is_recorded_for_its_entry(
    tmp_path: Path, mode: RunMode
) -> None:
    ds = declared_join_dataset(tmp_path, "s1", "s2")
    first = binned_run(ds, "a", skip={"s2": (2,)})
    second = binned_run(ds, "b")

    result = run_feature(
        ds, echo_of(first, second), join=_KEEP_DROP, **mode.run_kwargs()
    )

    assert_ran_in_mode(ds, mode, entries=2)
    (event,) = latest_events(ds, "rows_unmatched")
    assert event["key"] == make_entry_key("g", "s2")
    assert event["input"] == 1
    assert event["merged_unmatched"] == 0
    assert event["incoming_unmatched"] == 3
    assert len(event["incoming_first"]) == 3
    assert len(entry_table(ds, result, "s2")) == 6
    assert len(entry_table(ds, result, "s1")) == 9


def test_the_unmatched_rows_of_an_undeclared_run_are_recorded_and_leave_its_output(
    tmp_path: Path,
) -> None:
    ds, first, second = _bins_that_differ(tmp_path)

    result = run_feature(ds, echo_of(first, second))

    events = latest_events(ds, "rows_unmatched")
    assert sorted(str(event["key"]) for event in events) == [
        make_entry_key("g", "s1"),
        make_entry_key("g", "s2"),
    ]
    assert {
        (event["input"], event["merged_unmatched"], event["incoming_unmatched"])
        for event in events
    } == {(1, 6, 6)}
    for sequence in ("s1", "s2"):
        merged = load_entry_data(
            stored_specs(
                *(
                    result_run_root(ds, run)
                    / f"{make_entry_key('g', sequence)}.parquet"
                    for run in (first, second)
                )
            )
        )
        assert merged is not None
        pd.testing.assert_frame_equal(
            entry_table(ds, result, sequence), merged.reset_index(drop=True)
        )


def test_a_load_that_gives_no_rows_still_records_the_rows_its_merge_dropped(
    tmp_path: Path,
) -> None:
    ds = declared_join_dataset(tmp_path, "s1", "s2")
    first = keyed_run(ds, "a", skip={"s2": (0,)})
    second = keyed_run(ds, "b")

    result = run_feature(
        ds, echo_of(first, second), join=_KEEP_DROP, filter_start_frame=1000
    )

    assert result.failed_entries == ()
    assert result.entries_written == 0
    (event,) = latest_events(ds, "rows_unmatched")
    assert event["key"] == make_entry_key("g", "s2")
    assert event["incoming_unmatched"] == 3


def _lacking_inputs(
    tmp_path: Path, sequences: tuple[str, ...]
) -> tuple[Dataset, Result, Result]:
    """Runs over *sequences*, the second of which holds ``s1`` alone."""
    ds = declared_join_dataset(tmp_path, *sequences)
    return (
        ds,
        keyed_run(ds, "a"),
        keyed_run(ds, "b", scope=Scope(entries=[("g", "s1")])),
    )


def test_the_entries_an_intersection_leaves_out_of_a_scoped_run_are_named(
    tmp_path: Path,
) -> None:
    ds, first, second = _lacking_inputs(tmp_path, ("s1", "s2", "s3"))
    scope = Scope(entries=[("g", "s1"), ("g", "s2"), ("g", "s3")])

    _ = run_feature(ds, echo_of(first, second), scope=scope)

    (event,) = latest_events(ds, "entries_unmatched")
    assert event["count"] == 2
    assert event["entries"] == [
        {"key": make_entry_key("g", "s2"), "inputs": [1]},
        {"key": make_entry_key("g", "s3"), "inputs": [1]},
    ]


def test_the_entries_of_the_event_are_capped_and_its_count_is_exact(
    tmp_path: Path,
) -> None:
    sequences = tuple(f"s{number}" for number in range(1, 9))
    ds, first, second = _lacking_inputs(tmp_path, sequences)
    scope = Scope(entries=[("g", sequence) for sequence in sequences])

    _ = run_feature(ds, echo_of(first, second), scope=scope)

    (event,) = latest_events(ds, "entries_unmatched")
    assert event["count"] == 7
    assert [entry["key"] for entry in event["entries"]] == [
        make_entry_key("g", f"s{number}") for number in range(2, 2 + UNMATCHED_SAMPLE)
    ]


def test_a_scope_free_run_and_a_run_that_loses_no_entry_name_none(
    tmp_path: Path,
) -> None:
    ds, first, second = _lacking_inputs(tmp_path, ("s1", "s2"))

    _ = run_feature(ds, echo_of(first, second))
    assert latest_events(ds, "entries_unmatched") == []

    _ = run_feature(
        ds, echo_of(first, second), scope=Scope(entries=[("g", "s1")]), overwrite=True
    )
    assert latest_events(ds, "entries_unmatched") == []


class _FitsEcho(EchoFeature):
    """An ``as-input`` consumer that fits by keeping the table of every entry of its stream."""

    name = "test-fits-merged-echo"

    def __init__(
        self, inputs: EchoFeature.Inputs, params: dict[str, object] | None = None
    ) -> None:
        super().__init__(inputs, params)
        self.fitted: dict[str, pd.DataFrame] = {}
        self.fitted_count = 0

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        return False

    def fit(self, inputs: InputStream) -> None:
        self.fitted_count = inputs.n_entries
        self.fitted = {entry_key: frame.copy() for entry_key, frame in inputs()}


class _PinnedFitsEcho(_FitsEcho):
    """A fitter that streams ``s1`` and ``s2``, as one pinned to its training set does."""

    name = "test-pinned-fits-echo"
    fits = True
    fit_set_pinned_by = "inputs"

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        self.fitted_entries = (("g", "s1"), ("g", "s2"))
        return False

    def save_state(self, run_root: Path) -> None:
        _ = (run_root / "state.txt").write_text("fitted")


def test_a_fit_again_over_its_training_entries_reads_the_declared_merge_of_input_0(
    tmp_path: Path,
) -> None:
    ds = declared_join_dataset(tmp_path, "s1", "s2")
    first = keyed_run(ds, "a")
    second = keyed_run(ds, "b", skip={"s1": (5,)}, scope=Scope(entries=[("g", "s1")]))
    feature = _PinnedFitsEcho(_PinnedFitsEcho.Inputs((first, second)))

    _ = run_feature(ds, feature, join=InputJoin(), refit=True)

    assert list(feature.fitted) == [make_entry_key("g", "s1")]
    assert len(feature.fitted[make_entry_key("g", "s1")]) == 18
    assert feature.fitted_count == 2


_MODES = run_modes(2)


@pytest.mark.parametrize("mode", _MODES, ids=lambda mode: mode.name)
def test_a_fit_reads_the_declared_merge(tmp_path: Path, mode: RunMode) -> None:
    ds = declared_join_dataset(tmp_path, "s1", "s2")
    first = keyed_run(ds, "a")
    second = keyed_run(ds, "b", skip={"s1": (5,)})
    feature = _FitsEcho(_FitsEcho.Inputs((first, second)))

    result = run_feature(ds, feature, join=InputJoin(), **mode.run_kwargs())

    assert_ran_in_mode(ds, mode, entries=2)
    fitted = feature.fitted[make_entry_key("g", "s1")]
    assert len(fitted) == 18
    assert int(fitted["b"].isna().sum()) == 3
    assert len(entry_table(ds, result, "s1")) == 18


@pytest.mark.parametrize("mode", _MODES, ids=lambda mode: mode.name)
def test_an_overlapped_declared_run_reads_its_neighbors_through_the_declared_merge(
    tmp_path: Path, mode: RunMode
) -> None:
    ds = declared_join_dataset(tmp_path, "s1", "s2", continuous=True)
    first = keyed_run(ds, "a")
    second = keyed_run(ds, "b", skip={"s2": (6, 7)})
    feature = FilteredEchoWithOverlap(FilteredEchoWithOverlap.Inputs((first, second)))

    result = run_feature(
        ds, feature, join=InputJoin(), overlap_frames=2, **mode.run_kwargs()
    )

    assert_ran_in_mode(ds, mode, entries=2)
    for sequence in ("s1", "s2"):
        assert set(entry_table(ds, result, sequence)["n_pair_rows"]) == {24}


class _CrossJoining(EchoFeature):
    """An ``as-input`` consumer that merges its inputs on the frame alone."""

    name = "interaction-crop-pipeline"


def test_the_shared_position_of_a_cross_join_records_the_rows_it_drops(
    tmp_path: Path,
) -> None:
    ds = declared_join_dataset(tmp_path, "s1", "s2")
    first = keyed_run(ds, "a", skip={"s2": (0,)})
    second = keyed_run(ds, "b")

    _ = run_feature(ds, _CrossJoining(_CrossJoining.Inputs((first, second))))

    events = latest_events(ds, "rows_unmatched")
    assert [event["key"] for event in events] == [make_entry_key("g", "s2")]
    assert events[0]["input"] == 1
    assert events[0]["keys"] == ["frame", "id"]


def test_a_later_input_without_rows_records_its_summary_keys_and_the_rerun_is_cached(
    tmp_path: Path,
) -> None:
    ds = declared_join_dataset(tmp_path, "s1", "s2")
    first = binned_run(ds, "a")
    second = binned_run(ds, "b", skip={"s2": (0, 1, 2)})

    result = run_feature(ds, echo_of(first, second), join=InputJoin())

    assert _summary_cells(ds, result) == {
        "s1": "bin_end,bin_start",
        "s2": "bin_end,bin_start",
    }
    assert set(entry_table(ds, result, "s2")["b"].isna()) == {True}
    assert run_feature(ds, echo_of(first, second), join=InputJoin()).cache_hit
    assert latest_snapshot(ds)["status"] == "finished"
