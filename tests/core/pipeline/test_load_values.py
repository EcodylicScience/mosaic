"""`load_values` must be able to answer the refusal it can provoke.

It threads ``tracks_run_id`` precisely so a dataset holding two tracks recipes for
one sequence can say which to read, and its docstring explains why. For labels it
accepted nothing: it resolved each labels source with the default, where a run's
identity is built with a pinned selector. So on a dataset with two label recipes the
resolver refused and named a keyword ``load_values`` did not have.

The message compounded it by naming ``build_manifest``, which has no
``labels_run_id`` parameter either.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.helpers import make_entry_key
from mosaic.core.pipeline import run as run_module
from mosaic.core.pipeline.loading import row_individual_pairs
from mosaic.core.pipeline.manifest import UnrunFeatureInput
from mosaic.core.pipeline.labels_index import _ambiguous_label_variant_message
from mosaic.core.pipeline.labels_source import ResolvedLabelsSource
from mosaic.core.pipeline.run import load_values
from mosaic.core.pipeline.types import (
    DependencyLookup,
    GroundTruthLabelsSource,
    LabelsSource,
    ResultColumn,
    TracksColumn,
)
from tests.helpers import (
    NO_INDIVIDUAL_ROWS,
    MockDataset,
    add_track_sequences,
    individual_rows_beside_empty,
    labels_source_of,
    make_dataset,
    result_run_root,
)


def test_an_empty_selection_returns_an_empty_table(tmp_path: Path) -> None:
    assert load_values(make_dataset(tmp_path), []).shape == (0, 0)


def test_label_sources_alone_name_the_missing_table(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least one TracksColumn or ResultColumn"):
        load_values(make_dataset(tmp_path), [GroundTruthLabelsSource()])


def test_the_refusal_names_a_keyword_the_caller_can_pass() -> None:
    """It named build_manifest, which takes no such argument."""
    message = _ambiguous_label_variant_message(("", "seq"), ["a.0.1-aaa", "b.0.1-bbb"])

    assert "labels_run_id" in message
    assert "load_values" in message
    assert "build_manifest" not in message


def test_load_values_threads_the_labels_selector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The selector has to reach the lookup, which is where it stopped."""
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g1", "s1"), n_rows=4)

    seen: list[str | None] = []

    def _record(
        read_ds: Dataset,
        _feature: object,
        field: str,
        source: LabelsSource[str],
        *,
        labels_run_id: str | None = None,
    ) -> ResolvedLabelsSource:
        seen.append(labels_run_id)
        return labels_source_of(read_ds, field, source, {})

    monkeypatch.setattr(run_module, "resolve_labels_source", _record)

    _ = load_values(
        ds,
        [TracksColumn(column="X"), GroundTruthLabelsSource()],
        labels_run_id="chosen.0.1-abc",
    )

    assert seen == ["chosen.0.1-abc"]


def test_two_label_sources_of_one_kind_read_their_own_lookups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lookup belongs to its source, so a second source of a kind is not given the first's."""
    ds = make_dataset(tmp_path)
    add_track_sequences(ds, ("g1", "s1"), n_rows=4, n_ids=2)
    first = GroundTruthLabelsSource()
    second = GroundTruthLabelsSource(remap={2: 1})
    files = (
        _labels_file(tmp_path / "first.npz", label=2),
        _labels_file(tmp_path / "second.npz", label=0),
    )
    asked: list[LabelsSource[str]] = []

    def _resolve(
        read_ds: Dataset,
        _feature: object,
        field: str,
        source: LabelsSource[str],
        *,
        labels_run_id: str | None = None,
    ) -> ResolvedLabelsSource:
        asked.append(source)
        return labels_source_of(
            read_ds, field, source, {("g1", "s1"): files[len(asked) - 1]}
        )

    monkeypatch.setattr(run_module, "resolve_labels_source", _resolve)

    values = load_values(ds, [TracksColumn(column="X"), first, second])

    assert asked == [first, second]
    resident = values[values["id"] == 0]
    assert resident["labels-behavior"].unique().tolist() == [2]
    assert resident["labels-behavior-1"].unique().tolist() == [0]


def test_a_misspelled_result_column_is_refused(tmp_path: Path) -> None:
    """A ResultColumn naming no stored run is refused, not read as an empty frame."""
    ds = make_dataset(tmp_path)
    add_track_sequences(ds, ("g1", "s1"), n_rows=4)

    with pytest.raises(UnrunFeatureInput, match="speed-angvle"):
        _ = load_values(
            ds,
            [
                TracksColumn(column="X"),
                ResultColumn(feature="speed-angvle", column="speed"),
            ],
        )


def test_an_empty_result_column_feature_is_refused(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)
    add_track_sequences(ds, ("g1", "s1"), n_rows=4)

    with pytest.raises(UnrunFeatureInput, match="empty"):
        _ = load_values(ds, [TracksColumn(column="X"), ResultColumn(column="speed")])


def test_an_entry_whose_result_table_is_empty_is_skipped_with_a_note(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Its rows would lack the column, so the read leaves the entry out and says so."""
    ds, _, sparse = individual_rows_beside_empty(
        tmp_path, "s1", NO_INDIVIDUAL_ROWS, "s2"
    )

    values = load_values(
        ds,
        [
            TracksColumn(column="X"),
            ResultColumn(feature=sparse.feature, run_id=sparse.run_id, column="speed"),
        ],
    )

    assert set(values["sequence"]) == {"s1", "s2"}
    assert len(values) == 2 * 6 * 2
    assert make_entry_key("g", NO_INDIVIDUAL_ROWS) in capsys.readouterr().err


def test_selected_columns_keep_the_values_of_their_source(tmp_path: Path) -> None:
    ds, _, result = individual_rows_beside_empty(tmp_path, "s1", "s2")
    values = load_values(
        ds,
        [
            TracksColumn(column="X"),
            TracksColumn(column="Y"),
            ResultColumn(feature=result.feature, run_id=result.run_id, column="speed"),
            ResultColumn(feature=result.feature, run_id=result.run_id, column="X"),
        ],
    )
    assert set(values["sequence"]) == {"s1", "s2"}
    assert len(values) == 24
    np.testing.assert_array_equal(values["X"], 2 * values["frame"] + values["id"])
    np.testing.assert_array_equal(values["Y"], 10 - 2 * values["frame"] + values["id"])
    np.testing.assert_array_equal(values["speed"], 10 * values["frame"] + values["id"])
    assert "X-1" not in values


def test_a_literal_column_name_survives_duplicate_allocation(tmp_path: Path) -> None:
    ds, full, sparse = individual_rows_beside_empty(tmp_path, "s1")
    tracks = ds.get_root("tracks") / "g__s1.parquet"
    table = pd.read_parquet(tracks)
    table["speed-1"] = 42
    table.to_parquet(tracks)
    values = load_values(
        ds,
        [
            ResultColumn(feature=full.feature, run_id=full.run_id, column="speed"),
            ResultColumn(feature=sparse.feature, run_id=sparse.run_id, column="speed"),
            TracksColumn(column="speed-1"),
        ],
    )
    assert list(values.columns[-3:]) == ["speed", "speed-2", "speed-1"]
    assert values["speed"].eq(1).all()
    np.testing.assert_array_equal(
        values["speed-2"], 10 * values["frame"] + values["id"]
    )
    assert values["speed-1"].eq(42).all()


@pytest.mark.parametrize("incoming", [False, True], ids=["merged", "incoming"])
def test_a_literal_internal_suffix_keeps_its_source(
    tmp_path: Path, incoming: bool
) -> None:
    ds, full, sparse = individual_rows_beside_empty(tmp_path, "s1")
    tracks = ds.get_root("tracks") / "g__s1.parquet"
    literal = result_run_root(ds, sparse) / tracks.name if incoming else tracks
    table = pd.read_parquet(literal)
    table["speed__2"] = 42
    table.to_parquet(literal)
    values = load_values(
        ds,
        [
            TracksColumn(column="X"),
            ResultColumn(feature=full.feature, run_id=full.run_id, column="speed"),
            ResultColumn(feature=sparse.feature, run_id=sparse.run_id, column="speed"),
            ResultColumn(
                feature=sparse.feature, run_id=sparse.run_id, column="speed__2"
            )
            if incoming
            else TracksColumn(column="speed__2"),
        ],
    )
    assert values["speed"].eq(1).all()
    np.testing.assert_array_equal(
        values["speed-1"], 10 * values["frame"] + values["id"]
    )
    assert values["speed__2"].eq(42).all()


def _labels_file(path: Path, *, label: int = 2) -> Path:
    """A resident -> intruder event of *label* on every frame, with no background class."""
    np.savez(
        path,
        label_format="individual_pair_v1",
        frames=np.arange(4),
        individual_ids=np.tile([0, 1], (4, 1)),
        labels=np.full(4, label),
        label_ids=np.arange(4),
        label_names=np.array(["attack", "investigation", "mount", "other"]),
        background_id=np.int32(-1),
    )
    return path


def _with_labels(monkeypatch: pytest.MonkeyPatch, lookup: DependencyLookup) -> None:
    def _resolve(
        read_ds: Dataset,
        _feature: object,
        field: str,
        source: LabelsSource[str],
        *,
        labels_run_id: str | None = None,
    ) -> ResolvedLabelsSource:
        return labels_source_of(read_ds, field, source, lookup)

    monkeypatch.setattr(run_module, "resolve_labels_source", _resolve)


def test_an_entry_without_a_label_file_is_unlabeled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It used to read as all zeros, which is class 0."""
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g1", "s1"), n_rows=4)
    _with_labels(monkeypatch, {})

    values = load_values(ds, [TracksColumn(column="X"), GroundTruthLabelsSource()])

    assert values["labels-behavior"].tolist() == [-1] * 4


@pytest.mark.parametrize(
    ("source", "resident"),
    [
        (GroundTruthLabelsSource(), 2),
        (GroundTruthLabelsSource(remap={2: 1}), 1),
        (GroundTruthLabelsSource(mask=[2]), -1),
    ],
    ids=["plain", "remap", "mask"],
)
def test_rows_are_labeled_by_their_own_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: GroundTruthLabelsSource,
    resident: int,
) -> None:
    """A resident -> intruder event labels the resident's rows, not the intruder's.

    The source's remap and mask then apply to the resident's label.
    """
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g1", "s1"), n_rows=4, n_ids=2)
    _with_labels(monkeypatch, {("g1", "s1"): _labels_file(tmp_path / "s1.npz")})

    values = load_values(ds, [TracksColumn(column="X"), source])

    by_id = values.groupby("id")["labels-behavior"].unique()
    assert by_id[0].tolist() == [resident]
    assert by_id[1].tolist() == [-1]


def test_labels_without_a_frame_column_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rows that cannot be aligned used to come back as class 0."""
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g1", "s1"), n_rows=4)
    _with_labels(monkeypatch, {("g1", "s1"): _labels_file(tmp_path / "s1.npz")})
    tracks = ds.get_root("tracks") / "g1__s1.parquet"
    pd.read_parquet(tracks).drop(columns=["frame"]).to_parquet(tracks)

    with pytest.raises(ValueError, match="no 'frame' column"):
        _ = load_values(ds, [TracksColumn(column="X"), GroundTruthLabelsSource()])


def test_row_individual_pairs_prefers_pair_ids() -> None:
    """A pair row is aligned by its own direction, an individual row by its id."""
    pairs = pd.DataFrame({"frame": [0, 0], "id": [7, 7], "id1": [0, 1], "id2": [1, 0]})
    individuals = pd.DataFrame({"frame": [0, 0], "id": [0.0, np.nan]})

    pair_ids = row_individual_pairs(pairs)
    individual_ids = row_individual_pairs(individuals)

    assert pair_ids is not None and pair_ids.tolist() == [[0, 1], [1, 0]]
    assert individual_ids is not None
    assert individual_ids.tolist() == [[0, -1], [-1, -1]]
    assert row_individual_pairs(pd.DataFrame({"frame": [0]})) is None


def test_non_integer_ids_fall_back_to_frame_alignment() -> None:
    """Named individuals cannot be matched to an event's integer ids."""
    named = pd.DataFrame({"frame": [0, 1], "id": ["ant_a", "ant_b"]})
    fractional = pd.DataFrame({"frame": [0], "id1": [0.5], "id2": [1.0]})

    assert row_individual_pairs(named) is None
    assert row_individual_pairs(fractional) is None
