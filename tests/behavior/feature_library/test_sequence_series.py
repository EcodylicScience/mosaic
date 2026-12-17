"""The series code that the sequence classifiers share: runs, stretches and networks.

``collect_runs`` and ``predict_series`` take their labels and their model as
functions, so these tests give them plain arrays and need no torch. The rebuilt
network is the one test that does.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from mosaic.behavior.feature_library.helpers import (
    train_entries_and_labeled_rows_of_templates,
)
from mosaic.behavior.feature_library.sequence_series import (
    collect_runs,
    labeled_rows_preflight,
    predict_series,
    reference_in,
    rebuild_network,
    templates_train_entries,
)
from mosaic.core.helpers import UNLABELED
from mosaic.core.pipeline.inventory.params import RunParams
from mosaic.core.pipeline.types import DependencyLookup, InputStream
from mosaic.core.revision_labels import LabelInput

Entry = tuple[str, str]
A: Entry = ("train", "a")
B: Entry = ("train", "b")
C: Entry = ("test", "c")
FEATURES = ["f0", "f1"]
TEMPLATES_STORAGE = "extract-labeled-templates__from__temporal-stack"


def _table(entry: Entry, frames: Sequence[int]) -> pd.DataFrame:
    """One individual's rows: the frames, two columns that count them, and the entry."""
    count = np.asarray(frames, dtype=np.float64)
    return pd.DataFrame(
        {
            "frame": np.asarray(frames, dtype=np.int64),
            "group": entry[0],
            "sequence": entry[1],
            "id": 0,
            "f0": count,
            "f1": -count,
        }
    )


def _stream(tables: dict[Entry, pd.DataFrame]) -> InputStream:
    return InputStream(
        lambda: iter(
            (f"{group}/{sequence}", df) for (group, sequence), df in tables.items()
        ),
        n_entries=len(tables),
    )


def _label_files(entries: Sequence[Entry], root: Path) -> DependencyLookup:
    return {entry: root / f"{entry[0]}-{entry[1]}.npz" for entry in entries}


def _classes_where(
    labeled: npt.NDArray[np.bool_],
) -> Callable[[LabelInput, pd.DataFrame], npt.NDArray[np.intp]]:
    """Targets of one class index per frame, UNLABELED where *labeled* is False."""

    def targets_of(_: LabelInput, rows: pd.DataFrame) -> npt.NDArray[np.intp]:
        frames = rows["frame"].to_numpy()
        return np.where(labeled[frames], frames % 2, UNLABELED).astype(np.intp)

    return targets_of


def _outputs_where(
    scored: npt.NDArray[np.bool_],
) -> Callable[[LabelInput, pd.DataFrame], npt.NDArray[np.int8]]:
    """Targets of two outputs per frame: output 0 is scored where *scored* is True."""

    def targets_of(_: LabelInput, rows: pd.DataFrame) -> npt.NDArray[np.int8]:
        frames = rows["frame"].to_numpy()
        targets = np.full((len(frames), 2), -1, dtype=np.int8)
        targets[scored[frames], 0] = (frames[scored[frames]] % 2).astype(np.int8)
        return targets

    return targets_of


def _collect[T: np.generic](
    tables: dict[Entry, pd.DataFrame],
    targets_of: Callable[[LabelInput, pd.DataFrame], npt.NDArray[T]],
    tmp_path: Path,
    *,
    train: Sequence[Entry] | None = None,
    labeled: Sequence[Entry] | None = None,
    min_run: int = 3,
    by_block: bool = False,
    columns: list[str] | None = None,
    preflight: Callable[[int], None] | None = None,
    inputs: InputStream | None = None,
    output_names: Sequence[str] | None = None,
):
    train = list(tables) if train is None else list(train)
    return collect_runs(
        _stream(tables) if inputs is None else inputs,
        name="series-test",
        train_entries=train,
        label_files=_label_files(train if labeled is None else labeled, tmp_path),
        columns=columns,
        min_run=min_run,
        by_block=by_block,
        targets_of=targets_of,
        preflight=preflight,
        output_names=output_names,
    )


# --- collect_runs ------------------------------------------------------------------


def test_class_indices_and_int8_targets_cut_the_same_runs(tmp_path: Path) -> None:
    labeled = np.zeros(30, dtype=np.bool_)
    labeled[2:9] = True
    labeled[12:15] = True
    labeled[20:30] = True
    tables = {A: _table(A, range(30))}

    columns, by_class, _ = _collect(tables, _classes_where(labeled), tmp_path)
    _, by_output, _ = _collect(tables, _outputs_where(labeled), tmp_path)

    assert columns == FEATURES
    assert [len(run.y) for run in by_class] == [7, 3, 10]
    assert [len(run.y) for run in by_output] == [7, 3, 10]
    for a, b in zip(by_class, by_output):
        assert a.entry == b.entry == A
        np.testing.assert_array_equal(a.x, b.x)
    assert by_class[0].y.shape == (7,)
    assert by_class[0].y.dtype == np.intp
    assert by_output[0].y.shape == (7, 2)
    assert by_output[0].y.dtype == np.int8
    np.testing.assert_array_equal(by_output[0].x[:, 0], np.arange(2, 9))


def test_a_frame_with_one_output_scored_is_labeled(tmp_path: Path) -> None:
    def targets_of(_: LabelInput, rows: pd.DataFrame) -> npt.NDArray[np.int8]:
        frames = rows["frame"].to_numpy()
        targets = np.full((len(frames), 2), -1, dtype=np.int8)
        targets[frames < 5, 0] = 1
        targets[frames >= 5, 1] = 0
        return targets

    _, runs, _ = _collect({A: _table(A, range(10))}, targets_of, tmp_path)

    assert [len(run.y) for run in runs] == [10]


def test_a_frame_scored_on_no_output_ends_a_run(tmp_path: Path) -> None:
    scored = np.ones(12, dtype=np.bool_)
    scored[6] = False

    _, runs, _ = _collect({A: _table(A, range(12))}, _outputs_where(scored), tmp_path)

    assert [len(run.y) for run in runs] == [6, 5]


def test_a_run_shorter_than_min_run_is_dropped_and_counted(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    labeled = np.zeros(30, dtype=np.bool_)
    labeled[0:2] = True
    labeled[5:12] = True
    labeled[15:16] = True
    labeled[20:25] = True
    tables = {A: _table(A, range(30))}

    with caplog.at_level(logging.WARNING):
        _, runs, _ = _collect(tables, _classes_where(labeled), tmp_path, min_run=5)

    assert [len(run.y) for run in runs] == [7, 5]
    assert "[series-test] 0 train entries have no label file and 2 runs" in caplog.text
    assert "shorter than min_run 5" in caplog.text


def test_the_labeled_frames_of_the_dropped_runs_are_counted(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    labeled = np.zeros(30, dtype=np.bool_)
    labeled[0:2] = True
    labeled[5:12] = True
    labeled[15:16] = True
    labeled[20:25] = True

    with caplog.at_level(logging.WARNING):
        _collect(
            {A: _table(A, range(30))}, _classes_where(labeled), tmp_path, min_run=5
        )

    assert "2 runs are shorter than min_run 5" in caplog.text
    assert "The short runs hold 3 labeled frames" in caplog.text
    assert "positive" not in caplog.text
    assert len(caplog.records) == 1


def test_the_positive_frames_of_each_output_that_the_cut_drops_are_counted(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    scored = np.zeros(30, dtype=np.bool_)
    scored[[0, 1, 5, 6, 7, 8, 9, 10, 11, 20, 21, 22, 23, 24]] = True
    frames = np.arange(30)
    positive = {0: frames % 2 == 0, 1: frames >= 20}

    def targets_of(_: LabelInput, rows: pd.DataFrame) -> npt.NDArray[np.int8]:
        at = rows["frame"].to_numpy()
        targets = np.full((len(at), 2), -1, dtype=np.int8)
        for output, flags in positive.items():
            targets[scored[at], output] = flags[at][scored[at]]
        return targets

    with caplog.at_level(logging.WARNING):
        _, runs, _ = _collect(
            {A: _table(A, range(30))},
            targets_of,
            tmp_path,
            min_run=6,
            output_names=["intromit", "mount"],
        )

    assert [len(run.y) for run in runs] == [7]
    assert (
        "2 runs are shorter than min_run 6. None of them train. "
        "The short runs hold 7 labeled frames. "
        "Positive frames per output: intromit 4, mount 5" in caplog.text
    )
    assert len(caplog.records) == 1


def test_unnamed_outputs_are_counted_by_position(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    scored = np.zeros(12, dtype=np.bool_)
    scored[[0, 1, 5, 6, 7, 8, 9]] = True
    positive = {0: np.ones(12, dtype=np.bool_), 1: np.zeros(12, dtype=np.bool_)}

    def targets_of(_: LabelInput, rows: pd.DataFrame) -> npt.NDArray[np.int8]:
        at = rows["frame"].to_numpy()
        targets = np.full((len(at), 2), -1, dtype=np.int8)
        for output, flags in positive.items():
            targets[scored[at], output] = flags[at][scored[at]]
        return targets

    with caplog.at_level(logging.WARNING):
        _collect({A: _table(A, range(12))}, targets_of, tmp_path, min_run=3)

    assert "Positive frames per output: output 0 2, output 1 0" in caplog.text


def test_an_entry_without_a_label_file_is_counted_and_a_test_entry_skipped(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    labeled = np.ones(10, dtype=np.bool_)
    tables = {A: _table(A, range(10)), B: _table(B, range(10)), C: _table(C, range(10))}

    with caplog.at_level(logging.WARNING):
        _, runs, _ = _collect(
            tables, _classes_where(labeled), tmp_path, train=[A, B], labeled=[A]
        )

    assert {run.entry for run in runs} == {A}
    assert "1 train entries have no label file" in caplog.text


def test_the_labeled_range_is_kept_by_block_only(tmp_path: Path) -> None:
    labeled = np.zeros(30, dtype=np.bool_)
    labeled[3:10] = True
    labeled[14:18] = True
    tables = {A: _table(A, range(30))}

    _, whole, none = _collect(tables, _classes_where(labeled), tmp_path)
    _, blocked, ranges = _collect(
        tables, _classes_where(labeled), tmp_path, by_block=True
    )

    assert none == {}
    assert [run.first_frame for run in whole] == [None, None]
    assert ranges == {A: (3, 18)}
    assert [run.first_frame for run in blocked] == [3, 14]


def test_the_named_columns_are_read_in_their_order(tmp_path: Path) -> None:
    labeled = np.ones(6, dtype=np.bool_)

    columns, runs, _ = _collect(
        {A: _table(A, range(6))},
        _classes_where(labeled),
        tmp_path,
        columns=["f1", "f0"],
    )

    assert columns == ["f1", "f0"]
    np.testing.assert_array_equal(runs[0].x[:, 1], np.arange(6))


def test_the_preflight_of_named_columns_runs_before_the_stream_is_read(
    tmp_path: Path,
) -> None:
    events: list[str] = []
    tables = {A: _table(A, range(6))}

    def read() -> Iterator[tuple[str, pd.DataFrame]]:
        events.append("read")
        yield from (("train/a", tables[A]),)

    _collect(
        tables,
        _classes_where(np.ones(6, dtype=np.bool_)),
        tmp_path,
        columns=["f0", "f1"],
        preflight=lambda n_columns: events.append(f"preflight {n_columns}"),
        inputs=InputStream(read, n_entries=1),
    )

    assert events == ["preflight 2", "read"]


def test_the_preflight_of_unnamed_columns_runs_once_the_first_entry_names_them(
    tmp_path: Path,
) -> None:
    calls: list[int] = []
    tables = {A: _table(A, range(6)), B: _table(B, range(6))}

    _collect(
        tables,
        _classes_where(np.ones(6, dtype=np.bool_)),
        tmp_path,
        preflight=calls.append,
    )

    assert calls == [2]


def test_a_train_entry_missing_from_the_stream_is_refused(tmp_path: Path) -> None:
    labeled = np.ones(10, dtype=np.bool_)

    with pytest.raises(
        ValueError, match=r"\[series-test\] 1 train entries .* have labels.*train/b"
    ):
        _ = _collect(
            {A: _table(A, range(10))},
            _classes_where(labeled),
            tmp_path,
            train=[A, B],
        )


def test_no_run_long_enough_is_refused(tmp_path: Path) -> None:
    labeled = np.zeros(10, dtype=np.bool_)
    labeled[2:4] = True

    with pytest.raises(RuntimeError, match=r"no run of 3 or more consecutive labeled"):
        _ = _collect({A: _table(A, range(10))}, _classes_where(labeled), tmp_path)


# --- predict_series ----------------------------------------------------------------


def _probability_of_first_column(
    stretches: list[tuple[int, int]],
) -> Callable[[int, npt.NDArray[np.float32]], npt.NDArray[np.float64]]:
    def predict(index: int, frames: npt.NDArray[np.float32]) -> npt.NDArray[np.float64]:
        stretches.append((index, len(frames)))
        first = frames[:, 0].astype(np.float64)
        return np.column_stack([first, first + 100.0])

    return predict


def test_a_frame_gap_makes_two_stretches() -> None:
    df = _table(A, [0, 1, 2, 3, 6, 7, 8, 9])
    features = df[["f0"]].to_numpy(dtype=np.float32)
    stretches: list[tuple[int, int]] = []

    probabilities = predict_series(
        df,
        np.zeros(len(df), dtype=np.intp),
        2,
        lambda _: features,
        _probability_of_first_column(stretches),
    )

    assert stretches == [(0, 4), (0, 4)]
    np.testing.assert_array_equal(probabilities[:, 0], features[:, 0])
    np.testing.assert_array_equal(probabilities[:, 1], features[:, 0] + 100.0)


def test_an_unchosen_row_stays_nan() -> None:
    df = _table(A, range(6))
    features = df[["f0"]].to_numpy(dtype=np.float32)
    choice = np.array([0, 0, 0, -1, -1, 0], dtype=np.intp)

    probabilities = predict_series(
        df,
        choice,
        2,
        lambda _: features,
        _probability_of_first_column([]),
    )

    assert np.isnan(probabilities[[3, 4]]).all()
    assert not np.isnan(probabilities[[0, 1, 2, 5]]).any()


def test_each_row_is_predicted_from_the_frames_of_its_own_model() -> None:
    df = _table(A, range(8))
    raw = df[["f0"]].to_numpy(dtype=np.float32)
    means = {0: 0.0, 1: 100.0}
    choice = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.intp)
    asked: list[int] = []

    def frames_of(index: int) -> npt.NDArray[np.float32]:
        asked.append(index)
        return raw - np.float32(means[index])

    probabilities = predict_series(
        df, choice, 2, frames_of, _probability_of_first_column([])
    )

    assert asked == [0, 1]
    np.testing.assert_array_equal(probabilities[:4, 0], raw[:4, 0])
    np.testing.assert_array_equal(probabilities[4:, 0], raw[4:, 0] - 100.0)


# --- Train entries of a templates run ----------------------------------------------


class _Roots:
    """A dataset's roots: every root is one directory."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def get_root(self, key: str, /) -> Path:
        return self._directory


def _params(**named: tuple[str, str]) -> RunParams:
    return RunParams.model_validate(
        {
            "_params": {
                field: {"feature": storage, "run_id": run}
                for field, (storage, run) in named.items()
            }
        }
    )


def test_reference_in_names_the_run_a_field_holds() -> None:
    params = _params(templates=(TEMPLATES_STORAGE, "t-1"))

    assert reference_in(params, "templates") == (TEMPLATES_STORAGE, "t-1")
    assert reference_in(params, "init_from") is None


def test_a_run_without_a_templates_reference_says_why_it_has_no_entries(
    tmp_path: Path,
) -> None:
    found = templates_train_entries(_Roots(tmp_path), _params())

    assert found == "its params.json names no templates run"


def test_a_templates_run_without_provenance_says_why_it_has_no_entries(
    tmp_path: Path,
) -> None:
    found = templates_train_entries(
        _Roots(tmp_path), _params(templates=(TEMPLATES_STORAGE, "t-gone"))
    )

    assert found == (
        f"its templates run {TEMPLATES_STORAGE}/t-gone has no "
        "template_provenance.parquet"
    )


def test_the_train_entries_of_a_templates_run_are_those_its_provenance_lists(
    tmp_path: Path,
) -> None:
    root = tmp_path / TEMPLATES_STORAGE / "t-1"
    root.mkdir(parents=True)
    pd.DataFrame(
        {
            "group": ["train", "train", "test"],
            "sequence": ["a", "b", "c"],
            "split": ["train", "train", "test"],
            "count": 1,
            "proportion": 1.0,
        }
    ).to_parquet(root / "template_provenance.parquet")

    found = templates_train_entries(
        _Roots(tmp_path),
        _params(templates=(TEMPLATES_STORAGE, "t-1")),
    )

    assert found == [A, B]


def test_the_labeled_rows_of_a_templates_run_are_those_of_its_train_entries(
    tmp_path: Path,
) -> None:
    root = tmp_path / TEMPLATES_STORAGE / "t-1"
    root.mkdir(parents=True)
    provenance = pd.DataFrame(
        {
            "group": ["train", "train", "test", "train"],
            "sequence": ["a", "b", "c", "d"],
            "split": ["train", "train", "test", "train"],
            "count": 1,
            "proportion": 1.0,
            "labeled_rows": pd.array([30, 0, 99, 5], dtype="Int64"),
        }
    )
    provenance.to_parquet(root / "template_provenance.parquet")

    found = train_entries_and_labeled_rows_of_templates(root / "templates.parquet")

    assert found == (
        [A, B, ("train", "d")],
        {A: 30, ("train", "d"): 5},
    )


def test_a_provenance_that_does_not_count_the_labeled_rows_gives_their_entries_alone(
    tmp_path: Path,
) -> None:
    root = tmp_path / TEMPLATES_STORAGE / "t-1"
    root.mkdir(parents=True)
    pd.DataFrame(
        {
            "group": ["train"],
            "sequence": ["a"],
            "split": ["train"],
            "count": 1,
            "proportion": 1.0,
            "labeled_start": pd.array([0], dtype="Int64"),
            "labeled_stop": pd.array([100], dtype="Int64"),
        }
    ).to_parquet(root / "template_provenance.parquet")

    assert train_entries_and_labeled_rows_of_templates(root / "templates.parquet") == (
        [A],
        None,
    )
    assert labeled_rows_preflight("series-test", None, target_row_bytes=8) is None


def test_the_preflight_counts_the_labeled_rows_of_every_series(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mosaic.behavior.feature_library.sequence_training import planned_fit_bytes

    rows = {A: 4_000, B: 1_000}
    planned = planned_fit_bytes(5_000, 3, target_row_bytes=8)
    offered = [int(planned / 0.8 * 0.99)]
    monkeypatch.setattr(
        "mosaic.behavior.feature_library.helpers.usable_memory_bytes",
        lambda: (2**40, offered[0]),
    )
    check = labeled_rows_preflight("series-test", rows, target_row_bytes=8)
    assert check is not None

    with pytest.raises(MemoryError, match=r"5,000 labeled rows"):
        check(3)

    offered[0] = int(planned / 0.8 * 1.01)
    check(3)


# --- rebuild_network ---------------------------------------------------------------


def test_a_rebuilt_network_predicts_as_the_fitted_one_in_evaluation_mode() -> None:
    torch = pytest.importorskip("torch")
    from mosaic.behavior.feature_library.sequence_heads import (
        GruConfig,
        assemble_network,
    )
    from mosaic.behavior.feature_library.sequence_training import network_state

    config = GruConfig(hidden=8, layers=1)
    _ = torch.manual_seed(0)
    fitted = assemble_network(
        "gru",
        config,
        input_dropout=0.5,
        n_features=3,
        n_classes=2,
        activation="sigmoid",
        n_categories=2,
        category_embedding=4,
    )
    frames = torch.randn(1, 12, 3)
    category = torch.tensor([1])
    _ = fitted.eval()
    expected = fitted(frames, category)

    rebuilt = rebuild_network(
        "gru",
        config,
        input_dropout=0.5,
        n_features=3,
        n_outputs=2,
        weights=network_state(fitted),
        device="cpu",
        activation="sigmoid",
        n_categories=2,
        category_embedding=4,
    )

    assert not rebuilt.training
    assert torch.equal(rebuilt(frames, category), expected)
