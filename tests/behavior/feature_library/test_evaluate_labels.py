"""``evaluate-labels``: a run's predictions scored against ground-truth labels.

Each row is labeled by its own frame and direction, so the intruder-focal row of
a resident-labeled pair is unlabeled and dropped. The report covers every entry
scored, the output holds one row per entry, and in clusters mode a label map
fitted on other entries maps clusters to classes before they are scored.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

# sklearn.metrics ships untyped signatures, so strict basedpyright reports each
# name imported from it. The suppressions except no PRINCIPLES.md entry, only that
# type-check mode.
from sklearn.metrics import (  # pyright: ignore[reportUnknownVariableType]
    average_precision_score,  # pyright: ignore[reportUnknownVariableType]
    cohen_kappa_score,  # pyright: ignore[reportUnknownVariableType]
)

from mosaic.behavior.feature_library import evaluate_labels as module
from mosaic.behavior.feature_library.evaluate_labels import (
    CLUSTER_CONFUSION_FILE,
    CONFUSION_FILE,
    METRICS_FILE,
    EvaluateLabels,
    read_report,
)
from mosaic.core.evaluation import (
    EvaluationReport,
    SequenceBootstrap,
    bootstrap_average_precision,
    bootstrap_sequences,
    cluster_label_scores,
    pool_entry_counts,
    pool_reports,
)
from mosaic.core.helpers import make_entry_key
from mosaic.core.pipeline._utils import ResolvedScope
from mosaic.core.pipeline.run_tables import declared_run_tables
from mosaic.core.pipeline.types import DependencyLookup, InputStream, Result
from mosaic.core.revision_labels import LabelInput
from mosaic.core.scope import Scope
from tests.helpers import (
    load_results_after_each_failed_write,
    write_lineage_run,
    write_multi_label_labels,
    write_sparse_labels,
)

if TYPE_CHECKING:
    from mosaic.core.pipeline.graph import Recipe

FRAMES = 10


def _rows(group: str, sequence: str, predicted: list[int]) -> pd.DataFrame:
    """Pair rows of individuals 0 and 1 at every frame, focal on each in turn."""
    frames = np.repeat(np.arange(FRAMES), 2)
    return pd.DataFrame(
        {
            "group": group,
            "sequence": sequence,
            "frame": frames,
            "id1": np.tile([0, 1], FRAMES),
            "id2": np.tile([1, 0], FRAMES),
            "perspective": np.tile([0, 1], FRAMES),
            "predicted_label": np.repeat(predicted, 2),
        }
    )


def _labels(path: Path, first: int = 0, second: int = 1) -> Path:
    """Resident-to-intruder events: class *first* on frames 0-4, *second* on 5-9."""
    events = [(frame, 0, 1, first if frame < 5 else second) for frame in range(FRAMES)]
    return write_sparse_labels(path, events)


def _feature(params: dict[str, object] | None = None) -> EvaluateLabels:
    return EvaluateLabels(
        EvaluateLabels.Inputs((Result(feature="xgboost"),)), params or {}
    )


def _run(
    feature: EvaluateLabels,
    entries: dict[tuple[str, str], pd.DataFrame],
    lookup: Mapping[tuple[str, str], LabelInput],
    run_root: Path,
    artifacts: dict[str, Path] | None = None,
) -> list[pd.DataFrame]:
    """Fit over *entries*, save, and apply each, as ``run_feature`` does."""
    loaded = feature.load_state(run_root, artifacts or {}, {"labels": dict(lookup)})
    assert not loaded
    items = [(make_entry_key(*key), frame) for key, frame in entries.items()]
    feature.fit(InputStream(lambda: iter(items), n_entries=len(items)))
    feature.save_state(run_root)
    return [feature.apply(frame) for frame in entries.values()]


GOOD = [0, 0, 0, 0, 0, 1, 1, 1, 0, 0]
"""Right on frames 0-7, wrong on 8 and 9."""


def test_writes_metrics_and_confusion_through_the_writers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    written: list[str] = []
    real_parquet = module.write_parquet_atomic
    real_atomic = module.atomic_write

    def parquet(frame: pd.DataFrame, path: Path) -> object:
        written.append(path.name)
        return real_parquet(frame, path)

    def atomic(path: Path, fill: Callable[[Path], object]) -> None:
        written.append(path.name)
        real_atomic(path, fill)

    monkeypatch.setattr(module, "write_parquet_atomic", parquet)
    monkeypatch.setattr(module, "atomic_write", atomic)
    lookup: DependencyLookup = {("g", "s"): _labels(tmp_path / "labels.npz")}

    _ = _run(
        _feature({"perspective": 0}),
        {("g", "s"): _rows("g", "s", GOOD)},
        lookup,
        tmp_path / "run",
    )

    assert sorted(written) == [CONFUSION_FILE, METRICS_FILE]
    report = EvaluationReport.model_validate(
        json.loads((tmp_path / "run" / METRICS_FILE).read_text())
    )
    assert (report.n_scored, report.n_unlabeled) == (10, 0)
    assert report.accuracy == pytest.approx(0.8)
    assert [score.name for score in report.per_class] == ["attack", "investigation"]
    confusion = pd.read_parquet(tmp_path / "run" / CONFUSION_FILE)
    assert confusion.to_dict("list") == {
        "label": [0, 1],
        "predicted_0": [5, 2],
        "predicted_1": [0, 3],
    }


def test_it_declares_its_confusion_table_and_a_run_root_holds_each_declared_table(
    tmp_path: Path,
) -> None:
    assert declared_run_tables(EvaluateLabels) == (CONFUSION_FILE,)
    lookup: DependencyLookup = {("g", "s"): _labels(tmp_path / "labels.npz")}

    _ = _run(
        _feature({"perspective": 0}),
        {("g", "s"): _rows("g", "s", GOOD)},
        lookup,
        tmp_path / "run",
    )

    for table in declared_run_tables(EvaluateLabels):
        assert (tmp_path / "run" / table).is_file()
    assert CLUSTER_CONFUSION_FILE not in declared_run_tables(EvaluateLabels)


def test_the_metrics_are_published_last(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lookup: DependencyLookup = {("g", "s"): _labels(tmp_path / "labels.npz")}
    lookups: dict[str, DependencyLookup] = {"labels": lookup}
    feature = _feature({"perspective": 0})
    assert not feature.load_state(tmp_path / "fit", {}, lookups)
    frame = _rows("g", "s", GOOD)
    feature.fit(InputStream(lambda: iter([("g__s", frame)]), n_entries=1))

    published, loaded = load_results_after_each_failed_write(
        monkeypatch,
        tmp_path / "saves",
        feature.save_state,
        lambda root: _feature({"perspective": 0}).load_state(root, {}, lookups),
    )

    assert published == [CONFUSION_FILE, METRICS_FILE]
    assert loaded == dict.fromkeys(published, False)


def test_the_other_direction_is_unlabeled_and_dropped(tmp_path: Path) -> None:
    lookup: DependencyLookup = {("g", "s"): _labels(tmp_path / "labels.npz")}

    _ = _run(
        _feature({"perspective": "pooled"}),
        {("g", "s"): _rows("g", "s", GOOD)},
        lookup,
        tmp_path / "run",
    )

    report = EvaluationReport.model_validate_json(
        (tmp_path / "run" / METRICS_FILE).read_text()
    )
    assert (report.n_scored, report.n_unlabeled) == (10, 10)


def test_apply_returns_one_row_per_entry(tmp_path: Path) -> None:
    entries = {
        ("g", "a"): _rows("g", "a", GOOD),
        ("g", "b"): _rows("g", "b", [0] * 5 + [1] * 5),
        ("g", "c"): _rows("g", "c", GOOD),
    }
    lookup: DependencyLookup = {
        ("g", "a"): _labels(tmp_path / "a.npz"),
        ("g", "b"): _labels(tmp_path / "b.npz"),
    }

    outputs = _run(_feature({"perspective": 0}), entries, lookup, tmp_path / "run")

    rows = pd.concat(outputs, ignore_index=True)
    assert rows["sequence"].tolist() == ["a", "b", "c"]
    assert rows["n_scored"].tolist() == [10, 10, 0]
    assert rows["accuracy"].tolist()[:2] == pytest.approx([0.8, 1.0])
    assert np.isnan(rows["accuracy"].tolist()[2])
    report = EvaluationReport.model_validate_json(
        (tmp_path / "run" / METRICS_FILE).read_text()
    )
    assert (report.n_entries, report.n_scored) == (2, 20)


def test_an_entry_without_labels_fails_under_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="has no label file"):
        _ = _run(
            _feature({"perspective": 0, "missing_label": "error"}),
            {("g", "s"): _rows("g", "s", GOOD)},
            {},
            tmp_path / "run",
        )


def test_labels_come_from_the_dependency_lookup(tmp_path: Path) -> None:
    """The run scores against whichever file its lookup names, a labels variant."""
    entries = {("g", "s"): _rows("g", "s", [0] * 5 + [1] * 5)}
    agreeing = {("g", "s"): _labels(tmp_path / "agree.npz")}
    swapped = {("g", "s"): _labels(tmp_path / "swap.npz", first=1, second=0)}

    agree = _run(_feature({"perspective": 0}), entries, agreeing, tmp_path / "a")
    swap = _run(_feature({"perspective": 0}), entries, swapped, tmp_path / "b")

    assert agree[0]["accuracy"].tolist() == [1.0]
    assert swap[0]["accuracy"].tolist() == [0.0]


def test_label_map_maps_clusters_before_scoring(tmp_path: Path) -> None:
    """Clusters 7 and 9 stand for classes 0 and 1 by a map fitted elsewhere."""
    rows = _rows("g", "s", [7] * 5 + [9] * 5).rename(
        columns={"predicted_label": "cluster"}
    )
    label_map = tmp_path / "label_map.parquet"
    pd.DataFrame({"cluster": [7, 9], "label": [0, 1], "n_rows": [5, 5]}).to_parquet(
        label_map
    )
    params: dict[str, object] = {
        "mode": "clusters",
        "prediction_column": "cluster",
        "perspective": 0,
        "label_map": {"feature": "fit-label-map"},
    }
    lookup: DependencyLookup = {("g", "s"): _labels(tmp_path / "labels.npz")}

    _ = _run(
        _feature(params),
        {("g", "s"): rows},
        lookup,
        tmp_path / "run",
        artifacts={"label_map": label_map},
    )

    report = EvaluationReport.model_validate_json(
        (tmp_path / "run" / METRICS_FILE).read_text()
    )
    assert report.accuracy == 1.0
    assert report.label_map == {7: 0, 9: 1}
    assert report.clusters["purity"] == 1.0


def test_without_a_label_map_clusters_score_their_purity(tmp_path: Path) -> None:
    rows = _rows("g", "s", [3] * 4 + [4] * 6).rename(
        columns={"predicted_label": "cluster"}
    )
    lookup: DependencyLookup = {("g", "s"): _labels(tmp_path / "labels.npz")}

    _ = _run(
        _feature(
            {"mode": "clusters", "prediction_column": "cluster", "perspective": 0}
        ),
        {("g", "s"): rows},
        lookup,
        tmp_path / "run",
    )

    report = EvaluationReport.model_validate_json(
        (tmp_path / "run" / METRICS_FILE).read_text()
    )
    assert report.accuracy == pytest.approx(report.clusters["purity"])
    assert report.accuracy == pytest.approx(0.9)
    assert report.label_map == {3: 0, 4: 1}


def test_scored_entries_enter_the_run_id(tmp_path: Path) -> None:
    """Scoring the test entries and scoring the training entries are two runs."""
    from mosaic.core.pipeline.graph import Recipe, plan_pipeline
    from tests.helpers import calms21_dataset

    ds = calms21_dataset(
        tmp_path / "ds",
        {"train": {"a": {"s1": 20, "s2": 20}}, "test": {"a": {"s3": 20}}},
        seed=1,
    )
    _ = ds.convert_all_tracks()
    recipe = Recipe.model_validate(
        {
            "schema_version": 1,
            "name": "score",
            "steps": [
                {
                    "id": "speed",
                    "type": "feature",
                    "feature": "speed-angvel",
                    "inputs": ["tracks"],
                },
                {
                    "id": "score",
                    "type": "feature",
                    "feature": "evaluate-labels",
                    "inputs": [{"step": "speed"}],
                    "params": {"prediction_column": "speed"},
                },
            ],
        }
    )

    def scored(group: str) -> str | None:
        plan = plan_pipeline(ds, recipe, step_scopes={"score": Scope(groups=[group])})
        return plan.step("score").run_id

    assert scored("test") != scored("train")


# --- where the label map came from ----------------------------------------------


def _cluster_params(**extra: object) -> dict[str, object]:
    return {
        "mode": "clusters",
        "prediction_column": "cluster",
        "perspective": 0,
        **extra,
    }


def _report_of(run_root: Path) -> EvaluationReport:
    return EvaluationReport.model_validate_json((run_root / METRICS_FILE).read_text())


def test_the_version_names_the_report_that_says_where_its_map_came_from() -> None:
    assert EvaluateLabels.version == "0.3"


def test_a_report_says_where_its_label_map_came_from(tmp_path: Path) -> None:
    """Purity is the map fitted on the rows scored; a held-out map is a referenced one."""
    rows = _rows("g", "s", [7] * 5 + [9] * 5).rename(
        columns={"predicted_label": "cluster"}
    )
    lookup: DependencyLookup = {("g", "s"): _labels(tmp_path / "labels.npz")}
    label_map = tmp_path / "label_map.parquet"
    pd.DataFrame({"cluster": [7, 9], "label": [0, 1], "n_rows": [5, 5]}).to_parquet(
        label_map
    )

    _ = _run(
        _feature(_cluster_params(label_map={"feature": "fit-label-map"})),
        {("g", "s"): rows},
        lookup,
        tmp_path / "held-out",
        artifacts={"label_map": label_map},
    )
    _ = _run(_feature(_cluster_params()), {("g", "s"): rows}, lookup, tmp_path / "own")
    _ = _run(
        _feature({"perspective": 0}),
        {("g", "s"): _rows("g", "s", GOOD)},
        lookup,
        tmp_path / "classifier",
    )

    assert _report_of(tmp_path / "held-out").label_map_source == "fit-label-map"
    assert _report_of(tmp_path / "own").label_map_source == "scored_rows"
    classifier = _report_of(tmp_path / "classifier")
    assert classifier.label_map_source == ""
    assert classifier.label_map == {}


def test_a_report_saved_before_label_map_source_loads_with_it_unset(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "run"
    lookup: DependencyLookup = {("g", "s"): _labels(tmp_path / "labels.npz")}
    _ = _run(
        _feature({"perspective": 0}),
        {("g", "s"): _rows("g", "s", GOOD)},
        lookup,
        run_root,
    )
    saved = json.loads((run_root / METRICS_FILE).read_text())
    del saved["label_map_source"]
    (run_root / METRICS_FILE).write_text(json.dumps(saved))

    loaded = read_report(run_root)
    reloaded = _feature({"perspective": 0}).load_state(run_root, {}, {"labels": lookup})

    assert loaded is not None
    assert loaded.label_map_source == ""
    assert reloaded


# --- the clustering, beside its purity ----------------------------------------------


def test_a_cluster_report_carries_the_agreement_scores_and_the_contingency(
    tmp_path: Path,
) -> None:
    """Cluster 3 is class 0 alone; cluster 4 holds one row of class 0 and five of class 1."""
    rows = _rows("g", "s", [3] * 4 + [4] * 6).rename(
        columns={"predicted_label": "cluster"}
    )
    lookup: DependencyLookup = {("g", "s"): _labels(tmp_path / "labels.npz")}

    _ = _run(_feature(_cluster_params()), {("g", "s"): rows}, lookup, tmp_path / "run")

    report = _report_of(tmp_path / "run")
    expected = cluster_label_scores(
        np.array([0] * 5 + [1] * 5), np.array([3] * 4 + [4] * 6)
    )
    for key in ("homogeneity", "completeness", "v_measure"):
        assert report.clusters[key] == pytest.approx(float(str(expected[key])))
    assert 0.0 < report.clusters["v_measure"] < 1.0
    contingency = pd.read_parquet(tmp_path / "run" / CLUSTER_CONFUSION_FILE)
    assert contingency.to_dict("list") == {
        "cluster": [3, 4],
        "class_0": [4, 1],
        "class_1": [0, 5],
    }


def test_the_contingency_is_written_through_the_parquet_writer_in_clusters_mode_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    written: list[str] = []
    real_parquet = module.write_parquet_atomic

    def parquet(frame: pd.DataFrame, path: Path) -> object:
        written.append(path.name)
        return real_parquet(frame, path)

    monkeypatch.setattr(module, "write_parquet_atomic", parquet)
    lookup: DependencyLookup = {("g", "s"): _labels(tmp_path / "labels.npz")}
    clusters = _rows("g", "s", [3] * 4 + [4] * 6).rename(
        columns={"predicted_label": "cluster"}
    )

    _ = _run(
        _feature(_cluster_params()), {("g", "s"): clusters}, lookup, tmp_path / "c"
    )
    assert sorted(written) == [CLUSTER_CONFUSION_FILE, CONFUSION_FILE]

    written.clear()
    _ = _run(
        _feature({"perspective": 0}),
        {("g", "s"): _rows("g", "s", GOOD)},
        lookup,
        tmp_path / "k",
    )
    assert written == [CONFUSION_FILE]
    assert not (tmp_path / "k" / CLUSTER_CONFUSION_FILE).exists()
    assert _report_of(tmp_path / "k").clusters == {}


# --- each entry's counts ----------------------------------------------------------


def test_each_entry_row_carries_its_true_and_false_counts_per_class(
    tmp_path: Path,
) -> None:
    entries = {
        ("g", "a"): _rows("g", "a", GOOD),
        ("g", "b"): _rows("g", "b", [0] * 5 + [1] * 5),
        ("g", "c"): _rows("g", "c", GOOD),
    }
    lookup: DependencyLookup = {
        ("g", "a"): _labels(tmp_path / "a.npz"),
        ("g", "b"): _labels(tmp_path / "b.npz"),
    }

    outputs = _run(_feature({"perspective": 0}), entries, lookup, tmp_path / "run")

    rows = pd.concat(outputs, ignore_index=True)
    counts = ["tp_0", "fp_0", "fn_0", "tp_1", "fp_1", "fn_1"]
    assert rows[counts].values.tolist() == [
        [5, 2, 0, 3, 0, 2],
        [5, 0, 0, 5, 0, 0],
        [0, 0, 0, 0, 0, 0],
    ]
    assert all(rows[column].dtype == np.int64 for column in counts)


def test_the_counts_of_every_entry_pool_to_the_score_of_the_report_exactly(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(2)
    entries = {
        ("g", name): _rows("g", name, rng.integers(0, 3, size=FRAMES).tolist())
        for name in "abcd"
    }
    lookup: DependencyLookup = {
        ("g", name): _labels(tmp_path / f"{name}.npz", first=int(i % 2), second=2)
        for i, name in enumerate("abcd")
    }

    outputs = _run(_feature({"perspective": 0}), entries, lookup, tmp_path / "run")

    report = _report_of(tmp_path / "run")
    pooled = pool_entry_counts(pd.concat(outputs, ignore_index=True))
    assert pooled["macro_f1"] == report.macro_f1
    assert pooled["accuracy"] == report.accuracy
    assert pooled["per_class"] == [
        row.model_dump(exclude={"name", "average_precision"})
        for row in report.per_class
    ]


def test_a_cluster_the_map_does_not_name_counts_as_missed_rows(tmp_path: Path) -> None:
    """Cluster 9 stands for class 1 but is outside the map, so those rows are false negatives."""
    rows = _rows("g", "s", [7] * 5 + [9] * 5).rename(
        columns={"predicted_label": "cluster"}
    )
    label_map = tmp_path / "label_map.parquet"
    pd.DataFrame({"cluster": [7], "label": [0], "n_rows": [5]}).to_parquet(label_map)
    lookup: DependencyLookup = {("g", "s"): _labels(tmp_path / "labels.npz")}

    outputs = _run(
        _feature(_cluster_params(label_map={"feature": "fit-label-map"})),
        {("g", "s"): rows},
        lookup,
        tmp_path / "run",
        artifacts={"label_map": label_map},
    )

    row = outputs[0].iloc[0]
    assert [int(row[c]) for c in ("tp_0", "fp_0", "fn_0", "tp_1", "fp_1", "fn_1")] == [
        5,
        0,
        0,
        0,
        0,
        5,
    ]
    report = _report_of(tmp_path / "run")
    pooled = pool_entry_counts(outputs[0])
    assert pooled["macro_f1"] == report.macro_f1 == 0.5


def test_runs_over_disjoint_entries_pool_to_the_run_over_all_of_them(
    tmp_path: Path,
) -> None:
    """Per-fold runs, which the entry-coverage rule keeps apart, pool by their reports."""
    rng = np.random.default_rng(5)
    entries = {
        ("g", name): _rows("g", name, rng.integers(0, 2, size=FRAMES).tolist())
        for name in "abcde"
    }
    lookup: DependencyLookup = {
        ("g", name): _labels(tmp_path / f"{name}.npz", first=0, second=1)
        for name in "abcde"
    }
    names = [("g", "a"), ("g", "b")], [("g", "c"), ("g", "d"), ("g", "e")]

    for index, fold in enumerate(names):
        _ = _run(
            _feature({"perspective": 0}),
            {key: entries[key] for key in fold},
            lookup,
            tmp_path / f"fold{index}",
        )
    _ = _run(_feature({"perspective": 0}), entries, lookup, tmp_path / "all")

    pooled = pool_reports([_report_of(tmp_path / f"fold{i}") for i in (0, 1)])
    whole = _report_of(tmp_path / "all")
    assert pooled.macro_f1 == whole.macro_f1
    assert pooled.kappa == whole.kappa
    assert pooled.confusion == whole.confusion
    assert pooled.per_class == whole.per_class
    assert (pooled.n_entries, pooled.n_scored) == (whole.n_entries, whole.n_scored)


def test_runs_that_miss_a_cluster_of_the_map_pool_with_those_rows_as_wrong(
    tmp_path: Path,
) -> None:
    """Cluster 9 is outside the map in both folds: pooled, 10 of 20 rows are missed."""
    label_map = tmp_path / "label_map.parquet"
    pd.DataFrame({"cluster": [7], "label": [0], "n_rows": [5]}).to_parquet(label_map)
    entries = {
        ("g", name): _rows("g", name, [7] * 5 + [9] * 5).rename(
            columns={"predicted_label": "cluster"}
        )
        for name in "ab"
    }
    lookup: DependencyLookup = {
        key: _labels(tmp_path / f"{key[1]}.npz") for key in entries
    }
    params = _cluster_params(label_map={"feature": "fit-label-map"})

    for name in "ab":
        _ = _run(
            _feature(params),
            {("g", name): entries[("g", name)]},
            lookup,
            tmp_path / f"fold-{name}",
            artifacts={"label_map": label_map},
        )
    _ = _run(
        _feature(params),
        entries,
        lookup,
        tmp_path / "all",
        artifacts={"label_map": label_map},
    )

    pooled = pool_reports([_report_of(tmp_path / f"fold-{name}") for name in "ab"])
    whole = _report_of(tmp_path / "all")
    assert pooled.accuracy == whole.accuracy == 0.5
    assert pooled.macro_f1 == whole.macro_f1
    assert pooled.kappa == whole.kappa == pytest.approx(1 / 3)
    assert pooled.confusion == whole.confusion == [[10, 0], [0, 0]]
    assert pooled.per_class == whole.per_class
    assert (pooled.n_scored, pooled.label_map_source) == (20, "fit-label-map")
    assert pooled.label_map == whole.label_map == {7: 0}


# --- Cohen's kappa -----------------------------------------------------------------


def test_a_classifier_report_carries_the_kappa_of_its_rows(tmp_path: Path) -> None:
    lookup: DependencyLookup = {("g", "s"): _labels(tmp_path / "labels.npz")}

    outputs = _run(
        _feature({"perspective": 0}),
        {("g", "s"): _rows("g", "s", GOOD)},
        lookup,
        tmp_path / "run",
    )

    expected = cohen_kappa_score([0] * 5 + [1] * 5, GOOD)
    assert _report_of(tmp_path / "run").kappa == pytest.approx(expected, abs=1e-12)
    assert "kappa" not in outputs[0].columns


def test_a_cluster_report_carries_the_kappa_of_the_mapped_rows(tmp_path: Path) -> None:
    """Cluster 9 is outside the map, so its rows are wrong whatever class they stand for."""
    rows = _rows("g", "s", [7] * 5 + [9] * 5).rename(
        columns={"predicted_label": "cluster"}
    )
    label_map = tmp_path / "label_map.parquet"
    pd.DataFrame({"cluster": [7], "label": [0], "n_rows": [5]}).to_parquet(label_map)
    lookup: DependencyLookup = {("g", "s"): _labels(tmp_path / "labels.npz")}

    _ = _run(
        _feature(_cluster_params(label_map={"feature": "fit-label-map"})),
        {("g", "s"): rows},
        lookup,
        tmp_path / "run",
        artifacts={"label_map": label_map},
    )

    mapped = [0] * 5 + [-2] * 5
    expected = cohen_kappa_score([0] * 5 + [1] * 5, mapped)
    assert _report_of(tmp_path / "run").kappa == pytest.approx(expected, abs=1e-12)


def test_a_cluster_report_without_a_map_carries_the_kappa_of_the_majority_mapped_rows(
    tmp_path: Path,
) -> None:
    rows = _rows("g", "s", [3] * 4 + [4] * 6).rename(
        columns={"predicted_label": "cluster"}
    )
    lookup: DependencyLookup = {("g", "s"): _labels(tmp_path / "labels.npz")}

    _ = _run(_feature(_cluster_params()), {("g", "s"): rows}, lookup, tmp_path / "run")

    mapped = [0] * 4 + [1] * 6
    expected = cohen_kappa_score([0] * 5 + [1] * 5, mapped)
    assert _report_of(tmp_path / "run").kappa == pytest.approx(expected, abs=1e-12)


def test_a_report_of_one_class_on_both_sides_has_no_kappa(tmp_path: Path) -> None:
    lookup: DependencyLookup = {
        ("g", "s"): _labels(tmp_path / "labels.npz", first=0, second=0)
    }

    _ = _run(
        _feature({"perspective": 0}),
        {("g", "s"): _rows("g", "s", [0] * FRAMES)},
        lookup,
        tmp_path / "run",
    )

    report = _report_of(tmp_path / "run")
    assert report.accuracy == 1.0
    assert report.kappa is None
    assert '"kappa": null' in (tmp_path / "run" / METRICS_FILE).read_text()


def test_a_run_that_scores_no_row_has_no_kappa(tmp_path: Path) -> None:
    lookup: DependencyLookup = {
        ("g", "s"): write_sparse_labels(tmp_path / "labels.npz", [])
    }

    _ = _run(
        _feature({"perspective": 0}),
        {("g", "s"): _rows("g", "s", GOOD)},
        lookup,
        tmp_path / "run",
    )

    report = _report_of(tmp_path / "run")
    assert report.n_scored == 0
    assert report.kappa is None


# --- what the map was fitted over ------------------------------------------------


def _cluster_recipe() -> Recipe:
    from mosaic.core.pipeline.graph import Recipe
    from tests.helpers import CONVERT_LABELS_STEP, CONVERT_TRACKS_STEP

    return Recipe.model_validate(
        {
            "schema_version": 1,
            "name": "held-out-map",
            "steps": [
                CONVERT_TRACKS_STEP,
                CONVERT_LABELS_STEP,
                {
                    "id": "speed",
                    "type": "feature",
                    "feature": "speed-angvel",
                    "inputs": ["tracks"],
                    "tracks": {"step": "tracks"},
                },
                {
                    "id": "templates",
                    "type": "feature",
                    "feature": "extract-templates",
                    "inputs": [{"step": "speed"}],
                    "params": {"n_templates": 40},
                },
                {
                    "id": "kmeans",
                    "type": "feature",
                    "feature": "global-kmeans",
                    "inputs": [{"step": "speed"}],
                    "params": {"templates": {"step": "templates"}, "k": 3},
                },
                {
                    "id": "map",
                    "type": "feature",
                    "feature": "fit-label-map",
                    "inputs": [{"step": "kmeans"}],
                    "params": {"labels": {"step": "labels"}},
                },
                {
                    "id": "score",
                    "type": "feature",
                    "feature": "evaluate-labels",
                    "inputs": [{"step": "kmeans"}],
                    "params": {
                        "labels": {"step": "labels"},
                        "mode": "clusters",
                        "prediction_column": "cluster",
                        "label_map": {"step": "map"},
                    },
                },
                {
                    "id": "purity",
                    "type": "feature",
                    "feature": "evaluate-labels",
                    "inputs": [{"step": "kmeans"}],
                    "params": {
                        "labels": {"step": "labels"},
                        "mode": "clusters",
                        "prediction_column": "cluster",
                    },
                },
            ],
        }
    )


def test_the_fit_scope_of_an_evaluation_names_the_map_it_applied(
    tmp_path: Path,
) -> None:
    """Scored on the test group, mapped on the training group: both are on record."""
    from mosaic.core.pipeline.fit_scope import FitScope, read_fit_scope
    from mosaic.core.pipeline.graph import plan_pipeline, run_pipeline
    from tests.helpers import calms21_dataset

    ds = calms21_dataset(
        tmp_path / "ds",
        {"train": {"a": {"s1": 200, "s2": 200}}, "test": {"a": {"s3": 200}}},
        seed=3,
        n_classes=3,
    )
    recipe = _cluster_recipe()
    scopes = {
        "templates": Scope(groups=["train"]),
        "map": Scope(groups=["train"]),
        "score": Scope(groups=["test"]),
        "purity": Scope(groups=["test"]),
    }

    _ = run_pipeline(ds, recipe, step_scopes=scopes)

    plan = plan_pipeline(ds, recipe, step_scopes=scopes)
    features = ds.get_root("features")

    def run_root(step: str) -> Path:
        planned = plan.step(step)
        return features / planned.storage_name / str(planned.run_id)

    def fitted(step: str) -> FitScope:
        record = read_fit_scope(run_root(step))
        assert record is not None
        return record

    mapped, scored, own = fitted("map"), fitted("score"), fitted("purity")
    assert mapped.entries == (("train", "s1"), ("train", "s2"))
    assert scored.entries == (("test", "s3"),)
    assert scored.source == "stream"
    assert [(ref.field, ref.feature, ref.run_id, ref.known) for ref in scored.via] == [
        ("label_map", plan.step("map").storage_name, plan.step("map").run_id, True)
    ]
    assert set(mapped.entries or ()).isdisjoint(scored.entries or ())
    assert (own.entries, own.via) == ((("test", "s3"),), ())
    assert _report_of(run_root("score")).label_map_source == "fit-label-map"
    assert _report_of(run_root("purity")).label_map_source == "scored_rows"


# --- several inputs stack --------------------------------------------------------


def _stack_recipe() -> Recipe:
    """Two speed runs, one per group, scored as a stack and as one run over both.

    ``step_size`` only adds a ``speed_step`` column, so the two upstream runs
    hold the ``speed`` that ``whole`` holds, under identities of their own.
    """
    from mosaic.core.pipeline.graph import Recipe
    from tests.helpers import CONVERT_LABELS_STEP, CONVERT_TRACKS_STEP

    def speed(step: str, **params: object) -> dict[str, object]:
        return {
            "id": step,
            "type": "feature",
            "feature": "speed-angvel",
            "inputs": ["tracks"],
            "tracks": {"step": "tracks"},
            "params": params,
        }

    def score(step: str, *sources: str) -> dict[str, object]:
        return {
            "id": step,
            "type": "feature",
            "feature": "evaluate-labels",
            "inputs": [{"step": source} for source in sources],
            "params": {"labels": {"step": "labels"}, "prediction_column": "speed"},
        }

    return Recipe.model_validate(
        {
            "schema_version": 1,
            "name": "stack",
            "steps": [
                CONVERT_TRACKS_STEP,
                CONVERT_LABELS_STEP,
                speed("train_speed", step_size=1),
                speed("test_speed", step_size=2),
                speed("whole"),
                score("stacked", "train_speed", "test_speed"),
                score("single", "whole"),
            ],
        }
    )


def _stack_dataset(base: Path):
    from tests.helpers import calms21_dataset

    return calms21_dataset(
        base,
        {
            "train": {"a": {"s1": 40, "s2": 40}},
            "test": {"a": {"s3": 40, "s4": 40}},
        },
        seed=4,
        n_classes=3,
    )


def test_several_inputs_over_disjoint_entries_score_as_one_stack(
    tmp_path: Path,
) -> None:
    """One step over a run per group reports what a run over all the entries reports."""
    from mosaic.core.pipeline.graph import plan_pipeline, run_pipeline

    ds = _stack_dataset(tmp_path / "ds")
    recipe = _stack_recipe()
    scopes = {
        "train_speed": Scope(groups=["train"]),
        "test_speed": Scope(groups=["test"]),
    }

    _ = run_pipeline(ds, recipe, step_scopes=scopes)

    plan = plan_pipeline(ds, recipe, step_scopes=scopes)
    features = ds.get_root("features")

    def run_root(step: str) -> Path:
        planned = plan.step(step)
        return features / planned.storage_name / str(planned.run_id)

    stacked, single = _report_of(run_root("stacked")), _report_of(run_root("single"))
    assert stacked.n_entries == single.n_entries == 4
    assert stacked == single
    outputs = pd.concat(
        [
            pd.read_parquet(path)
            for path in sorted(run_root("stacked").glob("*__*.parquet"))
        ]
    )
    assert sorted(zip(outputs["group"], outputs["sequence"], strict=True)) == [
        ("test", "s3"),
        ("test", "s4"),
        ("train", "s1"),
        ("train", "s2"),
    ]
    pooled = pool_entry_counts(outputs)
    assert pooled["macro_f1"] == stacked.macro_f1
    assert pooled["accuracy"] == stacked.accuracy


def test_an_entry_asked_of_two_inputs_is_refused_by_the_plan_and_the_stack_is_never_scored(
    tmp_path: Path,
) -> None:
    from mosaic.core.pipeline.graph import plan_pipeline, run_pipeline
    from mosaic.core.pipeline.graph.step_preflight import RecipeRefusedAtStep

    ds = _stack_dataset(tmp_path / "ds")
    scopes = {
        "train_speed": Scope(groups=["train", "test"]),
        "test_speed": Scope(groups=["test"]),
    }

    with pytest.raises(RecipeRefusedAtStep, match="more than one"):
        _ = run_pipeline(ds, _stack_recipe(), step_scopes=scopes)

    plan = plan_pipeline(ds, _stack_recipe(), step_scopes=scopes, refuse=False)

    [problem] = [p for p in plan.problems if p.step == "stacked"]
    assert problem.where == "inputs"
    assert "('test', 's3')" in problem.message
    assert "disjoint" in problem.message
    stacked = plan.step("stacked")
    assert not (
        ds.get_root("features") / stacked.storage_name / str(stacked.run_id)
    ).exists()


def test_a_stack_is_planned_over_the_union_of_its_inputs_and_no_more(
    tmp_path: Path,
) -> None:
    from mosaic.core.pipeline.graph import plan_pipeline

    ds = _stack_dataset(tmp_path / "ds")
    _ = ds.convert_all_tracks()
    recipe = _stack_recipe()
    union = {
        "train_speed": Scope(groups=["train"]),
        "test_speed": Scope(groups=["test"]),
    }
    short = {
        "train_speed": Scope(groups=["train"]),
        "test_speed": Scope(entries=[("test", "s3")]),
    }

    covered = plan_pipeline(ds, recipe, step_scopes=union, refuse=False)
    uncovered = plan_pipeline(ds, recipe, step_scopes=short, refuse=False)

    assert covered.problems == ()
    assert covered.step("stacked").stacked_parents == ("train_speed", "test_speed")
    assert covered.step("single").stacked_parents == ()
    problems = [p for p in uncovered.problems if p.step == "stacked"]
    assert [p.where for p in problems] == ["inputs"]
    assert "('test', 's4')" in problems[0].message


# --- remap, mask and the classes the input predicts ---


def _metrics_of(run_root: Path) -> EvaluationReport:
    return EvaluationReport.model_validate_json((run_root / METRICS_FILE).read_text())


def test_a_remapped_label_is_scored_as_its_target(tmp_path: Path) -> None:
    lookup: DependencyLookup = {
        ("g", "s"): _labels(tmp_path / "labels.npz", first=0, second=2)
    }

    _ = _run(
        _feature({"perspective": 0, "labels": {"kind": "behavior", "remap": {2: 1}}}),
        {("g", "s"): _rows("g", "s", [0] * 5 + [1] * 5)},
        lookup,
        tmp_path / "run",
    )

    report = _metrics_of(tmp_path / "run")
    assert report.accuracy == 1.0
    assert report.classes == [0, 1]


def test_a_masked_label_is_unlabeled(tmp_path: Path) -> None:
    lookup: DependencyLookup = {
        ("g", "s"): _labels(tmp_path / "labels.npz", first=0, second=2)
    }

    _ = _run(
        _feature({"perspective": 0, "labels": {"kind": "behavior", "mask": [2]}}),
        {("g", "s"): _rows("g", "s", [0] * 5 + [1] * 5)},
        lookup,
        tmp_path / "run",
    )

    report = _metrics_of(tmp_path / "run")
    assert (report.n_scored, report.n_unlabeled) == (5, 5)
    assert report.classes == [0]


def test_a_projected_file_is_scored_under_the_names_none_and_its_behavior(
    tmp_path: Path,
) -> None:
    path = write_multi_label_labels(
        tmp_path / "behaviors.npz",
        [(0, 1, 1, 0, 5)],
        [(0, 1, 1, 0, 10)],
        names=["attack", "chase"],
        group="g",
        sequence="s",
    )

    _ = _run(
        _feature(
            {
                "perspective": 0,
                "unpredicted": "skip",
                "labels": {"kind": "behavior", "behavior": "chase"},
            }
        ),
        {("g", "s"): _rows("g", "s", [1] * 5 + [0] * 5)},
        {("g", "s"): path},
        tmp_path / "run",
    )

    report = _metrics_of(tmp_path / "run")
    assert report.accuracy == 1.0
    assert [(score.label, score.name) for score in report.per_class] == [
        (0, "none"),
        (1, "chase"),
    ]


def _probabilities(frame: pd.DataFrame, classes: list[int]) -> pd.DataFrame:
    """*frame* with a ``prob_<class>`` column per class of the input."""
    return frame.assign(**{f"prob_{value}": 0.5 for value in classes})


def _score_over(
    tmp_path: Path, input_root: Path, labels: dict[str, object]
) -> EvaluationReport:
    """Score an input of classes 0 and 1, read from *input_root*, against 0 and 2."""
    lookup: DependencyLookup = {
        ("g", "s"): _labels(tmp_path / "labels.npz", first=0, second=2)
    }
    feature = _feature({"perspective": 0, "labels": {"kind": "behavior", **labels}})
    run_root = tmp_path / "run"
    lookups: dict[str, DependencyLookup] = {
        "labels": lookup,
        "_input_0": {("g", "s"): input_root / "s.parquet"},
    }
    assert not feature.load_state(run_root, {}, lookups)
    frame = _probabilities(_rows("g", "s", [0] * 5 + [1] * 5), [0, 1])
    feature.fit(InputStream(lambda: iter([("g__s", frame)]), n_entries=1))
    feature.save_state(run_root)
    return _metrics_of(run_root)


def test_a_mask_on_the_classifier_and_not_here_is_refused_by_class(
    tmp_path: Path,
) -> None:
    features = tmp_path / "features"
    classifier = write_lineage_run(
        features,
        "sequence-classifier",
        "0.1-aaaaaaaaaa",
        {"labels": {"kind": "behavior", "mask": [2]}},
    )

    with pytest.raises(ValueError, match=r"classes \[2\].*remap and mask"):
        _ = _score_over(tmp_path, classifier, {})

    report = _score_over(tmp_path / "masked", classifier, {"mask": [2]})
    assert report.classes == [0]


def test_a_mask_upstream_of_a_uniform_ensemble_is_refused(tmp_path: Path) -> None:
    features = tmp_path / "features"
    masked = {"labels": {"kind": "behavior", "mask": [2]}}
    for run_id in ("0.1-aaaaaaaaaa", "0.1-bbbbbbbbbb"):
        _ = write_lineage_run(features, "sequence-classifier", run_id, masked)
    ensemble = write_lineage_run(
        features,
        "probability-ensemble",
        "0.1-cccccccccc",
        {"weights": "uniform", "labels": None},
        upstream=[
            ("sequence-classifier", "0.1-aaaaaaaaaa"),
            ("sequence-classifier", "0.1-bbbbbbbbbb"),
        ],
    )

    with pytest.raises(ValueError, match=r"classes \[2\]"):
        _ = _score_over(tmp_path, ensemble, {})


def test_without_controls_a_class_the_input_lacks_scores_as_misses(
    tmp_path: Path,
) -> None:
    """A class the classifier never trained on for another reason is a miss.

    Its runs may all be shorter than ``min_run``, or it may occur only in the
    test groups. Without label controls the step does not refuse it.
    """
    classifier = write_lineage_run(
        tmp_path / "features",
        "sequence-classifier",
        "0.1-aaaaaaaaaa",
        {"labels": {"kind": "behavior", "remap": None, "mask": None}, "min_run": 8},
    )

    report = _score_over(tmp_path, classifier, {})

    assert report.classes == [0, 1, 2]
    two = next(score for score in report.per_class if score.label == 2)
    assert (two.support, two.predicted) == (5, 0)


# --- the sequence bootstrap ------------------------------------------------------


def _bootstrap_entries(
    tmp_path: Path,
) -> tuple[dict[tuple[str, str], pd.DataFrame], dict[tuple[str, str], Path]]:
    rng = np.random.default_rng(5)
    entries: dict[tuple[str, str], pd.DataFrame] = {}
    lookup: dict[tuple[str, str], Path] = {}
    for index, name in enumerate("abcde"):
        group = "g1" if index < 3 else "g0"
        entries[(group, name)] = _rows(group, name, rng.integers(0, 3, FRAMES).tolist())
        lookup[(group, name)] = _labels(
            tmp_path / f"{name}.npz", first=index % 2, second=2
        )
    return entries, lookup


_BOOTSTRAP: dict[str, object] = {
    "perspective": 0,
    "bootstrap": 200,
    "bootstrap_seed": 3,
}


def test_the_bootstrap_is_the_bootstrap_of_the_run_s_rows_sorted_by_entry(
    tmp_path: Path,
) -> None:
    entries, lookup = _bootstrap_entries(tmp_path)
    params: dict[str, object] = {**_BOOTSTRAP, "bootstrap_confidence": 0.9}

    outputs = _run(_feature(params), entries, lookup, tmp_path / "run")

    report = _report_of(tmp_path / "run")
    table = pd.concat(outputs, ignore_index=True).sort_values(["group", "sequence"])
    expected = SequenceBootstrap.of(
        bootstrap_sequences(
            table,
            random_state=3,
            n_boot=200,
            confidence=0.9,
            average_over=report.average_over,
        )
    )
    assert report.bootstrap == expected
    assert report.bootstrap is not None
    assert (report.bootstrap.n_entries, report.bootstrap.n_boot) == (5, 200)
    assert report.bootstrap.kappa is not None


def test_entries_arriving_in_another_order_write_an_equal_report(
    tmp_path: Path,
) -> None:
    entries, lookup = _bootstrap_entries(tmp_path)
    reverse = dict(reversed(entries.items()))

    _ = _run(_feature(_BOOTSTRAP), entries, lookup, tmp_path / "forward")
    _ = _run(_feature(_BOOTSTRAP), reverse, lookup, tmp_path / "backward")

    forward = (tmp_path / "forward" / METRICS_FILE).read_text()
    assert forward == (tmp_path / "backward" / METRICS_FILE).read_text()
    assert '"bootstrap": {' in forward


def test_one_scored_entry_gives_intervals_equal_to_the_estimate(
    tmp_path: Path,
) -> None:
    lookup: DependencyLookup = {("g", "s"): _labels(tmp_path / "labels.npz")}

    _ = _run(
        _feature(_BOOTSTRAP),
        {("g", "s"): _rows("g", "s", GOOD)},
        lookup,
        tmp_path / "run",
    )

    report = _report_of(tmp_path / "run")
    assert report.bootstrap is not None
    assert report.bootstrap.n_entries == 1
    for interval in (report.bootstrap.accuracy, report.bootstrap.macro_f1):
        assert interval.lower == interval.estimate == interval.upper
    assert report.bootstrap.accuracy.estimate == report.accuracy
    assert report.bootstrap.macro_f1.estimate == report.macro_f1
    assert report.bootstrap.kappa is not None
    assert report.bootstrap.kappa.estimate == report.kappa


def test_entries_that_score_no_row_leave_the_bootstrap_out(tmp_path: Path) -> None:
    unlabeled = write_sparse_labels(tmp_path / "labels.npz", [])
    scored = _labels(tmp_path / "scored.npz")

    _ = _run(
        _feature(_BOOTSTRAP),
        {("g", "empty"): _rows("g", "empty", GOOD), ("g", "s"): _rows("g", "s", GOOD)},
        {("g", "empty"): unlabeled, ("g", "s"): scored},
        tmp_path / "run",
    )
    _ = _run(
        _feature(_BOOTSTRAP),
        {("g", "empty"): _rows("g", "empty", GOOD)},
        {("g", "empty"): unlabeled},
        tmp_path / "none",
    )

    with_one = _report_of(tmp_path / "run")
    assert with_one.bootstrap is not None
    assert with_one.bootstrap.n_entries == 1
    assert _report_of(tmp_path / "none").bootstrap is None


def test_without_a_bootstrap_the_report_has_none(tmp_path: Path) -> None:
    entries, lookup = _bootstrap_entries(tmp_path)

    _ = _run(_feature({"perspective": 0}), entries, lookup, tmp_path / "run")

    assert _report_of(tmp_path / "run").bootstrap is None


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"bootstrap_seed": 1}, "bootstrap_seed"),
        ({"bootstrap_confidence": 0.9}, "bootstrap_confidence"),
        ({"bootstrap": -1}, "bootstrap"),
        ({"bootstrap": 10, "bootstrap_confidence": 1.0}, "confidence must lie"),
        ({"bootstrap": 10, "bootstrap_confidence": 0.0}, "confidence must lie"),
        (
            {"bootstrap": 10, "mode": "clusters", "prediction_column": "cluster"},
            "majority map",
        ),
    ],
    ids=[
        "seed",
        "confidence",
        "negative",
        "confidence-one",
        "confidence-zero",
        "clusters-without-map",
    ],
)
def test_a_bootstrap_setting_that_cannot_apply_is_refused_at_validation(
    params: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _ = EvaluateLabels.Params.from_overrides(params)


def test_a_bootstrap_of_clusters_is_allowed_through_a_fitted_map() -> None:
    params = EvaluateLabels.Params.from_overrides(
        _cluster_params(
            bootstrap=10, label_map={"feature": "fit-label-map"}, bootstrap_seed=2
        )
    )

    assert params.bootstrap == 10


def test_a_bootstrap_of_clusters_resamples_the_classes_their_map_gives(
    tmp_path: Path,
) -> None:
    """Clusters 7 and 9 stand for classes 0 and 1, so no raw cluster id is scored."""
    rng = np.random.default_rng(11)
    entries: dict[tuple[str, str], pd.DataFrame] = {}
    lookup: dict[tuple[str, str], Path] = {}
    for index, name in enumerate("abcd"):
        group = "g1" if index < 2 else "g0"
        entries[(group, name)] = _rows(
            group, name, rng.choice([7, 9], FRAMES).tolist()
        ).rename(columns={"predicted_label": "cluster"})
        lookup[(group, name)] = _labels(tmp_path / f"{name}.npz")
    label_map = tmp_path / "label_map.parquet"
    pd.DataFrame({"cluster": [7, 9], "label": [0, 1], "n_rows": [5, 5]}).to_parquet(
        label_map
    )
    params = _cluster_params(
        label_map={"feature": "fit-label-map"},
        bootstrap=200,
        bootstrap_seed=4,
    )

    outputs = _run(
        _feature(params),
        entries,
        lookup,
        tmp_path / "run",
        artifacts={"label_map": label_map},
    )

    report = _report_of(tmp_path / "run")
    table = pd.concat(outputs, ignore_index=True).sort_values(["group", "sequence"])
    expected = SequenceBootstrap.of(
        bootstrap_sequences(
            table,
            random_state=4,
            n_boot=200,
            confidence=0.95,
            average_over=report.average_over,
        )
    )
    assert report.label_map == {7: 0, 9: 1}
    assert report.bootstrap == expected
    assert report.bootstrap is not None
    assert report.bootstrap.n_entries == 4
    assert report.bootstrap.accuracy.estimate == report.accuracy


def test_the_bootstrap_settings_enter_the_identity_only_when_they_are_used() -> None:
    plain = EvaluateLabels.Params.from_overrides({}).identity_dump()
    stated = EvaluateLabels.Params.from_overrides(
        {"bootstrap": 0, "bootstrap_seed": 0, "bootstrap_confidence": 0.95}
    ).identity_dump()
    used = EvaluateLabels.Params.from_overrides({"bootstrap": 200}).identity_dump()
    reseeded = EvaluateLabels.Params.from_overrides(
        {"bootstrap": 200, "bootstrap_seed": 1}
    ).identity_dump()
    wider = EvaluateLabels.Params.from_overrides(
        {"bootstrap": 200, "bootstrap_confidence": 0.99}
    ).identity_dump()

    assert plain == stated
    assert not {"bootstrap", "bootstrap_seed", "bootstrap_confidence"} & plain.keys()
    assert used != plain
    assert len({str(plain), str(used), str(reseeded), str(wider)}) == 4


# --- labeled rows with no prediction ---------------------------------------------


def _without(frame: pd.DataFrame, frames: list[int]) -> pd.DataFrame:
    """*frame* without its rows at *frames*, as an upstream feature drops them."""
    return frame.loc[~frame["frame"].isin(frames)].reset_index(drop=True)


def _both_directions(path: Path, forward: int = 2, backward: int = 3) -> Path:
    """Events of both directions: 0 to 1 is class 0 then 1, 1 to 0 is *backward*."""
    events = [(frame, 0, 1, forward if frame < 5 else 1) for frame in range(FRAMES)]
    events += [(frame, 1, 0, backward) for frame in range(FRAMES)]
    return write_sparse_labels(path, events)


def _scope(feature: EvaluateLabels, scope: Scope) -> EvaluateLabels:
    feature.set_scope(ResolvedScope(selector=scope))
    return feature


def _per_class(report: EvaluationReport, label: int) -> tuple[int, int, float]:
    score = next(score for score in report.per_class if score.label == label)
    return score.support, score.predicted, score.recall


PERFECT = [0] * 5 + [1] * 5


def test_a_dropped_scored_frame_of_a_projected_behavior_is_a_missed_row(
    tmp_path: Path,
) -> None:
    path = write_multi_label_labels(
        tmp_path / "behaviors.npz",
        [(0, 1, 0, 0, 5)],
        [(0, 1, 0, 0, 10)],
        names=["attack"],
        group="g",
        sequence="s",
    )
    rows = _without(_rows("g", "s", [1] * 5 + [0] * 5), [8, 9])
    labels = {"kind": "behavior", "behavior": "attack"}

    _ = _run(
        _feature({"perspective": 0, "labels": labels}),
        {("g", "s"): rows},
        {("g", "s"): path},
        tmp_path / "missed",
    )
    _ = _run(
        _feature({"perspective": 0, "unpredicted": "skip", "labels": labels}),
        {("g", "s"): rows},
        {("g", "s"): path},
        tmp_path / "skipped",
    )

    missed, skipped = _report_of(tmp_path / "missed"), _report_of(tmp_path / "skipped")
    assert (missed.n_scored, missed.n_unpredicted) == (10, 2)
    assert (skipped.n_scored, skipped.n_unpredicted) == (8, 0)
    assert missed.accuracy == pytest.approx(0.8)


def test_a_labeled_row_the_input_lacks_is_a_missed_row(tmp_path: Path) -> None:
    rows = _without(_rows("g", "s", PERFECT), [8, 9])
    lookup: DependencyLookup = {("g", "s"): _labels(tmp_path / "labels.npz")}

    outputs = _run(
        _feature({"perspective": 0}), {("g", "s"): rows}, lookup, tmp_path / "run"
    )

    report = _report_of(tmp_path / "run")
    assert (report.n_scored, report.n_unpredicted) == (10, 2)
    assert report.accuracy == pytest.approx(0.8)
    assert _per_class(report, 1) == (5, 3, 0.6)
    assert report.confusion == [[5, 0], [0, 3]]
    row = outputs[0].iloc[0]
    assert row["n_unpredicted"] == 2
    assert [int(row[c]) for c in ("tp_1", "fp_1", "fn_1", "fp_0", "fn_0")] == [
        3,
        0,
        2,
        0,
        0,
    ]


def test_skip_scores_only_the_rows_the_input_holds(tmp_path: Path) -> None:
    rows = _without(_rows("g", "s", PERFECT), [8, 9])
    lookup: DependencyLookup = {("g", "s"): _labels(tmp_path / "labels.npz")}

    _ = _run(
        _feature({"perspective": 0, "unpredicted": "skip"}),
        {("g", "s"): rows},
        lookup,
        tmp_path / "run",
    )

    report = _report_of(tmp_path / "run")
    assert (report.n_scored, report.n_unpredicted) == (8, 0)
    assert report.accuracy == 1.0
    assert _per_class(report, 1) == (3, 3, 1.0)


def test_a_prediction_that_is_not_a_number_is_a_missed_row(tmp_path: Path) -> None:
    rows = _rows("g", "s", PERFECT).astype({"predicted_label": float})
    rows.loc[rows["frame"].isin([8, 9]), "predicted_label"] = np.nan
    lookup: DependencyLookup = {("g", "s"): _labels(tmp_path / "labels.npz")}

    _ = _run(_feature({"perspective": 0}), {("g", "s"): rows}, lookup, tmp_path / "a")
    _ = _run(
        _feature({"perspective": 0, "unpredicted": "skip"}),
        {("g", "s"): rows},
        lookup,
        tmp_path / "b",
    )

    missed, skipped = _report_of(tmp_path / "a"), _report_of(tmp_path / "b")
    assert (missed.n_scored, missed.n_missing_prediction, missed.n_unpredicted) == (
        10,
        2,
        2,
    )
    assert _per_class(missed, 1) == (5, 3, 0.6)
    assert (skipped.n_scored, skipped.n_missing_prediction) == (8, 2)


def test_an_unlabeled_row_with_no_prediction_is_not_a_missed_row(
    tmp_path: Path,
) -> None:
    rows = _without(_rows("g", "s", PERFECT), [8, 9])
    labels = write_sparse_labels(
        tmp_path / "labels.npz",
        [
            (frame, 0, 1, (0 if frame < 5 else 1) if frame < 8 else -1)
            for frame in range(FRAMES)
        ],
    )

    _ = _run(
        _feature({"perspective": 0}),
        {("g", "s"): rows},
        {("g", "s"): labels},
        tmp_path / "run",
    )

    report = _report_of(tmp_path / "run")
    assert (report.n_scored, report.n_unpredicted, report.accuracy) == (8, 0, 1.0)


def test_pooled_counts_each_direction_of_a_missing_frame(tmp_path: Path) -> None:
    rows = _without(_rows("g", "s", PERFECT), [9])
    lookup: DependencyLookup = {("g", "s"): _both_directions(tmp_path / "labels.npz")}

    _ = _run(
        _feature({"perspective": "pooled"}),
        {("g", "s"): rows},
        lookup,
        tmp_path / "run",
    )

    report = _report_of(tmp_path / "run")
    assert (report.n_scored, report.n_unpredicted) == (20, 2)
    assert _per_class(report, 1)[0] == 5
    assert _per_class(report, 3)[0] == 10


def test_an_int_perspective_enumerates_the_labeled_rows_of_its_direction(
    tmp_path: Path,
) -> None:
    rows = _without(_rows("g", "s", PERFECT), [9])
    lookup: DependencyLookup = {("g", "s"): _both_directions(tmp_path / "labels.npz")}

    _ = _run(_feature({"perspective": 1}), {("g", "s"): rows}, lookup, tmp_path / "b")
    _ = _run(_feature({"perspective": 0}), {("g", "s"): rows}, lookup, tmp_path / "a")

    backward, forward = _report_of(tmp_path / "b"), _report_of(tmp_path / "a")
    assert (backward.n_scored, backward.n_unpredicted) == (10, 1)
    assert _per_class(backward, 3)[0] == 10
    assert (forward.n_scored, forward.n_unpredicted) == (10, 1)
    assert _per_class(forward, 1)[0] == 5


def test_a_single_perspective_table_is_enumerated_in_its_own_direction(
    tmp_path: Path,
) -> None:
    rows = _without(_rows("g", "s", PERFECT), [9])
    rows = rows.loc[rows["perspective"] == 0]
    lookup: DependencyLookup = {("g", "s"): _both_directions(tmp_path / "labels.npz")}

    _ = _run(_feature(), {("g", "s"): rows}, lookup, tmp_path / "run")

    report = _report_of(tmp_path / "run")
    assert (report.n_scored, report.n_unpredicted) == (10, 1)


def test_a_self_head_scores_the_labeled_row_of_each_animal(tmp_path: Path) -> None:
    frames = [f for f in range(FRAMES) if f != 9]
    rows = pd.DataFrame(
        {
            "group": "g",
            "sequence": "s",
            "frame": frames,
            "id": 0,
            "predicted_label": [0 if f < 5 else 1 for f in frames],
        }
    )
    events = [(f, 0, -1, 0 if f < 5 else 1) for f in range(FRAMES)]
    events += [(f, 1, -1, 0) for f in range(FRAMES)]
    labels = write_sparse_labels(tmp_path / "labels.npz", events)

    _ = _run(_feature(), {("g", "s"): rows}, {("g", "s"): labels}, tmp_path / "run")

    report = _report_of(tmp_path / "run")
    assert (report.n_scored, report.n_unpredicted) == (20, 11)
    assert _per_class(report, 1) == (5, 4, 0.8)


def test_mean_probabilities_counts_a_pair_that_has_no_row_once(tmp_path: Path) -> None:
    rows = _probabilities(_without(_rows("g", "s", PERFECT), [9]), [0, 1])
    lookup: DependencyLookup = {
        ("g", "s"): _both_directions(tmp_path / "labels.npz", 1, 1)
    }

    _ = _run(
        _feature({"perspective": "mean_probabilities"}),
        {("g", "s"): rows},
        lookup,
        tmp_path / "run",
    )

    report = _report_of(tmp_path / "run")
    assert (report.n_scored, report.n_unpredicted) == (10, 1)
    assert report.n_conflicting == 0


def test_a_remapped_class_is_missed_as_its_target_and_a_masked_one_is_not(
    tmp_path: Path,
) -> None:
    rows = _without(_rows("g", "s", PERFECT), [8, 9])
    lookup: DependencyLookup = {
        ("g", "s"): _labels(tmp_path / "labels.npz", first=0, second=2)
    }

    _ = _run(
        _feature({"perspective": 0, "labels": {"kind": "behavior", "remap": {2: 1}}}),
        {("g", "s"): rows},
        lookup,
        tmp_path / "remap",
    )
    _ = _run(
        _feature({"perspective": 0, "labels": {"kind": "behavior", "mask": [2]}}),
        {("g", "s"): rows},
        lookup,
        tmp_path / "mask",
    )

    remapped, masked = _report_of(tmp_path / "remap"), _report_of(tmp_path / "mask")
    assert (remapped.n_scored, remapped.n_unpredicted) == (10, 2)
    assert _per_class(remapped, 1) == (5, 3, 0.6)
    assert (masked.n_scored, masked.n_unpredicted, masked.n_unlabeled) == (5, 0, 3)


def _entries_and_lookup(
    tmp_path: Path,
) -> tuple[dict[tuple[str, str], pd.DataFrame], DependencyLookup]:
    """Entry ``s`` is predicted, and entries ``t`` and ``u`` are labeled and not."""
    entries = {("g", "s"): _rows("g", "s", PERFECT)}
    lookup: DependencyLookup = {
        ("g", name): _labels(tmp_path / f"{name}.npz") for name in ("s", "t")
    }
    lookup[("h", "u")] = _labels(tmp_path / "u.npz")
    return entries, lookup


def test_a_labeled_entry_of_the_scope_with_no_prediction_is_missed_in_full(
    tmp_path: Path,
) -> None:
    entries, lookup = _entries_and_lookup(tmp_path)
    feature = _scope(_feature({"perspective": 0}), Scope(groups=["g"]))

    outputs = _run(feature, entries, lookup, tmp_path / "run")

    report = _report_of(tmp_path / "run")
    assert (report.n_entries, report.n_unpredicted_entries) == (2, 1)
    assert (report.n_scored, report.n_unpredicted) == (20, 10)
    assert report.accuracy == pytest.approx(0.5)
    assert _per_class(report, 1) == (10, 5, 0.5)
    assert len(outputs) == 1


def test_a_scope_that_names_no_labeled_entry_without_prediction_scores_none(
    tmp_path: Path,
) -> None:
    entries, lookup = _entries_and_lookup(tmp_path)
    feature = _scope(_feature({"perspective": 0}), Scope(entries=[("g", "s")]))

    _ = _run(feature, entries, lookup, tmp_path / "run")

    report = _report_of(tmp_path / "run")
    assert (report.n_entries, report.n_unpredicted_entries, report.n_scored) == (
        1,
        0,
        10,
    )


def test_an_unset_scope_leaves_the_entries_to_the_inputs(tmp_path: Path) -> None:
    entries, lookup = _entries_and_lookup(tmp_path)

    _ = _run(_feature({"perspective": 0}), entries, lookup, tmp_path / "run")

    report = _report_of(tmp_path / "run")
    assert (report.n_entries, report.n_unpredicted_entries, report.n_scored) == (
        1,
        0,
        10,
    )


def test_skip_leaves_an_entry_with_no_prediction_out(tmp_path: Path) -> None:
    entries, lookup = _entries_and_lookup(tmp_path)
    feature = _scope(
        _feature({"perspective": 0, "unpredicted": "skip"}), Scope(groups=["g"])
    )

    _ = _run(feature, entries, lookup, tmp_path / "run")

    report = _report_of(tmp_path / "run")
    assert (report.n_entries, report.n_unpredicted_entries, report.n_scored) == (
        1,
        0,
        10,
    )


def test_the_entry_counts_of_a_run_with_missed_rows_pool_to_its_report(
    tmp_path: Path,
) -> None:
    entries = {
        ("g", "a"): _without(_rows("g", "a", PERFECT), [3, 8, 9]),
        ("g", "b"): _rows("g", "b", [0] * 5 + [0] * 5),
    }
    lookup: DependencyLookup = {
        ("g", name): _labels(tmp_path / f"{name}.npz") for name in "ab"
    }

    outputs = _run(_feature({"perspective": 0}), entries, lookup, tmp_path / "run")

    report = _report_of(tmp_path / "run")
    pooled = pool_entry_counts(pd.concat(outputs, ignore_index=True))
    assert pooled["macro_f1"] == report.macro_f1
    assert pooled["accuracy"] == report.accuracy
    assert pooled["kappa"] == report.kappa
    assert report.n_unpredicted == 3


def test_a_bootstrap_resamples_the_entries_it_missed_in_full(tmp_path: Path) -> None:
    entries, lookup = _entries_and_lookup(tmp_path)
    feature = _scope(
        _feature({"perspective": 0, "bootstrap": 20, "bootstrap_seed": 1}),
        Scope(groups=["g"]),
    )

    _ = _run(feature, entries, lookup, tmp_path / "run")

    bootstrap = _report_of(tmp_path / "run").bootstrap
    assert bootstrap is not None
    assert bootstrap.n_entries == 2


def test_clusters_a_label_map_names_are_scored_with_the_missed_rows(
    tmp_path: Path,
) -> None:
    rows = _without(
        _rows("g", "s", [7] * 5 + [9] * 5).rename(
            columns={"predicted_label": "cluster"}
        ),
        [8, 9],
    )
    label_map = tmp_path / "label_map.parquet"
    pd.DataFrame({"cluster": [7, 9], "label": [0, 1], "n_rows": [5, 5]}).to_parquet(
        label_map
    )
    lookup: DependencyLookup = {("g", "s"): _labels(tmp_path / "labels.npz")}

    _ = _run(
        _feature(_cluster_params(label_map={"feature": "fit-label-map"})),
        {("g", "s"): rows},
        lookup,
        tmp_path / "run",
        artifacts={"label_map": label_map},
    )

    report = _report_of(tmp_path / "run")
    assert (report.n_scored, report.n_unpredicted) == (10, 2)
    assert report.accuracy == pytest.approx(0.8)
    assert _per_class(report, 1) == (5, 3, 0.6)
    assert report.clusters["purity"] == 1.0
    assert report.clusters["n_clusters"] == 2


def test_the_majority_map_of_clusters_is_fitted_on_the_rows_with_a_cluster(
    tmp_path: Path,
) -> None:
    rows = _without(
        _rows("g", "s", [3] * 4 + [4] * 6).rename(
            columns={"predicted_label": "cluster"}
        ),
        [8, 9],
    )
    lookup: DependencyLookup = {("g", "s"): _labels(tmp_path / "labels.npz")}

    _ = _run(_feature(_cluster_params()), {("g", "s"): rows}, lookup, tmp_path / "run")

    report = _report_of(tmp_path / "run")
    assert report.label_map == {3: 0, 4: 1}
    assert report.accuracy == pytest.approx(0.7)
    assert report.clusters["purity"] == pytest.approx(7 / 8)
    contingency = pd.read_parquet(tmp_path / "run" / CLUSTER_CONFUSION_FILE)
    counts = contingency[[c for c in contingency.columns if c.startswith("class_")]]
    assert int(counts.to_numpy().sum()) == 8


def test_clusters_in_skip_mode_score_only_the_rows_with_a_cluster(
    tmp_path: Path,
) -> None:
    rows = _without(
        _rows("g", "s", [3] * 4 + [4] * 6).rename(
            columns={"predicted_label": "cluster"}
        ),
        [8, 9],
    )
    lookup: DependencyLookup = {("g", "s"): _labels(tmp_path / "labels.npz")}

    _ = _run(
        _feature(_cluster_params(unpredicted="skip")),
        {("g", "s"): rows},
        lookup,
        tmp_path / "run",
    )

    report = _report_of(tmp_path / "run")
    assert (report.n_scored, report.n_unpredicted) == (8, 0)
    assert report.accuracy == pytest.approx(report.clusters["purity"])


def test_the_engine_hands_the_scope_to_a_run_that_scores_an_entry_with_no_table(
    tmp_path: Path,
) -> None:
    """The labeled entries of the test group, which the speed run never read, are missed."""
    from mosaic.core.pipeline.graph import Recipe, run_pipeline
    from mosaic.core.pipeline.run import run_feature
    from tests.helpers import CONVERT_LABELS_STEP, CONVERT_TRACKS_STEP

    ds = _stack_dataset(tmp_path / "ds")
    speed = Recipe.model_validate(
        {
            "schema_version": 1,
            "name": "speed",
            "steps": [
                CONVERT_TRACKS_STEP,
                CONVERT_LABELS_STEP,
                {
                    "id": "whole",
                    "type": "feature",
                    "feature": "speed-angvel",
                    "inputs": ["tracks"],
                    "tracks": {"step": "tracks"},
                },
            ],
        }
    )
    _ = run_pipeline(ds, speed, step_scopes={"whole": Scope(groups=["train"])})
    evaluate = EvaluateLabels(
        EvaluateLabels.Inputs((Result(feature="speed-angvel__from__tracks"),)),
        {"labels": {"kind": "behavior"}, "prediction_column": "speed"},
    )

    result = run_feature(ds, evaluate, scope=Scope(groups=["train", "test"]))

    [metrics] = (ds.get_root("features")).glob(
        f"evaluate-labels*/{result.run_id}/{METRICS_FILE}"
    )
    report = _report_of(metrics.parent)
    assert (report.n_entries, report.n_unpredicted_entries) == (4, 2)
    assert report.n_unpredicted > 0
    assert report.n_scored > report.n_unpredicted


# --- average precision -----------------------------------------------------------

_AP: dict[str, object] = {"perspective": 0, "metrics": ["average_precision"]}
_AP_CLASSES = [0, 1, 2]


@dataclass(frozen=True)
class _ScoredEntry:
    """One entry's table, its labels' path and the rows it scores."""

    key: tuple[str, str]
    table: pd.DataFrame
    path: Path
    truth: np.ndarray
    probabilities: np.ndarray


def _ranked_entries(tmp_path: Path) -> list[_ScoredEntry]:
    """Five entries whose predictions come with probabilities of three classes."""
    rng = np.random.default_rng(8)
    entries: list[_ScoredEntry] = []
    for index, name in enumerate("abcde"):
        group = "g1" if index < 3 else "g0"
        probabilities = np.round(rng.dirichlet([1.0, 1.0, 1.0], FRAMES), 3)
        table = _rows(group, name, probabilities.argmax(axis=1).tolist())
        for column in _AP_CLASSES:
            table[f"prob_{column}"] = np.repeat(probabilities[:, column], 2)
        first = index % 2
        entries.append(
            _ScoredEntry(
                key=(group, name),
                table=table,
                path=_labels(tmp_path / f"{name}.npz", first=first, second=2),
                truth=np.array([first if f < 5 else 2 for f in range(FRAMES)]),
                probabilities=probabilities,
            )
        )
    return entries


def _run_entries(
    entries: list[_ScoredEntry], params: dict[str, object], run_root: Path
) -> EvaluationReport:
    _ = _run(
        _feature(params),
        {entry.key: entry.table for entry in entries},
        {entry.key: entry.path for entry in entries},
        run_root,
    )
    return _report_of(run_root)


def _expected_ap(truth: np.ndarray, probabilities: np.ndarray, label: int) -> float:
    """scikit-learn's score, and 0 for a class that no row is labeled as."""
    if not (truth == label).any():
        return 0.0
    return float(
        # The untyped signature of sklearn's score, as at the import.
        average_precision_score(truth == label, probabilities[:, label])  # pyright: ignore[reportUnknownArgumentType]
    )


def test_average_precision_is_scored_per_class_from_the_probabilities_of_the_rows(
    tmp_path: Path,
) -> None:
    entries = _ranked_entries(tmp_path)

    report = _run_entries(entries, {**_AP, "average_over": [0, 1]}, tmp_path / "run")

    truth = np.concatenate([entry.truth for entry in entries])
    probabilities = np.concatenate([entry.probabilities for entry in entries])
    expected = {
        label: _expected_ap(truth, probabilities, label) for label in report.classes
    }
    assert report.classes == _AP_CLASSES
    assert {
        score.label: score.average_precision for score in report.per_class
    } == pytest.approx(expected, abs=1e-12)
    assert report.mean_average_precision == pytest.approx(
        (expected[0] + expected[1]) / 2, abs=1e-12
    )


def test_a_labeled_row_the_input_lacks_is_scored_at_probability_zero_for_average_precision(
    tmp_path: Path,
) -> None:
    [entry] = _ranked_entries(tmp_path)[:1]
    short = _without(entry.table, [9])

    _ = _run(
        _feature(_AP),
        {entry.key: short},
        {entry.key: entry.path},
        tmp_path / "run",
    )

    report = _report_of(tmp_path / "run")
    assert report.n_unpredicted == 1
    probabilities = np.vstack([entry.probabilities[:9], np.zeros((1, 3))])
    for score in report.per_class:
        assert score.average_precision == pytest.approx(
            _expected_ap(entry.truth, probabilities, score.label), abs=1e-12
        )


def test_an_entry_with_no_table_adds_its_labeled_rows_at_probability_zero(
    tmp_path: Path,
) -> None:
    entries = _ranked_entries(tmp_path)
    held, absent = entries[:4], entries[4]
    feature = _scope(_feature(_AP), Scope(groups=["g0", "g1"]))

    _ = _run(
        feature,
        {entry.key: entry.table for entry in held},
        {entry.key: entry.path for entry in entries},
        tmp_path / "run",
    )

    report = _report_of(tmp_path / "run")
    assert report.n_unpredicted_entries == 1
    truth = np.concatenate([entry.truth for entry in [*held, absent]])
    probabilities = np.vstack(
        [*(entry.probabilities for entry in held), np.zeros((FRAMES, 3))]
    )
    for score in report.per_class:
        assert score.average_precision == pytest.approx(
            _expected_ap(truth, probabilities, score.label), abs=1e-12
        )


def test_mean_probabilities_scores_average_precision_on_the_averaged_pair(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(2)
    forward = rng.dirichlet([1.0, 1.0], FRAMES)
    backward = rng.dirichlet([1.0, 1.0], FRAMES)
    table = _rows("g", "s", [0] * FRAMES)
    for column in (0, 1):
        table[f"prob_{column}"] = np.column_stack(
            [forward[:, column], backward[:, column]]
        ).ravel()
    lookup: DependencyLookup = {("g", "s"): _labels(tmp_path / "labels.npz")}

    _ = _run(
        _feature(
            {"perspective": "mean_probabilities", "metrics": ["average_precision"]}
        ),
        {("g", "s"): table},
        lookup,
        tmp_path / "run",
    )

    report = _report_of(tmp_path / "run")
    mean = (forward + backward) / 2
    truth = np.array([0] * 5 + [1] * 5)
    for score in report.per_class:
        assert score.average_precision == pytest.approx(
            _expected_ap(truth, mean, score.label), abs=1e-12
        )


def test_the_bootstrap_of_average_precision_resamples_the_entries_of_the_report(
    tmp_path: Path,
) -> None:
    entries = _ranked_entries(tmp_path)

    report = _run_entries(
        entries, {**_AP, **_BOOTSTRAP, "bootstrap_confidence": 0.9}, tmp_path / "run"
    )

    ordered = sorted(entries, key=lambda entry: entry.key)
    expected = bootstrap_average_precision(
        np.concatenate([entry.truth for entry in ordered]),
        np.concatenate([entry.probabilities for entry in ordered]),
        np.repeat(np.arange(len(ordered)), FRAMES),
        classes=report.classes,
        average_over=report.average_over,
        random_state=3,
        n_boot=200,
        confidence=0.9,
    )
    assert report.bootstrap is not None
    assert report.mean_average_precision is not None
    assert report.bootstrap.mean_average_precision is not None
    assert report.bootstrap.mean_average_precision.model_dump() == expected["mean"]
    assert report.bootstrap.mean_average_precision.estimate == pytest.approx(
        report.mean_average_precision
    )
    assert [
        (row.label, row.average_precision.model_dump())
        for row in report.bootstrap.per_class_average_precision
    ] == [(row["label"], row["average_precision"]) for row in expected["per_class"]]


def test_both_bootstraps_resample_an_entry_holding_only_a_class_the_classes_param_omits(
    tmp_path: Path,
) -> None:
    entries = _ranked_entries(tmp_path)
    outside = _rows("g0", "z", [3] * FRAMES)
    for column in _AP_CLASSES:
        outside[f"prob_{column}"] = 0.1 * (column + 1)
    outside_entry = _ScoredEntry(
        key=("g0", "z"),
        table=outside,
        path=_labels(tmp_path / "z.npz", first=3, second=3),
        truth=np.full(FRAMES, 3),
        probabilities=np.full((FRAMES, 3), 0.1) * np.arange(1, 4),
    )

    report = _run_entries(
        [*entries, outside_entry],
        {**_AP, **_BOOTSTRAP, "classes": _AP_CLASSES},
        tmp_path / "run",
    )

    ordered = sorted([*entries, outside_entry], key=lambda entry: entry.key)
    expected = bootstrap_average_precision(
        np.concatenate([entry.truth for entry in ordered]),
        np.pad(
            np.concatenate([entry.probabilities for entry in ordered]),
            ((0, 0), (0, 1)),
        ),
        np.repeat(np.arange(len(ordered)), FRAMES),
        classes=report.classes,
        average_over=report.average_over,
        random_state=3,
        n_boot=200,
        confidence=0.95,
    )
    assert report.classes == [*_AP_CLASSES, 3]
    assert report.bootstrap is not None
    assert report.bootstrap.n_entries == len(ordered)
    assert report.bootstrap.mean_average_precision is not None
    assert report.bootstrap.mean_average_precision.model_dump() == expected["mean"]
    assert report.bootstrap.mean_average_precision.estimate == pytest.approx(
        report.mean_average_precision
    )


def test_the_report_of_average_precision_does_not_depend_on_the_order_of_entries(
    tmp_path: Path,
) -> None:
    entries = _ranked_entries(tmp_path)
    params = {**_AP, **_BOOTSTRAP}

    _ = _run_entries(entries, params, tmp_path / "forward")
    _ = _run_entries(entries[::-1], params, tmp_path / "backward")

    assert (tmp_path / "forward" / METRICS_FILE).read_text() == (
        tmp_path / "backward" / METRICS_FILE
    ).read_text()


def test_a_run_without_metrics_has_no_average_precision(tmp_path: Path) -> None:
    entries = _ranked_entries(tmp_path)

    report = _run_entries(entries, {**_BOOTSTRAP}, tmp_path / "run")

    assert report.mean_average_precision is None
    assert all(score.average_precision is None for score in report.per_class)
    assert report.bootstrap is not None
    assert report.bootstrap.mean_average_precision is None
    assert report.bootstrap.per_class_average_precision == []


def test_metrics_enter_the_identity_only_when_set() -> None:
    plain = EvaluateLabels.Params.from_overrides({}).identity_dump()
    stated = EvaluateLabels.Params.from_overrides({"metrics": []}).identity_dump()
    scored = EvaluateLabels.Params.from_overrides(
        {"metrics": ["average_precision"]}
    ).identity_dump()

    assert plain == stated
    assert "metrics" not in plain
    assert scored["metrics"] == ["average_precision"]
    assert {key: value for key, value in scored.items() if key != "metrics"} == plain


@pytest.mark.parametrize(
    ("params", "message"),
    [
        (
            {"metrics": ["average_precision"], "mode": "clusters"},
            "clusters",
        ),
        ({"metrics": ["average_precision", "average_precision"]}, "once"),
        ({"metrics": ["map"]}, "metrics"),
    ],
    ids=["clusters", "repeated", "unknown"],
)
def test_metrics_that_cannot_apply_are_refused_at_validation(
    params: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _ = EvaluateLabels.Params.from_overrides(params)


def test_average_precision_without_probability_columns_is_refused_by_prefix(
    tmp_path: Path,
) -> None:
    lookup: DependencyLookup = {("g", "s"): _labels(tmp_path / "labels.npz")}

    with pytest.raises(ValueError, match=r"prob_<class>"):
        _ = _run(
            _feature(_AP),
            {("g", "s"): _rows("g", "s", GOOD)},
            lookup,
            tmp_path / "run",
        )


def test_average_precision_of_a_run_that_scores_no_entry_is_zero(
    tmp_path: Path,
) -> None:
    _ = _run(
        _feature({**_AP, "bootstrap": 5}),
        {("g", "s"): _probabilities(_rows("g", "s", GOOD), [0, 1])},
        {},
        tmp_path / "run",
    )

    report = _report_of(tmp_path / "run")
    assert report.n_entries == 0
    assert report.mean_average_precision == 0.0
    assert report.bootstrap is None
