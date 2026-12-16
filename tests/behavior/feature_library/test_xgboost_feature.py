"""Tests for XgboostFeature."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier

from mosaic.behavior.feature_library.xgboost_feature import XgboostFeature
from mosaic.core.pipeline.types import InputStream, Result


class TestXgboostParams:
    def test_default_strategy(self) -> None:
        params = XgboostFeature.Params.from_overrides(
            {
                "templates": {"feature": "extract-labeled-templates"},
                "default_class": 0,
            }
        )
        assert params.strategy == "multiclass"
        assert params.class_weight == "balanced"

    def test_one_vs_rest_strategy(self) -> None:
        params = XgboostFeature.Params.from_overrides(
            {
                "templates": {"feature": "extract-labeled-templates"},
                "default_class": 0,
                "strategy": "one_vs_rest",
            }
        )
        assert params.strategy == "one_vs_rest"

    def test_decision_threshold_float(self) -> None:
        params = XgboostFeature.Params.from_overrides(
            {
                "templates": {"feature": "extract-labeled-templates"},
                "default_class": 0,
                "decision_threshold": 0.7,
            }
        )
        assert params.decision_threshold == 0.7

    def test_decision_threshold_mapping(self) -> None:
        params = XgboostFeature.Params.from_overrides(
            {
                "templates": {"feature": "extract-labeled-templates"},
                "default_class": 0,
                "decision_threshold": {0: 0.5, 1: 0.8},
            }
        )
        assert params.decision_threshold == {0: 0.5, 1: 0.8}


def _make_templates_parquet(
    tmp_path: Path,
    n_per_class: int = 50,
    n_features: int = 5,
    n_classes: int = 3,
    include_test: bool = True,
) -> Path:
    """Create a templates.parquet matching ExtractLabeledTemplates output."""
    rng = np.random.default_rng(42)
    blocks = []
    for cls in range(n_classes):
        features = rng.standard_normal((n_per_class, n_features)) + cls * 2
        df = pd.DataFrame(features, columns=[f"feat_{i}" for i in range(n_features)])
        df["label"] = cls
        if include_test:
            split = ["train"] * (n_per_class - 10) + ["test"] * 10
        else:
            split = ["train"] * n_per_class
        df["split"] = split
        blocks.append(df)
    result = pd.concat(blocks, ignore_index=True)
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "templates.parquet"
    result.to_parquet(path, index=False)
    return path


def _make_sparse_class_templates(
    tmp_path: Path,
    train_classes: tuple[int, ...],
    test_classes: tuple[int, ...],
    n_per_class: int = 40,
    n_features: int = 5,
) -> Path:
    """Templates whose labels are behaviour ids, not a contiguous 0-based range.

    The real shape this guards: a four-class corpus subset to a few recordings,
    where a behaviour simply does not occur in the training ones. Every other
    fixture here builds ``range(n_classes)``, which is why a label set starting
    at 1 went unnoticed.
    """
    rng = np.random.default_rng(0)
    blocks = []
    for split, classes in (("train", train_classes), ("test", test_classes)):
        for cls in classes:
            features = rng.standard_normal((n_per_class, n_features)) + cls * 2
            df = pd.DataFrame(
                features, columns=[f"feat_{i}" for i in range(n_features)]
            )
            df["label"] = cls
            df["split"] = split
            blocks.append(df)
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "templates.parquet"
    pd.concat(blocks, ignore_index=True).to_parquet(path, index=False)
    return path


class TestXgboostSparseClasses:
    """A class absent from the training split must not break the fit."""

    def _feature(self, templates_path: Path) -> XgboostFeature:
        feat = XgboostFeature(
            XgboostFeature.Inputs((Result(feature="upstream"),)),
            params={
                "templates": {"feature": "extract-labeled-templates"},
                "default_class": 3,
                "n_estimators": 10,
                "max_depth": 3,
            },
        )
        feat._templates = pd.read_parquet(templates_path)
        feat._feature_columns = [f"feat_{i}" for i in range(5)]
        return feat

    def test_fit_with_labels_not_starting_at_zero(self, tmp_path: Path) -> None:
        # Train holds 1, 2, 3 and test holds 0, 1, 3 -- what CalMS21 gives when
        # `attack` never occurs in the training recordings. Fitting on the raw
        # labels made XGBoost compare them against the 0..num_class-1 range it
        # derives from `num_class` and refuse: "Invalid classes inferred from
        # unique values of `y`. Expected: [0 1 2], got [1 2 3]".
        path = _make_sparse_class_templates(
            tmp_path / "templates", train_classes=(1, 2, 3), test_classes=(0, 1, 3)
        )
        feat = self._feature(path)

        feat.fit(InputStream(lambda: iter([]), n_entries=0))

        assert feat._classes == [1, 2, 3]
        assert isinstance(feat._model, XGBClassifier)
        # The evaluation report must be in label space, not index space.
        assert feat._metrics is not None
        reported = {k for k in feat._metrics if k.isdigit()}
        assert reported <= {"0", "1", "2", "3"}
        assert "1" in reported

    def test_apply_keeps_pair_identity(self, tmp_path: Path) -> None:
        # Pair-level input carries id1/id2 plus a `perspective` that separates A->B
        # from B->A -- both perspectives share the same pair ids. Dropping them left
        # two rows per frame with nothing to tell them apart, so the predictions
        # could not be joined back to the features they came from.
        path = _make_sparse_class_templates(
            tmp_path / "templates", train_classes=(1, 2, 3), test_classes=(1, 3)
        )
        feat = self._feature(path)
        feat.fit(InputStream(lambda: iter([]), n_entries=0))

        rng = np.random.default_rng(2)
        frame = pd.DataFrame(
            rng.standard_normal((12, 5)), columns=[f"feat_{i}" for i in range(5)]
        )
        frame["frame"] = np.repeat(np.arange(6), 2)
        frame["id1"] = 0
        frame["id2"] = 1
        frame["perspective"] = np.tile([0, 1], 6)

        out = feat.apply(frame)

        assert {"frame", "id1", "id2", "perspective"} <= set(out.columns)
        key = ["frame", "id1", "id2", "perspective"]
        assert not out.duplicated(subset=key).any()

    def test_predictions_are_labels_not_indices(self, tmp_path: Path) -> None:
        path = _make_sparse_class_templates(
            tmp_path / "templates", train_classes=(1, 2, 3), test_classes=(1, 3)
        )
        feat = self._feature(path)
        feat.fit(InputStream(lambda: iter([]), n_entries=0))

        rng = np.random.default_rng(1)
        frame = pd.DataFrame(
            rng.standard_normal((30, 5)) + 2.0,
            columns=[f"feat_{i}" for i in range(5)],
        )
        out = feat.apply(frame)

        predicted = set(out["predicted_label"].unique().tolist())
        # Index space would offer 0; label space cannot, since 0 was never trained.
        assert predicted <= {1, 2, 3}, predicted
        assert 0 not in predicted


class TestXgboostFit:
    def test_multiclass_fit(self, tmp_path: Path) -> None:
        templates_path = _make_templates_parquet(tmp_path / "templates")
        feat = XgboostFeature(
            XgboostFeature.Inputs((Result(feature="upstream"),)),
            params={
                "templates": {"feature": "extract-labeled-templates"},
                "default_class": 0,
                "n_estimators": 10,
                "max_depth": 3,
            },
        )
        feat._templates = pd.read_parquet(templates_path)
        feat._feature_columns = [f"feat_{i}" for i in range(5)]

        feat.fit(InputStream(lambda: iter([]), n_entries=0))

        assert feat._model is not None
        assert isinstance(feat._model, XGBClassifier)
        assert feat._classes == [0, 1, 2]

    def test_two_classes_and_a_test_split_fit_and_report(self, tmp_path: Path) -> None:
        """`predict` of a two-class softprob model returns probabilities, not classes."""
        templates_path = _make_templates_parquet(tmp_path / "templates", n_classes=2)
        feat = XgboostFeature(
            XgboostFeature.Inputs((Result(feature="upstream"),)),
            params={
                "templates": {"feature": "extract-labeled-templates"},
                "default_class": 0,
                "n_estimators": 10,
                "max_depth": 3,
            },
        )
        _ = feat.load_state(tmp_path / "run", {"templates": templates_path}, {})

        feat.fit(InputStream(lambda: iter([]), n_entries=0))
        feat.save_state(tmp_path / "run")

        report = json.loads((tmp_path / "run" / "reports.json").read_text())
        assert {"0", "1"} <= set(report)

    def test_templates_with_unlabeled_rows_are_refused(self, tmp_path: Path) -> None:
        """A -1 row from an older templates run would be learned as a class."""
        templates = pd.read_parquet(_make_templates_parquet(tmp_path / "templates"))
        templates.loc[0, "label"] = -1
        feat = XgboostFeature(
            XgboostFeature.Inputs((Result(feature="upstream"),)),
            params={
                "templates": {"feature": "extract-labeled-templates"},
                "default_class": 0,
                "n_estimators": 10,
            },
        )
        feat._templates = templates
        feat._feature_columns = [f"feat_{i}" for i in range(5)]

        with pytest.raises(ValueError, match="negative label"):
            feat.fit(InputStream(lambda: iter([]), n_entries=0))
        assert feat._model is None

    def test_one_vs_rest_fit(self, tmp_path: Path) -> None:
        templates_path = _make_templates_parquet(tmp_path / "templates")
        feat = XgboostFeature(
            XgboostFeature.Inputs((Result(feature="upstream"),)),
            params={
                "templates": {"feature": "extract-labeled-templates"},
                "default_class": 0,
                "strategy": "one_vs_rest",
                "n_estimators": 10,
                "max_depth": 3,
            },
        )
        feat._templates = pd.read_parquet(templates_path)
        feat._feature_columns = [f"feat_{i}" for i in range(5)]

        feat.fit(InputStream(lambda: iter([]), n_entries=0))

        assert feat._model is not None
        assert isinstance(feat._model, list)
        assert len(feat._model) == 3

    def test_smote_fit_with_nan_rows(self, tmp_path: Path) -> None:
        """SMOTE synthesizes from the finite rows, and the rows holding NaN still train.

        XGBoost reads NaN as a missing value. SMOTE interpolates whole vectors
        and refuses NaN, so a labeled template set with NaN rows failed its fit.
        """
        templates_path = _make_templates_parquet(tmp_path / "templates")
        templates = pd.read_parquet(templates_path)
        templates.loc[[0, 60], "feat_4"] = np.nan
        templates.to_parquet(templates_path, index=False)
        feat = XgboostFeature(
            XgboostFeature.Inputs((Result(feature="upstream"),)),
            params={
                "templates": {"feature": "extract-labeled-templates"},
                "default_class": 0,
                "use_smote": True,
                "n_estimators": 10,
                "max_depth": 3,
            },
        )
        _ = feat.load_state(tmp_path / "run", {"templates": templates_path}, {})

        feat.fit(InputStream(lambda: iter([]), n_entries=0))
        feat.save_state(tmp_path / "run")

        bundle = joblib.load(tmp_path / "run" / "xgboost_model.joblib")
        assert isinstance(bundle["model"], XGBClassifier)
        assert bundle["classes"] == [0, 1, 2]

    def test_fit_with_evaluation(self, tmp_path: Path) -> None:
        """When test split is present, metrics should be computed."""
        templates_path = _make_templates_parquet(
            tmp_path / "templates", include_test=True
        )
        feat = XgboostFeature(
            XgboostFeature.Inputs((Result(feature="upstream"),)),
            params={
                "templates": {"feature": "extract-labeled-templates"},
                "default_class": 0,
                "n_estimators": 10,
                "max_depth": 3,
            },
        )
        feat._templates = pd.read_parquet(templates_path)
        feat._feature_columns = [f"feat_{i}" for i in range(5)]

        feat.fit(InputStream(lambda: iter([]), n_entries=0))

        assert feat._metrics is not None

    def test_save_load_round_trip(self, tmp_path: Path) -> None:
        templates_path = _make_templates_parquet(tmp_path / "templates")
        feat = XgboostFeature(
            XgboostFeature.Inputs((Result(feature="upstream"),)),
            params={
                "templates": {"feature": "extract-labeled-templates"},
                "default_class": 0,
                "n_estimators": 10,
            },
        )
        feat._templates = pd.read_parquet(templates_path)
        feat._feature_columns = [f"feat_{i}" for i in range(5)]
        feat.fit(InputStream(lambda: iter([]), n_entries=0))

        run_root = tmp_path / "run"
        feat.save_state(run_root)

        feat2 = XgboostFeature(
            XgboostFeature.Inputs((Result(feature="upstream"),)),
            params={
                "templates": {"feature": "extract-labeled-templates"},
                "default_class": 0,
            },
        )
        loaded = feat2.load_state(run_root, {}, {})
        assert loaded is True
        assert feat2._classes == [0, 1, 2]


class TestXgboostApply:
    def _fit_feature(self, tmp_path: Path, **params_override: object) -> XgboostFeature:
        """Helper: create and fit a feature for apply testing."""
        templates_path = _make_templates_parquet(
            tmp_path, n_per_class=50, include_test=False
        )
        base_params: dict[str, object] = {
            "templates": {"feature": "extract-labeled-templates"},
            "default_class": 0,
            "n_estimators": 10,
            "max_depth": 3,
        }
        base_params.update(params_override)
        feat = XgboostFeature(
            XgboostFeature.Inputs((Result(feature="upstream"),)),
            params=base_params,
        )
        feat._templates = pd.read_parquet(templates_path)
        feat._feature_columns = [f"feat_{i}" for i in range(5)]
        feat.fit(InputStream(lambda: iter([]), n_entries=0))
        return feat

    def test_apply_produces_predictions(self, tmp_path: Path) -> None:
        feat = self._fit_feature(tmp_path / "t")
        rng = np.random.default_rng(0)
        df = pd.DataFrame(
            {
                "frame": np.arange(20),
                "time": np.arange(20, dtype=float) / 30.0,
                "id": np.zeros(20, dtype=int),
                **{f"feat_{i}": rng.standard_normal(20) for i in range(5)},
            }
        )
        result = feat.apply(df)

        assert "predicted_label" in result.columns
        assert "frame" in result.columns
        for cls in [0, 1, 2]:
            assert f"prob_{cls}" in result.columns

    def test_apply_with_threshold(self, tmp_path: Path) -> None:
        feat = self._fit_feature(tmp_path / "t", decision_threshold=0.99)
        rng = np.random.default_rng(0)
        df = pd.DataFrame(
            {
                "frame": np.arange(20),
                "time": np.arange(20, dtype=float) / 30.0,
                "id": np.zeros(20, dtype=int),
                **{f"feat_{i}": rng.standard_normal(20) for i in range(5)},
            }
        )
        result = feat.apply(df)

        # With very high threshold, most predictions should fall back to default_class
        assert (result["predicted_label"] == 0).sum() > 0

    def test_apply_missing_columns_raises(self, tmp_path: Path) -> None:
        feat = self._fit_feature(tmp_path / "t")
        df = pd.DataFrame({"frame": [0, 1], "wrong_col": [1.0, 2.0]})
        with pytest.raises(ValueError, match="Missing required columns"):
            feat.apply(df)

    def test_apply_one_vs_rest(self, tmp_path: Path) -> None:
        feat = self._fit_feature(tmp_path / "t", strategy="one_vs_rest")
        rng = np.random.default_rng(0)
        df = pd.DataFrame(
            {
                "frame": np.arange(20),
                "time": np.arange(20, dtype=float) / 30.0,
                "id": np.zeros(20, dtype=int),
                **{f"feat_{i}": rng.standard_normal(20) for i in range(5)},
            }
        )
        result = feat.apply(df)

        assert "predicted_label" in result.columns
        for cls in [0, 1, 2]:
            assert f"prob_{cls}" in result.columns


class TestXgboostRowBound:
    """``max_rows_per_class`` keeps at most that many train rows of each class."""

    _PARAMS: dict[str, object] = {
        "templates": {"feature": "extract-labeled-templates"},
        "default_class": 0,
        "n_estimators": 5,
        "max_depth": 2,
    }

    def _feature(self, tmp_path: Path, **overrides: object) -> XgboostFeature:
        """A feature over templates of 40, 40 and 5 train rows, and 10 test rows each."""
        frame = pd.read_parquet(_make_templates_parquet(tmp_path / "templates"))
        rare = (frame["label"] == 2) & (frame["split"] == "train")
        frame = pd.concat([frame[~rare], frame[rare].head(5)], ignore_index=True)
        path = tmp_path / "templates" / "bounded.parquet"
        frame.to_parquet(path, index=False)
        feat = XgboostFeature(
            XgboostFeature.Inputs((Result(feature="upstream"),)),
            params={**self._PARAMS, **overrides},
        )
        _ = feat.load_state(tmp_path / "run", {"templates": path}, {})
        return feat

    @staticmethod
    def _fit(
        feat: XgboostFeature, monkeypatch: pytest.MonkeyPatch
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Fit and return the rows and labels of every fit."""
        seen: list[tuple[np.ndarray, np.ndarray]] = []
        original = getattr(XgboostFeature, "_fit_rows")

        def spy(
            self: XgboostFeature,
            x: np.ndarray,
            y: np.ndarray,
            classes: list[int] | None = None,
        ) -> object:
            seen.append((x.copy(), y.copy()))
            return original(self, x, y, classes)

        monkeypatch.setattr(XgboostFeature, "_fit_rows", spy)
        feat.fit(InputStream(lambda: iter([]), n_entries=0))
        return seen

    @staticmethod
    def _record_memory_checks(
        monkeypatch: pytest.MonkeyPatch,
    ) -> list[tuple[str, str]]:
        """Replace the headroom check with one that records its description and remedy."""
        seen: list[tuple[str, str]] = []

        def record(estimate: int, name: str, what: str, remedy: str) -> None:
            seen.append((what, remedy))

        monkeypatch.setattr(
            "mosaic.behavior.feature_library.xgboost_feature.check_memory_headroom",
            record,
        )
        return seen

    def test_default_is_unset_and_leaves_the_identity(self) -> None:
        params = XgboostFeature.Params.from_overrides(dict(self._PARAMS))
        assert params.max_rows_per_class is None
        assert "max_rows_per_class" not in params.identity_dump()

    def test_a_set_bound_enters_the_identity(self) -> None:
        low = XgboostFeature.Params.from_overrides(
            {**self._PARAMS, "max_rows_per_class": 10}
        )
        high = XgboostFeature.Params.from_overrides(
            {**self._PARAMS, "max_rows_per_class": 20}
        )
        assert low.identity_dump()["max_rows_per_class"] == 10
        assert low.identity_dump() != high.identity_dump()

    def test_a_bound_below_one_is_refused(self) -> None:
        with pytest.raises(ValueError, match="max_rows_per_class"):
            XgboostFeature.Params.from_overrides(
                {**self._PARAMS, "max_rows_per_class": 0}
            )

    def test_the_cut_class_shrinks_and_the_rare_class_stays_whole(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        feat = self._feature(tmp_path, max_rows_per_class=12)

        seen = self._fit(feat, monkeypatch)

        assert np.bincount(seen[-1][1]).tolist() == [12, 12, 5]

    def test_unset_fits_every_train_row(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen = self._fit(self._feature(tmp_path), monkeypatch)

        assert np.bincount(seen[-1][1]).tolist() == [40, 40, 5]

    def test_the_kept_rows_follow_the_seed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def kept(seed: int) -> list[float]:
            feat = self._feature(
                tmp_path / str(seed), max_rows_per_class=12, random_state=seed
            )
            return self._fit(feat, monkeypatch)[-1][0][:, 0].tolist()

        assert kept(1) == kept(1)
        assert kept(1) != kept(2)

    def test_the_memory_check_reads_the_bounded_count(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        checks = self._record_memory_checks(monkeypatch)
        feat = self._feature(tmp_path, max_rows_per_class=12)

        feat.fit(InputStream(lambda: iter([]), n_entries=0))

        assert len(checks) == 1
        assert "on 29 rows of 5 columns" in checks[0][0]

    def test_the_memory_refusal_names_the_bound(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        checks = self._record_memory_checks(monkeypatch)
        feat = self._feature(tmp_path)

        feat.fit(InputStream(lambda: iter([]), n_entries=0))

        assert "max_rows_per_class" in checks[0][1]

    def test_the_report_records_the_bound_and_the_rows_kept(
        self, tmp_path: Path
    ) -> None:
        feat = self._feature(tmp_path, max_rows_per_class=12)
        feat.fit(InputStream(lambda: iter([]), n_entries=0))

        feat.save_state(tmp_path / "run")

        report = json.loads((tmp_path / "run" / "reports.json").read_text())
        assert report["train_rows"] == {
            "max_rows_per_class": 12,
            "rows": {
                "0": {"available": 40, "kept": 12},
                "1": {"available": 40, "kept": 12},
                "2": {"available": 5, "kept": 5},
            },
        }
        assert {"0", "1", "2"} <= set(report)
        summary = pd.read_csv(tmp_path / "run" / "summary.csv", index_col=0)
        assert "train_rows" not in summary.index

    def test_an_unset_bound_leaves_the_report_as_it_was(self, tmp_path: Path) -> None:
        feat = self._feature(tmp_path)
        feat.fit(InputStream(lambda: iter([]), n_entries=0))

        feat.save_state(tmp_path / "run")

        report = json.loads((tmp_path / "run" / "reports.json").read_text())
        assert "train_rows" not in report

    def test_the_folds_are_planned_on_the_kept_rows(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        feat = self._feature(tmp_path, max_rows_per_class=12, cv_folds=2)
        planned: list[int] = []

        def stop(self: XgboostFeature, train: pd.DataFrame, labels: np.ndarray) -> None:
            planned.append(len(train))
            assert len(labels) == len(train)
            msg = "planned"
            raise RuntimeError(msg)

        monkeypatch.setattr(XgboostFeature, "_plan_folds", stop)
        with pytest.raises(RuntimeError, match="planned"):
            feat.fit(InputStream(lambda: iter([]), n_entries=0))

        assert planned == [12 + 12 + 5]
