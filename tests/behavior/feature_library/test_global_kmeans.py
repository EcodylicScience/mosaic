"""Tests for GlobalKMeansClustering feature."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from sklearn.cluster import KMeans

from mosaic.behavior.feature_library.global_kmeans import (
    CumlNotInstalled,
    GlobalKMeansClustering,
    KMeansModelBundle,
)
from mosaic.core.pipeline.types import InputStream
from tests.helpers import (
    load_results_after_each_failed_write,
    make_sequence_df,
    make_templates,
    write_templates,
)


_TEMPLATES_PARAMS: dict[str, object] = {
    "templates": {"feature": "extract-templates", "pattern": "templates.parquet"},
    "k": 5,
}
"""A reference to the templates that :func:`write_templates` writes."""


def _make_feature(
    params: dict[str, object] | None = None,
) -> GlobalKMeansClustering:
    inputs = GlobalKMeansClustering.Inputs(())
    return GlobalKMeansClustering(inputs=inputs, params=params)


def _fit_feature(
    tmp_path: Path,
    n_templates: int = 200,
    k: int = 5,
    nan_rows: tuple[int, ...] = (),
) -> GlobalKMeansClustering:
    """Create, load, and fit a GlobalKMeansClustering feature."""
    templates = make_templates(n_templates, 5, nan_rows=nan_rows)
    template_path = write_templates(tmp_path, templates)

    feat = _make_feature(
        params={
            "templates": {
                "feature": "extract-templates",
                "pattern": "templates.parquet",
            },
            "k": k,
            "n_init": 1,
            "max_iter": 10,
        }
    )
    feat.load_state(
        tmp_path / "run",
        {"templates": template_path},
        {},
    )
    feat.fit(lambda: iter([]))
    return feat


@pytest.mark.parametrize(
    ("params", "rows"),
    [
        ({"templates": _TEMPLATES_PARAMS["templates"]}, 100),
        (_TEMPLATES_PARAMS, 5),
        ({"model": {"run_id": "0.5-fit"}}, None),
        ({"model": {"run_id": "0.5-fit"}, "k": 5}, None),
    ],
    ids=["default-k", "k", "model", "model-and-k"],
)
def test_the_fewest_template_rows_are_k_where_the_step_fits(
    params: dict[str, object], rows: int | None
) -> None:
    need = _make_feature(params=params).fewest_template_rows()

    if rows is None:
        assert need is None
    else:
        assert need is not None
        assert (need.rows, need.field) == (rows, "k")


class TestSaveState:
    def test_the_model_is_published_last(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        feat = _fit_feature(tmp_path)

        published, loaded = load_results_after_each_failed_write(
            monkeypatch,
            tmp_path / "saves",
            feat.save_state,
            lambda root: _make_feature(params=_TEMPLATES_PARAMS).load_state(
                root, {}, {}
            ),
        )

        assert published[-1] == "model.joblib"
        assert set(published) == {
            "model.joblib",
            "cluster_centers.npz",
            "artifact_labels.npz",
            "cluster_sizes.parquet",
        }
        assert loaded == dict.fromkeys(published, False)


class TestFitAndSave:
    def test_fit_produces_model_and_artifacts(self, tmp_path: Path) -> None:
        feat = _fit_feature(tmp_path)
        feat.save_state(tmp_path / "run")

        assert (tmp_path / "run" / "model.joblib").exists()
        assert (tmp_path / "run" / "cluster_centers.npz").exists()
        assert (tmp_path / "run" / "cluster_sizes.parquet").exists()

    def test_model_bundle_contents(self, tmp_path: Path) -> None:
        feat = _fit_feature(tmp_path, k=5)
        feat.save_state(tmp_path / "run")

        bundle = joblib.load(tmp_path / "run" / "model.joblib")
        assert "kmeans" in bundle
        assert "feature_columns" in bundle
        assert "version" in bundle
        assert bundle["feature_columns"] == [f"feat_{i}" for i in range(5)]
        assert bundle["version"] == "0.5"

    def test_cluster_centers_shape(self, tmp_path: Path) -> None:
        feat = _fit_feature(tmp_path, k=5)
        feat.save_state(tmp_path / "run")

        data = np.load(tmp_path / "run" / "cluster_centers.npz")
        assert data["centers"].shape == (5, 5)

    def test_cluster_sizes_sum(self, tmp_path: Path) -> None:
        feat = _fit_feature(tmp_path, n_templates=200, k=5)
        feat.save_state(tmp_path / "run")

        sizes = pd.read_parquet(tmp_path / "run" / "cluster_sizes.parquet")
        assert sizes["count"].sum() == 200

    def test_fit_skips_templates_with_nan(self, tmp_path: Path) -> None:
        """A template set with NaN rows fits on its finite rows, which apply assigns."""
        feat = _fit_feature(tmp_path, n_templates=200, k=5, nan_rows=(0, 7, 199))
        feat.save_state(tmp_path / "run")

        sizes = pd.read_parquet(tmp_path / "run" / "cluster_sizes.parquet")
        assert sizes["count"].sum() == 197

    def test_fit_counts_only_finite_templates_against_k(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="finite templates"):
            _ = _fit_feature(tmp_path, n_templates=6, k=5, nan_rows=(0, 1))

    def test_fit_raises_without_templates(self) -> None:
        feat = _make_feature(
            params={
                "templates": {
                    "feature": "extract-templates",
                    "pattern": "templates.parquet",
                },
            }
        )
        with pytest.raises(RuntimeError, match="No templates"):
            feat.fit(lambda: iter([]))


class TestApply:
    def test_apply_assigns_cluster_column(self, tmp_path: Path) -> None:
        feat = _fit_feature(tmp_path, k=5)

        df = make_sequence_df(30, 5)
        result = feat.apply(df)

        assert "cluster" in result.columns
        assert result.shape[0] == 30
        assert result["cluster"].between(0, 4).all()

    def test_apply_preserves_metadata(self, tmp_path: Path) -> None:
        feat = _fit_feature(tmp_path, k=5)

        df = make_sequence_df(20, 5)
        result = feat.apply(df)

        pd.testing.assert_series_equal(result["frame"], df["frame"], check_names=False)
        pd.testing.assert_series_equal(
            result["sequence"], df["sequence"], check_names=False
        )
        pd.testing.assert_series_equal(result["group"], df["group"], check_names=False)

    def test_apply_keeps_bookkeeping_columns(self, tmp_path: Path) -> None:
        """``nn_id`` is kept unfitted beside ``fps``, as ``NON_PAYLOAD_KEPT`` says."""
        feat = _fit_feature(tmp_path, k=5)

        df = make_sequence_df(20, 5)
        df["fps"] = 30.0
        df["nn_id"] = np.arange(20) % 3
        result = feat.apply(df)

        pd.testing.assert_series_equal(result["fps"], df["fps"], check_names=False)
        pd.testing.assert_series_equal(result["nn_id"], df["nn_id"], check_names=False)

    def test_apply_removes_feature_columns(self, tmp_path: Path) -> None:
        feat = _fit_feature(tmp_path, k=5)

        df = make_sequence_df(20, 5)
        result = feat.apply(df)

        for i in range(5):
            assert f"feat_{i}" not in result.columns

    def test_apply_handles_nan(self, tmp_path: Path) -> None:
        feat = _fit_feature(tmp_path, k=5)

        df = make_sequence_df(20, 5)
        df.iloc[5, df.columns.get_loc("feat_0")] = np.nan
        result = feat.apply(df)

        # NaN row should be dropped
        assert result.shape[0] == 19

    def test_apply_raises_before_fit(self) -> None:
        feat = _make_feature(
            params={
                "templates": {
                    "feature": "extract-templates",
                    "pattern": "templates.parquet",
                },
            }
        )
        df = make_sequence_df(10, 5)
        with pytest.raises(RuntimeError, match="not fitted"):
            feat.apply(df)


class TestSaveLoadRoundTrip:
    def test_round_trip(self, tmp_path: Path) -> None:
        feat1 = _fit_feature(tmp_path, k=5)
        feat1.save_state(tmp_path / "run")

        feat2 = _make_feature(
            params={
                "templates": {
                    "feature": "extract-templates",
                    "pattern": "templates.parquet",
                },
                "k": 5,
            }
        )
        loaded = feat2.load_state(tmp_path / "run", {}, {})
        assert loaded is True

        df = make_sequence_df(30, 5)
        result1 = feat1.apply(df)
        result2 = feat2.apply(df)
        pd.testing.assert_frame_equal(result1, result2)

    def test_load_state_returns_false_when_missing(self, tmp_path: Path) -> None:
        feat = _make_feature(
            params={
                "templates": {
                    "feature": "extract-templates",
                    "pattern": "templates.parquet",
                },
            }
        )
        assert feat.load_state(tmp_path, {}, {}) is False


_NO_INPUTS = InputStream(lambda: iter([]), 0)
"""A fit stream with no entries, for a feature that fits on its templates."""


def _install_fake_cuml(monkeypatch: pytest.MonkeyPatch) -> type[KMeans]:
    """Make ``from cuml.cluster import KMeans`` import a scikit-learn stand-in."""

    class FakeCumlKMeans(KMeans):
        """Stands in for cuML's estimator on a machine without a GPU."""

    package = types.ModuleType("cuml")
    cluster = types.ModuleType("cuml.cluster")
    FakeCumlKMeans.__module__ = "cuml.cluster"
    FakeCumlKMeans.__qualname__ = "KMeans"
    cluster.__dict__["KMeans"] = FakeCumlKMeans
    package.__dict__["cluster"] = cluster
    monkeypatch.setitem(sys.modules, "cuml", package)
    monkeypatch.setitem(sys.modules, "cuml.cluster", cluster)
    return FakeCumlKMeans


def _block_cuml(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``import cuml`` raise ``ImportError``, as on a machine without it."""
    monkeypatch.setitem(sys.modules, "cuml", None)
    monkeypatch.setitem(sys.modules, "cuml.cluster", None)


def _templates_feature(device: str, tmp_path: Path) -> GlobalKMeansClustering:
    """A feature set to fit a small model on templates written under tmp_path."""
    path = write_templates(tmp_path, make_templates(200, 5))
    feature = _make_feature(
        params={**_TEMPLATES_PARAMS, "n_init": 1, "max_iter": 10, "device": device}
    )
    assert feature.load_state(tmp_path / "unfitted", {"templates": path}, {}) is False
    return feature


def _fitted_cpu_run_root(tmp_path: Path) -> Path:
    feat = _fit_feature(tmp_path)
    run_root = tmp_path / "cpu-run"
    feat.save_state(run_root)
    return run_root


class TestDeviceParam:
    @pytest.mark.parametrize("device", ["gpu", "cuda:0", "CUDA", ""])
    def test_a_device_other_than_cpu_or_cuda_is_refused(self, device: str) -> None:
        with pytest.raises(ValidationError, match="device"):
            _ = GlobalKMeansClustering.Params.from_overrides(
                {**_TEMPLATES_PARAMS, "device": device}
            )

    @pytest.mark.parametrize("device", ["cpu", "cuda"])
    def test_cpu_and_cuda_are_accepted(self, device: str) -> None:
        params = GlobalKMeansClustering.Params.from_overrides(
            {**_TEMPLATES_PARAMS, "device": device}
        )
        assert params.device == device

    def test_the_description_says_cuda_requires_cuml_and_does_not_fall_back(
        self,
    ) -> None:
        schema = GlobalKMeansClustering.Params.model_json_schema()
        description = schema["properties"]["device"]["description"]
        assert "requires cuML" in description
        assert "falling back" not in description


class TestCudaWithoutCuml:
    def test_fit_refuses_before_fitting(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _block_cuml(monkeypatch)
        feat = _templates_feature("cuda", tmp_path)

        with pytest.raises(CumlNotInstalled, match="cuML") as raised:
            feat.fit(_NO_INPUTS)

        assert "docs/installation.md" in str(raised.value)
        assert isinstance(raised.value, ImportError)
        feat.save_state(tmp_path / "after")
        assert not (tmp_path / "after" / "model.joblib").exists()

    def test_nothing_is_printed_to_stderr(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        _block_cuml(monkeypatch)
        feat = _templates_feature("cuda", tmp_path)

        with pytest.raises(CumlNotInstalled):
            feat.fit(_NO_INPUTS)

        assert capsys.readouterr().err == ""


class TestImplementationRecord:
    def test_a_cpu_fit_records_scikit_learn(self, tmp_path: Path) -> None:
        run_root = _fitted_cpu_run_root(tmp_path)

        bundle: KMeansModelBundle = joblib.load(run_root / "model.joblib")

        assert bundle.get("implementation") == "scikit-learn"

    def test_a_cuda_fit_records_cuml(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = _install_fake_cuml(monkeypatch)
        feat = _templates_feature("cuda", tmp_path)
        feat.fit(_NO_INPUTS)
        feat.save_state(tmp_path / "cuda-run")

        bundle: KMeansModelBundle = joblib.load(tmp_path / "cuda-run" / "model.joblib")

        assert bundle.get("implementation") == "cuml"
        assert type(bundle["kmeans"]) is fake


class TestCachedBundleMustMatchDevice:
    def test_a_cuda_run_refuses_a_cached_scikit_learn_fit(self, tmp_path: Path) -> None:
        run_root = _fitted_cpu_run_root(tmp_path)
        feat = _make_feature(params={**_TEMPLATES_PARAMS, "device": "cuda"})

        with pytest.raises(ValueError, match="scikit-learn") as raised:
            _ = feat.load_state(run_root, {}, {})

        message = str(raised.value)
        assert "cuML" in message
        assert str(run_root / "model.joblib") in message

    def test_a_cuda_run_refuses_a_legacy_bundle_that_holds_scikit_learn(
        self, tmp_path: Path
    ) -> None:
        run_root = _fitted_cpu_run_root(tmp_path)
        bundle = joblib.load(run_root / "model.joblib")
        del bundle["implementation"]
        joblib.dump(bundle, run_root / "model.joblib")
        feat = _make_feature(params={**_TEMPLATES_PARAMS, "device": "cuda"})

        with pytest.raises(ValueError, match="scikit-learn"):
            _ = feat.load_state(run_root, {}, {})

    def test_a_cpu_run_loads_its_cached_fit(self, tmp_path: Path) -> None:
        run_root = _fitted_cpu_run_root(tmp_path)
        feat = _make_feature(params=_TEMPLATES_PARAMS)

        assert feat.load_state(run_root, {}, {}) is True

    def test_a_cuda_run_loads_its_own_cached_fit(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _ = _install_fake_cuml(monkeypatch)
        fitted = _templates_feature("cuda", tmp_path)
        fitted.fit(_NO_INPUTS)
        fitted.save_state(tmp_path / "cuda-run")
        feat = _make_feature(params={**_TEMPLATES_PARAMS, "device": "cuda"})

        assert feat.load_state(tmp_path / "cuda-run", {}, {}) is True


class TestNamedModelMustMatchDevice:
    _MODEL: dict[str, object] = {
        "feature": "global-kmeans",
        "run_id": "0.5-aaaaaaaaaa",
    }

    def test_a_cuda_run_refuses_a_named_scikit_learn_model(
        self, tmp_path: Path
    ) -> None:
        run_root = _fitted_cpu_run_root(tmp_path)
        feat = _make_feature(params={"model": self._MODEL, "device": "cuda"})

        with pytest.raises(ValueError, match="scikit-learn"):
            _ = feat.load_state(
                tmp_path / "apply", {"model": run_root / "model.joblib"}, {}
            )

    def test_a_cpu_run_applies_a_named_scikit_learn_model(self, tmp_path: Path) -> None:
        run_root = _fitted_cpu_run_root(tmp_path)
        feat = _make_feature(params={"model": self._MODEL})

        assert feat.load_state(
            tmp_path / "apply", {"model": run_root / "model.joblib"}, {}
        )
