"""Tests for GlobalTSNE feature."""

from __future__ import annotations

import json
from pathlib import Path
from typing import ClassVar

import joblib
import numpy as np
import pandas as pd
import pytest

from mosaic.behavior.feature_library.extract_templates import ExtractTemplates
from mosaic.behavior.feature_library.global_tsne import GlobalTSNE, TSNEMapConfig
from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.core.dataset import Dataset
from mosaic.core.helpers import make_entry_key
from mosaic.core.pipeline.index import feature_run_root
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.types import InputStream, Result
from mosaic.core.scope import Scope
from tests.helpers import (
    add_moving_tracks,
    copy_dataset,
    make_dataset,
    make_sequence_df,
    make_templates,
    run_id_digest,
    write_templates,
)


def _make_feature(
    params: dict[str, object] | None = None,
) -> GlobalTSNE:
    inputs = GlobalTSNE.Inputs(())
    return GlobalTSNE(inputs=inputs, params=params)


def _fit_feature(
    tmp_path: Path,
    n_templates: int = 100,
    nan_rows: tuple[int, ...] = (),
    n_jobs: int = 1,
    n_features: int = 5,
    perplexity: int = 10,
    iters: int = 1,
) -> GlobalTSNE:
    """Create, load, and fit a GlobalTSNE feature."""
    templates = make_templates(n_templates, n_features, nan_rows=nan_rows)
    template_path = write_templates(tmp_path, templates)

    feat = _make_feature(
        params={
            "templates": {
                "feature": "extract-templates",
                "pattern": "templates.parquet",
            },
            "perplexity": perplexity,
            "n_jobs": n_jobs,
            "fit": {"exaggeration_iters": iters, "iters": iters},
            "mapping": {"iters": 1},
        }
    )
    feat.load_state(
        tmp_path / "run",
        {"templates": template_path},
        {},
    )
    feat.fit(lambda: iter([]))
    return feat


class TestFitAndSave:
    def test_fit_produces_embedding(self, tmp_path: Path) -> None:
        feat = _fit_feature(tmp_path)
        feat.save_state(tmp_path / "run")

        assert (tmp_path / "run" / "embedding.joblib").exists()
        assert (tmp_path / "run" / "global_tsne_templates.npz").exists()

    def test_model_bundle_contents(self, tmp_path: Path) -> None:
        feat = _fit_feature(tmp_path)
        feat.save_state(tmp_path / "run")

        bundle = joblib.load(tmp_path / "run" / "embedding.joblib")
        assert "embedding" in bundle
        assert "feature_columns" in bundle
        assert "version" in bundle
        assert bundle["feature_columns"] == [f"feat_{i}" for i in range(5)]
        assert bundle["version"] == "0.7"

    def test_template_coords_shape(self, tmp_path: Path) -> None:
        feat = _fit_feature(tmp_path, n_templates=80)
        feat.save_state(tmp_path / "run")

        data = np.load(tmp_path / "run" / "global_tsne_templates.npz")
        assert data["Y"].shape == (80, 2)

    def test_fit_skips_templates_with_nan(self, tmp_path: Path) -> None:
        """A template set with NaN rows fits on its finite rows, which apply maps."""
        feat = _fit_feature(tmp_path, n_templates=100, nan_rows=(0, 7, 99))
        feat.save_state(tmp_path / "run")

        data = np.load(tmp_path / "run" / "global_tsne_templates.npz")
        assert data["Y"].shape == (97, 2)
        assert np.isfinite(data["Y"]).all()

    def test_fit_raises_without_templates(self) -> None:
        feat = _make_feature(
            params={
                "templates": {
                    "feature": "extract-templates",
                    "pattern": "templates.parquet",
                },
                "perplexity": 10,
            }
        )
        with pytest.raises(RuntimeError, match="No templates"):
            feat.fit(lambda: iter([]))


class TestThreadCount:
    """`n_jobs` sets throughput only, so it leaves the run id and the map alone."""

    def test_n_jobs_is_not_part_of_the_run_id(self) -> None:
        templates = {"feature": "extract-templates", "pattern": "templates.parquet"}
        one = _make_feature(params={"templates": templates, "n_jobs": 1}).params
        four = _make_feature(params={"templates": templates, "n_jobs": 4}).params

        assert "n_jobs" not in one.identity_dump()
        assert one.model_dump()["n_jobs"] == 1
        assert run_id_digest(one) == run_id_digest(four)

    def test_n_jobs_leaves_the_fitted_embedding_unchanged(self, tmp_path: Path) -> None:
        """Annoy builds a different neighbor graph for each thread count it is given."""
        fits: dict[int, np.ndarray] = {}
        for n_jobs in (1, 4):
            run = tmp_path / f"jobs{n_jobs}"
            run.mkdir()
            feat = _fit_feature(
                run,
                n_templates=2000,
                n_features=12,
                perplexity=50,
                iters=50,
                n_jobs=n_jobs,
            )
            feat.save_state(run / "run")
            coords = np.load(run / "run" / "global_tsne_templates.npz")["Y"]
            fits[n_jobs] = np.asarray(coords, dtype=np.float64)

        extent = float(np.ptp(fits[1]))
        np.testing.assert_allclose(fits[1], fits[4], atol=1e-6 * extent)


class TestApply:
    def test_apply_produces_tsne_columns(self, tmp_path: Path) -> None:
        feat = _fit_feature(tmp_path)

        df = make_sequence_df(30, 5)
        result = feat.apply(df)

        assert "tsne_x" in result.columns
        assert "tsne_y" in result.columns
        assert result.shape[0] == 30

    def test_apply_preserves_metadata(self, tmp_path: Path) -> None:
        feat = _fit_feature(tmp_path)

        df = make_sequence_df(20, 5)
        result = feat.apply(df)

        pd.testing.assert_series_equal(result["frame"], df["frame"])
        pd.testing.assert_series_equal(result["sequence"], df["sequence"])
        pd.testing.assert_series_equal(result["group"], df["group"])

    def test_apply_removes_feature_columns(self, tmp_path: Path) -> None:
        feat = _fit_feature(tmp_path)

        df = make_sequence_df(20, 5)
        result = feat.apply(df)

        for i in range(5):
            assert f"feat_{i}" not in result.columns

    def test_apply_handles_nan(self, tmp_path: Path) -> None:
        feat = _fit_feature(tmp_path)

        df = make_sequence_df(20, 5)
        df.iloc[5, df.columns.get_loc("feat_0")] = np.nan
        result = feat.apply(df)

        assert np.isnan(result["tsne_x"].iloc[5])
        assert np.isnan(result["tsne_y"].iloc[5])
        assert not np.isnan(result["tsne_x"].iloc[0])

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
        with pytest.raises(RuntimeError, match="Not fitted"):
            feat.apply(df)


class TestSaveLoadRoundTrip:
    def test_round_trip(self, tmp_path: Path) -> None:
        feat1 = _fit_feature(tmp_path)
        feat1.save_state(tmp_path / "run")

        feat2 = _make_feature(
            params={
                "templates": {
                    "feature": "extract-templates",
                    "pattern": "templates.parquet",
                },
                "perplexity": 10,
                "n_jobs": 1,
                "mapping": {"iters": 1},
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


# --- One mapping frame ---

_CENTERS = np.array(
    [
        [8.0, 8.0, 8.0, 8.0, 8.0],
        [20.0, 8.0, 8.0, 8.0, 8.0],
        [8.0, 20.0, 8.0, 8.0, 8.0],
    ]
)

_TEMPLATES_REF = {"feature": "extract-templates", "pattern": "templates.parquet"}


def _grouped_rows(n_rows: int, seed: int) -> np.ndarray:
    """Feature vectors in three separated groups away from the origin."""
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, len(_CENTERS), size=n_rows)
    return _CENTERS[labels] + rng.standard_normal((n_rows, _CENTERS.shape[1]))


def _grouped_sequence(seed: int, n_rows: int = 60) -> pd.DataFrame:
    df = make_sequence_df(n_rows, _CENTERS.shape[1])
    df[[f"feat_{i}" for i in range(_CENTERS.shape[1])]] = _grouped_rows(n_rows, seed)
    return df


def _map_params(
    *, knn_method: str = "annoy", chunk_size: int = 50_000
) -> dict[str, object]:
    return {
        "templates": _TEMPLATES_REF,
        "perplexity": 10,
        "n_jobs": 1,
        "knn_method": knn_method,
        "fit": {"exaggeration_iters": 50, "iters": 50},
        "mapping": {"iters": 20, "chunk_size": chunk_size},
    }


def _fit_grouped(tmp_path: Path, *, knn_method: str = "annoy") -> GlobalTSNE:
    """Fit on grouped templates and save the fit under ``tmp_path / "run"``."""
    columns = [f"feat_{i}" for i in range(_CENTERS.shape[1])]
    templates = pd.DataFrame(_grouped_rows(150, seed=1), columns=columns)
    path = write_templates(tmp_path, templates)
    feat = _make_feature(params=_map_params(knn_method=knn_method))
    _ = feat.load_state(tmp_path / "run", {"templates": path}, {})
    feat.fit(InputStream(lambda: iter([]), n_entries=0))
    feat.save_state(tmp_path / "run")
    return feat


def _loaded(
    run_root: Path, *, knn_method: str = "annoy", chunk_size: int = 50_000
) -> GlobalTSNE:
    feat = _make_feature(
        params=_map_params(knn_method=knn_method, chunk_size=chunk_size)
    )
    assert feat.load_state(run_root, {}, {}) is True
    return feat


def _write_bundle_without_grid(fitted: Path, legacy: Path) -> None:
    """Save the fit of *fitted* in the form 0.6 left: off-center, with no grid."""
    bundle = joblib.load(fitted / "embedding.joblib")
    embedding = bundle["embedding"]
    embedding += 7.0
    embedding.interp_coeffs = None
    embedding.box_x_lower_bounds = None
    embedding.box_y_lower_bounds = None
    bundle["version"] = "0.6"
    legacy.mkdir()
    np.savez(legacy / "global_tsne_templates.npz", Y=np.asarray(embedding))
    _ = joblib.dump(bundle, legacy / "embedding.joblib")


class TestMappingOrder:
    """A row's coordinates do not depend on what the object mapped before it.

    Version 0.6 placed the first chunk an object mapped before openTSNE centered
    the embedding and every later chunk after it. The sizes below are what 0.6
    gave on this data, on a map about 30 units wide.
    """

    def test_order_of_sequences_does_not_move_a_sequence(self, tmp_path: Path) -> None:
        """Under 0.6 a sequence mapped second differed by 1.8 units."""
        _ = _fit_grouped(tmp_path)
        seq_a, seq_b = _grouped_sequence(2), _grouped_sequence(3)

        first = _loaded(tmp_path / "run").apply(seq_a)
        other = _loaded(tmp_path / "run")
        _ = other.apply(seq_b)
        after = other.apply(seq_a)
        twice = other.apply(seq_a)

        pd.testing.assert_frame_equal(after, first, check_exact=True)
        pd.testing.assert_frame_equal(twice, first, check_exact=True)

    def test_chunk_size_does_not_move_rows_with_annoy(self, tmp_path: Path) -> None:
        """Under 0.6 chunks of 7 rows differed from one chunk by 1.8 units."""
        _ = _fit_grouped(tmp_path)
        seq = _grouped_sequence(2)

        whole = _loaded(tmp_path / "run").apply(seq)
        chunked = _loaded(tmp_path / "run", chunk_size=7).apply(seq)

        pd.testing.assert_frame_equal(chunked, whole, check_exact=True)

    def test_chunk_size_barely_moves_rows_with_faiss(self, tmp_path: Path) -> None:
        """The release of faiss picks its search by the number of rows in a chunk.

        Under 0.6 the two chunk sizes differed by 4.5 units.
        """
        _ = pytest.importorskip("faiss")
        _ = _fit_grouped(tmp_path, knn_method="faiss")
        seq = _grouped_sequence(2)

        whole = _loaded(tmp_path / "run", knn_method="faiss").apply(seq)
        chunked = _loaded(tmp_path / "run", knn_method="faiss", chunk_size=7).apply(seq)

        np.testing.assert_allclose(
            chunked[["tsne_x", "tsne_y"]], whole[["tsne_x", "tsne_y"]], atol=1e-2
        )

    def test_the_fitted_object_maps_as_one_that_loads_its_bundle(
        self, tmp_path: Path
    ) -> None:
        """Under 0.6 the second map of the fitted object differed by 1.8 units."""
        fitted = _fit_grouped(tmp_path)
        seq_a, seq_b = _grouped_sequence(2), _grouped_sequence(3)

        _ = fitted.apply(seq_b)
        from_fitted = fitted.apply(seq_a)
        from_loaded = _loaded(tmp_path / "run").apply(seq_a)

        pd.testing.assert_frame_equal(from_loaded, from_fitted, check_exact=True)

    def test_saved_template_coordinates_are_in_the_mapping_frame(
        self, tmp_path: Path
    ) -> None:
        """Under 0.6 the saved coordinates were off by 2.6 units."""
        fitted = _fit_grouped(tmp_path)

        _ = fitted.apply(_grouped_sequence(2))
        fitted.save_state(tmp_path / "after")

        saved = np.load(tmp_path / "run" / "global_tsne_templates.npz")["Y"]
        mapped = np.load(tmp_path / "after" / "global_tsne_templates.npz")["Y"]
        np.testing.assert_array_equal(saved, mapped)

    @pytest.mark.parametrize("source", ["cache", "model"])
    def test_a_bundle_without_a_grid_maps_in_one_frame(
        self, tmp_path: Path, source: str
    ) -> None:
        """Loaded as 0.6 loaded it, the two orders differ by 8.9 units."""
        _ = _fit_grouped(tmp_path)
        legacy = tmp_path / "legacy"
        _write_bundle_without_grid(tmp_path / "run", legacy)
        before = {p.name: p.read_bytes() for p in legacy.iterdir()}
        seq_a, seq_b = _grouped_sequence(2), _grouped_sequence(3)

        def load() -> GlobalTSNE:
            if source == "cache":
                return _loaded(legacy)
            params = _map_params()
            del params["templates"]
            params["model"] = {"feature": "global-tsne", "run_id": "0.6-aaaaaaaaaa"}
            feat = _make_feature(params=params)
            paths = {"model": legacy / "embedding.joblib"}
            assert feat.load_state(tmp_path / "empty", paths, {}) is True
            return feat

        first = load().apply(seq_a)
        other = load()
        _ = other.apply(seq_b)

        pd.testing.assert_frame_equal(other.apply(seq_a), first, check_exact=True)
        assert {p.name: p.read_bytes() for p in legacy.iterdir()} == before


class TestRunOrder:
    """Extending a run maps each sequence as a run over all of them does."""

    _VARIANT = "trex.0.1-aaaaaaaaaa"
    _SEQUENCES = ("s1", "s2", "s3")

    def _feature(self, speeds: Result, templates: Result) -> GlobalTSNE:
        return GlobalTSNE(
            GlobalTSNE.Inputs((speeds,)),
            params={
                "templates": ExtractTemplates.TemplatesArtifact().from_result(
                    templates
                ),
                "perplexity": 10,
                "n_jobs": 1,
                "fit": {"exaggeration_iters": 50, "iters": 50},
                "mapping": {"iters": 20, "chunk_size": 13},
            },
        )

    def _prepared(self, path: Path) -> tuple[Dataset, Result, Result]:
        ds = make_dataset(path)
        add_moving_tracks(ds, self._VARIANT, *self._SEQUENCES)
        speeds = run_feature(ds, SpeedAngvel())
        templates = run_feature(
            ds,
            ExtractTemplates(
                ExtractTemplates.Inputs((speeds,)), params={"n_templates": 100}
            ),
        )
        return ds, speeds, templates

    def _coords(self, ds: Dataset, result: Result) -> dict[str, pd.DataFrame]:
        assert result.run_id is not None
        root = feature_run_root(ds, result.feature, result.run_id)
        return {
            name: pd.read_parquet(root / f"{make_entry_key('', name)}.parquet")
            for name in self._SEQUENCES
        }

    def test_a_run_extended_to_all_equals_a_run_over_all(self, tmp_path: Path) -> None:
        """Under 0.6 the second sequence differed by 0.08 units."""
        extended, speeds, templates = self._prepared(tmp_path / "extended")
        whole = copy_dataset(extended, tmp_path / "whole")

        _ = run_feature(
            extended,
            self._feature(speeds, templates),
            scope=Scope(entries=[("", "s1")]),
        )
        in_two = run_feature(extended, self._feature(speeds, templates))
        at_once = run_feature(whole, self._feature(speeds, templates))

        assert in_two.run_id == at_once.run_id
        first, second = self._coords(extended, in_two), self._coords(whole, at_once)
        for name in self._SEQUENCES:
            pd.testing.assert_frame_equal(first[name], second[name], check_exact=True)

    def test_chunk_size_is_recorded_in_params_json(self, tmp_path: Path) -> None:
        ds, speeds, templates = self._prepared(tmp_path / "recorded")
        result = run_feature(ds, self._feature(speeds, templates))

        assert result.run_id is not None
        root = feature_run_root(ds, result.feature, result.run_id)
        recorded = json.loads((root / "params.json").read_text())
        assert recorded["_params"]["mapping"]["chunk_size"] == 13


class TestChunkSizeIdentity:
    """`mapping.chunk_size` sets memory use, so it leaves the run id alone."""

    _OTHER_MAPPING_VALUES: ClassVar[dict[str, object]] = {
        "k": 10,
        "iters": 5,
        "learning_rate": 0.5,
        "exaggeration": 3.0,
        "momentum": 0.5,
    }

    def _digest(self, mapping: dict[str, object]) -> str:
        params: dict[str, object] = {"templates": _TEMPLATES_REF, "mapping": mapping}
        return run_id_digest(_make_feature(params=params).params)

    def test_two_chunk_sizes_name_one_run(self) -> None:
        """Under 0.6 each chunk size named its own run."""
        assert self._digest({"chunk_size": 7}) == self._digest({"chunk_size": 400})

    def test_every_other_mapping_field_is_covered(self) -> None:
        assert set(self._OTHER_MAPPING_VALUES) == set(TSNEMapConfig.model_fields) - {
            "chunk_size"
        }

    @pytest.mark.parametrize("field", sorted(_OTHER_MAPPING_VALUES))
    def test_every_other_mapping_field_names_its_own_run(self, field: str) -> None:
        changed = self._digest({field: self._OTHER_MAPPING_VALUES[field]})

        assert changed != self._digest({})
