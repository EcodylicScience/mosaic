"""Feature-level tests for the AR-HMM feature (fit/apply, backends, caching)."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterable, Sequence
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from sklearn.metrics import adjusted_rand_score

from mosaic.behavior.feature_library.arhmm import ArHmmFeature
from mosaic.behavior.feature_library.arhmm_model import ARHMM, IterationCallback
from mosaic.behavior.feature_library.fit_label_map import (
    LABEL_MAP_FILE,
    FitLabelMap,
    read_label_map,
)
from mosaic.behavior.feature_library.helpers import entry_identity
from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.core.helpers import make_entry_key
from mosaic.core.params import own_declaration
from mosaic.core.pipeline.graph import (
    Recipe,
    check_recipe,
    declaration_catalog,
    resolved_columns,
    resolved_levels,
)
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.graph import Request, StepStatusWire, request_status_wire
from mosaic.core.pipeline.fit_scope import FIT_SCOPE_NAME
from mosaic.core.pipeline.index import FitDrift
from mosaic.core.pipeline.job import Cancelled, CancelToken
from mosaic.core.pipeline.loading import load_entry_data
from mosaic.core.pipeline.progress import NullProgressCallback
from mosaic.core.pipeline.run import compute_run_id, run_feature
from mosaic.core.pipeline._utils import ResolvedScope
from mosaic.core.pipeline.series_context import SeriesPartRefused
from mosaic.core.pipeline.types import (
    InputStream,
    Result,
    SeriesContext,
    SeriesWindow,
)
from mosaic.core.scope import Scope
from mosaic.core.timebase import collect_irregular_notices
from mosaic.runlog import read_run_records, read_runs, run_log_dir
from tests.helpers import (
    RECORDING_GROUP,
    DividedRecording,
    add_moving_tracks,
    add_tracks_variant,
    blank_signal,
    divided_recording,
    doubled_signal,
    drop_individual_rows,
    fill_break,
    fit_drift_of,
    fit_parts,
    make_dataset,
    model_reference,
    record_compositions,
    result_outputs,
    result_run_root,
    run_id_digest,
    store_by_individual,
    write_signal_tracks,
    write_sparse_labels,
    stored_specs,
)

_INPUTS = ArHmmFeature.Inputs((Result(feature="speed-angvel"),))


def _make_sequence_df(
    sequence: str = "s1",
    n: int = 400,
    seed: int = 0,
    n_features: int = 3,
) -> pd.DataFrame:
    """Two separable motion regimes so discrete states are recoverable."""
    rng = np.random.default_rng(seed)
    half = n // 2
    a = np.cumsum(rng.standard_normal((half, n_features)) * 0.1, axis=0)
    b = np.cumsum(rng.standard_normal((n - half, n_features)) * 0.1, axis=0) + 5.0
    X = np.vstack([a, b])
    data: dict[str, object] = {
        "frame": np.arange(n),
        "time": np.arange(n, dtype=float) / 30.0,
        "id": np.zeros(n, dtype=int),
        "group": "g",
        "sequence": sequence,
    }
    for i in range(n_features):
        data[f"f{i}"] = X[:, i]
    return pd.DataFrame(data)


def _make_pair_df(
    sequence: str = "s1", n: int = 400, seed: int = 0, n_features: int = 3
) -> pd.DataFrame:
    """One pair's rows, the two perspectives interleaved frame by frame.

    Each perspective is its own two-regime walk, and perspective 1 sits 20 above
    perspective 0, so a model that reads a row after the other animal's decodes
    something other than either walk.
    """
    blocks: list[pd.DataFrame] = []
    for perspective in (0, 1):
        walk = _make_sequence_df(
            sequence, n=n, seed=seed + 10 * perspective, n_features=n_features
        ).drop(columns="id")
        for i in range(n_features):
            walk[f"f{i}"] += 20.0 * perspective
        blocks.append(
            walk.assign(id1=perspective, id2=1 - perspective, perspective=perspective)
        )
    rows = pd.concat(blocks, ignore_index=True)
    return rows.sort_values(["frame", "perspective"], kind="stable").reset_index(
        drop=True
    )


def _make_feature(backend: str = "auto", **params: object) -> ArHmmFeature:
    p: dict[str, object] = {
        "n_states": 6,
        "n_lags": 1,
        "n_iter": 30,
        "backend": backend,
    }
    p.update(params)
    return ArHmmFeature(inputs=_INPUTS, params=p)


def _fit(feat: ArHmmFeature, dfs: list[pd.DataFrame]) -> ArHmmFeature:
    stream = [(f"g__{df['sequence'].iloc[0]}", df) for df in dfs]
    feat.fit(lambda: iter(stream))
    return feat


# --------------------------------------------------------------------------
# Fit + apply
# --------------------------------------------------------------------------


class TestFitApply:
    def test_apply_output_schema(self) -> None:
        feat = _fit(_make_feature("numba"), [_make_sequence_df("s1", seed=1)])
        df = _make_sequence_df("s1", seed=1)
        result = feat.apply(df)

        assert list(result.columns) == [
            "frame",
            "syllable",
            "id",
            "group",
            "sequence",
            "time",
        ]
        assert result["syllable"].dtype == np.int32
        assert len(result) == len(df)
        pd.testing.assert_series_equal(result["frame"], df["frame"], check_names=False)

    def test_a_table_without_an_id_is_fitted_and_applied_as_one_series(self) -> None:
        """A group-level table, such as collective-motion-metrics writes, has no id."""
        df = _make_sequence_df("s1", seed=1).drop(columns="id")
        feat = _fit(_make_feature("numpy"), [df])

        result = feat.apply(df)

        assert list(result.columns) == [
            "frame",
            "syllable",
            "group",
            "sequence",
            "time",
        ]
        assert len(result) == len(df)
        assert result["syllable"].nunique() >= 2
        assert feat.emits == "as-input"

    def test_apply_raises_before_fit(self) -> None:
        feat = _make_feature("numba")
        with pytest.raises(RuntimeError, match="not fitted"):
            feat.apply(_make_sequence_df())

    def test_fit_raises_without_sequences(self) -> None:
        feat = _make_feature("numba")
        with pytest.raises(RuntimeError, match="No valid sequences"):
            feat.fit(lambda: iter([]))

    def test_jax_backend_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="backend"):
            _ = _make_feature("jax")


# --------------------------------------------------------------------------
# Backend equivalence
# --------------------------------------------------------------------------


class TestBackends:
    def test_numba_matches_numpy(self) -> None:
        dfs = [_make_sequence_df("s1", seed=1), _make_sequence_df("s2", seed=2)]
        f_nb = _fit(
            _make_feature("numba", prune_threshold=0.0), [d.copy() for d in dfs]
        )
        f_np = _fit(
            _make_feature("numpy", prune_threshold=0.0), [d.copy() for d in dfs]
        )

        held = _make_sequence_df("s1", seed=1)
        agree = (
            f_nb.apply(held)["syllable"].values == f_np.apply(held)["syllable"].values
        ).mean()
        assert agree >= 0.99

    def test_auto_selects_numba(self) -> None:
        assert _make_feature("auto")._select_backend() == "numba"
        assert _make_feature("numpy")._select_backend() == "numpy"


# --------------------------------------------------------------------------
# Serialization + caching
# --------------------------------------------------------------------------


class TestSerialization:
    def test_save_load_round_trip(self, tmp_path: Path) -> None:
        feat = _fit(_make_feature("numba"), [_make_sequence_df("s1", seed=1)])
        feat.save_state(tmp_path)
        assert (tmp_path / "arhmm_model.joblib").exists()

        df = _make_sequence_df("s1", seed=1)
        expected = feat.apply(df)

        feat2 = _make_feature("numba")
        assert feat2.load_state(tmp_path, {}, {}) is True
        pd.testing.assert_frame_equal(feat2.apply(df), expected)

    def test_load_state_false_when_missing(self, tmp_path: Path) -> None:
        assert _make_feature().load_state(tmp_path, {}, {}) is False

    def test_numba_model_loads_and_applies_with_numpy(self, tmp_path: Path) -> None:
        """A numba-fit model must decode identically via the numpy backend."""
        feat = _fit(_make_feature("numba"), [_make_sequence_df("s1", seed=3)])
        feat.save_state(tmp_path)

        df = _make_sequence_df("s1", seed=3)
        via_numba = feat.apply(df)

        feat_np = _make_feature("numpy")
        feat_np.load_state(tmp_path, {}, {})
        pd.testing.assert_frame_equal(feat_np.apply(df), via_numba)


def _fitted_columns(run_root: Path) -> list[str]:
    """The columns that the model saved in *run_root* was fitted on."""
    bundle = ArHmmFeature.ModelArtifact().from_path(run_root / "arhmm_model.joblib")
    return bundle["feature_columns"]


class TestColumns:
    """``columns`` names the payload columns that the model is fitted on."""

    def test_the_model_reads_only_the_named_columns(self, tmp_path: Path) -> None:
        """An unnamed column changes neither the fit nor the decoded states."""
        df = _make_sequence_df("s1", seed=4)
        feat = _fit(_make_feature("numpy", columns=["f2", "f0"]), [df])
        feat.save_state(tmp_path)
        noisy = df.assign(f1=np.random.default_rng(5).standard_normal(len(df)))

        assert _fitted_columns(tmp_path) == ["f0", "f2"]
        reference = _fit(_make_feature("numpy"), [df.drop(columns=["f1"])])
        pd.testing.assert_frame_equal(feat.apply(noisy), reference.apply(df))

    def test_unset_columns_fits_every_payload_column(self, tmp_path: Path) -> None:
        feat = _fit(_make_feature("numpy"), [_make_sequence_df("s1", seed=4)])
        feat.save_state(tmp_path)

        assert _fitted_columns(tmp_path) == ["f0", "f1", "f2"]

    @pytest.mark.parametrize(
        ("named", "reason"),
        [
            (["f0", "id"], "Identity or bookkeeping columns: ['id']."),
            (["f0", "f9"], "Not a numeric column of the input: ['f9']."),
        ],
        ids=["identity", "absent"],
    )
    def test_a_name_outside_the_payload_is_refused(
        self, named: list[str], reason: str
    ) -> None:
        feat = _make_feature("numpy", columns=named)

        with pytest.raises(ValueError, match="columns may name only payload") as raised:
            _ = _fit(feat, [_make_sequence_df("s1")])

        assert reason in str(raised.value)
        payload = "The input's payload columns: ['f0', 'f1', 'f2']."
        assert payload in str(raised.value)

    def test_the_order_and_repeats_of_the_names_leave_the_run_id(self) -> None:
        def digest(columns: list[str]) -> str:
            return run_id_digest(_make_feature(columns=columns).params)

        assert digest(["f2", "f0", "f2"]) == digest(["f0", "f2"])
        assert digest(["f0"]) != digest(["f0", "f2"])


class TestPairTable:
    """A pair table is read as one series per ``(id1, id2, perspective)``."""

    _KEY = ["frame", "id1", "id2", "perspective"]

    def test_the_output_carries_the_pair_key(self) -> None:
        df = _make_pair_df()
        feat = _fit(_make_feature("numba"), [df])

        result = feat.apply(df)

        assert list(result.columns) == [
            "frame",
            "syllable",
            *self._KEY[1:],
            "group",
            "sequence",
            "time",
        ]
        assert len(result) == len(df)
        assert not result.duplicated(self._KEY).any()
        joined = df[self._KEY].merge(
            result, on=self._KEY, how="left", validate="one_to_one"
        )
        assert joined["syllable"].notna().all()

    def test_the_states_merge_one_to_one_with_the_features_they_came_from(
        self, tmp_path: Path
    ) -> None:
        """A step that reads both gets each state on the row it describes."""
        df = _make_pair_df()
        states = _fit(_make_feature("numba"), [df]).apply(df)
        df.to_parquet(tmp_path / "features.parquet")
        states.to_parquet(tmp_path / "states.parquet")

        merged = load_entry_data(
            stored_specs(tmp_path / "features.parquet", tmp_path / "states.parquet")
        )

        assert merged is not None
        assert len(merged) == len(df)
        assert merged["syllable"].notna().all()

    def test_each_perspective_decodes_as_its_own_series(self) -> None:
        """A perspective's states do not depend on the rows of the other."""
        df = _make_pair_df()
        feat = _fit(_make_feature("numba"), [df])

        both = feat.apply(df)

        for perspective in (0, 1):
            alone = feat.apply(df[df["perspective"] == perspective])
            decoded = both[both["perspective"] == perspective].reset_index(drop=True)
            pd.testing.assert_frame_equal(decoded, alone.reset_index(drop=True))

    def test_a_series_decodes_as_an_individual_does(self) -> None:
        """The same rows without the pair columns, as one individual, decode alike."""
        df = _make_pair_df()
        feat = _fit(_make_feature("numba"), [df])
        first = df[df["perspective"] == 0]
        as_individual = first.drop(columns=["id1", "id2", "perspective"]).assign(id=0)

        decoded = feat.apply(df).query("perspective == 0")["syllable"]

        np.testing.assert_array_equal(
            decoded.to_numpy(), feat.apply(as_individual)["syllable"].to_numpy()
        )

    def test_the_order_of_the_rows_changes_neither_the_fit_nor_the_output(self) -> None:
        df = _make_pair_df()
        shuffled = df.sample(frac=1.0, random_state=3).reset_index(drop=True)

        reference = _fit(_make_feature("numba"), [df]).apply(df)
        result = _fit(_make_feature("numba"), [shuffled]).apply(shuffled)

        pd.testing.assert_frame_equal(result, reference)

    def test_an_even_downsample_keeps_both_perspectives(self, tmp_path: Path) -> None:
        """Rows alternate perspectives, so an even stride over the table keeps one."""
        df = _make_pair_df()
        feat = _fit(_make_feature("numba", downsample_rate=2), [df])
        feat.save_state(tmp_path)

        bundle = ArHmmFeature.ModelArtifact().from_path(tmp_path / "arhmm_model.joblib")
        result = feat.apply(df)

        # Perspective 1 is 20 above perspective 0, whose walks stay below 6.
        scaler_mean = bundle["scaler_mean"]
        assert scaler_mean is not None
        assert (scaler_mean > 10).all()
        assert len(result) == len(df)
        assert result.groupby("perspective").size().tolist() == [400, 400]


class TestRepeatedRows:
    """A series that repeats a frame is refused, as ``vame`` refuses it."""

    def test_a_pair_series_repeating_a_frame_is_refused_in_fit(self) -> None:
        df = _make_pair_df()
        repeated = pd.concat([df, df.iloc[[5]]], ignore_index=True)

        with pytest.raises(
            ValueError,
            match=r"^arhmm: frame 2 of id1 1, id2 0, perspective 1 appears in more",
        ):
            _fit(_make_feature("numba"), [repeated])

    def test_an_individual_repeating_a_frame_is_refused_in_apply(self) -> None:
        df = _make_sequence_df()
        feat = _fit(_make_feature("numba"), [df])
        repeated = pd.concat([df, df.iloc[[7]]], ignore_index=True)

        with pytest.raises(
            ValueError, match=r"^arhmm: frame 7 of id 0 appears in more than one row$"
        ):
            feat.apply(repeated)


class TestNonFinite:
    """A NaN or an infinity is a missing value, and standardizing does not count it."""

    @staticmethod
    def _with_gaps() -> pd.DataFrame:
        """Two regimes with their first and last 30 frames missing in two columns."""
        df = _make_sequence_df("s1", seed=6)
        df.loc[:29, ["f0", "f2"]] = np.nan
        df.loc[370:, ["f0", "f2"]] = np.inf
        return df

    @staticmethod
    def _scaler(run_root: Path) -> tuple[np.ndarray, np.ndarray]:
        bundle = ArHmmFeature.ModelArtifact().from_path(run_root / "arhmm_model.joblib")
        assert bundle["scaler_mean"] is not None
        assert bundle["scaler_std"] is not None
        return bundle["scaler_mean"], bundle["scaler_std"]

    def test_the_scaler_reads_the_finite_values_only(self, tmp_path: Path) -> None:
        df = self._with_gaps()
        feat = _fit(_make_feature("numpy"), [df])
        feat.save_state(tmp_path)

        values = df[["f0", "f1", "f2"]].to_numpy()
        finite = np.where(np.isfinite(values), values, np.nan)
        mean, std = self._scaler(tmp_path)

        np.testing.assert_allclose(mean, np.nanmean(finite, axis=0))
        np.testing.assert_allclose(std, np.nanstd(finite, axis=0))

    def test_a_missing_value_reads_as_the_column_mean(self, tmp_path: Path) -> None:
        feat = _fit(_make_feature("numpy"), [self._with_gaps()])
        feat.save_state(tmp_path)
        mean, _ = self._scaler(tmp_path)
        gappy = _make_sequence_df("s1", seed=6)
        gappy.loc[100:119, "f0"] = np.nan
        gappy.loc[200:209, "f2"] = np.inf
        filled = gappy.copy()
        filled.loc[100:119, "f0"] = mean[0]
        filled.loc[200:209, "f2"] = mean[2]

        pd.testing.assert_frame_equal(feat.apply(gappy), feat.apply(filled))

    def test_a_column_without_a_finite_value_is_left_unscaled(
        self, tmp_path: Path
    ) -> None:
        df = _make_sequence_df("s1")
        df["f1"] = np.nan
        feat = _fit(_make_feature("numpy"), [df])
        feat.save_state(tmp_path)

        mean, std = self._scaler(tmp_path)

        assert (mean[1], std[1]) == (0.0, 1.0)
        assert len(feat.apply(df)) == len(df)


# One row per state, in columns far from 0.
_OFFSET_LEVELS = np.array([[30.0, 20.0, -25.0], [36.0, 14.0, -25.0], [30, 14, -31]])
_OFFSET_COLUMNS = ["f0", "f1", "f2"]


def _offset_table(
    seed: int, n: int = 1000, share: float = 0.02
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a table of three states, and the same table with gaps of 5 rows."""
    rng = np.random.default_rng(seed)
    states: list[int] = []
    while len(states) < n:
        states += [int(rng.integers(3))] * int(rng.integers(50, 150))
    values = _OFFSET_LEVELS[np.array(states[:n])] + rng.normal(0, 1, (n, 3))
    table = pd.DataFrame(values, columns=_OFFSET_COLUMNS).assign(
        frame=np.arange(n), id=0, group="g", sequence=f"s{seed}"
    )
    missing = np.zeros(n, dtype=bool)
    while missing.mean() < share:
        at = int(rng.integers(10, n - 10))
        missing[at : at + 5] = True
    gappy = table.copy()
    gappy.loc[missing, _OFFSET_COLUMNS] = np.nan
    return table, gappy


def _offset_feature(**params: object) -> ArHmmFeature:
    settings: dict[str, object] = {
        "n_states": 3,
        "n_iter": 100,
        "n_restarts": 3,
        "standardize": False,
    }
    return ArHmmFeature(inputs=_INPUTS, params=settings | params)


def _bundle_path(run_root: Path) -> Path:
    return run_root / "arhmm_model.joblib"


class TestUnstandardizedFill:
    """With ``standardize`` off, a missing value reads as its column's mean."""

    @pytest.mark.parametrize("pca_dim", [None, 2])
    def test_gaps_leave_the_states_of_the_rows_with_a_value(
        self, pca_dim: int | None
    ) -> None:
        pairs = [_offset_table(0), _offset_table(1)]
        states: list[np.ndarray] = []
        for tables in ([clean for clean, _ in pairs], [gappy for _, gappy in pairs]):
            feat = _fit(_offset_feature(pca_dim=pca_dim), tables)
            states.append(
                np.concatenate([feat.apply(t)["syllable"].to_numpy() for t in tables])
            )
        present = np.concatenate([gappy["f0"].notna().to_numpy() for _, gappy in pairs])

        score = adjusted_rand_score(states[0][present], states[1][present])

        assert score > 0.99

    @pytest.mark.parametrize("given_as_model", [False, True])
    def test_a_stored_model_reads_the_means_of_its_fit(
        self, tmp_path: Path, given_as_model: bool
    ) -> None:
        clean, gappy = _offset_table(0)
        _fit(_offset_feature(), [gappy]).save_state(tmp_path)
        means = gappy[_OFFSET_COLUMNS].mean().to_numpy()
        other = clean.copy()
        other[_OFFSET_COLUMNS] += np.array([-20.0, -20.0, 20.0])
        other.loc[100:299, "f0"] = np.nan
        other.loc[400:599, "f1"] = np.inf
        filled = other.copy()
        filled.loc[100:299, "f0"] = means[0]
        filled.loc[400:599, "f1"] = means[1]

        if given_as_model:
            model = {"feature": "arhmm", "run_id": "0.5-0123456789"}
            stored = _make_feature(model=model)
            paths = {"model": _bundle_path(tmp_path)}
            assert stored.load_state(tmp_path / "apply", paths, {})
        else:
            stored = _make_feature(standardize=False)
            assert stored.load_state(tmp_path, {}, {})

        pd.testing.assert_frame_equal(stored.apply(other), stored.apply(filled))
        bundle = ArHmmFeature.ModelArtifact().from_path(_bundle_path(tmp_path))
        fill_means = bundle.get("fill_means")
        assert fill_means is not None
        np.testing.assert_allclose(fill_means, means)

    @pytest.mark.parametrize("fitted_series", ["entry", "recording"])
    def test_a_bundle_without_means_reads_zero_and_warns_once(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        fitted_series: str,
    ) -> None:
        clean, gappy = _offset_table(0)
        fitted = _offset_feature(series=fitted_series)
        fitted.fit(_stream([("g__s0", clean)], ["p"]))
        fitted.save_state(tmp_path)
        bundle = joblib.load(_bundle_path(tmp_path))
        _ = bundle.pop("fill_means", None)
        joblib.dump(bundle, _bundle_path(tmp_path))
        zeroed = gappy.fillna(dict.fromkeys(_OFFSET_COLUMNS, 0.0))
        older = _make_feature(standardize=False)
        assert older.load_state(tmp_path, {}, {})
        two_series = pd.concat([gappy, gappy.assign(id=1)], ignore_index=True)

        with caplog.at_level(logging.WARNING):
            complete = older.apply(clean)
            assert not caplog.records
            states = older.apply(gappy)
            _ = older.apply(two_series)

        assert len(complete) == len(clean)
        pd.testing.assert_frame_equal(states, older.apply(zeroed))
        (record,) = caplog.records
        assert "missing value" in record.message
        assert "Fit the model again" in record.message

    @pytest.mark.parametrize(
        "params",
        [{}, {"series": "recording"}, {"standardize": False, "series": "recording"}],
    )
    def test_other_bundles_hold_no_means(
        self, tmp_path: Path, params: dict[str, object]
    ) -> None:
        clean, _ = _offset_table(0)
        feat = _make_feature("numpy", n_states=3, n_iter=5, **params)
        feat.fit(_stream([("g__s0", clean)], ["p"]))
        feat.save_state(tmp_path)

        bundle = ArHmmFeature.ModelArtifact().from_path(_bundle_path(tmp_path))

        assert set(bundle) - {"excluded"} == {
            "model",
            "pca",
            "scaler_mean",
            "scaler_std",
            "feature_columns",
            "downsample_rate",
            "version",
        }

    def test_the_identity_names_the_fill_of_an_unstandardized_entry_fit(
        self,
    ) -> None:
        model = {"feature": "arhmm", "run_id": "0.5-0123456789"}
        fit = ArHmmFeature.Params(standardize=False).identity_dump()

        assert fit["missing_fill"] == "column_mean"
        assert "missing_fill" in ArHmmFeature.Params.value_terms
        for params in (
            ArHmmFeature.Params(),
            ArHmmFeature.Params(standardize=False, series="recording"),
            ArHmmFeature.Params.from_overrides({"standardize": False, "model": model}),
        ):
            assert "missing_fill" not in params.identity_dump()


class TestShortSeries:
    """A series with no more rows than ``n_lags`` has no state to decode."""

    @staticmethod
    def _with_short_pair(df: pd.DataFrame, rows: int) -> pd.DataFrame:
        """*df* and the first *rows* frames of perspective 0 for the pair (5, 6)."""
        short = df[df["perspective"] == 0].iloc[:rows].assign(id1=5, id2=6)
        return pd.concat([df, short], ignore_index=True)

    def test_a_series_too_short_to_decode_is_left_out(self) -> None:
        df = _make_pair_df()
        feat = _fit(_make_feature("numba", n_lags=2), [df])

        result = feat.apply(self._with_short_pair(df, rows=2))

        pd.testing.assert_frame_equal(result, feat.apply(df))

    def test_a_series_one_row_longer_than_the_lags_is_decoded(self) -> None:
        df = _make_pair_df()
        feat = _fit(_make_feature("numba", n_lags=2), [df])

        result = feat.apply(self._with_short_pair(df, rows=3))

        assert len(result) == len(df) + 3

    def test_the_length_that_counts_is_the_downsampled_one(self) -> None:
        df = _make_pair_df()
        feat = _fit(_make_feature("numba", n_lags=1, downsample_rate=2), [df])

        left_out = feat.apply(self._with_short_pair(df, rows=2))
        decoded = feat.apply(self._with_short_pair(df, rows=3))

        assert len(left_out) == len(df)
        assert len(decoded) == len(df) + 3

    def test_an_entry_of_short_series_alone_gives_an_empty_table(self) -> None:
        df = _make_pair_df()
        feat = _fit(_make_feature("numba"), [df])

        result = feat.apply(df.iloc[:1])

        assert result.empty
        assert list(result.columns) == [
            "frame",
            "syllable",
            "id1",
            "id2",
            "perspective",
            "group",
            "sequence",
            "time",
        ]

    def test_an_empty_entry_concatenates_with_the_others_without_changing_a_dtype(
        self,
    ) -> None:
        """A reader that stacks the entries of a run keeps integer columns."""
        df = _make_pair_df()
        feat = _fit(_make_feature("numba"), [df])
        decoded = feat.apply(df)

        stacked = pd.concat([decoded, feat.apply(df.iloc[:1])], ignore_index=True)

        assert stacked.dtypes["frame"] == decoded.dtypes["frame"]
        assert stacked.dtypes["id1"] == decoded.dtypes["id1"]
        assert pd.api.types.is_integer_dtype(stacked["syllable"])


class TestZeroLags:
    """At ``n_lags=0`` the model is a sticky Gaussian HMM."""

    def test_n_lags_accepts_zero_and_refuses_a_negative_value(self) -> None:
        assert _make_feature(n_lags=0).params.n_lags == 0
        with pytest.raises(ValidationError, match="n_lags"):
            _ = _make_feature(n_lags=-1)

    def test_the_description_names_the_gaussian_hmm(self) -> None:
        declared = own_declaration(ArHmmFeature.Params.model_fields["n_lags"])
        assert declared is not None
        assert "Gaussian HMM" in " ".join(declared.description.split())

    @pytest.mark.parametrize("backend", ["numpy", "numba"])
    def test_two_regimes_are_separated(self, backend: str) -> None:
        df = _make_sequence_df("s1", seed=4)
        feat = _fit(_make_feature(backend, n_lags=0, prune_threshold=0.0), [df])

        result = feat.apply(df)

        half = len(df) // 2
        first = result["syllable"].to_numpy()[:half]
        second = result["syllable"].to_numpy()[half:]
        assert len(result) == len(df)
        assert set(first).isdisjoint(set(second))

    def test_the_backends_agree(self) -> None:
        dfs = [_make_sequence_df("s1", seed=1), _make_sequence_df("s2", seed=2)]
        fits = {
            backend: _fit(
                _make_feature(backend, n_lags=0, prune_threshold=0.0),
                [d.copy() for d in dfs],
            )
            for backend in ("numpy", "numba")
        }

        held = _make_sequence_df("s1", seed=1)
        agree = (
            fits["numba"].apply(held)["syllable"].to_numpy()
            == fits["numpy"].apply(held)["syllable"].to_numpy()
        ).mean()
        assert agree >= 0.99

    def test_a_fit_survives_a_round_trip_through_the_saved_state(
        self, tmp_path: Path
    ) -> None:
        df = _make_sequence_df("s1", seed=5)
        feat = _fit(_make_feature("numba", n_lags=0), [df])
        feat.save_state(tmp_path)
        expected = feat.apply(df)

        again = _make_feature("numpy", n_lags=0)
        assert again.load_state(tmp_path, {}, {}) is True
        pd.testing.assert_frame_equal(again.apply(df), expected)

    @pytest.mark.parametrize("backend", ["numpy", "numba"])
    def test_a_fit_with_as_many_states_as_frames_gets_through_the_fallback(
        self, backend: str
    ) -> None:
        df = _make_sequence_df("s1", n=8, seed=6)
        feat = _fit(_make_feature(backend, n_states=8, n_lags=0, n_iter=5), [df])

        assert len(feat.apply(df)) == len(df)

    def test_a_single_row_is_a_series_to_decode(self) -> None:
        df = _make_pair_df()
        feat = _fit(_make_feature("numba", n_lags=0), [df])
        short = df[df["perspective"] == 0].iloc[:1].assign(id1=5, id2=6)

        result = feat.apply(pd.concat([df, short], ignore_index=True))

        assert len(result) == len(df) + 1


class TestEntryIdentity:
    """The output names its entry, as the other fitters' outputs do.

    A step that scores states against labels finds an entry's label file by the
    ``group`` and ``sequence`` of its first row, so a table without them finds none.
    """

    def test_an_individual_output_carries_the_entry_name(self) -> None:
        df = _make_sequence_df("s1")
        result = _fit(_make_feature("numba"), [df]).apply(df)

        assert (result["group"] == "g").all()
        assert (result["sequence"] == "s1").all()
        assert entry_identity(result) == ("g", "s1")

    def test_a_pair_output_carries_the_entry_name(self) -> None:
        df = _make_pair_df("s2")
        result = _fit(_make_feature("numba"), [df]).apply(df)

        assert (result["group"] == "g").all()
        assert (result["sequence"] == "s2").all()
        assert entry_identity(result) == ("g", "s2")

    def test_a_table_without_the_names_gets_none(self) -> None:
        """Only the identity the input carries is kept, as for the series key."""
        df = _make_sequence_df().drop(columns=["group", "sequence"])
        feat = _make_feature("numba")
        feat.fit(lambda: iter([("g__s1", df)]))
        result = feat.apply(df)

        assert list(result.columns) == ["frame", "syllable", "id", "time"]

    def test_an_entry_of_short_series_keeps_the_names_of_its_dtype(self) -> None:
        """An empty entry stacks with the others without turning a column to object."""
        df = _make_pair_df()
        feat = _fit(_make_feature("numba"), [df])
        decoded = feat.apply(df)

        stacked = pd.concat([decoded, feat.apply(df.iloc[:1])], ignore_index=True)

        assert stacked.dtypes["group"] == decoded.dtypes["group"]
        assert stacked.dtypes["sequence"] == decoded.dtypes["sequence"]

    @pytest.mark.parametrize("pair", [False, True])
    def test_the_states_can_be_scored_against_labels(
        self, tmp_path: Path, pair: bool
    ) -> None:
        """``fit-label-map`` reads the states of an ``arhmm`` run, pair or individual."""
        df = _make_pair_df() if pair else _make_sequence_df()
        states = _fit(_make_feature("numba"), [df]).apply(df)
        labels = write_sparse_labels(
            tmp_path / "labels.npz",
            [(frame, 0, 1, 1 if frame < 200 else 0) for frame in range(400)],
        )
        mapper = FitLabelMap(
            FitLabelMap.Inputs((Result(feature="arhmm"),)),
            {"prediction_column": "syllable", "perspective": 0 if pair else None},
        )
        run_root = tmp_path / "run"
        assert not mapper.load_state(run_root, {}, {"labels": {("g", "s1"): labels}})

        mapper.fit(
            InputStream(
                lambda: iter([(make_entry_key("g", "s1"), states)]), n_entries=1
            )
        )
        mapper.save_state(run_root)

        assert read_label_map(run_root / LABEL_MAP_FILE)


class TestDeclaration:
    """The catalog predicts what a step writes, from the level of its input."""

    @staticmethod
    def _recipe(*steps: tuple[str, str, list[object]]) -> Recipe:
        return Recipe.model_validate(
            {
                "steps": [
                    {"id": name, "type": "feature", "feature": feature, "inputs": reads}
                    for name, feature, reads in steps
                ]
            }
        )

    def test_a_pair_input_gives_a_pair_output(self) -> None:
        recipe = self._recipe(
            ("pca", "pair-posedistance-pca", ["tracks"]),
            ("wave", "pair-wavelet", [{"step": "pca"}]),
            ("hmm", "arhmm", [{"step": "wave"}]),
        )

        assert resolved_levels(recipe, declaration_catalog())["hmm"] == "pair"
        written = resolved_columns(recipe)["hmm"]
        assert written.guaranteed == {
            "frame",
            "syllable",
            "id1",
            "id2",
            "perspective",
            "group",
            "sequence",
        }

    def test_an_individual_input_gives_an_individual_output(self) -> None:
        recipe = self._recipe(
            ("speed", "speed-angvel", ["tracks"]),
            ("hmm", "arhmm", [{"step": "speed"}]),
        )

        assert resolved_levels(recipe, declaration_catalog())["hmm"] == "individual"
        assert resolved_columns(recipe)["hmm"].guaranteed == {
            "frame",
            "syllable",
            "id",
            "group",
            "sequence",
            "time",
        }


def _uneven(df: pd.DataFrame) -> pd.DataFrame:
    """*df* with the time of every fourth frame, from frame 1, pushed 0.9 of a step late.

    The steps run 1.9, 0.1, 1, 1 frame periods, so the axis is uneven, while the
    even frames alone sit on an even grid.
    """
    jitter = np.where(df["frame"].to_numpy() % 4 == 1, 0.9 / 30.0, 0.0)
    return df.assign(time=df["time"].to_numpy() + jitter)


class TestNearConstantInput:
    """A fit needs an input that changes, or its states describe rounding noise."""

    @staticmethod
    def _flat(n: int = 200, **columns: float) -> pd.DataFrame:
        """A series whose *columns* each hold one value on every row."""
        df = _make_sequence_df("s1", n=n, n_features=0)
        return df.assign(**columns)

    @pytest.mark.parametrize("standardize", [True, False])
    @pytest.mark.parametrize("pca_dim", [None, 2])
    @pytest.mark.parametrize("n_lags", [0, 1])
    def test_a_fit_on_constant_columns_alone_is_refused(
        self, n_lags: int, pca_dim: int | None, standardize: bool
    ) -> None:
        feat = _make_feature(n_lags=n_lags, pca_dim=pca_dim, standardize=standardize)

        with pytest.raises(ValueError, match="nearly constant") as raised:
            _ = _fit(feat, [self._flat(f0=3.0, f1=0.0, f2=-250.0)])

        assert "['f0', 'f1', 'f2']" in str(raised.value)

    @pytest.mark.parametrize("start", [1000.0, 4000.0])
    def test_a_constant_speed_from_float32_positions_is_refused(
        self, start: float
    ) -> None:
        """Rounding alone gives such a speed a spread far above zero."""
        positions = (start + 0.37 * np.arange(201)).astype(np.float32)
        speed = np.diff(positions.astype(np.float64)) * 30.0
        assert speed.std() > 1e-4

        with pytest.raises(ValueError, match="nearly constant"):
            _ = _fit(_make_feature(), [self._flat().assign(speed=speed)])

    def test_one_collapsed_latent_column_is_refused_at_zero_lags(self) -> None:
        with pytest.raises(ValueError, match="vame_z0"):
            _ = _fit(_make_feature(n_lags=0), [self._flat(vame_z0=0.25)])

    @pytest.mark.parametrize("n_lags", [0, 1])
    def test_a_constant_column_beside_varying_ones_is_named_in_a_warning(
        self, n_lags: int, caplog: pytest.LogCaptureFixture
    ) -> None:
        df = _make_sequence_df("s1")
        df["f1"] = 7.0

        feat = _fit(_make_feature(n_lags=n_lags), [df])

        warned = [
            record.getMessage()
            for record in caplog.records
            if "nearly constant" in record.getMessage()
        ]
        assert len(warned) == 1
        assert "['f1']" in warned[0]
        assert len(feat.apply(df)) == len(df)

    def test_varying_columns_are_not_warned_about(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        _ = _fit(_make_feature(), [_make_sequence_df("s1")])

        assert "nearly constant" not in caplog.text

    def test_a_stored_model_decodes_a_constant_input(self) -> None:
        feat = _fit(_make_feature(), [_make_sequence_df("s1")])

        result = feat.apply(self._flat(f0=1.0, f1=1.0, f2=1.0))

        assert len(result) == 200

    def test_a_refused_run_stores_no_model(self, tmp_path: Path) -> None:
        """The fixture's animals move on straight lines at one speed."""
        ds = make_dataset(tmp_path / "dataset")
        add_tracks_variant(ds, "convert-test.0.1-aaaaaaaaaa", "s1", "s2", n_rows=60)
        speeds = run_feature(ds, SpeedAngvel())
        feature = ArHmmFeature(
            inputs=ArHmmFeature.Inputs((speeds,)), params={"n_states": 3, "n_iter": 5}
        )

        with pytest.raises(ValueError, match="speed"):
            _ = run_feature(ds, feature)

        assert not list(ds.get_root("features").glob("arhmm*/*/arhmm_model.joblib"))


class TestTimeAxis:
    """An uneven time axis is noticed, and the output keeps ``time``."""

    def test_an_uneven_axis_raises_one_notice_per_apply(self) -> None:
        df = _uneven(_make_sequence_df("s1", seed=1))
        feat = _fit(_make_feature("numpy"), [df])

        with collect_irregular_notices() as notices:
            _ = feat.apply(df)

        [notice] = notices
        assert notice.who == "arhmm"
        assert "resample-tracks" in notice.message

    def test_an_even_axis_raises_no_notice(self) -> None:
        df = _make_sequence_df("s1", seed=1)
        feat = _fit(_make_feature("numpy"), [df])

        with collect_irregular_notices() as notices:
            _ = feat.apply(df)

        assert notices == []

    def test_a_fit_over_an_uneven_axis_warns(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        df = _uneven(_make_sequence_df("s1", seed=1))

        with caplog.at_level(logging.WARNING, logger="mosaic.core.timebase"):
            _ = _fit(_make_feature("numpy"), [df])

        assert any("resample-tracks" in r.getMessage() for r in caplog.records)

    def test_the_axis_is_measured_after_downsampling(self) -> None:
        """Every other frame is even, so a rate of 2 leaves nothing to report."""
        df = _uneven(_make_sequence_df("s1", seed=1))
        feat = _fit(_make_feature("numpy", downsample_rate=2), [df])

        with collect_irregular_notices() as notices:
            _ = feat.apply(df)

        assert notices == []

    def test_a_table_without_time_is_unchanged(self) -> None:
        df = _make_sequence_df("s1", seed=1).drop(columns="time")
        feat = _fit(_make_feature("numpy"), [df])

        with collect_irregular_notices() as notices:
            result = feat.apply(df)

        assert notices == []
        assert list(result.columns) == ["frame", "syllable", "id", "group", "sequence"]

    def test_the_output_keeps_the_time_of_each_frame(self) -> None:
        df = _uneven(_make_sequence_df("s1", seed=1))
        feat = _fit(_make_feature("numpy"), [df])

        result = feat.apply(df)

        np.testing.assert_array_equal(result["time"].to_numpy(), df["time"].to_numpy())

    def test_a_consumer_of_time_plans_over_the_step_alone(self) -> None:
        recipe = Recipe.model_validate(
            {
                "steps": [
                    {
                        "id": "speed",
                        "type": "feature",
                        "feature": "speed-angvel",
                        "inputs": ["tracks"],
                    },
                    {
                        "id": "hmm",
                        "type": "feature",
                        "feature": "arhmm",
                        "inputs": [{"step": "speed"}],
                    },
                    {
                        "id": "stats",
                        "type": "feature",
                        "feature": "label-statistics",
                        "inputs": [{"step": "hmm"}],
                    },
                ]
            }
        )

        assert check_recipe(recipe) == ()


class TestCacheKey:
    def test_backend_excluded_from_run_id_hash(self) -> None:
        """`backend` is HASH_EXCLUDE: numpy and numba runs share a cache entry."""
        dump_np = _make_feature("numpy").params.identity_dump()
        dump_nb = _make_feature("numba").params.identity_dump()
        assert dump_np == dump_nb
        assert "backend" not in dump_np
        # ...but it still round-trips through the full model dump.
        assert "backend" in _make_feature("numba").params.model_dump()


class TestApplyMode:
    """A run given ``model`` applies it, so the entries it covers are not its identity."""

    _VARIANT = "convert-test.0.1-aaaaaaaaaa"

    @staticmethod
    def _feature(upstream: Result | None = None, **params: object) -> ArHmmFeature:
        reads = upstream or Result(feature="speed-angvel", run_id="0.1-aaaaaaaaaa")
        return ArHmmFeature(
            inputs=ArHmmFeature.Inputs((reads,)),
            params={"n_states": 3, "n_iter": 5, "backend": "numpy", **params},
        )

    @pytest.fixture
    def dataset(self, tmp_path: Path) -> Dataset:
        ds = make_dataset(tmp_path / "dataset")
        add_moving_tracks(ds, self._VARIANT, "s1", "s2", "s3")
        return ds

    @pytest.fixture
    def speeds(self, dataset: Dataset) -> Result:
        """The per-frame speeds of every sequence, which arhmm reads."""
        return run_feature(dataset, SpeedAngvel())

    def test_a_run_given_a_model_applies_and_hashes_no_scope(self) -> None:
        feature = self._feature(model={"feature": "arhmm", "run_id": "0.3-aaaaaaaaaa"})

        assert feature.scope_dependent is False
        assert feature.fits is False
        assert self._feature().scope_dependent is True
        assert self._feature().fits is True

    def test_the_run_id_of_an_apply_names_the_model_and_no_entry(self) -> None:
        def run_id(model: str, *sequences: str) -> str:
            feature = self._feature(model={"feature": "arhmm", "run_id": model})
            scope = ResolvedScope(entries={("", name) for name in sequences})
            return compute_run_id(feature, None, None, scope)[0]

        assert run_id("0.3-aaaaaaaaaa", "s1") == run_id("0.3-aaaaaaaaaa", "s1", "s2")
        assert run_id("0.3-aaaaaaaaaa", "s1") != run_id("0.3-bbbbbbbbbb", "s1")

    def test_a_fit_hashes_the_entries_it_is_fitted_on(self) -> None:
        feature = self._feature()
        narrow = compute_run_id(
            feature, None, None, ResolvedScope(entries={("", "s1")})
        )
        wide = compute_run_id(
            feature, None, None, ResolvedScope(entries={("", "s1"), ("", "s2")})
        )

        assert narrow != wide

    def test_a_model_that_was_not_found_is_refused_rather_than_refitted(
        self, tmp_path: Path
    ) -> None:
        feature = self._feature(model={"feature": "arhmm", "run_id": "0.3-aaaaaaaaaa"})

        with pytest.raises(FileNotFoundError, match="0.3-aaaaaaaaaa"):
            _ = feature.load_state(tmp_path, {}, {})
        assert not list(tmp_path.iterdir())

    def test_a_missing_model_stops_the_run_and_stores_nothing(
        self, dataset: Dataset, speeds: Result
    ) -> None:
        feature = self._feature(
            speeds, model={"feature": "arhmm", "run_id": "0.3-0000000000"}
        )

        with pytest.raises(FileNotFoundError, match="0.3-0000000000"):
            _ = run_feature(dataset, feature)

        assert not list(
            dataset.get_root("features").glob("arhmm*/*/arhmm_model.joblib")
        )

    def test_an_apply_over_a_wider_scope_is_the_same_run_of_the_same_model(
        self, dataset: Dataset, speeds: Result
    ) -> None:
        fitted = run_feature(
            dataset,
            self._feature(speeds),
            scope=Scope(entries=[("", "s1"), ("", "s2")]),
        )
        model = result_run_root(dataset, fitted) / "arhmm_model.joblib"
        digest = hashlib.sha256(model.read_bytes()).hexdigest()
        reference = model_reference(fitted)

        narrow = run_feature(
            dataset,
            self._feature(speeds, model=reference),
            scope=Scope(entries=[("", "s1")]),
        )
        wide = run_feature(dataset, self._feature(speeds, model=reference))

        assert wide.run_id == narrow.run_id
        assert wide.run_id != fitted.run_id
        assert sorted(result_outputs(dataset, wide)) == ["s1", "s2", "s3"]
        assert hashlib.sha256(model.read_bytes()).hexdigest() == digest
        assert not (result_run_root(dataset, wide) / "arhmm_model.joblib").exists()

    def test_the_held_out_entry_is_labeled_by_the_stored_model(
        self, dataset: Dataset, speeds: Result
    ) -> None:
        """An apply labels an entry the fit never saw, as the fit labels its own."""
        fitted = run_feature(
            dataset,
            self._feature(speeds),
            scope=Scope(entries=[("", "s1"), ("", "s2")]),
        )
        applied = run_feature(
            dataset, self._feature(speeds, model=model_reference(fitted))
        )

        fitted_out = result_outputs(dataset, fitted)
        applied_out = result_outputs(dataset, applied)
        assert sorted(fitted_out) == ["s1", "s2"]
        assert "s3" in applied_out and len(applied_out["s3"]) == len(fitted_out["s1"])
        pd.testing.assert_frame_equal(applied_out["s1"], fitted_out["s1"])


class _IterationRecorder(NullProgressCallback):
    """Keeps each epoch an arhmm fit reports, and cancels *token* after *cancel_after*."""

    def __init__(
        self, token: CancelToken | None = None, cancel_after: int | None = None
    ) -> None:
        self.epochs: list[tuple[int, int, dict[str, float]]] = []
        self._token = token
        self._cancel_after = cancel_after

    def on_epoch_end(
        self, epoch: int, total_epochs: int, metrics: dict[str, float]
    ) -> None:
        self.epochs.append((epoch, total_epochs, metrics))
        if (
            self._token is not None
            and self._cancel_after is not None
            and len(self.epochs) == self._cancel_after
        ):
            self._token.cancel()


class TestFitReporting:
    """An iteration reports where the fit is, and a cancel stops it at the next."""

    N_ITER = 6
    N_RESTARTS = 2

    @staticmethod
    def _feature(backend: str) -> ArHmmFeature:
        return _make_feature(
            backend,
            n_states=3,
            n_iter=TestFitReporting.N_ITER,
            n_restarts=TestFitReporting.N_RESTARTS,
            tol=1e-12,
        )

    def test_the_feature_can_take_progress_and_cancel_from_the_engine(self) -> None:
        feature = self._feature("numba")

        assert hasattr(feature, "progress_callback")
        assert hasattr(feature, "cancel_token")

    @pytest.mark.parametrize("backend", ["numba", "numpy"])
    def test_each_iteration_reports_its_restart_iteration_and_log_likelihood(
        self, backend: str
    ) -> None:
        feature = self._feature(backend)
        recorder = _IterationRecorder()
        feature.progress_callback = recorder

        _ = _fit(feature, [_make_sequence_df("s1", n=120, seed=1)])

        epochs = [epoch for epoch, _, _ in recorder.epochs]
        assert epochs
        assert epochs[0] == 0
        assert len(set(epochs)) == len(epochs)
        assert epochs == sorted(epochs)
        assert {total for _, total, _ in recorder.epochs} == {
            self.N_ITER * self.N_RESTARTS
        }
        for epoch, _, metrics in recorder.epochs:
            assert metrics["restart"] == epoch // self.N_ITER
            assert metrics["iteration"] == epoch % self.N_ITER
            assert metrics["n_iter"] == self.N_ITER
            assert np.isfinite(metrics["log_likelihood"])
        assert {metrics["restart"] for _, _, metrics in recorder.epochs} == {0, 1}

    @pytest.mark.parametrize("backend", ["numba", "numpy"])
    def test_a_cancel_from_the_callback_stops_the_fit_at_the_next_iteration(
        self, backend: str
    ) -> None:
        feature = self._feature(backend)
        token = CancelToken()
        recorder = _IterationRecorder(token, cancel_after=2)
        feature.progress_callback = recorder
        feature.cancel_token = token

        with pytest.raises(Cancelled):
            _ = _fit(feature, [_make_sequence_df("s1", n=120, seed=1)])

        assert len(recorder.epochs) == 2
        with pytest.raises(RuntimeError, match="not fitted"):
            _ = feature.apply(_make_sequence_df("s1", n=120, seed=1))

    def test_a_token_cancelled_before_the_fit_stops_it_at_the_first_iteration_and_reports_none(
        self,
    ) -> None:
        feature = self._feature("numba")
        token = CancelToken()
        token.cancel()
        recorder = _IterationRecorder()
        feature.progress_callback = recorder
        feature.cancel_token = token

        with pytest.raises(Cancelled):
            _ = _fit(feature, [_make_sequence_df("s1", n=120, seed=1)])

        assert recorder.epochs == []

    @pytest.mark.parametrize("backend", ["numba", "numpy"])
    def test_reporting_leaves_the_fitted_model_unchanged(self, backend: str) -> None:
        df = _make_sequence_df("s1", n=120, seed=1)
        plain = _fit(self._feature(backend), [df])
        watched = self._feature(backend)
        watched.progress_callback = _IterationRecorder()
        watched.cancel_token = CancelToken()
        _ = _fit(watched, [df])

        pd.testing.assert_frame_equal(plain.apply(df), watched.apply(df))

    def test_the_version_and_run_id_are_those_of_a_feature_that_reports_nothing(
        self,
    ) -> None:
        feature = self._feature("numba")
        before = feature.params.identity_dump()
        feature.progress_callback = _IterationRecorder()
        feature.cancel_token = CancelToken()

        assert feature.version == "0.5"
        assert feature.params.identity_dump() == before

    def test_a_run_cancelled_in_its_fit_is_recorded_cancelled(
        self, tmp_path: Path
    ) -> None:
        ds = make_dataset(tmp_path / "dataset")
        add_moving_tracks(ds, "convert-test.0.1-aaaaaaaaaa", "s1", "s2")
        speeds = run_feature(ds, SpeedAngvel())
        token = CancelToken()
        recorder = _IterationRecorder(token, cancel_after=1)
        feature = ArHmmFeature(
            inputs=ArHmmFeature.Inputs((speeds,)),
            params={"n_states": 3, "n_iter": 5, "n_restarts": 2, "backend": "numba"},
        )

        with pytest.raises(Cancelled):
            _ = run_feature(ds, feature, cancel_token=token, progress_callback=recorder)

        statuses = [
            run["status"]
            for run in read_runs(run_log_dir(ds.base_dir))
            if run["target"].startswith(feature.name)
        ]
        assert statuses == ["cancelled"]
        assert len(recorder.epochs) == 1


class _StatusReader(CancelToken):
    """A token that reads the request status of a step at each checkpoint.

    A fit reads its token before it reports an iteration, so each read sees the
    run-log as the earlier iterations left it.
    """

    def __init__(self, base_dir: Path, request: Request) -> None:
        super().__init__()
        self._base_dir = base_dir
        self._request = request
        self.reads: list[StepStatusWire] = []

    def raise_if_cancelled(self) -> None:
        self.reads.extend(request_status_wire(self._base_dir, self._request).steps)
        super().raise_if_cancelled()


def test_a_step_in_its_fit_phase_shows_its_restart_iteration_and_log_likelihood(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "dataset")
    add_moving_tracks(ds, "convert-test.0.1-aaaaaaaaaa", "s1", "s2")
    speeds = run_feature(ds, SpeedAngvel())
    n_iter, n_restarts = 5, 2
    feature = ArHmmFeature(
        inputs=ArHmmFeature.Inputs((speeds,)),
        params={
            "n_states": 3,
            "n_iter": n_iter,
            "n_restarts": n_restarts,
            "tol": 1e-12,
            "backend": "numba",
        },
    )
    request = Request(
        request_id="R1", recipe_digest="d" * 64, step_executions={"arhmm": "E1"}
    )
    reader = _StatusReader(ds.base_dir, request)

    _ = run_feature(ds, feature, execution_id="E1", cancel_token=reader)

    seen = [
        step.epoch_metrics
        for step in reader.reads
        if (step.status, step.phase) == ("running", "fit") and step.epoch_metrics
    ]
    assert seen
    for metrics in seen:
        assert set(metrics) == {"restart", "iteration", "n_iter", "log_likelihood"}
        assert metrics["n_iter"] == n_iter
        assert np.isfinite(metrics["log_likelihood"])
    assert {metrics["restart"] for metrics in seen} == {0.0, 1.0}
    # EM may converge before n_iter, so the status is compared with the last
    # iteration the fit reported rather than with n_iter - 1.
    reported = [
        record["metrics"]
        for record in read_run_records(run_log_dir(ds.base_dir), "E1")
        if record.get("ev") == "epoch"
    ]
    last = request_status_wire(ds.base_dir, request).steps[0]
    assert last.epoch_metrics == reported[-1]
    assert last.epoch_metrics["restart"] == n_restarts - 1
    assert last.epoch_metrics["iteration"] < n_iter


# --------------------------------------------------------------------------
# series: "recording"
# --------------------------------------------------------------------------


def _recording_feature(**params: object) -> ArHmmFeature:
    """A numpy AR-HMM that reads each series across a recording part."""
    return _make_feature("numpy", series="recording", n_states=3, n_iter=5, **params)


def _encoded(
    frames: Iterable[int], identity: int = 0, *, missing: Iterable[int] = ()
) -> pd.DataFrame:
    """Rows whose ``f0`` names their individual and frame, ``f1`` the frame.

    ``f0`` is NaN on the frames in *missing*, so a fit without standardizing
    shows each run by the frames it holds.
    """
    frame = np.asarray(list(frames), dtype=np.int64)
    f0 = identity * 1000.0 + frame
    f0[np.isin(frame, list(missing))] = np.nan
    return pd.DataFrame(
        {
            "frame": frame,
            "time": frame / 30.0,
            "id": identity,
            "group": "g",
            "sequence": "m",
            "f0": f0,
            "f1": frame * 0.5,
        }
    )


def _split(table: pd.DataFrame, cuts: Sequence[int]) -> list[tuple[str, pd.DataFrame]]:
    """Cut *table* into members at the frames in *cuts*, named ``g__m0``, ``g__m1``."""
    members: list[tuple[str, pd.DataFrame]] = []
    for position, (first, end) in enumerate(zip(cuts, cuts[1:], strict=False)):
        rows = table[(table["frame"] >= first) & (table["frame"] < end)]
        name = f"m{position}"
        members.append(
            (
                make_entry_key("g", name),
                rows.assign(sequence=name).reset_index(drop=True),
            )
        )
    return members


def _stream(
    members: list[tuple[str, pd.DataFrame]], parts: Sequence[str]
) -> InputStream:
    """The fit stream of *members*, one recording part named per member."""
    names = {key: part for (key, _), part in zip(members, parts, strict=True)}
    return InputStream(lambda: iter(members), len(members), parts=names)


def _whole(feat: ArHmmFeature, df: pd.DataFrame) -> SeriesWindow:
    """The window of a table that is one whole part."""
    context = feat.series_context(df)
    assert context is not None
    first, last = int(df["frame"].min()), int(df["frame"].max())
    return SeriesWindow(context, first, last, first, last, True, True)


def _decoded(feat: ArHmmFeature, df: pd.DataFrame) -> pd.DataFrame:
    return feat.apply_window(df, _whole(feat, df))


@pytest.fixture
def fitted_runs(monkeypatch: pytest.MonkeyPatch) -> list[np.ndarray]:
    """The sequences that each fit hands the model, in order."""
    seen: list[np.ndarray] = []
    real_fit = ARHMM.fit

    def spy(
        self: ARHMM,
        sequences: list[np.ndarray],
        *,
        on_iteration: IterationCallback | None = None,
    ) -> ARHMM:
        seen.extend(sequences)
        return real_fit(self, sequences, on_iteration=on_iteration)

    monkeypatch.setattr(ARHMM, "fit", spy)
    return seen


def _read(runs: list[np.ndarray]) -> list[list[float]]:
    """The ``f0`` of each fitted run."""
    return [run[:, 0].tolist() for run in runs]


def _span(first: int, last: int, identity: int = 0) -> list[float]:
    """The ``f0`` of an individual's rows on frames *first* to *last*."""
    return [identity * 1000.0 + frame for frame in range(first, last + 1)]


class TestRecordingRuns:
    """A missing frame, a non-finite input and a part's end each end a run."""

    def test_a_missing_frame_ends_a_run_that_spans_members(
        self, fitted_runs: list[np.ndarray]
    ) -> None:
        table = _encoded([frame for frame in range(20) if frame != 5])
        members = _split(table, [0, 10, 20])

        _recording_feature(standardize=False).fit(_stream(members, ["p", "p"]))

        assert _read(fitted_runs) == [_span(0, 4), _span(6, 19)]

    def test_a_non_finite_input_ends_a_run_that_spans_members(
        self, fitted_runs: list[np.ndarray]
    ) -> None:
        table = _encoded(range(20), missing=[7])
        members = _split(table, [0, 10, 20])

        _recording_feature(standardize=False).fit(_stream(members, ["p", "p"]))

        assert _read(fitted_runs) == [_span(0, 6), _span(8, 19)]

    def test_a_part_end_ends_a_run_and_a_shared_part_does_not(
        self, fitted_runs: list[np.ndarray]
    ) -> None:
        members = _split(_encoded(range(20)), [0, 10, 20])

        _recording_feature(standardize=False).fit(_stream(members, ["a", "b"]))
        _recording_feature(standardize=False).fit(_stream(members, ["a", "a"]))

        assert _read(fitted_runs) == [_span(0, 9), _span(10, 19), _span(0, 19)]

    def test_a_decimated_table_forms_runs_at_its_step(
        self, fitted_runs: list[np.ndarray]
    ) -> None:
        table = _encoded([frame for frame in range(0, 20, 2) if frame != 14])
        members = _split(table, [0, 10, 20])

        _recording_feature(standardize=False).fit(_stream(members, ["p", "p"]))

        assert _read(fitted_runs) == [
            [float(frame) for frame in range(0, 14, 2)],
            [16.0, 18.0],
        ]

    def test_the_fit_reads_runs_in_recording_part_key_and_frame_order(
        self, fitted_runs: list[np.ndarray]
    ) -> None:
        first = _encoded([frame for frame in range(40) if frame != 12], identity=0)
        second = _encoded([frame for frame in range(40) if frame != 25], identity=1)
        table = pd.concat([first, second]).sort_values(["frame", "id"])
        expected = [
            _span(0, 11),
            _span(13, 19),
            _span(0, 19, identity=1),
            _span(20, 39),
            _span(20, 24, identity=1),
            _span(26, 39, identity=1),
        ]

        coarse = _split(table, [0, 10, 20, 30, 40])
        _recording_feature(standardize=False).fit(_stream(coarse, ["a", "a", "b", "b"]))
        coarse_runs = _read(fitted_runs)
        fitted_runs.clear()
        fine = _split(table, list(range(0, 41, 5)))
        _recording_feature(standardize=False).fit(_stream(fine, ["a"] * 4 + ["b"] * 4))

        assert coarse_runs == expected
        assert _read(fitted_runs) == expected

    def test_the_fit_reads_runs_in_key_order_whatever_the_order_ids_first_appear_in(
        self, fitted_runs: list[np.ndarray]
    ) -> None:
        late = _encoded(range(35, 60), identity=1)
        early = _encoded([frame for frame in range(40) if frame != 12], identity=5)
        table = pd.concat([late, early]).sort_values(["id", "frame"])
        expected = [
            _span(35, 59, identity=1),
            _span(0, 11, identity=5),
            _span(13, 39, identity=5),
        ]

        for cuts in ([0, 30, 60], [0, 40, 60]):
            fitted_runs.clear()
            members = _split(table, cuts)
            _recording_feature(standardize=False).fit(_stream(members, ["p", "p"]))

            assert _read(fitted_runs) == expected

    def test_an_entry_fit_reads_series_in_the_order_their_ids_first_appear(
        self, fitted_runs: list[np.ndarray]
    ) -> None:
        table = pd.concat(
            [_encoded(range(30), identity=5), _encoded(range(30), identity=1)]
        )

        _ = _fit(
            _make_feature("numpy", standardize=False, n_states=3, n_iter=5), [table]
        )

        assert _read(fitted_runs) == [_span(0, 29, 5), _span(0, 29, 1)]


class TestRecordingExclusions:
    """Runs of ``n_lags`` rows or fewer, and non-finite rows, are counted."""

    @staticmethod
    def _table() -> pd.DataFrame:
        """Ten rows, a two-row run, a lone non-finite row, and ten more rows."""
        frames = [*range(10), 12, 13, 15, *range(17, 27)]
        return _encoded(frames, missing=[15])

    def test_the_fit_counts_what_it_excludes_and_records_it(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        members = _split(self._table(), [0, 14, 30])
        feat = _recording_feature(n_lags=2)

        feat.fit(_stream(members, ["p", "p"]))
        feat.save_state(tmp_path)

        bundle = ArHmmFeature.ModelArtifact().from_path(tmp_path / "arhmm_model.joblib")
        assert bundle.get("excluded") == {
            "nonfinite": 1,
            "short_run": 2,
            "short_runs": 1,
        }
        assert (
            "[arhmm] excluded from the fit: 1 rows with a non-finite input, "
            "2 rows in 1 runs of n_lags rows or fewer" in capsys.readouterr().err
        )

    def test_apply_counts_what_it_excludes(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        table = self._table()
        feat = _recording_feature(n_lags=2)
        feat.fit(_stream(_split(table, [0, 14, 30]), ["p", "p"]))
        _ = capsys.readouterr()

        result = _decoded(feat, table)

        assert result["frame"].tolist() == [*range(10), *range(17, 27)]
        assert (
            "[arhmm] excluded from decoding: 1 rows with a non-finite input, "
            "2 rows in 1 runs of n_lags rows or fewer" in capsys.readouterr().err
        )

    def test_a_run_is_short_by_the_rows_that_downsampling_keeps(self) -> None:
        table = _encoded(range(40))
        feat = _recording_feature(downsample_rate=2, n_lags=3)
        feat.fit(_stream(_split(table, [0, 40]), ["p"]))

        kept = _decoded(feat, _encoded(range(7)))
        short = _decoded(feat, _encoded(range(6)))

        assert len(kept) == 7
        assert short.empty

    def test_the_scaler_reads_the_fitted_runs_only(self, tmp_path: Path) -> None:
        table = self._table()
        table.loc[table["frame"].isin([12, 13]), ["f0", "f1"]] = 1e6
        table.loc[table["frame"] == 15, "f1"] = 1e6
        feat = _recording_feature(n_lags=2)

        feat.fit(_stream(_split(table, [0, 14, 30]), ["p", "p"]))
        feat.save_state(tmp_path)

        fitted = table[table["frame"].isin([*range(10), *range(17, 27)])]
        bundle = ArHmmFeature.ModelArtifact().from_path(tmp_path / "arhmm_model.joblib")
        mean, std = bundle["scaler_mean"], bundle["scaler_std"]
        assert mean is not None
        assert std is not None
        values = fitted[["f0", "f1"]].to_numpy(dtype=np.float64)
        np.testing.assert_allclose(mean, values.mean(axis=0))
        np.testing.assert_allclose(std, values.std(axis=0))

    def test_nothing_is_filled_with_zero_in_the_fit_or_in_decoding(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def refuse(arr: np.ndarray, fill: np.ndarray | float) -> np.ndarray:
            msg = "a missing value was filled"
            raise AssertionError(msg)

        monkeypatch.setattr(
            "mosaic.behavior.feature_library.arhmm._fill_missing", refuse
        )
        feat = _recording_feature()
        feat.fit(_stream(_split(self._table(), [0, 14, 30]), ["p", "p"]))

        assert not _decoded(feat, self._table()).empty

    def test_the_entry_fit_records_no_exclusions(self, tmp_path: Path) -> None:
        feat = _fit(_make_feature("numpy"), [_make_sequence_df("s1")])
        feat.save_state(tmp_path)

        bundle = ArHmmFeature.ModelArtifact().from_path(tmp_path / "arhmm_model.joblib")
        assert "excluded" not in bundle


def _walk_members(cuts: Sequence[int]) -> list[tuple[str, pd.DataFrame]]:
    """The 400 frames of one two-regime walk, cut at *cuts*."""
    return _split(_make_sequence_df("m", n=400, seed=2), cuts)


class TestRecordingDecoding:
    @pytest.fixture
    def fitted(self) -> ArHmmFeature:
        members = _walk_members([0, 100, 200, 300, 400])
        feat = _recording_feature()
        feat.fit(_stream(members, ["p"] * 4))
        return feat

    @staticmethod
    def _table(**changes: dict[int, float]) -> pd.DataFrame:
        table = _make_sequence_df("m", n=400, seed=2)
        for column, values in changes.items():
            for frame, value in values.items():
                table.loc[table["frame"] == frame, column] = value
        return table

    def test_a_gapless_table_decodes_as_the_entry_fit_decodes_it(self) -> None:
        table = _make_sequence_df("m", n=400, seed=2)
        by_entry = _fit(_make_feature("numpy", n_states=3, n_iter=5), [table])
        across = _recording_feature()
        across.fit(_stream(_split(table, [0, 200, 400]), ["p", "p"]))

        pd.testing.assert_frame_equal(across.apply(table), by_entry.apply(table))

    def test_a_non_finite_row_has_no_state_and_moves_none(
        self, fitted: ArHmmFeature
    ) -> None:
        table = self._table(f1={150: np.nan})
        before = table[table["frame"] < 150]
        after = table[table["frame"] > 150]

        result = _decoded(fitted, table)

        assert 150 not in result["frame"].tolist()
        assert len(result) == len(table) - 1
        np.testing.assert_array_equal(
            result["syllable"].to_numpy(),
            np.concatenate(
                [
                    _decoded(fitted, before)["syllable"].to_numpy(),
                    _decoded(fitted, after)["syllable"].to_numpy(),
                ]
            ),
        )

    def test_a_missing_frame_ends_a_run_in_decoding(self, fitted: ArHmmFeature) -> None:
        table = self._table()
        gapped = table[table["frame"] != 150]

        result = _decoded(fitted, gapped)

        np.testing.assert_array_equal(
            result["syllable"].to_numpy(),
            np.concatenate(
                [
                    _decoded(fitted, table[table["frame"] < 150])[
                        "syllable"
                    ].to_numpy(),
                    _decoded(fitted, table[table["frame"] > 150])[
                        "syllable"
                    ].to_numpy(),
                ]
            ),
        )

    def test_a_downsampled_run_gives_every_row_its_sampled_state(self) -> None:
        feat = _recording_feature(downsample_rate=2)
        feat.fit(_stream(_walk_members([0, 400]), ["p"]))
        table = self._table()
        table = table[table["frame"] < 101]

        states = _decoded(feat, table)["syllable"].to_numpy()

        assert len(states) == 101
        np.testing.assert_array_equal(states[0:100:2], states[1:101:2])

    def test_the_states_keep_the_frame_and_identity_columns(
        self, fitted: ArHmmFeature
    ) -> None:
        result = _decoded(fitted, self._table())

        assert list(result.columns) == [
            "frame",
            "syllable",
            "id",
            "group",
            "sequence",
            "time",
        ]

    def test_a_decimated_table_decodes_as_one_run(self) -> None:
        table = _encoded(range(0, 80, 2))
        feat = _recording_feature()
        feat.fit(_stream(_split(table, [0, 40, 80]), ["p", "p"]))

        assert len(_decoded(feat, table)) == len(table)

    def test_apply_reads_its_table_as_one_whole_part(
        self, fitted: ArHmmFeature
    ) -> None:
        table = self._table(f1={150: np.nan})

        pd.testing.assert_frame_equal(fitted.apply(table), _decoded(fitted, table))


class TestRecordingRefusals:
    def test_decoding_without_a_model_is_refused(self) -> None:
        feat = _recording_feature()
        table = _encoded(range(10))

        with pytest.raises(RuntimeError, match="AR-HMM not fitted"):
            _ = feat.apply_window(
                table,
                SeriesWindow(SeriesContext(until_break=True), 0, 9, 0, 9, True, True),
            )

    def test_restarting_frames_refuse_the_fit_naming_the_members(self) -> None:
        members = _split(_encoded(range(10)), [0, 10])
        again = _split(_encoded(range(10)), [0, 10])[0][1].assign(sequence="m1")
        members.append((make_entry_key("g", "m1"), again))

        with pytest.raises(SeriesPartRefused, match=r"g__m1.*does not follow g__m0"):
            _recording_feature().fit(_stream(members, ["p", "p"]))

    def test_differing_steps_refuse_the_fit_naming_the_members(self) -> None:
        table = pd.concat([_encoded(range(10)), _encoded(range(10, 20, 2))])
        members = _split(table, [0, 10, 20])

        with pytest.raises(
            SeriesPartRefused, match=r"g__m0 \(step 1\), g__m1 \(step 2\)"
        ):
            _recording_feature().fit(_stream(members, ["p", "p"]))

    def test_steps_that_differ_across_parts_are_read_by_each_part(
        self, fitted_runs: list[np.ndarray]
    ) -> None:
        table = pd.concat([_encoded(range(10)), _encoded(range(10, 20, 2))])
        members = _split(table, [0, 10, 20])

        _recording_feature(standardize=False).fit(_stream(members, ["a", "b"]))

        assert _read(fitted_runs) == [_span(0, 9), _span(10, 18)[::2]]

    def test_an_entry_without_frame_refuses_the_fit_naming_the_feature(self) -> None:
        members = [
            (key, df.drop(columns="frame"))
            for key, df in _split(_encoded(range(20)), [0, 20])
        ]

        with pytest.raises(SeriesPartRefused, match=r"^arhmm: series 'recording'"):
            _recording_feature().fit(_stream(members, ["p"]))

    def test_decoding_a_table_without_frame_is_refused(self) -> None:
        table = _encoded(range(40))
        feat = _recording_feature()
        feat.fit(_stream(_split(table, [0, 40]), ["p"]))

        with pytest.raises(SeriesPartRefused, match=r"^arhmm: series 'recording'"):
            _ = feat.apply_window(
                table.drop(columns="frame"),
                SeriesWindow(SeriesContext(until_break=True), 0, 39, 0, 39, True, True),
            )

    def test_an_entry_without_frame_is_read_as_before_under_entry(self) -> None:
        df = _make_sequence_df("s1").drop(columns="frame")

        with pytest.raises(KeyError, match="frame"):
            _ = _fit(_make_feature("numpy"), [df])

    def test_a_stream_without_parts_is_refused(self) -> None:
        members = _split(_encoded(range(20)), [0, 20])

        with pytest.raises(ValueError, match="recording part of each entry"):
            _recording_feature().fit(InputStream(lambda: iter(members), len(members)))


class TestSeriesContext:
    def test_it_is_none_under_entry(self) -> None:
        assert _make_feature().series_context(_make_sequence_df()) is None

    def test_it_reads_until_a_break_of_the_fit_columns(self) -> None:
        feat = _recording_feature(columns=["f2", "f0"])

        assert feat.series_context(_make_sequence_df()) == SeriesContext(
            until_break=True, breaks_on=("f0", "f2")
        )

    def test_it_refuses_a_table_without_frame(self) -> None:
        with pytest.raises(SeriesPartRefused, match=r"^arhmm: series 'recording'"):
            _ = _recording_feature().series_context(
                _make_sequence_df().drop(columns="frame")
            )


class TestSeriesParam:
    def test_series_enters_the_identity_only_when_it_is_recording(self) -> None:
        default = ArHmmFeature.Params().identity_dump()

        assert "series" not in default
        assert ArHmmFeature.Params(series="entry").identity_dump() == default
        assert ArHmmFeature.Params(series="recording").identity_dump()["series"] == (
            "recording"
        )

    def test_a_bundle_without_exclusions_applies_under_either_value(
        self, tmp_path: Path
    ) -> None:
        table = _make_sequence_df("m", n=400, seed=2)
        _fit(_make_feature("numpy", n_states=3, n_iter=5), [table]).save_state(tmp_path)

        by_entry = _make_feature("numpy")
        across = _recording_feature()

        assert by_entry.load_state(tmp_path, {}, {})
        assert across.load_state(tmp_path, {}, {})
        assert len(by_entry.apply(table)) == len(table)
        assert len(across.apply(table)) == len(table)


# --------------------------------------------------------------------------
# One recording cut two ways, through run_feature
# --------------------------------------------------------------------------

CUT_FRAMES = 120
OTHER_GROUP = "rec2"
# Individual 0 loses a frame inside a member and two that straddle the middle cut,
# and individual 1 loses two that straddle the quarter cut at frame 30.
BLANKED = {0: (10, 59, 60), 1: (29, 30)}


def _cut_two_ways(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[DividedRecording, DividedRecording]:
    """Write one dataset holding the same signal as four members and as two."""
    quarters = divided_recording(
        root, monkeypatch, members=4, total_rows=CUT_FRAMES, n_ids=2
    )
    halves = divided_recording(
        root,
        monkeypatch,
        members=2,
        total_rows=CUT_FRAMES,
        n_ids=2,
        group=OTHER_GROUP,
        ds=quarters.ds,
        continuous_groups=[RECORDING_GROUP, OTHER_GROUP],
    )
    write_signal_tracks(halves)
    for recording in (quarters, halves):
        for individual, frames in BLANKED.items():
            blank_signal(recording, individual, frames)
    return quarters, halves


def _across_recording(signal: Result, **params: object) -> ArHmmFeature:
    return ArHmmFeature(
        inputs=ArHmmFeature.Inputs((signal,)),
        params={
            "series": "recording",
            "columns": ["u", "v"],
            "n_states": 3,
            "n_iter": 5,
            "backend": "numpy",
            **params,
        },
    )


def _states(outputs: dict[str, pd.DataFrame], group: str) -> pd.Series:
    """The syllable of each ``(id, frame)`` that the entries of *group* decoded."""
    table = pd.concat(outputs.values(), ignore_index=True)
    table = table[table["group"] == group]
    return table.set_index(["id", "frame"])["syllable"].sort_index()


class TestRepartitionInvariance:
    @pytest.fixture
    def cuts(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> tuple[DividedRecording, DividedRecording]:
        return _cut_two_ways(tmp_path / "dataset", monkeypatch)

    @staticmethod
    def _assert_same_decoding(first: pd.Series, second: pd.Series) -> None:
        pd.testing.assert_series_equal(first, second, check_names=False)
        decoded = set(first.index.tolist())
        assert len(decoded) < 2 * CUT_FRAMES
        for individual, frames in BLANKED.items():
            assert not decoded & {(individual, frame) for frame in frames}
        assert {(0, 29), (0, 30), (1, 59), (1, 60)} <= decoded
        assert len(set(first.tolist())) > 1

    def test_one_model_applied_to_both_cuts_gives_the_same_states(
        self, cuts: tuple[DividedRecording, DividedRecording]
    ) -> None:
        quarters, halves = cuts
        ds = quarters.ds
        signal = doubled_signal(ds)
        fitted = run_feature(
            ds,
            _across_recording(signal),
            scope=Scope(entries=list(quarters.entries)),
        )

        applied = run_feature(
            ds, _across_recording(signal, model=model_reference(fitted))
        )

        outputs = result_outputs(ds, applied)
        assert len(outputs) == len(quarters.entries) + len(halves.entries)
        self._assert_same_decoding(
            _states(outputs, RECORDING_GROUP), _states(outputs, OTHER_GROUP)
        )

    def test_a_fit_on_each_cut_gives_the_same_states(
        self, cuts: tuple[DividedRecording, DividedRecording]
    ) -> None:
        quarters, halves = cuts
        ds = quarters.ds

        signal = doubled_signal(ds)
        fit_quarters = run_feature(
            ds,
            _across_recording(signal),
            scope=Scope(entries=list(quarters.entries)),
        )
        fit_halves = run_feature(
            ds,
            _across_recording(signal),
            scope=Scope(entries=list(halves.entries)),
        )

        self._assert_same_decoding(
            _states(result_outputs(ds, fit_quarters), RECORDING_GROUP),
            _states(result_outputs(ds, fit_halves), OTHER_GROUP),
        )


class TestFirstAppearanceOrder:
    """The runs a fit reads do not depend on which member an individual enters in."""

    @staticmethod
    def _model_of(ds: Dataset, fitted: Result) -> ARHMM:
        bundle = ArHmmFeature.ModelArtifact().from_path(
            result_run_root(ds, fitted) / "arhmm_model.joblib"
        )
        return bundle["model"]

    def test_a_fit_on_each_cut_of_a_recording_whose_individuals_enter_late_agrees(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        quarters, halves = _cut_two_ways(tmp_path / "dataset", monkeypatch)
        ds = quarters.ds
        for recording in (quarters, halves):
            drop_individual_rows(recording, 0, range(45))
            store_by_individual(recording)
        signal = doubled_signal(ds)

        fit_quarters = run_feature(
            ds, _across_recording(signal), scope=Scope(entries=list(quarters.entries))
        )
        fit_halves = run_feature(
            ds, _across_recording(signal), scope=Scope(entries=list(halves.entries))
        )

        by_quarters = self._model_of(ds, fit_quarters)
        by_halves = self._model_of(ds, fit_halves)
        for name in ("A_", "Q_", "log_transmat_", "log_startprob_"):
            np.testing.assert_allclose(
                getattr(by_quarters, name), getattr(by_halves, name), rtol=1e-9
            )
        states = _states(result_outputs(ds, fit_quarters), RECORDING_GROUP)
        pd.testing.assert_series_equal(
            states,
            _states(result_outputs(ds, fit_halves), OTHER_GROUP),
            check_names=False,
        )
        assert (0, 44) not in states.index
        assert (0, 45) in states.index
        assert len(set(states.tolist())) > 1


# --------------------------------------------------------------------------
# The fit's record of each training entry's recording part
# --------------------------------------------------------------------------

PART_FRAMES = 120


def _gapped_recording(root: Path, monkeypatch: pytest.MonkeyPatch) -> DividedRecording:
    """Four members of one recording with a gap before the third."""
    recording = divided_recording(
        root,
        monkeypatch,
        members=4,
        total_rows=PART_FRAMES,
        n_ids=2,
        breaks_before=(2,),
    )
    write_signal_tracks(recording)
    _ = record_compositions(recording)
    return recording


def _fill_the_gap(recording: DividedRecording) -> None:
    """Write the member that the gap lacks, and derive its signal as the others'."""
    _ = fill_break(recording, "s01b", 2 * recording.rows_per_member)
    _ = record_compositions(recording)
    _ = doubled_signal(recording.ds)


def _spy_fits(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Record each AR-HMM fit from now on, ``True`` for one given a ``model``."""
    fits: list[bool] = []
    real = ArHmmFeature.fit

    def fit(self: ArHmmFeature, inputs: InputStream) -> None:
        fits.append(self.params.model is not None)
        real(self, inputs)

    monkeypatch.setattr(ArHmmFeature, "fit", fit)
    return fits


class TestFitRecordsRecordingPart:
    @pytest.fixture
    def recording(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> DividedRecording:
        return _gapped_recording(tmp_path / "dataset", monkeypatch)

    @staticmethod
    def _fit(recording: DividedRecording, **params: object) -> Result:
        """Fit over every member, under the run id that scope gives."""
        return run_feature(
            recording.ds,
            _across_recording(doubled_signal(recording.ds), **params),
            scope=Scope(entries=list(recording.entries)),
        )

    def test_a_recording_fit_records_the_part_of_each_training_entry(
        self, recording: DividedRecording
    ) -> None:
        fitted = self._fit(recording)

        parts = fit_parts(recording.ds, fitted)

        assert parts["s00"] == parts["s01"] != ""
        assert parts["s02"] == parts["s03"] != ""
        assert parts["s00"] != parts["s02"]
        assert parts["s00"] == f"rec/{make_entry_key(*recording.entry(0))}"
        assert parts["s02"] == f"rec/{make_entry_key(*recording.entry(2))}"

    def test_an_entry_fit_records_no_part(self, recording: DividedRecording) -> None:
        fitted = self._fit(recording, series="entry")

        text = (result_run_root(recording.ds, fitted) / FIT_SCOPE_NAME).read_text()

        assert '"part"' not in text
        assert set(fit_parts(recording.ds, fitted).values()) == {""}

    def test_a_run_given_a_model_records_no_fit_and_fits_nothing(
        self, recording: DividedRecording, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fitted = self._fit(recording)
        fits = _spy_fits(monkeypatch)

        applied = self._fit(recording, model=model_reference(fitted))

        assert fits == []
        assert not (result_run_root(recording.ds, applied) / FIT_SCOPE_NAME).exists()

    def test_a_break_filled_under_a_recording_fit_moves_the_entries_it_rejoined(
        self, recording: DividedRecording, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fitted = self._fit(recording)
        was = fit_parts(recording.ds, fitted)
        assert fit_drift_of(recording.ds, fitted).moved == ()
        _fill_the_gap(recording)
        fits = _spy_fits(monkeypatch)

        drift = fit_drift_of(recording.ds, fitted)

        assert drift == FitDrift(
            link_id="",
            recorded=True,
            moved=recording.entries[2:],
            dropped=(),
            refitted=(),
        )
        assert fits == []
        again = self._fit(recording)
        assert again.run_id == fitted.run_id
        assert fits == [False]
        now = fit_parts(recording.ds, again)
        assert now["s00"] == now["s01"] == now["s02"] == now["s03"] == was["s00"]
        assert not fit_drift_of(recording.ds, again).drifted

    def test_a_break_filled_under_an_entry_fit_moves_nothing(
        self, recording: DividedRecording, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fitted = self._fit(recording, series="entry")
        record = (result_run_root(recording.ds, fitted) / FIT_SCOPE_NAME).read_bytes()
        _fill_the_gap(recording)
        fits = _spy_fits(monkeypatch)

        again = self._fit(recording, series="entry")

        assert again.run_id == fitted.run_id
        assert fits == []
        assert not fit_drift_of(recording.ds, again).drifted
        assert (result_run_root(recording.ds, again) / FIT_SCOPE_NAME).read_bytes() == (
            record
        )
