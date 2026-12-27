"""Tests for ExtractTemplates feature."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pytest

from mosaic.behavior.feature_library.extract_templates import ExtractTemplates
from mosaic.behavior.feature_library.nearestneighbor import NearestNeighbor
from mosaic.core.pipeline.types import InputStream, Result
from tests.helpers import (
    load_results_after_each_failed_write,
    run_id_digest,
    track_table,
)

InputFactory = Callable[[], Iterator[tuple[str, pd.DataFrame]]]


# --- Helpers ---


def _make_feature(
    inputs: ExtractTemplates.Inputs | None = None,
    params: dict[str, object] | None = None,
) -> ExtractTemplates:
    if inputs is None:
        inputs = ExtractTemplates.Inputs((Result(feature="speed-angvel"),))
    return ExtractTemplates(inputs=inputs, params=params)


def _make_df(
    n_rows: int,
    n_features: int = 3,
    sequence: str = "seq_a",
    group: str = "grp_a",
    offset: float = 0.0,
) -> pd.DataFrame:
    """Build a DataFrame with metadata columns and n_features numeric columns."""
    rng = np.random.default_rng(hash((sequence, n_rows)) % 2**32)
    data: dict[str, object] = {
        "frame": np.arange(n_rows),
        "time": np.arange(n_rows, dtype=float) / 30.0,
        "id": np.zeros(n_rows, dtype=int),
        "group": [group] * n_rows,
        "sequence": [sequence] * n_rows,
    }
    for i in range(n_features):
        data[f"feat_{i}"] = rng.standard_normal(n_rows) + offset
    return pd.DataFrame(data)


def _make_factory(
    entries: list[tuple[str, pd.DataFrame]],
) -> InputFactory:
    """Wrap a list of (key, df) pairs into an iterator factory."""

    def factory() -> Iterator[tuple[str, pd.DataFrame]]:
        yield from entries

    return factory


def _fit_and_save(
    feat: ExtractTemplates,
    factory: InputFactory,
    run_root: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit, save, and read back both artifacts."""
    feat.fit(factory)
    feat.save_state(run_root)

    templates = pd.read_parquet(run_root / "templates.parquet")
    provenance = pd.read_parquet(run_root / "template_provenance.parquet")
    return templates, provenance


# --- Exact allocation ---


class TestExactAllocation:
    """Tests for _fit_exact via allocation='exact'."""

    def test_exact_provenance_proportional(self, tmp_path: Path) -> None:
        """Provenance counts should be proportional to entry sizes."""
        df_a = _make_df(100, sequence="seq_a", group="grp_a")
        df_b = _make_df(200, sequence="seq_b", group="grp_b")
        df_c = _make_df(300, sequence="seq_c", group="grp_c")

        pool_size = 60
        feat = _make_feature(
            params={
                "n_templates": pool_size,
                "pool": {"allocation": "exact", "size": pool_size},
            }
        )

        templates, provenance = _fit_and_save(
            feat,
            _make_factory([("a", df_a), ("b", df_b), ("c", df_c)]),
            tmp_path,
        )

        assert len(templates) == pool_size

        prov = provenance.set_index("sequence")
        # 100/600 * 60 = 10, 200/600 * 60 = 20, 300/600 * 60 = 30
        assert prov.loc["seq_a", "count"] == 10
        assert prov.loc["seq_b", "count"] == 20
        assert prov.loc["seq_c", "count"] == 30

    def test_exact_provenance_proportions_sum_to_one(self, tmp_path: Path) -> None:
        df_a = _make_df(50, sequence="seq_a")
        df_b = _make_df(150, sequence="seq_b")

        feat = _make_feature(
            params={
                "n_templates": 40,
                "pool": {"allocation": "exact", "size": 40},
            }
        )
        _, provenance = _fit_and_save(
            feat,
            _make_factory([("a", df_a), ("b", df_b)]),
            tmp_path,
        )

        assert abs(provenance["proportion"].sum() - 1.0) < 1e-9

    def test_exact_small_entry_gets_all_rows(self, tmp_path: Path) -> None:
        """If an entry has fewer rows than its quota, all rows go in."""
        # 3/30 * 30 = 3 quota, entry has exactly 3 rows -> all included
        df_small = _make_df(3, sequence="seq_small")
        df_big = _make_df(27, sequence="seq_big")

        feat = _make_feature(
            params={
                "n_templates": 30,
                "pool": {"allocation": "exact", "size": 30},
            }
        )
        _, provenance = _fit_and_save(
            feat,
            _make_factory([("s", df_small), ("b", df_big)]),
            tmp_path,
        )

        prov = provenance.set_index("sequence")
        assert prov.loc["seq_small", "count"] == 3

    def test_exact_tiny_entry_gets_zero_quota(self, tmp_path: Path) -> None:
        """An entry too small for a proportional share gets 0 templates
        but still appears in provenance. The pool stays one row short."""
        # 5/505 * 50 = 0.49 -> int truncates to 0
        df_tiny = _make_df(5, sequence="seq_tiny")
        df_big = _make_df(500, sequence="seq_big")

        feat = _make_feature(
            params={
                "n_templates": 50,
                "pool": {"allocation": "exact", "size": 50},
            }
        )
        _, provenance = _fit_and_save(
            feat,
            _make_factory([("t", df_tiny), ("b", df_big)]),
            tmp_path,
        )

        prov = provenance.set_index("sequence")
        assert prov.loc["seq_tiny", "count"] == 0
        assert prov.loc["seq_tiny", "proportion"] == 0.0
        assert prov.loc["seq_big", "count"] == 49

    @pytest.mark.parametrize("strategy", ["random", "farthest_first"])
    def test_exact_pool_smaller_than_the_entries_is_filled(
        self, tmp_path: Path, strategy: Strategy
    ) -> None:
        """Where every share rounds down to 0, the longest entries give one row each."""
        rows = {"seq_a": 20, "seq_b": 40, "seq_c": 30, "seq_d": 40, "seq_e": 10}
        feat = _make_feature(
            params={
                "n_templates": 2,
                "strategy": strategy,
                "pool": {"allocation": "exact", "size": 3},
            }
        )
        templates, provenance = _fit_and_save(
            feat,
            _make_factory(
                [(name, _make_df(count, sequence=name)) for name, count in rows.items()]
            ),
            tmp_path,
        )

        counts = provenance.set_index("sequence")["count"].to_dict()
        longest = {"seq_b", "seq_c", "seq_d"}
        assert {name for name, count in counts.items() if count} <= longest
        assert set(counts.values()) <= {0, 1}
        assert len(templates) == (3 if strategy == "random" else 2)

    @pytest.mark.parametrize("max_entry_fraction", [None, 0.01])
    def test_exact_pool_of_one_row_per_entry(
        self, tmp_path: Path, max_entry_fraction: float | None
    ) -> None:
        """Equal entries give one row each, though 1/49 * 49 is below 1 in floats."""
        entries = [
            (f"e{index}", _make_df(10, sequence=f"seq_{index}")) for index in range(49)
        ]
        feat = _make_feature(
            params={
                "n_templates": 49,
                "pool": {
                    "allocation": "exact",
                    "max_entry_fraction": max_entry_fraction,
                },
            }
        )
        _, provenance = _fit_and_save(feat, _make_factory(entries), tmp_path)

        assert provenance["count"].tolist() == [1] * 49

    def test_exact_skips_an_entry_without_rows(self, tmp_path: Path) -> None:
        """An entry with no finite row gives none to a pool smaller than the entries."""
        empty = _make_df(50, sequence="seq_empty")
        empty["feat_0"] = np.nan
        entries = [("empty", empty)] + [
            (name, _make_df(10, sequence=name)) for name in ("seq_a", "seq_b", "seq_c")
        ]
        feat = _make_feature(params={"n_templates": 2, "pool": {"allocation": "exact"}})
        _, provenance = _fit_and_save(feat, _make_factory(entries), tmp_path)

        assert provenance["count"].tolist() == [0, 1, 1, 0]

    def test_exact_preserves_feature_columns(self, tmp_path: Path) -> None:
        df = _make_df(100, n_features=5, sequence="seq_a")

        feat = _make_feature(
            params={
                "n_templates": 20,
                "pool": {"allocation": "exact"},
            }
        )
        templates, _ = _fit_and_save(
            feat,
            _make_factory([("a", df)]),
            tmp_path,
        )

        assert len(templates.columns) == 5
        assert templates.shape == (20, 5)

    def test_exact_with_max_entry_fraction(self, tmp_path: Path) -> None:
        """Cap should limit large entries."""
        df_big = _make_df(900, sequence="seq_big")
        df_small = _make_df(100, sequence="seq_small")

        feat = _make_feature(
            params={
                "n_templates": 100,
                "pool": {
                    "allocation": "exact",
                    "size": 100,
                    "max_entry_fraction": 0.5,
                },
            }
        )
        _, provenance = _fit_and_save(
            feat,
            _make_factory([("big", df_big), ("small", df_small)]),
            tmp_path,
        )

        big_count = provenance.loc[provenance["sequence"] == "seq_big", "count"].item()
        assert big_count <= 50


# --- Reservoir allocation ---


class TestReservoirAllocation:
    """Tests for _fit_reservoir (default allocation)."""

    def test_reservoir_all_data_fits(self, tmp_path: Path) -> None:
        """When total rows < pool_size, all data goes in unsampled."""
        df_a = _make_df(10, sequence="seq_a")
        df_b = _make_df(15, sequence="seq_b")

        feat = _make_feature(
            params={
                "n_templates": 100,
                "pool": {"size": 100},
            }
        )
        templates, provenance = _fit_and_save(
            feat,
            _make_factory([("a", df_a), ("b", df_b)]),
            tmp_path,
        )

        assert len(templates) == 25  # 10 + 15

        prov = provenance.set_index("sequence")
        assert prov.loc["seq_a", "count"] == 10
        assert prov.loc["seq_b", "count"] == 15

    def test_reservoir_output_shape(self, tmp_path: Path) -> None:
        """When total rows > pool_size, output has exactly pool_size rows."""
        entries = [(f"e{i}", _make_df(100, sequence=f"seq_{i}")) for i in range(10)]
        pool_size = 200
        feat = _make_feature(
            params={
                "n_templates": pool_size,
                "pool": {"size": pool_size},
            }
        )
        templates, _ = _fit_and_save(
            feat,
            _make_factory(entries),
            tmp_path,
        )

        assert len(templates) == pool_size

    def test_reservoir_all_entries_represented(self, tmp_path: Path) -> None:
        """With enough pool, all entries should appear in provenance."""
        entries = [(f"e{i}", _make_df(50, sequence=f"seq_{i}")) for i in range(5)]
        feat = _make_feature(
            params={
                "n_templates": 200,
                "pool": {"size": 200},
            }
        )
        _, provenance = _fit_and_save(
            feat,
            _make_factory(entries),
            tmp_path,
        )

        assert len(provenance) == 5

    def test_reservoir_deterministic_with_seed(self, tmp_path: Path) -> None:
        """Same seed should produce identical results."""
        entries = [(f"e{i}", _make_df(200, sequence=f"seq_{i}")) for i in range(5)]

        results: list[pd.DataFrame] = []
        for run in range(2):
            run_root = tmp_path / f"run_{run}"
            feat = _make_feature(
                params={
                    "n_templates": 100,
                    "pool": {"size": 100},
                    "random_state": 123,
                }
            )
            templates, _ = _fit_and_save(
                feat,
                _make_factory(entries),
                run_root,
            )
            results.append(templates)

        pd.testing.assert_frame_equal(results[0], results[1])

    def test_reservoir_default_pool_size_equals_n_templates(
        self, tmp_path: Path
    ) -> None:
        """When pool.size is None, pool defaults to n_templates."""
        df = _make_df(50, sequence="seq_a")

        feat = _make_feature(params={"n_templates": 20})
        templates, _ = _fit_and_save(
            feat,
            _make_factory([("a", df)]),
            tmp_path,
        )

        assert len(templates) == 20


# --- Farthest-first selection ---


class TestFarthestFirst:
    """Tests for farthest-first template selection."""

    def test_farthest_first_picks_spread_points(self, tmp_path: Path) -> None:
        """Given corners of a square, farthest-first should pick all 4."""
        # Build a pool with 4 corners + 6 near-center points
        corners = np.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 1.0],
            ]
        )
        center_noise = np.random.default_rng(0).normal(0.5, 0.01, (6, 2))
        pool = np.vstack([corners, center_noise])

        n = pool.shape[0]
        data: dict[str, object] = {
            "frame": np.arange(n),
            "time": np.arange(n, dtype=float),
            "id": np.zeros(n, dtype=int),
            "group": ["grp"] * n,
            "sequence": ["seq"] * n,
            "feat_0": pool[:, 0],
            "feat_1": pool[:, 1],
        }
        df = pd.DataFrame(data)

        feat = _make_feature(
            params={
                "n_templates": 4,
                "strategy": "farthest_first",
                "pool": {"size": n},
            }
        )
        templates, _ = _fit_and_save(
            feat,
            _make_factory([("a", df)]),
            tmp_path,
        )

        assert templates.shape == (4, 2)

        selected = templates.to_numpy()
        for corner in corners:
            dists = np.linalg.norm(selected - corner, axis=1)
            assert dists.min() < 0.05, f"corner {corner} not selected"

    def test_farthest_first_with_pool_larger_than_n_templates(
        self, tmp_path: Path
    ) -> None:
        """Pool > n_templates: reservoir fills pool, then ff selects."""
        entries = [
            (f"e{i}", _make_df(100, sequence=f"seq_{i}", offset=i * 10.0))
            for i in range(5)
        ]
        feat = _make_feature(
            params={
                "n_templates": 50,
                "strategy": "farthest_first",
                "pool": {"size": 200},
            }
        )
        templates, _ = _fit_and_save(
            feat,
            _make_factory(entries),
            tmp_path,
        )

        assert len(templates) == 50

    def test_farthest_first_provenance_tracks_selection(self, tmp_path: Path) -> None:
        """Provenance should reflect counts after ff selection, not pool."""
        df_a = _make_df(50, sequence="seq_a", offset=0.0)
        df_b = _make_df(50, sequence="seq_b", offset=100.0)

        feat = _make_feature(
            params={
                "n_templates": 10,
                "strategy": "farthest_first",
                "pool": {"size": 100},
            }
        )
        _, provenance = _fit_and_save(
            feat,
            _make_factory([("a", df_a), ("b", df_b)]),
            tmp_path,
        )

        assert provenance["count"].sum() == 10

    def test_farthest_first_over_nearest_neighbor_output_writes_no_neighbor_id(
        self, tmp_path: Path
    ) -> None:
        """A neighbor's track id neither selects the templates nor is written."""
        entries = [
            (sequence, NearestNeighbor().apply(track_table("g", sequence, n_ids=3)))
            for sequence in ("s1", "s2")
        ]
        feat = _make_feature(
            inputs=ExtractTemplates.Inputs((Result(feature="nearest-neighbor"),)),
            params={
                "n_templates": 10,
                "strategy": "farthest_first",
                "pool": {"size": 40},
            },
        )
        templates, _ = _fit_and_save(feat, _make_factory(entries), tmp_path)

        assert len(templates) == 10
        assert list(templates.columns) == [
            "nn_delta_x",
            "nn_delta_x_ego",
            "nn_delta_y",
            "nn_delta_y_ego",
            "nn_dist",
        ]


# --- Named columns ---


class TestColumns:
    """``columns`` names the payload columns that the templates sample."""

    def _entries(self) -> list[tuple[str, pd.DataFrame]]:
        return [
            ("a", _make_df(30, sequence="seq_a")),
            ("b", _make_df(20, sequence="seq_b")),
        ]

    def test_the_templates_hold_only_the_named_columns(self, tmp_path: Path) -> None:
        """Both runs keep every row in one order, because every row fits the pool."""
        every, _ = _fit_and_save(
            _make_feature(params={"n_templates": 50}),
            _make_factory(self._entries()),
            tmp_path / "every",
        )
        named, _ = _fit_and_save(
            _make_feature(params={"n_templates": 50, "columns": ["feat_2", "feat_0"]}),
            _make_factory(self._entries()),
            tmp_path / "named",
        )

        assert list(every.columns) == ["feat_0", "feat_1", "feat_2"]
        pd.testing.assert_frame_equal(named, every[["feat_0", "feat_2"]])

    def test_an_unnamed_column_drops_no_row(self, tmp_path: Path) -> None:
        """Only a named column decides which rows are finite."""
        df = _with_edges(_make_df(30, sequence="seq_a"), 3)
        feat = _make_feature(params={"n_templates": 50, "columns": ["feat_2"]})

        templates, provenance = _fit_and_save(
            feat, _make_factory([("a", df)]), tmp_path
        )

        assert list(templates.columns) == ["feat_2"]
        assert len(templates) == 30
        assert provenance.iloc[0]["dropped"] == 0

    @pytest.mark.parametrize(
        ("named", "reason"),
        [
            (["feat_0", "frame"], "Identity or bookkeeping columns: ['frame']."),
            (["feat_0", "feat_9"], "Not a numeric column of the input: ['feat_9']."),
        ],
        ids=["identity", "absent"],
    )
    def test_a_name_outside_the_payload_is_refused(
        self, named: list[str], reason: str
    ) -> None:
        feat = _make_feature(params={"n_templates": 5, "columns": named})

        with pytest.raises(ValueError, match="columns may name only payload") as raised:
            feat.fit(InputStream(_make_factory(self._entries()), n_entries=2))

        assert reason in str(raised.value)
        payload = "The input's payload columns: ['feat_0', 'feat_1', 'feat_2']."
        assert payload in str(raised.value)

    def test_the_order_and_repeats_of_the_names_leave_the_run_id(self) -> None:
        def digest(columns: list[str]) -> str:
            params = ExtractTemplates.Params.from_overrides(
                {"n_templates": 5, "columns": columns}
            )
            return run_id_digest(params)

        assert digest(["feat_2", "feat_0", "feat_2"]) == digest(["feat_0", "feat_2"])
        assert digest(["feat_0"]) != digest(["feat_0", "feat_2"])


# --- Save/load round-trip ---


class TestSaveLoad:
    def test_save_load_round_trip(self, tmp_path: Path) -> None:
        df = _make_df(100, n_features=4, sequence="seq_a")

        feat = _make_feature(
            params={
                "n_templates": 20,
                "pool": {"allocation": "exact"},
            }
        )
        templates_orig, _ = _fit_and_save(
            feat,
            _make_factory([("a", df)]),
            tmp_path,
        )

        # Load into a fresh instance
        feat2 = _make_feature(params={"n_templates": 20})
        loaded = feat2.load_state(tmp_path, {}, {})

        assert loaded is True
        feat2.save_state(tmp_path / "reload")
        templates_reloaded = pd.read_parquet(tmp_path / "reload" / "templates.parquet")

        pd.testing.assert_frame_equal(templates_orig, templates_reloaded)

    def test_load_state_returns_false_when_missing(self, tmp_path: Path) -> None:
        feat = _make_feature(params={"n_templates": 10})
        assert feat.load_state(tmp_path, {}, {}) is False

    def test_the_templates_are_published_last(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        feat = _make_feature(params={"n_templates": 20})
        feat.fit(
            InputStream(
                _make_factory([("a", _make_df(100, n_features=4))]), n_entries=1
            )
        )

        published, loaded = load_results_after_each_failed_write(
            monkeypatch,
            tmp_path / "saves",
            feat.save_state,
            lambda root: _make_feature(params={"n_templates": 20}).load_state(
                root, {}, {}
            ),
        )

        assert published == ["template_provenance.parquet", "templates.parquet"]
        assert loaded == dict.fromkeys(published, False)


# --- Edge cases ---


type Allocation = Literal["reservoir", "exact"]
type Strategy = Literal["random", "farthest_first"]


def _with_edges(df: pd.DataFrame, n_edge: int) -> pd.DataFrame:
    """*df* with ``feat_0`` NaN on its first and last *n_edge* rows.

    The shape a windowed feature leaves, as ``speed-angvel`` with ``step_size``
    does. One row also holds an infinity, which is not finite either.
    """
    edged = df.copy()
    windowed = edged["feat_0"].to_numpy(dtype=np.float64, copy=True)
    windowed[:n_edge] = np.nan
    windowed[-n_edge:] = np.nan
    edged["feat_0"] = windowed
    divided = edged["feat_1"].to_numpy(dtype=np.float64, copy=True)
    divided[n_edge] = np.inf
    edged["feat_1"] = divided
    return edged


class TestNonFiniteRows:
    """Only rows finite in every template column are sampled."""

    @pytest.mark.parametrize("allocation", ["reservoir", "exact"])
    def test_only_finite_rows_are_sampled(
        self, tmp_path: Path, allocation: Allocation
    ) -> None:
        df_a = _with_edges(_make_df(40, sequence="seq_a"), 4)
        df_b = _with_edges(_make_df(30, sequence="seq_b"), 2)
        feat = _make_feature(
            params={"n_templates": 500, "pool": {"allocation": allocation}}
        )

        templates, provenance = _fit_and_save(
            feat, _make_factory([("a", df_a), ("b", df_b)]), tmp_path
        )

        assert np.isfinite(templates.to_numpy()).all()
        assert len(templates) == (40 - 9) + (30 - 5)
        prov = provenance.set_index("sequence")
        assert prov.loc["seq_a", "dropped"] == 9
        assert prov.loc["seq_b", "dropped"] == 5
        assert prov.loc["seq_a", "count"] == 31

    def test_an_entry_without_a_dropped_row_records_zero(self, tmp_path: Path) -> None:
        feat = _make_feature(params={"n_templates": 10})

        _, provenance = _fit_and_save(
            feat, _make_factory([("a", _make_df(20, sequence="seq_a"))]), tmp_path
        )

        assert provenance.iloc[0]["dropped"] == 0

    @pytest.mark.parametrize("allocation", ["reservoir", "exact"])
    def test_no_finite_row_raises_naming_the_dropped_rows(
        self, allocation: Allocation
    ) -> None:
        df = _make_df(6, sequence="seq_a")
        df["feat_0"] = np.nan
        feat = _make_feature(
            params={"n_templates": 10, "pool": {"allocation": allocation}}
        )

        with pytest.raises(RuntimeError, match="6 rows were dropped"):
            feat.fit(InputStream(_make_factory([("a", df)]), n_entries=1))


class TestEdgeCases:
    def test_empty_inputs_raises(self) -> None:
        feat = _make_feature(params={"n_templates": 10})
        with pytest.raises(RuntimeError, match="No data"):
            feat.fit(lambda: iter([]))

    def test_single_entry(self, tmp_path: Path) -> None:
        df = _make_df(50, sequence="seq_only")

        feat = _make_feature(
            params={
                "n_templates": 20,
                "pool": {"allocation": "exact"},
            }
        )
        _, provenance = _fit_and_save(
            feat,
            _make_factory([("only", df)]),
            tmp_path,
        )

        assert len(provenance) == 1
        assert provenance.iloc[0]["count"] == 20

    def test_apply_writes_an_empty_table_and_the_sample_is_saved(
        self, tmp_path: Path
    ) -> None:
        df = _make_df(10, sequence="seq_a")
        feat = _make_feature(params={"n_templates": 5})

        templates, provenance = _fit_and_save(
            feat, _make_factory([("a", df)]), tmp_path
        )

        result = feat.apply(df)
        assert result.empty
        assert result.columns.empty
        assert len(templates) == 5
        assert provenance["count"].tolist() == [5]


@pytest.mark.parametrize("strategy", ["random", "farthest_first"])
@pytest.mark.parametrize("pool_size", [None, 8, 30], ids=["unset", "below", "above"])
def test_the_most_template_rows_follow_the_pool_and_the_strategy(
    strategy: str, pool_size: int | None
) -> None:
    feat = _make_feature(
        params={"n_templates": 20, "strategy": strategy, "pool": {"size": pool_size}}
    )
    cases: dict[tuple[str, int | None], tuple[int, str]] = {
        ("random", None): (20, "n_templates"),
        ("random", 8): (8, "pool.size"),
        ("random", 30): (30, "pool.size"),
        ("farthest_first", None): (20, "n_templates"),
        ("farthest_first", 8): (8, "pool.size"),
        ("farthest_first", 30): (20, "n_templates"),
    }
    expected = cases[strategy, pool_size]

    limit = feat.most_template_rows()

    assert (limit.rows, limit.field) == expected


def test_a_pool_as_large_as_the_selection_names_both_of_its_limits() -> None:
    """Raising either field alone leaves the other one holding the limit."""
    feat = _make_feature(
        params={"n_templates": 20, "strategy": "farthest_first", "pool": {"size": 20}}
    )

    limit = feat.most_template_rows()

    assert (limit.rows, limit.field) == (20, "n_templates and pool.size")


@pytest.mark.parametrize("allocation", ["reservoir", "exact"])
@pytest.mark.parametrize("strategy", ["random", "farthest_first"])
@pytest.mark.parametrize("pool_size", [None, 7, 33])
@pytest.mark.parametrize("max_entry_fraction", [None, 0.4])
def test_a_fit_writes_no_more_rows_than_the_declared_most(
    tmp_path: Path,
    allocation: Allocation,
    strategy: str,
    pool_size: int | None,
    max_entry_fraction: float | None,
) -> None:
    feat = _make_feature(
        params={
            "n_templates": 20,
            "strategy": strategy,
            "pool": {
                "size": pool_size,
                "allocation": allocation,
                "max_entry_fraction": max_entry_fraction,
            },
        }
    )
    entries = [
        (name, _make_df(rows, sequence=name))
        for name, rows in (("a", 3), ("b", 17), ("c", 90))
    ]

    templates, _ = _fit_and_save(feat, _make_factory(entries), tmp_path)

    assert len(templates) <= feat.most_template_rows().rows
