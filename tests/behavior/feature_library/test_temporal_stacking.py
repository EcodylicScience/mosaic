"""`temporal-stack` stacks each pair perspective and each individual alone.

It also stacks no track id. The first tests guard against two defects of the pair
branch of `apply`, neither of which raised.

The first is what the output *carries*. `feature_columns` excludes `perspective`
from the measurements, and the passthrough set was spelled inline as
`COLUMNS.meta_set() | {"id1", "id2"}` -- so the column fell between the two and
was dropped. Everything downstream then emitted two rows per
`(group, sequence, frame, id1, id2)` with nothing to tell them apart, and
`load_values` correctly refused to join a classifier's predictions back to the
embedding they were computed from.

The second is worse and was not in the report. `_apply_pairs` grouped on
`["id1", "id2"]` alone. Where both perspectives of a pair share an id -- which is
what `pair-posedistance-pca` wrote before it swapped them -- that put two rows per
frame in one block, and sorting by frame interleaved them. The Gaussian smoothing
and the offset stack then read *across* the two perspectives, so a row's own value
and both of its neighbours came from the wrong one. Nothing raised; the numbers
were simply somebody else's.

A table with an `id` has the same hazard. Its rows are the series of several
individuals, ordered by individual or by frame, and an offset or a smoothing that
reads the table as one block takes values from another individual.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mosaic.behavior.feature_library import helpers
from mosaic.behavior.feature_library.nearestneighbor import NearestNeighbor
from mosaic.behavior.feature_library.temporal_stacking import TemporalStackingFeature
from mosaic.core.pipeline.types import Result
from tests.helpers import make_pair_df, run_id_digest, track_table

_KEY = ["frame", "id1", "id2", "perspective"]


def _feature(**overrides: object) -> TemporalStackingFeature:
    """A stack with no smoothing and no pooling, so offsets are exact copies."""
    params: dict[str, object] = {
        "half": 1,
        "skip": 1,
        "sigma_stack": 0.0,
        "add_pool": False,
    }
    params.update(overrides)
    return TemporalStackingFeature(
        TemporalStackingFeature.Inputs((Result(feature="pair-wavelet"),)),
        params=params,
    )


def test_apply_keeps_pair_identity() -> None:
    df = make_pair_df(6, 2)

    out = _feature().apply(df)

    assert set(_KEY) <= set(out.columns)
    assert not out.duplicated(subset=_KEY).any()
    assert len(out) == len(df)


def test_a_perspective_stacks_only_its_own_rows() -> None:
    """The neighbours at t-1 and t+1 come from the same perspective.

    `separable=True` puts perspective 0 below 1 and perspective 1 above 100, so a
    value crossing over is unambiguous rather than a numerical near-miss.
    """
    df = make_pair_df(6, 1, separable=True)

    out = _feature().apply(df)

    stacked = [c for c in out.columns if c.startswith("feat_0__t")]
    assert stacked, "the stack wrote no offset columns"
    assert (out.loc[out["perspective"] == 0, stacked].to_numpy() < 1.0).all()
    assert (out.loc[out["perspective"] == 1, stacked].to_numpy() >= 100.0).all()


def test_a_pair_sharing_ids_across_perspectives_still_separates() -> None:
    """`perspective` alone is enough to tell the two time series apart.

    A table written before the ids were swapped carries the same `id1`/`id2` on
    both rows. The grouping must still separate them -- otherwise a stack over an
    archived run reads across the two and says nothing about it.
    """
    df = make_pair_df(6, 1, separable=True)
    df["id1"] = 0
    df["id2"] = 1

    out = _feature().apply(df)

    stacked = [c for c in out.columns if c.startswith("feat_0__t")]
    assert (out.loc[out["perspective"] == 0, stacked].to_numpy() < 1.0).all()
    assert (out.loc[out["perspective"] == 1, stacked].to_numpy() >= 100.0).all()


def test_an_individual_frame_keeps_its_metadata() -> None:
    """The non-pair branch carries the same identity set, minus the pair columns."""
    df = pd.DataFrame(
        {
            "frame": np.arange(5),
            "time": np.arange(5, dtype=float) / 30.0,
            "id": np.zeros(5, dtype=int),
            "group": ["g"] * 5,
            "sequence": ["s"] * 5,
            "feat_0": np.arange(5, dtype=float),
        }
    )

    out = _feature().apply(df)

    assert {"frame", "time", "id", "group", "sequence"} <= set(out.columns)
    assert len(out) == 5


OFFSETS: dict[str, object] = {"half": 6, "skip": 3}
SMOOTHING: dict[str, object] = {"half": 0, "sigma_stack": 2.0}
POOLING: dict[str, object] = {
    "use_temporal_stack": False,
    "add_pool": True,
    "pool_stats": ("mean", "std", "variance"),
    "sigma_pool": 4.0,
}
PARTS = pytest.mark.parametrize(
    "part",
    [OFFSETS, SMOOTHING, POOLING],
    ids=["offsets", "smoothing", "pooling"],
)

LENGTHS = (40, 25, 31)
"""The rows of each individual of :func:`_individuals`."""


def _individuals(count: int, order: list[str]) -> pd.DataFrame:
    """*count* individuals of :data:`LENGTHS` rows, sorted by *order*.

    Each starts five frames after the one before, and its values lie 1,000 above
    those of the one before.
    """
    noise = np.random.default_rng(7)
    parts: list[pd.DataFrame] = []
    for individual, length in enumerate(LENGTHS[:count]):
        frames = np.arange(length) + 5 * individual
        parts.append(
            pd.DataFrame(
                {
                    "frame": frames,
                    "time": frames / 30.0,
                    "id": individual,
                    "group": "g",
                    "sequence": "s",
                    "feat_0": 1000.0 * individual + noise.normal(size=length),
                    "feat_1": -1000.0 * individual + np.arange(length),
                }
            )
        )
    return pd.concat(parts).sort_values(order, ignore_index=True)


@PARTS
@pytest.mark.parametrize(
    "order", [["id", "frame"], ["frame", "id"]], ids=["by-individual", "by-frame"]
)
@pytest.mark.parametrize("count", [2, 3])
def test_each_individual_stacks_as_it_does_alone(
    count: int, order: list[str], part: dict[str, object]
) -> None:
    df = _individuals(count, order)
    feature = _feature(**part)

    out = feature.apply(df)

    identity = ["frame", "time", "id", "group", "sequence"]
    pd.testing.assert_frame_equal(out[identity], df[identity])
    for individual in range(count):
        rows = df["id"] == individual
        alone = feature.apply(df[rows].reset_index(drop=True))
        pd.testing.assert_frame_equal(
            out[rows].reset_index(drop=True), alone, check_exact=True
        )


@PARTS
def test_an_individual_stacks_in_frame_order(part: dict[str, object]) -> None:
    """Shuffled rows get the values of the sorted table, in the shuffled order."""
    df = _individuals(2, ["id", "frame"])
    shuffled = df.sample(frac=1.0, random_state=0)
    feature = _feature(**part)

    out = feature.apply(shuffled)

    assert out.index.equals(shuffled.index)
    pd.testing.assert_frame_equal(out.sort_index(), feature.apply(df), check_exact=True)


@PARTS
def test_a_row_without_an_id_is_kept_with_missing_values(
    part: dict[str, object],
) -> None:
    """The row belongs to no individual, and no other row reads it."""
    df = _individuals(2, ["frame", "id"]).astype({"id": "float64"})
    unnamed = np.zeros(len(df), dtype=bool)
    unnamed[[0, 20, 21, 50]] = True
    df.loc[unnamed, "id"] = np.nan
    feature = _feature(**part)

    out = feature.apply(df)

    stacked = [column for column in out.columns if column.startswith("feat_")]
    assert len(out) == len(df)
    assert out.loc[unnamed, stacked].isna().all(axis=None)
    assert out["frame"].tolist() == df["frame"].tolist()
    pd.testing.assert_frame_equal(
        out[~unnamed].reset_index(drop=True),
        feature.apply(df[~unnamed].reset_index(drop=True)),
        check_exact=True,
    )


def test_a_table_whose_ids_are_all_missing_keeps_its_rows_and_columns() -> None:
    df = _individuals(1, ["id", "frame"])
    feature = _feature(add_pool=True, pool_stats=("mean", "std", "variance"))

    out = feature.apply(df.assign(id=np.nan))

    stacked = [column for column in out.columns if column.startswith("feat_")]
    assert list(out.columns) == list(feature.apply(df).columns)
    assert len(out) == len(df)
    assert out[stacked].isna().all(axis=None)


def test_a_table_without_an_id_is_one_series_in_row_order() -> None:
    df = _individuals(1, ["id", "frame"])
    nameless = df.drop(columns="id").sample(frac=1.0, random_state=0)
    renumbered = nameless.assign(frame=np.arange(len(df)), id=0)
    values = [
        f"feat_{column}__t{offset:+03d}" for column in (0, 1) for offset in (-1, 1)
    ]

    out = _feature().apply(nameless)

    pd.testing.assert_frame_equal(
        out[values], _feature().apply(renumbered)[values], check_exact=True
    )


def test_a_neighbor_id_is_neither_stacked_nor_carried() -> None:
    """`nn_id` is dropped as `fps` is, and the neighbor's measurements stack."""
    df = NearestNeighbor().apply(track_table("g", "s", n_rows=5, n_ids=3))

    out = _feature().apply(df)

    assert not [column for column in out.columns if column.startswith("nn_id")]
    assert "nn_dist__t+00" in out.columns
    assert {"frame", "time", "id", "group", "sequence"} <= set(out.columns)


@pytest.mark.parametrize("column", ["label_id", "chunk_id", "interaction_id"])
def test_an_identifier_column_is_neither_stacked_nor_carried(column: str) -> None:
    """A label, chunk or segment number is dropped as `fps` is."""
    df = pd.DataFrame(
        {
            "frame": np.arange(5),
            "time": np.arange(5, dtype=float) / 30.0,
            "id": np.zeros(5, dtype=int),
            "group": ["g"] * 5,
            "sequence": ["s"] * 5,
            column: np.arange(5) % 2,
            "feat_0": np.arange(5, dtype=float),
        }
    )

    out = _feature().apply(df)

    assert not [name for name in out.columns if name.startswith(column)]
    assert "feat_0__t+00" in out.columns


def test_named_columns_are_the_only_ones_stacked() -> None:
    """Each named column stacks as it does unnamed, and the others are dropped."""
    df = make_pair_df(6, 3)

    every = _feature().apply(df)
    named = _feature(columns=["feat_2", "feat_0"]).apply(df)

    stacked = [column for column in every.columns if "__t" in column]
    assert {column.split("__t")[0] for column in stacked} == {
        "feat_0",
        "feat_1",
        "feat_2",
    }
    kept = [column for column in every.columns if not column.startswith("feat_1")]
    pd.testing.assert_frame_equal(named, every[kept])


@pytest.mark.parametrize(
    ("named", "reason"),
    [
        (
            ["feat_0", "perspective"],
            "Identity or bookkeeping columns: ['perspective'].",
        ),
        (["feat_0", "feat_9"], "Not a numeric column of the input: ['feat_9']."),
    ],
    ids=["identity", "absent"],
)
def test_a_name_outside_the_payload_is_refused(named: list[str], reason: str) -> None:
    with pytest.raises(ValueError, match="columns may name only payload") as raised:
        _ = _feature(columns=named).apply(make_pair_df(6, 2))

    assert reason in str(raised.value)
    assert "The input's payload columns: ['feat_0', 'feat_1']." in str(raised.value)


def test_the_order_and_repeats_of_the_names_leave_the_run_id() -> None:
    def digest(columns: list[str]) -> str:
        return run_id_digest(_feature(columns=columns).params)

    assert digest(["feat_1", "feat_0", "feat_1"]) == digest(["feat_0", "feat_1"])
    assert digest(["feat_0"]) != digest(["feat_0", "feat_1"])


def test_an_empty_frame_returns_empty() -> None:
    assert _feature().apply(pd.DataFrame()).empty


def test_a_frame_with_no_measurements_refuses() -> None:
    df = make_pair_df(4, 0)

    with pytest.raises(ValueError, match="No feature columns"):
        _ = _feature().apply(df)


def test_a_stack_that_will_not_fit_the_memory_limit_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The check reads the limit that applies, as every fit's headroom check does."""
    df = make_pair_df(6, 2)
    monkeypatch.setattr(helpers, "usable_memory_bytes", lambda: (2000, 100))

    with pytest.raises(
        MemoryError, match=r"^\[temporal-stack\] stacking \d+ columns over \d+ rows"
    ):
        _ = _feature().apply(df)


def test_a_stack_that_fits_the_memory_limit_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df = make_pair_df(6, 2)
    monkeypatch.setattr(helpers, "usable_memory_bytes", lambda: (2**40, 2**40))

    assert len(_feature().apply(df)) == len(df)


def test_the_memory_check_counts_the_rows_of_every_individual(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The estimate is the size of the one output array of all individuals."""
    df = _individuals(3, ["id", "frame"])
    # Two columns at three offsets, 4 bytes each: 24 bytes for each of the 96 rows.
    monkeypatch.setattr(helpers, "usable_memory_bytes", lambda: (2000, 2000))

    with pytest.raises(MemoryError, match=r"stacking 2 columns over 96 rows"):
        _ = _feature().apply(df)
