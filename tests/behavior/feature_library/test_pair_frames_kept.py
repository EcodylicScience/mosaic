"""``keep_untracked_frames`` keeps the frames where one animal is untracked.

The four pair features join the two animals on the frame, so a frame that either
animal lacks after cleaning has no row, and a sequence fit cuts its run there. With
``interpolation.keep_untracked_frames`` set, a frame is kept while one animal is
tracked, the other animal's values are interpolated across the gap, and a
``tracked`` flag per animal says which are real. The field leaves a run's identity
while it is unset.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from mosaic.behavior.feature_library.approach_avoidance import ApproachAvoidance
from mosaic.behavior.feature_library.pair_egocentric import PairEgocentricFeatures
from mosaic.behavior.feature_library.pair_position import PairPositionFeatures
from mosaic.behavior.feature_library.pairposedistancepca import PairPoseDistancePCA
from mosaic.behavior.feature_library.sequence_series import collect_runs
from mosaic.behavior.feature_library.types import InterpolationConfig
from mosaic.core.pipeline.column_contract import contract_fields, param_values
from mosaic.core.pipeline.graph import ColumnSet
from mosaic.core.pipeline.graph.columns import output_columns
from mosaic.core.pipeline.types import DependencyLookup, InputStream
from mosaic.core.revision_labels import LabelInput
from tests.helpers import (
    HIDDEN_COUNT,
    HIDDEN_RANGE,
    NAN_RANGE,
    PAIR_FRAME_RATE,
    TRACK_FRAMES,
    apply_pair_feature,
    assert_writes_declared_columns,
    fitted_pca,
    hidden_partner_tracks,
)

WHO = [
    "pair-egocentric",
    "pair-position",
    "approach-avoidance",
    "pair-posedistance-pca",
]
FLAGS = {
    "pair-egocentric": ("A_tracked", "B_tracked"),
    "pair-position": ("A_tracked", "B_tracked"),
    "approach-avoidance": ("id1_tracked", "id2_tracked"),
    "pair-posedistance-pca": ("id1_tracked", "id2_tracked"),
}
"""The focal's flag and the other animal's, in each feature's naming."""

FEATURES = [
    PairEgocentricFeatures,
    PairPositionFeatures,
    ApproachAvoidance,
    PairPoseDistancePCA,
]
FIRST_HIDDEN = HIDDEN_RANGE.start
AFTER_HIDDEN = HIDDEN_RANGE.stop


def _kept(who: str, table: pd.DataFrame) -> pd.DataFrame:
    return apply_pair_feature(who, table, keep_untracked_frames=True)


# --- identity -----------------------------------------------------------------------


@pytest.mark.parametrize("feature", FEATURES, ids=lambda feature: feature.name)
def test_an_unset_field_leaves_the_identity_of_the_interpolation(
    feature: type[PairPositionFeatures],
) -> None:
    plain = feature.Params().identity_dump()["interpolation"]
    kept = feature.Params.from_overrides(
        {"interpolation": {"keep_untracked_frames": True}}
    ).identity_dump()["interpolation"]

    before = {
        "linear_interp_limit": 10,
        "edge_fill_limit": 3,
        "max_missing_fraction": 0.10,
    }
    assert plain == before
    assert kept == {**before, "keep_untracked_frames": True}


@pytest.mark.parametrize("feature", FEATURES, ids=lambda feature: feature.name)
def test_setting_the_field_moves_the_identity(
    feature: type[PairPositionFeatures],
) -> None:
    plain = feature.Params().identity_dump()
    explicit_off = feature.Params.from_overrides(
        {"interpolation": {"keep_untracked_frames": False}}
    ).identity_dump()
    kept = feature.Params.from_overrides(
        {"interpolation": {"keep_untracked_frames": True}}
    ).identity_dump()

    assert explicit_off == plain
    assert kept != plain


def test_the_field_defaults_to_dropping_the_frames() -> None:
    assert InterpolationConfig().keep_untracked_frames is False


# --- the declaration ----------------------------------------------------------------


def _predicted(who: str, *, keep: bool) -> ColumnSet:
    """The columns the declaration of *who* predicts from its params, as validation reads them."""
    feature = next(feature for feature in FEATURES if feature.name == who)
    params = feature.Params.from_overrides(
        {"interpolation": {"keep_untracked_frames": keep}}
    )
    values = param_values(params, contract_fields(feature.requires, feature.provides))
    return output_columns(feature.provides, ColumnSet(), values)


@pytest.mark.parametrize("who", WHO)
def test_the_declaration_names_the_flags_while_the_field_is_set(who: str) -> None:
    flags = set(FLAGS[who])

    assert flags <= _predicted(who, keep=True).guaranteed
    assert not any(_predicted(who, keep=False).admits(flag) for flag in flags)


@pytest.mark.parametrize("who", WHO)
def test_a_run_writes_the_columns_its_declaration_predicts(who: str) -> None:
    table = hidden_partner_tracks(nan_rows=False)
    passed = ("frame", "time", "group")

    for keep in (False, True):
        assert_writes_declared_columns(
            who,
            _predicted(who, keep=keep),
            apply_pair_feature(who, table, keep_untracked_frames=keep),
            passed,
        )


# --- the frames kept ----------------------------------------------------------------


@pytest.mark.parametrize("who", WHO)
def test_the_default_still_drops_the_frames_one_animal_lacks(who: str) -> None:
    out = apply_pair_feature(who, hidden_partner_tracks(nan_rows=False))

    assert out["frame"].nunique() == TRACK_FRAMES - HIDDEN_COUNT
    assert not set(out.columns) & {"A_tracked", "id1_tracked"}


@pytest.mark.parametrize("who", WHO)
def test_every_frame_one_animal_is_tracked_in_has_a_row(who: str) -> None:
    out = _kept(who, hidden_partner_tracks(nan_rows=False))

    assert out["frame"].nunique() == TRACK_FRAMES
    assert sorted(out["frame"].unique()) == list(range(TRACK_FRAMES))
    assert set(out["perspective"]) == {0, 1}
    assert not out.duplicated(subset=["frame", "id1", "id2"]).any()
    numeric = out.select_dtypes("number")
    assert not numeric.isna().any().any()


@pytest.mark.parametrize("who", WHO)
def test_a_flag_says_which_animal_is_tracked(who: str) -> None:
    out = _kept(who, hidden_partner_tracks(nan_rows=False))
    focal, other = FLAGS[who]
    hidden = out["frame"].isin(HIDDEN_RANGE)

    # Animal 1 is the hidden one: it is the other animal on perspective 0 and the
    # focal one on perspective 1.
    first = out["perspective"] == 0
    assert (out.loc[first & hidden, other] == 0).all()
    assert (out.loc[first & ~hidden, other] == 1).all()
    assert (out.loc[first, focal] == 1).all()
    assert (out.loc[~first & hidden, focal] == 0).all()
    assert (out.loc[~first & ~hidden, focal] == 1).all()
    assert (out.loc[~first, other] == 1).all()
    assert set(out[focal]) <= {0, 1}
    assert out[focal].dtype.kind in "iu"


@pytest.mark.parametrize("who", WHO)
def test_a_frame_neither_animal_is_tracked_in_has_no_row(who: str) -> None:
    table = hidden_partner_tracks(nan_rows=False)
    table = table[~table["frame"].isin(range(5, 8))]

    out = _kept(who, table)

    assert not out["frame"].isin(range(5, 8)).any()
    assert out["frame"].nunique() == TRACK_FRAMES - 3


@pytest.mark.parametrize("who", ["pair-egocentric", "pair-position"])
def test_the_time_of_a_kept_frame_comes_from_the_tracked_animal(who: str) -> None:
    out = _kept(who, hidden_partner_tracks(nan_rows=False))

    assert not out["time"].isna().any()
    assert np.allclose(out["time"], out["frame"] / PAIR_FRAME_RATE)


def test_the_hidden_animal_moves_in_a_line_across_the_gap() -> None:
    """A linear fill gives the speed of the chord; a median fill spikes at both ends."""
    table = hidden_partner_tracks(nan_rows=False)
    out = _kept("pair-position", table)
    speed = out[out["perspective"] == 0].set_index("frame")["B_speed"]
    animal = table[table["id"] == 1].set_index("frame")
    before, after = FIRST_HIDDEN - 1, AFTER_HIDDEN
    steps = animal.loc[after, ["X", "Y"]].to_numpy(dtype=float) - animal.loc[
        before, ["X", "Y"]
    ].to_numpy(dtype=float)
    chord = float(np.hypot(*steps)) / (after - before) * PAIR_FRAME_RATE

    assert np.allclose(speed.loc[FIRST_HIDDEN + 1 : AFTER_HIDDEN - 2], chord, rtol=1e-3)
    assert speed.max() < 1.5 * chord


@pytest.mark.parametrize("who", WHO)
def test_a_partner_that_starts_late_is_held_at_its_first_position(who: str) -> None:
    table = hidden_partner_tracks(nan_rows=False)
    table = table[~((table["id"] == 1) & (table["frame"] < 10))]

    out = _kept(who, table)

    assert out["frame"].min() == 0
    _, other = FLAGS[who]
    first = out["perspective"] == 0
    assert (out.loc[first & (out["frame"] < 10), other] == 0).all()
    assert not out.select_dtypes("number").isna().any().any()


@pytest.mark.parametrize("who", ["pair-egocentric", "pair-posedistance-pca"])
def test_a_table_with_one_animal_is_still_refused(who: str) -> None:
    table = hidden_partner_tracks(nan_rows=False)
    table = table[table["id"] == 0]

    with pytest.raises(ValueError, match="at least two IDs"):
        _kept(who, table)


def test_the_report_counts_a_kept_frame_as_written(
    caplog: pytest.LogCaptureFixture,
) -> None:
    table = hidden_partner_tracks(nan_rows=False)

    with caplog.at_level(logging.INFO):
        _kept("pair-position", table)

    report = [
        record
        for record in caplog.records
        if "frames that both animals' tracks span" in record.getMessage()
    ][-1]
    assert f"{TRACK_FRAMES} of {TRACK_FRAMES} frames" in report.getMessage()
    assert "(0 lost" in report.getMessage()
    assert report.levelno < logging.WARNING


def test_the_report_warns_of_the_frames_neither_animal_is_tracked_in(
    caplog: pytest.LogCaptureFixture,
) -> None:
    table = hidden_partner_tracks(nan_rows=True)
    values = [c for c in table.columns if c in ("X", "Y", "ANGLE") or "pose" in c]
    table.loc[table["frame"].isin(NAN_RANGE), values] = np.nan

    with caplog.at_level(logging.INFO):
        out = _kept("pair-position", table)

    written = out["frame"].nunique()
    assert 0 < written < TRACK_FRAMES
    report = [
        record
        for record in caplog.records
        if "frames that both animals' tracks span" in record.getMessage()
    ][-1]
    assert f"{written} of {TRACK_FRAMES} frames" in report.getMessage()
    assert "A frame where neither animal has a row" in report.getMessage()
    assert report.levelno == logging.WARNING


# --- the PCA ------------------------------------------------------------------------


def test_the_pca_basis_is_fitted_on_the_frames_both_animals_are_tracked_in() -> None:
    table = hidden_partner_tracks(nan_rows=False)

    dropped = fitted_pca(table, keep_untracked_frames=False)
    kept = fitted_pca(table, keep_untracked_frames=True)

    ipca_dropped = dropped._ipca  # pyright: ignore[reportPrivateUsage]
    ipca_kept = kept._ipca  # pyright: ignore[reportPrivateUsage]
    assert ipca_kept.n_samples_seen_ == ipca_dropped.n_samples_seen_
    assert np.allclose(ipca_kept.components_, ipca_dropped.components_)


def test_the_pca_projects_the_kept_frames_with_that_basis() -> None:
    table = hidden_partner_tracks(nan_rows=False)
    feature = PairPoseDistancePCA(
        params={
            "n_components": 2,
            "pose": {"pose_n": 3},
            "interpolation": {"keep_untracked_frames": True},
        }
    )
    feature.fit(InputStream(lambda: iter([("g1/s1", table)]), n_entries=1))
    out = feature.apply(table)
    both = out[(out["id1_tracked"] == 1) & (out["id2_tracked"] == 1)]
    plain = fitted_pca(table, keep_untracked_frames=False).apply(table)

    both = both.sort_values(["id1", "frame"]).reset_index(drop=True)
    plain = plain.sort_values(["id1", "frame"]).reset_index(drop=True)
    assert np.allclose(both[["PC0", "PC1"]], plain[["PC0", "PC1"]])


# --- a sequence fit -----------------------------------------------------------------

LABELED_FIRST = 15
LABELED_STOP = 45


def _labeled_frames(table: pd.DataFrame, tmp_path: Path, *, min_run: int = 3) -> int:
    """The labeled frames that the runs of ``collect_runs`` hold, over both perspectives."""
    labeled = np.zeros(TRACK_FRAMES, dtype=np.bool_)
    labeled[LABELED_FIRST:LABELED_STOP] = True

    def targets_of(_: LabelInput, rows: pd.DataFrame) -> npt.NDArray[np.intp]:
        frames = rows["frame"].to_numpy()
        return np.where(labeled[frames], 1, -1).astype(np.intp)

    label_files: DependencyLookup = {("g1", "s1"): tmp_path / "labels.npz"}
    _, runs, _ = collect_runs(
        InputStream(lambda: iter([("g1/s1", table)]), n_entries=1),
        name="series-test",
        train_entries=[("g1", "s1")],
        label_files=label_files,
        columns=None,
        min_run=min_run,
        by_block=False,
        targets_of=targets_of,
    )
    return sum(len(run.y) for run in runs)


def test_a_labeled_bout_with_a_hidden_animal_is_one_run_per_perspective(
    tmp_path: Path,
) -> None:
    table = hidden_partner_tracks(nan_rows=False)
    labeled = LABELED_STOP - LABELED_FIRST

    kept = _kept("pair-position", table)
    dropped = apply_pair_feature("pair-position", table)

    assert _labeled_frames(kept, tmp_path) == 2 * labeled
    assert _labeled_frames(dropped, tmp_path, min_run=3) == 2 * (
        (FIRST_HIDDEN - LABELED_FIRST) + (LABELED_STOP - AFTER_HIDDEN)
    )


def test_a_fit_reads_the_flags_as_input_columns(tmp_path: Path) -> None:
    kept = _kept("pair-position", hidden_partner_tracks(nan_rows=False))
    labeled = np.ones(TRACK_FRAMES, dtype=np.bool_)

    def targets_of(_: LabelInput, rows: pd.DataFrame) -> npt.NDArray[np.intp]:
        return np.where(labeled[rows["frame"].to_numpy()], 1, -1).astype(np.intp)

    columns, _, _ = collect_runs(
        InputStream(lambda: iter([("g1/s1", kept)]), n_entries=1),
        name="series-test",
        train_entries=[("g1", "s1")],
        label_files={("g1", "s1"): tmp_path / "labels.npz"},
        columns=None,
        min_run=3,
        by_block=False,
        targets_of=targets_of,
    )

    assert {"A_tracked", "B_tracked"} <= set(columns)
