"""A plan refuses per-view ids over rows of individuals, as the run of the step does.

``align-views`` under ``ids: per_view`` cannot line up rows about individuals. Its
run refuses each such entry, so a plan names the refusal before the steps above are
computed, and says nothing where the run could accept the step.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from mosaic.behavior.feature_library.align_views import AlignViews
from mosaic.behavior.feature_library.frame_aggregate import FrameAggregate
from mosaic.behavior.feature_library.scale_to_cm import ScaleToCm
from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.core.dataset import Dataset
from mosaic.core.json_value import JsonValue
from mosaic.core.params import Params
from mosaic.core.pipeline.index import feature_run_root
from mosaic.core.pipeline.graph import Recipe, plan_pipeline, run_pipeline
from mosaic.core.pipeline.run import AllEntriesFailed, run_feature
from mosaic.tracking import register_ops
from tests.helpers import (
    run_reference,
    ENTRIES,
    TREX_STEP,
    ViewsInputs,
    ViewsReader,
    add_tracks_table,
    add_videos,
    declare_source,
    lined_study,
    make_dataset,
    recipe_of,
    registered_features,
    track_table,
    view_clip,
    views_dir,
    views_step,
)

register_ops()

VIDEO_ENTRY: Final = ("train", "rec")
REMEDIES: Final = ("ids='shared'", "`frame-aggregate` first")


def _lined(views: JsonValue, *, ids: str = "per_view") -> dict[str, JsonValue]:
    step = views_step(views, feature="align-views", reference_camera="a")
    params = step["params"]
    assert isinstance(params, dict)
    return {**step, "params": {**params, "ids": ids}}


def _refusals(ds: Dataset, recipe: Recipe) -> list[str]:
    """What the plan of *recipe* says against the ids of the lined step."""
    planned = plan_pipeline(ds, recipe, refuse=False)
    return [
        problem.message
        for problem in planned.problems
        if (problem.step, problem.where) == ("lined", "params.ids")
    ]


def _run(ds: Dataset, variants: Mapping[str, object], *, ids: str = "per_view") -> None:
    params: dict[str, object] = {
        "views": dict(variants),
        "reference_camera": "a",
        "ids": ids,
    }
    _ = run_feature(ds, AlignViews(params=params))


def _tables(
    base: Path, change: Callable[[pd.DataFrame], pd.DataFrame] = lambda table: table
) -> tuple[Dataset, dict[str, str]]:
    """The study with a variant of each camera whose table *change* made."""
    ds = lined_study(base / "study", dict.fromkeys(ENTRIES, "ab"))
    variants = {camera: f"trex.0.1-{camera * 10}" for camera in "ab"}
    for camera, variant in variants.items():
        for group, sequence in ENTRIES:
            add_tracks_table(
                ds,
                variant,
                change(track_table(group, sequence, n_rows=119, n_ids=2)),
                camera=camera,
                media_frames=119,
            )
    return ds, variants


def _named(message: str) -> None:
    assert "camera 'a'" in message
    assert "rows are about individuals" in message
    assert all(remedy in message for remedy in REMEDIES)


def test_a_plan_refuses_per_view_ids_over_tracks_of_individuals(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds, variants = _tables(tmp_path)

    [message] = _refusals(ds, recipe_of(_lined(dict(variants))))

    _named(message)
    with pytest.raises(AllEntriesFailed):
        _run(ds, variants)
    assert f"[feature:align-views] apply failed for (train,s1): {message}" in (
        capsys.readouterr().err.replace(" has id:", ":")
    )


def test_a_plan_refuses_per_view_ids_before_the_tracker_has_run(
    tmp_path: Path,
) -> None:
    ds = make_dataset(
        tmp_path / "ds",
        roots=("media_raw", "media", "tracks", "clocks", "features"),
    )
    add_videos(ds, *(view_clip(c, group=VIDEO_ENTRY[0], codec="mjpeg") for c in "ab"))
    declare_source(
        ds, views_dir(ds), clock={"kind": "rate_offset", "offset_s": {"a": 0, "b": 0}}
    )
    assert not ds.build_clocks([VIDEO_ENTRY]).failed

    [message] = _refusals(
        ds, recipe_of(TREX_STEP, _lined({"step": "trex", "cameras": "all"}))
    )

    _named(message)


def test_a_plan_refuses_per_view_ids_over_a_feature_of_individuals(
    tmp_path: Path,
) -> None:
    ds, _ = _tables(tmp_path)
    speed: dict[str, JsonValue] = {
        "id": "speed",
        "type": "feature",
        "feature": "speed-angvel",
        "inputs": ["tracks"],
        "tracks": {"step": "trex"},
    }

    [message] = _refusals(
        ds,
        recipe_of(TREX_STEP, speed, _lined({"step": "speed", "cameras": "all"})),
    )

    _named(message)


def test_a_plan_refuses_per_view_ids_over_a_feature_of_pairs(tmp_path: Path) -> None:
    ds, _ = _tables(tmp_path, lambda table: table.assign(ANGLE=0.0))
    pairs: dict[str, JsonValue] = {
        "id": "pairs",
        "type": "feature",
        "feature": "pair-position",
        "inputs": ["tracks"],
        "tracks": {"step": "trex"},
    }

    [message] = _refusals(
        ds,
        recipe_of(TREX_STEP, pairs, _lined({"step": "pairs", "cameras": "all"})),
    )

    _named(message)


def test_a_plan_accepts_shared_ids_over_tracks_of_individuals(tmp_path: Path) -> None:
    ds, variants = _tables(tmp_path)

    assert _refusals(ds, recipe_of(_lined(dict(variants), ids="shared"))) == []
    _run(ds, variants, ids="shared")


def _without_ids(table: pd.DataFrame) -> pd.DataFrame:
    return table.loc[table["id"] == 0].drop(columns="id")


def _with_empty_ids(table: pd.DataFrame) -> pd.DataFrame:
    return table.loc[table["id"] == 0].assign(id=float("nan"))


@pytest.mark.parametrize(
    "change",
    [
        _without_ids,
        _with_empty_ids,
    ],
    ids=["no-id-column", "empty-ids"],
)
def test_a_plan_accepts_tracks_that_name_no_animal(
    tmp_path: Path, change: Callable[[pd.DataFrame], pd.DataFrame]
) -> None:
    ds, variants = _tables(tmp_path, change)

    assert _refusals(ds, recipe_of(_lined(dict(variants)))) == []
    _run(ds, variants)


def test_a_plan_accepts_views_of_one_row_per_frame(tmp_path: Path) -> None:
    ds, _ = _tables(tmp_path)
    steps: list[Mapping[str, JsonValue]] = [
        TREX_STEP,
        {
            "id": "speed",
            "type": "feature",
            "feature": "speed-angvel",
            "inputs": ["tracks"],
            "tracks": {"step": "trex"},
        },
        {
            "id": "agg",
            "type": "feature",
            "feature": "frame-aggregate",
            "inputs": [{"step": "speed"}],
            "params": {"columns": ["speed"], "aggs": ["mean"]},
        },
    ]

    recipe = recipe_of(*steps, _lined({"step": "agg", "cameras": "all"}))

    assert _refusals(ds, recipe) == []


def test_a_plan_judges_no_tracks_that_are_still_to_be_converted(
    tmp_path: Path,
) -> None:
    ds, _ = _tables(tmp_path)
    views: JsonValue = {"a": "calms21.1.0-0123456789", "b": "calms21.1.0-9876543210"}

    assert _refusals(ds, recipe_of(_lined(views))) == []


def test_a_plan_judges_no_views_of_a_dataset_without_cameras(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")

    recipe = recipe_of(TREX_STEP, _lined({"step": "trex", "cameras": "all"}))

    assert _refusals(ds, recipe) == []


class _NoParams(Params):
    pass


class _KeepsIds(ViewsReader):
    """An undeclared feature that keeps the rows of its tracks."""

    name = "test-views-keeps-ids"
    Params = _NoParams

    def __init__(
        self,
        inputs: ViewsInputs | None = None,
        params: dict[str, object] | None = None,
    ) -> None:
        super().__init__(inputs or ViewsInputs(("tracks",)), params)


class _FrameMeans(_KeepsIds):
    """An undeclared feature that writes one row per frame, without an id."""

    name = "test-views-frame-means"

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        key = ["frame", "time", "group", "sequence"]
        return df.groupby(key, as_index=False)[["X", "Y"]].mean()


class _DropsRows(_KeepsIds):
    """An undeclared feature that writes no rows of its tracks."""

    name = "test-views-drops-rows"

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.iloc[0:0]


def test_a_plan_accepts_stored_runs_without_rows(tmp_path: Path) -> None:
    ds, variants = _tables(tmp_path)
    with registered_features(_DropsRows):
        runs: dict[str, JsonValue] = {
            camera: {
                **run_reference(run_feature(ds, _DropsRows(), tracks_run_id=variant))
            }
            for camera, variant in variants.items()
        }

        assert _refusals(ds, recipe_of(_lined(dict(runs)))) == []
        _run(ds, runs)


def test_a_plan_refuses_per_view_ids_over_stored_runs_of_individuals(
    tmp_path: Path,
) -> None:
    ds, variants = _tables(tmp_path)
    runs: dict[str, JsonValue] = {
        camera: {**run_reference(run_feature(ds, SpeedAngvel(), tracks_run_id=variant))}
        for camera, variant in variants.items()
    }

    [message] = _refusals(ds, recipe_of(_lined(dict(runs))))

    _named(message)
    with pytest.raises(AllEntriesFailed):
        _run(ds, runs)


def test_a_plan_accepts_an_aggregate_below_a_feature_of_individuals(
    tmp_path: Path,
) -> None:
    ds, variants = _tables(tmp_path)
    scale: dict[str, object] = {"cm_per_pixel": 0.1, "columns": ["X_mean", "Y_mean"]}
    steps: list[Mapping[str, JsonValue]] = [
        TREX_STEP,
        {
            "id": "agg",
            "type": "feature",
            "feature": "frame-aggregate",
            "inputs": ["tracks"],
            "tracks": {"step": "trex"},
            "params": {"columns": ["X", "Y"], "aggs": ["mean"]},
        },
        {
            "id": "cm",
            "type": "feature",
            "feature": "scale-to-cm",
            "inputs": [{"step": "agg"}],
            "params": {"cm_per_pixel": 0.1, "columns": ["X_mean", "Y_mean"]},
        },
    ]
    assert (
        _refusals(ds, recipe_of(*steps, _lined({"step": "cm", "cameras": "all"}))) == []
    )

    runs: dict[str, JsonValue] = {}
    for camera, variant in variants.items():
        means = run_feature(
            ds,
            FrameAggregate(params={"columns": ["X", "Y"], "aggs": ["mean"]}),
            tracks_run_id=variant,
        )
        runs[camera] = {
            **run_reference(
                run_feature(ds, ScaleToCm(ScaleToCm.Inputs((means,)), params=scale))
            )
        }

    assert _refusals(ds, recipe_of(_lined(dict(runs)))) == []
    _run(ds, runs)


def test_a_plan_accepts_an_undeclared_feature_that_drops_the_id(
    tmp_path: Path,
) -> None:
    ds, variants = _tables(tmp_path)
    means: dict[str, JsonValue] = {
        "id": "means",
        "type": "feature",
        "feature": _FrameMeans.name,
        "inputs": ["tracks"],
        "tracks": {"step": "trex"},
    }
    with registered_features(_FrameMeans):
        lined = _lined({"step": "means", "cameras": "all"})
        assert _refusals(ds, recipe_of(TREX_STEP, means, lined)) == []

        runs: dict[str, JsonValue] = {
            camera: {
                **run_reference(run_feature(ds, _FrameMeans(), tracks_run_id=variant))
            }
            for camera, variant in variants.items()
        }
        assert _refusals(ds, recipe_of(_lined(dict(runs)))) == []
        _run(ds, runs)


def test_a_plan_reads_the_table_of_a_computed_step(tmp_path: Path) -> None:
    """A written run states its columns, where the declarations do not."""
    ds = lined_study(tmp_path / "study", dict.fromkeys(ENTRIES, "ab"))
    keeps: dict[str, JsonValue] = {
        "id": "keeps",
        "type": "feature",
        "feature": _KeepsIds.name,
        "inputs": ["tracks"],
        "tracks": {"step": "trex"},
    }
    with registered_features(_KeepsIds):
        lined = _lined({"step": "keeps", "cameras": "all"})
        recipe = recipe_of(TREX_STEP, keeps, lined)
        assert _refusals(ds, recipe) == []

        _ = run_pipeline(ds, recipe_of(TREX_STEP, keeps))

        [message] = _refusals(ds, recipe)
        _named(message)


def test_a_plan_judges_no_stored_run_whose_table_is_gone(tmp_path: Path) -> None:
    ds, variants = _tables(tmp_path)
    runs: dict[str, JsonValue] = {}
    for camera, variant in variants.items():
        result = run_feature(ds, SpeedAngvel(), tracks_run_id=variant)
        runs[camera] = {**run_reference(result)}
        for table in feature_run_root(ds, result.feature, result.run_id or "").glob(
            "*.parquet"
        ):
            table.unlink()

    assert _refusals(ds, recipe_of(_lined(dict(runs)))) == []
