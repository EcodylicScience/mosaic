"""What a run over several cameras records, and what its manifest holds."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Final

import pytest

from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.helpers import make_entry_key
from mosaic.core.pipeline.index import feature_index, feature_index_path
from mosaic.core.pipeline.manifest import build_manifest
from mosaic.core.pipeline.run import (
    resolve_feature_identity,
    run_feature,
)
from mosaic.core.pipeline.types import CameraViews
from mosaic.core.scope import Scope
from tests.helpers import (
    ViewsFeature,
    ViewsInputs,
    add_tracks_table,
    make_dataset,
    output_mtimes,
    registered_track_schema,
    result_outputs,
    track_table,
)

X: Final = ("g", "x")
Y: Final = ("g", "y")


def _variant(
    ds: Dataset,
    camera: str,
    *entries: Entry,
    composition: str = "",
    std_format: str = "trex_v1",
    moved: float = 0.0,
) -> str:
    """Write a variant of *camera* over *entries* and return its run id."""
    run_id = f"trex.0.1-{camera * 10}"
    for group, sequence in entries:
        table = track_table(group, sequence)
        table["X"] += moved
        add_tracks_table(
            ds,
            run_id,
            table,
            camera=camera,
            std_format=std_format,
            consumed_composition=composition or f"raw-{camera}",
        )
    return run_id


def _variants(ds: Dataset, *entries: Entry) -> dict[str, str]:
    return {camera: _variant(ds, camera, *entries) for camera in ("a", "b")}


def _speed(ds: Dataset, variant: str) -> dict[str, str]:
    result = run_feature(ds, SpeedAngvel(), tracks_run_id=variant)
    assert result.run_id is not None
    return {"feature": result.feature, "run_id": result.run_id}


def _runs(ds: Dataset, variants: Mapping[str, str]) -> dict[str, dict[str, str]]:
    return {camera: _speed(ds, run_id) for camera, run_id in variants.items()}


def _cells(ds: Dataset, storage: str, run_id: str, column: str) -> dict[str, str]:
    rows = feature_index(feature_index_path(ds, storage)).read()
    rows = rows[rows["run_id"] == run_id]
    return {str(row["sequence"]): str(row[column]) for _, row in rows.iterrows()}


def test_a_row_over_runs_holds_each_cameras_cells_in_camera_order(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    runs = _runs(ds, _variants(ds, X))
    upstream = {
        camera: _cells(
            ds, run["feature"], run["run_id"], "consumed_tracks_composition"
        )["x"]
        for camera, run in runs.items()
    }
    expected = f"{upstream['a']}+{upstream['b']}"
    assert upstream["a"] and upstream["b"] and upstream["a"] != upstream["b"]

    cells: list[str] = []
    for order in (("a", "b"), ("b", "a")):
        views = {camera: runs[camera] for camera in order}
        result = run_feature(ds, ViewsFeature(params={"views": views}), overwrite=True)
        assert result.run_id is not None
        cells.append(
            _cells(ds, result.feature, result.run_id, "consumed_tracks_composition")[
                "x"
            ]
        )

    assert cells == [expected, expected]


def test_a_row_over_variants_covers_the_composition_of_every_variant(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = _variants(ds, X)

    result = run_feature(ds, ViewsFeature(params={"views": views}))

    assert result.run_id is not None
    cell = _cells(ds, result.feature, result.run_id, "consumed_tracks_composition")
    assert "raw-a" in cell["x"]
    assert "raw-b" in cell["x"]


@pytest.mark.parametrize("over_runs", [False, True], ids=["variants", "runs"])
def test_an_entry_one_camera_recomputed_is_computed_again_alone(
    tmp_path: Path, over_runs: bool
) -> None:
    ds = make_dataset(tmp_path / "ds")
    variants = _variants(ds, X, Y)
    views: Mapping[str, object] = _runs(ds, variants) if over_runs else variants
    feature = ViewsFeature(params={"views": dict(views)})
    first = run_feature(ds, feature)
    before = output_mtimes(ds, first)

    _ = _variant(ds, "b", X, composition="raw-b-again", moved=5.0)
    if over_runs:
        upstream = _speed(ds, variants["b"])
        assert upstream == views["b"]
    second = run_feature(ds, feature)

    assert second.run_id == first.run_id
    after = output_mtimes(ds, second)
    moved = {key for key in after if after[key] != before[key]}
    assert moved == {make_entry_key(*X)}


class _ScopeViews(ViewsFeature):
    name = "views-probe-scope"
    scope_dependent = True


@pytest.mark.parametrize("over_runs", [False, True], ids=["variants", "runs"])
@pytest.mark.parametrize("build", [ViewsFeature, _ScopeViews], ids=["entry", "scope"])
def test_the_predicted_run_id_is_the_executed_one(
    tmp_path: Path, over_runs: bool, build: type[ViewsFeature]
) -> None:
    ds = make_dataset(tmp_path / "ds")
    variants = _variants(ds, X, Y)
    views: Mapping[str, object] = variants
    if over_runs:
        # The run ids of the upstream runs are predicted before they run.
        views = {
            camera: {
                "feature": "speed-angvel__from__tracks",
                "run_id": resolve_feature_identity(
                    ds, SpeedAngvel(), scope=Scope(entries=[X, Y]), tracks_run_id=run_id
                )[0],
            }
            for camera, run_id in variants.items()
        }
    predicted, scope = resolve_feature_identity(
        ds, build(params={"views": dict(views)}), scope=Scope(entries=[X, Y])
    )
    if over_runs:
        assert _runs(ds, variants) == views

    result = run_feature(ds, build(params={"views": dict(views)}))

    assert result.run_id == predicted
    assert scope.entries == {X, Y}


def test_a_refit_of_a_scope_dependent_feature_over_views_is_ignored(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = _variants(ds, X)

    first = run_feature(ds, _ScopeViews(params={"views": views}), refit=True)
    again = run_feature(ds, _ScopeViews(params={"views": views}))

    assert again.run_id == first.run_id
    assert sorted(result_outputs(ds, again)) == [make_entry_key(*X)]
    assert "records no inputs" not in capsys.readouterr().err


def test_the_resolved_scope_of_views(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    with registered_track_schema("lab_v1", extends="trex_v1"):
        variants = {
            "a": _variant(ds, "a", X, Y),
            "b": _variant(ds, "b", X),
        }
        _ = _variant(ds, "b", Y, std_format="lab_v1")

        _, scope = build_manifest(
            ds,
            ViewsInputs(()),
            views=CameraViews.model_validate(variants),
        )

    assert scope.entries == {X, Y}
    assert scope.tracks_variants == tuple(sorted(variants.values()))
    assert len(scope.input_track_spaces) == 2
    assert set(scope.table_schemas) == {X}
    assert set(scope.tracks_schemas) == {X}
    assert not scope.tracks_cameras


def test_the_manifest_lists_each_entrys_tables_in_camera_order(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    variants = {"b": _variant(ds, "b", X), "a": _variant(ds, "a", X)}
    _ = _variant(ds, "b", Y)

    manifest, _ = build_manifest(
        ds, ViewsInputs(()), views=CameraViews.model_validate(variants)
    )

    both = manifest[make_entry_key(*X)]
    assert [Path(str(table)).parent.name for table, _ in both.file_specs] == [
        variants["a"],
        variants["b"],
    ]
    assert both.missing_inputs == ()
    assert manifest[make_entry_key(*Y)].missing_inputs == (0,)
