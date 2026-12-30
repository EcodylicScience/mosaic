"""What a run over several cameras records, and what its manifest holds."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Final

import pytest

from mosaic.behavior.feature_library.extract_templates import ExtractTemplates
from mosaic.behavior.feature_library.global_scaler import (
    GlobalScaler,
    ScalerModelArtifact,
)
from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.core.dataset import Dataset
from mosaic.core.helpers import make_entry_key
from mosaic.core.pipeline.index import (
    feature_index,
    feature_index_path,
    feature_run_root,
)
from mosaic.core.pipeline.inventory.params import RunParams, read_run_params
from mosaic.core.pipeline.manifest import build_manifest
from mosaic.core.pipeline.run import (
    resolve_feature_identity,
    run_feature,
)
from mosaic.core.pipeline.tracks_identity import tracks_variant_root
from mosaic.core.pipeline.types import CameraViews, Inputs, Result
from mosaic.core.scope import Scope
from tests.helpers import (
    FeatureInputReader,
    ScopeViewsFeature,
    ViewsFeature,
    ViewsInputs,
    add_recorded_variant,
    add_tracks_table,
    assert_run_refused,
    camera_variant,
    camera_variants,
    make_dataset,
    output_mtimes,
    registered_track_schema,
    result_outputs,
    speed_reference,
    speed_references,
    track_table,
    write_cameras,
)

X: Final = ("g", "x")
Y: Final = ("g", "y")


def _cells(ds: Dataset, storage: str, run_id: str, column: str) -> dict[str, str]:
    rows = feature_index(feature_index_path(ds, storage)).read()
    rows = rows[rows["run_id"] == run_id]
    return {str(row["sequence"]): str(row[column]) for _, row in rows.iterrows()}


def test_a_row_over_runs_holds_each_cameras_cells_in_camera_order(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    runs = speed_references(ds, camera_variants(ds, X))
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
    views = camera_variants(ds, X)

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
    variants = camera_variants(ds, X, Y)
    views: Mapping[str, object] = (
        speed_references(ds, variants) if over_runs else variants
    )
    feature = ViewsFeature(params={"views": dict(views)})
    first = run_feature(ds, feature)
    before = output_mtimes(ds, first)

    _ = camera_variant(ds, "b", X, composition="raw-b-again", moved=5.0)
    if over_runs:
        upstream = speed_reference(ds, variants["b"])
        assert upstream == views["b"]
    second = run_feature(ds, feature)

    assert second.run_id == first.run_id
    after = output_mtimes(ds, second)
    moved = {key for key in after if after[key] != before[key]}
    assert moved == {make_entry_key(*X)}


@pytest.mark.parametrize("over_runs", [False, True], ids=["variants", "runs"])
@pytest.mark.parametrize("build", [ViewsFeature, ScopeViewsFeature], ids=["entry", "scope"])
def test_the_predicted_run_id_is_the_executed_one(
    tmp_path: Path, over_runs: bool, build: type[ViewsFeature]
) -> None:
    ds = make_dataset(tmp_path / "ds")
    variants = camera_variants(ds, X, Y)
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
        assert speed_references(ds, variants) == views

    result = run_feature(ds, build(params={"views": dict(views)}))

    assert result.run_id == predicted
    assert scope.entries == {X, Y}


def test_a_refit_of_a_scope_dependent_feature_over_views_is_ignored(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = camera_variants(ds, X)

    first = run_feature(ds, ScopeViewsFeature(params={"views": views}), refit=True)
    again = run_feature(ds, ScopeViewsFeature(params={"views": views}))

    assert again.run_id == first.run_id
    assert sorted(result_outputs(ds, again)) == [make_entry_key(*X)]
    assert "records no inputs" not in capsys.readouterr().err


def test_the_resolved_scope_of_views(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    with registered_track_schema("lab_v1", extends="trex_v1"):
        variants = {
            "a": camera_variant(ds, "a", X, Y),
            "b": camera_variant(ds, "b", X),
        }
        _ = camera_variant(ds, "b", Y, std_format="lab_v1")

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
    variants = {"b": camera_variant(ds, "b", X), "a": camera_variant(ds, "a", X)}
    _ = camera_variant(ds, "b", Y)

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


def _run_params(ds: Dataset, result: Result) -> RunParams:
    """The ``params.json`` of *result*'s run."""
    assert result.run_id is not None
    params = read_run_params(feature_run_root(ds, result.feature, result.run_id)).params
    assert params is not None
    return params


def test_params_json_pins_the_run_of_each_view(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    runs = speed_references(ds, camera_variants(ds, X))
    views = {camera: runs[camera] for camera in ("b", "a")}

    result = run_feature(ds, ViewsFeature(params={"views": views}))

    params = _run_params(ds, result)
    assert [(ref.where, ref.feature, ref.run_id) for ref in params.resolved] == [
        (f"views[{camera}]", runs[camera]["feature"], runs[camera]["run_id"])
        for camera in ("a", "b")
    ]
    assert params.upstream_references() == (
        frozenset((run["feature"], run["run_id"]) for run in runs.values()),
        frozenset[str](),
    )


def test_a_view_over_a_run_without_a_run_id_is_refused(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    runs = speed_references(ds, camera_variants(ds, X))
    views = {"a": runs["a"], "b": {"feature": runs["b"]["feature"]}}

    feature = ViewsFeature(params={"views": views})
    message = assert_run_refused(ds, feature, "names no run id")

    assert "view 'b'" in message


@pytest.mark.parametrize(
    ("views", "named"),
    [
        ({"a": "b", "b": "a"}, ("camera 'b'", "camera 'a'")),
        ({"a": "a", "b": "a"}, ("camera 'a'", "camera 'b'")),
    ],
    ids=["swapped", "one-view"],
)
def test_views_over_the_run_of_another_camera_are_refused(
    tmp_path: Path, views: dict[str, str], named: tuple[str, str]
) -> None:
    ds = make_dataset(tmp_path / "ds")
    runs = speed_references(ds, camera_variants(ds, X))

    feature = ViewsFeature(
        params={"views": {key: runs[camera] for key, camera in views.items()}}
    )
    message = assert_run_refused(ds, feature, "g:x")

    read, key = named
    assert f"read {read}" in message
    assert f"not {key}" in message


def test_a_scaler_fitted_over_both_cameras_does_not_mix_a_view(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    # One run over a sequence of each camera, which the templates are drawn from.
    for camera, sequence in (("a", "one"), ("b", "two")):
        _ = add_recorded_variant(
            ds, "trex", ("g", sequence), camera=camera, version="0.2"
        )
    both = run_feature(ds, SpeedAngvel())
    templates = run_feature(
        ds,
        ExtractTemplates(
            ExtractTemplates.Inputs(
                (Result(feature=both.feature, run_id=both.run_id),)
            ),
            params={"n_templates": 20},
        ),
    )
    speeds = speed_references(ds, camera_variants(ds, X))
    fitted = run_feature(
        ds,
        GlobalScaler(
            GlobalScaler.Inputs((_input(speeds["a"]),)),
            params={
                "templates": ExtractTemplates.TemplatesArtifact().from_result(templates)
            },
        ),
    )
    applied = run_feature(
        ds,
        GlobalScaler(
            GlobalScaler.Inputs((_input(speeds["b"]),)),
            params={"model": ScalerModelArtifact().from_result(fitted)},
        ),
    )

    result = run_feature(
        ds,
        ViewsFeature(
            params={
                "views": {
                    "a": {"feature": fitted.feature, "run_id": fitted.run_id},
                    "b": {"feature": applied.feature, "run_id": applied.run_id},
                }
            }
        ),
    )

    assert sorted(result_outputs(ds, result)) == [make_entry_key(*X)]


def _input(reference: Mapping[str, str]) -> Result:
    return Result(feature=reference["feature"], run_id=reference["run_id"])


@pytest.mark.parametrize("origin", ["record", "made-from"])
def test_a_blank_camera_cell_behind_a_view_is_read_from_its_source(
    tmp_path: Path, origin: str
) -> None:
    ds = make_dataset(tmp_path / "ds")
    if origin == "record":
        variant = add_recorded_variant(ds, "trex", X, camera="a", row_camera="")
    else:
        source = add_recorded_variant(ds, "trex", X, camera="a")
        variant = "trex.0.1-madefrom00"
        add_tracks_table(
            ds,
            variant,
            track_table(*X),
            source=tracks_variant_root(ds.get_root("tracks"), source)
            / f"{make_entry_key(*X)}.parquet",
            consumed_source_roots=("tracks",),
        )
    views = {
        "a": speed_reference(ds, variant),
        "b": speed_reference(ds, camera_variant(ds, "b", X)),
    }

    result = run_feature(ds, ViewsFeature(params={"views": views}))

    assert sorted(result_outputs(ds, result)) == [make_entry_key(*X)]


@pytest.mark.parametrize("listed", [(), ("a", "b")], ids=["no-media", "media"])
@pytest.mark.parametrize("behind", ["unknown", "mixed", "unknown-beside-a"])
def test_a_view_over_a_run_of_no_one_camera_is_refused(
    tmp_path: Path, behind: str, listed: tuple[str, ...]
) -> None:
    ds = make_dataset(tmp_path / "ds")
    if listed:
        write_cameras(ds, {X: listed})
    runs = speed_references(ds, camera_variants(ds, X))
    unknown = speed_reference(ds, add_recorded_variant(ds, "trex", X))
    if behind == "unknown":
        upstream = unknown
    elif behind == "mixed":
        both = run_feature(ds, ViewsFeature(params={"views": runs}))
        upstream = {"feature": both.feature, "run_id": str(both.run_id)}
    else:
        joined = run_feature(
            ds, FeatureInputReader(Inputs((_input(runs["a"]), _input(unknown))))
        )
        upstream = {"feature": joined.feature, "run_id": str(joined.run_id)}

    feature = ViewsFeature(params={"views": {"a": upstream, "b": runs["b"]}})
    message = assert_run_refused(ds, feature, "g:x")

    assert f"read {'mixed' if behind == 'mixed' else 'unknown'}" in message
    assert "not camera 'a'" in message


def test_a_view_over_a_run_over_both_variants_reads_the_table_it_recorded(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = camera_variant(ds, "a", X)
    _ = camera_variant(ds, "b", Y)
    over_both = run_feature(ds, SpeedAngvel())
    assert len(_run_params(ds, over_both).consumed_tracks_variants()) == 2
    views = {
        "a": {"feature": over_both.feature, "run_id": str(over_both.run_id)},
        "b": speed_reference(
            ds, add_recorded_variant(ds, "trex", X, camera="b", version="0.2")
        ),
    }
    scope = Scope(entries=[X])

    first = run_feature(ds, ViewsFeature(params={"views": views}), scope=scope)
    _ = camera_variant(ds, "b", X)
    again = run_feature(
        ds, ViewsFeature(params={"views": views}), scope=scope, overwrite=True
    )

    assert sorted(result_outputs(ds, first)) == [make_entry_key(*X)]
    assert sorted(result_outputs(ds, again)) == [make_entry_key(*X)]
