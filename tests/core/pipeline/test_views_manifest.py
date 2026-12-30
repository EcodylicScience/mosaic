"""What a run over several cameras records, and what its manifest holds."""

from __future__ import annotations

import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Final, Literal

import pandas as pd
import pytest

from mosaic.behavior.feature_library.extract_templates import ExtractTemplates
from mosaic.behavior.feature_library.global_scaler import (
    GlobalScaler,
    ScalerModelArtifact,
)
from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.helpers import make_entry_key
from mosaic.core.manifest import DatasetLink
from mosaic.core.pipeline.index import (
    DriftReads,
    drifted_entries,
    feature_index,
    feature_index_path,
    feature_run_root,
)
from mosaic.core.pipeline.input_join import InputJoin
from mosaic.core.pipeline.inventory.params import RunParams, read_run_params
from mosaic.core.pipeline.manifest import build_manifest
from mosaic.core.pipeline.run import (
    resolve_feature_identity,
    run_feature,
)
from mosaic.core.pipeline.tracks_identity import tracks_variant_root
from mosaic.core.pipeline.tracks_index import tracks_compositions, tracks_index_path
from mosaic.core.pipeline.types import CameraViews, Inputs, Result
from mosaic.core.scope import Scope
from tests.helpers import (
    FeatureInputReader,
    ScopeViewsFeature,
    StackedViewsBelow,
    ViewsFeature,
    ViewsInputs,
    add_recorded_variant,
    add_tracks_table,
    assert_run_refused,
    camera_variant,
    camera_variants,
    lose_feature_output,
    lose_feature_row,
    make_dataset,
    output_mtimes,
    record_no_rows,
    registered_track_schema,
    result_outputs,
    speed_reference,
    speed_references,
    track_table,
    write_cameras,
)

X: Final = ("g", "x")
Y: Final = ("g", "y")
Z: Final = ("g", "z")
W: Final = ("g", "w")
V: Final = ("g", "v")


def _cells(ds: Dataset, storage: str, run_id: str, column: str) -> dict[str, str]:
    rows = feature_index(feature_index_path(ds, storage)).read()
    rows = rows[rows["run_id"] == run_id]
    return {str(row["sequence"]): str(row[column]) for _, row in rows.iterrows()}


def _reference(result: Result) -> dict[str, str]:
    assert result.run_id is not None
    return {"feature": result.feature, "run_id": result.run_id}


def _cameras_of(
    ds: Dataset, result: Result
) -> tuple[dict[Entry, set[str]], set[Entry]]:
    """The cameras named of each entry of *result*, and the entries of unknown camera."""
    assert result.run_id is not None
    supplied = DriftReads(ds).run_cameras(result.feature, result.run_id)
    return supplied.named, set(supplied.unknown)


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


def test_the_views_over_variants_join_their_compositions_in_camera_order(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    variants = camera_variants(ds, X)
    expected = "+".join(tracks_compositions(ds, (variants[c],))[X] for c in ("a", "b"))

    run_ids: list[str] = []
    for order in (("b", "a"), ("a", "b")):
        views = {camera: variants[camera] for camera in order}
        result = run_feature(ds, ViewsFeature(params={"views": views}), overwrite=True)
        assert result.run_id is not None
        run_ids.append(result.run_id)
        cells = _cells(ds, result.feature, result.run_id, "consumed_tracks_composition")
        assert cells["x"] == expected
        root = feature_run_root(ds, result.feature, result.run_id)
        params = read_run_params(root).params
        assert drifted_entries(ds, result.feature, result.run_id, params) == ()

    assert run_ids[0] == run_ids[1]


def test_a_camera_without_a_recorded_composition_is_warned_about(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = {"a": camera_variant(ds, "a", X), "b": camera_variant(ds, "b", X)}
    path = tracks_index_path(ds)
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows.loc[rows["run_id"] == views["b"], ["consumed_composition", "table_digest"]] = (
        ""
    )
    rows.to_csv(path, index=False)
    feature = ViewsFeature(params={"views": views})
    _ = run_feature(ds, feature)
    _ = capsys.readouterr()

    _ = run_feature(ds, feature)

    assert "record no source composition" in capsys.readouterr().err


def test_a_run_over_the_tracks_of_two_variants_keeps_its_cells(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = camera_variant(ds, "a", X)
    _ = camera_variant(ds, "b", Y)

    result = run_feature(ds, SpeedAngvel())

    assert result.run_id is not None
    assert _cells(ds, result.feature, result.run_id, "consumed_tracks_composition") == {
        "x": "raw-a;table=0fb5b87bb54b94bf",
        "y": "raw-b;table=6e51726810f7a1d6",
    }
    root = feature_run_root(ds, result.feature, result.run_id)
    params = read_run_params(root).params
    assert drifted_entries(ds, result.feature, result.run_id, params) == ()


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
@pytest.mark.parametrize(
    "build", [ViewsFeature, ScopeViewsFeature], ids=["entry", "scope"]
)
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
@pytest.mark.parametrize(
    "behind",
    [
        "unknown",
        "mixed",
        "mixed-variants",
        "unknown-beside-a",
        "joined-b-gone",
        "views-b-gone",
    ],
)
def test_a_view_over_a_run_of_no_one_camera_is_refused(
    tmp_path: Path, behind: str, listed: tuple[str, ...]
) -> None:
    ds = make_dataset(tmp_path / "ds")
    if listed:
        write_cameras(ds, {X: listed})
    variants = camera_variants(ds, X)
    runs = speed_references(ds, variants)
    unknown = speed_reference(ds, add_recorded_variant(ds, "trex", X))
    if behind == "unknown":
        upstream = unknown
    elif behind.startswith("mixed"):
        views = variants if behind == "mixed-variants" else runs
        both = run_feature(ds, ViewsFeature(params={"views": views}))
        upstream = {"feature": both.feature, "run_id": str(both.run_id)}
    else:
        second = unknown if behind == "unknown-beside-a" else runs["b"]
        made = run_feature(
            ds,
            ViewsFeature(params={"views": runs})
            if behind == "views-b-gone"
            else FeatureInputReader(Inputs((_input(runs["a"]), _input(second)))),
        )
        upstream = {"feature": made.feature, "run_id": str(made.run_id)}

    other = runs["b"]
    if behind.endswith("b-gone"):
        # The run of camera b that the upstream run read loses its row of the entry.
        lose_feature_row(ds, runs["b"], X)
        other = speed_reference(
            ds, add_recorded_variant(ds, "trex", X, camera="b", version="0.2")
        )
    feature = ViewsFeature(params={"views": {"a": upstream, "b": other}})
    message = assert_run_refused(ds, feature, "g:x")

    # A views run is of every camera that its record names, whatever its inputs hold.
    mixed = behind.startswith("mixed") or behind == "views-b-gone"
    assert f"read {'mixed' if mixed else 'unknown'}" in message
    assert "not camera 'a'" in message
    if mixed:
        assert message.endswith("over the tracks of camera 'a' alone")
    else:
        assert message.endswith("or name another run over camera 'a'")
    if behind == "joined-b-gone":
        lost = f"Run {runs['b']['run_id']!r} of {runs['b']['feature']!r}"
        assert lost in message


def test_a_views_run_reads_every_camera_its_record_names(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    write_cameras(ds, {X: ("a", "b")})
    runs = speed_references(ds, camera_variants(ds, X))
    views = run_feature(ds, ViewsFeature(params={"views": runs}))
    assert views.run_id is not None

    # The run of camera b is deleted, so no run behind the views run names b.
    lose_feature_row(ds, runs["b"], X)
    shutil.rmtree(feature_run_root(ds, runs["b"]["feature"], runs["b"]["run_id"]))

    reads = DriftReads(ds).input_camera_reads({}, [(views.feature, views.run_id)])
    assert (reads.read, reads.mixed) == ({}, {X: ("a", "b")})
    assert _cameras_of(ds, views) == ({X: {"a", "b"}}, {X})


def test_a_loss_behind_the_run_of_a_view_leaves_the_views_run_unknown(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    runs = speed_references(ds, camera_variants(ds, X))
    chains = {
        camera: _reference(run_feature(ds, FeatureInputReader(Inputs((_input(run),)))))
        for camera, run in runs.items()
    }
    views = run_feature(ds, ViewsFeature(params={"views": chains}))

    # The run of each view holds the entry, and the run behind that of b lost it.
    lose_feature_row(ds, runs["b"], X)

    assert _cameras_of(ds, views) == ({X: {"a", "b"}}, {X})


def test_a_single_camera_chain_is_of_its_camera(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    runs = speed_references(ds, camera_variants(ds, X, Y))

    chain = run_feature(ds, FeatureInputReader(Inputs((_input(runs["a"]),))))

    assert _cameras_of(ds, chain) == ({X: {"a"}, Y: {"a"}}, set())


def test_an_entry_that_an_input_is_settled_for_keeps_its_camera(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    variants = camera_variants(ds, X)
    runs = speed_references(ds, variants)
    chain = run_feature(ds, FeatureInputReader(Inputs((_input(runs["a"]),))))

    # The table of the entry records no row, so no run over it owes the entry.
    record_no_rows(ds, variants["a"], X)
    lose_feature_row(ds, runs["a"], X)
    lose_feature_output(ds, runs["a"], X)

    assert _cameras_of(ds, chain)[1] == set[Entry]()


def test_a_stacked_run_reads_each_entry_from_one_input(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    variant = camera_variant(ds, "a", X, Y)
    halves = [
        run_feature(
            ds,
            SpeedAngvel(params={"step_size": step}),
            tracks_run_id=variant,
            scope=Scope(entries=[entry]),
        )
        for step, entry in ((1, X), (3, Y))
    ]
    stacked = run_feature(
        ds,
        StackedViewsBelow(
            StackedViewsBelow.Inputs(tuple(_input(_reference(h)) for h in halves))
        ),
    )

    assert _cameras_of(ds, stacked) == ({X: {"a"}, Y: {"a"}}, set())


@pytest.mark.parametrize("lost", [False, True], ids=["rows-present", "rows-lost"])
def test_the_scope_of_a_stacked_input_is_read_once_for_all_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lost: bool
) -> None:
    ds = make_dataset(tmp_path / "ds")
    first, second = (X, Y), (Z, W, V)
    variant = camera_variant(ds, "a", *first, *second)
    halves = [
        run_feature(
            ds,
            SpeedAngvel(params={"step_size": step}),
            tracks_run_id=variant,
            scope=Scope(entries=list(held)),
        )
        for step, held in ((1, first), (3, second))
    ]
    stacked = run_feature(
        ds,
        StackedViewsBelow(
            StackedViewsBelow.Inputs(tuple(_input(_reference(h)) for h in halves))
        ),
    )
    if lost:
        for half, held in zip(halves, (first, second), strict=True):
            for entry in held:
                lose_feature_row(ds, _reference(half), entry)
    asked: list[RunParams] = []
    asked_scope = RunParams.asked_scope

    def counting(params: RunParams) -> set[tuple[str, str]]:
        asked.append(params)
        return asked_scope(params)

    monkeypatch.setattr(RunParams, "asked_scope", counting)

    # An input that lost its rows leaves no record of a camera to read.
    cameras = {} if lost else {entry: {"a"} for entry in (*first, *second)}
    assert _cameras_of(ds, stacked) == (cameras, set())
    assert len(asked) <= len(halves)


@pytest.mark.parametrize("missing", ["keep", "refuse"])
def test_a_declared_join_that_lost_a_later_input(
    tmp_path: Path, missing: Literal["keep", "refuse"]
) -> None:
    ds = make_dataset(tmp_path / "ds")
    runs = speed_references(ds, camera_variants(ds, X))
    joined = run_feature(
        ds,
        FeatureInputReader(Inputs((_input(runs["a"]), _input(runs["b"])))),
        join=InputJoin(missing=missing),
    )

    lose_feature_row(ds, runs["b"], X)

    # A join that keeps a row without a later input computes an entry without it.
    unknown = set[Entry]() if missing == "keep" else {X}
    assert _cameras_of(ds, joined)[1] == unknown


def test_a_declared_join_that_lost_input_0_is_of_an_unknown_camera(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    runs = speed_references(ds, camera_variants(ds, X))
    joined = run_feature(
        ds,
        FeatureInputReader(Inputs((_input(runs["a"]), _input(runs["b"])))),
        join=InputJoin(missing="keep"),
    )

    lose_feature_row(ds, runs["a"], X)

    assert _cameras_of(ds, joined)[1] == {X}


def test_a_run_read_through_a_link_keeps_its_camera(tmp_path: Path) -> None:
    source = make_dataset(tmp_path / "source")
    runs = speed_references(source, camera_variants(source, X))
    linked = run_feature(source, FeatureInputReader(Inputs((_input(runs["a"]),))))
    ds = make_dataset(tmp_path / "ds")
    _ = ds.add_link(DatasetLink(id="source", path=str(source.base_dir)))

    own = run_feature(ds, FeatureInputReader(Inputs((_input(_reference(linked)),))))

    assert _cameras_of(ds, own) == ({X: {"a"}}, set())


def test_a_lost_input_does_not_change_the_media_scale_read(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    write_cameras(ds, {X: ("a", "b")})
    variant = camera_variant(ds, "a", X)
    halves = [
        run_feature(ds, SpeedAngvel(params={"step_size": step}), tracks_run_id=variant)
        for step in (1, 3)
    ]
    joined = run_feature(
        ds, FeatureInputReader(Inputs(tuple(_input(_reference(h)) for h in halves)))
    )
    assert joined.run_id is not None
    run = (joined.feature, joined.run_id)

    lose_feature_row(ds, _reference(halves[1]), X)

    assert DriftReads(ds).input_camera_reads({}, [run]).read == {X: "a"}
    assert DriftReads(ds).run_cameras(*run).unknown == {X}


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
