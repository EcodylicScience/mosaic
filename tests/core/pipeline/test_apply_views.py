"""A run of a feature over several cameras hands it one table per camera."""

from __future__ import annotations

import json
import shutil
import warnings
from collections.abc import Callable, Generator, Mapping
from pathlib import Path
from typing import ClassVar, Final

import pandas as pd
import pytest

from mosaic.behavior.feature_library.extract_templates import ExtractTemplates
from mosaic.behavior.feature_library.global_tsne import GlobalTSNE
from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.helpers import make_entry_key
from mosaic.core.params import Params
from mosaic.core.pipeline import run as run_module
from mosaic.core.pipeline.column_contract import Column, Requirement
from mosaic.core.pipeline.index import feature_index, feature_index_path
from mosaic.core.pipeline.label_series import LabelRevisionRef
from mosaic.core.pipeline.refusal import Refusal
from mosaic.core.pipeline.run import AllEntriesFailed, compute_run_id, run_feature
from mosaic.core.pipeline.tracks_identity import tracks_variant_root
from mosaic.core.pipeline.tracks_index import tracks_index_path
from mosaic.core.pipeline.types import (
    CameraViews,
    DependencyLookup,
    GroundTruthLabelsSource,
    InputStream,
    NNResult,
)
from mosaic.core.pipeline.types.views import stand_in_views
from mosaic.core.pipeline._utils import ResolvedScope
from mosaic.core.scope import Scope
from mosaic.core.spaces import TRACK_SPACES, TrackSpace
from mosaic.runlog import read_run, run_log_dir
from tests.helpers import (
    VIEWS_FEATURE,
    ParallelViewsFeature,
    ViewsFeature,
    ViewsInputs,
    ViewsParams,
    ViewsReader,
    add_moving_tracks,
    add_recorded_variant,
    add_tracks_table,
    as_source_rows,
    entry_error_reasons,
    install_read_converters,
    logged_events,
    make_dataset,
    registered_read_converters,
    registered_track_schema,
    result_outputs,
    scanned_read_dataset,
    set_tracks_cell,
    track_table,
    world_track_table,
)

X: Final = ("g", "x")
Y: Final = ("g", "y")
Z: Final = ("g", "z")
W: Final = ("g", "w")


def _key(entry: Entry) -> str:
    return make_entry_key(*entry)


def _variants(ds: Dataset, entries: Mapping[str, tuple[Entry, ...]]) -> dict[str, str]:
    """A tracks variant of each camera of *entries*, over that camera's entries."""
    return {
        camera: add_recorded_variant(ds, "trex", *held, camera=camera)
        for camera, held in entries.items()
    }


def _two_cameras(ds: Dataset, *entries: Entry) -> dict[str, str]:
    return _variants(ds, {"a": entries, "b": entries})


def _variant_of(
    ds: Dataset,
    camera: str,
    *entries: Entry,
    std_format: str = "trex_v1",
    world: bool = False,
) -> str:
    """A variant of *camera* whose tables are of *std_format*."""
    run_id = f"trex.0.1-{camera * 10}"
    build = world_track_table if world else track_table
    for group, sequence in entries:
        add_tracks_table(
            ds,
            run_id,
            build(group, sequence),
            std_format=std_format,
            camera=camera,
        )
    return run_id


def _run_log_names(ds: Dataset) -> set[str]:
    return {path.name for path in run_log_dir(ds.base_dir).glob("*.jsonl")}


def _features_tree(ds: Dataset) -> set[Path]:
    return set(ds.get_root("features").rglob("*"))


def _assert_refused(
    ds: Dataset,
    feature: ViewsReader,
    message: str,
    *,
    tracks_run_id: str | None = None,
    overlap_frames: int = 0,
    filter_start_frame: int | None = None,
    filter_end_frame: int | None = None,
    filter_start_time: float | None = None,
    filter_end_time: float | None = None,
) -> str:
    """Refuse the run of *feature*, and leave one failed attempt that names no run.

    Returns:
        The message of the refusal.
    """
    logs, tree = _run_log_names(ds), _features_tree(ds)

    with pytest.raises((ValueError, Refusal), match=message) as refused:
        _ = run_feature(
            ds,
            feature,
            tracks_run_id=tracks_run_id,
            overlap_frames=overlap_frames,
            filter_start_frame=filter_start_frame,
            filter_end_frame=filter_end_frame,
            filter_start_time=filter_start_time,
            filter_end_time=filter_end_time,
            execution_id="REFUSED",
        )

    assert _run_log_names(ds) - logs == {"REFUSED.jsonl"}
    snapshot = read_run(run_log_dir(ds.base_dir), "REFUSED")
    assert snapshot is not None
    assert snapshot["status"] == "failed"
    assert snapshot["run_id"] == ""
    assert str(refused.value) in json.loads(snapshot["error_json"])["message"]
    assert _features_tree(ds) == tree
    return str(refused.value)


def test_each_entry_is_computed_from_the_table_of_each_camera(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = _two_cameras(ds, X, Y)

    result = run_feature(ds, ViewsFeature(params={"views": views}))

    outputs = result_outputs(ds, result)
    assert sorted(outputs) == [_key(X), _key(Y)]
    for table in outputs.values():
        assert sorted(table["camera"].unique()) == ["a", "b"]
        assert len(table) == 2 * len(track_table(*X))


def test_the_run_id_names_both_variants_in_any_order(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = _two_cameras(ds, X)
    feature = ViewsFeature(params={"views": views})

    result = run_feature(ds, feature)
    swapped = run_feature(
        ds, ViewsFeature(params={"views": dict(reversed(views.items()))})
    )

    expected, _ = compute_run_id(
        feature,
        None,
        None,
        ResolvedScope(
            entries={X},
            selector=Scope(),
            tracks_variants=tuple(sorted(views.values())),
        ),
    )
    assert result.run_id == expected
    assert swapped.run_id == expected


@pytest.mark.parametrize("mode", ["thread", "process"])
def test_an_entry_that_lacks_a_camera_fails_alone(tmp_path: Path, mode: str) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = _variants(ds, {"a": (X, Y), "b": (X,), "c": (X, Y)})

    result = run_feature(
        ds,
        ParallelViewsFeature(params={"views": views}),
        parallel_workers=2,
        parallel_mode=mode,
        execution_id="PARTIAL",
    )

    assert sorted(result_outputs(ds, result)) == [_key(X)]
    assert entry_error_reasons(ds.base_dir, "PARTIAL") == {_key(Y): "view_missing"}
    [event] = logged_events(ds.base_dir, "PARTIAL", "entry_error")
    assert "'b'" in str(event["error"])
    snapshot = read_run(run_log_dir(ds.base_dir), "PARTIAL")
    assert snapshot is not None
    assert (snapshot["status"], snapshot["entries_failed"]) == ("finished", 1)


def test_an_entry_without_the_first_camera_pairs_no_table_with_it(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = _variants(ds, {"a": (X,), "b": (X, Z), "c": (X, Z)})

    result = run_feature(ds, ViewsFeature(params={"views": views}), execution_id="NO_A")

    assert sorted(result_outputs(ds, result)) == [_key(X)]
    [event] = logged_events(ds.base_dir, "NO_A", "entry_error")
    assert "camera 'a'," in str(event["error"])


def test_an_entry_that_only_the_last_camera_holds_is_an_entry_of_the_run(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = _variants(ds, {"a": (X,), "b": (X, Y)})

    result = run_feature(
        ds, ViewsFeature(params={"views": views}), execution_id="ONLY_B"
    )

    assert sorted(result_outputs(ds, result)) == [_key(X)]
    assert entry_error_reasons(ds.base_dir, "ONLY_B") == {_key(Y): "view_missing"}


class _NoApply(ViewsReader):
    """A feature with views and no ``apply_views``."""


class _TwoFieldsParams(ViewsParams):
    other: CameraViews


class _TwoFields(ViewsFeature):
    Params = _TwoFieldsParams


class _Fits(ViewsFeature):
    fits: ClassVar[bool] = True


class _RevisionParams(ViewsParams):
    labels: GroundTruthLabelsSource


class _Revision(ViewsFeature):
    Params = _RevisionParams


class _FilteredParams(ViewsParams):
    pair_filter: NNResult | None = None


class _Filtered(ViewsFeature):
    Params = _FilteredParams


type _Build = Callable[[dict[str, str]], ViewsReader]

_REFUSED: Final[tuple[tuple[str, _Build, str], ...]] = (
    ("no-apply", lambda v: _NoApply(params={"views": v}), "no apply_views"),
    (
        "two-fields",
        lambda v: _TwoFields(params={"views": v, "other": v}),
        "CameraViews fields 'views', 'other'",
    ),
    (
        "beside-inputs",
        lambda v: ViewsFeature(ViewsInputs(("tracks",)), {"views": v}),
        "takes no inputs",
    ),
    ("fits", lambda v: _Fits(params={"views": v}), "fits no model"),
    (
        "stand-in",
        lambda v: ViewsFeature(params={"views": stand_in_views(v["a"])}),
        "cameras that are not known yet",
    ),
    (
        "unresolved",
        lambda v: ViewsFeature(params={"views": {"step": "trex", "cameras": "all"}}),
        "reference that nothing resolved",
    ),
    (
        "revision",
        lambda v: _Revision(
            params={
                "views": v,
                "labels": GroundTruthLabelsSource(
                    revisions=(LabelRevisionRef(key="scored"),)
                ),
            }
        ),
        "revision of the behavior series",
    ),
    (
        "pair-filter",
        lambda v: _Filtered(
            params={
                "views": v,
                "pair_filter": {"feature": "nearest-neighbor", "run_id": "0.1-aa"},
            }
        ),
        "pair_filter does not reach",
    ),
)


@pytest.mark.parametrize(
    ("build", "message"),
    [(build, message) for _, build, message in _REFUSED],
    ids=[name for name, _, _ in _REFUSED],
)
def test_a_feature_that_cannot_read_views_is_refused(
    tmp_path: Path, build: _Build, message: str
) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = _two_cameras(ds, X)

    _ = _assert_refused(ds, build(views), message)


class _Overlapping(ViewsFeature):
    accepts_overlap = True


def test_overlap_is_refused(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = _two_cameras(ds, X)
    feature = _Overlapping(params={"views": views})

    _ = _assert_refused(ds, feature, "own frames", overlap_frames=5)


def test_a_tracks_run_id_is_refused(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = _two_cameras(ds, X)
    feature = ViewsFeature(params={"views": views})

    _ = _assert_refused(ds, feature, "tracks_run_id", tracks_run_id=views["a"])


def test_an_empty_pair_filter_is_accepted(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = _two_cameras(ds, X)

    result = run_feature(
        ds,
        _Filtered(params={"views": views, "pair_filter": {"feature": ""}}),
    )

    assert sorted(result_outputs(ds, result)) == [_key(X)]


@pytest.mark.parametrize(
    "argument",
    [
        "filter_start_frame",
        "filter_end_frame",
        "filter_start_time",
        "filter_end_time",
    ],
)
def test_a_filter_argument_is_refused(tmp_path: Path, argument: str) -> None:
    ds = make_dataset(tmp_path / "ds")
    feature = ViewsFeature(params={"views": _two_cameras(ds, X)})

    message = _assert_refused(
        ds,
        feature,
        argument,
        filter_start_frame=1 if argument == "filter_start_frame" else None,
        filter_end_frame=9 if argument == "filter_end_frame" else None,
        filter_start_time=0.1 if argument == "filter_start_time" else None,
        filter_end_time=0.9 if argument == "filter_end_time" else None,
    )

    assert "step before" in message
    assert "step after" in message


def test_views_of_two_schema_families_are_refused(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = {
        "a": _variant_of(ds, "a", X),
        "b": _variant_of(ds, "b", X, std_format="mosaic_v1"),
    }

    _ = _assert_refused(ds, _EverySpace(params={"views": views}), "schema|famil")


def test_variants_under_swapped_keys_are_refused(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = _two_cameras(ds, X)
    swapped = {"a": views["b"], "b": views["a"]}

    _ = _assert_refused(ds, ViewsFeature(params={"views": swapped}), "camera")


@pytest.mark.parametrize("producer", ["extract-templates", "global-tsne"])
def test_a_view_over_a_run_that_wrote_no_rows_is_refused(
    tmp_path: Path, producer: str
) -> None:
    ds = make_dataset(tmp_path / "ds")
    add_moving_tracks(ds, "trex.0.1-0000000000", "one", "two", "three")
    speeds = run_feature(ds, SpeedAngvel())
    templates = run_feature(
        ds,
        ExtractTemplates(
            ExtractTemplates.Inputs((speeds,)), params={"n_templates": 100}
        ),
    )
    empty = templates
    if producer == "global-tsne":
        empty = run_feature(
            ds,
            GlobalTSNE(
                GlobalTSNE.Inputs((speeds,)),
                params={
                    "templates": ExtractTemplates.TemplatesArtifact().from_result(
                        templates
                    ),
                    "perplexity": 10,
                    "n_jobs": 1,
                    "map_rows": False,
                    "fit": {"exaggeration_iters": 50, "iters": 50},
                    "mapping": {"iters": 20},
                },
            ),
        )
    reference = {"feature": empty.feature, "run_id": empty.run_id}
    feature = ViewsFeature(params={"views": {"a": reference, "b": reference}})

    _ = _assert_refused(ds, feature, r"views\[a\]")


def test_a_run_over_again_is_a_cache_hit(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    feature = ViewsFeature(params={"views": _two_cameras(ds, X, Y)})
    first = run_feature(ds, feature)

    second = run_feature(ds, feature, execution_id="AGAIN")

    assert second.run_id == first.run_id
    snapshot = read_run(run_log_dir(ds.base_dir), "AGAIN")
    assert snapshot is not None
    assert snapshot["cache_hit"] is True


class _EverySpace(ViewsFeature):
    track_spaces: ClassVar[frozenset[TrackSpace]] = frozenset(TRACK_SPACES)


def _blank_space(ds: Dataset, schema: str) -> None:
    """Blank the space that the registry gave each row of *schema*."""
    path = tracks_index_path(ds)
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows.loc[rows["std_format"] == schema, "std_format_space"] = ""
    rows.to_csv(path, index=False)


class _EmptyParams(Params):
    pass


class _PassThrough(ViewsReader):
    """A track-shaped run: it returns the tracks table it was handed."""

    name = "test-views-pass"
    track_spaces: ClassVar[frozenset[TrackSpace]] = frozenset(TRACK_SPACES)
    Params = _EmptyParams

    def __init__(self) -> None:
        super().__init__(ViewsInputs(("tracks",)))


def _passed(ds: Dataset, variant: str) -> dict[str, object]:
    """The reference to a track-shaped run over *variant*."""
    result = run_feature(ds, _PassThrough(), tracks_run_id=variant)
    return {"feature": result.feature, "run_id": result.run_id}


@pytest.mark.parametrize("over_runs", [False, True], ids=["variants", "runs"])
@pytest.mark.parametrize("world", ["both", "b", "unregistered"])
def test_views_in_world_meters_are_refused_for_a_feature_that_declares_no_space(
    tmp_path: Path, over_runs: bool, world: str
) -> None:
    ds = make_dataset(tmp_path / "ds")
    with registered_track_schema("lab_world_v1", extends="mosaic_world_v1"):
        schema = "lab_world_v1" if world == "unregistered" else "mosaic_world_v1"
        # Camera a of the case of camera b alone is in the same family, and its
        # rows record no space.
        first = "lab_world_v1" if world == "b" else schema
        variants = {
            "a": _variant_of(ds, "a", X, std_format=first, world=True),
            "b": _variant_of(ds, "b", X, std_format=schema, world=True),
        }
    if world == "b":
        _blank_space(ds, "lab_world_v1")
    views: dict[str, object] = dict(variants)
    if over_runs:
        views = {camera: _passed(ds, run_id) for camera, run_id in variants.items()}

    with pytest.raises(Refusal) as refused:
        _ = run_feature(ds, ViewsFeature(params={"views": views}))

    assert refused.value.reason == "schema_family_mismatch"
    result = run_feature(ds, _EverySpace(params={"views": views}))
    assert sorted(result_outputs(ds, result)) == [_key(X)]


@pytest.mark.parametrize("unknown", ["both", "b"])
def test_tables_of_no_known_space_give_one_warning(
    tmp_path: Path, unknown: str
) -> None:
    ds = make_dataset(tmp_path / "ds")
    with registered_track_schema("lab_px_v1"):
        first = _variant_of(
            ds, "a", X, std_format="lab_px_v1" if unknown == "both" else "mosaic_v1"
        )
        views = {"a": first, "b": _variant_of(ds, "b", X, std_format="lab_px_v1")}
    _blank_space(ds, "lab_px_v1")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _ = run_feature(ds, ViewsFeature(params={"views": views}))

    named = [w for w in caught if "lab_px_v1" in str(w.message)]
    assert len(named) == 1, [str(w.message) for w in caught]


@pytest.fixture
def read_converters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    """The converters of a test's raw files, which a spawned worker loads too."""
    install_read_converters(monkeypatch, tmp_path / "plugins")
    with registered_read_converters():
        yield


def _two_source_cameras(root: Path, *, source: bool) -> tuple[Dataset, dict[str, str]]:
    """Two cameras converted from raw files, those of camera ``b`` in ``raw_b``.

    Camera ``b`` is a second conversion, which adds 100 to each ``X``. Under
    *source* no row keeps a table, and each is converted when it is read.
    """
    ds = scanned_read_dataset(root, ("x", "y"), src_format="read__side_file")
    side = ds.base_dir / "side.txt"
    _ = side.write_text("100", encoding="utf-8")
    assert ds.convert_all_tracks().ok
    first = str(pd.read_csv(tracks_index_path(ds), dtype=str)["run_id"].iloc[0])
    assert ds.convert_all_tracks({"side": str(side)}).ok
    if source:
        as_source_rows(ds)
    path = tracks_index_path(ds)
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    second = next(run for run in rows["run_id"] if run != first)
    of_second = rows["run_id"] == second
    rows["camera"] = of_second.map({True: "b", False: "a"})
    for label in rows.index[of_second]:
        raw = ds.resolve_path(str(rows.loc[label, "source_abs_path"]))
        copy = ds.base_dir / "raw_b" / raw.name
        copy.parent.mkdir(exist_ok=True)
        _ = shutil.copy(raw, copy)
        rows.loc[label, "source_abs_path"] = str(copy)
    rows.to_csv(path, index=False)
    return ds, {"a": first, "b": second}


@pytest.mark.usefixtures("read_converters")
@pytest.mark.parametrize("mode", ["thread", "process"])
def test_views_over_source_rows_read_what_stored_tables_hold(
    tmp_path: Path, mode: str
) -> None:
    stored, views = _two_source_cameras(tmp_path / "stored", source=False)
    source, source_views = _two_source_cameras(tmp_path / "source", source=True)
    run = run_feature(stored, ParallelViewsFeature(params={"views": views}))

    read = run_feature(
        source,
        ParallelViewsFeature(params={"views": source_views}),
        parallel_workers=2,
        parallel_mode=mode,
    )

    expected, found = result_outputs(stored, run), result_outputs(source, read)
    assert sorted(found) == sorted(expected) == ["g__x", "g__y"]
    for key, table in expected.items():
        pd.testing.assert_frame_equal(found[key], table)

    (source.base_dir / "raw_b" / "x.rt").unlink()
    shutil.rmtree(source.get_root("features"))
    lost = run_feature(
        source,
        ParallelViewsFeature(params={"views": source_views}),
        parallel_workers=2,
        parallel_mode=mode,
        execution_id="GONE",
    )

    assert sorted(result_outputs(source, lost)) == ["g__y"]
    assert [
        event["key"] for event in logged_events(source.base_dir, "GONE", "entry_error")
    ] == ["g__x"]


def _speed(ds: Dataset, variant: str) -> dict[str, object]:
    result = run_feature(ds, SpeedAngvel(), tracks_run_id=variant)
    return {"feature": result.feature, "run_id": result.run_id}


def _empty_table(path: Path) -> None:
    pd.read_parquet(path).iloc[0:0].to_parquet(path)


@pytest.mark.parametrize("written", [False, True], ids=["no-row", "zero-row"])
def test_an_entry_that_no_run_holds_rows_of_is_not_a_loss(
    tmp_path: Path, written: bool
) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = _two_cameras(ds, X, Z, W)
    for camera, run_id in views.items():
        for group, sequence in (Z, W) if camera == "b" else (Z,):
            if not written:
                table = tracks_variant_root(ds.get_root("tracks"), run_id)
                _empty_table(table / f"{_key((group, sequence))}.parquet")
    if not written:
        set_tracks_cell(ds, "n_rows", "0", entry=Z)
    runs = {camera: _speed(ds, run_id) for camera, run_id in views.items()}
    if written:
        for camera, reference in runs.items():
            storage, run_id = str(reference["feature"]), str(reference["run_id"])
            path = feature_index_path(ds, storage)
            emptied = (Z, W) if camera == "b" else (Z,)
            index = pd.read_csv(path, dtype=str, keep_default_na=False)
            for group, sequence in emptied:
                chosen = (
                    (index["run_id"] == run_id)
                    & (index["group"] == group)
                    & (index["sequence"] == sequence)
                )
                _empty_table(
                    ds.resolve_path(str(index.loc[chosen, "abs_path"].iloc[0]))
                )
                index.loc[chosen, "n_rows"] = "0"
            index.to_csv(path, index=False)

    result = run_feature(
        ds, ViewsFeature(params={"views": runs}), execution_id="ROWLESS"
    )

    assert sorted(result_outputs(ds, result)) == [_key(X)]
    assert entry_error_reasons(ds.base_dir, "ROWLESS") == {_key(W): "view_missing"}
    rows = feature_index(feature_index_path(ds, result.feature)).read()
    assert _key(Z) not in {
        _key((str(g), str(s)))
        for g, s in zip(rows["group"], rows["sequence"], strict=True)
    }


def test_an_entry_of_tables_without_rows_over_variants_is_a_loss(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = _two_cameras(ds, X, Z)
    for run_id in views.values():
        root = tracks_variant_root(ds.get_root("tracks"), run_id)
        _empty_table(root / f"{_key(Z)}.parquet")

    result = run_feature(
        ds, ViewsFeature(params={"views": views}), execution_id="EMPTY"
    )

    assert sorted(result_outputs(ds, result)) == [_key(X)]
    assert entry_error_reasons(ds.base_dir, "EMPTY") == {_key(Z): "view_missing"}


def test_a_run_over_views_reads_no_covariates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = _two_cameras(ds, X)

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("a run over views read covariates")

    monkeypatch.setattr(run_module, "tracks_covariates", refuse)
    _ = run_feature(ds, ViewsFeature(params={"views": views}), execution_id="COV")

    [end] = logged_events(ds.base_dir, "COV", "entry_end")
    assert end.get("frames") is None
    assert end.get("ids_per_frame") is None


class _Requiring(ViewsFeature):
    requires: ClassVar[tuple[Requirement, ...]] = (Column("absent_column"),)


def test_a_table_without_a_required_column_names_the_views(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = _two_cameras(ds, X)

    with pytest.raises(AllEntriesFailed):
        _ = run_feature(ds, _Requiring(params={"views": views}), execution_id="COLUMN")

    [event] = logged_events(ds.base_dir, "COLUMN", "entry_error")
    error = str(event["error"])
    assert "views[a]" in error
    assert "views[b]" in error


class _NoViews(ViewsFeature):
    name = "test-no-views"
    Params = _EmptyParams


def _sequences(ds: Dataset, storage: str) -> list[str]:
    rows = feature_index(feature_index_path(ds, storage)).read()
    return [str(sequence) for sequence in rows["sequence"]]


def test_a_scope_of_no_entry_writes_no_global_row(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = _two_cameras(ds, X)

    result = run_feature(
        ds,
        ViewsFeature(params={"views": views}),
        scope=Scope(entries=[("g", "absent")]),
    )

    path = feature_index_path(ds, result.feature)
    assert not path.exists() or "__global__" not in _sequences(ds, result.feature)


def test_a_feature_without_inputs_or_views_writes_its_global_row(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")

    result = run_feature(ds, _NoViews())

    assert _sequences(ds, result.feature) == ["__global__"]


def test_a_table_that_cannot_be_read_ends_the_run(tmp_path: Path) -> None:
    """As a load of one input does, so it is not recorded as one entry's loss."""
    ds = make_dataset(tmp_path / "ds")
    views = _two_cameras(ds, X, Y)
    table = (
        tracks_variant_root(ds.get_root("tracks"), views["b"]) / f"{_key(X)}.parquet"
    )
    written = bytearray(table.read_bytes())
    # The first page header, which leaves the footer readable.
    written[4:64] = bytes(60)
    _ = table.write_bytes(bytes(written))

    with pytest.raises(OSError):
        _ = run_feature(
            ds, ViewsFeature(params={"views": views}), execution_id="CORRUPT"
        )

    assert logged_events(ds.base_dir, "CORRUPT", "entry_error") == []


class _Unloaded(ViewsFeature):
    """Its ``load_state`` loads nothing, so a run of it would fit."""

    fit_called: bool = False

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        return False

    def fit(self, inputs: InputStream) -> None:
        self.fit_called = True


class _FitsSetInInit(_Unloaded):
    def __init__(self, params: dict[str, object]) -> None:
        super().__init__(params=params)
        self.fits = True


@pytest.mark.parametrize("over_runs", [False, True], ids=["variants", "runs"])
@pytest.mark.parametrize("build", [_Unloaded, _FitsSetInInit])
@pytest.mark.parametrize("refit", [False, True], ids=["run", "refit"])
def test_a_run_over_views_that_would_fit_is_refused(
    tmp_path: Path, over_runs: bool, build: type[_Unloaded], refit: bool
) -> None:
    ds = make_dataset(tmp_path / "ds")
    variants = _two_cameras(ds, X)
    views: dict[str, object] = dict(variants)
    if over_runs:
        views = {camera: _passed(ds, run_id) for camera, run_id in variants.items()}
    feature = build(params={"views": views})
    logs, tree = _run_log_names(ds), _features_tree(ds)

    with pytest.raises(ValueError, match="fits no model") as refused:
        _ = run_feature(ds, feature, refit=refit, execution_id="REFUSED")

    assert "load_state returned False" in str(refused.value)
    assert not feature.fit_called
    assert _run_log_names(ds) - logs == {"REFUSED.jsonl"}
    snapshot = read_run(run_log_dir(ds.base_dir), "REFUSED")
    assert snapshot is not None
    assert snapshot["status"] == "failed"
    assert str(refused.value) in json.loads(snapshot["error_json"])["message"]
    # The run is named and its root made before load_state is asked.
    run_id = snapshot["run_id"]
    assert run_id
    root = ds.get_root("features") / VIEWS_FEATURE
    left = {path for path in _features_tree(ds) - tree if path.is_file()}
    assert left == {
        root / "index.csv",
        root / "index.csv.lock",
        root / run_id / ".identity_scheme",
        root / run_id / "params.json",
    }
    assert len(feature_index(feature_index_path(ds, VIEWS_FEATURE)).read()) == 0

    result = run_feature(ds, ViewsFeature(params={"views": views}))

    assert result.run_id == run_id
    assert sorted(result_outputs(ds, result)) == [_key(X)]


def test_a_blank_camera_cell_is_filled_from_the_rows_source(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = {
        "a": add_recorded_variant(ds, "trex", X, camera="a", row_camera=""),
        "b": add_recorded_variant(ds, "trex", X, camera="b"),
    }

    result = run_feature(ds, ViewsFeature(params={"views": views}))

    assert sorted(result_outputs(ds, result)) == [_key(X)]


def test_a_variant_row_of_unknown_camera_is_refused(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = {
        "a": add_recorded_variant(ds, "trex", X),
        "b": add_recorded_variant(ds, "trex", X, camera="b"),
    }

    feature = ViewsFeature(params={"views": views})
    _ = _assert_refused(ds, feature, "camera is unknown")


def test_a_row_of_another_camera_outside_the_scope_is_not_read(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = _two_cameras(ds, X)
    add_tracks_table(ds, views["a"], track_table(*Y), camera="b")

    result = run_feature(
        ds, ViewsFeature(params={"views": views}), scope=Scope(entries=[X])
    )

    assert sorted(result_outputs(ds, result)) == [_key(X)]
