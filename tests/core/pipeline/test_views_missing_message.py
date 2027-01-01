"""Why a camera of an entry has no table, and a declared clock behind views."""

from __future__ import annotations

from collections.abc import Collection, Generator, Mapping
from pathlib import Path
from typing import Final, Literal

import pandas as pd
import pytest

from mosaic.behavior.feature_library.frame_aggregate import FrameAggregate
from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.helpers import make_entry_key
from mosaic.core.json_object import JSON_OBJECT
from mosaic.core.manifest import DatasetLink
from mosaic.core.params import Params
from mosaic.core.pipeline import _views as views_module
from mosaic.core.pipeline import tracks_index
from mosaic.core.pipeline.graph import PlannedStep, plan_pipeline, run_pipeline
from mosaic.core.pipeline.index import feature_run_root
from mosaic.core.pipeline.run import AllEntriesFailed, run_feature
from mosaic.core.pipeline.tracks_identity import tracks_variant_root
from mosaic.core.pipeline.types import Result
from mosaic.core.scope import Scope
from tests.helpers import (
    ViewsFeature,
    ViewsInputs,
    ViewsPassThrough,
    add_tracks_table,
    camera_variant,
    camera_variants,
    declare_source,
    empty_tracks_table,
    logged_events,
    lose_feature_output,
    make_dataset,
    named_changed,
    rate_views,
    registered_features,
    speed_references,
    track_table,
    view_clip,
    views_recipe,
    views_dir,
)

X: Final = ("g", "x")
Y: Final = ("g", "y")
ONE: Final = ("", "one")
TWO: Final = ("", "two")
STEP: Final = "lined"

Over = Literal["runs", "variants"]
OVER: Final[tuple[Over, ...]] = ("runs", "variants")

NO_TABLE: Final = (
    "has no tracks table here: the tracker found no animal, or the step that "
    "writes its variant has not run for this entry"
)
LOST_TABLE: Final = "has a tracks row whose table file is gone"
NO_ANIMAL: Final = "saw no animal"
NO_OUTPUT: Final = "has no output: it was not computed, or its filters kept no row"
EMPTY_OUTPUT: Final = (
    "has an output without rows: its run or a step before it kept no row"
)
LOST_OUTPUT: Final = (
    "has lost its output: the run's index records the entry and its file is "
    "gone, so compute the entry in that run again"
)


def _said(entry: Entry, cause: str, camera: str = "b") -> str:
    """The message of *entry*, whose *camera* is missing for *cause*."""
    return (
        f"entry {make_entry_key(*entry)!r}: camera {camera!r} {cause}. "
        "If this stays so, leave the entry out of the scope of the step."
    )


class _DroppingParams(Params):
    dropped: str = ""


class _Dropping(ViewsPassThrough):
    """A run over tracks that writes an output without rows for one sequence."""

    name = "views-probe-dropping"
    Params = _DroppingParams

    def __init__(self, dropped: str = "") -> None:
        self.inputs = ViewsInputs(("tracks",))
        self.params = self.Params.from_overrides({"dropped": dropped})

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        assert isinstance(self.params, _DroppingParams)
        dropped = str(df["sequence"].iloc[0]) == self.params.dropped
        return df.iloc[0:0] if dropped else df


class _ClockedViews(ViewsFeature):
    """A views feature that declares ``clocks``."""

    name = "views-probe-clocked"
    consumed_roots: tuple[str, ...] = ("clocks",)


@pytest.fixture(autouse=True)
def views_features() -> Generator[None]:
    with registered_features(ViewsFeature, _ClockedViews, _Dropping):
        yield


def _reference(result: Result) -> dict[str, str]:
    return {"feature": result.feature, "run_id": str(result.run_id)}


def _means(ds: Dataset, speed: Mapping[str, str]) -> dict[str, str]:
    """The reference to ``frame-aggregate`` over the run *speed*."""
    upstream = Result(feature=speed["feature"], run_id=speed["run_id"])
    feature = FrameAggregate(
        inputs=FrameAggregate.Inputs((upstream,)),
        params={"columns": ["speed"], "aggs": ["mean"]},
    )
    return _reference(run_feature(ds, feature))


def _errors(
    ds: Dataset,
    views: Mapping[str, object],
    scope: Scope | None = None,
) -> dict[str, str]:
    """The message of each entry that a run of the views feature loses."""
    feature = ViewsFeature(params={"views": dict(views)})
    try:
        _ = run_feature(ds, feature, scope=scope, execution_id="LOST")
    except AllEntriesFailed:
        pass
    return {
        str(event["key"]): str(
            JSON_OBJECT.validate_json(str(event["error"]))["message"]
        )
        for event in logged_events(ds.base_dir, "LOST", "entry_error")
    }


@pytest.mark.parametrize("linked", [False, True], ids=["own", "linked"])
def test_a_camera_that_saw_no_animal_is_said_to_behind_a_run_over_runs(
    tmp_path: Path, linked: bool
) -> None:
    ds = make_dataset(tmp_path / "ds")
    source = make_dataset(tmp_path / "source") if linked else ds
    variant_b = camera_variant(source, "b", X, Y)
    empty_tracks_table(source, variant_b, X)
    speed_b = speed_references(source, {"b": variant_b})["b"]
    views = {"b": _means(source, speed_b)}
    if linked:
        _ = ds.add_link(DatasetLink(id="source", path=str(source.base_dir)))
    variant_a = camera_variant(ds, "a", X, Y)
    views["a"] = _means(ds, speed_references(ds, {"a": variant_a})["a"])

    assert _errors(ds, views) == {make_entry_key(*X): _said(X, NO_ANIMAL)}


@pytest.mark.parametrize("why", ["not-computed", "filtered-out"])
def test_a_camera_whose_run_holds_no_row_has_no_output(
    tmp_path: Path, why: str
) -> None:
    ds = make_dataset(tmp_path / "ds")
    variants = {"a": camera_variant(ds, "a", X, Y), "b": camera_variant(ds, "b", X)}
    # Frames past those of ``X``, so a filter can keep ``Y`` alone.
    add_tracks_table(
        ds,
        variants["b"],
        track_table(*Y, start_frame=1000),
        camera="b",
        consumed_composition="raw-b",
    )
    views = speed_references(ds, {"a": variants["a"]})
    speed = run_feature(
        ds,
        SpeedAngvel(),
        tracks_run_id=variants["b"],
        scope=Scope(entries=[Y]) if why == "not-computed" else None,
        filter_start_frame=1000 if why == "filtered-out" else None,
    )
    views["b"] = _reference(speed)

    assert _errors(ds, views) == {make_entry_key(*X): _said(X, NO_OUTPUT)}


def test_a_camera_whose_run_wrote_no_rows_has_an_empty_output(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    variants = camera_variants(ds, X, Y)
    views = {
        camera: _reference(
            run_feature(ds, _Dropping(dropped), tracks_run_id=variants[camera])
        )
        for camera, dropped in (("a", ""), ("b", "x"))
    }

    assert _errors(ds, views) == {make_entry_key(*X): _said(X, EMPTY_OUTPUT)}


@pytest.mark.parametrize("linked", [False, True], ids=["own", "linked"])
def test_a_camera_whose_output_file_is_gone_has_lost_its_output(
    tmp_path: Path, linked: bool
) -> None:
    ds = make_dataset(tmp_path / "ds")
    source = make_dataset(tmp_path / "source") if linked else ds
    variant_b = camera_variant(source, "b", X, Y)
    speed_b = speed_references(source, {"b": variant_b})["b"]
    lose_feature_output(source, speed_b, X)
    if linked:
        _ = ds.add_link(DatasetLink(id="source", path=str(source.base_dir)))
    variant_a = camera_variant(ds, "a", X, Y)
    views = speed_references(ds, {"a": variant_a})
    views["b"] = speed_b

    assert _errors(ds, views) == {make_entry_key(*X): _said(X, LOST_OUTPUT)}


def test_an_unlabeled_table_behind_a_run_is_a_tracks_table(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    source = make_dataset(tmp_path / "source")
    # The run reads the unlabeled ``X`` and records the labeled variant of ``Y``
    # alone, whose frames are past those of ``X``.
    add_tracks_table(
        source, "", track_table(*X), camera="b", consumed_composition="raw-b"
    )
    add_tracks_table(
        source,
        "trex.0.1-bbbbbbbbbb",
        track_table(*Y, start_frame=1000),
        camera="b",
        consumed_composition="raw-b",
    )
    speed = run_feature(source, SpeedAngvel(), filter_start_frame=1000)
    _ = ds.add_link(DatasetLink(id="source", path=str(source.base_dir)))
    variant_a = camera_variant(ds, "a", X, Y)
    views = speed_references(ds, {"a": variant_a})
    views["b"] = _reference(speed)

    assert _errors(ds, views) == {make_entry_key(*X): _said(X, NO_OUTPUT)}


def test_an_unreadable_record_behind_a_view_gives_no_output(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    variants = camera_variants(ds, X, Y)
    # Readable, the record would say that ``b`` saw no animal.
    empty_tracks_table(ds, variants["b"], X)
    speeds = speed_references(ds, variants)
    views = {camera: _means(ds, speed) for camera, speed in speeds.items()}
    root = feature_run_root(ds, speeds["b"]["feature"], speeds["b"]["run_id"])
    _ = (root / "params.json").write_text("not json", encoding="utf-8")

    errors = _errors(ds, views, Scope(entries=[X]))

    assert errors == {make_entry_key(*X): _said(X, NO_OUTPUT)}
    view = Result(feature=views["b"]["feature"], run_id=views["b"]["run_id"])
    behind = views_module.variants_behind(ds, view)
    assert behind.unread


@pytest.mark.parametrize("over", OVER)
def test_a_camera_without_a_tracks_row_has_no_tracks_table(
    tmp_path: Path, over: Over
) -> None:
    ds = make_dataset(tmp_path / "ds")
    variants = {"a": camera_variant(ds, "a", X, Y), "b": camera_variant(ds, "b", Y)}
    views = speed_references(ds, variants) if over == "runs" else variants

    assert _errors(ds, views) == {make_entry_key(*X): _said(X, NO_TABLE)}


def test_an_empty_table_of_a_variant_without_rows_saw_no_animal(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    variants = camera_variants(ds, X)
    empty_tracks_table(ds, variants["b"], X)

    assert _errors(ds, variants) == {make_entry_key(*X): _said(X, NO_ANIMAL)}


def test_each_missing_camera_is_named_with_its_reason(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    variants = {
        "a": camera_variant(ds, "a", X, Y),
        "b": camera_variant(ds, "b", Y),
        "c": camera_variant(ds, "c", X, Y),
    }
    empty_tracks_table(ds, variants["c"], X)

    errors = _errors(ds, speed_references(ds, variants))

    both = f"camera 'b' {NO_TABLE}; camera 'c' {NO_ANIMAL}"
    assert errors == {
        make_entry_key(*X): (
            f"entry {make_entry_key(*X)!r}: {both}. "
            "If this stays so, leave the entry out of the scope of the step."
        )
    }


def test_a_camera_whose_table_file_is_gone_is_named_beside_another_cause(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    variants = {
        "a": camera_variant(ds, "a", X, Y),
        "b": camera_variant(ds, "b", Y),
        "c": camera_variant(ds, "c", X, Y),
    }
    root = tracks_variant_root(ds.get_root("tracks"), variants["c"])
    (root / f"{make_entry_key(*X)}.parquet").unlink()

    errors = _errors(ds, variants)

    both = f"camera 'b' {NO_TABLE}; camera 'c' {LOST_TABLE}"
    assert errors == {
        make_entry_key(*X): (
            f"entry {make_entry_key(*X)!r}: {both}. "
            "If this stays so, leave the entry out of the scope of the step."
        )
    }


@pytest.mark.parametrize("over", OVER)
def test_an_entry_with_every_camera_reads_no_tracks_row_for_a_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, over: Over
) -> None:
    ds = make_dataset(tmp_path / "ds")
    variants = camera_variants(ds, X, Y)
    views = speed_references(ds, variants) if over == "runs" else variants
    read = views_module.views_of(ViewsFeature(params={"views": dict(views)}))
    assert read is not None

    def refuse(ds: Dataset) -> pd.DataFrame:
        raise AssertionError("a message read the tracks rows")

    monkeypatch.setattr(tracks_index, "tracks_rows", refuse)
    entries = {make_entry_key(*entry): (entry, ()) for entry in (X, Y)}

    assert views_module.missing_view_causes(ds, read, entries, {}) == {}


def _clocked_cameras(tmp_path: Path) -> tuple[Dataset, dict[str, str]]:
    """Two cameras over ``ONE``, which has clocks, and ``TWO``, which has none."""
    ds = rate_views(
        tmp_path,
        *(view_clip(camera, sequence="one") for camera in ("a", "b")),
        offsets={"a": 0.0, "b": 0.25},
    )
    ds.set_root("features", "features")
    variants = camera_variants(ds, ONE, TWO)
    _build_clocks(ds)
    return ds, variants


def _build_clocks(ds: Dataset) -> None:
    report = ds.build_clocks()
    assert not report.failed, report.failed


def _planned(ds: Dataset, views: Mapping[str, str | dict[str, str]]) -> PlannedStep:
    recipe = views_recipe(views, feature=_ClockedViews.name)
    return plan_pipeline(ds, recipe, refuse=False).step(STEP)


def _computed(ds: Dataset, step: PlannedStep) -> dict[str, int]:
    """When each output of the run of *step* was written."""
    assert step.run_id is not None
    root = feature_run_root(ds, step.storage_name, step.run_id)
    return {path.stem: path.stat().st_mtime_ns for path in root.glob("*.parquet")}


def _rewritten(before: Mapping[str, int], after: Mapping[str, int]) -> Collection[str]:
    return {key for key, written in after.items() if written != before.get(key)}


@pytest.mark.parametrize("over", OVER)
def test_a_clock_edited_behind_views_recomputes_its_entry(
    tmp_path: Path, over: Over
) -> None:
    ds, variants = _clocked_cameras(tmp_path)
    views: Mapping[str, str | dict[str, str]] = (
        speed_references(ds, variants) if over == "runs" else variants
    )
    recipe = views_recipe(views, feature=_ClockedViews.name)
    _ = run_pipeline(ds, recipe)
    first = _planned(ds, views)
    written = _computed(ds, first)
    assert named_changed(ds, first) == [(), (), ()]

    declare_source(
        ds,
        views_dir(ds),
        clock={"kind": "rate_offset", "offset_s": {"a": 0.0, "b": 0.75}},
    )
    _build_clocks(ds)

    assert named_changed(ds, _planned(ds, views)) == [(ONE,), (ONE,), (ONE,)]
    _ = run_pipeline(ds, recipe)
    again = _planned(ds, views)
    assert again.run_id == first.run_id
    assert named_changed(ds, again) == [(), (), ()]
    assert _rewritten(written, _computed(ds, again)) == {make_entry_key(*ONE)}
