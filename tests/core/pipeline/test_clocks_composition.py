"""The ``clocks`` composition: each entry's clock digest, read where a run declared it.

The datasets are those of the clock tests: stores written by hand and stub videos,
so no test decodes a frame or needs ffmpeg.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import NoReturn

import pandas as pd
import pytest

from mosaic.core import dataset as dataset_module
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.params import Params
from mosaic.core.pipeline import clock_index
from mosaic.core.pipeline._utils import hash_params
from mosaic.core.pipeline.clock_index import (
    ClockRow,
    clock_index_path,
    clocks_compositions,
    read_clock_rows,
    read_entry_clocks,
)
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.graph import Recipe, plan_pipeline, run_pipeline
from mosaic.core.pipeline.index import DriftReads, feature_index_path
from mosaic.core.pipeline.inventory import FeatureRunRef, InventoryCache, inventory
from mosaic.core.pipeline.provenance import reached_by
from mosaic.core.pipeline.run import resolve_feature_identity, run_feature
from mosaic.core.pipeline.sequence_index import read_entry_compositions
from mosaic.core.pipeline.types import (
    DependencyLookup,
    Inputs,
    InputStream,
    Result,
    TrackInput,
)
from mosaic.core.pipeline.verified_view import display_reads
from mosaic.core.pipeline.verify import verify_plan
from mosaic.core.scope import Scope
from tests.helpers import (
    PlainFeature,
    add_track_sequences,
    add_tracks_variant,
    add_videos,
    clock_dataset,
    continuous_views,
    declare_source,
    drifted,
    edit_originals,
    frame_times,
    join_stores_as_rec,
    originals_index_path,
    originals_rows,
    rate_views,
    refused_reads,
    registered_features,
    result_run_root,
    store_pair,
    stores_dir,
    track_index,
    transcode_view,
    view_clip,
    views_dir,
    write_clocked_store,
    write_store_chunk,
)

REC: Entry = ("", "rec")
ONE: Entry = ("", "one")
TWO: Entry = ("", "two")
BARE: Entry = ("", "bare")

VARIANT = "convert-trex.0.2-1111111111"

OFFSETS: Mapping[str, float] = {"a": 0.0, "b": 0.25, "c": 0.0, "d": 0.25}
"""The offsets of the cameras of :func:`_study`, ``a`` and ``b`` being ``ONE``'s."""


def _built(ds: Dataset, *entries: Entry) -> Dataset:
    report = ds.build_clocks(entries or None)
    assert not report.failed, report.failed
    return ds


def _digest(ds: Dataset, entry: Entry = REC) -> str | None:
    return clocks_compositions(ds, [entry]).get(entry)


def _declare_offsets(ds: Dataset, **offsets: float) -> None:
    """Declare the rate clocks of :func:`_study` with *offsets* in place of its own."""
    declare_source(
        ds,
        views_dir(ds),
        clock={"kind": "rate_offset", "offset_s": {**OFFSETS, **offsets}},
    )


@pytest.fixture
def study(tmp_path: Path) -> Dataset:
    """Three entries with tracks: ``ONE`` and ``TWO`` with clocks, ``BARE`` without."""
    ds = rate_views(
        tmp_path,
        *(
            view_clip(camera, sequence=sequence)
            for sequence, cameras in (("one", "ab"), ("two", "cd"))
            for camera in cameras
        ),
        offsets=OFFSETS,
    )
    add_videos(ds, view_clip("e", sequence="bare", folder="other"))
    ds.set_root("features", "features")
    add_track_sequences(ds, "one", "two", "bare")
    return _built(ds)


def _move_one(ds: Dataset) -> str:
    """Declare another offset for a camera of ``ONE``, build, and return its digest."""
    before = clocks_compositions(ds, [ONE, TWO])
    _declare_offsets(ds, b=0.75)
    after = clocks_compositions(_built(ds), [ONE, TWO])
    assert after[ONE] != before[ONE]
    assert after[TWO] == before[TWO]
    return after[ONE]


# --- The digest ---


def test_a_digest_is_that_of_the_rows_and_of_the_clocks_read(tmp_path: Path) -> None:
    ds = _built(store_pair(tmp_path))
    rows = sorted(read_clock_rows(ds), key=lambda row: row.camera)

    expected = hash_params(
        [
            [row.camera, row.kind, row.clock_id, None, None, None, 10, 0, None]
            + [row.digest]
            for row in rows
        ]
    )

    assert _digest(ds) == expected
    assert read_entry_clocks(ds, [REC])[REC].digest == expected


def test_a_rate_clock_s_closed_form_is_in_its_digest(study: Dataset) -> None:
    id_of = {row.camera: row.clock_id for row in read_clock_rows(study)}

    expected = hash_params(
        [
            ["a", "rate_offset", id_of["a"], 0.0, 10.0, None, 20, 0, 0.0, ""],
            ["b", "rate_offset", id_of["b"], 0.25, 10.0, None, 20, 0, 0.25, ""],
        ]
    )

    assert _digest(study, ONE) == expected
    assert read_entry_clocks(study, [ONE])[ONE].digest == expected


def test_an_entry_without_a_clock_has_no_digest(study: Dataset) -> None:
    assert set(clocks_compositions(study, [ONE, TWO, BARE])) == {ONE, TWO}


def test_a_dataset_without_the_root_or_its_index_has_none(tmp_path: Path) -> None:
    ds = store_pair(tmp_path)
    shutil.rmtree(ds.get_root("clocks"))
    before = {path for path in ds.base_dir.rglob("*")}

    assert clocks_compositions(ds, [REC]) == {}

    assert {path for path in ds.base_dir.rglob("*")} == before


def _edit_cell(ds: Dataset, column: str, value: str) -> None:
    path = clock_index_path(ds)
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows.loc[rows["camera"] == "a", column] = value
    rows.to_csv(path, index=False)


def _edit_source(ds: Dataset, key: str, value: object) -> None:
    path = clock_index_path(ds)
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    named = rows["camera"] == "a"
    source = json.loads(rows.loc[named, "source"].iloc[0])
    source[key] = value
    rows.loc[named, "source"] = json.dumps(source)
    rows.to_csv(path, index=False)


@pytest.mark.parametrize(
    "column, value",
    [
        ("camera", "z"),
        ("kind", "affine"),
        ("clock_id", "other"),
        ("offset_s", "0.5"),
        ("offset_s", ""),
        ("rate_hz", "12.0"),
        ("rate_hz", ""),
        ("frame_number_offset", "3"),
        ("frame_number_offset", "0"),
        ("n_frames", "19"),
        ("digest", "0123456789"),
    ],
)
def test_a_cell_that_a_result_depends_on_moves_the_digest(
    study: Dataset, column: str, value: str
) -> None:
    before = clocks_compositions(study, [ONE, TWO])

    _edit_cell(study, column, value)

    after = clocks_compositions(study, [ONE, TWO])
    assert after[ONE] != before[ONE]
    assert after[TWO] == before[TWO]


@pytest.mark.parametrize("key", ["first_frame", "session_start"])
def test_the_start_of_a_clock_moves_the_digest(study: Dataset, key: str) -> None:
    before = _digest(study, ONE)

    _edit_source(study, key, 7)

    assert _digest(study, ONE) != before


@pytest.mark.parametrize(
    "column, value",
    [
        ("offset_s", "0.00"),
        ("provenance", "estimated"),
        ("period_s", "0.5"),
        ("n_gaps", "2"),
        ("max_gap_s", "3.0"),
        ("residual_s", "0.1"),
        ("abs_path", "clocks/elsewhere.parquet"),
        ("anchors", "clocks/anchors.parquet"),
        ("builder_version", "0"),
    ],
)
def test_a_cell_that_no_result_depends_on_leaves_the_digest(
    study: Dataset, column: str, value: str
) -> None:
    before = _digest(study, ONE)

    _edit_cell(study, column, value)

    assert _digest(study, ONE) == before


@pytest.mark.parametrize("key", ["media", "companion", "scan_source", "declaration"])
def test_what_a_clock_was_built_from_leaves_the_digest(
    study: Dataset, key: str
) -> None:
    before = _digest(study, ONE)

    _edit_source(study, key, None)

    assert _digest(study, ONE) == before


def test_a_row_of_a_stream_leaves_the_digest(study: Dataset) -> None:
    before = _digest(study, ONE)
    path = clock_index_path(study)
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    stream = rows[rows["camera"] == "a"].assign(stream="audio", offset_s="9.0")
    pd.concat([rows, stream], ignore_index=True).to_csv(path, index=False)

    assert _digest(study, ONE) == before


def test_the_order_of_the_rows_leaves_the_digest(study: Dataset) -> None:
    before = clocks_compositions(study, [ONE, TWO])
    path = clock_index_path(study)
    pd.read_csv(path, dtype=str, keep_default_na=False).iloc[::-1].to_csv(
        path, index=False
    )

    assert clocks_compositions(study, [ONE, TWO]) == before


# --- Builds ---


def test_a_rebuild_without_a_change_leaves_the_digest(tmp_path: Path) -> None:
    ds = _built(store_pair(tmp_path))
    before = _digest(ds)

    assert before is not None
    assert _digest(_built(ds)) == before


def _another_rate(ds: Dataset) -> None:
    edit_originals(ds, "a", fps="12.0")


def _another_offset(ds: Dataset) -> None:
    declare_source(
        ds,
        views_dir(ds),
        clock={"kind": "rate_offset", "offset_s": {"a": 0.5, "b": 0.0}},
    )


@pytest.mark.parametrize("change", [_another_rate, _another_offset])
def test_another_closed_form_moves_the_digest(
    tmp_path: Path, change: Callable[[Dataset], None]
) -> None:
    ds = _built(rate_views(tmp_path, view_clip("a"), view_clip("b")))
    before = _digest(ds)

    change(ds)

    assert _digest(_built(ds)) not in (before, None)


@pytest.mark.parametrize(
    "first, second",
    [
        (
            {"kind": "frame_number_offset", "frame_number_offset": {"A": 0, "B": 0}},
            {"kind": "frame_number_offset", "frame_number_offset": {"A": 0, "B": 1}},
        ),
        ({"kind": "frame_number"}, {"kind": "frame_number", "clock_id": "rig"}),
        ({"kind": "frame_number"}, {"kind": "timestamps"}),
    ],
    ids=["counter-offset", "clock-id", "kind"],
)
def test_another_declaration_of_stores_moves_the_digest(
    tmp_path: Path, first: Mapping[str, object], second: Mapping[str, object]
) -> None:
    ds = store_pair(tmp_path)
    declare_source(ds, stores_dir(tmp_path), clock=first)
    before = _digest(_built(ds))

    declare_source(ds, stores_dir(tmp_path), clock=second)

    assert _digest(_built(ds)) not in (before, None)


def test_other_times_of_a_store_move_the_digest(tmp_path: Path) -> None:
    ds = store_pair(tmp_path, sync=None)
    join_stores_as_rec(ds)
    before = _digest(_built(ds, REC))
    store = stores_dir(tmp_path) / "rec.B"

    write_store_chunk(store, 1, frame_times(5, start=0.51), list(range(5, 10)))

    assert _digest(_built(ds, REC)) not in (before, None)


def test_another_file_of_equal_frames_leaves_the_digest(tmp_path: Path) -> None:
    ds = _built(rate_views(tmp_path, view_clip("a"), view_clip("b")))
    before = _digest(ds)

    edit_originals(ds, "a", video_uuid="another")

    assert before is not None
    assert _digest(_built(ds)) == before


def test_new_file_times_of_a_store_leave_the_digest(tmp_path: Path) -> None:
    ds = _built(store_pair(tmp_path))
    before = _digest(ds)

    edit_originals(ds, "A", mtime_iso="2020-01-01T00:00:00Z")

    assert before is not None
    assert _digest(_built(ds)) == before


def test_a_chunk_that_a_store_gained_moves_the_digest(tmp_path: Path) -> None:
    ds = _built(store_pair(tmp_path))
    before = _digest(ds)
    store = stores_dir(tmp_path) / "rec.A"
    write_store_chunk(store, 2, frame_times(5, start=1.0), list(range(10, 15)))
    ds.index_media([stores_dir(tmp_path)])

    assert _digest(_built(ds)) not in (before, None)


def test_a_derivative_that_keeps_the_frames_leaves_the_digest(tmp_path: Path) -> None:
    clip = view_clip("a", codec="mjpeg")
    ds = _built(rate_views(tmp_path, clip, view_clip("b", codec="mjpeg")))
    before = _digest(ds)

    _ = transcode_view(ds, clip)

    assert before is not None
    assert _digest(ds) == before
    assert _digest(_built(ds)) == before


def test_a_renamed_camera_moves_the_digest_after_its_build(tmp_path: Path) -> None:
    ds = clock_dataset(tmp_path)
    for serial, recording in (("", "solo"), ("B", "rec")):
        _ = write_clocked_store(
            stores_dir(tmp_path), serial, frame_times(10), recording=recording
        )
    ds.index_media([stores_dir(tmp_path)])
    join_stores_as_rec(ds)
    before = _digest(_built(ds, REC))
    edit_originals(ds, "", camera="A")
    assert _digest(ds) == before

    assert _digest(_built(ds, REC)) not in (before, None)


def test_a_video_moves_the_digest_with_its_first_clock(tmp_path: Path) -> None:
    ds = _built(store_pair(tmp_path))
    before = _digest(ds)
    add_videos(ds, view_clip("v"))
    assert _digest(_built(ds)) == before

    declare_source(
        ds, views_dir(ds), clock={"kind": "rate_offset", "offset_s": {"v": 0.0}}
    )

    assert _digest(_built(ds)) not in (before, None)


def test_a_longer_earlier_member_moves_the_digest_after_it(tmp_path: Path) -> None:
    ds = _built(continuous_views(tmp_path))
    second: Entry = ("run", "b")
    before = _digest(ds, second)
    rows = originals_rows(ds)
    rows.loc[rows["sequence"] == "a", "frame_count"] = "21"
    rows.to_csv(originals_index_path(ds), index=False)

    assert _digest(_built(ds), second) not in (before, None)


# --- Runs ---


class _Reader(PlainFeature):
    """A per-entry stand-in that declares no root and records what it computed."""

    name = "clock-free"
    accepts_overlap = False
    emits: EmitsLevel = "as-input"

    def __init__(self) -> None:
        super().__init__()
        self.applied: list[str] = []

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        if not df.empty:
            self.applied.append(str(df["sequence"].iloc[0]))
        return df


class _ClockReader(_Reader):
    """A :class:`_Reader` that declares ``clocks``."""

    name = "clock-reader"
    consumed_roots: tuple[str, ...] = ("clocks",)


class _ScopedClockReader(_ClockReader):
    """A :class:`_ClockReader` that is fitted over the scope its run id holds."""

    name = "clock-scoped"
    scope_dependent = True

    def __init__(self) -> None:
        super().__init__()
        self.fits_made = 0

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        return (run_root / "state.txt").exists()

    def fit(self, inputs: InputStream) -> None:
        self.fits_made += 1

    def save_state(self, run_root: Path) -> None:
        run_root.mkdir(parents=True, exist_ok=True)
        _ = (run_root / "state.txt").write_text("fitted")


def _run(ds: Dataset) -> tuple[Result, list[str]]:
    reader = _ClockReader()
    result = run_feature(ds, reader)
    return result, sorted(reader.applied)


def _index(ds: Dataset, result: Result) -> pd.DataFrame:
    path = feature_index_path(ds, result.feature)
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def test_a_run_records_the_root_and_the_digest_and_is_served(study: Dataset) -> None:
    first, computed = _run(study)
    served, again = _run(study)

    rows = _index(study, first)
    digests = clocks_compositions(study, [ONE, TWO])
    assert computed == ["bare", "one", "two"]
    assert again == []
    assert served.run_id == first.run_id
    assert set(rows["consumed_roots"]) == {"clocks"}
    assert dict(zip(rows["sequence"], rows["consumed_composition"], strict=True)) == {
        "one": digests[ONE],
        "two": digests[TWO],
        "bare": "",
    }


def test_serving_an_entry_without_a_clock_prints_no_warning(
    study: Dataset, capsys: pytest.CaptureFixture[str]
) -> None:
    _ = _run(study)
    _ = capsys.readouterr()

    _ = _run(study)

    assert "unnoticed" not in capsys.readouterr().err


def test_another_offset_recomputes_its_entry_alone(study: Dataset) -> None:
    result, _ = _run(study)
    assert result.run_id is not None
    ref = FeatureRunRef(name=result.feature, run_id=result.run_id)
    current = inventory(study, kinds=["feature"]).record(ref)
    assert current is not None and current.status == "complete"
    assert drifted(study, result) == ()

    _ = _move_one(study)

    record = inventory(study, kinds=["feature"]).record(ref)
    assert drifted(study, result) == (ONE,)
    assert record is not None
    assert (record.status, record.drift) == ("complete-but-drifted", (ONE,))
    edited, computed = _run(study)
    assert (edited.run_id, computed) == (result.run_id, ["one"])
    assert drifted(study, result) == ()


def test_an_inventory_over_a_refused_clocks_index_is_read_again(
    study: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _ = _run(study)
    assert result.run_id is not None
    ref = FeatureRunRef(name=result.feature, run_id=result.run_id)
    _declare_offsets(study, b=0.75)
    _ = _built(study)
    index = clock_index_path(study)
    track_index(study.base_dir, index)
    held = InventoryCache(study)

    with display_reads():
        with refused_reads(monkeypatch, index):
            _ = held.get()
        _ = held.revalidate()
        record = held.get().record(ref)

    assert record is not None
    assert record.drift == (ONE,)


def test_an_entry_that_gains_a_clock_recomputes_once(study: Dataset) -> None:
    result, _ = _run(study)
    folder = study.get_root("media_raw") / "other"
    declare_source(study, folder, clock={"kind": "rate_offset", "offset_s": {"e": 0.0}})
    _ = _built(study, BARE)
    assert drifted(study, result) == (BARE,)

    _, gained = _run(study)
    _, again = _run(study)

    assert (gained, again) == (["bare"], [])


def test_a_scope_dependent_run_keeps_its_id_and_is_fitted_again(
    study: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    scope = Scope(entries=[ONE, TWO])
    before = _ScopedClockReader()
    first = run_feature(study, before, scope=scope)
    served = _ScopedClockReader()
    _ = run_feature(study, served, scope=scope)
    assert (before.fits_made, served.fits_made) == (1, 0)

    _ = _move_one(study)

    assert drifted(study, first) == (ONE, TWO)
    after = _ScopedClockReader()
    second = run_feature(study, after, scope=scope)
    assert second.run_id == first.run_id
    assert after.fits_made == 1
    assert sorted(after.applied) == ["one", "two"]
    monkeypatch.setattr(clock_index, "read_clock_rows", _refuse)
    clock_index_path(study).touch()
    predicted, _ = resolve_feature_identity(study, _ScopedClockReader(), scope=scope)
    assert predicted == first.run_id


# --- Plans ---


class _ClockFit:
    """Fits the mean of ``X`` over tracks and centers them, and declares ``clocks``."""

    name = "test-clock-fit"
    version = "0.1"
    category = "per-frame"
    emits: EmitsLevel = "individual"
    parallelizable = True
    scope_dependent = True
    accepts_overlap = False
    fits = True
    consumed_roots: tuple[str, ...] = ("clocks",)

    class Inputs(Inputs[TrackInput]):
        pass

    class Params(Params):
        pass

    def __init__(
        self,
        inputs: _ClockFit.Inputs | None = None,
        params: dict[str, object] | None = None,
    ) -> None:
        self.inputs = inputs or self.Inputs(("tracks",))
        self.params = self.Params.from_overrides(params)
        self._mean = 0.0

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        stored = run_root / "state.json"
        if not stored.exists():
            return False
        self._mean = float(json.loads(stored.read_text())["mean"])
        return True

    def fit(self, inputs: InputStream) -> None:
        values = [float(value) for _key, df in inputs() for value in df["X"].tolist()]
        self._mean = sum(values) / len(values)

    def save_state(self, run_root: Path) -> None:
        _ = (run_root / "state.json").write_text(json.dumps({"mean": self._mean}))

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {"frame": df["frame"], "id": df["id"], "centered": df["X"] - self._mean}
        )


@pytest.fixture
def clock_fit() -> Iterator[None]:
    """Register the fitting stand-in for one test."""
    with registered_features(_ClockFit):
        yield


@pytest.mark.usefixtures("clock_fit")
def test_a_plan_and_its_verification_name_the_moved_entry(study: Dataset) -> None:
    shutil.rmtree(study.get_root("tracks"))
    add_tracks_variant(study, VARIANT, "one", "two", std_format="mosaic_v1")
    recipe = Recipe.model_validate(
        {
            "schema_version": 1,
            "name": "clocked",
            "steps": [
                {
                    "id": "fit",
                    "type": "feature",
                    "feature": _ClockFit.name,
                    "inputs": ["tracks"],
                }
            ],
        }
    )
    ran = run_pipeline(study, recipe)
    current = verify_plan(study, plan_pipeline(study, recipe))
    assert current.ok, current.steps

    _ = _move_one(study)

    plan = plan_pipeline(study, recipe)
    step = plan.step("fit")
    assert step.run_id == ran.outcomes[0].run_id
    assert step.refit is not None
    assert (step.refit.moved, step.refit.sample) == (1, ("one",))
    report = verify_plan(study, plan)
    assert [verdict.status for verdict in report.steps] == ["skipped"]
    assert "inputs that have changed" in report.steps[0].reason
    assert (report.unfinished, report.ok) == (1, False)


# --- Provenance ---


def test_provenance_names_the_run_and_the_current_digest(study: Dataset) -> None:
    result, _ = _run(study)
    recorded = _digest(study, ONE)
    before = reached_by(study, [ONE], "clocks")
    assert list(before["run_id"]) == [result.run_id]
    assert list(before["verdict"]) == ["current"]

    digest = _move_one(study)

    reached = reached_by(study, [ONE], "clocks")
    assert list(reached["run_id"]) == [result.run_id]
    assert list(reached["recorded"]) == [recorded]
    assert list(reached["current"]) == [digest]
    assert list(reached["verdict"]) == ["drifted"]


# --- What is read ---


def _refuse(*_args: object, **_kwargs: object) -> NoReturn:
    raise AssertionError("the clocks were read")


def test_a_feature_without_clocks_never_opens_their_index(
    study: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("read_clock_rows", "cached_clock_rows"):
        monkeypatch.setattr(clock_index, name, _refuse)

    result = run_feature(study, _Reader())

    assert result.failed_entries == ()
    assert set(_index(study, result)["consumed_composition"]) == {""}
    params = json.loads((result_run_root(study, result) / "params.json").read_text())
    assert "clocks" not in json.dumps(params["_scope"]["compositions"])
    assert drifted(study, result) == ()
    assert reached_by(study, [ONE], "media_raw").empty
    assert "clocks" not in read_entry_compositions(study, [ONE]).get(ONE, {})


def _count_reads(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    reads: list[int] = []
    original = clock_index.read_clock_rows

    def counting(ds: Dataset) -> list[ClockRow]:
        reads.append(1)
        return original(ds)

    monkeypatch.setattr(clock_index, "read_clock_rows", counting)
    return reads


def test_an_inventory_over_many_entries_reads_the_index_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = [f"seq_{index:02d}" for index in range(12)]
    entries: list[Entry] = [("", name) for name in names]
    ds = _built(
        rate_views(tmp_path, *(view_clip("a", sequence=name) for name in names)),
        *entries,
    )
    assert set(clocks_compositions(ds, entries)) == set(entries)
    ds.set_root("features", "features")
    add_track_sequences(ds, *names)
    _ = _run(ds)
    _ = run_feature(ds, _ScopedClockReader())
    clock_index_path(ds).touch()
    reads = _count_reads(monkeypatch)

    found = inventory(ds, kinds=["feature"])

    assert [record.drift for record in found.records] == [(), ()]
    assert len(reads) == 1
    assert len(reached_by(ds, entries, "clocks")) == 24
    assert len(reads) == 1


def test_one_scan_keeps_the_digests_that_it_read(study: Dataset) -> None:
    reads = DriftReads(study)
    first = dict(reads.clock_digests())

    _ = _move_one(study)

    assert reads.clock_digests() == first
    assert DriftReads(study).clock_digests() != first


def test_a_digest_opens_no_payload_and_no_media_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _built(store_pair(tmp_path))
    before = _digest(_built(ds))
    for row in read_clock_rows(ds):
        ds.resolve_path(row.abs_path).unlink()
    monkeypatch.setattr(dataset_module, "load_media_index_frame", _refuse)
    clock_index_path(ds).touch()

    assert before is not None
    assert _digest(ds) == before


def test_a_damaged_index_gives_no_digest_and_says_so_once(
    study: Dataset, capsys: pytest.CaptureFixture[str]
) -> None:
    result, _ = _run(study)
    _edit_cell(study, "n_frames", "many")
    _ = capsys.readouterr()

    assert drifted(study, result) == (ONE, TWO)
    assert clocks_compositions(study, [ONE, TWO]) == {}

    error = capsys.readouterr().err
    assert error.count("'many'") == 1
    with pytest.raises(ValueError, match="n_frames holds 'many'"):
        _ = read_entry_clocks(study, [ONE])


def test_an_index_that_cannot_be_read_is_not_an_index_without_clocks(
    study: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    digest = _digest(study, ONE)
    path = clock_index_path(study)
    path.touch()

    def unreadable(_ds: Dataset) -> list[ClockRow]:
        raise OSError("Stale file handle")

    with monkeypatch.context() as patched:
        patched.setattr(clock_index, "read_clock_rows", unreadable)
        with pytest.raises(OSError, match="Stale file handle"):
            _ = _run(study)

    assert digest is not None
    assert _digest(study, ONE) == digest
