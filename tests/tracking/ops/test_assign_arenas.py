"""``assign-arenas``: each row's arena from its body center, and ids kept per arena."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mosaic.core.arenas import ArenaLayout, Rect
from mosaic.core.regions import CircleShape, Roi
from mosaic.core.dataset import Dataset
from mosaic.core.helpers import make_entry_key
from mosaic.core.pipeline.arena_index import ArenaIndexError, arena_index_path
from mosaic.core.pipeline.arena_assignment import (
    ArenaCapacityError,
    assign_arenas,
)
from mosaic.core.pipeline.file_digest import file_digest
from mosaic.core.pipeline.graph import (
    IdentityUnresolved,
    Recipe,
    execute_step,
    plan_pipeline,
    submit_request,
)
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.run_log import read_runs, run_log_dir
from mosaic.core.pipeline.tracks_identity import tracks_variant_root
from mosaic.core.pipeline.tracks_index import (
    read_tracks_index,
    tracks_compositions,
    write_tracks_row,
)
from mosaic.core.pipeline.writers import write_parquet_atomic
from mosaic.core.scope import Scope
from mosaic.tracking.ops.assign_arenas import AssignArenasOp, AssignArenasParams
from tests.helpers import (
    record_variant_camera,
    MediaClip,
    drop_table_terms,
    logged_events,
    make_dataset,
    registered_track_schema,
    replace_before_first_read,
    run_killed_after_rowing,
    write_media_index,
)

XS = (0, 506, 1012)
YS = (0, 170, 346, 524, 702, 878, 1068)
STRIP = 95, 105
SOURCE = "convert-trex_npz.0.2-aaaaaaaaaa"
NAMED: dict[str, object] = {"source_tracks_run_id": SOURCE}


def _strip(row: int) -> Rect:
    """The mirrored strip of the left tank in grid row *row*, from 0."""
    return Rect(x0=STRIP[0], y0=YS[row], x1=STRIP[1], y1=YS[row + 1])


def princeton_layout() -> ArenaLayout:
    """The twelve tanks of a Princeton camera, the left ones without their strip.

    The frame is wider and taller than the grid, so a row can lie in no tank.
    """
    return ArenaLayout.grid(
        xs=XS,
        ys=YS,
        width=1024,
        height=1080,
        exclude={f"A{row + 1}": [_strip(row)] for row in range(6)},
    )


def _centers() -> list[tuple[float, float]]:
    """A point inside each tank, clear of the strip, in ordinal order."""
    return [
        (x0 + 300.0, (y0 + y1) / 2)
        for x0 in XS[:-1]
        for y0, y1 in zip(YS[:-1], YS[1:], strict=True)
    ]


def princeton_table(
    sequence: str, *, frames: range, id_of: dict[int, int], group: str = "rec"
) -> pd.DataFrame:
    """One fish per tank in every frame, its tracker id ``id_of[ordinal]``."""
    rows = [
        {
            "frame": frame,
            "time": frame / 20.0,
            "id": id_of[ordinal],
            "group": group,
            "sequence": sequence,
            "X": x,
            "Y": y,
            "confidence": 0.9,
        }
        for frame in frames
        for ordinal, (x, y) in enumerate(_centers())
    ]
    return pd.DataFrame(rows)


def _ids(offset: int) -> dict[int, int]:
    return {ordinal: offset + 11 - ordinal for ordinal in range(12)}


class TestAssignArenas:
    def test_each_fish_is_named_by_its_tank_and_its_tank_s_ordinal(self) -> None:
        table = princeton_table("s1", frames=range(3), id_of=_ids(40))

        assigned, report = assign_arenas(table, princeton_layout())

        first = assigned[assigned["frame"] == 0]
        assert first["arena"].tolist() == list(princeton_layout().names)
        assert first["id"].tolist() == list(range(12))
        assert report.rows == 36
        assert set(report.kept.values()) == {3}
        assert sum(report.dropped.values()) == 0
        assert assigned["frame"].tolist() == table["frame"].tolist()

    def test_the_mirrored_strip_is_dropped_and_counted(self) -> None:
        table = princeton_table("s1", frames=range(2), id_of=_ids(0))
        reflection = table.iloc[[0]].assign(X=100.0, Y=85.0, id=99)

        assigned, report = assign_arenas(
            pd.concat([table, reflection], ignore_index=True), princeton_layout()
        )

        assert len(assigned) == len(table)
        assert report.dropped["excluded"] == 1
        assert report.kept["A1"] == 2

    def test_a_row_in_no_tank_or_without_a_center_is_dropped_and_counted(
        self,
    ) -> None:
        table = princeton_table("s1", frames=range(1), id_of=_ids(0))
        strays = pd.concat(
            [
                table.iloc[[0]].assign(X=1018.0, id=70),
                table.iloc[[1]].assign(Y=1074.0, id=71),
                table.iloc[[2]].assign(X=np.nan, id=72),
            ],
            ignore_index=True,
        )

        assigned, report = assign_arenas(
            pd.concat([table, strays], ignore_index=True), princeton_layout()
        )

        assert len(assigned) == 12
        assert report.dropped == {
            "no_position": 1,
            "outside": 2,
            "excluded": 0,
            "over_capacity": 0,
        }

    def test_above_capacity_the_most_confident_row_stays(self) -> None:
        table = princeton_table("s1", frames=range(1), id_of=_ids(0))
        x, y = _centers()[3]
        rival = table.iloc[[3]].assign(X=x + 5, Y=y, id=50, confidence=0.95)
        weak = table.iloc[[3]].assign(X=x - 5, Y=y, id=51, confidence=np.nan)

        assigned, report = assign_arenas(
            pd.concat([table, weak, rival], ignore_index=True), princeton_layout()
        )

        kept = assigned[assigned["arena"] == "A4"]
        assert kept["X"].tolist() == [x + 5]
        assert kept["id"].tolist() == [3]
        assert report.dropped["over_capacity"] == 2

    def test_above_capacity_without_confidence_is_refused(self) -> None:
        table = princeton_table("s1", frames=range(1), id_of=_ids(0))
        table = pd.concat([table, table.iloc[[0]].assign(id=50)], ignore_index=True)

        with pytest.raises(ArenaCapacityError, match="'A1'.*frame 0"):
            _ = assign_arenas(table.drop(columns="confidence"), princeton_layout())

    def test_ids_of_a_shared_arena_number_its_individuals(self) -> None:
        layout = ArenaLayout.grid(xs=(0, 50, 100), ys=(0, 100), capacity=None)
        table = pd.DataFrame(
            {
                "frame": [0, 0, 0, 1, 1],
                "id": [7, 3, 9, 3, 7],
                "X": [10.0, 20.0, 70.0, 20.0, 60.0],
                "Y": [50.0] * 5,
            }
        )

        assigned, _ = assign_arenas(table, layout)

        assert assigned["arena"].tolist() == ["A1", "A1", "B1", "A1", "B1"]
        assert assigned["id"].tolist() == [1, 0, 3, 0, 2]

    def test_a_table_without_a_center_is_refused(self) -> None:
        with pytest.raises(ValueError, match="'X'"):
            _ = assign_arenas(
                pd.DataFrame({"frame": [0], "id": [0], "Y": [1.0]}), princeton_layout()
            )


def _seed(
    ds: Dataset,
    table: pd.DataFrame,
    first_frame: int | None,
    *,
    carries_tracklets: bool | None = None,
    std_format: str = "mosaic_v1",
    camera: str = "",
) -> None:
    """Write *table*, one entry, into the source variant, recorded as *std_format*."""
    group = str(table["group"].iloc[0])
    sequence = str(table["sequence"].iloc[0])
    out = (
        tracks_variant_root(ds.get_root("tracks"), SOURCE)
        / f"{group}__{sequence}.parquet"
    )
    _ = write_parquet_atomic(table, out)
    write_tracks_row(
        ds,
        run_id=SOURCE,
        group=group,
        sequence=sequence,
        out_path=out,
        producer="convert-trex_npz",
        std_format=std_format,
        n_rows=len(table),
        consumed_source_roots=("tracks_raw",),
        first_frame=first_frame,
        carries_tracklets=carries_tracklets,
        camera=camera,
    )


@pytest.fixture
def dataset(tmp_path: Path) -> Dataset:
    """Two hourly sequences of one divided recording, tracked with other ids."""
    ds = make_dataset(tmp_path / "ds")
    _seed(ds, princeton_table("s1", frames=range(0, 4), id_of=_ids(0)), None)
    _seed(ds, princeton_table("s2", frames=range(4, 8), id_of=_ids(20)), 4)
    ds.set_continuous_groups(["rec"])
    _ = ds.set_arena_layout(princeton_layout(), group="rec")
    return ds


def _run_events(ds: Dataset, event: str) -> list[dict[str, object]]:
    """Return the *event* records of the latest assign-arenas run's log."""
    latest = max(
        read_runs(run_log_dir(ds.base_dir), kind="assign-arenas"),
        key=lambda run: run["started_at"],
    )
    return logged_events(ds.base_dir, latest["execution_id"], event)


def _assigned_rows(ds: Dataset) -> pd.DataFrame:
    index = read_tracks_index(ds)
    return index[index["producer"] == "assign-arenas"].reset_index(drop=True)


class TestAssignArenasOp:
    def test_a_killed_attempt_whose_rows_are_lost_reports_each_entry_it_rowed(
        self, dataset: Dataset, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ran = run_killed_after_rowing(
            monkeypatch,
            dataset,
            lambda ds: run_op(ds, "assign-arenas", NAMED),
        )

        assert ran.rowed == {"rec__s1": True, "rec__s2": True}
        assert ran.status == "finished"
        assert sorted(make_entry_key(*lost.entry) for lost in ran.dropped) == [
            "rec__s1",
            "rec__s2",
        ]

    def test_ids_name_one_tank_in_both_sequences(self, dataset: Dataset) -> None:
        _ = run_op(dataset, "assign-arenas", NAMED, track=False)

        rows = _assigned_rows(dataset)
        assert sorted(rows["sequence"]) == ["s1", "s2"]
        assert rows["run_id"].iloc[0].startswith("assign-arenas.0.1-")
        tables = {
            row["sequence"]: pd.read_parquet(dataset.resolve_path(row["abs_path"]))
            for _, row in rows.iterrows()
        }
        for table in tables.values():
            by_arena = table.groupby("arena")["id"].unique()
            assert {arena: list(ids) for arena, ids in by_arena.items()} == {
                name: [ordinal] for ordinal, name in enumerate(princeton_layout().names)
            }

    def test_each_table_keeps_its_source_s_tracklets_answer(
        self, tmp_path: Path
    ) -> None:
        ds = make_dataset(tmp_path / "ds")
        _seed(
            ds,
            princeton_table("s1", frames=range(0, 4), id_of=_ids(0)),
            None,
            carries_tracklets=False,
        )
        _seed(
            ds,
            princeton_table("s2", frames=range(4, 8), id_of=_ids(20)),
            4,
            carries_tracklets=True,
        )
        ds.set_continuous_groups(["rec"])
        _ = ds.set_arena_layout(princeton_layout(), group="rec")

        _ = run_op(ds, "assign-arenas", NAMED, track=False)

        rows = _assigned_rows(ds).set_index("sequence")
        assert rows.loc["s1", "carries_tracklets"] == "false"
        assert rows.loc["s2", "carries_tracklets"] == "true"

    def test_each_table_keeps_its_source_s_camera(self, tmp_path: Path) -> None:
        ds = make_dataset(tmp_path / "ds")
        _seed(
            ds,
            princeton_table("s1", frames=range(0, 4), id_of=_ids(0)),
            None,
            camera="cam1",
        )
        _seed(ds, princeton_table("s2", frames=range(4, 8), id_of=_ids(20)), 4)
        ds.set_continuous_groups(["rec"])
        _ = ds.set_arena_layout(princeton_layout(), group="rec")

        _ = run_op(ds, "assign-arenas", NAMED, track=False)

        rows = _assigned_rows(ds).set_index("sequence")
        assert rows.loc["s1", "camera"] == "cam1"
        assert rows.loc["s2", "camera"] == ""

    def test_a_blank_source_cell_takes_the_camera_that_its_record_names(
        self, tmp_path: Path
    ) -> None:
        ds = make_dataset(tmp_path / "ds")
        _seed(ds, princeton_table("s1", frames=range(0, 4), id_of=_ids(0)), None)
        record_variant_camera(ds, SOURCE, "cam1")
        ds.set_continuous_groups(["rec"])
        _ = ds.set_arena_layout(princeton_layout(), group="rec")

        _ = run_op(ds, "assign-arenas", NAMED, track=False)

        assert _assigned_rows(ds).set_index("sequence").loc["s1", "camera"] == "cam1"

    def test_the_variant_keeps_its_source_s_frame_axis(self, dataset: Dataset) -> None:
        _ = run_op(dataset, "assign-arenas", NAMED, track=False)

        rows = _assigned_rows(dataset).set_index("sequence")
        assert rows.loc["s2", "first_frame"] == "4"
        assert rows.loc["s1", "first_frame"] == ""
        assert (rows.loc["s2", "frame_min"], rows.loc["s2", "frame_max"]) == ("4", "7")
        assert set(rows["consumed_media_composition"]) == {""}

    def test_the_layout_digest_is_in_each_table_s_composition(
        self, dataset: Dataset
    ) -> None:
        _ = run_op(dataset, "assign-arenas", NAMED, track=False)
        variant = str(_assigned_rows(dataset)["run_id"].iloc[0])
        digest = princeton_layout().digest()

        compositions = tracks_compositions(dataset, [variant])

        assert all(f"arenas={digest}" in cell for cell in compositions.values())

    def test_a_new_layout_recomputes_under_the_same_variant(
        self, dataset: Dataset
    ) -> None:
        first = run_op(dataset, "assign-arenas", NAMED, track=False)
        again = run_op(dataset, "assign-arenas", NAMED, track=False)
        before = _assigned_rows(dataset)
        moved = ArenaLayout.grid(xs=XS, ys=YS, width=1024, height=1080)
        _ = dataset.set_arena_layout(moved, group="rec")

        changed = run_op(dataset, "assign-arenas", NAMED, track=False)

        after = _assigned_rows(dataset)
        assert first == again != changed
        assert list(after["run_id"]) == list(before["run_id"])
        assert all(moved.digest() in cell for cell in after["consumed_composition"])

    def test_an_entry_without_a_layout_is_named(self, tmp_path: Path) -> None:
        ds = make_dataset(tmp_path / "ds")
        _seed(
            ds, princeton_table("lone", frames=range(2), id_of=_ids(0), group=""), None
        )

        with pytest.raises(RuntimeError, match="1 of 1 entries unwritten"):
            _ = run_op(ds, "assign-arenas", NAMED, track=False)

    def test_a_scoped_run_reads_only_its_entries(self, dataset: Dataset) -> None:
        _ = run_op(
            dataset,
            "assign-arenas",
            NAMED,
            track=False,
            scope=Scope(entries=[("rec", "s2")]),
        )

        assert list(_assigned_rows(dataset)["sequence"]) == ["s2"]

    def test_an_entry_s_dropped_rows_are_reported_in_the_run_log(
        self, tmp_path: Path
    ) -> None:
        ds = make_dataset(tmp_path / "ds")
        clean = princeton_table("s1", frames=range(2), id_of=_ids(0))
        table = princeton_table("s2", frames=range(2), id_of=_ids(0))
        reflection = table.iloc[[0]].assign(X=100.0, Y=85.0, id=99)
        _seed(ds, clean, None)
        _seed(ds, pd.concat([table, reflection], ignore_index=True), None)
        ds.set_continuous_groups(["rec"])
        _ = ds.set_arena_layout(princeton_layout(), group="rec")

        _ = run_op(ds, "assign-arenas", NAMED)

        events = _run_events(ds, "rows_dropped")
        assert [(event["key"], event["counts"]) for event in events] == [
            (
                "rec__s2",
                {
                    "no_position": 0,
                    "outside": 0,
                    "excluded": 1,
                    "over_capacity": 0,
                },
            )
        ]

    def test_a_source_replaced_before_the_read_is_neither_read_nor_recorded(
        self, dataset: Dataset, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The recorded digest is of the file the table was built from."""
        source = dataset.resolve_path(
            str(
                read_tracks_index(dataset).query("sequence == 's2'").iloc[0]["abs_path"]
            )
        )
        built_from = pd.read_parquet(source)
        digest = file_digest(source)
        replaced = built_from.assign(X=built_from["X"] + 1.0)
        swapped = replace_before_first_read(monkeypatch, source, replaced)

        _ = run_op(dataset, "assign-arenas", NAMED, track=False)

        assert swapped == [source]
        assert file_digest(source) != digest
        row = _assigned_rows(dataset).query("sequence == 's2'").iloc[0]
        assert str(row["consumed_composition"]).endswith(f"table={digest}")
        expected, _ = assign_arenas(built_from, princeton_layout())
        written = pd.read_parquet(dataset.resolve_path(str(row["abs_path"])))
        pd.testing.assert_frame_equal(written, expected)

    def test_cameras_that_find_different_layouts_fail_their_entry_by_name(
        self, dataset: Dataset
    ) -> None:
        write_media_index(
            dataset,
            [
                MediaClip(group="rec", sequence="s1", camera=camera, filename=name)
                for camera, name in (("top", "s1-top.mp4"), ("side", "s1-side.mp4"))
            ],
        )
        moved = ArenaLayout.grid(xs=XS, ys=YS, width=1024, height=1080)
        _ = dataset.set_arena_layout(moved, group="rec", camera="side")

        with pytest.raises(RuntimeError, match="1 of 2 entries unwritten"):
            _ = run_op(dataset, "assign-arenas", NAMED)

        (failure,) = _run_events(dataset, "entry_error")
        assert failure["key"] == "rec__s1"
        assert "find 2 arena layouts" in str(failure["error"])


class TestTrackSpace:
    @pytest.mark.parametrize(
        ("schema", "space"),
        [
            ("mosaic_cm_v1", "plane_cm"),
            ("trex_v1", "plane_cm"),
            ("mosaic_world_v1", "world_m"),
        ],
    )
    def test_a_table_outside_pixels_fails_its_entry_naming_schema_and_space(
        self, tmp_path: Path, schema: str, space: str
    ) -> None:
        ds = make_dataset(tmp_path / "ds")
        _seed(ds, princeton_table("s1", frames=range(0, 4), id_of=_ids(0)), None)
        _seed(
            ds,
            princeton_table("s2", frames=range(4, 8), id_of=_ids(20)),
            4,
            std_format=schema,
        )
        ds.set_continuous_groups(["rec"])
        _ = ds.set_arena_layout(princeton_layout(), group="rec")

        with pytest.raises(RuntimeError, match="1 of 2 entries unwritten"):
            _ = run_op(ds, "assign-arenas", NAMED)

        (failure,) = _run_events(ds, "entry_error")
        assert failure["key"] == "rec__s2"
        assert schema in str(failure["error"])
        assert space in str(failure["error"])
        assert list(_assigned_rows(ds)["sequence"]) == ["s1"]


def _with_rois(layout: ArenaLayout) -> ArenaLayout:
    """*layout* with one region of interest in every arena."""
    nest = Roi(name="nest", shape=CircleShape(cx=10.0, cy=10.0, r=5.0))
    arenas = tuple(
        arena.model_copy(update={"rois": (nest,)}) for arena in layout.arenas
    )
    return layout.model_copy(update={"arenas": arenas})


class TestAssignmentDigestIdentity:
    def test_adding_rois_leaves_the_identity_and_recomputes_no_table(
        self, dataset: Dataset
    ) -> None:
        first = run_op(dataset, "assign-arenas", NAMED, track=False)
        before = _assigned_rows(dataset)
        written = {
            path: path.stat().st_mtime_ns
            for path in (
                dataset.resolve_path(row["abs_path"]) for _, row in before.iterrows()
            )
        }
        with_rois = _with_rois(princeton_layout())
        assert with_rois.digest() != princeton_layout().digest()
        _ = dataset.set_arena_layout(with_rois, group="rec")

        again = run_op(dataset, "assign-arenas", NAMED, track=False)

        after = _assigned_rows(dataset)
        assert again == first
        assert list(after["run_id"]) == list(before["run_id"])
        assert list(after["consumed_composition"]) == list(
            before["consumed_composition"]
        )
        assert {path: path.stat().st_mtime_ns for path in written} == written


def _arenas_recipe() -> Recipe:
    return Recipe.model_validate(
        {
            "schema_version": 1,
            "steps": [
                {"id": "arenas", "type": "op", "kind": "assign-arenas", "params": NAMED}
            ],
        }
    )


def _rewrite_source_positions(ds: Dataset) -> None:
    """Move the rows of s2's source table, and leave its row as it is."""
    index = read_tracks_index(ds)
    row = index[(index["run_id"] == SOURCE) & (index["sequence"] == "s2")].iloc[0]
    path = ds.resolve_path(str(row["abs_path"]))
    table = pd.read_parquet(path)
    table["X"] = table["X"] + 1.0
    _ = write_parquet_atomic(table, path)


def _move_source_first_frame(ds: Dataset) -> None:
    """Record s2's source table again from another first frame."""
    _seed(ds, princeton_table("s2", frames=range(4, 8), id_of=_ids(20)), 10)


class TestRecipeDrift:
    @pytest.mark.parametrize(
        "change",
        [_rewrite_source_positions, _move_source_first_frame],
        ids=["table", "first-frame"],
    )
    def test_a_recipe_recomputes_a_variant_whose_source_changed_under_its_composition(
        self, dataset: Dataset, change: Callable[[Dataset], None]
    ) -> None:
        recipe = _arenas_recipe()
        first = submit_request(dataset, recipe).request
        assert execute_step(dataset, first, "arenas").state == "ran"
        assert plan_pipeline(dataset, recipe).step("arenas").is_complete
        before = _assigned_rows(dataset).set_index("sequence")
        untouched = dataset.resolve_path(str(before.loc["s1", "abs_path"]))
        untouched_before = untouched.stat().st_mtime_ns

        change(dataset)

        drifted = plan_pipeline(dataset, recipe).step("arenas")
        assert drifted.status == "complete-but-drifted"
        assert drifted.drift_work == (("rec", "s2"),)
        again = submit_request(dataset, recipe).request
        assert execute_step(dataset, again, "arenas").state == "ran"
        assert untouched.stat().st_mtime_ns == untouched_before
        assert plan_pipeline(dataset, recipe).step("arenas").is_complete

    def test_a_recipe_serves_a_variant_whose_source_is_unchanged(
        self, dataset: Dataset
    ) -> None:
        recipe = _arenas_recipe()
        first = submit_request(dataset, recipe).request
        _ = execute_step(dataset, first, "arenas")

        again = submit_request(dataset, recipe).request

        assert plan_pipeline(dataset, recipe).step("arenas").drift_work == ()
        assert execute_step(dataset, again, "arenas").state == "cached"

    def test_a_complete_step_waits_once_its_source_rows_are_gone(
        self, dataset: Dataset
    ) -> None:
        """The run id covers the layouts of the source's entries."""
        recipe = _arenas_recipe()
        _ = execute_step(dataset, submit_request(dataset, recipe).request, "arenas")
        variant = plan_pipeline(dataset, recipe).step("arenas").tracks_variant
        _ = dataset.drop_entries(
            scope=Scope(entries=[("rec", "s1"), ("rec", "s2")]), run_id=SOURCE
        )

        step = plan_pipeline(dataset, recipe).step("arenas")

        assert step.run_id is None
        assert isinstance(step.reason, IdentityUnresolved)
        stale = AssignArenasOp().stale_entries(
            dataset,
            AssignArenasParams.model_validate(NAMED),
            dataset.resolve_scope(None),
            variant,
        )
        assert stale == frozenset()

    def test_a_variant_written_before_the_table_term_is_served_as_it_is(
        self, dataset: Dataset
    ) -> None:
        recipe = _arenas_recipe()
        first = submit_request(dataset, recipe).request
        assert execute_step(dataset, first, "arenas").state == "ran"
        drop_table_terms(dataset, "assign-arenas")
        before = _assigned_rows(dataset)
        written = {
            dataset.resolve_path(str(path)): dataset.resolve_path(str(path))
            .stat()
            .st_mtime_ns
            for path in before["abs_path"]
        }

        _rewrite_source_positions(dataset)

        assert plan_pipeline(dataset, recipe).step("arenas").is_complete
        again = submit_request(dataset, recipe).request
        assert execute_step(dataset, again, "arenas").state == "cached"
        _ = run_op(dataset, "assign-arenas", NAMED, track=False)
        assert {path: path.stat().st_mtime_ns for path in written} == written
        recorded = _assigned_rows(dataset)["consumed_composition"]
        assert [value.count("table=") for value in recorded] == [0, 0]

    def test_a_variant_written_before_the_table_term_still_moves_with_its_layout(
        self, dataset: Dataset
    ) -> None:
        _ = run_op(dataset, "assign-arenas", NAMED, track=False)
        drop_table_terms(dataset, "assign-arenas")
        rows = _assigned_rows(dataset)
        path = dataset.resolve_path(str(rows["abs_path"].iloc[0]))
        before = path.stat().st_mtime_ns
        whole = ArenaLayout.grid(xs=XS, ys=YS, width=1024, height=1080)
        assert whole.assignment_digest() != princeton_layout().assignment_digest()
        _ = dataset.set_arena_layout(whole, group="rec")

        _ = run_op(dataset, "assign-arenas", NAMED, track=False)

        assert path.stat().st_mtime_ns != before


def _undivided_dataset(tmp_path: Path) -> Dataset:
    """Two undivided recordings, ``a`` and ``b``, each with its own layout file."""
    ds = make_dataset(tmp_path / "ds")
    for sequence in ("a", "b"):
        table = princeton_table(sequence, frames=range(2), id_of=_ids(0), group="")
        _seed(ds, table, None)
        _ = ds.set_arena_layout(princeton_layout(), group="", sequence=sequence)
    return ds


def _store_missing_absolute(ds: Dataset, sequence: str) -> None:
    """Make *sequence*'s index row name a file that does not exist, by absolute path."""
    index = arena_index_path(ds)
    cell = f"arenas/{sequence}.json"
    assert cell in index.read_text()
    missing = ds.base_dir / "elsewhere" / f"{sequence}.json"
    _ = index.write_text(index.read_text().replace(cell, str(missing)))


class TestLayoutFileFailures:
    def test_a_file_edited_by_hand_fails_only_its_recording_s_entries(
        self, tmp_path: Path
    ) -> None:
        ds = _undivided_dataset(tmp_path)
        edited = ds.arena_layout("", "b")
        assert edited is not None
        _ = edited.path.write_text(
            ArenaLayout.grid(xs=XS, ys=YS, width=1024, height=1080).model_dump_json()
        )

        with pytest.raises(RuntimeError, match="1 of 2 entries unwritten"):
            _ = run_op(ds, "assign-arenas", NAMED)

        (failure,) = _run_events(ds, "entry_error")
        assert failure["key"] == make_entry_key("", "b")
        assert "digest" in str(failure["error"])
        assert list(_assigned_rows(ds)["sequence"]) == ["a"]

    def test_a_bad_file_of_a_recording_outside_the_scope_leaves_the_run_alone(
        self, tmp_path: Path
    ) -> None:
        ds = _undivided_dataset(tmp_path)
        bad = ds.arena_layout("", "b")
        assert bad is not None
        bad.path.unlink()

        _ = run_op(
            ds,
            "assign-arenas",
            NAMED,
            scope=Scope(entries=[("", "a")]),
        )

        assert list(_assigned_rows(ds)["sequence"]) == ["a"]
        assert _run_events(ds, "entry_error") == []

    def test_a_missing_absolute_file_of_a_recording_outside_the_scope_is_left_alone(
        self, tmp_path: Path
    ) -> None:
        ds = _undivided_dataset(tmp_path)
        _store_missing_absolute(ds, "b")

        _ = run_op(ds, "assign-arenas", NAMED, scope=Scope(entries=[("", "a")]))

        assert list(_assigned_rows(ds)["sequence"]) == ["a"]
        assert _run_events(ds, "entry_error") == []

    def test_a_missing_absolute_file_fails_only_its_recording_s_entries(
        self, tmp_path: Path
    ) -> None:
        ds = _undivided_dataset(tmp_path)
        _store_missing_absolute(ds, "b")

        with pytest.raises(RuntimeError, match="1 of 2 entries unwritten"):
            _ = run_op(ds, "assign-arenas", NAMED)

        (failure,) = _run_events(ds, "entry_error")
        assert failure["key"] == make_entry_key("", "b")
        assert "cannot be read as a layout" in str(failure["error"])
        assert list(_assigned_rows(ds)["sequence"]) == ["a"]

    def test_an_index_declaring_a_key_twice_refuses_the_op(
        self, tmp_path: Path
    ) -> None:
        ds = _undivided_dataset(tmp_path)
        path = arena_index_path(ds)
        lines = path.read_text().splitlines()
        _ = path.write_text("\n".join([*lines, lines[-1]]) + "\n")

        with pytest.raises(ArenaIndexError, match="two layouts"):
            _ = run_op(ds, "assign-arenas", NAMED)

        assert _assigned_rows(ds).empty


class TestUninstalledSchema:
    """A source whose schema is not installed, read by the record on its row."""

    FISH = "acme__fish_v1"

    def _dataset(self, root: Path, extends: str | None) -> Dataset:
        ds = make_dataset(root)
        table = princeton_table("s1", frames=range(0, 4), id_of=_ids(0))
        if extends is None:
            _seed(ds, table, None, std_format=self.FISH)
        else:
            with registered_track_schema(self.FISH, extends):
                _seed(ds, table, None, std_format=self.FISH)
        ds.set_continuous_groups(["rec"])
        _ = ds.set_arena_layout(princeton_layout(), group="rec")
        return ds

    def test_the_output_row_carries_the_record(self, tmp_path: Path) -> None:
        ds = self._dataset(tmp_path / "ds", "mosaic_v1")

        _ = run_op(ds, "assign-arenas", NAMED)

        (row,) = _assigned_rows(ds).to_dict("records")
        assert (row["std_format"], row["std_format_base"]) == (self.FISH, "mosaic_v1")
        assert row["std_format_space"] == "image_px"

    @pytest.mark.parametrize(
        ("extends", "message"),
        [("mosaic_world_v1", "world_m"), (None, "mosaic.track_schemas")],
        ids=["world", "unrecorded"],
    )
    def test_the_entry_fails_without_a_usable_record(
        self, tmp_path: Path, extends: str | None, message: str
    ) -> None:
        ds = self._dataset(tmp_path / "ds", extends)

        with pytest.raises(RuntimeError, match="1 of 1 entries unwritten"):
            _ = run_op(ds, "assign-arenas", NAMED)

        (failure,) = _run_events(ds, "entry_error")
        assert message in str(failure["error"])
