"""Read selected per-frame values through the public toolkit interface."""

from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.pipeline import (
    ValuesPlan,
    ValuesPlanRefused,
    iter_values,
    load_values,
    plan_values,
)
from mosaic.core.pipeline.run import build_output_path
from mosaic.core.pipeline.types.results import ResultColumn, TracksColumn
from mosaic.core.pipeline.writers import write_parquet_atomic
from mosaic.core.scope import Scope
from tests.helpers import (
    NO_INDIVIDUAL_ROWS,
    individual_rows_beside_empty,
    add_feature_run,
    add_tracks_table,
    assert_tree_unchanged,
    make_dataset,
    track_table,
    tree_snapshot,
)


def test_prepared_entries_and_current_values(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)
    for name in ("b", "a"):
        add_tracks_table(ds, "v1", track_table("g", name, n_rows=2))
    x = TracksColumn(column="X")
    plan = plan_values(
        ds, iter([x]), scope=Scope(entries=[("g", "b"), ("g", "a"), ("g", "c")])
    )
    assert isinstance(plan, ValuesPlan)
    add_tracks_table(ds, "v1", track_table("g", "c", n_rows=2))
    before = tree_snapshot(ds.base_dir)
    first, second = plan.iter_values()
    assert first.sequence.tolist() == ["b", "b"]
    assert second.sequence.tolist() == ["a", "a"]
    assert first.X.tolist() == second.X.tolist() == [0.0, 10.0]
    assert list(first.columns) == [c.name for c in plan.columns]
    notebook = load_values(ds, [x], scope=Scope(entries=[("g", "a")]))
    pd.testing.assert_frame_equal(second, notebook[second.columns], check_dtype=False)
    assert [str(part.sequence.iloc[0]) for part in iter_values(ds, iter([x]))] == [
        "a",
        "b",
        "c",
    ]
    assert_tree_unchanged(ds.base_dir, before)
    (table,) = plan.entries[0].paths
    path = table.path
    _ = write_parquet_atomic(pd.read_parquet(path).assign(X=[3.0, 4.0]), path)
    assert next(plan.iter_values()).X.tolist() == [3.0, 4.0]


def test_pairs_with_optional_time_and_literal_large_ids(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)
    entries = [("g", "a"), ("g", "b")]
    root = add_feature_run(ds, "demo", "r", entries)
    big = 2**60 + 1
    frame = pd.DataFrame(
        {
            "frame": [1, 0, 0],
            "id1": [big] * 3,
            "id2": [big + 1] * 3,
            "perspective": [1, 1, 0],
            "value": pd.array([big, None, big + 3], dtype="Int64"),
        }
    )
    first, second = [build_output_path(*entry, root) for entry in entries]
    _ = write_parquet_atomic(frame.assign(time=[1.0, 0.0, 0.0]), first)
    _ = write_parquet_atomic(frame, second)
    parts = iter_values(ds, [ResultColumn(feature="demo", run_id="r", column="value")])
    a, b = parts
    assert a.perspective.tolist() == b.perspective.tolist() == [0, 1, 1]
    assert a.id1.tolist() == [big] * 3
    assert a.value.dropna().tolist() == [big + 3, big]
    assert a.time.tolist() == [0.0, 0.0, 1.0]
    assert b.time.isna().all()


@pytest.mark.parametrize(
    ("damage", "code"),
    [
        ("gone", "media_file_missing"),
        ("broken", "media_derivation_failed"),
        ("type", "schema_conflict"),
    ],
)
def test_second_file_is_read_only_when_reached(
    tmp_path: Path, damage: str, code: str
) -> None:
    ds = make_dataset(tmp_path)
    for name in ("a", "b"):
        add_tracks_table(ds, "v1", track_table("g", name, n_rows=1))
    plan = plan_values(ds, [TracksColumn(column="X")])
    (table,) = plan.entries[-1].paths
    path = table.path
    if damage == "gone":
        path.unlink()
    elif damage == "broken":
        _ = path.write_bytes(b"partial")
    else:
        _ = write_parquet_atomic(pd.read_parquet(path).assign(X="bad"), path)
    iterator = plan.iter_values()
    assert next(iterator).X.tolist() == [0.0]
    with pytest.raises(ValuesPlanRefused) as exc:
        _ = next(iterator)
    assert (exc.value.code, exc.value.entries, exc.value.media_kind) == (
        code,
        (("g", "b"),),
        "tracks",
    )
    assert str(path) in str(exc.value)


def test_late_join_failure_after_an_empty_intersection(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)
    entries = [("g", "a"), ("g", "b"), ("g", "c")]
    root = add_feature_run(ds, "demo", "r", entries)
    for group, name in entries:
        table = track_table(group, name, n_rows=1)
        if name == "c":
            table = pd.concat([table, table], ignore_index=True)
        add_tracks_table(ds, "v1", table)
        feature = table[["frame", "id"]].assign(speed=8.5)
        if name == "a":
            feature = feature.assign(frame=17)
        _ = write_parquet_atomic(feature, build_output_path(group, name, root))
    iterator = iter_values(
        ds,
        [
            TracksColumn(column="X"),
            ResultColumn(feature="demo", run_id="r", column="speed"),
        ],
    )
    first = next(iterator)
    assert first.sequence.tolist() == ["b"]
    assert first.speed.tolist() == [8.5]
    with pytest.raises(ValuesPlanRefused) as exc:
        _ = next(iterator)
    assert (exc.value.code, exc.value.entries) == ("join_refused", (("g", "c"),))


def test_join_reads_tracks_and_speed_and_omits_zero_row_entry(tmp_path: Path) -> None:
    ds, _, speed = individual_rows_beside_empty(
        tmp_path, "one", NO_INDIVIDUAL_ROWS, "two"
    )
    sources = [
        TracksColumn(column="X"),
        TracksColumn(column="Y"),
        ResultColumn(column="speed").from_result(speed),
    ]
    plan = plan_values(ds, sources)
    assert len(plan.entries) == 3
    parts = list(plan.iter_values())
    assert [str(part.sequence.iloc[0]) for part in parts] == ["one", "two"]
    values = pd.concat(parts, ignore_index=True)
    assert len(values) == 24
    assert values.X.tolist() == (2 * values.frame + values.id).tolist()
    assert values.Y.tolist() == (10 - 2 * values.frame + values.id).tolist()
    assert values.speed.tolist() == (10 * values.frame + values.id).tolist()
    notebook = load_values(ds, sources).sort_values(
        ["sequence", "frame", "id"], ignore_index=True
    )
    pd.testing.assert_frame_equal(values, notebook[values.columns], check_dtype=False)


def test_selected_bookkeeping_keeps_each_sources_value(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)
    entry = ("g", "a")
    add_tracks_table(ds, "v1", track_table(*entry, n_rows=1).assign(nn_id=11))
    root = add_feature_run(ds, "demo", "r", [entry])
    _ = write_parquet_atomic(
        pd.DataFrame({"frame": [0], "id": [0], "nn_id": [32]}),
        build_output_path(*entry, root),
    )
    first = next(
        iter_values(
            ds,
            [
                TracksColumn(column="nn_id"),
                ResultColumn(feature="demo", run_id="r", column="nn_id"),
            ],
        )
    )
    assert first["nn_id"].tolist() == [11]
    assert first["nn_id-1"].tolist() == [32]


def test_new_pair_identity_key_refuses_a_prepared_read(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)
    entry = ("g", "a")
    root = add_feature_run(ds, "demo", "r", [entry])
    path = build_output_path(*entry, root)
    pair = pd.DataFrame({"frame": [0], "id1": [1], "id2": [2], "distance": [5.0]})
    _ = write_parquet_atomic(pair, path)
    plan = plan_values(
        ds, [ResultColumn(feature="demo", run_id="r", column="distance")]
    )
    _ = write_parquet_atomic(pair.assign(perspective=1), path)
    with pytest.raises(ValuesPlanRefused) as exc:
        _ = next(plan.iter_values())
    assert (exc.value.code, exc.value.column, exc.value.entries) == (
        "schema_conflict",
        "perspective",
        (entry,),
    )
