"""Plan a per-frame table from entry indexes and Parquet footers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.definitions import loader
from mosaic.core.pipeline.definitions.define import define_feature
from mosaic.core.pipeline.definitions.scope import definition_scope
from mosaic.core.pipeline.run import build_output_path
from mosaic.core.pipeline.stored_table import StoredTable
from mosaic.core.pipeline.types.results import ResultColumn, TracksColumn
from mosaic.core.pipeline.values import ValuesPlanRefused, plan_values
from mosaic.core.pipeline.writers import write_parquet_atomic
from mosaic.core.scope import Scope
from tests.helpers import (
    APPLYING_NAME,
    APPLYING_SOURCE,
    APPLYING_STORAGE,
    add_feature_run,
    add_tracks_table,
    copy_of,
    make_dataset,
    track_table,
    write_run_params,
)

A = ("g", "s1")
B = ("g", "s2")
C = ("g", "s3")
RUN = "0.1-0123456789"
SPEED = ResultColumn(feature="demo", run_id=RUN, column="speed")
X = TracksColumn(column="X")


def _tracks(ds: Dataset, variant: str, *sequences: str) -> None:
    for sequence in sequences:
        add_tracks_table(ds, variant, track_table("g", sequence))


def _run(ds: Dataset, *entries: tuple[str, str], storage: str = "demo") -> list[Path]:
    root = add_feature_run(ds, storage, RUN, entries)
    paths = [build_output_path(*entry, root) for entry in entries]
    for path in paths:
        _ = write_parquet_atomic(
            pd.DataFrame({"frame": [0], "id": [7], "speed": [2.5]}), path
        )
    return paths


def test_plan_reads_only_metadata_and_reports_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    _run(ds, A, B)
    _tracks(ds, "v1", "s1", "s2", "s3")

    def forbid(*args: object, **kwargs: object) -> None:
        pytest.fail("the planner read table values")

    monkeypatch.setattr(pd, "read_parquet", forbid)
    absent = ("g", "absent")
    plan = plan_values(ds, [X, SPEED], scope=Scope(entries=[B, C, A, absent]))
    assert [entry.entry for entry in plan.entries] == [B, A]
    assert [(entry.entry, entry.sources) for entry in plan.missing] == [
        (C, (SPEED,)),
        (absent, (X, SPEED)),
    ]
    assert plan.level == "individual"
    assert [
        (column.name, column.type, column.source) for column in plan.columns[-2:]
    ] == [("X", "float", X), ("speed", "float", SPEED)]


def test_plan_reads_canonical_paths_from_each_winning_owner(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "source")
    _, source_b = _run(ds, A, B)
    linked = copy_of(ds, tmp_path / "copy")
    (local_a,) = _run(linked, A)
    plan = plan_values(linked, [SPEED])
    assert [entry.paths for entry in plan.entries] == [
        (StoredTable(local_a),),
        (StoredTable(source_b),),
    ]
    local_a.unlink()
    with pytest.raises(ValuesPlanRefused) as exc:
        plan_values(linked, [SPEED])
    assert exc.value.code == "media_file_missing"
    assert exc.value.media_kind == "feature_result"
    assert str(local_a) in str(exc.value)


@pytest.mark.parametrize(
    ("change", "code", "detail"),
    [
        ({"speed": ["text"]}, "schema_conflict", "speed"),
        ({"id": ["bee"], "speed": [2.5]}, "schema_conflict", "id"),
        ({"speed": [[1, 2]]}, "invalid_column", "speed"),
        ({"other": [1]}, "invalid_column", "speed"),
    ],
)
def test_each_covered_footer_must_fit_the_schema(
    tmp_path: Path, change: dict[str, object], code: str, detail: str
) -> None:
    ds = make_dataset(tmp_path)
    _, second = _run(ds, A, B)
    _ = write_parquet_atomic(pd.DataFrame({"frame": [1], "id": [1], **change}), second)
    with pytest.raises(ValuesPlanRefused) as exc:
        plan_values(ds, [SPEED])
    assert (exc.value.code, exc.value.column) == (code, detail)
    assert B in exc.value.entries
    if code == "schema_conflict":
        assert A in exc.value.entries


def test_optional_time_and_consistent_pair_perspective(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)
    first, second = _run(ds, A, B)
    pair = pd.DataFrame({"frame": [0], "id1": [1], "id2": [2], "speed": [0.2]})
    _ = write_parquet_atomic(pair.assign(time=[0.0]), first)
    _ = write_parquet_atomic(pair, second)
    plan = plan_values(ds, [SPEED])
    assert plan.level == "pair"
    assert [column.name for column in plan.columns] == [
        "group",
        "sequence",
        "frame",
        "time",
        "id1",
        "id2",
        "speed",
    ]
    _ = write_parquet_atomic(pair.assign(perspective=[1]), second)
    with pytest.raises(ValuesPlanRefused) as exc:
        plan_values(ds, [SPEED])
    assert exc.value.code == "schema_conflict"
    assert exc.value.column == "perspective"


def test_scope_and_explicit_variant_bound_tracks_ambiguity(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)
    _tracks(ds, "one", "s1", "s2")
    _tracks(ds, "two", "s2")
    plan = plan_values(ds, [X], scope=Scope(entries=[A]))
    assert [item.entry for item in plan.entries] == [A]
    with pytest.raises(ValuesPlanRefused) as exc:
        plan_values(ds, [X])
    assert exc.value.code == "tracks_ambiguous"
    assert [
        item.entry for item in plan_values(ds, [X], tracks_run_id="two").entries
    ] == [B]
    with pytest.raises(ValuesPlanRefused) as exc:
        plan_values(ds, [X], scope=Scope(entries=[]))
    assert exc.value.code == "no_complete_sequence"


def test_refusals_distinguish_missing_runs_bad_files_and_non_frame_runs(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    with pytest.raises(ValuesPlanRefused) as exc:
        plan_values(ds, [SPEED])
    assert exc.value.code == "not_found"
    (path,) = _run(ds, A)
    _ = path.write_bytes(b"partial")
    with pytest.raises(ValuesPlanRefused) as exc:
        plan_values(ds, [SPEED])
    assert exc.value.code == "media_derivation_failed"
    _ = write_parquet_atomic(pd.DataFrame({"id": [1], "speed": [2.5]}), path)
    with pytest.raises(ValuesPlanRefused) as exc:
        plan_values(ds, [SPEED])
    assert exc.value.code == "not_per_frame"
    _run(ds, A, storage="frame-aggregate")
    with pytest.raises(ValuesPlanRefused) as exc:
        plan_values(ds, [SPEED.model_copy(update={"feature": "frame-aggregate"})])
    assert exc.value.code == "not_per_frame"


def test_mixed_input_levels_name_both_levels(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)
    _tracks(ds, "one", "s1")
    (path,) = _run(ds, A)
    _ = write_parquet_atomic(
        pd.DataFrame({"frame": [0], "id1": [1], "id2": [2], "speed": [3.0]}), path
    )
    with pytest.raises(ValuesPlanRefused) as exc:
        plan_values(ds, [X, SPEED])
    assert exc.value.code == "mixed_entity_levels"
    assert set(exc.value.levels) == {"individual", "pair"}


def test_category_comes_from_the_pinned_sidecar_in_a_loading_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    summary = APPLYING_SOURCE.replace(
        f'    name = "{APPLYING_NAME}"',
        f'    category = "summary"\n    name = "{APPLYING_NAME}"',
    )
    assert summary != APPLYING_SOURCE
    version = define_feature(ds, APPLYING_NAME, summary)
    _ = define_feature(ds, APPLYING_NAME, APPLYING_SOURCE)
    (path,) = _run(ds, A, storage=APPLYING_STORAGE)
    write_run_params(
        path.parent, {"_definition": {"name": APPLYING_NAME, "digest": version.digest}}
    )

    def forbid(*args: object, **kwargs: object) -> None:
        pytest.fail("the planner loaded feature source")

    monkeypatch.setattr(loader, "load_definition", forbid)
    with definition_scope(ds, load=True), pytest.raises(ValuesPlanRefused) as exc:
        plan_values(ds, [SPEED.model_copy(update={"feature": APPLYING_STORAGE})])
    assert exc.value.code == "not_per_frame"


def test_changes_to_returned_sources_leave_the_plan_selection_intact(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    (path,) = _run(ds, A)
    plan = plan_values(ds, [SPEED], scope=Scope(entries=[A, B]))
    selected = plan.columns[-1].source
    assert isinstance(selected, ResultColumn)
    selected.column = "other"
    missing = plan.missing[0].sources[0]
    assert isinstance(missing, ResultColumn)
    missing.run_id = "other"
    assert plan.columns[-1].source == SPEED
    assert plan.missing[0].sources == (SPEED,)
    assert plan.entries[0].paths == (StoredTable(path),)


@pytest.mark.parametrize("key", ["arena", "bin_start", "bin_end"])
def test_shared_join_key_types_are_checked_per_entry(tmp_path: Path, key: str) -> None:
    ds = make_dataset(tmp_path)
    _, left = _run(ds, A, B)
    middle, _ = _run(ds, A, B, storage="middle")
    _, right = _run(ds, A, B, storage="right")
    sources = [
        SPEED,
        *(SPEED.model_copy(update={"feature": name}) for name in ("middle", "right")),
    ]
    _ = write_parquet_atomic(pd.read_parquet(left).assign(**{key: 1}), left)
    _ = write_parquet_atomic(pd.read_parquet(middle).assign(**{key: "x"}), middle)
    assert len(plan_values(ds, sources).entries) == 2
    _ = write_parquet_atomic(pd.read_parquet(right).assign(**{key: "x"}), right)
    with pytest.raises(ValuesPlanRefused) as refused:
        plan_values(ds, sources)
    assert refused.value.code == "schema_conflict"
    assert refused.value.column == key
    assert B in refused.value.entries
