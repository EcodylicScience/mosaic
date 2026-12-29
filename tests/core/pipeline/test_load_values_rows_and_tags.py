"""Which rows ``load_values`` keeps, what it says of the rest, and its tag columns."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pytest

from mosaic.behavior.feature_library.sequence_tag_columns import SequenceTagColumns
from mosaic.core.annotations.sequence_tags import SequenceTagRevisionNotFound
from mosaic.core.annotations.tag_table import (
    TagDefinition,
    TagTable,
    tag_table_payload,
)
from mosaic.core.dataset import Dataset
from mosaic.core.helpers import make_entry_key
from mosaic.core.pipeline.loading import (
    MultiInputAlignmentError,
    UnmatchedRows,
    merge_onto_first,
)
from mosaic.core.pipeline.run import RowsUnmatchedWarning, load_values, run_feature
from mosaic.core.pipeline.tag_reads import ResolvedTagTable, resolve_tag_table
from mosaic.core.pipeline.types import (
    GroundTruthLabelsSource,
    Result,
    ResultColumn,
    TracksColumn,
)
from mosaic.core.typed_attribute import TypedAttributeType
from tests.helpers import (
    NO_INDIVIDUAL_ROWS,
    IndividualRowsFeature,
    individual_rows_beside_empty,
    pair_run_results,
    result_outputs,
    result_run_root,
    tag_table,
    write_tags,
)

FRAMES = 6
IDS = 2
KEPT = 2
"""The frames of each entry that :func:`sparse_run` leaves in the result."""

TAG_TYPES: dict[str, TypedAttributeType] = {
    "treatment": "categorical",
    "dose": "int",
    "weight": "float",
    "fed": "bool",
    "note": "text",
    "pilot": "label",
}


def _rewrite(
    ds: Dataset,
    result: Result,
    sequence: str,
    change: Callable[[pd.DataFrame], pd.DataFrame],
) -> None:
    """Replace the output table of *sequence* in *result*'s run by *change* of it."""
    path = result_run_root(ds, result) / f"{make_entry_key('g', sequence)}.parquet"
    change(pd.read_parquet(path)).to_parquet(path)


def sparse_run(tmp_path: Path) -> tuple[Dataset, Result, Result]:
    """Two entries, a run with every row and one with the first :data:`KEPT` frames."""
    ds, full, sparse = individual_rows_beside_empty(tmp_path, "s1", "s2")
    for sequence in ("s1", "s2"):
        _rewrite(ds, sparse, sequence, lambda table: table[table["frame"] < KEPT])
    return ds, full, sparse


def _speed(result: Result) -> ResultColumn:
    return ResultColumn(feature=result.feature, run_id=result.run_id, column="speed")


def _unmatched(
    ds: Dataset,
    sources: Sequence[TracksColumn | ResultColumn],
    *,
    keep: Literal["matching", "first"] = "matching",
    filter_end_frame: int | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """The answer of ``load_values`` and the text of each rows-unmatched warning."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        values = load_values(ds, sources, keep=keep, filter_end_frame=filter_end_frame)
    texts = [
        str(one.message)
        for one in caught
        if issubclass(one.category, RowsUnmatchedWarning)
    ]
    return values, texts


# --- keep -------------------------------------------------------------------


def test_matching_returns_the_rows_that_every_input_has(tmp_path: Path) -> None:
    ds, _, sparse = sparse_run(tmp_path)

    values, texts = _unmatched(ds, [TracksColumn(column="X"), _speed(sparse)])

    assert len(values) == 2 * KEPT * IDS
    assert values["speed"].notna().all()
    lost = 2 * (FRAMES - KEPT) * IDS
    (text,) = texts
    assert f"{lost} rows of tracks in 2 entries" in text
    assert sparse.feature in text
    assert "keep='first'" in text


def test_first_keeps_every_row_of_the_first_source(tmp_path: Path) -> None:
    ds, _, sparse = sparse_run(tmp_path)

    values, texts = _unmatched(
        ds, [TracksColumn(column="X"), _speed(sparse)], keep="first"
    )

    assert len(values) == 2 * FRAMES * IDS
    held = values["frame"] < KEPT
    np.testing.assert_array_equal(values["X"], 2 * values["frame"] + values["id"])
    assert values.loc[~held, "speed"].isna().all()
    np.testing.assert_array_equal(
        values.loc[held, "speed"], (10 * values["frame"] + values["id"])[held]
    )
    # Every tracks row is in the answer, so nothing is left out.
    assert texts == []


def test_the_base_is_the_first_source_and_not_the_tracks(tmp_path: Path) -> None:
    ds, _, sparse = sparse_run(tmp_path)

    values, texts = _unmatched(
        ds, [_speed(sparse), TracksColumn(column="X")], keep="first"
    )

    assert len(values) == 2 * KEPT * IDS
    np.testing.assert_array_equal(values["X"], 2 * values["frame"] + values["id"])
    (text,) = texts
    assert f"{2 * (FRAMES - KEPT) * IDS} rows of tracks in 2 entries" in text
    assert "keep='first'" not in text


def test_a_labels_source_named_first_is_not_the_base(tmp_path: Path) -> None:
    ds, _, sparse = sparse_run(tmp_path)

    values = load_values(
        ds,
        [GroundTruthLabelsSource(), TracksColumn(column="X"), _speed(sparse)],
        keep="first",
    )

    assert len(values) == 2 * FRAMES * IDS


def test_first_keeps_the_columns_of_three_inputs_apart(tmp_path: Path) -> None:
    ds, full, sparse = sparse_run(tmp_path)

    values, texts = _unmatched(
        ds,
        [_speed(sparse), TracksColumn(column="X"), _speed(full)],
        keep="first",
    )

    assert list(values.columns[-3:]) == ["speed", "X", "speed-1"]
    np.testing.assert_array_equal(values["speed"], 10 * values["frame"] + values["id"])
    assert values["speed-1"].eq(1).all()
    lost = 2 * (FRAMES - KEPT) * IDS
    (text,) = texts
    assert f"{lost} rows of tracks in 2 entries" in text
    assert f"{lost} rows of {full.feature}" in text


def test_an_integer_column_is_nullable_under_first(tmp_path: Path) -> None:
    ds, _, sparse = sparse_run(tmp_path)
    for sequence in ("s1", "s2"):
        _rewrite(ds, sparse, sequence, lambda table: table.assign(count=7))
    count = ResultColumn(feature=sparse.feature, run_id=sparse.run_id, column="count")

    values = load_values(ds, [TracksColumn(column="X"), count], keep="first")

    assert values["count"].dtype == "Int64"
    assert int(values["count"].isna().sum()) == 2 * (FRAMES - KEPT) * IDS


@pytest.mark.parametrize("tracks_first", [True, False])
def test_first_leaves_out_an_entry_that_an_input_has_no_row_for(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], tracks_first: bool
) -> None:
    ds, _, sparse = individual_rows_beside_empty(tmp_path, "s1", NO_INDIVIDUAL_ROWS)
    sources = [TracksColumn(column="X"), _speed(sparse)]

    values, texts = _unmatched(
        ds, sources if tracks_first else sources[::-1], keep="first"
    )

    assert set(values["sequence"]) == {"s1"}
    assert make_entry_key("g", NO_INDIVIDUAL_ROWS) in capsys.readouterr().err
    assert texts == []


def test_first_refuses_a_repeated_key_instead_of_leaving_the_entry_out(
    tmp_path: Path,
) -> None:
    ds, _, sparse = sparse_run(tmp_path)
    _rewrite(ds, sparse, "s2", lambda table: pd.concat([table, table]))

    with pytest.raises(MultiInputAlignmentError, match="repeats") as raised:
        _ = load_values(ds, [TracksColumn(column="X"), _speed(sparse)], keep="first")

    assert make_entry_key("g", "s2") in str(raised.value)


def test_first_refuses_individuals_onto_pairs(tmp_path: Path) -> None:
    ds, pairs, individuals, _ = pair_run_results(tmp_path, "s1")
    outputs = result_outputs(ds, pairs)
    column = next(
        name
        for name in next(iter(outputs.values())).columns
        if name not in {"frame", "time", "group", "sequence", "id1", "id2"}
    )

    with pytest.raises(MultiInputAlignmentError):
        _ = load_values(
            ds,
            [
                ResultColumn(feature=pairs.feature, run_id=pairs.run_id, column=column),
                _speed(individuals),
            ],
            keep="first",
        )


def _seconds(table: pd.DataFrame) -> pd.Series:
    return table["frame"] / 30.0


def _arena_of_id(table: pd.DataFrame) -> pd.Series:
    return table["id"].map({0: "a0", 1: "a1"})


class _CompleteRows(IndividualRowsFeature):
    """A second feature with the rows and the values of the first."""

    name = "test-complete-rows"


def _full_and_two_more(
    tmp_path: Path, key: Callable[[pd.DataFrame], pd.Series], name: str
) -> tuple[Dataset, list[ResultColumn]]:
    """A base without *name*, then a sparse and a complete run that both have it."""
    ds, full, sparse = sparse_run(tmp_path)
    other = run_feature(ds, _CompleteRows())
    complete = Result(feature=other.feature, run_id=other.run_id)
    for sequence in ("s1", "s2"):
        for result in (sparse, complete):
            _rewrite(
                ds, result, sequence, lambda table: table.assign(**{name: key(table)})
            )
    return ds, [_speed(full), _speed(sparse), _speed(complete)]


@pytest.mark.parametrize(
    ("name", "key"),
    [
        ("time", _seconds),
        ("arena", _arena_of_id),
    ],
    ids=["time", "arena"],
)
def test_a_sparse_second_source_does_not_empty_the_third(
    tmp_path: Path, name: str, key: Callable[[pd.DataFrame], pd.Series]
) -> None:
    ds, sources = _full_and_two_more(tmp_path, key, name)

    values, texts = _unmatched(ds, sources, keep="first")

    assert len(values) == 2 * FRAMES * IDS
    np.testing.assert_array_equal(
        values["speed-2"], 10 * values["frame"] + values["id"]
    )
    assert int(values["speed-1"].notna().sum()) == 2 * KEPT * IDS
    assert texts == []
    if name == "time":
        np.testing.assert_allclose(values["time"], values["frame"] / 30.0)


def test_a_row_that_names_another_time_is_no_match(tmp_path: Path) -> None:
    ds, sources = _full_and_two_more(tmp_path, _seconds, "time")
    last = Result(feature=sources[2].feature, run_id=sources[2].run_id)
    for sequence in ("s1", "s2"):
        _rewrite(ds, last, sequence, lambda table: table.assign(time=table.time + 1))

    values, (text,) = _unmatched(ds, sources, keep="first")

    differs = values["frame"] < KEPT
    assert values.loc[differs, "speed-2"].isna().all()
    assert values.loc[~differs, "speed-2"].notna().all()
    np.testing.assert_allclose(
        values["time"], values["frame"] / 30.0 + np.where(differs, 0, 1)
    )
    assert f"{2 * KEPT * IDS} rows of {last.feature}" in text


def test_a_key_column_holds_the_values_of_its_own_source(tmp_path: Path) -> None:
    ds, (full, sparse, complete) = _full_and_two_more(tmp_path, _seconds, "time")
    asked = sparse.model_copy(update={"column": "time"})

    alone = load_values(ds, [full, asked], keep="first")
    beside = load_values(ds, [full, asked, complete], keep="first")

    for values in (alone, beside):
        (name,) = [name for name in values.columns if name.startswith("time-")]
        assert values[name].notna().sum() == 2 * KEPT * IDS
        assert values.loc[values[name].notna(), "frame"].lt(KEPT).all()


def _joined(
    *tables: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[tuple[int, str], str], list[UnmatchedRows]]:
    columns: dict[tuple[int, str], str] = {}
    unmatched: list[UnmatchedRows] = []
    merged = merge_onto_first(enumerate(tables), columns, unmatched)
    assert merged is not None
    return merged, columns, unmatched


ROWS = pd.DataFrame({"frame": [0, 0, 1, 1], "id": [0, 1, 0, 1]})
ARENAS = ROWS.assign(arena=["a", "b", "a", "b"])
DENSITY = pd.DataFrame(
    {"frame": [0, 0, 1, 1], "arena": ["a", "b", "a", "b"], "density": [1, 2, 3, 4]}
)


def test_a_third_table_joins_through_a_key_of_the_second() -> None:
    merged, columns, unmatched = _joined(ROWS, ARENAS, DENSITY)

    assert merged[columns[2, "density"]].tolist() == [1, 2, 3, 4]
    assert unmatched == []


def test_a_row_without_the_added_key_takes_no_ambiguous_match() -> None:
    merged, columns, (second, third) = _joined(ROWS, ARENAS.iloc[:2], DENSITY)

    density = merged[columns[2, "density"]]
    assert density.iloc[:2].tolist() == [1, 2]
    assert density.iloc[2:].isna().all()
    assert (second.merged_unmatched, second.incoming_unmatched) == (2, 0)
    assert (third.merged_unmatched, third.incoming_unmatched) == (2, 2)


def test_a_third_table_joins_on_a_frame_that_the_second_adds() -> None:
    timed = ROWS.assign(time=ROWS["frame"] / 30.0)
    merged, columns, unmatched = _joined(
        timed[["time", "id"]], timed, ROWS.assign(value=[1, 2, 3, 4])
    )

    assert merged[columns[2, "value"]].tolist() == [1, 2, 3, 4]
    assert unmatched == []


def test_a_summary_joins_through_the_arena_of_the_second_table() -> None:
    merged, columns, _ = _joined(
        pd.DataFrame({"id": [0, 1], "mean": [1.0, 2.0]}),
        pd.DataFrame({"id": [0, 1], "arena": ["a", "b"]}),
        pd.DataFrame({"arena": ["b", "a"], "area": [5, 6]}),
    )

    assert merged[columns[2, "area"]].tolist() == [6, 5]


def test_categorical_keys_with_other_categories_join() -> None:
    merged, columns, _ = _joined(
        ROWS,
        ARENAS.iloc[:2].astype({"arena": "category"}),
        DENSITY.assign(arena=pd.Categorical(DENSITY["arena"], ["b", "a", "c"])),
    )

    assert merged[columns[2, "density"]].iloc[:2].tolist() == [1, 2]


def test_an_id_that_the_first_table_lacks_comes_from_the_later_ones() -> None:
    merged, _, _ = _joined(
        pd.DataFrame({"frame": [0, 1, 2]}),
        pd.DataFrame({"frame": [0], "id": [3]}),
        pd.DataFrame({"frame": [0, 1], "id": [3, 4]}),
    )

    assert merged["frame"].tolist() == [0, 1, 2]
    assert merged["id"].iloc[:2].tolist() == [3, 4]
    assert merged["id"].isna().tolist() == [False, False, True]


def test_kept_rows_name_their_entry(tmp_path: Path) -> None:
    ds, full, sparse = sparse_run(tmp_path)
    for sequence in ("s1", "s2"):
        _rewrite(
            ds, full, sequence, lambda table: table[["frame", "id", "speed"]].copy()
        )
        _rewrite(
            ds,
            sparse,
            sequence,
            lambda table, name=sequence: table.assign(group="g", sequence=name),
        )

    values = load_values(ds, [_speed(full), _speed(sparse)], keep="first")

    assert values["group"].eq("g").all()
    assert values.groupby("sequence").size().to_dict() == {
        "s1": FRAMES * IDS,
        "s2": FRAMES * IDS,
    }


def test_another_value_of_keep_is_refused(tmp_path: Path) -> None:
    ds, _, sparse = sparse_run(tmp_path)

    with pytest.raises(ValueError, match="'all'"):
        _ = load_values(ds, [_speed(sparse)], keep="all")  # pyright: ignore[reportArgumentType]


# --- the warning ------------------------------------------------------------


def test_inputs_that_match_warn_of_nothing(tmp_path: Path) -> None:
    ds, full, _ = individual_rows_beside_empty(tmp_path, "s1")

    _, texts = _unmatched(ds, [TracksColumn(column="X"), _speed(full)])

    assert texts == []


def test_an_entry_whose_rows_never_match_is_counted(tmp_path: Path) -> None:
    """It gives no row at all, which would otherwise pass without a word."""
    ds, _, sparse = individual_rows_beside_empty(tmp_path, "s1", "s2")
    _rewrite(ds, sparse, "s2", lambda table: table.assign(frame=table["frame"] + 100))

    values, texts = _unmatched(ds, [TracksColumn(column="X"), _speed(sparse)])

    assert set(values["sequence"]) == {"s1"}
    (text,) = texts
    assert f"{FRAMES * IDS} rows of tracks in 1 entry" in text
    assert f"{FRAMES * IDS} rows of {sparse.feature}" in text


def test_the_warning_says_that_filters_do_not_change_its_counts(
    tmp_path: Path,
) -> None:
    ds, _, sparse = sparse_run(tmp_path)

    _, (text,) = _unmatched(
        ds, [TracksColumn(column="X"), _speed(sparse)], filter_end_frame=KEPT
    )

    assert f"{2 * (FRAMES - KEPT) * IDS} rows of tracks" in text
    assert "filters" in text


# --- tags -------------------------------------------------------------------


def _tagged(tmp_path: Path) -> tuple[Dataset, TagTable]:
    """Two entries, every tag of :data:`TAG_TYPES` on ``s1`` and none on ``s2``."""
    ds, _, _ = individual_rows_beside_empty(tmp_path, "s1", "s2")
    table = tag_table(
        {
            ("g", "s1"): {
                "treatment": "drug",
                "dose": 3,
                "weight": 1.5,
                "fed": True,
                "note": "windy",
                "pilot": None,
            }
        },
        TAG_TYPES,
    )
    individual = (TagDefinition(name="sex", type="text"),)
    table = replace(
        table, definitions=replace(table.definitions, individual=individual)
    )
    _ = write_tags(ds, table)
    return ds, table


def test_tags_equal_the_columns_of_a_sequence_tag_columns_run(tmp_path: Path) -> None:
    ds, _ = _tagged(tmp_path)
    names = list(TAG_TYPES)
    run = run_feature(ds, SequenceTagColumns(params={"fields": names}))
    outputs = result_outputs(ds, Result(feature=run.feature, run_id=run.run_id))

    values = load_values(ds, [TracksColumn(column="X")], tags=names)

    assert list(values.columns[-len(names) - 1 :]) == ["X", *names]
    for sequence in ("s1", "s2"):
        rows = values[values["sequence"] == sequence]
        expected = outputs[make_entry_key("g", sequence)]
        assert len(rows) == FRAMES * IDS
        for name in names:
            assert rows[name].isna().tolist() == expected[name].isna().tolist()
            assert rows[name].dropna().tolist() == expected[name].dropna().tolist()
    assert values["dose"].dtype == "Int64"
    assert values["fed"].dtype == "boolean"
    assert values["pilot"].dtype == np.bool_
    assert values["weight"].dtype == np.float64


def test_tags_reach_the_rows_that_first_keeps(tmp_path: Path) -> None:
    ds, _, sparse = sparse_run(tmp_path)
    _ = write_tags(ds, tag_table({("g", "s1"): {"dose": 3}}, {"dose": "int"}))

    values = load_values(
        ds, [TracksColumn(column="X"), _speed(sparse)], tags=["dose"], keep="first"
    )

    in_first = values["sequence"] == "s1"
    assert values.loc[in_first, "dose"].eq(3).all()
    assert values.loc[~in_first, "dose"].isna().all()


def test_a_revision_or_a_given_table_chooses_the_values(tmp_path: Path) -> None:
    ds, _ = _tagged(tmp_path)
    later = tag_table({("g", "s1"): {"treatment": "control"}}, TAG_TYPES)
    _ = write_tags(ds, later)
    unsaved = tag_table({("g", "s1"): {"treatment": "none"}}, TAG_TYPES)
    given = resolve_tag_table(ds, None, payload=tag_table_payload(unsaved), kind="test")
    sources = [TracksColumn(column="X")]

    def _treatment(
        tag_revision: int | None = None, tag_table: ResolvedTagTable | None = None
    ) -> set[object]:
        values = load_values(
            ds,
            sources,
            tags=["treatment"],
            tag_revision=tag_revision,
            tag_table=tag_table,
        )
        return set(values["treatment"].dropna())

    assert _treatment() == {"control"}
    assert _treatment(tag_revision=1) == {"drug"}
    assert _treatment(tag_table=given) == {"none"}
    with pytest.raises(ValueError, match="takes no tag_revision"):
        _ = _treatment(tag_table=given, tag_revision=1)
    with pytest.raises(SequenceTagRevisionNotFound):
        _ = _treatment(tag_revision=9)


@pytest.mark.parametrize(
    ("tags", "message"),
    [
        (["strain"], "strain is not a sequence tag"),
        (["sex"], "sex is an individual tag"),
        (["dose", "dose"], "dose more than once"),
        ("dose", r"tags=\['dose'\]"),
    ],
)
def test_a_tag_that_cannot_be_a_column_is_refused_by_name(
    tmp_path: Path, tags: list[str], message: str
) -> None:
    ds, _ = _tagged(tmp_path)

    with pytest.raises(ValueError, match=message):
        _ = load_values(ds, [TracksColumn(column="X")], tags=tags)


@pytest.mark.parametrize("name", ["X", "frame"])
def test_a_tag_named_like_a_column_of_the_answer_is_refused(
    tmp_path: Path, name: str
) -> None:
    ds, _, _ = individual_rows_beside_empty(tmp_path, "s1")

    with pytest.raises(ValueError, match=f"tags {name} have the name of a column"):
        _ = load_values(ds, [TracksColumn(column="X")], tags=[name])


def test_a_dataset_without_tags_says_so(tmp_path: Path) -> None:
    ds, _, _ = individual_rows_beside_empty(tmp_path, "s1")

    with pytest.raises(ValueError, match="no sequence tags"):
        _ = load_values(ds, [TracksColumn(column="X")], tags=["dose"])


def test_an_answer_without_rows_still_has_the_tag_columns(tmp_path: Path) -> None:
    ds, _ = _tagged(tmp_path)

    values = load_values(
        ds, [TracksColumn(column="X")], tags=["dose"], filter_start_frame=10_000
    )

    assert values.empty
    assert list(values.columns[-2:]) == ["X", "dose"]
