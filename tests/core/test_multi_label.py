"""A ``multi_label_v1`` file is refused by readers of frames, and its reader gives
every row one of three values for every behavior.

A row is positive where a bout of the behavior covers it, zero where only a scored
range does, and unscored elsewhere. Scoring belongs to one directed pair, one
individual or the scene: a behavior another pair never scored stays unscored on
that pair's rows.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from mosaic.core.helpers import detect_label_format
from mosaic.core.label_converter import registered_label_formats
from mosaic.core.multi_label import (
    MULTI_LABEL_FORMAT,
    MultiLabelFile,
    MultiLabelRefused,
    MultiLabelRows,
    controlled_rows,
    multi_label_rows,
    multi_label_refusal,
    refuse_multi_label,
)
from tests.helpers import (
    add_multi_label_labels,
    make_dataset,
    write_multi_label_labels,
)

NAMES = ("attack", "avoid", "chase")
UNSCORED = -1


def _payload() -> dict[str, npt.NDArray[np.generic]]:
    """A valid file of two bouts, each inside a scored range of its own triple."""
    return {
        "label_format": np.array("multi_label_v1"),
        "group": np.array("g"),
        "sequence": np.array("s"),
        "label_ids": np.array([0, 1, 2], dtype=np.int32),
        "label_names": np.array(list(NAMES)),
        "seg_start_frame": np.array([2, 5], dtype=np.int64),
        "seg_end_frame": np.array([4, 9], dtype=np.int64),
        "seg_label": np.array([0, 1], dtype=np.int32),
        "seg_individual": np.array([0, 0], dtype=np.int64),
        "seg_target": np.array([1, 1], dtype=np.int64),
        "scored_individual": np.array([0, 0], dtype=np.int64),
        "scored_target": np.array([1, 1], dtype=np.int64),
        "scored_label": np.array([0, 1], dtype=np.int32),
        "scored_start_frame": np.array([0, 0], dtype=np.int64),
        "scored_end_frame": np.array([20, 20], dtype=np.int64),
    }


def _write(path: Path, **overrides: npt.NDArray[np.generic]) -> Path:
    """Write ``_payload`` with the named keys replaced; an object array is pickled."""
    payload = {**_payload(), **overrides}
    np.savez(path, allow_pickle=True, **payload)
    return path


def _ints(*values: int, dtype: type[np.integer] = np.int64) -> npt.NDArray[np.generic]:
    return np.array(values, dtype=dtype)


def _grid(
    path: Path,
    bouts: list[tuple[int, int, int, int, int]],
    scored: list[tuple[int, int, int, int, int]],
) -> Path:
    return write_multi_label_labels(
        path, bouts, scored, names=NAMES, group="g", sequence="s"
    )


def _column(rows: MultiLabelRows, name: str) -> list[int]:
    return rows.values[:, rows.label_names.index(name)].tolist()


# --- the file reads back what it wrote ---------------------------------------


def test_a_file_reads_back_what_to_payload_wrote(tmp_path: Path) -> None:
    path = _write(tmp_path / "labels.npz")
    loaded = MultiLabelFile.from_npz(path)

    written = tmp_path / "again.npz"
    np.savez(written, allow_pickle=False, **loaded.to_payload())
    again = MultiLabelFile.from_npz(written)

    assert loaded.source == path
    assert (loaded.group, loaded.sequence) == ("g", "s")
    assert again.label_names.tolist() == list(NAMES)
    assert again.seg_start_frame.tolist() == [2, 5]
    assert again.scored_end_frame.tolist() == [20, 20]
    assert again.source == written


def test_the_payload_carries_the_format_and_the_dtypes_of_the_table(
    tmp_path: Path,
) -> None:
    payload = MultiLabelFile.from_npz(_write(tmp_path / "labels.npz")).to_payload()

    assert str(payload["label_format"]) == MULTI_LABEL_FORMAT == "multi_label_v1"
    assert payload["label_names"].dtype.kind == "U"
    assert payload["label_ids"].dtype == np.int32
    for key in ("seg_label", "scored_label"):
        assert payload[key].dtype == np.int32, key
    for key in (
        "seg_start_frame",
        "seg_end_frame",
        "seg_individual",
        "seg_target",
        "scored_individual",
        "scored_target",
        "scored_start_frame",
        "scored_end_frame",
    ):
        assert payload[key].dtype == np.int64, key


def test_the_names_read_without_unpickling(tmp_path: Path) -> None:
    path = tmp_path / "labels.npz"
    np.savez(
        path, allow_pickle=False, **MultiLabelFile.from_npz(_write(path)).to_payload()
    )

    with np.load(path, allow_pickle=False) as loaded:
        assert loaded["label_names"].tolist() == list(NAMES)
        assert loaded["label_names"].dtype.kind == "U"


def test_one_set_of_intervals_is_one_file_in_any_order(tmp_path: Path) -> None:
    bouts = [(0, 1, 1, 5, 9), (0, 1, 0, 2, 4), (0, 2, 0, 1, 3), (0, 1, 0, 7, 8)]
    scored = [(0, 1, 1, 0, 20), (0, 2, 0, 0, 20), (0, 1, 0, 0, 20)]
    first = _grid(tmp_path / "first.npz", bouts, scored)
    second = _grid(tmp_path / "second.npz", bouts[::-1], scored[::-1])

    one = MultiLabelFile.from_npz(first).to_payload()
    other = MultiLabelFile.from_npz(second).to_payload()

    assert one.keys() == other.keys()
    for key in one:
        assert one[key].dtype == other[key].dtype, key
        assert one[key].tobytes() == other[key].tobytes(), key


def test_the_payload_sorts_by_label_individual_target_start_end(
    tmp_path: Path,
) -> None:
    bouts = [(0, 1, 1, 5, 9), (0, 1, 0, 7, 8), (0, 1, 0, 2, 4), (0, 1, 0, 2, 3)]
    scored = [(0, 1, 0, 0, 20), (0, 1, 1, 0, 20)]
    payload = MultiLabelFile.from_npz(
        _grid(tmp_path / "labels.npz", bouts, scored)
    ).to_payload()

    assert payload["seg_label"].tolist() == [0, 0, 0, 1]
    assert payload["seg_start_frame"].tolist() == [2, 2, 7, 5]
    assert payload["seg_end_frame"].tolist() == [3, 4, 8, 9]


def test_a_file_without_intervals_is_valid(tmp_path: Path) -> None:
    empty = _ints()
    path = _write(
        tmp_path / "labels.npz",
        seg_start_frame=empty,
        seg_end_frame=empty,
        seg_label=_ints(dtype=np.int32),
        seg_individual=empty,
        seg_target=empty,
        scored_individual=empty,
        scored_target=empty,
        scored_label=_ints(dtype=np.int32),
        scored_start_frame=empty,
        scored_end_frame=empty,
    )

    loaded = MultiLabelFile.from_npz(path)

    assert loaded.seg_label.size == 0
    assert loaded.label_names.tolist() == list(NAMES)


# --- what a file must hold ---------------------------------------------------

_KEYS = tuple(_payload())


@pytest.mark.parametrize("key", _KEYS)
def test_a_missing_key_is_refused(tmp_path: Path, key: str) -> None:
    payload = _payload()
    del payload[key]
    path = tmp_path / "labels.npz"
    np.savez(path, allow_pickle=False, **payload)

    with pytest.raises(ValueError, match=rf"labels\.npz.*missing.*{key}"):
        _ = MultiLabelFile.from_npz(path)


@pytest.mark.parametrize("key", ["background_id", "labels", "frames", "individual_ids"])
def test_a_key_the_file_must_not_hold_is_refused(tmp_path: Path, key: str) -> None:
    path = tmp_path / "labels.npz"
    np.savez(
        path, allow_pickle=False, **_payload(), **{key: np.zeros(2, dtype=np.int64)}
    )

    with pytest.raises(ValueError, match=rf"labels\.npz.*{key}.*must not"):
        _ = MultiLabelFile.from_npz(path)


def test_another_format_is_refused(tmp_path: Path) -> None:
    path = _write(tmp_path / "labels.npz", label_format=np.array("segments_v1"))

    with pytest.raises(ValueError, match=r"labels\.npz.*segments_v1.*multi_label_v1"):
        _ = MultiLabelFile.from_npz(path)


def test_an_array_of_pickled_objects_is_refused_by_name(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "labels.npz", label_names=np.array(list(NAMES), dtype=object)
    )

    with pytest.raises(ValueError, match=r"labels\.npz"):
        _ = MultiLabelFile.from_npz(path)


# Each case replaces keys of a valid file with a second row that offends. A
# message that names a row names row 1.
_REFUSALS: dict[str, tuple[dict[str, npt.NDArray[np.generic]], str]] = {
    "a two-dimensional array": (
        {"seg_start_frame": np.array([[2], [5]], dtype=np.int64)},
        r"seg_start_frame must be one-dimensional",
    ),
    "bouts of different lengths": (
        {"seg_end_frame": _ints(4)},
        r"seg_\* arrays differ in length",
    ),
    "scored ranges of different lengths": (
        {"scored_end_frame": _ints(20)},
        r"scored_\* arrays differ in length",
    ),
    "names fewer than ids": (
        {"label_names": np.array(["attack", "avoid"])},
        r"label_names has 2 entries for 3 label_ids",
    ),
    "a scalar that is an array": (
        {"group": np.array(["g"])},
        r"group must be a scalar string",
    ),
    "names in two dimensions": (
        {"label_names": np.array([list(NAMES)])},
        r"label_names must be one-dimensional",
    ),
    "names that are not strings": (
        {"label_names": _ints(1, 2, 3)},
        r"label_names must hold strings, got dtype int64",
    ),
    "ids beyond int32": (
        {"label_ids": _ints(0, 1, 2**40)},
        r"label_ids must fit in int32",
    ),
    "a float frame": (
        {"seg_start_frame": np.array([2.0, 5.0])},
        r"seg_start_frame must hold integers, got dtype float64",
    ),
    "a float scored frame": (
        {"scored_end_frame": np.array([20.0, 20.0])},
        r"scored_end_frame must hold integers, got dtype float64",
    ),
    "a float id": (
        {"seg_individual": np.array([0.0, 0.0])},
        r"seg_individual must hold integers, got dtype float64",
    ),
    "a float label": (
        {"scored_label": np.array([0.0, 1.0])},
        r"scored_label must hold integers, got dtype float64",
    ),
    "a repeated label id": (
        {"label_ids": _ints(0, 1, 1, dtype=np.int32)},
        r"label_ids row 2 repeats id 1",
    ),
    "a repeated name": (
        {"label_names": np.array(["attack", "avoid", "avoid"])},
        r"label_names row 2 repeats the name 'avoid'",
    ),
    "an empty name": (
        {"label_names": np.array(["attack", "", "chase"])},
        r"label_names row 1 is empty",
    ),
    "a negative label id": (
        {"label_ids": _ints(0, -1, 2, dtype=np.int32)},
        r"label_ids row 1 is negative \(-1\)",
    ),
    "a bout label outside the ids": (
        {"seg_label": _ints(0, 7, dtype=np.int32)},
        r"bout 1 has label 7, which label_ids does not hold",
    ),
    "a scored label outside the ids": (
        {"scored_label": _ints(0, 7, dtype=np.int32)},
        r"scored range 1 has label 7, which label_ids does not hold",
    ),
    "a negative bout frame": (
        {"seg_start_frame": _ints(2, -1)},
        r"bout 1 starts at frame -1",
    ),
    "a negative scored frame": (
        {"scored_start_frame": _ints(0, -3)},
        r"scored range 1 starts at frame -3",
    ),
    "a bout that ends where it starts": (
        {"seg_end_frame": _ints(4, 5)},
        r"bout 1 ends at frame 5, not past its start 5",
    ),
    "a scored range that ends before it starts": (
        {"scored_end_frame": _ints(20, 0)},
        r"scored range 1 ends at frame 0, not past its start 0",
    ),
    "a bout id below the scene": (
        {"seg_individual": _ints(0, -2)},
        r"bout 1 has individual -2, below -1",
    ),
    "a bout target below the scene": (
        {"seg_target": _ints(1, -2)},
        r"bout 1 has target -2, below -1",
    ),
    "a scored id below the scene": (
        {"scored_individual": _ints(0, -2)},
        r"scored range 1 has individual -2, below -1",
    ),
    "a scored target below the scene": (
        {"scored_target": _ints(1, -2)},
        r"scored range 1 has target -2, below -1",
    ),
    "a bout whose individual is its target": (
        {"seg_individual": _ints(0, 3), "seg_target": _ints(1, 3)},
        r"bout 1 has track 3 as its individual and its target",
    ),
    "a scored range whose individual is its target": (
        {"scored_individual": _ints(0, 3), "scored_target": _ints(1, 3)},
        r"scored range 1 has track 3 as its individual and its target",
    ),
    "a scene bout with a track as its target": (
        {"seg_individual": _ints(0, -1)},
        r"bout 1 is about the scene \(individual -1\) but has track 1 as its target",
    ),
    "a scene scored range with a track as its target": (
        {"scored_individual": _ints(0, -1)},
        r"scored range 1 is about the scene \(individual -1\) but has track 1 as its "
        r"target",
    ),
    "scored ranges of one triple sharing a frame": (
        {
            "scored_label": _ints(1, 1, dtype=np.int32),
            "scored_start_frame": _ints(0, 19),
            "seg_label": _ints(1, 1, dtype=np.int32),
        },
        r"scored range 1 \(frames 19 to 20\) shares frame 19 with scored range 0",
    ),
    "a bout outside every scored range of its triple": (
        {"seg_end_frame": _ints(4, 25)},
        r"bout 1 \(frames 5 to 25\) is not inside a scored range of its own "
        r"\(individual, target, label\)",
    ),
    "a bout whose triple was scored for another target": (
        {"seg_target": _ints(1, 2)},
        r"bout 1 \(frames 5 to 9\) is not inside a scored range",
    ),
}


@pytest.mark.parametrize(
    ("overrides", "message"), list(_REFUSALS.values()), ids=list(_REFUSALS)
)
def test_a_file_that_breaks_a_rule_is_refused_naming_the_file_and_the_row(
    tmp_path: Path, overrides: dict[str, npt.NDArray[np.generic]], message: str
) -> None:
    path = _write(tmp_path / "labels.npz", **overrides)

    with pytest.raises(ValueError, match=message) as raised:
        _ = MultiLabelFile.from_npz(path)

    assert str(path) in str(raised.value)


def test_an_individual_scored_alone_does_not_contain_a_pair_bout(
    tmp_path: Path,
) -> None:
    path = _write(
        tmp_path / "labels.npz",
        scored_target=_ints(-1, -1),
    )

    with pytest.raises(ValueError, match=r"bout 0 .*is not inside a scored range"):
        _ = MultiLabelFile.from_npz(path)


def test_the_first_offending_row_is_the_one_named(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "labels.npz",
        seg_start_frame=_ints(-4, -1),
        seg_end_frame=_ints(4, 9),
    )

    with pytest.raises(ValueError, match=r"bout 0 starts at frame -4"):
        _ = MultiLabelFile.from_npz(path)


def test_a_bout_across_a_gap_between_scored_ranges_is_refused(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "labels.npz",
        scored_label=_ints(0, 0, dtype=np.int32),
        scored_start_frame=_ints(0, 12),
        scored_end_frame=_ints(8, 20),
        seg_label=_ints(0, 0, dtype=np.int32),
        seg_start_frame=_ints(2, 6),
        seg_end_frame=_ints(4, 14),
    )

    with pytest.raises(ValueError, match=r"bout 1 \(frames 6 to 14\) is not inside"):
        _ = MultiLabelFile.from_npz(path)


def test_back_to_back_scored_ranges_of_one_triple_are_allowed(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "labels.npz",
        scored_label=_ints(0, 0, dtype=np.int32),
        scored_start_frame=_ints(0, 10),
        scored_end_frame=_ints(10, 20),
        seg_label=_ints(0, 0, dtype=np.int32),
        seg_start_frame=_ints(2, 8),
        seg_end_frame=_ints(4, 14),
    )

    loaded = MultiLabelFile.from_npz(path)

    assert loaded.scored_start_frame.tolist() == [0, 10]


def test_scored_ranges_of_different_triples_may_share_a_frame(tmp_path: Path) -> None:
    path = _write(tmp_path / "labels.npz")

    assert MultiLabelFile.from_npz(path).scored_start_frame.tolist() == [0, 0]


def test_a_file_built_without_a_source_names_its_entry(tmp_path: Path) -> None:
    loaded = MultiLabelFile.from_npz(_write(tmp_path / "labels.npz"))

    with pytest.raises(ValueError, match=r"'g' 's'.*bout 1 ends at frame 5") as raised:
        _ = MultiLabelFile(
            group=loaded.group,
            sequence=loaded.sequence,
            label_ids=loaded.label_ids,
            label_names=loaded.label_names,
            seg_start_frame=loaded.seg_start_frame,
            seg_end_frame=np.array([4, 5], dtype=np.int64),
            seg_label=loaded.seg_label,
            seg_individual=loaded.seg_individual,
            seg_target=loaded.seg_target,
            scored_individual=loaded.scored_individual,
            scored_target=loaded.scored_target,
            scored_label=loaded.scored_label,
            scored_start_frame=loaded.scored_start_frame,
            scored_end_frame=loaded.scored_end_frame,
        )

    assert "labels.npz" not in str(raised.value)


# --- the reader ----------------------------------------------------------------


def test_a_row_is_positive_in_a_bout_zero_in_a_scored_range_and_unscored_elsewhere(
    tmp_path: Path,
) -> None:
    path = _grid(tmp_path / "labels.npz", [(0, 1, 0, 3, 6)], [(0, 1, 0, 1, 9)])
    frames = np.arange(11)

    rows = multi_label_rows(path, frames, np.tile([0, 1], (11, 1)))

    assert _column(rows, "attack") == [-1, 0, 0, 1, 1, 1, 0, 0, 0, -1, -1]
    assert _column(rows, "avoid") == [UNSCORED] * 11
    assert rows.values.dtype == np.int8
    assert rows.values.shape == (11, 3)
    assert rows.label_ids == (0, 1, 2)
    assert rows.label_names == NAMES


def test_two_behaviors_overlap_on_one_frame(tmp_path: Path) -> None:
    path = _grid(
        tmp_path / "labels.npz",
        [(0, 1, 0, 2, 6), (0, 1, 1, 4, 8)],
        [(0, 1, 0, 0, 10), (0, 1, 1, 0, 10)],
    )

    rows = multi_label_rows(path, np.arange(10), np.tile([0, 1], (10, 1)))

    assert _column(rows, "attack") == [0, 0, 1, 1, 1, 1, 0, 0, 0, 0]
    assert _column(rows, "avoid") == [0, 0, 0, 0, 1, 1, 1, 1, 0, 0]


def test_two_back_to_back_bouts_are_one_positive_run_and_two_rows(
    tmp_path: Path,
) -> None:
    path = _grid(
        tmp_path / "labels.npz",
        [(0, 1, 0, 2, 4), (0, 1, 0, 4, 6)],
        [(0, 1, 0, 0, 10)],
    )

    rows = multi_label_rows(path, np.arange(8), np.tile([0, 1], (8, 1)))

    assert _column(rows, "attack") == [0, 0, 1, 1, 1, 1, 0, 0]
    assert MultiLabelFile.from_npz(path).seg_start_frame.tolist() == [2, 4]


def test_a_bout_may_span_back_to_back_scored_ranges(tmp_path: Path) -> None:
    path = _grid(
        tmp_path / "labels.npz",
        [(0, 1, 0, 4, 12)],
        [(0, 1, 0, 0, 8), (0, 1, 0, 8, 16)],
    )

    rows = multi_label_rows(path, np.arange(16), np.tile([0, 1], (16, 1)))

    assert _column(rows, "attack") == [0] * 4 + [1] * 8 + [0] * 4


def test_a_row_without_ids_is_matched_by_every_interval(tmp_path: Path) -> None:
    path = _grid(
        tmp_path / "labels.npz",
        [(0, 1, 0, 1, 3), (2, 3, 1, 2, 4)],
        [(0, 1, 0, 0, 5), (2, 3, 1, 0, 5)],
    )

    rows = multi_label_rows(path, np.arange(5))

    assert _column(rows, "attack") == [0, 1, 1, 0, 0]
    assert _column(rows, "avoid") == [0, 0, 1, 1, 0]
    assert _column(rows, "chase") == [UNSCORED] * 5


def test_a_self_triple_applies_to_every_pair_row_focal_on_its_mouse(
    tmp_path: Path,
) -> None:
    path = _grid(tmp_path / "labels.npz", [(1, -1, 0, 0, 2)], [(1, -1, 0, 0, 3)])
    row_ids = np.array([[1, 2], [1, 3], [1, -1], [2, 1], [2, -1]])

    rows = multi_label_rows(path, np.zeros(5, dtype=np.int64), row_ids)

    assert _column(rows, "attack") == [1, 1, 1, UNSCORED, UNSCORED]


def test_a_pair_triple_applies_to_its_own_direction_only(tmp_path: Path) -> None:
    path = _grid(tmp_path / "labels.npz", [(1, 2, 0, 0, 2)], [(1, 2, 0, 0, 3)])
    row_ids = np.array([[1, 2], [2, 1], [1, 3], [3, 2]])

    rows = multi_label_rows(path, np.zeros(4, dtype=np.int64), row_ids)

    assert _column(rows, "attack") == [1, UNSCORED, UNSCORED, UNSCORED]


def test_a_pair_triple_applies_to_its_focal_individual_row(tmp_path: Path) -> None:
    path = _grid(tmp_path / "labels.npz", [(1, 2, 0, 0, 2)], [(1, 2, 0, 0, 3)])
    row_ids = np.array([[1, -1], [2, -1]])

    rows = multi_label_rows(path, np.zeros(2, dtype=np.int64), row_ids)

    assert _column(rows, "attack") == [1, UNSCORED]


def test_a_scene_triple_applies_to_every_row(tmp_path: Path) -> None:
    path = _grid(tmp_path / "labels.npz", [(-1, -1, 0, 0, 2)], [(-1, -1, 0, 0, 3)])
    row_ids = np.array([[1, 2], [2, 1], [3, -1], [-1, -1]])

    rows = multi_label_rows(path, np.ones(4, dtype=np.int64), row_ids)

    assert _column(rows, "attack") == [1, 1, 1, 1]


def test_a_pair_triple_matches_a_row_with_an_unknown_first_id(tmp_path: Path) -> None:
    path = _grid(tmp_path / "labels.npz", [(1, 2, 0, 0, 2)], [(1, 2, 0, 0, 3)])
    row_ids = np.array([[-1, 2], [-1, 3]])

    rows = multi_label_rows(path, np.zeros(2, dtype=np.int64), row_ids)

    assert _column(rows, "attack") == [1, UNSCORED]


def test_each_triple_scores_its_own_behaviors(tmp_path: Path) -> None:
    six = ("attack", "avoid", "chase", "mount", "sniff", "rest")
    path = write_multi_label_labels(
        tmp_path / "labels.npz",
        [(1, 2, 1, 2, 4), (1, 4, 1, 3, 5)],
        [(1, 2, label, 0, 10) for label in range(6)] + [(1, 4, 1, 0, 10)],
        names=six,
        group="g",
        sequence="s",
    )
    row_ids = np.array([[1, 2]] * 8 + [[1, 4]] * 8)
    frames = np.tile(np.arange(8), 2)

    rows = multi_label_rows(path, frames, row_ids)

    first = rows.values[:8]
    second = rows.values[8:]
    assert (first >= 0).all()
    assert (second[:, 1] >= 0).all()
    assert second[:, 1].tolist() == [0, 0, 0, 1, 1, 0, 0, 0]
    assert (np.delete(second, 1, axis=1) == UNSCORED).all()


def test_two_self_rows_of_one_file_score_different_behaviors(tmp_path: Path) -> None:
    path = _grid(
        tmp_path / "labels.npz",
        [(1, -1, 0, 0, 2), (2, -1, 2, 0, 2)],
        [(1, -1, 0, 0, 4), (2, -1, 2, 0, 4)],
    )

    rows = multi_label_rows(
        path, np.zeros(2, dtype=np.int64), np.array([[1, -1], [2, -1]])
    )

    assert rows.values.tolist() == [[1, -1, -1], [-1, -1, 1]]


def test_a_bout_does_not_leave_a_wildcard_scored_zero_over_it(tmp_path: Path) -> None:
    path = _grid(
        tmp_path / "labels.npz",
        [(1, 2, 0, 2, 4)],
        [(1, 2, 0, 0, 8), (1, -1, 0, 0, 8)],
    )

    rows = multi_label_rows(path, np.arange(6), np.tile([1, 2], (6, 1)))

    assert _column(rows, "attack") == [0, 0, 1, 1, 0, 0]


def test_the_row_ids_must_match_the_frames(tmp_path: Path) -> None:
    path = _grid(tmp_path / "labels.npz", [], [])

    with pytest.raises(ValueError, match=r"row_ids has 2 rows for 3 frames"):
        _ = multi_label_rows(path, np.arange(3), np.zeros((2, 2), dtype=np.int64))


@pytest.mark.parametrize(
    "key",
    ["seg_start_frame", "seg_end_frame", "scored_start_frame", "scored_end_frame"],
)
def test_a_float_frame_names_the_conversion_from_seconds(
    tmp_path: Path, key: str
) -> None:
    path = _write(tmp_path / "labels.npz", **{key: np.array([2.0, 5.0])})

    with pytest.raises(
        ValueError, match=rf"{key} must hold integers.*seconds_to_frames"
    ):
        _ = MultiLabelFile.from_npz(path)


def test_a_float_id_does_not_offer_the_conversion_from_seconds(tmp_path: Path) -> None:
    path = _write(tmp_path / "labels.npz", seg_individual=np.array([0.0, 0.0]))

    with pytest.raises(ValueError, match=r"must hold integers") as raised:
        _ = MultiLabelFile.from_npz(path)

    assert "seconds_to_frames" not in str(raised.value)


def test_row_ids_must_hold_one_pair_per_row(tmp_path: Path) -> None:
    path = _grid(tmp_path / "labels.npz", [], [])

    with pytest.raises(ValueError, match=r"row_ids must have shape \(n_rows, 2\)"):
        _ = multi_label_rows(path, np.arange(3), np.zeros((3, 3), dtype=np.int64))


def test_a_float_frame_is_refused_by_the_reader(tmp_path: Path) -> None:
    path = _grid(tmp_path / "labels.npz", [], [])

    with pytest.raises(
        ValueError, match=r"frames must hold integers.*seconds_to_frames"
    ):
        _ = multi_label_rows(path, np.array([0.0, 1.0]))


# --- controls ------------------------------------------------------------------

_IDS = (0, 1, 2, 3)
_ID_NAMES = ("a", "b", "c", "d")


def _rows(cells: list[list[int]]) -> MultiLabelRows:
    return MultiLabelRows(
        values=np.array(cells, dtype=np.int8), label_ids=_IDS, label_names=_ID_NAMES
    )


_CELLS = [
    [1, -1, 0, 1],
    [-1, 1, 0, -1],
    [0, -1, 1, 0],
    [-1, -1, -1, 0],
    [0, 0, -1, 1],
]


def test_without_controls_the_rows_are_unchanged() -> None:
    controlled = controlled_rows(_rows(_CELLS), remap=None, mask=None)

    assert controlled.values.tolist() == _CELLS
    assert controlled.label_ids == _IDS
    assert controlled.label_names == _ID_NAMES


def test_a_masked_id_has_no_column() -> None:
    controlled = controlled_rows(_rows(_CELLS), remap=None, mask=[1])

    assert controlled.label_ids == (0, 2, 3)
    assert controlled.label_names == ("a", "c", "d")
    assert controlled.values.tolist() == [[row[0], row[2], row[3]] for row in _CELLS]


def test_remapped_ids_merge_by_positive_then_scored() -> None:
    controlled = controlled_rows(_rows(_CELLS), remap={1: 0}, mask=None)

    assert controlled.label_ids == (0, 2, 3)
    assert controlled.label_names == ("a", "c", "d")
    assert controlled.values[:, 0].tolist() == [1, 1, 0, -1, 0]
    assert controlled.values[:, 1].tolist() == [row[2] for row in _CELLS]


def test_several_ids_remapped_to_one_take_the_maximum_of_all() -> None:
    controlled = controlled_rows(_rows(_CELLS), remap={1: 0, 2: 0}, mask=None)

    assert controlled.label_ids == (0, 3)
    assert controlled.values[:, 0].tolist() == [1, 1, 1, -1, 0]


def test_a_swap_exchanges_the_columns_and_keeps_the_names_of_the_ids() -> None:
    controlled = controlled_rows(_rows(_CELLS), remap={0: 1, 1: 0}, mask=None)

    assert controlled.label_ids == _IDS
    assert controlled.label_names == _ID_NAMES
    assert controlled.values[:, 0].tolist() == [row[1] for row in _CELLS]
    assert controlled.values[:, 1].tolist() == [row[0] for row in _CELLS]
    assert controlled.values[:, 2:].tolist() == [row[2:] for row in _CELLS]


def test_a_remap_onto_a_masked_id_gives_it_the_cells_of_the_remapped_id_alone() -> None:
    controlled = controlled_rows(_rows(_CELLS), remap={2: 3}, mask=[3])

    assert controlled.label_ids == (0, 1, 3)
    assert controlled.label_names == ("a", "b", "d")
    assert controlled.values[:, 2].tolist() == [row[2] for row in _CELLS]
    assert controlled.values[:, :2].tolist() == [row[:2] for row in _CELLS]


def test_a_target_keeps_its_own_cells_beside_the_ones_sent_to_it() -> None:
    controlled = controlled_rows(_rows(_CELLS), remap={2: 3}, mask=None)

    assert controlled.label_ids == (0, 1, 3)
    assert controlled.values[:, 2].tolist() == [1, 0, 1, 0, 1]


def test_a_target_outside_the_file_is_refused() -> None:
    with pytest.raises(ValueError, match=r"remap target 9 is not one of the label ids"):
        _ = controlled_rows(_rows(_CELLS), remap={1: 9}, mask=None)


def test_a_refused_target_names_the_file_it_is_given() -> None:
    with pytest.raises(
        ValueError,
        match=r"labels/a\.npz: remap target 9 is not one of the label ids.*"
        r"Remap onto an id the file holds, or fix the file",
    ):
        _ = controlled_rows(
            _rows(_CELLS), remap={1: 9}, mask=None, path=Path("labels/a.npz")
        )


def test_controls_do_not_change_the_rows_they_read() -> None:
    rows = _rows(_CELLS)

    _ = controlled_rows(rows, remap={1: 0}, mask=[3])

    assert rows.values.tolist() == _CELLS
    assert rows.label_ids == _IDS


# --- the refusal ---------------------------------------------------------------


def test_the_refusal_names_the_file_the_reader_and_the_remedy(tmp_path: Path) -> None:
    path = tmp_path / "labels.npz"

    with pytest.raises(MultiLabelRefused) as raised:
        refuse_multi_label("multi_label_v1", path, "load_labels_auto", "Set behavior.")

    message = str(raised.value)
    assert isinstance(raised.value, ValueError)
    assert str(path) in message
    assert "multi_label_v1" in message
    assert "load_labels_auto" in message
    assert "Set behavior." in message


def test_the_refusal_names_a_labels_source_with_behavior_by_default(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        MultiLabelRefused,
        match=r"load_labels_auto.*Read it through a labels source with `behavior`\.",
    ):
        refuse_multi_label(
            "multi_label_v1", tmp_path / "labels.npz", "load_labels_auto"
        )


def test_the_refusal_is_returned_without_a_format_check(tmp_path: Path) -> None:
    path = tmp_path / "labels.npz"

    refusal = multi_label_refusal(path, "label_class_names", "Set behavior.")

    message = str(refusal)
    assert isinstance(refusal, MultiLabelRefused)
    assert str(path) in message
    assert "multi_label_v1" in message
    assert "label_class_names" in message
    assert "Set behavior." in message


def test_the_returned_refusal_gives_the_default_remedy(tmp_path: Path) -> None:
    refusal = multi_label_refusal(tmp_path / "labels.npz", "label_class_names")

    assert "Read it through a labels source with `behavior`." in str(refusal)


@pytest.mark.parametrize("label_format", ["segments_v1", "individual_pair_v1", ""])
def test_the_refusal_passes_another_format(label_format: str) -> None:
    refuse_multi_label(label_format, "labels.npz", "load_labels_auto", "Set behavior.")


# --- the test helpers ----------------------------------------------------------


def test_the_helper_files_the_file_under_its_entry_with_an_index_row(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds", save=False, ensure_roots=False)

    path = add_multi_label_labels(
        ds, "g", "s", [(0, 1, 0, 2, 4)], [(0, 1, 0, 0, 8)], names=NAMES
    )

    loaded = MultiLabelFile.from_npz(path)
    assert (loaded.group, loaded.sequence) == ("g", "s")
    assert loaded.label_names.tolist() == list(NAMES)


def test_a_multi_label_file_is_detected_and_is_not_a_source_format(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    path = add_multi_label_labels(
        ds, "g", "s1", [(0, 1, 0, 2, 4)], [(0, 1, 0, 0, 10)], names=("attack",)
    )

    with np.load(path, allow_pickle=False) as npz:
        assert detect_label_format(npz) == "multi_label_v1"
    assert "multi_label_v1" not in registered_label_formats()
    assert "calms21_npy" in registered_label_formats()


def test_the_frame_count_is_one_past_the_last_scored_frame(tmp_path: Path) -> None:
    path = _grid(
        tmp_path / "f.npz",
        [(0, 1, 0, 2, 4)],
        [(0, 1, 0, 0, 12), (0, 1, 1, 0, 30), (0, 1, 2, 0, 20)],
    )

    assert MultiLabelFile.from_npz(path).n_frames == 30


def test_a_file_that_scores_nothing_has_no_frames(tmp_path: Path) -> None:
    path = _grid(tmp_path / "f.npz", [], [])

    assert MultiLabelFile.from_npz(path).n_frames == 0
