"""The row families and the appliers that apply one record kind to a frame."""

from __future__ import annotations

import io
from dataclasses import dataclass
from collections.abc import Callable, Mapping
from importlib import import_module
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.media.facts_columns import MEDIA_INDEX_COLUMNS
from mosaic.core.pipeline.index_commit import read_index_frame
from mosaic.core.pipeline.index_csv import IndexCSV, RunIndexRowBase, family_index
from mosaic.core.pipeline.media_frame import link_media_cell, merge_media_rows
from mosaic.core.pipeline.media_index import media_row_cells
from mosaic.core.pipeline.raw_companions import CompanionRecord, companions_of
from mosaic.core.pipeline.row_families import (
    CORE_ROW_MODULES,
    LeftOut,
    RowFamily,
    apply_append,
    apply_finish,
    apply_raw_digests,
    PendingFinish,
    apply_records,
    apply_records_finishing,
    apply_update_cells,
    cell_text,
    colliding_entries,
    drop_entries,
    entry_rows,
    family_of,
    output_family,
    post_commit_hook,
    register_post_commit,
    register_row_family,
    registered_families,
    row_family,
    without_collisions,
)
from mosaic.core.pipeline.rows_file import (
    Append,
    DropEntries,
    FeatureParams,
    Finish,
    IndexMutation,
    MediaLink,
    MediaRows,
    RawDigests,
    Replace,
    RowsFileCorrupt,
    UpdateCells,
    VariantCorrection,
    VariantParams,
    csv_text,
    row_cells,
)
from mosaic.core.pipeline.tracks_index import TRACKS_FAMILY
from mosaic.core.pipeline.tracks_raw_index import TRACKS_RAW_FAMILY
from mosaic.core.scope import Scope
from tests.helpers import (
    CHECKED_INDEX,
    RAW_STAMP,
    checked_append,
    entry_append,
    raw_frame,
    raw_row_cells,
)


@dataclass(frozen=True, slots=True)
class MeasuredRow(RunIndexRowBase):
    group: str = ""
    sequence: str = ""
    camera: str = ""
    label: str = ""
    count: int = 0
    ratio: float = 0.0


FAMILY = register_row_family(
    MeasuredRow,
    dedup_keys=["run_id", "group", "sequence", "camera"],
    per_entry=True,
    per_camera=True,
)


def _row(
    run_id: str,
    group: str,
    sequence: str,
    *,
    camera: str = "",
    label: str = "",
    count: int = 0,
    ratio: float = 0.0,
) -> MeasuredRow:
    return MeasuredRow(
        abs_path=Path(f"{group}_{sequence}.parquet"),
        run_id=run_id,
        group=group,
        sequence=sequence,
        camera=camera,
        label=label,
        count=count,
        ratio=ratio,
    )


def _index(tmp_path: Path, rows: list[MeasuredRow]) -> IndexCSV[MeasuredRow]:
    index = family_index(tmp_path / "index.csv", FAMILY)
    if rows:
        index.append(rows)
    return index


def _text(index: IndexCSV[MeasuredRow]) -> pd.DataFrame:
    return read_index_frame(index.path)


def _applied_text(frame: pd.DataFrame) -> str:
    return csv_text(frame)


class TestRegistry:
    def test_a_family_is_found_by_the_name_of_its_row_class(self) -> None:
        assert row_family("MeasuredRow") is FAMILY
        assert FAMILY.dedup_keys == ("run_id", "group", "sequence", "camera")

    def test_an_unknown_family_is_a_corrupt_record(self) -> None:
        with pytest.raises(RowsFileCorrupt, match="NoSuchRow"):
            _ = row_family("NoSuchRow")

    def test_another_class_of_the_same_name_is_refused(self) -> None:
        @dataclass(frozen=True, slots=True)
        class MeasuredRow(RunIndexRowBase):
            extra: str = ""

        with pytest.raises(ValueError, match="MeasuredRow"):
            _ = register_row_family(MeasuredRow, per_entry=False, per_camera=False)
        assert row_family("MeasuredRow") is FAMILY

    def test_a_family_with_an_output_and_no_dedup_keys_is_refused(self) -> None:
        @dataclass(frozen=True, slots=True)
        class OutputWithoutKeysRow(RunIndexRowBase):
            output_digest: str = ""

        with pytest.raises(ValueError, match="OutputWithoutKeysRow.*dedup_keys"):
            _ = register_row_family(
                OutputWithoutKeysRow,
                per_entry=False,
                per_camera=False,
                output_column="abs_path",
            )

    def test_the_same_class_registered_again_replaces_its_family(self) -> None:
        @dataclass(frozen=True, slots=True)
        class ReplacedRow(RunIndexRowBase):
            pass

        first = register_row_family(ReplacedRow, per_entry=False, per_camera=False)
        again = register_row_family(
            ReplacedRow, dedup_keys=["run_id"], per_entry=False, per_camera=False
        )
        assert again is not first
        assert row_family("ReplacedRow") is again
        assert again.dedup_keys == ("run_id",)

    def test_a_hook_is_kept_on_the_registered_family(self) -> None:
        calls: list[tuple[Path, Path, str]] = []

        def hook(dataset_dir: Path, index_path: Path, run_id: str) -> None:
            calls.append((dataset_dir, index_path, run_id))

        @dataclass(frozen=True, slots=True)
        class HookedRow(RunIndexRowBase):
            pass

        _ = register_row_family(HookedRow, per_entry=False, per_camera=False)
        register_post_commit(HookedRow, hook)

        found = row_family("HookedRow")
        assert found.post_commit is hook
        hook(Path("d"), Path("i"), "r")
        assert calls == [(Path("d"), Path("i"), "r")]

    def test_a_hook_for_an_unregistered_class_is_refused(self) -> None:
        @dataclass(frozen=True, slots=True)
        class LooseRow(RunIndexRowBase):
            pass

        def hook(dataset_dir: Path, index_path: Path, run_id: str) -> None:
            pass

        with pytest.raises(ValueError, match="LooseRow"):
            register_post_commit(LooseRow, hook)

    def test_a_hook_for_another_class_of_a_registered_name_is_refused(self) -> None:
        @dataclass(frozen=True, slots=True)
        class MeasuredRow(RunIndexRowBase):
            extra: str = ""

        def hook(dataset_dir: Path, index_path: Path, run_id: str) -> None:
            pass

        with pytest.raises(ValueError, match="MeasuredRow"):
            register_post_commit(MeasuredRow, hook)
        assert row_family("MeasuredRow").post_commit is None

    def test_the_family_of_a_class_is_typed_by_the_class(self) -> None:
        found = family_of(MeasuredRow)

        assert found.row_cls is MeasuredRow
        assert found.dedup_keys == FAMILY.dedup_keys

    def test_the_family_of_another_class_of_a_registered_name_is_refused(self) -> None:
        @dataclass(frozen=True, slots=True)
        class MeasuredRow(RunIndexRowBase):
            extra: str = ""

        with pytest.raises(ValueError, match="MeasuredRow"):
            _ = family_of(MeasuredRow)


_MODULES_AND_FAMILIES = [
    ("mosaic.core.pipeline.index", "FeatureIndexRow"),
    ("mosaic.core.pipeline.tracks_index", "TracksIndexRow"),
    ("mosaic.core.pipeline.labels_index", "LabelsIndexRow"),
    ("mosaic.core.pipeline.label_series_index", "LabelSeriesIndexRow"),
    ("mosaic.core.pipeline.preprocess_index", "MediaVariantRow"),
    ("mosaic.core.pipeline.sequence_index", "SequenceIndexRow"),
    ("mosaic.core.pipeline.sequence_index", "SequenceLabelRow"),
    ("mosaic.core.pipeline.arena_index", "ArenaLayoutRow"),
    ("mosaic.core.pipeline.camera_index", "CameraFileRow"),
    ("mosaic.core.pipeline.clock_index", "ClockRow"),
]


@pytest.mark.parametrize(("module", "name"), _MODULES_AND_FAMILIES)
def test_a_row_module_registers_the_family_of_each_row_class_it_indexes(
    module: str, name: str
) -> None:
    _ = import_module(module)

    family = row_family(name)

    assert family.name == name
    assert family.dedup_keys


_CORE_JUDGING = [
    ("FeatureIndexRow", True, False),
    ("TracksIndexRow", True, False),
    ("LabelsIndexRow", True, False),
    ("LabelSeriesIndexRow", False, False),
    ("MediaVariantRow", True, True),
    ("SequenceIndexRow", False, False),
    ("SequenceLabelRow", False, False),
    ("ArenaLayoutRow", False, False),
    ("CameraFileRow", False, False),
    ("ClockRow", False, False),
    ("TracksRawRow", False, False),
]


@pytest.mark.parametrize(("name", "per_entry", "per_camera"), _CORE_JUDGING)
def test_a_core_family_declares_whether_it_owes_a_row_per_entry_and_camera(
    name: str, per_entry: bool, per_camera: bool
) -> None:
    for module in CORE_ROW_MODULES:
        _ = import_module(module)

    family = row_family(name)

    assert (family.per_entry, family.per_camera) == (per_entry, per_camera)


class TestJudging:
    def test_a_family_registers_the_judging_it_declares(self) -> None:
        @dataclass(frozen=True, slots=True)
        class JudgedRow(RunIndexRowBase):
            group: str = ""
            sequence: str = ""
            camera: str = ""

        family = register_row_family(
            JudgedRow,
            dedup_keys=["run_id", "group", "sequence", "camera"],
            per_entry=True,
            per_camera=True,
        )

        assert (family.per_entry, family.per_camera) == (True, True)
        assert row_family("JudgedRow") is family

    def test_the_family_of_a_class_keeps_its_judging(self) -> None:
        @dataclass(frozen=True, slots=True)
        class KeptJudgingRow(RunIndexRowBase):
            group: str = ""
            sequence: str = ""

        _ = register_row_family(
            KeptJudgingRow,
            dedup_keys=["run_id", "group", "sequence"],
            per_entry=True,
            per_camera=False,
        )

        family = family_of(KeptJudgingRow)

        assert (family.per_entry, family.per_camera) == (True, False)

    def test_a_hook_registered_for_a_family_keeps_its_judging(self) -> None:
        @dataclass(frozen=True, slots=True)
        class HookedJudgingRow(RunIndexRowBase):
            group: str = ""
            sequence: str = ""

        _ = register_row_family(
            HookedJudgingRow,
            dedup_keys=["run_id", "group", "sequence"],
            per_entry=True,
            per_camera=False,
        )
        register_post_commit(HookedJudgingRow, lambda _ds, _index, _run: None)

        family = row_family("HookedJudgingRow")

        assert family.post_commit is not None
        assert (family.per_entry, family.per_camera) == (True, False)

    def test_registered_families_lists_each_family_once_by_name(self) -> None:
        _ = import_module("mosaic.core.pipeline.index")

        names = [family.name for family in registered_families()]

        assert names == sorted(set(names))
        assert "FeatureIndexRow" in names


class TestAppend:
    def _both(
        self, tmp_path: Path, base: list[MeasuredRow], new: list[MeasuredRow]
    ) -> tuple[str, str]:
        """The bytes written in place, and the bytes the applier gives for its cells.

        The base file holds the cells of *base* as text, so a column the cells
        type as integers is an integer column when the file is read, as it is in
        an index written by an earlier process.
        """
        path = tmp_path / "index.csv"
        path.write_text(csv_text(pd.DataFrame(row_cells(base), dtype=object)))
        before = read_index_frame(path)
        family_index(path, FAMILY).append(new)
        in_place = path.read_text()
        applied = apply_append(FAMILY, before, row_cells(new))
        return in_place, _applied_text(applied)

    def test_it_equals_the_append_of_the_index(self, tmp_path: Path) -> None:
        in_place, applied = self._both(
            tmp_path,
            [_row("r1", "g", "a", count=1, ratio=0.5)],
            [_row("r1", "g", "b", count=2, ratio=0.25)],
        )

        assert applied == in_place

    def test_it_replaces_the_row_of_a_dedup_key(self, tmp_path: Path) -> None:
        in_place, applied = self._both(
            tmp_path,
            [_row("r1", "g", "a", count=1), _row("r1", "g", "b", count=2)],
            [_row("r1", "g", "a", count=9, label="again")],
        )

        assert applied == in_place
        assert applied.count("g_a.parquet") == 1
        assert ",again," in applied

    def test_it_keeps_a_row_whose_key_differs(self, tmp_path: Path) -> None:
        _, applied = self._both(
            tmp_path,
            [_row("r1", "g", "a"), _row("r2", "g", "a")],
            [_row("r1", "g", "a", label="new")],
        )

        assert applied.count("g,a") == 2

    def test_it_keeps_a_string_cell_that_looks_like_a_number(
        self, tmp_path: Path
    ) -> None:
        in_place, applied = self._both(
            tmp_path,
            [_row("r1", "007", "001", label="0.10")],
            [_row("r1", "007", "002", label="0123456789")],
        )

        assert applied == in_place
        assert "007,001" in applied
        assert ",0.10," in applied
        assert ",0123456789," in applied

    def test_an_integer_cell_over_a_float_column_is_written_as_a_float(
        self, tmp_path: Path
    ) -> None:
        base = [_row("r1", "g", "a", ratio=1.5)]
        new = [_row("r1", "g", "b", ratio=3)]
        assert row_cells(new)[0]["ratio"] == "3"

        in_place, applied = self._both(tmp_path, base, new)

        assert applied == in_place
        assert ",3.0\n" in applied
        assert ",1.5\n" in applied

    def test_a_float_cell_over_an_integer_column_widens_the_integers(
        self, tmp_path: Path
    ) -> None:
        base = [_row("r1", "g", "a", ratio=3)]
        new = [_row("r1", "g", "b", ratio=1.5)]

        in_place, applied = self._both(tmp_path, base, new)

        assert applied == in_place
        assert ",3.0\n" in applied
        assert ",1.5\n" in applied

    def test_an_integer_cell_over_an_integer_column_stays_an_integer(
        self, tmp_path: Path
    ) -> None:
        base = [_row("r1", "g", "a", ratio=3)]
        new = [_row("r1", "g", "b", ratio=4)]

        in_place, applied = self._both(tmp_path, base, new)

        assert applied == in_place
        assert ",3\n" in applied
        assert ",4\n" in applied

    def test_a_row_of_an_index_that_is_absent_applies_without_error(
        self, tmp_path: Path
    ) -> None:
        new = [_row("r1", "g", "a", count=1, ratio=0.5)]
        absent = family_index(tmp_path / "absent.csv", FAMILY)
        assert not absent.path.exists()

        applied = apply_append(FAMILY, pd.DataFrame(), row_cells(new))
        absent.append(new)

        assert _applied_text(applied) == absent.path.read_text()

    def test_no_cells_leave_the_rows(self, tmp_path: Path) -> None:
        index = _index(tmp_path, [_row("r1", "g", "a")])
        before = _text(index)

        applied = apply_append(FAMILY, before, [])

        assert _applied_text(applied) == index.path.read_text()

    def test_a_column_added_since_the_file_was_written_is_adopted(
        self, tmp_path: Path
    ) -> None:
        @dataclass(frozen=True, slots=True)
        class GrownRow(RunIndexRowBase):
            group: str = ""
            sequence: str = ""
            added: str = ""

        def adopt(frame: pd.DataFrame) -> pd.DataFrame:
            frame = frame.copy()
            if "added" not in frame.columns:
                frame["added"] = "legacy"
            return frame

        family = register_row_family(
            GrownRow,
            dedup_keys=["run_id", "group", "sequence"],
            adopt=adopt,
            per_entry=True,
            per_camera=False,
        )
        narrow = pd.DataFrame(
            {
                "abs_path": ["a.parquet"],
                "run_id": ["r1"],
                "started_at": ["t0"],
                "finished_at": [""],
                "group": ["g"],
                "sequence": ["a"],
            }
        )
        new = [
            GrownRow(abs_path=Path("b.parquet"), run_id="r1", group="g", sequence="b")
        ]
        path = tmp_path / "grown.csv"
        path.write_text(csv_text(narrow))
        index = family_index(path, family)

        applied = apply_append(family, read_index_frame(path), row_cells(new))
        index.append(new)

        assert _applied_text(applied) == path.read_text()
        assert "legacy" in path.read_text()


class TestDropEntries:
    def _four(self, tmp_path: Path) -> IndexCSV[MeasuredRow]:
        return _index(
            tmp_path,
            [
                _row("r1", "g", "a", label="keep"),
                _row("r1", "g", "b", label="gone"),
                _row("r2", "g", "b", label="other-run"),
                _row("r1", "h", "a", camera="c1", label="cam"),
            ],
        )

    def test_it_drops_the_entries_of_one_run(self, tmp_path: Path) -> None:
        index = self._four(tmp_path)

        applied = drop_entries(FAMILY, _text(index), [("g", "b")], "r1")

        assert applied.frame is not None
        kept = _applied_text(applied.frame)
        assert "gone" not in kept
        assert "other-run" in kept
        assert list(applied.value["label"]) == ["gone"]

    def test_it_drops_the_entries_of_every_run_without_a_run_id(
        self, tmp_path: Path
    ) -> None:
        index = self._four(tmp_path)

        applied = drop_entries(FAMILY, _text(index), [("g", "b")], None)

        assert applied.frame is not None
        kept = _applied_text(applied.frame)
        assert "gone" not in kept
        assert "other-run" not in kept
        assert "keep" in kept

    def test_an_entry_with_a_camera_drops_that_camera_alone(
        self, tmp_path: Path
    ) -> None:
        index = _index(
            tmp_path,
            [
                _row("r1", "g", "a", camera="c1", label="one"),
                _row("r1", "g", "a", camera="c2", label="two"),
            ],
        )

        applied = drop_entries(FAMILY, _text(index), [("g", "a", "c1")], "r1")

        assert applied.frame is not None
        kept = _applied_text(applied.frame)
        assert "one" not in kept
        assert "two" in kept

    def test_nothing_to_drop_leaves_the_rows(self, tmp_path: Path) -> None:
        index = self._four(tmp_path)

        applied = drop_entries(FAMILY, _text(index), [("nope", "x")], "r1")

        assert applied.frame is None
        assert applied.value.empty

    def test_it_equals_the_drop_of_the_index(self, tmp_path: Path) -> None:
        index = self._four(tmp_path)
        before = _text(index)

        _ = index.drop_entries(scope=Scope(entries=[("g", "b")]), run_id="r1")

        applied = drop_entries(FAMILY, before, [("g", "b")], "r1")
        assert applied.frame is not None
        assert _applied_text(applied.frame) == index.path.read_text()

    def test_the_bytes_that_remain_are_the_rows_that_were_not_dropped(
        self, tmp_path: Path
    ) -> None:
        index = _index(
            tmp_path,
            [_row("r1", "g", "a", label="0.10"), _row("r1", "g", "b")],
        )
        before = index.path.read_text().splitlines()

        applied = drop_entries(FAMILY, _text(index), [("g", "b")], "r1")

        assert applied.frame is not None
        assert _applied_text(applied.frame).splitlines() == before[:2]


class TestUpdateCells:
    def test_it_sets_the_cells_of_one_run(self, tmp_path: Path) -> None:
        index = _index(
            tmp_path,
            [_row("r1", "g", "a", label="x"), _row("r2", "g", "a", label="y")],
        )

        applied = apply_update_cells(FAMILY, _text(index), "r1", {"label": "set"})

        assert applied.value == 1
        assert applied.frame is not None
        lines = _applied_text(applied.frame).splitlines()
        assert ",set," in lines[1]
        assert lines[2] == index.path.read_text().splitlines()[2]

    def test_it_equals_the_update_of_the_index(self, tmp_path: Path) -> None:
        index = _index(tmp_path, [_row("r1", "g", "a"), _row("r2", "g", "a")])
        before = _text(index)

        _ = index.update_cells("r1", {"label": "set"})

        applied = apply_update_cells(FAMILY, before, "r1", {"label": "set"})
        assert applied.frame is not None
        assert _applied_text(applied.frame) == index.path.read_text()

    def test_an_unknown_column_is_refused(self, tmp_path: Path) -> None:
        index = _index(tmp_path, [_row("r1", "g", "a")])

        with pytest.raises(ValueError, match="no_such_column"):
            _ = apply_update_cells(FAMILY, _text(index), "r1", {"no_such_column": "x"})

    def test_an_unknown_column_of_an_index_names_its_file(self, tmp_path: Path) -> None:
        index = _index(tmp_path, [_row("r1", "g", "a")])

        with pytest.raises(ValueError, match="no_such_column") as raised:
            _ = index.update_cells("r1", {"no_such_column": "x"})

        assert str(index.path) in str(raised.value)

    def test_an_unknown_column_of_an_entry_update_names_its_file(
        self, tmp_path: Path
    ) -> None:
        index = _index(tmp_path, [_row("r1", "g", "a")])

        with pytest.raises(ValueError, match="no_such_column") as raised:
            _ = index.update_entry_cells("r1", {("g", "a"): {"no_such_column": "x"}})

        assert str(index.path) in str(raised.value)

    def test_a_run_with_no_rows_changes_nothing(self, tmp_path: Path) -> None:
        index = _index(tmp_path, [_row("r1", "g", "a")])

        applied = apply_update_cells(FAMILY, _text(index), "r9", {"label": "set"})

        assert applied.frame is None
        assert applied.value == 0


class TestFinish:
    def _two_entries(self, tmp_path: Path) -> IndexCSV[MeasuredRow]:
        return _index(
            tmp_path, [_row("r1", "g", "a"), _row("r1", "g", "b"), _row("r2", "g", "a")]
        )

    def test_it_stamps_the_given_time_on_the_rows_of_the_entries(
        self, tmp_path: Path
    ) -> None:
        index = self._two_entries(tmp_path)

        applied = apply_finish(
            FAMILY,
            _text(index),
            "r1",
            [("g", "a"), ("g", "b")],
            "2026-01-02T03:04:05+00:00",
        )

        assert applied.value is True
        assert applied.frame is not None
        stamped = _applied_text(applied.frame).splitlines()
        assert stamped[1].endswith("2026-01-02T03:04:05+00:00,g,a,,,0,0.0")
        assert stamped[2].endswith("2026-01-02T03:04:05+00:00,g,b,,,0,0.0")
        assert "2026-01-02" not in stamped[3]

    def test_it_waits_while_an_entry_has_no_row(self, tmp_path: Path) -> None:
        index = self._two_entries(tmp_path)

        applied = apply_finish(
            FAMILY, _text(index), "r1", [("g", "a"), ("g", "c")], "2026-01-02"
        )

        assert applied.value is False
        assert applied.frame is None

    def test_it_stamps_every_unfinished_row_of_a_run_without_entries(
        self, tmp_path: Path
    ) -> None:
        index = self._two_entries(tmp_path)
        before = _text(index)

        _ = index.mark_finished("r1")
        stamped_at = pd.read_csv(index.path, dtype=str)["finished_at"].iloc[0]

        applied = apply_finish(FAMILY, before, "r1", None, str(stamped_at))
        assert applied.frame is not None
        assert _applied_text(applied.frame) == index.path.read_text()

    def test_a_row_already_finished_keeps_its_time(self, tmp_path: Path) -> None:
        index = self._two_entries(tmp_path)
        first = apply_finish(
            FAMILY, _text(index), "r1", [("g", "a")], "2026-01-01T00:00:00+00:00"
        )
        assert first.frame is not None

        second = apply_finish(
            FAMILY,
            first.frame,
            "r1",
            [("g", "a"), ("g", "b")],
            "2026-02-02T00:00:00+00:00",
        )

        assert second.frame is not None
        lines = _applied_text(second.frame).splitlines()
        assert "2026-01-01T00:00:00+00:00" in lines[1]
        assert "2026-02-02T00:00:00+00:00" in lines[2]

    def test_the_time_is_the_one_given_not_the_current_time(
        self, tmp_path: Path
    ) -> None:
        index = self._two_entries(tmp_path)

        applied = apply_finish(
            FAMILY, _text(index), "r1", [("g", "a")], "1999-12-31T23:59:59+00:00"
        )

        assert applied.frame is not None
        assert "1999-12-31T23:59:59+00:00" in _applied_text(applied.frame)

    def test_an_entry_of_an_index_with_no_rows_is_not_covered(self) -> None:
        applied = apply_finish(FAMILY, pd.DataFrame(), "r1", [("g", "a")], "t")

        assert applied.frame is None
        assert applied.value is False


class TestApplyRecordsFinishing:
    def _finish(self, entries: list[tuple[str, ...]] | None) -> Finish:
        return Finish(
            "index.csv",
            "MeasuredRow",
            "r1",
            None if entries is None else tuple(entries),
            "T",
        )

    def _append(self, *sequences: str) -> Append:
        rows = [_row("r1", "g", sequence) for sequence in sequences]
        return Append("index.csv", "MeasuredRow", tuple(row_cells(rows)))

    def test_a_finish_that_the_rows_cover_stamps_them_and_waits_for_nothing(
        self,
    ) -> None:
        done = apply_records_finishing(
            pd.DataFrame(),
            [self._append("a", "b"), self._finish([("g", "a"), ("g", "b")])],
        )

        assert done.pending == ()
        assert list(done.frame["finished_at"]) == ["T", "T"]

    def test_a_finish_before_the_rows_of_its_entries_stamps_them_at_the_end(
        self,
    ) -> None:
        done = apply_records_finishing(
            pd.DataFrame(),
            [
                self._append("a"),
                self._finish([("g", "a"), ("g", "b")]),
                self._append("b"),
            ],
        )

        assert done.pending == ()
        assert list(done.frame["finished_at"]) == ["T", "T"]

    def test_a_finish_with_an_entry_unrowed_stamps_nothing_and_is_pending(self) -> None:
        done = apply_records_finishing(
            pd.DataFrame(), [self._append("a"), self._finish([("g", "a"), ("g", "b")])]
        )

        assert list(done.frame["finished_at"]) == [""]
        assert done.pending == (PendingFinish("r1", (("g", "a"), ("g", "b")), "T"),)

    def test_a_pending_finish_stamps_the_rows_that_arrive_and_is_dropped(self) -> None:
        waiting = PendingFinish("r1", (("g", "a"), ("g", "b")), "T")
        first = apply_records_finishing(pd.DataFrame(), [self._append("a")])

        done = apply_records_finishing(first.frame, [self._append("b")], [waiting])

        assert done.pending == ()
        assert list(done.frame["finished_at"]) == ["T", "T"]

    def test_the_same_finish_recorded_twice_waits_once(self) -> None:
        done = apply_records_finishing(
            pd.DataFrame(),
            [self._finish([("g", "a")]), self._finish([("g", "a")])],
        )

        assert done.pending == (PendingFinish("r1", (("g", "a"),), "T"),)

    def test_a_drop_of_the_last_row_of_the_run_removes_the_finish(self) -> None:
        waiting = PendingFinish("r1", (("g", "a"), ("g", "b")), "T")
        base = apply_records_finishing(pd.DataFrame(), [self._append("a")]).frame

        done = apply_records_finishing(
            base,
            [DropEntries("index.csv", "MeasuredRow", (("g", "a"),), "r1")],
            [waiting],
        )

        assert done.pending == ()

    def test_a_drop_from_a_frame_with_no_row_of_the_run_leaves_the_finish(self) -> None:
        waiting = PendingFinish("r1", (("g", "a"), ("g", "b")), "T")

        done = apply_records_finishing(
            pd.DataFrame(),
            [DropEntries("index.csv", "MeasuredRow", (("g", "a"),), "r1")],
            [waiting],
        )

        assert done.pending == (waiting,)

    def test_a_drop_of_another_runs_rows_leaves_a_finish_whose_run_has_no_rows(
        self,
    ) -> None:
        waiting = PendingFinish("r1", (("g", "a"),), "T")
        base = apply_records_finishing(pd.DataFrame(), [self._other_run_append()]).frame

        done = apply_records_finishing(
            base,
            [DropEntries("index.csv", "MeasuredRow", (("g", "a"),), None)],
            [waiting],
        )

        assert done.pending == (waiting,)

    def test_a_whole_file_write_over_other_runs_leaves_a_finish_whose_run_has_no_rows(
        self,
    ) -> None:
        waiting = PendingFinish("r1", (("g", "a"),), "T")
        base = apply_records_finishing(pd.DataFrame(), [self._other_run_append()]).frame

        done = apply_records_finishing(
            base, [Replace.of_frame("index.csv", base)], [waiting]
        )

        assert done.pending == (waiting,)

    def test_a_whole_file_write_that_removes_the_last_row_of_the_run_discards_the_finish(
        self,
    ) -> None:
        waiting = PendingFinish("r1", (("g", "a"), ("g", "b")), "T")
        base = apply_records_finishing(pd.DataFrame(), [self._append("a")]).frame

        done = apply_records_finishing(
            base, [Replace.of_frame("index.csv", base.iloc[0:0])], [waiting]
        )

        assert done.pending == ()

    def test_a_drop_of_rows_that_the_same_records_appended_discards_the_finish(
        self,
    ) -> None:
        waiting = PendingFinish("r1", (("g", "a"), ("g", "b")), "T")

        done = apply_records_finishing(
            pd.DataFrame(),
            [
                self._append("a"),
                DropEntries("index.csv", "MeasuredRow", (("g", "a"),), "r1"),
            ],
            [waiting],
        )

        assert done.pending == ()

    def _other_run_append(self) -> Append:
        rows = [_row("r2", "g", "a")]
        return Append("index.csv", "MeasuredRow", tuple(row_cells(rows)))

    def test_a_drop_that_leaves_rows_of_the_run_keeps_the_finish(self) -> None:
        waiting = PendingFinish("r1", (("g", "a"), ("g", "c")), "T")
        base = apply_records_finishing(pd.DataFrame(), [self._append("a", "b")]).frame

        done = apply_records_finishing(
            base,
            [DropEntries("index.csv", "MeasuredRow", (("g", "a"),), "r1")],
            [waiting],
        )

        assert done.pending == (waiting,)

    def test_a_drop_of_every_row_of_the_run_discards_the_finish(self) -> None:
        waiting = PendingFinish("r1", (("g", "a"), ("g", "c")), "T")
        base = apply_records_finishing(pd.DataFrame(), [self._append("a")]).frame

        done = apply_records_finishing(
            base,
            [DropEntries("index.csv", "MeasuredRow", (("g", "a"),), "r1")],
            [waiting],
        )

        assert done.pending == ()

    def test_a_drop_from_another_run_leaves_the_finish(self) -> None:
        waiting = PendingFinish("r1", (("g", "a"),), "T")

        done = apply_records_finishing(
            pd.DataFrame(),
            [DropEntries("index.csv", "MeasuredRow", (("g", "a"),), "r2")],
            [waiting],
        )

        assert done.pending == (waiting,)

    def test_the_rows_it_is_given_are_not_changed(self, tmp_path: Path) -> None:
        index = _index(tmp_path, [_row("r1", "g", "a")])
        base = _text(index)
        before = base.copy()

        _ = apply_records_finishing(base, [self._finish(None)])

        pd.testing.assert_frame_equal(base, before)


class TestKeyCollisions:
    def test_a_new_entry_whose_key_a_held_entry_of_another_run_names_loses_alone(
        self,
    ) -> None:
        found = colliding_entries({("r", ("", "a__b"))}, {("s", ("a", "b"))})

        assert found.lost == {("s", ("a", "b"))}
        assert found.removed == frozenset()

    def test_a_new_entry_whose_key_a_held_entry_of_its_run_names_loses_with_it(
        self,
    ) -> None:
        found = colliding_entries({("r", ("", "a__b"))}, {("r", ("a", "b"))})

        assert found.lost == {("r", ("a", "b"))}
        assert found.removed == {("r", ("", "a__b"))}

    def test_a_held_entry_of_another_run_stays_while_one_of_the_same_run_goes(
        self,
    ) -> None:
        held = {("r", ("", "a__b")), ("s", ("", "a__b"))}

        found = colliding_entries(held, {("r", ("a", "b"))})

        assert found.lost == {("r", ("a", "b"))}
        assert found.removed == {("r", ("", "a__b"))}

    def test_two_new_entries_that_share_a_key_both_lose_and_remove_nothing(
        self,
    ) -> None:
        found = colliding_entries(set(), {("r", ("", "a__b")), ("r", ("a", "b"))})

        assert found.lost == {("r", ("", "a__b")), ("r", ("a", "b"))}
        assert found.removed == frozenset()

    def test_a_held_entry_appended_again_is_not_new(self) -> None:
        found = colliding_entries({("r", ("a", "b"))}, {("s", ("a", "b"))})

        assert found.lost == frozenset()
        assert found.removed == frozenset()

    def test_the_rows_of_a_losing_entry_are_left_out_of_the_records(self) -> None:
        records = [
            checked_append([("", "a__b")]),
            checked_append([("a", "b"), ("z", "y")]),
        ]

        decided = without_collisions(set(), records)

        assert decided.left_out == (
            LeftOut("r", ("", "a__b")),
            LeftOut("r", ("a", "b")),
        )
        assert decided.removed == frozenset()
        assert [
            [row["sequence"] for row in record.cells]
            for record in decided.records
            if isinstance(record, Append)
        ] == [["y"]]

    def test_a_held_row_of_the_same_run_is_dropped_by_a_record_before_the_appends(
        self,
    ) -> None:
        decided = without_collisions(
            {("r", ("", "a__b"))}, [checked_append([("a", "b"), ("z", "y")])]
        )

        assert decided.left_out == (
            LeftOut("r", ("", "a__b")),
            LeftOut("r", ("a", "b")),
        )
        assert decided.removed == {("r", ("", "a__b"))}
        assert decided.records[0] == DropEntries(
            CHECKED_INDEX, "CheckedRow", (("", "a__b"),), "r"
        )
        assert [
            [row["sequence"] for row in record.cells]
            for record in decided.records
            if isinstance(record, Append)
        ] == [["y"]]

    def test_an_append_of_a_family_that_does_not_check_keys_is_kept_whole(self) -> None:
        records = [entry_append([("", "a__b")]), entry_append([("a", "b")])]

        decided = without_collisions(set(), records)

        assert decided.records == records
        assert decided.left_out == ()

    def test_applying_records_reports_the_entries_it_left_out(self) -> None:
        done = apply_records_finishing(
            pd.DataFrame(),
            [checked_append([("", "a__b")]), checked_append([("a", "b")])],
        )

        assert len(done.frame) == 0
        assert done.left_out == (
            LeftOut("r", ("", "a__b")),
            LeftOut("r", ("a", "b")),
        )

    def test_applying_records_removes_the_held_row_of_the_same_run(self) -> None:
        base = apply_records_finishing(
            pd.DataFrame(), [checked_append([("", "a__b"), ("z", "y")])]
        ).frame

        done = apply_records_finishing(base, [checked_append([("a", "b")])])

        assert list(done.frame["sequence"]) == ["y"]
        assert done.left_out == (
            LeftOut("r", ("", "a__b")),
            LeftOut("r", ("a", "b")),
        )

    def test_applying_records_keeps_the_held_row_of_another_run(self) -> None:
        base = apply_records_finishing(
            pd.DataFrame(), [checked_append([("", "a__b")])]
        ).frame

        done = apply_records_finishing(base, [checked_append([("a", "b")], run_id="s")])

        assert list(done.frame["group"]) == [""]
        assert done.left_out == (LeftOut("s", ("a", "b")),)


class TestPostCommitHook:
    def test_a_family_without_a_hook_gives_none(self) -> None:
        assert post_commit_hook("MeasuredRow") is None

    def test_an_unregistered_family_is_refused(self) -> None:
        with pytest.raises(RowsFileCorrupt, match="NoSuchRow"):
            _ = post_commit_hook("NoSuchRow")


class TestApplyRecords:
    def test_records_in_order_equal_the_mutators_called_in_that_order(
        self, tmp_path: Path
    ) -> None:
        base = [_row("r1", "g", "a", count=1), _row("r2", "g", "a", count=2)]
        added = [
            _row("r1", "g", "b", count=3, ratio=2),
            _row("r1", "g", "c", count=4, ratio=0.5),
        ]
        index = _index(tmp_path, base)
        before = _text(index)

        index.append(added)
        _ = index.drop_entries(scope=Scope(entries=[("g", "c")]), run_id="r1")
        _ = index.update_cells("r1", {"label": "tagged"})
        stamped_at = "2026-03-04T05:06:07+00:00"
        mutated = apply_finish(
            FAMILY, _text(index), "r1", [("g", "a"), ("g", "b")], stamped_at
        ).frame
        assert mutated is not None
        expected = _applied_text(mutated)

        records: list[IndexMutation] = [
            Append("index.csv", "MeasuredRow", tuple(row_cells(added))),
            DropEntries("index.csv", "MeasuredRow", (("g", "c"),), "r1"),
            UpdateCells("index.csv", "MeasuredRow", "r1", {"label": "tagged"}),
            Finish(
                "index.csv", "MeasuredRow", "r1", (("g", "a"), ("g", "b")), stamped_at
            ),
        ]
        applied = apply_records(before, records)

        assert _applied_text(applied) == expected

    def test_a_drop_after_an_append_removes_the_appended_row(
        self, tmp_path: Path
    ) -> None:
        index = _index(tmp_path, [_row("r1", "g", "a", label="old")])
        added = [_row("r1", "g", "b", label="new")]

        applied = apply_records(
            _text(index),
            [
                Append("index.csv", "MeasuredRow", tuple(row_cells(added))),
                DropEntries("index.csv", "MeasuredRow", (("g", "b"),), "r1"),
            ],
        )

        text = _applied_text(applied)
        assert "old" in text
        assert "new" not in text

    def test_an_append_after_a_drop_keeps_the_appended_row(
        self, tmp_path: Path
    ) -> None:
        index = _index(tmp_path, [_row("r1", "g", "a", label="old")])
        added = [_row("r1", "g", "a", label="new")]

        applied = apply_records(
            _text(index),
            [
                DropEntries("index.csv", "MeasuredRow", (("g", "a"),), "r1"),
                Append("index.csv", "MeasuredRow", tuple(row_cells(added))),
            ],
        )

        text = _applied_text(applied)
        assert "new" in text
        assert "old" not in text

    def test_a_record_that_changes_a_sidecar_leaves_the_rows(
        self, tmp_path: Path
    ) -> None:
        index = _index(tmp_path, [_row("r1", "g", "a")])
        before = _text(index)

        applied = apply_records(before, [FeatureParams("index.csv", "r1", {"k": "v"})])

        assert _applied_text(applied) == index.path.read_text()

    def test_a_record_of_a_tracks_variants_params_file_leaves_the_rows(
        self, tmp_path: Path
    ) -> None:
        index = _index(tmp_path, [_row("r1", "g", "a")])
        before = _text(index)
        records = [
            VariantParams("tracks", "r1", "convert-x", "1", {"k": "v"}, None),
            VariantCorrection("tracks", "r1", 2),
        ]

        applied = apply_records(before, records)

        assert _applied_text(applied) == index.path.read_text()

    def test_a_record_of_an_unknown_kind_is_refused(self, tmp_path: Path) -> None:
        index = _index(tmp_path, [_row("r1", "g", "a")])

        with pytest.raises(TypeError, match="IndexMutation"):
            _ = apply_records(_text(index), [IndexMutation()])

    def test_no_records_leave_the_rows_as_they_were_given(self) -> None:
        frame = pd.DataFrame({"a": ["1"]})

        assert apply_records(frame, []) is frame


class TestFamilyOfAnUnregisteredIndex:
    def test_an_index_builds_its_own_family_from_its_arguments(
        self, tmp_path: Path
    ) -> None:
        index = IndexCSV(tmp_path / "i.csv", MeasuredRow, dedup_keys=["run_id"])

        assert isinstance(index.family, RowFamily)
        assert index.family.name == "MeasuredRow"
        assert index.family.dedup_keys == ("run_id",)
        assert list(index.schema) == list(index.family.schema)


def _media_row(path: str, **cells: object) -> dict[str, object]:
    row: dict[str, object] = {column: "" for column in MEDIA_INDEX_COLUMNS}
    row.update(
        {
            "name": Path(path).name,
            "group": "g",
            "sequence": "s",
            "abs_path": path,
            "size_bytes": 100,
            "width": 640,
            "height": 480,
            "fps": 30.0,
            "frame_count": 90,
            "video_order": 0,
            "video_uuid": f"uuid-{path}",
        }
    )
    row.update(cells)
    return row


def _media_base_text(rows: list[dict[str, object]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=MEDIA_INDEX_COLUMNS)
    return pd.read_csv(io.StringIO(csv_text(frame)), dtype=str, keep_default_na=False)


def _transcode_back_link_oracle(
    base: pd.DataFrame, row: dict[str, object]
) -> pd.DataFrame:
    """The merge `set_back_link` wrote before it shared one with the finalizer."""
    from mosaic.core.pipeline.media_frame import media_frame_from_text

    df = media_frame_from_text(base)
    if not df.empty:
        df = df[df["abs_path"].astype(str) != str(row["abs_path"])]
    new_row = pd.DataFrame([row], columns=MEDIA_INDEX_COLUMNS)
    combined = new_row if df.empty else pd.concat([df, new_row], ignore_index=True)
    return combined[MEDIA_INDEX_COLUMNS]


class TestMediaMerge:
    def test_a_row_replaces_the_row_of_its_file_and_joins_the_end(self) -> None:
        base = _media_base_text(
            [
                _media_row("media/a.mp4", fps=25.0),
                _media_row("media/b.mp4"),
            ]
        )
        row = _media_row("media/a.mp4", fps=24.0, encoder="x264")

        merged = merge_media_rows(base, media_row_cells([row]))

        assert list(merged["abs_path"]) == ["media/b.mp4", "media/a.mp4"]
        assert list(merged["encoder"]) == ["", "x264"]
        assert csv_text(merged) == csv_text(_transcode_back_link_oracle(base, row))

    def test_it_equals_the_merge_the_transcode_writer_made_with_an_integer_over_floats(
        self,
    ) -> None:
        base = _media_base_text([_media_row("media/a.mp4", fps=29.97)])
        row = _media_row("media/b.mp4", fps=30)

        merged = merge_media_rows(base, media_row_cells([row]))

        assert csv_text(merged) == csv_text(_transcode_back_link_oracle(base, row))
        assert ",30.0," in csv_text(merged)

    def test_it_equals_the_merge_with_floats_over_an_integer_column(self) -> None:
        base = _media_base_text([_media_row("media/a.mp4", fps=30)])
        row = _media_row("media/b.mp4", fps=29.97)

        merged = merge_media_rows(base, media_row_cells([row]))

        assert csv_text(merged) == csv_text(_transcode_back_link_oracle(base, row))
        assert ",30.0," in csv_text(merged)

    def test_into_an_absent_index_it_writes_the_row_alone(self) -> None:
        row = _media_row("media/a.mp4")

        merged = merge_media_rows(pd.DataFrame(), media_row_cells([row]))

        assert csv_text(merged) == csv_text(
            _transcode_back_link_oracle(pd.DataFrame(), row)
        )

    def test_a_text_cell_that_looks_like_a_number_is_kept(self) -> None:
        base = _media_base_text([_media_row("media/a.mp4", chunk_first="0")])
        row = _media_row("media/b.mp4", chunk_first="00")

        merged = merge_media_rows(base, media_row_cells([row]))

        assert list(merged["chunk_first"]) == ["0", "00"]

    def test_a_forward_link_sets_one_cell_of_the_source_row(self) -> None:
        base = _media_base_text([_media_row("media/a.mp4"), _media_row("media/b.mp4")])

        linked = link_media_cell(
            base, "uuid-media/b.mp4", "analysis_derivative_path", "d/b.mp4"
        )

        assert linked is not None
        assert list(linked["analysis_derivative_path"]) == ["", "d/b.mp4"]

    def test_a_recorded_link_sets_the_cell_its_fields_name(self) -> None:
        base = _media_base_text([_media_row("media/a.mp4"), _media_row("media/b.mp4")])
        record = MediaLink(
            "media/index.csv",
            "uuid-media/a.mp4",
            "analysis_derivative_path",
            "d/a.mp4",
        )

        linked = link_media_cell(base, record.video_uuid, record.column, record.cell)

        assert linked is not None
        assert list(linked["analysis_derivative_path"]) == ["d/a.mp4", ""]

    def test_a_forward_link_names_no_row_that_lacks_the_identity(self) -> None:
        base = _media_base_text([_media_row("media/a.mp4")])

        assert (
            link_media_cell(base, "uuid-missing", "analysis_derivative_path", "d/x.mp4")
            is None
        )

    def test_a_media_rows_record_applies_as_the_media_merge_does(self) -> None:
        base = _media_base_text([_media_row("media/a.mp4", fps=25.0)])
        cells = tuple(media_row_cells([_media_row("media/b.mp4")]))

        applied = apply_records(base, [MediaRows("media/index.csv", cells)])

        assert csv_text(applied) == csv_text(merge_media_rows(base, cells))
        assert list(applied["abs_path"]) == ["media/a.mp4", "media/b.mp4"]

    def test_a_media_link_record_applies_as_the_media_link_does(self) -> None:
        base = _media_base_text([_media_row("media/a.mp4"), _media_row("media/b.mp4")])
        link = MediaLink(
            "media/index.csv", "uuid-media/b.mp4", "analysis_derivative_path", "d/b.mp4"
        )

        applied = apply_records(base, [link])

        assert list(applied["analysis_derivative_path"]) == ["", "d/b.mp4"]

    def test_a_media_link_record_for_a_row_that_is_not_there_leaves_the_rows(
        self,
    ) -> None:
        base = _media_base_text([_media_row("media/a.mp4")])
        link = MediaLink(
            "media/index.csv", "uuid-missing", "analysis_derivative_path", "d/x.mp4"
        )

        assert csv_text(apply_records(base, [link])) == csv_text(base)

    def test_media_records_apply_in_the_order_they_were_written(self) -> None:
        cells = tuple(media_row_cells([_media_row("media/a.mp4")]))
        records = [
            MediaRows("media/index.csv", cells),
            MediaLink(
                "media/index.csv",
                "uuid-media/a.mp4",
                "playback_derivative_path",
                "p.mp4",
            ),
        ]

        applied = apply_records(pd.DataFrame(), records)

        assert list(applied["playback_derivative_path"]) == ["p.mp4"]
        assert apply_records(pd.DataFrame(), records[:1]).shape[0] == 1


DIGEST = "0123456789abcdef0123456789abcdef"
LATER = "2026-12-02T10:00:00+00:00"


def _beside(name: str, size_bytes: int = 3, md5: str = "") -> CompanionRecord:
    return CompanionRecord(
        name=name, size_bytes=size_bytes, mtime_iso=RAW_STAMP, md5=md5
    )


def _digests(
    abs_path: str = "raw/a.npz",
    *,
    size_bytes: int = 10,
    mtime_iso: str = RAW_STAMP,
    md5: str = DIGEST,
    companions: tuple[CompanionRecord, ...] = (),
) -> RawDigests:
    return RawDigests(
        index="tracks_raw/index.csv",
        family="TracksRawRow",
        run_id="convert.1-abcdef0123",
        abs_path=abs_path,
        size_bytes=size_bytes,
        mtime_iso=mtime_iso,
        md5=md5,
        companions=companions,
    )


def _companion_digests(frame: pd.DataFrame) -> dict[str, str]:
    cell = str(frame["companions"].iloc[0])
    return {item.name: item.md5 for item in companions_of({"companions": cell})}


def _typed(frame: pd.DataFrame) -> pd.DataFrame:
    return TRACKS_RAW_FAMILY.typed(frame)


@pytest.fixture(params=["text", "typed"])
def raw_rows(request: pytest.FixtureRequest) -> Callable[..., pd.DataFrame]:
    """Builds the rows of a raw index as text, or as the family types them."""

    def build(*rows: Mapping[str, str]) -> pd.DataFrame:
        frame = raw_frame(*rows)
        return frame if request.param == "text" else _typed(frame)

    return build


class TestApplyRawDigests:
    def test_the_digest_is_set_on_the_row_whose_path_size_and_mtime_match(
        self, raw_rows: Callable[..., pd.DataFrame]
    ) -> None:
        frame = raw_rows(
            raw_row_cells("raw/a.npz"),
            raw_row_cells("raw/b.npz", sequence="t"),
        )

        applied = apply_raw_digests(frame, _digests())

        assert list(applied["md5"]) == [DIGEST, ""]

    def test_a_row_of_another_size_is_left_as_it_is(
        self, raw_rows: Callable[..., pd.DataFrame]
    ) -> None:
        frame = raw_rows(raw_row_cells("raw/a.npz", size_bytes=11))

        applied = apply_raw_digests(frame, _digests(size_bytes=10))

        assert list(applied["md5"]) == [""]

    def test_a_row_of_another_mtime_is_left_as_it_is(
        self, raw_rows: Callable[..., pd.DataFrame]
    ) -> None:
        frame = raw_rows(raw_row_cells("raw/a.npz", mtime_iso=LATER))

        applied = apply_raw_digests(frame, _digests())

        assert list(applied["md5"]) == [""]

    def test_an_absent_row_applies_to_nothing_and_every_other_row_is_unchanged(
        self, raw_rows: Callable[..., pd.DataFrame]
    ) -> None:
        frame = raw_rows(raw_row_cells("raw/b.npz"), raw_row_cells("raw/c.npz"))

        applied = apply_raw_digests(frame, _digests("raw/a.npz"))

        assert csv_text(applied) == csv_text(frame)

    def test_a_digest_that_is_set_is_not_overwritten(
        self, raw_rows: Callable[..., pd.DataFrame]
    ) -> None:
        frame = raw_rows(raw_row_cells("raw/a.npz", md5="kept"))

        applied = apply_raw_digests(frame, _digests())

        assert list(applied["md5"]) == ["kept"]

    def test_a_record_without_a_digest_sets_none(
        self, raw_rows: Callable[..., pd.DataFrame]
    ) -> None:
        frame = raw_rows(raw_row_cells("raw/a.npz"))

        applied = apply_raw_digests(frame, _digests(md5=""))

        assert list(applied["md5"]) == [""]

    def test_a_companion_digest_is_set_where_its_name_size_and_mtime_match(
        self, raw_rows: Callable[..., pd.DataFrame]
    ) -> None:
        frame = raw_rows(
            raw_row_cells(
                "raw/a.npz", companions=[_beside("one.tsv"), _beside("two.tsv")]
            )
        )
        record = _digests(companions=(_beside("one.tsv", md5="c1"),))

        applied = apply_raw_digests(frame, record)

        assert _companion_digests(applied) == {"one.tsv": "c1", "two.tsv": ""}

    def test_a_companion_of_the_same_name_and_another_size_or_mtime_gets_none(
        self, raw_rows: Callable[..., pd.DataFrame]
    ) -> None:
        resized = _beside("one.tsv", size_bytes=4, md5="c1")
        moved = CompanionRecord(name="two.tsv", size_bytes=3, mtime_iso=LATER, md5="c2")
        frame = raw_rows(
            raw_row_cells(
                "raw/a.npz", companions=[_beside("one.tsv"), _beside("two.tsv")]
            )
        )

        applied = apply_raw_digests(frame, _digests(companions=(resized, moved)))

        assert list(applied["companions"]) == list(frame["companions"])

    def test_a_companion_digest_that_is_set_is_not_overwritten(
        self, raw_rows: Callable[..., pd.DataFrame]
    ) -> None:
        frame = raw_rows(
            raw_row_cells("raw/a.npz", companions=[_beside("one.tsv", md5="kept")])
        )

        applied = apply_raw_digests(
            frame, _digests(companions=(_beside("one.tsv", md5="other"),))
        )

        assert _companion_digests(applied) == {"one.tsv": "kept"}

    def test_the_companions_of_a_row_that_does_not_match_are_left_as_they_are(
        self, raw_rows: Callable[..., pd.DataFrame]
    ) -> None:
        frame = raw_rows(
            raw_row_cells("raw/a.npz", size_bytes=11, companions=[_beside("one.tsv")])
        )

        applied = apply_raw_digests(
            frame, _digests(companions=(_beside("one.tsv", md5="c1"),))
        )

        assert csv_text(applied) == csv_text(frame)

    def test_a_malformed_companions_cell_is_left_as_it_is_and_the_digest_is_set(
        self,
    ) -> None:
        cells = raw_row_cells("raw/a.npz")
        cells["companions"] = "[broken"
        frame = raw_frame(cells)

        applied = apply_raw_digests(
            frame, _digests(companions=(_beside("one.tsv", md5="c1"),))
        )

        assert list(applied["companions"]) == ["[broken"]
        assert list(applied["md5"]) == [DIGEST]

    @pytest.mark.parametrize("typed", [False, True], ids=["text", "typed"])
    def test_an_index_written_before_the_companions_column_gets_its_digest(
        self, typed: bool
    ) -> None:
        frame = raw_frame(
            raw_row_cells("raw/a.npz"), raw_row_cells("raw/b.npz", sequence="t")
        ).drop(columns=["companions"])
        frame = _typed(frame) if typed else frame
        record = _digests(companions=(_beside("one.tsv", md5="c1"),))

        applied = apply_raw_digests(frame, record)

        assert list(applied["md5"]) == [DIGEST, ""]
        assert list(applied.columns) == list(frame.columns)
        assert "companions" not in applied.columns

    def test_the_frame_it_is_handed_is_not_changed(self) -> None:
        frame = raw_frame(raw_row_cells("raw/a.npz"))
        before = csv_text(frame)

        _ = apply_raw_digests(frame, _digests())

        assert csv_text(frame) == before

    def test_an_index_with_no_rows_stays_empty(self) -> None:
        assert apply_raw_digests(pd.DataFrame(), _digests()).empty

    def test_apply_records_applies_a_digest_record_in_order(
        self, raw_rows: Callable[..., pd.DataFrame]
    ) -> None:
        frame = raw_rows(raw_row_cells("raw/a.npz"))
        later = _digests(md5="second")

        applied = apply_records(frame, [_digests(), later])

        assert list(applied["md5"]) == [DIGEST]


class TestEntryRows:
    """The rows that hold an entry, and the text a cell reads as."""

    @staticmethod
    def frame() -> pd.DataFrame:
        return pd.DataFrame(
            {
                "run_id": ["r", "r", "q"],
                "group": ["g", "g", "g"],
                "sequence": ["s", "s", "s"],
                "camera": ["front", "rear", "front"],
                "output_digest": ["a", "b", "c"],
            }
        )

    @pytest.mark.parametrize(
        ("cell", "text"),
        [(None, ""), (float("nan"), ""), ("", ""), ("a", "a"), (3, "3")],
    )
    def test_a_null_or_empty_cell_reads_as_empty_text(
        self, cell: object, text: str
    ) -> None:
        assert cell_text(cell) == text

    def test_the_rows_of_an_entry_name_its_run_group_sequence_and_camera(self) -> None:
        rows = entry_rows(self.frame(), "r", ("g", "s", "front"))

        assert list(rows["output_digest"]) == ["a"]

    def test_an_entry_of_two_names_holds_every_camera_of_its_run(self) -> None:
        rows = entry_rows(self.frame(), "r", ("g", "s"))

        assert list(rows["output_digest"]) == ["a", "b"]

    def test_a_column_the_frame_lacks_matches_an_empty_value_only(self) -> None:
        frame = self.frame().drop(columns=["camera"])

        assert list(entry_rows(frame, "r", ("g", "s"))["output_digest"]) == ["a", "b"]
        assert entry_rows(frame, "r", ("g", "s", "front")).empty

    def test_an_empty_frame_holds_no_row(self) -> None:
        assert entry_rows(pd.DataFrame(), "r", ("g", "s")).empty


class TestOutputFamily:
    """The family of a frame is found by its columns."""

    def test_a_frame_of_a_family_with_an_output_gives_that_family(self) -> None:
        assert output_family(TRACKS_FAMILY.empty_frame()) is TRACKS_FAMILY

    def test_a_frame_of_a_family_without_an_output_gives_none(self) -> None:
        assert output_family(FAMILY.empty_frame()) is None

    def test_a_frame_of_other_columns_gives_none(self) -> None:
        assert output_family(pd.DataFrame({"x": [1]})) is None
