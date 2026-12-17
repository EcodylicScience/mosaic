"""The rows file: the file a process writes its index mutations to.

The cases cover the name and location, the header, the durability order of an
append and of the trailer, what the parse reads from a file with a torn tail, a
zero-filled gap or an undecodable line, the refusals of a newer format and an
unknown kind, and the cells a record holds against the cells the index writes.
"""

from __future__ import annotations

import dataclasses
import json
import os
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.pipeline import rows_file
from mosaic.core.pipeline.index_csv import IndexCSV, RunIndexRowBase
from mosaic.core.pipeline.raw_companions import CompanionRecord
from mosaic.core.pipeline.rows_file import (
    Append,
    DropEntries,
    FeatureParams,
    Finish,
    IndexMutation,
    MediaLink,
    MediaRows,
    RawDigests,
    RowsFileCorrupt,
    RowsWriter,
    UpdateCells,
    VariantCorrection,
    VariantParams,
    changes_rows,
    may_hold_trailer,
    mutation_index,
    parse_rows_file,
    read_rows_header,
    frame_cells,
    row_cells,
    rows_file_path,
    with_index,
)

EXECUTION_ID = "01JEXECUTIONIDXXXXXXXXXXXX"
PROCESS = "01JPROCESSIDXXXXXXXXXXXXXX"


_OPENED: list[RowsWriter] = []


@pytest.fixture(autouse=True)
def _close_writers() -> Iterator[None]:
    yield
    while _OPENED:
        _OPENED.pop().close()


def _writer(path: Path, acknowledge: Callable[[int], None] | None = None) -> RowsWriter:
    writer = RowsWriter(
        path,
        batch="b1",
        execution_id=EXECUTION_ID,
        process=PROCESS,
        host="node-1",
        boot_id="linux:abc",
        pid=4242,
        mosaic_version="0.28.0",
        acknowledge=acknowledge or (lambda count: None),
    )
    _OPENED.append(writer)
    return writer


def _path(tmp_path: Path) -> Path:
    return rows_file_path(tmp_path, "b1", EXECUTION_ID, PROCESS)


def _append(key: str) -> Append:
    return Append(
        index="features/speed/index.csv",
        family="FeatureIndexRow",
        cells=({"run_id": key, "group": "g"},),
    )


def _lines(*records: Mapping[str, object]) -> bytes:
    return b"".join(json.dumps(record).encode() + b"\n" for record in records)


def _header() -> dict[str, object]:
    return {
        "rows_format": 1,
        "batch": "b1",
        "execution_id": EXECUTION_ID,
        "process": PROCESS,
        "task": "",
        "host": "node-1",
        "boot_id": "linux:abc",
        "pid": 4242,
        "mosaic_version": "0.28.0",
    }


def _record(seq: int) -> dict[str, object]:
    return {
        "seq": seq,
        "op": "append",
        "index": "features/speed/index.csv",
        "family": "FeatureIndexRow",
        "cells": [{"run_id": f"r{seq}"}],
    }


def _digests(
    companions: tuple[CompanionRecord, ...] = (
        CompanionRecord(name="a.tsv", size_bytes=3, mtime_iso="t1", md5="d1"),
        CompanionRecord(name="b.tsv", size_bytes=4, mtime_iso="t2", md5=""),
    ),
) -> RawDigests:
    return RawDigests(
        index="tracks_raw/index.csv",
        family="TracksRawRow",
        run_id="convert.1-abcdef0123",
        abs_path="tracks_raw/g/s.npz",
        size_bytes=10,
        mtime_iso="2026-12-01T10:00:00+00:00",
        md5="0123456789abcdef0123456789abcdef",
        companions=companions,
    )


def _sequences(read: rows_file.RowsRead) -> list[int]:
    return [record.seq for record in read.records]


class TestPath:
    def test_the_file_sits_under_the_batch_directory(self, tmp_path: Path) -> None:
        path = rows_file_path(tmp_path, "b1", EXECUTION_ID, PROCESS)

        assert path == (
            tmp_path / ".mosaic" / "rows" / "b1" / f"{EXECUTION_ID}.{PROCESS}.jsonl"
        )

    @pytest.mark.parametrize(
        "batch", ["b1", "a.b-c_D", "x" * 100, "directly", "7", ".a"], ids=repr
    )
    def test_a_batch_name_of_the_pattern_is_accepted(
        self, tmp_path: Path, batch: str
    ) -> None:
        assert (
            rows_file_path(tmp_path, batch, EXECUTION_ID, PROCESS).parent.name == batch
        )

    @pytest.mark.parametrize(
        "batch",
        ["", "a/b", "a b", "x" * 101, "caf\u00e9", "..", ".", "a\nb", "a\\b"],
        ids=repr,
    )
    def test_a_batch_name_off_the_pattern_is_refused_naming_the_rule(
        self, tmp_path: Path, batch: str
    ) -> None:
        with pytest.raises(ValueError, match=r"A-Za-z0-9\._-"):
            rows_file_path(tmp_path, batch, EXECUTION_ID, PROCESS)

    @pytest.mark.parametrize("batch", ["direct", "Direct", "DIRECT"])
    def test_the_name_direct_is_refused_as_the_reserved_directory(
        self, tmp_path: Path, batch: str
    ) -> None:
        with pytest.raises(ValueError, match="direct") as raised:
            rows_file_path(tmp_path, batch, EXECUTION_ID, PROCESS)

        assert "reserved" in str(raised.value)

    @pytest.mark.parametrize("process", ["", "a/b", "..", "x" * 101])
    def test_an_execution_or_process_id_off_the_pattern_is_refused(
        self, tmp_path: Path, process: str
    ) -> None:
        with pytest.raises(ValueError, match=r"A-Za-z0-9\._-"):
            rows_file_path(tmp_path, "b1", EXECUTION_ID, process)
        with pytest.raises(ValueError, match=r"A-Za-z0-9\._-"):
            rows_file_path(tmp_path, "b1", process, PROCESS)


class TestHeader:
    def test_the_header_is_the_first_line_and_is_on_disk_when_the_writer_returns(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("MOSAIC_ROWS_TASK", raising=False)
        monkeypatch.delenv("SLURM_ARRAY_TASK_ID", raising=False)
        path = _path(tmp_path)

        _writer(path)

        assert json.loads(path.read_text().splitlines()[0]) == _header()

    @pytest.mark.parametrize(
        ("rows_task", "slurm_task", "expected"),
        [
            ("7", "3", "7"),
            (None, "3", "3"),
            ("", "3", "3"),
            (None, None, ""),
        ],
        ids=["rows-task-first", "slurm", "empty-rows-task", "neither"],
    )
    def test_the_task_comes_from_the_first_source_that_is_set(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        rows_task: str | None,
        slurm_task: str | None,
        expected: str,
    ) -> None:
        for name, value in (
            ("MOSAIC_ROWS_TASK", rows_task),
            ("SLURM_ARRAY_TASK_ID", slurm_task),
        ):
            if value is None:
                monkeypatch.delenv(name, raising=False)
            else:
                monkeypatch.setenv(name, value)
        path = _path(tmp_path)

        _writer(path)

        header = parse_rows_file(path.read_bytes()).header
        assert header is not None
        assert header.task == expected

    def test_the_header_is_synced_before_the_writer_returns(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sizes: list[int] = []
        real = os.fsync

        def spy(fd: int) -> None:
            sizes.append(os.fstat(fd).st_size)
            real(fd)

        monkeypatch.setattr(os, "fsync", spy)
        path = _path(tmp_path)

        _writer(path)

        assert sizes
        assert sizes[-1] == path.stat().st_size > 0

    def test_a_second_writer_on_the_same_file_is_refused(self, tmp_path: Path) -> None:
        path = _path(tmp_path)
        _writer(path)

        with pytest.raises(FileExistsError):
            _writer(path)


class TestAppend:
    def test_records_are_numbered_from_one_and_counted(self, tmp_path: Path) -> None:
        path = _path(tmp_path)
        writer = _writer(path)

        first = writer.append([_append("a"), _append("b")])
        second = writer.append([_append("c")])

        read = parse_rows_file(path.read_bytes())
        assert (first, second) == (2, 3)
        assert _sequences(read) == [1, 2, 3]
        assert read.first_gap is None

    def test_the_file_is_synced_before_the_acknowledgement(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = _path(tmp_path)
        events: list[tuple[str, int, int]] = []
        real = os.fsync

        def spy(fd: int) -> None:
            events.append(("fsync", 0, os.fstat(fd).st_size))
            real(fd)

        def acknowledge(count: int) -> None:
            events.append(("acknowledge", count, path.stat().st_size))

        writer = _writer(path, acknowledge)
        monkeypatch.setattr(os, "fsync", spy)

        writer.append([_append("a"), _append("b")])

        size = path.stat().st_size
        assert events == [("fsync", 0, size), ("acknowledge", 2, size)]

    def test_each_append_is_acknowledged_with_the_count_so_far(
        self, tmp_path: Path
    ) -> None:
        counts: list[int] = []
        writer = _writer(_path(tmp_path), counts.append)

        writer.append([_append("a")])
        writer.append([_append("b"), _append("c")])

        assert counts == [1, 3]

    def test_an_empty_append_writes_and_acknowledges_nothing(
        self, tmp_path: Path
    ) -> None:
        counts: list[int] = []
        path = _path(tmp_path)
        writer = _writer(path, counts.append)
        size = path.stat().st_size

        assert writer.append([]) == 0

        assert counts == []
        assert path.stat().st_size == size

    def test_the_trailer_is_synced_before_end_returns(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = _path(tmp_path)
        counts: list[int] = []
        writer = _writer(path, counts.append)
        writer.append([_append("a"), _append("b")])
        synced_sizes: list[int] = []
        real = os.fsync

        def spy(fd: int) -> None:
            synced_sizes.append(os.fstat(fd).st_size)
            real(fd)

        monkeypatch.setattr(os, "fsync", spy)

        writer.end()

        read = parse_rows_file(path.read_bytes())
        assert read.trailer is not None
        assert read.trailer.count == 2
        assert synced_sizes == [path.stat().st_size]
        assert counts == [2]

    def test_a_closed_writer_leaves_no_trailer_and_refuses_more(
        self, tmp_path: Path
    ) -> None:
        path = _path(tmp_path)
        writer = _writer(path)
        writer.append([_append("a")])

        writer.close()
        writer.close()

        assert parse_rows_file(path.read_bytes()).trailer is None
        with pytest.raises(ValueError, match="rows file .* is closed"):
            writer.append([_append("b")])

    def test_a_writer_that_ended_refuses_more(self, tmp_path: Path) -> None:
        writer = _writer(_path(tmp_path))
        writer.end()

        with pytest.raises(ValueError, match="rows file .* is closed"):
            writer.append([_append("a")])
        with pytest.raises(ValueError, match="rows file .* is closed"):
            writer.end()

    def test_a_failed_write_closes_the_writer(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        counts: list[int] = []
        writer = _writer(_path(tmp_path), counts.append)

        def refuse(fd: int) -> None:
            raise OSError("no space")

        monkeypatch.setattr(os, "fsync", refuse)
        with pytest.raises(OSError, match="no space"):
            writer.append([_append("a")])

        monkeypatch.undo()
        assert counts == []
        assert writer.count == 0
        with pytest.raises(ValueError, match="rows file .* is closed"):
            writer.append([_append("b")])


class TestRecords:
    def test_every_kind_reads_back_as_written(self, tmp_path: Path) -> None:
        mutations: list[IndexMutation] = [
            _append("a"),
            DropEntries(
                index="features/speed/index.csv",
                family="FeatureIndexRow",
                entries=(("g", "s1"), ("g", "s2", "cam1")),
                run_id="r1",
            ),
            DropEntries(
                index="tracks/index.csv",
                family="TracksIndexRow",
                entries=(("g", "s1"),),
                run_id=None,
            ),
            UpdateCells(
                index="features/speed/index.csv",
                family="FeatureIndexRow",
                run_id="r1",
                values={"note": "x"},
            ),
            Finish(
                index="features/speed/index.csv",
                family="FeatureIndexRow",
                run_id="r1",
                entries=(("g", "s1"),),
                at="2026-12-11T10:00:00+00:00",
            ),
            Finish(
                index="models/train-sleap/index.csv",
                family="TrainedModelRow",
                run_id="r1",
                entries=None,
                at="2026-12-11T10:00:00+00:00",
            ),
            MediaRows(index="media/index.csv", cells=({"abs_path": "a.mp4"},)),
            MediaLink(
                index="media/index.csv",
                video_uuid="uuid-a",
                column="analysis_derivative_path",
                cell="derivatives/a.mp4",
            ),
            FeatureParams(
                index="features/speed/index.csv",
                run_id="r1",
                document={"asked": ["a", "b"], "asked_all": False, "n": 3},
            ),
            VariantParams(
                tracks_root="tracks",
                run_id="r1",
                operation="convert",
                version="1",
                params_identity={"scale": 0.5},
                observed={"fps": "30"},
            ),
            VariantParams(
                tracks_root="tracks",
                run_id="r2",
                operation="convert",
                version="1",
                params_identity={},
                observed=None,
            ),
            VariantCorrection(tracks_root="tracks", run_id="r1", correction=2),
            _digests(),
            _digests(companions=()),
        ]
        path = _path(tmp_path)
        writer = _writer(path)

        writer.append(mutations)
        writer.end()

        read = parse_rows_file(path.read_bytes())
        assert [record.mutation for record in read.records] == mutations
        assert _sequences(read) == list(range(1, len(mutations) + 1))
        assert read.first_gap is None
        assert not read.torn_tail
        assert read.trailer is not None
        assert read.trailer.count == len(mutations)

    def test_a_whole_run_finish_is_written_with_null_entries(
        self, tmp_path: Path
    ) -> None:
        path = _path(tmp_path)
        writer = _writer(path)

        writer.append([Finish("i", "F", "r1", None, "2026-12-11T10:00:00+00:00")])
        writer.end()

        finish = json.loads(path.read_bytes().splitlines()[1])
        assert finish["op"] == "finish"
        assert finish["entries"] is None

    def test_a_variant_correction_is_written_as_its_own_kind(
        self, tmp_path: Path
    ) -> None:
        path = _path(tmp_path)
        writer = _writer(path)

        writer.append([VariantCorrection("tracks", "r1", 2)])
        writer.end()

        line = json.loads(path.read_bytes().splitlines()[1])
        assert line["op"] == "variant_correction"
        assert line["correction"] == 2

    def test_a_variant_correction_names_the_index_of_its_tracks_root(self) -> None:
        correction = VariantCorrection("tracks", "r1", 2)

        assert mutation_index(correction) == "tracks/index.csv"
        assert with_index(correction, "elsewhere/tracks/index.csv") == (
            VariantCorrection("elsewhere/tracks", "r1", 2)
        )

    def test_a_variant_correction_changes_no_row(self) -> None:
        assert not changes_rows(VariantCorrection("tracks", "r1", 2))

    def test_raw_digests_are_written_as_their_own_kind_with_their_companions(
        self, tmp_path: Path
    ) -> None:
        path = _path(tmp_path)
        writer = _writer(path)

        writer.append([_digests()])
        writer.end()

        line = json.loads(path.read_bytes().splitlines()[1])
        assert line["op"] == "raw_digests"
        assert line["abs_path"] == "tracks_raw/g/s.npz"
        assert line["size_bytes"] == 10
        assert line["companions"] == [
            {"name": "a.tsv", "size_bytes": 3, "mtime_iso": "t1", "md5": "d1"},
            {"name": "b.tsv", "size_bytes": 4, "mtime_iso": "t2", "md5": ""},
        ]

    def test_raw_digests_name_the_index_they_carry_and_change_rows(self) -> None:
        record = _digests()

        assert mutation_index(record) == "tracks_raw/index.csv"
        assert with_index(record, "elsewhere/tracks_raw/index.csv") == (
            dataclasses.replace(record, index="elsewhere/tracks_raw/index.csv")
        )
        assert changes_rows(record)

    def test_the_base_kind_is_not_a_record(self, tmp_path: Path) -> None:
        writer = _writer(_path(tmp_path))

        with pytest.raises(TypeError):
            writer.append([IndexMutation()])


class TestParse:
    def test_a_whole_file_has_no_gap_and_no_torn_tail(self) -> None:
        data = _lines(_header(), _record(1), _record(2))

        read = parse_rows_file(data)

        assert read.header is not None
        assert read.header.execution_id == EXECUTION_ID
        assert _sequences(read) == [1, 2]
        assert read.first_gap is None
        assert not read.torn_tail
        assert read.trailer is None

    def test_bytes_after_the_last_newline_are_a_torn_tail(self) -> None:
        data = _lines(_header(), _record(1)) + b'{"seq": 2, "op": "app'

        read = parse_rows_file(data)

        assert _sequences(read) == [1]
        assert read.torn_tail
        assert read.first_gap is None

    def test_a_complete_record_without_its_newline_is_not_read(self) -> None:
        data = _lines(_header(), _record(1)) + json.dumps(_record(2)).encode()

        read = parse_rows_file(data)

        assert _sequences(read) == [1]
        assert read.torn_tail

    def test_a_zero_filled_tail_is_a_torn_tail_and_no_gap(self) -> None:
        data = _lines(_header(), _record(1)) + b"\x00" * 64

        read = parse_rows_file(data)

        assert _sequences(read) == [1]
        assert read.torn_tail
        assert read.first_gap is None

    def test_a_missing_sequence_number_followed_by_valid_lines_is_a_gap(self) -> None:
        data = _lines(_header(), _record(1), _record(2), _record(4), _record(5))

        read = parse_rows_file(data)

        assert read.first_gap == 3
        assert _sequences(read) == [1, 2, 4, 5]
        assert [record.seq for record in read.records_before_gap] == [1, 2]

    def test_a_nul_run_glued_to_the_next_record_is_a_gap_at_the_lost_record(
        self,
    ) -> None:
        data = (
            _lines(_header(), _record(1), _record(2))
            + b"\x00" * 90
            + _lines(_record(4), _record(5))
        )

        read = parse_rows_file(data)

        assert read.first_gap == 3
        assert _sequences(read) == [1, 2, 4, 5]

    def test_a_line_of_nul_bytes_followed_by_valid_lines_is_a_gap_at_its_place(
        self,
    ) -> None:
        data = (
            _lines(_header(), _record(1), _record(2))
            + b"\x00" * 90
            + b"\n"
            + _lines(_record(3), _record(4))
        )

        read = parse_rows_file(data)

        assert read.first_gap == 3
        assert [record.seq for record in read.records_before_gap] == [1, 2]

    def test_a_zero_range_inside_one_record_is_a_gap_at_that_record(self) -> None:
        cells = [
            {"run_id": "r", "sequence": f"s{number:04d}", "abs_path": "a" * 60}
            for number in range(200)
        ]
        first = {**_record(1), "cells": cells}
        second = {**_record(2), "cells": cells[:1]}
        data = bytearray(_lines(_header(), first, second))
        line_start = data.index(b'{"seq": 1')
        start = data.index(b"s0010", line_start) + 2
        stop = data.index(b"s0060", line_start) + 2
        data[start:stop] = bytes(stop - start)
        line_end = data.index(b"\n", line_start)
        stripped = bytes(data[line_start:line_end]).replace(b"\x00", b"")
        assert len(json.loads(stripped)["cells"]) == 150

        read = parse_rows_file(bytes(data))

        assert read.first_gap == 1
        assert _sequences(read) == [2]
        assert read.records_before_gap == ()

    def test_a_line_of_nul_bytes_after_the_last_record_is_no_gap(self) -> None:
        data = _lines(_header(), _record(1), _record(2)) + b"\x00" * 90 + b"\n"

        read = parse_rows_file(data)

        assert read.first_gap is None
        assert _sequences(read) == [1, 2]

    def test_an_undecodable_line_in_mid_file_is_a_gap_at_its_place(self) -> None:
        data = (
            _lines(_header(), _record(1))
            + b"\xff\xfe\xfd\n"
            + _lines(_record(3), _record(4))
        )

        read = parse_rows_file(data)

        assert read.first_gap == 2
        assert [record.seq for record in read.records_before_gap] == [1]

    def test_a_torn_line_in_mid_file_is_a_gap_at_its_place(self) -> None:
        data = (
            _lines(_header(), _record(1), _record(2))
            + b'{"seq": 3, "op": "app\n'
            + _lines(_record(4))
        )

        read = parse_rows_file(data)

        assert read.first_gap == 3

    def test_the_first_gap_is_reported_when_there_are_several(self) -> None:
        data = _lines(_header(), _record(1), _record(3), _record(6))

        assert parse_rows_file(data).first_gap == 2

    def test_a_trailer_that_counts_more_records_than_were_read_is_a_gap(self) -> None:
        data = _lines(
            _header(), _record(1), _record(2), {"seq": 5, "op": "end", "count": 4}
        )

        read = parse_rows_file(data)

        assert read.first_gap == 3
        assert read.trailer is not None
        assert read.trailer.count == 4

    def test_an_empty_file_reads_as_nothing(self) -> None:
        read = parse_rows_file(b"")

        assert read.header is None
        assert read.records == ()
        assert read.first_gap is None
        assert not read.torn_tail

    def test_a_newer_rows_format_raises(self) -> None:
        newer = {**_header(), "rows_format": 2}

        with pytest.raises(RowsFileCorrupt, match="rows_format"):
            parse_rows_file(_lines(newer, _record(1)))

    def test_an_unknown_op_raises(self) -> None:
        unknown = {"seq": 2, "op": "rename_everything", "index": "i"}

        with pytest.raises(RowsFileCorrupt, match="rename_everything"):
            parse_rows_file(_lines(_header(), _record(1), unknown))

    def test_a_decoder_that_does_not_know_the_variant_correction_kind_refuses_it(
        self, tmp_path: Path
    ) -> None:
        """The refusal of an older host, which knows no ``variant_correction`` op."""
        path = _path(tmp_path)
        writer = _writer(path)
        writer.append([VariantCorrection("tracks", "r1", 2)])
        writer.end()
        lines = path.read_bytes().splitlines()
        written = json.loads(lines[1])
        assert written["op"] == "variant_correction"
        older = {**written, "op": "variant_correction_from_a_later_release"}

        with pytest.raises(RowsFileCorrupt, match="variant_correction_from"):
            parse_rows_file(_lines(json.loads(lines[0]), older))

    @pytest.mark.parametrize("missing", ["tracks_root", "run_id", "correction"])
    def test_a_variant_correction_missing_a_field_raises(self, missing: str) -> None:
        record = {
            "seq": 1,
            "op": "variant_correction",
            "tracks_root": "tracks",
            "run_id": "r1",
            "correction": 2,
        }
        del record[missing]

        with pytest.raises(RowsFileCorrupt, match=missing):
            parse_rows_file(_lines(_header(), record))

    def test_a_decoder_that_does_not_know_the_raw_digests_kind_refuses_it(
        self, tmp_path: Path
    ) -> None:
        """The refusal of an older host, which knows no ``raw_digests`` op."""
        path = _path(tmp_path)
        writer = _writer(path)
        writer.append([_digests()])
        writer.end()
        lines = path.read_bytes().splitlines()
        written = json.loads(lines[1])
        assert written["op"] == "raw_digests"
        older = {**written, "op": "raw_digests_from_a_later_release"}

        with pytest.raises(RowsFileCorrupt, match="raw_digests_from"):
            parse_rows_file(_lines(json.loads(lines[0]), older))

    @pytest.mark.parametrize(
        "missing",
        [
            "index",
            "family",
            "run_id",
            "abs_path",
            "size_bytes",
            "mtime_iso",
            "md5",
            "companions",
        ],
    )
    def test_raw_digests_missing_a_field_raise(self, missing: str) -> None:
        record: dict[str, object] = {
            "seq": 1,
            "op": "raw_digests",
            "index": "tracks_raw/index.csv",
            "family": "TracksRawRow",
            "run_id": "r1",
            "abs_path": "a.npz",
            "size_bytes": 1,
            "mtime_iso": "t",
            "md5": "m",
            "companions": [],
        }
        del record[missing]

        with pytest.raises(RowsFileCorrupt, match=missing):
            parse_rows_file(_lines(_header(), record))

    @pytest.mark.parametrize(
        "companion",
        [
            {"name": "a.tsv", "size_bytes": 1, "mtime_iso": "t"},
            {"name": "a.tsv", "size_bytes": "1", "mtime_iso": "t", "md5": ""},
            {"name": "", "size_bytes": 1, "mtime_iso": "t", "md5": ""},
            "a.tsv",
        ],
        ids=["no-md5", "text-size", "empty-name", "not-an-object"],
    )
    def test_a_raw_digest_with_a_malformed_companion_raises(
        self, companion: object
    ) -> None:
        record: dict[str, object] = {
            "seq": 1,
            "op": "raw_digests",
            "index": "tracks_raw/index.csv",
            "family": "TracksRawRow",
            "run_id": "r1",
            "abs_path": "a.npz",
            "size_bytes": 1,
            "mtime_iso": "t",
            "md5": "m",
            "companions": [companion],
        }

        with pytest.raises(RowsFileCorrupt, match="companions"):
            parse_rows_file(_lines(_header(), record))

    def test_a_finish_without_its_entries_field_raises(self) -> None:
        incomplete = {
            "seq": 1,
            "op": "finish",
            "index": "i",
            "family": "F",
            "run_id": "r",
            "at": "t",
        }

        with pytest.raises(RowsFileCorrupt, match="entries"):
            parse_rows_file(_lines(_header(), incomplete))

    @pytest.mark.parametrize(
        "record",
        [
            {"op": "drop_entries", "index": "i", "entries": [], "run_id": None},
            {"op": "update_cells", "index": "i", "run_id": "r", "values": {}},
            {"op": "finish", "index": "i", "run_id": "r", "entries": None, "at": "t"},
        ],
        ids=lambda record: str(record["op"]),
    )
    def test_a_record_that_changes_rows_without_its_family_raises(
        self, record: dict[str, object]
    ) -> None:
        with pytest.raises(RowsFileCorrupt, match="family"):
            parse_rows_file(_lines(_header(), {"seq": 1, **record}))

    @pytest.mark.parametrize("missing", ["index", "video_uuid", "column", "cell"])
    def test_a_media_link_missing_a_field_raises(self, missing: str) -> None:
        link = {
            "seq": 1,
            "op": "media_link",
            "index": "media/index.csv",
            "video_uuid": "uuid-a",
            "column": "analysis_derivative_path",
            "cell": "d/a.mp4",
        }
        del link[missing]

        with pytest.raises(RowsFileCorrupt, match=missing):
            parse_rows_file(_lines(_header(), link))

    def test_a_record_missing_a_field_raises(self) -> None:
        incomplete = {"seq": 1, "op": "append", "index": "i", "family": "F"}

        with pytest.raises(RowsFileCorrupt, match="cells"):
            parse_rows_file(_lines(_header(), incomplete))

    @pytest.mark.parametrize(
        ("change", "field"),
        [
            ({"index": 5}, "index"),
            ({"cells": [{"run_id": 1}]}, "cells"),
            ({"cells": [5]}, "cells"),
            ({"cells": 5}, "cells"),
            ({"seq": "1"}, "seq"),
            ({"seq": True}, "seq"),
        ],
        ids=repr,
    )
    def test_an_append_field_of_the_wrong_type_raises(
        self, change: dict[str, object], field: str
    ) -> None:
        record = {**_record(1), **change}

        with pytest.raises(RowsFileCorrupt, match=field):
            parse_rows_file(_lines(_header(), record))

    @pytest.mark.parametrize(
        "record",
        [
            {
                "op": "drop_entries",
                "index": "i",
                "family": "F",
                "entries": [[1]],
                "run_id": None,
            },
            {
                "op": "drop_entries",
                "index": "i",
                "family": "F",
                "entries": ["x"],
                "run_id": None,
            },
            {
                "op": "drop_entries",
                "index": "i",
                "family": "F",
                "entries": [["g", "s"]],
                "run_id": 3,
            },
            {
                "op": "update_cells",
                "index": "i",
                "family": "F",
                "run_id": "r",
                "values": {"a": 1},
            },
            {
                "op": "update_cells",
                "index": "i",
                "family": "F",
                "run_id": "r",
                "values": 5,
            },
            {"op": "feature_params", "index": "i", "run_id": "r", "document": []},
            {
                "op": "finish",
                "index": "i",
                "family": "F",
                "run_id": "r",
                "entries": [],
                "at": 5,
            },
            {
                "op": "finish",
                "index": "i",
                "family": "F",
                "run_id": "r",
                "entries": 5,
                "at": "t",
            },
            {
                "op": "media_link",
                "index": "i",
                "video_uuid": "u",
                "column": "c",
                "cell": 5,
            },
            {
                "op": "variant_params",
                "tracks_root": "t",
                "run_id": "r",
                "operation": "o",
                "version": "1",
                "params_identity": {},
                "observed": {"fps": 30},
            },
            {
                "op": "variant_correction",
                "tracks_root": "t",
                "run_id": "r",
                "correction": "2",
            },
            {
                "op": "variant_correction",
                "tracks_root": "t",
                "run_id": "r",
                "correction": True,
            },
        ],
        ids=lambda record: f"{record['op']}-{len(str(record))}",
    )
    def test_a_field_of_the_wrong_type_in_another_kind_raises(
        self, record: dict[str, object]
    ) -> None:
        with pytest.raises(RowsFileCorrupt):
            parse_rows_file(_lines(_header(), {"seq": 1, **record}))

    def test_a_header_pid_that_is_a_flag_raises(self) -> None:
        with pytest.raises(RowsFileCorrupt, match="pid"):
            parse_rows_file(_lines({**_header(), "pid": True}))

    def test_a_trailer_that_counts_one_more_record_than_were_read_is_a_gap(
        self,
    ) -> None:
        data = _lines(
            _header(), _record(1), _record(2), {"seq": 4, "op": "end", "count": 3}
        )

        assert parse_rows_file(data).first_gap == 3

    def test_a_trailer_that_counts_the_records_read_is_no_gap(self) -> None:
        data = _lines(
            _header(), _record(1), _record(2), {"seq": 3, "op": "end", "count": 2}
        )

        assert parse_rows_file(data).first_gap is None

    def test_a_header_missing_a_field_raises(self) -> None:
        header = _header()
        del header["pid"]

        with pytest.raises(RowsFileCorrupt, match="pid"):
            parse_rows_file(_lines(header))

    def test_a_sequence_number_that_does_not_advance_raises(self) -> None:
        with pytest.raises(RowsFileCorrupt, match="sequence"):
            parse_rows_file(_lines(_header(), _record(1), _record(2), _record(2)))

    def test_a_first_record_numbered_from_zero_raises(self) -> None:
        with pytest.raises(RowsFileCorrupt, match="sequence"):
            parse_rows_file(_lines(_header(), _record(0)))


@dataclass(frozen=True, slots=True)
class TypedRow(RunIndexRowBase):
    note: str = ""
    count: int = 0
    ratio: float = 0.0
    flag: bool = False


class TestCells:
    def test_cells_are_the_strings_the_index_writes_for_the_same_rows(
        self, tmp_path: Path
    ) -> None:
        data = tmp_path / "data.parquet"
        data.touch()
        rows = [
            TypedRow(
                abs_path=data,
                run_id="r1",
                note="007",
                count=3,
                ratio=0.1 + 0.2,
                flag=True,
            ),
            TypedRow(abs_path=data, run_id="r2", note='a,b\n"c"', ratio=1.5),
            TypedRow(abs_path=data, run_id="r3", ratio=2.0),
        ]
        index = IndexCSV(tmp_path / "index.csv", TypedRow)

        index.append(rows)

        written = pd.read_csv(index.path, dtype=str, keep_default_na=False)
        assert row_cells(rows) == written.to_dict("records")

    def test_no_rows_have_no_cells(self) -> None:
        assert row_cells([]) == []

    def test_a_float_and_a_flag_keep_their_full_text(self, tmp_path: Path) -> None:
        data = tmp_path / "data.parquet"
        data.touch()
        row = TypedRow(abs_path=data, run_id="r1", count=3, ratio=0.1 + 0.2, flag=True)

        [cells] = row_cells([row])

        assert cells["ratio"] == "0.30000000000000004"
        assert cells["flag"] == "True"
        assert cells["count"] == "3"

    def test_a_cell_is_the_text_of_an_absent_value(self) -> None:
        @dataclass(frozen=True, slots=True)
        class Loose:
            name: str
            other: str | None = None

        assert row_cells([Loose("a")]) == [{"name": "a", "other": ""}]


class TestFrameCells:
    def test_a_frame_is_one_mapping_of_text_per_row(self) -> None:
        frame = pd.DataFrame({"a": [1, 2], "b": [0.5, 3.0], "c": ["x", None]})

        assert frame_cells(frame) == [
            {"a": "1", "b": "0.5", "c": "x"},
            {"a": "2", "b": "3.0", "c": ""},
        ]

    def test_a_frame_without_rows_has_no_cells(self) -> None:
        assert frame_cells(pd.DataFrame({"a": []})) == []


def test_a_file_holds_a_trailer_only_once_its_writer_ended(tmp_path: Path) -> None:
    path = _path(tmp_path)
    writer = _writer(path)
    _ = writer.append([_append("a")])
    assert not may_hold_trailer(path.read_bytes())

    writer.end()

    assert may_hold_trailer(path.read_bytes())
    assert parse_rows_file(path.read_bytes()).trailer is not None


def test_the_header_reads_from_the_first_line_alone() -> None:
    data = _lines(_header()) + b"not a record"

    header = read_rows_header(data)

    assert header is not None
    assert (header.host, header.pid) == ("node-1", 4242)


def test_a_first_line_that_is_not_a_complete_header_reads_as_none() -> None:
    assert read_rows_header(b"") is None
    assert read_rows_header(json.dumps(_header()).encode()) is None
    assert read_rows_header(_lines(_record(1))) is None


def test_a_header_of_a_newer_format_raises() -> None:
    with pytest.raises(RowsFileCorrupt, match="rows_format"):
        _ = read_rows_header(_lines({**_header(), "rows_format": 2}))
