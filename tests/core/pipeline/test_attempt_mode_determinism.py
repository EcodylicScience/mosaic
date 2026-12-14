"""A run in attempt mode, once committed, is the run that shared mode makes.

A run of each producer in each mode leaves the same files with the same bytes, and
the same cells in every index but the two times a run stamps. The identifiers of
the golden corpora are checked with the variables of attempt mode set beside the
corpora themselves, in ``test_feature_run_id_golden.py`` and
``test_op_identity_golden.py``. The producers of the other test modules are compared
the same way, through ``assert_attempt_matches_shared``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from tests.helpers import (
    PRODUCERS,
    assert_attempt_matches_shared,
    assert_same_indexes,
    assert_same_outputs,
)


@pytest.mark.parametrize("name", sorted(PRODUCERS))
def test_a_committed_attempt_leaves_the_files_and_rows_of_a_shared_run(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    producer = PRODUCERS[name]
    base = producer.build(tmp_path / "base", monkeypatch)

    _ = assert_attempt_matches_shared(tmp_path, monkeypatch, base, producer.produce)


# --- The comparison fails where it must -------------------------------------------------


def _cells() -> dict[str, pd.DataFrame]:
    return {
        "features/speed/index.csv": pd.DataFrame(
            {
                "run_id": ["r1", "r1"],
                "sequence": ["a", "b"],
                "started_at": ["2026-01-01T00:00:00Z", "2026-01-01T00:00:01Z"],
                "finished_at": ["2026-01-01T00:00:05Z", "2026-01-01T00:00:06Z"],
            }
        )
    }


def test_the_comparison_ignores_the_times_a_run_stamps() -> None:
    other = _cells()
    frame = other["features/speed/index.csv"]
    frame["started_at"] = "2027-02-02T00:00:00Z"
    frame["finished_at"] = "2027-02-02T00:00:09Z"

    assert_same_indexes(_cells(), other)


@pytest.mark.parametrize("column", ["run_id", "sequence"])
def test_the_comparison_fails_on_any_other_cell(column: str) -> None:
    other = _cells()
    other["features/speed/index.csv"].loc[1, column] = "changed"

    with pytest.raises(AssertionError):
        assert_same_indexes(_cells(), other)


def test_the_comparison_fails_on_a_missing_row() -> None:
    other = _cells()
    other["features/speed/index.csv"] = other["features/speed/index.csv"].iloc[:1]

    with pytest.raises(AssertionError):
        assert_same_indexes(_cells(), other)


def test_the_comparison_fails_on_a_missing_index() -> None:
    with pytest.raises(AssertionError):
        assert_same_indexes(_cells(), {})


def test_the_comparison_fails_on_a_row_a_commit_left_unfinished() -> None:
    other = _cells()
    other["features/speed/index.csv"].loc[1, "finished_at"] = ""

    with pytest.raises(AssertionError):
        assert_same_indexes(_cells(), other)


_SIDECAR: Final = b'{\n  "_params": {},\n  "_execution_id": "01A",\n  "x": 1\n}'


def test_the_output_comparison_ignores_the_attempt_that_wrote_a_json_file() -> None:
    other = _SIDECAR.replace(b"01A", b"01B")

    assert_same_outputs({"a/params.json": _SIDECAR}, {"a/params.json": other})


@pytest.mark.parametrize(
    "other",
    [_SIDECAR + b" ", _SIDECAR.replace(b'"x": 1', b'"x": 2'), _SIDECAR[:-1]],
    ids=["a trailing space", "another value", "a short file"],
)
def test_the_output_comparison_fails_on_any_other_byte(other: bytes) -> None:
    with pytest.raises(pytest.fail.Exception):
        assert_same_outputs({"a/params.json": _SIDECAR}, {"a/params.json": other})


def test_the_output_comparison_fails_on_a_missing_file() -> None:
    with pytest.raises(AssertionError):
        assert_same_outputs({"a.parquet": b"x"}, {})


def test_the_output_comparison_takes_the_stamps_of_no_other_file_than_json() -> None:
    held = b'"_execution_id": "01A"'

    with pytest.raises(pytest.fail.Exception):
        assert_same_outputs(
            {"a.parquet": held}, {"a.parquet": held.replace(b"01A", b"01B")}
        )
