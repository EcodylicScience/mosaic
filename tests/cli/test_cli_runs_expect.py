"""``mosaic runs expect``: the entries of a batch defined outside a queue.

The verb reads one entry per line, optionally prefixed by a task and a tab, and writes
the batch's expected-entries record once. These tests hold the verb: the grammar of a
line, the record it leaves, its exit codes and the JSON it prints. The record itself is
covered by ``tests/core/pipeline/test_expected_entries.py``.
"""

from __future__ import annotations

import errno
import os
from pathlib import Path
from typing import Final

import pytest
from pydantic import TypeAdapter
from typer.testing import CliRunner, Result

from mosaic.cli import app
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.expected_entries import read_expected_entries
from mosaic.core.pipeline.refusal import REFUSED_EXIT_CODE
from mosaic.version import DISTRIBUTION_NAME, installed_version
from tests.helpers import expected_record_path, make_dataset

pytestmark = pytest.mark.usefixtures("on_a_local_disk")

PAYLOAD: Final = TypeAdapter(dict[str, object])
TASKS: Final = TypeAdapter(dict[str, list[list[str]]])
BATCH: Final = "array-9001"
USAGE_EXIT_CODE: Final = 2


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    return make_dataset(tmp_path / "dataset")


def entries_file(ds: Dataset, text: str) -> Path:
    """A file of *text*, beside the dataset, for ``--entries``."""
    path = ds.base_dir.parent / "entries.tsv"
    path.write_bytes(text.encode("utf-8"))
    return path


def run_expect(ds: Dataset, text: str, *arguments: str) -> Result:
    """Run ``mosaic runs expect`` over *ds* with *text* as the entries file."""
    return CliRunner().invoke(
        app,
        [
            "runs",
            "expect",
            "-m",
            str(ds.manifest_path),
            "--batch",
            BATCH,
            "--entries",
            str(entries_file(ds, text)),
            "--json",
            *arguments,
        ],
    )


def tasks_in_record(ds: Dataset) -> dict[str, list[list[str]]]:
    """The ``tasks`` of the record on disk, as it is written."""
    on_disk = PAYLOAD.validate_json(
        expected_record_path(ds.base_dir, BATCH).read_bytes()
    )
    return TASKS.validate_python(on_disk["tasks"])


def test_a_line_prefixed_by_a_task_and_a_tab_is_that_tasks_entry(ds: Dataset) -> None:
    result = run_expect(ds, "0\tg:s1\n0\tg:s2\n1\tg:s3\n")

    assert result.exit_code == 0, result.stderr
    assert tasks_in_record(ds) == {
        "0": [["g", "s1"], ["g", "s2"]],
        "1": [["g", "s3"]],
    }


def test_a_line_without_a_task_prefix_belongs_to_the_batch_without_tasks(
    ds: Dataset,
) -> None:
    result = run_expect(ds, "g:s2\ng:s1\n")

    assert result.exit_code == 0, result.stderr
    assert tasks_in_record(ds) == {"": [["g", "s1"], ["g", "s2"]]}


def test_a_bare_sequence_is_an_entry_of_the_empty_group(ds: Dataset) -> None:
    result = run_expect(ds, "s2\ns1\ns1/cam\n")

    assert result.exit_code == 0, result.stderr
    assert tasks_in_record(ds) == {"": [["", "s1"], ["", "s1", "cam"], ["", "s2"]]}


def test_a_camera_suffix_makes_the_entry_a_camera_entry(ds: Dataset) -> None:
    result = run_expect(ds, "0\tg:s1/left\n0\tg:s1/right\n0\tg:s2\n")

    assert result.exit_code == 0, result.stderr
    assert tasks_in_record(ds) == {
        "0": [["g", "s1", "left"], ["g", "s1", "right"], ["g", "s2"]]
    }


def test_a_line_may_end_in_a_carriage_return_and_the_last_may_lack_a_newline(
    ds: Dataset,
) -> None:
    result = run_expect(ds, "0\tg:s1/left\r\n0\tg:s2")

    assert result.exit_code == 0, result.stderr
    assert tasks_in_record(ds) == {"0": [["g", "s1", "left"], ["g", "s2"]]}


def test_the_verb_reports_what_the_record_holds(ds: Dataset) -> None:
    result = run_expect(ds, "0\tg:s1\n0\tg:s2\n1\tg:s3\n")

    payload = PAYLOAD.validate_json(result.stdout)
    record = read_expected_entries(ds.base_dir, BATCH)
    assert record is not None
    assert payload == {
        "status": "expected",
        "batch": BATCH,
        "written_by": record.written_by,
        "at": record.at,
        "entries": 3,
        "tasks": {"0": 2, "1": 1},
    }


def test_written_by_names_the_toolkit_version(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("mosaic.version.installed_version", lambda: "9.8.7")

    result = run_expect(ds, "g:s1\n")

    assert result.exit_code == 0, result.stderr
    record = read_expected_entries(ds.base_dir, BATCH)
    assert record is not None
    assert record.written_by == f"{DISTRIBUTION_NAME} 9.8.7"


def test_written_by_names_the_installed_toolkit_by_default(ds: Dataset) -> None:
    result = run_expect(ds, "g:s1\n")

    assert result.exit_code == 0, result.stderr
    record = read_expected_entries(ds.base_dir, BATCH)
    assert record is not None
    assert record.written_by.startswith(DISTRIBUTION_NAME)
    assert installed_version() in record.written_by


def test_a_second_run_with_the_same_entries_exits_zero_and_keeps_the_record(
    ds: Dataset,
) -> None:
    first = run_expect(ds, "0\tg:s1\n1\tg:s2\n")
    kept = expected_record_path(ds.base_dir, BATCH).read_bytes()

    again = run_expect(ds, "1\tg:s2\n0\tg:s1\n")

    assert first.exit_code == 0, first.stderr
    assert again.exit_code == 0, again.stderr
    assert expected_record_path(ds.base_dir, BATCH).read_bytes() == kept


def test_other_entries_than_the_record_holds_refuse_with_exit_65(ds: Dataset) -> None:
    run_expect(ds, "0\tg:s1\n")
    kept = expected_record_path(ds.base_dir, BATCH).read_bytes()

    result = run_expect(ds, "0\tg:s1\n0\tg:s2\n")

    assert result.exit_code == REFUSED_EXIT_CODE
    payload = PAYLOAD.validate_json(result.stdout)
    assert payload["status"] == "refused"
    assert payload["reason"] == "expected_entries_differ"
    assert BATCH in result.stderr
    assert expected_record_path(ds.base_dir, BATCH).read_bytes() == kept


def test_the_same_entries_under_other_tasks_refuse(ds: Dataset) -> None:
    run_expect(ds, "0\tg:s1\n")

    result = run_expect(ds, "1\tg:s1\n")

    assert result.exit_code == REFUSED_EXIT_CODE
    assert PAYLOAD.validate_json(result.stdout)["reason"] == "expected_entries_differ"


@pytest.mark.parametrize(
    ("text", "line", "why"),
    [
        pytest.param("g:s1\n\ng:s2\n", 2, "blank", id="a-blank-line"),
        pytest.param("g:s1\n   \n", 2, "blank", id="a-line-of-spaces"),
        pytest.param("0\tg:s1\n0\tg:s2\n\n", 3, "blank", id="a-blank-last-line"),
        pytest.param("\ng:s1\n", 1, "blank", id="a-blank-first-line"),
        pytest.param("g:s1\ng:\n", 2, "sequence", id="an-empty-sequence"),
        pytest.param("g:s1\n0\tg:s2/\n", 2, "camera", id="an-empty-camera"),
        pytest.param("g:s1\n\tg:s2\n", 2, "task", id="an-empty-task"),
        pytest.param("0\t\n", 1, "entry", id="a-task-with-no-entry"),
    ],
)
def test_a_blank_or_malformed_line_refuses_naming_its_line_number(
    ds: Dataset, text: str, line: int, why: str
) -> None:
    result = run_expect(ds, text)

    assert result.exit_code == USAGE_EXIT_CODE
    assert f"line {line}" in result.stderr
    assert why in result.stderr
    assert not expected_record_path(ds.base_dir, BATCH).exists()


@pytest.mark.parametrize(
    ("text", "line"),
    [
        pytest.param("0\tg:s1\ng:s2\n", 2, id="an-unprefixed-line-after-prefixed-ones"),
        pytest.param("g:s1\n0\tg:s2\n", 2, id="a-prefixed-line-after-unprefixed-ones"),
        pytest.param(
            "0\tg:s1\n1\tg:s2\ng:s3\n1\tg:s4\n", 3, id="the-first-line-that-differs"
        ),
    ],
)
def test_a_file_mixing_prefixed_and_unprefixed_lines_refuses_at_the_first_odd_line(
    ds: Dataset, text: str, line: int
) -> None:
    result = run_expect(ds, text)

    assert result.exit_code == USAGE_EXIT_CODE
    assert f"line {line}" in result.stderr
    assert "task prefix" in result.stderr
    assert not expected_record_path(ds.base_dir, BATCH).exists()


@pytest.mark.parametrize(
    ("text", "line", "what"),
    [
        pytest.param("0\tg:s1 \n", 1, "entry", id="a-trailing-space-on-the-entry"),
        pytest.param("0\t g:s1\n", 1, "entry", id="a-leading-space-on-the-entry"),
        pytest.param("g:s1\ng:s2 \n", 2, "entry", id="a-trailing-space-without-a-task"),
        pytest.param("0 \tg:s1\n", 1, "task", id="a-trailing-space-on-the-task"),
        pytest.param(
            "0\tg:s1\n 1\tg:s2\n", 2, "task", id="a-leading-space-on-the-task"
        ),
    ],
)
def test_a_task_or_an_entry_with_spaces_around_it_refuses_naming_its_line(
    ds: Dataset, text: str, line: int, what: str
) -> None:
    result = run_expect(ds, text)

    assert result.exit_code == USAGE_EXIT_CODE
    assert f"line {line}" in result.stderr
    assert f"the {what} has spaces around it" in result.stderr
    assert not expected_record_path(ds.base_dir, BATCH).exists()


def test_spaces_inside_a_task_or_an_entry_stay_part_of_it(ds: Dataset) -> None:
    result = run_expect(ds, "a b\tg:s 1\n")

    assert result.exit_code == 0, result.stderr
    assert tasks_in_record(ds) == {"a b": [["g", "s 1"]]}


def test_a_file_without_a_line_refuses(ds: Dataset) -> None:
    result = run_expect(ds, "")

    assert result.exit_code == USAGE_EXIT_CODE
    assert "no entries" in result.stderr
    assert not expected_record_path(ds.base_dir, BATCH).exists()


def test_a_file_that_cannot_be_read_refuses(ds: Dataset) -> None:
    result = CliRunner().invoke(
        app,
        [
            "runs",
            "expect",
            "-m",
            str(ds.manifest_path),
            "--batch",
            BATCH,
            "--entries",
            str(ds.base_dir.parent / "absent.tsv"),
        ],
    )

    assert result.exit_code == USAGE_EXIT_CODE
    assert "absent.tsv" in result.stderr


@pytest.mark.parametrize("missing", ["--batch", "--entries"])
def test_a_missing_option_is_a_usage_error(ds: Dataset, missing: str) -> None:
    arguments = {
        "--batch": BATCH,
        "--entries": str(entries_file(ds, "g:s1\n")),
    }
    del arguments[missing]

    result = CliRunner().invoke(
        app,
        [
            "runs",
            "expect",
            "-m",
            str(ds.manifest_path),
            *(part for pair in arguments.items() for part in pair),
        ],
    )

    assert result.exit_code == USAGE_EXIT_CODE
    assert missing in result.stderr


def test_a_name_that_is_no_batch_is_a_usage_error(ds: Dataset) -> None:
    result = CliRunner().invoke(
        app,
        [
            "runs",
            "expect",
            "-m",
            str(ds.manifest_path),
            "--batch",
            "../escape",
            "--entries",
            str(entries_file(ds, "g:s1\n")),
        ],
    )

    assert result.exit_code == USAGE_EXIT_CODE
    assert "not a name" in result.stderr
    assert not (ds.base_dir / ".mosaic" / "rows").exists()


def test_a_mount_that_refuses_hard_links_exits_one_naming_the_cause(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(source: str | Path, target: str | Path) -> None:
        raise OSError(errno.EPERM, os.strerror(errno.EPERM), str(target))

    monkeypatch.setattr(os, "link", refuse)

    result = run_expect(ds, "g:s1\n")

    assert result.exit_code == 1
    assert "refuses hard links" in result.stderr
    assert not expected_record_path(ds.base_dir, BATCH).exists()


def test_the_verb_given_before_it_takes_the_manifest_of_the_group(ds: Dataset) -> None:
    result = CliRunner().invoke(
        app,
        [
            "runs",
            "-m",
            str(ds.manifest_path),
            "expect",
            "--batch",
            BATCH,
            "--entries",
            str(entries_file(ds, "g:s1\n")),
        ],
    )

    assert result.exit_code == 0, result.stderr
    assert tasks_in_record(ds) == {"": [["g", "s1"]]}
