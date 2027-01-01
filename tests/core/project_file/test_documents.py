"""The documents that a project file records."""

from __future__ import annotations

from typing import get_args

import pytest
from pydantic import ValidationError

from mosaic.cli._project_file import REASON_PHRASES, echo_report
from mosaic.core.project_file.documents import (
    KeptPath,
    KeptReason,
    LeftOut,
    LeftOutReason,
    Report,
)

_NEWER = (
    '{"left_out": [{"path": "_tracking", "reason": "process_state", "bytes": 2}],'
    ' "extras": []}'
)


def test_a_report_refuses_a_key_that_it_does_not_declare() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        _ = Report.model_validate_json(_NEWER)


def test_a_reader_of_a_report_ignores_more_keys_at_every_level() -> None:
    report = Report.model_validate_json(_NEWER, extra="ignore")

    assert [(item.path, item.reason) for item in report.left_out] == [
        ("_tracking", "process_state")
    ]


def test_every_reason_that_a_report_records_has_a_phrase() -> None:
    written = {*get_args(LeftOutReason), *get_args(KeptReason)}

    assert written <= {*REASON_PHRASES}


def test_a_reason_without_a_phrase_is_printed_as_unknown(
    capsys: pytest.CaptureFixture[str],
) -> None:
    report = Report(
        left_out=(LeftOut(path="a", reason="new_rule"),),
        kept_paths=(KeptPath(file="f", field="g", path="p", reason="other_rule"),),
    )

    echo_report(report, member_sizes=None)

    printed = capsys.readouterr().out
    assert "a (unknown reason 'new_rule')" in printed
    assert "f g: p (unknown reason 'other_rule')" in printed


def test_a_line_of_left_out_paths_has_a_count() -> None:
    report = Report.model_validate_json(
        '{"left_out": [{"path": "_tracking", "reason": "process_state", "count": 7},'
        ' {"path": "a.csv", "reason": "missing"}]}'
    )

    assert [item.count for item in report.left_out] == [7, 1]
