"""A feature declares the parquet tables its run root holds, and the names obey one rule.

``run_tables`` sits beside ``report_file``: outside the protocol and outside the
run id. The naming rule is read by the declaration of a definition and by the
conformance test of the registered features, so one function holds it.
"""

from __future__ import annotations

from typing import ClassVar

import pytest

from mosaic.core.pipeline.error_kind import ClassifiedError
from mosaic.core.pipeline.run_errors import RunError
from mosaic.core.pipeline.run_tables import (
    RunTablesMissing,
    declared_run_tables,
    run_table_name_problems,
)


class _Declaring:
    run_tables: ClassVar[tuple[str, ...]] = ("a.parquet", "b.parquet")


class _Undeclaring:
    pass


class _DeclaringAList:
    run_tables: ClassVar[list[str]] = ["a.parquet"]


class _DeclaringANonText:
    run_tables: ClassVar[tuple[object, ...]] = ("a.parquet", 3)


def test_a_valid_tuple_has_no_problem() -> None:
    assert run_table_name_problems(("a.parquet", "b.parquet"), report_file="") == []


def test_an_empty_tuple_has_no_problem() -> None:
    assert run_table_name_problems((), report_file="") == []


@pytest.mark.parametrize("name", ["sub/a.parquet", "sub\\a.parquet", "a\0.parquet"])
def test_a_separator_or_nul_is_one_problem(name: str) -> None:
    problems = run_table_name_problems((name,), report_file="")
    assert len(problems) == 1
    assert "one path component" in problems[0]


@pytest.mark.parametrize("name", ["..", ".", "../a.parquet"])
def test_a_dot_component_is_one_problem(name: str) -> None:
    problems = run_table_name_problems((name,), report_file="")
    assert len(problems) == 1
    assert "one path component" in problems[0]


def test_a_name_without_the_parquet_suffix_is_one_problem() -> None:
    problems = run_table_name_problems(("a.csv",), report_file="")
    assert len(problems) == 1
    assert ".parquet" in problems[0]


def test_a_repeated_name_is_one_problem() -> None:
    problems = run_table_name_problems(("a.parquet", "a.parquet"), report_file="")
    assert len(problems) == 1
    assert "more than once" in problems[0]


def test_the_report_file_is_one_problem() -> None:
    problems = run_table_name_problems(
        ("report.parquet",), report_file="report.parquet"
    )
    assert len(problems) == 1
    assert "report_file" in problems[0]


@pytest.mark.parametrize("name", ["params.json", "fit_scope.json", ".identity_scheme"])
def test_a_file_the_engine_writes_is_one_problem(name: str) -> None:
    problems = run_table_name_problems((name,), report_file="")
    assert len(problems) == 1
    assert "engine writes" in problems[0]


def test_a_name_that_is_not_text_is_one_problem() -> None:
    problems = run_table_name_problems(("a.parquet", 3, None), report_file="")
    assert len(problems) == 2
    assert all("not text" in problem for problem in problems)


def test_a_problem_is_reported_for_each_broken_name() -> None:
    problems = run_table_name_problems(
        ("a/b.parquet", "ok.parquet", "c.csv"), report_file=""
    )
    assert len(problems) == 2


def test_declared_run_tables_of_a_class() -> None:
    assert declared_run_tables(_Declaring) == ("a.parquet", "b.parquet")


def test_declared_run_tables_of_an_instance() -> None:
    assert declared_run_tables(_Declaring()) == ("a.parquet", "b.parquet")


def test_declared_run_tables_of_an_undeclared_class_is_empty() -> None:
    assert declared_run_tables(_Undeclaring) == ()
    assert declared_run_tables(_Undeclaring()) == ()


def test_declared_run_tables_hides_a_list() -> None:
    assert declared_run_tables(_DeclaringAList) == ()


def test_declared_run_tables_hides_a_tuple_with_a_non_text_name() -> None:
    assert declared_run_tables(_DeclaringANonText) == ()


def test_run_tables_missing_is_a_classified_run_error_and_names_its_tables() -> None:
    error = RunTablesMissing(
        "gone", feature="f", run_id="abc", tables=("a.parquet", "b.parquet")
    )
    assert isinstance(error, RunError)
    assert isinstance(error, ClassifiedError)
    assert isinstance(error, FileNotFoundError)
    assert error.error_kind == "conflict"
    assert error.error_detail() == {
        "feature": "f",
        "run_id": "abc",
        "tables": ["a.parquet", "b.parquet"],
    }
