"""A feature declares the parquet tables its run root holds, and the names obey one rule.

``run_tables`` sits beside ``report_file``: outside the protocol and outside the
run id. The naming rule is read by the declaration of a definition and by the
conformance test of the registered features, so one function holds it.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.params import Params
from mosaic.core.pipeline.error_kind import ClassifiedError
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.fit_scope import FIT_SCOPE_NAME
from mosaic.core.pipeline.index import feature_index_path, feature_run_root
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.run_errors import RunError
from mosaic.core.pipeline.run_tables import (
    RunTablesMissing,
    check_run_tables,
    declared_run_tables,
    run_table_name_problems,
)
from mosaic.core.pipeline.types import (
    DependencyLookup,
    Inputs,
    InputStream,
    TemplatesRef,
)
from mosaic.core.pipeline.writers import write_parquet_atomic
from mosaic.core.scope import Scope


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


TABLE = "table.parquet"
FIT_DIR = "run-tables-fit__from__tracks"
APPLY_DIR = "run-tables-apply__from__tracks"
SCOPE = Scope(sequences=["seq_a"])


class _NoParams(Params):
    pass


class _ModelParams(Params):
    model: TemplatesRef = TemplatesRef()


class _TableFit:
    """A scope-dependent fitter declaring ``table.parquet``.

    ``save_state`` writes ``state.txt`` always and the table when *write_table*
    is set.
    """

    name = "run-tables-fit"
    version = "0.1"
    parallelizable = False
    accepts_overlap = False
    emits: EmitsLevel = "as-input"
    consumed_roots: tuple[str, ...] = ()
    scope_dependent = True
    run_tables: ClassVar[tuple[str, ...]] = (TABLE,)

    def __init__(self, *, write_table: bool = True) -> None:
        self.inputs = Inputs(("tracks",))
        self.params = _NoParams()
        self.write_table = write_table
        self.fits = 0
        self.applied = 0

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        return (run_root / "state.txt").exists()

    def fit(self, inputs: InputStream) -> None:
        self.fits += 1

    def save_state(self, run_root: Path) -> None:
        run_root.mkdir(parents=True, exist_ok=True)
        _ = (run_root / "state.txt").write_text("fitted")
        if self.write_table:
            _ = write_parquet_atomic(pd.DataFrame({"x": [0.0, 1.0]}), run_root / TABLE)

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        self.applied += 1
        return df


class _TableFreeFit(_TableFit):
    """The same fitter declaring no table, whose save writes none."""

    name = "run-tables-fit"
    run_tables: ClassVar[tuple[str, ...]] = ()


class _ThreeTables(_TableFit):
    """The same fitter declaring three tables."""

    run_tables: ClassVar[tuple[str, ...]] = ("a.parquet", "b.parquet", "c.parquet")


class _TableApply:
    """Applies the fit's artifact given as ``model``, and fits nothing.

    It declares the table too, and its own root never holds one: an apply run
    writes no tables.
    """

    name = "run-tables-apply"
    version = "0.1"
    parallelizable = False
    accepts_overlap = False
    emits: EmitsLevel = "as-input"
    consumed_roots: tuple[str, ...] = ()
    scope_dependent = False
    run_tables: ClassVar[tuple[str, ...]] = (TABLE,)

    def __init__(self, fit_run_id: str) -> None:
        self.inputs = Inputs(("tracks",))
        self.params = _ModelParams(
            model=TemplatesRef(feature=FIT_DIR, run_id=fit_run_id, pattern=TABLE)
        )
        self.fits = 0
        self.applied = 0
        self.loaded_from: Path | None = None

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        self.loaded_from = artifact_paths.get("model")
        return self.loaded_from is not None

    def fit(self, inputs: InputStream) -> None:
        raise AssertionError("an apply run fits nothing")

    def save_state(self, run_root: Path) -> None:
        raise AssertionError("an apply run saves no state")

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        self.applied += 1
        return df


def _output_rows(ds: Dataset, storage: str) -> int:
    """The rows of the feature's index, zero before any run wrote one."""
    path = feature_index_path(ds, storage)
    return len(pd.read_csv(path)) if path.is_file() else 0


def _fitted(ds: Dataset) -> str:
    """Run the fitter over ``seq_a`` with its table, and return the run id."""
    run_id = run_feature(ds, _TableFit(), scope=SCOPE).run_id
    assert run_id is not None
    return run_id


def test_a_check_names_the_storage_the_run_and_every_missing_table(
    tmp_path: Path,
) -> None:
    feature = _ThreeTables()
    _ = write_parquet_atomic(pd.DataFrame({"x": [1]}), tmp_path / "b.parquet")

    with pytest.raises(RunTablesMissing) as raised:
        check_run_tables(feature, tmp_path, "abc123")

    assert raised.value.feature == FIT_DIR
    assert raised.value.run_id == "abc123"
    assert raised.value.tables == ("a.parquet", "c.parquet")
    message = str(raised.value)
    assert FIT_DIR in message
    assert "abc123" in message
    assert "a.parquet" in message
    assert "c.parquet" in message
    assert "b.parquet" not in message


def test_a_check_returns_when_every_declared_table_is_present(tmp_path: Path) -> None:
    _ = write_parquet_atomic(pd.DataFrame({"x": [1]}), tmp_path / TABLE)
    check_run_tables(_TableFit(), tmp_path, "abc123")


def test_a_check_returns_for_a_feature_declaring_none(tmp_path: Path) -> None:
    check_run_tables(_TableFreeFit(), tmp_path / "absent", "abc123")


def test_a_fit_missing_a_declared_table_raises_before_any_entry_is_applied(
    scenario_dataset: Dataset,
) -> None:
    feature = _TableFit(write_table=False)

    with pytest.raises(RunTablesMissing) as raised:
        _ = run_feature(scenario_dataset, feature, scope=SCOPE)

    assert raised.value.tables == (TABLE,)
    assert raised.value.feature == FIT_DIR
    assert raised.value.run_id is not None
    root = feature_run_root(scenario_dataset, FIT_DIR, raised.value.run_id)
    assert feature.fits == 1
    assert feature.applied == 0
    assert _output_rows(scenario_dataset, FIT_DIR) == 0
    assert not (root / FIT_SCOPE_NAME).exists()
    assert not (root / "state.txt").exists()
    assert not (root / TABLE).exists()


def test_a_second_run_fits_again_and_raises_again_with_no_output_row(
    scenario_dataset: Dataset,
) -> None:
    feature = _TableFit(write_table=False)
    for _ in range(2):
        with pytest.raises(RunTablesMissing):
            _ = run_feature(scenario_dataset, feature, scope=SCOPE)

    assert feature.fits == 2
    assert feature.applied == 0
    assert _output_rows(scenario_dataset, FIT_DIR) == 0


def test_a_fit_that_writes_its_table_after_a_refused_one_serves_its_entries(
    scenario_dataset: Dataset,
) -> None:
    with pytest.raises(RunTablesMissing):
        _ = run_feature(scenario_dataset, _TableFit(write_table=False), scope=SCOPE)

    run_id = _fitted(scenario_dataset)

    root = feature_run_root(scenario_dataset, FIT_DIR, run_id)
    assert (root / TABLE).is_file()
    assert (root / FIT_SCOPE_NAME).is_file()
    assert _output_rows(scenario_dataset, FIT_DIR) == 1


def test_the_load_path_raises_after_the_table_is_removed_from_a_fitted_root(
    scenario_dataset: Dataset,
) -> None:
    run_id = _fitted(scenario_dataset)
    (feature_run_root(scenario_dataset, FIT_DIR, run_id) / TABLE).unlink()
    feature = _TableFit()

    with pytest.raises(RunTablesMissing) as raised:
        _ = run_feature(scenario_dataset, feature, scope=SCOPE)

    assert raised.value.run_id == run_id
    assert raised.value.tables == (TABLE,)
    assert feature.fits == 0
    assert feature.applied == 0


def test_a_model_loaded_from_the_fit_applies_over_a_root_without_a_fit_record(
    scenario_dataset: Dataset,
) -> None:
    fit_run = _fitted(scenario_dataset)
    apply = _TableApply(fit_run)

    result = run_feature(scenario_dataset, apply, scope=SCOPE)

    assert result.run_id is not None
    root = feature_run_root(scenario_dataset, APPLY_DIR, result.run_id)
    assert not (root / FIT_SCOPE_NAME).exists()
    assert not (root / TABLE).exists()
    assert apply.loaded_from == (
        feature_run_root(scenario_dataset, FIT_DIR, fit_run) / TABLE
    )
    assert apply.applied == 1
    assert _output_rows(scenario_dataset, APPLY_DIR) == 1


def test_a_fitter_declaring_no_table_runs_as_before(scenario_dataset: Dataset) -> None:
    feature = _TableFreeFit(write_table=False)

    result = run_feature(scenario_dataset, feature, scope=SCOPE)

    assert result.run_id is not None
    assert feature.fits == 1
    assert _output_rows(scenario_dataset, FIT_DIR) == 1
