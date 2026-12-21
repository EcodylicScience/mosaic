"""A feature declares the parquet tables its run root holds, and the names obey one rule.

``run_tables`` sits beside ``report_file``: outside the protocol and outside the
run id. The naming rule is read by the declaration of a definition and by the
conformance test of the registered features, so one function holds it.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import ClassVar

import pandas as pd
import pytest

from mosaic.agent.mcp.local import LocalBackend
from mosaic.agent.mcp.resources import RESOURCES
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import memory_limit, parquet_reader
from mosaic.core.params import Params
from mosaic.core.pipeline.error_kind import ClassifiedError
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.fit_scope import FIT_SCOPE_NAME
from mosaic.core.pipeline.graph import plan_pipeline
from mosaic.core.pipeline.index import feature_index_path, feature_run_root
from mosaic.core.pipeline.preview import RunTablePreview
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.run_errors import RunError
from mosaic.core.pipeline.run_matrix import (
    RunIncomplete,
    RunNotFound,
    RunOutputsGone,
    RunReadInvalid,
    RunTooLarge,
    resolve_run_to_read,
)
from mosaic.core.pipeline.run_tables import (
    RunTablesMissing,
    check_run_tables,
    declared_run_tables,
    declared_tables_of_run,
    load_run_table,
    run_table_name_problems,
    run_table_path,
)
from mosaic.core.pipeline.verify import StateDiff, verify_plan
from mosaic.core.pipeline.types import (
    DependencyLookup,
    Inputs,
    InputStream,
    Result,
    TemplatesRef,
)
from mosaic.core.pipeline.writers import write_parquet_atomic
from mosaic.core.scope import Scope
from tests.helpers import (
    MINIMAL_NAME,
    MINIMAL_SOURCE,
    add_feature_run,
    assert_tree_unchanged,
    copy_of,
    defined_dataset,
    definitions_forgotten,
    fit_result,
    forget_imported_definitions,
    imported_definitions,
    invoke_ok,
    make_dataset,
    scored_classifier_recipe,
    scored_study,
    tree_snapshot,
    write_run_params,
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


def test_a_refit_that_skips_a_declared_table_raises_and_leaves_the_old_one_unserved(
    scenario_dataset: Dataset,
) -> None:
    run_id = _fitted(scenario_dataset)
    root = feature_run_root(scenario_dataset, FIT_DIR, run_id)
    assert (root / TABLE).is_file()
    feature = _TableFit(write_table=False)

    with pytest.raises(RunTablesMissing) as raised:
        _ = run_feature(scenario_dataset, feature, scope=SCOPE, refit=True)

    assert raised.value.run_id == run_id
    assert raised.value.tables == (TABLE,)
    assert "did not write" in str(raised.value)
    assert feature.fits == 1
    assert feature.applied == 0
    assert not (root / TABLE).exists()
    assert not (root / "state.txt").exists()


def test_a_refit_that_rewrites_its_table_serves_it(scenario_dataset: Dataset) -> None:
    run_id = _fitted(scenario_dataset)
    root = feature_run_root(scenario_dataset, FIT_DIR, run_id)
    before = (root / TABLE).stat().st_mtime_ns
    feature = _TableFit()

    result = run_feature(scenario_dataset, feature, scope=SCOPE, refit=True)

    assert result.run_id == run_id
    assert feature.fits == 1
    assert (root / TABLE).stat().st_mtime_ns != before


def test_a_check_names_a_table_the_fit_did_not_write_though_a_file_is_there(
    tmp_path: Path,
) -> None:
    feature = _ThreeTables()
    for name in feature.run_tables:
        _ = write_parquet_atomic(pd.DataFrame({"x": [1]}), tmp_path / name)

    with pytest.raises(RunTablesMissing) as raised:
        check_run_tables(feature, tmp_path, "abc123", written=["b.parquet"])

    assert raised.value.tables == ("a.parquet", "c.parquet")
    assert "did not write" in str(raised.value)
    check_run_tables(
        feature, tmp_path, "abc123", written=["a.parquet", "b.parquet", "c.parquet"]
    )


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


CONFUSION = "confusion.parquet"
BUILT_IN_STORAGE = "evaluate-labels__from__tracks"
BUILT_IN_RUN = "0.1-0123456789"
ENTRIES = (("g", "s1"),)
STORED = pd.DataFrame(
    {
        "count": pd.Series([3, 1, 4], dtype="int64"),
        "share": pd.Series([0.25, 0.5, 0.75], dtype="float32"),
        "label": ["walk", "rest", "turn"],
    }
)


@pytest.fixture
def forgotten_definitions() -> Iterator[None]:
    """Remove the definition modules a test imported, and the caches it filled."""
    with definitions_forgotten():
        yield


def _with_table(root: Path, name: str = CONFUSION) -> None:
    """Write :data:`STORED` as the run table *name* under *root*."""
    _ = write_parquet_atomic(STORED, root / name)


def _built_in_run(ds: Dataset, run_id: str = BUILT_IN_RUN) -> Path:
    """A finished run of ``evaluate-labels`` holding its declared table."""
    root = add_feature_run(ds, BUILT_IN_STORAGE, run_id, ENTRIES)
    _with_table(root)
    return root


def _built_in_result(run_id: str | None = BUILT_IN_RUN) -> Result[str]:
    return Result(feature=BUILT_IN_STORAGE, run_id=run_id)


@pytest.fixture
def built_in(tmp_path: Path) -> Dataset:
    ds = make_dataset(tmp_path / "ds")
    _ = _built_in_run(ds)
    return ds


def _unfinish(ds: Dataset, storage: str) -> None:
    """Blank the finish time of every row of the feature's index."""
    path = feature_index_path(ds, storage)
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows["finished_at"] = ""
    rows.to_csv(path, index=False)


def test_a_built_in_run_declares_the_tables_of_its_class(built_in: Dataset) -> None:
    assert declared_tables_of_run(built_in, BUILT_IN_STORAGE, BUILT_IN_RUN) == (
        CONFUSION,
    )


def test_a_run_no_dataset_holds_is_not_found(built_in: Dataset) -> None:
    with pytest.raises(RunNotFound) as raised:
        _ = declared_tables_of_run(built_in, BUILT_IN_STORAGE, "0.1-ffffffffff")

    assert raised.value.run_id == "0.1-ffffffffff"
    assert raised.value.feature == BUILT_IN_STORAGE


def test_a_feature_with_no_runs_is_not_found(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")

    with pytest.raises(RunNotFound):
        _ = declared_tables_of_run(ds, BUILT_IN_STORAGE, BUILT_IN_RUN)


def test_a_params_file_of_broken_json_is_invalid_and_names_the_file(
    built_in: Dataset,
) -> None:
    root = feature_run_root(built_in, BUILT_IN_STORAGE, BUILT_IN_RUN)
    _ = (root / "params.json").write_text("{not json", encoding="utf-8")

    with pytest.raises(RunReadInvalid) as raised:
        _ = declared_tables_of_run(built_in, BUILT_IN_STORAGE, BUILT_IN_RUN)

    assert str(root / "params.json") in str(raised.value)


def test_a_built_in_whose_slug_names_no_class_declares_no_table(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    root = add_feature_run(ds, "retired-feature__from__tracks", BUILT_IN_RUN, ENTRIES)
    _with_table(root)

    assert (
        declared_tables_of_run(ds, "retired-feature__from__tracks", BUILT_IN_RUN) == ()
    )
    with pytest.raises(RunReadInvalid):
        _ = run_table_path(ds, "retired-feature__from__tracks", BUILT_IN_RUN, CONFUSION)


def test_a_definition_storage_whose_run_records_no_definition_is_invalid(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    storage = f"def.{MINIMAL_NAME}__from__tracks"
    _ = add_feature_run(ds, storage, BUILT_IN_RUN, ENTRIES)

    with pytest.raises(RunReadInvalid) as raised:
        _ = declared_tables_of_run(ds, storage, BUILT_IN_RUN)

    assert "records no definition" in str(raised.value)


def test_a_definition_run_whose_version_has_no_sidecar_is_invalid(
    tmp_path: Path, forgotten_definitions: None
) -> None:
    ds = defined_dataset(tmp_path, {MINIMAL_NAME: MINIMAL_SOURCE})
    storage = f"def.{MINIMAL_NAME}__from__tracks"
    root = add_feature_run(ds, storage, BUILT_IN_RUN, ENTRIES)
    write_run_params(root, {"_definition": {"name": MINIMAL_NAME, "digest": "a" * 64}})

    with pytest.raises(RunReadInvalid):
        _ = declared_tables_of_run(ds, storage, BUILT_IN_RUN)
    assert imported_definitions() == []


def test_a_name_outside_the_declaration_lists_the_declared_tables(
    built_in: Dataset,
) -> None:
    with pytest.raises(RunReadInvalid) as raised:
        _ = run_table_path(built_in, BUILT_IN_STORAGE, BUILT_IN_RUN, "other.parquet")

    assert CONFUSION in str(raised.value)
    assert "other.parquet" in str(raised.value)


def test_a_run_whose_rows_lack_a_finish_time_is_incomplete(built_in: Dataset) -> None:
    _unfinish(built_in, BUILT_IN_STORAGE)

    with pytest.raises(RunIncomplete) as raised:
        _ = run_table_path(built_in, BUILT_IN_STORAGE, BUILT_IN_RUN, CONFUSION)

    assert raised.value.run_id == BUILT_IN_RUN


def test_a_table_gone_from_the_root_is_outputs_gone_and_names_the_file(
    built_in: Dataset,
) -> None:
    root = feature_run_root(built_in, BUILT_IN_STORAGE, BUILT_IN_RUN)
    (root / CONFUSION).unlink()

    with pytest.raises(RunOutputsGone) as raised:
        _ = run_table_path(built_in, BUILT_IN_STORAGE, BUILT_IN_RUN, CONFUSION)

    assert CONFUSION in str(raised.value)


def test_the_path_is_the_table_of_the_run_root(built_in: Dataset) -> None:
    path = run_table_path(built_in, BUILT_IN_STORAGE, BUILT_IN_RUN, CONFUSION)

    assert (
        path == feature_run_root(built_in, BUILT_IN_STORAGE, BUILT_IN_RUN) / CONFUSION
    )


def test_the_declaration_is_checked_before_the_run_is_finished(
    built_in: Dataset,
) -> None:
    _unfinish(built_in, BUILT_IN_STORAGE)

    with pytest.raises(RunReadInvalid):
        _ = run_table_path(built_in, BUILT_IN_STORAGE, BUILT_IN_RUN, "other.parquet")


def test_the_table_is_read_at_its_stored_dtypes(built_in: Dataset) -> None:
    table = load_run_table(built_in, _built_in_result(), CONFUSION)

    assert list(table.columns) == ["count", "share", "label"]
    assert table["count"].dtype == "int64"
    assert table["share"].dtype == "float32"
    assert pd.api.types.is_string_dtype(table["label"])
    pd.testing.assert_frame_equal(table, STORED)


def test_columns_as_a_name_read_that_column_alone(built_in: Dataset) -> None:
    table = load_run_table(built_in, _built_in_result(), CONFUSION, columns="share")

    assert list(table.columns) == ["share"]
    assert table["share"].dtype == "float32"


def test_columns_as_a_list_come_in_file_order(built_in: Dataset) -> None:
    table = load_run_table(
        built_in, _built_in_result(), CONFUSION, columns=["label", "count"]
    )

    assert list(table.columns) == ["count", "label"]


def test_a_column_the_footer_lacks_lists_the_columns_of_the_table(
    built_in: Dataset,
) -> None:
    with pytest.raises(RunReadInvalid) as raised:
        _ = load_run_table(
            built_in, _built_in_result(), CONFUSION, columns=["count", "missing"]
        )

    assert "missing" in str(raised.value)
    for column in STORED.columns:
        assert column in str(raised.value)
    assert raised.value.columns == tuple(STORED.columns)


def test_a_table_too_large_for_the_memory_left_is_refused(
    built_in: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(memory_limit, "usable_memory_bytes", lambda: (1024, 16))

    with pytest.raises(RunTooLarge) as raised:
        _ = load_run_table(built_in, _built_in_result(), CONFUSION)

    assert raised.value.run_id == BUILT_IN_RUN


def test_the_refusal_prints_its_sizes_in_decimal_units(
    built_in: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        memory_limit, "usable_memory_bytes", lambda: (10**10, 2 * 10**9)
    )

    def decoded(path: Path, columns: Sequence[str]) -> int:
        return 3 * 10**9

    monkeypatch.setattr(parquet_reader, "decoded_bytes", decoded)

    with pytest.raises(RunTooLarge) as raised:
        _ = load_run_table(built_in, _built_in_result(), CONFUSION)

    assert "about 6.0 GB while pandas" in str(raised.value)
    assert "only 2.0 GB of memory" in str(raised.value)


def test_a_host_that_reports_no_memory_reads_the_table(
    built_in: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(memory_limit, "usable_memory_bytes", lambda: (0, 0))

    table = load_run_table(built_in, _built_in_result(), CONFUSION)

    assert len(table) == len(STORED)


def test_an_unpinned_read_takes_the_run_the_unpinned_rule_names(
    built_in: Dataset,
) -> None:
    result = _built_in_result(None)

    assert resolve_run_to_read(built_in, result) == BUILT_IN_RUN
    table = load_run_table(built_in, result, CONFUSION)

    pd.testing.assert_frame_equal(table, STORED)


def test_a_pinned_read_names_a_run_of_the_index_only(built_in: Dataset) -> None:
    with pytest.raises(RunNotFound):
        _ = load_run_table(built_in, _built_in_result("0.1-ffffffffff"), CONFUSION)


def test_a_feature_with_no_index_is_not_found(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")

    with pytest.raises(RunNotFound):
        _ = load_run_table(ds, _built_in_result(None), CONFUSION)


def test_a_built_in_run_of_a_linked_dataset_reads_through_the_link(
    tmp_path: Path,
) -> None:
    source = make_dataset(tmp_path / "source", name="source")
    _ = _built_in_run(source)
    copy = copy_of(source, tmp_path / "copy")

    assert declared_tables_of_run(copy, BUILT_IN_STORAGE, BUILT_IN_RUN) == (CONFUSION,)
    table = load_run_table(copy, _built_in_result(), CONFUSION)

    pd.testing.assert_frame_equal(table, STORED)
    assert not feature_run_root(copy, BUILT_IN_STORAGE, BUILT_IN_RUN).exists()


DEFINED_TABLE = "table.parquet"
DEFINING_SOURCE = MINIMAL_SOURCE.replace(
    "    consumed_roots = ()\n",
    f"    consumed_roots = ()\n    run_tables = ({DEFINED_TABLE!r},)\n",
)
"""``MINIMAL_SOURCE`` declaring one run table."""

NEWER_SOURCE = MINIMAL_SOURCE + "# A newer version that declares no table.\n"


def _definition_run(ds: Dataset) -> Result[str]:
    """Run the current version of the definition, and give it its table."""
    result = fit_result(ds, f"def:{MINIMAL_NAME}", ENTRIES[0])
    assert result.run_id is not None
    _with_table(feature_run_root(ds, result.feature, result.run_id), DEFINED_TABLE)
    return result


def _defined_after_a_newer_version(tmp_path: Path) -> tuple[Dataset, Result[str]]:
    """A run of the version that declares the table, then a newer version without it."""
    from mosaic.core.pipeline.definitions.define import define_feature

    assert DEFINING_SOURCE != MINIMAL_SOURCE
    ds = defined_dataset(tmp_path, {MINIMAL_NAME: DEFINING_SOURCE})
    result = _definition_run(ds)
    _ = define_feature(ds, MINIMAL_NAME, NEWER_SOURCE)
    return ds, result


def test_a_definition_run_reads_through_its_pinned_version_after_a_newer_one(
    tmp_path: Path, forgotten_definitions: None
) -> None:
    ds, result = _defined_after_a_newer_version(tmp_path)
    assert result.run_id is not None
    forget_imported_definitions()
    before = tree_snapshot(ds.base_dir)

    declared = declared_tables_of_run(ds, result.feature, result.run_id)
    table = load_run_table(ds, result, DEFINED_TABLE)

    assert declared == (DEFINED_TABLE,)
    pd.testing.assert_frame_equal(table, STORED)
    assert imported_definitions() == []
    assert_tree_unchanged(ds.base_dir, before)


def test_a_definition_run_of_a_linked_dataset_is_refused(
    tmp_path: Path, forgotten_definitions: None
) -> None:
    source = defined_dataset(tmp_path / "defined", {MINIMAL_NAME: DEFINING_SOURCE})
    result = _definition_run(source)
    assert result.run_id is not None
    _ = _built_in_run(source)
    copy = copy_of(source, tmp_path / "copy")
    forget_imported_definitions()
    before = tree_snapshot(copy.base_dir)

    assert (
        feature_run_root(source, result.feature, result.run_id) / DEFINED_TABLE
    ).is_file()
    with pytest.raises(RunReadInvalid):
        _ = declared_tables_of_run(copy, result.feature, result.run_id)
    with pytest.raises(RunReadInvalid):
        _ = load_run_table(copy, result, DEFINED_TABLE)
    assert len(load_run_table(copy, _built_in_result(), CONFUSION)) == len(STORED)
    assert imported_definitions() == []
    assert_tree_unchanged(copy.base_dir, before)


def test_the_newer_version_declares_none_of_the_tables_of_the_run(
    tmp_path: Path, forgotten_definitions: None
) -> None:
    from mosaic.core.pipeline.definitions.scope import definition_scope
    from mosaic.core.pipeline.graph.resolve import feature_class_for_slug

    ds, _ = _defined_after_a_newer_version(tmp_path)

    with definition_scope(ds, load=False):
        current = feature_class_for_slug(f"def:{MINIMAL_NAME}")

    assert current is not None
    assert declared_run_tables(current) == ()


def test_a_read_of_a_built_in_run_writes_nothing(built_in: Dataset) -> None:
    before = tree_snapshot(built_in.base_dir)

    _ = declared_tables_of_run(built_in, BUILT_IN_STORAGE, BUILT_IN_RUN)
    _ = load_run_table(built_in, _built_in_result(), CONFUSION)
    _ = load_run_table(built_in, _built_in_result(None), CONFUSION, columns="count")

    assert_tree_unchanged(built_in.base_dir, before)


def test_the_package_binds_the_reader_on_access() -> None:
    import mosaic.core.pipeline as package

    assert package.load_run_table is load_run_table
    assert package.declared_run_tables is declared_run_tables
    assert package.declared_tables_of_run is declared_tables_of_run


# ------------------------------------------------------------------ acceptance

SCORED_COLUMNS = ["label", "predicted_0", "predicted_1"]
SCORED_FRAMES = 3 * 90
"""The frames of :func:`scored_study`, each counted once in its confusion table."""


def test_a_confusion_table_reads_alike_through_the_library_cli_and_resource_and_verifies(
    tmp_path: Path,
) -> None:
    dataset, ref = scored_study(tmp_path / "study")
    uuid = dataset.manifest.uuid
    assert uuid is not None

    library = load_run_table(
        dataset, Result(feature=ref.name, run_id=ref.run_id), CONFUSION
    )
    cli = RunTablePreview.model_validate_json(
        invoke_ok(
            [
                "preview",
                f"feature/{ref.name}/{ref.run_id}",
                "--manifest",
                str(dataset.manifest_path),
                "--table",
                CONFUSION,
                "--json",
            ]
        ).stdout
    )
    (spec,) = (spec for spec in RESOURCES if spec.name == "run-table")
    resource = RunTablePreview.model_validate_json(
        spec.read(
            LocalBackend([dataset.manifest_path], warm=False),
            {
                "id": uuid,
                "name": ref.name,
                "run_id": ref.run_id,
                "table": CONFUSION,
            },
        ).text
    )

    rows = library.values.tolist()
    assert list(library.columns) == SCORED_COLUMNS
    assert [row[0] for row in rows] == [0, 1]
    assert sum(sum(row[1:]) for row in rows) == SCORED_FRAMES
    for preview in (cli, resource):
        assert preview.table == CONFUSION
        assert list(preview.read_columns) == SCORED_COLUMNS
        assert [list(row) for row in preview.rows] == rows
        assert preview.n_rows == len(rows)
    report = verify_plan(dataset, plan_pipeline(dataset, scored_classifier_recipe()))
    score = next(verdict for verdict in report.steps if verdict.step == "score")
    assert score.status == "ok"
    assert [state for state in score.state if state.file == CONFUSION] == [
        StateDiff(file=CONFUSION, status="ok", max_abs_diff=0.0, detail="")
    ]
