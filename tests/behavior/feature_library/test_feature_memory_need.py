"""A feature's ``memory_need`` hook answers what its own run-time check counts.

Each comparison runs the feature over a small dataset and records what
``check_memory_headroom`` receives, against what the hook answered from the files
on disk before the run.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from mosaic.behavior.feature_library import (
    helpers,
    sequence_series,
    temporal_stacking,
    xgboost_feature,
)
from mosaic.behavior.feature_library.extract_labeled_templates import (
    ExtractLabeledTemplates,
)
from mosaic.behavior.feature_library.multi_head_classifier import MultiHeadClassifier
from mosaic.behavior.feature_library.sequence_classifier import SequenceClassifier
from mosaic.behavior.feature_library.temporal_stacking import TemporalStackingFeature
from mosaic.behavior.feature_library.xgboost_feature import XgboostFeature
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.graph import Recipe, plan_pipeline, run_pipeline
from mosaic.core.pipeline.memory_need import (
    EntryTable,
    MemoryNeed,
    StepInput,
    UnknownMemoryNeed,
)
from mosaic.core.pipeline.parquet_reader import FooterColumn, read_footer
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.types import InputStream, Result
from mosaic.core.scope import Scope
from tests.helpers import (
    CONVERT_LABELS_STEP,
    CONVERT_TRACKS_STEP,
    MULTI_HEAD_NAMES,
    SPEED_OF_CONVERTED_STEP,
    Interval,
    add_multi_label_labels,
    calms21_dataset,
)

type Check = tuple[int, str, str]

_FRAMES = {"s1": 160, "s2": 240, "s3": 200, "s4": 180}


@dataclass(frozen=True)
class _Upstream:
    """A dataset with heading and speed runs and a labeled templates run."""

    ds: Dataset
    heading: Result
    speed: Result
    pairs: Result
    labeled: Result
    templates: Path

    def entry_files(self, result: Result) -> list[Path]:
        """The entry tables of a run."""
        root = self.ds.get_root("features") / result.feature / str(result.run_id)
        return sorted(root.glob("*.parquet"))


@pytest.fixture(scope="module")
def upstream(tmp_path_factory: pytest.TempPathFactory) -> _Upstream:
    ds = calms21_dataset(
        tmp_path_factory.mktemp("memory-need") / "ds",
        {"train": {"a": _FRAMES}},
        seed=3,
        n_classes=3,
    )
    recipe = Recipe.model_validate(
        {
            "schema_version": 1,
            "name": "templates",
            "steps": [
                CONVERT_TRACKS_STEP,
                CONVERT_LABELS_STEP,
                SPEED_OF_CONVERTED_STEP,
                {
                    "id": "heading",
                    "type": "feature",
                    "feature": "heading",
                    "inputs": ["tracks"],
                    "tracks": {"step": "tracks"},
                    "params": {"method": "two_point", "front_idx": 0, "rear_idx": 3},
                },
                {
                    "id": "pairs",
                    "type": "feature",
                    "feature": "pair-position",
                    "inputs": ["tracks", {"step": "heading"}],
                    "tracks": {"step": "tracks"},
                },
                {
                    "id": "labeled",
                    "type": "feature",
                    "feature": "extract-labeled-templates",
                    "inputs": [{"step": "pairs"}],
                    "params": {
                        "labels": {"step": "labels"},
                        "n_total": 300,
                        "test_fraction": 0.2,
                    },
                },
            ],
        }
    )
    run = run_pipeline(ds, recipe)
    plan = plan_pipeline(ds, recipe)
    results = {
        step_id: Result(
            feature=plan.step(step_id).storage_name,
            run_id=next(o.run_id for o in run.outcomes if o.step_id == step_id),
        )
        for step_id in ("heading", "speed", "pairs", "labeled")
    }
    labeled = results["labeled"]
    templates = (
        ds.get_root("features")
        / labeled.feature
        / str(labeled.run_id)
        / "templates.parquet"
    )
    return _Upstream(
        ds, results["heading"], results["speed"], results["pairs"], labeled, templates
    )


def _record_checks(monkeypatch: pytest.MonkeyPatch, module: ModuleType) -> list[Check]:
    """Record the bytes, description and advice of each headroom check in *module*."""
    seen: list[Check] = []

    def record(estimate: int, name: str, what: str, remedy: str) -> None:
        seen.append((estimate, what, remedy))

    monkeypatch.setattr(module, "check_memory_headroom", record)
    return seen


def _no_input() -> tuple[FooterColumn, ...]:
    raise AssertionError("the hook read an input table")


def _no_entry() -> EntryTable:
    raise AssertionError("the hook read an entry")


def _step_input(
    *,
    files: Sequence[Path] = (),
    templates: Path | None = None,
    input_table: Callable[[], tuple[FooterColumn, ...] | UnknownMemoryNeed] = _no_input,
    fit_due: bool = True,
    several_inputs: bool = False,
    filtered: bool = False,
    neighbor_rows: bool = False,
) -> StepInput:
    """A step input over *files*, the entry tables of the step's one input."""

    def largest() -> EntryTable:
        footers = [read_footer(path) for path in files]
        footer = max(footers, key=lambda each: each.n_rows)
        return EntryTable(footer.n_rows, footer.columns)

    return StepInput(
        fit_due=fit_due,
        several_inputs=several_inputs,
        filtered=filtered,
        neighbor_rows=neighbor_rows,
        artifacts={} if templates is None else {"templates": templates},
        input_table=input_table,
        largest_entry=largest if files else _no_entry,
    )


def _xgboost(
    upstream: _Upstream,
    load: dict[str, object] | None = None,
    overrides: dict[str, object] | None = None,
) -> XgboostFeature:
    templates: dict[str, object] = {
        "feature": upstream.labeled.feature,
        "run_id": upstream.labeled.run_id,
    }
    if load is not None:
        templates["load"] = load
    return XgboostFeature(
        XgboostFeature.Inputs((upstream.pairs,)),
        params={
            "templates": templates,
            "default_class": 0,
            "n_estimators": 3,
            "max_depth": 2,
            "n_jobs": 1,
            **(overrides or {}),
        },
    )


def _assert_xgboost_need(
    upstream: _Upstream,
    feature: XgboostFeature,
    monkeypatch: pytest.MonkeyPatch,
) -> MemoryNeed:
    """Ask the hook, run the step, and compare with what the check received."""
    need = feature.memory_need(_step_input(templates=upstream.templates))
    assert isinstance(need, MemoryNeed), need
    seen = _record_checks(monkeypatch, xgboost_feature)

    _ = run_feature(upstream.ds, feature)

    assert seen == [(need.n_bytes, need.what, need.advice)]
    assert need.bound == "about"
    return need


@pytest.mark.parametrize(
    "params",
    [{}, {"max_rows_per_class": 20}, {"cv_folds": 2}],
    ids=["every-row", "bounded", "cross-validated"],
)
def test_the_xgboost_need_is_what_its_check_receives(
    upstream: _Upstream,
    monkeypatch: pytest.MonkeyPatch,
    params: dict[str, object],
) -> None:
    feature = _xgboost(upstream, overrides=params)

    need = _assert_xgboost_need(upstream, feature, monkeypatch)

    templates = pd.read_parquet(upstream.templates)
    train = templates[templates["split"] == "train"]
    if "max_rows_per_class" in params:
        assert "on 60 rows" in need.what
    else:
        assert f"on {len(train):,} rows" in need.what
    assert 0 < len(train) < len(templates)


def _rewritten_templates(
    upstream: _Upstream, path: Path, frame: pd.DataFrame | None = None
) -> Path:
    """Write *frame*, else the templates of *upstream*, to *path*."""
    templates = pd.read_parquet(upstream.templates) if frame is None else frame
    templates.to_parquet(path, index=False)
    return path


def test_the_bounded_xgboost_need_counts_a_scarce_class_as_it_is(
    upstream: _Upstream, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    templates = pd.read_parquet(upstream.templates)
    train = templates["split"] == "train"
    scarce = templates[train & (templates["label"] == 2)]
    only_tested = templates[~train].assign(label=3)
    assert len(scarce) > 5 and len(only_tested) > 0
    path = _rewritten_templates(
        upstream,
        tmp_path / "templates.parquet",
        pd.concat([templates.drop(scarce.index[5:]), only_tested], ignore_index=True),
    )
    feature = _xgboost(upstream, overrides={"max_rows_per_class": 20})
    need = feature.memory_need(_step_input(templates=path))
    assert isinstance(need, MemoryNeed), need
    seen = _record_checks(monkeypatch, xgboost_feature)

    _ = feature.load_state(tmp_path / "run", {"templates": path}, {})
    feature.fit(InputStream(lambda: iter([]), n_entries=0))

    assert seen == [(need.n_bytes, need.what, need.advice)]
    assert "on 45 rows" in need.what


@pytest.mark.parametrize(
    ("label", "reason"),
    [("walk", "not numeric"), (np.inf, "cannot be converted")],
    ids=["text", "infinite"],
)
def test_an_xgboost_with_a_label_that_is_no_class_names_the_reason(
    upstream: _Upstream, tmp_path: Path, label: str | float, reason: str
) -> None:
    templates = pd.read_parquet(upstream.templates)
    if isinstance(label, str):
        templates["label"] = label
    else:
        templates["label"] = templates["label"].astype(float)
        templates.loc[templates["split"] == "train", "label"] = label
    path = _rewritten_templates(upstream, tmp_path / "templates.parquet", templates)

    need = _xgboost(upstream).memory_need(_step_input(templates=path))

    assert isinstance(need, UnknownMemoryNeed), need
    assert reason in need.because


def test_an_xgboost_counts_the_row_of_a_missing_label_but_no_class_for_it(
    upstream: _Upstream, tmp_path: Path
) -> None:
    templates = pd.read_parquet(upstream.templates)
    templates["label"] = templates["label"].astype(float)
    n_train = int((templates["split"] == "train").sum())
    templates.loc[templates.index[templates["split"] == "train"][0], "label"] = np.nan
    path = _rewritten_templates(upstream, tmp_path / "templates.parquet", templates)

    need = _xgboost(upstream).memory_need(_step_input(templates=path))

    assert isinstance(need, MemoryNeed), need
    assert f"on {n_train:,} rows" in need.what


@pytest.mark.parametrize("state", ["missing", "truncated"])
def test_an_xgboost_whose_templates_cannot_be_read_says_so(
    upstream: _Upstream, tmp_path: Path, state: str
) -> None:
    path = tmp_path / "templates.parquet"
    if state == "truncated":
        whole = upstream.templates.read_bytes()
        _ = path.write_bytes(whole[: len(whole) // 2])

    need = _xgboost(upstream).memory_need(_step_input(templates=path))

    assert isinstance(need, UnknownMemoryNeed), need
    assert "cannot be read" in need.because


def _payload_of_templates(upstream: _Upstream) -> list[str]:
    return helpers.feature_columns(pd.read_parquet(upstream.templates))


@pytest.mark.parametrize("setting", ["columns", "drop_columns"])
def test_the_xgboost_need_follows_the_columns_its_reference_loads(
    upstream: _Upstream, monkeypatch: pytest.MonkeyPatch, setting: str
) -> None:
    payload = _payload_of_templates(upstream)
    load: dict[str, object] = (
        {"columns": [payload[0], payload[1], "label", "split"]}
        if setting == "columns"
        else {"drop_columns": [payload[0]], "numeric_only": False}
    )

    need = _assert_xgboost_need(upstream, _xgboost(upstream, load=load), monkeypatch)

    n_columns = 2 if setting == "columns" else len(payload) - 1
    assert need.what.endswith(f"of {n_columns} columns")


@pytest.mark.parametrize(
    ("load", "named"),
    [
        ({"transpose": True, "numeric_only": False}, "transpose"),
        ({"frame_column": "frame", "numeric_only": False}, "frame_column"),
        ({}, "numeric_only"),
        ({"drop_columns": ["frame"]}, "numeric_only"),
        ({"columns": ["label"]}, "split"),
        ({"drop_columns": ["label"], "numeric_only": False}, "label"),
    ],
    ids=[
        "transpose",
        "frame-column",
        "numeric-only-by-default",
        "drop-columns-alone",
        "no-split",
        "no-label",
    ],
)
def test_an_xgboost_whose_reference_reshapes_the_templates_names_the_setting(
    upstream: _Upstream, load: dict[str, object], named: str
) -> None:
    feature = _xgboost(upstream, load=load)

    need = feature.memory_need(_step_input(templates=upstream.templates))

    assert isinstance(need, UnknownMemoryNeed), need
    assert named in need.because


def test_an_xgboost_without_a_due_fit_opens_no_file(
    upstream: _Upstream, monkeypatch: pytest.MonkeyPatch
) -> None:
    def opened(*_: object, **__: object) -> None:
        raise AssertionError("the hook opened a file")

    for reader in ("read_footer", "iter_column_batches"):
        monkeypatch.setattr(xgboost_feature, reader, opened, raising=False)

    need = _xgboost(upstream).memory_need(
        _step_input(templates=upstream.templates, fit_due=False)
    )

    assert isinstance(need, UnknownMemoryNeed), need
    assert "no fit is due" in need.because


def _temporal_stack(inputs: Result, **params: object) -> TemporalStackingFeature:
    return TemporalStackingFeature(
        TemporalStackingFeature.Inputs((inputs,)), params=params
    )


@pytest.mark.parametrize(
    ("source", "params", "named"),
    [
        ("heading", {}, 0),
        ("heading", {"add_pool": False}, 2),
        ("heading", {"pool_stats": ["mean", "std"], "half": 10}, 0),
        ("speed", {"half": 10}, 0),
    ],
    ids=["defaults", "named-columns", "pooled", "other-input"],
)
def test_the_temporal_stack_need_is_what_its_check_receives(
    upstream: _Upstream,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    params: dict[str, object],
    named: int,
) -> None:
    inputs = upstream.heading if source == "heading" else upstream.speed
    files = upstream.entry_files(inputs)
    assert len(files) == len(_FRAMES)
    if named:
        payload = helpers.feature_columns(pd.read_parquet(files[0]))
        params = {**params, "columns": payload[:named]}
    feature = _temporal_stack(inputs, **params)
    need = feature.memory_need(_step_input(files=files))
    assert isinstance(need, MemoryNeed), need
    seen = _record_checks(monkeypatch, temporal_stacking)

    _ = run_feature(upstream.ds, feature, scope=Scope(groups=["train"]))

    assert len(seen) == len(_FRAMES)
    assert max(seen) == (need.n_bytes, need.what, need.advice)
    assert need.bound == "about"


def _columns(*names: str) -> tuple[FooterColumn, ...]:
    return tuple(FooterColumn(name, "floating", "double") for name in names)


@pytest.mark.parametrize(
    ("params", "facts", "names", "reason"),
    [
        ({}, {"several_inputs": True}, ("a",), "more than one input"),
        (
            {"pair_filter": {"feature": "nearest-neighbor"}},
            {},
            ("a",),
            "pair_filter",
        ),
        ({}, {"filtered": True}, ("a",), "frame or time filter"),
        ({}, {"neighbor_rows": True}, ("a",), "neighbor rows"),
        ({}, {}, ("id1", "id2", "a"), "pair table"),
        ({"columns": ["a", "gone"]}, {}, ("a",), "gone"),
    ],
    ids=[
        "several-inputs",
        "pair-filter",
        "filtered",
        "neighbor-rows",
        "pair-table",
        "missing-column",
    ],
)
def test_a_temporal_stack_without_a_countable_table_names_the_reason(
    params: dict[str, object],
    facts: dict[str, bool],
    names: tuple[str, ...],
    reason: str,
) -> None:
    step = StepInput(
        fit_due=False,
        several_inputs=facts.get("several_inputs", False),
        filtered=facts.get("filtered", False),
        neighbor_rows=facts.get("neighbor_rows", False),
        artifacts={},
        input_table=_no_input,
        largest_entry=lambda: EntryTable(10, _columns(*names)),
    )

    feature = _temporal_stack(Result(feature="upstream"), **params)

    need = feature.memory_need(step)

    assert isinstance(need, UnknownMemoryNeed), need
    assert reason in need.because


def test_the_payload_columns_of_a_footer_are_those_of_its_frame(
    tmp_path: Path,
) -> None:
    frame = pd.DataFrame(
        {
            "frame": np.arange(3),
            "zeta": [0.5, np.nan, 1.5],
            "flag": [True, False, True],
            "name": ["a", "b", "c"],
            "empty": [None, None, None],
            "count": pd.array([1, None, 3], dtype="Int64"),
            "flag_or_null": pd.array([True, None, False], dtype="boolean"),
            "category": pd.Categorical([1, 2, 1]),
            "label": [0, 1, 0],
            "alpha": np.arange(3, dtype=np.uint8),
        },
        index=[5, 7, 9],
    )
    path = tmp_path / "table.parquet"
    frame.to_parquet(path)

    payload = helpers.payload_columns_of_footer(read_footer(path).columns)

    assert payload == helpers.feature_columns(pd.read_parquet(path))
    assert payload == ["alpha", "category", "count", "zeta"]


_NETWORK: dict[str, object] = {
    "device": "cpu",
    "head": "tcn",
    "head_config": {"hidden": 8, "blocks": 2},
    "batch_size": 4,
    "crop_length": 40,
    "min_run": 8,
    "learning_rate": 0.01,
    "steps": 20,
}


def _sequence_classifier(upstream: _Upstream, **params: object) -> SequenceClassifier:
    return SequenceClassifier(
        SequenceClassifier.Inputs((upstream.pairs,)),
        params={
            **_NETWORK,
            "templates": {
                "feature": upstream.labeled.feature,
                "run_id": upstream.labeled.run_id,
            },
            "labels": {"kind": "behavior"},
            "default_class": 0,
            **params,
        },
    )


def _table_of(files: Sequence[Path]) -> Callable[[], tuple[FooterColumn, ...]]:
    return lambda: read_footer(files[0]).columns


def _labeled_train_rows(templates: Path) -> tuple[int, int]:
    """The labeled rows of the train entries of *templates*, and of all entries."""
    provenance = pd.read_parquet(templates.parent / "template_provenance.parquet")
    train = provenance[provenance["split"] == "train"]
    return int(train["labeled_rows"].sum()), int(provenance["labeled_rows"].sum())


@pytest.mark.identity
@pytest.mark.parametrize("named", [0, 3], ids=["every-column", "named-columns"])
def test_the_sequence_classifier_need_is_what_its_preflight_receives(
    upstream: _Upstream, monkeypatch: pytest.MonkeyPatch, named: int
) -> None:
    _ = pytest.importorskip("torch")
    files = upstream.entry_files(upstream.pairs)
    payload = helpers.feature_columns(pd.read_parquet(files[0]))
    params: dict[str, object] = {"columns": payload[:named]} if named else {}
    feature = _sequence_classifier(upstream, **params)
    need = feature.memory_need(
        _step_input(templates=upstream.templates, input_table=_table_of(files))
    )
    assert isinstance(need, MemoryNeed), need
    seen = _record_checks(monkeypatch, sequence_series)

    _ = run_feature(upstream.ds, feature)

    assert seen == [(need.n_bytes, need.what, need.advice)]
    assert need.bound == "about"
    n_train, n_all = _labeled_train_rows(upstream.templates)
    assert 0 < n_train < n_all
    n_columns = named or len(payload)
    assert need.n_bytes == 2 * n_train * (n_columns * 4 + 8)


def _multi_head_labels(shift: int) -> tuple[list[Interval], list[Interval]]:
    bouts: list[Interval] = [
        (0, 1, 1, 10 + shift, 30 + shift),
        (1, 0, 1, 40, 55 + shift),
        (0, -1, 2, 20, 45 + shift),
        (1, -1, 2, 5, 25),
    ]
    scored: list[Interval] = [
        (0, 1, 1, 0, 80),
        (1, 0, 1, 0, 80),
        (0, -1, 2, 0, 80),
        (1, -1, 2, 0, 80),
    ]
    return bouts, scored


@pytest.fixture(scope="module")
def multi_head(tmp_path_factory: pytest.TempPathFactory) -> _Upstream:
    """A dataset of multi-label behaviors with a templates run that has test entries."""
    groups = {"alpha-train": ("a1", "a2"), "beta-train": ("b1", "b2")}
    ds = calms21_dataset(
        tmp_path_factory.mktemp("memory-need-heads") / "ds",
        {g: {"a": {name: 80 for name in names}} for g, names in groups.items()},
        seed=11,
    )
    entries = [(g, name) for g, names in groups.items() for name in names]
    for shift, (group, sequence) in enumerate(entries):
        bouts, scored = _multi_head_labels(shift)
        _ = add_multi_label_labels(
            ds, group, sequence, bouts, scored, names=MULTI_HEAD_NAMES
        )
    recipe = Recipe.model_validate(
        {
            "schema_version": 1,
            "name": "heads",
            "steps": [
                CONVERT_TRACKS_STEP,
                {
                    "id": "heading",
                    "type": "feature",
                    "feature": "heading",
                    "inputs": ["tracks"],
                    "tracks": {"step": "tracks"},
                    "params": {"method": "two_point", "front_idx": 0, "rear_idx": 3},
                },
                {
                    "id": "pairs",
                    "type": "feature",
                    "feature": "pair-position",
                    "inputs": ["tracks", {"step": "heading"}],
                    "tracks": {"step": "tracks"},
                },
                {
                    "id": "labeled",
                    "type": "feature",
                    "feature": "extract-labeled-templates",
                    "inputs": [{"step": "pairs"}],
                    "params": {
                        "labels": {"kind": "behavior", "behavior": "attack"},
                        "n_total": 300,
                        "test_fraction": 0.25,
                    },
                },
            ],
        }
    )
    run = run_pipeline(ds, recipe)
    plan = plan_pipeline(ds, recipe)
    results = {
        step_id: Result(
            feature=plan.step(step_id).storage_name,
            run_id=next(o.run_id for o in run.outcomes if o.step_id == step_id),
        )
        for step_id in ("heading", "pairs", "labeled")
    }
    labeled = results["labeled"]
    templates = (
        ds.get_root("features")
        / labeled.feature
        / str(labeled.run_id)
        / "templates.parquet"
    )
    return _Upstream(
        ds,
        results["heading"],
        results["heading"],
        results["pairs"],
        labeled,
        templates,
    )


@pytest.mark.identity
@pytest.mark.parametrize(
    "category", ["none", "group_prefix"], ids=["no-embedding", "embedded"]
)
def test_the_multi_head_need_is_not_above_what_its_preflight_receives(
    multi_head: _Upstream, monkeypatch: pytest.MonkeyPatch, category: str
) -> None:
    _ = pytest.importorskip("torch")
    files = multi_head.entry_files(multi_head.pairs)
    feature = MultiHeadClassifier(
        MultiHeadClassifier.Inputs((multi_head.pairs,)),
        params={
            **_NETWORK,
            "templates": {
                "feature": multi_head.labeled.feature,
                "run_id": multi_head.labeled.run_id,
            },
            "labels": {"kind": "behavior"},
            "category": category,
        },
    )
    need = feature.memory_need(
        _step_input(templates=multi_head.templates, input_table=_table_of(files))
    )
    assert isinstance(need, MemoryNeed), need
    seen = _record_checks(monkeypatch, sequence_series)

    _ = run_feature(multi_head.ds, feature)

    [(n_bytes, what, advice)] = seen
    n_train, n_all = _labeled_train_rows(multi_head.templates)
    assert 0 < n_train < n_all
    assert (need.what, need.advice) == (what, advice)
    assert need.bound == "at_least"
    # Only the targets, one byte per behavior, are missing from the figure.
    assert n_bytes - need.n_bytes == 2 * n_train * len(MULTI_HEAD_NAMES)
    n_columns = len(helpers.feature_columns(pd.read_parquet(files[0])))
    per_frame = 0 if category == "none" else np.dtype(np.intp).itemsize
    assert need.n_bytes == 2 * n_train * n_columns * 4 + n_train * per_frame
    assert need.n_bytes > 0.8 * n_bytes


def _classifier_needs(
    upstream: _Upstream, step: StepInput
) -> list[MemoryNeed | UnknownMemoryNeed]:
    """The answers of both sequence classifiers over *upstream* to *step*."""
    templates = {
        "feature": upstream.labeled.feature,
        "run_id": upstream.labeled.run_id,
    }
    multi = MultiHeadClassifier(
        MultiHeadClassifier.Inputs((upstream.pairs,)),
        params={**_NETWORK, "templates": templates, "labels": {"kind": "behavior"}},
    )
    return [_sequence_classifier(upstream).memory_need(step), multi.memory_need(step)]


@pytest.mark.parametrize(
    ("state", "reason"),
    [
        ("missing", "template_provenance.parquet"),
        ("truncated", "cannot be read"),
        ("without-split", "cannot be read"),
        ("text-rows", "cannot be read"),
        ("uncounted", "labeled rows"),
    ],
)
def test_templates_without_counted_rows_give_no_need(
    upstream: _Upstream, tmp_path: Path, state: str, reason: str
) -> None:
    provenance = pd.read_parquet(
        upstream.templates.parent / "template_provenance.parquet"
    )
    path = tmp_path / "template_provenance.parquet"
    if state == "truncated":
        provenance.to_parquet(path, index=False)
        whole = path.read_bytes()
        _ = path.write_bytes(whole[: len(whole) // 2])
    elif state == "without-split":
        provenance.drop(columns=["split"]).to_parquet(path, index=False)
    elif state == "text-rows":
        provenance.assign(labeled_rows="many").to_parquet(path, index=False)
    elif state == "uncounted":
        provenance.drop(columns=["labeled_rows"]).to_parquet(path, index=False)

    needs = _classifier_needs(
        upstream,
        _step_input(templates=tmp_path / "templates.parquet"),
    )

    for need in needs:
        assert isinstance(need, UnknownMemoryNeed), need
        assert reason in need.because


def test_several_inputs_without_columns_give_no_need_and_with_columns_do(
    upstream: _Upstream,
) -> None:
    step = _step_input(templates=upstream.templates, several_inputs=True)

    for need in _classifier_needs(upstream, step):
        assert isinstance(need, UnknownMemoryNeed), need
        assert "more than one input" in need.because

    n_train, _ = _labeled_train_rows(upstream.templates)
    need = _sequence_classifier(upstream, columns=["a", "b"]).memory_need(step)
    assert isinstance(need, MemoryNeed), need
    assert need.n_bytes == 2 * n_train * (2 * 4 + 8)
    assert need.what.endswith("2 columns each,")


def test_the_sequence_classifier_needs_pass_on_an_unreadable_input(
    upstream: _Upstream,
) -> None:
    unknown = UnknownMemoryNeed("the input cannot be read")
    step = _step_input(templates=upstream.templates, input_table=lambda: unknown)

    assert _classifier_needs(upstream, step) == [unknown, unknown]


def test_a_sequence_classifier_without_a_due_fit_opens_no_file(
    upstream: _Upstream,
) -> None:
    step = _step_input(templates=upstream.templates.parent / "gone", fit_due=False)

    for need in _classifier_needs(upstream, step):
        assert isinstance(need, UnknownMemoryNeed), need
        assert "no fit is due" in need.because


def test_extract_labeled_templates_says_why_it_has_no_need(
    upstream: _Upstream,
) -> None:
    feature = ExtractLabeledTemplates(
        ExtractLabeledTemplates.Inputs((upstream.pairs,)),
        params={"labels": {"kind": "behavior"}, "n_total": 300},
    )

    need = feature.memory_need(_step_input())

    assert need == UnknownMemoryNeed(
        "the number of labeled rows is only in the label files"
    )
