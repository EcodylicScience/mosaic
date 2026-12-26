"""A run that applied a model, named as a model, is refused with the run that fitted it."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

import pytest
from pydantic import BaseModel

from mosaic.behavior.feature_library.registry import FEATURES
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.definitions.store import (
    DefinitionModelMissing,
    DefinitionModelRefused,
)
from mosaic.core.pipeline.graph import (
    Recipe,
    RecipeRefused,
    check_recipe,
    plan_pipeline,
    run_pipeline,
    submit_request,
)
from mosaic.core.pipeline.graph.input_size import step_input_size
from mosaic.core.pipeline.graph.resolve import build_feature
from mosaic.core.pipeline.index import feature_run_root
from mosaic.core.pipeline.pipeline import FeatureStep, Pipeline
from mosaic.core.pipeline.resolve import resolve_references
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.types import ArtifactSpec, ParquetArtifact, Result
from mosaic.core.pipeline.types.feature import Feature
from tests.helpers import (
    add_feature_run,
    add_tracks_variant,
    copy_of,
    make_dataset,
    model_reference,
    write_run_params,
)

FIT: Final = "0.1-aaaaaaaaaa"
APPLY: Final = "0.1-bbbbbbbbbb"
SECOND: Final = "0.1-cccccccccc"

_EXTRAS: Final[Mapping[str, Mapping[str, object]]] = {
    "kpms": {"anterior_bodyparts": ["a"], "posterior_bodyparts": ["b"]},
    "lightning-action": {"default_class": 0},
    "sequence-classifier": {"default_class": 0},
    "xgboost": {"default_class": 0},
    "vame": {"centered_reference_keypoint": 0, "orientation_reference_keypoint": 1},
}
"""The params that each feature needs beside its ``model``."""

_TRACKS_FED: Final = ("kpms", "pair-posedistance-pca", "vame")


def _params_fields(cls: type) -> Mapping[str, object]:
    params = cast("type[BaseModel]", getattr(cls, "Params"))
    return params.model_fields


def _fitters() -> list[str]:
    """Every registered feature whose params name a fitted model."""
    return sorted(
        {
            cls.name
            for cls in FEATURES.values()
            if "model" in _params_fields(cls) and cls.name != "feature-template__global"
        }
    )


def _inputs(slug: str) -> list[object]:
    if slug in _TRACKS_FED:
        return ["tracks"]
    return [{"feature": "upstream", "run_id": FIT}]


def _build(slug: str, **params: object) -> Feature:
    inputs = [
        Result(feature="upstream", run_id=FIT) if isinstance(item, dict) else item
        for item in _inputs(slug)
    ]
    return build_feature(slug, inputs, {**_EXTRAS.get(slug, {}), **params})


def _model_file(slug: str) -> str:
    """The file a fit of *slug* saves its model to."""
    return _model_of(_build(slug, model={"run_id": FIT})).pattern


def _model_of(feature: Feature) -> ParquetArtifact:
    """The ``model`` reference of *feature*, which names one."""
    model: object = getattr(feature.params, "model")
    assert isinstance(model, ArtifactSpec)
    return cast("ParquetArtifact", model)


@dataclass(frozen=True, slots=True)
class _Store:
    """The runs of one feature, written by hand: a params document and a model file."""

    ds: Dataset
    slug: str

    def fit(self, run_id: str) -> None:
        root = add_feature_run(self.ds, self.slug, run_id)
        write_run_params(root, {"_params": {"model": None}})
        _ = (root / _model_file(self.slug)).write_bytes(b"")

    def applied(self, run_id: str, fit: str, **params: object) -> Path:
        root = add_feature_run(self.ds, self.slug, run_id)
        document: dict[str, object] = dict(params) or {
            "model": {"feature": self.slug, "run_id": fit}
        }
        resolved: list[object] = []
        if "model" in document:
            resolved.append(
                {"where": "params.model", "feature": self.slug, "run_id": fit}
            )
        write_run_params(root, {"_params": document, "_resolved": resolved})
        return root


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    dataset = make_dataset(tmp_path / "ds")
    add_tracks_variant(dataset, "0.1-0000000000", "seq_a", "seq_b")
    return dataset


@pytest.fixture
def store(ds: Dataset) -> _Store:
    return _Store(ds, "xgboost")


def _named(run_id: str, slug: str = "xgboost") -> Feature:
    return _build(slug, model={"feature": slug, "run_id": run_id})


def _unpinned(slug: str = "xgboost") -> Feature:
    return _build(slug, model={"feature": slug})


@pytest.mark.parametrize("slug", _fitters())
def test_every_fitter_refuses_an_apply_named_as_its_model(
    ds: Dataset, slug: str
) -> None:
    store = _Store(ds, slug)
    store.fit(FIT)
    _ = store.applied(APPLY, FIT)

    with pytest.raises(DefinitionModelRefused) as refused:
        _ = resolve_references(ds, _named(APPLY, slug))

    assert refused.value.reason == "is_apply"
    assert APPLY in str(refused.value)
    assert f"run {FIT} of {slug}" in str(refused.value)


@pytest.mark.parametrize("slug", _fitters())
def test_an_unpinned_model_is_refused_after_one_apply(ds: Dataset, slug: str) -> None:
    store = _Store(ds, slug)
    store.fit(FIT)
    _ = store.applied(APPLY, FIT)

    with pytest.raises(DefinitionModelMissing) as refused:
        _ = resolve_references(ds, _unpinned(slug))

    assert refused.value.reason == "unpinned"
    assert refused.value.candidates == (FIT,)
    assert f"run_id {FIT}" in str(refused.value)


def test_an_unpinned_model_is_refused_after_two_applies(store: _Store) -> None:
    store.fit(FIT)
    _ = store.applied(APPLY, FIT)
    _ = store.applied(SECOND, FIT)

    with pytest.raises(DefinitionModelMissing) as refused:
        _ = resolve_references(store.ds, _unpinned())

    assert refused.value.candidates == (FIT,)


def test_an_unpinned_model_lists_every_fit_and_chooses_none(store: _Store) -> None:
    store.fit(FIT)
    store.fit(SECOND)
    _ = store.applied(APPLY, FIT)

    with pytest.raises(DefinitionModelMissing) as refused:
        _ = resolve_references(store.ds, _unpinned())

    assert refused.value.candidates == (FIT, SECOND)
    assert f"one of {FIT}, {SECOND}" in str(refused.value)


def test_an_unpinned_model_is_pinned_to_the_only_fit(store: _Store) -> None:
    store.fit(FIT)
    feature = _unpinned()

    _ = resolve_references(store.ds, feature)

    assert _model_of(feature).run_id == FIT


@pytest.mark.parametrize("slug", _fitters())
def test_an_unpinned_model_is_refused_where_there_are_two_fits(
    ds: Dataset, slug: str
) -> None:
    store = _Store(ds, slug)
    store.fit(FIT)
    store.fit(SECOND)
    feature = _unpinned(slug)

    with pytest.raises(DefinitionModelMissing) as refused:
        _ = resolve_references(ds, feature)

    assert refused.value.reason == "unpinned"
    assert refused.value.candidates == (FIT, SECOND)
    assert "more than one fit" in str(refused.value)
    assert f"run_id, one of {FIT}, {SECOND}" in str(refused.value)
    assert '{"step": ...}' in str(refused.value)
    assert _model_of(feature).run_id is None


def test_a_fit_that_no_index_row_records_counts(store: _Store) -> None:
    store.fit(FIT)
    root = feature_run_root(store.ds, "xgboost", SECOND)
    root.mkdir()
    write_run_params(root, {"_params": {"model": None}})
    _ = (root / _model_file("xgboost")).write_bytes(b"")

    with pytest.raises(DefinitionModelMissing) as refused:
        _ = resolve_references(store.ds, _unpinned())

    assert refused.value.candidates == (FIT, SECOND)


def test_two_linked_fits_are_both_listed(tmp_path: Path, store: _Store) -> None:
    store.fit(FIT)
    store.fit(SECOND)
    copy = copy_of(store.ds, tmp_path / "copy")

    with pytest.raises(DefinitionModelMissing) as refused:
        _ = resolve_references(copy, _unpinned())

    link = f"(link source-{store.ds.uuid})"
    assert refused.value.candidates == (FIT, SECOND)
    assert f"{FIT} {link}, {SECOND} {link}" in str(refused.value)


def test_a_local_fit_and_a_linked_one_are_both_listed(
    tmp_path: Path, store: _Store
) -> None:
    store.fit(FIT)
    copy = copy_of(store.ds, tmp_path / "copy")
    _Store(copy, "xgboost").fit(SECOND)

    with pytest.raises(DefinitionModelMissing) as refused:
        _ = resolve_references(copy, _unpinned())

    assert refused.value.candidates == (FIT, SECOND)
    assert f"{FIT} (link source-{store.ds.uuid}), {SECOND}" in str(refused.value)


def _warm_starting(**init_from: object) -> Feature:
    return build_feature(
        "sequence-classifier",
        [Result(feature="upstream", run_id=FIT)],
        {
            "default_class": 0,
            "templates": {"feature": "extract-labeled-templates", "run_id": FIT},
            "labels": {"kind": "behavior"},
            "init_from": {"feature": "sequence-classifier", **init_from},
        },
    )


def _warm_start(store: _Store, run_id: str, source: str) -> None:
    """A fit that started from the fit *source*, and records that it read it."""
    store.fit(run_id)
    write_run_params(
        feature_run_root(store.ds, store.slug, run_id),
        {
            "_params": {
                "model": None,
                "init_from": {"feature": store.slug, "run_id": source},
            },
            "_resolved": [
                {"where": "params.init_from", "feature": store.slug, "run_id": source}
            ],
        },
    )


def test_an_unpinned_warm_start_takes_the_only_fit(ds: Dataset) -> None:
    _Store(ds, "sequence-classifier").fit(FIT)
    feature = _warm_starting()

    _ = resolve_references(ds, feature)

    source: object = getattr(feature.params, "init_from")
    assert cast("ParquetArtifact", source).run_id == FIT


def test_an_unpinned_warm_start_after_a_warm_start_is_refused(ds: Dataset) -> None:
    """The same call would otherwise start from its own output."""
    store = _Store(ds, "sequence-classifier")
    store.fit(FIT)
    _warm_start(store, SECOND, FIT)

    with pytest.raises(DefinitionModelMissing, match="'init_from'") as refused:
        _ = resolve_references(ds, _warm_starting())

    assert refused.value.candidates == (FIT, SECOND)


def test_an_unpinned_warm_start_over_two_chains_is_refused(ds: Dataset) -> None:
    """Two chain leaves, which the latest-run rule raises for without a code."""
    store = _Store(ds, "sequence-classifier")
    store.fit(FIT)
    store.fit(SECOND)
    _warm_start(store, "0.1-dddddddddd", FIT)
    _warm_start(store, "0.1-eeeeeeeeee", SECOND)

    with pytest.raises(DefinitionModelMissing, match="'init_from'") as refused:
        _ = resolve_references(ds, _warm_starting())

    assert refused.value.candidates == (
        FIT,
        SECOND,
        "0.1-dddddddddd",
        "0.1-eeeeeeeeee",
    )


def test_an_apply_of_an_apply_names_no_run(store: _Store) -> None:
    store.fit(FIT)
    _ = store.applied(APPLY, FIT)
    _ = store.applied(SECOND, APPLY)

    with pytest.raises(DefinitionModelRefused) as refused:
        _ = resolve_references(store.ds, _named(SECOND))

    message = str(refused.value)
    assert f"run {APPLY} of xgboost" in message
    assert "applied one too" in message
    assert FIT not in message


@pytest.mark.parametrize("damage", ["absent", "unreadable"])
def test_an_apply_whose_fit_cannot_be_read_names_no_run(
    store: _Store, damage: str
) -> None:
    store.fit(FIT)
    _ = store.applied(APPLY, FIT)
    params = feature_run_root(store.ds, "xgboost", FIT) / "params.json"
    if damage == "absent":
        params.unlink()
    else:
        _ = params.write_text("{not json", encoding="utf-8")

    with pytest.raises(DefinitionModelRefused, match="cannot be read") as refused:
        _ = resolve_references(store.ds, _named(APPLY))

    assert "Name the run that fitted it" not in str(refused.value)


@pytest.mark.parametrize("damage", ["absent", "unreadable"])
def test_a_named_run_without_a_model_or_a_readable_record_names_no_run(
    store: _Store, damage: str
) -> None:
    store.fit(FIT)
    root = store.applied(APPLY, FIT)
    if damage == "absent":
        (root / "params.json").unlink()
    else:
        _ = (root / "params.json").write_text("{not json", encoding="utf-8")

    with pytest.raises(DefinitionModelMissing, match="params.json") as refused:
        _ = resolve_references(store.ds, _named(APPLY))

    assert refused.value.reason == "unfitted"
    assert FIT not in str(refused.value)


def test_an_apply_of_a_model_folder_asks_for_the_same_folder(ds: Dataset) -> None:
    store = _Store(ds, "feral")
    _ = store.applied(APPLY, FIT, model_dir="models/external")

    with pytest.raises(DefinitionModelRefused, match="same model_dir") as refused:
        _ = resolve_references(ds, _named(APPLY, "feral"))

    assert "models/external" in str(refused.value)


def test_a_feral_run_records_its_model_folder() -> None:
    feature = _build("feral", model_dir="models/external")

    assert str(feature.params.identity_dump()["model_dir"]) == "models/external"


def test_a_warm_start_from_an_apply_is_refused(ds: Dataset) -> None:
    store = _Store(ds, "sequence-classifier")
    store.fit(FIT)
    _ = store.applied(APPLY, FIT)
    feature = build_feature(
        "sequence-classifier",
        [Result(feature="upstream", run_id=FIT)],
        {
            "default_class": 0,
            "templates": {"feature": "extract-labeled-templates", "run_id": FIT},
            "labels": {"kind": "behavior"},
            "init_from": {"feature": "sequence-classifier", "run_id": APPLY},
        },
    )

    with pytest.raises(DefinitionModelRefused, match="'init_from'") as refused:
        _ = resolve_references(ds, feature)

    assert f"run {FIT} of sequence-classifier" in str(refused.value)


def test_a_run_that_holds_a_model_is_not_refused(store: _Store) -> None:
    """A run that set ``model`` and yet saved one fitted it, and can be applied."""
    store.fit(FIT)
    root = store.applied(APPLY, FIT)
    _ = (root / _model_file("xgboost")).write_bytes(b"")

    _ = resolve_references(store.ds, _named(APPLY))


def test_a_run_that_no_dataset_holds_is_left_to_the_run(store: _Store) -> None:
    store.fit(FIT)

    _ = resolve_references(store.ds, _named(APPLY))


def test_an_apply_a_linked_dataset_holds_is_refused(
    tmp_path: Path, store: _Store
) -> None:
    store.fit(FIT)
    _ = store.applied(APPLY, FIT)
    copy = copy_of(store.ds, tmp_path / "copy")

    with pytest.raises(DefinitionModelRefused) as named:
        _ = resolve_references(copy, _named(APPLY))
    with pytest.raises(DefinitionModelMissing) as unpinned:
        _ = resolve_references(copy, _unpinned())

    assert f"run {FIT} of xgboost" in str(named.value)
    assert f"{FIT} (link source-{store.ds.uuid})" in str(unpinned.value)


# --- A real fit and apply ---


def _pca(ds: Dataset, model: object, end_frame: int | None = None) -> Result:
    feature = build_feature(
        "pair-posedistance-pca", ["tracks"], {"n_components": 2, "model": model}
    )
    return run_feature(ds, feature, track=False, filter_end_frame=end_frame)


def test_a_real_apply_named_as_a_model_is_refused(ds: Dataset) -> None:
    fit = _pca(ds, None)
    applied = _pca(ds, model_reference(fit))

    roots = feature_run_root(ds, fit.feature, str(fit.run_id)).parent
    before = sorted(roots.iterdir())

    with pytest.raises(DefinitionModelRefused) as named:
        _ = _pca(ds, model_reference(applied))
    with pytest.raises(DefinitionModelMissing) as unpinned:
        _ = _pca(ds, {"feature": fit.feature})

    assert f"run {fit.run_id} of {fit.feature}" in str(named.value)
    assert unpinned.value.candidates == (fit.run_id,)
    assert sorted(roots.iterdir()) == before


def _two_fits(ds: Dataset) -> tuple[Result, Result]:
    """Two real fits of one storage, which differ in one param."""
    first = _pca(ds, None)
    second = _pca(ds, None, end_frame=20)
    assert first.feature == second.feature
    assert first.run_id != second.run_id
    return first, second


def test_a_real_unpinned_model_with_two_fits_writes_nothing(ds: Dataset) -> None:
    first, second = _two_fits(ds)
    roots = feature_run_root(ds, first.feature, str(first.run_id)).parent
    before = sorted(roots.iterdir())

    with pytest.raises(DefinitionModelMissing) as refused:
        _ = _pca(ds, {"feature": first.feature})

    assert refused.value.candidates == tuple(
        sorted([str(first.run_id), str(second.run_id)])
    )
    assert sorted(roots.iterdir()) == before


# --- Recipes and plans ---


def _recipe(*steps: tuple[str, Mapping[str, object]]) -> Recipe:
    return Recipe.model_validate(
        {
            "schema_version": 1,
            "name": "apply",
            "steps": [
                {
                    "id": step_id,
                    "type": "feature",
                    "feature": "pair-posedistance-pca",
                    "inputs": ["tracks"],
                    "params": {"n_components": 2, **params},
                }
                for step_id, params in steps
            ],
        }
    )


@pytest.mark.parametrize(
    ("fit", "named"),
    [
        ({"model": {"step": "fit"}}, 'Name the step that fits: {"step": "fit"}'),
        ({"model": {"run_id": FIT}}, f"Name the run that fitted it: run {FIT}"),
    ],
    ids=["a_fit_step", "a_fit_step_with_a_literal_model"],
)
def test_a_recipe_that_names_an_apply_step_is_refused(
    fit: Mapping[str, object], named: str
) -> None:
    steps: list[tuple[str, Mapping[str, object]]] = [
        ("fit", {}),
        ("applied", fit),
        ("again", {"model": {"step": "applied"}}),
    ]

    problems = [p for p in check_recipe(_recipe(*steps)) if p.step == "again"]

    assert [p.where for p in problems] == ["params.model"]
    assert "step 'applied', which applies a model" in problems[0].message
    assert named in problems[0].message


def test_a_recipe_apply_of_an_apply_of_an_apply_names_no_step() -> None:
    recipe = _recipe(
        ("fit", {}),
        ("first", {"model": {"step": "fit"}}),
        ("second", {"model": {"step": "first"}}),
        ("third", {"model": {"step": "second"}}),
    )

    problems = [p for p in check_recipe(recipe) if p.step == "third"]

    assert "Name the step that fits" not in problems[0].message
    assert "applies one too" in problems[0].message


def test_a_recipe_that_names_an_apply_of_a_model_folder_is_refused() -> None:
    recipe = Recipe.model_validate(
        {
            "schema_version": 1,
            "name": "folder",
            "steps": [
                {
                    "id": step_id,
                    "type": "feature",
                    "feature": "feral",
                    "inputs": ["tracks"],
                    "params": params,
                }
                for step_id, params in (
                    ("imported", {"model_dir": "models/external"}),
                    ("again", {"model": {"step": "imported"}}),
                )
            ],
        }
    )

    problems = [p for p in check_recipe(recipe) if p.step == "again"]

    assert any("Pass the same model_dir" in p.message for p in problems)


def test_a_recipe_that_warm_starts_from_an_apply_step_is_refused() -> None:
    fit: dict[str, object] = {
        "default_class": 0,
        "labels": {"kind": "behavior"},
        "templates": {"feature": "extract-labeled-templates", "run_id": FIT},
    }
    recipe = Recipe.model_validate(
        {
            "schema_version": 1,
            "name": "warm",
            "steps": [
                {
                    "id": "pairs",
                    "type": "feature",
                    "feature": "pair-position",
                    "inputs": ["tracks"],
                },
                *(
                    {
                        "id": step_id,
                        "type": "feature",
                        "feature": "sequence-classifier",
                        "inputs": [{"step": "pairs"}],
                        "params": params,
                    }
                    for step_id, params in (
                        ("fit", fit),
                        ("applied", {"default_class": 0, "model": {"step": "fit"}}),
                        ("warm", {**fit, "init_from": {"step": "applied"}}),
                    )
                ),
            ],
        }
    )

    problems = [p for p in check_recipe(recipe) if p.step == "warm"]

    assert any(
        p.where == "params.init_from" and '{"step": "fit"}' in p.message
        for p in problems
    )


def test_a_recipe_that_names_the_fit_step_is_accepted() -> None:
    recipe = _recipe(("fit", {}), ("applied", {"model": {"step": "fit"}}))

    assert not check_recipe(recipe)


@pytest.mark.parametrize("reference", ["named", "unpinned"])
def test_a_plan_reports_an_apply_named_as_a_model(ds: Dataset, reference: str) -> None:
    fit = _pca(ds, None)
    first = _pca(ds, model_reference(fit))
    _ = _pca(ds, model_reference(fit), end_frame=20)
    model = model_reference(first) if reference == "named" else {"feature": fit.feature}

    plan = plan_pipeline(ds, _recipe(("applied", {"model": model})), refuse=False)

    problems = [p for p in plan.problems if p.step == "applied"]
    assert [p.where for p in problems] == ["params.model"]
    assert str(fit.run_id) in problems[0].message
    assert plan.step("applied").run_id is None


def test_a_plan_and_a_run_refuse_an_unpinned_model_with_two_fits(ds: Dataset) -> None:
    first, second = _two_fits(ds)
    recipe = _recipe(("applied", {"model": {"feature": first.feature}}))
    roots = feature_run_root(ds, first.feature, str(first.run_id)).parent
    before = sorted(roots.iterdir())

    plan = plan_pipeline(ds, recipe, refuse=False)
    with pytest.raises(RecipeRefused):
        _ = run_pipeline(ds, recipe)

    problems = [p for p in plan.problems if p.step == "applied"]
    assert [p.where for p in problems] == ["params.model"]
    assert str(first.run_id) in problems[0].message
    assert str(second.run_id) in problems[0].message
    assert plan.step("applied").run_id is None
    assert sorted(roots.iterdir()) == before


def test_a_pipeline_with_an_unpinned_model_and_two_fits_raises_from_the_start(
    ds: Dataset,
) -> None:
    first, _ = _two_fits(ds)
    pipeline = Pipeline()
    cls = FEATURES["PairPoseDistancePCA"]
    model = {"feature": first.feature}
    _ = pipeline.add(FeatureStep("applied", cls, {"n_components": 2, "model": model}))

    with pytest.raises(DefinitionModelMissing, match="more than one fit"):
        _ = pipeline.status(ds)
    with pytest.raises(DefinitionModelMissing, match="more than one fit"):
        _ = pipeline.run(ds)


# --- A fit that the same plan or pipeline is still to run ---


def _fit_then_apply() -> Recipe:
    return _recipe(("fit", {}), ("applied", {"model": {"step": "fit"}}))


def _leave_an_empty_fit_root(ds: Dataset) -> tuple[str, str]:
    """Make the fit's run root and write nothing in it, as a died attempt does.

    Returns the storage and the run id that the fit of ``_fit_then_apply`` writes.
    """
    fit = plan_pipeline(ds, _fit_then_apply()).step("fit")
    assert fit.run_id is not None
    feature_run_root(ds, fit.storage_name, fit.run_id).mkdir(parents=True)
    return fit.storage_name, fit.run_id


def test_a_fit_step_left_without_a_model_is_run_again(ds: Dataset) -> None:
    storage, run_id = _leave_an_empty_fit_root(ds)

    assert not plan_pipeline(ds, _fit_then_apply(), refuse=False).problems
    _ = run_pipeline(ds, _fit_then_apply())

    assert (feature_run_root(ds, storage, run_id) / "params.json").exists()
    assert plan_pipeline(ds, _fit_then_apply()).step("applied").is_complete


def test_an_apply_step_is_sized_before_its_fit_has_run(ds: Dataset) -> None:
    _ = _leave_an_empty_fit_root(ds)
    request = submit_request(ds, _fit_then_apply()).request

    report = step_input_size(ds, request, "applied")

    assert report.inputs_ready
    assert report.entries == 2


def test_a_pinned_fit_step_that_applied_a_model_is_refused(ds: Dataset) -> None:
    fit = _pca(ds, None)
    applied = _pca(ds, model_reference(fit))

    plan = plan_pipeline(
        ds, _fit_then_apply(), pins={"fit": str(applied.run_id)}, refuse=False
    )

    assert any(
        p.step == "applied"
        and p.where == "params.model"
        and str(fit.run_id) in p.message
        for p in plan.problems
    )


def test_a_recipe_with_an_unpinned_model_returns_what_it_ran(ds: Dataset) -> None:
    """The apply is the latest run once it is written, and the run still returns."""
    fit = _pca(ds, None)
    recipe = Recipe.model_validate(
        {
            "schema_version": 1,
            "name": "unpinned",
            "steps": [
                {
                    "id": "applied",
                    "type": "feature",
                    "feature": "pair-posedistance-pca",
                    "inputs": ["tracks"],
                    "params": {"n_components": 2, "model": {"feature": fit.feature}},
                },
                {
                    "id": "below",
                    "type": "feature",
                    "feature": "extract-templates",
                    "inputs": [{"step": "applied"}],
                    "params": {"n_templates": 5},
                },
            ],
        }
    )

    done = run_pipeline(ds, recipe)

    assert [(o.step_id, o.state) for o in done.outcomes] == [
        ("applied", "ran"),
        ("below", "ran"),
    ]
    assert done.scope == {("", "seq_a"), ("", "seq_b")}


def test_a_pipeline_runs_a_fit_it_names_that_was_left_without_a_model(
    ds: Dataset,
) -> None:
    storage, run_id = _leave_an_empty_fit_root(ds)
    pipeline = Pipeline()
    cls = FEATURES["PairPoseDistancePCA"]
    _ = pipeline.add(FeatureStep("fit", cls, {"n_components": 2}))
    model = {"feature": storage, "run_id": run_id}
    _ = pipeline.add(FeatureStep("applied", cls, {"n_components": 2, "model": model}))

    results = pipeline.run(ds)

    assert results["fit"].run_id == run_id
    assert (feature_run_root(ds, storage, run_id) / "params.json").exists()
