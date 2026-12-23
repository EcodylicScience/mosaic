"""One step type in detail, its params as a flat table.

``step_type_detail`` extends a step type's index row with what it consumes, its
resource class, whether its output depends on its scope, and one row per params
field. Nested models read as dotted paths, and a field that takes a run reference
is typed as a recipe writes one. ``detail="schema"`` adds the params JSON Schema
without titles or class docstrings. A row whose parameter has a help card names
the card.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated

import pandas as pd
import pytest
from pydantic import BaseModel, Field

from mosaic.behavior.feature_library import FEATURES
from mosaic.core.help_cards import load_help_cards
from mosaic.core.json_value import JsonValue
from mosaic.core.params import Declared, DeclaredModel, Params
from mosaic.core.pipeline.graph import (
    StepTypeDetail,
    StepTypeNotFound,
    catalog_index,
    compact_params_schema,
    declaration_catalog,
    editor_catalog,
    param_rows,
    read_help_cards,
    step_type_detail,
)
from mosaic.core.pipeline.graph.resolve import (
    builtin_declaration_catalog,
    builtin_editor_catalog,
)
from mosaic.core.pipeline.definitions.scope import definition_scope
from mosaic.core.pipeline.graph.param_table import description_text
from mosaic.core.pipeline.graph.parameter_help import help_cards_of
from mosaic.core.pipeline.types.feature import DependencyLookup, InputStream
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.types.inputs import InputsLike
from tests.helpers import MINIMAL_NAME, MINIMAL_SOURCE, defined_dataset


def _keys_outside_property_maps(value: JsonValue) -> set[str]:
    """Every schema keyword in *value*, leaving out names in a properties map."""
    found: set[str] = set()
    if isinstance(value, list):
        for item in value:
            found |= _keys_outside_property_maps(item)
    elif isinstance(value, dict):
        for key, inner in value.items():
            found.add(key)
            if key in {"properties", "$defs"} and isinstance(inner, dict):
                for schema in inner.values():
                    found |= _keys_outside_property_maps(schema)
            elif key not in {"default", "const", "enum", "examples"}:
                found |= _keys_outside_property_maps(inner)
    return found


def test_each_step_type_detail_matches_its_index_row() -> None:
    for row in catalog_index().entries:
        detail = step_type_detail(row.name)

        shown = detail.model_dump(include=set(type(row).model_fields))
        indexed = row.model_dump()
        for name in ("passthrough", "payload_families", "unavailable", "license_note"):
            if name not in shown:
                assert not indexed.pop(name), (row.name, name)
        assert shown == indexed
        assert detail.params_schema is None


def test_nested_config_fields_read_as_dotted_paths() -> None:
    rows = {row.path: row for row in step_type_detail("global-tsne").params}

    assert rows["fit"].type == "TSNEFitConfig"
    assert rows["fit"].constructed
    assert rows["fit.exaggeration_iters"].type == "integer"
    assert rows["fit.exaggeration_iters"].default == 250
    assert rows["fit.exaggeration_iters"].constraints == ">= 1"
    assert rows["mapping.k"].description


def test_a_result_field_is_shown_in_recipe_form() -> None:
    rows = {row.path: row for row in step_type_detail("global-kmeans").params}

    templates = rows["templates"]
    assert templates.reference == "result"
    assert templates.type == '{"step": "<id>", "pattern"?: "<glob>"}'
    # A reference is not expanded into the fields of the artifact it names.
    assert not any(path.startswith("templates.") for path in rows)
    # A plain Result takes no pattern.
    assert rows["pair_filter"].type == '{"step": "<id>"}'


def test_identifier_fields_carry_no_reference_flag() -> None:
    rows = {row.path: row for row in step_type_detail("global-kmeans").params}

    assert rows["device"].reference is None
    assert rows["device"].type == '"cpu" | "cuda"'


def test_a_feature_reports_its_class_scope_dependence() -> None:
    assert step_type_detail("extract-templates").scope_dependent
    assert not step_type_detail("speed-angvel").scope_dependent


def test_fits_is_not_scope_dependence() -> None:
    # A scope-free fitter learns without naming its run by its scope, and a
    # scoring step names its run by its scope and learns nothing.
    assert step_type_detail("xgboost").fits
    assert not step_type_detail("xgboost").scope_dependent
    assert step_type_detail("evaluate-labels").scope_dependent
    assert not step_type_detail("evaluate-labels").fits
    assert not step_type_detail("speed-angvel").fits


def test_a_detail_served_without_fits_reads_as_not_fitting() -> None:
    # An API older than the field serves no ``fits``; its consumers still parse.
    served = json.loads(step_type_detail("speed-angvel").model_dump_json())
    del served["fits"]

    assert not StepTypeDetail.model_validate(served).fits


def test_the_detail_states_follows_ids() -> None:
    assert step_type_detail("speed-angvel").follows_ids
    assert not step_type_detail("heading").follows_ids
    assert not step_type_detail("tracks").follows_ids
    assert not step_type_detail("infer-pose").follows_ids


class _DeclaresNothing:
    """A feature class with every member of the protocol and no optional declaration."""

    name = "declares-nothing"
    version = "0"
    parallelizable = False
    scope_dependent = False
    accepts_overlap = False
    emits: EmitsLevel = "individual"
    consumed_roots: tuple[str, ...] = ()

    @property
    def inputs(self) -> InputsLike:
        raise NotImplementedError

    @property
    def params(self) -> Params:
        raise NotImplementedError

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        raise NotImplementedError

    def fit(self, inputs: InputStream) -> None:
        raise NotImplementedError

    def save_state(self, run_root: Path) -> None:
        raise NotImplementedError

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError


@pytest.fixture
def declares_nothing_registered() -> Iterator[None]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(FEATURES, "DeclaresNothing", _DeclaresNothing)
        builtin_declaration_catalog.cache_clear()
        builtin_editor_catalog.cache_clear()
        yield
    builtin_declaration_catalog.cache_clear()
    builtin_editor_catalog.cache_clear()


def test_a_feature_that_declares_nothing_follows_ids(
    declares_nothing_registered: None,
) -> None:
    declared = declaration_catalog().get("declares-nothing")

    assert declared is not None
    assert declared.follows_ids is True


def test_a_detail_served_without_follows_ids_reads_as_not_following() -> None:
    served = json.loads(step_type_detail("speed-angvel").model_dump_json())
    del served["follows_ids"]

    assert not StepTypeDetail.model_validate(served).follows_ids


def test_a_feature_reports_whether_it_computes_entries_in_parallel() -> None:
    assert step_type_detail("speed-angvel").parallelizable
    assert not step_type_detail("extract-templates").parallelizable
    assert not step_type_detail("tracks").parallelizable


def test_an_op_is_not_parallelizable() -> None:
    assert not step_type_detail("transcode").parallelizable


def test_the_index_row_of_a_feature_reports_parallelizable() -> None:
    rows = {entry.name: entry for entry in catalog_index().entries}

    assert rows["speed-angvel"].parallelizable
    assert not rows["global-kmeans"].parallelizable


def test_a_step_type_names_what_it_consumes() -> None:
    assert step_type_detail("speed-angvel").consumes == ("tracks", "features")
    assert step_type_detail("tracks").consumes == ("nothing",)


def test_the_schema_detail_drops_titles_and_class_docstrings() -> None:
    detail = step_type_detail("global-kmeans", detail="schema")
    schema = detail.params_schema

    assert schema is not None
    assert "title" not in _keys_outside_property_maps(schema)
    assert "save_state" not in json.dumps(schema)
    properties = schema["properties"]
    assert isinstance(properties, dict)
    k = properties["k"]
    assert isinstance(k, dict)
    assert k["description"]


def test_the_catalog_schema_keeps_the_keypoint_kind() -> None:
    schema = step_type_detail("heading", detail="schema").params_schema

    assert schema is not None
    properties = schema["properties"]
    assert isinstance(properties, dict)
    front = properties["front_idx"]
    assert isinstance(front, dict)
    assert front["x-mosaic-keypoint"] == "index"


def test_a_property_named_title_survives_compaction() -> None:
    schema: dict[str, JsonValue] = {
        "title": "Params",
        "properties": {"title": {"title": "Title", "type": "string"}},
    }

    assert compact_params_schema(schema) == {
        "properties": {"title": {"type": "string"}}
    }


class _Shapes(BaseModel):
    needed: int
    built: list[int] = Field(default_factory=list)
    plain: int = 3


def test_a_required_field_and_a_factory_default_are_told_apart() -> None:
    rows = {row.path: row for row in param_rows(_Shapes.model_json_schema())}

    assert (rows["needed"].required, rows["needed"].constructed) == (True, False)
    assert (rows["built"].required, rows["built"].constructed) == (False, True)
    assert (rows["plain"].required, rows["plain"].constructed) == (False, False)
    assert rows["plain"].default == 3


class _Inner(DeclaredModel):
    depth: Annotated[int, Declared("how deep the inner model reaches")] = 1


class _WithUnwired(Params):
    used: Annotated[int, Declared("a field some code reads")] = 1
    inert: Annotated[
        _Inner, Declared("a field no code reads", unwired="nothing reads it")
    ] = _Inner()
    kept: Annotated[_Inner, Declared("a model some code reads")] = _Inner()


def test_the_rows_leave_out_an_unwired_field_and_the_rows_of_its_model() -> None:
    schema = _WithUnwired.model_json_schema()

    paths = [row.path for row in param_rows(schema)]

    assert paths == ["used", "kept", "kept.depth"]
    properties = schema["properties"]
    assert properties["inert"]["x-mosaic-unwired"] == "nothing reads it"


class _LabeledInner(DeclaredModel):
    depth: Annotated[int, Declared("how deep", descriptive_name="Inner depth")] = 1
    width: Annotated[int, Declared("how wide")] = 1


class _Labeled(Params):
    size: Annotated[int, Declared("how large", descriptive_name="Sample size")] = 1
    plain: Annotated[int, Declared("no label")] = 1
    inner: Annotated[_LabeledInner, Declared("a nested model")] = _LabeledInner()


def test_a_row_carries_its_field_s_descriptive_name_nested_ones_included() -> None:
    rows = {row.path: row for row in param_rows(_Labeled.model_json_schema())}

    assert {path: row.descriptive_name for path, row in rows.items()} == {
        "size": "Sample size",
        "plain": "",
        "inner": "",
        "inner.depth": "Inner depth",
        "inner.width": "",
    }
    assert rows["size"].model_dump()["descriptive_name"] == "Sample size"
    assert "descriptive_name" not in rows["plain"].model_dump()


def test_the_reference_text_of_an_unwired_field_keeps_its_note() -> None:
    schema = _WithUnwired.model_json_schema()

    text = description_text(schema["properties"]["inert"])

    assert text == "a field no code reads Unwired: nothing reads it."


def test_an_unknown_name_is_not_found() -> None:
    with pytest.raises(StepTypeNotFound):
        _ = step_type_detail("no-such-step-type")


def test_the_rows_with_a_help_card_are_the_cards_targets() -> None:
    pointed = {
        f"{entry.name}.{row.path}": row.help_card
        for entry in editor_catalog().entries
        for row in step_type_detail(entry.name).params
        if row.help_card
    }

    assert pointed == {
        target: card.name for card in load_help_cards() for target in card.applies_to
    }
    for name in set(pointed.values()):
        assert [card.name for card in read_help_cards(name).cards] == [name]


def test_a_row_without_a_card_dumps_no_help_card_key() -> None:
    rows = {row.path: row for row in step_type_detail("ffgroups").params}

    assert "help_card" not in rows["window_size"].model_dump()
    dumped = rows["distance_cutoff"].model_dump()
    assert dumped["help_card"] == "ffgroups.distance_cutoff"


_INHERITING_SOURCE = MINIMAL_SOURCE.replace(
    "from mosaic.core.params import Params as ParamsBase\n",
    "from mosaic.behavior.feature_library.ffgroups import FFGroups\n",
).replace("class Params(ParamsBase):", "class Params(FFGroups.Params):")
"""A definition whose params inherit a covered parameter of ``ffgroups``."""


def test_a_definition_that_inherits_a_covered_param_names_no_card(
    tmp_path: Path,
) -> None:
    dataset = defined_dataset(tmp_path, {MINIMAL_NAME: _INHERITING_SOURCE})

    with definition_scope(dataset, load=False):
        detail = step_type_detail(f"def:{MINIMAL_NAME}")

    rows = {row.path: row for row in detail.params}
    assert "distance_cutoff" in rows
    assert not [row.path for row in rows.values() if row.help_card]


def test_a_definition_gets_no_card_of_the_step_type_it_is_named_after() -> None:
    assert help_cards_of("def:ffgroups") == {}
    assert help_cards_of("ffgroups") == {
        "distance_cutoff": "ffgroups.distance_cutoff",
        "min_event_duration": "ffgroups.min_event_duration",
    }
