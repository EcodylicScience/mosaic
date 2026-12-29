"""Loading a stored definition: the module name, the class's marks and its checks."""

from __future__ import annotations

import hashlib
import importlib
import json
import pickle
import sys
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from textwrap import indent
from typing import Final

import pandas as pd
import pytest
from pydantic import BaseModel

from mosaic.behavior.feature_library.heading import HeadingFeature
from mosaic.behavior.feature_library.types import SamplingConfig
from mosaic.core.dataset import Dataset
from mosaic.core.json_object import JSON_OBJECT
from mosaic.core.json_value import JsonValue
from mosaic.core.params import own_declaration
from mosaic.core.pipeline.definitions.declare import declare_source
from mosaic.core.pipeline.definitions.define import (
    define_feature,
    load_feature_definition,
)
from mosaic.core.pipeline.definitions.loader import (
    applied_definition,
    forget_helper_modules,
    load_definition,
    narrow_to_apply,
    register_definitions_root,
)
from mosaic.core.pipeline.definitions.sidecar import DefinitionRef, sidecar_json
from mosaic.core.pipeline.definitions.store import (
    DEFINITIONS_ROOT,
    DefinitionCorrupt,
    DefinitionFinding,
    DefinitionInvalid,
    DefinitionMismatch,
    definition_digest,
    definition_module_name,
    list_versions,
)
from mosaic.core.pipeline.graph.resolve import (
    fill_builtin_registries,
    first_docstring_line,
)
from mosaic.core.pipeline.ops import OPS
from mosaic.core.pipeline.types import DefinitionModel, Feature
from tests.helpers import (
    APPLYING_NAME,
    APPLYING_STORAGE,
    APPLYING_SOURCE,
    CANARY_PREFIX,
    CANARY_VARIABLE,
    MINIMAL_NAME,
    MINIMAL_SOURCE,
    MULTI_LABEL_SOURCE,
    OP_REMOVAL,
    OP_REPLACEMENT,
    PAIRED_HELPERS,
    PAIRED_SOURCE,
    REPLACED_OP,
    SHARED_DISTANCE_NAME,
    SHARED_DISTANCE_SOURCE,
    SHARED_HELPER_NAME,
    SHARED_HELPER_SECOND_SOURCE,
    SHARED_HELPER_SOURCE,
    PlainFeature,
    built_by_class,
    defined_dataset,
    definitions_forgotten,
    label_field,
    redeclare_field,
    run_fresh,
)

SCALED_SOURCE: Final = MINIMAL_SOURCE.replace(
    "scale: float = 1.0", "scale: float = 2.0"
)
TRIPLED_SOURCE: Final = MINIMAL_SOURCE.replace(
    "scale: float = 1.0", "scale: float = 3.0"
)
VERSION_VARIABLE: Final = "MOSAIC_TEST_DEFINITION_VERSION"
OS_SOURCE: Final = MINIMAL_SOURCE.replace(
    "from pathlib import Path\n", "import os\nfrom pathlib import Path\n", 1
)
ENVIRONMENT_SOURCE: Final = OS_SOURCE.replace(
    'version = "1"', f'version = os.environ.get("{VERSION_VARIABLE}", "1")'
)

REGISTER_VARIABLE: Final = "MOSAIC_TEST_DEFINITION_REGISTER"
STRAY_FEATURE: Final = "StrayDistance"
REGISTERING_SOURCE: Final = (
    OS_SOURCE
    + f"""

if os.environ.get("{REGISTER_VARIABLE}"):
    from mosaic.behavior.feature_library.registry import FEATURES

    FEATURES.setdefault("{STRAY_FEATURE}", OriginDistance)
"""
)
RAISING_ERROR: Final = "raised after registering"
RAISING_SOURCE: Final = (
    REGISTERING_SOURCE + f'    raise RuntimeError("{RAISING_ERROR}")\n'
)
_PARAMS_LINE: Final = "        self.params = self.Params.from_overrides(params)\n"
INIT_REGISTERING_SOURCE: Final = OS_SOURCE.replace(
    _PARAMS_LINE,
    _PARAMS_LINE
    + f"""        if os.environ.get("{REGISTER_VARIABLE}"):
            from mosaic.behavior.feature_library.registry import FEATURES

            FEATURES.setdefault("{STRAY_FEATURE}", type(self))
""",
    1,
)
INIT_RAISING_SOURCE: Final = INIT_REGISTERING_SOURCE.replace(
    f"""            FEATURES.setdefault("{STRAY_FEATURE}", type(self))
""",
    f"""            FEATURES.setdefault("{STRAY_FEATURE}", type(self))
            raise RuntimeError("{RAISING_ERROR}")
""",
    1,
)
REACH_SOURCE: Final = MINIMAL_SOURCE.replace(
    "    consumed_roots = ()\n",
    "    consumed_roots = ()\n    temporal_reach = None\n",
    1,
)


CONTRACT_SOURCE: Final = (
    MINIMAL_SOURCE.replace(
        "from mosaic.core.params import Params as ParamsBase\n",
        "from mosaic.core.params import Params as ParamsBase\n"
        "from mosaic.core.pipeline.column_contract import ParamColumn, Provides\n",
        1,
    )
    .replace(
        "    consumed_roots = ()\n",
        "    consumed_roots = ()\n"
        '    requires = (ParamColumn("source_col"),)\n'
        '    provides = Provides(adds=(ParamColumn("out_col", prefix="d_"),))\n',
        1,
    )
    .replace(
        "        scale: float = 1.0\n",
        "        scale: float = 1.0\n"
        '        source_col: str = "X"\n'
        '        out_col: str = "distance"\n',
        1,
    )
)
"""``MINIMAL_SOURCE`` declaring a ``ParamColumn`` in ``requires`` and ``provides``."""

INHERITING_SOURCE: Final = (
    MINIMAL_SOURCE.replace(
        "from mosaic.core.params import Params as ParamsBase\n",
        "from mosaic.behavior.feature_library.heading import HeadingFeature\n"
        "from mosaic.behavior.feature_library.types import SamplingConfig\n",
        1,
    )
    .replace(
        "class OriginDistance:\n",
        "class Sampling(SamplingConfig):\n"
        '    """The sampling settings, as a model of this file."""\n'
        "\n\n"
        "class OriginDistance:\n",
        1,
    )
    .replace(
        "    class Params(ParamsBase):\n        scale: float = 1.0\n",
        "    class Params(HeadingFeature.Params):\n"
        "        scale: float = 1.0\n"
        "        direct: Sampling = Sampling()\n"
        "        listed: list[Sampling] = [Sampling()]\n"
        '        keyed: dict[str, Sampling] = {"a": Sampling()}\n'
        "        paired: tuple[int, Sampling] = (1, Sampling())\n"
        "        repeated: tuple[Sampling, ...] = (Sampling(),)\n"
        "        optional: Sampling | None = None\n",
        1,
    )
)
"""``MINIMAL_SOURCE`` whose params inherit toolkit fields, at the top and nested."""

RESTATING_SOURCE: Final = INHERITING_SOURCE.replace(
    '''    """The sampling settings, as a model of this file."""\n''',
    '''    """The sampling settings, as a model of this file."""\n\n'''
    "    smooth_win: int = 2\n",
    1,
).replace(
    "        scale: float = 1.0\n",
    "        scale: float = 1.0\n        front_idx: int = 3\n",
    1,
)
"""``INHERITING_SOURCE`` restating an inherited field, at the top and nested."""

TAGGED_SOURCE: Final = (
    MINIMAL_SOURCE.replace(
        "from mosaic.core.params import Params as ParamsBase\n",
        "from mosaic.core.params import DeclaredModel\n"
        "from mosaic.core.params import Params as ParamsBase\n",
        1,
    )
    .replace(
        "class OriginDistance:\n",
        "class Tagged(DeclaredModel):\n"
        '    tags: dict[str, str] = {"descriptive_name": "kept"}\n'
        "\n\n"
        "class OriginDistance:\n",
        1,
    )
    .replace(
        "        scale: float = 1.0\n",
        "        scale: float = 1.0\n"
        '        tags: dict[str, str] = {"descriptive_name": "kept"}\n'
        "        held: list[Tagged] = []\n",
        1,
    )
)
"""``MINIMAL_SOURCE`` with defaults that hold a key named ``descriptive_name``."""

SUBCLASS_SOURCE: Final = f'''from mosaic.behavior.feature_library.heading import HeadingFeature


class OriginDistance(HeadingFeature):
    name = "{MINIMAL_NAME}"
'''
"""A subclass of a toolkit feature with no docstring of its own, so it has its base's."""


def _at_load(statements: str) -> str:
    """``OS_SOURCE`` running *statements* when the registering variable is set."""
    guard = f'\n\nif os.environ.get("{REGISTER_VARIABLE}"):\n'
    return OS_SOURCE + guard + indent(statements, "    ")


def _at_init(statements: str) -> str:
    """``OS_SOURCE`` whose ``__init__`` runs *statements* when the variable is set."""
    guard = f'        if os.environ.get("{REGISTER_VARIABLE}"):\n'
    return OS_SOURCE.replace(
        _PARAMS_LINE, _PARAMS_LINE + guard + indent(statements, " " * 12), 1
    )


RAISE_AFTER: Final = f'raise RuntimeError("{RAISING_ERROR}")\n'

NEW_PARAM_COLUMN_KEYS: Final = ("key", "suffix", "open_families")


def _digest(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def _root(dataset: Dataset) -> Path:
    return dataset.get_root(DEFINITIONS_ROOT)


def _version_file(dataset: Dataset, name: str, source: str, suffix: str) -> Path:
    directory = _root(dataset) / name
    (version,) = [
        version
        for version in list_versions(directory)
        if version.digest == _digest(source)
    ]
    return directory / f"{version.stem}.{suffix}"


def _edit_sidecar(dataset: Dataset, source: str, record: str, key: str) -> Path:
    """Remove *key* from the *record* of the stored sidecar of *source*."""
    path = _version_file(dataset, MINIMAL_NAME, source, "json")
    stored = json.loads(path.read_text(encoding="utf-8"))
    del stored[record][key]
    _ = path.write_text(json.dumps(stored, sort_keys=True), encoding="utf-8")
    return path


def _scale_default(cls: type) -> object:
    params: object = getattr(cls, "Params")
    assert isinstance(params, type)
    return getattr(params(), "scale")


def test_a_defined_source_loads_as_a_marked_class(tmp_path: Path) -> None:
    dataset = defined_dataset(tmp_path, {MINIMAL_NAME: MINIMAL_SOURCE})
    digest = _digest(MINIMAL_SOURCE)

    cls = load_definition(_root(dataset), MINIMAL_NAME, digest)

    assert getattr(cls, "name") == f"def:{MINIMAL_NAME}"
    assert getattr(cls, "__mosaic_definition__") == DefinitionRef(MINIMAL_NAME, digest)
    assert load_definition(_root(dataset), MINIMAL_NAME, digest) is cls
    module = importlib.import_module(definition_module_name(MINIMAL_NAME, digest))
    assert getattr(module, "OriginDistance") is cls


def test_versions_and_datasets_load_side_by_side(tmp_path: Path) -> None:
    first = defined_dataset(tmp_path / "first", {MINIMAL_NAME: MINIMAL_SOURCE})
    _ = define_feature(first, MINIMAL_NAME, SCALED_SOURCE)
    second = defined_dataset(tmp_path / "second", {MINIMAL_NAME: TRIPLED_SOURCE})

    loaded = [
        load_definition(_root(dataset), MINIMAL_NAME, _digest(source))
        for dataset, source in (
            (first, MINIMAL_SOURCE),
            (first, SCALED_SOURCE),
            (second, TRIPLED_SOURCE),
        )
    ]

    assert [_scale_default(cls) for cls in loaded] == [1.0, 2.0, 3.0]
    assert len({id(cls) for cls in loaded}) == 3


def test_a_sidecar_altered_on_disk_is_a_mismatch(tmp_path: Path) -> None:
    dataset = defined_dataset(tmp_path, {MINIMAL_NAME: MINIMAL_SOURCE})
    path = _version_file(dataset, MINIMAL_NAME, MINIMAL_SOURCE, "json")
    intact = path.read_bytes()
    recorded = json.loads(intact)
    recorded["flags"]["scope_dependent"] = True
    _ = path.write_text(json.dumps(recorded, sort_keys=True), encoding="utf-8")

    with pytest.raises(DefinitionMismatch) as caught:
        _ = load_definition(_root(dataset), MINIMAL_NAME, _digest(MINIMAL_SOURCE))

    assert caught.value.fields == ("flags.scope_dependent",)
    assert caught.value.error_reason() == "definition_mismatch"
    _ = path.write_bytes(intact)
    _ = load_definition(_root(dataset), MINIMAL_NAME, _digest(MINIMAL_SOURCE))


def test_a_class_read_from_the_environment_is_a_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(VERSION_VARIABLE, "1")
    dataset = defined_dataset(tmp_path, {MINIMAL_NAME: ENVIRONMENT_SOURCE})
    monkeypatch.setenv(VERSION_VARIABLE, "2")

    with pytest.raises(DefinitionMismatch) as caught:
        _ = load_definition(_root(dataset), MINIMAL_NAME, _digest(ENVIRONMENT_SOURCE))

    assert caught.value.fields == ("version",)


def test_a_source_edited_on_disk_is_corrupt(tmp_path: Path) -> None:
    dataset = defined_dataset(tmp_path, {MINIMAL_NAME: MINIMAL_SOURCE})
    path = _version_file(dataset, MINIMAL_NAME, MINIMAL_SOURCE, "py")
    _ = path.write_text(MINIMAL_SOURCE + "# edited\n", encoding="utf-8")

    with pytest.raises(DefinitionCorrupt) as caught:
        _ = load_definition(_root(dataset), MINIMAL_NAME, _digest(MINIMAL_SOURCE))

    assert caught.value.path == path
    assert caught.value.error_reason() == "definition_corrupt"
    _ = path.write_text(MINIMAL_SOURCE, encoding="utf-8")
    _ = load_definition(_root(dataset), MINIMAL_NAME, _digest(MINIMAL_SOURCE))


@pytest.mark.parametrize(
    "module",
    [
        f"mosaic_definitions.origin_distance__{'0' * 64}",
        "mosaic_definitions.os",
        f"mosaic_definitions.origin_distance__{'0' * 64}.inner",
    ],
)
def test_a_module_no_registered_directory_holds_is_refused(
    tmp_path: Path, module: str
) -> None:
    register_definitions_root(tmp_path)

    with pytest.raises(ModuleNotFoundError, match="no feature definition"):
        _ = importlib.import_module(module)


def test_a_slug_loads_its_version(tmp_path: Path) -> None:
    dataset = defined_dataset(tmp_path, {MINIMAL_NAME: MINIMAL_SOURCE})
    _ = define_feature(dataset, MINIMAL_NAME, SCALED_SOURCE)
    first = _digest(MINIMAL_SOURCE)

    pinned = load_feature_definition(dataset, f"def:{MINIMAL_NAME}@{first[:12]}")
    current = load_feature_definition(dataset, f"def:{MINIMAL_NAME}")

    assert getattr(pinned, "__mosaic_definition__") == DefinitionRef(
        MINIMAL_NAME, first
    )
    assert _scale_default(current) == 2.0


def test_a_load_reads_the_dataset_it_names(tmp_path: Path) -> None:
    edited = defined_dataset(tmp_path / "edited", {MINIMAL_NAME: MINIMAL_SOURCE})
    intact = defined_dataset(tmp_path / "intact", {MINIMAL_NAME: MINIMAL_SOURCE})
    path = _version_file(edited, MINIMAL_NAME, MINIMAL_SOURCE, "py")
    _ = path.write_text(MINIMAL_SOURCE + "# edited\n", encoding="utf-8")
    digest = _digest(MINIMAL_SOURCE)

    with pytest.raises(DefinitionCorrupt):
        _ = load_definition(_root(edited), MINIMAL_NAME, digest)
    cls = load_definition(_root(intact), MINIMAL_NAME, digest)

    assert getattr(cls, "__mosaic_definition__") == DefinitionRef(MINIMAL_NAME, digest)


def test_a_sidecar_without_a_defaulted_fact_loads(tmp_path: Path) -> None:
    dataset = defined_dataset(tmp_path, {MINIMAL_NAME: MINIMAL_SOURCE})
    _ = _edit_sidecar(dataset, MINIMAL_SOURCE, "flags", "consumed_roots")

    cls = load_definition(_root(dataset), MINIMAL_NAME, _digest(MINIMAL_SOURCE))

    assert getattr(cls, "name") == f"def:{MINIMAL_NAME}"


def _object(value: JsonValue) -> dict[str, JsonValue]:
    assert isinstance(value, dict)
    return value


def _contract_sidecar(dataset: Dataset) -> tuple[Path, dict[str, JsonValue]]:
    path = _version_file(dataset, MINIMAL_NAME, CONTRACT_SOURCE, "json")
    return path, JSON_OBJECT.validate_json(path.read_text(encoding="utf-8"))


def _contract_references(
    stored: dict[str, JsonValue],
) -> tuple[dict[str, JsonValue], dict[str, JsonValue]]:
    """The stored ``requires`` item and ``provides`` add that the source declares."""
    attributes = _object(stored["attributes"])
    requires = attributes["requires"]
    assert isinstance(requires, list)
    adds = _object(attributes["provides"])["adds"]
    assert isinstance(adds, list)
    return _object(requires[0]), _object(adds[0])


def _without_new_keys(stored: dict[str, JsonValue]) -> None:
    """Rewrite *stored* as a sidecar from before ``ParamColumn`` had its new fields."""
    for reference in _contract_references(stored):
        assert set(NEW_PARAM_COLUMN_KEYS) <= reference.keys()
        for key in NEW_PARAM_COLUMN_KEYS:
            del reference[key]


def _store(path: Path, stored: dict[str, JsonValue]) -> None:
    _ = path.write_text(json.dumps(stored, sort_keys=True), encoding="utf-8")


def test_a_sidecar_without_the_new_param_column_fields_loads(tmp_path: Path) -> None:
    dataset = defined_dataset(tmp_path, {MINIMAL_NAME: CONTRACT_SOURCE})
    path, stored = _contract_sidecar(dataset)
    _without_new_keys(stored)
    _store(path, stored)

    cls = load_definition(_root(dataset), MINIMAL_NAME, _digest(CONTRACT_SOURCE))

    assert getattr(cls, "name") == f"def:{MINIMAL_NAME}"


@pytest.mark.parametrize(
    ("index", "changed", "differing"),
    [
        (0, "field", "attributes.requires"),
        (1, "prefix", "attributes.provides.adds"),
    ],
)
def test_a_changed_param_column_field_is_still_a_mismatch(
    tmp_path: Path, index: int, changed: str, differing: str
) -> None:
    dataset = defined_dataset(tmp_path, {MINIMAL_NAME: CONTRACT_SOURCE})
    path, stored = _contract_sidecar(dataset)
    _without_new_keys(stored)
    _contract_references(stored)[index][changed] = "other"
    _store(path, stored)

    with pytest.raises(DefinitionMismatch) as caught:
        _ = load_definition(_root(dataset), MINIMAL_NAME, _digest(CONTRACT_SOURCE))

    assert caught.value.fields == (differing,)


def test_a_stored_requirement_that_does_not_validate_is_a_mismatch(
    tmp_path: Path,
) -> None:
    dataset = defined_dataset(tmp_path, {MINIMAL_NAME: CONTRACT_SOURCE})
    path, stored = _contract_sidecar(dataset)
    requires = _object(stored["attributes"])["requires"]
    assert isinstance(requires, list)
    requires[0] = {"kind": "bogus"}
    _store(path, stored)

    with pytest.raises(DefinitionMismatch) as caught:
        _ = load_definition(_root(dataset), MINIMAL_NAME, _digest(CONTRACT_SOURCE))

    assert caught.value.fields == ("attributes.requires",)


def test_a_new_param_column_field_set_on_one_side_is_a_mismatch(tmp_path: Path) -> None:
    dataset = defined_dataset(tmp_path, {MINIMAL_NAME: CONTRACT_SOURCE})
    path, stored = _contract_sidecar(dataset)
    requires, _ = _contract_references(stored)
    requires["suffix"] = "_bin"
    _store(path, stored)

    with pytest.raises(DefinitionMismatch) as caught:
        _ = load_definition(_root(dataset), MINIMAL_NAME, _digest(CONTRACT_SOURCE))

    assert caught.value.fields == ("attributes.requires",)


def test_a_reach_declared_none_differs_from_an_undeclared_one(tmp_path: Path) -> None:
    dataset = defined_dataset(tmp_path, {MINIMAL_NAME: REACH_SOURCE})
    _ = _edit_sidecar(dataset, REACH_SOURCE, "attributes", "temporal_reach")

    with pytest.raises(DefinitionMismatch) as caught:
        _ = load_definition(_root(dataset), MINIMAL_NAME, _digest(REACH_SOURCE))

    assert caught.value.fields == ("attributes.temporal_reach",)


@pytest.mark.parametrize("key", ["digest", "name"])
def test_a_sidecar_of_another_version_is_corrupt(tmp_path: Path, key: str) -> None:
    dataset = defined_dataset(tmp_path, {MINIMAL_NAME: MINIMAL_SOURCE})
    path = _version_file(dataset, MINIMAL_NAME, MINIMAL_SOURCE, "json")
    stored = json.loads(path.read_text(encoding="utf-8"))
    stored[key] = {"digest": "0" * 64, "name": "elsewhere"}[key]
    _ = path.write_text(json.dumps(stored, sort_keys=True), encoding="utf-8")

    with pytest.raises(DefinitionCorrupt) as caught:
        _ = load_definition(_root(dataset), MINIMAL_NAME, _digest(MINIMAL_SOURCE))

    assert caught.value.path == path


def _registering_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> Dataset:
    """A dataset defining *source*, whose next load then registers."""
    monkeypatch.delenv(REGISTER_VARIABLE, raising=False)
    dataset = defined_dataset(tmp_path, {MINIMAL_NAME: source})
    monkeypatch.setenv(REGISTER_VARIABLE, "1")
    return dataset


def _refusal(dataset: Dataset, source: str) -> tuple[DefinitionFinding, ...]:
    """The findings that loading the version of *source* is refused with."""
    with pytest.raises(DefinitionInvalid) as caught:
        _ = load_definition(_root(dataset), MINIMAL_NAME, _digest(source))
    return caught.value.findings


def _checks(findings: tuple[DefinitionFinding, ...]) -> list[tuple[str, str | None]]:
    return [(each.check, each.field) for each in findings]


@pytest.fixture
def stray_feature_removed() -> Iterator[None]:
    """Remove the key that a registering source adds to ``FEATURES``."""
    from mosaic.behavior.feature_library.registry import FEATURES

    try:
        yield
    finally:
        _ = FEATURES.pop(STRAY_FEATURE, None)


@pytest.mark.usefixtures("stray_feature_removed")
def test_a_registration_made_at_load_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = CANARY_PREFIX + REGISTERING_SOURCE
    dataset = _registering_dataset(tmp_path, monkeypatch, source)
    canary = tmp_path / "canary"
    monkeypatch.setenv(CANARY_VARIABLE, str(canary))

    first = _refusal(dataset, source)
    second = _refusal(dataset, source)

    assert _checks(first) == [("registry", "FEATURES")]
    assert second == first
    assert len(canary.read_text(encoding="utf-8").splitlines()) == 1


@pytest.mark.usefixtures("stray_feature_removed")
def test_a_source_that_registers_and_raises_is_refused_from_the_next_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _registering_dataset(tmp_path, monkeypatch, RAISING_SOURCE)

    with pytest.raises(RuntimeError, match=RAISING_ERROR):
        _ = load_definition(_root(dataset), MINIMAL_NAME, _digest(RAISING_SOURCE))

    assert _checks(_refusal(dataset, RAISING_SOURCE)) == [("registry", "FEATURES")]


@pytest.mark.parametrize(
    ("source", "other_checks"),
    [(INIT_REGISTERING_SOURCE, []), (INIT_RAISING_SOURCE, [("construction", None)])],
    ids=["returns", "raises"],
)
@pytest.mark.usefixtures("stray_feature_removed")
def test_a_registration_made_by_init_is_refused_at_every_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    other_checks: list[tuple[str, str | None]],
) -> None:
    dataset = _registering_dataset(tmp_path, monkeypatch, source)

    first = _refusal(dataset, source)
    second = _refusal(dataset, source)

    assert _checks(first) == [*other_checks, ("registry", "FEATURES")]
    assert _checks(second) == [("registry", "FEATURES")]


@pytest.mark.parametrize(
    ("statements", "change"),
    [(OP_REPLACEMENT, "replaced"), (OP_REMOVAL, "removed")],
    ids=["replaced", "removed"],
)
@pytest.mark.parametrize("placed", [_at_load, _at_init], ids=["import", "init"])
def test_a_source_that_changes_a_built_in_op_is_refused_and_the_op_is_put_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    placed: Callable[[str], str],
    statements: str,
    change: str,
) -> None:
    fill_builtin_registries()
    built_in = OPS[REPLACED_OP]
    monkeypatch.setitem(OPS, REPLACED_OP, built_in)
    source = placed(statements)
    dataset = _registering_dataset(tmp_path, monkeypatch, source)

    first = _refusal(dataset, source)

    assert OPS[REPLACED_OP] is built_in
    assert _checks(first) == [("registry", "OPS")]
    assert f"{change} {REPLACED_OP}" in first[0].message
    assert _refusal(dataset, source) == first


def test_a_source_that_replaces_an_op_and_raises_leaves_the_built_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fill_builtin_registries()
    built_in = OPS[REPLACED_OP]
    monkeypatch.setitem(OPS, REPLACED_OP, built_in)
    source = _at_load(OP_REPLACEMENT + RAISE_AFTER)
    dataset = _registering_dataset(tmp_path, monkeypatch, source)

    with pytest.raises(RuntimeError, match=RAISING_ERROR):
        _ = load_definition(_root(dataset), MINIMAL_NAME, _digest(source))

    assert OPS[REPLACED_OP] is built_in
    assert _checks(_refusal(dataset, source)) == [("registry", "OPS")]


def test_a_remembered_refusal_is_gone_once_definitions_are_forgotten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mosaic.behavior.feature_library.registry import FEATURES

    dataset = _registering_dataset(tmp_path, monkeypatch, REGISTERING_SOURCE)

    with definitions_forgotten():
        try:
            _ = _refusal(dataset, REGISTERING_SOURCE)
        finally:
            _ = FEATURES.pop(STRAY_FEATURE, None)
    monkeypatch.delenv(REGISTER_VARIABLE)

    _ = load_definition(_root(dataset), MINIMAL_NAME, _digest(REGISTERING_SOURCE))


# --- an instance given a model fits nothing ----------------------------------

FIT_RUN_ID: Final = "1-abc"
MODEL: Final = {"feature": APPLYING_STORAGE, "run_id": FIT_RUN_ID}


class _BuiltIn(PlainFeature):
    """A built-in feature of the full protocol."""

    accepts_overlap = False


def _flags(feature: object) -> tuple[object, object]:
    """The ``fits`` and ``scope_dependent`` values of *feature*, ``None`` if unset."""
    return getattr(feature, "fits", None), getattr(feature, "scope_dependent", None)


def _applying(tmp_path: Path, params: dict[str, object] | None) -> Feature:
    """An instance of the applying definition's loaded class, built by its class."""
    dataset = defined_dataset(tmp_path, {APPLYING_NAME: APPLYING_SOURCE})
    cls = load_definition(_root(dataset), APPLYING_NAME, _digest(APPLYING_SOURCE))
    return built_by_class(cls, params)


def test_an_instance_given_a_model_is_narrowed_to_an_apply(tmp_path: Path) -> None:
    feature = _applying(tmp_path, {"model": MODEL})
    assert _flags(feature) == (True, True)
    expected = (
        DefinitionModel(feature=APPLYING_STORAGE, run_id=FIT_RUN_ID),
        DefinitionRef(APPLYING_NAME, _digest(APPLYING_SOURCE)),
    )

    assert applied_definition(feature) == expected
    narrow_to_apply(feature)

    assert _flags(feature) == (False, False)
    assert applied_definition(feature) == expected


def test_narrowing_is_idempotent(tmp_path: Path) -> None:
    feature = _applying(tmp_path, {"model": MODEL})

    narrow_to_apply(feature)
    narrow_to_apply(feature)

    assert _flags(feature) == (False, False)


def test_an_instance_without_a_model_keeps_its_flags(tmp_path: Path) -> None:
    feature = _applying(tmp_path, None)

    narrow_to_apply(feature)

    assert applied_definition(feature) is None
    assert _flags(feature) == (True, True)


def test_a_built_in_is_neither_narrowed_nor_reported_as_applying() -> None:
    feature = _BuiltIn()
    flags = _flags(feature)

    narrow_to_apply(feature)

    assert applied_definition(feature) is None
    assert _flags(feature) == flags


def test_a_source_declaring_a_multi_label_reader_loads_against_its_sidecar(
    tmp_path: Path,
) -> None:
    dataset = defined_dataset(tmp_path, {MINIMAL_NAME: MULTI_LABEL_SOURCE})

    cls = load_definition(_root(dataset), MINIMAL_NAME, _digest(MULTI_LABEL_SOURCE))

    assert getattr(cls, "multi_label_reader") is True


def test_a_definition_declared_before_the_field_whose_source_sets_it_is_a_mismatch(
    tmp_path: Path,
) -> None:
    dataset = defined_dataset(tmp_path, {MINIMAL_NAME: MULTI_LABEL_SOURCE})
    path = _edit_sidecar(dataset, MULTI_LABEL_SOURCE, "flags", "multi_label_reader")
    stored = json.loads(path.read_text(encoding="utf-8"))
    stored["format_version"] = 1
    _ = path.write_text(json.dumps(stored, sort_keys=True), encoding="utf-8")

    with pytest.raises(DefinitionMismatch) as caught:
        _ = load_definition(_root(dataset), MINIMAL_NAME, _digest(MULTI_LABEL_SOURCE))

    assert caught.value.fields == ("flags.multi_label_reader",)


def _label_inherited_fields(
    monkeypatch: pytest.MonkeyPatch,
    front: str = "Front keypoint",
    window: str = "Smoothing window",
) -> None:
    """Label one top-level and one nested field that ``INHERITING_SOURCE`` inherits."""
    label_field(monkeypatch, HeadingFeature.Params, "front_idx", front)
    label_field(monkeypatch, SamplingConfig, "smooth_win", window)


def _without_label_keys(value: JsonValue) -> JsonValue:
    """Return *value* without the ``descriptive_name`` of any record.

    A recorded default is data, and keeps its keys.
    """
    if isinstance(value, list):
        return [_without_label_keys(item) for item in value]
    if isinstance(value, dict):
        return {
            key: item if key == "default" else _without_label_keys(item)
            for key, item in value.items()
            if key != "descriptive_name"
        }
    return value


def _stored_without_labels(dataset: Dataset) -> tuple[Path, dict[str, JsonValue]]:
    """Rewrite the stored sidecar as one written while the toolkit had no labels."""
    path = _version_file(dataset, MINIMAL_NAME, INHERITING_SOURCE, "json")
    stored = JSON_OBJECT.validate_json(path.read_bytes())
    stored["params"] = _without_label_keys(stored["params"])
    stored["format_version"] = 1
    _store(path, stored)
    assert b"descriptive_name" not in path.read_bytes()
    return path, stored


def _label_of(model: object, field: str) -> str:
    assert isinstance(model, type) and issubclass(model, BaseModel)
    declared = own_declaration(model.model_fields[field])
    assert declared is not None
    return declared.descriptive_name


def test_a_label_that_a_toolkit_model_gained_is_no_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = defined_dataset(tmp_path, {MINIMAL_NAME: INHERITING_SOURCE})
    _ = _stored_without_labels(dataset)
    _label_inherited_fields(monkeypatch)
    digest = _digest(INHERITING_SOURCE)

    cls = load_definition(_root(dataset), MINIMAL_NAME, digest)

    module = importlib.import_module(definition_module_name(MINIMAL_NAME, digest))
    assert _label_of(getattr(cls, "Params"), "front_idx") == "Front keypoint"
    assert _label_of(getattr(module, "Sampling"), "smooth_win") == "Smoothing window"


@pytest.mark.parametrize("reworded", [False, True], ids=["as stored", "reworded"])
def test_a_definition_stored_with_toolkit_labels_loads(
    reworded: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = defined_dataset(tmp_path, {MINIMAL_NAME: INHERITING_SOURCE})
    path = _version_file(dataset, MINIMAL_NAME, INHERITING_SOURCE, "json")
    _label_inherited_fields(monkeypatch)
    # ``define_feature`` declares in a child interpreter, which the labels do not
    # reach. The sidecar it would write beside a labeled toolkit is declared here.
    labeled = declare_source(INHERITING_SOURCE.encode("utf-8"), MINIMAL_NAME)
    _ = path.write_bytes(sidecar_json(labeled))
    stored = JSON_OBJECT.validate_json(path.read_bytes())
    assert stored["format_version"] == 4
    params = stored["params"]
    assert isinstance(params, list)
    records = {record["name"]: record for record in map(_object, params)}
    assert records["front_idx"]["descriptive_name"] == "Front keypoint"
    fields = _object(records["direct"]["type"])["fields"]
    assert isinstance(fields, list)
    assert _object(fields[0])["descriptive_name"] == "Smoothing window"
    if reworded:
        _label_inherited_fields(monkeypatch, "Head keypoint", "Smoothing length")

    cls = load_definition(_root(dataset), MINIMAL_NAME, _digest(INHERITING_SOURCE))

    expected = "Head keypoint" if reworded else "Front keypoint"
    assert _label_of(getattr(cls, "Params"), "front_idx") == expected


def _reword_inherited_description(
    monkeypatch: pytest.MonkeyPatch, model: type[BaseModel], field: str
) -> None:
    redeclare_field(
        monkeypatch,
        model,
        field,
        lambda declared: replace(declared, description="Another description."),
    )


def _add_inherited_example(
    monkeypatch: pytest.MonkeyPatch, model: type[BaseModel], field: str
) -> None:
    redeclare_field(
        monkeypatch, model, field, lambda declared: replace(declared, examples=(7,))
    )


def _drop_inherited_unit(
    monkeypatch: pytest.MonkeyPatch, model: type[BaseModel], field: str
) -> None:
    redeclare_field(
        monkeypatch, model, field, lambda declared: replace(declared, unit="")
    )


@pytest.mark.parametrize(
    ("change", "model", "field"),
    [
        (_reword_inherited_description, HeadingFeature.Params, "front_idx"),
        (_reword_inherited_description, SamplingConfig, "smooth_win"),
        (_drop_inherited_unit, SamplingConfig, "smooth_win"),
        (_add_inherited_example, HeadingFeature.Params, "front_idx"),
        (_add_inherited_example, SamplingConfig, "smooth_win"),
    ],
    ids=["description", "nested description", "nested unit", "example", "nested"],
)
def test_a_changed_inherited_display_text_is_no_mismatch(
    change: Callable[[pytest.MonkeyPatch, type[BaseModel], str], None],
    model: type[BaseModel],
    field: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = defined_dataset(tmp_path, {MINIMAL_NAME: INHERITING_SOURCE})
    path = _version_file(dataset, MINIMAL_NAME, INHERITING_SOURCE, "json")
    stored = path.read_bytes()
    change(monkeypatch, model, field)

    cls = load_definition(_root(dataset), MINIMAL_NAME, _digest(INHERITING_SOURCE))

    assert getattr(cls, "name") == f"def:{MINIMAL_NAME}"
    assert path.read_bytes() == stored


def _stored_record(stored: dict[str, JsonValue], field: str) -> dict[str, JsonValue]:
    """The record of *field* in the params of a stored sidecar."""
    params = stored["params"]
    assert isinstance(params, list)
    (found,) = [record for each in params if (record := _object(each))["name"] == field]
    return found


def _stored_nested_record(stored: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """The record of ``smooth_win`` in the file's own model that ``direct`` holds."""
    fields = _object(_stored_record(stored, "direct")["type"])["fields"]
    assert isinstance(fields, list)
    (found,) = [
        record for each in fields if (record := _object(each))["name"] == "smooth_win"
    ]
    return found


def test_a_stored_unit_the_toolkit_lacks_is_no_mismatch(tmp_path: Path) -> None:
    dataset = defined_dataset(tmp_path, {MINIMAL_NAME: INHERITING_SOURCE})
    path, stored = _stored_without_labels(dataset)
    _stored_record(stored, "front_idx")["unit"] = "px"
    _store(path, stored)

    cls = load_definition(_root(dataset), MINIMAL_NAME, _digest(INHERITING_SOURCE))

    assert getattr(cls, "name") == f"def:{MINIMAL_NAME}"


@pytest.mark.parametrize(
    ("nested", "key", "value"),
    [
        (False, "default", 5),
        (False, "keypoint", "name"),
        (True, "default", 5),
        (True, "constraints", {"ge": 1}),
        (True, "hash_excluded", True),
    ],
    ids=["default", "keypoint", "nested default", "nested constraint", "nested hash"],
)
def test_a_changed_param_fact_beside_reworded_text_is_still_a_mismatch(
    nested: bool,
    key: str,
    value: JsonValue,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = defined_dataset(tmp_path, {MINIMAL_NAME: INHERITING_SOURCE})
    path, stored = _stored_without_labels(dataset)
    record = (
        _stored_nested_record(stored) if nested else _stored_record(stored, "front_idx")
    )
    assert record.get(key) != value
    record[key] = value
    _store(path, stored)
    _reword_inherited_description(monkeypatch, HeadingFeature.Params, "front_idx")
    _reword_inherited_description(monkeypatch, SamplingConfig, "smooth_win")

    with pytest.raises(DefinitionMismatch) as caught:
        _ = load_definition(_root(dataset), MINIMAL_NAME, _digest(INHERITING_SOURCE))

    assert caught.value.fields == ("params",)


def test_a_restated_field_stored_without_its_inherited_text_loads(
    tmp_path: Path,
) -> None:
    dataset = defined_dataset(tmp_path, {MINIMAL_NAME: RESTATING_SOURCE})
    path = _version_file(dataset, MINIMAL_NAME, RESTATING_SOURCE, "json")
    stored = JSON_OBJECT.validate_json(path.read_bytes())
    for record in (_stored_record(stored, "front_idx"), _stored_nested_record(stored)):
        assert record["description"]
        assert record["keypoint"] is None
        record["description"] = None
        record["unit"] = ""
    _store(path, stored)

    cls = load_definition(_root(dataset), MINIMAL_NAME, _digest(RESTATING_SOURCE))

    assert getattr(cls, "name") == f"def:{MINIMAL_NAME}"


@pytest.mark.parametrize("stored_examples", [None, [5]], ids=["added", "changed"])
def test_a_restated_field_whose_inherited_examples_changed_loads(
    stored_examples: list[JsonValue] | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = defined_dataset(tmp_path, {MINIMAL_NAME: RESTATING_SOURCE})
    path = _version_file(dataset, MINIMAL_NAME, RESTATING_SOURCE, "json")
    stored = JSON_OBJECT.validate_json(path.read_bytes())
    for record in (_stored_record(stored, "front_idx"), _stored_nested_record(stored)):
        assert "examples" not in record
        if stored_examples is not None:
            record["examples"] = stored_examples
            stored["format_version"] = 4
    _store(path, stored)
    _add_inherited_example(monkeypatch, HeadingFeature.Params, "front_idx")
    _add_inherited_example(monkeypatch, SamplingConfig, "smooth_win")
    digest = _digest(RESTATING_SOURCE)
    declared = declare_source(RESTATING_SOURCE.encode("utf-8"), MINIMAL_NAME)
    (front,) = [each for each in declared.params if each.name == "front_idx"]
    assert front.examples == (7,)

    cls = load_definition(_root(dataset), MINIMAL_NAME, digest)

    assert getattr(cls, "name") == f"def:{MINIMAL_NAME}"


@pytest.mark.parametrize("nested", [False, True], ids=["top level", "nested"])
def test_a_default_holding_a_label_key_is_still_compared(
    nested: bool, tmp_path: Path
) -> None:
    dataset = defined_dataset(tmp_path, {MINIMAL_NAME: TAGGED_SOURCE})
    path = _version_file(dataset, MINIMAL_NAME, TAGGED_SOURCE, "json")
    stored = JSON_OBJECT.validate_json(path.read_bytes())
    params = stored["params"]
    assert isinstance(params, list)
    records = {record["name"]: record for record in map(_object, params)}
    record = records["tags"]
    if nested:
        model = _object(_object(records["held"]["type"])["item"])
        fields = model["fields"]
        assert isinstance(fields, list)
        record = _object(fields[0])
    assert record["default"] == {"descriptive_name": "kept"}
    record["default"] = {"descriptive_name": "changed"}
    _store(path, stored)

    with pytest.raises(DefinitionMismatch) as caught:
        _ = load_definition(_root(dataset), MINIMAL_NAME, _digest(TAGGED_SOURCE))

    assert caught.value.fields == ("params",)


def _reword_inherited_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(HeadingFeature, "__doc__", "Another summary.")


def test_a_changed_inherited_summary_is_no_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = defined_dataset(tmp_path, {MINIMAL_NAME: SUBCLASS_SOURCE})
    path = _version_file(dataset, MINIMAL_NAME, SUBCLASS_SOURCE, "json")
    stored = path.read_bytes()
    inherited = first_docstring_line(HeadingFeature)
    assert JSON_OBJECT.validate_json(stored)["summary"] == inherited
    _reword_inherited_summary(monkeypatch)

    cls = load_definition(_root(dataset), MINIMAL_NAME, _digest(SUBCLASS_SOURCE))

    assert first_docstring_line(cls) == "Another summary."
    assert path.read_bytes() == stored


def test_a_changed_version_beside_a_reworded_summary_is_still_a_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = defined_dataset(tmp_path, {MINIMAL_NAME: SUBCLASS_SOURCE})
    path = _version_file(dataset, MINIMAL_NAME, SUBCLASS_SOURCE, "json")
    stored = JSON_OBJECT.validate_json(path.read_bytes())
    stored["version"] = "another"
    _store(path, stored)
    _reword_inherited_summary(monkeypatch)

    with pytest.raises(DefinitionMismatch) as caught:
        _ = load_definition(_root(dataset), MINIMAL_NAME, _digest(SUBCLASS_SOURCE))

    assert caught.value.fields == ("version",)


def test_helper_modules_are_forgotten_while_another_module_is_imported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    added = "added-during-the-removal"

    class AddsAModule(str):
        """A module name whose prefix check imports, as another thread may."""

        def startswith(self, *args: object) -> bool:
            sys.modules[added] = sys.modules[__name__]
            return False

    # Undone before the fixtures walk ``sys.modules`` themselves.
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, AddsAModule("adds-a-module"), sys)
        try:
            forget_helper_modules("mosaic_definitions.demo")
        finally:
            _ = sys.modules.pop(added, None)


# --- a version with helper files --------------------------------------------

_POINTS: Final = pd.DataFrame(
    {
        "frame": [0, 1],
        "time": [0.0, 0.1],
        "id": [0, 0],
        "group": ["g", "g"],
        "sequence": ["s", "s"],
        "X": [3.0, 6.0],
        "Y": [4.0, 8.0],
    }
)
"""Two rows whose distances from the origin are 5 and 10."""

_APPLY_LINE: Final = (
    '        out["distance"] = np.hypot(df["X"], df["Y"]) * self.params.scale\n'
)


def _in_apply(statement: str, factor: str) -> str:
    """``MINIMAL_SOURCE`` whose ``apply`` runs *statement* and multiplies by *factor*."""
    replaced = (
        f"        {statement}\n"
        '        out["distance"] = np.hypot(df["X"], df["Y"]) * self.params.scale'
        f" * {factor}\n"
    )
    assert _APPLY_LINE in MINIMAL_SOURCE
    return MINIMAL_SOURCE.replace(_APPLY_LINE, replaced, 1)


LATE_NAME: Final = "late"
LATE_SOURCE: Final = _in_apply("from .late import FACTOR", "FACTOR")
"""A source that imports the helper ``late`` first in ``apply``."""

CHAIN_SOURCE: Final = _in_apply("from .third import tripled", "tripled(FIRST)").replace(
    "from pathlib import Path\n",
    "from pathlib import Path\n\nfrom .first import FIRST\n",
    1,
)
CHAIN_HELPERS: Final = {
    "first": "from .second import SECOND\n\nFIRST = SECOND + 1\n",
    "second": "SECOND = 1\n",
    "third": (
        "from . import second\n\n\n"
        "def tripled(value):\n    return 3 * value * second.SECOND\n"
    ),
}

NAMED_HELPER_SOURCE: Final = SHARED_HELPER_SOURCE.replace(
    '    version = "1"\n',
    f'    name = "{SHARED_DISTANCE_NAME}"\n    version = "1"\n',
    1,
)
"""The shared helper whose base class has the name of its subclass."""


def _helped_digest(source: str, helpers: dict[str, str]) -> str:
    return definition_digest(
        source.encode("utf-8"),
        {name: text.encode("utf-8") for name, text in helpers.items()},
    )


def _helped_dataset(
    tmp_path: Path, name: str, source: str, helpers: dict[str, str]
) -> Dataset:
    return defined_dataset(tmp_path, {name: source}, {name: helpers})


def _load_helped(
    dataset: Dataset, name: str, source: str, helpers: dict[str, str]
) -> type[Feature]:
    return load_definition(_root(dataset), name, _helped_digest(source, helpers))


def _helped_file(
    dataset: Dataset, name: str, source: str, helpers: dict[str, str], helper: str
) -> Path:
    """The stored file of *helper*, or the version's ``.py`` for ``""``."""
    directory = _root(dataset) / name
    digest = _helped_digest(source, helpers)
    (version,) = [each for each in list_versions(directory) if each.digest == digest]
    if not helper:
        return directory / f"{version.stem}.py"
    return directory / version.stem / f"{helper}.py"


def _distances(cls: type[Feature]) -> list[float]:
    out = built_by_class(cls, None).apply(_POINTS)
    return [float(value) for value in out["distance"]]


def _modules_of(module_name: str) -> list[str]:
    return [
        name
        for name in sys.modules
        if name == module_name or name.startswith(f"{module_name}.")
    ]


def test_a_version_with_helpers_loads_as_a_marked_class(tmp_path: Path) -> None:
    helpers = {SHARED_HELPER_NAME: NAMED_HELPER_SOURCE}
    dataset = _helped_dataset(
        tmp_path, SHARED_DISTANCE_NAME, SHARED_DISTANCE_SOURCE, helpers
    )
    digest = _helped_digest(SHARED_DISTANCE_SOURCE, helpers)

    cls = load_definition(_root(dataset), SHARED_DISTANCE_NAME, digest)

    assert getattr(cls, "name") == f"def:{SHARED_DISTANCE_NAME}"
    assert getattr(cls, "__mosaic_definition__") == DefinitionRef(
        SHARED_DISTANCE_NAME, digest
    )
    (base,) = cls.__bases__
    module_name = definition_module_name(SHARED_DISTANCE_NAME, digest)
    assert base.__module__ == f"{module_name}.{SHARED_HELPER_NAME}"
    assert getattr(base, "name") == SHARED_DISTANCE_NAME
    assert _distances(cls) == [5.0, 10.0]


def test_helpers_import_each_other_and_inside_apply(tmp_path: Path) -> None:
    dataset = _helped_dataset(tmp_path, MINIMAL_NAME, CHAIN_SOURCE, CHAIN_HELPERS)

    cls = _load_helped(dataset, MINIMAL_NAME, CHAIN_SOURCE, CHAIN_HELPERS)

    assert _distances(cls) == [30.0, 60.0]


def test_versions_whose_helpers_of_one_name_differ_load_side_by_side(
    tmp_path: Path,
) -> None:
    first = {SHARED_HELPER_NAME: SHARED_HELPER_SOURCE}
    second = {SHARED_HELPER_NAME: SHARED_HELPER_SECOND_SOURCE}
    dataset = _helped_dataset(
        tmp_path, SHARED_DISTANCE_NAME, SHARED_DISTANCE_SOURCE, first
    )
    _ = define_feature(dataset, SHARED_DISTANCE_NAME, SHARED_DISTANCE_SOURCE, second)

    loaded = [
        _load_helped(dataset, SHARED_DISTANCE_NAME, SHARED_DISTANCE_SOURCE, helpers)
        for helpers in (first, second)
    ]

    assert [_distances(cls) for cls in loaded] == [[5.0, 10.0], [10.0, 20.0]]


_PAIRED_CANARY_SOURCE: Final = CANARY_PREFIX + PAIRED_SOURCE
_PAIRED_CANARY_HELPERS: Final = {
    name: CANARY_PREFIX + text for name, text in PAIRED_HELPERS.items()
}


def _edit_first(first: Path, second: Path) -> None:
    _ = first.write_bytes(first.read_bytes() + b"# edited\n")


def _delete_second(first: Path, second: Path) -> None:
    second.unlink()


def _swap(first: Path, second: Path) -> None:
    held = first.read_bytes()
    _ = first.write_bytes(second.read_bytes())
    _ = second.write_bytes(held)


_OTHER_BYTES: Final = (
    "holds bytes whose SHA-256 is not the one that the version's digest covers"
)


@pytest.mark.parametrize(
    ("damage", "helper", "reason"),
    [
        (_edit_first, "first", _OTHER_BYTES),
        (_delete_second, "second", "is missing"),
        (_swap, "first", _OTHER_BYTES),
    ],
    ids=["edited", "deleted", "swapped"],
)
def test_a_damaged_helper_is_refused_before_any_file_runs(
    damage: Callable[[Path, Path], None],
    helper: str,
    reason: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, helpers = _PAIRED_CANARY_SOURCE, _PAIRED_CANARY_HELPERS
    dataset = _helped_dataset(tmp_path, MINIMAL_NAME, source, helpers)
    first, second, named = (
        _helped_file(dataset, MINIMAL_NAME, source, helpers, each)
        for each in ("first", "second", helper)
    )
    damage(first, second)
    canary = tmp_path / "canary"
    monkeypatch.setenv(CANARY_VARIABLE, str(canary))

    with pytest.raises(DefinitionCorrupt) as caught:
        _ = _load_helped(dataset, MINIMAL_NAME, source, helpers)

    assert caught.value.error_reason() == "definition_corrupt"
    assert caught.value.path == named
    assert str(caught.value).endswith(reason)
    assert not canary.exists()


def test_an_edited_source_of_a_version_with_helpers_runs_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, helpers = _PAIRED_CANARY_SOURCE, _PAIRED_CANARY_HELPERS
    dataset = _helped_dataset(tmp_path, MINIMAL_NAME, source, helpers)
    path = _helped_file(dataset, MINIMAL_NAME, source, helpers, "")
    _ = path.write_bytes(path.read_bytes() + b"# edited\n")
    canary = tmp_path / "canary"
    monkeypatch.setenv(CANARY_VARIABLE, str(canary))

    with pytest.raises(DefinitionCorrupt) as caught:
        _ = _load_helped(dataset, MINIMAL_NAME, source, helpers)

    assert caught.value.path == path
    assert str(caught.value).endswith(
        "and its helper files do not give the digest in its name"
    )
    assert not canary.exists()


def test_a_helper_first_imported_late_runs_the_bytes_that_were_checked(
    tmp_path: Path,
) -> None:
    helpers = {LATE_NAME: "FACTOR = 2\n"}
    dataset = _helped_dataset(tmp_path, MINIMAL_NAME, LATE_SOURCE, helpers)
    cls = _load_helped(dataset, MINIMAL_NAME, LATE_SOURCE, helpers)
    path = _helped_file(dataset, MINIMAL_NAME, LATE_SOURCE, helpers, LATE_NAME)
    _ = path.write_text("FACTOR = 7\n", encoding="utf-8")

    assert _distances(cls) == [10.0, 20.0]


def test_a_file_added_to_a_version_is_not_importable(tmp_path: Path) -> None:
    helpers = {LATE_NAME: "FACTOR = 2\n"}
    dataset = _helped_dataset(tmp_path, MINIMAL_NAME, LATE_SOURCE, helpers)
    path = _helped_file(dataset, MINIMAL_NAME, LATE_SOURCE, helpers, LATE_NAME)
    _ = path.with_name("added.py").write_text("ADDED = 1\n", encoding="utf-8")
    _ = _load_helped(dataset, MINIMAL_NAME, LATE_SOURCE, helpers)
    digest = _helped_digest(LATE_SOURCE, helpers)
    module_name = definition_module_name(MINIMAL_NAME, digest)

    with pytest.raises(ModuleNotFoundError, match="no feature definition"):
        _ = importlib.import_module(f"{module_name}.added")


def test_a_mismatch_leaves_no_module_of_the_version_and_a_retry_loads(
    tmp_path: Path,
) -> None:
    helpers = {SHARED_HELPER_NAME: SHARED_HELPER_SOURCE}
    dataset = _helped_dataset(
        tmp_path, SHARED_DISTANCE_NAME, SHARED_DISTANCE_SOURCE, helpers
    )
    path = _helped_file(
        dataset, SHARED_DISTANCE_NAME, SHARED_DISTANCE_SOURCE, helpers, ""
    ).with_suffix(".json")
    intact = path.read_bytes()
    recorded = json.loads(intact)
    recorded["flags"]["scope_dependent"] = True
    _ = path.write_text(json.dumps(recorded, sort_keys=True), encoding="utf-8")
    digest = _helped_digest(SHARED_DISTANCE_SOURCE, helpers)
    module_name = definition_module_name(SHARED_DISTANCE_NAME, digest)

    with pytest.raises(DefinitionMismatch) as caught:
        _ = load_definition(_root(dataset), SHARED_DISTANCE_NAME, digest)

    assert caught.value.fields == ("flags.scope_dependent",)
    assert _modules_of(module_name) == []
    _ = path.write_bytes(intact)
    cls = load_definition(_root(dataset), SHARED_DISTANCE_NAME, digest)
    assert _distances(cls) == [5.0, 10.0]


_REGISTERING_HELPER: Final = f"""import os

FACTOR = 2

if os.environ.get("{REGISTER_VARIABLE}"):
    from mosaic.behavior.feature_library.registry import FEATURES

    FEATURES.setdefault("{STRAY_FEATURE}", dict)
"""
_LOAD_IMPORT_SOURCE: Final = MINIMAL_SOURCE + "\nfrom . import late\n"
_INIT_IMPORT_SOURCE: Final = MINIMAL_SOURCE.replace(
    _PARAMS_LINE, _PARAMS_LINE + "        from . import late\n", 1
)


def _registering_helper_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> tuple[Dataset, dict[str, str]]:
    """A dataset defining *source* with a helper that registers from now on."""
    monkeypatch.delenv(REGISTER_VARIABLE, raising=False)
    helpers = {LATE_NAME: _REGISTERING_HELPER}
    dataset = _helped_dataset(tmp_path, MINIMAL_NAME, source, helpers)
    monkeypatch.setenv(REGISTER_VARIABLE, "1")
    return dataset, helpers


@pytest.mark.usefixtures("stray_feature_removed")
def test_a_helper_that_registers_when_apply_imports_it_is_refused_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset, helpers = _registering_helper_dataset(tmp_path, monkeypatch, LATE_SOURCE)
    cls = _load_helped(dataset, MINIMAL_NAME, LATE_SOURCE, helpers)

    with pytest.raises(DefinitionInvalid) as first:
        _ = _distances(cls)
    with pytest.raises(DefinitionInvalid) as second:
        _ = _distances(cls)

    assert _checks(first.value.findings) == [("registry", "FEATURES")]
    assert second.value.findings == first.value.findings


@pytest.mark.parametrize(
    "source", [_LOAD_IMPORT_SOURCE, _INIT_IMPORT_SOURCE], ids=["at load", "in init"]
)
@pytest.mark.usefixtures("stray_feature_removed")
def test_a_helper_that_registers_during_a_load_is_refused_at_every_load(
    source: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset, helpers = _registering_helper_dataset(tmp_path, monkeypatch, source)
    digest = _helped_digest(source, helpers)

    refusals: list[tuple[DefinitionFinding, ...]] = []
    for _attempt in range(2):
        with pytest.raises(DefinitionInvalid) as caught:
            _ = load_definition(_root(dataset), MINIMAL_NAME, digest)
        refusals.append(caught.value.findings)

    first, second = refusals
    assert _checks(first).count(("registry", "FEATURES")) == 1
    assert _checks(second) == [("registry", "FEATURES")]
    module_name = definition_module_name(MINIMAL_NAME, digest)
    assert _modules_of(module_name) == []


_UNPICKLE_PROGRAM: Final = """
import pickle
import sys
from pathlib import Path

from mosaic.core.pipeline.definitions.loader import register_definitions_root

root, pickled, module_name = sys.argv[1:4]
register_definitions_root(Path(root))
assert module_name not in sys.modules
origin = pickle.loads(Path(pickled).read_bytes())
print(type(origin).__module__, origin.x, module_name in sys.modules)
"""


@pytest.mark.slow
def test_an_object_of_a_helper_class_unpickles_in_a_fresh_process(
    tmp_path: Path,
) -> None:
    """An import of the helper by name imports and checks its version first."""
    helpers = {SHARED_HELPER_NAME: SHARED_HELPER_SOURCE}
    dataset = _helped_dataset(
        tmp_path, SHARED_DISTANCE_NAME, SHARED_DISTANCE_SOURCE, helpers
    )
    digest = _helped_digest(SHARED_DISTANCE_SOURCE, helpers)
    _ = load_definition(_root(dataset), SHARED_DISTANCE_NAME, digest)
    module_name = definition_module_name(SHARED_DISTANCE_NAME, digest)
    helper = sys.modules[f"{module_name}.{SHARED_HELPER_NAME}"]
    origin_class: object = getattr(helper, "Origin")
    assert isinstance(origin_class, type)
    pickled = tmp_path / "origin.pkl"
    _ = pickled.write_bytes(pickle.dumps(type.__call__(origin_class, 3.0)))

    reported = run_fresh(
        _UNPICKLE_PROGRAM, args=[str(_root(dataset)), str(pickled), module_name]
    ).split()

    assert reported == [f"{module_name}.{SHARED_HELPER_NAME}", "3.0", "True"]
