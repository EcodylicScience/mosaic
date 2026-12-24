"""The ``mosaic.track_schemas`` group: an installed package's track schemas.

An entry point of the group names a ``TrackSchema`` under the schema's name. The
group loads before the first lookup of a name that is not registered and before
the converters, and a refused entry point is recorded and not registered, so a
package that fails does not take the built-ins down with it. A converter that a
schema's module decorates is decided by the load of its own group.
"""

from __future__ import annotations

import re
import sys
import textwrap
import threading
from collections.abc import Callable, Mapping
from importlib.metadata import EntryPoint
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.label_converter import (
    LABEL_CONVERTER_GROUP,
    LABEL_CONVERTERS,
    ensure_label_converters_registered,
    refused_label_converters,
)
from mosaic.core.pipeline.definitions.define import define_feature
from mosaic.core.pipeline.graph.columns import (
    converter_tracks_columns,
    tracks_provides,
)
from mosaic.core.pipeline.graph.resolve import builtin_declaration_catalog
from mosaic.core.schema import (
    TRACK_SCHEMA_GROUP,
    TRACK_SCHEMAS,
    UnknownTrackSchemaError,
    builtin_track_schemas,
    ensure_track_schema,
    get_track_schema,
    keypoint_families,
    refused_track_schemas,
    schema_family,
    schema_space,
    track_schema_origin,
)
from mosaic.core.track_converter import (
    TRACK_CONVERTER_GROUP,
    TRACK_CONVERTERS,
    get_track_converter,
    refused_track_converters,
    track_converter_origin,
)
from mosaic.entry_points import InstalledOrigin
from tests.helpers import (
    MINIMAL_NAME,
    MINIMAL_SOURCE,
    AcmeEntryPoint,
    defined_dataset,
    installed_track_schemas,
    plugin_module,
    run_with_distribution,
)

FISH = "acme__fish_v1"
ROWS = "acme__rows"
SCORES = "acme__scores.behavior"

HEADER = """
from mosaic.core.label_converter import LabelConverter, register_label_converter
from mosaic.core.schema import TrackSchema, register_track_schema
from mosaic.core.track_converter import TrackConverter, register_track_converter
"""


def _schema(
    variable: str,
    name: str,
    extends: str | None = "mosaic_v1",
    extra: str = "",
) -> str:
    """The source of one schema object."""
    return f"{variable} = TrackSchema(name={name!r}, extends={extends!r}{extra})\n"


def _converter(
    class_name: str,
    src_format: str,
    output_schema: str = "mosaic_v1",
    *,
    version: str = "1.0",
    decorate: bool = True,
) -> str:
    decorator = "@register_track_converter\n" if decorate else ""
    return f"""
{decorator}class {class_name}(TrackConverter):
    src_format = {src_format!r}
    version = {version!r}
    output_schema = {output_schema!r}

    def convert(self, path, params, hints):
        raise NotImplementedError
"""


def _label(
    class_name: str,
    src_format: str,
    *,
    version: str = "1.0",
) -> str:
    return f"""
@register_label_converter
class {class_name}(LabelConverter):
    src_format = {src_format!r}
    label_kind = "behavior"
    version = {version!r}
"""


FISH_SOURCE = HEADER + _schema("FISH", FISH, extra=', required={"tail"}')


def _point(name: str, module: str, attribute: str, group: str) -> EntryPoint:
    return AcmeEntryPoint(name=name, value=f"{module}:{attribute}", group=group)


def _schema_point(name: str, module: str, attribute: str) -> EntryPoint:
    return _point(name, module, attribute, TRACK_SCHEMA_GROUP)


# --- A schema that an installed package declares ------------------------------


def test_an_installed_schema_is_registered_beside_the_built_ins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builtins = builtin_track_schemas()
    module = plugin_module(tmp_path, monkeypatch, FISH_SOURCE)

    with installed_track_schemas(monkeypatch, _schema_point(FISH, module, "FISH")):
        schema = get_track_schema(FISH)

        assert schema is not None
        assert schema.required == builtins["mosaic_v1"].required | {"tail"}
        assert schema.space == "image_px"
        assert track_schema_origin(FISH) == InstalledOrigin(
            group=TRACK_SCHEMA_GROUP,
            name=FISH,
            distribution="acme-tracks",
            version="1.2.0",
            value=f"{module}:FISH",
        )
        assert track_schema_origin("mosaic_v1") is None
        assert FISH not in builtin_track_schemas()
        for name, built_in in builtins.items():
            assert TRACK_SCHEMAS[name] is built_in


def _register_a_converter_of_the_schema() -> None:
    namespace: dict[str, object] = {"__name__": "acme_notebook"}
    exec(HEADER + _converter("NotebookConverter", ROWS, FISH), namespace)


FIRST_LOOKUPS: dict[str, Callable[[], object]] = {
    "schema_family": lambda: schema_family(FISH),
    "schema_space": lambda: schema_space(FISH),
    "keypoint_families": lambda: keypoint_families(FISH),
    "ensure_track_schema": lambda: ensure_track_schema(pd.DataFrame(), FISH),
    "list_schemas": lambda: Dataset.__new__(Dataset).list_schemas(),
    "tracks_provides": tracks_provides,
    "converter_tracks_columns": lambda: converter_tracks_columns(
        builtin_declaration_catalog(), FISH, False
    ),
    "register_track_converter": _register_a_converter_of_the_schema,
}


@pytest.mark.parametrize("lookup", FIRST_LOOKUPS)
def test_each_first_lookup_loads_the_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lookup: str
) -> None:
    _ = builtin_declaration_catalog()
    module = plugin_module(tmp_path, monkeypatch, FISH_SOURCE)

    with installed_track_schemas(
        monkeypatch, _schema_point(FISH, module, "FISH")
    ) as groups:
        _ = FIRST_LOOKUPS[lookup]()

        assert TRACK_SCHEMA_GROUP in groups
        assert FISH in TRACK_SCHEMAS


# --- Refusals ------------------------------------------------------------------

REFUSED_SOURCE = (
    HEADER
    + _schema("GOOD", FISH)
    + _schema("BUILT_IN", "mosaic_v1", None, ', space="image_px"')
    + _schema("NO_NAMESPACE", "fish_v1")
    + _schema("OTHER_NAME", "acme__other")
    + _schema("UNKNOWN_BASE", "acme__unknown_base", "acme__absent")
    + _schema("OTHER_SPACE", "acme__other_space", extra=', space="plane_cm"')
    + _schema("NO_SPACE", "acme__no_space", None)
    + "NOT_A_SCHEMA = 'text'\n"
)


@pytest.mark.parametrize(
    ("name", "attribute", "pattern"),
    [
        ("mosaic_v1", "BUILT_IN", "names a built-in track schema"),
        ("fish_v1", "NO_NAMESPACE", "does not name a namespace"),
        ("acme__absent_attribute", "ABSENT", "could not be loaded"),
        ("acme__text", "NOT_A_SCHEMA", "is a str, not a TrackSchema"),
        ("acme__fish_v2", "OTHER_NAME", "holds a schema named 'acme__other'"),
        ("acme__unknown_base", "UNKNOWN_BASE", "acme__absent"),
        ("acme__other_space", "OTHER_SPACE", "declares space 'plane_cm'"),
        ("acme__no_space", "NO_SPACE", "no space, neither declared nor inherited"),
    ],
)
def test_an_entry_point_is_refused_and_the_built_ins_stay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    attribute: str,
    pattern: str,
) -> None:
    builtins = builtin_track_schemas()
    module = plugin_module(tmp_path, monkeypatch, REFUSED_SOURCE)

    with installed_track_schemas(monkeypatch, _schema_point(name, module, attribute)):
        recorded = refused_track_schemas()[name]

        assert re.search(pattern, recorded), recorded
        assert f"entry point {name!r} of distribution 'acme-tracks'" in recorded
        assert builtin_track_schemas() == builtins
        assert track_schema_origin(name) is None
        if name not in builtins:
            assert name not in TRACK_SCHEMAS
            with pytest.raises(UnknownTrackSchemaError) as caught:
                _ = ensure_track_schema(pd.DataFrame(), name)
            assert recorded in str(caught.value)


def test_a_name_declared_twice_registers_neither(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = plugin_module(tmp_path, monkeypatch, REFUSED_SOURCE)
    first = _schema_point(FISH, module, "GOOD")
    second = EntryPoint(name=FISH, value=f"{module}:GOOD", group=TRACK_SCHEMA_GROUP)

    with installed_track_schemas(monkeypatch, first, second):
        recorded = refused_track_schemas()[FISH]

        assert "declared twice" in recorded
        assert "distribution 'acme-tracks'" in recorded
        assert "an unknown distribution" in recorded
        assert FISH not in TRACK_SCHEMAS


def test_an_unknown_name_names_the_schema_and_the_group() -> None:
    with pytest.raises(UnknownTrackSchemaError) as caught:
        _ = ensure_track_schema(pd.DataFrame(), "acme__absent")

    assert "'acme__absent'" in str(caught.value)
    assert TRACK_SCHEMA_GROUP in str(caught.value)
    assert "register_track_schema" in str(caught.value)


# --- A schema that builds on another installed one ------------------------------


@pytest.mark.parametrize(("base", "derived"), [("a", "b"), ("b", "a")])
def test_an_installed_schema_extends_another_whichever_name_sorts_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, base: str, derived: str
) -> None:
    source = (
        HEADER
        + _schema("BASE", f"acme__{base}")
        + _schema("DERIVED", f"acme__{derived}", f"acme__{base}")
    )
    module = plugin_module(tmp_path, monkeypatch, source)

    with installed_track_schemas(
        monkeypatch,
        _schema_point(f"acme__{base}", module, "BASE"),
        _schema_point(f"acme__{derived}", module, "DERIVED"),
    ):
        assert refused_track_schemas() == {}
        assert schema_family(f"acme__{derived}") == "mosaic_v1"


def test_a_cycle_and_an_extension_of_a_refused_schema_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = (
        HEADER
        + _schema("ONE", "acme__one", "acme__two")
        + _schema("TWO", "acme__two", "acme__one")
        + _schema("BAD", "acme__bad", None)
        + _schema("ON_BAD", "acme__a_on_bad", "acme__bad")
    )
    module = plugin_module(tmp_path, monkeypatch, source)
    declared = {
        "acme__one": "ONE",
        "acme__two": "TWO",
        "acme__bad": "BAD",
        "acme__a_on_bad": "ON_BAD",
    }

    with installed_track_schemas(
        monkeypatch,
        *(_schema_point(name, module, attr) for name, attr in declared.items()),
    ):
        refused = refused_track_schemas()

        assert set(refused) == set(declared)
        assert "'acme__one'" in refused["acme__two"]
        assert "'acme__two'" in refused["acme__one"]
        assert "'acme__bad'" in refused["acme__a_on_bad"]
        assert not set(declared) & set(TRACK_SCHEMAS)


# --- Schemas and converters ------------------------------------------------------


@pytest.mark.parametrize("schema_name", ["acme__a", "acme__z"])
def test_an_installed_converter_may_name_an_installed_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, schema_name: str
) -> None:
    source = (
        HEADER
        + _schema("SCHEMA", schema_name)
        + _converter("AcmeConverter", ROWS, schema_name, decorate=False)
    )
    module = plugin_module(tmp_path, monkeypatch, source)

    with installed_track_schemas(
        monkeypatch,
        _schema_point(schema_name, module, "SCHEMA"),
        _point(ROWS, module, "AcmeConverter", TRACK_CONVERTER_GROUP),
    ):
        assert get_track_converter(ROWS).output_schema == schema_name


def test_a_converter_module_still_registers_a_schema_of_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = (
        HEADER
        + _schema("OWN", "acme_own_v1")
        + "register_track_schema(OWN)\n"
        + _converter("AcmeConverter", ROWS, "acme_own_v1")
    )
    module = plugin_module(tmp_path, monkeypatch, source)

    try:
        with installed_track_schemas(
            monkeypatch,
            _point(ROWS, module, "AcmeConverter", TRACK_CONVERTER_GROUP),
        ):
            assert get_track_converter(ROWS).output_schema == "acme_own_v1"
            assert schema_family("acme_own_v1") == "mosaic_v1"
    finally:
        _ = TRACK_SCHEMAS.pop("acme_own_v1", None)


def test_a_schema_module_that_looks_up_a_converter_does_not_refuse_converters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    looking = (
        HEADER
        + "from mosaic.core.track_converter import ensure_track_converters_registered\n"
        + "ensure_track_converters_registered()\n"
        + _schema("FIRST", "acme__a")
    )
    later = HEADER + _schema("LATER", "acme__z")
    converter = HEADER + _converter("Late", ROWS, "acme__z", decorate=False)
    first = plugin_module(tmp_path, monkeypatch, looking)
    second = plugin_module(tmp_path, monkeypatch, later)
    third = plugin_module(tmp_path, monkeypatch, converter)

    with installed_track_schemas(
        monkeypatch,
        _schema_point("acme__a", first, "FIRST"),
        _schema_point("acme__z", second, "LATER"),
        _point(ROWS, third, "Late", TRACK_CONVERTER_GROUP),
    ):
        assert get_track_converter(ROWS).output_schema == "acme__z"
        assert refused_track_converters() == {}
        assert refused_track_schemas() == {}


def test_two_threads_that_make_the_first_lookups_both_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = (
        "import time\ntime.sleep(0.2)\n"
        + HEADER
        + _schema("FISH", FISH)
        + _converter("AcmeConverter", ROWS, FISH, decorate=False)
    )
    module = plugin_module(tmp_path, monkeypatch, source)
    found: dict[str, object] = {}

    with installed_track_schemas(
        monkeypatch,
        _schema_point(FISH, module, "FISH"),
        _point(ROWS, module, "AcmeConverter", TRACK_CONVERTER_GROUP),
    ):
        lookups: dict[str, Callable[[], object]] = {
            "schema": lambda: schema_family(FISH),
            "converter": lambda: get_track_converter(ROWS).output_schema,
        }

        def look_up(key: str) -> None:
            found[key] = lookups[key]()

        threads = [
            threading.Thread(target=look_up, args=(key,), daemon=True)
            for key in lookups
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)

        assert not any(thread.is_alive() for thread in threads)
        assert found == {"schema": "mosaic_v1", "converter": FISH}


@pytest.mark.parametrize("converter_name", ["acme__a_user", "acme__z_user"])
def test_a_schema_module_converter_may_name_a_schema_of_another_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, converter_name: str
) -> None:
    schema_name = "acme__m_base"
    user = HEADER + _schema("USER", converter_name) + _converter("C", ROWS, schema_name)
    base = HEADER + _schema("BASE", schema_name)
    user_module = plugin_module(tmp_path, monkeypatch, user)
    base_module = plugin_module(tmp_path, monkeypatch, base)

    with installed_track_schemas(
        monkeypatch,
        _schema_point(converter_name, user_module, "USER"),
        _schema_point(schema_name, base_module, "BASE"),
        _point(ROWS, user_module, "C", TRACK_CONVERTER_GROUP),
    ):
        assert get_track_converter(ROWS).output_schema == schema_name
        assert refused_track_schemas() == {}


def test_a_schema_module_that_raises_leaves_neither_schema_nor_converter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = (
        HEADER
        + _schema("FISH", FISH)
        + "register_track_schema(FISH)\n"
        + _converter("AcmeConverter", ROWS)
        + _label("AcmeLabels", "acme__scores")
        + "raise RuntimeError('broken')\n"
    )
    module = plugin_module(tmp_path, monkeypatch, source)

    with installed_track_schemas(monkeypatch, _schema_point(FISH, module, "FISH")):
        assert "broken" in refused_track_schemas()[FISH]
        ensure_label_converters_registered()

        assert FISH not in TRACK_SCHEMAS
        assert ROWS not in TRACK_CONVERTERS
        assert ("acme__scores", "behavior") not in LABEL_CONVERTERS


# --- Converters that a schema's module decorates -----------------------------------

TRACK_CASES = {
    "valid": _converter("Second", "acme__second"),
    "invalid_version": _converter("Second", "acme__second", version="one"),
    "twice": _converter("Second", "acme__second"),
    "built_in": _converter("Second", "trex_npz"),
    "not_named": _converter("Second", "acme__second"),
}

LABEL_CASES = {
    "valid": _label("Second", "acme__second"),
    "invalid_version": _label("Second", "acme__second", version="one"),
    "twice": _label("Second", "acme__second"),
    "built_in": _label("Second", "boris_aggregated_csv"),
    "not_named": _label("Second", "acme__second"),
}


def _case_points(
    case: str, module: str, group: str, first: str, second: str
) -> list[EntryPoint]:
    found = [_point(first, module, "First", group)]
    if case != "not_named":
        found.append(_point(second, module, "Second", group))
    if case == "twice":
        found.append(EntryPoint(name=second, value=f"{module}:Second", group=group))
    return found


def _keys(registry: Mapping[str, type[object]]) -> dict[str, str]:
    return {key: cls.__name__ for key, cls in registry.items()}


@pytest.mark.parametrize("schema_first", [True, False])
@pytest.mark.parametrize("case", TRACK_CASES)
def test_a_schema_point_changes_no_track_converter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, schema_first: bool
) -> None:
    source = (
        HEADER
        + _schema("FISH", FISH)
        + _converter("First", "acme__first")
        + TRACK_CASES[case]
    )
    outcomes: list[tuple[dict[str, str], set[str]]] = []
    for with_schema in (False, True):
        module = plugin_module(tmp_path, monkeypatch, source)
        found = _case_points(
            case, module, TRACK_CONVERTER_GROUP, "acme__first", "acme__second"
        )
        if with_schema:
            found.append(_schema_point(FISH, module, "FISH"))
        with installed_track_schemas(monkeypatch, *found):
            if schema_first:
                _ = schema_family(FISH)
            built_in = get_track_converter("trex_npz")
            assert track_converter_origin("trex_npz") is None
            assert type(built_in).__module__.startswith("mosaic.")
            outcomes.append((_keys(TRACK_CONVERTERS), set(refused_track_converters())))

    assert outcomes[0] == outcomes[1]
    converters, _ = outcomes[1]
    assert ("acme__first" in converters) == (case != "built_in")
    assert ("acme__second" in converters) == (case == "valid")


@pytest.mark.parametrize("schema_first", [True, False])
@pytest.mark.parametrize("case", LABEL_CASES)
def test_a_schema_point_changes_no_label_converter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, schema_first: bool
) -> None:
    source = (
        HEADER
        + _schema("FISH", FISH)
        + _label("First", "acme__first")
        + LABEL_CASES[case]
    )
    outcomes: list[tuple[set[tuple[str, str]], set[str]]] = []
    for with_schema in (False, True):
        module = plugin_module(tmp_path, monkeypatch, source)
        found = _case_points(
            case,
            module,
            LABEL_CONVERTER_GROUP,
            "acme__first.behavior",
            "acme__second.behavior",
        )
        if with_schema:
            found.append(_schema_point(FISH, module, "FISH"))
        with installed_track_schemas(monkeypatch, *found):
            if schema_first:
                _ = schema_family(FISH)
            ensure_label_converters_registered()
            outcomes.append((set(LABEL_CONVERTERS), set(refused_label_converters())))

    assert outcomes[0] == outcomes[1]
    converters, _ = outcomes[1]
    assert (("acme__first", "behavior") in converters) == (case != "built_in")
    assert (("acme__second", "behavior") in converters) == (case == "valid")


# --- A fresh process -----------------------------------------------------------------

LOOKING_SOURCE = MINIMAL_SOURCE + textwrap.dedent(
    """
    from mosaic.core.schema import schema_family

    FAMILY = schema_family("acme__fish_v1")
    """
)


def test_a_definition_that_looks_up_a_schema_loads_beside_a_plugin_schema(
    tmp_path: Path,
) -> None:
    dataset = defined_dataset(tmp_path / "data", {})
    _ = define_feature(dataset, MINIMAL_NAME, LOOKING_SOURCE)
    program = (
        "from mosaic.core.dataset import Dataset\n"
        "from mosaic.core.pipeline.definitions.define import load_feature_definition\n"
        f"dataset = Dataset({str(dataset.manifest_path)!r}).load()\n"
        f"load_feature_definition(dataset, 'def:{MINIMAL_NAME}')\n"
    )
    plugin = tmp_path / "plugin"
    plugin.mkdir()

    result = run_with_distribution(
        plugin,
        f"[{TRACK_SCHEMA_GROUP}]\n{FISH} = acme_fish_schema:FISH\n",
        {"acme_fish_schema": FISH_SOURCE},
        [sys.executable, "-c", program],
    )

    assert result.returncode == 0, result.stderr


def test_importing_the_registry_loads_no_package(tmp_path: Path) -> None:
    program = (
        "import sys\nimport mosaic.core.schema\nimport mosaic.core.track_library\n"
        "assert 'acme_fish_schema' not in sys.modules\n"
    )

    result = run_with_distribution(
        tmp_path,
        f"[{TRACK_SCHEMA_GROUP}]\n{FISH} = acme_fish_schema:FISH\n",
        {"acme_fish_schema": FISH_SOURCE},
        [sys.executable, "-c", program],
    )

    assert result.returncode == 0, result.stderr


def test_a_schema_module_cannot_take_a_built_in_format_before_the_built_ins_load(
    tmp_path: Path,
) -> None:
    source = HEADER + _schema("FISH", FISH) + _converter("Second", "trex_npz")
    program = (
        "from mosaic.core.schema import refused_track_schemas, schema_family\n"
        f"schema_family('{FISH}')\n"
        "from mosaic.core.track_converter import get_track_converter\n"
        "converter = get_track_converter('trex_npz')\n"
        "assert type(converter).__module__.startswith('mosaic.')\n"
        f"assert 'registered to' in refused_track_schemas()['{FISH}']\n"
    )

    result = run_with_distribution(
        tmp_path,
        f"[{TRACK_SCHEMA_GROUP}]\n{FISH} = acme_fish_schema:FISH\n",
        {"acme_fish_schema": source},
        [sys.executable, "-c", program],
    )

    assert result.returncode == 0, result.stderr
