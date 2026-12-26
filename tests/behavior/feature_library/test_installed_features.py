"""The ``mosaic.features`` group: an installed package's features.

An entry point of the group names a feature class under the feature's ``name``,
``<namespace>__<name>``. ``ensure_features_registered`` loads every one once per
process, after the built-ins, and a refused entry point is recorded and not
registered, so a package that fails does not take the built-ins down with it.
"""

from __future__ import annotations

import importlib
import json
import re
import sys
import textwrap
from collections.abc import Iterator
from dataclasses import dataclass
from importlib.metadata import EntryPoint
from pathlib import Path
from typing import cast

import pandas as pd
import pytest
import typer

from mosaic.behavior.feature_library.registry import (
    FEATURE_GROUP,
    FEATURES,
    builtin_features,
    ensure_features_registered,
    feature_class_problem,
    feature_origin,
    refused_features,
    register_feature,
)
from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.cli._features import feature_class_for_slug as cli_feature_class
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.definitions.store import DefinitionModelMissing
from mosaic.core.pipeline.graph.lanes import lane_for_step
from mosaic.core.pipeline.graph.resolve import (
    StepBuildError,
    build_feature,
    builtin_declaration_catalog,
    builtin_editor_catalog,
    feature_class_for_slug,
    fill_builtin_registries,
    registry_snapshot,
)
from mosaic.core.pipeline.index import feature_index_path, feature_run_root
from mosaic.core.pipeline.types import Feature
from mosaic.entry_points import InstalledOrigin
from tests.helpers import (
    REPO_ROOT,
    MINIMAL_NAME,
    MINIMAL_SOURCE,
    AcmeEntryPoint,
    FailingEntryPoint,
    add_track_sequences,
    installed_features,
    make_dataset,
    model_reference,
    plugin_module,
    run_child,
    run_with_distribution,
)

SLUG = "acme__tail-beat"

HEADER = """
from mosaic.behavior.feature_library import register_feature
from mosaic.core.params import Params
from mosaic.core.pipeline.types import Inputs, TrackInput
"""

_ATTRIBUTES = {
    "version": '"1.0"',
    "parallelizable": "False",
    "scope_dependent": "False",
    "accepts_overlap": "False",
    "emits": '"individual"',
    "consumed_roots": "()",
}

_METHODS = {
    "load_state": """
    def load_state(self, run_root, artifact_paths, dependency_lookups):
        return True
""",
    "fit": """
    def fit(self, inputs):
        pass
""",
    "save_state": """
    def save_state(self, run_root):
        pass
""",
    "apply": """
    def apply(self, df):
        keys = [c for c in ("frame", "time", "id", "group", "sequence") if c in df]
        return df[keys].assign(beat=df["X"])
""",
}


def _class_source(
    class_name: str = "TailBeat",
    slug: object = SLUG,
    *,
    attributes: dict[str, str] | None = None,
    omit: tuple[str, ...] = (),
    extra: str = "",
    decorate: bool = False,
) -> str:
    """The source of a feature class, decorated for registration when asked."""
    values = {"name": repr(slug), **_ATTRIBUTES, **(attributes or {})}
    declared = "".join(
        f"    {name} = {value}\n" for name, value in values.items() if name not in omit
    )
    methods = "".join(body for name, body in _METHODS.items() if name not in omit)
    decorator = "@register_feature\n" if decorate else ""
    return f"""
{decorator}class {class_name}:
{declared}{extra}
    class Inputs(Inputs[TrackInput]):
        pass

    class Params(Params):
        pass

    def __init__(self, inputs, params=None):
        self.inputs = inputs
        self.params = self.Params.from_overrides(params)
{methods}"""


ACME_SOURCE = HEADER + _class_source()


def _entry_point(
    name: str,
    module: str,
    attribute: str = "TailBeat",
    kind: type[EntryPoint] = AcmeEntryPoint,
) -> EntryPoint:
    return kind(name=name, value=f"{module}:{attribute}", group=FEATURE_GROUP)


def _listed() -> set[str]:
    """The names the built-in editor catalog lists."""
    return {entry.name for entry in builtin_editor_catalog().entries}


def _imported(module: str, attribute: str = "TailBeat") -> type:
    cls = getattr(sys.modules[module], attribute)
    assert isinstance(cls, type)
    return cls


@pytest.fixture
def restored_features() -> Iterator[None]:
    """``FEATURES`` holds after the test exactly what it held before it."""
    ensure_features_registered()
    saved = dict(FEATURES)
    try:
        yield
    finally:
        FEATURES.clear()
        FEATURES.update(saved)
        builtin_declaration_catalog.cache_clear()
        builtin_editor_catalog.cache_clear()


# --- A feature that an installed package declares -----------------------------


def test_an_installed_feature_is_registered_beside_the_built_ins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builtins = builtin_features()
    assert SLUG not in _listed()
    module = plugin_module(tmp_path, monkeypatch, ACME_SOURCE)

    with installed_features(monkeypatch, _entry_point(SLUG, module)):
        cls = feature_class_for_slug(SLUG)

        assert cls is _imported(module)
        assert FEATURES[SLUG] is cls
        assert SLUG in builtin_declaration_catalog().names()
        assert SLUG in _listed()
        assert SLUG in registry_snapshot()["FEATURES"]
        assert feature_origin(SLUG) == InstalledOrigin(
            group=FEATURE_GROUP,
            name=SLUG,
            distribution="acme-tracks",
            version="1.2.0",
            value=f"{module}:TailBeat",
        )
        assert feature_origin("speed-angvel") is None
        assert builtin_features() == builtins
        assert refused_features() == {}
    assert SLUG not in FEATURES


def test_filling_the_registries_loads_the_installed_features(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A definition is checked against a snapshot taken after this fill."""
    module = plugin_module(tmp_path, monkeypatch, ACME_SOURCE)

    with installed_features(monkeypatch, _entry_point(SLUG, module)):
        fill_builtin_registries()

        assert SLUG in registry_snapshot()["FEATURES"]


def test_a_class_named_like_a_built_in_class_keeps_the_built_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = plugin_module(tmp_path, monkeypatch, HEADER + _class_source("SpeedAngvel"))

    with installed_features(monkeypatch, _entry_point(SLUG, module, "SpeedAngvel")):
        assert feature_class_for_slug(SLUG) is _imported(module, "SpeedAngvel")
        assert feature_class_for_slug("speed-angvel") is SpeedAngvel


def test_a_module_that_decorates_its_feature_is_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = plugin_module(tmp_path, monkeypatch, HEADER + _class_source(decorate=True))

    with installed_features(monkeypatch, _entry_point(SLUG, module)):
        assert feature_class_for_slug(SLUG) is _imported(module)
        assert feature_origin(SLUG) is not None
        assert refused_features() == {}


# --- A model of an installed feature -------------------------------------------

FITTER_SOURCE = """
import joblib

from mosaic.behavior.feature_library import register_feature
from mosaic.core.params import Params
from mosaic.core.pipeline.types import Inputs, JoblibArtifact, JoblibLoadSpec, TrackInput


class MeanX(JoblibArtifact[dict]):
    feature: str = "acme__tail-beat"
    pattern: str = "model.joblib"
    load: JoblibLoadSpec = JoblibLoadSpec()


@register_feature
class TailBeat:
    name = "acme__tail-beat"
    version = "1.0"
    parallelizable = False
    scope_dependent = True
    accepts_overlap = False
    emits = "individual"
    consumed_roots = ()

    class Inputs(Inputs[TrackInput]):
        pass

    class Params(Params):
        scale: float = 1.0
        model: MeanX | None = None

    def __init__(self, inputs, params=None):
        self.inputs = inputs
        self.params = self.Params.from_overrides(params)
        self.fits = self.scope_dependent = self.params.model is None
        self.mean = None

    def load_state(self, run_root, artifact_paths, dependency_lookups):
        path = artifact_paths.get("model", run_root / "model.joblib")
        if not path.exists():
            return False
        self.mean = joblib.load(path)["mean"]
        return True

    def fit(self, inputs):
        values = [float(df["X"].mean()) for _, df in inputs()]
        self.mean = self.params.scale * sum(values) / len(values)

    def save_state(self, run_root):
        if self.fits:
            joblib.dump({"mean": self.mean}, run_root / "model.joblib")

    def apply(self, df):
        keys = [c for c in ("frame", "time", "id", "group", "sequence") if c in df]
        return df[keys].assign(beat=df["X"] - self.mean)
"""


def test_an_installed_features_unpinned_model_is_refused_over_two_fits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    add_track_sequences(ds, ("g", "s1"), n_rows=12)
    module = plugin_module(tmp_path, monkeypatch, FITTER_SOURCE)

    with installed_features(monkeypatch, _entry_point(SLUG, module)):
        first = ds.run_feature(build_feature(SLUG, None, None))
        unpinned = {"model": {"feature": first.feature}}
        applied = ds.run_feature(build_feature(SLUG, None, unpinned))
        second = ds.run_feature(build_feature(SLUG, None, {"scale": 2.0}))
        runs = feature_run_root(ds, first.feature, str(first.run_id)).parent
        before = sorted(runs.iterdir())

        with pytest.raises(DefinitionModelMissing) as refused:
            _ = ds.run_feature(build_feature(SLUG, None, unpinned))

        pinned = {"model": model_reference(first)}
        again = ds.run_feature(build_feature(SLUG, None, pinned))

    assert refused.value.reason == "unpinned"
    assert refused.value.candidates == tuple(
        sorted([str(first.run_id), str(second.run_id)])
    )
    assert sorted(runs.iterdir()) == before
    assert again.run_id == applied.run_id


# --- Refusals -----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Refusal:
    """A plugin module, the entry points that name it, and what is refused."""

    source: str
    message: str
    name: str = SLUG
    attribute: str = "TailBeat"
    copies: int = 1
    kind: type[EntryPoint] = AcmeEntryPoint


def _named(name: str, message: str = r"namespace") -> Refusal:
    return Refusal(HEADER + _class_source(slug=name), message, name=name)


def _declaring(message: str, **attributes: str) -> Refusal:
    return Refusal(HEADER + _class_source(attributes=attributes), message)


REFUSALS = {
    "two-entry-points-of-a-name": Refusal(
        ACME_SOURCE, r"declared twice.*Neither is registered", copies=2
    ),
    "no-namespace": _named("tail-beat"),
    "underscore-in-a-part": _named("acme__tail_beat"),
    "uppercase": _named("Acme__tail-beat"),
    "two-separators": _named("acme__tail__beat"),
    "trailing-hyphen": _named("acme__tail-"),
    "from-as-the-name": _named("acme__from", r"'from'"),
    "from-as-the-namespace": _named("from__tail", r"'from'"),
    "load-error": Refusal(
        ACME_SOURCE, r"could not be loaded: ImportError", kind=FailingEntryPoint
    ),
    "not-a-class": Refusal(HEADER + "TailBeat = 'text'\n", r"is a str"),
    "another-name": Refusal(
        HEADER + _class_source(slug="acme__other"),
        r"whose name is 'acme__other', not 'acme__tail-beat'",
    ),
    "no-apply": Refusal(
        HEADER + _class_source(omit=("apply",)), r"has no method 'apply'"
    ),
    "no-emits": Refusal(
        HEADER + _class_source(omit=("emits",)), r"declares no 'emits'"
    ),
    "unknown-emits": _declaring(r"emits", emits='"herd"'),
    "flag-that-is-no-bool": _declaring(r"parallelizable", parallelizable='"no"'),
    "no-inputs": Refusal(
        HEADER + "class TailBeat:\n    name = 'acme__tail-beat'\n", r"declares no"
    ),
    "no-consumed-roots": Refusal(
        HEADER + _class_source(omit=("consumed_roots",)),
        r"declares no 'consumed_roots'",
    ),
    "malformed-requires": _declaring(r"requires must be", requires='"X"'),
    "malformed-provides": _declaring(r"provides must be", provides="3"),
    "version-outside-the-pattern": _declaring(r"version 'v1'", version='"v1"'),
    "a-built-ins-slug-decorated": Refusal(
        HEADER + _class_source(slug="speed-angvel", decorate=True),
        r"could not be loaded: ValueError.*speed-angvel",
    ),
}


@pytest.mark.parametrize("case", REFUSALS.values(), ids=REFUSALS.keys())
def test_a_refused_feature_is_recorded_and_the_built_ins_stay(
    case: Refusal, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builtins = builtin_features()
    module = plugin_module(tmp_path, monkeypatch, case.source)
    found = _entry_point(case.name, module, case.attribute, case.kind)

    with installed_features(monkeypatch, *[found] * case.copies):
        recorded = refused_features()[case.name]

        assert re.search(case.message, recorded), recorded
        assert feature_class_for_slug(case.name) is None
        assert feature_origin(case.name) is None
        assert builtin_features() == builtins
        assert builtin_declaration_catalog().get("speed-angvel") is not None
        assert "speed-angvel" in _listed()


@pytest.mark.parametrize("cls", builtin_features().values(), ids=lambda c: c.name)
def test_every_built_in_passes_the_check_of_an_installed_class(cls: type) -> None:
    assert feature_class_problem(cls) is None


def test_a_refused_class_that_was_imported_before_the_load_is_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = HEADER + _class_source(attributes={"provides": "3"}, decorate=True)
    module = plugin_module(tmp_path, monkeypatch, source)

    with installed_features(monkeypatch, _entry_point(SLUG, module)):
        _ = importlib.import_module(module)

        assert re.search("provides must be", refused_features()[SLUG])
        assert SLUG not in FEATURES
        assert "speed-angvel" in _listed()


@pytest.mark.parametrize(
    ("name", "copies"),
    [("acme__bad_name", 1), (SLUG, 2)],
    ids=["bad-name", "declared-twice"],
)
def test_a_refused_re_export_that_was_imported_before_the_load_is_removed(
    name: str, copies: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The entry point names the package, and the class lives in a submodule."""
    package = tmp_path / plugin_module(tmp_path, monkeypatch, "")
    package.with_suffix(".py").unlink()
    package.mkdir()
    _ = (package / "__init__.py").write_text("from .impl import TailBeat\n")
    _ = (package / "impl.py").write_text(
        HEADER + _class_source(slug=name, decorate=True)
    )
    found = _entry_point(name, package.name)

    with installed_features(monkeypatch, *[found] * copies):
        _ = importlib.import_module(package.name)

        assert name in refused_features()
        assert name not in FEATURES
        assert name not in _listed()


# --- A class that another group's import registers ----------------------------

_CONVERTER = """
from mosaic.core.track_converter import TrackConverter, register_track_converter

@register_track_converter
class {class_name}(TrackConverter):
    src_format = {src_format!r}
    version = "1.0"
    output_schema = "mosaic_v1"
    carries_tracklets = True

    def convert(self, path, params, hints):
        raise NotImplementedError
"""

_SHARED_ENTRY_POINTS = f"""[mosaic.track_converters]
x__mix = x_mix:MixConverter
x__later = x_later:LaterConverter

[mosaic.sequence_heads]
xhead = x_head:HEAD
xwrong = x_wrong:HEAD

[{FEATURE_GROUP}]
x__mix = x_mix:Mix
x__good = x_mix:Good
x__bad_name = x_head:BadName
x__kept = x_wrong:Kept
"""

_HEAD = """
from mosaic.behavior.feature_library.sequence_heads import HeadConfig, HeadSpec

def build(config, n_features, n_classes):
    raise NotImplementedError

HEAD = HeadSpec(name={name!r}, config=HeadConfig, build=build, description="a head")
"""

_SHARED_MODULES = {
    # A converter beside a malformed feature, a sound one and one that no entry
    # point names.
    "x_mix": HEADER
    + _CONVERTER.format(class_name="MixConverter", src_format="x__mix")
    + _class_source("Mix", "x__mix", attributes={"provides": "3"}, decorate=True)
    + _class_source("Good", "x__good", decorate=True)
    + _class_source("Undeclared", "x__undeclared", decorate=True),
    # A module that only the converter group imports.
    "x_later": HEADER
    + _CONVERTER.format(class_name="LaterConverter", src_format="x__later")
    + _class_source("Later", "x__later", decorate=True),
    # A head beside features that the load of their group never imports: one
    # refused for its name, and two that no entry point names.
    "x_head": HEADER
    + _HEAD.format(name="xhead")
    + _class_source("BadName", "x__bad_name", decorate=True)
    + _class_source("InHead", "x__in-head", decorate=True)
    + _class_source(
        "BrokenInHead", "x__broken", attributes={"provides": "3"}, decorate=True
    ),
    # A head that is refused for its name, beside a declared feature.
    "x_wrong": HEADER
    + _HEAD.format(name="other")
    + _class_source("Kept", "x__kept", decorate=True)
    + _class_source("InWrong", "x__in-wrong", decorate=True),
}

_LOAD_IN_ORDER = """
import json
import sys

from mosaic.behavior.feature_library.registry import FEATURES, refused_features
from mosaic.behavior.feature_library.sequence_heads import get_head
from mosaic.core.pipeline.graph.resolve import builtin_editor_catalog
from mosaic.core.track_converter import refused_track_converters

def heads():
    get_head("xhead")
    try:
        get_head("xwrong")
    except ValueError:
        pass

steps = {
    "converters": refused_track_converters,
    "features": refused_features,
    "heads": heads,
}
for step in sys.argv[1:]:
    steps[step]()
    builtin_editor_catalog()
listed = {entry.name for entry in builtin_editor_catalog().entries}
print(json.dumps({
    "converters": sorted(refused_track_converters()),
    "refused": sorted(refused_features()),
    "registered": sorted(name for name in FEATURES if name.startswith("x__")),
    "listed": sorted(name for name in listed if name.startswith("x__")),
    "built_in": "speed-angvel" in listed,
}))
"""


@pytest.mark.parametrize(
    "order",
    [
        # Each step is followed by a catalog, which loads the features and every
        # installed head.
        ("converters", "features", "heads"),
        ("features", "converters", "heads"),
        ("heads", "converters", "features"),
        ("heads", "features", "converters"),
    ],
    ids="-".join,
)
def test_a_class_that_another_group_s_module_registers_follows_the_entry_points(
    order: tuple[str, ...], tmp_path: Path
) -> None:
    proc = run_with_distribution(
        tmp_path,
        _SHARED_ENTRY_POINTS,
        _SHARED_MODULES,
        [sys.executable, "-c", _LOAD_IN_ORDER, *order],
    )

    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == {
        "converters": [],
        "refused": [
            "x__bad_name",
            "x__broken",
            "x__in-head",
            "x__in-wrong",
            "x__later",
            "x__mix",
            "x__undeclared",
        ],
        "registered": ["x__good", "x__kept"],
        "listed": ["x__good", "x__kept"],
        "built_in": True,
    }


_CHECKED_ENTRY_POINTS = f"""[mosaic.sequence_heads]
xhead = x_head:HEAD

[{FEATURE_GROUP}]
x__lazy = x_lazy_feature:Lazy
x__sub = x_sub:Sub
"""

_REFUSED_SUB_ENTRY_POINT = "x__a-sub = x_sub:RefusedSub\n"

_CHECKED_MODULES = {
    # The check of a sequence classifier reads the reach of every installed head,
    # which imports the head's module while the features are still loading. The
    # first classifier by name makes that import: RefusedSub, which is refused for
    # its version after its check, when it is declared, and Sub otherwise.
    "x_sub": """
from mosaic.behavior.feature_library.sequence_classifier import SequenceClassifier

class Sub(SequenceClassifier):
    name = "x__sub"

class RefusedSub(SequenceClassifier):
    name = "x__a-sub"
    version = "abc"
""",
    # Features that no entry point names, one of them malformed and one misnamed,
    # and one that takes the name of a declared classifier.
    "x_head": HEADER
    + _HEAD.format(name="xhead")
    + _class_source("InHead", "x__in-head", decorate=True)
    + _class_source(
        "BrokenInHead", "x__broken", attributes={"provides": "3"}, decorate=True
    )
    + _class_source("BadName", "x__bad_name", decorate=True)
    + _class_source("Squatter", "x__sub", decorate=True),
    # A feature whose check imports a module that no entry point names.
    "x_lazy_feature": HEADER
    + _class_source("Lazy", "x__lazy")
    + """
def _reach(params):
    import x_lazy
    return 0

Lazy.temporal_reach = staticmethod(_reach)
""",
    "x_lazy": HEADER
    + _class_source(
        "LazilyImported", "x__lazily", attributes={"provides": "3"}, decorate=True
    ),
}


@pytest.mark.parametrize("refused_first", [False, True], ids=["accepted", "refused"])
@pytest.mark.parametrize(
    "order", [(), ("features",), ("heads",)], ids=["catalog", "features", "heads"]
)
def test_a_class_registered_while_a_feature_is_checked_follows_the_entry_points(
    order: tuple[str, ...], refused_first: bool, tmp_path: Path
) -> None:
    entry_points_txt = _CHECKED_ENTRY_POINTS
    if refused_first:
        entry_points_txt += _REFUSED_SUB_ENTRY_POINT

    proc = run_with_distribution(
        tmp_path,
        entry_points_txt,
        _CHECKED_MODULES,
        [sys.executable, "-c", _LOAD_IN_ORDER, *order],
    )

    assert proc.returncode == 0, proc.stderr
    refused = ["x__bad_name", "x__broken", "x__in-head", "x__lazily"]
    if refused_first:
        refused = ["x__a-sub", *refused]
    assert json.loads(proc.stdout) == {
        "converters": [],
        "refused": refused,
        "registered": ["x__lazy", "x__sub"],
        "listed": ["x__lazy", "x__sub"],
        "built_in": True,
    }


_READS_FEATURES = """
from mosaic.core.pipeline.graph.resolve import feature_class_for_slug

feature_class_for_slug("speed-angvel")
"""

_PLAIN_FEATURES = {
    "x_features": HEADER
    + _class_source("One", "x__one")
    + _class_source("Two", "x__two"),
}

_PLAIN_ENTRY_POINTS = f"""[{FEATURE_GROUP}]
x__one = x_features:One
x__two = x_features:Two
"""

_SCHEMA = """
import dataclasses

from mosaic.core.schema import TRACK_SCHEMAS

SCHEMA = dataclasses.replace(TRACK_SCHEMAS["mosaic_v1"], name={name!r})
"""


def _converter(class_name: str, src_format: str) -> str:
    """The source of a converter that leaves registration to its entry point."""
    source = _CONVERTER.format(class_name=class_name, src_format=src_format)
    return source.replace("@register_track_converter\n", "")


@dataclass(frozen=True, slots=True)
class Reader:
    """Another group's entry point, whose module runs a load while it is imported."""

    entry_points: str
    modules: dict[str, str]
    step: str = "fill"
    converters: tuple[str, ...] = ()


READERS = {
    "converter": Reader(
        "[mosaic.track_converters]\nx__c1 = x_reader:First\n",
        {"x_reader": _READS_FEATURES + _converter("First", "x__c1")},
        converters=("x__c1",),
    ),
    "schema": Reader(
        "[mosaic.track_schemas]\nx__s1 = x_reader:SCHEMA\n",
        {"x_reader": _READS_FEATURES + _SCHEMA.format(name="x__s1")},
    ),
    "refused-schema": Reader(
        "[mosaic.track_schemas]\nx__s1 = x_reader:SCHEMA\n",
        {"x_reader": _READS_FEATURES + _SCHEMA.format(name="x__other")},
    ),
    "head": Reader(
        "[mosaic.sequence_heads]\nxhead = x_reader:HEAD\n",
        {"x_reader": _READS_FEATURES + _HEAD.format(name="xhead")},
        step="heads",
    ),
}

_LOAD_FROM_A_READER = """
import json
import sys

from mosaic.behavior.feature_library.registry import FEATURES, refused_features
from mosaic.behavior.feature_library.sequence_heads import get_head
from mosaic.core.pipeline.graph.resolve import fill_builtin_registries
from mosaic.core.track_converter import TRACK_CONVERTERS, refused_track_converters

{"fill": fill_builtin_registries, "heads": lambda: get_head("xhead")}[sys.argv[1]]()
refused_track_converters()
print(json.dumps({
    "converters": sorted(name for name in TRACK_CONVERTERS if name.startswith("x__")),
    "refused": refused_features(),
    "registered": sorted(name for name in FEATURES if name.startswith("x__")),
}))
"""


@pytest.mark.parametrize("reader", READERS.values(), ids=READERS.keys())
def test_a_load_run_by_another_group_s_import_registers_what_it_accepts(
    reader: Reader, tmp_path: Path
) -> None:
    proc = run_with_distribution(
        tmp_path,
        f"{_PLAIN_ENTRY_POINTS}\n{reader.entry_points}",
        {**_PLAIN_FEATURES, **reader.modules},
        [sys.executable, "-c", _LOAD_FROM_A_READER, reader.step],
    )

    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == {
        "converters": list(reader.converters),
        "refused": {},
        "registered": ["x__one", "x__two"],
    }


_UNDECLARED = _class_source(
    "Undeclared", "x__undeclared", decorate=True
) + _class_source("BadName", "x__bad_name", decorate=True)

_UNDECLARED_IN_A_REFUSED_IMPORT = {
    "the-import-raises": HEADER
    + _class_source()
    + _UNDECLARED
    + "\nraise ImportError('broken')\n",
    "the-class-is-refused": HEADER
    + _class_source(attributes={"version": '"v1"'})
    + _UNDECLARED,
    "the-check-imports-them": HEADER
    + _class_source(attributes={"version": '"v1"'})
    + """
def _reach(params):
    import x_lazy
    return 0

TailBeat.temporal_reach = staticmethod(_reach)
""",
}


@pytest.mark.parametrize(
    "source",
    _UNDECLARED_IN_A_REFUSED_IMPORT.values(),
    ids=_UNDECLARED_IN_A_REFUSED_IMPORT.keys(),
)
def test_an_undeclared_class_of_a_refused_entry_point_says_why(
    source: str, tmp_path: Path
) -> None:
    proc = run_with_distribution(
        tmp_path,
        f"[{FEATURE_GROUP}]\n{SLUG} = x_features:TailBeat\n",
        {"x_features": source, "x_lazy": HEADER + _UNDECLARED},
        [sys.executable, "-c", _LOAD_IN_ORDER, "features"],
    )

    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == {
        "converters": [],
        "refused": [SLUG, "x__bad_name", "x__undeclared"],
        "registered": [],
        "listed": [],
        "built_in": True,
    }


# --- Registration in Python ---------------------------------------------------


def _feature(name: str, class_name: str = "Held", module: str = "") -> type[Feature]:
    """A class that holds what registration reads."""
    namespace: dict[str, object] = {"name": name}
    if module:
        namespace["__module__"] = module
    return cast("type[Feature]", cast(object, type(class_name, (), namespace)))


@pytest.mark.parametrize(
    "cls",
    [
        pytest.param(_feature("speed-angvel", "Mine"), id="a-built-ins-slug"),
        pytest.param(_feature("mine", "SpeedAngvel"), id="a-built-ins-class-name"),
    ],
)
def test_register_feature_refuses_what_another_class_holds(
    cls: type[Feature], restored_features: None
) -> None:
    before = dict(FEATURES)

    with pytest.raises(ValueError, match="speed_angvel.SpeedAngvel"):
        _ = register_feature(cls)

    assert FEATURES == before


def test_register_feature_replaces_a_class_of_the_same_qualified_name(
    restored_features: None,
) -> None:
    """A notebook cell that is run again defines a new class of the same name."""
    first = register_feature(_feature("acme__rerun", module="__main__"))
    second = register_feature(_feature("acme__rerun", module="__main__"))
    renamed = register_feature(_feature("acme__renamed", module="__main__"))

    assert first is not second
    assert feature_class_for_slug("acme__rerun") is second
    assert feature_class_for_slug("acme__renamed") is renamed


def test_a_rerun_that_namespaces_its_slug_leaves_one_class(
    restored_features: None,
) -> None:
    _ = register_feature(_feature("mine", module="__main__"))
    second = register_feature(_feature("acme__mine", module="__main__"))

    assert FEATURES["acme__mine"] is second


def test_namespaced_classes_of_one_class_name_stand_side_by_side(
    restored_features: None,
) -> None:
    first = register_feature(_feature("acme__one", module="acme"))
    second = register_feature(_feature("lab__two", module="lab"))

    assert feature_class_for_slug("acme__one") is first
    assert feature_class_for_slug("lab__two") is second


def test_a_later_registration_reaches_both_catalogs(restored_features: None) -> None:
    assert SLUG not in _listed()
    namespace: dict[str, object] = {"__name__": "__main__"}
    exec(textwrap.dedent(HEADER + _class_source()), namespace)  # noqa: S102
    cls = cast("type[Feature]", namespace["TailBeat"])

    _ = register_feature(cls)

    assert SLUG in builtin_declaration_catalog().names()
    assert SLUG in _listed()


# --- A name that nothing registers --------------------------------------------


def test_an_unknown_feature_names_the_group(
    capsys: pytest.CaptureFixture[str],
) -> None:
    group = re.escape(FEATURE_GROUP)
    with pytest.raises(StepBuildError, match=group):
        _ = build_feature("acme__absent", None, None)
    with pytest.raises(KeyError, match=group):
        _ = lane_for_step("acme__absent")
    with pytest.raises(typer.Exit):
        _ = cli_feature_class("acme__absent")
    assert FEATURE_GROUP in capsys.readouterr().err


def test_an_unknown_feature_names_its_load_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = plugin_module(tmp_path, monkeypatch, ACME_SOURCE)
    found = _entry_point(SLUG, module, kind=FailingEntryPoint)

    with installed_features(monkeypatch, found):
        with pytest.raises(StepBuildError, match="the module is broken") as caught:
            _ = build_feature(SLUG, None, None)

    assert FEATURE_GROUP in str(caught.value)


# --- The feature index ---------------------------------------------------------


def _distributions(ds: Dataset, storage: str) -> list[str]:
    rows = pd.read_csv(
        feature_index_path(ds, storage), dtype=str, keep_default_na=False
    )
    return rows["feature_distribution"].tolist()


def test_the_feature_index_records_the_package_of_each_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    add_track_sequences(ds, ("g", "s1"), n_rows=12)
    module = plugin_module(tmp_path, monkeypatch, ACME_SOURCE)
    storage = f"{SLUG}__from__tracks"

    with installed_features(monkeypatch, _entry_point(SLUG, module)):
        first = ds.run_feature(build_feature(SLUG, None, None))
        add_track_sequences(ds, ("g", "s2"), n_rows=12)
        again = ds.run_feature(build_feature(SLUG, None, None))
    _ = ds.run_feature(build_feature("speed-angvel", None, None))

    assert again.run_id == first.run_id
    assert _distributions(ds, storage) == ["acme-tracks 1.2.0"] * 2
    assert _distributions(ds, "speed-angvel__from__tracks") == ["", ""]


def test_a_served_entry_keeps_the_package_that_its_row_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A row written without the column reads blank, and a cache hit leaves it so."""
    ds = make_dataset(tmp_path / "ds")
    add_track_sequences(ds, ("g", "s1"), n_rows=12)
    module = plugin_module(tmp_path, monkeypatch, ACME_SOURCE)
    storage = f"{SLUG}__from__tracks"

    with installed_features(monkeypatch, _entry_point(SLUG, module)):
        _ = ds.run_feature(build_feature(SLUG, None, None))
        path = feature_index_path(ds, storage)
        older = pd.read_csv(path, dtype=str, keep_default_na=False)
        older.drop(columns=["feature_distribution"]).to_csv(path, index=False)
        _ = ds.run_feature(build_feature(SLUG, None, None))

    assert _distributions(ds, storage) == [""]


# --- A fresh process ----------------------------------------------------------

ENTRY_POINTS = f"[{FEATURE_GROUP}]\nx__tail-beat = x_features:TailBeat\n"
INSTALLED_SLUG = "x__tail-beat"
MODULES = {"x_features": HEADER + _class_source(slug=INSTALLED_SLUG)}


def _cli(tmp_path: Path, *argv: str) -> str:
    """Run ``mosaic *argv`` where the distribution is installed; return stdout."""
    script = "from mosaic.cli import app; app()"
    proc = run_with_distribution(
        tmp_path, ENTRY_POINTS, MODULES, [sys.executable, "-c", script, *argv]
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def test_the_command_line_runs_and_lists_an_installed_feature(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    add_track_sequences(ds, ("g", "s1"), n_rows=12)
    manifest = str(ds.manifest_path)

    ran = json.loads(
        _cli(tmp_path, "run", "-m", manifest, "--feature", INSTALLED_SLUG, "--json")
    )
    listed = json.loads(_cli(tmp_path, "features", "list", "--json"))

    assert ran["status"] == "finished"
    stored = ds.get_root("features") / f"{INSTALLED_SLUG}__from__tracks"
    assert stored.is_dir()
    assert _distributions(ds, f"{INSTALLED_SLUG}__from__tracks") == ["x 1.0"]
    assert INSTALLED_SLUG in {row["name"] for row in listed}


def test_a_definition_is_accepted_beside_an_installed_feature(tmp_path: Path) -> None:
    """A definition that imports the feature library adds nothing to the registry."""
    ds = make_dataset(tmp_path / "ds")
    source = tmp_path / "definition.py"
    library = "from mosaic.behavior.feature_library import SpeedAngvel\n"
    _ = source.write_text(f"{MINIMAL_SOURCE}\n{library}", encoding="utf-8")

    _ = _cli(
        tmp_path,
        "features",
        "define",
        MINIMAL_NAME,
        str(source),
        "--manifest",
        str(ds.manifest_path),
    )


def test_the_generated_reference_ignores_an_installed_feature(tmp_path: Path) -> None:
    """The check reports the same with the distribution installed as without it."""
    argv = [sys.executable, str(REPO_ROOT / "scripts" / "gen_docs_reference.py")]
    plain = run_child([*argv, "--check"])

    installed = run_with_distribution(
        tmp_path, ENTRY_POINTS, MODULES, [*argv, "--check"]
    )

    assert installed.returncode == plain.returncode, installed.stdout
    assert installed.stdout == plain.stdout
    assert installed.stderr == plain.stderr
