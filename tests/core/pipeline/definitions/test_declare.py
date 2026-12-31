"""Declaring a definition's class: the checks it must pass and the record it gives."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import textwrap
import types
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import date
from functools import partial
from pathlib import Path
from typing import Annotated, ClassVar, Final, Literal, Self

import pandas as pd
import pytest
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    computed_field,
    create_model,
    field_serializer,
    field_validator,
    model_validator,
)

from mosaic.behavior.feature_library.heading import HeadingFeature
from mosaic.behavior.feature_library.label_statistics import LabelStatistics
from mosaic.behavior.feature_library.registry import FEATURES
from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.behavior.feature_library.types import SamplingConfig
from mosaic.behavior.visualization_library.egocentric_crop import EgocentricCrop
from mosaic.core.json_value import JsonValue
from mosaic.core.narrowing import is_str_mapping
from mosaic.core.params import (
    HASH_EXCLUDE,
    Declared,
    DeclaredModel,
    NestedParams,
    own_declaration,
)
from mosaic.core.params import Params as ParamsBase
import mosaic.core.pipeline.definitions.declare as declare_module
import mosaic.core.pipeline.definitions.sidecar as sidecar_module
from mosaic.core.pipeline.column_contract import Provides
from mosaic.core.pipeline.definitions.declare import (
    declare_class,
    declare_source,
    guarded_registries,
)
from mosaic.core.pipeline.definitions.scope import declared_class, definition_scope
from mosaic.core.pipeline.definitions.sidecar import (
    Constraints,
    DefinitionSidecar,
    HelperRecord,
    ListType,
    LiteralType,
    ModelType,
    ParamRecord,
    ScalarType,
    ToolkitModelType,
    UnionType,
    read_sidecar,
    rebuild_inputs_model,
    rebuild_params_model,
    sidecar_json,
)
from mosaic.core.pipeline.definitions.store import (
    DefinitionCheck,
    DefinitionInvalid,
    DefinitionToolkitModelMissing,
    definition_digest,
)
from mosaic.core.pipeline.graph import Recipe, plan_pipeline, run_pipeline
from mosaic.core.pipeline.graph.compatibility import GpuWhen
from mosaic.core.pipeline.graph.resolve import build_feature, toolkit_model_for_ref
from mosaic.core.pipeline.index import feature_run_root
from mosaic.core.pipeline.loading import reads_multi_label
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.run_tables import declared_run_tables
from mosaic.core.pipeline.types import DependencyLookup
from mosaic.core.pipeline.types.data_config import PoseConfig
from mosaic.core.pipeline.types.inputs import InputRequire, Inputs as InputsBase
from mosaic.core.pipeline.types.artifacts import ArtifactSpec
from mosaic.core.pipeline.types.inputs import TrackInput
from mosaic.core.pipeline.types.labels import GroundTruthLabelsSource, LabelsSource
from mosaic.core.pipeline.types.results import (
    BodyLengthResult,
    BodyScaleResult,
    DefinitionModel,
    NNResult,
    Result,
    ResultColumn,
)
from mosaic.optional_dependency import OptionalModule
from mosaic.core.label_converter import LABEL_CONVERTERS
from mosaic.core.pipeline.graph.resolve import (
    builtin_declaration_catalog,
    feature_class_for_slug,
    fill_builtin_registries,
)
from mosaic.core.pipeline.ops import OPS
from mosaic.core.schema import (
    TRACK_SCHEMAS,
    builtin_track_schemas,
    register_track_schema,
)
from mosaic.core.track_converter import TRACK_CONVERTERS
from tests.helpers import (
    MINIMAL_NAME,
    CANARY_VARIABLE,
    IN_BOUT_NAME,
    IN_BOUT_SOURCE,
    MINIMAL_SOURCE,
    NOTED_HELPER_NAME,
    NOTED_HELPER_SOURCE,
    NOTED_NAME,
    NOTED_SOURCE,
    OP_REMOVAL,
    OP_REPLACEMENT,
    PAIRED_HELPERS,
    PAIRED_SOURCE,
    REPLACED_OP,
    REPO_ROOT,
    SHARED_DISTANCE_NAME,
    SHARED_DISTANCE_SOURCE,
    SHARED_HELPER_NAME,
    SHARED_HELPER_SOURCE,
    defined_dataset,
    label_field,
    redeclare_field,
    result_run_root,
    run_child,
)

NAME: Final = "demo"
DIGEST: Final = "b" * 64
DEFINED_ON: Final = date(2026, 11, 13)
POSE_REF: Final = f"{PoseConfig.__module__}:{PoseConfig.__qualname__}"

toolkit_model = partial(toolkit_model_for_ref, definition=NAME)


class _Absent:
    """Leaves an attribute off the class :func:`feature` builds."""


ABSENT: Final = _Absent()


class TracksInputs(InputsBase[TrackInput]):
    pass


class EmptyParams(ParamsBase):
    pass


class Methods:
    """A feature that computes nothing."""

    def __init__(self, inputs: BaseModel, params: dict[str, object] | None) -> None:
        params_model: object = getattr(type(self), "Params")
        assert isinstance(params_model, type) and issubclass(params_model, ParamsBase)
        self.inputs: BaseModel = inputs
        self.params: ParamsBase = params_model.from_overrides(params)

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        return False

    def fit(self, inputs: object) -> None:
        return None

    def save_state(self, run_root: Path) -> None:
        return None

    def apply(self, df: object) -> object:
        return df


FLAGS: Final[dict[str, object]] = {
    "name": NAME,
    "version": "1",
    "parallelizable": True,
    "scope_dependent": False,
    "accepts_overlap": False,
    "emits": "individual",
    "consumed_roots": (),
    "Inputs": TracksInputs,
    "Params": EmptyParams,
}


def feature(**attributes: object) -> type:
    """A class with the flags of :data:`FLAGS`, changed by *attributes*."""
    namespace = {
        key: value
        for key, value in {**FLAGS, **attributes}.items()
        if value is not ABSENT
    }
    namespace["__doc__"] = "A demo feature.\n\nIt computes nothing."
    return type("Demo", (Methods,), namespace)


def declare(*classes: type) -> DefinitionSidecar:
    module = types.ModuleType("mosaic_definitions.demo")
    for index, cls in enumerate(classes):
        setattr(module, f"Class{index}", cls)
    return declare_class(module, NAME, DIGEST, DEFINED_ON, toolkit_model)


def findings_of(*classes: type) -> list[tuple[DefinitionCheck, str | None]]:
    with pytest.raises(DefinitionInvalid) as caught:
        _ = declare(*classes)
    return [(finding.check, finding.field) for finding in caught.value.findings]


def record_of(sidecar: DefinitionSidecar, name: str) -> ParamRecord:
    return next(record for record in sidecar.params if record.name == name)


type Aggregation = Literal["mean", "max"]


class Window(DeclaredModel):
    """A model of the definition's own file."""

    size: Annotated[int, Field(ge=1), Declared("The window length.", unit="frames")] = 3


class AllowedParams(ParamsBase):
    pose: PoseConfig = Field(default_factory=PoseConfig)
    keypoints: list[int | str] = [0, "nose"]
    window: tuple[int, int] = (0, 10)
    labels: dict[str, str | list[str]] = {"a": "x", "b": ["y"]}
    nested: Window = Window()
    aggregations: list[Aggregation] = ["mean"]
    poses: list[PoseConfig] = [PoseConfig(), PoseConfig(pose_n=5)]


def test_a_minimal_class_records_its_flags_and_inputs() -> None:
    sidecar = declare(feature())

    assert (sidecar.name, sidecar.digest, sidecar.defined_on) == (
        NAME,
        DIGEST,
        DEFINED_ON,
    )
    assert (sidecar.class_name, sidecar.version, sidecar.summary) == (
        "Demo",
        "1",
        "A demo feature.",
    )
    assert sidecar.flags.emits == "individual"
    assert sidecar.flags.scope_dependent is False
    assert sidecar.inputs.items == ("tracks",)
    assert sidecar.inputs.require == "nonempty"
    assert sidecar.params == ()


def test_the_allowed_types_are_accepted_and_recorded() -> None:
    sidecar = declare(feature(Params=AllowedParams))

    assert [record.name for record in sidecar.params] == list(
        AllowedParams.model_fields
    )
    assert record_of(sidecar, "pose").default == {"$model": POSE_REF, "set": {}}
    assert record_of(sidecar, "poses").default == [
        {"$model": POSE_REF, "set": {}},
        {"$model": POSE_REF, "set": {"pose_n": 5}},
    ]
    assert record_of(sidecar, "nested").default == {"size": 3}


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({}, id="defaults"),
        pytest.param({"pose": {"pose_n": 3}}, id="pose"),
        pytest.param({"keypoints": [1, "tail"]}, id="keypoints"),
        pytest.param({"window": [2, 5]}, id="window"),
        pytest.param({"labels": {"c": ["z"]}}, id="labels"),
        pytest.param({"nested": {"size": 4}}, id="nested"),
        pytest.param({"aggregations": ["max"]}, id="aggregations"),
    ],
)
def test_a_steps_params_dump_alike_through_the_rebuilt_model(
    overrides: dict[str, object],
) -> None:
    rebuilt = rebuild_params_model(
        declare(feature(Params=AllowedParams)), toolkit_model
    )

    assert (
        rebuilt.from_overrides(overrides).identity_dump()
        == AllowedParams.from_overrides(overrides).identity_dump()
    )


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"pose": {"pose_n": "x"}}, id="pose"),
        pytest.param({"keypoints": [1.5]}, id="keypoints"),
        pytest.param({"window": [1]}, id="window"),
        pytest.param({"labels": {"a": 1}}, id="labels"),
        pytest.param({"nested": {"size": 0}}, id="nested"),
        pytest.param({"aggregations": ["sum"]}, id="aggregations"),
    ],
)
def test_a_steps_params_are_refused_alike_through_the_rebuilt_model(
    overrides: dict[str, object],
) -> None:
    rebuilt = rebuild_params_model(
        declare(feature(Params=AllowedParams)), toolkit_model
    )

    with pytest.raises(ValidationError):
        _ = AllowedParams.from_overrides(overrides)
    with pytest.raises(ValidationError):
        _ = rebuilt.from_overrides(overrides)


def test_a_type_alias_is_recorded_as_the_type_it_names() -> None:
    sidecar = declare(feature(Params=AllowedParams))

    assert record_of(sidecar, "aggregations").type == ListType(
        kind="list", item=LiteralType(kind="literal", values=("mean", "max"))
    )


def test_the_rebuilt_inputs_accept_what_the_class_accepts() -> None:
    sidecar = declare(feature())
    rebuilt = rebuild_inputs_model(sidecar)

    assert (
        rebuilt.model_validate(["tracks"]).model_dump()
        == TracksInputs.model_validate(["tracks"]).model_dump()
    )
    with pytest.raises(ValidationError):
        _ = rebuilt.model_validate([])


class NoDefaultParams(ParamsBase):
    window: int


class ValidatedParams(ParamsBase):
    window: int = 3

    @field_validator("window")
    @classmethod
    def _positive(cls, value: int) -> int:
        return abs(value)


class NNResultParams(ParamsBase):
    source: NNResult | None = None


class FieldInputs(InputsBase[TrackInput]):
    _window: int = 3


class ValidatedInputs(InputsBase[TrackInput]):
    @model_validator(mode="after")
    def _single(self) -> Self:
        return self


class MetadataParams(ParamsBase):
    rate: float = Field(default=1.0, allow_inf_nan=False)


class DescribedParams(ParamsBase):
    rate: float = Field(default=1.0, description="The rate.")


class AliasParams(ParamsBase):
    rate: float = Field(default=1.0, alias="speed")


class NestedAnnotatedParams(ParamsBase):
    values: list[Annotated[int, Field(ge=0)]] = []


class OptionalDeclaredParams(ParamsBase):
    names: Annotated[list[str], Declared("The names.")] | None = None


class StrippedParams(ParamsBase):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    label: str = ""


class SerializedParams(ParamsBase):
    label: str = ""

    @field_serializer("label")
    def _upper(self, value: str) -> str:
        return value.upper()


class ComputedParams(ParamsBase):
    window: int = 3

    @computed_field
    @property
    def doubled(self) -> int:
        return 2 * self.window


class PostInitParams(ParamsBase):
    window: int = 3

    def model_post_init(self, context: object, /) -> None:
        self.window = 4


class InitParams(ParamsBase):
    window: int = 3

    def __init__(self, **data: object) -> None:
        super().__init__(**data)


class AliasedInner(NestedParams):
    k: int = Field(default=1, alias="key")


class NestedAliasParams(ParamsBase):
    inner: AliasedInner = AliasedInner()


class IdentityInner(NestedParams):
    k: int = 1

    def identity_dump(self) -> dict[str, object]:
        return {}


class NestedIdentityParams(ParamsBase):
    inner: IdentityInner = IdentityInner()


class ConstructedPoseParams(ParamsBase):
    pose: PoseConfig = PoseConfig.model_construct(pose_n="x")


class MarkerParams(ParamsBase):
    table: dict[str, PoseConfig | dict[str, str]] = {"k": {"$model": "x"}}


class PlainMarkerParams(ParamsBase):
    table: dict[str, dict[str, str]] = {"k": {"$model": "x"}}


class ModelParams(ParamsBase):
    model: str | None = None


class NarrowingInit(Methods):
    """Narrows two flags when given a model."""

    name = NAME
    version = "1"
    parallelizable = True
    scope_dependent = True
    accepts_overlap = False
    emits = "individual"
    consumed_roots = ()
    fits = True
    Inputs = TracksInputs
    Params = ModelParams

    def __init__(self, inputs: BaseModel, params: dict[str, object] | None) -> None:
        super().__init__(inputs, params)
        model: object = getattr(self.params, "model")
        self.scope_dependent: bool = model is None
        self.fits: bool = model is None


class RaisingInit(Methods):
    """Cannot be built."""

    name = NAME
    version = "1"
    parallelizable = True
    scope_dependent = False
    accepts_overlap = False
    emits = "individual"
    consumed_roots = ()
    Inputs = TracksInputs
    Params = EmptyParams

    def __init__(self, inputs: BaseModel, params: dict[str, object] | None) -> None:
        raise RuntimeError("no")


def gpu_when_outside_json() -> GpuWhen:
    """A ``GpuWhen`` holding a value that is not JSON, which its type forbids."""
    gpu_when = GpuWhen(field="device", values=("cuda",))
    object.__setattr__(gpu_when, "values", (object(),))
    return gpu_when


def _reach(params: object) -> int:
    return 3


@pytest.mark.parametrize(
    ("classes", "expected"),
    [
        pytest.param(
            (feature(scope_dependent=ABSENT),),
            [("attribute", "scope_dependent")],
            id="missing scope_dependent",
        ),
        pytest.param(
            (feature(version=""),), [("attribute", "version")], id="empty version"
        ),
        pytest.param(
            (feature(emits="crowd"),), [("attribute", "emits")], id="unknown emits"
        ),
        pytest.param(
            (feature(__mosaic_definition__=True),),
            [("attribute", "__mosaic_definition__")],
            id="mosaic definition marker",
        ),
        pytest.param(
            (feature(gpu_when=gpu_when_outside_json()),),
            [("attribute", "gpu_when")],
            id="gpu_when outside JSON",
        ),
        pytest.param((), [("class", None)], id="no class"),
        pytest.param((feature(), feature()), [("class", None)], id="two classes"),
        pytest.param(
            (feature(temporal_reach=_reach),),
            [("temporal_reach", "temporal_reach")],
            id="callable temporal_reach",
        ),
        pytest.param(
            (feature(temporal_reach_by_option=_reach),),
            [("temporal_reach", "temporal_reach_by_option")],
            id="temporal_reach_by_option",
        ),
        pytest.param(
            (feature(Inputs=FieldInputs),), [("inputs", "_window")], id="inputs field"
        ),
        pytest.param(
            (feature(Inputs=ValidatedInputs),),
            [("inputs", None)],
            id="inputs validator",
        ),
        pytest.param(
            (feature(Params=BaseModel),), [("params_base", None)], id="params base"
        ),
        pytest.param(
            (feature(Params=NoDefaultParams),),
            [("params_default", "window")],
            id="no default",
        ),
        pytest.param(
            (feature(Params=ValidatedParams),),
            [("params_validator", "window")],
            id="field validator",
        ),
        pytest.param(
            (feature(Params=NNResultParams),),
            [("params_reference", "source")],
            id="NNResult field",
        ),
        pytest.param(
            (feature(Params=MetadataParams),),
            [("params_metadata", "rate")],
            id="Field metadata",
        ),
        pytest.param(
            (feature(Params=AliasParams),), [("params_alias", "rate")], id="alias"
        ),
        pytest.param(
            (feature(Params=NestedAnnotatedParams),),
            [("params_type", "values")],
            id="nested Annotated",
        ),
        pytest.param(
            (feature(Params=OptionalDeclaredParams),),
            [("params_type", "names")],
            id="Declared inside a union",
        ),
        pytest.param(
            (feature(Params=StrippedParams),),
            [("params_config", None)],
            id="model_config",
        ),
        pytest.param(
            (feature(Params=SerializedParams),),
            [("params_serializer", "label")],
            id="field_serializer",
        ),
        pytest.param(
            (feature(Params=ComputedParams),),
            [("params_serializer", "doubled")],
            id="computed_field",
        ),
        pytest.param(
            (feature(Params=PostInitParams),),
            [("params_post_init", None)],
            id="model_post_init",
        ),
        pytest.param(
            (feature(Params=InitParams),),
            [("params_post_init", None)],
            id="__init__ on Params",
        ),
        pytest.param(
            (feature(Params=NestedAliasParams),),
            [("params_alias", "inner.k")],
            id="nested alias",
        ),
        pytest.param(
            (feature(Params=NestedIdentityParams),),
            [("params_serializer", "inner")],
            id="nested identity_dump",
        ),
        pytest.param(
            (feature(Params=ConstructedPoseParams),),
            [("model_rebuild", "pose")],
            id="model_construct default",
        ),
        pytest.param(
            (feature(Params=MarkerParams),),
            [("model_marker", "table")],
            id="model marker",
        ),
        pytest.param(
            (NarrowingInit,),
            [("flag_in_init", "scope_dependent"), ("flag_in_init", "fits")],
            id="flag narrowed in __init__",
        ),
        pytest.param((RaisingInit,), [("construction", None)], id="construction"),
    ],
)
def test_each_check_refuses_with_its_finding(
    classes: tuple[type, ...], expected: list[tuple[DefinitionCheck, str | None]]
) -> None:
    assert findings_of(*classes) == expected


class LabelsAndStatesParams(ParamsBase):
    labels: str = "ground"
    states: list[str] | None = None


class StatesOnlyParams(ParamsBase):
    states: list[str] | None = None


def extends_label_statistics(params: type[ParamsBase]) -> type:
    """A definition that subclasses ``label-statistics`` and keeps its ``__init__``."""
    base = feature(
        Params=params,
        requires=(),
        provides=Provides(),
        apply=Methods.apply,
    )
    namespace = {
        key: value for key, value in vars(base).items() if not key.startswith("__")
    }
    namespace["__doc__"] = base.__doc__
    return type("Demo", (LabelStatistics,), namespace)


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        pytest.param(
            LabelsAndStatesParams,
            [("flag_in_init", "scope_dependent")],
            id="the fields the rule reads",
        ),
        pytest.param(
            StatesOnlyParams, [("construction", None)], id="without a labels field"
        ),
    ],
)
def test_a_subclass_of_label_statistics_is_refused(
    params: type[ParamsBase], expected: list[tuple[DefinitionCheck, str | None]]
) -> None:
    """Its ``__init__`` sets ``scope_dependent``, which planning reads off a class."""
    assert findings_of(extends_label_statistics(params)) == expected


def recorded_attributes(sidecar: DefinitionSidecar) -> Mapping[str, object]:
    dumped: object = json.loads(sidecar_json(sidecar))
    assert is_str_mapping(dumped)
    attributes = dumped["attributes"]
    assert is_str_mapping(attributes)
    return attributes


def test_a_class_declaring_no_run_tables_is_written_at_format_one() -> None:
    sidecar = declare(feature())

    assert sidecar.format_version == 1
    assert "run_tables" not in recorded_attributes(sidecar)
    assert json.loads(sidecar_json(sidecar))["format_version"] == 1


def test_an_empty_run_tables_is_written_at_format_one() -> None:
    sidecar = declare(feature(run_tables=()))

    assert sidecar.format_version == 1
    assert sidecar.attributes.run_tables == ()
    assert "run_tables" not in recorded_attributes(sidecar)


def read_back(sidecar: DefinitionSidecar, directory: Path) -> DefinitionSidecar:
    path = directory / NAME / f"{DEFINED_ON.isoformat()}_{DIGEST}.json"
    path.parent.mkdir(parents=True)
    _ = path.write_bytes(sidecar_json(sidecar))
    return read_sidecar(path)


def test_declared_run_tables_are_recorded_at_format_two(tmp_path: Path) -> None:
    sidecar = declare(feature(run_tables=("a.parquet", "b.parquet")))

    assert sidecar.format_version == 2
    assert sidecar.attributes.run_tables == ("a.parquet", "b.parquet")
    assert recorded_attributes(sidecar)["run_tables"] == ["a.parquet", "b.parquet"]
    read = read_back(sidecar, tmp_path)
    assert read.attributes.run_tables == ("a.parquet", "b.parquet")
    assert declared_run_tables(declared_class(read)) == ("a.parquet", "b.parquet")


def test_the_declared_class_of_a_format_one_sidecar_declares_no_run_tables(
    tmp_path: Path,
) -> None:
    read = read_back(declare(feature()), tmp_path)

    assert read.format_version == 1
    assert declared_run_tables(declared_class(read)) == ()


@pytest.mark.parametrize(
    ("attributes", "expected"),
    [
        pytest.param({"run_tables": ("a/b.parquet",)}, 1, id="separator"),
        pytest.param({"run_tables": ("a\\b.parquet",)}, 1, id="backslash"),
        pytest.param({"run_tables": ("a\0.parquet",)}, 1, id="NUL"),
        pytest.param({"run_tables": ("..",)}, 1, id="parent"),
        pytest.param({"run_tables": ("a.csv",)}, 1, id="suffix"),
        pytest.param({"run_tables": ("a.parquet", "a.parquet")}, 1, id="repeat"),
        pytest.param(
            {"run_tables": ("report.parquet",), "report_file": "report.parquet"},
            1,
            id="report_file",
        ),
        pytest.param({"run_tables": ("params.json",)}, 1, id="bookkeeping"),
        pytest.param({"run_tables": ("a.parquet", 3)}, 1, id="not text"),
        pytest.param({"run_tables": ("..", "a.csv")}, 2, id="each problem"),
        pytest.param({"run_tables": ["a.parquet"]}, 1, id="a list"),
        pytest.param({"run_tables": "a.parquet"}, 1, id="a string"),
    ],
)
def test_each_run_table_naming_rule_is_a_finding(
    attributes: dict[str, object], expected: int
) -> None:
    assert (
        findings_of(feature(**attributes)) == [("attribute", "run_tables")] * expected
    )


def test_a_prerequisite_naming_an_extra_mosaic_does_not_declare_is_refused() -> None:
    cls = feature(prerequisites=(OptionalModule("movement", "no-such-extra", "y"),))

    with pytest.raises(DefinitionInvalid) as caught:
        _ = declare(cls)

    (finding,) = caught.value.findings
    assert (finding.check, finding.field) == ("attribute", "prerequisites")
    assert "no-such-extra" in finding.message


def test_a_prerequisite_naming_a_declared_extra_is_recorded() -> None:
    cls = feature(prerequisites=(OptionalModule("movement", "movement", "y"),))

    assert [each.extra for each in declare(cls).prerequisites] == ["movement"]


def test_the_declared_extras_are_read_from_the_installed_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cls = feature(prerequisites=(OptionalModule("movement", "movement", "y"),))
    monkeypatch.setattr(sidecar_module, "installed_extras", lambda: frozenset({"x"}))

    assert findings_of(cls) == [("attribute", "prerequisites")]


def test_no_extra_is_judged_without_an_installed_distribution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cls = feature(prerequisites=(OptionalModule("movement", "no-such-extra", "y"),))
    monkeypatch.setattr(sidecar_module, "installed_extras", lambda: None)

    assert [each.extra for each in declare(cls).prerequisites] == ["no-such-extra"]


def test_a_model_marker_where_no_toolkit_model_fits_is_plain_data() -> None:
    sidecar = declare(feature(Params=PlainMarkerParams))
    rebuilt = rebuild_params_model(sidecar, toolkit_model)

    expected: JsonValue = {"k": {"$model": "x"}}
    assert record_of(sidecar, "table").default == expected
    assert rebuilt().model_dump() == {"table": expected}


def test_a_toolkit_model_is_imported_by_its_ref() -> None:
    assert toolkit_model_for_ref(POSE_REF, definition=NAME) is PoseConfig


@pytest.mark.parametrize(
    "ref",
    [
        pytest.param("mosaic_definitions.demo__x:Thing", id="a definition module"),
        pytest.param("os.path:Thing", id="outside mosaic"),
        pytest.param(
            "mosaic.core.pipeline.definitions.store:VersionStem",
            id="not a DeclaredModel",
        ),
        pytest.param("mosaic.core.pipeline.types.data_config", id="no class"),
    ],
)
def test_a_ref_outside_the_toolkit_models_is_invalid(ref: str) -> None:
    with pytest.raises(DefinitionInvalid) as caught:
        _ = toolkit_model_for_ref(ref, definition=NAME)

    assert caught.value.name == NAME


@pytest.mark.parametrize(
    "ref",
    [
        pytest.param(
            "mosaic.core.pipeline.types.data_config:RemovedConfig", id="removed class"
        ),
        pytest.param("mosaic.core.removed_module:PoseConfig", id="removed module"),
    ],
)
def test_a_ref_this_installation_lacks_is_missing(ref: str) -> None:
    with pytest.raises(DefinitionToolkitModelMissing) as caught:
        _ = toolkit_model_for_ref(ref, definition=NAME)

    assert (caught.value.name, caught.value.ref) == (NAME, ref)


def test_the_record_is_the_same_on_each_declaration() -> None:
    first = declare(feature(Params=AllowedParams))
    second = declare(feature(Params=AllowedParams))

    assert first == second


def test_a_field_description_is_refused_naming_declared() -> None:
    with pytest.raises(DefinitionInvalid) as caught:
        _ = declare(feature(Params=DescribedParams))

    (finding,) = caught.value.findings
    assert (finding.check, finding.field) == ("params_metadata", "rate")
    assert "Declared(...)" in finding.message


MODEL_REF = f"{DefinitionModel.__module__}:{DefinitionModel.__qualname__}"


class FittedModelParams(ParamsBase):
    model: DefinitionModel | None = None


class DeclaredModelParams(ParamsBase):
    model: Annotated[DefinitionModel | None, Declared("The fit to apply.")] = None


class FitNamedParams(ParamsBase):
    fit: DefinitionModel | None = None


class InnerModelParams(NestedParams):
    model: DefinitionModel | None = None


class NestedModelParams(ParamsBase):
    inner: InnerModelParams = InnerModelParams()


class ModelListParams(ParamsBase):
    model: list[DefinitionModel] | None = None


class BareModelParams(ParamsBase):
    model: DefinitionModel = DefinitionModel(feature="def.demo")


class RequiredModelParams(ParamsBase):
    model: DefinitionModel | None


class DefaultedModelParams(ParamsBase):
    model: DefinitionModel | None = DefinitionModel(feature="def.demo")


class FactoryModelParams(ParamsBase):
    model: DefinitionModel | None = Field(default_factory=lambda: None)


class ExcludedModelParams(ParamsBase):
    model: Annotated[DefinitionModel | None, HASH_EXCLUDE] = None


class ArtifactSpecParams(ParamsBase):
    source: ArtifactSpec | None = None


class LabelsParams(ParamsBase):
    labels: GroundTruthLabelsSource | None = None


class BareLabelsParams(ParamsBase):
    labels: LabelsSource | None = None


@pytest.mark.parametrize(
    "params",
    [
        pytest.param(FittedModelParams, id="bare"),
        pytest.param(DeclaredModelParams, id="Declared"),
    ],
)
def test_a_fitting_class_may_hold_a_definition_model_as_its_model(
    params: type[ParamsBase],
) -> None:
    sidecar = declare(feature(Params=params, fits=True))

    record = record_of(sidecar, "model")
    assert isinstance(record.type, UnionType)
    assert record.type.of == (
        ToolkitModelType(kind="toolkit_model", ref=MODEL_REF),
        ScalarType(kind="null"),
    )
    assert record.default is None


def _reference_findings(
    *classes: type,
) -> list[tuple[DefinitionCheck, str | None, str]]:
    with pytest.raises(DefinitionInvalid) as caught:
        _ = declare(*classes)
    return [
        (finding.check, finding.field, finding.message)
        for finding in caught.value.findings
    ]


@pytest.mark.parametrize(
    ("cls", "field", "conditions"),
    [
        pytest.param(
            feature(Params=FitNamedParams, fits=True),
            "fit",
            ("top-level field model",),
            id="named fit",
        ),
        pytest.param(
            feature(Params=NestedModelParams, fits=True),
            "inner.model",
            ("top-level field model",),
            id="nested in an own model",
        ),
        pytest.param(
            feature(Params=ModelListParams, fits=True),
            "model",
            ("DefinitionModel | None",),
            id="list",
        ),
        pytest.param(
            feature(Params=BareModelParams, fits=True),
            "model",
            ("DefinitionModel | None", "default to None"),
            id="not optional",
        ),
        pytest.param(
            feature(Params=RequiredModelParams, fits=True),
            "model",
            ("default to None",),
            id="no default",
        ),
        pytest.param(
            feature(Params=DefaultedModelParams, fits=True),
            "model",
            ("default to None",),
            id="a default other than None",
        ),
        pytest.param(
            feature(Params=FactoryModelParams, fits=True),
            "model",
            ("default to None",),
            id="a default factory",
        ),
        pytest.param(
            feature(Params=ExcludedModelParams, fits=True),
            "model",
            ("HASH_EXCLUDE",),
            id="HASH_EXCLUDE",
        ),
        pytest.param(
            feature(Params=FittedModelParams, fits=False),
            "model",
            ("fits = True",),
            id="fits false",
        ),
        pytest.param(
            feature(Params=FittedModelParams),
            "model",
            ("fits = True",),
            id="fits absent",
        ),
    ],
)
def test_a_definition_model_outside_its_one_form_is_refused_naming_the_condition(
    cls: type, field: str, conditions: tuple[str, ...]
) -> None:
    findings = _reference_findings(cls)

    assert len(findings) == len(conditions)
    assert all(
        (check, found) == ("params_reference", field) for check, found, _ in findings
    )
    for condition in conditions:
        assert sum(condition in message for _, _, message in findings) == 1


@pytest.mark.parametrize(
    ("params", "field", "type_name"),
    [
        pytest.param(NNResultParams, "source", "NNResult", id="NNResult"),
        pytest.param(ArtifactSpecParams, "source", "ArtifactSpec", id="ArtifactSpec"),
        pytest.param(LabelsParams, "labels", "GroundTruthLabelsSource", id="labels"),
        pytest.param(BareLabelsParams, "labels", "LabelsSource", id="labels base"),
    ],
)
def test_the_other_reference_types_stay_refused_in_a_fitting_class(
    params: type[ParamsBase], field: str, type_name: str
) -> None:
    ((check, found, message),) = _reference_findings(feature(Params=params, fits=True))

    assert (check, found) == ("params_reference", field)
    assert f"typed {type_name}" in message


REFERENCE_REF: Final = f"{Result.__module__}:{Result.__qualname__}"
REFERENCE_SPELLING: Final = 'Annotated[Result | None, Declared("...")] = None'


class ReferenceParams(ParamsBase):
    bouts: Annotated[Result | None, Declared("The bouts.")] = None


class ReversedReferenceParams(ParamsBase):
    bouts: None | Result = None


class TwoReferenceParams(ParamsBase):
    bouts: Result | None = None
    scale: Annotated[Result | None, Declared("The scale.")] = None


class ReferenceAndModelParams(ParamsBase):
    model: DefinitionModel | None = None
    bouts: Result | None = None


def _assert_reference_record(sidecar: DefinitionSidecar, name: str) -> None:
    record = record_of(sidecar, name)
    assert isinstance(record.type, UnionType)
    assert record.type.of == (
        ToolkitModelType(kind="toolkit_model", ref=REFERENCE_REF),
        ScalarType(kind="null"),
    )
    assert record.default is None


@pytest.mark.parametrize(
    ("cls", "names"),
    [
        pytest.param(feature(Params=ReferenceParams), ("bouts",), id="alone"),
        pytest.param(
            feature(Params=ReversedReferenceParams), ("bouts",), id="None first"
        ),
        pytest.param(feature(Params=TwoReferenceParams), ("bouts", "scale"), id="two"),
        pytest.param(
            feature(Params=ReferenceAndModelParams, fits=True),
            ("bouts",),
            id="beside model in a fitting class",
        ),
    ],
)
def test_a_run_reference_is_recorded(cls: type, names: tuple[str, ...]) -> None:
    sidecar = declare(cls)

    for name in names:
        _assert_reference_record(sidecar, name)
    assert sidecar.format_version == 6
    rebuilt = rebuild_params_model(sidecar, toolkit_model)
    reference = {"feature": "upstream", "run_id": "1-abc"}
    pinned: dict[str, object] = {name: reference for name in names}
    dumped = rebuilt.from_overrides(pinned).identity_dump()
    assert {name: dumped[name] for name in names} == pinned


class ParametrizedReferenceParams(ParamsBase):
    source: Result[str] | None = None


class BodyLengthReferenceParams(ParamsBase):
    source: BodyLengthResult | None = None


class BodyScaleReferenceParams(ParamsBase):
    source: BodyScaleResult | None = None


class ColumnReferenceParams(ParamsBase):
    source: ResultColumn | None = None


class ListReferenceParams(ParamsBase):
    source: list[Result] = Field(default_factory=list[Result])


class AnnotatedMemberReferenceParams(ParamsBase):
    source: Annotated[Result, Declared("The bouts.")] | None = None


class ReferenceHolder(DeclaredModel):
    source: Result | None = None


class NestedReferenceParams(ParamsBase):
    inner: ReferenceHolder = ReferenceHolder()


class BareReferenceParams(ParamsBase):
    source: Result = Result(feature="upstream")


class RequiredReferenceParams(ParamsBase):
    source: Result | None


class DefaultedReferenceParams(ParamsBase):
    source: Result | None = Result(feature="upstream")


class FactoryReferenceParams(ParamsBase):
    source: Result | None = Field(default_factory=lambda: None)


class ExcludedReferenceParams(ParamsBase):
    source: Annotated[Result | None, HASH_EXCLUDE] = None


@pytest.mark.parametrize(
    ("params", "field"),
    [
        pytest.param(ParametrizedReferenceParams, "source", id="Result[str]"),
        pytest.param(NNResultParams, "source", id="NNResult"),
        pytest.param(BodyLengthReferenceParams, "source", id="BodyLengthResult"),
        pytest.param(BodyScaleReferenceParams, "source", id="BodyScaleResult"),
        pytest.param(ColumnReferenceParams, "source", id="ResultColumn"),
        pytest.param(ArtifactSpecParams, "source", id="ArtifactSpec"),
        pytest.param(LabelsParams, "labels", id="labels source"),
        pytest.param(ListReferenceParams, "source", id="list"),
        pytest.param(NestedReferenceParams, "inner.source", id="nested model"),
        pytest.param(BareReferenceParams, "source", id="without None"),
        pytest.param(RequiredReferenceParams, "source", id="no default"),
        pytest.param(DefaultedReferenceParams, "source", id="another default"),
        pytest.param(FactoryReferenceParams, "source", id="default factory"),
        pytest.param(ExcludedReferenceParams, "source", id="HASH_EXCLUDE"),
        pytest.param(AnnotatedMemberReferenceParams, "source", id="inner Annotated"),
    ],
)
def test_a_reference_outside_its_one_form_is_refused_with_the_accepted_spelling(
    params: type[ParamsBase], field: str
) -> None:
    ((check, found, message),) = _reference_findings(feature(Params=params))

    assert (check, found) == ("params_reference", field)
    assert f"{field.rpartition('.')[2]}: {REFERENCE_SPELLING}" in message


@pytest.mark.parametrize(
    "helpers",
    [
        pytest.param({}, id="without helpers"),
        pytest.param({"first": b"FIRST = 1\n"}, id="with helpers"),
    ],
)
def test_a_declared_reference_is_written_at_format_six(
    helpers: dict[str, bytes],
) -> None:
    source = IN_BOUT_SOURCE + "".join(f"\nfrom . import {name}\n" for name in helpers)

    sidecar = declare_source(source.encode("utf-8"), IN_BOUT_NAME, helpers)

    assert sidecar.format_version == 6
    _assert_reference_record(sidecar, "bouts")


class NoInputs(InputsBase[Result]):
    _require: ClassVar[InputRequire] = "empty"


class OptionalInputs(InputsBase[Result]):
    _require: ClassVar[InputRequire] = "any"


@pytest.mark.parametrize("fits", [True, ABSENT], ids=["fits", "no fits"])
def test_a_reference_is_refused_in_a_class_that_takes_no_inputs(fits: object) -> None:
    cls = feature(Inputs=NoInputs, Params=TwoReferenceParams, fits=fits)

    findings = _reference_findings(cls)

    assert [(check, field) for check, field, _ in findings] == [
        ("params_reference", "bouts"),
        ("params_reference", "scale"),
    ]
    assert all("Take the referred run as an input" in text for _, _, text in findings)


def test_a_reference_is_admitted_in_a_class_whose_inputs_are_optional() -> None:
    sidecar = declare(feature(Inputs=OptionalInputs, Params=ReferenceParams))

    _assert_reference_record(sidecar, "bouts")


class ReferenceModelFieldParams(ParamsBase):
    model: Result | None = None


def test_a_result_named_model_stays_refused_as_before() -> None:
    ((check, found, message),) = _reference_findings(
        feature(Params=ReferenceModelFieldParams, fits=True)
    )

    assert (check, found) == ("params_reference", "model")
    assert message == (
        "model is typed Result, a reference to another run, which a definition "
        "cannot hold"
    )


def test_a_class_without_a_multi_label_reader_is_written_as_before() -> None:
    sidecar = declare(feature())

    assert sidecar.format_version == 1
    assert sidecar.flags.multi_label_reader is False
    assert "multi_label_reader" not in sidecar.flags.model_fields_set
    assert b"multi_label_reader" not in sidecar_json(sidecar)


@pytest.mark.parametrize("declared", [True, False])
def test_a_declared_multi_label_reader_is_recorded_at_format_three(
    declared: bool, tmp_path: Path
) -> None:
    sidecar = declare(feature(multi_label_reader=declared))

    assert sidecar.format_version == 3
    assert sidecar.flags.multi_label_reader is declared
    recorded: object = json.loads(sidecar_json(sidecar))["flags"]
    assert is_str_mapping(recorded)
    assert recorded["multi_label_reader"] is declared
    read = read_back(sidecar, tmp_path)
    assert read.flags.multi_label_reader is declared


@pytest.mark.parametrize("declared", [True, False])
def test_the_declared_class_carries_the_multi_label_reader(
    declared: bool, tmp_path: Path
) -> None:
    read = read_back(declare(feature(multi_label_reader=declared)), tmp_path)

    assert reads_multi_label(declared_class(read)) is declared


def test_the_declared_class_of_a_sidecar_without_the_flag_reads_per_frame(
    tmp_path: Path,
) -> None:
    read = read_back(declare(feature()), tmp_path)

    assert reads_multi_label(declared_class(read)) is False


@pytest.mark.parametrize("value", ["true", 1, None, "", ()])
def test_a_multi_label_reader_that_is_not_a_bool_is_refused(value: object) -> None:
    assert findings_of(feature(multi_label_reader=value)) == [
        ("attribute", "multi_label_reader")
    ]


@pytest.mark.parametrize("value", ["true", 1, None, "", ()])
def test_only_a_declared_true_reads_as_multi_label(value: object) -> None:
    assert reads_multi_label(feature(multi_label_reader=value)) is False
    assert reads_multi_label(feature(multi_label_reader=False)) is False
    assert reads_multi_label(feature(multi_label_reader=True)) is True
    assert reads_multi_label(feature()) is False


class InheritedFocusParams(HeadingFeature.Params):
    pass


@pytest.fixture
def focused_toolkit_params(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give a toolkit ``Params`` a focus list for the length of one test."""
    monkeypatch.setattr(HeadingFeature.Params, "focus_parameters", ("rear_idx",))


@pytest.mark.usefixtures("focused_toolkit_params")
def test_a_focus_list_inherited_from_a_toolkit_model_is_accepted() -> None:
    sidecar = declare(feature(Params=InheritedFocusParams))

    assert "focus_parameters" not in [record.name for record in sidecar.params]


def _annotated_focus_params() -> type[ParamsBase]:
    class AnnotatedFocusParams(HeadingFeature.Params):
        focus_parameters: ClassVar[tuple[str, ...]] = ("front_idx",)

    return AnnotatedFocusParams


def _plain_focus_params() -> type[ParamsBase]:
    class PlainFocusParams(HeadingFeature.Params):
        focus_parameters = ("front_idx",)

    return PlainFocusParams


def _field_focus_params() -> type[ParamsBase]:
    """A list written without ``ClassVar``, which pydantic reads as a field."""
    with pytest.warns(UserWarning, match="shadows an attribute"):
        return create_model(
            "FieldFocusParams",
            __base__=HeadingFeature.Params,
            focus_parameters=(tuple[str, ...], ("front_idx",)),
        )


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(_annotated_focus_params, id="ClassVar annotation"),
        pytest.param(_plain_focus_params, id="no annotation"),
        pytest.param(_field_focus_params, id="field annotation"),
    ],
)
@pytest.mark.usefixtures("focused_toolkit_params")
def test_a_definitions_own_focus_list_is_refused(
    build: Callable[[], type[ParamsBase]],
) -> None:
    params = build()

    with pytest.raises(DefinitionInvalid) as caught:
        _ = declare(feature(Params=params))

    (finding,) = caught.value.findings
    assert (finding.check, finding.field) == ("params_metadata", None)
    assert "focus_parameters" in finding.message
    assert params.__name__ in finding.message


class FocusedWindow(DeclaredModel):
    """A model of the definition's own file with a focus list."""

    focus_parameters: ClassVar[tuple[str, ...]] = ("size",)

    size: int = 3


class HoldsFocusedWindow(ParamsBase):
    window: FocusedWindow = FocusedWindow()


def test_a_nested_model_that_sets_a_focus_list_is_refused() -> None:
    assert findings_of(feature(Params=HoldsFocusedWindow)) == [
        ("params_metadata", "window")
    ]


class UnlabeledWindow(DeclaredModel):
    size: Annotated[int, Declared("The window length.", unit="frames")] = 3


class UnlabeledParams(ParamsBase):
    pose: PoseConfig = Field(default_factory=PoseConfig)
    windows: list[UnlabeledWindow] = [UnlabeledWindow()]
    gain: float = 1.0


def _unlabeled_record(
    name: str, kind: dict[str, JsonValue], default: JsonValue, **changed: JsonValue
) -> dict[str, JsonValue]:
    """The record of a field without a label, as a sidecar file holds it."""
    record: dict[str, JsonValue] = {
        "constraints": {},
        "default": default,
        "default_factory": False,
        "description": None,
        "hash_excluded": False,
        "keypoint": None,
        "name": name,
        "type": kind,
        "unit": "",
        "unwired": "",
    }
    return {**record, **changed}


def test_a_definition_without_labels_writes_the_same_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(declare_module, "installed_version", lambda: "0.0.0")
    size = _unlabeled_record(
        "size", {"kind": "int"}, 3, description="The window length.", unit="frames"
    )
    window: dict[str, JsonValue] = {
        "base": "DeclaredModel",
        "fields": [size],
        "kind": "model",
        "name": "UnlabeledWindow",
    }
    expected: dict[str, JsonValue] = {
        "attributes": {},
        "class_name": "Demo",
        "defined_on": "2026-11-13",
        "digest": DIGEST,
        "flags": {
            "accepts_overlap": False,
            "consumed_roots": [],
            "emits": "individual",
            "parallelizable": True,
            "scope_dependent": False,
        },
        "format": "mosaic-feature-definition",
        "format_version": 1,
        "inputs": {"items": ["tracks"], "require": "nonempty", "track_input": False},
        "mosaic_version": "0.0.0",
        "name": "demo",
        "params": [
            _unlabeled_record(
                "pose",
                {"kind": "toolkit_model", "ref": POSE_REF},
                {"$model": POSE_REF, "set": {}},
                default_factory=True,
            ),
            _unlabeled_record(
                "windows", {"item": window, "kind": "list"}, [{"size": 3}]
            ),
            _unlabeled_record("gain", {"kind": "float"}, 1.0),
        ],
        "prerequisites": [],
        "summary": "A demo feature.",
        "version": "1",
    }

    written = sidecar_json(declare(feature(Params=UnlabeledParams)))

    assert written == (json.dumps(expected, indent=2, sort_keys=True) + "\n").encode()
    assert b"descriptive_name" not in written


LABEL: Final = "Window length"
SCHEMA_LABEL: Final = f'"x-mosaic-descriptive-name": "{LABEL}"'


class LabeledWindow(DeclaredModel):
    size: Annotated[int, Declared("The window length.", descriptive_name=LABEL)] = 3


class LabeledParams(ParamsBase):
    size: Annotated[int, Declared("The window length.", descriptive_name=LABEL)] = 3
    gain: Annotated[float, Declared("The gain.")] = 1.0


def test_a_top_level_label_is_recorded_at_format_four(tmp_path: Path) -> None:
    sidecar = declare(feature(Params=LabeledParams))

    assert sidecar.format_version == 4
    read = read_back(sidecar, tmp_path)
    assert record_of(read, "size").descriptive_name == LABEL
    assert "descriptive_name" not in record_of(read, "gain").model_fields_set
    rebuilt = rebuild_params_model(read, toolkit_model)
    assert SCHEMA_LABEL in json.dumps(rebuilt.model_json_schema())


@pytest.mark.parametrize(
    "params",
    [
        pytest.param(
            create_model(
                "Direct",
                __base__=ParamsBase,
                held=(LabeledWindow, LabeledWindow()),
            ),
            id="direct",
        ),
        pytest.param(
            create_model(
                "Listed",
                __base__=ParamsBase,
                held=(list[LabeledWindow], [LabeledWindow()]),
            ),
            id="list",
        ),
        pytest.param(
            create_model(
                "Keyed",
                __base__=ParamsBase,
                held=(dict[str, LabeledWindow], {"a": LabeledWindow()}),
            ),
            id="dict",
        ),
        pytest.param(
            create_model(
                "Paired",
                __base__=ParamsBase,
                held=(tuple[int, LabeledWindow], (1, LabeledWindow())),
            ),
            id="tuple",
        ),
        pytest.param(
            create_model(
                "Repeated",
                __base__=ParamsBase,
                held=(tuple[LabeledWindow, ...], (LabeledWindow(),)),
            ),
            id="variadic tuple",
        ),
        pytest.param(
            create_model(
                "Optional",
                __base__=ParamsBase,
                held=(LabeledWindow | None, None),
            ),
            id="union",
        ),
    ],
)
def test_a_label_of_an_own_model_is_recorded_at_format_four(
    params: type[ParamsBase], tmp_path: Path
) -> None:
    sidecar = declare(feature(Params=params))

    assert sidecar.format_version == 4
    written = sidecar_json(sidecar)
    assert f'"descriptive_name": "{LABEL}"'.encode() in written
    read = read_back(sidecar, tmp_path)
    assert sidecar_json(read) == written
    rebuilt = rebuild_params_model(read, toolkit_model)
    assert SCHEMA_LABEL in json.dumps(rebuilt.model_json_schema())


class HoldsPose(ParamsBase):
    pose: PoseConfig = Field(default_factory=PoseConfig)


def test_a_label_of_a_toolkit_model_is_not_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    label_field(monkeypatch, PoseConfig, "pose_n", "Keypoint count")

    sidecar = declare(feature(Params=HoldsPose))

    assert sidecar.format_version == 1
    assert b"descriptive_name" not in sidecar_json(sidecar)


def test_a_label_inherited_from_a_toolkit_model_is_recorded_at_format_four(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    label_field(monkeypatch, HeadingFeature.Params, "front_idx", "Front keypoint")
    params = create_model("InheritedLabelParams", __base__=HeadingFeature.Params)

    sidecar = declare(feature(Params=params))

    assert sidecar.format_version == 4
    assert record_of(sidecar, "front_idx").descriptive_name == "Front keypoint"


class RestatedSampling(SamplingConfig):
    smooth_win: int = 2


class RestatedParams(HeadingFeature.Params):
    front_idx: int = 3
    held: RestatedSampling = RestatedSampling()


def _nested_record(sidecar: DefinitionSidecar, name: str) -> ParamRecord:
    node = record_of(sidecar, name).type
    assert isinstance(node, ModelType)
    (record,) = node.fields
    return record


def _toolkit_text(model: type[BaseModel], field: str) -> tuple[str, str]:
    declared = own_declaration(model.model_fields[field])
    assert declared is not None and declared.description
    return declared.description, declared.unit


def test_a_restated_inherited_field_records_the_inherited_text(tmp_path: Path) -> None:
    sidecar = declare(feature(Params=RestatedParams))

    # The toolkit labels both fields, and a recorded label needs format 4.
    assert sidecar.format_version == 4
    front = record_of(sidecar, "front_idx")
    nested = _nested_record(sidecar, "held")
    assert (front.description, front.unit) == _toolkit_text(
        HeadingFeature.Params, "front_idx"
    )
    assert (nested.description, nested.unit) == _toolkit_text(
        SamplingConfig, "smooth_win"
    )
    assert nested.unit == "frames"
    rebuilt = rebuild_params_model(read_back(sidecar, tmp_path), toolkit_model)
    schema = rebuilt.model_json_schema()
    assert schema["properties"]["front_idx"]["description"] == front.description
    held = schema["$defs"]["RestatedSampling"]["properties"]["smooth_win"]
    assert (held["description"], held["x-mosaic-unit"]) == (
        nested.description,
        "frames",
    )


def test_a_restated_inherited_field_records_no_inherited_checked_fact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    redeclare_field(
        monkeypatch,
        HeadingFeature.Params,
        "front_idx",
        lambda declared: replace(declared, unwired="Nothing reads it."),
    )

    class Restated(HeadingFeature.Params):
        front_idx: int = 3
        held: RestatedSampling = RestatedSampling()

    sidecar = declare(feature(Params=Restated))

    front = record_of(sidecar, "front_idx")
    nested = _nested_record(sidecar, "held")
    assert (front.keypoint, front.unwired, front.hash_excluded) == (None, "", False)
    assert front.constraints == Constraints()
    assert nested.constraints == Constraints()
    assert record_of(sidecar, "rear_idx").keypoint == "index"


def test_a_restated_inherited_field_records_the_inherited_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    label_field(monkeypatch, HeadingFeature.Params, "front_idx", "Front keypoint")
    label_field(monkeypatch, SamplingConfig, "smooth_win", LABEL)

    sidecar = declare(feature(Params=RestatedParams))

    assert sidecar.format_version == 4
    assert record_of(sidecar, "front_idx").descriptive_name == "Front keypoint"
    assert _nested_record(sidecar, "held").descriptive_name == LABEL


def test_a_restated_inherited_field_records_the_inherited_examples(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for model, field in (
        (HeadingFeature.Params, "front_idx"),
        (SamplingConfig, "smooth_win"),
    ):
        redeclare_field(
            monkeypatch, model, field, lambda declared: replace(declared, examples=(7,))
        )

    class Sampling(SamplingConfig):
        smooth_win: int = 2

    class Restated(HeadingFeature.Params):
        front_idx: int = 3
        held: Sampling = Sampling()

    sidecar = declare(feature(Params=Restated))

    assert record_of(sidecar, "front_idx").examples == (7,)
    assert _nested_record(sidecar, "held").examples == (7,)
    source = Restated.model_json_schema()
    held = source["$defs"]["Sampling"]["properties"]["smooth_win"]
    assert source["properties"]["front_idx"]["examples"] == held["examples"] == [7]
    rebuilt = rebuild_params_model(read_back(sidecar, tmp_path), toolkit_model)
    schema = rebuilt.model_json_schema()
    assert (
        schema["properties"]["front_idx"]["examples"]
        == schema["$defs"]["Sampling"]["properties"]["smooth_win"]["examples"]
        == [7]
    )


class RedeclaredParams(HeadingFeature.Params):
    front_idx: Annotated[int, Declared("The nose.")] = 3


def test_a_redeclared_inherited_field_records_its_own_declaration_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    redeclare_field(
        monkeypatch,
        HeadingFeature.Params,
        "front_idx",
        lambda declared: replace(
            declared, descriptive_name="Front keypoint", examples=(7,)
        ),
    )

    front = record_of(declare(feature(Params=RedeclaredParams)), "front_idx")

    assert (front.description, front.unit, front.keypoint) == ("The nose.", "", None)
    assert not {"descriptive_name", "examples"} & front.model_fields_set


@pytest.mark.parametrize(
    "attributes",
    [
        pytest.param({"run_tables": ("a.parquet",)}, id="run_tables"),
        pytest.param({"multi_label_reader": True}, id="multi_label_reader"),
    ],
)
def test_a_label_beside_an_older_field_is_recorded_at_format_four(
    attributes: dict[str, object],
) -> None:
    sidecar = declare(feature(Params=LabeledParams, **attributes))

    assert sidecar.format_version == 4


class ExampledWindow(DeclaredModel):
    size: Annotated[int, Declared("The window length.", examples=[3, 5])] = 3


class ExampledParams(ParamsBase):
    mode: Annotated[str, Declared("The mode.", examples=["a", "b"])] = "a"
    gain: Annotated[float, Declared("The gain.")] = 1.0


class NestedExampledParams(ParamsBase):
    window: ExampledWindow = ExampledWindow()


class ListedExampledParams(ParamsBase):
    windows: list[ExampledWindow] = [ExampledWindow()]


def test_examples_are_recorded_at_format_four(tmp_path: Path) -> None:
    sidecar = declare(feature(Params=ExampledParams))

    assert sidecar.format_version == 4
    read = read_back(sidecar, tmp_path)
    assert record_of(read, "mode").examples == ("a", "b")
    assert "examples" not in record_of(read, "gain").model_fields_set
    rebuilt = rebuild_params_model(read, toolkit_model)
    assert rebuilt.model_json_schema()["properties"]["mode"]["examples"] == ["a", "b"]


@pytest.mark.parametrize(
    "params",
    [
        pytest.param(NestedExampledParams, id="own model"),
        pytest.param(ListedExampledParams, id="list of an own model"),
    ],
)
def test_examples_of_an_own_model_are_recorded_at_format_four(
    params: type[ParamsBase], tmp_path: Path
) -> None:
    sidecar = declare(feature(Params=params))

    assert sidecar.format_version == 4
    read = read_back(sidecar, tmp_path)
    assert sidecar_json(read) == sidecar_json(sidecar)
    rebuilt = rebuild_params_model(read, toolkit_model)
    assert rebuilt.model_json_schema()["$defs"] == params.model_json_schema()["$defs"]


class FieldExamplesParams(ParamsBase):
    mode: Annotated[str, Field(examples=["a"]), Declared("The mode.")] = "a"


def test_examples_on_field_are_refused_naming_declared() -> None:
    with pytest.raises(DefinitionInvalid) as caught:
        _ = declare(feature(Params=FieldExamplesParams))

    (finding,) = caught.value.findings
    assert (finding.check, finding.field) == ("params_metadata", "mode")
    assert "Declared(..., examples=[...])" in finding.message


class UnwritableExamplesParams(ParamsBase):
    mode: Annotated[str, Declared("The mode.", examples=[object()])] = "a"


def test_an_example_that_json_cannot_hold_is_refused() -> None:
    assert findings_of(feature(Params=UnwritableExamplesParams)) == [
        ("params_metadata", "mode")
    ]


class ExtendedCropParams(EgocentricCrop.Params):
    fill_limit: Annotated[int, Declared("The frames a heading is carried.")] = 0


def test_a_subclass_of_a_built_in_params_keeps_its_examples(tmp_path: Path) -> None:
    sidecar = declare(feature(Params=ExtendedCropParams))

    rebuilt = rebuild_params_model(read_back(sidecar, tmp_path), toolkit_model)
    source = ExtendedCropParams.model_json_schema()["properties"]
    assert source["output_mode"]["examples"] == ["video", "frames", "both"]
    assert rebuilt.model_json_schema()["properties"] == source


GUIDE: Final = REPO_ROOT / "docs" / "guides" / "analysis" / "write-your-own-feature.md"


def _extends(built_in: type) -> bool:
    """Whether a definition that adds one param to *built_in* passes the checks."""
    params = create_model(
        "Extended",
        __base__=getattr(built_in, "Params"),
        extra_note=(Annotated[int, Declared("An added field.")], 0),
    )
    inherited = type("Extended", (built_in,), {"name": NAME, "Params": params})
    try:
        _ = declare(inherited)
    except DefinitionInvalid:
        return False
    return True


def test_the_guide_names_the_built_ins_that_a_definition_can_extend() -> None:
    text = GUIDE.read_text(encoding="utf-8")
    listed = text.partition("<!-- extensible built-ins -->")[2].partition(
        "<!-- end extensible built-ins -->"
    )[0]

    assert set(re.findall(r"`(\w+)`", listed)) == {
        cls.__name__ for cls in FEATURES.values() if _extends(cls)
    }


def test_the_guides_example_with_a_helper_runs_on_speed_angvel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The files and the Python call are the section's own blocks."""
    section = GUIDE.read_text(encoding="utf-8").partition(
        "\n### Share code between definitions\n"
    )[2]
    blocks = re.findall(
        r"```python\n(.*?)```", section.partition("\n### ")[0], re.DOTALL
    )
    helper, source, call = blocks
    _ = (tmp_path / "excursions.py").write_text(helper, encoding="utf-8")
    _ = (tmp_path / "outbound_speed.py").write_text(source, encoding="utf-8")
    dataset = defined_dataset(tmp_path, {})
    monkeypatch.chdir(tmp_path)
    speed = run_feature(dataset, SpeedAngvel(), track=False)

    exec(compile(call, str(GUIDE), "exec"), {"ds": dataset})

    with definition_scope(dataset, load=True):
        feature = build_feature(
            "def:outbound-speed", [{"feature": speed.feature}], None
        )
        outbound = run_feature(dataset, feature, track=False)
    speeds = result_run_root(dataset, speed)
    for path in sorted(result_run_root(dataset, outbound).glob("*.parquet")):
        computed = pd.read_parquet(speeds / path.name)
        moving = computed[computed["speed"] > 0]
        columns = ["frame", "time", "id", "speed"]
        assert not moving.empty
        pd.testing.assert_frame_equal(
            pd.read_parquet(path)[columns], moving[columns].reset_index(drop=True)
        )
    assert len(list(result_run_root(dataset, outbound).glob("*.parquet"))) == 2


def test_the_guides_example_that_reads_another_runs_table_marks_the_bouts(
    tmp_path: Path,
) -> None:
    """The two files and the recipe come from the section's blocks.

    The bouts end inside the track. The marking must leave out the stop frame of
    each.
    """
    section = GUIDE.read_text(encoding="utf-8").partition(
        "\n### Read another run's table\n"
    )[2]
    section = section.partition("\n### ")[0]
    bouts, in_bout = re.findall(r"```python\n(.*?)```", section, re.DOTALL)
    (steps,) = re.findall(r"```json\n(.*?)```", section, re.DOTALL)
    dataset = defined_dataset(tmp_path, {"bouts": bouts, "in-bout": in_bout})
    for path in sorted(dataset.get_root("tracks").glob("*.parquet")):
        tracks = pd.read_parquet(path)
        over = tracks["frame"].between(10, 19) | tracks["frame"].between(30, 34)
        tracks["X"] = over.map({True: 10.0, False: 0.0})
        tracks.to_parquet(path)
    recipe = Recipe.model_validate(
        {"schema_version": 1, "name": "guide", "steps": json.loads(f"[{steps}]")}
    )

    _ = run_pipeline(dataset, recipe)

    plan = plan_pipeline(dataset, recipe)
    step = plan.step("marked")
    assert step.run_id is not None
    root = feature_run_root(dataset, step.storage_name, step.run_id)
    marked = [pd.read_parquet(path) for path in sorted(root.glob("*.parquet"))]
    assert len(marked) == 2
    for table in marked:
        inside = table.loc[table["in_bout"], "frame"].tolist()
        assert inside == [*range(10, 20), *range(30, 35)]


@pytest.mark.parametrize("change", ["replaced", "removed"])
@pytest.mark.parametrize(
    ("registry", "held"),
    [
        ("FEATURES", FEATURES),
        ("OPS", OPS),
        ("TRACK_CONVERTERS", TRACK_CONVERTERS),
        ("LABEL_CONVERTERS", LABEL_CONVERTERS),
        ("TRACK_SCHEMAS", TRACK_SCHEMAS),
    ],
)
def test_a_registered_object_that_an_import_changes_is_reported_and_put_back(
    monkeypatch: pytest.MonkeyPatch,
    registry: str,
    held: dict[object, object],
    change: str,
) -> None:
    fill_builtin_registries()
    key, registered = next(iter(held.items()))
    monkeypatch.setitem(held, key, registered)

    with guarded_registries() as changed:
        if change == "replaced":
            held[key] = object()
        else:
            del held[key]

    (finding,) = changed
    assert (finding.check, finding.field) == ("registry", registry)
    assert f"{registry}: {change} " in finding.message
    assert held[key] is registered


def test_a_feature_put_back_drops_the_cached_catalog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fill_builtin_registries()
    key, registered = next(iter(FEATURES.items()))
    monkeypatch.setitem(FEATURES, key, registered)
    catalog = builtin_declaration_catalog()

    with guarded_registries():
        del FEATURES[key]

    assert builtin_declaration_catalog() is not catalog


def test_a_feature_put_back_keeps_its_name_from_one_a_source_added(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fill_builtin_registries()
    built_in = FEATURES["SpeedAngvel"]
    monkeypatch.setitem(FEATURES, "SpeedAngvel", built_in)
    statements = (
        "from mosaic.behavior.feature_library.registry import FEATURES, register_feature\n"
        "from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel\n\n"
        'del FEATURES["SpeedAngvel"]\n\n\n'
        "@register_feature\n"
        "class ReplacingSpeed(SpeedAngvel):\n"
        "    pass\n"
    )
    source = f"{MINIMAL_SOURCE}\n\n{statements}"

    try:
        with pytest.raises(DefinitionInvalid):
            _ = declare_source(source.encode("utf-8"), MINIMAL_NAME)

        assert "ReplacingSpeed" in FEATURES
        assert feature_class_for_slug("speed-angvel") is built_in
    finally:
        _ = FEATURES.pop("ReplacingSpeed", None)


def test_a_track_schema_put_back_is_built_in_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fill_builtin_registries()
    name, schema = next(
        (name, schema)
        for name, schema in builtin_track_schemas().items()
        if schema.extends is None
    )
    monkeypatch.setitem(TRACK_SCHEMAS, name, schema)

    with guarded_registries():
        del TRACK_SCHEMAS[name]
        register_track_schema(replace(schema, description="of a definition"))

    assert builtin_track_schemas()[name] is schema


@pytest.mark.parametrize(
    ("statements", "change"),
    [(OP_REPLACEMENT, "replaced"), (OP_REMOVAL, "removed")],
    ids=["replaced", "removed"],
)
def test_a_source_that_changes_a_built_in_op_is_refused_and_the_op_is_put_back(
    monkeypatch: pytest.MonkeyPatch, statements: str, change: str
) -> None:
    fill_builtin_registries()
    built_in = OPS[REPLACED_OP]
    monkeypatch.setitem(OPS, REPLACED_OP, built_in)
    source = f"{MINIMAL_SOURCE}\n\n{statements}"

    with pytest.raises(DefinitionInvalid) as caught:
        _ = declare_source(source.encode("utf-8"), MINIMAL_NAME)

    assert [(each.check, each.field) for each in caught.value.findings] == [
        ("registry", "OPS")
    ]
    assert f"{change} {REPLACED_OP}" in caught.value.findings[0].message
    assert OPS[REPLACED_OP] is built_in


def test_a_source_that_replaces_an_op_and_raises_is_refused_leaving_the_built_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fill_builtin_registries()
    built_in = OPS[REPLACED_OP]
    monkeypatch.setitem(OPS, REPLACED_OP, built_in)
    raising = 'raise RuntimeError("raised after replacing")\n'
    source = f"{MINIMAL_SOURCE}\n\n{OP_REPLACEMENT}{raising}"

    with pytest.raises(DefinitionInvalid, match="raised after replacing"):
        _ = declare_source(source.encode("utf-8"), MINIMAL_NAME)

    assert OPS[REPLACED_OP] is built_in


def test_a_refused_source_leaves_the_key_it_added(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fill_builtin_registries()
    built_in = OPS[REPLACED_OP]
    monkeypatch.setitem(OPS, REPLACED_OP, built_in)
    added = "added-by-a-definition"
    adding = f'\n@register_op\nclass Added(Replacement):\n    kind = "{added}"\n'
    source = f"{MINIMAL_SOURCE}\n\n{OP_REPLACEMENT}{adding}"

    try:
        with pytest.raises(DefinitionInvalid):
            _ = declare_source(source.encode("utf-8"), MINIMAL_NAME)

        assert added in OPS
        assert OPS[REPLACED_OP] is built_in
    finally:
        _ = OPS.pop(added, None)


def declare_with_helpers(
    source: str, name: str, helpers: Mapping[str, str]
) -> DefinitionSidecar:
    files = {helper: text.encode("utf-8") for helper, text in helpers.items()}
    return declare_source(source.encode("utf-8"), name, files)


def refused_with_helpers(
    source: str, name: str, helpers: Mapping[str, str]
) -> list[tuple[DefinitionCheck, str | None]]:
    with pytest.raises(DefinitionInvalid) as caught:
        _ = declare_with_helpers(source, name, helpers)
    return [(finding.check, finding.field) for finding in caught.value.findings]


def test_a_feature_built_on_a_helper_is_recorded_at_format_five() -> None:
    helpers = {SHARED_HELPER_NAME: SHARED_HELPER_SOURCE}

    sidecar = declare_with_helpers(
        SHARED_DISTANCE_SOURCE, SHARED_DISTANCE_NAME, helpers
    )

    helper = SHARED_HELPER_SOURCE.encode("utf-8")
    assert sidecar.format_version == 5
    assert sidecar.helpers == (
        HelperRecord(
            name=SHARED_HELPER_NAME, sha256=hashlib.sha256(helper).hexdigest()
        ),
    )
    assert sidecar.digest == definition_digest(
        SHARED_DISTANCE_SOURCE.encode("utf-8"), {SHARED_HELPER_NAME: helper}
    )
    scaling = record_of(sidecar, "scaling").type
    assert isinstance(scaling, ModelType)
    assert [field.name for field in scaling.fields] == ["factor", "offset"]


@pytest.mark.parametrize(
    ("addition", "expected"),
    [
        (
            '\n    @field_validator("scaling")\n'
            "    @classmethod\n"
            "    def _checked(cls, value):\n"
            "        return value\n",
            ("params_validator", "scaling"),
        ),
        (
            '\n    focus_parameters: ClassVar[tuple[str, ...]] = ("scaling",)\n',
            ("params_metadata", None),
        ),
    ],
    ids=["validator", "focus_parameters"],
)
def test_a_params_base_of_a_helper_is_held_to_the_params_rules(
    addition: str, expected: tuple[DefinitionCheck, str | None]
) -> None:
    field = "    scaling: Scaling = Field(default_factory=Scaling)\n"
    assert field in SHARED_HELPER_SOURCE
    helper = SHARED_HELPER_SOURCE.replace(
        "from pathlib import Path\n",
        "from pathlib import Path\nfrom typing import ClassVar\n"
        "from pydantic import field_validator\n",
        1,
    ).replace(field, field + addition, 1)

    found = refused_with_helpers(
        SHARED_DISTANCE_SOURCE, SHARED_DISTANCE_NAME, {SHARED_HELPER_NAME: helper}
    )

    assert found == [expected]


@pytest.mark.parametrize(
    ("helpers", "expected"),
    [
        (
            {NOTED_HELPER_NAME: NOTED_HELPER_SOURCE + "#" * (1024 * 1024)},
            [("helpers", None)],
        ),
        (
            {NOTED_HELPER_NAME: NOTED_HELPER_SOURCE, "spare": NOTED_HELPER_SOURCE},
            [("helpers", "spare")],
        ),
        ({}, [("helpers", NOTED_HELPER_NAME)]),
    ],
    ids=["too-large", "unused", "not-given"],
)
def test_refused_files_are_refused_before_any_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    helpers: dict[str, str],
    expected: list[tuple[DefinitionCheck, str | None]],
) -> None:
    canary = tmp_path / "canary"
    monkeypatch.setenv(CANARY_VARIABLE, str(canary))

    found = refused_with_helpers(NOTED_SOURCE, NOTED_NAME, helpers)

    assert found == expected
    assert not canary.exists()


def test_the_noted_files_run_when_they_are_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    canary = tmp_path / "canary"
    monkeypatch.setenv(CANARY_VARIABLE, str(canary))

    sidecar = declare_with_helpers(
        NOTED_SOURCE, NOTED_NAME, {NOTED_HELPER_NAME: NOTED_HELPER_SOURCE}
    )

    assert record_of(sidecar, "scale").default == 2.0
    assert len(canary.read_text(encoding="utf-8").splitlines()) == 2


def test_a_broken_source_beside_a_valid_helper_is_a_finding_of_the_source() -> None:
    found = refused_with_helpers(
        "def broken(:\n", NAME, {NOTED_HELPER_NAME: "SCALE = 2.0\n"}
    )

    assert found == [("source", None)]


def test_a_class_of_the_name_in_a_helper_alone_is_refused() -> None:
    source = "from .base import OriginDistance\n"

    with pytest.raises(DefinitionInvalid) as caught:
        _ = declare_with_helpers(source, MINIMAL_NAME, {"base": MINIMAL_SOURCE})

    (finding,) = caught.value.findings
    assert (finding.check, finding.field) == ("class", None)
    assert "the feature's file" in finding.message


def test_a_subclass_of_a_helper_class_of_the_same_name_is_accepted() -> None:
    source = (
        "from .base import OriginDistance\n\n\n"
        "class Halved(OriginDistance):\n"
        f'    name = "{MINIMAL_NAME}"\n'
    )

    sidecar = declare_with_helpers(source, MINIMAL_NAME, {"base": MINIMAL_SOURCE})

    assert sidecar.class_name == "Halved"


def test_a_toolkit_template_of_the_name_counts_as_a_second_class() -> None:
    template = "mosaic.behavior.feature_library.feature_template__per_sequence"
    name = "my-new-feature"
    source = (
        MINIMAL_SOURCE.replace(f'name = "{MINIMAL_NAME}"', f'name = "{name}"')
        + f"\nfrom {template} import MyPerSequenceFeature\n"
    )

    with pytest.raises(DefinitionInvalid, match="defines 2 classes") as caught:
        _ = declare_source(source.encode("utf-8"), name)

    assert [(each.check, each.field) for each in caught.value.findings] == [
        ("class", None)
    ]


STRAY_FROM_HELPER: Final = "stray-from-a-helper"
ADDING_HELPER: Final = (
    "from mosaic.behavior.feature_library.registry import FEATURES\n\n\n"
    "class Stray:\n"
    "    pass\n\n\n"
    f'FEATURES.setdefault("{STRAY_FROM_HELPER}", Stray)\n'
)
CAUGHT_IMPORT: Final = "try:\n    from . import h\nexcept Exception:\n    pass\n"
_PARAMS_LINE: Final = "        self.params = self.Params.from_overrides(params)\n"


def _importing_in_init(statements: str) -> str:
    """``MINIMAL_SOURCE`` running *statements* at the end of its ``__init__``."""
    assert _PARAMS_LINE in MINIMAL_SOURCE
    body = textwrap.indent(statements, "        ")
    return MINIMAL_SOURCE.replace(_PARAMS_LINE, _PARAMS_LINE + body, 1)


IMPORTING_SOURCES: Final = {
    "top": f"{MINIMAL_SOURCE}\nfrom . import h\n",
    "init": _importing_in_init("from . import h\n"),
    "caught": f"{MINIMAL_SOURCE}\n{CAUGHT_IMPORT}",
    "caught-in-init": _importing_in_init(CAUGHT_IMPORT),
}
REFUSED_HELPERS: Final = {
    "adds": ("FEATURES", ADDING_HELPER),
    "replaces": ("OPS", OP_REPLACEMENT),
    "removes": ("OPS", OP_REMOVAL),
    "replaces-and-raises": ("OPS", f"{OP_REPLACEMENT}1 / 0\n"),
}


def test_two_helper_paths_of_one_name_give_the_child_one_finding(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.py"
    _ = source.write_text(PAIRED_SOURCE, encoding="utf-8")
    paths: list[str] = []
    for directory in ("one", "two"):
        path = tmp_path / directory / "first.py"
        path.parent.mkdir()
        _ = path.write_text(PAIRED_HELPERS["first"], encoding="utf-8")
        paths.append(str(path))

    child = run_child(
        [
            sys.executable,
            "-m",
            declare_module.__name__,
            MINIMAL_NAME,
            str(source),
            *paths,
        ]
    )

    assert child.returncode == 1, child.stderr
    findings = json.loads(child.stdout)["findings"]
    assert [(each["check"], each["field"]) for each in findings] == [
        ("helpers", "first")
    ]


def assert_refused_twice_for(
    source: str, helpers: Mapping[str, str], registry: str
) -> None:
    """Both of two declarations give the one ``registry`` finding of *registry*."""
    try:
        first = refused_with_helpers(source, MINIMAL_NAME, helpers)
        second = refused_with_helpers(source, MINIMAL_NAME, helpers)
    finally:
        _ = FEATURES.pop(STRAY_FROM_HELPER, None)

    assert first == [("registry", registry)]
    assert second == first


@pytest.mark.parametrize(
    ("source", "helper"),
    [
        (source, helper)
        for source in IMPORTING_SOURCES
        for helper in REFUSED_HELPERS
        # An uncaught error of the helper is a finding of the source instead.
        if helper != "replaces-and-raises" or source.startswith("caught")
    ],
)
def test_a_helper_that_registers_is_refused_with_one_finding(
    source: str, helper: str
) -> None:
    registry, body = REFUSED_HELPERS[helper]

    assert_refused_twice_for(IMPORTING_SOURCES[source], {"h": body}, registry)


@pytest.mark.parametrize("helper", REFUSED_HELPERS)
def test_a_helper_that_catches_a_refused_helper_is_refused(helper: str) -> None:
    registry, body = REFUSED_HELPERS[helper]
    source = f"{MINIMAL_SOURCE}\nfrom . import a\n"

    assert_refused_twice_for(source, {"a": CAUGHT_IMPORT, "h": body}, registry)


@pytest.mark.parametrize("source", ["caught", "caught-in-init"])
def test_a_caught_error_of_a_helper_is_accepted(source: str) -> None:
    sidecar = declare_with_helpers(
        IMPORTING_SOURCES[source], MINIMAL_NAME, {"h": "1 / 0\n"}
    )

    assert sidecar.format_version == 5


@pytest.mark.parametrize(
    "addition",
    ["", "\n    name = 'another'\n", "\nraise RuntimeError('after the helper')\n"],
    ids=["accepted", "refused-class", "raises"],
)
def test_a_declaration_leaves_no_module_of_the_definition(
    monkeypatch: pytest.MonkeyPatch, addition: str
) -> None:
    monkeypatch.delitem(sys.modules, "mosaic_definitions", raising=False)
    source = SHARED_DISTANCE_SOURCE + addition
    helpers = {SHARED_HELPER_NAME: SHARED_HELPER_SOURCE}

    if addition:
        _ = refused_with_helpers(source, SHARED_DISTANCE_NAME, helpers)
    else:
        _ = declare_with_helpers(source, SHARED_DISTANCE_NAME, helpers)

    assert not [each for each in sys.modules if each.startswith("mosaic_definitions")]


def test_helpers_import_each_other_and_a_name_may_hold_two_underscores() -> None:
    source = "from .my__steps import STEPS\n" + MINIMAL_SOURCE.replace(
        "scale: float = 1.0", "scale: float = STEPS", 1
    )
    helpers = {
        "my__steps": "from . import base as renamed\nSTEPS = renamed.ONE + 2.0\n",
        "base": "from .shared import ONE\n",
        "shared": "ONE = 1.0\n",
    }

    sidecar = declare_with_helpers(source, MINIMAL_NAME, helpers)

    assert record_of(sidecar, "scale").default == 3.0
    assert [helper.name for helper in sidecar.helpers] == [
        "base",
        "my__steps",
        "shared",
    ]
