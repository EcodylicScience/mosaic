"""``Params``, the base of every parameter model, and how a model is hashed.

Overrides, composition from config groups, the hash of a model against the hash
of its dump, and the fields ``HASH_EXCLUDE`` keeps out of a run's identity.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Annotated

import pytest
from pydantic import BaseModel as _PydanticBaseModel
from pydantic import Field, ValidationError

from mosaic.behavior.feature_library.classifier_common import ThresholdsArtifact
from mosaic.behavior.feature_library.types import InterpolationConfig, SamplingConfig
from mosaic.core.params import (
    HASH_EXCLUDE,
    IDENTITY_TERM,
    NestedParams,
    Params,
    declared_field_names,
    has_fields,
)
from mosaic.core.pipeline._loaders import LoadSpec, NpzLoadSpec, ParquetLoadSpec
from mosaic.core.pipeline.types.labels import (
    GroundTruthLabelsSource,
    LabelsSourceSpec,
)
from mosaic.core.pipeline.types.results import ResultColumn
from tests.helpers import narrowed_params, run_id_digest


# --- Params base ---


def test_params_extra_forbid() -> None:
    with pytest.raises(ValidationError):
        Params(bogus="x")


def test_from_overrides_empty() -> None:
    p = Params.from_overrides(None)
    p2 = Params.from_overrides({})
    assert p == p2


class _InnerModel(_PydanticBaseModel):
    a: int = 1
    b: int = 2


class _ParamsWithNested(Params):
    nested: _InnerModel = Field(default_factory=_InnerModel)


def test_from_overrides_partial_basemodel_merge() -> None:
    p = _ParamsWithNested.from_overrides({"nested": {"a": 99}})
    assert p.nested.a == 99
    assert p.nested.b == 2


def test_from_overrides_full_basemodel_override() -> None:
    p = _ParamsWithNested.from_overrides({"nested": {"a": 10, "b": 20}})
    assert p.nested.a == 10
    assert p.nested.b == 20


class _ParamsWithLabels(Params):
    labels: LabelsSourceSpec = Field(default_factory=GroundTruthLabelsSource)


class _ParamsWithLoad(Params):
    load: LoadSpec = Field(default_factory=lambda: NpzLoadSpec(key="labels"))


class _ParamsWithThresholds(Params):
    thresholds: ThresholdsArtifact | Mapping[int, float] | None = Field(
        default_factory=ThresholdsArtifact
    )


def test_from_overrides_validates_a_union_field_override_as_given() -> None:
    p = _ParamsWithLabels.from_overrides(
        {"labels": {"feature": "global-kmeans", "column": "cluster"}}
    )
    assert isinstance(p.labels, ResultColumn)
    assert p.labels.feature == "global-kmeans"
    assert p.labels.column == "cluster"


@pytest.mark.parametrize(
    "labels",
    [
        ResultColumn(feature="global-kmeans", column="cluster"),
        GroundTruthLabelsSource(kind="behavior"),
    ],
)
def test_from_overrides_round_trips_each_member_of_a_union_field(
    labels: ResultColumn | GroundTruthLabelsSource,
) -> None:
    p = _ParamsWithLabels(labels=labels)
    assert _ParamsWithLabels.from_overrides(p.model_dump()) == p


def test_from_overrides_switches_the_kind_of_a_load_spec_field() -> None:
    p = _ParamsWithLoad.from_overrides({"load": {"kind": "parquet"}})
    assert isinstance(p.load, ParquetLoadSpec)


def test_from_overrides_validates_a_mapping_beside_a_model_as_given() -> None:
    p = _ParamsWithThresholds.from_overrides({"thresholds": {1: 0.5}})
    assert p.thresholds == {1: 0.5}


# --- Composition ---


class _ComposedParams(Params):
    interpolation: InterpolationConfig = Field(default_factory=InterpolationConfig)
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)


def test_group_constraints() -> None:
    with pytest.raises(ValidationError):
        _ComposedParams(interpolation=InterpolationConfig(linear_interp_limit=0))
    with pytest.raises(ValidationError):
        _ComposedParams(interpolation=InterpolationConfig(max_missing_fraction=1.5))
    with pytest.raises(ValidationError):
        _ComposedParams(sampling=SamplingConfig(smooth_win=-1))


# --- Hashing and serializing a model ---


def test_hash_params_with_model() -> None:
    from mosaic.core.pipeline._utils import hash_params as _hash_params

    p = Params()
    d = p.model_dump()
    assert _hash_params(p) == _hash_params(d)


def test_hash_params_deterministic() -> None:
    from mosaic.core.pipeline._utils import hash_params as _hash_params

    p = _ComposedParams()
    assert _hash_params(p) == _hash_params(p)


def test_json_ready_with_model() -> None:
    from mosaic.core.pipeline._utils import json_ready as _json_ready

    p = Params()
    result = _json_ready(p)
    assert isinstance(result, dict)
    json.dumps(result)


# --- Hash stability across dict/model ---


def test_hash_stability_all_converted_features() -> None:
    """Verify that Params model produces the same hash as the equivalent dict."""
    from mosaic.behavior.feature_library.registry import FEATURES
    from mosaic.core.pipeline._utils import hash_params as _hash_params

    for name, cls in FEATURES.items():
        params_cls = getattr(cls, "Params", None)
        if params_cls is None:
            continue
        try:
            model = params_cls()
        except ValidationError:
            # Some Params have required fields (e.g. GlobalKMeansClustering.Params.artifact)
            continue
        as_dict = model.model_dump()
        assert _hash_params(model) == _hash_params(as_dict), (
            f"{name}: hash mismatch between model and dict"
        )


# --- HASH_EXCLUDE / identity_dump (run_id hash exclusion) ---


class _ThroughputParams(Params):
    """Params with a hash-excluded throughput knob alongside a real field."""

    real_field: int = 1
    batch_size: Annotated[int, HASH_EXCLUDE] = 4


def test_identity_dump_drops_marked_field_but_model_dump_keeps_it() -> None:
    p = _ThroughputParams(batch_size=8)
    # Excluded from the identity dump (run_id hash input)...
    assert "batch_size" not in p.identity_dump()
    assert "real_field" in p.identity_dump()
    # ...but still present in the full dump (params.json + worker propagation).
    assert p.model_dump()["batch_size"] == 8


def test_identity_dump_equals_model_dump_when_nothing_marked() -> None:
    """Backward-compat: unmarked Params hash exactly as before."""

    class _Plain(Params):
        a: int = 1
        b: str = "x"

    assert _Plain().identity_dump() == _Plain().model_dump()


def test_hash_excluded_field_does_not_change_run_id() -> None:
    assert run_id_digest(_ThroughputParams(batch_size=4)) == run_id_digest(
        _ThroughputParams(batch_size=8)
    )


def test_real_field_still_changes_run_id() -> None:
    assert run_id_digest(_ThroughputParams(real_field=1)) != run_id_digest(
        _ThroughputParams(real_field=2)
    )


# --- IDENTITY_TERM: a field the op's payload function adds back ---


class _TermParams(Params):
    """Params with an identity term and a throughput knob beside a real field."""

    real_field: int = 1
    term: Annotated[int, IDENTITY_TERM] = 0
    knob: Annotated[int, HASH_EXCLUDE] = 1


def test_identity_dump_drops_an_identity_term_and_model_dump_keeps_it() -> None:
    params = _TermParams(term=3)
    assert params.identity_dump() == {"real_field": 1}
    assert params.model_dump()["term"] == 3


def test_an_identity_term_publishes_its_own_schema_key() -> None:
    properties = _TermParams.model_json_schema()["properties"]
    assert properties["term"]["x-mosaic-identity-term"] is True
    assert "x-mosaic-hash-exclude" not in properties["term"]
    assert properties["knob"]["x-mosaic-hash-exclude"] is True
    assert "x-mosaic-identity-term" not in properties["knob"]


# --- drop_at_default ---


class _DefaultedParams(Params):
    """Params with a plain default, a factory default and a default of None."""

    mode: str = "a"
    items: list[str] = Field(default_factory=list)
    limit: int | None = None
    other: int = 3


def test_drop_at_default_drops_each_named_field_that_holds_its_default() -> None:
    params = _DefaultedParams()
    dumped = params.drop_at_default(params.identity_dump(), ("mode", "items", "limit"))
    assert dumped == {"other": 3}


def test_drop_at_default_keeps_a_named_field_that_was_set() -> None:
    params = _DefaultedParams(mode="b", items=["x"], limit=2)
    dumped = params.drop_at_default(params.identity_dump(), ("mode", "items", "limit"))
    assert dumped == {"mode": "b", "items": ["x"], "limit": 2, "other": 3}


def test_drop_at_default_leaves_a_field_it_is_not_asked_about() -> None:
    params = _DefaultedParams()
    assert params.drop_at_default(params.identity_dump(), ("mode",))["other"] == 3


def test_drop_at_default_returns_a_copy_and_leaves_the_dump_alone() -> None:
    params = _DefaultedParams()
    dumped = params.identity_dump()
    _ = params.drop_at_default(dumped, ("mode",))
    assert "mode" in dumped


def test_drop_at_default_tolerates_a_field_already_out_of_the_dump() -> None:
    class _Excluding(Params):
        knob: Annotated[int, HASH_EXCLUDE] = 1

    params = _Excluding()
    assert params.drop_at_default(params.identity_dump(), ("knob",)) == {}


# --- NestedParams: a nested model that names its own identity ---


class _Nested(NestedParams):
    kept: int = 1
    dropped: int | None = None

    def identity_dump(self) -> dict[str, object]:
        dumped = self.model_dump()
        if self.dropped is None:
            del dumped["dropped"]
        return dumped


class _HoldsNested(Params):
    nested: _Nested = Field(default_factory=_Nested)
    optional: _Nested | None = None


def test_identity_dump_asks_a_nested_model_for_its_own_dump() -> None:
    params = _HoldsNested(optional=_Nested(kept=2))
    assert params.identity_dump() == {"nested": {"kept": 1}, "optional": {"kept": 2}}
    assert params.model_dump()["nested"] == {"kept": 1, "dropped": None}


def test_a_nested_model_field_left_at_none_dumps_as_none() -> None:
    assert _HoldsNested().identity_dump()["optional"] is None


def test_a_nested_model_dumps_whole_by_default() -> None:
    class _Plain(NestedParams):
        a: int = 1
        b: int | None = None

    assert _Plain().identity_dump() == {"a": 1, "b": None}


def test_a_narrowed_model_still_names_the_fields_its_base_declares() -> None:
    from mosaic.tracking.ops.train import PointTrainParams, PoseTrainParams

    narrowed = narrowed_params(PointTrainParams, {"loc", "data"})

    assert "loc" not in narrowed.model_fields
    declared = declared_field_names(narrowed)
    assert {"loc", "data", "backend"} <= declared
    assert set(PoseTrainParams.model_fields) <= declared
    assert declared == declared_field_names(PointTrainParams)


def test_has_fields_reads_the_class_of_an_instance_and_the_narrowed_model() -> None:
    class _Two(Params):
        a: int = 1
        b: int = 2

    narrowed = narrowed_params(_Two, {"b"})

    assert has_fields(_Two, "a", "b")
    assert has_fields(_Two(), "a", "b")
    assert has_fields(narrowed, "a")
    assert has_fields(narrowed(), "a")
    assert not has_fields(narrowed, "a", "b")
    assert not has_fields(narrowed(), "b")
    assert has_fields(narrowed)
