"""``SET_ONLY_TERMS`` names every term that a tracks recipe records only when it is set.

A recipe is compared with that of a later version of its op, and a param that only the
later one records is no difference. A term that is recorded only when it is set is one:
absent, it says that the run left it unset. A producer that gained such a term without
declaring it would pass for the same recipe when it is set.

Each producer that reads media builds its payload with its own function, once with
nothing set and once for each other value of each field that names a run. A term that
one of those payloads has and another lacks is recorded only when it is set. The values
come from the field's type, and ``_VALUES`` gives those of a field that refuses them.
"""

from __future__ import annotations

import types
from collections.abc import Callable, Iterator, Mapping
from typing import Annotated, Final, Literal, TypeAliasType, Union, get_args, get_origin

import pytest
from pydantic import ValidationError

from mosaic.core.json_value import JsonValue
from mosaic.core.narrowing import is_str_mapping
from mosaic.core.params import IDENTITY_TERM, HashExclude
from mosaic.core.pipeline.media_input import MediaInputParams, media_identity_terms
from mosaic.core.pipeline.ops import OPS
from mosaic.core.pipeline.tracking_roots import TRACKING_ROOTS, reads_media
from mosaic.core.pipeline.tracks_identity import SET_ONLY_TERMS
from mosaic.tracking import register_ops
from tests.helpers import MEDIA_PRODUCERS, media_params, media_payload

register_ops()

_VALUES: Final[Mapping[tuple[str, str], Mapping[str, JsonValue]]] = {
    ("sleap", "max_tracks"): {"max_tracks": 2, "candidates_method": "local_queues"},
    ("sleap", "precision"): {"precision": "fp16", "runtime": "tensorrt"},
    ("ultralytics", "tracker_overrides"): {"tracker_overrides": {"track_buffer": 7}},
}
"""What sets a field that no value of its type sets alone, by producer and field."""

type _Make = Callable[[Mapping[str, JsonValue]], MediaInputParams]
type _Build = Callable[[MediaInputParams], dict[str, object]]
type _Term = tuple[str, ...]


def _values_of(annotation: object) -> Iterator[JsonValue]:
    """Yield values of the type *annotation*, none for a type that is not listed."""
    origin, arguments = get_origin(annotation), get_args(annotation)
    if isinstance(annotation, TypeAliasType):
        yield from _values_of(annotation.__value__)
    elif origin is Annotated:
        yield from _values_of(arguments[0])
    elif origin is Literal:
        yield from arguments
    elif origin in (Union, types.UnionType):
        for member in arguments:
            yield from _values_of(member)
    elif origin is list:
        yield [1]
        yield ["other"]
    elif origin is tuple:
        yield [1, 2]
    elif origin is dict:
        yield {"example": 1}
    elif annotation is bool:
        yield from (True, False)
    elif annotation is int:
        yield from (0, 1, 2)
    elif annotation is float:
        yield from (0.0, 0.5, 2.0)
    elif annotation is str:
        yield from ("", "other")
    elif annotation is type(None):
        yield None


def _changed(kind: str, make: _Make) -> Iterator[MediaInputParams]:
    """Yield the params of *kind* with each field that names a run set otherwise."""
    unset = make({})
    for name, info in type(unset).model_fields.items():
        if any(isinstance(marker, HashExclude) for marker in info.metadata):
            continue
        listed = _VALUES.get((kind, name))
        candidates = (
            [{name: value} for value in _values_of(info.annotation)]
            if listed is None
            else [listed]
        )
        default: object = getattr(unset, name)
        found = False
        for values in candidates:
            try:
                params = make(values)
            except ValidationError:
                continue
            if getattr(params, name) != default:
                found = True
                yield params
        assert found, f"no value here changes {name} of {kind}; give one in _VALUES"


def _names(payload: Mapping[str, object]) -> set[_Term]:
    """Return each term of *payload*, and each op param below its ``params``."""
    names: set[_Term] = {(name,) for name in payload}
    nested = payload.get("params")
    if is_str_mapping(nested):
        names |= {("params", name) for name in nested}
    return names


def _set_only(kind: str, make: _Make, build: _Build) -> set[_Term]:
    """Return the terms that some payloads of *kind* have and others lack."""
    found = [_names(build(params)) for params in (make({}), *_changed(kind, make))]
    return found[0].union(*found) - found[0].intersection(*found)


def _maker(kind: str) -> _Make:
    def make(values: Mapping[str, JsonValue]) -> MediaInputParams:
        return media_params(kind, values)

    return make


def test_every_producer_that_reads_media_is_checked() -> None:
    assert set(MEDIA_PRODUCERS) == {key for key in TRACKING_ROOTS if reads_media(key)}


@pytest.mark.parametrize("kind", MEDIA_PRODUCERS)
def test_the_checked_params_are_those_of_the_op(kind: str) -> None:
    assert type(media_params(kind)) is OPS[kind].Params


@pytest.mark.parametrize("kind", MEDIA_PRODUCERS)
def test_the_terms_recorded_only_when_set_are_the_declared_ones(kind: str) -> None:
    found = _set_only(kind, _maker(kind), media_payload)

    assert found == {(term,) for term in SET_ONLY_TERMS}, (
        f"{kind} records {sorted(found)} only when they are set. Record each such term "
        "beside the params and name it in tracks_identity.SET_ONLY_TERMS."
    )


class _WithTerm(MediaInputParams):
    """A producer whose payload function adds a term of its own when it is set."""

    threshold: int = 1
    region: Annotated[str, IDENTITY_TERM] = ""


def _adds_a_term(params: MediaInputParams) -> dict[str, object]:
    assert isinstance(params, _WithTerm)
    region = {"region": params.region} if params.region else {}
    return {**params.identity_dump(), **region, **media_identity_terms(params)}


def _drops_a_default(params: MediaInputParams) -> dict[str, object]:
    kept = params.model_dump(exclude_defaults=True, include={"threshold"})
    return {"params": kept, **media_identity_terms(params)}


@pytest.mark.parametrize(
    ("build", "term"),
    [(_adds_a_term, ("region",)), (_drops_a_default, ("params", "threshold"))],
    ids=["added", "dropped"],
)
def test_an_undeclared_term_is_found(build: _Build, term: _Term) -> None:
    found = _set_only("sample", _WithTerm.model_validate, build)

    assert found - {(name,) for name in SET_ONLY_TERMS} == {term}
