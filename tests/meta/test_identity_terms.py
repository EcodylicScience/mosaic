"""``HASH_EXCLUDE`` marks throughput settings, and ``IDENTITY_TERM`` marks the rest.

Two kinds of field are absent from ``identity_dump()``. A throughput setting
leaves a run's name alone. A field whose term the op's payload function adds
names the run, and only the way it enters differs. The two markers keep the
kinds apart, and these tests keep each field on the right marker:

- A payload function reads no ``HASH_EXCLUDE`` field of the parameter model it
  takes. Such a read would name a run by a setting that is documented to leave
  the name alone.
- Every ``IDENTITY_TERM`` field is read by some payload function. A field marked
  that way and read by none would leave the run's name altogether.

A payload function is a function whose name says it builds a payload, identity
terms or settings, and that takes a parameter annotated with a ``Params`` model.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Annotated

import pytest

from mosaic.core.params import (
    HASH_EXCLUDE,
    IDENTITY_TERM,
    HashExclude,
    IdentityTerm,
    Params,
)
from mosaic.tracking import register_ops
from tests.helpers import SOURCE_ROOT, is_third_party_source, params_models, source_tree

# The op registry fills on an explicit call, not on importing the package.
register_ops()
PARAMS_MODELS = params_models()

PAYLOAD_FUNCTION_NAME = re.compile(r"payload|identity|terms|^[a-z]+_settings$")
"""The names of the functions that build what a run identifier is hashed from.

``settings`` counts only as the one word before it, as in ``sleap_settings``. A
longer name such as ``_refuse_untrainable_settings`` checks a model and names no run.
"""


def marked_fields(model: type[Params], marker: type) -> frozenset[str]:
    """Return the fields of *model* that carry a *marker*."""
    return frozenset(
        name
        for name in model.model_fields
        if any(isinstance(entry, marker) for entry in model.model_fields[name].metadata)
    )


def models_by_name() -> dict[str, type[Params]]:
    """Return each shipped ``Params`` model that no other model shares a name with."""
    named: dict[str, list[type[Params]]] = {}
    for model in PARAMS_MODELS.values():
        named.setdefault(model.__name__, []).append(model)
    return {name: models[0] for name, models in named.items() if len(models) == 1}


@dataclass(frozen=True)
class PayloadFunction:
    """A function that builds an identity payload from a parameter model.

    Attributes:
        label: The file and function, for a failure to name.
        model: The model the function's parameter is annotated with.
        reads: The attributes the body reads off that parameter, and the string
            keys of its dict literals.
    """

    label: str
    model: type[Params]
    reads: frozenset[str]


def annotated_model(
    annotation: ast.expr | None, models: dict[str, type[Params]]
) -> type[Params] | None:
    """Return the model that *annotation* names, or ``None`` when it names none."""
    if annotation is None:
        return None
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        annotation = ast.parse(annotation.value, mode="eval").body
    for node in ast.walk(annotation):
        if isinstance(node, ast.Name) and node.id in models:
            return models[node.id]
    return None


def reads_of(
    function: ast.FunctionDef | ast.AsyncFunctionDef, parameter: str
) -> set[str]:
    """Return what *function* reads off *parameter*, and the keys of its dict literals."""
    reads: set[str] = set()
    for node in ast.walk(function):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == parameter
        ):
            reads.add(node.attr)
        if isinstance(node, ast.Dict):
            reads.update(
                key.value
                for key in node.keys
                if isinstance(key, ast.Constant) and isinstance(key.value, str)
            )
    return reads


def payload_functions_in(
    tree: ast.Module, label: str, models: dict[str, type[Params]]
) -> Iterator[PayloadFunction]:
    """Yield each payload function in *tree*, one per annotated model parameter."""
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not PAYLOAD_FUNCTION_NAME.search(node.name):
            continue
        for argument in (
            *node.args.posonlyargs,
            *node.args.args,
            *node.args.kwonlyargs,
        ):
            model = annotated_model(argument.annotation, models)
            if model is None:
                continue
            yield PayloadFunction(
                label=f"{label}:{node.name}",
                model=model,
                reads=frozenset(reads_of(node, argument.arg)),
            )


def shipped_payload_functions() -> list[PayloadFunction]:
    """Return every payload function under ``src/mosaic``.

    The walk skips the installed packages of an external environment's virtualenv,
    which are not mosaic's source.
    """
    models = models_by_name()
    found: list[PayloadFunction] = []
    for path in sorted(SOURCE_ROOT.rglob("*.py")):
        if is_third_party_source(path, SOURCE_ROOT):
            continue
        label = str(path.relative_to(SOURCE_ROOT))
        found.extend(payload_functions_in(source_tree(path), label, models))
    return found


PAYLOAD_FUNCTIONS = shipped_payload_functions()


def test_the_scan_finds_the_payload_functions_of_each_family() -> None:
    names = {function.label.split(":")[1] for function in PAYLOAD_FUNCTIONS}
    canary = (
        "the scan found no payload function of one family, so the guards below "
        "agree with themselves over an empty set."
    )
    assert {
        "frames_identity_payload",
        "media_identity_terms",
        "sleap_settings",
    } <= names, canary


@pytest.mark.parametrize(
    "function",
    PAYLOAD_FUNCTIONS,
    ids=[function.label for function in PAYLOAD_FUNCTIONS],
)
def test_no_payload_function_reads_a_hash_exclude_field(
    function: PayloadFunction,
) -> None:
    leaked = function.reads & marked_fields(function.model, HashExclude)
    assert not leaked, (
        f"{function.label} reads {sorted(leaked)}, which {function.model.__name__} "
        f"marks HASH_EXCLUDE, so a run's name would follow a setting documented to "
        f"leave it alone. Mark the field IDENTITY_TERM if it names the run."
    )


def test_a_payload_function_reading_a_hash_exclude_field_is_found() -> None:
    class Sample(Params):
        knob: Annotated[int, HASH_EXCLUDE] = 1
        term: Annotated[int, IDENTITY_TERM] = 0

    source = (
        "def sample_identity_payload(params: Sample) -> dict[str, object]:\n"
        "    return {'knob': params.knob, 'term': params.term}\n"
    )
    [function] = payload_functions_in(ast.parse(source), "sample", {"Sample": Sample})
    assert function.reads & marked_fields(Sample, HashExclude) == {"knob"}
    assert function.reads & marked_fields(Sample, IdentityTerm) == {"term"}


IDENTITY_TERM_FIELDS = sorted(
    (model.__qualname__, name)
    for model in PARAMS_MODELS.values()
    for name in marked_fields(model, IdentityTerm)
)


def test_the_models_carry_identity_terms() -> None:
    canary = "no model marks an IDENTITY_TERM, so the guard below checks nothing."
    assert {"revision", "frames", "exclude", "exclude_spacing", "media"} <= {
        name for _, name in IDENTITY_TERM_FIELDS
    }, canary


@pytest.mark.parametrize(
    ("model_name", "field"),
    IDENTITY_TERM_FIELDS,
    ids=[f"{model}.{field}" for model, field in IDENTITY_TERM_FIELDS],
)
def test_every_identity_term_is_read_by_a_payload_function(
    model_name: str, field: str
) -> None:
    model = PARAMS_MODELS[model_name]
    readers = [
        function.label
        for function in PAYLOAD_FUNCTIONS
        if issubclass(model, function.model) and field in function.reads
    ]
    assert readers, (
        f"{model_name}.{field} is an IDENTITY_TERM and no payload function reads it, "
        f"so identity_dump() leaves it out and nothing adds it back."
    )
