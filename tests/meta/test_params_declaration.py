"""Every parameter field declares itself, and every declared fact reaches the schema.

Two states are separable at the schema and each has its own ratchet. A field
with no ``Declared`` publishes no description key and sits in
``ALLOWED_MISSING_DESCRIPTION``, bounded by ``ALLOWLIST_CEILING``. A field
declared ``Declared(NEEDS_DESCRIPTION)`` publishes an empty one. Declaring a
field and describing it are separate pieces of work, so
``UNDOCUMENTED_CEILING`` bounds the two states together: moving a field between
them leaves it flat and only writing prose brings it down. Both ceilings only
ever come down, which is what stops either state from being reached by adding a
line. A client drawing a form from the schema has no other source for a
control's explanation.

``ALLOWED_FIELD_DESCRIPTION`` is the second ratchet, over the forbidden
spelling.
``Field(description=...)`` overrides a ``Declared`` silently, in either
declaration order, and the resulting property still carries a description -- so
the prose guard passes while the ``Declared`` is dead. ``FieldInfo.description
is None`` is the signal that separates the two. ``FIELD_DESCRIPTION_CEILING``
bounds that allowlist as ``ALLOWLIST_CEILING`` bounds the first. Unbounded, the
one-line repair in front of whoever writes the spelling is to list the field.
Its prose then survives and its unit, its hash-exclude flag and its unwired
record do not, and the unit guard stops seeing it.

The prose guard reads ``model_json_schema()`` rather than ``FieldInfo.metadata``.
A constraint reached through a reusable ``Annotated`` alias lives inside that
alias's own annotation, so the outer field reports an empty ``metadata`` while
its ``minimum`` and ``maximum`` do appear in the schema.
``test_hash_exclude_agrees_between_metadata_and_schema`` reads both on purpose:
their disagreement is what would let ``identity_dump()`` and the published schema
describe different sets of fields.

**Every field has a descriptive name.** A field's label is
``Declared(..., descriptive_name=...)``, published as
``x-mosaic-descriptive-name``, and every field of ``DECLARED_MODELS`` publishes
one. So does every field of a model in the ``$defs`` of a params schema, which
reaches a model that is not a ``DeclaredModel``, except the models that
``UNLABELED_DEF_MODELS`` names with a reason. Labels are held to a form, and one
field name has one label across all models unless ``NAMES_WITH_SEVERAL_LABELS``
says why not. A ``Params`` model's focus list is short and names fields that
reach something.
Each of these checks is a function over a mapping of models, and each is also
run on sample models, because the shipped models alone cannot show that a rule
refuses anything.

**Coverage is the import list.** ``Params.__subclasses__()`` sees a class only
once its module has been imported, so the models enumerated here are the two
registries plus ``UNREGISTERED_PARAMS_MODULES``.
:func:`test_the_import_list_reaches_every_declared_params_model` reads
``src/mosaic`` as source and names any module that list stops reaching, which
is the one gap no other guard here can report: an unimported model is invisible
to
every walk over ``__subclasses__()``. The two modules a name match suggests it
misses, ``feature_library.external.kpms_server`` and
``pose_training.localizer_model``, declare no ``Params`` subclass at all.

**Reached by subclass, not by annotation.** ``DECLARED_MODELS`` holds every
``DeclaredModel`` in the tree, and every guard reads it or the
``NON_PARAMS_DECLARED_MODELS`` half of it -- the prose home, the repeated
``Declared``, the unit rule, the ``HASH_EXCLUDE`` agreement, the description.
Following field annotations out from a ``Params`` model reaches fewer: not a
model no annotation names, which is how ``ResultColumn`` and
``FeatureLabelsSource`` each shipped a defect through a sweep that had just
repaired their siblings.

**Two tiers, two bars.** The description guard is the one place they differ.
``UNDOCUMENTED_CEILING`` counts over ``PARAMS_MODELS``, so a
``Declared(NEEDS_DESCRIPTION)`` placeholder there is a tracked debt; on a
``NON_PARAMS_DECLARED_MODELS`` entry nothing would count it, so a placeholder
is refused outright. The ``HASH_EXCLUDE`` guard splits the same way for its own
reason: a top-level marker must agree with the schema, and a nested one is
refused, because ``identity_dump()`` pops top-level names only.

"""

from __future__ import annotations

import ast
import importlib
import re
import types
from collections import Counter
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import (
    Annotated,
    ClassVar,
    Literal,
    TypeAliasType,
    Union,
    get_args,
    get_origin,
)

import mosaic
import pytest
from pydantic import BaseModel, Field

from mosaic.behavior.feature_library.registry import FEATURES
from mosaic.core.params import (
    HASH_EXCLUDE,
    NEEDS_DESCRIPTION,
    Declared,
    DeclaredModel,
    HashExclude,
    IdentityTerm,
    KeypointKind,
    Params,
    own_declaration,
)
from mosaic.core.pipeline._utils import hash_params
from mosaic.core.pipeline.graph import compact_params_schema
from mosaic.core.pipeline.ops import OPS
from mosaic.core.strict_model import StrictModel
from mosaic.tracking import register_ops
from tests.helpers import (
    is_third_party_source,
    params_models,
    runs_in_an_external_environment,
    source_tree,
)

UNREGISTERED_PARAMS_MODULES: tuple[str, ...] = (
    "mosaic.behavior.feature_library.feature_template__global",
    "mosaic.behavior.feature_library.feature_template__per_sequence",
    "mosaic.behavior.label_library",
    "mosaic.behavior.label_library.custom_label_template",
    "mosaic.behavior.label_library.label_converter_template",
    "mosaic.core.annotations.bbox",
    "mosaic.core.media.preprocess.crop",
    "mosaic.core.media.preprocess.frames",
    "mosaic.core.media.preprocess.mask",
    "mosaic.core.media.preprocess.registry",
    "mosaic.core.media.preprocess.steps",
    "mosaic.core.track_library.track_converter_template",
)
"""Modules holding a ``Params`` subclass that neither registry reaches.

The label and track converters reach users through the converter CLIs and hash
through the same ``identity_dump()``. The ``*_template`` modules are the classes
a person copies to add a converter or a feature, which is where an undescribed
field propagates from. The media steps are parameter models in a list on the
pre-processing op, and each step's fields are published to a client as that
list's items. :func:`test_no_listed_module_declares_a_registered_params_model`
fails on an entry whose module declares the model of a registered op or feature.
"""

# The op registry fills on an explicit call rather than on importing the
# package, so the op params models are unreachable without it.
register_ops()
for module_name in UNREGISTERED_PARAMS_MODULES:
    _ = importlib.import_module(module_name)


PARAMS_MODELS = params_models()
MODEL_NAMES = sorted(PARAMS_MODELS)


def subclasses_in_the_tree(base: type[StrictModel]) -> dict[str, type[StrictModel]]:
    """Every shipped subclass of *base*, transitively, *base* included.

    ``__subclasses__()`` rather than a registry or a field walk, because the
    guards reading this ask about models those would not have reached: one that
    picked the wrong base, or one reachable through no field annotation at all.
    ``ResultColumn`` and ``FeatureLabelsSource`` were each the second of those.

    Keyed by module and qualified name together. The qualified name alone is
    unique -- it is what tells 48 models named ``Params`` apart, each named for
    the feature nesting it -- but a failure reports its key, and a bare
    ``KpmsFeature.Params`` does not say which file to open. Test fixtures are
    left out by module.
    """
    found: dict[str, type[StrictModel]] = {}
    seen: set[type[StrictModel]] = set()
    pending: list[type[StrictModel]] = [base]
    while pending:
        model = pending.pop()
        if model in seen:
            continue
        seen.add(model)
        pending.extend(model.__subclasses__())
        if model.__module__.startswith("mosaic."):
            found[f"{model.__module__}.{model.__qualname__}"] = model
    return found


DECLARED_MODELS = subclasses_in_the_tree(DeclaredModel)
DECLARED_MODEL_NAMES = sorted(DECLARED_MODELS)
"""Every model that takes ``DeclaredModel``'s hooks, however it is reached.

By subclass, because no narrower rule reaches them all. Following annotations
out from a ``Params`` field misses a model nothing annotates, and that is not a
corner: ``ResultColumn`` published a hand-written ``Attributes:`` block long
after the sweep that removed the others, and ``FeatureLabelsSource`` shipped a
blank control beside the labelled one its sibling declares.
"""


NON_PARAMS_DECLARED_MODELS = {
    name: model
    for name, model in DECLARED_MODELS.items()
    if not issubclass(model, Params)
}
NON_PARAMS_DECLARED_NAMES = sorted(NON_PARAMS_DECLARED_MODELS)
"""The declaring models that are not parameter models.

The two tiers meet a description bar of different strictness, and the split is
not style: :data:`UNDOCUMENTED_CEILING` counts over ``PARAMS_MODELS`` alone, so
a
``Declared(NEEDS_DESCRIPTION)`` placeholder is a tracked debt on a ``Params``
model and an untracked one anywhere else. These are refused a placeholder
outright.
"""


ALLOWLISTED_MODELS: dict[str, type[StrictModel]] = {
    **PARAMS_MODELS,
    **DECLARED_MODELS,
}
"""Every key space an allowlist entry can be written in, for resolving one.

The two allowlists are keyed by whatever their guard calls a model, and those
guards read different collections: ``ALLOWED_MISSING_DESCRIPTION`` by qualified
name out of ``PARAMS_MODELS``, ``ALLOWED_FIELD_DESCRIPTION`` by module and
qualified name out of ``DECLARED_MODELS``. The two shapes cannot collide, since
only the second carries a module prefix.
"""

PACKAGE_ROOT = Path(mosaic.__file__ or "").resolve().parent

NOT_PARAMS_BASES: frozenset[str] = frozenset({"NestedParams"})
"""Bases whose names end in ``Params`` and that are not ``Params`` subclasses.

``NestedParams`` is the base of a model a ``Params`` field holds, such as a
labels source. Its fields reach a client through that field.
"""

PARAMS_MODULE_EXEMPTIONS: tuple[tuple[str, str], ...] = ()
"""Modules declaring a ``Params`` subclass that ``PARAMS_MODELS`` may skip,
each with the reason its fields reach no client. Empty: every module under
``src/mosaic`` that declares one is imported by a registry or by
``UNREGISTERED_PARAMS_MODULES``."""

ALLOWLIST_CEILING = 0
"""Zero, and only ever lowered. Every parameter field mosaic ships declares a
description. An entry here would be a field without one."""

# Both ceilings reached zero together. This one was raised exactly once, from
# 488, when the label strict_schema and two template verbose fields were found
# carrying descriptions no source supported: an honest placeholder counts here
# where a false description did not. All three are settled -- strict_schema
# is withdrawn, and the templates describe theirs -- so nothing is owed.
UNDOCUMENTED_CEILING = 0
"""Only ever lowered. Counts every field that publishes an empty description or none.

The sum of both states rather than the placeholder count alone, which is what
keeps it monotone through the bulk declaration: declaring an undeclared field
with :data:`NEEDS_DESCRIPTION` moves it between the two and leaves the sum flat,
and only writing prose brings it down.
"""

_PENDING_PROSE_NAMED = 10
"""How many pending fields a failure names, so hundreds cannot bury the fix."""

FIELD_DESCRIPTION_CEILING = 0
"""Zero, and only ever lowered. Every field mosaic ships states its prose in a
``Declared``, where the unit, the hash-exclude flag and the unwired record are
published beside it. Listing a field here keeps the prose and drops the rest."""

DESCRIPTIVE_NAME_KEY = "x-mosaic-descriptive-name"

_MISSING_LABELS_NAMED = 10
"""How many unlabeled fields a failure names, so thousands cannot bury the fix."""

_LABEL_WORDS = range(2, 6)
_LABEL_CHARACTERS = 40

NAMES_WITH_SEVERAL_LABELS: dict[str, str] = {
    "body_length": "Names an upstream run in scale-to-bl and adds a column in the idtracker converters.",
    "body_lengths": "Flags rows closer than the distance in one criterion, steps longer than it in the other.",
    "categories": "Values of a data column in the aggregates, scoring categories in a labels source.",
    "columns": "Derive-columns defines the columns it creates; every other model names existing ones.",
    "head": "A body part, a behavior of a multi-head classifier, a pose model's head or a network, by model.",
    "heads": "A list of published behavior heads in HiDRA, the layout of the outputs in the classifier.",
    "imgsz": "The size given to the network, or a value that infer-localizer only records.",
    "interpolation": "Resampling of a rotated image in the crops, filling of missing positions elsewhere.",
    "k": "Neighbors that place a new point in t-SNE, clusters in k-means.",
    "keypoints": "A mapping between two keypoint lists in the keypoint map, a selection of keypoints elsewhere.",
    "kind": "The format of a file, the type of a shape or the kind of labels, by model.",
    "method": "Each model chooses the method of a different computation.",
    "mode": "How columns combine, what kind of prediction is scored, or what table is written, by model.",
    "model": "A trained model to use, the start of a training, or a tracker's source of appearance.",
    "pose": "One pose of an annotation set in two operations, the keypoint columns of a table elsewhere.",
    "pose_head_index": "The head in pair-facing, the keypoint used as the position in pair-interaction-filter.",
    "radius": "The radius of a labeled point in one model, of a neighborhood of individuals in the other.",
    "source": "How body length is measured in body-length, a fixed tag of the source elsewhere.",
    "steps": "A list of image and frame operations in preprocess, how long training runs in the classifiers.",
    "strategy": "How templates are selected in one place, how several classes are fitted in the other.",
    "target": "The software a dataset is written for in one model, the use of a video in the other.",
    "threshold": "Applies to keypoint confidence, to a behavior probability or to any column value, by model.",
    "track_high_thresh": "Admits to the first matching pass, except in tracktrack, which matches lower ones there at a penalty.",
    "x_col": "An offset from the focal individual in neighbor-map, a position elsewhere.",
    "y_col": "An offset from the focal individual in neighbor-map, a position elsewhere.",
}
"""Field names that may carry different labels in different models, each with
the reason. An entry whose name has one label or none fails."""

_FOCUS_NAMES = 5

REF_SIBLING_REPAIR = (
    "{fields} render as a bare $ref, so check the declaration before assuming "
    "there is none: pydantic's handle_ref_overrides deletes a sibling key "
    "beside a $ref whose value equals the referenced schema's, so a Declared "
    "description character-identical to the referenced model's object "
    "description is dropped from the property outright. Reword one of the two "
    "-- a field description that restates its type's summary was saying "
    "nothing about the field anyway."
)
"""What to check first when a field that visibly declares prose fails a guard.

Read by :func:`missing_description_repair`, and so by both guards that report
an undescribed field, for the fields whose property is a ``$ref``. Nothing else
distinguishes the two causes at the schema: a field carrying no ``Declared``
and a field whose ``Declared`` collided with its type's docstring both publish
a property with no description key.

It replaces the "add a ``Declared``" advice for those fields rather than
following it, because for a ``$ref`` the likely repair is the opposite one --
the declaration is already written and one of the two strings has to move.
"""


def missing_description_repair(
    properties: dict[str, dict[str, object]], fields: list[str]
) -> str:
    """What to do about *fields*, which publish no description on that model.

    Splits on how the property renders, because the two shapes fail for
    different reasons and the wrong advice sends a reader to write a
    declaration that is already there.
    """
    by_ref = {field for field in fields if "$ref" in properties[field]}
    refs = sorted(by_ref)
    plain = [field for field in fields if field not in by_ref]
    parts: list[str] = []
    if plain:
        parts.append(f"Add a Declared(...) to the Annotated of {plain}.")
    if refs:
        parts.append(REF_SIBLING_REPAIR.format(fields=refs))
    return " ".join(parts)


ALLOWED_FIELD_DESCRIPTION: frozenset[tuple[str, str]] = frozenset()

ALLOWED_MISSING_DESCRIPTION: frozenset[tuple[str, str]] = frozenset()


def field_schemas(model: type[StrictModel]) -> dict[str, dict[str, object]]:
    """Return the property schema of each of *model*'s fields."""
    properties: dict[str, dict[str, object]] = model.model_json_schema()["properties"]
    return properties


def metadata_of(model: type[StrictModel], field: str) -> list[object]:
    """Return the ``Annotated`` metadata pydantic retained for *field*."""
    metadata: list[object] = model.model_fields[field].metadata
    return metadata


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_every_field_declares_a_description(model_name: str) -> None:
    """A field carries a ``Declared``, or it is on the shrinking allowlist.

    Presence of the description key is the question, not whether the prose is
    written: ``Declared(NEEDS_DESCRIPTION)`` publishes an empty one, which
    declares the field and hands the debt to
    :func:`test_the_undocumented_count_only_shrinks`. A field with no
    ``Declared`` at all publishes no key, and nothing else writes one --
    ``use_attribute_docstrings`` is off and
    :func:`test_no_field_states_its_prose_on_field` forbids the ``Field``
    spelling.

    The failure names its own repair through
    :func:`missing_description_repair`, which splits on how the property
    renders: one way to fail this while visibly carrying a ``Declared`` reaches
    only the fields typed as a model. See :data:`REF_SIBLING_REPAIR`.
    """
    model = PARAMS_MODELS[model_name]
    properties = field_schemas(model)
    undescribed = {
        field for field, spec in properties.items() if "description" not in spec
    }
    unlisted = sorted(
        field
        for field in undescribed
        if (model_name, field) not in ALLOWED_MISSING_DESCRIPTION
    )
    undeclared = (
        f"{model_name} declares no description for {unlisted}. "
        + missing_description_repair(properties, unlisted)
    )
    assert not unlisted, undeclared

    listed = {
        field
        for allowed_model, field in ALLOWED_MISSING_DESCRIPTION
        if allowed_model == model_name
    }
    stale = sorted(listed & set(field_schemas(model)) - undescribed)
    described = (
        f"{model_name} now describes {stale}. Remove those entries from "
        f"ALLOWED_MISSING_DESCRIPTION and lower ALLOWLIST_CEILING to match."
    )
    assert not stale, described


@pytest.mark.parametrize("model_name", DECLARED_MODEL_NAMES)
def test_no_field_states_its_prose_on_field(model_name: str) -> None:
    """``Declared`` is the one home for a description, at either depth.

    A ``description=`` on ``Field`` wins over a ``Declared`` in the same
    ``Annotated``, whichever order the two are written in, and the property still
    carries a description -- so the prose guard above cannot see it. A non-None
    ``FieldInfo.description`` is the precise signal.

    A nested config's fields render as controls the same way a top-level
    field's do. A ``Field`` description there loses the same three records.
    """
    model = DECLARED_MODELS[model_name]
    on_field = sorted(
        field
        for field, info in model.model_fields.items()
        if info.description is not None
        and (model_name, field) not in ALLOWED_FIELD_DESCRIPTION
    )
    misplaced = (
        f"{model_name} states prose on Field for {on_field}. Move it into a "
        f"Declared(...) and delete the description= argument."
    )
    assert not on_field, misplaced


@pytest.mark.parametrize("model_name", DECLARED_MODEL_NAMES)
def test_no_field_states_its_examples_on_field(model_name: str) -> None:
    """``Declared`` is the one home for examples, at either depth.

    A feature definition's sidecar records what ``Declared`` holds, so a
    definition that subclasses a model with ``Field(examples=...)`` is refused.
    """
    model = DECLARED_MODELS[model_name]
    on_field = sorted(
        field for field, info in model.model_fields.items() if info.examples is not None
    )
    assert not on_field, (
        f"{model_name} states examples on Field for {on_field}. Move them into "
        f"Declared(..., examples=[...])."
    )


@pytest.mark.parametrize("model_name", DECLARED_MODEL_NAMES)
def test_no_field_declares_two_descriptions(model_name: str) -> None:
    """Two ``Declared`` in one ``Annotated``: the last one wins, silently."""
    model = DECLARED_MODELS[model_name]
    doubled = sorted(
        field
        for field in model.model_fields
        if sum(isinstance(m, Declared) for m in metadata_of(model, field)) > 1
    )
    repeated = (
        f"{model_name} declares more than one Declared on {doubled}. Only the "
        f"last takes effect; state the prose once."
    )
    assert not doubled, repeated


@pytest.mark.parametrize("model_name", DECLARED_MODEL_NAMES)
def test_hash_exclude_agrees_between_metadata_and_schema(model_name: str) -> None:
    """The set ``identity_dump()`` strips is the set the schema publishes.

    ``identity_dump()`` reads ``FieldInfo.metadata`` and a client reads
    ``x-mosaic-hash-exclude`` and ``x-mosaic-identity-term``. A marker whose hook
    stopped being called would leave the two describing different fields, and
    only a client would notice.

    A nested config field carries no marker at all, a stronger bar than
    agreement. The marker's hook fires wherever the ``Annotated`` sits, and
    the key does appear under ``$defs``, while ``identity_dump()`` pops
    top-level names and never descends into a nested model. The schema then
    states the field sits outside run identity while the hash covers it. A
    throughput knob or an identity term belongs on the ``Params`` model, where
    the strip reaches it. No field carries both markers, since one says the run's
    name ignores the field and the other says it follows it.
    """
    model = DECLARED_MODELS[model_name]
    properties = field_schemas(model)
    marked: dict[str, set[str]] = {}
    for marker, key in (
        (HashExclude, "x-mosaic-hash-exclude"),
        (IdentityTerm, "x-mosaic-identity-term"),
    ):
        from_metadata = {
            field
            for field in model.model_fields
            if any(isinstance(m, marker) for m in metadata_of(model, field))
        }
        from_schema = {
            field for field, spec in properties.items() if spec.get(key) is True
        }
        disagreement = (
            f"{model_name} marks {sorted(from_metadata)} {marker.__name__} in "
            f"metadata but publishes {sorted(from_schema)} as {key} in the schema."
        )
        assert from_metadata == from_schema, disagreement
        marked[key] = from_metadata

    both = marked["x-mosaic-hash-exclude"] & marked["x-mosaic-identity-term"]
    assert not both, f"{model_name} marks {sorted(both)} with both markers."

    if issubclass(model, Params):
        return
    outside = marked["x-mosaic-hash-exclude"] | marked["x-mosaic-identity-term"]
    nested = (
        f"{model_name} is not a Params model and marks {sorted(outside)} "
        f"HASH_EXCLUDE or IDENTITY_TERM. identity_dump() strips top-level names "
        f"only. The hash still covers those fields while the schema says "
        f"otherwise. Move the field onto the Params model."
    )
    assert not outside, nested


def test_a_placeholder_declares_the_field_and_leaves_the_prose_empty() -> None:
    """The two states the guards above tell apart, pinned on a throwaway model.

    Everything here rests on a field with no ``Declared`` publishing no
    description key at all, while a placeholder publishes an empty one. Were
    pydantic to start emitting ``description`` for an undeclared field, or to
    drop an empty one, the declaration guard would silently stop guarding and
    the prose ceiling would silently stop counting.
    """

    class Sampled(Params):
        declared: Annotated[int, Declared("How many samples to take.")] = 1
        pending: Annotated[int, Declared(NEEDS_DESCRIPTION)] = 2
        bare: int = 3

    schemas = field_schemas(Sampled)
    assert schemas["declared"]["description"] == "How many samples to take."
    assert schemas["pending"]["description"] == NEEDS_DESCRIPTION
    assert "description" not in schemas["bare"], (
        "an undeclared field must publish no key, or the declaration guard "
        "cannot tell it from a placeholder"
    )


def test_the_attributes_section_states_only_what_was_declared() -> None:
    """Three ways the rendered section could state something false.

    Appending to ``cls.__doc__`` rather than ``cls.__dict__``'s entry would copy
    a parent's prose onto a child that declared none. Rendering a field left at
    ``NEEDS_DESCRIPTION`` would publish an attribute entry that says nothing.
    Synthesizing a summary for a class whose author wrote none would put words in
    their mouth, which is the reason ``gen_docs_reference.summary_line`` renders
    an empty cell instead.
    """

    class Documented(Params):
        """A model whose author wrote a summary."""

        stated: Annotated[int, Declared("How many.")] = 1
        owed: Annotated[int, Declared(NEEDS_DESCRIPTION)] = 2

    class Undocumented(Params):
        stated: Annotated[int, Declared("How many.")] = 1

    documented = Documented.__doc__ or ""
    assert documented.startswith("A model whose author wrote a summary.")
    assert "stated: How many." in documented
    assert "owed" not in documented, "a placeholder states nothing, so it is left out"

    undocumented = Undocumented.__dict__.get("__doc__") or ""
    assert undocumented.startswith("Attributes:"), (
        "a class that declared no docstring gets the section and no invented summary"
    )
    inherited = (Params.__doc__ or "").splitlines()[0]
    assert inherited, "read from Params so this cannot go stale against its docstring"
    assert inherited not in undocumented, (
        "the parent's prose must not be copied onto a child that declared none"
    )


def test_the_attributes_section_carries_a_declared_unit() -> None:
    """``x-mosaic-unit`` reaches a schema client; this is the same fact for a reader."""

    class Timed(Params):
        idle_timeout: Annotated[float, Declared("How long to wait.", unit="s")] = 900

    assert "idle_timeout: How long to wait. [s]" in (Timed.__doc__ or "")


def test_the_undocumented_count_only_shrinks() -> None:
    """A placeholder is a debt with a bound, never a resting state.

    ``Declared(NEEDS_DESCRIPTION)`` passes the declaration guard, so without this
    the cheapest way to satisfy that guard would be to declare every field and
    describe none -- a schema full of controls a client can label with nothing.

    Undeclared and placeholder fields are counted together because the bulk
    declaration moves fields from the first state to the second. Counting the
    second alone would make that ceiling climb, which is no ratchet at all.
    """
    undeclared: list[str] = []
    pending: list[str] = []
    for model_name, model in PARAMS_MODELS.items():
        for field, spec in field_schemas(model).items():
            if "description" not in spec:
                undeclared.append(f"{model_name}.{field}")
            elif spec["description"] == NEEDS_DESCRIPTION:
                pending.append(f"{model_name}.{field}")

    total = len(undeclared) + len(pending)
    named = ", ".join(sorted(pending)[:_PENDING_PROSE_NAMED])
    rest = len(pending) - _PENDING_PROSE_NAMED
    grown = (
        f"{len(undeclared)} fields declare no description and {len(pending)} "
        f"declare NEEDS_DESCRIPTION, {total} against a ceiling of "
        f"{UNDOCUMENTED_CEILING}. Placeholders: {named}"
        f"{f' and {rest} more' if rest > 0 else ''}. Write prose and lower "
        f"UNDOCUMENTED_CEILING to match."
    )
    assert total <= UNDOCUMENTED_CEILING, grown


def test_the_allowlist_only_shrinks() -> None:
    """Nothing may join either allowlist, and nothing may rot on either.

    A ceiling stops one added line from admitting what the guards above refuse:
    an undescribed field, or a field whose prose sits on ``Field``. Resolving
    each entry stops a renamed or deregistered field from sitting there forever,
    which the per-model staleness check cannot see: it intersects with the fields
    a model still has.
    """
    grown = (
        f"ALLOWED_MISSING_DESCRIPTION holds {len(ALLOWED_MISSING_DESCRIPTION)} "
        f"entries against a ceiling of {ALLOWLIST_CEILING}."
    )
    assert len(ALLOWED_MISSING_DESCRIPTION) <= ALLOWLIST_CEILING, grown

    spelled = (
        f"ALLOWED_FIELD_DESCRIPTION holds {len(ALLOWED_FIELD_DESCRIPTION)} "
        f"entries against a ceiling of {FIELD_DESCRIPTION_CEILING}. Move the "
        f"prose into a Declared(...) beside the Field instead of listing the "
        f"field here."
    )
    assert len(ALLOWED_FIELD_DESCRIPTION) <= FIELD_DESCRIPTION_CEILING, spelled

    allowed = ALLOWED_MISSING_DESCRIPTION | ALLOWED_FIELD_DESCRIPTION
    unknown_models = sorted({model for model, _ in allowed} - set(ALLOWLISTED_MODELS))
    vanished = (
        f"allowlisted models {unknown_models} resolve to no declaring model. "
        f"Delete their entries."
    )
    assert not unknown_models, vanished

    unknown_fields = sorted(
        f"{model}.{field}"
        for model, field in allowed
        if field not in ALLOWLISTED_MODELS[model].model_fields
    )
    renamed = (
        f"allowlisted fields {unknown_fields} no longer exist. Delete their "
        f"entries and lower the ceiling that bounds them to match."
    )
    assert not unknown_fields, renamed


def base_class_name(node: ast.expr) -> str:
    """Return the name a base-class expression ends in, or empty for anything else.

    A subscript is unwrapped so that ``GlobalModelParams[KMeansModelArtifact]``
    reports the generic the class inherits from.
    """
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript):
        return base_class_name(node.value)
    return ""


def class_declarations() -> list[tuple[str, str, tuple[str, ...]]]:
    """Every class under ``src/mosaic``, as ``(module, class, base names)``.

    Two trees are skipped, matching the five sibling structural walks. A
    virtualenv under the package root holds installed third-party code, where
    ``class Foo(RequestParams)`` is common and a non-UTF-8 source file raises
    instead of failing by name. The external-environment trees hold programs run
    under interpreters mosaic builds nothing of, whose parameter payloads are
    never published as a mosaic schema.
    """
    found: list[tuple[str, str, tuple[str, ...]]] = []
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        if is_third_party_source(path, PACKAGE_ROOT):
            continue
        if runs_in_an_external_environment(path, PACKAGE_ROOT):
            continue
        relative = path.relative_to(PACKAGE_ROOT.parent).with_suffix("")
        module = ".".join(relative.parts)
        for node in ast.walk(source_tree(path)):
            if isinstance(node, ast.ClassDef):
                bases = tuple(base_class_name(base) for base in node.bases)
                found.append((module, node.name, bases))
    return found


def modules_declaring_params() -> dict[str, tuple[str, ...]]:
    """Every ``src/mosaic`` module declaring a ``Params`` subclass.

    Read out of the source rather than off ``__subclasses__()``, which is the
    thing under test: a class becomes a subclass only once its module has been
    imported.

    The base chain is resolved to a fixed point rather than one level deep. The
    ``*Params`` suffix seeds the set. Every class it matches then counts as a
    base itself, which reaches a model inheriting through an intermediate whose
    name breaks the convention. Nine shipped models are that shape already --
    three ``*InferParams`` deriving from ``_InferParamsBase``, six tracker
    backends from ``_BackendConfig``. Both intermediates would carry their
    subclasses out of this walk the day either moves to a module of its own.

    A base is matched by name, which is what a walk over source can read. The
    error that leaves is a module listed because it reuses a name. A listed
    module has to be reached or exempted rather than dropped.
    :data:`NOT_PARAMS_BASES` names the bases the suffix matches that are not
    ``Params``.
    """
    records = class_declarations()
    matched: set[tuple[str, str]] = set()
    known: set[str] = set()
    while True:
        found = {
            (module, name)
            for module, name, bases in records
            if any(
                (base.endswith("Params") and base not in NOT_PARAMS_BASES)
                or base in known
                for base in bases
            )
        }
        if found == matched:
            break
        matched = found
        known = {name for _, name in matched}

    declared: dict[str, tuple[str, ...]] = {}
    for module, name, _ in records:
        if (module, name) in matched:
            declared[module] = declared.get(module, ()) + (name,)
    return declared


def test_the_import_list_reaches_every_declared_params_model() -> None:
    """A model in an unimported module is guarded by nothing, and reported by nothing.

    Every guard in this file is parametrized over ``PARAMS_MODELS``, which walks
    ``Params.__subclasses__()`` and therefore sees only what the registries and
    ``UNREGISTERED_PARAMS_MODULES`` have imported. A new model in a module
    neither reaches passes all of them by being absent from all of them. This
    reads the source instead and names the module the day it is added.
    """
    declared = modules_declaring_params()
    canary = (
        f"the source walk under {PACKAGE_ROOT} reached no module declaring a "
        f"Params subclass. It is agreeing with itself over an empty set."
    )
    assert "mosaic.behavior.feature_library.speed_angvel" in declared, canary

    exempt = {module for module, _ in PARAMS_MODULE_EXEMPTIONS}
    stale = sorted(exempt - set(declared))
    gone = (
        f"exempted modules {stale} declare no Params subclass any more. Delete "
        f"their entries from PARAMS_MODULE_EXEMPTIONS."
    )
    assert not stale, gone

    reached = {model.__module__ for model in PARAMS_MODELS.values()}
    unreached = sorted(set(declared) - reached - exempt)
    named = {module: declared[module] for module in unreached}
    missing = (
        f"{named} declare a Params subclass PARAMS_MODELS never sees. Register "
        f"the model, add its module to UNREGISTERED_PARAMS_MODULES, or name it "
        f"in PARAMS_MODULE_EXEMPTIONS with the reason its fields reach no "
        f"client."
    )
    assert not unreached, missing


def registered_params_models() -> list[type[Params]]:
    """Return the ``Params`` model of every registered op and feature."""
    models: list[type[Params]] = [op.Params for op in OPS.values()]
    for feature in FEATURES.values():
        model: object = getattr(feature, "Params", None)
        if isinstance(model, type) and issubclass(model, Params):
            models.append(model)
    return models


def test_no_listed_module_declares_a_registered_params_model() -> None:
    """A module that a registry reaches leaves ``UNREGISTERED_PARAMS_MODULES``.

    The list's docstring gives each entry's reason for being unreached. A later
    op or feature registered with a model from a listed module makes that reason
    false, and every other guard here still passes.
    """
    modules = {model.__module__ for model in registered_params_models()}
    canary = (
        "the op and feature registries hold no model of speed_angvel or "
        "predict-frames. This guard is agreeing with itself over an empty set."
    )
    assert {
        "mosaic.behavior.feature_library.speed_angvel",
        "mosaic.tracking.frame_predictions.params",
    } <= modules, canary

    reached = sorted(modules & set(UNREGISTERED_PARAMS_MODULES))
    stale = (
        f"{reached} declare the Params of a registered op or feature. Delete "
        f"each entry and the sentence giving its reason from "
        f"UNREGISTERED_PARAMS_MODULES."
    )
    assert not reached, stale


class SampleRange(DeclaredModel):
    """A model a sample field is typed as, so its property renders as a ``$ref``."""

    low: Annotated[float, Declared("the low end")] = 0.0


class DeclarationSample(Params):
    """A field of each declared kind, for reading the emitted schema back."""

    speed: Annotated[
        float | None,
        Field(gt=0.0),
        Declared(
            "the maximum plausible speed",
            unit="cm/s",
            descriptive_name="Maximum speed",
        ),
    ] = None
    workers: Annotated[int, HASH_EXCLUDE, Declared("how many workers run")] = 1
    inert: Annotated[
        str, Declared("which accelerator runs it", unwired="nothing reads it")
    ] = "auto"
    front: Annotated[int, Declared("the front keypoint", keypoint="index")] = 0
    window: Annotated[
        SampleRange,
        Declared("the range searched", descriptive_name="Search range"),
    ] = SampleRange()


def test_every_declared_fact_appears_in_the_schema() -> None:
    """Read the six keys a client reads, straight out of the schema.

    This is what fails when pydantic stops calling a marker's
    ``__get_pydantic_json_schema__``.
    """
    properties = field_schemas(DeclarationSample)

    assert properties["speed"]["description"] == "the maximum plausible speed"
    assert properties["speed"]["x-mosaic-unit"] == "cm/s"
    assert "x-mosaic-hash-exclude" not in properties["speed"]
    assert "x-mosaic-unwired" not in properties["speed"]
    assert "x-mosaic-keypoint" not in properties["speed"]
    assert properties["speed"]["x-mosaic-descriptive-name"] == "Maximum speed"

    assert properties["workers"]["description"] == "how many workers run"
    assert properties["workers"]["x-mosaic-hash-exclude"] is True
    assert "x-mosaic-unit" not in properties["workers"]

    assert properties["inert"]["description"] == "which accelerator runs it"
    assert properties["inert"]["x-mosaic-unwired"] == "nothing reads it"

    assert properties["front"]["description"] == "the front keypoint"
    assert properties["front"]["x-mosaic-keypoint"] == "index"
    assert "x-mosaic-descriptive-name" not in properties["front"]

    assert "$ref" in properties["window"]
    assert properties["window"]["x-mosaic-descriptive-name"] == "Search range"


def test_every_model_carrying_a_declared_subclasses_declared_model() -> None:
    """``DeclaredModel`` is what reading a ``Declared`` is opted into by.

    Nothing reads a ``Declared`` off a plain ``StrictModel``: the rendered
    ``Attributes:`` section and the inherited-description pass both live on
    ``DeclaredModel``'s hooks. A model that declares its fields and then picks
    the wrong base publishes them on its properties -- ``Declared`` writes
    those itself -- and silently gets no section at all. That is how
    ``FeralTrainingConfig`` came to declare twenty fields and print no section
    for any of them.

    The walk is over ``StrictModel``'s subclasses rather than over
    ``DECLARED_MODELS``, because a model that picked the wrong base is by
    definition not in the latter.
    """
    offenders: list[str] = []
    for name, model in sorted(subclasses_in_the_tree(StrictModel).items()):
        if issubclass(model, DeclaredModel):
            continue
        declared = sorted(
            field
            for field, info in model.model_fields.items()
            if own_declaration(info) is not None
        )
        if declared:
            offenders.append(f"{name} declares {declared}")
    assert not offenders, (
        "; ".join(offenders)
        + ". Each subclasses StrictModel, so its declared prose reaches no "
        "Attributes: section and no inherited-description pass. Parent it on "
        "DeclaredModel."
    )


@pytest.mark.parametrize("model_name", NON_PARAMS_DECLARED_NAMES)
def test_every_non_params_field_declares_a_description(model_name: str) -> None:
    """The same bar the parameter fields meet, with no allowlist behind it.

    These were declared after the top-level sweep reached zero, so this starts
    with nothing owed and there is no ceiling to lower. A new undescribed field
    fails here the day it is added, and a placeholder is refused rather than
    counted -- :data:`UNDOCUMENTED_CEILING` does not reach this tier.

    Reached by subclass rather than by following annotations out from a
    ``Params`` field, which never arrives at a model nothing annotates.
    ``FeatureLabelsSource`` is one: it is exported beside
    ``GroundTruthLabelsSource`` and shipped a blank ``source`` control next to
    that model's labelled one.
    """
    model = NON_PARAMS_DECLARED_MODELS[model_name]
    properties = field_schemas(model)
    undescribed = sorted(
        field for field, spec in properties.items() if not spec.get("description")
    )
    assert not undescribed, (
        f"{model_name} declares no description for {undescribed}. "
        "A client drawing this nested form renders those controls unlabelled. "
        + missing_description_repair(properties, undescribed)
    )


@pytest.mark.parametrize("model_name", DECLARED_MODEL_NAMES)
def test_no_model_publishes_a_field_list_in_its_description(model_name: str) -> None:
    """The generated section reaches ``help()`` and stops there.

    A client renders a model as a group of controls, with the model's own
    description above them and each field's description on its control.
    Publishing an ``Attributes:`` section as that group description prints
    every child twice: once in the header and once on the control.

    Parametrized over every ``DeclaredModel`` subclass rather than over what a
    ``Params`` field annotates, because the one model that reached this state,
    ``ResultColumn``, is annotated by nothing. ``DeclaredModel`` trims a
    section it generated; a block written by hand sits inside the prose it
    preserves, and only deleting that block helps.
    """
    model = DECLARED_MODELS[model_name]
    description = str(model.model_json_schema().get("description", ""))
    assert "Attributes:" not in description, (
        f"{model_name} publishes its field list inside its schema description. "
        f"Delete the hand-written Attributes: block; DeclaredModel renders one "
        f"for help() from the fields' Declared entries."
    )


def unit_words(unit: str) -> list[str]:
    """The words of *unit*, as a description is matched against them."""
    return re.split(r"[^a-z]+", unit.lower())


def unit_phrases(unit: str) -> list[str]:
    """The parts of *unit*, as a label is matched against them.

    A part of several words stays whole, so ``body lengths`` is one part and
    ``cm/px`` is two.
    """
    return [part.strip() for part in re.split(r"[^a-z ]+", unit.lower())]


def restated_unit_parts(
    text: str, parts: list[str], *, exempt_formulas: bool
) -> list[str]:
    """The *parts* of a unit that *text* states again, once each.

    A part of one letter is not matched. With *exempt_formulas*, a part after
    ``/`` or ``per`` belongs to a formula or a rate, and one before ``column``
    names a column, so neither is reported.
    """
    lowered = text.lower()
    restated: list[str] = []
    for part in parts:
        if len(part) < 2:
            continue
        for match in re.finditer(rf"\b{re.escape(part)}\b", lowered):
            before = lowered[: match.start()].rstrip()
            after = lowered[match.end() :]
            # A unit named inside a formula is informative, not a restatement:
            # "derives dt as frame_diff / fps" earns the word.
            if exempt_formulas and (before.endswith("/") or before.endswith("per")):
                continue
            # A token naming a column is not the unit restated.
            if exempt_formulas and after.startswith(" column"):
                continue
            restated.append(part)
            break
    return restated


@pytest.mark.parametrize("model_name", DECLARED_MODEL_NAMES)
def test_no_description_states_the_unit_it_already_declares(model_name: str) -> None:
    """``Declared``'s two halves must not say the same thing twice.

    ``core/params.py`` contracts the description as stating the quantity
    *without* its unit, and both readers append the unit themselves --
    ``scripts/gen_docs_reference.py`` renders ``description [unit]`` and the
    generated ``Attributes:`` section does the same. A description naming its
    own unit therefore ships it twice: "The number of epochs to train for.
    [epochs]".

    Written as a test rather than left to convention because eight of these
    reached a commit while the rule was a brief clause with a worked example
    beside it. A unit is a short token, so the match is on a word boundary:
    "framerate" and "seconds" do not trip "frames" or "s".

    A nested config renders the same ``description [unit]`` cell and meets the
    same bar under the same match.
    """
    model = DECLARED_MODELS[model_name]
    offenders: list[str] = []
    for field, spec in field_schemas(model).items():
        unit = str(spec.get("x-mosaic-unit", "") or "").strip()
        description = str(spec.get("description", "") or "")
        offenders.extend(
            f"{field} says {token!r} and declares unit={unit!r}"
            for token in restated_unit_parts(
                description, unit_words(unit), exempt_formulas=True
            )
        )
    assert not offenders, (
        f"{model_name}: "
        + "; ".join(offenders)
        + ". State the quantity and let unit= supply the unit."
    )


def descriptive_names(
    models: Mapping[str, type[StrictModel]],
) -> Iterator[tuple[str, str, str, str]]:
    """Each field of *models* as ``(model, field, label, unit)``.

    The label and the unit are empty where the schema publishes none.
    """
    for model_name, model in models.items():
        for field, spec in field_schemas(model).items():
            label = str(spec.get(DESCRIPTIVE_NAME_KEY, ""))
            unit = str(spec.get("x-mosaic-unit", ""))
            yield model_name, field, label, unit


def missing_label_problem(models: Mapping[str, type[StrictModel]]) -> str:
    """What to do where a field of *models* has no label.

    Empty where every field has one.
    """
    missing = sorted(
        f"{model}.{field}"
        for model, field, label, _ in descriptive_names(models)
        if not label
    )
    if not missing:
        return ""
    named = ", ".join(missing[:_MISSING_LABELS_NAMED])
    rest = len(missing) - _MISSING_LABELS_NAMED
    return (
        f"{len(missing)} fields have no descriptive name. Label each one: "
        f'Declared(..., descriptive_name="..."), two to five words without the '
        f"unit. A model counts the unlabeled fields that it inherits, and a "
        f"label on the base class covers every subclass. The first unlabeled "
        f"fields by name: {named}"
        f"{f' and {rest} more' if rest > 0 else ''}."
    )


UNLABELED_DEF_MODELS: dict[str, str] = dict.fromkeys(
    (
        "CleanupPolicy",
        "CleanupTarget",
        "FeatureStepSpec",
        "InputJoin",
        "OpStepSpec",
        "Recipe",
        "RecipeScope",
        "RetirementKeeper",
        "RetirementSpec",
        "Scope",
        "StepRef",
        "StepRun",
    ),
    "Wire model under retire-recipes' retirement, an approved plan that nobody "
    "fills in by hand.",
)
"""Models in a params schema's ``$defs`` whose fields need no label, each with
the reason. An entry that names no model with an unlabeled field fails."""


def unlabeled_def_problems(
    models: Mapping[str, type[Params]], exempt: Mapping[str, str]
) -> list[str]:
    """Each unlabeled field of a model that a params schema holds in ``$defs``.

    A field typed as a model publishes that model under ``$defs``, whether or
    not it is a ``DeclaredModel``. Each problem names the model and the field,
    and each entry of *exempt* that excuses no field is a problem too.
    """
    unlabeled: dict[str, set[str]] = {}
    for model in models.values():
        defs = model.model_json_schema().get("$defs", {})
        for key, spec in defs.items():
            # A name that two modules share is keyed by its module path.
            name = str(key).rsplit("__", 1)[-1]
            for field, published in spec.get("properties", {}).items():
                if not published.get(DESCRIPTIVE_NAME_KEY):
                    unlabeled.setdefault(name, set()).add(field)
    problems = [
        f"{name}.{field} has no descriptive name. Declare the model as a "
        f"DeclaredModel and label the field."
        for name, fields in sorted(unlabeled.items())
        if name not in exempt
        for field in sorted(fields)
    ]
    problems += [
        f"{name} is in UNLABELED_DEF_MODELS and has no unlabeled field. Delete "
        f"the entry."
        for name in sorted(exempt)
        if name not in unlabeled
    ]
    return problems


def label_form_problems(models: Mapping[str, type[StrictModel]]) -> list[str]:
    """Each label of *models* that breaks a rule of form, with the rules it breaks."""
    problems: list[str] = []
    for model, field, label, unit in descriptive_names(models):
        if not label:
            continue
        broken: list[str] = []
        words = len(label.split())
        if words not in _LABEL_WORDS:
            broken.append(f"has {words} words, not two to five")
        if len(label) > _LABEL_CHARACTERS:
            broken.append(f"has {len(label)} characters, over {_LABEL_CHARACTERS}")
        if not (label[0].isupper() or label[0].isdigit()):
            broken.append("does not start with a capital letter or a digit")
        if label.endswith("."):
            broken.append("ends in a period")
        broken.extend(
            f"states {part!r} of the unit {unit!r} that the field declares"
            for part in restated_unit_parts(
                label, unit_phrases(unit), exempt_formulas=False
            )
        )
        if broken:
            problems.append(f"{model}.{field}: {label!r} {', '.join(broken)}")
    return problems


def label_name_problems(
    models: Mapping[str, type[StrictModel]], exceptions: Mapping[str, str]
) -> list[str]:
    """Each field name with several labels, and each entry that no longer has them."""
    labels: dict[str, dict[str, list[str]]] = {}
    for model, field, label, _ in descriptive_names(models):
        if label:
            labels.setdefault(field, {}).setdefault(label, []).append(model)

    problems: list[str] = []
    for field, by_label in sorted(labels.items()):
        if len(by_label) < 2 or field in exceptions:
            continue
        listed = ", ".join(
            f"{label!r} ({', '.join(sorted(holders))})"
            for label, holders in sorted(by_label.items())
        )
        problems.append(
            f"{field} has {len(by_label)} labels: {listed}. Use one, or add the "
            f"name to NAMES_WITH_SEVERAL_LABELS with the reason."
        )
    problems.extend(
        f"{field} is in NAMES_WITH_SEVERAL_LABELS and no longer has several "
        f"labels. Delete the entry."
        for field in sorted(exceptions)
        if len(labels.get(field, {})) < 2
    )
    return problems


def focus_list_problems(models: Mapping[str, type[Params]]) -> list[str]:
    """Each focus list of *models* that is too long or names an unusable field."""
    problems: list[str] = []
    for model_name, model in models.items():
        focus = model.focus_parameters
        if not focus:
            continue
        if len(focus) > _FOCUS_NAMES:
            problems.append(
                f"{model_name} lists {len(focus)} names in focus_parameters, over "
                f"{_FOCUS_NAMES}"
            )
        problems.extend(
            f"{model_name} lists {name!r} twice in focus_parameters"
            for name, count in Counter(focus).items()
            if count > 1
        )
        properties = field_schemas(model)
        for name in dict.fromkeys(focus):
            if name not in model.model_fields:
                problems.append(
                    f"{model_name} lists {name!r}, which is no field of the class"
                )
            elif "x-mosaic-unwired" in properties[name]:
                problems.append(f"{model_name} lists {name!r}, which is unwired")
    return problems


def test_every_field_has_a_descriptive_name() -> None:
    problem = missing_label_problem(DECLARED_MODELS)
    assert not problem, problem


def test_every_model_in_a_params_schema_labels_its_fields() -> None:
    problems = unlabeled_def_problems(PARAMS_MODELS, UNLABELED_DEF_MODELS)
    assert not problems, "\n".join(problems)


class BareNested(BaseModel):
    """A sample model that declares nothing."""

    value: int = 1


class HoldsBare(Params):
    """A sample params model holding a model that declares nothing."""

    nested: Annotated[
        list[BareNested],
        Declared("what nested means", descriptive_name="Nested values"),
    ] = Field(default_factory=list)


def test_an_unlabeled_field_of_a_nested_model_is_reported() -> None:
    problems = unlabeled_def_problems({"HoldsBare": HoldsBare}, {})

    assert len(problems) == 1
    assert problems[0].startswith("BareNested.value has no descriptive name")


def test_an_exempt_nested_model_is_not_reported() -> None:
    assert not unlabeled_def_problems(
        {"HoldsBare": HoldsBare}, {"BareNested": "a reason"}
    )


def test_an_exemption_that_excuses_no_field_is_reported() -> None:
    problems = unlabeled_def_problems({}, {"BareNested": "a reason"})

    assert len(problems) == 1
    assert "BareNested is in UNLABELED_DEF_MODELS" in problems[0]


def test_every_descriptive_name_is_well_formed() -> None:
    problems = label_form_problems(DECLARED_MODELS)
    assert not problems, "; ".join(problems)


def test_a_field_name_has_one_descriptive_name() -> None:
    problems = label_name_problems(DECLARED_MODELS, NAMES_WITH_SEVERAL_LABELS)
    assert not problems, "; ".join(problems)


def test_every_focus_list_is_short_and_names_wired_fields() -> None:
    problems = focus_list_problems(PARAMS_MODELS)
    assert not problems, "; ".join(problems)


@pytest.mark.parametrize(
    ("description", "unit", "restated"),
    [
        ("The radius in body units", "body lengths", ["body"]),
        ("The step, frame_diff / fps", "fps", []),
        ("Pixels per cm of the arena", "px/cm", []),
        ("The fps column of the table", "fps", []),
    ],
)
def test_a_description_is_matched_word_by_word_outside_formulas(
    description: str, unit: str, restated: list[str]
) -> None:
    found = restated_unit_parts(description, unit_words(unit), exempt_formulas=True)

    assert found == restated


def labeled_model(label: str, unit: str = "") -> type[Params]:
    """A sample model with one field, ``value``, carrying *label* and *unit*."""

    class Sample(Params):
        value: Annotated[
            int, Declared("what value means", unit=unit, descriptive_name=label)
        ] = 1

    return Sample


def test_a_missing_label_is_reported_per_model_and_field() -> None:
    class Base(Params):
        labeled: Annotated[
            int, Declared("what it means", descriptive_name="Labeled value")
        ] = 1
        bare: Annotated[int, Declared("what it means")] = 1

    class Inheriting(Base):
        pass

    models = {"Base": Base, "Inheriting": Inheriting}

    problem = missing_label_problem(models)
    assert "2 fields" in problem
    assert "Base.bare, Inheriting.bare" in problem
    assert "Base.labeled" not in problem
    assert "Declared(..., descriptive_name=" in problem


def test_a_labeled_model_reports_no_missing_label() -> None:
    assert not missing_label_problem({"Sample": labeled_model("Minimum gap")})


def test_a_missing_label_failure_names_at_most_ten_fields() -> None:
    models = {f"Model{index:02}": labeled_model("") for index in range(13)}

    problem = missing_label_problem(models)

    assert "Model09.value and 3 more" in problem
    assert "Model10.value" not in problem


@pytest.mark.parametrize(
    ("label", "unit", "reason"),
    [
        ("Gap", "", "1 words"),
        ("The gap between two bouts here", "", "6 words"),
        ("Extraordinarily disproportionate intervals", "", "42 characters"),
        ("minimum gap", "", "capital letter or a digit"),
        ("(Minimum) gap", "", "capital letter or a digit"),
        ("Minimum gap.", "", "period"),
        ("Gap in frames", "frames", "states 'frames'"),
        ("Speed in cm", "cm/s", "states 'cm'"),
        ("Minimum in body lengths", "body lengths", "states 'body lengths'"),
        ("Offset in cm", "cm/px", "states 'cm'"),
        ("Offset in px", "cm/px", "states 'px'"),
        ("Upper px bound", "px", "states 'px'"),
        ("Gap per frames", "frames", "states 'frames'"),
        ("Frames column name", "frames", "states 'frames'"),
        ("Training epochs", "epochs", "states 'epochs'"),
        ("Frames per batch", "frames", "states 'frames'"),
        ("Keypoint set", "set", "states 'set'"),
        ("Block size", "block", "states 'block'"),
    ],
)
def test_a_malformed_descriptive_name_is_reported(
    label: str, unit: str, reason: str
) -> None:
    problems = label_form_problems({"Sample": labeled_model(label, unit)})

    assert len(problems) == 1, problems
    assert problems[0].startswith(f"Sample.value: {label!r}")
    assert reason in problems[0]


@pytest.mark.parametrize(
    ("label", "unit"),
    [
        ("", "frames"),
        ("Minimum gap", "frames"),
        ("2D body length", ""),
        ("The gap between two bouts", ""),
        ("Extraordinarily disproportionate windows", ""),
        ("Frames per second", "fps"),
        ("Pooling window width", "s"),
        ("Minimum body length", "body lengths"),
    ],
)
def test_a_well_formed_descriptive_name_is_accepted(label: str, unit: str) -> None:
    assert not label_form_problems({"Sample": labeled_model(label, unit)})


def test_two_labels_for_one_field_name_are_reported() -> None:
    models = {
        "First": labeled_model("Minimum gap"),
        "Second": labeled_model("Shortest gap"),
        "Third": labeled_model(""),
    }

    problems = label_name_problems(models, {})

    assert len(problems) == 1, problems
    assert "value" in problems[0]
    assert "'Minimum gap' (First)" in problems[0]
    assert "'Shortest gap' (Second)" in problems[0]
    assert not label_name_problems(models, {"value": "the two measure other gaps"})


def test_one_label_for_a_field_name_is_accepted() -> None:
    models = {
        "First": labeled_model("Minimum gap"),
        "Second": labeled_model("Minimum gap"),
    }

    assert not label_name_problems(models, {})


@pytest.mark.parametrize("name", ["value", "absent"])
def test_an_exception_for_a_name_with_one_label_is_reported(name: str) -> None:
    models = {"First": labeled_model("Minimum gap")}

    problems = label_name_problems(models, {name: "a reason"})

    assert len(problems) == 1, problems
    assert name in problems[0]
    assert "NAMES_WITH_SEVERAL_LABELS" in problems[0]


class SixFields(Params):
    a: Annotated[int, Declared("what a means")] = 1
    b: Annotated[int, Declared("what b means")] = 2
    c: Annotated[int, Declared("what c means")] = 3
    d: Annotated[int, Declared("what d means")] = 4
    e: Annotated[int, Declared("what e means")] = 5
    f: Annotated[int, Declared("what f means", unwired="nothing reads it")] = 6


@pytest.mark.parametrize(
    ("focus", "reason"),
    [
        (("a", "b", "c", "d", "e", "a"), "6 names"),
        (("a", "b", "a"), "'a' twice"),
        (("a", "absent"), "'absent', which is no field"),
        (("a", "f"), "'f', which is unwired"),
    ],
)
def test_an_unusable_focus_list_is_reported(
    focus: tuple[str, ...], reason: str
) -> None:
    class Sample(SixFields):
        focus_parameters: ClassVar[tuple[str, ...]] = focus

    problems = focus_list_problems({"Sample": Sample})

    assert problems, "nothing reported"
    assert all(problem.startswith("Sample ") for problem in problems)
    assert any(reason in problem for problem in problems), problems


def test_a_focus_list_of_five_wired_fields_is_accepted() -> None:
    class Sample(SixFields):
        focus_parameters: ClassVar[tuple[str, ...]] = ("e", "d", "c", "b", "a")

    assert not focus_list_problems({"Sample": Sample, "Unfocused": SixFields})


def test_the_schema_description_is_the_prose_without_the_field_list() -> None:
    """The two halves of the split, pinned against one model at once.

    pydantic copies ``__doc__`` into the schema whole, and the ``Attributes:``
    section is appended to ``__doc__``. Published as-is, every description
    appears twice -- once under ``properties``, where a client reads it, and
    once inside one long newline-laden string a client has to parse back apart.
    ``mosaic tracking describe`` printed both.

    The negative half is held over the whole tree by
    :func:`test_no_model_publishes_a_field_list_in_its_description`. What is
    here and nowhere else is the pair. The exact description says the prose is
    published whole and *alone*, which is what rules out publishing nothing at
    all -- the reading that a rendered docstring carrying the section would
    otherwise be perfectly happy with.
    """
    schema = DeclarationSample.model_json_schema()

    assert (
        schema["description"]
        == "A field of each declared kind, for reading the emitted schema back."
    )

    rendered = DeclarationSample.__doc__ or ""
    assert "Attributes:" in rendered
    assert "the maximum plausible speed" in rendered


def test_a_model_with_no_prose_publishes_no_description() -> None:
    """A model that declares no docstring does not inherit its parent's.

    The same rule ``__doc__`` follows: prose is never invented for a class that
    wrote none, and publishing the base's would describe the wrong model.
    """

    class Undocumented(Params):
        count: Annotated[int, Declared("how many")] = 1

    schema = Undocumented.model_json_schema()

    assert "description" not in schema
    assert schema["properties"]["count"]["description"] == "how many"


def test_a_re_annotated_field_keeps_its_parents_declaration() -> None:
    """Narrowing a field or pinning its default does not strip its prose.

    Re-annotating a field replaces its whole ``Annotated``, so the ``Declared``
    goes with it -- which is how twenty-two of the twenty-three
    ``ArtifactSpec`` subclasses came to publish a ``load`` and a ``pattern``
    with no description while ``ArtifactSpec`` declared both. Over the whole
    ``Result`` tree, the wider denominator, twenty-six models lost at least one
    declaration this way.

    :func:`mosaic.core.params.declared_for` reads the nearest class in the
    method resolution order that still holds one, and both consumers go through
    it: the property a client reads, and the section ``help()`` prints.
    """

    class Parent(DeclaredModel):
        """Parent prose."""

        kept: Annotated[
            str, Declared("what kept means", unit="px", unwired="nothing reads it")
        ] = "a"

    class Child(Parent):
        """Child prose."""

        kept: str = "b"

    field = Child.model_json_schema()["properties"]["kept"]

    assert field["description"] == "what kept means"
    # Every key ``Declared`` publishes is inherited, not the description alone.
    # No shipped field inherits a declaration carrying a unit or an unwired
    # record, so dropping either from the pass is green without these two.
    assert field["x-mosaic-unit"] == "px"
    assert field["x-mosaic-unwired"] == "nothing reads it"
    assert "kept: what kept means [px]" in (Child.__doc__ or "")


def test_a_re_annotated_keypoint_field_keeps_its_parents_kind() -> None:
    """A subclass narrowing a keypoint field still tells a client what it holds."""

    class Parent(DeclaredModel):
        """Parent prose."""

        front: Annotated[int, Declared("the front keypoint", keypoint="index")] = 0

    class Child(Parent):
        """Child prose."""

        front: int = 1

    field = Child.model_json_schema()["properties"]["front"]

    assert field["description"] == "the front keypoint"
    assert field["x-mosaic-keypoint"] == "index"


def test_a_re_annotated_field_may_restate_its_own_prose() -> None:
    """A subclass whose meaning changed declares again, and its own wins.

    The lookup stops at the first class holding a ``Declared``, so a subclass
    that narrows what a field means is not stuck with the description of the
    wider one it replaced.
    """

    class Parent(DeclaredModel):
        """Parent prose."""

        kept: Annotated[str, Declared("the wide meaning")] = "a"

    class Child(Parent):
        """Child prose."""

        kept: Annotated[str, Declared("the narrow meaning")] = "b"

    field = Child.model_json_schema()["properties"]["kept"]
    rendered = Child.__doc__ or ""

    assert field["description"] == "the narrow meaning"
    # The property is written by ``Declared``'s own hook, which the lookup
    # never reaches, so the rendered section is the only consumer that reads
    # the search order. Without this line a lookup walking the bases outward is
    # green.
    assert "kept: the narrow meaning" in rendered
    assert "the wide meaning" not in rendered


def test_a_re_annotated_field_keeps_its_parents_descriptive_name() -> None:
    """A label is inherited with its declaration, and only with it.

    A field re-annotated without a ``Declared`` keeps the label of the nearest
    class that declares one. A field re-declared without a label has none,
    because the new declaration replaces the old one whole.
    """

    class Parent(DeclaredModel):
        """Parent prose."""

        kept: Annotated[
            str, Declared("what kept means", descriptive_name="Kept value")
        ] = "a"
        window: Annotated[
            SampleRange,
            Declared("the range searched", descriptive_name="Search range"),
        ] = SampleRange()
        restated: Annotated[
            str, Declared("the wide meaning", descriptive_name="Wide value")
        ] = "a"

    class Child(Parent):
        """Child prose."""

        kept: str = "b"
        window: SampleRange = SampleRange(low=1.0)
        restated: Annotated[str, Declared("the narrow meaning")] = "b"

    properties = field_schemas(Child)

    assert properties["kept"]["x-mosaic-descriptive-name"] == "Kept value"
    assert "$ref" in properties["window"]
    assert properties["window"]["x-mosaic-descriptive-name"] == "Search range"
    assert "x-mosaic-descriptive-name" not in properties["restated"]


def test_an_unwired_field_still_reaches_the_run_identity() -> None:
    """``unwired`` records what a field fails to reach, and changes nothing else.

    A field nothing reads is still a field a caller can set, so it keeps its
    place in ``model_dump`` and in the identity hash unless it also carries
    ``HASH_EXCLUDE``. Publishing the record must not quietly move an identifier
    and invalidate every cached run that named one.
    """
    assert "inert" in DeclarationSample().identity_dump()


def test_a_keypoint_kind_leaves_the_run_identity_unchanged() -> None:
    """The keypoint kind is published for a client and hashes nothing.

    Marking a field moves no run id, so every cached run keeps its identifier.
    """

    class Unmarked(Params):
        front: Annotated[int, Declared("the front keypoint")] = 0

    class Marked(Params):
        front: Annotated[int, Declared("the front keypoint", keypoint="index")] = 0

    unmarked = Unmarked().identity_dump()
    marked = Marked().identity_dump()

    assert marked == unmarked
    assert hash_params(marked) == hash_params(unmarked)


def test_a_descriptive_name_leaves_the_run_identity_unchanged() -> None:
    """A label is published for a client and hashes nothing.

    Labeling a field moves no run id, so every cached run keeps its identifier.
    """

    class Unlabeled(Params):
        front: Annotated[int, Declared("the front keypoint")] = 0
        window: Annotated[SampleRange, Declared("the range searched")] = SampleRange()

    class Labeled(Params):
        front: Annotated[
            int, Declared("the front keypoint", descriptive_name="Front keypoint")
        ] = 0
        window: Annotated[
            SampleRange,
            Declared("the range searched", descriptive_name="Search range"),
        ] = SampleRange()

    unlabeled = Unlabeled().identity_dump()
    labeled = Labeled().identity_dump()

    assert labeled == unlabeled
    assert hash_params(labeled) == hash_params(unlabeled)


FOCUS_KEY = "x-mosaic-focus-parameters"


class Focused(Params):
    """A model with a focus list."""

    focus_parameters: ClassVar[tuple[str, ...]] = ("b", "a")

    a: Annotated[int, Declared("what a means")] = 1
    b: Annotated[int, Declared("what b means")] = 2
    c: Annotated[int, Declared("what c means")] = 3


def test_a_focus_list_is_published_at_the_top_of_the_schema_in_its_order() -> None:
    assert Focused.model_json_schema()[FOCUS_KEY] == ["b", "a"]


def test_an_empty_focus_list_publishes_no_key() -> None:
    class Unfocused(Params):
        a: Annotated[int, Declared("what a means")] = 1

    assert Unfocused.focus_parameters == ()
    assert FOCUS_KEY not in Unfocused.model_json_schema()


def test_a_subclass_inherits_a_focus_list_and_can_replace_it() -> None:
    class Inheriting(Focused):
        pass

    class Replacing(Focused):
        focus_parameters: ClassVar[tuple[str, ...]] = ("c",)

    assert Inheriting.model_json_schema()[FOCUS_KEY] == ["b", "a"]
    assert Replacing.model_json_schema()[FOCUS_KEY] == ["c"]
    assert Focused.model_json_schema()[FOCUS_KEY] == ["b", "a"]


def test_a_focus_name_the_class_does_not_have_is_not_published() -> None:
    """A control plane exposes a subclass without the fields it sets itself."""

    class Narrowed(Focused):
        pass

    del Narrowed.model_fields["b"]
    _ = Narrowed.model_rebuild(force=True)

    assert Narrowed.model_json_schema()[FOCUS_KEY] == ["a"]


def test_a_focus_list_with_no_name_the_class_has_publishes_no_key() -> None:
    class Elsewhere(Params):
        focus_parameters: ClassVar[tuple[str, ...]] = ("absent",)

        a: Annotated[int, Declared("what a means")] = 1

    assert FOCUS_KEY not in Elsewhere.model_json_schema()


def test_a_nested_model_keeps_its_focus_list_in_defs() -> None:
    class Holder(Params):
        inner: Annotated[Focused, Declared("the focused model")] = Focused()

    schema = Holder.model_json_schema()

    assert schema["$defs"]["Focused"][FOCUS_KEY] == ["b", "a"]
    assert FOCUS_KEY not in schema


def test_a_focus_list_is_no_part_of_the_model_or_its_identity() -> None:
    assert "focus_parameters" not in Focused.model_fields
    assert set(Focused().model_dump()) == {"a", "b", "c"}
    assert set(Focused().identity_dump()) == {"a", "b", "c"}


def test_compaction_keeps_the_focus_list() -> None:
    compact = compact_params_schema(Focused.model_json_schema())

    assert compact[FOCUS_KEY] == ["b", "a"]


CORE_FOCUS_LISTS: dict[str, list[str]] = {
    "trajectory-smooth": ["speed_threshold", "savgol_window", "interpolate_pose"],
    "scale-to-cm": ["cm_per_pixel"],
    "speed-angvel": ["smooth_window", "max_step_s"],
    "heading": ["front_idx", "rear_idx", "method"],
    "body-length": ["keypoints", "statistic"],
    "roi-occupancy": ["rois", "boundary"],
    "collective-motion-metrics": [
        "heading_source",
        "min_individuals",
        "subgroup_col",
    ],
    "individual-aggregate": ["columns", "aggs", "bin_s"],
    "sequence-aggregate": ["columns", "aggs", "bin_s", "subgroup_col"],
    "frame-aggregate": ["columns", "aggs", "filter_expr"],
    "label-statistics": ["labels", "min_bout_frames", "ignore"],
    "arhmm": ["n_states", "n_lags", "sticky_weight"],
    "global-kmeans": ["k"],
    "xgboost": ["class_weight", "cv_folds", "n_estimators", "max_depth"],
    "pose-egocentric": ["origin", "heading", "keypoints"],
    "keypoint-kinematics": ["keypoints", "heading", "window"],
    "pair-egocentric": ["pose", "neck_idx", "tail_base_idx"],
    "pair-posedistance-pca": ["pose", "n_components"],
    "individual-wavelet": ["f_min", "f_max", "n_freq"],
    "temporal-stack": ["half", "skip", "sigma_stack"],
    "extract-templates": ["n_templates", "strategy", "pool"],
    "global-tsne": ["perplexity"],
    "extract-labeled-templates": ["labels", "n_per_class", "test_fraction"],
    "evaluate-labels": ["labels", "mode", "perspective"],
}
"""The focus list of each feature that has one, by feature name, in order."""


def test_the_core_features_alone_publish_a_focus_list() -> None:
    """Every other shipped ``Params`` model publishes none."""
    models_of_features: dict[str, str] = {}
    for feature in FEATURES.values():
        model: object = getattr(feature, "Params", None)
        if isinstance(model, type):
            models_of_features[feature.name] = model.__qualname__
    published = {
        model.__qualname__: schema[FOCUS_KEY]
        for model in PARAMS_MODELS.values()
        if FOCUS_KEY in (schema := model.model_json_schema())
    }

    assert published == {
        models_of_features[name]: focus for name, focus in CORE_FOCUS_LISTS.items()
    }


def test_the_sample_model_stays_out_of_the_walk() -> None:
    """A ``Params`` subclass declared by a test is a fixture, not a shipped model.

    Test modules throughout the suite declare one. Were the walk to pick them
    up, this file's own sample would be the first to break the guard it
    supports.
    """
    assert DeclarationSample.__qualname__ not in PARAMS_MODELS


def test_the_constraint_stays_inside_the_optional_branch() -> None:
    """``Declared`` writes at the field level; a constraint stays in its branch.

    A client unwrapping the non-null branch of an optional field finds the
    constraint there and must read the description from the property itself.
    """
    speed = field_schemas(DeclarationSample)["speed"]
    branches = speed["anyOf"]
    assert branches == [{"exclusiveMinimum": 0.0, "type": "number"}, {"type": "null"}]


_FEATURES = "mosaic.behavior.feature_library"
_KINEMATICS = f"{_FEATURES}.keypoint_kinematics.KeypointKinematics.Params"
_BODY_LENGTH = f"{_FEATURES}.body_length.BodyLength.Params"
_PAIR_KEYPOINTS = f"{_FEATURES}.pair_keypoints.PairKeypoints.Params"
_POSE_EGOCENTRIC = f"{_FEATURES}.pose_egocentric.PoseEgocentric.Params"
_PAIR_WORLD = f"{_FEATURES}.pair_world.PairWorld.Params"
_VISUAL_NETWORK = f"{_FEATURES}.visual_network.VisualNetwork.Params"
_VAME = f"{_FEATURES}.vame_feature.VameFeature.Params"
_CROPS = "mosaic.behavior.visualization_library"
_EGOCENTRIC_CROP = f"{_CROPS}.egocentric_crop.EgocentricCrop.Params"
_INTERACTION_CROP = f"{_CROPS}.interaction_crop.InteractionCropPipeline.Params"
_POSE_CONFIG = "mosaic.core.pipeline.types.data_config.PoseConfig"
_SELECTION = "mosaic.tracking.frame_extraction.selection"
_SCORE_PREDICTIONS = "mosaic.tracking.ops.score_predictions.ScorePredictionsParams"

KEYPOINT_FIELDS: dict[tuple[str, str], KeypointKind] = {
    ("mosaic.core.track_library.nwb.NwbKeypointParams", "keypoints"): "name",
    ("mosaic.core.track_library.nwb.NwbPoseParams", "keypoints"): "name",
    ("mosaic.core.track_library.nwb.NwbPositionParams", "keypoints"): "name",
    ("mosaic.core.track_library.sleap_slp.SleapSlpParams", "keypoints"): "name",
    (f"{_FEATURES}.kpms.KpmsFeature.Params", "anterior_bodyparts"): "name",
    (f"{_FEATURES}.kpms.KpmsFeature.Params", "posterior_bodyparts"): "name",
    (_POSE_CONFIG, "keypoint_names"): "name",
    (_POSE_CONFIG, "pose_indices"): "index",
    (_KINEMATICS, "keypoint_names"): "name",
    (_KINEMATICS, "keypoints"): "either",
    (_KINEMATICS, "distances"): "either",
    (_KINEMATICS, "normalize_by"): "either",
    (_KINEMATICS, "heading"): "either",
    (_BODY_LENGTH, "keypoint_names"): "name",
    (_BODY_LENGTH, "keypoints"): "either",
    (_PAIR_KEYPOINTS, "keypoint_names"): "name",
    (_PAIR_KEYPOINTS, "keypoints"): "either",
    (_PAIR_KEYPOINTS, "heading"): "either",
    (_PAIR_KEYPOINTS, "inter_distances"): "either",
    (_POSE_EGOCENTRIC, "keypoint_names"): "name",
    (_POSE_EGOCENTRIC, "origin"): "either",
    (_POSE_EGOCENTRIC, "lateral"): "either",
    (_POSE_EGOCENTRIC, "heading"): "either",
    (_POSE_EGOCENTRIC, "keypoints"): "either",
    (_POSE_EGOCENTRIC, "scale_by"): "either",
    (_PAIR_WORLD, "front"): "either",
    (_PAIR_WORLD, "rear"): "either",
    (_PAIR_WORLD, "position"): "either",
    (_PAIR_WORLD, "keypoint_names"): "name",
    (f"{_FEATURES}.hidra_feature.HidraFeature.Params", "keypoint_map"): "name",
    (f"{_FEATURES}.heading.HeadingFeature.Params", "front_idx"): "index",
    (f"{_FEATURES}.heading.HeadingFeature.Params", "rear_idx"): "index",
    (f"{_FEATURES}.track_subsample.TrackSubsample.Params", "front_idx"): "index",
    (f"{_FEATURES}.track_subsample.TrackSubsample.Params", "rear_idx"): "index",
    (f"{_FEATURES}.pair_facing.PairFacing.Params", "pose_head_index"): "index",
    (f"{_FEATURES}.pair_facing.PairFacing.Params", "pose_abdomen_index"): "index",
    (
        f"{_FEATURES}.pair_egocentric.PairEgocentricFeatures.Params",
        "neck_idx",
    ): "index",
    (
        f"{_FEATURES}.pair_egocentric.PairEgocentricFeatures.Params",
        "tail_base_idx",
    ): "index",
    (
        f"{_FEATURES}.pair_egocentric.PairEgocentricFeatures.Params",
        "center_mode",
    ): "index",
    (
        f"{_FEATURES}.pair_interaction_filter.PairInteractionFilter.Params",
        "pose_head_index",
    ): "index",
    (_VISUAL_NETWORK, "head_index"): "index",
    (_VISUAL_NETWORK, "tail_index"): "index",
    (_VISUAL_NETWORK, "left_eye_index"): "index",
    (_VISUAL_NETWORK, "right_eye_index"): "index",
    (_VISUAL_NETWORK, "outline_indices"): "index",
    (_VISUAL_NETWORK, "heading_back_index"): "index",
    (_EGOCENTRIC_CROP, "heading_points"): "index",
    (_EGOCENTRIC_CROP, "center_mode"): "index",
    (_INTERACTION_CROP, "heading_points"): "index",
    (_INTERACTION_CROP, "center_mode"): "index",
    (_VAME, "centered_reference_keypoint"): "either",
    (_VAME, "orientation_reference_keypoint"): "either",
    (_SCORE_PREDICTIONS, "center"): "either",
    (_SCORE_PREDICTIONS, "head"): "either",
    (_SCORE_PREDICTIONS, "tail"): "either",
    (_SCORE_PREDICTIONS, "oks_sigmas"): "name",
    (f"{_SELECTION}.SelectFramesParams", "head"): "either",
    (f"{_SELECTION}.SelectFramesParams", "tail"): "either",
    (f"{_SELECTION}.SelectFramesParams", "keypoint_names"): "name",
    (f"{_SELECTION}.MissingKeypointsCriterion", "keypoints"): "either",
    (
        "mosaic.core.annotations.keypoint_map.KeypointMapParams",
        "keypoints",
    ): "either",
    ("mosaic.core.annotations.bbox.BboxPolicy", "head_index"): "index",
    ("mosaic.core.annotations.bbox.BboxPolicy", "tail_index"): "index",
    (
        "mosaic.tracking.ops.prepare.PrepareTrainingDataParams",
        "point_index",
    ): "index",
}
"""Every field whose value names or indexes keypoints, with the kind it declares.

Keyed by the ``DECLARED_MODELS`` key and the field name. A client offers the
dataset's keypoints for these fields, as names, as indices, or as either.
"""

NOT_KEYPOINT_FIELDS: dict[tuple[str, str], str] = {
    (_EGOCENTRIC_CROP, "transform_keypoints"): "a flag",
    (
        f"{_FEATURES}.lightning_action_feature.LightningActionFeature.Params",
        "head",
    ): "a model head, one of the architecture names",
    (
        f"{_FEATURES}.multi_head_classifier.MultiHeadClassifier.Params",
        "head",
    ): "a model head, one of the architecture names",
    (
        f"{_FEATURES}.sequence_classifier.SequenceClassifier.Params",
        "head",
    ): "a model head, one of the architecture names",
    (
        "mosaic.tracking.ops.train_sleap.TrainSleapParams",
        "head",
    ): "a model head, one of the architecture names",
    (
        f"{_FEATURES}.tune_threshold.TuneThresholdFeature.Params",
        "head",
    ): "a behavior of a multi-head classifier, the name of a probability column",
    (
        f"{_FEATURES}.probability_ensemble.ProbabilityEnsembleFeature.Params",
        "head",
    ): "a behavior of a multi-head classifier, the name of a probability column",
    (_SCORE_PREDICTIONS, "keypoint_map"): (
        "the KeypointMapParams model, whose own keypoints field is marked"
    ),
    (_SCORE_PREDICTIONS, "min_keypoint_score"): "a score threshold",
    (f"{_SELECTION}.SelectFramesParams", "missing_keypoints"): (
        "the MissingKeypointsCriterion model, whose own keypoints field is marked"
    ),
    ("mosaic.tracking.trex.params.TrexParams", "detect_keypoint_count"): "a count",
}
"""Fields whose names look like a keypoint's, with why each holds none."""

KEYPOINT_LIKE_NAME = re.compile(
    r"keypoint|bodypart|_idx$|_index$|_indices$|heading_points"
    r"|^head$|^tail$|^center$|center_mode"
)


def published_keypoint_fields() -> dict[tuple[str, str], object]:
    """The ``x-mosaic-keypoint`` value of every field that publishes one."""
    found: dict[tuple[str, str], object] = {}
    for name, model in DECLARED_MODELS.items():
        for field, schema in field_schemas(model).items():
            if "x-mosaic-keypoint" in schema:
                found[(name, field)] = schema["x-mosaic-keypoint"]
    return found


def test_every_keypoint_field_carries_its_kind() -> None:
    """The schema marks exactly the fields of :data:`KEYPOINT_FIELDS`, as listed.

    A marked field missing from the table fails, and so does a row whose field
    lost its marker or changed its kind.
    """
    published = published_keypoint_fields()

    unlisted = sorted(set(published) - set(KEYPOINT_FIELDS))
    unmarked = sorted(set(KEYPOINT_FIELDS) - set(published))
    changed = sorted(
        key
        for key in set(published) & set(KEYPOINT_FIELDS)
        if published[key] != KEYPOINT_FIELDS[key]
    )
    assert not unlisted, f"marked but not in KEYPOINT_FIELDS: {unlisted}"
    assert not unmarked, f"in KEYPOINT_FIELDS but publishing no kind: {unmarked}"
    assert not changed, f"publishing a kind other than the listed one: {changed}"


def annotation_leaves(annotation: object) -> set[type]:
    """The leaf types *annotation* admits, through wrappers and containers.

    Reads through type aliases, ``Annotated``, unions, ``Literal`` values (as
    their types), and the arguments of a ``list``, ``tuple`` or ``dict``, keys
    and values both. ``None`` and a tuple's ``...`` are left out.
    """
    if isinstance(annotation, TypeAliasType):
        return annotation_leaves(annotation.__value__)
    origin = get_origin(annotation)
    if origin is Annotated:
        return annotation_leaves(get_args(annotation)[0])
    if origin is Literal:
        return {type(value) for value in get_args(annotation)}
    if origin in (Union, types.UnionType, list, tuple, dict):
        leaves: set[type] = set()
        for argument in get_args(annotation):
            if argument is Ellipsis:
                continue
            leaves |= annotation_leaves(argument)
        return leaves
    if annotation is None or annotation is type(None):
        return set()
    if isinstance(annotation, type):
        return {annotation}
    raise AssertionError(f"no leaf rule for {annotation!r}")


@pytest.mark.parametrize(
    ("model_name", "field", "kind"),
    [(name, field, kind) for (name, field), kind in sorted(KEYPOINT_FIELDS.items())],
)
def test_a_keypoint_kind_agrees_with_its_field_type(
    model_name: str, field: str, kind: KeypointKind
) -> None:
    """A ``name`` field takes strings, an ``index`` one integers, ``either`` both."""
    leaves = annotation_leaves(
        DECLARED_MODELS[model_name].model_fields[field].annotation
    )

    takes_a_name = str in leaves
    takes_an_index = int in leaves
    expected = {
        "name": (True, False),
        "index": (takes_a_name, True),
        "either": (True, True),
    }[kind]
    assert (takes_a_name, takes_an_index) == expected, (
        f"{model_name}.{field} is declared {kind!r} and admits {sorted(map(str, leaves))}"
    )


def test_no_field_is_both_a_keypoint_field_and_exempt() -> None:
    """A field is listed as holding keypoints or as holding none, never both."""
    assert not set(KEYPOINT_FIELDS) & set(NOT_KEYPOINT_FIELDS)


def test_every_keypoint_named_field_is_declared_or_exempt() -> None:
    """A field named like a keypoint is marked, or listed with why it holds none."""
    unaccounted = sorted(
        (name, field)
        for name, model in DECLARED_MODELS.items()
        for field in model.model_fields
        if KEYPOINT_LIKE_NAME.search(field)
        and (name, field) not in KEYPOINT_FIELDS
        and (name, field) not in NOT_KEYPOINT_FIELDS
    )
    assert not unaccounted, (
        f"fields named like a keypoint with no kind declared: {unaccounted}. "
        "Declare keypoint= on each, or add it to NOT_KEYPOINT_FIELDS with the "
        "reason it holds no keypoint."
    )
