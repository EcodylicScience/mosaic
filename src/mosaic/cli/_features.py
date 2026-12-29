"""Build a runnable ``Feature`` instance from a slug + JSON inputs/params.

``run_feature`` takes a *constructed* feature instance, and the library has no
"params-dict -> feature-instance" helper -- so the CLI owns that construction.
Every feature follows the uniform ``FeatureCls(inputs, params: dict | None)``
shape (``self.params = self.Params.from_overrides(params)``), which is exactly
what notebooks use. Passing ``--params`` straight through ``from_overrides``
reconstructs artifact-in-params dependencies (e.g. scaler/tsne ``templates``)
from plain dicts, giving full generality.

Two points worth surfacing to users (documented in ``describe`` / the README):
- An artifact ref needs only ``{"feature": ..., "run_id": ...}``; the params
  field's declared type names the file. Spell ``pattern`` to reach a producer's
  other artifacts. A ref that does resolve by glob and matches more than one file
  is refused rather than resolved -- a producer's run root holds one per-entry
  output parquet per sequence, so a glob names no single artifact.
- ``GlobalModelParams`` requires exactly one of ``templates`` / ``model``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from mosaic.cli._io import fail, fail_classified

if TYPE_CHECKING:
    from mosaic.core.pipeline.types import Feature


def available_slugs() -> list[str]:
    """Sorted list of every feature slug known here (for error messages/help).

    The registered features, and the ``def:<name>`` of each feature definition of
    the definition scope in force.
    """
    from mosaic.behavior.feature_library.registry import (
        FEATURES,
        ensure_features_registered,
    )
    from mosaic.core.pipeline.definitions.scope import scope_definition_names

    ensure_features_registered()
    slugs: list[str] = []
    for cls in FEATURES.values():
        name_raw = getattr(cls, "name", None)
        slugs.append(name_raw if isinstance(name_raw, str) else cls.__name__)
    slugs.extend(f"def:{name}" for name in scope_definition_names())
    return sorted(slugs)


def _unknown_feature(slug: str) -> str:
    """The refusal of a slug that names no feature."""
    from mosaic.core.pipeline.graph.resolve import unknown_feature_hint

    return (
        f"Unknown feature '{slug}'. Available: {', '.join(available_slugs())}. "
        f"{unknown_feature_hint(slug)}"
    )


def feature_class_for_slug(slug: str, *, as_json: bool = False) -> "type[Feature]":
    """Resolve a discovery slug (``cls.name``) to its feature class, or exit.

    The lookup itself lives in the graph package, which is where a recipe and a
    lane both need it too; this adds the CLI's own refusal, which lists what is
    available. Three copies of the scan existed -- here, in recipe resolution,
    and in mosaic-api's lane routing -- and a fourth would have been written the
    next time something had to turn a slug into a class.

    A ``def:`` slug names a definition of the definition scope in force, and under
    a ``load=False`` scope its class is the one declared from its sidecar. A
    definition that cannot be read, or a digest that starts more than one version,
    exits with its error.
    """
    from mosaic.core.pipeline.error_kind import ClassifiedError
    from mosaic.core.pipeline.graph import feature_class_for_slug as lookup

    try:
        found = lookup(slug)
    except ClassifiedError as exc:
        fail_classified(exc, as_json=as_json)
    if found is None:
        fail(_unknown_feature(slug))
    return cast("type[Feature]", found)


def build_feature(
    slug: str,
    inputs_json: object | None,
    params_dict: object | None,
    *,
    as_json: bool = False,
) -> "Feature":
    """Construct a runnable feature instance from a slug + JSON inputs/params.

    The construction itself lives in the graph package, which is where a recipe
    is validated and where a plan hashes one -- three constructions would be
    three answers to what a step means. What is here is the CLI's own refusal:
    the available slugs for an unknown one, and which flag to look at for the
    other two, phrased off the ``stage`` the error carries rather than by
    reading its text.
    """
    from mosaic.core.pipeline.graph import StepBuildError
    from mosaic.core.pipeline.graph import build_feature as construct

    try:
        return construct(slug, inputs_json, params_dict)
    except StepBuildError as exc:
        if exc.stage == "slug":
            message = _unknown_feature(slug)
        elif exc.stage == "params":
            message = f"Invalid --params for '{slug}': {exc.detail}"
        elif inputs_json is None:
            message = (
                f"Feature '{slug}' does not read from tracks by default; pass "
                "--inputs naming the upstream's storage directory under features/ "
                """(e.g. --inputs '[{"feature":"speed-angvel__from__tracks"}]')."""
            )
        else:
            message = f"Invalid --inputs for '{slug}': {exc.detail}"
        fail_classified(exc, as_json=as_json, message=message)
