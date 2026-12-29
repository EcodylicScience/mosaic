"""The params of a feature step, built before its feature can be.

A step below an unresolved identity has no built feature, and a plan still asks
what its class would answer under the params the recipe writes
(:func:`~.reach.recipe_reach`, :func:`~.resolve.declared_fit`).
"""

from __future__ import annotations

from collections.abc import Mapping

__all__ = ["written_params"]


def written_params(cls: type, params: Mapping[str, object]) -> object | None:
    """The ``Params`` of *cls* under the params a recipe step writes.

    A field holding a step reference is left out, so the rest is read as the step
    wrote it. Params that do not validate without the reference are built
    unchecked from what the step wrote.

    Args:
        cls: The feature class of the step.
        params: The step's params, as the recipe writes them.

    Returns:
        The built params, or ``None`` when *cls* has no ``Params`` that builds
        from them.
    """
    plain: dict[str, object] = {
        name: value
        for name, value in params.items()
        if not (isinstance(value, Mapping) and "step" in value)
    }
    params_cls: object = getattr(cls, "Params", None)
    build: object = getattr(params_cls, "from_overrides", None)
    if callable(build):
        try:
            return build(plain)
        except Exception:
            # Invalid beside the reference it lacks: read the fields as written.
            pass
    unchecked: object = getattr(params_cls, "model_construct", None)
    if callable(unchecked):
        try:
            return unchecked(**plain)
        except Exception:
            return None
    return None
