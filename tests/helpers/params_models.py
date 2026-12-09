"""Every shipped ``Params`` model, found by walking the subclasses of ``Params``.

A model is found once its module is imported, so a caller registers the ops, and
imports any module that no registry reaches, before it asks.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mosaic.core.params import Params


def params_models() -> dict[str, type["Params"]]:
    """Return every shipped ``Params`` subclass, keyed by qualified name.

    Walks ``__subclasses__()`` transitively rather than reading the op and
    feature registries, which hold 62 between them and reach neither the
    converters nor the ``*_template`` modules.

    Two kinds of subclass are skipped. A model declared by a test module is a
    fixture rather than a shipped parameter model, so the walk keeps only
    ``mosaic.*``. Pydantic mints a concrete class for each parametrization of a
    generic model, named ``GlobalModelParams[KMeansModelArtifact]`` and carrying
    the generic's own fields, so the walk descends through those and records
    them under the generic's name instead.
    """
    from mosaic.core.params import Params

    models: dict[str, type[Params]] = {}
    seen: set[type[Params]] = set()
    pending: list[type[Params]] = list(Params.__subclasses__())
    while pending:
        model = pending.pop()
        if model in seen:
            continue
        seen.add(model)
        pending.extend(model.__subclasses__())
        if not model.__module__.startswith("mosaic."):
            continue
        if "[" in model.__qualname__:
            continue
        held = models.get(model.__qualname__, model)
        clash = (
            f"{model.__module__}.{model.__qualname__} and "
            f"{held.__module__}.{held.__qualname__} share one key; one of them "
            f"would go unchecked"
        )
        assert held is model, clash
        models[model.__qualname__] = model
    return models
