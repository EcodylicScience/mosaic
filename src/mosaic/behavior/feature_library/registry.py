"""The feature registry, and the features that installed packages add to it.

A built-in feature registers when :mod:`mosaic.behavior.feature_library` imports
its module, and :func:`register_feature` registers a class of a notebook or a
script. An installed package declares a feature class in the entry point group
``mosaic.features``, under the feature's ``name``, which is
``<namespace>__<name>``. :func:`ensure_features_registered` loads those once per
process, after the built-ins.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from importlib import import_module
from typing import Final, TypeVar, cast, get_args

from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.types import Feature
from mosaic.entry_points import (
    ClassGroup,
    InstalledOrigin,
    InstalledState,
    builtin_classes,
    carry_registration,
    load_installed_classes,
    loading_entry_point,
    qualified_name,
    unnamed_registration,
)

__all__ = [
    "FEATURES",
    "FEATURE_GROUP",
    "INSTALLED_STATE",
    "builtin_features",
    "ensure_features_registered",
    "feature_class_problem",
    "feature_distribution",
    "feature_origin",
    "feature_restorer",
    "on_registration",
    "refused_features",
    "register_feature",
]

FEATURE_GROUP: Final = "mosaic.features"
"""The entry point group in which an installed package declares features."""

_PART: Final = r"[a-z0-9]+(-[a-z0-9]+)*"
_INSTALLED_NAME: Final = re.compile(rf"({_PART})__({_PART})")

FEATURES: dict[str, type[Feature]] = {}
"""The registered feature classes.

A class whose ``name`` holds ``__``, as an installed feature's does, is keyed by
its ``name``. Every other class is keyed by its class name.
"""

INSTALLED_STATE: Final = InstalledState()
"""What the load of the ``mosaic.features`` group has found."""

_F = TypeVar("_F", bound=Feature)

_listeners: list[Callable[[], None]] = []


def on_registration(listener: Callable[[], None]) -> None:
    """Call *listener* after each later registration, once however often added.

    What is built from the whole registry and cached, such as a step catalog,
    drops its cache here.
    """
    if listener not in _listeners:
        _listeners.append(listener)


def register_feature(cls: type[_F]) -> type[_F]:
    """Register a feature class, for :data:`FEATURES` and every lookup by name.

    A class of the same module and qualified name replaces the registered one, so
    a notebook cell that defines and registers its feature keeps working when it
    is run again. A class of another module or qualified name cannot take a key
    or a ``name`` that is held, because a feature's runs are stored under its
    ``name`` and a second class would write beside the first's.

    A module that an entry point of another group imports, such as a converter's
    or a sequence head's, may register a feature. That feature follows the entry points of
    ``mosaic.features``: it is registered when one of them names the class and the
    class passes their checks, and refused otherwise. Until the group has loaded,
    its load decides, also for an import that the load itself causes, as the check
    of a sequence classifier imports the installed heads. After that, a key that is
    not registered stays out, and :func:`refused_features` records why.

    Raises:
        ValueError: when another class holds the class's key or its ``name``,
            naming both.
    """
    declared: object = getattr(cls, "name", None)
    name = declared if isinstance(declared, str) else None
    key = name if name is not None and "__" in name else cls.__name__
    stale: list[str] = []
    for held_key, held in FEATURES.items():
        if held_key != key and (name is None or getattr(held, "name", None) != name):
            continue
        if qualified_name(held) != qualified_name(cls):
            taken = (
                f"the name {name!r}"
                if name is not None and getattr(held, "name", None) == name
                else f"the registry key {key!r}"
            )
            raise ValueError(
                f"{taken} is registered to {qualified_name(held)}, and "
                f"{qualified_name(cls)} cannot take it. Give the feature a name "
                "of its own."
            )
        if held_key != key:
            stale.append(held_key)
    origin = loading_entry_point()
    # What another group's import registers is the load's of this group to decide,
    # whether that import runs before the load or during it.
    foreign = (
        origin is not None
        and origin.group != FEATURE_GROUP
        and not cls.__module__.startswith("mosaic.")
        and key not in FEATURES
        and not stale
    )
    if origin is not None and foreign and INSTALLED_STATE.loaded:
        _ = INSTALLED_STATE.refusals.setdefault(
            key, unnamed_registration(origin, "feature", key, FEATURE_GROUP)
        )
        return cls
    for held_key in stale:
        del FEATURES[held_key]
    FEATURES[key] = cls
    if foreign:
        carry_registration(FEATURES, key)
    for listener in _listeners:
        listener()
    return cls


def feature_restorer() -> Callable[[], None]:
    """What puts back every feature that :data:`FEATURES` holds now.

    Calling the result restores each key that was since replaced or removed,
    leaves each added key, and calls the listeners of :func:`on_registration`. The
    added keys come last, so that a lookup by ``name`` finds a restored feature
    before an added one of that name.
    """
    held = dict(FEATURES)

    def restore() -> None:
        added = {key: cls for key, cls in FEATURES.items() if key not in held}
        FEATURES.clear()
        FEATURES.update(held)
        FEATURES.update(added)
        for listener in _listeners:
            listener()

    return restore


def ensure_features_registered() -> None:
    """Register every built-in feature, then every installed one, once.

    The built-ins register as :mod:`mosaic.behavior.feature_library` is imported.
    The features that installed packages declare in the group ``mosaic.features``
    load on the first call of the process, after them. An entry point that cannot
    be registered is recorded in :func:`refused_features` and raises nothing here,
    so a package that fails does not take the built-ins down with it
    (:func:`~mosaic.entry_points.load_installed_classes`).

    A call made while the load runs on the same thread, from a plugin module that
    looks up a feature as it is imported, returns without loading again.
    """
    _ = import_module("mosaic.behavior.feature_library")
    INSTALLED_STATE.load_once(_load_installed_features)


def _installed_name_problem(name: str) -> str | None:
    """Why *name* cannot name an installed feature, or ``None``."""
    match = _INSTALLED_NAME.fullmatch(name)
    if match is None:
        return (
            "does not name a namespace and a name joined by '__', each of "
            "lowercase letters and digits in words joined by single hyphens"
        )
    if "from" in (match[1], match[3]):
        # A storage name is <slug>__from__<inputs>, so '__from' at its end would
        # be read back as the boundary.
        return "uses 'from' as a part, which a storage directory name reserves"
    return None


def feature_class_problem(cls: type[object]) -> str | None:
    """Why *cls* lacks what a feature declares, as the end of a sentence, or ``None``.

    ``Feature`` is a protocol with data members, which no class can be checked
    against by ``issubclass``, so the attributes and methods are checked one by
    one. The class's step catalog entry is then built, because one that cannot be
    built would break the catalog of every feature.
    """
    from pydantic import BaseModel

    from mosaic.core.params import Params
    from mosaic.core.pipeline.graph.resolve import catalog_problem

    for attribute, expected in (
        ("name", str),
        ("version", str),
        ("parallelizable", bool),
        ("scope_dependent", bool),
        ("accepts_overlap", bool),
        ("emits", str),
        ("consumed_roots", tuple),
    ):
        if not hasattr(cls, attribute):
            return f"which declares no {attribute!r}"
        value: object = getattr(cls, attribute)
        if not isinstance(value, expected):
            return f"whose {attribute!r} is {value!r}, not a {expected.__name__}"
    levels = get_args(EmitsLevel.__value__)
    emits: object = getattr(cls, "emits")
    if emits not in levels:
        return f"whose 'emits' is {emits!r}, not one of {', '.join(levels)}"
    for attribute, base in (("Inputs", BaseModel), ("Params", Params)):
        model: object = getattr(cls, attribute, None)
        if not (isinstance(model, type) and issubclass(model, base)):
            return f"which declares no {attribute!r} model"
    for method in ("load_state", "fit", "save_state", "apply"):
        if not callable(getattr(cls, method, None)):
            return f"which has no method {method!r}"
    problem = catalog_problem(cls)
    if problem is not None:
        return f"which the step catalog cannot read: {problem}"
    return None


def _installed_class_problem(
    name: str, cls: type[Feature], settled: Mapping[str, type[Feature]]
) -> str | None:
    """Why *cls* cannot be the installed feature *name*, or ``None``."""
    _ = settled
    declared: object = getattr(cls, "name", None)
    if declared != name:
        return f"whose name is {declared!r}, not {name!r}"
    return feature_class_problem(cls)


def _load_installed_features() -> None:
    """Load every entry point of ``mosaic.features``.

    The entry point's name is the feature's ``name``, which the namespace rule
    gives a ``__`` that no built-in holds. The class that the loader checks
    against is ``object``, because no class can be checked against the
    ``Feature`` protocol by ``issubclass``, and :func:`feature_class_problem`
    checks what the protocol declares.
    """
    load_installed_classes(
        ClassGroup[str, Feature](
            group=FEATURE_GROUP,
            noun="feature",
            base=cast("type[Feature]", cast(object, object)),
            registry=FEATURES,
            state=INSTALLED_STATE,
            register=register_feature,
            spell=str,
            key_of=str,
            name_problem=_installed_name_problem,
            class_problem=_installed_class_problem,
            removes_refused_class=True,
        )
    )


def feature_origin(name: str) -> InstalledOrigin | None:
    """Return the entry point and distribution of an installed feature.

    ``None`` for a built-in, and for a class that a caller registered in Python.
    """
    ensure_features_registered()
    return INSTALLED_STATE.origins.get(name)


def feature_distribution(cls: type[object]) -> str:
    """Return ``<distribution> <version>`` of the package that supplied *cls*.

    Blank for a built-in, a definition and a class registered in Python, also one
    that holds no registration under an installed feature's name.
    """
    name: object = getattr(cls, "name", None)
    if not isinstance(name, str) or "__" not in name:
        return ""
    origin = feature_origin(name)
    if origin is None or FEATURES.get(name) is not cls:
        return ""
    return origin.distribution_cell()


def refused_features() -> dict[str, str]:
    """Return each refused entry point's name and the message that says why."""
    ensure_features_registered()
    return dict(INSTALLED_STATE.refusals)


def builtin_features() -> dict[str, type[Feature]]:
    """Return the features that ship with mosaic, by class name.

    The generated reference and the README counts read this set, and so do not
    change with what a process has registered or installed.
    """
    ensure_features_registered()
    return builtin_classes(FEATURES)
