"""Find the entry points that installed packages declare, and load one of them.

A package extends mosaic by declaring an entry point in a group such as
``mosaic.sequence_heads``. :func:`installed_entry_points` lists a group's entry
points by name without importing any of them. :func:`load_entry_point` imports one
and checks what it holds against the type the group expects, and raises
:class:`EntryPointRefused` naming the entry point's :class:`InstalledOrigin` when
the import fails or the object is not of that type. A caller decides what a refusal
costs: it raises it, or records it and carries on.

:func:`load_installed_classes` fills a registry of classes from a group, one class per
entry point, for a registry whose :class:`ClassGroup` says how its keys and its entry
point names relate. It records each refusal in the registry's :class:`InstalledState`
and raises none, so a package that fails does not take the built-ins down with it.

This module imports the standard library only, so ``core`` and the feature library
share it without importing each other.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, field
from importlib.metadata import EntryPoint, entry_points
from typing import Final, Literal, Self, overload

__all__ = [
    "NAMESPACED_NAME",
    "ClassGroup",
    "EntryPointRefused",
    "InstalledOrigin",
    "InstalledState",
    "builtin_classes",
    "installed_entry_points",
    "load_entry_point",
    "load_installed_classes",
    "qualified_name",
]

NAMESPACED_NAME: Final = re.compile(r"[a-z0-9]+(_[a-z0-9]+)*__[a-z0-9_]+")
"""An installed format: a namespace and a name joined by ``__``."""

_VERSION: Final = re.compile(r"[0-9]+(\.[0-9]+)*")
"""A class's version, the segment that a run id carries."""

_LOAD_LOCK: Final = threading.RLock()
"""One lock for every group, so two loads that reach into each other cannot deadlock."""


@dataclass(frozen=True, slots=True)
class InstalledOrigin:
    """Where an installed object comes from: its entry point and its distribution.

    Attributes:
        group: The entry point group.
        name: The entry point's name.
        distribution: The name of the distribution that declares it, blank when
            unknown.
        version: The distribution's version, blank when unknown.
        value: The object reference the entry point names, ``module:attribute``.
    """

    group: str
    name: str
    distribution: str
    version: str
    value: str

    @classmethod
    def from_entry_point(cls, found: EntryPoint) -> Self:
        """Read the origin of *found*, with a blank distribution when it has none."""
        distribution = found.dist
        return cls(
            group=found.group,
            name=found.name,
            distribution=distribution.name if distribution is not None else "",
            version=distribution.version if distribution is not None else "",
            value=found.value,
        )

    def distribution_cell(self) -> str:
        """Return ``<distribution> <version>``, as an index records it, or blank."""
        return f"{self.distribution} {self.version}".strip()

    def describe(self) -> str:
        """Return the entry point and its distribution, as a refusal names them."""
        owner = (
            f"distribution {self.distribution!r}"
            if self.distribution
            else "an unknown distribution"
        )
        return f"entry point {self.name!r} of {owner}"


class EntryPointRefused(ValueError):
    """An entry point cannot be loaded or holds an object of the wrong type."""


def installed_entry_points(group: str) -> dict[str, tuple[EntryPoint, ...]]:
    """Return the entry points of *group* by name, sorted by name, none loaded.

    A name that two installed packages declare maps to both entry points, so the
    caller can refuse the ambiguity and name each origin.
    """
    by_name: dict[str, list[EntryPoint]] = {}
    for found in entry_points(group=group):
        by_name.setdefault(found.name, []).append(found)
    return {name: tuple(by_name[name]) for name in sorted(by_name)}


@overload
def load_entry_point[Expected](
    found: EntryPoint, expected: type[Expected], *, subclass: Literal[False] = False
) -> Expected: ...


@overload
def load_entry_point[Expected](
    found: EntryPoint, expected: type[Expected], *, subclass: Literal[True]
) -> type[Expected]: ...


def load_entry_point[Expected](
    found: EntryPoint, expected: type[Expected], *, subclass: bool = False
) -> Expected | type[Expected]:
    """Load *found* and return what it names when that is what *expected* asks for.

    Args:
        found: The entry point to import.
        expected: The type of the object, or, with *subclass*, the base class of
            the class, that the entry point must name.
        subclass: Whether the entry point names a class that subclasses *expected*
            instead of an instance of it.

    Returns:
        The loaded object: an instance of *expected*, or with *subclass* a class
        that subclasses it.

    Raises:
        EntryPointRefused: The import raises an exception or exits, or the object is
            not what *expected* asks for. The message names the entry point and its
            distribution, and includes the exit code when the import exits.
    """
    origin = InstalledOrigin.from_entry_point(found).describe()
    try:
        loaded = found.load()
    except SystemExit as error:
        msg = f"{origin} could not be loaded: SystemExit: exit code {error.code}"
        raise EntryPointRefused(msg) from error
    except Exception as error:
        msg = f"{origin} could not be loaded: {type(error).__name__}: {error}"
        raise EntryPointRefused(msg) from error
    if not subclass:
        if not isinstance(loaded, expected):
            msg = f"{origin} is a {type(loaded).__name__}, not a {expected.__name__}"
            raise EntryPointRefused(msg)
        return loaded
    if not isinstance(loaded, type):
        msg = (
            f"{origin} is a {type(loaded).__name__}, not a {expected.__name__} subclass"
        )
        raise EntryPointRefused(msg)
    if not issubclass(loaded, expected):
        msg = f"{origin} is the class {loaded.__name__}, not a {expected.__name__} subclass"
        raise EntryPointRefused(msg)
    return loaded


def qualified_name(cls: type) -> str:
    """Return *cls* spelled as ``module.qualname``."""
    return f"{cls.__module__}.{cls.__qualname__}"


def builtin_classes[Key, Registered: type](
    registry: Mapping[Key, Registered],
) -> dict[Key, Registered]:
    """Return the entries of *registry* whose class lives under ``mosaic.``.

    A class that a notebook, a test or an installed package registers is not one.
    """
    return {
        key: cls
        for key, cls in registry.items()
        if cls.__module__.startswith("mosaic.")
    }


@dataclass(slots=True)
class InstalledState:
    """What the load of one group has found.

    One instance per group is mutated in place for the life of the process.

    Attributes:
        origins: The entry point of each accepted installed class, by its name.
        refusals: The message of each refused entry point, by the name it declares.
        loaded: Whether the load has run.
        loading: Whether a thread is running the load now.
    """

    origins: dict[str, InstalledOrigin] = field(
        default_factory=dict[str, InstalledOrigin]
    )
    refusals: dict[str, str] = field(default_factory=dict[str, str])
    loaded: bool = False
    loading: bool = False

    def load_once(self, load: Callable[[], None]) -> None:
        """Run *load* on the first call of the process.

        A second thread waits for the load. A call made while the load runs on the
        same thread, from a plugin module that reads the registry as it is imported,
        returns without loading again.
        """
        if self.loaded:
            return
        with _LOAD_LOCK:
            if self.loaded or self.loading:
                return
            self.loading = True
            try:
                load()
            finally:
                self.loading = False
                self.loaded = True


@dataclass(frozen=True, slots=True, kw_only=True)
class ClassGroup[Key: Hashable, Base]:
    """An entry point group that fills a registry of classes.

    Attributes:
        group: The entry point group's name.
        noun: What a refusal calls one registered key, such as ``"format"``.
        base: The class that every registered class subclasses.
        registry: The registry, by its own keys.
        state: What the load records.
        register: The registry's own registration, which raises ``ValueError`` when
            another class holds the key.
        spell: A key as the entry point name that declares it.
        key_of: The key that an entry point name declares, or ``None`` when the name
            cannot declare one.
        name_problem: Why a name breaks the group's naming rule, or ``None``.
        class_problem: Why the class cannot be registered under the name, as the end
            of a sentence about the class, or ``None``. The mapping holds the
            registrations that are settled when the class is decided.
    """

    group: str
    noun: str
    base: type[Base]
    registry: dict[Key, type[Base]]
    state: InstalledState
    register: Callable[[type[Base]], object]
    spell: Callable[[Key], str]
    key_of: Callable[[str], Key | None]
    name_problem: Callable[[str], str | None]
    class_problem: Callable[[str, type[Base], Mapping[Key, type[Base]]], str | None]


class _ClassLoad[Key: Hashable, Base]:
    """One load of a group: the entry points, and which keys are provisional.

    A plugin module may decorate several classes, so importing it for one entry
    point can register keys that other entry points name. A key is provisional while
    the entry point of that name, which names its class, has not been decided. A key
    whose name is decided already, or that no entry point of its own name names, is
    refused: a name refused without an import, because it is declared twice, breaks
    the naming rule or is a built-in's, stays refused with its own message when a
    later module decorates its class.
    """

    def __init__(self, group: ClassGroup[Key, Base]) -> None:
        self.group = group
        self.builtin = frozenset(builtin_classes(group.registry))
        self.builtin_names = frozenset(group.spell(key) for key in self.builtin)
        self.declared = installed_entry_points(group.group)
        self.provisional: set[Key] = set()
        self.undecided = set(self.declared)

    def run(self) -> None:
        """Decide each entry point in the order of its name.

        An error that no check foresaw refuses the entry point it came from, with
        the keys it added removed, and the load goes on with the next.
        """
        for name, found in self.declared.items():
            self.undecided.discard(name)
            before = frozenset(self.group.registry)
            try:
                self._decide(name, found)
            except Exception as error:
                owners = " and ".join(
                    InstalledOrigin.from_entry_point(each).describe() for each in found
                )
                message = (
                    f"{owners} could not be decided: {type(error).__name__}: {error}"
                )
                added = frozenset(self.group.registry) - before
                self.refuse(name, message, added | self._own_keys(name))

    def _decide(self, name: str, found: tuple[EntryPoint, ...]) -> None:
        """Accept or refuse the entry points that declare *name*."""
        first = found[0]
        if len(found) > 1:
            self.refuse(name, self._twice(name, found), self._own_keys(name))
        elif name in self.builtin_names:
            self.refuse(
                name, self._refusal(first, f"names a built-in {self.group.noun}")
            )
        elif (problem := self.group.name_problem(name)) is not None:
            self.refuse(name, self._refusal(first, problem), self._own_keys(name))
        else:
            self._load(name, first)

    def refuse(
        self, name: str, message: str, discard: frozenset[Key] = frozenset()
    ) -> None:
        """Record *message* under *name* and remove the keys of *discard*."""
        state = self.group.state
        state.refusals[name] = message
        _ = state.origins.pop(name, None)
        for key in discard:
            if key in self.builtin:
                continue
            _ = self.group.registry.pop(key, None)
            _ = state.origins.pop(self.group.spell(key), None)
            self.provisional.discard(key)

    def _own_keys(self, name: str) -> frozenset[Key]:
        """The key of *name* when an earlier module left it provisional."""
        return frozenset(k for k in self.provisional if self.group.spell(k) == name)

    @staticmethod
    def _refusal(found: EntryPoint, reason: str) -> str:
        return f"{InstalledOrigin.from_entry_point(found).describe()} {reason}."

    def _twice(self, name: str, found: tuple[EntryPoint, ...]) -> str:
        origins = " and ".join(
            InstalledOrigin.from_entry_point(each).describe() for each in found
        )
        return (
            f"The {self.group.noun} {name!r} is declared twice in the group "
            f"{self.group.group!r}, by {origins}. Neither is registered."
        )

    def _declared_class(self, name: str, registered: type[object]) -> bool:
        """Does the entry point named *name* name *registered*?"""
        return any(
            each.module == registered.__module__
            and each.attr == registered.__qualname__
            for each in self.declared.get(name, ())
        )

    def _load(self, name: str, found: EntryPoint) -> None:
        group = self.group
        origin = InstalledOrigin.from_entry_point(found)
        before = frozenset(group.registry)
        try:
            cls = load_entry_point(found, group.base, subclass=True)
        except EntryPointRefused as error:
            added = frozenset(group.registry) - before
            self.refuse(name, str(error), added | self._own_keys(name))
            return
        added = frozenset(group.registry) - before
        settled = {
            key: group.registry[key]
            for key in before - self.provisional
            if key in group.registry
        }
        problem = self._problem(origin, name, cls, settled)
        if problem is None:
            try:
                _ = group.register(cls)
            except ValueError as error:
                problem = self._refusal(
                    found, f"cannot register {cls.__name__}: {error}"
                )
        if problem is not None:
            self.refuse(name, problem, added | self._own_keys(name))
            return
        group.state.origins[name] = origin
        _ = group.state.refusals.pop(name, None)
        self.provisional -= {k for k in self.provisional if group.spell(k) == name}
        own = group.key_of(name)
        for key in sorted(added - {own}, key=str):
            registered = group.registry[key]
            spelled = group.spell(key)
            if spelled in self.undecided and self._declared_class(spelled, registered):
                self.provisional.add(key)
                continue
            message = (
                f"{origin.describe()} registered the {group.noun} {spelled!r}, which "
                f"no entry point of the group {group.group!r} names. "
                "It is not registered."
            )
            if spelled not in self.undecided:
                message = group.state.refusals.get(spelled, message)
            self.refuse(spelled, message, frozenset({key}))

    def _problem(
        self,
        origin: InstalledOrigin,
        name: str,
        cls: type[Base],
        settled: Mapping[Key, type[Base]],
    ) -> str | None:
        """Why *cls* cannot be registered under *name*, or ``None``."""
        problem = self.group.class_problem(name, cls, settled)
        if problem is None:
            version = getattr(cls, "version", "")
            if isinstance(version, str) and _VERSION.fullmatch(version):
                return None
            problem = f"whose version {version!r} does not match {_VERSION.pattern!r}"
        return f"{origin.describe()} names {cls.__name__}, {problem}."


def load_installed_classes[Key: Hashable, Base](group: ClassGroup[Key, Base]) -> None:
    """Load every entry point of *group* in the order of its name.

    The entry point's object is a subclass of ``group.base``. An entry point is
    refused, with its message recorded under its name, when:

    - two entry points declare the name, or the name is a built-in's or breaks the
      group's naming rule;
    - it cannot be loaded, names an object that is not a class, or a class that is
      not a subclass of ``group.base``;
    - ``group.class_problem`` objects to the class, or its ``version`` does not match
      the pattern that a run id carries;
    - its registration is refused, because a class of another module holds the key.

    A plugin module may decorate several classes with the registry's decorator. A
    key that the import of an entry point's module adds is therefore kept when the
    entry point of the same name names the same class and has not been decided yet,
    and still passes that entry point's checks when its name comes up. Any other key
    is refused and removed, and so is every key that the import of a refused entry
    point added. A key whose name was refused earlier keeps that refusal's message.
    An error that none of these checks foresaw refuses only the entry point it came
    from. The outcome depends on the entry points alone, not on which of a module's
    entry points loads first. An accepted class is registered explicitly, so a key
    removed earlier returns when its own entry point is accepted, although its
    module is cached.
    """
    _ClassLoad(group).run()
