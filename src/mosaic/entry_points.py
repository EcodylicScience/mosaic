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
:func:`load_installed_instances` does the same for a registry of objects, such as
track schemas, and lets a module that it imports register classes of another
registry: :func:`loading_entry_point` names the entry point being imported, and
:func:`carry_registration` keeps such a class until the load of its registry decides
it.

This module imports the standard library only, so ``core`` and the feature library
share it without importing each other.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable, Generator, Hashable, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib.metadata import EntryPoint, entry_points
from typing import Final, Literal, Self, overload, override

__all__ = [
    "NAMESPACED_NAME",
    "ClassGroup",
    "EntryPointRefused",
    "InstalledOrigin",
    "InstalledState",
    "InstanceGroup",
    "builtin_classes",
    "carry_registration",
    "drop_carried_registrations",
    "installed_entry_points",
    "load_entry_point",
    "load_installed_classes",
    "load_installed_instances",
    "loading_entry_point",
    "qualified_name",
    "unnamed_registration",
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


class _Loading(threading.local):
    """The entry point that the current thread is importing."""

    origin: InstalledOrigin | None = None


_LOADING: Final = _Loading()


@dataclass(frozen=True, slots=True)
class _Carried:
    """A key that the import of another group's entry point added to a registry."""

    origin: InstalledOrigin
    registry: object
    key: Hashable
    remove: Callable[[], None]


_CARRIED: Final[list[_Carried]] = []


def loading_entry_point() -> InstalledOrigin | None:
    """Return the entry point that :func:`load_entry_point` is importing, if any.

    The answer is the current thread's, for every caller of that function.
    """
    return _LOADING.origin


@contextmanager
def _importing(origin: InstalledOrigin) -> Generator[None]:
    """Record *origin* as the entry point that the current thread is importing."""
    outer = _LOADING.origin
    _LOADING.origin = origin
    try:
        yield
    finally:
        _LOADING.origin = outer


def carry_registration[Key: Hashable, Value](
    registry: dict[Key, Value], key: Key
) -> None:
    """Keep *key* of *registry* for the load of the registry's own group to decide.

    Called by a registration that happens while another group's entry point is
    imported, which that group's load does not see. A refusal of the importing
    entry point removes the key.
    """
    origin = _LOADING.origin
    if origin is None:
        return

    def remove() -> None:
        _ = registry.pop(key, None)

    _CARRIED.append(_Carried(origin, registry, key, remove))


def drop_carried_registrations(
    origin: InstalledOrigin | None = None, *, registry: object = None
) -> list[tuple[InstalledOrigin, Hashable]]:
    """Forget the carried registrations of *origin* or of *registry*.

    With *origin*, the keys are removed from their registries. With *registry*,
    they stay, and are returned with the entry point that added each.
    """
    taken = [
        each
        for each in _CARRIED
        if (origin is None or each.origin == origin)
        and (registry is None or each.registry is registry)
    ]
    for each in taken:
        _CARRIED.remove(each)
        if origin is not None:
            each.remove()
    return [(each.origin, each.key) for each in taken]


def unnamed_registration(
    origin: InstalledOrigin, noun: str, spelled: str, group: str
) -> str:
    """The refusal of a key that no entry point of its group names.

    Args:
        origin: The entry point whose import registered the key.
        noun: What the registry's group calls one key, such as ``"format"``.
        spelled: The key as an entry point name would declare it.
        group: The entry point group of the registry.
    """
    return (
        f"{origin.describe()} registered the {noun} {spelled!r}, which no entry "
        f"point of the group {group!r} names. It is not registered."
    )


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
    source = InstalledOrigin.from_entry_point(found)
    origin = source.describe()
    try:
        with _importing(source):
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
        decide: While the load runs, decides the entry point of a name ahead of
            its turn, and does nothing for a name that is decided or unknown.
    """

    origins: dict[str, InstalledOrigin] = field(
        default_factory=dict[str, InstalledOrigin]
    )
    refusals: dict[str, str] = field(default_factory=dict[str, str])
    loaded: bool = False
    loading: bool = False
    decide: Callable[[str], None] | None = None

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
        removes_refused_class: Whether a refused name also loses the key that holds
            a class of the package its entry point names, when a caller's import of
            the module registered it before the load. Set where a refused class must
            not be usable. A key that a refused entry point added and that no entry
            point names then records why it is absent.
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
    removes_refused_class: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class InstanceGroup[Base]:
    """An entry point group that fills a registry of objects, by their names.

    Attributes:
        group: The entry point group's name.
        noun: What a refusal calls one registered name, such as ``"track schema"``.
        base: The type of every registered object.
        registry: The registry.
        state: What the load records.
        builtin_names: The names that ship with mosaic.
        register: Registers an object as a module registers it, given the module
            of the entry point. Raises ``ValueError`` when it cannot.
        name_problem: Why a name breaks the group's naming rule, or ``None``.
        object_problem: Why the object cannot be registered under the name, as the
            end of a sentence about it, or ``None``.
        requires: The name that must be decided before the object registers, or
            ``None``.
    """

    group: str
    noun: str
    base: type[Base]
    registry: dict[str, Base]
    state: InstalledState
    builtin_names: frozenset[str]
    register: Callable[[Base, str], None]
    name_problem: Callable[[str], str | None]
    object_problem: Callable[[str, Base], str | None]
    requires: Callable[[Base], str | None]


class _Load:
    """One load of a group: which entry points exist and which are decided.

    A subclass loads one entry point and says which keys a refusal removes.
    """

    def __init__(
        self,
        group: str,
        noun: str,
        state: InstalledState,
        builtin_names: frozenset[str],
        name_problem: Callable[[str], str | None],
    ) -> None:
        self.group_name = group
        self.noun = noun
        self.state = state
        self.builtin_names = builtin_names
        self.name_problem = name_problem
        self.declared = installed_entry_points(group)
        self.undecided = set(self.declared)

    def run(self) -> None:
        """Decide each entry point in the order of its name."""
        self.state.decide = self.decide
        try:
            for name in self.declared:
                self.decide(name)
        finally:
            self.state.decide = None

    def decide(self, name: str) -> None:
        """Decide the entry point of *name*, unless it is decided or unknown.

        An error that no check foresaw refuses the entry point it came from, with
        the keys it added removed, and the load goes on with the next.
        """
        if name not in self.undecided:
            return
        self.undecided.discard(name)
        found = self.declared[name]
        before = self._keys()
        try:
            self._decide(name, found)
        except Exception as error:
            owners = " and ".join(
                InstalledOrigin.from_entry_point(each).describe() for each in found
            )
            message = f"{owners} could not be decided: {type(error).__name__}: {error}"
            self._refuse_after(name, message, before)

    def _decide(self, name: str, found: tuple[EntryPoint, ...]) -> None:
        """Accept or refuse the entry points that declare *name*."""
        first = found[0]
        if len(found) > 1:
            self._refuse_after(name, self._twice(name, found), self._keys())
        elif name in self.builtin_names:
            self._refuse_name(
                name, self._refusal(first, f"names a built-in {self.noun}")
            )
        elif (problem := self.name_problem(name)) is not None:
            self._refuse_after(name, self._refusal(first, problem), self._keys())
        else:
            self._load(name, first)

    def _keys(self) -> frozenset[object]:
        """The keys of the registry now."""
        raise NotImplementedError

    def _load(self, name: str, found: EntryPoint) -> None:
        raise NotImplementedError

    def _refuse_after(self, name: str, message: str, before: frozenset[object]) -> None:
        """Refuse *name* and remove what was added since *before*."""
        raise NotImplementedError

    def _refuse_name(self, name: str, message: str) -> None:
        """Record *message* under *name*."""
        self.state.refusals[name] = message
        _ = self.state.origins.pop(name, None)

    @staticmethod
    def _refusal(found: EntryPoint, reason: str) -> str:
        return f"{InstalledOrigin.from_entry_point(found).describe()} {reason}."

    def _twice(self, name: str, found: tuple[EntryPoint, ...]) -> str:
        origins = " and ".join(
            InstalledOrigin.from_entry_point(each).describe() for each in found
        )
        return (
            f"The {self.noun} {name!r} is declared twice in the group "
            f"{self.group_name!r}, by {origins}. Neither is registered."
        )


class _InstanceLoad[Base](_Load):
    """One load of a group of objects.

    A name that a module registers beside the entry points is kept. A name whose
    entry point is refused is removed, unless it was registered before the load,
    and so is every name and every carried key that the import of a refused entry
    point added.
    """

    def __init__(self, group: InstanceGroup[Base]) -> None:
        super().__init__(
            group.group,
            group.noun,
            group.state,
            group.builtin_names,
            group.name_problem,
        )
        self.group = group
        self.initial = frozenset(group.registry)

    @override
    def _keys(self) -> frozenset[object]:
        return frozenset(self.group.registry)

    @override
    def _refuse_after(self, name: str, message: str, before: frozenset[object]) -> None:
        self._refuse_name(name, message)
        for each in self.declared[name]:
            _ = drop_carried_registrations(InstalledOrigin.from_entry_point(each))
        added = {key for key in self.group.registry if key not in before}
        if name not in self.initial:
            added.add(name)
        for key in added - self.state.origins.keys():
            _ = self.group.registry.pop(key, None)

    @override
    def _load(self, name: str, found: EntryPoint) -> None:
        group = self.group
        origin = InstalledOrigin.from_entry_point(found)
        before = self._keys()
        try:
            loaded = load_entry_point(found, group.base)
            required = group.requires(loaded)
            if required is not None:
                self.decide(required)
            problem = group.object_problem(name, loaded)
            if problem is not None:
                problem = self._refusal(found, problem)
            else:
                try:
                    group.register(loaded, found.module)
                except ValueError as error:
                    problem = self._refusal(found, f"cannot register {name!r}: {error}")
        except EntryPointRefused as error:
            problem = str(error)
        if problem is None:
            self.state.origins[name] = origin
            _ = self.state.refusals.pop(name, None)
            return
        self._refuse_after(name, problem, before)


class _ClassLoad[Key: Hashable, Base](_Load):
    """One load of a group of classes: the entry points, and which keys are provisional.

    A plugin module may decorate several classes. Importing it for one entry
    point can then register keys that other entry points name. A key is provisional while
    the entry point of that name, which names its class, has not been decided. A key
    whose name is decided already, or that no entry point of its own name names, is
    refused: a name refused without an import, because it is declared twice, breaks
    the naming rule or is a built-in's, stays refused with its own message when a
    later module decorates its class.
    """

    def __init__(self, group: ClassGroup[Key, Base]) -> None:
        self.group = group
        self.builtin = frozenset(builtin_classes(group.registry))
        super().__init__(
            group.group,
            group.noun,
            group.state,
            frozenset(group.spell(key) for key in self.builtin),
            group.name_problem,
        )
        self.provisional: set[Key] = set()

    @override
    def run(self) -> None:
        """Settle the carried keys, then decide each entry point."""
        self._settle_carried()
        super().run()

    def _settle_carried(self) -> None:
        """Settle the keys that other groups' imports have added to the registry."""
        carried: dict[InstalledOrigin, list[Key]] = {}
        taken = drop_carried_registrations(registry=self.group.registry)
        for origin, carried_key in taken:
            for key in self.group.registry:
                if key == carried_key:
                    carried.setdefault(origin, []).append(key)
        for origin, keys in carried.items():
            self._settle(origin, keys)

    @override
    def _keys(self) -> frozenset[object]:
        return frozenset(self.group.registry)

    @override
    def _refuse_after(self, name: str, message: str, before: frozenset[object]) -> None:
        added = frozenset(k for k in self.group.registry if k not in before)
        self._record_unnamed(name, added)
        self.refuse(name, message, added | self._own_keys(name))

    def _record_unnamed(self, name: str, added: frozenset[Key]) -> None:
        """Record why each of *added* that no entry point names is removed.

        *added* is what the refused entry point of *name* registered. A key that an
        entry point names is left to that entry point's own decision.
        """
        group = self.group
        if not group.removes_refused_class:
            return
        for key in added - self.builtin:
            spelled = group.spell(key)
            if spelled in self.declared:
                continue
            origin = InstalledOrigin.from_entry_point(self.declared[name][0])
            _ = self.state.refusals.setdefault(
                spelled,
                unnamed_registration(origin, group.noun, spelled, group.group),
            )

    def refuse(
        self, name: str, message: str, discard: frozenset[Key] = frozenset()
    ) -> None:
        """Record *message* under *name* and remove the keys of *discard*."""
        state = self.state
        self._refuse_name(name, message)
        for key in discard:
            if key in self.builtin:
                continue
            _ = self.group.registry.pop(key, None)
            _ = state.origins.pop(self.group.spell(key), None)
            self.provisional.discard(key)

    def _own_keys(self, name: str) -> frozenset[Key]:
        """The keys of *name* that a refusal of *name* removes.

        One that an earlier module left provisional and, with
        ``removes_refused_class``, one that holds a class of the top-level package
        that an entry point of *name* names. The entry point may name a re-export,
        and a refusal that loads nothing cannot follow it to the class's module.
        """
        return frozenset(
            key
            for key, registered in self.group.registry.items()
            if self.group.spell(key) == name
            and (
                key in self.provisional
                or (
                    self.group.removes_refused_class
                    and self._in_declared_package(name, registered)
                )
            )
        )

    def _in_declared_package(self, name: str, registered: type[object]) -> bool:
        """Does *registered* come from a package an entry point of *name* names?"""
        package = registered.__module__.partition(".")[0]
        return any(
            each.module.partition(".")[0] == package
            for each in self.declared.get(name, ())
        )

    def _declared_class(self, name: str, registered: type[object]) -> bool:
        """Does the entry point named *name* name *registered*?"""
        return any(
            each.module == registered.__module__
            and each.attr == registered.__qualname__
            for each in self.declared.get(name, ())
        )

    def _settle(self, origin: InstalledOrigin, keys: Iterable[Key]) -> None:
        """Keep provisional or refuse each of *keys*, which *origin*'s import added."""
        group = self.group
        for key in sorted(keys, key=str):
            registered = group.registry[key]
            spelled = group.spell(key)
            if spelled in self.undecided and self._declared_class(spelled, registered):
                self.provisional.add(key)
                continue
            message = unnamed_registration(origin, group.noun, spelled, group.group)
            if spelled not in self.undecided:
                message = self.state.refusals.get(spelled, message)
            self.refuse(spelled, message, frozenset({key}))

    @override
    def _load(self, name: str, found: EntryPoint) -> None:
        group = self.group
        origin = InstalledOrigin.from_entry_point(found)
        before = frozenset(group.registry)
        # The import and the check both run package code, which may import more of
        # it and so register more classes. What was added is read once both are
        # done, so that no class registered in that time goes unsettled.
        try:
            cls = load_entry_point(found, group.base, subclass=True)
            settled = {
                key: group.registry[key]
                for key in before - self.provisional
                if key in group.registry
            }
            problem = self._problem(origin, name, cls, settled)
        except EntryPointRefused as error:
            self._refuse_after(name, str(error), before)
            return
        finally:
            self._settle_carried()
        added = frozenset(group.registry) - before
        if problem is None:
            try:
                # Under this entry point, so that a load that another group's
                # import runs does not take its own registration for that
                # group's.
                with _importing(origin):
                    _ = group.register(cls)
            except ValueError as error:
                problem = self._refusal(
                    found, f"cannot register {cls.__name__}: {error}"
                )
        if problem is not None:
            # The entry point may name a re-export, which its module path does
            # not match, so the class is looked for as well.
            held = frozenset(
                key
                for key, registered in group.registry.items()
                if group.removes_refused_class
                and registered is cls
                and group.spell(key) == name
            )
            self._record_unnamed(name, added)
            self.refuse(name, problem, added | held | self._own_keys(name))
            return
        group.state.origins[name] = origin
        _ = group.state.refusals.pop(name, None)
        self.provisional -= {k for k in self.provisional if group.spell(k) == name}
        own = group.key_of(name)
        self._settle(origin, [key for key in added if key != own])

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
    The same holds for a key that an import registers while a class is imported or
    checked, such as a head that the check of a class looks up: it is settled once
    the check is done.
    With ``group.removes_refused_class``, a refused name also loses the key that
    holds a class of the package its entry point names, when a caller's import of
    the module registered it before the load.
    An error that none of these checks foresaw refuses only the entry point it came
    from. The outcome depends on the entry points alone, not on which of a module's
    entry points loads first. An accepted class is registered explicitly, so a key
    removed earlier returns when its own entry point is accepted, although its
    module is cached.
    """
    _ClassLoad(group).run()


def load_installed_instances[Base](group: InstanceGroup[Base]) -> None:
    """Load every entry point of *group* in the order of its name.

    The entry point's object is an instance of ``group.base``. The entry point is
    refused, with its message recorded under its name, on the terms of
    :func:`load_installed_classes` for its name and its load, and when
    ``group.object_problem`` objects to the object or its registration raises.
    ``group.requires`` names an entry point to decide first. A name that a plugin
    module registers beside the entry points is kept.
    """
    _InstanceLoad(group).run()
