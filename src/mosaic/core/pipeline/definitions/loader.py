"""Importing a stored definition under its module name, with its checks.

One :class:`DefinitionFinder` per process, at the front of ``sys.meta_path``,
resolves ``mosaic_definitions`` as a namespace package and
``mosaic_definitions.<name with - as _>__<sha256>`` from the
``feature_definitions`` roots registered with it. Any other name under the package
is refused. Every import of a definition's module, a worker's by name included,
goes through :meth:`_DefinitionLoader.exec_module`. The class it yields therefore
has ``name = "def:<name>"`` and ``__mosaic_definition__``.

A version with helper files is a package. The finder reads the version's sidecar, and
resolves ``<version module>.<helper>`` from the files that the version module's loader
holds. The loader reads and checks the source and every helper that the sidecar names
before it runs one, and no file is read again, also for a helper imported later.
A source handed to :func:`handed_spec`, before it is stored, runs the same way.
The source and every helper run through one function, which compares the registries.

A module refused for changing a registry stays refused for the life of the process.
A key that it added stays in the registry, where a second run of the source would find
it on both sides of the comparison and pass.

At import the module loads the standard library and the store and sidecar modules
only. Executing a definition imports the checks, the registries and the feature
library inside the functions that run it.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.abc
import importlib.machinery
import sys
import threading
import types
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, TypeIs

from pydantic import BaseModel

from mosaic.core.pipeline.definitions.sidecar import (
    DefinitionRef,
    DefinitionSidecar,
    read_sidecar,
    without_display_facts,
)
from mosaic.core.pipeline.definitions.store import (
    DEFINITIONS_PACKAGE,
    MODEL_FIELD,
    DefinitionCorrupt,
    DefinitionInvalid,
    DefinitionFinding,
    DefinitionMismatch,
    DefinitionNameInvalid,
    definition_digest,
    definition_module_name,
    list_versions,
    merged_findings,
)

if TYPE_CHECKING:
    from mosaic.core.json_value import JsonValue
    from mosaic.core.pipeline.types.feature import Feature
    from mosaic.core.pipeline.types.results import DefinitionModel, Result

__all__ = [
    "DEFINITION_MARK",
    "DefinitionFiles",
    "DefinitionFinder",
    "applied_definition",
    "definition_ref_of",
    "definition_run_references",
    "forget_helper_modules",
    "forget_registry_refusals",
    "handed_spec",
    "load_definition",
    "narrow_to_apply",
    "register_definitions_root",
    "remembering_registry_changes",
]

DEFINITION_MARK: Final = "__mosaic_definition__"
"""The class attribute holding a loaded definition's :class:`DefinitionRef`."""

_COMPARED: Final = (
    "class_name",
    "version",
    "flags",
    "inputs",
    "params",
    "attributes",
    "prerequisites",
)
"""The sidecar fields a definition owns, which its loaded class must reproduce.

``summary`` is not one: it is display text, and a class without a docstring of its
own takes it from a toolkit base class, whose docstring may be reworded after the
definition was stored.
"""

_METHODS: Final = ("load_state", "fit", "save_state", "apply")
_DIGEST_SEPARATOR: Final = "__"
_INSTALL_LOCK: Final = threading.Lock()
_REGISTRY_REFUSALS: Final[dict[str, tuple[DefinitionFinding, ...]]] = {}
"""The ``registry`` findings of each module name refused in this process."""


class _PackageLoader(importlib.abc.Loader):
    """Creates the empty ``mosaic_definitions`` package."""

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> None:
        """Use the default module."""
        return None

    def exec_module(self, module: types.ModuleType) -> None:
        """Run nothing: the package holds only the definitions' modules."""


@dataclass(frozen=True)
class DefinitionFiles:
    """The files of one version of a definition, as bytes.

    Attributes:
        path: The path of the source's ``.py``.
        source: The source's bytes.
        helpers: Each helper file's bytes by its module name.
    """

    path: Path
    source: bytes
    helpers: Mapping[str, bytes]

    def helper_path(self, helper: str) -> Path:
        """The path of the file of *helper*, in the directory of the source's stem."""
        return self.path.with_suffix("") / f"{helper}.py"


class _VersionLoader(importlib.abc.Loader):
    """The loader of a version's module, which gives the finder its helpers.

    Args:
        name: The definition's name.
    """

    def __init__(self, name: str) -> None:
        self.name: str = name
        self.files: DefinitionFiles | None = None
        """The files that this loader runs, set before the source is executed."""

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> None:
        """Use the default module."""
        return None

    def run_source(self, module: types.ModuleType, files: DefinitionFiles) -> None:
        """Execute the source of *files* into *module*, as :func:`_execute` does.

        The finder gives the source's helpers from *files*. When the source raises,
        the helper modules that it imported are removed from ``sys.modules``.
        """
        self.files = files
        try:
            _execute(module, files.source, files.path, self.name)
        except BaseException:
            forget_helper_modules(module.__name__)
            raise


class _HandedLoader(_VersionLoader):
    """Executes a version from files that its caller holds, checking no class.

    Args:
        name: The definition's name.
        files: The version's files.
    """

    def __init__(self, name: str, files: DefinitionFiles) -> None:
        super().__init__(name)
        self._handed: DefinitionFiles = files

    def exec_module(self, module: types.ModuleType) -> None:
        """Execute the source into *module*, as :meth:`run_source` does."""
        self.run_source(module, self._handed)


class _HelperLoader(importlib.abc.Loader):
    """Executes one helper file of a version.

    Args:
        name: The definition's name.
        path: The helper's path.
        source: The helper's bytes.
    """

    def __init__(self, name: str, path: Path, source: bytes) -> None:
        self.name: str = name
        self.path: Path = path
        self.source: bytes = source

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> None:
        """Use the default module."""
        return None

    def exec_module(self, module: types.ModuleType) -> None:
        """Execute the helper into *module*, as :func:`_execute` does."""
        _execute(module, self.source, self.path, self.name)


class _DefinitionLoader(_VersionLoader):
    """Executes one stored version of a definition and checks its class.

    Args:
        name: The definition's name.
        digest: The full SHA-256 that names the version, over the source and its
            helper files.
        path: The version's ``.py``, beside its ``.json`` sidecar.
        sidecar: The sidecar, read by the finder, which describes this version.
    """

    def __init__(
        self, name: str, digest: str, path: Path, sidecar: DefinitionSidecar
    ) -> None:
        super().__init__(name)
        self.digest: str = digest
        self.path: Path = path
        self.sidecar: DefinitionSidecar = sidecar

    def exec_module(self, module: types.ModuleType) -> None:
        """Execute the source into *module* and mark its class.

        The source and each helper that the sidecar names are read and checked
        before any of them runs: each helper against its record, and all of them
        together against the digest. Every registry is filled with the built-ins
        first, and neither the execution nor the checks of the class may change one.
        What they replaced or removed is put back. The class is checked again in this
        process, and the facts the definition owns must equal its sidecar's. The
        class then gets ``name = "def:<name>"`` and ``__mosaic_definition__``. A
        refusal leaves no module of the version in ``sys.modules``.

        A module that changed a registry is refused again at every later import,
        without running. Every other refusal is decided anew, from the files.

        Raises:
            DefinitionCorrupt: A file is absent or does not hold the bytes that the
                digest covers.
            DefinitionInvalid: The source or a helper changed a registry, or the
                class fails a check of a definition.
            DefinitionMismatch: The class differs from its sidecar, naming each
                differing field.
            DefinitionToolkitModelMissing: The class names a toolkit model this
                installation lacks.
        """
        _refuse_again(module.__name__, self.name)
        self.run_source(module, self._checked_files())
        try:
            self._mark_class(module)
        except BaseException:
            forget_helper_modules(module.__name__)
            raise

    def _checked_files(self) -> DefinitionFiles:
        """Read the version's files and check them, before any of them runs.

        Raises:
            DefinitionCorrupt: A helper is absent or differs from its record, or the
                files do not give the digest.
        """
        source = self.path.read_bytes()
        helpers: dict[str, bytes] = {}
        files = DefinitionFiles(self.path, source, helpers)
        for record in self.sidecar.helpers:
            path = files.helper_path(record.name)
            try:
                data = path.read_bytes()
            except FileNotFoundError:
                raise DefinitionCorrupt(
                    self.name, self.digest, path, reason="is missing"
                ) from None
            if hashlib.sha256(data).hexdigest() != record.sha256:
                raise DefinitionCorrupt.of_uncovered_helper(
                    self.name, self.digest, path
                )
            helpers[record.name] = data
        if definition_digest(source, helpers) != self.digest:
            refusal = (
                DefinitionCorrupt.of_helper_digest
                if helpers
                else DefinitionCorrupt.of_digest
            )
            raise refusal(self.name, self.digest, self.path)
        return files

    def _mark_class(self, module: types.ModuleType) -> None:
        """Check the class of the executed *module* against the sidecar, and mark it."""
        from functools import partial

        from mosaic.core.pipeline.definitions.declare import (
            declare_class,
            definition_class,
        )
        from mosaic.core.pipeline.graph.resolve import toolkit_model_for_ref

        stored = self.sidecar
        changed: list[DefinitionFinding] = []
        try:
            with remembering_registry_changes(module.__name__) as changed:
                loaded = declare_class(
                    module,
                    self.name,
                    self.digest,
                    stored.defined_on,
                    partial(toolkit_model_for_ref, definition=self.name),
                    stored.helpers,
                )
        except DefinitionInvalid as exc:
            findings = merged_findings(exc.findings, changed)
            raise DefinitionInvalid(self.name, findings) from None
        if changed:
            raise DefinitionInvalid(self.name, changed)
        differing = _differing_fields(loaded, stored)
        if differing:
            raise DefinitionMismatch(self.name, self.digest, differing)
        cls = definition_class(module, self.name)
        setattr(cls, "name", f"def:{self.name}")
        setattr(cls, DEFINITION_MARK, DefinitionRef(self.name, self.digest))


class DefinitionFinder(importlib.abc.MetaPathFinder):
    """Finds the definitions' modules in the ``feature_definitions`` roots it holds.

    The root registered last is searched first. A load therefore reads the version
    from the dataset it names when another dataset holds the same digest. The first
    root that holds a complete version of the digest supplies the file.
    """

    def __init__(self) -> None:
        self._roots: list[Path] = []
        self._lock: threading.Lock = threading.Lock()

    def add_root(self, root: Path) -> None:
        """Search *root* for definitions before every root added earlier."""
        resolved = root.resolve()
        with self._lock:
            if resolved in self._roots:
                self._roots.remove(resolved)
            self._roots.insert(0, resolved)

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: types.ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        """Return the spec of the package, of a version's module or of a helper's.

        A version's sidecar is read here, and one with helpers gives a package. A
        helper is one that the files of its version module's loader hold, so its
        version's module is imported before it. Returns ``None`` for a name outside
        ``mosaic_definitions``, which leaves it to the other finders.

        Raises:
            ModuleNotFoundError: *fullname* is under ``mosaic_definitions`` and no
                registered root holds the version it names, or the version has no
                such helper.
            DefinitionCorrupt: The version's sidecar is unreadable or describes
                another version.
            DefinitionInvalid: A prerequisite's import name in the sidecar is not
                plain.
        """
        if fullname == DEFINITIONS_PACKAGE:
            return importlib.machinery.ModuleSpec(
                fullname, _PackageLoader(), is_package=True
            )
        if not fullname.startswith(f"{DEFINITIONS_PACKAGE}."):
            return None
        if "." in fullname.removeprefix(f"{DEFINITIONS_PACKAGE}."):
            spec = _helper_spec(fullname)
        else:
            spec = self._stored_spec(fullname)
        if spec is None:
            raise ModuleNotFoundError(
                f"no feature definition in a registered directory is imported as "
                f"{fullname!r}",
                name=fullname,
            )
        return spec

    def _stored_spec(self, fullname: str) -> importlib.machinery.ModuleSpec | None:
        """The spec of the stored version that *fullname* names, or ``None``."""
        located = self._locate(fullname)
        if located is None:
            return None
        name, digest, path = located
        sidecar_path = path.with_suffix(".json")
        sidecar = read_sidecar(sidecar_path)
        if (sidecar.name, sidecar.digest) != (name, digest):
            raise DefinitionCorrupt(
                name, digest, sidecar_path, reason="describes another version"
            )
        loader = _DefinitionLoader(name, digest, path, sidecar)
        return _version_spec(fullname, loader, path, is_package=bool(sidecar.helpers))

    def _locate(self, fullname: str) -> tuple[str, str, Path] | None:
        """The name, the digest and the ``.py`` of the version *fullname* names."""
        head, separator, digest = fullname.rpartition(_DIGEST_SEPARATOR)
        name = head.removeprefix(f"{DEFINITIONS_PACKAGE}.").replace("_", "-")
        try:
            if not separator or definition_module_name(name, digest) != fullname:
                return None
        except DefinitionNameInvalid:
            return None
        with self._lock:
            roots = list(self._roots)
        for root in roots:
            for version in list_versions(root / name):
                if version.digest == digest:
                    return name, digest, root / name / f"{version.stem}.py"
        return None


def _version_spec(
    fullname: str, loader: _VersionLoader, path: Path, *, is_package: bool
) -> importlib.machinery.ModuleSpec:
    """The spec of the module of a version whose source is at *path*.

    A package has an empty search path, so the finder alone resolves its helpers.
    """
    spec = importlib.machinery.ModuleSpec(
        fullname, loader, origin=str(path), is_package=is_package
    )
    spec.has_location = True
    return spec


def _helper_spec(fullname: str) -> importlib.machinery.ModuleSpec | None:
    """The spec of ``<version module>.<helper>``, or ``None`` without such a helper."""
    version_name, _, helper = fullname.rpartition(".")
    version = sys.modules.get(version_name)
    spec = None if version is None else version.__spec__
    loader = None if spec is None else spec.loader
    if not isinstance(loader, _VersionLoader):
        return None
    files = loader.files
    if files is None or helper not in files.helpers:
        return None
    path = files.helper_path(helper)
    helper_spec = importlib.machinery.ModuleSpec(
        fullname,
        _HelperLoader(loader.name, path, files.helpers[helper]),
        origin=str(path),
    )
    helper_spec.has_location = True
    return helper_spec


def _refuse_again(module_name: str, name: str) -> None:
    """Refuse *module_name* if it was refused for changing a registry before.

    Raises:
        DefinitionInvalid: It was, with the findings of that refusal.
    """
    refused = _REGISTRY_REFUSALS.get(module_name)
    if refused is not None:
        raise DefinitionInvalid(name, refused)


def _execute(module: types.ModuleType, source: bytes, path: Path, name: str) -> None:
    """Execute the bytes of one file of the definition *name* into *module*.

    Every registry is filled with the built-ins first. What the execution replaced
    or removed in one is put back.

    Raises:
        DefinitionInvalid: The execution changed a registry, now or at an earlier
            import of this module in the process, or a helper that it imported was
            refused.
    """
    _refuse_again(module.__name__, name)

    from mosaic.core.pipeline.graph.resolve import fill_builtin_registries

    fill_builtin_registries()
    with remembering_registry_changes(module.__name__) as changed:
        exec(compile(source, str(path), "exec", dont_inherit=True), vars(module))
    if changed:
        raise DefinitionInvalid(name, changed)


def _installed_finder() -> DefinitionFinder:
    """The finder of this process, put first in ``sys.meta_path`` on first use."""
    with _INSTALL_LOCK:
        for finder in sys.meta_path:
            if isinstance(finder, DefinitionFinder):
                return finder
        finder = DefinitionFinder()
        sys.meta_path.insert(0, finder)
        return finder


@contextmanager
def remembering_registry_changes(
    module_name: str,
) -> Generator[list[DefinitionFinding]]:
    """:func:`~.declare.guarded_registries`, remembered as *module_name*'s refusal.

    Once the block has ended, the findings also hold those of every module under
    *module_name* that was refused. A helper is refused so when the code that
    imports it catches the refusal, though its own guard has put back what it
    replaced or removed. A helper first imported after the block, as inside
    ``apply``, is refused alone.
    """
    from mosaic.core.pipeline.definitions.declare import guarded_registries

    findings: list[DefinitionFinding] = []
    try:
        with guarded_registries() as findings:
            yield findings
    finally:
        prefix = f"{module_name}."
        for refused, held in list(_REGISTRY_REFUSALS.items()):
            if refused.startswith(prefix):
                findings[:] = merged_findings(findings, held)
        if findings:
            _REGISTRY_REFUSALS[module_name] = tuple(findings)


def forget_registry_refusals() -> None:
    """Let every module refused for changing a registry run again.

    For tests, which remove the keys that their sources register.
    """
    _REGISTRY_REFUSALS.clear()


def forget_helper_modules(module_name: str) -> None:
    """Remove from ``sys.modules`` every module under the version *module_name*."""
    prefix = f"{module_name}."
    for imported in [each for each in list(sys.modules) if each.startswith(prefix)]:
        _ = sys.modules.pop(imported, None)


def handed_spec(
    module_name: str, files: DefinitionFiles, name: str
) -> importlib.machinery.ModuleSpec:
    """Return the spec of *module_name* that runs *files*, without reading a dataset.

    The finder of this process is installed, so the module's relative imports of
    the helpers in *files* resolve once the module is in ``sys.modules``.

    Args:
        module_name: The version's module name.
        files: The version's files.
        name: The definition's name.
    """
    _ = _installed_finder()
    return _version_spec(
        module_name,
        _HandedLoader(name, files),
        files.path,
        is_package=bool(files.helpers),
    )


def register_definitions_root(path: Path) -> None:
    """Let the definitions under the ``feature_definitions`` root *path* be imported."""
    _installed_finder().add_root(path)


def load_definition(definitions_dir: Path, name: str, digest: str) -> type[Feature]:
    """Import the version *digest* of the definition *name* and return its class.

    The module stays in ``sys.modules``. A later load or an import by its name
    returns the same class.

    Args:
        definitions_dir: The dataset's ``feature_definitions`` root.
        name: The definition's name.
        digest: The full SHA-256 that names the version, over its source and
            helper files.

    Raises:
        DefinitionNameInvalid: *name* does not match the grammar.
        ModuleNotFoundError: No registered root holds the version.
        DefinitionCorrupt: A stored file or the sidecar is absent or is not what its
            version says.
        DefinitionInvalid: The source or a helper changed a registry, or the class
            fails a check.
        DefinitionMismatch: The loaded class differs from its sidecar.
        DefinitionToolkitModelMissing: The class names a toolkit model this
            installation lacks.
    """
    register_definitions_root(definitions_dir)
    module = importlib.import_module(definition_module_name(name, digest))
    ref = DefinitionRef(name, digest)
    for value in vars(module).values():
        if not (isinstance(value, type) and DEFINITION_MARK in vars(value)):
            continue
        mark: object = getattr(value, DEFINITION_MARK)
        if mark == ref and _is_feature_class(value):
            return value
    raise ImportError(
        f"{module.__name__} holds no loaded class of the definition {name!r}",
        name=module.__name__,
    )


def definition_ref_of(cls: type) -> DefinitionRef | None:
    """The version of a definition that *cls* is, ``None`` for any other class.

    Both a loaded class and a class declared from a sidecar carry the mark.
    """
    ref: object = getattr(cls, DEFINITION_MARK, None)
    return ref if isinstance(ref, DefinitionRef) else None


def definition_run_references(feature: Feature) -> dict[str, Result[str]]:
    """The params fields of a definition's instance that name another run.

    The fields come in the order of the class. Unset fields are left out. So are
    ``model`` and every
    :class:`~mosaic.core.pipeline.types.results.DefinitionModel`, which name a
    fit. A value with an empty feature name counts as set. A built-in feature has
    none.
    """
    from mosaic.core.pipeline.types.results import DefinitionModel, Result

    if definition_ref_of(type(feature)) is None:
        return {}
    references: dict[str, Result[str]] = {}
    params = feature.params
    for field_name in type(params).model_fields:
        value: object = getattr(params, field_name)
        if (
            field_name != MODEL_FIELD
            and isinstance(value, Result)
            and not isinstance(value, DefinitionModel)
        ):
            references[field_name] = value
    return references


def applied_definition(
    feature: Feature,
) -> tuple[DefinitionModel, DefinitionRef] | None:
    """The fit that *feature* applies and the definition version that applies it.

    The fit is the instance's ``model`` param when its class is a definition that
    declares ``fits = True`` and the value is a
    :class:`~mosaic.core.pipeline.types.results.DefinitionModel`. A built-in, a
    definition that fits nothing and an instance given no model answer
    ``None``. The class decides, so the answer holds after
    :func:`narrow_to_apply` has cleared the instance's own ``fits``.
    """
    from mosaic.core.pipeline.types.results import DefinitionModel

    cls = type(feature)
    ref = definition_ref_of(cls)
    if ref is None or getattr(cls, "fits", False) is not True:
        return None
    model: object = getattr(getattr(feature, "params", None), MODEL_FIELD, None)
    return (model, ref) if isinstance(model, DefinitionModel) else None


def narrow_to_apply(feature: Feature) -> None:
    """Clear ``fits`` and ``scope_dependent`` on an instance applying a fit.

    An instance that applies a fit learns nothing, and its identity covers no
    entries. Any other instance is left as it is, and a second call changes
    nothing.
    """
    if applied_definition(feature) is None:
        return
    setattr(feature, "fits", False)
    setattr(feature, "scope_dependent", False)


def _is_feature_class(cls: type) -> TypeIs[type[Feature]]:
    """Whether *cls* has the four methods of a feature.

    The loader's checks have already held the class to the whole protocol.
    """
    for method in _METHODS:
        value: object = getattr(cls, method, None)
        if not callable(value):
            return False
    return True


def _differing_fields(
    loaded: DefinitionSidecar, stored: DefinitionSidecar
) -> list[str]:
    """Each definition-owned field, dotted into records, where the two sidecars differ.

    Values are compared through their canonical JSON, a field left unset reading as its
    default. The result is the same in every process, and a sidecar that omits a
    defaulted fact still matches. A field of ``flags`` or ``attributes`` whose default
    is ``None`` differs also when only one side declares it, because a declared ``None``
    is not an undeclared attribute.

    The ``descriptive_name``, ``examples``, ``description`` and ``unit`` of a
    parameter record are left out of both sides, at any depth. A class can inherit
    them from a toolkit model, which may add, reword or drop one after the
    definition was stored, and none of them changes what the step computes.
    """
    from mosaic.core.json_object import JSON_OBJECT

    fields: set[str] = set(_COMPARED)
    loaded, stored = (
        sidecar.model_copy(
            update={
                "params": without_display_facts(
                    sidecar.params, description_and_unit=True
                )
            }
        )
        for sidecar in (loaded, stored)
    )
    loaded_facts = _canonical_contract(
        JSON_OBJECT.validate_json(loaded.model_dump_json(include=fields))
    )
    stored_facts = _canonical_contract(
        JSON_OBJECT.validate_json(stored.model_dump_json(include=fields))
    )
    differing = [
        difference
        for field in _COMPARED
        for difference in _differences(
            field, loaded_facts.get(field), stored_facts.get(field)
        )
    ]
    for record, loaded_record, stored_record in (
        ("flags", loaded.flags, stored.flags),
        ("attributes", loaded.attributes, stored.attributes),
    ):
        declared = _declared_none_defaults(loaded_record) ^ _declared_none_defaults(
            stored_record
        )
        differing.extend(
            path
            for path in (f"{record}.{field}" for field in sorted(declared))
            if path not in differing
        )
    return differing


def _canonical_contract(facts: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """*facts* with the column contract of its attributes written in current form.

    ``requires`` and ``provides`` are validated and dumped again, so a key that
    one side lacks and the other holds at its default compares equal. A value that
    does not validate stays as it is, and keeps its mismatch.
    """
    from mosaic.core.pipeline.column_contract import (
        canonical_provides,
        canonical_requires,
    )

    attributes = facts.get("attributes")
    if not isinstance(attributes, dict):
        return facts
    canonical = dict(attributes)
    requires = canonical.get("requires")
    if requires is not None:
        canonical["requires"] = canonical_requires(requires)
    provides = canonical.get("provides")
    if provides is not None:
        canonical["provides"] = canonical_provides(provides)
    return {**facts, "attributes": canonical}


def _declared_none_defaults(record: BaseModel) -> set[str]:
    """The fields of *record* whose default is ``None`` and that are set on it."""
    return {
        name
        for name, info in type(record).model_fields.items()
        if info.default is None and name in record.model_fields_set
    }


def _differences(path: str, loaded: JsonValue, stored: JsonValue) -> list[str]:
    """*path*, or the dotted path of each differing key when both values are objects."""
    from mosaic.core.pipeline._utils import canonical_json

    if isinstance(loaded, dict) and isinstance(stored, dict):
        return [
            difference
            for key in sorted(loaded.keys() | stored.keys())
            for difference in _differences(
                f"{path}.{key}", loaded.get(key), stored.get(key)
            )
        ]
    return [] if canonical_json(loaded) == canonical_json(stored) else [path]
