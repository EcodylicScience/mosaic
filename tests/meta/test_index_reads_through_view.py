"""Every read of an index file goes through the verified view.

``read_index_frame`` and the ``IndexCSV`` readers answer from the process's verified
view (``core/pipeline/verified_view.py``), so no read in a process is older than the
generation it verified. A reader that opens an index path itself, with ``pd.read_csv``,
``open``, ``Path.read_text`` or any other call, sees whatever file the mount shows
and can return an older generation than one read before it.

The check reads each module's syntax tree and finds the calls that read a file whose
path derives from an index name:

- a string that matches ``*index*.csv``;
- a name or attribute that a module binds to one;
- a function that returns one;
- a name that says it holds one (``index_path``, ``index_filename``), a parameter
  named ``index`` that is annotated as a ``Path``, and an object's own ``self.index``;
- an attribute of ``self`` that a method of its class assigns one, such as
  ``self.table = root / "index.csv"`` in ``__init__``.

The derivation follows assignments, default values, ``/`` joins, f-strings,
conditionals, ``or`` and the path-preserving calls such as ``Path(...)``. A
``with open(...) as handle`` makes the handle derive too, so a ``csv.reader`` over an
opened index is found as well.

The calls that count are the pandas readers, ``open`` and ``Path.open`` in a read
mode, ``Path.read_text`` and ``Path.read_bytes``, ``csv.reader`` and
``csv.DictReader``, the polars and pyarrow readers, and a read through a shared-file
view (``read_visible``, ``view.read_bytes``). So is a call that hands an index to a
function that reads its parameter, one level deep: the call is the read, with the kind
of the function's read, wherever the function is defined. The functions of
``verified_view.py`` are not such functions, as they are the way to read an index.

``verified_view.py`` is the one module the check skips. A read in any other module
passes only when :data:`ALLOWED` lists it by module, enclosing function, kind and
target text, with the reason its staleness is safe or its source is no index. A new
unlisted read fails, and so does a listed read that is gone.

A syntax tree cannot say what a name holds, and the walk still misses these shapes:

- a read of an ``IndexCSV``'s own ``path`` attribute, or of any attribute whose name
  does not say it holds an index and that no method assigns an index path;
- an attribute that a base class assigns and a subclass reads;
- a path that passes through a loop variable, a tuple, a dict or a returned tuple;
- a function that reads its parameter two calls deep, through another helper, and a
  constructor or other dunder method that reads its parameter;
- a reader that is none of the calls above, such as ``fsspec`` or an aliased import.

Functions and attributes are matched by bare name across the tree, and classes that
share a name across modules share their attributes. So a name that two modules share
can add a read that is no index, and an attribute that two classes share by name can
make a read of one count for the other. The listing is the review: whoever adds a
read lists it and says why the view need not answer it.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import Final

import pytest

import mosaic
from tests.helpers import is_third_party_source

ROOT: Final = Path(mosaic.__file__).parent

VIEW_MODULE: Final = "core/pipeline/verified_view.py"
"""The module that holds the view, which reads the file itself."""
VIEW_NAMES: Final = frozenset({"view", "verified_view"})
"""The names that hold a verified view, or the view's module, at a call of it."""
VIEW_ATTRIBUTES: Final = frozenset({"view", "_view"})
"""The attributes that hold a verified view at a call of it."""

INDEX_LITERAL: Final = re.compile(r"index[^/\\]*\.csv\Z", re.IGNORECASE)
INDEX_NAME: Final = re.compile(r"\w*index\w*_(path|csv|file|filename)\Z", re.IGNORECASE)

JOINS: Final = (ast.Div, ast.Add, ast.Mod)
PATH_PRESERVING: Final = frozenset(
    {
        "Path",
        "PurePath",
        "str",
        "fspath",
        "resolve",
        "absolute",
        "expanduser",
        "joinpath",
        "with_name",
        "with_suffix",
        "as_posix",
        "resolved_path",
    }
)
WRITE_MODE_LETTERS: Final = frozenset("wax+")
TABLE_READERS: Final = frozenset(
    {
        "read_csv",
        "read_table",
        "read_fwf",
        "read_parquet",
        "read_feather",
        "read_json",
        "read_pickle",
        "read_excel",
        "scan_csv",
        "scan_parquet",
        "scan_ndjson",
        "scan_ipc",
        "read_ipc",
        "ParquetFile",
        "ParquetDataset",
        "open_csv",
    }
)
PANDAS_ALIASES: Final = frozenset({"pd", "pandas"})
CSV_READERS: Final = frozenset({"reader", "DictReader"})
READ_SHAPES: Final = frozenset(
    {"open", "read_text", "read_bytes", "read_visible", *CSV_READERS, *TABLE_READERS}
)
"""The callee names of a read, which a function needs one of to read its parameter."""

KINDS: Final = (
    "pandas",
    "columnar",
    "open",
    "read_text",
    "read_bytes",
    "csv_reader",
    "view_read",
)
"""The kinds of read the check finds. Each has a planted case in :data:`PLANTED`."""


@dataclass(frozen=True, slots=True)
class Read:
    """A call that reads a file whose path derives from an index name."""

    module: str
    function: str
    kind: str
    target: str

    def __str__(self) -> str:
        return f"{self.module}: {self.function}: {self.kind}({self.target})"


@dataclass(frozen=True, slots=True)
class Helper:
    """A parameter that a function reads as a path: a call that passes an index there reads it.

    Attributes:
        parameter: The parameter's name, for a call that passes it by keyword.
        position: Its place among the positional arguments of a call, without ``self``
            or ``cls``, or ``None`` for a keyword-only parameter.
        kind: The kind of read the function makes of it.
    """

    parameter: str
    position: int | None
    kind: str


@dataclass(frozen=True, slots=True)
class Facts:
    """What the whole tree binds to an index path.

    Attributes:
        names: The names and attributes assigned an index path at module or class level.
        functions: The functions that return an index path, by their bare name.
        attributes: For each class, the attributes of ``self`` that its methods assign
            an index path.
        helpers: For each function, by its bare name, the parameters it reads.
        view_functions: The names of the functions that the view's own module defines.
    """

    names: frozenset[str]
    functions: frozenset[str]
    attributes: Mapping[str, frozenset[str]]
    helpers: Mapping[str, tuple[Helper, ...]]
    view_functions: frozenset[str]


def _name_of(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _root_name(node: ast.expr) -> str | None:
    """The name at the base of an attribute chain, ``pd`` for ``pd.io.read_csv``."""
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _arguments(node: ast.Call) -> list[ast.expr]:
    return [*node.args, *(keyword.value for keyword in node.keywords)]


def _derives(node: ast.AST | None, facts: Facts, local: frozenset[str]) -> bool:
    """Whether *node* is an index path, by the rules in the module docstring."""
    match node:
        case None:
            return False
        case ast.Constant(value=str() as value):
            return INDEX_LITERAL.search(value) is not None
        case ast.Name(id=name):
            return name in local or name in facts.names or bool(INDEX_NAME.match(name))
        case ast.Attribute(attr=name, value=owner):
            return (
                name in facts.names
                or bool(INDEX_NAME.match(name))
                or (
                    _name_of(owner) == "self"
                    and (name == "index" or f"self.{name}" in local)
                )
            )
        case ast.BinOp(op=operator) if isinstance(operator, JOINS):
            return _derives(node.left, facts, local) or _derives(
                node.right, facts, local
            )
        case ast.JoinedStr(values=parts):
            return any(_derives(part, facts, local) for part in parts)
        case ast.FormattedValue(value=inner):
            return _derives(inner, facts, local)
        case ast.IfExp():
            return _derives(node.body, facts, local) or _derives(
                node.orelse, facts, local
            )
        case ast.BoolOp(values=values):
            return any(_derives(value, facts, local) for value in values)
        case ast.Call(func=function):
            name = _name_of(function)
            if name in facts.functions:
                return True
            if name in PATH_PRESERVING:
                receiver = (
                    function.value if isinstance(function, ast.Attribute) else None
                )
                return _derives(receiver, facts, local) or any(
                    _derives(argument, facts, local) for argument in _arguments(node)
                )
            return False
        case _:
            return False


def _own_nodes(node: ast.AST, *, into_classes: bool) -> Iterator[ast.AST]:
    """The nodes under *node* that belong to its scope, not to a nested function."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        if isinstance(child, ast.ClassDef) and not into_classes:
            continue
        yield child
        yield from _own_nodes(child, into_classes=into_classes)


@dataclass(frozen=True, slots=True)
class Parameter:
    """A parameter of a function, with the default and the annotation it declares."""

    name: str
    default: ast.expr | None
    annotation: ast.expr | None
    position: int | None


def _parameters(function: ast.FunctionDef | ast.AsyncFunctionDef) -> list[Parameter]:
    """Each parameter of *function*, with its position among a call's positional arguments.

    A method's ``self`` or ``cls`` takes no position, as a call does not pass it.
    """
    arguments = function.args
    positional = [*arguments.posonlyargs, *arguments.args]
    defaults: list[ast.expr | None] = [None] * (
        len(positional) - len(arguments.defaults)
    )
    defaults.extend(arguments.defaults)
    bound = bool(positional) and positional[0].arg in ("self", "cls")
    found: list[Parameter] = []
    for number, (argument, default) in enumerate(
        zip(positional, defaults, strict=True)
    ):
        place = None if bound and number == 0 else number - int(bound)
        found.append(Parameter(argument.arg, default, argument.annotation, place))
    for argument, default in zip(
        arguments.kwonlyargs, arguments.kw_defaults, strict=True
    ):
        found.append(Parameter(argument.arg, default, argument.annotation, None))
    return found


def _is_a_path_named_index(parameter: Parameter) -> bool:
    """Whether *parameter* is called ``index`` and annotated as a ``Path``."""
    if parameter.name != "index" or parameter.annotation is None:
        return False
    for node in ast.walk(parameter.annotation):
        if isinstance(node, ast.Name) and node.id == "Path":
            return True
        if isinstance(node, ast.Attribute) and node.attr == "Path":
            return True
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if "Path" in node.value:
                return True
    return False


def _bound_names(target: ast.expr) -> Iterator[str]:
    if isinstance(target, ast.Name):
        yield target.id
    elif isinstance(target, (ast.Tuple, ast.List)):
        for element in target.elts:
            yield from _bound_names(element)


def _local_names(
    scope: ast.AST,
    parameters: Iterable[Parameter],
    facts: Facts,
    outer: frozenset[str],
) -> frozenset[str]:
    """The names of *scope* that hold an index path, or an opened one."""
    local = set(outer)
    for parameter in parameters:
        if _is_a_path_named_index(parameter) or _derives(
            parameter.default, facts, frozenset(local)
        ):
            local.add(parameter.name)
    nodes = list(_own_nodes(scope, into_classes=False))
    changed = True
    while changed:
        changed = False
        held = frozenset(local)
        for node in nodes:
            bound: list[str] = []
            if isinstance(node, ast.Assign) and _derives(node.value, facts, held):
                for target in node.targets:
                    bound.extend(_bound_names(target))
            elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and _derives(
                node.value, facts, held
            ):
                bound.extend(_bound_names(node.target))
            elif isinstance(node, ast.withitem) and node.optional_vars is not None:
                context = node.context_expr
                receiver = (
                    context.func.value
                    if isinstance(context, ast.Call)
                    and isinstance(context.func, ast.Attribute)
                    else None
                )
                if isinstance(context, ast.Call) and (
                    _derives(receiver, facts, held)
                    or any(
                        _derives(argument, facts, held)
                        for argument in _arguments(context)
                    )
                ):
                    bound.extend(_bound_names(node.optional_vars))
            for name in bound:
                if name not in local:
                    local.add(name)
                    changed = True
    return frozenset(local)


def _methods_of(
    tree: ast.AST, owner: str | None = None
) -> Iterator[tuple[ast.FunctionDef | ast.AsyncFunctionDef, str | None]]:
    """Each function of *tree* with the name of the class that encloses it, if any."""
    for child in ast.iter_child_nodes(tree):
        if isinstance(child, ast.ClassDef):
            yield from _methods_of(child, child.name)
        elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield child, owner
            yield from _methods_of(child, owner)
        else:
            yield from _methods_of(child, owner)


def _self_tokens(facts: Facts, owner: str | None) -> frozenset[str]:
    """The ``self.<attribute>`` names that hold an index path in the class *owner*."""
    held = facts.attributes.get(owner or "", frozenset())
    return frozenset(f"self.{attribute}" for attribute in held)


def _facts_of(trees: Iterable[ast.AST]) -> Facts:
    """The names, functions and attributes of *trees* that hold an index path.

    Found to a fixed point, so a function that returns what another returns counts.
    """
    parsed = list(trees)
    names: set[str] = set()
    functions: set[str] = set()
    attributes: dict[str, set[str]] = {}
    changed = True
    while changed:
        changed = False
        facts = Facts(
            frozenset(names),
            frozenset(functions),
            {owner: frozenset(held) for owner, held in attributes.items()},
            {},
            frozenset(),
        )
        for tree in parsed:
            for node in _own_nodes(tree, into_classes=True):
                value, targets = None, []
                if isinstance(node, ast.Assign):
                    value, targets = node.value, node.targets
                elif isinstance(node, ast.AnnAssign):
                    value, targets = node.value, [node.target]
                if value is None or not _derives(value, facts, frozenset()):
                    continue
                for target in targets:
                    name = _name_of(target)
                    if name is not None and name not in names:
                        names.add(name)
                        changed = True
            for function, owner in _methods_of(tree):
                local = _local_names(
                    function,
                    _parameters(function),
                    facts,
                    _self_tokens(facts, owner),
                )
                for node in _own_nodes(function, into_classes=False):
                    if (
                        owner is not None
                        and isinstance(node, ast.Assign)
                        and _derives(node.value, facts, local)
                    ):
                        for target in node.targets:
                            if (
                                isinstance(target, ast.Attribute)
                                and _name_of(target.value) == "self"
                                and target.attr not in attributes.get(owner, set())
                            ):
                                attributes.setdefault(owner, set()).add(target.attr)
                                changed = True
                if function.name in functions:
                    continue
                if any(
                    isinstance(node, ast.Return) and _derives(node.value, facts, local)
                    for node in _own_nodes(function, into_classes=False)
                ):
                    functions.add(function.name)
                    changed = True
    return Facts(
        frozenset(names),
        frozenset(functions),
        {owner: frozenset(held) for owner, held in attributes.items()},
        {},
        frozenset(),
    )


def _helpers_of(
    trees: Mapping[str, ast.AST], facts: Facts
) -> dict[str, tuple[Helper, ...]]:
    """The functions that read a parameter, by bare name, one level deep.

    A parameter counts when treating it as an index path adds a read to the body of its
    function.
    """
    found: dict[str, list[Helper]] = {}
    for tree in trees.values():
        for function, owner in _methods_of(tree):
            if function.name.startswith("__") or not any(
                isinstance(node, ast.Call) and _may_read(node)
                for node in _own_nodes(function, into_classes=False)
            ):
                continue
            parameters = _parameters(function)
            seeded = _self_tokens(facts, owner)
            held = _own_reads(
                function, _local_names(function, parameters, facts, seeded), facts
            )
            for parameter in parameters:
                if parameter.name in ("self", "cls"):
                    continue
                local = _local_names(
                    function, parameters, facts, seeded | {parameter.name}
                )
                for kind, _target in sorted(_own_reads(function, local, facts) - held):
                    helper = Helper(parameter.name, parameter.position, kind)
                    if helper not in found.setdefault(function.name, []):
                        found[function.name].append(helper)
    return {name: tuple(helpers) for name, helpers in found.items()}


def _may_read(node: ast.Call) -> bool:
    """Whether *node* is shaped like a read, whatever it reads."""
    name = _name_of(node.func)
    return name in READ_SHAPES


def _own_reads(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
    local: frozenset[str],
    facts: Facts,
) -> set[tuple[str, str]]:
    """The kind and target text of each read in the body of *function*, not nested ones."""
    reads: set[tuple[str, str]] = set()
    for node in _own_nodes(function, into_classes=False):
        if isinstance(node, ast.Call):
            found = _kind_of(node, facts, local)
            if found is not None:
                reads.add((found[0], ast.unparse(found[1])))
    return reads


def _functions_named_in(tree: ast.AST | None) -> frozenset[str]:
    """The names of the functions and methods that *tree* defines."""
    if tree is None:
        return frozenset()
    return frozenset(function.name for function, _owner in _methods_of(tree))


def _is_the_view(node: ast.expr) -> bool:
    """Whether *node* is a verified view or the view's module.

    A view is ``process_view()``, a name ``view``, an attribute ``view`` or ``_view``,
    or a choice between two views. The module is the name ``verified_view``.
    """
    if isinstance(node, ast.Call):
        return _name_of(node.func) == "process_view"
    if isinstance(node, ast.Name):
        return node.id in VIEW_NAMES
    if isinstance(node, ast.Attribute):
        return node.attr in VIEW_ATTRIBUTES
    if isinstance(node, ast.IfExp):
        return _is_the_view(node.body) and _is_the_view(node.orelse)
    return False


def _helper_read(
    node: ast.Call, facts: Facts, local: frozenset[str]
) -> tuple[str, ast.expr] | None:
    """The kind and index path of a call that hands an index to a function that reads it.

    A call of a name that the view's module defines, made on a verified view or through
    the view's module, is no helper: it is the way to read an index. A call of the same
    name on another receiver, or a bare one, is a helper like any other.
    """
    name = _name_of(node.func)
    function = node.func
    if (
        name in facts.view_functions
        and isinstance(function, ast.Attribute)
        and _is_the_view(function.value)
    ):
        return None
    for helper in facts.helpers.get(name or "", ()):
        argument = _keyword(node, helper.parameter)
        if (
            argument is None
            and helper.position is not None
            and helper.position < len(node.args)
        ):
            argument = node.args[helper.position]
        if argument is not None and _derives(argument, facts, local):
            return helper.kind, argument
    return None


def _opens_for_reading(mode: ast.expr | None) -> bool:
    """Whether a mode argument reads: a mode with no ``w``, ``a``, ``x`` or ``+``."""
    if mode is None:
        return True
    if isinstance(mode, ast.Constant) and isinstance(mode.value, str):
        return not WRITE_MODE_LETTERS & set(mode.value)
    return True


def _keyword(node: ast.Call, name: str) -> ast.expr | None:
    for keyword in node.keywords:
        if keyword.arg == name:
            return keyword.value
    return None


def _first_derived(
    node: ast.Call, facts: Facts, local: frozenset[str]
) -> ast.expr | None:
    for argument in _arguments(node):
        if _derives(argument, facts, local):
            return argument
    return None


def _kind_of(
    node: ast.Call, facts: Facts, local: frozenset[str]
) -> tuple[str, ast.expr] | None:
    """The kind and the index path expression of a read, or ``None`` when *node* is none."""
    function = node.func
    arguments = _arguments(node)
    derived = _first_derived(node, facts, local)
    if isinstance(function, ast.Name):
        name = function.id
        if name == "open" and node.args and _derives(node.args[0], facts, local):
            mode = _keyword(node, "mode") or (
                node.args[1] if len(node.args) > 1 else None
            )
            return ("open", node.args[0]) if _opens_for_reading(mode) else None
        if name in TABLE_READERS and derived is not None:
            return "pandas", derived
        if name == "read_visible" and derived is not None:
            return "view_read", derived
        if name in CSV_READERS and derived is not None:
            return "csv_reader", derived
        return None
    if not isinstance(function, ast.Attribute):
        return None
    attribute, receiver = function.attr, function.value
    root = _root_name(receiver)
    if attribute in ("read_text", "read_bytes") and _derives(receiver, facts, local):
        return attribute, receiver
    if attribute == "read_bytes" and arguments and derived is not None:
        return "view_read", derived
    if attribute == "open":
        if root == "io" and node.args and _derives(node.args[0], facts, local):
            mode = _keyword(node, "mode") or (
                node.args[1] if len(node.args) > 1 else None
            )
            return ("open", node.args[0]) if _opens_for_reading(mode) else None
        if _derives(receiver, facts, local):
            mode = _keyword(node, "mode") or (node.args[0] if node.args else None)
            return ("open", receiver) if _opens_for_reading(mode) else None
        return None
    if attribute in TABLE_READERS and derived is not None:
        return ("pandas" if root in PANDAS_ALIASES else "columnar"), derived
    if attribute in CSV_READERS and root == "csv" and derived is not None:
        return "csv_reader", derived
    return None


def _reads_in(
    node: ast.AST,
    scope: tuple[str, ...],
    local: frozenset[str],
    facts: Facts,
    module: str,
) -> Iterator[Read]:
    """The reads of *node*'s own scope, then those of each scope nested in it."""
    for child in _own_nodes(node, into_classes=False):
        if isinstance(child, ast.Call):
            found = _kind_of(child, facts, local) or _helper_read(child, facts, local)
            if found is not None:
                kind, target = found
                yield Read(
                    module, ".".join(scope) or "<module>", kind, ast.unparse(target)
                )
    for child in _scopes_in(node):
        if isinstance(child, ast.ClassDef):
            held = local | _self_tokens(facts, child.name)
            yield from _reads_in(child, (*scope, child.name), held, facts, module)
        else:
            inner = _local_names(child, _parameters(child), facts, local)
            yield from _reads_in(child, (*scope, child.name), inner, facts, module)


def _scopes_in(
    node: ast.AST,
) -> Iterator[ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef]:
    """The functions and classes directly inside *node*, through any block."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield child
        else:
            yield from _scopes_in(child)


def reads_in(sources: Mapping[str, str]) -> list[Read]:
    """The reads of every module in *sources*, keyed by module path, in a stable order.

    The names, functions and attributes that hold an index path, and the functions
    that read a parameter, are collected over all of *sources* first, so a read in one
    module can derive its path from another.
    """
    trees = {module: ast.parse(source) for module, source in sources.items()}
    facts = _facts_of(trees.values())
    facts = replace(
        facts,
        helpers=_helpers_of(trees, facts),
        view_functions=_functions_named_in(trees.get(VIEW_MODULE)),
    )
    found: list[Read] = []
    for module, tree in sorted(trees.items()):
        local = _local_names(tree, (), facts, frozenset())
        found.extend(_reads_in(tree, (), local, facts, module))
    return found


def outside_the_view(found: Iterable[Read]) -> list[Read]:
    """*found* without the reads of the view's own module."""
    return [read for read in found if read.module != VIEW_MODULE]


@cache
def tree_reads() -> tuple[Read, ...]:
    """The reads of ``src/mosaic`` outside the view's own module."""
    sources: dict[str, str] = {}
    for source in sorted(ROOT.rglob("*.py")):
        if is_third_party_source(source, ROOT):
            continue
        sources[source.relative_to(ROOT).as_posix()] = source.read_text(
            encoding="utf-8"
        )
    return tuple(outside_the_view(reads_in(sources)))


def violations(found: Iterable[Read], allowed: Mapping[Read, str]) -> list[str]:
    """What differs between the reads *found* and the allow-list."""
    seen = set(found)
    problems = [f"not listed: {read}" for read in sorted(seen - set(allowed), key=str)]
    problems.extend(
        f"listed and gone: {read}" for read in sorted(set(allowed) - seen, key=str)
    )
    return problems


def _listing(table: str) -> dict[Read, str]:
    """Parse *table*: a line per read, fields separated by ``" | "``.

    A line gives the module, the enclosing function, the kind, the target text and the
    reason the read may bypass the view.
    """
    listing: dict[Read, str] = {}
    for line in table.strip().splitlines():
        module, function, kind, target, reason = (
            field.strip() for field in line.split(" | ")
        )
        assert kind in KINDS, line
        read = Read(module, function, kind, target)
        assert read not in listing, f"listed twice: {line}"
        listing[read] = reason
    return listing


ALLOWED: Final = _listing(
    """
    core/dataset.py | Dataset._rowed_entries | pandas | index_path | a stale read is safe here
    core/pipeline/generations.py | _Observer.observe | view_read | self.index | the read the view itself stands on: it takes the file's bytes to match their digest against the generation records, which is what verifies every other read
    """
)


def test_every_index_read_goes_through_the_view() -> None:
    problems = violations(tree_reads(), ALLOWED)
    assert not problems, "\n" + "\n".join(problems)


PLANTED: Final = {
    "pandas": 'import pandas as pd\ndef load(root):\n    return pd.read_csv(root / "index.csv")\n',
    "columnar": 'import polars as pl\ndef load(root):\n    return pl.read_csv(root / "tracks" / "index.csv")\n',
    "open": 'def load(root):\n    return open(root / "features" / "index.csv").read()\n',
    "read_text": 'def load(root):\n    return (root / "index.csv").read_text()\n',
    "read_bytes": 'def load(root):\n    return (root / "index.csv").read_bytes()\n',
    "csv_reader": 'import csv\ndef load(root):\n    with open(root / "index.csv", newline="") as handle:\n        return list(csv.reader(handle))\n',
    "view_read": 'def load(view, root):\n    return view.read_bytes(root / "index.csv")\n',
}


def test_every_kind_has_a_planted_read() -> None:
    assert set(PLANTED) == set(KINDS)


@pytest.mark.parametrize("kind", KINDS)
def test_a_planted_read_of_each_kind_is_found(kind: str) -> None:
    found = reads_in({"scratch/planted.py": PLANTED[kind]})
    assert kind in {read.kind for read in found}
    assert violations(found, {}) != []


DERIVATIONS: Final = {
    "through a variable": 'import pandas as pd\ndef load(root):\n    path = root / "index.csv"\n    return pd.read_csv(path)\n',
    "through a Path call": 'from pathlib import Path\ndef load(root):\n    return Path(root, "index.csv").read_text()\n',
    "through an f-string": 'def load(root, name):\n    return open(f"{root}/{name}/index.csv").read()\n',
    "through a function that returns the path": 'import pandas as pd\ndef where(root):\n    return root / "models" / "index.csv"\ndef load(root):\n    return pd.read_csv(where(root))\n',
    "through a default": 'import pandas as pd\ndef load(root, name="index.csv"):\n    return pd.read_csv(root / name)\n',
    "through a name that says it holds an index": "import pandas as pd\ndef load(index_path):\n    return pd.read_csv(index_path)\n",
    "through a csv reader over Path.open": 'import csv\ndef load(root):\n    with (root / "index.csv").open(newline="") as handle:\n        return next(csv.reader(handle))\n',
    "through Path.open": 'def load(root):\n    with (root / "index.csv").open() as handle:\n        return handle.read()\n',
}


@pytest.mark.parametrize("name", DERIVATIONS)
def test_a_planted_read_is_found_through_its_derivation(name: str) -> None:
    found = reads_in({"scratch/planted.py": DERIVATIONS[name]})
    assert violations(found, {}) != []


def test_a_planted_read_is_found_through_a_constant_of_another_module() -> None:
    found = reads_in(
        {
            "scratch/names.py": 'INDEX_FILE = "index.csv"\n',
            "scratch/planted.py": "import pandas as pd\nfrom names import INDEX_FILE\ndef load(root):\n    return pd.read_csv(root / INDEX_FILE)\n",
        }
    )
    assert [read.module for read in found] == ["scratch/planted.py"]


def test_a_csv_reader_over_a_path_open_is_found_with_the_open() -> None:
    found = reads_in(
        {"scratch/planted.py": DERIVATIONS["through a csv reader over Path.open"]}
    )
    assert {"open", "csv_reader"} <= {read.kind for read in found}


NOT_AN_INDEX: Final = {
    "a params file": 'import json\ndef load(root):\n    return json.loads((root / "params.json").read_text())\n',
    "a table with another name": 'import pandas as pd\ndef load(root):\n    return pd.read_csv(root / "sequences.csv")\n',
    "an index lock": 'def load(root):\n    return open(root / "index.csv.lock").read()\n',
    "text held in memory": "import io\nimport pandas as pd\ndef load(text):\n    return pd.read_csv(io.StringIO(text))\n",
    "a write": 'def store(root, text):\n    with open(root / "index.csv", "w") as handle:\n        handle.write(text)\n',
}


@pytest.mark.parametrize("name", NOT_AN_INDEX)
def test_a_read_of_no_index_is_not_found(name: str) -> None:
    assert reads_in({"scratch/planted.py": NOT_AN_INDEX[name]}) == []


def test_only_the_view_module_is_skipped() -> None:
    source = PLANTED["pandas"]
    in_view = reads_in({VIEW_MODULE: source})
    elsewhere = reads_in({"core/pipeline/other.py": source})
    assert in_view != []
    assert outside_the_view(in_view) == []
    assert outside_the_view(elsewhere) == elsewhere


HELPER: Final = (
    "import pandas as pd\ndef load_table(path):\n    return pd.read_csv(path)\n"
)


def _targets(found: Iterable[Read], module: str) -> list[str]:
    return [read.target for read in found if read.module == module]


def test_a_call_that_hands_an_index_to_a_helper_that_reads_it_is_found() -> None:
    found = reads_in(
        {
            "scratch/helpers.py": HELPER,
            "scratch/planted.py": (
                "from helpers import load_table\n"
                'INDEX_NAME = "index.csv"\n'
                "def load(root):\n"
                "    return load_table(root / INDEX_NAME)\n"
            ),
        }
    )
    assert found == [Read("scratch/planted.py", "load", "pandas", "root / INDEX_NAME")]


def test_a_helper_is_found_through_the_keyword_of_its_parameter() -> None:
    found = reads_in(
        {
            "scratch/helpers.py": HELPER,
            "scratch/planted.py": (
                "from helpers import load_table\n"
                "def load(root):\n"
                '    return load_table(path=root / "index.csv")\n'
            ),
        }
    )
    assert _targets(found, "scratch/planted.py") == ["root / 'index.csv'"]


def test_a_helper_is_found_only_at_the_position_of_its_reading_parameter() -> None:
    helper = (
        "import pandas as pd\n"
        "def load_table(label, path):\n"
        "    return pd.read_csv(path, names=[label])\n"
    )
    found = reads_in(
        {
            "scratch/helpers.py": helper,
            "scratch/planted.py": (
                "from helpers import load_table\n"
                "def right(root):\n"
                '    return load_table("x", root / "index.csv")\n'
                "def wrong(root):\n"
                '    return load_table(root / "index.csv", "x")\n'
            ),
        }
    )
    assert [read.function for read in found] == ["right"]


def test_a_method_that_reads_its_parameter_is_found_without_its_self() -> None:
    method = (
        "class Store:\n    def load(self, path):\n        return open(path).read()\n"
    )
    found = reads_in(
        {
            "scratch/helpers.py": method,
            "scratch/planted.py": (
                'def load(store, root):\n    return store.load(root / "index.csv")\n'
            ),
        }
    )
    assert [(read.function, read.kind) for read in found] == [("load", "open")]


def test_a_helper_called_with_no_index_is_not_a_read() -> None:
    found = reads_in(
        {
            "scratch/helpers.py": HELPER,
            "scratch/planted.py": (
                "from helpers import load_table\n"
                "def load(root):\n"
                '    return load_table(root / "sequences.csv")\n'
            ),
        }
    )
    assert found == []


def test_a_function_of_the_view_module_is_no_helper() -> None:
    view = "def read(view, path):\n    return read_visible(view, path)\n"
    found = reads_in(
        {
            VIEW_MODULE: view,
            "scratch/planted.py": (
                'def load(view, root):\n    return view.read(root / "index.csv")\n'
            ),
        }
    )
    assert found == []


def test_a_call_on_a_view_is_no_helper_whoever_else_defines_its_name() -> None:
    view = "def read(view, path):\n    return read_visible(view, path)\n"
    other = "def read(name):\n    return (base_dir / name).read_bytes()\n"
    found = reads_in(
        {
            VIEW_MODULE: view,
            "scratch/other.py": other,
            "scratch/planted.py": (
                'def load(view, root):\n    return view.read(root / "index.csv")\n'
            ),
        }
    )
    assert found == []


def test_a_call_through_the_view_module_is_no_helper() -> None:
    view = "def read(view, path):\n    return read_visible(view, path)\n"
    found = reads_in(
        {
            VIEW_MODULE: view,
            "scratch/planted.py": (
                "from mosaic.core.pipeline import verified_view\n"
                "def load(root):\n"
                '    return verified_view.read(None, root / "index.csv")\n'
                "def through(root):\n"
                '    return process_view().read(root / "index.csv")\n'
            ),
        }
    )
    assert found == []


def test_a_bare_call_of_a_name_the_view_module_defines_is_a_helper_elsewhere() -> None:
    view = "def read(view, path):\n    return read_visible(view, path)\n"
    other = "def read(path):\n    return path.read_bytes()\n"
    found = reads_in(
        {
            VIEW_MODULE: view,
            "scratch/other.py": other,
            "scratch/planted.py": (
                "from other import read\n"
                "def load(root):\n"
                '    return read(root / "index.csv")\n'
                "def held(store, root):\n"
                '    return store.read(root / "index.csv")\n'
            ),
        }
    )
    assert [(read.module, read.function) for read in found] == [
        ("scratch/planted.py", "load"),
        ("scratch/planted.py", "held"),
    ]


def test_a_parameter_named_index_is_an_index_when_annotated_as_a_path() -> None:
    annotated = (
        "import pandas as pd\n"
        "from pathlib import Path\n"
        "def load(index: Path):\n"
        "    return pd.read_csv(index)\n"
    )
    optional = annotated.replace("index: Path", "index: Path | None")
    found = reads_in({"scratch/one.py": annotated, "scratch/two.py": optional})
    assert [read.module for read in found] == ["scratch/one.py", "scratch/two.py"]


def test_a_parameter_named_index_is_no_index_otherwise() -> None:
    counter = (
        "import pandas as pd\n"
        "def load(index: int, bare):\n"
        '    return pd.read_csv(f"s{index}.csv"), pd.read_csv(bare)\n'
    )
    assert reads_in({"scratch/planted.py": counter}) == []


SELF_ATTRIBUTES: Final = {
    "assigned in __init__ and read in a method": (
        "import pandas as pd\n"
        "class Store:\n"
        "    def __init__(self, root):\n"
        '        self.table = root / "index.csv"\n'
        "    def load(self):\n"
        "        return pd.read_csv(self.table)\n"
    ),
    "assigned in one method and read in another": (
        "class Store:\n"
        "    def attach(self, root):\n"
        '        self.table = root / "models" / "index.csv"\n'
        "    def load(self):\n"
        "        return self.table.read_text()\n"
    ),
    "derived from a parameter that names an index": (
        "import pandas as pd\n"
        "class Store:\n"
        "    def __init__(self, index_path):\n"
        "        self.table = index_path\n"
        "    def load(self):\n"
        "        return pd.read_csv(self.table)\n"
    ),
    "named for the index itself": (
        "class Store:\n    def load(self):\n        return open(self.index).read()\n"
    ),
}


@pytest.mark.parametrize("name", SELF_ATTRIBUTES)
def test_an_attribute_of_self_that_holds_an_index_is_found(name: str) -> None:
    found = reads_in({"scratch/planted.py": SELF_ATTRIBUTES[name]})
    assert [read.function for read in found] == ["Store.load"]


def test_an_attribute_of_self_holds_an_index_only_in_its_own_class() -> None:
    source = (
        "import pandas as pd\n"
        "class Store:\n"
        "    def __init__(self, root):\n"
        '        self.table = root / "index.csv"\n'
        "class Other:\n"
        "    def load(self):\n"
        "        return pd.read_csv(self.table)\n"
    )
    assert reads_in({"scratch/planted.py": source}) == []


MORE_SHAPES: Final = {
    "io.open": 'import io\ndef load(root):\n    return io.open(root / "index.csv").read()\n',
    "a conditional": 'import pandas as pd\ndef load(root, other):\n    return pd.read_csv(other if root else root / "index.csv")\n',
    "an or": 'import pandas as pd\ndef load(root, given):\n    return pd.read_csv(given or root / "index.csv")\n',
}


@pytest.mark.parametrize("name", MORE_SHAPES)
def test_a_read_through_a_less_common_shape_is_found(name: str) -> None:
    assert violations(reads_in({"scratch/planted.py": MORE_SHAPES[name]}), {}) != []


def test_self_index_is_an_index_with_no_assignment_to_find() -> None:
    held = "class Store:\n    def load(self):\n        return open(self.index).read()\n"
    other = (
        "class Store:\n    def load(self):\n        return open(self.other).read()\n"
    )
    assert [read.kind for read in reads_in({"scratch/planted.py": held})] == ["open"]
    assert reads_in({"scratch/planted.py": other}) == []
