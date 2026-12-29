"""The checks of a definition's helper files, made without running any file.

A source imports its helpers by relative imports, and a helper imports another
helper the same way. :func:`helper_findings` reads the syntax tree of every file and
refuses an import that no given file answers, and a file that no import uses.
:func:`helpers_from_paths` reads helper files from disk, and
:func:`helper_name_finding` judges one module name without reading a file.

Each finding has the check ``helpers``. Its field names the helper that the finding
is about, an absent one included, and is ``None`` for a finding about the source.
An import of another form, such as ``from .. import x``, is a finding about the
file that makes it.
"""

from __future__ import annotations

import ast
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from mosaic.core.pipeline.definitions.store import (
    DefinitionFinding,
    DefinitionInvalid,
    is_helper_name,
)

__all__ = ["helper_findings", "helper_name_finding", "helpers_from_paths"]


@dataclass(frozen=True)
class _Imports:
    """The relative imports of one file.

    Attributes:
        needed: The helper names that the imports ask for, each once, in the order
            of the syntax tree.
        refused: The statements of a form that no helper answers.
    """

    needed: tuple[str, ...]
    refused: tuple[str, ...]


def helper_findings(
    source: bytes, helpers: Mapping[str, bytes]
) -> list[DefinitionFinding]:
    """Return every reason *helpers* cannot be the helper files of *source*.

    A source that cannot be parsed gives no finding here, since its import reports
    it. The check for unused helpers is made only when every file parses.

    Args:
        source: The source's bytes.
        helpers: Each helper file's bytes by its module name.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        findings: list[DefinitionFinding] = []
        imports: dict[str, _Imports] = {}
        try:
            source_imports = _relative_imports(ast.parse(source))
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            source_imports = None
        else:
            findings.extend(_import_findings(None, source_imports, helpers))
        for name, data in sorted(helpers.items()):
            named = helper_name_finding(name)
            if named is not None:
                findings.append(named)
            if data == source:
                message = f"the helper {name!r} is the feature's own file"
                findings.append(_finding(name, message))
            try:
                _ = data.decode("utf-8")
            except UnicodeDecodeError as exc:
                findings.append(
                    _finding(name, f"the helper {name!r} is not UTF-8: {exc}")
                )
                continue
            try:
                imports[name] = _relative_imports(ast.parse(data))
                _ = compile(data, "<helper>", "exec", dont_inherit=True)
            except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
                message = (
                    f"the helper {name!r} does not compile: {type(exc).__name__}: {exc}"
                )
                findings.append(_finding(name, message))
            if name in imports:
                findings.extend(_import_findings(name, imports[name], helpers))
        if source_imports is not None and len(imports) == len(helpers):
            findings.extend(_unused_findings(source_imports, imports))
        return findings


def helper_name_finding(name: str) -> DefinitionFinding | None:
    """Return why *name* cannot be a helper's module name, or ``None`` if it can."""
    if is_helper_name(name):
        return None
    message = (
        f"the helper {name!r} has no valid module name: lowercase letters, "
        "digits and _, not starting with a digit or two underscores, at "
        "most 64 characters and no Python keyword"
    )
    return _finding(name, message)


def helpers_from_paths(
    name: str, paths: Sequence[Path], *, source: Path | None = None
) -> dict[str, bytes]:
    """Read the helper files at *paths*, each under its stem as its module name.

    Args:
        name: The name of the definition that the files are helpers of.
        paths: The helper files.
        source: The feature's own file, when it is one the caller read from disk.

    Raises:
        DefinitionInvalid: A path does not end in ``.py``, two paths have one
            stem, or a path is *source*, by any spelling or link. It has a finding
            for each.
        OSError: A file cannot be read.
    """
    findings: list[DefinitionFinding] = []
    by_stem: dict[str, Path] = {}
    for path in paths:
        stem = path.stem
        if path.suffix != ".py":
            findings.append(_finding(stem, f"the helper {path} does not end in .py"))
        elif stem in by_stem:
            message = f"the helpers {by_stem[stem]} and {path} have one module name"
            findings.append(_finding(stem, message))
        elif source is not None and path.samefile(source):
            message = f"the helper {path} is the feature's own file"
            findings.append(_finding(stem, message))
        else:
            by_stem[stem] = path
    if findings:
        raise DefinitionInvalid(name, findings)
    return {stem: path.read_bytes() for stem, path in by_stem.items()}


def _finding(field: str | None, message: str) -> DefinitionFinding:
    return DefinitionFinding("helpers", field, message)


def _relative_imports(tree: ast.Module) -> _Imports:
    """The relative imports anywhere in *tree*, function bodies included."""
    needed: dict[str, None] = {}
    refused: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom) or node.level == 0:
            continue
        names = [alias.name for alias in node.names]
        if node.level == 1 and node.module is None and "*" not in names:
            needed.update(dict.fromkeys(names))
        elif node.level == 1 and node.module is not None and "." not in node.module:
            needed[node.module] = None
        else:
            dots = "." * node.level
            refused.append(f"from {dots}{node.module or ''} import {', '.join(names)}")
    return _Imports(tuple(needed), tuple(refused))


def _import_findings(
    importer: str | None, imports: _Imports, helpers: Mapping[str, bytes]
) -> list[DefinitionFinding]:
    """The findings of the relative imports of the source, or of one helper."""
    where = "the source" if importer is None else f"the helper {importer!r}"
    findings: list[DefinitionFinding] = []
    for name in imports.needed:
        if name not in helpers:
            message = f"{where} imports the helper {name!r}, which is not given"
            findings.append(_finding(name, message))
    for statement in imports.refused:
        message = (
            f"{where} has '{statement}': a relative import is 'from .<helper> "
            "import ...' or 'from . import <helper>'"
        )
        findings.append(_finding(importer, message))
    return findings


def _unused_findings(
    source: _Imports, helpers: Mapping[str, _Imports]
) -> list[DefinitionFinding]:
    """A finding for each helper that the source does not reach through imports."""
    used: set[str] = set()
    pending = list(source.needed)
    while pending:
        name = pending.pop()
        if name in helpers and name not in used:
            used.add(name)
            pending.extend(helpers[name].needed)
    findings: list[DefinitionFinding] = []
    for name in sorted(helpers.keys() - used):
        message = (
            f"the helper {name!r} is unused: no relative import, such as "
            f"'from .{name} import ...', leads from the source to it"
        )
        findings.append(_finding(name, message))
    return findings
