"""No docstring under ``src/mosaic`` writes a NumPy section.

The docstring convention is Google style, and a public object is documented only
by its docstring. A numpydoc section is a section name over a line of dashes. A
Google reader takes that block as prose, so its arguments and return values stop
being sections. The test parses every module and checks each module, class and
function docstring, so a heading inside a code example of another docstring does
not count.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from tests.helpers import SOURCE_ROOT, is_third_party_source

NUMPY_SECTIONS = (
    "Parameters",
    "Returns",
    "Yields",
    "Receives",
    "Other Parameters",
    "Raises",
    "Warns",
    "Warnings",
    "See Also",
    "Notes",
    "References",
    "Examples",
    "Attributes",
    "Methods",
    "Note",
    "Example",
)

HEADING = re.compile(rf"\s*(?:{'|'.join(map(re.escape, NUMPY_SECTIONS))})\s*")
RULE = re.compile(r"\s*-{3,}\s*")

DocstringOwner = ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef


def numpy_section_lines(source: str) -> list[int]:
    """The line of each numpydoc section name in the docstrings of *source*."""
    found: list[int] = []
    for owner in ast.walk(ast.parse(source)):
        if not isinstance(owner, DocstringOwner) or not owner.body:
            continue
        first = owner.body[0]
        if not (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            continue
        lines = first.value.value.split("\n")
        found.extend(
            first.value.lineno + index
            for index, (heading, rule) in enumerate(zip(lines, lines[1:]))
            if HEADING.fullmatch(heading) and RULE.fullmatch(rule)
        )
    return sorted(found)


SOURCE_FILES = [
    path
    for path in sorted(SOURCE_ROOT.rglob("*.py"))
    if not is_third_party_source(path, SOURCE_ROOT)
]


def test_the_scan_finds_a_numpy_section_and_a_numpy_note() -> None:
    source = (
        "def f(x):\n"
        '    """Does f.\n'
        "\n"
        "    Parameters\n"
        "    ----------\n"
        "    x : int\n"
        "        The input.\n"
        "\n"
        "    Note\n"
        "    ----\n"
        "    Pass an int.\n"
        '    """\n'
    )

    assert numpy_section_lines(source) == [4, 9]


def test_the_scan_passes_google_sections_and_other_underlined_text() -> None:
    source = (
        '"""Module.\n'
        "\n"
        "Usage\n"
        "-----\n"
        "Call f.\n"
        '"""\n'
        "\n"
        "def f(x):\n"
        '    """Does f.\n'
        "\n"
        "    Args:\n"
        "        x: The input.\n"
        "\n"
        "    Returns:\n"
        "        The input.\n"
        '    """\n'
        "\n"
        "SAMPLE = '''\n"
        "Parameters\n"
        "----------\n"
        "'''\n"
    )

    assert numpy_section_lines(source) == []


@pytest.mark.parametrize(
    "path", SOURCE_FILES, ids=lambda path: str(path.relative_to(SOURCE_ROOT))
)
def test_a_module_holds_no_numpy_docstring_section(path: Path) -> None:
    lines = numpy_section_lines(path.read_text(encoding="utf-8"))

    assert not lines, (
        f"{path.relative_to(SOURCE_ROOT.parent.parent)}: NumPy section underlined "
        f"with dashes at line(s) {lines}; write a Google section (Args:, "
        f"Returns:, Raises:, Examples:, Note:)"
    )
