"""Run a ``mosaic`` command the way a test asserts on its ``--json`` output."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from pydantic import TypeAdapter
from typer.testing import CliRunner, Result

from mosaic.cli import app

_PAYLOAD: Final = TypeAdapter(dict[str, object])
_FAILED_ENTRIES: Final = TypeAdapter(list[dict[str, object]])


def invoke_ok(args: Sequence[str]) -> Result:
    """Run ``mosaic`` with *args*, assert it exited 0, and return the result.

    A failure names the exit code and both streams, because a command says why it
    failed on stderr.
    """
    result = CliRunner().invoke(app, list(args))
    assert result.exit_code == 0, (
        f"exit={result.exit_code}\nstdout={result.stdout}\nstderr={result.stderr}"
    )
    return result


def exited_with(result: Result, code: int) -> dict[str, object]:
    """Assert that *result* exited with *code*, and return its JSON object.

    A failure names the exit code, both streams and the exception, because a sizing
    verb that did not exit is one that raised.
    """
    assert result.exit_code == code, (
        f"exit={result.exit_code}\nstdout={result.stdout}\nstderr={result.stderr}\n"
        f"exception={result.exception!r}"
    )
    return _PAYLOAD.validate_json(result.stdout)


def invoke_json(args: Sequence[str]) -> dict[str, object]:
    """Run ``mosaic`` with *args*, assert it exited 0, and return its JSON object."""
    return _PAYLOAD.validate_json(invoke_ok(args).stdout)


def failed_entries(payload: dict[str, object]) -> list[dict[str, object]]:
    """The ``failed_entries`` of a conversion command's JSON, each a JSON object."""
    return _FAILED_ENTRIES.validate_python(payload["failed_entries"])
