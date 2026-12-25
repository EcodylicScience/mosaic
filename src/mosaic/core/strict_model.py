"""Declares mosaic's strict pydantic base and renders the failures its models raise.

Imports pydantic and the standard library only. :func:`terse` and :func:`located` live
here because they render a pydantic validation failure, and this module declares
the pydantic base mosaic's models share. Both mosaic's command line and
mosaic-queue's submit commands print one. :func:`read_toml_model` reads a file into
a model and renders its failures with :func:`located`. :func:`is_none` is the
condition under which a model leaves a field out of its dump.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, ValidationError

__all__ = ["StrictModel", "is_none", "located", "read_toml_model", "terse"]


class StrictModel(BaseModel):
    """BaseModel with extra="forbid" to reject unknown fields."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")


def is_none(value: object) -> bool:
    """Whether *value* is ``None``, for a field left out of a dump when unset.

    ``Field(default=None, exclude_if=is_none)`` keeps the dump of a model that does
    not set the field as it was before the field was added.
    """
    return value is None


def terse(exc: Exception) -> str:
    """The part of *exc* a person needs, without the validator's scaffolding.

    A pydantic ``ValidationError`` renders as several lines carrying the input
    that failed, its type, and a documentation URL. Those help someone debugging
    a model. Someone who mistyped a tag value wants the one sentence saying so.
    Non-pydantic exceptions are returned as they are.
    """
    if not isinstance(exc, ValidationError):
        return str(exc)
    messages = [_without_prefix(entry["msg"]) for entry in exc.errors()]
    return "; ".join(m for m in messages if m) or str(exc)


def located(exc: Exception) -> str:
    """Each failure of *exc* with the dotted location of the field it names.

    :func:`terse` drops where a failure happened, which suits a single value. A
    file with many keys needs the key: an unknown key or an out-of-range number
    reads as ``motion.mean_speed: Input should be greater than or equal to 0``.
    A failure of a whole model has no location and renders as its bare message.
    Failures are joined with ``"; "``. Non-pydantic exceptions are returned as
    they are.

    Args:
        exc: The exception to render.

    Returns:
        The rendered failures.
    """
    if not isinstance(exc, ValidationError):
        return str(exc)
    parts: list[str] = []
    for entry in exc.errors():
        message = _without_prefix(entry["msg"])
        location = ".".join(str(part) for part in entry["loc"])
        parts.append(f"{location}: {message}" if location else message)
    return "; ".join(parts) or str(exc)


def read_toml_model[ModelT: BaseModel](
    path: Path, model: type[ModelT], kind: str
) -> ModelT:
    """Read the TOML file at *path* into *model*.

    Args:
        path: The file to read.
        model: The model that validates the file's top-level table.
        kind: What the file is, with its article, for the refusal: ``"a window
            file"``.

    Returns:
        The validated model.

    Raises:
        ValueError: The file is not valid UTF-8 TOML, or *model* refuses it. The
            message names *path* and, for a refusal, each refused field.
    """
    with path.open("rb") as handle:
        try:
            document = tomllib.load(handle)
        except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
            msg = f"{path} is not valid TOML: {error}"
            raise ValueError(msg) from error
    try:
        return model.model_validate(document)
    except ValidationError as error:
        msg = f"{path} is not {kind}: {located(error)}"
        raise ValueError(msg) from error


def _without_prefix(message: object) -> str:
    """The message of one failure, without the prefix pydantic adds to a raised error."""
    # Pydantic prefixes a raised ValueError with "Value error, ". The rest is the
    # message the model's own validator wrote.
    return str(message).removeprefix("Value error, ")
