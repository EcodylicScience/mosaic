"""The parameter help cards: how to choose a value for a setting.

One YAML file beside this module holds one card, and the file's stem is the
card's name. :func:`load_help_cards` reads them. A card names the parameters it
covers as text only: ``core`` does not import the feature library that declares
them.

Imports pydantic, yaml, the standard library and ``core.strict_model`` only.
"""

from __future__ import annotations

import re
from functools import cache
from pathlib import Path, PurePosixPath
from typing import Annotated, ClassVar, Final, Literal, Self
from urllib.parse import urlsplit

import yaml
from pydantic import (
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)

from mosaic.core.strict_model import StrictModel, located

__all__ = ["HelpCard", "load_help_cards"]

_Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

_DOI: Final = re.compile(r"10\.\d{4,9}/\S+")
_HOST_LABEL: Final = re.compile(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?")
_PRIVATE_TOP_LEVEL_DOMAINS: Final = frozenset(
    {"arpa", "home", "internal", "invalid", "lan", "local", "localhost", "test"}
)


def _is_public_host(host: str) -> bool:
    """True for a domain name that resolves outside a private network by its form.

    An IP address, a single label and a name under a reserved suffix are not.
    """
    labels = host.split(".")
    return (
        len(labels) > 1
        and all(_HOST_LABEL.fullmatch(label) for label in labels)
        and not labels[-1].isdigit()
        and labels[-1] not in _PRIVATE_TOP_LEVEL_DOMAINS
    )


class Source(StrictModel):
    """A public source of a card's advice, at exactly one location.

    Attributes:
        citation: The work, as a reader would cite it.
        where: The place in the work that holds the statement.
        doi: Its DOI, without a resolver address.
        url: Its ``https`` address on a public host.
        path: Its path in the mosaic repository, relative to the root.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    citation: _Text
    where: _Text
    doi: _Text | None = None
    url: _Text | None = None
    path: _Text | None = None

    @field_validator("doi")
    @classmethod
    def _check_doi(cls, doi: str | None) -> str | None:
        if doi is not None and not _DOI.fullmatch(doi):
            raise ValueError(f"{doi!r} is not a DOI of the form 10.<digits>/<suffix>")
        return doi

    @field_validator("url")
    @classmethod
    def _check_url(cls, url: str | None) -> str | None:
        if url is None:
            return url
        parts = urlsplit(url)
        if (
            any(character.isspace() for character in url)
            or parts.scheme != "https"
            or parts.username is not None
            or not _is_public_host(parts.hostname or "")
        ):
            raise ValueError(f"{url!r} is not an https address on a public host")
        return url

    @field_validator("path")
    @classmethod
    def _check_path(cls, path: str | None) -> str | None:
        if path is None:
            return path
        if (
            path.startswith(("/", "~"))
            or "\\" in path
            or ".." in PurePosixPath(path).parts
        ):
            raise ValueError(f"{path!r} is not a relative path without '..'")
        return path

    @model_validator(mode="after")
    def _check_one_location(self) -> Self:
        if sum(place is not None for place in (self.doi, self.url, self.path)) != 1:
            raise ValueError("a source has exactly one of doi, url and path")
        return self


class StartingPoint(StrictModel):
    """The value to begin with, and what supports it.

    Attributes:
        basis: ``source`` when a source of the card supports the value, and
            ``starting_point`` when only the reason and the check do.
        value: The value, or how to arrive at one.
        reason: Why to begin there.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    basis: Literal["source", "starting_point"]
    value: _Text
    reason: _Text


class HelpCard(StrictModel):
    """How to choose one setting.

    Attributes:
        name: The file's stem, such as ``wavelet.f_max``.
        applies_to: The parameters the card covers, as ``<step type>.<field>``.
        does: What the setting does.
        how_to_choose: How to arrive at a value for one's own data.
        starting_point: The value to begin with.
        how_to_check: How to tell whether the chosen value works.
        common_mistake: The mistake that the setting invites.
        sources: The public sources of the advice.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    name: _Text
    applies_to: Annotated[tuple[_Text, ...], Field(min_length=1)]
    does: _Text
    how_to_choose: _Text
    starting_point: StartingPoint
    how_to_check: _Text
    common_mistake: _Text
    sources: tuple[Source, ...] = ()

    @field_validator("applies_to")
    @classmethod
    def _check_targets(cls, targets: tuple[str, ...]) -> tuple[str, ...]:
        repeated = sorted({name for name in targets if targets.count(name) > 1})
        if repeated:
            raise ValueError(f"{', '.join(repeated)} is named more than once")
        return targets

    @model_validator(mode="after")
    def _check_basis(self) -> Self:
        if self.starting_point.basis == "source" and not self.sources:
            raise ValueError("basis 'source' needs at least one source")
        return self


def _read_card(path: Path) -> HelpCard:
    """The card that *path* holds, named by the file's stem.

    Raises:
        ValueError: The file name has no dot before ``.yaml``, the file is not
            a mapping in UTF-8 YAML, it sets ``name``, or it is not a valid card.
            The message names the file.
    """
    if "." not in path.stem:
        raise ValueError(f"{path}: a card's name contains a dot, as in step.field")
    try:
        data: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (yaml.YAMLError, UnicodeDecodeError) as error:
        raise ValueError(f"{path}: {error}") from error
    if not isinstance(data, dict):
        raise ValueError(f"{path}: a card is a mapping of keys to values")
    if "name" in data:
        raise ValueError(f"{path}: the file sets name, which is the file's stem")
    try:
        return HelpCard.model_validate({**data, "name": path.stem})
    except ValidationError as error:
        raise ValueError(f"{path}: {located(error)}") from error


@cache
def _read_directory(directory: Path) -> tuple[HelpCard, ...]:
    cards = sorted(map(_read_card, directory.glob("*.yaml")), key=lambda c: c.name)
    covered: dict[str, str] = {}
    for card in cards:
        for target in card.applies_to:
            first = covered.setdefault(target, card.name)
            if first != card.name:
                raise ValueError(
                    f"{directory / f'{first}.yaml'} and "
                    f"{directory / f'{card.name}.yaml'} both cover {target}"
                )
    return tuple(cards)


def load_help_cards(directory: Path | None = None) -> tuple[HelpCard, ...]:
    """Every help card in *directory*, sorted by name.

    A directory is read once per process.

    Args:
        directory: Where the ``*.yaml`` cards are. The cards that ship with
            mosaic by default.

    Raises:
        ValueError: A file is not a valid card, or two cards cover one
            parameter. The message names the file or files.
    """
    return _read_directory(directory or Path(__file__).parent)
