"""``mosaic features help [NAME]``: how to choose a parameter's value."""

from __future__ import annotations

import textwrap
from typing import TYPE_CHECKING, Annotated

import typer

from mosaic.cli._io import emit_json, fail_classified
from mosaic.cli._render import render_table
from mosaic.core.pipeline.error_kind import ClassifiedError

if TYPE_CHECKING:
    from mosaic.core.pipeline.graph.parameter_help import CardHelp

_WIDTH = 80


def help_command(
    name: Annotated[
        str | None,
        typer.Argument(
            help=(
                "A card (wavelet.f_max), a parameter (individual-wavelet.f_max) or "
                "a step type (ffgroups, all its cards). Lists the cards when "
                "omitted."
            )
        ),
    ] = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit the cards as JSON.")
    ] = False,
) -> None:
    """Show how to choose a parameter's value, from its help card.

    A card says what the setting does, how to choose it for your own data, what
    value to start from and on what basis, how to check the choice, the mistake
    it invites and the public sources of the advice. Only some parameters have a
    card. Without a name the cards and the parameters they cover are listed.
    """
    from mosaic.core.pipeline.graph import read_help_cards
    from mosaic.core.pipeline.graph.parameter_help import HelpCardNotFound

    try:
        result = read_help_cards(name)
    except HelpCardNotFound as error:
        message = (
            f"{error}. `mosaic features help` lists all cards."
            if error.nothing_close
            else None
        )
        fail_classified(error, as_json=as_json, message=message)
    except ClassifiedError as error:
        fail_classified(error, as_json=as_json)
    if as_json:
        emit_json(result.model_dump(mode="json"))
    elif name is None:
        render_table(
            [
                {
                    "card": card.name,
                    "parameters": ", ".join(p.name for p in card.parameters),
                }
                for card in result.cards
            ],
            ["card", "parameters"],
        )
    else:
        typer.echo("\n\n".join(map(_card_text, result.cards)))


def _wrapped(text: str, *, indent: str = "") -> str:
    """*text* wrapped to the page, with no word or address split.

    *indent* starts every line after the first.
    """
    return textwrap.fill(
        text,
        width=_WIDTH,
        subsequent_indent=indent,
        break_long_words=False,
        break_on_hyphens=False,
    )


def _card_text(card: CardHelp) -> str:
    """One card as headed sections, its sources last."""
    from mosaic.core.pipeline.graph.parameter_help import (
        BASIS_TEXT,
        parameter_value_text,
    )

    start = card.starting_point
    sources = [
        _wrapped(
            f"- {source.citation} {source.where}. "
            + (f"doi:{source.doi}" if source.doi else source.url or source.path or ""),
            indent="  ",
        )
        for source in card.sources
    ]
    sections = [
        ("What it does", [_wrapped(card.does)]),
        ("How to choose", [_wrapped(card.how_to_choose)]),
        (
            "Starting point",
            [
                _wrapped(start.value),
                _wrapped(start.reason),
                f"Basis: {BASIS_TEXT[start.basis]}",
            ],
        ),
        ("How to check", [_wrapped(card.how_to_check)]),
        ("Common mistake", [_wrapped(card.common_mistake)]),
        ("Sources", sources or ["None."]),
    ]
    head = [card.name] + [
        f"  {parameter.name}: {parameter_value_text(parameter)}"
        for parameter in card.parameters
    ]
    return "\n\n".join(
        ["\n".join(head)]
        + ["\n".join([heading, *lines]) for heading, lines in sections]
    )
