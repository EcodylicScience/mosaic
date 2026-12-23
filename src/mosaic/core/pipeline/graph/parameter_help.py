"""The parameter help cards, joined to what the catalog says of their parameters.

:mod:`mosaic.core.help_cards` holds the advice and names parameters as text.
:func:`read_help_cards` looks a name up and adds each parameter's unit, default
and whether a recipe must set it, read from the step type's params schema.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from difflib import get_close_matches
from typing import ClassVar, Final

from mosaic.core.help_cards import HelpCard, load_help_cards
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.error_kind import ClassifiedError, ErrorKind

from .param_table import param_fields
from .resolve import StepTypeNotFound, describe_step_type
from .wire import GraphModel

__all__ = ["read_help_cards"]

BASIS_TEXT: Final[Mapping[str, str]] = {
    "source": "a source.",
    "starting_point": "a starting point to check, not a published recommendation.",
}
"""Each basis of a starting point, as a card's reader is told it."""


class HelpParameter(GraphModel):
    """One parameter a card covers.

    Attributes:
        name: ``<step type>.<field>``.
        unit: Its declared unit, empty when it declares none.
        default: Its default value, ``None`` when it has none to print.
        required: Whether a recipe must set it.
    """

    name: str
    unit: str
    default: JsonValue
    required: bool


class CardHelp(HelpCard):
    """A help card and the parameters it covers, as the catalog declares them.

    Attributes:
        parameters: One per name in ``applies_to``, in that order.
    """

    parameters: tuple[HelpParameter, ...]


class HelpCards(GraphModel):
    """The cards that a name stands for.

    Attributes:
        cards: The cards, sorted by name.
    """

    cards: tuple[CardHelp, ...]


class HelpCardNotFound(ClassifiedError, LookupError):
    """A name that stands for no help card.

    Attributes:
        name: The name that was looked up.
        cards: The name of every card.
        nothing_close: Whether the message has nothing to suggest for a name that
            is not a step type.
    """

    error_kind: ClassVar[ErrorKind] = "not_found"

    def __init__(
        self,
        message: str,
        name: str,
        cards: tuple[str, ...],
        *,
        nothing_close: bool = False,
    ) -> None:
        super().__init__(message)
        self.name: str = name
        self.cards: tuple[str, ...] = cards
        self.nothing_close: bool = nothing_close

    def error_detail(self) -> dict[str, JsonValue]:
        """Return the name that was looked up and the name of every card."""
        return {"name": self.name, "cards": list(self.cards)}


def read_help_cards(name: str | None = None) -> HelpCards:
    """The help cards that *name* stands for.

    Reads the units and defaults from the catalog, which imports the feature
    library.

    Args:
        name: A card (``wavelet.f_max``), a parameter
            (``individual-wavelet.f_max``) or a step type (``ffgroups``, all its
            cards). Every card when ``None``.

    Raises:
        ClassifiedError: Of kind ``not_found``, when *name* stands for no card.
            The message suggests cards, and the detail lists every card's name.
    """
    cards = load_help_cards()
    if name is not None:
        cards = _matching(name, cards)
    return HelpCards(cards=tuple(map(_joined, cards)))


def help_cards_of(step_type: str) -> dict[str, str]:
    """Each parameter path of *step_type* that a card covers, and the card's name."""
    prefix = f"{step_type}."
    return {
        target.removeprefix(prefix): card.name
        for card in load_help_cards()
        for target in card.applies_to
        if target.startswith(prefix)
    }


def _matching(name: str, cards: tuple[HelpCard, ...]) -> tuple[HelpCard, ...]:
    """The cards that *name* names as a card, a parameter or a step type."""
    # A card's name that is also a parameter is a card of that parameter, so the
    # order of the first two does not matter. A step type's name has no dot.
    found = (
        tuple(card for card in cards if card.name == name)
        or tuple(card for card in cards if name in card.applies_to)
        or tuple(
            card
            for card in cards
            if any(target.partition(".")[0] == name for target in card.applies_to)
        )
    )
    if found:
        return found
    raise _not_found(name, cards)


def _not_found(name: str, cards: tuple[HelpCard, ...]) -> HelpCardNotFound:
    """The error for a *name* that stands for none of *cards*."""
    names = tuple(card.name for card in cards)
    try:
        _ = describe_step_type(name)
    except StepTypeNotFound:
        pass
    else:
        return HelpCardNotFound(f"the step type {name!r} has no help card", name, names)
    suggested = _close_names(name, cards)
    if not suggested:
        return HelpCardNotFound(
            f"no help card for {name!r}, and no card's name is close to it",
            name,
            names,
            nothing_close=True,
        )
    return HelpCardNotFound(
        f"no help card for {name!r}. Did you mean {', '.join(suggested)}?",
        name,
        names,
    )


def _close_names(name: str, cards: tuple[HelpCard, ...]) -> list[str]:
    """The covered step types and the cards that *name* may be a mistyping of.

    A bare parameter, typed correctly or nearly, suggests the cards that cover it.
    """
    targets = [
        (card.name, *target.partition(".")[::2])
        for card in cards
        for target in card.applies_to
    ]
    step_types = sorted({step_type for _, step_type, _ in targets})
    fields = sorted({field for _, _, field in targets})
    near_fields = get_close_matches(name, fields)
    suggested = (
        get_close_matches(name, step_types)
        + [card for near in near_fields for card, _, field in targets if field == near]
        + get_close_matches(name, [card.name for card in cards])
    )
    return list(dict.fromkeys(suggested))


def _joined(card: HelpCard) -> CardHelp:
    """*card* with what the catalog declares for each parameter it covers."""
    parameters = tuple(map(_parameter, card.applies_to))
    return CardHelp.model_validate({**card.model_dump(), "parameters": parameters})


def _parameter(target: str) -> HelpParameter:
    """What the catalog declares for the parameter *target*."""
    step_type, _, path = target.partition(".")
    entry = describe_step_type(step_type)
    (field,) = [
        field
        for field in param_fields(entry.params_schema or {}, entry.reference_fields)
        if field.path == path
    ]
    return HelpParameter(
        name=target,
        unit=str(field.spec.get("x-mosaic-unit", "")),
        default=field.spec.get("default"),
        required=field.required,
    )


def parameter_value_text(parameter: HelpParameter, *, quote: str = "") -> str:
    """A covered parameter's unit and default, leaving out an empty unit.

    *quote* stands on both sides of the default, as a code mark does.
    """
    value = (
        "required"
        if parameter.required
        else f"default {quote}{json.dumps(parameter.default)}{quote}"
    )
    return ", ".join(filter(None, [parameter.unit, value]))
