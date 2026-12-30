"""The cell that records the tables of the runs a row's params name."""

from __future__ import annotations

import pytest

from mosaic.core.pipeline.param_runs import (
    decode_param_runs,
    encode_param_runs,
    param_runs_moved,
    referred_value,
)


def test_the_value_of_a_referred_row_is_its_digest_or_says_what_is_missing() -> None:
    assert referred_value("0a1b") == "0a1b"
    assert referred_value("") == "undigested"
    assert referred_value(None) == "none"


@pytest.mark.parametrize(
    ("values", "cell"),
    [
        ({}, ""),
        ({"bouts": "0a1b"}, "bouts=0a1b"),
        ({"zones": "none", "bouts": "undigested"}, "bouts=undigested,zones=none"),
    ],
    ids=["no-field", "one", "two"],
)
def test_a_cell_names_each_field_in_order(values: dict[str, str], cell: str) -> None:
    assert encode_param_runs(values) == cell
    assert decode_param_runs(cell) == values


@pytest.mark.parametrize(
    ("recorded", "now", "moved"),
    [
        ("bouts=0a1b,zones=2c3d", "bouts=0a1b,zones=2c3d", False),
        ("bouts=0a1b,zones=2c3d", "bouts=0a1b,zones=4e5f", True),
        ("bouts=none", "bouts=0a1b", True),
        ("", "bouts=0a1b", True),
        ("bouts=0a1b", "bouts=0a1b,zones=none", True),
        # A field that the current cell leaves out is not compared.
        ("bouts=0a1b,zones=2c3d", "bouts=0a1b", False),
        ("", "", False),
    ],
    ids=["equal", "one-moved", "appeared", "blank", "new-field", "left-out", "both"],
)
def test_each_current_field_is_compared(recorded: str, now: str, moved: bool) -> None:
    assert param_runs_moved(recorded, now) is moved
