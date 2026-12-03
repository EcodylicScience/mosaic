"""Which columns carry a length, and so scale from pixels to centimeters.

The one classifier is shared by ``scale-to-cm``, ``scale-to-bl`` and the
converters, so its contract is pinned here and not through a feature.
"""

from __future__ import annotations

import pytest

from mosaic.core.length_columns import (
    CARRIED_LENGTH_NAMES,
    KEYPOINT_PREFIXES,
    LENGTH_NAMES,
    LENGTH_PREFIXES,
    POINT_SET_PREFIXES,
    scalable_columns,
)
from mosaic.core.schema import TRACK_SCHEMAS
from tests.helpers import CARRIED_LENGTH_COLUMNS


# --- which columns carry a length --------------------------------------------


def test_positions_and_keypoints_scale() -> None:
    chosen = scalable_columns(["X", "Y", "X#wcentroid", "poseX0", "poseY3", "bbox_x1"])
    assert set(chosen) == {"X", "Y", "X#wcentroid", "poseX0", "poseY3", "bbox_x1"}


def test_angles_counts_and_identifiers_do_not_scale() -> None:
    """Multiplying a heading by a distance ratio yields a plausible wrong number."""
    chosen = scalable_columns(
        ["ANGLE", "ANGULAR_V", "frame", "time", "id", "group", "sequence", "det_cls"]
    )
    assert chosen == []


def test_a_keypoint_confidence_does_not_scale() -> None:
    """``poseP`` shares its prefix with the coordinates and carries no length."""
    assert scalable_columns(["poseP0", "poseP1"]) == []


# --- the lengths a converter carries from its source -------------------------


@pytest.mark.parametrize("name", CARRIED_LENGTH_COLUMNS)
def test_a_carried_length_is_scalable_alone(name: str) -> None:
    assert scalable_columns([name]) == [name]


@pytest.mark.parametrize("name", CARRIED_LENGTH_COLUMNS)
def test_a_carried_length_is_scalable_under_a_suffix(name: str) -> None:
    assert scalable_columns([f"{name}#head"]) == [f"{name}#head"]


def test_the_carried_lengths_are_among_the_length_names() -> None:
    assert CARRIED_LENGTH_NAMES <= LENGTH_NAMES


def test_the_carried_lengths_are_the_six_a_converter_carries() -> None:
    assert CARRIED_LENGTH_NAMES == frozenset(CARRIED_LENGTH_COLUMNS)


# --- the correspondence with the converter's own classifier -------------------
#
# The TREx converter divides a named set of columns *out* into pixels. Anything
# on that list that the classifier does not mark as a length is a column stuck
# in pixels inside a centimeter table, and it stays a plausible float the whole
# way down.


def test_every_length_trex_divides_out_is_marked_as_a_length() -> None:
    from mosaic.core.track_library.trex import LENGTH_FIELDS

    stranded = sorted(f for f in LENGTH_FIELDS if not scalable_columns([f]))
    assert stranded == []


def test_nothing_trex_calls_dimensionless_is_marked_as_a_length() -> None:
    """`midline_length` is pixels sitting under a name that reads like a length."""
    from mosaic.core.track_library.trex import DIMENSIONLESS_FIELDS

    scaled = sorted(f for f in DIMENSIONLESS_FIELDS if scalable_columns([f]))
    assert scaled == []


# --- the families of columns that name points --------------------------------


def test_the_keypoint_prefixes_cover_what_the_schemas_declare_and_the_scores() -> None:
    axes = {axis for schema in TRACK_SCHEMAS.values() for axis in schema.pose_axes}
    required = {
        prefix
        for schema in TRACK_SCHEMAS.values()
        for prefix in schema.required_prefixes
    }
    assert {f"pose{axis}" for axis in axes} <= set(KEYPOINT_PREFIXES)
    assert required <= set(KEYPOINT_PREFIXES)
    assert "poseP" in KEYPOINT_PREFIXES


def test_the_length_prefixes_are_the_point_prefixes_that_carry_a_length() -> None:
    assert set(LENGTH_PREFIXES) <= {*KEYPOINT_PREFIXES, *POINT_SET_PREFIXES}
    assert set(POINT_SET_PREFIXES) <= set(LENGTH_PREFIXES)
