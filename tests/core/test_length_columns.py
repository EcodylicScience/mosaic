"""Which columns carry a length, and so scale from pixels to centimeters.

The one classifier is shared by ``scale-to-cm``, ``scale-to-bl`` and the
converters, so its contract is pinned here and not through a feature.
"""

from __future__ import annotations

from mosaic.core.length_columns import scalable_columns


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
