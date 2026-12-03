"""Which table columns carry a length, and so scale between pixels and centimeters.

A column carries a length when its base name, the part before any ``#``, is in
``LENGTH_NAMES``, or when its name starts with one of ``LENGTH_PREFIXES``. The
exceptions are names that start with one of the prefixes that carry no length:
keypoint confidences and ``midline_length``. Angles, counts, probabilities and
identifiers carry none.

The track converters in ``core`` and the scaling features in ``behavior`` share
this one classifier, so it imports the standard library only.
"""

from __future__ import annotations

__all__ = [
    "CARRIED_LENGTH_NAMES",
    "LENGTH_NAMES",
    "LENGTH_PREFIXES",
    "scalable_columns",
]

# Lengths a converter carries from its source in pixels: a tracker's smoothed
# position, the distance it records between two rows, the center of the arena
# and the length of the body it measured. The converter computes none of them.
CARRIED_LENGTH_NAMES: frozenset[str] = frozenset(
    {
        "pos_x_wma",
        "pos_y_wma",
        "travelled_dist_diff",
        "arena_center_x",
        "arena_center_y",
        "tracker_body_length",
    }
)

# Column families that carry a length, and so scale. Read after stripping a
# ``#`` suffix, so ``X``, ``X#wcentroid`` and ``X#head`` are all covered.
#
# The TREx part of the set is kept in step with
# ``mosaic.core.track_library.trex.LENGTH_FIELDS``, which is the list the TREx
# converter divides *back out*. A name on one list and not the other is a column
# that goes to pixels and never returns, and the number stays plausible the whole
# way down -- a border distance in pixels compared against a threshold in
# centimeters keeps every frame and says nothing. Two tests pin the
# correspondence in both directions. ``CARRIED_LENGTH_NAMES`` is no part of that
# list.
LENGTH_NAMES: frozenset[str] = CARRIED_LENGTH_NAMES | frozenset(
    {
        "X",
        "Y",
        "SPEED",
        "VX",
        "VY",
        "AX",
        "AY",
        "speed",
        "vx",
        "vy",
        # What TREx additionally reports as a length.
        "SPEED_SMOOTH",
        "SPEED_OLD",
        "ACCELERATION",
        "ACCELERATION_SMOOTH",
        "BORDER_DISTANCE",
        "NEIGHBOR_DISTANCE",
        "midline_segment_length",
        "segment_length",
    }
)
LENGTH_PREFIXES: tuple[str, ...] = ("poseX", "poseY", "bbox_", "midline_")

# Confidences share the ``pose`` prefix with the coordinates and carry no length.
# ``midline_length`` shares the ``midline_`` prefix with three genuine lengths
# and carries none either: TREx's centimeter conversion for it is commented out
# in ``OutputLibrary.cpp``, so it is pixels sitting beside ``midline_x``,
# ``midline_y`` and ``midline_segment_length``, which are not. The prefix is
# long enough to spare ``midline_segment_length``.
_NOT_LENGTH_PREFIXES: tuple[str, ...] = ("poseP", "midline_length")


def scalable_columns(columns: list[str]) -> list[str]:
    """Which of *columns* carry a length, and therefore scale.

    Angles, counts, probabilities and identifiers do not appear: multiplying a
    heading by a distance ratio would produce a number with no meaning, and the
    silence of that failure is the point -- it would still be a plausible float.
    """
    out: list[str] = []
    for name in columns:
        if name.startswith(_NOT_LENGTH_PREFIXES):
            continue
        base = name.split("#", 1)[0]
        if base in LENGTH_NAMES or name.startswith(LENGTH_PREFIXES):
            out.append(name)
    return out
