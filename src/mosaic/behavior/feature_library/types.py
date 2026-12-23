from __future__ import annotations

from typing import Annotated, Final, Literal, TypeAlias, override

from pydantic import AfterValidator, Field

from mosaic.core.params import Declared, DeclaredModel, NestedParams

__all__ = [
    "INTERPOLATION_CONFIG_DESCRIPTION",
    "KEEP_UNTRACKED_FIELD",
    "PAYLOAD_COLUMNS_DESCRIPTION",
    "Dimensions",
    "InterpolationConfig",
    "PayloadColumnNames",
    "PoolConfig",
    "SamplingConfig",
]

_LINEAR_INTERP_LIMIT_DESCRIPTION = (
    "How far linear interpolation reaches into a gap, a run of missing rows, "
    "from each side. A gap of up to twice this length is filled whole. A longer "
    "gap is filled this far from each end. A gap at the start or end of a track "
    "is filled this far from its one side, with the nearest value."
)

_EDGE_FILL_LIMIT_DESCRIPTION = (
    "How many more rows, on each side of what interpolation left missing, take "
    "a copy of the adjacent filled value. This applies inside long gaps and at "
    "the ends of a track. A value still missing after that, in a row that "
    "max_missing_fraction keeps, takes the median of its column over that track."
)

_MAX_MISSING_FRACTION_DESCRIPTION = (
    "Fraction of missing columns above which a row is dropped entirely."
)

_KEEP_UNTRACKED_FRAMES_DESCRIPTION = (
    "Keep the frames where one animal of a pair is untracked after cleaning, "
    "which a pair feature otherwise drops. A kept frame holds the untracked "
    "animal's values interpolated linearly between its tracked frames, and "
    "held at its nearest tracked value before the first and after the last. "
    "Each animal also gets a 0 or 1 tracked column: 1 where it is tracked and "
    "0 where its values are interpolated. The time of a kept frame is the "
    "tracked animal's. A frame where neither animal is tracked has no row. "
    "Unset, the frames are dropped and the field leaves the run's identity."
)

_SMOOTH_WIN_DESCRIPTION = (
    "Length of the moving-average window applied to smooth position and "
    "angle values before feature computation. A value of 1 or less "
    "disables smoothing."
)

_POOL_SIZE_DESCRIPTION = (
    "Number of candidates collected before selecting the final templates. "
    "Unset sets the pool to the target template count, so selection makes "
    "no reduction."
)

_ALLOCATION_DESCRIPTION = (
    "How the per-entry quota for the pool is computed. reservoir performs "
    "weighted reservoir sampling in one pass. exact counts rows first, "
    "then samples a second pass with proportional quotas."
)

_MAX_ENTRY_FRACTION_DESCRIPTION = (
    "Cap on one entry's contribution to the pool, as a fraction of the "
    "pool size. Unset applies no cap, so each entry's share is "
    "proportional to its row count. The effective cap never drops below "
    "one divided by the number of entries seen so far, so the pool can "
    "still fill completely."
)


INTERPOLATION_CONFIG_DESCRIPTION = "Interpolation settings for missing pose data."
"""What a field holding an :class:`InterpolationConfig` over pose data is
described as, written once.

``PairEgocentricFeatures`` and ``PairPoseDistancePCA`` reach this rather than
spelling it. ``ApproachAvoidance`` and ``PairPosition`` deliberately do not --
the first names the gaps it fills and the second interpolates position rather
than pose, so both say something this does not.

As with ``POSE_CONFIG_DESCRIPTION``, it must not restate the class docstring
above: pydantic drops a field description identical to the referenced schema's.
"""


def _sorted_unique(names: list[str]) -> list[str]:
    """*names* sorted, each once."""
    return sorted(set(names))


PayloadColumnNames: TypeAlias = Annotated[
    list[str], Field(min_length=1), AfterValidator(_sorted_unique)
]
"""The payload columns that a step reads, sorted and each named once.

The normalized list enters the run identity. Two spellings that differ in order
or repeats name one run. Each field states its prose beside the field, as
``mosaic.core.params.Probability`` explains.
"""

PAYLOAD_COLUMNS_DESCRIPTION = (
    "The payload columns to read. Unset, every numeric payload column of the "
    "input is read. A name of an identity or bookkeeping column, or of a "
    "column that the input lacks, raises. The order and repeats of the names "
    "do not change the run."
)
"""The prose of a ``columns: PayloadColumnNames | None`` field.

``ExtractTemplates``, ``ExtractLabeledTemplates``, ``ArHmmFeature`` and
``TemporalStackingFeature`` read every numeric payload column of their input
unless the field names some.
"""


type Dimensions = Literal[2, 3]
"""The number of spatial axes a feature measures in: 2 for the plane, 3 for space."""


class InterpolationConfig(NestedParams):
    """Interpolation parameters for missing pose/position data."""

    linear_interp_limit: Annotated[
        int,
        Declared(
            _LINEAR_INTERP_LIMIT_DESCRIPTION,
            unit="frames",
            descriptive_name="Interpolation reach from each side",
        ),
    ] = Field(default=10, ge=1)
    edge_fill_limit: Annotated[
        int,
        Declared(
            _EDGE_FILL_LIMIT_DESCRIPTION,
            unit="frames",
            descriptive_name="Fill reach after interpolation",
        ),
    ] = Field(default=3, ge=0)
    max_missing_fraction: Annotated[
        float,
        Declared(
            _MAX_MISSING_FRACTION_DESCRIPTION,
            descriptive_name="Maximum missing fraction per row",
        ),
    ] = Field(default=0.10, ge=0.0, le=1.0)
    keep_untracked_frames: Annotated[
        bool,
        Declared(
            _KEEP_UNTRACKED_FRAMES_DESCRIPTION,
            descriptive_name="Keep frames missing one individual",
        ),
    ] = False

    @override
    def identity_dump(self) -> dict[str, object]:
        """The ``model_dump()``, without ``keep_untracked_frames`` while it is unset.

        A run that drops the frames keeps the identifier it had before the field
        existed.
        """
        return self.drop_at_default(self.model_dump(), ("keep_untracked_frames",))


KEEP_UNTRACKED_FIELD: Final = "interpolation.keep_untracked_frames"
"""The params path of :attr:`InterpolationConfig.keep_untracked_frames`.

A feature's output declaration names it where the tracked columns of a pair table
appear only while it is set.
"""


class SamplingConfig(DeclaredModel):
    """Temporal smoothing parameters."""

    smooth_win: Annotated[
        int,
        Declared(
            _SMOOTH_WIN_DESCRIPTION,
            unit="frames",
            descriptive_name="Smoothing window length",
        ),
    ] = Field(default=0, ge=0)


class PoolConfig(DeclaredModel):
    """Candidate pool configuration for template extraction.

    Controls how per-entry contributions to the candidate pool are
    allocated before the final template selection step.
    """

    size: Annotated[
        int | None,
        Declared(_POOL_SIZE_DESCRIPTION, descriptive_name="Candidate pool size"),
    ] = None
    allocation: Annotated[
        Literal["reservoir", "exact"],
        Declared(_ALLOCATION_DESCRIPTION, descriptive_name="Pool allocation method"),
    ] = "reservoir"
    max_entry_fraction: Annotated[
        float | None,
        Declared(
            _MAX_ENTRY_FRACTION_DESCRIPTION,
            descriptive_name="Maximum pool fraction per entry",
        ),
    ] = Field(default=None, ge=0.0, le=1.0)
