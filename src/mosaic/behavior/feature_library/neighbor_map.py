"""Where the neighbors of a focal individual sit, as a map around it.

``neighbor-delta-response`` places every neighbor in the focal's own frame, and
this feature counts those positions on a square grid centered on the focal. A
dense ring around the center is a group that keeps a distance, and a dense patch
beside or ahead of the focal is a group with a formation.

``density`` divides the count of a bin by the focal observations and by the area
of the bin, so it does not depend on the length of a recording or on the grid. It
rises with the number of neighbors and falls with the space they have: animals that
ignore each other fill the map at the level that the group size and the arena give,
which is near zero only in an arena much larger than the map. The same chain with
``time_shuffle`` set on ``neighbor-delta-response`` measures that level, so groups
or arenas of different sizes are each compared with their own shuffled map. A share
of the binned neighbors, which is the ``occupancy`` of ``nn-delta-bins``, sums to 1
whatever the level.

The offsets keep the unit of the positions they were computed from. Recordings whose
animals differ in size are compared in body lengths, by running ``scale-to-bl``,
which divides by one length per sequence, before ``neighbor-delta-response``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, ClassVar, final

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import Field

from mosaic.core.params import Declared, Params
from mosaic.core.pipeline.column_contract import (
    Column,
    ParamColumn,
    Provides,
    Requirement,
)
from mosaic.core.pipeline.feature_levels import EmitsLevel, RelatesLevel
from mosaic.core.pipeline.types import (
    COLUMNS as C,
    DependencyLookup,
    Inputs,
    InputStream,
    Result,
)
from mosaic.core.spaces import TRACK_SPACES, TrackSpace

from .helpers import ensure_columns, entry_identity
from .registry import register_feature

_HALF_WIDTH_DESCRIPTION = (
    "How far the map reaches from the focal individual in each of the four "
    "directions, in the unit of the offsets: body lengths after scale-to-bl, "
    "pixels over pixel tracks. A neighbor outside the map is not counted, and "
    "its focal observation still is."
)

_BINS_DESCRIPTION = (
    "The number of bins along each side of the square map. A bin is "
    "2 * half_width / bins wide."
)

_X_COL_DESCRIPTION = (
    "The column of the neighbor's offset along the focal's heading, positive "
    "ahead. The default is what neighbor-delta-response writes. pair-position "
    "writes AB_dx_egoA."
)

_Y_COL_DESCRIPTION = (
    "The column of the neighbor's offset across the focal's heading. The "
    "default is what neighbor-delta-response writes. pair-position writes "
    "AB_dy_egoA. Positive is the focal's left where y points up, and its right "
    "where y points down, as in image coordinates."
)


@final
@register_feature
class NeighborMap:
    """Density of neighbor positions around a focal individual, one row per bin.

    Reads pair rows with each neighbor's offset in the focal's frame, from
    ``neighbor-delta-response`` or ``pair-position``, and pools every focal
    individual of the entry.

    Output columns (``bins * bins`` rows per entry):
      - group, sequence: the entry
      - bin_x, bin_y: the bin along and across the heading, from 0
      - x_center, y_center: the offset at the center of the bin
      - count: the neighbors in the bin
      - observations: the focal observations of the entry, the same on every row
      - density: count / observations / the area of a bin, the neighbors per
        focal and per squared unit of the offsets

    Field documentation is on
    :class:`~mosaic.behavior.feature_library.neighbor_map.NeighborMap.Params`.

    Notes:
        A focal observation is one focal individual in one frame with at least
        one neighbor whose offset is finite. A neighbor on the outer edge of the
        map counts in the last bin.

        An entry without a finite offset has no rows.
    """

    category = "summary"
    keywords: ClassVar[tuple[str, ...]] = ("spatial distribution", "egocentric map")
    name = "neighbor-map"
    version = "0.1"
    parallelizable = True
    scope_dependent = False
    # The rows it reads were paired within an arena by the feature that wrote them.
    relates: RelatesLevel = "arena-aware"
    # It counts one entry's rows, which a neighboring entry's rows would add to.
    accepts_overlap = False
    consumed_roots: tuple[str, ...] = ()
    emits: EmitsLevel = "unidentified"
    follows_ids: bool = False
    track_spaces: ClassVar[frozenset[TrackSpace]] = frozenset(TRACK_SPACES)
    requires: ClassVar[tuple[Requirement, ...]] = (
        Column(C.frame_col),
        Column("id1"),
        ParamColumn("x_col"),
        ParamColumn("y_col"),
    )
    provides: ClassVar[Provides] = Provides(
        adds=(
            Column(C.group_col),
            Column(C.seq_col),
            Column("bin_x"),
            Column("bin_y"),
            Column("x_center"),
            Column("y_center"),
            Column("count"),
            Column("observations"),
            Column("density"),
        ),
    )

    class Inputs(Inputs[Result]):
        pass

    class Params(Params):
        half_width: Annotated[
            float, Declared(_HALF_WIDTH_DESCRIPTION, descriptive_name="Map half-width")
        ] = Field(gt=0, allow_inf_nan=False)
        bins: Annotated[
            int, Declared(_BINS_DESCRIPTION, descriptive_name="Bins per side")
        ] = Field(default=80, ge=1)
        x_col: Annotated[
            str, Declared(_X_COL_DESCRIPTION, descriptive_name="Offset ahead column")
        ] = "neighbor_x"
        y_col: Annotated[
            str, Declared(_Y_COL_DESCRIPTION, descriptive_name="Offset sideways column")
        ] = "neighbor_y"

    def __init__(
        self,
        inputs: NeighborMap.Inputs,
        params: dict[str, object] | None = None,
    ):
        self.inputs = inputs
        self.params = self.Params.from_overrides(params)

    # --- State protocol (stateless) ---

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        return True

    def fit(self, inputs: InputStream) -> None:
        pass

    def save_state(self, run_root: Path) -> None:
        pass

    # --- Apply ---

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame()
        params = self.params
        ensure_columns(df, [C.frame_col, "id1", params.x_col, params.y_col])
        along = df[params.x_col].to_numpy(dtype=np.float64)
        across = df[params.y_col].to_numpy(dtype=np.float64)
        finite = np.isfinite(along) & np.isfinite(across)
        if not finite.any():
            return pd.DataFrame()
        observations = len(df.loc[finite, ["id1", C.frame_col]].drop_duplicates())

        reach = (-params.half_width, params.half_width)
        counted: npt.NDArray[np.float64] = np.histogram2d(
            along[finite], across[finite], bins=params.bins, range=[reach, reach]
        )[0]
        count = counted.astype(np.int64).ravel()
        edges = np.linspace(*reach, params.bins + 1)
        centers = (edges[:-1] + edges[1:]) / 2
        bin_x, bin_y = np.indices((params.bins, params.bins)).reshape(2, -1)
        area = (2 * params.half_width / params.bins) ** 2
        group, sequence = entry_identity(df)
        return pd.DataFrame(
            {
                C.group_col: group,
                C.seq_col: sequence,
                "bin_x": bin_x,
                "bin_y": bin_y,
                "x_center": centers[bin_x],
                "y_center": centers[bin_y],
                "count": count,
                "observations": observations,
                "density": count / observations / area,
            }
        )
