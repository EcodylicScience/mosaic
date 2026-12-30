"""
CollectiveMotionMetrics -- group-level collective-motion order parameters.

Reduces multi-individual tracks to one row per frame carrying the two order
parameters of Tunstrom et al. 2013 -- polarization ``O_p`` and rotation ``O_r``
-- the collective state they define, and the group's centroid kinematics, shape,
area and density. With ``subgroup_col`` set it emits one row per frame per
subgroup instead, so a fissioned shoal is described subgroup by subgroup.

The per-individual counterpart is ``local-order-metrics``, which restricts the
same order parameters to a neighborhood around each focal individual.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Annotated, ClassVar, Self, final, override

import numpy as np
import pandas as pd
from pydantic import Field, model_validator

from mosaic.core.entry import Entry
from mosaic.core.individuals import refuse_pooled_cameras
from mosaic.core.pipeline.feature_levels import RelatesLevel
from mosaic.core.pipeline.column_contract import (
    Column,
    Conditional,
    ParamColumn,
    ParamIs,
    Provides,
    Requirement,
    When,
    kept,
)
from mosaic.core.pipeline.types import COLUMNS as C
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.types import (
    DependencyLookup,
    Inputs,
    InputStream,
    Result,
    TrackInput,
    resolve_order_col,
)
from mosaic.core.params import Declared, Params

from .collective_math import (
    AreaMethod,
    HeadingSource,
    alpha_shape_area,
    backward_dt,
    classify_state,
    cross2,
    hull_area,
    hull_perimeter,
    polarization,
    principal_axes,
    resolve_heading_source,
    scrub_positions,
    step_masks,
    unit_headings,
    unit_radial,
    warn_if_angle_missing,
)
from .helpers import apply_exclude_cols, ensure_columns, without_tracklets
from .registry import register_feature

_HEADING_SOURCE_DESCRIPTION = (
    "Where each unit heading comes from. auto uses the ANGLE column when "
    "it has at least one finite value, falling back to the direction of "
    "travel otherwise -- what simulation output with no body orientation "
    "needs. When auto uses ANGLE, a row without a finite ANGLE has no "
    "heading, and auto logs a warning when such rows are more than 5% of "
    "those with a position. "
    "orientation raises when no usable ANGLE column is present. "
    "velocity always uses the direction of travel."
)

_SUBGROUP_COL_DESCRIPTION = (
    "The column partitioning each frame into subgroups, typically event "
    "from ffgroups. Prefer it over group_membership, whose per-frame "
    "connected-component label assigns no identity across frames. Using "
    "group_membership instead differences two possibly disjoint sets of "
    "animals in centroid_speed and group_angvel. Unset, metrics are "
    "computed over the whole group."
)

_AREA_METHOD_DESCRIPTION = "How area and density are computed. none skips both."

_ALPHA_DESCRIPTION = (
    "The circumradius cutoff for the alpha shape, in the input's position "
    "units. Required when area_method is alpha_shape."
)

_MIN_INDIVIDUALS_DESCRIPTION = (
    "Below this count of individuals, the relational metrics are NaN and "
    "state is Undefined. The default of 3 rather than 2 accounts for N=2, "
    "where the two radial vectors are antiparallel by construction. "
    "Rotation contains no information there, yet still feeds the "
    "classifier."
)

_MAX_FRAME_GAP_DESCRIPTION = (
    "Steps wider than this yield NaN velocity instead of averaging across "
    "a gap the shoal reorganized over. A velocity divides by the seconds "
    "the step lasts, read from the time column, whatever the gap. Unset, "
    "every step is accepted."
)

_MIN_GROUP_SPEED_DESCRIPTION = (
    "centroid_heading is NaN at or below this speed. A mill's centroid "
    "is stationary by definition, and arctan2(0, 0) returns 0 (due east) "
    "with no error, which the threshold guards against."
)

_SPEED_COL_DESCRIPTION = (
    "The per-individual speed column averaged into mean_speed. Worth "
    "setting under subgroup_col, where frame-aggregate cannot express a "
    "per-subgroup mean. Unset, mean_speed is not emitted."
)

_FILTER_EXPR_DESCRIPTION = (
    "A DataFrame.query expression applied first, before every other "
    "computation. The way to drop event == -1, the pooled non-event "
    "pseudo-group from ffgroups: that sentinel is an integer, which "
    "exclude_cols cannot express."
)

_EXCLUDE_COLS_DESCRIPTION = (
    "Boolean columns whose truthy rows are dropped after filter_expr and "
    "before every other computation. One bad position moves the "
    "centroid, and with it every radial vector, the covariance and the "
    "hull. A name absent from the input is skipped rather than raising."
)

_HULL_PERIMETER_DESCRIPTION = (
    "Write hull_perimeter, the perimeter of the convex hull of each group's "
    "finite positions, whatever area_method says. The points keep the order "
    "of their ids, which Qhull's last bit depends on, and repeated positions "
    "stay. NaN below three distinct positions. It does not follow "
    "min_individuals: it is written whenever three distinct positions exist."
)

_CAMERA_REMEDY = (
    "Select one camera with filter_expr, for example \"camera == 'A'\". "
    'subgroup_col="camera" separates cameras only when no id appears in two of them'
)

# Every column this feature emits, for the subgroup_col collision check. A
# subgroup column sharing a name with an output would give the assembled frame
# two identically-labeled columns.
EMITTED_COLUMNS: frozenset[str] = frozenset(
    {
        "n_ids",
        "n_ids_heading",
        "n_at_centroid",
        "n_centroid_common",
        "polarization",
        "mean_heading",
        "rotation",
        "rotation_signed",
        "group_angvel",
        "state",
        "centroid_x",
        "centroid_y",
        "centroid_speed",
        "centroid_heading",
        "sd_major",
        "sd_minor",
        "elongation",
        "principal_axis_angle",
        "area",
        "density",
        "alpha_n_triangles",
        "hull_perimeter",
        "mean_speed",
        "heading_source",
    }
)

# The emitted columns that a params value decides.
_CONDITIONAL_COLUMNS: frozenset[str] = frozenset(
    {"alpha_n_triangles", "hull_perimeter", "mean_speed"}
)


@final
@register_feature
class CollectiveMotionMetrics:
    """
    Per-frame group-level collective-motion metrics (Tunstrom et al. 2013).

    Reference: Tunstrom K, Katz Y, Ioannou CC, Huepe C, Lutz MJ, Couzin ID (2013)
    "Collective States, Multistability and Transitional Behavior in Schooling
    Fish", PLoS Comput Biol 9(2): e1002915.

    Output columns (one row per frame, or per frame and subgroup):

    Keys and counts
      - ``frame`` (or ``time``), ``time``, and the subgroup column when set
      - ``n_ids``: individuals with a jointly finite position
      - ``n_ids_heading``: individuals with a usable unit heading -- the divisor
        of ``polarization``, and the number to check before trusting it
      - ``n_at_centroid``: individuals sitting exactly at the centroid, where the
        radial direction is undefined
      - ``n_centroid_common``: individuals present in both this frame and the
        previous one -- the divisor of the centroid velocity. Both counts are
        float64 on every entry, and NaN where the note on tracks without
        tracklets says so

    Order parameters and state
      - ``polarization``: ``O_p = (1/N)|sum u_i|``, in [0, 1]
      - ``mean_heading``: direction of that mean vector, radians. Meaningless
        when ``polarization`` is near zero, where the direction is undefined
      - ``rotation``: ``O_r = (1/N)|sum u_i x r_i|``, in [0, 1] -- the paper's
        quantity, on which its state thresholds are stated
      - ``rotation_signed``: the same mean without the absolute value, so
        chirality survives. Positive is counter-clockwise **in the stored
        coordinate frame**; with image coordinates (+Y down, which every
        pixel-space converter produces) that reads as clockwise in the video.
        Averaging the signed column over time cancels clockwise against
        counter-clockwise milling towards zero -- average ``rotation`` instead
      - ``group_angvel``: mean angular velocity of individuals about the
        centroid, rad/s. Unlike ``rotation`` this carries magnitude, not just
        direction
      - ``state``: ``Polarized`` | ``Milling`` | ``Swarm`` | ``Transitional`` |
        ``Undefined``

    Centroid, shape and density
      - ``centroid_x`` / ``centroid_y``, ``centroid_speed``, ``centroid_heading``
      - ``sd_major`` / ``sd_minor``: standard deviations along the principal axes
      - ``elongation``: their ratio, >= 1; ``inf`` for collinear individuals
      - ``principal_axis_angle``: major-axis orientation in (-pi/2, pi/2]
      - ``area``, ``density`` = ``n_ids / area``, and ``alpha_n_triangles`` under
        ``area_method="alpha_shape"``
      - ``hull_perimeter`` when ``hull_perimeter`` is set: the perimeter of the
        convex hull of the finite positions in id order, under every
        ``area_method``, NaN below three distinct positions
      - ``mean_speed`` when ``speed_col`` is set

    Provenance
      - ``heading_source``: ``"orientation"`` or ``"velocity"``, the runtime
        resolution of the ``heading_source`` param
      - ``sequence``, ``group``

    Field documentation is on
    :class:`~mosaic.behavior.feature_library.collective_motion_metrics.CollectiveMotionMetrics.Params`.

    Notes:
        **Smoothing is deliberately not a parameter.** The paper smooths the
        order-parameter *series* with a 30-frame (1 s) moving average before
        classifying states, and its 0.35 / 0.65 thresholds were calibrated on
        that smoothed signal. Applied per frame they classify many more frames
        as ``Transitional``, because per-frame ``O_p`` and ``O_r`` have variance
        of order 1/N. To reproduce the paper, roll this feature's output and
        re-apply ``classify_state``::

            out["polarization"] = out["polarization"].rolling(30, center=True).mean()
            out["rotation"] = out["rotation"].rolling(30, center=True).mean()
            out["state"] = classify_state(
                out["rotation"].to_numpy(), out["polarization"].to_numpy()
            )

        Note that ``trajectory-smooth`` and ``movement-smooth`` smooth the
        *tracks*, which is a different operation with a different effect.

        **Wiring.** To compute per subgroup, pass the ``Result`` object returned
        by ``run_feature`` rather than a hand-written one, and list ``"tracks"``
        first::

            ff = ds.run_feature(FFGroups(params={"distance_cutoff": 120.0}))
            ds.run_feature(CollectiveMotionMetrics(
                Inputs(("tracks", ff)),
                {"subgroup_col": "event", "filter_expr": "event >= 0"},
            ))

        A hand-written reference must carry the *storage* name, not the slug --
        ``Result(feature="ffgroups__from__tracks")``. A slug names a directory
        that does not exist, and the run refuses it with ``UnrunFeatureInput``
        before it writes anything. Listing ``"tracks"`` first keeps
        ``group`` and ``sequence`` unsuffixed, since the merge suffixes the later
        input's duplicate columns.

        ``centroid_heading`` is named to match ``FFGroupsMetrics``'s
        ``centroid_heading_col`` default, so the two features compose. ``state``
        is the per-frame collective state, in the column name the overlay reads
        as a label with no further wiring.

        **Every row reduced together must share one coordinate frame.** No
        track converter emits a ``camera`` column, so a track table describes
        one view. A table whose ``camera`` column holds more than one value
        (after ``filter_expr`` and ``exclude_cols``) is refused unless
        ``subgroup_col="camera"``, because pooling two views into one centroid
        would be silent. Velocity headings and ``centroid_speed`` difference one
        id's rows, and ids from two tracking runs are numbered independently, so
        under ``subgroup_col="camera"`` the run is also refused when one id
        appears in two cameras. Where ids differ across cameras,
        ``subgroup_col="camera"`` gives each camera its own centroid, order
        parameters, hull and state, as each ffgroup gets its own. Where they
        collide, select one camera per run with
        ``filter_expr="camera == 'A'"``. The camera is then in the run's params
        and in none of its rows. One run cannot partition by camera and by
        ``event`` together.

        **``overlap_frames`` is supported, and worth using on a continuous
        group.** ``centroid_speed`` and ``group_angvel`` are backward differences,
        so without context they are NaN on the first frame of every sequence --
        the artifact overlap exists to remove. Only the sequences of a continuous
        group read context. They must be numbered on one frame axis, or the run
        is refused. Any other sequence reads only its own frames and keeps NaN
        on its first frame.

        **Tracks without tracklets.** Where the tracks index says an entry's ids
        restart each frame (``carries_tracklets`` false, handed over by
        ``set_tracklets``), an id matched across two frames is not one animal.
        On that entry's frames the centroid's motion is the all-id centroid's:
        ``centroid_speed`` and ``centroid_heading`` come from the backward
        difference of successive frames' centroids over every id, divided by the
        same ``dt`` and within the same ``max_frame_gap``, so they move whenever
        the count of detections changes. ``group_angvel`` and
        ``n_centroid_common`` are NaN. Under velocity headings ``mean_heading``,
        ``polarization``, ``rotation``, ``rotation_signed`` and ``n_ids_heading``
        are NaN and ``state`` is ``Undefined``, because a velocity heading is a
        per-id difference. Under orientation headings they are unchanged. An
        entry whose tracks carry tracklets, or whose answer is unknown, takes the
        motion of each id between frames. Under ``overlap_frames`` the first frame
        of such an entry after one without tracklets matches no id:
        ``n_centroid_common`` is 0 there, and ``centroid_speed``,
        ``centroid_heading`` and ``group_angvel`` are NaN. Under velocity headings
        ``n_ids_heading`` is 0 as well, the order parameters are NaN and ``state``
        is ``Undefined``. A row whose id was last seen in the entry without
        tracklets is treated the same way in a later frame, and the frame's
        measures use the ids that remain.
    """

    category = "summary"
    keywords: ClassVar[tuple[str, ...]] = (
        "polarization",
        "order parameter",
        "milling",
        "group area",
        "convex hull",
        "alpha shape",
    )
    name = "collective-motion-metrics"
    version = "0.4"
    parallelizable = True
    scope_dependent = False
    relates: RelatesLevel = "arena-blind"
    accepts_overlap = True
    consumed_roots: tuple[str, ...] = ()
    emits: EmitsLevel = "unidentified"
    follows_ids: bool = False
    # ``auto`` reads ``ANGLE`` when present.
    requires: ClassVar[tuple[Requirement, ...]] = (
        Column(C.id_col),
        Column(C.x_col),
        Column(C.y_col),
        Column(C.time_col),
        ParamColumn("subgroup_col"),
        ParamColumn("speed_col"),
        When(
            Column(C.orientation_col),
            (ParamIs("heading_source", equals="orientation"),),
        ),
    )
    # ``alpha_n_triangles`` is written when ``area_method`` is ``alpha_shape``. A
    # declared condition tests whether a params field is set and cannot test its
    # value. The column is therefore possible under every ``area_method``.
    provides: ClassVar[Provides] = Provides(
        adds=tuple(
            Column(name) for name in sorted(EMITTED_COLUMNS - _CONDITIONAL_COLUMNS)
        ),
        conditional=(
            Conditional(ParamColumn("subgroup_col"), when_param="subgroup_col"),
            Conditional(Column("mean_speed"), when_param="speed_col"),
            Conditional(Column("hull_perimeter"), when_param="hull_perimeter"),
            Conditional(Column("alpha_n_triangles")),
            *kept(C.frame_col, C.time_col, C.seq_col, C.group_col),
        ),
    )

    class Inputs(Inputs[TrackInput | Result]):
        pass

    class Params(Params):
        """Collective-motion-metrics parameters."""

        focus_parameters: ClassVar[tuple[str, ...]] = (
            "heading_source",
            "min_individuals",
            "subgroup_col",
        )

        heading_source: Annotated[
            HeadingSource,
            Declared(_HEADING_SOURCE_DESCRIPTION, descriptive_name="Source of heading"),
        ] = "auto"
        subgroup_col: Annotated[
            str | None,
            Declared(_SUBGROUP_COL_DESCRIPTION, descriptive_name="Subgroup column"),
        ] = None
        area_method: Annotated[
            AreaMethod,
            Declared(
                _AREA_METHOD_DESCRIPTION, descriptive_name="Area calculation method"
            ),
        ] = "convex_hull"
        alpha: Annotated[
            float | None,
            Declared(_ALPHA_DESCRIPTION, descriptive_name="Alpha shape radius"),
        ] = Field(default=None, gt=0)
        min_individuals: Annotated[
            int,
            Declared(
                _MIN_INDIVIDUALS_DESCRIPTION,
                descriptive_name="Minimum number of individuals",
            ),
        ] = Field(default=3, ge=1)
        max_frame_gap: Annotated[
            int | None,
            Declared(
                _MAX_FRAME_GAP_DESCRIPTION,
                unit="frames",
                descriptive_name="Maximum gap for velocity",
            ),
        ] = Field(default=None, ge=1)
        min_group_speed: Annotated[
            float,
            Declared(
                _MIN_GROUP_SPEED_DESCRIPTION,
                descriptive_name="Minimum speed for group heading",
            ),
        ] = Field(default=0.0, ge=0)
        speed_col: Annotated[
            str | None,
            Declared(_SPEED_COL_DESCRIPTION, descriptive_name="Speed column"),
        ] = None
        filter_expr: Annotated[
            str | None,
            Declared(
                _FILTER_EXPR_DESCRIPTION, descriptive_name="Row filter expression"
            ),
        ] = None
        exclude_cols: Annotated[
            list[str],
            Declared(
                _EXCLUDE_COLS_DESCRIPTION,
                descriptive_name="Columns flagging excluded rows",
            ),
        ] = Field(default_factory=list)
        hull_perimeter: Annotated[
            bool,
            Declared(
                _HULL_PERIMETER_DESCRIPTION,
                descriptive_name="Write convex hull perimeter",
            ),
        ] = False

        @model_validator(mode="after")
        def _check(self) -> Self:
            """Reject at construction, where a raise is visible.

            ``run_feature`` catches every exception out of ``apply``, prints one
            line and carries on, so a raise there is a silently dropped entry and
            an exit code of zero.
            """
            if self.area_method == "alpha_shape" and self.alpha is None:
                msg = (
                    "area_method='alpha_shape' requires 'alpha', a circumradius "
                    "cutoff in position units. There is no scale-free default: a "
                    "value derived per sequence would make areas incomparable "
                    "between frames and between subgroups of one frame."
                )
                raise ValueError(msg)
            if self.subgroup_col is not None:
                reserved = C.meta_set() | EMITTED_COLUMNS
                if self.subgroup_col in reserved:
                    msg = (
                        f"subgroup_col={self.subgroup_col!r} collides with a "
                        f"metadata or emitted column. Use 'event' from ffgroups."
                    )
                    raise ValueError(msg)
            return self

        @override
        def identity_dump(self) -> dict[str, object]:
            """The hashed params, less ``hull_perimeter`` while it is false.

            A run that leaves it unset writes the output of the version before
            the option existed, so it keeps its identifier.
            """
            return self.drop_at_default(super().identity_dump(), ("hull_perimeter",))

    def __init__(
        self,
        inputs: CollectiveMotionMetrics.Inputs = Inputs(("tracks",)),
        params: dict[str, object] | None = None,
    ):
        self.inputs = inputs
        self.params: CollectiveMotionMetrics.Params = self.Params.from_overrides(params)
        self._tracklets: dict[Entry, bool | None] = {}

    def set_tracklets(self, by_entry: Mapping[Entry, bool | None]) -> None:
        """Take each entry's ``carries_tracklets`` answer, read from the tracks index."""
        self._tracklets = dict(by_entry)

    # --- State protocol (stateless per-sequence feature) ---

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

    @staticmethod
    def _finite_points(work: pd.DataFrame, keys: list[str]) -> Iterator[np.ndarray]:
        """Each key's finite positions in row order, in sorted key order.

        ``work`` is sorted by id then order, so a key's rows are its ids in id
        order. A key without a finite position yields an empty array.
        """
        for _, g in work.groupby(keys, sort=True):
            pts = np.column_stack(
                (g["_x"].to_numpy(dtype=float), g["_y"].to_numpy(dtype=float))
            )
            yield pts[np.isfinite(pts).all(axis=1)]

    def _areas(
        self, work: pd.DataFrame, keys: list[str], n_rows: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Per-key spanned area and admitted-triangle count, in sorted key order."""
        p = self.params
        area = np.full(n_rows, np.nan, dtype=float)
        n_tri = np.zeros(n_rows, dtype=np.int64)
        if p.area_method == "none":
            return area, n_tri
        for pos, pts in enumerate(self._finite_points(work, keys)):
            if pts.shape[0] == 0:
                continue
            pts = np.unique(pts, axis=0)
            if p.area_method == "alpha_shape":
                # alpha is not None here: the Params validator enforces it.
                value, count = alpha_shape_area(pts, float(p.alpha or 0.0))
                area[pos] = value
                n_tri[pos] = count
            else:
                area[pos] = hull_area(pts)
        return area, n_tri

    def _hull_perimeters(
        self, work: pd.DataFrame, keys: list[str], n_rows: int
    ) -> np.ndarray:
        """Per-key hull perimeter of the finite points in id order, in key order."""
        perimeter = np.full(n_rows, np.nan, dtype=float)
        for pos, pts in enumerate(self._finite_points(work, keys)):
            perimeter[pos] = hull_perimeter(pts)
        return perimeter

    def _all_id_centroid_motion(
        self, agg: pd.DataFrame, order_col: str
    ) -> tuple[np.ndarray, np.ndarray]:
        """Speed and heading of each row's all-id centroid since the previous frame.

        The previous frame is the one before in order, of the same subgroup when
        ``subgroup_col`` is set, and ``dt`` follows :func:`backward_dt`.
        """
        p = self.params
        m = len(agg)
        if p.subgroup_col is None:
            codes = np.zeros(m, dtype=np.int64)
        else:
            codes = pd.factorize(agg[p.subgroup_col], sort=True)[0]
        order = agg[order_col].to_numpy(dtype=float)
        perm = np.lexsort((order, codes))
        sorted_order = order[perm]
        same, dstep = step_masks(codes[perm], sorted_order)
        dt = backward_dt(
            agg[C.time_col].to_numpy(dtype=float)[perm],
            same,
            dstep,
            p.max_frame_gap,
        )
        cx = agg["centroid_x"].to_numpy(dtype=float)[perm]
        cy = agg["centroid_y"].to_numpy(dtype=float)[perm]
        vx = np.full(m, np.nan, dtype=float)
        vy = np.full(m, np.nan, dtype=float)
        if m >= 2:
            vx[1:] = (cx[1:] - cx[:-1]) / dt[1:]
            vy[1:] = (cy[1:] - cy[:-1]) / dt[1:]
        speed_sorted = np.hypot(vx, vy)
        heading_sorted = np.where(
            speed_sorted > p.min_group_speed, np.arctan2(vy, vx), np.nan
        )
        speed = np.empty(m, dtype=float)
        heading = np.empty(m, dtype=float)
        speed[perm] = speed_sorted
        heading[perm] = heading_sorted
        return speed, heading

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame()

        p = self.params
        order_col = resolve_order_col(df)
        required = [C.id_col, C.x_col, C.y_col, C.time_col]
        if p.subgroup_col is not None:
            required.append(p.subgroup_col)
        if p.speed_col is not None:
            required.append(p.speed_col)
        ensure_columns(df, required)

        if p.filter_expr:
            df = df.query(p.filter_expr)
            if df.empty:
                return pd.DataFrame()
        df = apply_exclude_cols(df, p.exclude_cols)
        if df.empty:
            return pd.DataFrame()
        refuse_pooled_cameras(
            df,
            self.name,
            partitions=[] if p.subgroup_col is None else [p.subgroup_col],
            id_keyed=True,
            remedy=_CAMERA_REMEDY,
        )

        # Sorting by (id, order) is what makes the backward differences below
        # per-individual. The per-frame reductions are groupby-based and do not
        # depend on row order.
        df = df.sort_values([C.id_col, order_col], kind="stable").reset_index(drop=True)
        n = len(df)

        x, y, finite = scrub_positions(
            df[C.x_col].to_numpy(dtype=float), df[C.y_col].to_numpy(dtype=float)
        )
        order = df[order_col].to_numpy(dtype=float)
        same_id, dstep = step_masks(df[C.id_col].to_numpy(), order)
        # An id of a row without tracklets names no animal of the next row, so the
        # step from it is neither a heading nor a velocity.
        same_id[1:] &= ~without_tracklets(df, self._tracklets)[:-1]

        angle = (
            df[C.orientation_col].to_numpy(dtype=float)
            if C.orientation_col in df.columns
            else None
        )
        resolved = resolve_heading_source(p.heading_source, angle)
        warn_if_angle_missing(
            p.heading_source,
            resolved,
            angle,
            finite,
            who=f"[{self.name}]",
            measures="polarization and rotation",
        )
        ux, uy = unit_headings(resolved, angle, x, y, same_id)
        # An individual whose position is unknown is not a confirmed member of
        # the group, whatever its recorded angle. Masking here keeps
        # n_ids_heading <= n_ids, the invariant a reader audits the row with.
        ux = np.where(finite, ux, np.nan)
        uy = np.where(finite, uy, np.nan)

        keys = [order_col] if p.subgroup_col is None else [order_col, p.subgroup_col]

        work = pd.DataFrame(index=df.index)
        work[order_col] = df[order_col].to_numpy()
        if p.subgroup_col is not None:
            work[p.subgroup_col] = df[p.subgroup_col].to_numpy()
        work["_x"] = x
        work["_y"] = y
        work["_ux"] = ux
        work["_uy"] = uy
        work["_finite"] = finite
        if C.time_col in df.columns:
            work[C.time_col] = df[C.time_col].to_numpy()
        for meta_col in (C.seq_col, C.group_col):
            if meta_col in df.columns:
                work[meta_col] = df[meta_col].to_numpy()
        if p.speed_col is not None:
            work[p.speed_col] = df[p.speed_col].to_numpy()

        # Centroid broadcast back onto every row. groupby-mean skips NaN, which
        # after scrub_positions is exactly a finite-only mean.
        cx = (
            work.groupby(keys, sort=False)["_x"].transform("mean").to_numpy(dtype=float)
        )
        cy = (
            work.groupby(keys, sort=False)["_y"].transform("mean").to_numpy(dtype=float)
        )

        rx = x - cx
        ry = y - cy
        rhx, rhy, at_centre = unit_radial(rx, ry)
        work["_cross"] = cross2(rhx, rhy, ux, uy)
        work["_at_centroid"] = at_centre & finite
        work["_rxx"] = rx * rx
        work["_ryy"] = ry * ry
        work["_rxy"] = rx * ry

        # Per-individual velocity, over the id set common to both frames. Taking
        # the mean of these is the derivative of the common-set centroid;
        # differencing the all-ids centroid instead makes a track that merely
        # appears look like the whole group lurched.
        dt = backward_dt(
            df[C.time_col].to_numpy(dtype=float), same_id, dstep, p.max_frame_gap
        )
        prev_finite = np.zeros(n, dtype=bool)
        prev_finite[1:] = finite[:-1]
        ok_v = same_id & finite & prev_finite & np.isfinite(dt)
        if p.subgroup_col is not None:
            sub = df[p.subgroup_col].to_numpy()
            same_sub = np.zeros(n, dtype=bool)
            if n >= 2:
                same_sub[1:] = sub[1:] == sub[:-1]
            # An individual that changed subgroup between frames contributes two
            # positions measured against two different origins -- a large
            # spurious signal at exactly every fission and fusion.
            ok_v &= same_sub
        dxp = np.full(n, np.nan, dtype=float)
        dyp = np.full(n, np.nan, dtype=float)
        if n >= 2:
            dxp[1:] = x[1:] - x[:-1]
            dyp[1:] = y[1:] - y[:-1]
        work["_vx"] = np.where(ok_v, dxp / dt, np.nan)
        work["_vy"] = np.where(ok_v, dyp / dt, np.nan)

        cvx = work.groupby(keys, sort=False)["_vx"].transform("mean").to_numpy(float)
        cvy = work.groupby(keys, sort=False)["_vy"].transform("mean").to_numpy(float)
        r2 = rx * rx + ry * ry
        r2 = np.where(r2 > 0, r2, np.nan)
        work["_angvel"] = (
            cross2(
                rx,
                ry,
                work["_vx"].to_numpy(float) - cvx,
                work["_vy"].to_numpy(float) - cvy,
            )
            / r2
        )

        named: dict[str, pd.NamedAgg] = {
            "centroid_x": pd.NamedAgg(column="_x", aggfunc="mean"),
            "centroid_y": pd.NamedAgg(column="_y", aggfunc="mean"),
            "_sum_ux": pd.NamedAgg(column="_ux", aggfunc="sum"),
            "_sum_uy": pd.NamedAgg(column="_uy", aggfunc="sum"),
            "n_ids_heading": pd.NamedAgg(column="_ux", aggfunc="count"),
            "_sum_cross": pd.NamedAgg(column="_cross", aggfunc="sum"),
            "_n_cross": pd.NamedAgg(column="_cross", aggfunc="count"),
            "_cvx": pd.NamedAgg(column="_vx", aggfunc="mean"),
            "_cvy": pd.NamedAgg(column="_vy", aggfunc="mean"),
            "n_centroid_common": pd.NamedAgg(column="_vx", aggfunc="count"),
            "_sxx": pd.NamedAgg(column="_rxx", aggfunc="mean"),
            "_syy": pd.NamedAgg(column="_ryy", aggfunc="mean"),
            "_sxy": pd.NamedAgg(column="_rxy", aggfunc="mean"),
            "n_ids": pd.NamedAgg(column="_finite", aggfunc="sum"),
            "n_at_centroid": pd.NamedAgg(column="_at_centroid", aggfunc="sum"),
            "group_angvel": pd.NamedAgg(column="_angvel", aggfunc="mean"),
        }
        if C.time_col in work.columns and C.time_col not in keys:
            named[C.time_col] = pd.NamedAgg(column=C.time_col, aggfunc="first")
        # Identity travels with the frame, not from row 0 of the whole input.
        # With overlap the input spans the neighbouring sequences and row 0 is
        # the previous one's; a frame belongs to exactly one sequence, so taking
        # it per group is exact whether or not overlap is in play.
        for meta_col in (C.seq_col, C.group_col):
            if meta_col in work.columns:
                named[meta_col] = pd.NamedAgg(column=meta_col, aggfunc="first")
        if p.speed_col is not None:
            named["mean_speed"] = pd.NamedAgg(column=p.speed_col, aggfunc="mean")

        agg = work.groupby(keys, sort=True).agg(**named).reset_index()
        m = len(agg)

        n_heading = agg["n_ids_heading"].to_numpy(dtype=float)
        sum_ux = agg["_sum_ux"].to_numpy(dtype=float)
        sum_uy = agg["_sum_uy"].to_numpy(dtype=float)
        pol = polarization(sum_ux, sum_uy, n_heading)
        mean_heading = np.where(n_heading > 0, np.arctan2(sum_uy, sum_ux), np.nan)

        # The rotation numerator drops individuals sitting on the centroid (their
        # radial direction is undefined) while the divisor keeps them, so O_r
        # shares O_p's divisor and stays in [0, 1]. The resulting bias is towards
        # zero, i.e. away from Milling; n_at_centroid makes it auditable.
        #
        # When *nobody* contributed a radial term the parameter is unmeasured,
        # not zero -- and a pandas sum over an all-NaN group is 0.0, not NaN, so
        # this has to be said explicitly. A lone individual sits on its own
        # centroid, and without the guard it would report (O_p, O_r) = (1, 0):
        # perfectly polarized, with maximum confidence, from one animal.
        #
        # np.where evaluates both branches, so the divisor is masked rather than
        # the result -- otherwise an empty frame raises a divide warning that a
        # caller running under -W error sees as a crash.
        n_cross = agg["_n_cross"].to_numpy(dtype=float)
        rotation_divisor = np.where((n_heading > 0) & (n_cross > 0), n_heading, np.nan)
        rotation_signed = agg["_sum_cross"].to_numpy(dtype=float) / rotation_divisor
        rotation = np.abs(rotation_signed)

        cvx_agg = agg["_cvx"].to_numpy(dtype=float)
        cvy_agg = agg["_cvy"].to_numpy(dtype=float)
        centroid_speed = np.hypot(cvx_agg, cvy_agg)
        centroid_heading = np.where(
            centroid_speed > p.min_group_speed, np.arctan2(cvy_agg, cvx_agg), np.nan
        )

        sd_major, sd_minor, elongation, axis_angle = principal_axes(
            agg["_sxx"].to_numpy(dtype=float),
            agg["_syy"].to_numpy(dtype=float),
            agg["_sxy"].to_numpy(dtype=float),
        )
        area, n_tri = self._areas(work, keys, m)
        n_ids = agg["n_ids"].to_numpy(dtype=float)
        area_divisor = np.where(np.isfinite(area) & (area > 0), area, np.nan)
        density = n_ids / area_divisor

        group_angvel = agg["group_angvel"].to_numpy(dtype=float)

        # Tracks without tracklets: a matched id is not one animal, so nothing
        # that differences an id across frames is a measurement.
        untracked = without_tracklets(agg, self._tracklets)
        if untracked.any():
            speed, heading = self._all_id_centroid_motion(agg, order_col)
            centroid_speed = np.where(untracked, speed, centroid_speed)
            centroid_heading = np.where(untracked, heading, centroid_heading)
            group_angvel = np.where(untracked, np.nan, group_angvel)
            if resolved == "velocity":
                pol = np.where(untracked, np.nan, pol)
                mean_heading = np.where(untracked, np.nan, mean_heading)
                rotation = np.where(untracked, np.nan, rotation)
                rotation_signed = np.where(untracked, np.nan, rotation_signed)

        # Below min_individuals the relational metrics are not measurements. The
        # centroid and the counts are never nulled: the centroid is exactly what
        # it claims even for one individual, and the counts are the evidence.
        weak = n_ids < p.min_individuals
        weak_h = n_heading < p.min_individuals
        pol = np.where(weak_h, np.nan, pol)
        mean_heading = np.where(weak_h, np.nan, mean_heading)
        # O_r depends on positions through r_hat as much as on headings, so it
        # needs both counts.
        rot_weak = weak | weak_h
        rotation = np.where(rot_weak, np.nan, rotation)
        rotation_signed = np.where(rot_weak, np.nan, rotation_signed)
        group_angvel = np.where(weak, np.nan, group_angvel)
        sd_major = np.where(weak, np.nan, sd_major)
        sd_minor = np.where(weak, np.nan, sd_minor)
        elongation = np.where(weak, np.nan, elongation)
        axis_angle = np.where(weak, np.nan, axis_angle)
        area = np.where(weak, np.nan, area)
        density = np.where(weak, np.nan, density)

        out = pd.DataFrame({order_col: agg[order_col].to_numpy()})
        if C.time_col in agg.columns:
            out[C.time_col] = agg[C.time_col].to_numpy()
        if p.subgroup_col is not None:
            out[p.subgroup_col] = agg[p.subgroup_col].to_numpy()
        out["n_ids"] = agg["n_ids"].to_numpy()
        # Both counts are float64 on every entry, whatever the tracklets map holds:
        # the run id covers every scope, so a dtype that followed the entries a
        # worker was handed would differ between the entries of one run.
        n_heading_out = agg["n_ids_heading"].to_numpy().astype(float)
        n_common = np.where(
            untracked, np.nan, agg["n_centroid_common"].to_numpy().astype(float)
        )
        if resolved == "velocity":
            n_heading_out = np.where(untracked, np.nan, n_heading_out)
        out["n_ids_heading"] = n_heading_out
        out["n_at_centroid"] = agg["n_at_centroid"].to_numpy()
        out["n_centroid_common"] = n_common
        out["polarization"] = pol
        out["mean_heading"] = mean_heading
        out["rotation"] = rotation
        out["rotation_signed"] = rotation_signed
        out["group_angvel"] = group_angvel
        out["state"] = classify_state(rotation, pol)
        out["centroid_x"] = agg["centroid_x"].to_numpy()
        out["centroid_y"] = agg["centroid_y"].to_numpy()
        out["centroid_speed"] = centroid_speed
        out["centroid_heading"] = centroid_heading
        out["sd_major"] = sd_major
        out["sd_minor"] = sd_minor
        out["elongation"] = elongation
        out["principal_axis_angle"] = axis_angle
        out["area"] = area
        out["density"] = density
        if p.area_method == "alpha_shape":
            out["alpha_n_triangles"] = np.where(weak, 0, n_tri)
        if p.hull_perimeter:
            out["hull_perimeter"] = self._hull_perimeters(work, keys, m)
        if p.speed_col is not None:
            out["mean_speed"] = agg["mean_speed"].to_numpy()
        out["heading_source"] = resolved
        for meta_col in (C.seq_col, C.group_col):
            if meta_col in agg.columns:
                out[meta_col] = agg[meta_col].to_numpy()

        return out.reset_index(drop=True)
