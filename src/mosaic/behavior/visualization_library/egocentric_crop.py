"""Egocentric video crop generation.

This module provides the EgocentricCrop feature class for generating
animal-centered video crops, optionally rotated to align heading with +x axis.

Supports optional body masking (elliptical mask to isolate focal individual),
CLAHE contrast enhancement, grayscale conversion, center offset along heading,
and keypoint coordinate transformation into crop space.
"""

from __future__ import annotations

from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, ClassVar

import cv2
import numpy as np
import pandas as pd
from pydantic import Field

from mosaic.core.pipeline.feature_levels import RelatesLevel
from mosaic.core.media.preprocess.appearance import apply_clahe, make_clahe, to_gray
from mosaic.core.pipeline._utils import FeatureMeta, ResolvedScope
from mosaic.core.pipeline.column_contract import (
    Column,
    Conditional,
    Provides,
    Requirement,
    Template,
)
from mosaic.core.pose_columns import (
    configured_pose_pairs,
    frame_keypoint_centroid,
)
from mosaic.core.pipeline.types import (
    COLUMNS,
    Inputs,
    POSE_CONFIG_DESCRIPTION,
    PoseConfig,
    Result,
    TrackInput,
)
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.track_space import require_pixel_positions
from mosaic.core.params import Declared, Params
from mosaic.core.pipeline.types.feature import DependencyLookup

from ..feature_library.helpers import entry_identity
from ..feature_library.registry import register_feature
from ._crop_descriptions import (
    ANGLE_COL_DESCRIPTION,
    BACKGROUND_COLOR_DESCRIPTION,
    BODY_MASK_DESCRIPTION,
    BODY_MASK_LENGTH_PX_DESCRIPTION,
    BODY_MASK_WIDTH_PX_DESCRIPTION,
    CENTER_MODE_DESCRIPTION,
    CENTER_OFFSET_PX_DESCRIPTION,
    CLAHE_CLIP_LIMIT_DESCRIPTION,
    CLAHE_TILE_GRID_SIZE_DESCRIPTION,
    CROP_SIZE_DESCRIPTION,
    GRAYSCALE_DESCRIPTION,
    HEADING_POINTS_DESCRIPTION,
    INTERPOLATION_FLAG_DESCRIPTION,
    MARGIN_FACTOR_DESCRIPTION,
    OUTPUT_FPS_DESCRIPTION,
    ROTATE_TO_HEADING_DESCRIPTION,
    USE_CLAHE_DESCRIPTION,
)
from .helpers import (
    CROP_CENTER_REQUIRES,
    compute_heading_angle,
    crop_output_base,
    create_video_writer,
    infer_angle_degrees,
    named_files_exist,
    safe_crop_with_padding,
)

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset, ResolvedMedia

_TARGET_ID_DESCRIPTION = (
    "ID of the individual to center the crop on. Unset, the feature "
    "processes every individual found in the tracks and writes a separate "
    "output for each."
)

_TRANSFORM_KEYPOINTS_DESCRIPTION = (
    "Transform pose keypoints into crop coordinates and include them in "
    "the output as poseX<i>_crop and poseY<i>_crop."
)

_OUTPUT_MODE_DESCRIPTION = (
    "Output format. Known values are video, frames and both. video writes "
    "a single video file per individual, frames writes individual frame "
    "images, and both writes both."
)

_OUTPUT_ROOT_DESCRIPTION = (
    "Directory the crops are written to, under a <group>__<sequence> "
    "subdirectory. Unset, the crops go to the run root, or to "
    "media/egocentric_crops/ when the feature runs outside run_feature."
)

_FRAME_FORMAT_DESCRIPTION = (
    "Image file format for frame outputs. Known values are png and jpg."
)


@register_feature
class EgocentricCrop:
    """
    Generate egocentric (animal-centered) video crops.

    Centers the view on a target individual (or all individuals if target_id=None),
    optionally rotating to align the animal's heading with the +x axis.
    Can output as video file or individual frame images.

    Field documentation is on
    :class:`~mosaic.behavior.visualization_library.egocentric_crop.EgocentricCrop.Params`.

    Examples
    --------
    Process a single individual:
    >>> from mosaic.core.scope import Scope
    >>> crop = EgocentricCrop(params={"target_id": 0, "crop_size": (256, 256)})
    >>> dataset.run_feature(crop, scope=Scope(sequences=["hex_3"]))

    Bee-style crop with body masking and CLAHE:
    >>> crop = EgocentricCrop(params={
    ...     "crop_size": (192, 192),
    ...     "center_offset_px": 35.0,
    ...     "body_mask": True,
    ...     "use_clahe": True,
    ...     "grayscale": True,
    ...     "angle_col": "ANGLE",
    ... })
    >>> dataset.run_feature(crop, scope=Scope(sequences=["hex_3"]))
    """

    category = "media"
    costly_fit = True  # a superseded-run cleanup keeps its runs
    name = "egocentric-crop"
    version = "0.3"
    parallelizable = False  # Video I/O is sequential
    scope_dependent = False
    relates: RelatesLevel = "none"
    accepts_overlap = False  # opens the entry's own video
    consumed_roots: tuple[str, ...] = ("media_raw",)
    emits: EmitsLevel = "individual"
    follows_ids: bool = True
    # ``angle_col`` and the ``heading_points`` keypoints are read where present,
    # and the heading is 0 without them.
    requires: ClassVar[tuple[Requirement, ...]] = (
        Column(COLUMNS.id_col),
        Column(COLUMNS.frame_col),
        *CROP_CENTER_REQUIRES,
    )
    # Under ``transform_keypoints`` the output contains ``<x_prefix><i>_crop`` and
    # ``<y_prefix><i>_crop`` for each of ``pose.pose_n`` keypoints.
    provides: ClassVar[Provides] = Provides(
        adds=(
            Column(COLUMNS.frame_col),
            Column(COLUMNS.id_col),
            Column(COLUMNS.group_col),
            Column(COLUMNS.seq_col),
            Column("center_x"),
            Column("center_y"),
            Column("heading_angle"),
            Column("video"),
            Column("frames"),
        ),
        conditional=(
            Conditional(
                Template("{pose.x_prefix}", family=True),
                when_param="transform_keypoints",
            ),
            Conditional(
                Template("{pose.y_prefix}", family=True),
                when_param="transform_keypoints",
            ),
        ),
    )

    class Inputs(Inputs[TrackInput | Result]):
        pass

    class Params(Params):
        target_id: Annotated[int | None, Declared(_TARGET_ID_DESCRIPTION)] = None
        center_mode: Annotated[
            str | int,
            Field(examples=["default", "xy", "pose0"]),
            Declared(CENTER_MODE_DESCRIPTION, keypoint="index"),
        ] = "default"
        pose: Annotated[PoseConfig, Declared(POSE_CONFIG_DESCRIPTION)] = Field(
            default_factory=PoseConfig
        )
        crop_size: Annotated[
            tuple[int, int], Declared(CROP_SIZE_DESCRIPTION, unit="px")
        ] = (256, 256)
        rotate_to_heading: Annotated[bool, Declared(ROTATE_TO_HEADING_DESCRIPTION)] = (
            True
        )
        heading_points: Annotated[
            tuple[int, int], Declared(HEADING_POINTS_DESCRIPTION, keypoint="index")
        ] = (3, 6)
        margin_factor: Annotated[float, Declared(MARGIN_FACTOR_DESCRIPTION)] = 1.5
        # Center offset along heading direction (pixels)
        center_offset_px: Annotated[
            float, Declared(CENTER_OFFSET_PX_DESCRIPTION, unit="px")
        ] = 0.0
        # Body masking
        body_mask: Annotated[bool, Declared(BODY_MASK_DESCRIPTION)] = False
        body_mask_length_px: Annotated[
            int, Declared(BODY_MASK_LENGTH_PX_DESCRIPTION, unit="px")
        ] = 96
        body_mask_width_px: Annotated[
            int, Declared(BODY_MASK_WIDTH_PX_DESCRIPTION, unit="px")
        ] = 64
        # CLAHE contrast enhancement
        use_clahe: Annotated[bool, Declared(USE_CLAHE_DESCRIPTION)] = False
        clahe_clip_limit: Annotated[float, Declared(CLAHE_CLIP_LIMIT_DESCRIPTION)] = 2.0
        clahe_tile_grid_size: Annotated[
            int, Declared(CLAHE_TILE_GRID_SIZE_DESCRIPTION)
        ] = 25
        # Grayscale output
        grayscale: Annotated[bool, Declared(GRAYSCALE_DESCRIPTION)] = False
        # Keypoint transformation
        transform_keypoints: Annotated[
            bool, Declared(_TRANSFORM_KEYPOINTS_DESCRIPTION)
        ] = False
        # Output settings
        output_mode: Annotated[
            str,
            Field(examples=["video", "frames", "both"]),
            Declared(_OUTPUT_MODE_DESCRIPTION),
        ] = "video"
        output_fps: Annotated[
            float | None, Declared(OUTPUT_FPS_DESCRIPTION, unit="fps")
        ] = None
        output_root: Annotated[str | None, Declared(_OUTPUT_ROOT_DESCRIPTION)] = None
        frame_format: Annotated[
            str,
            Field(examples=["png", "jpg"]),
            Declared(_FRAME_FORMAT_DESCRIPTION),
        ] = "png"
        interpolation: Annotated[
            int,
            Field(examples=[0, 1, 2, 3, 4]),
            Declared(INTERPOLATION_FLAG_DESCRIPTION),
        ] = 1  # cv2.INTER_LINEAR
        background_color: Annotated[int, Declared(BACKGROUND_COLOR_DESCRIPTION)] = 0
        angle_col: Annotated[str | None, Declared(ANGLE_COL_DESCRIPTION)] = None

    def __init__(
        self,
        inputs: EgocentricCrop.Inputs = Inputs(("tracks",)),
        params: dict[str, object] | None = None,
    ):
        self.inputs = inputs
        self.params = self.Params.from_overrides(params)
        self._ds = None
        self._scope: ResolvedScope = ResolvedScope()
        self._run_root: Path | None = None

        # Storage settings (for feature pipeline integration)
        self.storage_feature_name = self.name
        self.storage_use_input_suffix = False
        self.skip_existing_outputs = False

    @cached_property
    def _clahe(self) -> cv2.CLAHE:
        """The CLAHE for this instance's params, built on first use and then reused.

        Building one initializes a lookup table per tile. It is built once per
        instance rather than once per frame.
        """
        return make_clahe(
            self.params.clahe_clip_limit, self.params.clahe_tile_grid_size
        )

    # ----------------------- Dataset hooks -----------------------

    def bind_dataset(self, ds: Dataset) -> None:
        """Called by Dataset.run_feature before any fit/transform."""
        self._ds = ds

    def set_scope(self, scope: ResolvedScope) -> None:
        """Receive scope constraints from run_feature."""
        self._scope = scope

    # ----------------------- Fit protocol ------------------------

    def needs_fit(self) -> bool:
        return False

    def supports_partial_fit(self) -> bool:
        return False

    def fit(self, X_iter) -> None:
        pass

    def partial_fit(self, df: pd.DataFrame) -> None:
        pass

    def finalize_fit(self) -> None:
        pass

    def save_model(self, path: Path) -> None:
        pass

    def load_model(self, path: Path) -> None:
        pass

    # ----------------------- Feature protocol ---------------------

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        self._run_root = run_root
        return True

    def save_state(self, run_root: Path) -> None:
        pass

    def check_output(self, meta: FeatureMeta, run_root: Path) -> bool:
        """Whether the videos and frame directories the entry's table names exist.

        The ``video`` and ``frames`` columns hold paths relative to the crop
        base: the ``output_root`` param when set and *run_root*, the root that
        holds the parquet, otherwise. A table without the columns fails, so a
        table cached before they existed is rendered once. It reads nothing
        that ``load_state`` or ``bind_dataset`` sets, because the pipeline
        calls it on an instance that has loaded nothing.
        """
        base = crop_output_base(self.params.output_root, run_root)
        return named_files_exist(
            meta.out_path, base, {"video": "file", "frames": "dir"}
        )

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.transform(df)

    # ----------------------- Core logic --------------------------

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Process a single sequence's tracks to generate egocentric crop video/frames.

        Parameters
        ----------
        df : pd.DataFrame
            Tracks DataFrame for a single sequence

        Returns
        -------
        pd.DataFrame
            Metadata DataFrame with crop info per frame/id
        """
        if df is None or df.empty:
            return pd.DataFrame()

        ds = self._ds
        if ds is None:
            message = (
                f"[{self.name}] no dataset bound; run this through run_feature, "
                "which binds the dataset."
            )
            raise RuntimeError(message)
        p = self.params
        group, sequence = entry_identity(df)

        # Crops are cut at pixel coordinates whether they are centred on the
        # keypoints or on the body centre, and in every schema family both are in
        # the same space -- so the check is unconditional. It used to run only
        # without keypoints or under ``xy``, which let a trex_v1 table, whose
        # keypoints are centimetres too, be cropped at centimetre coordinates.
        require_pixel_positions(
            ds,
            group,
            sequence,
            self.name,
            schema=self._scope.tracks_schemas.get((group, sequence)),
        )

        # Resolve video paths (supports multi-video sequences)
        resolved = ds.resolve_media(group, sequence)

        # Determine which IDs to process
        if p.target_id is None:
            # Process all unique IDs
            unique_ids = df[COLUMNS.id_col].dropna().unique()
            all_metadata = []
            for uid in unique_ids:
                df_target = df.loc[df[COLUMNS.id_col].eq(uid)].copy()
                if df_target.empty:
                    continue
                metadata = self._process_single_id(
                    resolved, df_target, group, sequence, uid
                )
                all_metadata.append(metadata)
            if all_metadata:
                return pd.concat(all_metadata, ignore_index=True)
            return pd.DataFrame()
        else:
            # Process single ID
            df_target = df[df[COLUMNS.id_col] == p.target_id].copy()
            if df_target.empty:
                raise ValueError(f"No data for target_id={p.target_id}")
            return self._process_single_id(
                resolved, df_target, group, sequence, p.target_id
            )

    # ----------------------- Internal methods --------------------

    def _get_center(
        self, row: pd.Series, angle: float | None = None
    ) -> tuple[float, float]:
        """Extract center point (in pixel coords) from a tracks row.

        If ``center_offset_px`` is non-zero, the center is shifted along the
        heading direction by that amount.  Requires *angle* (radians) when
        the offset is active.
        """
        p = self.params
        mode = p.center_mode

        if mode == "default":
            # Average the pose points present on this row. Every spatial column
            # in a mosaic_v1 table is video pixels, so the body centre in X/Y is
            # a usable fallback for a tracker that reports no keypoints -- see
            # require_pixel_positions, which refuses a table in centimetres.
            xs, ys = [], []
            for i in range(p.pose.pose_n):
                px = row.get(f"{p.pose.x_prefix}{i}")
                py = row.get(f"{p.pose.y_prefix}{i}")
                if (
                    px is not None
                    and py is not None
                    and np.isfinite(px)
                    and np.isfinite(py)
                ):
                    xs.append(px)
                    ys.append(py)
            if xs:
                cx, cy = float(np.mean(xs)), float(np.mean(ys))
            else:
                bx = row.get(COLUMNS.x_col)
                by = row.get(COLUMNS.y_col)
                if (
                    bx is None
                    or by is None
                    or not np.isfinite(bx)
                    or not np.isfinite(by)
                ):
                    return (np.nan, np.nan)
                cx, cy = float(bx), float(by)
        elif mode == "xy":
            bx = row.get(COLUMNS.x_col)
            by = row.get(COLUMNS.y_col)
            if bx is None or by is None or not np.isfinite(bx) or not np.isfinite(by):
                return (np.nan, np.nan)
            cx, cy = float(bx), float(by)
        elif mode == "pose0" or isinstance(mode, int):
            idx = 0 if mode == "pose0" else int(mode)
            x = row.get(f"{p.pose.x_prefix}{idx}")
            y = row.get(f"{p.pose.y_prefix}{idx}")
            if x is None or y is None or not np.isfinite(x) or not np.isfinite(y):
                return (np.nan, np.nan)
            cx, cy = float(x), float(y)
        else:
            raise ValueError(
                f"Unknown center_mode: {mode}. Use 'default', 'xy', 'pose0', or an int pose index."
            )

        # Apply offset along heading direction (positive = forward / toward head)
        if p.center_offset_px != 0.0 and angle is not None and np.isfinite(angle):
            cx += np.cos(angle) * p.center_offset_px
            cy += np.sin(angle) * p.center_offset_px

        return (cx, cy)

    def _precompute_geometry(
        self, df_target: pd.DataFrame, angle_is_degrees: bool
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute heading angles and centers for all frames as numpy arrays.

        Vectorized equivalent of the per-row ``_get_heading_angle`` /
        ``_get_center`` path. Returns three arrays indexed by the row
        order of *df_target*:

        - ``angles``: heading in radians (0 = facing +x). 0.0 where invalid
          or not applicable (no pose points, no angle column).
        - ``cx``, ``cy``: center in pixel coords, with ``center_offset_px``
          shift applied along the heading direction. NaN where the center
          cannot be determined.
        """
        p = self.params
        n = len(df_target)

        # --- Angles ---
        angles = np.zeros(n, dtype=np.float64)
        if p.angle_col and p.angle_col in df_target.columns:
            raw = df_target[p.angle_col].to_numpy(dtype=np.float64)
            valid = np.isfinite(raw)
            if angle_is_degrees:
                angles[valid] = np.radians(raw[valid])
            else:
                angles[valid] = raw[valid]
        else:
            neck_idx, tail_idx = p.heading_points
            nx_col = f"{p.pose.x_prefix}{neck_idx}"
            ny_col = f"{p.pose.y_prefix}{neck_idx}"
            tx_col = f"{p.pose.x_prefix}{tail_idx}"
            ty_col = f"{p.pose.y_prefix}{tail_idx}"
            if all(c in df_target.columns for c in (nx_col, ny_col, tx_col, ty_col)):
                nx = df_target[nx_col].to_numpy(dtype=np.float64)
                ny = df_target[ny_col].to_numpy(dtype=np.float64)
                tx = df_target[tx_col].to_numpy(dtype=np.float64)
                ty = df_target[ty_col].to_numpy(dtype=np.float64)
                valid = (
                    np.isfinite(nx)
                    & np.isfinite(ny)
                    & np.isfinite(tx)
                    & np.isfinite(ty)
                )
                angles[valid] = np.arctan2(ny[valid] - ty[valid], nx[valid] - tx[valid])

        # --- Centers ---
        mode = p.center_mode
        if mode == "default":
            pairs = configured_pose_pairs(
                df_target.columns,
                x_prefix=p.pose.x_prefix,
                y_prefix=p.pose.y_prefix,
                count=p.pose.pose_n,
            )
            if pairs:
                cx, cy = frame_keypoint_centroid(df_target, pairs)
            elif (
                COLUMNS.x_col in df_target.columns
                and COLUMNS.y_col in df_target.columns
            ):
                # Centroid-only tracker: crop around the body centre. Legal only
                # because tracks are pixels; apply() has already refused the
                # legacy centimetre family.
                cx = df_target[COLUMNS.x_col].to_numpy(dtype=np.float64).copy()
                cy = df_target[COLUMNS.y_col].to_numpy(dtype=np.float64).copy()
            else:
                cx = np.full(n, np.nan, dtype=np.float64)
                cy = np.full(n, np.nan, dtype=np.float64)
        elif mode == "xy":
            # The body centre, asked for outright. Pose is never consulted, so a
            # table missing X/Y is a naming error rather than something to fall
            # back from -- say so instead of raising KeyError out of the lookup.
            missing = [
                c for c in (COLUMNS.x_col, COLUMNS.y_col) if c not in df_target.columns
            ]
            if missing:
                raise ValueError(
                    f"{self.name} center_mode='xy' reads {COLUMNS.x_col}/"
                    f"{COLUMNS.y_col} and this table carries no "
                    f"{', '.join(missing)}. Keypoints are never consulted under "
                    "'xy' -- use center_mode='default' to average the pose "
                    "points, or name a pose index."
                )
            cx = df_target[COLUMNS.x_col].to_numpy(dtype=np.float64).copy()
            cy = df_target[COLUMNS.y_col].to_numpy(dtype=np.float64).copy()
        elif mode == "pose0" or isinstance(mode, int):
            idx = 0 if mode == "pose0" else int(mode)
            xc = f"{p.pose.x_prefix}{idx}"
            yc = f"{p.pose.y_prefix}{idx}"
            missing = [c for c in (xc, yc) if c not in df_target.columns]
            if missing:
                raise ValueError(
                    f"{self.name} center_mode={mode!r} needs {xc}/{yc} and this "
                    f"table carries no {', '.join(missing)}. A centroid-only "
                    "tracker reports no keypoints, so name a centre it does "
                    "report: center_mode='xy' reads X/Y directly, and "
                    "center_mode='default' falls back to it."
                )
            cx = df_target[xc].to_numpy(dtype=np.float64).copy()
            cy = df_target[yc].to_numpy(dtype=np.float64).copy()
        else:
            raise ValueError(
                f"Unknown center_mode: {mode}. Use 'default', 'xy', 'pose0', or an int pose index."
            )

        if n and not np.isfinite(cx).any():
            raise ValueError(
                f"{self.name} could not derive a centre for any frame of this "
                "entry. Every crop would be a blank frame, and the identity "
                "models read these crops, so this stops rather than writing "
                f"them. Check that the table carries usable {COLUMNS.x_col}/"
                f"{COLUMNS.y_col} or pose columns."
            )

        # Apply offset along heading direction (positive = forward / toward head)
        if p.center_offset_px != 0.0:
            finite_a = np.isfinite(angles)
            cx[finite_a] += np.cos(angles[finite_a]) * p.center_offset_px
            cy[finite_a] += np.sin(angles[finite_a]) * p.center_offset_px

        return angles, cx, cy

    def _get_heading_angle(self, row: pd.Series) -> float:
        """Compute heading angle from anatomical landmarks or angle column."""
        p = self.params

        # If angle column is specified, use it
        if p.angle_col and p.angle_col in row.index:
            angle = row.get(p.angle_col)
            if angle is not None and np.isfinite(angle):
                return float(angle)

        # Otherwise compute from neck/tail pose points
        neck_idx, tail_idx = p.heading_points

        neck_x = row.get(f"{p.pose.x_prefix}{neck_idx}")
        neck_y = row.get(f"{p.pose.y_prefix}{neck_idx}")
        tail_x = row.get(f"{p.pose.x_prefix}{tail_idx}")
        tail_y = row.get(f"{p.pose.y_prefix}{tail_idx}")

        if any(
            v is None or not np.isfinite(v) for v in [neck_x, neck_y, tail_x, tail_y]
        ):
            return 0.0

        return compute_heading_angle((neck_x, neck_y), (tail_x, tail_y))

    def extract_egocentric_crop(
        self,
        frame: np.ndarray,
        center: tuple[float, float],
        angle: float,
    ) -> np.ndarray:
        """Return the crop of *frame* around *center*, post-processed per the params.

        Args:
            frame: The source frame, ``H x W x C`` or ``H x W``.
            center: The crop center ``(cx, cy)`` in the frame's pixels. A
                non-finite center gives a crop filled with ``background_color``.
            angle: The heading in radians, 0 facing +x. With
                ``rotate_to_heading`` the crop is rotated so it faces +x.

        Returns:
            The crop, with the body mask, gray conversion and CLAHE applied when
            the params enable them.
        """
        p = self.params
        crop_w, crop_h = p.crop_size
        cx, cy = center
        n_channels = frame.shape[2] if frame.ndim == 3 else 1

        if not np.isfinite(cx) or not np.isfinite(cy):
            if p.grayscale or n_channels == 1:
                return np.full((crop_h, crop_w), p.background_color, dtype=np.uint8)
            return np.full((crop_h, crop_w, 3), p.background_color, dtype=np.uint8)

        if p.rotate_to_heading:
            angle_deg = np.degrees(angle)

            margin = p.margin_factor
            pre_crop_size = int(max(crop_w, crop_h) * margin)

            pre_crop = safe_crop_with_padding(
                frame,
                (int(cx), int(cy)),
                (pre_crop_size, pre_crop_size),
                pad_value=p.background_color,
            )

            pre_center = (pre_crop_size / 2.0, pre_crop_size / 2.0)
            M = cv2.getRotationMatrix2D(pre_center, angle_deg, 1.0)
            bv = (p.background_color,) * (n_channels if n_channels > 1 else 1)
            rotated = cv2.warpAffine(
                pre_crop,
                M,
                (pre_crop_size, pre_crop_size),
                flags=p.interpolation,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=bv,
            )

            crop = safe_crop_with_padding(
                rotated,
                (pre_crop_size // 2, pre_crop_size // 2),
                (crop_w, crop_h),
                pad_value=p.background_color,
            )
        else:
            crop = safe_crop_with_padding(
                frame,
                (int(cx), int(cy)),
                (crop_w, crop_h),
                pad_value=p.background_color,
            )

        # --- Post-processing pipeline ---

        # Body mask: elliptical mask centered on the crop, aligned to heading
        if p.body_mask:
            crop = self._apply_body_mask(crop, crop_w, crop_h)

        # Grayscale conversion
        if p.grayscale:
            crop = to_gray(crop)

        # CLAHE contrast enhancement
        if p.use_clahe:
            crop = apply_clahe(crop, self._clahe)

        return crop

    def _apply_body_mask(
        self, crop: np.ndarray, crop_w: int, crop_h: int
    ) -> np.ndarray:
        """Apply an elliptical body mask centered on the crop.

        After egocentric rotation the animal faces right (+x), so the
        ellipse major axis is horizontal.
        """
        p = self.params
        mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
        center = (crop_w // 2, crop_h // 2)
        axes = (p.body_mask_length_px // 2, p.body_mask_width_px // 2)
        cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
        if crop.ndim == 3:
            crop = cv2.bitwise_and(crop, crop, mask=mask)
        else:
            crop = np.where(mask > 0, crop, 0).astype(crop.dtype)
        return crop

    def _transform_keypoints(
        self,
        row: pd.Series,
        cx: float,
        cy: float,
        angle: float,
    ) -> dict[str, float]:
        """Transform pose keypoints into crop coordinate space.

        Returns a dict with keys ``poseX<i>_crop``, ``poseY<i>_crop``.
        """
        p = self.params
        crop_w, crop_h = p.crop_size
        crop_cx, crop_cy = crop_w / 2.0, crop_h / 2.0
        cos_a = np.cos(-angle)
        sin_a = np.sin(-angle)

        kp = {}
        for i in range(p.pose.pose_n):
            px = row.get(f"{p.pose.x_prefix}{i}")
            py = row.get(f"{p.pose.y_prefix}{i}")
            if px is None or py is None or not np.isfinite(px) or not np.isfinite(py):
                kp[f"{p.pose.x_prefix}{i}_crop"] = np.nan
                kp[f"{p.pose.y_prefix}{i}_crop"] = np.nan
                continue
            # Translate to center-relative coordinates
            dx = px - cx
            dy = py - cy
            if p.rotate_to_heading:
                # Rotate into crop space
                rx = dx * cos_a - dy * sin_a
                ry = dx * sin_a + dy * cos_a
            else:
                rx, ry = dx, dy
            kp[f"{p.pose.x_prefix}{i}_crop"] = crop_cx + rx
            kp[f"{p.pose.y_prefix}{i}_crop"] = crop_cy + ry
        return kp

    def _process_single_id(
        self,
        resolved: ResolvedMedia,
        df_target: pd.DataFrame,
        group: str,
        sequence: str,
        target_id: Any,
    ) -> pd.DataFrame:
        """
        Process video(s) to generate egocentric crops for a single individual.

        Parameters
        ----------
        resolved : ResolvedMedia
            The sequence's media, whose stored facts are injected into the
            reader so it does not re-probe. Its ``first_frame`` is subtracted
            from each tracks frame to find the media frame.

        Returns metadata DataFrame with crop info per frame, on the tracks
        frame axis.

        Raises
        ------
        FrameOutsideSequenceError
            If a tracks frame is outside the sequence's media.
        """
        from mosaic.core.media.video_io import MultiVideoReader

        p = self.params

        # Sort by frame
        df_target = df_target.sort_values(COLUMNS.frame_col).reset_index(drop=True)

        # Open video(s) via MultiVideoReader. Crops are cut at pixel coordinates
        # from the track table and joined by frame index, so a rotated,
        # variable-rate, or mistimed source would crop the wrong pixels of the
        # wrong frame -- an analysis read, not a browser-delivery one.
        # Build media frame -> row position lookup (for precomputed geometry
        # arrays and for optional per-frame lookups like transform_keypoints).
        # Tracks frames count from the recording's first frame, and the media
        # from the sequence's.
        tracks_frames = df_target[COLUMNS.frame_col].to_numpy(dtype=int)
        if len(tracks_frames):
            _ = resolved.sequence_frame(int(tracks_frames.min()))
            _ = resolved.sequence_frame(int(tracks_frames.max()))
        first_frame = resolved.first_frame
        frame_array = tracks_frames - first_frame
        frame_to_pos = {int(f): i for i, f in enumerate(frame_array)}

        reader = MultiVideoReader(
            resolved.paths,
            windows=resolved.windows,
            facts=resolved.facts,
            target="analysis",
        )
        output_fps = p.output_fps or reader.fps

        # Prepare output paths
        entry_dir = self._entry_dir_name(group, sequence)
        run_root = self._crop_base() / entry_dir
        run_root.mkdir(parents=True, exist_ok=True)

        # Determine output crop size
        crop_w, crop_h = p.crop_size

        # For grayscale video output, VideoWriter needs isColor=False
        writer = None
        video_name: str | None = None
        if p.output_mode in ("video", "both"):
            video_name = f"{entry_dir}/egocentric_id{target_id}.mp4"
            video_out_path = run_root / f"egocentric_id{target_id}.mp4"
            if p.grayscale:
                path = Path(video_out_path)
                path.parent.mkdir(parents=True, exist_ok=True)
                codec = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(
                    str(path), codec, float(output_fps), (crop_w, crop_h), isColor=False
                )
            else:
                writer = create_video_writer(
                    video_out_path, output_fps, (crop_w, crop_h)
                )

        frames_dir = None
        frames_name: str | None = None
        if p.output_mode in ("frames", "both"):
            frames_name = f"{entry_dir}/frames_id{target_id}"
            frames_dir = run_root / f"frames_id{target_id}"
            frames_dir.mkdir(exist_ok=True)

        # Check if angle column exists and infer if degrees
        angle_is_degrees = False
        if p.angle_col and p.angle_col in df_target.columns:
            angle_is_degrees = infer_angle_degrees(df_target[p.angle_col])

        # Pre-compute heading + center for every labeled frame (vectorized).
        # Arrays are indexed by position in df_target (see frame_to_pos above).
        angles, centers_x, centers_y = self._precompute_geometry(
            df_target, angle_is_degrees
        )

        # Keep per-row access for the (rare) transform_keypoints path
        rows_by_pos = df_target if p.transform_keypoints else None

        # Process frames
        metadata_rows = []
        total_frames = reader.total_frames
        # Last frame in df_target — once we pass this, no further work to do.
        # Lets a frame-filtered df_target short-circuit the per-id video read,
        # which otherwise decodes all `total_frames` frames just to skip past
        # them.  Big speedup when df_target covers a small subrange of the video.
        max_relevant_frame = int(frame_array.max()) if len(frame_array) else -1

        # ...and the same at the front. Without this the reader decodes from
        # frame 0 to the first row of ``df_target`` and throws every frame away:
        # on a session whose individuals appear 13k frames in, a 300-frame window
        # cost 13k decodes per individual. Both multi-readers seek off a keyframe
        # index, so the cost becomes one GOP (~240 frames on this project's
        # recordings) rather than the whole prefix.
        #
        # ``frame_idx`` counts the reader's position, so it must move with the
        # seek: the loop below identifies a decoded frame purely by that counter.
        # A reader that cannot seek keeps the old behaviour rather than failing —
        # this is an optimisation, and a sequential read is still correct.
        first_relevant_frame = int(frame_array.min()) if len(frame_array) else 0
        frame_idx = 0
        if first_relevant_frame > 0:
            try:
                reader.seek(first_relevant_frame)
                frame_idx = first_relevant_frame
            except Exception as exc:  # noqa: BLE001 - any seek failure is recoverable
                print(
                    f"  [{self.name}] could not seek to frame "
                    f"{first_relevant_frame} ({type(exc).__name__}); reading "
                    f"from the start instead"
                )

        progress_total = (
            min(max_relevant_frame + 1, total_frames)
            if max_relevant_frame >= 0
            else total_frames
        )

        try:
            while True:
                if frame_idx > max_relevant_frame:
                    break  # past the last relevant frame; no more work
                ret, frame = reader.read()
                if not ret:
                    break

                pos = frame_to_pos.get(frame_idx)
                if pos is not None:
                    angle = (
                        float(angles[pos])
                        if (p.rotate_to_heading or p.center_offset_px != 0.0)
                        else 0.0
                    )
                    center = (float(centers_x[pos]), float(centers_y[pos]))
                    crop = self.extract_egocentric_crop(frame, center, angle)

                    if writer is not None:
                        writer.write(crop)

                    if frames_dir is not None:
                        frame_path = (
                            frames_dir
                            / f"frame_{frame_idx + first_frame:06d}.{p.frame_format}"
                        )
                        cv2.imwrite(str(frame_path), crop)

                    meta = {
                        "frame": frame_idx + first_frame,
                        "center_x": center[0],
                        "center_y": center[1],
                        "heading_angle": angle,
                        # The individual this crop is of. Spelled `id` like every
                        # other individual-level output -- the `target_id` param
                        # names a choice, not a row, and keeps its name.
                        COLUMNS.id_col: target_id,
                        "group": group,
                        "sequence": sequence,
                        "video": video_name,
                        "frames": frames_name,
                    }

                    if p.transform_keypoints:
                        row = rows_by_pos.iloc[pos]
                        meta.update(
                            self._transform_keypoints(row, center[0], center[1], angle)
                        )

                    metadata_rows.append(meta)

                frame_idx += 1

                # Progress logging for long videos
                if frame_idx % 1000 == 0:
                    # Report against the range actually being read. Before the
                    # seek above these were the same thing; now a filtered run
                    # would otherwise print "14000/14300" for work that started
                    # at 14000 and looked like it had almost finished before it
                    # began.
                    print(
                        f"  [egocentric-crop] id={target_id}: "
                        f"{frame_idx - first_relevant_frame}/"
                        f"{progress_total - first_relevant_frame} frames"
                    )

        finally:
            reader.close()
            if writer is not None:
                writer.release()

        print(
            f"  [egocentric-crop] id={target_id}: processed {len(metadata_rows)} frames -> {run_root}"
        )

        return pd.DataFrame(metadata_rows)

    @staticmethod
    def _entry_dir_name(group: str, sequence: str) -> str:
        """The directory of one entry's crops, relative to the crop base."""
        return f"{group}__{sequence}"

    def _crop_base(self) -> Path:
        """The directory that holds every entry's crop directory.

        The ``output_root`` param when set, else the run root from the
        pipeline (run_id-tagged), else ``media/egocentric_crops``. The
        ``video`` and ``frames`` columns are relative to it.
        """
        base = crop_output_base(self.params.output_root, self._run_root)
        if base is not None:
            return base
        return Path(self._ds.get_root("media")) / "egocentric_crops"
