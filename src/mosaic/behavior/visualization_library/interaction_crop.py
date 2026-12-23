"""
InteractionCropPipeline -- generate egocentric crop videos for interaction segments.

Consumes the output of PairInteractionFilter (which identifies interaction
segments) and generates per-individual egocentric crop videos for each segment.
This restricts cropping to only the frames that matter, making the pipeline
tractable for long videos and reducing storage requirements compared to
full-sequence egocentric crops.

The crop extraction uses the same algorithms as EgocentricCrop
(rotation, body masking, CLAHE, grayscale).
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Self, final

import cv2
import numpy as np
import pandas as pd
from mosaic.core.pipeline.feature_levels import RelatesLevel
from pydantic import Field, model_validator

from mosaic.core.media.preprocess.appearance import apply_clahe, make_clahe, to_gray
from mosaic.core.pipeline._utils import FeatureMeta, ResolvedScope
from mosaic.core.pipeline.entry_cameras import camera_of_coordinates
from mosaic.core.pipeline.column_contract import (
    Column,
    ParamColumn,
    Provides,
    Requirement,
)
from mosaic.core.pose_columns import (
    configured_pose_pairs,
    frame_keypoint_centroid,
)
from mosaic.core.pipeline.types import COLUMNS as C
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.types import (
    DependencyLookup,
    Inputs,
    InputStream,
    POSE_CONFIG_DESCRIPTION,
    PoseConfig,
    Result,
    TrackInput,
)
from mosaic.core.params import Declared, Params

from mosaic.behavior.feature_library.helpers import entry_identity
from mosaic.behavior.feature_library.registry import register_feature
from mosaic.behavior.visualization_library._crop_descriptions import (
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
from mosaic.behavior.visualization_library.helpers import (
    require_pixel_inputs,
    CROP_CENTER_REQUIRES,
    crop_output_base,
    create_video_writer,
    infer_angle_degrees,
    keypoint_center,
    fill_missing_headings,
    keypoint_heading_angles,
    named_files_exist,
    safe_crop_with_padding,
)

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset, ResolvedMedia
    from mosaic.core.entry import Entry

_CROP_BOTH_INDIVIDUALS_DESCRIPTION = (
    "Crop both individuals of each pair. False keeps only the first "
    "perspective, halving the output."
)

_CENTER_COLUMNS_DESCRIPTION = (
    "An x and a y column, in pixels, that give the crop center on each row, "
    "such as TRex's X#head and Y#head, in place of center_mode. Smooth them "
    "with trajectory-smooth's position_columns for a steady crop. Unset, "
    "center_mode chooses the center."
)

_CLAHE_TILE_PX_DESCRIPTION = (
    "CLAHE tile side in pixels, in place of clahe_tile_grid_size. With "
    "rotate_to_heading the region read before rotation (margin_factor times the "
    "crop) is converted to gray when grayscale is set, then equalized with as "
    "many tiles per side as this size fits, before it is rotated and cut, so "
    "the equalization sees the animal's surroundings as on a whole frame. "
    "Without rotate_to_heading the finished crop is equalized in tiles of this "
    "size. Unset, the finished crop is equalized over clahe_tile_grid_size "
    "tiles per side."
)

_OUTPUT_ROOT_DESCRIPTION = (
    "Directory the crops are written to. Unset, the crops go to the run "
    "root, or to media/interaction_crops/ when the feature runs outside "
    "run_feature."
)


def crop_writer(
    path: Path, width: int, height: int, fps: float, *, color: bool
) -> cv2.VideoWriter:
    """Open the writer of a crop, encoding ``mp4v`` through OpenCV on every host.

    FERAL's decoder reads MPEG-4 Part 2 and no AV1, and a crop written in one
    codec on one host and another elsewhere would share a run id.

    Raises:
        RuntimeError: If OpenCV cannot open an ``mp4v`` writer.
    """
    return create_video_writer(path, fps, (width, height), is_color=color)


@final
@register_feature
class InteractionCropPipeline:
    """Generate egocentric crop videos for detected interaction segments.

    Reads interaction segments from an upstream ``pair-interaction-filter``
    result and generates per-individual cropped videos for each segment.
    Optionally applies body masking, CLAHE, and grayscale conversion.

    Inputs
    ------
    This feature takes *two* inputs:
      1. Tracks (standard trajectory data with pose keypoints)
      2. A ``pair-interaction-filter`` result providing interaction segments

    The pipeline iterates over the filter result's interaction segments
    (grouped by ``id1``, ``id2``, ``interaction_id``) and extracts an egocentric
    crop from the source video around the focal individual of each ordered pair.

    Output
    ------
    Videos are written to ``<run_root>/`` when run via the pipeline
    (run_id-tagged).  Returns a metadata DataFrame with one row per
    generated clip:
      - group, sequence, id1 (the focal), id2 (the other), perspective,
        interaction_id
      - start_frame, end_frame, n_frames
      - video_path (filename only, relative to run_root)

    Every crop, color or gray, is an ``mp4v`` (MPEG-4 Part 2) file written
    through OpenCV, whatever encoders the host's ffmpeg carries. A host whose
    OpenCV cannot open that writer refuses the run.
    """

    category = "media"
    costly_fit = True  # a superseded-run cleanup keeps its runs
    name = "interaction-crop-pipeline"
    version = "0.5"
    parallelizable = True
    scope_dependent = False
    relates: RelatesLevel = "arena-aware"
    accepts_overlap = False  # opens the entry's own video
    consumed_roots: tuple[str, ...] = ("media_raw",)
    emits: EmitsLevel = "pair"
    follows_ids: bool = True
    # The heading comes from ``angle_col`` where it supplies one, and otherwise from
    # the ``heading_points`` keypoints: a table with keypoints must carry both, and
    # only a table with no keypoints is cropped at heading 0.
    requires: ClassVar[tuple[Requirement, ...]] = (
        Column("id1"),
        Column("id2"),
        Column("perspective"),
        Column("interaction_id"),
        Column("interaction_start"),
        Column("interaction_end"),
        Column(C.id_col),
        Column(C.frame_col),
        *CROP_CENTER_REQUIRES,
        ParamColumn("center_columns"),
    )
    provides: ClassVar[Provides] = Provides(
        adds=(
            Column(C.group_col),
            Column(C.seq_col),
            Column("id1"),
            Column("id2"),
            Column("perspective"),
            Column("interaction_id"),
            Column("start_frame"),
            Column("end_frame"),
            Column("n_frames"),
            Column("video_path"),
        )
    )

    class Inputs(Inputs[TrackInput | Result]):
        pass

    class Params(Params):
        # Crop parameters (mirror EgocentricCrop)
        crop_size: Annotated[
            tuple[int, int],
            Declared(CROP_SIZE_DESCRIPTION, unit="px", descriptive_name="Crop size"),
        ] = (192, 192)
        pose: Annotated[
            PoseConfig,
            Declared(POSE_CONFIG_DESCRIPTION, descriptive_name="Keypoint settings"),
        ] = Field(default_factory=PoseConfig)
        center_mode: Annotated[
            str | int,
            Declared(
                CENTER_MODE_DESCRIPTION,
                keypoint="index",
                examples=["default", "xy", "pose0"],
                descriptive_name="Center point method",
            ),
        ] = "default"
        center_offset_px: Annotated[
            float,
            Declared(
                CENTER_OFFSET_PX_DESCRIPTION,
                unit="px",
                descriptive_name="Crop shift along heading",
            ),
        ] = 0.0
        rotate_to_heading: Annotated[
            bool,
            Declared(
                ROTATE_TO_HEADING_DESCRIPTION, descriptive_name="Rotate crop to heading"
            ),
        ] = True
        heading_points: Annotated[
            tuple[int, int],
            Declared(
                HEADING_POINTS_DESCRIPTION,
                keypoint="index",
                descriptive_name="Heading keypoint pair",
            ),
        ] = (3, 6)
        margin_factor: Annotated[
            float,
            Declared(
                MARGIN_FACTOR_DESCRIPTION,
                descriptive_name="Crop enlargement before rotation",
            ),
        ] = 1.5
        angle_col: Annotated[
            str | None,
            Declared(ANGLE_COL_DESCRIPTION, descriptive_name="Heading angle column"),
        ] = None
        interpolation: Annotated[
            int,
            Declared(
                INTERPOLATION_FLAG_DESCRIPTION,
                examples=[0, 1, 2, 3, 4],
                descriptive_name="Image interpolation method",
            ),
        ] = 1  # cv2.INTER_LINEAR
        background_color: Annotated[
            int,
            Declared(
                BACKGROUND_COLOR_DESCRIPTION,
                descriptive_name="Fill value for empty pixels",
            ),
        ] = 0
        # Post-processing
        body_mask: Annotated[
            bool, Declared(BODY_MASK_DESCRIPTION, descriptive_name="Apply body mask")
        ] = False
        body_mask_length_px: Annotated[
            int,
            Declared(
                BODY_MASK_LENGTH_PX_DESCRIPTION,
                unit="px",
                descriptive_name="Body mask length",
            ),
        ] = 96
        body_mask_width_px: Annotated[
            int,
            Declared(
                BODY_MASK_WIDTH_PX_DESCRIPTION,
                unit="px",
                descriptive_name="Body mask width",
            ),
        ] = 64
        use_clahe: Annotated[
            bool,
            Declared(
                USE_CLAHE_DESCRIPTION,
                descriptive_name="Apply CLAHE contrast enhancement",
            ),
        ] = False
        clahe_clip_limit: Annotated[
            float,
            Declared(CLAHE_CLIP_LIMIT_DESCRIPTION, descriptive_name="CLAHE clip limit"),
        ] = 2.0
        clahe_tile_grid_size: Annotated[
            int,
            Declared(
                CLAHE_TILE_GRID_SIZE_DESCRIPTION,
                descriptive_name="CLAHE tiles per side",
            ),
        ] = 25
        grayscale: Annotated[
            bool,
            Declared(GRAYSCALE_DESCRIPTION, descriptive_name="Convert to grayscale"),
        ] = False
        # Which individuals in the pair to crop
        crop_both_individuals: Annotated[
            bool,
            Declared(
                _CROP_BOTH_INDIVIDUALS_DESCRIPTION,
                descriptive_name="Crop both individuals",
            ),
        ] = True
        # Output
        output_fps: Annotated[
            float | None,
            Declared(
                OUTPUT_FPS_DESCRIPTION, unit="fps", descriptive_name="Output frame rate"
            ),
        ] = None
        output_root: Annotated[
            str | None,
            Declared(_OUTPUT_ROOT_DESCRIPTION, descriptive_name="Output folder"),
        ] = None
        center_columns: Annotated[
            tuple[str, str] | None,
            Declared(
                _CENTER_COLUMNS_DESCRIPTION, descriptive_name="Crop center columns"
            ),
        ] = None
        clahe_tile_px: Annotated[
            int | None,
            Declared(
                _CLAHE_TILE_PX_DESCRIPTION,
                unit="px",
                descriptive_name="CLAHE tile size",
            ),
        ] = None

        @model_validator(mode="after")
        def _check_center_and_tiles(self) -> Self:
            """Refuse a center that two fields name, and a tile below 1 px."""
            if self.center_columns is not None and self.center_mode != "default":
                raise ValueError(
                    "interaction-crop-pipeline: center_columns names the crop "
                    f"center, which center_mode={self.center_mode!r} would also "
                    "choose. Set one of them."
                )
            if self.clahe_tile_px is not None and self.clahe_tile_px < 1:
                raise ValueError(
                    f"interaction-crop-pipeline: clahe_tile_px is "
                    f"{self.clahe_tile_px}; set at least 1 px, or leave it unset."
                )
            return self

    def __init__(
        self,
        inputs: InteractionCropPipeline.Inputs = Inputs(
            ("tracks", Result(feature="pair-interaction-filter__from__tracks"))
        ),
        params: dict[str, object] | None = None,
    ):
        self.inputs = inputs
        self.params = self.Params.from_overrides(params)
        self._ds = None
        self._scope: ResolvedScope = ResolvedScope()
        self._tracks_cameras: Mapping[Entry, str] = {}
        self._mixed_cameras: Mapping[Entry, tuple[str, ...]] = {}
        self._run_root: Path | None = None
        self._clahes = threading.local()

    def _clahe(self) -> cv2.CLAHE:
        """The calling thread's CLAHE for this instance's params, built on first use.

        Building one initializes a lookup table per tile, so a thread builds it once
        and reuses it. A CLAHE keeps its working buffers in the object, so threads
        that apply one object at once overwrite each other's lookup tables. Each
        thread of a run that computes entries in threads has its own.
        """
        clahe: cv2.CLAHE | None = getattr(self._clahes, "clahe", None)
        if clahe is None:
            p = self.params
            grid = p.clahe_tile_grid_size
            if p.clahe_tile_px is not None:
                grid = max(1, round(self._clahe_side() / p.clahe_tile_px))
            clahe = make_clahe(p.clahe_clip_limit, grid)
            self._clahes.clahe = clahe
        return clahe

    def _clahe_side(self) -> int:
        """The side of the image ``clahe_tile_px`` tiles: the pre-crop, or the crop."""
        p = self.params
        side = max(p.crop_size)
        return int(side * p.margin_factor) if p.rotate_to_heading else side

    def _equalizes_before_rotation(self) -> bool:
        p = self.params
        return p.use_clahe and p.clahe_tile_px is not None and p.rotate_to_heading

    # --- Dataset hooks ---

    def bind_dataset(self, ds: Dataset) -> None:
        self._ds = ds

    def set_scope(self, scope: ResolvedScope) -> None:
        self._scope = scope

    def set_tracks_cameras(self, by_entry: Mapping[Entry, str]) -> None:
        """Receive the camera of the tracks behind each entry."""
        self._tracks_cameras = by_entry

    def set_mixed_cameras(self, by_entry: Mapping[Entry, tuple[str, ...]]) -> None:
        """Receive the cameras of each entry whose inputs come from several."""
        self._mixed_cameras = by_entry

    # --- State (stateless) ---

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        self._run_root = run_root
        return True

    def check_output(self, meta: FeatureMeta, run_root: Path) -> bool:
        """Deep cache-hit validation for this non-idempotent feature.

        The parquet alone is insufficient: each row names an .mp4 side-car
        (``video_path``) in the output dir. Returns True only if the parquet
        reads cleanly AND every named mp4 exists. The output dir is the
        ``output_root`` param when set and *run_root*, the root that holds the
        parquet, otherwise. It reads nothing that ``load_state`` or
        ``bind_dataset`` sets, because the pipeline calls it on an instance
        that has loaded nothing.
        """
        base = crop_output_base(self.params.output_root, run_root)
        return named_files_exist(meta.out_path, base, {"video_path": "file"})

    def fit(self, inputs: InputStream) -> None:
        pass

    def save_state(self, run_root: Path) -> None:
        pass

    # --- Apply ---

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        """Process merged tracks + interaction-filter DataFrame.

        The pipeline merges both inputs on frame, so *df* contains
        track columns **and** filter columns (id1, id2,
        interaction_id, interaction_start, interaction_end).
        """
        if df.empty:
            return pd.DataFrame()

        from mosaic.core.media.video_io import MultiVideoReader

        cv2.setNumThreads(2)  # prevent OpenCV from saturating all cores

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
        require_pixel_inputs(ds, group, sequence, self.name, self._scope)

        # Resolve video
        camera = camera_of_coordinates(
            ds,
            group,
            sequence,
            coordinates=self._tracks_cameras.get((group, sequence), ""),
            asked=None,
            reader=self.name,
            mixed=self._mixed_cameras.get((group, sequence), ()),
        )
        resolved = ds.resolve_media(group, sequence, camera=camera)

        # Group by interaction segment
        required = [
            "id1",
            "id2",
            "perspective",
            "interaction_id",
            "interaction_start",
            "interaction_end",
        ]
        for col in required:
            if col not in df.columns:
                raise ValueError(
                    f"Missing column '{col}' — ensure pair-interaction-filter "
                    f"output is provided as an input."
                )

        # One clip per ordered pair per segment, cropped around the focal `id1`.
        # The filter emits both orderings, so cropping both individuals is
        # keeping both rows -- a target loop on top of that would double them.
        segments = df if p.crop_both_individuals else df[df["perspective"] == 0]
        seg_groups = list(segments.groupby(["id1", "id2", "interaction_id"]))

        # Sort segments by start frame for sequential video reading
        seg_groups.sort(key=lambda x: int(x[1]["interaction_start"].iloc[0]))

        # Open video reader once for the whole sequence. Segment bounds are
        # seeked by frame index from a per-frame interaction filter, so this is
        # an analysis read, not a browser-delivery one.
        reader = MultiVideoReader(
            resolved.paths,
            windows=resolved.windows,
            facts=resolved.facts,
            target="analysis",
        )
        output_fps = p.output_fps or reader.fps

        clip_records = []
        try:
            for (focal_id, other_id, seg_id), seg_df in seg_groups:
                record = self._crop_segment(
                    reader=reader,
                    resolved=resolved,
                    output_fps=output_fps,
                    df_tracks=df,
                    focal_id=focal_id,
                    other_id=other_id,
                    perspective=int(seg_df["perspective"].iloc[0]),
                    start_frame=int(seg_df["interaction_start"].iloc[0]),
                    end_frame=int(seg_df["interaction_end"].iloc[0]),
                    seg_id=seg_id,
                    group=group,
                    sequence=sequence,
                )
                if record is not None:
                    clip_records.append(record)
        finally:
            reader.close()

        if not clip_records:
            return pd.DataFrame()
        return pd.DataFrame(clip_records)

    def _crop_segment(
        self,
        reader: Any,
        resolved: ResolvedMedia,
        output_fps: float,
        df_tracks: pd.DataFrame,
        focal_id: Any,
        other_id: Any,
        perspective: int,
        start_frame: int,
        end_frame: int,
        seg_id: int,
        group: str,
        sequence: str,
    ) -> dict | None:
        """Crop one segment around the focal individual of one ordered pair.

        *start_frame* and *end_frame* are tracks frames. *resolved* is the
        sequence's media, whose ``first_frame`` is subtracted from them to find
        the media frames.

        Raises:
            FrameOutsideSequenceError: If the segment starts or ends outside the
                sequence's media.
        """
        p = self.params
        media_start = resolved.sequence_frame(start_frame)
        _ = resolved.sequence_frame(end_frame)

        # Filter tracks for the focal individual and frame range
        df_target = df_tracks[
            (df_tracks[C.id_col] == focal_id)
            & (df_tracks[C.frame_col] >= start_frame)
            & (df_tracks[C.frame_col] <= end_frame)
        ].sort_values(C.frame_col)

        if df_target.empty:
            return None

        # Output path
        out_dir = self._get_output_dir(group, sequence)
        out_dir.mkdir(parents=True, exist_ok=True)
        # The pair is named low-id-first whichever ordering this clip is, so the
        # two clips of one segment differ only in the trailing focal id.
        low, high = sorted((focal_id, other_id))
        video_out = (
            out_dir
            / f"{sequence}_pair_{low}_{high}_{start_frame}--{end_frame}_id_{focal_id}.mp4"
        )

        crop_w, crop_h = p.crop_size

        # Angle inference
        angle_is_degrees = False
        if p.angle_col and p.angle_col in df_target.columns:
            angle_is_degrees = infer_angle_degrees(df_target[p.angle_col])

        # Pre-compute geometry for all frames (vectorized)
        angles, centers_x, centers_y = self.precompute_geometry(
            df_target, angle_is_degrees
        )
        frame_indices = df_target[C.frame_col].to_numpy(dtype=int)
        frame_set = set(frame_indices.tolist())
        frame_to_geom_idx = {int(f): i for i, f in enumerate(frame_indices)}

        writer = crop_writer(
            video_out, crop_w, crop_h, output_fps, color=not p.grayscale
        )

        n_written = 0
        try:
            reader.seek(media_start)
            for frame_idx in range(start_frame, end_frame + 1):
                ret, frame = reader.read()
                if not ret:
                    break

                if frame_idx not in frame_set:
                    continue

                gi = frame_to_geom_idx[frame_idx]
                crop = self.extract_crop(
                    frame, (centers_x[gi], centers_y[gi]), angles[gi]
                )
                writer.write(crop)
                n_written += 1
        finally:
            writer.release()

        if n_written == 0:
            video_out.unlink(missing_ok=True)
            return None

        return {
            "group": group,
            "sequence": sequence,
            "id1": focal_id,
            "id2": other_id,
            "perspective": perspective,
            "interaction_id": seg_id,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "n_frames": n_written,
            "video_path": video_out.name,
        }

    # --- Vectorized geometry ---

    def precompute_geometry(
        self, df_target: pd.DataFrame, angle_is_degrees: bool
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute angles and centers for all frames as numpy arrays.

        Args:
            df_target: The rows of one individual.
            angle_is_degrees: Whether ``angle_col`` holds degrees.

        Returns:
            The heading in radians, 0 facing +x, and the crop center in
            pixels, each indexed by the row order of *df_target*.

        Raises:
            ValueError: When the table carries pose points and lacks a pair of
                ``heading_points`` that the heading reads, or a pair that an
                integer ``center_mode`` names.
        """
        p = self.params
        n = len(df_target)

        # --- Angles ---
        angles = np.zeros(n, dtype=np.float64)
        if p.angle_col and p.angle_col in df_target.columns:
            raw = df_target[p.angle_col].to_numpy(dtype=np.float64)
            angles = np.radians(raw) if angle_is_degrees else raw.copy()
        elif p.rotate_to_heading or p.center_offset_px != 0.0:
            # A centroid-only tracker reports no body axis. Leave the angles at
            # zero, which is "unrotated" -- the crop is still centered
            # correctly, it just is not turned to face +x. Set `angle_col` to
            # use a measured heading where the table carries one. A table with
            # keypoints names the two of `heading_points` or is refused.
            angles = keypoint_heading_angles(
                df_target, p.pose, p.heading_points, who=self.name
            )
        # A row without a heading takes its nearest row's, so its crop is neither
        # cut unrotated nor moved along +x by the center offset.
        angles, has_heading = fill_missing_headings(angles)

        # --- Centers ---
        mode = p.center_mode
        if p.center_columns is not None:
            x_name, y_name = p.center_columns
            cx = df_target[x_name].to_numpy(dtype=np.float64, copy=True)
            cy = df_target[y_name].to_numpy(dtype=np.float64, copy=True)
        elif mode == "default":
            # Paired, not two independently filtered lists: a `poseX3` whose
            # `poseY3` is missing used to shorten one stack and not the other,
            # silently averaging keypoint 3's x against keypoint 4's y.
            pairs = configured_pose_pairs(
                df_target.columns,
                x_prefix=p.pose.x_prefix,
                y_prefix=p.pose.y_prefix,
                count=p.pose.pose_n,
            )
            if pairs:
                cx, cy = frame_keypoint_centroid(df_target, pairs)
            else:
                # Centroid-only tracker: crop around the body centre. Legal only
                # because tracks are pixels; apply() has already refused the
                # legacy centimetre family.
                cx = df_target[C.x_col].to_numpy(dtype=np.float64).copy()
                cy = df_target[C.y_col].to_numpy(dtype=np.float64).copy()
        elif mode == "xy":
            # The body centre, asked for outright. Pose is never consulted, so a
            # table missing X/Y is a naming error rather than something to fall
            # back from -- say so instead of raising KeyError out of the lookup.
            missing = [c for c in (C.x_col, C.y_col) if c not in df_target.columns]
            if missing:
                raise ValueError(
                    f"{self.name} center_mode='xy' reads {C.x_col}/{C.y_col} "
                    f"and this table carries no {', '.join(missing)}. Keypoints "
                    "are never consulted under 'xy' -- use "
                    "center_mode='default' to average the pose points, or name "
                    "a pose index."
                )
            cx = df_target[C.x_col].to_numpy(dtype=np.float64).copy()
            cy = df_target[C.y_col].to_numpy(dtype=np.float64).copy()
        elif mode == "pose0" or isinstance(mode, int):
            cx, cy = keypoint_center(df_target, p.pose, mode, who=self.name)
        else:
            raise ValueError(
                f"Unknown center_mode: {mode}. Use 'default', 'xy', 'pose0', or an int pose index."
            )

        # Apply offset
        if p.center_offset_px != 0.0:
            cx[has_heading] += np.cos(angles[has_heading]) * p.center_offset_px
            cy[has_heading] += np.sin(angles[has_heading]) * p.center_offset_px

        return angles, cx, cy

    # --- Per-frame crop ---

    def extract_crop(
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
            pre_crop_size = int(max(crop_w, crop_h) * p.margin_factor)

            pre_crop = safe_crop_with_padding(
                frame,
                (int(cx), int(cy)),
                (pre_crop_size, pre_crop_size),
                pad_value=p.background_color,
            )
            if self._equalizes_before_rotation():
                if p.grayscale:
                    pre_crop = to_gray(pre_crop)
                    n_channels = 1
                pre_crop = apply_clahe(pre_crop, self._clahe())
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

        # Body mask
        if p.body_mask:
            mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
            cv2.ellipse(
                mask,
                (crop_w // 2, crop_h // 2),
                (p.body_mask_length_px // 2, p.body_mask_width_px // 2),
                0,
                0,
                360,
                255,
                -1,
            )
            if crop.ndim == 3:
                crop = np.asarray(
                    cv2.bitwise_and(crop, crop, mask=mask), dtype=crop.dtype
                )
            else:
                crop = np.where(mask > 0, crop, 0).astype(crop.dtype)

        # Grayscale
        if p.grayscale:
            crop = to_gray(crop)

        # CLAHE (one object per thread, reused across frames)
        if p.use_clahe and not self._equalizes_before_rotation():
            crop = apply_clahe(crop, self._clahe())

        return crop

    def _get_output_dir(self, group: str, sequence: str) -> Path:
        base = crop_output_base(self.params.output_root, self._run_root)
        if base is not None:
            return base
        media_root = Path(self._ds.get_root("media"))
        return media_root / "interaction_crops"
