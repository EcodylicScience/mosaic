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
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, final

import cv2
import numpy as np
import pandas as pd
from av.codec.codec import UnknownCodecError
from mosaic.core.pipeline.feature_levels import RelatesLevel
from mosaic_media import MediaProbeError
from mosaic_media.io import FFmpegVideoWriter
from pydantic import Field

from mosaic.core.media.preprocess.appearance import apply_clahe, make_clahe, to_gray
from mosaic.core.pipeline._utils import ResolvedScope
from mosaic.core.pipeline.column_contract import Column, Provides, Requirement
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
    CROP_CENTER_REQUIRES,
    create_video_writer,
    infer_angle_degrees,
    require_pixel_positions,
    safe_crop_with_padding,
)
from mosaic.user_paths import user_path

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset, ResolvedMedia

_CROP_BOTH_INDIVIDUALS_DESCRIPTION = (
    "Crop both individuals of each pair. False keeps only the first "
    "perspective, halving the output."
)

_OUTPUT_ROOT_DESCRIPTION = (
    "Directory the crops are written to. Unset, the crops go to the run "
    "root, or to media/interaction_crops/ when the feature runs outside "
    "run_feature."
)


def color_crop_writer(
    path: Path, width: int, height: int, fps: float
) -> FFmpegVideoWriter | cv2.VideoWriter:
    """Open the writer of a color crop, encoding AV1 on NVENC or else on SVT-AV1.

    The writer's NVENC probe raises ``UnknownCodecError`` on an ffmpeg build
    without ``av1_nvenc``. SVT-AV1 is then asked for. A build that encodes
    neither is written through OpenCV's writer.
    """
    for hwaccel in (True, False):
        try:
            # SVT-AV1 preset 9 is the writer's translation of x264's "fast",
            # the preset named here while the writer encoded H.264.
            return FFmpegVideoWriter(
                path, width, height, fps=fps, hwaccel=hwaccel, av1_preset=9
            )
        except UnknownCodecError:
            continue
        except (RuntimeError, MediaProbeError):
            break
    return create_video_writer(path, fps, (width, height))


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
    """

    category = "media"
    costly_fit = True  # a superseded-run cleanup keeps its runs
    name = "interaction-crop-pipeline"
    version = "0.3"
    parallelizable = True
    scope_dependent = False
    relates: RelatesLevel = "arena-aware"
    accepts_overlap = False  # opens the entry's own video
    consumed_roots: tuple[str, ...] = ("media_raw",)
    emits: EmitsLevel = "pair"
    follows_ids: bool = True
    # ``angle_col`` and the ``heading_points`` keypoints are read where present,
    # and the heading is 0 without them.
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
            tuple[int, int], Declared(CROP_SIZE_DESCRIPTION, unit="px")
        ] = (192, 192)
        pose: Annotated[PoseConfig, Declared(POSE_CONFIG_DESCRIPTION)] = Field(
            default_factory=PoseConfig
        )
        center_mode: Annotated[
            str | int,
            Field(examples=["default", "xy", "pose0"]),
            Declared(CENTER_MODE_DESCRIPTION, keypoint="index"),
        ] = "default"
        center_offset_px: Annotated[
            float, Declared(CENTER_OFFSET_PX_DESCRIPTION, unit="px")
        ] = 0.0
        rotate_to_heading: Annotated[bool, Declared(ROTATE_TO_HEADING_DESCRIPTION)] = (
            True
        )
        heading_points: Annotated[
            tuple[int, int], Declared(HEADING_POINTS_DESCRIPTION, keypoint="index")
        ] = (3, 6)
        margin_factor: Annotated[float, Declared(MARGIN_FACTOR_DESCRIPTION)] = 1.5
        angle_col: Annotated[str | None, Declared(ANGLE_COL_DESCRIPTION)] = None
        interpolation: Annotated[
            int,
            Field(examples=[0, 1, 2, 3, 4]),
            Declared(INTERPOLATION_FLAG_DESCRIPTION),
        ] = 1  # cv2.INTER_LINEAR
        background_color: Annotated[int, Declared(BACKGROUND_COLOR_DESCRIPTION)] = 0
        # Post-processing
        body_mask: Annotated[bool, Declared(BODY_MASK_DESCRIPTION)] = False
        body_mask_length_px: Annotated[
            int, Declared(BODY_MASK_LENGTH_PX_DESCRIPTION, unit="px")
        ] = 96
        body_mask_width_px: Annotated[
            int, Declared(BODY_MASK_WIDTH_PX_DESCRIPTION, unit="px")
        ] = 64
        use_clahe: Annotated[bool, Declared(USE_CLAHE_DESCRIPTION)] = False
        clahe_clip_limit: Annotated[float, Declared(CLAHE_CLIP_LIMIT_DESCRIPTION)] = 2.0
        clahe_tile_grid_size: Annotated[
            int, Declared(CLAHE_TILE_GRID_SIZE_DESCRIPTION)
        ] = 25
        grayscale: Annotated[bool, Declared(GRAYSCALE_DESCRIPTION)] = False
        # Which individuals in the pair to crop
        crop_both_individuals: Annotated[
            bool, Declared(_CROP_BOTH_INDIVIDUALS_DESCRIPTION)
        ] = True
        # Output
        output_fps: Annotated[
            float | None, Declared(OUTPUT_FPS_DESCRIPTION, unit="fps")
        ] = None
        output_root: Annotated[str | None, Declared(_OUTPUT_ROOT_DESCRIPTION)] = None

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
            clahe = make_clahe(
                self.params.clahe_clip_limit, self.params.clahe_tile_grid_size
            )
            self._clahes.clahe = clahe
        return clahe

    # --- Dataset hooks ---

    def bind_dataset(self, ds: Dataset) -> None:
        self._ds = ds

    def set_scope(self, scope: ResolvedScope) -> None:
        self._scope = scope

    # --- State (stateless) ---

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        self._run_root = run_root
        return True

    def check_output(self, meta, run_root) -> bool:
        """Deep cache-hit validation for this non-idempotent feature.

        The parquet alone is insufficient: each row references an .mp4 side-car
        (``video_path``) in the output dir. Returns True only if the parquet
        reads cleanly AND every referenced mp4 exists. ``run_root`` is unused;
        the output dir is resolved via ``_get_output_dir`` to match ``apply``.
        """
        try:
            df = pd.read_parquet(meta.out_path)
        except Exception:
            return False
        if df.empty:
            return True  # no clips for this sequence -> nothing to verify
        if "video_path" not in df.columns:
            return False  # non-empty but structurally wrong -> recompute
        out_dir = self._get_output_dir(meta.group, meta.sequence)
        for name in df["video_path"].astype(str):
            if not (out_dir / name).exists():
                return False
        return True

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
        require_pixel_positions(
            ds,
            group,
            sequence,
            self.name,
            schema=self._scope.tracks_schemas.get((group, sequence)),
        )

        # Resolve video
        resolved = ds.resolve_media(group, sequence)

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
        angles, centers_x, centers_y = self._precompute_geometry(
            df_target, angle_is_degrees
        )
        frame_indices = df_target[C.frame_col].to_numpy(dtype=int)
        frame_set = set(frame_indices.tolist())
        frame_to_geom_idx = {int(f): i for i, f in enumerate(frame_indices)}

        # FFmpegVideoWriter supports NVENC GPU encoding for BGR output;
        # grayscale requires cv2.VideoWriter (FFmpeg writer expects BGR24)
        if not p.grayscale:
            writer = color_crop_writer(video_out, crop_w, crop_h, output_fps)
        else:
            codec = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(
                str(video_out),
                codec,
                float(output_fps),
                (crop_w, crop_h),
                isColor=False,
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
            if isinstance(writer, cv2.VideoWriter):
                writer.release()
            else:
                writer.close()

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

    def _precompute_geometry(
        self, df_target: pd.DataFrame, angle_is_degrees: bool
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute angles and centers for all frames as numpy arrays."""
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
            # A centroid-only tracker reports no body axis. Leave the angles at
            # zero, which is "unrotated" -- the crop is still centred correctly,
            # it just is not turned to face +x. Set `angle_col` to use a measured
            # heading where the table carries one.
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

        # Apply offset
        if p.center_offset_px != 0.0:
            finite_a = np.isfinite(angles)
            cx[finite_a] += np.cos(angles[finite_a]) * p.center_offset_px
            cy[finite_a] += np.sin(angles[finite_a]) * p.center_offset_px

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
        if p.use_clahe:
            crop = apply_clahe(crop, self._clahe())

        return crop

    def _get_output_dir(self, group: str, sequence: str) -> Path:
        if self.params.output_root:
            return user_path(self.params.output_root)
        if self._run_root is not None:
            return self._run_root
        media_root = Path(self._ds.get_root("media"))
        return media_root / "interaction_crops"
