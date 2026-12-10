"""Convert Lightning Pose CSV output to YOLO pose format.

Lightning Pose CSVs use a DeepLabCut-style multi-header format:
    Row 0: scorer (e.g. "heatmap_mhcrnn_tracker")
    Row 1: bodypart names (e.g. "nose", "left_ear", ...)
    Row 2: coordinate type ("x", "y", "likelihood")
    Row 3+: frame_index, then triplets of (x, y, likelihood) per keypoint

This converter reads pre-extracted frames (from ``mosaic.tracking.extract_frames``)
and produces YOLO pose label files for the frame indices present in the extraction
manifest, avoiding redundant video decoding.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from mosaic.core.annotations import KeypointSchema
from mosaic.core.annotations.bbox import keypoints_to_bbox

from .base import (
    format_yolo_pose_line,
    normalize_coords,
)
from .emit import no_training_labels, write_split_tree
from mosaic.core.annotations.split import (
    default_group_key,
    print_split_summary,
    split_filenames,
)

# Default 27-keypoint mouse schema from Lightning Pose
MOUSE_LP_27 = KeypointSchema(
    names=(
        "nose",
        "left_ear",
        "right_ear",
        "left_ear_tip",
        "right_ear_tip",
        "left_eye",
        "right_eye",
        "neck",
        "mid_back",
        "mouse_center",
        "mid_backend",
        "mid_backend2",
        "mid_backend3",
        "tail_base",
        "tail1",
        "tail2",
        "tail3",
        "tail4",
        "tail5",
        "left_shoulder",
        "left_midside",
        "left_hip",
        "right_shoulder",
        "right_midside",
        "right_hip",
        "tail_end",
        "head_midpoint",
    ),
    skeleton=(
        # Head
        (0, 26),
        (26, 5),
        (26, 6),
        (1, 3),
        (2, 4),
        # Spine
        (0, 7),
        (7, 8),
        (8, 9),
        (9, 10),
        (10, 11),
        (11, 12),
        (12, 13),
        # Tail
        (13, 14),
        (14, 15),
        (15, 16),
        (16, 17),
        (17, 18),
        (18, 25),
        # Left side
        (7, 19),
        (19, 20),
        (20, 21),
        # Right side
        (7, 22),
        (22, 23),
        (23, 24),
    ),
)


def _extract_keypoints_for_frame(
    df: pd.DataFrame,
    frame_idx: int,
    selected_bodyparts: list[str],
    img_w: int,
    img_h: int,
    confidence_threshold: float,
    bbox_margin: float,
    class_id: int,
) -> str | None:
    """Extract keypoints for a single frame and return a YOLO pose label line.

    Returns None if the frame is not in the CSV or the bounding box is
    degenerate (all keypoints invalid).
    """
    if frame_idx not in df.index:
        return None

    row = df.loc[frame_idx]
    n_kps = len(selected_bodyparts)
    kps_xy = np.zeros((n_kps, 2), dtype=np.float64)
    kps_conf = np.zeros(n_kps, dtype=np.float64)

    for i, bp in enumerate(selected_bodyparts):
        kps_xy[i, 0] = row[(bp, "x")]
        kps_xy[i, 1] = row[(bp, "y")]
        kps_conf[i] = row[(bp, "likelihood")]

    bbox = keypoints_to_bbox(kps_xy, img_w, img_h, margin=bbox_margin)
    if bbox[2] <= 0 or bbox[3] <= 0:
        return None

    kps_xyv = []
    n_visible = 0
    for i in range(n_kps):
        nx, ny = normalize_coords(kps_xy[i, 0], kps_xy[i, 1], img_w, img_h)
        vis = 2 if kps_conf[i] >= confidence_threshold else 0
        n_visible += vis > 0
        kps_xyv.append((nx, ny, vis))

    # Skip frames where no keypoints pass the confidence threshold —
    # the bbox is unreliable when computed from low-confidence coordinates.
    if n_visible == 0:
        return None

    return format_yolo_pose_line(class_id, bbox, kps_xyv)


def convert_lightning_pose(
    csv_path: str | Path,
    extracted_frames: list[dict[str, Any]],
    output_dir: str | Path,
    *,
    img_w: int,
    img_h: int,
    keypoint_indices: Sequence[int] | None = None,
    confidence_threshold: float = 0.5,
    split: tuple[float, float, float] = (0.8, 0.15, 0.05),
    class_id: int = 0,
    bbox_margin: float = 0.1,
    symlink_images: bool = True,
    seed: int = 42,
    split_by: str = "image",
    group_key: Callable[[str], str] | None = None,
) -> KeypointSchema:
    """Convert LP CSV to YOLO pose labels using pre-extracted frames.

    Instead of re-decoding the video, this function takes the frame records
    produced by ``mosaic.tracking.extract_frames`` (via the manifest's
    ``files`` list or ``FrameExtractionResult.files``).  For each frame
    that has a matching row in the LP CSV it writes a YOLO pose label and
    symlinks (or copies) the already-extracted image into the YOLO dataset
    tree.

    Args:
        csv_path: Lightning Pose CSV file.
        extracted_frames: Each dict must have ``"frame_index"`` (int) and ``"path"``
            (str) keys, plus ``"width"`` and ``"height"`` (optional — falls back to
            *img_w* / *img_h*).  This is the ``files`` field from a
            ``FrameExtractionResult`` or ``load_extraction_manifest()``.
        output_dir: Root directory for the YOLO dataset output.
        img_w, img_h: Image dimensions (from ``video_meta`` in the manifest).
        keypoint_indices: Indices into the CSV's bodypart list to include.  None = all.
        confidence_threshold: Minimum likelihood to mark a keypoint as visible (vis=2).
            Below this threshold the keypoint is marked invisible (vis=0).
        split: Fractions of frames in (train, valid, test).  Must sum to ~1.0.
        class_id: YOLO class ID for the animal (typically 0).
        bbox_margin: Fractional margin around keypoints for bounding box.
        symlink_images: If True (default), create symlinks to the original extracted
            frame images.  If False, copy them.
        seed: Random seed for train/valid/test assignment.
        split_by: ``"image"`` or ``"group"``. When ``"group"``, all frames sharing the
            same group key are kept together in one split.  Note: Lightning Pose data is
            typically single-video, so grouping has limited effect here.
        group_key: Function ``filename -> group_name``.  Only used when
            ``split_by="group"``.  Defaults to splitting on ``__frame``.

    Returns:
        The keypoint schema used (reflects any subsetting via *keypoint_indices*).

    Raises:
        ValueError: If no frame record has a row in the CSV, if two records share a
            frame index, or if no frame yields a label because no keypoint reaches
            *confidence_threshold* or the box is degenerate. Nothing is written.
    """
    csv_path = Path(csv_path)
    output_dir = Path(output_dir)

    # Deferred: importing the parser runs the track converter package, which
    # registers every converter and loads pyarrow.
    from mosaic.core.track_library.deeplabcut_table import (
        first_level_names,
        read_deeplabcut_table,
    )

    df = read_deeplabcut_table(csv_path)
    all_bodyparts = first_level_names(df)
    if keypoint_indices is not None:
        selected_bodyparts = [all_bodyparts[i] for i in keypoint_indices]
    else:
        selected_bodyparts = all_bodyparts
        keypoint_indices = list(range(len(all_bodyparts)))

    # The default skeleton describes one particular 27-keypoint mouse layout, so
    # it is only meaningful when the CSV is that layout. Claiming it otherwise
    # would draw edges between whatever keypoints happened to land at those
    # indices.
    #
    # The condition used to be ``keypoint_indices is None``, tested after the
    # branch above had already assigned it, so it was never true and every set
    # this converter produced carried an empty skeleton.
    if tuple(all_bodyparts) == MOUSE_LP_27.names:
        schema = MOUSE_LP_27.subset(keypoint_indices)
    else:
        schema = KeypointSchema(names=tuple(selected_bodyparts))

    # Filter to frames present in both the extraction manifest and the CSV
    csv_frame_set = set(df.index.values)
    usable_records = [
        rec for rec in extracted_frames if int(rec["frame_index"]) in csv_frame_set
    ]
    if not usable_records:
        shown = ", ".join(str(int(rec["frame_index"])) for rec in extracted_frames[:3])
        raise no_training_labels(
            f"none of the {len(extracted_frames)} frame records has a row in "
            f"{csv_path}. First frame indices without a row: {shown}."
        )

    # Assign frames to splits (use path basenames as filenames for grouping)
    frame_filenames = [Path(rec["path"]).name for rec in usable_records]
    filename_assignment, n_train, n_valid = split_filenames(
        frame_filenames,
        split,
        seed,
        split_by=split_by,
        group_key=group_key,
    )
    n = len(usable_records)

    def placed_name(rec: dict[str, Any], source: Path) -> str:
        return f"frame_{int(rec['frame_index']):08d}{source.suffix}"

    # Placed images are named by frame index, so that is what the split is keyed by.
    split_assignment = {
        placed_name(rec, Path(rec["path"])): filename_assignment[fname]
        for rec, fname in zip(usable_records, frame_filenames)
    }

    def lines_for(rec: dict[str, Any]) -> list[str]:
        line = _extract_keypoints_for_frame(
            df,
            int(rec["frame_index"]),
            selected_bodyparts,
            int(rec.get("width", img_w)),
            int(rec.get("height", img_h)),
            confidence_threshold,
            bbox_margin,
            class_id,
        )
        return [] if line is None else [line]

    written, skipped = write_split_tree(
        [(rec, Path(rec["path"])) for rec in usable_records],
        output_dir,
        split_assignment,
        lines_for,
        symlink_images=symlink_images,
        name_of=placed_name,
    )

    print(
        f"[lightning_pose] Wrote {written} labels to {output_dir}"
        + (f"  (skipped {skipped} degenerate)" if skipped else "")
    )
    print(
        f"  Keypoints: {len(selected_bodyparts)} ({', '.join(selected_bodyparts[:5])}...)"
    )
    print_split_summary(
        filename_assignment,
        n_train,
        n_valid,
        n,
        split_by,
        group_key or default_group_key,
    )

    return schema
