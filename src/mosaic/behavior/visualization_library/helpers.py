"""Shared visualization utilities.

This module contains helper functions used across visualization modules:
- Geometry utilities (pose extraction, bounding boxes, centroids)
- Color utilities (palettes, color assignment)
- Video I/O utilities (capture, writer, scaling)
- Cropping utilities (safe crop with padding, rotation)
"""

from __future__ import annotations
import hashlib
import math
import warnings
from collections.abc import Callable, Hashable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from numbers import Integral, Real
from pathlib import Path
from typing import TYPE_CHECKING, Tuple, Any, Final, Literal, Optional, Dict, overload
import numpy as np
import numpy.typing as npt
import pandas as pd
import cv2

from mosaic.core.pipeline.manifest import tracks_variants_read
from mosaic.core.pipeline.track_space import require_pixel_positions
from mosaic.core.pipeline.tracks_index import prefer_known_rows, tracks_rows
from mosaic.core.pipeline.column_contract import AnyOf, Column, Requirement, Template
from mosaic.core.pipeline.parquet_reader import (
    ParquetUnreadable,
    read_distinct,
    read_footer,
)
from mosaic.core.pipeline.types import COLUMNS, PoseConfig
from mosaic.core.pose_columns import keypoint_suffixes, resolve_keypoint_pairs
from mosaic.user_paths import user_path

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.core.pipeline._utils import ResolvedScope


CROP_CENTER_REQUIRES: Final[tuple[Requirement, ...]] = (
    Column(COLUMNS.seq_col),
    AnyOf((Template("{pose.x_prefix}", family=True), Column(COLUMNS.x_col))),
    AnyOf((Template("{pose.y_prefix}", family=True), Column(COLUMNS.y_col))),
)
"""The columns that the crop features read to find a video and center a crop.

The sequence names the entry's video. The group is read where present, and a
dataset without groups names its videos with an empty one. ``default`` averages
the pose keypoints and falls back to the body center, ``xy`` reads the body
center, and a pose index reads one keypoint. Every mode therefore reads a
keypoint or the body center on each axis.
"""


# =============================================================================
# Parameter Merging (follows feature_library pattern)
# =============================================================================


def _merge_params(
    overrides: Optional[Dict[str, Any]], defaults: Dict[str, Any]
) -> Dict[str, Any]:
    """Merge user overrides with defaults. None values in overrides use defaults."""
    if not overrides:
        return dict(defaults)
    out = dict(defaults)
    out.update({k: v for k, v in overrides.items() if v is not None})
    return out


# =============================================================================
# Color Palettes
# =============================================================================


def _bgr(hex_color: str) -> Tuple[int, int, int]:
    """The ``(B, G, R)`` tuple of an ``#rrggbb`` color.

    Frames are drawn in BGR, so a palette written the way a designer reads it,
    as RGB, is converted once here and never again.
    """
    red, green, blue = (int(hex_color[k : k + 2], 16) for k in (1, 3, 5))
    return (blue, green, red)


ID_PALETTE: Final[list[Tuple[int, int, int]]] = [
    _bgr(color)
    for color in (
        "#e63946",
        "#1d3557",
        "#457b9d",
        "#a8dadc",
        "#f08080",
        "#ffc300",
        "#581845",
        "#006d77",
        "#90be6d",
        "#43aa8b",
    )
]
"""Colors for individuals, in BGR order."""

LABEL_PALETTE: Final[list[Tuple[int, int, int]]] = [
    _bgr(color)
    for color in (
        "#e6194b",
        "#3cb44b",
        "#ffe119",
        "#4363d8",
        "#f58231",
        "#911eb4",
        "#42d4f4",
        "#f032e6",
        "#bfef45",
        "#fabed4",
        "#469990",
        "#dcbeff",
        "#9a6324",
        "#fffac8",
        "#800000",
        "#aaffc3",
        "#808000",
        "#ffd8b1",
        "#000075",
        "#ff1493",
        "#20b2aa",
        "#daa520",
        "#6a5acd",
        "#a0522d",
    )
]
"""Colors for label values, in BGR order. Twenty-four, none of them a gray."""

UNLABELED_COLOR: Final[Tuple[int, int, int]] = (128, 128, 128)
"""Drawn for an individual that has no value of the input the colors follow."""


def _palette_index(value: Any, palette_size: int) -> int:
    """Stable palette slot for *value*, identical in every process.

    ``hash()`` on a ``str`` is salted by ``PYTHONHASHSEED``, so the obvious
    spelling of this gave one id a different color on every run -- two renders of
    the same tracks disagreeing about which animal is which. A digest has no
    per-process salt, so a sequence renders the same way today, tomorrow, and on
    someone else's machine.
    """
    digest = hashlib.blake2b(str(value).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") % palette_size


def _whole_number(value: Any) -> Optional[int]:
    """*value* as an ``int`` when it is a whole number, else ``None``."""
    if isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real) and float(value).is_integer():
        return int(float(value))
    return None


def _is_missing(value: Hashable) -> bool:
    """Whether *value* is ``None``, NaN, ``pd.NA`` or ``pd.NaT``."""
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    return isinstance(value, Real) and math.isnan(float(value))


def label_slots(values: Iterable[Any]) -> Dict[Any, int]:
    """The palette slot of each distinct label value of a run.

    When every value is a whole number from 0 to one less than the palette's
    length, value ``k`` takes slot ``k``, so a clustering's cluster ``k`` is
    always the same color. Otherwise a value's slot is its rank among the sorted
    distinct values. Computed over every entry of a run, the slots give a label
    one color in every video and in every process.

    Args:
        values: The label values, repeats allowed. A null or unhashable value is
            ignored.

    Returns:
        The slot of each distinct value, in ``[0, len(values))`` and not yet
        reduced modulo the palette.

    Warns:
        UserWarning: There are more distinct values than palette colors, so
            some values share a color.
    """
    distinct: set[Any] = {
        v for v in values if isinstance(v, Hashable) and not _is_missing(v)
    }
    wholes = {value: _whole_number(value) for value in distinct}
    if all(k is not None and 0 <= k < len(LABEL_PALETTE) for k in wholes.values()):
        return {value: int(k) for value, k in wholes.items() if k is not None}
    ordered: list[Any]
    try:
        ordered = sorted(distinct)
    except TypeError:
        ordered = sorted(distinct, key=str)
    if len(ordered) > len(LABEL_PALETTE):
        warnings.warn(
            f"[overlay] {len(ordered)} distinct label values but the palette has "
            f"{len(LABEL_PALETTE)} colors; some values share a color.",
            UserWarning,
            stacklevel=2,
        )
    return {value: rank for rank, value in enumerate(ordered)}


def color_for_id(id_val: Any) -> Tuple[int, int, int]:
    """Stable per-ID color, in BGR order."""
    return ID_PALETTE[_palette_index(id_val, len(ID_PALETTE))]


def color_for_label(
    label_val: Any, slots: Optional[Mapping[Any, int]] = None
) -> Tuple[int, int, int]:
    """Stable per-label color, in BGR order.

    Args:
        label_val: The label value.
        slots: The run's :func:`label_slots`. A value that *slots* names takes
            its slot.

    Returns:
        The color of the value's slot. Without one, a whole number inside the
        palette takes its own slot and any other value a slot from a digest.
    """
    if slots is not None and isinstance(label_val, Hashable) and label_val in slots:
        return LABEL_PALETTE[slots[label_val] % len(LABEL_PALETTE)]
    whole = _whole_number(label_val)
    if whole is not None and 0 <= whole < len(LABEL_PALETTE):
        return LABEL_PALETTE[whole]
    return LABEL_PALETTE[_palette_index(label_val, len(LABEL_PALETTE))]


def matching_feature(name: Optional[str], features: Iterable[str]) -> Optional[str]:
    """The feature of *features* that *name* names, without regard to case."""
    wanted = (name or "").strip().lower()
    if not wanted:
        return None
    return next((feature for feature in features if feature.lower() == wanted), None)


# =============================================================================
# Geometry Utilities
# =============================================================================


def _extract_pose_points(
    row: pd.Series, pose_pairs: list[Tuple[str, str]]
) -> list[Tuple[float, float]]:
    """Extract list of (x, y) coordinates from a DataFrame row."""
    pts = []
    for x_col, y_col in pose_pairs:
        x = row.get(x_col)
        y = row.get(y_col)
        if x is None or y is None:
            continue
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        pts.append((float(x), float(y)))
    return pts


def _compute_bbox(
    points: list[Tuple[float, float]],
) -> Tuple[float, float, float, float]:
    """Compute axis-aligned bounding box from point list."""
    xs = [p[0] for p in points if np.isfinite(p[0])]
    ys = [p[1] for p in points if np.isfinite(p[1])]
    if not xs or not ys:
        return (np.nan, np.nan, np.nan, np.nan)
    return (min(xs), min(ys), max(xs), max(ys))


def _extract_centroid(
    row: pd.Series, candidates: list[Tuple[str, str]]
) -> Optional[Tuple[float, float]]:
    """Find first valid centroid from candidate (x, y) column pairs."""
    for x_col, y_col in candidates:
        x = row.get(x_col)
        y = row.get(y_col)
        if x is not None and y is not None and np.isfinite(x) and np.isfinite(y):
            return (float(x), float(y))
    return None


# =============================================================================
# Video I/O Utilities
# =============================================================================


@overload
def crop_output_base(output_root: str | None, run_root: Path) -> Path: ...


@overload
def crop_output_base(output_root: str | None, run_root: Path | None) -> Path | None: ...


def crop_output_base(output_root: str | None, run_root: Path | None) -> Path | None:
    """The directory a crop feature writes under and its table's paths are relative to.

    Args:
        output_root: The feature's ``output_root`` param.
        run_root: The root that holds the entry's parquet, or ``None`` when the
            feature was not bound to a run.

    Returns:
        *output_root* as a user path when set, else *run_root*.
    """
    return user_path(output_root) if output_root else run_root


_STAT_THREADS: Final = 8
"""The threads that check a table's named paths. A stat on network storage waits
on a round trip, so eight at once cut the wait of a table naming thousands of
files by about a factor of ten."""


def _is_kind(named: tuple[Path, Literal["file", "dir"]]) -> bool:
    """Whether the path of *named* is a file or a directory, as its kind says."""
    path, kind = named
    return path.is_file() if kind == "file" else path.is_dir()


def named_files_exist(
    out_path: Path,
    base: Path,
    columns: Mapping[str, Literal["file", "dir"]],
) -> bool:
    """Whether every file an output table names still exists.

    Reads only the named columns of the parquet at *out_path*. A value that is
    not null names a path relative to *base*, which must be a file or a
    directory as its column declares. A path that many rows name is checked
    once.

    Args:
        out_path: The entry's output parquet.
        base: The directory the named paths are relative to.
        columns: Each column that names paths, mapped to ``"file"`` or
            ``"dir"``.

    Returns:
        ``True`` for a table with no rows. ``False`` for a table that cannot be
        read, a table with rows that lacks a column, and a table that names a
        path that is missing or of the other kind.
    """
    try:
        footer = read_footer(out_path)
        if footer.n_rows == 0:
            return True
        names = list(columns)
        if not set(names) <= {column.name for column in footer.columns}:
            return False
        distinct = read_distinct(out_path, names)
    except ParquetUnreadable:
        return False
    wanted = [
        (base / str(value), kind)
        for named, kind in zip(distinct, columns.values(), strict=True)
        for value in named - {None}
    ]
    with ThreadPoolExecutor(max_workers=_STAT_THREADS) as pool:
        return all(pool.map(_is_kind, wanted))


def _scaled_size(base_size: Tuple[int, int], downscale: float) -> Tuple[int, int]:
    """Compute resized dimensions with downscale factor."""
    w, h = base_size
    if downscale and downscale > 0 and downscale != 1.0:
        return (max(1, int(w * downscale)), max(1, int(h * downscale)))
    return base_size


def create_video_writer(
    path: Path | str,
    fps: float,
    frame_size: Tuple[int, int],
    fourcc: str = "mp4v",
    *,
    is_color: bool = True,
) -> cv2.VideoWriter:
    """Create a VideoWriter with standard settings.

    Args:
        path: Output file path
        fps: Frames per second
        frame_size: Frame dimensions
        fourcc: Four-character codec code (default "mp4v")
        is_color: False to write single-channel frames

    Returns:
        Opened video writer. Caller is responsible for calling .release()

    Raises:
        RuntimeError: If OpenCV cannot open a writer for *fourcc*.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    codec = cv2.VideoWriter_fourcc(*fourcc)
    writer = cv2.VideoWriter(str(path), codec, float(fps), frame_size, is_color)
    if not writer.isOpened():
        raise RuntimeError(
            f"OpenCV cannot open a {fourcc} VideoWriter for: {path}. "
            "A crop is written in one codec on every host."
        )
    return writer


# =============================================================================
# Label/Data Lookup Utilities
# =============================================================================


def _lookup_label_series(per_id_map: dict, id_val: Any) -> Optional[pd.Series]:
    """Flexible lookup with fallback: exact match -> str(id_val) -> int(id_val) -> None."""
    if id_val in per_id_map:
        return per_id_map[id_val]
    candidates = []
    if id_val is not None:
        candidates.append(str(id_val))
        try:
            candidates.append(int(id_val))
        except Exception:
            pass
    for cand in candidates:
        if cand in per_id_map:
            return per_id_map[cand]
    for fallback in (None, "", "none"):
        if fallback in per_id_map:
            return per_id_map[fallback]
    return None


def remap_label_value(value: object, mapping: Mapping[object, object]) -> object:
    """Look a label value up in a rename map, by the value and by its text.

    A map declared on ``Params`` is JSON-native and so keyed by strings, while a
    label read out of a parquet column is whatever that column holds -- an int
    under ``label_id``, ``prediction``, ``cluster`` and ``state``. Matching both
    spellings lets one map serve a params run and a direct call. A value that
    matches neither is returned unchanged.
    """
    try:
        if value in mapping:
            return mapping[value]
    except TypeError:
        # An unhashable label (the list a pair feature collects) keys nothing.
        return value
    text = str(value)
    return mapping[text] if text in mapping else value


def label_renamer(mapping: Mapping[object, object]) -> Callable[[object], object]:
    """A one-argument rename over *mapping*, for ``Series.map``.

    Binding the map here rather than in a lambda at the call site keeps the
    rename usable inside a loop over several feature maps: each renamer closes
    over the map it was built from.
    """

    def rename(value: object) -> object:
        return remap_label_value(value, mapping)

    return rename


def _scalar_from_series(value: Any) -> Any:
    """Extract scalar from pd.Series or return as-is."""
    if isinstance(value, pd.Series):
        if value.empty:
            return None
        return value.iloc[-1]
    return value


def _format_label_text(value: Any) -> str:
    """Format value(s) for text overlay."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return " | ".join(_format_label_text(v) for v in value)
    try:
        return f"{value}"
    except Exception:
        return str(value)


# =============================================================================
# Cropping Utilities (NEW for egocentric crop)
# =============================================================================


def safe_crop_with_padding(
    image: np.ndarray,
    center: Tuple[int, int],
    crop_size: Tuple[int, int],
    pad_value: int = 0,
) -> np.ndarray:
    """Extract a crop centered at (cx, cy), padding if out of bounds.

    Args:
        image: Source image (H, W, C) or (H, W)
        center: Center point in pixel coordinates
        crop_size: Size of output crop
        pad_value: Padding color (0=black, 255=white)

    Returns:
        Cropped image of size (height, width, C) or (height, width)
    """
    cx, cy = int(center[0]), int(center[1])
    crop_w, crop_h = crop_size
    h, w = image.shape[:2]

    # Compute source region
    x0 = cx - crop_w // 2
    y0 = cy - crop_h // 2
    x1 = x0 + crop_w
    y1 = y0 + crop_h

    # Compute valid source region (clamped to image bounds)
    src_x0 = max(0, x0)
    src_y0 = max(0, y0)
    src_x1 = min(w, x1)
    src_y1 = min(h, y1)

    # Compute destination region in output crop
    dst_x0 = src_x0 - x0
    dst_y0 = src_y0 - y0
    dst_x1 = dst_x0 + (src_x1 - src_x0)
    dst_y1 = dst_y0 + (src_y1 - src_y0)

    # Create output with padding
    if image.ndim == 3:
        crop = np.full((crop_h, crop_w, image.shape[2]), pad_value, dtype=image.dtype)
    else:
        crop = np.full((crop_h, crop_w), pad_value, dtype=image.dtype)

    # Copy valid region
    if src_x1 > src_x0 and src_y1 > src_y0:
        crop[dst_y0:dst_y1, dst_x0:dst_x1] = image[src_y0:src_y1, src_x0:src_x1]

    return crop


def keypoint_heading_angles(
    df: pd.DataFrame,
    pose: PoseConfig,
    heading_points: tuple[int, int],
    *,
    who: str,
) -> np.ndarray:
    """The heading of each row, from the tail keypoint toward the neck.

    Args:
        df: The tracks rows of one individual.
        pose: The column prefixes of the keypoints.
        heading_points: The ``(neck, tail)`` keypoint indices, each the number
            in its column name.
        who: The feature, for the message.

    Returns:
        The angle of each row in radians, 0 facing +x, and NaN where a
        coordinate is not finite (:func:`fill_missing_headings` fills those). A
        table with no keypoint columns at all has no body axis, so every angle
        is 0 and the crop is unrotated.

    Raises:
        ValueError: When the table carries keypoint columns and no complete
            pair for the neck or the tail.
    """
    angles = np.zeros(len(df), dtype=np.float64)
    if not keypoint_suffixes(df.columns, pose.x_prefix):
        return angles
    (neck_x, neck_y), (tail_x, tail_y) = resolve_keypoint_pairs(
        list(heading_points),
        df.columns,
        who=f"{who} heading_points",
        x_prefix=pose.x_prefix,
        y_prefix=pose.y_prefix,
    )
    nx = df[neck_x].to_numpy(dtype=np.float64)
    ny = df[neck_y].to_numpy(dtype=np.float64)
    tx = df[tail_x].to_numpy(dtype=np.float64)
    ty = df[tail_y].to_numpy(dtype=np.float64)
    valid = np.isfinite(nx) & np.isfinite(ny) & np.isfinite(tx) & np.isfinite(ty)
    angles[~valid] = np.nan
    angles[valid] = np.arctan2(ny[valid] - ty[valid], nx[valid] - tx[valid])
    return angles


def fill_missing_headings(
    angles: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    """Give each row without a heading the heading of the nearest row with one.

    A crop is turned by its row's heading and moved along it by the center
    offset. A row whose heading is missing takes its nearest neighbor's, the
    earlier one on a tie, so the crop keeps facing the way the animal faced and
    is not cut unrotated beside it.

    Args:
        angles: The heading of each row in radians, NaN where it is missing, in
            frame order.

    Returns:
        The filled headings, and whether each row has one. Only when no row has
        a heading is a row left without one: its heading is then 0, so the crop
        is unrotated, and the center offset is not applied.
    """
    n = len(angles)
    finite = np.isfinite(angles)
    if finite.all():
        return angles, finite
    if not finite.any():
        return np.zeros(n, dtype=np.float64), finite
    known = np.flatnonzero(finite)
    rows = np.arange(n)
    after = np.searchsorted(known, rows)
    left = known[np.clip(after - 1, 0, len(known) - 1)]
    right = known[np.clip(after, 0, len(known) - 1)]
    nearest = np.where(np.abs(rows - left) <= np.abs(right - rows), left, right)
    return angles[nearest].astype(np.float64), np.ones(n, dtype=bool)


def keypoint_center(
    df: pd.DataFrame, pose: PoseConfig, center_mode: int | str, *, who: str
) -> tuple[np.ndarray, np.ndarray]:
    """The position of one keypoint on each row, as new arrays.

    Args:
        df: The tracks rows of one individual.
        pose: The column prefixes of the keypoints.
        center_mode: The ``center_mode`` the user set: ``"pose0"`` for keypoint
            0, or the keypoint, the number in its column name.
        who: The feature, for the message.

    Returns:
        The x and the y of the keypoint on each row.

    Raises:
        ValueError: When the table has no complete pair for the keypoint.
    """
    index = 0 if center_mode == "pose0" else int(center_mode)
    if not keypoint_suffixes(df.columns, pose.x_prefix):
        msg = (
            f"{who} center_mode={center_mode!r} reads a keypoint and this table carries no "
            f"{pose.x_prefix}* column. A centroid-only tracker reports no "
            "keypoints, so name a center it does report: center_mode='xy' reads "
            "X/Y directly, and center_mode='default' falls back to it."
        )
        raise ValueError(msg)
    [(x_column, y_column)] = resolve_keypoint_pairs(
        [index],
        df.columns,
        who=f"{who} center_mode",
        x_prefix=pose.x_prefix,
        y_prefix=pose.y_prefix,
    )
    return (
        df[x_column].to_numpy(dtype=np.float64).copy(),
        df[y_column].to_numpy(dtype=np.float64).copy(),
    )


def infer_angle_degrees(angle_series: pd.Series) -> bool:
    """Infer whether angle values are in degrees or radians.

    Args:
        angle_series: Series of angle values

    Returns:
        True if angles appear to be in degrees, False if radians
    """
    # Filter to finite values
    valid = angle_series.dropna()
    valid = valid[np.isfinite(valid)]
    if valid.empty:
        return False  # Default to radians if no data

    abs_max = np.abs(valid).max()
    # If max absolute value > 2*pi, likely degrees
    return abs_max > 2 * np.pi


def require_pixel_inputs(
    ds: Dataset, group: str, sequence: str, who: str, scope: ResolvedScope
) -> None:
    """Refuse an entry whose inputs hold coordinates that are not image pixels.

    A ``tracks`` input names the schema of its table. A run over feature results
    alone asks the tables of the variants that the runs behind them read, since an
    entry holds a variant for each camera that tracked it.

    Raises:
        ValueError: As :func:`require_pixel_positions` raises it.
    """
    schema = scope.tracks_schemas.get((group, sequence))
    if schema is not None:
        require_pixel_positions(ds, group, sequence, who, schema=schema)
        return
    behind = tracks_variants_read(ds, scope.tracks_variants, scope.feature_inputs)
    rows = tracks_rows(ds)
    mine = rows[
        (rows["group"].astype(str) == group)
        & (rows["sequence"].astype(str) == sequence)
        & rows["run_id"].astype(str).isin(behind or ())
    ]
    holding = sorted({str(run_id) for run_id in prefer_known_rows(ds, mine)["run_id"]})
    for variant in holding or [None]:
        require_pixel_positions(ds, group, sequence, who, tracks_run_id=variant)
