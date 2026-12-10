"""Convert COCO JSON annotations to POLO point-detection labels.

Supports two annotation sources from CVAT (or other COCO-compatible tools):
1. COCO Keypoints with a 1-node skeleton (``point_source="keypoint"``).
2. COCO Instances with bounding boxes (``point_source="bbox_center"``).

POLO label format (per line):
    <class_id> <radius> <x_rel> <y_rel>

All coordinates normalized to [0, 1].  Radius is in pixels.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any, Mapping

from .base import (
    PointDetectionSchema,
    format_polo_label_line,
    normalize_coords,
)
from .emit import existing_images, write_split_tree
from mosaic.core.annotations.split import (
    default_group_key,
    print_split_summary,
    split_filenames,
)


def _load_coco_multi(
    coco_json_path: Path,
    category_names: list[str] | None,
) -> tuple[dict[int, dict], dict[int, list[dict]], list[dict], dict[int, int]]:
    """Load COCO JSON and return lookup structures for one or more categories.

    Returns:
        A tuple ``(images_by_id, anns_by_image_id, categories, cat_id_to_class_id)``:

        - ``images_by_id``: Mapping from image ID to image record.
        - ``anns_by_image_id``: Annotations grouped by image ID, filtered to
          selected categories.
        - ``categories``: Selected COCO categories, in order.
        - ``cat_id_to_class_id``: Mapping from COCO category_id to contiguous
          0-indexed class ID.
    """
    with open(coco_json_path) as f:
        coco = json.load(f)

    all_categories = coco.get("categories", [])
    if not all_categories:
        raise ValueError("COCO JSON has no categories")

    # Select categories
    if category_names is not None:
        selected = []
        for name in category_names:
            matches = [c for c in all_categories if c["name"] == name]
            if not matches:
                available = [c["name"] for c in all_categories]
                raise ValueError(f"Category '{name}' not found. Available: {available}")
            selected.append(matches[0])
    else:
        selected = list(all_categories)

    # Map COCO category IDs to contiguous 0-indexed class IDs
    cat_id_to_class_id = {cat["id"]: idx for idx, cat in enumerate(selected)}
    selected_cat_ids = set(cat_id_to_class_id)

    images_by_id = {img["id"]: img for img in coco.get("images", [])}

    anns_by_image_id: dict[int, list[dict]] = defaultdict(list)
    for ann in coco.get("annotations", []):
        if ann.get("category_id") in selected_cat_ids:
            anns_by_image_id[ann["image_id"]].append(ann)

    return images_by_id, dict(anns_by_image_id), selected, cat_id_to_class_id


def _extract_point(
    ann: dict[str, Any],
    img_w: int,
    img_h: int,
    point_source: str,
) -> tuple[float, float] | None:
    """Extract a single (x_norm, y_norm) point from a COCO annotation.

    Args:
        ann: COCO annotation dict.
        img_w, img_h: Image dimensions for normalization.
        point_source: ``"keypoint"`` -- use first visible keypoint.
            ``"bbox_center"`` -- compute center of annotation bbox.

    Returns:
        The point as ``(x_norm, y_norm)``, or None if no valid point can be extracted.
    """
    if point_source == "keypoint":
        raw_kps = ann.get("keypoints", [])
        n_kps = len(raw_kps) // 3
        for i in range(n_kps):
            x, y, vis = raw_kps[i * 3], raw_kps[i * 3 + 1], raw_kps[i * 3 + 2]
            if vis > 0:
                return normalize_coords(x, y, img_w, img_h)
        return None

    elif point_source == "bbox_center":
        bbox = ann.get("bbox")
        if bbox is None or len(bbox) < 4:
            return None
        bx, by, bw, bh = bbox  # COCO: top-left x, y, width, height (pixels)
        cx = bx + bw / 2.0
        cy = by + bh / 2.0
        return normalize_coords(cx, cy, img_w, img_h)

    else:
        raise ValueError(f"Unknown point_source: {point_source!r}")


def convert_coco_points(
    coco_json_path: str | Path,
    images_dir: str | Path,
    output_dir: str | Path,
    *,
    radii: Mapping[str, float],
    category_names: list[str] | None = None,
    point_source: str = "keypoint",
    split: tuple[float, float, float] = (0.8, 0.15, 0.05),
    symlink_images: bool = True,
    seed: int = 42,
    split_by: str = "image",
    group_key: Callable[[str], str] | None = None,
) -> PointDetectionSchema:
    """Convert COCO JSON to POLO point-detection labels.

    Args:
        coco_json_path: Path to the COCO JSON file (e.g. CVAT COCO Keypoints 1.0
            export).
        images_dir: Directory containing the source images.
        output_dir: Root directory for the POLO dataset output.
        radii: Mapping from **class name** to radius in pixels.  Every category
            being converted must have a radius.  Example: ``{"bee": 30.0}``.
        category_names: Which COCO categories to include.  ``None`` = all categories.
        point_source: ``"keypoint"`` -- extract from COCO keypoints (1-node skeleton).
            ``"bbox_center"`` -- compute center of annotation bounding box.
        split: Fractions of images in (train, valid, test).  Must sum to ~1.0.
        symlink_images: If True, create symlinks to source images; if False, copy them.
        seed: Random seed for train/valid/test assignment.
        split_by: ``"image"`` or ``"group"``. When ``"group"``, all images sharing the
            same group key (e.g. frames from the same video) are kept together in one
            split.
        group_key: Function ``filename -> group_name``.  Only used when
            ``split_by="group"``.  Defaults to splitting on ``__frame``.

    Returns:
        Schema with class names and per-class radii (keyed by class ID).

    Raises:
        ValueError: If a category has no radius, if no annotated image of the JSON
            exists under *images_dir*, or if no annotation yields a point. Nothing is
            written.
    """
    coco_json_path = Path(coco_json_path)
    images_dir = Path(images_dir)
    output_dir = Path(output_dir)

    # Load COCO JSON
    images_by_id, anns_by_image_id, categories, cat_id_to_class_id = _load_coco_multi(
        coco_json_path, category_names
    )

    # Build class name list and per-class-id radii
    class_names = [cat["name"] for cat in categories]
    radii_by_id: dict[int, float] = {}
    for cat in categories:
        name = cat["name"]
        if name not in radii:
            raise ValueError(
                f"Missing radius for category '{name}'. Provide it in the radii dict."
            )
        class_id = cat_id_to_class_id[cat["id"]]
        radii_by_id[class_id] = radii[name]

    schema = PointDetectionSchema(names=class_names, radii=radii_by_id)

    # Usable images exist on disk AND have annotations
    usable = existing_images(
        [
            ((img, anns_by_image_id[img["id"]]), images_dir / img["file_name"])
            for img in images_by_id.values()
            if img["id"] in anns_by_image_id
        ],
        n_images=len(images_by_id),
        source=coco_json_path,
        images_dir=images_dir,
    )

    # Assign to splits
    # The draw is made on the JSON's own file names, directories included, and
    # the tree places each image by its basename.
    drawn, n_train, n_valid = split_filenames(
        [str(image[0]["file_name"]) for image, _ in usable],
        split,
        seed,
        split_by=split_by,
        group_key=group_key,
    )
    split_assignment = {Path(name).name: subset for name, subset in drawn.items()}
    n = len(usable)

    def lines_for(image: tuple[dict[str, Any], list[dict[str, Any]]]) -> list[str]:
        img_record, image_annotations = image
        img_w = int(img_record["width"])
        img_h = int(img_record["height"])
        lines: list[str] = []
        for ann in image_annotations:
            coco_cat_id = ann.get("category_id")
            if coco_cat_id not in cat_id_to_class_id:
                continue
            class_id = cat_id_to_class_id[coco_cat_id]
            radius = radii_by_id[class_id]

            point = _extract_point(ann, img_w, img_h, point_source)
            if point is None:
                continue

            x_rel, y_rel = point
            lines.append(format_polo_label_line(class_id, radius, x_rel, y_rel))
        return lines

    written, skipped = write_split_tree(
        usable,
        output_dir,
        split_assignment,
        lines_for,
        symlink_images=symlink_images,
    )

    print(
        f"[coco_points] Wrote {written} labels to {output_dir}"
        + (f"  (skipped {skipped} with no valid points)" if skipped else "")
    )
    print(f"  Categories: {class_names}, radii: {radii_by_id}")
    print_split_summary(
        drawn,
        n_train,
        n_valid,
        n,
        split_by,
        group_key or default_group_key,
    )

    return schema
