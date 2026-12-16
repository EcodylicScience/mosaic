"""Convert CVAT XML point annotations to YOLO pose or POLO point format.

CVAT for Images 1.1 XML structure::

    <annotations>
      <image name="filename.png" width="1920" height="646">
        <points label="thorax" points="416.51,173.86" ...>
          <attribute name="class">UnmarkedBee</attribute>
        </points>
      </image>
    </annotations>

Two converters:
- ``convert_cvat_points`` → YOLO pose format (bbox + single keypoint)
- ``convert_cvat_points_polo`` → POLO point format (class, radius, x, y)

The class is determined by an optional attribute (e.g. ``class``) on each
point; when absent, all annotations receive class ID 0.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path
from typing import Mapping, Sequence


import dataclasses

from mosaic.core.annotations import AnnotationFrame, Bbox, KeypointSchema
from mosaic.core.annotations.readers import read_cvat_points
from mosaic.core.annotations.split import (
    default_group_key,
    print_split_summary,
    split_filenames,
)

from .emit import (
    existing_images,
    usable_frames,
    with_progress,
    write_split_tree,
    yolo_pose_line,
)

from .base import (
    PointDetectionSchema,
    format_polo_label_line,
    normalize_coords,
)


def _parse_cvat_xml(
    xml_path: Path,
    class_attr: str | None,
) -> tuple[list[dict], list[str]]:
    """Parse CVAT XML and return per-image annotation records.

    Returns:
        A tuple ``(images, class_names_seen)``:

        - ``images``: A list of dicts with keys ``name``, ``width``, ``height`` and
          ``annotations``. Each annotation is ``(x, y, class_name, label)``, where
          ``label`` is the ``label`` attribute of the point's ``<points>`` element.
        - ``class_names_seen``: Ordered unique class names encountered (insertion
          order).
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    images: list[dict] = []
    seen_classes: dict[str, None] = {}  # ordered set via dict

    for image_el in root.iter("image"):
        name = image_el.get("name", "")
        width = int(image_el.get("width", 0))
        height = int(image_el.get("height", 0))

        annotations: list[tuple[float, float, str, str]] = []
        for pts_el in image_el.iter("points"):
            coords_str = pts_el.get("points", "")
            if not coords_str:
                continue
            label = pts_el.get("label", "")

            # Determine class from attribute (shared by all points in element)
            class_name = ""
            if class_attr:
                for attr_el in pts_el.iter("attribute"):
                    if attr_el.get("name") == class_attr:
                        class_name = (attr_el.text or "").strip()
                        break
            if class_name:
                seen_classes[class_name] = None

            # CVAT format: "x1,y1;x2,y2;..." (semicolon-separated points)
            for point_str in coords_str.split(";"):
                xy = point_str.split(",")
                if len(xy) < 2:
                    continue
                x, y = float(xy[0]), float(xy[1])
                annotations.append((x, y, class_name, label))

        images.append(
            {
                "name": name,
                "width": width,
                "height": height,
                "annotations": annotations,
            }
        )

    return images, list(seen_classes.keys())


def class_filter_note(
    class_names: Sequence[str] | None, classes_in_export: Sequence[str]
) -> str:
    """What to add to a refusal when *class_names* may have excluded every point.

    Empty when the caller did not filter by class, since then no class can have
    been the reason.
    """
    if class_names is None:
        return ""
    return (
        f"Classes asked for: {list(class_names)}. "
        f"Classes in the export: {list(classes_in_export)}."
    )


def convert_cvat_points(
    cvat_xml_path: str | Path,
    images_dir: str | Path,
    output_dir: str | Path,
    *,
    class_attribute: str | None = "class",
    class_names: Sequence[str] | None = None,
    keypoint_name: str = "thorax",
    bbox_size: int = 40,
    split: tuple[float, float, float] = (0.8, 0.15, 0.05),
    symlink_images: bool = True,
    seed: int = 42,
    split_by: str = "image",
    group_key: Callable[[str], str] | None = None,
) -> KeypointSchema:
    """Convert CVAT XML point annotations to YOLO pose labels.

    Args:
        cvat_xml_path: Path to the CVAT for Images 1.1 XML export file.
        images_dir: Directory containing the source images.  Filenames must match
            the ``name`` attribute in the XML ``<image>`` elements.
        output_dir: Root directory for the YOLO dataset output.
        class_attribute: Name of the ``<attribute>`` element on each ``<points>`` that
            holds the class name (e.g. ``"class"``).  Set to ``None`` if
            there is no class attribute (all annotations get class 0).
        class_names: Explicit ordered list of class names.  Determines the mapping
            from class name to YOLO class ID (index in list).  If ``None``,
            class names are auto-detected from the XML in insertion order.
        keypoint_name: Name for the single keypoint (used in the returned schema).
        bbox_size: Side length in pixels for the bounding box centred on each point.
        split: Fractions of *annotated* images in (train, valid, test).
        symlink_images: If True, create symlinks to source images; if False, copy them.
        seed: Random seed for train/valid/test assignment.
        split_by: ``"image"`` or ``"group"``. When ``"group"``, all images sharing the
            same group key (e.g. frames from the same video) are kept together in one
            split.
        group_key: Function ``filename -> group_name``.  Only used when
            ``split_by="group"``.  Defaults to splitting on ``__frame``.

    Returns:
        Keypoint schema with a single keypoint and no skeleton.

    Raises:
        ValueError: If no annotated image of the XML exists under *images_dir*, or if
            every point is skipped, for instance because *class_names* names no class
            the export uses. Nothing is written.
    """
    cvat_xml_path = Path(cvat_xml_path)
    images_dir = Path(images_dir)
    output_dir = Path(output_dir)

    annotations = read_cvat_points(
        cvat_xml_path,
        images_dir,
        keypoint_name=keypoint_name,
        class_attribute=class_attribute,
        class_names=tuple(class_names) if class_names is not None else None,
    )
    schema = annotations.schema
    # The reader already ordered the categories: the caller's list when it
    # gave one, first-seen order otherwise. Numbering them here is the same
    # rule the old resolver applied, read off the set instead of recomputed.
    name_to_id = annotations.category_ids()

    usable = usable_frames(annotations, source=cvat_xml_path)

    split_assignment, n_train, n_valid = split_filenames(
        [frame.image_path.name for frame, _ in usable],
        split,
        seed,
        split_by=split_by,
        group_key=group_key,
    )

    half = bbox_size / 2.0
    class_counts: dict[str, int] = {}

    def lines_for(frame: AnnotationFrame) -> list[str]:
        rows: list[str] = []
        for obj in frame.objects:
            if name_to_id and obj.category not in name_to_id:
                continue  # a class the caller did not ask for
            class_id = name_to_id.get(obj.category, 0)
            class_counts[obj.category] = class_counts.get(obj.category, 0) + 1

            # A fixed square centred on the click, clamped into the image. The
            # clamp is asymmetric on purpose: a point near an edge keeps its
            # full box on the far side rather than being shrunk on both.
            point = obj.keypoints[0]
            x0 = max(0.0, point.x - half)
            y0 = max(0.0, point.y - half)
            box = Bbox(
                x=x0,
                y=y0,
                width=min(float(bbox_size), frame.width - x0),
                height=min(float(bbox_size), frame.height - y0),
            )
            row = yolo_pose_line(
                dataclasses.replace(obj, bbox=box),
                frame.width,
                frame.height,
                class_id=class_id,
            )
            if row is not None:
                rows.append(row)
        return rows

    classes_in_export = list(
        dict.fromkeys(
            obj.category for frame in annotations.frames for obj in frame.objects
        )
    )
    written, skipped = write_split_tree(
        usable,
        output_dir,
        split_assignment,
        lines_for,
        symlink_images=symlink_images,
        empty_note=class_filter_note(class_names, classes_in_export),
    )

    print(
        f"[cvat_points] Wrote {written} labels to {output_dir}"
        + (f"  (skipped {skipped} with no usable points)" if skipped else "")
    )
    print(f"  Keypoint: '{keypoint_name}', classes: {dict(class_counts)}")
    print_split_summary(
        split_assignment,
        n_train,
        n_valid,
        len(usable),
        split_by,
        group_key or default_group_key,
    )

    return schema


def _resolve_classes(
    class_names: Sequence[str] | None,
    seen_classes: list[str],
) -> dict[str, int]:
    """Build class name → ID mapping."""
    if class_names is not None:
        return {name: idx for idx, name in enumerate(class_names)}
    if seen_classes:
        return {name: idx for idx, name in enumerate(seen_classes)}
    return {}


def _point_labels(
    images: Sequence[dict],
    class_id_of: Callable[[str], int | None],
    class_names: Sequence[str],
) -> dict[int, str]:
    """The one label each written class's points carry.

    A point model reports the landmark its class was annotated with, so a class
    holding points of two labels would train one class on two landmarks.

    Raises:
        ValueError: If a class holds points of more than one label. Points of a
            class the conversion skips do not count.
    """
    labels: dict[int, dict[str, None]] = {}
    for image in images:
        for _x, _y, class_name, label in image["annotations"]:
            class_id = class_id_of(class_name)
            if class_id is not None:
                labels.setdefault(class_id, {})[label] = None
    for class_id, seen in labels.items():
        if len(seen) > 1:
            name = class_names[class_id] if class_id < len(class_names) else "(unnamed)"
            raise ValueError(
                f"Class '{name}' holds points of more than one label: "
                f"{[label or '(none)' for label in seen]}. A point model reports the "
                "landmark its class was trained on, so give each label its own class "
                "in the export."
            )
    return {class_id: next(iter(seen)) for class_id, seen in labels.items()}


# ----------------------------------------------------------------------- #
# POLO (point-detection) converter
# ----------------------------------------------------------------------- #


def convert_cvat_points_polo(
    cvat_xml_path: str | Path,
    images_dir: str | Path,
    output_dir: str | Path,
    *,
    radii: Mapping[str, float],
    class_attribute: str | None = "class",
    class_names: Sequence[str] | None = None,
    split: tuple[float, float, float] = (0.8, 0.15, 0.05),
    symlink_images: bool = True,
    seed: int = 42,
    split_by: str = "image",
    group_key: Callable[[str], str] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> PointDetectionSchema:
    """Convert CVAT XML point annotations to POLO point-detection labels.

    Label format per line: ``<class_id> <radius> <x_rel> <y_rel>``

    Args:
        cvat_xml_path: Path to the CVAT for Images 1.1 XML export file.
        images_dir: Directory containing the source images.
        output_dir: Root directory for the POLO dataset output.
        radii: Mapping from **class name** to detection radius in pixels.
            Every class must have a radius entry.
        class_attribute: Name of the ``<attribute>`` on each ``<points>`` that holds the
            class name.  ``None`` = single-class (all get class 0).
        class_names: Explicit ordered class names (index = class ID).  If ``None``,
            auto-detected from the XML.
        split: Fractions of annotated images in (train, valid, test).
        symlink_images: If True, create symlinks to source images; if False, copy them.
        seed: Random seed for split assignment.
        split_by: ``"image"`` or ``"group"``. When ``"group"``, all images sharing the
            same group key (e.g. frames from the same video) are kept together in one
            split.
        group_key: Function ``filename -> group_name``.  Only used when
            ``split_by="group"``.  Defaults to splitting on ``__frame``.
        on_progress: Called with the count of usable images handled and their total,
            before each image and once more after the last.

    Returns:
        Schema with class names, per-class radii and the label of each class's
        points.

    Raises:
        ValueError: If a class has no radius, if a class holds points of more than
            one label, if no annotated image of the XML exists
            under *images_dir*, or if every point is skipped, for instance because
            *class_names* names no class the export uses. Nothing is written.
    """
    cvat_xml_path = Path(cvat_xml_path)
    images_dir = Path(images_dir)
    output_dir = Path(output_dir)

    all_images, seen_classes = _parse_cvat_xml(cvat_xml_path, class_attribute)
    name_to_id = _resolve_classes(class_names, seen_classes)
    resolved_names = list(name_to_id.keys())

    # Build per-class-id radii
    radii_by_id: dict[int, float] = {}
    for name, cid in name_to_id.items():
        if name not in radii:
            raise ValueError(
                f"Missing radius for class '{name}'. Provide it in the radii dict."
            )
        radii_by_id[cid] = radii[name]

    def class_id_of(class_name: str) -> int | None:
        """The class id a point of *class_name* is written under, or None to skip."""
        if not class_name and not class_attribute:
            # No class attribute configured -> single-class, assign class 0
            return 0
        if name_to_id and class_name not in name_to_id:
            return None
        return name_to_id[class_name] if name_to_id else 0

    schema = PointDetectionSchema(
        names=resolved_names,
        radii=radii_by_id,
        point_labels=_point_labels(all_images, class_id_of, resolved_names),
    )

    usable = existing_images(
        [(rec, images_dir / rec["name"]) for rec in all_images if rec["annotations"]],
        n_images=len(all_images),
        source=cvat_xml_path,
        images_dir=images_dir,
    )

    # The draw is made on the XML's own names, directories included, so a run
    # id names the same split it always has. The tree places each image by
    # its basename, so that is what the split is looked up by.
    drawn, n_train, n_valid = split_filenames(
        [str(rec["name"]) for rec, _ in usable],
        split,
        seed,
        split_by=split_by,
        group_key=group_key,
    )
    split_assignment = {Path(name).name: subset for name, subset in drawn.items()}
    n = len(usable)
    class_counts: dict[str, int] = {}

    def _make_line(img_rec, x, y, class_name):
        cid = class_id_of(class_name)
        if cid is None:
            return None
        radius = radii_by_id.get(cid, 100.0)
        x_rel, y_rel = normalize_coords(x, y, img_rec["width"], img_rec["height"])
        class_counts[class_name] = class_counts.get(class_name, 0) + 1
        return format_polo_label_line(cid, radius, x_rel, y_rel)

    def lines_for(img_rec: dict) -> list[str]:
        rows = [
            _make_line(img_rec, x, y, class_name)
            for x, y, class_name, _label in img_rec["annotations"]
        ]
        return [row for row in rows if row is not None]

    written, skipped = write_split_tree(
        usable if on_progress is None else with_progress(usable, on_progress),
        output_dir,
        split_assignment,
        lines_for,
        symlink_images=symlink_images,
        empty_note=class_filter_note(class_names, seen_classes),
    )

    print(f"[cvat_points_polo] Wrote {written} labels to {output_dir}")
    if skipped:
        print(f"  Skipped {skipped} images with no valid annotations")
    if resolved_names:
        print(f"  Classes: {resolved_names}")
    if class_counts:
        print(f"  Counts: {class_counts}")
    print(f"  Radii: {radii_by_id}")
    print_split_summary(
        drawn,
        n_train,
        n_valid,
        n,
        split_by,
        group_key or default_group_key,
    )

    return schema
