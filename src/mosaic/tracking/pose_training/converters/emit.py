"""Writing a canonical annotation set out as a YOLO-style training dataset.

The layout every trainer here expects::

    <root>/<split>/images/<stem>.<ext>
    <root>/<split>/labels/<stem>.txt

Four converters wrote that loop separately -- find the usable images, split
them, write a label, place the image beside it, drop the test split when nothing
landed in it -- differing only in how they built the line. This is the loop; the
line is a callback.

It lives in ``tracking`` rather than beside the representation on purpose. An
annotation set is what was labelled; this directory tree is what one family of
trainers reads, which is a tracking-domain concern that a reader must not need
to know about.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path

import numpy as np

from mosaic.core.annotations.bbox import BboxPolicy, policy_bbox
from mosaic.core.annotations.model import (
    AnnotationFrame,
    AnnotationObject,
    AnnotationSet,
)

from .base import format_yolo_pose_line, normalize_coords, write_yolo_label

__all__ = [
    "SPLITS",
    "usable_frames",
    "with_progress",
    "write_split_tree",
    "yolo_pose_line",
]

SPLITS: tuple[str, str, str] = ("train", "valid", "test")


def with_progress[T](
    items: Sequence[T], report: Callable[[int, int], None]
) -> Iterator[T]:
    """Yield *items*, calling ``report(done, total)`` around each one.

    The count of items handled so far goes out before each item and once more,
    equal to the total, after the last.
    """
    total = len(items)
    for done, item in enumerate(items):
        report(done, total)
        yield item
    report(total, total)


def usable_frames(
    annotations: AnnotationSet,
) -> list[tuple[AnnotationFrame, Path]]:
    """Annotated frames whose image is actually on disk, with that path.

    Written five times across the converter package, each over a slightly
    different record shape, which is how three of them ended up with subtly
    different definitions of "usable".
    """
    found: list[tuple[AnnotationFrame, Path]] = []
    for frame in annotations.frames:
        if not frame.is_annotated:
            continue
        path = annotations.resolve(frame)
        if path.exists():
            found.append((frame, path))
    return found


def yolo_pose_line(
    obj: AnnotationObject,
    width: int,
    height: int,
    *,
    class_id: int = 0,
    policy: BboxPolicy | None = None,
) -> str | None:
    """One instance as a YOLO-pose label row, or ``None`` when untrainable.

    ``None`` covers the two cases a trainer cannot use: no keypoint was placed,
    and the derived box has no area. Both are counted by the caller rather than
    raised, because one bad instance in a large set is a statistic and not a
    failure.

    The source's own box wins when it has one. That is what ``bbox_source`` used
    to select, and it matters because a hand-drawn COCO box encloses the animal
    while a box derived from midline keypoints encloses only the midline.
    """
    policy = policy or BboxPolicy()

    if obj.bbox is not None:
        box = obj.bbox
        bbox = (
            float(np.clip((box.x + box.width / 2.0) / width, 0, 1)),
            float(np.clip((box.y + box.height / 2.0) / height, 0, 1)),
            float(np.clip(box.width / width, 0, 1)),
            float(np.clip(box.height / height, 0, 1)),
        )
    else:
        # NaN for an unplaced point, which is what keeps a box off the origin:
        # the sources write (0, 0) there and the geometry filters on isfinite.
        points = np.array(
            [[point.x, point.y] for point in obj.keypoints], dtype=np.float64
        )
        bbox = policy_bbox(points, width, height, policy)

    if bbox[2] <= 0 or bbox[3] <= 0:
        return None

    triplets: list[tuple[float, float, int]] = []
    placed = 0
    for point in obj.keypoints:
        if point.visibility == 0:
            # YOLO has no NaN; an unlabelled point is written as the origin
            # with the flag that says to ignore it.
            triplets.append((0.0, 0.0, 0))
            continue
        x, y = normalize_coords(point.x, point.y, width, height)
        triplets.append((x, y, int(point.visibility)))
        placed += 1

    if placed == 0:
        return None
    return format_yolo_pose_line(class_id, bbox, triplets)


def write_split_tree(
    frames: Iterable[tuple[AnnotationFrame, Path]],
    output_dir: Path,
    split_of: dict[str, str],
    line_of: Callable[[AnnotationFrame], list[str]],
    *,
    symlink_images: bool = True,
    name_of: Callable[[AnnotationFrame, Path], str] | None = None,
) -> tuple[int, int]:
    """Write labels and place images under ``<output_dir>/<split>/``.

    Returns ``(written, skipped)``. A frame whose *line_of* yields nothing is
    skipped rather than written empty: an empty label file means "this image
    contains no instances", which is a different claim from "this image had
    instances mosaic could not express".

    *name_of* chooses the file name an image is placed under, and the key
    *split_of* is looked up by. Left out, that is the source image's own
    basename, which is right for one exported folder and wrong for a union:
    frames extracted by mosaic are all called ``frame_NNNNNN.png`` under their
    sequence's directory, so two sequences' frame 12 would land on one name and
    the second would silently replace the first, image and label both. A caller
    merging sets passes a rule that makes the name unique, and this refuses a
    rule that does not.

    Raises:
        ValueError: If two frames are given the same name.
    """
    for subset in SPLITS:
        (output_dir / subset / "images").mkdir(parents=True, exist_ok=True)
        (output_dir / subset / "labels").mkdir(parents=True, exist_ok=True)

    written = 0
    skipped = 0
    placed: dict[str, Path] = {}
    for frame, source in frames:
        lines = line_of(frame)
        if not lines:
            skipped += 1
            continue
        filename = name_of(frame, source) if name_of else frame.image_path.name
        if name_of is not None:
            earlier = placed.get(filename)
            if earlier is not None:
                msg = (
                    f"{source} and {earlier} would both be written as {filename!r}. "
                    "A training tree holds one image per name, so the second would "
                    "replace the first."
                )
                raise ValueError(msg)
            placed[filename] = source
        subset = split_of.get(filename, "train")
        write_yolo_label(
            output_dir / subset / "labels" / f"{Path(filename).stem}.txt", lines
        )

        destination = output_dir / subset / "images" / filename
        if destination.exists() or destination.is_symlink():
            destination.unlink()
        if symlink_images:
            destination.symlink_to(source.resolve())
        else:
            shutil.copy2(source, destination)
        written += 1

    # An empty test split is noise a trainer will try to validate against.
    test_images = output_dir / "test" / "images"
    if test_images.exists() and not any(test_images.iterdir()):
        shutil.rmtree(output_dir / "test")

    return written, skipped
