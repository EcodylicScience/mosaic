"""Writing a canonical annotation set out as a YOLO-style training dataset.

The layout every trainer here expects::

    <root>/<split>/images/<stem>.<ext>
    <root>/<split>/labels/<stem>.txt

Every converter wrote that loop separately -- find the usable images, split
them, write a label, place the image beside it, drop the test split when nothing
landed in it -- differing only in how they built the line. This is the loop; the
line is a callback.

A source with nothing to train on is refused here rather than returned from: the
converters share one check for "no image of the source is on disk" and one for
"images found, no label written", so no caller meets an empty tree as if it were
a conversion.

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
    "existing_images",
    "no_training_labels",
    "require_positive_patch",
    "usable_frames",
    "with_progress",
    "write_split_tree",
    "yolo_pose_line",
]

SPLITS: tuple[str, str, str] = ("train", "valid", "test")

# How many names of images that were not found a refusal lists.
_NAMES_SHOWN = 3


def no_training_labels(reason: str) -> ValueError:
    """The refusal of a conversion that has no label to write.

    Every converter that writes a label tree words its refusal through this, so
    the caller reads one phrase whichever converter ran.
    """
    return ValueError(f"no training labels to write: {reason}")


def require_positive_patch(
    n_positive: int,
    *,
    n_usable: int,
    n_read: int,
    empty_note: str = "",
) -> None:
    """Refuse a patch conversion that cut no patch around an annotation.

    A patch dataset with background patches only teaches a localizer that
    nothing is ever there, so it counts as empty. That covers the run that read
    no image and the run that read images holding no point to cut around.

    Args:
        n_positive: The positive patches cut.
        n_usable: The annotated images found on disk.
        n_read: How many of them the image reader could decode.
        empty_note: Added to the message for what only the caller knows, such
            as the classes it filtered by.

    Raises:
        ValueError: If *n_positive* is zero.
    """
    if n_positive:
        return
    reason = (
        f"{n_read} of {n_usable} annotated images could be read, and none "
        "holds a point to cut a patch around."
    )
    raise ValueError(f"no positive patch to write: {reason} {empty_note}".rstrip())


def existing_images[Item](
    candidates: Sequence[tuple[Item, Path]],
    *,
    n_images: int,
    source: Path,
    images_dir: Path | None,
) -> list[tuple[Item, Path]]:
    """The annotated images of *candidates* whose file is on disk.

    Args:
        candidates: Each annotated image of the source with the path it should
            have. Unannotated images are left out by the caller.
        n_images: How many images the source lists, annotated or not.
        source: The annotation file, named in the refusal.
        images_dir: Where the paths were looked for, named in the refusal.

    Returns:
        The candidates whose path exists, in their given order.

    Raises:
        ValueError: If none exists. The message names *source* and
            *images_dir*, the counts, and the first few paths not found.
    """
    found = [(item, path) for item, path in candidates if path.exists()]
    if found:
        return found
    if not candidates:
        raise no_training_labels(
            f"no image in {source} carries an annotation ({n_images} in all)."
        )
    where = f"under {images_dir}" if images_dir is not None else "on disk"
    shown = ", ".join(
        _relative_name(path, images_dir) for _, path in candidates[:_NAMES_SHOWN]
    )
    raise no_training_labels(
        f"none of the {len(candidates)} annotated images in {source} "
        f"({n_images} in all) exists {where}. First not found: {shown}. "
        "Check that the images directory holds files named as the annotations name them."
    )


def _relative_name(path: Path, images_dir: Path | None) -> str:
    if images_dir is not None and path.is_relative_to(images_dir):
        return path.relative_to(images_dir).as_posix()
    return str(path)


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
    *,
    source: Path,
) -> list[tuple[AnnotationFrame, Path]]:
    """Annotated frames whose image is actually on disk, with that path.

    Args:
        annotations: What was read from *source*.
        source: The file or directory *annotations* was read from, named in the
            refusal.

    Raises:
        ValueError: If no annotated frame has its image on disk.
    """
    return existing_images(
        [
            (frame, annotations.resolve(frame))
            for frame in annotations.frames
            if frame.is_annotated
        ],
        n_images=len(annotations.frames),
        source=source,
        images_dir=annotations.image_root,
    )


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


def write_split_tree[Frame](
    frames: Iterable[tuple[Frame, Path]],
    output_dir: Path,
    split_of: dict[str, str],
    line_of: Callable[[Frame], list[str]],
    *,
    symlink_images: bool = True,
    name_of: Callable[[Frame, Path], str] | None = None,
    empty_note: str = "",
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

    Every label is built before anything is written, so a refused conversion
    leaves *output_dir* as it was.

    Args:
        frames: Each image's record with the path of its file.
        output_dir: The root of the tree.
        split_of: Each placed name's split. A name it lacks goes to ``train``.
        line_of: The label rows of one record, empty when none can be written.
        symlink_images: Link the images rather than copy them.
        name_of: The name to place an image under.
        empty_note: Added to the message when no label can be written, for what
            only the caller knows, such as the classes it filtered by.

    Raises:
        ValueError: If no frame yields a label, or if two frames are given the
            same name.
    """
    pending = [(frame, source, line_of(frame)) for frame, source in frames]
    labelled = [(frame, source, lines) for frame, source, lines in pending if lines]
    skipped = len(pending) - len(labelled)
    if not labelled:
        reason = f"{skipped} of {len(pending)} usable images held no instance this target can express."
        raise no_training_labels(f"{reason} {empty_note}".rstrip())

    for subset in SPLITS:
        (output_dir / subset / "images").mkdir(parents=True, exist_ok=True)
        (output_dir / subset / "labels").mkdir(parents=True, exist_ok=True)

    written = 0
    placed: dict[str, Path] = {}
    for frame, source, lines in labelled:
        filename = name_of(frame, source) if name_of else source.name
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
