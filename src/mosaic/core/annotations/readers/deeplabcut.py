"""Reading DeepLabCut and Lightning Pose label files into the canonical representation.

A label file (``labeled-data/<video>/CollectedData_<scorer>.csv`` or ``.h5``, and
Lightning Pose's ``CollectedData.csv``) holds one row per hand-labeled image and
an ``x`` and a ``y`` for each bodypart, empty where the bodypart was not placed.
It does not hold the image, its size or the skeleton, so the reader finds the
images beside the file and reads each one's size from it.

**A labeling file cannot express occlusion, so it is never claimed.** A filled
pair is a placed keypoint of visibility 2 and an empty cell is absent, which is
the CVAT reader's rule.

**A row with no placed keypoint is a frame with no objects.** The image was
labeled and nothing was in it, which :class:`AnnotationFrame` defines as annotated
and empty.

**A multi-animal file gives one object per individual with a placed keypoint**,
its ``track_id`` the individual's name. The file's unique bodyparts, which belong
to no individual (the ``single`` block), have no place in one schema shared by
every object, so the reader refuses them unless told to drop them.

**Frame names follow DeepLabCut's extraction.** A frame's video is the directory
between ``labeled-data`` and the image, and its index is the number in
``img<digits>.<ext>``. A name of another form has index ``-1``.
"""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from mosaic.core.annotations.model import (
    AnnotationFrame,
    AnnotationObject,
    AnnotationSet,
    Keypoint,
    KeypointSchema,
)
from mosaic.core.annotations.readers.image_size import image_size

if TYPE_CHECKING:
    from mosaic.core.track_library.deeplabcut_table import DlcIndividual

__all__ = ["read_deeplabcut_labels"]

_LABELED_DATA = "labeled-data"
_FRAME_NAME = re.compile(r"img(\d+)\.[^.]+")
_UNIQUE_INDIVIDUAL = "single"


def read_deeplabcut_labels(
    path: str | Path,
    *,
    image_root: str | Path | None = None,
    category: str = "animal",
    skeleton: tuple[tuple[str, str], ...] = (),
    drop_unique_bodyparts: bool = False,
) -> AnnotationSet:
    """Read a DeepLabCut or Lightning Pose label file as one annotation set.

    Args:
        path: A ``CollectedData_<scorer>.csv`` or ``.h5`` file from DeepLabCut,
            or Lightning Pose's ``CollectedData.csv``. An ``.h5`` file in
            pandas' ``table`` format loads only with
            ``MOSAIC_TRUST_PICKLED_FILES=1``.
        image_root: What each row's image path is relative to. Defaults to the
            project root: two levels above a file inside
            ``labeled-data/<video>/``, else the file's own directory, which is
            where Lightning Pose keeps ``CollectedData.csv``.
        category: The class every object belongs to.
        skeleton: Edges as pairs of keypoint names. The file does not carry the
            skeleton (DeepLabCut keeps it in ``config.yaml``), so the caller
            passes it.
        drop_unique_bodyparts: Drop the bodyparts of a multi-animal file that
            belong to no individual. Without it the file is refused when it
            has any, because dropping them silently would lose labeled work.

    Returns:
        Every row of the file as a frame, in file order, with its size read from
        its image. A multi-animal file gives one object per individual with a
        placed keypoint, its ``track_id`` the individual's name.

    Raises:
        ValueError: The file is a prediction table, a multi-animal file has
            unique bodyparts and *drop_unique_bodyparts* is false, its
            individuals do not share their bodyparts, a skeleton names a
            keypoint the file does not have, or a bodypart lacks an ``x`` or a
            ``y``.
        FileNotFoundError: A row's image is not under *image_root*.
    """
    from mosaic.core.track_library.deeplabcut_table import (
        dlc_individuals,
        read_deeplabcut_table,
    )

    path = Path(path)
    table = read_deeplabcut_table(path)
    _refuse_predictions(table, path)
    multi_animal = table.columns.nlevels == 3
    individuals = _labeled_individuals(
        dlc_individuals(table), path, multi_animal, drop_unique_bodyparts
    )
    names = tuple(individuals[0].bodyparts)
    for individual in individuals[1:]:
        if tuple(individual.bodyparts) != names:
            raise ValueError(
                f"{path} gives individual {individual.name!r} other bodyparts than "
                f"{individuals[0].name!r}; every individual needs the same "
                f"{list(names)}"
            )

    root = Path(image_root) if image_root is not None else _project_root(path)
    schema = KeypointSchema(names=names, skeleton=_skeleton_edges(skeleton, names))
    track_ids = [individual.name if multi_animal else "" for individual in individuals]
    coordinates = [
        np.stack([individual.x, individual.y], axis=2) for individual in individuals
    ]

    frames: list[AnnotationFrame] = []
    for row_number, row_path in enumerate(_row_paths(table.index)):
        image = root / row_path
        if not image.is_file():
            raise FileNotFoundError(
                f"{path.name} labels {row_path}, which is not under the image "
                f"root {root}; pass image_root to say where the images are"
            )
        width, height = image_size(image)
        objects: list[AnnotationObject] = []
        for track_id, array in zip(track_ids, coordinates, strict=True):
            row = array[row_number]
            placed = ~np.isnan(row).any(axis=1)
            if not placed.any():
                continue
            objects.append(
                AnnotationObject(
                    keypoints=tuple(
                        Keypoint(x=float(x), y=float(y), visibility=2)
                        if is_placed
                        else Keypoint.absent()
                        for (x, y), is_placed in zip(row, placed, strict=True)
                    ),
                    category=category,
                    track_id=track_id,
                )
            )
        frames.append(
            AnnotationFrame(
                image_path=Path(row_path),
                width=width,
                height=height,
                objects=tuple(objects),
                video=_video(row_path),
                frame_index=_frame_index(row_path),
            )
        )

    return AnnotationSet(
        schema=schema,
        frames=tuple(frames),
        categories=(category,),
        image_root=root,
        source_format="deeplabcut",
    )


def _refuse_predictions(table: pd.DataFrame, path: Path) -> None:
    """Refuse a prediction table, which names frames by number and scores them."""
    by_frame_number = len(table) > 0 and table.index.dtype.kind in "iu"
    scored = "likelihood" in set(table.columns.get_level_values(-1))
    if by_frame_number or scored:
        raise ValueError(
            f"{path} is a prediction table (frame numbers or likelihoods), not "
            "a label file; read predictions with the deeplabcut track converter"
        )


def _labeled_individuals(
    individuals: list[DlcIndividual],
    path: Path,
    multi_animal: bool,
    drop_unique_bodyparts: bool,
) -> list[DlcIndividual]:
    """The individuals of a label file, without the unique bodyparts.

    A multi-animal file keeps its unique bodyparts under the ``single`` block,
    which this refuses unless told to drop it.
    """
    if multi_animal:
        unique = [i for i in individuals if i.name == _UNIQUE_INDIVIDUAL]
        if unique and not drop_unique_bodyparts:
            raise ValueError(
                f"{path} has unique bodyparts {unique[0].bodyparts}, which belong "
                "to no individual and have no place in a schema shared by every "
                "object; pass drop_unique_bodyparts=True to read the "
                "individuals without them"
            )
        individuals = [i for i in individuals if i.name != _UNIQUE_INDIVIDUAL]
    if not individuals:
        raise ValueError(f"{path} has no individual with bodyparts")
    return individuals


def _project_root(path: Path) -> Path:
    """Two levels above a file in ``labeled-data/<video>/``, else its directory."""
    directory = path.absolute().parent
    if directory.parent.name == _LABELED_DATA:
        return directory.parent.parent
    return directory


def _skeleton_edges(
    skeleton: tuple[tuple[str, str], ...], names: tuple[str, ...]
) -> tuple[tuple[int, int], ...]:
    """Edges by keypoint name as edges by index into *names*."""
    edges: list[tuple[int, int]] = []
    for edge in skeleton:
        for name in edge:
            if name not in names:
                raise ValueError(
                    f"skeleton names {name!r}, which is not a keypoint of {list(names)}"
                )
        edges.append((names.index(edge[0]), names.index(edge[1])))
    return tuple(edges)


def _row_paths(index: pd.Index) -> list[str]:
    """Each row's image path with ``/`` separators.

    The three path-part columns join with ``/``. A single path column written on
    Windows separates with ``\\``, which reads as ``/``.
    """
    if isinstance(index, pd.MultiIndex):
        return ["/".join(str(part) for part in row) for row in index]
    return [str(row).replace("\\", "/") for row in index]


def _video(row_path: str) -> str:
    """The directory between ``labeled-data`` and the image, else ``""``."""
    parts = PurePosixPath(row_path).parts
    if _LABELED_DATA not in parts[:-1]:
        return ""
    return "/".join(parts[parts.index(_LABELED_DATA) + 1 : -1])


def _frame_index(row_path: str) -> int:
    """The number in ``img<digits>.<ext>``, else ``-1``."""
    match = _FRAME_NAME.fullmatch(PurePosixPath(row_path).name)
    return int(match.group(1)) if match else -1
