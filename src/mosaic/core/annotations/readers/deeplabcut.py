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
    from mosaic.core.track_library.deeplabcut_table import read_deeplabcut_table

    path = Path(path)
    table = read_deeplabcut_table(path)
    _refuse_predictions(table, path)
    individuals = _individual_tables(table, path, drop_unique_bodyparts)
    names = _first_level(individuals[0][1])
    for individual, individual_table in individuals[1:]:
        if _first_level(individual_table) != names:
            raise ValueError(
                f"{path} gives individual {individual!r} other bodyparts than "
                f"{individuals[0][0]!r}; every individual needs the same {list(names)}"
            )

    root = Path(image_root) if image_root is not None else _project_root(path)
    schema = KeypointSchema(names=names, skeleton=_skeleton_edges(skeleton, names))
    coordinates = [
        (individual, _coordinates(individual_table, names, path))
        for individual, individual_table in individuals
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
        for individual, array in coordinates:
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
                    track_id=individual,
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


def _first_level(table: pd.DataFrame) -> tuple[str, ...]:
    """The distinct names of the outermost column level, in file order.

    That level holds the bodyparts of a two-level table and the individuals of a
    three-level one.
    """
    return tuple(dict.fromkeys(str(name) for name in table.columns.get_level_values(0)))


def _columns_of(table: pd.DataFrame, individual: str) -> pd.DataFrame:
    """One individual's ``(bodypart, coord)`` columns of a multi-animal table."""
    chosen = table.loc[:, table.columns.get_level_values(0) == individual]
    return chosen.droplevel(0, axis=1)


def _individual_tables(
    table: pd.DataFrame, path: Path, drop_unique_bodyparts: bool
) -> list[tuple[str, pd.DataFrame]]:
    """Each individual's ``(bodypart, coord)`` columns, in file order.

    A single-animal table is one individual named ``""``. A multi-animal table
    has one per name in its ``individuals`` level, without the unique bodyparts
    that the file keeps under ``single``.
    """
    if table.columns.nlevels == 2:
        return [("", table)]
    individuals = list(_first_level(table))
    if _UNIQUE_INDIVIDUAL in individuals:
        unique = list(_first_level(_columns_of(table, _UNIQUE_INDIVIDUAL)))
        if not drop_unique_bodyparts:
            raise ValueError(
                f"{path} has unique bodyparts {unique}, which belong to no "
                "individual and have no place in a schema shared by every "
                "object; pass drop_unique_bodyparts=True to read the "
                "individuals without them"
            )
        individuals.remove(_UNIQUE_INDIVIDUAL)
    if not individuals:
        raise ValueError(f"{path} has no individual with bodyparts")
    return [(name, _columns_of(table, name)) for name in individuals]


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


def _coordinates(table: pd.DataFrame, names: tuple[str, ...], path: Path) -> np.ndarray:
    """The ``(row, keypoint, 2)`` array of ``x`` and ``y``, NaN where empty."""
    columns = set(
        zip(
            table.columns.get_level_values(0),
            table.columns.get_level_values(1),
            strict=True,
        )
    )
    missing = [
        f"{name} {coord}"
        for name in names
        for coord in ("x", "y")
        if (name, coord) not in columns
    ]
    if missing:
        raise ValueError(f"{path} lacks the columns {missing}")
    return np.stack(
        [
            np.stack(
                [
                    table[(name, "x")].to_numpy(dtype=np.float64),
                    table[(name, "y")].to_numpy(dtype=np.float64),
                ],
                axis=1,
            )
            for name in names
        ],
        axis=1,
    )


def _row_paths(index: pd.Index) -> list[str]:
    """Each row's image path, joining the three path-part columns with ``/``."""
    if isinstance(index, pd.MultiIndex):
        return ["/".join(str(part) for part in row) for row in index]
    return [str(row) for row in index]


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
