"""Read a DeepLabCut or Lightning Pose table, a prediction or a label file.

DeepLabCut stores a wide table whose columns form a MultiIndex, ``(scorer,
bodypart, coord)`` for one animal or ``(scorer, individual, bodypart, coord)``
for several. A prediction table's row index is the frame number. A label file
(``CollectedData_<scorer>.csv`` or ``.h5``, and Lightning Pose's
``CollectedData.csv``) indexes its rows by image: one path column in older
files, three path-part columns in newer ones.

This is the one parser of that layout. The DeepLabCut track converter, the
keypoint label reader and the Lightning Pose pose-training converter read their
tables through `read_deeplabcut_table`, and split one into its individuals
through `dlc_individuals`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from mosaic.core.track_library.safe_load import read_pandas_hdf_frame

__all__ = [
    "DlcIndividual",
    "dlc_individuals",
    "first_level_names",
    "read_deeplabcut_table",
]

_HEADER_LABELS = frozenset({"scorer", "individuals", "bodyparts", "coords"})
# The header rows are the first rows of a file, so four is the most there can be.
_MAX_HEADER_ROWS = len(_HEADER_LABELS)


def read_deeplabcut_table(path: Path) -> pd.DataFrame:
    """Read a DeepLabCut ``.csv`` or ``.h5`` file into a MultiIndex-column frame.

    The columns end in the coordinate level (``x``, ``y``, ``likelihood``) and
    the ``scorer`` level, the first of every DeepLabCut table, is dropped. A
    table with two column levels has none to drop and keeps them. The row index
    is as the file has it: integer frame numbers for a prediction table, image
    paths for a label file with one path column, and a three-level index of
    path parts for a label file with three.

    A CSV's header rows and its body are read separately. Reading them together
    makes pandas take the first body row for the names of the index when its
    data cells are all empty, which a label file has for every unlabeled image
    and a prediction table for a frame with no detection. Such a row is skipped
    only when its index cells are neither an integer nor an image file name,
    which is how pandas writes the names of a named index. An ``.h5`` file loads
    through `read_pandas_hdf_frame`, which never unpickles it.

    Args:
        path: A DeepLabCut ``.csv`` or ``.h5`` file.

    Returns:
        The table.

    Raises:
        ValueError: If the suffix is neither ``.csv`` nor ``.h5``, the CSV has no
            ``scorer``, ``bodyparts`` or ``coords`` header, its rows differ in
            length, or the columns are not nested two, three or four levels deep.
    """
    suffix = path.suffix.lower()
    if suffix in (".h5", ".hdf5", ".hdf"):
        frame = read_pandas_hdf_frame(path)
    elif suffix == ".csv":
        frame = _read_csv(path)
    else:
        raise ValueError(f"Unsupported DeepLabCut path (expect .csv or .h5): {path}")

    if not isinstance(frame.columns, pd.MultiIndex):
        raise ValueError(f"DeepLabCut file lacks MultiIndex columns: {path}")
    levels = frame.columns.nlevels
    if levels in (3, 4):
        frame = frame.droplevel(0, axis=1)
    elif levels != 2:
        raise ValueError(
            f"Unexpected DeepLabCut column nesting ({levels} levels): {path}"
        )
    return frame


@dataclass(frozen=True)
class DlcIndividual:
    """Per-individual pose arrays extracted from a DeepLabCut table.

    Attributes:
        name: Individual identifier from the file (``"animal"`` for
            single-animal exports).
        bodyparts: Ordered bodypart names.
        x: ``(T, n_bodyparts)`` x-coordinates (pixels).
        y: ``(T, n_bodyparts)`` y-coordinates (pixels).
        likelihood: ``(T, n_bodyparts)`` detection confidence, or ``None`` when
            the source file has no ``likelihood`` column.
    """

    name: str
    bodyparts: list[str]
    x: np.ndarray
    y: np.ndarray
    likelihood: np.ndarray | None


def first_level_names(table: pd.DataFrame) -> list[str]:
    """The distinct names of the outermost column level, in file order.

    That level holds the bodyparts of a two-level table and the individuals of a
    three-level one.
    """
    return [str(name) for name in dict.fromkeys(table.columns.get_level_values(0))]


def dlc_individuals(table: pd.DataFrame) -> list[DlcIndividual]:
    """Split a table from `read_deeplabcut_table` into per-individual arrays.

    A two-level table is one individual named ``"animal"``. A three-level table
    has one per name of its ``individuals`` level, in file order, including the
    ``single`` block of unique bodyparts when the file has one. A cell that is
    not a number is NaN.

    Args:
        table: A table that `read_deeplabcut_table` returned.

    Returns:
        One `DlcIndividual` per individual.

    Raises:
        ValueError: A bodypart has no ``x`` or no ``y`` column.
    """
    multi_animal = table.columns.nlevels == 3
    names = first_level_names(table) if multi_animal else ["animal"]
    return [
        _individual(name, pd.DataFrame(table[name]) if multi_animal else table)
        for name in names
    ]


def _individual(name: str, columns: pd.DataFrame) -> DlcIndividual:
    """One individual's arrays from its ``(bodypart, coord)`` columns."""
    bodyparts = first_level_names(columns)
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    likelihoods: list[np.ndarray] = []
    any_likelihood = False
    for bodypart in bodyparts:
        cells = pd.DataFrame(columns[bodypart])
        coords = {str(coord).lower() for coord in cells.columns}
        absent = [coord for coord in ("x", "y") if coord not in coords]
        if absent:
            raise ValueError(f"bodypart {bodypart!r} of {name!r} lacks {absent}")
        xs.append(_numbers(cells, "x"))
        ys.append(_numbers(cells, "y"))
        if "likelihood" in coords:
            any_likelihood = True
            likelihoods.append(_numbers(cells, "likelihood"))
        else:
            likelihoods.append(np.full(len(columns), np.nan))
    return DlcIndividual(
        name=name,
        bodyparts=bodyparts,
        x=np.column_stack(xs) if xs else np.empty((len(columns), 0)),
        y=np.column_stack(ys) if ys else np.empty((len(columns), 0)),
        likelihood=np.column_stack(likelihoods) if any_likelihood else None,
    )


def _numbers(cells: pd.DataFrame, coord: str) -> np.ndarray:
    """One coordinate column as floats, NaN where a cell is not a number."""
    return np.asarray(pd.to_numeric(cells[coord], errors="coerce"), dtype=float)


def _read_csv(path: Path) -> pd.DataFrame:
    """Read a DeepLabCut CSV into a frame with its header rows as the columns."""
    try:
        probe = pd.read_csv(
            path, header=None, nrows=_MAX_HEADER_ROWS, dtype=str, keep_default_na=False
        )
    except pd.errors.ParserError as error:
        raise _ragged(path, error) from error
    header: list[list[str]] = []
    for _, row in probe.iterrows():
        cells = [str(cell) for cell in row]
        if cells[0].strip().lower() not in _HEADER_LABELS:
            break
        header.append(cells)
    if not header:
        raise ValueError(
            f"Not a DeepLabCut CSV (no scorer/bodyparts/coords header): {path}"
        )

    index_columns = _index_columns(header[0])
    n_columns = len(header[0])
    try:
        body = pd.read_csv(
            path,
            header=None,
            skiprows=len(header),
            dtype=dict.fromkeys(range(index_columns), str),
        )
    except pd.errors.EmptyDataError:
        body = pd.DataFrame(columns=pd.RangeIndex(n_columns))
    except pd.errors.ParserError as error:
        raise _ragged(path, error) from error
    body.columns = pd.RangeIndex(n_columns)

    index_cells = body.iloc[:, :index_columns].fillna("")
    data = body.iloc[:, index_columns:]
    if len(body) and data.iloc[0].isna().all() and _is_index_names(index_cells.iloc[0]):
        index_cells = index_cells.iloc[1:]
        data = data.iloc[1:]

    data = data.reset_index(drop=True)
    data.columns = _column_index(header, index_columns)
    data.index = _row_index(index_cells)
    return data


def _ragged(path: Path, error: pd.errors.ParserError) -> ValueError:
    """The refusal of a CSV whose rows differ in length, naming the file."""
    return ValueError(
        f"{path} has rows of different length, so its columns cannot be matched "
        f"to its header: {str(error).strip()}"
    )


def _index_columns(header_row: list[str]) -> int:
    """How many columns the row index takes: the label cell and the blanks after it."""
    blanks = 0
    for cell in header_row[1:]:
        if cell != "":
            break
        blanks += 1
    return 1 + blanks


def _column_index(header: list[list[str]], index_columns: int) -> pd.Index:
    """The column labels: one level for each header row, named by its first cell."""
    names = [row[0] for row in header]
    arrays = [row[index_columns:] for row in header]
    if len(header) == 1:
        return pd.Index(arrays[0], name=names[0])
    return pd.MultiIndex.from_arrays(arrays, names=names)


def _is_index_names(cells: pd.Series) -> bool:
    """Whether a first body row's index cells are pandas' names of the index.

    A data row names its frame by an integer or its image by a file name.
    """
    texts = [str(cell).strip() for cell in cells]
    if any(_is_integer(text) for text in texts):
        return False
    return not PurePosixPath(texts[-1]).suffix


def _is_integer(text: str) -> bool:
    try:
        _ = int(text)
    except ValueError:
        return False
    return True


def _row_index(index_cells: pd.DataFrame) -> pd.Index:
    """The row index: frame numbers, image paths, or a path-part MultiIndex."""
    if index_cells.shape[1] > 1:
        return pd.MultiIndex.from_arrays(
            [index_cells[column].astype(str) for column in index_cells.columns]
        )
    cells = index_cells.iloc[:, 0].astype(str)
    if all(_is_integer(cell) for cell in cells):
        return pd.Index(cells.to_numpy().astype(np.int64))
    return pd.Index(cells)
