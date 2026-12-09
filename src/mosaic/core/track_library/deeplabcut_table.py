"""Read a DeepLabCut or Lightning Pose table, a prediction or a label file.

DeepLabCut stores a wide table whose columns form a MultiIndex, ``(scorer,
bodypart, coord)`` for one animal or ``(scorer, individual, bodypart, coord)``
for several. A prediction table's row index is the frame number. A label file
(``CollectedData_<scorer>.csv`` or ``.h5``, and Lightning Pose's
``CollectedData.csv``) indexes its rows by image: one path column in older
files, three path-part columns in newer ones.

This is the one parser of that layout. The DeepLabCut track converter, the
keypoint label reader and the Lightning Pose pose-training converter read their
tables through `read_deeplabcut_table`.
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from mosaic.core.track_library.safe_load import read_pandas_hdf_frame

__all__ = ["read_deeplabcut_table"]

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
