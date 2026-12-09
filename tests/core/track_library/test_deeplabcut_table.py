"""Tests for the DeepLabCut table parser that the track and label readers share."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from pandas.testing import assert_frame_equal
import pytest

from mosaic.core.track_library.deeplabcut_table import (
    dlc_individuals,
    first_level_names,
    read_deeplabcut_table,
)

from tests.helpers import write_dlc_csv, write_dlc_labels

_BODYPARTS = ["snout", "tail"]
_IMAGES = [
    "labeled-data/video/img000.png",
    "labeled-data/video/img001.png",
    "labeled-data/video/img002.png",
]
_PAIRS = np.array(
    [
        [[1.0, 2.0], [3.0, 4.0]],
        [[5.0, 6.0], [np.nan, np.nan]],
        [[9.0, 10.0], [11.0, 12.0]],
    ]
)
_SUFFIXES = [".csv", ".h5"]


def _labels(path: Path, *, path_columns: Literal[1, 3] = 1) -> None:
    write_dlc_labels(path, _IMAGES, _BODYPARTS, _PAIRS, path_columns=path_columns)


def _coordinates(frame: pd.DataFrame) -> npt.NDArray[np.float64]:
    """The ``(row, bodypart, 2)`` values of a single-animal label frame."""
    return np.stack(
        [
            frame[(bodypart, coord)].to_numpy()
            for bodypart in _BODYPARTS
            for coord in "xy"
        ],
        axis=1,
    ).reshape(len(frame), len(_BODYPARTS), 2)


def test_a_prediction_table_keeps_its_frame_numbers_and_likelihood(
    tmp_path: Path,
) -> None:
    path = tmp_path / "pose.csv"
    values = write_dlc_csv(path, _BODYPARTS, n_frames=4)

    frame = read_deeplabcut_table(path)

    assert list(frame.index) == [0, 1, 2, 3]
    assert frame.index.dtype.kind == "i"
    assert frame.columns.nlevels == 2
    assert list(frame.columns[:3]) == [
        ("snout", "x"),
        ("snout", "y"),
        ("snout", "likelihood"),
    ]
    np.testing.assert_allclose(
        frame[("tail", "likelihood")], values[:, 1, 2], atol=1e-6
    )


@pytest.mark.parametrize("suffix", _SUFFIXES)
def test_a_label_table_with_one_path_column_is_indexed_by_path(
    tmp_path: Path, suffix: str
) -> None:
    path = tmp_path / f"CollectedData_me{suffix}"
    _labels(path)

    frame = read_deeplabcut_table(path)

    assert list(frame.index) == _IMAGES
    assert frame.columns.nlevels == 2
    assert [coord for _, coord in frame.columns] == ["x", "y", "x", "y"]
    np.testing.assert_allclose(_coordinates(frame), _PAIRS)


@pytest.mark.parametrize("suffix", _SUFFIXES)
def test_a_label_table_with_three_path_columns_has_a_three_level_index(
    tmp_path: Path, suffix: str
) -> None:
    path = tmp_path / f"CollectedData_me{suffix}"
    _labels(path, path_columns=3)

    frame = read_deeplabcut_table(path)

    assert isinstance(frame.index, pd.MultiIndex)
    assert list(frame.index) == [tuple(image.split("/")) for image in _IMAGES]
    assert frame.columns.nlevels == 2
    np.testing.assert_allclose(_coordinates(frame), _PAIRS)


@pytest.mark.parametrize("suffix", _SUFFIXES)
@pytest.mark.parametrize("path_columns", [1, 3])
def test_a_multi_animal_label_table_keeps_the_single_block(
    tmp_path: Path, suffix: str, path_columns: Literal[1, 3]
) -> None:
    path = tmp_path / f"CollectedData_me{suffix}"
    animals = np.arange(3 * 2 * 2 * 2, dtype=float).reshape(3, 2, 2, 2)
    unique = np.full((3, 1, 2), 7.0)
    write_dlc_labels(
        path,
        _IMAGES,
        _BODYPARTS,
        animals,
        individuals=("fish0", "fish1"),
        unique_bodyparts=["feeder"],
        unique_values=unique,
        path_columns=path_columns,
    )

    frame = read_deeplabcut_table(path)

    assert frame.columns.nlevels == 3
    assert list(dict.fromkeys(frame.columns.get_level_values(0))) == [
        "fish0",
        "fish1",
        "single",
    ]
    assert frame[("fish1", "tail", "y")].tolist() == animals[:, 1, 1, 1].tolist()
    assert frame[("single", "feeder", "x")].tolist() == [7.0, 7.0, 7.0]


@pytest.mark.parametrize("suffix", _SUFFIXES)
@pytest.mark.parametrize("path_columns", [1, 3])
def test_a_first_row_of_empty_cells_stays_a_row(
    tmp_path: Path, suffix: str, path_columns: Literal[1, 3]
) -> None:
    path = tmp_path / f"CollectedData_me{suffix}"
    empty_first = _PAIRS.copy()
    empty_first[0] = np.nan
    write_dlc_labels(path, _IMAGES, _BODYPARTS, empty_first, path_columns=path_columns)

    frame = read_deeplabcut_table(path)

    assert len(frame) == len(_IMAGES)
    first = frame.index[0]
    assert (first if isinstance(first, str) else "/".join(first)) == _IMAGES[0]
    assert frame.iloc[0].isna().all()
    np.testing.assert_allclose(_coordinates(frame)[1:], _PAIRS[1:])


def test_a_prediction_table_with_an_empty_first_frame_keeps_frame_zero(
    tmp_path: Path,
) -> None:
    path = tmp_path / "pose.csv"
    values = np.arange(3 * 2 * 3, dtype=float).reshape(3, 2, 3)
    values[0] = np.nan
    _ = write_dlc_csv(path, _BODYPARTS, values=values)

    frame = read_deeplabcut_table(path)

    assert list(frame.index) == [0, 1, 2]
    assert frame.iloc[0].isna().all()
    assert frame[("snout", "x")].iloc[1] == values[1, 0, 0]


def test_the_index_names_row_pandas_writes_is_not_a_row(
    tmp_path: Path,
) -> None:
    columns = pd.MultiIndex.from_product(
        [["model"], _BODYPARTS, ["x", "y"]], names=["scorer", "bodyparts", "coords"]
    )
    written = pd.DataFrame(
        np.arange(8.0).reshape(2, 4),
        index=pd.RangeIndex(2, name="frame"),
        columns=columns,
    )
    path = tmp_path / "written.csv"
    written.to_csv(path)
    assert path.read_text().splitlines()[3] == "frame,,,,"

    frame = read_deeplabcut_table(path)

    assert list(frame.index) == [0, 1]
    assert frame.shape == (2, 4)


def test_a_two_level_h5_keeps_its_columns(tmp_path: Path) -> None:
    columns = pd.MultiIndex.from_product([_BODYPARTS, ["x", "y"]])
    written = pd.DataFrame(np.arange(8.0).reshape(2, 4), columns=columns)
    path = tmp_path / "pose.h5"
    written.to_hdf(path, key="df_with_missing", mode="w", format="fixed")

    assert_frame_equal(read_deeplabcut_table(path), written)


def test_a_file_without_the_header_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "plain.csv"
    path.write_text("a,b\n1,2\n")

    with pytest.raises(ValueError, match="no scorer/bodyparts/coords header"):
        read_deeplabcut_table(path)


def test_an_unknown_suffix_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "pose.txt"
    path.write_text("scorer,a\n")

    with pytest.raises(ValueError, match="expect .csv or .h5"):
        read_deeplabcut_table(path)


def test_an_h5_without_nested_columns_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "flat.h5"
    pd.DataFrame({"x": [1.0]}).to_hdf(
        path, key="df_with_missing", mode="w", format="fixed"
    )

    with pytest.raises(ValueError, match="lacks MultiIndex columns"):
        read_deeplabcut_table(path)


def test_an_h5_with_five_column_levels_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "deep.h5"
    columns = pd.MultiIndex.from_tuples([("a", "b", "c", "d", "e")])
    pd.DataFrame([[1.0]], columns=columns).to_hdf(
        path, key="df_with_missing", mode="w", format="fixed"
    )

    with pytest.raises(ValueError, match=r"nesting \(5 levels\)"):
        read_deeplabcut_table(path)


def test_a_csv_whose_rows_differ_in_length_is_refused_naming_the_file(
    tmp_path: Path,
) -> None:
    """A hand-edited header with a shorter scorer row, as in SLEAP's test data."""
    path = tmp_path / "ragged.csv"
    path.write_text(
        "scorer,S,S\nindividuals,a,a,single,single\nbodyparts,A,A,B,B\n"
        "coords,x,y,x,y\nlabeled-data/v/img0.png,0,1,2,3\n"
    )

    with pytest.raises(ValueError, match="ragged.csv.*rows of different length"):
        read_deeplabcut_table(path)


def test_a_single_animal_table_is_one_individual_named_animal(tmp_path: Path) -> None:
    path = tmp_path / "CollectedData_me.csv"
    _labels(path)

    individuals = dlc_individuals(read_deeplabcut_table(path))

    assert [individual.name for individual in individuals] == ["animal"]
    assert individuals[0].bodyparts == _BODYPARTS
    assert individuals[0].likelihood is None
    np.testing.assert_allclose(individuals[0].x, _PAIRS[:, :, 0])
    np.testing.assert_allclose(individuals[0].y, _PAIRS[:, :, 1])


def test_a_multi_animal_table_is_one_individual_per_name_with_the_single_block(
    tmp_path: Path,
) -> None:
    path = tmp_path / "CollectedData_me.csv"
    animals = np.arange(3 * 2 * 2 * 2, dtype=float).reshape(3, 2, 2, 2)
    write_dlc_labels(
        path,
        _IMAGES,
        _BODYPARTS,
        animals,
        individuals=("fish0", "fish1"),
        unique_bodyparts=["feeder"],
        unique_values=np.full((3, 1, 2), 7.0),
    )

    table = read_deeplabcut_table(path)
    individuals = dlc_individuals(table)

    assert first_level_names(table) == ["fish0", "fish1", "single"]
    assert [individual.name for individual in individuals] == first_level_names(table)
    assert individuals[2].bodyparts == ["feeder"]
    np.testing.assert_allclose(individuals[1].y[:, 1], animals[:, 1, 1, 1])


def test_a_prediction_table_individual_carries_its_likelihood(tmp_path: Path) -> None:
    path = tmp_path / "pose.csv"
    values = write_dlc_csv(path, _BODYPARTS, n_frames=4)

    individual = dlc_individuals(read_deeplabcut_table(path))[0]

    assert individual.likelihood is not None
    np.testing.assert_allclose(individual.likelihood, values[:, :, 2], atol=1e-6)


def test_a_bodypart_without_a_y_column_is_refused_by_name() -> None:
    columns = pd.MultiIndex.from_tuples([("snout", "x"), ("tail", "x"), ("tail", "y")])
    table = pd.DataFrame(np.zeros((2, 3)), columns=columns)

    with pytest.raises(ValueError, match="snout"):
        _ = dlc_individuals(table)
