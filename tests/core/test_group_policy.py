"""A conversion's ``group_from`` names ``infile`` or ``filename`` and nothing else.

``both`` once filed entries exactly as ``filename`` does, and a value no site knew
read silently as a default. Every path now refuses both, through one helper.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from mosaic.cli import app
from mosaic.core.dataset import Dataset, unnamed_file_selected
from mosaic.core.group_policy import DEFAULT_GROUP_POLICY, group_policy
from mosaic.core.label_converter import LabelConvertParams, entry_group
from mosaic.core.pipeline.convert_ops import ConvertTracksParams
from mosaic.core.pipeline.tracks_index import read_tracks_index
from mosaic.core.scope import Scope
from tests.helpers import calms21_dataset

REFUSED = ["both", "Filename", "INFILE", "parent", "", "collection"]


def _dataset(tmp_path: Path) -> Dataset:
    return calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 4, "s2": 4}}})


def test_the_helper_names_both_values_and_the_default() -> None:
    assert group_policy("infile") == "infile"
    assert group_policy("filename") == "filename"
    assert group_policy(None) == DEFAULT_GROUP_POLICY == "filename"


@pytest.mark.parametrize("value", REFUSED)
def test_the_helper_refuses_every_other_value(value: str) -> None:
    with pytest.raises(ValueError, match="group_from must be 'infile' or 'filename'"):
        _ = group_policy(value)


def test_the_refusal_of_both_says_it_was_removed() -> None:
    with pytest.raises(ValueError, match="'both' was removed"):
        _ = group_policy("both")


@pytest.mark.parametrize("value", REFUSED)
def test_label_params_refuse_a_value(value: str) -> None:
    with pytest.raises(ValidationError, match="group_from must be"):
        _ = LabelConvertParams.model_validate({"group_from": value})


def test_label_params_keep_the_default_and_the_two_values() -> None:
    assert LabelConvertParams().group_from == "filename"
    assert LabelConvertParams(group_from="infile").group_from == "infile"


def test_entry_group_refuses_both() -> None:
    with pytest.raises(ValueError, match="group_from must be"):
        _ = entry_group("both", {"group": "g"}, "infile")


def test_entry_group_takes_none_as_the_default() -> None:
    assert entry_group(None, {"group": "g"}, "infile") == "g"


def test_convert_all_labels_refuses_both(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)

    with pytest.raises(ValueError, match="group_from must be"):
        _ = ds.convert_all_labels(
            kind="behavior",
            source_format="calms21_npy",
            params={"group_from": "both"},
        )


@pytest.mark.parametrize("value", REFUSED)
def test_convert_all_tracks_refuses_a_value(tmp_path: Path, value: str) -> None:
    ds = _dataset(tmp_path)

    with pytest.raises(ValueError, match="group_from must be 'infile' or 'filename'"):
        _ = ds.convert_all_tracks(group_from=value)


def test_convert_all_tracks_takes_none_as_the_default(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)

    outcome = ds.convert_all_tracks(group_from=None)

    assert outcome.ok


@pytest.mark.parametrize("value", ["both", "Filename"])
def test_convert_one_track_refuses_a_value(tmp_path: Path, value: str) -> None:
    ds = _dataset(tmp_path)
    (row,) = ds.read_tracks_raw_index()

    with pytest.raises(ValueError, match="group_from must be 'infile' or 'filename'"):
        _ = ds.convert_one_track(pd.Series(row), params={"group_from": value})


def test_convert_one_track_takes_none_as_the_default(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    (row,) = ds.read_tracks_raw_index()

    _ = ds.convert_one_track(pd.Series(row), params={"group_from": None})

    assert {str(g) for g in read_tracks_index(ds)["group"]} == {"train"}


@pytest.mark.parametrize("value", ["both", "Filename"])
def test_convert_one_track_refuses_a_value_for_a_row_that_names_its_sequence(
    tmp_path: Path, value: str
) -> None:
    ds = _dataset(tmp_path)
    (row,) = ds.read_tracks_raw_index()
    named = pd.Series({**row, "group": "a", "sequence": "s1"})

    with pytest.raises(ValueError, match="group_from must be 'infile' or 'filename'"):
        _ = ds.convert_one_track(named, params={"group_from": value})


def test_the_step_scope_reader_refuses_both() -> None:
    scope = Scope(groups=["g"])

    with pytest.raises(ValueError, match="group_from must be"):
        _ = unnamed_file_selected(scope, "calms21_npy", "g", "both")


@pytest.mark.parametrize("value", ["both", "Filename"])
def test_the_convert_tracks_op_refuses_a_value(value: str) -> None:
    with pytest.raises(ValidationError, match="group_from must be"):
        _ = ConvertTracksParams.model_validate(
            {"source_format": "calms21_npy", "group_from": value}
        )


def test_the_convert_tracks_op_keeps_none_and_the_two_values() -> None:
    for value in (None, "infile", "filename"):
        params = ConvertTracksParams.model_validate(
            {"source_format": "calms21_npy", "group_from": value}
        )
        assert params.group_from == value


def test_the_convert_tracks_command_refuses_both(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)

    result = CliRunner().invoke(
        app,
        ["convert-tracks", "-m", str(ds.manifest_path), "--group-from", "both"],
    )

    assert result.exit_code != 0
    assert "group_from must be 'infile' or 'filename'" in result.stderr
