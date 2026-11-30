"""The lookup of stock weights in the folder that ``MOSAIC_PRETRAINED_DIR`` names."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from mosaic.core.pipeline.error_kind import ClassifiedError
from mosaic.core.pipeline.pretrained import (
    PRETRAINED_DIR_VARIABLE,
    ULTRALYTICS_SUBFOLDER,
    PretrainedWeightsMissing,
    pretrained_dir,
    stock_weights,
)
from tests.helpers import pretrained_folder

ULTRALYTICS_REMEDY = (
    "unset MOSAIC_PRETRAINED_DIR to let Ultralytics download it, "
    "or pass model as a path to weights"
)


def _fill(folder: Path, name: str) -> Path:
    path = folder / ULTRALYTICS_SUBFOLDER / name
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_bytes(b"weights")
    return path


def test_the_variable_is_named_in_the_contract() -> None:
    assert PRETRAINED_DIR_VARIABLE == "MOSAIC_PRETRAINED_DIR"


@pytest.mark.parametrize("value", [None, "", "   "], ids=["unset", "empty", "blank"])
def test_an_unset_empty_or_blank_variable_names_no_folder(
    monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    if value is not None:
        monkeypatch.setenv(PRETRAINED_DIR_VARIABLE, value)

    assert pretrained_dir() is None
    assert (
        stock_weights(
            ULTRALYTICS_SUBFOLDER,
            "yolo11l-pose.pt",
            consumer="train-pose",
            remedy=ULTRALYTICS_REMEDY,
        )
        is None
    )


def test_a_tilde_expands_with_the_home_of_the_process(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv(PRETRAINED_DIR_VARIABLE, "~/w")

    assert pretrained_dir() == tmp_path / "w"


def test_a_relative_value_names_an_absolute_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(PRETRAINED_DIR_VARIABLE, "weights")

    folder = pretrained_dir()

    assert folder is not None
    assert folder.is_absolute()
    assert folder == Path.cwd() / "weights"


def test_a_mapping_argument_replaces_the_process_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(PRETRAINED_DIR_VARIABLE, str(tmp_path / "process"))

    assert pretrained_dir({PRETRAINED_DIR_VARIABLE: str(tmp_path / "given")}) == (
        tmp_path / "given"
    )
    assert pretrained_dir({}) is None


def test_a_symlinked_folder_keeps_its_spelling(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    target = tmp_path / "target"
    target.mkdir()
    link = tmp_path / "mount"
    link.symlink_to(target)
    monkeypatch.setenv(PRETRAINED_DIR_VARIABLE, str(link))

    assert pretrained_dir() == link


def test_a_present_file_returns_its_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    folder = pretrained_folder(monkeypatch, tmp_path)
    expected = _fill(folder, "yolo11l-pose.pt")

    found = stock_weights(
        ULTRALYTICS_SUBFOLDER,
        "yolo11l-pose.pt",
        consumer="train-pose",
        remedy=ULTRALYTICS_REMEDY,
    )

    assert found == expected


def test_an_absent_file_raises_with_the_file_and_the_variable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    folder = pretrained_folder(monkeypatch, tmp_path)
    expected = folder / ULTRALYTICS_SUBFOLDER / "yolo11l-pose.pt"

    with pytest.raises(PretrainedWeightsMissing) as raised:
        _ = stock_weights(
            ULTRALYTICS_SUBFOLDER,
            "yolo11l-pose.pt",
            consumer="train-pose",
            remedy=ULTRALYTICS_REMEDY,
        )

    assert str(raised.value) == (
        f"train-pose names the stock weights yolo11l-pose.pt, and {expected} "
        f"(MOSAIC_PRETRAINED_DIR={folder}) does not exist. Add the file there, "
        "unset MOSAIC_PRETRAINED_DIR to let Ultralytics download it, "
        "or pass model as a path to weights."
    )


def test_a_directory_in_place_of_the_file_is_absent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    folder = pretrained_folder(monkeypatch, tmp_path)
    (folder / ULTRALYTICS_SUBFOLDER / "yolo11l-pose.pt").mkdir(parents=True)

    with pytest.raises(PretrainedWeightsMissing):
        _ = stock_weights(
            ULTRALYTICS_SUBFOLDER,
            "yolo11l-pose.pt",
            consumer="train-pose",
            remedy=ULTRALYTICS_REMEDY,
        )


def test_an_absent_folder_raises_with_the_layout_and_the_callers_remedy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    folder = tmp_path / "not-mounted"
    monkeypatch.setenv(PRETRAINED_DIR_VARIABLE, str(folder))

    with pytest.raises(PretrainedWeightsMissing) as raised:
        _ = stock_weights(
            ULTRALYTICS_SUBFOLDER,
            "yolo11l-pose.pt",
            consumer="train-pose",
            remedy=ULTRALYTICS_REMEDY,
        )

    assert str(raised.value) == (
        f"MOSAIC_PRETRAINED_DIR={folder} is not a directory. Create or mount "
        "the folder of stock weights there, with Ultralytics assets under "
        "ultralytics/ and torch.hub checkpoints under torch/hub/checkpoints/, "
        "unset MOSAIC_PRETRAINED_DIR to let Ultralytics download it, "
        "or pass model as a path to weights."
    )


def test_the_error_is_unavailable_and_a_file_not_found(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    folder = pretrained_folder(monkeypatch, tmp_path)

    with pytest.raises(FileNotFoundError) as raised:
        _ = stock_weights(
            ULTRALYTICS_SUBFOLDER,
            "yolo11l-pose.pt",
            consumer="train-pose",
            remedy=ULTRALYTICS_REMEDY,
        )

    error = raised.value
    assert isinstance(error, ClassifiedError)
    assert error.error_kind == "unavailable"
    assert error.error_detail() == {
        "variable": "MOSAIC_PRETRAINED_DIR",
        "value": str(folder),
        "expected": str(folder / ULTRALYTICS_SUBFOLDER / "yolo11l-pose.pt"),
    }


def test_an_absent_folder_names_the_folder_as_expected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    folder = tmp_path / "not-mounted"
    monkeypatch.setenv(PRETRAINED_DIR_VARIABLE, str(folder))

    with pytest.raises(PretrainedWeightsMissing) as raised:
        _ = stock_weights(
            ULTRALYTICS_SUBFOLDER,
            "yolo11l-pose.pt",
            consumer="train-pose",
            remedy=ULTRALYTICS_REMEDY,
        )

    assert raised.value.error_detail() == {
        "variable": "MOSAIC_PRETRAINED_DIR",
        "value": str(folder),
        "expected": str(folder),
    }


@pytest.fixture(scope="module")
def variable_set_in_the_shell() -> Iterator[None]:
    """Set the variable as a developer's shell does, before any test of the module.

    A module-scoped fixture is set up before a function-scoped autouse fixture, so
    the variable is set when the suite's isolation runs.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(PRETRAINED_DIR_VARIABLE, "/in/the/shell")
        yield


@pytest.mark.usefixtures("variable_set_in_the_shell")
def test_the_suite_starts_each_test_with_the_variable_unset() -> None:
    assert pretrained_dir() is None
