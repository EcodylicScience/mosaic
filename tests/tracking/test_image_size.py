"""The image size of a model, read from its training record, and 640 without one."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final

import pytest

import mosaic.tracking
import mosaic.tracking.image_size as image_size
from mosaic.core.dataset import Dataset, LinkMismatchError
from mosaic.core.manifest import DatasetLink
from mosaic.core.pipeline.models import TRAINING_PROVENANCE_FILENAME
from mosaic.tracking.image_size import resolve_image_size
from mosaic.tracking.model_refs import ModelNotFoundError
from tests.helpers import (
    make_dataset,
    register_training_run,
    replace_with_impostor,
    training_record,
)

POSE_RUN_ID: Final = "train-pose.0.2-abcdef0123"
SLEAP_RUN_ID: Final = "train-sleap.0.3-abcdef0123"


def _linked(tmp_path: Path) -> tuple[Dataset, Dataset]:
    """A library and a project whose manifest links it for models."""
    library = make_dataset(tmp_path / "libraries" / "7", name="library")
    project = make_dataset(tmp_path / "52", name="project")
    _ = project.add_link(
        DatasetLink(id="group", path="../libraries/7", provides=("models",))
    )
    return library, project


# --- Order of the sources -----------------------------------------------------


def test_a_stated_size_is_returned_without_a_model(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)

    assert resolve_image_size(ds, SLEAP_RUN_ID, "train-sleap", 480) == 480


def test_a_registered_run_gives_the_size_of_its_record(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)
    _ = register_training_run(
        ds, "train-pose", POSE_RUN_ID, record=training_record(320)
    )

    assert resolve_image_size(ds, POSE_RUN_ID, "train-pose", "auto") == 320


def test_a_registered_run_without_weights_gives_the_size_of_its_record(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    run_root = register_training_run(
        ds, "train-pose", POSE_RUN_ID, record=training_record(320)
    )
    (run_root / "best.pt").unlink()

    assert resolve_image_size(ds, POSE_RUN_ID, "train-pose", "auto") == 320


@pytest.mark.parametrize(
    "record",
    [
        None,
        "{not json",
        json.dumps([320]),
        json.dumps({"kind": "train-pose"}),
        json.dumps({"params": {}}),
        training_record(0),
        training_record(True),
        training_record(320.0),
        training_record("320"),
    ],
    ids=[
        "missing",
        "malformed",
        "list",
        "without-params",
        "without-imgsz",
        "zero",
        "true",
        "float",
        "string",
    ],
)
def test_a_registered_run_without_a_usable_record_gives_640(
    tmp_path: Path, record: str | None
) -> None:
    ds = make_dataset(tmp_path)
    _ = register_training_run(ds, "train-pose", POSE_RUN_ID, record=record)

    assert resolve_image_size(ds, POSE_RUN_ID, "train-pose", "auto") == 640


def test_an_unreadable_record_gives_640(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)
    run_root = register_training_run(ds, "train-pose", POSE_RUN_ID, record=None)
    (run_root / TRAINING_PROVENANCE_FILENAME).mkdir()

    assert resolve_image_size(ds, POSE_RUN_ID, "train-pose", "auto") == 640


def test_a_weights_path_inside_a_run_root_gives_640(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)
    run_root = register_training_run(
        ds, "train-pose", POSE_RUN_ID, record=training_record(320)
    )

    assert (
        resolve_image_size(ds, str(run_root / "best.pt"), "train-pose", "auto") == 640
    )


# --- Links --------------------------------------------------------------------


def test_a_linked_run_gives_the_size_of_the_record_beside_it(tmp_path: Path) -> None:
    library, project = _linked(tmp_path)
    _ = register_training_run(
        library, "train-pose", POSE_RUN_ID, record=training_record(320)
    )

    assert resolve_image_size(project, POSE_RUN_ID, "train-pose", "auto") == 320


def test_this_datasets_run_decides_over_a_linked_one(tmp_path: Path) -> None:
    library, project = _linked(tmp_path)
    for ds, size in ((library, 480), (project, 320)):
        _ = register_training_run(
            ds, "train-pose", POSE_RUN_ID, record=training_record(size)
        )

    assert resolve_image_size(project, POSE_RUN_ID, "train-pose", "auto") == 320


def test_a_link_to_another_dataset_is_refused(tmp_path: Path) -> None:
    library, project = _linked(tmp_path)
    _ = register_training_run(
        library, "train-pose", POSE_RUN_ID, record=training_record(320)
    )
    replace_with_impostor(library)

    with pytest.raises(LinkMismatchError):
        _ = resolve_image_size(project, POSE_RUN_ID, "train-pose", "auto")


# --- Errors -------------------------------------------------------------------


@pytest.mark.parametrize("case", ["unregistered-run-id", "missing-path"])
def test_a_model_that_is_not_on_disk_is_not_found(tmp_path: Path, case: str) -> None:
    ds = make_dataset(tmp_path / "dataset")
    ref = "train-points.0.2-abcdef0123"
    if case == "missing-path":
        ref = str(tmp_path / "absent.pt")

    with pytest.raises(ModelNotFoundError) as caught:
        _ = resolve_image_size(ds, ref, "train-points", "auto")

    assert caught.value.reference == ref
    assert caught.value.model_kind == "train-points"


def test_a_run_missing_from_the_index_is_reported_without_quotes(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    _ = register_training_run(ds, "train-pose", POSE_RUN_ID, record=None)

    with pytest.raises(ModelNotFoundError) as caught:
        _ = resolve_image_size(ds, "train-pose.0.2-0000000000", "train-pose", "auto")

    assert str(caught.value).startswith("No model run_id"), "the KeyError's quotes"


def test_a_kind_that_reads_no_size_gives_640(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)

    assert resolve_image_size(ds, SLEAP_RUN_ID, "train-sleap", "auto") == 640


@pytest.mark.parametrize("kind", ["train-pose", "train-points"])
def test_another_reference_is_looked_up_in_the_given_kind(
    tmp_path: Path, kind: str
) -> None:
    ds = make_dataset(tmp_path)
    _ = register_training_run(ds, kind, "colony-model", record=training_record(320))

    assert resolve_image_size(ds, "colony-model", kind, "auto") == 320


# --- Public names -------------------------------------------------------------


def test_the_package_exports_the_resolver() -> None:
    assert mosaic.tracking.resolve_image_size is image_size.resolve_image_size
