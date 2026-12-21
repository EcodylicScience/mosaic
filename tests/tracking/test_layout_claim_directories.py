"""Where each row family with an output says its producer claims an entry.

A producer claims one directory per entry before it writes the entry's output, and a
takeover of that claim leaves its token there. The directory a family declares is the
one the producer's own layout names.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import entry_label, make_entry_key
from mosaic.core.pipeline.preprocess_index import MEDIA_VARIANT_FAMILY
from mosaic.core.pipeline.preprocess_layout import media_variant_work_root
from mosaic.core.pipeline.row_families import RowFamily
from mosaic.core.pipeline.tracking_roots import tracking_root_default
from mosaic.core.pipeline.tracks_index import TRACKS_FAMILY
from mosaic.tracking.frame_extraction.frame_runs import FRAMES_FAMILY, frames_run_root
from mosaic.tracking.frame_extraction.selection_index import (
    SELECTION_FAMILY,
    selections_kind_root,
)
from mosaic.tracking.frame_predictions.index import (
    PREDICT_FRAMES_FAMILY,
    prediction_kind_root,
)
from tests.helpers import make_dataset

RUN = "run-1"


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    return make_dataset(tmp_path)


def claimed(
    family: RowFamily[object], ds: Dataset, cells: Mapping[str, str]
) -> Path | None:
    declared = family.claim_directory
    assert declared is not None
    return declared(ds, cells)


def test_a_media_variant_entry_is_claimed_in_the_work_root_of_its_run(
    ds: Dataset,
) -> None:
    cells = {"run_id": RUN, "group": "g", "sequence": "s", "camera": "cam"}

    assert claimed(MEDIA_VARIANT_FAMILY, ds, cells) == (
        media_variant_work_root(ds, RUN) / make_entry_key("g", "s")
    )


def test_a_selection_entry_is_claimed_in_the_directory_of_its_run(ds: Dataset) -> None:
    cells = {"run_id": RUN, "group": "g", "sequence": "s"}

    assert claimed(SELECTION_FAMILY, ds, cells) == (
        selections_kind_root(ds) / RUN / make_entry_key("g", "s")
    )


def test_a_predicted_entry_is_claimed_in_the_directory_of_its_run(ds: Dataset) -> None:
    cells = {"run_id": RUN, "group": "g", "sequence": "s", "camera": "cam"}

    assert claimed(PREDICT_FRAMES_FAMILY, ds, cells) == (
        prediction_kind_root(ds, "predict-frames") / RUN / make_entry_key("g", "s")
    )


@pytest.mark.parametrize("camera", ["", "cam"])
def test_a_frames_camera_is_claimed_beside_its_directory(
    ds: Dataset, camera: str
) -> None:
    cells = {
        "run_id": RUN,
        "method": "uniform",
        "group": "g",
        "sequence": "s",
        "camera": camera,
    }

    assert claimed(FRAMES_FAMILY, ds, cells) == (
        frames_run_root(ds, "uniform", RUN) / f"{entry_label(('g', 's', camera))}.claim"
    )


def test_an_inferred_entry_is_claimed_in_the_directory_of_its_producing_run(
    ds: Dataset,
) -> None:
    ds.set_root("infer-pose", tracking_root_default("infer-pose"))
    cells = {
        "run_id": "variant",
        "group": "g",
        "sequence": "s",
        "producer": "infer-pose",
        "producer_run_id": RUN,
    }

    assert claimed(TRACKS_FAMILY, ds, cells) == (
        ds.get_root("infer-pose") / RUN / make_entry_key("g", "s")
    )


@pytest.mark.parametrize("producer", ["convert-trex", "trex"])
def test_a_table_with_no_producing_run_has_no_claim_directory(
    ds: Dataset, producer: str
) -> None:
    ds.set_root("trex", tracking_root_default("trex"))
    cells = {
        "run_id": "variant",
        "group": "g",
        "sequence": "s",
        "producer": producer,
        "producer_run_id": "",
    }

    assert claimed(TRACKS_FAMILY, ds, cells) is None
