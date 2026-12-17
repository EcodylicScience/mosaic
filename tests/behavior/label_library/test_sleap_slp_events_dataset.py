"""A SLEAP labels file's scored rows label the pair rows of a dataset, and no others.

One file is the tracks of a dataset (``sleap_slp``) and its labels
(``sleap_slp_events``). ``mouse1`` approaches ``mouse2`` on frames 2 to 4 and
``mouse2`` approaches ``mouse1`` on frames 6 and 7, and the file scores the first
direction alone. The label readers then give the scored direction its classes and
leave the other unlabeled, and neither the sampler nor the scorer reads it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from mosaic.behavior.feature_library.evaluate_labels import (
    METRICS_FILE,
    EvaluateLabels,
)
from mosaic.behavior.feature_library.extract_labeled_templates import (
    ExtractLabeledTemplates,
)
from mosaic.behavior.feature_library.pair_egocentric import PairEgocentricFeatures
from mosaic.behavior.label_library.sleap_slp_events import (
    SleapSlpEventsConverter,
    SleapSlpEventsParams,
)
from mosaic.core.dataset import Dataset
from mosaic.core.evaluation import EvaluationReport
from mosaic.core.helpers import UNLABELED, make_entry_key
from mosaic.core.multi_label import MULTI_LABEL_FORMAT
from mosaic.core.pipeline.labels_index import read_labels_index
from mosaic.core.pipeline.loading import labels_for_rows
from mosaic.core.pipeline.types import (
    DependencyLookup,
    GroundTruthLabelsSource,
    InputStream,
    Result,
)
from tests.helpers import (
    SlpEvent,
    SlpInstance,
    make_dataset,
    slp_labels,
    write_pkg_slp,
    write_slp,
)

if TYPE_CHECKING:
    from sleap_io.model.labels import Labels

pytest.importorskip("sleap_io")

N_FRAMES = 10
GROUP = "lab"
SEQUENCE = "clip"
SCORED = ["mouse1,mouse2,approach"]


def _labels() -> Labels:
    """Two mice of three keypoints on ten frames, and the two bouts."""
    frames = {
        frame: [
            SlpInstance(
                name,
                [(frame + shift, 5.0 * row) for shift in (2.0, 1.0, 0.0)],
            )
            for row, name in enumerate(("mouse1", "mouse2"))
        ]
        for frame in range(N_FRAMES)
    }
    return slp_labels(
        frames,
        nodes=("nose", "neck", "tail"),
        tracks=("mouse1", "mouse2"),
        events=[
            SlpEvent("approach", "mouse1", "mouse2", 2, 4),
            SlpEvent("approach", "mouse2", "mouse1", 6, 7),
        ],
        provenance={"behaviors_labeled": repr(SCORED)},
    )


def _file(raw: Path) -> Path:
    return write_slp(raw / f"{SEQUENCE}.slp", _labels())


@pytest.fixture
def dataset(tmp_path: Path) -> Dataset:
    ds = make_dataset((tmp_path / "ds").resolve())
    raw = ds.base_dir / "raw"
    raw.mkdir()
    _ = _file(raw)
    _ = ds.index_tracks_raw(
        [raw],
        patterns=["*.slp"],
        src_format="sleap_slp",
        group_from_path=lambda _path: GROUP,
    )
    _ = ds.index_labels_raw(
        [raw],
        patterns=["*.slp"],
        src_format="sleap_slp_events",
        group_from_path=lambda _path: GROUP,
    )
    _ = ds.convert_all_tracks(params={"fps": 10.0})
    outcome = ds.convert_all_labels(
        kind="behavior",
        source_format="sleap_slp_events",
        params={
            "classes": ["approach"],
            "directed": "pair",
            "scored_key": "behaviors_labeled",
        },
    )
    assert outcome.written == 1
    return ds


@pytest.fixture
def label_file(dataset: Dataset) -> Path:
    (path,) = read_labels_index(dataset, "behavior")["abs_path"].tolist()
    return dataset.resolve_path(str(path))


@pytest.fixture
def pair_rows(dataset: Dataset) -> pd.DataFrame:
    """The pair rows of both perspectives, with a prediction that is always class 1."""
    (tracks,) = sorted(dataset.get_root("tracks").rglob("*.parquet"))
    feature = PairEgocentricFeatures(
        params={"pose": {"pose_n": 3}, "neck_idx": 1, "tail_base_idx": 2}
    )
    rows = feature.apply(pd.read_parquet(tracks))
    assert len(rows) == 2 * N_FRAMES
    return rows.assign(predicted_label=1)


def test_each_row_takes_the_class_of_its_own_direction(
    label_file: Path, pair_rows: pd.DataFrame
) -> None:
    labels = labels_for_rows(label_file, pair_rows, GroundTruthLabelsSource())

    scored = labels[(pair_rows["id1"] == 0).to_numpy()]
    other = labels[(pair_rows["id1"] == 1).to_numpy()]
    assert scored.tolist() == [0, 0, 1, 1, 1, 0, 0, 0, 0, 0]
    assert other.tolist() == [UNLABELED] * N_FRAMES


def test_the_sampler_draws_no_row_of_the_unscored_direction(
    tmp_path: Path, label_file: Path, pair_rows: pd.DataFrame
) -> None:
    feature = ExtractLabeledTemplates(
        inputs=ExtractLabeledTemplates.Inputs((Result(feature="pair-egocentric"),)),
        params={
            "labels": {"kind": "behavior"},
            "n_per_class": 100,
            "test_fraction": 0.0,
        },
    )
    _ = feature.load_state(
        tmp_path / "state", {}, {"labels": {(GROUP, SEQUENCE): label_file}}
    )

    feature.fit(
        InputStream(
            lambda: iter([(make_entry_key(GROUP, SEQUENCE), pair_rows)]), n_entries=1
        )
    )
    feature.save_state(tmp_path / "run")

    templates = pd.read_parquet(tmp_path / "run" / "templates.parquet")
    assert len(templates) == N_FRAMES
    assert sorted(templates["label"].tolist()) == [0] * 7 + [1] * 3
    assert set(templates["frame"]) == set(range(N_FRAMES))


def test_the_pooled_score_reads_the_scored_rows_alone(
    tmp_path: Path, label_file: Path, pair_rows: pd.DataFrame
) -> None:
    feature = EvaluateLabels(
        EvaluateLabels.Inputs((Result(feature="xgboost"),)),
        {"perspective": "pooled", "classes": [1]},
    )
    lookups: dict[str, DependencyLookup] = {"labels": {(GROUP, SEQUENCE): label_file}}
    assert not feature.load_state(tmp_path / "run", {}, lookups)

    feature.fit(
        InputStream(
            lambda: iter([(make_entry_key(GROUP, SEQUENCE), pair_rows)]), n_entries=1
        )
    )
    feature.save_state(tmp_path / "run")

    report = EvaluationReport.model_validate_json(
        (tmp_path / "run" / METRICS_FILE).read_text()
    )
    assert (report.n_scored, report.n_unlabeled) == (N_FRAMES, N_FRAMES)
    (positive,) = [score for score in report.per_class if score.label == 1]
    assert positive.support == 3
    assert np.isclose(positive.recall, 1.0)


def test_the_multi_label_layout_records_its_format_and_labels_the_scored_rows(
    dataset: Dataset, pair_rows: pd.DataFrame
) -> None:
    outcome = dataset.convert_all_labels(
        kind="behavior",
        source_format="sleap_slp_events",
        params={
            "classes": ["approach"],
            "directed": "pair",
            "scored_key": "behaviors_labeled",
            "layout": "multi_label",
        },
    )

    assert outcome.written == 1
    index = read_labels_index(dataset, "behavior")
    (row,) = index[index["run_id"] == outcome.variant].to_dict("records")
    assert row["label_format"] == MULTI_LABEL_FORMAT
    assert json.loads(str(row["label_names"])) == ["approach"]
    labels = Dataset(manifest_path=dataset.manifest_path).load().meta["labels"]
    assert isinstance(labels, dict)
    registration = labels["behavior"]
    assert isinstance(registration, dict)
    assert registration["label_format"] == MULTI_LABEL_FORMAT
    assert registration["run_id"] == outcome.variant
    projected = labels_for_rows(
        dataset.resolve_path(str(row["abs_path"])),
        pair_rows,
        GroundTruthLabelsSource(behavior="approach"),
    )
    assert projected[(pair_rows["id1"] == 0).to_numpy()].tolist() == [
        0,
        0,
        1,
        1,
        1,
        0,
        0,
        0,
        0,
        0,
    ]
    assert (
        projected[(pair_rows["id1"] == 1).to_numpy()].tolist() == [UNLABELED] * N_FRAMES
    )


# --- a package names the entry of its labels file ---------------------------

EVENT_PARAMS: dict[str, object] = {
    "classes": ["approach"],
    "directed": "pair",
    "scored_key": "behaviors_labeled",
}


def _package_dataset(tmp_path: Path, *, with_labels_file: bool) -> tuple[Dataset, Path]:
    ds = make_dataset((tmp_path / "ds").resolve())
    raw = ds.base_dir / "raw"
    raw.mkdir()
    _ = write_pkg_slp(raw / f"{SEQUENCE}.pkg.slp", _labels(), "png")
    if with_labels_file:
        _ = _file(raw)
    return ds, raw


def test_a_package_converts_to_the_labels_of_the_entry_its_tracks_name(
    tmp_path: Path,
) -> None:
    ds, raw = _package_dataset(tmp_path, with_labels_file=False)
    _ = ds.index_tracks_raw(
        [raw],
        patterns=["*.slp"],
        src_format="sleap_slp",
        group_from_path=lambda _path: GROUP,
    )
    _ = ds.index_labels_raw(
        [raw],
        patterns=["*.slp"],
        src_format="sleap_slp_events",
        group_from_path=lambda _path: GROUP,
    )
    _ = ds.convert_all_tracks(params={"fps": 10.0})

    outcome = ds.convert_all_labels(
        kind="behavior", source_format="sleap_slp_events", params=EVENT_PARAMS
    )

    assert outcome.written == 1
    (row,) = read_labels_index(ds, "behavior").to_dict("records")
    assert (row["group"], row["sequence"]) == (GROUP, SEQUENCE)
    (tracks,) = sorted(ds.get_root("tracks").rglob("*.parquet"))
    assert tracks.stem == make_entry_key(GROUP, SEQUENCE)
    assert Path(str(row["abs_path"])).stem == make_entry_key(GROUP, SEQUENCE)


def test_a_converted_package_with_no_sequence_in_its_row_is_named_without_pkg(
    tmp_path: Path,
) -> None:
    path = write_pkg_slp(tmp_path / f"{SEQUENCE}.pkg.slp", _labels(), "png")
    params = SleapSlpEventsParams.model_validate(EVENT_PARAMS)

    (entry,) = SleapSlpEventsConverter().convert(path, params, {})

    assert entry.sequence == SEQUENCE


def test_a_labels_file_beside_its_package_is_refused_naming_both_files(
    tmp_path: Path,
) -> None:
    ds, raw = _package_dataset(tmp_path, with_labels_file=True)
    _ = ds.index_labels_raw(
        [raw],
        patterns=["*.slp"],
        src_format="sleap_slp_events",
        group_from_path=lambda _path: GROUP,
    )

    with pytest.raises(ValueError, match="two converted entries") as caught:
        _ = ds.convert_all_labels(
            kind="behavior", source_format="sleap_slp_events", params=EVENT_PARAMS
        )

    assert f"{SEQUENCE}.slp" in str(caught.value)
    assert f"{SEQUENCE}.pkg.slp" in str(caught.value)


def test_excluding_the_package_converts_its_labels_file(tmp_path: Path) -> None:
    ds, raw = _package_dataset(tmp_path, with_labels_file=True)
    _ = ds.index_labels_raw(
        [raw],
        patterns=["*.slp"],
        exclude_patterns=["*.pkg.slp"],
        src_format="sleap_slp_events",
        group_from_path=lambda _path: GROUP,
    )

    outcome = ds.convert_all_labels(
        kind="behavior", source_format="sleap_slp_events", params=EVENT_PARAMS
    )

    assert outcome.written == 1
