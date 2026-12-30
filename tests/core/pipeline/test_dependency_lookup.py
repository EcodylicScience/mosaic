"""A feature's dependency lookup holds a converted file or a behavior revision's entry.

``path_lookup`` answers the paths of a lookup that holds no revision, for the readers
of a result lookup and of a labels file that only a path names.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pandas as pd
import pytest

from mosaic.behavior.feature_library.classifier_common import input_run_root
from mosaic.behavior.feature_library.id_tag_columns import IdTagColumns
from mosaic.behavior.feature_library.multi_head_classifier import (
    resolve_behaviors,
    series_targets,
)
from mosaic.core.pipeline.index import missing_outputs_error
from mosaic.core.pipeline.types import DependencyLookup, path_lookup
from mosaic.core.revision_labels import RevisionLabels
from tests.helpers import (
    GROOM,
    linked_individual,
    revision_source,
    scored_event,
    write_converted,
)


def _revision(
    tmp_path: Path,
    label_format: Literal[
        "individual_pair_v1", "multi_label_v1"
    ] = "individual_pair_v1",
) -> RevisionLabels:
    return revision_source(
        tmp_path,
        [linked_individual(1, 10, scored=(0, 20))],
        [scored_event(1, GROOM, 2, 5)],
        label_format=label_format,
    )


def test_a_lookup_of_paths_answers_the_same_paths(tmp_path: Path) -> None:
    lookup: DependencyLookup = {
        ("g", "a"): tmp_path / "a.npz",
        ("g", "b"): tmp_path / "b.npz",
    }

    assert path_lookup(lookup) == {
        ("g", "a"): tmp_path / "a.npz",
        ("g", "b"): tmp_path / "b.npz",
    }


def test_a_lookup_that_holds_a_revision_is_refused(tmp_path: Path) -> None:
    lookup: DependencyLookup = {
        ("g", "a"): tmp_path / "a.npz",
        ("g", "s"): _revision(tmp_path),
    }

    with pytest.raises(TypeError, match="revision"):
        _ = path_lookup(lookup)


def test_the_run_root_of_a_result_lookup_is_the_parent_of_its_first_output(
    tmp_path: Path,
) -> None:
    run = tmp_path / "features" / "a" / "0.1-aaaaaaaaaa"
    lookup: DependencyLookup = {("g", "s"): run / "s.parquet"}

    assert input_run_root(lookup) == run
    assert input_run_root({}) is None


def test_the_run_root_of_a_lookup_that_holds_a_revision_is_refused(
    tmp_path: Path,
) -> None:
    with pytest.raises(TypeError, match="revision"):
        _ = input_run_root({("g", "s"): _revision(tmp_path)})


def test_id_tag_columns_refuses_a_revision_in_its_labels_lookup(
    tmp_path: Path,
) -> None:
    feature = IdTagColumns()

    with pytest.raises(TypeError, match="revision"):
        _ = feature.load_state(
            Path("."), {}, {"labels": {("g", "s"): _revision(tmp_path)}}
        )


def test_the_multi_head_behaviors_and_targets_of_an_entry_read_as_its_file(
    tmp_path: Path,
) -> None:
    entry = _revision(tmp_path, "multi_label_v1")
    converted = write_converted(entry, tmp_path / "converted" / "s.npz")
    rows = pd.DataFrame({"frame": range(8), "id": 10})

    behaviors = resolve_behaviors([entry], remap=None, mask=None)
    targets = series_targets(entry, rows, behaviors=behaviors, remap=None, mask=None)

    assert behaviors == resolve_behaviors([converted], remap=None, mask=None)
    assert "groom" in [behavior.name for behavior in behaviors]
    assert (targets == 1).any()
    assert (
        targets.tolist()
        == series_targets(
            converted, rows, behaviors=behaviors, remap=None, mask=None
        ).tolist()
    )


@pytest.mark.parametrize(
    ("missing", "count"), [(1, "1 of 2"), (2, "all 2 of 2")], ids=["some", "all"]
)
def test_missing_outputs_are_counted(tmp_path: Path, missing: int, count: str) -> None:
    error = missing_outputs_error("f", "r", [tmp_path / "a.parquet"] * missing, 2)

    assert f": {count} output file(s) are missing" in str(error)
