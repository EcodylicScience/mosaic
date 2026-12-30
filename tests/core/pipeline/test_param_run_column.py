"""The index column ``consumed_param_runs``, and an index written without it.

The column, the ``_run_references`` of ``params.json`` and the
``reference_inputs`` of ``fit_scope.json`` belong to feature definitions. Each
built-in here names a run in its params, fits or computes over it, and leaves
the three blank or absent.

A toolkit that does not know the column drops it when it rewrites an index. A
definition that names a run then computes its entries once again. A definition
without a reference and a built-in compute nothing.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Final, NamedTuple

import numpy as np
import pandas as pd
import pytest

from mosaic.behavior.feature_library.body_length import BodyLength
from mosaic.behavior.feature_library.body_scale import BodyScaleFeature
from mosaic.behavior.feature_library.extract_templates import ExtractTemplates
from mosaic.behavior.feature_library.global_kmeans import GlobalKMeansClustering
from mosaic.behavior.feature_library.global_ward import GlobalWardClustering
from mosaic.behavior.feature_library.heading import HeadingFeature
from mosaic.behavior.feature_library.label_statistics import LabelStatistics
from mosaic.behavior.feature_library.local_order_metrics import LocalOrderMetrics
from mosaic.behavior.feature_library.nearestneighbor import NearestNeighbor
from mosaic.behavior.feature_library.orientation_relative import (
    OrientationRelativeFeature,
)
from mosaic.behavior.feature_library.pair_position import PairPositionFeatures
from mosaic.behavior.feature_library.scale_to_bl import ScaleToBodyLength
from mosaic.behavior.feature_library.temporal_stacking import TemporalStackingFeature
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.definitions.define import define_feature
from mosaic.core.pipeline.definitions.scope import definition_scope
from mosaic.core.pipeline.graph.resolve import build_feature
from mosaic.core.pipeline.index import (
    feature_index,
    feature_index_path,
    feature_run_root,
)
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.types import (
    BodyScaleResult,
    Feature,
    Result,
    ResultColumn,
)
from tests.helpers import (
    CANARY_VARIABLE,
    IN_BOUT_NAME,
    IN_BOUT_SOURCE,
    MINIMAL_NAME,
    MINIMAL_SOURCE,
    Bout,
    add_tracks_variant,
    defined_dataset,
    definitions_forgotten,
    fits_noted,
    make_dataset,
    noting_loaded_entries,
    write_events,
)


@pytest.fixture(autouse=True)
def forget_loaded_definitions() -> Iterator[None]:
    """Leave no definition imported, so that no later test meets one."""
    with definitions_forgotten():
        yield


class _Built(NamedTuple):
    feature: Feature
    named: Result
    """The run that the params of ``feature`` name."""


def _ran(ds: Dataset, feature: Feature) -> Result[str]:
    result = run_feature(ds, feature, track=False)
    assert not result.failed_entries, result.failed_entries
    return Result(feature=result.feature, run_id=result.run_id)


def _named(result: Result) -> dict[str, object]:
    return {"feature": result.feature, "run_id": result.run_id}


def _pairs_and_neighbors(ds: Dataset) -> tuple[Result[str], Result[str]]:
    return _ran(ds, PairPositionFeatures()), _ran(ds, NearestNeighbor())


def _templates(ds: Dataset, pairs: Result) -> dict[str, object]:
    templates = _ran(
        ds,
        ExtractTemplates(
            inputs=ExtractTemplates.Inputs((pairs,)), params={"n_templates": 8}
        ),
    )
    return {**_named(templates), "pattern": "templates.parquet"}


def _extract_templates(ds: Dataset) -> _Built:
    pairs, neighbors = _pairs_and_neighbors(ds)
    feature = ExtractTemplates(
        inputs=ExtractTemplates.Inputs((pairs,)),
        params={"n_templates": 8, "pair_filter": _named(neighbors)},
    )
    return _Built(feature, neighbors)


def _global_kmeans(ds: Dataset) -> _Built:
    pairs, neighbors = _pairs_and_neighbors(ds)
    feature = GlobalKMeansClustering(
        inputs=GlobalKMeansClustering.Inputs((pairs,)),
        params={
            "templates": _templates(ds, pairs),
            "pair_filter": _named(neighbors),
            "k": 2,
            "n_init": 1,
        },
    )
    return _Built(feature, neighbors)


def _global_ward(ds: Dataset) -> _Built:
    pairs, neighbors = _pairs_and_neighbors(ds)
    feature = GlobalWardClustering(
        inputs=GlobalWardClustering.Inputs((pairs,)),
        params={
            "templates": _templates(ds, pairs),
            "pair_filter": _named(neighbors),
            "n_clusters": 2,
        },
    )
    return _Built(feature, neighbors)


def _temporal_stack(ds: Dataset) -> _Built:
    pairs, neighbors = _pairs_and_neighbors(ds)
    feature = TemporalStackingFeature(
        inputs=TemporalStackingFeature.Inputs((pairs,)),
        params={
            "half": 2,
            "skip": 1,
            "add_pool": False,
            "pair_filter": _named(neighbors),
        },
    )
    return _Built(feature, neighbors)


def _label_statistics(ds: Dataset) -> _Built:
    clusters = _ran(ds, _global_kmeans(ds).feature)
    feature = LabelStatistics(
        LabelStatistics.Inputs((clusters,)),
        params={"labels": ResultColumn(column="cluster").from_result(clusters)},
    )
    return _Built(feature, clusters)


def _local_order_metrics(ds: Dataset) -> _Built:
    scale = _ran(ds, BodyScaleFeature())
    feature = LocalOrderMetrics(
        params={
            "radius": 3.0,
            "radius_units": "body_scale",
            "body_scale": BodyScaleResult(feature=scale.feature, run_id=scale.run_id),
        }
    )
    return _Built(feature, scale)


def _orientation_rel(ds: Dataset) -> _Built:
    scale = _ran(ds, BodyScaleFeature())
    heading = _ran(ds, HeadingFeature())
    feature = OrientationRelativeFeature(
        inputs=OrientationRelativeFeature.Inputs(("tracks", heading)),
        params={"scale": _named(scale)},
    )
    return _Built(feature, scale)


def _scale_to_bl(ds: Dataset) -> _Built:
    lengths = _ran(ds, BodyLength())
    feature = ScaleToBodyLength(params={"body_length": _named(lengths)})
    return _Built(feature, lengths)


class _Case(NamedTuple):
    build: Callable[[Dataset], _Built]
    fits: bool
    """Whether a run of the feature writes ``fit_scope.json``."""


_CASES: Final = {
    "extract-templates": _Case(_extract_templates, fits=True),
    "global-kmeans": _Case(_global_kmeans, fits=True),
    "global-ward": _Case(_global_ward, fits=True),
    "temporal-stack": _Case(_temporal_stack, fits=False),
    "label-statistics": _Case(_label_statistics, fits=True),
    "local-order-metrics": _Case(_local_order_metrics, fits=False),
    "orientation-rel": _Case(_orientation_rel, fits=False),
    "scale-to-bl": _Case(_scale_to_bl, fits=False),
}


def _tracked(tmp_path: Path) -> Dataset:
    """Two sequences of two individuals, with the heading that pair rows need."""
    ds = make_dataset(tmp_path / "dataset")
    add_tracks_variant(ds, "v1", "a", "b", std_format="mosaic_v1")
    for path in ds.get_root("tracks").rglob("*.parquet"):
        table = pd.read_parquet(path)
        table["ANGLE"] = np.sin(table["frame"].to_numpy() / 7.0)
        table.to_parquet(path)
    return ds


@pytest.mark.parametrize("name", _CASES)
def test_a_built_in_that_names_a_run_records_nothing_about_it(
    tmp_path: Path, name: str
) -> None:
    ds = _tracked(tmp_path)
    case = _CASES[name]
    built = case.build(ds)

    result = run_feature(ds, built.feature, track=False)

    assert built.feature.name == name
    assert not result.failed_entries, result.failed_entries
    rows = feature_index(feature_index_path(ds, result.feature)).read()
    cells = [
        str(cell)
        for cell in rows[rows["run_id"] == result.run_id]["consumed_param_runs"]
    ]
    assert cells and set(cells) == {""}
    root = feature_run_root(ds, result.feature, str(result.run_id))
    params = json.loads((root / "params.json").read_text(encoding="utf-8"))
    # The params do name the run, so there is a reference to leave unrecorded.
    assert str(built.named.run_id) in json.dumps(params)
    assert "_run_references" not in params
    assert (root / "fit_scope.json").exists() == case.fits
    if case.fits:
        record = json.loads((root / "fit_scope.json").read_text(encoding="utf-8"))
        assert "reference_inputs" not in record


# --- an index written without the column -------------------------------------

COPY_NAME: Final = "below-copy"
COPY_SOURCE: Final = f'''"""The rows of its input."""

import pandas as pd

from mosaic.behavior.feature_library.feature_template__per_sequence import (
    MyPerSequenceFeature,
)
from mosaic.core.pipeline.types import Inputs, Result


class BelowCopy(MyPerSequenceFeature):
    """Copies the rows of its input."""

    name = "{COPY_NAME}"
    version = "1"

    class Inputs(Inputs[Result]):
        pass

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.copy()
'''

COUNT_NAME: Final = "below-count"
COUNT_SOURCE: Final = f'''"""The number of rows that a fit reads of its input."""

import os
import pickle
from pathlib import Path

import pandas as pd

from mosaic.core.params import Params as ParamsBase
from mosaic.core.pipeline.types import (
    DependencyLookup,
    InputStream,
    Inputs,
    Result,
)


class BelowCount:
    """Writes on each row the number of rows that the fit read."""

    name = "{COUNT_NAME}"
    version = "1"
    parallelizable = False
    scope_dependent = True
    accepts_overlap = False
    emits = "individual"
    consumed_roots = ()
    fits = True

    class Inputs(Inputs[Result]):
        pass

    class Params(ParamsBase):
        pass

    def __init__(self, inputs=None, params=None):
        self.inputs = inputs
        self.params = self.Params.from_overrides(params)
        self.rows = 0

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        path = run_root / "rows.pkl"
        if not path.exists():
            return False
        with path.open("rb") as handle:
            self.rows = pickle.load(handle)
        return True

    def fit(self, inputs: InputStream) -> None:
        with open(os.environ[{CANARY_VARIABLE!r}], "a", encoding="utf-8") as handle:
            handle.write("fit\\n")
        self.rows = sum(len(df) for _key, df in inputs())

    def save_state(self, run_root: Path) -> None:
        with (run_root / "rows.pkl").open("wb") as handle:
            pickle.dump(self.rows, handle)

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df[["frame", "time", "id", "group", "sequence"]].copy()
        out["rows"] = self.rows
        return out
'''

BOTH_KEYS: Final = ["g__s1", "g__s2"]


def _drop_column(ds: Dataset, storage: str) -> None:
    """Write the index of *storage* without ``consumed_param_runs``."""
    path = feature_index_path(ds, storage)
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows.drop(columns=["consumed_param_runs"]).to_csv(path, index=False)


def _cells(ds: Dataset, result: Result) -> list[str]:
    rows = feature_index(feature_index_path(ds, result.feature)).read()
    rows = rows[rows["run_id"] == result.run_id].sort_values("sequence")
    return [str(cell) for cell in rows["consumed_param_runs"]]


def _outputs(ds: Dataset, result: Result) -> dict[str, bytes]:
    root = feature_run_root(ds, result.feature, str(result.run_id))
    return {path.name: path.read_bytes() for path in root.glob("*.parquet")}


def _defined(tmp_path: Path, name: str, source: str) -> Dataset:
    """A dataset defining *name* and the two definitions that read its run."""
    ds = defined_dataset(tmp_path, {name: source})
    _ = define_feature(ds, COPY_NAME, COPY_SOURCE)
    _ = define_feature(ds, COUNT_NAME, COUNT_SOURCE)
    return ds


def _definition(
    ds: Dataset,
    name: str,
    params: dict[str, object] | None = None,
    reading: Result | None = None,
) -> Result:
    """Run ``def:<name>`` over the tracks, or over the run *reading*."""
    inputs = None if reading is None else [_named(reading)]
    with definition_scope(ds, load=True):
        feature = build_feature(f"def:{name}", inputs, params)
    return run_feature(ds, feature, track=False)


def _below(ds: Dataset, above: Result) -> tuple[Result, Result]:
    """Run the step below *above* and the fit below it."""
    return (
        _definition(ds, COPY_NAME, reading=above),
        _definition(ds, COUNT_NAME, reading=above),
    )


class _Marked(NamedTuple):
    """``in-bout`` over a referred run, with the runs below it."""

    ds: Dataset
    params: dict[str, object]
    marked: Result
    below: tuple[Result, Result]
    cells: list[str]
    outputs: dict[str, bytes]


def _marked_without_the_column(tmp_path: Path) -> _Marked:
    ds = _defined(tmp_path, IN_BOUT_NAME, IN_BOUT_SOURCE)
    events = write_events(ds, {"s1": [Bout(0, 2, 5)], "s2": [Bout(0, 10, 12)]})
    params: dict[str, object] = {"bouts": _named(events)}
    marked = _definition(ds, IN_BOUT_NAME, params)
    below = _below(ds, marked)
    cells = _cells(ds, marked)
    assert len(cells) == 2
    assert all(cell.startswith("bouts=") for cell in cells)
    outputs = _outputs(ds, marked)
    _drop_column(ds, marked.feature)
    return _Marked(ds, params, marked, below, cells, outputs)


def test_a_definition_computed_first_leaves_the_runs_below_it_served(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, canary: Path
) -> None:
    ds, params, marked, below, cells, outputs = _marked_without_the_column(tmp_path)
    loaded = noting_loaded_entries(monkeypatch)

    _ = _definition(ds, IN_BOUT_NAME, params)

    assert sorted(loaded) == BOTH_KEYS
    assert (_cells(ds, marked), _outputs(ds, marked)) == (cells, outputs)
    loaded.clear()
    _ = _definition(ds, IN_BOUT_NAME, params)
    again = _below(ds, marked)
    assert loaded == []
    assert [(run.run_id, run.cache_hit) for run in again] == [
        (run.run_id, True) for run in below
    ]
    assert fits_noted(canary) == 1


def test_the_runs_below_compared_first_are_computed_again_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, canary: Path
) -> None:
    ds, params, marked, _, cells, _ = _marked_without_the_column(tmp_path)
    loaded = noting_loaded_entries(monkeypatch)

    def computed() -> tuple[set[str], int, int]:
        """The entries that the two runs below load, their loads, and the fits."""
        loaded.clear()
        _ = _below(ds, marked)
        return set(loaded), len(loaded), fits_noted(canary)

    assert computed() == (set(BOTH_KEYS), 4, 2)
    assert computed() == (set(), 0, 2)

    loaded.clear()
    _ = _definition(ds, IN_BOUT_NAME, params)

    assert sorted(loaded) == BOTH_KEYS
    assert _cells(ds, marked) == cells
    assert computed() == (set(BOTH_KEYS), 4, 3)
    assert computed() == (set(), 0, 3)


def test_a_definition_without_a_reference_computes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, canary: Path
) -> None:
    ds = _defined(tmp_path, MINIMAL_NAME, MINIMAL_SOURCE)
    above = _definition(ds, MINIMAL_NAME)
    _ = _below(ds, above)
    _drop_column(ds, above.feature)
    loaded = noting_loaded_entries(monkeypatch)

    runs = (*_below(ds, above), _definition(ds, MINIMAL_NAME), *_below(ds, above))

    assert loaded == []
    assert all(run.cache_hit for run in runs)
    assert fits_noted(canary) == 1


@pytest.mark.parametrize("name", _CASES)
def test_a_built_in_that_names_a_run_computes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    ds = _tracked(tmp_path)
    case = _CASES[name]
    built = case.build(ds)
    first = run_feature(ds, built.feature, track=False)
    root = feature_run_root(ds, first.feature, str(first.run_id))
    record = root / "fit_scope.json"
    fit = record.read_bytes() if case.fits else None
    for storage in ds.get_root("features").iterdir():
        _drop_column(ds, storage.name)
    loaded = noting_loaded_entries(monkeypatch)

    again = run_feature(ds, built.feature, track=False)

    assert (again.run_id, again.cache_hit, loaded) == (first.run_id, True, [])
    assert (record.read_bytes() if case.fits else None) == fit
