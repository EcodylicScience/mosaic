"""One dataset and recipe that run alike whether or not the tracks tables are stored.

:func:`source_store_dataset` scans four raw files of one continuous recording, and
:func:`store_recipe` converts them with one ``store`` value and runs every kind of
step over them: one per entry, one with overlap, one that reads a recording
series, one with a fit and one of two inputs.
"""

from __future__ import annotations

from collections.abc import Collection, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Final, override

import pandas as pd

from mosaic.core.dataset import Dataset
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.graph import Recipe, read_recipe
from mosaic.core.pipeline.parquet_reader import read_footer
from mosaic.core.pipeline.source_cells import TrackStorage
from tests.helpers.catalogs import registered_features
from tests.helpers.converters import registered_read_converters, scanned_read_dataset
from tests.helpers.pair_inputs import ReceivedRowsFeature, TracksFeature
from tests.helpers.series_features import UntilBreakReader, WidthReader
from tests.helpers.stand_in_features import TracksFit
from tests.helpers.summary_joins import JoinAlpha, JoinConsumer

STORE_SEQUENCES: Final = ("s1", "s2", "s3", "s4")
"""The entries of :func:`source_store_dataset`, in the order of their frames."""


class FrameTypesReader(TracksFeature):
    """Writes the types and the index of the table that its ``apply`` received."""

    name = "test-frame-types"

    @override
    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        types = ",".join(f"{name}:{df[name].dtype}" for name in sorted(df.columns))
        table = df[["frame", "id", "X", "note"] if "note" in df else ["frame", "id"]]
        return table.assign(types=types, index=",".join(map(str, df.index)))


_STEPS: Final[dict[str, dict[str, JsonValue]]] = {
    "types": {"feature": FrameTypesReader.name},
    "overlap": {
        "feature": ReceivedRowsFeature.name,
        "run": {"overlap_frames": 3},
    },
    "series": {"feature": WidthReader.name, "params": {"series": "recording"}},
    "stream": {
        "feature": UntilBreakReader.name,
        "params": {"series": "recording"},
    },
    "fit": {"feature": TracksFit.name},
    "alpha": {"feature": JoinAlpha.name},
    "joined": {
        "feature": JoinConsumer.name,
        "inputs": ["tracks", {"step": "alpha"}],
    },
}

STORE_STEPS: Final = ("types", "overlap", "series", "fit", "alpha", "joined")
"""The feature steps of :func:`store_recipe` by default, in their order.

``stream``, a reader of a series up to its next break, can be asked for too.
"""


@contextmanager
def registered_store_plugins() -> Generator[None]:
    """Register the converters and the features of the datasets here."""
    features = (
        FrameTypesReader,
        ReceivedRowsFeature,
        WidthReader,
        UntilBreakReader,
        TracksFit,
        JoinAlpha,
        JoinConsumer,
    )
    with registered_read_converters(), registered_features(*features):
        yield


def source_store_dataset(root: Path, src_format: str = "read__companion") -> Dataset:
    """Four scanned raw files of one continuous recording, unconverted."""
    ds = scanned_read_dataset(
        root,
        STORE_SEQUENCES,
        src_format=src_format,
        columns={"arena": "a", "feat_a": 1.0, "beta": 2.0},
    )
    ds.set_continuous_groups(["g"])
    return ds


def store_recipe_payload(
    store: TrackStorage,
    src_format: str = "read__companion",
    steps: Collection[str] = STORE_STEPS,
) -> dict[str, JsonValue]:
    """The document of a recipe that converts with *store* and runs *steps*."""
    convert: dict[str, JsonValue] = {
        "id": "convert",
        "type": "op",
        "kind": "convert-tracks",
        "params": {"source_format": src_format, "store": store},
    }
    features: list[JsonValue] = [
        {
            "id": step,
            "type": "feature",
            "inputs": ["tracks"],
            "tracks": {"step": "convert"},
            **_STEPS[step],
        }
        for step in _STEPS
        if step in steps
    ]
    return {"steps": [convert, *features]}


def store_recipe(
    store: TrackStorage,
    src_format: str = "read__companion",
    steps: Collection[str] = STORE_STEPS,
) -> Recipe:
    """The recipe of :func:`store_recipe_payload`."""
    return read_recipe(store_recipe_payload(store, src_format, steps))


def feature_tables(ds: Dataset) -> dict[str, pd.DataFrame]:
    """Each output table of each feature run of *ds*, by its path under ``features``."""
    root = ds.get_root("features")
    return {
        path.relative_to(root).as_posix(): pd.read_parquet(path)
        for path in sorted(root.rglob("*.parquet"))
    }


def assert_same_feature_outputs(ds: Dataset, expected: Dataset) -> None:
    """Assert that *ds* holds the feature outputs of *expected*, by content and type.

    Compares the path, the arrow types of the columns and the values of each output
    table, the bytes of each fit's state, and the rows of each feature index apart
    from their times.
    """
    root, expected_root = ds.get_root("features"), expected.get_root("features")
    tables, expected_tables = feature_tables(ds), feature_tables(expected)
    assert sorted(tables) == sorted(expected_tables)
    for name, table in tables.items():
        columns = read_footer(root / name).columns
        assert columns == read_footer(expected_root / name).columns, name
        pd.testing.assert_frame_equal(table, expected_tables[name], check_exact=True)
    states = {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob(TracksFit.state_file)
    }
    assert states == {
        path.relative_to(expected_root).as_posix(): path.read_bytes()
        for path in expected_root.rglob(TracksFit.state_file)
    }
    indexes, expected_indexes = _feature_indexes(ds), _feature_indexes(expected)
    assert sorted(indexes) == sorted(expected_indexes)
    for name, rows in indexes.items():
        pd.testing.assert_frame_equal(rows, expected_indexes[name], check_exact=True)


def _feature_indexes(ds: Dataset) -> dict[str, pd.DataFrame]:
    """The rows of each feature index of *ds* by sequence, without their times."""
    root = ds.get_root("features")
    return {
        path.relative_to(root).as_posix(): pd.read_csv(path)
        .drop(columns=["started_at", "finished_at"])
        .sort_values("sequence", ignore_index=True)
        for path in sorted(root.glob("*/index.csv"))
    }
