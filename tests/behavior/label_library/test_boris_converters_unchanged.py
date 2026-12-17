"""The two BORIS converters write the arrays and the variant ids they always wrote.

The reader they share also feeds the behavior import, and grows fields for it. Its
growth must not move a label variant or a byte of an entry's arrays. The golden holds
the labels variant id and a digest of each array of each entry, for the fixtures under
``tests/data/boris/``. Regenerate it after a deliberate change with
``MOSAIC_UPDATE_GOLDEN=1`` and read the diff.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mosaic.core.pipeline.labels_index import read_labels_index
from tests.helpers import (
    golden_path,
    make_dataset,
    read_golden,
    regenerate_command,
    updating_golden,
    write_golden,
)

GOLDEN = "boris_converter_golden.json"
FIXTURES = "boris"

PAIR_PARAMS: dict[str, object] = {
    "pair_behaviors": ["trophallaxis", "groom"],
    "subject_id_map": {"bee_0": 0, "bee_1": 1, "bee_2": 2},
}

CASES: dict[str, tuple[str, str, dict[str, object]]] = {
    "csv_pairs_csv": ("pairs.csv", "boris_aggregated_csv", {"delimiter": ","}),
    "csv_pairs_tsv": ("pairs.tsv", "boris_aggregated_csv", {}),
    "csv_points": ("points.csv", "boris_aggregated_csv", {"delimiter": ","}),
    "pickle_pairs": ("pairs.csv", "boris_pandas_pickle", {}),
    "pickle_points": ("points.csv", "boris_pandas_pickle", {}),
}


def _digest(value: object) -> str:
    array = np.asarray(value)
    text = f"{array.dtype}|{array.shape}|{json.dumps(array.tolist())}"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _record(
    tmp_path: Path, fixture: str, src_format: str, extra: dict[str, object]
) -> dict[str, object]:
    ds = make_dataset(tmp_path / "ds")
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    source = golden_path(f"{FIXTURES}/{fixture}")
    if src_format == "boris_aggregated_csv":
        _ = shutil.copy(source, uploads / source.name)
        pattern = source.name
    else:
        pattern = "boris.pkl"
        pd.read_csv(source).to_pickle(uploads / pattern)
    ds.index_labels_raw([uploads], patterns=[pattern], src_format=src_format)
    _ = ds.convert_all_labels(
        kind="behavior", source_format=src_format, params={**PAIR_PARAMS, **extra}
    )
    index = read_labels_index(ds, "behavior")
    (variant,) = {str(run_id) for run_id in index["run_id"]}
    entries: dict[str, dict[str, str]] = {}
    for _, row in index.sort_values("sequence").iterrows():
        path = ds.resolve_path(str(row["abs_path"]))
        with np.load(path, allow_pickle=True) as npz:
            entries[str(row["sequence"])] = {
                key: _digest(npz[key]) for key in sorted(npz.files)
            }
    return {"variant": variant, "entries": entries}


@pytest.fixture(scope="module")
def recorded(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    return {
        case: _record(tmp_path_factory.mktemp(case), fixture, src_format, extra)
        for case, (fixture, src_format, extra) in CASES.items()
    }


@pytest.mark.parametrize("case", sorted(CASES))
def test_a_converter_writes_the_variant_and_arrays_it_always_wrote(
    recorded: dict[str, object], case: str
) -> None:
    if updating_golden():
        write_golden(GOLDEN, recorded)

    assert recorded[case] == read_golden(GOLDEN)[case], regenerate_command(__name__)
