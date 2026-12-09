"""The CalMS21 labels read a ``.json`` file under the format that names it."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from mosaic.behavior.label_library.calms21_behavior import (
    CalMS21BehaviorConverter,
    CalMS21BehaviorParams,
)
from mosaic.core.label_converter import get_label_converter
from tests.helpers import make_dataset, write_calms21_json, write_calms21_npy

_SEQUENCES = {"annotator": {"task1/train/m1": 4, "task1/train/m2": 5}}


def test_calms21_json_is_registered_beside_calms21_npy() -> None:
    npy = get_label_converter("calms21_npy", "behavior")
    js = get_label_converter("calms21_json", "behavior")

    assert isinstance(npy, CalMS21BehaviorConverter)
    assert isinstance(js, CalMS21BehaviorConverter)
    assert type(npy).src_format == "calms21_npy"
    assert type(js).src_format == "calms21_json"
    assert type(npy).Params is type(js).Params


def test_the_two_formats_convert_the_same_sequences_to_the_same_labels(
    tmp_path: Path,
) -> None:
    write_calms21_npy(tmp_path / "a.npy", _SEQUENCES, seed=3, n_classes=3)
    write_calms21_json(tmp_path / "a.json", _SEQUENCES, seed=3, n_classes=3)
    params = CalMS21BehaviorParams()

    from_npy = get_label_converter("calms21_npy", "behavior").convert(
        tmp_path / "a.npy", params, {"group": ""}
    )
    from_json = get_label_converter("calms21_json", "behavior").convert(
        tmp_path / "a.json", params, {"group": ""}
    )

    assert [entry.sequence for entry in from_json] == [
        "task1__train__m1",
        "task1__train__m2",
    ]
    assert [entry.sequence for entry in from_json] == [
        entry.sequence for entry in from_npy
    ]
    for js, npy in zip(from_json, from_npy, strict=True):
        assert np.array_equal(
            np.asarray(js.payload["labels"], dtype=int),
            np.asarray(npy.payload["labels"], dtype=int),
        )


def test_a_labels_source_declared_calms21_json_converts(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds", save=False, ensure_roots=False)
    uploads = tmp_path / "uploads"
    write_calms21_json(uploads / "a.json", _SEQUENCES, seed=3, n_classes=3)
    ds.index_labels_raw([uploads], patterns=["*.json"], src_format="calms21_json")

    ds.convert_all_labels(kind="behavior", source_format="calms21_json")

    assert sorted(ds.get_root("labels").rglob("*.npz"))


def test_the_label_converter_parses_its_file_once_per_conversion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    path = tmp_path / "a.json"
    write_calms21_json(path, _SEQUENCES)
    calls: list[object] = []
    real_load: Callable[..., object] = json.load

    def counting(*args: object, **kwargs: object) -> object:
        calls.append(args[0])
        return real_load(*args, **kwargs)

    monkeypatch.setattr(json, "load", counting)
    converter = get_label_converter("calms21_json", "behavior")

    _ = converter.convert(path, CalMS21BehaviorParams(), {"group": ""})

    assert len(calls) == 1
