"""A BORIS pair behavior is written to both partners, or refused.

``pair_behaviors`` names behaviors that belong to two subjects. The partner of
such an event is the value of its modifiers that names another subject of the
same observation. The converter writes ``[s, p]`` and ``[p, s]`` on every frame
of the event, and refuses an event whose partner cannot be resolved instead of
writing it as ``[s, -1]``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mosaic.behavior.label_library.boris_aggregated_csv import (
    BorisAggregatedCSVConverter,
    BorisAggregatedCSVParams,
)
from mosaic.behavior.label_library.boris_pandas_pickle import (
    BorisPandasPickleConverter,
    BorisPandasPickleParams,
)
from mosaic.core.label_converter import LabelEntry

_MODIFIERS = "Modifiers (empty if none)"
_SUBJECT_IDS = {"bee_0": 0, "bee_1": 1, "bee_2": 2}


def _event(
    subject: str,
    behavior: str,
    start: float,
    stop: float,
    modifiers: str = "",
    observation: str = "obs",
) -> dict[str, object]:
    return {
        "Observation id": observation,
        "Subject": subject,
        "Behavior": behavior,
        "Behavioral category": "social",
        "Modifiers (empty if none)": modifiers,
        "Behavior type": "STATE",
        "Start (s)": start,
        "Stop (s)": stop,
        "FPS": 2.0,
    }


def _convert(
    kind: str,
    tmp_path: Path,
    events: list[dict[str, object]],
    **params: object,
) -> dict[str, LabelEntry]:
    """Convert *events* with the CSV or the pickle converter, by sequence."""
    table = pd.DataFrame(events)
    if kind == "csv":
        path = tmp_path / "boris.tsv"
        table.to_csv(path, sep="\t", index=False)
        entries = BorisAggregatedCSVConverter().convert(
            path, BorisAggregatedCSVParams.model_validate(params), {"group": ""}
        )
    else:
        path = tmp_path / "boris.pkl"
        table.to_pickle(path)
        entries = BorisPandasPickleConverter().convert(
            path, BorisPandasPickleParams.model_validate(params), {"group": ""}
        )
    return {entry.sequence: entry for entry in entries}


def _array(entry: LabelEntry, key: str) -> np.ndarray:
    return np.asarray(entry.payload[key])


KINDS = pytest.mark.parametrize("kind", ["csv", "pickle"])


@KINDS
def test_a_pair_event_is_written_in_both_orders_on_every_frame(
    kind: str, tmp_path: Path
) -> None:
    entries = _convert(
        kind,
        tmp_path,
        [
            _event("bee_0", "trophallaxis", 1.0, 2.0, "bee_1|slow"),
            _event("bee_1", "approach", 0.0, 0.5),
        ],
        subject_id_map=_SUBJECT_IDS,
        pair_behaviors=["trophallaxis"],
    )

    entry = entries["obs__bee_0"]
    assert _array(entry, "frames").tolist() == [2, 2, 3, 3, 4, 4]
    assert _array(entry, "individual_ids").tolist() == [[0, 1], [1, 0]] * 3
    assert set(_array(entry, "labels").tolist()) == {2}


@KINDS
def test_an_individual_behavior_stays_one_directed_entry(
    kind: str, tmp_path: Path
) -> None:
    entries = _convert(
        kind,
        tmp_path,
        [
            _event("bee_0", "trophallaxis", 1.0, 2.0, "bee_1"),
            _event("bee_0", "approach", 3.0, 3.5),
            _event("bee_1", "approach", 0.0, 0.5, "bee_2"),
        ],
        subject_id_map=_SUBJECT_IDS,
        pair_behaviors=["trophallaxis"],
    )

    approach = int(
        np.flatnonzero(_array(entries["obs__bee_0"], "label_names") == "approach")[0]
    )
    own = entries["obs__bee_0"]
    individual = _array(own, "labels") == approach
    assert _array(own, "individual_ids")[individual].tolist() == [[0, -1]] * 2
    # A modifier on an individual behavior is not a partner.
    assert _array(entries["obs__bee_1"], "individual_ids").tolist() == [[1, -1]] * 2


@KINDS
def test_a_conversion_without_pair_behaviors_writes_the_arrays_it_always_did(
    kind: str, tmp_path: Path
) -> None:
    entries = _convert(
        kind,
        tmp_path,
        [
            _event("bee_0", "trophallaxis", 1.0, 2.0, "bee_1"),
            _event("bee_1", "approach", 0.0, 0.5),
        ],
        subject_id_map=_SUBJECT_IDS,
    )

    assert _array(entries["obs__bee_0"], "frames").tolist() == [2, 3, 4]
    assert _array(entries["obs__bee_0"], "individual_ids").tolist() == [[0, -1]] * 3
    assert _array(entries["obs__bee_1"], "frames").tolist() == [0, 1]
    assert _array(entries["obs__bee_1"], "individual_ids").tolist() == [[1, -1]] * 2


@KINDS
@pytest.mark.parametrize(
    ("modifiers", "why"),
    [
        ("slow", "no partner"),
        ("", "no partner"),
        ("bee_0", "no partner"),
        ("bee_1|bee_2", "several partners"),
        ("bee_9", "no partner"),
    ],
)
def test_an_unresolvable_partner_is_refused_with_the_event_named(
    kind: str, tmp_path: Path, modifiers: str, why: str
) -> None:
    events = [
        _event("bee_0", "trophallaxis", 1.5, 2.0, modifiers),
        _event("bee_1", "approach", 0.0, 0.5),
        _event("bee_2", "approach", 0.0, 0.5),
    ]

    with pytest.raises(ValueError, match=why) as caught:
        _ = _convert(
            kind,
            tmp_path,
            events,
            subject_id_map=_SUBJECT_IDS,
            pair_behaviors=["trophallaxis"],
        )

    message = str(caught.value)
    for named in ("'obs'", "'bee_0'", "'trophallaxis'", "1.5"):
        assert named in message


@KINDS
def test_a_partner_named_only_in_another_observation_is_not_a_partner(
    kind: str, tmp_path: Path
) -> None:
    events = [
        _event("bee_0", "trophallaxis", 1.0, 2.0, "bee_1"),
        _event("bee_1", "approach", 0.0, 0.5, observation="other"),
    ]

    with pytest.raises(ValueError, match="no partner"):
        _ = _convert(
            kind,
            tmp_path,
            events,
            subject_id_map=_SUBJECT_IDS,
            pair_behaviors=["trophallaxis"],
        )


@KINDS
@pytest.mark.parametrize(
    "subject_id_map", [None, {"bee_0": 0}, {"bee_1": 1}, {"bee_0": 3, "bee_1": 3}]
)
def test_a_subject_or_partner_without_a_distinct_id_is_refused(
    kind: str, tmp_path: Path, subject_id_map: dict[str, int] | None
) -> None:
    events = [
        _event("bee_0", "trophallaxis", 1.0, 2.0, "bee_1"),
        _event("bee_1", "approach", 0.0, 0.5),
    ]

    with pytest.raises(ValueError, match="'trophallaxis'") as caught:
        _ = _convert(
            kind,
            tmp_path,
            events,
            subject_id_map=subject_id_map,
            pair_behaviors=["trophallaxis"],
        )

    assert "subject_id_map" in str(caught.value)


def test_both_converters_move_to_the_version_that_writes_pairs() -> None:
    assert BorisAggregatedCSVConverter.version == "0.6"
    assert BorisPandasPickleConverter.version == "0.6"
