"""A command that names what the dataset does not hold is refused and names it.

``mosaic run`` and ``mosaic pipeline plan``, ``run`` and ``submit`` check the
entries, groups and sequences that a caller writes out before anything runs or is
recorded. The check reads the entries the dataset may name, so a scanned entry is
allowed, and it waits for a conversion that can still add an entry.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from mosaic.cli import app
from mosaic.core.dataset import Dataset
from mosaic.core.manifest import DatasetLink
from mosaic.core.pipeline.error_envelope import ErrorEnvelope
from mosaic.core.selections import save_selection
from tests.helpers import (
    MediaClip,
    add_raw_track_files,
    add_tracks_table,
    calms21_dataset,
    make_dataset,
    track_table,
    tree_snapshot,
    write_media_index,
)

runner = CliRunner()

CONVERT = {
    "id": "convert",
    "type": "op",
    "kind": "convert-tracks",
    "params": {"source_format": "calms21_npy", "group_from": "filename"},
}
SPEED = {
    "id": "speed",
    "type": "feature",
    "feature": "speed-angvel",
    "inputs": ["tracks"],
}
RECIPE = {"schema_version": 1, "name": "speed", "steps": [SPEED]}
CONVERTING = {
    "schema_version": 1,
    "name": "from-raw",
    "steps": [CONVERT, {**SPEED, "tracks": {"step": "convert"}}],
}


@pytest.fixture
def held(tmp_path: Path) -> Dataset:
    """Two sequences of group ``A`` and one of group ``B``, tracked."""
    ds = make_dataset(tmp_path / "ds")
    for group, sequence in (("A", "one"), ("A", "two"), ("B", "three")):
        table = track_table(group, sequence, n_rows=40)
        add_tracks_table(ds, "trex", table, n_rows=40, std_format="mosaic_v1")
    return ds


def _invoke(ds: Dataset, *arguments: str) -> Result:
    return runner.invoke(app, [*arguments, "--manifest", str(ds.manifest_path)])


def _run(ds: Dataset, *flags: str) -> Result:
    return _invoke(ds, "run", "--feature", "speed-angvel", *flags)


def _pipeline(ds: Dataset, verb: str, *flags: str, recipe: object = RECIPE) -> Result:
    return _invoke(ds, "pipeline", verb, "--recipe", json.dumps(recipe), *flags)


def _refused(ds: Dataset, result: Result, before: object) -> str:
    """Assert that *result* refused and wrote nothing, and return its message."""
    assert result.exit_code == 1, result.stdout + result.stderr
    assert tree_snapshot(ds.base_dir) == before
    return result.stderr


@pytest.mark.parametrize(
    ("flags", "named"),
    [
        (("--entries", "A:one", "--entries", "A:typo"), "entries"),
        (("--entries", "A:typo"), "entries"),
        (("--groups", "A", "--groups", "typo"), "groups"),
        (("--sequences", "one", "--sequences", "typo"), "sequences"),
        (("--scope", '{"entries": [["A", "typo"]]}'), "entries"),
    ],
)
def test_a_feature_run_refuses_a_name_the_dataset_lacks(
    held: Dataset, flags: tuple[str, ...], named: str
) -> None:
    before = tree_snapshot(held.base_dir)

    message = _refused(held, _run(held, *flags), before)

    assert f"1 of the {named} are not in the dataset: " in message
    assert "typo" in message


def test_groups_and_sequences_that_select_no_entry_together_are_refused(
    held: Dataset,
) -> None:
    before = tree_snapshot(held.base_dir)

    message = _refused(held, _run(held, "--groups", "B", "--sequences", "one"), before)

    assert "no entry of the dataset" in message


def test_the_message_lists_five_names_and_counts_the_rest(held: Dataset) -> None:
    flags = [part for index in range(7) for part in ("--entries", f"A:x{index}")]
    before = tree_snapshot(held.base_dir)

    message = _refused(held, _run(held, *flags), before)

    assert "7 of the entries" in message
    assert "A:x4 and 2 more." in message
    assert "A:x5" not in message


def test_a_comma_in_a_name_points_at_repeating_the_option(held: Dataset) -> None:
    before = tree_snapshot(held.base_dir)

    message = _refused(held, _run(held, "--entries", "A:one,A:two"), before)

    assert "repeating the option" in message
    assert "@NAME" in message


def test_a_refused_run_reports_the_envelope_under_json(held: Dataset) -> None:
    result = _run(held, "--entries", "A:typo", "--json")

    assert result.exit_code == 1
    envelope = ErrorEnvelope.model_validate_json(result.stdout)
    assert envelope.kind == "not_found"
    assert envelope.detail == {"entries": ["A:typo"]}


def test_an_op_run_refuses_a_name_the_dataset_lacks(held: Dataset) -> None:
    before = tree_snapshot(held.base_dir)
    result = _invoke(
        held,
        "run",
        "--kind",
        "resample-tracks",
        "--params",
        '{"target_fps": 10.0}',
        "--entries",
        "A:one",
        "--entries",
        "A:typo",
    )

    assert "A:typo" in _refused(held, result, before)


def test_a_selection_whose_entry_has_left_is_refused_by_name(held: Dataset) -> None:
    write_media_index(held, [MediaClip(group="C", sequence="gone", filename="g.mp4")])
    _ = save_selection(held, "day1", [("A", "one"), ("C", "gone")])
    write_media_index(held, [])
    before = tree_snapshot(held.base_dir)

    message = _refused(held, _run(held, "--entries", "@day1"), before)

    assert "'day1'" in message
    assert "C:gone" in message


@pytest.mark.parametrize("verb", ["plan", "submit", "run"])
@pytest.mark.parametrize(
    "flags",
    [
        ("--entry", "A:one", "--entry", "A:typo"),
        ("--group", "typo"),
        ("--step-scope", 'speed={"entries": [["A", "one"], ["A", "typo"]]}'),
        ("--step-scope", 'speed={"sequences": ["one", "typo"]}'),
    ],
)
def test_a_pipeline_command_refuses_a_name_the_dataset_lacks(
    held: Dataset, verb: str, flags: tuple[str, ...]
) -> None:
    before = tree_snapshot(held.base_dir)

    message = _refused(held, _pipeline(held, verb, *flags), before)

    assert "not in the dataset" in message
    assert "typo" in message


def test_a_refused_step_scope_names_its_step(held: Dataset) -> None:
    result = _pipeline(
        held, "plan", "--step-scope", 'speed={"groups": ["typo"]}', "--json"
    )

    assert result.exit_code == 1
    envelope = ErrorEnvelope.model_validate_json(result.stdout)
    assert envelope.step == "speed"
    assert "'speed'" in envelope.message


def test_a_scanned_entry_is_not_refused(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "scanned")
    add_raw_track_files(ds, trex=["s1"])

    result = _pipeline(ds, "plan", "--entry", "s1", recipe=CONVERTING)

    assert "not in the dataset" not in result.stderr


def test_a_conversion_that_can_add_the_entry_is_not_refused(tmp_path: Path) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 30}}}, seed=1)

    result = _pipeline(ds, "plan", "--entry", "train:a/s1", recipe=CONVERTING)

    assert result.exit_code == 0, result.stderr


def test_a_group_that_no_pending_file_can_hold_is_refused(tmp_path: Path) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 30}}}, seed=1)
    before = tree_snapshot(ds.base_dir)

    result = _pipeline(ds, "plan", "--group", "typo", recipe=CONVERTING)

    assert "typo" in _refused(ds, result, before)


def test_a_converted_file_adds_nothing_more(tmp_path: Path) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 30}}}, seed=1)
    _ = ds.convert_all_tracks(group_from="filename")
    before = tree_snapshot(ds.base_dir)

    result = _pipeline(ds, "plan", "--entry", "train:typo", recipe=CONVERTING)

    assert "train:typo" in _refused(ds, result, before)


def test_a_feature_run_does_not_wait_for_a_conversion(tmp_path: Path) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 30}}}, seed=1)
    before = tree_snapshot(ds.base_dir)

    message = _refused(ds, _run(ds, "--entries", "train:typo"), before)

    assert "no sequence before conversion" in message


def test_a_conversion_run_is_not_refused_for_an_unlisted_entry(
    tmp_path: Path,
) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 30}}}, seed=1)

    result = _invoke(
        ds,
        "run",
        "--kind",
        "convert-tracks",
        "--params",
        json.dumps(CONVERT["params"]),
        "--groups",
        "train",
    )

    assert result.exit_code == 0, result.stderr


def test_an_entry_of_a_linked_dataset_is_not_refused(
    held: Dataset, tmp_path: Path
) -> None:
    copy = make_dataset(tmp_path / "copy")
    _ = copy.add_link(DatasetLink(id="source", path=str(held.base_dir)))

    result = _pipeline(copy, "plan", "--entry", "A:one")

    assert "not in the dataset" not in result.stderr


def test_a_nameless_entry_is_held_under_its_indexed_key(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "nameless")
    write_media_index(ds, [MediaClip(sequence="", filename="clip.mp4")])

    result = _pipeline(ds, "plan", "--entry", ":")

    assert "not in the dataset" not in result.stderr


def test_a_plan_accepts_a_group_it_is_asked_to_assume(held: Dataset) -> None:
    result = _pipeline(
        held, "plan", "--group", "A", "--group", "later", "--assume-added", "later"
    )

    assert result.exit_code == 0, result.stderr
