"""A command that names what the dataset does not hold is refused and names it.

``mosaic run``, ``mosaic convert-tracks`` and ``mosaic pipeline plan``, ``run`` and
``submit`` check the entries, groups and sequences that a caller writes out before
anything runs or is recorded. The check reads the entries the dataset may name, so a
scanned entry is allowed, and it waits for a conversion that can still add an entry.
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
from mosaic.core.pipeline.promotion import promote_correction
from mosaic.core.pipeline.tracks_index import tracks_rows
from mosaic.core.selections import save_selection
from tests.helpers import (
    MediaClip,
    add_raw_track_files,
    add_tracks_table,
    calms21_dataset,
    make_dataset,
    track_table,
    tree_snapshot,
    trex_groups_dataset,
    write_calms21_npy,
    write_media_index,
    write_trex_npz,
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


def _convert(ds: Dataset, *flags: str) -> Result:
    return _invoke(ds, "convert-tracks", *flags)


def _converted(ds: Dataset, *flags: str) -> set[tuple[str, str]]:
    """Run ``convert-tracks``, assert that it passed, and return the entries held."""
    result = _convert(ds, *flags)
    assert result.exit_code == 0, result.stdout + result.stderr
    frame = tracks_rows(ds)
    return set(zip(frame["group"], frame["sequence"], strict=True))


@pytest.fixture
def raw(tmp_path: Path) -> Dataset:
    """Raw TREx exports of ``A:one``, ``A:two`` and ``B:three``, none converted."""
    return trex_groups_dataset(tmp_path / "raw", {"A": ["one", "two"], "B": ["three"]})


@pytest.fixture
def unnamed(tmp_path: Path) -> Dataset:
    """One scanned file, group ``train``, that holds ``s1`` and ``s2`` of group ``a``."""
    pairs = {"train": {"a": {"s1": 30, "s2": 30}}}
    return calms21_dataset(tmp_path / "unnamed", pairs, seed=1)


@pytest.mark.parametrize(
    ("flags", "named"),
    [
        (("--entries", "A:one", "--entries", "A:typo"), "entries"),
        (("--entries", "A:typo"), "entries"),
        (("--groups", "A", "--groups", "typo"), "groups"),
        (("--sequences", "one", "--sequences", "typo"), "sequences"),
    ],
)
def test_convert_tracks_refuses_a_name_the_dataset_lacks(
    raw: Dataset, flags: tuple[str, ...], named: str
) -> None:
    before = tree_snapshot(raw.base_dir)

    message = _refused(raw, _convert(raw, *flags), before)

    assert f"1 of the {named} are not in the dataset: " in message
    assert "typo" in message


def test_convert_tracks_reports_the_envelope_under_json(raw: Dataset) -> None:
    result = _convert(raw, "--entries", "A:one", "--entries", "A:typo", "--json")

    assert result.exit_code == 1
    envelope = ErrorEnvelope.model_validate_json(result.stdout)
    assert envelope.kind == "not_found"
    assert envelope.detail == {"entries": ["A:typo"]}


def test_convert_tracks_refuses_a_departed_entry_of_a_selection(raw: Dataset) -> None:
    write_media_index(raw, [MediaClip(group="C", sequence="gone", filename="g.mp4")])
    _ = save_selection(raw, "day1", [("A", "one"), ("C", "gone")])
    write_media_index(raw, [])
    before = tree_snapshot(raw.base_dir)

    message = _refused(raw, _convert(raw, "--entries", "@day1"), before)

    assert "'day1'" in message
    assert "C:gone" in message


def test_convert_tracks_accepts_entries_the_raw_index_lists(raw: Dataset) -> None:
    held = _converted(raw, "--entries", "A:one", "--entries", "B:three")

    assert held == {("A", "one"), ("B", "three")}


@pytest.mark.parametrize(
    ("flags", "held"),
    [
        (("--entries", "train:s1"), {("train", "s1")}),
        (
            ("--entries", "train:s1", "--source-format", "calms21_npy"),
            {("train", "s1")},
        ),
        (("--groups", "train"), {("train", "s1"), ("train", "s2")}),
        (("--sequences", "s2"), {("train", "s2")}),
        (("--entries", "train:s1", "--no-merge-per-sequence"), {("train", "s1")}),
        (("--entries", "train:s1", "--merge-per-sequence"), {("train", "s1")}),
        (
            ("--entries", "train:s1", "--params", '{"group_from": "infile"}'),
            {("train", "s1")},
        ),
        (("--entries", "a:s1", "--group-from", "infile"), {("a", "s1")}),
        (("--groups", "a", "--group-from", "infile"), {("a", "s1"), ("a", "s2")}),
    ],
)
def test_convert_tracks_accepts_what_a_file_naming_no_sequence_may_hold(
    unnamed: Dataset, flags: tuple[str, ...], held: set[tuple[str, str]]
) -> None:
    assert _converted(unnamed, *flags) == held


@pytest.mark.parametrize(
    "flags",
    [
        ("--groups", "a"),
        ("--entries", "a:s1"),
        # The flag decides the group, so this key in --params changes nothing.
        ("--groups", "a", "--params", '{"group_from": "infile"}'),
        # The file holds no row of this format.
        ("--entries", "train:s1", "--source-format", "trex_npz"),
    ],
)
def test_convert_tracks_refuses_what_no_pending_file_may_hold(
    unnamed: Dataset, flags: tuple[str, ...]
) -> None:
    before = tree_snapshot(unnamed.base_dir)

    message = _refused(unnamed, _convert(unnamed, *flags), before)

    assert "not in the dataset" in message


def test_convert_tracks_accepts_a_derived_group_beside_named_rows(
    unnamed: Dataset,
) -> None:
    add_raw_track_files(unnamed, trex=["solo"])

    held = _converted(
        unnamed, "--groups", "a", "--sequences", "s1", "--group-from", "infile"
    )

    assert held == {("a", "s1")}


def test_convert_tracks_files_a_named_row_under_the_row_s_group(
    tmp_path: Path,
) -> None:
    """``--group-from`` derives no group for a row that names its sequence."""
    ds = make_dataset(tmp_path / "named")
    write_calms21_npy(ds.base_dir / "raw" / "s1.npy", {"a": {"s1": 30}})
    _ = ds.index_tracks_raw(
        [ds.base_dir / "raw"], patterns=["*.npy"], src_format="calms21_npy"
    )
    before = tree_snapshot(ds.base_dir)

    message = _refused(
        ds, _convert(ds, "--entries", "a:s1", "--group-from", "infile"), before
    )

    assert "a:s1" in message
    assert _converted(ds, "--entries", ":s1", "--group-from", "infile") == {("", "s1")}


def test_convert_tracks_accepts_the_rest_of_a_file_converted_in_part(
    unnamed: Dataset,
) -> None:
    _ = _converted(unnamed, "--entries", "train:s1")

    held = _converted(unnamed, "--entries", "train:s2")

    assert held == {("train", "s1"), ("train", "s2")}


def test_a_conversion_run_accepts_the_rest_of_a_file_converted_in_part(
    unnamed: Dataset,
) -> None:
    _ = _converted(unnamed, "--entries", "train:s1")

    result = _invoke(
        unnamed,
        "run",
        "--kind",
        "convert-tracks",
        "--params",
        json.dumps(CONVERT["params"]),
        "--entries",
        "train:s2",
    )

    assert result.exit_code == 0, result.stderr


def test_convert_tracks_keeps_the_scope_refusal_of_names_that_exist(
    raw: Dataset,
) -> None:
    result = _convert(raw, "--groups", "B", "--sequences", "one", "--json")

    assert result.exit_code == 1
    envelope = ErrorEnvelope.model_validate_json(result.stdout)
    assert envelope.kind != "not_found"
    assert "names no entry" in envelope.message


def test_convert_tracks_leaves_an_entry_held_only_as_media(raw: Dataset) -> None:
    write_media_index(raw, [MediaClip(group="M", sequence="clip", filename="c.mp4")])

    alone = _convert(raw, "--entries", "M:clip")
    held = _converted(raw, "--entries", "M:clip", "--entries", "A:one")

    assert alone.exit_code == 1
    assert "names no entry" in alone.stderr
    assert held == {("A", "one")}


def test_convert_tracks_reports_a_group_policy_it_does_not_know(
    unnamed: Dataset,
) -> None:
    result = _convert(unnamed, "--entries", "train:typo", "--group-from", "both")

    assert result.exit_code == 1
    assert "group_from must be" in result.stderr


def _promote(ds: Dataset, group: str, sequence: str) -> None:
    """Promote a TREx correction, which alone names its entry."""
    correction = ds.base_dir / "fix" / f"{sequence}_fish0.npz"
    write_trex_npz(correction)
    report = promote_correction(
        ds, group, sequence, correction, src_format="trex_npz", apply=True
    )
    assert report.applied


def _convert_run(ds: Dataset, params: dict[str, object], *flags: str) -> Result:
    encoded = json.dumps(params)
    return _invoke(ds, "run", "--kind", "convert-tracks", "--params", encoded, *flags)


@pytest.mark.parametrize(
    "flags",
    [("--entries", "C:corr"), ("--groups", "C"), ("--sequences", "corr")],
)
def test_convert_tracks_accepts_an_entry_that_only_a_correction_names(
    raw: Dataset, flags: tuple[str, ...]
) -> None:
    _promote(raw, "C", "corr")

    assert _converted(raw, *flags) == {("C", "corr")}


def test_a_conversion_run_accepts_an_entry_that_only_a_correction_names(
    raw: Dataset,
) -> None:
    _promote(raw, "C", "corr")

    result = _convert_run(raw, {"source_format": "trex_npz"}, "--entries", "C:corr")

    assert result.exit_code == 0, result.stderr
    frame = tracks_rows(raw)
    assert set(zip(frame["group"], frame["sequence"], strict=True)) == {("C", "corr")}


@pytest.mark.parametrize("command", ["convert-tracks", "run"])
def test_a_correction_is_accepted_beside_a_file_naming_no_sequence(
    unnamed: Dataset, command: str
) -> None:
    _promote(unnamed, "train", "s1")
    entry = ("--entries", "train:s1")

    if command == "run":
        result = _convert_run(unnamed, {"source_format": "trex_npz"}, *entry)
    else:
        result = _convert(unnamed, *entry, "--source-format", "trex_npz")

    assert result.exit_code == 0, result.stderr
    frame = tracks_rows(unnamed)
    assert set(zip(frame["group"], frame["sequence"], strict=True)) == {("train", "s1")}


def test_convert_tracks_refuses_a_correction_of_another_format(
    unnamed: Dataset,
) -> None:
    _promote(unnamed, "C", "corr")
    before = tree_snapshot(unnamed.base_dir)

    result = _convert(unnamed, "--entries", "C:corr", "--source-format", "calms21_npy")

    assert "C:corr" in _refused(unnamed, result, before)


def test_convert_tracks_leaves_out_a_name_no_file_turns_out_to_hold(
    unnamed: Dataset,
) -> None:
    result = _convert(unnamed, "--entries", "train:s1", "--entries", "train:nope")

    assert result.exit_code == 0, result.stderr
    assert "nope" not in result.stdout + result.stderr
    frame = tracks_rows(unnamed)
    assert set(zip(frame["group"], frame["sequence"], strict=True)) == {("train", "s1")}
