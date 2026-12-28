"""Which entries of a converted copy a scoring counts as held out.

The scoring converts every raw file of the recipe's format that has no table, so a
study whose own conversion had not run, or had run in part, gains training entries
beside the held-out ones. Only the entries made from the held-out files are scored.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import pytest

from mosaic.core.dataset import Dataset, open_dataset
from mosaic.core.json_value import JsonValue
from mosaic.core.manifest import TracksScanSource
from mosaic.core.pipeline.graph import (
    HeldOutFiles,
    Recipe,
    ScoreAnswers,
    ScoreProtocol,
    ScoreRefused,
    ScoreResult,
    score_heldout,
)
from mosaic.core.pipeline.tracks_index import tracks_rows
from mosaic.core.pipeline.tracks_raw_index import read_tracks_raw_index
from mosaic.core.scope import Scope
from mosaic.tracking import register_ops
from tests.helpers import (
    CONVERT_TRACKS_STEP,
    calms21_dataset,
    classifier_recipe,
    scored_camera_recipe,
    scored_camera_study,
    write_calms21_npy,
    write_cameras,
    write_trex_npz,
)

register_ops()

RECIPE: Final = classifier_recipe("clf")
SCOPES: Final = {"labeled": Scope(groups=["train"])}
FRAMES: Final = 20

TREX_RECIPE: Final = Recipe.model_validate(
    {
        "schema_version": 1,
        "name": "trex",
        "steps": [
            {
                "id": "tracks",
                "type": "op",
                "kind": "convert-tracks",
                "params": {"source_format": "trex_npz"},
            },
            {
                "id": "labels",
                "type": "op",
                "kind": "convert-labels",
                "params": {"source_format": "calms21_npy"},
            },
            {
                "id": "speed",
                "type": "feature",
                "feature": "speed-angvel",
                "inputs": ["tracks"],
                "tracks": {"step": "tracks"},
            },
        ],
    }
)


def _study(base: Path, *sequences: str) -> Dataset:
    """A study of the group ``train`` whose raw files are not converted."""
    pairs = dict.fromkeys(sequences or ("s1", "s2"), FRAMES)
    return calms21_dataset(
        base / "study", {"train": {"a": pairs}}, seed=11, n_classes=2
    )


def _held_out(base: Path, groups: Mapping[str, str]) -> Path:
    """A directory of one CalMS21 file per group, holding the one sequence named."""
    folder = base / "held-out"
    for group, sequence in groups.items():
        write_calms21_npy(
            folder / f"{group}.npy", {"a": {sequence: FRAMES}}, seed=5, n_classes=2
        )
    return folder


def _score(
    study: Dataset,
    out: Path,
    held_out: Path,
    *,
    recipe: Recipe = RECIPE,
    reuse: bool = False,
    dry_run: bool = True,
    expect_plan: str | None = None,
    labels: Path | None = None,
) -> ScoreResult:
    return score_heldout(
        study,
        recipe,
        answers=ScoreAnswers(models={"clf": ["clf"]}),
        heldout=HeldOutFiles(
            tracks=held_out,
            labels=labels,
            multi_sequences_per_file=True,
            group_from="filename",
        ),
        out=out,
        protocol=ScoreProtocol(perspective=0, average_over=[0, 1]),
        step_scopes=SCOPES,
        reuse=reuse,
        dry_run=dry_run,
        expect_plan=expect_plan,
    )


def test_a_study_that_was_never_converted_scores_no_training_entry(
    tmp_path: Path,
) -> None:
    """The study's tracks are a tracker's, and its ``convert-tracks`` never ran."""
    held_out = tmp_path / "held-out"
    study = scored_camera_study(
        tmp_path / "study",
        {("train", "s1"): ["a"], ("train", "s2"): ["a"], ("test", "t1"): ["a"]},
        held_out=held_out,
    )
    document = scored_camera_recipe("clf").model_dump(mode="json")
    converted = {**CONVERT_TRACKS_STEP, "id": "converted"}
    recipe = Recipe.model_validate(
        {**document, "steps": [converted, *document["steps"]]}
    )

    result = _score(study, tmp_path / "out", held_out, recipe=recipe, dry_run=False)

    assert result.moved == []
    assert result.heldout_scope == {"groups": ["test"]}
    assert result.heldout_entries == 1
    [model] = result.models
    [member] = model.members
    assert list(member.per_group) == ["test"]
    assert any("not complete before scoring" in line for line in result.warnings)


def test_a_study_converted_in_part_scores_no_training_entry(tmp_path: Path) -> None:
    study = _study(tmp_path)
    _ = study.convert_all_tracks()
    write_calms21_npy(
        study.base_dir / "raw" / "late.npy", {"a": {"s3": FRAMES}}, n_classes=2
    )
    _ = study.scan_tracks()
    _ = study.scan_labels()

    result = _score(study, tmp_path / "out", _held_out(tmp_path, {"test": "t1"}))

    assert result.heldout_scope == {"groups": ["test"]}
    assert result.heldout_entries == 1


def test_a_group_with_training_entries_is_named_entry_by_entry(tmp_path: Path) -> None:
    held_out = _held_out(tmp_path, {"train": "h1", "test": "t1"})

    result = _score(_study(tmp_path), tmp_path / "out", held_out)

    assert result.heldout_scope == {"entries": [["test", "t1"], ["train", "h1"]]}
    assert result.heldout_entries == 2


def test_a_reused_copy_recording_training_entries_scores_the_held_out_alone(
    tmp_path: Path,
) -> None:
    study = _study(tmp_path)
    held_out = _held_out(tmp_path, {"test": "t1"})
    out = tmp_path / "out"
    first = _score(study, out, held_out)
    state_file = out / "scoring" / "state.json"
    state: dict[str, JsonValue] = json.loads(state_file.read_text(encoding="utf-8"))
    state["heldout"] = {"groups": ["test", "train"]}
    state["entries"] = 3
    _ = state_file.write_text(json.dumps(state), encoding="utf-8")

    again = _score(study, out, held_out, reuse=True)

    assert again.heldout_scope == {"groups": ["test"]}
    assert again.heldout_entries == 1
    assert again.plan_fingerprint == first.plan_fingerprint


def test_a_rerun_counts_what_a_failed_first_attempt_converted(tmp_path: Path) -> None:
    study = _study(tmp_path)
    held_out = _held_out(tmp_path, {"test1": "t1"})
    broken = held_out / "test2.npy"
    _ = broken.write_bytes(b"not a numpy file")
    out = tmp_path / "out"
    with pytest.raises(ScoreRefused, match="did not convert"):
        _ = _score(study, out, held_out)

    write_calms21_npy(broken, {"a": {"t2": FRAMES}}, n_classes=2)
    again = _score(study, out, held_out, reuse=True)

    assert again.heldout_scope == {"groups": ["test1", "test2"]}
    assert again.heldout_entries == 2


def test_a_held_out_source_that_adds_no_entry_is_refused(tmp_path: Path) -> None:
    study = _study(tmp_path)
    held_out = tmp_path / "held-out"
    held_out.mkdir()
    _ = (held_out / "notes.txt").write_text("no tracks here", encoding="utf-8")

    with pytest.raises(ScoreRefused, match="added no entry"):
        _ = _score(study, tmp_path / "out", held_out)


@pytest.mark.parametrize("linked", [False, True], ids=["the-folder", "a-symlink"])
def test_files_that_the_study_indexes_are_not_held_out(
    tmp_path: Path, linked: bool
) -> None:
    study = _study(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    write_calms21_npy(elsewhere / "extra.npy", {"a": {"x1": FRAMES}}, n_classes=2)
    study.add_scan_source(
        TracksScanSource(
            id="extra",
            path=str(elsewhere),
            patterns=("*.npy",),
            src_format="calms21_npy",
            multi_sequences_per_file=True,
            group_from="filename",
        )
    )
    _ = study.scan_tracks()
    study.remove_scan_source("tracks", "extra")
    held_out = elsewhere
    if linked:
        held_out = tmp_path / "linked"
        held_out.mkdir()
        (held_out / "extra.npy").symlink_to(elsewhere / "extra.npy")

    with pytest.raises(ScoreRefused, match="the study's raw tracks index"):
        _ = _score(study, tmp_path / "out", held_out)


def _extra_source(study: Dataset, folder: Path) -> None:
    """Index one file of *folder*, under the source ``extra``."""
    write_calms21_npy(folder / "extra.npy", {"a": {"x1": FRAMES}}, n_classes=2)
    study.add_scan_source(
        TracksScanSource(
            id="extra",
            path=str(folder),
            patterns=("*.npy",),
            src_format="calms21_npy",
            multi_sequences_per_file=True,
            group_from="filename",
        )
    )
    _ = study.scan_tracks()


def _raw_files(study: Dataset) -> list[str]:
    index = study.get_root("tracks_raw") / "index.csv"
    return sorted(row["abs_path"] for row in read_tracks_raw_index(index))


@pytest.mark.parametrize(
    ("declared", "one_file"),
    [(True, False), (False, False), (True, True)],
    ids=["declared", "undeclared", "one-file"],
)
def test_the_advice_for_a_left_over_row_keeps_the_training_rows(
    tmp_path: Path, declared: bool, one_file: bool
) -> None:
    study = _study(tmp_path)
    training = _raw_files(study)
    elsewhere = tmp_path / "elsewhere"
    if one_file:
        # A training file beside the held-out one, which no source declares either.
        beside = elsewhere / "beside.npy"
        write_calms21_npy(beside, {"a": {"b1": FRAMES}}, n_classes=2)
        training = sorted([*training, str(beside)])
    _extra_source(study, elsewhere)
    study.remove_scan_source("tracks", "extra")
    held_out = elsewhere / "extra.npy" if one_file else elsewhere
    if not declared:
        study.remove_scan_source("tracks", "calms21")

    with pytest.raises(ScoreRefused) as refused:
        _ = _score(study, tmp_path / "out", held_out)

    message = str(refused.value)
    assert "prune" not in message
    assert "--file <name>" in message
    add = f"mosaic sources add --manifest {study.manifest_path} --kind tracks"
    assert f"{add} --id leftover --path <held-out folder>" in message
    remove = f"mosaic sources remove --manifest {study.manifest_path} --kind tracks"
    assert f"{remove} --id leftover --drop-rows" in message
    # What the two commands call.
    study.add_scan_source(
        TracksScanSource(
            id="leftover",
            path=str(elsewhere),
            files=("extra.npy",) if one_file else (),
            src_format="calms21_npy",
        )
    )
    removal = study.source_removal("tracks", "leftover")
    _ = study.remove_scan_source("tracks", "leftover", removal=removal)
    _ = study.drop_claimed_rows(
        "tracks", removal.claim, series=removal.series, spared=removal.spared
    )

    assert _raw_files(study) == training
    again = _score(study, tmp_path / "again", held_out)
    assert again.heldout_scope == {"groups": ["extra"]}


def _tracked_study(base: Path, *sequences: str) -> Dataset:
    """A study whose ``train`` tracks are a tracker's, with no raw file to convert."""
    study = scored_camera_study(
        base / "study",
        {("train", sequence): ["a"] for sequence in sequences},
        held_out=base / "unused",
    )
    study.remove_scan_source("tracks", "calms21")
    (study.get_root("tracks_raw") / "index.csv").unlink()
    # The convert step of the recipe needs one raw file, of a group of its own.
    other = base / "other"
    write_calms21_npy(other / "other.npy", {"a": {"o1": FRAMES}}, n_classes=2)
    study.add_scan_source(
        TracksScanSource(
            id="other",
            path=str(other),
            patterns=("*.npy",),
            src_format="calms21_npy",
            multi_sequences_per_file=True,
            group_from="filename",
        )
    )
    _ = study.scan_tracks()
    return study


def test_a_group_with_tracked_training_entries_is_named_entry_by_entry(
    tmp_path: Path,
) -> None:
    """A group selector would take the study's entries of every tracks variant."""
    study = _tracked_study(tmp_path, "s1", "s2")
    document = scored_camera_recipe("clf").model_dump(mode="json")
    converted = {**CONVERT_TRACKS_STEP, "id": "converted"}
    recipe = Recipe.model_validate(
        {**document, "steps": [converted, *document["steps"]]}
    )

    result = _score(
        study, tmp_path / "out", _held_out(tmp_path, {"train": "h1"}), recipe=recipe
    )

    assert result.heldout_scope == {"entries": [["train", "h1"]]}


def test_a_group_with_a_video_of_the_study_is_named_entry_by_entry(
    tmp_path: Path,
) -> None:
    study = _study(tmp_path)
    write_cameras(study, {("test", "video"): ["a"]})

    result = _score(study, tmp_path / "out", _held_out(tmp_path, {"test": "t1"}))

    assert result.heldout_scope == {"entries": [["test", "t1"]]}


def test_an_entry_the_study_converted_is_refused_in_the_held_out_files(
    tmp_path: Path,
) -> None:
    held_out = _held_out(tmp_path, {"test1": "t1"})
    study = _study(tmp_path)
    study.add_scan_source(
        TracksScanSource(
            id="extra",
            path=str(held_out),
            patterns=("*.npy",),
            src_format="calms21_npy",
            multi_sequences_per_file=True,
            group_from="filename",
        )
    )
    _ = study.scan_tracks()
    _ = study.convert_all_tracks()
    study.remove_scan_source("tracks", "extra")
    write_calms21_npy(held_out / "test2.npy", {"a": {"t2": FRAMES}}, n_classes=2)

    with pytest.raises(ScoreRefused, match="'test1:t1' is already in"):
        _ = _score(study, tmp_path / "out", held_out)


def test_a_held_out_file_whose_link_target_is_gone_is_refused(tmp_path: Path) -> None:
    real = tmp_path / "real"
    held_out = tmp_path / "held-out"
    held_out.mkdir()
    for name, sequence in (("test1", "t1"), ("test2", "t2")):
        write_calms21_npy(
            real / f"{name}.npy", {"a": {sequence: FRAMES}}, seed=5, n_classes=2
        )
        (held_out / f"{name}.npy").symlink_to(real / f"{name}.npy")
    study = _study(tmp_path)
    _ = _score(study, tmp_path / "out", held_out)
    _ = (real / "test2.npy").rename(tmp_path / "moved.npy")

    with pytest.raises(ScoreRefused, match="cannot be told"):
        _ = _score(study, tmp_path / "out", held_out, reuse=True)


def test_a_sequence_name_of_a_training_file_is_refused(tmp_path: Path) -> None:
    held_out = tmp_path / "held-out"
    write_calms21_npy(
        held_out / "train.npy", {"a": {"s1": FRAMES, "h1": FRAMES}}, n_classes=2
    )

    with pytest.raises(ScoreRefused) as refused:
        _ = _score(_study(tmp_path), tmp_path / "out", held_out)

    message = str(refused.value)
    assert message.startswith("the labels cannot be converted: ")
    assert "'train:s1'" in message
    assert ".. " not in message
    assert message.count("group and") == 0
    assert message.endswith("or sequence. Then delete --out and score again")


def test_a_held_out_entry_with_the_study_s_labels_is_refused(tmp_path: Path) -> None:
    """The study tracked and labeled ``s1`` and fits on it; no file of it is new."""
    study = _tracked_study(tmp_path, "s1", "s2")
    _ = study.scan_labels()
    document = scored_camera_recipe("clf").model_dump(mode="json")
    converted = {**CONVERT_TRACKS_STEP, "id": "converted"}
    recipe = Recipe.model_validate(
        {**document, "steps": [converted, *document["steps"]]}
    )
    held_out = tmp_path / "held-out"
    labels = tmp_path / "held-labels"
    write_calms21_npy(
        held_out / "train.npy", {"a": {"s1": FRAMES, "h1": FRAMES}}, n_classes=2
    )
    write_calms21_npy(labels / "train.npy", {"a": {"h1": FRAMES}}, n_classes=2)

    for reuse in (False, True):
        with pytest.raises(ScoreRefused, match="of the held-out entry 'train:s1'"):
            _ = _score(
                study,
                tmp_path / "out",
                held_out,
                recipe=recipe,
                labels=labels,
                reuse=reuse,
            )


def test_a_held_out_entry_without_a_label_is_warned_of(tmp_path: Path) -> None:
    held_out = _held_out(tmp_path, {"test": "t1", "more": "t2"})
    labels = tmp_path / "held-labels"
    write_calms21_npy(labels / "test.npy", {"a": {"t1": FRAMES}}, n_classes=2)

    result = _score(_study(tmp_path), tmp_path / "out", held_out, labels=labels)

    assert result.heldout_entries == 2
    [line] = [line for line in result.warnings if "no labels" in line]
    assert "more:t2" in line
    assert "test:t1" not in line


def test_a_held_out_label_without_a_held_out_entry_is_warned_of(
    tmp_path: Path,
) -> None:
    """A training file of the same name wins the conversion of the tracks."""
    study = _study(tmp_path)
    extra = tmp_path / "unlabeled"
    write_calms21_npy(extra / "train.npy", {"a": {"u1": FRAMES}}, n_classes=2)
    study.add_scan_source(
        TracksScanSource(
            id="unlabeled",
            path=str(extra),
            patterns=("*.npy",),
            src_format="calms21_npy",
            multi_sequences_per_file=True,
            group_from="filename",
        )
    )
    _ = study.scan_tracks()
    held_out = tmp_path / "held-out"
    labels = tmp_path / "held-labels"
    for folder in (held_out, labels):
        write_calms21_npy(
            folder / "train.npy", {"a": {"u1": FRAMES, "h1": FRAMES}}, n_classes=2
        )

    result = _score(study, tmp_path / "out", held_out, labels=labels)

    assert result.heldout_scope == {"entries": [["train", "h1"]]}
    [line] = [line for line in result.warnings if "train:u1" in line]
    assert "Either the held-out tracks lack it" in line


def test_a_dry_run_is_scored_by_a_reuse_that_expects_its_plan(tmp_path: Path) -> None:
    held_out = tmp_path / "held-out"
    study = scored_camera_study(
        tmp_path / "study",
        {("train", "s1"): ["a"], ("train", "s2"): ["a"], ("test", "t1"): ["a"]},
        held_out=held_out,
    )
    document = scored_camera_recipe("clf").model_dump(mode="json")
    converted = {**CONVERT_TRACKS_STEP, "id": "converted"}
    recipe = Recipe.model_validate(
        {**document, "steps": [converted, *document["steps"]]}
    )
    out = tmp_path / "out"
    planned = _score(study, out, held_out, recipe=recipe)

    result = _score(
        study,
        out,
        held_out,
        recipe=recipe,
        reuse=True,
        dry_run=False,
        expect_plan=planned.plan_fingerprint,
    )

    assert result.heldout_scope == {"groups": ["test"]}
    [model] = result.models
    [member] = model.members
    assert list(member.per_group) == ["test"]


def _trex_study(base: Path, held_out: str, store: str) -> tuple[Dataset, Recipe, Path]:
    """A study with one unconverted TREx export of ``train_seq``, and a held-out one."""
    study = _study(base)
    raw = study.base_dir / "trex"
    write_trex_npz(raw / "train_seq_fish0.npz")
    study.add_scan_source(
        TracksScanSource(
            id="trex", path=str(raw), patterns=("*.npz",), src_format="trex_npz"
        )
    )
    _ = study.scan_tracks(only=["trex"])
    folder = base / "held-out"
    write_trex_npz(folder / held_out)
    document = TREX_RECIPE.model_dump(mode="json")
    if store:
        document["steps"][0]["params"].update(store=store, merge_per_sequence=False)
    return study, Recipe.model_validate(document), folder


def _score_trex(base: Path, held_out: str, store: str = "") -> ScoreResult:
    study, recipe, folder = _trex_study(base, held_out, store)
    (base / "no-labels").mkdir()
    return score_heldout(
        study,
        recipe,
        answers=ScoreAnswers(models={"speed": ["speed"]}),
        heldout=HeldOutFiles(tracks=folder / held_out, labels=base / "no-labels"),
        out=base / "out",
        protocol=ScoreProtocol(prediction_column="speed"),
        dry_run=True,
    )


@pytest.mark.parametrize("store", ["", "source"], ids=["stored", "source-rows"])
def test_a_held_out_file_of_one_sequence_is_scored_alone(
    tmp_path: Path, store: str
) -> None:
    result = _score_trex(tmp_path, "test_seq_fish0.npz", store)

    assert result.heldout_entries == 1
    assert result.heldout_scope == {"entries": [["", "test_seq"]]}


def test_a_held_out_file_of_a_converted_training_sequence_is_refused(
    tmp_path: Path,
) -> None:
    study, recipe, folder = _trex_study(tmp_path, "train_seq_fish1.npz", "")
    write_trex_npz(folder / "test_seq_fish0.npz")
    _ = study.convert_all_tracks(source_format="trex_npz")
    (tmp_path / "no-labels").mkdir()

    with pytest.raises(ScoreRefused, match="'train_seq' is already in"):
        _ = score_heldout(
            study,
            recipe,
            answers=ScoreAnswers(models={"speed": ["speed"]}),
            heldout=HeldOutFiles(
                tracks=folder, labels=tmp_path / "no-labels", patterns=("*.npz",)
            ),
            out=tmp_path / "out",
            protocol=ScoreProtocol(prediction_column="speed"),
            dry_run=True,
        )

    # Refused before the conversion, so the copy holds no table of the held-out file.
    copy = open_dataset(tmp_path / "out" / study.manifest_path.name)
    assert "test_seq" not in set(tracks_rows(copy)["sequence"])


def test_a_sequence_merged_from_study_and_held_out_files_is_refused(
    tmp_path: Path,
) -> None:
    with pytest.raises(ScoreRefused, match="from files of the held-out source and"):
        _ = _score_trex(tmp_path, "train_seq_fish1.npz")
