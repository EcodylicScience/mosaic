"""The multi-head classifier: its behaviors, categories and targets, and its fits.

The first sections test functions of the classifier's module that run before any
network does, so they read label files and tables and need no torch. The sections
from "Fitting" on train real networks on the CPU, a few parameters wide and a few
dozen steps long. A job without torch skips them, and CI's ``identity`` job runs
them.
"""

from __future__ import annotations

import logging
import zlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from mosaic.behavior.feature_library.classifier_common import (
    FOLD_TABLE_FILE,
    deal_folds,
    read_fold_table,
)
from mosaic.behavior.feature_library import multi_head_classifier as module
from mosaic.behavior.feature_library.multi_head_classifier import (
    Behavior,
    MultiHeadClassifier,
    MultiHeadClassifierBundle,
    MultiHeadClassifierModelArtifact,
    entry_category,
    output_class_weights,
    resolve_behaviors,
    series_targets,
    train_categories,
)
from mosaic.behavior.feature_library.sequence_classifier import SequenceClassifier
from mosaic.behavior.feature_library.sequence_heads import TcnConfig, network_reach
from mosaic.behavior.feature_library.sequence_training import OutputBlocks
from mosaic.core.helpers import make_entry_key
from mosaic.core.pipeline.fit_scope import reported_fit_entries
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.types import InputStream, Result
from tests.helpers import (
    Interval,
    MULTI_HEAD_ENTRIES,
    MULTI_HEAD_FEATURES,
    MULTI_HEAD_FRAMES,
    MULTI_HEAD_NAMES,
    MultiHeadEntry,
    TemplatesStudy,
    add_feature_run,
    add_multi_head_labels,
    assert_preflight_counts_the_estimate,
    assert_preflight_precedes_the_runs,
    builds_before_training,
    entry_error_lines,
    make_dataset,
    multi_head_intervals,
    multi_head_table,
    write_multi_label_labels,
    write_templates_study,
)

LOGGER = "mosaic.behavior.feature_library.multi_head_classifier"
ALPHA: MultiHeadEntry = MULTI_HEAD_ENTRIES[0]
BETA: MultiHeadEntry = MULTI_HEAD_ENTRIES[2]
BEHAVIORS = (
    Behavior(0, "chase", "pair"),
    Behavior(1, "attack", "pair"),
    Behavior(2, "groom", "self"),
)
"""The behaviors of the helper's labels: ids in an order the alphabet does not follow."""


@pytest.fixture
def study(tmp_path: Path) -> dict[MultiHeadEntry, Path]:
    """The label file of each entry of the helper's dataset."""
    return add_multi_head_labels(make_dataset(tmp_path))


def _file(
    tmp_path: Path,
    name: str,
    names: Sequence[str],
    bouts: Sequence[Interval],
    scored: Sequence[Interval],
) -> Path:
    return write_multi_label_labels(
        tmp_path / f"{name}.npz",
        bouts,
        scored,
        names=names,
        group="g",
        sequence=name,
    )


def _scoring(
    tmp_path: Path,
    name: str,
    names: Sequence[str],
    *,
    pair: Sequence[int] = (),
    one: Sequence[int] = (),
) -> Path:
    """A file that scores each id of *pair* between mice 0 and 1 and each of *one* on mouse 0."""
    scored: list[Interval] = [(0, 1, label, 0, 20) for label in pair]
    scored += [(0, -1, label, 0, 20) for label in one]
    return _file(tmp_path, name, names, [], scored)


def _rows(
    entry: MultiHeadEntry, perspective: int, *, pair: bool = True
) -> pd.DataFrame:
    table = multi_head_table(entry, pair=pair)
    column = "perspective" if pair else "id"
    return table.loc[table[column] == perspective].reset_index(drop=True)


def _frames(start: int, end: int) -> npt.NDArray[np.int8]:
    """A column of the labels: 1 on ``[start, end)``, 0 elsewhere."""
    column = np.zeros(MULTI_HEAD_FRAMES, dtype=np.int8)
    column[start:end] = 1
    return column


# --- The behaviors ---------------------------------------------------------------


def test_the_behaviors_are_ordered_by_id_with_the_kind_each_file_scores(
    study: dict[MultiHeadEntry, Path],
) -> None:
    behaviors = resolve_behaviors(list(study.values()), remap=None, mask=None)

    assert behaviors == BEHAVIORS
    assert [behavior.name for behavior in behaviors] != sorted(MULTI_HEAD_NAMES)


def test_the_behaviors_are_the_union_of_the_files(tmp_path: Path) -> None:
    narrow = _scoring(tmp_path, "narrow", ("p", "q"), pair=(0,))
    wide = _scoring(tmp_path, "wide", ("p", "q", "r"), one=(2,))

    behaviors = resolve_behaviors([narrow, wide], remap=None, mask=None)

    assert behaviors == (
        Behavior(0, "p", "pair"),
        Behavior(1, "q", None),
        Behavior(2, "r", "self"),
    )


def test_remap_and_mask_act_on_the_behaviors_before_their_kinds(
    study: dict[MultiHeadEntry, Path],
) -> None:
    files = list(study.values())

    merged = resolve_behaviors(files, remap={0: 1}, mask=None)
    masked = resolve_behaviors(files, remap=None, mask=[2])

    assert merged == (Behavior(1, "attack", "pair"), Behavior(2, "groom", "self"))
    assert masked == BEHAVIORS[:2]


def test_an_id_named_differently_in_two_files_is_refused(tmp_path: Path) -> None:
    first = _scoring(tmp_path, "first", ("a", "b"), pair=(0, 1))
    second = _scoring(tmp_path, "second", ("a", "c"), pair=(0, 1))

    with pytest.raises(ValueError, match=r"id 1 is named 'c'.*'b'.*mask") as refused:
        _ = resolve_behaviors([first, second], remap=None, mask=None)

    assert "second.npz" in str(refused.value)
    assert [
        b.name for b in resolve_behaviors([first, second], remap=None, mask=[1])
    ] == ["a"]


def test_a_behavior_scored_both_ways_in_one_file_is_refused(tmp_path: Path) -> None:
    both = _scoring(tmp_path, "both", ("a", "b"), pair=(0,), one=(0,))

    with pytest.raises(ValueError, match=r"'a'.*pair of tracks.*single mouse.*Mask"):
        _ = resolve_behaviors([both], remap=None, mask=None)

    assert resolve_behaviors([both], remap=None, mask=[0]) == (Behavior(1, "b", None),)


def test_a_behavior_scored_both_ways_across_files_is_refused(tmp_path: Path) -> None:
    pair = _scoring(tmp_path, "pair", ("a", "b"), pair=(0,))
    one = _scoring(tmp_path, "one", ("a", "b"), one=(0,))

    with pytest.raises(
        ValueError, match=r"'a'.*pair of tracks.*single mouse.*Mask"
    ) as refused:
        _ = resolve_behaviors([pair, one], remap=None, mask=None)

    assert "pair.npz" in str(refused.value)
    assert "one.npz" in str(refused.value)


def test_a_remap_that_merges_a_pair_and_a_self_behavior_is_refused(
    study: dict[MultiHeadEntry, Path],
) -> None:
    with pytest.raises(ValueError, match=r"'groom'.*pair.*single mouse"):
        _ = resolve_behaviors(list(study.values()), remap={1: 2}, mask=None)


def test_a_behavior_no_file_scores_is_kept_and_warned_of(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    file = _scoring(tmp_path, "one", ("a", "b", "c"), pair=(0,))

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        behaviors = resolve_behaviors([file], remap=None, mask=None)

    assert behaviors[1:] == (Behavior(1, "b", None), Behavior(2, "c", None))
    assert [r.getMessage() for r in caplog.records if r.name == LOGGER] == [
        "no training file scores the behaviors ['b', 'c']. Their probability "
        "columns are NaN"
    ]


def test_a_behavior_every_file_scores_is_not_warned_of(
    study: dict[MultiHeadEntry, Path], caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        _ = resolve_behaviors(list(study.values()), remap=None, mask=None)

    assert not [r for r in caplog.records if r.name == LOGGER]


def test_a_name_that_reads_as_a_class_id_is_refused(tmp_path: Path) -> None:
    file = _scoring(tmp_path, "digits", ("a", "7"), pair=(0, 1))

    with pytest.raises(ValueError, match=r"'7'.*prob_7.*class.*Rename"):
        _ = resolve_behaviors([file], remap=None, mask=None)

    assert resolve_behaviors([file], remap=None, mask=[1]) == (
        Behavior(0, "a", "pair"),
    )


def test_a_name_with_a_double_underscore_is_refused(tmp_path: Path) -> None:
    file = _scoring(tmp_path, "dunder", ("a", "b__c"), pair=(0, 1))

    with pytest.raises(ValueError, match=r"'b__c'.*__.*numbered.*Rename"):
        _ = resolve_behaviors([file], remap=None, mask=None)

    assert resolve_behaviors([file], remap=None, mask=[1]) == (
        Behavior(0, "a", "pair"),
    )


def test_a_remap_target_the_file_lacks_is_refused_naming_the_file(
    tmp_path: Path,
) -> None:
    file = _scoring(tmp_path, "short", ("a", "b"), pair=(0, 1))

    with pytest.raises(
        ValueError, match=r"short\.npz: remap target 5.*Remap onto an id the file holds"
    ):
        _ = resolve_behaviors([file], remap={0: 5}, mask=None)


# --- The category of an entry ----------------------------------------------------


@pytest.mark.parametrize(
    ("group", "separator", "category"),
    [
        ("alpha-train", "-", "alpha"),
        ("alpha-train-extra", "-", "alpha"),
        ("solo", "-", "solo"),
        ("alpha_train-x", "_", "alpha"),
    ],
)
def test_the_group_prefix_is_the_text_before_the_first_separator(
    group: str, separator: str, category: str
) -> None:
    rows = pd.DataFrame({"group": [group] * 3, "sequence": "s", "frame": range(3)})

    assert (
        entry_category(rows, source="group_prefix", separator=separator, column=None)
        == category
    )


def test_a_category_from_a_column_is_its_one_value() -> None:
    rows = pd.DataFrame(
        {"group": "g", "sequence": "s", "frame": range(3), "lab": [4, 4, 4]}
    )

    category = entry_category(rows, source="column", separator="-", column="lab")

    assert category == "4"


def test_a_column_that_is_not_constant_is_refused() -> None:
    rows = pd.DataFrame(
        {"group": "g", "sequence": "s", "frame": range(3), "lab": ["x", "x", "y"]}
    )

    with pytest.raises(ValueError, match=r"'lab'.*g/s.*2 values.*one value per entry"):
        _ = entry_category(rows, source="column", separator="-", column="lab")


def test_a_column_the_input_lacks_is_refused() -> None:
    rows = pd.DataFrame({"group": "g", "sequence": "s", "frame": range(3)})

    with pytest.raises(ValueError, match=r"'lab'.*not a column.*g/s.*Name a column"):
        _ = entry_category(rows, source="column", separator="-", column="lab")


def test_a_column_with_a_missing_value_is_refused() -> None:
    rows = pd.DataFrame(
        {"group": "g", "sequence": "s", "frame": range(2), "lab": [None, None]}
    )

    with pytest.raises(ValueError, match=r"'lab'.*g/s.*missing value.*Fill"):
        _ = entry_category(rows, source="column", separator="-", column="lab")


def test_a_column_source_without_a_column_name_is_refused() -> None:
    rows = pd.DataFrame({"group": "g", "sequence": "s", "frame": range(2)})

    with pytest.raises(ValueError, match=r"category_column.*unset.*Name"):
        _ = entry_category(rows, source="column", separator="-", column=None)


def test_no_category_source_gives_the_one_category() -> None:
    rows = pd.DataFrame({"group": "alpha-x", "sequence": "s", "frame": range(2)})

    assert entry_category(rows, source="none", separator="-", column="lab") == "none"


def test_the_train_categories_are_sorted_and_distinct() -> None:
    assert train_categories(["beta", "alpha", "beta"]) == ("alpha", "beta")


# --- The targets of a series ------------------------------------------------------


def _targets(
    study: dict[MultiHeadEntry, Path],
    entry: MultiHeadEntry,
    rows: pd.DataFrame,
    *,
    behaviors: Sequence[Behavior] = BEHAVIORS,
    remap: dict[int, int] | None = None,
    mask: list[int] | None = None,
) -> npt.NDArray[np.int8]:
    return series_targets(
        study[entry],
        rows,
        behaviors=behaviors,
        remap=remap,
        mask=mask,
    )


def test_a_pair_row_takes_its_own_pair_and_its_mouses_self_behavior(
    study: dict[MultiHeadEntry, Path],
) -> None:
    mouse_zero = _targets(study, ALPHA, _rows(ALPHA, 0))
    mouse_one = _targets(study, ALPHA, _rows(ALPHA, 1))

    unscored = np.full(MULTI_HEAD_FRAMES, -1, dtype=np.int8)
    assert mouse_zero.dtype == np.int8
    np.testing.assert_array_equal(mouse_zero[:, 0], unscored)
    np.testing.assert_array_equal(mouse_zero[:, 1], _frames(4, 12))
    np.testing.assert_array_equal(mouse_zero[:, 2], _frames(16, 26))
    np.testing.assert_array_equal(mouse_one[:, 0], _frames(10, 20))
    np.testing.assert_array_equal(mouse_one[:, 1], unscored)
    np.testing.assert_array_equal(mouse_one[:, 2], _frames(30, 36))


def test_the_targets_of_a_series_hold_the_behaviors_and_no_category_block(
    study: dict[MultiHeadEntry, Path],
) -> None:
    alpha = _targets(study, ALPHA, _rows(ALPHA, 0))
    beta = _targets(study, BETA, _rows(BETA, 0))

    assert alpha.shape == beta.shape == (MULTI_HEAD_FRAMES, len(BEHAVIORS))
    assert (alpha >= 0).any()
    assert (beta >= 0).any()


def test_remap_and_mask_give_the_columns_of_the_controlled_behaviors(
    study: dict[MultiHeadEntry, Path],
) -> None:
    files = list(study.values())
    rows = _rows(ALPHA, 1)

    masked = _targets(
        study,
        ALPHA,
        rows,
        mask=[2],
        behaviors=resolve_behaviors(files, remap=None, mask=[2]),
    )
    merged = _targets(
        study,
        ALPHA,
        rows,
        remap={0: 1},
        behaviors=resolve_behaviors(files, remap={0: 1}, mask=None),
    )

    assert masked.shape == (MULTI_HEAD_FRAMES, 2)
    np.testing.assert_array_equal(masked[:, 0], _frames(10, 20))
    assert merged.shape == (MULTI_HEAD_FRAMES, 2)
    np.testing.assert_array_equal(merged[:, 0], _frames(10, 20))
    np.testing.assert_array_equal(merged[:, 1], _frames(30, 36))


def test_a_remap_target_the_file_lacks_is_refused_in_the_targets(
    study: dict[MultiHeadEntry, Path],
) -> None:
    with pytest.raises(
        ValueError, match=r"a1\.npz: remap target 9.*Remap onto an id the file holds"
    ):
        _ = _targets(study, ALPHA, _rows(ALPHA, 0), remap={0: 9})


def test_a_behavior_of_the_file_that_the_set_lacks_is_refused(
    study: dict[MultiHeadEntry, Path],
) -> None:
    with pytest.raises(ValueError, match=r"'groom'.*not among.*chase.*attack"):
        _ = _targets(study, ALPHA, _rows(ALPHA, 0), behaviors=BEHAVIORS[:2])


def test_individual_rows_carry_the_self_behaviors(tmp_path: Path) -> None:
    file = _file(
        tmp_path,
        "one",
        ("groom",),
        [(0, -1, 0, 5, 10), (1, -1, 0, 20, 25)],
        [(0, -1, 0, 0, MULTI_HEAD_FRAMES), (1, -1, 0, 0, MULTI_HEAD_FRAMES)],
    )
    behaviors = resolve_behaviors([file], remap=None, mask=None)

    rows = _rows(ALPHA, 1, pair=False)
    targets = series_targets(
        file,
        rows,
        behaviors=behaviors,
        remap=None,
        mask=None,
    )

    assert behaviors == (Behavior(0, "groom", "self"),)
    np.testing.assert_array_equal(targets[:, 0], _frames(20, 25))


def test_a_pair_behavior_on_individual_rows_is_refused(
    study: dict[MultiHeadEntry, Path],
) -> None:
    rows = _rows(ALPHA, 0, pair=False)

    with pytest.raises(ValueError, match=r"a1.*'chase', 'attack'.*individual.*Mask"):
        _ = _targets(study, ALPHA, rows)

    masked = _targets(
        study,
        ALPHA,
        rows,
        mask=[0, 1],
        behaviors=BEHAVIORS[2:],
    )
    np.testing.assert_array_equal(masked[:, 0], _frames(16, 26))


def test_rows_without_ids_are_refused(study: dict[MultiHeadEntry, Path]) -> None:
    rows = _rows(ALPHA, 0).drop(columns=["id1", "id2", "perspective"])

    with pytest.raises(ValueError, match=r"a1.*no integer ids.*id1 and id2.*Train on"):
        _ = _targets(study, ALPHA, rows)


# --- The weight of each output ----------------------------------------------------


POSITIVES = np.array([2, 0, 4, 3], dtype=np.int64)
SCORED = np.array([20, 20, 10, 3], dtype=np.int64)
"""Four outputs: 2 of 20 cells positive, none positive, 4 of 10, and no negative."""


def test_the_balanced_weight_is_negatives_over_positives() -> None:
    weights = output_class_weights(POSITIVES, SCORED, "balanced")

    np.testing.assert_allclose(weights, [9.0, 1.0, 1.5, 1.0])


def test_the_sqrt_weight_is_the_square_root_of_the_balanced_weight() -> None:
    weights = output_class_weights(POSITIVES, SCORED, "sqrt")

    np.testing.assert_allclose(weights, [3.0, 1.0, np.sqrt(1.5), 1.0])


def test_no_weighting_gives_every_output_the_weight_one() -> None:
    np.testing.assert_array_equal(output_class_weights(POSITIVES, SCORED, "none"), 1.0)


@pytest.mark.parametrize("how", ["balanced", "sqrt"])
def test_an_output_with_no_negative_or_no_positive_takes_the_weight_one(
    how: Literal["balanced", "sqrt"],
) -> None:
    positives = np.array([3, 0, 1], dtype=np.int64)
    scored = np.array([3, 3, 4], dtype=np.int64)

    weights = output_class_weights(positives, scored, how)

    expected = 3.0 if how == "balanced" else np.sqrt(3.0)
    np.testing.assert_allclose(weights, [1.0, 1.0, expected])


# --- Fitting ----------------------------------------------------------------------

SAVED = "multi_head_classifier_model.joblib"
CHASE, ATTACK, GROOM = (f"prob_{name}" for name in MULTI_HEAD_NAMES)
META = ["frame", "group", "id1", "id2", "perspective", "sequence"]
"""The identity columns of a pair table that a classifier's output keeps."""

PrefixOf = Callable[[MultiHeadEntry], str]
Keep = Callable[[MultiHeadEntry, Interval], bool]


@pytest.fixture
def torch_installed() -> None:
    """Skip a test that trains a network where torch is not installed."""
    _ = pytest.importorskip("torch")


fits = pytest.mark.usefixtures("torch_installed")


def _keep_all(entry: MultiHeadEntry, interval: Interval) -> bool:
    return True


def _dropping(
    behavior: int,
    *,
    group: str | None = None,
    except_entry: MultiHeadEntry | None = None,
    individual: int | None = None,
) -> Keep:
    """A filter that drops the intervals of *behavior*, narrowed by what it is given.

    Narrowed to the entries of *group*, to those but *except_entry*, and to the
    intervals of *individual*.
    """

    def keep(entry: MultiHeadEntry, interval: Interval) -> bool:
        dropped = (
            interval[2] == behavior
            and (group is None or entry[0] == group)
            and entry != except_entry
            and (individual is None or interval[0] == individual)
        )
        return not dropped

    return keep


def _labels(
    root: Path,
    *,
    bouts: Keep = _keep_all,
    scored: Keep = _keep_all,
    scored_until: Mapping[int, int] | None = None,
    entries: Sequence[MultiHeadEntry] = MULTI_HEAD_ENTRIES,
) -> dict[MultiHeadEntry, Path]:
    """The ``multi_label_v1`` file of each of *entries*, less the intervals a filter drops.

    A behavior of *scored_until* is scored up to the frame it gives and no further.
    """
    until = scored_until or {}
    files: dict[MultiHeadEntry, Path] = {}
    for entry in entries:
        all_bouts, all_scored = multi_head_intervals(entry)
        files[entry] = write_multi_label_labels(
            root / "labels" / f"{entry[0]}__{entry[1]}.npz",
            [b for b in all_bouts if bouts(entry, b)],
            [
                (i, t, b, start, min(end, until.get(b, end)))
                for i, t, b, start, end in all_scored
                if scored(entry, (i, t, b, start, end))
            ],
            names=MULTI_HEAD_NAMES,
            group=entry[0],
            sequence=entry[1],
        )
    return files


def _study(
    root: Path,
    order: Sequence[MultiHeadEntry] = MULTI_HEAD_ENTRIES,
    labeled: Mapping[MultiHeadEntry, tuple[int, int]] | None = None,
) -> TemplatesStudy:
    """The provenance of a templates run whose train entries are *order*.

    It records the labeled frames of the entries in *labeled*.
    """
    return write_templates_study(root / "study", {}, train=list(order), labeled=labeled)


def _tables(*, pair: bool = True) -> dict[MultiHeadEntry, pd.DataFrame]:
    return {entry: multi_head_table(entry, pair=pair) for entry in MULTI_HEAD_ENTRIES}


def _stream(tables: Mapping[MultiHeadEntry, pd.DataFrame]) -> InputStream:
    items = [(f"{g}__{s}", table) for (g, s), table in sorted(tables.items())]
    return InputStream(lambda: iter(items), n_entries=len(items))


def _params(**overrides: object) -> dict[str, object]:
    return {
        "templates": {"feature": "extract-labeled-templates"},
        "labels": {"kind": "behavior"},
        "device": "cpu",
        "head": "tcn",
        "head_config": {"hidden": 8, "blocks": 2},
        "steps": 40,
        "batch_size": 4,
        "crop_length": 30,
        "min_run": 8,
        "learning_rate": 0.02,
        "random_state": 3,
        **overrides,
    }


def _feature(**overrides: object) -> MultiHeadClassifier:
    return MultiHeadClassifier(
        MultiHeadClassifier.Inputs((Result(feature="temporal-stack"),)),
        params=_params(**overrides),
    )


def _fit(
    study: TemplatesStudy,
    files: Mapping[MultiHeadEntry, Path],
    tables: Mapping[MultiHeadEntry, pd.DataFrame] | None = None,
    run: str = "run",
    **overrides: object,
) -> MultiHeadClassifier:
    feature = _feature(**overrides)
    assert not feature.load_state(
        study.root / run, {"templates": study.templates}, {"labels": dict(files)}
    )
    feature.fit(_stream(_tables() if tables is None else tables))
    return feature


def _saved(feature: MultiHeadClassifier, root: Path) -> MultiHeadClassifierBundle:
    feature.save_state(root)
    return MultiHeadClassifierModelArtifact().from_path(root / SAVED)


def _mixed_seed(order: Sequence[MultiHeadEntry] = MULTI_HEAD_ENTRIES) -> int:
    """The first ``cv_seed`` that deals two folds of one entry of each category."""
    for seed in range(100):
        dealt = deal_folds("test", list(order), 2, seed)
        if all(
            {entry[0] for entry, fold in dealt.items() if fold == k}
            == {"alpha-train", "beta-train"}
            for k in (0, 1)
        ):
            return seed
    msg = "no seed deals a mixed fold"
    raise AssertionError(msg)


def _three_mice(entry: MultiHeadEntry) -> pd.DataFrame:
    """Pair rows of three mice, in a shuffled order, with a ``time`` of each row's own."""
    rng = np.random.default_rng(zlib.crc32(("three/" + "/".join(entry)).encode()))
    frames = np.arange(MULTI_HEAD_FRAMES, dtype=np.int64)
    blocks: list[pd.DataFrame] = []
    for first in range(3):
        for second in range(3):
            if first == second:
                continue
            perspective = (first + second) % 2
            block = pd.DataFrame(
                {
                    "frame": frames,
                    "group": entry[0],
                    "sequence": entry[1],
                    "id1": first,
                    "id2": second,
                    "perspective": perspective,
                    "time": frames * 0.1 + second * 100.0 + perspective * 10.0,
                }
            )
            for column in MULTI_HEAD_FEATURES:
                block[column] = rng.standard_normal(frames.size)
            blocks.append(block)
    return pd.concat(blocks, ignore_index=True).sample(frac=1.0, random_state=1)


def _by_frame(rows: pd.DataFrame, column: str) -> npt.NDArray[np.float64]:
    """The values of *column* in the order of the rows' frames."""
    return rows.sort_values("frame")[column].to_numpy(dtype=np.float64)


def _count(table: pd.DataFrame, entry: MultiHeadEntry, column: str) -> int:
    """The value of *column* in the fold table's row of *entry*."""
    row = table.loc[(table["group"] == entry[0]) & (table["sequence"] == entry[1])]
    return int(row[column].iloc[0])


def _series(table: pd.DataFrame, id1: int, id2: int) -> pd.DataFrame:
    return table.loc[(table["id1"] == id1) & (table["id2"] == id2)]


@fits
@pytest.mark.identity
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("group_prefix", {"alpha-train": "alpha", "beta-train": "beta"}),
        ("column", {"alpha-train": "ALPHA", "beta-train": "BETA"}),
        ("none", {"alpha-train": "none", "beta-train": "none"}),
    ],
)
def test_the_category_column_and_the_fold_table_name_the_entrys_category(
    tmp_path: Path, source: str, expected: dict[str, str]
) -> None:
    tables = _tables()
    for (group, _), table in tables.items():
        table["lab"] = group.split("-")[0].upper()
    feature = _fit(
        _study(tmp_path),
        _labels(tmp_path),
        tables,
        cv_folds=2,
        cv_seed=_mixed_seed(),
        category=source,
        category_column="lab" if source == "column" else None,
    )
    feature.save_state(tmp_path / "saved")

    folds = pd.read_parquet(tmp_path / "saved" / FOLD_TABLE_FILE)
    for entry, table in tables.items():
        written = feature.apply(table)
        row = folds.loc[(folds["group"] == entry[0]) & (folds["sequence"] == entry[1])]
        assert set(written["category"]) == {expected[entry[0]]}
        assert list(row["category"]) == [expected[entry[0]]]


def _stranger_with_column(variant: str) -> pd.DataFrame:
    """An entry outside the train set whose ``lab`` column is *variant*-ly unfit."""
    table = multi_head_table(ALPHA)
    table["group"] = STRANGER[0]
    table["sequence"] = STRANGER[1]
    if variant == "missing":
        return table
    table["lab"] = np.nan if variant == "nan" else np.where(table.index % 2, "A", "B")
    return table


@fits
@pytest.mark.identity
@pytest.mark.parametrize("variant", ["missing", "nan", "two_values"])
def test_an_entry_outside_the_train_set_needs_no_category_column_to_fit(
    tmp_path: Path, variant: str
) -> None:
    tables: dict[MultiHeadEntry, pd.DataFrame] = _tables()
    for (group, _), table in tables.items():
        table["lab"] = group.split("-")[0].upper()
    tables[STRANGER] = _stranger_with_column(variant)

    feature = _fit(
        _study(tmp_path),
        _labels(tmp_path),
        tables,
        category="column",
        category_column="lab",
    )

    assert _saved(feature, tmp_path / "saved")["categories"] == ["ALPHA", "BETA"]


@fits
@pytest.mark.identity
@pytest.mark.parametrize(("heads", "outputs"), [("per_category", 6), ("shared", 3)])
def test_the_heads_set_the_outputs_and_every_behavior_has_a_column(
    tmp_path: Path, heads: Literal["per_category", "shared"], outputs: int
) -> None:
    feature = _fit(_study(tmp_path), _labels(tmp_path), heads=heads)
    bundle = _saved(feature, tmp_path / "saved")

    written = feature.apply(_tables()[ALPHA])

    assert sorted(written.columns) == sorted([*META, CHASE, ATTACK, GROOM, "category"])
    assert [len(model["scored"]) for model in bundle["models"]] == [outputs]
    assert bundle["heads"] == heads
    assert bundle["category_embedding"] == 8


@fits
@pytest.mark.identity
def test_an_output_no_frame_scores_is_nan_and_a_row_reads_its_own_categorys(
    tmp_path: Path,
) -> None:
    only_alpha_grooms = _dropping(2, group="beta-train")
    feature = _fit(
        _study(tmp_path),
        _labels(tmp_path, bouts=only_alpha_grooms, scored=only_alpha_grooms),
    )
    bundle = _saved(feature, tmp_path / "saved")
    tables = _tables()

    alpha = feature.apply(tables[ALPHA])
    beta = feature.apply(tables[MULTI_HEAD_ENTRIES[2]])

    assert bundle["categories"] == ["alpha", "beta"]
    assert bundle["models"][0]["scored"] == [True, True, True, True, True, False]
    assert alpha.loc[alpha["id2"] == -1, GROOM].notna().all()
    assert beta.loc[beta["id2"] == -1, GROOM].isna().all()
    assert beta.loc[beta["id2"] != -1, [CHASE, ATTACK]].notna().all().all()
    assert alpha.loc[alpha["id2"] != -1, [CHASE, ATTACK]].notna().all().all()


@fits
@pytest.mark.identity
def test_the_categories_are_sorted_whatever_order_the_entries_train_in(
    tmp_path: Path,
) -> None:
    order = [MULTI_HEAD_ENTRIES[2], MULTI_HEAD_ENTRIES[3], *MULTI_HEAD_ENTRIES[:2]]
    no_beta_groom = _dropping(2, group="alpha-train")
    feature = _fit(
        _study(tmp_path, order),
        _labels(tmp_path, bouts=no_beta_groom, scored=no_beta_groom),
    )
    bundle = _saved(feature, tmp_path / "saved")

    beta = feature.apply(_tables()[MULTI_HEAD_ENTRIES[2]])
    alpha = feature.apply(_tables()[ALPHA])

    assert bundle["categories"] == ["alpha", "beta"]
    assert bundle["models"][0]["scored"] == [True, True, False, True, True, True]
    assert alpha.loc[alpha["id2"] == -1, GROOM].isna().all()
    assert beta.loc[beta["id2"] == -1, GROOM].notna().all()


@fits
@pytest.mark.identity
def test_an_entry_of_a_category_no_train_entry_has_is_refused(
    tmp_path: Path,
) -> None:
    feature = _fit(_study(tmp_path), _labels(tmp_path))
    stranger = multi_head_table(ALPHA)
    stranger["group"] = "gamma-x"
    stranger["sequence"] = "g1"

    with pytest.raises(
        ValueError,
        match=r"gamma-x/g1.*category 'gamma'.*\['alpha', 'beta'\].*"
        r"No output was fitted.*Add a train entry",
    ):
        _ = feature.apply(stranger)


STRANGER: MultiHeadEntry = ("gamma-x", "g1")
"""An entry of a category no train entry has."""


def _individual_rows(entry: MultiHeadEntry) -> pd.DataFrame:
    """The individual rows of *entry*, which the stranger shares with the first entry."""
    return multi_head_table(ALPHA if entry == STRANGER else entry, pair=False).assign(
        group=entry[0], sequence=entry[1]
    )


@fits
@pytest.mark.identity
def test_an_entry_of_an_unseen_category_is_lost_alone_and_the_others_are_written(
    tmp_path: Path,
) -> None:
    fitted = _fit(
        _study(tmp_path),
        _labels(tmp_path),
        {entry: _individual_rows(entry) for entry in MULTI_HEAD_ENTRIES},
        labels={"kind": "behavior", "mask": [0, 1]},
    )
    ds = make_dataset(tmp_path / "ds")
    entries = (*MULTI_HEAD_ENTRIES, STRANGER)
    upstream = add_feature_run(ds, "temporal-stack", "0.1-bbbbbbbbbb", entries)
    for entry in entries:
        _individual_rows(entry).to_parquet(upstream / f"{entry[1]}.parquet")
    model = "0.1-aaaaaaaaaa"
    fitted.save_state(add_feature_run(ds, "multi-head-classifier", model, [ALPHA]))
    applying = MultiHeadClassifier(
        MultiHeadClassifier.Inputs(
            (Result(feature="temporal-stack", run_id="0.1-bbbbbbbbbb"),)
        ),
        params={
            "model": {"feature": "multi-head-classifier", "run_id": model},
            "device": "cpu",
        },
    )

    result = run_feature(ds, applying, execution_id="TESTMULTIHEADUNSEEN")

    assert result.failed_entries == (make_entry_key(*STRANGER),)
    assert result.run_id is not None
    root = ds.get_root("features") / result.feature / result.run_id
    assert sorted(path.stem for path in root.glob("*.parquet")) == sorted(
        make_entry_key(*entry) for entry in MULTI_HEAD_ENTRIES
    )
    (error,) = entry_error_lines(ds, "TESTMULTIHEADUNSEEN")
    assert "gamma-x" in error
    assert "category 'gamma'" in error


@fits
@pytest.mark.identity
def test_the_self_row_is_the_mean_over_the_partners_and_follows_the_first_pair_row(
    tmp_path: Path,
) -> None:
    feature = _fit(_study(tmp_path), _labels(tmp_path))
    table = _three_mice(ALPHA)

    written = feature.apply(table)

    frames = np.arange(MULTI_HEAD_FRAMES)
    pair = written.loc[written["id2"] != -1]
    own = written.loc[written["id2"] == -1]
    assert len(own) == 3 * MULTI_HEAD_FRAMES
    assert len(pair) == 6 * MULTI_HEAD_FRAMES
    assert own["perspective"].eq(-1).all()
    assert own[[CHASE, ATTACK]].isna().all().all()
    assert own[GROOM].notna().all()
    assert pair[GROOM].isna().all()
    assert pair[[CHASE, ATTACK]].notna().all().all()
    keys = list(
        zip(written["frame"], written["id1"], written["id2"], written["perspective"])
    )
    assert keys == sorted(keys)
    for mouse, partners, first_partner, first_perspective in [
        (0, (1, 2), 1, 1),
        (1, (0, 2), 0, 1),
        (2, (0, 1), 0, 0),
    ]:
        singles: list[npt.NDArray[np.float64]] = []
        for partner in partners:
            alone = feature.apply(_series(table, mouse, partner))
            singles.append(_by_frame(alone.loc[alone["id2"] == -1], GROOM))
            theirs = pair.loc[(pair["id1"] == mouse) & (pair["id2"] == partner)]
            np.testing.assert_allclose(
                _by_frame(theirs, ATTACK),
                _by_frame(alone.loc[alone["id2"] != -1], ATTACK),
            )
        assert not np.allclose(singles[0], singles[1])
        mine = own.loc[own["id1"] == mouse]
        np.testing.assert_allclose(
            _by_frame(mine, GROOM), (singles[0] + singles[1]) / 2
        )
        np.testing.assert_allclose(
            _by_frame(mine, "time"),
            frames * 0.1 + first_partner * 100.0 + first_perspective * 10.0,
        )


@fits
@pytest.mark.identity
def test_an_individual_input_holds_the_self_behaviors_alone(tmp_path: Path) -> None:
    feature = _fit(
        _study(tmp_path),
        _labels(tmp_path),
        _tables(pair=False),
        labels={"kind": "behavior", "mask": [0, 1]},
    )

    written = feature.apply(_tables(pair=False)[ALPHA])

    assert sorted(written.columns) == sorted(
        ["frame", "group", "id", "sequence", GROOM, "category"]
    )
    assert written[GROOM].notna().all()
    assert set(written["category"]) == {"alpha"}


@fits
@pytest.mark.identity
def test_a_fold_without_a_positive_of_a_head_trains_and_warns(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    only_a1_attacks = _dropping(1, except_entry=ALPHA)
    seed = _mixed_seed()
    fold = deal_folds("test", list(MULTI_HEAD_ENTRIES), 2, seed)[ALPHA]

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        feature = _fit(
            _study(tmp_path),
            _labels(tmp_path, bouts=only_a1_attacks),
            cv_folds=2,
            cv_seed=seed,
        )
    bundle = _saved(feature, tmp_path / "saved")

    messages = [r.getMessage() for r in caplog.records if r.name == LOGGER]
    assert any(
        f"fold {fold} " in m and "alpha/attack" in m and "no positive" in m
        for m in messages
    ), messages
    assert bundle["models"][fold]["scored"][1] is True
    table = pd.read_parquet(tmp_path / "saved" / FOLD_TABLE_FILE)
    assert _count(table, ALPHA, "positive_attack") == 8
    assert _count(table, MULTI_HEAD_ENTRIES[1], "positive_attack") == 0


@fits
@pytest.mark.identity
def test_the_fold_table_counts_each_entrys_labeled_frames_and_behaviors(
    tmp_path: Path,
) -> None:
    feature = _fit(
        _study(tmp_path), _labels(tmp_path), cv_folds=2, cv_seed=_mixed_seed()
    )
    feature.save_state(tmp_path / "saved")

    table = pd.read_parquet(tmp_path / "saved" / FOLD_TABLE_FILE)

    assert list(table.columns) == [
        "group",
        "sequence",
        "fold",
        "category",
        "n_rows",
        "positive_chase",
        "scored_chase",
        "positive_attack",
        "scored_attack",
        "positive_groom",
        "scored_groom",
    ]
    assert _count(table, ALPHA, "n_rows") == 80
    assert [_count(table, ALPHA, f"positive_{n}") for n in MULTI_HEAD_NAMES] == [
        10,
        8,
        16,
    ]
    assert [_count(table, ALPHA, f"scored_{n}") for n in MULTI_HEAD_NAMES] == [
        40,
        40,
        80,
    ]
    assert list(zip(table["group"], table["sequence"], strict=True)) == sorted(
        MULTI_HEAD_ENTRIES
    )


@fits
@pytest.mark.identity
def test_the_fold_table_deals_the_folds_that_sequence_classifier_deals(
    tmp_path: Path,
) -> None:
    study = _study(tmp_path)
    multi = _fit(study, _labels(tmp_path), cv_folds=2, cv_seed=1)
    multi.save_state(tmp_path / "multi")
    events = {
        entry: [(f, 0, 1, (f // 6) % 2) for f in range(MULTI_HEAD_FRAMES)]
        for entry in MULTI_HEAD_ENTRIES
    }
    single_study = write_templates_study(
        tmp_path / "single", events, train=list(MULTI_HEAD_ENTRIES)
    )
    single = SequenceClassifier(
        SequenceClassifier.Inputs((Result(feature="temporal-stack"),)),
        params={
            "templates": {"feature": "extract-labeled-templates"},
            "labels": {"kind": "behavior"},
            "default_class": 99,
            "device": "cpu",
            "head": "mlp",
            "head_config": {"hidden": 8, "layers": 1},
            "steps": 20,
            "batch_size": 4,
            "crop_length": 30,
            "min_run": 8,
            "cv_folds": 2,
            "cv_seed": 1,
        },
    )
    assert not single.load_state(
        tmp_path / "single" / "run",
        {"templates": single_study.templates},
        {"labels": single_study.label_files},
    )
    single.fit(_stream(_tables()))
    single.save_state(tmp_path / "single_saved")

    ours = read_fold_table(tmp_path / "multi" / FOLD_TABLE_FILE)
    theirs = read_fold_table(tmp_path / "single_saved" / FOLD_TABLE_FILE)

    pd.testing.assert_frame_equal(ours, theirs)


@fits
@pytest.mark.identity
def test_a_cpu_fit_repeated_gives_equal_bytes(tmp_path: Path) -> None:
    study = _study(tmp_path)
    files = _labels(tmp_path)

    for name in ("first", "second"):
        feature = _fit(study, files, run=name, cv_folds=2, cv_seed=_mixed_seed())
        feature.save_state(tmp_path / name)

    for name in (SAVED, FOLD_TABLE_FILE):
        assert (tmp_path / "first" / name).read_bytes() == (
            tmp_path / "second" / name
        ).read_bytes()


@fits
@pytest.mark.identity
def test_a_frame_is_labeled_when_any_output_is_scored(tmp_path: Path) -> None:
    no_mouse_one_groom = _dropping(2, individual=1)
    files = _labels(
        tmp_path,
        bouts=no_mouse_one_groom,
        scored_until={0: 30, 2: 30},
    )
    feature = _fit(_study(tmp_path), files, heads="shared", category="none")
    bundle = _saved(feature, tmp_path / "saved")

    labeled: list[pd.DataFrame] = []
    for table in _tables().values():
        labeled.append(table.loc[table["perspective"] == 0])
        labeled.append(table.loc[(table["perspective"] == 1) & (table["frame"] < 30)])
    expected = pd.concat(labeled)[list(MULTI_HEAD_FEATURES)].mean().to_numpy()
    np.testing.assert_allclose(bundle["models"][-1]["mean"], expected, rtol=1e-5)


@fits
@pytest.mark.identity
def test_a_fold_whose_training_frames_hold_no_labeled_frame_is_refused(
    tmp_path: Path,
) -> None:
    dealt = deal_folds("test", list(MULTI_HEAD_ENTRIES), 2, 0)
    labeled = [entry for entry in MULTI_HEAD_ENTRIES if dealt[entry] == 0]

    with pytest.raises(
        ValueError,
        match=r"fold 0 hold no labeled frame.*every entry with a run.*in that fold.*"
        r"Deal fewer folds with cv_folds",
    ):
        _ = _fit(
            _study(tmp_path),
            _labels(tmp_path, entries=labeled),
            cv_folds=2,
            cv_seed=0,
        )


@fits
@pytest.mark.identity
def test_an_input_that_already_has_a_category_column_is_refused(
    tmp_path: Path,
) -> None:
    feature = _fit(_study(tmp_path), _labels(tmp_path))
    table = multi_head_table(ALPHA)
    table["category"] = "alpha"

    with pytest.raises(
        ValueError,
        match=r"alpha-train/a1 already has a column 'category'.*writes.*"
        r"Rename it.*category_column",
    ):
        _ = feature.apply(table)


@fits
@pytest.mark.identity
def test_the_category_column_may_be_the_one_that_names_the_category(
    tmp_path: Path,
) -> None:
    tables = _tables()
    for (group, _), table in tables.items():
        table["category"] = group.split("-")[0]
    feature = _fit(
        _study(tmp_path),
        _labels(tmp_path),
        tables,
        category="column",
        category_column="category",
    )

    written = feature.apply(tables[ALPHA])

    assert set(written["category"]) == {"alpha"}


@fits
@pytest.mark.identity
def test_a_fitted_state_is_found_again_and_applies_as_it_did(tmp_path: Path) -> None:
    study = _study(tmp_path)
    fitted = _fit(study, _labels(tmp_path), cv_folds=2, cv_seed=_mixed_seed())
    fitted.save_state(tmp_path / "saved")
    reloaded = _feature(cv_folds=2, cv_seed=_mixed_seed())
    table = _tables()[ALPHA]

    assert reloaded.load_state(
        tmp_path / "saved", {"templates": study.templates}, {"labels": {}}
    )

    pd.testing.assert_frame_equal(reloaded.apply(table), fitted.apply(table))
    assert reported_fit_entries(reloaded) is None


@fits
@pytest.mark.identity
def test_a_load_that_asks_for_a_fit_reports_the_train_entries_of_the_templates(
    tmp_path: Path,
) -> None:
    order = [MULTI_HEAD_ENTRIES[3], *MULTI_HEAD_ENTRIES[:3]]
    study = _study(tmp_path, order)
    feature = _feature()

    assert not feature.load_state(
        tmp_path / "run", {"templates": study.templates}, {"labels": {}}
    )

    assert reported_fit_entries(feature) == MULTI_HEAD_ENTRIES


@fits
@pytest.mark.identity
def test_an_entry_that_has_no_labels_and_a_scope_that_lacks_one_are_refused(
    tmp_path: Path,
) -> None:
    tables = _tables()
    del tables[MULTI_HEAD_ENTRIES[3]]

    with pytest.raises(ValueError, match=r"1 train entries of the templates run"):
        _ = _fit(_study(tmp_path), _labels(tmp_path), tables)


# --- The params -------------------------------------------------------------------


def _refused(match: str, **overrides: object) -> None:
    with pytest.raises(ValueError, match=match):
        _ = MultiHeadClassifier.Params.from_overrides(_params(**overrides))


def test_the_params_default_to_the_documented_choices() -> None:
    params = MultiHeadClassifier.Params.from_overrides(_params())

    assert (params.category, params.category_separator, params.heads) == (
        "group_prefix",
        "-",
        "per_category",
    )
    assert (params.category_column, params.category_embedding) == (None, 8)
    assert (params.class_weight, params.device) == ("sqrt", "cpu")


def test_a_category_read_from_a_column_needs_the_column() -> None:
    _refused(
        r"category is 'column' but category_column is unset.*Name", category="column"
    )


def test_a_category_column_outside_the_column_source_is_refused() -> None:
    _refused(
        r"category_column 'lab' is set and category is 'group_prefix'.*"
        r"Remove category_column, or set category to 'column'",
        category_column="lab",
    )


def test_a_category_embedding_under_no_category_is_refused() -> None:
    _refused(
        r"category_embedding is 4, and category is 'none'.*Leave "
        r"category_embedding at 8",
        category="none",
        category_embedding=4,
    )


def test_the_default_embedding_under_no_category_is_accepted() -> None:
    params = MultiHeadClassifier.Params.from_overrides(_params(category="none"))

    assert params.category_embedding == 8


def test_an_empty_category_separator_is_refused() -> None:
    _refused(
        r"category_separator is '', and a group's category is its text before the "
        r"separator.*Give the text that ends",
        category_separator="",
    )


def test_a_behavior_on_the_labels_source_is_refused() -> None:
    _refused(
        r"multi-head-classifier: labels\.behavior is 'attack'.*Leave `behavior` unset",
        labels={"kind": "behavior", "behavior": "attack"},
    )


def test_templates_need_labels() -> None:
    options = _params()
    del options["labels"]

    with pytest.raises(ValueError, match=r"labels is required with templates"):
        _ = MultiHeadClassifier.Params.from_overrides(options)


@pytest.mark.parametrize(
    "name", ["decision_threshold", "default_class", "label_smoothing", "init_from"]
)
def test_the_inference_and_warm_start_params_are_not_offered(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        _ = MultiHeadClassifier.Params.from_overrides(_params(**{name: 0}))


def test_cross_validation_by_block_is_not_offered() -> None:
    with pytest.raises(ValueError, match="cv_unit"):
        _ = MultiHeadClassifier.Params.from_overrides(_params(cv_unit="block"))


def test_cross_validation_is_refused_beside_a_model() -> None:
    options = _params(cv_folds=2)
    del options["templates"], options["labels"]

    with pytest.raises(ValueError, match=r"cv_folds fits fold models"):
        _ = MultiHeadClassifier.Params.from_overrides(
            {**options, "model": {"run_id": "0.1-aaaaaaaaaa"}}
        )


def test_the_schedule_needs_a_step_to_climb_over() -> None:
    _refused(r"pct_start 0\.1 of 5 steps leaves no step", steps=5)


def test_the_reach_is_the_networks() -> None:
    params = MultiHeadClassifier.Params.from_overrides(_params())

    assert MultiHeadClassifier.temporal_reach(params) == network_reach(
        "tcn", params.head_options()
    )


def test_options_of_another_head_are_refused() -> None:
    with pytest.raises(
        ValueError, match=r"head_config holds TcnConfig options, and head 'gru' takes"
    ):
        _ = MultiHeadClassifier.Params.from_overrides(
            _params(head="gru", head_config=TcnConfig())
        )


def test_a_run_given_a_model_refuses_labels() -> None:
    with pytest.raises(ValueError, match=r"labels is read when fitting from templates"):
        _ = MultiHeadClassifier.Params.from_overrides(
            {
                "model": {"run_id": "0.1-aaaaaaaaaa"},
                "labels": {"kind": "behavior"},
                "device": "cpu",
            }
        )


# --- Loading, fitting and applying without a state -------------------------------


def test_templates_without_a_provenance_are_refused(tmp_path: Path) -> None:
    study = _study(tmp_path)
    (study.root / "templates" / "template_provenance.parquet").unlink()
    feature = _feature()

    with pytest.raises(
        ValueError, match=r"left no template_provenance\.parquet.*Rerun extract-labeled"
    ):
        _ = feature.load_state(
            tmp_path / "run", {"templates": study.templates}, {"labels": {}}
        )


def test_a_fit_without_templates_or_a_model_refuses_to_run(tmp_path: Path) -> None:
    feature = _feature()
    assert not feature.load_state(tmp_path / "run", {}, {"labels": {}})

    with pytest.raises(RuntimeError, match=r"No templates loaded"):
        feature.fit(_stream(_tables()))


def test_a_model_that_did_not_resolve_is_not_fitted_in_its_place(
    tmp_path: Path,
) -> None:
    feature = MultiHeadClassifier(
        MultiHeadClassifier.Inputs((Result(feature="temporal-stack"),)),
        params={"model": {"run_id": "0.1-aaaaaaaaaa"}, "device": "cpu"},
    )
    assert not feature.load_state(tmp_path / "run", {}, {})

    with pytest.raises(RuntimeError, match=r"did not resolve to a stored model"):
        feature.fit(_stream(_tables()))


def test_an_apply_before_a_fit_is_refused() -> None:
    with pytest.raises(RuntimeError, match=r"Model not fitted"):
        _ = _feature().apply(_tables()[ALPHA])


# --- What a fit holds --------------------------------------------------------------

PADDING = 37
"""Feature columns added beside the three that mark a behavior, for a matrix wide enough to measure."""


def _tiled(
    root: Path,
    repeats: Mapping[MultiHeadEntry, int],
    *,
    spacing: int,
    padding: int = PADDING,
) -> tuple[dict[MultiHeadEntry, Path], dict[MultiHeadEntry, pd.DataFrame]]:
    """The labels and tables of every entry, each repeated as often as *repeats* says.

    A repeat starts *spacing* frames after the last. A spacing above
    ``MULTI_HEAD_FRAMES`` leaves a gap that cuts the rows into runs of that many
    frames, and one of exactly that joins them into one run. *padding* noise
    columns widen the matrix.
    """
    files: dict[MultiHeadEntry, Path] = {}
    tables: dict[MultiHeadEntry, pd.DataFrame] = {}
    for entry in MULTI_HEAD_ENTRIES:
        bouts, scored = multi_head_intervals(entry)
        shifts = [spacing * repeat for repeat in range(repeats[entry])]
        files[entry] = write_multi_label_labels(
            root / "labels" / f"{entry[0]}__{entry[1]}.npz",
            [
                (i, t, b, s + shift, e + shift)
                for shift in shifts
                for i, t, b, s, e in bouts
            ],
            [
                (i, t, b, s + shift, e + shift)
                for shift in shifts
                for i, t, b, s, e in scored
            ],
            names=MULTI_HEAD_NAMES,
            group=entry[0],
            sequence=entry[1],
        )
        table = multi_head_table(entry)
        pieces = [table.assign(frame=table["frame"] + shift) for shift in shifts]
        tiled = pd.concat(pieces, ignore_index=True)
        rng = np.random.default_rng(zlib.crc32("/".join(entry).encode()))
        for column in range(padding):
            tiled[f"pad{column}"] = rng.standard_normal(len(tiled))
        tables[entry] = tiled
    return files, tables


def test_the_matrix_build_peaks_below_twice_the_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    files, tables = _tiled(tmp_path, dict.fromkeys(MULTI_HEAD_ENTRIES, 50), spacing=50)
    builds = builds_before_training(
        monkeypatch, module, per_frame=np.dtype(np.intp).itemsize
    )

    _ = _fit(_study(tmp_path), files, tables)

    assert len(builds) == 1
    assert builds[0].matrix_bytes > 2_000_000
    assert builds[0].peak < 2 * builds[0].matrix_bytes
    # The estimate counts the arrays that grow with the data, not the bookkeeping.
    assert builds[0].peak <= 1.05 * builds[0].estimate


def test_a_head_of_each_category_trains_on_the_targets_of_its_own_behaviors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    builds = builds_before_training(monkeypatch, module)

    _ = _fit(
        _study(tmp_path),
        _labels(tmp_path),
        heads="per_category",
        cv_folds=2,
        cv_seed=_mixed_seed(),
    )

    assert len(builds) == 3
    assert {build.targets_shape[1:] for build in builds} == {(len(BEHAVIORS),)}


def test_a_frame_trains_under_the_category_and_block_of_its_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    seen: list[tuple[npt.NDArray[np.intp] | None, OutputBlocks | None]] = []

    def recording(
        *args: object,
        categories: npt.NDArray[np.intp] | None = None,
        blocks: OutputBlocks | None = None,
        **kwargs: object,
    ) -> None:
        seen.append((categories, blocks))

    monkeypatch.setattr(module, "train_network", recording)

    study = _study(tmp_path)
    files = _labels(tmp_path)
    _ = _fit(study, files, heads="per_category")
    _ = _fit(study, files, run="shared", heads="shared")

    categories, blocks = seen[0]
    assert categories is not None
    assert blocks is not None
    assert blocks.count == 2
    # The entries are streamed in order, so the alpha frames come first.
    half = len(categories) // 2
    np.testing.assert_array_equal(categories[:half], 0)
    np.testing.assert_array_equal(categories[half:], 1)
    assert blocks.of_frame is categories
    shared_categories, shared_blocks = seen[1]
    assert shared_categories is not None
    assert shared_blocks is None


def test_the_preflight_refuses_before_the_fit_keeps_a_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    files, tables = _tiled(
        tmp_path, dict.fromkeys(MULTI_HEAD_ENTRIES, 20), spacing=50, padding=0
    )
    spans = {
        entry: (int(table["frame"].min()), int(table["frame"].max()) + 1)
        for entry, table in tables.items()
    }
    study = _study(tmp_path, labeled=spans)

    def fit(attempt: int) -> MultiHeadClassifier:
        return _fit(study, files, tables, run=f"run{attempt}", steps=20)

    assert_preflight_precedes_the_runs(
        monkeypatch,
        fit,
        n_frames=sum(stop - first for first, stop in spans.values()),
        target_row_bytes=len(MULTI_HEAD_NAMES),
        per_frame=np.dtype(np.intp).itemsize,
    )


def test_the_preflight_refuses_at_the_peak_the_fit_reaches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    repeats = {**dict.fromkeys(MULTI_HEAD_ENTRIES, 1), ALPHA: 20}
    files, tables = _tiled(tmp_path, repeats, spacing=MULTI_HEAD_FRAMES, padding=0)
    study = _study(tmp_path)

    def fit(attempt: int) -> MultiHeadClassifier:
        return _fit(study, files, tables, run=f"run{attempt}", steps=20)

    assert_preflight_counts_the_estimate(
        monkeypatch, module, fit, per_frame=np.dtype(np.intp).itemsize
    )
