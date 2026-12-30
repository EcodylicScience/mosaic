"""How a command is told what to cover, and what it refuses to be told.

One vocabulary serves both arms. ``--entries``, ``--groups`` and
``--sequences`` name a scope for a feature run and for an op run alike, and a
selector written inside ``--params`` is refused. Those keys are fields on no
feature and on no op, and a run that accepted one would take a narrowing its
own model never validated.

A refused scope is written once, by ``check_scope_takes``, in the
``Scope(...)`` its library, planner and API callers construct. Each command
appends the flags it offers, which differ: ``mosaic run`` has three and
``mosaic pipeline`` has ``--entry``. Both are asserted here so the two cannot
drift from the one sentence they share.

Every case here drives the real command. A unit call to the selector builder
proves the builder works and says nothing about whether the command gets to it,
which is the half that was wrong before these flags existed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner, Result

from mosaic.cli import app
from mosaic.core.annotations.tag_selection import selection_tag_table
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import run as run_module
from mosaic.core.pipeline.graph import Recipe, Request, submit_request
from mosaic.core.pipeline.tracks_identity import tracks_variant_root
from mosaic.core.pipeline.tracks_index import read_tracks_index, write_tracks_row
from mosaic.core.pipeline.types.feature import Feature
from mosaic.core.pipeline.writers import write_parquet_atomic
from mosaic.core.scope import Scope, camera_scope_refusal
from mosaic.runlog import read_run, run_log_dir
from mosaic.core.selections import save_selection
from tests.helpers import (
    MediaClip,
    calms21_dataset,
    make_dataset,
    tag_table,
    write_media_index,
    write_tags,
)

runner = CliRunner()

SOURCE_VARIANT = "convert-trex_npz.0.2-aaaaaaaaaa"
"""The tracks recipe the seeded tables answer to."""

ENTRIES = (("A", "one"), ("A", "two"), ("B", "one"))
"""Two groups, and a sequence name repeated across them."""

INDEXED = tuple(reversed(ENTRIES))
"""The order the media index rows are written in.

The reverse of their sorted order. A resolution that returned rows in the
order it read them would name a different list from one that sorted.
"""


def _table(group: str, sequence: str, rows: int = 200) -> pd.DataFrame:
    """A minimal table on a known frame rate, which is all the op re-grids."""
    frames = np.arange(rows)
    return pd.DataFrame(
        {
            "frame": frames.astype(np.int64),
            "time": (frames / 34.679).astype(np.float64),
            "id": np.zeros(rows, dtype=np.int64),
            "group": [group] * rows,
            "sequence": [sequence] * rows,
            "X": frames * 0.2,
            "Y": np.sin(frames / 25.0) * 10.0,
            "frame_rate": np.full(rows, 34.679),
        }
    )


@pytest.fixture
def scoped(tmp_path: Path) -> Dataset:
    """Three entries across two groups, indexed and tracked."""
    dataset = make_dataset(tmp_path / "ds")
    write_media_index(
        dataset,
        [
            MediaClip(
                filename=f"{group}_{sequence}.mp4", group=group, sequence=sequence
            )
            for group, sequence in INDEXED
        ],
    )
    root = tracks_variant_root(dataset.get_root("tracks"), SOURCE_VARIANT)
    for group, sequence in ENTRIES:
        frame = _table(group, sequence)
        out_path = root / f"{group}__{sequence}.parquet"
        _ = write_parquet_atomic(frame, out_path)
        write_tracks_row(
            dataset,
            run_id=SOURCE_VARIANT,
            group=group,
            sequence=sequence,
            out_path=out_path,
            producer="convert-trex_npz",
            std_format="mosaic_v1",
            n_rows=len(frame),
            consumed_source_roots=("tracks_raw",),
            carries_tracklets=None,
            camera="",
        )
    return dataset


def _regrid(dataset: Dataset, *flags: str, stdin: str | None = None) -> Result:
    """``mosaic run --kind resample-tracks`` over *dataset*, as a caller types it.

    *stdin* feeds the command's standard input, for the ``@-`` form of an
    argument. ``None`` leaves it as :class:`CliRunner` defaults it.

    The return type comes from ``typer.testing`` rather than ``click.testing``
    because that is where this runner's result is actually defined: Typer
    vendored Click at 0.26.0, so ``CliRunner.invoke`` stops returning a
    ``click.testing.Result`` there, and ``click`` stops being installed at all
    unless something else asks for it. Nothing in this repository declares it.
    """
    return runner.invoke(
        app,
        [
            "run",
            "--manifest",
            str(dataset.manifest_path),
            "--kind",
            "resample-tracks",
            "--params",
            json.dumps({"target_fps": 30.0, "source_tracks_run_id": SOURCE_VARIANT}),
            *flags,
        ],
        input=stdin,
    )


def _regridded(dataset: Dataset) -> list[tuple[str, str]]:
    """Which entries the op wrote a re-gridded table for."""
    index = read_tracks_index(dataset)
    produced = index[index["producer"] == "resample-tracks"]
    return sorted((str(row.group), str(row.sequence)) for row in produced.itertuples())


# --- the flags -----------------------------------------------------------------


def test_an_op_run_covers_the_entries_the_flag_names(scoped: Dataset) -> None:
    """``--entries`` narrows an op run, where it used to be refused by name.

    Asserted on the tables the op wrote. An accepted-and-discarded flag runs
    over every entry and still exits zero.
    """
    result = _regrid(scoped, "--entries", "A:one")

    assert result.exit_code == 0, result.output
    assert _regridded(scoped) == [("A", "one")]


def test_an_op_run_covers_the_group_the_flag_names(scoped: Dataset) -> None:
    """``--groups`` names a cross product the media index enumerates."""
    result = _regrid(scoped, "--groups", "A")

    assert result.exit_code == 0, result.output
    assert _regridded(scoped) == [("A", "one"), ("A", "two")]


def test_an_op_run_covers_the_sequence_the_flag_names(scoped: Dataset) -> None:
    """``--sequences`` crosses every group, which makes it a product."""
    result = _regrid(scoped, "--sequences", "one")

    assert result.exit_code == 0, result.output
    assert _regridded(scoped) == [("A", "one"), ("B", "one")]


def test_an_unscoped_op_run_covers_everything(scoped: Dataset) -> None:
    """The control the three above need: an unset selector still means all."""
    result = _regrid(scoped)

    assert result.exit_code == 0, result.output
    assert _regridded(scoped) == sorted(ENTRIES)


def test_a_feature_run_covers_the_group_the_flag_names(scoped: Dataset) -> None:
    """The feature arm takes the same four flags, and had only ``--entries``."""
    result = runner.invoke(
        app,
        [
            "run",
            "--manifest",
            str(scoped.manifest_path),
            "--feature",
            "speed-angvel",
            "--groups",
            "A",
        ],
    )

    assert result.exit_code == 0, result.output
    storage = scoped.get_root("features") / "speed-angvel__from__tracks"
    written = sorted(path.name for path in storage.rglob("*.parquet"))
    assert written == ["A__one.parquet", "A__two.parquet"]


def test_a_repeated_entry_is_one_entry(scoped: Dataset) -> None:
    """The flag builds a selector, and a selector is a set of entries.

    A run covering one set of entries records one list however a caller wrote
    them, keeping a duplicated token off the identity.
    """
    result = _regrid(
        scoped, "--entries", "B:one", "--entries", "A:one", "--entries", "B:one"
    )

    assert result.exit_code == 0, result.output
    assert _regridded(scoped) == [("A", "one"), ("B", "one")]


def test_index_order_does_not_reach_what_an_op_covers(scoped: Dataset) -> None:
    """The entries an op covers do not depend on the order the index lists them.

    The fixture writes its media index in the reverse of its sorted order, and
    the flags below name their groups in the reverse of theirs. Neither one
    changes what the run covers.
    """
    result = _regrid(scoped, "--groups", "B", "--groups", "A")

    assert result.exit_code == 0, result.output
    assert _regridded(scoped) == [("A", "one"), ("A", "two"), ("B", "one")]


def test_scope_json_reaches_the_same_selector_as_the_flags(scoped: Dataset) -> None:
    """The machine channel and the human flags name one thing."""
    result = _regrid(scoped, "--scope", json.dumps({"groups": ["A"]}))

    assert result.exit_code == 0, result.output
    assert _regridded(scoped) == [("A", "one"), ("A", "two")]


def test_a_scope_naming_entries_covers_exactly_those_entries(
    scoped: Dataset,
) -> None:
    """The form the channel exists for, with no splitting rule on the way in.

    A pair arrives as a two-element array rather than as ``group:sequence``.
    ``parse_entry_tokens`` splits a token on its first colon, which leaves a
    group whose name holds one with no token spelling.
    """
    result = _regrid(scoped, "--scope", json.dumps({"entries": [["A", "one"]]}))

    assert result.exit_code == 0, result.output
    assert _regridded(scoped) == [("A", "one")]


def test_a_scope_from_a_file_reaches_the_same_selector(
    scoped: Dataset, tmp_path: Path
) -> None:
    """Accepts ``@path.json``, the second form ``load_json_arg`` already backs."""
    payload = tmp_path / "scope.json"
    _ = payload.write_text(json.dumps({"groups": ["A"]}), encoding="utf-8")

    result = _regrid(scoped, "--scope", f"@{payload}")

    assert result.exit_code == 0, result.output
    assert _regridded(scoped) == [("A", "one"), ("A", "two")]


def test_a_scope_from_stdin_reaches_the_same_selector(scoped: Dataset) -> None:
    """``@-``, the third form the help text promises.

    A queue building an argv pipes the selector rather than writing a file for
    it. ``--params`` reads stdin the same way, and the two cannot both do it.
    """
    result = _regrid(scoped, "--scope", "@-", stdin=json.dumps({"groups": ["A"]}))

    assert result.exit_code == 0, result.output
    assert _regridded(scoped) == [("A", "one"), ("A", "two")]


# --- a selection by sequence tag ---------------------------------------------


def _tag_sites(dataset: Dataset) -> None:
    """Tag the entries with the site each was recorded at."""
    _ = write_tags(
        dataset,
        tag_table(
            {
                ("A", "one"): {"site": "a"},
                ("A", "two"): {"site": "b"},
                ("B", "one"): {"site": "b"},
            },
            {"site": "categorical"},
        ),
    )


def _by_site(*sites: str) -> str:
    """The ``--scope`` value that selects the entries recorded at *sites*."""
    return json.dumps({"sequence_tags": {"site": list(sites)}})


def _feature_run(dataset: Dataset, *flags: str) -> Result:
    """``mosaic run --feature speed-angvel --json`` over *dataset*."""
    return runner.invoke(
        app,
        [
            "run",
            "--manifest",
            str(dataset.manifest_path),
            "--feature",
            "speed-angvel",
            *flags,
            "--json",
        ],
    )


def test_a_feature_run_by_tag_has_the_run_id_of_the_entries_it_selects(
    scoped: Dataset,
) -> None:
    """The selection lowers to entries before anything runs.

    The run is asked for by tag and then for the same entry by name. Both must
    name one run, which the second finds already computed.
    """
    _tag_sites(scoped)

    by_tag = _feature_run(scoped, "--scope", _by_site("a"))
    by_name = _feature_run(scoped, "--entries", "A:one")

    assert by_tag.exit_code == 0, by_tag.output
    assert by_name.exit_code == 0, by_name.output
    assert json.loads(by_tag.stdout)["run_id"] == json.loads(by_name.stdout)["run_id"]
    assert json.loads(by_name.stdout)["cache_hit"] is True
    storage = scoped.get_root("features") / "speed-angvel__from__tracks"
    assert sorted(path.name for path in storage.rglob("*.parquet")) == [
        "A__one.parquet"
    ]


@dataclass(frozen=True)
class _ReportedRun:
    """What ``mosaic run --feature`` reads of a finished run."""

    execution_id: str = "01H00000000000000000000000"
    feature: str = "speed-angvel"
    run_id: str = "0.0-0000000000"
    cache_hit: bool = False
    failed_entries: tuple[str, ...] = ()
    entries_written: int = 0


def test_a_feature_run_reads_the_revision_its_tag_selection_was_lowered_against(
    scoped: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run is handed the revision of the table the selection read, and no other."""
    _tag_sites(scoped)
    seen: list[object] = []

    def run_feature(ds: Dataset, feature: Feature, **kwargs: object) -> _ReportedRun:
        seen.append(kwargs.get("tag_revision"))
        return _ReportedRun()

    monkeypatch.setattr(run_module, "run_feature", run_feature)

    by_tag = _feature_run(scoped, "--scope", _by_site("a"))
    by_name = _feature_run(scoped, "--entries", "A:one")

    assert by_tag.exit_code == 0, by_tag.output
    assert by_name.exit_code == 0, by_name.output
    revision = selection_tag_table(scoped).ref
    assert revision is not None
    assert seen == [revision, None]


def test_a_feature_run_by_tag_covers_every_entry_holding_the_value(
    scoped: Dataset,
) -> None:
    _tag_sites(scoped)

    result = _feature_run(scoped, "--scope", _by_site("b"))

    assert result.exit_code == 0, result.output
    storage = scoped.get_root("features") / "speed-angvel__from__tracks"
    assert sorted(path.name for path in storage.rglob("*.parquet")) == [
        "A__two.parquet",
        "B__one.parquet",
    ]


def test_an_op_run_by_tag_lowers_to_the_same_entries(scoped: Dataset) -> None:
    _tag_sites(scoped)

    result = _regrid(scoped, "--scope", _by_site("b"))

    assert result.exit_code == 0, result.output
    assert _regridded(scoped) == [("A", "two"), ("B", "one")]


def test_a_tag_selection_beside_another_key_is_refused(scoped: Dataset) -> None:
    _tag_sites(scoped)
    selector = json.dumps({"sequence_tags": {"site": ["a"]}, "groups": ["A"]})

    result = _regrid(scoped, "--scope", selector)

    assert result.exit_code == 1
    assert "sequence_tags" in result.output
    assert "groups" in result.output
    assert _regridded(scoped) == []


@pytest.mark.parametrize(
    "selector",
    [
        {"sequence_tags": ["site"]},
        {"sequence_tags": {"site": "a"}},
        {"sequence_tags": {"site": [None]}},
        {"sequence_tags": {"site": [["a"]]}},
    ],
    ids=["list", "bare-value", "null", "nested"],
)
def test_a_malformed_tag_selection_is_refused(
    scoped: Dataset, selector: object
) -> None:
    _tag_sites(scoped)

    result = _regrid(scoped, "--scope", json.dumps(selector))

    assert result.exit_code == 1
    assert "sequence_tags" in result.output
    assert _regridded(scoped) == []


def test_an_unknown_tag_is_refused_naming_the_tags_that_exist(
    scoped: Dataset,
) -> None:
    _tag_sites(scoped)

    result = _regrid(
        scoped, "--scope", json.dumps({"sequence_tags": {"colour": ["red"]}})
    )

    assert result.exit_code == 1
    assert "colour" in result.output
    assert "site" in result.output
    assert _regridded(scoped) == []


def test_an_empty_selection_is_refused_with_the_revision_it_read(
    scoped: Dataset,
) -> None:
    _tag_sites(scoped)

    result = _regrid(scoped, "--scope", _by_site("z"), "--json")

    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert payload["kind"] == "invalid"
    assert "'z'" in payload["message"]
    assert "revision 1" in payload["message"]
    assert payload["detail"] == {"revision": 1, "tags": {"site": ["z"]}}
    assert _regridded(scoped) == []


def test_a_tag_selection_of_an_entry_the_dataset_lacks_is_refused_naming_it(
    scoped: Dataset,
) -> None:
    _ = write_tags(
        scoped,
        tag_table(
            {("A", "one"): {"site": "a"}, ("Z", "gone"): {"site": "a"}},
            {"site": "categorical"},
        ),
    )

    result = _regrid(scoped, "--scope", _by_site("a"), "--json")

    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert payload["kind"] == "invalid"
    assert "('Z', 'gone')" in payload["message"]
    assert "mosaic sequence-tags import" in payload["message"]
    assert _regridded(scoped) == []


def test_a_tag_selection_of_a_dataset_without_tags_says_how_to_import_them(
    scoped: Dataset,
) -> None:
    result = _regrid(scoped, "--scope", _by_site("a"), "--json")

    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert payload["kind"] == "invalid"
    assert "mosaic sequence-tags import" in payload["message"]
    assert payload["detail"] is None


# --- a saved selection ---------------------------------------------------------


@pytest.fixture
def day1(scoped: Dataset) -> Dataset:
    """The scoped dataset with ``day1`` saved over its two ``A`` entries."""
    _ = save_selection(scoped, "day1", [("A", "one"), ("A", "two")])
    return scoped


def test_a_selection_token_runs_a_feature_over_the_selection(day1: Dataset) -> None:
    result = _feature_run(day1, "--entries", "@day1")

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["entries_written"] == 2
    storage = day1.get_root("features") / "speed-angvel__from__tracks"
    written = sorted(path.name for path in storage.rglob("*.parquet"))
    assert written == ["A__one.parquet", "A__two.parquet"]


def test_a_selection_token_makes_the_run_id_of_the_entries_it_holds(
    day1: Dataset,
) -> None:
    """An op's run id carries its scope, and the selection leaves the id alone."""
    named = _regrid(day1, "--entries", "A:one", "--entries", "A:two", "--json")
    selected = _regrid(day1, "--entries", "@day1", "--json")

    assert named.exit_code == 0, named.output
    assert selected.exit_code == 0, selected.output
    assert json.loads(selected.stdout)["run_id"] == json.loads(named.stdout)["run_id"]
    assert _regridded(day1) == [("A", "one"), ("A", "two")]


@pytest.mark.parametrize(
    "flags",
    [
        ("--entries", "@day1", "--entries", "A:one"),
        ("--entries", "@day1", "--groups", "A"),
        ("--entries", "@day1", "--sequences", "one"),
    ],
    ids=["entry-token", "groups", "sequences"],
)
def test_a_selection_token_excludes_every_other_scope_flag(
    day1: Dataset, flags: tuple[str, ...]
) -> None:
    result = _regrid(day1, *flags)

    assert result.exit_code == 1
    assert "@day1" in result.output
    assert _regridded(day1) == [], "a refused run must write nothing"


def test_a_colon_makes_the_token_a_sequence_name(day1: Dataset) -> None:
    """``:@day1`` is the sequence ``@day1`` of the empty group, not the selection."""
    result = _regrid(day1, "--entries", ":@day1")

    assert result.exit_code != 0
    assert "No selection named" not in result.output
    assert _regridded(day1) == []


def test_scope_json_naming_a_selection_runs_over_its_entries(day1: Dataset) -> None:
    result = _regrid(day1, "--scope", json.dumps({"selection": "day1"}))

    assert result.exit_code == 0, result.output
    assert _regridded(day1) == [("A", "one"), ("A", "two")]


@pytest.mark.parametrize(
    "scope",
    [
        {"selection": "day1", "groups": ["g"]},
        {"selection": "day1", "entries": [["A", "one"]]},
        {"selection": ["day1"]},
    ],
    ids=["groups", "entries", "not-a-name"],
)
def test_a_selection_key_stands_alone_in_a_scope(day1: Dataset, scope: object) -> None:
    result = _regrid(day1, "--scope", json.dumps(scope))

    assert result.exit_code == 1
    assert "selection" in result.output
    assert _regridded(day1) == []


def test_a_missing_selection_is_refused_naming_the_selections_present(
    day1: Dataset,
) -> None:
    result = _regrid(day1, "--entries", "@nope", "--json")

    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert payload["reason"] == "selection_not_found"
    assert "day1" in payload["message"]
    assert _regridded(day1) == []


def test_an_entry_list_in_params_is_not_resolved_as_a_selection(
    day1: Dataset,
) -> None:
    result = runner.invoke(
        app,
        [
            "run",
            "--manifest",
            str(day1.manifest_path),
            "--kind",
            "resample-tracks",
            "--params",
            json.dumps(
                {
                    "target_fps": 30.0,
                    "source_tracks_run_id": SOURCE_VARIANT,
                    "entries": ["@day1"],
                }
            ),
        ],
    )

    assert result.exit_code == 1
    assert "--entries" in result.output
    assert _regridded(day1) == []


# --- overwrite -----------------------------------------------------------------


def test_an_op_run_accepts_overwrite_and_recomputes(scoped: Dataset) -> None:
    """``--overwrite`` was refused with ``--kind`` while six ops ignored it.

    The re-gridded table is replaced with a file the op would never write, and
    the flag has to put a readable one back. Asserted on the content rather
    than on the exit code, which an accepted-and-dropped flag also returns.
    """
    assert _regrid(scoped, "--entries", "A:one").exit_code == 0
    index = read_tracks_index(scoped)
    produced = index[index["producer"] == "resample-tracks"]
    written = scoped.resolve_path(str(produced.iloc[0]["abs_path"]))
    _ = Path(written).write_bytes(b"not a parquet file")

    assert _regrid(scoped, "--entries", "A:one").exit_code == 0
    assert Path(written).read_bytes() == b"not a parquet file", (
        "a reuse must leave the table it already wrote"
    )

    result = _regrid(scoped, "--entries", "A:one", "--overwrite")

    assert result.exit_code == 0, result.output
    assert len(pd.read_parquet(written)) > 0


# --- what is refused -----------------------------------------------------------


def test_an_op_run_refuses_refit(scoped: Dataset) -> None:
    """``--refit`` fits a feature step again, which an op has no way to do."""
    result = _regrid(scoped, "--entries", "A:one", "--refit")

    assert result.exit_code == 1
    assert "--refit fits a feature step again" in result.output
    assert "--kind" in result.output
    assert _regridded(scoped) == []
    logs = run_log_dir(scoped.base_dir)
    assert not logs.exists() or not any(logs.iterdir())


def test_entries_beside_groups_is_refused_naming_both_forms(scoped: Dataset) -> None:
    """One selector, two ways of writing it, and the message names both."""
    result = _regrid(scoped, "--entries", "A:one", "--groups", "A")

    assert result.exit_code == 1
    assert "entries" in result.output
    assert "groups" in result.output


def test_a_scope_key_in_params_is_refused_for_an_op(scoped: Dataset) -> None:
    """The keys an op run used to take its scope from, now named as flags."""
    result = runner.invoke(
        app,
        [
            "run",
            "--manifest",
            str(scoped.manifest_path),
            "--kind",
            "resample-tracks",
            "--params",
            json.dumps(
                {
                    "target_fps": 30.0,
                    "source_tracks_run_id": SOURCE_VARIANT,
                    "entries": [["A", "one"]],
                }
            ),
        ],
    )

    assert result.exit_code == 1
    assert "--entries" in result.output
    assert _regridded(scoped) == [], "a refused run must write nothing"


def test_a_scope_key_in_params_is_refused_for_a_feature(scoped: Dataset) -> None:
    """Refused on the feature arm too, where it was an unknown params field."""
    result = runner.invoke(
        app,
        [
            "run",
            "--manifest",
            str(scoped.manifest_path),
            "--feature",
            "speed-angvel",
            "--params",
            json.dumps({"groups": ["A"]}),
        ],
    )

    assert result.exit_code == 1
    assert "--groups" in result.output


def test_a_scope_free_op_is_refused_a_scope_at_the_command_line(
    scoped: Dataset,
) -> None:
    """A training step reads a prepared directory and covers no entry.

    Driven through the command because a unit call to the checker proves only
    that the checker works. What has to hold is that the flags reach it.
    """
    result = runner.invoke(
        app,
        [
            "run",
            "--manifest",
            str(scoped.manifest_path),
            "--kind",
            "train-pose",
            "--params",
            json.dumps({"data": "datasets/pose/data.yaml"}),
            "--groups",
            "A",
        ],
    )

    assert result.exit_code != 0
    assert "train-pose takes no entry scope" in result.output


def test_convert_tracks_run_converts_only_the_entries_the_flag_names(
    tmp_path: Path,
) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 4, "s2": 4}}})

    result = runner.invoke(
        app,
        [
            "run",
            "--manifest",
            str(ds.manifest_path),
            "--kind",
            "convert-tracks",
            "--params",
            json.dumps({"source_format": "calms21_npy"}),
            "--entries",
            "train:s2",
        ],
    )

    assert result.exit_code == 0, result.output
    index = read_tracks_index(ds)
    assert list(zip(index["group"], index["sequence"], strict=True)) == [
        ("train", "s2")
    ]


def test_convert_tracks_run_takes_a_group_and_a_scope_object_without_media(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.helpers import entry_error_lines, fail_calms21_sequence, latest_snapshot

    ds = calms21_dataset(
        tmp_path / "ds", {"train": {"a": {"s1": 4, "s2": 4}}, "test": {"a": {"s3": 4}}}
    )
    base = [
        "run",
        "--manifest",
        str(ds.manifest_path),
        "--kind",
        "convert-tracks",
        "--params",
        json.dumps({"source_format": "calms21_npy"}),
    ]

    grouped = runner.invoke(app, [*base, "--groups", "test"])

    assert grouped.exit_code == 0, grouped.output
    index = read_tracks_index(ds)
    assert list(zip(index["group"], index["sequence"], strict=True)) == [("test", "s3")]

    fail_calms21_sequence(monkeypatch, "s2")
    scoped = runner.invoke(
        app,
        [
            *base,
            "--scope",
            json.dumps({"entries": [["train", "s1"], ["train", "s2"]]}),
            "--json",
        ],
    )

    assert scoped.exit_code == 0, scoped.output
    assert json.loads(scoped.stdout)["status"] == "partial"
    snapshot = latest_snapshot(ds)
    assert snapshot["status"] == "finished"
    assert (snapshot["entries_written"], snapshot["entries_failed"]) == (1, 1)
    [line] = entry_error_lines(ds, snapshot["execution_id"])
    assert "train__s2" in line


def test_a_scope_free_op_is_not_refused_when_no_scope_is_named(
    scoped: Dataset,
) -> None:
    """The other side, which keeps the refusal above from passing by refusing always.

    The op gets past the scope check and fails on its own missing tool
    environment, which is as far as this dataset takes it.
    """
    result = runner.invoke(
        app,
        [
            "run",
            "--manifest",
            str(scoped.manifest_path),
            "--kind",
            "train-pose",
            "--params",
            json.dumps({"data": "datasets/pose/data.yaml"}),
        ],
    )

    assert "takes no entry scope" not in result.output


def test_scope_beside_a_human_flag_is_refused(tmp_path: Path) -> None:
    """Naming a scope twice, refused before the dataset is opened.

    Driven at a manifest that does not exist, which pins the ordering. The same
    refusal below ``load_dataset`` reports the missing file first.
    """
    result = runner.invoke(
        app,
        [
            "run",
            "--manifest",
            str(tmp_path / "absent" / "dataset.yaml"),
            "--kind",
            "resample-tracks",
            "--scope",
            json.dumps({}),
            "--entries",
            "A:one",
        ],
    )

    assert result.exit_code == 1
    assert "--scope" in result.output
    assert "--entries" in result.output
    assert "Manifest not found" not in result.output


def test_scope_beside_graph_request_is_refused_by_name(scoped: Dataset) -> None:
    """A step covers the entries its plan resolved, and the payload is unread.

    The refusal ran after the JSON was parsed before it moved up beside the
    argument checks, which reported a malformed ``--scope`` as bad JSON rather
    than as one that may not be given at all.
    """
    result = runner.invoke(
        app,
        [
            "run",
            "--manifest",
            str(scoped.manifest_path),
            "--graph-request",
            "01REQ00000000000000000000",
            "--step",
            "speed",
            "--scope",
            "[]",
        ],
    )

    assert result.exit_code == 1
    assert "--scope" in result.output
    assert "--graph-request" in result.output
    assert "--step-entries" in result.output
    assert "must be a JSON object" not in result.output


def test_a_scope_that_is_not_a_json_object_is_refused_plainly(
    scoped: Dataset,
) -> None:
    """A JSON array reads as a plain sentence instead of a validator union."""
    result = _regrid(scoped, "--scope", "[]")

    assert result.exit_code == 1
    assert "--scope must be a JSON object" in result.output


CAMERA_SCOPE = Scope(entries=[("A", "one", "cam0")])
"""One camera of one entry of the fixture."""


def _camera_flags() -> tuple[str, str]:
    return "--scope", json.dumps({"entries": [["A", "one", "cam0"]]})


def _run(dataset: Dataset, *flags: str) -> Result:
    return runner.invoke(app, ["run", "--manifest", str(dataset.manifest_path), *flags])


def test_a_camera_addressed_scope_is_refused_on_the_kind_arm(
    scoped: Dataset,
) -> None:
    result = _regrid(scoped, *_camera_flags())

    assert result.exit_code == 1
    expected = camera_scope_refusal("resample-tracks", CAMERA_SCOPE, "refuses")
    assert expected in result.output


def test_a_camera_addressed_scope_is_refused_on_the_feature_arm(
    scoped: Dataset,
) -> None:
    """A feature run refuses a camera, since its output is keyed without one."""
    result = _run(scoped, "--feature", "speed-angvel", *_camera_flags())

    assert result.exit_code == 1
    expected = camera_scope_refusal("speed-angvel", CAMERA_SCOPE, "refuses")
    assert expected in result.output


def test_an_op_that_narrows_takes_a_camera_addressed_scope(scoped: Dataset) -> None:
    """The flags pass it on, and the op answers for the camera."""
    result = _run(scoped, "--kind", "export-store", *_camera_flags())

    assert result.exit_code == 1
    assert "does not read the camera of a scope" not in result.output
    assert isinstance(result.exception, SystemExit), "a message, not a traceback"
    assert "camera cam0: no imgstore rows to export" in result.output


def test_an_export_with_nothing_to_export_reports_an_envelope(
    scoped: Dataset,
) -> None:
    result = _run(scoped, "--kind", "export-store", "--json", *_camera_flags())

    assert result.exit_code == 1
    envelope = json.loads(result.stdout)
    assert envelope["kind"] == "conflict"
    assert "no imgstore rows to export" in envelope["message"]


def test_an_op_that_takes_no_scope_says_so_ahead_of_the_camera(
    scoped: Dataset,
) -> None:
    result = _run(
        scoped,
        "--kind",
        "train-pose",
        "--params",
        '{"data": "data.yaml"}',
        *_camera_flags(),
    )

    assert result.exit_code == 1
    assert "takes no entry scope" in result.output
    assert "does not read the camera of a scope" not in result.output


def test_an_unknown_kind_is_reported_ahead_of_the_camera(scoped: Dataset) -> None:
    result = _run(scoped, "--kind", "no-such-op", *_camera_flags())

    assert result.exit_code == 1
    assert "no-such-op" in result.output
    assert "does not read the camera of a scope" not in result.output


# --- how a refusal reads ---------------------------------------------------------


def test_a_refused_scope_names_the_flags_this_command_offers(scoped: Dataset) -> None:
    """The checker answers in ``Scope(...)``, which nobody types at a terminal.

    Both halves are asserted. The consequence the checker states is what decides
    whether to narrow or to proceed, and no flag list replaces it -- a rewrite
    that dropped it would leave a message saying which flags exist and not why
    they matter here.
    """
    result = runner.invoke(
        app,
        [
            "run",
            "--manifest",
            str(scoped.manifest_path),
            "--kind",
            "transcode",
            "--params",
            json.dumps({"target": "analysis"}),
        ],
    )

    assert result.exit_code == 1
    assert "re-encode every video in the dataset" in result.output
    assert "--entries group:sequence" in result.output
    assert "--groups / --sequences" in result.output
    assert "--scope" in result.output


def test_a_pipeline_refusal_names_the_flag_that_command_offers(
    scoped: Dataset, tmp_path: Path
) -> None:
    """``mosaic pipeline`` offers ``--entry``, and used to answer with a traceback.

    ``plan_pipeline`` raises the refusal and no verb caught it. The message
    reached a terminal under a stack trace or not at all.
    """
    recipe = tmp_path / "recipe.json"
    _ = recipe.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "steps": [
                    {"id": "export", "type": "op", "kind": "export-store", "params": {}}
                ],
            }
        )
    )

    result = runner.invoke(
        app,
        [
            "pipeline",
            "plan",
            "--manifest",
            str(scoped.manifest_path),
            "--recipe",
            f"@{recipe}",
        ],
    )

    assert result.exit_code == 1
    assert result.exception is None or isinstance(result.exception, SystemExit), (
        "a refusal must be a message, not a traceback"
    )
    assert "covers one entry and this scope resolves 3" in result.output
    assert "--entry group:sequence" in result.output


def test_a_refused_scope_under_json_is_an_invalid_envelope(scoped: Dataset) -> None:
    """The one JSON value on stdout names the kind and the flags that answer it."""
    result = runner.invoke(
        app,
        [
            "run",
            "--manifest",
            str(scoped.manifest_path),
            "--kind",
            "transcode",
            "--params",
            json.dumps({"target": "analysis"}),
            "--json",
        ],
    )

    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert payload["kind"] == "invalid"
    assert "re-encode every video in the dataset" in payload["message"]
    assert "--entries group:sequence" in payload["message"]


def test_a_pipeline_refusal_under_json_is_an_invalid_envelope(
    scoped: Dataset, tmp_path: Path
) -> None:
    recipe = tmp_path / "recipe.json"
    _ = recipe.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "steps": [
                    {"id": "export", "type": "op", "kind": "export-store", "params": {}}
                ],
            }
        )
    )

    result = runner.invoke(
        app,
        [
            "pipeline",
            "plan",
            "--manifest",
            str(scoped.manifest_path),
            "--recipe",
            f"@{recipe}",
            "--json",
        ],
    )

    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert payload["kind"] == "invalid"
    assert "--entry group:sequence" in payload["message"]


# --- a probe or a named subset of a step ---------------------------------------


def _speed_request(dataset: Dataset) -> Request:
    """A submitted one-step request that computes ``speed-angvel`` over the entries."""
    recipe = Recipe.model_validate(
        {
            "schema_version": 1,
            "name": "speed",
            "steps": [
                {
                    "id": "speed",
                    "type": "feature",
                    "feature": "speed-angvel",
                    "inputs": ["tracks"],
                }
            ],
        }
    )
    return submit_request(dataset, recipe).request


def _step(dataset: Dataset, request_id: str, *flags: str) -> Result:
    return runner.invoke(
        app,
        [
            "run",
            "--manifest",
            str(dataset.manifest_path),
            "--graph-request",
            request_id,
            "--step",
            "speed",
            *flags,
        ],
    )


SUBSET_ID = "01SUBSET000000000000000000"


@pytest.mark.parametrize(
    ("flags", "named"),
    [
        (["--probe", "2"], "--graph-request"),
        (["--step-entries", "A:one"], "--graph-request"),
    ],
)
def test_a_subset_flag_needs_graph_request(
    scoped: Dataset, flags: list[str], named: str
) -> None:
    result = _regrid(scoped, *flags, "--execution-id", SUBSET_ID)

    assert result.exit_code == 2
    assert named in result.output


def test_probe_beside_step_entries_is_refused(scoped: Dataset) -> None:
    request = _speed_request(scoped)

    result = _step(
        scoped,
        request.request_id,
        "--probe",
        "2",
        "--step-entries",
        "A:one",
        "--execution-id",
        SUBSET_ID,
    )

    assert result.exit_code == 2
    assert "--probe" in result.output
    assert "--step-entries" in result.output


@pytest.mark.parametrize("flags", [["--probe", "2"], ["--step-entries", "A:one"]])
def test_a_subset_needs_an_execution_id(scoped: Dataset, flags: list[str]) -> None:
    request = _speed_request(scoped)

    result = _step(scoped, request.request_id, *flags)

    assert result.exit_code == 2
    assert "--execution-id" in result.output


@pytest.mark.parametrize("flags", [["--probe", "2"], ["--step-entries", "A:one"]])
def test_the_steps_own_execution_id_is_a_usage_error(
    scoped: Dataset, flags: list[str]
) -> None:
    request = _speed_request(scoped)
    own = request.execution_of("speed")

    result = _step(scoped, request.request_id, *flags, "--execution-id", own)

    assert result.exit_code == 2
    assert "--execution-id" in result.output
    assert read_run(run_log_dir(scoped.base_dir), own) is None


@pytest.mark.parametrize(
    ("flags", "named"),
    [
        (["--workers", "2"], "--workers"),
        (["--workers", "2", "--parallel-mode", "thread"], "--parallel-mode"),
        (
            ["--workers", "2", "--min-free-memory-fraction", "0.1"],
            "--min-free-memory-fraction",
        ),
        (["--workers", "2", "--admission-margin", "1.5"], "--admission-margin"),
        (["--overwrite"], "--overwrite"),
    ],
)
def test_a_probe_refuses_the_flags_it_sets_itself(
    scoped: Dataset, flags: list[str], named: str
) -> None:
    request = _speed_request(scoped)

    result = _step(
        scoped, request.request_id, "--probe", "2", "--execution-id", SUBSET_ID, *flags
    )

    assert result.exit_code == 2
    assert named in result.output
    assert read_run(run_log_dir(scoped.base_dir), SUBSET_ID) is None


@pytest.mark.parametrize("flags", [["--probe", "2"], ["--step-entries", "A:one"]])
def test_a_subset_refuses_refit(scoped: Dataset, flags: list[str]) -> None:
    request = _speed_request(scoped)

    result = _step(
        scoped, request.request_id, *flags, "--execution-id", SUBSET_ID, "--refit"
    )

    assert result.exit_code == 2
    assert "--refit" in result.output
    assert read_run(run_log_dir(scoped.base_dir), SUBSET_ID) is None


def test_refit_reaches_the_feature_run(
    scoped: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[object] = []

    def run_feature(ds: Dataset, feature: Feature, **kwargs: object) -> _ReportedRun:
        seen.append(kwargs.get("refit"))
        return _ReportedRun()

    monkeypatch.setattr(run_module, "run_feature", run_feature)

    asked = _feature_run(scoped, "--refit")
    plain = _feature_run(scoped)

    assert asked.exit_code == 0, asked.output
    assert plain.exit_code == 0, plain.output
    assert seen == [True, False]


def test_refit_runs_a_requests_complete_step_again(
    scoped: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mosaic.core.pipeline.graph import step as step_module

    spy = Mock(wraps=step_module.run_feature)
    monkeypatch.setattr(step_module, "run_feature", spy)
    request = _speed_request(scoped)
    first = _step(scoped, request.request_id)

    result = _step(scoped, request.request_id, "--refit")

    assert first.exit_code == 0, first.output
    assert result.exit_code == 0, result.output
    assert [call.kwargs.get("refit") for call in spy.call_args_list] == [False, True]


@pytest.mark.parametrize("count", ["0", "6"])
def test_a_probe_count_out_of_range_is_a_usage_error(
    scoped: Dataset, count: str
) -> None:
    request = _speed_request(scoped)

    result = _step(
        scoped, request.request_id, "--probe", count, "--execution-id", SUBSET_ID
    )

    assert result.exit_code == 2
    assert "--probe" in result.output


def test_a_probe_reports_its_subset_and_entries(scoped: Dataset) -> None:
    request = _speed_request(scoped)

    result = _step(
        scoped,
        request.request_id,
        "--probe",
        "2",
        "--execution-id",
        SUBSET_ID,
        "--json",
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["execution_id"] == SUBSET_ID
    assert payload["subset"] == "probe"
    assert payload["entries_asked"] == ["A:one", "A:two"]


def test_step_entries_run_those_entries_with_the_workers_given(
    scoped: Dataset,
) -> None:
    request = _speed_request(scoped)

    result = _step(
        scoped,
        request.request_id,
        "--step-entries",
        "B:one",
        "--step-entries",
        "A:two",
        "--workers",
        "2",
        "--execution-id",
        SUBSET_ID,
        "--json",
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["subset"] == "named"
    assert payload["entries_asked"] == ["A:two", "B:one"]
    storage = scoped.get_root("features") / "speed-angvel__from__tracks"
    written = sorted(path.name for path in storage.rglob("*.parquet"))
    assert written == ["A__two.parquet", "B__one.parquet"]


def test_the_steps_own_attempt_reports_no_subset(scoped: Dataset) -> None:
    request = _speed_request(scoped)

    result = _step(scoped, request.request_id, "--json")

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["subset"] == ""
    assert payload["entries_asked"] == ["A:one", "A:two", "B:one"]
