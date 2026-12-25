"""An unpinned read of the tracks leaves out each row of unknown camera.

A tracker or ``infer-*`` row whose camera nothing names, on an entry that the media
index lists with several cameras, was made before per-camera tracking. A read that
names no tracks variant does not choose it, so every such reader resolves the same
variant. A read that names the variant reads it, and the row stays in the index.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from mosaic.agent.mcp.spec import SubmittedPipeline
from mosaic.agent.mcp.summaries import summarize
from mosaic.cli import app
from mosaic.cli._context import run_log_dir_for
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.helpers import make_entry_key
from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.behavior.visualization_library.helpers import require_pixel_inputs
from mosaic.core.pipeline._utils import ResolvedScope
from mosaic.core.pipeline.graph import (
    BoundRef,
    IdentityUnresolved,
    Recipe,
    Request,
    load_request,
    plan_pipeline,
    submit_request,
)
from mosaic.core.pipeline.graph import request as request_module
from mosaic.core.pipeline.graph.recipe_store import recipe_path
from mosaic.core.pipeline.graph.rollup import request_rollup
from mosaic.core.pipeline.graph.serialize import plan_wire, unknown_camera_wire
from mosaic.core.pipeline.index_commit import forget_pending
from mosaic.core.pipeline.input_size import NO_COVARIATES, tracks_covariates
from mosaic.core.pipeline.inventory import (
    entry_universe,
    inventory,
    reportable_universe,
)
from mosaic.core.pipeline.iteration import yield_sequences
from mosaic.core.pipeline.ops import IdentityDeferred, run_op
from mosaic.core.pipeline.manifest import (
    build_manifest,
    refuse_mixed_track_schemas,
    tracks_variants_for,
)
from mosaic.core.pipeline.run import load_values, run_feature
from mosaic.core.pipeline.run_commands import camera_run_clause
from mosaic.core.pipeline.track_space import require_pixel_positions
from mosaic.core.pipeline.tracks_identity import (
    tracks_variant_root,
    write_tracks_variant,
)
from mosaic.core.pipeline.tracks_index import (
    AmbiguousTracksVariant,
    entry_tracks_row,
    read_frame_extents,
    read_tracks_index,
    read_variant_rows,
    rows_without_tracklets,
    select_variant_rows,
    tracklets_by_entry,
    tracks_compositions,
    tracks_rows,
    UnknownCameraWarning,
    unknown_camera_message,
    unpinned_candidates,
    unpinned_read,
    variant_entry_rows,
)
from mosaic.core.pipeline.types import Inputs
from mosaic.core.pipeline.types.results import TracksColumn
from mosaic.core.pipeline.values import plan_values
from mosaic.core.scope import Scope
from mosaic.runlog import batch_commit_state, read_run
from mosaic.tracking import register_ops
from mosaic.tracking.ops.chained_tracks import chained_source_rows
from tests.helpers import (
    add_recorded_variant,
    add_tracks_table,
    camera_clips,
    commit,
    copy_of,
    ended_entries_of,
    execution_id,
    expect_entries,
    in_a_batch,
    invoke_json,
    invoke_ok,
    latest_events,
    make_dataset,
    observed,
    run_speed,
    set_tracks_cell,
    speed_recipe,
    wait_for,
    track_table,
    tree_snapshot,
    write_media_index,
)

_MULTI: Entry = ("g", "multi")
_SOLO: Entry = ("g", "solo")
_CONVERSION = "convert-trex_npz.0.2-aaaaaaaaaa"
_REMEDY = (
    r"(?s)before per-camera tracking.*mosaic reconcile -m <manifest> --apply.*"
    r"track the entry again with the camera set \(`mosaic track trex \.\.\. "
    r"--set camera=<camera>`\) and read those tracks.*name the variant"
)


_BATCH = execution_id(61)


@pytest.mark.parametrize(
    ("variants", "producer"),
    [
        (("trex.0.1-aaaaaaaaaa", "trex.0.2-bbbbbbbbbb"), "trex"),
        (("infer-pose.0.2-aaaaaaaaaa",), "infer-pose"),
        (("infer-pose.0.2-aaaaaaaaaa", "trex.0.1-aaaaaaaaaa"), ""),
        (("trex-aaaaaaaaaa",), ""),
    ],
)
def test_the_message_names_the_command_of_the_one_producer(
    variants: tuple[str, ...], producer: str
) -> None:
    message = unknown_camera_message({_MULTI: variants})

    assert f"({camera_run_clause(producer)})" in message


def _dataset(base: Path) -> Dataset:
    """An entry of two cameras and an entry of one."""
    ds = make_dataset(base)
    write_media_index(
        ds, camera_clips((*_MULTI, ("left", "right")), (*_SOLO, ("left",)))
    )
    return ds


def _blank_and_left(ds: Dataset) -> tuple[str, str]:
    """A variant that names no camera on both entries, and one of ``left``."""
    blank = add_recorded_variant(
        ds, "trex", _MULTI, _SOLO, std_format="mosaic_v1", carries_tracklets=False
    )
    left = add_recorded_variant(
        ds,
        "trex",
        _MULTI,
        camera="left",
        std_format="mosaic_v1",
        carries_tracklets=True,
    )
    return blank, left


def _resolved(frame: pd.DataFrame, entry: Entry = _MULTI) -> list[str]:
    """The variants of *entry*'s rows in *frame*."""
    group, sequence = entry
    hit = frame[(frame["group"] == group) & (frame["sequence"] == sequence)]
    return [str(run_id) for run_id in hit["run_id"]]


def _manifest_variant(ds: Dataset) -> str:
    manifest, _ = build_manifest(ds, Inputs(("tracks",)))
    ((table, _),) = manifest[make_entry_key(*_MULTI)].file_specs
    return table.path.parent.name


def _variants_of_readers(ds: Dataset) -> dict[str, list[str]]:
    """The variants of the multi-camera entry that each unpinned reader chose."""
    row = entry_tracks_row(ds, *_MULTI, None)
    return {
        "manifest": [_manifest_variant(ds)],
        "entry row": _resolved(row),
        "variant rows": _resolved(read_variant_rows(ds)),
        "chained source": _resolved(
            chained_source_rows(ds, None, None, producer="resample-tracks").rows
        ),
    }


def test_every_unpinned_reader_resolves_the_variant_of_a_known_camera(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    blank, left = _blank_and_left(ds)

    read = _variants_of_readers(ds)

    assert read == {name: [left] for name in read}
    assert _resolved(unpinned_candidates(ds, tracks_rows(ds))) == [left]
    assert _resolved(unpinned_candidates(ds, tracks_rows(ds)), _SOLO) == [blank]
    assert sorted((group, sequence) for group, sequence, _ in yield_sequences(ds)) == [
        _MULTI,
        _SOLO,
    ]
    assert set(entry_universe(ds)) == {_MULTI, _SOLO}
    refuse_mixed_track_schemas(ds)


def test_the_rows_left_out_stay_in_the_index(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    blank, left = _blank_and_left(ds)
    before = tree_snapshot(ds.get_root("tracks"))

    _ = build_manifest(ds, Inputs(("tracks",)))

    index = read_tracks_index(ds)
    assert sorted(_resolved(index)) == sorted([blank, left])
    assert tree_snapshot(ds.get_root("tracks")) == before


def _only_blank(ds: Dataset) -> str:
    return add_recorded_variant(
        ds,
        "trex",
        _MULTI,
        _SOLO,
        std_format="mosaic_v1",
        carries_tracklets=False,
    )


def test_an_entry_of_blank_rows_alone_is_read_only_by_naming_its_variant(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    blank = _only_blank(ds)

    _, unpinned = build_manifest(ds, Inputs(("tracks",)))
    with pytest.warns(UnknownCameraWarning, match=_REMEDY) as warned:
        universe = entry_universe(ds)
    with pytest.warns(UnknownCameraWarning, match=_REMEDY):
        yielded = [(group, sequence) for group, sequence, _ in yield_sequences(ds)]
    _, named = build_manifest(ds, Inputs(("tracks",)), tracks_run_id=blank)

    assert unpinned.entries == universe == {_SOLO}
    assert unpinned.unknown_camera == {_MULTI: (blank,)}
    assert unpinned.entries_left_out == {_MULTI: (0,)}
    assert yielded == [_SOLO]
    assert named.entries == {_MULTI, _SOLO}
    assert named.unknown_camera == {} and named.entries_left_out == {}
    message = str(warned[0].message)
    assert blank in message and "g__multi" in message and "g__solo" not in message


@pytest.mark.parametrize(
    "scope", [None, Scope(entries=[_MULTI, _SOLO])], ids=["unscoped", "scoped"]
)
def test_a_run_reports_each_entry_that_it_leaves_out_with_the_reason(
    tmp_path: Path, scope: Scope | None
) -> None:
    ds = _dataset(tmp_path)
    blank = _only_blank(ds)

    with pytest.warns(UnknownCameraWarning, match=_REMEDY):
        _ = run_feature(ds, SpeedAngvel(), scope=scope)

    (event,) = latest_events(ds, "entries_unmatched")
    assert event["count"] == 1
    assert event["entries"] == [{"key": "g__multi", "inputs": [0]}]
    assert re.search(_REMEDY, str(event["message"]))
    assert blank in str(event["message"])


def test_a_run_over_a_scope_without_the_entry_reports_no_loss(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    _ = _only_blank(ds)

    _ = run_feature(ds, SpeedAngvel(), scope=Scope(entries=[_SOLO]))

    assert latest_events(ds, "entries_unmatched") == []


def test_the_command_line_counts_an_entry_left_out(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    _ = _only_blank(ds)

    with pytest.warns(UnknownCameraWarning, match=_REMEDY):
        payload = invoke_json(
            [
                "run",
                "--feature",
                "speed-angvel",
                "-m",
                str(ds.manifest_path),
                "--entries",
                "g:multi",
                "--json",
            ]
        )

    assert payload["entries_unmatched"] == 1
    assert payload["entries_written"] == 0


def _cautions(ds: Dataset, scope: Scope | None = None) -> list[str]:
    plan = plan_pipeline(ds, speed_recipe(), scope=scope)
    return [caution.message for caution in plan_wire(plan).cautions]


@pytest.mark.parametrize(
    "scope", [None, Scope(entries=[_MULTI, _SOLO])], ids=["whole", "named"]
)
def test_a_plan_says_once_which_entries_it_leaves_out(
    tmp_path: Path, scope: Scope | None
) -> None:
    ds = _dataset(tmp_path)
    blank = add_recorded_variant(
        ds, "trex", _MULTI, _SOLO, std_format="mosaic_v1", carries_tracklets=True
    )

    cautions = _cautions(ds, scope)

    (left_out,) = [text for text in cautions if re.search(_REMEDY, text)]
    assert blank in left_out and "g__multi" in left_out
    assert not any("covers all" in text for text in cautions)
    counted = "the plan covers 1 entry of the dataset"
    assert (counted in cautions) == (scope is None)


def test_a_plan_of_blank_entries_alone_does_not_say_there_are_no_tracks(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    _ = add_recorded_variant(ds, "trex", _MULTI, std_format="mosaic_v1")

    cautions = _cautions(ds)

    assert any(re.search(_REMEDY, text) for text in cautions)
    assert not any("holds no converted tracks" in text for text in cautions)


def test_a_plan_that_leaves_nothing_out_covers_all_entries(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    _ = add_recorded_variant(
        ds, "trex", _MULTI, _SOLO, std_format="mosaic_v1", carries_tracklets=True
    )
    _ = add_recorded_variant(
        ds,
        "trex",
        _MULTI,
        camera="left",
        std_format="mosaic_v1",
        carries_tracklets=True,
    )

    cautions = _cautions(ds)

    assert any("covers all 2 entries" in text for text in cautions)
    assert not any("per-camera" in text for text in cautions)


def test_pixel_inputs_read_the_row_of_a_known_camera(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    _ = add_recorded_variant(
        ds, "trex", _MULTI, _SOLO, std_format="trex_v1", carries_tracklets=True
    )
    _ = add_recorded_variant(
        ds,
        "trex",
        _MULTI,
        camera="left",
        std_format="mosaic_v1",
        carries_tracklets=True,
    )
    result = run_feature(ds, SpeedAngvel(), scope=Scope(entries=[_MULTI]))
    scope = ResolvedScope(
        entries={_MULTI}, feature_inputs=((result.feature, str(result.run_id)),)
    )

    require_pixel_inputs(ds, *_MULTI, "egocentric-crop", scope)


def test_the_rows_of_an_entry_prefer_the_known_camera(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    blank, left = _blank_and_left(ds)

    assert _resolved(variant_entry_rows(ds, None, _MULTI)) == [left]
    assert _resolved(variant_entry_rows(ds, None, _SOLO), _SOLO) == [blank]


def test_named_variants_keep_a_labeled_row_beside_an_unlabeled_one(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    blank = _only_blank(ds)
    add_tracks_table(ds, "", track_table(*_MULTI, n_rows=20), std_format="mosaic_v1")

    rows = read_variant_rows(ds, variants=(blank,))

    assert _resolved(rows) == [blank]


def test_a_report_leaves_the_same_rows_out_without_a_warning(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    _ = _only_blank(ds)

    assert reportable_universe(ds) == {_SOLO}
    for settings in ({"threshold": 2}, {"threshold": 3}):
        _ = add_recorded_variant(ds, "trex", _SOLO, settings=dict(settings))
    assert reportable_universe(ds) == {_SOLO}


def _load_tracks(ds: Dataset) -> None:
    _ = ds.load_tracks(*_MULTI)


def _require_pixel_positions(ds: Dataset) -> None:
    require_pixel_positions(ds, *_MULTI, "overlay")


@pytest.mark.parametrize("read", [_load_tracks, _require_pixel_positions])
def test_a_read_of_the_entry_alone_refuses_with_the_reason(
    tmp_path: Path, read: Callable[[Dataset], None]
) -> None:
    ds = _dataset(tmp_path)
    blank = _only_blank(ds)

    with pytest.raises(FileNotFoundError, match=_REMEDY) as raised:
        read(ds)

    assert blank in str(raised.value)


def test_the_entry_alone_is_read_by_naming_the_variant(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    blank = _only_blank(ds)

    table = ds.load_tracks(*_MULTI, run_id=blank)

    assert len(table) == len(track_table(*_MULTI))
    require_pixel_positions(ds, *_MULTI, "overlay", tracks_run_id=blank)


def test_the_extents_covariates_and_tracklets_leave_a_blank_entry_out(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    _ = _only_blank(ds)

    extents = read_frame_extents(ds)
    covariates = tracks_covariates(
        ds, [_MULTI, _SOLO], tracks_run_id=None, variants=None
    )
    lacking = rows_without_tracklets(ds, None, None)

    assert set(extents) == {_SOLO}
    assert covariates[_MULTI] == NO_COVARIATES
    assert covariates[_SOLO] != NO_COVARIATES
    assert [entry for entry, _ in lacking] == [_SOLO]


def test_a_read_over_named_variants_prefers_the_row_of_a_known_camera(
    tmp_path: Path,
) -> None:
    """A run reads the blank variant on one entry and the ``left`` one on the other."""
    ds = _dataset(tmp_path)
    blank, left = _blank_and_left(ds)
    both = (blank, left)
    # Other values than the ``left`` table, so the two compositions differ.
    add_tracks_table(
        ds,
        blank,
        track_table(*_MULTI, n_rows=20),
        std_format="mosaic_v1",
        carries_tracklets=False,
    )

    rows = read_variant_rows(ds, variants=both)
    covariates = tracks_covariates(ds, [_MULTI], tracks_run_id=None, variants=both)

    assert _resolved(rows) == [left]
    assert covariates[_MULTI] != NO_COVARIATES
    assert tracklets_by_entry(ds, both, [_MULTI]) == {_MULTI: True}
    assert (
        tracks_compositions(ds, both)[_MULTI]
        == tracks_compositions(ds, (left,))[_MULTI]
    )


def test_a_read_over_named_variants_keeps_the_only_row_of_an_entry(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    blank = _only_blank(ds)

    rows = read_variant_rows(ds, variants=(blank,))

    assert _resolved(rows) == [blank]
    assert tracklets_by_entry(ds, (blank,), [_MULTI]) == {_MULTI: False}
    assert _MULTI in tracks_compositions(ds, (blank,))


def test_a_value_read_takes_the_variant_of_a_known_camera(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    _ = _blank_and_left(ds)

    column = [TracksColumn(column="X")]
    loaded = load_values(ds, column)
    planned = list(plan_values(ds, column).iter_values())

    assert len(loaded) == 2 * len(track_table(*_MULTI))
    assert [len(table) for table in planned] == [len(track_table(*_MULTI))] * 2


def test_a_blank_row_of_a_conversion_stays_a_candidate(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    add_tracks_table(ds, _CONVERSION, track_table(*_MULTI))

    assert _resolved(unpinned_candidates(ds, tracks_rows(ds))) == [_CONVERSION]


def test_a_blank_cell_whose_record_names_the_camera_stays_a_candidate(
    tmp_path: Path,
) -> None:
    """A release without the column leaves the cell out when it writes the index."""
    ds = _dataset(tmp_path)
    run_id = add_recorded_variant(ds, "trex", _MULTI, camera="left", row_camera="")

    assert _resolved(unpinned_candidates(ds, tracks_rows(ds))) == [run_id]


def test_a_blank_row_of_a_linked_dataset_stays_a_candidate(tmp_path: Path) -> None:
    source = _dataset(tmp_path / "source")
    copy = copy_of(source, tmp_path / "copy", provides=("tracks",))
    write_media_index(copy, camera_clips((*_MULTI, ("left", "right"))))
    blank = add_recorded_variant(source, "trex", _MULTI)

    assert _resolved(unpinned_candidates(copy, tracks_rows(copy))) == [blank]


def test_an_unpinned_read_refuses_no_family_for_a_row_left_out(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    blank = add_recorded_variant(ds, "trex", _MULTI, std_format="trex_v1")
    left = add_recorded_variant(
        ds, "trex", _MULTI, camera="left", std_format="mosaic_v1"
    )

    refuse_mixed_track_schemas(ds)
    _, resolved = build_manifest(ds, Inputs(("tracks",)))

    assert resolved.tracks_variants == (left,)
    refuse_mixed_track_schemas(ds, tracks_run_id=blank)


def test_the_plan_reads_the_variant_of_a_known_camera(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    _ = add_recorded_variant(
        ds, "trex", _MULTI, _SOLO, std_format="mosaic_v1", carries_tracklets=True
    )
    _ = add_recorded_variant(
        ds,
        "trex",
        _MULTI,
        camera="left",
        std_format="mosaic_v1",
        carries_tracklets=True,
    )

    plan = plan_pipeline(ds, speed_recipe(), refuse=True)

    assert plan.problems == ()
    assert plan.step("speed").run_id is not None


def _count_media_reads(monkeypatch: pytest.MonkeyPatch) -> list[None]:
    reads: list[None] = []
    read = Dataset.read_media_index

    def counted(ds: Dataset, index_filename: str = "index.csv") -> list[dict[str, str]]:
        reads.append(None)
        return read(ds, index_filename)

    monkeypatch.setattr(Dataset, "read_media_index", counted)
    return reads


def test_reads_of_one_entry_at_a_time_read_the_media_index_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    blank, left = _blank_and_left(ds)
    reads = _count_media_reads(monkeypatch)

    for _ in range(3):
        for entry in (_MULTI, _SOLO):
            _ = entry_tracks_row(ds, *entry, None)

    assert len(reads) == 1
    write_media_index(ds, camera_clips((*_MULTI, ("left",))))
    rows = unpinned_candidates(ds, tracks_rows(ds))
    assert sorted(_resolved(rows)) == sorted([blank, left])
    assert len(reads) == 2


def test_tracks_of_no_tracker_leave_the_media_index_unread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    add_tracks_table(ds, _CONVERSION, track_table(*_MULTI))
    reads = _count_media_reads(monkeypatch)

    _ = build_manifest(ds, Inputs(("tracks",)))

    assert reads == []


def _blank_multi_and_known_solo(ds: Dataset) -> str:
    """The multi-camera entry's only tracks name no camera, the other's are read."""
    blank = add_recorded_variant(
        ds, "trex", _MULTI, std_format="mosaic_v1", carries_tracklets=True
    )
    _ = add_recorded_variant(
        ds,
        "trex",
        _SOLO,
        camera="left",
        std_format="mosaic_v1",
        carries_tracklets=True,
    )
    return blank


def _left_out(variant: str) -> list[dict[str, object]]:
    group, sequence = _MULTI
    return [{"group": group, "sequence": sequence, "tracks_variants": [variant]}]


def _recipe_file(ds: Dataset) -> str:
    path = Path(ds.base_dir) / "recipe.json"
    _ = path.write_text(speed_recipe().model_dump_json())
    return str(path)


_ENTRY_ARGUMENTS = ("--entry", "g:multi", "--entry", "g:solo")


@pytest.mark.parametrize("verb", ["run", "submit"])
@pytest.mark.parametrize("asked", [(), _ENTRY_ARGUMENTS], ids=["all", "asked"])
def test_running_or_submitting_a_recipe_reports_each_entry_left_out(
    tmp_path: Path, verb: str, asked: tuple[str, ...]
) -> None:
    ds = _dataset(tmp_path)
    blank = _blank_multi_and_known_solo(ds)
    arguments = [
        "pipeline",
        verb,
        "-r",
        _recipe_file(ds),
        "-m",
        str(ds.manifest_path),
        *asked,
        "--json",
    ]

    result = invoke_ok(arguments)

    assert json.loads(result.stdout)["unknown_camera"] == _left_out(blank)
    assert result.stderr.count("before per-camera tracking") == 1


@pytest.mark.parametrize("verb", ["run", "submit"])
def test_a_recipe_that_leaves_no_entry_out_reports_an_empty_list(
    tmp_path: Path, verb: str
) -> None:
    ds = _dataset(tmp_path)
    _ = add_recorded_variant(
        ds,
        "trex",
        _SOLO,
        camera="left",
        std_format="mosaic_v1",
        carries_tracklets=True,
    )

    result = invoke_ok(
        [
            "pipeline",
            verb,
            "-r",
            _recipe_file(ds),
            "-m",
            str(ds.manifest_path),
            "--json",
        ]
    )

    assert json.loads(result.stdout)["unknown_camera"] == []
    assert "before per-camera tracking" not in result.stderr


def test_driving_a_submitted_request_reports_each_entry_left_out(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    blank = _blank_multi_and_known_solo(ds)
    manifest = str(ds.manifest_path)
    submitted = invoke_json(
        ["pipeline", "submit", "-r", _recipe_file(ds), "-m", manifest, "--json"]
    )

    result = invoke_ok(
        [
            "pipeline",
            "run",
            "--request",
            str(submitted["request_id"]),
            "-m",
            manifest,
            "--json",
        ]
    )

    assert json.loads(result.stdout)["unknown_camera"] == _left_out(blank)
    assert result.stderr.count("before per-camera tracking") == 1


def _resample(ds: Dataset, *entries: Entry) -> str:
    scope = Scope(entries=list(entries)) if entries else None
    return run_op(ds, "resample-tracks", {"target_fps": 10.0}, scope=scope)


def _unmatched(ds: Dataset) -> list[dict[str, object]]:
    return latest_events(ds, "entries_unmatched")


@pytest.mark.parametrize("asked", [(), (_MULTI, _SOLO)], ids=["all", "asked"])
def test_a_resampling_run_reports_each_entry_it_leaves_out(
    tmp_path: Path, asked: tuple[Entry, ...]
) -> None:
    ds = _dataset(tmp_path)
    _ = _blank_multi_and_known_solo(ds)

    with pytest.warns(UnknownCameraWarning, match=_REMEDY) as warned:
        _ = _resample(ds, *asked)

    assert len(warned) == 1
    (event,) = _unmatched(ds)
    assert event["count"] == 1
    assert "g__multi" in str(event["entries"])
    assert re.search(_REMEDY, str(event["message"]))


@pytest.mark.filterwarnings("ignore:The tracks of")
def test_an_op_command_counts_the_entries_it_leaves_out(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    _ = _blank_multi_and_known_solo(ds)

    payload = invoke_json(
        [
            "run",
            "--kind",
            "resample-tracks",
            "-m",
            str(ds.manifest_path),
            "--params",
            '{"target_fps": 10.0}',
            "--json",
        ]
    )

    assert payload["entries_unmatched"] == 1


def test_an_arena_assignment_reports_each_entry_it_leaves_out(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    _ = _blank_multi_and_known_solo(ds)

    # The other entry declares no arena layout, so the run fails on it.
    with (
        pytest.warns(UnknownCameraWarning, match=_REMEDY),
        pytest.raises(RuntimeError, match="g__solo"),
    ):
        _ = run_op(ds, "assign-arenas", {})

    (event,) = _unmatched(ds)
    assert event["count"] == 1


@pytest.mark.parametrize(
    ("kind", "params"),
    [("resample-tracks", {"target_fps": 10.0}), ("assign-arenas", {})],
)
def test_a_chaining_run_over_left_out_entries_alone_gives_their_reason(
    tmp_path: Path, kind: str, params: dict[str, object]
) -> None:
    ds = _dataset(tmp_path)
    _ = _blank_multi_and_known_solo(ds)

    with pytest.raises(IdentityDeferred, match=_REMEDY):
        _ = run_op(ds, kind, params, scope=Scope(entries=[_MULTI]))


def _resample_recipe(*before: dict[str, object], **params: object) -> Recipe:
    step = {
        "type": "op",
        "id": "resampled",
        "kind": "resample-tracks",
        "params": {"target_fps": 10.0, **params},
    }
    return Recipe.model_validate({"steps": [*before, step]})


_TRACKING_STEP: dict[str, object] = {
    "type": "op",
    "id": "tracked",
    "kind": "trex",
    "params": {"camera": "left", "detect_type": "background_subtraction"},
}


@pytest.mark.parametrize("before", [(), (_TRACKING_STEP,)], ids=["alone", "tracked"])
def test_a_planned_chaining_step_over_left_out_entries_stays_deferred(
    tmp_path: Path, before: tuple[dict[str, object], ...]
) -> None:
    register_ops()
    ds = _dataset(tmp_path)
    _ = add_recorded_variant(
        ds, "trex", _MULTI, std_format="mosaic_v1", carries_tracklets=True
    )

    plan = plan_pipeline(ds, _resample_recipe(*before), scope=Scope(entries=[_MULTI]))

    assert plan.problems == ()
    reason = plan.step("resampled").reason
    assert isinstance(reason, IdentityUnresolved)
    assert re.search(_REMEDY, reason.because)


def test_a_plan_whose_steps_name_their_tracks_has_no_caution_for_a_covered_entry(
    tmp_path: Path,
) -> None:
    register_ops()
    ds = _dataset(tmp_path)
    _ = add_recorded_variant(
        ds, "trex", _MULTI, std_format="mosaic_v1", carries_tracklets=True
    )
    recipe = Recipe.model_validate(
        {
            "steps": [
                _TRACKING_STEP,
                {
                    "type": "feature",
                    "id": "speed",
                    "feature": "speed-angvel",
                    "inputs": ["tracks"],
                    "tracks": {"step": "tracked"},
                },
            ]
        }
    )

    plan = plan_pipeline(ds, recipe, scope=Scope(entries=[_MULTI]))

    assert _MULTI in plan.scope
    assert plan.unknown_camera == {}
    assert not [c for c in plan_wire(plan).cautions if "per-camera" in c.message]


def test_a_plan_cautions_about_an_entry_that_its_scope_lacks(tmp_path: Path) -> None:
    register_ops()
    ds = _dataset(tmp_path)
    blank = add_recorded_variant(
        ds, "trex", _MULTI, std_format="mosaic_v1", carries_tracklets=True
    )
    named = add_recorded_variant(
        ds,
        "trex",
        _SOLO,
        camera="left",
        std_format="mosaic_v1",
        carries_tracklets=True,
    )

    plan = plan_pipeline(ds, _resample_recipe(source_tracks_run_id=named))

    assert _MULTI not in plan.scope
    assert plan.unknown_camera == {_MULTI: (blank,)}
    assert [c for c in plan_wire(plan).cautions if "per-camera" in c.message]


def test_a_plan_of_an_unpinned_op_cautions_about_a_covered_entry(
    tmp_path: Path,
) -> None:
    register_ops()
    ds = _dataset(tmp_path)
    blank = _blank_multi_and_known_solo(ds)

    plan = plan_pipeline(ds, _resample_recipe(), scope=Scope(entries=[_MULTI, _SOLO]))

    assert plan.unknown_camera == {_MULTI: (blank,)}


def _tracked_multi(ds: Dataset, *, with_solo: bool) -> None:
    """Tracks of unknown camera on the multi-camera entry, and on the other."""
    others = (_SOLO,) if with_solo else ()
    _ = add_recorded_variant(
        ds, "trex", _MULTI, *others, std_format="mosaic_v1", carries_tracklets=True
    )


@pytest.mark.filterwarnings("ignore:The tracks of")
@pytest.mark.parametrize("with_solo", [True, False])
@pytest.mark.parametrize(
    "scope", [None, Scope(entries=[_MULTI])], ids=["unset", "left-out"]
)
def test_a_batch_that_leaves_an_entry_out_drops_no_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    with_solo: bool,
    scope: Scope | None,
) -> None:
    forget_pending()
    ds = _dataset(tmp_path)
    _tracked_multi(ds, with_solo=with_solo)
    in_a_batch(monkeypatch, _BATCH)

    _ = run_feature(ds, SpeedAngvel(), scope=scope, execution_id=_BATCH)

    state = batch_commit_state(ds.base_dir, _BATCH)
    assert (state.status, state.entries_dropped) == ("committed", ())
    assert ended_entries_of(ds.base_dir, _BATCH) is not None


@pytest.mark.filterwarnings("ignore:The tracks of")
@pytest.mark.parametrize("expected", [(_SOLO,), (_SOLO, _MULTI)])
def test_a_split_batch_that_expects_an_entry_left_out_finishes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    expected: tuple[Entry, ...],
) -> None:
    forget_pending()
    ds = _dataset(tmp_path)
    _tracked_multi(ds, with_solo=True)
    batch = f"{_BATCH}.s"
    expect_entries(ds, list(expected), batch=batch)
    in_a_batch(monkeypatch, batch)

    _ = run_feature(ds, SpeedAngvel(), execution_id=_BATCH)

    outcome = commit(ds, [_BATCH], batch=batch).outcome
    assert (outcome.status, outcome.entries_dropped) == ("finished", ())


def _submitted_request(ds: Dataset) -> tuple[str, str]:
    """A submission of the speed recipe, and the manifest it was made on."""
    manifest = str(ds.manifest_path)
    submitted = invoke_json(
        ["pipeline", "submit", "-r", _recipe_file(ds), "-m", manifest, "--json"]
    )
    return str(submitted["request_id"]), manifest


@pytest.mark.parametrize("verb", ["input-size", "settle"])
def test_sizing_a_step_says_once_which_entries_are_left_out(
    tmp_path: Path, verb: str
) -> None:
    ds = _dataset(tmp_path)
    _ = _blank_multi_and_known_solo(ds)
    request_id, manifest = _submitted_request(ds)
    if verb == "settle":
        _ = invoke_ok(["pipeline", "run", "--request", request_id, "-m", manifest])

    result = invoke_ok(
        [
            "pipeline",
            verb,
            "--request",
            request_id,
            "--step",
            "speed",
            "-m",
            manifest,
            "--json",
        ]
    )

    assert result.stderr.count("before per-camera tracking") == 1


def _scaled_speed_recipe() -> Recipe:
    speed = speed_recipe().model_dump(mode="json")
    scaler = {
        "type": "feature",
        "id": "scaled",
        "feature": "extract-templates",
        "params": {"n_templates": 3},
        "inputs": [{"step": "speed"}],
    }
    return Recipe.model_validate({**speed, "steps": [*speed["steps"], scaler]})


@pytest.mark.parametrize("narrowed", [False, True], ids=["all", "narrowed"])
def test_a_verification_names_the_entries_it_did_not_compare(
    tmp_path: Path, narrowed: bool
) -> None:
    ds = _dataset(tmp_path)
    _ = _blank_multi_and_known_solo(ds)
    path = Path(ds.base_dir) / "scaled.json"
    _ = path.write_text(_scaled_speed_recipe().model_dump_json())
    # A step narrowed away from the entry has nothing to say of it.
    scope = ["--step-scope", 'scaled={"entries": [["g", "solo"]]}'] if narrowed else []
    arguments = ["-r", str(path), "-m", str(ds.manifest_path), *scope, "--json"]
    _ = invoke_ok(["pipeline", "run", *arguments])

    result = invoke_ok(["pipeline", "verify", *arguments])

    assert result.stderr.count("before per-camera tracking") == 1
    steps = {step["step"]: step for step in json.loads(result.stdout)["steps"]}
    assert steps["scaled"]["status"] == "ok"
    assert ("not compared: g__multi" in steps["scaled"]["reason"]) is not narrowed
    assert "g__multi" not in steps["speed"]["reason"]


@pytest.mark.parametrize("left_out", [True, False])
def test_a_description_lists_the_entries_of_unknown_camera(
    tmp_path: Path, left_out: bool
) -> None:
    ds = _dataset(tmp_path)
    if left_out:
        blank = _blank_multi_and_known_solo(ds)
    else:
        blank = ""
        _ = add_recorded_variant(ds, "trex", _SOLO, camera="left")

    result = invoke_ok(["describe", "-m", str(ds.manifest_path), "--json"])

    listed = [
        (found["group"], found["sequence"], found["variants"])
        for found in json.loads(result.stdout)["cameras_unknown"]
    ]
    assert listed == ([(*_MULTI, [blank])] if left_out else [])
    printed = invoke_ok(["describe", "-m", str(ds.manifest_path)])
    assert ("tracks of unknown camera" in printed.stderr) is left_out


def _stale_bind_beside_a_left_out_entry(ds: Dataset) -> Request:
    """A request whose bound run of ``speed`` is removed after its submission."""
    _ = _blank_multi_and_known_solo(ds)
    older = run_speed(ds, 3)
    steps = [
        {
            "type": "feature",
            "id": name,
            "feature": "speed-angvel",
            "inputs": ["tracks"],
            "params": {"step_size": size},
        }
        for name, size in (("speed", 3), ("other", 5))
    ]
    storage = "speed-angvel__from__tracks"
    request = submit_request(
        ds,
        Recipe.model_validate({"steps": steps}),
        bind={"speed": BoundRef(feature=storage, run_id=older)},
    ).request
    root = ds.get_root("features") / storage
    shutil.rmtree(root / older)
    index = root / "index.csv"
    kept = [line for line in index.read_text().splitlines() if older not in line]
    _ = index.write_text("\n".join(kept) + "\n")
    return request


def _step_status(ds: Dataset, request: Request, step_id: str) -> str:
    record = read_run(run_log_dir_for(ds), request.execution_of(step_id))
    return "" if record is None else record["status"]


@pytest.mark.filterwarnings("ignore:The tracks of")
@pytest.mark.parametrize("flags", [(), ("--detach",)], ids=["attached", "detached"])
def test_reporting_left_out_entries_never_stops_the_driver(
    tmp_path: Path, flags: tuple[str, ...]
) -> None:
    ds = _dataset(tmp_path)
    request = _stale_bind_beside_a_left_out_entry(ds)
    arguments = [
        "pipeline",
        "run",
        "--request",
        request.request_id,
        "-m",
        str(ds.manifest_path),
        *flags,
        "--json",
    ]

    result = CliRunner().invoke(app, arguments)

    assert result.exit_code == (0 if flags else 1), result.stderr
    assert result.stderr.count("before per-camera tracking") == 1
    wait_for(lambda: request_rollup(ds.base_dir, request).is_terminal, 120.0)
    assert _step_status(ds, request, "other") == "finished"
    assert _step_status(ds, request, "speed") == "failed"


def test_a_request_that_has_ended_is_not_planned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    _ = _blank_multi_and_known_solo(ds)
    request_id, manifest = _submitted_request(ds)
    drive = ["pipeline", "run", "--request", request_id, "-m", manifest, "--json"]
    _ = invoke_ok(drive)
    planned: list[int] = []

    def count(*_args: object, **_options: object) -> None:
        planned.append(1)

    monkeypatch.setattr(
        request_module,
        "plan_pipeline",
        observed(request_module.plan_pipeline, count),
    )

    result = invoke_json(drive)

    assert planned == []
    assert result["unknown_camera"] == []


def test_a_request_that_cannot_be_planned_reports_no_entry(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    _ = _blank_multi_and_known_solo(ds)
    request = submit_request(ds, speed_recipe()).request
    assert request_module.request_unknown_camera(ds, request)
    # The driver refuses the request for this, so the report leaves it to it.
    recipe_path(ds.base_dir, request.recipe_digest).unlink()

    assert request_module.request_unknown_camera(ds, request) == {}


def test_an_unreadable_media_index_ends_a_driven_request_with_json(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    _ = _blank_multi_and_known_solo(ds)
    request_id, manifest = _submitted_request(ds)
    _ = (ds.get_root("media_raw") / "index.csv").write_bytes(
        b"group,sequence,camera\n\xff\xfe,1,2\n"
    )

    result = CliRunner().invoke(
        app, ["pipeline", "run", "--request", request_id, "-m", manifest, "--json"]
    )

    assert result.stdout.strip(), repr(result.exception)
    _ = json.loads(result.stdout)
    request = load_request(ds.base_dir, request_id)
    assert request_rollup(ds.base_dir, request).status == "failed"


@pytest.mark.parametrize("failure", [OSError, ValueError])
@pytest.mark.parametrize("verb", ["input-size", "settle"])
def test_a_report_that_fails_keeps_the_payload_of_its_verb(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    verb: str,
    failure: type[Exception],
) -> None:
    ds = _dataset(tmp_path)
    _ = _blank_multi_and_known_solo(ds)
    request_id, manifest = _submitted_request(ds)
    if verb == "settle":
        _ = invoke_ok(["pipeline", "run", "--request", request_id, "-m", manifest])

    def fail(*_args: object, **_options: object) -> None:
        raise failure("the report cannot be made")

    # The report alone plans through this name.
    monkeypatch.setattr(
        request_module,
        "plan_pipeline",
        observed(request_module.plan_pipeline, fail),
    )
    arguments = ["pipeline", verb, "--request", request_id, "--step", "speed"]

    result = invoke_json([*arguments, "-m", manifest, "--json"])

    assert result


# --- tables made from other tables ------------------------------------------------

_DERIVED = ("resample-tracks", "assign-arenas", "assign-identities")
_GONE = "trex.0.1-0000000000"


def _derive(
    ds: Dataset,
    kind: str,
    source: str,
    *,
    entry: Entry = _MULTI,
    camera: str = "",
    digest: str = "1111111111",
) -> str:
    """The table that a run of *kind* records over the table of *source*."""
    run_id = f"{kind}.0.1-{digest}"
    made_from = tracks_variant_root(ds.get_root("tracks"), source)
    add_tracks_table(
        ds,
        run_id,
        track_table(*entry),
        source=made_from / f"{make_entry_key(*entry)}.parquet",
        consumed_source_roots=("tracks",),
        camera=camera,
        std_format="mosaic_v1",
        carries_tracklets=True,
    )
    return run_id


def _blank_on(ds: Dataset, entry: Entry, producer: str = "trex") -> str:
    return add_recorded_variant(
        ds, producer, entry, std_format="mosaic_v1", carries_tracklets=True
    )


@pytest.mark.parametrize("kind", _DERIVED)
def test_a_table_made_from_one_of_unknown_camera_is_left_out_with_it(
    tmp_path: Path, kind: str
) -> None:
    ds = _dataset(tmp_path)
    blank = _blank_on(ds, _MULTI)
    derived = _derive(ds, kind, blank)
    twice = _derive(ds, "resample-tracks", derived, digest="2222222222")

    kept, unread = unpinned_read(ds, tracks_rows(ds))

    assert kept.empty
    assert unread == {_MULTI: tuple(sorted((blank, derived, twice)))}
    message = unknown_camera_message(unread)
    assert "mosaic reconcile -m <manifest> --apply" in message
    assert f"run {kind}" in message and "source_tracks_run_id" in message


@pytest.mark.parametrize("kind", _DERIVED)
def test_a_table_made_from_tracks_that_are_gone_is_left_out(
    tmp_path: Path, kind: str
) -> None:
    ds = _dataset(tmp_path)
    derived = _derive(ds, kind, _GONE)

    kept, unread = unpinned_read(ds, tracks_rows(ds))

    assert kept.empty
    assert unread == {_MULTI: (derived,)}
    message = unknown_camera_message(unread)
    _assert_made_from_unknown(message, kind)


@pytest.mark.parametrize("origin", ["camera", "conversion", "gone", "one-camera"])
def test_a_table_made_from_tracks_of_no_unknown_camera_is_read(
    tmp_path: Path, origin: str
) -> None:
    ds = _dataset(tmp_path)
    entry = _SOLO if origin == "one-camera" else _MULTI
    if origin == "camera":
        source = add_recorded_variant(
            ds,
            "trex",
            entry,
            camera="left",
            row_camera="",
            std_format="mosaic_v1",
            carries_tracklets=True,
        )
    elif origin == "conversion":
        source = "convert-trex_npz.0.1-3333333333"
        add_tracks_table(ds, source, track_table(*entry), std_format="mosaic_v1")
    elif origin == "gone":
        source = "convert-trex_npz.0.1-4444444444"
    else:
        source = _blank_on(ds, entry)
    derived = _derive(ds, "resample-tracks", source, entry=entry)
    rows = tracks_rows(ds)

    kept, unread = unpinned_read(ds, rows)

    assert unread == {}
    assert derived in set(kept["run_id"])


def _refused(rows: pd.DataFrame, entry: Entry = _MULTI) -> tuple[str, ...]:
    """The variants that a choice among the rows of *entry* refuses to make."""
    group, sequence = entry
    held = rows[(rows["group"] == group) & (rows["sequence"] == sequence)]
    with pytest.raises(AmbiguousTracksVariant) as refusal:
        _ = select_variant_rows(held)
    message = str(refusal.value)
    assert "tracks_run_id=<variant>" in message
    assert all(repr(variant) in message for variant in refusal.value.variants)
    return refusal.value.variants


def test_an_unpinned_read_does_not_compute_over_a_resampled_unknown_camera(
    tmp_path: Path,
) -> None:
    """Beside a variant of a known camera, the resampled table is a second choice."""
    ds = _dataset(tmp_path)
    blank, left = _blank_and_left(ds)
    params: dict[str, object] = {"target_fps": 10.0, "source_tracks_run_id": blank}
    derived = run_op(ds, "resample-tracks", params)

    kept, unread = unpinned_read(ds, tracks_rows(ds))

    assert unread == {}
    assert _refused(kept) == tuple(sorted((derived, left)))


def test_a_derived_table_beside_a_conversion_is_not_dropped(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    blank = _blank_on(ds, _MULTI)
    derived = _derive(ds, "resample-tracks", blank)
    add_tracks_table(ds, _CONVERSION, track_table(*_MULTI), std_format="mosaic_v1")

    kept, unread = unpinned_read(ds, tracks_rows(ds))

    assert unread == {}
    assert _refused(kept) == tuple(sorted((derived, _CONVERSION)))


def test_a_derived_table_beside_a_linked_row_is_not_dropped(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    blank = _blank_on(ds, _MULTI)
    derived = _derive(ds, "resample-tracks", blank)
    rows = tracks_rows(ds)
    rows["link_id"] = ["other" if run_id == blank else "" for run_id in rows["run_id"]]

    kept, _ = unpinned_read(ds, rows)

    assert _refused(kept) == tuple(sorted((derived, blank)))


def test_a_derived_table_beside_an_unlabeled_row_alone_is_left_out(
    tmp_path: Path,
) -> None:
    """A choice would prefer the derived table's id over the unlabeled row."""
    ds = _dataset(tmp_path)
    blank = _blank_on(ds, _MULTI)
    derived = _derive(ds, "resample-tracks", blank)
    add_tracks_table(ds, "", track_table(*_MULTI), std_format="mosaic_v1")

    kept, unread = unpinned_read(ds, tracks_rows(ds))

    assert unread == {}
    assert _resolved(kept) == [""], derived


def test_a_derived_table_beside_a_blank_tracker_row_is_left_out_with_it(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    blank = _blank_on(ds, _MULTI)
    derived = _derive(ds, "resample-tracks", blank)

    kept, unread = unpinned_read(ds, tracks_rows(ds))

    assert kept.empty
    assert unread == {_MULTI: tuple(sorted((blank, derived)))}


def _record_source(ds: Dataset, variant: str, source: str) -> None:
    """Record that *variant* was resampled from *source*."""
    _ = write_tracks_variant(
        ds.get_root("tracks"),
        variant,
        "resample-tracks",
        "0.1",
        {"source_tracks_run_id": source, "target_fps": 10.0},
    )


_REMOVED = "resample-tracks.0.1-9999999999"


@pytest.mark.parametrize("indexed", [True, False], ids=["indexed", "removed"])
def test_a_removed_table_made_from_a_conversion_leaves_its_camera_known(
    tmp_path: Path, indexed: bool
) -> None:
    ds = _dataset(tmp_path)
    if indexed:
        add_tracks_table(ds, _CONVERSION, track_table(*_MULTI), std_format="mosaic_v1")
    _record_source(ds, _REMOVED, _CONVERSION)
    derived = _derive(ds, "assign-arenas", _REMOVED)
    rows = tracks_rows(ds)

    kept, unread = unpinned_read(ds, rows[rows["run_id"] == derived])

    assert unread == {}
    assert list(kept["run_id"]) == [derived]


def test_a_removed_table_made_from_tracks_of_unknown_camera_names_their_remedy(
    tmp_path: Path,
) -> None:
    """Reconcile moves no table made from another, so only the op is advised."""
    ds = _dataset(tmp_path)
    blank = _blank_on(ds, _MULTI)
    _record_source(ds, _REMOVED, blank)
    derived = _derive(ds, "assign-arenas", _REMOVED)
    rows = tracks_rows(ds)

    kept, unread = unpinned_read(ds, rows[rows["run_id"] == derived])

    assert kept.empty
    _assert_made_from_unknown(unknown_camera_message(unread), "assign-arenas")


def _assert_made_from_unknown(message: str, kind: str) -> None:
    """The one text of a table made from another, whatever became of its source."""
    assert "were made from tracks whose camera nothing names" in message
    assert f"Run {kind} again over tracks of a known camera" in message
    assert "source_tracks_run_id" in message
    assert "before per-camera tracking" not in message
    assert "mosaic reconcile" not in message


def test_the_message_of_tracked_and_derived_rows_says_of_each_what_is_true() -> None:
    derived = "resample-tracks.0.1-1111111111"

    message = unknown_camera_message(
        {_MULTI: ("trex.0.1-aaaaaaaaaa",), _SOLO: (derived,)}
    )

    assert "in 'trex.0.1-aaaaaaaaaa' were made before per-camera tracking" in message
    assert f"in '{derived}' were made from tracks whose camera nothing names" in message
    assert "mosaic reconcile -m <manifest> --apply" in message
    assert "Then run resample-tracks again over tracks of a known camera" in message


@pytest.mark.parametrize("source", ["indexed", "gone"])
def test_the_text_of_a_submission_keeps_what_is_said_of_a_derived_table(
    tmp_path: Path, source: str
) -> None:
    ds = _dataset(tmp_path)
    made_from = _blank_on(ds, _MULTI) if source == "indexed" else _GONE
    derived = _derive(ds, "resample-tracks", made_from)
    rows = tracks_rows(ds)
    _, unread = unpinned_read(ds, rows[rows["run_id"] == derived])
    submitted = SubmittedPipeline(
        request_id="request",
        recipe_digest="recipe",
        plan_fingerprint="plan",
        counts={},
        to_compute=0,
        first_steps=(),
        truncated=False,
        duplicates=(),
        driver_pid=1,
        driver_log="log",
        poll_after_seconds=1,
        unknown_camera=unknown_camera_wire(unread),
    )
    sent = SubmittedPipeline.model_validate_json(submitted.model_dump_json())

    text = summarize(sent)

    assert unknown_camera_message(unread) in text
    _assert_made_from_unknown(text, "resample-tracks")


@pytest.mark.parametrize("both_cameras", [False, True], ids=["left", "both"])
def test_the_inventory_lists_a_derived_table_of_unknown_camera(
    tmp_path: Path, both_cameras: bool
) -> None:
    ds = _dataset(tmp_path)
    blank = _blank_on(ds, _MULTI)
    derived = _derive(ds, "resample-tracks", blank)
    cameras = ("left", "right") if both_cameras else ("left",)
    for number, camera in enumerate(cameras):
        source = add_recorded_variant(
            ds,
            "trex",
            _MULTI,
            camera=camera,
            std_format="mosaic_v1",
            carries_tracklets=True,
        )
        again = _derive(
            ds,
            "resample-tracks",
            source,
            camera=camera,
            digest=f"555555555{number}",
        )
        for run_id, made_from in ((derived, blank), (again, source)):
            _ = write_tracks_variant(
                ds.get_root("tracks"),
                run_id,
                "resample-tracks",
                "0.1",
                {"source_tracks_run_id": made_from, "target_fps": 10.0},
            )

    (found,) = inventory(ds).cameras_unknown

    assert found.variants == tuple(sorted((blank, derived)))
    assert found.resolved is both_cameras


def test_a_source_row_of_unknown_camera_is_left_out_as_a_stored_one(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    _ = _blank_and_left(ds)
    rows, unread = unpinned_read(ds, tracks_rows(ds))
    variants = tracks_variants_for(ds)

    set_tracks_cell(ds, "storage", "source")
    switched, switched_unread = unpinned_read(ds, tracks_rows(ds))

    assert switched_unread == unread
    assert list(switched["run_id"]) == list(rows["run_id"])
    assert tracks_variants_for(ds) == variants
