"""An unpinned read of the tracks leaves out each row of unknown camera.

A tracker or ``infer-*`` row whose camera nothing names, on an entry that the media
index lists with several cameras, was made before per-camera tracking. A read that
names no tracks variant does not choose it, so every such reader resolves the same
variant. A read that names the variant reads it, and the row stays in the index.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.helpers import make_entry_key
from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.behavior.visualization_library.helpers import require_pixel_inputs
from mosaic.core.pipeline._utils import ResolvedScope
from mosaic.core.pipeline.graph import plan_pipeline
from mosaic.core.pipeline.graph.serialize import plan_wire
from mosaic.core.pipeline.input_size import NO_COVARIATES, tracks_covariates
from mosaic.core.pipeline.inventory import entry_universe, reportable_universe
from mosaic.core.pipeline.iteration import yield_sequences
from mosaic.core.pipeline.manifest import (
    build_manifest,
    refuse_mixed_track_schemas,
)
from mosaic.core.pipeline.run import load_values, run_feature
from mosaic.core.pipeline.track_space import require_pixel_positions
from mosaic.core.pipeline.tracks_index import (
    entry_tracks_row,
    read_frame_extents,
    read_tracks_index,
    read_variant_rows,
    rows_without_tracklets,
    tracklets_by_entry,
    tracks_compositions,
    tracks_rows,
    unpinned_candidates,
    variant_entry_rows,
)
from mosaic.core.pipeline.types import Inputs
from mosaic.core.pipeline.types.results import TracksColumn
from mosaic.core.pipeline.values import plan_values
from mosaic.core.scope import Scope
from mosaic.tracking.ops.chained_tracks import chained_source_rows
from tests.helpers import (
    add_recorded_variant,
    add_tracks_table,
    camera_clips,
    copy_of,
    invoke_json,
    latest_events,
    make_dataset,
    speed_recipe,
    track_table,
    tree_snapshot,
    write_media_index,
)

_MULTI: Entry = ("g", "multi")
_SOLO: Entry = ("g", "solo")
_CONVERSION = "convert-trex_npz.0.2-aaaaaaaaaa"
_REMEDY = (
    r"(?s)before per-camera tracking.*mosaic reconcile -m <manifest> --apply.*"
    r"track the entry again with the camera parameter set.*name the variant"
)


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
            chained_source_rows(ds, None, None, producer="resample-tracks")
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
    with pytest.warns(UserWarning, match=_REMEDY) as warned:
        universe = entry_universe(ds)
    with pytest.warns(UserWarning, match=_REMEDY):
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

    with pytest.warns(UserWarning, match=_REMEDY):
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

    with pytest.warns(UserWarning, match=_REMEDY):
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
