"""Every shared tool answered by the local backend over a fixture dataset.

The submission test starts a real detached driver, which runs each step as a
process of its own, and polls the request as a client would.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from mosaic import runlog
from mosaic.agent.mcp.local import POLL_AFTER_MIN_SECONDS, LocalBackend
from mosaic.agent.mcp.outputs import (
    PatchedRecipe,
    PlanPage,
    StepSuggestions,
    StepTypes,
)
from mosaic.agent.mcp.summaries import summarize
from mosaic.cli import app
from mosaic.agent.mcp.spec import (
    LISTING_MISSING_SAMPLE,
    MAX_PAGE_SIZE,
    MAX_RESULT_CHARS,
    MAX_STEP_TYPE_DETAIL_CHARS,
    PLAN_MISSING_SAMPLE,
    PREVIEW_MAX_COLUMNS,
    RECIPE_EXAMPLE,
    ActivityPage,
    DatasetList,
    FailureDiagnosis,
    SequencePage,
    SubmittedPipeline,
    call_tool,
)
from mosaic.core.dataset import Dataset
from mosaic.core.dataset_summary import DatasetSummary, DividedRecordingSummary
from mosaic.core.json_value import JsonValue
from mosaic.core.media.store_division import DivisionRule
from mosaic.core.pipeline.error_envelope import ErrorEnvelope
from mosaic.core.pipeline.graph import (
    POLL_AFTER_MIN_SECONDS as GRAPH_POLL_AFTER_MIN_SECONDS,
)
from mosaic.core.pipeline.graph.model import RecipeScope
from mosaic.core.pipeline.graph import (
    QUARANTINE_AFTER,
    CoverageShortfall,
    FileFailureStore,
    ParamRow,
    RequestStatusWire,
    PlanWire,
    Recipe,
    Request,
    StepTypeDetail,
    ValidationReport,
    catalog_index,
    load_recipe,
    load_request,
    recipe_path,
    request_path,
    requests_root,
    run_pipeline,
    search_catalog,
    submit_request,
)
from mosaic.core.pipeline.inventory import InventoryWire
from mosaic.core.pipeline.media_index import frame_from_rows, write_media_index_rows
from mosaic.core.pipeline.markers import process_running
from mosaic.core.pipeline.parallelism import ParallelLimits, host_cpus
from mosaic.core.pipeline.preview import ArtifactPreview
from mosaic.core.pipeline import graph as graph_package
from mosaic.core.annotations import tag_selection as tag_selection_module
from mosaic.core.pipeline import run_summary as run_summary_module
from mosaic.core.pipeline.tag_reads import ResolvedTagTable
from mosaic.core.pipeline.run_summary import RunSummaryWire
from mosaic.core.pipeline.types import Result
from mosaic.core.scope import Scope
from mosaic.core.typed_attribute import TypedAttributeType
from mosaic.runlog import JsonlRunLog, run_log_path
from tests.helpers import (
    CHAIN_RECIPE,
    DIVISION_CREATED_UTC,
    CONVERT_TRACKS_STEP,
    LABELS_VARIANT,
    RESULT_READING_FEATURES,
    SPEED_OF_CONVERTED_STEP,
    SPEED_OF_TREX_STEP,
    SPEED_RECIPE,
    TEMPLATES_OF_SPEED_STEP,
    TREX_STEP,
    MediaClip,
    RecordingStarter,
    add_tracks_table,
    add_alternating_labels,
    add_recorded_variant,
    add_tracks_variant,
    calms21_dataset,
    camera_clips,
    chain_recipe,
    convert_tracks_from_raw,
    dataset_of_cameras,
    invoke_ok,
    labeled_run,
    exited_pid,
    index_a_second_origin,
    make_dataset,
    named_recipe,
    speed_recipe,
    speed_recipe_stepping,
    store_dataset,
    tag_table,
    track_table,
    video_store_maker,
    wait_for,
    with_step_scope,
    write_division_rows,
    write_media_index,
    write_tags,
)

VARIANT = "convert-trex.0.2-1111111111"

ENTRIES = [["", "seq_a"], ["", "seq_b"]]
"""Both entries of the fixture, named explicitly."""

REQUEST_SECONDS = 360.0
"""The longest the submission test waits for its two step processes to finish."""

STORAGE = "speed-angvel__from__tracks"


@pytest.fixture
def dataset(tmp_path: Path) -> Dataset:
    """Two schema-valid track tables, and nothing computed."""
    ds = make_dataset(tmp_path / "tracked", name="tracked")
    add_tracks_variant(ds, VARIANT, "seq_a", "seq_b", std_format="mosaic_v1")
    return ds


@pytest.fixture
def backend(dataset: Dataset) -> LocalBackend:
    return LocalBackend([dataset.manifest_path], warm=False)


def _uuid(dataset: Dataset) -> str:
    uuid = dataset.manifest.uuid
    assert uuid is not None
    return uuid


def _call[T](
    backend: LocalBackend, tool: str, expected: type[T], /, **arguments: object
) -> T:
    """Call *tool* through the dispatcher and require an output of *expected*."""
    answered = call_tool(backend, tool, arguments)
    assert isinstance(answered, expected), answered
    return answered


def _listed(found: StepTypes) -> list[str]:
    """The step type names a search listed, category by category."""
    return [name for names in found.listing.values() for name in names]


def _refusal(backend: LocalBackend, tool: str, /, **arguments: object) -> ErrorEnvelope:
    return _call(backend, tool, ErrorEnvelope, **arguments)


def test_the_datasets_are_listed_by_uuid_a_page_at_a_time(
    tmp_path: Path, dataset: Dataset
) -> None:
    other = make_dataset(tmp_path / "other", name="other")
    backend = LocalBackend(
        [dataset.manifest_path, other.manifest_path, dataset.manifest_path],
        warm=False,
    )

    first = _call(backend, "list_datasets", DatasetList, limit=1)
    second = _call(
        backend, "list_datasets", DatasetList, limit=1, cursor=first.next_cursor
    )

    assert first.total == 2
    assert [item.name for item in (*first.items, *second.items)] == ["other", "tracked"]
    assert second.items[0].uuid == _uuid(dataset)
    assert (second.items[0].n_sequences, second.items[0].api_managed) == (2, False)
    assert second.next_cursor is None


def test_the_datasets_below_a_directory_are_served_once_warm(
    tmp_path: Path, dataset: Dataset
) -> None:
    backend = LocalBackend.discover(tmp_path)
    backend.wait_until_warm()

    listed = _call(backend, "list_datasets", DatasetList)

    assert [item.uuid for item in listed.items] == [_uuid(dataset)]


def test_a_cursor_no_page_returned_is_invalid(backend: LocalBackend) -> None:
    refused = _refusal(backend, "list_datasets", cursor="not json")

    assert (refused.kind, refused.reason) == ("invalid", "invalid_cursor")


def test_a_dataset_is_listed_with_the_sequences_it_is_described_with(
    backend: LocalBackend, dataset: Dataset
) -> None:
    (missing,) = (dataset.base_dir / "tracks").rglob("*seq_b*.parquet")
    missing.unlink()

    listed = _call(backend, "list_datasets", DatasetList)
    summary = _call(backend, "describe_dataset", DatasetSummary, dataset=_uuid(dataset))

    assert listed.items[0].n_sequences == summary.counts.sequences == 1


def test_a_dataset_outside_the_allowlist_is_not_found(backend: LocalBackend) -> None:
    refused = _refusal(backend, "describe_dataset", dataset="no-such-uuid")

    assert (refused.kind, refused.reason) == ("not_found", "unknown_dataset")


def test_a_dataset_is_described_from_its_manifest_and_indexes(
    backend: LocalBackend, dataset: Dataset
) -> None:
    summary = _call(backend, "describe_dataset", DatasetSummary, dataset=_uuid(dataset))

    assert (summary.name, summary.uuid) == ("tracked", _uuid(dataset))
    assert summary.counts.sequences == 2
    assert summary.counts.tracks_variants == 1


def test_the_sequences_are_listed_with_their_tracks_tables(
    backend: LocalBackend, dataset: Dataset
) -> None:
    first = _call(
        backend, "list_sequences", SequencePage, dataset=_uuid(dataset), limit=1
    )
    rest = _call(
        backend,
        "list_sequences",
        SequencePage,
        dataset=_uuid(dataset),
        cursor=first.next_cursor,
    )

    rows = [*first.items, *rest.items]
    assert [(row.group, row.sequence) for row in rows] == [("", "seq_a"), ("", "seq_b")]
    assert {row.tracks_variant for row in rows} == {VARIANT}
    assert {row.std_format for row in rows} == {"mosaic_v1"}
    assert all(row.frame_min is not None and row.n_keypoints for row in rows)
    assert (first.total, rest.next_cursor) == (2, None)


def test_a_media_only_entry_is_listed_with_null_tracks_fields(
    dataset: Dataset,
) -> None:
    """An entry the media index names and no tracks table covers is listed too."""
    write_media_index(dataset, [MediaClip(sequence="pilot")])
    served = LocalBackend([dataset.manifest_path], warm=False)

    page = _call(served, "list_sequences", SequencePage, dataset=_uuid(dataset))
    pinned = _call(
        served,
        "list_sequences",
        SequencePage,
        dataset=_uuid(dataset),
        tracks_variant=VARIANT,
    )

    pilot = next(row for row in page.items if row.sequence == "pilot")
    assert (pilot.group, pilot.recording) == ("", "pilot")
    assert (pilot.tracks_variant, pilot.producer, pilot.std_format) == (
        None,
        None,
        None,
    )
    assert (pilot.n_rows, pilot.frame_min, pilot.frame_max) == (None, None, None)
    assert (
        pilot.first_frame,
        pilot.frame_count,
        pilot.start_utc,
        pilot.follows_gap,
    ) == (None, None, None, None)
    assert page.total == 3
    assert [row.sequence for row in pinned.items] == ["seq_a", "seq_b"]


def test_the_sequences_and_the_summary_name_each_entry_s_recording(
    dataset: Dataset,
) -> None:
    write_media_index(
        dataset,
        [
            MediaClip(group="night", sequence="s1", filename="night_s1.mp4"),
            MediaClip(group="night", sequence="s2", filename="night_s2.mp4"),
        ],
    )
    for sequence in ("s1", "s2"):
        add_tracks_table(dataset, VARIANT, track_table("night", sequence))
    dataset.set_continuous_groups(["night"])
    served = LocalBackend([dataset.manifest_path], warm=False)

    page = _call(served, "list_sequences", SequencePage, dataset=_uuid(dataset))
    summary = _call(served, "describe_dataset", DatasetSummary, dataset=_uuid(dataset))

    assert [(row.sequence, row.recording) for row in page.items] == [
        ("seq_a", "seq_a"),
        ("seq_b", "seq_b"),
        ("s1", "night"),
        ("s2", "night"),
    ]
    assert (summary.counts.recordings, summary.counts.divided_recordings) == (3, 1)
    assert [(recording.name, recording.kind) for recording in summary.recordings] == [
        ("seq_a", "undivided"),
        ("seq_b", "undivided"),
        ("night", "divided"),
    ]
    assert "3 recording(s) (1 divided)" in summarize(summary)


def test_a_group_s_sequences_are_listed_with_its_media_only_entries(
    dataset: Dataset,
) -> None:
    """A divided recording's sequences are read from the listing, by its group."""
    write_media_index(
        dataset,
        [
            MediaClip(
                group="night", sequence=sequence, filename=f"night_{sequence}.mp4"
            )
            for sequence in ("s1", "s2", "s3")
        ],
    )
    for sequence in ("s1", "s2"):
        add_tracks_table(dataset, VARIANT, track_table("night", sequence))
    dataset.set_continuous_groups(["night"])
    served = LocalBackend([dataset.manifest_path], warm=False)

    first = _call(
        served,
        "list_sequences",
        SequencePage,
        dataset=_uuid(dataset),
        group="night",
        limit=2,
    )
    rest = _call(
        served,
        "list_sequences",
        SequencePage,
        dataset=_uuid(dataset),
        group="night",
        cursor=first.next_cursor,
    )

    rows = [*first.items, *rest.items]
    assert [(row.group, row.sequence, row.recording) for row in rows] == [
        ("night", "s1", "night"),
        ("night", "s2", "night"),
        ("night", "s3", "night"),
    ]
    assert [row.frame_min is not None for row in rows] == [True, True, False]
    assert (first.total, rest.next_cursor) == (3, None)


DIVIDED_UUID = "5f0c8a52-3d4e-4b7a-9c61-2e8d1f0a7b39"
"""The uuid of the dataset whose store is divided."""


@pytest.mark.media
@pytest.mark.usefixtures("requires_ffmpeg")
def test_a_division_is_listed_with_its_frames_and_start(tmp_path: Path) -> None:
    """A store of chunks of 5 frames at 4 fps, divided every 10 frames."""

    def media_dataset(base: Path) -> Dataset:
        return make_dataset(
            base, roots=("media_raw", "media", "tracks"), uuid=DIVIDED_UUID
        )

    ds = store_dataset(
        tmp_path,
        media_dataset,
        video_store_maker((5, 5, 5, 5, 2), fps=4.0, created_utc=DIVISION_CREATED_UTC),
    )
    _ = write_division_rows(ds, ds.get_root("media_raw") / "recordings" / "rec", 10)
    served = LocalBackend([ds.manifest_path], warm=False)

    page = _call(served, "list_sequences", SequencePage, dataset=_uuid(ds))

    assert [
        (row.first_frame, row.frame_count, row.start_utc, row.follows_gap)
        for row in page.items
    ] == [
        (0, 10, "2021-02-19T19:22:53.000000+00:00", False),
        (10, 10, "2021-02-19T19:22:55.500000+00:00", False),
        (20, 2, "2021-02-19T19:22:58.000000+00:00", False),
    ]


SUMMARY_RECORDINGS = 600
"""The recordings of the dataset that ``describe_dataset`` must describe whole."""


def test_a_summary_of_hundreds_of_recordings_is_returned_whole(
    tmp_path: Path,
) -> None:
    """The media index names each sequence, and no media file is written."""
    ds = make_dataset(tmp_path / "many")
    divided = [(f"night{n}", f"s{m:02d}") for n in range(2) for m in range(50)]
    undivided = [("", f"session_{n:04d}") for n in range(SUMMARY_RECORDINGS - 2)]
    write_media_index_rows(
        ds.get_root("media_raw") / "index.csv",
        frame_from_rows(
            [
                {"group": group, "sequence": sequence, "fps": 30.0}
                for group, sequence in [*divided, *undivided]
            ]
        ),
    )
    ds.set_continuous_groups(["night0", "night1"])
    served = LocalBackend([ds.manifest_path], warm=False)

    summary = _call(served, "describe_dataset", DatasetSummary, dataset=_uuid(ds))

    assert summary.counts.recordings == len(summary.recordings) == SUMMARY_RECORDINGS
    assert len(summary.model_dump_json()) <= MAX_RESULT_CHARS


BUDGET_CAMERAS = 6
BUDGET_STORES = 14
BUDGET_DIVISIONS = 170
"""A dataset of 6 cameras, 14 stores each, and 170 divisions per store."""
BUDGET_CHUNKS = 6
BUDGET_CHUNKSIZE = 12000
"""Each division is an hour at 20 fps: 6 chunks of 12000 frames."""


def _division_rows(camera: int, store: int) -> list[dict[str, object]]:
    """The media index rows of the divisions of one store, an hour apart."""
    serial = f"2303614{camera}"
    dirname = f"202102{store + 1:02d}_112253"
    start = datetime(2021, 2, store + 1, 19, 22, 53, tzinfo=UTC)
    rule = DivisionRule(
        frames=BUDGET_CHUNKS * BUDGET_CHUNKSIZE,
        chunksize=BUDGET_CHUNKSIZE,
        identity="store",
        gap_seconds=0.5,
    )
    rows: list[dict[str, object]] = []
    for division in range(BUDGET_DIVISIONS):
        division_start = start + timedelta(hours=division)
        rows.append(
            {
                "group": f"{serial}_{dirname}",
                "sequence": division_start.strftime("%Y%m%dT%H%M%SZ"),
                "abs_path": f"stores/{serial}/{dirname}",
                "camera_serial": serial,
                "fps": 20.0,
                "frame_count": rule.frames,
                "chunk_first": division * BUDGET_CHUNKS,
                "chunk_last": (division + 1) * BUDGET_CHUNKS - 1,
                "first_frame": division * rule.frames,
                "start_utc": division_start.isoformat(timespec="microseconds"),
                "start_source": "created_utc",
                "follows_gap": "false",
                "division_rule": rule.to_cell(),
            }
        )
    return rows


@pytest.mark.slow
def test_the_summary_of_a_lab_s_divided_stores_is_returned_whole(
    tmp_path: Path,
) -> None:
    """The media index names each division, and no media file is written."""
    ds = make_dataset(tmp_path / "lab")
    rows = [
        row
        for camera in range(BUDGET_CAMERAS)
        for store in range(BUDGET_STORES)
        for row in _division_rows(camera, store)
    ]
    write_media_index_rows(
        ds.get_root("media_raw") / "index.csv", frame_from_rows(rows)
    )
    ds.set_continuous_groups(sorted({str(row["group"]) for row in rows}))
    served = LocalBackend([ds.manifest_path], warm=False)

    summary = _call(served, "describe_dataset", DatasetSummary, dataset=_uuid(ds))

    assert summary.counts.recordings == BUDGET_CAMERAS * BUDGET_STORES
    assert all(
        isinstance(recording, DividedRecordingSummary)
        and recording.division is not None
        and recording.n_sequences == BUDGET_DIVISIONS
        for recording in summary.recordings
    )
    assert len(summary.model_dump_json()) <= MAX_RESULT_CHARS


def test_the_inventory_leaves_out_complete_artifacts_unless_asked(
    backend: LocalBackend, dataset: Dataset
) -> None:
    default = _call(backend, "get_inventory", InventoryWire, dataset=_uuid(dataset))
    every = _call(
        backend, "get_inventory", InventoryWire, dataset=_uuid(dataset), status_not=[]
    )
    variant = next(a for a in every.artifacts if a.kind == "tracks-variant")
    detailed = _call(
        backend, "get_inventory", InventoryWire, dataset=_uuid(dataset), ref=variant.ref
    )

    assert variant.status == "complete"
    assert variant.ref not in {artifact.ref for artifact in default.artifacts}
    assert detailed.artifacts[0].detail is not None


def test_step_types_are_searched_by_words_and_paged(backend: LocalBackend) -> None:
    found = _call(backend, "describe_step_types", StepTypes, query="speed angvel")
    ops = _call(backend, "describe_step_types", StepTypes, type="op", limit=3)
    more = _call(
        backend,
        "describe_step_types",
        StepTypes,
        type="op",
        cursor=ops.next_cursor,
        limit=MAX_PAGE_SIZE,
    )

    op_names = {entry.name for entry in catalog_index().entries if entry.type == "op"}

    assert "speed-angvel" in _listed(found)
    assert len(_listed(ops)) == 3
    assert ops.total == len(_listed(ops)) + len(_listed(more))
    assert {*_listed(ops), *_listed(more)} <= op_names


def test_step_types_are_searched_by_their_keywords(backend: LocalBackend) -> None:
    found = _call(backend, "describe_step_types", StepTypes, query="social force")
    detail = _call(
        backend, "describe_step_types", StepTypes, names=["nn-delta-response"]
    ).details[0]

    assert {"nn-delta-response", "nn-delta-bins", "neighbor-delta-response"} <= set(
        _listed(found)
    )
    assert "social force" in detail.keywords


def test_step_types_are_filtered_by_the_track_space_they_compute_in(
    backend: LocalBackend,
) -> None:
    world = _listed(
        _call(
            backend, "describe_step_types", StepTypes, track_space="world_m", limit=100
        )
    )
    image = _listed(
        _call(
            backend, "describe_step_types", StepTypes, track_space="image_px", limit=100
        )
    )
    details = _call(
        backend,
        "describe_step_types",
        StepTypes,
        names=["pose-egocentric", "pair-world", "heading"],
    ).details

    assert "heading" not in world
    assert {
        "pose-egocentric",
        "pair-world",
        "convert-tracks",
        "keypoint-kinematics",
    } <= set(world)
    assert RESULT_READING_FEATURES <= set(world)
    assert "pair-world" not in image
    assert "pose-egocentric" in image
    assert {"heading", "convert-tracks"} <= set(image)
    assert {detail.name: detail.track_spaces for detail in details} == {
        "pose-egocentric": ("body_lengths", "image_px", "plane_cm", "world_m"),
        "pair-world": ("world_m",),
        "heading": ("image_px", "plane_cm"),
    }


NO_STEP_TYPE_WORDS: str = "zzzxqv"


def test_a_search_no_step_type_matches_points_to_a_feature_definition(
    dataset: Dataset,
) -> None:
    allowed = LocalBackend(
        [dataset.manifest_path], warm=False, allow_feature_definitions=True
    )
    refused = LocalBackend([dataset.manifest_path], warm=False)

    found_allowed = _call(
        allowed, "describe_step_types", StepTypes, query=NO_STEP_TYPE_WORDS
    )
    found_refused = _call(
        refused, "describe_step_types", StepTypes, query=NO_STEP_TYPE_WORDS
    )

    assert found_allowed.total == 0
    assert found_allowed.hint is not None
    assert "define_feature" in found_allowed.hint
    assert found_refused.total == 0
    assert found_refused.hint is not None
    assert "mosaic features define" in found_refused.hint
    assert "define_feature" not in found_refused.hint


def test_a_search_some_of_whose_words_match_lists_those_step_types_without_a_hint(
    backend: LocalBackend,
) -> None:
    several = _call(
        backend,
        "describe_step_types",
        StepTypes,
        query="cluster kmeans state model hmm embedding",
        limit=100,
    )
    chase = _call(
        backend, "describe_step_types", StepTypes, query="follow chase pair", limit=100
    )

    assert {"arhmm", "global-kmeans"} <= set(_listed(several))
    assert several.unmatched_words == ()
    assert several.hint is None
    assert chase.total > 0
    assert any(name.startswith("pair-") for name in _listed(chase))
    assert chase.unmatched_words == ("follow", "chase")
    assert chase.hint is None


def test_a_search_no_word_of_matches_names_its_words_in_the_hint(
    backend: LocalBackend,
) -> None:
    found = _call(
        backend, "describe_step_types", StepTypes, query=f"{NO_STEP_TYPE_WORDS} qqqxz"
    )

    assert found.total == 0
    assert found.unmatched_words == (NO_STEP_TYPE_WORDS, "qqqxz")
    assert found.hint is not None
    assert f"'{NO_STEP_TYPE_WORDS}'" in found.hint
    assert "'qqqxz'" in found.hint


def test_a_search_every_word_of_matches_has_no_unmatched_words(
    backend: LocalBackend,
) -> None:
    searched = _call(backend, "describe_step_types", StepTypes, query="speed")
    unsearched = _call(backend, "describe_step_types", StepTypes)

    assert searched.unmatched_words == ()
    assert unsearched.unmatched_words == ()


def test_a_type_filter_keeps_the_partial_matches_when_another_type_matches_whole(
    backend: LocalBackend,
) -> None:
    unfiltered = _call(
        backend, "describe_step_types", StepTypes, query="resample tracks", limit=100
    )
    features = _call(
        backend,
        "describe_step_types",
        StepTypes,
        query="resample tracks",
        type="feature",
        limit=100,
    )

    assert set(_listed(unfiltered)) == {"resample-tracks"}
    assert features.total > 0
    assert "resample-tracks" not in _listed(features)
    assert features.hint is None


def test_a_search_a_filter_narrows_to_nothing_has_no_hint(
    backend: LocalBackend,
) -> None:
    narrowed = _call(
        backend, "describe_step_types", StepTypes, query="speed", type="tracks"
    )
    unfiltered = _call(backend, "describe_step_types", StepTypes, query="speed")

    assert unfiltered.total > 0
    assert narrowed.total == 0
    assert narrowed.hint is None


def test_a_search_with_matches_a_search_without_words_and_names_have_no_hint(
    backend: LocalBackend,
) -> None:
    searched = _call(backend, "describe_step_types", StepTypes, query="speed")
    unsearched = _call(backend, "describe_step_types", StepTypes)
    named = _call(backend, "describe_step_types", StepTypes, names=["speed-angvel"])

    assert searched.total > 0
    assert searched.hint is None
    assert unsearched.hint is None
    assert named.hint is None


def test_step_types_are_ranked_and_paged_in_rank_order(backend: LocalBackend) -> None:
    whole = _call(backend, "describe_step_types", StepTypes, query="speed", limit=100)
    paged: list[str] = []
    cursor: str | None = None
    while True:
        page = _call(
            backend,
            "describe_step_types",
            StepTypes,
            query="speed",
            limit=1,
            cursor=cursor,
        )
        paged.extend(_listed(page))
        cursor = page.next_cursor
        if cursor is None:
            break

    ranked = search_catalog(catalog_index().entries, "speed")

    assert _listed(whole)[0] == "speed-angvel"
    assert len(_listed(whole)) > 1
    assert paged == [match.entry.name for match in ranked]
    assert sorted(paged) == sorted(_listed(whole))


def test_named_step_types_are_described_as_param_tables(
    backend: LocalBackend,
) -> None:
    found = _call(
        backend, "describe_step_types", StepTypes, names=["speed-angvel", "trex"]
    )
    schema = _call(
        backend,
        "describe_step_types",
        StepTypes,
        names=["speed-angvel"],
        detail="schema",
    )
    rows = _call(
        backend, "describe_step_types", StepTypes, names=["trex"], detail="summary"
    )
    missing = _refusal(backend, "describe_step_types", names=["no-such-step"])

    assert found.detail == "fields"
    assert [detail.name for detail in found.details] == ["speed-angvel", "trex"]
    assert "step_size" in {row.path for row in found.details[0].params}
    assert found.details[0].params_schema is None
    assert found.entries == ()
    assert schema.details[0].params_schema is not None
    assert [entry.name for entry in rows.entries] == ["trex"]
    assert rows.details == ()
    assert missing.kind == "not_found"
    assert missing.detail == {"names": ["no-such-step"]}


def test_a_search_narrowed_to_a_lane_lists_the_step_types_of_that_lane(
    backend: LocalBackend,
) -> None:
    lanes = {entry.name: entry.lane for entry in catalog_index().entries}
    expected = {name for name, lane in lanes.items() if lane == "gpu-train"}

    found = _call(
        backend, "describe_step_types", StepTypes, lane="gpu-train", limit=100
    )

    assert expected
    assert found.total == len(expected) < len(lanes)
    assert set(_listed(found)) == expected


def test_names_take_no_lane(backend: LocalBackend) -> None:
    refused = _refusal(
        backend, "describe_step_types", names=["speed-angvel"], lane="gpu-train"
    )

    assert (refused.kind, refused.reason) == ("invalid", "invalid_arguments")
    assert "takes no lane" in str(refused.detail)


def test_a_step_type_detail_leaves_out_the_fields_that_hold_their_default(
    backend: LocalBackend,
) -> None:
    named = ["speed-angvel", "trex", "extract-templates"]
    found = _call(backend, "describe_step_types", StepTypes, names=named)

    for detail in found.details:
        wire = detail.model_dump(mode="json")
        for field in ("passthrough", "payload_families", "unavailable", "license_note"):
            assert (field in wire) == bool(getattr(detail, field)), (detail.name, field)
        assert detail.params
        for row, row_wire in zip(detail.params, wire["params"], strict=True):
            for field in ("required", "constructed", "constraints", "reference"):
                assert (field in row_wire) == bool(getattr(row, field)), (
                    detail.name,
                    row.path,
                    field,
                )
    speed = found.details[0].model_dump(mode="json")
    assert "passthrough" not in speed
    assert "license_note" not in speed


def test_the_template_steps_say_that_they_write_only_their_sample(
    backend: LocalBackend,
) -> None:
    found = _call(
        backend,
        "describe_step_types",
        StepTypes,
        names=["extract-templates", "extract-labeled-templates"],
        detail="summary",
    )

    assert len(found.entries) == 2
    for entry in found.entries:
        assert "only" in entry.summary, entry.summary


def test_unknown_names_are_reported_beside_the_known(backend: LocalBackend) -> None:
    found = _call(
        backend,
        "describe_step_types",
        StepTypes,
        names=["no-such-step", "speed-angvel"],
    )

    assert found.unknown == ("no-such-step",)
    assert [detail.name for detail in found.details] == ["speed-angvel"]
    assert found.total == 1


def test_a_listing_of_every_step_type_stays_under_five_thousand_characters(
    backend: LocalBackend,
) -> None:
    every = _call(backend, "describe_step_types", StepTypes, limit=MAX_PAGE_SIZE)
    registered = {entry.name for entry in catalog_index().entries}

    assert len(registered) > 80
    assert every.next_cursor is None
    assert set(_listed(every)) == registered
    assert every.entries == ()
    assert len(every.model_dump_json()) < 5000


def _every_step_type_detail(backend: LocalBackend) -> list[StepTypeDetail]:
    """Every step type of the catalog, described by name."""
    every = _call(backend, "describe_step_types", StepTypes, limit=100)
    names = _listed(every)
    while every.next_cursor is not None:
        every = _call(
            backend, "describe_step_types", StepTypes, cursor=every.next_cursor
        )
        names.extend(_listed(every))

    assert len(names) > 50
    return [
        _call(backend, "describe_step_types", StepTypes, names=[name]).details[0]
        for name in names
    ]


def _over_budget(details: list[StepTypeDetail]) -> dict[str, int]:
    """The size of each detail that is over the budget, by step type."""
    return {
        detail.name: size
        for detail in details
        if (size := len(detail.model_dump_json())) > MAX_STEP_TYPE_DETAIL_CHARS
    }


def test_every_step_type_detail_stays_under_its_budget(backend: LocalBackend) -> None:
    over = _over_budget(_every_step_type_detail(backend))

    assert not over, f"step types over {MAX_STEP_TYPE_DETAIL_CHARS} characters: {over}"


def test_every_detail_stays_under_its_budget_with_the_longest_names(
    backend: LocalBackend,
) -> None:
    longest = "x" * 40
    labeled = [
        detail.model_copy(
            update={
                "params": tuple(
                    ParamRow.model_validate(
                        {**row.model_dump(), "descriptive_name": longest}
                    )
                    for row in detail.params
                )
            }
        )
        for detail in _every_step_type_detail(backend)
    ]

    over = _over_budget(labeled)

    assert not over, f"step types over {MAX_STEP_TYPE_DETAIL_CHARS} characters: {over}"


def test_a_recipe_is_validated_and_a_broken_one_reported(backend: LocalBackend) -> None:
    valid = _call(backend, "validate_recipe", ValidationReport, recipe=SPEED_RECIPE)
    broken = _call(
        backend,
        "validate_recipe",
        ValidationReport,
        recipe={"schema_version": 1, "steps": [{"id": "x", "type": "feature"}]},
    )

    assert valid.valid
    assert not broken.valid
    assert broken.problems


def test_validate_plan_and_a_cli_file_name_one_digest(
    backend: LocalBackend, dataset: Dataset
) -> None:
    """A client sends ``1`` where a hand-written file says ``1.0``: one recipe."""
    as_sent = json.loads(json.dumps(SPEED_RECIPE))
    as_sent["steps"][0]["params"] = {"step_size": 1}
    as_written = json.loads(json.dumps(SPEED_RECIPE))
    as_written["steps"][0]["params"] = {"step_size": 1.0}
    submitted = submit_request(dataset, Recipe.model_validate(as_written))

    valid = _call(backend, "validate_recipe", ValidationReport, recipe=as_sent)
    plan = _call(
        backend, "plan_recipe", PlanPage, dataset=_uuid(dataset), recipe=as_sent
    )

    assert valid.digest == plan.recipe_digest == submitted.request.recipe_digest
    assert [unended.request_id for unended in plan.open_requests] == [
        submitted.request.request_id
    ]


def test_a_plan_lists_a_running_request_of_another_recipe_that_shares_a_fit(
    backend: LocalBackend, dataset: Dataset
) -> None:
    """The open_duplicate confirmation a submission meets is in the plan before it."""
    _ = run_pipeline(dataset, speed_recipe())
    sharing = submit_request(dataset, chain_recipe()).request
    other = named_recipe(chain_recipe(), "another name").model_dump(mode="json")

    plan = _call(backend, "plan_recipe", PlanPage, dataset=_uuid(dataset), recipe=other)

    assert [(item.request_id, item.verdict) for item in plan.open_requests] == [
        (sharing.request_id, "running")
    ]
    assert plan.open_requests[0].recipe_digest == sharing.recipe_digest
    assert plan.open_requests[0].recipe_digest != plan.recipe_digest


def test_suggestions_list_the_allowed_choices_and_count_the_refused(
    backend: LocalBackend,
) -> None:
    below = _call(
        backend,
        "suggest_steps",
        StepSuggestions,
        recipe=SPEED_RECIPE,
        mode="attach",
        step="speed",
    )
    inputs = _call(
        backend,
        "suggest_steps",
        StepSuggestions,
        recipe=CHAIN_RECIPE,
        mode="input",
        step="templates",
    )
    unnamed = _refusal(backend, "suggest_steps", recipe=SPEED_RECIPE, mode="input")

    assert below.steps
    assert all(attachment.allowed for attachment in below.steps.values())
    assert below.refused > 0
    assert all(candidate.allowed for candidate in inputs.inputs.values())
    assert (unnamed.kind, unnamed.reason) == ("invalid", "step_required")


def test_a_plan_names_its_fingerprint_and_a_malformed_recipe_is_invalid(
    backend: LocalBackend, dataset: Dataset
) -> None:
    plan = _call(
        backend, "plan_recipe", PlanPage, dataset=_uuid(dataset), recipe=SPEED_RECIPE
    )
    malformed = _refusal(
        backend, "plan_recipe", dataset=_uuid(dataset), recipe={"steps": "none"}
    )

    assert plan.fingerprint
    assert [(step.step, step.status, step.asked) for step in plan.steps] == [
        ("speed", "absent", 2)
    ]
    assert malformed.kind == "invalid"


def test_a_plan_lists_the_media_that_awaits_an_analysis_transcode(
    tmp_path: Path,
) -> None:
    awaiting = make_dataset(tmp_path / "awaiting", name="awaiting")
    write_media_index(
        awaiting, [MediaClip(sequence="vid1", video_uuid="u1", rotation=90)]
    )
    backend = LocalBackend([awaiting.manifest_path], warm=False)
    tracker = {
        "id": "trex",
        "type": "op",
        "kind": "trex",
        "params": {"detect_type": "background_subtraction", "track_max_individuals": 2},
    }

    plan = _call(
        backend,
        "plan_recipe",
        PlanPage,
        dataset=_uuid(awaiting),
        recipe={"steps": [tracker]},
    )

    assert [(problem.step, problem.where) for problem in plan.problems] == [
        ("trex", "after")
    ]


def _tracker(speed: int) -> dict[str, object]:
    return {
        "id": f"trex_{speed}",
        "type": "op",
        "kind": "trex",
        "params": {
            "detect_type": "background_subtraction",
            "track_max_individuals": 2,
            "track_max_speed": speed,
        },
    }


def test_a_tracker_sweep_plans_and_submits_on_a_dataset_of_two_variants(
    dataset: Dataset,
) -> None:
    """The second setting of a sweep runs on the first's second variant of an entry."""
    add_tracks_variant(
        dataset, "trex.0.1-2222222222", "seq_a", "seq_b", std_format="mosaic_v1"
    )
    starter = RecordingStarter()
    backend = LocalBackend([dataset.manifest_path], warm=False, start_driver=starter)
    recipe = {"schema_version": 1, "steps": [_tracker(10), _tracker(20)]}

    plan = _call(
        backend, "plan_recipe", PlanPage, dataset=_uuid(dataset), recipe=recipe
    )
    submitted = _call(
        backend,
        "submit_pipeline",
        SubmittedPipeline,
        dataset=_uuid(dataset),
        recipe=recipe,
        plan_fingerprint=plan.fingerprint,
        confirm=True,
    )

    assert plan.problems == ()
    assert [step.step for step in submitted.first_steps] == ["trex_10", "trex_20"]
    assert starter.started == [submitted.request_id]


@pytest.mark.parametrize("limit", [None, ("0", "GPU-1111")], ids=["none", "named"])
def test_a_submission_hands_the_starter_the_servers_card_limit(
    dataset: Dataset, limit: tuple[str, ...] | None
) -> None:
    starter = RecordingStarter()
    backend = LocalBackend(
        [dataset.manifest_path], warm=False, start_driver=starter, gpu_cards=limit
    )
    plan = _call(
        backend, "plan_recipe", PlanPage, dataset=_uuid(dataset), recipe=SPEED_RECIPE
    )

    submitted = _call(
        backend,
        "submit_pipeline",
        SubmittedPipeline,
        dataset=_uuid(dataset),
        recipe=SPEED_RECIPE,
        plan_fingerprint=plan.fingerprint,
        confirm=True,
    )

    assert starter.started == [submitted.request_id]
    assert starter.gpu_cards == [limit]


def test_a_submitted_drifted_step_counts_as_to_compute(tmp_path: Path) -> None:
    """A feature step whose run drifted inside its target is work to submit."""
    dataset = make_dataset(tmp_path / "converted", name="converted")
    convert_tracks_from_raw(dataset, VARIANT, "seq_a", "seq_b", std_format="mosaic_v1")
    _ = run_pipeline(dataset, speed_recipe())
    convert_tracks_from_raw(dataset, VARIANT, "seq_a", n=9, std_format="mosaic_v1")
    backend = LocalBackend(
        [dataset.manifest_path], warm=False, start_driver=RecordingStarter()
    )
    plan = _call(
        backend, "plan_recipe", PlanPage, dataset=_uuid(dataset), recipe=SPEED_RECIPE
    )

    submitted = _call(
        backend,
        "submit_pipeline",
        SubmittedPipeline,
        dataset=_uuid(dataset),
        recipe=SPEED_RECIPE,
        plan_fingerprint=plan.fingerprint,
    )

    assert not plan.complete
    assert submitted.counts == {"complete-but-drifted": 1}
    assert submitted.to_compute == 1
    assert [step.step for step in submitted.first_steps] == ["speed"]
    assert "1 step(s), 1 to compute" in summarize(submitted)


def test_discover_keeps_the_card_limit(dataset: Dataset, tmp_path: Path) -> None:
    starter = RecordingStarter()
    backend = LocalBackend.discover(
        tmp_path, warm=False, start_driver=starter, gpu_cards=("1",)
    )
    plan = _call(
        backend, "plan_recipe", PlanPage, dataset=_uuid(dataset), recipe=SPEED_RECIPE
    )

    _ = _call(
        backend,
        "submit_pipeline",
        SubmittedPipeline,
        dataset=_uuid(dataset),
        recipe=SPEED_RECIPE,
        plan_fingerprint=plan.fingerprint,
        confirm=True,
    )

    assert starter.gpu_cards == [("1",)]


def test_plan_recipe_lists_an_unpinned_reader_of_two_variants_as_a_problem(
    backend: LocalBackend, dataset: Dataset
) -> None:
    add_tracks_variant(dataset, "trex.0.1-2222222222", "seq_a", std_format="mosaic_v1")

    plan = _call(
        backend,
        "plan_recipe",
        PlanPage,
        dataset=_uuid(dataset),
        recipe=SPEED_RECIPE,
    )

    assert [problem.where for problem in plan.problems] == ["tracks"]


def test_plan_and_submit_take_a_tracks_variant(dataset: Dataset) -> None:
    """The variant answers the choice an entry of two variants leaves open."""
    add_tracks_variant(dataset, "trex.0.1-2222222222", "seq_a", std_format="mosaic_v1")
    starter = RecordingStarter()
    backend = LocalBackend([dataset.manifest_path], warm=False, start_driver=starter)
    uuid = _uuid(dataset)

    refused = _refusal(
        backend, "submit_pipeline", dataset=uuid, recipe=SPEED_RECIPE, confirm=True
    )
    plan = _call(
        backend,
        "plan_recipe",
        PlanPage,
        dataset=uuid,
        recipe=SPEED_RECIPE,
        tracks_run_id="trex.0.1-2222222222",
    )
    submitted = _call(
        backend,
        "submit_pipeline",
        SubmittedPipeline,
        dataset=uuid,
        recipe=SPEED_RECIPE,
        tracks_run_id="trex.0.1-2222222222",
        plan_fingerprint=plan.fingerprint,
        confirm=True,
    )

    assert refused.reason == "variant_ambiguous"
    assert plan.problems == ()
    assert plan.steps[0].coverage.target == 1
    assert submitted.plan_fingerprint == plan.fingerprint
    request = load_request(dataset.base_dir, submitted.request_id)
    assert request.tracks_run_id == "trex.0.1-2222222222"


LABELS_FIRST = LABELS_VARIANT
LABELS_SECOND = "convert-labels-calms21_npy.0.3-bbbbbbbbbb"
LABELED_RECIPE: dict[str, object] = {
    "schema_version": 1,
    "steps": [
        {
            "id": "speed",
            "type": "feature",
            "feature": "speed-angvel",
            "inputs": ["tracks"],
        },
        {
            "id": "labeled",
            "type": "feature",
            "feature": "extract-labeled-templates",
            "inputs": [{"step": "speed"}],
            "params": {
                "labels": {"kind": "behavior"},
                "n_total": 12,
                "test_fraction": 0.0,
            },
        },
    ],
}
"""A recipe whose second step reads the labels of the behavior kind."""


@pytest.fixture
def two_label_variants(tmp_path: Path) -> Dataset:
    """Every entry holds two labeled behavior variants."""
    ds = calms21_dataset(
        tmp_path / "labeled",
        {"train": {"a": {"s1": 40, "s2": 30}}},
        seed=3,
        n_classes=2,
    )
    _ = ds.convert_all_tracks()
    entries = {("train", "s1"): 40, ("train", "s2"): 30}
    add_alternating_labels(ds, LABELS_FIRST, entries, first_class=0)
    add_alternating_labels(ds, LABELS_SECOND, entries, first_class=1)
    return ds


def test_plan_and_submit_take_a_labels_variant_for_each_kind(
    two_label_variants: Dataset,
) -> None:
    """The variant answers the choice an entry of two labeled variants leaves open."""
    starter = RecordingStarter()
    backend = LocalBackend(
        [two_label_variants.manifest_path], warm=False, start_driver=starter
    )
    uuid = _uuid(two_label_variants)

    unnamed = _call(
        backend, "plan_recipe", PlanPage, dataset=uuid, recipe=LABELED_RECIPE
    )
    refused_submission = _refusal(
        backend, "submit_pipeline", dataset=uuid, recipe=LABELED_RECIPE, confirm=True
    )
    plan = _call(
        backend,
        "plan_recipe",
        PlanPage,
        dataset=uuid,
        recipe=LABELED_RECIPE,
        labels_run_ids={"behavior": LABELS_SECOND},
    )
    other = _call(
        backend,
        "plan_recipe",
        PlanPage,
        dataset=uuid,
        recipe=LABELED_RECIPE,
        labels_run_ids={"behavior": LABELS_FIRST},
    )
    submitted = _call(
        backend,
        "submit_pipeline",
        SubmittedPipeline,
        dataset=uuid,
        recipe=LABELED_RECIPE,
        labels_run_ids={"behavior": LABELS_SECOND},
        plan_fingerprint=plan.fingerprint,
        confirm=True,
    )

    assert [problem.step for problem in unnamed.problems] == ["labeled"]
    assert "labels_run_ids" in unnamed.problems[0].message
    assert refused_submission.reason == "variant_ambiguous"
    assert plan.problems == ()
    assert plan.fingerprint != other.fingerprint
    assert submitted.plan_fingerprint == plan.fingerprint
    request = load_request(two_label_variants.base_dir, submitted.request_id)
    assert request.labels_run_ids == {"behavior": LABELS_SECOND}


def test_a_labels_variant_naming_no_variant_is_refused_as_invalid(
    two_label_variants: Dataset,
) -> None:
    backend = LocalBackend(
        [two_label_variants.manifest_path], warm=False, start_driver=RecordingStarter()
    )

    refused = _refusal(
        backend,
        "plan_recipe",
        dataset=_uuid(two_label_variants),
        recipe=LABELED_RECIPE,
        labels_run_ids={"behavior": ""},
    )

    assert refused.kind == "invalid"


def test_a_cleaning_submission_plans_both_times_over_the_tracks_variant(
    dataset: Dataset,
) -> None:
    """The cleanup path plans through ``plan_with_cleanup`` as well as submit."""
    add_tracks_variant(dataset, "trex.0.1-2222222222", "seq_a", std_format="mosaic_v1")
    backend = LocalBackend(
        [dataset.manifest_path],
        warm=False,
        start_driver=RecordingStarter(),
        allow_cleanup=frozenset({"feature-runs"}),
    )
    uuid = _uuid(dataset)
    plan = _call(
        backend,
        "plan_recipe",
        PlanPage,
        dataset=uuid,
        recipe=SPEED_RECIPE,
        cleanup="superseded",
        tracks_run_id="trex.0.1-2222222222",
    )

    submitted = _call(
        backend,
        "submit_pipeline",
        SubmittedPipeline,
        dataset=uuid,
        recipe=SPEED_RECIPE,
        cleanup="superseded",
        tracks_run_id="trex.0.1-2222222222",
        plan_fingerprint=plan.fingerprint,
        confirm=True,
    )

    assert submitted.plan_fingerprint == plan.fingerprint


def test_list_sequences_names_an_ambiguous_variant_by_the_refusal_reason(
    backend: LocalBackend, dataset: Dataset
) -> None:
    add_tracks_variant(dataset, "trex.0.1-2222222222", "seq_a", std_format="mosaic_v1")

    refused = _refusal(backend, "list_sequences", dataset=_uuid(dataset))

    assert (refused.kind, refused.reason) == ("invalid", "variant_ambiguous")


def test_list_sequences_leaves_a_row_of_unknown_camera_out(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)
    write_media_index(
        ds,
        camera_clips(("g", "multi", ("left", "right")), ("g", "solo", ("left",))),
    )
    blank = add_recorded_variant(ds, "trex", ("g", "multi"), ("g", "solo"))
    left = add_recorded_variant(ds, "trex", ("g", "multi"), camera="left")
    served = LocalBackend([ds.manifest_path], warm=False)

    page = _call(served, "list_sequences", SequencePage, dataset=_uuid(ds))

    assert [(row.sequence, row.tracks_variant) for row in page.items] == [
        ("multi", left),
        ("solo", blank),
    ]


def test_an_entry_of_unknown_camera_is_told_apart_from_one_never_tracked(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    write_media_index(
        ds,
        camera_clips(
            ("g", "multi", ("left", "right")),
            ("g", "solo", ("left",)),
            ("g", "untracked", ("left",)),
        ),
    )
    blank = add_recorded_variant(ds, "trex", ("g", "multi"), ("g", "solo"))
    served = LocalBackend([ds.manifest_path], warm=False)

    page = _call(served, "list_sequences", SequencePage, dataset=_uuid(ds))
    plan = _call(
        served, "plan_recipe", PlanPage, dataset=_uuid(ds), recipe=SPEED_RECIPE
    )

    notes = {row.sequence: row.tracks_note for row in page.items}
    assert notes["solo"] is None and notes["untracked"] is None
    assert "before per-camera tracking" in str(notes["multi"])
    assert blank in str(notes["multi"])
    (caution,) = [c for c in plan.cautions if "per-camera" in c.message]
    assert "g__multi" in caution.message


def test_a_submitted_request_runs_detached_and_its_output_is_previewed(
    backend: LocalBackend, dataset: Dataset
) -> None:
    uuid = _uuid(dataset)
    plan = _call(
        backend,
        "plan_recipe",
        PlanPage,
        dataset=uuid,
        recipe=CHAIN_RECIPE,
        entries=ENTRIES,
    )

    submitted = _call(
        backend,
        "submit_pipeline",
        SubmittedPipeline,
        dataset=uuid,
        recipe=CHAIN_RECIPE,
        entries=ENTRIES,
        plan_fingerprint=plan.fingerprint,
    )

    assert submitted.driver_pid > 0
    assert submitted.poll_after_seconds == 10
    assert [step.step for step in submitted.first_steps] == ["speed", "templates"]
    wait_for(
        lambda: (
            _call(
                backend,
                "get_request_status",
                RequestStatusWire,
                dataset=uuid,
                request_id=submitted.request_id,
            ).terminal
        ),
        REQUEST_SECONDS,
        "the detached driver never ended the request",
    )
    status = _call(
        backend,
        "get_request_status",
        RequestStatusWire,
        dataset=uuid,
        request_id=submitted.request_id,
        brief=False,
    )
    assert status.verdict == "finished", status
    # The driver outlives this test's process otherwise, and its handle warns
    # when the worker exits.
    wait_for(
        lambda: not process_running(submitted.driver_pid),
        REQUEST_SECONDS,
        "the detached driver never exited",
    )
    speed = status.steps[0]
    preview = _call(
        backend,
        "preview_output",
        ArtifactPreview,
        dataset=uuid,
        ref=f"feature/{STORAGE}/{speed.run_id}",
        group="",
        sequence="seq_a",
        limit=5,
    )
    assert (len(preview.rows), preview.has_more) == (5, True)
    requests = _call(backend, "list_activity", ActivityPage, dataset=uuid)
    runs = _call(backend, "list_activity", ActivityPage, dataset=uuid, view="runs")
    assert [item.request_id for item in requests.requests] == [submitted.request_id]
    assert {run.execution_id for run in runs.runs} == {
        step.execution_id for step in submitted.first_steps
    }
    diagnosis = _call(
        backend,
        "diagnose_failures",
        FailureDiagnosis,
        dataset=uuid,
        request_id=submitted.request_id,
    )
    assert (diagnosis.verdict, diagnosis.attempts) == ("finished", ())


def test_a_submission_with_workers_runs_them_and_reports_the_memory_used(
    dataset: Dataset,
) -> None:
    """The workers travel from the tool to the step process and back into its status."""
    backend = LocalBackend(
        [dataset.manifest_path],
        warm=False,
        parallel_limits=ParallelLimits(max_workers=2),
    )
    uuid = _uuid(dataset)
    plan = _call(
        backend,
        "plan_recipe",
        PlanPage,
        dataset=uuid,
        recipe=CHAIN_RECIPE,
        entries=ENTRIES,
    )

    submitted = _call(
        backend,
        "submit_pipeline",
        SubmittedPipeline,
        dataset=uuid,
        recipe=CHAIN_RECIPE,
        entries=ENTRIES,
        plan_fingerprint=plan.fingerprint,
        workers=2,
    )

    assert submitted.workers == 2
    wait_for(
        lambda: (
            _call(
                backend,
                "get_request_status",
                RequestStatusWire,
                dataset=uuid,
                request_id=submitted.request_id,
            ).terminal
        ),
        REQUEST_SECONDS,
        "the detached driver never ended the request",
    )
    status = _call(
        backend,
        "get_request_status",
        RequestStatusWire,
        dataset=uuid,
        request_id=submitted.request_id,
        brief=False,
    )
    wait_for(
        lambda: not process_running(submitted.driver_pid),
        REQUEST_SECONDS,
        "the detached driver never exited",
    )
    assert status.verdict == "finished", status
    speed, templates = status.steps
    assert speed.workers == min(2, host_cpus())
    assert speed.peak_rss_bytes > 0
    # A fit across every entry is not parallelizable, so it runs in turn.
    assert templates.workers == 1


def test_plan_and_submit_a_recipe_whose_first_step_converts(tmp_path: Path) -> None:
    """Conversion is a step, so one request converts and computes on the result."""
    converting = calms21_dataset(tmp_path / "calms21", {"train": {"a": {"s1": 20}}})
    backend = LocalBackend([converting.manifest_path], warm=False)
    uuid = _uuid(converting)
    recipe = {
        "schema_version": 1,
        "name": "converting",
        "steps": [CONVERT_TRACKS_STEP, SPEED_OF_CONVERTED_STEP],
    }
    entries = [["train", "s1"]]
    plan = _call(
        backend, "plan_recipe", PlanPage, dataset=uuid, recipe=recipe, entries=entries
    )
    assert [(step.step, step.run_id is not None) for step in plan.steps] == [
        ("tracks", True),
        ("speed", True),
    ]

    submitted = _call(
        backend,
        "submit_pipeline",
        SubmittedPipeline,
        dataset=uuid,
        recipe=recipe,
        entries=entries,
        plan_fingerprint=plan.fingerprint,
    )

    wait_for(
        lambda: (
            _call(
                backend,
                "get_request_status",
                RequestStatusWire,
                dataset=uuid,
                request_id=submitted.request_id,
            ).terminal
        ),
        REQUEST_SECONDS,
        "the detached driver never ended the request",
    )
    wait_for(
        lambda: not process_running(submitted.driver_pid),
        REQUEST_SECONDS,
        "the detached driver never exited",
    )
    status = _call(
        backend,
        "get_request_status",
        RequestStatusWire,
        dataset=uuid,
        request_id=submitted.request_id,
        brief=False,
    )
    assert status.verdict == "finished", status
    assert [step.run_id for step in status.steps] == [
        step.run_id for step in plan.steps
    ]


SPLIT_RECIPE: dict[str, object] = {
    "schema_version": 1,
    "name": "split",
    "steps": [
        {
            "id": "speed",
            "type": "feature",
            "feature": "speed-angvel",
            "inputs": ["tracks"],
        },
        {
            "id": "templates",
            "type": "feature",
            "feature": "extract-templates",
            "inputs": [{"step": "speed"}],
            "params": {"n_templates": 4},
        },
    ],
}
"""Speed over every entry and templates fitted on part of them."""


@pytest.fixture
def split(tmp_path: Path) -> Dataset:
    """Converted tracks of a train group of two sequences and a test group of one."""
    ds = calms21_dataset(
        tmp_path / "split",
        {"train": {"a": {"s1": 20, "s2": 20}}, "test": {"a": {"s3": 20}}},
        seed=4,
    )
    _ = ds.convert_all_tracks()
    return ds


def test_plan_recipe_step_entries_fingerprint_matches_submit(split: Dataset) -> None:
    starter = RecordingStarter()
    backend = LocalBackend([split.manifest_path], warm=False, start_driver=starter)
    uuid = _uuid(split)
    arguments: dict[str, object] = {
        "dataset": uuid,
        "recipe": SPLIT_RECIPE,
        "entries": {"groups": ["train", "test"]},
        "step_entries": {"templates": {"groups": ["train"]}},
    }
    plan = _call(backend, "plan_recipe", PlanPage, **arguments)
    other = _call(
        backend,
        "plan_recipe",
        PlanPage,
        **{**arguments, "step_entries": {"templates": {"groups": ["test"]}}},
    )

    submitted = _call(
        backend,
        "submit_pipeline",
        SubmittedPipeline,
        **arguments,
        plan_fingerprint=plan.fingerprint,
    )

    assert plan.fingerprint != other.fingerprint
    assert submitted.plan_fingerprint == plan.fingerprint
    assert [step.coverage.target for step in plan.steps] == [3, 2]
    assert starter.started == [submitted.request_id]


def test_plan_recipe_of_a_parent_narrowed_by_many_entries_stays_within_the_result_budget(
    split: Dataset,
) -> None:
    padding = [f"p{index}" for index in range(1500)]
    # Media alone names the padding, so the plan accepts it and covers none of it.
    write_media_index(
        split,
        [
            MediaClip(group="pad", sequence=name, filename=f"{name}.mp4")
            for name in padding
        ],
    )
    backend = LocalBackend([split.manifest_path], warm=False)
    padded = [["train", "s1"], ["train", "s2"]] + [["pad", name] for name in padding]

    plan = _call(
        backend,
        "plan_recipe",
        PlanPage,
        dataset=_uuid(split),
        recipe=SPLIT_RECIPE,
        step_entries={"speed": padded},
    )

    (problem,) = plan.problems
    assert (problem.step, problem.where) == ("templates", "inputs[0]")
    assert "1502 named entries" in problem.message
    assert "step_entries=" not in problem.message
    assert len(plan.model_dump_json()) < MAX_RESULT_CHARS


def test_submit_pipeline_records_step_scopes(split: Dataset) -> None:
    from mosaic.core.pipeline.graph import load_request

    backend = LocalBackend(
        [split.manifest_path], warm=False, start_driver=RecordingStarter()
    )
    uuid = _uuid(split)
    step_entries = {"templates": [["train", "s1"], ["train", "s2"]]}
    plan = _call(
        backend,
        "plan_recipe",
        PlanPage,
        dataset=uuid,
        recipe=SPLIT_RECIPE,
        entries={"groups": ["train", "test"]},
        step_entries=step_entries,
    )

    submitted = _call(
        backend,
        "submit_pipeline",
        SubmittedPipeline,
        dataset=uuid,
        recipe=SPLIT_RECIPE,
        entries={"groups": ["train", "test"]},
        step_entries=step_entries,
        plan_fingerprint=plan.fingerprint,
    )

    request = load_request(split.base_dir, submitted.request_id)
    assert request.scope == Scope(groups=["train", "test"])
    assert request.step_scopes == {
        "templates": Scope(entries=[("train", "s1"), ("train", "s2")])
    }


def _fit_over_train(split: Dataset) -> tuple[str, str]:
    """The finished request that fit SPLIT_RECIPE on the train group, and its fit."""
    done = run_pipeline(
        split, Recipe.model_validate(SPLIT_RECIPE), scope=Scope(groups=["train"])
    )
    (fit,) = [o.run_id for o in done.outcomes if o.step_id == "templates"]
    return done.request_id, fit


def test_submit_takes_pins_and_an_apply(split: Dataset) -> None:
    named, fit = _fit_over_train(split)
    starter = RecordingStarter()
    backend = LocalBackend([split.manifest_path], warm=False, start_driver=starter)
    uuid = _uuid(split)
    over_test: dict[str, object] = {
        "dataset": uuid,
        "recipe": SPLIT_RECIPE,
        "entries": {"groups": ["test"]},
    }

    pinned = _call(
        backend,
        "submit_pipeline",
        SubmittedPipeline,
        **over_test,
        pins={"templates": fit},
    )
    plan = _call(
        backend,
        "plan_recipe",
        PlanPage,
        **over_test,
        applies_request_id=named,
    )
    applied = _call(
        backend,
        "submit_pipeline",
        SubmittedPipeline,
        **over_test,
        applies_request_id=named,
        plan_fingerprint=plan.fingerprint,
        confirm=True,
    )

    pinned_request = load_request(split.base_dir, pinned.request_id)
    assert pinned_request.pins == {"templates": fit}
    assert pinned_request.applies_request_id is None
    assert plan.locked_steps == ("speed", "templates")
    assert applied.plan_fingerprint == plan.fingerprint
    applied_request = load_request(split.base_dir, applied.request_id)
    assert applied_request.applies_request_id == named
    assert applied_request.pins == {"templates": fit}
    assert applied_request.locked == ["speed", "templates"]


def test_an_apply_of_a_path_reads_no_file_outside_the_requests(split: Dataset) -> None:
    """``../x`` names no request, though a finished request sits at ``pipelines/x.json``."""
    named, _ = _fit_over_train(split)
    planted = requests_root(split.base_dir).parent / "x.json"
    _ = planted.write_bytes(
        (requests_root(split.base_dir) / f"{named}.json").read_bytes()
    )
    backend = LocalBackend(
        [split.manifest_path], warm=False, start_driver=RecordingStarter()
    )

    refused = _refusal(
        backend,
        "plan_recipe",
        dataset=_uuid(split),
        recipe=SPLIT_RECIPE,
        entries={"groups": ["test"]},
        applies_request_id="../x",
    )

    assert refused.reason == "apply_request_missing"


def test_a_cleaning_apply_plans_both_times_with_the_apply(split: Dataset) -> None:
    """The cleanup path plans through ``plan_with_cleanup`` as well as submit."""
    named, _ = _fit_over_train(split)
    backend = LocalBackend(
        [split.manifest_path],
        warm=False,
        start_driver=RecordingStarter(),
        allow_cleanup=frozenset({"feature-runs"}),
    )
    arguments: dict[str, object] = {
        "dataset": _uuid(split),
        "recipe": SPLIT_RECIPE,
        "entries": {"groups": ["test"]},
        "cleanup": "superseded",
        "applies_request_id": named,
    }
    plan = _call(backend, "plan_recipe", PlanPage, **arguments)

    submitted = _call(
        backend,
        "submit_pipeline",
        SubmittedPipeline,
        **arguments,
        plan_fingerprint=plan.fingerprint,
    )

    assert plan.locked_steps == ("speed", "templates")
    assert submitted.plan_fingerprint == plan.fingerprint


def test_empty_pins_beside_an_apply_are_no_pins(split: Dataset) -> None:
    named, fit = _fit_over_train(split)
    backend = LocalBackend(
        [split.manifest_path], warm=False, start_driver=RecordingStarter()
    )
    arguments: dict[str, object] = {
        "dataset": _uuid(split),
        "recipe": SPLIT_RECIPE,
        "entries": {"groups": ["test"]},
        "applies_request_id": named,
        "pins": {},
    }
    plan = _call(backend, "plan_recipe", PlanPage, **arguments)

    submitted = _call(
        backend,
        "submit_pipeline",
        SubmittedPipeline,
        **arguments,
        plan_fingerprint=plan.fingerprint,
    )

    assert submitted.plan_fingerprint == plan.fingerprint
    request = load_request(split.base_dir, submitted.request_id)
    assert request.pins == {"templates": fit}


@pytest.mark.parametrize("tool", ["plan_recipe", "submit_pipeline"])
def test_pins_beside_an_apply_are_invalid(split: Dataset, tool: str) -> None:
    named, fit = _fit_over_train(split)
    backend = LocalBackend(
        [split.manifest_path], warm=False, start_driver=RecordingStarter()
    )

    refused = _refusal(
        backend,
        tool,
        dataset=_uuid(split),
        recipe=SPLIT_RECIPE,
        pins={"templates": fit},
        applies_request_id=named,
    )

    assert refused.kind == "invalid"
    assert refused.detail is not None
    assert "applies_request_id" in str(refused.detail["errors"])


@pytest.mark.parametrize("tool", ["plan_recipe", "submit_pipeline"])
def test_a_step_both_bound_and_pinned_is_invalid(split: Dataset, tool: str) -> None:
    _, fit = _fit_over_train(split)
    backend = LocalBackend(
        [split.manifest_path], warm=False, start_driver=RecordingStarter()
    )

    refused = _refusal(
        backend,
        tool,
        dataset=_uuid(split),
        recipe=SPLIT_RECIPE,
        bind={"templates": {"feature": "extract-templates", "run_id": fit}},
        pins={"templates": fit},
    )

    assert refused.kind == "invalid"
    assert "both bound and pinned" in refused.message


def test_get_inventory_accepts_a_groups_selector(split: Dataset) -> None:
    backend = LocalBackend([split.manifest_path], warm=False)

    listing = _call(
        backend,
        "get_inventory",
        InventoryWire,
        dataset=_uuid(split),
        kinds=["tracks-variant"],
        entries={"groups": ["test"]},
        status_not=[],
    )

    (record,) = listing.artifacts
    assert record.coverage.target == 1


SITE_TYPES: dict[str, TypedAttributeType] = {"site": "categorical"}

SITES = {
    ("train", "s1"): {"site": "a"},
    ("train", "s2"): {"site": "b"},
    ("test", "s3"): {"site": "a"},
}
"""The sequence tag of each entry of the ``split`` dataset."""

BY_SITE = {"sequence_tags": {"site": ["a"]}}
"""The selector for the entries of site a: ``train/s1`` and ``test/s3``."""

SITE_A = [["test", "s3"], ["train", "s1"]]
"""The entries that ``BY_SITE`` selects, sorted."""


@pytest.fixture
def tagged(split: Dataset) -> Dataset:
    """The ``split`` dataset with revision 1 of its sequence tags."""
    _ = write_tags(split, tag_table(SITES, SITE_TYPES))
    return split


def _run_ids(plan: PlanPage) -> dict[str, str | None]:
    return {step.step: step.run_id for step in plan.steps}


def test_plan_recipe_by_tag_plans_the_run_ids_of_the_same_entries_and_the_submissions_fingerprint(
    tagged: Dataset,
) -> None:
    backend = LocalBackend(
        [tagged.manifest_path], warm=False, start_driver=RecordingStarter()
    )
    uuid = _uuid(tagged)

    by_tag = _call(
        backend,
        "plan_recipe",
        PlanPage,
        dataset=uuid,
        recipe=SPLIT_RECIPE,
        entries=BY_SITE,
    )
    by_name = _call(
        backend,
        "plan_recipe",
        PlanPage,
        dataset=uuid,
        recipe=SPLIT_RECIPE,
        entries=SITE_A,
    )
    submitted = _call(
        backend,
        "submit_pipeline",
        SubmittedPipeline,
        dataset=uuid,
        recipe=SPLIT_RECIPE,
        entries=BY_SITE,
        plan_fingerprint=by_tag.fingerprint,
    )

    assert by_tag.scope_size == 2
    assert _run_ids(by_tag) == _run_ids(by_name)
    assert submitted.plan_fingerprint == by_tag.fingerprint


def test_submit_pipeline_by_tag_records_the_entries_and_the_revision_it_read(
    tagged: Dataset,
) -> None:
    backend = LocalBackend(
        [tagged.manifest_path], warm=False, start_driver=RecordingStarter()
    )
    uuid = _uuid(tagged)
    plan = _call(
        backend,
        "plan_recipe",
        PlanPage,
        dataset=uuid,
        recipe=SPLIT_RECIPE,
        entries=BY_SITE,
    )

    submitted = _call(
        backend,
        "submit_pipeline",
        SubmittedPipeline,
        dataset=uuid,
        recipe=SPLIT_RECIPE,
        entries=BY_SITE,
        plan_fingerprint=plan.fingerprint,
    )

    request = load_request(tagged.base_dir, submitted.request_id)
    assert request.scope.entries == [("test", "s3"), ("train", "s1")]
    assert request.tag_revision is not None
    assert (request.tag_revision.key, request.tag_revision.revision) == ("dataset", 1)
    assert "site" not in request_path(tagged.base_dir, submitted.request_id).read_text(
        encoding="utf-8"
    )


def test_a_step_narrowed_by_tag_is_planned_and_submitted_over_those_entries(
    tagged: Dataset,
) -> None:
    backend = LocalBackend(
        [tagged.manifest_path], warm=False, start_driver=RecordingStarter()
    )
    uuid = _uuid(tagged)
    arguments: dict[str, object] = {"dataset": uuid, "recipe": SPLIT_RECIPE}
    plan = _call(
        backend,
        "plan_recipe",
        PlanPage,
        **arguments,
        step_entries={"templates": BY_SITE},
    )
    by_name = _call(
        backend,
        "plan_recipe",
        PlanPage,
        **arguments,
        step_entries={"templates": SITE_A},
    )

    submitted = _call(
        backend,
        "submit_pipeline",
        SubmittedPipeline,
        **arguments,
        step_entries={"templates": BY_SITE},
        plan_fingerprint=plan.fingerprint,
    )

    assert [step.coverage.target for step in plan.steps] == [3, 2]
    assert plan.fingerprint == by_name.fingerprint
    request = load_request(tagged.base_dir, submitted.request_id)
    assert request.step_scopes == {
        "templates": Scope(entries=[("test", "s3"), ("train", "s1")])
    }
    assert request.tag_revision is not None


def test_a_plan_without_a_tag_selection_reads_no_tag_table(split: Dataset) -> None:
    backend = LocalBackend([split.manifest_path], warm=False)

    plan = _call(
        backend,
        "plan_recipe",
        PlanPage,
        dataset=_uuid(split),
        recipe=SPLIT_RECIPE,
        entries={"groups": ["train"]},
    )

    assert plan.scope_size == 2


def test_sequence_tags_stand_alone_in_a_scope_selector(tagged: Dataset) -> None:
    backend = LocalBackend([tagged.manifest_path], warm=False)

    refused = _refusal(
        backend,
        "plan_recipe",
        dataset=_uuid(tagged),
        recipe=SPLIT_RECIPE,
        entries={"sequence_tags": {"site": ["a"]}, "groups": ["train"]},
    )

    assert (refused.kind, refused.reason) == ("invalid", "invalid_arguments")
    assert "sequence_tags stands alone" in str(refused.detail)


@pytest.mark.parametrize(
    ("selector", "named"),
    [
        ({"sequence_tags": {"colour": ["a"]}}, "colour"),
        ({"sequence_tags": {"site": ["zz"]}}, "zz"),
    ],
)
def test_a_selection_of_an_unknown_tag_or_no_entry_is_invalid_with_its_detail(
    tagged: Dataset, selector: dict[str, object], named: str
) -> None:
    backend = LocalBackend([tagged.manifest_path], warm=False)

    refused = _refusal(
        backend,
        "plan_recipe",
        dataset=_uuid(tagged),
        recipe=SPLIT_RECIPE,
        entries=selector,
    )

    assert refused.kind == "invalid"
    assert named in refused.message
    assert refused.detail is not None
    assert refused.detail["revision"] == 1
    assert refused.detail["tags"] == selector["sequence_tags"]


def test_a_selection_by_tag_of_a_dataset_without_tags_says_to_import_them(
    split: Dataset,
) -> None:
    backend = LocalBackend([split.manifest_path], warm=False)

    refused = _refusal(
        backend,
        "submit_pipeline",
        dataset=_uuid(split),
        recipe=SPLIT_RECIPE,
        entries=BY_SITE,
    )

    assert refused.kind == "invalid"
    assert "mosaic sequence-tags import" in refused.message


def test_a_tag_table_of_two_origins_is_a_conflict_for_a_selection(
    tagged: Dataset,
) -> None:
    _ = index_a_second_origin(tagged)
    backend = LocalBackend([tagged.manifest_path], warm=False)

    refused = _refusal(
        backend,
        "plan_recipe",
        dataset=_uuid(tagged),
        recipe=SPLIT_RECIPE,
        entries=BY_SITE,
    )

    assert (refused.kind, refused.reason) == ("conflict", "sequence_tags_unavailable")


def test_get_inventory_by_tag_lists_the_selected_entries_artifacts(
    tagged: Dataset,
) -> None:
    backend = LocalBackend([tagged.manifest_path], warm=False)

    listing = _call(
        backend,
        "get_inventory",
        InventoryWire,
        dataset=_uuid(tagged),
        kinds=["tracks-variant"],
        entries=BY_SITE,
        status_not=[],
    )

    (record,) = listing.artifacts
    assert record.coverage.target == 2


def test_a_diagnosis_says_where_allow_partial_answers_a_failure(
    backend: LocalBackend, dataset: Dataset
) -> None:
    request = submit_request(dataset, chain_recipe()).request
    base = dataset.base_dir
    speed, templates = (
        request.execution_of("speed"),
        request.execution_of("templates"),
    )
    with JsonlRunLog(run_log_path(base, speed), speed) as log:
        log.started(kind="feature", target=STORAGE)
        log.set_run_id("0.2-abcdef0123")
        log.entry_failed("seq_a", '{"type": "ValueError", "message": "bad"}')
        log.finished()
    store = FileFailureStore(base)
    for _ in range(QUARANTINE_AFTER):
        _ = store.note_entry_failure(
            (STORAGE, "0.2-abcdef0123", "", "seq_a"), error="bad"
        )
    refusal = CoverageShortfall("templates", 1, 2, "one entry is quarantined")
    with JsonlRunLog(run_log_path(base, templates), templates) as log:
        log.started(kind="feature", target="extract-templates__from__speed")
        log.failed(refusal.error_json())

    diagnosis = _call(
        backend,
        "diagnose_failures",
        FailureDiagnosis,
        dataset=_uuid(dataset),
        request_id=request.request_id,
    )
    one = _call(
        backend,
        "diagnose_failures",
        FailureDiagnosis,
        dataset=_uuid(dataset),
        execution_id=speed,
    )

    assert diagnosis.verdict == "failed"
    lost, refused = diagnosis.attempts
    assert (lost.step, lost.outcome, lost.allow_partial_applies) == (
        "speed",
        "partial",
        True,
    )
    assert lost.entry_errors is not None
    assert lost.entry_errors.held_back_by_quarantine
    assert (refused.step, refused.outcome, refused.allow_partial_applies) == (
        "templates",
        "failed",
        True,
    )
    assert refused.error is not None
    assert refused.error.refusal is not None
    assert one.attempts == (lost.model_copy(update={"step": ""}),)


def test_a_diagnosis_and_an_activity_page_report_the_entries_left_out(
    backend: LocalBackend, dataset: Dataset
) -> None:
    request = submit_request(dataset, chain_recipe()).request
    speed, templates = (
        request.execution_of("speed"),
        request.execution_of("templates"),
    )
    for execution_id in (speed, templates):
        path = run_log_path(dataset.base_dir, execution_id)
        with JsonlRunLog(path, execution_id) as log:
            log.started(kind="feature", target=STORAGE)
            if execution_id == speed:
                log.entries_excluded([runlog.ExcludedEntry(("g", "s1"), "speed")])
            log.finished()

    diagnosis = _call(
        backend,
        "diagnose_failures",
        FailureDiagnosis,
        dataset=_uuid(dataset),
        request_id=request.request_id,
    )
    one = _call(
        backend,
        "diagnose_failures",
        FailureDiagnosis,
        dataset=_uuid(dataset),
        execution_id=speed,
    )
    page = _call(
        backend, "list_activity", ActivityPage, dataset=_uuid(dataset), view="runs"
    )

    assert diagnosis.verdict == "partial"
    for (attempt,) in (diagnosis.attempts, one.attempts):
        assert attempt.outcome == "partial"
        assert [(entry.key, entry.step) for entry in attempt.excluded_entries] == [
            ("g__s1", "speed")
        ]
    assert {
        run.execution_id: (run.outcome, run.entries_excluded) for run in page.runs
    } == {speed: ("partial", 1), templates: ("finished", 0)}


def _dead_step(dataset: Dataset, execution_id: str) -> None:
    """A step that started on this host as a process that has exited."""
    with JsonlRunLog(run_log_path(dataset.base_dir, execution_id), execution_id) as log:
        log.started(
            kind="feature", target=STORAGE, host=socket.gethostname(), pid=exited_pid()
        )
        log.on_phase("fit", "2 entries")


def test_the_runs_view_reports_each_attempts_liveness(
    backend: LocalBackend, dataset: Dataset
) -> None:
    request = submit_request(dataset, chain_recipe()).request
    speed, templates = request.execution_of("speed"), request.execution_of("templates")
    _dead_step(dataset, speed)
    with JsonlRunLog(run_log_path(dataset.base_dir, templates), templates) as log:
        log.started(kind="feature", target="extract-templates__from__speed")
        log.finished()

    page = _call(
        backend, "list_activity", ActivityPage, dataset=_uuid(dataset), view="runs"
    )

    liveness = {run.execution_id: (run.liveness, run.phase) for run in page.runs}
    assert liveness == {speed: ("dead", "fit"), templates: ("ended", "")}
    assert all(run.host for run in page.runs if run.execution_id == speed)


def test_a_dead_request_reads_alike_in_status_activity_and_plan(
    backend: LocalBackend, dataset: Dataset
) -> None:
    """No driver lease, as for a request run by 'mosaic pipeline run --recipe'."""
    request = submit_request(dataset, speed_recipe()).request
    _dead_step(dataset, request.execution_of("speed"))

    status = _call(
        backend,
        "get_request_status",
        RequestStatusWire,
        dataset=_uuid(dataset),
        request_id=request.request_id,
    )
    activity = _call(
        backend, "list_activity", ActivityPage, dataset=_uuid(dataset), view="requests"
    )
    plan = _call(
        backend, "plan_recipe", PlanPage, dataset=_uuid(dataset), recipe=SPEED_RECIPE
    )

    assert status.verdict == "orphaned"
    assert [(item.request_id, item.verdict) for item in activity.requests] == [
        (request.request_id, "orphaned")
    ]
    assert [(item.request_id, item.verdict) for item in plan.open_requests] == [
        (request.request_id, "orphaned")
    ]


def test_request_status_reports_poll_after_seconds(
    backend: LocalBackend, dataset: Dataset
) -> None:
    request = submit_request(dataset, chain_recipe()).request

    status = _call(
        backend,
        "get_request_status",
        RequestStatusWire,
        dataset=_uuid(dataset),
        request_id=request.request_id,
    )

    assert status.poll_after_seconds == POLL_AFTER_MIN_SECONDS
    assert POLL_AFTER_MIN_SECONDS == GRAPH_POLL_AFTER_MIN_SECONDS


def test_a_status_call_waits_for_a_step_to_end_and_lists_only_what_changed(
    backend: LocalBackend, dataset: Dataset
) -> None:
    request = submit_request(dataset, chain_recipe()).request
    execution_id = request.execution_of("speed")

    def run_the_step() -> None:
        path = run_log_path(dataset.base_dir, execution_id)
        with JsonlRunLog(path, execution_id) as log:
            log.started(kind="feature", target=STORAGE)
            log.finished()

    ender = threading.Timer(1.0, run_the_step)
    ender.start()
    began = time.monotonic()
    try:
        status = _call(
            backend,
            "get_request_status",
            RequestStatusWire,
            dataset=_uuid(dataset),
            request_id=request.request_id,
            wait_seconds=30,
            brief=True,
        )
    finally:
        ender.join()

    assert time.monotonic() - began < 20
    assert (status.verdict, status.terminal) == ("running", False)
    assert [(step.step, step.outcome) for step in status.steps] == [
        ("speed", "finished")
    ]
    assert (status.omitted_finished, status.omitted_pending) == (0, 1)


def test_a_status_call_with_nothing_to_report_returns_when_its_wait_runs_out(
    backend: LocalBackend, dataset: Dataset
) -> None:
    request = submit_request(dataset, chain_recipe()).request
    execution_id = request.execution_of("speed")
    path = run_log_path(dataset.base_dir, execution_id)
    with JsonlRunLog(path, execution_id) as log:
        log.started(kind="feature", target=STORAGE)

    began = time.monotonic()
    status = _call(
        backend,
        "get_request_status",
        RequestStatusWire,
        dataset=_uuid(dataset),
        request_id=request.request_id,
        wait_seconds=1,
    )
    waited = time.monotonic() - began

    assert 0.9 <= waited < 10
    assert (status.verdict, status.terminal) == ("running", False)
    # Brief unless told otherwise: the step not started is only counted.
    assert [(step.step, step.outcome) for step in status.steps] == [
        ("speed", "running")
    ]
    assert (status.omitted_finished, status.omitted_pending) == (0, 1)


def test_a_diagnosis_names_one_request_or_one_attempt(
    backend: LocalBackend, dataset: Dataset
) -> None:
    neither = _refusal(backend, "diagnose_failures", dataset=_uuid(dataset))
    unknown = _refusal(
        backend, "diagnose_failures", dataset=_uuid(dataset), execution_id="E0"
    )

    assert (neither.kind, neither.reason) == ("invalid", "one_id_required")
    assert unknown.kind == "not_found"


def test_an_unknown_request_is_not_found(
    backend: LocalBackend, dataset: Dataset
) -> None:
    refused = _refusal(
        backend, "get_request_status", dataset=_uuid(dataset), request_id="R0"
    )

    assert (refused.kind, refused.detail) == ("not_found", {"request_id": "R0"})


def test_a_preview_of_another_kind_is_invalid(
    backend: LocalBackend, dataset: Dataset
) -> None:
    refused = _refusal(
        backend,
        "preview_output",
        dataset=_uuid(dataset),
        ref="trained-model/x",
        group="",
        sequence="seq_a",
    )

    assert refused.kind == "invalid"


def _labeled(tmp_path: Path) -> tuple[Dataset, Result[str], LocalBackend]:
    """Two strains over four entries of two groups, served by a local backend."""
    rows = {
        ("g", "a"): {"strain": ["A", "B", "A"], "value": [1.0, 2.5, float("nan")]},
        ("g", "b"): {"strain": ["A", "A"], "value": [2.0, 3.0]},
        ("h", "c"): {"strain": ["B", "B"], "value": [6.0, 7.0]},
        ("h", "d"): {"strain": ["B", "A"], "value": [8.0, 0.5]},
    }
    ds, result = labeled_run(
        tmp_path, {entry: pd.DataFrame(table) for entry, table in rows.items()}
    )
    return ds, result, LocalBackend([ds.manifest_path], warm=False)


def _run_ref(result: Result[str]) -> str:
    return f"feature/{result.feature}/{result.run_id}"


def test_an_entry_preview_returns_the_json_it_returned_before_summaries(
    tmp_path: Path,
) -> None:
    ds, result, backend = _labeled(tmp_path)

    preview = _call(
        backend,
        "preview_output",
        ArtifactPreview,
        dataset=_uuid(ds),
        ref=_run_ref(result),
        group="g",
        sequence="a",
        limit=2,
    )

    returned = preview.model_dump(mode="json")
    path = Path(str(returned.pop("path")))
    run_dir = ds.base_dir / "features" / result.feature / str(result.run_id)
    assert path.resolve() == (run_dir / "g__a.parquet").resolve()
    assert returned == {
        "ref": _run_ref(result),
        "group": "g",
        "sequence": "a",
        "columns": [
            {
                "name": "strain",
                "type": "text",
                "arrow_type": "large_string",
                "statistics": None,
            },
            {
                "name": "value",
                "type": "float",
                "arrow_type": "double",
                "statistics": {
                    "min": 1.0,
                    "max": 2.5,
                    "mean": 1.75,
                    "nan_fraction": 0.3333333333333333,
                },
            },
            {
                "name": "group",
                "type": "text",
                "arrow_type": "large_string",
                "statistics": None,
            },
            {
                "name": "sequence",
                "type": "text",
                "arrow_type": "large_string",
                "statistics": None,
            },
        ],
        "n_rows": 3,
        "frame_min": None,
        "frame_max": None,
        "read_columns": ["strain", "value", "group", "sequence"],
        "rows": [["A", 1.0, "g", "a"], ["B", 2.5, "g", "a"]],
        "has_more": True,
        "n_columns": 4,
        "columns_omitted": [],
        "columns_omitted_has_more": False,
        "storage": "table",
        "labels": None,
    }


@pytest.mark.parametrize(
    ("arguments", "options"),
    [
        pytest.param({}, [], id="no key"),
        pytest.param({"by": ["strain"]}, ["--by", "strain"], id="by"),
        pytest.param(
            {"by": ["strain"], "tests": ["kruskal", "mannwhitney"]},
            ["--by", "strain", "--test", "kruskal", "--test", "mannwhitney"],
            id="tests",
        ),
        pytest.param(
            {"by": ["group"], "where": {"strain": ["B"]}, "columns": ["val*"]},
            ["--by", "group", "--where", "strain=B", "--column", "val*"],
            id="where and a column pattern",
        ),
        pytest.param(
            {"by": ["strain"], "groups": ["h"]},
            ["--by", "strain", "--group", "h"],
            id="groups",
        ),
    ],
)
def test_a_summary_is_what_mosaic_summarize_prints(
    tmp_path: Path, arguments: dict[str, object], options: list[str]
) -> None:
    ds, result, backend = _labeled(tmp_path)

    summary = _call(
        backend,
        "preview_output",
        RunSummaryWire,
        dataset=_uuid(ds),
        ref=_run_ref(result),
        mode="summary",
        **arguments,
    )
    printed = invoke_ok(
        [
            "summarize",
            _run_ref(result),
            "--manifest",
            str(ds.manifest_path),
            *options,
            "--json",
        ]
    )

    assert summary.model_dump(mode="json") == json.loads(printed.stdout)


SUMMARY_SITES = {
    ("g", "a"): {"site": "x"},
    ("g", "b"): {"site": "y"},
    ("h", "c"): {"site": "x"},
    ("h", "d"): {"site": "y"},
}
"""The sequence tag of each entry of the run that :func:`_labeled` makes."""


def _tagged_run(tmp_path: Path) -> tuple[Dataset, Result[str], LocalBackend]:
    """:func:`_labeled` with revision 1 of a ``site`` tag, ``x`` on ``g/a`` and ``h/c``."""
    ds, result, backend = _labeled(tmp_path)
    _ = write_tags(ds, tag_table(SUMMARY_SITES, SITE_TYPES))
    return ds, result, backend


def _summary_and_printed(
    ds: Dataset,
    result: Result[str],
    backend: LocalBackend,
    arguments: dict[str, object],
    options: list[str],
) -> tuple[RunSummaryWire, RunSummaryWire]:
    """The summary that preview_output returns, and the one ``mosaic summarize`` prints."""
    summary = _call(
        backend,
        "preview_output",
        RunSummaryWire,
        dataset=_uuid(ds),
        ref=_run_ref(result),
        mode="summary",
        **arguments,
    )
    printed = invoke_ok(
        [
            "summarize",
            _run_ref(result),
            "--manifest",
            str(ds.manifest_path),
            *options,
            "--json",
        ]
    )
    return summary, RunSummaryWire.model_validate_json(printed.stdout)


def test_a_summary_by_a_sequence_tag_groups_by_it_and_records_the_revision(
    tmp_path: Path,
) -> None:
    ds, result, backend = _tagged_run(tmp_path)

    summary = _call(
        backend,
        "preview_output",
        RunSummaryWire,
        dataset=_uuid(ds),
        ref=_run_ref(result),
        mode="summary",
        by=["site"],
    )

    assert summary.tag_keys == ["site"]
    assert summary.tag_revision is not None
    assert summary.tag_revision.revision == 1
    assert sorted(group.key["site"] for group in summary.groups) == ["x", "y"]
    returned, printed = _summary_and_printed(
        ds, result, backend, {"by": ["site"]}, ["--by", "site"]
    )
    assert returned == printed


@pytest.mark.parametrize(
    ("arguments", "options", "entries"),
    [
        pytest.param(
            {"sequence_tags": {"site": ["x"]}}, ["--tag", "site=x"], 2, id="tags"
        ),
        pytest.param(
            {"sequence_tags": {"site": ["x"]}, "groups": ["h"]},
            ["--tag", "site=x", "--group", "h"],
            1,
            id="tags beside groups",
        ),
    ],
)
def test_a_summary_by_sequence_tags_reads_the_selected_entries_of_the_groups(
    tmp_path: Path,
    arguments: dict[str, object],
    options: list[str],
    entries: int,
) -> None:
    ds, result, backend = _tagged_run(tmp_path)
    arguments = {"by": ["strain"], **arguments}

    returned, printed = _summary_and_printed(
        ds, result, backend, arguments, ["--by", "strain", *options]
    )

    assert returned.n_entries == entries
    assert returned == printed
    assert returned.tag_keys == []
    assert returned.tag_revision is not None
    assert returned.tag_revision.revision == 1


def test_a_tag_selection_records_the_revision_it_read_beside_a_run_key(
    tmp_path: Path,
) -> None:
    ds, result, backend = _tagged_run(tmp_path)

    returned, printed = _summary_and_printed(
        ds,
        result,
        backend,
        {"by": ["group"], "sequence_tags": {"site": ["x"]}},
        ["--by", "group", "--tag", "site=x"],
    )

    assert returned.tag_keys == []
    assert returned.tag_revision is not None
    assert returned.tag_revision.revision == 1
    assert returned == printed


def test_a_summary_reads_the_revision_that_tag_revision_names(tmp_path: Path) -> None:
    ds, result, backend = _tagged_run(tmp_path)
    swapped = {
        entry: {"site": "y" if tags["site"] == "x" else "x"}
        for entry, tags in SUMMARY_SITES.items()
    }
    _ = write_tags(ds, tag_table(swapped, SITE_TYPES))

    first, printed = _summary_and_printed(
        ds,
        result,
        backend,
        {"by": ["site"], "tag_revision": 1},
        ["--by", "site", "--tag-revision", "1"],
    )
    latest, _printed = _summary_and_printed(
        ds, result, backend, {"by": ["site"]}, ["--by", "site"]
    )

    assert first == printed
    assert first.tag_revision is not None
    assert latest.tag_revision is not None
    assert first.tag_revision.revision == 1
    assert latest.tag_revision.revision == 2
    assert first.groups != latest.groups


def test_a_tag_selection_reads_the_revision_that_tag_revision_names(
    tmp_path: Path,
) -> None:
    ds, result, backend = _tagged_run(tmp_path)
    swapped = {
        entry: {"site": "y" if tags["site"] == "x" else "x"}
        for entry, tags in SUMMARY_SITES.items()
    }
    _ = write_tags(ds, tag_table(swapped, SITE_TYPES))

    returned, printed = _summary_and_printed(
        ds,
        result,
        backend,
        {"by": ["site"], "sequence_tags": {"site": ["x"]}, "tag_revision": 1},
        ["--by", "site", "--tag", "site=x", "--tag-revision", "1"],
    )

    assert returned == printed
    assert returned.n_entries == 2
    assert returned.tag_revision is not None
    assert returned.tag_revision.revision == 1


@pytest.mark.parametrize(
    ("arguments", "named"),
    [
        pytest.param({"by": ["nope"]}, "nope", id="a key that is neither"),
        pytest.param(
            {"by": ["site"], "tag_revision": 9}, "9", id="revision not indexed"
        ),
        pytest.param({"sequence_tags": {"colour": ["x"]}}, "colour", id="unknown tag"),
        pytest.param({"sequence_tags": {"site": ["zz"]}}, "zz", id="no entry"),
    ],
)
def test_a_summary_by_a_tag_that_cannot_be_read_is_invalid(
    tmp_path: Path, arguments: dict[str, object], named: str
) -> None:
    ds, result, backend = _tagged_run(tmp_path)

    refused = _refusal(
        backend,
        "preview_output",
        dataset=_uuid(ds),
        ref=_run_ref(result),
        mode="summary",
        **arguments,
    )

    assert refused.kind == "invalid"
    assert named in refused.message


def test_a_tag_selection_of_a_dataset_without_tags_says_to_import_them(
    tmp_path: Path,
) -> None:
    ds, result, backend = _labeled(tmp_path)

    refused = _refusal(
        backend,
        "preview_output",
        dataset=_uuid(ds),
        ref=_run_ref(result),
        mode="summary",
        sequence_tags={"site": ["x"]},
    )

    assert refused.kind == "invalid"
    assert "mosaic sequence-tags import" in refused.message


def test_a_tag_table_of_two_origins_is_a_conflict_for_a_summary(
    tmp_path: Path,
) -> None:
    ds, result, backend = _tagged_run(tmp_path)
    _ = index_a_second_origin(ds)

    refused = _refusal(
        backend,
        "preview_output",
        dataset=_uuid(ds),
        ref=_run_ref(result),
        mode="summary",
        sequence_tags={"site": ["x"]},
    )

    assert (refused.kind, refused.reason) == ("conflict", "sequence_tags_unavailable")


def test_a_summary_without_a_tag_reads_no_tag_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, result, backend = _tagged_run(tmp_path)
    reads: list[int | None] = []
    real = tag_selection_module.selection_tag_table

    def counted(dataset: Dataset, revision: int | None = None) -> ResolvedTagTable:
        reads.append(revision)
        return real(dataset, revision)

    monkeypatch.setattr(tag_selection_module, "selection_tag_table", counted)

    returned, printed = _summary_and_printed(
        ds,
        result,
        backend,
        {"by": ["strain"], "groups": ["h"]},
        ["--by", "strain", "--group", "h"],
    )

    assert reads == []
    assert returned == printed
    assert returned.tag_keys == []
    assert returned.tag_revision is None


def test_a_summary_by_sequence_tags_reads_the_table_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, result, backend = _tagged_run(tmp_path)
    reads: list[int | None] = []
    real = tag_selection_module.selection_tag_table

    def counted(dataset: Dataset, revision: int | None = None) -> ResolvedTagTable:
        reads.append(revision)
        return real(dataset, revision)

    monkeypatch.setattr(tag_selection_module, "selection_tag_table", counted)

    _ = _call(
        backend,
        "preview_output",
        RunSummaryWire,
        dataset=_uuid(ds),
        ref=_run_ref(result),
        mode="summary",
        sequence_tags={"site": ["x"]},
        tag_revision=1,
    )

    assert reads == [1]


HELD_SECONDS = 0.5
"""How long a summary is given to start while the warming thread is held."""

WARM_SECONDS = 60.0
"""The longest the warming test waits for the warming thread or a call to end."""


def _held[**P, R](
    call: Callable[P, R], reached: threading.Event, release: threading.Event
) -> Callable[P, R]:
    """*call*, which signals *reached* and then waits for *release* first."""

    def held(*args: P.args, **kwargs: P.kwargs) -> R:
        reached.set()
        assert release.wait(timeout=WARM_SECONDS)
        return call(*args, **kwargs)

    return held


def _noted[**P, R](call: Callable[P, R], began: threading.Event) -> Callable[P, R]:
    """*call*, which signals *began* when it is called."""

    def noted(*args: P.args, **kwargs: P.kwargs) -> R:
        began.set()
        return call(*args, **kwargs)

    return noted


def test_a_summary_waits_for_the_warming_thread_and_an_entry_preview_does_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, result, _ = _labeled(tmp_path)
    reached, release, began = threading.Event(), threading.Event(), threading.Event()
    monkeypatch.setattr(
        graph_package, "catalog_index", _held(catalog_index, reached, release)
    )
    monkeypatch.setattr(
        run_summary_module,
        "summarize_ref",
        _noted(run_summary_module.summarize_ref, began),
    )
    backend = LocalBackend([ds.manifest_path])
    answered: list[object] = []
    summary = threading.Thread(
        target=lambda: answered.append(
            call_tool(
                backend,
                "preview_output",
                {
                    "dataset": _uuid(ds),
                    "ref": _run_ref(result),
                    "mode": "summary",
                    "by": ["strain"],
                },
            )
        )
    )
    try:
        assert reached.wait(timeout=WARM_SECONDS)
        entry = _call(
            backend,
            "preview_output",
            ArtifactPreview,
            dataset=_uuid(ds),
            ref=_run_ref(result),
            group="g",
            sequence="a",
        )
        summary.start()
        started_while_warming = began.wait(timeout=HELD_SECONDS)
    finally:
        release.set()
    summary.join(timeout=WARM_SECONDS)

    assert entry.n_rows == 3
    assert not started_while_warming
    assert began.is_set()
    (output,) = answered
    assert isinstance(output, RunSummaryWire)


def _typed_run(tmp_path: Path) -> tuple[Dataset, Result[str], LocalBackend]:
    """Integer, boolean and text keys that look alike, over four entries."""
    ds, result = labeled_run(
        tmp_path,
        {
            ("g", "a"): pd.DataFrame(
                {"n_inds": [1, 1], "fed": [True, True], "code": ["1", "1"]}
            ).assign(value=[1.0, 2.0]),
            ("g", "b"): pd.DataFrame(
                {"n_inds": [2, 2], "fed": [False, False], "code": ["2", "2"]}
            ).assign(value=[3.0, 4.0]),
        },
    )
    return ds, result, LocalBackend([ds.manifest_path], warm=False)


@pytest.mark.parametrize(
    ("key", "where", "kept"),
    [
        pytest.param("n_inds", ["1"], 1, id="text of an integer key"),
        pytest.param("n_inds", [1], 1, id="number of an integer key"),
        pytest.param("fed", ["true"], True, id="text of a boolean key"),
        pytest.param("fed", [True], True, id="boolean of a boolean key"),
        pytest.param("code", ["1"], "1", id="text of a text key"),
        pytest.param("code", ["1", 2], "1", id="number of a text key matches nothing"),
    ],
)
def test_a_where_string_is_read_as_mosaic_summarize_reads_it(
    tmp_path: Path, key: str, where: list[object], kept: object
) -> None:
    ds, result, backend = _typed_run(tmp_path)

    summary = _call(
        backend,
        "preview_output",
        RunSummaryWire,
        dataset=_uuid(ds),
        ref=_run_ref(result),
        mode="summary",
        by=[key],
        where={key: where},
    )

    assert [group.key for group in summary.groups] == [{key: kept}]


def test_a_where_string_and_the_cli_keep_the_same_rows(tmp_path: Path) -> None:
    ds, result, backend = _typed_run(tmp_path)

    summary = _call(
        backend,
        "preview_output",
        RunSummaryWire,
        dataset=_uuid(ds),
        ref=_run_ref(result),
        mode="summary",
        by=["n_inds"],
        where={"n_inds": ["1"]},
    )
    printed = invoke_ok(
        [
            "summarize",
            _run_ref(result),
            "--manifest",
            str(ds.manifest_path),
            "--by",
            "n_inds",
            "--where",
            "n_inds=1",
            "--json",
        ]
    )

    assert summary.model_dump(mode="json") == json.loads(printed.stdout)


def test_a_summary_with_entry_arguments_is_refused_before_the_backend(
    tmp_path: Path,
) -> None:
    ds, result, backend = _labeled(tmp_path)

    refused = _refusal(
        backend,
        "preview_output",
        dataset=_uuid(ds),
        ref=_run_ref(result),
        mode="summary",
        group="g",
    )

    assert (refused.kind, refused.reason) == ("invalid", "invalid_arguments")


def test_a_summary_of_a_per_frame_run_is_invalid(tmp_path: Path) -> None:
    ds, result = labeled_run(
        tmp_path,
        {
            ("g", "a"): pd.DataFrame(
                {"frame": [0, 1, 2], "strain": ["A"] * 3, "value": [1.0, 2.0, 3.0]}
            )
        },
    )
    backend = LocalBackend([ds.manifest_path], warm=False)

    refused = _refusal(
        backend,
        "preview_output",
        dataset=_uuid(ds),
        ref=_run_ref(result),
        mode="summary",
        by=["strain"],
    )

    assert refused.kind == "invalid"
    assert refused.detail is not None
    assert refused.detail["feature"] == result.feature


def test_a_summary_of_a_tracks_variant_is_invalid_naming_the_ref(
    backend: LocalBackend, dataset: Dataset
) -> None:
    refused = _refusal(
        backend,
        "preview_output",
        dataset=_uuid(dataset),
        ref=f"tracks-variant/{VARIANT}",
        mode="summary",
    )

    assert (refused.kind, refused.detail) == ("invalid", {"field": "ref"})


def test_activity_since_a_page_lists_only_what_changed_after_it(
    backend: LocalBackend, dataset: Dataset
) -> None:
    uuid = _uuid(dataset)
    done = submit_request(dataset, speed_recipe()).request
    with JsonlRunLog(
        run_log_path(dataset.base_dir, done.execution_of("speed")),
        done.execution_of("speed"),
    ) as log:
        log.started(kind="feature", target="speed")
        log.finished()
    first = _call(backend, "list_activity", ActivityPage, dataset=uuid)
    later = submit_request(dataset, speed_recipe_stepping(9)).request

    requests = _call(
        backend, "list_activity", ActivityPage, dataset=uuid, since=first.as_of
    )
    runs = _call(
        backend,
        "list_activity",
        ActivityPage,
        dataset=uuid,
        view="runs",
        since=first.as_of,
    )

    assert [item.request_id for item in first.requests] == [done.request_id]
    assert [item.request_id for item in requests.requests] == [later.request_id]
    assert runs.runs == ()
    assert requests.as_of >= first.as_of


DAMAGED_REQUEST = "01JC0000000000000000000000"


def test_a_damaged_request_file_is_reported_by_every_tool_that_reads_it(
    backend: LocalBackend, dataset: Dataset
) -> None:
    damaged = request_path(dataset.base_dir, DAMAGED_REQUEST)
    damaged.parent.mkdir(parents=True)
    _ = damaged.write_text('{"bad": 1}')
    uuid = _uuid(dataset)

    refusals = [
        _refusal(backend, "list_activity", dataset=uuid),
        _refusal(
            backend, "get_request_status", dataset=uuid, request_id=DAMAGED_REQUEST
        ),
        _refusal(backend, "cancel_request", dataset=uuid, request_id=DAMAGED_REQUEST),
        _refusal(
            backend, "diagnose_failures", dataset=uuid, request_id=DAMAGED_REQUEST
        ),
    ]

    for refused in refusals:
        assert (refused.kind, refused.reason) == ("unavailable", "request_unreadable")
        assert refused.detail == {"request_id": DAMAGED_REQUEST, "path": str(damaged)}


@pytest.mark.parametrize(
    ("tool", "field"),
    [
        ("list_activity", "cursor"),
        ("get_request_status", "request_id"),
        ("cancel_request", "request_id"),
        ("diagnose_failures", "execution_id"),
    ],
)
def test_an_id_that_is_not_one_file_name_stem_is_invalid(
    backend: LocalBackend, dataset: Dataset, tool: str, field: str
) -> None:
    refused = _refusal(
        backend, tool, **{"dataset": _uuid(dataset), field: "../../outside"}
    )

    assert (refused.kind, refused.reason) == ("invalid", "invalid_arguments")


def test_the_recipe_example_validates(backend: LocalBackend) -> None:
    report = _call(backend, "validate_recipe", ValidationReport, recipe=RECIPE_EXAMPLE)

    assert report.valid, report.problems
    assert not report.cautions


def test_a_wide_feature_preview_stays_under_fifteen_thousand_characters(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "wide", name="wide")
    base = track_table("", "seq_a", n_rows=40, n_ids=2)
    payload = pd.DataFrame(
        {f"W_{i:03d}_f{i % 3}": np.linspace(0, 1, 40) for i in range(400)}
    )
    add_tracks_table(
        ds, VARIANT, pd.concat([base, payload], axis=1), std_format="mosaic_v1"
    )
    backend = LocalBackend([ds.manifest_path], warm=False)

    preview = _call(
        backend,
        "preview_output",
        ArtifactPreview,
        dataset=_uuid(ds),
        ref=f"tracks-variant/{VARIANT}",
        group="",
        sequence="seq_a",
    )

    assert len(preview.read_columns) == PREVIEW_MAX_COLUMNS
    assert {"frame", "id"} <= set(preview.read_columns)
    assert len(preview.columns) == PREVIEW_MAX_COLUMNS
    assert preview.columns_omitted_has_more
    assert len(preview.rows) == 5
    assert len(preview.model_dump_json()) < 15_000


def test_an_inventory_listing_leaves_params_to_the_ref(
    backend: LocalBackend, dataset: Dataset
) -> None:
    _ = run_pipeline(dataset, speed_recipe())
    uuid = _uuid(dataset)

    listed = _call(
        backend,
        "get_inventory",
        InventoryWire,
        dataset=uuid,
        kinds=["feature"],
        status_not=[],
    )
    [run] = listed.artifacts
    detailed = _call(backend, "get_inventory", InventoryWire, dataset=uuid, ref=run.ref)

    assert run.params is None
    assert run.params_state == "present"
    assert detailed.artifacts[0].params is not None


def test_a_plan_names_three_missing_entries_per_step(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "five", name="five")
    sequences = [f"seq_{index}" for index in range(LISTING_MISSING_SAMPLE + 1)]
    add_tracks_variant(ds, VARIANT, *sequences, std_format="mosaic_v1")
    backend = LocalBackend([ds.manifest_path], warm=False)

    plan = _call(
        backend, "plan_recipe", PlanPage, dataset=_uuid(ds), recipe=SPEED_RECIPE
    )

    [step] = plan.steps
    assert step.coverage.target == len(sequences)
    assert len(step.coverage.missing_sample) == PLAN_MISSING_SAMPLE
    assert step.coverage.has_more


@pytest.mark.parametrize("left_out", [True, False])
def test_a_submission_lists_each_entry_left_out(tmp_path: Path, left_out: bool) -> None:
    ds = make_dataset(tmp_path)
    write_media_index(
        ds,
        camera_clips(("g", "multi", ("left", "right")), ("g", "solo", ("left",))),
    )
    blank = add_recorded_variant(
        ds,
        "trex",
        ("g", "multi" if left_out else "solo"),
        std_format="mosaic_v1",
        carries_tracklets=True,
    )
    if left_out:
        _ = add_recorded_variant(
            ds,
            "trex",
            ("g", "solo"),
            camera="left",
            std_format="mosaic_v1",
            carries_tracklets=True,
        )
    served = LocalBackend(
        [ds.manifest_path], warm=False, start_driver=RecordingStarter()
    )
    plan = _call(
        served, "plan_recipe", PlanPage, dataset=_uuid(ds), recipe=SPEED_RECIPE
    )

    submitted = _call(
        served,
        "submit_pipeline",
        SubmittedPipeline,
        dataset=_uuid(ds),
        recipe=SPEED_RECIPE,
        plan_fingerprint=plan.fingerprint,
    )

    listed = [
        (each.group, each.sequence, each.tracks_variants)
        for each in submitted.unknown_camera
    ]
    assert listed == ([("g", "multi", (blank,))] if left_out else [])
    assert ("before per-camera tracking" in summarize(submitted)) is left_out


# --- a recipe that scopes a step --------------------------------------------------

TRAIN_ONLY: dict[str, JsonValue] = {"roles": ["train"]}


def _scoped_split(scope: JsonValue = TRAIN_ONLY) -> dict[str, JsonValue]:
    """SPLIT_RECIPE with *scope* as the scope of its ``templates`` step."""
    recipe = with_step_scope(
        Recipe.model_validate(SPLIT_RECIPE), "templates", scope
    ).model_dump(mode="json")
    return recipe


@pytest.fixture
def roles(split: Dataset) -> Dataset:
    """The ``split`` dataset whose train group has the role ``train``."""
    split.set_splits("train", ["train"])
    return split


def _planned(backend: LocalBackend, ds: Dataset, **arguments: object) -> PlanPage:
    return _call(backend, "plan_recipe", PlanPage, dataset=_uuid(ds), **arguments)


def _recorded(backend: LocalBackend, ds: Dataset, **arguments: object) -> Request:
    """The request that submitting with *arguments* records."""
    submitted = _call(
        backend, "submit_pipeline", SubmittedPipeline, dataset=_uuid(ds), **arguments
    )
    return load_request(ds.base_dir, submitted.request_id)


def _messages(plan: PlanPage | PlanWire) -> list[tuple[str, str]]:
    """The cautions on step scopes and on assumed groups."""
    return [
        (caution.where, caution.message)
        for caution in plan.cautions
        if caution.where.startswith("step_scopes.") or caution.where == "assume_added"
    ]


def _serving(ds: Dataset) -> LocalBackend:
    return LocalBackend([ds.manifest_path], warm=False, start_driver=RecordingStarter())


def test_plan_recipe_resolves_a_recipe_scope_and_submit_records_it(
    roles: Dataset,
) -> None:
    backend = _serving(roles)
    recipe = _scoped_split()

    plan = _planned(backend, roles, recipe=recipe)
    request = _recorded(
        backend, roles, recipe=recipe, plan_fingerprint=plan.fingerprint
    )

    assert plan.problems == ()
    assert [step.coverage.target for step in plan.steps] == [3, 2]
    assert "Narrowed by the recipe or step_entries: templates to 2" in summarize(plan)
    assert request.step_scopes == {"templates": Scope(groups=["train"])}


def test_a_null_step_entry_removes_the_recipe_scope(roles: Dataset) -> None:
    backend = _serving(roles)
    arguments: dict[str, object] = {
        "recipe": _scoped_split(),
        "step_entries": {"templates": None},
    }

    plan = _planned(backend, roles, **arguments)
    request = _recorded(backend, roles, **arguments, plan_fingerprint=plan.fingerprint)

    assert plan.problems == ()
    assert [step.coverage.target for step in plan.steps] == [3, 3]
    assert [step.step_scope for step in plan.steps] == [None, None]
    assert _messages(plan) == [
        (
            "step_scopes.templates",
            "the recipe scopes this step to role train; this request replaces that "
            "with {}",
        )
    ]
    assert request.step_scopes == {}


def test_a_null_step_entry_records_nothing_on_an_unscoped_step(
    roles: Dataset,
) -> None:
    backend = _serving(roles)
    arguments: dict[str, object] = {
        "recipe": SPLIT_RECIPE,
        "step_entries": {"speed": None, "templates": None},
    }

    plain = _planned(backend, roles, recipe=SPLIT_RECIPE)
    plan = _planned(backend, roles, **arguments)
    request = _recorded(backend, roles, **arguments)

    assert plan.fingerprint == plain.fingerprint
    assert _messages(plan) == _messages(plain)
    assert request.step_scopes == {}


@pytest.mark.parametrize("key", ["score", "score@a", "templates@a"])
def test_a_null_step_entry_naming_no_step_is_a_problem(
    roles: Dataset, key: str
) -> None:
    plan = _planned(
        _serving(roles), roles, recipe=_scoped_split(), step_entries={key: None}
    )

    assert [(found.step, found.where) for found in plan.problems] == [
        ("", f"step_scopes.{key}")
    ]
    assert repr(key) in plan.problems[0].message


def _cli_plan(ds: Dataset, recipe: object, *flags: str) -> PlanWire:
    """The plan that ``mosaic pipeline plan`` prints, refused or not."""
    ran = CliRunner().invoke(
        app,
        [
            "pipeline",
            "plan",
            "--recipe",
            json.dumps(recipe),
            "--manifest",
            str(ds.manifest_path),
            *flags,
            "--json",
        ],
    )
    assert ran.exit_code in (0, 1), ran.stderr
    return PlanWire.model_validate_json(ran.stdout)


def _assert_the_cli_plans_the_same(
    plan: PlanPage, ds: Dataset, recipe: object, *flags: str
) -> None:
    command = _cli_plan(ds, recipe, *flags)

    assert _run_ids(plan) == {step.step: step.run_id for step in command.steps}
    assert plan.cautions == command.cautions
    assert plan.problems == command.problems
    assert plan.fingerprint == command.fingerprint


@pytest.mark.parametrize(
    ("step_entries", "flags"),
    [
        ({"templates": None}, ["templates={}"]),
        (
            {"templates": {"groups": ["train"], "sequences": ["s1"]}},
            ['templates={"groups": ["train"], "sequences": ["s1"]}'],
        ),
        (
            {"templates": [["train", "s2"]]},
            ['templates={"entries": [["train", "s2"]]}'],
        ),
        ({"score": None}, ["score={}"]),
    ],
    ids=["removed", "replaced", "replaced-by-entries", "unknown-step"],
)
def test_step_entries_plan_as_the_step_scope_flags_do(
    roles: Dataset, step_entries: dict[str, object], flags: list[str]
) -> None:
    recipe = _scoped_split()

    plan = _planned(_serving(roles), roles, recipe=recipe, step_entries=step_entries)

    tokens = [token for flag in flags for token in ("--step-scope", flag)]
    _assert_the_cli_plans_the_same(plan, roles, recipe, *tokens)


def test_a_pinned_step_takes_no_step_entry_as_it_takes_no_step_scope(
    roles: Dataset,
) -> None:
    _, fit = _fit_over_train(roles)
    recipe = _scoped_split()

    plan = _planned(
        _serving(roles),
        roles,
        recipe=recipe,
        pins={"templates": fit},
        step_entries={"templates": None},
    )

    assert [where for where, _ in _messages(plan)] == ["step_scopes.templates"]
    assert _run_ids(plan)["templates"] == fit
    _assert_the_cli_plans_the_same(
        plan, roles, recipe, "--pin", f"templates={fit}", "--step-scope", "templates={}"
    )


def _cameras(base: Path) -> tuple[Dataset, dict[str, object]]:
    """Two cameras of two training recordings and one other, and a fit on training."""
    ds = dataset_of_cameras(
        base,
        {entry: ["a", "b"] for entry in (("g", "s1"), ("g", "s2"), ("h", "s3"))},
    )
    ds.set_splits("train", ["g"])
    steps = [
        TREX_STEP,
        SPEED_OF_TREX_STEP,
        {**TEMPLATES_OF_SPEED_STEP, "scope": TRAIN_ONLY},
    ]
    return ds, {"schema_version": 1, "name": "cameras", "steps": steps}


@pytest.mark.parametrize(
    ("entries", "cautions"),
    [
        ([["g", "s1"], ["h", "s3"]], 1),
        ([["h", "s3"]], 0),
    ],
    ids=["within", "nothing-left"],
)
def test_a_camera_step_entry_narrows_within_the_recipe_scope_as_the_flag_does(
    tmp_path: Path, entries: list[list[str]], cautions: int
) -> None:
    ds, recipe = _cameras(tmp_path / "cameras")
    key = "extract-templates@a"

    plan = _planned(_serving(ds), ds, recipe=recipe, step_entries={key: entries})

    assert len(_messages(plan)) == cautions
    assert bool(plan.problems) == (not cautions)
    selector = json.dumps({"entries": entries})
    _assert_the_cli_plans_the_same(
        plan, ds, recipe, "--step-scope", f"{key}={selector}"
    )


@pytest.mark.parametrize(
    ("key", "refused"),
    [
        ("extract-templates@a", False),
        ("extract-templates@zz", True),
        ("speed-angvel@zz", True),
    ],
    ids=["camera", "unknown-camera", "unknown-camera-of-an-unscoped-step"],
)
def test_a_null_camera_step_entry_plans_as_an_empty_step_scope_flag_does(
    tmp_path: Path, key: str, refused: bool
) -> None:
    ds, recipe = _cameras(tmp_path / "cameras")

    plan = _planned(_serving(ds), ds, recipe=recipe, step_entries={key: None})

    assert [found.where for found in plan.problems] == (
        [f"step_scopes.{key}"] if refused else []
    )
    if not refused:
        assert _messages(plan) == [
            (
                f"step_scopes.{key}",
                "the recipe scopes 'extract-templates' to role train, which takes "
                f"1 entry out of your scope for {key!r}: ('h', 's3')",
            )
        ]
    _assert_the_cli_plans_the_same(plan, ds, recipe, "--step-scope", f"{key}={{}}")


def test_plan_recipe_returns_the_cautions_on_recipe_scopes(tagged: Dataset) -> None:
    tagged.set_splits("train", ["train"])
    backend = _serving(tagged)
    by_tag = _scoped_split({"sequence_tags": {"site": ["a", "z"]}})

    unmatched = _planned(backend, tagged, recipe=by_tag, limit=1)
    joined = _planned(
        backend, tagged, recipe=_scoped_split(), assume_added=["vault"], limit=1
    )
    unresolved = _planned(
        backend,
        tagged,
        recipe=_scoped_split({"roles": ["sealed"]}),
        assume_added=["vault"],
    )

    ((where, message),) = _messages(unmatched)
    assert where == "step_scopes.templates"
    assert "no recording has 'z'" in message
    assert message in summarize(unmatched)
    ((where, message),) = _messages(joined)
    assert where == "assume_added"
    assert (
        "group 'vault' would not join templates, because no recording of it matches "
        "the roles and tags of the recipe scope"
    ) in message
    assert message in summarize(joined)
    (clause,) = (text for at, text in _messages(unresolved) if at == "assume_added")
    assert "templates has no run id, because its recipe scope does not resolve" in (
        clause
    )
    assert [found.where for found in unresolved.problems] == ["step_scopes.templates"]


def test_patch_recipe_keeps_a_step_scope(roles: Dataset) -> None:
    backend = _serving(roles)

    patched = _call(
        backend,
        "patch_recipe",
        PatchedRecipe,
        dataset=_uuid(roles),
        base=_scoped_split(),
        ops=[
            {"op": "set_param", "step": "templates", "path": "n_templates", "value": 3}
        ],
    )

    assert patched.digest is not None
    saved = load_recipe(recipe_path(roles.base_dir, patched.digest))
    assert [step.scope for step in saved.steps] == [
        None,
        RecipeScope(roles=["train"]),
    ]


@pytest.mark.parametrize("tool", ["validate_recipe", "patch_recipe"])
def test_an_invalid_step_scope_is_refused_naming_the_step(
    roles: Dataset, tool: str
) -> None:
    backend = _serving(roles)
    broken = _scoped_split()
    steps = broken["steps"]
    assert isinstance(steps, list)
    scoped = steps[1]
    assert isinstance(scoped, dict)
    scoped["scope"] = {"groups": ["train"]}

    if tool == "validate_recipe":
        report = _call(backend, tool, ValidationReport, recipe=broken)
        ((step, message),) = [(p.step, p.message) for p in report.problems]
        assert (step, "Extra inputs" in message) == ("templates", True)
    else:
        refused = _refusal(
            backend,
            tool,
            dataset=_uuid(roles),
            base=_scoped_split(),
            ops=[{"op": "replace_step", "step": "templates", "document": scoped}],
        )
        assert "templates" in refused.message
        assert "Extra inputs" in refused.message
