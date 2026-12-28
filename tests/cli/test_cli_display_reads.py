"""A verb that shows the dataset reads an index changed outside the fence at once.

The tracks index here is tracked, and its file then holds bytes no generation record
names, as after an edit by an older toolkit. A display verb reads the file as it is.
A verb that plans work reads through the verified view, which waits for a record and
refuses with ``IndexGenerationStale`` once the visibility limit passes.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Final, NoReturn

import pytest
from typer.testing import CliRunner

from mosaic.agent.mcp.local import LocalBackend
from mosaic.agent.mcp.resources import RESOURCES
from mosaic.agent.mcp.spec import call_tool
from mosaic.cli import app
from mosaic.core.arenas import Arena, ArenaLayout, Rect
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.arena_index import arena_index_path
from mosaic.core.pipeline import graph
from mosaic.core.pipeline.graph import Recipe, run_pipeline
from mosaic.core.pipeline.generations import (
    GenerationBuild,
    IndexGenerationStale,
    generation_directory,
)
from mosaic.core.pipeline.index import feature_index_path, feature_run_root
from mosaic.core.pipeline.label_series import TAGS_SERIES
from mosaic.core.pipeline.label_series_index import series_index_path
from mosaic.core.pipeline.models import model_index_path, model_run_root
from mosaic.core.pipeline.refusal import REFUSED_EXIT_CODE
from mosaic.core.pipeline.tracks_index import tracks_index_path
from mosaic.core.pipeline.visibility import OS_VIEW, VISIBILITY_LIMIT_VARIABLE
from mosaic.core.recording import RecordingKey
from mosaic.core.regions import CircleShape, Roi
from tests.helpers import (
    MediaClip,
    RecordingStarter,
    SteppedClock,
    add_tracks_variant,
    commit_over,
    make_dataset,
    register_trained_model,
    replace_file,
    ring_system,
    scored_study,
    speed_recipe,
    speed_recipe_stepping,
    write_media_index,
)

VARIANT: Final = "convert-trex.0.2-1111111111"
REF: Final = f"tracks-variant/{VARIANT}"
STORAGE: Final = "speed-angvel__from__tracks"
MODEL_KIND: Final = "train-pose"
MODEL_RUN_ID: Final = "train-pose.0.1-0123456789"
LIMIT: Final = 60.0
FAST: Final = 30.0
"""The seconds within which a display verb answers, under a limit that is twice it."""
SHORT_LIMIT: Final = 1.0

runner = CliRunner()


@pytest.fixture(autouse=True)
def a_short_limit(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, str(LIMIT))
    yield


@pytest.fixture
def changed(tmp_path: Path) -> Dataset:
    """A dataset whose tracks index holds bytes that no generation record names."""
    ds = make_dataset(tmp_path / "ds")
    add_tracks_variant(ds, VARIANT, "seq_a", "seq_b", std_format="mosaic_v1")
    _commit_and_change(ds)
    return ds


def _commit_and_change(ds: Dataset, index: Path | None = None) -> None:
    index = tracks_index_path(ds) if index is None else index
    commit_over(
        OS_VIEW,
        ds.base_dir,
        index,
        lambda base: GenerationBuild(base.copy(), None),
        SteppedClock(),
    )
    assert generation_directory(ds.base_dir, index).is_dir()
    replace_file(index, index.read_bytes() + b"\n")


def _manifest(ds: Dataset) -> list[str]:
    return ["--manifest", str(ds.manifest_path)]


@pytest.mark.parametrize(
    "arguments",
    [
        ["inventory", "--json"],
        ["describe", "--json"],
        ["sequences", "--json"],
        ["preview", REF, "--entry", "seq_a", "--limit", "1", "--json"],
    ],
    ids=["inventory", "describe", "sequences", "preview"],
)
def test_a_display_verb_reads_the_changed_index_at_once(
    changed: Dataset, arguments: list[str]
) -> None:
    started = time.monotonic()

    result = runner.invoke(app, [*arguments, *_manifest(changed)])

    assert result.exit_code == 0, result.output
    assert result.exception is None
    assert time.monotonic() - started < FAST


def test_calibration_show_reads_the_changed_index_at_once(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    add_tracks_variant(ds, VARIANT, "seq_a", std_format="mosaic_v1")
    write_media_index(ds, [MediaClip(sequence="seq_a", camera="a")])
    _ = ds.set_calibration(ring_system("a"), [RecordingKey("", "seq_a")])
    _commit_and_change(ds)
    started = time.monotonic()

    result = runner.invoke(
        app, ["calibration", "show", "--recording", "seq_a", *_manifest(ds)]
    )

    assert result.exit_code == 0, result.output
    assert time.monotonic() - started < FAST


def test_the_inventory_lists_the_rows_of_the_changed_file(changed: Dataset) -> None:
    result = runner.invoke(app, ["inventory", "--json", *_manifest(changed)])

    assert result.exit_code == 0, result.output
    assert VARIANT in result.stdout


def test_a_planning_verb_refuses_the_same_index_after_the_wait(
    tmp_path: Path, changed: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, str(SHORT_LIMIT))
    recipe = tmp_path / "speed.recipe.json"
    _ = recipe.write_text(speed_recipe_stepping(2).model_dump_json())

    result = runner.invoke(
        app,
        ["pipeline", "plan", "--recipe", f"@{recipe}", *_manifest(changed), "--json"],
    )

    assert isinstance(result.exception, IndexGenerationStale)


def _backend(ds: Dataset) -> LocalBackend:
    return LocalBackend([ds.manifest_path], warm=False, start_driver=RecordingStarter())


def _uuid(ds: Dataset) -> str:
    uuid = ds.manifest.uuid
    assert uuid is not None
    return uuid


def _inventory_resource(backend: LocalBackend, uuid: str) -> str:
    (spec,) = [spec for spec in RESOURCES if spec.name == "inventory"]
    return spec.read(backend, {"id": uuid, "kind": "tracks-variant", "status": ""}).text


def test_the_tools_that_show_the_dataset_read_the_changed_index_at_once(
    changed: Dataset,
) -> None:
    uuid = _uuid(changed)
    backend = _backend(changed)
    started = time.monotonic()

    inventory = call_tool(
        backend,
        "get_inventory",
        {"dataset": uuid, "kinds": ["tracks-variant"], "status_not": []},
    )
    described = call_tool(backend, "describe_dataset", {"dataset": uuid})
    listed = call_tool(backend, "list_datasets", {})
    previewed = call_tool(
        backend,
        "preview_output",
        {"dataset": uuid, "ref": REF, "group": "", "sequence": "seq_a", "limit": 1},
    )
    resource = _inventory_resource(backend, uuid)

    assert VARIANT in json.dumps(inventory.model_dump(mode="json"))
    assert described.model_dump(mode="json")
    assert listed.model_dump(mode="json")["items"][0]["n_sequences"] == 2
    assert VARIANT in resource
    assert previewed.model_dump(mode="json")["rows"]
    assert time.monotonic() - started < FAST


def test_the_inventory_resource_reads_the_changed_index_before_any_tool_does(
    changed: Dataset,
) -> None:
    started = time.monotonic()

    resource = _inventory_resource(_backend(changed), _uuid(changed))

    assert VARIANT in resource
    assert time.monotonic() - started < FAST


def test_the_run_table_resource_reads_the_changed_feature_index_at_once(
    tmp_path: Path,
) -> None:
    ds, ref = scored_study(tmp_path / "ds")
    _commit_and_change(ds, feature_index_path(ds, ref.name))
    backend = _backend(ds)
    (spec,) = [spec for spec in RESOURCES if spec.name == "run-table"]
    started = time.monotonic()

    read = spec.read(
        backend,
        {
            "id": _uuid(ds),
            "kind": "feature",
            "name": ref.name,
            "run_id": ref.run_id,
            "table": "confusion.parquet",
            "limit": "2",
        },
    )

    assert "confusion.parquet" in read.text
    assert time.monotonic() - started < FAST


def test_a_planning_tool_after_a_display_tool_still_refuses_the_changed_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    add_tracks_variant(ds, VARIANT, "seq_a", "seq_b", std_format="mosaic_v1")
    _ = run_pipeline(ds, speed_recipe())
    _commit_and_change(ds, feature_index_path(ds, STORAGE))
    uuid = _uuid(ds)
    backend = _backend(ds)
    shown = call_tool(
        backend,
        "get_inventory",
        {"dataset": uuid, "kinds": ["feature"], "status_not": []},
    )
    _ = call_tool(backend, "describe_dataset", {"dataset": uuid})
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, str(SHORT_LIMIT))

    assert STORAGE in json.dumps(shown.model_dump(mode="json"))
    with pytest.raises(IndexGenerationStale):
        _ = call_tool(
            backend,
            "plan_recipe",
            {"dataset": uuid, "recipe": speed_recipe().model_dump(mode="json")},
        )


def test_the_sequence_tags_listing_reads_the_changed_series_index_at_once(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    write_media_index(ds, [MediaClip(group="g1", sequence="s1", filename="s1.mp4")])
    table = tmp_path / "tags.csv"
    _ = table.write_text("entry,site\ng1:s1,a\n", encoding="utf-8")
    imported = runner.invoke(
        app, ["sequence-tags", "import", str(table), *_manifest(ds)]
    )
    assert imported.exit_code == 0, imported.output
    _commit_and_change(ds, series_index_path(ds, TAGS_SERIES))
    started = time.monotonic()

    result = runner.invoke(app, ["sequence-tags", "list", "--json", *_manifest(ds)])

    assert result.exit_code == 0, result.output
    assert '"site"' in result.stdout
    assert time.monotonic() - started < FAST


def test_a_measuring_verb_refuses_the_same_index_after_the_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    add_tracks_variant(ds, VARIANT, "seq_a", "seq_b", std_format="mosaic_v1")
    done = run_pipeline(ds, speed_recipe())
    _commit_and_change(ds)
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, str(SHORT_LIMIT))

    result = runner.invoke(
        app,
        [
            "pipeline",
            "input-size",
            "--request",
            done.request_id,
            "--step",
            "speed",
            *_manifest(ds),
            "--json",
        ],
    )

    assert result.exit_code == REFUSED_EXIT_CODE, result.output
    refusal = json.loads(result.stdout)
    assert refusal["reason"] == "index_unverified"
    assert "--accept-current" in refusal["message"]


def _registered_model(ds: Dataset) -> None:
    run_root = model_run_root(ds, MODEL_KIND, MODEL_RUN_ID)
    run_root.mkdir(parents=True)
    weights = run_root / "best.pt"
    _ = weights.write_bytes(b"weights")
    register_trained_model(ds, MODEL_KIND, MODEL_RUN_ID, weights)


def test_the_model_provenance_reads_the_changed_model_index_at_once(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _registered_model(ds)
    _commit_and_change(ds, model_index_path(ds, MODEL_KIND))
    started = time.monotonic()

    result = runner.invoke(
        app, ["models", "provenance", MODEL_RUN_ID, "--json", *_manifest(ds)]
    )

    assert result.exit_code == 0, result.output
    assert MODEL_RUN_ID in result.stdout
    assert time.monotonic() - started < FAST


def test_the_params_resource_reads_a_sidecar_that_its_record_does_not_match_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, ref = scored_study(tmp_path / "ds")
    sidecar = feature_run_root(ds, ref.name, ref.run_id) / "params.json"
    recorded = sidecar.read_bytes()
    relative = sidecar.relative_to(ds.base_dir).as_posix()
    commit_over(
        OS_VIEW,
        ds.base_dir,
        feature_index_path(ds, ref.name),
        lambda base: GenerationBuild(base.copy(), None, sidecars={relative: recorded}),
        SteppedClock(),
    )
    replace_file(sidecar, recorded + b"\n")
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, str(SHORT_LIMIT))
    (spec,) = [spec for spec in RESOURCES if spec.name == "params"]

    read = spec.read(
        _backend(ds),
        {"id": _uuid(ds), "kind": "feature", "name": ref.name, "run_id": ref.run_id},
    )

    assert json.loads(read.text)["state"] == "present"


ROI_RECIPE: Final = Recipe.model_validate(
    {
        "schema_version": 1,
        "name": "roi",
        "steps": [
            {
                "id": "roi",
                "type": "feature",
                "feature": "roi-occupancy",
                "inputs": ["tracks"],
                "params": {
                    "rois": [
                        Roi(
                            name="center",
                            shape=CircleShape(cx=0.0, cy=0.0, r=0.5),
                            placement="arena",
                        ).model_dump(mode="json")
                    ],
                    "center_distance": True,
                },
            }
        ],
    }
)
"""One step that reads the arena layouts."""


def test_a_planning_tool_after_a_display_tool_refuses_a_changed_arenas_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    add_tracks_variant(ds, VARIANT, "seq_a", "seq_b", std_format="mosaic_v1")
    tank = ArenaLayout(
        width=400,
        height=300,
        arenas=(
            Arena(
                name="tank",
                region=Rect(x0=0, y0=0, x1=400, y1=300),
                boundary=CircleShape(cx=200.0, cy=150.0, r=100.0),
            ),
        ),
    )
    for sequence in ("seq_a", "seq_b"):
        _ = ds.set_arena_layout(tank, group="", sequence=sequence)
    _ = run_pipeline(ds, ROI_RECIPE)
    _commit_and_change(ds, arena_index_path(ds))
    uuid = _uuid(ds)
    backend = _backend(ds)
    shown = call_tool(
        backend,
        "get_inventory",
        {"dataset": uuid, "kinds": ["feature"], "status_not": []},
    )
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, str(SHORT_LIMIT))

    assert "roi-occupancy" in json.dumps(shown.model_dump(mode="json"))
    with pytest.raises(IndexGenerationStale):
        _ = call_tool(
            backend,
            "plan_recipe",
            {"dataset": uuid, "recipe": ROI_RECIPE.model_dump(mode="json")},
        )


def test_a_display_tool_does_not_wait_on_a_planning_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    add_tracks_variant(ds, VARIANT, "seq_a", std_format="mosaic_v1")
    uuid = _uuid(ds)
    backend = _backend(ds)
    planning = threading.Event()
    release = threading.Event()

    def blocked(*args: object, **kwargs: object) -> NoReturn:
        planning.set()
        _ = release.wait(FAST)
        raise RuntimeError("released")

    def plan() -> None:
        try:
            _ = call_tool(
                backend,
                "plan_recipe",
                {"dataset": uuid, "recipe": speed_recipe().model_dump(mode="json")},
            )
        except RuntimeError:
            pass

    monkeypatch.setattr(graph, "plan_with_cleanup", blocked)
    planner = threading.Thread(target=plan, daemon=True)
    planner.start()
    try:
        assert planning.wait(FAST)
        started = time.monotonic()
        _ = call_tool(
            backend,
            "get_inventory",
            {"dataset": uuid, "kinds": ["tracks-variant"], "status_not": []},
        )
        waited = time.monotonic() - started
    finally:
        release.set()
        planner.join(FAST)

    assert waited < FAST / 2
