"""Clocks built by a scan stay current across the transcode step of a recipe.

The videos are Motion JPEG, which a recipe transcodes before a step reads them. The
step is a test op that writes one tracks row per frame of the media that it reads,
and the feature below it joins the session time of its camera to those rows.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.json_value import JsonValue
from mosaic.core.params import Params
from mosaic.core.pipeline._utils import ResolvedScope
from mosaic.core.pipeline.clock_index import (
    clocks_compositions,
    read_entry_clocks,
)
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.graph import run_pipeline
from mosaic.core.pipeline.index import feature_index_path
from mosaic.core.pipeline.job import JobContext
from mosaic.core.pipeline.media_input import MediaInputParams
from mosaic.core.pipeline.ops import OPS, Op, OpIdentity
from mosaic.core.pipeline.tracks_identity import tracks_run_id, write_tracks_variant
from mosaic.core.pipeline.types import (
    DependencyLookup,
    Inputs,
    InputStream,
    TrackInput,
)
from tests.helpers import (
    add_tracks_table,
    clock_dataset,
    clock_files,
    declare_source,
    no_entry_lost,
    recipe_of,
    registered_features,
    write_mjpeg_avi,
)

REC: Entry = ("", "rec")
FRAMES = 20
RUNS: dict[str, str] = {"frames@a": "a", "frames@b": "b"}


class _FrameRowsParams(MediaInputParams):
    op_kind: ClassVar[str] = "frame-rows"


class _FrameRows(Op[_FrameRowsParams]):
    """Write one tracks row per frame of the media of the camera of its params."""

    kind = "frame-rows"
    category = "convert"
    domain = "tracking"
    writes_tracks = True
    scope_takes = "any"
    scope_camera = "refuses"
    scope_dependent = False
    per_entry = True
    Params = _FrameRowsParams

    def plan_identity(
        self,
        ds: Dataset,
        params: _FrameRowsParams,
        scope: ResolvedScope,
        *,
        require_data: bool = True,
    ) -> OpIdentity:
        variant = tracks_run_id(
            self.kind, self.version, params.identity_dump() | {"camera": params.camera}
        )
        return OpIdentity(run_id=variant, tracks_variant=variant)

    def run(
        self,
        ds: Dataset,
        params: _FrameRowsParams,
        scope: ResolvedScope,
        overwrite: bool,
        ctx: JobContext,
    ) -> str:
        identity = self.plan_identity(ds, params, scope)
        ctx.set_run_id(identity.run_id)
        _ = write_tracks_variant(
            ds.get_root("tracks"),
            identity.tracks_variant,
            self.kind,
            self.version,
            params.identity_dump() | {"camera": params.camera},
        )
        for group, sequence in sorted(scope.entries):
            media = ds.resolve_media(group, sequence, camera=params.camera or None)
            frames = sum(facts.frame_count for facts in media.facts)
            table = pd.DataFrame(
                {
                    "frame": np.arange(frames),
                    "time": np.arange(frames) / 10.0,
                    "id": 0,
                    "group": group,
                    "sequence": sequence,
                    "view": params.camera,
                }
            )
            add_tracks_table(ds, identity.tracks_variant, table, camera=params.camera)
        return identity.run_id


class _SessionTimes:
    """Join the session time of its camera's clock to each tracks row."""

    name = "test-session-times"
    version = "0.1"
    category = "per-frame"
    emits: EmitsLevel = "individual"
    parallelizable = False
    scope_dependent = False
    accepts_overlap = False
    consumed_roots: tuple[str, ...] = ("clocks",)

    class Inputs(Inputs[TrackInput]):
        pass

    class Params(Params):
        pass

    def __init__(
        self,
        inputs: _SessionTimes.Inputs | None = None,
        params: dict[str, object] | None = None,
    ) -> None:
        self.inputs = inputs or self.Inputs(("tracks",))
        self.params = self.Params.from_overrides(params)
        self.dataset: Dataset | None = None

    def bind_dataset(self, ds: Dataset) -> None:
        self.dataset = ds

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        return True

    def fit(self, inputs: InputStream) -> None:
        pass

    def save_state(self, run_root: Path) -> None:
        pass

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        assert self.dataset is not None
        if df.empty:
            return df
        camera = str(df["view"].iloc[0])
        clock = read_entry_clocks(self.dataset, [REC])[REC].require([camera])[camera]
        times = pd.Series(clock.session_time, index=clock.frame)
        return pd.DataFrame(
            {
                "frame": df["frame"],
                "id": df["id"],
                "session_time": times.loc[df["frame"]].to_numpy(),
            }
        )


@pytest.fixture
def stand_ins(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setitem(OPS, _FrameRows.kind, _FrameRows)
    with registered_features(_SessionTimes):
        yield


def test_a_recipe_transcodes_and_reads_the_clocks_of_the_scan(
    tmp_path: Path, stand_ins: None, requires_ffmpeg: None
) -> None:
    nas = tmp_path / "nas"
    for camera in "ab":
        write_mjpeg_avi(nas / f"rec_{camera}.avi", frames=FRAMES)
    ds = clock_dataset(tmp_path)
    ds.set_root("features", "features")
    declare_source(
        ds,
        nas,
        entry_pattern=r"(?P<sequence>rec)_(?P<camera>[ab])\.avi",
        clock={"kind": "rate_offset", "offset_s": {"a": 0.0, "b": 0.5}},
    )
    _ = ds.scan_media()
    written = clock_files(ds)
    before = clocks_compositions(ds, [REC])[REC]
    steps: list[dict[str, JsonValue]] = [
        {
            "id": "transcode",
            "type": "op",
            "kind": "transcode",
            "params": {"target": "analysis"},
        },
        {"id": "frames", "type": "op", "kind": "frame-rows", "after": ["transcode"]},
        {
            "id": "times",
            "type": "feature",
            "feature": _SessionTimes.name,
            "inputs": ["tracks"],
            "tracks": {"step": "frames"},
        },
    ]
    recipe = recipe_of(*steps)

    with no_entry_lost(ds):
        done = run_pipeline(ds, recipe)

    assert {step.step_id: step.state for step in done.outcomes} == {
        step_id: "ran"
        for step_id in ("transcode", "frames@a", "frames@b", "times@a", "times@b")
    }
    assert all(row["analysis_derivative_path"] for row in ds.read_media_index())
    assert clock_files(ds) == written
    index = pd.read_csv(
        feature_index_path(ds, f"{_SessionTimes.name}__from__tracks"),
        dtype=str,
        keep_default_na=False,
    )
    assert list(index["consumed_composition"]) == [before, before]
    outputs = sorted(
        pd.read_parquet(ds.resolve_path(path))["session_time"].iloc[0]
        for path in index["abs_path"]
    )
    assert outputs == [0.0, 0.5]

    again = run_pipeline(ds, recipe)

    assert {step.state for step in again.outcomes} == {"cached"}
