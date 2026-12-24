"""A plan reads the single-camera entries of a variant that reconcile keeps.

A tracker variant over an entry of several cameras and an entry of one stays at the id
of a run that names no camera, which is the id that a step with no camera plans.
"""

from __future__ import annotations

from pathlib import Path

from mosaic.core.pipeline.graph import Recipe, plan_pipeline
from mosaic.tracking import register_ops
from mosaic.tracking.trex.dataset_runs import TREX_TRACK_VERSION, trex_settings
from mosaic.tracking.trex.params import TrexParams
from tests.helpers import (
    MediaClip,
    PreCameraEntry,
    make_dataset,
    write_media_index,
    write_pre_camera_variant,
)

register_ops()


def test_a_step_with_no_camera_finds_the_lone_camera_entries_of_a_kept_variant(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    clips = [
        MediaClip(sequence=sequence, camera=camera, filename=f"{sequence}-{camera}.mp4")
        for sequence, camera in (
            ("multi", "left"),
            ("multi", "right"),
            ("solo", "left"),
        )
    ]
    write_media_index(ds, clips)
    old = write_pre_camera_variant(
        ds,
        "trex",
        [
            PreCameraEntry(
                sequence, video=ds.get_root("media_raw") / f"{sequence}-left.mp4"
            )
            for sequence in ("multi", "solo")
        ],
        settings=trex_settings(
            TrexParams(detect_type="background_subtraction"),
            detect_model_id=None,
            vi_model_id=None,
        ),
        version=TREX_TRACK_VERSION,
    )

    report = ds.reconcile(apply=True)

    (finding,) = [found for found in report.findings if found.key == "tracks"]
    assert (finding.old_address, finding.verdict) == (old, "identity_shift_recompute")
    recipe = Recipe.model_validate(
        {
            "steps": [
                {
                    "id": "trex",
                    "type": "op",
                    "kind": "trex",
                    "params": {"detect_type": "background_subtraction"},
                }
            ]
        }
    )
    step = plan_pipeline(ds, recipe, refuse=False).step("trex")
    assert step.tracks_variant == old
    assert ("", "solo") in step.coverage.covered
    assert ("", "solo") not in step.drift
