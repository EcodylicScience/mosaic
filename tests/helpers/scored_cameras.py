"""A labeled study whose entries were tracked from several cameras, and its recipe.

The labels name no camera, as a label file does not, and each camera's tracks are the
converted ones with noise of their own, so the answers of two cameras differ.
"""

from __future__ import annotations

import shutil
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

import numpy as np

from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.graph import Recipe
from tests.helpers.camera_plans import TREX_STEP_PARAMS, trex_step_variant
from tests.helpers.entry_rows import write_cameras
from tests.helpers.recipes import classifier_recipe
from tests.helpers.tracks import add_tracks_table, calms21_dataset

__all__ = [
    "SCORED_FRAMES",
    "scored_camera_recipe",
    "scored_camera_study",
    "with_fixed_camera",
]

SCORED_FRAMES: Final = 60
"""The frames of each entry of :func:`scored_camera_study`."""


def scored_camera_study(
    base: Path,
    cameras: Mapping[Entry, Sequence[str]],
    *,
    test_group: str = "test",
    held_out: Path | None = None,
) -> Dataset:
    """A study tracked by the first step of :func:`scored_camera_recipe`.

    Args:
        base: The directory of the study. A directory beside it holds the dataset that
            its tracks are converted in.
        cameras: The cameras of each entry. An entry of one camera has tracks that name
            none.
        test_group: The group whose role is ``test``.
        held_out: A directory that the file of each group other than ``train`` is
            written to in place of the study, which then holds the tracks of the tracker
            for these groups and no other data. No group then has a role.
    """
    files: dict[str, dict[str, dict[str, int]]] = {}
    for group, sequence in cameras:
        files.setdefault(group, {"a": {}})["a"][sequence] = SCORED_FRAMES
    source = calms21_dataset(
        base.with_name(f"{base.name}-converted"), files, seed=11, n_classes=2
    )
    _ = source.convert_all_tracks()
    if held_out is None:
        ds = calms21_dataset(base, files, seed=11, n_classes=2)
        ds.set_splits("test", [test_group])
    else:
        ds = calms21_dataset(base, {"train": files["train"]}, seed=11, n_classes=2)
        held_out.mkdir()
        for group in files.keys() - {"train"}:
            name = f"{group}.npy"
            _ = shutil.copy(source.base_dir / "raw" / name, held_out / name)
    write_cameras(ds, cameras)
    for entry, names in cameras.items():
        table = source.load_tracks(*entry)
        positions = [
            name for name in map(str, table) if name.startswith(("poseX", "poseY"))
        ]
        for camera in names if len(names) > 1 else [""]:
            noise = np.random.default_rng(zlib.crc32(camera.encode()))
            seen = table.copy()
            for name in positions:
                seen[name] += noise.normal(scale=20.0, size=len(table))
            add_tracks_table(
                ds,
                trex_step_variant(ds, entry, camera=camera),
                seen,
                std_format="mosaic_v1",
                carries_tracklets=True,
                camera=camera,
            )
    return ds


def scored_camera_recipe(*classifiers: str, camera: str = "") -> Recipe:
    """The recipe of :func:`classifier_recipe` over the tracks of a tracker.

    Args:
        classifiers: The ids of the classifier steps, one per seed.
        camera: The one camera that the tracker step reads, or ``""`` for a step that
            names none and that a plan expands.
    """
    tracker: dict[str, JsonValue] = {
        "id": "tracks",
        "type": "op",
        "kind": "trex",
        "params": {**TREX_STEP_PARAMS, **({"camera": camera} if camera else {})},
    }
    _, *steps = classifier_recipe(*classifiers).model_dump(mode="json")["steps"]
    return Recipe.model_validate({"name": "classified", "steps": [tracker, *steps]})


def with_fixed_camera(recipe: Recipe, classifier: str, camera: str) -> Recipe:
    """*recipe* and a second chain, over the tracks of *camera* alone.

    The steps of the second chain have the ids of the first with ``_<camera>`` added,
    and its classifier *classifier* has the seed of the first one of *recipe*.
    """
    renamed = {
        name: f"{name}_{camera}"
        for name in ("tracks", "heading", "pairs", "labeled", classifier)
    }

    def fixed(value: JsonValue) -> JsonValue:
        if isinstance(value, dict):
            return {
                key: renamed.get(item, item)
                if key in ("id", "step") and isinstance(item, str)
                else fixed(item)
                for key, item in value.items()
            }
        return [fixed(item) for item in value] if isinstance(value, list) else value

    of_camera = scored_camera_recipe(classifier, camera=camera)
    added = [
        fixed(step)
        for step in of_camera.model_dump(mode="json")["steps"]
        if step["id"] in renamed
    ]
    document = recipe.model_dump(mode="json")
    return Recipe.model_validate({**document, "steps": [*document["steps"], *added]})
