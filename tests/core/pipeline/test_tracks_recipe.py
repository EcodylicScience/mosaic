"""Which variant is a repeat of another one, apart from the camera that each read.

A variant made before a run named its camera is tracked again by a run that names one.
That run may be of a later version of the op, which may record params that the first
version did not have.
"""

from __future__ import annotations

import pytest

from mosaic.core.narrowing import is_str_mapping
from mosaic.core.pipeline.tracks_identity import (
    TracksRecipe,
    recipe_without_camera,
    tracks_run_id,
)
from mosaic.core.pipeline.variant_sidecar import VariantSidecar
from tests.helpers import media_params, media_payload

_SETTINGS: dict[str, object] = {"model": "m", "threshold": 1}


def _recipe(payload: dict[str, object], version: str, op: str = "trex") -> TracksRecipe:
    sidecar = VariantSidecar(op=op, version=version, params=payload)
    recipe = recipe_without_camera(tracks_run_id(op, version, payload), sidecar)
    assert recipe is not None
    return recipe


def _inference(params: dict[str, object], **terms: object) -> dict[str, object]:
    return {"params": params, "model": "m", **terms}


def test_a_recipe_is_the_producer_its_version_and_every_term_but_the_camera() -> None:
    payload = {**_SETTINGS, "media": "v", "camera": "left"}

    recipe = _recipe(payload, "0.3")

    assert recipe == TracksRecipe("trex", "0.3", {**_SETTINGS, "media": "v"})


def test_a_run_id_that_names_no_version_has_no_recipe() -> None:
    sidecar = VariantSidecar(op="trex", version="0.3", params=_SETTINGS)

    assert recipe_without_camera("legacy", sidecar) is None


@pytest.mark.parametrize(
    ("version", "repeats"),
    [("0.9", True), ("0.10", True), ("1.0", True), ("0.8", False), ("0.1", False)],
)
def test_the_same_or_a_later_version_repeats_a_recipe(
    version: str, repeats: bool
) -> None:
    earlier = _recipe(_SETTINGS, "0.9")

    assert earlier.is_repeated_by(_recipe(_SETTINGS, version)) is repeats


def test_a_version_without_numbers_is_repeated_by_itself_alone() -> None:
    unnumbered = TracksRecipe("trex", "dev", _SETTINGS)
    numbered = TracksRecipe("trex", "0.1", _SETTINGS)

    assert unnumbered.is_repeated_by(unnumbered)
    assert not unnumbered.is_repeated_by(numbered)
    assert not numbered.is_repeated_by(unnumbered)


def test_another_producer_repeats_no_recipe() -> None:
    assert not _recipe(_SETTINGS, "0.1").is_repeated_by(
        _recipe(_SETTINGS, "0.2", op="sleap")
    )


@pytest.mark.parametrize(
    ("version", "repeats"), [("0.4", False), ("0.5", True)], ids=["same", "later"]
)
@pytest.mark.parametrize(
    ("earlier", "added"),
    [
        (_SETTINGS, {**_SETTINGS, "iou": 0.7}),
        (_inference({"conf": 1}), _inference({"conf": 1, "iou": 0.7})),
    ],
    ids=["tracker", "inference"],
)
def test_a_param_that_only_the_later_version_records_is_no_difference(
    earlier: dict[str, object],
    added: dict[str, object],
    version: str,
    repeats: bool,
) -> None:
    recipe = _recipe(earlier, "0.4")

    assert recipe.is_repeated_by(_recipe(added, version)) is repeats


@pytest.mark.parametrize(
    ("earlier", "later"),
    [
        ({**_SETTINGS, "dor": None}, _SETTINGS),
        ({**_SETTINGS, "dor": None}, {**_SETTINGS, "dor": 0.3}),
        (_inference({"conf": 1, "dor": None}), _inference({"conf": 1})),
        (_inference({"conf": 1}), _inference({"conf": 2})),
        (_inference({"conf": 1}), {**_inference({"conf": 1}), "model": "other"}),
        (_inference({"conf": 1}), {"model": "m", "conf": 1}),
        # The keys of one setting are that setting's value.
        ({"extra": {"a": 1}}, {"extra": {"a": 1, "b": 2}}),
    ],
    ids=[
        "removed",
        "changed",
        "removed-inference",
        "changed-inference",
        "model",
        "unwrapped",
        "keys-of-a-setting",
    ],
)
def test_a_param_that_the_earlier_version_records_is_to_be_recorded_alike(
    earlier: dict[str, object], later: dict[str, object]
) -> None:
    assert not _recipe(earlier, "0.4").is_repeated_by(_recipe(later, "0.5"))


@pytest.mark.parametrize("version", ["0.4", "0.5"], ids=["same", "later"])
@pytest.mark.parametrize("payload", [_SETTINGS, _inference({"conf": 1})])
def test_the_media_variant_is_compared_in_both_directions(
    payload: dict[str, object], version: str
) -> None:
    original = _recipe(payload, "0.4")
    derived = _recipe({**payload, "media": "a"}, "0.4")
    of_media = {**payload, "media": "a", "camera": "left"}

    assert derived.is_repeated_by(_recipe(of_media, version))
    assert not original.is_repeated_by(_recipe(of_media, version))
    assert not derived.is_repeated_by(_recipe(payload, version))
    assert not derived.is_repeated_by(_recipe({**payload, "media": "b"}, version))


# --- the inference ops from 0.4 to 0.5 ------------------------------------------


_ADDED = {
    "infer-pose": ("max_det", "agnostic_nms", "iou"),
    "infer-points": ("max_det", "agnostic_nms"),
}
"""The params that 0.5 of each op records and 0.4 did not."""


def _recorded_at_0_4(kind: str, **recorded: object) -> TracksRecipe:
    """Return the recipe of a default run at 0.4, which *recorded* over its params."""
    payload = media_payload(media_params(kind))
    params = payload["params"]
    assert is_str_mapping(params)
    kept = {name: value for name, value in params.items() if name not in _ADDED[kind]}
    assert len(params) - len(kept) == len(_ADDED[kind])
    return _recipe({**payload, "params": {**kept, **recorded}}, "0.4", kind)


def _tracked_at_0_5(kind: str, **changed: float) -> TracksRecipe:
    params = media_params(kind, {"camera": "left", **changed})
    return _recipe(media_payload(params), "0.5", kind)


def test_a_default_run_of_infer_pose_repeats_the_one_at_0_4() -> None:
    earlier = _recorded_at_0_4("infer-pose")

    assert earlier.is_repeated_by(_tracked_at_0_5("infer-pose"))


def test_a_default_run_of_infer_points_records_another_dor_than_at_0_4() -> None:
    """0.4 recorded ``dor`` 0.3 by default, and 0.5 records it unset."""
    earlier = _recorded_at_0_4("infer-points", dor=0.3)

    assert not earlier.is_repeated_by(_tracked_at_0_5("infer-points"))
    assert earlier.is_repeated_by(_tracked_at_0_5("infer-points", dor=0.3))
