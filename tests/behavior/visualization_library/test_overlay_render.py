"""Tests that the overlay renderer actually draws, and for which tables.

Every guarantee this surface had was a pinned identifier: the crop features'
``run_id``s sit in the golden corpus, and nothing ever executed a render. That is
how the renderer came to draw a completely blank video for any tracker that
reports positions without keypoints -- T-Rex among them -- without a single test
going red.

Two levels, deliberately. The ``prepare_overlay`` -> ``draw_frame`` tests assert
on pixels drawn onto an in-memory frame, so a failure points at the drawing
decision rather than at a codec. The ``play_video`` tests then run the whole
chain -- imgstore decode, overlay, encode, read back -- because that is what a
user actually invokes, and because the parts either side of the drawing are
exactly where this surface had rotted.

The two scope refusals build a dataset for the same reason: refusing is the whole
point of them, and both raise before a frame is ever read.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from mosaic.behavior.visualization_library.data_loading import (
    drawn_label_values,
    load_tracks_and_labels,
    pick_label_column,
)
from mosaic.behavior.visualization_library.helpers import (
    ID_PALETTE,
    LABEL_PALETTE,
    UNLABELED_COLOR,
    color_for_id,
    color_for_label,
    label_renamer,
    label_slots,
)
from mosaic.behavior.visualization_library.overlay import (
    remap_overlay_labels,
    draw_frame,
    prepare_overlay,
)
from mosaic.behavior.visualization_library.overlay_feature import Overlay
from mosaic.behavior.visualization_library.playback import play_video
from mosaic.core.dataset import Dataset
from mosaic.core.media.video_io import open_frame_reader
from mosaic.core.pipeline.entry_cameras import CameraUnknown
from mosaic.core.pipeline.index import (
    feature_rows,
    feature_run_root,
)
from mosaic.core.pipeline.tracks_index import write_tracks_row
from mosaic.core.pipeline.types import Result
from tests.helpers import (
    MakeStore,
    add_feature_run,
    store_dataset,
    tracks_edge,
    write_run_params,
)

_FRAMES = 4
_SIZE = (64, 48)  # (width, height)

_NO_LABELS: dict[str, dict[str, object]] = {"per_id": {}, "per_pair": {}, "raw": {}}


def _tracks_frame(*, pose: bool) -> pd.DataFrame:
    """A minimal schema-shaped table, with or without keypoint columns.

    Without pose columns is the T-Rex shape: a centroid, and nothing to derive a
    bounding box from.
    """
    frame = np.arange(_FRAMES, dtype=np.int64)
    columns: dict[str, object] = {
        "frame": frame,
        "time": frame / 30.0,
        "id": np.zeros(_FRAMES, dtype=np.int64),
        "group": ["" for _ in frame],
        "sequence": ["seq" for _ in frame],
        "X": np.full(_FRAMES, 32.0),
        "Y": np.full(_FRAMES, 24.0),
    }
    if pose:
        columns["poseX0"] = np.full(_FRAMES, 30.0)
        columns["poseY0"] = np.full(_FRAMES, 22.0)
        columns["poseX1"] = np.full(_FRAMES, 34.0)
        columns["poseY1"] = np.full(_FRAMES, 26.0)
    return pd.DataFrame(columns)


def _drawn_pixels(*, pose: bool) -> int:
    """Draw frame 0 of a synthetic table onto a blank image; count marked pixels."""
    overlay = prepare_overlay(_tracks_frame(pose=pose), _NO_LABELS)
    blank = np.zeros((_SIZE[1], _SIZE[0], 3), dtype=np.uint8)
    drawn = draw_frame(blank, overlay["per_frame"][0], overlay["id_colors"])
    return int(np.count_nonzero(np.any(drawn != blank, axis=-1)))


def _changed_pixels(rendered: list[np.ndarray], source: list[np.ndarray]) -> int:
    """Pixels the overlay altered, summed over the frames the two share."""
    return sum(
        int(np.count_nonzero(np.any(a.astype(np.int16) != b.astype(np.int16), axis=-1)))
        for a, b in zip(rendered, source, strict=False)
    )


def test_a_pose_table_draws_on_the_frame() -> None:
    """The baseline: keypoints put marks on the frame."""
    assert _drawn_pixels(pose=True) > 0


def test_a_centroid_only_table_still_draws() -> None:
    """The regression this file exists for.

    A T-Rex table carries a centroid and no keypoints. The bounding box is
    derived from the pose extent, and the centroid was a label anchor and nothing
    else, so such a table drew nothing at all -- a blank video indistinguishable
    from a tracker that found nothing.
    """
    assert _drawn_pixels(pose=False) > 0, "a centroid-only table drew nothing"


def test_a_table_with_only_a_wcentroid_pair_draws_nothing() -> None:
    """The drawn position is ``X``/``Y``; ``X#wcentroid`` is not a fallback."""
    table = _tracks_frame(pose=False).rename(
        columns={"X": "X#wcentroid", "Y": "Y#wcentroid"}
    )

    overlay = prepare_overlay(table, _NO_LABELS)

    infos = [
        info
        for frame in overlay["per_frame"].values()
        for info in frame["ids"].values()
    ]
    assert all("centroid" not in info for info in infos)


def test_the_overlay_carries_a_centroid_when_there_is_no_pose() -> None:
    """The same defect one level down, where the cause is legible.

    Asserted separately from the pixels because this is the structure the drawing
    code branches on: no ``pose`` key, no ``bbox`` key, and a ``centroid`` that
    was extracted and then never drawn.
    """
    overlay = prepare_overlay(_tracks_frame(pose=False), _NO_LABELS)
    infos = [info for f in overlay["per_frame"].values() for info in f["ids"].values()]
    assert infos
    assert all("pose" not in info and "bbox" not in info for info in infos)
    assert all("centroid" in info for info in infos)


def test_text_labels_take_their_colors_from_a_digest_and_not_a_salted_hash() -> None:
    """A render must not change colors because the interpreter was restarted.

    The defect is invisible within any one process: ``hash()`` on a ``str`` is
    salted by ``PYTHONHASHSEED``, so a run agrees with itself and disagrees with
    the next. Recomputing the slot from ``hashlib`` catches a reversion without
    launching interpreters under different seeds: over this many values a salted
    hash would have to coincide with the digest on every one of them.
    """
    for value in ["a", "b", "id-7", "", *(f"label-{k}" for k in range(64))]:
        digest = hashlib.blake2b(str(value).encode(), digest_size=8).digest()
        slot = int.from_bytes(digest, "big")
        assert color_for_label(value) == LABEL_PALETTE[slot % len(LABEL_PALETTE)]
    for value in range(64):
        digest = hashlib.blake2b(str(value).encode(), digest_size=8).digest()
        slot = int.from_bytes(digest, "big")
        assert color_for_id(value) == ID_PALETTE[slot % len(ID_PALETTE)]


# --- scope refusals, which raise before a frame is read -------------------


def _add_variant(
    ds: Dataset,
    variant: str,
    *,
    pose: bool,
    table: pd.DataFrame | None = None,
    sequence: str = "seq",
) -> None:
    """Write one tracks variant for the *sequence* entry and register it.

    *table* replaces the default single-individual table.
    """
    out_dir = ds.get_root("tracks") / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{sequence}.parquet"
    table = _tracks_frame(pose=pose) if table is None else table
    table = table.assign(sequence=sequence)
    table.to_parquet(out_path)
    write_tracks_row(
        ds,
        run_id=variant,
        group="",
        sequence=sequence,
        out_path=out_path,
        producer=variant.split(".")[0],
        # What the TREx tracking root declares (`tracking_roots.py`), and what
        # this table actually is: pixels. It said `trex_v1` from before the
        # pixel-native conversion, which claims centimetres -- so the overlay's
        # units guard refused to draw a centroid it had been told was in cm.
        std_format="trex_v2",
        n_rows=len(table),
        carries_tracklets=None,
        camera="",
    )


def _store_dataset(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
    cameras: list[str],
) -> Dataset:
    """A dataset with one imgstore per named camera (``""`` for single-camera)."""
    return store_dataset(
        tmp_path,
        make_media_dataset,
        make_imgstore,
        cameras=cameras,
        name="seq",
        nframes=_FRAMES,
        chunksize=4,
        shape=(_SIZE[1], _SIZE[0], 3),
    )


def _rendered_and_source(
    ds: Dataset, out_path: Path, variant: str
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Render *variant* to ``out_path`` through ``play_video`` and read both back."""
    written = play_video(
        ds,
        "",
        "seq",
        feature_runs={},
        show_window=False,
        output_path=out_path,
        tracks_run_id=variant,
    )
    assert written is not None and written.is_file()
    with open_frame_reader(written, target="raw") as reader:
        rendered = [frame for _, frame in reader]
    with open_frame_reader(
        ds.resolve_media("", "seq").paths[0], target="raw"
    ) as reader:
        source = [frame for _, frame in reader]
    return rendered, source


def test_a_pose_table_renders_a_marked_video(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: Callable[..., tuple[Path, list[np.ndarray]]],
) -> None:
    """The whole chain: decode an imgstore, draw, encode, read the marks back."""
    pytest.importorskip("imgstore")
    ds = _store_dataset(tmp_path, make_media_dataset, make_imgstore, [""])
    _add_variant(ds, "ultralytics.8.4-aaaaaaaaaa", pose=True)

    rendered, source = _rendered_and_source(
        ds, tmp_path / "pose.mp4", "ultralytics.8.4-aaaaaaaaaa"
    )
    assert len(rendered) == _FRAMES
    assert _changed_pixels(rendered, source) > 0


def test_a_centroid_only_table_renders_a_marked_video(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: Callable[..., tuple[Path, list[np.ndarray]]],
) -> None:
    """The end-to-end form of the regression: T-Rex output must be visible.

    The unit test above pins the drawing decision; this pins that the decision
    survives a real render, which is the thing a user looks at.
    """
    pytest.importorskip("imgstore")
    ds = _store_dataset(tmp_path, make_media_dataset, make_imgstore, [""])
    _add_variant(ds, "trex.0.1-bbbbbbbbbb", pose=False)

    rendered, source = _rendered_and_source(
        ds, tmp_path / "centroid.mp4", "trex.0.1-bbbbbbbbbb"
    )
    assert len(rendered) == _FRAMES
    assert _changed_pixels(rendered, source) > 0, (
        "a centroid-only table rendered an unmarked video"
    )


def test_two_tracks_variants_must_be_named(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: Callable[..., tuple[Path, list[np.ndarray]]],
) -> None:
    """A dataset tracked by two tools is exactly when you want to look at it."""
    pytest.importorskip("imgstore")
    ds = _store_dataset(tmp_path, make_media_dataset, make_imgstore, [""])
    _add_variant(ds, "ultralytics.8.4-aaaaaaaaaa", pose=True)
    _add_variant(ds, "trex.0.1-bbbbbbbbbb", pose=False)

    with pytest.raises(ValueError, match="2 variants"):
        play_video(
            ds,
            "",
            "seq",
            feature_runs={},
            show_window=False,
            output_path=tmp_path / "out.mp4",
        )


def test_a_multicamera_sequence_must_name_a_camera(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: Callable[..., tuple[Path, list[np.ndarray]]],
) -> None:
    """Two synced cameras are one sequence; a table that records none is refused."""
    pytest.importorskip("imgstore")

    ds = _store_dataset(tmp_path, make_media_dataset, make_imgstore, ["CAMA", "CAMB"])
    _add_variant(ds, "ultralytics.8.4-aaaaaaaaaa", pose=True)

    with pytest.raises(CameraUnknown, match="camera"):
        play_video(
            ds,
            "",
            "seq",
            feature_runs={},
            show_window=False,
            output_path=tmp_path / "out.mp4",
            tracks_run_id="ultralytics.8.4-aaaaaaaaaa",
        )


# --- the same render, as a step a graph can end on -----------------------------


def _feature_dataset(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: Callable[..., tuple[Path, list[np.ndarray]]],
) -> Dataset:
    """A store-backed dataset that can also hold a feature run.

    The media factory declares the roots a *render* needs. A render that is a
    feature also writes into `features/`, so that root is added here rather than
    widened onto every media test.
    """
    ds = _store_dataset(tmp_path, make_media_dataset, make_imgstore, [""])
    ds.roots["features"] = str(Path(ds.base_dir) / "features")
    ds.ensure_roots()
    ds.save()
    return ds


def test_the_overlay_feature_writes_a_marked_video_into_its_run_root(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: Callable[..., tuple[Path, list[np.ndarray]]],
) -> None:
    """Rendering has an identity now, so a graph can end on the deliverable.

    Every real workflow used to stop one step short of the artifact a biologist
    looks at: the pipeline produced a table and somebody opened a notebook. The
    video is addressed by ``run_id`` like everything else, which is what makes it
    cacheable, plannable, and something a queue can be asked for.
    """
    pytest.importorskip("imgstore")
    from mosaic.behavior.visualization_library import Overlay
    from mosaic.core.pipeline.index import feature_run_root
    from mosaic.core.pipeline.run import run_feature

    ds = _feature_dataset(tmp_path, make_media_dataset, make_imgstore)
    variant = "trex.0.1-bbbbbbbbbb"
    _add_variant(ds, variant, pose=False)

    result = run_feature(
        ds, Overlay(params={"labels": None}), tracks_run_id=variant, track=False
    )

    run_root = feature_run_root(ds, "overlay__from__tracks", result.run_id)
    written = run_root / "seq.mp4"
    assert written.is_file(), sorted(p.name for p in run_root.iterdir())
    with open_frame_reader(written, target="raw") as reader:
        rendered = [frame for _, frame in reader]
    with open_frame_reader(
        ds.resolve_media("", "seq").paths[0], target="raw"
    ) as reader:
        source = [frame for _, frame in reader]
    assert _changed_pixels(rendered, source) > 0


def test_the_overlay_feature_is_a_cache_hit_the_second_time(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: Callable[..., tuple[Path, list[np.ndarray]]],
) -> None:
    """Same tracks, same params, same identifier -- and so no second encode."""
    pytest.importorskip("imgstore")
    from mosaic.behavior.visualization_library import Overlay
    from mosaic.core.pipeline.run import run_feature

    ds = _feature_dataset(tmp_path, make_media_dataset, make_imgstore)
    variant = "trex.0.1-bbbbbbbbbb"
    _add_variant(ds, variant, pose=False)

    first = run_feature(
        ds, Overlay(params={"labels": None}), tracks_run_id=variant, track=False
    )
    again = run_feature(
        ds, Overlay(params={"labels": None}), tracks_run_id=variant, track=False
    )

    assert again.run_id == first.run_id


def test_a_changed_drawing_is_a_different_artifact(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: Callable[..., tuple[Path, list[np.ndarray]]],
) -> None:
    """Every params field changes the pixels, so every one is in the identity.

    Without that a re-render under different settings would overwrite the first
    at the same address, and nothing on disk would record which one is there.
    """
    pytest.importorskip("imgstore")
    from mosaic.behavior.visualization_library import Overlay
    from mosaic.core.pipeline.run import run_feature

    ds = _feature_dataset(tmp_path, make_media_dataset, make_imgstore)
    variant = "trex.0.1-bbbbbbbbbb"
    _add_variant(ds, variant, pose=False)

    plain = run_feature(
        ds, Overlay(params={"labels": None}), tracks_run_id=variant, track=False
    )
    boxless = run_feature(
        ds,
        Overlay(params={"labels": None, "show_individual_bboxes": False}),
        tracks_run_id=variant,
        track=False,
    )

    assert boxless.run_id != plain.run_id


# --- pair boxes drawn from a pair-level result ------------------------------

_PAIR_STORAGE = "pair-labels"
_PAIR_RUN = "0.1-aaaaaaaaaa"
_PAIR_LABELS = ("attack", "attack", "rest", "rest")
"""The label of the pair on each of the four frames."""


def _two_id_tracks() -> pd.DataFrame:
    """Two individuals with a keypoint box each, a clear gap apart."""
    frame = np.arange(_FRAMES, dtype=np.int64)
    blocks: list[pd.DataFrame] = []
    for ident, (x, y) in enumerate(((12.0, 12.0), (48.0, 34.0))):
        blocks.append(
            pd.DataFrame(
                {
                    "frame": frame,
                    "time": frame / 30.0,
                    "id": np.full(_FRAMES, ident, dtype=np.int64),
                    "group": ["" for _ in frame],
                    "sequence": ["seq" for _ in frame],
                    "X": np.full(_FRAMES, x),
                    "Y": np.full(_FRAMES, y),
                    "poseX0": np.full(_FRAMES, x - 3.0),
                    "poseY0": np.full(_FRAMES, y - 3.0),
                    "poseX1": np.full(_FRAMES, x + 3.0),
                    "poseY1": np.full(_FRAMES, y + 3.0),
                }
            )
        )
    return pd.concat(blocks, ignore_index=True)


def _add_pair_labels(ds: Dataset, variant: str) -> Result[str]:
    """Record a finished pair-level run that read the tracks *variant*.

    One row per ordered pair and frame, shaped like a pair classifier's
    predictions: the identity columns, a ``prob_`` column per class and
    ``predicted_label``, which holds the label of ``_PAIR_LABELS`` on each frame.
    """
    run_root = add_feature_run(ds, _PAIR_STORAGE, _PAIR_RUN, entries=[("", "seq")])
    write_run_params(
        run_root, {"_inputs": ["tracks"], "_resolved": [tracks_edge(variant)]}
    )
    frame = np.arange(_FRAMES, dtype=np.int64)
    attacking = np.array([label == "attack" for label in _PAIR_LABELS], dtype=float)
    rows = pd.concat(
        [
            pd.DataFrame(
                {
                    "frame": frame,
                    "group": ["" for _ in frame],
                    "id1": np.full(_FRAMES, focal, dtype=np.int64),
                    "id2": np.full(_FRAMES, other, dtype=np.int64),
                    "perspective": np.full(_FRAMES, perspective, dtype=np.int64),
                    "sequence": ["seq" for _ in frame],
                    "time": frame / 30.0,
                    "prob_attack": attacking,
                    "prob_rest": 1.0 - attacking,
                    "predicted_label": list(_PAIR_LABELS),
                }
            )
            for perspective, (focal, other) in enumerate(((0, 1), (1, 0)))
        ],
        ignore_index=True,
    )
    rows.to_parquet(run_root / "seq.parquet")
    return Result(feature=_PAIR_STORAGE, run_id=_PAIR_RUN)


def test_the_drawn_column_of_a_classifier_result_is_its_predicted_label() -> None:
    """The columns a pair classifier writes: sorted identity, ``prob_``, label."""
    frame = pd.DataFrame(
        {
            "frame": [0],
            "group": [""],
            "id1": [0],
            "id2": [1],
            "perspective": [0],
            "sequence": ["seq"],
            "time": [0.0],
            "prob_attack": [0.9],
            "prob_rest": [0.1],
            "predicted_label": ["attack"],
        }
    )

    assert pick_label_column(frame) == "predicted_label"
    assert pick_label_column(frame.drop(columns="time")) == "predicted_label"


def _frame_of(*columns: str) -> pd.DataFrame:
    """An empty table with *columns* in the order given."""
    return pd.DataFrame({name: [] for name in columns})


_XGBOOST = (
    "frame",
    "group",
    "id",
    "sequence",
    "time",
    "prob_attack",
    "prob_rest",
    "predicted_label",
)


def test_the_drawn_column_of_an_individual_classifier_is_its_predicted_label() -> None:
    """The ``xgboost`` shape: sorted identity, ``time`` last of it, then the labels."""
    assert pick_label_column(_frame_of(*_XGBOOST)) == "predicted_label"
    without_time = [name for name in _XGBOOST if name != "time"]
    assert pick_label_column(_frame_of(*without_time)) == "predicted_label"


def test_the_drawn_column_of_a_feral_result_is_its_predicted_label() -> None:
    """``feral`` writes ``interaction_id`` before its probabilities on pair input."""
    individual = _frame_of(
        "frame", "id", "prob_a", "prob_b", "predicted_label", "group", "sequence"
    )
    pair = _frame_of(
        "frame",
        "id1",
        "id2",
        "perspective",
        "interaction_id",
        "prob_a",
        "prob_b",
        "predicted_label",
        "group",
        "sequence",
    )
    assert pick_label_column(individual) == "predicted_label"
    assert pick_label_column(pair) == "predicted_label"


def test_the_drawn_column_of_a_syllable_model_is_syllable() -> None:
    """``arhmm`` writes ``id`` after ``syllable``'s neighbors, and ``id`` is skipped."""
    arhmm = _frame_of("frame", "id", "syllable", "group", "sequence")
    kpms = _frame_of("frame", "syllable", "id", "group", "sequence")
    assert pick_label_column(arhmm) == "syllable"
    assert pick_label_column(kpms) == "syllable"


def test_a_frame_of_identity_time_and_probabilities_has_no_drawn_column() -> None:
    frame = _frame_of(
        "frame", "group", "id", "sequence", "time", "entity_level", "prob_a", "prob_b"
    )
    assert pick_label_column(frame) is None


def test_the_fallback_column_skips_identity_time_and_probabilities() -> None:
    frame = _frame_of(
        "frame", "group", "id1", "id2", "sequence", "time", "prob_a", "score"
    )
    assert pick_label_column(frame) == "score"


def test_the_series_of_a_classifier_result_hold_its_predicted_labels(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: Callable[..., tuple[Path, list[np.ndarray]]],
) -> None:
    """Each individual's drawn series are the classifier's ``predicted_label`` values."""
    pytest.importorskip("imgstore")
    ds = _feature_dataset(tmp_path, make_media_dataset, make_imgstore)
    variant = "ultralytics.8.4-aaaaaaaaaa"
    _add_variant(ds, variant, pose=True, table=_two_id_tracks())
    run_root = add_feature_run(ds, "classifier", _PAIR_RUN, entries=[("", "seq")])
    frame = np.arange(_FRAMES, dtype=np.int64)
    rows = pd.concat(
        [
            pd.DataFrame(
                {
                    "frame": frame,
                    "group": ["" for _ in frame],
                    "id": np.full(_FRAMES, ident, dtype=np.int64),
                    "sequence": ["seq" for _ in frame],
                    "time": frame / 30.0,
                    "prob_a": np.full(_FRAMES, 0.25),
                    "prob_b": np.full(_FRAMES, 0.75),
                    "predicted_label": [f"{name}-{k}" for k in frame],
                }
            )
            for ident, name in ((0, "walk"), (1, "rest"))
        ],
        ignore_index=True,
    )
    rows.to_parquet(run_root / "seq.parquet")

    _, labels = load_tracks_and_labels(
        ds, "", "seq", {"classifier": _PAIR_RUN}, tracks_run_id=variant
    )

    per_id = labels["per_id"]["classifier"]
    assert list(per_id[0]) == ["walk-0", "walk-1", "walk-2", "walk-3"]
    assert list(per_id[1]) == ["rest-0", "rest-1", "rest-2", "rest-3"]


def _render_pair_boxes(
    ds: Dataset,
    inputs: Overlay.Inputs,
    behaviors: list[str],
    *,
    tracks_run_id: str | None,
) -> tuple[list[np.ndarray], pd.DataFrame]:
    """Run the overlay and read back its frames and its one-row table."""
    from mosaic.core.pipeline.run import run_feature

    result = run_feature(
        ds,
        Overlay(
            inputs,
            params={
                "labels": None,
                "show_individual_bboxes": False,
                "pair_box_feature": _PAIR_STORAGE,
                "pair_box_behaviors": behaviors,
            },
        ),
        tracks_run_id=tracks_run_id,
        track=False,
    )
    assert result.run_id is not None
    run_root = feature_run_root(ds, result.feature, result.run_id)
    with open_frame_reader(run_root / "seq.mp4", target="raw") as reader:
        frames = [frame for _, frame in reader]
    table = feature_rows(ds, result.feature, run_id=result.run_id)
    return frames, pd.read_parquet(ds.resolve_path(table.iloc[0]["abs_path"]))


def _union_box_frames(rendered: list[np.ndarray], bare: list[np.ndarray]) -> list[int]:
    """The frames on which *rendered* differs from the render without a pair box.

    The encoder is lossy and predicts a frame from the one before, so a mark on
    one frame leaves faint differences on the next. Only a difference that no
    rounding explains counts, and a box edge has many such pixels.
    """
    marked = 10
    return [
        index
        for index, (a, b) in enumerate(zip(rendered, bare, strict=True))
        if int(
            np.count_nonzero(
                np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=-1) > 64
            )
        )
        >= marked
    ]


def test_an_overlay_reading_the_tracks_draws_pair_boxes_from_a_pair_result(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: Callable[..., tuple[Path, list[np.ndarray]]],
) -> None:
    """A classifier's pair predictions draw a union box beside the tracks.

    The pair-level input comes first, so each individual input is widened onto
    its rows. The union box appears on the frames the pair is labeled with a
    behavior of ``pair_box_behaviors`` and on no other, and the one-row table
    counts the tracks' two individuals.
    """
    pytest.importorskip("imgstore")
    ds = _feature_dataset(tmp_path, make_media_dataset, make_imgstore)
    variant = "ultralytics.8.4-aaaaaaaaaa"
    _add_variant(ds, variant, pose=True, table=_two_id_tracks())
    pairs = _add_pair_labels(ds, variant)
    inputs = Overlay.Inputs((pairs, "tracks"))

    drawn, table = _render_pair_boxes(ds, inputs, ["attack"], tracks_run_id=variant)
    bare, _ = _render_pair_boxes(ds, inputs, ["nothing"], tracks_run_id=variant)

    assert _union_box_frames(drawn, bare) == [0, 1]
    assert int(table.iloc[0]["n_ids"]) == 2
    assert int(table.iloc[0]["n_frames"]) == _FRAMES


def test_an_overlay_of_a_pair_result_alone_counts_the_tracks_individuals(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: Callable[..., tuple[Path, list[np.ndarray]]],
) -> None:
    """The pair table has no ``id`` column, so the count comes from the tracks."""
    pytest.importorskip("imgstore")
    ds = _feature_dataset(tmp_path, make_media_dataset, make_imgstore)
    variant = "ultralytics.8.4-aaaaaaaaaa"
    _add_variant(ds, variant, pose=True, table=_two_id_tracks())
    pairs = _add_pair_labels(ds, variant)

    _, table = _render_pair_boxes(
        ds, Overlay.Inputs((pairs,)), ["attack"], tracks_run_id=variant
    )

    assert int(table.iloc[0]["n_ids"]) == 2


def test_an_overlay_draws_the_tracks_variant_its_result_read(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: Callable[..., tuple[Path, list[np.ndarray]]],
) -> None:
    """Two variants in the dataset, and no tracks input to name either.

    The pair result read the first. The overlay draws that one, where it used to
    refuse the entry for holding two.
    """
    pytest.importorskip("imgstore")
    ds = _feature_dataset(tmp_path, make_media_dataset, make_imgstore)
    read = "ultralytics.8.4-aaaaaaaaaa"
    _add_variant(ds, read, pose=True, table=_two_id_tracks())
    _add_variant(ds, "trex.0.1-bbbbbbbbbb", pose=False)
    pairs = _add_pair_labels(ds, read)

    drawn, table = _render_pair_boxes(
        ds, Overlay.Inputs((pairs,)), ["attack"], tracks_run_id=None
    )
    bare, _ = _render_pair_boxes(
        ds, Overlay.Inputs((pairs,)), ["nothing"], tracks_run_id=None
    )

    assert int(table.iloc[0]["n_ids"]) == 2
    assert _union_box_frames(drawn, bare) == [0, 1]


# =============================================================================
# Renaming labels
# =============================================================================


_LabelsMap = dict[str, object]
_IdInfo = dict[str, _LabelsMap]
_FrameData = dict[str, dict[int, _IdInfo]]
_OverlayDict = dict[str, dict[int, _FrameData]]


def _labelled_overlay(label_value: object) -> _OverlayDict:
    """An overlay holding one label under the feature name ``behavior``."""
    return {"per_frame": {0: {"ids": {1: {"labels": {"behavior": label_value}}}}}}


def _renamed(overlay: _OverlayDict) -> object:
    return overlay["per_frame"][0]["ids"][1]["labels"]["behavior"]


def test_a_string_keyed_map_renames_a_numeric_label() -> None:
    """The shape ``Params`` can express has to reach a numeric label.

    ``Overlay.Params.label_maps`` is ``dict[str, dict[str, str]]`` because a
    params model round-trips through JSON, where an object key is a string. The
    label it renames comes from whichever column ``pick_label_column`` picks,
    and ``label_id``, ``prediction``, ``cluster`` and ``state`` all hold
    integers. Comparing the two directly matched nothing, so a declared map
    renamed nothing and raised nothing.
    """
    params = Overlay.Params(label_maps={"behavior": {"0": "attack", "1": "rest"}})
    overlay = _labelled_overlay(0)
    remap_overlay_labels(overlay, dict(params.label_maps))
    assert _renamed(overlay) == "attack"


def test_an_integer_keyed_map_still_renames() -> None:
    """``play_video`` takes ``dict[Any, Any]`` and its callers pass integers."""
    overlay = _labelled_overlay(0)
    remap_overlay_labels(overlay, {"behavior": {0: "attack"}})
    assert _renamed(overlay) == "attack"


def test_a_label_matching_no_key_is_left_alone() -> None:
    overlay = _labelled_overlay(7)
    remap_overlay_labels(overlay, {"behavior": {"0": "attack"}})
    assert _renamed(overlay) == 7


def test_the_lookup_renames_a_numeric_label_series() -> None:
    """The rule ``build_overlay`` applies to a loaded label series.

    That stage renamed with ``series.map(mapping).fillna(series)``, which
    restored every value the string keys failed to match. A declared map left
    the series exactly as it found it and reported nothing.
    """
    series = pd.Series([0, 1, 7], index=[0, 1, 2])
    mapping: Mapping[object, object] = {"0": "attack", "1": "rest"}
    renamed = series.map(label_renamer(mapping))
    assert list(renamed) == ["attack", "rest", 7]


def test_an_unhashable_label_is_left_alone() -> None:
    """A pair feature collects several labels for one id, and a list keys nothing."""
    overlay = _labelled_overlay(["attack", "rest"])
    remap_overlay_labels(overlay, {"behavior": {"0": "x"}})
    assert _renamed(overlay) == ["attack", "rest"]


# =============================================================================
# Label colors
# =============================================================================

_COLOR_FRAME_SIZE = (96, 96)


def _color_labels(
    values: dict[int, list[object]], feature: str = "clusters"
) -> dict[str, Any]:
    """Per-individual label series of one feature, one value per frame."""
    index = list(range(_FRAMES))
    return {
        "per_id": {
            feature: {
                ident: pd.Series(series, index=index)
                for ident, series in values.items()
            }
        },
        "per_pair": {},
        "raw": {},
    }


def _pixels_of(color: tuple[int, int, int], image: np.ndarray) -> int:
    """How many pixels of *image* are exactly *color*."""
    return int(np.count_nonzero(np.all(image == np.array(color, dtype=np.uint8), -1)))


def _drawn_on_black(overlay: dict[str, Any], frame: int = 0) -> np.ndarray:
    blank = np.zeros((*_COLOR_FRAME_SIZE[::-1], 3), dtype=np.uint8)
    return draw_frame(
        blank,
        overlay["per_frame"][frame],
        overlay["id_colors"],
        color_feature=overlay["color_feature"],
        color_mode=overlay["color_mode"],
    )


def test_the_label_palette_holds_at_least_twenty_colors() -> None:
    assert len(set(LABEL_PALETTE)) >= 20


def test_neither_palette_holds_the_unlabeled_color() -> None:
    assert UNLABELED_COLOR not in LABEL_PALETTE
    assert UNLABELED_COLOR not in ID_PALETTE


def test_labels_zero_to_fourteen_take_distinct_colors() -> None:
    colors = {color_for_label(value) for value in range(15)}
    assert len(colors) == 15
    assert {color_for_label(float(value)) for value in range(15)} == colors


def test_a_label_keeps_one_color_in_entries_with_different_label_sets() -> None:
    """Both entries rank the values of the whole run, so ``"walk"`` agrees."""
    run_values = ["attack", "rest", "walk"]
    first = prepare_overlay(
        _two_id_tracks(),
        _color_labels({0: ["walk"] * _FRAMES, 1: ["rest"] * _FRAMES}),
        color_by="clusters",
        label_values=run_values,
    )
    second = prepare_overlay(
        _two_id_tracks(),
        _color_labels({0: ["attack"] * _FRAMES, 1: ["walk"] * _FRAMES}),
        color_by="clusters",
        label_values=run_values,
    )

    walk_in_first = first["per_frame"][0]["ids"][0]["color"]
    walk_in_second = second["per_frame"][0]["ids"][1]["color"]
    assert walk_in_first == walk_in_second
    assert first["per_frame"][0]["ids"][1]["color"] != walk_in_first
    assert second["per_frame"][0]["ids"][0]["color"] != walk_in_second


def test_text_labels_are_ranked_among_the_sorted_distinct_values() -> None:
    slots = label_slots(["walk", "attack", "rest", "attack"])
    assert slots == {"attack": 0, "rest": 1, "walk": 2}


def test_integer_labels_inside_the_palette_take_their_own_slot() -> None:
    assert label_slots([3, 1, 14.0]) == {1: 1, 3: 3, 14: 14}


def test_integer_labels_beyond_the_palette_are_ranked() -> None:
    far = len(LABEL_PALETTE) + 5
    assert label_slots([far, 2]) == {2: 0, far: 1}


def test_more_values_than_colors_warns_with_both_counts() -> None:
    values = [f"state-{k:02d}" for k in range(len(LABEL_PALETTE) + 3)]
    with pytest.warns(UserWarning) as caught:
        label_slots(values)
    message = str(caught[0].message)
    assert str(len(values)) in message
    assert str(len(LABEL_PALETTE)) in message


def test_a_palette_color_reaches_the_frame_as_its_bgr_values() -> None:
    """Colors are drawn into BGR frames, so no channel order is converted later."""
    overlay = prepare_overlay(
        _two_id_tracks(),
        _color_labels({0: [2] * _FRAMES, 1: [5] * _FRAMES}),
        color_by="clusters",
    )

    drawn = _drawn_on_black(overlay)

    assert _pixels_of(LABEL_PALETTE[2], drawn) > 0
    assert _pixels_of(LABEL_PALETTE[5], drawn) > 0


def test_an_id_color_reaches_the_frame_as_its_bgr_values() -> None:
    overlay = prepare_overlay(_two_id_tracks(), _NO_LABELS)

    drawn = _drawn_on_black(overlay)

    assert _pixels_of(color_for_id(0), drawn) > 0
    assert _pixels_of(color_for_id(1), drawn) > 0


def test_an_unlabeled_individual_is_gray_under_color_by_and_id_colored_without() -> (
    None
):
    labels = _color_labels({0: [2] * _FRAMES})

    colored = prepare_overlay(_two_id_tracks(), labels, color_by="clusters")
    plain = prepare_overlay(_two_id_tracks(), labels)

    ids = colored["per_frame"][0]["ids"]
    assert ids[0]["color"] == color_for_label(2)
    assert ids[1]["color"] == UNLABELED_COLOR
    assert _pixels_of(UNLABELED_COLOR, _drawn_on_black(colored)) > 0
    assert plain["per_frame"][0]["ids"][1]["color"] == color_for_id(1)


def test_the_drawn_label_values_of_a_run_span_its_index_rows(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: Callable[..., tuple[Path, list[np.ndarray]]],
) -> None:
    pytest.importorskip("imgstore")
    ds = _feature_dataset(tmp_path, make_media_dataset, make_imgstore)
    _add_classifier_run(
        ds, {"seq": ["walk", "rest"], "other": ["attack", "walk"]}, ident=0
    )

    values = drawn_label_values(ds, "classifier", _PAIR_RUN)

    assert sorted(values) == ["attack", "rest", "walk"]


def test_the_drawn_label_values_of_the_latest_run_are_read_without_a_run_id(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: Callable[..., tuple[Path, list[np.ndarray]]],
) -> None:
    pytest.importorskip("imgstore")
    ds = _feature_dataset(tmp_path, make_media_dataset, make_imgstore)
    _add_classifier_run(ds, {"seq": ["walk", "rest"]}, ident=0)

    assert sorted(drawn_label_values(ds, "classifier", None)) == ["rest", "walk"]


def test_the_drawn_label_values_are_renamed(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: Callable[..., tuple[Path, list[np.ndarray]]],
) -> None:
    pytest.importorskip("imgstore")
    ds = _feature_dataset(tmp_path, make_media_dataset, make_imgstore)
    _add_classifier_run(ds, {"seq": ["walk", "rest"]}, ident=0)

    values = drawn_label_values(
        ds, "classifier", _PAIR_RUN, rename=label_renamer({"walk": "go"})
    )

    assert sorted(values) == ["go", "rest"]


def _add_classifier_run(
    ds: Dataset, labels: dict[str, list[str]], *, ident: int, variant: str | None = None
) -> Result[str]:
    """Record a finished individual-level run, one table per sequence of *labels*.

    Each table holds two frames of one individual labeled with the sequence's
    values. With *variant*, the run records the tracks variant it read.
    """
    run_root = add_feature_run(
        ds, "classifier", _PAIR_RUN, entries=[("", sequence) for sequence in labels]
    )
    if variant is not None:
        write_run_params(
            run_root, {"_inputs": ["tracks"], "_resolved": [tracks_edge(variant)]}
        )
    for sequence, values in labels.items():
        pd.DataFrame(
            {
                "frame": list(range(len(values))),
                "group": [""] * len(values),
                "id": [ident] * len(values),
                "sequence": [sequence] * len(values),
                "prob_a": [0.5] * len(values),
                "predicted_label": values,
            }
        ).to_parquet(run_root / f"{sequence}.parquet")
    return Result(feature="classifier", run_id=_PAIR_RUN)


def test_a_pair_series_is_renamed_by_label_maps() -> None:
    """A pair-level input draws the names its ``label_maps`` entry gives."""
    from mosaic.behavior.visualization_library.playback import rename_labels

    series = pd.Series(["walk", "rest"], index=[0, 1])
    labels: dict[str, Any] = {
        "per_id": {"clf": {0: series.copy()}},
        "per_pair": {"clf": {(0, 1): series.copy()}},
        "raw": {},
    }

    rename_labels(labels, {"clf": {"walk": "go"}})

    assert list(labels["per_id"]["clf"][0]) == ["go", "rest"]
    assert list(labels["per_pair"]["clf"][(0, 1)]) == ["go", "rest"]


def _two_entry_dataset(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: Callable[..., tuple[Path, list[np.ndarray]]],
    labels: dict[str, list[str]],
) -> tuple[Dataset, Result[str]]:
    """A dataset of the entries of *labels*, with a classifier run over all of them."""
    ds = _store_dataset(tmp_path, make_media_dataset, make_imgstore, [""])
    search = ds.get_root("media_raw") / "recordings"
    _ = make_imgstore(
        name="other",
        parent=search,
        nframes=_FRAMES,
        chunksize=4,
        shape=(_SIZE[1], _SIZE[0], 3),
    )
    ds.index_media([search])
    ds.roots["features"] = str(Path(ds.base_dir) / "features")
    ds.ensure_roots()
    ds.save()
    variant = "ultralytics.8.4-aaaaaaaaaa"
    for sequence in labels:
        _add_variant(ds, variant, pose=True, table=_two_id_tracks(), sequence=sequence)
    return ds, _add_classifier_run(ds, labels, ident=0, variant=variant)


def _color_of_walk_per_entry(
    ds: Dataset,
    run: Result[str],
    monkeypatch: pytest.MonkeyPatch,
    sequences: list[str],
) -> dict[str, tuple[int, int, int]]:
    """Run the overlay colored by the classifier over *sequences*.

    Returns the color that each entry's overlay gives to individual 0, whose
    label on the first frame is ``walk``.
    """
    from mosaic.behavior.visualization_library import overlay_feature
    from mosaic.core.pipeline.run import run_feature
    from mosaic.core.scope import Scope

    seen: dict[str, tuple[int, int, int]] = {}
    real = overlay_feature.build_overlay

    def spy(ds: Dataset, group: str, sequence: str, *args: Any, **kwargs: Any) -> Any:
        built = real(ds, group, sequence, *args, **kwargs)
        seen[sequence] = built[0]["per_frame"][0]["ids"][0]["color"]
        return built

    monkeypatch.setattr(overlay_feature, "build_overlay", spy)
    _ = run_feature(
        ds,
        Overlay(
            Overlay.Inputs((run,)),
            params={"labels": None, "color_by": "classifier"},
        ),
        scope=Scope(sequences=sequences),
        tracks_run_id="ultralytics.8.4-aaaaaaaaaa",
        track=False,
    )
    return seen


_RUN_LABELS = {"seq": ["walk", "rest"], "other": ["walk", "attack"]}
"""Sorted, the run's values are attack, rest, walk: walk takes slot 2."""


def test_a_label_has_the_same_color_in_every_entry_of_a_run(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: Callable[..., tuple[Path, list[np.ndarray]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("imgstore")
    ds, run = _two_entry_dataset(
        tmp_path, make_media_dataset, make_imgstore, _RUN_LABELS
    )

    seen = _color_of_walk_per_entry(ds, run, monkeypatch, ["seq", "other"])

    assert seen == {"seq": LABEL_PALETTE[2], "other": LABEL_PALETTE[2]}


def test_a_label_has_the_same_color_whatever_scope_the_overlay_runs_over(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: Callable[..., tuple[Path, list[np.ndarray]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The colors are a function of the input run, which the overlay's id names.

    Ranking over the entries in scope would give ``walk`` slot 1 here, because
    ``seq`` alone holds only ``rest`` and ``walk``, while the run holds
    ``attack`` as well.
    """
    pytest.importorskip("imgstore")
    ds, run = _two_entry_dataset(
        tmp_path, make_media_dataset, make_imgstore, _RUN_LABELS
    )

    seen = _color_of_walk_per_entry(ds, run, monkeypatch, ["seq"])

    assert seen == {"seq": LABEL_PALETTE[2]}


# --- ground truth ------------------------------------------------------------


def _gt_frame(rows: list[tuple[int, int, int, int, str]]) -> pd.DataFrame:
    """A ground-truth table of ``(frame, id1, id2, label_id, label_name)`` rows."""
    return pd.DataFrame(rows, columns=["frame", "id1", "id2", "label_id", "label_name"])


def test_a_scene_level_event_reaches_the_banner_and_colors_every_individual() -> None:
    """A BORIS conversion without ``subject_id_map`` writes ``[-1, -1]`` rows."""
    gt = _gt_frame([(0, -1, -1, 1, "investigation")])

    overlay = prepare_overlay(_two_id_tracks(), _NO_LABELS, gt_df=gt, color_by="gt")

    frame = overlay["per_frame"][0]
    assert frame["global_labels"]["label_name"] == "investigation"
    assert "gt" not in frame["pair_labels"]
    assert {info["color"] for info in frame["ids"].values()} == {LABEL_PALETTE[1]}


def test_an_individual_event_keeps_its_own_individual() -> None:
    gt = _gt_frame([(0, 0, -1, 2, "mount")])

    overlay = prepare_overlay(_two_id_tracks(), _NO_LABELS, gt_df=gt, color_by="gt")

    ids = overlay["per_frame"][0]["ids"]
    assert ids[0]["color"] == LABEL_PALETTE[2]
    assert ids[1]["color"] == UNLABELED_COLOR


def test_ground_truth_takes_the_ranked_palette_over_the_values_of_the_run() -> None:
    """A label has one color in every entry, whichever labels the entry holds."""
    far = len(LABEL_PALETTE) + 6
    run_values = [3, far]
    here = _gt_frame([(0, -1, -1, far, "far")])

    ranked = prepare_overlay(
        _two_id_tracks(),
        _NO_LABELS,
        gt_df=here,
        color_by="gt",
        gt_label_values=run_values,
    )
    alone = prepare_overlay(_two_id_tracks(), _NO_LABELS, gt_df=here, color_by="gt")

    assert ranked["per_frame"][0]["ids"][0]["color"] == LABEL_PALETTE[1]
    assert alone["per_frame"][0]["ids"][0]["color"] == LABEL_PALETTE[0]


def test_a_ground_truth_pair_box_takes_the_ranked_palette_color() -> None:
    gt = _gt_frame([(0, 0, 1, 5, "attack")])
    overlay = prepare_overlay(_two_id_tracks(), _NO_LABELS, gt_df=gt)
    blank = np.zeros((*_COLOR_FRAME_SIZE[::-1], 3), dtype=np.uint8)

    drawn = draw_frame(
        blank,
        overlay["per_frame"][0],
        overlay["id_colors"],
        show_individual_bboxes=False,
        pair_box_feature="gt",
        pair_box_behaviors=["attack"],
    )

    assert _pixels_of(LABEL_PALETTE[5], drawn) > 0


def test_the_overlay_has_no_label_kind_and_reads_a_labels_source() -> None:
    from mosaic.core.pipeline.types import GroundTruthLabelsSource

    fields = Overlay.Params.model_fields

    assert "label_kind" not in fields
    assert Overlay.Params().labels == GroundTruthLabelsSource(kind="behavior")
    assert Overlay.Params(labels=None).labels is None


def test_the_ground_truth_ids_rank_over_the_entries_of_the_run_alone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from mosaic.behavior.visualization_library import overlay_feature

    read: list[object] = []

    def fake_load(source: object) -> pd.DataFrame:
        read.append(source)
        if source == "out of scope":
            raise ValueError("a file of another format")
        return pd.DataFrame({"label_id": [4, 2, 4]})

    monkeypatch.setattr(overlay_feature, "load_ground_truth_labels", fake_load)
    overlay = Overlay(params={"color_by": "gt"})
    overlay.set_scope(SimpleNamespace(entries={("", "in scope")}, tracks_variants=()))
    _ = overlay.load_state(
        tmp_path,
        {},
        {"labels": {("", "in scope"): "in scope", ("", "other"): "out of scope"}},
    )

    ids = overlay.ground_truth_label_ids()

    assert ids is not None
    assert sorted(ids) == [2, 4]
    assert read == ["in scope"]


@pytest.mark.parametrize(
    "control",
    [{"behavior": "chase"}, {"remap": {1: 2}}, {"mask": [1]}],
    ids=["behavior", "remap", "mask"],
)
def test_the_overlay_refuses_a_control_it_does_not_apply(
    control: dict[str, object],
) -> None:
    with pytest.raises(ValueError, match="one class per frame"):
        _ = Overlay.Params(labels={"kind": "behavior", **control})


def test_the_overlay_declares_the_behavior_root() -> None:
    from mosaic.core.pipeline.behavior_reads import BEHAVIOR_ROOT

    assert BEHAVIOR_ROOT in Overlay.consumed_roots


_GT_EVENTS = [(0, -1, -1, 1), (1, -1, -1, 1), (2, 0, -1, 2), (3, 0, -1, 2)]
"""Two scene-level frames of ``investigation``, then ``mount`` for individual 0."""

_GT_VARIANT = "convert-labels-calms21_npy.0.3-aaaaaaaaaa"
_GT_OTHER_VARIANT = "convert-labels-calms21_npy.0.3-bbbbbbbbbb"


def _labeled_dataset(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: Callable[..., tuple[Path, list[np.ndarray]]],
) -> Dataset:
    """A feature dataset that also declares the root of the converted labels."""
    ds = _feature_dataset(tmp_path, make_media_dataset, make_imgstore)
    ds.roots["labels"] = str(Path(ds.base_dir) / "labels")
    ds.roots["labels_raw"] = str(Path(ds.base_dir) / "labels_raw")
    ds.ensure_roots()
    ds.save()
    return ds


def _spy_on_overlay(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Record every overlay that the feature builds, and let the render go on."""
    from mosaic.behavior.visualization_library import overlay_feature

    built: list[dict[str, Any]] = []
    real = overlay_feature.build_overlay

    def spy(ds: Dataset, group: str, sequence: str, *args: Any, **kwargs: Any) -> Any:
        result = real(ds, group, sequence, *args, **kwargs)
        built.append(result[0])
        return result

    monkeypatch.setattr(overlay_feature, "build_overlay", spy)
    return built


def test_the_overlay_draws_the_ground_truth_of_the_labels_index(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: Callable[..., tuple[Path, list[np.ndarray]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mosaic.core.pipeline.run import run_feature
    from tests.helpers import add_labels

    pytest.importorskip("imgstore")
    ds = _labeled_dataset(tmp_path, make_media_dataset, make_imgstore)
    variant = "trex.0.1-bbbbbbbbbb"
    _add_variant(ds, variant, pose=False)
    _ = add_labels(ds, "", "seq", _GT_EVENTS)
    built = _spy_on_overlay(monkeypatch)

    _ = run_feature(
        ds, Overlay(params={"color_by": "gt"}), tracks_run_id=variant, track=False
    )

    frames = built[0]["per_frame"]
    assert frames[0]["global_labels"]["label_name"] == "investigation"
    assert frames[0]["ids"][0]["color"] == LABEL_PALETTE[1]
    assert frames[2]["ids"][0]["color"] == LABEL_PALETTE[2]


def test_the_labels_variant_that_is_drawn_enters_the_run_id(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: Callable[..., tuple[Path, list[np.ndarray]]],
) -> None:
    from mosaic.core.pipeline.run import run_feature
    from tests.helpers import add_labels

    pytest.importorskip("imgstore")
    ds = _labeled_dataset(tmp_path, make_media_dataset, make_imgstore)
    variant = "trex.0.1-bbbbbbbbbb"
    _add_variant(ds, variant, pose=False)
    _ = add_labels(ds, "", "seq", _GT_EVENTS, run_id=_GT_VARIANT)
    _ = add_labels(ds, "", "seq", [(0, -1, -1, 2)], run_id=_GT_OTHER_VARIANT)

    first = run_feature(
        ds,
        Overlay(),
        tracks_run_id=variant,
        labels_run_id=_GT_VARIANT,
        track=False,
    )
    second = run_feature(
        ds,
        Overlay(),
        tracks_run_id=variant,
        labels_run_id=_GT_OTHER_VARIANT,
        track=False,
    )

    assert not first.cache_hit
    assert not second.cache_hit
    assert first.run_id != second.run_id


def test_an_overlay_without_ground_truth_still_renders(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: Callable[..., tuple[Path, list[np.ndarray]]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A dataset that holds no behavior labels draws its tracks and warns."""
    from mosaic.core.pipeline.index import feature_run_root
    from mosaic.core.pipeline.run import run_feature

    pytest.importorskip("imgstore")
    ds = _labeled_dataset(tmp_path, make_media_dataset, make_imgstore)
    variant = "trex.0.1-bbbbbbbbbb"
    _add_variant(ds, variant, pose=False)

    result = run_feature(ds, Overlay(), tracks_run_id=variant, track=False)

    run_root = feature_run_root(ds, "overlay__from__tracks", result.run_id)
    assert (run_root / "seq.mp4").is_file()
    assert "no ground-truth labels" in capsys.readouterr().out


def test_an_entry_the_labels_do_not_hold_renders_with_a_warning(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: Callable[..., tuple[Path, list[np.ndarray]]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    from mosaic.core.pipeline.index import feature_run_root
    from mosaic.core.pipeline.run import run_feature
    from tests.helpers import add_labels

    pytest.importorskip("imgstore")
    ds = _labeled_dataset(tmp_path, make_media_dataset, make_imgstore)
    variant = "trex.0.1-bbbbbbbbbb"
    _add_variant(ds, variant, pose=False)
    _ = add_labels(ds, "", "elsewhere", _GT_EVENTS)

    result = run_feature(ds, Overlay(), tracks_run_id=variant, track=False)

    run_root = feature_run_root(ds, "overlay__from__tracks", result.run_id)
    assert (run_root / "seq.mp4").is_file()
    assert "no ground-truth labels" in capsys.readouterr().out


def test_the_warning_for_a_scoring_revision_names_its_key(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Revisions that hold other entries are the missing labels, not a kind."""
    overlay = Overlay(
        params={
            "labels": {
                "kind": "behavior",
                "revisions": [{"key": "7"}, {"key": "9", "revision": 2}],
            }
        }
    )

    assert overlay.ground_truth("g", "s") is None

    warning = capsys.readouterr().out
    assert "scoring revisions" in warning
    assert "'7'" in warning
    assert "'9'" in warning
    assert "kind" not in warning


def test_the_overlay_draws_the_ground_truth_of_a_scoring_revision(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: Callable[..., tuple[Path, list[np.ndarray]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mosaic.core.annotations.behavior_events import (
        BehaviorEventSet,
        BehaviorSequence,
    )
    from mosaic.core.pipeline.run import run_feature
    from tests.helpers import (
        GROOM,
        REVISION_ETHOGRAM,
        linked_individual,
        scored_event,
        write_revision,
    )

    pytest.importorskip("imgstore")
    ds = _labeled_dataset(tmp_path, make_media_dataset, make_imgstore)
    variant = "trex.0.1-bbbbbbbbbb"
    _add_variant(ds, variant, pose=False)

    def save(end: int) -> None:
        sequence = BehaviorSequence(
            group="",
            sequence="seq",
            fps=30.0,
            individuals=(linked_individual(21, 0, scored=(0, 3), variant=variant),),
            events=(scored_event(21, GROOM, 1, end),),
        )
        _ = write_revision(
            ds,
            "7",
            BehaviorEventSet(ethogram=REVISION_ETHOGRAM, sequences=(sequence,)),
        )

    save(2)
    save(3)
    built = _spy_on_overlay(monkeypatch)
    params = {
        "color_by": "gt",
        "labels": {"kind": "behavior", "revisions": [{"key": "7", "revision": 1}]},
    }
    latest = {
        "color_by": "gt",
        "labels": {"kind": "behavior", "revisions": [{"key": "7", "revision": 2}]},
    }

    first = run_feature(ds, Overlay(params=params), tracks_run_id=variant, track=False)
    second = run_feature(ds, Overlay(params=latest), tracks_run_id=variant, track=False)

    frames = built[0]["per_frame"]
    assert frames[1]["ids"][0]["color"] == LABEL_PALETTE[GROOM]
    # A scored frame without an event reads class 0.
    assert frames[3]["ids"][0]["color"] == LABEL_PALETTE[0]
    assert built[1]["per_frame"][3]["ids"][0]["color"] == LABEL_PALETTE[GROOM]
    assert not first.cache_hit
    assert not second.cache_hit
    # A revision's content is compared per entry on the cache check, as for every
    # reader of a behavior revision, so the run id stays and the entry is redrawn.
    assert first.run_id == second.run_id


def _refuse_segments(ds: Dataset, sequence: str) -> None:
    from mosaic.core.label_intervals import LabelSegments
    from tests.helpers import add_segments_only_labels

    segments = LabelSegments(
        start_frame=np.array([0]), end_frame=np.array([2]), label=np.array([1])
    )
    _ = add_segments_only_labels(ds, "", sequence, segments, names=["rest", "chase"])


def _refuse_multi_label(ds: Dataset, sequence: str) -> None:
    from tests.helpers import add_multi_label_labels

    _ = add_multi_label_labels(
        ds, "", sequence, [(0, -1, 1, 0, 2)], [(0, -1, 1, 0, 4)], names=["a", "b"]
    )


@pytest.mark.parametrize(
    "refuse",
    [_refuse_segments, _refuse_multi_label],
    ids=["segments_v1", "multi_label_v1"],
)
def test_an_entry_whose_ground_truth_is_refused_fails_alone(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: Callable[..., tuple[Path, list[np.ndarray]]],
    capsys: pytest.CaptureFixture[str],
    refuse: Callable[[Dataset, str], None],
) -> None:
    """The other entries rank their ids and render; the refused entry fails alone."""
    from mosaic.core.pipeline.index import feature_run_root
    from mosaic.core.pipeline.run import run_feature
    from tests.helpers import add_labels

    pytest.importorskip("imgstore")
    ds = _labeled_dataset(tmp_path, make_media_dataset, make_imgstore)
    search = ds.get_root("media_raw") / "recordings"
    _ = make_imgstore(
        name="other",
        parent=search,
        nframes=_FRAMES,
        chunksize=4,
        shape=(_SIZE[1], _SIZE[0], 3),
    )
    ds.index_media([search])
    variant = "trex.0.1-bbbbbbbbbb"
    _add_variant(ds, variant, pose=False)
    _add_variant(ds, variant, pose=False, sequence="other")
    _ = add_labels(ds, "", "seq", _GT_EVENTS)
    refuse(ds, "other")

    result = run_feature(
        ds, Overlay(params={"color_by": "gt"}), tracks_run_id=variant, track=False
    )

    run_root = feature_run_root(ds, "overlay__from__tracks", result.run_id)
    assert (run_root / "seq.mp4").is_file()
    assert not (run_root / "other.mp4").exists()
    assert [key for key in result.failed_entries if "other" in key] == list(
        result.failed_entries
    )
    assert len(result.failed_entries) == 1
    out = capsys.readouterr().out
    assert "[overlay] warning:" in out
    assert "sequence='other'" in out


def test_the_ground_truth_ids_skip_a_refused_entry_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from types import SimpleNamespace

    from mosaic.behavior.visualization_library import overlay_feature
    from mosaic.core.label_intervals import SegmentsOnlyLabels

    read: list[object] = []

    def fake_load(source: object) -> pd.DataFrame:
        read.append(source)
        if source == "refused":
            raise SegmentsOnlyLabels("segments_v1 holds no frames")
        return pd.DataFrame({"label_id": [4, 2, 4]})

    monkeypatch.setattr(overlay_feature, "load_ground_truth_labels", fake_load)
    overlay = Overlay(params={"color_by": "gt"})
    entries = {("g", "kept"), ("g", "refused")}
    overlay.set_scope(SimpleNamespace(entries=entries, tracks_variants=()))
    _ = overlay.load_state(
        tmp_path,
        {},
        {"labels": {("g", "kept"): "kept", ("g", "refused"): "refused"}},
    )

    first = overlay.ground_truth_label_ids()
    again = overlay.ground_truth_label_ids()

    assert first == again == [4, 2]
    assert sorted(map(str, read)) == ["kept", "refused"]
    warning = capsys.readouterr().out
    assert "[overlay] warning:" in warning
    assert "group='g' sequence='refused'" in warning


def test_the_ground_truth_ids_do_not_swallow_a_missing_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from mosaic.behavior.visualization_library import overlay_feature

    def fake_load(source: object) -> pd.DataFrame:
        raise FileNotFoundError(str(source))

    monkeypatch.setattr(overlay_feature, "load_ground_truth_labels", fake_load)
    overlay = Overlay(params={"color_by": "gt"})
    overlay.set_scope(SimpleNamespace(entries={("g", "s")}, tracks_variants=()))
    _ = overlay.load_state(tmp_path, {}, {"labels": {("g", "s"): "gone"}})

    with pytest.raises(FileNotFoundError):
        _ = overlay.ground_truth_label_ids()
