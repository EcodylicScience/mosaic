"""Video playback with interactive controls.

This module contains the high-level playback orchestrator:
- play_video: render a sequence's overlay to a file, or to a window on a GUI
  build of OpenCV
"""

from __future__ import annotations
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Optional, Iterable, Any, Tuple
import cv2

from mosaic.core.helpers import make_entry_key
from mosaic.core.media.window_support import require_playback_target
from mosaic.core.pipeline.entry_cameras import camera_of_coordinates
from mosaic.core.pipeline.index import (
    DriftReads,
    InputCameras,
    latest_feature_run_root,
)
from mosaic.core.pipeline.tracks_index import (
    AmbiguousTracksVariant,
    entry_tracks_row,
    TracksCameras,
)
from mosaic.core.revision_labels import LabelInput
from mosaic.core.pipeline.track_space import require_pixel_positions
from mosaic.user_paths import user_path

from .data_loading import (
    load_ground_truth_labels,
    load_tracks_and_labels,
    tracks_run_id_of_runs,
)
from .helpers import label_renamer
from .overlay import prepare_overlay, remap_overlay_labels
from .video_stream import render_stream
from .visual_spec import apply_visualization_spec, playback_kwargs_from_spec

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset, ResolvedMedia
    from mosaic.core.entry import Entry


def rename_labels(
    labels: dict[str, Any], label_maps: Dict[str, dict[Any, Any]]
) -> None:
    """Rename the label series of *labels* in place, as each feature's map says.

    Both the individual and the pair series of a mapped feature are renamed, so
    a value is drawn under the name that its color was ranked by.
    """
    for feat, mapping in label_maps.items():
        rename = label_renamer(mapping)
        for level in ("per_id", "per_pair"):
            series_by_key = labels.get(level, {}).get(feat, {})
            for key, series in list(series_by_key.items()):
                series_by_key[key] = series.map(rename)


def build_overlay(
    ds: "Dataset",
    group: str,
    sequence: str,
    feature_runs: Dict[str, Optional[str]],
    ground_truth: Optional[LabelInput] = None,
    color_by: Optional[str] = None,
    label_maps: Optional[Dict[str, dict[Any, Any]]] = None,
    hide_unlabeled: bool = False,
    visualization_spec: Optional[dict[str, Any]] = None,
    tracks_run_id: Optional[str] = None,
    label_values: Optional[Iterable[Any]] = None,
    ground_truth_values: Optional[Iterable[Any]] = None,
) -> Tuple[dict[str, Any], Any, Dict[str, Any]]:
    """Build a base overlay (and optional spec layers), returning overlay/tracks/labels.

    Without *tracks_run_id*, the tracks variant is the one that the runs of
    *feature_runs* read, where they read exactly one. *label_values* are the
    values of the ``color_by`` input across every entry that is drawn, so one
    value takes one color in all of them. *ground_truth* is the entry's label
    file or revision, and *ground_truth_values* the label ids of every entry's
    ground truth, ranked the same way.
    """
    tracks_run_id = tracks_run_id_of_runs(ds, feature_runs, tracks_run_id)
    tracks_df, labels = load_tracks_and_labels(
        ds, group, sequence, feature_runs, tracks_run_id=tracks_run_id
    )

    if label_maps:
        rename_labels(labels, label_maps)

    gt_df = None if ground_truth is None else load_ground_truth_labels(ground_truth)

    # Keypoints and the centroid ring alike are drawn as pixels, and in every
    # schema family both are in the same space. Refuse where they are centimetres.
    require_pixel_positions(ds, group, sequence, "overlay", tracks_run_id=tracks_run_id)

    overlay = prepare_overlay(
        tracks_df,
        labels,
        gt_df=gt_df,
        color_by=color_by,
        hide_unlabeled=hide_unlabeled,
        label_values=label_values,
        gt_label_values=ground_truth_values,
    )
    if visualization_spec:
        apply_visualization_spec(overlay, tracks_df, labels, visualization_spec)
    return overlay, tracks_df, labels


def _drawn_camera(
    ds: "Dataset",
    group: str,
    sequence: str,
    tracks_run_id: str | None,
    *,
    supplied_overlay: bool,
) -> str | None:
    """The camera that the tracks row of the drawn variant records.

    ``""`` for a row that records none. ``None`` when there is no row to ask:
    the entry has none, or it has one camera and two variants where
    *tracks_run_id* names neither, which only a supplied overlay gets past.

    A supplied overlay may hold the positions of any variant, so with none named
    every row of the entry is judged, those of unknown camera too.

    Raises:
        ValueError: The entry has several cameras, and two variants where
            *tracks_run_id* names neither.
    """
    try:
        row = entry_tracks_row(
            ds, group, sequence, tracks_run_id, every_camera=supplied_overlay
        )
    except AmbiguousTracksVariant as ambiguous:
        rows = ds.match_media_rows(group, sequence)
        if rows["camera"].fillna("").nunique() < 2:
            return None
        listing = ", ".join(repr(variant) for variant in ambiguous.variants)
        message = (
            f"{make_entry_key(group, sequence)} has several cameras and the tracks "
            f"variants {listing}, and a supplied overlay does not say which it was "
            "built from: pass tracks_run_id=<variant> to play_video"
        )
        raise ValueError(message) from ambiguous
    if row.empty:
        return None
    return TracksCameras(ds).of(row.iloc[0])


def _cameras_behind(
    ds: "Dataset",
    entry: "Entry",
    drawn: str,
    feature_runs: Dict[str, Optional[str]],
) -> InputCameras:
    """The cameras of what one call draws over an entry of *drawn* tracks.

    The drawn labels were computed on tracks too, so on an entry of several
    cameras the runs of *feature_runs* are read beside the drawn row, as a run
    reads its inputs. An unpinned run is the latest finished one.
    """
    if ds.match_media_rows(*entry)["camera"].fillna("").nunique() < 2:
        return InputCameras(read={entry: drawn} if drawn else {}, mixed={})
    runs = [
        (name, run_id or latest_feature_run_root(ds, name)[0])
        for name, run_id in feature_runs.items()
    ]
    return DriftReads(ds).input_camera_reads({entry: {drawn} if drawn else set()}, runs)


def play_video(
    ds: "Dataset",
    group: str,
    sequence: str,
    feature_runs: Dict[str, Optional[str]],
    ground_truth: Optional[LabelInput] = None,
    color_by: Optional[str] = None,
    label_maps: Optional[Dict[str, dict[Any, Any]]] = None,
    hide_unlabeled: bool = False,
    overlay_data: Optional[dict[str, Any]] = None,
    start: int = 0,
    end: Optional[int] = None,
    downscale: float = 1.0,
    draw_options: Optional[Dict[str, Any]] = None,
    show_individual_bboxes: bool = True,
    pair_box_feature: Optional[str] = None,
    pair_box_behaviors: Optional[Iterable[Any]] = None,
    hide_individual_bboxes_for_pair: bool = False,
    output_path: Optional[Path | str] = None,
    show_window: bool = False,
    window_name: Optional[str] = None,
    visualization_spec: Optional[dict[str, Any]] = None,
    tracks_run_id: Optional[str] = None,
    camera: Optional[str] = None,
) -> Optional[Path]:
    """
    Stream a video with overlays; optionally save to disk.

    Args:
        ds: Loaded Dataset instance.
        group: Group name.
        sequence: Sequence name.
        feature_runs: Mapping of feature/model storage names -> run_id.
        ground_truth: The entry's ground-truth label file, or its entry of a
            scoring revision, as the overlay feature's labels lookup answers it.
            Unset, no ground truth is drawn.
        color_by: Feature name to color by, or "gt" for ground-truth.
        label_maps: Optional mapping per feature to replace numeric labels with names,
            e.g. {"behavior-xgb-pred__from__...": {0: "attack", 1: "investigation",
            ...}}.
        hide_unlabeled: If True, skip drawing ids that lack labels (after any
            filtering/mapping).
        overlay_data: Precomputed overlay from prepare_overlay(). If provided, skips
            rebuilding overlay (useful when you want to pre-filter labels before
            playback).
        start: Starting frame, on the tracks frame axis. The sequence of a continuous
            group starts at its recording's ``first_frame``, and a start before it
            draws from there.
        end: Ending frame (inclusive), on the tracks frame axis.
        downscale: Downscale factor (1.0 = no scaling).
        draw_options: Optional frame-drawing options. Allowed keys: "show_labels",
            "point_radius", "bbox_thickness", "font_scale".
            You can also store defaults in overlay_data["draw_options"].
        show_individual_bboxes: If False, skip drawing per-id bounding boxes while
            keeping pose points/labels.
        pair_box_feature: Pair-label feature to inspect when drawing union boxes.
        pair_box_behaviors: Behavior values that should trigger pair-level boxes.
        hide_individual_bboxes_for_pair: If True, do not draw per-id boxes for ids
            participating in selected pair boxes.
        output_path: If provided, saves video to this path.
        show_window: If True, displays video in a window. Needs an OpenCV built with a
            GUI backend (conda-forge ``py-opencv``, not the headless wheel); without one
            the call raises ``WindowSupportError`` before it reads anything. A call with
            ``show_window=False`` and no ``output_path`` has nothing to do and raises
            ``ValueError`` before it reads anything.
        window_name: Name for the display window.
        visualization_spec: Optional spec with extra render layers and playback
            overrides.
        tracks_run_id: Which tracks variant to draw. Required when the entry carries
            more than one, which is exactly the case worth looking at: a dataset tracked
            by two tools. Unset, the variant that the runs of *feature_runs* read is
            drawn where they read exactly one. ``""`` names the unlabelled tables.
            With *overlay_data* supplied, which was built from a chosen variant, it
            names that variant for its camera.
        camera: Which camera of a synchronized multi-camera recording to draw. Unset,
            the camera that the tracks row of the drawn variant records. On a
            sequence of several cameras, the runs of *feature_runs* must have read
            tracks of that camera too.

    Returns:
        Path to the saved video file if output_path was provided.

    Keyboard Controls
    -----------------
    - q or Esc: Quit
    - Space: Pause/resume
    - d: Step one frame (while paused)
    - s: Save current frame as PNG
    """
    require_playback_target(
        "play_video", show_window=show_window, output_path=output_path
    )
    overlay = overlay_data
    spec_playback = (
        playback_kwargs_from_spec(visualization_spec) if visualization_spec else {}
    )
    if overlay is None:
        overlay, _, _ = build_overlay(
            ds=ds,
            group=group,
            sequence=sequence,
            feature_runs=feature_runs,
            ground_truth=ground_truth,
            color_by=color_by,
            label_maps=label_maps,
            hide_unlabeled=hide_unlabeled,
            visualization_spec=visualization_spec,
            tracks_run_id=tracks_run_id,
        )
    elif label_maps:
        remap_overlay_labels(overlay, label_maps)

    # Spec can provide defaults, direct args still win.
    if pair_box_feature is None:
        pair_box_feature = spec_playback.get("pair_box_feature")
    if pair_box_behaviors is None:
        pair_box_behaviors = spec_playback.get("pair_box_behaviors")
    show_individual_bboxes = bool(
        spec_playback.get("show_individual_bboxes", show_individual_bboxes)
    )
    hide_individual_bboxes_for_pair = bool(
        spec_playback.get(
            "hide_individual_bboxes_for_pair", hide_individual_bboxes_for_pair
        )
    )

    # The drawn positions are pixels of the camera that they were tracked on. A
    # synchronized multi-camera recording is one sequence with several cameras,
    # and two views are not one timeline.
    drawn = _drawn_camera(
        ds,
        group,
        sequence,
        tracks_run_id_of_runs(ds, feature_runs, tracks_run_id),
        supplied_overlay=overlay_data is not None,
    )
    if drawn is not None:
        behind = _cameras_behind(ds, (group, sequence), drawn, feature_runs)
        camera = camera_of_coordinates(
            ds,
            group,
            sequence,
            coordinates=behind.read.get((group, sequence), ""),
            asked=camera,
            reader="play_video",
            mixed=behind.mixed.get((group, sequence), ()),
        )
    resolved = ds.resolve_media(group, sequence, camera=camera)
    return render_overlay_video(
        resolved,
        overlay,
        window_name=window_name or f"{group}:{sequence}",
        start=start,
        end=end,
        downscale=downscale,
        draw_options=draw_options,
        show_individual_bboxes=show_individual_bboxes,
        pair_box_feature=pair_box_feature,
        pair_box_behaviors=pair_box_behaviors,
        hide_individual_bboxes_for_pair=hide_individual_bboxes_for_pair,
        output_path=output_path,
        show_window=show_window,
    )


def render_overlay_video(
    resolved: "ResolvedMedia",
    overlay: dict[str, Any],
    *,
    window_name: str,
    start: int = 0,
    end: Optional[int] = None,
    downscale: float = 1.0,
    draw_options: Optional[dict[str, Any]] = None,
    show_individual_bboxes: bool = True,
    pair_box_feature: Optional[str] = None,
    pair_box_behaviors: Optional[list[str]] = None,
    hide_individual_bboxes_for_pair: bool = False,
    output_path: Optional[Path | str] = None,
    show_window: bool = False,
) -> Optional[Path]:
    """Draw *overlay* on the media of an entry whose camera the caller has chosen.

    The frames are those of *resolved*. :func:`play_video` chooses the camera from
    the tracks row, and the ``overlay`` feature from the inputs of its run.

    Returns:
        The written video, or ``None`` without *output_path* or when the encoder
        could not be opened.
    """
    stream = render_stream(
        resolved.paths,
        overlay,
        start=start,
        end=end,
        downscale=downscale,
        draw_options=draw_options,
        show_individual_bboxes=show_individual_bboxes,
        pair_box_feature=pair_box_feature,
        pair_box_behaviors=pair_box_behaviors,
        hide_individual_bboxes_for_pair=hide_individual_bboxes_for_pair,
        facts=resolved.facts,
        first_frame=resolved.first_frame,
        windows=resolved.windows,
    )
    writer = None
    out_path = None
    if output_path:
        out_path = user_path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        frame_size = getattr(stream, "frame_size", (0, 0))
        writer = cv2.VideoWriter(
            str(out_path), fourcc, float(getattr(stream, "fps", 30.0)), frame_size
        )
        if not writer.isOpened():
            writer = None
            out_path = None
            print(
                "[play_video] warning: failed to open VideoWriter; skipping output file."
            )

    win = window_name
    try:
        stream_iter = iter(stream)
        paused = False
        step_once = False
        current = None
        frame_idx = None
        while True:
            if not paused or step_once or current is None:
                try:
                    frame_idx, current = next(stream_iter)
                except StopIteration:
                    break
            if writer:
                writer.write(current)
            if show_window:
                cv2.imshow(win, current)
                delay = 1 if not paused else 50
                key = cv2.waitKey(delay) & 0xFF
            else:
                key = -1

            if key == ord("q") or key == 27:
                break
            elif key == ord(" "):
                paused = not paused
                step_once = False
            elif key == ord("s") and frame_idx is not None:
                snap_path = Path(f"frame_{frame_idx}.png")
                cv2.imwrite(str(snap_path), current)
                print(f"[play_video] saved frame -> {snap_path}")
            elif key == ord("d"):
                paused = True
                step_once = True
            else:
                step_once = False
    finally:
        if hasattr(stream, "close"):
            stream.close()
        if writer:
            writer.release()
        if show_window:
            try:
                cv2.destroyWindow(win)
                cv2.waitKey(1)
            except cv2.error:
                pass
    return out_path


def play_video_with_spec(
    ds: "Dataset",
    group: str,
    sequence: str,
    feature_runs: Dict[str, Optional[str]],
    visualization_spec: dict[str, Any],
    *,
    show_window: bool = False,
    output_path: Optional[Path | str] = None,
    **kwargs: Any,
) -> Optional[Path]:
    """
    Convenience wrapper: build overlay from tracks/labels + visualization_spec, then play/save.

    A call that shows no window and writes no file, or asks for a window the
    installed OpenCV cannot open, is refused before the overlay is built.

    Any explicit kwargs are forwarded to play_video and override spec playback defaults.

    ``tracks_run_id`` is taken here to build the overlay, and passed on so that
    ``play_video`` draws on the camera of that variant.
    """
    require_playback_target(
        "play_video_with_spec", show_window=show_window, output_path=output_path
    )
    tracks_run_id = kwargs.pop("tracks_run_id", None)
    overlay, _, _ = build_overlay(
        ds=ds,
        group=group,
        sequence=sequence,
        feature_runs=feature_runs,
        ground_truth=kwargs.pop("ground_truth", None),
        color_by=kwargs.pop("color_by", None),
        label_maps=kwargs.pop("label_maps", None),
        hide_unlabeled=kwargs.pop("hide_unlabeled", False),
        visualization_spec=visualization_spec,
        tracks_run_id=tracks_run_id,
    )
    return play_video(
        ds=ds,
        group=group,
        sequence=sequence,
        feature_runs=feature_runs,
        overlay_data=overlay,
        visualization_spec=visualization_spec,
        show_window=show_window,
        output_path=output_path,
        tracks_run_id=tracks_run_id,
        **kwargs,
    )
