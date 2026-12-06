"""The comparison of two sleap-nn predictions that the verb-parity script reports.

The comparison is a pure function over two sets of arrays, so each rule is pinned
on synthetic arrays: what counts as equal, and which difference names which frame
and instance. A ``.slp`` is an HDF5 file whose ``instances`` dataset has one row per
instance, and the check for an output without instances is pinned on files written
with that layout.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt
import pytest

import scripts.sleap_verb_parity as parity
from scripts.sleap_verb_parity import (
    KEYPOINT_STOP_PIXELS,
    KEYPOINT_TOLERANCE_PIXELS,
    ENVIRONMENT_SNIPPET,
    EmptyPredictionsError,
    PredictionArrays,
    ReportRun,
    Report,
    RunEnvironment,
    add_frame_count_differences,
    compare_existing,
    compare_predictions,
    count_instances,
    frame_instance_counts,
    gather_environment,
    read_report,
    report_with_note,
    report_with_run,
    read_analysis_arrays,
    refuse_empty_predictions,
    report_comparison,
    summary_markdown,
)

_FRAMES = 3
_NODES = 4
_ENVIRONMENT = RunEnvironment(
    torch_version="2.9.1+cu126",
    cuda_build="12.6",
    device_name="NVIDIA RTX 6000 Ada",
    hostname="gpu-box-3",
)


@pytest.fixture(autouse=True)
def _fixed_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Report one environment instead of starting the SLEAP interpreter."""

    def gather(_directory: Path, _device: str) -> RunEnvironment:
        return _ENVIRONMENT

    monkeypatch.setattr(parity, "gather_environment", gather)


def _arrays(
    names: tuple[str, ...] = ("a", "b"),
    *,
    keypoints: npt.NDArray[np.float64] | None = None,
) -> PredictionArrays:
    """Return two instances over three frames and four nodes, all present."""
    slots = max(len(names), 2)
    if keypoints is None:
        base = np.arange(_FRAMES * slots * _NODES * 2, dtype=np.float64)
        keypoints = base.reshape(_FRAMES, slots, _NODES, 2) * 1.5 + 10.0
    return PredictionArrays(
        keypoints=keypoints,
        point_scores=np.full((_FRAMES, slots, _NODES), 0.9),
        instance_scores=np.full((_FRAMES, slots), 0.8),
        present=np.ones((_FRAMES, slots), dtype=np.bool_),
        track_names=names,
    )


def _moved(
    arrays: PredictionArrays,
    *,
    frame: int,
    slot: int,
    node: int = 1,
    by: float,
) -> PredictionArrays:
    keypoints = arrays.keypoints.copy()
    keypoints[frame, slot, node, 0] += by
    return PredictionArrays(
        keypoints=keypoints,
        point_scores=arrays.point_scores,
        instance_scores=arrays.instance_scores,
        present=arrays.present,
        track_names=arrays.track_names,
    )


def test_equal_arrays_have_no_difference() -> None:
    first = _arrays()
    comparison = compare_predictions(first, _arrays(), tracked=True)

    assert comparison.differences == []
    assert comparison.outcome == "equal"
    assert comparison.frames == _FRAMES
    assert comparison.max_keypoint_difference == 0.0
    assert comparison.max_point_score_difference == 0.0
    assert comparison.max_instance_score_difference == 0.0


def test_a_keypoint_moved_beyond_the_tolerance_names_its_frame_and_instance() -> None:
    moved = _moved(_arrays(), frame=1, slot=1, by=2e-3)

    comparison = compare_predictions(_arrays(), moved, tracked=True)

    assert [(d.kind, d.frame, d.instance) for d in comparison.differences] == [
        ("keypoint", 1, "b")
    ]
    assert comparison.differences[0].value == pytest.approx(2e-3)
    assert "frame 1" in str(comparison.differences[0])
    assert "instance b" in str(comparison.differences[0])
    assert comparison.max_keypoint_difference == pytest.approx(2e-3)
    assert comparison.outcome == "differences"


def test_a_keypoint_moved_within_the_tolerance_is_reported_and_accepted() -> None:
    moved = _moved(_arrays(), frame=2, slot=0, by=5e-4)

    comparison = compare_predictions(_arrays(), moved, tracked=True)

    assert comparison.differences == []
    assert comparison.max_keypoint_difference == pytest.approx(5e-4)
    assert comparison.max_keypoint_difference < KEYPOINT_TOLERANCE_PIXELS
    assert comparison.outcome == "equal"


def test_a_keypoint_moved_beyond_the_stop_bound_stops_the_branch() -> None:
    moved = _moved(_arrays(), frame=0, slot=0, by=KEYPOINT_STOP_PIXELS + 0.2)

    comparison = compare_predictions(_arrays(), moved, tracked=True)

    assert comparison.outcome == "stop"


def test_a_changed_nan_pattern_names_its_frame_and_instance() -> None:
    first = _arrays()
    keypoints = first.keypoints.copy()
    keypoints[2, 0, 3, :] = np.nan
    second = PredictionArrays(
        keypoints=keypoints,
        point_scores=first.point_scores,
        instance_scores=first.instance_scores,
        present=first.present,
        track_names=first.track_names,
    )

    comparison = compare_predictions(first, second, tracked=True)

    assert [(d.kind, d.frame, d.instance) for d in comparison.differences] == [
        ("nan_pattern", 2, "a")
    ]
    assert "node 3" in comparison.differences[0].detail
    assert comparison.outcome == "differences"


def test_a_swapped_track_is_reported_on_both_instances_of_the_frame() -> None:
    first = _arrays()
    swapped_names = PredictionArrays(
        keypoints=first.keypoints[:, ::-1],
        point_scores=first.point_scores[:, ::-1],
        instance_scores=first.instance_scores[:, ::-1],
        present=first.present[:, ::-1],
        track_names=("b", "a"),
    )
    # Frame 1 alone swaps its two tracks: the keypoints of slot 0 are b's.
    keypoints = first.keypoints.copy()
    keypoints[1] = first.keypoints[1, ::-1]
    second = PredictionArrays(
        keypoints=keypoints,
        point_scores=first.point_scores,
        instance_scores=first.instance_scores,
        present=first.present,
        track_names=first.track_names,
    )

    comparison = compare_predictions(first, second, tracked=True)

    tracks = [
        (d.frame, d.instance) for d in comparison.differences if d.kind == "track"
    ]
    assert tracks == [(1, "a"), (1, "b")]
    assert "frame 1" in str(comparison.differences[0])
    assert compare_predictions(first, swapped_names, tracked=True).outcome == "equal"


def test_a_changed_count_names_the_instance_one_side_lacks_and_stops() -> None:
    first = _arrays()
    present = first.present.copy()
    present[1, 1] = False
    second = PredictionArrays(
        keypoints=first.keypoints,
        point_scores=first.point_scores,
        instance_scores=first.instance_scores,
        present=present,
        track_names=first.track_names,
    )

    comparison = compare_predictions(first, second, tracked=True)

    counts = [d for d in comparison.differences if d.kind == "count"]
    assert [(d.frame, d.instance) for d in counts] == [(1, "b")]
    assert "2 instances" in counts[0].detail
    assert "1 instance" in counts[0].detail
    assert comparison.outcome == "stop"


def test_a_frame_one_side_lacks_is_a_changed_count() -> None:
    first = _arrays()
    second = PredictionArrays(
        keypoints=first.keypoints[:2],
        point_scores=first.point_scores[:2],
        instance_scores=first.instance_scores[:2],
        present=first.present[:2],
        track_names=first.track_names,
    )

    comparison = compare_predictions(first, second, tracked=True)

    assert [(d.kind, d.frame) for d in comparison.differences] == [
        ("count", 2),
        ("count", 2),
    ]
    assert comparison.outcome == "stop"


def test_untracked_instances_are_matched_by_order_and_named_by_slot() -> None:
    first = _arrays(names=())
    second = _moved(first, frame=0, slot=1, by=3e-3)

    comparison = compare_predictions(first, second, tracked=False)

    assert [(d.kind, d.frame, d.instance) for d in comparison.differences] == [
        ("keypoint", 0, "slot 1")
    ]
    assert "instance slot 1" in str(comparison.differences[0])


def test_tracked_instances_are_matched_by_name_not_by_slot() -> None:
    first = _arrays()
    reordered = PredictionArrays(
        keypoints=first.keypoints[:, ::-1],
        point_scores=first.point_scores[:, ::-1],
        instance_scores=first.instance_scores[:, ::-1],
        present=first.present[:, ::-1],
        track_names=("b", "a"),
    )

    comparison = compare_predictions(first, reordered, tracked=True)

    assert comparison.differences == []


def test_scores_beyond_one_millionth_are_reported() -> None:
    first = _arrays()
    point_scores = first.point_scores.copy()
    point_scores[0, 1, 2] += 2e-6
    instance_scores = first.instance_scores.copy()
    instance_scores[2, 0] -= 3e-6
    second = PredictionArrays(
        keypoints=first.keypoints,
        point_scores=point_scores,
        instance_scores=instance_scores,
        present=first.present,
        track_names=first.track_names,
    )

    comparison = compare_predictions(first, second, tracked=True)

    assert [(d.kind, d.frame, d.instance) for d in comparison.differences] == [
        ("point_score", 0, "b"),
        ("instance_score", 2, "a"),
    ]
    assert comparison.max_point_score_difference == pytest.approx(2e-6)
    assert comparison.max_instance_score_difference == pytest.approx(3e-6)
    assert comparison.outcome == "differences"


def test_arrays_of_different_skeletons_are_refused() -> None:
    first = _arrays()
    second = PredictionArrays(
        keypoints=first.keypoints[:, :, :2],
        point_scores=first.point_scores[:, :, :2],
        instance_scores=first.instance_scores,
        present=first.present,
        track_names=first.track_names,
    )

    with pytest.raises(ValueError, match="4 nodes.*2 nodes"):
        _ = compare_predictions(first, second, tracked=True)


def _write_analysis(path: Path, names: list[bytes]) -> npt.NDArray[np.float64]:
    """Write an analysis file in the matlab layout: 2 tracks, 3 frames, 4 nodes."""
    tracks = np.arange(2 * 2 * _NODES * _FRAMES, dtype=np.float64).reshape(
        2, 2, _NODES, _FRAMES
    )
    with h5py.File(path, "w") as handle:
        for name, data, dims in (
            ("tracks", tracks, ["track", "xy", "node", "frame"]),
            (
                "point_scores",
                np.full((2, _NODES, _FRAMES), 0.5),
                ["track", "node", "frame"],
            ),
            ("instance_scores", np.full((2, _FRAMES), 0.25), ["track", "frame"]),
            ("track_occupancy", np.array([[1, 1], [1, 0], [1, 1]]), ["frame", "track"]),
        ):
            dataset = handle.create_dataset(name, data=data)
            dataset.attrs["dims"] = json.dumps(dims)
        _ = handle.create_dataset("track_names", data=np.array(names))
    return tracks


def test_an_analysis_export_is_read_into_frame_track_node_xy_order(
    tmp_path: Path,
) -> None:
    path = tmp_path / "predicted.analysis.h5"
    stored = _write_analysis(path, [b"left", b"right"])

    arrays = read_analysis_arrays(path)

    assert arrays.keypoints.shape == (_FRAMES, 2, _NODES, 2)
    assert arrays.point_scores.shape == (_FRAMES, 2, _NODES)
    assert arrays.instance_scores.shape == (_FRAMES, 2)
    assert arrays.track_names == ("left", "right")
    assert arrays.present.tolist() == [[True, True], [True, False], [True, True]]
    # tracks[track, xy, node, frame] moves to keypoints[frame, track, node, xy].
    assert arrays.keypoints[2, 1, 3, 1] == stored[1, 1, 3, 2]
    assert arrays.keypoints[0, 0, 0, 0] == stored[0, 0, 0, 0]
    assert arrays.keypoints[1, 0, 2, 1] == stored[0, 1, 2, 1]


def test_the_summary_lists_each_run_with_its_gate_outcome() -> None:
    comparison = compare_predictions(
        _arrays(), _moved(_arrays(), frame=1, slot=1, by=2e-3), tracked=True
    )
    run = ReportRun(
        case="bottomup-tracked",
        device="cpu",
        input_label="a clip",
        seconds_predict=1.5,
        seconds_track=1.25,
        argv_predict=["predict", "-i", "clip.mp4"],
        argv_track=["track", "-i", "clip.mp4"],
        comparison=report_comparison(comparison),
    )

    text = summary_markdown([run])

    assert "bottomup-tracked" in text
    assert "cpu" in text
    assert "differences" in text
    assert "frame 1" in text
    assert "instance b" in text


def _write_slp(
    path: Path, instances: int, *, per_frame: Sequence[int] | None = None
) -> Path:
    """Write a ``.slp``-layout HDF5 file of *instances* instances.

    The ``instances`` dataset has one row per instance. The ``frames`` dataset has
    one row per entry of *per_frame*, which names how many instances the frame at
    that index holds, or one frame that holds them all when it is ``None``.
    """
    counts = [instances] if per_frame is None else list(per_frame)
    assert sum(counts) == instances
    ends = np.cumsum(counts)
    frames = np.zeros(
        len(counts),
        dtype=[
            ("frame_id", "<u8"),
            ("video", "<u4"),
            ("frame_idx", "<u8"),
            ("instance_id_start", "<u8"),
            ("instance_id_end", "<u8"),
        ],
    )
    frames["frame_id"] = np.arange(len(counts))
    frames["frame_idx"] = np.arange(len(counts))
    frames["instance_id_start"] = ends - counts
    frames["instance_id_end"] = ends
    with h5py.File(path, "w") as handle:
        rows = np.zeros(instances, dtype=[("instance_id", "<i8"), ("score", "<f4")])
        _ = handle.create_dataset("instances", data=rows)
        _ = handle.create_dataset("frames", data=frames)
    return path


def test_the_instances_of_a_slp_are_counted_from_its_instances_dataset(
    tmp_path: Path,
) -> None:
    assert count_instances(_write_slp(tmp_path / "none.slp", 0)) == 0
    assert count_instances(_write_slp(tmp_path / "three.slp", 3)) == 3


def test_a_file_without_an_instances_dataset_is_not_a_slp(tmp_path: Path) -> None:
    path = tmp_path / "other.slp"
    with h5py.File(path, "w") as handle:
        _ = handle.create_dataset("frames", data=np.zeros(1))

    with pytest.raises(ValueError, match="not a SLEAP labels file"):
        _ = count_instances(path)


def test_outputs_that_both_hold_instances_are_accepted(tmp_path: Path) -> None:
    refuse_empty_predictions(
        "bottomup-tracked",
        "cpu",
        track=_write_slp(tmp_path / "track.slp", 2),
        predict=_write_slp(tmp_path / "predict.slp", 2),
    )


def test_two_outputs_without_instances_are_refused_naming_case_device_and_verbs(
    tmp_path: Path,
) -> None:
    with pytest.raises(EmptyPredictionsError) as raised:
        refuse_empty_predictions(
            "single-instance",
            "cuda:1",
            track=_write_slp(tmp_path / "track.slp", 0),
            predict=_write_slp(tmp_path / "predict.slp", 0),
        )

    message = str(raised.value)
    assert "single-instance" in message
    assert "cuda:1" in message
    assert "track and predict" in message
    assert "no instances" in message


@pytest.mark.parametrize(
    ("track_count", "predict_count", "empty", "full"),
    [(0, 2, "track", "predict"), (3, 0, "predict", "track")],
)
def test_one_output_without_instances_is_refused_as_a_changed_count(
    tmp_path: Path, track_count: int, predict_count: int, empty: str, full: str
) -> None:
    with pytest.raises(EmptyPredictionsError) as raised:
        refuse_empty_predictions(
            "topdown-tracked",
            "cpu",
            track=_write_slp(tmp_path / "track.slp", track_count),
            predict=_write_slp(tmp_path / "predict.slp", predict_count),
        )

    message = str(raised.value)
    assert "topdown-tracked" in message
    assert "cpu" in message
    assert "changed instance count" in message
    assert f"{empty} wrote no instances" in message
    assert f"{full} wrote {max(track_count, predict_count)}" in message


def _empty_verb_outputs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make both verbs write a ``.slp`` with no instances and fail any export."""

    def run_verb(argv: list[str], log: Path) -> float:
        _ = _write_slp(Path(argv[argv.index("-o") + 1]), 0)
        return 0.0

    def export(predicted: Path, exported: Path) -> Path:
        raise AssertionError(f"exported {predicted} to {exported}")

    monkeypatch.setattr(parity, "_run_verb", run_verb)
    monkeypatch.setattr(parity, "run_sleap_analysis_export", export)


def test_a_case_whose_outputs_are_empty_is_refused_before_the_analysis_export(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _empty_verb_outputs(monkeypatch)

    with pytest.raises(EmptyPredictionsError, match="bottomup-tracked on cpu"):
        _ = parity.run_case(
            "bottomup-tracked",
            video=tmp_path / "clip.mp4",
            images_directory=None,
            models=[tmp_path / "model"],
            device="cpu",
            frames=None,
            max_tracks=None,
            out=tmp_path / "scratch",
            input_label="a clip",
        )


def test_the_script_exits_nonzero_and_writes_no_report_for_an_empty_case(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _empty_verb_outputs(monkeypatch)

    class Probe:
        sleap_nn_version = "0.1.0"

    monkeypatch.setattr(parity, "probe_sleap", lambda: Probe())
    report = tmp_path / "parity.json"
    summary = tmp_path / "parity.md"

    with pytest.raises(SystemExit) as raised:
        _ = parity.main(
            [
                "--case",
                "bottomup-tracked",
                "--video",
                str(tmp_path / "clip.mp4"),
                "--model",
                str(tmp_path / "model"),
                "--device",
                "cpu",
                "--out",
                str(tmp_path / "scratch"),
                "--report",
                str(report),
                "--summary",
                str(summary),
                "--input-label",
                "a clip",
            ]
        )

    assert raised.value.code != 0
    assert "bottomup-tracked on cpu" in capsys.readouterr().err
    assert not report.exists()
    assert not summary.exists()


def test_the_instances_of_each_frame_are_counted_from_the_frames_dataset(
    tmp_path: Path,
) -> None:
    path = _write_slp(tmp_path / "frames.slp", 3, per_frame=[2, 0, 1])

    assert frame_instance_counts(path) == {0: 2, 1: 0, 2: 1}


def test_equal_totals_with_different_frame_counts_are_changed_counts(
    tmp_path: Path,
) -> None:
    track = _write_slp(tmp_path / "track.slp", 3, per_frame=[2, 1, 0])
    predict = _write_slp(tmp_path / "predict.slp", 3, per_frame=[1, 1, 1])
    assert count_instances(track) == count_instances(predict)
    comparison = compare_predictions(_arrays(), _arrays(), tracked=True)

    merged = add_frame_count_differences(
        comparison, frame_instance_counts(track), frame_instance_counts(predict)
    )

    counts = [(d.kind, d.frame, d.instance) for d in merged.differences]
    assert counts == [("count", 0, "the frame"), ("count", 2, "the frame")]
    assert "2 instances" in merged.differences[0].detail
    assert "1 instance" in merged.differences[0].detail
    assert merged.outcome == "stop"
    assert (merged.instances_first, merged.instances_second) == (3, 3)
    assert comparison.differences == []


def test_a_frame_that_the_comparison_already_reports_is_not_reported_again() -> None:
    first = _arrays()
    present = first.present.copy()
    present[1, 1] = False
    second = PredictionArrays(
        keypoints=first.keypoints,
        point_scores=first.point_scores,
        instance_scores=first.instance_scores,
        present=present,
        track_names=first.track_names,
    )
    comparison = compare_predictions(first, second, tracked=True)

    merged = add_frame_count_differences(
        comparison, {0: 2, 1: 2, 2: 2}, {0: 2, 1: 1, 2: 1}
    )

    counts = [(d.frame, d.instance) for d in merged.differences if d.kind == "count"]
    assert counts == [(1, "b"), (2, "the frame")]


def test_a_frame_that_one_file_lacks_holds_no_instances_there() -> None:
    comparison = compare_predictions(_arrays(), _arrays(), tracked=True)

    merged = add_frame_count_differences(comparison, {0: 2, 1: 1}, {0: 2})

    assert [(d.frame, d.kind) for d in merged.differences] == [(1, "count")]


def test_a_tracked_case_whose_frame_counts_differ_stops_though_the_arrays_agree(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def run_verb(argv: list[str], log: Path) -> float:
        output = Path(argv[argv.index("-o") + 1])
        _ = _write_slp(output, 3, per_frame=[2, 1] if argv[0] == "track" else [1, 2])
        return 0.5

    def export(predicted: Path, exported: Path) -> Path:
        return exported

    monkeypatch.setattr(parity, "_run_verb", run_verb)
    monkeypatch.setattr(parity, "run_sleap_analysis_export", export)

    def read_arrays(_path: Path) -> PredictionArrays:
        return _arrays()

    monkeypatch.setattr(parity, "read_analysis_arrays", read_arrays)

    run = parity.run_case(
        "bottomup-tracked",
        video=tmp_path / "clip.mp4",
        images_directory=None,
        models=[tmp_path / "model"],
        device="cpu",
        frames=None,
        max_tracks=None,
        out=tmp_path / "scratch",
        input_label="a clip",
    )

    assert run.comparison.outcome == "stop"
    assert run.comparison.difference_counts == {"count": 2}
    assert [d.frame for d in run.comparison.differences] == [0, 1]


def test_existing_outputs_are_compared_by_frame_without_running_sleap_nn(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    track = _write_slp(tmp_path / "track.slp", 3, per_frame=[2, 1])
    predict = _write_slp(tmp_path / "predict.slp", 3, per_frame=[1, 2])

    differences = compare_existing(track, predict)

    assert [d.frame for d in differences] == [0, 1]
    assert parity.main(["--compare-existing", str(track), str(predict)]) == 1
    printed = capsys.readouterr().out
    assert "frame 0" in printed
    assert "frame 1" in printed
    assert parity.main(["--compare-existing", str(track), str(track)]) == 0
    assert "no frame differs" in capsys.readouterr().out


_FAKE_TORCH = """
__version__ = "2.9.1+cu126"


class version:
    cuda = {cuda!r}


class cuda:
    @staticmethod
    def is_available():
        return {available!r}

    @staticmethod
    def get_device_name(index):
        return "GPU " + str(index)
"""


def _run_snippet(
    tmp_path: Path, *, available: bool, device: str = "cuda"
) -> dict[str, object]:
    """Run the environment snippet against a stand-in ``torch`` and return its answer."""
    package = tmp_path / "fake" / "torch"
    package.mkdir(parents=True)
    _ = (package / "__init__.py").write_text(
        _FAKE_TORCH.format(cuda="12.6" if available else None, available=available),
        encoding="utf-8",
    )
    answer = tmp_path / "environment.json"
    _ = subprocess.run(
        [sys.executable, "-c", ENVIRONMENT_SNIPPET, device, str(answer)],
        check=True,
        env={"PYTHONPATH": str(tmp_path / "fake")},
    )
    return json.loads(answer.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("device", "name"),
    [
        ("auto", "GPU 0"),
        ("cuda", "GPU 0"),
        ("cuda:1", "GPU 1"),
        ("1", "GPU 1"),
    ],
)
def test_the_environment_snippet_names_the_gpu_the_device_selects(
    tmp_path: Path, device: str, name: str
) -> None:
    found = RunEnvironment.model_validate(
        _run_snippet(tmp_path, available=True, device=device)
    )

    assert found.torch_version == "2.9.1+cu126"
    assert found.cuda_build == "12.6"
    assert found.device_name == name
    assert found.hostname


@pytest.mark.parametrize(("available", "device"), [(False, "auto"), (True, "cpu")])
def test_the_environment_snippet_names_the_cpu_when_the_run_is_on_the_cpu(
    tmp_path: Path, available: bool, device: str
) -> None:
    found = RunEnvironment.model_validate(
        _run_snippet(tmp_path, available=available, device=device)
    )

    assert found.device_name
    assert not found.device_name.startswith("GPU ")


def test_the_device_of_a_run_is_passed_to_the_environment_snippet(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[Sequence[Path | str]] = []

    def publish(
        invocation: Sequence[str],
        snippet: str,
        inputs: Sequence[Path | str],
        out: Path,
        **_options: object,
    ) -> tuple[str, str]:
        seen.append(inputs)
        _ = out.write_text(_ENVIRONMENT.model_dump_json(), encoding="utf-8")
        return "", ""

    monkeypatch.setattr(parity, "publish_from_snippet", publish)

    def invocation(script: str) -> list[str]:
        return [script]

    monkeypatch.setattr(parity, "sleap_invocation", invocation)

    found = gather_environment(tmp_path, "cuda:1")

    assert found == _ENVIRONMENT
    assert seen == [["cuda:1"]]


def _run(
    *,
    environment: RunEnvironment | None = None,
    case: parity.ParityCase = "bottomup-tracked",
    device: str = "cuda",
    note: str | None = None,
) -> ReportRun:
    return ReportRun(
        case=case,
        device=device,
        input_label="a clip",
        seconds_predict=1.5,
        seconds_track=1.25,
        argv_predict=["predict"],
        argv_track=["track"],
        comparison=report_comparison(
            compare_predictions(_arrays(), _arrays(), tracked=True)
        ),
        environment=environment,
        note=note,
    )


def test_the_summary_prints_the_environment_of_a_run() -> None:
    text = summary_markdown([_run(environment=_ENVIRONMENT)])

    assert "torch 2.9.1+cu126" in text
    assert "CUDA 12.6" in text
    assert "NVIDIA RTX 6000 Ada" in text
    assert "gpu-box-3" in text


def test_a_cpu_environment_prints_no_cuda_build() -> None:
    cpu = RunEnvironment(
        torch_version="2.9.1", cuda_build=None, device_name="a cpu", hostname="box"
    )

    text = summary_markdown([_run(environment=cpu)])

    assert "no CUDA" in text


def test_a_report_row_without_an_environment_still_loads(tmp_path: Path) -> None:
    row = json.loads(_run(environment=None).model_dump_json())
    del row["environment"]
    path = tmp_path / "parity.json"
    _ = path.write_text(
        json.dumps({"sleap_nn_version": "0.3.5", "runs": [row]}), encoding="utf-8"
    )

    report = read_report(path, "0.3.5")

    assert report.runs[0].environment is None
    assert "Environment" not in summary_markdown(report.runs)


def test_a_run_records_the_environment_it_ran_in(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def run_verb(argv: list[str], log: Path) -> float:
        _ = _write_slp(Path(argv[argv.index("-o") + 1]), 2, per_frame=[1, 1])
        return 0.5

    def export(predicted: Path, exported: Path) -> Path:
        return exported

    def read_arrays(_path: Path) -> PredictionArrays:
        return _arrays()

    monkeypatch.setattr(parity, "_run_verb", run_verb)
    monkeypatch.setattr(parity, "run_sleap_analysis_export", export)
    monkeypatch.setattr(parity, "read_analysis_arrays", read_arrays)

    run = parity.run_case(
        "bottomup-tracked",
        video=tmp_path / "clip.mp4",
        images_directory=None,
        models=[tmp_path / "model"],
        device="cuda",
        frames=None,
        max_tracks=None,
        out=tmp_path / "scratch",
        input_label="a clip",
    )

    assert run.environment == _ENVIRONMENT


def test_the_summary_prints_the_note_of_a_run() -> None:
    text = summary_markdown([_run(note="the cuda kernels differ by 0.2 px")])

    assert "Note: the cuda kernels differ by 0.2 px." in text
    assert "Note:" not in summary_markdown([_run()])


def test_a_rerun_keeps_the_note_of_the_row_it_replaces_unless_it_has_its_own() -> None:
    report = Report(
        sleap_nn_version="0.3.5",
        runs=[
            _run(note="a cause"),
            _run(case="frames", note="another cause"),
        ],
    )

    kept = report_with_run(report, _run())
    replaced = report_with_run(report, _run(note="a new cause"))

    assert [(r.case, r.note) for r in kept.runs] == [
        ("frames", "another cause"),
        ("bottomup-tracked", "a cause"),
    ]
    assert replaced.runs[-1].note == "a new cause"
    assert report.runs[0].note == "a cause"


def test_a_note_is_set_on_the_row_of_its_case_and_device() -> None:
    report = Report(
        sleap_nn_version="0.3.5",
        runs=[_run(device="cpu"), _run(device="cuda")],
    )

    noted = report_with_note(report, "bottomup-tracked", "cuda", "a cause")

    assert [r.note for r in noted.runs] == [None, "a cause"]
    assert report_with_note(noted, "bottomup-tracked", "cuda", "").runs[1].note is None
    with pytest.raises(ValueError, match="no run of frames on cuda"):
        _ = report_with_note(report, "frames", "cuda", "a cause")


def _no_sleap_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    def probe() -> object:
        raise AssertionError("the SLEAP environment was probed")

    monkeypatch.setattr(parity, "probe_sleap", probe)


def test_the_summary_is_rewritten_from_the_report_without_running_a_case(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _no_sleap_environment(monkeypatch)
    report = tmp_path / "parity.json"
    summary = tmp_path / "parity.md"
    _ = report.write_text(
        Report(sleap_nn_version="0.3.5", runs=[_run(note="a cause")]).model_dump_json(),
        encoding="utf-8",
    )

    status = parity.main(
        ["--summary-only", "--report", str(report), "--summary", str(summary)]
    )

    assert status == 0
    assert "Note: a cause." in summary.read_text(encoding="utf-8")


def test_a_note_is_added_to_an_existing_row_and_survives_the_next_rewrite(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _no_sleap_environment(monkeypatch)
    report = tmp_path / "parity.json"
    summary = tmp_path / "parity.md"
    _ = report.write_text(
        Report(sleap_nn_version="0.3.5", runs=[_run()]).model_dump_json(),
        encoding="utf-8",
    )
    arguments = ["--summary-only", "--report", str(report), "--summary", str(summary)]

    _ = parity.main(
        [
            *arguments,
            "--case",
            "bottomup-tracked",
            "--device",
            "cuda",
            "--note",
            "a cause",
        ]
    )
    _ = parity.main(arguments)

    assert read_report(report, "0.3.5").runs[0].note == "a cause"
    assert "Note: a cause." in summary.read_text(encoding="utf-8")


def test_summary_only_refuses_a_note_without_its_row_and_any_case_argument(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _no_sleap_environment(monkeypatch)
    base = [
        "--summary-only",
        "--report",
        str(tmp_path / "parity.json"),
        "--summary",
        str(tmp_path / "parity.md"),
    ]

    for extra in (["--note", "x"], ["--video", "clip.mp4"], ["--case", "frames"]):
        with pytest.raises(SystemExit) as raised:
            _ = parity.main([*base, *extra])
        assert raised.value.code == 2


def test_a_rerun_through_the_script_keeps_the_note_of_its_row(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class Probe:
        sleap_nn_version = "0.3.5"

    def run_case(*_arguments: object, **_options: object) -> ReportRun:
        return _run()

    monkeypatch.setattr(parity, "probe_sleap", lambda: Probe())
    monkeypatch.setattr(parity, "run_case", run_case)
    report = tmp_path / "parity.json"
    command = [
        "--case",
        "bottomup-tracked",
        "--video",
        "clip.mp4",
        "--model",
        "model",
        "--device",
        "cuda",
        "--out",
        str(tmp_path / "scratch"),
        "--report",
        str(report),
        "--input-label",
        "a clip",
    ]

    _ = parity.main([*command, "--note", "a cause"])
    _ = parity.main(command)

    assert [r.note for r in read_report(report, "0.3.5").runs] == ["a cause"]
