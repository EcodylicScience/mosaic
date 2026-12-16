"""What the annotation converters actually write, snapshotted before they move.

The seven entry points under ``pose_training/converters/`` had no test of any
kind -- nothing in ``tests/`` imported one. They are also the most duplicated
code in the tree: the usable-images filter is written five times, the
write-label-and-place-image loop four times, negative-patch sampling twice
verbatim, COCO loading three times, and five modules reach into ``cvat_points``'
underscore namespace for the splitter. Deduplicating that is the point of the
work these tests exist to protect, and it cannot be done safely against nothing.

Characterization, not specification. The snapshot records what the converters do
today, bugs included -- it is not a claim that any of it is right. Its job is to
make every behavioral consequence of a refactor *visible*, so a change is either
intended and re-blessed in the same commit, or a defect.

Regenerate the golden file, then read its diff::

    MOSAIC_UPDATE_GOLDEN=1 pytest tests/tracking/pose_training/test_converter_characterization.py

A moved line is a question to answer, never a formality.

What is recorded, and why only this:

* **Label text, exactly.** The coordinates are the output; rounding them would
  hide the class of change most likely to slip through.
* **The full sorted path list.** Which split a file lands in, and the empty-test
  -split removal, are behavior.
* **Arrays by shape, dtype and digest.** The localizer converters emit ``.npy``;
  their negative sampling is seeded (``np.random.RandomState(seed)``), so the
  bytes are reproducible.
* **Images by presence and link kind only.** Their content is the unmodified
  input, and the symlink target is an absolute path into ``tmp_path``.
* **The returned schema.** It is what reaches ``make_data_yaml``, so it is part
  of the contract even though it never touches disk here.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from mosaic.core.annotations.split import split_filenames
from mosaic.tracking.pose_training.converters.coco_keypoints import (
    convert_coco_keypoints,
)
from mosaic.tracking.pose_training.converters.coco_localizer import (
    convert_coco_localizer,
)
from mosaic.tracking.pose_training.converters.coco_points import convert_coco_points
from mosaic.tracking.pose_training.converters.cvat_localizer import (
    convert_cvat_localizer,
)
from mosaic.tracking.pose_training.converters.cvat_points import (
    convert_cvat_points,
    convert_cvat_points_polo,
)
from mosaic.tracking.pose_training.converters.lightning_pose import (
    convert_lightning_pose,
)

from tests.helpers import (
    read_golden,
    regenerate_command,
    updating_golden,
    write_dlc_csv,
    write_golden,
)

GOLDEN = "converter_characterization.json"

# Small enough to read, large enough that a 16px patch fits with room for the
# localizer's negative sampling to have somewhere to go.
_IMG_W = 160
_IMG_H = 120
_PATCH = 16

# Two "videos" of four frames, so ``split_by="group"`` is expressible and the
# default ``__frame`` group key finds something.
_FRAMES: list[tuple[str, int]] = [
    (video, index) for video in ("vidA", "vidB") for index in range(4)
]

# Every converter is called with this split rather than the (0.8, 0.15, 0.05)
# default: eight items under the default give a valid split of zero, which would
# make the snapshot silent about the split boundary that matters most.
_SPLIT: tuple[float, float, float] = (0.5, 0.25, 0.25)
_SEED = 20260731

_KEYPOINTS: tuple[str, ...] = ("nose", "thorax", "abdomen")
_SKELETON: tuple[tuple[int, int], ...] = ((1, 2), (2, 3))


def _image_name(video: str, index: int) -> str:
    return f"{video}__frame_{index:04d}.png"


def _write_images(images_dir: Path) -> None:
    """Deterministic greyscale PNGs -- content is irrelevant, readability is not.

    The localizer converters decode with ``cv2.imread``, so these must be real
    images rather than placeholder bytes.
    """
    import cv2

    images_dir.mkdir(parents=True, exist_ok=True)
    for order, (video, index) in enumerate(_FRAMES):
        frame = np.full((_IMG_H, _IMG_W), (order * 17) % 256, dtype=np.uint8)
        # A brighter block so patches at different points differ from each other.
        frame[20:60, 30:90] = (order * 53) % 256
        cv2.imwrite(str(images_dir / _image_name(video, index)), frame)


def _points_for(order: int) -> tuple[float, float]:
    """A per-frame point, kept well inside the border so no patch is clipped."""
    return 40.0 + order * 8.0, 50.0 + order * 4.0


def _write_coco(path: Path) -> None:
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    for order, (video, index) in enumerate(_FRAMES):
        image_id = order + 1
        images.append(
            {
                "id": image_id,
                "file_name": _image_name(video, index),
                "width": _IMG_W,
                "height": _IMG_H,
            }
        )
        x, y = _points_for(order)
        # Three keypoints, the last deliberately invisible (v=0) so the
        # zero-the-coordinates branch is exercised.
        keypoints = [x, y, 2, x + 12.0, y + 6.0, 2, 0.0, 0.0, 0]
        annotations.append(
            {
                "id": image_id,
                "image_id": image_id,
                "category_id": 1,
                "bbox": [x - 15.0, y - 10.0, 40.0, 28.0],
                "num_keypoints": 2,
                "iscrowd": 0,
                "keypoints": keypoints,
            }
        )
        # Every second image carries a second instance, so the instance axis is
        # visible in the snapshot rather than being assumed absent.
        if order % 2 == 1:
            annotations.append(
                {
                    "id": 100 + image_id,
                    "image_id": image_id,
                    "category_id": 1,
                    "bbox": [x + 20.0, y + 15.0, 30.0, 22.0],
                    "num_keypoints": 3,
                    "iscrowd": 0,
                    "keypoints": [
                        x + 25.0,
                        y + 20.0,
                        2,
                        x + 35.0,
                        y + 26.0,
                        1,
                        x + 30.0,
                        y + 30.0,
                        2,
                    ],
                }
            )
    path.write_text(
        json.dumps(
            {
                "images": images,
                "annotations": annotations,
                "categories": [
                    {
                        "id": 1,
                        "name": "mouse",
                        "keypoints": list(_KEYPOINTS),
                        "skeleton": [list(edge) for edge in _SKELETON],
                    }
                ],
            },
            indent=2,
        )
    )


def _write_cvat(path: Path) -> None:
    parts = ['<?xml version="1.0" encoding="utf-8"?>', "<annotations>"]
    for order, (video, index) in enumerate(_FRAMES):
        x, y = _points_for(order)
        klass = "worker" if order % 2 == 0 else "queen"
        parts.append(
            f'  <image id="{order}" name="{_image_name(video, index)}" '
            f'width="{_IMG_W}" height="{_IMG_H}">'
        )
        parts.append(f'    <points label="animal" points="{x:.1f},{y:.1f}">')
        parts.append(f'      <attribute name="class">{klass}</attribute>')
        parts.append("    </points>")
        # A second element with two semicolon-joined points, so both the
        # multi-point split and the multi-element path are covered.
        parts.append(
            f'    <points label="animal" points="{x + 20:.1f},{y + 12:.1f};'
            f'{x + 30:.1f},{y + 18:.1f}">'
        )
        parts.append('      <attribute name="class">worker</attribute>')
        parts.append("    </points>")
        parts.append("  </image>")
    parts.append("</annotations>")
    path.write_text("\n".join(parts) + "\n")


def _lightning_pose_values() -> npt.NDArray[np.float64]:
    """Return the ``[x, y, likelihood]`` of each keypoint on each frame."""
    values = np.empty((len(_FRAMES), len(_KEYPOINTS), 3))
    for order, _ in enumerate(_FRAMES):
        x, y = _points_for(order)
        for offset, _name in enumerate(_KEYPOINTS):
            # The last keypoint of every third frame falls below the default
            # 0.5 confidence threshold, exercising the vis=0 branch.
            likelihood = 0.2 if (offset == 2 and order % 3 == 0) else 0.9
            values[order, offset] = (x + offset * 9.0, y + offset * 5.0, likelihood)
    return values


def _extracted_frame_records(images_dir: Path) -> list[dict[str, Any]]:
    return [
        {
            "frame_index": order,
            "path": str(images_dir / _image_name(video, index)),
            "width": _IMG_W,
            "height": _IMG_H,
        }
        for order, (video, index) in enumerate(_FRAMES)
    ]


def _digest(payload: bytes) -> str:
    return hashlib.blake2b(payload, digest_size=8).hexdigest()


def _describe_file(path: Path, root: Path) -> dict[str, Any]:
    if path.suffix == ".npy":
        array = np.load(path)
        return {
            "kind": "array",
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "digest": _digest(np.ascontiguousarray(array).tobytes()),
        }
    if path.suffix in {".png", ".jpg", ".jpeg"}:
        # Content is the unmodified input and the symlink target is an absolute
        # path into tmp_path, so only presence and link kind are portable.
        return {"kind": "image", "symlink": path.is_symlink()}
    return {"kind": "text", "text": path.read_text()}


def _snapshot(output_dir: Path, schema: object) -> dict[str, Any]:
    """The comparable form of one converter run.

    Round-tripped through JSON so the comparison is against the same shape the
    golden holds: a schema's ``skeleton`` is a list of tuples in memory and a
    list of lists on disk, and ``radii`` is keyed by ``int`` in memory and by
    ``str`` on disk. Comparing the live object against the parsed file would
    fail on both, every time, for no behavioral reason.
    """
    files: dict[str, dict[str, Any]] = {}
    for path in sorted(output_dir.rglob("*")):
        if path.is_dir():
            continue
        files[path.relative_to(output_dir).as_posix()] = _describe_file(
            path, output_dir
        )
    snapshot = {
        "schema": {
            "type": type(schema).__name__,
            **{
                field: getattr(schema, field)
                for field in ("names", "skeleton", "radii", "thresholds")
                if hasattr(schema, field)
            },
        },
        "files": files,
    }
    parsed: dict[str, Any] = json.loads(json.dumps(snapshot, sort_keys=True))
    return parsed


# --- the seven cases --------------------------------------------------------


def _case_coco_keypoints(sources: dict[str, Any], out: Path) -> object:
    return convert_coco_keypoints(
        sources["coco"], sources["images"], out, split=_SPLIT, seed=_SEED
    )


def _case_coco_keypoints_bbox_from_keypoints(
    sources: dict[str, Any], out: Path
) -> object:
    """``bbox_source="keypoints"`` takes the other branch, and hardcodes tight."""
    return convert_coco_keypoints(
        sources["coco"],
        sources["images"],
        out,
        split=_SPLIT,
        seed=_SEED,
        bbox_source="keypoints",
    )


def _case_coco_points(sources: dict[str, Any], out: Path) -> object:
    return convert_coco_points(
        sources["coco"],
        sources["images"],
        out,
        radii={"mouse": 12.0},
        split=_SPLIT,
        seed=_SEED,
    )


def _case_coco_localizer(sources: dict[str, Any], out: Path) -> object:
    return convert_coco_localizer(
        sources["coco"],
        sources["images"],
        out,
        patch_size=_PATCH,
        min_negative_dist=24.0,
        split=_SPLIT,
        seed=_SEED,
    )


def _case_cvat_points(sources: dict[str, Any], out: Path) -> object:
    return convert_cvat_points(
        sources["cvat"], sources["images"], out, split=_SPLIT, seed=_SEED
    )


def _case_cvat_points_polo(sources: dict[str, Any], out: Path) -> object:
    return convert_cvat_points_polo(
        sources["cvat"],
        sources["images"],
        out,
        radii={"worker": 10.0, "queen": 18.0},
        split=_SPLIT,
        seed=_SEED,
    )


def _case_cvat_localizer(sources: dict[str, Any], out: Path) -> object:
    return convert_cvat_localizer(
        sources["cvat"],
        sources["images"],
        out,
        patch_size=_PATCH,
        min_negative_dist=24.0,
        split=_SPLIT,
        seed=_SEED,
    )


def _case_lightning_pose(sources: dict[str, Any], out: Path) -> object:
    return convert_lightning_pose(
        sources["lp_csv"],
        sources["lp_frames"],
        out,
        img_w=_IMG_W,
        img_h=_IMG_H,
        split=_SPLIT,
        seed=_SEED,
    )


CASES: dict[str, Callable[[dict[str, Any], Path], object]] = {
    "coco_keypoints": _case_coco_keypoints,
    "coco_keypoints_bbox_from_keypoints": _case_coco_keypoints_bbox_from_keypoints,
    "coco_points": _case_coco_points,
    "coco_localizer": _case_coco_localizer,
    "cvat_points": _case_cvat_points,
    "cvat_points_polo": _case_cvat_points_polo,
    "cvat_localizer": _case_cvat_localizer,
    "lightning_pose": _case_lightning_pose,
}


@pytest.fixture
def sources(tmp_path: Path) -> dict[str, Any]:
    images_dir = tmp_path / "images"
    _write_images(images_dir)
    coco = tmp_path / "annotations.json"
    _write_coco(coco)
    cvat = tmp_path / "annotations.xml"
    _write_cvat(cvat)
    lp_csv = tmp_path / "predictions.csv"
    _ = write_dlc_csv(
        lp_csv, _KEYPOINTS, values=_lightning_pose_values(), scorer="heatmap_tracker"
    )
    return {
        "images": images_dir,
        "coco": coco,
        "cvat": cvat,
        "lp_csv": lp_csv,
        "lp_frames": _extracted_frame_records(images_dir),
    }


@pytest.mark.parametrize("case", sorted(CASES))
def test_converter_output_matches_the_snapshot(
    case: str, sources: dict[str, Any], tmp_path: Path
) -> None:
    produced = _snapshot(
        tmp_path / "out" / case,
        CASES[case](sources, tmp_path / "out" / case),
    )

    if updating_golden():
        golden = read_golden(GOLDEN)
        golden[case] = produced
        write_golden(GOLDEN, golden)
        pytest.skip(f"regenerated golden for {case}")

    golden = read_golden(GOLDEN)
    assert case in golden, (
        f"No golden entry for {case!r}. Regenerate with "
        f"`{regenerate_command(__name__)}` and read the diff before committing."
    )
    assert produced == golden[case]


def test_the_golden_covers_every_case() -> None:
    """A case added without a golden entry, or left behind after one is removed."""
    if updating_golden():
        pytest.skip("regenerating")
    assert set(read_golden(GOLDEN)) == set(CASES)


# --- a source that yields nothing to train on --------------------------------


def _elsewhere(sources: dict[str, Any], tmp_path: Path) -> dict[str, Any]:
    """The same annotations, with no image under ``images_dir`` and no CSV row.

    The frame records of ``convert_lightning_pose`` carry their own image paths,
    so what matches nothing there is the frame index.
    """
    empty = tmp_path / "elsewhere"
    empty.mkdir()
    shifted = [
        {**record, "frame_index": record["frame_index"] + 1000}
        for record in sources["lp_frames"]
    ]
    return {**sources, "images": empty, "lp_frames": shifted}


def _annotation_file_key(case: str) -> str:
    if case.startswith("coco"):
        return "coco"
    if case.startswith("cvat"):
        return "cvat"
    return "lp_csv"


def _run_expecting_refusal(
    case: str, sources: dict[str, Any], out: Path, pattern: str
) -> None:
    """Run *case* into an output directory that already holds an earlier run.

    Whatever the earlier run left must survive the refusal untouched, which is
    what a corrected export converted a second time depends on.
    """
    out.mkdir(parents=True)
    (out / "data.yaml").write_text("earlier conversion\n")
    before = sorted(path.relative_to(out) for path in out.rglob("*"))
    with pytest.raises(ValueError, match=pattern):
        _ = CASES[case](sources, out)
    assert sorted(path.relative_to(out) for path in out.rglob("*")) == before
    assert (out / "data.yaml").read_text() == "earlier conversion\n"


@pytest.mark.parametrize("case", sorted(CASES))
def test_a_source_matching_no_image_raises_and_leaves_the_output_alone(
    case: str, sources: dict[str, Any], tmp_path: Path
) -> None:
    unmatched = _elsewhere(sources, tmp_path)
    annotation_file = Path(sources[_annotation_file_key(case)])
    if case == "lightning_pose":
        expected = [
            "no training labels to write",
            re.escape(annotation_file.name),
            "8 frame records",
            "1000, 1001, 1002",
        ]
    else:
        expected = [
            "no training labels to write",
            re.escape(annotation_file.name),
            re.escape(str(unmatched["images"])),
            "8 annotated",
            re.escape(", ".join(_image_name("vidA", index) for index in range(3))),
        ]
    # One alternative per fragment would pass on any one of them; a lookahead
    # per fragment requires every one.
    pattern = "(?s)" + "".join(f"(?=.*{fragment})" for fragment in expected)
    _run_expecting_refusal(case, unmatched, tmp_path / "out" / case, pattern)


def _zero_every_keypoint(coco_path: Path) -> None:
    """Mark every keypoint unplaced, so each instance is skipped as untrainable."""
    coco = json.loads(coco_path.read_text())
    for annotation in coco["annotations"]:
        keypoints = annotation["keypoints"]
        for offset in range(2, len(keypoints), 3):
            keypoints[offset] = 0
    coco_path.write_text(json.dumps(coco))


_NOTHING_WRITTEN: dict[str, Callable[[dict[str, Any], Path], object]] = {
    "coco_keypoints": CASES["coco_keypoints"],
    "coco_points": CASES["coco_points"],
    "coco_localizer": CASES["coco_localizer"],
    "cvat_points": lambda sources, out: convert_cvat_points(
        sources["cvat"],
        sources["images"],
        out,
        class_names=["nobody"],
        split=_SPLIT,
        seed=_SEED,
    ),
    "cvat_points_polo": lambda sources, out: convert_cvat_points_polo(
        sources["cvat"],
        sources["images"],
        out,
        radii={"nobody": 10.0},
        class_names=["nobody"],
        split=_SPLIT,
        seed=_SEED,
    ),
    "cvat_localizer": lambda sources, out: convert_cvat_localizer(
        sources["cvat"],
        sources["images"],
        out,
        class_names=["nobody"],
        patch_size=_PATCH,
        min_negative_dist=24.0,
        split=_SPLIT,
        seed=_SEED,
    ),
    "lightning_pose": lambda sources, out: convert_lightning_pose(
        sources["lp_csv"],
        sources["lp_frames"],
        out,
        img_w=_IMG_W,
        img_h=_IMG_H,
        confidence_threshold=0.95,
        split=_SPLIT,
        seed=_SEED,
    ),
}


@pytest.mark.parametrize("case", sorted(_NOTHING_WRITTEN))
def test_images_that_yield_no_label_raise_and_leave_the_output_alone(
    case: str, sources: dict[str, Any], tmp_path: Path
) -> None:
    _zero_every_keypoint(sources["coco"])
    if case in {"coco_localizer", "cvat_localizer"}:
        pattern = "no positive patch"
    else:
        pattern = "no training labels to write"
    out = tmp_path / "out" / case
    out.mkdir(parents=True)
    (out / "data.yaml").write_text("earlier conversion\n")
    with pytest.raises(ValueError, match=pattern):
        _ = _NOTHING_WRITTEN[case](sources, out)
    assert [path.name for path in out.rglob("*")] == ["data.yaml"]


@pytest.mark.parametrize("case", ["cvat_points", "cvat_points_polo", "cvat_localizer"])
def test_a_class_filter_that_excludes_every_point_names_both_class_lists(
    case: str, sources: dict[str, Any], tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match=r"(?s)nobody.*worker.*queen"):
        _ = _NOTHING_WRITTEN[case](sources, tmp_path / "out")


def test_a_coco_file_with_identity_under_another_key_converts_without_a_warning(
    sources: dict[str, Any], tmp_path: Path
) -> None:
    """A pose dataset has no identity, and the warnings filter makes a warning fail."""
    coco = json.loads(sources["coco"].read_text())
    for annotation in coco["annotations"]:
        annotation["attributes"] = {"track_id": 3}
    sources["coco"].write_text(json.dumps(coco))
    _ = _case_coco_keypoints(sources, tmp_path / "out")


def test_a_nested_image_name_draws_its_split_on_the_name_the_xml_gives(
    sources: dict[str, Any], tmp_path: Path
) -> None:
    """The split key is the XML's ``<image name>``, directories included.

    The tree places an image by its basename, but the draw is made on the full
    name, so a rerun of an export with directories in its names trains on the
    images the run id has always named.
    """
    folder = "cam1"
    nested_images = tmp_path / "nested_images"
    (nested_images / folder).mkdir(parents=True)
    for image in Path(sources["images"]).iterdir():
        (nested_images / folder / image.name).symlink_to(image)
    nested_xml = tmp_path / "nested.xml"
    nested_xml.write_text(
        Path(sources["cvat"]).read_text().replace('name="', f'name="{folder}/')
    )
    raw_names = [f"{folder}/{_image_name(video, index)}" for video, index in _FRAMES]
    drawn, _, _ = split_filenames(raw_names, _SPLIT, _SEED)
    by_basename, _, _ = split_filenames(
        [Path(name).name for name in raw_names], _SPLIT, _SEED
    )
    expected = {Path(name).name: subset for name, subset in drawn.items()}
    assert expected != by_basename

    out = tmp_path / "out" / "nested"
    _ = convert_cvat_points_polo(
        nested_xml,
        nested_images,
        out,
        radii={"worker": 10.0, "queen": 18.0},
        split=_SPLIT,
        seed=_SEED,
    )

    placed = {path.name: path.parent.parent.name for path in out.glob("*/images/*.png")}
    assert placed == expected
