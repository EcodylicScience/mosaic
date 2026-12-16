"""What a reader is responsible for deciding, asserted per source.

A reader answers, for one format, the questions the representation asks: where
the image is, how big, which instances, and per keypoint whether it was placed.
The interesting cases are all where a source says something the representation
does not say the same way -- and those decisions belong to the reader, so this
is where they are pinned rather than in whichever emitter meets them first.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from mosaic.core.annotations.readers import read_coco_keypoints
from mosaic.core.annotations.readers.coco import IdentityKey


def _coco(tmp_path: Path, **overrides: Any) -> Path:
    """A minimal single-category COCO file, overridable per test."""
    document: dict[str, Any] = {
        "images": [
            {"id": 1, "file_name": "a.png", "width": 100, "height": 80},
            {"id": 2, "file_name": "b.png", "width": 100, "height": 80},
        ],
        "annotations": [
            {
                "id": 11,
                "image_id": 1,
                "category_id": 1,
                "bbox": [10.0, 20.0, 30.0, 40.0],
                "keypoints": [10.0, 20.0, 2, 15.0, 25.0, 1, 0.0, 0.0, 0],
            }
        ],
        "categories": [
            {
                "id": 1,
                "name": "mouse",
                "keypoints": ["nose", "thorax", "tail"],
                # COCO indexes skeleton endpoints from one.
                "skeleton": [[1, 2], [2, 3]],
            }
        ],
    }
    document.update(overrides)
    path = tmp_path / "annotations.json"
    _ = path.write_text(json.dumps(document))
    return path


# --- COCO -------------------------------------------------------------------


def test_the_schema_comes_from_the_category(tmp_path: Path) -> None:
    annotations = read_coco_keypoints(_coco(tmp_path), tmp_path / "images")
    assert annotations.schema.names == ("nose", "thorax", "tail")
    assert annotations.schema.skeleton == ((0, 1), (1, 2)), "read back zero-based"
    assert annotations.categories == ("mouse",)
    assert annotations.source_format == "coco"


def test_an_unlabelled_keypoint_does_not_keep_its_filler_coordinates(
    tmp_path: Path,
) -> None:
    """COCO writes ``(0, 0, 0)``; those are not a position at the origin.

    Kept, they drag an instance's box corner to the top-left of the image --
    which is the defect the NaN convention exists to prevent, so the reader is
    where it has to be stopped.
    """
    annotations = read_coco_keypoints(_coco(tmp_path), tmp_path / "images")
    tail = annotations.frames[0].objects[0].keypoints[2]
    assert tail.visibility == 0
    assert math.isnan(tail.x) and math.isnan(tail.y)
    assert not tail.is_placed


def test_occlusion_survives_as_the_middle_value(tmp_path: Path) -> None:
    """A reader that collapsed 1 into 2 or 0 would lose what COCO recorded."""
    annotations = read_coco_keypoints(_coco(tmp_path), tmp_path / "images")
    assert [k.visibility for k in annotations.frames[0].objects[0].keypoints] == [
        2,
        1,
        0,
    ]


def test_a_source_box_is_carried_rather_than_recomputed(tmp_path: Path) -> None:
    annotations = read_coco_keypoints(_coco(tmp_path), tmp_path / "images")
    bbox = annotations.frames[0].objects[0].bbox
    assert bbox is not None
    assert (bbox.x, bbox.y, bbox.width, bbox.height) == (10.0, 20.0, 30.0, 40.0)


def test_an_annotation_without_a_box_leaves_it_to_be_derived(tmp_path: Path) -> None:
    path = _coco(
        tmp_path,
        annotations=[
            {
                "id": 11,
                "image_id": 1,
                "category_id": 1,
                "keypoints": [10.0, 20.0, 2, 15.0, 25.0, 2, 12.0, 30.0, 2],
            }
        ],
    )
    assert read_coco_keypoints(path, tmp_path).frames[0].objects[0].bbox is None


def test_an_image_with_no_annotations_is_still_a_frame(tmp_path: Path) -> None:
    """Looked at and empty is not the same as never looked at."""
    annotations = read_coco_keypoints(_coco(tmp_path), tmp_path / "images")
    assert len(annotations.frames) == 2
    assert len(annotations.annotated_frames) == 1
    assert annotations.frames[1].objects == ()


def test_several_instances_in_one_image_stay_separable(tmp_path: Path) -> None:
    """The axis every existing converter flattens into extra label lines."""
    path = _coco(
        tmp_path,
        annotations=[
            {
                "id": 11,
                "image_id": 1,
                "category_id": 1,
                "keypoints": [1.0, 1.0, 2, 2.0, 2.0, 2, 3.0, 3.0, 2],
            },
            {
                "id": 12,
                "image_id": 1,
                "category_id": 1,
                "keypoints": [4.0, 4.0, 2, 5.0, 5.0, 2, 6.0, 6.0, 2],
            },
        ],
    )
    objects = read_coco_keypoints(path, tmp_path).frames[0].objects
    assert len(objects) == 2
    assert [o.source_id for o in objects] == ["11", "12"]


def test_another_category_is_not_merged_in(tmp_path: Path) -> None:
    """One set has one schema, so reading is a filter and not a union."""
    path = _coco(
        tmp_path,
        annotations=[
            {"id": 11, "image_id": 1, "category_id": 1, "keypoints": [1.0, 1.0, 2] * 3},
            {"id": 99, "image_id": 1, "category_id": 2, "keypoints": [9.0, 9.0, 2] * 2},
        ],
        categories=[
            {"id": 1, "name": "mouse", "keypoints": ["nose", "thorax", "tail"]},
            {"id": 2, "name": "beetle", "keypoints": ["head", "abdomen"]},
        ],
    )
    annotations = read_coco_keypoints(path, tmp_path, category_name="beetle")
    assert annotations.schema.names == ("head", "abdomen")
    assert [o.source_id for o in annotations.frames[0].objects] == ["99"]


def test_an_absent_category_says_which_ones_exist(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"Available: \['mouse'\]"):
        _ = read_coco_keypoints(_coco(tmp_path), tmp_path, category_name="beetle")


def test_a_file_with_no_categories_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="declares no categories"):
        _ = read_coco_keypoints(_coco(tmp_path, categories=[]), tmp_path)


def test_a_keypoint_subset_renumbers_the_skeleton(tmp_path: Path) -> None:
    """Dropping names without remapping leaves edges naming absent positions."""
    annotations = read_coco_keypoints(
        _coco(tmp_path), tmp_path, keypoint_indices=[0, 1]
    )
    assert annotations.schema.names == ("nose", "thorax")
    assert annotations.schema.skeleton == ((0, 1),), "the second edge lost an endpoint"
    assert len(annotations.frames[0].objects[0].keypoints) == 2


def test_a_short_keypoint_list_is_padded_rather_than_misaligned(
    tmp_path: Path,
) -> None:
    """A malformed annotation must not shift every later keypoint by one.

    Density is what the representation enforces, so the reader supplies the
    missing points as absent rather than handing back a short tuple.
    """
    path = _coco(
        tmp_path,
        annotations=[
            {"id": 11, "image_id": 1, "category_id": 1, "keypoints": [1.0, 2.0, 2]}
        ],
    )
    keypoints = read_coco_keypoints(path, tmp_path).frames[0].objects[0].keypoints
    assert len(keypoints) == 3
    assert keypoints[0].is_placed
    assert not keypoints[1].is_placed and not keypoints[2].is_placed


def test_an_annotation_with_no_track_reads_as_no_track(tmp_path: Path) -> None:
    """The default that keeps every COCO file written before this parsing."""
    annotations = read_coco_keypoints(_coco(tmp_path), tmp_path / "images")
    assert annotations.frames[0].objects[0].track_id == ""


@pytest.mark.parametrize(
    ("written", "expected"),
    [("7", "7"), (7, "7"), (0, "0"), (None, "")],
    ids=["string", "integer", "zero", "null"],
)
def test_a_track_id_is_read_however_the_producer_spelled_it(
    tmp_path: Path, written: object, expected: str
) -> None:
    """A number and a null are spellings, not malformed input.

    The representation holds a ``str``, but a producer numbering instances writes
    ``7`` and one marking an untracked instance writes ``null``. Rejecting either
    would stop a file parsing that parsed before this key was read at all --
    strictly worse than losing the identity it carries.
    """
    path = _coco(
        tmp_path,
        annotations=[
            {
                "id": 11,
                "image_id": 1,
                "category_id": 1,
                "track_id": written,
                "keypoints": [1.0, 1.0, 2] * 3,
            }
        ],
    )
    assert read_coco_keypoints(path, tmp_path).frames[0].objects[0].track_id == expected


def test_a_malformed_track_id_is_refused_rather_than_guessed(tmp_path: Path) -> None:
    """Narrowing stops at the two spellings; a list is not one of them."""
    path = _coco(
        tmp_path,
        annotations=[
            {
                "id": 11,
                "image_id": 1,
                "category_id": 1,
                "track_id": ["7"],
                "keypoints": [1.0, 1.0, 2] * 3,
            }
        ],
    )
    with pytest.raises(ValidationError):
        _ = read_coco_keypoints(path, tmp_path)


# --- identity under a foreign producer's key --------------------------------


def _tracked(tmp_path: Path, **identity: Any) -> Path:
    """A one-instance COCO file whose identity sits under the given keys."""
    return _coco(
        tmp_path,
        annotations=[
            {
                "id": 11,
                "image_id": 1,
                "category_id": 1,
                "keypoints": [1.0, 1.0, 2] * 3,
                **identity,
            }
        ],
    )


_FOREIGN_SPELLINGS: list[tuple[IdentityKey, dict[str, Any]]] = [
    ("track_id", {"track_id": 4}),
    ("attributes.track_id", {"attributes": {"track_id": 4}}),
    ("attributes.object_id", {"attributes": {"object_id": 4}}),
    ("instance_id", {"instance_id": 4}),
]


@pytest.mark.parametrize(
    ("key", "written"), _FOREIGN_SPELLINGS, ids=[k for k, _ in _FOREIGN_SPELLINGS]
)
def test_the_named_identity_key_is_the_one_read(
    tmp_path: Path, key: IdentityKey, written: dict[str, Any]
) -> None:
    path = _tracked(tmp_path, **written)
    annotations = read_coco_keypoints(path, tmp_path, identity_key=key)
    assert annotations.frames[0].objects[0].track_id == "4"


@pytest.mark.parametrize(
    ("key", "written"), _FOREIGN_SPELLINGS, ids=[k for k, _ in _FOREIGN_SPELLINGS]
)
def test_an_identity_of_zero_under_any_key_is_not_absent(
    tmp_path: Path, key: IdentityKey, written: dict[str, Any]
) -> None:
    """CVAT numbers tracks from 0, and a falsy value must not read as missing."""
    zero = json.loads(json.dumps(written).replace("4", "0"))
    path = _tracked(tmp_path, **zero)
    annotations = read_coco_keypoints(path, tmp_path, identity_key=key)
    assert annotations.frames[0].objects[0].track_id == "0"


def test_the_default_key_stays_the_top_level_track_id(tmp_path: Path) -> None:
    path = _tracked(tmp_path, track_id="a")
    assert read_coco_keypoints(path, tmp_path).frames[0].objects[0].track_id == "a"


def test_an_attribute_identity_of_a_string_is_kept(tmp_path: Path) -> None:
    path = _tracked(tmp_path, attributes={"object_id": "bee-3"})
    annotations = read_coco_keypoints(
        path, tmp_path, identity_key="attributes.object_id"
    )
    assert annotations.frames[0].objects[0].track_id == "bee-3"


@pytest.mark.parametrize(
    ("found", "written"),
    [
        ("attributes.track_id", {"attributes": {"track_id": 3}}),
        ("attributes.object_id", {"attributes": {"object_id": 3}}),
        ("instance_id", {"instance_id": 3}),
    ],
    ids=["attributes.track_id", "attributes.object_id", "instance_id"],
)
def test_a_file_with_identity_under_another_key_warns_naming_it(
    tmp_path: Path, found: str, written: dict[str, Any]
) -> None:
    """The default read of a foreign file must not drop identity silently."""
    path = _tracked(tmp_path, **written)
    with pytest.warns(UserWarning, match=found) as caught:
        annotations = read_coco_keypoints(path, tmp_path)
    assert annotations.frames[0].objects[0].track_id == ""
    assert "identity_key" in str(caught[0].message)


def test_a_missing_named_key_warns_once_per_file(tmp_path: Path) -> None:
    path = _coco(
        tmp_path,
        annotations=[
            {
                "id": 10 + i,
                "image_id": 1,
                "category_id": 1,
                "keypoints": [1.0, 1.0, 2] * 3,
                "instance_id": i,
            }
            for i in range(3)
        ],
    )
    with pytest.warns(UserWarning, match="instance_id") as caught:
        _ = read_coco_keypoints(path, tmp_path)
    assert len(caught) == 1


def test_naming_the_key_that_carries_identity_does_not_warn(tmp_path: Path) -> None:
    """The ``error`` warnings filter makes any warning here a failure."""
    path = _tracked(tmp_path, instance_id=3)
    _ = read_coco_keypoints(path, tmp_path, identity_key="instance_id")


def test_a_file_with_no_identity_anywhere_does_not_warn(tmp_path: Path) -> None:
    _ = read_coco_keypoints(_coco(tmp_path), tmp_path)


def test_an_unknown_identity_key_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="identity_key"):
        # Hands the reader a key its type forbids, to check the runtime refusal
        # (PRINCIPLES.md#id-refuse-not-guess).
        _ = read_coco_keypoints(
            _coco(tmp_path),
            tmp_path,
            identity_key="object_id",  # pyright: ignore[reportArgumentType]
        )


def test_attributes_that_are_not_an_object_read_as_no_identity(tmp_path: Path) -> None:
    path = _tracked(tmp_path, attributes=["not", "an", "object"])
    annotations = read_coco_keypoints(
        path, tmp_path, identity_key="attributes.track_id"
    )
    assert annotations.frames[0].objects[0].track_id == ""


def test_a_malformed_attribute_identity_is_refused(tmp_path: Path) -> None:
    path = _tracked(tmp_path, attributes={"track_id": ["7"]})
    with pytest.raises(ValidationError):
        _ = read_coco_keypoints(path, tmp_path, identity_key="attributes.track_id")


# --- round trip -------------------------------------------------------------


def test_writing_then_reading_gives_back_the_same_set(tmp_path: Path) -> None:
    """The contract that makes the pair usable as a boundary.

    Anything lost here is lost when mosaic hands an annotation set to a tool
    that speaks COCO -- which is how a ``.slp`` gets built, so this is load
    bearing rather than tidy.
    """
    from mosaic.core.annotations.writers import write_coco_keypoints

    # Two instances on one image, one identified and one not, so the round trip
    # covers both what is carried and what is deliberately absent.
    source = _coco(
        tmp_path,
        annotations=[
            {
                "id": 11,
                "image_id": 1,
                "category_id": 1,
                "track_id": "7",
                "bbox": [10.0, 20.0, 30.0, 40.0],
                "keypoints": [10.0, 20.0, 2, 15.0, 25.0, 1, 0.0, 0.0, 0],
            },
            {
                "id": 12,
                "image_id": 1,
                "category_id": 1,
                "bbox": [50.0, 20.0, 30.0, 40.0],
                "keypoints": [50.0, 20.0, 2, 55.0, 25.0, 2, 60.0, 30.0, 2],
            },
        ],
    )
    original = read_coco_keypoints(source, tmp_path / "images")
    assert [o.track_id for o in original.frames[0].objects] == ["7", ""]

    path = write_coco_keypoints(original, tmp_path / "round" / "ann.json")
    again = read_coco_keypoints(path, tmp_path / "images")

    assert again.schema == original.schema
    assert again.categories == original.categories
    assert [f.image_path for f in again] == [f.image_path for f in original]
    assert [f.width for f in again] == [f.width for f in original]
    for before, after in zip(original.frames, again.frames, strict=True):
        assert len(after.objects) == len(before.objects)
        assert [o.track_id for o in after.objects] == [
            o.track_id for o in before.objects
        ], "identity is the axis a .slp needs and the one a converter drops"
        for a, b in zip(before.objects, after.objects, strict=True):
            assert [k.visibility for k in a.keypoints] == [
                k.visibility for k in b.keypoints
            ]
            assert [k.is_placed for k in a.keypoints] == [
                k.is_placed for k in b.keypoints
            ]
            placed_before = [(k.x, k.y) for k in a.placed_keypoints]
            placed_after = [(k.x, k.y) for k in b.placed_keypoints]
            assert placed_before == placed_after


def test_an_unplaced_keypoint_survives_the_round_trip_as_unplaced(
    tmp_path: Path,
) -> None:
    """COCO has no NaN, so this is the one asymmetry, and it must be undone."""
    from mosaic.core.annotations.writers import write_coco_keypoints

    original = read_coco_keypoints(_coco(tmp_path), tmp_path / "images")
    path = write_coco_keypoints(original, tmp_path / "round" / "ann.json")
    tail = read_coco_keypoints(path, tmp_path).frames[0].objects[0].keypoints[2]

    assert tail.visibility == 0
    assert math.isnan(tail.x), "written as the origin, read back as absent"


def test_the_written_skeleton_uses_cocos_one_based_endpoints(tmp_path: Path) -> None:
    """What makes the file readable by anything other than this reader.

    Both directions being wrong the same way round-trips perfectly and still
    hands every other tool a skeleton shifted by one -- which is how a lost
    edge showed up only once a real sleap-io read the result.
    """
    from mosaic.core.annotations.writers import write_coco_keypoints

    original = read_coco_keypoints(_coco(tmp_path), tmp_path / "images")
    assert original.schema.skeleton == ((0, 1), (1, 2)), "zero-based in memory"

    path = write_coco_keypoints(original, tmp_path / "out" / "ann.json")
    written = json.loads(path.read_text())
    assert written["categories"][0]["skeleton"] == [[1, 2], [2, 3]]


# --- CVAT -------------------------------------------------------------------


def _cvat(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "annotations.xml"
    _ = path.write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n<annotations>\n'
        + body
        + "\n</annotations>\n"
    )
    return path


_TWO_CLASSES = """  <image id="0" name="a.png" width="160" height="120">
    <points label="animal" points="40.0,50.0">
      <attribute name="class">worker</attribute>
    </points>
    <points label="animal" points="60.0,70.0;80.0,90.0">
      <attribute name="class">queen</attribute>
    </points>
  </image>
  <image id="1" name="b.png" width="160" height="120"/>"""


def test_each_clicked_point_is_its_own_instance(tmp_path: Path) -> None:
    """A points element may hold several; each is a separate animal."""
    from mosaic.core.annotations.readers import read_cvat_points

    annotations = read_cvat_points(_cvat(tmp_path, _TWO_CLASSES), tmp_path)
    assert [len(f.objects) for f in annotations.frames] == [3, 0]
    assert annotations.schema.num_keypoints == 1


def test_the_class_attribute_becomes_the_category(tmp_path: Path) -> None:
    from mosaic.core.annotations.readers import read_cvat_points

    annotations = read_cvat_points(_cvat(tmp_path, _TWO_CLASSES), tmp_path)
    assert [o.category for o in annotations.frames[0].objects] == [
        "worker",
        "queen",
        "queen",
    ]
    assert annotations.categories == ("worker", "queen"), "first-seen order"


def test_the_class_order_can_be_fixed_by_the_caller(tmp_path: Path) -> None:
    """First-seen order is stable within one file and not across two."""
    from mosaic.core.annotations.readers import read_cvat_points

    annotations = read_cvat_points(
        _cvat(tmp_path, _TWO_CLASSES), tmp_path, class_names=("queen", "worker")
    )
    assert annotations.category_ids() == {"queen": 0, "worker": 1}


def test_a_cvat_point_is_always_fully_visible(tmp_path: Path) -> None:
    """The limitation, asserted so it is a decision rather than an oversight.

    CVAT carries occluded and outside attributes, but the point converters never
    read them, so every existing dataset means fully-visible. Starting to read
    them would change what those datasets say.
    """
    from mosaic.core.annotations.readers import read_cvat_points

    annotations = read_cvat_points(_cvat(tmp_path, _TWO_CLASSES), tmp_path)
    assert all(
        k.visibility == 2
        for f in annotations.frames
        for o in f.objects
        for k in o.keypoints
    )


def test_an_image_with_no_points_is_still_a_frame(tmp_path: Path) -> None:
    from mosaic.core.annotations.readers import read_cvat_points

    annotations = read_cvat_points(_cvat(tmp_path, _TWO_CLASSES), tmp_path)
    assert len(annotations.frames) == 2
    assert len(annotations.annotated_frames) == 1
