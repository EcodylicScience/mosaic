"""The CVAT label of a point is the landmark its class is trained on.

A POLO model reports one position per detection, and the position means the
point its class was annotated with. One class holding two labels trains one
class on two landmarks, so the converter refuses it and records each class's
label for the conversion row.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mosaic.tracking.pose_training.converters.cvat_points import (
    convert_cvat_points_polo,
)

_IMAGE = "v0__frame_000000.png"


def _export(tmp_path: Path, points: list[tuple[str, str]]) -> tuple[Path, Path]:
    """Write one image holding one ``<points>`` element per (class, label)."""
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    (images_dir / _IMAGE).write_bytes(b"")
    lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        "<annotations>",
        f'  <image name="{_IMAGE}" width="640" height="480">',
    ]
    for order, (klass, label) in enumerate(points):
        lines.append(f'    <points label="{label}" points="{10 + order}.0,20.0">')
        lines.append(f'      <attribute name="class">{klass}</attribute>')
        lines.append("    </points>")
    lines += ["  </image>", "</annotations>"]
    xml = tmp_path / "annotations.xml"
    xml.write_text("\n".join(lines))
    return xml, images_dir


def test_each_class_reports_the_label_of_its_points(tmp_path: Path) -> None:
    xml, images_dir = _export(
        tmp_path, [("worker", "thorax"), ("queen", "head"), ("worker", "thorax")]
    )

    schema = convert_cvat_points_polo(
        xml,
        images_dir,
        tmp_path / "out",
        radii={"worker": 10.0, "queen": 18.0},
        symlink_images=False,
    )

    assert schema.names == ["worker", "queen"]
    assert schema.point_labels == {0: "thorax", 1: "head"}


def test_a_class_holding_two_labels_is_refused_naming_both(tmp_path: Path) -> None:
    xml, images_dir = _export(
        tmp_path, [("worker", "head"), ("worker", "thorax"), ("queen", "head")]
    )
    out = tmp_path / "out"

    with pytest.raises(ValueError, match=r"(?s)'worker'.*head.*thorax"):
        _ = convert_cvat_points_polo(
            xml,
            images_dir,
            out,
            radii={"worker": 10.0, "queen": 18.0},
            symlink_images=False,
        )

    assert not out.exists()


def test_points_of_a_class_the_caller_left_out_do_not_count(tmp_path: Path) -> None:
    xml, images_dir = _export(
        tmp_path, [("worker", "thorax"), ("queen", "head"), ("queen", "abdomen")]
    )

    schema = convert_cvat_points_polo(
        xml,
        images_dir,
        tmp_path / "out",
        radii={"worker": 10.0},
        class_names=["worker"],
        symlink_images=False,
    )

    assert schema.point_labels == {0: "thorax"}


def test_an_export_without_a_class_attribute_is_one_class(tmp_path: Path) -> None:
    xml, images_dir = _export(tmp_path, [("a", "head"), ("a", "thorax")])

    with pytest.raises(ValueError, match=r"(?s)head.*thorax"):
        _ = convert_cvat_points_polo(
            xml,
            images_dir,
            tmp_path / "out",
            radii={},
            class_attribute=None,
            symlink_images=False,
        )
