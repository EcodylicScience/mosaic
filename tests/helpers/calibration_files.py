"""Calibration files in the formats of other tools, written from invented cameras."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import cv2

from mosaic.core.cameras import CalibrationFormat, Camera

__all__ = [
    "anipose_entry",
    "anipose_tables",
    "esk_entry",
    "toml_text",
    "write_rig_file",
]


def anipose_entry(camera: Camera) -> dict[str, object]:
    """Return *camera* as one camera table of an anipose file."""
    vector, _ = cv2.Rodrigues(camera.world_to_camera[:3, :3])
    assert camera.image_size is not None
    return {
        "name": camera.name,
        "size": list(camera.image_size),
        "matrix": camera.K.tolist(),
        "distortions": camera.distortion.tolist(),
        "rotation": vector.reshape(-1).tolist(),
        "translation": camera.world_to_camera[:3, 3].tolist(),
    }


def anipose_tables(
    cameras: Mapping[str, Camera], *, error: float | None = 0.25
) -> dict[str, dict[str, object]]:
    """Return the tables of an anipose file, with ``[metadata]`` when *error* is set."""
    tables = {
        f"cam_{index}": anipose_entry(camera)
        for index, camera in enumerate(cameras.values())
    }
    if error is not None:
        tables["metadata"] = {"adjusted": True, "error": error}
    return tables


def toml_text(tables: Mapping[str, Mapping[str, object]]) -> str:
    """Return *tables* as TOML."""
    # JSON writes numbers, strings, booleans and arrays as TOML reads them.
    lines: list[str] = []
    for table, entries in tables.items():
        lines.append(f"[{table}]")
        lines += [f"{key} = {json.dumps(value)}" for key, value in entries.items()]
    return "\n".join(lines) + "\n"


def esk_entry(camera: Camera) -> dict[str, object]:
    """Return *camera* as the entry of an ESK file."""
    return {
        "word2cam": camera.world_to_camera.tolist(),
        "K": camera.K.tolist(),
        "dist": camera.distortion.tolist(),
    }


def write_rig_file(
    directory: Path, format: CalibrationFormat, cameras: Mapping[str, Camera]
) -> Path:
    """Write *cameras* as ``rig.toml`` or ``rig.json`` in *directory*."""
    if format == "anipose":
        path, text = directory / "rig.toml", toml_text(anipose_tables(cameras))
    else:
        document = {name: esk_entry(camera) for name, camera in cameras.items()}
        path, text = directory / "rig.json", json.dumps(document)
    _ = path.write_text(text, encoding="utf-8")
    return path
