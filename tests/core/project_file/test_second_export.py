"""Exporting an imported dataset again."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from mosaic.core.dataset import Dataset, open_dataset
from mosaic.core.manifest import TracksScanSource
from mosaic.core.pipeline.graph import run_pipeline, save_recipe
from mosaic.core.project_file import export_dataset, import_dataset, plan_export
from tests.helpers import make_dataset, outside_dataset, planned_text, round_recipe


def _round_trip(ds: Dataset, folder: Path) -> Dataset:
    """Export *ds* and import it into *folder*, through a file beside it."""
    out = folder.with_suffix(".mosaic")
    _ = export_dataset(ds, out)
    return open_dataset(import_dataset(out, folder).manifest)


def _imported_files(ds: Dataset) -> dict[str, str]:
    """The digest of each file below ``imported/``."""
    folder = ds.base_dir / "imported"
    return {
        path.relative_to(folder).as_posix(): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in folder.rglob("*")
        if path.is_file()
    }


def test_an_imported_dataset_exports_and_plans_as_before(tmp_path: Path) -> None:
    original = outside_dataset(tmp_path / "home")
    _ = run_pipeline(original, round_recipe())
    _ = save_recipe(original.base_dir, round_recipe())
    before = planned_text(original, round_recipe())
    assert {step["status"] for step in json.loads(before)["steps"]} == {"complete"}
    second = _round_trip(original, tmp_path / "second")
    _ = (tmp_path / "home").rename(tmp_path / "gone")
    held = _imported_files(second)
    planned = plan_export(second)
    assert planned.refusals == ()
    assert planned.report.copied_in == ()

    third = _round_trip(second, tmp_path / "third")

    assert planned_text(third, round_recipe()) == before
    assert held
    assert _imported_files(third) == held


def test_a_new_outside_source_of_a_used_id_takes_another_folder(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    for folder, content in (("old", "a\n1\n"), ("new", "a\n2\n")):
        (tmp_path / folder).mkdir()
        _ = (tmp_path / folder / "a.csv").write_text(content)
    source = TracksScanSource(
        id="poses",
        path=str(tmp_path / "old"),
        patterns=("*.csv",),
        src_format="trex_npz",
    )
    ds.add_scan_source(source)
    imported = _round_trip(ds, tmp_path / "second")
    _ = imported.remove_scan_source("tracks", "poses")
    imported.add_scan_source(source.model_copy(update={"path": str(tmp_path / "new")}))

    third = _round_trip(imported, tmp_path / "third")

    [declared] = third.manifest.sources.tracks
    assert declared.path == "imported/tracks/poses-2/new"
    assert (third.base_dir / declared.path / "a.csv").read_text() == "a\n2\n"
    kept = third.base_dir / "imported" / "tracks" / "poses" / "old" / "a.csv"
    assert kept.read_text() == "a\n1\n"
