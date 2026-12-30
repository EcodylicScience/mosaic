"""Track schemas of an installed distribution, through the ``mosaic`` command.

A distribution declares a pixel schema and a world schema with a converter for
each. Its tables convert, run and derive beside the built-ins, and a machine
without the distribution reads them by the record on their rows: the same commands
give the same run ids and values.
"""

from __future__ import annotations

import json
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from subprocess import CompletedProcess

import pandas as pd

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.tracks_index import read_tracks_index
from mosaic.core.schema import TRACK_SCHEMA_GROUP
from mosaic.core.track_converter import TRACK_CONVERTER_GROUP
from tests.helpers import (
    REPO_ROOT,
    make_dataset,
    run_child,
    run_with_distribution,
    world_track_table,
    write_distribution,
    write_media_index,
    write_trex_npz,
)

FISH = "acme__fish_v1"
WORLD = "acme__world_v1"

PLUGIN = """
import pandas as pd

from mosaic.core.schema import TrackSchema
from mosaic.core.track_converter import TrackConverter

FISH = TrackSchema(name="acme__fish_v1", extends="mosaic_v1")
WORLD = TrackSchema(name="acme__world_v1", extends="mosaic_world_v1")


class FishConverter(TrackConverter):
    src_format = "acme__fish"
    version = "1.0"
    output_schema = "acme__fish_v1"
    carries_tracklets = True

    def convert(self, path, params, hints):
        table = pd.read_csv(path)
        return table.assign(group=hints.group, sequence=hints.sequence or path.stem)


class WorldConverter(FishConverter):
    src_format = "acme__world"
    output_schema = "acme__world_v1"
"""

ENTRY_POINTS = f"""
[{TRACK_SCHEMA_GROUP}]
{FISH} = acme_tracks:FISH
{WORLD} = acme_tracks:WORLD

[{TRACK_CONVERTER_GROUP}]
acme__fish = acme_tracks:FishConverter
acme__world = acme_tracks:WorldConverter
"""

PLANAR = ["--sequences", "fish", "--sequences", "built"]
"""The entries of the ``mosaic_v1`` family, the built-in one and the plugin's."""


def _mosaic(*argv: str) -> list[str]:
    return [sys.executable, "-m", "mosaic", *argv]


def _installed(plugin: Path, argv: Sequence[str]) -> CompletedProcess[str]:
    plugin.mkdir(exist_ok=True)
    return run_with_distribution(plugin, ENTRY_POINTS, {"acme_tracks": PLUGIN}, argv)


def _ok(done: CompletedProcess[str]) -> CompletedProcess[str]:
    assert done.returncode == 0, done.stdout + done.stderr
    return done


INDEX = """
import sys

from mosaic.core.dataset import Dataset

ds = Dataset(manifest_path=sys.argv[1]).load()
for folder, pattern, src_format in (
    ("fish", "*.csv", "acme__fish"),
    ("world", "*.csv", "acme__world"),
    ("trex", "*.npz", "trex_npz"),
):
    ds.index_tracks_raw(
        [ds.base_dir / "raw" / folder], patterns=[pattern], src_format=src_format
    )
"""
"""Indexes the raw files, in a process that knows the plugin's formats."""


def _raw_dataset(root: Path, plugin: Path) -> Dataset:
    """A dataset indexing one raw file of each format: fish, world and TREx."""
    ds = make_dataset(root)
    raw = ds.base_dir / "raw"
    for name in ("fish", "world"):
        table = world_track_table("", name, n_rows=40, n_ids=1)
        if name == "fish":
            table = table.drop(columns=["Z", "poseZ0", "poseZ1", "poseZ2"])
        (raw / name).mkdir(parents=True)
        table.drop(columns=["group", "sequence"]).to_csv(
            raw / name / f"{name}.csv", index=False
        )
    write_trex_npz(raw / "trex" / "built_fish0.npz", n=40)
    # The ops read the camera of each entry off the media index, empty here.
    _ = write_media_index(ds, [])
    _ = _ok(_installed(plugin, [sys.executable, "-c", INDEX, str(ds.manifest_path)]))
    return ds


def _run_ids(ds: Dataset, producer: str) -> set[str]:
    index = read_tracks_index(ds)
    return set(index.loc[index["producer"] == producer, "run_id"].astype(str))


def _outputs(ds: Dataset) -> dict[str, pd.DataFrame]:
    """Each feature output table and each resampled table, by its path in *ds*."""
    index = read_tracks_index(ds)
    resampled = index[index["producer"] == "resample-tracks"]
    paths = [ds.resolve_path(str(path)) for path in resampled["abs_path"]]
    paths += sorted(ds.get_root("features").glob("*/*/*.parquet"))
    return {
        path.relative_to(ds.base_dir).as_posix(): pd.read_parquet(path)
        for path in paths
    }


def _planar_commands(manifest: Path, source: str) -> list[list[str]]:
    params = {"target_fps": 15, "source_tracks_run_id": source}
    return [
        _mosaic("run", "-m", str(manifest), "--feature", "trajectory-smooth", *PLANAR),
        _mosaic(
            "run",
            "-m",
            str(manifest),
            "--kind",
            "resample-tracks",
            "--params",
            json.dumps(params),
            "--entries",
            ":fish",
        ),
    ]


def test_an_installed_schemas_tables_work_the_same_without_the_distribution(
    tmp_path: Path,
) -> None:
    plugin = tmp_path / "plugin"
    ds = _raw_dataset(tmp_path / "ds", plugin)
    _ = _ok(_installed(plugin, _mosaic("convert-tracks", "-m", str(ds.manifest_path))))
    index = read_tracks_index(ds).set_index("sequence")
    assert index.loc["fish", "std_format"] == FISH
    assert index.loc["fish", "std_format_base"] == "mosaic_v1"
    assert index.loc["world", "std_format_space"] == "world_m"
    copy = tmp_path / "without"
    _ = shutil.copytree(ds.base_dir, copy)
    other = Dataset(manifest_path=copy / ds.manifest_path.name).load()

    refused = run_child(
        _mosaic(
            "run",
            "-m",
            str(other.manifest_path),
            "--feature",
            "trajectory-smooth",
            "--sequences",
            "world",
        )
    )
    assert refused.returncode != 0
    assert "schema_family_mismatch" in refused.stdout + refused.stderr

    source = str(index.loc["fish", "run_id"])
    for command in _planar_commands(ds.manifest_path, source):
        _ = _ok(_installed(plugin, command))
    for command in _planar_commands(other.manifest_path, source):
        _ = _ok(run_child(command))

    assert _run_ids(other, "resample-tracks") == _run_ids(ds, "resample-tracks")
    theirs, ours = _outputs(ds), _outputs(other)
    assert sorted(ours) == sorted(theirs)
    assert len(ours) == 3
    for path, table in theirs.items():
        pd.testing.assert_frame_equal(ours[path], table)


def test_a_name_two_distributions_declare_is_refused_and_built_ins_convert(
    tmp_path: Path,
) -> None:
    plugin = tmp_path / "plugin"
    ds = _raw_dataset(tmp_path / "ds", plugin)
    write_distribution(
        plugin,
        f"[{TRACK_SCHEMA_GROUP}]\n{FISH} = acme_other:FISH\n",
        {"acme_other": PLUGIN},
        name="y",
    )

    done = _installed(
        plugin,
        _mosaic(
            "convert-tracks",
            "-m",
            str(ds.manifest_path),
            "--source-format",
            "acme__fish",
        ),
    )

    output = done.stdout + done.stderr
    assert done.returncode != 0
    for distribution in ("x", "y"):
        entry_point = f"entry point '{FISH}' of distribution '{distribution}'"
        assert entry_point in output, output
    _ = _ok(
        _installed(
            plugin,
            _mosaic(
                "convert-tracks",
                "-m",
                str(ds.manifest_path),
                "--source-format",
                "trex_npz",
            ),
        )
    )


def test_a_schema_module_that_raises_is_named(tmp_path: Path) -> None:
    script = (
        "from mosaic.core.schema import refused_track_schemas\n"
        "print(refused_track_schemas()['acme__broken_v1'])"
    )

    done = _ok(
        run_with_distribution(
            tmp_path,
            f"[{TRACK_SCHEMA_GROUP}]\nacme__broken_v1 = acme_broken:SCHEMA\n",
            {"acme_broken": "raise RuntimeError('no such sensor')\n"},
            [sys.executable, "-c", script],
        )
    )

    assert "entry point 'acme__broken_v1' of distribution 'x'" in done.stdout
    assert "no such sensor" in done.stdout


def test_the_reference_pages_leave_installed_schemas_out(tmp_path: Path) -> None:
    script = str(REPO_ROOT / "scripts" / "gen_docs_reference.py")

    # Every page read from a registry. The command page is read from the Typer
    # app, whose spelling of an option follows the installed Typer.
    pages = ("features", "help-cards", "index", "media-steps", "ops", "track-formats")
    argv = [sys.executable, script, "--check"]
    argv += [arg for page in pages for arg in ("--page", page)]

    _ = _ok(_installed(tmp_path / "plugin", argv))
