"""The check that a media feature's output table still has the files it names."""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pytest

from mosaic.behavior.visualization_library.helpers import named_files_exist
from mosaic.behavior.visualization_library.interaction_crop import (
    InteractionCropPipeline,
)
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import parquet_reader
from mosaic.core.pipeline._utils import FeatureMeta
from mosaic.core.pipeline.graph import (
    Recipe,
    build_feature,
    execute_step,
    submit_request,
)
from mosaic.core.pipeline.index import feature_run_root
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.types import Result
from tests.helpers import add_tracks_variant, result_run_root, write_h264_mp4


def _table(path: Path, columns: Mapping[str, Sequence[str | None]]) -> Path:
    """Write *columns* as the parquet table *path* and return it."""
    pd.DataFrame(dict(columns)).to_parquet(path)
    return path


def test_an_empty_table_passes(tmp_path: Path) -> None:
    table = _table(tmp_path / "e.parquet", {"video": []})

    assert named_files_exist(table, tmp_path, {"video": "file"})


def test_an_empty_table_without_the_column_passes(tmp_path: Path) -> None:
    table = _table(tmp_path / "e.parquet", {"other": []})

    assert named_files_exist(table, tmp_path, {"video": "file"})


def test_a_table_with_rows_that_lacks_a_column_fails(tmp_path: Path) -> None:
    table = _table(tmp_path / "e.parquet", {"other": ["x"]})

    assert not named_files_exist(table, tmp_path, {"video": "file"})


def test_a_named_file_that_exists_passes(tmp_path: Path) -> None:
    (tmp_path / "a.mp4").write_bytes(b"x")
    table = _table(tmp_path / "e.parquet", {"video": ["a.mp4", "a.mp4"]})

    assert named_files_exist(table, tmp_path, {"video": "file"})


def test_a_missing_file_fails(tmp_path: Path) -> None:
    (tmp_path / "a.mp4").write_bytes(b"x")
    table = _table(tmp_path / "e.parquet", {"video": ["a.mp4", "b.mp4"]})

    assert not named_files_exist(table, tmp_path, {"video": "file"})


def test_a_path_that_many_rows_name_is_checked_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "a.mp4").write_bytes(b"x")
    (tmp_path / "frames").mkdir()
    table = _table(
        tmp_path / "e.parquet",
        {"video": ["a.mp4"] * 500, "frames": ["frames"] * 250 + [None] * 250},
    )
    checked: list[Path] = []
    is_file, is_dir = Path.is_file, Path.is_dir

    def counting_is_file(self: Path) -> bool:
        checked.append(self)
        return is_file(self)

    def counting_is_dir(self: Path) -> bool:
        checked.append(self)
        return is_dir(self)

    monkeypatch.setattr(Path, "is_file", counting_is_file)
    monkeypatch.setattr(Path, "is_dir", counting_is_dir)

    assert named_files_exist(table, tmp_path, {"video": "file", "frames": "dir"})
    assert sorted(checked) == [tmp_path / "a.mp4", tmp_path / "frames"]


def test_a_missing_file_named_only_by_a_late_batch_fails(tmp_path: Path) -> None:
    (tmp_path / "a.mp4").write_bytes(b"x")
    rows = 3 * parquet_reader.DISTINCT_BATCH_ROWS
    table = _table(
        tmp_path / "e.parquet", {"video": ["a.mp4"] * (rows - 1) + ["gone.mp4"]}
    )

    assert not named_files_exist(table, tmp_path, {"video": "file"})


def test_many_distinct_files_are_each_checked(tmp_path: Path) -> None:
    names = [f"v{index:04d}.mp4" for index in range(300)]
    for name in names:
        (tmp_path / name).write_bytes(b"x")
    table = _table(tmp_path / "e.parquet", {"video": names})

    assert named_files_exist(table, tmp_path, {"video": "file"})

    (tmp_path / names[-1]).unlink()

    assert not named_files_exist(table, tmp_path, {"video": "file"})


def test_a_directory_where_a_file_is_declared_fails(tmp_path: Path) -> None:
    (tmp_path / "a.mp4").mkdir()
    table = _table(tmp_path / "e.parquet", {"video": ["a.mp4"]})

    assert not named_files_exist(table, tmp_path, {"video": "file"})


def test_a_declared_directory_must_be_a_directory(tmp_path: Path) -> None:
    (tmp_path / "frames").mkdir()
    (tmp_path / "plain").write_bytes(b"x")

    present = _table(tmp_path / "p.parquet", {"frames": ["frames"]})
    wrong = _table(tmp_path / "w.parquet", {"frames": ["plain"]})
    gone = _table(tmp_path / "g.parquet", {"frames": ["nowhere"]})

    assert named_files_exist(present, tmp_path, {"frames": "dir"})
    assert not named_files_exist(wrong, tmp_path, {"frames": "dir"})
    assert not named_files_exist(gone, tmp_path, {"frames": "dir"})


def test_null_values_are_ignored(tmp_path: Path) -> None:
    (tmp_path / "a.mp4").write_bytes(b"x")
    table = _table(
        tmp_path / "e.parquet",
        {"video": ["a.mp4", None], "frames": [None, None]},
    )

    assert named_files_exist(table, tmp_path, {"video": "file", "frames": "dir"})


def test_a_table_that_cannot_be_read_fails(tmp_path: Path) -> None:
    table = tmp_path / "e.parquet"
    table.write_bytes(b"not a parquet")

    assert not named_files_exist(table, tmp_path, {"video": "file"})


def test_a_missing_table_fails(tmp_path: Path) -> None:
    assert not named_files_exist(tmp_path / "gone.parquet", tmp_path, {"video": "file"})


def _clip_entry(run_root: Path, *, clip_present: bool) -> FeatureMeta:
    """An interaction crop entry in *run_root* naming one clip."""
    run_root.mkdir(parents=True, exist_ok=True)
    if clip_present:
        (run_root / "clip.mp4").write_bytes(b"x")
    out_path = _table(run_root / "g__s.parquet", {"video_path": ["clip.mp4"]})
    return FeatureMeta(group="g", sequence="s", out_path=out_path)


def test_a_fresh_interaction_crop_checks_against_its_run_root(tmp_path: Path) -> None:
    feature = InteractionCropPipeline()
    whole = _clip_entry(tmp_path / "whole", clip_present=True)
    lost = _clip_entry(tmp_path / "lost", clip_present=False)

    assert feature.check_output(whole, tmp_path / "whole")
    assert not feature.check_output(lost, tmp_path / "lost")


def test_an_interaction_crop_with_an_output_root_checks_there(tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    feature = InteractionCropPipeline(params={"output_root": str(elsewhere)})
    run_root = tmp_path / "run"
    meta = _clip_entry(run_root, clip_present=True)

    assert not feature.check_output(meta, run_root)
    (elsewhere / "clip.mp4").write_bytes(b"x")
    assert feature.check_output(meta, run_root)


# --- a media feature whose files are lost is rendered again -------------------

VARIANT = "convert-trex.0.2-1111111111"
SEQUENCES = ("seq_a", "seq_b", "seq_c")
LOST = "seq_b"
SECOND = "seq_c"


@dataclass(frozen=True)
class MediaCase:
    """A media feature, the files it writes for an entry, and how one is lost."""

    slug: str
    params: Mapping[str, object]
    files: Callable[[Path, str], tuple[Path, ...]]
    lose: Callable[[Path, str], None]

    @property
    def storage(self) -> str:
        return f"{self.slug}__from__tracks"


def _overlay_files(root: Path, sequence: str) -> tuple[Path, ...]:
    return (root / f"{sequence}.mp4",)


def _overlay_lose(root: Path, sequence: str) -> None:
    (root / f"{sequence}.mp4").unlink()


def _crop_files(root: Path, sequence: str) -> tuple[Path, ...]:
    entry = root / f"__{sequence}"
    return tuple(
        path
        for i in (0, 1)
        for path in (entry / f"egocentric_id{i}.mp4", entry / f"frames_id{i}")
    )


def _crop_lose_videos(root: Path, sequence: str) -> None:
    for i in (0, 1):
        (root / f"__{sequence}" / f"egocentric_id{i}.mp4").unlink()


def _crop_lose_frames(root: Path, sequence: str) -> None:
    for i in (0, 1):
        shutil.rmtree(root / f"__{sequence}" / f"frames_id{i}")


_CROP_PARAMS = {"crop_size": (24, 24), "center_mode": "xy", "output_mode": "both"}

CASES = {
    "overlay": MediaCase(
        "overlay", {"label_kind": None}, _overlay_files, _overlay_lose
    ),
    "crop-videos": MediaCase(
        "egocentric-crop", _CROP_PARAMS, _crop_files, _crop_lose_videos
    ),
    "crop-frames": MediaCase(
        "egocentric-crop", _CROP_PARAMS, _crop_files, _crop_lose_frames
    ),
}


@pytest.fixture
def recorded(tmp_path: Path, make_media_dataset: Callable[[Path], Dataset]) -> Dataset:
    """A dataset of three entries with tracks and a video each."""
    ds = make_media_dataset((tmp_path / "dataset").resolve())
    ds.roots["features"] = str(Path(ds.base_dir) / "features")
    ds.ensure_roots()
    ds.save()
    add_tracks_variant(ds, VARIANT, *SEQUENCES, n_rows=6, std_format="mosaic_v1")
    media = Path(ds.get_root("media_raw"))
    media.mkdir(parents=True, exist_ok=True)
    for sequence in SEQUENCES:
        write_h264_mp4(media / f"{sequence}.mp4", frames=6)
    ds.index_media([media])
    return ds


def _recipe(case: MediaCase) -> Recipe:
    return Recipe.model_validate(
        {
            "schema_version": 1,
            "name": "a media step",
            "steps": [
                {
                    "id": "media",
                    "type": "feature",
                    "feature": case.slug,
                    "inputs": ["tracks"],
                    "params": dict(case.params),
                }
            ],
        }
    )


def _modified(root: Path, case: MediaCase, sequence: str) -> dict[Path, float]:
    paths = (root / f"{sequence}.parquet", *case.files(root, sequence))
    return {path: os.path.getmtime(path) for path in paths}


@pytest.mark.media
@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_a_default_run_renders_a_lost_entry_again(
    recorded: Dataset, case: MediaCase
) -> None:
    feature = build_feature(case.slug, ["tracks"], dict(case.params))
    first = run_feature(recorded, feature, tracks_run_id=VARIANT, track=False)
    root = result_run_root(recorded, first)
    case.lose(root, LOST)
    kept = _modified(root, case, "seq_a")

    again = run_feature(
        recorded,
        build_feature(case.slug, ["tracks"], dict(case.params)),
        tracks_run_id=VARIANT,
        track=False,
    )

    assert again.run_id == first.run_id
    assert not again.cache_hit
    assert all(path.exists() for path in case.files(root, LOST))
    assert _modified(root, case, "seq_a") == kept


def _step(ds: Dataset, case: MediaCase) -> tuple[str, Path]:
    """Run the media step of *case* once more, returning its state and run root."""
    request = submit_request(ds, _recipe(case)).request
    outcome = execute_step(ds, request, "media")
    assert outcome.run_id is not None
    return outcome.state, feature_run_root(ds, case.storage, outcome.run_id)


@pytest.mark.media
@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_a_complete_step_renders_a_lost_entry_again(
    recorded: Dataset, case: MediaCase
) -> None:
    state, root = _step(recorded, case)
    assert state == "ran"
    case.lose(root, LOST)
    kept = _modified(root, case, "seq_a")

    state, _ = _step(recorded, case)

    assert state == "ran"
    assert all(path.exists() for path in case.files(root, LOST))
    assert _modified(root, case, "seq_a") == kept
    assert _step(recorded, case)[0] == "cached"


@pytest.mark.media
@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_a_step_renders_a_lost_entry_beside_a_lost_parquet(
    recorded: Dataset, case: MediaCase
) -> None:
    _, root = _step(recorded, case)
    case.lose(root, LOST)
    (root / f"{SECOND}.parquet").unlink()
    kept = _modified(root, case, "seq_a")

    state, _ = _step(recorded, case)

    assert state == "ran"
    assert all(path.exists() for path in case.files(root, LOST))
    assert (root / f"{SECOND}.parquet").exists()
    assert _modified(root, case, "seq_a") == kept


# --- the file columns of egocentric-crop -------------------------------------


def _crop_run(ds: Dataset, **params: object) -> tuple[Path, Result]:
    """Run an egocentric crop with *params* over every entry; return its root."""
    feature = build_feature("egocentric-crop", ["tracks"], {**_CROP_PARAMS, **params})
    result = run_feature(ds, feature, tracks_run_id=VARIANT, track=False)
    return result_run_root(ds, result), result


@pytest.mark.media
def test_a_crop_table_names_its_video_and_frame_directory(recorded: Dataset) -> None:
    root, _ = _crop_run(recorded)

    table = pd.read_parquet(root / "seq_a.parquet")

    assert set(table["video"]) == {
        "__seq_a/egocentric_id0.mp4",
        "__seq_a/egocentric_id1.mp4",
    }
    assert set(table["frames"]) == {"__seq_a/frames_id0", "__seq_a/frames_id1"}


@pytest.mark.media
@pytest.mark.parametrize(
    ("mode", "written", "null"),
    [("video", "video", "frames"), ("frames", "frames", "video")],
)
def test_a_crop_table_is_null_where_its_mode_writes_nothing(
    recorded: Dataset, mode: str, written: str, null: str
) -> None:
    root, _ = _crop_run(recorded, output_mode=mode)

    table = pd.read_parquet(root / "seq_a.parquet")

    assert table[written].notna().all()
    assert table[null].isna().all()


@pytest.mark.media
def test_a_crop_under_an_output_root_is_checked_there(
    recorded: Dataset, tmp_path: Path
) -> None:
    elsewhere = tmp_path / "elsewhere"
    root, first = _crop_run(recorded, output_root=str(elsewhere))
    assert (elsewhere / "__seq_b" / "egocentric_id0.mp4").is_file()
    assert not (root / "__seq_b").exists()
    (elsewhere / "__seq_b" / "egocentric_id0.mp4").unlink()

    _, again = _crop_run(recorded, output_root=str(elsewhere))

    assert again.run_id == first.run_id
    assert not again.cache_hit
    assert (elsewhere / "__seq_b" / "egocentric_id0.mp4").is_file()


@pytest.mark.media
def test_a_cached_crop_table_without_the_columns_is_rendered_once(
    recorded: Dataset,
) -> None:
    root, first = _crop_run(recorded)
    for parquet in root.glob("*.parquet"):
        table = pd.read_parquet(parquet).drop(columns=["video", "frames"])
        table.to_parquet(parquet)

    _, once = _crop_run(recorded)
    _, then = _crop_run(recorded)

    assert once.run_id == first.run_id
    assert not once.cache_hit
    assert "video" in pd.read_parquet(root / "seq_a.parquet").columns
    assert then.cache_hit
