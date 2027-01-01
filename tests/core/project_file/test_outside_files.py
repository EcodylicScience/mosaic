"""Exporting a dataset whose videos and raw files lie outside it, and importing it."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core import dataset as dataset_module
from mosaic.core.dataset import Dataset, open_dataset
from mosaic.core.manifest import LabelsScanSource, MediaScanSource, TracksScanSource
from mosaic.core.media.facts_columns import ProbeMetadata
from mosaic.core.pipeline.dataset_indexes import iter_dataset_indexes
from mosaic.core.pipeline.graph import (
    Recipe,
    plan_pipeline,
    run_pipeline,
    save_recipe,
)
from mosaic.core.pipeline.graph.plan import IdentityUnresolved
from mosaic.core.pipeline.ops import run_op
from mosaic.core.project_file import export_dataset, import_dataset, plan_export
from mosaic.core.project_file.documents import ExportRefusedError, IndexUnreadable
from mosaic.core.project_file.path_table import INDEX_PATHS
from tests.helpers import (
    FakeTrainer,
    converting_recipe,
    make_dataset,
    outside_dataset,
    planned_text,
    register_training_run,
    round_recipe,
    require_ffmpeg,
    training_record,
    write_calms21_npy,
    write_h264_mp4,
    write_yolo_dataset,
)

_PAIRS = {"mouse": {"first": 40, "second": 40}}


def _file(path: Path, content: str = "a\n1\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(content)
    return path


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Dataset, Path]]:
    home = tmp_path_factory.mktemp("outside") / "home"
    ds = outside_dataset(home)
    _ = run_pipeline(ds, round_recipe())
    _ = save_recipe(ds.base_dir, round_recipe())
    yield ds, home


def _export(ds: Dataset, tmp_path: Path) -> Path:
    out = tmp_path / "out.mosaic"
    _ = export_dataset(ds, out)
    return out


def _imported(ds: Dataset, tmp_path: Path) -> Dataset:
    result = import_dataset(_export(ds, tmp_path), tmp_path / "imported")
    return open_dataset(result.manifest)


def _rows(index: Path) -> list[dict[str, str]]:
    frame = pd.read_csv(index, dtype=str, keep_default_na=False)
    return [{str(k): str(v) for k, v in row.items()} for _, row in frame.iterrows()]


def test_outside_videos_and_tracks_round_trip(tmp_path: Path) -> None:
    ds = outside_dataset(tmp_path / "home")
    _ = run_pipeline(ds, round_recipe())
    before = planned_text(ds, round_recipe())
    assert {step["status"] for step in json.loads(before)["steps"]} == {"complete"}
    out = _export(ds, tmp_path)
    _ = (tmp_path / "home").rename(tmp_path / "gone")

    imported = open_dataset(import_dataset(out, tmp_path / "imported").manifest)

    assert planned_text(imported, round_recipe()) == before
    base = imported.base_dir
    assert (base / "imported/media/videos/videos/first.mp4").is_file()
    assert (base / "imported/shared/poses/rawdata/train.npy").is_file()


def test_a_scan_after_import_measures_no_plain_video(
    built: tuple[Dataset, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = built[0]
    # A scan of the original settles the rows: a media scan reads entry names
    # from the converted tracks.
    _ = original.scan_media()
    imported = _imported(original, tmp_path)
    indexes = [
        imported.get_root(root) / "index.csv" for root in ("media_raw", "tracks_raw")
    ]
    before = [_rows(index) for index in indexes]
    probed: list[Path] = []
    digested: list[Path] = []
    real_probe = dataset_module.probe_video_metadata
    real_digest = dataset_module.md5_digest
    monkeypatch.setattr(dataset_module, "default_max_workers", lambda: 1)

    def probe(path: Path) -> ProbeMetadata:
        probed.append(path)
        return real_probe(path)

    def digest(path: Path) -> str:
        digested.append(path)
        return real_digest(path)

    monkeypatch.setattr(dataset_module, "probe_video_metadata", probe)
    monkeypatch.setattr(dataset_module, "md5_digest", digest)

    _ = imported.scan_media()
    _ = imported.scan_tracks()
    _ = imported.scan_labels()

    assert (probed, digested) == ([], [])
    after = [_rows(index) for index in indexes]
    for held, found in zip(before, after, strict=True):
        changed = [
            (name, old[name], new[name])
            for old, new in zip(held, found, strict=True)
            for name in old
            if old[name] != new[name]
        ]
        assert changed == []


def test_no_own_index_cell_is_absolute(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    far = tmp_path / "far"
    for root in ("tracks_raw", "labels_raw"):
        index = ds.get_root(root) / "index.csv"
        index.parent.mkdir(parents=True, exist_ok=True)
        _ = index.write_text(f"abs_path\n{_file(far / root / 'a.csv')}\n")
    model = ds.get_root("models") / "train-pose" / "index.csv"
    _ = _file(model, "run_id,data_path\nrun,/elsewhere/data\n")

    imported = _imported(ds, tmp_path)

    plan = plan_export(ds)
    kept = {
        (k.file, k.field, k.path)
        for k in plan.report.kept_paths
        if k.reason == "outside_provenance"
    }
    absolute: set[tuple[str, str, str]] = set()
    for index in iter_dataset_indexes(imported):
        if not index.path.is_file():
            continue
        rows = _rows(index.path)
        relative = index.path.relative_to(imported.base_dir).as_posix()
        for field in (f for fields in INDEX_PATHS.values() for f in fields):
            for row in rows:
                cell = row.get(field.name, "")
                if Path(cell).is_absolute():
                    absolute.add((relative, field.name, cell))
    assert absolute == {("models/train-pose/index.csv", "data_path", "/elsewhere/data")}
    assert absolute <= kept


def test_reconcile_reports_nothing_new(
    built: tuple[Dataset, Path], tmp_path: Path
) -> None:
    ds = built[0]

    def verdicts(dataset: Dataset) -> list[tuple[str, str, str]]:
        return sorted(
            (finding.key, finding.old_address, finding.verdict)
            for finding in dataset.reconcile().findings
        )

    before = verdicts(ds)

    assert verdicts(_imported(ds, tmp_path)) == before


def _train(step: str, data: str, **params: object) -> dict[str, object]:
    return {
        "id": step,
        "type": "op",
        "kind": "train-pose",
        "params": {"data": data, **params},
    }


def _training(steps: list[dict[str, object]]) -> Recipe:
    document = {"schema_version": 1, "name": "training", "steps": steps}
    return Recipe.model_validate(document)


def _finish(ds: Dataset, recipe: Recipe, step: str) -> str:
    """Register the run that the plan names for *step* as finished."""
    [planned] = [s for s in plan_pipeline(ds, recipe).steps if s.step_id == step]
    assert planned.run_id
    _ = register_training_run(
        ds, "train-pose", planned.run_id, record=training_record(640)
    )
    return planned.run_id


@pytest.mark.parametrize("inside", [False, True])
def test_a_training_on_outside_data_is_unresolved_after_import(
    inside: bool, tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "home" / "ds")
    _ = _file(ds.base_dir / "training" / "data.yaml", "kpt_shape: [4, 3]\n")
    folder = ds.base_dir if inside else tmp_path / "home"
    data = _file(folder / "absolute" / "data.yaml", "kpt_shape: [5, 3]\n")
    steps = [_train("train", str(data))]
    steps.append(_train("tuned", "training/data.yaml", base_model={"step": "train"}))
    run_id = _finish(ds, _training(steps), "train")
    _ = _finish(ds, _training(steps), "tuned")
    steps.append(_train("named", "training/data.yaml", base_model=run_id, epochs=3))
    recipe = _training(steps)
    _ = _finish(ds, recipe, "named")
    _ = save_recipe(ds.base_dir, recipe)
    assert {s.status for s in plan_pipeline(ds, recipe).steps} == {"complete"}
    out = tmp_path / "out.mosaic"
    plan = plan_export(ds)
    _ = export_dataset(ds, out)
    _ = (tmp_path / "home").rename(tmp_path / "gone")

    imported = open_dataset(import_dataset(out, tmp_path / "imported").manifest)

    note = (
        f"step `train` of `training` reads `{data}`, which an import does not find. "
        "It does not plan as done where that is missing"
    )
    assert note in plan.report.notes
    assert sum("which an import does not find" in n for n in plan.report.notes) == 1
    found = {s.step_id: s for s in plan_pipeline(imported, recipe).steps}
    for step in ("train", "tuned"):
        assert found[step].run_id is None
        reason = found[step].reason
        assert isinstance(reason, IdentityUnresolved)
        assert reason.step == "train"
    assert found["named"].status == "complete"


def _tracks_row(ds: Dataset, path: Path) -> None:
    index = ds.get_root("tracks_raw") / "index.csv"
    index.parent.mkdir(parents=True, exist_ok=True)
    _ = index.write_text(f"abs_path\n{path}\n")


def test_missing_files_are_refused_and_listed(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    gone = tmp_path.resolve() / "far" / "a.csv"
    _tracks_row(ds, gone)
    folder = tmp_path.resolve() / "nowhere"
    ds.add_scan_source(
        LabelsScanSource(
            id="marks", path=str(folder), patterns=("*.csv",), src_format="calms21_npy"
        )
    )
    labels = ds.get_root("labels_raw") / "index.csv"
    labels.parent.mkdir(parents=True, exist_ok=True)
    _ = labels.write_text(f"abs_path\n{folder / 'b.csv'}\n")

    plan = plan_export(ds)
    with pytest.raises(ExportRefusedError) as refused:
        _ = export_dataset(ds, tmp_path / "out.mosaic")

    named = [str(gone), str(folder), str(folder / "b.csv")]
    assert [(r.reason, list(r.paths)) for r in plan.refusals] == [
        ("missing", sorted(named))
    ]
    assert refused.value.reason == "missing"
    assert list(refused.value.paths) == sorted(named)


def test_left_out_files_keep_their_cell(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    gone = tmp_path.resolve() / "far" / "a.csv"
    _tracks_row(ds, gone)
    out = tmp_path / "out.mosaic"

    plan = plan_export(ds, leave_out_missing=True)
    _ = export_dataset(ds, out, leave_out_missing=True)

    assert plan.refusals == ()
    assert [(entry.path, entry.reason) for entry in plan.report.left_out] == [
        (str(gone), "missing")
    ]
    assert [(k.path, k.reason) for k in plan.report.kept_paths] == [
        (str(gone), "missing")
    ]
    imported = import_dataset(out, tmp_path / "imported").manifest.parent
    [row] = _rows(imported / "tracks_raw" / "index.csv")
    assert row["abs_path"] == str(gone)


def test_a_missing_file_inside_the_dataset_keeps_its_cell(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _tracks_row(ds, ds.base_dir / "tracks_raw" / "gone.csv")

    plan = plan_export(ds)

    assert plan.refusals == ()
    assert plan.report.left_out == ()


def test_a_labels_source_without_entries_is_not_converted_again(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "home" / "ds")
    raw = tmp_path / "home" / "rawdata"
    write_calms21_npy(raw / "train.npy", _PAIRS, seed=3)
    write_calms21_npy(raw / "empty.npy", {"annotator-id_0": {}})
    for source, patterns in (
        (TracksScanSource, ("train.npy",)),
        (LabelsScanSource, ("*.npy",)),
    ):
        ds.add_scan_source(
            source(
                id="raw",
                path=str(raw),
                patterns=patterns,
                src_format="calms21_npy",
                multi_sequences_per_file=True,
                group_from="filename",
            )
        )
    _ = ds.scan_tracks()
    _ = ds.scan_labels()
    recipe = converting_recipe(labels=True)
    _ = run_pipeline(ds, recipe)
    [held] = ds.get_root("labels").rglob("empty_sources.json")
    assert list(json.loads(held.read_text())) == [str((raw / "empty.npy").resolve())]
    before = planned_text(ds, recipe)
    relative = held.relative_to(ds.base_dir)
    out = _export(ds, tmp_path)
    _ = (tmp_path / "home").rename(tmp_path / "gone")

    imported = open_dataset(import_dataset(out, tmp_path / "imported").manifest)

    [key] = json.loads((imported.base_dir / relative).read_text())
    assert key == "imported/shared/raw/rawdata/empty.npy"
    assert (imported.base_dir / key).is_file()
    assert planned_text(imported, recipe) == before


def test_a_root_media_source_scans_beside_the_imported_videos(tmp_path: Path) -> None:
    require_ffmpeg()
    ds = make_dataset(tmp_path / "ds")
    (tmp_path / "far").mkdir()
    write_h264_mp4(tmp_path / "far" / "b.mp4", frames=6)
    write_h264_mp4(ds.base_dir / "a.mp4", frames=6, shade=90)
    ds.add_scan_source(MediaScanSource(id="far", path=str(tmp_path / "far")))
    _ = ds.scan_media()
    # A source of the dataset folder, which add_scan_source refuses to declare
    # beside another, and which a manifest may hold.
    sources = ds.manifest.sources
    own = MediaScanSource(id="own", path=".")
    moved = sources.with_kind("media", [*sources.media, own])
    ds.manifest = ds.manifest.model_copy(update={"sources": moved})
    ds.save()
    ds = open_dataset(ds.manifest_path)
    _ = ds.scan_media()

    imported = _imported(ds, tmp_path)
    index = imported.get_root("media_raw") / "index.csv"
    before = _rows(index)
    _ = imported.scan_media()

    assert _rows(index) == before
    assert len(before) == 2


def test_the_training_note_names_a_value_outside(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    data = _file(tmp_path / "far" / "data.yaml", "kpt_shape: [4, 3]\n")
    _ = save_recipe(ds.base_dir, _training([_train("train", str(data))]))

    plan = plan_export(ds)

    assert any(f"reads `{data}`" in note for note in plan.report.notes)


def test_a_listed_file_that_is_missing_is_refused(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    far = tmp_path.resolve() / "far"
    _ = _file(far / "a.csv")
    ds.add_scan_source(
        TracksScanSource(
            id="poses",
            path=str(far),
            files=("a.csv", "gone.csv"),
            src_format="trex_npz",
        )
    )

    plan = plan_export(ds)
    left = plan_export(ds, leave_out_missing=True)

    named = str(far / "gone.csv")
    assert [(r.reason, r.paths) for r in plan.refusals] == [("missing", (named,))]
    assert left.refusals == ()
    assert [(entry.path, entry.reason) for entry in left.report.left_out] == [
        (named, "missing")
    ]
    assert [(k.file, k.path) for k in left.report.kept_paths] == [
        ("dataset.yaml", "gone.csv")
    ]


@pytest.fixture(params=["data.yaml", "bees.yaml"])
def trained_yolo(
    tmp_path: Path, request: pytest.FixtureRequest
) -> tuple[Dataset, Recipe]:
    """A training and a fine-tuning, finished, on a user's own YOLO folder."""
    ds = make_dataset(tmp_path / "home" / "ds")
    written = write_yolo_dataset(ds.base_dir / "yolo")
    data = f"yolo/{request.param}"
    _ = written.rename(ds.base_dir / data)
    steps = [_train("train", data)]
    steps.append(_train("tuned", data, base_model={"step": "train"}))
    recipe = _training(steps)
    _ = _finish(ds, recipe, "train")
    _ = _finish(ds, recipe, "tuned")
    _ = save_recipe(ds.base_dir, recipe)
    return ds, recipe


def test_trainings_on_a_users_yolo_folder_stay_done(
    trained_yolo: tuple[Dataset, Recipe], tmp_path: Path
) -> None:
    ds, recipe = trained_yolo
    assert {s.status for s in plan_pipeline(ds, recipe).steps} == {"complete"}
    out = _export(ds, tmp_path)
    _ = (tmp_path / "home").rename(tmp_path / "gone")

    imported = open_dataset(import_dataset(out, tmp_path / "imported").manifest)

    assert {s.status for s in plan_pipeline(imported, recipe).steps} == {"complete"}


def _contents(folder: Path) -> dict[str, bytes]:
    return {
        path.relative_to(folder).as_posix(): path.read_bytes()
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


def test_a_training_in_the_copy_changes_nothing_in_the_original(
    trained_yolo: tuple[Dataset, Recipe],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds, _recipe = trained_yolo
    _ = (ds.base_dir / "yolo" / "train" / "labels.cache").write_bytes(b"cache")
    imported = _imported(ds, tmp_path)
    before = _contents(ds.base_dir)
    trainer = FakeTrainer()
    trainer.install(monkeypatch)

    [data] = [path.name for path in (ds.base_dir / "yolo").glob("*.yaml")]
    _ = run_op(
        imported,
        "train-pose",
        {"data": f"yolo/{data}", "epochs": 1, "device": "cpu"},
    )

    assert trainer.calls == 1
    assert _contents(ds.base_dir) == before
    assert not (imported.base_dir / "yolo" / "train" / "labels.cache").exists()


_INDEXES = [("models", "train-pose"), ("tracks_raw", ""), ("frames", "uniform")]


@pytest.mark.parametrize(("root", "name"), _INDEXES)
@pytest.mark.parametrize(
    "content", [b"run_id\none\ntwo,three\n", b"a\n\xff\xfe\n"], ids=["csv", "utf8"]
)
def test_an_index_that_does_not_parse_stops_the_export_and_is_named(
    root: str, name: str, content: bytes, tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    index = ds.get_root(root) / name / "index.csv"
    index.parent.mkdir(parents=True, exist_ok=True)
    _ = index.write_bytes(content)
    relative = index.relative_to(ds.base_dir).as_posix()

    with pytest.raises(IndexUnreadable) as planned:
        _ = plan_export(ds)
    with pytest.raises(IndexUnreadable):
        _ = export_dataset(ds, tmp_path / "out.mosaic")

    assert planned.value.path == relative
    assert str(planned.value).startswith(f"the index {relative!r} does not read: ")
    assert not (tmp_path / "out.mosaic").exists()
