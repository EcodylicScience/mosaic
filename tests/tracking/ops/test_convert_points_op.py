"""The ``convert-points`` op, through the real CVAT converter.

Its run-log lifecycle and output tree, reuse and overwrite, and the refusal of
annotations that match no image.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.ops import OPS, describe_op, run_op
from mosaic.core.pipeline.rows_file import Append, Finish
from mosaic.core.pipeline.run_log import read_runs, run_log_dir, run_log_path

from tests.helpers import (
    assert_attempt_matches_shared,
    assert_judged_by_nothing,
    enter_attempt_mode,
    execution_id,
    in_a_batch,
    recorded_mutations,
    stub_media_dataset,
)


def _write_cvat_points_fixture(root: Path, n_groups: int = 5, per_group: int = 2):
    """Write a tiny CVAT 'for Images 1.1' XML + matching (empty) image files.

    Returns (xml_path, images_dir). Filenames use the ``<stem>__frame_XXXXXX.png``
    convention so ``split_by='group'`` groups by video stem.
    """
    images_dir = root / "cvat" / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    lines = ['<?xml version="1.0" encoding="utf-8"?>', "<annotations>"]
    for g in range(n_groups):
        for f in range(per_group):
            name = f"v{g}__frame_{f:06d}.png"
            (images_dir / name).write_bytes(b"")  # existence only; dims come from XML
            lines.append(f'  <image name="{name}" width="640" height="480">')
            lines.append('    <points label="thorax" points="100.0,120.0">')
            lines.append('      <attribute name="class">UnmarkedBee</attribute>')
            lines.append("    </points>")
            lines.append("  </image>")
    lines.append("</annotations>")
    xml_path = root / "cvat" / "annotations.xml"
    xml_path.write_text("\n".join(lines))
    return xml_path, images_dir


def test_convert_points_registered():
    assert "convert-points" in OPS
    d = describe_op("convert-points")
    assert d["category"] == "convert"
    assert {"cvat_xml", "images_dir", "class_names", "radii"} <= set(
        d["params_schema"]["properties"]
    )


def test_convert_points_lifecycle(tmp_path):
    ds = stub_media_dataset(tmp_path, ["vid1", "vid2"])
    xml, images_dir = _write_cvat_points_fixture(ds.base_dir)

    params = {
        "cvat_xml": ds.relative_to_root(xml),
        "images_dir": ds.relative_to_root(images_dir),
        "class_names": ["UnmarkedBee"],
        "radii": {"UnmarkedBee": 100.0},
        "split_by": "group",
        "symlink_images": False,
    }
    run_id = run_op(ds, "convert-points", dict(params))
    assert run_id.startswith("convert-points.")

    # runs-row lifecycle
    runs = read_runs(run_log_dir(ds.base_dir), kind="convert-points")
    assert len(runs) == 1 and runs[0]["status"] == "finished"
    assert runs[0]["run_id"] == run_id

    # data.yaml + splits written under models/convert-points/<run_id>/
    from mosaic.core.pipeline.models import model_run_root

    out = model_run_root(ds, "convert-points", run_id)
    data_yaml = out / "data.yaml"
    assert data_yaml.exists()
    n_labels = sum(
        len(list((out / split / "labels").glob("*.txt")))
        for split in ("train", "valid", "test")
        if (out / split / "labels").exists()
    )
    assert n_labels == 10  # 5 groups x 2 frames

    # index row recorded + finished
    from mosaic.tracking.ops.convert import (
        converted_dataset_index,
    )
    from mosaic.core.pipeline.models import model_index_path

    idx = converted_dataset_index(model_index_path(ds, "convert-points"))
    df = idx.read(run_id=run_id)
    assert len(df) == 1
    assert df.iloc[0]["class_names"] == "UnmarkedBee"
    assert int(df.iloc[0]["n_train"]) >= 1

    # deterministic + cache hit: identical inputs -> same run_id, no error
    run_id2 = run_op(ds, "convert-points", dict(params))
    assert run_id2 == run_id


def _converted_params(ds: Dataset, xml: Path, images_dir: Path) -> dict[str, object]:
    return {
        "cvat_xml": ds.relative_to_root(xml),
        "images_dir": ds.relative_to_root(images_dir),
        "class_names": ["UnmarkedBee"],
        "radii": {"UnmarkedBee": 100.0},
        "symlink_images": False,
    }


def test_convert_points_reports_its_images_as_progress(tmp_path: Path) -> None:
    ds = stub_media_dataset(tmp_path, ["vid1", "vid2"])
    xml, images_dir = _write_cvat_points_fixture(ds.base_dir)

    _ = run_op(ds, "convert-points", _converted_params(ds, xml, images_dir))

    (run,) = read_runs(run_log_dir(ds.base_dir), kind="convert-points")
    assert (run["progress_done"], run["progress_total"]) == (10, 10)


def test_the_row_records_the_label_of_each_class_s_points(tmp_path: Path) -> None:
    from mosaic.core.pipeline.models import model_index_path
    from mosaic.tracking.ops.convert import converted_dataset_index

    ds = stub_media_dataset(tmp_path, ["vid1", "vid2"])
    xml, images_dir = _write_cvat_points_fixture(ds.base_dir)

    run_id = run_op(ds, "convert-points", _converted_params(ds, xml, images_dir))

    rows = converted_dataset_index(model_index_path(ds, "convert-points")).read(
        run_id=run_id
    )
    assert rows.iloc[0]["point_labels"] == "thorax"


def test_an_index_without_the_label_column_reads_blank_once_adopted(
    tmp_path: Path,
) -> None:
    import pandas as pd

    from mosaic.core.pipeline.models import model_index_path
    from mosaic.tracking.ops.convert import converted_dataset_index

    ds = stub_media_dataset(tmp_path, ["vid1", "vid2"])
    xml, images_dir = _write_cvat_points_fixture(ds.base_dir)
    first = run_op(ds, "convert-points", _converted_params(ds, xml, images_dir))
    index_path = model_index_path(ds, "convert-points")
    older = pd.read_csv(index_path, dtype=str, keep_default_na=False)
    older.drop(columns=["point_labels"]).to_csv(index_path, index=False)

    xml.write_text(xml.read_text().replace("100.0,120.0", "101.0,121.0"))
    second = run_op(ds, "convert-points", _converted_params(ds, xml, images_dir))

    rows = converted_dataset_index(index_path).read()
    labels = dict(zip(rows["run_id"], rows["point_labels"], strict=True))
    assert labels == {first: "", second: "thorax"}


def test_an_export_with_two_labels_in_one_class_is_not_converted(
    tmp_path: Path,
) -> None:
    ds = stub_media_dataset(tmp_path, ["vid1", "vid2"])
    xml, images_dir = _write_cvat_points_fixture(ds.base_dir)
    xml.write_text(xml.read_text().replace("thorax", "head", 1))

    with pytest.raises(ValueError, match=r"(?s)UnmarkedBee.*head.*thorax"):
        _ = run_op(ds, "convert-points", _converted_params(ds, xml, images_dir))

    from mosaic.core.pipeline.models import model_index_path

    assert not model_index_path(ds, "convert-points").exists()


def test_convert_points_overwrite_rebuilds_the_dataset(tmp_path: Path) -> None:
    """A finished conversion is reused, and overwrite clears and rebuilds it.

    Reuse follows the index row: a finished row whose ``data.yaml`` is still on
    disk. It clears the run root before rewriting. A marker dropped into that
    root measures whether the clear happened, which a timestamp on a
    deterministic converter would not.
    """
    ds = stub_media_dataset(tmp_path, ["vid1", "vid2"])
    xml, images_dir = _write_cvat_points_fixture(ds.base_dir)
    from mosaic.core.pipeline.models import model_run_root

    params = _converted_params(ds, xml, images_dir)
    run_id = run_op(ds, "convert-points", dict(params))
    marker = model_run_root(ds, "convert-points", run_id) / "marker.txt"
    marker.write_text("kept across a reuse")

    assert run_op(ds, "convert-points", dict(params)) == run_id
    assert marker.exists(), "a reuse must not clear the run root"

    assert run_op(ds, "convert-points", dict(params), overwrite=True) == run_id
    assert not marker.exists(), "overwrite must clear the run root and rebuild"
    assert (model_run_root(ds, "convert-points", run_id) / "data.yaml").exists()


def test_a_conversion_without_an_index_row_is_rebuilt(tmp_path: Path) -> None:
    """A run root holding ``data.yaml`` and no row is not a finished conversion.

    The interrupted case: the run wrote ``data.yaml`` and died before its row
    landed. Reusing it would return a run id that ``resolve_training_data``
    cannot resolve, so the conversion runs again, appends its row, and reports
    no cache hit.
    """
    from mosaic.core.pipeline.models import model_index_path, model_run_root
    from mosaic.runlog import read_run, run_log_dir
    from mosaic.tracking.ops._common import resolve_training_data

    ds = stub_media_dataset(tmp_path, ["vid1", "vid2"])
    xml, images_dir = _write_cvat_points_fixture(ds.base_dir)
    params = _converted_params(ds, xml, images_dir)

    run_id = run_op(ds, "convert-points", dict(params))
    run_root = model_run_root(ds, "convert-points", run_id)
    marker = run_root / "marker.txt"
    marker.write_text("an interrupted run's leftover")
    model_index_path(ds, "convert-points").unlink()
    assert (run_root / "data.yaml").exists()

    again = run_op(ds, "convert-points", dict(params), execution_id="EXECCONVERTAGAIN")

    assert again == run_id
    assert not marker.exists(), "a conversion with no row must be rebuilt"
    assert resolve_training_data(ds, run_id) == run_root / "data.yaml"
    record = read_run(run_log_dir(ds.base_dir), "EXECCONVERTAGAIN")
    assert record is not None
    assert record["cache_hit"] is False


def test_convert_points_no_matching_images_raises(tmp_path):
    ds = stub_media_dataset(tmp_path, ["vid1", "vid2"])
    xml, images_dir = _write_cvat_points_fixture(ds.base_dir)
    empty_dir = ds.base_dir / "cvat" / "empty"
    empty_dir.mkdir(parents=True, exist_ok=True)
    with pytest.raises(ValueError, match="no training labels"):
        run_op(
            ds,
            "convert-points",
            {
                "cvat_xml": ds.relative_to_root(xml),
                "images_dir": ds.relative_to_root(empty_dir),
                "class_names": ["UnmarkedBee"],
                "radii": {"UnmarkedBee": 100.0},
            },
        )


def test_an_attempt_records_a_whole_run_finish_and_marks_no_entry_as_rowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A producer of one row per run names no entry in its finish or its events."""
    ds = stub_media_dataset(tmp_path, ["vid1", "vid2"])
    xml, images_dir = _write_cvat_points_fixture(ds.base_dir)
    _ = enter_attempt_mode(monkeypatch, "array-5")

    _ = run_op(ds, "convert-points", _converted_params(ds, xml, images_dir))

    records = recorded_mutations(ds.base_dir, "array-5")
    assert [type(record) for record in records] == [Append, Finish]
    finish = records[1]
    assert isinstance(finish, Finish)
    assert finish.entries is None
    (run,) = read_runs(run_log_dir(ds.base_dir), kind="convert-points")
    events = [
        json.loads(line)
        for line in run_log_path(ds.base_dir, run["execution_id"])
        .read_text()
        .splitlines()
    ]
    assert [event for event in events if event.get("rowed")] == []


def test_a_committed_attempt_leaves_the_files_and_rows_of_a_shared_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = stub_media_dataset(tmp_path / "base", ["vid1", "vid2"])
    xml, images_dir = _write_cvat_points_fixture(base.base_dir)
    params = _converted_params(base, xml, images_dir)

    expected = assert_attempt_matches_shared(
        tmp_path,
        monkeypatch,
        base,
        lambda ds: run_op(ds, "convert-points", dict(params)),
    )

    assert any("convert-points" in name for name in expected)


ATTEMPT: Final = execution_id(95)


@pytest.mark.usefixtures("on_a_local_disk")
def test_a_run_in_a_batch_of_one_is_judged_by_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = stub_media_dataset(tmp_path, ["vid1", "vid2"])
    xml, images_dir = _write_cvat_points_fixture(ds.base_dir)
    in_a_batch(monkeypatch, ATTEMPT)

    _ = run_op(
        ds,
        "convert-points",
        _converted_params(ds, xml, images_dir),
        execution_id=ATTEMPT,
    )

    assert_judged_by_nothing(ds.base_dir, ATTEMPT)
