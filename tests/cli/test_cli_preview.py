"""``mosaic preview``: one entry's table of a tracks, labels variant or a feature run.

``--table`` reads a declared table of a feature run's root in place of an entry.
"""

from __future__ import annotations

import json
import shlex
from collections.abc import Generator
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from mosaic.cli import app
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.error_envelope import ErrorEnvelope
from mosaic.core.pipeline.inventory import FeatureRunRef, TracksVariantRef
from mosaic.core.pipeline.labels_index import write_labels_row
from mosaic.core.pipeline.tracks_index import tracks_rows
from mosaic.core.pipeline.preview import (
    ArtifactPreview,
    RunTablePreview,
    preview_artifact,
    preview_run_table,
)
from tests.helpers import (
    add_tracks_variant,
    as_source_rows,
    converted_read_dataset,
    invoke_ok,
    make_dataset,
    read_raw_file,
    registered_read_converters,
    scored_study,
    tree_snapshot,
    write_read_file,
)

VARIANT = "convert-trex.0.2-1111111111"
REF = f"tracks-variant/{VARIANT}"

runner = CliRunner()


@pytest.fixture
def dataset(tmp_path: Path) -> Dataset:
    ds = make_dataset(tmp_path / "ds")
    add_tracks_variant(ds, VARIANT, "seq_a", std_format="mosaic_v1")
    return ds


def _preview(ds: Dataset, *arguments: str) -> list[str]:
    return ["preview", REF, "--manifest", str(ds.manifest_path), *arguments]


def test_json_is_the_library_preview(dataset: Dataset) -> None:
    result = invoke_ok(
        _preview(dataset, "--entry", "seq_a", "--column", "X", "--limit", "2", "--json")
    )

    printed = ArtifactPreview.model_validate_json(result.stdout)
    expected = preview_artifact(
        dataset, TracksVariantRef(VARIANT), ("", "seq_a"), columns=["X"], limit=2
    )
    assert printed == expected
    assert printed.read_columns == ("X",)
    assert len(printed.rows) == 2


def test_the_plain_output_lists_the_facts_statistics_and_rows(
    dataset: Dataset,
) -> None:
    result = invoke_ok(_preview(dataset, "--entry", ":seq_a", "--limit", "1"))

    assert f"ref: {REF}" in result.stdout
    assert "frames: 0-39" in result.stdout
    assert "column\ttype\tmin\tmax\tmean\tnan_fraction" in result.stdout
    assert "rows printed" in result.stderr


def test_an_unindexed_entry_reports_not_found(dataset: Dataset) -> None:
    result = runner.invoke(app, _preview(dataset, "--entry", "seq_z", "--json"))

    assert result.exit_code == 1
    envelope = ErrorEnvelope.model_validate_json(result.stdout)
    assert envelope.kind == "not_found"
    assert envelope.detail == {"ref": REF, "group": "", "sequence": "seq_z"}


@pytest.mark.parametrize(
    "arguments",
    [
        ["--limit", "51"],
        ["--column", "nope"],
    ],
)
def test_an_invalid_argument_reports_invalid(
    dataset: Dataset, arguments: list[str]
) -> None:
    result = runner.invoke(
        app, _preview(dataset, "--entry", "seq_a", *arguments, "--json")
    )

    assert result.exit_code == 1
    assert ErrorEnvelope.model_validate_json(result.stdout).kind == "invalid"


def test_a_ref_of_another_kind_reports_invalid(dataset: Dataset) -> None:
    result = runner.invoke(
        app,
        [
            "preview",
            "trained-model/train-pose/train-pose.0.1-0123456789",
            "--manifest",
            str(dataset.manifest_path),
            "--entry",
            "seq_a",
            "--json",
        ],
    )

    assert result.exit_code == 1
    envelope = ErrorEnvelope.model_validate_json(result.stdout)
    assert (envelope.kind, envelope.detail) == ("invalid", {"field": "ref"})


def test_max_columns_and_patterns_reach_the_library(dataset: Dataset) -> None:
    result = invoke_ok(
        _preview(
            dataset,
            "--entry",
            "seq_a",
            "--column",
            "[XY]",
            "--column",
            "frame",
            "--max-columns",
            "2",
            "--listed",
            "read",
            "--json",
        )
    )

    printed = ArtifactPreview.model_validate_json(result.stdout)
    assert printed == preview_artifact(
        dataset,
        TracksVariantRef(VARIANT),
        ("", "seq_a"),
        columns=["[XY]", "frame"],
        max_columns=2,
        listed="read",
    )
    assert printed.read_columns == ("X", "Y")
    assert printed.columns_omitted == ("frame",)
    assert [column.name for column in printed.columns] == ["X", "Y"]


def test_a_labels_variant_prints_its_classes(dataset: Dataset) -> None:
    run_id = "boris.0.1-2222222222"
    out_path = dataset.get_root("labels") / "behavior" / run_id / "seq_a.npz"
    out_path.parent.mkdir(parents=True)
    np.savez_compressed(out_path, labels=np.array([0, 1, 1]))
    write_labels_row(
        dataset,
        run_id=run_id,
        group="",
        sequence="seq_a",
        out_path=out_path,
        producer="convert-labels-calms21",
        label_kind="behavior",
        n_frames=3,
        label_ids="0,1",
        label_names="other,attack",
    )

    result = invoke_ok(
        [
            "preview",
            f"labels-variant/behavior/{run_id}",
            "--manifest",
            str(dataset.manifest_path),
            "--entry",
            "seq_a",
        ]
    )

    assert "coverage: 1.0" in result.stdout
    assert "id\tname\tevents\tfraction" in result.stdout
    assert "1\tattack\t2\t" in result.stdout


CONFUSION = "confusion.parquet"


@pytest.fixture(scope="module")
def scored(tmp_path_factory: pytest.TempPathFactory) -> tuple[Dataset, FeatureRunRef]:
    """A dataset an ``evaluate-labels`` step ran over, and that step's run."""
    return scored_study(tmp_path_factory.mktemp("scored") / "ds")


def _table_preview(scored: tuple[Dataset, FeatureRunRef], *arguments: str) -> list[str]:
    ds, ref = scored
    return [
        "preview",
        f"feature/{ref.name}/{ref.run_id}",
        "--manifest",
        str(ds.manifest_path),
        *arguments,
    ]


def test_a_run_table_json_is_the_library_preview(
    scored: tuple[Dataset, FeatureRunRef],
) -> None:
    ds, ref = scored

    result = invoke_ok(
        _table_preview(scored, "--table", CONFUSION, "--limit", "2", "--json")
    )

    printed = RunTablePreview.model_validate_json(result.stdout)
    expected = preview_run_table(ds, ref, CONFUSION, limit=2)
    assert printed == expected
    assert json.loads(result.stdout) == expected.model_dump(mode="json")
    assert printed.table == CONFUSION
    assert len(printed.rows) == 2


def test_the_run_table_plain_output_names_the_table_in_place_of_the_entry(
    scored: tuple[Dataset, FeatureRunRef],
) -> None:
    ds, ref = scored

    result = invoke_ok(_table_preview(scored, "--table", CONFUSION, "--limit", "1"))

    assert f"ref: feature/{ref.name}/{ref.run_id}" in result.stdout
    assert f"table: {CONFUSION}" in result.stdout
    assert f"path: {preview_run_table(ds, ref, CONFUSION).path}" in result.stdout
    assert "rows: " in result.stdout
    assert "entry:" not in result.stdout
    assert "frames:" not in result.stdout
    assert "column\ttype\tmin\tmax\tmean\tnan_fraction" in result.stdout
    assert "rows printed" in result.stderr


def test_the_columns_options_reach_the_run_table_preview(
    scored: tuple[Dataset, FeatureRunRef],
) -> None:
    ds, ref = scored
    columns = [column.name for column in preview_run_table(ds, ref, CONFUSION).columns]

    result = invoke_ok(
        _table_preview(
            scored,
            "--table",
            CONFUSION,
            "--column",
            columns[0],
            "--listed",
            "read",
            "--json",
        )
    )

    printed = RunTablePreview.model_validate_json(result.stdout)
    assert printed == preview_run_table(
        ds, ref, CONFUSION, columns=[columns[0]], listed="read"
    )
    assert printed.read_columns == (columns[0],)


@pytest.mark.parametrize(
    "ref",
    [
        f"tracks-variant/{VARIANT}",
        "labels-variant/behavior/boris.0.1-2222222222",
    ],
)
def test_a_table_of_a_variant_ref_reports_invalid(dataset: Dataset, ref: str) -> None:
    result = runner.invoke(
        app,
        [
            "preview",
            ref,
            "--manifest",
            str(dataset.manifest_path),
            "--table",
            CONFUSION,
            "--json",
        ],
    )

    assert result.exit_code == 1
    envelope = ErrorEnvelope.model_validate_json(result.stdout)
    assert (envelope.kind, envelope.detail) == ("invalid", {"field": "table"})


def test_an_entry_and_a_table_together_report_invalid(
    scored: tuple[Dataset, FeatureRunRef],
) -> None:
    result = runner.invoke(
        app,
        _table_preview(scored, "--entry", "train:s1", "--table", CONFUSION, "--json"),
    )

    assert result.exit_code == 1
    envelope = ErrorEnvelope.model_validate_json(result.stdout)
    assert (envelope.kind, envelope.detail) == ("invalid", {"field": "table"})


def test_neither_an_entry_nor_a_table_reports_invalid(
    scored: tuple[Dataset, FeatureRunRef],
) -> None:
    result = runner.invoke(app, _table_preview(scored, "--json"))

    assert result.exit_code == 1
    envelope = ErrorEnvelope.model_validate_json(result.stdout)
    assert (envelope.kind, envelope.detail) == ("invalid", {"field": "table"})


def test_an_undeclared_table_reports_the_run_read_refusal(
    scored: tuple[Dataset, FeatureRunRef],
) -> None:
    _, ref = scored

    result = runner.invoke(
        app, _table_preview(scored, "--table", "nope.parquet", "--json")
    )

    assert result.exit_code == 1
    envelope = ErrorEnvelope.model_validate_json(result.stdout)
    assert envelope.kind == "invalid"
    assert envelope.detail == {"feature": ref.name, "run_id": ref.run_id}
    assert "nope.parquet" in envelope.message


# --- a row whose table is converted when it is read ------------------------------


@pytest.fixture
def printing_rows(tmp_path: Path) -> Generator[tuple[Dataset, list[str]]]:
    """A dataset whose one ``source`` row has a converter that prints.

    Yields the dataset and the command that previews the row.
    """
    with registered_read_converters():
        ds = converted_read_dataset(
            tmp_path / "rows", ["s1"], src_format="read__printing"
        )
        as_source_rows(ds)
        (variant,) = set(tracks_rows(ds)["run_id"])
        yield (
            ds,
            [
                "preview",
                f"tracks-variant/{variant}",
                "--manifest",
                str(ds.manifest_path),
                "--entry",
                "g:s1",
                "--json",
            ],
        )


def test_the_json_of_a_source_row_is_not_mixed_with_what_a_converter_prints(
    printing_rows: tuple[Dataset, list[str]],
) -> None:
    ds, command = printing_rows
    before = tree_snapshot(ds.base_dir)

    result = invoke_ok(command)

    printed = ArtifactPreview.model_validate_json(result.stdout)
    assert printed.storage == "source"
    assert printed.path == str(read_raw_file(ds, "s1"))
    assert "reading s1.rt" in result.stderr
    after = tree_snapshot(ds.base_dir)
    assert {k: v for k, v in after.items() if not k.endswith(".calls")} == {
        k: v for k, v in before.items() if not k.endswith(".calls")
    }


def test_a_changed_raw_file_is_a_conflict_envelope(
    printing_rows: tuple[Dataset, list[str]],
) -> None:
    ds, command = printing_rows
    raw = write_read_file(read_raw_file(ds, "s1"), value=7.0)

    result = runner.invoke(app, command)

    assert result.exit_code == 1
    envelope = ErrorEnvelope.model_validate_json(result.stdout)
    assert envelope.kind == "conflict"
    scan = f"mosaic scan -m {shlex.quote(str(ds.manifest_path))} --kind tracks"
    for part in ("'g:s1'", str(raw), scan):
        assert part in envelope.message
