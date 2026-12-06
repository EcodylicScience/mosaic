"""The ``_labels_content`` term of a feature run's identifier.

The term digests the authored label rows a run reads, which record no run id, so
their content reaches the identifier here and nowhere else.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np

from mosaic.cli._features import build_feature
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline._utils import ResolvedScope
from mosaic.core.pipeline.fit_scope import (
    FitScope,
    read_fit_scope,
    write_fit_scope,
)
from mosaic.core.pipeline.inventory.params import RunParams
from mosaic.core.pipeline.labels_content import labels_file_digest
from mosaic.core.pipeline.run import (
    build_run_params_payload,
    compute_run_id,
    resolve_labels_content,
    resolve_labels_variants,
)
from mosaic.core.pipeline.types import Feature, GroundTruthLabelsSource

from tests.helpers import make_dataset


def _run_id(*digests: str) -> str:
    feature = build_feature("speed-angvel", None, None)
    scope = ResolvedScope(labels_content=digests)
    return compute_run_id(feature, None, None, scope)[0]


def test_a_scope_without_content_keeps_its_identifier() -> None:
    feature = build_feature("speed-angvel", None, None)
    bare = compute_run_id(feature, None, None, ResolvedScope())[0]

    assert _run_id() == bare
    assert ResolvedScope().labels_content == ()


def test_content_gives_another_identifier() -> None:
    assert _run_id("aaaaaaaaaa") != _run_id()


def test_a_changed_digest_gives_another_identifier() -> None:
    assert _run_id("bbbbbbbbbb") != _run_id("aaaaaaaaaa")


def test_the_order_of_the_digests_does_not_matter() -> None:
    assert _run_id("aaaaaaaaaa", "bbbbbbbbbb") == _run_id("bbbbbbbbbb", "aaaaaaaaaa")


def test_the_params_payload_records_the_digests_and_omits_none() -> None:
    feature = build_feature("speed-angvel", None, None)

    with_content = build_run_params_payload(
        feature,
        None,
        None,
        ResolvedScope(labels_content=("bbbbbbbbbb", "aaaaaaaaaa")),
        [],
    )
    without = build_run_params_payload(feature, None, None, ResolvedScope(), [])

    scope = with_content["_scope"]
    assert isinstance(scope, dict)
    assert "labels_content" in scope
    scope_without = without["_scope"]
    assert isinstance(scope_without, dict)
    assert "labels_content" not in scope_without
    assert RunParams.model_validate(with_content).scope.labels_content == [
        "aaaaaaaaaa",
        "bbbbbbbbbb",
    ]
    assert RunParams.model_validate(without).scope.labels_content == []


def test_a_fit_scope_records_the_digests(tmp_path: Path) -> None:
    write_fit_scope(
        tmp_path,
        FitScope(
            scope_dependent=True,
            entries=(("", "seq_a"),),
            tracks_variants=(),
            labels_variants=(),
            labels_content=("bbbbbbbbbb", "aaaaaaaaaa"),
            fitted_at="2026-01-01T00:00:00Z",
            identity_scheme="x",
        ),
    )

    read = read_fit_scope(tmp_path)

    assert read is not None
    assert read.labels_content == ("aaaaaaaaaa", "bbbbbbbbbb")


def test_a_fit_scope_written_without_the_digests_reads_them_as_unknown(
    tmp_path: Path,
) -> None:
    _ = (tmp_path / "fit_scope.json").write_text(
        json.dumps(
            {
                "scope_dependent": True,
                "entries": [["", "seq_a"]],
                "tracks_variants": [],
                "labels_variants": [],
                "fitted_at": "2026-01-01T00:00:00Z",
                "identity_scheme": "x",
                "source": "stream",
                "via": [],
            }
        )
    )

    read = read_fit_scope(tmp_path)

    assert read is not None
    assert read.labels_content is None


def _id_tag_reader() -> Feature:
    return build_feature("id-tag-columns", None, None)


def _save_tags(
    ds: Dataset, sequence: str, focal: int, *, overwrite: bool = False
) -> Path:
    return ds.save_id_labels(
        "id_tags",
        "g",
        sequence,
        {0: {"focal": focal == 0}, 1: {"focal": focal == 1}},
        overwrite=overwrite,
    )


def test_a_dataset_without_authored_labels_resolves_no_content(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    feature = _id_tag_reader()

    assert resolve_labels_content(ds, feature) == ()


def test_the_content_of_an_authored_file_moves_with_an_edit(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    feature = _id_tag_reader()
    _ = _save_tags(ds, "s1", focal=0)
    first = resolve_labels_content(ds, feature)

    _ = _save_tags(ds, "s1", focal=1, overwrite=True)
    second = resolve_labels_content(ds, feature)

    assert len(first) == 1
    assert len(second) == 1
    assert first != second
    assert resolve_labels_variants(ds, feature) == ()


def test_a_sequence_added_to_the_kind_moves_the_content(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    feature = _id_tag_reader()
    _ = _save_tags(ds, "s1", focal=0)
    before = resolve_labels_content(ds, feature)

    _ = _save_tags(ds, "s2", focal=0)

    assert resolve_labels_content(ds, feature) != before


def test_a_pinned_labels_variant_names_no_authored_content(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    feature = _id_tag_reader()
    _ = _save_tags(ds, "s1", focal=0)

    assert resolve_labels_content(ds, feature, "convert-labels-x.0.1-aaaaaaaaaa") == ()


def test_a_feature_without_a_labels_source_resolves_no_content(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = _save_tags(ds, "s1", focal=0)

    assert resolve_labels_content(ds, build_feature("speed-angvel", None, None)) == ()


def test_the_ground_truth_source_is_read_as_a_labels_source(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = _save_tags(ds, "s1", focal=0)
    reader = build_feature(
        "extract-labeled-templates",
        [{"feature": "speed-angvel"}],
        {"labels": GroundTruthLabelsSource(kind="id_tags"), "n_total": 10},
    )

    assert resolve_labels_content(ds, reader) == resolve_labels_content(
        ds, _id_tag_reader()
    )
    assert len(resolve_labels_content(ds, reader)) == 1


def test_the_digest_of_an_npz_ignores_how_the_archive_was_written(
    tmp_path: Path,
) -> None:
    ids = np.asarray([0, 1], dtype=object)
    focal = np.asarray([True, False], dtype=object)
    plain = tmp_path / "plain.npz"
    compressed = tmp_path / "compressed.npz"
    np.savez(plain, ids=ids, focal=focal)
    np.savez_compressed(compressed, ids=ids, focal=focal)

    assert plain.read_bytes() != compressed.read_bytes()
    assert labels_file_digest(plain) == labels_file_digest(compressed)


def test_the_digest_of_an_npz_follows_its_values(tmp_path: Path) -> None:
    first = tmp_path / "first.npz"
    second = tmp_path / "second.npz"
    np.savez_compressed(first, focal=np.asarray([True, False], dtype=object))
    np.savez_compressed(second, focal=np.asarray([False, True], dtype=object))

    assert labels_file_digest(first) != labels_file_digest(second)


def test_the_digest_of_an_npz_does_not_depend_on_shared_strings(
    tmp_path: Path,
) -> None:
    shared = "resident"
    first = tmp_path / "first.npz"
    second = tmp_path / "second.npz"
    np.savez_compressed(first, category=np.asarray([shared, shared], dtype=object))
    np.savez_compressed(
        second,
        category=np.asarray(["resident", "".join(["res", "ident"])], dtype=object),
    )

    assert first.read_bytes() != second.read_bytes()
    assert labels_file_digest(first) == labels_file_digest(second)


def test_the_digest_of_another_file_is_that_of_its_bytes(tmp_path: Path) -> None:
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    _ = first.write_text('{"labels": {}}')
    _ = second.write_text('{"labels": {"0": {}}}')

    assert labels_file_digest(first) != labels_file_digest(second)
    assert labels_file_digest(first) == labels_file_digest(first)


def test_a_file_that_is_not_an_archive_still_digests(tmp_path: Path) -> None:
    broken = tmp_path / "broken.npz"
    _ = broken.write_bytes(b"not an archive")

    assert not zipfile.is_zipfile(broken)
    assert labels_file_digest(broken) == labels_file_digest(broken)
