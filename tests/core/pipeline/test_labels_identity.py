"""Unit tests for the label variant identity.

The label sibling of ``test_tracks_identity``: pin the shape of the minter and
the payload wrapper, and the domain separation that keeps a label variant from
ever reading like a tracks variant of the same registered format.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mosaic.behavior.feature_library.label_predictions import PredictionsLabelsSource
from mosaic.core.pipeline.composition import (
    SourceMember,
    labels_raw_composition,
    tracks_raw_composition,
)
from mosaic.core.pipeline.labels_identity import (
    LABELS_IDENTITY_SCHEME,
    label_convert_variant_payload,
    label_converter_op,
    labels_run_id,
)
from mosaic.core.pipeline.op_identity import parse_op_run_id
from mosaic.core.pipeline.tracks_identity import converter_op
from mosaic.core.pipeline.types import GroundTruthLabelsSource
from tests.helpers import calms21_dataset, labels_terms_of, tree_snapshot


def test_scheme_is_born_marked() -> None:
    assert LABELS_IDENTITY_SCHEME == "1"


def test_op_prefix_distinguishes_labels_from_tracks() -> None:
    # calms21_npy is registered as both a track and a label converter, so the op
    # segment is what keeps their variants apart on disk and in the digest.
    assert label_converter_op("calms21_npy") == "convert-labels-calms21_npy"
    assert label_converter_op("calms21_npy") != converter_op("calms21_npy")


def test_run_id_shape_is_op_version_digest() -> None:
    run_id = labels_run_id(
        label_converter_op("boris_aggregated_csv"),
        "0.1",
        label_convert_variant_payload("behavior", {"fps": 30.0}),
    )
    parsed = parse_op_run_id(run_id)
    assert parsed is not None
    assert parsed.kind == "convert-labels-boris_aggregated_csv"
    assert parsed.version == "0.1"
    assert len(parsed.digest) == 10


def test_kind_term_separates_two_kinds_sharing_a_format() -> None:
    # One src_format feeding two kinds must not mint one identifier.
    behavior = labels_run_id(
        label_converter_op("f"), "0.1", label_convert_variant_payload("behavior", {})
    )
    id_tags = labels_run_id(
        label_converter_op("f"), "0.1", label_convert_variant_payload("id_tags", {})
    )
    assert behavior != id_tags


def test_params_participate_in_identity() -> None:
    a = labels_run_id(
        label_converter_op("f"),
        "0.1",
        label_convert_variant_payload("behavior", {"x": 1}),
    )
    b = labels_run_id(
        label_converter_op("f"),
        "0.1",
        label_convert_variant_payload("behavior", {"x": 2}),
    )
    assert a != b


def test_version_is_visible_and_out_of_the_digest() -> None:
    payload = label_convert_variant_payload("behavior", {"x": 1})
    v1 = labels_run_id(label_converter_op("f"), "0.1", payload)
    v2 = labels_run_id(label_converter_op("f"), "0.2", payload)
    # The version is a visible segment; the digest (after the version) is the same.
    assert v1 != v2
    assert v1.rsplit("-", 1)[1] == v2.rsplit("-", 1)[1]


def test_upstream_seam_is_omitted_when_absent() -> None:
    # A derived kind that later chains gains the term without moving a scored
    # kind's identifier: omitting the upstream digests differently from passing
    # one, but identical to not passing it at all.
    payload = label_convert_variant_payload("behavior", {})
    without = labels_run_id(label_converter_op("f"), "0.1", payload)
    also_without = labels_run_id(label_converter_op("f"), "0.1", payload, upstream=None)
    with_upstream = labels_run_id(
        label_converter_op("f"), "0.1", payload, upstream="tracks.0.1-aaaaaaaaaa"
    )
    assert without == also_without
    assert without != with_upstream


def test_labels_raw_composition_domain_separated_from_tracks_raw() -> None:
    members = [
        SourceMember(name="a.npy", digest="da", algo="md5"),
        SourceMember(name="b.npy", digest="db", algo="md5"),
    ]
    labels = labels_raw_composition(members)
    tracks = tracks_raw_composition(members)
    assert labels.digest and tracks.digest
    assert labels.digest != tracks.digest
    assert labels.member_count == tracks.member_count == 2


def test_labels_raw_composition_unestablishable_when_a_member_has_no_digest() -> None:
    members = [
        SourceMember(name="a.npy", digest="da", algo="md5"),
        SourceMember(name="b.npy", digest="", algo="md5"),
    ]
    result = labels_raw_composition(members)
    assert result.digest == ""
    assert result.member_count == 2


def test_label_conversion_variant_matches_the_written_variant_and_writes_nothing(
    tmp_path: Path,
) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 4}}})
    before = tree_snapshot(ds.base_dir)

    planned = ds.label_conversion_variant("behavior", "calms21_npy")

    assert tree_snapshot(ds.base_dir) == before
    outcome = ds.convert_all_labels(kind="behavior", source_format="calms21_npy")
    assert outcome.variant == planned


def test_a_pinned_labels_variant_is_taken_as_given_before_conversion(
    tmp_path: Path,
) -> None:
    """A graph pins the variant it will convert, and no row of it exists yet."""
    from typing import cast

    from mosaic.core.params import Params
    from mosaic.core.pipeline.types import Feature, GroundTruthLabelsSource

    class LabelsParams(Params):
        labels: GroundTruthLabelsSource = GroundTruthLabelsSource()

    class Reader:
        params = LabelsParams()

    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 4}}})
    variant = ds.label_conversion_variant("behavior", "calms21_npy")
    feature = cast("Feature", Reader())

    assert labels_terms_of(ds, feature).variants == ()
    assert labels_terms_of(ds, feature, variant).variants == (variant,)

    _ = ds.convert_all_labels(kind="behavior", source_format="calms21_npy")
    assert labels_terms_of(ds, feature).variants == (variant,)
    assert labels_terms_of(ds, feature, variant).variants == (variant,)


def test_a_source_stats_no_label_file_until_its_lookup_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The terms of an identity come from the rows alone; only a reader needs the files."""
    from typing import cast

    from mosaic.core.params import Params
    from mosaic.core.pipeline.labels_source import (
        labels_sources,
        resolve_labels_source,
    )
    from mosaic.core.pipeline.types import Feature

    class LabelsParams(Params):
        labels: GroundTruthLabelsSource = GroundTruthLabelsSource()

    class Reader:
        params = LabelsParams()

    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 4, "s2": 4}}})
    _ = ds.convert_all_labels(kind="behavior", source_format="calms21_npy")
    feature = cast("Feature", Reader())
    ((field, source),) = labels_sources(feature)
    resolved_paths: list[str | Path] = []
    resolve_path = ds.resolve_path

    def _count(stored_path: str | Path, anchor: Path | None = None) -> Path:
        resolved_paths.append(stored_path)
        return resolve_path(stored_path, anchor)

    monkeypatch.setattr(ds, "resolve_path", _count)

    resolved = resolve_labels_source(ds, feature, field, source)

    assert resolved.variants != ()
    assert resolved_paths == []
    assert len(resolved.lookup) == 2
    assert len(resolved_paths) == 2


def _dumped_on_main(kind: str) -> dict[str, object]:
    """The ``identity_dump()`` of a default labels source of *kind*, as ``main`` wrote it."""
    return {
        "kind": kind,
        "source": "labels",
        "load": {"kind": "npz", "key": "labels", "transpose": False},
        "pattern": None,
    }


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (GroundTruthLabelsSource(), _dumped_on_main("behavior")),
        (PredictionsLabelsSource(), _dumped_on_main("predictions")),
        (
            GroundTruthLabelsSource(remap={1: 2}),
            {**_dumped_on_main("behavior"), "remap": {1: 2}},
        ),
    ],
    ids=["ground-truth", "predictions", "remap"],
)
def test_a_default_labels_source_dumps_as_before(
    source: GroundTruthLabelsSource, expected: dict[str, object]
) -> None:
    dumped = source.identity_dump()

    assert dumped == expected
    assert json.dumps(dumped, sort_keys=True) == json.dumps(expected, sort_keys=True)
