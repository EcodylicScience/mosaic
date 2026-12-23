"""What names one variant of a dataset's standardized tracks.

Three producers write into ``tracks/`` -- a registered converter, the TREx
tracker, and an inference op -- and until now none of them recorded which recipe
produced a table. All five write sites targeted one flat
``tracks/<group>__<seq>.parquet`` behind an ``exists()`` skip, so a second
producer's output was discarded with a success return.

The value minted here is the Stage 3.1 tracks hash in full, not a placeholder:
Stage 3.2 promotes it into the directory the parquets live in, so it has to be
right now rather than migrated twice.
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path

import pytest

from mosaic.core.dataset import track_variant_record
from mosaic.core.pipeline.index_lock import index_lock
from mosaic.core.pipeline.op_identity import parse_op_run_id
from mosaic.core.pipeline.tracks_identity import (
    convert_variant_payload,
    converted_format,
    converter_op,
    infer_variant_payload,
    read_tracks_variant,
    recorded_camera,
    recorded_media,
    tracks_run_id,
    tracks_variant_root,
    tracker_variant_payload,
    write_tracks_variant,
)
from mosaic.core.pipeline.variant_sidecar import (
    TRACKS_IDENTITY_SCHEME,
    observed_models,
    recorded_models,
)
from mosaic.core.track_converter import TRACK_CONVERTERS, TrackConvertParams
from mosaic.core.track_library.idtracker import (
    IdTrackerAiCsvConverter,
    IdTrackerAiCsvParams,
    IdTrackerMatlabConverter,
    IdTrackerMatlabParams,
)
from mosaic.core.track_library.sleap import (
    SleapAnalysisH5Converter,
    SleapConvertParams,
)
from mosaic.core.track_library.tracktor import (
    CARRIED_COLUMNS,
    TracktorParams,
    TracktorRawCsvConverter,
    TracktorRawParams,
    TracktorTsvConverter,
)
from mosaic.core.track_library.trex import TrexNpzConverter
from mosaic.core.track_library.zebrafish_3d_workflow import (
    Zebrafish3dWorkflowH5Converter,
    Zebrafish3dWorkflowH5Params,
    Zebrafish3dWorkflowConverter,
    Zebrafish3dWorkflowParams,
)

from tests.helpers import converted_variant, make_dataset, read_string_golden

VARIANT = re.compile(r"^[a-z0-9_-]+\.[0-9]+(?:\.[0-9]+)*-[0-9a-f]{10}$")


# --- The identity -------------------------------------------------------------


def test_a_variant_names_its_producer_and_version() -> None:
    """Readable on disk, so two producers are told apart without a lookup."""
    minted = tracks_run_id(
        "convert-sleap_analysis_h5", "0.1", {"params": {"fps": 30.0}}
    )

    assert VARIANT.match(minted), minted
    assert minted.startswith("convert-sleap_analysis_h5.0.1-")


def test_it_parses_as_an_op_run_id() -> None:
    """One format for every run identifier in the codebase, not two.

    Including when the producer segment carries an underscore, which every
    converted variant does -- raw formats are spelled ``sleap_analysis_h5``.
    """
    parsed = parse_op_run_id(tracks_run_id("trex", "0.1", {"a": 1}))
    assert parsed is not None
    assert (parsed.kind, parsed.version) == ("trex", "0.1")

    converted = parse_op_run_id(
        tracks_run_id("convert-sleap_analysis_h5", "0.1", {"a": 1})
    )
    assert converted is not None
    assert converted.kind == "convert-sleap_analysis_h5"


def test_a_different_recipe_is_a_different_variant() -> None:
    a = tracks_run_id("convert-sleap_analysis_h5", "0.1", {"params": {"fps": 30.0}})
    b = tracks_run_id("convert-sleap_analysis_h5", "0.1", {"params": {"fps": 60.0}})

    assert a != b


def test_a_version_bump_moves_the_variant_without_moving_the_digest() -> None:
    old = tracks_run_id("trex", "0.1", {"a": 1})
    new = tracks_run_id("trex", "0.2", {"a": 1})

    assert old != new
    assert old.rsplit("-", 1)[1] == new.rsplit("-", 1)[1]


def test_an_absent_upstream_is_omitted_rather_than_hashed_empty() -> None:
    """The term can be added later without moving an unchained variant.

    ``json.dumps(..., sort_keys=True)`` digests an absent key differently from
    one whose value is empty -- the same mechanism that lets ``compute_run_id``
    add a scope term only for scope-dependent features.
    """
    unchained = tracks_run_id("trex", "0.1", {"a": 1})
    explicit_empty = tracks_run_id("trex", "0.1", {"a": 1, "upstream": ""})
    chained = tracks_run_id("trex", "0.1", {"a": 1}, upstream="trex.0.1-aaaaaaaaaa")

    assert unchained != explicit_empty
    assert unchained != chained


def test_the_producer_segment_says_a_conversion_is_a_conversion() -> None:
    """So a converted variant cannot collide with an op of the same name."""
    assert converter_op("trex_npz") == "convert-trex_npz"


def test_a_conversion_producer_names_its_format() -> None:
    """The inverse of ``converter_op``, and ``None`` for any other producer."""
    for src_format in ("trex_npz", "sleap_analysis_h5", "acme__rows"):
        assert converted_format(converter_op(src_format)) == src_format
    assert converted_format("sleap") is None
    assert converted_format("resample-tracks") is None
    assert converted_format("") is None


# --- The record beside the tables ---------------------------------------------


def test_a_variant_records_what_it_is(tmp_path: Path) -> None:
    run_id = tracks_run_id(
        "convert-sleap_analysis_h5", "0.1", {"params": {"fps": 30.0}}
    )

    path = write_tracks_variant(
        tmp_path, run_id, "convert-sleap_analysis_h5", "0.1", {"fps": 30.0}
    )
    record = json.loads(path.read_text())

    assert path == tracks_variant_root(tmp_path, run_id) / "params.json"
    assert record["op"] == "convert-sleap_analysis_h5"
    assert record["version"] == "0.1"
    assert record["params"] == {"fps": 30.0}
    assert record["identity_scheme"] == TRACKS_IDENTITY_SCHEME


def test_the_observed_tool_version_is_provenance_not_identity(
    tmp_path: Path,
) -> None:
    """An upstream upgrade that produces identical output must not re-derive.

    So what the installed tool reports is written down, and hashed by nothing.
    """
    payload = {"params": {"fps": 30.0}}
    plain = tracks_run_id("trex", "0.1", payload)

    path = write_tracks_variant(
        tmp_path, plain, "trex", "0.1", payload, {"trex_build": "2.1.3-abcdef"}
    )
    record = json.loads(path.read_text())

    assert record["observed"] == {"trex_build": "2.1.3-abcdef"}
    assert tracks_run_id("trex", "0.1", payload) == plain


def test_recording_a_variant_twice_is_idempotent(tmp_path: Path) -> None:
    """One variant is described once, however many sequences it covers."""
    run_id = tracks_run_id("trex", "0.1", {"a": 1})

    first = write_tracks_variant(tmp_path, run_id, "trex", "0.1", {"a": 1})
    before = first.read_text()
    second = write_tracks_variant(tmp_path, run_id, "trex", "0.1", {"a": 1})

    assert first == second
    assert second.read_text() == before


def test_a_rewrite_keeps_the_models_recorded_before_it(tmp_path: Path) -> None:
    """The union of the models, those recorded first, in their order.

    One set named by run ids and then by paths is one variant, and the second
    record names each member by its digest. Replacing the first would forget the
    runs a search for a model's tracks reads.
    """
    run_id = tracks_run_id("sleap", "1.6", {"model": "0e1d0e190f"})
    payload = {"model": "0e1d0e190f"}

    _ = write_tracks_variant(
        tmp_path, run_id, "sleap", "1.6", payload, observed_models(["a", "b"])
    )
    _ = write_tracks_variant(tmp_path, run_id, "sleap", "1.6", payload, {"x": "1"})
    _ = write_tracks_variant(
        tmp_path, run_id, "sleap", "1.6", payload, observed_models(["c", "a"])
    )

    sidecar = read_tracks_variant(tmp_path, run_id)
    assert sidecar is not None
    assert recorded_models(sidecar) == ("a", "b", "c")


def test_a_rewrite_waits_for_one_in_progress(tmp_path: Path) -> None:
    """A record is read, merged and written under the lock of the tracks index.

    A second writer that read the record while the first was between its read
    and its write would write back what it read, and lose the first's models.
    """
    run_id = tracks_run_id("sleap", "1.6", {"model": "0e1d0e190f"})
    payload = {"model": "0e1d0e190f"}
    _ = write_tracks_variant(
        tmp_path, run_id, "sleap", "1.6", payload, observed_models(["a"])
    )
    holding = threading.Event()
    release = threading.Event()

    def hold() -> None:
        with index_lock(tmp_path / "index.csv"):
            holding.set()
            _ = release.wait(timeout=10)

    def rewrite(model: str) -> None:
        _ = write_tracks_variant(
            tmp_path, run_id, "sleap", "1.6", payload, observed_models([model])
        )

    holder = threading.Thread(target=hold)
    holder.start()
    assert holding.wait(timeout=10)
    second = threading.Thread(target=rewrite, args=("c",))
    second.start()
    second.join(timeout=0.5)
    waited = second.is_alive()
    release.set()
    holder.join()
    second.join()

    sidecar = read_tracks_variant(tmp_path, run_id)
    assert waited, "the second writer did not wait for the lock"
    assert sidecar is not None
    assert recorded_models(sidecar) == ("a", "c")


def test_a_record_without_the_models_says_so(tmp_path: Path) -> None:
    """A record written before models were recorded is told apart from one of none."""
    payload = {"model": "0e1d0e190f"}
    before = tracks_run_id("sleap", "1.6", payload)
    none = tracks_run_id("trex", "2.0", payload)
    _ = write_tracks_variant(tmp_path, before, "sleap", "1.6", payload)
    _ = write_tracks_variant(
        tmp_path, none, "trex", "2.0", payload, observed_models([])
    )

    recorded = [read_tracks_variant(tmp_path, run_id) for run_id in (before, none)]

    assert [
        recorded_models(sidecar) if sidecar is not None else "unreadable"
        for sidecar in recorded
    ] == [None, ()]


# --- The dataset seam ---------------------------------------------------------


def test_one_recipe_is_one_variant_across_every_sequence() -> None:
    """The point of a params-only, scope-free identity.

    A per-sequence value would mint as many variants as there are sequences,
    which is what P2d says an identifier must not do.
    """
    converter = SleapAnalysisH5Converter()
    params = SleapConvertParams(fps=30.0)

    first = track_variant_record(converter, params).run_id
    second = track_variant_record(converter, params).run_id

    assert first == second


def test_two_converters_are_two_variants() -> None:
    sleap = track_variant_record(
        SleapAnalysisH5Converter(), SleapConvertParams()
    ).run_id
    trex = track_variant_record(TrexNpzConverter(), TrackConvertParams()).run_id

    assert sleap != trex
    assert sleap.startswith("convert-sleap_analysis_h5.")
    assert trex.startswith("convert-trex_npz.")


def test_validation_strictness_does_not_mint_a_second_variant() -> None:
    """``strict_schema`` is HASH_EXCLUDE, so it reaches no identity."""
    converter = SleapAnalysisH5Converter()

    lenient = track_variant_record(
        converter, SleapConvertParams(strict_schema=False)
    ).run_id
    strict = track_variant_record(
        converter, SleapConvertParams(strict_schema=True)
    ).run_id

    assert lenient == strict


def test_converting_records_the_variant_beside_the_tracks(tmp_path: Path) -> None:
    """Explicable from disk, not merely comparable."""
    dataset = make_dataset(tmp_path / "recorded", name="recorded")
    record = track_variant_record(
        SleapAnalysisH5Converter(), SleapConvertParams(fps=30.0)
    )
    dataset.record_tracks_variant(record)
    run_id = record.run_id

    record = json.loads(
        (
            tracks_variant_root(dataset.get_root("tracks"), run_id) / "params.json"
        ).read_text()
    )

    assert record["op"] == "convert-sleap_analysis_h5"
    assert record["params"]["fps"] == 30.0


# --- the payload builders --------------------------------------------------
#
# Each producer's payload is a named function rather than a dict literal at its
# mint site, so the golden corpus can pin the wrapper and not just the digest.


def test_a_trex_variant_is_the_tracker_run_it_came_from() -> None:
    """Byte-identical to ``trex_run_id`` for the same settings, on purpose.

    At Stage 3.2 ``tracks/trex.<v>-<d>/`` and ``trex/trex.<v>-<d>/`` then read as
    obviously one run. Wrapping the settings would mint a second digest for one
    recipe and produce two near-identical directory names.
    """
    from mosaic.tracking.trex.dataset_runs import trex_run_id
    from mosaic.tracking.trex.version import TREX_KIND, TREX_TRACK_VERSION

    settings = {"track_max_individuals": 4, "cm_per_pixel": 0.5}
    variant = tracks_run_id(
        TREX_KIND, TREX_TRACK_VERSION, tracker_variant_payload(settings)
    )

    assert variant == trex_run_id(settings)


def test_an_infer_variant_is_the_inference_run_it_came_from() -> None:
    """Same payload as ``infer_run_id``, so the two coincide term for term."""
    from mosaic.tracking.ops.infer import PointInferParams, infer_run_id

    params = PointInferParams(model="models/points/best.pt", imgsz=640)
    model_id = "train-points.0.1-aaaaaaaaaa"
    variant = tracks_run_id(
        "infer-points",
        "0.1",
        infer_variant_payload(params.identity_dump(), model_id),
    )

    assert variant == infer_run_id("infer-points", "0.1", params, model_id, 640)


def test_an_infer_variant_adds_the_camera_beside_the_media_only_when_set() -> None:
    """An empty camera leaves the payload as it was, and a set one is a top-level term."""
    model_id = "train-points.0.1-aaaaaaaaaa"
    params = {"conf": 0.5}
    media = "preprocess.0.1-aaaaaaaaaa"

    assert infer_variant_payload(params, model_id, camera="") == infer_variant_payload(
        params, model_id
    )
    assert infer_variant_payload(params, model_id, camera="c1") == {
        "params": params,
        "model": model_id,
        "camera": "c1",
    }
    assert infer_variant_payload(params, model_id, media=media, camera="c1") == {
        "params": params,
        "model": model_id,
        "media": media,
        "camera": "c1",
    }


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(
            tracker_variant_payload({"track_max_individuals": 4}), id="tracker"
        ),
        pytest.param(infer_variant_payload({"conf": 0.5}, "model-id"), id="infer"),
    ],
)
def test_the_camera_a_variant_recorded_reads_back_from_its_sidecar(
    tmp_path: Path, payload: dict[str, object]
) -> None:
    """A tracker's payload and an ``infer-*`` payload both hold ``camera`` at the top."""
    plain = tracks_run_id("trex", "0.1", payload)
    named = tracks_run_id("trex", "0.1", {**payload, "camera": "c1", "media": "m-1"})
    _ = write_tracks_variant(tmp_path, plain, "trex", "0.1", payload)
    _ = write_tracks_variant(
        tmp_path, named, "trex", "0.1", {**payload, "camera": "c1", "media": "m-1"}
    )
    unset = read_tracks_variant(tmp_path, plain)
    set_ = read_tracks_variant(tmp_path, named)

    assert unset is not None
    assert set_ is not None
    assert recorded_camera(unset) == ""
    assert recorded_camera(set_) == "c1"
    assert recorded_media(set_) == "m-1"
    assert named != plain


def test_the_convert_payload_wraps_params_under_one_named_key() -> None:
    """The key name is load-bearing: renaming it moves every converted variant."""
    assert convert_variant_payload({"neck_idx": 3}) == {"params": {"neck_idx": 3}}


def test_a_variant_is_scope_free_across_the_sequences_it_covers() -> None:
    """One recipe, one value -- however many sequences the run touched."""
    settings = {"track_max_individuals": 4}
    assert tracker_variant_payload(settings) == tracker_variant_payload(dict(settings))
    assert tracks_run_id(
        "trex", "0.1", tracker_variant_payload(settings)
    ) == tracks_run_id("trex", "0.1", tracker_variant_payload(settings))


def test_sleap_keep_empty_frames_joins_the_variant_only_when_set() -> None:
    """Unset and false are the golden default variant, and true is another."""
    golden = read_string_golden("op_identity_golden.json")[
        "tracks/convert-variant-sleap_analysis_h5"
    ]

    unset = converted_variant(SleapAnalysisH5Converter, SleapConvertParams())
    false = converted_variant(
        SleapAnalysisH5Converter, SleapConvertParams(keep_empty_frames=False)
    )
    true = converted_variant(
        SleapAnalysisH5Converter, SleapConvertParams(keep_empty_frames=True)
    )

    assert unset == golden
    assert false == golden
    assert true != golden
    assert "keep_empty_frames" not in SleapConvertParams().identity_dump()
    assert SleapConvertParams(keep_empty_frames=True).identity_dump()[
        "keep_empty_frames"
    ]


def test_zebrafish_3d_keep_empty_frames_joins_the_variant_only_when_set() -> None:
    """Unset and false are the golden default variant, and true is another."""
    golden = read_string_golden("op_identity_golden.json")[
        "tracks/convert-variant-zebrafish-3d"
    ]

    unset = converted_variant(Zebrafish3dWorkflowConverter, Zebrafish3dWorkflowParams())
    false = converted_variant(
        Zebrafish3dWorkflowConverter,
        Zebrafish3dWorkflowParams(keep_empty_frames=False),
    )
    true = converted_variant(
        Zebrafish3dWorkflowConverter,
        Zebrafish3dWorkflowParams(keep_empty_frames=True),
    )

    assert unset == golden
    assert false == golden
    assert true != golden
    assert "keep_empty_frames" not in Zebrafish3dWorkflowParams().identity_dump()
    assert Zebrafish3dWorkflowParams(keep_empty_frames=True).identity_dump()[
        "keep_empty_frames"
    ]


def test_zebrafish_3d_h5_options_join_the_variant_only_when_set_off_default() -> None:
    """The default values are the golden variant, and each other value is another."""
    golden = read_string_golden("op_identity_golden.json")[
        "tracks/convert-variant-zebrafish_3d_workflow_h5"
    ]

    def variant(params: Zebrafish3dWorkflowH5Params) -> str:
        return converted_variant(Zebrafish3dWorkflowH5Converter, params)

    unset = variant(Zebrafish3dWorkflowH5Params())
    kept = variant(Zebrafish3dWorkflowH5Params(keep_empty_frames=True))
    smooth = variant(Zebrafish3dWorkflowH5Params(arrays="smooth"))
    dropped = variant(Zebrafish3dWorkflowH5Params(keep_empty_frames=False))
    raw = variant(Zebrafish3dWorkflowH5Params(arrays="raw"))
    both = variant(Zebrafish3dWorkflowH5Params(arrays="both"))

    assert unset == kept == smooth == golden
    assert len({golden, dropped, raw, both}) == 4
    default_dump = Zebrafish3dWorkflowH5Params().identity_dump()
    assert "keep_empty_frames" not in default_dump
    assert "arrays" not in default_dump
    assert (
        Zebrafish3dWorkflowH5Params(keep_empty_frames=False).identity_dump()[
            "keep_empty_frames"
        ]
        is False
    )
    assert Zebrafish3dWorkflowH5Params(arrays="raw").identity_dump()["arrays"] == "raw"
    assert (
        Zebrafish3dWorkflowH5Params(arrays="both").identity_dump()["arrays"] == "both"
    )


def test_idtracker_matlab_options_join_the_variant_only_when_set_off_default() -> None:
    """The default values are the golden variant, and each other value is another."""
    golden = read_string_golden("op_identity_golden.json")[
        "tracks/convert-variant-idtracker_matlab_mat"
    ]

    def variant(params: IdTrackerMatlabParams) -> str:
        return converted_variant(IdTrackerMatlabConverter, params)

    unset = variant(IdTrackerMatlabParams())
    kept = variant(IdTrackerMatlabParams(keep_empty_frames=True))
    unprobable = variant(IdTrackerMatlabParams(identity_probability=False))
    dropped = variant(IdTrackerMatlabParams(keep_empty_frames=False))
    probable = variant(IdTrackerMatlabParams(identity_probability=True))
    unmeasured = variant(IdTrackerMatlabParams(body_length=False))
    measured = variant(IdTrackerMatlabParams(body_length=True))

    assert unset == kept == unprobable == unmeasured == golden
    assert dropped != golden
    assert probable != golden
    assert measured != golden
    assert len({dropped, probable, measured}) == 3
    default_dump = IdTrackerMatlabParams().identity_dump()
    assert "keep_empty_frames" not in default_dump
    assert "identity_probability" not in default_dump
    assert "body_length" not in default_dump
    assert (
        IdTrackerMatlabParams(keep_empty_frames=False).identity_dump()[
            "keep_empty_frames"
        ]
        is False
    )
    assert IdTrackerMatlabParams(identity_probability=True).identity_dump()[
        "identity_probability"
    ]
    assert IdTrackerMatlabParams(body_length=True).identity_dump()["body_length"]


def test_idtrackerai_csv_options_join_the_variant_only_when_set_off_default() -> None:
    """The default values are the golden variant, and each other value is another."""
    golden = read_string_golden("op_identity_golden.json")[
        "tracks/convert-variant-idtrackerai_csv"
    ]

    def variant(params: IdTrackerAiCsvParams) -> str:
        return converted_variant(IdTrackerAiCsvConverter, params)

    unset = variant(IdTrackerAiCsvParams())
    kept = variant(IdTrackerAiCsvParams(keep_empty_frames=True))
    unprobable = variant(IdTrackerAiCsvParams(identity_probability=False))
    dropped = variant(IdTrackerAiCsvParams(keep_empty_frames=False))
    probable = variant(IdTrackerAiCsvParams(identity_probability=True))
    unmeasured = variant(IdTrackerAiCsvParams(body_length=False))
    measured = variant(IdTrackerAiCsvParams(body_length=True))

    assert unset == kept == unprobable == unmeasured == golden
    assert dropped != golden
    assert probable != golden
    assert measured != golden
    assert len({dropped, probable, measured}) == 3
    default_dump = IdTrackerAiCsvParams().identity_dump()
    assert "keep_empty_frames" not in default_dump
    assert "identity_probability" not in default_dump
    assert "body_length" not in default_dump
    assert (
        IdTrackerAiCsvParams(keep_empty_frames=False).identity_dump()[
            "keep_empty_frames"
        ]
        is False
    )
    assert IdTrackerAiCsvParams(identity_probability=True).identity_dump()[
        "identity_probability"
    ]
    assert IdTrackerAiCsvParams(body_length=True).identity_dump()["body_length"]


@pytest.mark.parametrize("src_format", ["tracktor_corrected_tsv", "tracktor_raw_csv"])
def test_tracktor_keep_empty_frames_joins_the_variant_only_when_set(
    src_format: str,
) -> None:
    """Unset and false are the golden default variant, and true is another."""
    converter = TRACK_CONVERTERS[src_format]
    golden = read_string_golden("op_identity_golden.json")[
        f"tracks/convert-variant-{src_format}"
    ]

    unset = converted_variant(converter, TracktorParams())
    false = converted_variant(converter, TracktorParams(keep_empty_frames=False))
    true = converted_variant(converter, TracktorParams(keep_empty_frames=True))

    assert unset == golden
    assert false == golden
    assert true != golden
    assert "keep_empty_frames" not in TracktorParams().identity_dump()
    assert TracktorParams(keep_empty_frames=True).identity_dump()["keep_empty_frames"]


def _carried_variant(*entries: dict[str, str]) -> str:
    return converted_variant(
        TracktorTsvConverter, TracktorParams.from_overrides({"carry": list(entries)})
    )


def test_tracktor_carry_joins_the_variant_only_when_set() -> None:
    """An empty carry is the golden default variant, and each carried column is another."""
    golden = read_string_golden("op_identity_golden.json")[
        "tracks/convert-variant-tracktor_corrected_tsv"
    ]
    corrected = [
        column
        for column, rule in CARRIED_COLUMNS.items()
        if rule.read_from == "corrected"
    ]

    unset = converted_variant(TracktorTsvConverter, TracktorParams())
    empty = _carried_variant()
    carried = {column: _carried_variant({"column": column}) for column in corrected}

    assert unset == golden
    assert empty == golden
    assert "carry" not in TracktorParams().identity_dump()
    assert (
        "carry"
        in TracktorParams.from_overrides(
            {"carry": [{"column": corrected[0]}]}
        ).identity_dump()
    )
    assert golden not in carried.values()
    assert len(set(carried.values())) == len(corrected)


def test_tracktor_carry_names_one_variant_per_output() -> None:
    """The default name, spelled or not, is one variant, and a rename is another."""
    bare = _carried_variant({"column": "seconds_diff"})
    spelled = _carried_variant({"column": "seconds_diff", "name": "seconds_diff"})
    null = TracktorParams.from_overrides(
        {"carry": [{"column": "seconds_diff", "name": None}]}
    )
    renamed = _carried_variant({"column": "seconds_diff", "name": "step_seconds"})

    assert bare == spelled
    assert bare == converted_variant(TracktorTsvConverter, null)
    assert renamed != bare


def test_tracktor_carry_order_is_part_of_the_variant() -> None:
    """The order of carry is the order of the output columns, so two orders are two tables."""
    forward = _carried_variant({"column": "age"}, {"column": "N"})
    backward = _carried_variant({"column": "N"}, {"column": "age"})

    assert forward != backward


def test_the_raw_format_keeps_its_default_variant_with_an_empty_carry() -> None:
    golden = read_string_golden("op_identity_golden.json")[
        "tracks/convert-variant-tracktor_raw_csv"
    ]

    unset = converted_variant(TracktorRawCsvConverter, TracktorRawParams())
    empty = converted_variant(
        TracktorRawCsvConverter, TracktorRawParams.from_overrides({"carry": []})
    )

    assert unset == golden
    assert empty == golden
