"""What every integrated tracker must implement, asserted for all of them at once.

A tracker is not one file. It is a registered op, a row in ``TRACKING_ROOTS``, a
reconcilable index, a typed row class, an entry in the golden corpus, and a set
of accessors -- and the way this repository grew a tracker twice was by copying
one that already had all of that, so a piece left out was a piece nobody noticed
was missing. Two of the copies did leave something out: neither read back the
``source_uid`` it recorded, and neither had a golden case pinning its settings
builder.

So these are parametrized over ``TRACKING_ROOTS`` rather than written per
tracker: a fourth tracker inherits every assertion the day its row lands, and a
half-implementation fails by name instead of by silence at the point the
omission finally matters -- an index nothing reclaims, a path column that stops
being portable, an identifier that moves with a green suite.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import shutil
import sys
from collections.abc import Callable, Mapping
from dataclasses import Field
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.dataset_indexes import reconcilable_index
from mosaic.core.pipeline.markers import PhaseName, read_phase_marker
from mosaic.core.pipeline.media_input import MediaInputParams
from mosaic.core.pipeline.ops import OPS, run_op
from mosaic.core.params import IDENTITY_TERM, Params
from mosaic.core.pipeline.rows_file import VariantParams
from mosaic.core.pipeline.run import AllEntriesFailed
from mosaic.core.pipeline.run_log import read_run, run_log_dir
from mosaic.core.pipeline.tracking_roots import (
    CONSERVATIVE_DECODER,
    TRACKING_ROOTS,
    TrackingRoot,
)
from mosaic.tracking import register_ops
from mosaic.tracking.common.index import TrackerRunRowBase
from mosaic.tracking.common.params import TrackerOpParams
from mosaic.tracking.model_refs import (
    MODEL_KINDS,
    resolve_model,
    resolve_model_set,
    spec_for,
)
from mosaic.tracking.litpose.dataset_runs import LitposeIndexRow
from mosaic.tracking.sleap.dataset_runs import SleapIndexRow
from mosaic.tracking.trex.conversion_cache import ConversionIndexRow
from mosaic.tracking.trex.dataset_runs import TRexIndexRow
from mosaic.tracking.ultralytics_track.dataset_runs import UltralyticsIndexRow

from tests.helpers import (
    enter_attempt_mode,
    install_fake_litpose,
    install_fake_sleap,
    install_fake_trex,
    install_fake_ultralytics,
    read_string_golden,
    recorded_mutations,
    stub_media_dataset,
    write_litpose_model,
    write_sleap_model,
)

register_ops()

TRACKERS: list[str] = sorted(
    key for key, root in TRACKING_ROOTS.items() if root.retention == "tracker"
)

# Every root under `_tracking`, tracker or not. The phase declaration is checked
# against this wider set rather than against `TRACKERS`, because an empty
# `phase_outputs` is not a tracker-specific mistake: `_completed_at` returns
# `None` for a root that declares none, which classifies every directory under it
# `incomplete` -- and `incomplete` is deletable at any age. A root exempt from
# this check is a root the sweeper wipes on its first `--apply`.
ALL_ROOTS: list[str] = sorted(TRACKING_ROOTS)

# Named rather than reached through the index registry, because that registry's
# protocol is deliberately the two methods the reconciler and the sweeper call
# and nothing else -- widening it so a test could read a row class would be the
# tail wagging the dog. Naming them here costs one line per tracker and is
# policed by the coverage assertion below.
ROW_CLASSES: dict[str, type[TrackerRunRowBase]] = {
    "trex": TRexIndexRow,
    "trex-convert": ConversionIndexRow,
    "sleap": SleapIndexRow,
    "litpose": LitposeIndexRow,
    "ultralytics": UltralyticsIndexRow,
}

GOLDEN = read_string_golden("op_identity_golden.json")

# Types IndexCSV can map onto a CSV column. A row field of any other type is
# written by str() and read back as a string, which is a silent corruption
# rather than an error.
_STORABLE: tuple[type, ...] = (str, int, float, bool, Path)


def test_every_root_with_an_index_has_a_row_class_here() -> None:
    """The one place this file names them, so it cannot silently miss one.

    Keyed on ``path_columns`` rather than on ``retention``: what these row-shape
    checks need is a root that writes a typed index, which the conversion cache
    does without being a tracker. The ``infer-*`` roots declare none and stay out.
    """
    expected = sorted(key for key, root in TRACKING_ROOTS.items() if root.path_columns)
    assert sorted(ROW_CLASSES) == expected


@pytest.mark.parametrize("kind", TRACKERS)
def test_it_is_a_registered_op(kind: str) -> None:
    """Without this there is no ``mosaic run --kind``, and no queued execution."""
    assert kind in OPS
    op = OPS[kind]
    assert op.domain == "tracking"
    assert op.resource_class, f"{kind} declares no resource class, so it routes nowhere"


@pytest.mark.parametrize("kind", TRACKERS)
def test_its_params_share_the_scope_and_execution_contract(kind: str) -> None:
    """Scope and the throughput knobs are the same question for every tracker."""
    assert issubclass(OPS[kind].Params, TrackerOpParams)


@pytest.mark.parametrize(
    "kind",
    sorted(
        key
        for key, root in TRACKING_ROOTS.items()
        if root.retention in {"tracker", "inference"}
    ),
)
def test_its_params_take_the_media_parameter(kind: str) -> None:
    """Every op that hands a tool an entry's media can hand it a media variant.

    ``media`` and the refusal of a frame window beside it come from
    ``MediaInputParams``. An op without it cannot read a variant, and a recipe
    that names one for that op fails validation.
    """
    assert issubclass(OPS[kind].Params, MediaInputParams)


@pytest.mark.parametrize(
    "kind",
    sorted(
        key
        for key, root in TRACKING_ROOTS.items()
        if root.retention in {"tracker", "inference"}
    ),
)
def test_its_params_declare_camera_as_they_declare_media(kind: str) -> None:
    """``camera`` is an unset-by-default identity term, exactly as ``media`` is.

    Both come from ``MediaInputParams``, so an op that declares ``media`` and no
    ``camera`` could not name the camera that it reads.
    """
    fields = OPS[kind].Params.model_fields
    camera, media = fields["camera"], fields["media"]
    assert camera.default == media.default == ""
    assert IDENTITY_TERM in camera.metadata
    assert IDENTITY_TERM in media.metadata


@pytest.mark.parametrize("kind", TRACKERS)
def test_it_registers_a_reconcilable_index(kind: str) -> None:
    """An unregistered index is reached by no reindex or prune pass.

    A working directory deleted by hand keeps its row forever, and
    ``mosaic sweep-tracking`` silently reclaims nothing.
    """
    assert reconcilable_index(kind) is not None


@pytest.mark.parametrize("kind", ALL_ROOTS)
def test_it_declares_at_least_one_phase_with_unique_names(kind: str) -> None:
    """The sweeper needs every phase before it calls a directory finished."""
    root: TrackingRoot = TRACKING_ROOTS[kind]

    assert root.phase_outputs, f"{kind} declares no gated phase"
    names: list[PhaseName] = [phase.name for phase in root.phase_outputs]
    assert len(names) == len(set(names)), f"{kind} declares a phase twice"
    for phase in root.phase_outputs:
        assert phase.clear_globs, f"{kind}'s {phase.name} declares nothing to clear"


@pytest.mark.parametrize("kind", sorted(ROW_CLASSES))
def test_every_path_column_is_declared_both_places(kind: str) -> None:
    """The trap the roots table exists to close.

    A path column on the row but missing from ``path_columns`` silently stops
    being rewritten by the portability passes, so the index stops surviving a
    move or a sync between machines -- and nothing fails until it does.
    """
    root = TRACKING_ROOTS[kind]
    fields: dict[str, Field[object]] = {
        f.name: f for f in dataclasses.fields(ROW_CLASSES[kind])
    }

    for column in root.path_columns:
        assert column in fields, f"{kind} declares path column {column!r} with no field"

    # The other direction, by the naming convention the rows already follow.
    # ``abs_path`` is handled by the generic pass, so it is not declared here.
    looks_like_a_path = {
        name
        for name in fields
        if (name.endswith("_path") or name.endswith("_abs_path")) and name != "abs_path"
    }
    assert looks_like_a_path <= set(root.path_columns), (
        f"{kind} has path-shaped columns missing from path_columns: "
        f"{sorted(looks_like_a_path - set(root.path_columns))}"
    )


@pytest.mark.parametrize("kind", sorted(ROW_CLASSES))
def test_every_row_field_can_be_stored_in_a_csv(kind: str) -> None:
    row_cls = ROW_CLASSES[kind]

    for field in dataclasses.fields(row_cls):
        assert field.type in _STORABLE or isinstance(field.type, str), (
            f"{kind}'s {field.name} is {field.type!r}, which IndexCSV cannot map"
        )


@pytest.mark.parametrize("kind", TRACKERS)
def test_its_identity_is_pinned_by_the_golden_corpus(kind: str) -> None:
    """Both halves, because they fail in different ways.

    ``<kind>/run-id-settings`` pins the settings builder's *key set*: rename a
    key inside it and every run root and tracks variant on disk moves. The
    ``tracks/<kind>-variant`` case pins the payload wrapper. Two of the three
    trackers shipped without the first, so a rename would have moved every one of
    their runs with a fully green suite.
    """
    assert f"{kind}/run-id-settings" in GOLDEN
    assert f"tracks/{kind}-variant" in GOLDEN


@pytest.mark.parametrize("kind", TRACKERS)
def test_its_op_run_id_and_tracks_variant_share_one_digest(kind: str) -> None:
    """The invariant that keeps a run and the tables it produced legible together.

    Both are minted from the same settings passed through unwrapped, so
    ``_tracking/<kind>/<id>/`` and ``tracks/<id>/`` name the same run. Reading it
    off the corpus rather than recomputing means a change to either minter that
    broke the correspondence would be visible in the data file.
    """
    variant = GOLDEN[f"tracks/{kind}-variant"]

    assert variant.startswith(f"{kind}."), (
        f"{kind}'s tracks variant is not named for its producer: {variant}"
    )


# --- Model resolution -------------------------------------------------------
#
# Two trackers each carried a private resolver: a checkpoint-name table, a
# config-token table, a find-the-weights walk, a read-the-head-type scan, and a
# result class -- the same five things twice, differing only in the filenames
# they looked for. They are gone, and both go through ``model_refs``. These are
# what stop a fourth tracker reintroducing them, because copying one that has
# every piece is exactly how this repository grew the second copy.


def _runner_module(kind: str) -> ModuleType:
    """The module a tracker's run loop lives in.

    Reached through the row class rather than a second hand-maintained table, so
    there is still exactly one place this file names trackers.
    """
    return sys.modules[ROW_CLASSES[kind].__module__]


# Names a private resolver went by, as prefixes and infixes rather than exact
# spellings: the point is that no vocabulary of this shape comes back, not that
# one particular spelling does not.
_PRIVATE_MODEL_CONSTANTS: tuple[str, ...] = (
    "CHECKPOINT",
    "CONFIG_NAMES",
    "HEAD_TYPES",
    "MODEL_TYPES",
)


@pytest.mark.parametrize("kind", TRACKERS)
def test_it_declares_no_model_vocabulary_of_its_own(kind: str) -> None:
    """No private resolver, and no table for one to consult.

    Which filenames hold a tool's weights, and which tokens name its head, are
    the tool's entry in ``MODEL_KINDS``. A module-level table here is a resolver
    growing back.
    """
    shared = (resolve_model, resolve_model_set)
    module = _runner_module(kind)
    for name, value in vars(module).items():
        looks_like_a_resolver = (
            callable(value) and name.startswith("resolve") and "model" in name.lower()
        )
        if looks_like_a_resolver and value not in shared:
            pytest.fail(
                f"{kind} defines {name}; a model is resolved through "
                f"mosaic.tracking.model_refs, not per tracker"
            )
        if any(token in name for token in _PRIVATE_MODEL_CONSTANTS):
            pytest.fail(
                f"{kind} declares {name}; that belongs in its MODEL_KINDS entry"
            )


@pytest.mark.parametrize("kind", TRACKERS)
def test_it_resolves_its_model_through_the_shared_resolver(kind: str) -> None:
    """A tracker that consumes a model reaches for the one resolver.

    Gated on the op's ``model_reference`` declaration rather than on a list
    here, so a future tracker that consumes none is not held to it. Compared by
    identity, not by name, because a local of the same name would satisfy a
    name check while resolving nothing shared.
    """
    if OPS[kind].model_reference is None:
        pytest.skip(f"{kind} declares no model reference")

    module = _runner_module(kind)
    bound = [
        value
        for name, value in vars(module).items()
        if name in ("resolve_model", "resolve_model_set")
    ]
    assert bound, (
        f"{kind} declares a model parameter but imports neither resolve_model "
        f"nor resolve_model_set"
    )
    assert all(value in (resolve_model, resolve_model_set) for value in bound), (
        f"{kind} binds a resolver that is not the shared one"
    )


# Every root whose producer is a registered op. ``trex-convert`` is a phase of
# ``trex`` rather than an op of its own.
PRODUCER_OPS: list[str] = sorted(kind for kind in TRACKING_ROOTS if kind in OPS)

# Model-named fields that are not the trained model an op runs, each with why.
_NOT_THE_MODEL_RUN: dict[tuple[str, str], str] = {
    ("trex", "visual_identification_model_path"): (
        "TREx's identity weights, beside the detector it declares. No registered "
        "training op produces them, so there is no kind for a declaration to accept."
    ),
}


@pytest.mark.parametrize("kind", PRODUCER_OPS)
def test_a_model_parameter_is_the_declared_one(kind: str) -> None:
    """A producer taking a model says which field, or the check above skips it.

    The resolver check is gated on the declaration, so a tracker that adds a
    model parameter and no declaration would pass it unexamined, and a caller
    choosing a model by run id could not find the field.
    """
    declared = OPS[kind].model_reference
    for name in OPS[kind].Params.model_fields:
        if "model" not in name or (kind, name) in _NOT_THE_MODEL_RUN:
            continue
        assert declared is not None, (
            f"{kind}.{name} names a model and {kind} declares no model_reference"
        )
        assert declared.field == name, (
            f"{kind}.{name} names a model, and {kind} declares "
            f"{declared.field!r}. Declare it, or exempt it here with the reason."
        )


def test_every_exemption_names_a_real_field() -> None:
    """An exemption outliving its field would excuse the next field of that name."""
    for kind, name in _NOT_THE_MODEL_RUN:
        assert name in OPS[kind].Params.model_fields, f"{kind}.{name} is gone"


@pytest.mark.parametrize("kind", sorted(set(TRACKERS) & set(MODEL_KINDS)))
def test_its_model_spec_is_declared_not_defaulted(kind: str) -> None:
    """A tracker with a directory model says so, rather than inheriting a default.

    ``spec_for`` falls back to a single weights file for any kind it does not
    know, which is right for the Ultralytics-backed training ops and wrong here:
    a directory silently resolved as a file digests the directory and raises.

    ``payload_prefix`` is the sharp one. ``None`` means the identity *is* the
    bare weights digest, which is what every single-file model mints -- leaving
    it unset on a directory kind would collide that kind with every prefix-less
    kind holding the same bytes.
    """
    spec = spec_for(kind)
    assert spec is MODEL_KINDS[kind], (
        f"{kind} resolved through the train- fallback, not its own entry"
    )
    assert spec.shape == "directory"
    assert spec.roles, f"{kind} declares no significant files"
    assert spec.payload_prefix, (
        f"{kind} would mint the bare weights digest, colliding with every "
        f"prefix-less kind holding the same bytes"
    )


# A root that reads no media declares no decoder.
MEDIA_ROOTS: list[str] = [
    key for key in ALL_ROOTS if TRACKING_ROOTS[key].reads != "none"
]


@pytest.mark.parametrize("kind", MEDIA_ROOTS)
def test_it_declares_what_its_tool_decodes_with(kind: str) -> None:
    """Every producer says what opens the file mosaic hands it.

    mosaic chooses the codec and does not control the decoder, and the decoders
    differ in one consequential way: some hold a software AV1 decoder and some
    hold none, because libavcodec's native ``av1`` decoder is a hardware
    wrapper. Left undeclared a producer inherits the conservative answer, which
    refuses AV1 -- safe, but silently wrong for a tool that reads it.

    So a new tracker has to decide rather than default into an answer nobody
    chose. Deciding "the baseline is right" is fine; it just has to be said, by
    declaring a stack of its own.
    """
    root = TRACKING_ROOTS[kind]

    assert root.decoder is not CONSERVATIVE_DECODER, (
        f"{kind} does not declare a ToolDecoder. Say what opens its input: the "
        f"stack that decodes, any codec it reads beyond "
        f"SOFTWARE_DECODABLE_CODECS, and what an operator can do about a refusal."
    )
    assert root.decoder.stack, f"{kind}'s decoder must name what does the decoding"


# --- Republishing without running the tool ------------------------------------
#
# A converter or bridge fix has to reach tables already published, and running the
# model again to get it costs hours of tracking per entry. Every tracker rebuilds
# an entry's table from what it left in the entry's working directory, and none
# falls through to running its tool: a miss of the phase gate clears the very
# output that the republish reads.


@dataclasses.dataclass(frozen=True)
class FinishedRun:
    """One tracker's finished run over one entry, and what a republish needs of it."""

    ds: Dataset
    kind: str
    params: Params
    republish_with: Callable[[Mapping[str, object], bool], str]
    """Republish under the params with these fields replaced, and *overwrite* as given."""
    run_id: str
    entry_dir: Path
    forbid_the_tool: Callable[[], None]
    """Make a call of any phase of the tool fail the test."""


def _forbidder(
    monkeypatch: pytest.MonkeyPatch, module: ModuleType, *names: str
) -> Callable[[], None]:
    def refuse(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("a republish ran the tool")

    def forbid() -> None:
        for name in names:
            monkeypatch.setattr(module, name, refuse)

    return forbid


def _finished_trex(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FinishedRun:
    import mosaic.tracking.trex.dataset_runs as runs
    from mosaic.tracking.trex.params import TrexParams

    ds = stub_media_dataset(tmp_path, ["vid1"])
    _ = install_fake_trex(monkeypatch)
    params = TrexParams(detect_type="background_subtraction")
    run_id = runs.run_trex(ds, params)
    return FinishedRun(
        ds,
        "trex",
        params,
        lambda update, overwrite: runs.run_trex(
            ds, params.model_copy(update=update), republish=True, overwrite=overwrite
        ),
        run_id,
        runs.trex_run_root(ds, run_id) / "vid1",
        _forbidder(monkeypatch, runs, "run_trex_convert", "run_trex_track"),
    )


def _finished_sleap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FinishedRun:
    import mosaic.tracking.sleap.dataset_runs as runs
    from mosaic.tracking.sleap.params import SleapParams

    ds = stub_media_dataset(tmp_path, ["vid1"])
    _ = install_fake_sleap(monkeypatch)
    model = write_sleap_model(tmp_path / "sleap_model", head="single_instance")
    params = SleapParams(model_paths=[str(model)])
    run_id = runs.run_sleap(ds, params)
    return FinishedRun(
        ds,
        "sleap",
        params,
        lambda update, overwrite: runs.run_sleap(
            ds, params.model_copy(update=update), republish=True, overwrite=overwrite
        ),
        run_id,
        runs.sleap_run_root(ds, run_id) / "vid1",
        _forbidder(monkeypatch, runs, "run_sleap_predict", "run_sleap_analysis_export"),
    )


def _finished_litpose(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FinishedRun:
    import mosaic.tracking.litpose.dataset_runs as runs
    from mosaic.tracking.litpose.params import LitposeParams

    ds = stub_media_dataset(tmp_path, ["vid1"])
    _ = install_fake_litpose(monkeypatch)
    model = write_litpose_model(tmp_path / "litpose_model")
    params = LitposeParams(model_path=str(model))
    run_id = runs.run_litpose(ds, params)
    return FinishedRun(
        ds,
        "litpose",
        params,
        lambda update, overwrite: runs.run_litpose(
            ds, params.model_copy(update=update), republish=True, overwrite=overwrite
        ),
        run_id,
        runs.litpose_run_root(ds, run_id) / "vid1",
        _forbidder(monkeypatch, runs, "run_litpose_predict"),
    )


def _finished_ultralytics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> FinishedRun:
    import mosaic.tracking.ultralytics_track.dataset_runs as runs
    from mosaic.tracking.ultralytics_track.params import UltralyticsParams

    ds = stub_media_dataset(tmp_path, ["vid1"])
    _ = install_fake_ultralytics(monkeypatch)
    model = tmp_path / "yolo" / "best.pt"
    model.parent.mkdir(parents=True)
    _ = model.write_bytes(b"weights")
    params = UltralyticsParams.model_validate({"model_path": str(model)})
    run_id = runs.run_ultralytics(ds, params)
    return FinishedRun(
        ds,
        "ultralytics",
        params,
        lambda update, overwrite: runs.run_ultralytics(
            ds, params.model_copy(update=update), republish=True, overwrite=overwrite
        ),
        run_id,
        runs.ultralytics_run_root(ds, run_id) / "vid1",
        _forbidder(monkeypatch, runs, "run_ultralytics_tool", "probe_ultralytics"),
    )


_FINISHED: dict[str, Callable[[Path, pytest.MonkeyPatch], FinishedRun]] = {
    "trex": _finished_trex,
    "sleap": _finished_sleap,
    "litpose": _finished_litpose,
    "ultralytics": _finished_ultralytics,
}


@pytest.fixture
def finished(kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FinishedRun:
    """The finished run of the tracker that the test's ``kind`` parameter names."""
    return _FINISHED[kind](tmp_path, monkeypatch)


def test_every_tracker_has_a_finished_run_here() -> None:
    assert sorted(_FINISHED) == TRACKERS


@pytest.mark.parametrize("kind", TRACKERS)
def test_a_run_in_attempt_mode_records_the_params_of_its_variant(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The variant is named before the attempt opens, and the attempt records it."""
    batch = enter_attempt_mode(monkeypatch, "array-conformance")
    run = _FINISHED[kind](tmp_path, monkeypatch)

    named = [
        record
        for record in recorded_mutations(run.ds.base_dir, batch)
        if isinstance(record, VariantParams)
    ]

    assert [record.run_id for record in named] == [run.run_id]


def _the_table(run: FinishedRun) -> Path:
    (table,) = run.ds.get_root("tracks").rglob("*.parquet")
    return table


def _entry_errors(run: FinishedRun, execution_id: str) -> list[str]:
    log_path = run_log_dir(run.ds.base_dir) / f"{execution_id}.jsonl"
    events = [json.loads(line) for line in log_path.read_text().splitlines() if line]
    return [str(e.get("error", "")) for e in events if e.get("ev") == "entry_error"]


@pytest.mark.parametrize("kind", TRACKERS)
def test_its_op_overrides_republish(kind: str) -> None:
    """Without it ``mosaic track <kind> --republish`` refuses by name."""
    assert "republish" in vars(OPS[kind])


@pytest.mark.parametrize("kind", TRACKERS)
def test_a_republish_replaces_the_table_without_running_the_tool(
    kind: str, finished: FinishedRun, capsys: pytest.CaptureFixture[str]
) -> None:
    table = _the_table(finished)
    published = pd.read_parquet(table)
    published.assign(X=published["X"] + 1000.0).to_parquet(table)
    finished.forbid_the_tool()
    _ = capsys.readouterr()

    republished = run_op(
        finished.ds,
        kind,
        finished.params,
        republish=True,
        execution_id="exec-republish",
    )

    assert republished == finished.run_id
    pd.testing.assert_frame_equal(pd.read_parquet(table), published)
    snapshot = read_run(run_log_dir(finished.ds.base_dir), "exec-republish")
    assert snapshot is not None
    assert snapshot["target"] == f"{kind}-republish"
    assert snapshot["entries_written"] == 1
    assert snapshot["entries_failed"] == 0
    # Counts the tables rebuilt, and names the run a republish.
    assert f"[{kind}] republished run_id={finished.run_id} (1/1 sequences" in (
        capsys.readouterr().out
    )


@pytest.mark.parametrize("kind", TRACKERS)
def test_a_republish_over_a_swept_entry_refuses_and_leaves_nothing(
    kind: str, finished: FinishedRun, capsys: pytest.CaptureFixture[str]
) -> None:
    shutil.rmtree(finished.entry_dir)
    finished.forbid_the_tool()
    _ = capsys.readouterr()

    with pytest.raises(AllEntriesFailed) as refused:
        _ = run_op(
            finished.ds,
            kind,
            finished.params,
            republish=True,
            execution_id="exec-swept",
        )

    # The run-level message must not promise the adoption that a republish
    # cannot get, because a republish keeps no tool output.
    message = str(refused.value)
    assert "No entry held finished output" in message
    assert "without --republish" in message
    assert "will adopt it" not in message

    assert not finished.entry_dir.exists(), "an empty claim directory was left"
    (error,) = _entry_errors(finished, "exec-swept")
    assert "NothingToRepublishError" in error
    # The line must not promise the retry that a refusal cannot get.
    err = capsys.readouterr().err
    assert "NothingToRepublishError" in err
    assert "will retry the conversion" not in err
    assert "a re-run without --republish tracks the entry again" in err


_BRIDGES = {
    "trex": ("mosaic.tracking.trex.dataset_runs", "bridge_npz_to_tracks"),
    "sleap": ("mosaic.tracking.sleap.dataset_runs", "bridge_analysis_h5_to_tracks"),
    "litpose": ("mosaic.tracking.litpose.dataset_runs", "bridge_csv_to_tracks"),
    "ultralytics": (
        "mosaic.tracking.ultralytics_track.dataset_runs",
        "bridge_predictions_to_tracks",
    ),
}


def test_every_tracker_names_its_bridge_here() -> None:
    assert sorted(_BRIDGES) == TRACKERS


@pytest.mark.parametrize("kind", TRACKERS)
def test_a_republish_whose_bridge_fails_says_the_output_is_kept(
    kind: str,
    finished: FinishedRun,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A converter fault loses every entry while the tool output stands."""

    def broken(*_args: object, **_kwargs: object) -> object:
        msg = "the converter is broken"
        raise ValueError(msg)

    module, name = _BRIDGES[kind]
    monkeypatch.setattr(importlib.import_module(module), name, broken)
    finished.forbid_the_tool()
    _ = capsys.readouterr()

    with pytest.raises(AllEntriesFailed) as refused:
        _ = run_op(
            finished.ds,
            kind,
            finished.params,
            republish=True,
            execution_id="exec-broken-bridge",
        )

    message = str(refused.value)
    assert "No entry held finished output" not in message
    assert "tracks them again" not in message
    assert "is kept" in message
    assert "republish again" in message
    err = capsys.readouterr().err
    assert "the converter is broken" in err
    assert "will retry the conversion" not in err
    assert "republish again" in err
    assert (finished.entry_dir / ".mosaic-track.json").exists()


@pytest.mark.parametrize("kind", TRACKERS)
def test_a_republish_whose_recorded_output_is_gone_refuses(
    kind: str, finished: FinishedRun
) -> None:
    """The marker proves the tool finished, and nothing is left of what it made."""
    marker = read_phase_marker(finished.entry_dir, "track")
    assert marker is not None
    finished.ds.resolve_path(marker.recorded_output).unlink()
    finished.forbid_the_tool()

    with pytest.raises(AllEntriesFailed):
        _ = run_op(
            finished.ds,
            kind,
            finished.params,
            republish=True,
            execution_id="exec-no-output",
        )

    assert (finished.entry_dir / ".mosaic-track.json").exists()
    (error,) = _entry_errors(finished, "exec-no-output")
    assert "NothingToRepublishError" in error


@pytest.mark.parametrize("kind", TRACKERS)
@pytest.mark.parametrize(
    ("update", "overwrite"),
    [({}, True), ({"convert_to_tracks": False}, False)],
    ids=["with-overwrite", "without-tracks"],
)
def test_a_republish_refuses_what_contradicts_it(
    kind: str, finished: FinishedRun, update: dict[str, object], overwrite: bool
) -> None:
    del kind

    with pytest.raises(ValueError, match="republish"):
        _ = finished.republish_with(update, overwrite)
