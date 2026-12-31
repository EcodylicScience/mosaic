"""Regression test: a multi-step Pipeline records a run-log for EVERY step.

``Pipeline.run`` no longer shares a DB handle across steps -- each step's
``run_feature`` opens its own append-only JSONL run-log under
``<dataset_root>/.mosaic/runs/``. This test locks in that every step leaves an
attempt record (not just the first), and that pipeline caching is decided purely
by the parquet outputs on disk (``index.csv`` + files), never by a status flag.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from mosaic.behavior.feature_library import (
    ExtractTemplates,
    LabelStatistics,
    SpeedAngvel,
    TrajectorySmooth,
)
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import CallbackStep, FeatureStep, Pipeline
from mosaic.core.pipeline.index import (
    FeatureIndexRow,
    feature_index,
    feature_index_path,
    feature_run_root,
)
from mosaic.core.pipeline.input_join import InputJoin
from mosaic.core.pipeline.ops import IdentityDeferred
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.run_log import read_runs, run_log_dir
from mosaic.core.pipeline.types import InputStream
from mosaic.core.pipeline.ops import ScopeRefused
from mosaic.core.scope import Scope, camera_scope_refusal
from tests.helpers import (
    BinnedRows,
    EchoFeature,
    FittingRevisionReader,
    SidecarFeature,
    add_track_sequences,
    add_tracks_variant,
    assert_tree_unchanged,
    convert_tracks_from_raw,
    converted_source,
    copy_of,
    event_set,
    make_dataset,
    reconvert_entry,
    scored_tracks,
    templates_pipeline,
    tree_snapshot,
    with_shorter_chase,
    write_revision,
)


def _dataset_with_tracks(tmp_path: Path) -> Dataset:
    ds = make_dataset(tmp_path)
    add_track_sequences(ds, ("g", "s1"), ("g", "s2"), n_rows=12)
    return ds


def test_pipeline_records_every_step(tmp_path: Path) -> None:
    ds = _dataset_with_tracks(tmp_path)

    # Two independent tracks-sourced steps (same feature, different params -> two
    # distinct run_ids). Each step runs under its own JSONL run-log.
    pipe = Pipeline()
    pipe.add(FeatureStep("speed_a", SpeedAngvel, {"step_size": 1}))
    pipe.add(FeatureStep("speed_b", SpeedAngvel, {"step_size": 2}))
    pipe.run(ds)

    runs = read_runs(run_log_dir(ds.base_dir), kind="feature")

    # BOTH steps must have left an attempt record -- not just the first.
    assert len(runs) == 2, f"expected 2 attempt logs, got {[r['run_id'] for r in runs]}"
    assert {str(r["status"]) for r in runs} == {"finished"}
    assert len({str(r["run_id"]) for r in runs}) == 2


# ---------------------------------------------------------------------------
# Completeness-aware caching: a partial run must NOT read as cached.
# ---------------------------------------------------------------------------


def _resolve(pipe: Pipeline, ds: Dataset, name: str) -> dict[str, object]:
    return next(r for r in pipe._resolve_step_cache(ds) if r["step"].name == name)


def _write_dummy_parquet(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"frame": [0], "X": [0.0], "Y": [0.0]}).to_parquet(path)


def test_partial_run_reads_not_cached_and_resumes(tmp_path: Path) -> None:
    """A run dir with only some target sequences is 'partial', not 'cached'."""
    ds = _dataset_with_tracks(tmp_path)  # target = {(g, s1), (g, s2)}
    pipe = Pipeline()
    pipe.add(FeatureStep("speed", SpeedAngvel, {"step_size": 1}))

    info = _resolve(pipe, ds, "speed")
    run_root = feature_run_root(ds, info["storage_name"], info["expected_run_id"])
    _write_dummy_parquet(run_root / "g__s1.parquet")  # 1 of 2 -> partial

    row = pipe.status(ds)
    row = row[row["step"] == "speed"].iloc[0]
    assert row["cached"] == "partial"
    assert row["n_seq"] == "1/2"

    # The resolve reports it not-cached (bool), so run() executes/resumes it.
    assert _resolve(pipe, ds, "speed")["cached"] is False
    pipe.run(ds)
    assert len(list(run_root.glob("*.parquet"))) == 2


def test_scope_relative_finished_is_not_trusted(tmp_path: Path) -> None:
    """finished_at set over a truncated scope must NOT make a step read cached.

    Reproduces the ffgm_main failure: a downstream step whose partial upstream
    truncated its manifest honestly marks itself finished for that smaller scope.
    The completeness check is disk-based, so an ``index.csv`` that claims the run
    is finished over 1 of 2 sequences is still overruled by the missing parquet.
    """
    ds = _dataset_with_tracks(tmp_path)
    pipe = Pipeline()
    pipe.add(FeatureStep("speed", SpeedAngvel, {"step_size": 1}))

    info = _resolve(pipe, ds, "speed")
    storage, rid = info["storage_name"], info["expected_run_id"]
    run_root = feature_run_root(ds, storage, rid)
    entry = run_root / "g__s1.parquet"
    _write_dummy_parquet(entry)

    # Seed index.csv to claim the run is FINISHED, but over only 1 of 2 sequences.
    idx = feature_index(feature_index_path(ds, storage))
    idx.append(
        [
            FeatureIndexRow(
                run_id=rid,
                feature=storage,
                version="0.1",
                group="g",
                sequence="s1",
                abs_path=Path(ds.relative_to_root(entry)),
                n_rows=1,
                params_hash="hash",
            )
        ]
    )
    idx.mark_finished(rid)
    finished_df = idx.read(run_id=rid)
    assert (finished_df["finished_at"] != "").all()  # index says done...

    # ...but only 1 of 2 target sequences exists on disk, so it is NOT cached.
    assert _resolve(pipe, ds, "speed")["cached"] is False
    pipe.run(ds)
    assert len(list(run_root.glob("*.parquet"))) == 2


def test_complete_run_stays_cached_without_run_logs(tmp_path: Path) -> None:
    """A fully complete run reads cached; deleting the run-logs doesn't change it."""
    import shutil

    ds = _dataset_with_tracks(tmp_path)
    pipe = Pipeline()
    pipe.add(FeatureStep("speed", SpeedAngvel, {"step_size": 1}))
    pipe.run(ds)

    assert _resolve(pipe, ds, "speed")["cached"] is True

    # The cache check is disk-based (parquet + index.csv), never the status store.
    # Blowing away the JSONL run-logs must not force a recompute.
    run_dir = run_log_dir(ds.base_dir)
    if run_dir.exists():
        shutil.rmtree(run_dir)
    assert _resolve(pipe, ds, "speed")["cached"] is True


def test_a_cached_step_whose_flag_is_gone_runs_and_restores_it(
    tmp_path: Path,
) -> None:
    ds = _dataset_with_tracks(tmp_path)
    pipe = Pipeline()
    pipe.add(FeatureStep("side", SidecarFeature, None))
    first = pipe.run(ds)["side"]
    assert first.run_id is not None
    root = feature_run_root(ds, first.feature, first.run_id)
    kept = (root / "g__s2.parquet").stat().st_mtime
    (root / "s1.flag").unlink()
    SidecarFeature.computed.clear()

    pipe.run(ds)

    assert SidecarFeature.computed == ["s1"]
    assert (root / "s1.flag").exists()
    assert (root / "g__s2.parquet").stat().st_mtime == kept


def test_a_cached_step_whose_files_are_whole_stays_served(tmp_path: Path) -> None:
    ds = _dataset_with_tracks(tmp_path)
    pipe = Pipeline()
    pipe.add(FeatureStep("side", SidecarFeature, None))
    _ = pipe.run(ds)
    SidecarFeature.computed.clear()

    _ = pipe.run(ds)

    assert SidecarFeature.computed == []


def test_a_copy_reads_the_sources_complete_run_as_cached(tmp_path: Path) -> None:
    source = converted_source(tmp_path / "source")
    pipe = Pipeline()
    pipe.add(FeatureStep("speed", SpeedAngvel, {"step_size": 1}))
    pipe.run(source)
    copy = copy_of(source, tmp_path / "copy")

    linked = _resolve(pipe, source, "speed")
    resolved = _resolve(pipe, copy, "speed")

    assert resolved["cached"] is True
    assert resolved["expected_run_id"] == linked["expected_run_id"]


def test_a_copy_holding_one_entry_of_the_run_reads_cached_with_the_sources_rest(
    tmp_path: Path,
) -> None:
    source = converted_source(tmp_path / "source")
    pipe = Pipeline()
    pipe.add(FeatureStep("speed", SpeedAngvel, {"step_size": 1}))
    pipe.run(source)
    copy = copy_of(source, tmp_path / "copy")
    info = _resolve(pipe, source, "speed")
    storage, run_id = str(info["storage_name"]), str(info["expected_run_id"])
    linked = feature_run_root(source, storage, run_id)
    own = feature_run_root(copy, storage, run_id)
    own.mkdir(parents=True)
    first = sorted(linked.glob("*.parquet"))[0]
    _ = (own / first.name).write_bytes(first.read_bytes())

    resolved = _resolve(pipe, copy, "speed")

    assert resolved["cached"] is True
    assert resolved["n_present"] == resolved["n_target"] == 2


class _ScopedSpeed(SpeedAngvel):
    """A scope_dependent variant to exercise the run_id parity fix."""

    name = "scoped-speed"
    scope_dependent = True
    consumed_roots: tuple[str, ...] = ()


def test_scope_dependent_run_id_matches_on_disk(tmp_path: Path) -> None:
    """For scope_dependent features, status()'s predicted run_id must include the
    scope term so it matches the on-disk run_id run_feature wrote."""
    ds = _dataset_with_tracks(tmp_path)
    pipe = Pipeline()
    pipe.add(FeatureStep("scoped", _ScopedSpeed, {"step_size": 1}))
    pipe.run(ds)

    info = _resolve(pipe, ds, "scoped")
    assert info["cached"] is True  # predicted run_id (with _scope_entries) matched
    run_root = feature_run_root(ds, info["storage_name"], info["expected_run_id"])
    assert run_root.exists() and any(run_root.glob("*.parquet"))


def test_a_step_still_spelling_the_retired_scope_kwargs_is_refused(
    tmp_path: Path,
) -> None:
    """The refusal has to precede the identity, which precedes the cache check.

    ``run_feature`` raises on a ``groups`` keyword. A step whose full-dataset
    run is already on disk never reaches that call: the prediction reads the
    run root as complete and reports a cache hit.
    """
    ds = _dataset_with_tracks(tmp_path)
    done = Pipeline()
    done.add(FeatureStep("scoped", _ScopedSpeed, {"step_size": 1}))
    done.run(ds)

    stale = Pipeline()
    stale.add(
        FeatureStep(
            "scoped", _ScopedSpeed, {"step_size": 1}, run_kwargs={"groups": ["g"]}
        )
    )
    with pytest.raises(TypeError, match="groups"):
        stale.run(ds)


# ---------------------------------------------------------------------------
# A drifted step is recomputed.
# ---------------------------------------------------------------------------

DRIFT_VARIANT = "convert-trex.0.2-1111111111"


def _converted(tmp_path: Path) -> Dataset:
    ds = make_dataset(tmp_path)
    convert_tracks_from_raw(ds, DRIFT_VARIANT, "seq_a", "seq_b", std_format="mosaic_v1")
    return ds


def _reconvert_seq_a(ds: Dataset) -> None:
    convert_tracks_from_raw(ds, DRIFT_VARIANT, "seq_a", n=9, std_format="mosaic_v1")


def _smooth_then_speed() -> Pipeline:
    pipe = Pipeline()
    pipe.add(FeatureStep("smooth", TrajectorySmooth, {}))
    pipe.add(FeatureStep("speed", SpeedAngvel, {}, ["smooth"]))
    return pipe


def test_pipeline_run_recomputes_a_drifted_step(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _converted(tmp_path)
    pipe = Pipeline()
    pipe.add(FeatureStep("speed", SpeedAngvel, {}))
    pipe.run(ds)
    _reconvert_seq_a(ds)
    _ = capsys.readouterr()

    pipe.run(ds)
    captured = capsys.readouterr()

    assert "(cached)" not in captured.out
    assert "cannot serve cached output for (,seq_a)" in captured.err
    assert "cannot serve cached output for (,seq_b)" not in captured.err


def test_pipeline_run_rechecks_a_step_below_a_recomputed_step(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _converted(tmp_path)
    pipe = _smooth_then_speed()
    pipe.run(ds)
    _reconvert_seq_a(ds)
    _ = capsys.readouterr()

    pipe.run(ds)
    captured = capsys.readouterr()

    assert "(cached)" not in captured.out
    assert captured.err.count("cannot serve cached output for (,seq_a)") == 2
    _ = capsys.readouterr()
    pipe.run(ds)
    assert capsys.readouterr().out.count("(cached)") == 2


def test_pipeline_run_serves_its_steps_after_an_entry_is_dropped(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _converted(tmp_path)
    pipe = _smooth_then_speed()
    pipe.run(ds)
    _ = ds.drop_entries(scope=Scope(entries=[("", "seq_b")]))
    _ = capsys.readouterr()

    pipe.run(ds)

    assert capsys.readouterr().out.count("(cached)") == 2


def test_pipeline_load_still_loads_a_drifted_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _converted(tmp_path)
    pipe = Pipeline()
    pipe.add(FeatureStep("speed", SpeedAngvel, {}))
    pipe.run(ds)
    _reconvert_seq_a(ds)
    _ = capsys.readouterr()

    results = pipe.load(ds)

    assert "speed" in results
    assert "Drift: source has moved under speed (1 sequence(s))" in (
        capsys.readouterr().out
    )
    status = pipe.status(ds)
    assert list(status["drift"]) == [1]


TEMPLATES_VARIANT = "convert-trex.0.2-1111111111"


def _fitted_templates(tmp_path: Path) -> Dataset:
    """A dataset whose templates were fitted over ``seq_a`` and ``seq_b``."""
    ds = make_dataset(tmp_path)
    add_tracks_variant(ds, TEMPLATES_VARIANT, "seq_a", "seq_b", std_format="mosaic_v1")
    templates_pipeline().run(ds)
    return ds


def _drifted_templates(tmp_path: Path) -> Dataset:
    """A dataset whose templates were fitted before ``seq_a`` changed.

    The speed step is computed again over the new table. The speed rows the
    fit read have moved, and the fit is due again.
    """
    ds = _fitted_templates(tmp_path)
    reconvert_entry(ds, ("", "seq_a"), composition="converted-again")
    speed = Pipeline()
    speed.add(FeatureStep("speed", SpeedAngvel, {}))
    speed.run(ds)
    return ds


@pytest.fixture
def fits(monkeypatch: pytest.MonkeyPatch) -> list[None]:
    """One item for each fit of ``extract-templates`` in the test."""
    fitted: list[None] = []
    original = ExtractTemplates.fit

    def counting(self: ExtractTemplates, inputs: InputStream) -> None:
        fitted.append(None)
        original(self, inputs)

    monkeypatch.setattr(ExtractTemplates, "fit", counting)
    return fitted


def test_pipeline_status_names_the_refit_of_a_drifted_fit(tmp_path: Path) -> None:
    ds = _drifted_templates(tmp_path)

    status = templates_pipeline().status(ds)

    assert list(status["step"]) == ["speed", "templates"]
    assert list(status["refit"]) == ["", "1 moved (seq_a)"]
    assert list(status["drift"]) == ["", 2]


def test_pipeline_status_names_no_refit_for_a_fit_that_did_not_drift(
    tmp_path: Path,
) -> None:
    ds = _fitted_templates(tmp_path)

    status = templates_pipeline().status(ds)

    assert list(status["refit"]) == ["", ""]


def test_pipeline_load_prints_the_refit_of_a_drifted_fit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _drifted_templates(tmp_path)
    _ = capsys.readouterr()

    results = templates_pipeline().load(ds)

    assert set(results) == {"speed", "templates"}
    assert "  Refit: templates (1 moved (seq_a))" in capsys.readouterr().out


def test_pipeline_load_prints_no_refit_for_a_fit_that_did_not_drift(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _fitted_templates(tmp_path)
    _ = capsys.readouterr()

    _ = templates_pipeline().load(ds)

    assert "Refit" not in capsys.readouterr().out


def test_pipeline_run_serves_a_fit_it_is_not_asked_to_fit_again(
    tmp_path: Path, fits: list[None], capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _fitted_templates(tmp_path)
    assert len(fits) == 1
    _ = capsys.readouterr()

    templates_pipeline().run(ds)

    assert len(fits) == 1
    assert capsys.readouterr().out.count("(cached)") == 2


def test_pipeline_run_fits_a_named_step_again_and_serves_the_rest(
    tmp_path: Path, fits: list[None], capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _fitted_templates(tmp_path)
    _ = capsys.readouterr()

    results = templates_pipeline().run(ds, refit=("templates",))

    assert len(fits) == 2
    out = capsys.readouterr().out
    assert out.count("(cached)") == 1
    assert "[speed]" in out
    assert "(cached)" in next(line for line in out.splitlines() if "[speed]" in line)
    assert results["templates"].run_id is not None


def test_pipeline_run_refuses_a_refit_that_names_no_feature_step(
    tmp_path: Path, fits: list[None]
) -> None:
    ds = _fitted_templates(tmp_path)
    pipe = templates_pipeline()
    pipe.add(CallbackStep("note", lambda _ds, _results: None, ["templates"]))

    with pytest.raises(ValueError, match="refit.*'nope'.*Available"):
        _ = pipe.run(ds, refit=("templates", "nope"))
    with pytest.raises(ValueError, match="refit.*'note'"):
        _ = pipe.run(ds, refit=("note",))

    assert len(fits) == 1


def test_a_step_holding_refit_in_its_run_kwargs_fits_on_every_run(
    tmp_path: Path, fits: list[None]
) -> None:
    ds = _fitted_templates(tmp_path)
    pipe = templates_pipeline({"refit": True})

    _ = pipe.run(ds)
    assert len(fits) == 2

    _ = pipe.run(ds)
    assert len(fits) == 3


def test_a_step_that_declares_a_join_runs_the_run_its_declaration_names(
    tmp_path: Path,
) -> None:
    ds = _dataset_with_tracks(tmp_path)
    join = InputJoin(missing="keep", extra="drop")
    pipe = Pipeline()
    pipe.add(FeatureStep("first", BinnedRows, {"column": "a"}))
    pipe.add(FeatureStep("second", BinnedRows, {"column": "b"}))
    pipe.add(
        FeatureStep(
            "merged",
            EchoFeature,
            input_names=["first", "second"],
            run_kwargs={"join": join},
        )
    )

    results = pipe.run(ds)

    predicted = _resolve(pipe, ds, "merged")
    assert predicted["cached"] is True
    assert predicted["expected_run_id"] == results["merged"].run_id
    declared = run_feature(
        ds,
        EchoFeature(EchoFeature.Inputs((results["first"], results["second"]))),
        join=join,
    )
    assert declared.run_id == results["merged"].run_id
    assert declared.cache_hit


@pytest.mark.parametrize("verb", ["run", "status", "load"])
def test_a_cached_step_refuses_a_scope_that_names_a_camera(
    tmp_path: Path, verb: str
) -> None:
    """A complete run of the pair does not answer for one camera of it."""
    ds = _dataset_with_tracks(tmp_path)
    camera = Scope(entries=[("g", "s1", "cam0")])

    def speed(scope: Scope) -> Pipeline:
        pipe = Pipeline()
        pipe.add(
            FeatureStep(
                "speed", SpeedAngvel, {"step_size": 1}, run_kwargs={"scope": scope}
            )
        )
        return pipe

    speed(Scope(entries=[("g", "s1")])).run(ds)
    pipe = speed(camera)

    with pytest.raises(ScopeRefused) as caught:
        if verb == "run":
            pipe.run(ds)
        elif verb == "status":
            pipe.status(ds)
        else:
            pipe.load(ds)

    assert str(caught.value) == camera_scope_refusal("speed-angvel", camera, "refuses")


# --- A step that names a scoring revision ----------------------------------------

SCORING = "7"

type ScoringReader = type[LabelStatistics] | type[FittingRevisionReader]


def _reader_pipeline(
    reader: ScoringReader,
    *,
    revision: int | None = None,
    over_speed: bool = False,
) -> Pipeline:
    """One step over the scoring, whose reference names *revision*."""
    reference: dict[str, object] = {"key": SCORING}
    if revision is not None:
        reference["revision"] = revision
    params: dict[str, object] = {"labels": {"revisions": [reference]}}
    pipe = Pipeline()
    if over_speed:
        _ = pipe.add(FeatureStep("speed", SpeedAngvel, {}))
    inputs = ["speed"] if over_speed else []
    return pipe.add(FeatureStep("reader", reader, params, inputs))


def _scored(tmp_path: Path, *, results_of: int) -> Dataset:
    """Two revisions of the scoring, with both readers run over *results_of*."""
    ds = scored_tracks(tmp_path / "scored")
    _ = write_revision(ds, SCORING, event_set(sequences=2))
    if results_of == 1:
        _ = _reader_pipeline(LabelStatistics).run(ds)
        _ = _reader_pipeline(FittingRevisionReader).run(ds)
    _ = write_revision(ds, SCORING, with_shorter_chase(event_set(sequences=2)))
    if results_of == 2:
        _ = _reader_pipeline(LabelStatistics).run(ds)
        _ = _reader_pipeline(FittingRevisionReader).run(ds)
    return ds


SCORING_READERS = pytest.mark.parametrize(
    "reader", [LabelStatistics, FittingRevisionReader]
)


@SCORING_READERS
def test_a_pipeline_serves_the_results_of_the_revision_it_names(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    reader: ScoringReader,
) -> None:
    ds = _scored(tmp_path, results_of=1)
    pipe = _reader_pipeline(reader, revision=1)

    status = pipe.status(ds)

    assert list(status["cached"]) == [True]
    assert list(status["drift"]) == [""]
    assert list(status["refit"]) == [""]
    _ = capsys.readouterr()
    assert set(pipe.load(ds)) == {"reader"}
    loaded = capsys.readouterr().out
    assert "Drift" not in loaded
    assert "Refit" not in loaded
    _ = pipe.run(ds)
    assert "(cached)" in capsys.readouterr().out


@SCORING_READERS
def test_a_pipeline_computes_the_revision_it_names_over_the_results_of_a_newer_one(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    reader: ScoringReader,
) -> None:
    ds = _scored(tmp_path, results_of=2)
    pipe = _reader_pipeline(reader, revision=1)
    fits = reader is FittingRevisionReader

    before = pipe.status(ds)
    _ = capsys.readouterr()
    result = pipe.run(ds)["reader"]

    assert list(before["drift"]) == [2 if fits else 1]
    assert bool(before["refit"][0]) is fits
    assert "(cached)" not in capsys.readouterr().out
    assert list(pipe.status(ds)["drift"]) == [""]
    if fits:
        root = feature_run_root(ds, result.feature, result.run_id or "")
        assert (root / "revisions.json").read_text() == "[1]"


def test_a_revision_that_a_callback_writes_is_read_by_the_step_after_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _scored(tmp_path, results_of=2)
    pipe = Pipeline()

    def save(dataset: Dataset, _results: object) -> None:
        edited = with_shorter_chase(event_set(sequences=2), end_frame=10)
        assert write_revision(dataset, SCORING, edited).revision == 3

    _ = pipe.add(CallbackStep("save", save))
    params: dict[str, object] = {"labels": {"revisions": [{"key": SCORING}]}}
    _ = pipe.add(FeatureStep("reader", LabelStatistics, params))

    _ = pipe.run(ds)

    assert "(cached)" not in capsys.readouterr().out
    assert list(_reader_pipeline(LabelStatistics).status(ds)["drift"]) == [""]


@SCORING_READERS
def test_a_pipeline_over_an_unknown_tracks_variant_serves_no_other_revision(
    tmp_path: Path, reader: ScoringReader
) -> None:
    ds = _scored(tmp_path, results_of=2)
    results = _reader_pipeline(reader, over_speed=True).run(ds)
    speed = results["speed"]
    (feature_run_root(ds, speed.feature, speed.run_id or "") / "params.json").unlink()
    pipe = _reader_pipeline(reader, revision=1, over_speed=True)

    status = pipe.status(ds).set_index("step")

    assert status["run_id"]["reader"] == results["reader"].run_id
    assert status["drift"]["reader"] == (2 if reader is FittingRevisionReader else 1)
    assert bool(status["refit"]["reader"]) is (reader is FittingRevisionReader)
    with pytest.raises(ValueError, match="tracks variant is not known yet"):
        _ = pipe.run(ds)


@pytest.mark.parametrize("call", ["status", "load", "run", "clean"])
def test_a_reference_to_a_revision_that_does_not_exist_raises(
    tmp_path: Path, call: str
) -> None:
    ds = _scored(tmp_path, results_of=1)
    pipe = _reader_pipeline(LabelStatistics, revision=9)
    before = tree_snapshot(ds.get_root("features"))

    with pytest.raises(IdentityDeferred, match="9"):
        _call(pipe, call, ds)

    assert_tree_unchanged(ds.get_root("features"), before)


@pytest.mark.parametrize("by_default", [False, True], ids=["step", "defaults"])
@pytest.mark.parametrize("call", ["status", "load", "run", "clean"])
def test_scoring_revisions_in_the_run_arguments_are_refused(
    tmp_path: Path, call: str, by_default: bool
) -> None:
    ds = _scored(tmp_path, results_of=1)
    named: dict[str, object] = {"scoring_revisions": {SCORING: 1}}
    ran: list[str] = []
    pipe = Pipeline(named if by_default else None)
    _ = pipe.add(CallbackStep("before", lambda _ds, _results: ran.append("before")))
    params: dict[str, object] = {"labels": {"revisions": [{"key": SCORING}]}}
    step = FeatureStep("reader", LabelStatistics, params)
    if not by_default:
        step.run_kwargs = named
    _ = pipe.add(step)
    before = tree_snapshot(ds.get_root("features"))

    with pytest.raises(TypeError, match=r"'reader': scoring_revisions .* reference"):
        _call(pipe, call, ds)

    assert ran == []
    assert_tree_unchanged(ds.get_root("features"), before)


def _call(pipe: Pipeline, call: str, ds: Dataset) -> None:
    """Call the method of *pipe* that *call* names, with a clean that deletes."""
    if call == "clean":
        _ = pipe.clean(ds, dry_run=False)
    elif call == "run":
        _ = pipe.run(ds)
    elif call == "load":
        _ = pipe.load(ds)
    else:
        _ = pipe.status(ds)
