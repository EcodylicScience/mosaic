"""``mosaic reconcile`` moves a run over several cameras with what it reads.

A run over views names a tracks variant or a feature run for each camera. When one
of them moves to another id, the views run follows it: its params, its record and
its directory name the new ids, and a fresh run finds it.
"""

from __future__ import annotations

import shutil
from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pandas as pd
import pytest
from pydantic import Field

from mosaic.core import params as params_module
from mosaic.behavior.feature_library.registry import FEATURES
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.manifest import DatasetLink, LinkedKind
from mosaic.core.pipeline import reconcile_features
from mosaic.core.pipeline._utils import ResolvedScope
from mosaic.core.pipeline.graph import FileFailureStore
from mosaic.core.pipeline.identity_scheme import write_identity_scheme
from mosaic.core.pipeline.index import (
    drifted_entries,
    feature_index,
    feature_index_path,
    feature_run_root,
    recorded_tracks_reads,
)
from mosaic.core.pipeline.inventory.params import RunParams, read_run_params
from mosaic.core.pipeline.reconcile import ReconcileFinding, ReconcileReport
from mosaic.core.pipeline.reconcile_features import runs_by_reading
from mosaic.core.pipeline.reconcile_moves import pending_moves
from mosaic.core.pipeline.run import compute_run_id, run_feature
from mosaic.core.pipeline.tracks_identity import tracks_run_id, write_tracks_variant
from mosaic.core.pipeline.tracks_index import tracks_index_path
from mosaic.core.pipeline.types import ParquetArtifact, ParquetLoadSpec, Result
from mosaic.core.scope import Scope
from mosaic.runlog import read_run, run_log_dir
from mosaic.tracking import register_ops
from tests.helpers import (
    FramedViewsFeature,
    MediaClip,
    PreCameraEntry,
    ViewsBelow,
    ViewsFeature,
    ViewsInputs,
    add_recorded_variant,
    add_tracks_table,
    assert_tree_unchanged,
    make_dataset,
    registered_features,
    shift_feature_run,
    shift_tracks_variant,
    speed_references,
    track_table,
    tree_snapshot,
    write_media_index,
    write_pre_camera_variant,
)

register_ops()

_CAMERAS: Final = ("a", "b")
_SEQUENCES: Final = ("seq_a", "seq_b")
_ENTRIES: Final[tuple[Entry, ...]] = (("", "seq_a"), ("", "seq_b"))
_FIRST: Final = _ENTRIES[0]
_SETTINGS: Final[Mapping[str, object]] = {"confidence": 0.5}
"""The settings of the variant that names no camera."""


class _FirstViews(ViewsFeature):
    """A views feature whose storage sorts before the ones that it reads.

    Runs are read in storage order, so only the order of the upstreams puts an
    upstream before this run.
    """

    name = "a-views-probe"


class _FramedViews(FramedViewsFeature):
    """A :class:`_FirstViews` that records the camera of its rows."""

    name = "a-views-framed"


class _TemplatedParams(params_module.Params):
    templates: ParquetArtifact = Field(
        default_factory=lambda: ParquetArtifact(feature="", load=ParquetLoadSpec())
    )


class _Templated(ViewsBelow):
    """A reader of a feature run with an artifact param that names no feature."""

    name = "views-probe-templated"
    Params: type[params_module.Params] = _TemplatedParams

    def __init__(
        self,
        inputs: ViewsBelow.Inputs | None = None,
        params: dict[str, object] | None = None,
    ) -> None:
        super().__init__(inputs)
        self.params = self.Params.from_overrides(params)


@pytest.fixture(autouse=True)
def views_features() -> Generator[None]:
    with registered_features(_FirstViews, _FramedViews, _Templated):
        yield


def _views(views: Mapping[str, str] | Mapping[str, dict[str, str]]) -> _FirstViews:
    return _FirstViews(ViewsInputs(()), {"views": dict(views)})


def _run(
    ds: Dataset,
    views: Mapping[str, str] | Mapping[str, dict[str, str]],
    execution_id: str | None = None,
) -> Result:
    return run_feature(ds, _views(views), execution_id=execution_id)


def _run_id(result: Result) -> str:
    assert result.run_id is not None
    return result.run_id


def _variants(ds: Dataset) -> dict[str, str]:
    """A variant of each camera over both entries, recorded as its run does."""
    return {
        camera: add_recorded_variant(ds, "trex", *_ENTRIES, camera=camera)
        for camera in _CAMERAS
    }


def _over_runs(ds: Dataset) -> dict[str, dict[str, str]]:
    """A ``speed-angvel`` run over the variant of each camera."""
    return speed_references(ds, _variants(ds))


def _naming(reference: Mapping[str, str], run_id: str) -> dict[str, str]:
    """*reference* with *run_id* in place of its run."""
    return {**reference, "run_id": run_id}


def _params(ds: Dataset, storage: str, run_id: str) -> RunParams:
    params = read_run_params(feature_run_root(ds, storage, run_id)).params
    assert params is not None
    return params


def _recorded_refs(params: RunParams) -> list[tuple[str, str | None]]:
    """Where each ``_resolved`` entry of *params* sits and what it names."""
    return [(ref.where, ref.run_id) for ref in params.resolved]


def _found(report: ReconcileReport, old: str) -> ReconcileFinding:
    (finding,) = [f for f in report.findings if f.old_address == old]
    return finding


def _index_ids(ds: Dataset, storage: str) -> set[str]:
    frame = feature_index(feature_index_path(ds, storage)).read()
    return {str(run_id) for run_id in frame["run_id"]}


def _assert_cache_hit(
    ds: Dataset,
    views: Mapping[str, str] | Mapping[str, dict[str, str]],
    run_id: str,
) -> None:
    """A fresh run of *views* has the id *run_id* and computes nothing."""
    again = _run(ds, views, execution_id="AGAIN")

    assert again.run_id == run_id
    snapshot = read_run(run_log_dir(ds.base_dir), "AGAIN")
    assert snapshot is not None
    assert snapshot["cache_hit"] is True


def _assert_moved(ds: Dataset, report: ReconcileReport, storage: str, old: str) -> str:
    """Assert that the run *old* was relocated, and return its new id."""
    finding = _found(report, old)
    assert (finding.verdict, finding.action) == (
        "identity_shift_relocatable",
        "relocated",
    ), finding.reason
    assert not feature_run_root(ds, storage, old).exists()
    assert feature_run_root(ds, storage, finding.new_address).is_dir()
    assert _index_ids(ds, storage) == {finding.new_address}
    return finding.new_address


# --- an upstream feature run moves ------------------------------------------------


def _run_over_a_shifted_upstream(
    ds: Dataset, execution_id: str | None = None
) -> tuple[dict[str, dict[str, str]], str, Result]:
    """A views run over an upstream of camera ``b`` that sits at a wrong id.

    Returns:
        The references that a reconcile gives, the wrong id of ``b``'s run and
        the views run.
    """
    refs = _over_runs(ds)
    moved = shift_feature_run(ds, refs["b"]["feature"], refs["b"]["run_id"])
    result = _run(
        ds, {**refs, "b": _naming(refs["b"], moved.old_id)}, execution_id=execution_id
    )
    return refs, moved.old_id, result


def test_a_views_run_follows_the_run_of_one_camera(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    refs, _, result = _run_over_a_shifted_upstream(ds, execution_id="VIEWS")
    storage, old = result.feature, _run_id(result)
    store = FileFailureStore(ds.base_dir)
    _ = store.note_entry_failure(
        (storage, old, *_FIRST), error="boom", execution_id="E0"
    )

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    new = _assert_moved(ds, report, storage, old)
    params = _params(ds, storage, new)
    assert params.params["views"] == refs
    assert _recorded_refs(params) == [
        ("views[a]", refs["a"]["run_id"]),
        ("views[b]", refs["b"]["run_id"]),
    ]
    snapshot = read_run(run_log_dir(ds.base_dir), "VIEWS")
    assert snapshot is not None
    assert snapshot["run_id"] == new
    assert store.entry_record((storage, new, *_FIRST)).attempts == 1
    _assert_cache_hit(ds, refs, new)


def test_a_views_run_keeps_its_frame_camera_when_a_views_run_moves(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    refs = _over_runs(ds)
    moved = shift_feature_run(ds, refs["b"]["feature"], refs["b"]["run_id"])
    views = {**refs, "b": _naming(refs["b"], moved.old_id)}
    result = run_feature(
        ds,
        _FramedViews(ViewsInputs(()), {"views": views, "reference_camera": "a"}),
    )
    storage, old = result.feature, _run_id(result)

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    new = _assert_moved(ds, report, storage, old)
    params = _params(ds, storage, new)
    assert params.params["views"] == refs
    assert params.output_frame_camera == "a"


def test_a_recomputed_entry_of_a_moved_upstream_is_drift(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    refs, _, result = _run_over_a_shifted_upstream(ds)
    storage, old = result.feature, _run_id(result)
    new = _assert_moved(ds, ds.reconcile(apply=True), storage, old)
    params = _params(ds, storage, new)
    assert drifted_entries(ds, storage, new, params) == ()

    variant = _params(ds, refs["b"]["feature"], refs["b"]["run_id"]).variant_ids()[0]
    table = track_table(*_FIRST)
    table["X"] += 50.0
    add_tracks_table(ds, variant[0], table, camera="b")
    _ = speed_references(ds, {"b": variant[0]})

    assert drifted_entries(ds, storage, new, params) == (_FIRST,)


def test_a_blocked_upstream_leaves_the_views_run(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    refs = _over_runs(ds)
    moved = shift_feature_run(ds, refs["b"]["feature"], refs["b"]["run_id"])
    # Without a marker the run cannot be confirmed, so it is not moved.
    write_identity_scheme(moved.old_root, "")
    result = _run(ds, {**refs, "b": _naming(refs["b"], moved.old_id)})
    old = _run_id(result)

    report = ds.reconcile(apply=True)

    finding = _found(report, old)
    assert (finding.verdict, finding.action) == ("identity_shift_recompute", "reported")
    assert finding.reason == (
        f"upstream feature run {moved.old_id} could not be re-addressed"
    )
    assert _index_ids(ds, result.feature) == {old}


def test_a_dry_run_changes_nothing(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = _run_over_a_shifted_upstream(ds)
    before = tree_snapshot(ds.base_dir)

    _ = ds.reconcile()

    assert_tree_unchanged(ds.base_dir, before)


def test_an_upstream_moved_by_an_earlier_pass_is_looked_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    refs, gone, result = _run_over_a_shifted_upstream(ds)
    storage, old = result.feature, _run_id(result)
    upstream = refs["b"]["feature"]
    # A process without the views feature moves the upstream alone.
    with monkeypatch.context() as context:
        context.delitem(FEATURES, _FirstViews.__name__)
        first = ds.reconcile(apply=True)
    assert _found(first, gone).action == "relocated"
    assert _found(first, old).verdict == "unresolvable_pre_provenance"

    # While the old directory is there, the run reads what it names.
    old_root = feature_run_root(ds, upstream, gone)
    _ = shutil.copytree(feature_run_root(ds, upstream, refs["b"]["run_id"]), old_root)
    held = _found(ds.reconcile(apply=True), old)
    assert (held.verdict, held.new_address) == ("ok", old)

    shutil.rmtree(old_root)
    report = ds.reconcile(apply=True)

    assert report.errors == ()
    new = _assert_moved(ds, report, storage, old)
    assert _params(ds, storage, new).params["views"] == refs
    _assert_cache_hit(ds, refs, new)


# --- the views run itself moves ---------------------------------------------------


def test_a_relocated_views_run_keeps_its_recorded_views(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    refs = _over_runs(ds)
    result = _run(ds, refs)
    storage, run_id = result.feature, _run_id(result)
    recorded = _recorded_refs(_params(ds, storage, run_id))
    moved = shift_feature_run(ds, storage, run_id)

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    assert _assert_moved(ds, report, storage, moved.old_id) == run_id
    assert _recorded_refs(_params(ds, storage, run_id)) == recorded
    assert [where for where, _ in recorded] == ["views[a]", "views[b]"]


def test_a_param_that_names_no_feature_is_no_unpinned_upstream(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    reference = _over_runs(ds)["a"]
    upstream = shift_feature_run(ds, reference["feature"], reference["run_id"])
    result = run_feature(
        ds,
        _Templated(
            _Templated.Inputs(
                (Result(feature=reference["feature"], run_id=upstream.old_id),)
            )
        ),
    )
    storage, old = result.feature, _run_id(result)

    report = ds.reconcile(apply=True)

    new = _assert_moved(ds, report, storage, old)
    assert _recorded_refs(_params(ds, storage, new)) == [
        ("inputs[0]", reference["run_id"])
    ]


# --- a tracks variant moves -------------------------------------------------------


def test_a_views_run_follows_a_variant_of_a_newer_scheme(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    variants = _variants(ds)
    moved = shift_tracks_variant(ds, variants["b"])
    result = _run(ds, {**variants, "b": moved.old_id}, execution_id="VIEWS")
    storage, old = result.feature, _run_id(result)
    recorded = recorded_tracks_reads(ds, storage, old)

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    new = _assert_moved(ds, report, storage, old)
    params = _params(ds, storage, new)
    assert recorded_tracks_reads(ds, storage, new) == recorded
    assert drifted_entries(ds, storage, new, params) == ()
    assert params.params["views"] == variants
    assert set(params.variant_ids()[0]) == set(variants.values())
    snapshot = read_run(run_log_dir(ds.base_dir), "VIEWS")
    assert snapshot is not None
    assert set(snapshot["tracks_variant"].split(",")) == set(variants.values())
    _assert_cache_hit(ds, variants, new)


def _index_clips(ds: Dataset, sequences: Sequence[str]) -> None:
    """Index a clip of each camera for each of *sequences*."""
    write_media_index(
        ds,
        [
            MediaClip(
                sequence=sequence,
                camera=camera,
                filename=f"{sequence}-{camera}.mp4",
                video_uuid=f"{sequence}-{camera}",
                frame_count=4,
            )
            for sequence in sequences
            for camera in _CAMERAS
        ],
    )


def _unnamed_variant(
    ds: Dataset,
    camera: str,
    sequences: Sequence[str],
    settings: Mapping[str, object] = _SETTINGS,
) -> str:
    """Write a variant without a camera in its id, read from *camera*.

    Its rows name *camera*, as a tracker writes them for an entry whose only camera
    it was, so a run accepts it under that camera. The media index of *ds* holds
    the clips of *sequences* already.
    """
    media = ds.get_root("media_raw")
    variant = write_pre_camera_variant(
        ds,
        "trex",
        [
            PreCameraEntry(
                sequence=sequence,
                video=media / f"{sequence}-{camera}.mp4",
                video_uid=f"{sequence}-{camera}",
            )
            for sequence in sequences
        ],
        settings=settings,
    )
    for sequence in sequences:
        _name_camera(ds, variant, sequence, camera)
    return variant


def _name_camera(ds: Dataset, variant: str, sequence: str, camera: str) -> None:
    """Record *camera* in the tracks row of *variant* and *sequence*."""
    path = tracks_index_path(ds)
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "camera" not in rows.columns:
        rows["camera"] = ""
    row = (rows["run_id"] == variant) & (rows["sequence"] == sequence)
    assert row.any()
    rows.loc[row, "camera"] = camera
    rows.to_csv(path, index=False)


def _camera_of_media(ds: Dataset, camera: str) -> str:
    """Index both cameras and write a variant without one, read from *camera*."""
    _index_clips(ds, _SEQUENCES)
    return _unnamed_variant(ds, camera, _SEQUENCES)


def _moved_to(camera: str) -> str:
    """The id to which the variant of :func:`_camera_of_media` moves."""
    return tracks_run_id("trex", "0.1", {**_SETTINGS, "camera": camera})


def _record_over(
    ds: Dataset, key: str, unnamed: str
) -> tuple[dict[str, str], str, str]:
    """Write the record of a views run that reads *unnamed* under the camera *key*.

    A run refuses a view whose key is not the camera of the variant's rows, so no
    run can write this record. A run over a stand-in of *key*, with the tables of
    *unnamed*, writes one, which is then given *unnamed* and the id that it mints.

    Returns:
        The recorded views, the storage and the run id.
    """
    settings: dict[str, object] = {"stand-in": True, "camera": key}
    stand_in = tracks_run_id("trex", "0.1", settings)
    _ = write_tracks_variant(ds.get_root("tracks"), stand_in, "trex", "0.1", settings)
    for group, sequence in _ENTRIES:
        add_tracks_table(
            ds,
            stand_in,
            track_table(group, sequence, n_rows=4),
            producer_run_id=stand_in,
            camera=key,
        )
    (other,) = [camera for camera in _CAMERAS if camera != key]
    views = {
        key: stand_in,
        other: add_recorded_variant(ds, "trex", *_ENTRIES, camera=other),
    }
    result = _run(ds, views)
    storage, written = result.feature, _run_id(result)

    views[key] = unnamed
    run_id = compute_run_id(
        _views(views),
        None,
        None,
        ResolvedScope(
            entries=set(_ENTRIES), tracks_variants=tuple(sorted(views.values()))
        ),
    )[0]
    old_root = feature_run_root(ds, storage, written)
    root = feature_run_root(ds, storage, run_id)
    _ = shutil.move(str(old_root), str(root))
    _ = feature_index(feature_index_path(ds, storage)).remap_run_id(
        written,
        run_id,
        path_rewrite=lambda stored: ds.relative_to_root(root / Path(stored).name),
    )
    document = root / "params.json"
    _ = document.write_text(document.read_text().replace(stand_in, unnamed))
    return views, storage, run_id


def test_a_views_run_follows_a_variant_to_the_id_of_its_camera(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    unnamed = _camera_of_media(ds, "b")
    views = {"a": add_recorded_variant(ds, "trex", *_ENTRIES, camera="a"), "b": unnamed}
    result = _run(ds, views)
    storage, old = result.feature, _run_id(result)

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    new = _assert_moved(ds, report, storage, old)
    followed = {**views, "b": _moved_to("b")}
    params = _params(ds, storage, new)
    assert params.params["views"] == followed
    assert set(params.variant_ids()[0]) == set(followed.values())
    _assert_cache_hit(ds, followed, new)


def test_a_view_under_another_camera_than_its_variant_stays(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    unnamed = _camera_of_media(ds, "b")
    views, storage, old = _record_over(ds, "a", unnamed)
    root = feature_run_root(ds, storage, old)
    before = tree_snapshot(root)

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    (variant,) = [
        f for f in report.findings if f.key == "tracks" and f.old_address == unnamed
    ]
    assert variant.new_address == _moved_to("b")
    finding = _found(report, old)
    assert (finding.verdict, finding.action) == ("identity_shift_recompute", "reported")
    assert "views[a]" in finding.reason
    assert unnamed in finding.reason
    assert_tree_unchanged(root, before)
    assert _index_ids(ds, storage) == {old}
    assert _params(ds, storage, old).params["views"] == views


# --- a variant of one camera is also read through a link ---------------------------


@dataclass(frozen=True)
class _Linked:
    """A dataset and the one it links, both holding the variant of camera ``b``.

    Attributes:
        ds: The dataset that is reconciled.
        source: The linked dataset, which holds camera ``b`` of the entries that
            *ds* reads through the link.
        views: The variants that a views run names, ``b``'s naming no camera.
    """

    ds: Dataset
    source: Dataset
    views: dict[str, str]

    def run(self, *sequences: str) -> Result:
        """A views run over *sequences*."""
        return run_feature(
            self.ds,
            _views(self.views),
            scope=Scope(entries=[("", sequence) for sequence in sequences]),
        )


def _linked(tmp_path: Path, *, own_a: str = "") -> _Linked:
    """``seq_a`` of camera ``b`` is own, ``seq_c`` of it is in a linked dataset.

    Camera ``a`` has both entries in the dataset itself, under its recorded
    variant, or with *own_a* under one that also moves to its camera id.
    """
    source = make_dataset(tmp_path / "source")
    _index_clips(source, ("seq_c",))
    linked = _unnamed_variant(source, "b", ("seq_c",))
    ds = make_dataset(tmp_path / "ds")
    _index_clips(ds, ("seq_a", "seq_c") if own_a else ("seq_a",))
    unnamed = _unnamed_variant(ds, "b", ("seq_a",))
    assert unnamed == linked
    if own_a:
        other = _unnamed_variant(ds, "a", ("seq_a", "seq_c"), settings={"a": own_a})
        # The second write of the index dropped the camera cell of the first.
        _name_camera(ds, unnamed, "seq_a", "b")
    else:
        other = add_recorded_variant(
            ds, "trex", ("", "seq_a"), ("", "seq_c"), camera="a"
        )
    source.save()
    _link(ds, source)
    return _Linked(ds, source, {"a": other, "b": unnamed})


def _link(
    ds: Dataset, source: Dataset, provides: tuple[LinkedKind, ...] = ("tracks",)
) -> None:
    link = DatasetLink(
        id=f"source-{source.uuid}", path=str(source.base_dir), provides=provides
    )
    _ = ds.add_link(link, save=False)
    ds.save()


def _take_offline(ds: Dataset, source: Dataset) -> Dataset:
    """Make *source* unreachable, and open *ds* again."""
    manifest = source.manifest_path
    _ = manifest.rename(manifest.with_name("dataset.yaml.away"))
    return Dataset(manifest_path=ds.manifest_path).load()


def _link_back(ds: Dataset, source: Dataset) -> Dataset:
    """Restore *source*, and open *ds* again."""
    manifest = source.manifest_path
    _ = manifest.with_name("dataset.yaml.away").rename(manifest)
    return Dataset(manifest_path=ds.manifest_path).load()


def _waiting(capsys: pytest.CaptureFixture[str], run_id: str) -> list[str]:
    return [line for line in capsys.readouterr().err.splitlines() if run_id in line]


def _assert_waits(
    ds: Dataset,
    capsys: pytest.CaptureFixture[str],
    storage: str,
    run_id: str,
) -> None:
    """A dry run and an apply leave the run *run_id* and report that it waits."""
    for apply in (False, True):
        report = ds.reconcile(apply=apply)
        assert report.errors == ()
        finding = _found(report, run_id)
        assert (finding.verdict, finding.new_address) == ("ok", run_id)
        (line,) = _waiting(capsys, run_id)
        assert "link" in line and "wait" in line
    assert _index_ids(ds, storage) == {run_id}
    assert "tracking" in [record.key for record in pending_moves(ds.base_dir)]


def _assert_to_recompute(
    ds: Dataset, storage: str, run_id: str, unnamed: str, passes: int = 2
) -> None:
    """Each pass reports the run *run_id* for a recompute and leaves it."""
    for _ in range(passes):
        report = ds.reconcile(apply=True)
        assert report.errors == ()
        finding = _found(report, run_id)
        assert (finding.verdict, finding.action) == (
            "identity_shift_recompute",
            "reported",
        )
        assert "through a link" in finding.reason
        assert unnamed in finding.reason
        assert _index_ids(ds, storage) == {run_id}


@pytest.mark.parametrize("sequences", [("seq_c",), ("seq_a", "seq_c")])
def test_a_views_run_over_linked_rows_waits_for_the_link(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], sequences: tuple[str, ...]
) -> None:
    both = _linked(tmp_path)
    result = both.run(*sequences)
    storage, old = result.feature, _run_id(result)
    away = _take_offline(both.ds, both.source)

    _assert_waits(away, capsys, storage, old)

    back = _link_back(away, both.source)
    if "seq_a" in sequences:
        _assert_to_recompute(back, storage, old, both.views["b"])
        return
    report = back.reconcile(apply=True)
    assert _found(report, old).verdict == "ok"
    _assert_cache_hit_over(back, both.views, sequences, old)


def _assert_cache_hit_over(
    ds: Dataset, views: Mapping[str, str], sequences: Sequence[str], run_id: str
) -> None:
    again = run_feature(
        ds,
        _views(views),
        scope=Scope(entries=[("", sequence) for sequence in sequences]),
        execution_id="LINKED",
    )
    assert again.run_id == run_id
    snapshot = read_run(run_log_dir(ds.base_dir), "LINKED")
    assert snapshot is not None
    assert snapshot["cache_hit"] is True


@pytest.mark.parametrize("sequences", [("seq_c",), ("seq_a", "seq_c")])
def test_a_views_run_over_linked_rows_and_an_online_link(
    tmp_path: Path, sequences: tuple[str, ...]
) -> None:
    both = _linked(tmp_path)
    result = both.run(*sequences)
    storage, old = result.feature, _run_id(result)

    if "seq_a" in sequences:
        _assert_to_recompute(both.ds, storage, old, both.views["b"])
        return
    report = both.ds.reconcile(apply=True)

    assert report.errors == ()
    assert _found(report, old).verdict == "ok"
    _assert_cache_hit_over(both.ds, both.views, sequences, old)


@pytest.mark.parametrize("offline", [False, True])
@pytest.mark.parametrize("sequences", [("seq_c",), ("seq_a", "seq_c")])
def test_a_views_run_over_a_source_that_moved_first_is_computed_again(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    sequences: tuple[str, ...],
    offline: bool,
) -> None:
    both = _linked(tmp_path)
    result = both.run(*sequences)
    storage, old = result.feature, _run_id(result)
    assert both.source.reconcile(apply=True).errors == ()
    ds = both.ds
    if offline:
        away = _take_offline(ds, both.source)
        _assert_waits(away, capsys, storage, old)
        ds = _link_back(away, both.source)

    _assert_to_recompute(ds, storage, old, both.views["b"])


def test_a_views_run_waits_as_a_whole_when_one_camera_is_undecided(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    both = _linked(tmp_path, own_a="own")
    result = both.run("seq_a", "seq_c")
    storage, old = result.feature, _run_id(result)
    away = _take_offline(both.ds, both.source)

    _assert_waits(away, capsys, storage, old)
    assert _params(away, storage, old).params["views"] == both.views

    _assert_to_recompute(_link_back(away, both.source), storage, old, both.views["b"])


def _fresh(ds: Dataset, views: Mapping[str, str], *sequences: str) -> tuple[str, bool]:
    """The id of a fresh views run over *sequences*, and whether it computed none."""
    result = run_feature(
        ds,
        _views(views),
        scope=Scope(entries=[("", sequence) for sequence in sequences]),
        execution_id="FRESH",
    )
    snapshot = read_run(run_log_dir(ds.base_dir), "FRESH")
    assert snapshot is not None
    return _run_id(result), bool(snapshot["cache_hit"])


def _computed(ds: Dataset, views: Mapping[str, str], *sequences: str) -> Result:
    """A views run over *sequences*, or over every entry of the variants."""
    scope = Scope(entries=[("", q) for q in sequences]) if sequences else None
    return run_feature(ds, _views(views), scope=scope)


def _drop_rows(ds: Dataset, variant: str, sequence: str) -> None:
    """Remove the tracks row of *variant* and *sequence*."""
    path = tracks_index_path(ds)
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    dropped = (rows["run_id"] == variant) & (rows["sequence"] == sequence)
    assert dropped.any()
    rows[~dropped].to_csv(path, index=False)


@pytest.mark.parametrize("own_a", [False, True], ids=["a-recorded", "a-moved"])
def test_a_linked_row_of_another_camera_is_no_row_of_a_view(
    tmp_path: Path, own_a: bool
) -> None:
    """The link drops camera ``b`` of an entry, and keeps a row of camera ``a``.

    The row of ``a`` is under the id that the run names, or, once its source moved
    ``a``, under the new id of it. The dataset then has a row of ``a`` itself.
    """
    source = make_dataset(tmp_path / "source")
    _index_clips(source, ("seq_c",))
    ds = make_dataset(tmp_path / "ds")
    _index_clips(ds, ("seq_a", "seq_c"))
    b = _unnamed_variant(source, "b", ("seq_c",))
    assert _unnamed_variant(ds, "b", ("seq_a",)) == b
    if own_a:
        a = _unnamed_variant(source, "a", ("seq_c",), settings={"a": "own"})
        sequences = ("seq_a", "seq_c")
        assert _unnamed_variant(ds, "a", sequences, settings={"a": "own"}) == a
        _name_camera(source, b, "seq_c", "b")
        _name_camera(ds, b, "seq_a", "b")
    else:
        a = add_recorded_variant(source, "trex", ("", "seq_c"), camera="a")
        assert add_recorded_variant(ds, "trex", ("", "seq_a"), camera="a") == a
    source.save()
    _link(ds, source)
    result = _computed(ds, {"a": a, "b": b}, "seq_a", "seq_c")
    storage, old = result.feature, _run_id(result)
    if own_a:
        assert source.reconcile(apply=True).errors == ()
        b_in_source = tracks_run_id("trex", "0.1", {**_SETTINGS, "camera": "b"})
    else:
        b_in_source = b
    _drop_rows(source, b_in_source, "seq_c")

    # Before the move here, no own row hides the linked one under the new id of a.
    dry = ds.reconcile()
    report = ds.reconcile(apply=True)

    assert _found(dry, old).verdict == "identity_shift_relocatable"

    assert report.errors == ()
    _ = _assert_moved(ds, report, storage, old)


@dataclass(frozen=True)
class _LinkedA:
    """Camera ``a`` of ``seq_a`` is in a linked dataset alone, camera ``b`` is own."""

    ds: Dataset
    source: Dataset
    views: dict[str, str]


def _linked_a(tmp_path: Path) -> _LinkedA:
    source = make_dataset(tmp_path / "source")
    _index_clips(source, ("seq_a",))
    a = _unnamed_variant(source, "a", ("seq_a",), settings={"a": "own"})
    ds = make_dataset(tmp_path / "ds")
    _index_clips(ds, ("seq_a",))
    b = _unnamed_variant(ds, "b", ("seq_a",))
    source.save()
    _link(ds, source)
    return _LinkedA(ds, source, {"a": a, "b": b})


def _moved_a() -> str:
    return tracks_run_id("trex", "0.1", {"a": "own", "camera": "a"})


@pytest.mark.parametrize("offline", [False, True])
def test_a_source_that_moved_the_variant_of_a_camera_only_the_link_holds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], offline: bool
) -> None:
    both = _linked_a(tmp_path)
    result = _computed(both.ds, both.views, "seq_a")
    storage, old = result.feature, _run_id(result)
    assert both.source.reconcile(apply=True).errors == ()
    ds = both.ds
    if offline:
        away = _take_offline(ds, both.source)
        _assert_waits(away, capsys, storage, old)
        ds = _link_back(away, both.source)

    _assert_to_recompute(ds, storage, old, both.views["a"])

    current = {"a": _moved_a(), "b": _moved_to("b")}
    assert _fresh(ds, current, "seq_a")[0] != old


def test_a_camera_only_the_link_holds_does_not_stop_the_move(tmp_path: Path) -> None:
    both = _linked_a(tmp_path)
    result = _computed(both.ds, both.views, "seq_a")
    storage, old = result.feature, _run_id(result)

    report = both.ds.reconcile(apply=True)

    assert report.errors == ()
    new = _assert_moved(both.ds, report, storage, old)
    current = {"a": both.views["a"], "b": _moved_to("b")}
    assert _fresh(both.ds, current, "seq_a") == (new, True)


def test_a_camera_that_stays_here_and_moved_in_a_link_is_reported(
    tmp_path: Path,
) -> None:
    """Camera ``a`` has an own entry and a linked one, and only the source moves it."""
    source = make_dataset(tmp_path / "source")
    _index_clips(source, ("seq_c",))
    a = _unnamed_variant(source, "a", ("seq_c",), settings={"a": "own"})
    ds = make_dataset(tmp_path / "ds")
    _index_clips(ds, ("seq_a", "seq_c"))
    b = _unnamed_variant(ds, "b", ("seq_a", "seq_c"))
    assert _unnamed_variant(ds, "a", ("seq_a",), settings={"a": "own"}) == a
    for sequence in ("seq_a", "seq_c"):
        _name_camera(ds, b, sequence, "b")
    source.save()
    _link(ds, source)
    result = _computed(ds, {"a": a, "b": b}, "seq_a", "seq_c")
    storage, old = result.feature, _run_id(result)
    # Without a clip of camera a, nothing tells the camera of its variant here.
    write_media_index(
        ds,
        [
            MediaClip(
                sequence=sequence,
                camera=camera,
                filename=f"{sequence}-{camera}.mp4",
                video_uuid=f"{sequence}-{camera}",
                frame_count=4,
            )
            for sequence in ("seq_a", "seq_c")
            for camera in ("b", "c")
        ],
    )
    assert source.reconcile(apply=True).errors == ()

    _assert_to_recompute(ds, storage, old, a)


def _with_a_lost_entry(tmp_path: Path) -> tuple[Dataset, dict[str, str]]:
    """Camera ``a`` holds ``seq_a`` and ``seq_d``, camera ``b`` ``seq_a`` alone."""
    ds = make_dataset(tmp_path / "ds")
    _index_clips(ds, ("seq_a",))
    b = _unnamed_variant(ds, "b", ("seq_a",))
    a = add_recorded_variant(ds, "trex", ("", "seq_a"), ("", "seq_d"), camera="a")
    return ds, {"a": a, "b": b}


def _linked_variant(
    tmp_path: Path, ds: Dataset, camera: str, sequence: str, name: str = "other"
) -> Dataset:
    """Link a dataset that holds a variant of *camera* over *sequence*."""
    source = make_dataset(tmp_path / name)
    _ = add_recorded_variant(source, "trex", ("", sequence), camera=camera)
    source.save()
    _link(ds, source)
    return source


@pytest.mark.parametrize("offline", [False, True])
def test_an_entry_that_a_views_run_lost_is_not_judged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], offline: bool
) -> None:
    ds, views = _with_a_lost_entry(tmp_path)
    if offline:
        source = _linked_variant(tmp_path, ds, "c", "seq_z")
    else:
        source = _linked_variant(tmp_path, ds, "c", "seq_d")
    result = _computed(ds, views)
    storage, old = result.feature, _run_id(result)
    if offline:
        ds = _take_offline(ds, source)

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    new = _assert_moved(ds, report, storage, old)
    assert _waiting(capsys, old) == []
    assert _fresh(ds, {**views, "b": _moved_to("b")}, "seq_a") == (new, True)


def test_an_unread_features_link_keeps_every_entry(tmp_path: Path) -> None:
    """The output of ``seq_d`` may be behind the link that provides features."""
    ds, views = _with_a_lost_entry(tmp_path)
    _ = _linked_variant(tmp_path, ds, "c", "seq_d")
    outputs = make_dataset(tmp_path / "outputs")
    outputs.save()
    _link(ds, outputs, ("features",))
    result = _computed(ds, views)
    storage, old = result.feature, _run_id(result)
    away = _take_offline(ds, outputs)

    _assert_to_recompute(away, storage, old, views["b"], passes=1)


def test_a_lost_entry_beside_a_linked_one_leaves_the_run_current(
    tmp_path: Path,
) -> None:
    both = _linked(tmp_path)
    _ = add_tracks_table(both.ds, both.views["a"], track_table("", "seq_d"), camera="a")
    result = both.run("seq_c", "seq_d")
    old = _run_id(result)

    report = both.ds.reconcile(apply=True)

    assert report.errors == ()
    assert _found(report, old).verdict == "ok"
    assert _fresh(both.ds, both.views, "seq_c") == (old, True)


@dataclass(frozen=True)
class _Served:
    """A run that serves ``seq_c`` from a linked run of the same id."""

    ds: Dataset
    views: dict[str, str]
    outputs: Dataset
    storage: str
    run_id: str


def _served(tmp_path: Path) -> _Served:
    """``seq_c`` of camera ``b`` is read, and its output served, through links."""
    tracks = make_dataset(tmp_path / "tracks")
    outputs = make_dataset(tmp_path / "outputs")
    for source in (tracks, outputs):
        _index_clips(source, ("seq_c",))
        b = _unnamed_variant(source, "b", ("seq_c",))
        a = add_recorded_variant(source, "trex", ("", "seq_c"), camera="a")
        source.save()
    views = {"a": a, "b": b}
    first = _computed(outputs, views, "seq_c")
    ds = make_dataset(tmp_path / "ds")
    _index_clips(ds, ("seq_a",))
    assert _unnamed_variant(ds, "b", ("seq_a",)) == b
    assert add_recorded_variant(ds, "trex", ("", "seq_a"), camera="a") == a
    _link(ds, tracks)
    _link(ds, outputs, ("features",))
    result = _computed(ds, views, "seq_a", "seq_c")
    assert result.run_id == first.run_id
    rows = feature_index(feature_index_path(ds, result.feature)).read()
    assert set(rows["sequence"]) == {"seq_a"}
    return _Served(ds, views, outputs, result.feature, _run_id(result))


@pytest.mark.parametrize("offline", [False, True])
def test_an_entry_served_from_a_linked_run_is_judged(
    tmp_path: Path, offline: bool
) -> None:
    served = _served(tmp_path)
    ds = _take_offline(served.ds, served.outputs) if offline else served.ds

    _assert_to_recompute(ds, served.storage, served.run_id, served.views["b"], passes=1)


def test_an_output_without_a_row_is_judged(tmp_path: Path) -> None:
    """A run stopped after it wrote an output and before it wrote the row."""
    both = _linked(tmp_path)
    result = both.run("seq_a", "seq_c")
    storage, old = result.feature, _run_id(result)
    path = feature_index_path(both.ds, storage)
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows[rows["sequence"] != "seq_c"].to_csv(path, index=False)

    _assert_to_recompute(both.ds, storage, old, both.views["b"], passes=1)


def test_an_unread_link_is_waited_for_before_a_move_is_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    both = _linked(tmp_path)
    _ = _linked_variant(tmp_path, both.ds, "c", "seq_c")
    result = both.run("seq_c")
    storage, old = result.feature, _run_id(result)
    away = _take_offline(both.ds, both.source)

    _assert_waits(away, capsys, storage, old)

    back = _link_back(away, both.source)
    report = back.reconcile(apply=True)
    assert _found(report, old).verdict == "ok"
    assert _fresh(back, both.views, "seq_c") == (old, True)


def _over_two_links(tmp_path: Path) -> tuple[_Linked, Result]:
    """A run over ``seq_c`` and ``seq_d``, each read through a link of its own.

    The source of ``seq_c`` keeps camera ``b``, and that of ``seq_d`` moves it.
    """
    both = _linked(tmp_path)
    second = make_dataset(tmp_path / "second")
    _index_clips(second, ("seq_d",))
    assert _unnamed_variant(second, "b", ("seq_d",)) == both.views["b"]
    second.save()
    _link(both.ds, second)
    _ = add_tracks_table(both.ds, both.views["a"], track_table("", "seq_d"), camera="a")
    result = both.run("seq_c", "seq_d")
    assert second.reconcile(apply=True).errors == ()
    return both, result


def test_a_views_run_that_was_not_processed_keeps_the_move(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    both, result = _over_two_links(tmp_path)
    storage, unnamed = result.feature, both.views["b"]
    read = reconcile_features.feature_slug_of

    def refuse(storage_name: str) -> str:
        if storage_name == storage:
            raise OSError("the run cannot be read")
        return read(storage_name)

    monkeypatch.setattr(reconcile_features, "feature_slug_of", refuse)

    report = both.ds.reconcile(apply=True)

    assert len(report.errors) == 1
    assert "tracking" in [record.key for record in pending_moves(both.ds.base_dir)]
    runs = runs_by_reading(both.ds, unnamed, _moved_to("b"))
    assert runs["source_moved"] == [f"{storage}/{_run_id(result)}"]


def test_a_variant_written_again_names_a_views_run_over_a_moved_source(
    tmp_path: Path,
) -> None:
    both = _linked(tmp_path)
    result = both.run("seq_c")
    unnamed = both.views["b"]
    assert both.source.reconcile(apply=True).errors == ()
    assert both.ds.reconcile(apply=True).errors == ()
    _ = add_tracks_table(
        both.ds, unnamed, track_table("", "seq_e", n_rows=4), camera="b"
    )

    report = both.ds.reconcile(apply=True)

    (held,) = [f for f in report.findings if f.key == "tracking"]
    named = f"{result.feature}/{_run_id(result)}"
    assert f"has moved since, to compute again: {named}" in held.reason


def test_a_link_without_a_features_root_holds_no_output(tmp_path: Path) -> None:
    """A dataset that declares no ``features`` root is linked for both kinds.

    ``seq_a`` has both cameras here, so the views run follows the move of ``b``.
    """
    ds = make_dataset(tmp_path / "ds")
    _index_clips(ds, ("seq_a",))
    b = _unnamed_variant(ds, "b", ("seq_a",))
    a = add_recorded_variant(ds, "trex", ("", "seq_a"), camera="a")
    result = _computed(ds, {"a": a, "b": b})
    storage, old = result.feature, _run_id(result)
    source = make_dataset(tmp_path / "source")
    _ = add_recorded_variant(source, "trex", ("", "seq_z"), camera="c")
    del source.manifest.roots["features"]
    source.save()
    _link(ds, source, ("tracks", "features"))
    ds = Dataset(manifest_path=ds.manifest_path).load()
    before = tree_snapshot(ds.base_dir)

    dry = ds.reconcile()

    assert dry.errors == ()
    assert _found(dry, old).verdict == "identity_shift_relocatable"
    assert_tree_unchanged(ds.base_dir, before)
    report = ds.reconcile(apply=True)
    assert report.errors == ()
    _ = _assert_moved(ds, report, storage, old)
