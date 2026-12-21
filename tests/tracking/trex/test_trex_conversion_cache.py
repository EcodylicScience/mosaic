"""The shared TREx conversion: what is reused, what is refused, and what it costs.

A conversion is the expensive half of a TREx run and the tracking that follows it
is cheap, so a track-parameter sweep should convert once. What makes that safe
rather than merely fast is the address: a slot is named by both the convert-phase
digest *and* the source content identity, so a hit is proof that this ``.pv`` was
made from these pixels under these detection settings. This file pins that
proof, and the four ways it can be lost -- a loosened key, a settings file that
does not reach the tracking argv, a published slot that is rewritten, and a
sweeper that reclaims one still in use.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import mosaic.tracking.trex.dataset_runs as dr
from mosaic.core.dataset import Dataset, new_dataset_manifest
from mosaic.core.pipeline._utils import hash_params
from mosaic.core.pipeline.file_digest import output_digest
from mosaic.core.pipeline.job import JobContext
from mosaic.core.pipeline.markers import (
    InflightMarker,
    PhaseMarker,
    phase_fields,
    read_phase_marker,
    write_phase_marker,
)
from mosaic.core.pipeline.op_identity import parse_op_run_id
from mosaic.core.pipeline.ops import OPS
from mosaic.core.pipeline.tracking_roots import TRACKING_ROOTS
from mosaic.tracking.common.scope import TrackerWorkItem
from mosaic.tracking.trex.conversion_cache import (
    CONVERSION_STEM,
    CONVERT_KIND,
    conversion_run_id,
    conversion_slot,
)
from mosaic.tracking.trex.params import TrexParams
from mosaic.tracking.trex.version import TREX_CONVERT_VERSION

from tests.helpers import (
    FakeTrex,
    clip_facts,
    holder_on_disk,
    install_fake_trex,
    make_dataset,
    observed,
    renewed_while_silent,
    taken_by_a_live_process,
    wait_for,
    write_media_index,
)

# --- fixtures --------------------------------------------------------------


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    """One sequence, ``vid1``, whose media carries a content identity."""
    dataset = make_dataset(tmp_path, name="cache")
    write_media_index(dataset, ["vid1"], uids={"vid1": "uid-vid1"})
    return dataset


def slot_of(ds: Dataset, uid: str = "uid-vid1") -> Path:
    """The one published slot, found by walking rather than by recomputing it."""
    root = ds.get_root(CONVERT_KIND)
    return next(p for p in root.rglob(uid) if p.is_dir())


def slots(ds: Dataset) -> list[Path]:
    root = ds.get_root(CONVERT_KIND)
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("uid-*") if p.is_dir())


# --- the address -----------------------------------------------------------


def test_the_slot_run_id_is_the_convert_phase_hash(ds: Dataset, trex: FakeTrex) -> None:
    """One digest, not two that can drift.

    The conversion run root's name and the ``params_hash`` every convert marker
    records are the same value by construction. A second hash function would let
    the gate and the address disagree, and every slot would then miss forever
    while looking correct.
    """
    _ = dr.run_trex(ds, TrexParams(detect_type="background_subtraction"))
    slot = slot_of(ds)
    parsed = parse_op_run_id(slot.parent.name)
    assert parsed is not None
    assert parsed.kind == CONVERT_KIND
    assert parsed.version == TREX_CONVERT_VERSION

    marker = read_phase_marker(slot, "convert")
    assert marker is not None
    assert parsed.digest == marker.params_hash


def test_the_slot_name_carries_the_source_and_the_recipe(
    ds: Dataset, trex: FakeTrex
) -> None:
    """Both terms in the path is what makes a published slot immutable."""
    _ = dr.run_trex(ds, TrexParams(detect_type="background_subtraction"))
    slot = slot_of(ds)
    assert slot.name == "uid-vid1"
    assert slot.parent.name.startswith(f"{CONVERT_KIND}.{TREX_CONVERT_VERSION}-")


@pytest.mark.parametrize(
    ("uids", "slot"),
    [
        (("uid-a",), "uid-a"),
        (("uid-a", "uid-b"), "bc66dddc23"),
        (("uid-b", "uid-a"), "4ed357de65"),
        (("uid-a", "uid-b", "uid-c"), "69075df7d1"),
        (("uid-a", ""), None),
        (("",), None),
        ((), None),
    ],
    ids=[
        "one",
        "two",
        "two-reordered",
        "three",
        "one-unidentified",
        "none",
        "no-facts",
    ],
)
def test_a_slot_is_addressed_as_it_was(
    ds: Dataset, uids: tuple[str, ...], slot: str | None
) -> None:
    """Pinned, because a moved address converts every cached session again.

    One clip is its own identity, several are their ordered composition, and a
    clip without an identity leaves nothing to address a slot by.
    """
    item = TrackerWorkItem(
        group="",
        sequence="s",
        key="s",
        video_paths=tuple(Path(f"c{order}.mp4") for order in range(max(len(uids), 1))),
        source_facts=tuple(clip_facts(video_uuid=uid) for uid in uids),
    )

    found = conversion_slot(ds, {}, item)

    assert (None if found is None else found.name) == slot


def test_a_track_only_change_reuses_the_conversion(ds: Dataset, trex: FakeTrex) -> None:
    """The feature: a sweep converts once and tracks many times."""
    _ = dr.run_trex(
        ds, TrexParams(detect_type="background_subtraction", track_max_speed=50)
    )
    _ = dr.run_trex(
        ds, TrexParams(detect_type="background_subtraction", track_max_speed=120)
    )
    _ = dr.run_trex(
        ds, TrexParams(detect_type="background_subtraction", track_max_speed=200)
    )

    assert len(trex.converted) == 1, "a track-only change must not reconvert"
    assert len(trex.tracked) == 3
    assert len(slots(ds)) == 1


def test_a_convert_change_mints_a_new_slot(ds: Dataset, trex: FakeTrex) -> None:
    """A cache keyed too loosely would serve a `.pv` made under other detection."""
    _ = dr.run_trex(
        ds, TrexParams(detect_type="background_subtraction", detect_conf_threshold=0.5)
    )
    _ = dr.run_trex(
        ds, TrexParams(detect_type="background_subtraction", detect_conf_threshold=0.9)
    )

    assert len(trex.converted) == 2
    assert len(slots(ds)) == 2


def test_a_replaced_source_video_mints_a_different_slot(
    ds: Dataset, trex: FakeTrex
) -> None:
    """Same path, new bytes: never the same conversion, and never rewritten."""
    _ = dr.run_trex(ds, TrexParams(detect_type="background_subtraction"))
    first = slot_of(ds, "uid-vid1")
    write_media_index(ds, ["vid1"], uids={"vid1": "uid-replaced"})
    _ = dr.run_trex(ds, TrexParams(detect_type="background_subtraction"))

    assert len(trex.converted) == 2
    assert first.exists(), "a published slot is never rebuilt in place"
    assert (first / f"{CONVERSION_STEM}.pv").exists()
    assert len(slots(ds)) == 2


def test_media_without_a_uid_converts_in_place_and_says_so(
    tmp_path: Path, trex: FakeTrex, capsys: pytest.CaptureFixture[str]
) -> None:
    """A path is a mutable key, so media with no content identity is not cached."""
    dataset = make_dataset(tmp_path, name="nouid")
    write_media_index(dataset, ["vid1"], uids={"vid1": ""})

    run_id = dr.run_trex(dataset, TrexParams(detect_type="background_subtraction"))
    assert slots(dataset) == []
    marker = read_phase_marker(dataset.get_root("trex") / run_id / "vid1", "convert")
    assert marker is not None
    assert "_tracking/trex/" in marker.recorded_output
    assert "reprobe-media" in capsys.readouterr().err


def test_a_cache_hit_and_a_fresh_convert_produce_one_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reuse must not leak into identity.

    A dataset that converted and one that hit the cache have to agree on the run
    identifier, on the tracks variant, and on the table itself. If any of the
    path or hit/miss decision reached ``trex_settings``, a sweep's runs would
    stop being comparable -- which is the entire purpose of the sweep.
    """
    warm_ids: list[str] = []
    tables: list[pd.DataFrame] = []
    for name in ("cold", "warm"):
        fake = install_fake_trex(monkeypatch)
        base = tmp_path / name
        base.mkdir()
        dataset = Dataset(manifest_path=new_dataset_manifest(name, base_dir=base)).load(
            ensure_roots=True
        )
        write_media_index(dataset, ["vid1"], uids={"vid1": "uid-vid1"})
        if name == "warm":
            # Prime the cache with a run at other tracking settings, so the run
            # under test is a hit rather than a conversion.
            _ = dr.run_trex(
                dataset,
                TrexParams(detect_type="background_subtraction", track_max_speed=999),
            )
        warm_ids.append(
            dr.run_trex(
                dataset,
                TrexParams(detect_type="background_subtraction", track_max_speed=50),
            )
        )
        table = sorted(dataset.get_root("tracks").rglob("*.parquet"))
        tables.append(pd.read_parquet(table[-1]))
        if name == "warm":
            assert len(fake.converted) == 1, "the second run must be a cache hit"

    assert warm_ids[0] == warm_ids[1]
    pd.testing.assert_frame_equal(tables[0], tables[1])


# --- the settings file, which is what carries detection into tracking -------


def test_the_track_argv_names_the_conversions_settings_file(
    ds: Dataset, trex: FakeTrex
) -> None:
    """The sharpest regression this change can have.

    TREx looks for a settings file at ``<output_dir>/<pv stem>.settings`` and not
    beside the ``.pv``, so once a conversion is shared the implicit lookup finds
    nothing -- silently, because a merely composed name that does not exist is
    not an error. Everything the conversion recorded would fall back to what
    ``detect_type`` implies, and the run would say nothing about it.
    """
    _ = dr.run_trex(ds, TrexParams(detect_type="background_subtraction"))
    settings_path = trex.track_kwargs[0]["settings_path"]
    assert isinstance(settings_path, Path)
    assert settings_path.is_absolute(), "a relative -s resolves under -d"
    assert settings_path == slot_of(ds) / f"{CONVERSION_STEM}.settings"
    assert settings_path.exists()


def test_no_settings_file_means_no_dash_s(ds: Dataset, trex: FakeTrex) -> None:
    """A named-but-missing ``-s`` is an error, so it is named only when it exists.

    The pre-marker directories a dataset may already hold never had one, and they
    must keep tracking exactly as they did.
    """
    trex.write_settings = False
    _ = dr.run_trex(ds, TrexParams(detect_type="background_subtraction"))
    assert trex.track_kwargs[0]["settings_path"] is None


def test_a_conversion_without_settings_is_not_published(
    ds: Dataset, trex: FakeTrex, capsys: pytest.CaptureFixture[str]
) -> None:
    """Refused as a *shared* artifact, but never thrown away.

    Sharing a ``.pv`` whose parameters cannot be recovered would make every later
    run track under defaults. Discarding hours of detector inference over a
    missing sidecar would be worse, so the conversion stays with the run that
    made it -- which is exactly where it lived before this cache existed.
    """
    trex.write_settings = False
    run_id = dr.run_trex(ds, TrexParams(detect_type="background_subtraction"))
    assert slots(ds) == [], (
        "an unpublished slot must not be left behind: an empty directory carries "
        "no marker, which the sweeper refuses as `foreign` permanently"
    )
    kept = ds.get_root("trex") / run_id / "vid1" / f"{CONVERSION_STEM}.pv"
    assert kept.exists(), "the conversion must survive, unshared"
    assert "instead of sharing it" in capsys.readouterr().err


def test_a_cache_hit_without_a_settings_file_reconverts(
    ds: Dataset, trex: FakeTrex
) -> None:
    """A `.pv` whose parameters are gone is a miss, never a silent hit."""
    _ = dr.run_trex(ds, TrexParams(detect_type="background_subtraction"))
    (slot_of(ds) / f"{CONVERSION_STEM}.settings").unlink()
    shutil.rmtree(ds.get_root("trex"))

    _ = dr.run_trex(
        ds, TrexParams(detect_type="background_subtraction", track_max_speed=120)
    )
    assert len(trex.converted) == 2


# --- publish ----------------------------------------------------------------


def test_the_conversion_results_file_is_not_published(
    ds: Dataset, trex: FakeTrex
) -> None:
    """TREx writes one unconditionally; it must not sit beside a shared `.pv`.

    A results load with no explicit path falls back to the *input* folder, which
    under this layout is the slot. Deleting it at publish makes that unreachable
    by construction rather than by argument.
    """
    _ = dr.run_trex(ds, TrexParams(detect_type="background_subtraction"))
    slot = slot_of(ds)
    assert list(slot.glob("*.results")) == []
    assert list(slot.glob("*.results.meta")) == []
    assert (slot / f"{CONVERSION_STEM}.pv").exists()


def test_the_slot_holds_only_what_a_later_run_needs(
    ds: Dataset, trex: FakeTrex
) -> None:
    """The published shape, pinned. A diff is intended and re-pinned, or a defect."""
    _ = dr.run_trex(ds, TrexParams(detect_type="background_subtraction"))
    slot = slot_of(ds)
    assert sorted(p.name for p in slot.iterdir()) == [
        ".mosaic-convert.json",
        f"{CONVERSION_STEM}.pv",
        f"{CONVERSION_STEM}.settings",
    ]


def test_a_torn_publish_leaves_no_marker(ds: Dataset, trex: FakeTrex) -> None:
    """Reuse needs the marker *and* the output, so a partial slot is never served."""
    _ = dr.run_trex(ds, TrexParams(detect_type="background_subtraction"))
    slot = slot_of(ds)
    (slot / ".mosaic-convert.json").unlink()
    shutil.rmtree(ds.get_root("trex"))

    _ = dr.run_trex(
        ds, TrexParams(detect_type="background_subtraction", track_max_speed=120)
    )
    assert len(trex.converted) == 2, "a slot with no marker must not be bound"


def test_no_staging_directory_survives_a_clean_run(ds: Dataset, trex: FakeTrex) -> None:
    _ = dr.run_trex(ds, TrexParams(detect_type="background_subtraction"))
    assert list(slot_of(ds).glob(".incoming-*")) == []


# --- adoption ---------------------------------------------------------------


def _legacy_conversion(ds: Dataset, trex: FakeTrex) -> Path:
    """Run once, then move the conversion back into the run directory.

    This is the shape every dataset converted before the cache existed is in: a
    `.pv` and its settings beside the tracking output, with a convert marker
    naming them.
    """
    run_id = dr.run_trex(ds, TrexParams(detect_type="background_subtraction"))
    work_dir = ds.get_root("trex") / run_id / "vid1"
    slot = slot_of(ds)
    for name in (f"{CONVERSION_STEM}.pv", f"{CONVERSION_STEM}.settings"):
        shutil.move(str(slot / name), str(work_dir / name))
    marker = read_phase_marker(work_dir, "convert")
    assert marker is not None
    write_phase_marker(
        work_dir,
        marker.model_copy(
            update={
                "recorded_output": ds.relative_to_root(
                    work_dir / f"{CONVERSION_STEM}.pv"
                )
            }
        ),
    )
    shutil.rmtree(ds.get_root(CONVERT_KIND))
    return work_dir / f"{CONVERSION_STEM}.pv"


def test_adoption_hard_links_rather_than_copies(ds: Dataset, trex: FakeTrex) -> None:
    """28 GB appears in the cache at zero bytes, or it does not appear."""
    local_pv = _legacy_conversion(ds, trex)
    before = len(trex.converted)

    _ = dr.run_trex(ds, TrexParams(detect_type="background_subtraction"))
    assert len(trex.converted) == before, "an adopted conversion is not redone"

    slot_pv = slot_of(ds) / f"{CONVERSION_STEM}.pv"
    assert slot_pv.exists()
    assert slot_pv.stat().st_ino == local_pv.stat().st_ino
    assert local_pv.stat().st_nlink == 2

    # And the run's own convert marker now names the slot. This is not
    # bookkeeping: the sweeper derives "still in use" from these markers, so an
    # adopted slot nothing repointed at is unpinned and reclaimable the moment
    # it ages, while the run that adopted it goes on reading it.
    work_dir = local_pv.parent
    marker = read_phase_marker(work_dir, "convert")
    assert marker is not None
    assert ds.resolve_path(marker.recorded_output) == slot_pv


def test_adoption_is_idempotent(ds: Dataset, trex: FakeTrex) -> None:
    """Running again must not republish over a live slot."""
    local_pv = _legacy_conversion(ds, trex)
    _ = dr.run_trex(ds, TrexParams(detect_type="background_subtraction"))
    _ = dr.run_trex(
        ds, TrexParams(detect_type="background_subtraction", track_max_speed=120)
    )

    assert len(slots(ds)) == 1
    assert local_pv.stat().st_nlink == 2


def test_a_failed_link_keeps_the_run_correct(
    ds: Dataset, trex: FakeTrex, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No copy fallback: the run simply uses the conversion where it is."""
    local_pv = _legacy_conversion(ds, trex)

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise OSError(18, "Cross-device link")

    monkeypatch.setattr(os, "link", refuse)
    before = len(trex.converted)
    run_id = dr.run_trex(ds, TrexParams(detect_type="background_subtraction"))

    assert len(trex.converted) == before, "the local conversion is still used"
    assert local_pv.stat().st_nlink == 1
    marker = read_phase_marker(ds.get_root("trex") / run_id / "vid1", "convert")
    assert marker is not None
    assert ds.resolve_path(marker.recorded_output) == local_pv


def test_a_marker_without_provenance_is_reused_but_not_adopted(
    ds: Dataset, trex: FakeTrex
) -> None:
    """ "Unknown is not mismatched" is right for reuse and wrong for a cache key.

    A directory adopted from before markers existed records no ``params_hash``
    and no ``source_uid``. Promoting it into a durable shared address would key
    28 GB on a guess.
    """
    local_pv = _legacy_conversion(ds, trex)
    work_dir = local_pv.parent
    marker = read_phase_marker(work_dir, "convert")
    assert marker is not None
    write_phase_marker(
        work_dir,
        marker.model_copy(
            update={"params_hash": "", "source_uid": "", "backfilled": True}
        ),
    )
    before = len(trex.converted)

    _ = dr.run_trex(ds, TrexParams(detect_type="background_subtraction"))
    assert len(trex.converted) == before, "it is still reused in place"
    assert slots(ds) == [], "and never promoted into the cache"


# --- overwrite --------------------------------------------------------------


def test_overwrite_reuses_the_conversion(ds: Dataset, trex: FakeTrex) -> None:
    """``overwrite`` means re-track, not re-convert 28 GB."""
    _ = dr.run_trex(ds, TrexParams(detect_type="background_subtraction"))
    _ = dr.run_trex(
        ds, TrexParams(detect_type="background_subtraction"), overwrite=True
    )

    assert len(trex.converted) == 1
    assert len(trex.tracked) == 2


def test_overwrite_never_touches_a_slot(ds: Dataset, trex: FakeTrex) -> None:
    _ = dr.run_trex(ds, TrexParams(detect_type="background_subtraction"))
    slot = slot_of(ds)
    stamp = (slot / f"{CONVERSION_STEM}.pv").stat().st_mtime_ns

    _ = dr.run_trex(
        ds, TrexParams(detect_type="background_subtraction"), overwrite=True
    )
    assert (slot / f"{CONVERSION_STEM}.pv").stat().st_mtime_ns == stamp


# --- the argv the conversion must never carry -------------------------------


def test_the_convert_argv_never_carries_auto_train(ds: Dataset, trex: FakeTrex) -> None:
    """``-task convert`` with ``auto_train`` loads a results file unconditionally.

    That path sets TRex's load flag whether or not the conversion wrote anything,
    and a results load with no explicit path reaches into the input folder -- the
    shared slot. ``auto_train`` is a tracking setting and only the tracking argv
    may carry it.
    """
    _ = dr.run_trex(
        ds, TrexParams(detect_type="background_subtraction", auto_train=True)
    )
    for kwargs in trex.convert_kwargs:
        assert "auto_train" not in kwargs
        extra = kwargs.get("extra_settings") or {}
        assert isinstance(extra, dict)
        assert "auto_train" not in extra
        assert "load" not in extra
    tracked = trex.track_kwargs[0]["params"]
    assert isinstance(tracked, TrexParams)
    assert tracked.auto_train is True


# --- what the conversion root is, and is not --------------------------------


def test_the_conversion_root_is_not_an_op() -> None:
    """A storage root, never a command.

    Registering it would put it in ``mosaic track``'s verb list and make the
    graph declare it as writing ``tracks/``, which it does not.
    """
    assert CONVERT_KIND not in OPS
    assert TRACKING_ROOTS[CONVERT_KIND].retention == "conversion"


def test_the_conversion_root_declares_a_phase() -> None:
    """An empty ``phase_outputs`` reads as never-complete, which is deletable."""
    assert TRACKING_ROOTS[CONVERT_KIND].phase_outputs
    assert TRACKING_ROOTS[CONVERT_KIND].phases == ("convert",)


def test_the_index_row_names_the_slot_directory(ds: Dataset, trex: FakeTrex) -> None:
    """The sweeper keys on the basename of ``abs_path``.

    Pointing it at the ``.pv`` would make every slot read as ``unrowed`` -- which
    is refused, so the cache would grow without bound while reporting cleanly.
    """
    _ = dr.run_trex(ds, TrexParams(detect_type="background_subtraction"))
    index = pd.read_csv(ds.get_root(CONVERT_KIND) / "index.csv")
    assert len(index) == 1
    row = index.iloc[0]
    assert Path(str(row["abs_path"])).name == "uid-vid1"
    assert str(row["group"]) in ("", "nan")
    assert str(row["sequence"]) == "uid-vid1"


def test_the_index_row_records_the_listing_digest_of_the_slot(
    ds: Dataset, trex: FakeTrex
) -> None:
    _ = dr.run_trex(ds, TrexParams(detect_type="background_subtraction"))
    index = pd.read_csv(ds.get_root(CONVERT_KIND) / "index.csv", dtype=str)
    (row,) = [row for _, row in index.iterrows()]
    slot = ds.resolve_path(str(row["abs_path"]))

    assert row["output_digest"] == output_digest(slot)
    assert row["output_digest"]


def test_the_slot_name_is_a_pure_function_of_the_convert_settings() -> None:
    """``conversion_run_id`` addresses; it does not sample anything else.

    The same convert-phase settings must always name the same slot, and a
    changed one must always name a different slot. Anything else here -- a
    timestamp, a path, a counter -- would either scatter one conversion across
    many addresses or collapse two recipes onto one.
    """
    settings = {"detect_type": "yolo", "detect_conf_threshold": 0.5}
    assert conversion_run_id(settings) == conversion_run_id(dict(settings))
    assert conversion_run_id(settings) != conversion_run_id(
        {**settings, "detect_conf_threshold": 0.9}
    )
    parsed = parse_op_run_id(conversion_run_id(settings))
    assert parsed is not None
    assert parsed.digest == hash_params(settings)


# --- contention -------------------------------------------------------------


def _unpublish(slot: Path) -> None:
    """Leave the slot directory in place but make it read as never published.

    The state a conversion killed partway leaves behind: a directory, possibly
    some debris, and no completion marker.
    """
    (slot / ".mosaic-convert.json").unlink(missing_ok=True)
    for name in (f"{CONVERSION_STEM}.pv", f"{CONVERSION_STEM}.settings"):
        (slot / name).unlink(missing_ok=True)


def test_a_held_slot_is_waited_for_and_the_entry_claim_survives(
    ds: Dataset, trex: FakeTrex, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Waiting on a peer's conversion must not cost this run its own directory.

    Two things are pinned here. The conversion is **not** repeated -- that is the
    point of a shared slot. And this entry's own claim keeps being re-stamped
    while the wait goes on: a claim carries its expiry, so a run that waited out
    a multi-hour conversion in silence would be read as abandoned -- stolen by
    the next execution, and reclaimed by a concurrent sweep as ``expired_claim``,
    which is deletable.
    """
    from mosaic.core.pipeline.markers import (
        new_inflight,
        read_inflight,
        write_inflight,
    )

    # Run once to build the real slot, then put it back into the state a peer
    # mid-conversion would leave: present, claimed, nothing published.
    _ = dr.run_trex(ds, TrexParams(detect_type="background_subtraction"))
    slot = slot_of(ds)
    published_marker = read_phase_marker(slot, "convert")
    assert published_marker is not None
    _unpublish(slot)
    write_inflight(
        slot,
        new_inflight(
            execution_id="peer-exec",
            host="peer",
            pid=1,
            phase="convert",
            idle_seconds=3600,
        ),
    )
    shutil.rmtree(ds.get_root("trex"))
    trex.converted.clear()

    seen_expiry: list[str] = []

    def fake_sleep(_seconds: float) -> None:
        work_dir = next(ds.get_root("trex").glob("*/vid1"))
        entry_claim = read_inflight(work_dir)
        assert entry_claim is not None, "the entry's own claim vanished while waiting"
        seen_expiry.append(entry_claim.expires_at)
        if len(seen_expiry) < 2:
            return
        # The peer finishes: publish the slot and drop its claim.
        _ = (slot / f"{CONVERSION_STEM}.pv").write_bytes(b"pv")
        _ = (slot / f"{CONVERSION_STEM}.settings").write_text("detect_type = yolo\n")
        write_phase_marker(slot, published_marker)
        (slot / ".mosaic-inflight.json").unlink(missing_ok=True)

    monkeypatch.setattr(dr.time, "sleep", fake_sleep)
    _ = dr.run_trex(ds, TrexParams(detect_type="background_subtraction"))

    assert len(seen_expiry) >= 2, "the wait loop was never exercised"
    assert trex.converted == [], "a held slot must be waited for, not duplicated"
    assert seen_expiry[0] != seen_expiry[-1], (
        "the entry's claim was never re-stamped while waiting, so a long wait "
        "would let a concurrent sweep delete this run's working directory"
    )


def test_a_crashed_conversion_leaves_no_staging_tree(
    ds: Dataset, trex: FakeTrex
) -> None:
    """A slot holding a partial `.pv` and no marker is refused, never reclaimed.

    So the staging tree has to go on the failure path too, or one crashed
    conversion makes its slot permanently unreclaimable and permanently unusable.
    """

    def explode(_out: Path) -> None:
        raise RuntimeError("detector died")

    trex.on_convert = explode
    with pytest.raises(RuntimeError):
        _ = dr.run_trex(ds, TrexParams(detect_type="background_subtraction"))

    leftovers = list(ds.get_root(CONVERT_KIND).rglob(".incoming-*"))
    assert leftovers == [], f"staging survived a crash: {leftovers}"
    assert slots(ds) == [], "and the empty slot went with it"


def test_a_stale_staging_tree_is_cleared_by_the_next_conversion(
    ds: Dataset, trex: FakeTrex
) -> None:
    """Every ``.incoming-*``, not only this execution's.

    One left by a run that died on another host, or before this cleanup existed,
    would otherwise sit in the slot forever -- and a slot carrying debris and no
    marker is refused by the sweeper rather than reclaimed.
    """
    _ = dr.run_trex(ds, TrexParams(detect_type="background_subtraction"))
    slot = slot_of(ds)
    _unpublish(slot)
    stale = slot / ".incoming-someone-else"
    stale.mkdir(parents=True)
    _ = (stale / f"{CONVERSION_STEM}.pv").write_bytes(b"partial")
    shutil.rmtree(ds.get_root("trex"))
    trex.converted.clear()

    _ = dr.run_trex(ds, TrexParams(detect_type="background_subtraction"))

    assert not stale.exists()
    assert len(trex.converted) == 1, "an unpublished slot must be reconverted"
    assert (slot_of(ds) / f"{CONVERSION_STEM}.pv").exists()


def test_visual_identification_probabilities_are_not_read_as_tracks(
    ds: Dataset, trex: FakeTrex, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``auto_train`` writes a ``_vi_probs.npz`` beside the per-id exports.

    It holds a ``probs`` matrix and nothing else -- no positions, no
    ``cm_per_pixel`` -- so a bridge that globs ``data/*.npz`` hands it to the
    converter, which refuses it for a calibration it was never going to carry.
    The entry then fails *after* TRex tracked it successfully, and a run using
    visual identification publishes nothing at all.

    The membership test is the individual-id suffix, not the directory.
    """
    from mosaic.core.pipeline.tracks_index import read_tracks_index

    # Wrap what the fixture installed. Rebinding ``trex.track`` would not work:
    # the fixture patched the module with the already-bound method.
    tracked = dr.run_trex_track

    def track_with_vi_probs(pv_path: Path, output_dir: Path, **kwargs: object):
        result = tracked(pv_path, output_dir, **kwargs)
        np.savez(
            Path(output_dir) / "data" / f"{Path(pv_path).stem}_vi_probs.npz",
            probs=np.zeros((6, 2), dtype=float),
        )
        return result

    monkeypatch.setattr(dr, "run_trex_track", track_with_vi_probs)

    variant = dr.run_trex(
        ds, TrexParams(detect_type="background_subtraction", auto_train=True)
    )

    published = read_tracks_index(ds)
    assert len(published) == 1, "the entry published, so visual identity is usable"
    assert published.iloc[0]["run_id"] == variant
    assert int(published.iloc[0]["n_rows"]) == trex.npz_frames, (
        "the per-id export is what became the table"
    )

    trex_index = pd.read_csv(ds.get_root("trex") / "index.csv")
    assert int(trex_index.iloc[0]["n_ids"]) == 1, (
        "n_ids counts individuals, and the probability matrix is not one"
    )


@pytest.mark.parametrize(
    ("stem", "expected"),
    [
        ("conversion_id0", True),
        ("vid1_fish12", True),
        # TRex names exports `<output_prefix>_id<N>`; an empty prefix leaves the
        # tail as the whole name, which is still one individual's export.
        ("fish0", True),
        ("bee3", True),
        ("conversion_vi_probs", False),  # what auto_train writes
        ("conversion", False),
    ],
)
def test_which_trex_exports_are_one_individual(stem: str, expected: bool) -> None:
    """The membership test is the id suffix, not the directory it sits in."""
    from mosaic.core.track_library.trex import is_per_individual_export

    assert is_per_individual_export(f"{stem}.npz") is expected


def test_naming_the_keypoints_re_tracks_but_reuses_the_conversion(
    ds: Dataset, trex: FakeTrex
) -> None:
    """``detect_keypoint_count`` is a track key, and the distinction is the point.

    It changes which columns are *exported*, never what was detected -- so it
    has to move the tracking identity (the table really is different) while
    leaving the ``.pv`` alone. Getting that backwards would make asking for
    keypoints re-run detection over the whole video, which is the expensive
    phase and the one the shared conversion cache exists to avoid.
    """
    first = dr.run_trex(ds, TrexParams(detect_type="background_subtraction"))
    converted_once = list(trex.converted)
    assert len(converted_once) == 1

    second = dr.run_trex(
        ds, TrexParams(detect_type="background_subtraction", detect_keypoint_count=7)
    )

    assert second != first, "the exported columns changed, so the run must"
    assert trex.converted == converted_once, (
        "the detection pass was repeated for a change that only renames columns"
    )
    assert len(trex.tracked) == 2, "and the tracking pass was not"


def test_the_keypoint_count_reaches_the_tracking_call(
    ds: Dataset, trex: FakeTrex
) -> None:
    """It is the tracking phase that names the columns, not the conversion."""
    _ = dr.run_trex(
        ds, TrexParams(detect_type="background_subtraction", detect_keypoint_count=7)
    )

    tracked = trex.track_kwargs[0]["params"]
    assert isinstance(tracked, TrexParams)
    assert tracked.detect_keypoint_count == 7
    assert "detect_keypoint_count" not in phase_fields(TrexParams, "convert"), (
        "the conversion must not name the exported columns"
    )


# --- a slot claim another process took ---------------------------------------
#
# A conversion suspended past its claim's expiry resumes after another process of
# its own execution id took the slot. The slot's files and row are the taker's.


def _bank_the_slot(ds: Dataset, trex: FakeTrex, tmp_path: Path) -> Path:
    """Convert once, keep what the slot published, and leave the dataset unconverted."""
    _ = dr.run_trex(ds, TrexParams(detect_type="background_subtraction"))
    bank = tmp_path / "bank"
    shutil.copytree(slot_of(ds), bank)
    shutil.rmtree(ds.get_root(CONVERT_KIND))
    shutil.rmtree(ds.get_root("trex"))
    trex.converted.clear()
    trex.tracked.clear()
    return bank


def _in_place_of_the_wait(
    monkeypatch: pytest.MonkeyPatch, act: Callable[[float], None]
) -> None:
    """Run *act* in place of the sleep of the run's wait for a slot.

    Only the run's module sees it. Replacing ``time.sleep`` itself would reach
    every thread, the test's own polling included.
    """
    monkeypatch.setattr(dr, "time", SimpleNamespace(sleep=act))


def _publish_as_the_taker(slot: Path, bank: Path) -> None:
    """Publish the banked files into *slot* and release its claim, as its taker would."""
    for banked in bank.iterdir():
        _ = shutil.copy2(banked, slot / banked.name)
    (slot / ".mosaic-inflight.json").unlink(missing_ok=True)


def _slot_rows(ds: Dataset) -> int:
    index = ds.get_root(CONVERT_KIND) / "index.csv"
    return len(pd.read_csv(index)) if index.is_file() else 0


@pytest.mark.parametrize("point", ["converted", "published", "marked"])
def test_a_slot_taken_during_its_conversion_is_left_to_its_taker(
    point: str,
    ds: Dataset,
    trex: FakeTrex,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bank = _bank_the_slot(ds, trex, tmp_path)
    takers: list[InflightMarker] = []

    def take(*_args: object, **_kwargs: object) -> None:
        if not takers:
            slot = slot_of(ds)
            takers.append(taken_by_a_live_process(slot, holder_on_disk(slot)))

    def take_for_the_slot(work_dir: Path, marker: PhaseMarker) -> None:
        if work_dir.name == "uid-vid1":
            take()

    if point == "converted":
        trex.on_convert = take
    elif point == "published":
        monkeypatch.setattr(
            dr, "publish_conversion", observed(dr.publish_conversion, take)
        )
    else:
        monkeypatch.setattr(
            dr, "write_phase_marker", observed(dr.write_phase_marker, take_for_the_slot)
        )
    seen: list[tuple[bool, bool, bool]] = []

    def taker_finishes(_seconds: float) -> None:
        slot = slot_of(ds)
        seen.append(
            (
                (slot / f"{CONVERSION_STEM}.pv").exists(),
                read_phase_marker(slot, "convert") is not None,
                bool(list(slot.glob(".incoming-*"))),
            )
        )
        _publish_as_the_taker(slot, bank)

    _in_place_of_the_wait(monkeypatch, taker_finishes)

    _ = dr.run_trex(ds, TrexParams(detect_type="background_subtraction"))

    assert len(takers) == 1
    assert len(trex.converted) == 1, "the taker's slot is waited for, not rebuilt"
    assert len(trex.tracked) == 1, "and the entry carries on from it"
    assert _slot_rows(ds) == 0, "the row is the taker's"
    expected = {
        "converted": [(False, False, True)],
        "published": [(True, False, True)],
        "marked": [],
    }
    assert [step[:2] for step in seen] == [step[:2] for step in expected[point]]
    if point == "converted":
        assert seen[0][2], "the staging tree is the taker's"
    if point == "marked":
        assert holder_on_disk(slot_of(ds)) == takers[0]


def test_the_timer_stops_the_conversion_of_a_slot_that_was_taken(
    ds: Dataset,
    trex: FakeTrex,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fast_claim_timer: None,
) -> None:
    bank = _bank_the_slot(ds, trex, tmp_path)
    stopped: list[bool] = []

    def take_and_wait(out: Path) -> None:
        slot = out.parent
        _ = taken_by_a_live_process(slot, holder_on_disk(slot))
        check = trex.convert_kwargs[-1]["cancel_check"]
        assert callable(check)
        wait_for(lambda: bool(check()), 5.0)
        stopped.append(True)

    trex.on_convert = take_and_wait

    def taker_finishes(seconds: float) -> None:
        _publish_as_the_taker(slot_of(ds), bank)

    _in_place_of_the_wait(monkeypatch, taker_finishes)

    _ = dr.run_trex(ds, TrexParams(detect_type="background_subtraction"))

    assert stopped == [True], "the timer stopped the tool as a cancel does"
    assert len(trex.converted) == 1


def test_the_timer_keeps_the_claim_of_a_silent_conversion_fresh(
    ds: Dataset, trex: FakeTrex, fast_claim_timer: None
) -> None:
    renewed: list[bool] = []
    trex.on_convert = lambda out: renewed.append(renewed_while_silent(out.parent))

    _ = dr.run_trex(ds, TrexParams(detect_type="background_subtraction"))

    assert renewed == [True]
    assert len(slots(ds)) == 1


@pytest.mark.parametrize("point", ["linked", "published", "marked"])
def test_a_slot_taken_while_a_conversion_is_adopted_is_left_to_its_taker(
    point: str, ds: Dataset, trex: FakeTrex, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_pv = _legacy_conversion(ds, trex)
    takers: list[InflightMarker] = []

    def take(*_args: object, **_kwargs: object) -> None:
        slot = next(ds.get_root(CONVERT_KIND).rglob("uid-vid1"))
        takers.append(taken_by_a_live_process(slot, holder_on_disk(slot)))

    def take_for_the_slot(work_dir: Path, marker: PhaseMarker) -> None:
        if work_dir.name == "uid-vid1":
            take()

    if point == "linked":
        monkeypatch.setattr(dr, "adopt_by_link", observed(dr.adopt_by_link, take))
    elif point == "published":
        monkeypatch.setattr(
            dr, "publish_conversion", observed(dr.publish_conversion, take)
        )
    else:
        monkeypatch.setattr(
            dr, "write_phase_marker", observed(dr.write_phase_marker, take_for_the_slot)
        )
    before = len(trex.converted)

    _ = dr.run_trex(ds, TrexParams(detect_type="background_subtraction"))

    slot = next(ds.get_root(CONVERT_KIND).rglob("uid-vid1"))
    assert len(trex.converted) == before, "the run uses the conversion it has"
    assert (slot / f"{CONVERSION_STEM}.pv").exists() == (point != "linked")
    assert (read_phase_marker(slot, "convert") is not None) == (point == "marked")
    assert holder_on_disk(slot) == takers[0]
    assert local_pv.stat().st_nlink == 2, "the link is the taker's"
    assert _slot_rows(ds) == 0


def _taken_right_after_it_is_claimed(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> list[Path]:
    """Let another process take the slot as soon as the run has claimed it.

    The taker has a staging tree under the slot, and the returned list holds it.
    """
    staged: list[Path] = []
    real = dr.claim_slot

    def claimed(
        dataset: Dataset, context: JobContext, at: Path, *, idle_seconds: float
    ) -> InflightMarker | None:
        marker = real(dataset, context, at, idle_seconds=idle_seconds)
        if marker is not None and not staged:
            slot = slot_of(ds)
            _ = taken_by_a_live_process(slot, holder_on_disk(slot))
            tree = slot / ".incoming-taker"
            tree.mkdir()
            _ = (tree / f"{CONVERSION_STEM}.pv").write_bytes(b"the taker's partial")
            staged.append(tree)
        return marker

    monkeypatch.setattr(dr, "claim_slot", claimed)
    return staged


def test_a_slot_taken_as_it_is_claimed_keeps_the_staging_tree_of_its_taker(
    ds: Dataset, trex: FakeTrex, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bank = _bank_the_slot(ds, trex, tmp_path)
    staged = _taken_right_after_it_is_claimed(ds, monkeypatch)
    kept: list[bool] = []

    def taker_finishes(_seconds: float) -> None:
        kept.append(staged[0].is_dir())
        _publish_as_the_taker(slot_of(ds), bank)

    _in_place_of_the_wait(monkeypatch, taker_finishes)

    _ = dr.run_trex(ds, TrexParams(detect_type="background_subtraction"))

    assert kept == [True]
    assert trex.converted == [], "the taker's slot is waited for, not rebuilt"
    assert len(trex.tracked) == 1


def test_a_slot_taken_as_it_is_claimed_for_adoption_keeps_its_takers_staging_tree(
    ds: Dataset, trex: FakeTrex, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_pv = _legacy_conversion(ds, trex)
    staged = _taken_right_after_it_is_claimed(ds, monkeypatch)

    _ = dr.run_trex(ds, TrexParams(detect_type="background_subtraction"))

    assert staged[0].is_dir()
    assert local_pv.stat().st_nlink == 1, "nothing is linked into the taker's slot"
    assert _slot_rows(ds) == 0
