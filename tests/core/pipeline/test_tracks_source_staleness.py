"""A changed source under an unchanged recipe must not serve a stale feature output.

The per-entry cache check compared compositions only for roots a feature *declares*
in ``consumed_roots``, and two of forty-four declarations are non-empty -- both
``media_raw``. No feature declares tracks, because tracks is a derived root and
``SourceRoot`` is closed over the three raw ones. So both sides of the comparison were
empty, the disposition was ``undetectable``, and the entry was served.

Meanwhile the tracks row *did* record the source composition its table was converted
from, and a re-conversion correctly updates it. Nothing carried that to the feature.

What this closes, precisely:

* **source bytes or sequence membership changed** -> the tracks row's composition
  moves -> the feature recomputes. That is the defect.
* **params changed** -> a new variant id, a different ``tracks/<variant>/``
  directory, and the downstream ``_tracks`` hash term already moves. Never was the
  defect.
* **a re-run over unchanged sources** -> composition unchanged -> still a cache hit
  while the table's values are unchanged. A table written again with other values,
  by a republish, an overwritten tracker run or an inference run, moves the row's
  ``table_digest``, which the cell folds in, so a nondeterministic tracker whose
  re-run writes other values recomputes what reads it
  (``test_tracks_table_digest.py``).

A row written before the column reads empty and is served with a warning rather than
recomputed, so no existing dataset is forced to redo work.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar

import pandas as pd
import pytest
from scipy.io import savemat

from mosaic.core.annotations.tag_table import TagTable
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import fit_scope as fit_scope_module
from mosaic.core.pipeline.fit_scope import (
    FitEntryInputs,
    FitScope,
    read_fit_state_digest,
    write_fit_scope,
)
from mosaic.core.pipeline.index import (
    FEATURE_INDEX_COLUMNS,
    DriftReads,
    EntryCells,
    adopt_feature_columns,
    current_entry_cells,
    drifted_entries,
    feature_index_path,
    feature_run_root,
    recorded_consumption,
    recorded_tracks_reads,
)
from mosaic.core.pipeline.manifest import build_manifest
from mosaic.core.pipeline.cache_disposition import cached_entry_disposition
from mosaic.core.pipeline import parquet_reader, tag_reads
from mosaic.core.pipeline.label_series import TAGS_SERIES, LabelRevisionRef
from mosaic.core.pipeline.label_series_index import series_index_path
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.run import run_feature
from mosaic.core.helpers import text_cell
from mosaic.core.pipeline.index_csv import index_records
from mosaic.core.pipeline import tracks_index as tracks_index_module
from mosaic.core.pipeline.inventory import FeatureRunRef, TracksVariantRef, inventory
from mosaic.core.pipeline.inventory.model import AnyRecord
from mosaic.core.pipeline.inventory.params import RunParams, read_run_params
from mosaic.core.pipeline.sequence_index import read_sequence_index
from mosaic.core.pipeline.tracks_index import (
    drifted_media_entries,
    read_tracks_index,
    tracks_compositions,
    tracks_index_path,
    tracks_rows,
    write_tracks_row,
)
from mosaic.core.pipeline.writers import write_parquet_atomic
from mosaic.core.recording import OrderFacts
from mosaic.core.pipeline.types import Feature, Inputs, Result, TrackInput
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.scope import Scope
from mosaic.core.typed_attribute import TypedAttributeType
from tests.helpers import (
    CropLike,
    copy_of,
    reprobe_media,
    set_tracks_cell,
    timed_dataset,
    tracks_row,
    TIMED_FRAMES,
    TIMED_RATE,
    PlainFeature,
    TagReader,
    add_feature_run,
    assert_tree_unchanged,
    index_a_revision_of_another_origin,
    index_a_second_origin,
    record_path_calls,
    tag_table,
    tree_snapshot,
    write_tags,
    TRACKTOR_STEM,
    add_tracks_variant,
    convert_tracks_from_raw,
    make_dataset,
    tracktor_dataset,
    write_idtracker_recording,
    write_idtrackerai_csv,
    write_sleap_import,
    write_media_index,
    write_tracktor_recording,
    write_trex_npz,
)

VARIANT = "convert-trex_npz.0.1-aaaaaaaaaa"
"""One labelled tracks variant, so ``scope.tracks_variants`` is non-empty.

Pinned on every ``run_feature`` call below. Without the pin the scope also takes
``seq_b``, whose only row is the unlabelled one ``scenario_dataset`` writes, and
an assertion about one entry's provenance would be answered by another's.
"""

BLIND_TRACKS = "tracks tables record no source composition"
"""What the tracks channel says when neither side recorded a composition."""

SAID_ANYTHING = "composition"
"""The word every provenance report contains, whatever it goes on to claim.

The negative assertions test for *this* rather than for the sentence they expect
to be absent. A silence test worded against the message it is meant to suppress
passes the moment that message is reworded, which is how a regression test for a
warning quietly stops testing anything.
"""


def _add_blind_variant(
    ds: Dataset,
    run_id: str,
    *sequences: str,
    consumed_source_roots: tuple[str, ...] = ("tracks_raw",),
) -> None:
    """Add the tables of *run_id* as a release before the table digest recorded them.

    A row of that release holds no digest, so its cell is the bare source
    composition, and the cell is blank where no source composition was recorded.
    """
    add_tracks_variant(
        ds, run_id, *sequences, consumed_source_roots=consumed_source_roots
    )
    for sequence in sequences:
        set_tracks_cell(ds, "table_digest", "", entry=("", sequence))


def _cache_serving_stderr(
    ds: Dataset, feature: Feature, capsys: pytest.CaptureFixture[str]
) -> str:
    """What *feature* says on the run that serves its outputs from cache.

    The first run computes and is drained: it reports what it wrote, and only the
    second run reaches the pre-pass whose provenance accounting is under test.
    """
    _ = run_feature(ds, feature, tracks_run_id=VARIANT)
    _ = capsys.readouterr()
    _ = run_feature(ds, feature, tracks_run_id=VARIANT)
    return capsys.readouterr().err


def test_the_tracks_rows_composition_is_readable_per_entry(
    scenario_dataset: Dataset,
) -> None:
    """The comparison's right-hand side comes from the tracks index, not a digest."""
    ds = scenario_dataset
    add_tracks_variant(ds, "conv.0.1-aaaaaaaaaa", "seq_a")

    # Through the typed reader, not read_csv: an empty cell comes back as NaN from
    # a raw read and ``str(NaN)`` is the word "nan", which is the trap
    # ``text_cell`` exists to close.
    index = read_tracks_index(ds)
    (row,) = [r for _, r in index.iterrows() if r["run_id"] == "conv.0.1-aaaaaaaaaa"]
    recorded = text_cell(row.get("consumed_composition", ""))
    digest = text_cell(row.get("table_digest", ""))

    per_entry = tracks_compositions(ds, ("conv.0.1-aaaaaaaaaa",))

    # What the row recorded is what a consumer sees, and the digest of the table
    # beside it. A dataset with no source projection records no composition, and
    # the cell is then the digest alone.
    assert digest
    assert per_entry[("", "seq_a")] == (
        f"{recorded};table={digest}" if recorded else f"table={digest}"
    )


def test_a_moved_tracks_composition_is_a_recompute() -> None:
    """The disposition rule, applied to the tracks cell.

    Two known and different values is the only combination that means "the source
    moved under this output"; the rest are the same three-valued answer the roots
    comparison already gives.
    """
    assert cached_entry_disposition("aaa", "bbb") == "recompute"
    assert cached_entry_disposition("aaa", "aaa") == "serve"
    # One side known is still a refusal: an absent record is not evidence of safety.
    assert cached_entry_disposition("", "bbb") == "recompute"
    assert cached_entry_disposition("aaa", "") == "recompute"


def test_a_row_predating_the_column_is_not_forced_to_recompute(
    scenario_dataset: Dataset,
) -> None:
    """Both sides empty stays ``undetectable``, which is served.

    This is what makes the new column free: every row written before it exists reads
    ``""``, and a dataset is not made to redo every tracks-consuming feature.
    """
    ds = scenario_dataset
    assert cached_entry_disposition("", "") == "undetectable"
    # And nothing is recorded for a run that never wrote the column.
    assert recorded_tracks_reads(ds, "no-such-feature", "0.1-x") == {}


def test_a_computed_row_records_the_tracks_cell() -> None:
    """The column exists, so the next run has something to compare against."""
    assert "consumed_tracks_composition" in FEATURE_INDEX_COLUMNS


def test_the_model_state_column_follows_the_neighbors_column() -> None:
    columns = FEATURE_INDEX_COLUMNS
    assert columns.index("consumed_model_state") == (
        columns.index("consumed_neighbors") + 1
    )


def test_an_index_written_without_the_model_state_column_reads_a_blank_cell() -> None:
    written = pd.DataFrame({"run_id": ["r", "r"], "sequence": ["a", "b"]})

    adopted = adopt_feature_columns(written)

    assert adopted["consumed_model_state"].tolist() == ["", ""]


def test_a_rows_model_state_cell_reads_back_as_the_recorded_model_state(
    scenario_dataset: Dataset,
) -> None:
    ds = scenario_dataset
    run_id = "0.1-0123456789"
    _ = add_feature_run(ds, "demo", run_id)
    path = feature_index_path(ds, "demo")
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert set(rows["consumed_model_state"]) == {""}
    rows["consumed_model_state"] = "state-of-" + rows["sequence"]
    rows.to_csv(path, index=False)

    reads = recorded_tracks_reads(ds, "demo", run_id)

    assert {entry: read.model_state for entry, read in reads.items()} == {
        (group, sequence): f"state-of-{sequence}"
        for group, sequence in zip(rows["group"], rows["sequence"], strict=True)
    }


class TestWhichChannelIsBlind:
    """A channel a run does not read is absent, not unverifiable.

    The comparison is two channels wide -- the source roots a feature declares,
    and the tracks tables it reads -- and each can be blind alone. Counting them
    in one set reported the wrong thing in both directions. ``disposition`` is
    unconditionally ``undetectable`` for a feature declaring no source root,
    which is forty-four of forty-seven and the declaration the protocol documents
    as correct, so those runs announced an unverifiable source on every cache hit
    while naming ``tracks`` -- the one channel that was in fact recorded and
    compared. The mirror is the same line: a genuinely unrecorded tracks channel
    under a declared root that *was* recorded was served in silence.
    """

    def test_a_recorded_tracks_composition_says_nothing(
        self, scenario_dataset: Dataset, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Provenance established on both sides is not something to report.

        The defect, in the shape a user meets it: a per-frame feature over
        converted tracks, on a dataset whose raw sources are indexed and whose
        projection is written, warned about the source it could check.
        """
        ds = scenario_dataset
        write_trex_npz(ds.get_root("tracks_raw") / "seq_a.npz", n=8)
        _ = ds.index_tracks_raw(
            [ds.get_root("tracks_raw")], patterns=["*.npz"], src_format="trex_npz"
        )
        add_tracks_variant(ds, VARIANT, "seq_a")

        # The precondition the assertion rests on: both sides hold the same real
        # digest, so the tracks channel serves rather than being undetectable.
        recorded = tracks_compositions(ds, (VARIANT,)).get(("", "seq_a"), "")
        assert recorded, "the scenario did not record a tracks composition"

        assert SAID_ANYTHING not in _cache_serving_stderr(ds, PlainFeature(), capsys)

    def test_an_unrecorded_tracks_composition_is_reported(
        self, scenario_dataset: Dataset, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Blind is still blind, and the tracks channel now says so itself.

        Same run as above with the raw indexing left out, so no
        ``tracks_raw/sequences.csv`` exists and the tracks row's cell is empty.
        Silence here would be the over-correction.
        """
        ds = scenario_dataset
        _add_blind_variant(ds, VARIANT, "seq_a")
        assert tracks_compositions(ds, (VARIANT,)) == {}

        err = _cache_serving_stderr(ds, PlainFeature(), capsys)

        assert BLIND_TRACKS in err
        # The repair has to be one that reaches this cell. VARIANT is a conversion,
        # whose cell comes from ``tracks_raw``, so a scan alone leaves it empty --
        # and `mosaic reindex`, which only drops rows naming files that are gone,
        # never touches it at all.
        assert "`mosaic scan --kind tracks`" in err
        assert "`mosaic convert-tracks --overwrite`" in err
        assert "mosaic reindex" not in err

    def test_a_bridged_table_is_not_told_to_re_convert(
        self, scenario_dataset: Dataset, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A tracker's table takes its cell from the video, not from ``tracks_raw``.

        So the conversion pair cannot reach it: a scan of ``tracks_raw`` writes a
        projection that contributed nothing, and ``convert-tracks`` walks
        ``tracks_raw/index.csv``, where a ``_tracking/``-bridged entry has no row
        at all. Naming them would be two commands that change nothing, and on a
        dataset still holding the raw file the second could mint a second variant
        for an entry that already has one.
        """
        ds = scenario_dataset
        bridged = "trex.0.2-bbbbbbbbbb"
        _add_blind_variant(ds, bridged, "seq_a", consumed_source_roots=("media_raw",))
        assert tracks_compositions(ds, (bridged,)) == {}

        _ = run_feature(ds, PlainFeature(), tracks_run_id=bridged)
        _ = capsys.readouterr()
        _ = run_feature(ds, PlainFeature(), tracks_run_id=bridged)
        err = capsys.readouterr().err

        assert BLIND_TRACKS in err
        assert "trex" in err, "the message did not say which producer wrote it"
        assert "`mosaic convert-tracks --overwrite`" not in err
        assert "`mosaic scan --kind tracks`" not in err

    def test_both_channels_blind_are_reported_independently(
        self, scenario_dataset: Dataset, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Two channels, two reports -- neither one standing in for the other.

        A dataset with no projection at all is blind on both, and the two are
        separate statements about separate repairs. Collapsing them into one
        message, or reaching the second only when the first did not fire, would
        tell a reader that the channel they were not told about is fine.
        """
        ds = scenario_dataset
        _add_blind_variant(ds, VARIANT, "seq_a")

        err = _cache_serving_stderr(ds, CropLike(), capsys)

        assert "media_raw composition is unrecorded" in err
        assert BLIND_TRACKS in err

    def test_a_run_reading_no_tracks_variant_says_nothing(
        self, scenario_dataset: Dataset, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """An unlabelled dataset is not told about a projection that cannot help.

        ``tracks_compositions`` filters on the variant, so an entry whose only row
        predates variants contributes nothing whatever the projection holds --
        writing one would not change the answer, and neither would re-converting.
        Reporting it would name a repair that does not exist.
        """
        ds = scenario_dataset
        _ = run_feature(ds, PlainFeature())
        _ = capsys.readouterr()
        _ = run_feature(ds, PlainFeature())

        assert SAID_ANYTHING not in capsys.readouterr().err

    def test_a_blind_declared_root_names_its_own_repair(
        self, scenario_dataset: Dataset, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """The roots channel reports the root it declared, not ``tracks``.

        ``CropLike`` declares ``media_raw`` and this dataset has no media, so the
        roots channel is genuinely blind while the tracks channel is recorded. The
        message must name ``media_raw`` and the scan that writes its projection --
        the fallback that used to spell this ``tracks`` is what made the warning
        point at the wrong root.
        """
        ds = scenario_dataset
        write_trex_npz(ds.get_root("tracks_raw") / "seq_a.npz", n=8)
        _ = ds.index_tracks_raw(
            [ds.get_root("tracks_raw")], patterns=["*.npz"], src_format="trex_npz"
        )
        add_tracks_variant(ds, VARIANT, "seq_a")

        err = _cache_serving_stderr(ds, CropLike(), capsys)

        assert "media_raw composition is unrecorded" in err
        # The whole command, not a prefix of it: `--kind media_raw` also contains
        # "--kind media", and it is a command the CLI rejects outright. The suffix
        # strip that turns the root into the kind has no other test.
        assert "`mosaic scan --kind media`" in err
        # The tracks channel is recorded here, so it must not be reported beside it.
        assert BLIND_TRACKS not in err

    def test_a_recorded_declared_root_says_nothing(
        self, scenario_dataset: Dataset, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """The roots half of the same rule: recorded on both sides is not news.

        The mirror of the tracks case, and the one that keeps the fix from being
        "declaring a root means you get warned". ``CropLike`` declares ``media_raw``
        and here both channels are projected, so the run says nothing at all.
        """
        ds = scenario_dataset
        write_media_index(ds, ["seq_a"], uids={"seq_a": "uid-seq-a"})
        _ = ds.rebuild_sequence_index("media_raw")
        write_trex_npz(ds.get_root("tracks_raw") / "seq_a.npz", n=8)
        _ = ds.index_tracks_raw(
            [ds.get_root("tracks_raw")], patterns=["*.npz"], src_format="trex_npz"
        )
        add_tracks_variant(ds, VARIANT, "seq_a")

        # Both preconditions, so a silence caused by the channels being absent
        # rather than satisfied cannot pass for the answer under test.
        projected = index_records(read_sequence_index(ds, "media_raw"))
        assert projected and projected[0]["composition"]
        assert tracks_compositions(ds, (VARIANT,)).get(("", "seq_a"), "")

        assert SAID_ANYTHING not in _cache_serving_stderr(ds, CropLike(), capsys)


class TestTheFirstFrameATableWasNumberedFrom:
    """A table published again at a moved first frame reads as another composition.

    A tracker's table of a later sequence in a continuous group is numbered from
    the sequence's first frame. When a member before it changes length, the
    table is published again at the new first frame from the same media. Its
    source composition alone is unchanged.
    """

    @staticmethod
    def _composition(ds: Dataset, first_frame: int | None) -> str:
        write_trex_npz(ds.get_root("tracks_raw") / "seq_a.npz", n=8)
        _ = ds.index_tracks_raw(
            [ds.get_root("tracks_raw")], patterns=["*.npz"], src_format="trex_npz"
        )
        out = ds.get_root("tracks") / VARIANT / "seq_a.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        _ = write_parquet_atomic(pd.DataFrame({"frame": [0, 1], "id": [0, 0]}), out)
        write_tracks_row(
            ds,
            run_id=VARIANT,
            group="",
            sequence="seq_a",
            out_path=out,
            producer="convert-trex_npz",
            std_format="mosaic_v1",
            n_rows=2,
            consumed_source_roots=("tracks_raw",),
            first_frame=first_frame,
            carries_tracklets=None,
            camera="",
        )
        return tracks_compositions(ds, (VARIANT,))[("", "seq_a")]

    @pytest.mark.parametrize("first_frame", [None, 0], ids=["blank", "zero"])
    def test_a_table_at_frame_0_keeps_the_source_composition(
        self, scenario_dataset: Dataset, first_frame: int | None
    ) -> None:
        composition = self._composition(scenario_dataset, first_frame)

        rows = read_tracks_index(scenario_dataset)
        (row,) = [r for _, r in rows.iterrows() if r["run_id"] == VARIANT]
        recorded = row["consumed_composition"]
        assert recorded
        assert composition == f"{recorded};table={row['table_digest']}"

    def test_another_first_frame_is_another_composition(
        self, scenario_dataset: Dataset
    ) -> None:
        at_30 = self._composition(scenario_dataset, 30)
        at_40 = self._composition(scenario_dataset, 40)

        assert at_30 != at_40
        assert cached_entry_disposition(at_30, at_40) == "recompute"


class _Upstream(PlainFeature):
    """A per-entry feature over tracks whose output another feature reads."""

    name = "prov-upstream"
    accepts_overlap = False
    emits: EmitsLevel = "as-input"


class _Reader(_Upstream):
    """A per-entry feature that reads the inputs it is given, a feature's among them."""

    name = "prov-reader"


def _convert(ds: Dataset, *sequences: str, n: int = 8) -> None:
    """Convert *sequences* from raw files of *n* frames, recording their composition."""
    convert_tracks_from_raw(ds, VARIANT, *sequences, n=n)


def _tracks_cell(ds: Dataset, sequence: str) -> str:
    return tracks_compositions(ds, (VARIANT,))[("", sequence)]


def _recorded_cell(ds: Dataset, result: Result, sequence: str) -> str:
    assert result.run_id is not None
    return recorded_tracks_reads(ds, result.feature, result.run_id)[
        ("", sequence)
    ].composition


def _recomputed(
    err: str, sequences: Sequence[str] = ("seq_a", "seq_b"), group: str = ""
) -> set[str]:
    """The sequences in *group* that a run refused to serve from its cache."""
    return {
        sequence
        for sequence in sequences
        if f"cannot serve cached output for ({group},{sequence})" in err
    }


class TestTracksProvenanceThroughFeatureInputs:
    """A run reading a feature's output compares the tracks its input rows read."""

    def test_a_reader_recomputes_after_its_upstream_recomputes_under_one_run_id(
        self, scenario_dataset: Dataset, capsys: pytest.CaptureFixture[str]
    ) -> None:
        ds = scenario_dataset
        _convert(ds, "seq_a", "seq_b")
        upstream = run_feature(ds, _Upstream(), tracks_run_id=VARIANT)
        reader = _Reader(
            Inputs((Result(feature=upstream.feature, run_id=upstream.run_id),))
        )
        _ = run_feature(ds, reader)
        before = _tracks_cell(ds, "seq_a")

        _convert(ds, "seq_a", n=9)
        assert _tracks_cell(ds, "seq_a") != before
        again = run_feature(ds, _Upstream(), tracks_run_id=VARIANT)
        assert again.run_id == upstream.run_id
        _ = capsys.readouterr()

        _ = run_feature(ds, reader)

        assert _recomputed(capsys.readouterr().err) == {"seq_a"}

    def test_a_reader_row_records_its_inputs_compositions_in_input_order(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        _convert(ds, "seq_a", "seq_b")
        upstream = run_feature(ds, _Upstream(), tracks_run_id=VARIANT)
        upstream_read = _tracks_cell(ds, "seq_a")
        # Converted again without running the upstream, so its row and the
        # tracks row record different compositions and the order shows.
        _convert(ds, "seq_a", n=9)
        tracks_now = _tracks_cell(ds, "seq_a")
        assert tracks_now != upstream_read
        result_input = Result(feature=upstream.feature, run_id=upstream.run_id)

        upstream_first = run_feature(
            ds, _Reader(Inputs((result_input, "tracks"))), tracks_run_id=VARIANT
        )
        tracks_first = run_feature(
            ds, _Reader(Inputs(("tracks", result_input))), tracks_run_id=VARIANT
        )

        assert (
            _recorded_cell(ds, upstream_first, "seq_a")
            == f"{upstream_read}+{tracks_now}"
        )
        assert (
            _recorded_cell(ds, tracks_first, "seq_a") == f"{tracks_now}+{upstream_read}"
        )

    def test_a_reader_row_written_before_the_change_recomputes_once(
        self, scenario_dataset: Dataset, capsys: pytest.CaptureFixture[str]
    ) -> None:
        ds = scenario_dataset
        _convert(ds, "seq_a", "seq_b")
        upstream = run_feature(ds, _Upstream(), tracks_run_id=VARIANT)
        reader = _Reader(
            Inputs((Result(feature=upstream.feature, run_id=upstream.run_id),))
        )
        written = run_feature(ds, reader)
        # A row written before feature inputs carried their tracks composition
        # recorded none for a reader of feature output.
        index_path = feature_index_path(ds, written.feature)
        rows = pd.read_csv(index_path, dtype=str, keep_default_na=False)
        rows["consumed_tracks_composition"] = ""
        rows.to_csv(index_path, index=False)
        _ = capsys.readouterr()

        _ = run_feature(ds, reader)
        first = capsys.readouterr().err
        _ = run_feature(ds, reader)
        second = capsys.readouterr().err

        assert _recomputed(first) == {"seq_a", "seq_b"}
        assert _recomputed(second) == set()

    def test_a_tracks_only_run_records_the_cell_as_before(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        _convert(ds, "seq_a", "seq_b")

        result = run_feature(ds, _Upstream(), tracks_run_id=VARIANT)
        _, resolved = build_manifest(ds, Inputs(("tracks",)), tracks_run_id=VARIANT)

        assert resolved.input_tracks_compositions is None
        assert _recorded_cell(ds, result, "seq_a") == _tracks_cell(ds, "seq_a")


class _RootUpstream(_Upstream):
    """A per-entry feature over tracks that declares ``media_raw``, as ``scale-to-cm`` does."""

    name = "prov-root-upstream"
    consumed_roots: tuple[str, ...] = ("media_raw",)


class _Third(_Upstream):
    """A per-entry feature at the end of a three-feature chain."""

    name = "prov-third"


def _index_media(ds: Dataset, seq_a: str, seq_b: str) -> None:
    """Index one video per sequence under the given uids, and project ``media_raw``."""
    write_media_index(ds, ["seq_a", "seq_b"], uids={"seq_a": seq_a, "seq_b": seq_b})
    _ = ds.rebuild_sequence_index("media_raw")


def _reader_of(*inputs: TrackInput | Result) -> _Reader:
    return _Reader(Inputs(inputs))


def _input_of(result: Result) -> Result:
    return Result(feature=result.feature, run_id=result.run_id)


def _recorded_input_cell(ds: Dataset, result: Result, sequence: str) -> str:
    assert result.run_id is not None
    return recorded_tracks_reads(ds, result.feature, result.run_id)[
        ("", sequence)
    ].inputs


def _recorded_roots_cell(ds: Dataset, result: Result, sequence: str) -> str:
    assert result.run_id is not None
    return recorded_consumption(ds, result.feature, result.run_id)[("", sequence)][1]


def _root_chain(ds: Dataset) -> tuple[Result, _Reader]:
    """Run a root-declaring upstream over two sequences and a reader of it."""
    _convert(ds, "seq_a", "seq_b")
    _index_media(ds, "uid-a-1", "uid-b-1")
    upstream = run_feature(ds, _RootUpstream(), tracks_run_id=VARIANT)
    reader = _reader_of(_input_of(upstream))
    _ = run_feature(ds, reader)
    return upstream, reader


class TestDeclaredRootsThroughFeatureInputs:
    """A run reading a feature's output compares the roots its upstream declared."""

    def test_a_reader_recomputes_after_its_upstreams_declared_root_moves(
        self, scenario_dataset: Dataset, capsys: pytest.CaptureFixture[str]
    ) -> None:
        ds = scenario_dataset
        upstream, reader = _root_chain(ds)

        _index_media(ds, "uid-a-2", "uid-b-1")
        _ = capsys.readouterr()
        again = run_feature(ds, _RootUpstream(), tracks_run_id=VARIANT)
        assert again.run_id == upstream.run_id
        assert _recomputed(capsys.readouterr().err) == {"seq_a"}

        result = run_feature(ds, reader)
        err = capsys.readouterr().err

        assert _recomputed(err) == {"seq_a"}
        assert "its upstream's source moved" in err
        assert not result.cache_hit

    def test_a_third_feature_recomputes_after_the_first_ones_root_moves(
        self, scenario_dataset: Dataset, capsys: pytest.CaptureFixture[str]
    ) -> None:
        ds = scenario_dataset
        _, reader = _root_chain(ds)
        middle = run_feature(ds, reader)
        third = _Third(Inputs((_input_of(middle),)))
        written = run_feature(ds, third)
        # The middle feature declares no root, so the third inherits the first's.
        first_part = _recorded_input_cell(ds, middle, "seq_a")
        assert first_part.endswith("/")
        assert _recorded_input_cell(ds, written, "seq_a") == f"/{first_part}"

        _index_media(ds, "uid-a-2", "uid-b-1")
        _ = run_feature(ds, _RootUpstream(), tracks_run_id=VARIANT)
        _ = run_feature(ds, reader)
        _ = capsys.readouterr()

        result = run_feature(ds, third)

        assert _recomputed(capsys.readouterr().err) == {"seq_a"}
        assert not result.cache_hit

    def test_an_unchanged_rerun_serves_the_reader_without_a_warning(
        self, scenario_dataset: Dataset, capsys: pytest.CaptureFixture[str]
    ) -> None:
        ds = scenario_dataset
        _, reader = _root_chain(ds)
        _ = run_feature(ds, _RootUpstream(), tracks_run_id=VARIANT)
        _ = capsys.readouterr()

        result = run_feature(ds, reader)

        assert result.cache_hit
        assert SAID_ANYTHING not in capsys.readouterr().err

    def test_a_reader_row_records_its_upstreams_root_cell_in_input_order(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        upstream, _ = _root_chain(ds)
        own = _recorded_roots_cell(ds, upstream, "seq_a")
        assert own

        upstream_first = run_feature(
            ds, _reader_of(_input_of(upstream), "tracks"), tracks_run_id=VARIANT
        )
        tracks_first = run_feature(
            ds, _reader_of("tracks", _input_of(upstream)), tracks_run_id=VARIANT
        )

        assert _recorded_input_cell(ds, upstream_first, "seq_a") == f"{own}/+"
        assert _recorded_input_cell(ds, tracks_first, "seq_a") == f"+{own}/"

    def test_a_reader_row_written_before_the_cell_recomputes_once(
        self, scenario_dataset: Dataset, capsys: pytest.CaptureFixture[str]
    ) -> None:
        ds = scenario_dataset
        _, reader = _root_chain(ds)
        written = run_feature(ds, reader)
        # An index written before the column existed has no such column at all.
        index_path = feature_index_path(ds, written.feature)
        rows = pd.read_csv(index_path, dtype=str, keep_default_na=False)
        rows = rows.drop(columns=["consumed_input_composition"])
        rows.to_csv(index_path, index=False)
        _ = capsys.readouterr()

        _ = run_feature(ds, reader)
        first = capsys.readouterr().err
        _ = run_feature(ds, reader)
        second = capsys.readouterr().err

        assert _recomputed(first) == {"seq_a", "seq_b"}
        assert _recomputed(second) == set()

    def test_a_reader_over_an_upstream_recording_no_tracks_composition_names_it(
        self, scenario_dataset: Dataset, capsys: pytest.CaptureFixture[str]
    ) -> None:
        ds = scenario_dataset
        _add_blind_variant(ds, VARIANT, "seq_a")
        assert tracks_compositions(ds, (VARIANT,)) == {}
        upstream = run_feature(ds, _Upstream(), tracks_run_id=VARIANT)
        assert upstream.run_id is not None
        reader = _reader_of(_input_of(upstream))
        _ = run_feature(ds, reader)
        _ = capsys.readouterr()

        _ = run_feature(ds, reader)
        err = capsys.readouterr().err

        assert BLIND_TRACKS in err
        assert upstream.feature in err
        assert upstream.run_id in err
        assert VARIANT not in err

    def test_a_third_feature_over_a_blind_first_one_names_its_input(
        self, scenario_dataset: Dataset, capsys: pytest.CaptureFixture[str]
    ) -> None:
        ds = scenario_dataset
        _add_blind_variant(ds, VARIANT, "seq_a")
        upstream = run_feature(ds, _Upstream(), tracks_run_id=VARIANT)
        middle = run_feature(ds, _reader_of(_input_of(upstream)))
        assert middle.run_id is not None
        third = _Third(Inputs((_input_of(middle),)))
        _ = run_feature(ds, third)
        _ = capsys.readouterr()

        _ = run_feature(ds, third)
        err = capsys.readouterr().err

        assert BLIND_TRACKS in err
        assert middle.feature in err
        assert middle.run_id in err

    def test_a_reader_over_an_upstream_of_the_unlabelled_variant_says_nothing(
        self, scenario_dataset: Dataset, capsys: pytest.CaptureFixture[str]
    ) -> None:
        ds = scenario_dataset
        upstream = run_feature(ds, _Upstream())
        reader = _reader_of(_input_of(upstream))
        _ = run_feature(ds, reader)
        _ = capsys.readouterr()

        _ = run_feature(ds, reader)

        assert SAID_ANYTHING not in capsys.readouterr().err


def _upstream_over_a_blind_variant(ds: Dataset) -> Result:
    """Run an upstream while its variant records no composition, then record one.

    The upstream's row keeps the blank cell it was written with, and the tracks
    row's cell is known afterwards, so a run reading both has one blind part and
    one known part.
    """
    _add_blind_variant(ds, VARIANT, "seq_a")
    assert tracks_compositions(ds, (VARIANT,)) == {}
    upstream = run_feature(ds, _Upstream(), tracks_run_id=VARIANT)
    _convert(ds, "seq_a")
    assert tracks_compositions(ds, (VARIANT,)).get(("", "seq_a"), "")
    return upstream


class TestAHalfBlankTracksCell:
    """One input's blank part is reported although the other part is known."""

    @pytest.mark.parametrize("tracks_first", [True, False])
    def test_a_feature_input_recording_no_composition_is_named_beside_a_known_tracks_part(
        self,
        scenario_dataset: Dataset,
        capsys: pytest.CaptureFixture[str],
        tracks_first: bool,
    ) -> None:
        ds = scenario_dataset
        upstream = _upstream_over_a_blind_variant(ds)
        assert upstream.run_id is not None
        inputs = (
            ("tracks", _input_of(upstream))
            if tracks_first
            else (_input_of(upstream), "tracks")
        )
        reader = _reader_of(*inputs)
        written = run_feature(ds, reader, tracks_run_id=VARIANT)
        cell = _recorded_cell(ds, written, "seq_a")
        assert cell.startswith("+") != tracks_first
        assert cell.endswith("+") == tracks_first
        _ = capsys.readouterr()

        _ = run_feature(ds, reader, tracks_run_id=VARIANT)
        err = capsys.readouterr().err

        assert BLIND_TRACKS in err
        assert upstream.feature in err
        assert upstream.run_id in err
        assert "cannot serve cached output" not in err
        assert VARIANT not in err

    def test_a_blank_tracks_part_is_named_beside_a_known_feature_input_part(
        self, scenario_dataset: Dataset, capsys: pytest.CaptureFixture[str]
    ) -> None:
        ds = scenario_dataset
        _convert(ds, "seq_a", "seq_b")
        upstream = run_feature(ds, _Upstream(), tracks_run_id=VARIANT)
        # The tracks rows lose their composition before the reader first runs.
        tracks_path = tracks_index_path(ds)
        rows = pd.read_csv(tracks_path, dtype=str, keep_default_na=False)
        rows["consumed_composition"] = ""
        rows["table_digest"] = ""
        rows.to_csv(tracks_path, index=False)
        assert tracks_compositions(ds, (VARIANT,)) == {}
        reader = _reader_of("tracks", _input_of(upstream))
        written = run_feature(ds, reader, tracks_run_id=VARIANT)
        assert _recorded_cell(ds, written, "seq_a").startswith("+")
        _ = capsys.readouterr()

        _ = run_feature(ds, reader, tracks_run_id=VARIANT)
        err = capsys.readouterr().err

        assert BLIND_TRACKS in err
        assert "`mosaic scan --kind tracks`" in err
        assert upstream.feature not in err

    def test_a_run_whose_every_part_is_known_says_nothing(
        self, scenario_dataset: Dataset, capsys: pytest.CaptureFixture[str]
    ) -> None:
        ds = scenario_dataset
        _convert(ds, "seq_a", "seq_b")
        upstream = run_feature(ds, _Upstream(), tracks_run_id=VARIANT)
        reader = _reader_of("tracks", _input_of(upstream))
        _ = run_feature(ds, reader, tracks_run_id=VARIANT)
        _ = capsys.readouterr()

        result = run_feature(ds, reader, tracks_run_id=VARIANT)

        assert result.cache_hit
        assert SAID_ANYTHING not in capsys.readouterr().err


class _Stacker(_Upstream):
    """A feature reading its inputs as runs over disjoint entries."""

    name = "prov-stacker"
    stacks_inputs: ClassVar[bool] = True


def _forget_stacking(ds: Dataset, result: Result) -> None:
    """Rewrite *result*'s ``params.json`` as written before ``stacks_inputs`` was."""
    assert result.run_id is not None
    path = feature_run_root(ds, result.feature, result.run_id) / "params.json"
    document = json.loads(path.read_text())
    del document["_scope"]["stacks_inputs"]
    path.write_text(json.dumps(document))


def _stacked_over_two_halves(ds: Dataset) -> tuple[Result, Result]:
    """Two upstream runs over disjoint entries, and a stacked run over both."""
    _convert(ds, "seq_a", "seq_b")
    first = run_feature(
        ds, _Upstream(), scope=Scope(entries=[("", "seq_a")]), tracks_run_id=VARIANT
    )
    second = run_feature(
        ds, _Third(), scope=Scope(entries=[("", "seq_b")]), tracks_run_id=VARIANT
    )
    stacked = run_feature(ds, _Stacker(Inputs((_input_of(first), _input_of(second)))))
    return first, stacked


def _params_of(ds: Dataset, result: Result) -> RunParams | None:
    """The ``params.json`` of *result*'s run."""
    assert result.run_id is not None
    return read_run_params(feature_run_root(ds, result.feature, result.run_id)).params


def _drifted(
    ds: Dataset, result: Result, *, with_params: bool = True
) -> tuple[tuple[str, str], ...]:
    """The entries ``drifted_entries`` reports for *result*'s run."""
    assert result.run_id is not None
    params = _params_of(ds, result) if with_params else None
    return drifted_entries(ds, result.feature, result.run_id, params)


def _record_fit_inputs(
    ds: Dataset, result: Result, cells: dict[tuple[str, str], EntryCells]
) -> None:
    """Give *result*'s run a ``fit_scope.json`` recording *cells* as the fit's inputs.

    The record holds no state digest. The run's own fit-state part stays
    blank on both sides and only the recorded inputs can drift.
    """
    assert result.run_id is not None
    write_fit_scope(
        feature_run_root(ds, result.feature, result.run_id),
        FitScope(
            scope_dependent=False,
            entries=None,
            tracks_variants=None,
            labels_variants=None,
            fitted_at="",
            identity_scheme="",
            inputs=tuple(
                FitEntryInputs(group=group, sequence=sequence, cells=entry_cells)
                for (group, sequence), entry_cells in sorted(cells.items())
            ),
        ),
    )


class TestAHalfBlankStackedCell:
    """A stacked input is blind only for the entries it holds."""

    def test_a_stacked_input_over_known_tracks_is_not_named_for_the_others_entry(
        self, scenario_dataset: Dataset, capsys: pytest.CaptureFixture[str]
    ) -> None:
        ds = scenario_dataset
        _add_blind_variant(ds, VARIANT, "seq_a")
        _convert(ds, "seq_b")
        blind = run_feature(
            ds, _Upstream(), scope=Scope(entries=[("", "seq_a")]), tracks_run_id=VARIANT
        )
        known = run_feature(
            ds, _Third(), scope=Scope(entries=[("", "seq_b")]), tracks_run_id=VARIANT
        )
        assert blind.run_id is not None
        assert known.run_id is not None
        stacker = _Stacker(Inputs((_input_of(blind), _input_of(known))))
        _ = run_feature(ds, stacker)
        _ = capsys.readouterr()

        _ = run_feature(ds, stacker)
        err = capsys.readouterr().err

        assert BLIND_TRACKS in err
        assert blind.feature in err
        assert known.feature not in err
        assert "served 1 cached" in err


class TestDriftedEntries:
    """The planner reports the entries ``run_feature`` would recompute."""

    def test_a_moved_tracks_composition_is_drift(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        _convert(ds, "seq_a", "seq_b")
        upstream = run_feature(ds, _Upstream(), tracks_run_id=VARIANT)
        assert _drifted(ds, upstream) == ()

        _convert(ds, "seq_a", n=9)

        assert _drifted(ds, upstream) == (("", "seq_a"),)

    def test_a_moved_upstream_root_is_drift(self, scenario_dataset: Dataset) -> None:
        ds = scenario_dataset
        upstream, reader = _root_chain(ds)
        written = run_feature(ds, reader)
        assert _drifted(ds, written) == ()

        _index_media(ds, "uid-a-2", "uid-b-1")
        assert _drifted(ds, upstream) == (("", "seq_a"),)
        _ = run_feature(ds, _RootUpstream(), tracks_run_id=VARIANT)

        assert _drifted(ds, upstream) == ()
        assert _drifted(ds, written) == (("", "seq_a"),)

    def test_a_reader_over_a_recomputed_upstream_is_drift(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        _convert(ds, "seq_a", "seq_b")
        upstream = run_feature(ds, _Upstream(), tracks_run_id=VARIANT)
        written = run_feature(ds, _reader_of(_input_of(upstream)))

        _convert(ds, "seq_a", n=9)
        # The reader compares what its upstream's rows record, which move only
        # once the upstream recomputes.
        assert _drifted(ds, written) == ()
        _ = run_feature(ds, _Upstream(), tracks_run_id=VARIANT)

        assert _drifted(ds, written) == (("", "seq_a"),)

    def test_a_one_sided_blank_is_drift(self, scenario_dataset: Dataset) -> None:
        ds = scenario_dataset
        _convert(ds, "seq_a", "seq_b")
        upstream = run_feature(ds, _Upstream(), tracks_run_id=VARIANT)
        # A row written before the cell existed recorded no composition.
        index_path = feature_index_path(ds, upstream.feature)
        rows = pd.read_csv(index_path, dtype=str, keep_default_na=False)
        rows["consumed_tracks_composition"] = ""
        rows.to_csv(index_path, index=False)

        assert _drifted(ds, upstream) == (("", "seq_a"), ("", "seq_b"))

    def test_two_blank_sides_are_not_drift(self, scenario_dataset: Dataset) -> None:
        ds = scenario_dataset
        _add_blind_variant(ds, VARIANT, "seq_a")
        assert tracks_compositions(ds, (VARIANT,)) == {}

        upstream = run_feature(ds, _Upstream(), tracks_run_id=VARIANT)

        assert _drifted(ds, upstream) == ()

    def test_an_entry_dropped_from_the_tracks_index_is_not_drift(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        upstream, reader = _root_chain(ds)
        written = run_feature(ds, reader)

        _ = ds.drop_entries(scope=Scope(entries=[("", "seq_b")]))

        # A run no longer resolves the entry, so it would recompute nothing.
        assert _drifted(ds, upstream) == ()
        assert _drifted(ds, written) == ()

    def test_an_entry_dropped_from_one_input_of_an_intersected_run_is_not_drift(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        _convert(ds, "seq_a", "seq_b")
        upstream = run_feature(ds, _Upstream(), tracks_run_id=VARIANT)
        reader = run_feature(
            ds, _reader_of("tracks", _input_of(upstream)), tracks_run_id=VARIANT
        )

        _ = ds.drop_entries(scope=Scope(entries=[("", "seq_b")]))

        # The upstream run still holds seq_b, and the tracks input no longer does.
        assert _drifted(ds, reader) == ()

    def test_a_stacked_run_reports_an_entry_one_input_holds(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        _, stacked = _stacked_over_two_halves(ds)
        assert _drifted(ds, stacked) == ()

        _convert(ds, "seq_a", n=9)
        _ = run_feature(
            ds, _Upstream(), scope=Scope(entries=[("", "seq_a")]), tracks_run_id=VARIANT
        )

        assert _drifted(ds, stacked) == (("", "seq_a"),)

    def test_a_run_recording_no_stacking_counts_an_entry_any_input_holds(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        _, stacked = _stacked_over_two_halves(ds)
        _forget_stacking(ds, stacked)
        _convert(ds, "seq_a", n=9)
        _ = run_feature(
            ds, _Upstream(), scope=Scope(entries=[("", "seq_a")]), tracks_run_id=VARIANT
        )

        assert _drifted(ds, stacked) == (("", "seq_a"),)

    def test_an_intersected_run_recording_no_stacking_drifts_once(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        _convert(ds, "seq_a", "seq_b")
        upstream = run_feature(ds, _Upstream(), tracks_run_id=VARIANT)
        reader = _reader_of("tracks", _input_of(upstream))
        written = run_feature(ds, reader, tracks_run_id=VARIANT)
        _forget_stacking(ds, written)
        _ = ds.drop_entries(scope=Scope(entries=[("", "seq_b")]))
        assert _drifted(ds, written) == (("", "seq_b"),)

        # The next invocation records the reading, and the entry leaves the drift.
        _ = run_feature(ds, reader, tracks_run_id=VARIANT)

        assert _drifted(ds, written) == ()

    def test_a_run_without_params_compares_its_declared_roots_only(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        upstream, _ = _root_chain(ds)

        _convert(ds, "seq_b", n=9)
        _index_media(ds, "uid-a-2", "uid-b-1")

        assert _drifted(ds, upstream) == (("", "seq_a"), ("", "seq_b"))
        assert _drifted(ds, upstream, with_params=False) == (("", "seq_a"),)

    def test_a_run_whose_fit_drifted_reports_every_entry_of_its_rows(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        _convert(ds, "seq_a", "seq_b")
        applied = run_feature(ds, _Upstream(), tracks_run_id=VARIANT)
        now = current_entry_cells(
            DriftReads(ds), _params_of(ds, applied), [("", "seq_a"), ("", "seq_b")]
        )[0]
        _record_fit_inputs(ds, applied, now)
        assert _drifted(ds, applied) == ()

        stale = {**now, ("", "seq_a"): replace(now[("", "seq_a")], tracks="stale")}
        _record_fit_inputs(ds, applied, stale)

        assert _drifted(ds, applied) == (("", "seq_a"), ("", "seq_b"))

    def test_a_training_entry_the_inputs_lost_makes_every_entry_of_the_rows_drift(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        _convert(ds, "seq_a", "seq_b")
        applied = run_feature(ds, _Upstream(), tracks_run_id=VARIANT)
        now = current_entry_cells(
            DriftReads(ds), _params_of(ds, applied), [("", "seq_a"), ("", "seq_b")]
        )[0]
        _record_fit_inputs(
            ds,
            applied,
            {**now, ("", "seq_c"): EntryCells(roots="", tracks="x", inputs="")},
        )

        assert _drifted(ds, applied) == (("", "seq_a"), ("", "seq_b"))

    def test_a_record_without_the_inputs_of_the_fit_leaves_the_rows_alone(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        _convert(ds, "seq_a", "seq_b")
        applied = run_feature(ds, _Upstream(), tracks_run_id=VARIANT)
        assert applied.run_id is not None
        write_fit_scope(
            feature_run_root(ds, applied.feature, applied.run_id),
            FitScope(
                scope_dependent=False,
                entries=None,
                tracks_variants=None,
                labels_variants=None,
                fitted_at="",
                identity_scheme="",
            ),
        )

        assert _drifted(ds, applied) == ()


SEQ_A = ("", "seq_a")
SEQ_B = ("", "seq_b")


def _recorded_cells(ds: Dataset, result: Result, entry: tuple[str, str]) -> EntryCells:
    """The three cells *result*'s row for *entry* recorded."""
    assert result.run_id is not None
    read = recorded_tracks_reads(ds, result.feature, result.run_id)[entry]
    consumed = recorded_consumption(ds, result.feature, result.run_id).get(entry)
    return EntryCells(
        roots="" if consumed is None else consumed[1],
        tracks=read.composition,
        inputs=read.inputs,
    )


def _current_cells(
    ds: Dataset, result: Result
) -> tuple[dict[tuple[str, str], EntryCells], frozenset[tuple[str, str]]]:
    """What ``current_entry_cells`` builds for *result*'s run over both sequences."""
    return current_entry_cells(DriftReads(ds), _params_of(ds, result), [SEQ_A, SEQ_B])


class TestCurrentEntryCells:
    """One construction gives the cells a row records and the entries its inputs hold."""

    def test_a_tracks_run_gets_its_tracks_cell_and_no_upstream_cell(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        _convert(ds, "seq_a", "seq_b")
        written = run_feature(ds, _Upstream(), tracks_run_id=VARIANT)

        cells, held = _current_cells(ds, written)

        assert held == {SEQ_A, SEQ_B}
        for entry in (SEQ_A, SEQ_B):
            assert cells[entry] == _recorded_cells(ds, written, entry)
            assert cells[entry].tracks != ""
            assert cells[entry].inputs == ""

    def test_the_cells_follow_the_dataset_and_not_the_row(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        _convert(ds, "seq_a", "seq_b")
        written = run_feature(ds, _Upstream(), tracks_run_id=VARIANT)
        was = _recorded_cells(ds, written, SEQ_A)

        _convert(ds, "seq_a", n=9)
        cells, _ = _current_cells(ds, written)

        assert cells[SEQ_A].tracks == _tracks_cell(ds, "seq_a")
        assert cells[SEQ_A].tracks != was.tracks
        assert cells[SEQ_B] == _recorded_cells(ds, written, SEQ_B)

    def test_a_declared_root_gives_the_roots_cell(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        upstream, _ = _root_chain(ds)

        cells, _ = _current_cells(ds, upstream)

        for entry in (SEQ_A, SEQ_B):
            assert cells[entry].roots != ""
            assert cells[entry] == _recorded_cells(ds, upstream, entry)

        _index_media(ds, "uid-a-2", "uid-b-1")
        moved, _ = _current_cells(ds, upstream)

        assert moved[SEQ_A].roots != cells[SEQ_A].roots
        assert moved[SEQ_B] == cells[SEQ_B]

    def test_a_feature_input_gives_its_upstreams_cells(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        upstream, reader = _root_chain(ds)
        written = run_feature(ds, reader)

        cells, held = _current_cells(ds, written)

        assert held == {SEQ_A, SEQ_B}
        for entry in (SEQ_A, SEQ_B):
            assert cells[entry] == _recorded_cells(ds, written, entry)
            assert cells[entry].inputs != ""
            assert cells[entry].tracks == _recorded_cells(ds, upstream, entry).tracks

    def test_a_reader_over_tracks_and_a_feature_joins_the_cells_in_input_order(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        _convert(ds, "seq_a", "seq_b")
        upstream = run_feature(ds, _Upstream(), tracks_run_id=VARIANT)
        written = run_feature(
            ds, _reader_of("tracks", _input_of(upstream)), tracks_run_id=VARIANT
        )

        cells, _ = _current_cells(ds, written)

        for entry in (SEQ_A, SEQ_B):
            assert cells[entry] == _recorded_cells(ds, written, entry)

    def test_an_entry_an_intersected_run_no_longer_resolves_is_not_held(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        _convert(ds, "seq_a", "seq_b")
        upstream = run_feature(ds, _Upstream(), tracks_run_id=VARIANT)
        written = run_feature(
            ds, _reader_of("tracks", _input_of(upstream)), tracks_run_id=VARIANT
        )

        _ = ds.drop_entries(scope=Scope(entries=[SEQ_B]))
        cells, held = _current_cells(ds, written)

        assert held == {SEQ_A}
        assert cells[SEQ_A] == _recorded_cells(ds, written, SEQ_A)
        assert SEQ_B in cells

    def test_a_stacked_run_holds_an_entry_either_input_holds(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        _, stacked = _stacked_over_two_halves(ds)

        cells, held = _current_cells(ds, stacked)

        assert held == {SEQ_A, SEQ_B}
        for entry in (SEQ_A, SEQ_B):
            assert cells[entry] == _recorded_cells(ds, stacked, entry)

    def test_the_recorded_roots_of_an_entry_set_the_roots_it_is_built_under(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        upstream, _ = _root_chain(ds)
        assert upstream.run_id is not None
        recorded = {
            entry: roots
            for entry, (roots, _) in recorded_consumption(
                ds, upstream.feature, upstream.run_id
            ).items()
        }

        cells, held = current_entry_cells(
            DriftReads(ds), None, [SEQ_A, SEQ_B], recorded_roots=recorded
        )

        assert held == {SEQ_A, SEQ_B}
        for entry in (SEQ_A, SEQ_B):
            assert cells[entry].roots == _recorded_cells(ds, upstream, entry).roots
            assert cells[entry].tracks == ""
            assert cells[entry].inputs == ""

    def test_a_run_without_params_and_roots_has_blank_cells(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        _convert(ds, "seq_a", "seq_b")

        cells, held = current_entry_cells(DriftReads(ds), None, [SEQ_A])

        assert held == {SEQ_A}
        assert cells == {SEQ_A: EntryCells(roots="", tracks="", inputs="")}


FIT_FEATURE = "prov-fit"
"""The storage of the fit the applies below name through ``model``."""

FIT_RUN = "0.1-fitfitfitf"


def _write_fit(ds: Dataset, digest: str | None) -> None:
    """Write the ``fit_scope.json`` of the fit run, recording *digest* when given."""
    root = feature_run_root(ds, FIT_FEATURE, FIT_RUN)
    root.mkdir(parents=True, exist_ok=True)
    record: dict[str, object] = {} if digest is None else {"state_digest": digest}
    _ = (root / "fit_scope.json").write_text(json.dumps(record))


def _apply_recording(
    ds: Dataset,
    result: Result,
    digest: str,
    *,
    model: bool,
    pattern: str | None = None,
    records_references: bool = True,
) -> None:
    """Make *result*'s run an apply of the fit run whose rows recorded *digest*.

    Its ``params.json`` names the fit through ``model`` when *model* is set,
    with *pattern* when one is given, and records it in ``_fit_references``
    unless *records_references* is false, as a file written before the record.
    """
    assert result.run_id is not None
    if model:
        path = feature_run_root(ds, result.feature, result.run_id) / "params.json"
        document = json.loads(path.read_text())
        reference: dict[str, str] = {"feature": FIT_FEATURE, "run_id": FIT_RUN}
        if pattern is not None:
            reference["pattern"] = pattern
        document["_params"]["model"] = reference
        if records_references:
            document["_fit_references"] = [
                {
                    "field": "model",
                    "feature": FIT_FEATURE,
                    "run_id": FIT_RUN,
                    "pattern": pattern,
                }
            ]
        else:
            document.pop("_fit_references", None)
        path.write_text(json.dumps(document))
    index_path = feature_index_path(ds, result.feature)
    rows = pd.read_csv(index_path, dtype=str, keep_default_na=False)
    rows.loc[rows["run_id"] == result.run_id, "consumed_model_state"] = digest
    rows.to_csv(index_path, index=False)


class TestDriftedEntriesOfAFitWrittenAgain:
    """An apply is drifted once the fit it names records another digest."""

    def _apply(self, ds: Dataset, digest: str = "d1", *, model: bool = True) -> Result:
        _convert(ds, "seq_a", "seq_b")
        applied = run_feature(ds, _Upstream(), tracks_run_id=VARIANT)
        _apply_recording(ds, applied, digest, model=model)
        return applied

    def test_a_digest_that_differs_from_the_fits_is_drift(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        applied = self._apply(ds)
        _write_fit(ds, "d1")
        assert _drifted(ds, applied) == ()

        _write_fit(ds, "d2")

        assert _drifted(ds, applied) == (("", "seq_a"), ("", "seq_b"))

    def test_a_fit_the_run_does_not_name_is_not_compared(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        applied = self._apply(ds, "", model=False)
        _write_fit(ds, "d2")

        assert _drifted(ds, applied) == ()

    def test_a_row_recording_a_fit_the_run_no_longer_names_is_drift(
        self, scenario_dataset: Dataset
    ) -> None:
        """The run compares the same blank cell and recomputes the row."""
        ds = scenario_dataset
        applied = self._apply(ds, "stale", model=False)

        assert _drifted(ds, applied) == (("", "seq_a"), ("", "seq_b"))

    def test_a_run_recording_no_fit_references_reads_its_model(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        _convert(ds, "seq_a", "seq_b")
        applied = run_feature(ds, _Upstream(), tracks_run_id=VARIANT)
        _apply_recording(ds, applied, "d1", model=True, records_references=False)
        _write_fit(ds, "d1")
        assert _drifted(ds, applied) == ()

        _write_fit(ds, "d2")

        assert _drifted(ds, applied) == (("", "seq_a"), ("", "seq_b"))

    def test_the_runs_own_state_is_a_part_of_the_cell(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        applied = self._apply(ds, "_state=s1,model=d1")
        _write_fit(ds, "d1")
        own = feature_run_root(ds, applied.feature, applied.run_id or "")
        _ = (own / "fit_scope.json").write_text(json.dumps({"state_digest": "s1"}))
        assert _drifted(ds, applied) == ()

        _ = (own / "fit_scope.json").write_text(json.dumps({"state_digest": "s2"}))

        assert _drifted(ds, applied) == (("", "seq_a"), ("", "seq_b"))

    def test_a_record_of_the_run_without_a_digest_is_a_blank_part(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        applied = self._apply(ds, "_state=,model=d1")
        _write_fit(ds, "d1")
        own = feature_run_root(ds, applied.feature, applied.run_id or "")
        _ = (own / "fit_scope.json").write_text(json.dumps({}))

        assert _drifted(ds, applied) == ()

    def test_an_unreadable_fit_scope_reads_blank_and_drifts_recorded_digests(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        applied = self._apply(ds)
        root = feature_run_root(ds, FIT_FEATURE, FIT_RUN)
        root.mkdir(parents=True)
        _ = (root / "fit_scope.json").write_text("{not json")

        assert _drifted(ds, applied) == (("", "seq_a"), ("", "seq_b"))

    def test_a_fit_no_root_holds_reads_blank(self, scenario_dataset: Dataset) -> None:
        ds = scenario_dataset
        applied = self._apply(ds)

        assert _drifted(ds, applied) == (("", "seq_a"), ("", "seq_b"))

    def test_a_pattern_matching_two_files_reads_blank_and_drifts_recorded_digests(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        _convert(ds, "seq_a", "seq_b")
        applied = run_feature(ds, _Upstream(), tracks_run_id=VARIANT)
        _apply_recording(ds, applied, "d1", model=True, pattern="*.joblib")
        _write_fit(ds, "d1")
        root = feature_run_root(ds, FIT_FEATURE, FIT_RUN)
        for name in ("model.joblib", "other.joblib"):
            _ = (root / name).write_bytes(b"state")

        assert _drifted(ds, applied) == (("", "seq_a"), ("", "seq_b"))

    def test_two_blank_sides_are_not_drift_here_either(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        applied = self._apply(ds, "")
        _write_fit(ds, None)

        assert _drifted(ds, applied) == ()

    def test_several_applies_of_a_fit_read_its_record_once(
        self, scenario_dataset: Dataset, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ds = scenario_dataset
        _convert(ds, "seq_a", "seq_b")
        applies = [
            run_feature(ds, feature, tracks_run_id=VARIANT)
            for feature in (_Upstream(), _Third())
        ]
        for applied in applies:
            _apply_recording(ds, applied, "d1", model=True)
        _write_fit(ds, "d2")
        reads: list[Path] = []

        def counted(run_root: Path) -> str:
            reads.append(run_root)
            return read_fit_state_digest(run_root)

        monkeypatch.setattr(fit_scope_module, "read_fit_state_digest", counted)
        shared = DriftReads(ds)
        found = [
            drifted_entries(
                ds,
                applied.feature,
                applied.run_id or "",
                read_run_params(
                    feature_run_root(ds, applied.feature, applied.run_id or "")
                ).params,
                shared,
            )
            for applied in applies
        ]

        assert found == [(("", "seq_a"), ("", "seq_b"))] * 2
        assert reads == [feature_run_root(ds, FIT_FEATURE, FIT_RUN)]


def test_a_scan_reads_each_variants_tracks_compositions_once(
    scenario_dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runs reading one variant share its tracks cells within one scan."""
    ds = scenario_dataset
    _convert(ds, "seq_a", "seq_b")
    runs = [
        run_feature(ds, feature, tracks_run_id=VARIANT)
        for feature in (_Upstream(), _Third(), _RootUpstream())
    ]
    runs.append(run_feature(ds, _reader_of(_input_of(runs[0]))))
    _convert(ds, "seq_a", n=9)
    expected = {(run.feature, run.run_id): _drifted(ds, run) for run in runs}
    calls: list[tuple[str, ...]] = []

    def counted(
        dataset: Dataset, variants: Sequence[str]
    ) -> dict[tuple[str, str], str]:
        calls.append(tuple(variants))
        return tracks_compositions(dataset, variants)

    monkeypatch.setattr(tracks_index_module, "tracks_compositions", counted)
    found = inventory(ds, kinds=["feature"])

    assert calls == [(VARIANT,)]
    assert {
        (record.name, record.run_id): record.drift for record in found.records
    } == expected
    assert expected[(runs[0].feature, runs[0].run_id)] == (("", "seq_a"),)


RAW_TABLE = ("tracktor_raw_csv", "*_tracked.csv")
"""The format and the glob of a scan that indexes each recording's raw table."""

CORRECTED_TABLE = ("tracktor_corrected_tsv", "*_tracked_fixed_final.tsv")
"""The format and the glob of a scan that indexes each recording's corrected table."""


def _moved(path: Path) -> Path:
    """Move the mtime of *path* by seconds, and return *path*.

    The size and mtime check of a digest carried from the last scan then cannot
    mistake the file for unchanged.
    """
    later = path.stat().st_mtime + 10
    os.utime(path, (later, later))
    return path


def _rewritten(path: Path, column: str, separator: str, value: str = "edited") -> None:
    """Set *column* of the table at *path* to *value*, and move its mtime.

    The column is one no conversion reads unless the caller names one that it
    does, so the conversions that follow have the same table to write. The mtime
    moves by seconds so that the size and mtime check of a digest carried from
    the last scan cannot mistake the file for unchanged.
    """
    table = pd.read_csv(path, sep=separator, dtype=str, keep_default_na=False)
    table[column] = value
    table.to_csv(path, sep=separator, index=False)
    _ = _moved(path)


def _scanned_again(ds: Dataset, table: tuple[str, str]) -> None:
    src_format, pattern = table
    _ = ds.index_tracks_raw(
        [ds.base_dir / "raw"], patterns=[pattern], src_format=src_format
    )


def _converted_recording(
    root: Path,
    table: tuple[str, str],
    *,
    write_tsv: bool = True,
    write_csv: bool = True,
    params: dict[str, object] | None = None,
) -> tuple[Dataset, str]:
    """A dataset that scanned and converted one recording, and its variant."""
    ds, _ = tracktor_dataset(root, *table, write_tsv=write_tsv, write_csv=write_csv)
    outcome = ds.convert_all_tracks(params=params)
    assert outcome.failed == 0
    (variant,) = read_tracks_index(ds)["run_id"].unique().tolist()
    return ds, str(variant)


class TestACompanionFileIsPartOfItsSource:
    """A file a conversion reads beside its source marks the conversion stale.

    The companion's digest is a member of the sequence's ``tracks_raw``
    composition, so a conversion made before the companion changed, appeared or
    disappeared no longer matches what the sources hold once a scan records the
    change. A stale conversion is one the next ``convert_all_tracks`` writes
    again, and a current one it skips.
    """

    @pytest.mark.parametrize(
        "table", [RAW_TABLE, CORRECTED_TABLE], ids=["raw", "corrected"]
    )
    def test_an_unchanged_rescan_keeps_the_conversion_current(
        self, tmp_path: Path, table: tuple[str, str]
    ) -> None:
        ds, _ = _converted_recording(tmp_path / "ds", table)

        _scanned_again(ds, table)

        outcome = ds.convert_all_tracks()
        assert (outcome.converted, outcome.current, outcome.failed) == (1, 1, 0)

    def test_a_changed_corrected_table_makes_the_raw_conversion_stale(
        self, tmp_path: Path
    ) -> None:
        ds, variant = _converted_recording(tmp_path / "ds", RAW_TABLE)
        before = ds.load_tracks("", TRACKTOR_STEM)
        recorded = tracks_compositions(ds, (variant,))[("", TRACKTOR_STEM)]

        _rewritten(
            ds.base_dir / "raw" / f"{TRACKTOR_STEM}_tracked_fixed_final.tsv",
            "timestamp",
            "\t",
        )
        _scanned_again(ds, RAW_TABLE)

        outcome = ds.convert_all_tracks()
        assert (outcome.converted, outcome.current, outcome.failed) == (1, 0, 0)
        assert read_tracks_index(ds)["run_id"].unique().tolist() == [variant]
        assert tracks_compositions(ds, (variant,))[("", TRACKTOR_STEM)] != recorded
        pd.testing.assert_frame_equal(ds.load_tracks("", TRACKTOR_STEM), before)

    def test_a_changed_raw_table_makes_the_corrected_conversion_stale(
        self, tmp_path: Path
    ) -> None:
        ds, variant = _converted_recording(tmp_path / "ds", CORRECTED_TABLE)
        before = ds.load_tracks("", TRACKTOR_STEM)

        _rewritten(
            ds.base_dir / "raw" / f"{TRACKTOR_STEM}_tracked.csv", "center_x", ","
        )
        _scanned_again(ds, CORRECTED_TABLE)

        outcome = ds.convert_all_tracks()
        assert (outcome.converted, outcome.current, outcome.failed) == (1, 0, 0)
        assert read_tracks_index(ds)["run_id"].unique().tolist() == [variant]
        pd.testing.assert_frame_equal(ds.load_tracks("", TRACKTOR_STEM), before)

    def test_a_changed_raw_center_makes_the_conversion_that_carries_it_stale(
        self, tmp_path: Path
    ) -> None:
        carrying: dict[str, object] = {
            "carry": [{"column": "center_x"}, {"column": "center_y"}]
        }
        ds, variant = _converted_recording(
            tmp_path / "ds", CORRECTED_TABLE, params=carrying
        )
        before = ds.load_tracks("", TRACKTOR_STEM)
        assert (before["arena_center_x"] == 85.0).all()
        assert (before["arena_center_y"] == 88.0).all()

        _rewritten(
            ds.base_dir / "raw" / f"{TRACKTOR_STEM}_tracked.csv", "center_x", ",", "90"
        )
        _scanned_again(ds, CORRECTED_TABLE)

        outcome = ds.convert_all_tracks(params=carrying)
        assert (outcome.converted, outcome.current, outcome.failed) == (1, 0, 0)
        assert read_tracks_index(ds)["run_id"].unique().tolist() == [variant]
        after = ds.load_tracks("", TRACKTOR_STEM)
        assert (after["arena_center_x"] == 90.0).all()
        assert (after["arena_center_y"] == 88.0).all()
        pd.testing.assert_frame_equal(
            after.drop(columns="arena_center_x"), before.drop(columns="arena_center_x")
        )

    def test_a_companion_that_disappears_makes_the_raw_conversion_stale(
        self, tmp_path: Path
    ) -> None:
        """The raw conversion needs its companion, so the stale entry fails to convert."""
        ds, _ = _converted_recording(tmp_path / "ds", RAW_TABLE)

        (ds.base_dir / "raw" / f"{TRACKTOR_STEM}_tracked_fixed_final.tsv").unlink()
        _scanned_again(ds, RAW_TABLE)

        outcome = ds.convert_all_tracks()
        assert (outcome.converted, outcome.current, outcome.failed) == (0, 0, 1)

    def test_a_companion_that_disappears_makes_the_corrected_conversion_stale(
        self, tmp_path: Path
    ) -> None:
        ds, variant = _converted_recording(tmp_path / "ds", CORRECTED_TABLE)
        before = ds.load_tracks("", TRACKTOR_STEM)

        (ds.base_dir / "raw" / f"{TRACKTOR_STEM}_tracked.csv").unlink()
        _scanned_again(ds, CORRECTED_TABLE)

        outcome = ds.convert_all_tracks()
        assert (outcome.converted, outcome.current, outcome.failed) == (1, 0, 0)
        assert read_tracks_index(ds)["run_id"].unique().tolist() == [variant]
        pd.testing.assert_frame_equal(ds.load_tracks("", TRACKTOR_STEM), before)

    def test_a_companion_that_appears_makes_the_corrected_conversion_stale(
        self, tmp_path: Path
    ) -> None:
        ds, variant = _converted_recording(
            tmp_path / "ds", CORRECTED_TABLE, write_csv=False
        )
        before = ds.load_tracks("", TRACKTOR_STEM)

        _ = write_tracktor_recording(ds.base_dir / "raw")
        _scanned_again(ds, CORRECTED_TABLE)

        outcome = ds.convert_all_tracks()
        assert (outcome.converted, outcome.current, outcome.failed) == (1, 0, 0)
        assert read_tracks_index(ds)["run_id"].unique().tolist() == [variant]
        pd.testing.assert_frame_equal(ds.load_tracks("", TRACKTOR_STEM), before)

    def test_a_feature_over_the_conversion_recomputes_after_a_companion_changes(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        ds, variant = _converted_recording(tmp_path / "ds", RAW_TABLE)
        _ = run_feature(ds, _Upstream(), tracks_run_id=variant)
        _ = capsys.readouterr()
        _ = run_feature(ds, _Upstream(), tracks_run_id=variant)
        assert "cannot serve cached output" not in capsys.readouterr().err

        _rewritten(
            ds.base_dir / "raw" / f"{TRACKTOR_STEM}_tracked_fixed_final.tsv",
            "timestamp",
            "\t",
        )
        _scanned_again(ds, RAW_TABLE)
        _ = ds.convert_all_tracks()
        _ = run_feature(ds, _Upstream(), tracks_run_id=variant)

        assert (
            f"cannot serve cached output for (,{TRACKTOR_STEM})"
            in capsys.readouterr().err
        )


FILE_RATE = 25.0
FALLBACK_RATE = 30.0


@dataclass(frozen=True)
class _IdTrackerFormat:
    """What one idTracker format needs for the cases of its companions.

    Attributes:
        table: The format and the glob of a scan that indexes each recording's
            trajectories. The glob matches the trajectories file alone, so the
            companions beside it are no source of their own.
        write_recording: Writes one recording into a directory, with the
            companion that holds its frame rate when a rate is given.
        write_rate: Writes the companion that holds *rate*, and moves its mtime
            by seconds so that the size and mtime check of a digest carried from
            the last scan cannot mistake the file for unchanged.
        rate_file: The name of that companion.
    """

    table: tuple[str, str]
    write_recording: Callable[[Path, float | None], None]
    write_rate: Callable[[Path, float], Path]
    rate_file: str


def _write_matlab_recording(directory: Path, rate: float | None) -> None:
    _ = write_idtracker_recording(
        directory, datosegm={"framerate": rate} if rate is not None else None
    )


def _write_datosegm(directory: Path, rate: float) -> Path:
    path = directory / "datosegm.mat"
    savemat(path, {"datosegm": {"framerate": rate}})
    return _moved(path)


def _write_csv_recording(directory: Path, rate: float | None) -> None:
    _ = write_idtrackerai_csv(
        directory,
        probabilities=True,
        attributes={"frames_per_second": rate} if rate is not None else None,
    )


def _write_attributes(directory: Path, rate: float) -> Path:
    path = directory / "attributes.json"
    _ = path.write_text(json.dumps({"frames_per_second": rate}), encoding="utf-8")
    return _moved(path)


IDTRACKER_FORMATS = {
    "matlab": _IdTrackerFormat(
        ("idtracker_matlab_mat", "trajectories.mat"),
        _write_matlab_recording,
        _write_datosegm,
        "datosegm.mat",
    ),
    "csv": _IdTrackerFormat(
        ("idtrackerai_csv", "trajectories.csv"),
        _write_csv_recording,
        _write_attributes,
        "attributes.json",
    ),
}
"""Each idTracker format with a companion that times its conversions."""


def _rate_of_the_table(ds: Dataset) -> float:
    """The frame rate that the converted ``trajectories`` table is timed at."""
    table = ds.load_tracks("", "trajectories")
    return float(1.0 / table.loc[table["frame"] == 1, "time"].iloc[0])


def _idtracker_dataset(
    root: Path, recipe: _IdTrackerFormat, *, companion: bool
) -> tuple[Dataset, str]:
    """A dataset that scanned and converted one recording, and its variant.

    The dataset's ``fps_default`` is the rate of a conversion with no companion.
    """
    ds = make_dataset(root.resolve())
    ds.meta["fps_default"] = FALLBACK_RATE
    recipe.write_recording(ds.base_dir / "raw", FILE_RATE if companion else None)
    _scanned_again(ds, recipe.table)
    outcome = ds.convert_all_tracks()
    assert outcome.failed == 0
    (variant,) = read_tracks_index(ds)["run_id"].unique().tolist()
    return ds, str(variant)


@pytest.fixture(params=sorted(IDTRACKER_FORMATS))
def recipe(request: pytest.FixtureRequest) -> _IdTrackerFormat:
    return IDTRACKER_FORMATS[str(request.param)]


class TestTheIdTrackerCompanionIsPartOfItsSource:
    """The companion that times a conversion makes a change to it a stale conversion.

    Each case runs on both idTracker formats.
    """

    def test_the_conversion_is_timed_at_the_companions_rate(
        self, tmp_path: Path, recipe: _IdTrackerFormat
    ) -> None:
        ds, _ = _idtracker_dataset(tmp_path / "ds", recipe, companion=True)

        assert _rate_of_the_table(ds) == pytest.approx(FILE_RATE)

    def test_an_unchanged_rescan_keeps_the_conversion_current(
        self, tmp_path: Path, recipe: _IdTrackerFormat
    ) -> None:
        ds, _ = _idtracker_dataset(tmp_path / "ds", recipe, companion=True)

        _scanned_again(ds, recipe.table)

        outcome = ds.convert_all_tracks()
        assert (outcome.converted, outcome.current, outcome.failed) == (1, 1, 0)

    def test_a_rewritten_rate_makes_the_conversion_stale(
        self, tmp_path: Path, recipe: _IdTrackerFormat
    ) -> None:
        ds, variant = _idtracker_dataset(tmp_path / "ds", recipe, companion=True)
        recorded = tracks_compositions(ds, (variant,))[("", "trajectories")]

        _ = recipe.write_rate(ds.base_dir / "raw", 20.0)
        _scanned_again(ds, recipe.table)

        outcome = ds.convert_all_tracks()
        assert (outcome.converted, outcome.current, outcome.failed) == (1, 0, 0)
        assert read_tracks_index(ds)["run_id"].unique().tolist() == [variant]
        assert tracks_compositions(ds, (variant,))[("", "trajectories")] != recorded
        assert _rate_of_the_table(ds) == pytest.approx(20.0)

    def test_a_companion_that_disappears_makes_the_conversion_stale(
        self, tmp_path: Path, recipe: _IdTrackerFormat
    ) -> None:
        ds, variant = _idtracker_dataset(tmp_path / "ds", recipe, companion=True)

        (ds.base_dir / "raw" / recipe.rate_file).unlink()
        _scanned_again(ds, recipe.table)

        outcome = ds.convert_all_tracks()
        assert (outcome.converted, outcome.current, outcome.failed) == (1, 0, 0)
        assert read_tracks_index(ds)["run_id"].unique().tolist() == [variant]
        assert _rate_of_the_table(ds) == pytest.approx(FALLBACK_RATE)

    def test_a_companion_that_appears_makes_the_fallback_conversion_stale(
        self, tmp_path: Path, recipe: _IdTrackerFormat
    ) -> None:
        ds, variant = _idtracker_dataset(tmp_path / "ds", recipe, companion=False)
        assert _rate_of_the_table(ds) == pytest.approx(FALLBACK_RATE)

        _ = recipe.write_rate(ds.base_dir / "raw", FILE_RATE)
        _scanned_again(ds, recipe.table)

        outcome = ds.convert_all_tracks()
        assert (outcome.converted, outcome.current, outcome.failed) == (1, 0, 0)
        assert read_tracks_index(ds)["run_id"].unique().tolist() == [variant]
        assert _rate_of_the_table(ds) == pytest.approx(FILE_RATE)

    def test_the_companion_is_no_source_of_its_own(
        self, tmp_path: Path, recipe: _IdTrackerFormat
    ) -> None:
        ds, _ = _idtracker_dataset(tmp_path / "ds", recipe, companion=True)

        assert read_tracks_index(ds)["sequence"].tolist() == ["trajectories"]

    def test_a_rewritten_probabilities_file_makes_the_csv_conversion_stale(
        self, tmp_path: Path
    ) -> None:
        recipe = IDTRACKER_FORMATS["csv"]
        ds, variant = _idtracker_dataset(tmp_path / "ds", recipe, companion=True)
        recorded = tracks_compositions(ds, (variant,))[("", "trajectories")]

        path = ds.base_dir / "raw" / "id_probabilities.csv"
        _ = path.write_text(path.read_text(encoding="utf-8") + "0.5,0.5,0.5\n")
        _ = _moved(path)
        _scanned_again(ds, recipe.table)

        outcome = ds.convert_all_tracks()
        assert (outcome.converted, outcome.current, outcome.failed) == (1, 0, 0)
        assert read_tracks_index(ds)["run_id"].unique().tolist() == [variant]
        assert tracks_compositions(ds, (variant,))[("", "trajectories")] != recorded


TAG_TYPES: dict[str, TypedAttributeType] = {"treatment": "categorical", "site": "text"}


def _tag_values(
    treatment_a: str = "a", site_a: str = "north", treatment_b: str = "b"
) -> TagTable:
    """The tags of ``seq_a`` and ``seq_b``, each with a treatment and a site."""
    return tag_table(
        {
            SEQ_A: {"treatment": treatment_a, "site": site_a},
            SEQ_B: {"treatment": treatment_b, "site": "south"},
        },
        TAG_TYPES,
    )


@pytest.fixture
def tag_dataset(scenario_dataset: Dataset) -> Dataset:
    """``scenario_dataset`` with converted tracks and a first revision of the tags."""
    _convert(scenario_dataset, "seq_a", "seq_b")
    _ = write_tags(scenario_dataset, _tag_values())
    return scenario_dataset


def _tag_run(ds: Dataset, *fields: str) -> Result:
    """Run a feature that reads the sequence tags *fields*, over the tracks."""
    return run_feature(ds, TagReader(fields or ("treatment",)), tracks_run_id=VARIANT)


def _inventoried(ds: Dataset, result: Result) -> AnyRecord:
    """The inventory record of *result*'s run."""
    assert result.run_id is not None
    found = inventory(ds, kinds=["feature"]).record(
        FeatureRunRef(name=result.feature, run_id=result.run_id)
    )
    assert found is not None
    return found


class TestDriftedEntriesOfTags:
    """A tag edit drifts only the entries whose named tags it changed."""

    def test_a_run_over_unedited_tags_is_not_drifted(
        self, tag_dataset: Dataset
    ) -> None:
        result = _tag_run(tag_dataset)

        assert _drifted(tag_dataset, result) == ()
        assert _inventoried(tag_dataset, result).drift == ()

    def test_an_edit_of_a_named_tag_drifts_that_entry_alone(
        self, tag_dataset: Dataset
    ) -> None:
        result = _tag_run(tag_dataset)

        _ = write_tags(tag_dataset, _tag_values(treatment_a="edited"))

        assert _drifted(tag_dataset, result) == (SEQ_A,)
        record = _inventoried(tag_dataset, result)
        assert record.drift == (SEQ_A,)
        assert record.status == "complete-but-drifted"

    def test_an_edit_of_an_unnamed_tag_drifts_no_entry(
        self, tag_dataset: Dataset
    ) -> None:
        result = _tag_run(tag_dataset)

        _ = write_tags(tag_dataset, _tag_values(site_a="elsewhere"))

        assert _drifted(tag_dataset, result) == ()
        assert _inventoried(tag_dataset, result).drift == ()

    def test_a_run_pinned_to_an_older_revision_drifts_until_a_run_reads_the_latest(
        self, tag_dataset: Dataset
    ) -> None:
        _ = write_tags(tag_dataset, _tag_values(treatment_a="edited"))

        result = run_feature(
            tag_dataset,
            TagReader(),
            tracks_run_id=VARIANT,
            tag_revision=LabelRevisionRef(key="dataset", revision=1),
        )

        assert _drifted(tag_dataset, result) == (SEQ_A,)

    def test_a_series_index_that_resolves_no_revision_is_drift_and_no_exception(
        self, tag_dataset: Dataset
    ) -> None:
        result = _tag_run(tag_dataset)

        series_index_path(tag_dataset, TAGS_SERIES).unlink()

        assert _drifted(tag_dataset, result) == (SEQ_A, SEQ_B)
        assert _inventoried(tag_dataset, result).drift == (SEQ_A, SEQ_B)

    def test_a_table_that_lacks_a_named_tag_is_drift_and_no_exception(
        self, tag_dataset: Dataset
    ) -> None:
        result = _tag_run(tag_dataset)

        _ = write_tags(
            tag_dataset,
            tag_table({SEQ_A: {"site": "north"}, SEQ_B: {"site": "south"}}, TAG_TYPES),
        )

        assert _drifted(tag_dataset, result) == (SEQ_A, SEQ_B)

    def test_a_status_read_writes_nothing_and_reads_no_footer(
        self, tag_dataset: Dataset, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result = _tag_run(tag_dataset)
        _ = write_tags(tag_dataset, _tag_values(treatment_a="edited"))
        before = tree_snapshot(tag_dataset.base_dir)
        footers = record_path_calls(monkeypatch, parquet_reader, "parse_footer")

        record = _inventoried(tag_dataset, result)

        assert record.drift == (SEQ_A,)
        assert_tree_unchanged(tag_dataset.base_dir, before)
        assert footers == []

    def test_two_runs_read_the_table_once_in_one_process(
        self, tag_dataset: Dataset, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        treatment = _tag_run(tag_dataset, "treatment")
        site = _tag_run(tag_dataset, "site")
        _ = write_tags(
            tag_dataset, _tag_values(treatment_a="edited", site_a="elsewhere")
        )
        reads = record_path_calls(monkeypatch, tag_reads, "read_tag_table")

        found = inventory(tag_dataset, kinds=["feature"])

        for result in (treatment, site):
            record = found.record(
                FeatureRunRef(name=result.feature, run_id=result.run_id or "")
            )
            assert record is not None
            assert record.drift == (SEQ_A,)
        assert len(reads) == 1


class TestATagEditRecomputesTheEntry:
    """A tag edit recomputes the entries it touches, under the run id the run had."""

    def test_an_edit_of_a_named_tag_recomputes_that_entry_alone(
        self, tag_dataset: Dataset, capsys: pytest.CaptureFixture[str]
    ) -> None:
        first = _tag_run(tag_dataset)
        _ = capsys.readouterr()
        _ = write_tags(tag_dataset, _tag_values(treatment_a="edited"))

        second = _tag_run(tag_dataset)

        assert second.run_id == first.run_id
        assert second.cache_hit is False
        assert _recomputed(capsys.readouterr().err) == {"seq_a"}
        assert _drifted(tag_dataset, second) == ()

    def test_an_edit_of_an_unnamed_tag_recomputes_nothing(
        self, tag_dataset: Dataset, capsys: pytest.CaptureFixture[str]
    ) -> None:
        first = _tag_run(tag_dataset)
        _ = capsys.readouterr()
        _ = write_tags(tag_dataset, _tag_values(site_a="elsewhere"))

        second = _tag_run(tag_dataset)

        assert second.run_id == first.run_id
        assert second.cache_hit is True
        assert _recomputed(capsys.readouterr().err) == set()

    def test_an_edit_of_the_tags_of_another_entry_recomputes_nothing(
        self, tag_dataset: Dataset, capsys: pytest.CaptureFixture[str]
    ) -> None:
        only_a = Scope(entries=[SEQ_A])
        first = run_feature(
            tag_dataset, TagReader(), scope=only_a, tracks_run_id=VARIANT
        )
        _ = capsys.readouterr()
        _ = write_tags(tag_dataset, _tag_values(treatment_b="edited"))

        second = run_feature(
            tag_dataset, TagReader(), scope=only_a, tracks_run_id=VARIANT
        )

        assert second.run_id == first.run_id
        assert second.cache_hit is True
        assert _recomputed(capsys.readouterr().err) == set()

    def test_a_table_rebuilt_with_the_same_values_recomputes_nothing(
        self, tag_dataset: Dataset, capsys: pytest.CaptureFixture[str]
    ) -> None:
        first = _tag_run(tag_dataset)
        _ = capsys.readouterr()

        _ = write_tags(tag_dataset, _tag_values())
        second = _tag_run(tag_dataset)

        assert second.run_id == first.run_id
        assert second.cache_hit is True
        assert _recomputed(capsys.readouterr().err) == set()
        assert _drifted(tag_dataset, first) == ()

    def test_the_same_values_saved_by_another_dataset_recompute_nothing(
        self, tag_dataset: Dataset, capsys: pytest.CaptureFixture[str]
    ) -> None:
        first = _tag_run(tag_dataset)
        _ = capsys.readouterr()
        _ = index_a_revision_of_another_origin(tag_dataset, _tag_values())

        second = run_feature(
            tag_dataset,
            TagReader(),
            tracks_run_id=VARIANT,
            tag_revision=LabelRevisionRef(key="dataset", origin_uuid="other-origin"),
        )

        assert second.run_id == first.run_id
        assert second.cache_hit is True
        assert _recomputed(capsys.readouterr().err) == set()

    def test_a_downstream_step_recomputes_the_matching_entry_under_its_id(
        self, tag_dataset: Dataset, capsys: pytest.CaptureFixture[str]
    ) -> None:
        upstream = _tag_run(tag_dataset)
        downstream = run_feature(tag_dataset, _reader_of(_input_of(upstream)))
        _ = write_tags(tag_dataset, _tag_values(treatment_a="edited"))
        _ = _tag_run(tag_dataset)
        _ = capsys.readouterr()

        again = run_feature(tag_dataset, _reader_of(_input_of(upstream)))

        assert again.run_id == downstream.run_id
        assert again.cache_hit is False
        assert _recomputed(capsys.readouterr().err) == {"seq_a"}
        assert _drifted(tag_dataset, again) == ()

    def test_a_downstream_step_reports_the_entry_before_its_upstream_recomputes(
        self, tag_dataset: Dataset
    ) -> None:
        upstream = _tag_run(tag_dataset)
        downstream = run_feature(tag_dataset, _reader_of(_input_of(upstream)))

        _ = write_tags(tag_dataset, _tag_values(treatment_a="edited"))

        assert _drifted(tag_dataset, upstream) == (SEQ_A,)
        assert _drifted(tag_dataset, downstream) == ()
        _ = _tag_run(tag_dataset)
        assert _drifted(tag_dataset, downstream) == (SEQ_A,)

    def test_an_entry_the_table_lacks_and_one_without_the_named_tags_record_one_digest(
        self, tag_dataset: Dataset
    ) -> None:
        _ = write_tags(
            tag_dataset,
            tag_table({SEQ_B: {"site": "south"}}, TAG_TYPES),
        )

        result = _tag_run(tag_dataset)

        assert (
            _recorded_roots_cell(tag_dataset, result, "seq_a")
            == _recorded_roots_cell(tag_dataset, result, "seq_b")
            != ""
        )

    def test_a_whole_cache_hit_reads_the_table_once_and_no_footer(
        self, tag_dataset: Dataset, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _ = _tag_run(tag_dataset)
        _ = write_tags(tag_dataset, _tag_values(site_a="elsewhere"))
        reads = record_path_calls(monkeypatch, tag_reads, "read_tag_table")
        footers = record_path_calls(monkeypatch, parquet_reader, "parse_footer")

        second = _tag_run(tag_dataset)

        assert second.cache_hit is True
        assert len(reads) == 1
        run_root = feature_run_root(tag_dataset, second.feature, second.run_id or "")
        assert [path for path in footers if not path.is_relative_to(run_root)] == []


class TestDriftedEntriesOfTagsOfSeveralOrigins:
    """A run is compared with the latest revision of the origin it read."""

    def test_a_new_revision_of_another_origin_drifts_no_entry(
        self, tag_dataset: Dataset
    ) -> None:
        result = _tag_run(tag_dataset)

        _ = index_a_revision_of_another_origin(
            tag_dataset, _tag_values(treatment_a="edited")
        )

        assert _drifted(tag_dataset, result) == ()

    def test_an_edit_in_a_new_revision_of_the_origin_it_read_drifts_the_entry(
        self, tag_dataset: Dataset
    ) -> None:
        result = _tag_run(tag_dataset)
        _ = index_a_revision_of_another_origin(
            tag_dataset, _tag_values(treatment_a="other")
        )

        _ = write_tags(tag_dataset, _tag_values(treatment_a="edited"))

        assert _drifted(tag_dataset, result) == (SEQ_A,)

    def test_a_second_origin_holding_the_same_revisions_drifts_no_entry(
        self, tag_dataset: Dataset
    ) -> None:
        result = _tag_run(tag_dataset)

        _ = index_a_second_origin(tag_dataset)

        assert _drifted(tag_dataset, result) == ()


class TestCurrentCellsOfTags:
    """The ``tags`` cell is one digest, read from the table or handed over."""

    def test_the_cell_a_row_recorded_is_the_cell_built_now(
        self, tag_dataset: Dataset
    ) -> None:
        result = _tag_run(tag_dataset)

        cells, held = _current_cells(tag_dataset, result)

        assert held == {SEQ_A, SEQ_B}
        for entry in (SEQ_A, SEQ_B):
            assert cells[entry].roots != ""
            assert (
                cells[entry].roots == _recorded_cells(tag_dataset, result, entry).roots
            )

    def test_digests_handed_over_replace_the_read_of_the_table(
        self, tag_dataset: Dataset, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result = _tag_run(tag_dataset)
        reads = record_path_calls(monkeypatch, tag_reads, "read_tag_table")

        cells, _ = current_entry_cells(
            DriftReads(tag_dataset),
            _params_of(tag_dataset, result),
            [SEQ_A, SEQ_B],
            tag_cells={SEQ_A: "digest-a", SEQ_B: "digest-b"},
        )

        assert (cells[SEQ_A].roots, cells[SEQ_B].roots) == ("digest-a", "digest-b")
        assert reads == []


class TestDriftedMediaOfAConversion:
    """The inventory reports a table whose entry's media is not the media it records."""

    @staticmethod
    def _variant_record(ds: Dataset) -> AnyRecord:
        (variant,) = set(tracks_rows(ds)["run_id"])
        found = inventory(ds, kinds=["tracks-variant"]).record(
            TracksVariantRef(run_id=variant)
        )
        assert found is not None
        return found

    def test_a_row_written_before_media_was_recorded_is_drifted(
        self, tmp_path: Path
    ) -> None:
        ds = timed_dataset(tmp_path / "ds", ("s1", "s2"))
        assert ds.convert_all_tracks().ok
        assert self._variant_record(ds).drift == ()
        set_tracks_cell(ds, "consumed_media_composition", "", entry=("", "s1"))

        record = self._variant_record(ds)

        assert record.drift == (("", "s1"),)
        assert record.status == "complete-but-drifted"

    def test_a_linked_row_is_drifted_after_a_reprobe_in_the_linked_dataset(
        self, tmp_path: Path
    ) -> None:
        source = timed_dataset(tmp_path / "source", ("s1", "s2"))
        assert source.convert_all_tracks().ok
        copy = copy_of(source, tmp_path / "copy")
        assert self._variant_record(copy).drift == ()
        reprobe_media(source, ("s1", "s2"), changed=("s1",))

        record = self._variant_record(copy)

        assert record.drift == (("", "s1"),)
        assert record.status == "complete-but-drifted"

    def test_a_linked_row_is_drifted_after_a_reprobe_in_the_reading_dataset(
        self, tmp_path: Path
    ) -> None:
        source = timed_dataset(tmp_path / "source", ("s1", "s2"))
        assert source.convert_all_tracks().ok
        copy = copy_of(source, tmp_path / "copy")
        reprobe_media(copy, ("s1", "s2"), changed=("s2",))

        record = self._variant_record(copy)

        assert record.drift == (("", "s2"),)
        assert record.status == "complete-but-drifted"

    def test_an_entry_converted_again_here_after_a_linked_reprobe_is_no_longer_drifted(
        self, tmp_path: Path
    ) -> None:
        source = timed_dataset(tmp_path / "source", ("s1", "s2"))
        assert source.convert_all_tracks().ok
        copy = copy_of(source, tmp_path / "copy")
        reprobe_media(source, ("s1", "s2"), changed=("s1",))
        assert self._variant_record(copy).drift == (("", "s1"),)
        assert copy.convert_all_tracks().ok

        record = self._variant_record(copy)

        assert record.drift == ()
        assert record.status == "complete"


COMPOSITION = "comp-x"
"""The source composition that the rows of the media-in-the-cell tests record."""

TRACKER = "tracktor-bbbbbbbbbb"
"""A tracks variant of a tracker, whose row is no conversion row."""


def _table_term(ds: Dataset, run_id: str = VARIANT) -> str:
    """The ``table=`` term that the row of ``seq_a`` in *run_id* adds to its cell."""
    index = read_tracks_index(ds)
    (digest,) = index.loc[
        (index["run_id"] == run_id) & (index["sequence"] == "seq_a"), "table_digest"
    ].tolist()
    assert digest
    return f"table={digest}"


def _write_row(
    ds: Dataset,
    run_id: str,
    producer: str,
    *,
    media: str | None,
    first_frame: int | None = None,
    sequence: str = "seq_a",
) -> None:
    """Record one row of *run_id* that consumed the composition ``COMPOSITION``."""
    out = ds.get_root("tracks") / run_id / f"{sequence}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    _ = write_parquet_atomic(pd.DataFrame({"frame": [0, 1], "id": [0, 0]}), out)
    write_tracks_row(
        ds,
        run_id=run_id,
        group="",
        sequence=sequence,
        out_path=out,
        producer=producer,
        std_format="mosaic_v1",
        n_rows=2,
        consumed_composition=COMPOSITION,
        media_composition=media,
        first_frame=first_frame,
        carries_tracklets=None,
        camera="",
    )


class TestTheMediaAConversionNamesInTheCell:
    """A feature's tracks cell names the media a conversion timed its table against.

    A reconversion over unchanged raw files re-times a table in place and leaves
    its source composition as it was, so the cell adds the media of a conversion
    row. A tracker row and a conversion row without a media cell add no media
    term. Each cell ends in the digest of its table.
    """

    def test_a_conversion_row_names_its_media_after_the_composition(
        self, scenario_dataset: Dataset
    ) -> None:
        _write_row(scenario_dataset, VARIANT, "convert-trex_npz", media="media-1")

        cell = tracks_compositions(scenario_dataset, (VARIANT,))[("", "seq_a")]

        assert cell == f"{COMPOSITION};media=media-1;{_table_term(scenario_dataset)}"

    def test_a_division_row_names_its_first_frame_before_its_media(
        self, scenario_dataset: Dataset
    ) -> None:
        _write_row(
            scenario_dataset,
            VARIANT,
            "convert-trex_npz",
            media="media-1",
            first_frame=30,
        )

        cell = tracks_compositions(scenario_dataset, (VARIANT,))[("", "seq_a")]

        assert cell == (
            f"{COMPOSITION};first_frame=30;media=media-1;"
            f"{_table_term(scenario_dataset)}"
        )

    @pytest.mark.parametrize("first_frame", [None, 30], ids=["frame 0", "past 0"])
    def test_a_conversion_row_without_a_media_cell_adds_no_media_term(
        self, scenario_dataset: Dataset, first_frame: int | None
    ) -> None:
        _write_row(
            scenario_dataset,
            VARIANT,
            "convert-trex_npz",
            media=None,
            first_frame=first_frame,
        )

        cell = tracks_compositions(scenario_dataset, (VARIANT,))[("", "seq_a")]

        assert cell == (
            f"{COMPOSITION};{_table_term(scenario_dataset)}"
            if first_frame is None
            else f"{COMPOSITION};first_frame={first_frame};"
            f"{_table_term(scenario_dataset)}"
        )

    @pytest.mark.parametrize("first_frame", [None, 30], ids=["frame 0", "past 0"])
    def test_a_tracker_row_adds_no_media_term_beside_its_media(
        self, scenario_dataset: Dataset, first_frame: int | None
    ) -> None:
        _write_row(
            scenario_dataset,
            TRACKER,
            "tracktor",
            media="media-1",
            first_frame=first_frame,
        )

        cell = tracks_compositions(scenario_dataset, (TRACKER,))[("", "seq_a")]

        assert cell == (
            f"{COMPOSITION};{_table_term(scenario_dataset, TRACKER)}"
            if first_frame is None
            else f"{COMPOSITION};first_frame={first_frame};"
            f"{_table_term(scenario_dataset, TRACKER)}"
        )

    def test_another_media_is_another_cell_for_a_conversion_and_not_for_a_tracker(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        _write_row(ds, VARIANT, "convert-trex_npz", media="media-1")
        _write_row(ds, TRACKER, "tracktor", media="media-1")
        converted = tracks_compositions(ds, (VARIANT,))[("", "seq_a")]
        tracked = tracks_compositions(ds, (TRACKER,))[("", "seq_a")]

        _write_row(ds, VARIANT, "convert-trex_npz", media="media-2")
        _write_row(ds, TRACKER, "tracktor", media="media-2")

        moved = tracks_compositions(ds, (VARIANT,))[("", "seq_a")]
        assert cached_entry_disposition(converted, moved) == "recompute"
        assert tracks_compositions(ds, (TRACKER,))[("", "seq_a")] == tracked


def _timed_variant(ds: Dataset) -> str:
    """The one tracks variant that the conversion of *ds* wrote."""
    (variant,) = set(tracks_rows(ds)["run_id"])
    return variant


class TestAFeatureOverATimedConversion:
    """A feature over a re-timed table recomputes, an unchanged one does not."""

    SEQUENCES = ("s1", "s2")

    def test_a_feature_recomputes_after_a_reprobe_and_the_reconversion_of_its_entry(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        ds = timed_dataset(tmp_path / "ds", self.SEQUENCES)
        assert ds.convert_all_tracks().ok
        variant = _timed_variant(ds)
        _ = run_feature(ds, _Upstream(), tracks_run_id=variant)
        reprobe_media(ds, self.SEQUENCES, changed=("s1",))
        _ = capsys.readouterr()

        _ = run_feature(ds, _Upstream(), tracks_run_id=variant)
        assert _recomputed(capsys.readouterr().err, self.SEQUENCES) == set()
        assert ds.convert_all_tracks().ok
        _ = run_feature(ds, _Upstream(), tracks_run_id=variant)

        assert _recomputed(capsys.readouterr().err, self.SEQUENCES) == {"s1"}
        _ = run_feature(ds, _Upstream(), tracks_run_id=variant)
        assert _recomputed(capsys.readouterr().err, self.SEQUENCES) == set()

    def test_a_feature_over_a_row_without_a_media_cell_recomputes_at_its_one_reconversion(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        ds = timed_dataset(tmp_path / "ds", self.SEQUENCES)
        assert ds.convert_all_tracks().ok
        variant = _timed_variant(ds)
        set_tracks_cell(ds, "consumed_media_composition", "", entry=("", "s1"))
        _ = run_feature(ds, _Upstream(), tracks_run_id=variant)
        _ = capsys.readouterr()
        _ = run_feature(ds, _Upstream(), tracks_run_id=variant)
        assert _recomputed(capsys.readouterr().err, self.SEQUENCES) == set()
        assert ";media=" not in tracks_compositions(ds, (variant,))[("", "s1")]

        assert ds.convert_all_tracks().ok
        _ = run_feature(ds, _Upstream(), tracks_run_id=variant)

        assert _recomputed(capsys.readouterr().err, self.SEQUENCES) == {"s1"}
        assert (
            f";media={tracks_row(ds, 's1')['consumed_media_composition']};table="
            in tracks_compositions(ds, (variant,))[("", "s1")]
        )
        _ = run_feature(ds, _Upstream(), tracks_run_id=variant)
        assert _recomputed(capsys.readouterr().err, self.SEQUENCES) == set()

    def test_a_feature_over_a_tracker_variant_stays_cached_when_its_media_cell_moves(
        self, scenario_dataset: Dataset, capsys: pytest.CaptureFixture[str]
    ) -> None:
        ds = scenario_dataset
        _write_row(ds, TRACKER, "tracktor", media="media-1")
        _ = run_feature(ds, _Upstream(), tracks_run_id=TRACKER)
        _write_row(ds, TRACKER, "tracktor", media="media-2")
        _ = capsys.readouterr()

        _ = run_feature(ds, _Upstream(), tracks_run_id=TRACKER)

        assert _recomputed(capsys.readouterr().err) == set()

    def test_a_feature_over_a_converted_division_past_frame_0_recomputes_once(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        ds = timed_dataset(tmp_path / "ds", self.SEQUENCES, group="rec")
        ds.set_continuous_groups(["rec"])
        first_frames = {"s1": 0, "s2": TIMED_FRAMES}

        def division_facts(
            entries: Iterable[tuple[str, str]],
        ) -> dict[tuple[str, str], OrderFacts]:
            return {
                entry: OrderFacts(
                    first_frame=first_frames[entry[1]],
                    frame_count=TIMED_FRAMES,
                    follows_gap=False,
                    time_offset=first_frames[entry[1]] / TIMED_RATE,
                )
                for entry in entries
                if entry[0] == "rec"
            }

        monkeypatch.setattr(ds, "division_facts", division_facts)
        assert ds.convert_all_tracks().ok
        variant = _timed_variant(ds)
        before = tracks_compositions(ds, (variant,))[("rec", "s2")]
        # A row without a media cell or a first frame, as conversions wrote before they
        # recorded media.
        set_tracks_cell(ds, "consumed_media_composition", "")
        set_tracks_cell(ds, "first_frame", "")
        _ = run_feature(ds, _Upstream(), tracks_run_id=variant)
        _ = capsys.readouterr()
        _ = run_feature(ds, _Upstream(), tracks_run_id=variant)
        assert _recomputed(capsys.readouterr().err, self.SEQUENCES, "rec") == set()

        assert ds.convert_all_tracks().ok
        _ = run_feature(ds, _Upstream(), tracks_run_id=variant)

        assert _recomputed(capsys.readouterr().err, self.SEQUENCES, "rec") == {
            "s2",
            "s1",
        }
        assert tracks_compositions(ds, (variant,))[("rec", "s2")] == before
        assert f";first_frame={TIMED_FRAMES};media=" in before
        _ = run_feature(ds, _Upstream(), tracks_run_id=variant)
        assert _recomputed(capsys.readouterr().err, self.SEQUENCES, "rec") == set()


SLEAP = "sleap_analysis_h5"


class TestADeletedImport:
    """What stays after an import's raw rows and tables are removed.

    A feature run resolves the entries that still have a table. A variant derived
    from a removed table keeps its rows and is not reported drifted: its source is
    gone, which is not a change.
    """

    @staticmethod
    def _imports(tmp_path: Path) -> tuple[Dataset, Path, str]:
        """Two SLEAP imports converted into one variant, and the first's file."""
        ds = make_dataset(tmp_path / "ds")
        ds.meta["fps_default"] = 30.0
        ds.save()
        first = write_sleap_import(ds, "a")
        _ = write_sleap_import(ds, "b", 2.0)
        assert ds.convert_all_tracks(source_format=SLEAP).ok
        (variant,) = set(tracks_rows(ds)["run_id"])
        return ds, first, variant

    def test_a_feature_run_afterwards_resolves_only_the_remaining_entries(
        self, tmp_path: Path
    ) -> None:
        ds, first, variant = self._imports(tmp_path)
        earlier = run_feature(ds, _Upstream(), tracks_run_id=variant)
        assert earlier.entries_written == 2
        entries = [("g", "a"), ("g", "b")]
        _, held = current_entry_cells(DriftReads(ds), _params_of(ds, earlier), entries)
        assert held == set(entries)

        _ = ds.drop_raw_tracks([first.parent])
        _, held = current_entry_cells(DriftReads(ds), _params_of(ds, earlier), entries)
        assert held == {("g", "b")}

        whole = run_feature(ds, _Upstream(), tracks_run_id=variant)
        assert whole.cache_hit
        assert whole.entries_written == 1
        removed = run_feature(
            ds, _Upstream(), tracks_run_id=variant, scope=Scope(entries=[("g", "a")])
        )
        assert not removed.cache_hit
        assert removed.entries_written == 0
        assert not ds.conversion_facts({variant}).is_current(variant, "g", "a")

    def test_a_new_import_of_the_sequence_recomputes_what_its_feature_held(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        ds, first, variant = self._imports(tmp_path)
        _ = run_feature(ds, _Upstream(), tracks_run_id=variant)
        _ = ds.drop_raw_tracks([first.parent])
        _ = write_sleap_import(ds, "a", 5.0)
        assert ds.convert_all_tracks(source_format=SLEAP).ok
        _ = capsys.readouterr()

        result = run_feature(ds, _Upstream(), tracks_run_id=variant)

        assert _recomputed(capsys.readouterr().err, ("a", "b"), "g") == {"a"}
        assert result.entries_written == 2

    def test_a_resampled_variant_over_a_removed_table_keeps_its_rows_and_reads_complete(
        self, tmp_path: Path
    ) -> None:
        ds, first, variant = self._imports(tmp_path)
        resampled = run_op(
            ds,
            "resample-tracks",
            {"target_fps": 15.0, "source_tracks_run_id": variant},
        )
        rows = tracks_rows(ds)
        assert sorted(rows[rows["run_id"] == resampled]["sequence"]) == ["a", "b"]

        dropped = ds.drop_raw_tracks([first.parent])

        assert {row["run_id"] for row in dropped.tracks} == {variant}
        rows = tracks_rows(ds)
        assert sorted(rows[rows["run_id"] == resampled]["sequence"]) == ["a", "b"]
        assert drifted_media_entries(ds, resampled) == ()
        record = inventory(ds, kinds=["tracks-variant"]).record(
            TracksVariantRef(run_id=resampled)
        )
        assert record is not None
        assert record.drift == ()
        assert record.status == "complete"
