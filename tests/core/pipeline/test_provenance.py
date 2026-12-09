"""The provenance walk: which derived artifacts a source change reaches.

Every column the walk reads is recorded by the writers and asserted elsewhere.
What is asserted here is the *join* -- and above all its two edges: that a change
under one root does not reach what consumed another (H3 case 2's whole point),
and that it does reach a feature run through the tracks table it read, which no
recorded cell on that run can say.
"""

from __future__ import annotations


from pathlib import Path
from typing import ClassVar

import pandas as pd
import pytest

from mosaic.core.annotations.tag_table import TagTable
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import provenance
from mosaic.core.pipeline.index import feature_run_root
from mosaic.core.pipeline.inventory.params import RunParamsRead
from mosaic.core.pipeline.provenance import PROVENANCE_COLUMNS, reached_by
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.types import Inputs, Result, TrackInput
from mosaic.core.typed_attribute import TypedAttributeType

from tests.helpers import (
    CropLike,
    FeatureInputReader,
    PlainFeature,
    TagReader,
    converted_source,
    copy_of,
    tag_table,
    write_run_params,
    write_tags,
)


def _for(frame, kind: str, name: str):
    return frame[(frame["kind"] == kind) & (frame["name"] == name)]


class TestTheSchema:
    def test_nothing_changed_returns_the_full_schema(
        self, scenario_dataset: Dataset
    ) -> None:
        """An empty answer a caller can filter without a ``KeyError``."""
        empty = reached_by(scenario_dataset, [], "media_raw")
        assert list(empty.columns) == PROVENANCE_COLUMNS
        assert empty.empty

    def test_an_unreached_sequence_returns_the_full_schema(
        self, scenario_dataset: Dataset
    ) -> None:
        reached = reached_by(scenario_dataset, [("", "no_such_seq")], "media_raw")
        assert list(reached.columns) == PROVENANCE_COLUMNS
        assert reached.empty


@pytest.mark.usefixtures("requires_ffmpeg")
class TestScopingByRoot:
    """H3 case 2, as an assertion about the walk rather than about a delete set."""

    def test_a_media_change_does_not_reach_a_tracks_only_consumer(
        self, scenario_dataset_with_media: Dataset
    ) -> None:
        """The case that ruled out a single per-sequence hash.

        ``seq_a`` has media and tracks; the plain feature consumed neither root
        by declaration and reaches media through nothing, so a media change must
        not name it. A walk that returned it would throw away a feature chain
        built entirely from uploaded tracks.
        """
        from mosaic.core.pipeline.run import run_feature

        ds = scenario_dataset_with_media
        _ = run_feature(ds, PlainFeature())

        reached = reached_by(ds, [("", "seq_a")], "media_raw")

        assert "prov-plain__from__tracks" not in set(reached["name"]), (
            "a feature that declared no root was reached by a media change"
        )

    def test_a_tracks_raw_change_does_not_reach_a_media_consumer(
        self, scenario_dataset_with_media: Dataset
    ) -> None:
        """The mirror: the crop declares ``media_raw``, so ``tracks_raw`` misses it."""
        from mosaic.core.pipeline.run import run_feature

        ds = scenario_dataset_with_media
        _ = run_feature(ds, CropLike())

        reached = reached_by(ds, [("", "seq_a")], "tracks_raw")
        crop = _for(reached, "features", "prov-crop__from__tracks")

        assert crop.empty, "a media consumer was reached by a tracks_raw change"

    def test_a_media_change_reaches_the_declared_consumer(
        self, scenario_dataset_with_media: Dataset
    ) -> None:
        from mosaic.core.pipeline.run import run_feature

        ds = scenario_dataset_with_media
        _ = run_feature(ds, CropLike())

        reached = reached_by(ds, [("", "seq_a")], "media_raw")
        crop = _for(reached, "features", "prov-crop__from__tracks")

        assert len(crop) == 1
        assert list(crop["via"]) == ["direct"]
        assert list(crop["group"]) == [""]
        assert list(crop["sequence"]) == ["seq_a"]


@pytest.mark.usefixtures("requires_ffmpeg")
class TestVerdicts:
    """Before the change every row reads ``current``; after, what moved reads
    ``drifted``. One function, two moments -- which is what lets the same call
    serve a preview and an audit."""

    def test_before_a_change_the_membership_is_the_answer(
        self, scenario_dataset_with_media: Dataset
    ) -> None:
        from mosaic.core.pipeline.run import run_feature

        ds = scenario_dataset_with_media
        _ = run_feature(ds, CropLike())

        reached = reached_by(ds, [("", "seq_a")], "media_raw")
        crop = _for(reached, "features", "prov-crop__from__tracks")

        assert list(crop["verdict"]) == ["current"], (
            "nothing has moved yet, so the walk reports what would be reached"
        )

    def test_after_a_reorder_the_reached_row_reads_drifted(
        self, scenario_dataset_with_media: Dataset
    ) -> None:
        from mosaic.core.pipeline.media_index import MediaIndexScope
        from mosaic.core.pipeline.run import run_feature

        ds = scenario_dataset_with_media
        _ = run_feature(ds, CropLike())

        _ = ds.write_media_index(
            [
                MediaIndexScope(
                    directory=ds.get_root("media_raw") / "seq_a",
                    group="",
                    sequence="seq_a",
                    order_by_name={"b.mp4": 0, "a.mp4": 1},
                )
            ],
            extensions=(".mp4",),
        )

        reached = reached_by(ds, [("", "seq_a")], "media_raw")
        crop = _for(reached, "features", "prov-crop__from__tracks")

        assert list(crop["verdict"]) == ["drifted"]
        assert crop.iloc[0]["recorded"] != crop.iloc[0]["current"]
        assert crop.iloc[0]["recorded"] and crop.iloc[0]["current"]


class TestTheTracksArm:
    def test_a_tracks_raw_change_reaches_the_converted_table(
        self, scenario_dataset: Dataset
    ) -> None:
        """The tracks row records which root it read, and this is what asks it."""
        from tests.helpers import add_tracks_variant

        ds = scenario_dataset
        add_tracks_variant(ds, "convert-dlc.0.1-aaaaaaaaaa", "seq_a")

        reached = reached_by(ds, [("", "seq_a")], "tracks_raw")
        tracks = reached[reached["kind"] == "tracks"]

        assert "convert-dlc.0.1-aaaaaaaaaa" in set(tracks["run_id"])

    def test_every_variant_of_an_entry_is_reached(
        self, scenario_dataset: Dataset
    ) -> None:
        """Not the one a selector would resolve to.

        A change under ``tracks_raw`` reaches every table converted from it;
        which one a feature *would* read today is a different question.
        """
        from tests.helpers import add_tracks_variant

        ds = scenario_dataset
        add_tracks_variant(ds, "convert-dlc.0.1-aaaaaaaaaa", "seq_a")
        add_tracks_variant(ds, "convert-dlc.0.2-bbbbbbbbbb", "seq_a")

        reached = reached_by(ds, [("", "seq_a")], "tracks_raw")
        tracks = reached[reached["kind"] == "tracks"]

        assert set(tracks["run_id"]) == {
            "convert-dlc.0.1-aaaaaaaaaa",
            "convert-dlc.0.2-bbbbbbbbbb",
        }


@pytest.mark.usefixtures("requires_ffmpeg")
class TestTheTransitiveArm:
    """The arm no recorded cell can supply.

    Forty of forty-two features declare no source root, so their own
    ``consumed_composition`` is empty and the direct arm cannot see them. They
    reach media only through the tracks table they read, and the edge lives in
    the run's ``params.json`` -- the readable copy of a term already in the
    identifier. A walk without this stops at the tracks table and says nothing
    about the chain above it.

    Driven through a tracks variant recording ``media_raw``, which is what the
    TREx bridge writes: it reads the video and its own NPZ, and the derived half
    filters out, leaving ``media_raw`` alone on the row.
    """

    def _tracked_dataset(self, ds: Dataset) -> str:
        from tests.helpers import add_tracks_variant

        variant = "trex.0.1-aaaaaaaaaa"
        add_tracks_variant(ds, variant, "seq_a", consumed_source_roots=("media_raw",))
        return variant

    def _reorder(self, ds: Dataset) -> None:
        from mosaic.core.pipeline.media_index import MediaIndexScope

        _ = ds.write_media_index(
            [
                MediaIndexScope(
                    directory=ds.get_root("media_raw") / "seq_a",
                    group="",
                    sequence="seq_a",
                    order_by_name={"b.mp4": 0, "a.mp4": 1},
                )
            ],
            extensions=(".mp4",),
        )

    def test_a_feature_is_reached_through_the_tracks_it_read(
        self, scenario_dataset_with_media: Dataset
    ) -> None:
        from mosaic.core.pipeline.run import run_feature

        ds = scenario_dataset_with_media
        variant = self._tracked_dataset(ds)
        _ = run_feature(ds, PlainFeature())

        self._reorder(ds)
        reached = reached_by(ds, [("", "seq_a")], "media_raw")

        tracks = reached[reached["kind"] == "tracks"]
        assert list(tracks["run_id"]) == [variant]
        assert list(tracks["verdict"]) == ["drifted"], (
            "the tracks table's recorded media composition did not move"
        )

        plain = _for(reached, "features", "prov-plain__from__tracks")
        assert len(plain) == 1, (
            "the feature built on a drifted tracks table was not reached"
        )
        assert list(plain["via"]) == ["tracks"]

    def test_an_unmoved_variant_propagates_nothing(
        self, scenario_dataset_with_media: Dataset
    ) -> None:
        """Only a variant that actually moved is an edge to follow.

        Without the reorder the tracks row still matches, so the feature above it
        is reached by nothing -- the walk must not treat "consumed a variant" as
        "reached by a change".
        """
        from mosaic.core.pipeline.run import run_feature

        ds = scenario_dataset_with_media
        _ = self._tracked_dataset(ds)
        _ = run_feature(ds, PlainFeature())

        reached = reached_by(ds, [("", "seq_a")], "media_raw")

        assert _for(reached, "features", "prov-plain__from__tracks").empty
        assert list(reached[reached["kind"] == "tracks"]["verdict"]) == ["current"]

    def test_a_directly_reached_row_is_not_also_reported_transitively(
        self, scenario_dataset_with_media: Dataset
    ) -> None:
        """The crop declares ``media_raw`` and reads the same tracks.

        It qualifies both ways; it must appear once, as ``direct``, because that
        is the edge a reader can act on without following another.
        """
        from mosaic.core.pipeline.run import run_feature

        ds = scenario_dataset_with_media
        _ = self._tracked_dataset(ds)
        _ = run_feature(ds, CropLike())

        self._reorder(ds)
        reached = reached_by(ds, [("", "seq_a")], "media_raw")
        crop = _for(reached, "features", "prov-crop__from__tracks")

        assert len(crop) == 1
        assert list(crop["via"]) == ["direct"]


class TestLinkedRows:
    def test_a_linked_tracks_row_names_its_link_and_an_own_row_names_none(
        self, tmp_path: Path
    ) -> None:
        source = converted_source(tmp_path / "source")
        copy = copy_of(source, tmp_path / "copy")

        reached = reached_by(copy, [("g", "a")], "tracks_raw")

        assert list(reached["link_id"]) == [f"source-{source.uuid}"]
        assert list(reached["verdict"]) == ["current"]
        assert list(reached_by(source, [("g", "a")], "tracks_raw")["link_id"]) == [""]


class _DeclaresNothing(PlainFeature):
    name = "prov-declares-nothing"
    accepts_overlap = False


class TestTheTagsRoot:
    """A change to an entry's named tags reaches the runs that declared ``tags``."""

    TYPES: ClassVar[dict[str, TypedAttributeType]] = {
        "treatment": "categorical",
        "site": "text",
    }

    def _tags(self, treatment_a: str = "a", site_a: str = "north") -> TagTable:
        return tag_table(
            {
                ("", "seq_a"): {"treatment": treatment_a, "site": site_a},
                ("", "seq_b"): {"treatment": "b", "site": "south"},
            },
            self.TYPES,
        )

    def _verdicts(self, reached: pd.DataFrame, name: str) -> dict[str, str]:
        rows = reached[(reached["kind"] == "features") & (reached["name"] == name)]
        return dict(zip(rows["sequence"], rows["verdict"], strict=True))

    def test_a_reader_reads_current_before_an_edit_and_drifted_after_it(
        self, scenario_dataset: Dataset
    ) -> None:
        from mosaic.core.pipeline.run import run_feature

        ds = scenario_dataset
        _ = write_tags(ds, self._tags())
        _ = run_feature(ds, TagReader())
        entries = [("", "seq_a"), ("", "seq_b")]

        before = reached_by(ds, entries, "tags")
        _ = write_tags(ds, self._tags(treatment_a="edited"))
        after = reached_by(ds, entries, "tags")

        name = "prov-tag-reader__from__tracks"
        assert self._verdicts(before, name) == {"seq_a": "current", "seq_b": "current"}
        assert self._verdicts(after, name) == {"seq_a": "drifted", "seq_b": "current"}
        assert set(after["via"]) == {"direct"}

    def test_an_edit_of_an_unnamed_tag_leaves_every_row_current(
        self, scenario_dataset: Dataset
    ) -> None:
        from mosaic.core.pipeline.run import run_feature

        ds = scenario_dataset
        _ = write_tags(ds, self._tags())
        _ = run_feature(ds, TagReader())

        _ = write_tags(ds, self._tags(site_a="elsewhere"))

        reached = reached_by(ds, [("", "seq_a")], "tags")
        assert set(reached["verdict"]) == {"current"}

    def test_a_feature_that_declares_no_tags_is_not_reached(
        self, scenario_dataset: Dataset
    ) -> None:
        from mosaic.core.pipeline.run import run_feature

        ds = scenario_dataset
        _ = write_tags(ds, self._tags())
        _ = run_feature(ds, _DeclaresNothing())

        reached = reached_by(ds, [("", "seq_a")], "tags")

        assert reached.empty

    def test_each_runs_params_are_read_once(
        self, scenario_dataset: Dataset, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from mosaic.core.pipeline.run import run_feature

        ds = scenario_dataset
        _ = write_tags(ds, self._tags())
        runs = [
            run_feature(ds, TagReader(("treatment",))),
            run_feature(ds, TagReader(("site",))),
        ]
        read: list[tuple[str, str]] = []
        real = provenance.read_linked_run_params

        def counted(ds: Dataset, storage: str, run_id: str) -> RunParamsRead:
            read.append((storage, run_id))
            return real(ds, storage, run_id)

        monkeypatch.setattr(provenance, "read_linked_run_params", counted)

        reached = reached_by(ds, [("", "seq_a"), ("", "seq_b")], "tags")

        assert len(reached) == 4
        assert sorted(read) == sorted(
            ("prov-tag-reader__from__tracks", result.run_id or "") for result in runs
        )


def _read(upstream: Result[str]) -> Inputs[Result[str] | TrackInput]:
    """The inputs of a run over the output of *upstream*."""
    return Inputs((Result(feature=upstream.feature, run_id=upstream.run_id),))


class TestTheFeatureInputArm:
    """A run built on the output of a reached run is reached with it.

    The tags root drives these: its upstream run declares it, and the runs above
    it declare nothing and are found only along the feature inputs their
    ``params.json`` pins.
    """

    TYPES: ClassVar[dict[str, TypedAttributeType]] = {"treatment": "categorical"}

    def _tags(self, treatment_a: str = "a") -> TagTable:
        return tag_table(
            {
                ("", "seq_a"): {"treatment": treatment_a},
                ("", "seq_b"): {"treatment": "b"},
            },
            self.TYPES,
        )

    def _chain(self, ds: Dataset) -> tuple[Result, Result, Result]:
        """A tag reader, a run over its output and a run over that run's output."""
        _ = write_tags(ds, self._tags())
        upstream = run_feature(ds, TagReader())
        middle = run_feature(ds, FeatureInputReader(_read(upstream)))
        last = run_feature(ds, FeatureInputReader(_read(middle)))
        return upstream, middle, last

    def _rows(self, reached: pd.DataFrame) -> list[tuple[str, str, str, str]]:
        return [
            (str(r["name"]), str(r["sequence"]), str(r["via"]), str(r["verdict"]))
            for _, r in reached.iterrows()
        ]

    def test_the_runs_downstream_of_an_edited_entry_are_returned(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        upstream, middle, last = self._chain(ds)

        _ = write_tags(ds, self._tags(treatment_a="edited"))
        reached = reached_by(ds, [("", "seq_a")], "tags")

        assert self._rows(reached) == [
            (upstream.feature, "seq_a", "direct", "drifted"),
            (middle.feature, "seq_a", "inputs", "drifted"),
            (last.feature, "seq_a", "inputs", "drifted"),
        ]
        assert list(reached["run_id"]) == [
            upstream.run_id,
            middle.run_id,
            last.run_id,
        ]

    def test_before_an_edit_the_downstream_runs_are_members_and_read_current(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        upstream, middle, last = self._chain(ds)

        reached = reached_by(ds, [("", "seq_a")], "tags")

        assert self._rows(reached) == [
            (upstream.feature, "seq_a", "direct", "current"),
            (middle.feature, "seq_a", "inputs", "current"),
            (last.feature, "seq_a", "inputs", "current"),
        ]

    def test_an_entry_whose_upstream_is_current_reads_current(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        upstream, middle, _last = self._chain(ds)

        _ = write_tags(ds, self._tags(treatment_a="edited"))
        reached = reached_by(ds, [("", "seq_a"), ("", "seq_b")], "tags")

        verdicts = {
            (name, sequence): verdict
            for name, sequence, _via, verdict in self._rows(reached)
        }
        assert verdicts[(upstream.feature, "seq_a")] == "drifted"
        assert verdicts[(middle.feature, "seq_a")] == "drifted"
        assert verdicts[(upstream.feature, "seq_b")] == "current"
        assert verdicts[(middle.feature, "seq_b")] == "current"

    def test_an_entry_outside_the_change_is_not_reached(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        _ = self._chain(ds)

        reached = reached_by(ds, [("", "seq_b")], "tags")

        assert set(reached["sequence"]) == {"seq_b"}

    def test_a_run_that_reads_two_reached_runs_is_listed_once(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        upstream, middle, _last = self._chain(ds)
        both: Inputs[Result[str] | TrackInput] = Inputs(
            (
                Result(feature=upstream.feature, run_id=upstream.run_id),
                Result(feature=middle.feature, run_id=middle.run_id),
            )
        )
        joined = run_feature(ds, FeatureInputReader(both))

        reached = reached_by(ds, [("", "seq_a")], "tags")

        keys = list(
            zip(reached["name"], reached["run_id"], reached["sequence"], strict=True)
        )
        assert len(keys) == len(set(keys))
        assert (joined.feature, joined.run_id, "seq_a") in keys

    def test_a_run_that_declares_the_root_is_listed_once_as_direct(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        upstream, _middle, _last = self._chain(ds)
        reading = run_feature(ds, TagReader(inputs=_read(upstream)))

        reached = reached_by(ds, [("", "seq_a")], "tags")

        rows = reached[reached["run_id"] == reading.run_id]
        assert list(rows["via"]) == ["direct"]

    def test_a_cycle_among_the_pins_ends_the_walk(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        upstream, middle, _last = self._chain(ds)
        root = feature_run_root(ds, upstream.feature, str(upstream.run_id))
        write_run_params(
            root,
            {
                "_inputs": [{"feature": middle.feature, "run_id": middle.run_id}],
                "_resolved": [
                    {
                        "where": "inputs[0]",
                        "feature": middle.feature,
                        "run_id": middle.run_id,
                    }
                ],
            },
        )

        reached = reached_by(ds, [("", "seq_a")], "tags")

        assert len(reached) == 3

    def test_a_downstream_run_without_a_pin_is_not_reached(
        self, scenario_dataset: Dataset
    ) -> None:
        ds = scenario_dataset
        upstream, middle, _last = self._chain(ds)
        root = feature_run_root(ds, middle.feature, str(middle.run_id))
        write_run_params(root, {"_inputs": [{"feature": upstream.feature}]})

        reached = reached_by(ds, [("", "seq_a")], "tags")

        assert list(reached["name"].unique()) == [upstream.feature]
