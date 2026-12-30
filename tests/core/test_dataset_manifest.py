"""The manifest format on its own: schema, migration, round trip, serialization.

These exercise ``mosaic.core.manifest`` with no ``Dataset`` anywhere, which is
the point of the module existing separately. The load-bearing claims are that
reading never writes, that retiring a field destroys nothing, and that roots and
sources are validated in opposite directions.
"""

from __future__ import annotations

import json
import multiprocessing
from multiprocessing.synchronize import Barrier
from pathlib import Path
from typing import get_args

import re

import pytest
import yaml
from pydantic import ValidationError

from mosaic.core.dataset import open_dataset
from mosaic.core.json_value import JsonValue
from mosaic.core.manifest import (
    CAMERA_SOURCES_MANIFEST_VERSION,
    CLOCK_MANIFEST_VERSION,
    MANAGED_BY_KEY,
    DIVISION_MANIFEST_VERSION,
    GROUP_PATH_MANIFEST_VERSION,
    LINKS_MANIFEST_VERSION,
    MANIFEST_VERSION,
    NOTES_MAX_CHARS,
    SEQUENCE_PATH_MANIFEST_VERSION,
    SEVERAL_FOLDER_GROUP_MANIFEST_VERSION,
    SOURCE_TRACKS_MANIFEST_VERSION,
    TAGS_MAX_COUNT,
    UNDIVIDED_MANIFEST_VERSION,
    DatasetLink,
    DatasetManifest,
    DatasetTag,
    LabelsScanSource,
    ManifestVersionError,
    MediaDivision,
    MediaScanSource,
    ScanSources,
    TracksScanSource,
    backfill_roots,
    default_roots,
    legacy_tracking_roots,
    manifest_header,
    manifest_payload,
    manifest_text,
    migrate_to_current,
    new_manifest,
    overlapping_sources,
    read_manifest,
    resolve_manifest_path,
    validate_root_inside,
    write_manifest,
    written_manifest_version,
)
from mosaic.core.media.camera_sets import declared_camera_sets
from mosaic.core.pipeline.artifact_kinds import LINKED_KINDS, LinkedKind
from mosaic.core.pipeline.definitions.store import DEFINITIONS_ROOT
from mosaic.core.pipeline.tracking_roots import TRACKING_ROOT, TRACKING_ROOTS
from tests.helpers import make_dataset

# A version-1 manifest exactly as `new_dataset_manifest` used to write one,
# including the five fields version 2 no longer models.
V1_MANIFEST = """\
# ==========================================================
# DATASET MANIFEST (extensible YAML)
# ==========================================================
name: legacy-dataset
version: 0.1.0
uuid: 6b1f3f9e-3c2c-4c1b-9a2e-71f1c0c9a0d1
created_at: '2025-01-02T03:04:05+00:00'
index_format: group/sequence
format: yaml
roots:
  media_raw: media_raw
  tracks_raw: tracks_raw
  features: features
dataset_type: continuous
segment_duration: 1H
time_column: timestamp
meta:
  fps_default: 30.0
"""

RETIRED_KEYS = (
    "format",
    "index_format",
    "dataset_type",
    "segment_duration",
    "time_column",
)


def write_v1(tmp_path: Path) -> Path:
    path = tmp_path / "dataset.yaml"
    _ = path.write_text(V1_MANIFEST, encoding="utf-8")
    return path


class TestMigration:
    def test_a_version_1_file_reads_as_the_current_version(
        self, tmp_path: Path
    ) -> None:
        manifest = read_manifest(write_v1(tmp_path))
        assert manifest.manifest_version == UNDIVIDED_MANIFEST_VERSION
        assert manifest.migrated_from == 1
        assert manifest.name == "legacy-dataset"
        assert manifest.meta["fps_default"] == 30.0

    def test_reading_does_not_touch_the_file(self, tmp_path: Path) -> None:
        """A read-only mount must work, and looking must not rewrite.

        The whole migration is in memory. Version 2 reaches disk on the next
        save and not before, so a dataset nobody writes to stays readable by
        whatever wrote it.
        """
        path = write_v1(tmp_path)
        before = path.read_bytes()
        _ = read_manifest(path)
        assert path.read_bytes() == before

    def test_a_manifest_already_current_reports_no_migration(self) -> None:
        manifest = migrate_to_current({"manifest_version": MANIFEST_VERSION})
        assert manifest.migrated_from is None

    def test_a_newer_manifest_raises_rather_than_being_misread(self) -> None:
        with pytest.raises(ManifestVersionError, match="declares version 99"):
            _ = migrate_to_current({"manifest_version": 99})

    def test_a_missing_version_reads_as_1(self) -> None:
        assert migrate_to_current({"name": "x"}).migrated_from == 1

    def test_migration_backfills_the_roots_a_legacy_file_lacks(
        self, tmp_path: Path
    ) -> None:
        manifest = read_manifest(write_v1(tmp_path))
        backfilled = (
            "labels_raw",
            "frame_predictions",
            "selections",
            "cameras",
            "clocks",
            "arenas",
            DEFINITIONS_ROOT,
        )
        for key in (TRACKING_ROOT, *TRACKING_ROOTS, *backfilled):
            assert manifest.roots[key] == default_roots[key]
        assert manifest.roots["frame_predictions"] == "frame_predictions"
        assert manifest.roots["selections"] == "selections"
        assert manifest.roots["arenas"] == "arenas"
        assert manifest.roots["cameras"] == "cameras"

    def test_a_manifest_written_before_the_definitions_root_gains_it_in_memory(
        self, tmp_path: Path
    ) -> None:
        path = write_v1(tmp_path)
        before = path.read_bytes()

        manifest = read_manifest(path)

        assert manifest.roots[DEFINITIONS_ROOT] == DEFINITIONS_ROOT
        assert path.read_bytes() == before

    def test_the_default_roots_list_the_definitions_root(self) -> None:
        assert default_roots[DEFINITIONS_ROOT] == "feature_definitions"
        assert list(default_roots).index(DEFINITIONS_ROOT) == (
            list(default_roots).index("arenas") + 1
        )

    def test_a_declared_legacy_root_is_never_repointed(self) -> None:
        manifest = migrate_to_current({"roots": {"trex": "tracks_raw/trex"}})
        assert manifest.roots["trex"] == "tracks_raw/trex"
        assert legacy_tracking_roots(manifest.roots) == {"trex": "tracks_raw/trex"}


class TestRetirementDestroysNothing:
    def test_every_retired_key_survives_a_round_trip(self, tmp_path: Path) -> None:
        path = write_v1(tmp_path)
        write_manifest(path, read_manifest(path))
        written = yaml.safe_load(path.read_text(encoding="utf-8"))
        for key in RETIRED_KEYS:
            assert key in written, f"{key} was destroyed by the round trip"
        assert written["dataset_type"] == "continuous"
        assert written["index_format"] == "group/sequence"

    def test_an_unknown_key_survives_and_lands_after_the_modeled_ones(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "dataset.yaml"
        _ = path.write_text("name: x\nweather: sunny\n", encoding="utf-8")
        manifest = read_manifest(path)
        assert manifest.preserved["weather"] == "sunny"
        write_manifest(path, manifest)
        keys = list(yaml.safe_load(path.read_text(encoding="utf-8")))
        assert keys.index("weather") > keys.index("roots")

    def test_identity_survives_a_round_trip(self, tmp_path: Path) -> None:
        path = write_v1(tmp_path)
        original = read_manifest(path)
        write_manifest(path, original)
        assert read_manifest(path).uuid == original.uuid
        assert read_manifest(path).created_at == original.created_at


class TestSerialization:
    def test_a_json_manifest_round_trips_without_a_stored_format(
        self, tmp_path: Path
    ) -> None:
        """The suffix chooses the writer, so nothing can disagree with the name.

        Version 1 stored a ``format`` field beside a file whose extension said
        the same thing, and the two could drift.
        """
        path = tmp_path / "dataset.json"
        write_manifest(path, new_manifest("as-json"))
        assert json.loads(path.read_text(encoding="utf-8"))["name"] == "as-json"
        assert read_manifest(path).name == "as-json"

    def test_yaml_comments_are_lost_but_notes_are_not(self, tmp_path: Path) -> None:
        """The documented trade-off, asserted rather than only described.

        A YAML dump cannot carry comments through, so the header is regenerated
        and a hand-typed comment does not survive. ``notes`` is the field that
        does, which is why the header points at it.
        """
        path = tmp_path / "dataset.yaml"
        _ = path.write_text(
            "# a comment somebody typed\nname: x\nnotes: prose that matters\n",
            encoding="utf-8",
        )
        write_manifest(path, read_manifest(path))
        text = path.read_text(encoding="utf-8")
        assert "a comment somebody typed" not in text
        assert "prose that matters" in text

    def test_multi_line_notes_are_written_as_a_block(self, tmp_path: Path) -> None:
        manifest = new_manifest("x")
        manifest.notes = "first line\nsecond line\n"
        assert "notes: |" in manifest_text(manifest)
        path = tmp_path / "dataset.yaml"
        write_manifest(path, manifest)
        assert read_manifest(path).notes == "first line\nsecond line\n"

    def test_empty_sections_are_omitted_rather_than_written_as_placeholders(
        self,
    ) -> None:
        text = manifest_text(new_manifest("bare"))
        for absent in ("sources:", "notes:", "tags:", "meta:"):
            assert absent not in text

    def test_the_header_is_regenerated_on_every_write(self, tmp_path: Path) -> None:
        path = tmp_path / "dataset.yaml"
        write_manifest(path, new_manifest("x"))
        assert "mosaic dataset manifest (v3)" in path.read_text(encoding="utf-8")

    def test_a_written_manifest_reads_back_identical(self, tmp_path: Path) -> None:
        manifest = new_manifest("full")
        manifest.notes = "some notes"
        manifest.tags = (
            DatasetTag(name="n", type="int", type_constraints={"min": 1}, value=4),
        )
        manifest.meta = {"fps_default": 25.0}
        manifest.sources = ScanSources(
            media=(MediaScanSource(id="a", path="/nas", extensions=(".mp4",)),),
            tracks=(TracksScanSource(id="b", path="/t", patterns=("*.npz",)),),
            labels=(LabelsScanSource(id="c", path="/l", files=("x.csv",)),),
        )
        path = tmp_path / "dataset.yaml"
        write_manifest(path, manifest)
        again = read_manifest(path)
        assert again.name == manifest.name
        assert again.notes == manifest.notes
        assert again.tags == manifest.tags
        assert again.meta == manifest.meta
        assert again.sources == manifest.sources

    def test_a_file_mode_source_writes_no_walk_knobs(self, tmp_path: Path) -> None:
        """Writing them would produce a file this code refuses to read back.

        The model rejects a source declaring both a file list and a discovery
        knob, so the serializer must not emit one.
        """
        manifest = new_manifest("x")
        manifest.sources = ScanSources(
            media=(MediaScanSource(id="imp", path="/nas", files=("a.mp4",)),)
        )
        path = tmp_path / "dataset.yaml"
        write_manifest(path, manifest)
        written = yaml.safe_load(path.read_text(encoding="utf-8"))
        source = written["sources"]["media"][0]
        assert source["files"] == ["a.mp4"]
        for absent in ("recursive", "extensions", "patterns"):
            assert absent not in source
        assert read_manifest(path).sources.media[0].files == ("a.mp4",)


class TestRootsAndSourcesAreValidatedInOppositeDirections:
    def test_a_root_may_not_leave_the_dataset(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="would resolve outside the dataset"):
            _ = validate_root_inside(tmp_path, "/somewhere/else", "media_raw")

    def test_an_inside_absolute_root_is_fine(self, tmp_path: Path) -> None:
        assert validate_root_inside(tmp_path, tmp_path / "m", "media") == tmp_path / "m"

    def test_a_source_is_expected_to_point_outside(self) -> None:
        """The rule roots obey does not apply to sources, deliberately.

        A source names storage elsewhere; that is what it is for. Its files are
        recorded by absolute abs_path into an index that stays inside, which is
        the whole arrangement that replaced an outside root.
        """
        source = MediaScanSource(id="nas", path="/Volumes/behavior-nas/cage_a")
        assert source.path == "/Volumes/behavior-nas/cage_a"

    def test_the_root_error_points_at_sources(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="declare a scan source"):
            _ = validate_root_inside(tmp_path, "/elsewhere", "media_raw")

    def test_backfill_fills_absent_keys_and_repoints_none(self) -> None:
        roots = backfill_roots({"trex": "tracks_raw/trex"})
        assert roots["trex"] == "tracks_raw/trex"
        assert roots[TRACKING_ROOT] == TRACKING_ROOT

    def test_the_default_roots_cannot_be_mutated_by_a_caller(self) -> None:
        """It is the template every new dataset starts from.

        A caller mutating it would repoint every dataset created afterwards in
        the same process, which is the kind of bug that shows up a week later in
        someone else's data.
        """
        with pytest.raises(TypeError):
            default_roots["media_raw"] = "elsewhere"  # pyright: ignore[reportIndexIssue]


class TestSourceSchema:
    def test_an_unknown_key_in_a_source_raises(self) -> None:
        with pytest.raises(ValueError, match="extension"):
            _ = MediaScanSource.model_validate(
                {"id": "a", "path": "/x", "extension": [".mp4"]}
            )

    def test_an_unknown_key_in_the_sources_block_raises(self) -> None:
        """``sources`` forbids one as each source under it does."""
        with pytest.raises(ValueError, match="tracks_raw"):
            _ = ScanSources.model_validate({"media": [], "tracks_raw": []})

    def test_an_unknown_key_at_the_top_level_does_not(self) -> None:
        assert migrate_to_current({"anything": 1}).preserved == {"anything": 1}

    @pytest.mark.parametrize("bad", ["", "-leading", "has space", "x" * 65, "a/b"])
    def test_a_source_id_is_a_token(self, bad: str) -> None:
        with pytest.raises(ValueError, match="source id"):
            _ = MediaScanSource(id=bad, path="/x")

    def test_a_file_list_and_a_walk_knob_cannot_both_be_declared(self) -> None:
        with pytest.raises(ValueError, match="do not apply"):
            _ = MediaScanSource(
                id="a", path="/x", files=("one.mp4",), extensions=(".mp4",)
            )

    def test_an_explicit_recursive_is_refused_beside_a_file_list(self) -> None:
        """Even at its default value, because the manifest would be lying.

        A recipe that says it recurses and then does not is worse than one that
        does not mention recursion at all.
        """
        with pytest.raises(ValueError, match="do not apply"):
            _ = MediaScanSource(id="a", path="/x", files=("one.mp4",), recursive=True)

    @pytest.mark.parametrize("bad", ["/absolute.mp4", "../escape.mp4", "  "])
    def test_a_listed_file_stays_under_the_source_path(self, bad: str) -> None:
        with pytest.raises(ValueError, match="source file"):
            _ = MediaScanSource(id="a", path="/x", files=(bad,))

    def test_a_file_listed_twice_raises(self) -> None:
        with pytest.raises(ValueError, match="listed twice"):
            _ = MediaScanSource(id="a", path="/x", files=("a.mp4", "a.mp4"))

    def test_extensions_are_normalized_to_lowercase_with_a_dot(self) -> None:
        source = MediaScanSource(id="a", path="/x", extensions=("MP4", ".AVI"))
        assert source.extensions == (".mp4", ".avi")

    def test_the_two_grouping_rules_are_mutually_exclusive(self) -> None:
        with pytest.raises(ValueError, match="exactly one can take effect"):
            _ = TracksScanSource(
                id="a",
                path="/x",
                multi_sequences_per_file=True,
                group_from="filename",
                group_pattern="^x",
            )

    def test_group_from_without_multi_sequences_raises(self) -> None:
        with pytest.raises(ValueError, match="use group_pattern instead"):
            _ = TracksScanSource(id="a", path="/x", group_from="filename")

    def test_two_sources_of_one_kind_may_not_share_an_id(self) -> None:
        with pytest.raises(ValueError, match="share the id"):
            _ = ScanSources(
                media=(
                    MediaScanSource(id="dup", path="/a"),
                    MediaScanSource(id="dup", path="/b"),
                )
            )

    def test_the_same_id_in_two_kinds_is_fine(self) -> None:
        sources = ScanSources(
            media=(MediaScanSource(id="nas", path="/a"),),
            tracks=(TracksScanSource(id="nas", path="/b"),),
        )
        assert sources.media[0].id == sources.tracks[0].id

    def test_mode_is_derived_from_whether_files_are_listed(self) -> None:
        assert MediaScanSource(id="a", path="/x").mode == "directory"
        assert MediaScanSource(id="a", path="/x", files=("y.mp4",)).mode == "files"


class TestSelect:
    def make(self) -> ScanSources:
        return ScanSources(
            media=(
                MediaScanSource(id="one", path="/a"),
                MediaScanSource(id="two", path="/b"),
            )
        )

    def test_no_restriction_returns_everything_declared(self) -> None:
        assert len(self.make().select("media")) == 2

    def test_only_restricts_without_reordering(self) -> None:
        selected = self.make().select("media", ["two"])
        assert [s.id for s in selected] == ["two"]

    def test_an_unknown_id_raises_and_lists_the_real_ones(self) -> None:
        with pytest.raises(KeyError, match="one"):
            _ = self.make().select("media", ["three"])

    def test_a_kind_with_nothing_declared_selects_nothing(self) -> None:
        assert self.make().select("labels") == ()


class TestOverlap:
    def resolve(self, path: str) -> Path:
        return Path(path)

    def test_two_directory_sources_may_not_nest(self) -> None:
        pair = overlapping_sources(
            [
                MediaScanSource(id="outer", path="/nas"),
                MediaScanSource(id="inner", path="/nas/clips"),
            ],
            self.resolve,
        )
        assert pair == ("outer", "inner")

    def test_disjoint_directory_sources_are_fine(self) -> None:
        assert (
            overlapping_sources(
                [
                    MediaScanSource(id="a", path="/nas/one"),
                    MediaScanSource(id="b", path="/nas/two"),
                ],
                self.resolve,
            )
            is None
        )

    def test_two_import_batches_under_one_directory_coexist(self) -> None:
        """The case selective import actually produces.

        Importing some of a folder's files, then some more, must not require a
        new directory or a merged declaration. Their claimed sets are exact and
        disjoint, so nothing is ambiguous.
        """
        assert (
            overlapping_sources(
                [
                    MediaScanSource(id="batch1", path="/nas", files=("a.mp4", "b.mp4")),
                    MediaScanSource(id="batch2", path="/nas", files=("c.mp4",)),
                ],
                self.resolve,
            )
            is None
        )

    def test_two_import_batches_claiming_one_file_are_refused(self) -> None:
        pair = overlapping_sources(
            [
                MediaScanSource(id="batch1", path="/nas", files=("a.mp4",)),
                MediaScanSource(id="batch2", path="/nas", files=("a.mp4",)),
            ],
            self.resolve,
        )
        assert pair == ("batch1", "batch2")

    def test_a_file_source_inside_a_directory_source_is_refused(self) -> None:
        pair = overlapping_sources(
            [
                MediaScanSource(id="walked", path="/nas"),
                MediaScanSource(id="picked", path="/nas/sub", files=("a.mp4",)),
            ],
            self.resolve,
        )
        assert pair == ("walked", "picked")

    def test_a_walk_decides_two_directory_sources(self) -> None:
        sources = [
            MediaScanSource(id="outer", path="/nas"),
            MediaScanSource(id="inner", path="/nas/clips"),
        ]

        assert (
            overlapping_sources(sources, self.resolve, walk=lambda a, b: False) is None
        )
        assert overlapping_sources(sources, self.resolve, walk=lambda a, b: True) == (
            "outer",
            "inner",
        )
        assert overlapping_sources(sources, self.resolve, walk=lambda a, b: None) == (
            "outer",
            "inner",
        )

    def test_a_walk_does_not_decide_a_file_source(self) -> None:
        pair = overlapping_sources(
            [
                MediaScanSource(id="walked", path="/nas"),
                MediaScanSource(id="picked", path="/nas/sub", files=("a.mp4",)),
            ],
            self.resolve,
            walk=lambda a, b: False,
        )
        assert pair == ("walked", "picked")


class TestTags:
    def test_an_unknown_key_in_a_tag_raises(self) -> None:
        """A tag is a typed contract, and an unknown key drops a constraint."""
        with pytest.raises(ValueError, match="constraints"):
            _ = DatasetTag.model_validate(
                {"name": "cohort", "type": "label", "constraints": {"options": []}}
            )

    def test_a_tag_round_trips_with_everything_it_declares(
        self, tmp_path: Path
    ) -> None:
        tag = DatasetTag(
            name="cohort",
            type="categorical",
            type_constraints={"options": ["spring", "fall"]},
            value="spring",
            description="Which cohort",
            display_order=3,
        )
        manifest = new_manifest("x")
        manifest.tags = (tag,)
        path = tmp_path / "dataset.yaml"
        write_manifest(path, manifest)
        assert read_manifest(path).tags == (tag,)

    def test_a_label_tag_writes_no_value(self, tmp_path: Path) -> None:
        manifest = new_manifest("x")
        manifest.tags = (DatasetTag(name="pilot", type="label"),)
        path = tmp_path / "dataset.yaml"
        write_manifest(path, manifest)
        written = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert "value" not in written["tags"][0]

    @pytest.mark.parametrize(
        ("type_", "value"), [("bool", False), ("int", 0), ("text", "")]
    )
    def test_a_falsy_value_is_still_written(
        self, tmp_path: Path, type_: str, value: object
    ) -> None:
        """A False, a 0 and an empty string are values, not absences.

        Testing the type rather than the truthiness of the value is what keeps
        them from being written as though nothing was set.
        """
        manifest = new_manifest("x")
        manifest.tags = (
            DatasetTag.model_validate({"name": "t", "type": type_, "value": value}),
        )
        path = tmp_path / "dataset.yaml"
        write_manifest(path, manifest)
        assert read_manifest(path).tags[0].value == value

    def test_tags_are_written_by_display_order_then_name(self) -> None:
        manifest = new_manifest("x")
        manifest.tags = (
            DatasetTag(name="zulu", type="label", display_order=0),
            DatasetTag(name="alpha", type="label", display_order=1),
            DatasetTag(name="bravo", type="label", display_order=0),
        )
        assert [t.name for t in manifest.ordered_tags()] == ["bravo", "zulu", "alpha"]

    def test_a_value_outside_its_constraints_is_refused(self) -> None:
        with pytest.raises(ValueError, match="above max"):
            _ = DatasetTag(
                name="n", type="int", type_constraints={"min": 1, "max": 5}, value=9
            )

    def test_the_error_names_the_tag(self) -> None:
        with pytest.raises(ValueError, match="tag 'n'"):
            _ = DatasetTag(name="n", type="label", value="something")

    def test_two_tags_differing_only_by_case_are_refused(self) -> None:
        with pytest.raises(ValueError, match="differ only by case"):
            _ = DatasetManifest(
                tags=(
                    DatasetTag(name="Cohort", type="label"),
                    DatasetTag(name="cohort", type="label"),
                )
            )

    def test_lookup_is_case_insensitive(self) -> None:
        manifest = DatasetManifest(tags=(DatasetTag(name="Cohort", type="label"),))
        assert manifest.tag("COHORT") is not None
        assert manifest.tag("missing") is None

    def test_the_tag_count_is_capped(self) -> None:
        many = tuple(
            DatasetTag(name=f"t{i}", type="label") for i in range(TAGS_MAX_COUNT + 1)
        )
        with pytest.raises(ValueError, match="over the 200 limit"):
            _ = DatasetManifest(tags=many)


class TestNotes:
    def test_notes_over_the_limit_are_refused_on_construction(self) -> None:
        with pytest.raises(ValueError, match="over the"):
            _ = DatasetManifest(notes="x" * (NOTES_MAX_CHARS + 1))

    def test_notes_at_the_limit_are_accepted(self) -> None:
        assert (
            len(DatasetManifest(notes="x" * NOTES_MAX_CHARS).notes) == NOTES_MAX_CHARS
        )


class TestARefusedSetterLeavesTheManifest:
    """A setter checks the manifest it would make before adopting it.

    A refused value that stayed in memory would reach the file at the next save,
    and the dataset would then refuse to open.
    """

    def test_refused_notes_are_not_saved(self, tmp_path: Path) -> None:
        ds = make_dataset(tmp_path / "ds")
        ds.set_notes("kept")
        with pytest.raises(ValueError, match="over the"):
            ds.set_notes("x" * (NOTES_MAX_CHARS + 1))

        ds.save()

        assert ds.notes == "kept"
        assert open_dataset(ds.manifest_path).notes == "kept"

    def test_a_refused_tag_is_not_saved(self, tmp_path: Path) -> None:
        ds = make_dataset(tmp_path / "ds")
        for number in range(TAGS_MAX_COUNT):
            ds.define_tag(DatasetTag(name=f"t{number}", type="label"), save=False)
        ds.save()
        with pytest.raises(ValueError, match="over the"):
            ds.define_tag(DatasetTag(name="one-more", type="label"))

        ds.save()

        assert len(ds.tags) == TAGS_MAX_COUNT
        assert len(open_dataset(ds.manifest_path).tags) == TAGS_MAX_COUNT


class TestManagedBy:
    def test_an_absent_key_is_not_managed(self) -> None:
        manifest = DatasetManifest()
        assert manifest.managed_by is None
        assert not manifest.is_managed

    def test_the_key_is_read_without_a_version_bump_and_survives_a_round_trip(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "dataset.yaml"
        _ = path.write_text(
            f"name: x\nmanifest_version: {MANIFEST_VERSION}\n"
            f"{MANAGED_BY_KEY}: mosaic-api\n",
            encoding="utf-8",
        )
        manifest = read_manifest(path)
        assert manifest.managed_by == "mosaic-api"
        assert manifest.is_managed
        write_manifest(path, manifest)
        assert yaml.safe_load(path.read_text(encoding="utf-8"))[MANAGED_BY_KEY] == (
            "mosaic-api"
        )

    @pytest.mark.parametrize("value", [None, "", {}])
    def test_an_empty_value_is_not_managed(self, value: object) -> None:
        manifest = DatasetManifest.model_validate({MANAGED_BY_KEY: value})
        assert not manifest.is_managed


class TestResolveManifestPath:
    def test_a_directory_is_probed_for_the_known_names(self, tmp_path: Path) -> None:
        target = tmp_path / "dataset.yml"
        _ = target.write_text("name: x\n", encoding="utf-8")
        assert resolve_manifest_path(tmp_path) == target

    def test_yaml_wins_over_yml_and_json(self, tmp_path: Path) -> None:
        for name in ("dataset.json", "dataset.yml", "dataset.yaml"):
            _ = (tmp_path / name).write_text("name: x\n", encoding="utf-8")
        assert resolve_manifest_path(tmp_path).name == "dataset.yaml"

    def test_an_empty_directory_says_so(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="No manifest found"):
            _ = resolve_manifest_path(tmp_path)

    def test_a_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            _ = resolve_manifest_path(tmp_path / "nope.yaml")

    def test_an_empty_manifest_file_reads_as_defaults(self, tmp_path: Path) -> None:
        path = tmp_path / "dataset.yaml"
        _ = path.write_text("", encoding="utf-8")
        assert read_manifest(path).name == "unnamed"

    def test_a_manifest_that_is_not_a_mapping_says_so(self, tmp_path: Path) -> None:
        path = tmp_path / "dataset.yaml"
        _ = path.write_text("- one\n- two\n", encoding="utf-8")
        with pytest.raises(ValueError, match="not a mapping"):
            _ = read_manifest(path)


class TestContinuousGroups:
    """The declaration that a group's sequences divide one recording."""

    def test_absent_means_every_group_is_independent(self, tmp_path: Path) -> None:
        """The default has to be the discrete dataset, which is every dataset."""
        path = tmp_path / "dataset.yaml"
        _ = path.write_text("manifest_version: 2\nname: d\n", encoding="utf-8")
        manifest = read_manifest(path)
        assert manifest.continuous_groups == ()
        assert not manifest.is_continuous_group("anything")

    def test_it_survives_a_round_trip(self, tmp_path: Path) -> None:
        path = tmp_path / "dataset.yaml"
        _ = path.write_text("manifest_version: 2\nname: d\n", encoding="utf-8")
        manifest = read_manifest(path).model_copy(
            update={"continuous_groups": ("trialA", "trialB")}
        )
        write_manifest(path, manifest)
        back = read_manifest(path)
        assert back.continuous_groups == ("trialA", "trialB")
        assert back.is_continuous_group("trialA")
        assert not back.is_continuous_group("trialC")

    def test_adding_it_did_not_move_the_manifest_version(self) -> None:
        """Additive and optional, so an older file reads unchanged.

        A version bump would make every existing manifest a migration, for a key
        none of them carry.
        """
        assert DatasetManifest().manifest_version == UNDIVIDED_MANIFEST_VERSION
        assert DatasetManifest().continuous_groups == ()

    def test_the_empty_group_cannot_be_continuous(self) -> None:
        """A continuous group *is* the recording, so it has to be named."""
        with pytest.raises(ValidationError, match="empty group"):
            _ = DatasetManifest(continuous_groups=("",))

    def test_a_group_is_not_declared_twice(self) -> None:
        with pytest.raises(ValidationError, match="more than once"):
            _ = DatasetManifest(continuous_groups=("g", "g"))

    def test_a_manifest_declaring_a_joined_name_still_loads(
        self, tmp_path: Path
    ) -> None:
        """A name is refused where it is declared. A read accepts it."""
        path = tmp_path / "dataset.yaml"
        _ = path.write_text(
            "manifest_version: 2\nname: d\ncontinuous_groups: [a__b]\n",
            encoding="utf-8",
        )

        assert read_manifest(path).continuous_groups == ("a__b",)


class TestSplits:
    """The role each group has in a held-out protocol."""

    def test_absent_means_no_group_has_a_role(self, tmp_path: Path) -> None:
        path = tmp_path / "dataset.yaml"
        _ = path.write_text(
            f"manifest_version: {MANIFEST_VERSION}\nname: d\n", encoding="utf-8"
        )
        manifest = read_manifest(path)
        assert manifest.splits == {}
        assert "splits" not in manifest_payload(manifest)

    def test_it_survives_a_round_trip_in_a_stable_order(self, tmp_path: Path) -> None:
        path = tmp_path / "dataset.yaml"
        _ = path.write_text(
            f"manifest_version: {MANIFEST_VERSION}\nname: d\n", encoding="utf-8"
        )
        manifest = read_manifest(path).model_copy(
            update={"splits": {"zeta": "test", "alpha": "train", "mid": "sealed"}}
        )
        write_manifest(path, manifest)
        assert read_manifest(path).splits == manifest.splits
        written = manifest_payload(manifest)["splits"]
        assert isinstance(written, dict)
        assert list(written) == ["alpha", "mid", "zeta"]

    def test_the_manifest_header_documents_it(self) -> None:
        assert "splits" in manifest_header()

    def test_a_role_outside_the_closed_set_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="splits"):
            _ = DatasetManifest.model_validate({"splits": {"g": "validation"}})

    def test_the_empty_group_has_no_role(self) -> None:
        with pytest.raises(ValidationError, match="empty group"):
            _ = DatasetManifest(splits={"": "test"})

    def test_adding_it_did_not_move_the_manifest_version(self, tmp_path: Path) -> None:
        """A top-level key, so an older file reads unchanged and older code keeps it."""
        assert DatasetManifest().manifest_version == UNDIVIDED_MANIFEST_VERSION
        path = tmp_path / "dataset.yaml"
        _ = path.write_text(
            f"manifest_version: {UNDIVIDED_MANIFEST_VERSION}\nname: d\nsplits:\n  g: test\n",
            encoding="utf-8",
        )
        manifest = read_manifest(path)
        assert manifest.migrated_from is None
        assert manifest.splits == {"g": "test"}


class TestDivision:
    """A media source that divides each imgstore recording, and version 4."""

    def test_a_version_3_manifest_loads_and_writes_version_3(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "dataset.yaml"
        _ = path.write_text("manifest_version: 3\nname: d\n", encoding="utf-8")
        manifest = read_manifest(path)
        assert (manifest.manifest_version, manifest.migrated_from) == (3, None)
        write_manifest(path, manifest)
        assert yaml.safe_load(path.read_text())["manifest_version"] == 3
        assert "(v3)" in path.read_text()

    def test_a_source_that_divides_writes_version_4_and_round_trips(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "dataset.yaml"
        source = MediaScanSource(
            id="stores",
            path="/data/stores",
            division=MediaDivision(frames=60000, identity="camera", name="cam7"),
        )
        manifest = DatasetManifest(sources=ScanSources(media=(source,)))
        write_manifest(path, manifest)
        written = yaml.safe_load(path.read_text())
        assert written["manifest_version"] == DIVISION_MANIFEST_VERSION == 4
        assert written["sources"]["media"][0]["division"] == {
            "frames": 60000,
            "identity": "camera",
            "name": "cam7",
        }
        back = read_manifest(path)
        assert back.sources.media == (source,)
        assert back.manifest_version == 4

    def test_a_source_without_division_writes_no_division_key(self) -> None:
        source = MediaScanSource(id="v", path="/data/v")
        assert "division" not in source.model_dump()
        manifest = DatasetManifest(sources=ScanSources(media=(source,)))
        payload = manifest_payload(manifest)
        assert payload["manifest_version"] == 3
        assert "division" not in yaml.safe_dump(payload)

    def test_a_raised_version_survives_a_round_trip(self, tmp_path: Path) -> None:
        """A dataset whose media index holds division rows stays at 4."""
        path = tmp_path / "dataset.yaml"
        manifest = DatasetManifest(manifest_version=DIVISION_MANIFEST_VERSION)
        write_manifest(path, manifest)
        assert read_manifest(path).manifest_version == 4

    def test_a_source_grouping_by_path_writes_version_5_and_round_trips(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "dataset.yaml"
        source = TracksScanSource(
            id="d", path="/data/d", group_path_pattern=r"Behavior_data/([^/]+)/"
        )
        write_manifest(path, DatasetManifest(sources=ScanSources(tracks=(source,))))
        written = yaml.safe_load(path.read_text())
        assert written["manifest_version"] == GROUP_PATH_MANIFEST_VERSION == 5
        assert (
            written["sources"]["tracks"][0]["group_path_pattern"]
            == r"Behavior_data/([^/]+)/"
        )
        back = read_manifest(path)
        assert back.sources.tracks == (source,)
        assert back.manifest_version == 5

    def test_a_source_without_a_path_pattern_stays_below_version_5(self) -> None:
        source = TracksScanSource(id="d", path="/data/d", group_pattern="^(a)_")
        payload = manifest_payload(
            DatasetManifest(sources=ScanSources(tracks=(source,)))
        )
        assert payload["manifest_version"] == 3
        assert "group_path_pattern" not in yaml.safe_dump(payload)

    def test_a_dividing_dataset_with_a_path_pattern_writes_version_5(self) -> None:
        manifest = DatasetManifest(
            sources=ScanSources(
                media=(
                    MediaScanSource(
                        id="m", path="/m", division=MediaDivision(frames=600)
                    ),
                ),
                tracks=(
                    TracksScanSource(id="t", path="/t", group_path_pattern="([^/]+)/"),
                ),
            )
        )
        assert manifest_payload(manifest)["manifest_version"] == 5

    def test_version_5_under_version_4_code_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import mosaic.core.manifest as manifest_module

        path = tmp_path / "dataset.yaml"
        _ = path.write_text("manifest_version: 5\nname: d\n", encoding="utf-8")
        monkeypatch.setattr(manifest_module, "MANIFEST_VERSION", 4)
        with pytest.raises(ManifestVersionError, match="declares version 5"):
            _ = read_manifest(path)

    def test_version_4_under_version_3_code_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import mosaic.core.manifest as manifest_module

        path = tmp_path / "dataset.yaml"
        _ = path.write_text("manifest_version: 4\nname: d\n", encoding="utf-8")
        monkeypatch.setattr(manifest_module, "MANIFEST_VERSION", 3)
        with pytest.raises(ManifestVersionError, match="declares version 4"):
            _ = read_manifest(path)

    def test_version_6_under_version_5_code_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import mosaic.core.manifest as manifest_module

        path = tmp_path / "dataset.yaml"
        _ = path.write_text("manifest_version: 6\nname: d\n", encoding="utf-8")
        monkeypatch.setattr(manifest_module, "MANIFEST_VERSION", 5)
        with pytest.raises(ManifestVersionError, match="declares version 6"):
            _ = read_manifest(path)

    @pytest.mark.parametrize(
        ("division", "fragment"),
        [
            ({"frames": 0}, "greater than 0"),
            ({"frames": 600, "identity": "tank"}, "identity"),
            ({"frames": 600, "name": "a__b"}, "contains '__'"),
            ({"frames": 600, "name": "a:b"}, "contains ':'"),
            ({"frames": 600, "name": "a/b"}, "a/b"),
            ({"frames": 600, "name": " "}, "is empty"),
            ({"frames": 600, "seconds": 3600}, "seconds"),
        ],
    )
    def test_a_division_that_names_no_rule_is_refused(
        self, division: dict[str, object], fragment: str
    ) -> None:
        with pytest.raises(ValidationError, match=fragment):
            _ = MediaScanSource.model_validate(
                {"id": "s", "path": "/s", "division": division}
            )


class TestGroupFromSeveralFolders:
    """A group pattern with several captures, and version 8."""

    def test_a_pattern_with_two_captures_writes_version_8(self) -> None:
        source = TracksScanSource(
            id="d", path="/data/d", group_path_pattern=r"^([^/]+)/([^/]+)/"
        )
        manifest = DatasetManifest(sources=ScanSources(tracks=(source,)))
        assert (
            manifest_payload(manifest)["manifest_version"]
            == SEVERAL_FOLDER_GROUP_MANIFEST_VERSION
            == 8
        )

    def test_it_outranks_a_sequence_pattern_and_a_link(self) -> None:
        manifest = DatasetManifest(
            links=(DatasetLink(id="src", path="../source"),),
            sources=ScanSources(
                tracks=(
                    TracksScanSource(
                        id="d",
                        path="/data/d",
                        group_path_pattern=r"^([^/]+)/([^/]+)/",
                        sequence_path_pattern=r"/(day[^/]+)/",
                    ),
                )
            ),
        )
        assert manifest_payload(manifest)["manifest_version"] == 8

    def test_a_pattern_with_one_capture_stays_at_version_5(self) -> None:
        source = TracksScanSource(
            id="d", path="/data/d", group_path_pattern=r"^([^/]+)/(?:x)/"
        )
        manifest = DatasetManifest(sources=ScanSources(tracks=(source,)))
        assert manifest_payload(manifest)["manifest_version"] == 5

    @staticmethod
    def _declared(
        version: int, pattern: str, kind: str = "tracks"
    ) -> dict[str, JsonValue]:
        payload = manifest_payload(
            DatasetManifest(
                sources=ScanSources(
                    tracks=(
                        TracksScanSource(
                            id="d", path="/data/d", group_path_pattern=r"^([^/]+)/"
                        ),
                    )
                )
            )
        )
        sources = payload["sources"]
        assert isinstance(sources, dict)
        listed = sources[kind]
        assert isinstance(listed, list)
        entry = listed[0]
        assert isinstance(entry, dict)
        entry["group_path_pattern"] = pattern
        payload["manifest_version"] = version
        return payload

    @pytest.mark.parametrize("version", [5, 6, 7])
    def test_an_older_manifest_with_two_captures_is_refused_not_renamed(
        self, version: int
    ) -> None:
        declared = self._declared(version, r"^(N\d+)/(wt|mut)/")
        with pytest.raises(ValueError, match=r"source 'd'.*non-capturing"):
            _ = migrate_to_current(declared)

    def test_an_older_manifest_with_one_capture_group_is_read_as_before(self) -> None:
        declared = self._declared(7, r"^(N\d+)/(?:wt|mut)/")
        manifest = migrate_to_current(declared)
        assert manifest.migrated_from is None

    def test_a_version_8_manifest_with_two_captures_is_read(self) -> None:
        declared = self._declared(8, r"^(N\d+)/(wt|mut)/")
        assert migrate_to_current(declared).manifest_version == 8

    def test_version_8_under_version_7_code_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import mosaic.core.manifest as manifest_module

        path = tmp_path / "dataset.yaml"
        _ = path.write_text("manifest_version: 8\nname: d\n", encoding="utf-8")
        monkeypatch.setattr(manifest_module, "MANIFEST_VERSION", 7)
        with pytest.raises(ManifestVersionError, match="declares version 8"):
            _ = read_manifest(path)


class TestSequencePath:
    """A source that names its sequences from the path, and version 7."""

    def test_a_source_with_the_field_writes_version_7_and_round_trips(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "dataset.yaml"
        source = TracksScanSource(
            id="d", path="/data/d", sequence_path_pattern=r"^([^/]+)/(day[^/]+)/"
        )
        write_manifest(path, DatasetManifest(sources=ScanSources(tracks=(source,))))
        written = yaml.safe_load(path.read_text())
        assert written["manifest_version"] == SEQUENCE_PATH_MANIFEST_VERSION == 7
        assert (
            written["sources"]["tracks"][0]["sequence_path_pattern"]
            == r"^([^/]+)/(day[^/]+)/"
        )
        back = read_manifest(path)
        assert back.sources.tracks == (source,)
        assert back.manifest_version == 7

    def test_a_labels_source_with_the_field_writes_version_7(self) -> None:
        source = LabelsScanSource(id="l", path="/l", sequence_path_pattern=r"^([^/]+)/")
        manifest = DatasetManifest(sources=ScanSources(labels=(source,)))
        assert manifest_payload(manifest)["manifest_version"] == 7

    def test_a_source_without_the_field_stays_below_version_7(self) -> None:
        source = TracksScanSource(id="d", path="/data/d", group_path_pattern="^(a)/")
        payload = manifest_payload(
            DatasetManifest(sources=ScanSources(tracks=(source,)))
        )
        assert payload["manifest_version"] == 5
        assert "sequence_path_pattern" not in yaml.safe_dump(payload)

    def test_a_link_without_the_field_still_writes_version_6(self) -> None:
        manifest = DatasetManifest(
            links=(DatasetLink(id="src", path="../source"),),
            sources=ScanSources(tracks=(TracksScanSource(id="t", path="/t"),)),
        )
        assert manifest_payload(manifest)["manifest_version"] == 6

    def test_a_link_beside_a_source_with_the_field_writes_version_7(self) -> None:
        manifest = DatasetManifest(
            links=(DatasetLink(id="src", path="../source"),),
            sources=ScanSources(
                tracks=(
                    TracksScanSource(
                        id="t", path="/t", sequence_path_pattern=r"^([^/]+)/"
                    ),
                )
            ),
        )
        assert manifest_payload(manifest)["manifest_version"] == 7

    def test_version_7_under_version_6_code_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import mosaic.core.manifest as manifest_module

        path = tmp_path / "dataset.yaml"
        _ = path.write_text("manifest_version: 7\nname: d\n", encoding="utf-8")
        monkeypatch.setattr(manifest_module, "MANIFEST_VERSION", 6)
        with pytest.raises(ManifestVersionError, match="declares version 7"):
            _ = read_manifest(path)

    def test_a_version_6_manifest_reads(self, tmp_path: Path) -> None:
        path = tmp_path / "dataset.yaml"
        _ = path.write_text(
            "manifest_version: 6\nname: d\nlinks:\n- id: src\n  path: ../s\n",
            encoding="utf-8",
        )
        manifest = read_manifest(path)
        assert manifest.manifest_version == 6
        assert manifest.migrated_from is None

    @pytest.mark.parametrize(
        ("source", "fragment"),
        [
            ({"sequence_path_pattern": "(unclosed"}, "not a regular expression"),
            ({"sequence_path_pattern": "^day"}, "no capture group"),
            (
                {
                    "sequence_path_pattern": "^([^/]+)/",
                    "multi_sequences_per_file": True,
                },
                "multi_sequences_per_file",
            ),
        ],
    )
    def test_a_pattern_that_names_no_sequence_is_refused_naming_the_field(
        self, source: dict[str, object], fragment: str
    ) -> None:
        with pytest.raises(ValidationError, match=fragment) as caught:
            _ = TracksScanSource.model_validate({"id": "s", "path": "/s", **source})
        assert "sequence_path_pattern" in str(caught.value)

    def test_a_series_source_refuses_it(self) -> None:
        with pytest.raises(ValidationError, match="sequence_path_pattern"):
            _ = LabelsScanSource.model_validate(
                {
                    "id": "s",
                    "path": "/s",
                    "series": "keypoints",
                    "sequence_path_pattern": "^([^/]+)/",
                }
            )


V5_LIBRARIES_MANIFEST = """\
manifest_version: 5
name: project
libraries:
- id: group
  path: ../libraries/7
  uuid: 6b1f3f9e-3c2c-4c1b-9a2e-71f1c0c9a0d1
  added_at: '2026-01-02T03:04:05+00:00'
"""


class TestLinks:
    """The ``links`` key, the kinds each link provides, and version 6."""

    def test_a_version_5_libraries_block_loads_as_models_only_links(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "dataset.yaml"
        _ = path.write_text(V5_LIBRARIES_MANIFEST, encoding="utf-8")
        before = path.read_bytes()

        manifest = read_manifest(path)

        assert manifest.links == (
            DatasetLink(
                id="group",
                path="../libraries/7",
                uuid="6b1f3f9e-3c2c-4c1b-9a2e-71f1c0c9a0d1",
                added_at="2026-01-02T03:04:05+00:00",
                provides=("models",),
            ),
        )
        assert "libraries" not in manifest.preserved
        assert path.read_bytes() == before, "reading never writes"

    def test_saving_a_migrated_manifest_writes_links_at_version_6(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "dataset.yaml"
        _ = path.write_text(V5_LIBRARIES_MANIFEST, encoding="utf-8")

        write_manifest(path, read_manifest(path))

        written = yaml.safe_load(path.read_text())
        assert written["manifest_version"] == LINKS_MANIFEST_VERSION == 6
        assert "libraries" not in written
        assert written["links"] == [
            {
                "id": "group",
                "path": "../libraries/7",
                "uuid": "6b1f3f9e-3c2c-4c1b-9a2e-71f1c0c9a0d1",
                "added_at": "2026-01-02T03:04:05+00:00",
                "provides": ["models"],
            }
        ]
        assert "(v6)" in path.read_text()

    def test_a_libraries_key_at_version_6_is_preserved_and_not_followed(self) -> None:
        libraries: list[JsonValue] = [{"id": "group", "path": "../libraries/7"}]
        manifest = migrate_to_current(
            {"manifest_version": 6, "name": "d", "libraries": libraries}
        )

        assert manifest.links == ()
        assert manifest.preserved["libraries"] == libraries
        assert manifest_payload(manifest)["libraries"] == libraries

    def test_a_version_6_link_without_provides_provides_every_kind(self) -> None:
        manifest = migrate_to_current(
            {"manifest_version": 6, "links": [{"id": "src", "path": "../source"}]}
        )

        assert manifest.links[0].provides == LINKED_KINDS

    def test_every_link_writes_provides_in_the_declared_order(self) -> None:
        link = DatasetLink(id="src", path="../source", provides=("tracks", "models"))
        manifest = DatasetManifest(links=(link,))

        payload = manifest_payload(manifest)

        assert payload["links"] == [
            {"id": "src", "path": "../source", "provides": ["models", "tracks"]}
        ]
        assert (
            DatasetManifest(links=(DatasetLink(id="a", path="b"),)).links[0].provides
            == LINKED_KINDS
        )

    @pytest.mark.parametrize(
        ("manifest", "version"),
        [
            (DatasetManifest(), UNDIVIDED_MANIFEST_VERSION),
            (
                DatasetManifest(
                    sources=ScanSources(
                        media=(
                            MediaScanSource(
                                id="m", path="/m", division=MediaDivision(frames=600)
                            ),
                        )
                    )
                ),
                DIVISION_MANIFEST_VERSION,
            ),
            (
                DatasetManifest(
                    sources=ScanSources(
                        tracks=(
                            TracksScanSource(
                                id="t", path="/t", group_path_pattern="([^/]+)/"
                            ),
                        )
                    )
                ),
                GROUP_PATH_MANIFEST_VERSION,
            ),
        ],
    )
    def test_a_manifest_without_links_keeps_the_version_it_writes_today(
        self, manifest: DatasetManifest, version: int
    ) -> None:
        assert manifest_payload(manifest)["manifest_version"] == version
        assert "links" not in manifest_payload(manifest)

    def test_a_manifest_with_a_link_is_written_at_version_6(self) -> None:
        manifest = DatasetManifest(links=(DatasetLink(id="src", path="../source"),))

        assert manifest_payload(manifest)["manifest_version"] == 6

    def test_the_version_above_the_newest_is_refused(self) -> None:
        above = MANIFEST_VERSION + 1
        with pytest.raises(ManifestVersionError, match=f"declares version {above}"):
            _ = migrate_to_current({"manifest_version": above})

    def test_two_links_may_not_share_an_id(self) -> None:
        with pytest.raises(ValidationError, match="share the id 'src'"):
            _ = DatasetManifest(
                links=(
                    DatasetLink(id="src", path="../a"),
                    DatasetLink(id="src", path="../b"),
                )
            )

    @pytest.mark.parametrize(
        ("provides", "fragment"),
        [((), "at least one kind"), (("models", "models"), "more than once")],
    )
    def test_provides_names_each_kind_at_most_once_and_at_least_one(
        self, provides: tuple[str, ...], fragment: str
    ) -> None:
        with pytest.raises(ValidationError, match=fragment):
            _ = DatasetLink.model_validate(
                {"id": "src", "path": "../a", "provides": list(provides)}
            )

    def test_an_unknown_kind_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="provides"):
            _ = DatasetLink.model_validate(
                {"id": "src", "path": "../a", "provides": ["weights"]}
            )

    def test_the_linked_kinds_value_matches_the_literal(self) -> None:
        assert LINKED_KINDS == get_args(LinkedKind)

    def test_converted_labels_are_the_last_linked_kind(self) -> None:
        """A kind added later is appended, so the stored order of the others holds."""
        assert LINKED_KINDS[-1] == "labels"


def _declare_after(manifest_path: Path, start: Barrier) -> None:
    """Open the dataset, wait for the other process, and declare source tracks."""
    dataset = open_dataset(manifest_path)
    _ = start.wait(timeout=60)
    dataset.declare_source_tracks()


def _version_on_disk(path: Path) -> int:
    return read_manifest(path).manifest_version


def _rewrite_at(path: Path, version: int) -> None:
    """Write the manifest at *path* back at *version*, as a lost raise leaves it."""
    manifest = read_manifest(path)
    manifest.manifest_version = version
    write_manifest(path, manifest)


class TestSourceTracks:
    """The version of a dataset where a conversion leaves a table unstored."""

    def test_it_is_version_nine(self) -> None:
        assert SOURCE_TRACKS_MANIFEST_VERSION == 9

    def test_declaring_raises_the_version_on_disk(self, tmp_path: Path) -> None:
        dataset = make_dataset(tmp_path / "d")

        dataset.declare_source_tracks()

        text = dataset.manifest_path.read_text()
        assert yaml.safe_load(text)["manifest_version"] == 9
        assert "(v9)" in text
        assert dataset.manifest.manifest_version == 9

    def test_a_dataset_without_source_rows_keeps_its_bytes(
        self, tmp_path: Path
    ) -> None:
        path = make_dataset(tmp_path / "d").manifest_path
        before = path.read_bytes()

        open_dataset(path).save()

        assert path.read_bytes() == before

    def test_a_second_declaration_writes_nothing(self, tmp_path: Path) -> None:
        dataset = make_dataset(tmp_path / "d")
        dataset.declare_source_tracks()
        path = dataset.manifest_path
        before = (path.read_bytes(), path.stat().st_mtime_ns)

        open_dataset(path).declare_source_tracks()

        assert (path.read_bytes(), path.stat().st_mtime_ns) == before

    def test_a_lost_version_is_raised_again(self, tmp_path: Path) -> None:
        dataset = make_dataset(tmp_path / "d")
        dataset.declare_source_tracks()
        _rewrite_at(dataset.manifest_path, UNDIVIDED_MANIFEST_VERSION)

        dataset.declare_source_tracks()

        assert _version_on_disk(dataset.manifest_path) == 9

    def test_two_processes_that_declare_at_once_leave_one_manifest(
        self, tmp_path: Path
    ) -> None:
        dataset = make_dataset(tmp_path / "d")
        context = multiprocessing.get_context("spawn")
        start = context.Barrier(2)
        processes = [
            context.Process(target=_declare_after, args=(dataset.manifest_path, start))
            for _ in range(2)
        ]

        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=120)

        assert [process.exitcode for process in processes] == [0, 0]
        assert _version_on_disk(dataset.manifest_path) == 9
        assert open_dataset(dataset.manifest_path).name == dataset.name

    def test_notes_saved_from_an_older_object_keep_the_raised_version(
        self, tmp_path: Path
    ) -> None:
        path = make_dataset(tmp_path / "d").manifest_path
        older = open_dataset(path)
        open_dataset(path).declare_source_tracks()

        older.set_notes("seen before the raise")

        assert _version_on_disk(path) == 9
        assert read_manifest(path).notes == "seen before the raise"

    def test_a_link_added_and_removed_from_an_older_object_keeps_the_version(
        self, tmp_path: Path
    ) -> None:
        _ = make_dataset(tmp_path / "library")
        path = make_dataset(tmp_path / "project").manifest_path
        older = open_dataset(path)
        open_dataset(path).declare_source_tracks()

        _ = older.add_link(DatasetLink(id="group", path="../library"))
        assert _version_on_disk(path) == 9

        assert older.remove_link("group") is True
        assert _version_on_disk(path) == 9

    def test_below_the_new_version_an_older_object_writes_what_it_holds(
        self, tmp_path: Path
    ) -> None:
        path = make_dataset(tmp_path / "d").manifest_path
        older = open_dataset(path)
        _rewrite_at(path, DIVISION_MANIFEST_VERSION)

        older.save()

        assert _version_on_disk(path) == UNDIVIDED_MANIFEST_VERSION

    def test_saving_over_a_newer_manifest_is_refused(self, tmp_path: Path) -> None:
        path = make_dataset(tmp_path / "d").manifest_path
        older = open_dataset(path)
        above = f"manifest_version: {MANIFEST_VERSION + 1}\nname: future\n"
        _ = path.write_text(above, encoding="utf-8")

        with pytest.raises(ManifestVersionError):
            older.save()
        with pytest.raises(ManifestVersionError):
            older.declare_source_tracks()

        assert path.read_text(encoding="utf-8") == above

    @pytest.mark.parametrize(
        "content", [None, "name: [unclosed\n", "- a list\n"], ids=repr
    )
    def test_saving_over_an_absent_or_unparsable_manifest_writes_it(
        self, tmp_path: Path, content: str | None
    ) -> None:
        # Absolute roots, so that saving creates nothing under an absent manifest.
        dataset = make_dataset(tmp_path / "d", roots=["tracks"])
        path = dataset.manifest_path
        if content is None:
            path.unlink()
        else:
            _ = path.write_text(content, encoding="utf-8")

        dataset.save()

        assert _version_on_disk(path) == UNDIVIDED_MANIFEST_VERSION


_ENTRY_PATTERN = r"^(?P<group>[^/]+)/(?P<sequence>[^/]+)/(?P<camera>[^/]+)\.mp4$"
_CAMERA_SETS = (("21000001", "21000002"), ("cam-a", "cam-b", "cam-c"))
_CLOCK: dict[str, JsonValue] = {"kind": "timestamps"}


def _media_manifest(**fields: object) -> DatasetManifest:
    source = MediaScanSource.model_validate({"id": "m", "path": "/m", **fields})
    return DatasetManifest(sources=ScanSources(media=(source,)))


class TestCameraSources:
    """``entry_pattern`` and ``camera_sets`` of a media source, and their version."""

    def test_the_constant_is_below_the_newest_version(self) -> None:
        assert CAMERA_SOURCES_MANIFEST_VERSION < MANIFEST_VERSION

    def test_a_source_with_both_fields_round_trips(self, tmp_path: Path) -> None:
        path = tmp_path / "dataset.yaml"
        manifest = _media_manifest(
            entry_pattern=_ENTRY_PATTERN, camera_sets=_CAMERA_SETS
        )

        write_manifest(path, manifest)

        text = path.read_text()
        assert "'21000001'" in text
        written = yaml.safe_load(text)
        assert written["manifest_version"] == CAMERA_SOURCES_MANIFEST_VERSION
        entry = written["sources"]["media"][0]
        assert entry["entry_pattern"] == _ENTRY_PATTERN
        assert entry["camera_sets"] == [list(serials) for serials in _CAMERA_SETS]
        back = read_manifest(path)
        assert back.sources.media == manifest.sources.media
        assert back.sources.media[0].camera_sets == _CAMERA_SETS

    def test_both_fields_are_valid_beside_a_file_list(self, tmp_path: Path) -> None:
        path = tmp_path / "dataset.yaml"
        manifest = _media_manifest(
            files=("a.mp4",),
            entry_pattern=_ENTRY_PATTERN,
            camera_sets=_CAMERA_SETS,
        )

        write_manifest(path, manifest)

        assert read_manifest(path).sources.media == manifest.sources.media

    def test_a_source_without_them_writes_the_same_text(self) -> None:
        manifest = _media_manifest()

        text = manifest_text(manifest)

        assert text.split("=\n", 2)[-1] == (
            "manifest_version: 3\n"
            "name: unnamed\n"
            "version: '0.1'\n"
            "roots:\n"
            + "".join(f"  {key}: ''\n" for key in default_roots)
            + "sources:\n"
            "  media:\n"
            "    - id: m\n"
            "      path: /m\n"
            "      recursive: true\n"
            "      extensions:\n"
            "        - .mp4\n"
            "        - .avi\n"
            "      layout: stem\n"
            "      match_mode: exact\n"
        )
        dumped = manifest.sources.media[0].model_dump()
        assert "entry_pattern" not in dumped
        assert "camera_sets" not in dumped

    @pytest.mark.parametrize(
        "fields",
        [{"entry_pattern": _ENTRY_PATTERN}, {"camera_sets": _CAMERA_SETS}],
    )
    def test_each_field_alone_writes_the_new_version(
        self, fields: dict[str, object]
    ) -> None:
        manifest = _media_manifest(**fields)

        assert written_manifest_version(manifest) == CAMERA_SOURCES_MANIFEST_VERSION

    @pytest.mark.parametrize(
        "fields",
        [{"entry_pattern": _ENTRY_PATTERN}, {"camera_sets": _CAMERA_SETS}],
    )
    def test_it_outranks_every_older_reason_for_a_version(
        self, fields: dict[str, object]
    ) -> None:
        manifest = DatasetManifest(
            links=(DatasetLink(id="src", path="../source"),),
            sources=ScanSources(
                media=(
                    MediaScanSource.model_validate(
                        {
                            "id": "m",
                            "path": "/m",
                            "division": {"frames": 600},
                            **fields,
                        }
                    ),
                ),
                tracks=(
                    TracksScanSource(
                        id="t",
                        path="/t",
                        group_path_pattern=r"^([^/]+)/([^/]+)/",
                        sequence_path_pattern=r"/(day[^/]+)/",
                    ),
                ),
            ),
        )

        assert written_manifest_version(manifest) == CAMERA_SOURCES_MANIFEST_VERSION

    def test_older_code_refuses_the_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import mosaic.core.manifest as manifest_module

        path = tmp_path / "dataset.yaml"
        write_manifest(path, _media_manifest(camera_sets=_CAMERA_SETS))
        monkeypatch.setattr(
            manifest_module, "MANIFEST_VERSION", CAMERA_SOURCES_MANIFEST_VERSION - 1
        )
        with pytest.raises(
            ManifestVersionError,
            match=f"declares version {CAMERA_SOURCES_MANIFEST_VERSION}",
        ):
            _ = read_manifest(path)

    @pytest.mark.parametrize(
        ("fields", "fragment"),
        [
            ({"entry_pattern": "(unclosed"}, "not a regular expression"),
            ({"entry_pattern": r"^(?P<camera>.+)$"}, "no group named 'sequence'"),
            (
                {"entry_pattern": r"^(?P<cam>[^/]+)/(?P<sequence>.+)$"},
                r"named group\(s\) 'cam'",
            ),
            (
                {"entry_pattern": _ENTRY_PATTERN, "layout": "per_sequence"},
                "beside layout 'per_sequence'",
            ),
            ({"camera_sets": [["a"]]}, "at least two serials"),
            ({"camera_sets": [()]}, "at least two serials"),
            ({"camera_sets": [["a", ""]]}, "blank or padded"),
            ({"camera_sets": [["a", "  "]]}, "blank or padded"),
            ({"camera_sets": [["a", " b"]]}, "blank or padded"),
            ({"camera_sets": [["a", "a"]]}, "serial 'a' twice"),
            ({"camera_sets": [["a", "b"], ["a", "c"]]}, "'a' in two camera sets"),
        ],
    )
    def test_an_invalid_declaration_is_refused(
        self, fields: dict[str, object], fragment: str
    ) -> None:
        with pytest.raises(ValidationError, match=fragment):
            _ = _media_manifest(**fields)

    def test_a_serial_in_different_sets_of_two_sources_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="'a'.*'one'.*'two'"):
            _ = ScanSources(
                media=(
                    MediaScanSource(id="one", path="/1", camera_sets=(("a", "b"),)),
                    MediaScanSource(id="two", path="/2", camera_sets=(("a", "c"),)),
                )
            )

    def test_equal_sets_of_two_sources_are_accepted(self) -> None:
        sources = ScanSources(
            media=(
                MediaScanSource(id="one", path="/1", camera_sets=(("a", "b"),)),
                MediaScanSource(
                    id="two", path="/2", camera_sets=(("b", "a"), ("c", "d"))
                ),
            )
        )

        assert declared_camera_sets(sources.media) == (
            frozenset({"a", "b"}),
            frozenset({"c", "d"}),
        )

    def test_the_stem_layout_written_out_is_accepted(self) -> None:
        manifest = _media_manifest(entry_pattern=_ENTRY_PATTERN, layout="stem")

        assert manifest.sources.media[0].entry_pattern == _ENTRY_PATTERN

    def test_an_unquoted_serial_is_refused_not_converted(self, tmp_path: Path) -> None:
        path = tmp_path / "dataset.yaml"
        _ = path.write_text(
            f"manifest_version: {CAMERA_SOURCES_MANIFEST_VERSION}\n"
            "name: d\n"
            "sources:\n"
            "  media:\n"
            "  - id: m\n"
            "    path: /m\n"
            "    camera_sets:\n"
            "    - [21000001, '21000002']\n",
            encoding="utf-8",
        )

        with pytest.raises(ValidationError, match="valid string"):
            _ = read_manifest(path)

    @pytest.mark.parametrize(
        ("kind", "field"),
        [
            ("rate_offset", "offset_s"),
            ("frame_number_offset", "frame_number_offset"),
        ],
    )
    def test_an_unquoted_serial_as_a_clock_key_is_named(
        self, tmp_path: Path, kind: str, field: str
    ) -> None:
        path = tmp_path / "dataset.yaml"
        _ = path.write_text(
            f"manifest_version: {CLOCK_MANIFEST_VERSION}\n"
            "name: d\n"
            "sources:\n"
            "  media:\n"
            "  - id: m\n"
            "    path: /m\n"
            "    clock:\n"
            f"      kind: {kind}\n"
            f"      {field}: {{21000001: 5}}\n",
            encoding="utf-8",
        )

        with pytest.raises(ValueError) as refused:
            _ = read_manifest(path)

        assert str(refused.value) == (
            f"manifest {path}: sources.media.0.clock.{field}: "
            "the key 21000001 is not a string; quote it"
        )

    @pytest.mark.parametrize(
        ("text", "reason"),
        [
            ("1: a\n", "the key 1 is not a string; quote it"),
            ("meta: {a: [{true: 1}]}\n", "meta.a.0: the key True is not a string"),
            ("created_at: 2020-01-01\n", "created_at: a date is not a JSON value"),
            ("[1, 2]\n", "is a list, not a mapping"),
        ],
    )
    def test_a_document_that_json_cannot_hold_says_why(
        self, tmp_path: Path, text: str, reason: str
    ) -> None:
        path = tmp_path / "dataset.yaml"
        _ = path.write_text(text, encoding="utf-8")

        with pytest.raises(ValueError, match=re.escape(reason)):
            _ = read_manifest(path)


class TestMediaClock:
    """The ``clock`` declaration of a media source."""

    @pytest.mark.parametrize(
        "clock",
        [
            {"kind": "frame_number"},
            {"kind": "frame_number", "reader": "frametimes_npy"},
            {
                "kind": "frame_number_offset",
                "frame_number_offset": {"21000001": 79, "21000002": 0},
            },
            {"kind": "timestamps", "clock_id": "rig"},
            {
                "kind": "timestamps",
                "reader": "frametimes_npy",
                "offset_s": {"21000001": 0.25},
            },
            {"kind": "rate_offset", "offset_s": {"21000001": 0.0, "": -1.5}},
        ],
    )
    @pytest.mark.parametrize("files", [(), ("a.mp4",)])
    def test_each_kind_survives_a_write_and_a_read(
        self, tmp_path: Path, clock: dict[str, JsonValue], files: tuple[str, ...]
    ) -> None:
        path = tmp_path / "dataset.yaml"
        manifest = _media_manifest(clock=clock, files=files)

        write_manifest(path, manifest)

        assert yaml.safe_load(path.read_text())["sources"]["media"][0]["clock"] == clock
        assert read_manifest(path).sources.media == manifest.sources.media

    def test_each_map_is_written_sorted_by_camera(self) -> None:
        manifest = _media_manifest(
            clock={
                "kind": "frame_number_offset",
                "frame_number_offset": {"b": 1, "a": 2, "": 3},
                "offset_s": {"b": 1.0, "a": 2.0, "": 3.0},
            }
        )

        written = yaml.safe_load(manifest_text(manifest))

        clock = written["sources"]["media"][0]["clock"]
        assert list(clock["offset_s"]) == ["", "a", "b"]
        assert list(clock["frame_number_offset"]) == ["", "a", "b"]

    def test_the_constant_is_the_newest_version(self) -> None:
        assert CLOCK_MANIFEST_VERSION == MANIFEST_VERSION

    def test_a_source_without_a_clock_stays_below_the_version(self) -> None:
        manifest = _media_manifest()

        assert written_manifest_version(manifest) == UNDIVIDED_MANIFEST_VERSION
        assert "clock" not in manifest.sources.media[0].model_dump()

    @pytest.mark.parametrize(
        "fields",
        [{"entry_pattern": _ENTRY_PATTERN}, {"camera_sets": _CAMERA_SETS}],
    )
    def test_a_camera_source_without_a_clock_keeps_its_version(
        self, fields: dict[str, object]
    ) -> None:
        without = _media_manifest(**fields)
        declaring = _media_manifest(**fields, clock=_CLOCK)

        assert written_manifest_version(without) == CAMERA_SOURCES_MANIFEST_VERSION
        assert written_manifest_version(declaring) == CLOCK_MANIFEST_VERSION

    def test_it_outranks_every_older_reason_for_a_version(self) -> None:
        manifest = DatasetManifest(
            links=(DatasetLink(id="src", path="../source"),),
            sources=ScanSources(
                media=(
                    MediaScanSource.model_validate(
                        {"id": "named", "path": "/n", "camera_sets": _CAMERA_SETS}
                    ),
                    MediaScanSource.model_validate(
                        {
                            "id": "m",
                            "path": "/m",
                            "division": {"frames": 600},
                            "clock": _CLOCK,
                        }
                    ),
                ),
                tracks=(
                    TracksScanSource(
                        id="t",
                        path="/t",
                        group_path_pattern=r"^([^/]+)/([^/]+)/",
                        sequence_path_pattern=r"/(day[^/]+)/",
                    ),
                ),
            ),
        )

        assert written_manifest_version(manifest) == CLOCK_MANIFEST_VERSION

    def test_code_without_it_refuses_the_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import mosaic.core.manifest as manifest_module

        path = tmp_path / "dataset.yaml"
        write_manifest(path, _media_manifest(clock=_CLOCK))
        monkeypatch.setattr(
            manifest_module, "MANIFEST_VERSION", CLOCK_MANIFEST_VERSION - 1
        )
        with pytest.raises(
            ManifestVersionError,
            match=f"declares version {CLOCK_MANIFEST_VERSION}",
        ):
            _ = read_manifest(path)

    def test_the_version_stays_after_the_clock_is_removed(self, tmp_path: Path) -> None:
        dataset = make_dataset(tmp_path / "d")
        path = dataset.manifest_path
        dataset.add_scan_source(
            MediaScanSource.model_validate({"id": "m", "path": "/m", "clock": _CLOCK})
        )
        assert _version_on_disk(path) == CLOCK_MANIFEST_VERSION

        _ = dataset.remove_scan_source("media", "m")

        assert read_manifest(path).sources.media == ()
        assert _version_on_disk(path) == CLOCK_MANIFEST_VERSION
        dataset.save()
        assert _version_on_disk(path) == CLOCK_MANIFEST_VERSION


@pytest.mark.parametrize(
    "fields", [{"entry_pattern": _ENTRY_PATTERN}, {"camera_sets": _CAMERA_SETS}]
)
class TestCameraSourcesBesideSourceTracks:
    """The version of a dataset that a camera source or unstored tracks raised."""

    @staticmethod
    def _source(fields: dict[str, object]) -> MediaScanSource:
        return MediaScanSource.model_validate({"id": "m", "path": "/m", **fields})

    @pytest.mark.parametrize("locked", [False, True])
    def test_a_camera_source_raises_the_version_of_source_tracks(
        self, tmp_path: Path, fields: dict[str, object], locked: bool
    ) -> None:
        dataset = make_dataset(tmp_path / "d")
        dataset.declare_source_tracks()

        if locked:
            dataset.declare_scan_source(self._source(fields))
        else:
            dataset.add_scan_source(self._source(fields))

        path = dataset.manifest_path
        assert _version_on_disk(path) == CAMERA_SOURCES_MANIFEST_VERSION

    def test_declaring_source_tracks_leaves_a_camera_source_as_it_is(
        self, tmp_path: Path, fields: dict[str, object]
    ) -> None:
        dataset = make_dataset(tmp_path / "d")
        path = dataset.manifest_path
        older = open_dataset(path)
        dataset.add_scan_source(self._source(fields))
        before = path.read_bytes()
        assert _version_on_disk(path) == CAMERA_SOURCES_MANIFEST_VERSION

        dataset.declare_source_tracks()
        older.declare_source_tracks()

        assert path.read_bytes() == before

    def test_declaring_source_tracks_keeps_the_version_of_an_undeclared_source(
        self, tmp_path: Path, fields: dict[str, object]
    ) -> None:
        dataset = make_dataset(tmp_path / "d")
        dataset.add_scan_source(self._source(fields))
        _ = dataset.undeclare_scan_source("media", "m")

        dataset.declare_source_tracks()

        path = dataset.manifest_path
        assert _version_on_disk(path) == CAMERA_SOURCES_MANIFEST_VERSION

    @pytest.mark.parametrize("unstored", [False, True])
    @pytest.mark.parametrize("declared", ["here", "locked", "elsewhere"])
    @pytest.mark.parametrize("locked", [False, True])
    def test_the_version_stays_after_the_last_camera_source_is_undeclared(
        self,
        tmp_path: Path,
        fields: dict[str, object],
        declared: str,
        locked: bool,
        unstored: bool,
    ) -> None:
        """A locked edit and a plain save write the same version."""
        dataset = make_dataset(tmp_path / "d")
        path = dataset.manifest_path
        if unstored:
            dataset.declare_source_tracks()
        if declared == "locked":
            dataset.declare_scan_source(self._source(fields))
        else:
            dataset.add_scan_source(self._source(fields))
        if declared == "elsewhere":
            dataset = open_dataset(path)

        if locked:
            _ = dataset.undeclare_scan_source("media", "m")
        else:
            _ = dataset.remove_scan_source("media", "m")

        assert read_manifest(path).sources.media == ()
        assert _version_on_disk(path) == CAMERA_SOURCES_MANIFEST_VERSION
        dataset.save()
        dataset.mutate_manifest(lambda _manifest: None)
        assert _version_on_disk(path) == CAMERA_SOURCES_MANIFEST_VERSION

    def test_an_object_opened_before_the_raise_does_not_lower_the_version(
        self, tmp_path: Path, fields: dict[str, object]
    ) -> None:
        path = make_dataset(tmp_path / "d").manifest_path
        saving, editing = open_dataset(path), open_dataset(path)
        open_dataset(path).add_scan_source(self._source(fields))

        editing.mutate_manifest(lambda manifest: setattr(manifest, "notes", "edited"))
        assert _version_on_disk(path) == CAMERA_SOURCES_MANIFEST_VERSION
        assert len(read_manifest(path).sources.media) == 1

        saving.set_notes("saved")
        assert _version_on_disk(path) == CAMERA_SOURCES_MANIFEST_VERSION
