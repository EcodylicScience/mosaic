"""The track-schema registry refuses a name it does not know.

An unregistered schema name used to return an empty report and validate nothing.
That is worse than it sounds: the strict check sits *below* the early return, so
naming a schema that does not exist also silently disarmed ``strict=True``. A
dataset whose ``standard_format`` held a typo got no validation, no warning, and
an exit code of zero -- the failure surfaced much later as a missing column deep
inside a feature, with nothing pointing back at the name.

The exception subclasses ``TrackSchemaError`` deliberately. Both conversion loops
catch that class ahead of their bare ``except Exception`` and re-raise it, so an
unknown name aborts the batch. As a plain ``ValueError`` it would be swallowed
per entry by the warn-and-continue handler, and the run would report success over
a dataset nothing had validated.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from collections.abc import Generator
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset, new_dataset_manifest
from mosaic.core.pipeline.manifest import build_manifest, refuse_mixed_track_schemas
from mosaic.core.pipeline.types import Inputs
from mosaic.core.schema import (
    DERIVED_COLUMNS,
    GAZE_COLUMNS,
    HEAD_COLUMNS,
    LMT_COLUMNS,
    TRACK_SCHEMAS,
    ForbiddenTrackColumnError,
    IncompleteTrackColumnsError,
    TrackSchema,
    TrackSchemaError,
    UnknownTrackSchemaError,
    builtin_track_schemas,
    ensure_track_schema,
    nearest_builtin_schema,
    register_track_schema,
    schema_family,
    schema_space,
    TableSchema,
    TrackSchemaRecordError,
    table_family,
    table_space,
    table_spaces,
    ensure_table_schema,
)
from mosaic.core.spaces import TRACK_SPACES
from mosaic.core.scope import Scope
from mosaic.core.track_converter import EntryHints
from mosaic.core.track_library.lmt import LmtSqliteConverter, LmtSqliteParams

from tests.helpers import (
    REPO_ROOT,
    add_tracks_variant,
    default_lmt_recording,
    write_lmt_sqlite,
)


def _minimal_trex_v1_frame() -> pd.DataFrame:
    """A table satisfying every ``trex_v1`` requirement."""
    return pd.DataFrame(
        {
            "frame": [0, 1],
            "time": [0.0, 0.04],
            "id": [0, 0],
            "group": ["", ""],
            "sequence": ["seq", "seq"],
            "poseX0": [1.0, 2.0],
            "poseY0": [3.0, 4.0],
        }
    )


def test_an_unregistered_schema_name_raises() -> None:
    with pytest.raises(UnknownTrackSchemaError):
        _ = ensure_track_schema(_minimal_trex_v1_frame(), "no_such_schema")


def test_an_unregistered_name_raises_even_when_not_strict() -> None:
    """The whole point: ``strict=False`` never meant "accept an unknown name"."""
    with pytest.raises(UnknownTrackSchemaError):
        _ = ensure_track_schema(
            _minimal_trex_v1_frame(), "no_such_schema", strict=False
        )


def test_the_unknown_name_error_is_a_track_schema_error() -> None:
    """So the conversion loops re-raise it instead of warning and continuing."""
    assert issubclass(UnknownTrackSchemaError, TrackSchemaError)


def test_the_unknown_name_error_names_the_registered_schemas() -> None:
    """A typo is only actionable if the message says what was available."""
    with pytest.raises(UnknownTrackSchemaError) as excinfo:
        _ = ensure_track_schema(_minimal_trex_v1_frame(), "trex_v0")
    message = str(excinfo.value)
    assert "trex_v0" in message
    for name in TRACK_SCHEMAS:
        assert name in message


def test_a_registered_schema_still_validates() -> None:
    _, report = ensure_track_schema(_minimal_trex_v1_frame(), "trex_v1", strict=True)
    assert report["missing_required"] == []
    assert report["missing_prefixes"] == []


def test_a_missing_required_prefix_still_refuses_under_strict() -> None:
    frame = _minimal_trex_v1_frame().drop(columns=["poseX0", "poseY0"])
    with pytest.raises(TrackSchemaError):
        _ = ensure_track_schema(frame, "trex_v1", strict=True)


def test_a_non_string_column_label_does_not_break_prefix_matching() -> None:
    """An integer label survives a parquet round trip and must not crash a check.

    ``startswith`` on a non-string label would raise rather than simply not
    matching, which would turn an unusual-but-legal table into a validation
    error naming the wrong cause.
    """
    frame = _minimal_trex_v1_frame()
    frame[7] = [0.0, 0.0]
    _, report = ensure_track_schema(frame, "trex_v1", strict=True)
    assert report["missing_prefixes"] == []


def test_the_optional_column_sets_default_to_empty() -> None:
    """They were annotated ``Set[str] = None``, a default the annotation forbids."""
    schema = TrackSchema(name="bare", required={"frame"})
    assert schema.required_prefixes == frozenset()
    assert schema.recommended == frozenset()


def _minimal_mosaic_v1_frame() -> pd.DataFrame:
    """A table satisfying every ``mosaic_v1`` requirement."""
    frame = _minimal_trex_v1_frame()
    frame["X"] = [1.0, 2.0]
    frame["Y"] = [3.0, 4.0]
    return frame


def test_mosaic_v1_requires_the_body_centre() -> None:
    """``trex_v1`` only recommended it, so a table without X/Y validated clean."""
    with pytest.raises(TrackSchemaError):
        _ = ensure_track_schema(_minimal_trex_v1_frame(), "mosaic_v1", strict=True)


def _centroid_only_frame() -> pd.DataFrame:
    """What a tracker that measures a position and no keypoints produces."""
    return pd.DataFrame(
        {
            "frame": [0, 1],
            "time": [0.0, 0.04],
            "id": [0, 0],
            "group": ["", ""],
            "sequence": ["seq", "seq"],
            "X": [1.0, 2.0],
            "Y": [3.0, 4.0],
        }
    )


def test_mosaic_v1_accepts_a_table_with_no_keypoints() -> None:
    """Keypoints are optional, and a centroid-only tracker is ordinary.

    Requiring a ``poseX*``/``poseY*`` pair made those trackers copy ``X``/``Y``
    into a fabricated ``poseX0`` -- a converter-written duplicate presented under
    a name that promises a detected landmark, which is the very thing
    ``DERIVED_COLUMNS`` refuses. ``strict=True`` because the point is that this
    is *valid*, not merely tolerated with a warning.
    """
    _, report = ensure_track_schema(_centroid_only_frame(), "mosaic_v1", strict=True)
    assert report["missing_required"] == []
    assert report["missing_prefixes"] == []
    assert report["forbidden_present"] == []


@pytest.mark.parametrize("schema_name", ["mosaic_v1", "trex_v2", "mosaic_cm_v1"])
def test_the_standard_schemas_accept_a_text_arena(schema_name: str) -> None:
    frame = _centroid_only_frame()
    frame["arena"] = ["A1", None]

    _, report = ensure_track_schema(frame, schema_name, strict=True)

    assert report["missing_required"] == []
    assert "arena" in TRACK_SCHEMAS[schema_name].optional_text


def test_a_numeric_arena_is_refused_even_when_not_strict() -> None:
    """An arena is a name. A number there would be read as an id."""
    frame = _centroid_only_frame()
    frame["arena"] = [1, 2]

    with pytest.raises(TrackSchemaError, match="arena"):
        _ = ensure_track_schema(frame, "mosaic_v1")


def test_trex_v2_inherits_the_optional_keypoints() -> None:
    """It extends ``mosaic_v1``; a TREx table without posture is ordinary too."""
    _, report = ensure_track_schema(_centroid_only_frame(), "trex_v2", strict=True)
    assert report["missing_prefixes"] == []


def test_trex_v1_still_requires_keypoints() -> None:
    """The legacy schema is frozen, so what it demanded it goes on demanding."""
    with pytest.raises(TrackSchemaError):
        _ = ensure_track_schema(_centroid_only_frame(), "trex_v1", strict=True)


def test_mosaic_v1_forbids_a_derived_column() -> None:
    frame = _minimal_mosaic_v1_frame()
    frame["SPEED"] = [0.0, 1.0]
    with pytest.raises(ForbiddenTrackColumnError):
        _ = ensure_track_schema(frame, "mosaic_v1")


def test_mosaic_v1_description_says_a_converter_computes_no_derived_quantity() -> None:
    description = " ".join(TRACK_SCHEMAS["mosaic_v1"].description.split())
    assert "It computes none of them." in description
    assert "recorded data" in description
    assert "`DERIVED_COLUMNS`" in description


def test_a_forbidden_column_refuses_even_when_not_strict() -> None:
    """A wrong table must not be written just because nobody asked for strict.

    Every tracker write path calls this with ``strict=False``, so a forbidden
    column that only warned would reach disk on all of them.
    """
    frame = _minimal_mosaic_v1_frame()
    frame["ANGLE"] = [0.0, 0.1]
    with pytest.raises(ForbiddenTrackColumnError):
        _ = ensure_track_schema(frame, "mosaic_v1", strict=False)


def test_the_forbidden_error_is_a_track_schema_error() -> None:
    """So a conversion batch aborts rather than warning past a wrong table."""
    assert issubclass(ForbiddenTrackColumnError, TrackSchemaError)


def test_trex_v2_accepts_what_mosaic_v1_forbids() -> None:
    """TREx measures these, so for its schema they are not derived at all."""
    frame = _minimal_mosaic_v1_frame()
    for column in sorted(DERIVED_COLUMNS):
        frame[column] = [0.0, 1.0]
    _, report = ensure_track_schema(frame, "trex_v2", strict=True)
    assert report["forbidden_present"] == []
    assert report["missing_required"] == []


def test_trex_v2_inherits_the_base_requirements() -> None:
    """It declares only its additions; the base contract is not restated."""
    assert TRACK_SCHEMAS["mosaic_v1"].required <= TRACK_SCHEMAS["trex_v2"].required
    assert TRACK_SCHEMAS["trex_v2"].forbidden == frozenset()


def test_an_unlisted_extra_column_is_still_accepted() -> None:
    """The additive-columns promise survives: forbidding is a closed list.

    ``camera`` is the live case -- a multi-camera recording carries one, and
    nothing about that is derived.
    """
    frame = _minimal_mosaic_v1_frame()
    frame["camera"] = ["cam0", "cam0"]
    frame["some_future_column"] = [1, 2]
    _, report = ensure_track_schema(frame, "mosaic_v1", strict=True)
    assert report["forbidden_present"] == []


def test_extending_an_unregistered_schema_raises_at_registration() -> None:
    """Named at import, where the traceback says which schema is at fault."""
    with pytest.raises(UnknownTrackSchemaError):
        register_track_schema(
            TrackSchema(name="derived_from_nothing", extends="no_such_base")
        )
    assert "derived_from_nothing" not in TRACK_SCHEMAS


def test_schema_family_groups_a_superset_with_its_base() -> None:
    assert schema_family("trex_v2") == schema_family("mosaic_v1")
    assert schema_family("trex_v1") != schema_family("mosaic_v1")


def test_centimetres_are_their_own_family_rather_than_a_mosaic_v1_superset() -> None:
    """The unit is what a family separates, and it is why this cannot extend.

    ``mosaic_cm_v1`` carries the same columns as ``mosaic_v1``, meaning the same
    *things* -- and not the same numbers. Extending would put it in the pixel
    family and make the two mix freely, which is the one thing they must not do.
    """
    assert schema_family("mosaic_cm_v1") == "mosaic_cm_v1"
    assert schema_family("mosaic_cm_v1") != schema_family("mosaic_v1")
    assert schema_family("mosaic_cm_v1") != schema_family("trex_v2")


def test_the_two_unit_families_require_the_same_columns() -> None:
    """Same contract, different unit -- so the requirement is shared, not copied."""
    assert TRACK_SCHEMAS["mosaic_cm_v1"].required == TRACK_SCHEMAS["mosaic_v1"].required


def test_centimetres_allow_what_trex_measures() -> None:
    """Its only producer is TREx, which reports speed and heading itself."""
    assert TRACK_SCHEMAS["mosaic_cm_v1"].allows == TRACK_SCHEMAS["trex_v2"].allows
    assert not TRACK_SCHEMAS["mosaic_cm_v1"].forbidden


def test_a_centimetre_table_refuses_beside_a_pixel_one(tmp_path: Path) -> None:
    """The failure this family exists to make loud rather than plausible."""
    ds = _dataset_mixing(tmp_path, "mosaic_cm_v1", "trex_v2")
    with pytest.raises(ValueError, match="incompatible schemas"):
        _ = build_manifest(ds, Inputs(("tracks",)))


def test_two_centimetre_tables_mix_freely(tmp_path: Path) -> None:
    ds = _dataset_mixing(tmp_path, "mosaic_cm_v1", "mosaic_cm_v1")
    _, scope = build_manifest(ds, Inputs(("tracks",)))
    assert scope.entries == {("", "seq_a"), ("", "seq_b")}


def test_schema_family_classifies_an_unknown_name_rather_than_raising() -> None:
    """An index row predating the column carries ``""``; it must still classify."""
    assert schema_family("") == ""
    assert schema_family("never_registered") == "never_registered"


def _dataset_mixing(tmp_path: Path, first: str, second: str) -> Dataset:
    """A dataset whose two entries claim the named schemas."""
    manifest = new_dataset_manifest(name="mixed", base_dir=tmp_path / "dataset")
    dataset = Dataset(manifest_path=manifest).load(ensure_roots=True)
    add_tracks_variant(dataset, "convert-a.0.1-aaaaaaaaaa", "seq_a", std_format=first)
    add_tracks_variant(dataset, "convert-b.0.1-bbbbbbbbbb", "seq_b", std_format=second)
    return dataset


def test_a_scope_spanning_two_schema_families_refuses(tmp_path: Path) -> None:
    """The mixture ``select_variant_rows`` cannot see, because it is per entry.

    Two entries, two variants, one recipe each -- legal by every rule that
    existed. But one table is centimetres with ``X`` at the head and the other
    is pixels with ``X`` at the body centre, so a feature reading both compares
    quantities that are not the same quantity.
    """
    ds = _dataset_mixing(tmp_path, "trex_v1", "mosaic_v1")
    with pytest.raises(ValueError, match="incompatible schemas"):
        _ = build_manifest(ds, Inputs(("tracks",)))


def test_the_refusal_names_both_families_and_their_entries(tmp_path: Path) -> None:
    ds = _dataset_mixing(tmp_path, "trex_v1", "mosaic_v1")
    with pytest.raises(ValueError) as excinfo:
        _ = build_manifest(ds, Inputs(("tracks",)))
    message = str(excinfo.value)
    assert "trex_v1" in message
    assert "mosaic_v1" in message
    assert "seq_a" in message
    assert "seq_b" in message


def test_mosaic_v1_and_trex_v2_mix_freely(tmp_path: Path) -> None:
    """They share a base, so what ``mosaic_v1`` guarantees means one thing."""
    ds = _dataset_mixing(tmp_path, "mosaic_v1", "trex_v2")
    _, scope = build_manifest(ds, Inputs(("tracks",)))
    assert scope.entries == {("", "seq_a"), ("", "seq_b")}


def test_the_check_alone_is_narrowed_as_a_run_is(tmp_path: Path) -> None:
    """Asked of a scope or of one variant, it counts only the tables that names."""
    ds = _dataset_mixing(tmp_path, "trex_v1", "mosaic_v1")

    with pytest.raises(ValueError, match="incompatible schemas"):
        refuse_mixed_track_schemas(ds)
    refuse_mixed_track_schemas(ds, scope=Scope(sequences=["seq_a"]))
    refuse_mixed_track_schemas(ds, tracks_run_id="convert-b.0.1-bbbbbbbbbb")


def test_narrowing_the_scope_avoids_the_refusal(tmp_path: Path) -> None:
    """Scoped, not dataset-wide: a migration in progress stays usable.

    Refusing on the whole index would make a dataset unusable from the first
    reconverted entry until the last. What must not happen is one *run*
    spanning both.
    """
    ds = _dataset_mixing(tmp_path, "trex_v1", "mosaic_v1")
    _, scope = build_manifest(ds, Inputs(("tracks",)), Scope(sequences=["seq_a"]))
    assert scope.entries == {("", "seq_a")}


def test_one_schema_across_the_scope_is_untouched(tmp_path: Path) -> None:
    ds = _dataset_mixing(tmp_path, "trex_v1", "trex_v1")
    _, scope = build_manifest(ds, Inputs(("tracks",)))
    assert scope.entries == {("", "seq_a"), ("", "seq_b")}


def test_an_unrecorded_schema_pairs_with_the_legacy_one(tmp_path: Path) -> None:
    """A blank cell is ``trex_v1`` stated by omission, not a third family.

    Every dataset converted before the column existed carries blanks, and most
    carry them beside rows written since. Counting blank as its own family
    refuses every one of those -- the same trap ``select_variant_rows``
    documents for an unlabelled ``run_id``.
    """
    ds = _dataset_mixing(tmp_path, "trex_v1", "")
    _, scope = build_manifest(ds, Inputs(("tracks",)))
    assert scope.entries == {("", "seq_a"), ("", "seq_b")}


def test_an_unrecorded_schema_still_refuses_beside_a_pixel_native_one(
    tmp_path: Path,
) -> None:
    """The case that matters: blank is centimetres, ``mosaic_v1`` is pixels."""
    ds = _dataset_mixing(tmp_path, "", "mosaic_v1")
    with pytest.raises(ValueError, match="incompatible schemas"):
        _ = build_manifest(ds, Inputs(("tracks",)))


# -- Track spaces -------------------------------------------------------------


def test_every_built_in_schema_declares_a_space() -> None:
    """A family is one space; a built-in with none would be guessed at downstream."""
    for name in ("trex_v1", "trex_v2", "mosaic_v1", "mosaic_cm_v1", "mosaic_world_v1"):
        assert TRACK_SCHEMAS[name].space in TRACK_SPACES, name


def test_the_built_in_spaces() -> None:
    assert schema_space("mosaic_v1") == "image_px"
    assert schema_space("trex_v2") == "image_px"
    assert schema_space("mosaic_cm_v1") == "plane_cm"
    assert schema_space("trex_v1") == "plane_cm"
    assert schema_space("mosaic_world_v1") == "world_m"


def test_an_unrecorded_schema_is_read_as_the_legacy_space() -> None:
    """The blank cell an old index row carries is ``trex_v1``, in centimetres."""
    assert schema_space("") == "plane_cm"


def test_an_unknown_schema_has_no_space_rather_than_raising() -> None:
    assert schema_space("never_registered") is None


def test_a_root_schema_may_declare_no_space() -> None:
    """Optional, so a plugin schema registers without a contract change."""
    try:
        register_track_schema(TrackSchema(name="spaceless_root", required={"frame"}))
        assert TRACK_SCHEMAS["spaceless_root"].space is None
        assert schema_space("spaceless_root") is None
    finally:
        _ = TRACK_SCHEMAS.pop("spaceless_root", None)


def test_an_extension_inherits_its_base_space() -> None:
    try:
        register_track_schema(
            TrackSchema(name="pixel_extension", extends="mosaic_v1", allows={"ANGLE"})
        )
        assert TRACK_SCHEMAS["pixel_extension"].space == "image_px"
    finally:
        _ = TRACK_SCHEMAS.pop("pixel_extension", None)


def test_an_extension_may_not_change_its_base_space() -> None:
    with pytest.raises(TrackSchemaError, match="one space"):
        register_track_schema(
            TrackSchema(name="relabelled", extends="mosaic_v1", space="plane_cm")
        )
    assert "relabelled" not in TRACK_SCHEMAS


# -- The world-frame schema ---------------------------------------------------


def test_the_world_schema_is_its_own_family() -> None:
    """So a scope mixing it with pixel tables is refused by the existing check."""
    assert schema_family("mosaic_world_v1") == "mosaic_world_v1"
    assert schema_family("mosaic_world_v1") != schema_family("mosaic_v1")


def _minimal_world_frame() -> pd.DataFrame:
    """A table satisfying every ``mosaic_world_v1`` requirement, one keypoint."""
    frame = _minimal_mosaic_v1_frame()
    frame["Z"] = [0.5, 0.6]
    for axis in ("X", "Y", "Z"):
        frame[f"pose{axis}0"] = [0.1, 0.2]
    frame["poseP0"] = [0.9, 0.8]
    return frame


def test_a_complete_world_table_validates_strictly() -> None:
    _, report = ensure_track_schema(_minimal_world_frame(), "mosaic_world_v1", True)
    assert report["missing_required"] == []


def test_a_world_table_may_carry_arena() -> None:
    frame = _minimal_world_frame()
    frame["arena"] = ["A1", None]

    _ = ensure_track_schema(frame, "mosaic_world_v1", strict=True)

    assert "arena" in TRACK_SCHEMAS["mosaic_world_v1"].optional_text


def test_the_world_schema_requires_z() -> None:
    frame = _minimal_world_frame().drop(columns=["Z"])
    with pytest.raises(TrackSchemaError):
        _ = ensure_track_schema(frame, "mosaic_world_v1", strict=True)


def test_a_partial_keypoint_triplet_raises_without_strict() -> None:
    """Read as 2D by every pair-shaped helper, so it is refused, not reported."""
    frame = _minimal_world_frame()
    frame["poseX1"] = [0.0, 0.0]
    frame["poseY1"] = [0.0, 0.0]
    with pytest.raises(IncompleteTrackColumnsError, match="keypoint 1"):
        _ = ensure_track_schema(frame, "mosaic_world_v1", strict=False)


def test_a_partial_named_keypoint_raises_without_strict() -> None:
    """The check covers a keypoint named by a word as it does a numbered one."""
    frame = _minimal_world_frame()
    frame["poseXnose"] = [0.0, 0.0]
    frame["poseYnose"] = [0.0, 0.0]
    with pytest.raises(IncompleteTrackColumnsError, match="nose"):
        _ = ensure_track_schema(frame, "mosaic_world_v1", strict=False)


def test_a_complete_named_keypoint_validates() -> None:
    frame = _minimal_world_frame()
    for axis in ("X", "Y", "Z"):
        frame[f"pose{axis}nose"] = [0.0, 0.0]
    _ = ensure_track_schema(frame, "mosaic_world_v1", strict=True)


@pytest.mark.parametrize("group", [GAZE_COLUMNS, HEAD_COLUMNS])
def test_a_partial_column_group_raises_without_strict(group: frozenset[str]) -> None:
    frame = _minimal_world_frame()
    first = sorted(group)[0]
    frame[first] = [0.0, 0.0]
    with pytest.raises(IncompleteTrackColumnsError, match="present together"):
        _ = ensure_track_schema(frame, "mosaic_world_v1", strict=False)


@pytest.mark.parametrize("group", [GAZE_COLUMNS, HEAD_COLUMNS])
def test_a_complete_column_group_validates(group: frozenset[str]) -> None:
    frame = _minimal_world_frame()
    for column in group:
        frame[column] = [0.0, 0.0]
    _ = ensure_track_schema(frame, "mosaic_world_v1", strict=True)


@pytest.mark.parametrize("column", ["VZ", "AZ", "SPEED", "camera"])
def test_the_world_schema_forbids_derived_columns_and_a_camera(column: str) -> None:
    """A fused table spans every camera, so a ``camera`` column would be a lie."""
    frame = _minimal_world_frame()
    frame[column] = [0.0, 0.0]
    with pytest.raises(ForbiddenTrackColumnError):
        _ = ensure_track_schema(frame, "mosaic_world_v1", strict=False)


def test_the_3d_derived_columns_are_forbidden_in_pixel_tables_too() -> None:
    assert {"VZ", "AZ"} <= DERIVED_COLUMNS
    frame = _minimal_mosaic_v1_frame()
    frame["VZ"] = [0.0, 0.0]
    with pytest.raises(ForbiddenTrackColumnError):
        _ = ensure_track_schema(frame, "mosaic_v1", strict=False)


@pytest.mark.parametrize("schema_name", ["trex_v2", "mosaic_cm_v1"])
def test_the_3d_derived_columns_are_allowed_where_the_tracker_measures_them(
    schema_name: str,
) -> None:
    frame = _centroid_only_frame()
    frame["VZ"] = [0.0, 0.0]
    frame["AZ"] = [0.0, 0.0]
    _ = ensure_track_schema(frame, schema_name, strict=True)


def test_a_2d_schema_does_not_check_keypoint_completeness() -> None:
    """Every 2D schema predates ``pose_axes``; its tables are judged as before."""
    frame = _minimal_mosaic_v1_frame()
    frame["poseX0"] = [1.0, 2.0]
    _ = ensure_track_schema(frame, "mosaic_v1", strict=True)


def test_an_extension_may_not_change_its_base_pose_axes() -> None:
    with pytest.raises(TrackSchemaError, match="pose axes"):
        register_track_schema(
            TrackSchema(
                name="flattened", extends="mosaic_world_v1", pose_axes=("X", "Y")
            )
        )
    assert "flattened" not in TRACK_SCHEMAS


def test_an_extension_of_the_world_schema_inherits_its_completeness_rules() -> None:
    try:
        register_track_schema(
            TrackSchema(
                name="world_extension",
                extends="mosaic_world_v1",
                all_or_none=(frozenset({"tagX", "tagY"}),),
            )
        )
        registered = TRACK_SCHEMAS["world_extension"]
        assert registered.pose_axes == ("X", "Y", "Z")
        assert registered.all_or_none == (
            GAZE_COLUMNS,
            HEAD_COLUMNS,
            frozenset({"tagX", "tagY"}),
        )
        partial = _minimal_world_frame()
        partial["poseX1"] = [0.0, 0.0]
        with pytest.raises(IncompleteTrackColumnsError):
            _ = ensure_track_schema(partial, "world_extension")
        tagged = _minimal_world_frame()
        tagged["tagX"] = [0.0, 0.0]
        with pytest.raises(IncompleteTrackColumnsError, match="tagY"):
            _ = ensure_track_schema(tagged, "world_extension")
    finally:
        _ = TRACK_SCHEMAS.pop("world_extension", None)


def test_a_world_table_refuses_beside_a_pixel_one(tmp_path: Path) -> None:
    ds = _dataset_mixing(tmp_path, "mosaic_world_v1", "mosaic_v1")
    with pytest.raises(ValueError, match="incompatible schemas"):
        _ = build_manifest(ds, Inputs(("tracks",)))


def _lmt_table(tmp_path: Path) -> pd.DataFrame:
    """The converter's table of the default Live Mouse Tracker recording."""
    recording = default_lmt_recording()
    path = write_lmt_sqlite(
        tmp_path / "recording.sqlite",
        animals=recording.animals,
        frames=recording.frames,
        events=recording.events,
        detections=recording.detections,
    )
    return LmtSqliteConverter().convert(path, LmtSqliteParams(), EntryHints())


def test_lmt_v1_accepts_the_converters_table(tmp_path: Path) -> None:
    _, report = ensure_track_schema(_lmt_table(tmp_path), "lmt_v1", strict=True)
    assert report["missing_required"] == []
    assert report["forbidden_present"] == []


@pytest.mark.parametrize("column", sorted(LMT_COLUMNS))
def test_lmt_v1_refuses_a_table_without_one_of_its_columns(
    tmp_path: Path, column: str
) -> None:
    table = _lmt_table(tmp_path).drop(columns=[column])
    with pytest.raises(TrackSchemaError, match=re.escape(column)):
        _ = ensure_track_schema(table, "lmt_v1", strict=True)


def test_lmt_v1_requires_its_six_columns() -> None:
    assert LMT_COLUMNS == {
        "Z#mass",
        "Z#front",
        "Z#back",
        "rearing",
        "look_up",
        "look_down",
    }
    assert TRACK_SCHEMAS["lmt_v1"].required >= LMT_COLUMNS
    assert TRACK_SCHEMAS["lmt_v1"].extends == "mosaic_v1"


def test_lmt_v1_is_in_the_pixel_family() -> None:
    assert schema_space("lmt_v1") == "image_px"
    assert schema_family("lmt_v1") == schema_family("mosaic_v1") == "mosaic_v1"


def test_lmt_v1_description_states_the_units() -> None:
    description = TRACK_SCHEMAS["lmt_v1"].description
    assert "pixels" in description
    assert "millimeters" in description
    assert "scale-to-cm" in description


# --- A name holds one definition -----------------------------------------------

HELD = "acme__held"


@pytest.fixture
def held() -> Generator[str]:
    """A name that the test registers, removed after it."""
    yield HELD
    _ = TRACK_SCHEMAS.pop(HELD, None)


def _register_from(module: str, schema: TrackSchema) -> None:
    """Call ``register_track_schema`` from code that runs as the module *module*."""
    namespace: dict[str, object] = {
        "__name__": module,
        "register": register_track_schema,
        "schema": schema,
    }
    exec("register(schema)", namespace)


@pytest.mark.parametrize("name", [HELD, "mosaic_v1"])
def test_another_module_cannot_redefine_a_held_name(name: str, held: str) -> None:
    if name == held:
        _register_from("acme_first", TrackSchema(name=name, required={"frame"}))
    first = TRACK_SCHEMAS[name]
    owner = "acme_first" if name == held else "mosaic.core.schema"

    with pytest.raises(ValueError) as caught:
        _register_from("acme_second", TrackSchema(name=name, required={"time"}))

    assert not isinstance(caught.value, TrackSchemaError)
    for part in (name, owner, "acme_second"):
        assert part in str(caught.value)
    assert TRACK_SCHEMAS[name] is first


def test_an_equal_definition_registers_from_any_module(held: str) -> None:
    """Equality is of the resolved schemas, and leaves the description out."""
    _register_from(
        "acme_first",
        TrackSchema(name=held, extends="mosaic_v1", required={"tail"}),
    )
    resolved = TRACK_SCHEMAS[held]

    _register_from(
        "acme_second",
        TrackSchema(
            name=held,
            extends="mosaic_v1",
            required=set(resolved.required),
            space="image_px",
            description="The same columns.",
        ),
    )

    assert TRACK_SCHEMAS[held].required == resolved.required


def test_a_module_replaces_its_own_definition(held: str) -> None:
    _register_from("acme_first", TrackSchema(name=held, required={"frame"}))

    _register_from("acme_first", TrackSchema(name=held, required={"time"}))

    assert TRACK_SCHEMAS[held].required == {"time"}


def test_a_removed_name_is_free_for_any_module(held: str) -> None:
    _register_from("acme_first", TrackSchema(name=held, required={"frame"}))
    _ = TRACK_SCHEMAS.pop(held)

    _register_from("acme_second", TrackSchema(name=held, required={"time"}))

    assert TRACK_SCHEMAS[held].required == {"time"}


def test_the_built_in_view_leaves_out_a_registered_schema(held: str) -> None:
    before = builtin_track_schemas()

    register_track_schema(TrackSchema(name=held, extends="trex_v2"))

    assert builtin_track_schemas() == before
    assert "mosaic_v1" in before
    assert held not in builtin_track_schemas()
    assert nearest_builtin_schema(held) == "trex_v2"
    assert nearest_builtin_schema("mosaic_v1") == "mosaic_v1"


def test_the_generated_reference_lists_built_in_schemas_only(held: str) -> None:
    generator = _reference_generator()
    pages = (generator.render_index(), generator.render_track_formats())

    register_track_schema(TrackSchema(name=held, extends="mosaic_v1"))

    assert (generator.render_index(), generator.render_track_formats()) == pages


def _reference_generator() -> ModuleType:
    """``scripts/gen_docs_reference.py`` as a module."""
    path = REPO_ROOT / "scripts" / "gen_docs_reference.py"
    spec = importlib.util.spec_from_file_location("gen_docs_reference", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("table", "family", "space"),
    [
        (TableSchema("mosaic_v1", "mosaic_v1", "image_px"), "mosaic_v1", "image_px"),
        (TableSchema("mosaic_cm_v1"), "mosaic_cm_v1", "plane_cm"),
        (TableSchema("acme__gone", "mosaic_v1", "image_px"), "mosaic_v1", "image_px"),
        (TableSchema("acme__gone", "", "world_m"), "acme__gone", "world_m"),
        (TableSchema("acme__gone", "mosaic_v1", "warp_m"), "mosaic_v1", None),
        (TableSchema("acme__gone"), "acme__gone", None),
        (TableSchema(""), "trex_v1", "plane_cm"),
    ],
    ids=[
        "registered",
        "registered-unrecorded",
        "recorded",
        "recorded-standalone",
        "recorded-unknown-space",
        "unrecorded",
        "blank",
    ],
)
def test_a_tables_family_and_space_come_from_the_registry_then_the_record(
    table: TableSchema, family: str, space: str | None
) -> None:
    assert table_family(table) == family
    assert table_space(table) == space
    assert table_spaces([table]) == ({space} - {None})


@pytest.mark.parametrize(
    "table",
    [
        TableSchema("mosaic_v1", "mosaic_cm_v1", "image_px"),
        TableSchema("mosaic_v1", "mosaic_v1", "plane_cm"),
    ],
    ids=["base", "space"],
)
def test_a_record_that_differs_from_the_registry_is_refused(
    table: TableSchema,
) -> None:
    for read in (table_family, table_space):
        with pytest.raises(TrackSchemaRecordError, match=r"mosaic_v1.*--overwrite"):
            _ = read(table)


def _recorded_fish(base: str = "mosaic_v1") -> TableSchema:
    return TableSchema("acme__gone", base, "image_px")


def test_a_recorded_table_keeps_the_columns_its_source_held() -> None:
    table = pd.DataFrame(
        {"frame": [0], "time": [0.0], "id": [0], "group": [""], "sequence": ["s"]}
    ).assign(X=0.0, Y=0.0, SPEED=1.0)

    _ = ensure_table_schema(table, _recorded_fish(), carried={"SPEED"})

    with pytest.raises(ForbiddenTrackColumnError, match="SPEED"):
        _ = ensure_table_schema(table, _recorded_fish())


def test_a_table_without_a_record_of_a_known_base_is_unknown() -> None:
    table = pd.DataFrame({"frame": [0]})

    for recorded in (TableSchema("acme__gone"), _recorded_fish("acme__gone_base")):
        with pytest.raises(UnknownTrackSchemaError, match=r"mosaic\.track_schemas"):
            _ = ensure_table_schema(table, recorded)
