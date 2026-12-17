"""A feature that reads the ``tags`` series reads one pinned revision of it."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.annotations.tag_table import (
    NO_TAG_VALUES,
    TagRead,
    TagTable,
    read_tag_table,
    sequence_tags_definitions,
    tag_table_payload,
)
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.pipeline import label_series_index
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline import tag_reads
from mosaic.core.pipeline._utils import ResolvedScope
from mosaic.core.pipeline.arena_index import entry_compositions
from mosaic.core.entry import make_entry_key
from mosaic.core.pipeline.index import feature_run_root, recorded_consumption
from mosaic.core.pipeline.label_series_index import payload_digest
from mosaic.core.pipeline.ops import IdentityDeferred
from mosaic.core.pipeline.storage_names import derive_storage_name
from mosaic.core.pipeline.run import (
    build_output_path,
    compute_run_id,
    resolve_feature_identity,
    run_feature,
)
from mosaic.core.pipeline.types import (
    DependencyLookup,
    InputStream,
    TrackInputs,
    path_lookup,
)
from mosaic.core.pipeline.tag_reads import (
    TAGS_ROOT,
    TagCompositionRead,
    cached_tag_table,
    tag_compositions,
    tag_read_problems,
    tag_root_problem,
)
from mosaic.core.pipeline.types.feature import ReadsTags
from mosaic.core.pipeline.label_series import LabelRevisionRef
from mosaic.core.params import Params
from mosaic.core.scope import Scope
from mosaic.core.typed_attribute import TypedAttributeType, TypedAttributeValue
from tests.helpers import (
    PlainFeature,
    add_track_sequences,
    make_dataset,
    tag_table,
    write_tags,
)

ENTRIES: tuple[Entry, ...] = (("g", "s1"), ("g", "s2"))
TYPES: dict[str, TypedAttributeType] = {"treatment": "categorical", "site": "text"}
WRITES = frozenset({"group", "sequence", "id", "frame", "time"})


class _Stamp:
    """Writes the value of each field's tag for each entry, from the lookup."""

    name = "test-tag-stamp"
    version = "0.1"
    parallelizable = False
    scope_dependent = False
    accepts_overlap = False
    emits: EmitsLevel = "individual"
    consumed_roots: tuple[str, ...] = ("tags",)

    class Inputs(TrackInputs):
        pass

    class Params(Params):
        fields: list[str] = []
        field_renames: dict[str, str] | None = None

    def __init__(
        self,
        fields: tuple[str, ...] = ("treatment",),
        field_renames: dict[str, str] | None = None,
        *,
        while_binding: Mapping[str, TagTable] | None = None,
    ) -> None:
        self.inputs = self.Inputs(("tracks",))
        self.params = self.Params(fields=list(fields), field_renames=field_renames)
        self._tags: dict[Entry, Mapping[str, TypedAttributeValue]] = {}
        self._while_binding = while_binding
        self.lookup: DependencyLookup = {}
        self.bound: Dataset | None = None
        self.applied: list[Entry] = []

    def tag_read(self) -> TagRead:
        return TagRead(
            sequence_tags=tuple(self.params.fields),
            writes=WRITES,
            renames=tuple(sorted((self.params.field_renames or {}).items())),
        )

    def bind_dataset(self, ds: Dataset) -> None:
        self.bound = ds
        if self._while_binding is not None:
            _ = write_tags(ds, self._while_binding["next"])

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        self.lookup = dependency_lookups.get("_tags", {})
        paths = set(path_lookup(self.lookup).values())
        self._tags = {}
        for path in paths:
            for sequence in read_tag_table(path).sequences:
                self._tags[(sequence.group, sequence.sequence)] = sequence.tags
        return True

    def fit(self, inputs: InputStream) -> None:
        pass

    def save_state(self, run_root: Path) -> None:
        pass

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        entry = (str(df["group"].iloc[0]), str(df["sequence"].iloc[0]))
        self.applied.append(entry)
        tags = self._tags.get(entry, {})
        out = pd.DataFrame({"frame": df["frame"]})
        for name in self.params.fields:
            renamed = (self.params.field_renames or {}).get(name, name)
            out[renamed] = str(tags.get(name, ""))
        return out


class _Plain:
    """The same feature without the hook."""

    name = "test-tag-plain"
    version = "0.1"
    parallelizable = False
    scope_dependent = False
    accepts_overlap = False
    emits: EmitsLevel = "individual"
    consumed_roots: tuple[str, ...] = ()

    class Inputs(TrackInputs):
        pass

    class Params(Params):
        pass

    def __init__(self) -> None:
        self.inputs = self.Inputs(("tracks",))
        self.params = self.Params()
        self.lookups: dict[str, DependencyLookup] = {}

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        self.lookups = dependency_lookups
        return True

    def fit(self, inputs: InputStream) -> None:
        pass

    def save_state(self, run_root: Path) -> None:
        pass

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"frame": df["frame"], "value": df["X"]})


class _Undeclared(_Stamp):
    """A tag reader that leaves the ``tags`` root out of ``consumed_roots``."""

    name = "test-tag-undeclared"
    consumed_roots: tuple[str, ...] = ()


UNDECLARED = (
    "test-tag-undeclared: a feature that reads tags declares 'tags' in consumed_roots"
)


def _table(treatment: str = "a", site: str = "north", *, entries: int = 2) -> TagTable:
    return tag_table(
        {entry: {"treatment": treatment, "site": site} for entry in ENTRIES[:entries]},
        TYPES,
    )


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    dataset = make_dataset(tmp_path / "ds")
    add_track_sequences(dataset, *ENTRIES)
    return dataset


def _run_root(ds: Dataset, feature: _Stamp, run_id: str) -> Path:
    storage = derive_storage_name(feature.name, feature.inputs.storage_suffix())
    return feature_run_root(ds, storage, run_id)


def _output(ds: Dataset, feature: _Stamp, run_id: str, entry: Entry) -> pd.DataFrame:
    run_root = _run_root(ds, feature, run_id)
    return pd.read_parquet(build_output_path(entry[0], entry[1], run_root))


def test_the_hook_is_a_protocol_a_feature_declares() -> None:
    assert isinstance(_Stamp(), ReadsTags)
    assert not isinstance(_Plain(), ReadsTags)


def test_a_run_reads_the_written_revision_and_records_its_term(ds: Dataset) -> None:
    table = _table()
    revision = write_tags(ds, table)
    feature = _Stamp()

    result = run_feature(ds, feature)

    assert set(feature.lookup) == set(ENTRIES)
    assert (
        _output(ds, feature, result.run_id or "", ("g", "s1"))["treatment"].tolist()
        == ["a"] * 40
    )
    params = json.loads(
        (_run_root(ds, feature, result.run_id or "") / "params.json").read_text()
    )
    (recorded,) = [
        entry for entry in params["_resolved"] if entry["where"] == "series[tags]"
    ]
    assert recorded == {
        "where": "series[tags]",
        "feature": "",
        "run_id": None,
        "series": "tags",
        "key": "dataset",
        "origin_uuid": ds.uuid or "",
        "revision": revision.revision,
        "digest": payload_digest(sequence_tags_definitions(table, ["treatment"])),
        "payload_digest": payload_digest(tag_table_payload(table)),
    }


def _mixed(first: str, second: str) -> TagTable:
    """A table giving ``s1`` the treatment *first* and ``s2`` the treatment *second*."""
    return tag_table(
        {
            ENTRIES[0]: {"treatment": first, "site": "north"},
            ENTRIES[1]: {"treatment": second, "site": "north"},
        },
        TYPES,
    )


def test_an_edit_of_the_named_tag_keeps_the_run_id_and_recomputes_the_entry(
    ds: Dataset,
) -> None:
    _ = write_tags(ds, _mixed("a", "a"))
    first = run_feature(ds, _Stamp())

    _ = write_tags(ds, _mixed("b", "a"))
    again = _Stamp()
    second = run_feature(ds, again)

    assert second.run_id == first.run_id
    assert second.cache_hit is False
    assert again.applied == [ENTRIES[0]]
    assert (
        _output(ds, again, second.run_id or "", ENTRIES[0])["treatment"].tolist()
        == ["b"] * 40
    )
    assert (
        _output(ds, again, second.run_id or "", ENTRIES[1])["treatment"].tolist()
        == ["a"] * 40
    )


def test_an_edit_of_the_type_of_the_named_tag_gives_a_new_run_id(ds: Dataset) -> None:
    _ = write_tags(ds, _table())
    first = run_feature(ds, _Stamp())

    retyped = tag_table(
        {entry: {"treatment": "a", "site": "north"} for entry in ENTRIES},
        {**TYPES, "treatment": "text"},
    )
    _ = write_tags(ds, retyped)
    second = run_feature(ds, _Stamp())

    assert second.run_id != first.run_id


def test_an_edit_of_another_tag_keeps_the_run_id_and_serves_the_cache(
    ds: Dataset,
) -> None:
    _ = write_tags(ds, _table(site="north"))
    first = run_feature(ds, _Stamp())

    _ = write_tags(ds, _table(site="south"))
    second = run_feature(ds, _Stamp())

    assert second.run_id == first.run_id
    assert second.cache_hit is True


def test_a_revision_that_defines_another_tag_keeps_the_run_id(ds: Dataset) -> None:
    _ = write_tags(ds, _table())
    first = run_feature(ds, _Stamp())

    extended = tag_table(
        {entry: {"treatment": "a", "site": "north", "batch": "x"} for entry in ENTRIES},
        {**TYPES, "batch": "text"},
    )
    _ = write_tags(ds, extended)
    second = run_feature(ds, _Stamp())

    assert second.run_id == first.run_id
    assert second.cache_hit is True


def test_a_new_entry_in_the_table_keeps_the_run_id_and_recomputes_the_entry(
    ds: Dataset,
) -> None:
    _ = write_tags(ds, _table(entries=1))
    first = run_feature(ds, _Stamp())

    _ = write_tags(ds, _table(entries=2))
    again = _Stamp()
    second = run_feature(ds, again)

    assert second.run_id == first.run_id
    assert again.applied == [ENTRIES[1]]


def test_a_named_revision_is_read_after_a_later_one_exists(ds: Dataset) -> None:
    _ = write_tags(ds, _table(treatment="a"))
    first = run_feature(ds, _Stamp())
    _ = write_tags(ds, _table(treatment="b"))

    pinned = _Stamp()
    result = run_feature(
        ds, pinned, tag_revision=LabelRevisionRef(key="dataset", revision=1)
    )

    assert result.run_id == first.run_id
    assert result.cache_hit is True
    assert (
        _output(ds, pinned, result.run_id or "", ("g", "s1"))["treatment"].tolist()
        == ["a"] * 40
    )


def test_a_revision_written_after_the_identity_is_not_read(ds: Dataset) -> None:
    _ = write_tags(ds, _table(treatment="a"))
    raced = _Stamp(while_binding={"next": _table(treatment="b")})

    result = run_feature(ds, raced)

    assert (
        _output(ds, raced, result.run_id or "", ("g", "s1"))["treatment"].tolist()
        == ["a"] * 40
    )
    later = run_feature(ds, _Stamp())
    assert later.run_id == result.run_id
    assert (
        _output(ds, raced, later.run_id or "", ("g", "s1"))["treatment"].tolist()
        == ["b"] * 40
    )


def test_a_run_without_a_revision_raises_and_names_the_series(ds: Dataset) -> None:
    with pytest.raises(IdentityDeferred, match="no revision of tags"):
        _ = run_feature(ds, _Stamp())


@pytest.mark.parametrize(
    ("fields", "renames", "message"),
    [
        ((), None, "fields"),
        (("treatment", "nothing"), None, "'nothing'"),
        (
            ("treatment",),
            {"treatment": "group"},
            "rename 'treatment' to 'group'",
        ),
        (
            ("treatment", "site"),
            {"treatment": "x", "site": "x"},
            "fields 'treatment' and 'site' both write the column 'x'",
        ),
        (
            ("treatment", "site"),
            {"treatment": "site"},
            "fields 'treatment' and 'site' both write the column 'site'",
        ),
    ],
)
def test_a_problem_with_the_fields_refuses_the_run(
    ds: Dataset,
    fields: tuple[str, ...],
    renames: dict[str, str] | None,
    message: str,
) -> None:
    _ = write_tags(ds, _table())

    with pytest.raises(ValueError, match=message):
        _ = run_feature(ds, _Stamp(fields, renames))


def test_three_fields_that_write_one_column_are_named_together() -> None:
    table = tag_table(
        {entry: {"treatment": "a", "site": "north", "age": 3} for entry in ENTRIES},
        {**TYPES, "age": "int"},
    )
    read = TagRead(
        ("treatment", "site", "age"),
        WRITES,
        (("treatment", "x"), ("site", "x"), ("age", "x")),
    )

    assert tag_read_problems(table, read) == [
        (
            "params.field_renames",
            "fields 'treatment', 'site' and 'age' all write the column 'x'",
        )
    ]


def test_a_tag_named_as_a_column_the_step_writes_refuses_the_run(ds: Dataset) -> None:
    named_frame = tag_table(
        {entry: {"frame": "x", "treatment": "a"} for entry in ENTRIES},
        {"frame": "text", "treatment": "categorical"},
    )
    _ = write_tags(ds, named_frame)

    with pytest.raises(
        ValueError,
        match=(
            "tag 'frame' has the name of a column that this step writes; "
            "rename the tag to read it"
        ),
    ):
        _ = run_feature(ds, _Stamp())


def test_an_unsaved_table_gives_the_run_id_of_the_table_once_written(
    ds: Dataset,
) -> None:
    table = _table()
    scope = Scope(entries=list(ENTRIES))

    planned, _ = resolve_feature_identity(
        ds, _Stamp(), scope=scope, tag_payload=tag_table_payload(table)
    )
    _ = write_tags(ds, table)
    from_revision, _ = resolve_feature_identity(ds, _Stamp(), scope=scope)
    result = run_feature(ds, _Stamp())

    assert planned == from_revision == result.run_id


def test_an_identity_of_a_reader_without_a_table_is_deferred(ds: Dataset) -> None:
    with pytest.raises(IdentityDeferred, match="tags"):
        _ = resolve_feature_identity(ds, _Stamp(), scope=Scope(entries=list(ENTRIES)))


def test_a_feature_without_the_hook_resolves_no_table(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        msg = "the series index was read"
        raise AssertionError(msg)

    monkeypatch.setattr(label_series_index, "read_label_series", refuse)
    feature = _Plain()

    _ = run_feature(ds, feature)
    _ = resolve_feature_identity(ds, _Plain(), scope=Scope(entries=list(ENTRIES)))

    assert "_tags" not in feature.lookups
    assert not (ds.base_dir / "tags").exists()


def _read(*names: str, revision: LabelRevisionRef | None = None) -> TagCompositionRead:
    return TagCompositionRead(sequence_tags=names, revision=revision)


def test_a_composition_read_holds_its_tags_sorted_and_once() -> None:
    assert _read("treatment", "site", "treatment").sequence_tags == (
        "site",
        "treatment",
    )


def test_the_tags_root_is_named_tags() -> None:
    assert TAGS_ROOT == "tags"


def test_an_entry_the_table_lacks_and_one_without_the_named_tags_share_a_digest() -> (
    None
):
    table = tag_table(
        {("g", "s1"): {"treatment": "a"}, ("g", "s2"): {"site": "north"}}, TYPES
    )
    absent: Entry = ("g", "elsewhere")

    digests = tag_compositions(table, _read("treatment"), [*ENTRIES, absent])

    assert digests[("g", "s2")] == digests[absent] == payload_digest(NO_TAG_VALUES)
    assert digests[("g", "s1")] != digests[absent]


def test_two_values_of_a_named_tag_have_two_digests() -> None:
    first = tag_compositions(_table(treatment="a"), _read("treatment"), ENTRIES)
    second = tag_compositions(_table(treatment="b"), _read("treatment"), ENTRIES)

    assert all(first[entry] != second[entry] for entry in ENTRIES)


def test_the_digest_of_an_entry_ignores_an_unnamed_tag() -> None:
    first = tag_compositions(_table(site="north"), _read("treatment"), ENTRIES)
    second = tag_compositions(_table(site="south"), _read("treatment"), ENTRIES)

    assert first == second


def _revision_ref(ds: Dataset, table: TagTable) -> LabelRevisionRef:
    revision = write_tags(ds, table)
    return LabelRevisionRef(
        key="dataset", origin_uuid=revision.origin_uuid, revision=revision.revision
    )


@pytest.mark.parametrize(
    ("roots", "given", "added"),
    [
        ((TAGS_ROOT,), True, True),
        ((TAGS_ROOT,), False, False),
        ((), True, False),
        (("arenas",), True, False),
    ],
)
def test_entry_compositions_add_tags_only_with_the_root_and_the_argument(
    ds: Dataset, roots: tuple[str, ...], given: bool, added: bool
) -> None:
    table = _table()
    read = _read("treatment", revision=_revision_ref(ds, table))

    found = entry_compositions(ds, ENTRIES, roots, tags=read if given else None)

    expected = tag_compositions(table, read, ENTRIES)
    assert {entry: cells.get(TAGS_ROOT) for entry, cells in found.items()} == (
        {entry: expected[entry] for entry in ENTRIES} if added else {}
    )


def test_entry_compositions_add_nothing_for_a_table_that_does_not_resolve(
    ds: Dataset,
) -> None:
    found = entry_compositions(ds, ENTRIES, (TAGS_ROOT,), tags=_read("treatment"))

    assert not any(TAGS_ROOT in cells for cells in found.values())


def test_entry_compositions_add_nothing_when_the_table_lacks_a_named_tag(
    ds: Dataset,
) -> None:
    _ = write_tags(ds, _table())

    found = entry_compositions(ds, ENTRIES, (TAGS_ROOT,), tags=_read("nothing"))

    assert not any(TAGS_ROOT in cells for cells in found.values())


class _ReadCount:
    """Counts the reads of a table file that :mod:`tag_reads` makes."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.reads = 0
        read = tag_reads.read_tag_table

        def counted(path: Path) -> TagTable:
            self.reads += 1
            return read(path)

        monkeypatch.setattr(tag_reads, "read_tag_table", counted)


def test_a_cached_table_is_read_once_for_two_calls(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    table = _table()
    _ = write_tags(ds, table)
    counted = _ReadCount(monkeypatch)

    first = cached_tag_table(ds, None)
    second = cached_tag_table(ds, None)

    assert first == second == table
    assert counted.reads == 1


def test_a_cached_table_is_read_again_after_a_revision_is_written(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = write_tags(ds, _table(treatment="a"))
    counted = _ReadCount(monkeypatch)
    before = cached_tag_table(ds, None)
    newer = _table(treatment="b")
    _ = write_tags(ds, newer)

    after = cached_tag_table(ds, None)

    assert before != after
    assert after == newer
    assert counted.reads == 2


def test_a_cached_table_is_read_again_after_its_payload_is_rewritten_in_place(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    revision = write_tags(ds, _table())
    counted = _ReadCount(monkeypatch)
    assert cached_tag_table(ds, None) == _table()

    revision.path.write_text("not a table", encoding="utf-8")

    assert cached_tag_table(ds, None) is None
    assert counted.reads == 1


def test_a_table_that_does_not_resolve_is_looked_for_once_until_a_file_changes(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    looked = 0
    real = tag_reads.resolve_tag_table

    def counted(
        dataset: Dataset, ref: LabelRevisionRef | None, *, kind: str
    ) -> tag_reads.ResolvedTagTable:
        nonlocal looked
        looked += 1
        return real(dataset, ref, kind=kind)

    monkeypatch.setattr(tag_reads, "resolve_tag_table", counted)

    assert cached_tag_table(ds, None) is None
    assert cached_tag_table(ds, None) is None
    assert looked == 1

    table = _table()
    _ = write_tags(ds, table)

    assert cached_tag_table(ds, None) == table
    assert looked == 2


def test_a_named_revision_stays_the_table_it_names_after_a_later_one(
    ds: Dataset,
) -> None:
    first = _table(treatment="a")
    ref = _revision_ref(ds, first)
    _ = write_tags(ds, _table(treatment="b"))

    assert cached_tag_table(ds, ref) == first


def test_a_cached_table_is_none_with_no_revision_indexed(ds: Dataset) -> None:
    assert cached_tag_table(ds, None) is None
    assert not (ds.base_dir / "tags").exists()


def test_a_cached_table_is_none_for_a_revision_that_is_not_indexed(
    ds: Dataset,
) -> None:
    _ = write_tags(ds, _table())

    assert cached_tag_table(ds, LabelRevisionRef(key="dataset", revision=9)) is None


def test_a_cached_table_is_none_for_a_file_that_changed_after_it_was_indexed(
    ds: Dataset,
) -> None:
    revision = write_tags(ds, _table())
    revision.path.write_text("not a table", encoding="utf-8")

    assert cached_tag_table(ds, None) is None


class _ScopedReader(PlainFeature):
    """A scope-dependent stand-in that reads an arena layout and the tags."""

    name = "tags-and-arenas-scoped"
    scope_dependent = True
    accepts_overlap = False
    consumed_roots: tuple[str, ...] = ("arenas", "tags")


def _scope(arenas: str, tags: str) -> ResolvedScope:
    return ResolvedScope(
        entries=set(ENTRIES),
        compositions={entry: {"arenas": arenas, "tags": tags} for entry in ENTRIES},
    )


def test_a_scoped_identity_moves_with_arenas_and_stays_with_tags() -> None:
    reader = _ScopedReader()
    base = compute_run_id(reader, None, None, _scope("layout-a", "values-a"))

    assert compute_run_id(reader, None, None, _scope("layout-a", "values-b")) == base
    assert compute_run_id(reader, None, None, _scope("layout-b", "values-a")) != base


def test_a_reader_that_declares_the_tags_root_has_no_root_problem() -> None:
    assert tag_root_problem(_Stamp()) is None


def test_a_feature_that_reads_no_tags_has_no_root_problem() -> None:
    assert tag_root_problem(_Plain()) is None


def test_a_reader_that_declares_no_tags_root_has_a_root_problem() -> None:
    assert tag_root_problem(_Undeclared()) == UNDECLARED


def test_a_run_of_a_reader_that_declares_no_tags_root_is_refused_before_the_table(
    ds: Dataset,
) -> None:
    with pytest.raises(ValueError, match=UNDECLARED):
        _ = run_feature(ds, _Undeclared())


def test_the_identity_of_a_reader_that_declares_no_tags_root_is_refused(
    ds: Dataset,
) -> None:
    _ = write_tags(ds, _table())

    with pytest.raises(ValueError, match=UNDECLARED):
        _ = resolve_feature_identity(
            ds, _Undeclared(), scope=Scope(entries=list(ENTRIES))
        )


def _scope_block(ds: Dataset, feature: _Stamp, run_id: str) -> dict[str, object]:
    params = json.loads((_run_root(ds, feature, run_id) / "params.json").read_text())
    return params["_scope"]


def test_a_run_records_each_entrys_tag_digest_and_the_root(ds: Dataset) -> None:
    table = _table()
    _ = write_tags(ds, table)
    feature = _Stamp()

    result = run_feature(ds, feature)

    storage = derive_storage_name(feature.name, feature.inputs.storage_suffix())
    expected = tag_compositions(table, _read("treatment"), ENTRIES)
    assert recorded_consumption(ds, storage, result.run_id or "") == {
        entry: ((TAGS_ROOT,), expected[entry]) for entry in ENTRIES
    }
    scope = _scope_block(ds, feature, result.run_id or "")
    assert scope["consumed_roots"] == [TAGS_ROOT]
    assert scope["compositions"] == {
        make_entry_key(*entry): {TAGS_ROOT: expected[entry]} for entry in ENTRIES
    }


def test_a_run_records_the_revision_it_read(ds: Dataset) -> None:
    revision = write_tags(ds, _table())
    feature = _Stamp(("treatment", "site"))

    result = run_feature(ds, feature)

    assert _scope_block(ds, feature, result.run_id or "")["tag_read"] == {
        "sequence_tags": ["site", "treatment"],
        "origin_uuid": ds.uuid or "",
        "revision": revision.revision,
    }


def test_a_run_pinned_to_an_older_revision_records_that_revision(ds: Dataset) -> None:
    _ = write_tags(ds, _table(treatment="a"))
    _ = write_tags(ds, _table(treatment="b"))
    feature = _Stamp()

    result = run_feature(
        ds, feature, tag_revision=LabelRevisionRef(key="dataset", revision=1)
    )

    tag_read = _scope_block(ds, feature, result.run_id or "")["tag_read"]
    assert isinstance(tag_read, dict)
    assert tag_read["revision"] == 1
    assert (
        _output(ds, feature, result.run_id or "", ("g", "s1"))["treatment"].tolist()
        == ["a"] * 40
    )


def test_a_run_that_reads_no_tags_records_no_tag_read(ds: Dataset) -> None:
    feature = _Plain()

    result = run_feature(ds, feature)

    storage = derive_storage_name(feature.name, feature.inputs.storage_suffix())
    params = json.loads(
        (feature_run_root(ds, storage, result.run_id or "") / "params.json").read_text()
    )
    assert "tag_read" not in params["_scope"]


def test_a_run_reads_the_table_once(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = write_tags(ds, _table())
    counted = _ReadCount(monkeypatch)

    _ = run_feature(ds, _Stamp())

    assert counted.reads == 1
