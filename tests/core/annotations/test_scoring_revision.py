"""A scoring's events are saved as a revision of the ``behavior`` series, and only a
change of the events makes a new one."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from mosaic.core.annotations.behavior_events import (
    BehaviorEventSet,
    behavior_events_payload,
    read_behavior_events,
)
from mosaic.core.annotations.projection import write_scoring_revision
from mosaic.core.dataset import Dataset
from mosaic.core.manifest import LabelsScanSource
from mosaic.core.pipeline.label_series import LabelRevisionRef
from mosaic.core.pipeline.label_series_index import (
    SeriesRevision,
    read_label_series,
    read_revision_manifest,
    resolve_series_refs,
    revision_export,
)
from tests.helpers import event_set, make_dataset, write_revision

_CSV = b"sequence,event\nday1-cage3,chase\n"


def _moved(events: BehaviorEventSet) -> BehaviorEventSet:
    """*events* with the first event of the first sequence ending a frame later."""
    first, *rest = events.sequences
    event, *others = first.events
    moved = replace(event, end_frame=event.end_frame + 1)
    return replace(
        events,
        sequences=(replace(first, events=(moved, *others)), *rest),
    )


def _save(
    ds: Dataset, events: BehaviorEventSet, csv: bytes = _CSV, key: str = "7"
) -> SeriesRevision:
    return write_scoring_revision(
        ds, scoring_key=key, events=events, csv=csv, origin={"dolt_commit": "c"}
    )


def test_a_first_save_writes_the_payload_the_csv_and_the_manifest(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "52", name="project")
    events = event_set(sequences=2)

    saved = _save(ds, events)

    revision_dir = ds.get_root("labels_raw") / "behavior" / "7" / "rev1"
    assert (saved.series, saved.key) == ("behavior", "7")
    assert (saved.revision, saved.written) == (1, True)
    assert saved.path == revision_dir / "events.mosaic.json"
    assert saved.path.read_bytes() == behavior_events_payload(events)
    assert read_behavior_events(saved.path) == events
    assert (revision_dir / "events.csv").read_bytes() == _CSV
    assert revision_export(saved.path, "events.csv") == revision_dir / "events.csv"
    manifest = json.loads((revision_dir / "manifest.json").read_text())
    assert manifest["origin"] == {"dolt_commit": "c"}
    index = read_label_series(ds, "behavior")
    assert len(index) == 1
    event_count = sum(len(sequence.events) for sequence in events.sequences)
    assert (event_count, len(events.sequences)) == (5, 2), "the two counts differ"
    assert int(index["n_records"].iloc[0]) == event_count


def test_a_save_of_the_same_events_writes_nothing(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "52", name="project")
    first = _save(ds, event_set())

    again = write_scoring_revision(
        ds,
        scoring_key="7",
        events=event_set(),
        csv=_CSV,
        origin={"dolt_commit": "other"},
    )

    assert (again.revision, again.written) == (1, False)
    assert again.digest == first.digest
    assert not (first.path.parent.parent / "rev2").exists()
    assert len(read_label_series(ds, "behavior")) == 1


def test_a_changed_event_is_the_next_revision(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "52", name="project")
    events = event_set()
    first = _save(ds, events)
    before = first.path.read_bytes()

    second = _save(ds, _moved(events))

    assert (second.revision, second.written) == (2, True)
    assert second.path == first.path.parent.parent / "rev2" / "events.mosaic.json"
    assert first.path.read_bytes() == before, "a revision is never rewritten"


def test_a_changed_csv_alone_writes_nothing(tmp_path: Path) -> None:
    """A rename in the scoring changes the CSV's text and no event."""
    ds = make_dataset(tmp_path / "52", name="project")
    first = _save(ds, event_set())

    again = _save(ds, event_set(), csv=b"sequence,event\nday1-cage3,renamed\n")

    assert (again.revision, again.written) == (1, False)
    assert (first.path.parent / "events.csv").read_bytes() == _CSV
    assert not (first.path.parent.parent / "rev2").exists()


def test_each_scoring_is_its_own_key(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "52", name="project")

    one = write_revision(ds, "7", event_set())
    other = write_revision(ds, "8", event_set())

    assert (one.revision, other.revision) == (1, 1)
    assert one.path.parent.parent.name == "7" and other.path.parent.parent.name == "8"


def test_a_scan_claims_the_revision_and_a_reference_resolves_it(
    tmp_path: Path,
) -> None:
    project = make_dataset(tmp_path / "52", name="project")
    _ = write_revision(project, "7", event_set())
    saved = write_revision(project, "7", _moved(event_set()))
    library = make_dataset(tmp_path / "libraries" / "7", name="library")
    library.add_scan_source(
        LabelsScanSource(
            id="p52-7",
            path=str(project.get_root("labels_raw") / "behavior" / "7"),
            files=("rev2/events.mosaic.json",),
            series="behavior",
        )
    )
    _ = library.scan_labels()

    rows = read_label_series(library, "behavior")
    assert [int(revision) for revision in rows["revision"]] == [2]
    assert rows.iloc[0]["origin_uuid"] == project.uuid
    (resolved,) = resolve_series_refs(
        library,
        "behavior",
        (LabelRevisionRef(key="7", revision=2),),
        kind="any-op",
    )
    assert (resolved.key, resolved.revision) == ("7", 2)
    assert resolved.digest == saved.digest
    assert resolved.payload.read_bytes() == saved.path.read_bytes()
    assert read_revision_manifest(resolved.payload).n_records == 4
