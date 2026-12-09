"""The ``sleap_slp_events`` label converter reads a SLEAP labels file's bouts.

Each test writes its file with ``sleap_io.save_slp``. None is recorded. A class is
a behavior, or a union of several, and a row is a directed pair of tracks or one
track. Under the default layout a row is labeled where every class is scored on it,
and every frame of a labeled row that no bout covers is an explicit ``none`` event.
Under ``layout="multi_label"`` the file keeps bouts and scored ranges, and each class
is scored on its own.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from mosaic.behavior.label_library import sleap_slp_events as converter_module
from mosaic.behavior.label_library.sleap_slp_events import (
    SleapSlpEventsConverter,
    SleapSlpEventsParams,
)
from mosaic.core.helpers import UNLABELED
from mosaic.core.label_converter import LabelEntry, get_label_converter
from mosaic.core.multi_label import (
    MULTI_LABEL_FORMAT,
    MultiLabelFile,
    multi_label_rows,
)
from mosaic.core.pipeline.loading import labels_for_rows
from mosaic.core.pipeline.types import GroundTruthLabelsSource
from mosaic.core.track_library.safe_load import (
    LIMIT_VARIABLE,
    TRUST_VARIABLE,
    UnsafeRawFileError,
)
from mosaic.core.track_library.sleap_slp import load_slp, track_ids
from tests.helpers import (
    SlpEvent,
    SlpInstance,
    run_fresh,
    slp_labels,
    write_pkg_slp,
    write_slp,
)
from tests.helpers.slp_labels import ImageFormat

pytest.importorskip("sleap_io")

if TYPE_CHECKING:
    from sleap_io.model.labels import Labels

TRACKS = ("mouse1", "mouse2")
N_FRAMES = 10
RAW_ROW = {"group": "lab", "sequence": "clip"}
SCORED = "behaviors_labeled"
BOUTS = "original_bouts"

NO_MEMBERS: list[str] = []

Row = tuple[int, int]

DENSE_BYTES = 1000 * 2 * (1 + 4 + 4 + 8 + 16)
"""1000 frames and 2 rows of one class. Per frame and row: a mask byte, a label, a
frame and two ids of 4 bytes each, and the copies that the payload joins."""


def _file(
    tmp_path: Path,
    events: Sequence[SlpEvent] = (),
    *,
    scored: object | None = None,
    tracks: Sequence[str] = TRACKS,
    event_types: Sequence[str] = (),
    n_frames: int = N_FRAMES,
    bouts: object | None = None,
) -> Path:
    """A labels file of *n_frames* frames, with *events*, the scored list and the
    provenance bouts."""
    frames = {
        frame: [SlpInstance(name, [(float(frame), 0.0)]) for name in tracks]
        for frame in range(n_frames)
    }
    provenance: dict[str, object] = {}
    if scored is not None:
        provenance[SCORED] = scored
    if bouts is not None:
        provenance[BOUTS] = bouts
    labels = slp_labels(
        frames,
        nodes=("nose",),
        tracks=tracks,
        events=events,
        event_types=event_types,
        provenance=provenance,
    )
    return write_slp(tmp_path / "clip.slp", labels)


def _convert(path: Path, **params: object) -> LabelEntry:
    """The one entry that the converter reads from *path*."""
    converter = SleapSlpEventsConverter()
    built = SleapSlpEventsParams.model_validate(params)
    (entry,) = converter.convert(path, built, RAW_ROW)
    return entry


def _rows(entry: LabelEntry) -> dict[Row, dict[int, int]]:
    """The label of each frame of each row that the entry's events name."""
    payload = entry.payload
    frames = np.asarray(payload["frames"]).tolist()
    labels = np.asarray(payload["labels"]).tolist()
    ids = np.asarray(payload["individual_ids"]).reshape(-1, 2).tolist()
    rows: dict[Row, dict[int, int]] = {}
    for frame, label, (first, second) in zip(frames, labels, ids, strict=True):
        by_frame = rows.setdefault((first, second), {})
        assert frame not in by_frame, f"row {(first, second)} has frame {frame} twice"
        by_frame[frame] = label
    return rows


@pytest.mark.parametrize("image_format", ["png", "hdf5"])
def test_a_package_converts_to_the_bouts_of_the_plain_file(
    tmp_path: Path, image_format: ImageFormat
) -> None:
    frames = {
        frame: [SlpInstance(name, [(float(frame), 0.0)]) for name in TRACKS]
        for frame in range(N_FRAMES)
    }
    labels = slp_labels(
        frames,
        nodes=("nose",),
        tracks=TRACKS,
        events=[SlpEvent("approach", "mouse1", "mouse2", 2, 4)],
    )
    plain = write_slp(tmp_path / "clip.slp", labels)
    package = write_pkg_slp(tmp_path / "clip.pkg.slp", labels, image_format)

    expected = _convert(plain, classes=["approach"], directed="pair")
    entry = _convert(package, classes=["approach"], directed="pair")

    assert _rows(entry) == _rows(expected)
    assert _row_labels(_rows(entry)[0, 1]) == [0, 0, 1, 1, 1, 0, 0, 0, 0, 0]
    assert entry.n_frames == expected.n_frames


def _bout(
    action: str, subject: str, target: str | None, start: int, end: int
) -> SlpEvent:
    return SlpEvent(action, subject, target, start, end)


def _row_labels(rows: Mapping[int, int], n_frames: int = N_FRAMES) -> list[int]:
    return [rows[frame] for frame in range(n_frames)]


class TestBouts:
    def test_a_bout_covers_its_first_and_last_frame(self, tmp_path: Path) -> None:
        path = _file(tmp_path, [_bout("approach", "mouse1", "mouse2", 2, 4)])

        rows = _rows(_convert(path, classes=["approach"], directed="pair"))

        assert _row_labels(rows[0, 1]) == [0, 0, 1, 1, 1, 0, 0, 0, 0, 0]
        assert _row_labels(rows[1, 0]) == [0] * N_FRAMES

    def test_a_one_frame_bout_labels_one_frame(self, tmp_path: Path) -> None:
        path = _file(tmp_path, [_bout("approach", "mouse1", "mouse2", 5, 5)])

        rows = _rows(_convert(path, classes=["approach"], directed="pair"))

        assert _row_labels(rows[0, 1]).count(1) == 1
        assert rows[0, 1][5] == 1

    def test_a_bout_past_the_last_frame_stops_there(self, tmp_path: Path) -> None:
        path = _file(tmp_path, [_bout("approach", "mouse1", "mouse2", 8, 14)])

        entry = _convert(path, classes=["approach"], directed="pair")

        assert _row_labels(_rows(entry)[0, 1]) == [0] * 8 + [1, 1]
        assert entry.n_frames == N_FRAMES

    def test_classes_take_ids_in_order_and_none_is_zero(self, tmp_path: Path) -> None:
        path = _file(
            tmp_path,
            [
                _bout("attack", "mouse1", "mouse2", 1, 2),
                _bout("approach", "mouse1", "mouse2", 5, 6),
            ],
        )

        entry = _convert(path, classes=["approach", "attack"], directed="pair")

        assert _row_labels(_rows(entry)[0, 1]) == [0, 2, 2, 0, 0, 1, 1, 0, 0, 0]
        assert entry.label_ids == (0, 1, 2)
        assert entry.label_names == ("none", "approach", "attack")

    def test_an_unlisted_event_type_is_not_a_bout(self, tmp_path: Path) -> None:
        path = _file(
            tmp_path,
            [
                _bout("approach", "mouse1", "mouse2", 1, 2),
                _bout("chase", "mouse1", "mouse2", 5, 6),
                _bout("rear", "mouse1", None, 5, 6),
            ],
        )

        rows = _rows(_convert(path, classes=["approach"], directed="pair"))

        assert _row_labels(rows[0, 1]) == [0, 1, 1, 0, 0, 0, 0, 0, 0, 0]

    def test_the_background_is_recorded_as_unlabeled(self, tmp_path: Path) -> None:
        path = _file(tmp_path, event_types=["approach"])

        entry = _convert(path, classes=["approach"], directed="pair")

        assert int(np.asarray(entry.payload["background_id"])) == -1
        assert entry.payload["label_format"] == "individual_pair_v1"
        assert (entry.group, entry.sequence) == ("lab", "clip")


class TestSelf:
    def test_a_self_directed_bout_labels_the_row_of_its_mouse(
        self, tmp_path: Path
    ) -> None:
        path = _file(tmp_path, [_bout("rear", "mouse2", None, 3, 4)])

        rows = _rows(_convert(path, classes=["rear"], directed="self"))

        assert set(rows) == {(0, -1), (1, -1)}
        assert _row_labels(rows[1, -1]) == [0, 0, 0, 1, 1, 0, 0, 0, 0, 0]
        assert _row_labels(rows[0, -1]) == [0] * N_FRAMES

    def test_a_pair_event_of_a_listed_type_is_refused_under_self(
        self, tmp_path: Path
    ) -> None:
        path = _file(tmp_path, [_bout("rear", "mouse1", "mouse2", 3, 4)])

        with pytest.raises(ValueError, match=r"'rear'.*directed at another track"):
            _ = _convert(path, classes=["rear"], directed="self")

    def test_a_self_event_of_a_listed_type_is_refused_under_pair(
        self, tmp_path: Path
    ) -> None:
        path = _file(tmp_path, [_bout("approach", "mouse1", None, 3, 4)])

        with pytest.raises(ValueError, match=r"'approach'.*directed at no track"):
            _ = _convert(path, classes=["approach"], directed="pair")


class TestScoredRows:
    def test_without_a_key_every_row_of_every_track_is_labeled(
        self, tmp_path: Path
    ) -> None:
        path = _file(
            tmp_path,
            tracks=("mouse1", "mouse2", "mouse3"),
            event_types=["approach", "rear"],
        )

        pairs = _rows(_convert(path, classes=["approach"], directed="pair"))
        singles = _rows(_convert(path, classes=["rear"], directed="self"))

        assert set(pairs) == {(a, b) for a in range(3) for b in range(3) if a != b}
        assert set(singles) == {(0, -1), (1, -1), (2, -1)}

    def test_only_the_scored_rows_carry_events(self, tmp_path: Path) -> None:
        path = _file(
            tmp_path,
            [_bout("approach", "mouse1", "mouse2", 2, 3)],
            scored=["mouse1,mouse2,approach"],
        )

        entry = _convert(path, classes=["approach"], directed="pair", scored_key=SCORED)

        rows = _rows(entry)
        assert set(rows) == {(0, 1)}
        assert sorted(rows[0, 1]) == list(range(N_FRAMES))
        assert _row_labels(rows[0, 1]) == [0, 0, 1, 1, 0, 0, 0, 0, 0, 0]
        assert int(np.asarray(entry.payload["background_id"])) == -1

    def test_a_bout_on_an_unscored_row_is_not_read(self, tmp_path: Path) -> None:
        path = _file(
            tmp_path,
            [
                _bout("approach", "mouse1", "mouse2", 2, 3),
                _bout("approach", "mouse2", "mouse1", 4, 5),
            ],
            scored=["mouse1,mouse2,approach"],
        )

        rows = _rows(
            _convert(path, classes=["approach"], directed="pair", scored_key=SCORED)
        )

        assert set(rows) == {(0, 1)}

    def test_a_row_is_scored_only_when_every_class_is(self, tmp_path: Path) -> None:
        path = _file(
            tmp_path,
            [],
            event_types=["approach", "attack"],
            scored=[
                "mouse1,mouse2,approach",
                "mouse1,mouse2,attack",
                "mouse2,mouse1,approach",
            ],
        )

        rows = _rows(
            _convert(
                path,
                classes=["approach", "attack"],
                directed="pair",
                scored_key=SCORED,
            )
        )

        assert set(rows) == {(0, 1)}

    def test_a_union_is_scored_when_any_member_is(self, tmp_path: Path) -> None:
        path = _file(
            tmp_path,
            [
                _bout("sniff", "mouse1", "mouse2", 1, 2),
                _bout("sniffface", "mouse1", "mouse2", 6, 7),
                _bout("sniffgenital", "mouse2", "mouse1", 4, 4),
            ],
            event_types=["sniffbody"],
            scored=["mouse1,mouse2,sniffface", "mouse2,mouse1,sniffbody"],
        )
        union = {
            "name": "sniffall",
            "members": ["sniff", "sniffbody", "sniffface", "sniffgenital"],
        }

        entry = _convert(path, classes=[union], directed="pair", scored_key=SCORED)

        rows = _rows(entry)
        assert set(rows) == {(0, 1), (1, 0)}
        assert _row_labels(rows[0, 1]) == [0, 1, 1, 0, 0, 0, 1, 1, 0, 0]
        assert rows[1, 0][4] == 1
        assert entry.label_names == ("none", "sniffall")

    def test_a_self_row_is_scored_by_the_self_triplet(self, tmp_path: Path) -> None:
        path = _file(
            tmp_path,
            [_bout("rear", "mouse1", None, 0, 1)],
            event_types=["rear"],
            scored=["mouse1,self,rear", "mouse2,mouse1,approach"],
        )

        rows = _rows(
            _convert(path, classes=["rear"], directed="self", scored_key=SCORED)
        )

        assert set(rows) == {(0, -1)}

    def test_an_empty_scored_list_labels_no_row(self, tmp_path: Path) -> None:
        path = _file(
            tmp_path,
            [_bout("approach", "mouse1", "mouse2", 2, 3)],
            scored=[],
        )

        entry = _convert(path, classes=["approach"], directed="pair", scored_key=SCORED)

        assert np.asarray(entry.payload["frames"]).size == 0
        assert (entry.group, entry.sequence) == ("lab", "clip")

    def test_a_class_scored_in_no_triplet_labels_no_row(self, tmp_path: Path) -> None:
        path = _file(
            tmp_path,
            [_bout("attack", "mouse1", "mouse2", 2, 3)],
            scored=["mouse1,mouse2,attack"],
        )

        entry = _convert(path, classes=["approach"], directed="pair", scored_key=SCORED)

        assert np.asarray(entry.payload["frames"]).size == 0

    @pytest.mark.parametrize(
        "spelling",
        [
            pytest.param(["mouse1,mouse2,approach"], id="list"),
            pytest.param(json.dumps(["mouse1,mouse2,approach"]), id="json"),
            pytest.param(repr(["mouse1,mouse2,approach"]), id="python-list-text"),
        ],
    )
    def test_the_scored_list_reads_as_a_list_or_the_text_of_one(
        self, tmp_path: Path, spelling: object
    ) -> None:
        path = _file(
            tmp_path,
            [_bout("approach", "mouse1", "mouse2", 2, 3)],
            scored=spelling,
        )

        rows = _rows(
            _convert(path, classes=["approach"], directed="pair", scored_key=SCORED)
        )

        assert set(rows) == {(0, 1)}
        assert rows[0, 1][2] == 1


class TestTrackIds:
    def test_a_row_is_named_by_the_id_the_track_converter_writes(
        self, tmp_path: Path
    ) -> None:
        tracks = ("mouse3", "mouse1", "mouse2")
        path = _file(
            tmp_path,
            [_bout("approach", "mouse1", "mouse2", 2, 3)],
            tracks=tracks,
        )
        ids = track_ids(load_slp(path))

        rows = _rows(_convert(path, classes=["approach"], directed="pair"))

        assert ids == {"mouse3": 0, "mouse1": 1, "mouse2": 2}
        assert rows[ids["mouse1"], ids["mouse2"]][2] == 1
        assert rows[ids["mouse2"], ids["mouse1"]][2] == 0
        assert len(rows) == 6


class TestRefusals:
    def test_an_unknown_class_name_is_refused(self, tmp_path: Path) -> None:
        path = _file(tmp_path, [_bout("approach", "mouse1", "mouse2", 2, 3)])

        with pytest.raises(ValueError, match=r"'cuddle'.*event types"):
            _ = _convert(path, classes=["approach", "cuddle"], directed="pair")

    def test_a_scored_class_name_the_file_lacks_is_refused(
        self, tmp_path: Path
    ) -> None:
        path = _file(
            tmp_path,
            [_bout("attack", "mouse1", "mouse2", 2, 3)],
            scored=["mouse1,mouse2,approach"],
        )

        with pytest.raises(ValueError, match=r"'approach'.*event types"):
            _ = _convert(path, classes=["approach"], directed="pair", scored_key=SCORED)

    def test_a_scored_class_of_a_type_without_bouts_is_all_negative(
        self, tmp_path: Path
    ) -> None:
        path = _file(
            tmp_path,
            [_bout("attack", "mouse1", "mouse2", 2, 3)],
            event_types=["approach"],
            scored=["mouse1,mouse2,approach"],
        )

        rows = _rows(
            _convert(path, classes=["approach"], directed="pair", scored_key=SCORED)
        )

        assert _row_labels(rows[0, 1]) == [0] * N_FRAMES

    def test_a_misspelled_member_is_refused_where_a_sibling_is_scored(
        self, tmp_path: Path
    ) -> None:
        path = _file(
            tmp_path,
            [_bout("sniffface", "mouse1", "mouse2", 2, 3)],
            event_types=["sniff"],
            scored=["mouse1,mouse2,sniff", "mouse1,mouse2,sniffface"],
        )
        union = {"name": "sniffall", "members": ["sniff", "sniffbody", "snifface"]}

        with pytest.raises(ValueError) as refusal:
            _ = _convert(path, classes=[union], directed="pair", scored_key=SCORED)

        message = str(refusal.value)
        assert "'sniffall'" in message
        assert "'sniffbody'" in message or "'snifface'" in message
        assert path.name in message

    def test_a_member_the_file_lacks_is_refused_where_only_a_sibling_is_scored(
        self, tmp_path: Path
    ) -> None:
        path = _file(
            tmp_path,
            [_bout("sniff", "mouse1", "mouse2", 2, 3)],
            scored=["mouse1,mouse2,sniff"],
        )
        union = {"name": "sniffall", "members": ["sniff", "sniffbody"]}

        with pytest.raises(ValueError, match=r"'sniffall'.*'sniffbody'"):
            _ = _convert(path, classes=[union], directed="pair", scored_key=SCORED)

    def test_a_union_of_types_the_file_lacks_converts_where_it_scores_none(
        self, tmp_path: Path
    ) -> None:
        path = _file(
            tmp_path,
            [_bout("attack", "mouse1", "mouse2", 2, 3)],
            scored=["mouse1,mouse2,attack"],
        )
        union = {"name": "sniffall", "members": ["sniff", "sniffbody"]}

        entry = _convert(path, classes=[union], directed="pair", scored_key=SCORED)

        assert np.asarray(entry.payload["frames"]).size == 0

    def test_a_scored_member_of_the_catalog_may_have_no_bout(
        self, tmp_path: Path
    ) -> None:
        path = _file(
            tmp_path,
            [_bout("sniff", "mouse1", "mouse2", 2, 3)],
            event_types=["sniffface"],
            scored=["mouse1,mouse2,sniff"],
        )
        union = {"name": "sniffall", "members": ["sniff", "sniffface"]}

        rows = _rows(
            _convert(path, classes=[union], directed="pair", scored_key=SCORED)
        )

        assert _row_labels(rows[0, 1]) == [0, 0, 1, 1, 0, 0, 0, 0, 0, 0]

    def test_a_key_the_provenance_lacks_is_refused(self, tmp_path: Path) -> None:
        path = _file(tmp_path, [_bout("approach", "mouse1", "mouse2", 2, 3)])

        with pytest.raises(
            ValueError, match=r"provenance has no key 'behaviors_labeled'"
        ):
            _ = _convert(path, classes=["approach"], directed="pair", scored_key=SCORED)

    @pytest.mark.parametrize(
        ("scored", "message"),
        [
            pytest.param("not a list", "list", id="text-of-no-list"),
            pytest.param(7, "list", id="number"),
            pytest.param([3], "triplet", id="item-not-text"),
            pytest.param(["mouse1,mouse2"], "triplet", id="two-parts"),
            pytest.param(["mouse1,mouse1,approach"], "triplet", id="agent-is-target"),
            pytest.param(["mouse1,mouse9,approach"], "mouse9", id="target-no-track"),
            pytest.param(["mouse9,mouse1,approach"], "mouse9", id="agent-no-track"),
            pytest.param(["self,mouse1,approach"], "'self'", id="self-as-agent"),
            pytest.param("{[]}", "list", id="text-of-no-list-braces"),
            pytest.param("[{[]}]", "list", id="text-python-cannot-evaluate"),
            pytest.param(
                "[" * 25_000 + "]" * 25_000, "not a list", id="text-nested-too-deep"
            ),
        ],
    )
    def test_a_scored_value_that_is_no_list_of_triplets_is_refused(
        self, tmp_path: Path, scored: object, message: str
    ) -> None:
        path = _file(tmp_path, scored=scored, event_types=["approach"])

        with pytest.raises(ValueError, match=message):
            _ = _convert(path, classes=["approach"], directed="pair", scored_key=SCORED)

    def test_self_is_no_agent_under_self(self, tmp_path: Path) -> None:
        path = _file(tmp_path, scored=["self,mouse1,rear"], event_types=["rear"])

        with pytest.raises(ValueError, match=r"'self'.*lacks"):
            _ = _convert(path, classes=["rear"], directed="self", scored_key=SCORED)

    def test_a_bout_that_ends_before_it_starts_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = _file(tmp_path, [_bout("approach", "mouse1", "mouse2", 5, 6)])
        labels = load_slp(path)
        object.__setattr__(labels.events[0], "end_frame", 3)

        def altered(_path: Path) -> Labels:
            return labels

        monkeypatch.setattr(converter_module, "load_slp", altered)

        with pytest.raises(ValueError, match=r"'approach'.*5-3.*ends before"):
            _ = _convert(path, classes=["approach"], directed="pair")

    def test_an_event_of_no_track_is_refused(self, tmp_path: Path) -> None:
        path = _file(tmp_path, [_bout("approach", "mouse1", "mouse2", 2, 3)])
        labels = load_slp(path)
        labels.events[0].subject = None
        written = write_slp(tmp_path / "frame_level.slp", labels)

        with pytest.raises(ValueError, match=r"'approach'.*names no track"):
            _ = _convert(written, classes=["approach"], directed="pair")

    @pytest.mark.parametrize(
        ("start", "end", "message"),
        [(-2, 3, "starts before frame 0"), (5, 3, "ends before it starts")],
    )
    def test_a_malformed_bout_on_an_unscored_row_is_refused(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        start: int,
        end: int,
        message: str,
    ) -> None:
        path = _file(
            tmp_path,
            [_bout("approach", "mouse2", "mouse1", 4, 5)],
            scored=["mouse1,mouse2,approach"],
        )
        labels = load_slp(path)
        object.__setattr__(labels.events[0], "start_frame", start)
        object.__setattr__(labels.events[0], "end_frame", end)

        def altered(_path: Path) -> Labels:
            return labels

        monkeypatch.setattr(converter_module, "load_slp", altered)

        with pytest.raises(ValueError, match=message):
            _ = _convert(path, classes=["approach"], directed="pair", scored_key=SCORED)


class TestProvenanceBouts:
    """With ``events_key`` set, the bouts are the rows of a provenance list."""

    def _both(
        self, tmp_path: Path, bouts: object, scored: object | None = None
    ) -> Path:
        """A file whose events and provenance rows disagree."""
        return _file(
            tmp_path,
            [_bout("approach", "mouse1", "mouse2", 7, 8)],
            event_types=["approach", "attack", "rear"],
            bouts=bouts,
            scored=scored,
        )

    def test_unset_reads_the_events_and_set_reads_the_rows(
        self, tmp_path: Path
    ) -> None:
        path = self._both(tmp_path, [["mouse1", "mouse2", "approach", 2, 5]])

        events = _rows(_convert(path, classes=["approach"], directed="pair"))
        rows = _rows(
            _convert(path, classes=["approach"], directed="pair", events_key=BOUTS)
        )

        assert _row_labels(events[0, 1]) == [0] * 7 + [1, 1, 0]
        assert _row_labels(rows[0, 1]) == [0, 0, 1, 1, 1, 0, 0, 0, 0, 0]
        assert _row_labels(rows[1, 0]) == [0] * N_FRAMES

    def test_the_stop_frame_is_exclusive(self, tmp_path: Path) -> None:
        path = self._both(
            tmp_path,
            [
                ["mouse1", "mouse2", "approach", 2, 3],
                ["mouse2", "mouse1", "approach", 5, 6],
            ],
        )

        rows = _rows(
            _convert(path, classes=["approach"], directed="pair", events_key=BOUTS)
        )

        assert rows[0, 1][2] == 1
        assert rows[0, 1][3] == 0
        assert _row_labels(rows[1, 0]).count(1) == 1
        assert rows[1, 0][5] == 1

    def test_the_file_events_are_not_read(self, tmp_path: Path) -> None:
        path = _file(
            tmp_path,
            [_bout("approach", "mouse1", None, 3, 4)],
            event_types=["approach"],
            bouts=[],
        )

        rows = _rows(
            _convert(path, classes=["approach"], directed="pair", events_key=BOUTS)
        )

        assert _row_labels(rows[0, 1]) == [0] * N_FRAMES

    def test_a_self_directed_row_has_the_target_self(self, tmp_path: Path) -> None:
        path = self._both(tmp_path, [["mouse2", "self", "rear", 3, 5]])

        rows = _rows(
            _convert(path, classes=["rear"], directed="self", events_key=BOUTS)
        )

        assert _row_labels(rows[1, -1]) == [0, 0, 0, 1, 1, 0, 0, 0, 0, 0]
        assert _row_labels(rows[0, -1]) == [0] * N_FRAMES

    @pytest.mark.parametrize(
        "spelling",
        [
            pytest.param([["mouse1", "mouse2", "approach", 2, 4]], id="list"),
            pytest.param([("mouse1", "mouse2", "approach", 2, 4)], id="tuples"),
            pytest.param(
                json.dumps([["mouse1", "mouse2", "approach", 2, 4]]), id="json"
            ),
            pytest.param(
                repr([["mouse1", "mouse2", "approach", 2, 4]]), id="python-list-text"
            ),
        ],
    )
    def test_the_rows_read_as_a_list_or_the_text_of_one(
        self, tmp_path: Path, spelling: object
    ) -> None:
        path = self._both(tmp_path, spelling)

        rows = _rows(
            _convert(path, classes=["approach"], directed="pair", events_key=BOUTS)
        )

        assert _row_labels(rows[0, 1]) == [0, 0, 1, 1, 0, 0, 0, 0, 0, 0]

    def test_a_bout_of_an_unlisted_type_is_not_a_bout(self, tmp_path: Path) -> None:
        path = self._both(
            tmp_path,
            [
                ["mouse1", "mouse2", "approach", 1, 3],
                ["mouse1", "mouse2", "attack", 5, 7],
            ],
        )

        rows = _rows(
            _convert(path, classes=["approach"], directed="pair", events_key=BOUTS)
        )

        assert _row_labels(rows[0, 1]) == [0, 1, 1, 0, 0, 0, 0, 0, 0, 0]

    def test_a_bout_past_the_last_frame_stops_there(self, tmp_path: Path) -> None:
        path = self._both(tmp_path, [["mouse1", "mouse2", "approach", 8, 40]])

        entry = _convert(path, classes=["approach"], directed="pair", events_key=BOUTS)

        assert _row_labels(_rows(entry)[0, 1]) == [0] * 8 + [1, 1]
        assert entry.n_frames == N_FRAMES

    def test_a_union_covers_the_bouts_of_its_members(self, tmp_path: Path) -> None:
        path = _file(
            tmp_path,
            event_types=["sniff", "sniffface"],
            bouts=[
                ["mouse1", "mouse2", "sniff", 1, 3],
                ["mouse1", "mouse2", "sniffface", 6, 8],
            ],
        )
        union = {"name": "sniffall", "members": ["sniff", "sniffface"]}

        rows = _rows(_convert(path, classes=[union], directed="pair", events_key=BOUTS))

        assert _row_labels(rows[0, 1]) == [0, 1, 1, 0, 0, 0, 1, 1, 0, 0]

    def test_the_scored_triplets_choose_the_rows(self, tmp_path: Path) -> None:
        path = self._both(
            tmp_path,
            [
                ["mouse1", "mouse2", "approach", 2, 4],
                ["mouse2", "mouse1", "approach", 2, 4],
            ],
            scored=["mouse1,mouse2,approach"],
        )

        rows = _rows(
            _convert(
                path,
                classes=["approach"],
                directed="pair",
                scored_key=SCORED,
                events_key=BOUTS,
            )
        )

        assert set(rows) == {(0, 1)}
        assert _row_labels(rows[0, 1]) == [0, 0, 1, 1, 0, 0, 0, 0, 0, 0]

    def test_a_scored_class_with_no_bout_is_all_negative(self, tmp_path: Path) -> None:
        path = self._both(
            tmp_path,
            [["mouse1", "mouse2", "attack", 2, 4]],
            scored=["mouse1,mouse2,approach"],
        )

        rows = _rows(
            _convert(
                path,
                classes=["approach"],
                directed="pair",
                scored_key=SCORED,
                events_key=BOUTS,
            )
        )

        assert _row_labels(rows[0, 1]) == [0] * N_FRAMES

    def test_an_empty_list_has_no_bout(self, tmp_path: Path) -> None:
        path = self._both(tmp_path, [])

        rows = _rows(
            _convert(path, classes=["approach"], directed="pair", events_key=BOUTS)
        )

        assert _row_labels(rows[0, 1]) == [0] * N_FRAMES

    def test_the_vocabulary_is_the_event_types_of_the_file(
        self, tmp_path: Path
    ) -> None:
        path = self._both(tmp_path, [["mouse1", "mouse2", "approach", 2, 4]])

        with pytest.raises(ValueError, match=r"'cuddle'.*event types"):
            _ = _convert(
                path,
                classes=["approach", "cuddle"],
                directed="pair",
                events_key=BOUTS,
            )

    def test_the_rows_do_not_widen_the_vocabulary(self, tmp_path: Path) -> None:
        path = _file(
            tmp_path,
            [_bout("approach", "mouse1", "mouse2", 1, 2)],
            bouts=[["mouse1", "mouse2", "attack", 2, 4]],
        )

        with pytest.raises(ValueError, match=r"'attack'.*event types"):
            _ = _convert(path, classes=["attack"], directed="pair", events_key=BOUTS)

    def test_overlap_refuses_and_priority_keeps_the_first(self, tmp_path: Path) -> None:
        path = self._both(
            tmp_path,
            [
                ["mouse1", "mouse2", "approach", 2, 6],
                ["mouse1", "mouse2", "attack", 4, 8],
            ],
        )
        options = {
            "classes": ["approach", "attack"],
            "directed": "pair",
            "events_key": BOUTS,
        }

        with pytest.raises(ValueError, match="frames 4-5"):
            _ = _convert(path, **options)
        rows = _rows(_convert(path, overlap="priority", **options))

        assert _row_labels(rows[0, 1]) == [0, 0, 1, 1, 1, 1, 2, 2, 0, 0]

    @pytest.mark.parametrize(
        ("row", "directed", "message"),
        [
            pytest.param(
                ["mouse1", "mouse2", "approach", 1, 3],
                "self",
                "directed at another track",
                id="pair-bout-under-self",
            ),
            pytest.param(
                ["mouse1", "self", "approach", 1, 3],
                "pair",
                "directed at no track",
                id="self-bout-under-pair",
            ),
            pytest.param(
                ["mouse1", "mouse2", "approach", -2, 3],
                "pair",
                "starts before frame 0",
                id="before-frame-0",
            ),
            pytest.param(
                ["mouse1", "mouse2", "approach", 5, 4],
                "pair",
                "stops at or before it starts",
                id="stop-before-start",
            ),
            pytest.param(
                ["mouse1", "mouse2", "approach", 5, 5],
                "pair",
                "stops at or before it starts",
                id="empty",
            ),
        ],
    )
    def test_a_malformed_bout_of_a_listed_type_is_refused(
        self, tmp_path: Path, row: list[object], directed: str, message: str
    ) -> None:
        path = self._both(tmp_path, [row])

        with pytest.raises(ValueError, match=message) as refusal:
            _ = _convert(
                path, classes=["approach"], directed=directed, events_key=BOUTS
            )

        assert path.name in str(refusal.value)
        assert BOUTS in str(refusal.value)

    def test_a_malformed_bout_on_an_unscored_row_is_refused(
        self, tmp_path: Path
    ) -> None:
        path = self._both(
            tmp_path,
            [["mouse2", "mouse1", "approach", 5, 3]],
            scored=["mouse1,mouse2,approach"],
        )

        with pytest.raises(ValueError, match="stops at or before it starts"):
            _ = _convert(
                path,
                classes=["approach"],
                directed="pair",
                scored_key=SCORED,
                events_key=BOUTS,
            )

    def test_a_key_the_provenance_lacks_is_refused(self, tmp_path: Path) -> None:
        path = _file(tmp_path, event_types=["approach"])

        with pytest.raises(ValueError, match=rf"{path.name}.*no key {BOUTS!r}"):
            _ = _convert(path, classes=["approach"], directed="pair", events_key=BOUTS)

    @pytest.mark.parametrize(
        ("bouts", "message"),
        [
            pytest.param("not a list", "list", id="text-of-no-list"),
            pytest.param(7, "list", id="number"),
            pytest.param("{[]}", "list", id="text-of-no-list-braces"),
            pytest.param([3], "5", id="item-not-a-row"),
            pytest.param(["mouse1,mouse2,approach"], "5", id="item-is-text"),
            pytest.param([["mouse1", "mouse2", "approach", 1]], "5", id="four-items"),
            pytest.param(
                [["mouse1", "mouse2", "approach", 1, 3, 9]], "5", id="six-items"
            ),
            pytest.param(
                [["mouse9", "mouse2", "approach", 1, 3]], "mouse9", id="agent-no-track"
            ),
            pytest.param(
                [["mouse1", "mouse9", "approach", 1, 3]], "mouse9", id="target-no-track"
            ),
            pytest.param(
                [["self", "mouse2", "approach", 1, 3]], "'self'", id="self-as-agent"
            ),
            pytest.param(
                [["mouse1", "mouse1", "approach", 1, 3]],
                "both agent and target",
                id="agent-is-target",
            ),
            pytest.param(
                [["mouse1", "mouse2", "cuddle", 1, 3]], "'cuddle'", id="unknown-action"
            ),
            pytest.param(
                [["mouse1", "mouse2", "approach", 1.5, 3]], "frame", id="float-start"
            ),
            pytest.param(
                [["mouse1", "mouse2", "approach", 1, "3"]], "frame", id="text-stop"
            ),
            pytest.param(
                [["mouse1", "mouse2", "approach", True, 3]], "frame", id="bool-start"
            ),
            pytest.param(
                [["mouse1", "mouse2", 4, 1, 3]], "action", id="action-not-text"
            ),
        ],
    )
    def test_a_value_that_is_no_list_of_bout_rows_is_refused(
        self, tmp_path: Path, bouts: object, message: str
    ) -> None:
        path = _file(tmp_path, event_types=["approach"], bouts=bouts)

        with pytest.raises(ValueError, match=message) as refusal:
            _ = _convert(path, classes=["approach"], directed="pair", events_key=BOUTS)

        assert path.name in str(refusal.value)
        assert BOUTS in str(refusal.value)

    def test_a_row_of_an_unlisted_type_is_still_checked(self, tmp_path: Path) -> None:
        path = self._both(tmp_path, [["mouse9", "mouse2", "attack", 1, 3]])

        with pytest.raises(ValueError, match="mouse9"):
            _ = _convert(path, classes=["approach"], directed="pair", events_key=BOUTS)


class TestMissingEvents:
    """``missing_events="events"`` reads a file without the key from its events."""

    def _events_only(self, tmp_path: Path) -> Path:
        return _file(
            tmp_path,
            [_bout("approach", "mouse1", "mouse2", 2, 4)],
            event_types=["approach"],
        )

    def test_a_file_without_the_key_reads_its_own_events(self, tmp_path: Path) -> None:
        path = self._events_only(tmp_path)
        options = {"classes": ["approach"], "directed": "pair"}

        fallback = _convert(path, events_key=BOUTS, missing_events="events", **options)
        unset = _convert(path, **options)

        assert _rows(fallback) == _rows(unset)
        assert _row_labels(_rows(fallback)[0, 1]) == [0, 0, 1, 1, 1, 0, 0, 0, 0, 0]
        assert fallback.label_names == unset.label_names

    def test_a_file_with_the_key_still_reads_its_rows(self, tmp_path: Path) -> None:
        path = _file(
            tmp_path,
            [_bout("approach", "mouse1", "mouse2", 7, 8)],
            event_types=["approach"],
            bouts=[["mouse1", "mouse2", "approach", 1, 3]],
        )

        rows = _rows(
            _convert(
                path,
                classes=["approach"],
                directed="pair",
                events_key=BOUTS,
                missing_events="events",
            )
        )

        assert _row_labels(rows[0, 1]) == [0, 1, 1, 0, 0, 0, 0, 0, 0, 0]

    def test_a_missing_key_is_refused_by_default(self, tmp_path: Path) -> None:
        path = self._events_only(tmp_path)

        with pytest.raises(ValueError, match=rf"no key {BOUTS!r}"):
            _ = _convert(path, classes=["approach"], directed="pair", events_key=BOUTS)

    @pytest.mark.parametrize(
        ("bouts", "message"),
        [
            pytest.param("not a list", "list", id="no-list"),
            pytest.param([["mouse1", "mouse2", "approach", 1]], "5", id="short-row"),
            pytest.param(
                [["mouse9", "mouse2", "approach", 1, 3]], "mouse9", id="no-track"
            ),
        ],
    )
    def test_a_malformed_key_is_refused_under_events(
        self, tmp_path: Path, bouts: object, message: str
    ) -> None:
        path = _file(tmp_path, event_types=["approach"], bouts=bouts)

        with pytest.raises(ValueError, match=message):
            _ = _convert(
                path,
                classes=["approach"],
                directed="pair",
                events_key=BOUTS,
                missing_events="events",
            )


class TestDenseSize:
    """A frame index that the file sets freely cannot size an unbounded table."""

    @pytest.fixture(autouse=True)
    def untrusted(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(TRUST_VARIABLE, raising=False)

    @staticmethod
    def _sparse(tmp_path: Path, frame: int) -> Path:
        labels = slp_labels(
            {frame: [SlpInstance("mouse1", [(1.0, 2.0)])]},
            nodes=("nose",),
            tracks=TRACKS,
            event_types=["approach"],
        )
        return write_slp(tmp_path / "clip.slp", labels)

    def test_a_frame_index_that_needs_labels_past_the_limit_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = self._sparse(tmp_path, 3_000_000)
        monkeypatch.setenv(LIMIT_VARIABLE, "200000")

        with pytest.raises(UnsafeRawFileError, match="as masks and label arrays"):
            _ = _convert(path, classes=["approach"], directed="pair")

    def test_the_labels_fit_a_limit_at_their_size(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = self._sparse(tmp_path, 999)
        monkeypatch.setenv(LIMIT_VARIABLE, str(DENSE_BYTES))

        _ = _convert(path, classes=["approach"], directed="pair")

    def test_the_labels_count_every_array_they_allocate(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = self._sparse(tmp_path, 999)
        monkeypatch.setenv(LIMIT_VARIABLE, str(DENSE_BYTES - 1))

        with pytest.raises(UnsafeRawFileError, match="as masks and label arrays"):
            _ = _convert(path, classes=["approach"], directed="pair")


class TestOverlap:
    def _overlapping(self, tmp_path: Path) -> Path:
        return _file(
            tmp_path,
            [
                _bout("approach", "mouse1", "mouse2", 2, 5),
                _bout("attack", "mouse1", "mouse2", 4, 7),
            ],
        )

    def test_refuse_names_the_frames(self, tmp_path: Path) -> None:
        path = self._overlapping(tmp_path)

        with pytest.raises(ValueError) as refusal:
            _ = _convert(
                path,
                classes=["approach", "attack"],
                directed="pair",
                overlap="refuse",
            )

        message = str(refusal.value)
        assert "frames 4-5" in message
        assert "'approach'" in message
        assert "'attack'" in message

    def test_refuse_is_the_default(self, tmp_path: Path) -> None:
        path = self._overlapping(tmp_path)

        with pytest.raises(ValueError, match="frames 4-5"):
            _ = _convert(path, classes=["approach", "attack"], directed="pair")

    @pytest.mark.parametrize(
        ("classes", "expected"),
        [
            pytest.param(
                ["approach", "attack"],
                [0, 0, 1, 1, 1, 1, 2, 2, 0, 0],
                id="approach-first",
            ),
            pytest.param(
                ["attack", "approach"],
                [0, 0, 2, 2, 1, 1, 1, 1, 0, 0],
                id="attack-first",
            ),
        ],
    )
    def test_priority_keeps_the_class_listed_first(
        self, tmp_path: Path, classes: list[str], expected: list[int]
    ) -> None:
        path = self._overlapping(tmp_path)

        rows = _rows(
            _convert(path, classes=classes, directed="pair", overlap="priority")
        )

        assert _row_labels(rows[0, 1]) == expected

    def test_bouts_of_other_rows_do_not_overlap(self, tmp_path: Path) -> None:
        path = _file(
            tmp_path,
            [
                _bout("approach", "mouse1", "mouse2", 2, 5),
                _bout("attack", "mouse2", "mouse1", 2, 5),
            ],
        )

        rows = _rows(_convert(path, classes=["approach", "attack"], directed="pair"))

        assert rows[0, 1][3] == 1
        assert rows[1, 0][3] == 2

    def test_two_bouts_of_one_class_may_overlap(self, tmp_path: Path) -> None:
        path = _file(
            tmp_path,
            [
                _bout("sniff", "mouse1", "mouse2", 2, 5),
                _bout("sniffface", "mouse1", "mouse2", 4, 7),
            ],
        )
        union = {"name": "sniffall", "members": ["sniff", "sniffface"]}

        rows = _rows(_convert(path, classes=[union], directed="pair"))

        assert _row_labels(rows[0, 1]) == [0, 0, 1, 1, 1, 1, 1, 1, 0, 0]


class TestAbsentMembers:
    """``absent="allow"`` lets a union list members that a file does not hold."""

    UNION: dict[str, object] = {
        "name": "sniffall",
        "members": ["sniff", "sniffbody", "sniffface"],
    }
    ALLOWING: dict[str, object] = {**UNION, "absent": "allow"}

    def _file(
        self,
        tmp_path: Path,
        *,
        scored: object | None = None,
        event_types: Sequence[str] = (),
        bouts: object | None = None,
    ) -> Path:
        """A file of the members ``sniff`` and ``sniffface``, with one bout of each."""
        return _file(
            tmp_path,
            [
                _bout("sniff", "mouse1", "mouse2", 1, 2),
                _bout("sniffface", "mouse1", "mouse2", 6, 7),
            ],
            scored=scored,
            event_types=event_types,
            bouts=bouts,
        )

    def test_a_member_the_file_lacks_is_refused_by_default(
        self, tmp_path: Path
    ) -> None:
        path = self._file(tmp_path)

        with pytest.raises(ValueError, match=r"'sniffall'.*'sniffbody'.*event types"):
            _ = _convert(path, classes=[self.UNION], directed="pair")

    def test_refuse_spelled_out_is_the_default(self, tmp_path: Path) -> None:
        path = self._file(tmp_path)
        union = {**self.UNION, "absent": "refuse"}

        with pytest.raises(ValueError, match=r"'sniffall'.*'sniffbody'.*event types"):
            _ = _convert(path, classes=[union], directed="pair")

    def test_an_allowed_member_the_file_lacks_has_no_bouts(
        self, tmp_path: Path
    ) -> None:
        path = self._file(tmp_path)

        entry = _convert(path, classes=[self.ALLOWING], directed="pair")

        rows = _rows(entry)
        assert _row_labels(rows[0, 1]) == [0, 1, 1, 0, 0, 0, 1, 1, 0, 0]
        assert _row_labels(rows[1, 0]) == [0] * N_FRAMES
        assert entry.label_names == ("none", "sniffall")

    def test_the_labels_are_those_of_the_union_of_its_present_members(
        self, tmp_path: Path
    ) -> None:
        path = self._file(tmp_path)
        present = {"name": "sniffall", "members": ["sniff", "sniffface"]}

        allowing = _convert(path, classes=[self.ALLOWING], directed="pair")
        listing_present = _convert(path, classes=[present], directed="pair")

        assert _rows(allowing) == _rows(listing_present)

    def test_a_scored_present_member_scores_the_row(self, tmp_path: Path) -> None:
        path = self._file(
            tmp_path,
            scored=["mouse1,mouse2,sniffface", "mouse2,mouse1,attack"],
            event_types=["attack"],
        )

        rows = _rows(
            _convert(path, classes=[self.ALLOWING], directed="pair", scored_key=SCORED)
        )

        assert set(rows) == {(0, 1)}
        assert rows[0, 1][6] == 1

    def test_a_class_scored_by_an_absent_member_alone_is_still_scored(
        self, tmp_path: Path
    ) -> None:
        path = self._file(tmp_path, scored=["mouse1,mouse2,sniffbody"])

        rows = _rows(
            _convert(path, classes=[self.ALLOWING], directed="pair", scored_key=SCORED)
        )

        assert set(rows) == {(0, 1)}
        assert _row_labels(rows[0, 1]) == [0, 1, 1, 0, 0, 0, 1, 1, 0, 0]

    def test_a_class_with_every_member_absent_is_refused_where_it_is_scored(
        self, tmp_path: Path
    ) -> None:
        path = _file(tmp_path, [_bout("attack", "mouse1", "mouse2", 2, 3)])
        misspelled = {
            "name": "sniffall",
            "members": ["snif", "sniffbody"],
            "absent": "allow",
        }

        with pytest.raises(ValueError, match=r"'sniffall'.*'snif'.*'sniffbody'"):
            _ = _convert(path, classes=[misspelled], directed="pair")

    def test_a_scored_class_with_every_member_absent_is_refused_under_a_key(
        self, tmp_path: Path
    ) -> None:
        path = _file(
            tmp_path,
            [_bout("attack", "mouse1", "mouse2", 2, 3)],
            scored=["mouse1,mouse2,sniffbody"],
        )
        misspelled = {
            "name": "sniffall",
            "members": ["snif", "sniffbody"],
            "absent": "allow",
        }

        with pytest.raises(ValueError, match=r"'sniffall'.*'snif'.*'sniffbody'"):
            _ = _convert(path, classes=[misspelled], directed="pair", scored_key=SCORED)

    def test_a_class_the_file_scores_on_no_row_still_converts(
        self, tmp_path: Path
    ) -> None:
        path = _file(
            tmp_path,
            [_bout("attack", "mouse1", "mouse2", 2, 3)],
            scored=["mouse1,mouse2,attack"],
        )

        entry = _convert(
            path, classes=[self.ALLOWING], directed="pair", scored_key=SCORED
        )

        assert np.asarray(entry.payload["frames"]).size == 0

    def test_a_plain_string_class_is_unchanged(self, tmp_path: Path) -> None:
        path = self._file(tmp_path)

        with pytest.raises(ValueError, match=r"'cuddle'.*event types"):
            _ = _convert(path, classes=["sniff", "cuddle"], directed="pair")

        rows = _rows(_convert(path, classes=["sniff"], directed="pair"))
        assert _row_labels(rows[0, 1]) == [0, 1, 1, 0, 0, 0, 0, 0, 0, 0]

    def test_absent_applies_to_the_class_that_sets_it(self, tmp_path: Path) -> None:
        path = self._file(tmp_path)

        with pytest.raises(ValueError, match=r"'rest'.*'nap'"):
            _ = _convert(
                path,
                classes=[
                    self.ALLOWING,
                    {"name": "rest", "members": ["sniff", "nap"]},
                ],
                directed="pair",
            )

    def test_the_vocabulary_is_the_file_types_under_events_key(
        self, tmp_path: Path
    ) -> None:
        path = self._file(
            tmp_path,
            event_types=["sniff", "sniffface"],
            bouts=[["mouse2", "mouse1", "sniffface", 3, 5]],
        )

        rows = _rows(
            _convert(path, classes=[self.ALLOWING], directed="pair", events_key=BOUTS)
        )
        with pytest.raises(ValueError, match="'sniffbody'"):
            _ = _convert(path, classes=[self.UNION], directed="pair", events_key=BOUTS)

        assert _row_labels(rows[1, 0]) == [0, 0, 0, 1, 1, 0, 0, 0, 0, 0]
        assert _row_labels(rows[0, 1]) == [0] * N_FRAMES

    def test_an_action_outside_the_file_types_is_refused_under_events_key(
        self, tmp_path: Path
    ) -> None:
        path = self._file(tmp_path, bouts=[["mouse1", "mouse2", "sniffbody", 3, 5]])

        with pytest.raises(ValueError, match="'sniffbody'.*event types"):
            _ = _convert(
                path, classes=[self.ALLOWING], directed="pair", events_key=BOUTS
            )

    def test_a_file_without_the_key_reads_its_events_with_missing_events(
        self, tmp_path: Path
    ) -> None:
        path = self._file(tmp_path)

        rows = _rows(
            _convert(
                path,
                classes=[self.ALLOWING],
                directed="pair",
                events_key=BOUTS,
                missing_events="events",
            )
        )

        assert _row_labels(rows[0, 1]) == [0, 1, 1, 0, 0, 0, 1, 1, 0, 0]


class TestParams:
    def test_a_plain_name_and_its_own_union_are_one_recipe(self) -> None:
        plain = SleapSlpEventsParams.model_validate(
            {"classes": ["approach"], "directed": "pair"}
        )
        spelled = SleapSlpEventsParams.model_validate(
            {
                "classes": [{"name": "approach", "members": ["approach"]}],
                "directed": "pair",
            }
        )

        assert plain.identity_dump() == spelled.identity_dump()

    @pytest.mark.parametrize(
        "change",
        [
            {"classes": ["attack"]},
            {"classes": [{"name": "approach", "members": ["approach", "attack"]}]},
            {"directed": "self"},
            {"scored_key": SCORED},
            {"overlap": "priority"},
            {"events_key": BOUTS},
        ],
    )
    def test_every_field_enters_the_identity(self, change: dict[str, object]) -> None:
        base: dict[str, object] = {"classes": ["approach"], "directed": "pair"}

        assert (
            SleapSlpEventsParams.model_validate({**base, **change}).identity_dump()
            != SleapSlpEventsParams.model_validate(base).identity_dump()
        )

    def test_defaults(self) -> None:
        params = SleapSlpEventsParams.model_validate(
            {"classes": ["approach"], "directed": "pair"}
        )

        assert params.scored_key is None
        assert params.events_key is None
        assert params.missing_events == "refuse"
        assert params.overlap == "refuse"

    def test_an_unset_events_key_leaves_the_identity_as_it_was(self) -> None:
        unset = SleapSlpEventsParams.model_validate(
            {"classes": ["approach"], "directed": "pair"}
        )
        named = SleapSlpEventsParams.model_validate(
            {"classes": ["approach"], "directed": "pair", "events_key": BOUTS}
        )

        assert "events_key" not in unset.identity_dump()
        assert "missing_events" not in unset.identity_dump()
        assert "missing_events" not in named.identity_dump()
        assert named.identity_dump()["events_key"] == BOUTS

    def test_an_unset_layout_leaves_the_identity_as_it_was(self) -> None:
        unset = SleapSlpEventsParams.model_validate(
            {"classes": ["approach"], "directed": "pair"}
        )
        named = SleapSlpEventsParams.model_validate(
            {"classes": ["approach"], "directed": "pair", "layout": "classes"}
        )
        multi = SleapSlpEventsParams.model_validate(
            {"classes": ["approach"], "directed": "pair", "layout": "multi_label"}
        )

        assert unset.layout == "classes"
        assert "layout" not in unset.identity_dump()
        assert named.identity_dump() == unset.identity_dump()
        assert multi.identity_dump()["layout"] == "multi_label"
        assert multi.identity_dump() != unset.identity_dump()

    def test_directed_both_enters_the_identity(self) -> None:
        base: dict[str, object] = {"classes": ["approach"], "layout": "multi_label"}

        both = SleapSlpEventsParams.model_validate({**base, "directed": "both"})
        pair = SleapSlpEventsParams.model_validate({**base, "directed": "pair"})

        assert both.identity_dump()["directed"] == "both"
        assert both.identity_dump() != pair.identity_dump()

    def test_directed_both_is_refused_under_classes(self) -> None:
        with pytest.raises(ValidationError, match=r"directed='both'.*multi_label"):
            _ = SleapSlpEventsParams.model_validate(
                {"classes": ["approach"], "directed": "both"}
            )

    def test_priority_is_refused_under_multi_label(self) -> None:
        with pytest.raises(ValidationError, match=r"overlap='priority'.*multi_label"):
            _ = SleapSlpEventsParams.model_validate(
                {
                    "classes": ["approach"],
                    "directed": "pair",
                    "layout": "multi_label",
                    "overlap": "priority",
                }
            )

    def test_the_payload_format_follows_the_layout(self) -> None:
        converter = SleapSlpEventsConverter()
        classes = SleapSlpEventsParams.model_validate(
            {"classes": ["approach"], "directed": "pair"}
        )
        multi = SleapSlpEventsParams.model_validate(
            {"classes": ["approach"], "directed": "pair", "layout": "multi_label"}
        )

        assert converter.payload_format(classes) == "individual_pair_v1"
        assert converter.payload_format(multi) == MULTI_LABEL_FORMAT

    def test_a_layout_outside_the_closed_set_is_refused(self) -> None:
        with pytest.raises(ValidationError):
            _ = SleapSlpEventsParams.model_validate(
                {"classes": ["approach"], "directed": "pair", "layout": "dense"}
            )

    def test_missing_events_enters_the_identity_when_set(self) -> None:
        base: dict[str, object] = {
            "classes": ["approach"],
            "directed": "pair",
            "events_key": BOUTS,
        }

        refusing = SleapSlpEventsParams.model_validate(base)
        falling_back = SleapSlpEventsParams.model_validate(
            {**base, "missing_events": "events"}
        )

        assert falling_back.identity_dump()["missing_events"] == "events"
        assert falling_back.identity_dump() != refusing.identity_dump()

    def test_the_default_absent_leaves_the_identity_as_it_was(self) -> None:
        plain = SleapSlpEventsParams.model_validate(
            {"classes": ["approach"], "directed": "pair"}
        )
        spelled = SleapSlpEventsParams.model_validate(
            {
                "classes": [{"name": "approach", "members": ["approach"]}],
                "directed": "pair",
            }
        )
        refusing = SleapSlpEventsParams.model_validate(
            {
                "classes": [
                    {"name": "approach", "members": ["approach"], "absent": "refuse"}
                ],
                "directed": "pair",
            }
        )

        assert plain.identity_dump()["classes"] == [
            {"name": "approach", "members": ["approach"]}
        ]
        assert refusing.identity_dump() == plain.identity_dump()
        assert spelled.identity_dump() == plain.identity_dump()

    def test_a_set_absent_enters_the_identity(self) -> None:
        refusing = SleapSlpEventsParams.model_validate(
            {
                "classes": [{"name": "u", "members": ["a", "b"]}],
                "directed": "pair",
            }
        )
        allowing = SleapSlpEventsParams.model_validate(
            {
                "classes": [{"name": "u", "members": ["a", "b"], "absent": "allow"}],
                "directed": "pair",
            }
        )

        assert allowing.identity_dump() != refusing.identity_dump()
        assert allowing.identity_dump()["classes"] == [
            {"name": "u", "members": ["a", "b"], "absent": "allow"}
        ]

    def test_absent_is_only_allow_or_refuse(self) -> None:
        with pytest.raises(ValidationError):
            _ = SleapSlpEventsParams.model_validate(
                {
                    "classes": [{"name": "u", "members": ["a"], "absent": "skip"}],
                    "directed": "pair",
                }
            )

    def test_missing_events_without_an_events_key_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="events_key"):
            _ = SleapSlpEventsParams.model_validate(
                {
                    "classes": ["approach"],
                    "directed": "pair",
                    "missing_events": "events",
                }
            )

    def test_the_default_missing_events_needs_no_events_key(self) -> None:
        params = SleapSlpEventsParams.model_validate(
            {"classes": ["approach"], "directed": "pair", "missing_events": "refuse"}
        )

        assert params.missing_events == "refuse"

    @pytest.mark.parametrize(
        "bad",
        [
            pytest.param({"classes": []}, id="no-class"),
            pytest.param({"classes": ["a", "a"]}, id="repeated-name"),
            pytest.param({"classes": ["none"]}, id="none-is-reserved"),
            pytest.param(
                {"classes": [{"name": "u", "members": NO_MEMBERS}]}, id="no-member"
            ),
            pytest.param(
                {"classes": [{"name": "u", "members": ["a", "a"]}]},
                id="repeated-member",
            ),
            pytest.param({"classes": [""]}, id="empty-name"),
            pytest.param({"directed": "both"}, id="directed"),
            pytest.param({"overlap": "first"}, id="overlap"),
            pytest.param({"scored_key": ""}, id="empty-key"),
            pytest.param({"events_key": ""}, id="empty-events-key"),
            pytest.param(
                {"events_key": BOUTS, "missing_events": "skip"}, id="missing-events"
            ),
        ],
    )
    def test_a_value_outside_the_closed_sets_is_refused(
        self, bad: dict[str, object]
    ) -> None:
        with pytest.raises(ValidationError):
            _ = SleapSlpEventsParams.model_validate(
                {"classes": ["approach"], "directed": "pair", **bad}
            )

    def test_directed_is_required(self) -> None:
        with pytest.raises(ValidationError):
            _ = SleapSlpEventsParams.model_validate({"classes": ["approach"]})


class TestMultiLabel:
    """``layout="multi_label"`` writes bouts and scored ranges, one triple at a time."""

    TRIPLES = ["mouse1,mouse2,approach", "mouse1,mouse2,attack", "mouse1,mouse3,attack"]

    @staticmethod
    def _save(tmp_path: Path, entry: LabelEntry) -> Path:
        path = tmp_path / "labels.npz"
        arrays = {key: np.asarray(value) for key, value in entry.payload.items()}
        np.savez(path, allow_pickle=False, **arrays)
        return path

    def _file_of(self, tmp_path: Path, entry: LabelEntry) -> MultiLabelFile:
        return MultiLabelFile.from_npz(self._save(tmp_path, entry))

    def _values(
        self, tmp_path: Path, entry: LabelEntry, row: Row, n_frames: int = N_FRAMES
    ) -> dict[str, list[int]]:
        """Each behavior's value on every frame of *row*."""
        matrix = multi_label_rows(
            self._save(tmp_path, entry),
            np.arange(n_frames),
            np.tile(np.asarray(row), (n_frames, 1)),
        )
        return {
            name: matrix.values[:, column].tolist()
            for column, name in enumerate(matrix.label_names)
        }

    @staticmethod
    def _convert_multi(path: Path, **params: object) -> LabelEntry:
        return _convert(path, layout="multi_label", **params)

    def test_the_entry_is_a_multi_label_file_of_the_classes(
        self, tmp_path: Path
    ) -> None:
        path = _file(
            tmp_path,
            [_bout("approach", "mouse1", "mouse2", 2, 4)],
            event_types=["attack"],
        )

        entry = self._convert_multi(
            path, classes=["approach", "attack"], directed="pair"
        )

        file = self._file_of(tmp_path, entry)
        assert entry.payload["label_format"] == MULTI_LABEL_FORMAT
        assert (entry.group, entry.sequence) == ("lab", "clip")
        assert entry.label_ids == (1, 2)
        assert entry.label_names == ("approach", "attack")
        assert file.label_ids.tolist() == [1, 2]
        assert file.label_names.tolist() == ["approach", "attack"]
        assert entry.n_frames == file.n_frames == N_FRAMES
        assert not {"labels", "frames", "individual_ids", "background_id"} & set(
            entry.payload
        )

    def test_each_triple_is_scored_on_its_own(self, tmp_path: Path) -> None:
        path = _file(
            tmp_path,
            [
                _bout("approach", "mouse1", "mouse2", 2, 3),
                _bout("attack", "mouse1", "mouse3", 5, 6),
            ],
            tracks=("mouse1", "mouse2", "mouse3"),
            scored=self.TRIPLES,
        )

        entry = self._convert_multi(
            path, classes=["approach", "attack"], directed="pair", scored_key=SCORED
        )

        scored_on_mouse2 = self._values(tmp_path, entry, (0, 1))
        assert scored_on_mouse2["approach"] == [0, 0, 1, 1, 0, 0, 0, 0, 0, 0]
        assert scored_on_mouse2["attack"] == [0] * N_FRAMES
        scored_on_mouse3 = self._values(tmp_path, entry, (0, 2))
        assert scored_on_mouse3["approach"] == [UNLABELED] * N_FRAMES
        assert scored_on_mouse3["attack"] == [0, 0, 0, 0, 0, 1, 1, 0, 0, 0]
        unscored = self._values(tmp_path, entry, (1, 0))
        assert set(unscored["approach"] + unscored["attack"]) == {UNLABELED}

    def test_a_triple_is_written_once_however_many_members_score_it(
        self, tmp_path: Path
    ) -> None:
        path = _file(
            tmp_path,
            [_bout("smell", "mouse1", "mouse2", 3, 4)],
            event_types=["sniff"],
            scored=["mouse1,mouse2,sniff", "mouse1,mouse2,smell"],
        )

        entry = self._convert_multi(
            path,
            classes=[{"name": "sniffall", "members": ["sniff", "smell"]}],
            directed="pair",
            scored_key=SCORED,
        )

        file = self._file_of(tmp_path, entry)
        assert file.scored_individual.tolist() == [0]
        assert file.scored_target.tolist() == [1]
        assert file.scored_label.tolist() == [1]
        assert (file.scored_start_frame.tolist(), file.scored_end_frame.tolist()) == (
            [0],
            [N_FRAMES],
        )
        assert self._values(tmp_path, entry, (0, 1))["sniffall"] == [
            0,
            0,
            0,
            1,
            1,
            0,
            0,
            0,
            0,
            0,
        ]

    def test_overlapping_bouts_are_kept(self, tmp_path: Path) -> None:
        path = _file(
            tmp_path,
            [
                _bout("approach", "mouse1", "mouse2", 2, 5),
                _bout("attack", "mouse1", "mouse2", 4, 7),
                _bout("approach", "mouse1", "mouse2", 5, 8),
            ],
        )
        params = {"classes": ["approach", "attack"], "directed": "pair"}

        entry = self._convert_multi(path, **params)

        values = self._values(tmp_path, entry, (0, 1))
        assert values["approach"] == [0, 0, 1, 1, 1, 1, 1, 1, 1, 0]
        assert values["attack"] == [0, 0, 0, 0, 1, 1, 1, 1, 0, 0]
        assert len(self._file_of(tmp_path, entry).seg_label) == 3
        with pytest.raises(ValueError, match="cover frames 4-7"):
            _ = _convert(path, **params)

    def test_without_a_key_every_class_is_scored_on_every_row(
        self, tmp_path: Path
    ) -> None:
        path = _file(
            tmp_path,
            tracks=("mouse1", "mouse2", "mouse3"),
            event_types=["approach", "attack"],
        )

        entry = self._convert_multi(
            path, classes=["approach", "attack"], directed="pair"
        )

        file = self._file_of(tmp_path, entry)
        scored = set(
            zip(
                file.scored_individual.tolist(),
                file.scored_target.tolist(),
                file.scored_label.tolist(),
                strict=True,
            )
        )
        assert scored == {
            (first, second, label)
            for first in range(3)
            for second in range(3)
            if first != second
            for label in (1, 2)
        }

    def test_events_key_bouts_are_read_as_the_classes_layout_reads_them(
        self, tmp_path: Path
    ) -> None:
        path = _file(
            tmp_path,
            event_types=["approach"],
            bouts=[["mouse1", "mouse2", "approach", 2, 5]],
        )

        entry = self._convert_multi(
            path, classes=["approach"], directed="pair", events_key=BOUTS
        )

        assert self._values(tmp_path, entry, (0, 1))["approach"] == [
            0,
            0,
            1,
            1,
            1,
            0,
            0,
            0,
            0,
            0,
        ]

    def test_both_scores_pair_and_self_rows_in_one_file(self, tmp_path: Path) -> None:
        path = _file(
            tmp_path,
            [
                _bout("approach", "mouse1", "mouse2", 1, 2),
                _bout("rear", "mouse2", None, 6, 7),
            ],
            scored=["mouse1,mouse2,approach", "mouse2,self,rear"],
        )

        entry = self._convert_multi(
            path, classes=["approach", "rear"], directed="both", scored_key=SCORED
        )

        pair = self._values(tmp_path, entry, (0, 1))
        assert pair["approach"][1:3] == [1, 1]
        assert set(pair["rear"]) == {UNLABELED}
        single = self._values(tmp_path, entry, (1, -1))
        assert single["rear"] == [0, 0, 0, 0, 0, 0, 1, 1, 0, 0]
        assert set(single["approach"]) == {UNLABELED}

    def test_the_other_directions_triplets_are_not_scored(self, tmp_path: Path) -> None:
        path = _file(
            tmp_path,
            [_bout("rear", "mouse2", None, 6, 7)],
            scored=["mouse1,mouse2,approach", "mouse2,self,rear"],
        )

        entry = self._convert_multi(
            path, classes=["approach", "rear"], directed="self", scored_key=SCORED
        )

        file = self._file_of(tmp_path, entry)
        assert list(zip(file.scored_individual, file.scored_target, strict=True)) == [
            (1, UNLABELED)
        ]

    def test_a_bout_on_an_unscored_row_is_left_out(self, tmp_path: Path) -> None:
        path = _file(
            tmp_path,
            [
                _bout("approach", "mouse1", "mouse2", 2, 3),
                _bout("approach", "mouse2", "mouse1", 4, 5),
                _bout("attack", "mouse1", "mouse2", 4, 5),
            ],
            scored=["mouse1,mouse2,approach"],
        )

        entry = self._convert_multi(
            path, classes=["approach", "attack"], directed="pair", scored_key=SCORED
        )

        file = self._file_of(tmp_path, entry)
        assert file.seg_individual.tolist() == [0]
        assert file.seg_target.tolist() == [1]
        assert file.seg_label.tolist() == [1]

    def test_a_bout_stops_at_the_last_frame_and_a_later_bout_is_dropped(
        self, tmp_path: Path
    ) -> None:
        path = _file(
            tmp_path,
            [
                _bout("approach", "mouse1", "mouse2", 8, 14),
                _bout("attack", "mouse1", "mouse2", N_FRAMES, N_FRAMES + 2),
            ],
        )

        entry = self._convert_multi(
            path, classes=["approach", "attack"], directed="pair"
        )

        file = self._file_of(tmp_path, entry)
        assert file.seg_label.tolist() == [1]
        assert file.seg_start_frame.tolist() == [8]
        assert file.seg_end_frame.tolist() == [N_FRAMES]

    @pytest.mark.parametrize("layout", ["classes", "multi_label"])
    def test_both_layouts_refuse_what_the_file_cannot_say(
        self, tmp_path: Path, layout: str
    ) -> None:
        pair_bout = _file(tmp_path, [_bout("rear", "mouse1", "mouse2", 3, 4)])
        with pytest.raises(ValueError, match=r"'rear'.*directed at another track"):
            _ = _convert(pair_bout, classes=["rear"], directed="self", layout=layout)
        early = _file(tmp_path, [_bout("approach", "mouse1", "mouse2", -2, 3)])
        with pytest.raises(ValueError, match="starts before frame 0"):
            _ = _convert(early, classes=["approach"], directed="pair", layout=layout)
        with pytest.raises(ValueError, match="which is none of the file's event types"):
            _ = _convert(
                _file(tmp_path, event_types=["approach"]),
                classes=["approach", "attack"],
                directed="pair",
                layout=layout,
            )

    def test_a_scored_class_is_checked_and_an_unscored_one_is_not(
        self, tmp_path: Path
    ) -> None:
        path = _file(
            tmp_path, event_types=["approach"], scored=["mouse1,mouse2,approach"]
        )

        entry = self._convert_multi(
            path, classes=["approach", "attack"], directed="pair", scored_key=SCORED
        )

        assert self._file_of(tmp_path, entry).scored_label.tolist() == [1]

    def test_a_file_without_a_labeled_frame_has_nothing_scored_and_no_bouts(
        self, tmp_path: Path
    ) -> None:
        path = _file(
            tmp_path,
            [_bout("approach", "mouse1", "mouse2", 2, 4)],
            n_frames=0,
            event_types=["approach"],
        )

        entry = self._convert_multi(path, classes=["approach"], directed="pair")

        file = self._file_of(tmp_path, entry)
        assert entry.n_frames == file.n_frames == 0
        assert file.scored_label.size == 0
        assert file.seg_label.size == 0
        assert file.label_names.tolist() == ["approach"]

    def test_the_file_is_not_sized_as_dense_arrays(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        labels = slp_labels(
            {3_000_000: [SlpInstance("mouse1", [(1.0, 2.0)])]},
            nodes=("nose",),
            tracks=TRACKS,
            event_types=["approach"],
        )
        path = write_slp(tmp_path / "clip.slp", labels)
        monkeypatch.delenv(TRUST_VARIABLE, raising=False)
        monkeypatch.setenv(LIMIT_VARIABLE, "200000")

        entry = self._convert_multi(path, classes=["approach"], directed="pair")

        assert entry.n_frames == 3_000_001

    def test_each_layout_gives_the_same_projected_labels(self, tmp_path: Path) -> None:
        path = _file(
            tmp_path,
            [
                _bout("approach", "mouse1", "mouse2", 1, 3),
                _bout("attack", "mouse1", "mouse2", 5, 6),
                _bout("approach", "mouse2", "mouse1", 2, 4),
            ],
            scored=[
                "mouse1,mouse2,approach",
                "mouse1,mouse2,attack",
                "mouse2,mouse1,approach",
            ],
        )
        params: dict[str, object] = {
            "classes": ["approach", "attack"],
            "directed": "pair",
            "scored_key": SCORED,
        }
        dense = _rows(_convert(path, **params))
        multi = self._save(tmp_path, self._convert_multi(path, **params))

        assert set(dense) == {(0, 1)}
        frame = np.arange(N_FRAMES)
        for row in [(0, 1), (1, 0)]:
            rows = pd.DataFrame({"frame": frame, "id1": row[0], "id2": row[1]})
            for class_id, name in enumerate(["approach", "attack"], start=1):
                projected = labels_for_rows(
                    multi, rows, GroundTruthLabelsSource(behavior=name)
                )
                if row in dense:
                    expected = (np.asarray(_row_labels(dense[row])) == class_id).astype(
                        np.int64
                    )
                    assert projected.tolist() == expected.tolist()
                elif name == "approach":
                    assert set(projected.tolist()) <= {0, 1}
                    assert 1 in projected.tolist()
                else:
                    assert set(projected.tolist()) == {UNLABELED}


class TestRegistration:
    def test_the_converter_is_registered_by_its_format_and_kind(self) -> None:
        converter = get_label_converter("sleap_slp_events", "behavior")

        assert isinstance(converter, SleapSlpEventsConverter)
        assert converter.label_format == "individual_pair_v1"
        assert converter.Params is SleapSlpEventsParams

    def test_importing_the_converter_does_not_import_sleap_io(self) -> None:
        code = (
            "import sys\n"
            "import mosaic.behavior.label_library.sleap_slp_events\n"
            "print('sleap_io' in sys.modules)\n"
        )

        assert run_fresh(code) == "False"
