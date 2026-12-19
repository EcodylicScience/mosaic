"""Test retiming a joined conversion, and dropping the columns that one rate misstates.

TRex converts a session's clips into one ``.pv`` but times all of them at the
first clip's rate, because ``VideoSource`` reads ``_framerate`` from
``_files_in_seq.front()`` and never checks the others. For a real session
measuring 30 / 29.95 / 31 fps that is about 3% wrong for most of the recording,
and mosaic's converter *prefers* what TRex exported -- so the error reaches
``tracks/`` unless the bridge intervenes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from mosaic_media import MediaFacts

import mosaic.tracking.trex.dataset_runs as dr
from mosaic.core.dataset import Dataset
from mosaic.core.media.timeline import concatenated_timeline
from mosaic.core.pipeline.placement import retime_joined_frame
from mosaic.tracking.trex.params import TrexParams
from tests.helpers import (
    FakeTrex,
    clip_facts,
    index_session,
    latest_events,
    latest_snapshot,
    published_table,
    scope_over,
)


# Clip length matters here, and is not incidental. `rate_uniform` measures
# *accumulated* drift -- |other - first| / first, scaled by the shorter clip's
# frame count -- so 30 beside 31 fps is inside the half-frame allowance for ten
# frames and far outside it for three hundred. Real clips are minutes long; a
# ten-frame fixture would read as uniform and quietly test nothing.
CLIP = 300
SESSION = [
    clip_facts(fps=30.0, frame_count=CLIP),
    clip_facts(fps=31.0, frame_count=CLIP),
]
UNIFORM = [
    clip_facts(fps=30.0, frame_count=CLIP),
    clip_facts(fps=30.0, frame_count=CLIP),
]


def _export(n: int = 2 * CLIP) -> pd.DataFrame:
    """What the trex_npz converter hands the bridge, with TRex's own timing."""
    frames = np.arange(n)
    return pd.DataFrame(
        {
            "frame": frames,
            # As TRex computed them: index over the FIRST clip's rate.
            "time": frames / 30.0,
            "timestamp": frames * (1e6 / 30.0),
            "frame_rate": np.full(n, 30.0),
            "X": np.linspace(0, 1, n),
            "Y": np.linspace(1, 0, n),
            "X#wcentroid": np.linspace(0, 1, n),
            "ANGLE": np.zeros(n),
            "SPEED": np.ones(n),
            "SPEED#wcentroid": np.ones(n),
            "ANGULAR_V": np.ones(n),
            "VX": np.ones(n),
            "poseX0": np.zeros(n),
        }
    )


class TestTime:
    def test_each_clip_is_timed_at_its_own_rate(self) -> None:
        out = retime_joined_frame(_export(), concatenated_timeline(SESSION)).frame
        # Clip 0 is unchanged; clip 1 runs at 31 fps from where clip 0 ended.
        assert out["time"].iloc[0] == pytest.approx(0.0)
        assert out["time"].iloc[CLIP - 1] == pytest.approx((CLIP - 1) / 30.0)
        assert out["time"].iloc[CLIP] == pytest.approx(CLIP / 30.0)
        assert out["time"].iloc[-1] == pytest.approx(CLIP / 30.0 + (CLIP - 1) / 31.0)

    def test_it_disagrees_with_what_trex_exported(self) -> None:
        """The whole point: TRex's own column is wrong past the first clip."""
        exported = _export()
        out = retime_joined_frame(exported, concatenated_timeline(SESSION)).frame
        assert out["time"].iloc[-1] != pytest.approx(exported["time"].iloc[-1])

    def test_frame_stays_on_the_axis_the_tracker_numbered(self) -> None:
        """Left alone -- and **not** because it is right.

        The premise this used to assert, that ``VideoSource`` sums the clip
        lengths so the global index is already correct, is false. TRex
        under-counts every file it opens and reads only that many frames, so a
        joined conversion drops the tail of each clip: 1,800 media frames
        measured down to 1,788 on a six-clip fixture, 390,986 to 390,916 on the
        real seventeen-clip session.

        The column stays where the tracker put it because mosaic holds no map
        from that axis to the media's, and inventing one would fabricate a
        correspondence -- the rule that a tracker reports and a feature derives,
        applied to a column nobody can derive. So this assertion is now the net
        against "fixing" the observed drift by quietly shifting ``frame``, which
        would move every coordinate onto a frame it was not measured in. The
        shortfall is *reported* instead, by the bridge.
        """
        exported = _export()
        out = retime_joined_frame(exported, concatenated_timeline(SESSION)).frame
        assert list(out["frame"]) == list(exported["frame"])

    def test_frame_rate_becomes_the_rate_in_force(self) -> None:
        out = retime_joined_frame(_export(), concatenated_timeline(SESSION)).frame
        assert set(out["frame_rate"].iloc[:CLIP]) == {30.0}
        assert set(out["frame_rate"].iloc[CLIP:]) == {31.0}

    def test_the_synthesised_timestamp_is_dropped_not_recomputed(self) -> None:
        """TRex minted it from the index and one rate; mosaic measured nothing."""
        out = retime_joined_frame(_export(), concatenated_timeline(SESSION)).frame
        assert "timestamp" not in out.columns


class TestWhatARateSpoiled:
    def test_per_second_quantities_go(self) -> None:
        out = retime_joined_frame(_export(), concatenated_timeline(SESSION)).frame
        for column in ("SPEED", "SPEED#wcentroid", "ANGULAR_V", "VX"):
            assert column not in out.columns

    def test_what_goes_is_named_in_table_order(self) -> None:
        """The bridge reports these names on the run-log."""
        retimed = retime_joined_frame(_export(), concatenated_timeline(SESSION))
        assert retimed.dropped == (
            "timestamp",
            "SPEED",
            "SPEED#wcentroid",
            "ANGULAR_V",
            "VX",
        )

    def test_positions_and_angles_stay(self) -> None:
        """Neither depends on a rate, and X#wcentroid is where X comes from."""
        out = retime_joined_frame(_export(), concatenated_timeline(SESSION)).frame
        for column in ("X", "Y", "X#wcentroid", "ANGLE", "poseX0"):
            assert column in out.columns

    def test_a_uniform_session_keeps_everything(self) -> None:
        """Nothing was wrong with it, so nothing is taken away."""
        retimed = retime_joined_frame(_export(), concatenated_timeline(UNIFORM))
        for column in ("SPEED", "ANGULAR_V", "VX"):
            assert column in retimed.frame.columns
        assert retimed.dropped == ("timestamp",)

    def test_a_uniform_session_is_still_retimed(self) -> None:
        """Two clips is a concatenation even when one rate indexes both."""
        out = retime_joined_frame(_export(), concatenated_timeline(UNIFORM)).frame
        assert out["time"].iloc[-1] == pytest.approx((2 * CLIP - 1) / 30.0)
        assert "timestamp" not in out.columns


class TestOneClip:
    def test_a_single_segment_timeline_changes_nothing(self) -> None:
        exported = _export(CLIP)
        timeline = concatenated_timeline([clip_facts(fps=30.0, frame_count=CLIP)])
        out = retime_joined_frame(exported, timeline)
        pd.testing.assert_frame_equal(out.frame, exported)
        assert out.dropped == ()

    def test_a_frame_without_the_column_is_returned_as_is(self) -> None:
        frame = pd.DataFrame({"X": [1.0, 2.0]})
        out = retime_joined_frame(frame, concatenated_timeline(SESSION))
        pd.testing.assert_frame_equal(out.frame, frame)
        assert out.dropped == ()


def test_the_facts_helper_is_the_shared_one() -> None:
    """Guards the shared builder this file leans on."""
    assert isinstance(clip_facts(), MediaFacts)


# --- a run over a session -----------------------------------------------------


def test_a_joined_session_reports_the_columns_its_retiming_dropped(
    ds: Dataset, trex: FakeTrex
) -> None:
    """TREx mints ``timestamp`` from its frame index and one rate.

    The timeline of the clips' measured rates replaces it, and the run-log names
    it, as it names the columns that a media variant's mapping drops.
    """
    import numpy as np

    trex.npz_frames = 600
    trex.extra_fields = {"timestamp": np.arange(600) / 30.0}
    index_session(ds, "c0.mp4", "c1.mp4", frame_count=300)

    _ = dr.run_trex(
        ds, TrexParams(detect_type="background_subtraction"), scope_over(("", "sess"))
    )

    table = published_table(ds, "trex")
    assert "timestamp" not in table.columns
    snapshot = latest_snapshot(ds)
    assert snapshot["entries_columns_dropped"] == 1
    assert snapshot["status"] == "finished"
    dropped = [record["columns"] for record in latest_events(ds, "columns_dropped")]
    assert dropped == [["timestamp"]]
