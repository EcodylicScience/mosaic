"""The refusal of an encode that the ffmpeg on PATH cannot do."""

from __future__ import annotations

import pytest
from mosaic_media.transcode import TranscodeError

from mosaic.core.pipeline import encoder_requirement
from mosaic.core.pipeline.encoder_requirement import require_encoder

from tests.helpers import encoders_listed


def test_an_encoder_the_build_lists_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        encoder_requirement, "encoder_available", encoders_listed("libx264")
    )

    require_encoder("libx264", reason="a clip is re-encoded")


@pytest.mark.parametrize("encoder", ["libx264", "libx265"])
def test_a_missing_gpl_encoder_is_refused_with_the_lgpl_note(
    monkeypatch: pytest.MonkeyPatch, encoder: str
) -> None:
    monkeypatch.setattr(encoder_requirement, "encoder_available", encoders_listed())

    with pytest.raises(TranscodeError) as refused:
        require_encoder(encoder, reason="a clip is re-encoded", advice="Use av1.")

    message = str(refused.value)
    assert message.startswith(
        f"a clip is re-encoded, and the ffmpeg on PATH is missing or built without "
        f"{encoder}. Use av1. Install an ffmpeg that includes {encoder}."
    )
    assert "LGPL build of ffmpeg never includes libx264 or libx265" in message


def test_a_missing_encoder_outside_the_gpl_pair_gets_no_lgpl_note(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(encoder_requirement, "encoder_available", encoders_listed())

    with pytest.raises(TranscodeError, match="libsvtav1") as refused:
        require_encoder("libsvtav1", reason="a clip is re-encoded")

    assert "LGPL" not in str(refused.value)
