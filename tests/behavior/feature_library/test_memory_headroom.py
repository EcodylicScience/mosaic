"""`check_memory_headroom` refuses an estimate the host's memory cannot hold."""

from __future__ import annotations

import pytest

from mosaic.behavior.feature_library import helpers
from mosaic.behavior.feature_library.helpers import check_memory_headroom

GB = 10**9


def _host(monkeypatch: pytest.MonkeyPatch, available: int) -> None:
    monkeypatch.setattr(helpers, "usable_memory_bytes", lambda: (16 * GB, available))


def test_an_estimate_inside_the_available_memory_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _host(monkeypatch, 10 * GB)

    check_memory_headroom(7 * GB, "xgboost", "fitting 5 models", "Lower n_estimators.")


def test_an_estimate_that_would_leave_no_headroom_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _host(monkeypatch, 10 * GB)

    with pytest.raises(MemoryError) as raised:
        check_memory_headroom(
            9 * GB, "xgboost", "fitting 5 models", "Lower n_per_class."
        )

    message = str(raised.value)
    assert message.startswith("[xgboost] fitting 5 models")
    assert "9.0 GB" in message
    assert "10.0 GB" in message
    assert message.endswith("Lower n_per_class.")


def test_a_host_that_reports_no_memory_is_not_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(helpers, "usable_memory_bytes", lambda: (0, 0))

    check_memory_headroom(1000 * GB, "xgboost", "fitting", "Lower n_per_class.")
