"""The sleap-nn releases that an embedding model and training accept."""

from __future__ import annotations

import pytest

from mosaic.tracking.sleap.probe import SleapProbeResponse
from mosaic.tracking.sleap.version import (
    SLEAP_NN_BELOW,
    SLEAP_NN_EMBEDDING_MIN,
    require_sleap_nn_at_least,
    require_sleap_nn_below,
)


def _probe(version: str) -> SleapProbeResponse:
    return SleapProbeResponse(has_sleap_nn=bool(version), sleap_nn_version=version)


def test_the_embedding_floor_is_the_release_that_ran_the_trial() -> None:
    assert SLEAP_NN_EMBEDDING_MIN == "0.3.5"


@pytest.mark.parametrize("version", ["0.3.5", "0.4.0", "0.3.5rc1", "1.0"])
def test_a_release_from_the_floor_on_is_accepted(version: str) -> None:
    require_sleap_nn_at_least(_probe(version), SLEAP_NN_EMBEDDING_MIN)


@pytest.mark.parametrize("version", ["0.3.4", "0.3", "0.2.9", ""])
def test_an_older_or_unreadable_release_is_refused_naming_both(version: str) -> None:
    with pytest.raises(ValueError) as caught:
        require_sleap_nn_at_least(_probe(version), SLEAP_NN_EMBEDDING_MIN)

    message = str(caught.value)
    assert repr(version) in message
    assert SLEAP_NN_EMBEDDING_MIN in message


def test_the_bound_is_the_first_release_whose_training_differs() -> None:
    assert SLEAP_NN_BELOW == "0.4.0"


@pytest.mark.parametrize("version", ["0.3.5", "0.3.9", "0.3.5rc1", "0.2"])
def test_a_release_below_the_bound_is_accepted(version: str) -> None:
    require_sleap_nn_below(_probe(version), SLEAP_NN_BELOW)


@pytest.mark.parametrize("version", ["0.4.0", "0.4.0a2", "0.4.0rc1", "0.5.0", "1.0"])
def test_a_release_from_the_bound_on_is_refused_naming_both(version: str) -> None:
    """A pre-release reads as its release, so ``0.4.0a2`` is refused with 0.4.0."""
    with pytest.raises(ValueError) as caught:
        require_sleap_nn_below(_probe(version), SLEAP_NN_BELOW)

    message = str(caught.value)
    assert repr(version) in message
    assert SLEAP_NN_BELOW in message


def test_an_unreadable_release_is_refused_below_the_bound() -> None:
    with pytest.raises(ValueError) as caught:
        require_sleap_nn_below(_probe(""), SLEAP_NN_BELOW)

    assert "''" in str(caught.value)
