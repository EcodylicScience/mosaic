"""Reading a CUDA index within the devices a process was given."""

from __future__ import annotations

import pytest

from mosaic.tracking.common.cuda_devices import CUDA_VISIBLE_DEVICES, visible_devices


def test_the_variable_is_the_one_cuda_reads() -> None:
    assert CUDA_VISIBLE_DEVICES == "CUDA_VISIBLE_DEVICES"


def test_indices_pass_through_where_nothing_is_inherited() -> None:
    assert visible_devices(["1", "0"], None) == "1,0"


def test_inherited_devices_are_named_in_the_order_asked_for() -> None:
    assert visible_devices(["1", "0"], "GPU-aa,GPU-bb") == "GPU-bb,GPU-aa"


def test_an_index_counts_within_the_inherited_devices() -> None:
    assert visible_devices(["0"], "3") == "3"


def test_an_index_beyond_the_inherited_devices_is_refused() -> None:
    with pytest.raises(ValueError, match="beyond the 1 device"):
        _ = visible_devices(["1"], "3")
