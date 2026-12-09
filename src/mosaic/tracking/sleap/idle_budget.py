"""How long one SLEAP entry may stay silent, by frames and by device.

sleap-nn prints nothing per frame while it predicts into a pipe, so one entry is one
silent stretch. The limit on that stretch grows with the entry's frames at a rate set
by the device, because a CPU is far slower than a GPU.
"""

from __future__ import annotations

import contextlib
from collections.abc import Generator
from dataclasses import dataclass
from typing import Final, Literal

from mosaic.core.pipeline.subprocess_util import IdleTimeoutExpired

DeviceClass = Literal["gpu", "cpu"]
"""What a SLEAP run predicts on, for the time that one frame takes."""

SECONDS_PER_FRAME: Final[dict[DeviceClass, float]] = {
    "gpu": 0.05,
    "cpu": 1.0,
}
"""How long an entry may stay silent per frame.

A GPU allows about twice the measured time per frame of the embedding stage and 1.6
times that of pose inference. A CPU allows about three times the 0.34 s per frame
that 8 cores of an AMD EPYC measured on a one-animal clip.
"""

UNKNOWN_LENGTH_FRAMES: Final = 72_000
"""The frames that an entry of unknown length is budgeted for."""


@dataclass(frozen=True, slots=True)
class IdleBudget:
    """The silence that one entry's SLEAP calls may keep, with its parts.

    Attributes:
        idle_timeout: The run's ``idle_timeout``, the floor of the limit.
        frames: The frames of the entry, or ``None`` when its length is unknown.
        seconds_per_frame: The allowance per frame on the entry's device.
        device: The device the run asked for, such as ``cpu`` or ``auto``.
        device_class: What the run predicts on, which sets *seconds_per_frame*.
    """

    idle_timeout: float
    frames: int | None
    seconds_per_frame: float
    device: str
    device_class: DeviceClass

    @property
    def budgeted_frames(self) -> int:
        """The frames that the limit is budgeted for."""
        return UNKNOWN_LENGTH_FRAMES if self.frames is None else self.frames

    @property
    def limit(self) -> float:
        """The longest silence in seconds: the larger of the floor and the frames' allowance."""
        return max(self.idle_timeout, self.seconds_per_frame * self.budgeted_frames)

    def describe(self) -> str:
        """The parts of the limit, as a sentence for an error message."""
        if self.frames is None:
            frames = f"unknown length, budgeted as {UNKNOWN_LENGTH_FRAMES} frames"
        else:
            frames = f"{self.frames} frames"
        device = f"device {self.device}"
        if self.device == "auto":
            device += f", which ran on the {self.device_class}"
        return (
            f"The limit is {self.limit} seconds: the larger of idle_timeout "
            f"{self.idle_timeout} and {frames} x {self.seconds_per_frame} s per "
            f"frame on {device}. sleap-nn prints nothing while it predicts, so a "
            "device slower than that needs a larger idle_timeout."
        )

    @contextlib.contextmanager
    def explaining_expiry(self) -> Generator[None]:
        """Raise an idle timeout inside the block as :class:`SleapIdleTimeoutExpired`."""
        try:
            yield
        except SleapIdleTimeoutExpired:
            raise
        except IdleTimeoutExpired as error:
            raise SleapIdleTimeoutExpired(error, self) from error


def captured_text(captured: str | bytes | None) -> str | None:
    """Return *captured* output as text."""
    if isinstance(captured, bytes):
        return captured.decode(errors="replace")
    return captured


class SleapIdleTimeoutExpired(IdleTimeoutExpired):
    """An idle timeout of a SLEAP entry, with the parts of its limit named.

    Attributes:
        budget: The budget that set the limit.
    """

    def __init__(self, expired: IdleTimeoutExpired, budget: IdleBudget) -> None:
        super().__init__(
            expired.argv,
            expired.timeout,
            output=captured_text(expired.output),
            stderr=captured_text(expired.stderr),
        )
        self.budget: IdleBudget = budget

    def __str__(self) -> str:
        return f"{super().__str__()}. {self.budget.describe()}"


def entry_idle_budget(
    *,
    idle_timeout: float,
    frames: int | None,
    device: str | None,
    cuda_visible: bool,
) -> IdleBudget:
    """Return the silence that an entry of *frames* may keep on *device*.

    Args:
        idle_timeout: The run's ``idle_timeout``, the floor of the limit.
        frames: The frames the run predicts, or ``None`` when unknown.
        device: The run's ``device``. ``cpu`` is the slow class. Any other
            named device is an accelerator. Unset, empty and ``auto`` leave the
            choice to sleap-nn, which takes a CUDA device when one is visible.
            Without one the budget takes the CPU, which on a host with MPS
            allows more time than the run needs.
        cuda_visible: Whether a CUDA device is visible to sleap-nn.
    """
    asked = device or "auto"
    if asked == "auto":
        device_class: DeviceClass = "gpu" if cuda_visible else "cpu"
    else:
        device_class = "cpu" if asked == "cpu" else "gpu"
    return IdleBudget(
        idle_timeout=idle_timeout,
        frames=frames,
        seconds_per_frame=SECONDS_PER_FRAME[device_class],
        device=asked,
        device_class=device_class,
    )
