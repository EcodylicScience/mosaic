"""The hook through which a feature declares the memory that a step needs."""

from __future__ import annotations

from mosaic.core.pipeline.memory_need import (
    MemoryNeed,
    NeedsMemory,
    StepInput,
    UnknownMemoryNeed,
)


class _WithHook:
    def memory_need(self, step: StepInput) -> MemoryNeed | UnknownMemoryNeed:
        return UnknownMemoryNeed(because=f"no fit is due: {not step.fit_due}")


class _WithoutHook:
    pass


def test_a_class_with_the_hook_satisfies_the_protocol_and_one_without_does_not() -> (
    None
):
    assert isinstance(_WithHook(), NeedsMemory)
    assert not isinstance(_WithoutHook(), NeedsMemory)
