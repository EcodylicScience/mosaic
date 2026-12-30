"""A feature and an op that read several camera variants of one sequence.

No registered feature has a ``CameraViews`` field, so the tests of a recipe, a
plan and a run over views register these. :class:`ViewsFeature` hands
``apply_views`` the table of each camera and returns them one below the other.
:class:`ViewsOp` writes tracks, so a step can read it through ``tracks``.
"""

from __future__ import annotations

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import ClassVar

import pandas as pd

from mosaic.core.dataset import Dataset
from mosaic.core.params import Params
from mosaic.core.pipeline._utils import ResolvedScope, hash_params
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.job import JobContext
from mosaic.core.pipeline.ops import OPS, Op, OpIdentity
from mosaic.core.pipeline.types import (
    CameraViews,
    DependencyLookup,
    InputRequire,
    Inputs,
    InputStream,
    TrackInput,
)
from tests.helpers.catalogs import registered_features

VIEWS_FEATURE = "views-probe"
VIEWS_OP = "views-probe-op"


class ViewsParams(Params):
    views: CameraViews


class _ViewsInputs(Inputs[TrackInput]):
    _require: ClassVar[InputRequire] = "any"


class ViewsFeature:
    """A per-entry feature over several cameras."""

    name = VIEWS_FEATURE
    version = "0.1"
    parallelizable = False
    scope_dependent = False
    accepts_overlap = False
    emits: EmitsLevel = "individual"
    consumed_roots: tuple[str, ...] = ()
    Inputs = _ViewsInputs
    Params = ViewsParams

    def __init__(
        self,
        inputs: _ViewsInputs | None = None,
        params: dict[str, object] | None = None,
    ) -> None:
        self.inputs = inputs if inputs is not None else _ViewsInputs(())
        self.params = ViewsParams.from_overrides(params)

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        return True

    def fit(self, inputs: InputStream) -> None:
        pass

    def save_state(self, run_root: Path) -> None:
        pass

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return df

    def apply_views(self, views: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        return pd.concat([views[camera] for camera in sorted(views)])


class ViewsOp(Op[ViewsParams]):
    """An op over several cameras that writes a tracks variant."""

    kind = VIEWS_OP
    category = "convert"
    domain = "tracking"
    writes_tracks = True
    scope_takes = "at-least-one"
    scope_dependent = False
    scope_camera = "refuses"
    Params = ViewsParams

    def plan_identity(
        self,
        ds: Dataset,
        params: ViewsParams,
        scope: ResolvedScope,
        *,
        require_data: bool = True,
    ) -> OpIdentity:
        variant = _views_run_id(params)
        return OpIdentity(run_id=variant, tracks_variant=variant)

    def run(
        self,
        ds: Dataset,
        params: ViewsParams,
        scope: ResolvedScope,
        overwrite: bool,
        ctx: JobContext,
    ) -> str:
        return _views_run_id(params)


def _views_run_id(params: ViewsParams) -> str:
    return f"{VIEWS_OP}.0.1-{hash_params(params.identity_dump())}"


@contextmanager
def registered_views_steps() -> Generator[None]:
    """Register :class:`ViewsFeature` and :class:`ViewsOp` for the block."""
    with registered_features(ViewsFeature):
        OPS[VIEWS_OP] = ViewsOp
        try:
            yield
        finally:
            del OPS[VIEWS_OP]
