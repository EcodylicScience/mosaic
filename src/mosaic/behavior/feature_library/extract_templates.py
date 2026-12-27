from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Annotated, ClassVar, Literal, final

import numpy as np
import pandas as pd
from pydantic import Field

from mosaic.core.pipeline.feature_levels import RelatesLevel
from mosaic.core.spaces import TRACK_SPACES, TrackSpace
from mosaic.core.pipeline.column_contract import (
    Column,
    ParamColumn,
    Payload,
    Provides,
    Requirement,
)
from mosaic.core.pipeline.types import COLUMNS as C
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.types import (
    TEMPLATES_ARTIFACT_NAME,
    DependencyLookup,
    InputRequire,
    Inputs,
    InputStream,
    NNResult,
    ParquetArtifact,
    ParquetLoadSpec,
    Result,
    TemplatesRef,
)
from mosaic.core.params import Declared, Params
from mosaic.core.pipeline.types.feature import TemplateRows

from .helpers import (
    chosen_payload_columns,
    ensure_columns,
    entry_identity,
    farthest_first,
    finite_rows,
    proportional_shares,
)
from ._pair_filter_descriptions import PAIR_FILTER_DESCRIPTION
from .registry import register_feature
from .types import PAYLOAD_COLUMNS_DESCRIPTION, PayloadColumnNames, PoolConfig
from mosaic.core.pipeline.writers import write_parquet_atomic

_STRATEGY_DESCRIPTION = (
    "The template selection method. random keeps the candidate pool as "
    "the templates. farthest_first reduces the pool to n_templates by "
    "greedy farthest-point sampling. It selects only when the pool has more "
    "than n_templates rows. With pool.size unset the pool has at most "
    "n_templates rows, and the result equals random."
)

_N_TEMPLATES_DESCRIPTION = (
    "The number of templates to select. Under farthest_first the "
    "candidate pool is reduced to this many. Under random it sets the "
    "pool size only when pool.size is unset, and pool.size then "
    "decides how many templates are written."
)

_POOL_DESCRIPTION = (
    "The candidate pool's size, allocation strategy, and per-entry caps."
)

_RANDOM_STATE_DESCRIPTION = "The random seed for the feature's random sampling steps."


class TemplatesArtifact(TemplatesRef):
    """Template feature vectors, named for the run that produced them.

    The filename and the load spec come from ``TemplatesRef``; all this adds is
    which feature wrote them, which is what ``from_result`` validates against.
    """

    feature: str = "extract-templates"


class ProvenanceArtifact(ParquetArtifact):
    """Per-entry template provenance (template_provenance.parquet).

    One row per entry: its ``group`` and ``sequence``, the ``count`` and
    ``proportion`` of the templates sampled from it, and the rows ``dropped``
    from sampling because a template column was not finite.
    """

    feature: str = "extract-templates"
    pattern: str = "template_provenance.parquet"
    load: ParquetLoadSpec = Field(default_factory=ParquetLoadSpec)


@final
@register_feature
class ExtractTemplates:
    """Subsample per-sequence data into a template matrix, writing only the sampled rows.

    Entry point for the global feature pipeline. Streams per-sequence
    inputs, builds a candidate pool with proportional per-entry
    contribution, and selects templates using the configured strategy. In a
    behavioral map that follows the approach of Berman et al. (2014),
    MotionMapper, it draws the sample that the scaler and the embedding fit on.

    Only rows finite in every template column are sampled, because the global
    models fitted on templates read a row as one vector and refuse NaN. A
    feature computed over a window leaves NaN at a sequence's edges, as
    ``speed-angvel`` with ``step_size`` does. The provenance records how many
    rows of each entry were dropped.

    The run writes ``templates.parquet`` and ``template_provenance.parquet``.
    Each entry's table is empty. A step that consumes the templates reads this
    step's inputs and names the templates through a params field.

    Field documentation is on
    :class:`~mosaic.behavior.feature_library.extract_templates.ExtractTemplates.Params`.
    """

    category = "global"
    costly_fit = False  # cheap to refit, so a cleanup may remove a superseded run
    fits = True  # learns from its inputs, so a held-out group must stay out of its fit
    name = "extract-templates"
    # 0.3: ``nn_id`` and ``attention_target_id``, track ids, are no longer
    # template columns (``BOOKKEEPING_COLS``).
    # 0.4: each entry's table is empty, where it copied the entry's input. A
    # consumer reads this step's inputs, and the templates through a params field.
    # 0.5: ``label_id``, ``chunk_id`` and ``interaction_id``, label and counter
    # columns, are no longer template columns (``BOOKKEEPING_COLS``).
    version = "0.5"
    parallelizable = False
    scope_dependent = True
    relates: RelatesLevel = "none"
    accepts_overlap = False  # computes within a frame, so gains nothing
    consumed_roots: tuple[str, ...] = ()
    emits: EmitsLevel = "as-input"
    follows_ids: bool = False
    track_spaces: ClassVar[frozenset[TrackSpace]] = frozenset(TRACK_SPACES)
    # Fit reads each entry's sequence and samples its payload columns, every one
    # or those that ``columns`` names. Apply returns an empty table, because the
    # sample in ``save_state`` is the output. The fit refuses each named column
    # that the input lacks.
    requires: ClassVar[tuple[Requirement, ...]] = (
        Column(C.seq_col),
        Payload(),
        ParamColumn("columns"),
    )
    provides: ClassVar[Provides] = Provides()
    TemplatesArtifact = TemplatesArtifact
    ProvenanceArtifact = ProvenanceArtifact

    class Inputs(Inputs[Result]):
        _require: ClassVar[InputRequire] = "nonempty"

    class Params(Params):
        """ExtractTemplates parameters."""

        focus_parameters: ClassVar[tuple[str, ...]] = (
            "n_templates",
            "strategy",
            "pool",
        )

        strategy: Annotated[
            Literal["random", "farthest_first"],
            Declared(
                _STRATEGY_DESCRIPTION, descriptive_name="Template selection method"
            ),
        ] = "random"
        n_templates: Annotated[
            int,
            Declared(_N_TEMPLATES_DESCRIPTION, descriptive_name="Number of templates"),
        ] = Field(ge=1)
        pool: Annotated[
            PoolConfig,
            Declared(_POOL_DESCRIPTION, descriptive_name="Candidate pool settings"),
        ] = Field(default_factory=PoolConfig)
        random_state: Annotated[
            int, Declared(_RANDOM_STATE_DESCRIPTION, descriptive_name="Random seed")
        ] = 42
        pair_filter: Annotated[
            NNResult | None,
            Declared(
                PAIR_FILTER_DESCRIPTION, descriptive_name="Nearest-neighbor pair filter"
            ),
        ] = None
        columns: Annotated[
            PayloadColumnNames | None,
            Declared(PAYLOAD_COLUMNS_DESCRIPTION, descriptive_name="Columns to use"),
        ] = None

    def __init__(
        self,
        inputs: ExtractTemplates.Inputs,
        params: dict[str, object] | None = None,
    ) -> None:
        self.inputs = inputs
        self.params = self.Params.from_overrides(params)

        self._feature_columns: list[str] | None = None
        self._templates: np.ndarray | None = None
        self._template_entries: np.ndarray | None = None
        self._entry_map: dict[int, tuple[str, str]] = {}
        self._dropped: dict[int, int] = {}
        self._provenance: pd.DataFrame | None = None
        self._rng = np.random.default_rng(self.params.random_state)

    def most_template_rows(self) -> TemplateRows:
        """The most rows that a fit writes, and the field that sets it.

        The pool holds ``pool.size`` rows, or ``n_templates`` without one.
        ``random`` writes the pool, and ``farthest_first`` at most
        ``n_templates`` of it.
        """
        n_templates = self.params.n_templates
        size = self.params.pool.size
        if size is None:
            return TemplateRows(n_templates, "n_templates")
        if self.params.strategy == "random" or size < n_templates:
            return TemplateRows(size, "pool.size")
        if size == n_templates:
            return TemplateRows(size, "n_templates and pool.size")
        return TemplateRows(n_templates, "n_templates")

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        self._feature_columns = None
        self._templates = None
        self._template_entries = None
        self._entry_map = {}
        self._dropped = {}
        self._provenance = None

        path = run_root / TEMPLATES_ARTIFACT_NAME
        if path.exists():
            df = pd.read_parquet(path)
            self._feature_columns = list(df.columns)
            self._templates = df.to_numpy(dtype=np.float64)

            provenance_path = run_root / "template_provenance.parquet"
            if provenance_path.exists():
                self._provenance = pd.read_parquet(provenance_path)

            return True
        return False

    def fit(self, inputs: InputStream) -> None:
        n_templates = self.params.n_templates
        pool_cfg = self.params.pool
        pool_size = pool_cfg.size if pool_cfg.size is not None else n_templates

        if pool_cfg.allocation == "exact":
            self._fit_exact(inputs, pool_size)
        else:
            self._fit_reservoir(inputs, pool_size)

        # Both _fit_reservoir and _fit_exact raise on empty inputs,
        # so _templates is guaranteed set here. Narrow for type checker.
        if self._templates is None:
            msg = "[extract-templates] No data after pool construction."
            raise RuntimeError(msg)

        # Farthest-first selection from pool down to n_templates
        if (
            self.params.strategy == "farthest_first"
            and self._templates.shape[0] > n_templates
        ):
            self._templates, sel_idx = farthest_first(
                self._templates, n_templates, self._rng
            )
            if self._template_entries is not None:
                self._template_entries = self._template_entries[sel_idx]

        # Compute per-entry provenance
        self._provenance = self._build_provenance()

    def _sampled_rows(self, df: pd.DataFrame, entry_idx: int) -> np.ndarray:
        """The rows of one entry that may be sampled, as a template-column matrix.

        Keeps the rows finite in every template column and records how many it
        dropped against *entry_idx*.
        """
        assert self._feature_columns is not None
        matrix = df[self._feature_columns].to_numpy(dtype=np.float64)
        keep = finite_rows(matrix)
        self._dropped[entry_idx] = int(matrix.shape[0] - np.count_nonzero(keep))
        return matrix[keep]

    def _no_data(self) -> RuntimeError:
        """The error for a fit that sampled nothing, naming the rows it dropped."""
        dropped = sum(self._dropped.values())
        if dropped:
            msg = (
                "[extract-templates] No row of the inputs is finite in every "
                f"template column. {dropped} rows were dropped."
            )
        else:
            msg = "[extract-templates] No data in inputs."
        return RuntimeError(msg)

    def _fit_reservoir(
        self,
        inputs: Callable[[], Iterator[tuple[str, pd.DataFrame]]],
        pool_size: int,
    ) -> None:

        reservoir: np.ndarray | None = None
        entry_indices = np.empty(pool_size, dtype=np.int32)
        filled = 0
        n_seen = 0  # global count of all rows processed
        n_entries = 0
        max_frac = self.params.pool.max_entry_fraction

        for _entry_key, df in inputs():
            if self._feature_columns is None:
                self._feature_columns = chosen_payload_columns(
                    df, self.params.columns, self.name
                )
                ensure_columns(df, [C.seq_col])
                reservoir = np.empty(
                    (pool_size, len(self._feature_columns)), dtype=np.float64
                )

            # Track entry metadata
            if n_entries not in self._entry_map:
                self._entry_map[n_entries] = entry_identity(df)
            entry_idx = n_entries

            matrix = self._sampled_rows(df, entry_idx)
            n_rows = matrix.shape[0]

            # Apply per-entry cap
            n_entries += 1
            if max_frac is not None:
                effective_cap = max(int(max(max_frac, 1.0 / n_entries) * pool_size), 1)
                if n_rows > effective_cap:
                    idx = self._rng.choice(n_rows, size=effective_cap, replace=False)
                    matrix = matrix[idx]
                    n_rows = effective_cap

            assert reservoir is not None

            if filled < pool_size:
                space = pool_size - filled
                if n_rows <= space:
                    reservoir[filled : filled + n_rows] = matrix
                    entry_indices[filled : filled + n_rows] = entry_idx
                    filled += n_rows
                    n_seen += n_rows
                    continue
                else:
                    # Fill remaining space, then do replacement for the rest
                    reservoir[filled:pool_size] = matrix[:space]
                    entry_indices[filled:pool_size] = entry_idx
                    filled = pool_size
                    n_seen += space
                    matrix = matrix[space:]
                    n_rows = matrix.shape[0]
                    # Fall through to replacement below

            if n_rows > 0:
                # Vectorized reservoir replacement (Algorithm R)
                positions = np.arange(n_seen + 1, n_seen + n_rows + 1, dtype=np.float64)
                probabilities = pool_size / positions
                randoms = self._rng.random(n_rows)
                include_mask = randoms < probabilities
                included = matrix[include_mask]
                if included.shape[0] > 0:
                    slots = self._rng.integers(0, pool_size, size=included.shape[0])
                    reservoir[slots] = included
                    entry_indices[slots] = entry_idx
                n_seen += n_rows

        if reservoir is None or filled == 0:
            raise self._no_data()

        self._templates = reservoir[:filled]
        self._template_entries = entry_indices[:filled]

    def _fit_exact(
        self,
        inputs: Callable[[], Iterator[tuple[str, pd.DataFrame]]],
        pool_size: int,
    ) -> None:
        # Pass 1: count the rows each entry may contribute, and capture
        # feature_columns and metadata
        entry_counts: dict[str, int] = {}
        entry_idx_map: dict[str, int] = {}
        for entry_key, df in inputs():
            if self._feature_columns is None:
                self._feature_columns = chosen_payload_columns(
                    df, self.params.columns, self.name
                )
                ensure_columns(df, [C.seq_col])
            if entry_key not in entry_idx_map:
                idx = len(entry_idx_map)
                entry_idx_map[entry_key] = idx
                self._entry_map[idx] = entry_identity(df)
            sampled = self._sampled_rows(df, entry_idx_map[entry_key])
            entry_counts[entry_key] = sampled.shape[0]

        if sum(entry_counts.values()) == 0:
            raise self._no_data()

        # Compute quotas
        quotas = self._compute_quotas(entry_counts, pool_size)

        # Pass 2: sample exactly quota rows per entry
        blocks: list[np.ndarray] = []
        label_blocks: list[np.ndarray] = []

        for entry_key, df in inputs():
            quota = quotas.get(entry_key, 0)
            if quota <= 0:
                continue
            entry_idx = entry_idx_map[entry_key]
            matrix = self._sampled_rows(df, entry_idx)
            if matrix.shape[0] <= quota:
                blocks.append(matrix)
                label_blocks.append(np.full(matrix.shape[0], entry_idx, dtype=np.int32))
            else:
                idx = self._rng.choice(matrix.shape[0], size=quota, replace=False)
                blocks.append(matrix[idx])
                label_blocks.append(np.full(quota, entry_idx, dtype=np.int32))

        self._templates = np.vstack(blocks)
        self._template_entries = np.concatenate(label_blocks)

    def _compute_quotas(
        self,
        entry_counts: dict[str, int],
        pool_size: int,
    ) -> dict[str, int]:
        """Compute exact per-entry quotas proportional to row count, with cap.

        A share is rounded down. In a pool with no more rows than there are
        entries, every share can round to 0. The entries with the most rows then
        give one row each until the pool is full.
        """
        total_rows = sum(entry_counts.values())
        n_entries = len(entry_counts)
        max_frac = self.params.pool.max_entry_fraction

        effective_cap = pool_size  # no cap
        if max_frac is not None:
            effective_cap = max(int(max(max_frac, 1.0 / n_entries) * pool_size), 1)

        # First pass: proportional allocation with cap
        quotas: dict[str, int] = {}
        uncapped_rows = 0

        for entry_key, count in entry_counts.items():
            raw_quota = int(count / total_rows * pool_size)
            if raw_quota > effective_cap:
                quotas[entry_key] = effective_cap
            else:
                quotas[entry_key] = raw_quota
                uncapped_rows += count

        # Redistribute excess from capped entries
        remainder = pool_size - sum(quotas.values())
        if remainder > 0 and uncapped_rows > 0:
            for entry_key, count in entry_counts.items():
                if quotas[entry_key] < effective_cap:
                    extra = int(count / uncapped_rows * remainder)
                    quotas[entry_key] = min(quotas[entry_key] + extra, effective_cap)

        if not any(quotas.values()):
            # Each share is at most one row, and the cap is at least one.
            return proportional_shares(entry_counts, pool_size)
        return quotas

    def _build_provenance(self) -> pd.DataFrame:
        """Build per-entry template provenance table.

        Every entry from _entry_map appears, even those with 0 templates.
        """
        if self._template_entries is None:
            total = 0
            count_map: dict[int, int] = {}
        else:
            unique_indices, counts = np.unique(
                self._template_entries, return_counts=True
            )
            total = int(counts.sum())
            count_map = dict(zip(unique_indices.tolist(), counts.tolist()))

        rows: list[dict[str, str | int | float]] = []
        for entry_idx in sorted(self._entry_map):
            group, sequence = self._entry_map[entry_idx]
            count = count_map.get(entry_idx, 0)
            rows.append(
                {
                    "group": group,
                    "sequence": sequence,
                    "count": count,
                    "proportion": float(count) / total if total > 0 else 0.0,
                    "dropped": self._dropped.get(entry_idx, 0),
                }
            )
        return pd.DataFrame(rows)

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame()

    def save_state(self, run_root: Path) -> None:
        if self._templates is None or self._feature_columns is None:
            return
        run_root.mkdir(parents=True, exist_ok=True)

        if self._provenance is not None:
            _ = write_parquet_atomic(
                self._provenance, run_root / "template_provenance.parquet"
            )

        df = pd.DataFrame(self._templates, columns=self._feature_columns)
        _ = write_parquet_atomic(df, run_root / TEMPLATES_ARTIFACT_NAME)
