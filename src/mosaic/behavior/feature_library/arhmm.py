"""AR-HMM global feature.

Fits an autoregressive Hidden Markov Model on arbitrary upstream feature
inputs and produces per-frame syllable (state) labels.  This is a native
mosaic implementation — no KPMS or JAX dependency.

The model follows the AR-HMM behavioral syllable approach of MoSeq: Wiltschko
et al. (2015), Neuron 88(6):1121-1135, doi:10.1016/j.neuron.2015.11.031. See
NOTICE.

The feature accepts any combination of upstream ``Result`` inputs.  Mosaic's
manifest system merges them on alignment columns (an inner join unless the
step declares ``join``), so the feature receives a single merged DataFrame
whose numeric columns are the union of all input features.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Annotated,
    ClassVar,
    Literal,
    NotRequired,
    TypedDict,
    final,
    override,
)

import numpy as np
import pandas as pd
from pydantic import Field
from sklearn.decomposition import PCA

from mosaic.core.pipeline.feature_levels import RelatesLevel
from mosaic.core.pipeline.job import Cancelled, CancelToken
from mosaic.core.pipeline.progress import ProgressCallback
from mosaic.core.entry import Entry, parse_entry_key
from mosaic.core.individuals import iter_series, series_columns
from mosaic.core.pipeline.series_context import (
    check_frame_order,
    part_step,
    require_frame,
)
from mosaic.core.spaces import TRACK_SPACES, TrackSpace
from mosaic.core.timebase import frame_step, warn_if_table_irregular
from mosaic.core.pipeline.column_contract import (
    Column,
    ParamColumn,
    Payload,
    Provides,
    Requirement,
    kept,
)
from mosaic.core.pipeline.types import (
    COLUMNS,
    DependencyLookup,
    InputRequire,
    Inputs,
    InputStream,
    JoblibArtifact,
    JoblibLoadSpec,
    Result,
    SeriesContext,
    SeriesWalk,
    SeriesWindow,
)
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.params import (
    HASH_EXCLUDE,
    Declared,
    Params,
)

from .arhmm_model import ARHMM, FitIteration, fit_numba, predict_numba
from .helpers import (
    RunExclusions,
    SeriesRuns,
    chosen_payload_columns,
    iter_runs,
    iter_series_positions,
    label_rows,
    label_series,
    no_labels,
    refuse_repeated_series_rows,
    with_source_time,
    write_bundle,
)
from .named_model import named_model_file
from .registry import register_feature
from .types import PAYLOAD_COLUMNS_DESCRIPTION, PayloadColumnNames

if TYPE_CHECKING:
    import numpy.typing as npt
    from pandas._typing import Scalar

log = logging.getLogger(__name__)


# --- Model artifact ---


class ArHmmExcluded(TypedDict):
    """The rows a ``series: "recording"`` fit left out of its runs."""

    nonfinite: int
    short_run: int
    short_runs: int


class ArHmmModelBundle(TypedDict):
    model: ARHMM
    pca: PCA | None
    scaler_mean: np.ndarray | None
    scaler_std: np.ndarray | None
    feature_columns: list[str]
    downsample_rate: int | None
    version: str
    excluded: NotRequired[ArHmmExcluded]
    # The value each missing input reads as. Only a ``series: "entry"`` fit
    # with ``standardize`` off stores it.
    fill_means: NotRequired[np.ndarray]


class ArHmmModelArtifact(JoblibArtifact[ArHmmModelBundle]):
    """Fitted AR-HMM model bundle (arhmm_model.joblib)."""

    feature: str = "arhmm"
    pattern: str = "arhmm_model.joblib"
    load: JoblibLoadSpec = Field(default_factory=JoblibLoadSpec)


_MODEL_DESCRIPTION = (
    "The arhmm_model.joblib of an arhmm run to apply, such as a fit step "
    "scoped to the training groups. Unset, the model is fit from scratch on "
    "the entries in scope. Set, nothing is fitted, the entries in scope leave "
    "the run id, and a model that cannot be found is refused."
)

_PCA_DIM_DESCRIPTION = (
    "How many components PCA reduces the feature dimensionality to "
    "before fitting. Unset, no PCA is applied. Ignored when it is not "
    "smaller than the number of input feature columns."
)

_N_STATES_DESCRIPTION = (
    "The maximum number of HMM states. Pruned down after fitting when "
    "prune_threshold is greater than zero."
)

_N_LAGS_DESCRIPTION = (
    "How many preceding steps enter as autoregressive regressors. A "
    "step is one row of the sequence being fit, which is a video frame "
    "unless downsample_rate has subsampled it. At 0 nothing is regressed on "
    "and each state is a Gaussian with its own mean and covariance, so the "
    "model is a sticky Gaussian HMM, for example over the latents of vame."
)

_STICKY_WEIGHT_DESCRIPTION = (
    "The extra pseudo-count added to the diagonal of the transition "
    "matrix, encouraging state persistence across frames."
)

_N_ITER_DESCRIPTION = "The ceiling on EM passes per restart."

_TOL_DESCRIPTION = (
    "The convergence tolerance on the relative change in "
    "log-likelihood between EM iterations."
)

_N_RESTARTS_DESCRIPTION = (
    "How many random restarts run, keeping the one with the best log-likelihood."
)

_STANDARDIZE_DESCRIPTION = (
    "Z-score every feature column before fitting. When False, raw "
    "values are used directly, and under series entry a missing value still "
    "reads as the mean of its column."
)

_DOWNSAMPLE_RATE_DESCRIPTION = (
    "The factor every sequence is subsampled by before fitting and "
    "inference, upsampled back afterward. Unset, no downsampling is "
    "applied."
)

_PRUNE_THRESHOLD_DESCRIPTION = (
    "The posterior mass fraction below which a fitted state is dropped."
)

_RANDOM_STATE_DESCRIPTION = (
    "The random seed for PCA and model fitting, for reproducible restarts."
)

_SERIES_DESCRIPTION = (
    "What a series is. entry reads each individual's rows within one entry, "
    "joins a gap by reading a missing value as the mean of its column in the fit, "
    "and decodes each entry alone. A model fitted with standardize off that "
    "lacks column means, from an earlier release or a recording fit, reads "
    "a missing value as 0 and warns. Fit it again. recording reads each "
    "individual's rows across the entries of "
    "one recording part, and a run is a stretch of consecutive frames with finite "
    "inputs: a missing frame, a non-finite input and a part's end each end a run, "
    "nothing is filled, and a run of n_lags rows or fewer, after downsample_rate, "
    "is left out of the fit and has no state. Each run is decoded whole, so the "
    "states do not depend on where the recording was cut into entries. It "
    "refuses a table without frame, a part whose frames restart across its "
    "entries or whose entries step differently, and overlap_frames. A pose table "
    "with per-keypoint dropouts or dropped frames forms many short runs. "
    "resample-tracks puts dropped frames on a regular grid as rows of NaN and "
    "does not fill a hole. Fill the holes first, for example with max_gap on "
    "pose-egocentric or with movement-filter-interpolate, or keep entry."
)

_BACKEND_DESCRIPTION = (
    "The compute backend for EM and Viterbi decoding. auto uses the "
    "numba-compiled path when available and falls back to numpy. numba "
    "requests the compiled path but still falls back to numpy if it "
    "raises. numpy forces the plain path."
)


# --- Missing values ---


# A column whose spread is below this holds one value.
_ZERO_SPREAD = 1e-10
# A column whose spread is below this share of its size is nearly constant. A speed
# taken from float32 positions a few thousand pixels from the origin spreads by some
# 1e-4 of its size through rounding alone.
_NEARLY_CONSTANT = 1e-3


def _finite_moments(sequences: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Return the mean and standard deviation of each column over its finite values.

    Two passes over the sequences, so that no copy of all of them is made. A
    column without a finite value has mean 0 and standard deviation 0.
    """
    n_columns = sequences[0].shape[1]
    count = np.zeros(n_columns)
    total = np.zeros(n_columns)
    for sequence in sequences:
        finite = np.isfinite(sequence)
        count += finite.sum(axis=0)
        total += np.where(finite, sequence, 0.0).sum(axis=0)
    mean = np.divide(total, count, out=np.zeros(n_columns), where=count > 0)
    squares = np.zeros(n_columns)
    for sequence in sequences:
        finite = np.isfinite(sequence)
        squares += (np.where(finite, sequence - mean, 0.0) ** 2).sum(axis=0)
    std = np.sqrt(np.divide(squares, count, out=np.zeros(n_columns), where=count > 0))
    return mean, std


def _check_spread(columns: list[str], mean: np.ndarray, std: np.ndarray) -> None:
    """Warn about the nearly constant *columns*, and refuse when all of them are.

    The moments are those of the input, before standardizing and PCA. Afterwards
    rounding noise has the spread of a signal, and a component names no column.
    The size of a column is its root mean square.

    Raises:
        ValueError: If every column is nearly constant, so EM has nothing to fit.
    """
    size = np.hypot(mean, std)
    flat = std <= np.maximum(_ZERO_SPREAD, _NEARLY_CONSTANT * size)
    named = [name for name, is_flat in zip(columns, flat) if is_flat]
    if flat.all():
        msg = (
            f"[arhmm] every input column is nearly constant: {named}. There is "
            "nothing to fit, and the states would describe rounding noise. Give "
            "the model an input that changes."
        )
        raise ValueError(msg)
    if named:
        log.warning(
            "[arhmm] these input columns are nearly constant, so the states say "
            "little about them: %s",
            named,
        )


def _fill_missing(arr: np.ndarray, fill: np.ndarray | float) -> np.ndarray:
    """Return *arr* with each non-finite value set to *fill*, a value per column."""
    return np.where(np.isfinite(arr), arr, fill)


def _print_exclusions(where: str, excluded: RunExclusions) -> None:
    """Report the rows that *where* leaves out of its runs, when there are any."""
    if excluded.nonfinite or excluded.short_run:
        print(
            f"[arhmm] excluded from {where}: {excluded.nonfinite} rows with a "
            f"non-finite input, {excluded.short_run} rows in {excluded.short_runs} "
            "runs of n_lags rows or fewer",
            file=sys.stderr,
        )


def _shows_step(frames: npt.NDArray[np.float64]) -> bool:
    """Return whether *frames* hold two distinct finite values, which give a step."""
    return np.unique(frames[np.isfinite(frames)]).size >= 2


class _PartReader:
    """The fit columns of one recording part, read as its entries arrive.

    Each entry's frames are checked against the entries before it as it is added,
    so a part that restarts or changes its step refuses the fit before the rest
    of the stream is read.
    """

    def __init__(self, columns: list[str]) -> None:
        self.columns = columns
        self._rows: list[pd.DataFrame] = []
        self._last: tuple[Entry, npt.NDArray[np.float64]] | None = None
        self._stepped: tuple[Entry, npt.NDArray[np.float64]] | None = None

    def add(self, entry: Entry, df: pd.DataFrame) -> None:
        """Check *df* against the part so far and keep its fit columns.

        Raises:
            SeriesPartRefused: If the entry's frames do not follow the entries
                before it, or it steps differently from them.
        """
        frames = df[COLUMNS.frame_col].to_numpy(dtype=np.float64)
        member = (entry, frames)
        if self._last is not None:
            check_frame_order([self._last, member])
        if np.isfinite(frames).any():
            self._last = member
        if _shows_step(frames):
            if self._stepped is None:
                self._stepped = member
            else:
                _ = part_step([self._stepped, member])
        keep = [COLUMNS.frame_col, *series_columns(df), *self.columns]
        self._rows.append(df[keep])

    def runs(self, n_lags: int, downsample_rate: int | None) -> SeriesRuns:
        """Return the runs of the part's rows, at the step its entries share.

        The runs come sorted by series key and first frame, so their order
        does not depend on which entry holds an individual's first row.
        """
        step = 1.0 if self._stepped is None else part_step([self._stepped])
        rows = pd.concat(self._rows, ignore_index=True)
        return iter_runs(
            rows, self.columns, step, n_lags, downsample_rate, sort_ids=True
        )


# --- Feature class ---


@final
@register_feature
class ArHmmFeature:
    """AR-HMM behavioral syllable discovery as a pipeline feature.

    Fits an autoregressive Hidden Markov Model across all input sequences
    and assigns per-frame syllable labels via Viterbi decoding. A sequence is
    one individual's rows, or for a pair table the rows of one ordered pair
    and perspective, so the model never reads one animal's frame after
    another's. The output carries the columns that identify its rows and the
    ``time`` of each frame when the input has it. The model reads rows as evenly
    spaced, so an input whose time axis steps unevenly after ``downsample_rate``
    is warned about, and ``resample-tracks`` places it on a uniform grid.

    Under ``series: "recording"`` a series is one individual's rows across the
    entries of a recording part, and the model reads runs of consecutive frames
    with finite inputs instead of an entry's rows. A missing frame, a non-finite
    input and a part's end each end a run, nothing is filled, and a run of
    ``n_lags`` rows or fewer after ``downsample_rate`` is left out of the fit and
    has no state. Each run is decoded whole, so the states do not depend on where
    the recording was cut. The fit refuses a table without ``frame``, frames
    restarting across the entries of a part, entries of one part stepping
    differently, and ``overlap_frames``. A pose table with per-keypoint dropouts
    or dropped frames forms many short runs. ``resample-tracks`` puts dropped
    frames on a regular grid as rows of NaN and does not fill a hole. Fill the
    holes first, for example with ``max_gap`` on ``pose-egocentric`` or with
    ``movement-filter-interpolate``, or keep ``"entry"``. The model bundle then
    records the rows left out, as ``excluded``.

    Under ``series: "entry"`` a missing value reads as the mean of its column over
    the finite values of the fit, with ``standardize`` on or off. With it off, the
    model bundle records the means as ``fill_means``, and decoding reads them. A
    bundle of an unstandardized model without ``fill_means``, from an earlier
    release or a ``"recording"`` fit, reads a missing value as 0. The states of
    earlier runs that apply it stay the same. It warns once. Fit it again to store
    the means.

    A fit warns about each input column that is nearly constant, and is refused
    when every one is.

    Field documentation is on
    :class:`~mosaic.behavior.feature_library.arhmm.ArHmmFeature.Params`.
    """

    category = "global"
    costly_fit = True  # a superseded-run cleanup keeps its runs
    # Learns from its inputs. ``__init__`` clears this and ``scope_dependent`` for a
    # run given a model, which applies it.
    fits = True
    name = "arhmm"
    series_walk: ClassVar[SeriesWalk] = "until_break"
    # NOTE: bump only when the *model math* changes, not for a backend swap.
    # Backends are numerically equivalent on input that varies, which a fit
    # requires (``_check_spread``), so a stable version lets numpy- and
    # numba-computed runs share one cache entry
    # (run_id = f"{version}-{params_hash}", and `backend` is HASH_EXCLUDE).
    # 0.2: ``nn_id`` and ``attention_target_id``, track ids, are no longer
    # fitted (``BOOKKEEPING_COLS``).
    # 0.3: a pair table is read as one series per ``(id1, id2, perspective)``
    # and the output carries those columns. Under 0.2 its two perspectives were
    # one sequence of interleaved rows.
    # 0.4: the output keeps ``time`` when the input has it, and an uneven time axis
    # is warned about.
    # 0.5: ``label_id``, ``chunk_id`` and ``interaction_id``, label and counter
    # columns, are no longer fitted (``BOOKKEEPING_COLS``).
    version = "0.5"
    parallelizable = False
    # The entries in scope are the training set, so a fit hashes them. A run given
    # a ``model`` applies it to each entry alone and hashes none.
    scope_dependent = True
    relates: RelatesLevel = "none"
    accepts_overlap = (
        False  # decodes a whole sequence at once, so context is not a window
    )
    consumed_roots: tuple[str, ...] = ()
    # The output is keyed as the input is: by id for individuals, by the ordered
    # pair for a pair table.
    emits: EmitsLevel = "as-input"
    follows_ids: bool = True
    track_spaces: ClassVar[frozenset[TrackSpace]] = frozenset(TRACK_SPACES)
    # Apply decodes each series' payload columns in frame order, every one or
    # those that ``columns`` names. A series is an individual or an ordered
    # pair. Its code names the frame column literally, and so does this
    # declaration. The fit refuses each named column that the input lacks.
    requires: ClassVar[tuple[Requirement, ...]] = (
        Column("frame"),
        Payload(),
        ParamColumn("columns"),
    )
    provides: ClassVar[Provides] = Provides(
        adds=(Column("frame"), Column("syllable")),
        conditional=kept(
            "time", "id", "id1", "id2", "perspective", "group", "sequence"
        ),
    )
    ModelArtifact = ArHmmModelArtifact

    class Inputs(Inputs[Result]):
        _require: ClassVar[InputRequire] = "nonempty"

    class Params(Params):
        focus_parameters: ClassVar[tuple[str, ...]] = (
            "n_states",
            "n_lags",
            "sticky_weight",
        )
        value_terms: ClassVar[tuple[str, ...]] = ("missing_fill",)

        model: Annotated[
            ArHmmModelArtifact | None,
            Declared(_MODEL_DESCRIPTION, descriptive_name="Trained model to use"),
        ] = None
        pca_dim: Annotated[
            int | None,
            Declared(
                _PCA_DIM_DESCRIPTION, descriptive_name="Number of principal components"
            ),
        ] = Field(default=None, ge=1)
        n_states: Annotated[
            int,
            Declared(
                _N_STATES_DESCRIPTION, descriptive_name="Maximum number of states"
            ),
        ] = Field(default=50, ge=2)
        n_lags: Annotated[
            int,
            Declared(
                _N_LAGS_DESCRIPTION, descriptive_name="Number of autoregressive lags"
            ),
        ] = Field(default=1, ge=0)
        sticky_weight: Annotated[
            float,
            Declared(
                _STICKY_WEIGHT_DESCRIPTION, descriptive_name="State stickiness weight"
            ),
        ] = Field(default=100.0, ge=0)
        n_iter: Annotated[
            int,
            Declared(
                _N_ITER_DESCRIPTION,
                unit="iterations",
                descriptive_name="Maximum EM passes per restart",
            ),
        ] = Field(default=200, ge=1)
        tol: Annotated[
            float, Declared(_TOL_DESCRIPTION, descriptive_name="Convergence tolerance")
        ] = Field(default=1e-4, gt=0)
        n_restarts: Annotated[
            int,
            Declared(
                _N_RESTARTS_DESCRIPTION, descriptive_name="Number of random restarts"
            ),
        ] = Field(default=1, ge=1)
        standardize: Annotated[
            bool,
            Declared(
                _STANDARDIZE_DESCRIPTION, descriptive_name="Standardize each column"
            ),
        ] = True
        downsample_rate: Annotated[
            int | None,
            Declared(
                _DOWNSAMPLE_RATE_DESCRIPTION, descriptive_name="Downsampling factor"
            ),
        ] = Field(default=None, ge=1)
        prune_threshold: Annotated[
            float,
            Declared(
                _PRUNE_THRESHOLD_DESCRIPTION,
                descriptive_name="Minimum state usage fraction",
            ),
        ] = Field(default=0.01, ge=0, le=1)
        random_state: Annotated[
            int, Declared(_RANDOM_STATE_DESCRIPTION, descriptive_name="Random seed")
        ] = 42
        columns: Annotated[
            PayloadColumnNames | None,
            Declared(PAYLOAD_COLUMNS_DESCRIPTION, descriptive_name="Columns to use"),
        ] = None
        # HASH_EXCLUDE: backends are numerically equivalent on input that varies, so
        # this is dropped from the run_id hash (a numpy run and a numba run share
        # one cache entry).
        backend: Annotated[
            Literal["auto", "numpy", "numba"],
            HASH_EXCLUDE,
            Declared(_BACKEND_DESCRIPTION, descriptive_name="Software backend"),
        ] = "auto"
        series: Annotated[
            Literal["entry", "recording"],
            Declared(_SERIES_DESCRIPTION, descriptive_name="Span of each series"),
        ] = "entry"

        @override
        def identity_dump(self) -> dict[str, object]:
            """The hashed params, with ``series`` left out while it is ``"entry"``.

            A run that reads each entry alone has the identity it had before the
            field existed.

            A fit under ``"entry"`` with ``standardize`` off adds
            ``missing_fill``: it reads a missing value as the column mean, where
            it read 0. A run given a ``model`` omits the term, because the model's
            run id names the values.
            """
            dumped = self.drop_at_default(super().identity_dump(), ("series",))
            if not self.standardize and self.series == "entry" and self.model is None:
                dumped["missing_fill"] = "column_mean"
            return dumped

    def __init__(
        self,
        inputs: ArHmmFeature.Inputs,
        params: dict[str, object] | None = None,
    ) -> None:
        self.inputs = inputs
        self.params = self.Params.from_overrides(params)
        # A run given a model applies it and learns nothing: a held-out group may be
        # in its scope, and the scope is not part of what the run is.
        self.scope_dependent = self.params.model is None
        self.fits = self.params.model is None

        # ``run_feature`` sets these on a feature that has them.
        self.progress_callback: ProgressCallback | None = None
        self.cancel_token: CancelToken | None = None

        self._model: ARHMM | None = None
        self._pca: PCA | None = None
        self._scaler_mean: np.ndarray | None = None
        self._scaler_std: np.ndarray | None = None
        self._feature_columns: list[str] | None = None
        self._excluded: ArHmmExcluded | None = None
        self._fill_means: np.ndarray | None = None
        self._warned_zero_fill = False

    # --- Feature protocol ---

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        self._model = None
        self._pca = None
        self._scaler_mean = None
        self._scaler_std = None
        self._feature_columns = None
        self._excluded = None
        self._fill_means = None
        self._warned_zero_fill = False

        # Branch 1: cached model in run_root
        cached_path = run_root / "arhmm_model.joblib"
        if cached_path.exists():
            self._load_bundle(ArHmmModelArtifact().from_path(cached_path))
            return True

        # Branch 2: pre-fitted model from artifact_paths. A model that was named
        # and is not there is refused: fitting in its place would store a model of
        # this scope under an id that names the missing one.
        if self.params.model is not None:
            path = named_model_file(self.name, self.params.model, artifact_paths)
            self._load_bundle(self.params.model.from_path(path))
            return True

        return False

    def fit(self, inputs: InputStream) -> None:
        p = self.params
        self._fill_means = None
        if p.series == "recording":
            sequences, excluded = self._recording_sequences(inputs)
            self._excluded = ArHmmExcluded(
                nonfinite=excluded.nonfinite,
                short_run=excluded.short_run,
                short_runs=excluded.short_runs,
            )
            _print_exclusions("the fit", excluded)
        else:
            self._excluded = None
            sequences = self._entry_sequences(inputs)

        if not sequences:
            msg = "[arhmm] No valid sequences found for fitting."
            raise RuntimeError(msg)

        D = sequences[0].shape[1]
        print(
            f"[arhmm] Fitting on {len(sequences)} sequences, "
            f"{D} features, n_states={p.n_states}, n_lags={p.n_lags}",
            file=sys.stderr,
        )
        n_missing = sum(int((~np.isfinite(s)).sum()) for s in sequences)
        if n_missing:
            total = sum(s.size for s in sequences)
            print(
                f"[arhmm] {n_missing} non-finite values ({100 * n_missing / total:.1f}%) "
                "read as missing",
                file=sys.stderr,
            )

        mean, std = _finite_moments(sequences)
        _check_spread(self._feature_columns or [], mean, std)

        # Read a missing value as its column's mean over the finite values,
        # which is 0 once standardized.
        if p.standardize:
            std[std < _ZERO_SPREAD] = 1.0
            self._scaler_mean, self._scaler_std = mean, std
            sequences = [(s - self._scaler_mean) / self._scaler_std for s in sequences]
        if p.series == "entry":
            if not p.standardize:
                self._fill_means = mean
            fill = 0.0 if self._fill_means is None else self._fill_means
            sequences = [_fill_missing(s, fill) for s in sequences]

        # PCA
        if p.pca_dim is not None and p.pca_dim < D:
            all_data = np.vstack(sequences)
            self._pca = PCA(n_components=p.pca_dim, random_state=p.random_state)
            self._pca.fit(all_data)
            sequences = [self._pca.transform(s) for s in sequences]
            print(
                f"[arhmm] PCA: {D} → {p.pca_dim} components "
                f"({self._pca.explained_variance_ratio_.sum():.1%} variance)",
                file=sys.stderr,
            )

        # Fit AR-HMM (backend-dispatched; numpy is the always-available fallback)
        backend = self._select_backend()
        if backend == "numba":
            try:
                self._model = fit_numba(
                    sequences,
                    n_states=p.n_states,
                    n_lags=p.n_lags,
                    sticky_weight=p.sticky_weight,
                    n_iter=p.n_iter,
                    tol=p.tol,
                    n_restarts=p.n_restarts,
                    random_state=p.random_state,
                    on_iteration=self._on_iteration,
                )
            except Cancelled:
                raise
            except Exception as exc:  # noqa: BLE001 - any numba failure → numpy
                log.warning(
                    "[arhmm] numba backend failed (%s); falling back to numpy.",
                    exc,
                )
                backend = "numpy"
        if backend == "numpy":
            self._model = ARHMM(
                n_states=p.n_states,
                n_lags=p.n_lags,
                sticky_weight=p.sticky_weight,
                n_iter=p.n_iter,
                tol=p.tol,
                n_restarts=p.n_restarts,
                random_state=p.random_state,
            ).fit(sequences, on_iteration=self._on_iteration)

        # Prune unused states
        if p.prune_threshold > 0:
            self._model.prune_states(sequences, threshold=p.prune_threshold)

        n_states = self._model.n_states
        print(f"[arhmm] Fit complete: {n_states} active states.", file=sys.stderr)

    def _fitted_columns(self) -> list[str]:
        """Return the columns of the fitted model.

        Raises:
            RuntimeError: If no model is fitted or loaded.
        """
        if self._model is None or self._feature_columns is None:
            msg = "AR-HMM not fitted — call fit() or load_state() first."
            raise RuntimeError(msg)
        return self._feature_columns

    def _choose_columns(self, df: pd.DataFrame) -> list[str]:
        """Return the columns the model reads, choosing them from *df* at the first entry."""
        if self._feature_columns is None:
            self._feature_columns = chosen_payload_columns(
                df, self.params.columns, self.name
            )
            if not self._feature_columns:
                msg = "[arhmm] No numeric feature columns found in input."
                raise RuntimeError(msg)
        return self._feature_columns

    def _entry_sequences(self, inputs: InputStream) -> list[np.ndarray]:
        """Return each series of each entry, which a gap is filled across."""
        sequences: list[np.ndarray] = []
        for _, df in inputs():
            cols = self._choose_columns(df)
            refuse_repeated_series_rows(df, self.name)
            self._warn_if_irregular(df)
            for _, rows in iter_series(df):
                arr = self._df_to_array(rows, cols)
                if arr is not None:
                    sequences.append(arr)
        return sequences

    def _recording_sequences(
        self, inputs: InputStream
    ) -> tuple[list[np.ndarray], RunExclusions]:
        """Return the sampled rows of each run of each recording part, and the exclusions.

        The runs come in the order of the parts in the stream, which is recording
        order, and within a part sorted by series key and first frame.

        Raises:
            SeriesPartRefused: If an entry has no ``frame``, or a part's frames
                restart or its entries step differently.
            ValueError: If the stream names no recording part for an entry.
        """
        sequences: list[np.ndarray] = []
        excluded = RunExclusions()
        reader: _PartReader | None = None
        current_part: str | None = None
        for entry_key, df in inputs():
            require_frame(df, self.name)
            columns = self._choose_columns(df)
            refuse_repeated_series_rows(df, self.name)
            self._warn_if_irregular(df)
            part = inputs.parts.get(entry_key)
            if part is None:
                msg = (
                    "[arhmm] series 'recording' needs the recording part of each "
                    f"entry, and the stream names none for {entry_key}"
                )
                raise ValueError(msg)
            if reader is None or part != current_part:
                if reader is not None:
                    self._take_runs(reader, sequences, excluded)
                reader = _PartReader(columns)
                current_part = part
            reader.add(parse_entry_key(entry_key), df)
        if reader is not None:
            self._take_runs(reader, sequences, excluded)
        return sequences, excluded

    def _take_runs(
        self,
        reader: _PartReader,
        sequences: list[np.ndarray],
        excluded: RunExclusions,
    ) -> None:
        """Append the sampled rows of the part's runs to *sequences*, and count the rest."""
        walk = reader.runs(self.params.n_lags, self.params.downsample_rate)
        sequences.extend(
            run.sampled[reader.columns].to_numpy(dtype=np.float64) for run in walk
        )
        excluded.nonfinite += walk.excluded.nonfinite
        excluded.short_run += walk.excluded.short_run
        excluded.short_runs += walk.excluded.short_runs

    def _on_iteration(self, iteration: FitIteration) -> None:
        """Stop a cancelled fit, and report the iteration that just ran.

        The progress pair counts iterations over every restart, so a restart
        that converges early leaves the pair short of its total. The metrics
        name the restart, the iteration, ``n_iter`` and the log likelihood.
        """
        if self.cancel_token is not None:
            self.cancel_token.raise_if_cancelled()
        if self.progress_callback is not None:
            self.progress_callback.on_epoch_end(
                iteration.restart * iteration.n_iter + iteration.iteration,
                iteration.n_restarts * iteration.n_iter,
                {
                    "restart": float(iteration.restart),
                    "iteration": float(iteration.iteration),
                    "n_iter": float(iteration.n_iter),
                    "log_likelihood": iteration.log_likelihood,
                },
            )

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = self._fitted_columns()
        if self.params.series == "recording":
            context = self._series_context(df)
            frames = df[COLUMNS.frame_col]
            first, last = (int(frames.min()), int(frames.max())) if len(df) else (0, 0)
            return self.apply_window(
                df, SeriesWindow(context, first, last, first, last, True, True)
            )

        refuse_repeated_series_rows(df, self.name)
        self._warn_if_irregular(df)
        left_out: list[int] = []

        def decode(_: tuple[Scalar, ...], rows: pd.DataFrame) -> np.ndarray | None:
            states = self._apply_one(rows, cols)
            if states is None:
                left_out.append(len(rows))
            return states

        result = self._with_time(label_series(df, decode), df)
        if left_out:
            print(
                f"[arhmm] {len(left_out)} series of {sum(left_out)} rows are too "
                f"short to decode and have no states",
                file=sys.stderr,
            )
        return result

    def series_context(self, core: pd.DataFrame) -> SeriesContext | None:
        """Return how far the model reads beside an entry, or ``None`` per entry.

        Args:
            core: The entry's own table.

        Returns:
            ``None`` under ``series: "entry"``. Under ``"recording"`` a context
            that reads each series until it breaks on a non-finite value of a fit
            column.

        Raises:
            SeriesPartRefused: Under ``"recording"``, if *core* has no ``frame``.
        """
        if self.params.series == "entry":
            return None
        return self._series_context(core)

    def _series_context(self, core: pd.DataFrame) -> SeriesContext:
        require_frame(core, self.name)
        columns = self._feature_columns
        if columns is None:
            columns = chosen_payload_columns(core, self.params.columns, self.name)
        return SeriesContext(until_break=True, breaks_on=tuple(columns))

    def apply_window(self, df: pd.DataFrame, window: SeriesWindow) -> pd.DataFrame:
        """Decode each run of *df* whole, and return a state per decoded row.

        A run is a stretch of one series' consecutive frames whose fit columns
        are all finite. A row outside every run, because its input is not finite
        or its run is too short, has no row in the result. Each run of
        ``downsample_rate`` samples gives every row of the run the state of the
        sample at or before it.

        Args:
            df: The rows to decode, which hold whole runs.
            window: The rows of the recording that *df* holds. The model decodes
                whole runs, so the window sizes nothing here.

        Returns:
            The ``frame``, ``syllable``, the series key columns, ``group`` and
            ``sequence``, and ``time`` where *df* has it, of each decoded row.

        Raises:
            RuntimeError: If no model is fitted or loaded.
            SeriesPartRefused: If *df* has no ``frame``.
        """
        cols = self._fitted_columns()
        del window
        require_frame(df, self.name)
        refuse_repeated_series_rows(df, self.name)
        self._warn_if_irregular(df)
        step = frame_step(df[COLUMNS.frame_col].to_numpy(dtype=np.float64))
        walk = iter_runs(
            df, cols, step, self.params.n_lags, self.params.downsample_rate
        )
        decoded = [
            label_rows(run.rows, self._decode_run(run.sampled[cols], len(run.rows)))
            for run in walk
        ]
        _print_exclusions("decoding", walk.excluded)
        result = pd.concat(decoded, ignore_index=True) if decoded else no_labels(df)
        return self._with_time(result, df)

    def save_state(self, run_root: Path) -> None:
        if self._model is None or self._feature_columns is None:
            return
        run_root.mkdir(parents=True, exist_ok=True)

        bundle: ArHmmModelBundle = {
            "model": self._model,
            "pca": self._pca,
            "scaler_mean": self._scaler_mean,
            "scaler_std": self._scaler_std,
            "feature_columns": self._feature_columns,
            "downsample_rate": self.params.downsample_rate,
            "version": self.version,
        }
        if self._excluded is not None:
            bundle["excluded"] = self._excluded
        if self._fill_means is not None:
            bundle["fill_means"] = self._fill_means
        write_bundle(run_root / "arhmm_model.joblib", bundle)

    # --- Helpers ---

    def _select_backend(self) -> str:
        """Resolve the compute backend.

        ``"auto"`` prefers the numba path (a core dependency) and falls back to
        numpy if numba can't be imported.
        """
        b = self.params.backend
        if b in ("numpy", "numba"):
            return b
        try:  # auto
            import numba  # noqa: F401
        except Exception:  # pragma: no cover - numba is a core dependency
            return "numpy"
        return "numba"

    def _load_bundle(self, bundle: ArHmmModelBundle) -> None:
        self._model = bundle["model"]
        self._pca = bundle["pca"]
        self._scaler_mean = bundle["scaler_mean"]
        self._scaler_std = bundle["scaler_std"]
        self._feature_columns = bundle["feature_columns"]
        self._fill_means = bundle.get("fill_means")

    def _warn_if_irregular(self, df: pd.DataFrame) -> None:
        """Warn when the rows the model reads from *df* are unevenly spaced in time.

        The rows are those left after ``downsample_rate`` keeps every n-th row of
        each series. A table without a ``time`` column, or whose rate cannot be
        measured, is left unreported.
        """
        if COLUMNS.time_col not in df.columns:
            return
        rate = self.params.downsample_rate
        read = df
        if rate is not None and rate > 1:
            positions = [at[::rate] for at in iter_series_positions(df)]
            if not positions:
                return
            read = df.iloc[np.concatenate(positions)]
        warn_if_table_irregular(read, self.name)

    def _df_to_array(self, df: pd.DataFrame, cols: list[str]) -> np.ndarray | None:
        """Convert a series to a numpy array for AR-HMM, with downsampling.

        A non-finite value is NaN in the result: standardizing reads the finite
        values only, and :func:`_fill_missing` fills the rest.
        """
        arr = df[cols].to_numpy(dtype=np.float64)
        arr = np.where(np.isfinite(arr), arr, np.nan)

        # Downsample
        if self.params.downsample_rate is not None and self.params.downsample_rate > 1:
            arr = arr[:: self.params.downsample_rate]

        # Skip sequences too short for AR
        if arr.shape[0] <= self.params.n_lags:
            return None

        return arr

    def _apply_one(self, df: pd.DataFrame, cols: list[str]) -> np.ndarray | None:
        """Apply the fitted model to a single sub-sequence.

        Returns:
            The state of each row, or ``None`` for a sequence too short for the
            model to decode, which the fit leaves out as well.
        """
        original_len = len(df)
        arr = df[cols].to_numpy(dtype=np.float64)

        ds_rate = self.params.downsample_rate
        if ds_rate is not None and ds_rate > 1:
            arr = arr[::ds_rate]
        if arr.shape[0] <= self.params.n_lags:
            return None

        return self._decode(arr, original_len, fill_missing=True)

    def _decode_run(self, sampled: pd.DataFrame, length: int) -> np.ndarray:
        """Decode a run from its sampled rows, and give each of its *length* rows a state."""
        arr = sampled.to_numpy(dtype=np.float64)
        return self._decode(arr, length, fill_missing=False)

    def _decode(
        self, arr: np.ndarray, length: int, *, fill_missing: bool
    ) -> np.ndarray:
        """Return the state of each of *length* rows from their sampled values *arr*.

        Args:
            arr: The model inputs of the rows that downsampling kept, in order.
            length: The rows before downsampling, which the states are repeated
                up to.
            fill_missing: Whether a non-finite value reads as its column's
                mean, or as 0 in an unstandardized model that lacks stored means.
        """
        assert self._model is not None

        # Standardize, then read a missing value as its column's mean
        if self._scaler_mean is not None and self._scaler_std is not None:
            arr = (arr - self._scaler_mean) / self._scaler_std
        if fill_missing:
            arr = _fill_missing(arr, self._fill_value(arr))

        # PCA
        if self._pca is not None:
            arr = self._pca.transform(arr)

        # Viterbi decode (numba when available; labels identical to numpy)
        if self._select_backend() == "numba":
            try:
                syllables = predict_numba(self._model, arr)
            except Exception as exc:  # noqa: BLE001 - any numba failure → numpy
                log.warning("[arhmm] numba predict failed (%s); using numpy.", exc)
                syllables = self._model.predict(arr)
        else:
            syllables = self._model.predict(arr)

        # Upsample if downsampled
        ds_rate = self.params.downsample_rate
        if ds_rate is not None and ds_rate > 1:
            syllables = np.repeat(syllables, ds_rate)[:length]

        return syllables

    def _fill_value(self, arr: np.ndarray) -> np.ndarray | float:
        """Return the value that each missing input of *arr* reads as.

        A standardized column has mean 0. An unstandardized model without stored
        means reads 0 as well. Earlier runs applied it that way. It warns once
        when it meets a missing value.
        """
        if self._fill_means is not None:
            return self._fill_means
        if (
            self._scaler_mean is None
            and not self._warned_zero_fill
            and not np.isfinite(arr).all()
        ):
            self._warned_zero_fill = True
            log.warning(
                "[arhmm] this unstandardized model lacks column means. A missing "
                "value reads as 0 in the column's unit. Fit the model again with "
                "series 'entry' to read it as the column mean."
            )
        return 0.0

    @staticmethod
    def _with_time(result: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
        """Return *result* with the ``time`` of each frame that *df* records."""
        result = with_source_time(result, df)
        if result.empty and COLUMNS.time_col in df.columns:
            result[COLUMNS.time_col] = np.empty(0, dtype=np.float64)
        return result
