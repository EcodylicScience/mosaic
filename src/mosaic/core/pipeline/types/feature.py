from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, final, runtime_checkable

from mosaic.core.annotations.tag_table import TagRead
from mosaic.core.entry import Entry
from mosaic.core.pipeline.types.inputs import InputsLike
from mosaic.core.params import Params
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.spaces import TrackSpace

if TYPE_CHECKING:
    import pandas as pd

    from mosaic.core.dataset import Dataset
    from mosaic.core.pipeline._utils import ResolvedScope
    from mosaic.core.revision_labels import LabelInput

type DependencyLookup = dict[tuple[str, str], LabelInput]
"""What a feature's dependency resolved for each ``(group, sequence)`` entry.

A result lookup and a converted label file answer a ``Path``. A label source that
reads a behavior revision answers a :class:`~mosaic.core.revision_labels.RevisionLabels`.

A definition's params field that names a run gets a lookup of that run's tables.
``apply`` reads the referred table of the entry it computes and of no other, and
``fit`` those of the entries in its stream. A change of another entry's table is
not noticed.
"""


def path_lookup(lookup: DependencyLookup) -> dict[tuple[str, str], Path]:
    """The paths of a lookup that holds no revision.

    Args:
        lookup: A feature's dependency lookup.

    Returns:
        The lookup with each value a ``Path``.

    Raises:
        TypeError: An entry holds a behavior revision's entry, which names no file
            to open by path.
    """
    paths: dict[tuple[str, str], Path] = {}
    for entry, value in lookup.items():
        if not isinstance(value, Path):
            raise TypeError(
                f"entry {entry} holds {value}, a behavior revision's entry, and this "
                "reader opens files by path. Read a converted label file instead."
            )
        paths[entry] = value
    return paths


@final
class InputStream:
    """Factory for fit() input iterators, with entry count metadata.

    Wraps a callable that produces ``(entry_key, DataFrame)`` iterators.
    Each call creates a fresh iterator over the manifest entries.
    ``n_entries`` exposes the total number of entries so features can
    make exact allocation decisions (e.g. train/test split counts)
    without an extra data pass. ``parts`` names the recording part of each
    entry of a run that reads its series across a recording.
    """

    def __init__(
        self,
        factory: Callable[[], Iterator[tuple[str, pd.DataFrame]]],
        n_entries: int,
        parts: Mapping[str, str] | None = None,
    ) -> None:
        self._factory = factory
        self._n_entries = n_entries
        self._parts: Mapping[str, str] = {} if parts is None else dict(parts)

    @property
    def n_entries(self) -> int:
        return self._n_entries

    @property
    def parts(self) -> Mapping[str, str]:
        """The recording part of each entry, by entry key.

        The part is named by its recording's storage name and the key of its
        first member (:meth:`~mosaic.core.pipeline.series_layout.SeriesLayout.part_of`).
        Empty for a stream of a run that does not read its series across a
        recording.
        """
        return self._parts

    def __call__(self) -> Iterator[tuple[str, pd.DataFrame]]:
        return self._factory()


class Feature(Protocol):
    """Declares the 7 attributes and 4 methods that every feature implements.

    ``run_feature`` uses each optional hook below only when the feature defines
    it, which it tests with ``hasattr`` or, for ``close``, with ``isinstance``. A
    feature that implements only the four required methods does not trigger any
    of them.

    - ``bind_dataset(ds)``: binds the dataset to a feature that reopens its media
      (crops, overlay) in addition to the table that the feature is handed.
    - ``bind_run_root(run_root)``: see :class:`BindsRunRoot`.
    - ``bind_fit_inputs(digest)``: see :class:`ResumesFits`.
    - ``pin_from_dataset(ds)``: see :class:`PinsFromDataset`.
    - ``series_context(core)`` and ``apply_window(df, window)``: see
      :class:`ReadsSeriesContext`.
    - ``apply_views(views)``: see :class:`AppliesViews`.
    - ``set_scope(resolved)``: passes the run's chosen tracks variant to a
      feature that resolves tracks itself.
    - ``set_tracklets(by_entry)``: see :class:`SetsTracklets`.
    - ``set_tracks_cameras(by_entry)``: see :class:`SetsTracksCameras`.
    - ``set_mixed_cameras(by_entry)``: see :class:`ReadsEntryVideo`.
    - ``tag_read()``: see :class:`ReadsTags`.
    - ``output_track_space()``: see :class:`DeclaresOutputTrackSpace`.
    - ``progress_callback`` and ``cancel_token``: attributes that a trainer sets
      at construction. ``run_feature`` replaces each with the progress sink and
      cancel token of the attempt. A fit's epoch-level progress then enters the
      attempt's run-log, and a cancel of the attempt stops the fit.
    - ``scope_dependent_for(params)``: see :class:`NarrowsScopeDependence`.
    - ``close()``: see :class:`ClosesResources`.
    - ``check_output(self, meta, run_root) -> bool``: validates the output of a
      cache hit. ``run_feature`` calls it on every candidate cache hit, and the
      pipeline calls it on a feature instance that has loaded no state, so it
      reads only its arguments and its params and writes nothing: it resolves
      files against ``run_root``, the root that holds the parquet (a linked
      dataset's root included), or against an ``output_root`` param, and never
      against state that ``load_state`` or ``bind_dataset`` sets. An entry that
      fails it, or whose call raises, is computed again.

    Every registered feature also declares ``follows_ids: bool``, a class
    attribute outside the protocol, as ``relates`` is. It is ``True`` unless
    ``apply`` reads each row alone: a feature that differences, smooths, windows
    or groups by ``id`` across frames, or that labels a row by its ids, needs ids
    that name one animal over time, and the ids of tracks that carry no tracklets
    restart each frame. The graph reads it from the class without building the
    feature (``Declaration.follows_ids``; a class that declares nothing reads
    ``True``), and it enters no run id or version
    (``tests/behavior/feature_library/test_feature_conformance.py`` fails on a
    feature that leaves it undeclared).

    A feature may also declare ``track_spaces: ClassVar[frozenset[TrackSpace]]``, the
    coordinate spaces it computes in. A feature that takes tracks and declares nothing
    computes in the two 2D spaces, ``image_px`` and ``plane_cm``, so it is refused a
    world-frame table with ``schema_family_mismatch``. A feature that reads no spatial
    column declares every space (``TRACK_SPACES``). A feature whose ``Inputs`` take no
    tracks computes in every space when it declares nothing, and its declaration sets
    only the catalog listing, since the step that reads the tracks is the one checked.
    The declaration enters no run id.

    A feature may also declare ``empty_output_when: ClassVar[ParamIs]``, the
    condition on its params under which each entry's table is empty, as
    ``global-tsne`` declares on ``map_rows``. ``writes_no_rows`` in
    ``column_contract`` reads it. It enters no run id or version, and a feature
    definition that sets it is planned as if it had not.

    A feature may also declare ``keywords: ClassVar[tuple[str, ...]]``, lowercase
    phrases a person may search for that its name and summary lack. The catalog
    search reads them as summary words. They enter no run id or version, and a
    feature definition's keywords are not read.

    A feature may also declare ``multi_label_reader: ClassVar[bool]``, ``True``
    when it reads a ``behavior`` revision as multi-label bouts (one array per
    category, bouts that overlap) in place of one label per frame.
    ``reads_multi_label`` answers it, ``True`` only for a declared ``True``. A
    feature definition may declare it too: its sidecar records the value, and
    a value that is not a bool is refused when the definition is declared.
    """

    name: str
    version: str
    parallelizable: bool
    scope_dependent: bool
    accepts_overlap: bool
    """Whether ``apply`` may be handed rows from the neighboring entries.

    Only asked when a run sets ``overlap_frames > 0``, which is how a feature
    reads across the boundary between the time divisions of one continuous
    recording -- a rolling window, a backward difference, a wavelet, all of which
    otherwise return an edge artifact at every division.

    The cost of saying yes is that ``group`` and ``sequence`` stop being constant
    down the frame. The loader documents them as constant (it is why they are not
    ``ALIGN_COLS``), and a good deal of the library relies on that without saying
    so: a feature that reads its identity from row 0 stamps its neighbor's name
    onto every output row, and one that opens media for that identity reads the
    wrong video. So this is ``True`` only where ``apply`` reads nothing from the
    frame that is true of one entry alone.

    It has no default, for the reason ``scope_dependent`` has none: a default
    would let the next feature ship without answering, and the wrong answer is
    silent in one direction.
    """

    emits: EmitsLevel
    """At what entity level this feature's output is keyed.

    What lets a chain be checked **before it runs**. ``alignment_verdict``
    decides whether two inputs can be joined, and it decides from the identity
    columns each one carries -- so on a produced parquet it needs no declaration
    at all. Before anything has run there is no parquet, and the commonest real
    mistake is exactly the one that check exists to catch: joining an
    individual-level output to a pair-level one shares no identity column, so
    the merge pairs every row of one with every row of the other. Declaring the
    level is what moves that from a runtime surprise to a refused connection.

    The four values, and which identity columns each one means:

    - ``"individual"`` -- one row per ``(frame, id)``, or per ``id`` for a
      per-sequence summary. ``speed-angvel``, ``nearest-neighbor``,
      ``individual-aggregate``.
    - ``"pair"`` -- one row per **ordered** pair per frame: ``id1`` the focal,
      ``id2`` the other, so the key is ``(frame, id1, id2)``. ``perspective``
      is 0 when ``id1`` is the lower id and 1 on the mirror row, and -1 with an
      ``id2`` of -1 on a ``multi-head-classifier`` self row. The ``pair-*`` family,
      ``orientation-rel``, ``interaction-crop-pipeline``.

      The ordering is not decoration. A producer that wrote the ids unswapped on
      the second perspective made ``id1`` mean the focal on some features and the
      lower id on others, and a merge between the two bound every row to the wrong
      perspective while dropping half of one side -- silently, because one side
      was unique on the shared keys and the join read as a broadcast.

      **One spelling and one shape, with no special case.** Not ``id_a``/``id_b``,
      not ``focal_id`` with a target column: ``entity_level_of`` reads identity by
      name, so a frame spelled any other way reads as carrying none at all and is
      permitted a frame-only join. And not an unordered row either, even where the
      quantity is symmetric -- a distance, a mutual-interaction flag -- because a
      lone unordered row matches half of an ordered partner's rows and the merge
      broadcasts rather than refusing. Write the symmetric value on both rows.
      ``tests/behavior/feature_library/test_pair_identity_convention.py`` and the
      sweeps in ``tests/behavior/feature_library/test_feature_conformance.py``
      hold this.
    - ``"unidentified"`` -- no per-animal identity at all: a per-frame or
      per-chunk aggregate over everyone present. ``collective-motion-metrics``,
      ``frame-aggregate``, ``sequence-aggregate``.
    - ``"as-input"`` -- whatever came in goes out. The global fitters augment
      the frame they were given rather than re-keying it. ``temporal-stack`` and
      ``arhmm`` branch on whether their input carries a pair, and ``feral`` writes
      each identity column that its input has.

    **No default**, for the reason ``scope_dependent`` and ``accepts_overlap``
    have none: a default would let the next feature ship without answering, and
    the wrong answer here is silent in the dangerous direction -- a
    pair-producing feature that read as passthrough would have its cartesian
    join *permitted* rather than refused.

    Declare ``"as-input"`` only where the level genuinely follows the input.
    A feature that always produces the same level declares that level, even
    where its only legal input happens to share it.
    """

    consumed_roots: tuple[str, ...]
    """The **source roots this feature opens directly**, outside its inputs.

    The obvious reading is wrong, so read this one. It is not "the roots my data
    came from": a feature consuming ``"tracks"`` declares ``()``, because
    ``tracks/`` is a *derived* root and the manifest already hands it the tables.
    It is the roots the feature reaches past its inputs to read -- today, the two
    that open video through ``resolve_media`` / ``MultiVideoReader``. ``"arenas"``,
    ``"clocks"``, ``"tags"`` and ``"behavior"`` are the roots that are not source
    roots: ``arenas`` is an entry's arena layout digest, ``clocks`` the digest of its
    camera clocks, ``tags`` the digest of the values of the sequence tags that the
    feature reads (``ReadsTags``), and ``behavior`` the digest of its part of the
    behavior revisions. Every run compares them. A feature that calls
    ``read_entry_clocks`` declares ``"clocks"``, and one that reads the tag table
    declares ``"tags"``.

    **Why a tracks-consuming feature declares nothing.** If it carried
    ``tracks_raw``'s composition, a change under ``tracks_raw`` would move its
    identifier without the tracks parquet having changed a byte -- a false
    invalidation, and precisely the "couple every per-sequence feature to the
    whole dataset" hazard the media-storage decision note warns about.

    **Not transitive through the variant identity, which this used to claim.** A
    change under ``tracks_raw`` re-produces the tracks table but does *not* move the
    tracks variant identity: that identity is params-only, and ``tracks_identity``
    says so -- "this names the recipe, not the input". So the ``_tracks`` hash term
    is byte-identical across a re-conversion of changed bytes, and nothing about the
    identifier notices.

    What closes it is a recorded comparison rather than an identifier: the tracks row
    already carries the source composition its table was converted from, and a
    feature row carries that value forward in ``consumed_tracks_composition``, so the
    per-entry cache check compares the two. A feature that reads a feature's output
    carries its upstream row's cell as well. Declaring ``("tracks_raw",)`` would have
    closed it by false invalidation instead, which is the wrong trade -- an honest
    miss beats a confident wrong value, but a *spurious* miss is neither.
    """

    @property
    def inputs(self) -> InputsLike: ...

    @property
    def params(self) -> Params: ...

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool: ...

    def fit(self, inputs: InputStream) -> None: ...

    def save_state(self, run_root: Path) -> None: ...

    def apply(self, df: pd.DataFrame) -> pd.DataFrame: ...


@runtime_checkable
class NarrowsScopeDependence(Protocol):
    """Declares the ``scope_dependent_for`` hook of a feature whose params decide
    whether it depends on its scope.

    The hook is a static method of the class, which declares
    ``scope_dependent = True``. It answers, from validated params alone, whether
    an instance with them depends on the entries it runs over. ``__init__`` sets
    ``self.scope_dependent`` to its answer, and a plan asks it for a step whose
    feature cannot be built yet (``declared_fit``). A plan hands it params built
    without the step references the step writes, and unchecked where they do not
    validate. It can only narrow the class value, and a raise leaves True.
    """

    @staticmethod
    def scope_dependent_for(params: Params) -> bool: ...


@runtime_checkable
class SetsTracklets(Protocol):
    """Declares the ``set_tracklets`` hook of a feature that reads whether ids follow animals.

    ``run_feature`` calls it once per run, after ``set_scope`` and before any
    ``apply``, with each entry's ``carries_tracklets`` answer from the tracks
    row that the run reads for it (``tracklets_by_entry``). Under ``overlap_frames``
    the map also covers the neighboring entries whose rows the run reads, inside its
    scope or not. ``False`` means the entry's ids restart each frame, and ``None``
    that the row does not say. A
    run over camera views answers from the row of every camera's variant
    (``tracklets_by_view_entry``), and any other run that reads no ``tracks`` input
    passes an empty map.
    A process worker calls it on the instance it builds, with the same map. The
    map stays fixed for the run, so thread workers share it.
    """

    def set_tracklets(self, by_entry: Mapping[Entry, bool | None]) -> None: ...


@runtime_checkable
class SetsTracksCameras(Protocol):
    """Declares the ``set_tracks_cameras`` hook of a feature that reads by camera.

    ``run_feature`` calls it once per run, before any ``apply``, with the camera
    of the tracks behind each entry (``DriftReads.input_cameras``): the camera that
    its tracks row records, and for a feature input that of the rows its upstream
    runs read. An entry with no one named camera has no item. Empty for a run that
    reads neither a media scale (:class:`ReadsMediaScale`) nor an entry's video
    (:class:`ReadsEntryVideo`). A process worker calls it on the instance it builds, with
    the same map.
    """

    def set_tracks_cameras(self, by_entry: Mapping[Entry, str]) -> None: ...


@runtime_checkable
class ReadsMediaScale(Protocol):
    """Declares the ``reads_media_scale`` hook of a feature that reads a media scale.

    A feature that reads the scale of each entry from the media index, as
    ``scale-to-cm`` does while ``cm_per_pixel`` is unset, answers whether this run
    reads it. ``run_feature`` records ``consumed_media_scale`` on each row of a run
    that does, and recomputes a cached entry whose recorded scale is not the scale the
    media records now. A run that reads none, because it states the scale or refuses
    the entry before it reads one, records a blank cell and is never compared. The
    scale enters no run id.
    """

    def reads_media_scale(self, scope: ResolvedScope) -> bool: ...


@runtime_checkable
class ReadsEntryVideo(SetsTracksCameras, Protocol):
    """A feature that reads the video behind the coordinates of its input.

    The crops, the overlay and ``feral`` over a sequence video. ``run_feature``
    hands one the camera of the tracks behind each entry, and the feature reads
    that camera's video (``entry_cameras.camera_of_coordinates``).
    ``set_mixed_cameras`` names the entries whose inputs come from several
    cameras (``InputCameras.mixed``), for the refusal. A process worker is handed
    the cameras and not those entries. Mosaic's own features with the hook take
    ``set_scope`` or are not parallelizable, so none of them runs in one. A
    ``def:`` feature without it can, and there refuses such an entry as having no
    known camera.
    """

    def set_mixed_cameras(self, by_entry: Mapping[Entry, tuple[str, ...]]) -> None: ...


@runtime_checkable
class ReadsTags(Protocol):
    """Declares the ``tag_read`` hook of a feature that reads the dataset's tag table.

    A feature that defines it reads the latest indexed revision of the ``tags`` series,
    or the one that ``run_feature`` is given. Its identifier covers the definitions of
    the tags that ``tag_read`` names, and each row it writes records its entry's values
    of them under the root ``tags``, which the feature declares in ``consumed_roots``.
    ``run_feature`` resolves the revision once, before it computes the identifier, and
    hands the feature that revision's file under the ``"_tags"`` key of the
    ``dependency_lookups`` that ``load_state`` receives, one path for every entry. A run
    whose revision cannot resolve, or whose ``tag_read`` the table refuses, fails before
    anything is written.
    """

    def tag_read(self) -> TagRead: ...


@dataclass(frozen=True, slots=True)
class TemplateRows:
    """A number of template rows, and the params field that sets it."""

    rows: int
    field: str


@runtime_checkable
class BoundsTemplateRows(Protocol):
    """Declares the ``most_template_rows`` hook of a feature that writes a templates
    file.

    The hook answers the most rows that the file of a fit can hold, read from the
    feature's params alone, or ``None`` where they set no limit. Validation checks
    the answer against each later step that fits on the file
    (:class:`NeedsTemplateRows`).
    """

    def most_template_rows(self) -> TemplateRows | None: ...


@runtime_checkable
class NeedsTemplateRows(Protocol):
    """Declares the ``fewest_template_rows`` hook of a feature that fits on templates.

    The hook answers the fewest rows that the fit needs, read from the feature's
    params alone, or ``None`` where this step needs none, as when it applies a
    fitted model.
    """

    def fewest_template_rows(self) -> TemplateRows | None: ...


@runtime_checkable
class DeclaresOutputTrackSpace(Protocol):
    """Declares the ``output_track_space`` hook of a feature that changes the unit of
    the positions it returns.

    A feature whose output is a track table keeps the space of its input unless it
    defines this hook. The hook answers the space of the output, or ``None`` for
    one in the space of the input, and may depend on the feature's params
    (``scale-to-cm`` converts in ``mode="convert"`` only). ``run_feature`` writes
    the answer to ``params.json`` as ``_output_track_space`` when it differs from
    the spaces of the tracks the run read, and a feature that reads the output is
    shown that space (:func:`~mosaic.core.pipeline.track_space.upstream_track_spaces`)
    without importing the producer. The answer enters no run id.
    """

    def output_track_space(self) -> TrackSpace | None: ...


@runtime_checkable
class BindsRunRoot(Protocol):
    """Declares the ``bind_run_root`` hook of a feature that fits into its run root.

    A feature that writes into its run root during ``fit``, or keeps a log
    there, takes the root from this hook. ``run_feature`` calls it once per fit,
    with the run root, between a ``load_state`` that returned ``False`` and
    ``fit``. A ``load_state`` that returns ``False`` hands ``fit`` no root, and
    this hook does.
    """

    def bind_run_root(self, run_root: Path) -> None: ...


@runtime_checkable
class ResumesFits(Protocol):
    """Declares the ``bind_fit_inputs`` hook of a feature that resumes a fit.

    A feature that keeps resumable work in its run root, such as a training
    checkpoint, resumes it only for the inputs it was done on. ``run_feature``
    calls this hook before each ``fit``, a first fit and a fit run again alike,
    with the digest of the inputs the fit reads
    (:func:`~mosaic.core.pipeline.fit_scope.fit_inputs_digest`). It is not
    called when the run cannot build that digest, and the feature then resumes
    nothing. A ``load_state`` forgets an earlier call.
    """

    def bind_fit_inputs(self, digest: str) -> None: ...


@runtime_checkable
class PinsFromDataset(Protocol):
    """Declares the ``pin_from_dataset`` hook of a feature whose identity names dataset state.

    A feature may hash a setting that only the dataset knows, such as the
    continuous groups its folds keep together. ``resolve_references`` calls this
    hook after it pinned the feature's references and before the run id is
    computed, so that execution and prediction hash the same value. The hook
    sets a params field in place, and the field survives a process worker's
    rebuild of the params.
    """

    def pin_from_dataset(self, ds: Dataset) -> None: ...


type SeriesWalk = Literal["width", "until_break"]
"""Which of the two fields of :class:`SeriesContext` a feature's context sets."""


@dataclass(frozen=True)
class SeriesContext:
    """How far a feature reads beside an entry along each individual's series.

    Exactly one of *width* and *until_break* is set.

    Attributes:
        width: Frames on each side of the entry that the feature reads, or
            ``None`` when it reads until a break.
        until_break: Whether the feature reads each series until it breaks, as a
            model that decodes whole runs does.
        rate: The frame rate that sized *width*, measured once on the entry's own
            table, or ``None`` when the feature measures none.
        breaks_on: The columns whose non-finite value ends a series' run when
            *until_break* is set. Empty for a *width*.
    """

    width: int | None = None
    until_break: bool = False
    rate: float | None = None
    breaks_on: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (self.width is None) == (not self.until_break):
            msg = (
                "a series context sets exactly one of width and until_break, got "
                f"width={self.width} and until_break={self.until_break}"
            )
            raise ValueError(msg)


@dataclass(frozen=True)
class SeriesWindow:
    """The rows of a recording that one entry's ``apply_window`` call is handed.

    Attributes:
        context: The :class:`SeriesContext` that the entry's ``series_context``
            call returned.
        entry_first: The entry's first frame.
        entry_last: The entry's last frame.
        window_first: The first frame of the frame range that the rows handed
            over lie on. At a side where the window stops at the part's start it
            is the part's first row frame, and elsewhere the entry's first frame
            less the context's width. No row need lie on it, as a frame without
            a row is missing.
        window_last: The last frame of that range: the part's last row frame
            where the window stops at the part's end, and elsewhere the entry's
            last frame plus the context's width.
        first_at_part_end: Whether the window stops at the start of its recording
            part, so that no rows lie before it.
        last_at_part_end: Whether the window stops at the end of its recording
            part, so that no rows lie after it.
    """

    context: SeriesContext
    entry_first: int
    entry_last: int
    window_first: int
    window_last: int
    first_at_part_end: bool
    last_at_part_end: bool


@runtime_checkable
class AppliesViews(Protocol):
    """Declares the hook of a feature that reads several cameras of an entry.

    Such a feature has one :class:`~.views.CameraViews` field in its params and
    takes no ``inputs``. Its class declares ``Inputs`` that accept an empty list,
    from which a worker process builds it. For each entry ``run_feature`` calls
    ``apply_views`` in place of ``apply``, with the table of each camera by the
    camera's name. An entry that lacks a camera's table is recorded as
    ``view_missing``. Over tracks variants, a camera whose table has no rows is
    given as a frame of zero rows with the columns of its variant, and every
    camera's table can be such a frame. When no table of that variant has rows,
    the entry is recorded as ``view_missing`` too. Over runs a camera's table
    with no rows is a lacking one, and an entry that no camera has rows for
    writes nothing and is no loss. Such a feature fits no model, so its
    ``load_state`` returns ``True``.
    """

    def apply_views(self, views: Mapping[str, pd.DataFrame]) -> pd.DataFrame: ...


@runtime_checkable
class ReadsSeriesContext(Protocol):
    """Declares the hooks of a feature that reads whole series across a recording.

    A feature whose ``series`` param is ``"recording"`` reads each individual's
    series across the entries of one recording part rather than within one
    entry. ``series_context`` receives the entry's own table and returns ``None``
    under ``"entry"``, and ``run_feature`` then calls ``apply`` as it does for any
    feature. Otherwise it returns the :class:`SeriesContext` that sizes the rows
    beside the entry, and ``run_feature`` calls ``apply_window`` with the entry's
    rows and those beside them. A feature run under ``"recording"`` refuses
    ``overlap_frames``.

    A feature can also declare ``series_walk``, a class variable of
    :data:`SeriesWalk` that names the kind of context ``series_context`` returns.
    A plan reads it to count the members that are read beside an entry, and
    counts none for a feature that declares nothing.
    """

    def series_context(self, core: pd.DataFrame) -> SeriesContext | None: ...

    def apply_window(self, df: pd.DataFrame, window: SeriesWindow) -> pd.DataFrame: ...


@runtime_checkable
class ClosesResources(Protocol):
    """Declares the ``close()`` hook of a feature that keeps a resource open.

    A long-lived subprocess or connection outlives ``save_state``. It must still
    stop after a raising ``fit``, after a cancel, and after a run that found
    every entry cached. ``run_feature`` calls ``close()`` once per attempt, in a
    ``finally`` around its work.

    ``close()`` must be idempotent, and a second call does nothing. The instance
    stays usable afterwards and reacquires its resource lazily when
    ``run_feature`` is called with it again, as in a notebook that runs one
    instance twice.

    A feature that declares ``close()`` runs in threads when process workers are
    asked for, because a process worker keeps its instance for the pool's life and
    nothing would close it.

    A cancel in thread-parallel mode waits for the threads that are running ``apply``,
    but a second interrupt that abandons that wait shuts the executor down without them.
    ``close()`` can then run while ``apply`` is still running on the same instance, and
    a parallelizable feature must allow that order. If such an ``apply`` reacquires the
    resource after ``close()`` returns, the resource stays open until the process exits
    or until the instance's next ``close()``. ``run_feature`` makes that call at the end
    of the instance's next run.
    """

    def close(self) -> None: ...
