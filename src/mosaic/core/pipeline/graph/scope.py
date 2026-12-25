"""The entry set a graph is planned against, before any of it has run.

The one thing a dependent walk could not previously supply. Prediction routed
through ``build_manifest(on_missing_run="empty")``, which reports an *empty*
scope when the upstream index does not exist -- so a cold ``scope_dependent``
step hashed ``[]`` where execution would hash the real entries, and predicted an
identifier it then did not produce. That value exists for display, and acting on
it is a documented pitfall.

**It turns out not to need a propagation mechanism.** The scope term is a sorted
list of ``(group, sequence)`` plus, for a feature that declares source roots, a
per-entry composition digest. Every ``scope_dependent`` feature today declares
none, so the term reduces to the entry names alone; and where roots *are*
declared, the compositions are read from the source roots, which exist before
the pipeline runs. Nothing in the term comes from an intermediate output. So the
entry set a step *will* see is knowable now, and supplying it makes the resolved
identity exact.

**Where the entries come from, in order.** A selector that names entries is the
submission saying what it wants, and it is taken as given. Every other one, the
unset one included, is enumerated against the universe below, because only the
index knows which entries the names cover. The universe is the dataset's tracks
universe, which is what every feature reads. A graph with a step that turns videos
into tracks adds the videos without tracks, since such a step tracks one entry at
a time and those videos are on disk before anything is planned. A graph that only
derives tracks from tracks, or computes over them, adds none. With no tracks at
all, a graph that produces tracks is planned over the media universe.

**A selector that names cameras narrows the per-camera steps.** A graph's entries
are ``(group, sequence)``, so such a selector resolves to its pairs, and the
cameras it names of each are kept beside them. A step that reads media is planned
for those cameras alone (``cameras.py``), an op that reads the camera of a scope is
handed them, and every other step covers the entry.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from mosaic.core.scope import Scope

from .._utils import ResolvedScope
from ..inventory.scan import (
    converted_entries,
    narrow_target,
    reportable_universe,
    tracked_entries,
)
from .model import OpStepSpec, Recipe
from .topo import topological_order

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable

    from mosaic.core.dataset import Dataset
    from mosaic.core.entry import Entry


__all__ = [
    "graph_writes_tracks",
    "intended_scope",
    "media_universe",
    "video_tracking_steps",
]


def media_universe(ds: Dataset) -> frozenset[tuple[str, str]]:
    """Every ``(group, sequence)`` this dataset has media for.

    The cameras of one recording collapse back to one entry here, because a
    tracks table is addressed by ``(group, sequence)`` and a graph is planned in
    those terms. The camera axis matters to what a *frame run* covers, and this
    is not that.

    **An entry is listed whether or not its media can be read yet.** A graph
    whose first step transcodes the originals a tracker step reads is planned
    before that derivative exists, so the entries are enumerated from the index
    without routing them to the files a read would open. The step that reads
    the media reports an entry it cannot route when it runs.

    **A dataset with no media index has no media, which is an answer.** The
    accessor raises for it, correctly, because a caller about to *read* media
    needs to be told to index first. This caller is deciding what a graph would
    cover, and a graph over a dataset with neither tracks nor media covers
    nothing -- so refusing here would take a whole plan down over the honest
    empty case, including the plan that would have said which steps could not
    run.
    """
    try:
        return ds.media_entries()
    except FileNotFoundError:
        return frozenset()


def graph_writes_tracks(recipe: Recipe, produces_tracks: Iterable[str]) -> bool:
    """Does *recipe* contain a step that writes a tracks variant?

    Asked with the set of kinds that bridge into ``tracks/`` rather than looking
    them up, so this stays free of the op registry -- a planner already has the
    declarations and hands the answer in.
    """
    writers = set(produces_tracks)
    return any(
        getattr(step, "kind", "") in writers for step in topological_order(recipe)
    )


def video_tracking_steps(
    recipe: Recipe, video_trackers: Iterable[str], idle: Collection[str]
) -> tuple[str, ...]:
    """The ids of the steps of *recipe* that run and write tracks from videos.

    A step of a kind in *video_trackers* does, unless it is in *idle* or its
    ``convert_to_tracks`` is off and it therefore writes no table.
    """
    kinds = set(video_trackers)
    return tuple(
        step.id
        for step in recipe.steps
        if isinstance(step, OpStepSpec)
        and step.kind in kinds
        and step.id not in idle
        and step.params.get("convert_to_tracks") is not False
    )


def _cameras_named(selector: Scope) -> dict[Entry, frozenset[str]]:
    """The cameras that *selector* names of each entry, empty where it names pairs."""
    named: dict[Entry, set[str]] = {}
    for entry in selector.entries or ():
        if len(entry) == 3:
            named.setdefault((entry[0], entry[1]), set()).add(entry[2])
    return {entry: frozenset(cameras) for entry, cameras in named.items()}


def _with_conversions(
    ds: Dataset,
    submitted: frozenset[Entry],
    formats: Collection[str],
    tracks_run_id: str | None,
) -> frozenset[Entry]:
    """*submitted* as the conversions of *formats* have left it.

    An entry that a raw row names, with no tracks table and no video, is one that a
    conversion has yet to give, and waits for it. A raw file that names no sequence
    lists its entries only once it is converted, so each converted from one is
    added, whenever the file was indexed.
    """
    sources = [ds.track_conversion_sources(name) for name in sorted(formats)]
    held = reportable_universe(ds, tracks_run_id)
    pending = {entry for each in sources for entry in each.entries} - held
    if pending:
        pending -= media_universe(ds)
    files = {file for each in sources for file in each.files}
    unnamed = held & converted_entries(ds, files)
    return (submitted - pending) | unnamed


def intended_scope(
    ds: Dataset,
    recipe: Recipe,
    scope: Scope | None = None,
    *,
    tracks_run_id: str | None = None,
    produces_tracks: Iterable[str] = (),
    video_trackers: Iterable[str] = (),
    idle: Collection[str] = (),
    submitted: Collection[Entry] | None = None,
    converted_formats: Collection[str] = (),
) -> ResolvedScope:
    """The entries this graph is planned over, beside the selector they came from.

    Args:
        ds: The dataset being planned against. Read only.
        recipe: The graph, consulted only for the tracks that it produces.
        scope: What the submission asked for. ``None`` and an unset selector
            both mean everything the dataset can process.
        tracks_run_id: Which tracks variant defines the universe. Pass the one
            the graph reads; measuring against the whole index would widen the
            scope past what any step will actually see.
        produces_tracks: The op kinds that bridge into ``tracks/``, so a graph
            that makes its own tracks can be recognised without this module
            importing the op registry.
        video_trackers: The op kinds that write tracks from videos.
        idle: The ids of the steps that do not run, being bound, pinned or
            left unread by a bind.
        submitted: The entries that a submitted request recorded
            (:attr:`~.model.Request.submitted_entries`). They are the universe, in
            place of the tracks index and the media index, so one whose video or
            tracks are gone stays in the scope and the step that cannot read it
            says so. *converted_formats* gives the exception.
        converted_formats: The source formats that the request's own conversion
            steps convert. An entry of *submitted* that one has yet to give, or
            whose converted table is gone, is left out until it has, unless it
            has a video (:func:`_with_conversions`).

    Returns:
        A :class:`~mosaic.core.pipeline._utils.ResolvedScope` whose ``entries``
        every ``scope_dependent`` step in this graph will hash, whose
        ``selector`` is what was asked and whose ``cameras_named`` are the
        cameras that a camera-addressed selector names of each entry. An empty
        resolution is a real answer -- a dataset with neither tracks nor media
        has nothing to plan over -- and the step that cares reports the
        shortfall.
    """
    selector = scope if scope is not None else Scope()
    named = selector.entry_pairs
    if named is not None:
        # An explicit narrowing is the submission speaking, and it is not
        # widened or narrowed by anything found on disk.
        entries = frozenset(named)
    else:
        # ``reportable_universe`` rather than ``entry_universe``: an entry
        # carrying two genuine tracks recipes makes the strict resolver raise,
        # correctly, because *executing* against it has no defensible default.
        # Planning is not executing, and refusing to say what a dataset holds
        # would take the whole plan down over an ambiguity that only matters
        # when a step comes to read.
        if submitted is not None:
            universe = frozenset(submitted)
            if converted_formats:
                universe = _with_conversions(
                    ds, universe, converted_formats, tracks_run_id
                )
        else:
            universe = reportable_universe(ds, tracks_run_id)
            if not universe:
                # No tracks yet. If this graph is what produces them, the entries
                # it will cover are the ones there is media for.
                if graph_writes_tracks(recipe, produces_tracks):
                    universe = media_universe(ds)
            elif video_tracking_steps(recipe, video_trackers, idle):
                # A video of an entry with tracks of another variant, or of
                # unknown camera, is not one without tracks.
                universe |= media_universe(ds) - tracked_entries(ds)
        entries = narrow_target(universe, selector)
    return ResolvedScope(
        entries=set(entries),
        selector=selector,
        cameras_named=_cameras_named(selector),
    )
