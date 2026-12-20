"""The pool that computes one run's entries, in turn or several at once.

A run hands the pool one call per entry and hears the outcome of each through two
callbacks. The pool owns what every such run shares: the executor (spawned processes
or threads), the limit on calls in flight, the host's memory floor, the memory
measurement a run records, and the two ways a host ends a run, a worker it kills and a
floor reached with nothing in flight to free memory.

One worker computes each call in the caller's thread, so a run reads the same whatever
its worker count. The caller decides what a call is, checks for a cancel before it
submits, and records what a result reports. The pool does none of that.
"""

from __future__ import annotations

import gc
import hashlib
import multiprocessing as mp
import os
import pickle
import shutil
import tempfile
import time
import traceback
from collections.abc import Callable
from concurrent.futures import (
    FIRST_COMPLETED,
    Future,
    ThreadPoolExecutor,
    wait,
)
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, NoReturn, overload

from mosaic.runlog import ResourceReport

from .atomic_temps import adopt_attempt, current_attempt, writing_attempt
from .memory_watch import MemoryWatch
from .markers import current_boot_id, current_pid_namespace, process_running
from .parallelism import (
    MemoryFloorReached,
    ParallelMode,
    ParallelSettings,
    WorkerProcessDied,
    memory_use_text,
)
from .process_pool import CallerGuardedPool, caller_guarded_process_pool
from .verified_view import ViewShipment, process_view

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

__all__ = [
    "EntryFailure",
    "EntryPool",
    "OrderedResults",
    "ResourceReporter",
    "dataset_ref",
    "worker_dataset",
]


CANCEL_ARRIVAL_SECONDS: Final = 2.0
"""How long a broken pool waits for a cancel request to arrive before it reports a death.

A cancel signals the whole process group, so the workers die at about the moment the
caller's handler sets its cancel token. The pool can see the break first. The handler
runs within milliseconds of the signal, and a break with no cancel after this long is a
worker the host killed.
"""

_CANCEL_POLL_SECONDS: Final = 0.05

_COPY_PREFIX: Final = "mosaic-view-"
"""The start of the name of a process pool's private directory of frame copies, which
continues with the host token and the pid of the process that made it."""

type ResourceReporter = Callable[[ResourceReport], None]
"""Where a pool records its workers and the memory measured so far.

:meth:`mosaic.core.pipeline.job.JobContext.resources` is one.
"""


def _call_in_attempt[*Args, T](
    attempt: str, fn: Callable[[*Args], T], *args: *Args
) -> T:
    """Call ``fn(*args)`` in a pool thread, whose writes name *attempt*."""
    with writing_attempt(attempt):
        return fn(*args)


def _host_token() -> str:
    """A short name for this host's boot and pid namespace, ``""`` when neither is known.

    It is the identity that the claim markers compare before they trust a pid
    (:func:`~mosaic.core.pipeline.markers.current_boot_id` and
    :func:`~mosaic.core.pipeline.markers.current_pid_namespace`), hashed to eight
    characters for a directory name.
    """
    boot, namespace = current_boot_id(), current_pid_namespace()
    if not boot and not namespace:
        return ""
    return hashlib.sha256(f"{boot}\n{namespace}".encode()).hexdigest()[:8]


def _remove_stale_copy_directories(token: str) -> None:
    """Remove the copy directories of pools of this host whose process has ended.

    A pool removes its directory when it ends, so one is left only by a process that was
    killed. A directory is named ``mosaic-view-<token>-<pid>-<random>``, and only one
    with *token*, this host's boot and pid namespace, is judged: a pid means nothing
    where the temporary directory is shared with another host or container, so any other
    token is left alone. Of those, a live pid keeps its directory, this process included.
    So does a name without a pid, a directory of another user, and a pid that a later
    process reuses, which is the safe direction. An empty *token* sweeps nothing.
    """
    if not token:
        return
    for directory in sorted(
        Path(tempfile.gettempdir()).glob(f"{_COPY_PREFIX}{token}-*")
    ):
        pid_text = directory.name.removeprefix(f"{_COPY_PREFIX}{token}-").partition(
            "-"
        )[0]
        if not pid_text.isdecimal() or int(pid_text) == os.getpid():
            continue
        try:
            owned = directory.is_dir() and directory.stat().st_uid == os.getuid()
        except OSError:
            continue
        if owned and not process_running(int(pid_text)):
            shutil.rmtree(directory, ignore_errors=True)


def _call_pinned[*Args, T](
    shipment: ViewShipment, fn: Callable[[*Args], T], *args: *Args
) -> T:
    """Call ``fn(*args)`` reading each index of *shipment* as its shipped frame."""
    with shipment.pinned():
        return fn(*args)


def _start_in_attempt(
    attempt: str,
    initializer: Callable[..., object] | None,
    initargs: tuple[object, ...],
) -> None:
    """The initializer of a process worker whose writes name *attempt*."""
    adopt_attempt(attempt)
    if initializer is not None:
        _ = initializer(*initargs)


class EntryPool[Tag, Result]:
    """Compute calls with a bounded number in flight, and hand back each outcome.

    A process pool of several workers has the watch walk the process tree after a
    submission whose calls not yet done outnumber the workers the watch has found
    since the pool was made, the only submission at which the executor can start a
    worker, apart from the race below, so the watch measures each worker from its
    start. A call done but not yet handed back has released its worker, which the
    next submission reuses. The executor marks a call done before it releases the
    worker, so a submission between the two starts a worker without a walk, and the
    watch finds that worker at its next interval walk.

    A pool built with ``hand_back_on_break`` hands back every call that finished
    before a break of its process pool, the results first and then the errors,
    before it raises for the break. An error callback that raises then propagates in
    place of the break, after every result was heard.

    The writes of a call name the attempt that was running when the pool was made
    (:func:`~mosaic.core.pipeline.atomic_temps.writing_attempt`), as the writes of
    one worker do. A worker thread or process does not inherit the caller's
    context, and without the attempt a killed worker's temporary files would name a
    process that another host cannot check.

    Each call reads the indexes the caller's verified view held when the call was
    submitted as the frames the view held, never a newer retained record or the
    file as it has become, so the call and the caller read one generation. A thread
    reads the frames of the shared process view, and a process worker, whose view is
    its own and empty, is handed them: each frame is written once to a private
    directory of the pool, which :meth:`finish` and :meth:`close` remove, and the
    call carries its paths. A pool whose caller's view holds no frame writes none.

    A process pool's watcher kills its live workers on every break, a break that no
    call of this pool sees included, such as the death of an idle worker. The sites
    that see the break without the executor's lock, :meth:`drain_one` and both
    settles, also kill them before they hand back, raise or return, and
    :meth:`submit` does when the executor raises the break.

    Args:
        workers: How many calls are computed at once. 1 computes each call inside
            :meth:`submit`, with no executor.
        mode: ``process`` spawns interpreters, and a call and its arguments must
            pickle. ``thread`` shares the caller's process.
        min_free_memory_fraction: The share of the host's memory that must stay
            available while several workers run. 0 turns the check off, and one
            worker never checks.
        on_result: Called as ``on_result(tag, result)`` for each call that
            returned, in the caller's thread.
        on_error: Called as ``on_error(tag, exc)`` for each call that raised. It
            may raise to end the run, and the calls not yet started are then
            cancelled.
        on_resources: Where the workers and the memory measured are recorded.
        watch: The memory watch to measure with, for a caller that began measuring
            before the pool exists. The pool makes its own when there is none.
        floor_at_submit: Whether :meth:`submit` holds a call back for the memory
            floor. A caller that holds its own entries back with
            :meth:`wait_for_memory` before it dispatches or loads them sets it
            false, so that the memory a loaded table takes does not end the run.
        on_dispatch: Called as ``on_dispatch(tag)`` when a call is about to start,
            after it has a worker and the floor allows it.
        on_computed: Called as ``on_computed(tag)`` when a call has finished
            computing. With several workers it is called from the executor's thread
            as the call ends and again where its outcome is handed back, and a
            caller keeps the earlier of the two.
        cancel_check: Called when :meth:`submit` has waited for a worker and the
            floor, and when a process pool breaks. It raises when a cancel was
            requested. :meth:`submit` then starts nothing, and a broken pool raises
            that exception instead of :class:`WorkerProcessDied`. After a break the
            check is polled for ``CANCEL_ARRIVAL_SECONDS`` because the cancel that
            killed the workers may not have reached the caller yet.
        hand_back_on_break: Whether a broken pool hands back the calls that
            finished before the break. A call that failed with the break itself is
            dropped, and a call not yet done stays in flight.
        initializer: Called as ``initializer(*initargs)`` in each process worker as
            it starts, after the caller guard. It must pickle. Thread workers and a
            single worker ignore it.
        initargs: The arguments of *initializer*.
    """

    def __init__(
        self,
        *,
        workers: int,
        mode: ParallelMode,
        on_result: Callable[[Tag, Result], None],
        on_error: Callable[[Tag, Exception], None],
        min_free_memory_fraction: float = 0.0,
        on_resources: ResourceReporter | None = None,
        watch: MemoryWatch | None = None,
        floor_at_submit: bool = True,
        on_dispatch: Callable[[Tag], None] | None = None,
        on_computed: Callable[[Tag], None] | None = None,
        cancel_check: Callable[[], None] | None = None,
        hand_back_on_break: bool = False,
        initializer: Callable[..., object] | None = None,
        initargs: tuple[object, ...] = (),
    ) -> None:
        self._hand_back_on_break: bool = hand_back_on_break
        self._broken: bool = False
        self._cancel_check: Callable[[], None] | None = cancel_check
        self.workers: int = max(1, workers)
        self.mode: ParallelMode = mode
        self._floor: float = min_free_memory_fraction
        self._on_result: Callable[[Tag, Result], None] = on_result
        self._on_error: Callable[[Tag, Exception], None] = on_error
        self._on_resources: ResourceReporter | None = on_resources
        self._floor_at_submit: bool = floor_at_submit
        self._on_dispatch: Callable[[Tag], None] | None = on_dispatch
        self._on_computed: Callable[[Tag], None] | None = on_computed
        self.watch: MemoryWatch = MemoryWatch() if watch is None else watch
        self._pending: dict[Future[Result], Tag] = {}
        self._attempt: str | None = current_attempt()
        self._executor: CallerGuardedPool | ThreadPoolExecutor | None = None
        self._copies: Path | None = None
        self._walks_at_start: int | None = None
        if self.workers > 1:
            if mode == "process":
                self._walks_at_start = self.watch.walks
                if self._attempt is not None:
                    initargs = (self._attempt, initializer, initargs)
                    initializer = _start_in_attempt
                self._executor = caller_guarded_process_pool(
                    self.workers,
                    mp.get_context("spawn"),
                    initializer=initializer,
                    initargs=initargs,
                )
            else:
                self._executor = ThreadPoolExecutor(max_workers=self.workers)

    @classmethod
    def for_settings(
        cls,
        settings: ParallelSettings,
        *,
        on_result: Callable[[Tag, Result], None],
        on_error: Callable[[Tag, Exception], None],
        on_resources: ResourceReporter | None = None,
        cancel_check: Callable[[], None] | None = None,
    ) -> EntryPool[Tag, Result]:
        """Build the pool that *settings* describe."""
        return cls(
            workers=settings.workers,
            mode=settings.mode,
            min_free_memory_fraction=settings.min_free_memory_fraction,
            on_result=on_result,
            on_error=on_error,
            on_resources=on_resources,
            cancel_check=cancel_check,
        )

    def submit[*Args](
        self, tag: Tag, fn: Callable[[*Args], Result], *args: *Args
    ) -> None:
        """Compute ``fn(*args)`` and report its outcome under *tag*.

        With several workers the call waits for a free worker and, unless the pool
        was built with ``floor_at_submit=False``, for the memory floor. A cancel
        that arrived during the wait raises what the pool's cancel check raises,
        and the call is not started. The outcome of this or an earlier call arrives
        here or in a later call of this pool. With one worker the outcome has
        arrived on return.

        Raises:
            WorkerProcessDied: A process worker ended without returning and no cancel
                was requested.
            MemoryFloorReached: Memory is under the floor with no call in flight.
        """
        executor = self._executor
        if executor is None:
            if self._on_dispatch is not None:
                self._on_dispatch(tag)
            try:
                result = _call_pinned(self._shipment(), fn, *args)
            except Exception as exc:
                self._on_error(tag, exc)
                return
            if self._on_computed is not None:
                self._on_computed(tag)
            self._on_result(tag, result)
            self.report()
            return
        self.wait_for_worker()
        if self._floor_at_submit:
            self.wait_for_memory()
        if self._cancel_check is not None:
            self._cancel_check()
        if self._on_dispatch is not None:
            self._on_dispatch(tag)
        not_done = sum(1 for pending in self._pending if not pending.done())
        shipment = self._shipment()
        try:
            if self._attempt is not None and self.mode == "thread":
                future = executor.submit(
                    _call_in_attempt, self._attempt, _call_pinned, shipment, fn, *args
                )
            else:
                future = executor.submit(_call_pinned, shipment, fn, *args)
            self._pending[future] = tag
            if self._on_computed is not None:
                future.add_done_callback(self._stamp(tag))
        except BrokenProcessPool as exc:
            self._broken = True
            self.kill_workers()
            if self._hand_back_on_break:
                self._hand_back_finished()
            self.report(final=True)
            self._raise_broken(exc)
        if self._walks_at_start is not None:
            self.watch.sight_workers(since=self._walks_at_start, running=not_done + 1)
        self.report()

    def _shipment(self) -> ViewShipment:
        """The frames of the caller's verified view, as a call submitted now reads them."""
        if self._executor is None or self.mode != "process":
            return process_view().ship()
        return process_view().ship(self._copy_directory)

    def _copy_directory(self) -> Path:
        """The pool's private directory for frame copies, made on first use.

        The directory is owner-only and named for this host and process, so a later pool
        of the same host can tell that its owner has ended.
        """
        if self._copies is None:
            token = _host_token()
            _remove_stale_copy_directories(token)
            self._copies = Path(
                tempfile.mkdtemp(
                    prefix=f"{_COPY_PREFIX}{token or 'unknown'}-{os.getpid()}-"
                )
            )
        return self._copies

    def _remove_copies(self) -> None:
        """Remove the private copies of frames that the workers read."""
        if self._copies is not None:
            shutil.rmtree(self._copies, ignore_errors=True)

    def wait_for_worker(self) -> None:
        """Return once a worker is free, handing back the outcomes that arrive meanwhile.

        A pool of one worker computes each call inside :meth:`submit`, so it is
        always free.

        Raises:
            WorkerProcessDied: A process worker ended without returning and no cancel
                was requested.
        """
        if self._executor is None:
            return
        while len(self._pending) >= self.workers:
            self.drain_one()

    @property
    def in_flight(self) -> int:
        """How many calls were handed to a worker and have not been handed back."""
        return len(self._pending)

    def finish(self) -> None:
        """Wait for every call in flight, then shut the executor down."""
        while self._pending:
            self.drain_one()
        if self._executor is not None:
            self._executor.shutdown(wait=True)
        self._remove_copies()

    @overload
    def settle(self, *, results_only: Literal[False] = False) -> None: ...

    @overload
    def settle(self, *, results_only: Literal[True]) -> list[Exception]: ...

    def settle(self, *, results_only: bool = False) -> list[Exception] | None:
        """Wait for the calls in flight and hand back each outcome, whatever it was.

        For a caller that is ending on an exception and keeps what the calls in
        flight finish: a table a worker wrote is indexed, and is not left for a
        rerun to skip as already current. An exception that a callback raises while
        the calls settle is dropped, because the caller is already raising.

        Args:
            results_only: Hand back only the calls that returned, each as it
                arrives, and skip every call that raised, a worker's
                ``KeyboardInterrupt`` included, without calling ``on_error``. A
                broken pool ends the settle once the calls that returned before the
                break are handed back, and a pool already broken is settled
                without a wait. A ``BaseException`` raised in the caller's thread,
                by a signal during the wait or inside a callback, abandons the
                settle and propagates, and the calls not yet handed back stay in
                flight.

        Returns:
            With ``results_only``, the exceptions that ``on_result`` raised and the
            settle dropped, in the order they were raised. Otherwise ``None``.
        """
        if results_only:
            return self._settle_results()
        while self._pending:
            done, _ = wait(self._pending)
            for future in done:
                tag = self._pending.pop(future)
                if future.cancelled():
                    continue
                try:
                    try:
                        result = future.result()
                    except Exception as exc:
                        if isinstance(exc, BrokenProcessPool):
                            self.kill_workers()
                        self._on_error(tag, exc)
                    else:
                        self._on_result(tag, result)
                except Exception:
                    continue
        return None

    def _settle_results(self) -> list[Exception]:
        """Hand back the results of the calls in flight, and return what was dropped.

        A pass that first finds the break may have passed a call before the
        executor set its result, so one more pass runs without a wait. The executor
        sets every result before it fails a call with the break, so that pass sees
        each of them.
        """
        dropped: list[Exception] = []
        while True:
            broken_before_pass = self._broken
            for future in [pending for pending in self._pending if pending.done()]:
                tag = self._pending.pop(future)
                if future.cancelled():
                    continue
                error = future.exception()
                if isinstance(error, BrokenProcessPool):
                    self._broken = True
                    self.kill_workers()
                if error is not None:
                    continue
                if self._on_computed is not None:
                    self._on_computed(tag)
                try:
                    self._on_result(tag, future.result())
                except Exception as exc:
                    dropped.append(exc)
            if broken_before_pass or not self._pending:
                return dropped
            if not self._broken:
                _ = wait(self._pending, return_when=FIRST_COMPLETED)

    def _hand_back_finished(self) -> None:
        """Hand back the calls of a broken pool that finished, the results first.

        Results go first so that an error callback that raises costs no finished
        call its result. A call that failed with the break, or with a
        ``BaseException`` such as a worker's ``KeyboardInterrupt``, is dropped. A
        call not yet done stays in flight, and so do the calls not yet handed back
        when a callback raises.
        """
        failed: list[Future[Result]] = []
        for future in [pending for pending in self._pending if pending.done()]:
            if future.cancelled():
                del self._pending[future]
            elif future.exception() is not None:
                failed.append(future)
            else:
                tag = self._pending.pop(future)
                if self._on_computed is not None:
                    self._on_computed(tag)
                self._on_result(tag, future.result())
        for future in failed:
            tag = self._pending.pop(future)
            error = future.exception()
            if isinstance(error, BrokenProcessPool) or not isinstance(error, Exception):
                continue
            try:
                _ = future.result()
            except Exception as exc:
                self._on_error(tag, exc)

    def kill_workers(self) -> None:
        """Kill the process workers that are still alive, without the executor's lock.

        A worker that ignores SIGTERM survives the executor's end of a broken pool,
        and its join would block every later call of the executor. Thread workers
        cannot be killed, and a single worker runs in the caller, so either does
        nothing.
        """
        if isinstance(self._executor, CallerGuardedPool):
            self._executor.kill_workers()

    def close(self) -> None:
        """Shut the executor down without waiting, and record the final measurement.

        Call it on every exit. A pool left running holds its workers' memory, and a
        broken one is of no further use. Closing a pool that finished does nothing
        more than record the measurement.
        """
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
        self._remove_copies()
        self.report(final=True)

    def report(self, *, final: bool = False) -> None:
        """Record the workers and the memory measured so far.

        Throttled to the sampler's interval unless *final*. The final report is
        written on every exit, a failure included, because the reader of a failed
        run needs the memory it reached.
        """
        measured = (
            self.watch.sample() is not None if final else self.watch.sample_if_due()
        )
        if not measured or self._on_resources is None:
            return
        limit = self.watch.limit
        self._on_resources(
            ResourceReport(
                workers=self.workers,
                parallel_mode=self.mode if self.workers > 1 else "",
                peak_rss_bytes=self.watch.peak_rss_bytes,
                min_available_bytes=self.watch.min_available_bytes,
                total_memory_bytes=self.watch.total_bytes,
                memory_limit_bytes=0 if limit is None else limit.limit_bytes,
                memory_limit_source="" if limit is None else limit.source,
                limit_peak_bytes=self.watch.limit_peak_bytes,
                nonreclaimable_bytes=self.watch.nonreclaimable_bytes,
                peak_nonreclaimable_bytes=self.watch.peak_nonreclaimable_bytes,
            )
        )

    def _raise_broken(self, broken: BrokenProcessPool) -> NoReturn:
        """End the run for a pool that broke, as the cancel or as a worker's death.

        A cancel of the run's process group kills the workers, so a break while a
        cancel is requested is that cancel and not a memory death. The pool waits up
        to ``CANCEL_ARRIVAL_SECONDS`` for the request to arrive, and raises what the
        cancel check raises. The caller has killed the live workers first, and the
        pool's watcher kills them on every break.
        """
        check = self._cancel_check
        if check is not None:
            deadline = time.monotonic() + CANCEL_ARRIVAL_SECONDS
            while True:
                try:
                    check()
                except BaseException as cancel:
                    raise cancel from broken
                if time.monotonic() >= deadline:
                    break
                time.sleep(_CANCEL_POLL_SECONDS)
        raise WorkerProcessDied(self._memory_use()) from broken

    def _memory_use(self) -> str:
        limit = self.watch.limit
        return memory_use_text(
            workers=self.workers,
            mode=self.mode,
            peak_rss_bytes=self.watch.peak_rss_bytes,
            limit_bytes=0 if limit is None else limit.limit_bytes,
        )

    def _stamp(self, tag: Tag) -> Callable[[object], None]:
        def stamp(_future: object) -> None:
            if self._on_computed is not None:
                self._on_computed(tag)

        return stamp

    def drain_one(self) -> None:
        """Wait for one call to finish and hand back every call that has."""
        done, _ = wait(self._pending, return_when=FIRST_COMPLETED)
        for future in done:
            tag = self._pending.pop(future)
            if self._on_computed is not None:
                self._on_computed(tag)
            try:
                result = future.result()
            except BrokenProcessPool as exc:
                # Every other pending future of a broken pool fails the same way, so
                # this is the run's failure and not one entry's.
                self._broken = True
                self.kill_workers()
                if self._hand_back_on_break:
                    self._hand_back_finished()
                self.report(final=True)
                self._raise_broken(exc)
            except Exception as exc:
                try:
                    self._on_error(tag, exc)
                except BaseException:
                    # A future already running cannot be cancelled. The rest never
                    # start.
                    for waiting in self._pending:
                        _ = waiting.cancel()
                    raise
                continue
            self._on_result(tag, result)
        self.report()

    def wait_for_memory(self) -> None:
        """Hold dispatch while the available memory is under the floor.

        The memory is the limit that applies, a container's or else the host's. Waits
        for in-flight calls, whose tables free memory as they finish. With none in
        flight it collects garbage once, and raises when the memory is still under
        the floor. A pool of one worker never checks.
        """
        if self._executor is None or self._floor <= 0.0:
            return
        collected = False
        while True:
            free = self.watch.free_fraction()
            if free is None or free >= self._floor:
                return
            if not self._pending:
                if not collected:
                    _ = gc.collect()
                    collected = True
                    continue
                self.report(final=True)
                limit = self.watch.limit
                raise MemoryFloorReached(
                    self._memory_use(),
                    free_fraction=free,
                    floor=self._floor,
                    limit_bytes=0 if limit is None else limit.limit_bytes,
                    source="host" if limit is None else limit.source,
                )
            self.drain_one()


class OrderedResults[Item]:
    """Hand items to a callback in index order, whatever order they arrive in.

    Calls that finish in the order of their workers would write an index in an
    order that depends on the worker count. Items numbered from 0 as they were
    submitted are emitted as soon as every item before them has been, which is the
    order one worker emits them in, and each item is durable once its turn comes.

    Args:
        emit: Called with each item, in index order. An exception it raises
            propagates from :meth:`put`, and the item is not emitted again.
    """

    def __init__(self, emit: Callable[[Item], None]) -> None:
        self._emit: Callable[[Item], None] = emit
        self._next: int = 0
        self._held: dict[int, Item] = {}

    def put(self, index: int, item: Item) -> None:
        """Take the item at *index*, and emit it and the held items that follow it."""
        self._held[index] = item
        while self._next in self._held:
            ready = self._held.pop(self._next)
            self._next += 1
            self._emit(ready)

    def held(self) -> list[Item]:
        """Return the items still waiting for an earlier one, in index order."""
        return [self._held[index] for index in sorted(self._held)]


@dataclass(frozen=True)
class EntryFailure:
    """One entry's failure, carried from a worker to the caller as a value.

    A worker that handles a failure itself returns what it had done before the
    failure beside it, which an exception cannot carry. The error and its traceback
    text survive the trip from a worker process, where the traceback object does
    not.

    Attributes:
        key: What the failure is recorded under, such as a path or an entry key.
        error: The exception, or in a portable failure a :class:`RuntimeError`
            naming its type and message when the exception cannot be pickled.
        trace: The traceback text as the worker formatted it.
    """

    key: str
    error: Exception
    trace: str

    @classmethod
    def capture(
        cls, key: str, error: Exception, *, portable: bool = True
    ) -> EntryFailure:
        """Capture *error*. Call it from inside the ``except`` block that caught it.

        Args:
            key: What the failure is recorded under.
            error: The exception caught.
            portable: Whether to replace an error that cannot be pickled, as
                :meth:`portable` does. ``False`` keeps the error as raised, for a
                failure that stays in the process that raised it.
        """
        failure = cls(key=key, error=error, trace=traceback.format_exc())
        return failure.portable() if portable else failure

    def portable(self) -> EntryFailure:
        """Return this failure in a form that crosses a process boundary.

        An error that cannot be pickled, or that cannot be rebuilt from its
        pickle, is replaced by a :class:`RuntimeError` naming its type and
        message. Any other failure is returned as it is.
        """
        try:
            _ = pickle.loads(pickle.dumps(self.error))
        except Exception:
            error = RuntimeError(f"{type(self.error).__name__}: {self.error}")
            return replace(self, error=error)
        return self

    def reraise(self) -> NoReturn:
        """Raise the error.

        An error that crossed a process boundary has no traceback of its own, and
        the worker's text is attached to it as a note first.
        """
        if self.error.__traceback__ is None:
            self.error.add_note(f"Raised in a worker:\n{self.trace}")
        raise self.error

    def record(self, entry_failed: Callable[[str, BaseException], None]) -> None:
        """Call ``entry_failed(key, error)`` with the error raised and handled.

        Recorders such as :meth:`mosaic.core.pipeline.job.JobContext.entry_failed`
        read the traceback of the exception being handled, so the error is raised
        again for them, as :meth:`reraise` raises it.
        """
        try:
            self.reraise()
        except Exception as exc:
            entry_failed(self.key, exc)


_OPENED: dict[tuple[str, bool], Dataset] = {}
"""The datasets a worker process opened, by manifest path and whether it ensured roots."""


def dataset_ref(ds: Dataset, mode: ParallelMode) -> Dataset | str:
    """Return what a call hands a worker so that it can use *ds*.

    A thread shares the dataset. A process receives the manifest path and opens
    its own, because a dataset is not meant to be pickled.
    """
    return str(ds.manifest_path) if mode == "process" else ds


def worker_dataset(ref: Dataset | str, *, ensure_roots: bool = True) -> Dataset:
    """Return the dataset that :func:`dataset_ref` named, opened once per process.

    Args:
        ref: What :func:`dataset_ref` handed the worker.
        ensure_roots: Whether opening a manifest path creates the declared roots
            that are missing. ``False`` opens without writing, for a worker that
            only reads. A process keeps one dataset for each setting. A dataset
            object is returned as it is.

    Returns:
        The dataset.
    """
    if not isinstance(ref, str):
        return ref
    key = (ref, ensure_roots)
    opened = _OPENED.get(key)
    if opened is None:
        from mosaic.core.dataset import open_dataset

        opened = open_dataset(ref, ensure_roots=ensure_roots)
        _OPENED[key] = opened
    return opened
