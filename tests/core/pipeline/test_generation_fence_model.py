"""A model of several writers committing to one index through lagging hosts.

Each seed builds a shared directory seen by several simulated hosts, every host with
stale per-host versions, lagging listings, cached negative lookups, a link that
succeeds and reports ``EEXIST``, absent, empty and cut-short reads after one, and
stalls between operations. Attempts write rows files through one host. Committers on
other hosts commit ranges of those files to two indexes concurrently, some ranges
twice on two hosts, and a committer of a range that names both indexes stalls between
them while another commits both.

Some committers die or pause after their link, at the rename of a sidecar or of the
index, a saboteur renames an older generation over the index, and the attempts also
write ranges that change one ``params.json`` and no row. A last commit that changes
nothing stands for the next writer, which repairs what is left.

The properties hold under any thread interleaving, and a seed does not fix one. A
failure names its seed and the stalls the share drew, and does not claim that the
seed replays it. At the end:

- every acknowledged range's rows are in each index it names, and the rows in the
  index are exactly those of the ranges the records name,
- no range is applied twice to an index,
- each ``params.json`` holds the union of the documents of the ranges that name it,
  except one whose run folder some host could not see when it looked, because a
  host that does not see a folder skips its sidecar,
- no committer read a sidecar more than twice per look at the records,
- the records of an index are numbered without a gap from 0 and each one's base is
  the digest of the one before it,
- the file's digest is the last record's,
- every base a ``build`` was handed was the content of some generation, so a stale
  read waited or raised and never reached ``build``.

What the model assumes of its caller, as production does:

- An attempt makes the run folder of each ``params.json`` it names, through its own
  host, before it writes the rows file with the record, and nothing removes it. A
  lagging host stats the new folder as absent until its lag has passed, and a
  repair on that host skips the sidecars of a folder it does not see. A commit
  writes a sidecar into the real folder, which exists.
- A committer decides that a range is applied from the records of the index on disk,
  which it reads without lag, and not from the rows or the sidecars. It skips a
  range that a record of that index already names. The fence alone guarantees that
  a build never receives a stale base, so a second committer of a range whose
  record was linked rebuilds on the new base and finds the record.
- A range that only merges a ``params.json`` waits while the index has no rows,
  and is not applied then.
"""

from __future__ import annotations

import json
import random
import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.pipeline.generations import (
    AppliedRange,
    GenerationBuild,
    GenerationWriter,
    commit_generation,
    content_digest,
    generation_directory,
)
from mosaic.core.pipeline.index_csv import RunIndexRowBase
from mosaic.core.pipeline.row_families import (
    apply_append,
    family_of,
    register_row_family,
)
from mosaic.core.pipeline.rows_file import (
    Append,
    FeatureParams,
    IndexMutation,
    RowsWriter,
    index_frame_from_bytes,
    parse_rows_file,
    row_cells,
    rows_file_path,
)
from mosaic.core.pipeline.visibility import Observation, wait_until
from tests.helpers import (
    ASKED_RULES,
    HostFaults,
    HostView,
    Killed,
    RecordingView,
    SimulatedShare,
    SteppedClock,
    wall_clock_of,
)

INDEXES = ("features/a/index.csv", "features/b/index.csv")
SLOW_SEEDS = 5000
SLOW_CHUNKS = 10
STUCK_SECONDS = 300.0
DEFAULT_SEEDS = 50
SIDECAR_RULE = ASKED_RULES[FeatureParams]


@dataclass(frozen=True, slots=True)
class FenceRow(RunIndexRowBase):
    key: str = ""


_ = register_row_family(FenceRow, dedup_keys=["key"], per_entry=False, per_camera=False)


@dataclass(frozen=True, slots=True)
class Range:
    """A range of one rows file and the keys it adds to each index it names."""

    file: Path
    first: int
    last: int
    keys: dict[str, frozenset[str]]
    params: dict[str, tuple[FeatureParams, ...]] = field(default_factory=dict)

    def applied(self, root: Path) -> AppliedRange:
        return AppliedRange(
            self.file.relative_to(root).as_posix(), self.first, self.last
        )


@dataclass(slots=True)
class Outcome:
    errors: list[BaseException]
    bases: list[tuple[str, frozenset[str]]]
    lock: threading.Lock
    acknowledged: list[Range] = field(default_factory=list)
    killed: list[str] = field(default_factory=list)
    sidecar_reads: list[tuple[str, int, int]] = field(default_factory=list)
    missed: set[Path] = field(default_factory=set)


@dataclass(frozen=True, slots=True)
class Disruption:
    """A committer that dies or pauses at the first rename of a sidecar or an index."""

    target: str
    kills: bool
    pause: float


def _write_attempt(
    root: Path, stage: Path, host: HostView, attempt: int, rng: random.Random
) -> list[Range]:
    """Write one attempt's rows file through *host* and return its ranges."""
    execution_id, process = f"E{attempt:04d}", f"P{attempt:04d}"
    shared = rows_file_path(root, "batch", execution_id, process)
    staged = rows_file_path(stage, "batch", execution_id, process)
    writer = RowsWriter(
        staged,
        batch="batch",
        execution_id=execution_id,
        process=process,
        host=host.name,
        boot_id="linux:model",
        pid=attempt,
        mosaic_version="0",
        acknowledge=lambda count: None,
    )
    sidecar_only = rng.random() < 0.3
    count = rng.randint(1, 3) if sidecar_only else rng.randint(2, 6)
    named: list[str] = []
    documents: list[FeatureParams | None] = []
    for number in range(1, count + 1):
        index = rng.choice(INDEXES) if not sidecar_only else INDEXES[attempt % 2]
        named.append(index)
        if sidecar_only:
            document = {"asked": [f"q-{attempt}-{number}"], "last": "-"}
            record = FeatureParams(index, f"run-{attempt}", document)
            host.make_directory((root / SIDECAR_RULE.path_of(record)).parent)
            documents.append(record)
            _ = writer.append([record])
            continue
        documents.append(None)
        key = f"k-{attempt}-{number}"
        cells = row_cells(
            [FenceRow(abs_path=Path("rows.parquet"), run_id="r", key=key)]
        )
        _ = writer.append([Append(index=index, family="FenceRow", cells=tuple(cells))])
    writer.end()
    shared.parent.mkdir(parents=True, exist_ok=True)
    for line in staged.read_bytes().splitlines(keepends=True):
        host.append_bytes(shared, line)
    cuts = [0, count]
    if count > 3 and rng.random() < 0.6:
        cuts.insert(1, rng.randint(1, count - 1))
    ranges: list[Range] = []
    for first, last in zip(cuts, cuts[1:], strict=False):
        keys: dict[str, set[str]] = {}
        params: dict[str, list[FeatureParams]] = {}
        for number in range(first + 1, last + 1):
            document = documents[number - 1]
            if document is None:
                keys.setdefault(named[number - 1], set()).add(f"k-{attempt}-{number}")
            else:
                params.setdefault(named[number - 1], []).append(document)
        ranges.append(
            Range(
                shared,
                first + 1,
                last,
                {index: frozenset(found) for index, found in keys.items()},
                {index: tuple(found) for index, found in params.items()},
            )
        )
    return ranges


def _mutations_of(
    view: HostView, clock: SteppedClock, sleep: Callable[[float], None], span: Range
) -> dict[str, list[IndexMutation]]:
    """The records of *span*, read through *view* once the whole range is visible."""

    def look() -> Observation[dict[str, list[IndexMutation]]]:
        try:
            data = view.read_bytes(span.file)
        except FileNotFoundError:
            return Observation({}, False)
        read = parse_rows_file(data)
        found: dict[str, list[IndexMutation]] = {}
        seen = 0
        for record in read.records_before_gap:
            mutation = record.mutation
            if span.first <= record.seq <= span.last and isinstance(
                mutation, Append | FeatureParams
            ):
                found.setdefault(mutation.index, []).append(mutation)
                seen += 1
        wanted = span.last - span.first + 1
        return Observation(found, seen == wanted)

    observed = wait_until(
        look,
        what=f"the rows of {span.file.name}",
        progress=None,
        directories=(span.file.parent,),
        view=view,
        clock=clock,
        sleep=sleep,
    )
    assert observed.done, f"a range of {span.file} never became visible"
    return observed.value


def _named_by_a_record(root: Path, index: str, span: Range) -> bool:
    """Whether a record of *index* on disk already names *span*."""
    wanted = (span.file.relative_to(root).as_posix(), span.first, span.last)
    directory = generation_directory(root, root / index)
    for path in sorted(directory.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if any((e["file"], e["from"], e["to"]) == wanted for e in record["applied"]):
            return True
    return False


def _disrupted(root: Path, plan: Disruption) -> Callable[[str, Path], None]:
    """A hook that kills or pauses the committer at its first rename of the target."""
    state = {"done": False}
    indexes = {root / index for index in INDEXES}

    def hook(operation: str, path: Path) -> None:
        if operation != "rename" or state["done"]:
            return
        hit = path in indexes if plan.target == "index" else path.name == "params.json"
        if not hit:
            return
        state["done"] = True
        if plan.kills:
            raise Killed
        time.sleep(plan.pause)

    return hook


def _commit_range(
    root: Path,
    host: HostView,
    span: Range,
    outcome: Outcome,
    rng: random.Random,
    name: str,
    plan: Disruption | None,
) -> None:
    clock = SteppedClock()

    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        time.sleep(0.0002)

    view = RecordingView(host)
    if plan is not None:
        view.hook = _disrupted(root, plan)
    mutations = _mutations_of(host, clock, sleep, span)
    try:
        _commit_mutations(root, view, span, outcome, rng, name, clock, sleep, mutations)
    finally:
        with outcome.lock:
            outcome.missed.update(view.misses)
    listings = view.count(
        "list_directory", under=root / ".mosaic" / "index-generations"
    )
    sidecar_reads = sum(
        1
        for operation, path in view.calls
        if operation == "read_bytes" and path.name == "params.json"
    )
    with outcome.lock:
        outcome.sidecar_reads.append((name, sidecar_reads, listings))


def _commit_mutations(
    root: Path,
    view: RecordingView,
    span: Range,
    outcome: Outcome,
    rng: random.Random,
    name: str,
    clock: SteppedClock,
    sleep: Callable[[float], None],
    mutations: dict[str, list[IndexMutation]],
) -> None:
    """Commit *span* to each index it names, then acknowledge it."""
    family = family_of(FenceRow)
    writer = GenerationWriter(execution_id=name, process=name)
    for position, index in enumerate(sorted(mutations)):
        if position:
            time.sleep(rng.random() * 0.004)
        appends = [m for m in mutations[index] if isinstance(m, Append)]
        params = [m for m in mutations[index] if isinstance(m, FeatureParams)]
        cells = [cell for append in appends for cell in append.cells]
        keys = frozenset(cell["key"] for cell in cells)

        def build(base: pd.DataFrame) -> GenerationBuild[str]:
            present = (
                frozenset(base["key"]) if "key" in base.columns else frozenset[str]()
            )
            with outcome.lock:
                outcome.bases.append((index, present))
            assert not (present & keys) or keys <= present, "a range applied in part"
            if _named_by_a_record(root, index, span):
                return GenerationBuild(None, "present")
            if params:
                if base.columns.empty:
                    return GenerationBuild(None, "no rows yet")
                path = SIDECAR_RULE.path_of(params[0])
                target = root / path
                current = target.read_bytes() if target.exists() else None
                return GenerationBuild(
                    base,
                    "applied",
                    applied=(span.applied(root),),
                    sidecars={path: SIDECAR_RULE.merge(current, params)},
                )
            frame = apply_append(family, base, cells)
            return GenerationBuild(frame, "applied", applied=(span.applied(root),))

        _ = commit_generation(
            view,
            root,
            root / index,
            build,
            writer,
            clock=clock,
            sleep=sleep,
            rules=ASKED_RULES,
            wall_clock=wall_clock_of(clock),
        )
    with outcome.lock:
        outcome.acknowledged.append(span)


def _saboteur(
    root: Path, host: HostView, rng: random.Random, stop: threading.Event
) -> None:
    """Rename an older generation over an index at random moments, as a late writer does."""
    index = root / rng.choice(INDEXES)
    snapshots: list[bytes] = []
    remaining = 2
    while not stop.is_set() and remaining:
        try:
            data = index.read_bytes()
        except FileNotFoundError:
            data = b""
        if data and (not snapshots or snapshots[-1] != data):
            snapshots.append(data)
        if len(snapshots) >= 3 and rng.random() < 0.02:
            remaining -= 1
            temporary = index.with_name(".sabotage.tmp")
            host.write_bytes(temporary, rng.choice(snapshots[:-1]))
            host.rename(temporary, index)
        time.sleep(0.0005)


def _verify(root: Path, spans: list[Range], outcome: Outcome) -> None:
    assert outcome.errors == [], f"{len(outcome.errors)} committers raised"
    by_range = {
        (span.file.relative_to(root).as_posix(), span.first, span.last): span
        for span in spans
    }
    for name, reads, listings in outcome.sidecar_reads:
        assert reads <= 2 * max(listings, 1), (
            f"{name}: {reads} sidecar reads, {listings} looks"
        )
    for index in INDEXES:
        directory = generation_directory(root, root / index)
        numbers = sorted(int(path.stem) for path in directory.glob("*.json"))
        if not numbers:
            assert not any(index in span.keys for span in outcome.acknowledged), (
                f"{index}: no records"
            )
            continue
        assert numbers == list(range(len(numbers))), f"{index}: records {numbers}"
        records = [
            json.loads((directory / f"{number}.json").read_text(encoding="utf-8"))
            for number in numbers
        ]
        assert records[0]["base"] == records[0]["digest"]
        for earlier, later in zip(records, records[1:], strict=False):
            assert later["base"] == earlier["digest"], f"{index}: a broken chain"
        data = (root / index).read_bytes()
        assert content_digest(data) == records[-1]["digest"], f"{index}: not repaired"
        applied = [
            (entry["file"], entry["from"], entry["to"])
            for record in records
            for entry in record["applied"]
        ]
        assert len(applied) == len(set(applied)), f"{index}: a range applied twice"
        frame = index_frame_from_bytes(data)
        found = frame["key"].tolist() if "key" in frame.columns else []
        recorded = {
            key
            for entry in applied
            for key in by_range[entry].keys.get(index, frozenset())
        }
        acknowledged = {
            key
            for span in outcome.acknowledged
            for key in span.keys.get(index, frozenset())
        }
        assert sorted(found) == sorted(recorded), f"{index}: rows differ"
        assert acknowledged <= recorded, (
            f"{index}: an acknowledged range is missing: "
            f"{sorted(acknowledged - recorded)}"
        )
        history: list[frozenset[str]] = []
        accumulated: set[str] = set()
        documents: dict[str, list[FeatureParams]] = {}
        for record in records:
            for entry in record["applied"]:
                span = by_range[(entry["file"], entry["from"], entry["to"])]
                accumulated |= span.keys.get(index, frozenset())
                for document in span.params.get(index, ()):
                    documents.setdefault(SIDECAR_RULE.path_of(document), []).append(
                        document
                    )
            history.append(frozenset(accumulated))
        history.insert(0, frozenset())
        for named, present in outcome.bases:
            if named == index:
                assert present in history, f"{index}: a base no generation held"
        for path, written in documents.items():
            if (root / path).parent in outcome.missed:
                continue
            assert (root / path).read_bytes() == SIDECAR_RULE.merge(None, written), (
                f"{path}: not the union of its documents"
            )


def _janitor(root: Path, host: HostView, index: str, outcome: Outcome) -> None:
    """The next writer: a commit that changes nothing, which repairs what is left."""
    clock = SteppedClock()

    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        time.sleep(0.0002)

    def build(base: pd.DataFrame) -> GenerationBuild[str]:
        return GenerationBuild(None, "nothing")

    view = RecordingView(host)
    try:
        _ = commit_generation(
            view,
            root,
            root / index,
            build,
            GenerationWriter(execution_id="janitor", process="janitor"),
            clock=clock,
            sleep=sleep,
            rules=ASKED_RULES,
            wall_clock=wall_clock_of(clock),
        )
    except BaseException as error:
        outcome.errors.append(error)
    outcome.missed.update(view.misses)


def run_seed(seed: int, root: Path) -> None:
    rng = random.Random(seed)
    stage = root / "stage"
    share_root = root / "share"
    share_root.mkdir(parents=True)
    share = SimulatedShare(share_root, seed=seed, sleep=lambda s: time.sleep(s * 0.02))
    hosts = [share.host(f"h{number}") for number in range(rng.randint(2, 4))]
    for host in hosts:
        host.faults = HostFaults.drawn(rng)
    spans: list[Range] = []
    for attempt in range(rng.randint(2, 5)):
        spans += _write_attempt(share_root, stage, rng.choice(hosts), attempt, rng)
    outcome = Outcome([], [], threading.Lock())
    threads: list[threading.Thread] = []
    for number, span in enumerate(spans):
        committers = rng.sample(hosts, k=2 if rng.random() < 0.4 else 1)
        for position, view in enumerate(committers):
            name = f"C{number:03d}{position}"
            plan = (
                Disruption(
                    rng.choice(["index", "sidecar"]),
                    kills=rng.random() < 0.5,
                    pause=rng.uniform(0.005, 0.03),
                )
                if rng.random() < 0.3
                else None
            )

            def run(
                view: HostView = view,
                span: Range = span,
                name: str = name,
                plan: Disruption | None = plan,
            ) -> None:
                try:
                    _commit_range(
                        share_root,
                        view,
                        span,
                        outcome,
                        random.Random(f"{seed}{name}"),
                        name,
                        plan,
                    )
                except Killed:
                    with outcome.lock:
                        outcome.killed.append(name)
                except BaseException as error:
                    with outcome.lock:
                        outcome.errors.append(error)

            threads.append(threading.Thread(target=run, name=name, daemon=True))
    stop = threading.Event()
    saboteur = threading.Thread(
        target=_saboteur,
        args=(share_root, rng.choice(hosts), random.Random(f"{seed}saboteur"), stop),
        daemon=True,
    )
    if rng.random() < 0.5:
        saboteur.start()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=STUCK_SECONDS)
    stop.set()
    if saboteur.is_alive():
        saboteur.join(timeout=STUCK_SECONDS)
    stuck = [thread.name for thread in threads if thread.is_alive()]
    assert not stuck, f"seed {seed}: committers still running after a wait: {stuck}"
    for index in INDEXES:
        _janitor(share_root, rng.choice(hosts), index, outcome)
    try:
        _verify(share_root, spans, outcome)
    except AssertionError as error:
        reasons = "; ".join(
            f"{type(raised).__name__}: {raised}" for raised in outcome.errors
        )
        records = sorted(
            f"{path.relative_to(share_root)}:{path.read_text(encoding='utf-8')}"
            for path in share_root.rglob("*.json")
            if "index-generations" in path.parts
        )
        message = (
            f"seed {seed} (the interleaving is not reproduced by the seed); "
            f"stalls {len(share.stalls)}; records {records}; "
            f"killed {outcome.killed}; "
            f"committer errors: {reasons}; {error}"
        )
        raise AssertionError(message) from error


@pytest.mark.parametrize("seed", range(DEFAULT_SEEDS))
def test_writers_on_lagging_hosts_commit_every_range_once(
    seed: int, tmp_path: Path
) -> None:
    run_seed(seed, tmp_path)


@pytest.mark.slow
@pytest.mark.parametrize("chunk", range(SLOW_CHUNKS))
def test_writers_on_lagging_hosts_commit_every_range_once_over_many_seeds(
    chunk: int, tmp_path: Path
) -> None:
    per_chunk = SLOW_SEEDS // SLOW_CHUNKS
    for seed in range(chunk * per_chunk, (chunk + 1) * per_chunk):
        directory = tmp_path / f"seed-{seed}"
        directory.mkdir()
        run_seed(seed, directory)
        shutil.rmtree(directory)
