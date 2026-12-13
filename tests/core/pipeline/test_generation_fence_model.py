"""A model of several writers committing to one index through lagging hosts.

Each seed builds a shared directory seen by several simulated hosts, every host with
stale per-host versions, lagging listings, cached negative lookups, a link that
succeeds and reports ``EEXIST``, absent, empty and cut-short reads after one, and
stalls between operations. Attempts write rows files through one host. Committers on
other hosts commit ranges of those files to two indexes concurrently, some ranges
twice on two hosts, and a committer of a range that names both indexes stalls between
them while another commits both.

The properties hold under any thread interleaving, and a seed does not fix one. A
failure names its seed and the stalls the share drew, and does not claim that the
seed replays it. At the end:

- every acknowledged range's rows are in each index it names,
- no range is applied twice to an index,
- the records of an index are numbered without a gap from 0 and each one's base is
  the digest of the one before it,
- the file's digest is the last record's,
- every base a ``build`` was handed was the content of some generation, so a stale
  read waited or raised and never reached ``build``.
"""

from __future__ import annotations

import json
import random
import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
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
    RowsWriter,
    parse_rows_file,
    row_cells,
    rows_file_path,
)
from mosaic.core.pipeline.visibility import Observation, wait_until
from tests.helpers import HostFaults, HostView, SimulatedShare, SteppedClock

INDEXES = ("features/a/index.csv", "features/b/index.csv")
SLOW_SEEDS = 5000
SLOW_CHUNKS = 10
STUCK_SECONDS = 300.0
DEFAULT_SEEDS = 50


@dataclass(frozen=True, slots=True)
class FenceRow(RunIndexRowBase):
    key: str = ""


_ = register_row_family(FenceRow, dedup_keys=["key"])


@dataclass(frozen=True, slots=True)
class Range:
    """A range of one rows file and the keys it adds to each index it names."""

    file: Path
    first: int
    last: int
    keys: dict[str, frozenset[str]]

    def applied(self, root: Path) -> AppliedRange:
        return AppliedRange(
            self.file.relative_to(root).as_posix(), self.first, self.last
        )


@dataclass(slots=True)
class Outcome:
    errors: list[BaseException]
    bases: list[tuple[str, frozenset[str]]]
    lock: threading.Lock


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
    count = rng.randint(2, 6)
    named: list[str] = []
    for number in range(1, count + 1):
        index = rng.choice(INDEXES)
        named.append(index)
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
        for number in range(first + 1, last + 1):
            keys.setdefault(named[number - 1], set()).add(f"k-{attempt}-{number}")
        ranges.append(
            Range(
                shared,
                first + 1,
                last,
                {index: frozenset(found) for index, found in keys.items()},
            )
        )
    return ranges


def _appends_of(
    view: HostView, clock: SteppedClock, sleep: Callable[[float], None], span: Range
) -> dict[str, list[Append]]:
    """The records of *span*, read through *view* once the whole range is visible."""

    def look() -> Observation[dict[str, list[Append]]]:
        try:
            data = view.read_bytes(span.file)
        except FileNotFoundError:
            return Observation({}, False)
        read = parse_rows_file(data)
        found: dict[str, list[Append]] = {}
        seen = 0
        for record in read.records_before_gap:
            mutation = record.mutation
            if span.first <= record.seq <= span.last and isinstance(mutation, Append):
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


def _commit_range(
    root: Path,
    view: HostView,
    span: Range,
    outcome: Outcome,
    rng: random.Random,
    name: str,
) -> None:
    clock = SteppedClock()

    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        time.sleep(0.0002)

    appends = _appends_of(view, clock, sleep, span)
    family = family_of(FenceRow)
    writer = GenerationWriter(execution_id=name, process=name)
    for position, index in enumerate(sorted(appends)):
        if position:
            time.sleep(rng.random() * 0.004)
        cells = [cell for append in appends[index] for cell in append.cells]
        keys = frozenset(cell["key"] for cell in cells)

        def build(base: pd.DataFrame) -> GenerationBuild[str]:
            present = (
                frozenset(base["key"]) if "key" in base.columns else frozenset[str]()
            )
            with outcome.lock:
                outcome.bases.append((index, present))
            assert not (present & keys) or keys <= present, "a range applied in part"
            if keys <= present:
                return GenerationBuild(None, "present")
            frame = apply_append(family, base, cells)
            return GenerationBuild(frame, "applied", applied=(span.applied(root),))

        _ = commit_generation(
            view, root, root / index, build, writer, clock=clock, sleep=sleep
        )


def _verify(root: Path, spans: list[Range], outcome: Outcome) -> None:
    assert outcome.errors == [], f"{len(outcome.errors)} committers raised"
    for index in INDEXES:
        directory = generation_directory(root, root / index)
        numbers = sorted(int(path.stem) for path in directory.glob("*.json"))
        if not numbers:
            assert not any(index in span.keys for span in spans), f"{index}: no records"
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
        assert content_digest(data) == records[-1]["digest"]
        applied = [
            (entry["file"], entry["from"], entry["to"])
            for record in records
            for entry in record["applied"]
        ]
        assert len(applied) == len(set(applied)), f"{index}: a range applied twice"
        frame = pd.read_csv(root / index, dtype=str, keep_default_na=False)
        found = frame["key"].tolist()
        expected = {key for span in spans for key in span.keys.get(index, frozenset())}
        assert sorted(found) == sorted(expected), f"{index}: rows differ"
        history: list[frozenset[str]] = []
        accumulated: set[str] = set()
        by_range = {
            (span.file.relative_to(root).as_posix(), span.first, span.last): span
            for span in spans
        }
        for record in records:
            for entry in record["applied"]:
                span = by_range[(entry["file"], entry["from"], entry["to"])]
                accumulated |= span.keys.get(index, frozenset())
            history.append(frozenset(accumulated))
        history.insert(0, frozenset())
        for named, present in outcome.bases:
            if named == index:
                assert present in history, f"{index}: a base no generation held"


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

            def run(
                view: HostView = view, span: Range = span, name: str = name
            ) -> None:
                try:
                    _commit_range(
                        share_root,
                        view,
                        span,
                        outcome,
                        random.Random(f"{seed}{name}"),
                        name,
                    )
                except BaseException as error:
                    with outcome.lock:
                        outcome.errors.append(error)

            threads.append(threading.Thread(target=run, name=name, daemon=True))
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=STUCK_SECONDS)
    stuck = [thread.name for thread in threads if thread.is_alive()]
    assert not stuck, f"seed {seed}: committers still running after a wait: {stuck}"
    try:
        _verify(share_root, spans, outcome)
    except AssertionError as error:
        reasons = "; ".join(
            f"{type(raised).__name__}: {raised}" for raised in outcome.errors
        )
        message = (
            f"seed {seed} (the interleaving is not reproduced by the seed); "
            f"stalls {share.stalls}; committer errors: {reasons}; {error}"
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
