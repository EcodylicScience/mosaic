"""The sizing verbs under a read that still waits for its record.

A scheduler runs ``mosaic pipeline input-size`` and ``settle`` as processes with a
timeout of its own, and a killed verb reports nothing. ``--deadline`` makes a verb whose
index read still waits for a matching record exit 75 with status
``not_yet_verified`` before that timeout. ``--unverified-since``,
``--unverified-digest`` and ``--boot-id`` hand the next run the time the bytes of the
index were first seen, so the refusal naming ``--accept-current`` arrives once the
visibility limit has passed across runs. A time from another boot, or of other bytes,
restarts the count. A refusal at the limit is ``index_unverified``, exit 65.

The tracks index here is tracked, and its file then holds bytes no generation record
names. Each invocation gets a fresh verified view, as a new process would.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Final, Protocol

import pytest
from typer.testing import CliRunner, Result

from mosaic.cli import app
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import verified_view
from mosaic.core.pipeline.generations import (
    GenerationBuild,
    boot_seconds,
    content_digest,
)
from mosaic.core.pipeline.graph import Request, submit_request
from mosaic.core.pipeline.markers import current_boot_id
from mosaic.core.pipeline.refusal import REFUSED_EXIT_CODE
from mosaic.core.pipeline.tracks_index import tracks_index_path
from mosaic.core.pipeline.verified_view import VerifiedView
from mosaic.core.pipeline.visibility import OS_VIEW, VISIBILITY_LIMIT_VARIABLE
from mosaic.tracking.common.index import tracker_index_path
from mosaic.tracking.inventory import register_inventory_contributors
from tests.helpers import (
    AddingCells,
    SteppedClock,
    add_tracks_variant,
    chain_recipe,
    commit_over,
    exited_with,
    invoke_json,
    make_dataset,
    replace_file,
)

VARIANT: Final = "convert-trex.0.2-1111111111"
INDEX: Final = "tracks/index.csv"
LIMIT: Final = 20.0
"""The visibility limit, far past every deadline a test passes."""
DEADLINE: Final = 0.5
NOT_YET_VERIFIED_EXIT_CODE: Final = 75
VERBS: Final = ("input-size", "settle")
TRACKER_RUN: Final = "trex.0.1-aaaaaaaaaa"

runner = CliRunner()


class Invoke(Protocol):
    """Runs a verb on the step ``speed`` of a request."""

    def __call__(
        self, verb: str, dataset: Dataset, request: Request, *flags: str
    ) -> Result: ...


@pytest.fixture(autouse=True)
def a_limit(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, str(LIMIT))
    yield


@pytest.fixture
def tracked(tmp_path: Path) -> Dataset:
    """Two tables of tracks under a tracked index, and nothing computed."""
    dataset = make_dataset(tmp_path / "tracked")
    for sequence in ("seq_a", "seq_b"):
        add_tracks_variant(
            dataset, VARIANT, sequence, n_rows=12, std_format="mosaic_v1"
        )
    index = tracks_index_path(dataset)
    _ = commit_over(
        OS_VIEW,
        dataset.base_dir,
        index,
        lambda base: GenerationBuild(base.copy(), None),
        SteppedClock(),
    )
    return dataset


@pytest.fixture
def request_of(tracked: Dataset) -> Request:
    return submit_request(tracked, chain_recipe()).request


def _unmatch(dataset: Dataset, tail: bytes = b"\n") -> str:
    """Replace the tracks index with bytes no record names, and return their digest."""
    index = tracks_index_path(dataset)
    data = index.read_bytes() + tail
    replace_file(index, data)
    return content_digest(data)


@pytest.fixture
def invoke(monkeypatch: pytest.MonkeyPatch) -> Invoke:
    """Runs a verb on the step ``speed`` in a fresh view, as a new process would."""

    def run(verb: str, dataset: Dataset, request: Request, *flags: str) -> Result:
        monkeypatch.setattr(verified_view, "_PROCESS", VerifiedView())
        return runner.invoke(
            app,
            [
                "pipeline",
                verb,
                "--manifest",
                str(dataset.manifest_path),
                "--request",
                request.request_id,
                "--step",
                "speed",
                "--json",
                *flags,
            ],
        )

    return run


def _not_yet_verified(result: Result) -> dict[str, object]:
    payload = exited_with(result, NOT_YET_VERIFIED_EXIT_CODE)
    assert payload["status"] == "not_yet_verified"
    return payload


def _refused_at_the_limit(result: Result, digest: str) -> dict[str, object]:
    """The JSON refusal ``index_unverified`` of the tracks index holding *digest*."""
    payload = exited_with(result, REFUSED_EXIT_CODE)
    assert payload["status"] == "refused"
    assert payload["reason"] == "index_unverified"
    assert payload["step"] == "speed"
    detail = payload["detail"]
    assert isinstance(detail, dict)
    assert detail["index"] == INDEX
    assert detail["digest"] == digest
    assert detail["state"] == "unmatched"
    assert detail["command"] == (
        f"mosaic runs commit -m dataset.yaml --accept-current {INDEX}"
    )
    assert "--accept-current" in str(payload["message"])
    return payload


def _since(payload: dict[str, object]) -> float:
    since = payload["unverified_since"]
    assert isinstance(since, float)
    return since


def _first_sight(since: float, digest: str, boot_id: str) -> tuple[str, ...]:
    return (
        "--unverified-since",
        str(since),
        "--unverified-digest",
        digest,
        "--boot-id",
        boot_id,
    )


@pytest.mark.parametrize("verb", VERBS)
def test_a_waiting_read_exits_not_yet_verified_at_its_deadline(
    verb: str, tracked: Dataset, request_of: Request, invoke: Invoke
) -> None:
    digest = _unmatch(tracked)
    before = boot_seconds()

    result = invoke(verb, tracked, request_of, "--deadline", str(DEADLINE))

    payload = _not_yet_verified(result)
    after = boot_seconds()
    assert after - before < LIMIT / 2
    assert payload["step"] == "speed"
    assert payload["index"] == INDEX
    assert payload["digest"] == digest
    assert before <= _since(payload) <= after
    assert payload["boot_id"] == current_boot_id()
    assert INDEX in str(payload["message"])


@pytest.mark.parametrize("verb", VERBS)
def test_a_first_sight_passed_on_counts_the_wait_across_runs(
    verb: str,
    tracked: Dataset,
    request_of: Request,
    monkeypatch: pytest.MonkeyPatch,
    invoke: Invoke,
) -> None:
    short = 2.0
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, str(short))
    digest = _unmatch(tracked)
    first = _not_yet_verified(
        invoke(verb, tracked, request_of, "--deadline", str(DEADLINE))
    )
    since = _since(first)
    while boot_seconds() <= since + short:
        time.sleep(0.1)

    result = invoke(
        verb,
        tracked,
        request_of,
        "--deadline",
        str(DEADLINE),
        *_first_sight(since, str(first["digest"]), str(first["boot_id"])),
    )

    _ = _refused_at_the_limit(result, digest)


@pytest.mark.parametrize("verb", VERBS)
def test_a_first_sight_far_in_the_past_refuses_at_once(
    verb: str, tracked: Dataset, request_of: Request, invoke: Invoke
) -> None:
    digest = _unmatch(tracked)

    result = invoke(
        verb,
        tracked,
        request_of,
        "--deadline",
        str(LIMIT),
        *_first_sight(boot_seconds() - LIMIT - 1.0, digest, current_boot_id()),
    )

    _ = _refused_at_the_limit(result, digest)


@pytest.mark.parametrize("verb", VERBS)
def test_a_first_sight_of_other_bytes_does_not_shorten_the_wait(
    verb: str, tracked: Dataset, request_of: Request, invoke: Invoke
) -> None:
    earlier = _unmatch(tracked)
    digest = _unmatch(tracked, b"\n\n")
    before = boot_seconds()

    result = invoke(
        verb,
        tracked,
        request_of,
        "--deadline",
        str(DEADLINE),
        *_first_sight(before - LIMIT - 1.0, earlier, current_boot_id()),
    )

    payload = _not_yet_verified(result)
    assert payload["digest"] == digest
    assert _since(payload) >= before


def _another_boot(boot_id: str) -> str:
    kind, _, _ = boot_id.partition(":")
    if kind == "boot":
        return "boot:1"
    return f"{kind}:00000000-0000-0000-0000-000000000000"


@pytest.mark.parametrize(
    "boot_id",
    [_another_boot(current_boot_id()), "other:1", ""],
    ids=["same-kind", "other-kind", "empty"],
)
@pytest.mark.parametrize("verb", VERBS)
def test_a_first_sight_from_another_boot_restarts_the_count(
    verb: str, boot_id: str, tracked: Dataset, request_of: Request, invoke: Invoke
) -> None:
    digest = _unmatch(tracked)
    before = boot_seconds()

    result = invoke(
        verb,
        tracked,
        request_of,
        "--deadline",
        str(DEADLINE),
        *_first_sight(before - LIMIT - 1.0, digest, boot_id),
    )

    payload = _not_yet_verified(result)
    assert _since(payload) >= before


@pytest.mark.parametrize(
    "flags",
    [
        ("--unverified-since", "1.0", "--unverified-digest", "d"),
        ("--unverified-since", "1.0", "--boot-id", "linux:b"),
        ("--unverified-digest", "d", "--boot-id", "linux:b"),
    ],
    ids=["no-boot", "no-digest", "no-time"],
)
@pytest.mark.parametrize("verb", VERBS)
def test_a_first_sight_needs_its_time_digest_and_boot(
    verb: str,
    flags: tuple[str, ...],
    tracked: Dataset,
    request_of: Request,
    invoke: Invoke,
) -> None:
    result = invoke(verb, tracked, request_of, *flags)

    assert result.exit_code == 2, result.output


@pytest.mark.parametrize("verb", VERBS)
def test_a_deadline_past_the_limit_refuses_at_the_limit(
    verb: str,
    tracked: Dataset,
    request_of: Request,
    monkeypatch: pytest.MonkeyPatch,
    invoke: Invoke,
) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "1.0")
    digest = _unmatch(tracked)

    result = invoke(verb, tracked, request_of, "--deadline", str(LIMIT))

    _ = _refused_at_the_limit(result, digest)


@pytest.mark.parametrize("verb", VERBS)
def test_without_the_options_a_waiting_read_refuses_after_the_limit(
    verb: str,
    tracked: Dataset,
    request_of: Request,
    monkeypatch: pytest.MonkeyPatch,
    invoke: Invoke,
) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "1.0")
    digest = _unmatch(tracked)

    result = invoke(verb, tracked, request_of)

    _ = _refused_at_the_limit(result, digest)


def test_without_the_options_a_verified_read_reports_as_before(
    tracked: Dataset, request_of: Request
) -> None:
    arguments = [
        "pipeline",
        "input-size",
        "--manifest",
        str(tracked.manifest_path),
        "--request",
        request_of.request_id,
        "--step",
        "speed",
        "--json",
    ]

    plain = invoke_json(arguments)
    bounded = invoke_json([*arguments, "--deadline", str(DEADLINE)])

    assert plain == bounded
    assert plain["entries"] == 2


@pytest.mark.parametrize("verb", VERBS)
def test_an_unmatched_tracker_run_index_exits_not_yet_verified(
    verb: str, tracked: Dataset, request_of: Request, invoke: Invoke
) -> None:
    register_inventory_contributors()
    index = tracker_index_path(tracked, "trex")
    row = {"run_id": TRACKER_RUN, "group": "", "sequence": "seq_a"}
    _ = commit_over(
        OS_VIEW, tracked.base_dir, index, AddingCells([row]), SteppedClock()
    )
    data = index.read_bytes() + b"\n"
    replace_file(index, data)

    result = invoke(verb, tracked, request_of, "--deadline", str(DEADLINE))

    payload = _not_yet_verified(result)
    assert payload["index"] == index.relative_to(tracked.base_dir).as_posix()
    assert payload["digest"] == content_digest(data)
